//! Corpus and truth label of the conditional-Hessian threshold study (issue #271).
//!
//! The study itself is `validation/scripts/laplace_curvature_study.py`, which fits every data set
//! through the `mantra` CLI. This example supplies the two things the CLI cannot:
//!
//! - `write DIR [--replicates N]` writes, as CLI inputs, data sets that so far existed only
//!   inside other examples: the `q = 3` parent-metabolite fit of issue #268 whose descent follows
//!   one subject's Hessian toward singularity, and the weak/sparse and near-Gaussian
//!   simulation-estimation data sets of the issue #252 calibration (the same generators, so the
//!   same data).
//! - `oracle MODEL EVENTS OUT [--subjects a,b] [--intervals N]` integrates each subject's
//!   marginal likelihood at `MODEL` by composite Simpson quadrature, which shares nothing with
//!   the Laplace approximation or with Gauss-Hermite nodes. It is what a subject's Laplace term
//!   is compared against: a statistic that claims the term is unreliable has to track this error.
//!   One random effect is integrated over the whole prior domain (`support/agq_oracle.rs`). Two
//!   are integrated over a box centred at the conditional mode and aligned with the eigenvectors
//!   of the prior-whitened Hessian, each half-width ten times the smaller of the prior's and the
//!   Laplace Gaussian's standard deviation along it; the value is reported at `N` and `N / 2`
//!   panels per axis, and their difference is the oracle's own error.
//!
//! - `cost MODEL EVENTS OUT [--threads N]` times the audit's own pass beside one population
//!   evaluation of the same model.
//!
//! On demand (`just laplace-curvature-study`), not part of `just validation`.

use mantra_types::math;
#[path = "support/agq_calibration_data.rs"]
mod agq_calibration_data;
#[path = "support/agq_models.rs"]
mod agq_models;
#[path = "support/agq_oracle.rs"]
mod agq_oracle;

use std::path::{Path, PathBuf};

use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::prior_whitened_curvature::single_level_block_curvatures;
use mantra_engine::{
    conditional_nll_gradient_hessian, evaluate_population, evaluate_subject, observation_nll,
    simulate_subject,
};
use mantra_model::{
    cholesky, load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use serde_json::{json, Value};

fn write_json(path: &Path, value: &Value) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, serde_json::to_string(value).unwrap()).unwrap();
}

/// A population as the event-record array the CLI reads.
fn events_document(population: &SegmentedPopulation) -> Value {
    let records: Vec<_> = population
        .subjects
        .iter()
        .flat_map(|subject| subject.events.iter())
        .collect();
    serde_json::to_value(records).unwrap()
}

fn write_corpus(directory: &Path, replicates: usize) {
    // Issue #268: `validation/line_search_noise`'s ravine, `Config { q: 3, ..BASELINE }` from the
    // start `line_search_noise.rs` uses (residual parameters x 1.4, the others x 0.8).
    let config = agq_models::Config {
        q: 3,
        ..agq_models::BASELINE
    };
    let truth = agq_models::plan(config);
    let mut start = agq_models::package(config);
    for parameter in start["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        let factor = if parameter["id"].as_str().unwrap().starts_with("SIG") {
            1.4
        } else {
            0.8
        };
        parameter["value"] = json!(parameter["value"].as_f64().unwrap() * factor);
    }
    write_json(&directory.join("ravine.start.model.json"), &start);
    write_json(
        &directory.join("ravine.events.json"),
        &events_document(&agq_models::population(config, &truth)),
    );

    let mut scenarios = Vec::new();
    for scenario in agq_calibration_data::SCENARIOS {
        let (ke, sigma, omega) = agq_calibration_data::start_values(scenario);
        write_json(
            &directory.join(format!("calibration/{}.start.model.json", scenario.name)),
            &agq_calibration_data::package_document(ke, sigma, omega),
        );
        for replicate in 0..replicates {
            let population = agq_calibration_data::simulate(
                scenario,
                agq_calibration_data::replicate_seed(replicate),
            );
            write_json(
                &directory.join(format!(
                    "calibration/{}.{replicate:04}.events.json",
                    scenario.name
                )),
                &events_document(&population),
            );
        }
        scenarios.push(json!({
            "name": scenario.name, "subjects": scenario.subjects,
            "observations_per_subject": scenario.observations,
            "true_ke": agq_calibration_data::TRUE_KE, "true_omega_variance": scenario.omega,
            "true_sigma": scenario.sigma, "replicates": replicates,
        }));
    }
    write_json(
        &directory.join("corpus.json"),
        &json!({
            "ravine": {"kernel": config.kernel, "random_effects": config.q,
                       "subjects": config.subjects, "endpoints": config.endpoints},
            "calibration": scenarios,
        }),
    );
}

fn load(model: &Path, events: &Path) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&std::fs::read(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = load_event_document(&std::fs::read(events).unwrap()).unwrap();
    (plan, compile_event_document(&document.document).unwrap())
}

/// `-ln` of `integral of exp(-h(z)) dz` over the box `centre + t_1 a_1 + t_2 a_2`,
/// `|t_i| <= half_width_i`, by the product composite Simpson rule on `panels` panels per axis.
fn simpson_box_neg_log_integral(
    h: &dyn Fn([f64; 2]) -> f64,
    centre: [f64; 2],
    axes: [[f64; 2]; 2],
    half_widths: [f64; 2],
    panels: usize,
) -> f64 {
    assert!(panels >= 2 && panels.is_multiple_of(2));
    let weight = |index: usize| match index {
        0 => 1.0,
        i if i == panels => 1.0,
        i if i % 2 == 1 => 4.0,
        _ => 2.0,
    };
    let steps = [
        2.0 * half_widths[0] / panels as f64,
        2.0 * half_widths[1] / panels as f64,
    ];
    let mut values = Vec::with_capacity((panels + 1) * (panels + 1));
    for i in 0..=panels {
        let t1 = -half_widths[0] + steps[0] * i as f64;
        for j in 0..=panels {
            let t2 = -half_widths[1] + steps[1] * j as f64;
            values.push(h([
                centre[0] + t1 * axes[0][0] + t2 * axes[1][0],
                centre[1] + t1 * axes[0][1] + t2 * axes[1][1],
            ]));
        }
    }
    let minimum = values.iter().copied().fold(f64::INFINITY, f64::min);
    let mut sum = 0.0;
    for i in 0..=panels {
        for j in 0..=panels {
            sum += weight(i) * weight(j) * math::exp(-(values[i * (panels + 1) + j] - minimum));
        }
    }
    minimum - math::ln(sum * steps[0] * steps[1] / 9.0)
}

/// Eigenvalues (ascending) and unit eigenvectors of a symmetric 2x2 matrix.
fn symmetric_2x2_eigen(m: [[f64; 2]; 2]) -> ([f64; 2], [[f64; 2]; 2]) {
    let (a, b, d) = (m[0][0], 0.5 * (m[0][1] + m[1][0]), m[1][1]);
    let mean = 0.5 * (a + d);
    let radius = (0.25 * (a - d) * (a - d) + b * b).sqrt();
    let values = [mean - radius, mean + radius];
    let vector = |value: f64| {
        let (x, y) = if b.abs() > 1e-300 {
            (b, value - a)
        } else if (a - value).abs() <= (d - value).abs() {
            (1.0, 0.0)
        } else {
            (0.0, 1.0)
        };
        let norm = (x * x + y * y).sqrt();
        [x / norm, y / norm]
    };
    let first = vector(values[0]);
    (values, [first, [-first[1], first[0]]])
}

/// One subject's `-ln` marginal with two random effects, at `panels` and `panels / 2`.
fn two_effect_oracle(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    panels: usize,
) -> Result<Value, String> {
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    };
    let solver = GenericOdeSolverPolicy::default();
    let evaluation = evaluate_subject(plan, subject, &policy).map_err(|error| error.to_string())?;
    let (_, _, hessian) = conditional_nll_gradient_hessian(plan, subject, &evaluation.eta, solver)
        .map_err(|error| error.to_string())?;
    let lower = cholesky(&plan.omega).map_err(|error| error.to_string())?;
    // W = L^T H L, the conditional Hessian in the chart z with eta = L z.
    let mut whitened = [[0.0; 2]; 2];
    for (i, row) in whitened.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            for k in 0..2 {
                for l in 0..2 {
                    *cell += lower[k][i] * hessian[k][l] * lower[l][j];
                }
            }
        }
    }
    let (eigenvalues, axes) = symmetric_2x2_eigen(whitened);
    // z at the mode: L z = eta.
    let z0 = evaluation.eta[0] / lower[0][0];
    let centre = [z0, (evaluation.eta[1] - lower[1][0] * z0) / lower[1][1]];
    let half_widths = eigenvalues.map(|value| 10.0 * (1.0 / value.max(1e-12).sqrt()).min(1.0));
    let h = |z: [f64; 2]| -> f64 {
        let eta = [lower[0][0] * z[0], lower[1][0] * z[0] + lower[1][1] * z[1]];
        let data = simulate_subject(plan, subject, &eta, solver)
            .and_then(|predictions| observation_nll(&predictions, plan.primary_residual()))
            .unwrap_or(f64::INFINITY);
        data + 0.5 * (z[0] * z[0] + z[1] * z[1])
    };
    let value = |panels: usize| {
        simpson_box_neg_log_integral(&h, centre, axes, half_widths, panels)
            + math::ln(2.0 * std::f64::consts::PI)
    };
    Ok(json!({
        "subject": subject.subject.0,
        "neg_log_marginal": value(panels),
        "neg_log_marginal_coarse": value(panels / 2),
        "cold_mode": evaluation.eta,
        "cold_laplace_nll": evaluation.laplace_nll,
        "prior_whitened_eigenvalues": eigenvalues,
        "box_half_widths_in_prior_sd": half_widths,
        "panels": panels,
    }))
}

fn oracle(
    model: &Path,
    events: &Path,
    subjects: Option<Vec<String>>,
    panels: Option<usize>,
) -> Value {
    let (plan, population) = load(model, events);
    let population = match &subjects {
        Some(names) => population.filter_subjects(|subject| names.contains(&subject.subject.0)),
        None => population,
    };
    let rows: Vec<Value> = match plan.eta_dimension() {
        1 => {
            let fine = agq_oracle::oracle_marginals(&plan, &population, true);
            let coarse = agq_oracle::oracle_marginals(&plan, &population, false);
            fine.into_iter()
                .zip(coarse)
                .map(|((subject, value), (_, coarse))| {
                    json!({"subject": subject, "neg_log_marginal": value,
                           "neg_log_marginal_coarse": coarse})
                })
                .collect()
        }
        2 => population
            .subjects
            .iter()
            .map(|subject| {
                two_effect_oracle(&plan, subject, panels.unwrap_or(200))
                    .unwrap_or_else(|error| json!({"subject": subject.subject.0, "error": error}))
            })
            .collect(),
        other => panic!("no Simpson oracle for {other} random effects"),
    };
    json!({"random_effects": plan.eta_dimension(), "subjects": rows})
}

/// Wall time of the audit's own pass (one exact Hessian per subject at its mode, and its
/// whitened spectrum) beside one population evaluation of the same model, on `threads` threads.
fn cost(model: &Path, events: &Path, threads: usize) -> Value {
    let (plan, population) = load(model, events);
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        let began = std::time::Instant::now();
        let evaluation = evaluate_population(&plan, &population, &policy).unwrap();
        let evaluation_seconds = began.elapsed().as_secs_f64();
        let began = std::time::Instant::now();
        let blocks = single_level_block_curvatures(&plan, &population, &policy, &evaluation);
        let audit_seconds = began.elapsed().as_secs_f64();
        json!({"subjects": population.subjects.len(), "blocks": blocks.len(),
               "threads": threads, "evaluation_seconds": evaluation_seconds,
               "audit_seconds": audit_seconds})
    })
    .unwrap()
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let option = |flag: &str| {
        arguments
            .iter()
            .position(|argument| argument == flag)
            .map(|index| arguments[index + 1].clone())
    };
    match arguments.first().map(String::as_str) {
        Some("write") => write_corpus(
            &PathBuf::from(&arguments[1]),
            option("--replicates").map_or(400, |value| value.parse().unwrap()),
        ),
        Some("oracle") => {
            let report = oracle(
                &PathBuf::from(&arguments[1]),
                &PathBuf::from(&arguments[2]),
                option("--subjects").map(|names| names.split(',').map(String::from).collect()),
                option("--intervals").map(|value| value.parse().unwrap()),
            );
            write_json(&PathBuf::from(&arguments[3]), &report);
        }
        Some("cost") => {
            let report = cost(
                &PathBuf::from(&arguments[1]),
                &PathBuf::from(&arguments[2]),
                option("--threads").map_or(1, |value| value.parse().unwrap()),
            );
            write_json(&PathBuf::from(&arguments[3]), &report);
        }
        _ => {
            eprintln!(
                "usage: laplace_curvature_corpus write DIR [--replicates N]\n       \
                 laplace_curvature_corpus oracle MODEL EVENTS OUT [--subjects a,b] [--intervals N]\n       \
                 laplace_curvature_corpus cost MODEL EVENTS OUT [--threads N]"
            );
            std::process::exit(2);
        }
    }
}
