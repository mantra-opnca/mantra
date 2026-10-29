//! Issue #307's evidence: the iterative two-stage stage against independent oracles, and its
//! hand-over into a Laplace stage. Writes `validation/iterative_two_stage/reports/evidence.json`,
//! which `render_iterative_two_stage.py` turns into the README's tables and figure.
//!
//! 1. Linear-Gaussian EM (mantra-reference's `em.rs`): on `y = A_i + B_i t + e`, with and without a
//!    time-invariant covariate on `A`, the stage with its conditional maximization run to
//!    convergence against the reference EM (ECM with the covariate) sequence, iterate by iterate, and
//!    the exact marginal score at its fixed point.
//! 2. The hand-over: on nonlinear fixtures from a far start, the stage's LaplaceContinuous trace,
//!    then the Laplace stage started from its modes against the same stage cold and against a direct
//!    Laplace fit from the start.

#![allow(clippy::needless_range_loop)]

use std::path::{Path, PathBuf};

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::pipeline::{
    run_pipeline, ContinuationPolicy, LatentSeedPolicy, PipelineRequest, StageFailurePolicy,
    StageRequest, FIT_PIPELINE_REQUEST_SCHEMA,
};
use mantra_fit::{
    fit_iterative_two_stage, fit_with_optimizer, FitConfig, IterativeTwoStagePolicy, OptimizerKind,
    PopulationObjective,
};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_reference::em::{
    reference_linear_gaussian_ecm_step_with_covariate, reference_linear_gaussian_em_step,
    reference_linear_gaussian_marginal_score,
    reference_linear_gaussian_marginal_score_with_covariate, LinearGaussianCovariatePoint,
    LinearGaussianPoint, LinearGaussianSubject,
};
use mantra_types::math;
use serde_json::{json, Value};

const LMM_MODEL: &str = "validation/design_information/fixtures/lmm.model.json";
const TIMES: [f64; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(path)).unwrap()).unwrap()
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population_of(document: &Value) -> SegmentedPopulation {
    let events = load_event_document(&serde_json::to_vec(document).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

/// A deterministic standard normal stream (a 64-bit LCG through Box-Muller).
struct Normals(u64);

impl Normals {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn next(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u)).sqrt() * math::cos(2.0 * std::f64::consts::PI * v)
    }
}

/// The linear mixed model's data, `beta` on the covariate (zero: no covariate records).
fn lmm_data(
    subjects: usize,
    beta: f64,
    seed: u64,
) -> (Vec<LinearGaussianSubject>, Vec<f64>, SegmentedPopulation) {
    let mut normals = Normals(seed);
    let mut records = Vec::new();
    let (mut reference, mut xs) = (Vec::new(), Vec::new());
    let mut row = 0;
    for i in 0..subjects {
        let x = 0.5 * ((i % 5) as f64 - 2.0);
        xs.push(x);
        let (z1, z2) = (normals.next(), normals.next());
        let eta_b = 0.05 * z1 + (0.04f64 - 0.0025).sqrt() * z2;
        if beta != 0.0 {
            records.push(
                json!({"subject": format!("s{i:03}"), "time": 0.0, "order": null,
                "source_row": row, "kind": "covariate_value", "covariate": "X", "value": x}),
            );
            row += 1;
        }
        let mut y = Vec::new();
        for &t in &TIMES {
            let value = 10.0 + beta * x + z1 + (0.5 + eta_b) * t + 0.3 * normals.next();
            y.push(value);
            records.push(
                json!({"subject": format!("s{i:03}"), "time": t, "order": null,
                "source_row": row, "kind": "observation", "value": value}),
            );
            row += 1;
        }
        reference.push(LinearGaussianSubject {
            design: TIMES.iter().map(|&t| vec![1.0, t]).collect(),
            y,
        });
    }
    let mut document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    if beta != 0.0 {
        document["covariates"] = json!([{"id": "X", "value": {"type": "numeric", "unit": "1",
            "lower": -10.0, "upper": 10.0}, "missingness": {"policy": "forbidden"}}]);
    }
    (reference, xs, population_of(&document))
}

fn lmm_plan(covariate: bool) -> ExecutableModelPlan {
    let mut document = read(LMM_MODEL);
    if covariate {
        let model = &mut document["scientific_model"];
        model["parameters"].as_array_mut().unwrap().push(json!(
            {"id": "BETA", "value": 0.0, "unit": {"symbol": "mg"}, "domain": "real", "role": "structural"}
        ));
        model["individual_parameters"][0]["expression"] = json!({"op": "add", "args": [
            {"op": "fixed", "id": "A"},
            {"op": "multiply", "args": [{"op": "fixed", "id": "BETA"}, {"op": "covariate", "id": "X"}]},
            {"op": "random_effect", "id": "ETA_A"}]});
    }
    compile(&document)
}

fn exact_config(max_iterations: usize, fixed_point_tolerance: f64) -> FitConfig {
    FitConfig {
        max_iterations,
        gradient_tolerance: 1e-13,
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        iterative_two_stage: Some(IterativeTwoStagePolicy {
            conditional_maximization_steps: 60,
            fixed_point_tolerance,
            ..IterativeTwoStagePolicy::default()
        }),
        ..FitConfig::default()
    }
}

/// `(A, B, beta, Omega, sigma^2)` of a reported model.
fn point_of(model: &Value) -> LinearGaussianCovariatePoint {
    let parameter = |id: &str| {
        model["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .and_then(|p| p["value"].as_f64())
    };
    let covariance = &model["random_effects"][0]["covariance"];
    LinearGaussianCovariatePoint {
        theta: vec![parameter("A").unwrap(), parameter("B").unwrap()],
        beta: parameter("BETA").unwrap_or(0.0),
        omega: (0..2)
            .map(|i| (0..2).map(|j| covariance[i][j].as_f64().unwrap()).collect())
            .collect(),
        sigma2: parameter("SIGMA_ADD").unwrap().powi(2),
    }
}

/// The largest relative difference between two points, Omega cells on the correlation scale.
fn difference(a: &LinearGaussianCovariatePoint, b: &LinearGaussianCovariatePoint) -> f64 {
    let mut worst: f64 = (a.beta - b.beta).abs() / b.beta.abs().max(1.0);
    for (x, y) in a.theta.iter().zip(&b.theta) {
        worst = worst.max((x - y).abs() / y.abs().max(1.0));
    }
    for i in 0..2 {
        for j in 0..2 {
            let scale = (b.omega[i][i] * b.omega[j][j]).sqrt();
            worst = worst.max((a.omega[i][j] - b.omega[i][j]).abs() / scale);
        }
    }
    worst.max((a.sigma2 - b.sigma2).abs() / b.sigma2)
}

fn linear_gaussian(covariate: bool) -> Value {
    let plan = lmm_plan(covariate);
    let (reference, xs, population) = lmm_data(40, if covariate { 0.8 } else { 0.0 }, 307);
    let policy = RuntimePolicy::default();
    let mut expected = point_of(&serde_json::to_value(&plan.model).unwrap());
    let mut sequence = Vec::new();
    for k in 1..=6 {
        expected = if covariate {
            reference_linear_gaussian_ecm_step_with_covariate(&reference, &xs, &expected)
        } else {
            let plain = reference_linear_gaussian_em_step(
                &reference,
                &LinearGaussianPoint {
                    theta: expected.theta.clone(),
                    omega: expected.omega.clone(),
                    sigma2: expected.sigma2,
                },
            );
            LinearGaussianCovariatePoint {
                theta: plain.theta,
                beta: 0.0,
                omega: plain.omega,
                sigma2: plain.sigma2,
            }
        };
        let result =
            fit_iterative_two_stage(&plan, &population, &policy, &exact_config(k, 1e-12)).unwrap();
        let got = point_of(&serde_json::to_value(&result.model).unwrap());
        sequence.push(
            json!({"iteration": k, "laplace_objective": result.objective,
                             "largest_relative_difference": difference(&got, &expected)}),
        );
    }
    let result =
        fit_iterative_two_stage(&plan, &population, &policy, &exact_config(3000, 1e-9)).unwrap();
    let point = point_of(&serde_json::to_value(&result.model).unwrap());
    let (loglik, d_theta, d_beta, d_omega, d_sigma2) =
        reference_linear_gaussian_marginal_score_with_covariate(&reference, &xs, &point);
    let mut scaled: Vec<f64> = vec![
        d_theta[0] * point.omega[0][0].sqrt(),
        d_theta[1] * point.omega[1][1].sqrt(),
        d_sigma2 * point.sigma2,
    ];
    if covariate {
        scaled.push(d_beta * point.omega[0][0].sqrt());
    } else {
        let plain = LinearGaussianPoint {
            theta: point.theta.clone(),
            omega: point.omega.clone(),
            sigma2: point.sigma2,
        };
        let (plain_loglik, ..) = reference_linear_gaussian_marginal_score(&reference, &plain);
        assert!((plain_loglik - loglik).abs() < 1e-9 * loglik.abs());
    }
    for i in 0..2 {
        for j in 0..2 {
            scaled.push(d_omega[i][j] * (point.omega[i][i] * point.omega[j][j]).sqrt());
        }
    }
    json!({
        "case": if covariate { "linear_gaussian_with_covariate" } else { "linear_gaussian" },
        "reference": if covariate { "ECM (GLS of the posterior means at the current Omega, then Omega and sigma^2)" } else { "EM" },
        "subjects": 40,
        "sequence": sequence,
        "fixed_point": {
            "stop": result.stop.name(),
            "iterations": result.iterations.len(),
            "regressed_coefficients": result.regressed_coefficients,
            "largest_scaled_marginal_score": scaled.iter().fold(0.0f64, |m, v| m.max(v.abs())),
            "laplace_objective": result.objective,
            "exact_negative_log_likelihood": -loglik,
        },
    })
}

/// A package with some population values moved by a factor (a far start).
fn far(path: &str, scales: &[(&str, f64)]) -> ModelPackage {
    let mut value = read(path);
    for parameter in value["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
    {
        let id = parameter["id"].as_str().unwrap().to_string();
        if let Some((_, scale)) = scales.iter().find(|(p, _)| *p == id) {
            parameter["value"] = (parameter["value"].as_f64().unwrap() * scale).into();
        }
    }
    load_model_package(&serde_json::to_vec(&value).unwrap())
        .unwrap()
        .package
}

fn stage(
    id: &str,
    optimizer: OptimizerKind,
    config: FitConfig,
    from: Option<&str>,
) -> StageRequest {
    StageRequest {
        id: id.into(),
        optimizer,
        config,
        from: from.map(String::from),
        on_failure: StageFailurePolicy::Stop,
        continuation: ContinuationPolicy::AllowFiniteSeed,
        transfer: Default::default(),
        latent_seed: LatentSeedPolicy::Use,
        latent_structure: Default::default(),
    }
}

fn handover(name: &str, package: ModelPackage, events: &str) -> Value {
    let population = population_of(&read(events));
    let policy = RuntimePolicy::default();
    let its_config = FitConfig {
        max_iterations: 50,
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        ..FitConfig::default()
    };
    let laplace_config = FitConfig {
        max_iterations: 200,
        ..FitConfig::default()
    };
    let compile = |p: &ModelPackage| p.compile();
    let run = |seed: LatentSeedPolicy| {
        let mut laplace = stage(
            "laplace",
            OptimizerKind::Rtr,
            laplace_config.clone(),
            Some("its"),
        );
        laplace.latent_seed = seed;
        run_pipeline(
            &package,
            &population,
            &policy,
            &PipelineRequest {
                schema_version: FIT_PIPELINE_REQUEST_SCHEMA.into(),
                stages: vec![
                    stage(
                        "its",
                        OptimizerKind::IterativeTwoStage,
                        its_config.clone(),
                        None,
                    ),
                    laplace,
                ],
            },
            &compile,
        )
        .unwrap()
    };
    let seeded = run(LatentSeedPolicy::Use);
    let cold = run(LatentSeedPolicy::Discard);
    let direct = fit_with_optimizer(
        OptimizerKind::Rtr,
        &package.compile().unwrap(),
        &population,
        &policy,
        &laplace_config,
    )
    .unwrap();
    let its = seeded
        .stage("its")
        .unwrap()
        .iterative_two_stage()
        .unwrap()
        .clone();
    let laplace_of = |result: &mantra_fit::pipeline::PipelineResult| {
        let fit = result
            .stage("laplace")
            .unwrap()
            .marginal_fit()
            .unwrap()
            .clone();
        let evaluations: u64 = fit.iterations.iter().map(|i| i.evaluations.objective).sum();
        json!({"objective": fit.objective, "converged": fit.converged,
               "iterations": fit.iterations.len(), "objective_evaluations": evaluations,
               "latent_seed": result.stages[1].transfer_in.as_ref().unwrap().latent_seed})
    };
    let direct_evaluations: u64 = direct
        .iterations
        .iter()
        .map(|i| i.evaluations.objective)
        .sum();
    json!({
        "case": name,
        "subjects": population.subjects.len(),
        "iterative_two_stage": {
            "stop": its.stop.name(),
            "iterations": its.iterations.len(),
            "laplace_trace": its.iterations.iter().map(|i| i.laplace_objective).collect::<Vec<_>>(),
            "final_laplace_objective": its.objective,
            "laplace_evaluations": its.laplace_evaluations,
            "surrogate_evaluations": its.surrogate_evaluations,
        },
        "laplace_from_seed": laplace_of(&seeded),
        "laplace_cold_after_stage": laplace_of(&cold),
        "direct_laplace": {"objective": direct.objective, "converged": direct.converged,
                           "iterations": direct.iterations.len(),
                           "objective_evaluations": direct_evaluations},
    })
}

fn main() {
    let oral = "validation/first_order_gaussian/fixtures/oral_combined.model.json";
    let report = json!({
        "schema": "mantra.iterative-two-stage-evidence/v1alpha1",
        "issue": 307,
        "oracles": [linear_gaussian(false), linear_gaussian(true)],
        "handover": [
            handover("oral_combined, CL x1.5, V x0.8",
                     far(oral, &[("CL", 1.5), ("V", 0.8)]),
                     "validation/first_order_gaussian/fixtures/oral.events.json"),
            handover("basic one-compartment, declared start",
                     far("validation/basic/fixtures/simple_initial.model.json", &[]),
                     "validation/basic/fixtures/simple_population.events.json"),
        ],
    });
    let dir = root().join("validation/iterative_two_stage/reports");
    std::fs::create_dir_all(&dir).unwrap();
    let mut bytes = serde_json::to_vec_pretty(&report).unwrap();
    bytes.push(b'\n');
    std::fs::write(dir.join("evidence.json"), bytes).unwrap();
    println!("wrote validation/iterative_two_stage/reports/evidence.json");
}
