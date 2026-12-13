//! Which grid orientation approximates the marginal likelihood better, and does it matter for an
//! estimate? (issue #252 follow-up: the optional `L_H^-T` factor beside the default lower Cholesky
//! factor of `H^-1`.)
//!
//! `agq_grid_factor_benchmark [--replicates N] [OUTPUT.json]` writes two sections, both paired on
//! identical data so the only difference is the factor:
//!
//! - `values`: for random-effect dimension 2, the per-subject error of the adaptive grid against the
//!   *true* integral (unwindowed full-domain Simpson, `support/agq_oracle.rs`) at several node counts,
//!   under both factors, across a grid of regimes (random-effect scale, residual SD, observations per
//!   subject);
//! - `calibration`: a weak/sparse two-effect simulation-estimation study: every dataset is fitted by
//!   `rtr` under `LaplaceContinuous`, the default grid and the other grid at the same node count, with
//!   bias, RMSE and Wald coverage from each fit's own declared observed-Hessian report.
//!
//! The decision rule is fixed in the plan and applied by `validation/scripts/agq_grid_factor.py`: the
//! other factor would be considered for the default only if it were lower-error in a clear majority of
//! paired subject comparisons and did not worsen bias or coverage. On-demand
//! (`just agq-grid-factor`), not part of `just validation`.

use mantra_types::math;
#[path = "support/agq_models.rs"]
mod agq_models;
#[path = "support/agq_oracle.rs"]
mod agq_oracle;

use agq_models::{plan, population, Config};
use agq_oracle::oracle_marginals;
use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{evaluate_population_with_approximation, simulate_subject};
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, OptimizerKind,
    ParameterUncertaintyRequest,
};
use mantra_model::{
    load_model_package, AgqSpec, GenericOdeSolverPolicy, GridFactor, MarginalApproximation,
    ModelPackage, RuntimePolicy,
};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

const OTHER: GridFactor = GridFactor::InverseTransposeCholesky;

fn factor_name(factor: GridFactor) -> &'static str {
    factor.name()
}

// ---- values against the true integral -----------------------------------------------------------

fn values() -> Value {
    let nodes = [2usize, 3, 4, 5, 7, 9];
    let policy = RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    };
    let mut regimes = Vec::new();
    for &omega_scale in &[1.0, 3.0, 6.0] {
        for &sigma_add in &[5.0, 25.0] {
            for &observations in &[2usize, 3] {
                regimes.push(Config {
                    kernel: "matrix_exponential",
                    q: 2,
                    endpoints: 1,
                    subjects: 8,
                    observations,
                    sigma_add,
                    omega_scale,
                });
            }
        }
    }
    let mut rows = Vec::new();
    for (index, config) in regimes.iter().enumerate() {
        let truth = plan(*config);
        let people = population(*config, &truth);
        let oracle = oracle_marginals(&truth, &people, false);
        for &n in &nodes {
            let mut per_factor = Vec::new();
            for factor in [GridFactor::default(), OTHER] {
                let approximation =
                    MarginalApproximation::from_spec(AgqSpec::new(n, factor)).unwrap();
                let evaluation = evaluate_population_with_approximation(
                    &truth,
                    &people,
                    &policy,
                    approximation,
                    None,
                    None,
                )
                .unwrap();
                per_factor.push(evaluation);
            }
            for (subject, exact) in &oracle {
                let nll = |evaluation: &mantra_engine::PopulationEvaluation| {
                    evaluation
                        .subjects
                        .iter()
                        .find(|s| &s.subject.0 == subject)
                        .map(|s| s.laplace_nll)
                };
                if let (Some(default), Some(other)) = (nll(&per_factor[0]), nll(&per_factor[1])) {
                    rows.push(json!({
                        "regime": index, "omega_scale": config.omega_scale, "sigma_add": config.sigma_add,
                        "observations": config.observations, "subject": subject, "nodes_per_dimension": n,
                        "error_default": default - exact, "error_other": other - exact,
                    }));
                }
            }
        }
        eprintln!("values regime {}/{} done", index + 1, regimes.len());
    }
    json!({
        "q": 2,
        "oracle": "unwindowed composite Simpson over [-9, 9]^2 of the exact marginal (mantra-reference Simpson primitive), 240 panels per axis (self-convergence against 480 panels is 1e-14 on the existing q = 2 value ladder)",
        "node_counts": nodes,
        "regimes": regimes.len(),
        "rows": rows,
    })
}

// ---- weak/sparse two-effect calibration ----------------------------------------------------------

const TRUE: [(&str, f64); 4] = [("KE", 0.25), ("K12", 0.60), ("K21", 0.40), ("SIGMA", 6.0)];
const TRUE_OMEGA: [[f64; 2]; 2] = [[0.4, 0.15], [0.15, 0.3]];
const SUBJECTS: usize = 40;
const OBSERVATIONS: usize = 5;

fn package(scale: f64) -> ModelPackage {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-factor-calibration",
            "parameters": [
                {"id": "KE", "value": TRUE[0].1 * scale, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "K12", "value": TRUE[1].1 * scale, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "K21", "value": TRUE[2].1 * scale, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": TRUE[3].1 * scale, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KE", "ETA_K12"],
                                "covariance": [[TRUE_OMEGA[0][0] * scale, TRUE_OMEGA[0][1] * scale],
                                               [TRUE_OMEGA[1][0] * scale, TRUE_OMEGA[1][1] * scale]]}],
            "individual_parameters": [
                {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}},
                {"id": "k12", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "K12"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K12"}}]}},
                {"id": "k21", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "K21"}}
            ],
            "components": [{
                "kind": "matrix_exponential", "id": "PK", "compartments": ["Central", "Periph"],
                "transfers": [{"from": "Central", "to": "Periph", "rate": "k12"},
                              {"from": "Periph", "to": "Central", "rate": "k21"}],
                "eliminations": [{"compartment": "Central", "rate": "ke"}],
                "dose_compartment": "Central"
            }],
            "endpoints": [{"id": "DV", "component": "PK",
                           "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
}

struct Lcg(u64);
impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

fn simulate(seed: u64) -> SegmentedPopulation {
    let truth = package(1.0).compile().unwrap();
    let mut rng = Lcg(seed);
    let l11 = TRUE_OMEGA[0][0].sqrt();
    let l21 = TRUE_OMEGA[1][0] / l11;
    let l22 = (TRUE_OMEGA[1][1] - l21 * l21).sqrt();
    let mut records = Vec::new();
    for index in 0..SUBJECTS {
        let name = format!("s{index:03}");
        let (z1, z2) = (rng.normal(), rng.normal());
        let eta = [l11 * z1, l21 * z1 + l22 * z2];
        let dose = EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(name.clone()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        };
        let mut skeleton = vec![dose.clone()];
        for k in 0..3usize {
            let time = [
                1.0 + 4.0 * rng.uniform(),
                4.0 + 6.0 * rng.uniform(),
                8.0 + 8.0 * rng.uniform(),
            ][k];
            skeleton.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: Some(SemanticId("DV".into())),
                subject: SubjectId(name.clone()),
                time,
                order: None,
                source_row: k + 1,
                event: EventKind::Observation { value: 0.0 },
            });
        }
        let subject = compile_events(&skeleton).unwrap().subjects.remove(0);
        let predictions =
            simulate_subject(&truth, &subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
        records.push(dose);
        for (k, prediction) in predictions.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: Some(SemanticId("DV".into())),
                subject: SubjectId(name.clone()),
                time: prediction.time,
                order: None,
                source_row: k + 1,
                event: EventKind::Observation {
                    value: prediction.prediction + TRUE[3].1 * rng.normal(),
                },
            });
        }
    }
    compile_events(&records).unwrap()
}

const NAMES: [&str; 7] = [
    "KE",
    "K12",
    "K21",
    "omega_KE",
    "omega_K12",
    "omega_cov",
    "SIGMA",
];

fn truth_vector() -> [f64; 7] {
    [
        TRUE[0].1,
        TRUE[1].1,
        TRUE[2].1,
        TRUE_OMEGA[0][0],
        TRUE_OMEGA[1][1],
        TRUE_OMEGA[0][1],
        TRUE[3].1,
    ]
}

#[derive(Clone, Default)]
struct Outcome {
    fit_ok: bool,
    report_ok: bool,
    estimates: [f64; 7],
    sds: [f64; 7],
    /// Why the fit or its report did not qualify (first reason), kept so a systematic failure is
    /// visible in the report instead of as a silent zero count.
    failure: Option<String>,
}

fn fit_one(population: &SegmentedPopulation, approximation: MarginalApproximation) -> Outcome {
    let start = package(0.7);
    let initial = start.compile().unwrap();
    let policy = RuntimePolicy {
        eta_tolerance: 1e-8,
        eta_max_iterations: 300,
        capture_subject_failures: false,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 200,
        marginal_approximation: approximation,
        ..FitConfig::default()
    };
    let fit = match fit_with_optimizer(OptimizerKind::Rtr, &initial, population, &policy, &config) {
        Ok(fit) => fit,
        Err(error) => {
            return Outcome {
                failure: Some(format!("fit error: {error}")),
                ..Outcome::default()
            }
        }
    };
    let mut outcome = Outcome {
        fit_ok: fit.converged,
        ..Outcome::default()
    };
    if !fit.converged {
        let last = fit.iterations.last();
        outcome.failure = Some(format!(
            "fit did not converge after {} iterations (last gradient norm {:?}, step {:?}, reason {:?})",
            fit.iterations.len(),
            last.map(|i| i.gradient_norm),
            last.map(|i| i.step),
            last.and_then(|i| i.rejection_reason)
        ));
    }
    let report = estimate_parameter_uncertainty(
        &start,
        &fit,
        population,
        &policy,
        &ParameterUncertaintyRequest::default(),
    );
    if let Err(error) = &report {
        outcome
            .failure
            .get_or_insert(format!("uncertainty report: {error}"));
    }
    if let Ok(report) = report {
        let find = |name: &str| {
            report
                .parameter_summaries
                .iter()
                .find(|s| s.descriptor.parameter == name)
        };
        let slots = [
            find("KE"),
            find("K12"),
            find("K21"),
            find("omega_variance[ETA_KE]"),
            find("omega_variance[ETA_K12]"),
            find("omega_covariance[ETA_K12,ETA_KE]")
                .or_else(|| find("omega_covariance[ETA_KE,ETA_K12]")),
            find("SIGMA"),
        ];
        if slots.iter().all(Option::is_some) {
            for (i, summary) in slots.iter().flatten().enumerate() {
                outcome.estimates[i] = summary.natural.estimate;
                outcome.sds[i] = summary.natural.standard_deviation.unwrap_or(f64::NAN);
            }
            outcome.report_ok = outcome.sds.iter().all(|v| v.is_finite() && *v > 0.0);
            if !outcome.report_ok {
                outcome
                    .failure
                    .get_or_insert("a non-finite or zero standard deviation".into());
            }
        } else {
            let missing: Vec<&str> = NAMES
                .iter()
                .zip(&slots)
                .filter(|(_, slot)| slot.is_none())
                .map(|(name, _)| *name)
                .collect();
            outcome
                .failure
                .get_or_insert(format!("report lacks {missing:?}"));
        }
    }
    outcome
}

/// A fit that "converged" to an estimate more than ten times (or less than a tenth of) the truth
/// for a positive parameter: a ridge of the likelihood, not an estimate, and its Wald interval is
/// meaningless. Reported beside the as-run summary, never removed from it.
fn degenerate(outcome: &Outcome) -> bool {
    let truth = truth_vector();
    outcome.fit_ok
        && [0usize, 1, 2, 3, 4, 6].iter().any(|&i| {
            let e = outcome.estimates[i];
            !e.is_finite() || e > 10.0 * truth[i] || e < truth[i] / 10.0
        })
}

fn summarize(outcomes: &[Outcome]) -> Value {
    let mut summary = summarize_core(outcomes);
    let kept: Vec<Outcome> = outcomes
        .iter()
        .filter(|o| !degenerate(o))
        .cloned()
        .collect();
    summary["degenerate_fits"] = json!(outcomes.iter().filter(|o| degenerate(o)).count());
    summary["excluding_degenerate"] = summarize_core(&kept);
    summary["replicate_estimates"] = json!(outcomes
        .iter()
        .map(|o| json!({"fit_ok": o.fit_ok, "report_ok": o.report_ok, "estimates": o.estimates, "sds": o.sds}))
        .collect::<Vec<_>>());
    summary
}

fn summarize_core(outcomes: &[Outcome]) -> Value {
    let truth = truth_vector();
    let total = outcomes.len() as f64;
    let mut parameters = serde_json::Map::new();
    for (index, name) in NAMES.iter().enumerate() {
        let usable: Vec<&Outcome> = outcomes
            .iter()
            .filter(|o| o.fit_ok && o.report_ok && o.estimates[index].is_finite())
            .collect();
        let n = usable.len() as f64;
        let rel: Vec<f64> = usable
            .iter()
            .map(|o| (o.estimates[index] - truth[index]) / truth[index])
            .collect();
        let bias = rel.iter().sum::<f64>() / n;
        let variance = rel.iter().map(|r| (r - bias).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
        let rmse = (rel.iter().map(|r| r * r).sum::<f64>() / n).sqrt();
        let median_bias = {
            let mut sorted = rel.clone();
            sorted.sort_by(f64::total_cmp);
            if sorted.is_empty() {
                f64::NAN
            } else {
                sorted[sorted.len() / 2]
            }
        };
        let covered = usable
            .iter()
            .filter(|o| (o.estimates[index] - truth[index]).abs() <= 1.959964 * o.sds[index])
            .count() as f64;
        parameters.insert(
            (*name).to_string(),
            json!({
                "truth": truth[index],
                "successful_fits": usable.len(),
                "relative_bias": bias,
                "median_relative_bias": median_bias,
                "relative_bias_mc_se": (variance / n).sqrt(),
                "relative_rmse": rmse,
                "coverage_95_successful_only": covered / n,
                "coverage_95_unconditional": covered / total,
                "coverage_95_unconditional_mc_se": ((covered / total) * (1.0 - covered / total) / total).sqrt(),
            }),
        );
    }
    json!({
        "replicates": outcomes.len(),
        "converged_fits": outcomes.iter().filter(|o| o.fit_ok).count(),
        "failed_or_unqualified": outcomes.iter().filter(|o| !(o.fit_ok && o.report_ok)).count(),
        "first_failure_reasons": outcomes.iter().filter_map(|o| o.failure.clone()).take(3).collect::<Vec<_>>(),
        "parameters": parameters,
    })
}

fn calibration(replicates: usize, nodes: usize) -> Value {
    let datasets: Vec<SegmentedPopulation> = (0..replicates)
        .map(|r| simulate(0xFAC70 + 1_000_003 * r as u64))
        .collect();
    let fits = [
        ("laplace", MarginalApproximation::LaplaceContinuous),
        (
            "default_factor",
            MarginalApproximation::from_spec(AgqSpec::new(nodes, GridFactor::default())).unwrap(),
        ),
        (
            "other_factor",
            MarginalApproximation::from_spec(AgqSpec::new(nodes, OTHER)).unwrap(),
        ),
    ];
    let mut summaries = serde_json::Map::new();
    let mut outcomes_by_fit: Vec<(&str, Vec<Outcome>)> = Vec::new();
    for (label, approximation) in fits {
        let started = std::time::Instant::now();
        let done = std::sync::atomic::AtomicUsize::new(0);
        let outcomes: Vec<Outcome> = mantra_exec::map_outer_items(
            mantra_exec::Axis::Replicate,
            None,
            &datasets,
            |population| {
                let outcome = fit_one(population, approximation);
                let finished = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if finished.is_multiple_of(10) {
                    eprintln!(
                        "calibration {label}: {finished}/{} fits, {:.0}s",
                        datasets.len(),
                        started.elapsed().as_secs_f64()
                    );
                }
                outcome
            },
        )
        .unwrap();
        let mut summary = summarize(&outcomes);
        summary["wall_seconds"] = json!(started.elapsed().as_secs_f64());
        eprintln!(
            "calibration {label}: converged {}",
            summary["converged_fits"]
        );
        summaries.insert(label.to_string(), summary);
        outcomes_by_fit.push((label, outcomes));
    }
    // Paired differences of the two grid fits on the same data.
    let (default, other) = (&outcomes_by_fit[1].1, &outcomes_by_fit[2].1);
    let truth = truth_vector();
    let mut paired = serde_json::Map::new();
    for (index, name) in NAMES.iter().enumerate() {
        let diffs: Vec<f64> = default
            .iter()
            .zip(other)
            .filter(|(a, b)| a.fit_ok && b.fit_ok && a.report_ok && b.report_ok)
            .map(|(a, b)| (b.estimates[index] - a.estimates[index]) / truth[index])
            .collect();
        let n = diffs.len() as f64;
        let mean = diffs.iter().sum::<f64>() / n;
        let sd =
            (diffs.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
        paired.insert(
            (*name).to_string(),
            json!({
                "pairs": diffs.len(),
                "mean_relative_difference_other_minus_default": mean,
                "mean_relative_difference_mc_se": sd / n.sqrt(),
                "max_abs_relative_difference": diffs.iter().fold(0.0_f64, |m, d| m.max(d.abs())),
            }),
        );
    }
    json!({
        "design": {"subjects": SUBJECTS, "observations_per_subject": OBSERVATIONS, "late_sparse_samples": false,
                   "true": {"KE": TRUE[0].1, "K12": TRUE[1].1, "K21": TRUE[2].1, "SIGMA": TRUE[3].1, "omega": TRUE_OMEGA}},
        "nodes_per_dimension": nodes,
        "factors": {"default": factor_name(GridFactor::default()), "other": factor_name(OTHER)},
        "optimizer": "rtr",
        "replicates": replicates,
        "interval": "95% Wald from each fit's own declared observed-Hessian uncertainty report",
        "fits": summaries,
        "paired_other_minus_default": paired,
    })
}

fn main() {
    let mut replicates = 200usize;
    let mut output: Option<String> = None;
    let mut values_from: Option<String> = None;
    let mut skip_calibration = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--replicates" => replicates = args.next().unwrap().parse().unwrap(),
            // Reuse a previously computed `values` section (the true-integral oracle is the slow part).
            "--values-from" => values_from = Some(args.next().unwrap()),
            "--skip-calibration" => skip_calibration = true,
            other => output = Some(other.to_string()),
        }
    }
    let values = match &values_from {
        Some(path) => serde_json::from_slice::<Value>(&std::fs::read(path).unwrap()).unwrap()
            ["values"]
            .clone(),
        None => {
            let computed = values();
            // Written as soon as it exists: a failure in the calibration must not discard the hour of oracle work.
            if let Some(path) = &output {
                let side = format!("{path}.values.json");
                std::fs::write(
                    &side,
                    serde_json::to_string_pretty(&json!({"values": computed})).unwrap() + "\n",
                )
                .unwrap();
            }
            computed
        }
    };
    let report = json!({
        "schema": "agq-grid-factor-benchmark/v1",
        "values": values,
        "calibration": if skip_calibration { Value::Null } else { calibration(replicates, 5) },
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match output {
        Some(path) => std::fs::write(path, text + "\n").unwrap(),
        None => println!("{text}"),
    }
}
