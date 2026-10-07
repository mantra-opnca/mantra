//! Simulation-estimation calibration of the adaptive Gauss-Hermite objective against the one-node
//! Laplace objective (issue #252).
//!
//! `agq_calibration [--replicates N] [--nodes 5,9] [OUTPUT.json]` simulates `N` datasets from a
//! one-compartment model with a lognormal random effect on elimination, fits every dataset with the
//! default `rtr` optimizer once per approximation (`LaplaceContinuous` and each requested node
//! count) on the *same* data, and reports for the fixed effect, the random-effect variance and the
//! residual SD:
//!
//! - bias (relative, with Monte Carlo standard error) and RMSE,
//! - the coverage of the 95% Wald interval from that fit's own declared observed-Hessian
//!   uncertainty report (`AdaptiveGaussHermiteContinuous` curvature for an AGQ fit),
//!
//! under two denominators: **unconditional** (a failed fit or failed uncertainty report counts as
//! a miss and stays in `N`) and **successful-only** (the subset that converged with a qualified
//! report). Two scenarios: a *weak/sparse* one, where each subject has two noisy late samples and
//! the posterior is far from Gaussian, and a *near-Gaussian control* with rich, precise data, where
//! the approximations must agree. A difference in the control would be a bug, not a finding.
//!
//! On-demand (`just agq-calibration`), not part of `just validation`.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::simulate_subject;
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, OptimizerKind,
    ParameterUncertaintyRequest,
};
use mantra_model::{
    load_model_package, GenericOdeSolverPolicy, MarginalApproximation, ModelPackage, RuntimePolicy,
};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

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
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

#[derive(Clone, Copy)]
struct Scenario {
    name: &'static str,
    subjects: usize,
    observations: usize,
    omega: f64,
    sigma: f64,
    late_samples: bool,
}

const TRUE_KE: f64 = 0.25;

const SCENARIOS: [Scenario; 2] = [
    Scenario {
        name: "weak_sparse",
        subjects: 30,
        observations: 2,
        omega: 0.8,
        sigma: 18.0,
        late_samples: true,
    },
    Scenario {
        name: "near_gaussian_control",
        subjects: 30,
        observations: 8,
        omega: 0.05,
        sigma: 2.0,
        late_samples: false,
    },
];

fn package(ke: f64, sigma: f64, omega: f64) -> ModelPackage {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-calibration",
            "parameters": [
                {"id": "KE", "value": ke, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": sigma, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[omega]]}],
            "individual_parameters": [
                {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}}
            ],
            "components": [{
                "kind": "matrix_exponential", "id": "PK", "compartments": ["Central"], "transfers": [],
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

fn simulate(scenario: Scenario, seed: u64) -> SegmentedPopulation {
    let truth = package(TRUE_KE, scenario.sigma, scenario.omega)
        .compile()
        .unwrap();
    let mut rng = Lcg(seed);
    let mut records = Vec::new();
    for index in 0..scenario.subjects {
        let name = format!("s{index:03}");
        let eta = scenario.omega.sqrt() * rng.normal();
        let mut skeleton = vec![EventRecord {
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
        }];
        for k in 0..scenario.observations {
            let time = if scenario.late_samples {
                // Two noisy late-ish samples per subject.
                [1.0 + 5.0 * rng.uniform(), 6.0 + 8.0 * rng.uniform()][k % 2]
            } else {
                0.5 + 12.0 * (k as f64 + rng.uniform()) / scenario.observations as f64
            };
            skeleton.push(EventRecord {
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
            simulate_subject(&truth, &subject, &[eta], GenericOdeSolverPolicy::default()).unwrap();
        records.push(skeleton[0].clone());
        for (k, prediction) in predictions.iter().enumerate() {
            records.push(EventRecord {
                endpoint: Some(SemanticId("DV".into())),
                subject: SubjectId(name.clone()),
                time: prediction.time,
                order: None,
                source_row: k + 1,
                event: EventKind::Observation {
                    value: prediction.prediction + scenario.sigma * rng.normal(),
                },
            });
        }
    }
    compile_events(&records).unwrap()
}

/// One fit's outcome on one dataset: the three natural-scale estimates and their Wald SDs.
#[derive(Clone, Default)]
struct Outcome {
    fit_ok: bool,
    report_ok: bool,
    estimates: [f64; 3],
    sds: [f64; 3],
}

fn fit_one(scenario: Scenario, population: &SegmentedPopulation, nodes: usize) -> Outcome {
    let start = package(0.18, scenario.sigma * 0.7, scenario.omega * 0.6);
    let initial = start.compile().unwrap();
    let policy = RuntimePolicy {
        eta_tolerance: 1e-8,
        eta_max_iterations: 300,
        capture_subject_failures: false,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 200,
        marginal_approximation: MarginalApproximation::from_nodes(nodes).unwrap(),
        ..FitConfig::default()
    };
    let Ok(fit) = fit_with_optimizer(OptimizerKind::Rtr, &initial, population, &policy, &config)
    else {
        return Outcome::default();
    };
    let mut outcome = Outcome {
        fit_ok: fit.converged,
        ..Outcome::default()
    };
    if let Ok(report) = estimate_parameter_uncertainty(
        &start,
        &fit,
        population,
        &policy,
        &ParameterUncertaintyRequest::default(),
    ) {
        // KE, omega variance, residual SD, in the report's natural scale.
        let find = |kind: &str| {
            report
                .parameter_summaries
                .iter()
                .find(|s| format!("{:?}", s.descriptor.kind).contains(kind))
        };
        let slots = [
            find("FixedPositive"),
            find("OmegaVariance"),
            find("ResidualScale"),
        ];
        if let [Some(a), Some(b), Some(c)] = slots {
            for (i, summary) in [a, b, c].iter().enumerate() {
                outcome.estimates[i] = summary.natural.estimate;
                outcome.sds[i] = summary.natural.standard_deviation.unwrap_or(f64::NAN);
            }
            outcome.report_ok = outcome.sds.iter().all(|v| v.is_finite() && *v > 0.0);
        }
    }
    outcome
}

fn summarize(truth: [f64; 3], outcomes: &[Outcome]) -> Value {
    let names = ["KE", "omega_variance", "SIGMA"];
    let total = outcomes.len() as f64;
    let mut parameters = serde_json::Map::new();
    for (index, name) in names.iter().enumerate() {
        let usable: Vec<&Outcome> = outcomes
            .iter()
            .filter(|o| o.fit_ok && o.report_ok && o.estimates[index].is_finite())
            .collect();
        let n = usable.len() as f64;
        let rel: Vec<f64> = usable
            .iter()
            .map(|o| o.estimates[index] / truth[index] - 1.0)
            .collect();
        let bias = rel.iter().sum::<f64>() / n;
        let variance = rel.iter().map(|r| (r - bias).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
        let rmse = (rel.iter().map(|r| r * r).sum::<f64>() / n).sqrt();
        let covered = usable
            .iter()
            .filter(|o| (o.estimates[index] - truth[index]).abs() <= 1.959964 * o.sds[index])
            .count() as f64;
        let coverage_successful = covered / n;
        let coverage_unconditional = covered / total;
        let mc_se = |p: f64, m: f64| (p * (1.0 - p) / m).sqrt();
        parameters.insert(
            (*name).to_string(),
            json!({
                "truth": truth[index],
                "successful_fits": usable.len(),
                "relative_bias": bias,
                "relative_bias_mc_se": (variance / n).sqrt(),
                "relative_rmse": rmse,
                "coverage_95_successful_only": coverage_successful,
                "coverage_95_successful_only_mc_se": mc_se(coverage_successful, n),
                "coverage_95_unconditional": coverage_unconditional,
                "coverage_95_unconditional_mc_se": mc_se(coverage_unconditional, total),
            }),
        );
    }
    json!({
        "replicates": outcomes.len(),
        "converged_fits": outcomes.iter().filter(|o| o.fit_ok).count(),
        "qualified_reports": outcomes.iter().filter(|o| o.fit_ok && o.report_ok).count(),
        "failed_or_unqualified": outcomes.iter().filter(|o| !(o.fit_ok && o.report_ok)).count(),
        "parameters": parameters,
    })
}

fn main() {
    let mut replicates = 200usize;
    let mut node_counts = vec![5usize, 9];
    let mut output: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--replicates" => replicates = args.next().unwrap().parse().unwrap(),
            "--nodes" => {
                node_counts = args
                    .next()
                    .unwrap()
                    .split(',')
                    .map(|v| v.parse().unwrap())
                    .collect()
            }
            other => output = Some(other.to_string()),
        }
    }
    let mut approximations = vec![1usize];
    approximations.extend(node_counts);
    let mut scenarios = Vec::new();
    for scenario in SCENARIOS {
        let truth = [TRUE_KE, scenario.omega, scenario.sigma];
        let datasets: Vec<SegmentedPopulation> = (0..replicates)
            .map(|r| simulate(scenario, 0xCA11B + 1_000_003 * r as u64))
            .collect();
        let mut by_nodes = serde_json::Map::new();
        let mut per_replicate: Vec<(usize, Vec<Outcome>)> = Vec::new();
        for &nodes in &approximations {
            let started = std::time::Instant::now();
            let outcomes: Vec<Outcome> = mantra_exec::map_outer_items(
                mantra_exec::Axis::Replicate,
                None,
                &datasets,
                |population| fit_one(scenario, population, nodes),
            )
            .unwrap();
            let mut summary = summarize(truth, &outcomes);
            summary["nodes_per_dimension"] = json!(nodes);
            summary["objective"] = json!(if nodes == 1 {
                "LaplaceContinuous"
            } else {
                "AdaptiveGaussHermiteContinuous"
            });
            summary["wall_seconds"] = json!(started.elapsed().as_secs_f64());
            eprintln!("{} n={nodes}: {summary}", scenario.name);
            by_nodes.insert(nodes.to_string(), summary);
            per_replicate.push((nodes, outcomes));
        }
        // Paired differences against the one-node fit on the *same* data.
        let laplace = &per_replicate[0].1;
        let mut paired = serde_json::Map::new();
        for (nodes, outcomes) in per_replicate.iter().skip(1) {
            let mut row = serde_json::Map::new();
            for (index, name) in ["KE", "omega_variance", "SIGMA"].iter().enumerate() {
                let diffs: Vec<f64> = laplace
                    .iter()
                    .zip(outcomes)
                    .filter(|(a, b)| a.fit_ok && b.fit_ok && a.report_ok && b.report_ok)
                    .map(|(a, b)| (b.estimates[index] - a.estimates[index]) / truth[index])
                    .collect();
                let n = diffs.len() as f64;
                let mean = diffs.iter().sum::<f64>() / n;
                let sd = (diffs.iter().map(|d| (d - mean).powi(2)).sum::<f64>()
                    / (n - 1.0).max(1.0))
                .sqrt();
                row.insert(
                    (*name).to_string(),
                    json!({
                        "pairs": diffs.len(),
                        "mean_relative_difference_agq_minus_laplace": mean,
                        "mean_relative_difference_mc_se": sd / n.sqrt(),
                        "max_abs_relative_difference": diffs.iter().fold(0.0_f64, |m, d| m.max(d.abs())),
                    }),
                );
            }
            paired.insert(nodes.to_string(), Value::Object(row));
        }
        scenarios.push(json!({
            "name": scenario.name,
            "design": {"subjects": scenario.subjects, "observations_per_subject": scenario.observations,
                       "true_omega_variance": scenario.omega, "true_sigma": scenario.sigma, "true_ke": TRUE_KE,
                       "late_sparse_samples": scenario.late_samples},
            "fits": by_nodes,
            "paired_differences_vs_laplace": paired,
        }));
    }
    let report = json!({
        "schema": "agq-calibration/v1",
        "optimizer": "rtr",
        "replicates": replicates,
        "interval": "95% Wald from each fit's own declared observed-Hessian uncertainty report",
        "denominators": "unconditional: failed fits/reports count as a miss and stay in N; successful_only: converged fits with a qualified report",
        "scenarios": scenarios,
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match output {
        Some(path) => std::fs::write(path, text + "\n").unwrap(),
        None => println!("{text}"),
    }
}
