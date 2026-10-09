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

#[path = "support/agq_calibration_data.rs"]
mod agq_calibration_data;

use agq_calibration_data::{
    package, replicate_seed, simulate, start_values, Scenario, SCENARIOS, TRUE_KE,
};
use mantra_data::SegmentedPopulation;
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, OptimizerKind,
    ParameterUncertaintyRequest,
};
use mantra_model::{MarginalApproximation, RuntimePolicy};
use serde_json::{json, Value};

/// One fit's outcome on one dataset: the three natural-scale estimates and their Wald SDs.
#[derive(Clone, Default)]
struct Outcome {
    fit_ok: bool,
    report_ok: bool,
    estimates: [f64; 3],
    sds: [f64; 3],
}

fn fit_one(scenario: Scenario, population: &SegmentedPopulation, nodes: usize) -> Outcome {
    let (ke, sigma, omega) = start_values(scenario);
    let start = package(ke, sigma, omega);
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
            .map(|r| simulate(scenario, replicate_seed(r)))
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
