//! Simulation-estimation of observation schedules (issue #45).
//!
//! For each schedule the same keyed replicates are simulated from the truth model (the same seed,
//! run id and subject keys, so the same random effects and the same standardized residual draws
//! per subject and observation ordinal across schedules of equal `K`), each replicate is fitted
//! with the default `Rtr` optimizer from a start away from the truth, and every replicate stays
//! in its denominator: a failed simulation, a fit error and a non-converged fit are counted and
//! reported, never filtered.

use mantra_data::{compile_event_document, CanonicalEventDocument, EventKind};
use mantra_engine::simulate::{simulate_population_stochastic, SimulationConfig};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use rayon::prelude::*;
use std::collections::BTreeMap;

use super::report::{
    ParameterRecovery, RecoveryStatistics, ReplicateDenominators, ReplicateOutcome,
    ReplicateStatus, ScheduleEvaluation, ScheduleSimulation, SimulationEstimationReport,
};
use super::request::SimulationEstimationSpec;
use super::schedule::Materializer;

fn z_value(level: f64) -> Result<f64> {
    [
        (0.90, 1.6448536269514722),
        (0.95, 1.959963984540054),
        (0.99, 2.5758293035489004),
    ]
    .iter()
    .find(|(l, _)| (l - level).abs() < 1e-12)
    .map(|(_, z)| *z)
    .ok_or_else(|| {
        MantraError::Validation("simulation_estimation.level must be 0.90, 0.95 or 0.99".into())
    })
}

fn start_plan(package: &ModelPackage, multiplier: f64) -> Result<ExecutableModelPlan> {
    let mut start = package.clone();
    for parameter in &mut start.scientific_model.parameters {
        parameter.value *= multiplier;
    }
    start.compile()
}

fn statistics(values: &[f64], truth_log: f64) -> RecoveryStatistics {
    let n = values.len();
    if n == 0 {
        return RecoveryStatistics {
            count: 0,
            bias: None,
            bias_mc_error: None,
            rmse: None,
            sd: None,
        };
    }
    let errors: Vec<f64> = values.iter().map(|v| v.ln() - truth_log).collect();
    let mean = errors.iter().sum::<f64>() / n as f64;
    let rmse = (errors.iter().map(|e| e * e).sum::<f64>() / n as f64).sqrt();
    let sd = (n > 1).then(|| {
        (errors.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0)).sqrt()
    });
    RecoveryStatistics {
        count: n,
        bias: Some(mean),
        bias_mc_error: sd.map(|s| s / (n as f64).sqrt()),
        rmse: Some(rmse),
        sd,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_and_estimate(
    package: &ModelPackage,
    plan: &ExecutableModelPlan,
    materializer: &Materializer,
    schedules: &[(&str, &ScheduleEvaluation)],
    spec: &SimulationEstimationSpec,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<SimulationEstimationReport> {
    if spec.replicates == 0 || !(spec.start_multiplier.is_finite() && spec.start_multiplier > 0.0) {
        return Err(MantraError::Validation(
            "simulation_estimation needs replicates >= 1 and a positive finite start_multiplier"
                .into(),
        ));
    }
    let z = z_value(spec.level)?;
    let truth: Vec<(String, f64)> = plan
        .free_fixed_coordinate_labels()
        .iter()
        .map(|label| {
            let id = label.trim_start_matches("log_").to_string();
            let value = plan
                .fixed_parameter_values()
                .into_iter()
                .find(|(name, _)| *name == id)
                .map(|(_, v)| v)
                .unwrap_or(f64::NAN);
            (id, value)
        })
        .collect();
    let names: Vec<String> = truth.iter().map(|(n, _)| n.clone()).collect();
    let start = start_plan(package, spec.start_multiplier)?;
    let config = SimulationConfig {
        seed: spec.seed,
        replicates: spec.replicates,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: spec.run_id.clone(),
        capture_failures: true,
        ..SimulationConfig::default()
    };
    let fit_config = FitConfig {
        max_iterations: spec.max_iterations,
        ..FitConfig::default()
    };

    let mut out = Vec::new();
    for (label, schedule) in schedules {
        let document = materializer.materialize(&schedule.times)?;
        let population = compile_event_document(&document)?;
        let report =
            simulate_population_stochastic(plan, &population, &config, policy, model_hash)?;
        // (replicate) -> (subject, source_row) -> simulated observation
        let mut draws: Vec<BTreeMap<(String, usize), f64>> = vec![BTreeMap::new(); spec.replicates];
        for record in &report.records {
            if let (Some(y), Some(map)) = (
                record.simulated_observation,
                draws.get_mut(record.replicate),
            ) {
                map.insert((record.subject.0.clone(), record.source_row), y);
            }
        }
        let failed_replicates: std::collections::BTreeSet<usize> =
            report.failures.iter().map(|f| f.replicate).collect();
        let outcomes: Vec<ReplicateOutcome> = (0..spec.replicates)
            .into_par_iter()
            .map(|replicate| {
                let fail = |status, message: String| ReplicateOutcome {
                    replicate,
                    status,
                    estimates: None,
                    objective: None,
                    message: Some(message),
                };
                if failed_replicates.contains(&replicate) {
                    return fail(
                        ReplicateStatus::SimulationFailed,
                        "the replicate's simulation failed".into(),
                    );
                }
                let Some(data) = replicate_document(&document, &draws[replicate]) else {
                    return fail(
                        ReplicateStatus::SimulationFailed,
                        "an observation was not simulated".into(),
                    );
                };
                let population = match compile_event_document(&data) {
                    Ok(p) => p,
                    Err(e) => return fail(ReplicateStatus::FitError, e.to_string()),
                };
                match fit_with_optimizer(
                    OptimizerKind::Rtr,
                    &start,
                    &population,
                    policy,
                    &fit_config,
                ) {
                    Ok(result) => {
                        let estimates = result.model.compile().ok().map(|fitted| {
                            let values: BTreeMap<String, f64> =
                                fitted.fixed_parameter_values().into_iter().collect();
                            names
                                .iter()
                                .map(|n| values.get(n).copied().unwrap_or(f64::NAN))
                                .collect::<Vec<_>>()
                        });
                        ReplicateOutcome {
                            replicate,
                            status: if result.converged {
                                ReplicateStatus::Converged
                            } else {
                                ReplicateStatus::NotConverged
                            },
                            estimates,
                            objective: Some(result.objective),
                            message: None,
                        }
                    }
                    Err(e) => fail(ReplicateStatus::FitError, e.to_string()),
                }
            })
            .collect();

        let count = |s: ReplicateStatus| outcomes.iter().filter(|o| o.status == s).count();
        let denominators = ReplicateDenominators {
            requested: spec.replicates,
            converged: count(ReplicateStatus::Converged),
            not_converged: count(ReplicateStatus::NotConverged),
            fit_errors: count(ReplicateStatus::FitError),
            simulation_failures: count(ReplicateStatus::SimulationFailed),
        };
        let summaries = truth
            .iter()
            .enumerate()
            .map(|(p, (name, value))| {
                let pick = |only_converged: bool| -> Vec<f64> {
                    outcomes
                        .iter()
                        .filter(|o| !only_converged || o.status == ReplicateStatus::Converged)
                        .filter_map(|o| o.estimates.as_ref().map(|e| e[p]))
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .collect()
                };
                let truth_log = value.ln();
                let converged_only = statistics(&pick(true), truth_log);
                let all_returned = statistics(&pick(false), truth_log);
                let predicted_se = schedule.predicted_se.as_ref().map(|s| s[p]);
                let hits = outcomes
                    .iter()
                    .filter(|o| {
                        o.status == ReplicateStatus::Converged
                            && o.estimates.as_ref().is_some_and(|e| {
                                predicted_se
                                    .is_some_and(|se| (e[p].ln() - truth_log).abs() <= z * se)
                            })
                    })
                    .count();
                let coverage = predicted_se.map(|_| hits as f64 / spec.replicates as f64);
                ParameterRecovery {
                    parameter: name.clone(),
                    sd_over_predicted_se: converged_only.sd.zip(predicted_se).map(|(s, p)| s / p),
                    coverage_mc_error: coverage
                        .map(|c| (c * (1.0 - c) / spec.replicates as f64).sqrt()),
                    coverage_all_requested: coverage,
                    predicted_se,
                    converged_only,
                    all_returned,
                }
            })
            .collect();
        out.push(ScheduleSimulation {
            label: label.to_string(),
            times: schedule.times.clone(),
            denominators,
            replicates: outcomes,
            summaries,
        });
    }
    Ok(SimulationEstimationReport {
        spec: spec.clone(),
        parameters: names,
        truth: truth.iter().map(|(_, v)| *v).collect(),
        schedules: out,
        notes: vec![
            "Estimates are compared on the log scale, the chart of the information object.".into(),
            "predicted_se is sqrt(diag(G^-1)) of the individual expected FIM at eta=0; it does not marginalize the random effects, so it is expected to be optimistic when IIV is present.".into(),
            "coverage_all_requested counts every replicate without a converged estimate as a miss.".into(),
        ],
    })
}

/// The materialized document with each ordinary observation's value replaced by the replicate's
/// simulated one; `None` if any is missing.
fn replicate_document(
    document: &CanonicalEventDocument,
    draws: &BTreeMap<(String, usize), f64>,
) -> Option<CanonicalEventDocument> {
    let mut data = document.clone();
    for record in &mut data.records {
        if let EventKind::Observation { value } = &mut record.event {
            *value = *draws.get(&(record.subject.0.clone(), record.source_row))?;
        }
    }
    Some(data)
}
