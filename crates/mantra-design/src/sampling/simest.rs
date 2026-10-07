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
use mantra_fit::uncertainty::{estimate_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use std::collections::BTreeMap;

use super::report::{
    CovarianceStatus, ParameterRecovery, RecoveryStatistics, ReplicateDenominators,
    ReplicateOutcome, ReplicateStatus, RuntimeReport, ScheduleEvaluation, ScheduleSimulation,
    SimulationEstimationReport,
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

/// `task(0..count)` on `workers` independent workers, results in index order.
///
/// Each worker is a plain thread that owns a private pool of `threads_each` threads and runs its
/// share of the indices inside it, so whatever a task parallelizes on the ambient pool stays within
/// that worker's threads and no pool is built per task.
///
/// The workers are not tasks of one shared pool, because every replicate fit fans out in turn. A
/// rayon worker that waits on nested work keeps executing its own pool's queued jobs in the
/// meantime, so a pool whose queue holds the other replicates starts the next replicate on top of
/// the waiting one's stack: with 400 replicates on two threads the nesting reached 124 fits deep
/// and overflowed the worker stack. Here each private pool's queue holds one job, the worker's own
/// loop, so there is nothing to nest.
fn map_replicates<R: Send>(
    workers: usize,
    threads_each: usize,
    count: usize,
    task: impl Fn(usize) -> R + Sync,
) -> Result<Vec<R>> {
    let workers = workers.clamp(1, count.max(1));
    let pools = (0..workers)
        .map(|_| {
            mantra_engine::telemetry::counted_pool_builder()
                .num_threads(threads_each.max(1))
                .build()
                .map_err(|e| MantraError::Numerical(format!("thread pool: {e}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut slots: Vec<Option<R>> = (0..count).map(|_| None).collect();
    std::thread::scope(|scope| {
        let handles: Vec<_> = pools
            .iter()
            .map(|pool| {
                let (next, task) = (&next, &task);
                scope.spawn(move || {
                    pool.install(|| {
                        let mut done = Vec::new();
                        loop {
                            let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if index >= count {
                                break done;
                            }
                            done.push((index, task(index)));
                        }
                    })
                })
            })
            .collect();
        for handle in handles {
            match handle.join() {
                Ok(done) => {
                    for (index, value) in done {
                        slots[index] = Some(value);
                    }
                }
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
    });
    Ok(slots
        .into_iter()
        .map(|slot| slot.expect("every replicate index was claimed by exactly one worker"))
        .collect())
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
        let started = std::time::Instant::now();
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
        // Replicates are the outer axis: `workers` of them run at once, each inside a private
        // pool holding its share of the thread budget (one thread once there are at least as many
        // replicates as threads). The fits therefore run on their worker's ambient pool and
        // request no thread count of their own. A fit is bitwise independent of its thread count,
        // so the split changes no result.
        let budget = policy
            .num_threads
            .unwrap_or_else(rayon::current_num_threads)
            .max(1);
        let workers = budget.min(spec.replicates).max(1);
        let replicate_policy = RuntimePolicy {
            num_threads: None,
            ..policy.clone()
        };
        let outcomes: Vec<ReplicateOutcome> = map_replicates(
            workers,
            budget / workers,
            spec.replicates,
            |replicate| {
                let fail = |status, message: String| ReplicateOutcome {
                    replicate,
                    status,
                    estimates: None,
                    objective: None,
                    iterations: 0,
                    covariance: CovarianceStatus::NotAttempted,
                    fit_se_log: None,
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
                    &replicate_policy,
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
                        // Fit-reported SEs: only a converged fit is asked, and a failure is
                        // recorded (never turned into a hit or dropped).
                        let (covariance, fit_se_log, note) = if result.converged {
                            match estimate_parameter_uncertainty(
                                package,
                                &result,
                                &population,
                                &replicate_policy,
                                &ParameterUncertaintyRequest::default(),
                            ) {
                                Ok(report) => {
                                    let se: Vec<Option<f64>> = names
                                        .iter()
                                        .map(|n| {
                                            report
                                                .parameter_summaries
                                                .iter()
                                                .find(|s| &s.descriptor.parameter == n)
                                                .and_then(|s| s.coordinate.as_ref())
                                                .and_then(|c| c.standard_deviation)
                                                .filter(|v| v.is_finite() && *v > 0.0)
                                        })
                                        .collect();
                                    if se.iter().all(Option::is_some) {
                                        (
                                            CovarianceStatus::Succeeded,
                                            Some(se.into_iter().flatten().collect()),
                                            None,
                                        )
                                    } else {
                                        (
                                            CovarianceStatus::Failed,
                                            None,
                                            Some("the covariance report has no finite SE for a parameter".to_string()),
                                        )
                                    }
                                }
                                Err(e) => (CovarianceStatus::Failed, None, Some(e.to_string())),
                            }
                        } else {
                            (CovarianceStatus::NotAttempted, None, None)
                        };
                        ReplicateOutcome {
                            replicate,
                            status: if result.converged {
                                ReplicateStatus::Converged
                            } else {
                                ReplicateStatus::NotConverged
                            },
                            estimates,
                            objective: Some(result.objective),
                            iterations: result.iterations.len(),
                            covariance,
                            fit_se_log,
                            message: note,
                        }
                    }
                    Err(e) => fail(ReplicateStatus::FitError, e.to_string()),
                }
            },
        )?;

        let count = |s: ReplicateStatus| outcomes.iter().filter(|o| o.status == s).count();
        let denominators = ReplicateDenominators {
            requested: spec.replicates,
            converged: count(ReplicateStatus::Converged),
            not_converged: count(ReplicateStatus::NotConverged),
            fit_errors: count(ReplicateStatus::FitError),
            simulation_failures: count(ReplicateStatus::SimulationFailed),
            covariance_succeeded: outcomes
                .iter()
                .filter(|o| o.covariance == CovarianceStatus::Succeeded)
                .count(),
            covariance_failed: outcomes
                .iter()
                .filter(|o| o.covariance == CovarianceStatus::Failed)
                .count(),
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
                let converged_estimates: Vec<f64> = pick(true);
                let relative_bias = (!converged_estimates.is_empty()).then(|| {
                    converged_estimates
                        .iter()
                        .map(|v| v / value - 1.0)
                        .sum::<f64>()
                        / converged_estimates.len() as f64
                });
                let median_relative_bias = (!converged_estimates.is_empty()).then(|| {
                    let mut e: Vec<f64> = converged_estimates
                        .iter()
                        .map(|v| v / value - 1.0)
                        .collect();
                    e.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let m = e.len() / 2;
                    if e.len() % 2 == 1 {
                        e[m]
                    } else {
                        0.5 * (e[m - 1] + e[m])
                    }
                });
                // replicates whose fit-reported SE exists: (log error, se)
                let reported: Vec<(f64, f64)> = outcomes
                    .iter()
                    .filter_map(|o| {
                        let e = o.estimates.as_ref()?[p];
                        let se = o.fit_se_log.as_ref()?[p];
                        (e.is_finite() && e > 0.0).then(|| (e.ln() - truth_log, se))
                    })
                    .collect();
                let fit_hits = reported.iter().filter(|(e, se)| e.abs() <= z * se).count();
                let mean_fit_se = (!reported.is_empty()).then(|| {
                    reported.iter().map(|(_, se)| se).sum::<f64>() / reported.len() as f64
                });
                ParameterRecovery {
                    relative_bias,
                    median_relative_bias,
                    mean_fit_se,
                    sd_over_mean_fit_se: converged_only.sd.zip(mean_fit_se).map(|(a, b)| a / b),
                    mean_fit_interval_width: mean_fit_se.map(|se| 2.0 * z * se),
                    fit_coverage_all_requested: mean_fit_se
                        .map(|_| fit_hits as f64 / spec.replicates as f64),
                    fit_coverage_given_covariance: mean_fit_se
                        .map(|_| fit_hits as f64 / reported.len() as f64),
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
            runtime: RuntimeReport {
                wall_seconds: started.elapsed().as_secs_f64(),
                fit_iterations: outcomes.iter().map(|o| o.iterations).sum(),
            },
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

#[cfg(test)]
mod tests {
    use super::map_replicates;
    use rayon::prelude::*;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    thread_local! {
        static DEPTH: Cell<usize> = const { Cell::new(0) };
    }

    /// One "replicate": like a replicate fit, it waits on a thread pool of its own. Returns the
    /// number of replicates running on this thread's stack while it ran, itself included.
    fn waits_on_its_own_pool(deepest: &AtomicUsize) {
        let depth = DEPTH.with(|d| {
            d.set(d.get() + 1);
            d.get()
        });
        deepest.fetch_max(depth, Ordering::Relaxed);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| std::thread::sleep(std::time::Duration::from_millis(2)));
        DEPTH.with(|d| d.set(d.get() - 1));
    }

    #[test]
    fn replicates_are_returned_in_index_order() {
        let squares = map_replicates(3, 1, 50, |index| index * index).unwrap();
        assert_eq!(squares, (0..50).map(|i| i * i).collect::<Vec<_>>());
        assert_eq!(
            map_replicates(4, 1, 0, |index| index).unwrap(),
            Vec::<usize>::new()
        );
        assert_eq!(map_replicates(8, 2, 2, |index| index).unwrap(), vec![0, 1]);
    }

    /// A task's own parallel work runs on its worker's private pool, at that pool's width.
    #[test]
    fn a_task_sees_its_workers_private_pool() {
        let widths = map_replicates(2, 3, 8, |_| rayon::current_num_threads()).unwrap();
        assert_eq!(widths, vec![3; 8]);
    }

    /// The defect this replaces: a replicate that waits on nested work must not have another
    /// replicate started on top of it. With one private pool per worker the depth is one; the
    /// shared-pool control shows the same workload nesting, which is what overflowed the stack at
    /// 400 replicates.
    #[test]
    fn a_replicate_waiting_on_its_own_pool_is_never_nested_under_another() {
        let deepest = AtomicUsize::new(0);
        map_replicates(2, 1, 64, |_| waits_on_its_own_pool(&deepest)).unwrap();
        assert_eq!(deepest.load(Ordering::Relaxed), 1);

        let control = AtomicUsize::new(0);
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| {
                (0..64usize)
                    .into_par_iter()
                    .for_each(|_| waits_on_its_own_pool(&control))
            });
        assert!(
            control.load(Ordering::Relaxed) > 1,
            "the rayon control no longer nests replicates; this test no longer shows the defect"
        );
    }
}
