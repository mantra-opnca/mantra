//! Simulation-estimation of designs (issues #45, #49).
//!
//! Each design is materialized as the exact event document a study would run (every group at its
//! size). The same keyed replicates are simulated from the truth for every design (the same seed
//! and run id: the same random effects for the same subject ids, and each record's residual on its
//! own record-keyed stream where the record exists in both designs), each replicate is fitted with
//! the default `Rtr` from a start away from the truth, and every replicate stays in its
//! denominator: a failed simulation, a fit error, a non-converged fit, a failed covariance and a
//! boundary or runaway fit are counted and reported, never filtered.
//!
//! Recovery is reported on each parameter's chart coordinate (the log of a positive parameter, the
//! log-Cholesky coordinate of an Omega entry), the chart the design's information is stated in, so
//! the design-predicted standard error `sqrt(diag(G^-1))` and the empirical spread are comparable.
//! Each operator's prediction is reported (the request's and its comparators'), with the gain over
//! the baseline each predicts and the gain the replicates realize. A declared truth simulates the
//! replicates away from the design's local point; a declared timing perturbation takes each sample
//! at a keyed perturbed time, which the fit is given.

use mantra_data::{compile_event_document, CanonicalEventDocument, EventKind};
use mantra_engine::simulate::{simulate_subject_stochastic_record_keyed, SimulationConfig};
use mantra_engine::KeyedRng;
use mantra_fit::uncertainty::{estimate_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_manifolds::CovarianceChart;
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};

use super::report::{
    CovarianceStatus, DesignGain, DesignSimulation, OperatorPrediction, ParameterRecovery,
    RecoveryStatistics, ReplicateDenominators, ReplicateOutcome, ReplicateStatus, RuntimeReport,
    SimulationEstimationReport,
};
use super::request::{NamedDesign, RecoveryParameters, SimulationEstimationSpec};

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

/// A plan's coordinates on the recovery scale, in the report's parameter order.
fn coordinates(plan: &ExecutableModelPlan, which: RecoveryParameters) -> Result<Vec<f64>> {
    let mut out = plan.free_fixed_coordinates();
    if which == RecoveryParameters::All {
        out.extend(plan.free_residual_log_coordinates());
        out.extend(plan.free_omega_chart_point()?.coordinates()?);
    }
    Ok(out)
}

fn labels(plan: &ExecutableModelPlan, which: RecoveryParameters) -> Vec<String> {
    let mut out = plan.free_fixed_coordinate_labels();
    if which == RecoveryParameters::All {
        out.extend(plan.free_residual_coordinate_labels());
        for (a, b) in plan.omega_free_coordinate_entries() {
            out.push(format!("omega_log_cholesky_{a}_{b}"));
        }
    }
    out
}

fn statistics(errors: &[f64]) -> RecoveryStatistics {
    let n = errors.len();
    if n == 0 {
        return RecoveryStatistics {
            count: 0,
            bias: None,
            bias_mc_error: None,
            rmse: None,
            sd: None,
        };
    }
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

fn median(mut values: Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m = values.len() / 2;
    Some(if values.len() % 2 == 1 {
        values[m]
    } else {
        0.5 * (values[m - 1] + values[m])
    })
}

/// One operator's prediction for a design on the recovery parameters: `sqrt(diag)` and `ln det` of
/// the block of its inverse information.
pub(crate) struct Prediction {
    pub operator: String,
    pub se: Vec<f64>,
    pub log_det_covariance: f64,
}

/// A design to simulate: its label, its exact event document, its criterion and each operator's
/// prediction (the request's operator first).
pub(crate) struct DesignToSimulate {
    pub label: String,
    pub design: NamedDesign,
    pub document: CanonicalEventDocument,
    pub criterion: Option<f64>,
    pub predictions: Vec<Prediction>,
}

/// The realized document of one replicate: each observation moved by a keyed uniform draw in
/// `[-w, w]`, reflected into `(the subject's first dose, horizon_end)`, the records reordered by
/// time within their subject (a record keeps its `source_row`, so its residual stream).
fn perturb_times(
    document: &CanonicalEventDocument,
    half_width: f64,
    horizon_end: f64,
    spec: &SimulationEstimationSpec,
    replicate: usize,
) -> CanonicalEventDocument {
    let mut out = document.clone();
    let first_dose = |subject: &mantra_types::SubjectId| {
        document
            .records
            .iter()
            .filter(|r| &r.subject == subject && matches!(r.event, EventKind::Dose { .. }))
            .map(|r| r.time)
            .fold(f64::INFINITY, f64::min)
    };
    for record in out.records.iter_mut() {
        if !matches!(record.event, EventKind::Observation { .. }) {
            continue;
        }
        let mut rng = KeyedRng::new(
            spec.seed,
            spec.run_id.as_deref(),
            replicate,
            &record.subject.0,
            &format!("design_timing/row/{}", record.source_row),
        );
        let shift = (2.0 * rng.sample_uniform() - 1.0) * half_width;
        let lower = first_dose(&record.subject).min(record.time);
        let mut t = record.time + shift;
        if t <= lower {
            t = 2.0 * lower - t;
        }
        if t >= horizon_end {
            t = 2.0 * horizon_end - t;
        }
        record.time = t.clamp(
            lower + f64::EPSILON * horizon_end,
            horizon_end * (1.0 - f64::EPSILON),
        );
    }
    out.records.sort_by(|a, b| {
        a.subject
            .0
            .cmp(&b.subject.0)
            .then(a.time.partial_cmp(&b.time).unwrap())
            .then(a.source_row.cmp(&b.source_row))
    });
    out
}

/// `ln det` of the sample covariance of `rows` (each a replicate's estimates), when it has more
/// rows than columns and is positive definite.
fn log_det_sample_covariance(rows: &[Vec<f64>]) -> Option<f64> {
    let n = rows.len();
    let p = rows.first()?.len();
    if n <= p {
        return None;
    }
    let mean: Vec<f64> = (0..p)
        .map(|j| rows.iter().map(|r| r[j]).sum::<f64>() / n as f64)
        .collect();
    let c = nalgebra::DMatrix::from_fn(p, p, |i, j| {
        rows.iter()
            .map(|r| (r[i] - mean[i]) * (r[j] - mean[j]))
            .sum::<f64>()
            / (n - 1) as f64
    });
    let l = c.cholesky()?;
    Some(
        2.0 * (0..p)
            .map(|i| mantra_types::math::ln(l.l()[(i, i)]))
            .sum::<f64>(),
    )
}

/// A runaway or a collapse: a converged estimate of a log-scale coordinate more than this many nats
/// from the truth (a factor of `e^10`, about 22 000).
const RUNAWAY: f64 = 10.0;

/// A coordinate on a log scale: a fixed effect or residual scale on its log chart, or a diagonal
/// log-Cholesky coordinate (the log of an IIV standard deviation's factor).
fn on_log_scale(label: &str) -> bool {
    if let Some(cell) = label.strip_prefix("omega_log_cholesky_") {
        let mut parts = cell.split('_');
        return parts.next() == parts.next();
    }
    label.starts_with("log_")
}

pub(crate) fn simulate_and_estimate(
    package: &ModelPackage,
    truth: &ExecutableModelPlan,
    truth_source: String,
    horizon_end: f64,
    designs: &[DesignToSimulate],
    spec: &SimulationEstimationSpec,
    policy: &RuntimePolicy,
) -> Result<SimulationEstimationReport> {
    if let Some(timing) = &spec.timing {
        if !(timing.half_width.is_finite() && timing.half_width >= 0.0) {
            return Err(MantraError::Validation(
                "a timing perturbation's half_width must be finite and nonnegative".into(),
            ));
        }
    }
    if spec.replicates == 0 || !(spec.start_multiplier.is_finite() && spec.start_multiplier > 0.0) {
        return Err(MantraError::Validation(
            "simulation_estimation needs replicates >= 1 and a positive finite start_multiplier"
                .into(),
        ));
    }
    let z = z_value(spec.level)?;
    let names = labels(truth, spec.parameters);
    let truth_values = coordinates(truth, spec.parameters)?;
    let truth_all = coordinates(truth, RecoveryParameters::All)?;
    let labels_all = labels(truth, RecoveryParameters::All);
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
    for design in designs {
        let started = std::time::Instant::now();
        let population = compile_event_document(&design.document)?;
        let outcomes: Vec<ReplicateOutcome> = mantra_exec::map_outer(
            mantra_exec::Axis::Replicate,
            policy.num_threads,
            spec.replicates,
            |replicate| {
                let fail = |status, message: String| ReplicateOutcome {
                    replicate,
                    status,
                    estimates: None,
                    objective: None,
                    iterations: 0,
                    covariance: CovarianceStatus::NotAttempted,
                    fit_se: None,
                    boundary: false,
                    boundary_coordinates: Vec::new(),
                    message: Some(message),
                };
                // Simulate every subject on its record-keyed streams, at the realized times.
                let (mut data, realized) = match &spec.timing {
                    None => (design.document.clone(), None),
                    Some(timing) => {
                        let d = perturb_times(
                            &design.document,
                            timing.half_width,
                            horizon_end,
                            spec,
                            replicate,
                        );
                        match compile_event_document(&d) {
                            Ok(p) => (d, Some(p)),
                            Err(e) => {
                                return fail(
                                    ReplicateStatus::SimulationFailed,
                                    format!("the realized times do not compile: {e}"),
                                )
                            }
                        }
                    }
                };
                let simulated_population = realized.as_ref().unwrap_or(&population);
                for subject in &simulated_population.subjects {
                    let records = match simulate_subject_stochastic_record_keyed(
                        truth, subject, replicate, &config,
                    ) {
                        Ok(r) => r,
                        Err(e) => return fail(ReplicateStatus::SimulationFailed, e.to_string()),
                    };
                    for record in data
                        .records
                        .iter_mut()
                        .filter(|r| r.subject == subject.subject)
                    {
                        // A covariate measurement (issue #212) names its endpoint by its
                        // covariate, and may share its source row with a response.
                        let endpoint = match &record.event {
                            EventKind::CovariateMeasurement { covariate, .. } => {
                                Some(mantra_types::SemanticId(covariate.clone()))
                            }
                            _ => record.endpoint.clone(),
                        };
                        let source_row = record.source_row;
                        let value = match &mut record.event {
                            EventKind::Observation { value } => value,
                            EventKind::CovariateMeasurement {
                                value: Some(value), ..
                            } => value,
                            _ => continue,
                        };
                        {
                            let endpoint = truth.endpoint_index(endpoint.as_ref());
                            match records
                                .iter()
                                .find(|s| {
                                    s.source_row == source_row
                                        && endpoint.as_ref().is_ok_and(|endpoint| {
                                            truth
                                                .endpoint_index(s.endpoint.as_ref())
                                                .is_ok_and(|index| index == *endpoint)
                                        })
                                })
                                .and_then(|s| s.simulated_observation)
                            {
                                Some(y) => *value = y,
                                None => {
                                    return fail(
                                        ReplicateStatus::SimulationFailed,
                                        "an observation was not simulated".into(),
                                    )
                                }
                            }
                        }
                    }
                }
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
                        let fitted = match result.model.compile() {
                            Ok(f) => f,
                            Err(e) => {
                                return fail(
                                    ReplicateStatus::FitError,
                                    format!("the fitted model does not compile: {e}"),
                                )
                            }
                        };
                        let estimates = match coordinates(&fitted, spec.parameters) {
                            Ok(c) => c,
                            Err(e) => return fail(ReplicateStatus::FitError, e.to_string()),
                        };
                        // A runaway or a collapse: a coordinate on a log scale (a fixed effect,
                        // a residual scale, an IIV standard deviation) more than RUNAWAY nats
                        // from the truth, whichever parameters the recovery reports.
                        let boundary_coordinates: Vec<String> =
                            match coordinates(&fitted, RecoveryParameters::All) {
                                Ok(all) => all
                                    .iter()
                                    .zip(&truth_all)
                                    .zip(&labels_all)
                                    .filter(|((_, _), label)| on_log_scale(label))
                                    .filter(|((e, t), _)| (*e - *t).abs() > RUNAWAY)
                                    .map(|(_, label)| label.clone())
                                    .collect(),
                                Err(e) => return fail(ReplicateStatus::FitError, e.to_string()),
                            };
                        let runaway = !boundary_coordinates.is_empty();
                        let (covariance, fit_se, note) = if result.converged {
                            match estimate_parameter_uncertainty(
                                package,
                                &result,
                                &population,
                                policy,
                                &ParameterUncertaintyRequest::default(),
                            ) {
                                Ok(report) => {
                                    let summary = &report.coordinate_matrix_summary;
                                    let se: Option<Vec<f64>> =
                                        summary.covariance.as_ref().and_then(|c| {
                                            // The fit's coordinates are the population closures'
                                            // layout; the recovery parameters are its leading ones.
                                            (c.len() >= names.len()).then(|| {
                                                (0..names.len())
                                                    .map(|i| c[i][i].max(0.0).sqrt())
                                                    .collect::<Vec<f64>>()
                                            })
                                        });
                                    match se.filter(|s| s.iter().all(|v| v.is_finite() && *v > 0.0)) {
                                        Some(se) => (CovarianceStatus::Succeeded, Some(se), None),
                                        None => (CovarianceStatus::Failed, None, Some("the covariance has no finite positive SE for a recovery parameter".to_string())),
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
                            estimates: Some(estimates),
                            objective: Some(result.objective),
                            iterations: result.iterations.len(),
                            covariance,
                            fit_se,
                            boundary: result.converged && runaway,
                            boundary_coordinates: if result.converged {
                                boundary_coordinates
                            } else {
                                Vec::new()
                            },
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
            boundary_or_runaway: outcomes.iter().filter(|o| o.boundary).count(),
        };
        let summaries = names
            .iter()
            .enumerate()
            .map(|(p, name)| {
                let t = truth_values[p];
                let errors = |only_converged: bool| -> Vec<f64> {
                    outcomes
                        .iter()
                        .filter(|o| !only_converged || o.status == ReplicateStatus::Converged)
                        .filter_map(|o| o.estimates.as_ref().map(|e| e[p] - t))
                        .filter(|v| v.is_finite())
                        .collect()
                };
                let converged_only = statistics(&errors(true));
                let all_returned = statistics(&errors(false));
                let predicted_se = design
                    .predictions
                    .first()
                    .and_then(|pr| pr.se.get(p).copied());
                let hits = outcomes
                    .iter()
                    .filter(|o| {
                        o.status == ReplicateStatus::Converged
                            && o.estimates.as_ref().is_some_and(|e| {
                                predicted_se.is_some_and(|se| (e[p] - t).abs() <= z * se)
                            })
                    })
                    .count();
                let coverage = predicted_se.map(|_| hits as f64 / spec.replicates as f64);
                // Relative bias on the natural scale of a log coordinate.
                let natural: Vec<f64> = errors(true)
                    .iter()
                    .map(|e| mantra_types::math::exp(*e) - 1.0)
                    .collect();
                let is_log = name.starts_with("log_");
                let relative_bias = (is_log && !natural.is_empty())
                    .then(|| natural.iter().sum::<f64>() / natural.len() as f64);
                let median_relative_bias = if is_log { median(natural) } else { None };
                let reported: Vec<(f64, f64)> = outcomes
                    .iter()
                    .filter_map(|o| Some((o.estimates.as_ref()?[p] - t, o.fit_se.as_ref()?[p])))
                    .collect();
                let fit_hits = reported.iter().filter(|(e, se)| e.abs() <= z * se).count();
                let mean_fit_se = (!reported.is_empty()).then(|| {
                    reported.iter().map(|(_, se)| se).sum::<f64>() / reported.len() as f64
                });
                let predicted_by_operator = design
                    .predictions
                    .iter()
                    .filter_map(|pr| {
                        let se = *pr.se.get(p)?;
                        Some(OperatorPrediction {
                            operator: pr.operator.clone(),
                            predicted_se: se,
                            sd_over_predicted_se: converged_only.sd.map(|s| s / se),
                        })
                    })
                    .collect();
                ParameterRecovery {
                    predicted_by_operator,
                    parameter: name.clone(),
                    scale: if is_log {
                        "log".into()
                    } else if name.starts_with("omega_log_cholesky") {
                        "log_cholesky".into()
                    } else {
                        "chart".into()
                    },
                    sd_over_predicted_se: converged_only.sd.zip(predicted_se).map(|(s, p)| s / p),
                    coverage_mc_error: coverage
                        .map(|c| (c * (1.0 - c) / spec.replicates as f64).sqrt()),
                    coverage_all_requested: coverage,
                    relative_bias,
                    median_relative_bias,
                    sd_over_mean_fit_se: converged_only.sd.zip(mean_fit_se).map(|(a, b)| a / b),
                    mean_fit_interval_width: mean_fit_se.map(|se| 2.0 * z * se),
                    fit_coverage_all_requested: mean_fit_se
                        .map(|_| fit_hits as f64 / spec.replicates as f64),
                    fit_coverage_given_covariance: mean_fit_se
                        .map(|_| fit_hits as f64 / reported.len() as f64),
                    mean_fit_se,
                    predicted_se,
                    converged_only,
                    all_returned,
                }
            })
            .collect();
        let converged: Vec<Vec<f64>> = outcomes
            .iter()
            .filter(|o| o.status == ReplicateStatus::Converged)
            .filter_map(|o| o.estimates.clone())
            .filter(|e| e.iter().all(|v| v.is_finite()))
            .collect();
        out.push(DesignSimulation {
            predicted_log_det_covariance: design
                .predictions
                .iter()
                .map(|pr| (pr.operator.clone(), pr.log_det_covariance))
                .collect(),
            empirical_log_det_covariance: log_det_sample_covariance(&converged),
            label: design.label.clone(),
            design: design.design.clone(),
            criterion: design.criterion,
            denominators,
            runtime: RuntimeReport {
                wall_seconds: started.elapsed().as_secs_f64(),
                fit_iterations: outcomes.iter().map(|o| o.iterations).sum(),
            },
            replicates: outcomes,
            summaries,
        });
    }
    let p = names.len() as f64;
    let gains = match out.first() {
        Some(base) => out
            .iter()
            .skip(1)
            .map(|d| {
                let predicted = d
                    .predicted_log_det_covariance
                    .iter()
                    .filter_map(|(op, v)| {
                        let b = base
                            .predicted_log_det_covariance
                            .iter()
                            .find(|(o, _)| o == op)?
                            .1;
                        Some((op.clone(), b - v))
                    })
                    .collect();
                let empirical = base
                    .empirical_log_det_covariance
                    .zip(d.empirical_log_det_covariance)
                    .map(|(b, v)| b - v);
                let n = |s: &DesignSimulation| s.denominators.converged as f64;
                DesignGain {
                    design: d.label.clone(),
                    predicted,
                    empirical,
                    empirical_standard_error: empirical
                        .map(|_| (2.0 * p / (n(base) - 1.0) + 2.0 * p / (n(d) - 1.0)).sqrt()),
                }
            })
            .collect(),
        None => Vec::new(),
    };
    Ok(SimulationEstimationReport {
        spec: spec.clone(),
        parameters: names,
        truth: truth_values,
        truth_source,
        gains,
        designs: out,
        notes: vec![
            "Recovery is on each parameter's chart coordinate (the log of a positive parameter, the log-Cholesky coordinate of an Omega entry): the chart of the design's information.".into(),
            "predicted_se is sqrt(diag(G^-1)) of the criterion's information at the design and the local point (predicted_by_operator: of each operator's); for the eta-zero operator it ignores the random effects and is expected to be optimistic for a parameter with IIV.".into(),
            "coverage_all_requested counts every replicate without a converged estimate as a miss; boundary_or_runaway counts converged fits with a fixed effect, residual scale or IIV standard deviation more than 10 nats of its log from the truth (a runaway or a collapse), named per replicate in boundary_coordinates.".into(),
            "Every design is simulated from the same keyed replicates: the same random effects per subject id and the same residual draw per record where a record is shared.".into(),
        ],
    })
}

#[cfg(test)]
mod summary_tests {
    use super::{median, statistics};

    #[test]
    fn recovery_statistics_are_none_without_replicates_and_hand_computed_with_them() {
        let empty = statistics(&[]);
        assert_eq!(empty.count, 0);
        assert!(empty.bias.is_none() && empty.rmse.is_none() && empty.sd.is_none());
        assert!(empty.bias_mc_error.is_none());
        // One replicate: a bias and an RMSE, no spread.
        let one = statistics(&[-2.0]);
        assert_eq!((one.bias, one.rmse, one.sd), (Some(-2.0), Some(2.0), None));
        assert!(one.bias_mc_error.is_none());
        // Errors 1, 2, 6: mean 3, RMSE sqrt(41/3), SD sqrt(14/2), MC error SD / sqrt(3).
        let three = statistics(&[1.0, 2.0, 6.0]);
        assert_eq!(three.count, 3);
        assert_eq!(three.bias, Some(3.0));
        assert!((three.rmse.unwrap() - (41.0f64 / 3.0).sqrt()).abs() < 1e-15);
        assert!((three.sd.unwrap() - 7.0f64.sqrt()).abs() < 1e-15);
        assert!((three.bias_mc_error.unwrap() - (7.0f64 / 3.0).sqrt()).abs() < 1e-15);
    }

    #[test]
    fn the_median_is_the_middle_value_or_the_mean_of_the_middle_two() {
        assert_eq!(median(Vec::new()), None);
        assert_eq!(median(vec![5.0, 1.0, 3.0]), Some(3.0));
        assert_eq!(median(vec![4.0, 1.0, 3.0, 10.0]), Some(3.5));
    }
}
