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
use mantra_engine::{KeyedRng, PredictionRecordState};
use mantra_fit::population_prior::PopulationPriorDocument;
use mantra_fit::uncertainty::{estimate_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_manifolds::CovarianceChart;
use mantra_model::{
    labels_of, ChartBlock, ChartCoordinate, ChartLaw, ExecutableModelPlan, ModelPackage,
    ParameterDomain, RuntimePolicy,
};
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

/// What each of [`coordinates`] moves and on which scale.
fn chart(plan: &ExecutableModelPlan, which: RecoveryParameters) -> Vec<ChartCoordinate> {
    plan.chart_coordinates(match which {
        RecoveryParameters::FixedEffects => &[ChartBlock::Fixed],
        RecoveryParameters::All => &[ChartBlock::Fixed, ChartBlock::Residual, ChartBlock::Omega],
    })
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
        if !matches!(
            record.event,
            EventKind::Observation { .. } | EventKind::CensoredObservation { .. }
        ) {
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
    Some(mantra_engine::dense::Factor::of(&c)?.log_determinant())
}

/// A runaway or a collapse: a converged estimate of a log-scale coordinate more than this many nats
/// from the truth (a factor of `e^10`, about 22 000).
const RUNAWAY: f64 = 10.0;

/// Whether a coordinate is measured in nats, as [`RUNAWAY`] is: the log of a parameter or of its
/// distance to a declared bound, or a diagonal log-Cholesky entry (the log of an IIV standard
/// deviation's factor).
fn is_in_nats(coordinate: &ChartCoordinate) -> bool {
    matches!(
        coordinate.law,
        ChartLaw::Domain(
            ParameterDomain::Positive
                | ParameterDomain::GreaterThan { .. }
                | ParameterDomain::LessThan { .. }
        ) | ChartLaw::LogStandardDeviation
            | ChartLaw::LogFactorDiagonal
    )
}

/// The name of a coordinate's recovery scale.
fn recovery_scale(coordinate: &ChartCoordinate) -> &'static str {
    match coordinate.law {
        ChartLaw::Domain(ParameterDomain::Positive) => "log",
        ChartLaw::Domain(ParameterDomain::GreaterThan { .. }) => "log_shifted",
        ChartLaw::Domain(ParameterDomain::LessThan { .. }) => "log_reflected",
        ChartLaw::LogStandardDeviation | ChartLaw::LogFactorDiagonal | ChartLaw::FactorEntry => {
            "log_cholesky"
        }
        ChartLaw::Domain(
            ParameterDomain::Real | ParameterDomain::Nonnegative | ParameterDomain::Bounded { .. },
        )
        | ChartLaw::LogGap
        | ChartLaw::LogWeightRatio => "chart",
    }
}

/// `estimate / truth - 1` of the parameter two values of its coordinate stand for, where the
/// recovery reports one: a parameter on a log, shifted-log or reflected-log chart.
fn relative_error(coordinate: &ChartCoordinate, estimate: f64, truth: f64) -> Option<f64> {
    match coordinate.law {
        // The ratio of two exponentials, without forming either.
        ChartLaw::Domain(ParameterDomain::Positive) => {
            Some(mantra_types::math::exp(estimate - truth) - 1.0)
        }
        ChartLaw::Domain(
            ParameterDomain::GreaterThan { .. } | ParameterDomain::LessThan { .. },
        ) => {
            let truth = coordinate.natural(truth).filter(|value| *value != 0.0)?;
            Some(coordinate.natural(estimate)? / truth - 1.0)
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_and_estimate(
    package: &ModelPackage,
    truth: &ExecutableModelPlan,
    truth_source: String,
    horizon_end: f64,
    designs: &[DesignToSimulate],
    spec: &SimulationEstimationSpec,
    analysis_prior: Option<&PopulationPriorDocument>,
    template: &mantra_data::CanonicalEventDocument,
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
    // A prior that cannot serve is refused before any replicate, never counted as every
    // replicate's failure: the analysis prior must resolve against the plan and report a point;
    // the generating prior must be proper and drawable.
    if let Some(document) = analysis_prior {
        mantra_fit::population_prior::refuse_hierarchical(
            document,
            "simulation-estimation's MAP fits",
        )?;
        mantra_fit::population_prior::check_population_prior(document, truth)?;
    }
    if let Some(document) = spec.generating_prior.as_deref() {
        mantra_fit::population_prior::population_prior_draw(document, truth, spec.seed, 0)
            .map_err(|e| MantraError::Validation(format!("the generating prior: {e}")))?;
    }
    // A posterior decision reads a posterior: the analysis prior's MAP and its local Gaussian.
    let decision = match &spec.decision {
        None => None,
        Some(declared) => {
            if analysis_prior.is_none() {
                return Err(MantraError::Unsupported(format!(
                    "decision {}: a posterior decision needs a posterior; declare the request's \
                     analysis_prior, whose MAP and posterior_local covariance the decision reads \
                     (without one each replicate is a likelihood fit, which has no posterior \
                     probability)",
                    declared.id
                )));
            }
            Some(super::decision::ResolvedDecision::resolve(
                declared, truth, template,
            )?)
        }
    };
    // A fixed-design posterior study samples the analysis prior's posterior.
    let sampling =
        match (&spec.posterior_sampling, analysis_prior) {
            (None, _) => {
                if let Some(sampler) = spec.posterior_sampler {
                    return Err(MantraError::Validation(format!(
                    "simulation_estimation.posterior_sampler `{}` names the sampler of a posterior \
                     study; declare its rules in posterior_sampling",
                    sampler.name()
                )));
                }
                None
            }
            (Some(_), None) => return Err(MantraError::Unsupported(
                "a posterior study samples the posterior under the analysis prior; declare the \
                 request's analysis_prior"
                    .into(),
            )),
            (Some(rules), Some(prior)) => {
                // The sampler is declared, never defaulted: the two samplers' samples differ.
                let sampler = spec.posterior_sampler.ok_or_else(|| {
                    MantraError::Validation(
                    "simulation_estimation.posterior_sampling needs posterior_sampler, `nuts` or \
                     `metropolis-gibbs`: a posterior study's sampler is declared, never defaulted"
                        .into(),
                )
                })?;
                rules.validate_for(sampler.name())?;
                // The sampler's target refuses what every replicate would (a coordinate no factor
                // covers: a sampler has no default density), so it is built once before any.
                if let Some(first) = designs.first() {
                    let population = compile_event_document(&first.document)?;
                    mantra_fit::posterior_sampling::PosteriorTarget::new(
                        truth,
                        &population,
                        policy,
                        prior,
                        "a fixed-design posterior study",
                    )?;
                }
                Some((sampler, rules, prior))
            }
        };
    let decision = decision.map(|mut d| {
        if let Some((sampler, _, _)) = sampling {
            d.approximation = super::posterior_study::sampled_posterior_approximation(sampler);
        }
        d
    });
    let z = z_value(spec.level)?;
    let recovered = chart(truth, spec.parameters);
    let names = labels_of(&recovered);
    let truth_values = coordinates(truth, spec.parameters)?;
    let truth_all = coordinates(truth, RecoveryParameters::All)?;
    let chart_all = chart(truth, RecoveryParameters::All);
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
        population_prior: analysis_prior.map(|d| Box::new(d.clone())),
        ..FitConfig::default()
    };
    // Each replicate's truth: the declared one, or a keyed draw of the generating prior (the
    // same draw for a replicate in every design, as its random effects and residuals are).
    let generating = spec.generating_prior.as_deref();
    let replicate_truth = |replicate: usize| -> Result<std::borrow::Cow<'_, ExecutableModelPlan>> {
        match generating {
            None => Ok(std::borrow::Cow::Borrowed(truth)),
            Some(document) => Ok(std::borrow::Cow::Owned(
                mantra_fit::population_prior::population_prior_draw(
                    document, truth, spec.seed, replicate,
                )?
                .0,
            )),
        }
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
                    truth: None,
                    decision: None,
                    posterior_sample: None,
                };
                let truth = match replicate_truth(replicate) {
                    Ok(t) => t,
                    Err(e) => {
                        return fail(
                            ReplicateStatus::SimulationFailed,
                            format!("the generating prior's draw failed: {e}"),
                        )
                    }
                };
                let truth: &ExecutableModelPlan = &truth;
                // A drawn truth is recorded; the declared one is the report's.
                let (own_truth, own_truth_all) = match generating {
                    None => (None, None),
                    Some(_) => match (
                        coordinates(truth, spec.parameters),
                        coordinates(truth, RecoveryParameters::All),
                    ) {
                        (Ok(t), Ok(a)) => (Some(t), Some(a)),
                        (Err(e), _) | (_, Err(e)) => {
                            return fail(ReplicateStatus::SimulationFailed, e.to_string())
                        }
                    },
                };
                let fail = |status, message: String| ReplicateOutcome {
                    truth: own_truth.clone(),
                    decision: decision.as_ref().map(|d| {
                        d.decide(
                            truth,
                            Err(message.clone()),
                            truth,
                            spec.seed,
                            spec.run_id.as_deref(),
                            replicate,
                        )
                    }),
                    ..fail(status, message)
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
                        if !matches!(
                            record.event,
                            EventKind::Observation { .. }
                                | EventKind::CensoredObservation { .. }
                                | EventKind::CovariateMeasurement { value: Some(_), .. }
                        ) {
                            continue;
                        }
                        let endpoint = truth.endpoint_index(endpoint.as_ref());
                        let simulated = records.iter().find(|s| {
                            s.source_row == source_row
                                && endpoint.as_ref().is_ok_and(|endpoint| {
                                    truth
                                        .endpoint_index(s.endpoint.as_ref())
                                        .is_ok_and(|index| index == *endpoint)
                                })
                        });
                        let Some((state, y)) = simulated
                            .and_then(|s| Some((s.record_state, s.simulated_observation?)))
                        else {
                            return fail(
                                ReplicateStatus::SimulationFailed,
                                "an observation was not simulated".into(),
                            );
                        };
                        match &mut record.event {
                            EventKind::Observation { value }
                            | EventKind::CovariateMeasurement {
                                value: Some(value), ..
                            } => *value = y,
                            // A slot under a declared limit (issue #51) is reported as its value,
                            // or stays the event below the limit it carries.
                            event => {
                                if state == PredictionRecordState::Observed {
                                    *event = EventKind::Observation { value: y };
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
                                    .zip(own_truth_all.as_ref().unwrap_or(&truth_all))
                                    .zip(&chart_all)
                                    .filter(|((_, _), coordinate)| is_in_nats(coordinate))
                                    .filter(|((e, t), _)| (*e - *t).abs() > RUNAWAY)
                                    .map(|(_, coordinate)| coordinate.label.clone())
                                    .collect(),
                                Err(e) => return fail(ReplicateStatus::FitError, e.to_string()),
                            };
                        let runaway = !boundary_coordinates.is_empty();
                        // The local posterior's fixed-effect block, where it is qualified.
                        let mut posterior_block: std::result::Result<Vec<Vec<f64>>, String> =
                            Err("the fit did not converge".into());
                        let fixed = fitted.free_fixed_coordinates().len();
                        let (covariance, fit_se, note) = if result.converged {
                            match estimate_parameter_uncertainty(
                                package,
                                &result,
                                &population,
                                policy,
                                &ParameterUncertaintyRequest::default(),
                            ) {
                                Ok(report) => {
                                    // Under an analysis prior the estimate is a MAP and its
                                    // standard errors are the posterior's local approximation,
                                    // never the likelihood block relabelled.
                                    let summary = match &report.posterior_local {
                                        Some(posterior) => &posterior.coordinate_matrix_summary,
                                        None => &report.coordinate_matrix_summary,
                                    };
                                    posterior_block = match &report.posterior_local {
                                        None => Err("no posterior_local report".into()),
                                        Some(p) if p.metric_spectrum.outcome
                                            != mantra_fit::metric_spectrum::MetricOutcome::PositiveDefinite =>
                                        {
                                            Err(format!(
                                                "posterior_local is not qualified: its metric is {:?}",
                                                p.metric_spectrum.outcome
                                            ))
                                        }
                                        Some(_) => match summary.covariance.as_ref() {
                                            Some(c) if c.len() >= fixed => Ok(c[..fixed]
                                                .iter()
                                                .map(|row| row[..fixed].to_vec())
                                                .collect()),
                                            _ => Err("posterior_local has no covariance".into()),
                                        },
                                    };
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
                                Err(e) => {
                                    posterior_block = Err(e.to_string());
                                    (CovarianceStatus::Failed, None, Some(e.to_string()))
                                }
                            }
                        } else {
                            (CovarianceStatus::NotAttempted, None, None)
                        };
                        // The posterior study samples from the replicate's MAP.
                        let sampled = sampling.map(|(sampler, rules, prior)| {
                            super::posterior_study::sample_replicate(
                                sampler,
                                rules,
                                prior,
                                &fitted,
                                &population,
                                policy,
                                spec.run_id.as_deref(),
                                replicate,
                            )
                        });
                        let replicate_decision = decision.as_ref().map(|d| match &sampled {
                            Some((ledger, sample)) => d.decide_from_sample(
                                &fitted,
                                sample
                                    .as_ref()
                                    .ok_or_else(|| ledger.error.clone().unwrap_or_default()),
                                truth,
                            ),
                            None => d.decide(
                                &fitted,
                                posterior_block
                                    .as_ref()
                                    .map(|b| b.as_slice())
                                    .map_err(|e| e.clone()),
                                truth,
                                spec.seed,
                                spec.run_id.as_deref(),
                                replicate,
                            ),
                        });
                        let posterior_sample = sampled.map(|(ledger, _)| ledger);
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
                            truth: own_truth.clone(),
                            decision: replicate_decision,
                            posterior_sample,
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
        let summaries = recovered
            .iter()
            .enumerate()
            .map(|(p, coordinate)| {
                let truth_of =
                    |o: &ReplicateOutcome| o.truth.as_ref().map_or(truth_values[p], |t| t[p]);
                let errors = |only_converged: bool| -> Vec<f64> {
                    outcomes
                        .iter()
                        .filter(|o| !only_converged || o.status == ReplicateStatus::Converged)
                        .filter_map(|o| o.estimates.as_ref().map(|e| e[p] - truth_of(o)))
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
                                predicted_se.is_some_and(|se| (e[p] - truth_of(o)).abs() <= z * se)
                            })
                    })
                    .count();
                let coverage = predicted_se.map(|_| hits as f64 / spec.replicates as f64);
                let relative: Vec<f64> = outcomes
                    .iter()
                    .filter(|o| o.status == ReplicateStatus::Converged)
                    .filter_map(|o| {
                        relative_error(coordinate, o.estimates.as_ref()?[p], truth_of(o))
                    })
                    .filter(|v| v.is_finite())
                    .collect();
                let relative_bias = (!relative.is_empty())
                    .then(|| relative.iter().sum::<f64>() / relative.len() as f64);
                let median_relative_bias = median(relative);
                let reported: Vec<(f64, f64)> = outcomes
                    .iter()
                    .filter_map(|o| {
                        Some((
                            o.estimates.as_ref()?[p] - truth_of(o),
                            o.fit_se.as_ref()?[p],
                        ))
                    })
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
                    parameter: coordinate.label.clone(),
                    target: Some(coordinate.target.clone()),
                    scale: recovery_scale(coordinate).into(),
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
        // Under drawn truths the spread of the estimates holds the truths' own: the errors'.
        let converged: Vec<Vec<f64>> = outcomes
            .iter()
            .filter(|o| o.status == ReplicateStatus::Converged)
            .filter_map(|o| match (&o.estimates, &o.truth) {
                (Some(e), Some(t)) => Some(e.iter().zip(t).map(|(a, b)| a - b).collect()),
                (Some(e), None) => Some(e.clone()),
                _ => None,
            })
            .filter(|e: &Vec<f64>| e.iter().all(|v| v.is_finite()))
            .collect();
        let decision_summary = decision.as_ref().map(|d| {
            let decisions: Vec<super::decision::ReplicateDecision> = outcomes
                .iter()
                .map(|o| {
                    o.decision
                        .clone()
                        .unwrap_or_else(|| super::decision::ReplicateDecision {
                            action: super::decision::DecisionAction::NoPosterior,
                            probability_lower: None,
                            probability_upper: None,
                            monte_carlo_se: None,
                            failed_draws: 0,
                            truth_value: f64::NAN,
                            truth_condition: false,
                            message: o.message.clone(),
                        })
                })
                .collect();
            d.summarize(&decisions, generating.is_some())
        });
        let posterior_study = sampling.map(|(sampler, _, _)| {
            super::posterior_study::summarize(
                sampler,
                &outcomes
                    .iter()
                    .map(|o| o.posterior_sample.clone())
                    .collect::<Vec<_>>(),
            )
        });
        out.push(DesignSimulation {
            decision: decision_summary,
            posterior_study,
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
    let mut prior_notes: Vec<String> = Vec::new();
    if analysis_prior.is_some() {
        prior_notes.push("Every replicate is fitted under the analysis prior: its estimate is the MAP of map(LaplaceContinuous), and fit_se is posterior_local's (the inverse of the likelihood metric plus the prior's exact Hessian), so fit coverage is that of a local posterior interval, a frequentist property of a Bayesian interval at the truth; predicted_se is the approximate posterior precision's.".into());
    }
    if spec.generating_prior.is_some() {
        prior_notes.push("Each replicate's truth is a keyed draw of the generating prior (the same draw in every design), recorded per replicate; bias, RMSE, coverage and the empirical covariance are of the errors against each replicate's own truth, averaged over the generating distribution, never a fixed-truth property.".into());
    }
    let digest = |d: &PopulationPriorDocument| d.digest().ok();
    Ok(SimulationEstimationReport {
        spec: spec.clone(),
        parameters: names,
        truth: truth_values,
        truth_source,
        inference: analysis_prior.map(|_| {
            "map(LaplaceContinuous) by rtr under the analysis prior; standard errors from posterior_local".to_string()
        }),
        analysis_prior_digest: analysis_prior.and_then(digest),
        generating_prior_digest: spec.generating_prior.as_deref().and_then(digest),
        gains,
        designs: out,
        notes: [

            "Recovery is on each parameter's chart coordinate (the log of a positive parameter, the log-Cholesky coordinate of an Omega entry): the chart of the design's information.".into(),
            "predicted_se is sqrt(diag(G^-1)) of the criterion's information at the design and the local point (predicted_by_operator: of each operator's); for the eta-zero operator it ignores the random effects and is expected to be optimistic for a parameter with IIV.".into(),
            "coverage_all_requested counts every replicate without a converged estimate as a miss; boundary_or_runaway counts converged fits with a fixed effect, residual scale or IIV standard deviation more than 10 nats of its log from the truth (a runaway or a collapse), named per replicate in boundary_coordinates.".into(),
            "Every design is simulated from the same keyed replicates: the same random effects per subject id and the same residual draw per record where a record is shared.".into(),
        ]
        .into_iter()
        .chain(prior_notes)
        .collect(),
    })
}

#[cfg(test)]
mod summary_tests {
    use mantra_model::{ChartCoordinate, ChartLaw, CoordinateTarget, ParameterDomain};
    use mantra_types::SemanticId;

    use super::{is_in_nats, median, recovery_scale, relative_error, statistics};

    /// The runaway test and the scale are the declared chart's: a real parameter called `log_CL`
    /// a hundred units from its truth is no runaway, and a positive one called `CL` is.
    #[test]
    fn a_scale_is_the_charts_and_never_the_names() {
        let of = |id: &str, domain| ChartCoordinate::of_parameter(&SemanticId(id.into()), domain);
        let real = of("log_CL", ParameterDomain::Real);
        assert!(!is_in_nats(&real));
        assert_eq!(recovery_scale(&real), "chart");
        assert_eq!(relative_error(&real, 4.4, 4.0), None);
        let positive = of("CL", ParameterDomain::Positive);
        assert!(is_in_nats(&positive));
        assert_eq!(recovery_scale(&positive), "log");
        let bounded = ParameterDomain::Bounded {
            lower: 0.0,
            upper: 1.0,
        };
        assert!(!is_in_nats(&of("log_F", bounded)));
        assert_eq!(recovery_scale(&of("log_F", bounded)), "chart");
        // At a shift the distance to the bound doubles while the parameter goes from 2 to 3.
        let shifted = of("GAMMA", ParameterDomain::GreaterThan { lower: 1.0 });
        let doubled = relative_error(&shifted, mantra_types::math::ln(2.0), 0.0).unwrap();
        assert!((doubled - 0.5).abs() < 1e-15, "{doubled}");
        // A truth of zero has no relative error.
        let around_zero = of("E0", ParameterDomain::GreaterThan { lower: -1.0 });
        assert_eq!(relative_error(&around_zero, 1.0, 0.0), None);
        // A factor's diagonal is a log and its other entries are not, whatever they are called.
        let entry = |law, label: &str| ChartCoordinate {
            target: CoordinateTarget::parameter("X"),
            law,
            label: label.into(),
        };
        let diagonal = entry(ChartLaw::LogFactorDiagonal, "omega_log_cholesky_1_0");
        let below = entry(ChartLaw::FactorEntry, "omega_log_cholesky_1_1");
        assert!(is_in_nats(&diagonal) && !is_in_nats(&below));
        assert_eq!(recovery_scale(&below), "log_cholesky");
    }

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
