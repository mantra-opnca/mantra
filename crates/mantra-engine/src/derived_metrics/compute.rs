//! Request validation and the population-level driver for derived metrics (issue #64).

use crate::derived_metrics::report::{
    DerivedMetricFailure, DerivedMetricProvenance, DerivedMetricReport, MetricResult, MetricStatus,
    ParameterUncertaintyProvenance, PopulationSummary, RealisationResult, RngProvenance,
    DERIVED_METRIC_REPORT_SCHEMA,
};
use crate::derived_metrics::request::{
    DerivedMetricRequest, IndividualEffectSource, MetricKind, PopulationSpec, TrajectorySpec,
    DERIVED_METRIC_REQUEST_SCHEMA,
};
use crate::derived_metrics::trajectory::{
    discontinuities, evaluate_continuous, evaluate_observed, evaluate_sampled,
    scenario_without_observations, segments_for, KernelSampler,
};
use crate::rng::KeyedRng;
use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
use std::collections::{BTreeMap, BTreeSet};

fn validate_request(request: &DerivedMetricRequest) -> Result<()> {
    if request.schema_version != DERIVED_METRIC_REQUEST_SCHEMA {
        return Err(MantraError::Validation(format!(
            "unsupported derived-metric request schema version {}; expected {}",
            request.schema_version, DERIVED_METRIC_REQUEST_SCHEMA
        )));
    }
    if request.metrics.is_empty() {
        return Err(MantraError::Validation(
            "a derived-metric request needs at least one metric".into(),
        ));
    }
    let mut ids = BTreeSet::new();
    for metric in &request.metrics {
        if metric.id.trim().is_empty() {
            return Err(MantraError::Validation("metric ids cannot be empty".into()));
        }
        if !ids.insert(metric.id.as_str()) {
            return Err(MantraError::Validation(format!(
                "duplicate metric id {}",
                metric.id
            )));
        }
    }
    let numerics = &request.numerics;
    if !(numerics.absolute_tolerance.is_finite() && numerics.absolute_tolerance > 0.0)
        || !(numerics.relative_tolerance.is_finite() && numerics.relative_tolerance >= 0.0)
        || numerics.maximum_refinements == 0
    {
        return Err(MantraError::Validation(
            "numerics need a positive finite absolute_tolerance, a non-negative finite \
             relative_tolerance and maximum_refinements >= 1"
                .into(),
        ));
    }
    if numerics.integration_method
        == crate::derived_metrics::request::IntegrationMethod::OdeOutputIntegral
    {
        if !matches!(
            request.trajectory,
            TrajectorySpec::ContinuousPrediction { .. }
        ) {
            return Err(MantraError::Unsupported(
                "integration_method `ode_output_integral` integrates the continuous trajectory; a \
                 sampled or observed_outcome trajectory has none (its integral is a declared \
                 interpolation rule over the samples)"
                    .into(),
            ));
        }
        if !request.metrics.iter().any(|metric| {
            matches!(
                metric.kind,
                MetricKind::Integral | MetricKind::TimeWeightedAverage
            )
        }) {
            return Err(MantraError::Validation(
                "integration_method `ode_output_integral` only affects integral and \
                 time_weighted_average; the request has neither"
                    .into(),
            ));
        }
    }
    if let Some(scale) = &request.target.scale {
        if !(scale.factor.is_finite() && scale.factor > 0.0) || scale.output_unit.trim().is_empty()
        {
            return Err(MantraError::Validation(
                "scale needs a positive finite factor and a non-empty output_unit".into(),
            ));
        }
        // The output unit is a unit like every other (issue #71): it must be executable UCUM.
        mantra_types::Unit::new(scale.output_unit.as_str())
            .map_err(|e| MantraError::Validation(format!("scale output_unit: {e}")))?;
    }
    if let Some(regimen) = &request.regimen {
        crate::derived_metrics::periodic::validate(regimen)?;
    }
    if let TrajectorySpec::ObservedOutcome {
        noise_draws,
        censoring,
        seed,
        ..
    } = &request.trajectory
    {
        if request.regimen.is_some() {
            return Err(MantraError::Unsupported(
                "observed_outcome with a periodic regimen is not implemented: a sampling schedule \
                 relative to the steady-state cycle has no declared noise-draw contract yet"
                    .into(),
            ));
        }
        if *noise_draws == 0 {
            return Err(MantraError::Validation(
                "noise_draws must be at least 1".into(),
            ));
        }
        if seed.is_none() {
            return Err(MantraError::Validation(
                "observed_outcome needs an explicit `seed`: noise draws are keyed reproducibly \
                 and are never seeded implicitly"
                    .into(),
            ));
        }
        if let Some(limits) = censoring {
            let finite = |bound: &Option<f64>| bound.is_none_or(f64::is_finite);
            if !finite(&limits.lloq) || !finite(&limits.uloq) {
                return Err(MantraError::Validation(
                    "censoring limits must be finite".into(),
                ));
            }
            if limits.lloq.is_none() && limits.uloq.is_none() {
                return Err(MantraError::Validation(
                    "censoring needs an lloq, a uloq or both; omit it for no censoring".into(),
                ));
            }
            if let (Some(lloq), Some(uloq)) = (limits.lloq, limits.uloq) {
                if lloq >= uloq {
                    return Err(MantraError::Validation("lloq must be below uloq".into()));
                }
            }
        }
    }
    match &request.population {
        PopulationSpec::Typical => {}
        PopulationSpec::Individual {
            source: IndividualEffectSource::Explicit { .. },
        } => {}
        PopulationSpec::Individual {
            source: IndividualEffectSource::Ebe { .. },
        } => {
            return Err(MantraError::Unsupported(
                "an individual population taken from an EBE report is not implemented yet; supply \
                 an explicit eta vector"
                    .into(),
            ))
        }
        PopulationSpec::Population {
            draws,
            quantiles,
            seed,
        } => validate_stochastic(*draws, quantiles, *seed, "draws")?,
        PopulationSpec::ParameterUncertainty {
            variability_draws,
            quantiles,
            seed,
        } => validate_stochastic(*variability_draws, quantiles, *seed, "variability_draws")?,
    }
    Ok(())
}

fn validate_stochastic(
    draws: usize,
    quantiles: &[f64],
    seed: Option<u64>,
    field: &str,
) -> Result<()> {
    if draws == 0 {
        return Err(MantraError::Validation(format!(
            "{field} must be at least 1"
        )));
    }
    if seed.is_none() {
        return Err(MantraError::Validation(
            "a stochastic population layer needs an explicit `seed`: draws are keyed \
             reproducibly and are never seeded implicitly"
                .into(),
        ));
    }
    if quantiles
        .iter()
        .any(|q| !q.is_finite() || !(0.0..=1.0).contains(q))
    {
        return Err(MantraError::Validation(
            "quantile probabilities must be finite and within [0, 1]".into(),
        ));
    }
    Ok(())
}

/// A declared endpoint unit and a scale's `output_unit` must be the same dimension, and the factor
/// must be exactly the conversion between them: `factor * value_in_endpoint_unit` is `value` in
/// `output_unit` only when `factor = endpoint_scale / output_scale`. An endpoint that declares no
/// unit cannot be checked; the scale is then provenance, as before.
fn validate_scale_units(model: &ExecutableModelPlan, request: &DerivedMetricRequest) -> Result<()> {
    let Some(scale) = &request.target.scale else {
        return Ok(());
    };
    let Some(endpoint) = model
        .model
        .endpoints
        .iter()
        .find(|endpoint| endpoint.id == request.target.endpoint)
    else {
        return Ok(());
    };
    let Some(unit) = &endpoint.unit else {
        return Ok(());
    };
    let from = unit.signature()?;
    let to = mantra_types::Unit::new(scale.output_unit.as_str())?.signature()?;
    let expected = from.factor_to(&to).map_err(|_| {
        MantraError::Validation(format!(
            "scale output_unit `{}` is not a unit of the endpoint's dimension (`{}`)",
            scale.output_unit, unit.symbol
        ))
    })?;
    if (scale.factor / expected - 1.0).abs() > 1e-9 {
        return Err(MantraError::Validation(format!(
            "scale factor {} does not convert `{}` to `{}` (that conversion is {expected})",
            scale.factor, unit.symbol, scale.output_unit
        )));
    }
    Ok(())
}

fn validate_model(
    model: &ExecutableModelPlan,
    request: &DerivedMetricRequest,
    policy: &RuntimePolicy,
) -> Result<()> {
    if request.numerics.integration_method
        == crate::derived_metrics::request::IntegrationMethod::OdeOutputIntegral
    {
        if !matches!(model.kernel, mantra_model::CompiledComponent::GenericOde(_)) {
            return Err(MantraError::Unsupported(
                "integration_method `ode_output_integral` needs a `generic_ode` component; every \
                 other kernel uses `adaptive_probe`"
                    .into(),
            ));
        }
        if matches!(
            policy.generic_ode_solver.value_only,
            mantra_model::GenericOdeSolverMethod::Rodas4
                | mantra_model::GenericOdeSolverMethod::Rodas4Jet
        ) {
            return Err(MantraError::Unsupported(
                "integration_method `ode_output_integral` needs a diffsol-backed generic_ode \
                 solver (bdf, esdirk34 or tsit45); the rodas4 steppers have no output integration"
                    .into(),
            ));
        }
    }
    validate_scale_units(model, request)?;
    crate::reject_occasion_level_random_effects(model, "derived metrics")?;
    crate::reject_group_level_random_effects(model, "derived metrics")?;
    if !model.iov_lumped.is_empty() {
        return Err(MantraError::Unsupported(
            "derived metrics do not support iov_lumped models".into(),
        ));
    }
    // A decision-seeded plan resolves doses at execution only to carry the decision block through
    // them (issue #66 stage 3); its dose times are still data, so its discontinuities are known.
    let mut resolves = crate::dose_events::resolves_doses_at_execution(model);
    if model.decision_seeds.is_some() {
        let mut without = model.clone();
        without.decision_seeds = None;
        resolves = crate::dose_events::resolves_doses_at_execution(&without);
    }
    if resolves {
        return Err(MantraError::Unsupported(
            "derived metrics do not support models whose doses are resolved at execution time \
             (dose_values, issue #99): the discontinuity times depend on the state"
                .into(),
        ));
    }
    if crate::covariates::has_smooth_series_covariate(model) {
        return Err(MantraError::Unsupported(
            "derived metrics do not support smooth-imputed series covariates: a closed-form \
             kernel resamples them only at the subject's own record times"
                .into(),
        ));
    }
    Ok(())
}

/// Reduces every requested metric on one already-built scenario (observation records stripped).
pub(super) fn evaluate_scenario(
    model: &ExecutableModelPlan,
    scenario: &SubjectEvents,
    eta: &[f64],
    request: &DerivedMetricRequest,
    endpoint_index: usize,
    policy: &RuntimePolicy,
    noise: Option<&mut KeyedRng>,
) -> Result<Vec<MetricResult>> {
    let mut cuts = discontinuities(model, scenario)?;
    let phase_cuts = if model.decision_seeds.is_some() {
        crate::absorption_phase_times(model, scenario, eta)?
    } else {
        Vec::new()
    };
    if !phase_cuts.is_empty() {
        cuts.extend(phase_cuts.iter().copied());
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
    }
    let factor = request.target.scale.as_ref().map_or(1.0, |s| s.factor);
    let mut sampler = KernelSampler {
        model,
        scenario,
        eta,
        solver: policy.generic_ode_solver,
        endpoint: request.target.endpoint.clone(),
        endpoint_index,
        factor,
        segments: segments_for(&request.trajectory, &cuts)?,
        evaluations: 0,
        track: model.decision_seeds.is_some(),
        phase_cuts,
        cache: Default::default(),
    };
    match &request.trajectory {
        TrajectorySpec::ContinuousPrediction { window, .. } => evaluate_continuous(
            &mut sampler,
            &request.metrics,
            (window.start, window.end),
            &request.numerics,
            &cuts,
        ),
        TrajectorySpec::SampledPrediction {
            times,
            interpolation,
            event_side,
        } => evaluate_sampled(
            &mut sampler,
            &request.metrics,
            times,
            *interpolation,
            *event_side,
            &request.numerics,
            &cuts,
        ),
        TrajectorySpec::ObservedOutcome {
            times,
            interpolation,
            event_side,
            censoring,
            ..
        } => evaluate_observed(
            &mut sampler,
            &request.metrics,
            times,
            *interpolation,
            *event_side,
            censoring.as_ref(),
            &request.numerics,
            &cuts,
            noise.ok_or_else(|| {
                MantraError::Validation("observed_outcome needs a residual-noise stream".into())
            })?,
        ),
    }
}

fn evaluate_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    request: &DerivedMetricRequest,
    endpoint_index: usize,
    policy: &RuntimePolicy,
    noise: Option<&mut KeyedRng>,
) -> Result<RealisationResult> {
    let (metrics, steady_state) = match &request.regimen {
        None => (
            evaluate_scenario(
                model,
                &scenario_without_observations(subject),
                eta,
                request,
                endpoint_index,
                policy,
                noise,
            )?,
            None,
        ),
        Some(regimen) => {
            let (metrics, evidence) = crate::derived_metrics::periodic::evaluate(
                model,
                subject,
                eta,
                request,
                regimen,
                endpoint_index,
                policy,
            )?;
            (metrics, Some(evidence))
        }
    };
    Ok(RealisationResult {
        subject: subject.subject.clone(),
        parameter_draw: None,
        variability_draw: None,
        noise_draw: None,
        metrics,
        steady_state,
    })
}

/// One outer parameter draw: the plan with that draw's fixed effects, Omega and residual point
/// applied, or the reason it could not be built upstream. A failed draw stays in every
/// denominator instead of being replaced.
#[derive(Debug, Clone)]
pub struct ParameterDraw {
    /// The draw's index in the provider's own report, echoed in failure messages.
    pub source_draw: usize,
    pub model: std::result::Result<ExecutableModelPlan, String>,
}

/// The outer axis of a `parameter_uncertainty` request (issue #24's replicate models), with the
/// caller's own statement of where the draws came from.
#[derive(Debug, Clone)]
pub struct ParameterDraws {
    pub draws: Vec<ParameterDraw>,
    /// Provider, chart, metric operator, qualification, source model hash, ... verbatim.
    pub source: BTreeMap<String, String>,
}

struct Task {
    parameter_draw: Option<usize>,
    subject: usize,
    variability_draw: Option<usize>,
    noise_draw: Option<usize>,
}

const NOISE_PURPOSE: &str = "derived_metric_observation_noise";
const VARIABILITY_PURPOSE: &str = "derived_metric_variability_draw";
const QUANTILE_METHOD: &str = "linear_interpolation_type_7";
const DEFAULT_QUANTILES: [f64; 5] = [0.05, 0.25, 0.5, 0.75, 0.95];

fn status_key(status: MetricStatus) -> &'static str {
    match status {
        MetricStatus::Ok => "ok",
        MetricStatus::NoCrossing => "no_crossing",
        MetricStatus::FlatPlateau => "flat_plateau",
        MetricStatus::EmptyWindow => "empty_window",
        MetricStatus::NonFinite => "non_finite",
        MetricStatus::NotConverged => "not_converged",
        MetricStatus::CensoredRealisation => "censored_realisation",
    }
}

/// Type-7 (linear interpolation) quantile of an already sorted sample.
fn quantile(sorted: &[f64], probability: f64) -> f64 {
    let position = probability * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    sorted[lower] + (position - lower as f64) * (sorted[upper] - sorted[lower])
}

fn summarised_quantity(kind: &MetricKind) -> &'static str {
    match kind {
        MetricKind::TimeOfMaximum { .. }
        | MetricKind::TimeOfMinimum { .. }
        | MetricKind::FirstCrossing { .. } => "time",
        _ => "value",
    }
}

fn summarise(
    request: &DerivedMetricRequest,
    population: &SegmentedPopulation,
    results: &[RealisationResult],
    failures: &[DerivedMetricFailure],
    realisations_per_subject: usize,
    probabilities: &[f64],
) -> Vec<PopulationSummary> {
    let mut summaries = Vec::new();
    for subject in &population.subjects {
        let own: Vec<&RealisationResult> = results
            .iter()
            .filter(|result| result.subject == subject.subject)
            .collect();
        let failed = failures
            .iter()
            .filter(|failure| failure.subject == subject.subject)
            .count();
        for spec in &request.metrics {
            let quantity = summarised_quantity(&spec.kind);
            let mut status_counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut sample = Vec::new();
            for result in &own {
                let metric: &MetricResult = result
                    .metrics
                    .iter()
                    .find(|metric| metric.id == spec.id)
                    .expect("every result carries every requested metric");
                *status_counts
                    .entry(status_key(metric.status).into())
                    .or_insert(0) += 1;
                let value = if quantity == "time" {
                    metric.time
                } else {
                    metric.value
                };
                if metric.status == MetricStatus::Ok {
                    sample.extend(value);
                }
            }
            sample.sort_by(f64::total_cmp);
            let (mean, standard_deviation) = if sample.is_empty() {
                (None, None)
            } else {
                let n = sample.len() as f64;
                let mean = sample.iter().sum::<f64>() / n;
                let variance = if sample.len() > 1 {
                    sample.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)
                } else {
                    0.0
                };
                (Some(mean), Some(variance.sqrt()))
            };
            summaries.push(PopulationSummary {
                subject: subject.subject.clone(),
                metric_id: spec.id.clone(),
                quantity: quantity.into(),
                requested: realisations_per_subject,
                evaluated: own.len(),
                failed,
                summarised: sample.len(),
                status_counts,
                quantiles: if sample.is_empty() {
                    Vec::new()
                } else {
                    probabilities
                        .iter()
                        .map(|&p| (p, quantile(&sample, p)))
                        .collect()
                },
                mean,
                standard_deviation,
            });
        }
    }
    summaries
}

/// Applies a [`DerivedMetricRequest`] to every subject's scenario of `population` on the compiled
/// `model`, returning per-realisation results, typed statuses, certificates and provenance.
///
/// The model and its hash are untouched by the request. A realisation whose evaluation fails is a
/// [`DerivedMetricFailure`] when `policy.capture_subject_failures` is set (it stays in the report
/// and in every denominator, never dropped before aggregation) and an error otherwise.
///
/// A `parameter_uncertainty` request needs outer draws: use
/// [`compute_derived_metrics_with_parameter_draws`].
pub fn compute_derived_metrics(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &DerivedMetricRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<DerivedMetricReport> {
    if matches!(
        request.population,
        PopulationSpec::ParameterUncertainty { .. }
    ) {
        return Err(MantraError::Validation(
            "a parameter_uncertainty request needs outer parameter draws (the replicate models of \
             issue #24); supply a parameter-uncertainty report"
                .into(),
        ));
    }
    run(
        &[ParameterDraw {
            source_draw: 0,
            model: Ok(model.clone()),
        }],
        None,
        population,
        request,
        policy,
        model_hash,
    )
}

/// The `parameter_uncertainty` layer: every outer draw's plan is evaluated for every subject and
/// every inner variability draw. The parameter draw is shared across subjects within a draw
/// while each subject's latent draw is its own keyed stream — parameter uncertainty and
/// population variability are separate axes, reported as `parameter_draw` and `variability_draw`.
pub fn compute_derived_metrics_with_parameter_draws(
    parameter_draws: &ParameterDraws,
    population: &SegmentedPopulation,
    request: &DerivedMetricRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<DerivedMetricReport> {
    if !matches!(
        request.population,
        PopulationSpec::ParameterUncertainty { .. }
    ) {
        return Err(MantraError::Validation(
            "outer parameter draws are only consumed by a `parameter_uncertainty` population layer"
                .into(),
        ));
    }
    if parameter_draws.draws.is_empty() {
        return Err(MantraError::Validation(
            "a parameter_uncertainty request needs at least one parameter draw".into(),
        ));
    }
    run(
        &parameter_draws.draws,
        Some(&parameter_draws.source),
        population,
        request,
        policy,
        model_hash,
    )
}

fn run(
    draws: &[ParameterDraw],
    source: Option<&BTreeMap<String, String>>,
    population: &SegmentedPopulation,
    request: &DerivedMetricRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<DerivedMetricReport> {
    validate_request(request)?;
    for draw in draws {
        if let Ok(model) = &draw.model {
            validate_model(model, request, policy)?;
        }
    }
    let first_model = draws
        .iter()
        .find_map(|draw| draw.model.as_ref().ok())
        .ok_or_else(|| {
            MantraError::Validation("no parameter draw produced a usable model".into())
        })?;
    let endpoint_index = first_model.endpoint_index(Some(&request.target.endpoint))?;
    let observed = match &request.trajectory {
        TrajectorySpec::ObservedOutcome {
            noise_draws, seed, ..
        } => Some((
            *noise_draws,
            seed.expect("validated: observed_outcome carries a seed"),
        )),
        _ => None,
    };
    if observed.is_some() {
        if first_model.uses_observed_lag() {
            return Err(MantraError::Unsupported(
                "observed_outcome does not support observed-lag likelihoods: the lag chain needs \
                 the previous simulated observation of a record stream, not a metric schedule"
                    .into(),
            ));
        }
        if crate::hidden_markov::chain(first_model.endpoint_residual(endpoint_index)).is_some() {
            return Err(MantraError::Unsupported(
                "observed_outcome does not support hidden-Markov endpoints: they draw a latent \
                 path over a subject's records, not independent observations"
                    .into(),
            ));
        }
    }
    let fixed_eta = match &request.population {
        PopulationSpec::Individual {
            source: IndividualEffectSource::Explicit { eta },
        } => {
            if eta.len() != first_model.eta_dimension() || eta.iter().any(|v| !v.is_finite()) {
                return Err(MantraError::Validation(format!(
                    "explicit eta needs {} finite entries, got {} ({} finite)",
                    first_model.eta_dimension(),
                    eta.len(),
                    eta.iter().filter(|v| v.is_finite()).count()
                )));
            }
            Some(eta.clone())
        }
        _ => None,
    };
    let (variability_draws, seed, probabilities, parameter_axis) = match &request.population {
        PopulationSpec::Population {
            draws,
            quantiles,
            seed,
        } => (Some(*draws), *seed, Some(quantiles), false),
        PopulationSpec::ParameterUncertainty {
            variability_draws,
            quantiles,
            seed,
        } => (Some(*variability_draws), *seed, Some(quantiles), true),
        _ => (None, None, None, false),
    };
    let default_quantiles = Vec::new();
    let probabilities = probabilities.or(observed.map(|_| &default_quantiles));
    let probabilities: Option<Vec<f64>> = probabilities.map(|requested| {
        let mut chosen = if requested.is_empty() {
            DEFAULT_QUANTILES.to_vec()
        } else {
            requested.clone()
        };
        chosen.sort_by(f64::total_cmp);
        chosen.dedup();
        chosen
    });

    let mut tasks = Vec::new();
    for parameter in 0..draws.len() {
        for subject in 0..population.subjects.len() {
            for variability in 0..variability_draws.unwrap_or(1) {
                for noise in 0..observed.map_or(1, |(draws, _)| draws) {
                    tasks.push(Task {
                        parameter_draw: parameter_axis.then_some(parameter),
                        subject,
                        variability_draw: variability_draws.map(|_| variability),
                        noise_draw: observed.map(|_| noise),
                    });
                }
            }
        }
    }

    let evaluate = |task: &Task| -> Result<RealisationResult> {
        let draw = &draws[task.parameter_draw.unwrap_or(0)];
        let model = draw.model.as_ref().map_err(|message| {
            MantraError::Numerical(format!(
                "parameter draw {} could not be built upstream: {message}",
                draw.source_draw
            ))
        })?;
        let subject = &population.subjects[task.subject];
        let eta = match (&fixed_eta, task.variability_draw) {
            (Some(eta), _) => eta.clone(),
            (None, Some(index)) => {
                let mut rng = KeyedRng::new(
                    seed.expect("validated: a stochastic layer carries a seed"),
                    None,
                    task.parameter_draw.unwrap_or(0),
                    &subject.subject.0,
                    &format!("{VARIABILITY_PURPOSE}:{index}"),
                );
                crate::simulate::sample_eta(model.omega_lower()?, &mut rng)
            }
            (None, None) => vec![0.0; model.eta_dimension()],
        };
        let mut noise_rng = observed
            .zip(task.noise_draw)
            .map(|((_, noise_seed), noise)| {
                KeyedRng::new(
                    noise_seed,
                    None,
                    task.parameter_draw.unwrap_or(0),
                    &subject.subject.0,
                    &format!(
                        "{NOISE_PURPOSE}:{}:{noise}",
                        task.variability_draw.unwrap_or(0)
                    ),
                )
            });
        let mut result = evaluate_subject(
            model,
            subject,
            &eta,
            request,
            endpoint_index,
            policy,
            noise_rng.as_mut(),
        )?;
        result.parameter_draw = task.parameter_draw;
        result.variability_draw = task.variability_draw;
        result.noise_draw = task.noise_draw;
        Ok(result)
    };
    // Issue #76: an aggregate count of the draw x subject tasks done.
    let subjects_done = mantra_exec::progress::counter(
        mantra_exec::progress::Unit::MetricSubject,
        Some(tasks.len()),
    );
    let execute = || -> Vec<Result<RealisationResult>> {
        mantra_exec::map(mantra_exec::Axis::Subject, &tasks, |task| {
            let outcome = evaluate(task);
            subjects_done.tick();
            outcome
        })
    };
    let outcomes = crate::prepared::region(&population.subjects, policy.num_threads, execute)?;

    let mut results = Vec::new();
    let mut failures = Vec::new();
    for (task, outcome) in tasks.iter().zip(outcomes) {
        let subject = &population.subjects[task.subject];
        match outcome {
            Ok(result) => results.push(result),
            Err(error) if policy.capture_subject_failures => failures.push(DerivedMetricFailure {
                subject: subject.subject.clone(),
                parameter_draw: task.parameter_draw,
                variability_draw: task.variability_draw,
                noise_draw: task.noise_draw,
                message: error.to_string(),
            }),
            Err(error) => {
                return Err(MantraError::Numerical(format!(
                    "subject {} failed derived-metric evaluation: {error} (hint: pass \
                     --capture-failures to record the failure in the report instead)",
                    subject.subject.0
                )))
            }
        }
    }

    let population_summaries = match &probabilities {
        Some(probabilities) => summarise(
            request,
            population,
            &results,
            &failures,
            draws.len().pow(u32::from(parameter_axis))
                * variability_draws.unwrap_or(1)
                * observed.map_or(1, |(draws, _)| draws),
            probabilities,
        ),
        None => Vec::new(),
    };
    let stochastic = variability_draws.is_some() || observed.is_some();

    Ok(DerivedMetricReport {
        schema_version: DERIVED_METRIC_REPORT_SCHEMA.into(),
        model_id: first_model.model.id.clone(),
        model_hash: model_hash.into(),
        scenario_fingerprint: mantra_data::scenario_fingerprint(population)?,
        request_hash: mantra_data::canonical_hash(request)?,
        request: request.clone(),
        endpoint_id: request.target.endpoint.clone(),
        scale: request.target.scale.clone(),
        provenance: DerivedMetricProvenance {
            trajectory_semantics: request.trajectory.clone(),
            population: request.population.clone(),
            solver: policy.generic_ode_solver,
            numerics: request.numerics,
            rng_seed: seed,
            run_id: None,
            rng: stochastic.then(|| RngProvenance {
                algorithm: "ChaCha8".into(),
                variability_purpose: format!("{VARIABILITY_PURPOSE}:<variability_draw>"),
                observation_noise_purpose: observed
                    .map(|_| format!("{NOISE_PURPOSE}:<variability_draw>:<noise_draw>")),
                parameter_draw_keying: if parameter_axis {
                    "the outer parameter-draw index is the stream's `replicate` key; the inner \
                     draw index and the subject id complete it, so a parameter draw is shared \
                     across subjects while every subject's latent draw is its own stream"
                        .into()
                } else {
                    "not applicable: a single parameter point (replicate 0)".into()
                },
            }),
            quantile_method: probabilities.is_some().then(|| QUANTILE_METHOD.into()),
            parameter_uncertainty: parameter_axis.then(|| ParameterUncertaintyProvenance {
                parameter_draws: draws.len(),
                parameter_draws_failed: draws.iter().filter(|d| d.model.is_err()).count(),
                source: source.cloned().unwrap_or_default(),
            }),
            threads: policy
                .num_threads
                .unwrap_or_else(mantra_exec::current_threads),
        },
        results,
        population_summaries,
        failures,
    })
}

/// The integral of one endpoint's residual-free prediction over `[start, end]` for a subject, by
/// the `integral` metric of a continuous-trajectory request (issue #100's `cumulative_integral`
/// output quantity): the same scenario reduction, segment partition at every dose/reset/covariate
/// boundary and adaptive quadrature `mantra metrics` runs, reached through the same entry point
/// rather than reimplemented. The window reads `after` at its start and `before` at its end.
/// A zero-length window integrates to exactly zero.
#[allow(clippy::too_many_arguments)]
pub(crate) fn endpoint_window_integral(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: &RuntimePolicy,
    endpoint: &mantra_types::SemanticId,
    endpoint_index: usize,
    start: f64,
    end: f64,
) -> Result<MetricResult> {
    use crate::derived_metrics::request::{
        EndpointTarget, EventSide, MetricSpec, NumericsPolicy, PopulationSpec, Window,
    };
    if end <= start {
        return Err(MantraError::Validation(format!(
            "cumulative integral window [{start}, {end}] has no positive length"
        )));
    }
    let request = DerivedMetricRequest {
        schema_version: DERIVED_METRIC_REQUEST_SCHEMA.into(),
        target: EndpointTarget {
            endpoint: endpoint.clone(),
            scale: None,
        },
        trajectory: TrajectorySpec::ContinuousPrediction {
            window: Window { start, end },
            event_side: Some(EventSide::After),
            end_event_side: Some(EventSide::Before),
        },
        metrics: vec![MetricSpec {
            id: "integral".into(),
            kind: MetricKind::Integral,
        }],
        population: PopulationSpec::Typical,
        numerics: NumericsPolicy::default(),
        regimen: None,
    };
    let mut results = evaluate_scenario(
        model,
        &scenario_without_observations(subject),
        eta,
        &request,
        endpoint_index,
        policy,
        None,
    )?;
    results
        .pop()
        .ok_or_else(|| MantraError::Numerical("the integral metric returned no result".into()))
}
