//! Request validation and the population-level driver for derived metrics (issue #64).

use crate::derived_metrics::report::{
    DerivedMetricFailure, DerivedMetricProvenance, DerivedMetricReport, RealisationResult,
    DERIVED_METRIC_REPORT_SCHEMA,
};
use crate::derived_metrics::request::{
    DerivedMetricRequest, IndividualEffectSource, PopulationSpec, TrajectorySpec,
    DERIVED_METRIC_REQUEST_SCHEMA,
};
use crate::derived_metrics::trajectory::{
    discontinuities, evaluate_continuous, evaluate_sampled, scenario_without_observations,
    segments_for, KernelSampler,
};
use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
use rayon::prelude::*;
use std::collections::BTreeSet;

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
    if let Some(scale) = &request.target.scale {
        if !(scale.factor.is_finite() && scale.factor > 0.0) || scale.output_unit.trim().is_empty()
        {
            return Err(MantraError::Validation(
                "scale needs a positive finite factor and a non-empty output_unit".into(),
            ));
        }
    }
    if request.regimen.is_some() {
        return Err(MantraError::Unsupported(
            "periodic regimens and steady-state certification are not implemented until issue \
             #64 stage 3"
                .into(),
        ));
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
        PopulationSpec::Population { .. } | PopulationSpec::ParameterUncertainty { .. } => {
            return Err(MantraError::Unsupported(
                "population and parameter-uncertainty layers are not implemented until issue #64 \
                 stage 2"
                    .into(),
            ))
        }
    }
    Ok(())
}

fn validate_model(model: &ExecutableModelPlan) -> Result<()> {
    crate::reject_occasion_level_random_effects(model, "derived metrics")?;
    crate::reject_group_level_random_effects(model, "derived metrics")?;
    if !model.iov_lumped.is_empty() {
        return Err(MantraError::Unsupported(
            "derived metrics do not support iov_lumped models".into(),
        ));
    }
    if crate::dose_events::resolves_doses_at_execution(model) {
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

fn evaluate_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    request: &DerivedMetricRequest,
    endpoint_index: usize,
    policy: &RuntimePolicy,
) -> Result<RealisationResult> {
    let scenario = scenario_without_observations(subject);
    let cuts = discontinuities(model, &scenario)?;
    let factor = request.target.scale.as_ref().map_or(1.0, |s| s.factor);
    let mut sampler = KernelSampler {
        model,
        scenario: &scenario,
        eta,
        solver: policy.generic_ode_solver,
        endpoint: request.target.endpoint.clone(),
        endpoint_index,
        factor,
        segments: segments_for(&request.trajectory, &cuts)?,
        evaluations: 0,
    };
    let metrics = match &request.trajectory {
        TrajectorySpec::ContinuousPrediction { window, .. } => evaluate_continuous(
            &mut sampler,
            &request.metrics,
            (window.start, window.end),
            &request.numerics,
            &cuts,
        )?,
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
        )?,
    };
    Ok(RealisationResult {
        subject: subject.subject.clone(),
        parameter_draw: None,
        variability_draw: None,
        metrics,
    })
}

/// Applies a [`DerivedMetricRequest`] to every subject's scenario of `population` on the compiled
/// `model`, returning per-realisation results, typed statuses, certificates and provenance.
///
/// The model and its hash are untouched by the request. A subject whose evaluation fails is a
/// [`DerivedMetricFailure`] when `policy.capture_subject_failures` is set (it stays in the report
/// and is never dropped before any aggregation) and an error otherwise.
pub fn compute_derived_metrics(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &DerivedMetricRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<DerivedMetricReport> {
    validate_request(request)?;
    validate_model(model)?;
    let endpoint_index = model.endpoint_index(Some(&request.target.endpoint))?;
    let eta: Vec<f64> = match &request.population {
        PopulationSpec::Individual {
            source: IndividualEffectSource::Explicit { eta },
        } => {
            if eta.len() != model.eta_dimension() || eta.iter().any(|v| !v.is_finite()) {
                return Err(MantraError::Validation(format!(
                    "explicit eta has {} finite entries expected, got {} ({} finite)",
                    model.eta_dimension(),
                    eta.len(),
                    eta.iter().filter(|v| v.is_finite()).count()
                )));
            }
            eta.clone()
        }
        _ => vec![0.0; model.eta_dimension()],
    };

    let run = || -> Vec<Result<RealisationResult>> {
        population
            .subjects
            .par_iter()
            .map(|subject| evaluate_subject(model, subject, &eta, request, endpoint_index, policy))
            .collect()
    };
    let outcomes = if let Some(threads) = policy.num_threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|error| {
                MantraError::Numerical(format!("failed to initialize thread pool: {error}"))
            })?
            .install(run)
    } else {
        run()
    };

    let mut results = Vec::new();
    let mut failures = Vec::new();
    for (subject, outcome) in population.subjects.iter().zip(outcomes) {
        match outcome {
            Ok(result) => results.push(result),
            Err(error) if policy.capture_subject_failures => failures.push(DerivedMetricFailure {
                subject: subject.subject.clone(),
                parameter_draw: None,
                variability_draw: None,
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

    Ok(DerivedMetricReport {
        schema_version: DERIVED_METRIC_REPORT_SCHEMA.into(),
        model_id: model.model.id.clone(),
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
            rng_seed: None,
            run_id: None,
            threads: policy
                .num_threads
                .unwrap_or_else(rayon::current_num_threads),
        },
        results,
        population_summaries: Vec::new(),
        steady_state: None,
        failures,
    })
}
