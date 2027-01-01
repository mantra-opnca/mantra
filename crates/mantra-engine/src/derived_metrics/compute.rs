//! Request validation and the population-level driver for derived metrics (issue #64).

use crate::derived_metrics::report::{
    DerivedMetricFailure, DerivedMetricProvenance, DerivedMetricReport, FremRealisation,
    FremRealisationCovariate, MetricProvenance, MetricResult, MetricStatus,
    ParameterUncertaintyProvenance, PopulationSummary, RealisationResult, RngProvenance,
    SeriesProvenance, DERIVED_METRIC_REPORT_SCHEMA,
};
use crate::derived_metrics::request::{
    DerivedMetricRequest, Detection, IndividualEffectSource, MetricKind, MetricSpec, MetricTarget,
    OutputKind, PopulationSpec, PrevalentConvention, ReferenceSpec, SeriesSpec, SeriesTransform,
    TrajectorySpec, DERIVED_METRIC_REQUEST_SCHEMA, DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA1,
    DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA3,
};
use crate::derived_metrics::summaries;
use crate::derived_metrics::trajectory::{
    discontinuities, evaluate_continuous, evaluate_observed, evaluate_sampled, event_horizon,
    generated_instants, scenario_of, segments_for, KernelSampler, LevelEffects,
};
use crate::rng::KeyedRng;
use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
use std::collections::{BTreeMap, BTreeSet};

fn is_v1alpha1(request: &DerivedMetricRequest) -> bool {
    request.schema_version == DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA1
}

fn validate_request(request: &DerivedMetricRequest) -> Result<()> {
    if request.schema_version != DERIVED_METRIC_REQUEST_SCHEMA
        && request.schema_version != DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA3
        && !is_v1alpha1(request)
    {
        return Err(MantraError::Validation(format!(
            "unsupported derived-metric request schema version {}; expected {}, {} (a composite \
             score, issue #422) or the issue #64 {}",
            request.schema_version,
            DERIVED_METRIC_REQUEST_SCHEMA,
            DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA3,
            DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA1
        )));
    }
    if let Some(composite) = request.target.composite() {
        if request.schema_version != DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA3 {
            return Err(MantraError::Validation(format!(
                "a composite-score target (`{}`) is a {DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA3} \
                 field; a {} request cannot declare one",
                composite.composite.id.0, request.schema_version
            )));
        }
        if request.regimen.is_some() {
            return Err(MantraError::Unsupported(format!(
                "a periodic regimen is not defined for a composite-score target (`{}`): it \
                 certifies one endpoint's steady state",
                composite.composite.id.0
            )));
        }
        if let Some(monte_carlo) = &composite.monte_carlo {
            if monte_carlo.draws == 0 {
                return Err(MantraError::Validation(
                    "a composite target's monte_carlo needs at least one draw".into(),
                ));
            }
        }
        if composite.enumeration_limit == Some(0) {
            return Err(MantraError::Validation(
                "a composite target's enumeration_limit must be at least one".into(),
            ));
        }
    }
    if is_v1alpha1(request) {
        let extended = !request.series.is_empty()
            || request.summary.is_some()
            || request
                .metrics
                .iter()
                .any(|m| m.series.is_some() || !m.kind.is_v1alpha1());
        if extended {
            return Err(MantraError::Validation(format!(
                "a {DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA1} request cannot declare series, \
                 summaries, a metric's series or an issue #255 metric kind; write it as \
                 {DERIVED_METRIC_REQUEST_SCHEMA}"
            )));
        }
    }
    validate_v1alpha2(request)?;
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
        if request.metrics.iter().any(|metric| {
            metric.series.is_some()
                && matches!(
                    metric.kind,
                    MetricKind::Integral | MetricKind::TimeWeightedAverage
                )
        }) {
            return Err(MantraError::Unsupported(
                "integration_method `ode_output_integral` integrates the endpoint trajectory; an \
                 integral of a derived series is taken by `adaptive_probe`"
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
    if let Some(scale) = request.target.scale() {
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
            source: IndividualEffectSource::Ebe { subject, .. },
        } => {
            if subject.trim().is_empty() {
                return Err(MantraError::Validation(
                    "an EBE source names its subject explicitly".into(),
                ));
            }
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

fn finite_times(times: &[f64], id: &str, what: &str) -> Result<()> {
    if times.is_empty() || times.iter().any(|t| !t.is_finite()) {
        return Err(MantraError::Validation(format!(
            "metric {id}: {what} must be a non-empty list of finite times"
        )));
    }
    Ok(())
}

fn positive(value: f64, id: &str, what: &str) -> Result<()> {
    if !(value.is_finite() && value > 0.0) {
        return Err(MantraError::Validation(format!(
            "metric {id}: {what} must be positive and finite"
        )));
    }
    Ok(())
}

fn check_reference(
    reference: &ReferenceSpec,
    trajectory: &TrajectorySpec,
    label: &str,
) -> Result<()> {
    if matches!(reference, ReferenceSpec::ObservedScheduleValue { .. })
        && !matches!(trajectory, TrajectorySpec::ObservedOutcome { .. })
    {
        return Err(MantraError::Validation(format!(
            "{label}: an observed_schedule_value reference needs an observed_outcome trajectory; \
             use trajectory_value for the residual-free prediction"
        )));
    }
    Ok(())
}

/// The issue #255 parts of a request, checked before any realisation runs.
fn validate_v1alpha2(request: &DerivedMetricRequest) -> Result<()> {
    validate_declarations(
        &request.series,
        &request.metrics,
        &request.trajectory,
        request.regimen.is_some(),
        request.target.composite().is_some(),
    )?;
    if let Some(summary) = &request.summary {
        if let Some(interval) = &summary.indicator_interval {
            if !(interval.level > 0.0 && interval.level < 1.0) {
                return Err(MantraError::Validation(
                    "summary.indicator_interval.level must lie in (0, 1)".into(),
                ));
            }
        }
        if summary
            .event_time_points
            .iter()
            .any(|t| !(t.is_finite() && *t >= 0.0))
        {
            return Err(MantraError::Validation(
                "summary.event_time_points must be finite times since origin, >= 0".into(),
            ));
        }
    }
    Ok(())
}

/// The series and metric declarations of a request for `trajectory` (`regimen`: whether a periodic
/// regimen replaces the scenario's dosing), checked before any realisation runs.
pub(crate) fn validate_declarations(
    series: &[SeriesSpec],
    metrics: &[MetricSpec],
    trajectory: &TrajectorySpec,
    regimen: bool,
    composite: bool,
) -> Result<()> {
    let continuous = matches!(trajectory, TrajectorySpec::ContinuousPrediction { .. });
    let mut series_ids: Vec<&str> = Vec::new();
    for spec in series {
        if spec.id.trim().is_empty() || series_ids.contains(&spec.id.as_str()) {
            return Err(MantraError::Validation(format!(
                "series ids must be non-empty and unique (`{}`)",
                spec.id
            )));
        }
        if let Some(source) = &spec.source {
            if !series_ids.contains(&source.as_str()) {
                return Err(MantraError::Validation(format!(
                    "series `{}`: its source `{source}` must be declared before it",
                    spec.id
                )));
            }
        }
        if let Some(reference) = spec.transform.reference() {
            check_reference(reference, trajectory, &format!("series `{}`", spec.id))?;
            if regimen && matches!(reference, ReferenceSpec::DeclaredSeries { .. }) {
                return Err(MantraError::Unsupported(format!(
                    "series `{}`: a declared-series reference is on the event document's clock, \
                     which a periodic regimen replaces",
                    spec.id
                )));
            }
        }
        if let SeriesTransform::MovingTimeAverage { width, .. } = &spec.transform {
            positive(*width, &spec.id, "a moving-average width")?;
        }
        series_ids.push(&spec.id);
    }
    let declared = |id: &Option<String>, label: &str| -> Result<()> {
        match id {
            Some(id) if !series_ids.contains(&id.as_str()) => Err(MantraError::Validation(
                format!("{label}: series `{id}` is not declared"),
            )),
            _ => Ok(()),
        }
    };
    for metric in metrics {
        let label = format!("metric {}", metric.id);
        declared(&metric.series, &label)?;
        if let Some(condition) = metric.kind.condition() {
            if metric.series.is_some() {
                return Err(MantraError::Validation(format!(
                    "{label}: a condition metric names its series inside `condition`, not beside it"
                )));
            }
            declared(&condition.series, &label)?;
            if !condition.threshold.is_finite() {
                return Err(MantraError::Validation(format!(
                    "{label}: the condition threshold must be finite"
                )));
            }
        }
        match &metric.kind {
            MetricKind::AnyCondition { times, .. }
            | MetricKind::AllCondition { times, .. }
            | MetricKind::ConditionFraction { times, .. }
            | MetricKind::SeriesValues { times, .. } => finite_times(times, &metric.id, "times")?,
            MetricKind::FirstSustainedAttainment { sustained_for, .. } => {
                positive(*sustained_for, &metric.id, "sustained_for")?
            }
            MetricKind::TimeToCondition {
                sustained_for,
                origin,
                horizon,
                ..
            }
            | MetricKind::RestrictedEventFreeTime {
                sustained_for,
                origin,
                horizon,
                ..
            } => {
                if let Some(duration) = sustained_for {
                    positive(*duration, &metric.id, "sustained_for")?;
                }
                if !(origin.is_finite() && horizon.is_finite() && horizon >= origin) {
                    return Err(MantraError::Validation(format!(
                        "{label}: origin and horizon must be finite with horizon >= origin"
                    )));
                }
            }
            MetricKind::TimeOfNthCrossing { n, .. } if *n == 0 => {
                return Err(MantraError::Validation(format!(
                    "{label}: n counts crossings from 1"
                )))
            }
            MetricKind::EpisodeCount { events, .. } | MetricKind::Episodes { events, .. } => {
                if let Some(events) = events {
                    if events
                        .minimum_dwell
                        .is_some_and(|d| !(d.is_finite() && d >= 0.0))
                    {
                        return Err(MantraError::Validation(format!(
                            "{label}: minimum_dwell must be finite and non-negative"
                        )));
                    }
                    if let Some(refractory) = &events.refractory {
                        positive(refractory.duration, &metric.id, "a refractory duration")?;
                    }
                }
            }
            MetricKind::ChangeFromReferenceAtTime { reference, .. }
            | MetricKind::PercentChangeFromReferenceAtTime { reference, .. } => {
                check_reference(reference, trajectory, &label)?
            }
            MetricKind::ProbabilityOfCondition { condition, .. } => {
                // A composite score's realised change from a trajectory_value reference has an
                // exact law (issue #422); every other series is a statement about a trajectory.
                let responder = composite
                    && condition.series.as_ref().is_some_and(|id| {
                        series.iter().any(|spec| {
                            spec.id == *id
                                && spec.source.is_none()
                                && matches!(
                                    spec.transform,
                                    SeriesTransform::AbsoluteChangeFromReference {
                                        reference: ReferenceSpec::TrajectoryValue { .. },
                                        ..
                                    }
                                )
                        })
                    });
                if condition.series.is_some() && !responder {
                    return Err(MantraError::Validation(format!(
                        "{label}: probability_of_condition is a statement about the observation \
                         itself; its condition cannot name a derived series"
                    )));
                }
                if matches!(trajectory, TrajectorySpec::ObservedOutcome { .. }) {
                    return Err(MantraError::Validation(format!(
                        "{label}: probability_of_condition is the exact tail probability at the \
                         prediction; on an observed_outcome, use condition_at_time (its \
                         population summary is the Monte Carlo frequency)"
                    )));
                }
            }
            _ => {}
        }
        if let Some(detection) = detection_of(&metric.kind) {
            if continuous && detection != Detection::Exact {
                return Err(MantraError::Validation(format!(
                    "{label}: a continuous trajectory's events are located exactly; `detection` \
                     is `exact` (or absent)"
                )));
            }
        }
        let event_kind = matches!(
            metric.kind,
            MetricKind::FirstAttainment { .. }
                | MetricKind::FirstSustainedAttainment { .. }
                | MetricKind::TimeToCondition { .. }
                | MetricKind::RestrictedEventFreeTime { .. }
                | MetricKind::EpisodeCount { .. }
                | MetricKind::Episodes { .. }
        );
        if event_kind
            && !continuous
            && detection_of(&metric.kind).is_none_or(|d| d == Detection::Exact)
        {
            return Err(MantraError::Validation(format!(
                "{label}: an event on a sampled schedule needs an explicit `detection` \
                 (visit_time, interval or linear_interpolation): nothing is known between visits"
            )));
        }
    }
    Ok(())
}

fn detection_of(kind: &MetricKind) -> Option<Detection> {
    match kind {
        MetricKind::FirstAttainment { detection, .. }
        | MetricKind::FirstSustainedAttainment { detection, .. }
        | MetricKind::TimeToCondition { detection, .. }
        | MetricKind::RestrictedEventFreeTime { detection, .. }
        | MetricKind::EpisodeCount { detection, .. }
        | MetricKind::Episodes { detection, .. } => *detection,
        _ => None,
    }
}

/// `metric` with every convention a default fills written out.
pub(crate) fn resolve_metric(metric: &MetricSpec, continuous: bool) -> MetricSpec {
    let mut resolved = metric.clone();
    let fill = |prevalent: &mut Option<PrevalentConvention>, detection: &mut Option<Detection>| {
        prevalent.get_or_insert(PrevalentConvention::AlreadyMet);
        if continuous {
            detection.get_or_insert(Detection::Exact);
        }
    };
    match &mut resolved.kind {
        MetricKind::FirstAttainment {
            prevalent,
            detection,
            ..
        }
        | MetricKind::FirstSustainedAttainment {
            prevalent,
            detection,
            ..
        }
        | MetricKind::TimeToCondition {
            prevalent,
            detection,
            ..
        }
        | MetricKind::RestrictedEventFreeTime {
            prevalent,
            detection,
            ..
        }
        | MetricKind::EpisodeCount {
            prevalent,
            detection,
            ..
        }
        | MetricKind::Episodes {
            prevalent,
            detection,
            ..
        } => fill(prevalent, detection),
        _ => {}
    }
    resolved
}

fn unit_signature(symbol: &str, what: &str) -> Result<mantra_types::units::UnitSignature> {
    mantra_types::Unit::new(symbol)
        .and_then(|unit| unit.signature())
        .map_err(|e| MantraError::Validation(format!("{what}: {e}")))
}

fn same_unit(a: &str, b: &str, what: &str) -> Result<bool> {
    let (a, b) = (unit_signature(a, what)?, unit_signature(b, what)?);
    Ok(a.agrees(&b, 1e-9))
}

/// Checks every series', condition's and declared reference's unit, and returns the report's
/// resolved-metric and series-unit provenance (empty for a `v1alpha1` request).
fn resolve_provenance(
    model: &ExecutableModelPlan,
    request: &DerivedMetricRequest,
    population: &SegmentedPopulation,
) -> Result<(Vec<MetricProvenance>, Vec<SeriesProvenance>)> {
    if is_v1alpha1(request) {
        return Ok((Vec::new(), Vec::new()));
    }
    let endpoint_unit: Option<String> = match &request.target {
        MetricTarget::Composite(target) => Some(target.composite.unit.clone()),
        MetricTarget::Endpoint(target) => match &target.scale {
            Some(scale) => Some(scale.output_unit.clone()),
            None => model
                .model
                .endpoints
                .iter()
                .find(|e| e.id == target.endpoint)
                .and_then(|e| e.unit.as_ref())
                .map(|u| u.symbol.clone()),
        },
    };
    let declared_unit = |reference: &ReferenceSpec| -> Option<Option<String>> {
        let value = match reference {
            ReferenceSpec::DeclaredCovariate { id } => {
                population.declarations.covariate(id).map(|d| &d.value)
            }
            ReferenceSpec::DeclaredSeries { id } => {
                population.declarations.series(id).map(|d| &d.value)
            }
            _ => return None,
        };
        Some(match value {
            Some(mantra_data::DeclaredValueType::Numeric { unit, .. }) => Some(unit.clone()),
            _ => None,
        })
    };
    let check_reference_unit = |reference: &ReferenceSpec,
                                source_unit: &Option<String>,
                                label: &str|
     -> Result<()> {
        let Some(declared) = declared_unit(reference) else {
            return Ok(());
        };
        let id = match reference {
            ReferenceSpec::DeclaredCovariate { id } | ReferenceSpec::DeclaredSeries { id } => id,
            _ => unreachable!("declared_unit only answers declared references"),
        };
        match (declared, source_unit) {
            (None, _) => Err(MantraError::Validation(format!(
                "{label}: `{id}` is not a numeric declaration of the event document"
            ))),
            (Some(_), None) => Err(MantraError::Validation(format!(
                "{label}: the source declares no unit, so the declared reference `{id}`'s \
                     unit cannot be checked against it"
            ))),
            (Some(declared), Some(source)) => {
                if same_unit(&declared, source, label)? {
                    Ok(())
                } else {
                    Err(MantraError::Validation(format!(
                        "{label}: the declared reference `{id}` is in `{declared}`, not the \
                             source's `{source}` (nothing is converted)"
                    )))
                }
            }
        }
    };
    let mut units: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut series = Vec::new();
    for spec in &request.series {
        let source_unit = match &spec.source {
            None => endpoint_unit.clone(),
            Some(id) => units.get(id).cloned().flatten(),
        };
        let label = format!("series `{}`", spec.id);
        let unit = match &spec.transform {
            SeriesTransform::AbsoluteChangeFromReference { reference, .. } => {
                check_reference_unit(reference, &source_unit, &label)?;
                source_unit
            }
            SeriesTransform::RelativeChangeFromReference { reference, .. } => {
                check_reference_unit(reference, &source_unit, &label)?;
                Some("1".into())
            }
            SeriesTransform::PercentChangeFromReference { reference, .. } => {
                check_reference_unit(reference, &source_unit, &label)?;
                Some("%".into())
            }
            SeriesTransform::CumulativeTimeAverage { .. }
            | SeriesTransform::MovingTimeAverage { .. } => source_unit,
        };
        units.insert(spec.id.clone(), unit.clone());
        series.push(SeriesProvenance {
            id: spec.id.clone(),
            unit,
        });
    }
    let unit_of = |id: &Option<String>| -> Option<String> {
        match id {
            None => endpoint_unit.clone(),
            Some(id) => units.get(id).cloned().flatten(),
        }
    };
    let estimand = match request.trajectory {
        TrajectorySpec::ContinuousPrediction { .. } => "continuous_prediction",
        TrajectorySpec::SampledPrediction { .. } => "sampled_prediction",
        TrajectorySpec::ObservedOutcome { .. } => "observed_outcome",
    };
    let continuous = estimand == "continuous_prediction";
    let mut metrics = Vec::new();
    for metric in &request.metrics {
        let label = format!("metric {}", metric.id);
        let series_unit = unit_of(
            metric
                .kind
                .condition()
                .map_or(&metric.series, |condition| &condition.series),
        );
        if let Some(condition) = metric.kind.condition() {
            if let Some(declared) = &condition.unit {
                match &series_unit {
                    None => {
                        return Err(MantraError::Validation(format!(
                            "{label}: the condition declares `{declared}` but its series has no \
                             declared unit to check it against"
                        )))
                    }
                    Some(native) if !same_unit(declared, native, &label)? => {
                        return Err(MantraError::Validation(format!(
                            "{label}: the condition's threshold is in `{declared}`, but its series \
                             is in `{native}` (nothing is converted)"
                        )))
                    }
                    _ => {}
                }
            }
        }
        if let MetricKind::ChangeFromReferenceAtTime { reference, .. }
        | MetricKind::PercentChangeFromReferenceAtTime { reference, .. } = &metric.kind
        {
            check_reference_unit(reference, &series_unit, &label)?;
        }
        let output = metric.kind.output_kind();
        let unit = match &metric.kind {
            MetricKind::Maximum
            | MetricKind::Minimum
            | MetricKind::ValueAtTime { .. }
            | MetricKind::TimeWeightedAverage
            | MetricKind::ChangeFromReferenceAtTime { .. }
            | MetricKind::SeriesValues { .. } => series_unit,
            MetricKind::PercentChangeFromReferenceAtTime { .. } => Some("%".into()),
            MetricKind::ProbabilityOfCondition { .. } => Some("1".into()),
            _ if output == OutputKind::Fraction => Some("1".into()),
            _ => None,
        };
        metrics.push(MetricProvenance {
            resolved: resolve_metric(metric, continuous),
            output,
            unit,
            estimand: estimand.into(),
        });
    }
    Ok((metrics, series))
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
    let (MetricTarget::Endpoint(target), Some(scale)) = (&request.target, request.target.scale())
    else {
        return Ok(());
    };
    let Some(endpoint) = model
        .model
        .endpoints
        .iter()
        .find(|endpoint| endpoint.id == target.endpoint)
    else {
        return Ok(());
    };
    let Some(unit) = &endpoint.unit else {
        return Ok(());
    };
    // Under the model's unit definitions (issue #240) the conversion may cross a molar mass or a
    // potency equivalence (`nmol{morphine}/L` to `ng{morphine}/mL`, a morphine-equivalent output);
    // the request still writes its factor, and this checks it.
    let definitions = mantra_types::unit_definitions::ResolvedUnitDefinitions::from_optional(
        model.model.unit_definitions.as_ref(),
    )?;
    let expected = definitions
        .conversion(&unit.symbol, &scale.output_unit)
        .map_err(|e| {
            MantraError::Validation(format!(
                "scale output_unit `{}` is not a unit of the endpoint's dimension (`{}`), and \
                 no declared conversion reaches it: {e}",
                scale.output_unit, unit.symbol
            ))
        })?
        .factor;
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
    crate::reject_unassigned_mixture_class(model, "derived metrics")?;
    validate_model_at_supplied_latent(model, request, policy)
}

/// What a model with event rules cannot be asked (issue #512), each with its reason.
fn validate_model_events(
    model: &ExecutableModelPlan,
    request: &DerivedMetricRequest,
) -> Result<()> {
    if model.model_events.is_empty() {
        return Ok(());
    }
    if model.decision_seeds.is_some() {
        return Err(MantraError::Unsupported(
            "a decision gradient holds the ends of each piece of the trajectory fixed, and the \
             events of a model's own rules move with the decision: the gradient would leave out \
             what their moving jumps add"
                .into(),
        ));
    }
    if request.regimen.as_ref().is_some_and(|regimen| {
        matches!(
            regimen.burn_in,
            crate::derived_metrics::request::BurnInPolicy::PeriodicConvergence { .. }
        )
    }) {
        return Err(MantraError::Unsupported(
            "periodic_convergence takes equal compartment amounts at two cycle ends as a repeated \
             state, and a model with event rules also carries what its rules have done (events \
             still due, registers, a threshold not yet re-armed); use fixed_cycles"
                .into(),
        ));
    }
    if (model.model_events.needs_decisions() || !model.model_events.conditions.is_empty())
        && request
            .metrics
            .iter()
            .any(|metric| matches!(metric.kind, MetricKind::IntegralToInfinity))
    {
        return Err(MantraError::Unsupported(
            "an integral to infinity needs a system that nothing changes after the window, and a \
             rule that watches the state (a threshold, a guard or a condition) can act at any time \
             after it"
                .into(),
        ));
    }
    Ok(())
}

/// [`validate_model`] for a caller that supplies the latent vector (issue #237,
/// [`evaluate_subject_metrics`]): an occasion- or period-level plan is accepted, since the caller
/// says which effects are in force; every other refusal is shared.
fn validate_model_at_supplied_latent(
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
                | mantra_model::GenericOdeSolverMethod::Tsit45Jet
        ) {
            return Err(MantraError::Unsupported(
                "integration_method `ode_output_integral` needs a diffsol-backed generic_ode \
                 solver (bdf, esdirk34 or tsit45); the native steppers (rodas4, rodas4_jet, \
                 tsit45_jet) have no output integration"
                    .into(),
            ));
        }
    }
    validate_scale_units(model, request)?;
    validate_levels(model, request)?;
    validate_model_events(model, request)?;
    validate_integral_to_infinity(model, request, policy)?;
    // A decision-seeded plan resolves doses at execution only to carry the decision block through
    // them (issue #66 stage 3); its dose times are still data, so its discontinuities are known.
    let mut resolves = crate::dose_events::resolves_doses_at_execution(model);
    if model.decision_seeds.is_some() {
        let mut without = model.clone();
        without.decision_seeds = None;
        resolves = crate::dose_events::resolves_doses_at_execution(&without);
    }
    if resolves && dose_values_move_event_times(model) {
        return Err(MantraError::Unsupported(
            "derived metrics do not support models whose dose values move an event time (a model \
             lag, rate, duration or lag spread, or an absorption model resolved at execution, \
             issue #99): the discontinuity times depend on the parameters; a model amount or \
             bioavailability moves none (issue #237)"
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

/// What a plan with occasion, period, lumped or group effects cannot be asked (issue #512), each
/// with its reason.
fn validate_levels(model: &ExecutableModelPlan, request: &DerivedMetricRequest) -> Result<()> {
    let by_occasion = model.occasion_block.is_some() || !model.iov_lumped.is_empty();
    if !by_occasion && model.group_chain.is_empty() {
        return Ok(());
    }
    if let Some(block) = &model.occasion_block {
        block.observed_rule("derived metrics")?;
    }
    if by_occasion && request.regimen.is_some() {
        return Err(MantraError::Unsupported(
            "a periodic regimen repeats one cycle until the state repeats, and a model whose \
             effects change by occasion has no such state: nothing says which occasion a generated \
             cycle belongs to. Give the doses, and whatever the occasion rule reads, in the events"
                .into(),
        ));
    }
    if request.numerics.integration_method
        == crate::derived_metrics::request::IntegrationMethod::OdeOutputIntegral
    {
        return Err(MantraError::Unsupported(
            "integration_method `ode_output_integral` integrates one solve with one set of \
             effects; `adaptive_probe` reads the same integral of a model with occasion, period, \
             lumped or group effects"
                .into(),
        ));
    }
    if model.decision_seeds.is_some() {
        return Err(MantraError::Unsupported(
            "a decision gradient is carried through the loop of a plan with subject-level effects \
             alone; a model with occasion, period, lumped or group effects has none"
                .into(),
        ));
    }
    if matches!(request.trajectory, TrajectorySpec::ObservedOutcome { .. })
        || request
            .metrics
            .iter()
            .any(|metric| matches!(metric.kind, MetricKind::ProbabilityOfCondition { .. }))
    {
        // A sample schedule names times, not the records a residual effect of an occasion scales.
        crate::reject_occasion_or_period_residual_effect_bindings(
            model,
            "a derived metric of an observed value",
        )?;
    }
    Ok(())
}

/// What an `integral_to_infinity` needs of the request and the model (issue #237), refused by
/// name: the continuous trajectory of the endpoint, no regimen (a periodic scenario never ends), no
/// decision seeds, and a kernel linear in its state whose probe carries its generator (one
/// compartment, mammillary without an absorption model, matrix exponential, a `generic_ode` on the
/// matrix-exponential backend because compilation proved it affine). Per realisation, a tail that
/// cannot be certified is a `tail_not_certified` status instead.
fn validate_integral_to_infinity(
    model: &ExecutableModelPlan,
    request: &DerivedMetricRequest,
    policy: &RuntimePolicy,
) -> Result<()> {
    let Some(metric) = request
        .metrics
        .iter()
        .find(|metric| matches!(metric.kind, MetricKind::IntegralToInfinity))
    else {
        return Ok(());
    };
    let refuse = |why: &str| {
        Err(MantraError::Unsupported(format!(
            "metric {}: an integral to infinity {why} (issue #237)",
            metric.id
        )))
    };
    if !matches!(
        request.trajectory,
        TrajectorySpec::ContinuousPrediction { .. }
    ) {
        return refuse(
            "reads the continuous trajectory; a sampled schedule's tail would be an \
             extrapolation, which is not given",
        );
    }
    if metric.series.is_some() {
        return refuse("is of the endpoint trajectory, not of a declared series");
    }
    if request.regimen.is_some() {
        return refuse("needs a scenario that ends; a periodic regimen never does");
    }
    if model.decision_seeds.is_some() {
        return refuse("has no decision gradient");
    }
    match &model.kernel {
        mantra_model::CompiledComponent::OneCompartmentLinear(_)
        | mantra_model::CompiledComponent::MatrixExponential(_) => Ok(()),
        mantra_model::CompiledComponent::MammillaryLinear(mammillary) => {
            if mammillary.dosing.absorption_model().is_some() {
                refuse(
                    "needs a state that is all compartment amounts; an absorption model's dose \
                     history is not one",
                )
            } else {
                Ok(())
            }
        }
        mantra_model::CompiledComponent::GenericOde(_) => {
            if crate::generic_ode_exponential::selected(model, policy.generic_ode_solver) {
                Ok(())
            } else {
                refuse(
                    "needs a generic_ode proved affine in its state and executed on the \
                     matrix-exponential backend; this one is not (or the integrator was \
                     requested), and a nonlinear system has no certified tail",
                )
            }
        }
        mantra_model::CompiledComponent::OneCompartmentMichaelisMenten(_)
        | mantra_model::CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | mantra_model::CompiledComponent::TransitAbsorptionLinear(_) => refuse(
            "needs a kernel linear in its state with no absorption history; this one is \
             nonlinear or carries a transit history, and has no certified tail",
        ),
    }
}

/// Whether a model's execution-time dose values move an event time (issue #237): a model-sourced
/// lag, rate, duration or lag spread moves a dose or an infusion edge, and a mammillary absorption
/// model resolved at execution has phase times of its own. A model amount or bioavailability scales
/// a dose at its data time, so the discontinuities stay the lowered stream's.
fn dose_values_move_event_times(model: &ExecutableModelPlan) -> bool {
    let moves = |source: &Option<mantra_model::DoseValueSource>| {
        !matches!(source, None | Some(mantra_model::DoseValueSource::Event))
    };
    model.model.dose_value_blocks().iter().any(|(_, values)| {
        values.lag_spread.is_some()
            || moves(&values.lag)
            || moves(&values.rate)
            || moves(&values.duration)
    }) || match &model.kernel {
        mantra_model::CompiledComponent::MammillaryLinear(mammillary) => {
            !mammillary.event_scoped_absorption.is_empty()
        }
        _ => false,
    }
}

/// The latent effects of one realisation (issue #237): the subject-level `eta`, one kappa vector
/// per occasion group and one effect vector per period group of the scenario's own schedules, in
/// schedule order, and the effects of the subject's own group at every tier, in the group chain's
/// order. Empty `occasion`/`period`/`group` on a single-level plan.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SubjectLatent {
    pub eta: Vec<f64>,
    pub occasion: Vec<Vec<f64>>,
    pub period: Vec<Vec<f64>>,
    pub group: Vec<f64>,
}

/// The numbers of occasion and period groups a plan's scenario has; zero where it has no such
/// block (a lumped declaration's effects are subject-level ones).
pub(super) fn level_groups(
    model: &ExecutableModelPlan,
    scenario: &SubjectEvents,
) -> Result<(usize, usize)> {
    if model.occasion_block.is_none() {
        return Ok((0, 0));
    }
    let (schedule, periods) =
        crate::occasions::build_subject_schedules_with_period(model, scenario)?;
    Ok((
        schedule.group_count(),
        periods
            .as_ref()
            .map_or(0, crate::occasions::SubjectPeriodSchedule::group_count),
    ))
}

impl SubjectLatent {
    /// Every effect of every level exactly zero.
    fn zero(model: &ExecutableModelPlan, scenario: &SubjectEvents) -> Result<Self> {
        let (occasions, periods) = level_groups(model, scenario)?;
        Ok(Self {
            eta: vec![0.0; model.eta_dimension()],
            occasion: vec![vec![0.0; model.kappa_dimension()]; occasions],
            period: vec![vec![0.0; model.period_dimension()]; periods],
            group: vec![0.0; model.group_dimension()],
        })
    }

    /// The effects above and below the subject level as the evaluators take them, refused unless
    /// they are exactly those the plan and the scenario have.
    fn levels(
        &self,
        model: &ExecutableModelPlan,
        scenario: &SubjectEvents,
    ) -> Result<LevelEffects> {
        if self.eta.len() != model.eta_dimension() || self.eta.iter().any(|v| !v.is_finite()) {
            return Err(MantraError::Validation(format!(
                "the supplied eta needs {} finite entries, got {}",
                model.eta_dimension(),
                self.eta.len()
            )));
        }
        if self.group.len() != model.group_dimension() || self.group.iter().any(|v| !v.is_finite())
        {
            return Err(MantraError::Validation(format!(
                "the model has {} group effect(s), each of which must be supplied and finite; got \
                 {}",
                model.group_dimension(),
                self.group.len()
            )));
        }
        let occasion = if model.occasion_block.is_some() {
            let (occasions, periods) = level_groups(model, scenario)?;
            if self.occasion.len() != occasions || self.period.len() != periods {
                return Err(MantraError::Validation(format!(
                    "the scenario has {occasions} occasion group(s) and {periods} period group(s); \
                     the supplied latent has {} and {}",
                    self.occasion.len(),
                    self.period.len()
                )));
            }
            let mut whole = self.eta.clone();
            for (vectors, width, tier) in [
                (&self.occasion, model.kappa_dimension(), "occasion"),
                (&self.period, model.period_dimension(), "period"),
            ] {
                for vector in vectors {
                    if vector.len() != width || vector.iter().any(|v| !v.is_finite()) {
                        return Err(MantraError::Validation(format!(
                            "each {tier} effect vector needs {width} finite entries, got {}",
                            vector.len()
                        )));
                    }
                    whole.extend_from_slice(vector);
                }
            }
            Some(whole)
        } else {
            if !self.occasion.is_empty() || !self.period.is_empty() {
                return Err(MantraError::Validation(
                    "a plan without an occasion block takes no occasion or period effects".into(),
                ));
            }
            None
        };
        Ok(LevelEffects {
            occasion,
            group: self.group.clone(),
        })
    }
}

/// Every metric of `request` on one subject's scenario at a supplied latent vector (issue #237):
/// the per-realisation reducer the population layers run, for a caller that draws or fixes the
/// latent effects itself (a paired counterfactual reads one subject's effects under two
/// scenarios). The request's `population` layer is not read. On an occasion- or period-level plan
/// the occasion-aware loop runs, the effects of the (occasion, period) pair in force at each read;
/// the scenario's schedules must have exactly as many groups as `latent` has vectors. Observation
/// records are dropped where nothing reads them. A group-level plan takes the effects of the subject's own group.
/// Refused by name: `observed_outcome` (a residual draw is not residual-free and needs a stream),
/// a `regimen` and everything [`compute_derived_metrics`] refuses for the model itself.
pub fn evaluate_subject_metrics(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    latent: &SubjectLatent,
    request: &DerivedMetricRequest,
    policy: &RuntimePolicy,
) -> Result<Vec<MetricResult>> {
    validate_request(request)?;
    validate_model_at_supplied_latent(model, request, policy)?;
    if matches!(request.trajectory, TrajectorySpec::ObservedOutcome { .. }) {
        return Err(MantraError::Unsupported(
            "evaluate_subject_metrics reads the residual-free trajectory; observed_outcome draws \
             through the observation law and is computed by the population layers"
                .into(),
        ));
    }
    if request.regimen.is_some() {
        return Err(MantraError::Unsupported(
            "evaluate_subject_metrics does not lower a regimen; give the scenario's doses in the \
             events"
                .into(),
        ));
    }
    let endpoint_index = target_endpoint_index(model, request)?;
    let scenario = scenario_of(model, subject);
    let levels = latent.levels(model, &scenario)?;
    evaluate_scenario(
        model,
        &scenario,
        &latent.eta,
        request,
        endpoint_index,
        policy,
        None,
        &levels,
    )
}

/// The target endpoint's index; a composite score is compiled against the plan instead (its
/// refusals raised before any realisation) and reads its items' own endpoints, so the index is
/// unused there.
fn target_endpoint_index(
    model: &ExecutableModelPlan,
    request: &DerivedMetricRequest,
) -> Result<usize> {
    match &request.target {
        MetricTarget::Endpoint(target) => model.endpoint_index(Some(&target.endpoint)),
        MetricTarget::Composite(target) => {
            crate::derived_metrics::composite::compile(model, target)?;
            Ok(0)
        }
    }
}

/// Reduces every requested metric on one already-built scenario (observation records stripped).
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_scenario(
    model: &ExecutableModelPlan,
    scenario: &SubjectEvents,
    eta: &[f64],
    request: &DerivedMetricRequest,
    endpoint_index: usize,
    policy: &RuntimePolicy,
    noise: Option<&mut KeyedRng>,
    levels: &LevelEffects,
) -> Result<Vec<MetricResult>> {
    let mut cuts = discontinuities(model, scenario)?;
    let phase_cuts = if model.decision_seeds.is_some() {
        crate::absorption_phase_times(model, scenario, eta)?
    } else {
        Vec::new()
    };
    let horizon = event_horizon(model, &request.trajectory);
    let generated = generated_instants(
        model,
        scenario,
        eta,
        levels,
        policy.generic_ode_solver,
        horizon,
    )?;
    if !(phase_cuts.is_empty() && generated.is_empty()) {
        cuts.extend(phase_cuts.iter().copied());
        cuts.extend(generated);
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
    }
    let target = match &request.target {
        MetricTarget::Composite(target) => {
            return crate::derived_metrics::composite::evaluate(
                model, scenario, eta, request, target, policy, noise, levels, &cuts,
            )
        }
        MetricTarget::Endpoint(target) => target,
    };
    let factor = target.scale.as_ref().map_or(1.0, |s| s.factor);
    let mut sampler = KernelSampler {
        model,
        scenario,
        eta,
        solver: policy.generic_ode_solver,
        endpoint: target.endpoint.clone(),
        endpoint_index,
        factor,
        segments: segments_for(&request.trajectory, &cuts)?,
        evaluations: 0,
        track: model.decision_seeds.is_some(),
        phase_cuts,
        cache: Default::default(),
        levels: levels.clone(),
        horizon,
    };
    match &request.trajectory {
        TrajectorySpec::ContinuousPrediction { window, .. } => evaluate_continuous(
            &mut sampler,
            &request.metrics,
            &request.series,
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
            &request.series,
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
            &request.series,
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

#[allow(clippy::too_many_arguments)]
fn evaluate_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    scenario: &SubjectEvents,
    latent: &SubjectLatent,
    request: &DerivedMetricRequest,
    endpoint_index: usize,
    policy: &RuntimePolicy,
    noise: Option<&mut KeyedRng>,
) -> Result<RealisationResult> {
    let levels = latent.levels(model, scenario)?;
    let (metrics, steady_state) = match &request.regimen {
        None => (
            evaluate_scenario(
                model,
                scenario,
                &latent.eta,
                request,
                endpoint_index,
                policy,
                noise,
                &levels,
            )?,
            None,
        ),
        Some(regimen) => {
            let (metrics, evidence) = crate::derived_metrics::periodic::evaluate(
                model,
                subject,
                &latent.eta,
                &levels,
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
        frem: None,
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
        MetricStatus::ReferenceZero => "reference_zero",
        MetricStatus::ReferenceNonFinite => "reference_non_finite",
        MetricStatus::ReferenceMissing => "reference_missing",
        MetricStatus::ReferenceCensored => "reference_censored",
        MetricStatus::IncompleteWindow => "incomplete_window",
        MetricStatus::Indeterminate => "indeterminate",
        MetricStatus::TailNotCertified => "tail_not_certified",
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
    let interval = request
        .summary
        .as_ref()
        .and_then(|summary| summary.indicator_interval);
    let points: Vec<f64> = request
        .summary
        .as_ref()
        .map(|summary| summary.event_time_points.clone())
        .unwrap_or_default();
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
            let output = spec.kind.output_kind();
            let quantity = output.quantity();
            let mut status_counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut sample = Vec::new();
            let mut metrics: Vec<&MetricResult> = Vec::with_capacity(own.len());
            for result in &own {
                let metric: &MetricResult = result
                    .metrics
                    .iter()
                    .find(|metric| metric.id == spec.id)
                    .expect("every result carries every requested metric");
                metrics.push(metric);
                *status_counts
                    .entry(status_key(metric.status).into())
                    .or_insert(0) += 1;
                if metric.status != MetricStatus::Ok {
                    continue;
                }
                match output {
                    OutputKind::Time => sample.extend(metric.time),
                    OutputKind::Scalar | OutputKind::Fraction => sample.extend(metric.value),
                    _ => {}
                }
            }
            let mut indicator = None;
            let mut count = None;
            let mut event_time = None;
            let mut series = Vec::new();
            let mut summarised = None;
            match output {
                OutputKind::Indicator => {
                    let built = summaries::indicator_summary(
                        &metrics,
                        failed,
                        realisations_per_subject,
                        interval,
                    );
                    summarised = Some(built.true_count + built.false_count + built.unknown_count);
                    indicator = Some(built);
                }
                OutputKind::Count | OutputKind::Episodes => {
                    let counts = summaries::counts(&metrics);
                    sample = counts.iter().map(|&c| c as f64).collect();
                    count = Some(summaries::count_summary(&counts));
                }
                OutputKind::EventTime => {
                    event_time = summaries::event_time_summary(&metrics, &points);
                    summarised = Some(
                        event_time
                            .as_ref()
                            .map_or(0, |e| e.state_counts.values().sum()),
                    );
                }
                OutputKind::TimeSeries => {
                    series = summaries::series_summary(&metrics, probabilities);
                    summarised = Some(
                        metrics
                            .iter()
                            .filter(|m| m.status == MetricStatus::Ok)
                            .count(),
                    );
                }
                _ => {}
            }
            sample.sort_by(f64::total_cmp);
            let (mean, standard_deviation) = summaries::moments(&sample);
            summaries.push(PopulationSummary {
                subject: subject.subject.clone(),
                metric_id: spec.id.clone(),
                quantity: quantity.into(),
                requested: realisations_per_subject,
                evaluated: own.len(),
                failed,
                summarised: summarised.unwrap_or(sample.len()),
                status_counts,
                quantiles: if sample.is_empty() {
                    Vec::new()
                } else {
                    probabilities
                        .iter()
                        .map(|&p| (p, summaries::quantile(&sample, p)))
                        .collect()
                },
                mean,
                standard_deviation,
                indicator,
                count,
                event_time,
                series,
            });
        }
    }
    summaries
}

/// One draw of every effect a subject has (issue #512): its own, one vector per occasion and per
/// period group of its schedule, and its groups'. `stream(key, level)` is the stream of one draw at
/// one level; a group's is keyed by its label, so every member of the group reads the same draw.
fn drawn_latent(
    model: &ExecutableModelPlan,
    scenario: &SubjectEvents,
    membership: &crate::group_membership::GroupMembership,
    stream: &dyn Fn(&str, &str) -> KeyedRng,
) -> Result<SubjectLatent> {
    let own = &scenario.subject.0;
    let eta = crate::simulate::sample_eta(model.omega_lower()?, &mut stream(own, ""));
    let (occasion, period) = if model.occasion_block.is_some() {
        let (schedule, periods) =
            crate::occasions::build_subject_schedules_with_period(model, scenario)?;
        crate::simulate::draw_occasion_levels(model, &schedule, periods.as_ref(), &|purpose| {
            stream(own, &format!(":{purpose}"))
        })?
    } else {
        Default::default()
    };
    let mut group = Vec::with_capacity(model.group_dimension());
    if !model.group_chain.is_empty() {
        for (tier, label) in membership.subject_group_path[&scenario.subject]
            .iter()
            .enumerate()
        {
            let purpose = crate::simulate::group_stream(&membership.tier_labels, tier, label);
            group.extend(crate::simulate::sample_eta(
                model.sigma_group_lower(tier)?,
                &mut stream(label, &format!(":{purpose}")),
            ));
        }
    }
    Ok(SubjectLatent {
        eta,
        occasion,
        period,
        group,
    })
}

/// The streams [`drawn_latent`] reads beside the subject's own, as the report names them.
fn level_purposes(
    model: &ExecutableModelPlan,
    experiment: Option<crate::frem::FremSimulationExperiment>,
) -> Vec<String> {
    let mut purposes = Vec::new();
    let mut add = |present: bool, purpose: &str| {
        if present {
            purposes.push(format!(
                "{VARIABILITY_PURPOSE}:<variability_draw>:{purpose}"
            ));
        }
    };
    add(
        model.occasion_block.is_some(),
        "occasion_random_effects:<occasion_group>:<label>",
    );
    add(
        model.period_block.is_some(),
        "period_random_effects:<period_group>:<label>",
    );
    add(
        !model.group_chain.is_empty(),
        "group_random_effects[/<tier>], keyed by the group's label",
    );
    let frem = experiment.and(model.frem());
    let joint = experiment == Some(crate::frem::FremSimulationExperiment::Joint);
    add(frem.is_some() && joint, "frem_covariates");
    add(
        frem.is_some_and(|block| block.categories.is_some()),
        "frem_cell",
    );
    add(
        frem.is_some_and(|block| block.covariates.iter().any(|c| c.ordinal.is_some())) && !joint,
        "frem_latents",
    );
    purposes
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
    if matches!(
        request.population,
        PopulationSpec::Individual {
            source: IndividualEffectSource::Ebe { .. }
        }
    ) {
        return Err(MantraError::Validation(
            "an EBE source is read from its artifact first (the CLI does it; a library caller uses \
             compute_derived_metrics_with_individual_effects)"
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
        None,
    )
}

/// The `individual` layer with effects read from an artifact (issue #255): the metrics run on the
/// events' subject the effects belong to, with the effects' provenance in the report.
pub fn compute_derived_metrics_with_individual_effects(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &DerivedMetricRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
    effects: &crate::derived_metrics::individual::IndividualEffects,
) -> Result<DerivedMetricReport> {
    let PopulationSpec::Individual {
        source: IndividualEffectSource::Ebe { subject, .. },
    } = &request.population
    else {
        return Err(MantraError::Validation(
            "individual effects from an artifact are consumed by an `individual` population with \
             an `ebe` source"
                .into(),
        ));
    };
    if &effects.provenance.subject != subject {
        return Err(MantraError::Validation(format!(
            "the effects are subject {}'s, the request names {subject}",
            effects.provenance.subject
        )));
    }
    let own: Vec<SubjectEvents> = population
        .subjects
        .iter()
        .filter(|s| &s.subject.0 == subject)
        .cloned()
        .collect();
    if own.is_empty() {
        return Err(MantraError::Validation(format!(
            "the events have no subject {subject}: a subject's empirical Bayes estimate is applied \
             to that subject's own scenario"
        )));
    }
    let restricted = SegmentedPopulation {
        total_records: own.iter().map(|s| s.events.len()).sum(),
        subjects: own,
        declarations: population.declarations.clone(),
    };
    run(
        &[ParameterDraw {
            source_draw: 0,
            model: Ok(model.clone()),
        }],
        None,
        &restricted,
        request,
        policy,
        model_hash,
        Some(effects),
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
        None,
    )
}

fn run(
    draws: &[ParameterDraw],
    source: Option<&BTreeMap<String, String>>,
    population: &SegmentedPopulation,
    request: &DerivedMetricRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
    individual: Option<&crate::derived_metrics::individual::IndividualEffects>,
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
            let first = draws.iter().find_map(|draw| draw.model.as_ref().err());
            MantraError::Validation(format!(
                "no parameter draw produced a usable model{}",
                first.map_or(String::new(), |why| format!("; the first says: {why}"))
            ))
        })?;
    let endpoint_index = target_endpoint_index(first_model, request)?;
    let (metric_provenance, series_provenance) =
        resolve_provenance(first_model, request, population)?;
    let observed = match &request.trajectory {
        TrajectorySpec::ObservedOutcome {
            noise_draws, seed, ..
        } => Some((
            *noise_draws,
            seed.expect("validated: observed_outcome carries a seed"),
        )),
        _ => None,
    };
    if observed.is_some() && request.target.composite().is_none() {
        // Issue #255: what the target endpoint's draw needs that a metric schedule does not carry
        // is refused by name, never drawn from an empty record.
        let endpoint = &first_model.endpoints[endpoint_index];
        if !endpoint.summary_statistic_ids.is_empty()
            || matches!(&endpoint.residual, mantra_model::ResidualError::Custom(custom) if custom.aggregate.is_some())
        {
            return Err(MantraError::Unsupported(
                "observed_outcome does not support aggregate (summary-statistic) endpoints: an \
                 aggregate record reports a summary of an underlying sample, which a metric \
                 schedule does not declare"
                    .into(),
            ));
        }
        if matches!(&endpoint.residual, mantra_model::ResidualError::Custom(custom) if custom.density_reads_clocks())
        {
            return Err(MantraError::Unsupported(
                "observed_outcome does not support a likelihood whose density reads the event \
                 time or a clock: a metric schedule point carries no record clock"
                    .into(),
            ));
        }
        if endpoint.reads_observed_lag {
            return Err(MantraError::Unsupported(
                "observed_outcome does not support observed-lag likelihoods: the lag chain needs \
                 the previous simulated observation of a record stream, not a metric schedule"
                    .into(),
            ));
        }
        if crate::hidden_markov::is_subject_scored(first_model.endpoint_residual(endpoint_index)) {
            return Err(MantraError::Unsupported(format!(
                "observed_outcome does not support a {}: its records are drawn from the subject's \
                 latent path or whole curve, not from one prediction",
                crate::hidden_markov::kind(first_model.endpoint_residual(endpoint_index))
            )));
        }
    }
    let fixed = match &request.population {
        PopulationSpec::Individual {
            source:
                IndividualEffectSource::Explicit {
                    eta,
                    occasion,
                    period,
                    group,
                },
        } => {
            if eta.len() != first_model.eta_dimension() || eta.iter().any(|v| !v.is_finite()) {
                return Err(MantraError::Validation(format!(
                    "explicit eta needs {} finite entries, got {} ({} finite)",
                    first_model.eta_dimension(),
                    eta.len(),
                    eta.iter().filter(|v| v.is_finite()).count()
                )));
            }
            Some(SubjectLatent {
                eta: eta.clone(),
                occasion: occasion.clone(),
                period: period.clone(),
                group: group.clone(),
            })
        }
        PopulationSpec::Individual {
            source: IndividualEffectSource::Ebe { .. },
        } => {
            let effects = individual.ok_or_else(|| {
                MantraError::Validation("an EBE source needs its effects read first".into())
            })?;
            if effects.latent.eta.len() != first_model.eta_dimension() {
                return Err(MantraError::Validation(
                    "the EBE's dimension is not the model's".into(),
                ));
            }
            Some(effects.latent.clone())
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
    // A FREM model's subjects are drawn under a named experiment; where none is drawn there is
    // nothing for one to name.
    let experiment = if variability_draws.is_some() {
        crate::frem::experiment_for(first_model, request.frem_experiment)?
    } else if request.frem_experiment.is_some() {
        return Err(MantraError::Validation(
            "frem_experiment names how `population` and `parameter_uncertainty` draw a FREM \
             model's subjects; `typical` and `individual` draw none"
                .into(),
        ));
    } else {
        None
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

    // The members of a group share its effects, so a population draw needs every subject's groups.
    let membership = if variability_draws.is_some() {
        crate::group_membership::resolve_group_membership(first_model, population)?
    } else {
        Default::default()
    };
    let evaluate = |task: &Task| -> Result<RealisationResult> {
        let draw = &draws[task.parameter_draw.unwrap_or(0)];
        let model = draw.model.as_ref().map_err(|message| {
            MantraError::Numerical(format!(
                "parameter draw {} could not be built upstream: {message}",
                draw.source_draw
            ))
        })?;
        let subject = &population.subjects[task.subject];
        let scenario = scenario_of(model, subject);
        let drawn = experiment
            .zip(task.variability_draw)
            .map(|(experiment, index)| {
                crate::frem::draw_subject(model, subject, index, true, experiment, &|name| {
                    let level = match name {
                        "random_effects" => String::new(),
                        other => format!(":{other}"),
                    };
                    KeyedRng::new(
                        seed.expect("validated: a stochastic layer carries a seed"),
                        None,
                        task.parameter_draw.unwrap_or(0),
                        &subject.subject.0,
                        &format!("{VARIABILITY_PURPOSE}:{index}{level}"),
                    )
                })
            })
            .transpose()?;
        let cell;
        let model = match &drawn {
            Some(drawn) => &drawn.model,
            None => {
                cell = crate::frem::recorded_cell(model, subject)?;
                &*cell
            }
        };
        let latent = match (&fixed, task.variability_draw) {
            (Some(latent), _) => latent.clone(),
            (None, Some(_)) if drawn.is_some() => SubjectLatent {
                eta: drawn.as_ref().expect("checked").eta.clone(),
                ..SubjectLatent::default()
            },
            (None, Some(index)) => drawn_latent(model, &scenario, &membership, &|key, level| {
                KeyedRng::new(
                    seed.expect("validated: a stochastic layer carries a seed"),
                    None,
                    task.parameter_draw.unwrap_or(0),
                    key,
                    &format!("{VARIABILITY_PURPOSE}:{index}{level}"),
                )
            })?,
            (None, None) => SubjectLatent::zero(model, &scenario)?,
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
            &scenario,
            &latent,
            request,
            endpoint_index,
            policy,
            noise_rng.as_mut(),
        )?;
        result.parameter_draw = task.parameter_draw;
        result.variability_draw = task.variability_draw;
        result.noise_draw = task.noise_draw;
        result.frem = drawn.map(|drawn| {
            Box::new(FremRealisation {
                covariates: drawn
                    .covariates
                    .into_iter()
                    .map(|covariate| FremRealisationCovariate {
                        covariate: covariate.covariate,
                        value: covariate.value,
                        unit: covariate.unit,
                        level: covariate.level,
                    })
                    .collect(),
                cell: drawn.cell.map(|cell| cell.levels).unwrap_or_default(),
            })
        });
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
        endpoint_id: request.target.id(),
        scale: request.target.scale().cloned(),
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
                level_purposes: if variability_draws.is_some() {
                    level_purposes(first_model, experiment)
                } else {
                    Vec::new()
                },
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
            metrics: metric_provenance,
            series: series_provenance,
            individual_effects: individual.map(|effects| effects.provenance.clone()),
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
/// A window of no positive length is an error. Public for analyses that read a fitted trajectory's
/// interval integrals directly (issue #281's interval exposure).
#[allow(clippy::too_many_arguments)]
pub fn endpoint_window_integral(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    policy: &RuntimePolicy,
    endpoint: &mantra_types::SemanticId,
    endpoint_index: usize,
    start: f64,
    end: f64,
) -> Result<MetricResult> {
    endpoint_window_integral_at(
        model,
        &scenario_of(model, subject),
        eta,
        &LevelEffects::default(),
        policy,
        endpoint,
        endpoint_index,
        start,
        end,
    )
}

/// [`endpoint_window_integral`] of a prepared `scenario` at the effects of every level.
#[allow(clippy::too_many_arguments)]
pub(crate) fn endpoint_window_integral_at(
    model: &ExecutableModelPlan,
    scenario: &SubjectEvents,
    eta: &[f64],
    levels: &LevelEffects,
    policy: &RuntimePolicy,
    endpoint: &mantra_types::SemanticId,
    endpoint_index: usize,
    start: f64,
    end: f64,
) -> Result<MetricResult> {
    use crate::derived_metrics::request::{
        EndpointTarget, EventSide, NumericsPolicy, PopulationSpec, Window,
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
        }
        .into(),
        trajectory: TrajectorySpec::ContinuousPrediction {
            window: Window { start, end },
            event_side: Some(EventSide::After),
            end_event_side: Some(EventSide::Before),
        },
        series: Vec::new(),
        metrics: vec![MetricSpec::new("integral", MetricKind::Integral)],
        population: PopulationSpec::Typical,
        numerics: NumericsPolicy::default(),
        summary: None,
        regimen: None,
        frem_experiment: None,
    };
    validate_model_events(model, &request)?;
    let mut results = evaluate_scenario(
        model,
        scenario,
        eta,
        &request,
        endpoint_index,
        policy,
        None,
        levels,
    )?;
    results
        .pop()
        .ok_or_else(|| MantraError::Numerical("the integral metric returned no result".into()))
}
