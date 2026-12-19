//! Unit validation of a decision request (issue #71).
//!
//! Decision values are written into event records as raw numbers, and a criterion's target or
//! condition value is compared with a metric computed in the endpoint's own unit, so a declared
//! unit that is not the unit the numbers are really in is a silent scale error. Two checks:
//!
//! - a decision's `unit` must be the event document's unit for the field it binds
//!   (`event_amount` in the amount unit, times and intervals in the time unit, `infusion_rate` in
//!   amount per time), by dimension and scale;
//! - a `Condition`/`target_loss` `unit` must be the unit of the metric it is compared with,
//!   whenever the metric's unit is derivable: the endpoint's declared unit (after an explicit
//!   scale), times the event time unit for an integral, the time unit for a time-valued metric.
//!
//! Anything that cannot be derived (an endpoint with no declared unit, an event document with no
//! units) is not checked, never assumed.

use crate::request::{Criterion, DecisionKind, DecisionRequest, MetricRef, Statistic};
use mantra_data::CanonicalEventDocument;
use mantra_engine::derived_metrics::MetricKind;
use mantra_model::ExecutableModelPlan;
use mantra_types::unit_definitions::ResolvedUnitDefinitions;
use mantra_types::units::UnitSignature;
use mantra_types::{MantraError, Result, Unit};

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

fn same(a: &UnitSignature, b: &UnitSignature) -> bool {
    a.agrees(b, 1e-9)
}

/// Every unit is read under the model's and the event template's unit definitions merged (issue
/// #240): a substance-tagged unit agrees only with the same substance. Nothing is converted.
fn parse(defs: &ResolvedUnitDefinitions, symbol: &str, what: &str) -> Result<UnitSignature> {
    Unit::new(symbol)
        .and_then(|u| defs.signature(&u.symbol))
        .map_err(|e| invalid(format!("{what}: {e}")))
}

struct EventUnits {
    time: UnitSignature,
    amount: UnitSignature,
}

fn event_units(
    template: &CanonicalEventDocument,
    defs: &ResolvedUnitDefinitions,
) -> Result<Option<EventUnits>> {
    let Some(units) = &template.units else {
        return Ok(None);
    };
    Ok(Some(EventUnits {
        time: parse(defs, &units.time, "event document time unit")?,
        amount: parse(defs, &units.amount, "event document amount unit")?,
    }))
}

/// The unit a decision of `kind` must carry to be the unit of the event field it writes.
fn expected_decision_unit(kind: &DecisionKind, events: &EventUnits) -> Result<UnitSignature> {
    Ok(match kind {
        DecisionKind::EventAmount => events.amount.clone(),
        DecisionKind::EventTime
        | DecisionKind::EventLag
        | DecisionKind::DoseInterval
        | DecisionKind::InfusionDuration => events.time.clone(),
        DecisionKind::InfusionRate => events
            .amount
            .div(&events.time)
            .map_err(|e| invalid(e.to_string()))?,
    })
}

/// The unit a metric's value is in, when the model and events declare enough to say.
fn metric_unit(
    plan: &ExecutableModelPlan,
    metric: &MetricRef,
    events: Option<&EventUnits>,
    defs: &ResolvedUnitDefinitions,
) -> Result<Option<UnitSignature>> {
    let endpoint_unit = || -> Result<Option<UnitSignature>> {
        let target = match &metric.target {
            mantra_engine::derived_metrics::MetricTarget::Composite(target) => {
                return parse(defs, &target.composite.unit, "a composite score's unit").map(Some);
            }
            mantra_engine::derived_metrics::MetricTarget::Endpoint(target) => target,
        };
        if let Some(scale) = &target.scale {
            return parse(defs, &scale.output_unit, "scale output_unit").map(Some);
        }
        let Some(endpoint) = plan
            .model
            .endpoints
            .iter()
            .find(|e| e.id == target.endpoint)
        else {
            return Ok(None);
        };
        endpoint
            .unit
            .as_ref()
            .map(|u| {
                defs.signature(&u.symbol)
                    .map_err(|e| invalid(e.to_string()))
            })
            .transpose()
    };
    // A metric on a derived series is in the series' unit, which the engine derives and checks
    // (issue #255); it is not re-derived here.
    if metric.metric_series.is_some() {
        return Ok(None);
    }
    let dimensionless = || parse(defs, "1", "dimensionless").map(Some);
    Ok(match &metric.metric {
        MetricKind::ChangeFromReferenceAtTime { .. } => endpoint_unit()?,
        MetricKind::PercentChangeFromReferenceAtTime { .. } => Some(parse(defs, "%", "percent")?),
        MetricKind::ProbabilityOfCondition { .. }
        | MetricKind::ConditionFraction { .. }
        | MetricKind::ConditionDurationFraction { .. } => dimensionless()?,
        MetricKind::RestrictedEventFreeTime { .. }
        | MetricKind::TimeOfNthCrossing { .. }
        | MetricKind::LastCrossing { .. } => events.map(|e| e.time.clone()),
        MetricKind::ExcessIntegral { .. } | MetricKind::DeficitIntegral { .. } => {
            match (endpoint_unit()?, events) {
                (Some(value), Some(events)) => Some(
                    value
                        .mul(&events.time)
                        .map_err(|e| invalid(e.to_string()))?,
                ),
                _ => None,
            }
        }
        MetricKind::SlopeAtTime { .. }
        | MetricKind::MaximumRateOfChange
        | MetricKind::MinimumRateOfChange => match (endpoint_unit()?, events) {
            (Some(value), Some(events)) => Some(
                value
                    .div(&events.time)
                    .map_err(|e| invalid(e.to_string()))?,
            ),
            _ => None,
        },
        MetricKind::Maximum
        | MetricKind::Minimum
        | MetricKind::ValueAtTime { .. }
        | MetricKind::TimeWeightedAverage => endpoint_unit()?,
        MetricKind::Integral | MetricKind::IntegralToInfinity => match (endpoint_unit()?, events) {
            (Some(value), Some(events)) => Some(
                value
                    .mul(&events.time)
                    .map_err(|e| invalid(e.to_string()))?,
            ),
            _ => None,
        },
        MetricKind::TimeOfMaximum { .. }
        | MetricKind::TimeOfMinimum { .. }
        | MetricKind::FirstCrossing { .. }
        | MetricKind::DurationAbove { .. }
        | MetricKind::DurationBelow { .. } => events.map(|e| e.time.clone()),
        // An indicator, count, event time, series or episode list is not compared with a unit:
        // criteria reduce it by rate, count or censored event-time statistics.
        MetricKind::ConditionAtTime { .. }
        | MetricKind::AnyCondition { .. }
        | MetricKind::AllCondition { .. }
        | MetricKind::FirstAttainment { .. }
        | MetricKind::FirstSustainedAttainment { .. }
        | MetricKind::TimeToCondition { .. }
        | MetricKind::CrossingCount { .. }
        | MetricKind::EpisodeCount { .. }
        | MetricKind::Episodes { .. }
        | MetricKind::SeriesValues { .. } => None,
    })
}

fn check_declared(
    plan: &ExecutableModelPlan,
    metric: &MetricRef,
    events: Option<&EventUnits>,
    unit: &Option<String>,
    what: &str,
    defs: &ResolvedUnitDefinitions,
) -> Result<()> {
    let Some(symbol) = unit else { return Ok(()) };
    let declared = parse(defs, symbol, what)?;
    if let Some(native) = metric_unit(plan, metric, events, defs)? {
        if !same(&declared, &native) {
            let hint = if declared.is_commensurable(&native) {
                " (same dimension, different scale: the metric is compared in its own unit)"
            } else {
                ""
            };
            return Err(invalid(format!(
                "{what}: declared `{symbol}` but the metric is computed in a unit of scale {:e} \
({}){hint}",
                native.scale(),
                native.dimension()
            )));
        }
    }
    Ok(())
}

fn check_criterion(
    plan: &ExecutableModelPlan,
    events: Option<&EventUnits>,
    criterion: &Criterion,
    defs: &ResolvedUnitDefinitions,
) -> Result<()> {
    match &criterion.statistic {
        Statistic::TargetLoss { metric, unit, .. } => check_declared(
            plan,
            metric,
            events,
            unit,
            &format!("criterion `{}` target unit", criterion.id),
            defs,
        ),
        Statistic::Attainment { conditions } => {
            for condition in conditions {
                check_declared(
                    plan,
                    &condition.metric,
                    events,
                    &condition.unit,
                    &format!("criterion `{}` condition unit", criterion.id),
                    defs,
                )?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Validate the units a decision request declares against the plan and the event template.
pub(crate) fn validate_units(
    plan: &ExecutableModelPlan,
    template: &CanonicalEventDocument,
    request: &DecisionRequest,
) -> Result<()> {
    let definitions = mantra_engine::unit_boundary::boundary_definitions(
        plan,
        template.unit_definitions.as_ref(),
    )?;
    let defs = &definitions;
    let events = event_units(template, defs)?;
    for decision in &request.decisions {
        let declared = parse(
            defs,
            &decision.unit,
            &format!("decision `{}` unit", decision.id),
        )?;
        if let Some(events) = &events {
            let expected = expected_decision_unit(&decision.kind, events)?;
            if !same(&declared, &expected) {
                let hint = if declared.is_commensurable(&expected) {
                    " (same dimension, different scale: the value is written into the events \
unconverted)"
                } else {
                    ""
                };
                return Err(invalid(format!(
                    "decision `{}`: unit `{}` is not the event document's unit for {:?}{hint}",
                    decision.id, decision.unit, decision.kind
                )));
            }
        }
    }
    for criterion in &request.criteria {
        check_criterion(plan, events.as_ref(), criterion, defs)?;
    }
    Ok(())
}
