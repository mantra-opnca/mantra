//! The `geometric_distance` likelihood (issue #501, `docs/geometric-residuals.md`): an observation
//! at time `t` is scored by its shortest distance to the endpoint's predicted curve, in declared
//! units of time and response.
//!
//! `p(y | t) = exp(-d(t, y)^2 / (2 s^2)) / Z(t)` with
//! `d(t, y)^2 = min_u ((t - u) / T)^2 + ((y - f(u)) / S)^2` over `u` in a declared interval, and
//! `Z(t)` the integral of the numerator over every response. The sampling times are fixed, so `Z`
//! is over the response alone, and it depends on the curve, so it is a term of the density and
//! never a constant that may be dropped.
//!
//! The law reads the whole curve, not one prediction, so a record is scored with its subject
//! (`mantra-engine`'s `geometric.rs`), never by itself.

use mantra_types::{MantraError, Result, SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    CompiledCustomLikelihood, ExecutableModelPlan, ExpectedInformationSupport, Expression,
    LikelihoodFamily, ObservationLikelihood, ScientificModel,
};

/// A length that counts as one unit of distance along an axis: a declared number, never estimated
/// and never read from the data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometricScale {
    pub value: f64,
    pub unit: Unit,
}

/// The part of the predicted curve a nearest point is sought on, in event time. It is one declared
/// interval for every subject, holds every scored record, and holds no dose, reset or other
/// change of the dynamics after its start.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometricInterval {
    pub start: f64,
    pub end: f64,
    pub unit: Unit,
}

/// A compiled `geometric_distance`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledGeometricDistance {
    pub time_scale: f64,
    pub response_scale: f64,
    pub start: f64,
    pub end: f64,
}

/// The declared scales and interval, checked.
pub fn compile(
    time_scale: &GeometricScale,
    response_scale: &GeometricScale,
    interval: &GeometricInterval,
) -> Result<CompiledGeometricDistance> {
    for (name, scale) in [("time", time_scale), ("response", response_scale)] {
        if !(scale.value > 0.0 && scale.value.is_finite()) {
            return Err(MantraError::Validation(format!(
                "geometric_distance: the {name} scale {} is not a positive number; a distance \
has no meaning without one",
                scale.value
            )));
        }
    }
    if !(interval.start.is_finite() && interval.end.is_finite() && interval.start < interval.end) {
        return Err(MantraError::Validation(format!(
            "geometric_distance: the interval [{}, {}] is not finite and increasing",
            interval.start, interval.end
        )));
    }
    if time_scale.unit != interval.unit {
        return Err(MantraError::Validation(format!(
            "geometric_distance: the time scale is in `{}` and the interval in `{}`; both are \
event times, written in one unit",
            time_scale.unit.symbol, interval.unit.symbol
        )));
    }
    Ok(CompiledGeometricDistance {
        time_scale: time_scale.value,
        response_scale: response_scale.value,
        start: interval.start,
        end: interval.end,
    })
}

/// The likelihood on the plan. Its per-record density is a sentinel that cannot be evaluated: a
/// path that would score its records one by one fails instead of scoring them wrongly.
pub(crate) fn resolve(
    compiled: CompiledGeometricDistance,
    dispersion: SemanticId,
    value: f64,
) -> CompiledCustomLikelihood {
    CompiledCustomLikelihood {
        declared_support: Some(crate::CustomSupport::Continuous),
        family: LikelihoodFamily::GeometricDistance,
        expected_information: ExpectedInformationSupport::MonteCarloScore,
        parameter_ids: vec![dispersion],
        parameter_values: vec![value],
        observed_nll: Expression::Log {
            arg: Box::new(Expression::Constant { value: -1.0 }),
        },
        censored_nll: None,
        right_censored_nll: None,
        interval_censored_nll: None,
        fisher_weight: None,
        expected_observation: None,
        bindings: None,
        mixed: None,
        observed_lag: None,
        hidden_markov: None,
        aggregate: None,
        geometric: Some(compiled),
    }
}

/// The compiled law of an endpoint's `residual`, if it is one.
pub fn of(residual: &crate::ResidualError) -> Option<&CompiledGeometricDistance> {
    match residual {
        crate::ResidualError::Custom(custom) => custom.geometric.as_ref(),
        _ => None,
    }
}

/// The time unit of every `geometric_distance` endpoint.
pub(crate) fn declared_time_units(model: &ScientificModel) -> Vec<Unit> {
    model
        .endpoints
        .iter()
        .filter_map(|endpoint| match &endpoint.likelihood {
            ObservationLikelihood::GeometricDistance { interval, .. } => {
                Some(interval.unit.clone())
            }
            _ => None,
        })
        .collect()
}

/// Refuses, by name, the models whose curve is known to change its law of motion inside a
/// subject: the nearest point is sought on one smooth curve.
pub(crate) fn refuse_unsupported(plan: &ExecutableModelPlan) -> Result<()> {
    match plan
        .endpoints
        .iter()
        .find(|endpoint| of(&endpoint.residual).is_some())
    {
        None => Ok(()),
        Some(endpoint) => refuse_no_single_curve(plan, &endpoint.id),
    }
}

/// Refuses, by name, a plan under which `endpoint`'s prediction is not one smooth curve of a
/// subject.
pub fn refuse_no_single_curve(plan: &ExecutableModelPlan, endpoint: &SemanticId) -> Result<()> {
    let process_noise = plan.process_noise().is_some();
    let what = [
        (
            plan.occasion_block.is_some() || plan.period_block.is_some(),
            "occasion- or period-level random effects, which change the curve between occasions",
        ),
        (
            !plan.iov_lumped.is_empty(),
            "lumped occasion effects, which change the curve between occasions",
        ),
        (
            !plan.model_events.is_empty(),
            "model-triggered events, which change the curve at times the model computes",
        ),
        (
            process_noise,
            "process noise, under which the prediction is not one curve",
        ),
        (
            !plan.model.spatial_fields.is_empty(),
            "a spatial field, whose records choose a sensor",
        ),
    ]
    .into_iter()
    .find_map(|(present, what)| present.then_some(what));
    match what {
        None => Ok(()),
        Some(what) => Err(MantraError::Unsupported(format!(
            "endpoint {}: geometric_distance seeks the nearest point on one smooth curve, and \
this model has {what} (issue #501)",
            endpoint.0
        ))),
    }
}
