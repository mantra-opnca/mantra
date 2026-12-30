//! Processed values (issue #317): a summary metric of a model signal over a declared finite
//! window, held as a scalar that the model's other expressions read.
//!
//! A processed value is part of the model. It names its source (an expression over the model's
//! own states and parameters, with its unit), one metric from the shared vocabulary
//! (`metric_contract::MetricKind`, the same definitions `mantra metrics` reads), one window and
//! when the value is available:
//!
//! - **after its window** (`after_window`): the realized metric of the subject's own trajectory,
//!   available from the instant the window closes and held from then on. Before that it has no
//!   value: a read there is refused per subject, unless the declaration states the value read
//!   before (`before: {kind: value}`), which is then a declared constant, never an imputation;
//! - **as a reference** (`reference`): the metric of the source alone under a declared regimen
//!   (a separate solve of the states the source depends on), available from the state start. It is
//!   a model-based reference predictor, never a summary of the subject's future trajectory, and a
//!   source that depends on a reader of the value is refused by name.
//!
//! The model reads it through `{"op": "processed", "id": ...}`, and whether it is available
//! through `{"op": "has_processed", "id": ...}`. Both resolve through synthetic slots the engine
//! fills per subject ([`value_slot`], [`available_slot`]), so every derivative path that reads a
//! data slot reads a processed value with the derivatives its computation gives it.

use std::collections::BTreeSet;

use mantra_types::unit_definitions::ResolvedUnitDefinitions;
use mantra_types::units::UnitSignature;
use mantra_types::{DoseAdministration, MantraError, Result, SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::clocks::{AnchorSelect, AnchorSelectName, TimeAnchor};
use crate::metric_contract::{BurnInPolicy, EventSide, MetricKind};
use crate::Expression;

/// The slot holding a processed value's value.
pub fn value_slot(id: &SemanticId) -> SemanticId {
    SemanticId(format!("__processed::{}", id.0))
}

/// The slot holding 1 where a processed value is available and 0 where it is not.
pub fn available_slot(id: &SemanticId) -> SemanticId {
    SemanticId(format!("__processed_available::{}", id.0))
}

/// The slot holding 1 while a processed value's window is open, which switches its quadrature.
pub fn window_slot(id: &SemanticId) -> SemanticId {
    SemanticId(format!("__processed_window::{}", id.0))
}

/// The hidden compartment integrating a processed value's source over its window.
pub fn quadrature_compartment(id: &SemanticId) -> SemanticId {
    SemanticId(format!("__processed_quadrature::{}", id.0))
}

/// True for a hidden quadrature compartment: never a model state, a reset target or an output.
pub fn is_quadrature_compartment(id: &SemanticId) -> bool {
    id.0.starts_with("__processed_quadrature::")
}

/// True for a class whose value is read off a running quadrature of its source.
pub fn needs_quadrature(class: MetricClass) -> bool {
    matches!(
        class,
        MetricClass::Integral | MetricClass::TimeWeightedAverage | MetricClass::ClippedIntegral
    )
}

/// The hidden compartments and right-hand sides the model's processed values need, in declared
/// order: `d q/dt = window * source`, the window slot 1 while the window is open.
pub fn quadratures(model: &crate::ScientificModel) -> Vec<(SemanticId, Expression)> {
    model
        .processed_values
        .iter()
        // A reference value is solved in its own model, which has its own quadrature.
        .filter(|value| matches!(value.availability, Availability::AfterWindow { .. }))
        .filter(|value| metric_class(&value.metric).is_ok_and(needs_quadrature))
        .map(|value| {
            (
                quadrature_compartment(&value.id),
                Expression::Multiply {
                    args: vec![
                        Expression::Fixed {
                            id: window_slot(&value.id),
                        },
                        value.source.expression.clone(),
                    ],
                },
            )
        })
        .collect()
}

/// True for a processed value's slot.
pub fn is_processed_slot(id: &SemanticId) -> bool {
    id.0.starts_with("__processed::")
        || id.0.starts_with("__processed_available::")
        || id.0.starts_with("__processed_window::")
}

/// One processed value of a model package (issue #317).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProcessedValue {
    pub id: SemanticId,
    pub source: ProcessedSource,
    pub metric: MetricKind,
    pub window: ProcessedWindow,
    pub availability: Availability,
    /// UCUM; it must be the metric's output unit given the source's (an integral the source's
    /// unit times a time, an average, extremum or value the source's, a duration or time a time,
    /// a fraction or count `1`).
    pub unit: Unit,
}

/// The signal a processed value reduces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProcessedSource {
    /// An expression over the model's states, parameters and covariates: a composition writes
    /// here the output port it reads, as flattening resolved it.
    pub expression: Expression,
    /// The signal's unit; a threshold of the metric is in this unit.
    pub unit: Unit,
    pub estimand: SourceEstimand,
    /// Where the signal came from, for a reader (`pk.CP`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Which trajectory the metric reduces. Only the residual-free continuous prediction drives a
/// model: a sampled schedule or a drawn observation is a different estimand, refused by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SourceEstimand {
    ContinuousPrediction,
    SampledPrediction,
    ObservedOutcome,
}

/// The window a metric reduces, on the event time axis. Both ends name the side of a
/// discontinuity (a dose, an infusion edge, a reset, a covariate change) they sit on: `after`
/// reads the trajectory just after one at the instant, `before` just before.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProcessedWindow {
    /// `[start, end]` in event time. Under a `reference` availability, the time within the
    /// analysed (final) cycle of the reference regimen.
    Literal {
        start: f64,
        end: f64,
        start_side: EventSide,
        end_side: EventSide,
    },
    /// `[anchor + start_offset, anchor + end_offset]` for one selected anchor of the subject's
    /// records (`first` or `{index: n}`, in canonical order): the first 24 h after the first dose
    /// is a `dose` anchor, `select: first`, offsets 0 and 24. With `select: last` the window is cut
    /// at every matching anchor and the value is the most recent closed one's, held until the
    /// next closes.
    Anchored {
        anchor: TimeAnchor,
        select: AnchorSelect,
        start_offset: f64,
        end_offset: f64,
        start_side: EventSide,
        end_side: EventSide,
    },
    /// From the selected anchor to the next one that matches the same anchor: the interval after
    /// dose `n` is a `dose` anchor with `select: {index: n}`. A subject without a following anchor
    /// has no such window and is refused by name. With `select: last`, every interval between
    /// consecutive matching anchors: the value is the most recent closed interval's (the latest
    /// dosing interval's AUC, trough or peak), held until the next closes.
    AnchorInterval {
        anchor: TimeAnchor,
        select: AnchorSelect,
        start_side: EventSide,
        end_side: EventSide,
    },
    /// Cycle `cycle` (from 1) of a declared regimen: a numeric event series whose value at each
    /// occurrence is the period (the series a `regimen_cycle_time` clock reads). With
    /// `steady_state`, the complete state at the starts of the cycles before it must have
    /// converged by the declared test, or the subject is refused by name.
    RegimenCycle {
        series: String,
        cycle: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        steady_state: Option<SteadyStateCheck>,
        start_side: EventSide,
        end_side: EventSide,
    },
}

/// The complete-state convergence test of issue #64 applied to the cycles of a subject's own
/// regimen: at each of the `consecutive_cycles` cycle starts before the window,
/// `max_i |s_k,i - s_{k-1},i| / (absolute_tolerance + relative_tolerance |s_k,i|) <= 1`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SteadyStateCheck {
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    pub consecutive_cycles: usize,
}

/// When a processed value is available.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Availability {
    /// The realized metric, from the instant its window closes.
    AfterWindow { before: BeforeAvailable },
    /// The metric of the source alone under a declared regimen, from the state start: a
    /// model-based reference predictor.
    Reference { regimen: ReferenceRegimen },
}

/// What a read of a processed value is before its window closes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum BeforeAvailable {
    /// No value: a read there is refused per subject by name.
    Refused,
    /// A declared constant, in the value's unit.
    Value { value: f64 },
}

/// A periodic regimen solved for the source alone: its cycle repeats every `period`, run as
/// `burn_in` says (`fixed_cycles`, never called steady state, or `periodic_convergence`, the
/// complete-state certificate of issue #64), and the window is read in the final cycle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReferenceRegimen {
    pub cycle: Vec<ReferenceDose>,
    pub period: f64,
    pub burn_in: BurnInPolicy,
}

/// One dose of a reference cycle, at `offset` into the cycle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReferenceDose {
    /// The selected dose record of the subject (its amount, route, rate or duration,
    /// bioavailability and data lag), given again at `offset`: a reference built from the
    /// subject's own dose, which is data.
    FromDose {
        offset: f64,
        anchor: TimeAnchor,
        select: AnchorSelect,
    },
    /// A dose stated by the model.
    Declared {
        offset: f64,
        administration: DoseAdministration,
        amount: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rate: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lag: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bioavailability: Option<f64>,
    },
}

impl ReferenceDose {
    pub fn offset(&self) -> f64 {
        match self {
            Self::FromDose { offset, .. } | Self::Declared { offset, .. } => *offset,
        }
    }
}

/// How a metric's value is reached and differentiated as a processed value. Every
/// [`MetricKind`] is classified here, exhaustively: a metric the computing layer adds must be
/// classified before a model can select it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricClass {
    /// `integral` and its normalisations: a running quadrature of the source over the window.
    Integral,
    TimeWeightedAverage,
    /// An extremum's value or its time.
    Extremum {
        maximum: bool,
        time: bool,
    },
    ValueAtTime,
    /// The time of a crossing of the threshold (first, `n`-th or last).
    CrossingTime,
    /// The time the source spends above or below a threshold.
    Duration,
    /// `integral max(y - c, 0)` or `integral max(c - y, 0)`.
    ClippedIntegral,
    ConditionDurationFraction,
    SlopeAtTime,
    ChangeFromReference,
    /// `min(T, horizon) - origin` for the first time a condition holds.
    RestrictedEventFreeTime,
    /// A count: a value, piecewise constant in the parameters, so it has no derivative.
    Count,
}

impl MetricClass {
    /// Why this class has no derivative a fit could use, if it has none.
    pub fn non_differentiable(self) -> Option<&'static str> {
        match self {
            Self::Count => Some(
                "a count is piecewise constant in the parameters: its derivative is zero almost \
                 everywhere and undefined where the count changes",
            ),
            _ => None,
        }
    }
}

/// The class of `metric` as a processed value, or why it cannot be one.
pub fn metric_class(metric: &MetricKind) -> std::result::Result<MetricClass, String> {
    use MetricKind as K;
    let nonnumeric = |output: &str| {
        Err(format!(
            "its output is {output}, which no model input reads without a declared typed \
             mapping (none is defined)"
        ))
    };
    match metric {
        K::Integral => Ok(MetricClass::Integral),
        K::IntegralToInfinity => Err(
            "an integral to infinity has no finite window, so no instant at which a model input \
             could read it (issue #237)"
                .into(),
        ),
        K::TimeWeightedAverage => Ok(MetricClass::TimeWeightedAverage),
        K::Maximum => Ok(MetricClass::Extremum {
            maximum: true,
            time: false,
        }),
        K::Minimum => Ok(MetricClass::Extremum {
            maximum: false,
            time: false,
        }),
        K::TimeOfMaximum { .. } => Ok(MetricClass::Extremum {
            maximum: true,
            time: true,
        }),
        K::TimeOfMinimum { .. } => Ok(MetricClass::Extremum {
            maximum: false,
            time: true,
        }),
        K::ValueAtTime { .. } => Ok(MetricClass::ValueAtTime),
        K::FirstCrossing { .. } | K::TimeOfNthCrossing { .. } | K::LastCrossing { .. } => {
            Ok(MetricClass::CrossingTime)
        }
        K::DurationAbove { .. } | K::DurationBelow { .. } => Ok(MetricClass::Duration),
        K::ExcessIntegral { .. } | K::DeficitIntegral { .. } => Ok(MetricClass::ClippedIntegral),
        K::ConditionDurationFraction { .. } => Ok(MetricClass::ConditionDurationFraction),
        K::SlopeAtTime { .. } => Ok(MetricClass::SlopeAtTime),
        K::ChangeFromReferenceAtTime { .. } | K::PercentChangeFromReferenceAtTime { .. } => {
            Ok(MetricClass::ChangeFromReference)
        }
        K::CrossingCount { .. } | K::EpisodeCount { .. } | K::ConditionFraction { .. } => {
            Ok(MetricClass::Count)
        }
        K::ConditionAtTime { .. } | K::AnyCondition { .. } | K::AllCondition { .. } => {
            nonnumeric("an indicator")
        }
        K::FirstAttainment { .. }
        | K::FirstSustainedAttainment { .. }
        | K::TimeToCondition { .. } => nonnumeric("a censored event time"),
        K::RestrictedEventFreeTime { .. } => Ok(MetricClass::RestrictedEventFreeTime),
        K::Episodes { .. } => nonnumeric("a list of episodes"),
        K::SeriesValues { .. } => nonnumeric("a series of values"),
        K::ProbabilityOfCondition { .. } => Err(
            "it reads the endpoint's observation distribution, and a processed value reduces the \
             residual-free prediction only"
                .into(),
        ),
        K::MaximumRateOfChange | K::MinimumRateOfChange => Err(
            "its value is an extremum of the time derivative, whose location needs the second \
             time derivative of the source, which is not derived"
                .into(),
        ),
    }
}

/// The `kind` a metric is written with (`duration_below`).
pub fn metric_name(metric: &MetricKind) -> String {
    serde_json::to_value(metric)
        .ok()
        .and_then(|value| value.get("kind").and_then(|k| k.as_str()).map(String::from))
        .unwrap_or_default()
}

fn refuse(label: &str, why: impl std::fmt::Display) -> MantraError {
    MantraError::Validation(format!("{label}: {why}"))
}

fn finite(label: &str, what: &str, value: f64) -> Result<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(refuse(
            label,
            format!("{what} is {value}, not a finite number"),
        ))
    }
}

/// The anchors a window may be cut at: a record the subject's events carry, or the state start.
/// A record-only anchor (`previous_record`, `previous_observation`) has no fixed instant.
fn check_anchor(
    label: &str,
    anchor: &TimeAnchor,
    select: &AnchorSelect,
    rolling: bool,
) -> Result<()> {
    if anchor.records_only() {
        return Err(refuse(
            label,
            format!(
                "a window cannot be anchored on `{}`, which has a value only at a record",
                anchor.kind()
            ),
        ));
    }
    // Issue #401: a subject's observed events belong to the hazard that reads them. A window cut at
    // one would make a structural value of the outcome being scored.
    if matches!(anchor, TimeAnchor::Event { .. } | TimeAnchor::AtRisk { .. }) {
        return Err(refuse(
            label,
            format!(
                "a window cannot be anchored on `{}`: only a time_to_event endpoint's own hazard \
                 reads its events",
                anchor.kind()
            ),
        ));
    }
    match select {
        AnchorSelect::Named(AnchorSelectName::First) => Ok(()),
        // The most recent window: re-cut at every matching anchor, the value of the latest closed
        // one held until the next closes.
        AnchorSelect::Named(AnchorSelectName::Last) if rolling => Ok(()),
        AnchorSelect::Index { index } if *index >= 1 => Ok(()),
        AnchorSelect::Index { .. } => Err(refuse(label, "an anchor index counts from 1")),
        AnchorSelect::Named(name) => Err(refuse(
            label,
            format!(
                "a window's anchor is selected as `first`, `{{index: n}}` (a fixed record of the \
                 subject) or `last` (the most recent window); `{}` reads a later anchor",
                match name {
                    AnchorSelectName::Last => "last",
                    AnchorSelectName::Next => "next",
                    AnchorSelectName::First => "first",
                }
            ),
        )),
    }
}

/// The checks a processed value's declaration passes on its own, before any model or subject:
/// the estimand, the metric's class and parameters, the window and the availability.
pub fn validate_declaration(
    label: &str,
    metric: &MetricKind,
    window: &ProcessedWindow,
    availability: &Availability,
    source: SourceEstimand,
) -> Result<()> {
    if source != SourceEstimand::ContinuousPrediction {
        return Err(MantraError::Unsupported(format!(
            "{label}: a processed value reduces the residual-free continuous prediction; a \
             sampled prediction or a drawn observation is a different estimand, not supported as \
             a model input (issue #317)"
        )));
    }
    let class = metric_class(metric).map_err(|why| {
        MantraError::Unsupported(format!(
            "{label}: metric `{}` cannot be a processed value: {why}",
            metric_name(metric)
        ))
    })?;
    check_metric(label, metric)?;
    match window {
        ProcessedWindow::Literal { start, end, .. } => {
            finite(label, "the window's start", *start)?;
            finite(label, "the window's end", *end)?;
            if end <= start {
                return Err(refuse(
                    label,
                    format!("the window [{start}, {end}] is empty or reversed"),
                ));
            }
        }
        ProcessedWindow::Anchored {
            anchor,
            select,
            start_offset,
            end_offset,
            ..
        } => {
            check_anchor(label, anchor, select, true)?;
            finite(label, "the window's start offset", *start_offset)?;
            finite(label, "the window's end offset", *end_offset)?;
            if end_offset <= start_offset {
                return Err(refuse(
                    label,
                    format!(
                        "the window's offsets [{start_offset}, {end_offset}] from its anchor are \
                         empty or reversed"
                    ),
                ));
            }
        }
        ProcessedWindow::AnchorInterval { anchor, select, .. } => {
            check_anchor(label, anchor, select, true)?;
        }
        ProcessedWindow::RegimenCycle {
            cycle,
            steady_state,
            ..
        } => {
            if *cycle == 0 {
                return Err(refuse(label, "a regimen cycle counts from 1"));
            }
            if let Some(check) = steady_state {
                check_steady_state(label, check)?;
                if check.consecutive_cycles as u64 >= u64::from(*cycle) {
                    return Err(refuse(
                        label,
                        format!(
                            "a steady-state check over {} consecutive cycle starts needs that many \
                             cycles before cycle {cycle}",
                            check.consecutive_cycles
                        ),
                    ));
                }
            }
        }
    }
    match availability {
        Availability::AfterWindow { before } => {
            if let BeforeAvailable::Value { value } = before {
                finite(label, "the value declared before the window closes", *value)?;
            }
        }
        Availability::Reference { regimen } => {
            check_regimen(label, regimen)?;
            let ProcessedWindow::Literal { start, end, .. } = window else {
                return Err(refuse(
                    label,
                    "a reference value's window is a `literal` window in the analysed cycle of its \
                     regimen; an anchored or regimen-cycle window reads the subject's own records",
                ));
            };
            if *start < 0.0 || *end > regimen.period {
                return Err(refuse(
                    label,
                    format!(
                        "the window [{start}, {end}] is not inside the reference regimen's cycle \
                         [0, {}]",
                        regimen.period
                    ),
                ));
            }
        }
    }
    let _ = class;
    Ok(())
}

fn check_steady_state(label: &str, check: &SteadyStateCheck) -> Result<()> {
    if !(check.absolute_tolerance.is_finite()
        && check.absolute_tolerance > 0.0
        && check.relative_tolerance.is_finite()
        && check.relative_tolerance >= 0.0)
    {
        return Err(refuse(
            label,
            "a steady-state test needs a positive absolute and a non-negative relative tolerance",
        ));
    }
    if check.consecutive_cycles == 0 {
        return Err(refuse(
            label,
            "a steady-state test compares at least one pair of cycle starts",
        ));
    }
    Ok(())
}

fn check_regimen(label: &str, regimen: &ReferenceRegimen) -> Result<()> {
    finite(label, "the reference regimen's period", regimen.period)?;
    if regimen.period <= 0.0 {
        return Err(refuse(
            label,
            "a reference regimen's period must be positive",
        ));
    }
    if regimen.cycle.is_empty() {
        return Err(refuse(
            label,
            "a reference regimen's cycle needs at least one dose",
        ));
    }
    for dose in &regimen.cycle {
        let offset = dose.offset();
        if !(offset.is_finite() && (0.0..regimen.period).contains(&offset)) {
            return Err(refuse(
                label,
                format!(
                    "a reference dose's offset {offset} is not in the cycle [0, {})",
                    regimen.period
                ),
            ));
        }
        match dose {
            ReferenceDose::FromDose { anchor, select, .. } => {
                if !matches!(anchor, TimeAnchor::Dose { .. }) {
                    return Err(refuse(
                        label,
                        format!(
                            "a reference dose is taken from a `dose` record, not a `{}` anchor",
                            anchor.kind()
                        ),
                    ));
                }
                check_anchor(label, anchor, select, false)?;
            }
            ReferenceDose::Declared {
                amount,
                rate,
                duration,
                lag,
                bioavailability,
                ..
            } => {
                finite(label, "a declared reference dose's amount", *amount)?;
                for (what, value) in [
                    ("rate", rate),
                    ("duration", duration),
                    ("lag", lag),
                    ("bioavailability", bioavailability),
                ] {
                    if let Some(value) = value {
                        finite(
                            label,
                            &format!("a declared reference dose's {what}"),
                            *value,
                        )?;
                    }
                }
            }
        }
    }
    match &regimen.burn_in {
        BurnInPolicy::FixedCycles { count } if *count == 0 => {
            Err(refuse(label, "a reference regimen runs at least one cycle"))
        }
        BurnInPolicy::PeriodicConvergence {
            absolute_tolerance,
            relative_tolerance,
            consecutive_cycles,
            maximum_cycles,
        } => {
            check_steady_state(
                label,
                &SteadyStateCheck {
                    absolute_tolerance: *absolute_tolerance,
                    relative_tolerance: *relative_tolerance,
                    consecutive_cycles: *consecutive_cycles,
                },
            )?;
            if maximum_cycles < consecutive_cycles {
                return Err(refuse(
                    label,
                    "a reference regimen's maximum cycles is fewer than its consecutive cycles",
                ));
            }
            Ok(())
        }
        BurnInPolicy::FixedCycles { .. } => Ok(()),
    }
}

/// A metric's own parameters as a processed value reads them: finite thresholds and times (each
/// time relative to the window's start, so not negative), no declared series (a processed value
/// reduces its source itself), and no observation-scale reference.
fn check_metric(label: &str, metric: &MetricKind) -> Result<()> {
    use crate::metric_contract::ReferenceSpec;
    use MetricKind as K;
    let time = |what: &str, value: f64| -> Result<()> {
        finite(label, what, value)?;
        if value < 0.0 {
            return Err(refuse(
                label,
                format!("{what} {value} is before the window's start (times are relative to it)"),
            ));
        }
        Ok(())
    };
    let condition = |condition: &crate::metric_contract::ConditionSpec| -> Result<()> {
        finite(label, "the condition's threshold", condition.threshold)?;
        if let Some(series) = &condition.series {
            return Err(MantraError::Unsupported(format!(
                "{label}: the condition names declared series `{series}`; a processed value's \
                 condition is on its source itself"
            )));
        }
        Ok(())
    };
    match metric {
        K::ValueAtTime { time: at, .. } | K::SlopeAtTime { time: at, .. } => time("the time", *at),
        K::FirstCrossing { threshold, .. }
        | K::DurationAbove { threshold, .. }
        | K::DurationBelow { threshold, .. }
        | K::CrossingCount { threshold, .. }
        | K::LastCrossing { threshold, .. }
        | K::ExcessIntegral { threshold }
        | K::DeficitIntegral { threshold } => finite(label, "the threshold", *threshold),
        K::TimeOfNthCrossing { threshold, n, .. } => {
            finite(label, "the threshold", *threshold)?;
            if *n == 0 {
                return Err(refuse(label, "a crossing count `n` starts at 1"));
            }
            Ok(())
        }
        K::ChangeFromReferenceAtTime {
            reference,
            time: at,
            ..
        }
        | K::PercentChangeFromReferenceAtTime {
            reference,
            time: at,
            ..
        } => {
            time("the time", *at)?;
            match reference {
                ReferenceSpec::TrajectoryValue { time: at, .. } => time("the reference time", *at),
                ReferenceSpec::ObservedScheduleValue { .. } => {
                    Err(MantraError::Unsupported(format!(
                        "{label}: an observed-schedule reference is a drawn observation; a \
                         processed value reads the residual-free prediction"
                    )))
                }
                ReferenceSpec::DeclaredCovariate { .. } | ReferenceSpec::DeclaredSeries { .. } => {
                    Ok(())
                }
            }
        }
        K::ConditionDurationFraction { condition: c } => condition(c),
        K::ConditionFraction {
            condition: c,
            times,
            ..
        } => {
            condition(c)?;
            times
                .iter()
                .try_for_each(|at| time("an assessment time", *at))
        }
        K::EpisodeCount { condition: c, .. } => condition(c),
        K::RestrictedEventFreeTime {
            condition: c,
            origin,
            horizon,
            ..
        } => {
            condition(c)?;
            time("the origin", *origin)?;
            time("the horizon", *horizon)?;
            if horizon <= origin {
                return Err(refuse(label, "the horizon must be after the origin"));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// What a metric's output unit is, given its source's: the quantity the declared unit must
/// match, and the time unit the declaration implies (which the events' time unit must equal in
/// scale, checked where the model meets an event document).
#[derive(Debug, Clone)]
pub struct UnitRule {
    /// The output's signature as the source and a time imply it, up to the time's scale.
    pub implies_time: bool,
}

/// Checks `unit` against `metric`'s output for a source in `source`, and returns the time unit
/// the declaration implies, if its output involves one (an integral's `unit / source`, a
/// duration's `unit`, a slope's `source / unit`). Which time is the events' to say: the caller
/// compares this with their time unit in scale.
pub fn check_unit(
    label: &str,
    metric: &MetricKind,
    source: &Unit,
    unit: &Unit,
    unit_definitions: &ResolvedUnitDefinitions,
) -> Result<Option<UnitSignature>> {
    // Read under the model's unit definitions (issue #240): a substance-tagged source keeps its
    // substance in every metric's unit.
    let signature = |unit: &Unit| {
        unit_definitions
            .signature(&unit.symbol)
            .map_err(|e| refuse(label, format!("unit `{}`: {e}", unit.symbol)))
    };
    let declared = signature(unit)?;
    let source_signature = signature(source)?;
    let time = signature(&Unit { symbol: "s".into() })?;
    let same = |a: &UnitSignature, b: &UnitSignature| a.agrees(b, 1e-12);
    let mismatch = |expected: &str| {
        refuse(
            label,
            format!(
                "declared in `{}`, but metric `{}` of a source in `{}` is {expected}",
                unit.symbol,
                metric_name(metric),
                source.symbol
            ),
        )
    };
    let class = metric_class(metric).map_err(|why| refuse(label, why))?;
    let as_time = |candidate: UnitSignature, expected: &str| -> Result<Option<UnitSignature>> {
        if candidate.is_commensurable(&time) {
            Ok(Some(candidate))
        } else {
            Err(mismatch(expected))
        }
    };
    match class {
        MetricClass::Integral | MetricClass::ClippedIntegral => as_time(
            declared
                .div(&source_signature)
                .map_err(|e| refuse(label, e))?,
            "the source's unit times a time",
        ),
        MetricClass::Extremum { time: true, .. }
        | MetricClass::CrossingTime
        | MetricClass::Duration
        | MetricClass::RestrictedEventFreeTime => as_time(declared, "a time"),
        MetricClass::SlopeAtTime => as_time(
            source_signature
                .div(&declared)
                .map_err(|e| refuse(label, e))?,
            "the source's unit per time",
        ),
        MetricClass::TimeWeightedAverage
        | MetricClass::Extremum { time: false, .. }
        | MetricClass::ValueAtTime => {
            if same(&declared, &source_signature) {
                Ok(None)
            } else {
                Err(mismatch("in the source's unit"))
            }
        }
        MetricClass::ChangeFromReference => {
            let expected = if matches!(metric, MetricKind::PercentChangeFromReferenceAtTime { .. })
            {
                signature(&Unit { symbol: "%".into() })?
            } else {
                source_signature
            };
            if same(&declared, &expected) {
                Ok(None)
            } else {
                Err(mismatch(
                    if matches!(metric, MetricKind::PercentChangeFromReferenceAtTime { .. }) {
                        "a percentage (`%`)"
                    } else {
                        "in the source's unit"
                    },
                ))
            }
        }
        MetricClass::ConditionDurationFraction | MetricClass::Count => {
            if same(&declared, &UnitSignature::dimensionless()) {
                Ok(None)
            } else {
                Err(mismatch("dimensionless (`1`)"))
            }
        }
    }
}

/// The processed values `expression` reads, by id.
pub fn processed_reads(expression: &Expression) -> BTreeSet<SemanticId> {
    let mut out = BTreeSet::new();
    if let Ok(value) = serde_json::to_value(expression) {
        collect_processed_reads(&value, &mut out);
    }
    out
}

/// The error a read of a processed value gives where the engine put none in scope.
pub fn not_in_scope(id: &SemanticId) -> MantraError {
    MantraError::Validation(format!(
        "processed value {} has no value here: it is in scope inside generic_ode dynamics, an \
         output or likelihood at a record, a dose value and an initial value, filled by the \
         engine per subject, never in a subject-level value (issue #317)",
        id.0
    ))
}

/// A processed value as a plan holds it: its declaration, its class, the time unit its
/// declaration implies (checked against the events' at binding) and the states its source
/// depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledProcessedValue {
    pub declaration: ProcessedValue,
    pub class: MetricClass,
    /// The time unit the declaration implies (an integral's `unit / source`, a duration's
    /// `unit`), whose scale the events' time unit must equal.
    pub implied_time: Option<UnitSignature>,
    /// The compartments (by index) the source reads, closed under the dynamics: the subsystem a
    /// reference regimen solves.
    pub upstream_states: Vec<usize>,
    /// The hidden quadrature compartment (an index into the compiled component's compartments)
    /// for an integral-family metric.
    pub quadrature: Option<usize>,
    /// The endpoints (indices into the plan's endpoints) whose prediction or likelihood reads the
    /// value outside a branch on its own `has_processed`: a record of one before the value is
    /// available is refused per subject.
    pub unguarded_endpoints: Vec<usize>,
    /// A reference value's own model: the source's states alone under its regimen.
    pub reference: Option<ReferencePlan>,
}

/// The series whose occurrences start a reference regimen's cycles, each valued with the period.
pub const REFERENCE_CYCLE_SERIES: &str = "__reference_cycle";
/// The processed value a reference model computes, over the analysed cycle.
pub const REFERENCE_VALUE: &str = "__reference";
/// The steady-state certificate a reference model checks at its final cycle starts.
pub const REFERENCE_CERTIFICATE: &str = "__reference_certificate";
/// The endpoint a reference model's value is read through.
pub const REFERENCE_ENDPOINT: &str = "__reference_endpoint";

/// The model a reference value is solved in (issue #317): the states the source depends on,
/// their dynamics and dose route, and the value itself as an ordinary processed value of it, over
/// the analysed cycle of the regimen, with the steady-state certificate where the regimen
/// declares one. The engine solves it per subject before the subject's own solve, at the same
/// derivative order, and the value is available from the state start.
#[derive(Debug, Clone)]
pub struct ReferencePlan {
    pub model: crate::ScientificModel,
    pub plan: std::sync::Arc<crate::ExecutableModelPlan>,
    /// How many cycles run: a fixed count, or `maximum_cycles` of a convergence test (so the
    /// value is one smooth function of the parameters, never one that switches cycle where the
    /// test first passes).
    pub cycles: usize,
    pub period: f64,
}

impl PartialEq for ReferencePlan {
    fn eq(&self, other: &Self) -> bool {
        self.model == other.model && self.cycles == other.cycles && self.period == other.period
    }
}

/// The reference model of `value` in `model` (issue #317).
fn reference_plan(
    model: &crate::ScientificModel,
    value: &ProcessedValue,
    regimen: &ReferenceRegimen,
    upstream: &BTreeSet<SemanticId>,
    label: &str,
) -> Result<ReferencePlan> {
    if model.population_mixture.is_some()
        || model.frem.is_some()
        || model
            .random_effects
            .iter()
            .any(|block| !block.level.is_subject())
    {
        return Err(MantraError::Unsupported(format!(
            "{label}: a reference value is solved for a subject-level model without a mixture or \
             FREM covariates (issue #317)"
        )));
    }
    if !model.model_events.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{label}: a reference value beside `model_events` rules is refused: whether the rules \
             act on the reference regimen, which has no records of the subject, is not declared \
             (issue #326)"
        )));
    }
    let crate::StructuralComponent::GenericOde {
        id,
        compartments,
        derivatives,
        dosing,
        initial_state,
        state_units,
        reactions,
        assignments,
        history: _,
        algebraic: _,
        process_noise: _,
    } = &model.components[0]
    else {
        unreachable!("processed values compile on a generic_ode only");
    };
    let mut routed = Vec::new();
    fn collect(value: &serde_json::Value, out: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(map) => {
                for (key, child) in map {
                    if matches!(
                        key.as_str(),
                        "dose_compartment" | "compartment" | "target_compartment"
                    ) {
                        if let Some(name) = child.as_str() {
                            out.push(name.to_string());
                        }
                    }
                    collect(child, out);
                }
            }
            serde_json::Value::Array(items) => items.iter().for_each(|i| collect(i, out)),
            _ => {}
        }
    }
    collect(
        &serde_json::to_value(dosing).unwrap_or_default(),
        &mut routed,
    );
    if let Some(outside) = routed
        .iter()
        .find(|c| !upstream.contains(&SemanticId((*c).clone())))
    {
        return Err(MantraError::Unsupported(format!(
            "{label}: the reference regimen's doses enter compartment {outside}, which the source \
             does not depend on, so they would never reach it (issue #317)"
        )));
    }
    let keep: Vec<usize> = compartments
        .iter()
        .enumerate()
        .filter(|(_, c)| upstream.contains(*c))
        .map(|(k, _)| k)
        .collect();
    let mut reduced = model.clone();
    reduced.components = vec![crate::StructuralComponent::GenericOde {
        id: id.clone(),
        compartments: keep.iter().map(|&k| compartments[k].clone()).collect(),
        derivatives: keep.iter().map(|&k| derivatives[k].clone()).collect(),
        dosing: dosing.clone(),
        initial_state: initial_state
            .iter()
            .filter(|(c, _)| upstream.contains(*c))
            .map(|(c, v)| (c.clone(), v.clone()))
            .collect(),
        state_units: state_units
            .iter()
            .filter(|(c, _)| upstream.contains(*c))
            .map(|(c, v)| (c.clone(), v.clone()))
            .collect(),
        // Each reaction restricted to the subsystem's states: the kept rows of `N v` are the
        // kept derivatives, and a reaction touching none of them is left out.
        reactions: reactions
            .iter()
            .filter_map(|reaction| {
                let mut kept = reaction.clone();
                kept.stoichiometry
                    .retain(|state, _| upstream.contains(state));
                (!kept.stoichiometry.is_empty()).then_some(kept)
            })
            .collect(),
        // Each assignment restricted to the subsystem's states, as the initial state is.
        assignments: assignments
            .iter()
            .filter_map(|assignment| {
                let mut kept = assignment.clone();
                kept.values.retain(|state, _| upstream.contains(state));
                (!kept.values.is_empty()).then_some(kept)
            })
            .collect(),
        // Processed values are refused beside delays, algebraic variables and process noise
        // (issue #22).
        history: Default::default(),
        algebraic: Vec::new(),
        process_noise: None,
    }];
    // An individual parameter that reads a state outside the subsystem has no value in it.
    let outside: BTreeSet<SemanticId> = compartments
        .iter()
        .filter(|c| !upstream.contains(*c))
        .cloned()
        .collect();
    reduced.individual_parameters.retain(|parameter| {
        crate::expression_leaf_ids(&parameter.expression, "state")
            .iter()
            .all(|state| !outside.contains(state))
    });
    let sigma = SemanticId("__reference_sigma".into());
    reduced
        .parameters
        .retain(|p| p.role != crate::ParameterRole::Residual);
    reduced.parameters.push(crate::PopulationParameter {
        id: sigma.clone(),
        value: 1.0,
        unit: value.unit.clone(),
        domain: crate::ParameterDomain::Positive,
        role: crate::ParameterRole::Residual,
    });
    let cycles = match regimen.burn_in {
        BurnInPolicy::FixedCycles { count } => count,
        BurnInPolicy::PeriodicConvergence { maximum_cycles, .. } => maximum_cycles,
    };
    let ProcessedWindow::Literal {
        start,
        end,
        start_side,
        end_side,
    } = value.window
    else {
        unreachable!("a reference window is literal (validated)");
    };
    let mut values = vec![ProcessedValue {
        id: SemanticId(REFERENCE_VALUE.into()),
        source: value.source.clone(),
        metric: value.metric.clone(),
        window: ProcessedWindow::Anchored {
            anchor: TimeAnchor::Marker {
                series: REFERENCE_CYCLE_SERIES.into(),
            },
            select: AnchorSelect::Index {
                index: cycles as u32,
            },
            start_offset: start,
            end_offset: end,
            start_side,
            end_side,
        },
        availability: Availability::AfterWindow {
            before: BeforeAvailable::Refused,
        },
        unit: value.unit.clone(),
    }];
    if let BurnInPolicy::PeriodicConvergence {
        absolute_tolerance,
        relative_tolerance,
        consecutive_cycles,
        ..
    } = regimen.burn_in
    {
        values.push(ProcessedValue {
            id: SemanticId(REFERENCE_CERTIFICATE.into()),
            source: value.source.clone(),
            // The certificate is the test at the cycle starts; its value is never read.
            metric: MetricKind::ValueAtTime {
                time: 0.0,
                event_side: Some(EventSide::After),
            },
            window: ProcessedWindow::RegimenCycle {
                series: REFERENCE_CYCLE_SERIES.into(),
                cycle: cycles as u32,
                steady_state: Some(SteadyStateCheck {
                    absolute_tolerance,
                    relative_tolerance,
                    consecutive_cycles,
                }),
                start_side: EventSide::After,
                end_side: EventSide::Before,
            },
            availability: Availability::AfterWindow {
                before: BeforeAvailable::Refused,
            },
            unit: value.source.unit.clone(),
        });
    }
    let output = SemanticId("__reference_out".into());
    reduced.processed_values = values;
    reduced.endpoints = vec![crate::Endpoint {
        id: SemanticId(REFERENCE_ENDPOINT.into()),
        component: id.clone(),
        prediction: crate::PredictionSource::Output { id: output.clone() },
        likelihood: serde_json::from_value(serde_json::json!({
            "kind": "additive_normal", "sigma_add": sigma.0
        }))
        .map_err(|e| MantraError::Validation(e.to_string()))?,
        unit: None,
    }];
    reduced.interface = Some(crate::ModelInterface {
        inputs: Vec::new(),
        outputs: vec![crate::OutputPort {
            id: output,
            unit: Some(value.unit.clone()),
            expression: Expression::Processed {
                id: SemanticId(REFERENCE_VALUE.into()),
            },
        }],
    });
    let plan = reduced.compile().map_err(|e| {
        MantraError::Validation(format!(
            "{label}: its reference model (the source's states alone under the regimen) does \
             not compile: {e}"
        ))
    })?;
    Ok(ReferencePlan {
        model: reduced,
        plan: std::sync::Arc::new(plan),
        cycles,
        period: regimen.period,
    })
}

impl CompiledProcessedValue {
    pub fn id(&self) -> &SemanticId {
        &self.declaration.id
    }

    pub fn label(&self) -> String {
        format!("processed value {}", self.declaration.id.0)
    }
}

fn leaf_ids(expression: &Expression, op: &str) -> BTreeSet<SemanticId> {
    crate::expression_leaf_ids(expression, op)
}

/// The states and processed values an expression reads, through individual parameters.
fn reads_through(
    expression: &Expression,
    definitions: &std::collections::BTreeMap<SemanticId, Expression>,
) -> (BTreeSet<SemanticId>, BTreeSet<SemanticId>) {
    let mut states = BTreeSet::new();
    let mut processed = BTreeSet::new();
    let mut stack = vec![expression.clone()];
    let mut seen = BTreeSet::new();
    while let Some(expression) = stack.pop() {
        states.extend(leaf_ids(&expression, "state"));
        processed.extend(processed_reads(&expression));
        for id in leaf_ids(&expression, "individual") {
            if seen.insert(id.clone()) {
                if let Some(definition) = definitions.get(&id) {
                    stack.push(definition.clone());
                }
            }
        }
    }
    (states, processed)
}

/// Compiles the model's processed values against its structure (issue #317): every declaration
/// checked on its own, every read naming a declared value, the units, and the dependency of each
/// source; a reference value whose source depends on a processed value is a cycle, refused by
/// name.
pub fn compile(
    model: &crate::ScientificModel,
    definitions: &std::collections::BTreeMap<SemanticId, Expression>,
) -> Result<Vec<CompiledProcessedValue>> {
    let unit_definitions = ResolvedUnitDefinitions::from_optional(model.unit_definitions.as_ref())?;
    let declared: BTreeSet<&SemanticId> = model.processed_values.iter().map(|p| &p.id).collect();
    let model_json = serde_json::to_value(model)
        .map_err(|e| MantraError::Validation(format!("model does not serialize: {e}")))?;
    let mut read = BTreeSet::new();
    collect_processed_reads(&model_json, &mut read);
    if let Some(unknown) = read.iter().find(|id| !declared.contains(id)) {
        return Err(MantraError::Validation(format!(
            "the model reads processed value {}, which it does not declare (issue #317)",
            unknown.0
        )));
    }
    if model.processed_values.is_empty() {
        return Ok(Vec::new());
    }
    let [crate::StructuralComponent::GenericOde {
        compartments,
        derivatives,
        ..
    }] = model.components.as_slice()
    else {
        return Err(MantraError::Unsupported(
            "processed values are read by a generic_ode component's dynamics; this model's \
             component is not one (issue #317)"
                .into(),
        ));
    };
    // Where each value is read without its own guard.
    let after_window: BTreeSet<&SemanticId> = model
        .processed_values
        .iter()
        .filter(|value| matches!(value.availability, Availability::AfterWindow { .. }))
        .map(|value| &value.id)
        .collect();
    let refuse_unguarded = |context: ReadContext, reads: BTreeSet<SemanticId>| -> Result<()> {
        if let Some(id) = reads.iter().find(|id| after_window.contains(id)) {
            return Err(MantraError::Validation(format!(
                "processed value {} is read {} without a guard, where it has no value before its \
                 window closes: read it inside the branch of a `select` on its own \
                 `has_processed`, or declare the value read before (`availability.before`) \
                 (issue #317)",
                id.0,
                context.describe()
            )));
        }
        Ok(())
    };
    for derivative in derivatives {
        refuse_unguarded(
            ReadContext::Dynamics,
            unguarded_reads(derivative, definitions),
        )?;
    }
    let sources = |value: serde_json::Value| -> Vec<SemanticId> {
        let mut ids = Vec::new();
        collect_individual_sources(&value, &mut ids);
        ids
    };
    let dose_json = serde_json::to_value((&model.dose_values, &model.components))
        .map_err(|e| MantraError::Validation(format!("model does not serialize: {e}")))?;
    for id in sources(dose_json) {
        let read = unguarded_reads(&Expression::Individual { id }, definitions);
        refuse_unguarded(ReadContext::Dose, read)?;
    }
    let mut endpoint_reads: Vec<BTreeSet<SemanticId>> = Vec::new();
    for endpoint in &model.endpoints {
        let mut reads = BTreeSet::new();
        let likelihood = serde_json::to_value(&endpoint.likelihood)
            .map_err(|e| MantraError::Validation(format!("model does not serialize: {e}")))?;
        let mut expressions = Vec::new();
        collect_expressions(&likelihood, &mut expressions);
        if let crate::PredictionSource::Output { id } = &endpoint.prediction {
            if let Some(port) = model
                .interface
                .as_ref()
                .and_then(|i| i.outputs.iter().find(|o| o.id == *id))
            {
                expressions.push(port.expression.clone());
            }
        }
        for expression in &expressions {
            reads.extend(unguarded_reads(expression, definitions));
        }
        endpoint_reads.push(reads);
    }
    let quadrature_ids: Vec<SemanticId> =
        quadratures(model).into_iter().map(|(id, _)| id).collect();
    let mut seen = BTreeSet::new();
    let mut compiled = Vec::new();
    for value in &model.processed_values {
        let label = format!("processed value {}", value.id.0);
        if value.id.0.is_empty() || value.id.0.contains("::") {
            return Err(refuse(&label, "an id is non-empty and has no `::`"));
        }
        if !seen.insert(&value.id) {
            return Err(refuse(&label, "declared more than once"));
        }
        validate_declaration(
            &label,
            &value.metric,
            &value.window,
            &value.availability,
            value.source.estimand,
        )?;
        let class = metric_class(&value.metric).map_err(|why| refuse(&label, why))?;
        let implied_time = check_unit(
            &label,
            &value.metric,
            &value.source.unit,
            &value.unit,
            &unit_definitions,
        )?;
        let (source_states, source_processed) =
            reads_through(&value.source.expression, definitions);
        if let Some(other) = source_processed.iter().next() {
            return Err(MantraError::Unsupported(format!(
                "{label}: its source reads processed value {}; a processed value reduces a signal \
                 of the model's states, not another processed value (issue #317)",
                other.0
            )));
        }
        if let Some(unknown) = source_states.iter().find(|s| !compartments.contains(s)) {
            return Err(refuse(
                &label,
                format!(
                    "its source reads state {}, which the model does not declare",
                    unknown.0
                ),
            ));
        }
        // The states the source depends on, closed under the dynamics.
        let mut upstream: BTreeSet<SemanticId> = source_states;
        let mut upstream_processed = BTreeSet::new();
        loop {
            let before = upstream.len();
            for (state, derivative) in compartments.iter().zip(derivatives) {
                if upstream.contains(state) {
                    let (states, processed) = reads_through(derivative, definitions);
                    upstream.extend(states);
                    upstream_processed.extend(processed);
                }
            }
            if upstream.len() == before {
                break;
            }
        }
        let mut reference = None;
        if let Availability::Reference { regimen } = &value.availability {
            if let Some(other) = upstream_processed.iter().next() {
                return Err(MantraError::Validation(format!(
                    "{label}: a reference value is solved before the subject's own trajectory, but \
                     its source depends on processed value {} through the dynamics of the states \
                     it reads, a dependency cycle (issue #317)",
                    other.0
                )));
            }
            reference = Some(reference_plan(model, value, regimen, &upstream, &label)?);
        }
        let quadrature = quadrature_ids
            .iter()
            .position(|id| *id == quadrature_compartment(&value.id))
            .map(|k| compartments.len() + k);
        let unguarded_endpoints = endpoint_reads
            .iter()
            .enumerate()
            .filter(|(_, reads)| reads.contains(&value.id))
            .map(|(index, _)| index)
            .collect();
        compiled.push(CompiledProcessedValue {
            declaration: value.clone(),
            class,
            quadrature,
            unguarded_endpoints,
            reference,
            implied_time,
            upstream_states: compartments
                .iter()
                .enumerate()
                .filter(|(_, state)| upstream.contains(*state))
                .map(|(index, _)| index)
                .collect(),
        });
    }
    Ok(compiled)
}

fn collect_processed_reads(value: &serde_json::Value, out: &mut BTreeSet<SemanticId>) {
    match value {
        serde_json::Value::Object(map) => {
            if matches!(
                map.get("op").and_then(serde_json::Value::as_str),
                Some("processed" | "has_processed")
            ) {
                if let Some(id) = map.get("id").and_then(serde_json::Value::as_str) {
                    out.insert(SemanticId(id.to_string()));
                }
            }
            map.values()
                .for_each(|child| collect_processed_reads(child, out));
        }
        serde_json::Value::Array(items) => items
            .iter()
            .for_each(|child| collect_processed_reads(child, out)),
        _ => {}
    }
}

/// Where a processed value is read, which decides when a read without its own guard is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReadContext {
    /// Inside generic_ode dynamics: every instant from the state start on.
    Dynamics,
    /// An output or likelihood at an observation record.
    Record,
    /// A dose value at its dose record.
    Dose,
    /// An initial value at the state start and at each reset.
    InitialState,
}

impl ReadContext {
    pub fn describe(self) -> &'static str {
        match self {
            Self::Dynamics => "inside generic_ode dynamics",
            Self::Record => "at an observation record",
            Self::Dose => "in a dose value or an initial value",
            Self::InitialState => "in an initial value",
        }
    }
}

/// The processed values `expression` reads in `context` outside a branch of a `select` on their
/// own `has_processed` (the branch where it is 1), through individual parameters.
pub fn unguarded_reads(
    expression: &Expression,
    definitions: &std::collections::BTreeMap<SemanticId, Expression>,
) -> BTreeSet<SemanticId> {
    let mut out = BTreeSet::new();
    let mut visited = BTreeSet::new();
    walk_guards(
        expression,
        definitions,
        &BTreeSet::new(),
        &mut visited,
        &mut out,
    );
    out
}

fn walk_guards(
    expression: &Expression,
    definitions: &std::collections::BTreeMap<SemanticId, Expression>,
    guards: &BTreeSet<SemanticId>,
    visited: &mut BTreeSet<(SemanticId, Vec<SemanticId>)>,
    out: &mut BTreeSet<SemanticId>,
) {
    match expression {
        Expression::Processed { id } => {
            if !guards.contains(id) {
                out.insert(id.clone());
            }
        }
        Expression::Individual { id } => {
            if visited.insert((id.clone(), guards.iter().cloned().collect())) {
                if let Some(definition) = definitions.get(id) {
                    walk_guards(definition, definitions, guards, visited, out);
                }
            }
        }
        Expression::Select {
            cmp,
            lhs,
            rhs,
            then,
            otherwise,
            smoothing: None,
        } => {
            walk_guards(lhs, definitions, guards, visited, out);
            walk_guards(rhs, definitions, guards, visited, out);
            let with = |id: &SemanticId| {
                let mut set = guards.clone();
                set.insert(id.clone());
                set
            };
            let (then_guards, otherwise_guards) = match guard_of(*cmp, lhs, rhs) {
                Some((id, true)) => (with(&id), guards.clone()),
                Some((id, false)) => (guards.clone(), with(&id)),
                None => (guards.clone(), guards.clone()),
            };
            walk_guards(then, definitions, &then_guards, visited, out);
            walk_guards(otherwise, definitions, &otherwise_guards, visited, out);
        }
        _ => {
            for child in crate::clock_switches::direct_children(expression) {
                walk_guards(&child, definitions, guards, visited, out);
            }
        }
    }
}

/// The processed value a `select` condition guards and in which branch: `(id, true)` when the
/// condition holds exactly where the value is available, `(id, false)` when exactly where not.
fn guard_of(
    cmp: crate::SelectComparison,
    lhs: &Expression,
    rhs: &Expression,
) -> Option<(SemanticId, bool)> {
    let (id, constant, flag_on_left) = match (lhs, rhs) {
        (Expression::HasProcessed { id }, Expression::Constant { value }) => (id, *value, true),
        (Expression::Constant { value }, Expression::HasProcessed { id }) => (id, *value, false),
        _ => return None,
    };
    let holds = |available: f64| {
        if flag_on_left {
            cmp.holds(available, constant)
        } else {
            cmp.holds(constant, available)
        }
    };
    match (holds(1.0), holds(0.0)) {
        (true, false) => Some((id.clone(), true)),
        (false, true) => Some((id.clone(), false)),
        _ => None,
    }
}

/// Every individual parameter a dose value or an initial value names (`{"source":
/// "individual", "id": ...}`).
fn collect_individual_sources(value: &serde_json::Value, out: &mut Vec<SemanticId>) {
    match value {
        serde_json::Value::Object(map) => {
            if map.get("source").and_then(serde_json::Value::as_str) == Some("individual") {
                if let Some(id) = map.get("id").and_then(serde_json::Value::as_str) {
                    out.push(SemanticId(id.to_string()));
                }
            }
            map.values()
                .for_each(|child| collect_individual_sources(child, out));
        }
        serde_json::Value::Array(items) => items
            .iter()
            .for_each(|child| collect_individual_sources(child, out)),
        _ => {}
    }
}

/// Every outermost expression inside a serialized declaration.
fn collect_expressions(value: &serde_json::Value, out: &mut Vec<Expression>) {
    match value {
        serde_json::Value::Object(map) if map.contains_key("op") => {
            if let Ok(expression) = serde_json::from_value::<Expression>(value.clone()) {
                out.push(expression);
            }
        }
        serde_json::Value::Object(map) => map
            .values()
            .for_each(|child| collect_expressions(child, out)),
        serde_json::Value::Array(items) => items
            .iter()
            .for_each(|child| collect_expressions(child, out)),
        _ => {}
    }
}
