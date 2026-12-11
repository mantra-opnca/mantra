//! The derived-metric vocabulary shared by the analysis request (`mantra metrics`, issues #64 and
//! #255) and the model-driving processed values of a composition (issue #317): the metric kinds,
//! their thresholds, boundary and side conventions, declared series, conditions and event
//! definitions, and the periodic regimen with its steady-state rule.
//!
//! These are definitions only. The engine's reducers compute every value from them, for both the
//! report path and a processed value, by one algorithm.

use mantra_types::DoseAdministration;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EventSide {
    Before,
    After,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TiePolicy {
    First,
    Last,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CrossingDirection {
    Rising,
    Falling,
    Either,
}

/// Whether an exact-equality boundary counts as "above"/"below" a threshold: `Strict` requires
/// `value > threshold` (resp. `<`); `NonStrict` accepts `value >= threshold` (resp. `<=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryConvention {
    Strict,
    NonStrict,
}

/// The primitive metric kinds (issues #64, #255, #237). Convenience aliases (`auc`, `cmax`,
/// `tmax`, `cmin`, `trough`, `nadir`, ...) belong in a CLI/R layer above this type; the report
/// retains only the primitive definition. Terminal-slope extrapolation is absent: the integral to
/// infinity is certified from the kernel's own linear generator or not given at all.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MetricKind {
    Integral,
    Maximum,
    Minimum,
    TimeOfMaximum {
        /// Which time is reported when the maximum is reached at several: the `first` or the
        /// `last`.
        tie: TiePolicy,
    },
    TimeOfMinimum {
        /// Which time is reported when the minimum is reached at several: the `first` or the
        /// `last`.
        tie: TiePolicy,
    },
    ValueAtTime {
        /// The time the trajectory is read at; it must lie in the trajectory window.
        time: f64,
        /// Which side of a dose, infusion, reset or covariate change at `time` is read
        /// (`before` or `after`); required when `time` falls on one, and otherwise unused.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    FirstCrossing {
        /// The value whose first crossing is located.
        threshold: f64,
        /// The crossings that count: `rising`, `falling` or `either`.
        direction: CrossingDirection,
    },
    DurationAbove {
        /// The value the trajectory is timed above.
        threshold: f64,
        /// Whether time at exactly `threshold` counts (`non_strict`) or not (`strict`).
        boundary: BoundaryConvention,
    },
    DurationBelow {
        /// The value the trajectory is timed below.
        threshold: f64,
        /// Whether time at exactly `threshold` counts (`non_strict`) or not (`strict`).
        boundary: BoundaryConvention,
    },
    /// `integral / (window.end - window.start)`: the fixed-window interval average
    /// `integral_a^b y dt / (b - a)` of the trajectory itself, never a mean of grid points.
    TimeWeightedAverage,
    /// `integral_start^inf y dt` (issue #237): the window's integral plus the tail after its end,
    /// `c' (-A)^-1 x(end)`, from the linear time-invariant system the kernel propagates after the
    /// window (`A` its generator, `c` the endpoint's read-out, `x` the state), certified only when
    /// no state action or covariate change follows the window end, no input is active there, the
    /// read-out is linear in the state and every eigenvalue of `A` is negative. Never a finite
    /// horizon, and never a terminal-slope (NCA) extrapolation; a linear kernel only (one
    /// compartment, mammillary without an absorption model, matrix exponential, a `generic_ode`
    /// proved affine), every other refused by name.
    IntegralToInfinity,

    // ---- issue #255: conditions, responders and event times ------------------------------
    /// Whether `condition` holds at one declared assessment: a typed indicator with its margin
    /// `value - threshold`, never a numeric 0/1.
    ConditionAtTime {
        /// The condition assessed.
        condition: ConditionSpec,
        /// The assessment time.
        time: f64,
        /// Which side of a dose, infusion, reset or covariate change at `time` is read
        /// (`before` or `after`); required when `time` falls on one, and otherwise unused.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// Whether `condition` holds at any of the declared assessment times (three-valued: an
    /// assessment whose state is unknown makes the answer unknown unless another one decides it).
    AnyCondition {
        /// The condition assessed.
        condition: ConditionSpec,
        /// The declared assessment times, each finite.
        times: Vec<f64>,
        /// Which side of a dose, infusion, reset or covariate change an assessment time on one
        /// reads (`before` or `after`); required when any time falls on one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// Whether `condition` holds at every declared assessment time.
    AllCondition {
        /// The condition assessed.
        condition: ConditionSpec,
        /// The declared assessment times, each finite.
        times: Vec<f64>,
        /// Which side of a dose, infusion, reset or covariate change an assessment time on one
        /// reads (`before` or `after`); required when any time falls on one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// The fraction of the declared assessment times at which `condition` holds; the denominator
    /// (the number of assessments) is reported with it.
    ConditionFraction {
        /// The condition assessed.
        condition: ConditionSpec,
        /// The declared assessment times, each finite.
        times: Vec<f64>,
        /// Which side of a dose, infusion, reset or covariate change an assessment time on one
        /// reads (`before` or `after`); required when any time falls on one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// `duration on which condition holds / window length`, over the series' domain.
    ConditionDurationFraction {
        /// The condition whose time held is measured.
        condition: ConditionSpec,
    },
    /// The first time `condition` holds, as an event-time observation from the window start with
    /// follow-up ending at the window end (lowered to [`MetricKind::TimeToCondition`]).
    FirstAttainment {
        /// The condition whose first attainment is the event.
        condition: ConditionSpec,
        /// What a condition already holding at the start is; absent means `already_met`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        /// How the event is located: absent or `exact` on a continuous trajectory; a sampled
        /// schedule must declare `visit_time`, `interval` or `linear_interpolation`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },
    /// The start of the first stretch on which `condition` holds for at least `sustained_for`
    /// (lowered to [`MetricKind::TimeToCondition`]).
    FirstSustainedAttainment {
        /// The condition whose sustained attainment is the event.
        condition: ConditionSpec,
        /// The least length, positive, of a stretch on which the condition holds for it to count.
        sustained_for: f64,
        /// What a condition already holding at the start is; absent means `already_met`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        /// How the event is located: absent or `exact` on a continuous trajectory; a sampled
        /// schedule must declare `visit_time`, `interval` or `linear_interpolation`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },
    /// The time from `origin` until `condition` first holds (for `sustained_for`, when declared),
    /// as a tagged event-time observation: an event never seen by `horizon` is right-censored, not
    /// a failure and not a dropped row. Not a hazard.
    TimeToCondition {
        /// The condition whose attainment is the event.
        condition: ConditionSpec,
        /// The time follow-up starts and the event time is measured from; finite.
        origin: f64,
        /// Which side of a dose, infusion, reset or covariate change at `origin` follow-up starts
        /// on (`before` or `after`); required when `origin` falls on one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        origin_event_side: Option<EventSide>,
        /// The end of follow-up, finite and not before `origin`; an event not seen by it is
        /// right-censored.
        horizon: f64,
        /// Which side of a dose, infusion, reset or covariate change at `horizon` follow-up ends
        /// on (`before` or `after`); required when `horizon` falls on one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        horizon_event_side: Option<EventSide>,
        /// The least length, positive, of a stretch on which the condition holds for it to count;
        /// absent means the first instant it holds is the event.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sustained_for: Option<f64>,
        /// What a condition already holding at `origin` is; absent means `already_met`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        /// How the event is located: absent or `exact` on a continuous trajectory; a sampled
        /// schedule must declare `visit_time`, `interval` or `linear_interpolation`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },
    /// `min(T, horizon) - origin` for the same event time as [`MetricKind::TimeToCondition`]:
    /// the scalar companion of the censored event time (a non-event contributes the horizon).
    RestrictedEventFreeTime {
        /// The condition whose attainment is the event.
        condition: ConditionSpec,
        /// The time follow-up starts and the event time is measured from; finite.
        origin: f64,
        /// Which side of a dose, infusion, reset or covariate change at `origin` follow-up starts
        /// on (`before` or `after`); required when `origin` falls on one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        origin_event_side: Option<EventSide>,
        /// The end of follow-up, finite and not before `origin`; an event not seen by it
        /// contributes the horizon.
        horizon: f64,
        /// Which side of a dose, infusion, reset or covariate change at `horizon` follow-up ends
        /// on (`before` or `after`); required when `horizon` falls on one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        horizon_event_side: Option<EventSide>,
        /// The least length, positive, of a stretch on which the condition holds for it to count;
        /// absent means the first instant it holds is the event.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sustained_for: Option<f64>,
        /// What a condition already holding at `origin` is; absent means `already_met`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        /// How the event is located: absent or `exact` on a continuous trajectory; a sampled
        /// schedule must declare `visit_time`, `interval` or `linear_interpolation`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },

    // ---- issue #255: recurrent crossings and episodes -----------------------------------
    /// The number of crossings of `threshold` in `direction`; a tangential touch is not one.
    CrossingCount {
        /// The value whose crossings are counted.
        threshold: f64,
        /// The crossings that count: `rising`, `falling` or `either`.
        direction: CrossingDirection,
    },
    /// The time of the `n`-th crossing (1-based); `no_crossing` when there are fewer.
    TimeOfNthCrossing {
        /// The value whose crossings are located.
        threshold: f64,
        /// The crossings that count: `rising`, `falling` or `either`.
        direction: CrossingDirection,
        /// Which crossing is reported, counted from 1.
        n: usize,
    },
    /// The time of the last crossing; `no_crossing` when there is none.
    LastCrossing {
        /// The value whose crossings are located.
        threshold: f64,
        /// The crossings that count: `rising`, `falling` or `either`.
        direction: CrossingDirection,
    },
    /// The number of qualifying episodes (entries into `condition`) under `events`.
    EpisodeCount {
        /// The condition whose episodes are counted.
        condition: ConditionSpec,
        /// The rules that delimit episodes; absent means an episode lasts while the condition
        /// holds, with no minimum dwell and no refractory merge.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        events: Option<EventDefinition>,
        /// What an episode already in progress at the start is; absent means `already_met`
        /// (not counted).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        /// How episodes are located: absent or `exact` on a continuous trajectory; a sampled
        /// schedule must declare `visit_time`, `interval` or `linear_interpolation`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },
    /// Every episode with its start, end, span and time in condition, plus the count, total and
    /// longest; the same episodes [`MetricKind::EpisodeCount`] counts.
    Episodes {
        /// The condition whose episodes are listed.
        condition: ConditionSpec,
        /// The rules that delimit episodes; absent means an episode lasts while the condition
        /// holds, with no minimum dwell and no refractory merge.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        events: Option<EventDefinition>,
        /// What an episode already in progress at the start is; absent means `already_met`
        /// (not counted).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        /// How episodes are located: absent or `exact` on a continuous trajectory; a sampled
        /// schedule must declare `visit_time`, `interval` or `linear_interpolation`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },

    // ---- issue #255: burden, change and slope -------------------------------------------
    /// `integral max(y - threshold, 0) dt`: a burden that keeps magnitude, unlike a duration.
    ExcessIntegral {
        /// The level above which the trajectory's excess is integrated.
        threshold: f64,
    },
    /// `integral max(threshold - y, 0) dt`.
    DeficitIntegral {
        /// The level below which the trajectory's shortfall is integrated.
        threshold: f64,
    },
    /// `y(time) - r` (`increase`) or `r - y(time)` (`decrease`) for a declared reference `r`.
    ChangeFromReferenceAtTime {
        /// The reference value `r` the change is taken from.
        reference: ReferenceSpec,
        /// Which way the change is counted: `increase` or `decrease`.
        direction: ChangeDirection,
        /// The time the trajectory is read at.
        time: f64,
        /// Which side of a dose, infusion, reset or covariate change at `time` is read
        /// (`before` or `after`); required when `time` falls on one, and otherwise unused.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// `100 (y(time) - r) / r` (`increase`) or `100 (r - y(time)) / r` (`decrease`).
    PercentChangeFromReferenceAtTime {
        /// The reference value `r` the change is taken from.
        reference: ReferenceSpec,
        /// Which way the change is counted: `increase` or `decrease`.
        direction: ChangeDirection,
        /// The time the trajectory is read at.
        time: f64,
        /// Which side of a dose, infusion, reset or covariate change at `time` is read
        /// (`before` or `after`); required when `time` falls on one, and otherwise unused.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// The one-sided time derivative at `time`: `before` is the left derivative, `after` the
    /// right one, each inside the segment on that side (never across a dose, reset or covariate
    /// change).
    SlopeAtTime {
        /// The time the derivative is taken at.
        time: f64,
        /// `before` for the left derivative, `after` for the right one.
        side: EventSide,
    },
    /// The largest one-sided time derivative over the window.
    MaximumRateOfChange,
    /// The smallest one-sided time derivative over the window.
    MinimumRateOfChange,
    /// The series' value at each declared time, with a pointwise status and certificate: a
    /// bounded series output, never averaged again.
    SeriesValues {
        /// The times the series is read at, each finite.
        times: Vec<f64>,
        /// Which side of a dose, infusion, reset or covariate change a time on one reads
        /// (`before` or `after`); required when any time falls on one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// `P[Y(time) satisfies condition | prediction]` from the target endpoint's own compiled
    /// observation distribution (its CDF or PMF), not a Monte Carlo frequency. The condition is
    /// on the observation scale: it names no derived series.
    ProbabilityOfCondition {
        /// The condition on the observation; it names no series.
        condition: ConditionSpec,
        /// The time of the prediction the observation law is taken at.
        time: f64,
        /// Which side of a dose, infusion, reset or covariate change at `time` is read
        /// (`before` or `after`); required when `time` falls on one, and otherwise unused.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
}

// No `deny_unknown_fields` here: serde cannot combine it with `flatten`. Unknown keys are still
// rejected — `MetricKind`'s own `deny_unknown_fields` sees every key `id` does not consume.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MetricSpec {
    /// User-facing report key; CLI/R alias resolution (`auc`, `cmax`, ...) happens upstream of
    /// this type.
    pub id: String,
    /// Issue #255: the declared series the metric reduces instead of the endpoint trajectory.
    /// Condition metrics name their series inside `condition` instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series: Option<String>,
    #[serde(flatten)]
    pub kind: MetricKind,
}

impl MetricSpec {
    pub fn new(id: impl Into<String>, kind: MetricKind) -> Self {
        Self {
            id: id.into(),
            series: None,
            kind,
        }
    }
}

impl MetricKind {
    /// Whether the kind exists in `v1alpha1` (issue #64).
    pub fn is_v1alpha1(&self) -> bool {
        matches!(
            self,
            Self::Integral
                | Self::Maximum
                | Self::Minimum
                | Self::TimeOfMaximum { .. }
                | Self::TimeOfMinimum { .. }
                | Self::ValueAtTime { .. }
                | Self::FirstCrossing { .. }
                | Self::DurationAbove { .. }
                | Self::DurationBelow { .. }
                | Self::TimeWeightedAverage
        )
    }

    /// The condition a kind evaluates, if it evaluates one.
    pub fn condition(&self) -> Option<&ConditionSpec> {
        match self {
            Self::ConditionAtTime { condition, .. }
            | Self::AnyCondition { condition, .. }
            | Self::AllCondition { condition, .. }
            | Self::ConditionFraction { condition, .. }
            | Self::ConditionDurationFraction { condition }
            | Self::FirstAttainment { condition, .. }
            | Self::FirstSustainedAttainment { condition, .. }
            | Self::TimeToCondition { condition, .. }
            | Self::RestrictedEventFreeTime { condition, .. }
            | Self::EpisodeCount { condition, .. }
            | Self::Episodes { condition, .. }
            | Self::ProbabilityOfCondition { condition, .. } => Some(condition),
            _ => None,
        }
    }

    /// The output type the kind reports (issue #255).
    pub fn output_kind(&self) -> OutputKind {
        match self {
            Self::TimeOfMaximum { .. }
            | Self::TimeOfMinimum { .. }
            | Self::FirstCrossing { .. }
            | Self::TimeOfNthCrossing { .. }
            | Self::LastCrossing { .. } => OutputKind::Time,
            Self::ConditionAtTime { .. }
            | Self::AnyCondition { .. }
            | Self::AllCondition { .. } => OutputKind::Indicator,
            Self::ConditionFraction { .. } | Self::ConditionDurationFraction { .. } => {
                OutputKind::Fraction
            }
            Self::FirstAttainment { .. }
            | Self::FirstSustainedAttainment { .. }
            | Self::TimeToCondition { .. } => OutputKind::EventTime,
            Self::CrossingCount { .. } | Self::EpisodeCount { .. } => OutputKind::Count,
            Self::Episodes { .. } => OutputKind::Episodes,
            Self::SeriesValues { .. } => OutputKind::TimeSeries,
            _ => OutputKind::Scalar,
        }
    }
}

/// The type of a metric's output payload (issue #255).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutputKind {
    Scalar,
    Time,
    Fraction,
    Indicator,
    Count,
    EventTime,
    TimeSeries,
    Episodes,
}

impl OutputKind {
    /// The `quantity` a population summary and a decision gradient name.
    pub fn quantity(self) -> &'static str {
        match self {
            Self::Scalar | Self::Fraction => "value",
            Self::Time => "time",
            Self::Indicator => "indicator",
            Self::Count => "count",
            Self::EventTime => "event_time",
            Self::TimeSeries => "series",
            Self::Episodes => "episodes",
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Derived series (issue #255)
// ---------------------------------------------------------------------------------------------

/// A named, closed transform of the endpoint trajectory or of an earlier series. Not an
/// expression language: the transforms are the enum below, unit-checked and lowered to the
/// trajectory evaluator and the existing primitive algorithms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeriesSpec {
    /// The id metrics, conditions and later series name the series by.
    pub id: String,
    /// A series declared earlier in `series`; the endpoint trajectory when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// The closed transform applied to the source.
    pub transform: SeriesTransform,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SeriesTransform {
    /// `y - r` (`increase`) or `r - y` (`decrease`), in the source's unit.
    AbsoluteChangeFromReference {
        reference: ReferenceSpec,
        direction: ChangeDirection,
    },
    /// `(y - r) / r` or `(r - y) / r`, dimensionless. A zero or non-finite `r` is a typed status.
    RelativeChangeFromReference {
        reference: ReferenceSpec,
        direction: ChangeDirection,
    },
    /// `100 (y - r) / r` or `100 (r - y) / r`, in `%`.
    PercentChangeFromReference {
        reference: ReferenceSpec,
        direction: ChangeDirection,
    },
    /// `integral_origin^t y ds / (t - origin)` at every `t > origin`, and its limit `y(origin+)`
    /// at `t = origin` (so no event side is needed: the average over a positive-length window
    /// does not see which side of the origin a jump was read on). The series' domain starts at
    /// `origin`, which must lie in the source's domain.
    CumulativeTimeAverage {
        /// The time the average runs from: the series' domain start, inside the source's domain.
        origin: f64,
    },
    /// `integral_{t-width}^t y ds / width`. The trajectory window bounds what is available: where
    /// `t - width` is before the window start the full window is unavailable and
    /// `incomplete_window` decides; no padding rule exists.
    MovingTimeAverage {
        /// The window's length, positive: the average at `t` is over `[t - width, t]`.
        width: f64,
        alignment: WindowAlignment,
        incomplete_window: IncompleteWindowPolicy,
    },
}

impl SeriesTransform {
    pub fn reference(&self) -> Option<&ReferenceSpec> {
        match self {
            Self::AbsoluteChangeFromReference { reference, .. }
            | Self::RelativeChangeFromReference { reference, .. }
            | Self::PercentChangeFromReference { reference, .. } => Some(reference),
            _ => None,
        }
    }
}

/// Which way a change from a reference is counted: `increase` is `y - r`, `decrease` is `r - y`
/// (a PASI improvement is a `decrease`). Never inferred from an endpoint name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ChangeDirection {
    Increase,
    Decrease,
}

/// Where a moving window sits relative to the time it is reported at. Only `trailing`
/// (`[t - width, t]`) is defined: a centered or leading window reads future data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WindowAlignment {
    Trailing,
}

/// What a moving average is where its full window is unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IncompleteWindowPolicy {
    /// The series is undefined there: its domain starts at `window.start + width`, a metric over
    /// the window reduces the domain (stated in the certificate) and a reading before it takes
    /// the typed `incomplete_window` status.
    NonEvaluable,
    /// The average is taken over the available part `[window.start, t]` and every such reading
    /// is reported as shortened.
    ShortenAndReport,
}

/// A per-realisation reference value, always explicit: a baseline is never inferred from an
/// endpoint name or from data order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReferenceSpec {
    /// The residual-free source series at `time` (for `observed_outcome` too: the prediction,
    /// not a drawn value).
    TrajectoryValue {
        /// The time the source series is read at.
        time: f64,
        /// Which side of a discontinuity of the source at `time` is read (`before` or `after`);
        /// required when `time` falls on one, and otherwise unused.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// `observed_outcome` only: the drawn observation at the schedule time `time` — the same draw
    /// the follow-up is compared with, never a second "baseline" draw.
    ObservedScheduleValue {
        /// The schedule time whose drawn observation is the reference.
        time: f64,
    },
    /// A numeric covariate declared in the event document and resolved once per subject. Its
    /// unit must be the source's unit; nothing is converted.
    DeclaredCovariate {
        /// The id of the covariate the event document declares.
        id: String,
    },
    /// A numeric event series declared in the event document: a step function of time (the most
    /// recent record at or before `t`), so the reference may change over the window.
    DeclaredSeries {
        /// The id of the event series the event document declares.
        id: String,
    },
}

/// A condition on a series: `value <comparison> threshold`. The comparison is the equality
/// convention (`greater_than_or_equal` admits equality, `greater_than` does not).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConditionSpec {
    /// A declared series; the endpoint trajectory when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series: Option<String>,
    /// How the value is compared with `threshold`; the `_or_equal` forms admit equality.
    pub comparison: Comparison,
    /// The value the series is compared with; finite.
    pub threshold: f64,
    /// When given, it must be exactly the series' unit (nothing is converted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Comparison {
    GreaterThan,
    GreaterThanOrEqual,
    LessThan,
    LessThanOrEqual,
}

impl Comparison {
    pub fn holds(self, value: f64, threshold: f64) -> bool {
        match self {
            Self::GreaterThan => value > threshold,
            Self::GreaterThanOrEqual => value >= threshold,
            Self::LessThan => value < threshold,
            Self::LessThanOrEqual => value <= threshold,
        }
    }

    /// `true` for `greater_than`/`greater_than_or_equal`.
    pub fn is_above(self) -> bool {
        matches!(self, Self::GreaterThan | Self::GreaterThanOrEqual)
    }

    /// Whether equality satisfies the comparison.
    pub fn admits_equality(self) -> bool {
        matches!(self, Self::GreaterThanOrEqual | Self::LessThanOrEqual)
    }
}

/// How episodes of a condition are delimited. Applied in this order: hysteresis delimits raw
/// episodes, `minimum_dwell` discards raw episodes shorter than it, then `refractory` merges an
/// episode into the previous counted one. Each rule is part of the event definition, never a
/// hidden numerical filter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventDefinition {
    /// Hysteresis: an episode entered when the condition holds lasts while `value <comparison>
    /// exit_threshold` holds. It must lie on the condition's false side (at or below the
    /// threshold for `greater_than*`, at or above it for `less_than*`); absent means the
    /// threshold itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_threshold: Option<f64>,
    /// A raw episode shorter than this is not an episode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_dwell: Option<f64>,
    /// The rule that merges an episode beginning soon after the previous counted one into it;
    /// absent means no episode is merged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refractory: Option<Refractory>,
}

/// An episode that begins less than `duration` after the previous counted episode's entry (or
/// exit) is merged into it: it is not a new event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Refractory {
    /// The refractory length, positive: an episode beginning less than this after the anchor
    /// is merged.
    pub duration: f64,
    /// Whether the refractory length runs from the previous counted episode's `entry` or `exit`.
    pub from: RefractoryAnchor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RefractoryAnchor {
    Entry,
    Exit,
}

/// What a condition that already holds at the origin is. The default is `already_met`, written
/// into the report's resolved metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PrevalentConvention {
    /// Reported as `already_met_at_start` (an event time) or as a prevalent episode that is not
    /// counted as an incident one.
    #[default]
    AlreadyMet,
    /// Opt-in: an event at the origin (time zero), and a prevalent episode counted.
    CountAsIncident,
}

/// How an event is located. A continuous trajectory is `exact` (a bracketed root or a jump); a
/// sampled or observed schedule must declare one of the other three, since nothing is known
/// between visits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Detection {
    Exact,
    /// The event time is the visit at which the condition is first seen.
    VisitTime,
    /// The event lies in `(previous non-qualifying visit, first qualifying visit]`.
    Interval,
    /// Opt-in imputation: the linear interpolant's crossing between the two visits, labelled
    /// `interpolated`, never `exact`.
    LinearInterpolation,
}
/// Stage 3 (issue #64): an analysis-only periodic-regimen specification that repeats one
/// canonical event cycle with period `tau`, lowered to ordinary `Dose`/`Reset` events so dose
/// routes, lags, infusions (a finite-duration `Dose` carries `rate`/`duration`, exactly like any
/// other canonical dose — see `EventKind::Dose`'s own doc comment), and event order are not
/// reimplemented.
///
/// The regimen *replaces* the scenario's own dosing: an event document that also carries dose or
/// reset records is rejected rather than merged, so which doses ran is never ambiguous. Every time
/// in the trajectory window, `value_at_time` and a sampled schedule is then **relative to the start
/// of the final cycle** (the steady-state cycle for `periodic_convergence`), and every reported
/// time (`time_of_maximum`, `first_crossing`, ...) is relative to it too.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PeriodicRegimen {
    pub cycle: Vec<RegimenAction>,
    pub period: f64,
    pub burn_in: BurnInPolicy,
}

/// The narrow subset of `mantra_data::EventKind` a regimen cycle may declare: dose administration
/// and a full-or-partial reset, mirroring `EventKind::Dose`/`EventKind::Reset`'s own fields
/// exactly, plus where in the cycle it happens. Deliberately not a raw `EventKind` reuse:
/// `EventKind`'s own `#[derive(Deserialize)]` carries no allow-list (only `EventRecord`'s custom
/// `Deserialize` impl restricts which `kind` strings a *document* may name), so embedding it here
/// would let a request author an `occasion_switch` or `analysis_probe` record — exactly the
/// authoring hole those variants are designed never to have.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RegimenAction {
    Dose {
        /// Time from the start of the cycle, in `[0, period)`.
        offset: f64,
        /// Explicit order among records at the same instant (see `EventRecord::order`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        order: Option<i32>,
        administration: DoseAdministration,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        amount: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rate: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lag: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bioavailability: Option<f64>,
    },
    Reset {
        offset: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        order: Option<i32>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        compartments: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum BurnInPolicy {
    /// A finite repeated-dose simulation, reported as such and never called converged steady
    /// state.
    FixedCycles { count: usize },
    /// Compares the complete component state at the same phase of successive cycles under a
    /// declared scaled norm; endpoint equality alone is insufficient because hidden compartments
    /// can differ.
    PeriodicConvergence {
        absolute_tolerance: f64,
        relative_tolerance: f64,
        consecutive_cycles: usize,
        maximum_cycles: usize,
    },
}
