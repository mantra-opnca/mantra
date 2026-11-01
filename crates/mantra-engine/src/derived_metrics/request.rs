//! The `mantra.derived-metric-request/v1alpha2` request contract (issues #64 and #255): target
//! endpoint, trajectory semantics, declared derived series, the metric list, the population
//! layer, summary declarations and numerical policy.
//!
//! `v1alpha1` (issue #64) is read losslessly: it is the same document without `series`,
//! `summary`, a metric's `series` or any metric kind #255 added, and every one of its metrics
//! keeps its meaning (`first_crossing`'s `no_crossing` included). A `v1alpha1` document that uses a
//! `v1alpha2` field is refused by name rather than reinterpreted.

use mantra_data::DoseAdministration;
use mantra_types::SemanticId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const DERIVED_METRIC_REQUEST_SCHEMA: &str = "mantra.derived-metric-request/v1alpha2";
/// The issue #64 request version, still read.
pub const DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA1: &str = "mantra.derived-metric-request/v1alpha1";

fn default_absolute_tolerance() -> f64 {
    1e-8
}

fn default_relative_tolerance() -> f64 {
    1e-6
}

fn default_maximum_refinements() -> usize {
    20
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DerivedMetricRequest {
    pub schema_version: String,
    pub target: EndpointTarget,
    pub trajectory: TrajectorySpec,
    /// Declared derived series (issue #255): a closed transform of the endpoint trajectory, or of
    /// a series declared before it, that metrics and conditions name by id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series: Vec<SeriesSpec>,
    pub metrics: Vec<MetricSpec>,
    #[serde(default)]
    pub population: PopulationSpec,
    #[serde(default)]
    pub numerics: NumericsPolicy,
    /// Population-summary declarations for the issue #255 output types (an indicator's interval
    /// method, the times an event-time distribution is read at).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<SummarySpec>,
    /// Stage 3 (issue #64): repeated-dosing steady-state certification. Accepted by the schema
    /// now; rejected as `MantraError::Unsupported` at compute time until Stage 3 lands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regimen: Option<PeriodicRegimen>,
}

/// A declared compiled endpoint id, generic across PK and PD: a PD response must be declared as
/// an endpoint before it can be analysed. No PK-specific concentration accessor exists anywhere
/// in this module.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointTarget {
    pub endpoint: SemanticId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<Scale>,
}

/// An explicit multiplicative factor plus the unit of the scaled trajectory, recorded verbatim in
/// the report's provenance and never inferred or silently converted. `output_unit` must be a UCUM
/// unit (issue #71); when the endpoint declares a unit, it must be the same dimension and the
/// factor must equal the conversion between them (`mg/L` -> `ug/L` is `1000`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Scale {
    pub factor: f64,
    pub output_unit: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EventSide {
    Before,
    After,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SampleInterpolation {
    LinearTrapezoid,
    /// Linear trapezoid on rising or flat segments and the log-trapezoid on falling ones (the NCA
    /// convention). It applies to `integral` and `time_weighted_average` only; a falling segment
    /// with a non-positive endpoint has no logarithm, so the metric takes the typed `non_finite`
    /// status rather than a substituted value. Crossings and durations are defined on the
    /// linear interpolant and a request combining them with this rule is rejected; sample extrema
    /// and `value_at_time` do not depend on the rule.
    LinearUpLogDown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub start: f64,
    pub end: f64,
}

/// Every finite window is closed and explicit. At a dose/reset/infusion boundary, `event_side` is
/// required by validation when the answer can differ; existing source-record ordering remains
/// authoritative — no simultaneous record is dropped or reordered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TrajectorySpec {
    /// Reduces the underlying residual-free endpoint trajectory using adaptive evaluation between
    /// event boundaries.
    ContinuousPrediction {
        window: Window,
        /// Which side of a coincident boundary the window *start* (and, unless
        /// `end_event_side` is given, the end) reads.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
        /// Which side of a coincident boundary the window *end* reads, when it differs from the
        /// start: the usual steady-state window reads `after` the dose at its start and `before`
        /// the next dose at its end.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        end_event_side: Option<EventSide>,
    },
    /// Evaluates only an explicit set of sample times. Extrema are sample extrema; an integral
    /// must name its interpolation rule. Never labeled as the continuous-trajectory metric.
    SampledPrediction {
        times: Vec<f64>,
        interpolation: SampleInterpolation,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// The *observable* estimand (issue #64, residual unexplained variability): at the explicit
    /// schedule each value is drawn through the target endpoint's own compiled error model — the
    /// sampler `mantra simulate` uses — and the sampled reducers then run on the noisy samples.
    /// A distinct estimand from the residual-free `sampled_prediction` of the same schedule. Needs
    /// a `seed`; noise uses its own keyed stream, so enabling it never shifts latent draws.
    ObservedOutcome {
        times: Vec<f64>,
        interpolation: SampleInterpolation,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
        /// Residual-noise draws per (parameter draw, subject, variability draw).
        noise_draws: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        censoring: Option<ObservationCensoring>,
        /// Required: the stream key of the noise draws.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seed: Option<u64>,
    },
}

/// Reporting limits applied to simulated observations, in the endpoint's own (unscaled) units. A
/// simulated value below `lloq` or above `uloq` is a distinct censored state, counted in every
/// certificate; `policy` declares what the metric does with it. Absent limits mean no censoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservationCensoring {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lloq: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uloq: Option<f64>,
    pub policy: CensoringPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CensoringPolicy {
    /// Use the drawn value as if uncensored; the count is still reported.
    KeepValue,
    /// Any censored sample makes the realisation's metrics `censored_realisation` (no value).
    FailRealisation,
    /// Remove censored samples from the schedule before reducing; the count is reported.
    DropFlagged,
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

/// The eight v1 primitive metric kinds (issue #64). Convenience aliases (`auc`, `cmax`, `tmax`,
/// `cmin`, `trough`, `nadir`, ...) belong in a CLI/R layer above this type; the report retains
/// only the primitive definition. `AUC(0-inf)`/terminal-slope extrapolation is intentionally
/// absent from v1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MetricKind {
    Integral,
    Maximum,
    Minimum,
    TimeOfMaximum {
        tie: TiePolicy,
    },
    TimeOfMinimum {
        tie: TiePolicy,
    },
    ValueAtTime {
        time: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    FirstCrossing {
        threshold: f64,
        direction: CrossingDirection,
    },
    DurationAbove {
        threshold: f64,
        boundary: BoundaryConvention,
    },
    DurationBelow {
        threshold: f64,
        boundary: BoundaryConvention,
    },
    /// `integral / (window.end - window.start)`: the fixed-window interval average
    /// `integral_a^b y dt / (b - a)` of the trajectory itself, never a mean of grid points.
    TimeWeightedAverage,

    // ---- issue #255: conditions, responders and event times ------------------------------
    /// Whether `condition` holds at one declared assessment: a typed indicator with its margin
    /// `value - threshold`, never a numeric 0/1.
    ConditionAtTime {
        condition: ConditionSpec,
        time: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// Whether `condition` holds at any of the declared assessment times (three-valued: an
    /// assessment whose state is unknown makes the answer unknown unless another one decides it).
    AnyCondition {
        condition: ConditionSpec,
        times: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// Whether `condition` holds at every declared assessment time.
    AllCondition {
        condition: ConditionSpec,
        times: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// The fraction of the declared assessment times at which `condition` holds; the denominator
    /// (the number of assessments) is reported with it.
    ConditionFraction {
        condition: ConditionSpec,
        times: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// `duration on which condition holds / window length`, over the series' domain.
    ConditionDurationFraction {
        condition: ConditionSpec,
    },
    /// The first time `condition` holds, as an event-time observation from the window start with
    /// follow-up ending at the window end (lowered to [`MetricKind::TimeToCondition`]).
    FirstAttainment {
        condition: ConditionSpec,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },
    /// The start of the first stretch on which `condition` holds for at least `sustained_for`
    /// (lowered to [`MetricKind::TimeToCondition`]).
    FirstSustainedAttainment {
        condition: ConditionSpec,
        sustained_for: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },
    /// The time from `origin` until `condition` first holds (for `sustained_for`, when declared),
    /// as a tagged event-time observation: an event never seen by `horizon` is right-censored, not
    /// a failure and not a dropped row. Not a hazard.
    TimeToCondition {
        condition: ConditionSpec,
        origin: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        origin_event_side: Option<EventSide>,
        horizon: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        horizon_event_side: Option<EventSide>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sustained_for: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },
    /// `min(T, horizon) - origin` for the same event time as [`MetricKind::TimeToCondition`]:
    /// the scalar companion of the censored event time (a non-event contributes the horizon).
    RestrictedEventFreeTime {
        condition: ConditionSpec,
        origin: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        origin_event_side: Option<EventSide>,
        horizon: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        horizon_event_side: Option<EventSide>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sustained_for: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },

    // ---- issue #255: recurrent crossings and episodes -----------------------------------
    /// The number of crossings of `threshold` in `direction`; a tangential touch is not one.
    CrossingCount {
        threshold: f64,
        direction: CrossingDirection,
    },
    /// The time of the `n`-th crossing (1-based); `no_crossing` when there are fewer.
    TimeOfNthCrossing {
        threshold: f64,
        direction: CrossingDirection,
        n: usize,
    },
    /// The time of the last crossing; `no_crossing` when there is none.
    LastCrossing {
        threshold: f64,
        direction: CrossingDirection,
    },
    /// The number of qualifying episodes (entries into `condition`) under `events`.
    EpisodeCount {
        condition: ConditionSpec,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        events: Option<EventDefinition>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },
    /// Every episode with its start, end, span and time in condition, plus the count, total and
    /// longest; the same episodes [`MetricKind::EpisodeCount`] counts.
    Episodes {
        condition: ConditionSpec,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        events: Option<EventDefinition>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prevalent: Option<PrevalentConvention>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detection: Option<Detection>,
    },

    // ---- issue #255: burden, change and slope -------------------------------------------
    /// `integral max(y - threshold, 0) dt`: a burden that keeps magnitude, unlike a duration.
    ExcessIntegral {
        threshold: f64,
    },
    /// `integral max(threshold - y, 0) dt`.
    DeficitIntegral {
        threshold: f64,
    },
    /// `y(time) - r` (`increase`) or `r - y(time)` (`decrease`) for a declared reference `r`.
    ChangeFromReferenceAtTime {
        reference: ReferenceSpec,
        direction: ChangeDirection,
        time: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// `100 (y(time) - r) / r` (`increase`) or `100 (r - y(time)) / r` (`decrease`).
    PercentChangeFromReferenceAtTime {
        reference: ReferenceSpec,
        direction: ChangeDirection,
        time: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// The one-sided time derivative at `time`: `before` is the left derivative, `after` the
    /// right one, each inside the segment on that side (never across a dose, reset or covariate
    /// change).
    SlopeAtTime {
        time: f64,
        side: EventSide,
    },
    /// The largest one-sided time derivative over the window.
    MaximumRateOfChange,
    /// The smallest one-sided time derivative over the window.
    MinimumRateOfChange,
    /// The series' value at each declared time, with a pointwise status and certificate: a
    /// bounded series output, never averaged again.
    SeriesValues {
        times: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// `P[Y(time) satisfies condition | prediction]` from the target endpoint's own compiled
    /// observation distribution (its CDF or PMF), not a Monte Carlo frequency. The condition is
    /// on the observation scale: it names no derived series.
    ProbabilityOfCondition {
        condition: ConditionSpec,
        time: f64,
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
    pub id: String,
    /// A series declared earlier in `series`; the endpoint trajectory when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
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
    CumulativeTimeAverage { origin: f64 },
    /// `integral_{t-width}^t y ds / width`. The trajectory window bounds what is available: where
    /// `t - width` is before the window start the full window is unavailable and
    /// `incomplete_window` decides; no padding rule exists.
    MovingTimeAverage {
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
        time: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// `observed_outcome` only: the drawn observation at the schedule time `time` — the same draw
    /// the follow-up is compared with, never a second "baseline" draw.
    ObservedScheduleValue { time: f64 },
    /// A numeric covariate declared in the event document and resolved once per subject. Its
    /// unit must be the source's unit; nothing is converted.
    DeclaredCovariate { id: String },
    /// A numeric event series declared in the event document: a step function of time (the most
    /// recent record at or before `t`), so the reference may change over the window.
    DeclaredSeries { id: String },
}

/// A condition on a series: `value <comparison> threshold`. The comparison is the equality
/// convention (`greater_than_or_equal` admits equality, `greater_than` does not).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConditionSpec {
    /// A declared series; the endpoint trajectory when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series: Option<String>,
    pub comparison: Comparison,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refractory: Option<Refractory>,
}

/// An episode that begins less than `duration` after the previous counted episode's entry (or
/// exit) is merged into it: it is not a new event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Refractory {
    pub duration: f64,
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

/// Population-summary declarations (issue #255).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SummarySpec {
    /// The interval reported for an indicator's rate; none is reported unless declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indicator_interval: Option<IntervalSpec>,
    /// Times since origin at which an event-time distribution's event probability is read, in
    /// addition to each metric's own horizon.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub event_time_points: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IntervalSpec {
    pub method: IntervalMethod,
    /// The two-sided coverage, in `(0, 1)`.
    pub level: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IntervalMethod {
    Wilson,
    ClopperPearson,
}

/// Stage 1 implements `Typical`/`Individual`; `Population`/`ParameterUncertainty` are accepted by
/// the schema now and rejected as `MantraError::Unsupported` at compute time until Stage 2 lands.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PopulationSpec {
    /// Fixed population parameters at their supplied/fit values, all random effects exactly zero,
    /// no residual noise.
    #[default]
    Typical,
    /// An explicit typed latent-effect vector or a referenced EBE/mode result; the report states
    /// its source.
    Individual { source: IndividualEffectSource },
    /// Draws the supported subject/group/occasion/period effects, computes the metric separately
    /// for every draw, then summarizes the *distribution of metrics* — never a metric of the mean
    /// curve.
    Population {
        draws: usize,
        #[serde(default)]
        quantiles: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seed: Option<u64>,
    },
    /// Uses per-replicate `ExecutableModelPlan`s (issue #24) as an outer draw axis, with the inner
    /// variability axis kept separate: the report states `parameter_draw` and `variability_draw`
    /// ids so epistemic parameter uncertainty is never conflated with population variability.
    ParameterUncertainty {
        variability_draws: usize,
        #[serde(default)]
        quantiles: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        seed: Option<u64>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum IndividualEffectSource {
    Explicit {
        eta: Vec<f64>,
    },
    /// A subject's conditional modes (empirical Bayes estimates) read from a versioned artifact
    /// (issue #255): a `mantra diagnostics` report, a `mantra evaluate-population` evaluation or a
    /// fit's estimates. The artifact must record the model the metrics run on (its semantic
    /// hash), the latent effects must be the model's in order, and the modes must have converged;
    /// the metrics run on the events' subject of the same id. EBEs are never reconstructed from
    /// tabular observations. A path is read relative to the request file.
    Ebe {
        #[serde(alias = "diagnostics_report")]
        artifact: PathBuf,
        subject: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NumericsPolicy {
    #[serde(default = "default_absolute_tolerance")]
    pub absolute_tolerance: f64,
    #[serde(default = "default_relative_tolerance")]
    pub relative_tolerance: f64,
    #[serde(default = "default_maximum_refinements")]
    pub maximum_refinements: usize,
    /// How a continuous-trajectory `integral` / `time_weighted_average` is quadratured (issue #64
    /// stage 4). It changes the numerical method only, never the estimand; the report echoes it.
    #[serde(default, skip_serializing_if = "IntegrationMethod::is_default")]
    pub integration_method: IntegrationMethod,
}

impl Default for NumericsPolicy {
    fn default() -> Self {
        Self {
            absolute_tolerance: default_absolute_tolerance(),
            relative_tolerance: default_relative_tolerance(),
            maximum_refinements: default_maximum_refinements(),
            integration_method: IntegrationMethod::default(),
        }
    }
}

/// The quadrature behind a continuous-trajectory integral.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IntegrationMethod {
    /// Adaptive Simpson refinement over batched trajectory probes, for every kernel. The
    /// reference definition: the other method must agree with it.
    #[default]
    AdaptiveProbe,
    /// diffsol's own error-controlled output integration (`integrate_out`, `out_atol` =
    /// `absolute_tolerance`, `out_rtol` = `relative_tolerance`) of the endpoint compartment,
    /// per segment between event boundaries. `generic_ode` with a diffsol-backed solver only;
    /// any other kernel, solver or metric is an explicit `Unsupported`. Not available for the
    /// noisy `observed_outcome` trajectory (no continuous trajectory to integrate).
    OdeOutputIntegral,
}

impl IntegrationMethod {
    pub fn is_default(&self) -> bool {
        *self == Self::AdaptiveProbe
    }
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
