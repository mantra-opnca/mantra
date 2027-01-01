//! The `mantra.derived-metric-report/v1alpha2` report contract (issues #64 and #255):
//! per-realisation metric results with typed statuses, a tagged output payload and numerical
//! certificates, type-specific population summaries, steady-state evidence, structured failures,
//! and full provenance — mirroring the existing `SimulationReport`/`PopulationDiagnostics`
//! provenance idiom (`crate::simulate::SimulationReport`,
//! `crate::diagnostics::PopulationDiagnostics`).
//!
//! Every request, a `v1alpha1` one included, produces this report. A scalar or time result keeps
//! the `v1alpha1` `value`/`time` fields beside `output` as a compatibility view; an indicator,
//! count, event time, series or episode list is carried by `output` alone and never encoded into
//! those optional numbers.

use crate::derived_metrics::request::{
    DerivedMetricRequest, IntervalMethod, MetricSpec, OutputKind, PopulationSpec, Scale,
    TrajectorySpec,
};
use mantra_model::GenericOdeSolverPolicy;
use mantra_types::{SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const DERIVED_METRIC_REPORT_SCHEMA: &str = "mantra.derived-metric-report/v1alpha2";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DerivedMetricReport {
    pub schema_version: String,
    pub model_id: SemanticId,
    /// `ExecutableModelPlan`/`ModelPackage::semantic_hash()` — unchanged by this request: a
    /// derived-metrics request is a detachable analysis artifact, never a model edit.
    pub model_hash: String,
    /// `mantra_data::scenario_fingerprint` of the compiled event scenario this report evaluated.
    pub scenario_fingerprint: String,
    /// Canonical-JSON SHA-256 hash of `request`, for provenance comparison without a full
    /// structural diff.
    pub request_hash: String,
    /// Echo of the request, so the report is self-contained.
    pub request: DerivedMetricRequest,
    pub endpoint_id: SemanticId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<Scale>,
    pub provenance: DerivedMetricProvenance,
    pub results: Vec<RealisationResult>,
    /// Empty until Stage 2.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub population_summaries: Vec<PopulationSummary>,
    /// Never filtered before aggregation: a failed realisation stays in this list and in every
    /// denominator count that mentions it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<DerivedMetricFailure>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DerivedMetricProvenance {
    /// Exact echo of the trajectory semantics used, including the sampled interpolation rule when
    /// applicable — a continuous-trajectory result and a sampled-schedule result must never be
    /// confused for one another.
    pub trajectory_semantics: TrajectorySpec,
    pub population: PopulationSpec,
    pub solver: GenericOdeSolverPolicy,
    pub numerics: crate::derived_metrics::request::NumericsPolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rng_seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// For a stochastic layer: the keyed RNG algorithm and stream purposes, so draws are
    /// reproducible independent of thread count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rng: Option<RngProvenance>,
    /// Quantile interpolation used by every [`PopulationSummary`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantile_method: Option<String>,
    /// Number of outer parameter draws (`parameter_uncertainty` only) and how many of them could
    /// not be evaluated upstream; the provider/chart/approximation the caller states about them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_uncertainty: Option<ParameterUncertaintyProvenance>,
    pub threads: usize,
    /// `v1alpha2` requests (issue #255): every metric as it was resolved — sugar lowered, every
    /// convention a default filled in written out — with its output type and unit, so a result
    /// is read against exactly the definition that produced it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metrics: Vec<MetricProvenance>,
    /// `v1alpha2` requests: the unit of every declared series, when the endpoint declares one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series: Vec<SeriesProvenance>,
    /// `individual` from an EBE artifact (issue #255): which artifact and subject the latent
    /// effects were read from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub individual_effects: Option<IndividualEffectProvenance>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricProvenance {
    pub resolved: MetricSpec,
    pub output: OutputKind,
    /// The unit of the reported quantity, when the endpoint declares one (time-valued outputs are
    /// in the events' time unit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// The trajectory estimand the metric was evaluated on (`continuous_prediction`,
    /// `sampled_prediction` or `observed_outcome`).
    pub estimand: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeriesProvenance {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IndividualEffectProvenance {
    /// The artifact's schema (`mantra.diagnostics-report/v1alpha2`) or kind
    /// (`population_evaluation`, `fit_result`).
    pub artifact_kind: String,
    /// SHA-256 of the artifact's bytes.
    pub artifact_sha256: String,
    pub subject: String,
    /// The model hash the artifact records, checked equal to this report's `model_hash`.
    pub artifact_model_hash: String,
    /// The latent-effect labels in order, checked equal to the model's.
    pub eta_labels: Vec<String>,
    pub eta: Vec<f64>,
    /// The subject's occasion effects, one vector per occasion group in the schedule's order, each
    /// in the model's order (issue #512). Absent for a model without an occasion block.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub occasion: Vec<Vec<f64>>,
    /// The subject's period effects, one vector per period group.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub period: Vec<Vec<f64>>,
    /// The effects of the subject's own group at every tier, in the model's order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group: Vec<f64>,
    /// The objective the modes were computed under, when the artifact records it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RngProvenance {
    pub algorithm: String,
    pub variability_purpose: String,
    /// The streams of the effects above and below the subject level (issue #512): a subject's
    /// occasion and period effects on one stream per group of its schedule, a group's on a stream
    /// keyed by the group's label, which every member shares. Absent for a model without them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub level_purposes: Vec<String>,
    /// How the outer parameter-draw index enters the stream key (`replicate`), if it does.
    pub parameter_draw_keying: String,
    /// `observed_outcome` only: the residual-noise stream, separate from the latent draws.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_noise_purpose: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterUncertaintyProvenance {
    pub parameter_draws: usize,
    pub parameter_draws_failed: usize,
    /// Caller-stated provenance of the draws (provider, chart, metric operator, qualification,
    /// source model hash, ...), verbatim.
    pub source: std::collections::BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RealisationResult {
    pub subject: SubjectId,
    /// Stage 2 (`ParameterUncertainty`): the outer parameter-draw index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_draw: Option<usize>,
    /// Stage 2 (`Population`/`ParameterUncertainty`): the inner variability-draw index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variability_draw: Option<usize>,
    /// `observed_outcome`: the residual-noise draw index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_draw: Option<usize>,
    pub metrics: Vec<MetricResult>,
    /// Present when the request declares a periodic regimen: what was actually simulated and, for
    /// `periodic_convergence`, the evidence for or against convergence of this realisation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steady_state: Option<SteadyStateEvidence>,
    /// What a FREM model's experiment drew for this subject beside its effects (issue #512).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem: Option<Box<FremRealisation>>,
}

/// The covariates of one drawn subject of a FREM model (issue #512).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremRealisation {
    /// The covariates the joint experiment drew; absent under the conditional one, which reads the
    /// recorded ones.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<FremRealisationCovariate>,
    /// The level of each categorical covariate in the subject's cell, drawn or recorded.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub cell: std::collections::BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremRealisationCovariate {
    pub covariate: mantra_types::SemanticId,
    /// In the model's declared unit for the covariate; an ordinal covariate's latent coordinate.
    pub value: f64,
    pub unit: mantra_types::Unit,
    /// An ordinal covariate's level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
}

/// Typed metric outcomes — never `NaN` or a silently missing value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MetricStatus {
    Ok,
    NoCrossing,
    FlatPlateau,
    EmptyWindow,
    NonFinite,
    NotConverged,
    /// `observed_outcome` with `fail_realisation`: a simulated sample fell outside the reporting
    /// limits. Typed, never a silent drop; stays in every denominator.
    CensoredRealisation,
    /// Issue #255: a relative or percent change from a reference of exactly zero.
    ReferenceZero,
    /// A reference that is not finite.
    ReferenceNonFinite,
    /// A declared reference with no value for this subject (or at this time).
    ReferenceMissing,
    /// An observed reference sample outside the reporting limits, removed under `drop_flagged`.
    ReferenceCensored,
    /// A reading where a moving window is not fully available under `non_evaluable`.
    IncompleteWindow,
    /// A condition state the data cannot decide (a censored sample the limit does not settle)
    /// that the metric depends on.
    Indeterminate,
    /// Issue #237: an `integral_to_infinity` whose tail could not be certified in this
    /// realisation (a later state action or covariate change, an active input, a read-out not
    /// linear in the state, an eigenvalue that is not negative). Typed, never replaced by a finite
    /// integral; stays in every denominator. The reason is the certificate's
    /// `termination_reason`.
    TailNotCertified,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricResult {
    pub id: String,
    pub status: MetricStatus,
    /// The typed output (issue #255); absent when the status leaves nothing to report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<MetricOutput>,
    /// The metric's value in the requested output unit. For `time_of_maximum`/`time_of_minimum`
    /// it is the extremum value at `time`; a `flat_plateau` extremum still reports its value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// The metric itself for `time_of_maximum`/`time_of_minimum`/`first_crossing`, in the
    /// window's time unit; absent for a plateau or a missing crossing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<f64>,
    pub certificate: MetricCertificate,
    /// Present only for a decision-seeded plan (issue #66 stage 3): the exact gradient of the
    /// reported quantity with respect to the decision coordinates, or the reason there is none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensitivity: Option<MetricSensitivity>,
}

/// Whether a metric is differentiable with respect to the decision coordinates at this point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SensitivityStatus {
    Differentiable,
    /// A tie, plateau, tangency, event-boundary extremum, near-collision of events or a metric
    /// with no derivative path. The gradient is empty; it is never a chosen branch or a
    /// smoothed surrogate.
    NonDifferentiable,
}

/// The differentiability certificate and gradient of one metric (issue #66 stage 3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricSensitivity {
    /// The reported quantity `gradient` differentiates: `value` or `time`.
    pub quantity: String,
    pub status: SensitivityStatus,
    /// `d quantity / d decision coordinate`, one entry per coordinate; empty when not
    /// differentiable.
    pub gradient: Vec<f64>,
    /// Why the metric is not differentiable here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The local margin behind the certificate: the extremum's runner-up gap or the crossing's
    /// `|dy/dt|`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin_kind: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricCertificate {
    pub evaluations: usize,
    pub refinements: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_error: Option<f64>,
    pub tolerance: f64,
    pub termination_reason: String,
    pub discontinuities_considered: Vec<f64>,
    /// `observed_outcome` only: simulated samples outside the reporting limits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub censored_samples: Option<usize>,
    /// `observed_outcome` only: simulated samples that are not strictly positive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_positive_samples: Option<usize>,
    /// Issue #255: how completely a crossing or condition search sees the trajectory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detection: Option<DetectionCertificate>,
    /// Issue #255: the part of the window a derived series is defined on, when it is shorter
    /// than the window (a cumulative average's origin, a moving average under `non_evaluable`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series_domain: Option<(f64, f64)>,
    /// Issue #237: how an `integral_to_infinity`'s tail was certified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail: Option<TailCertificate>,
}

/// The certificate of an `integral_to_infinity` tail (issue #237): the integral after `from` of
/// the linear time-invariant system `dx/dt = A x`, `y = c' x` the kernel propagates there,
/// `c' (-A)^-1 x(from)`. Exact for the model, not an extrapolation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TailCertificate {
    /// `analytic_linear_generator`.
    pub method: String,
    /// The window end the tail starts at.
    pub from: f64,
    /// The window's own integral (the adaptive quadrature's, or the output integral's).
    pub finite_part: f64,
    /// The tail `c' (-A)^-1 x(from)`.
    pub tail: f64,
    /// `tail / (finite_part + tail)`.
    pub tail_fraction: f64,
    /// The smallest `-Re(lambda)` over the generator's eigenvalues: the slowest decay rate.
    pub slowest_rate: f64,
    /// The real parts of the generator's eigenvalues, ascending.
    pub eigenvalue_real_parts: Vec<f64>,
}

/// What a continuous crossing or condition search is guaranteed to see. The search reads a grid
/// of every segment plus refined interior extrema; a stretch on which the condition holds that is
/// at least `resolution` long contains a grid node and is never missed, and a shorter one may be.
/// With a declared `minimum_dwell` or `sustained_for` the grid is refined until `resolution` is
/// at most that duration, so every stretch the definition counts is certified to be seen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DetectionCertificate {
    /// `exact` (continuous), `visit_time`, `interval` or `linear_interpolation`.
    pub method: String,
    /// The largest grid spacing; absent for a sampled schedule (the visits are the data).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<f64>,
    /// The declared duration `resolution` was refined to, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certified_minimum_duration: Option<f64>,
    /// Touches of the threshold that do not cross it (never a crossing, attainment or episode).
    pub tangential_contacts: usize,
}

/// A metric's typed output (issue #255).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MetricOutput {
    Scalar {
        value: f64,
        /// For a probability: `exact_conditional_tail` (the endpoint distribution's own CDF/PMF
        /// at this realisation's prediction).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        basis: Option<String>,
        /// A derivative estimate's or an average's error estimate.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        estimated_error: Option<f64>,
    },
    Time {
        time: f64,
        /// The extremum value, for `time_of_maximum`/`time_of_minimum`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<f64>,
    },
    Fraction {
        numerator: f64,
        denominator: f64,
        value: f64,
        /// `assessments` (counts of declared times) or `duration` (time over window length).
        basis: String,
    },
    Indicator {
        state: IndicatorState,
        /// `value - threshold` at a single assessment, when known.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        margin: Option<f64>,
        /// For `any_condition`/`all_condition`: how many assessments held, failed and were
        /// unknown.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        assessments: Option<AssessmentCounts>,
    },
    Count {
        count: usize,
        /// Episodes still in progress at the end of follow-up that the definition cannot yet
        /// count (shorter than `minimum_dwell` so far).
        #[serde(default, skip_serializing_if = "is_zero")]
        unconfirmed_at_end: usize,
        /// A prevalent episode (in progress at the start) not counted under `already_met`.
        #[serde(default, skip_serializing_if = "is_zero")]
        prevalent_not_counted: usize,
    },
    EventTime {
        observation: EventTimeObservation,
        /// The absolute time the event time is measured from.
        origin: f64,
        /// Follow-up end, as a time since `origin`.
        horizon: f64,
    },
    TimeSeries {
        points: Vec<SeriesPoint>,
    },
    Episodes {
        episodes: Vec<Episode>,
        count: usize,
        total_time_in_condition: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        longest_span: Option<f64>,
    },
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

impl MetricOutput {
    pub fn kind(&self) -> OutputKind {
        match self {
            Self::Scalar { .. } => OutputKind::Scalar,
            Self::Time { .. } => OutputKind::Time,
            Self::Fraction { .. } => OutputKind::Fraction,
            Self::Indicator { .. } => OutputKind::Indicator,
            Self::Count { .. } => OutputKind::Count,
            Self::EventTime { .. } => OutputKind::EventTime,
            Self::TimeSeries { .. } => OutputKind::TimeSeries,
            Self::Episodes { .. } => OutputKind::Episodes,
        }
    }

    /// The real number a scalar-valued reduction reads, if the output has one: a scalar's or
    /// fraction's value, or a time output's time.
    pub fn real(&self) -> Option<f64> {
        match self {
            Self::Scalar { value, .. } | Self::Fraction { value, .. } => Some(*value),
            Self::Time { time, .. } => Some(*time),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IndicatorState {
    True,
    False,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AssessmentCounts {
    pub held: usize,
    pub failed: usize,
    pub unknown: usize,
}

/// A censoring-aware event-time observation; every time is a time since the output's `origin`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventTimeObservation {
    /// A continuous trajectory's event located by a bracketed root, a jump or the start of a
    /// stretch at the threshold.
    ExactEvent { time: f64 },
    /// `detection: visit_time`: the visit at which the condition was first seen.
    DetectedAtVisit { time: f64 },
    /// `detection: linear_interpolation`: an imputed time, never called exact.
    Interpolated { time: f64 },
    /// The event lies in `(lower, upper]`.
    IntervalCensored { lower: f64, upper: f64 },
    /// No event was seen up to `time` (follow-up ended there; for `sustained_for`, the last
    /// start a confirmation could still be seen for).
    RightCensored { time: f64 },
    /// The condition already held at the origin (`prevalent: already_met`).
    AlreadyMetAtStart,
    /// The condition held by `upper`, and whether it already held at the origin is unknown.
    LeftCensored { upper: f64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeriesPoint {
    pub time: f64,
    pub status: MetricStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_error: Option<f64>,
    /// A moving average taken over a shortened window (`shorten_and_report`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub shortened: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Episode {
    pub start: f64,
    pub end: f64,
    /// `end - start`.
    pub span: f64,
    /// The time inside the span on which the episode's persistence condition holds (less than
    /// the span only for a refractory merge).
    pub time_in_condition: f64,
    /// In progress at the start of follow-up.
    pub prevalent: bool,
    /// Still in progress at the end of follow-up.
    pub ongoing_at_end: bool,
    /// Whether the definition counts it (a prevalent episode under `already_met`, or an
    /// unconfirmed one at the end, is listed but not counted).
    pub counted: bool,
    /// Raw episodes merged into this one by the refractory rule.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub merged: usize,
}

/// The distribution of one metric over one subject's realisations (issue #64 stage 2): the metric
/// is computed separately for every draw and the *distribution of metrics* is summarised — never
/// a metric of an averaged curve, which extrema, crossing times and threshold durations do not
/// commute with.
///
/// Denominators are explicit and nothing is filtered before them: `requested` counts every
/// planned realisation; `failed` those whose evaluation errored (an upstream failed parameter
/// draw included); `evaluated = requested - failed` produced a typed result; `status_counts`
/// splits those by [`MetricStatus`]; `summarised` is the `ok` ones with the summarised quantity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationSummary {
    pub subject: SubjectId,
    pub metric_id: String,
    /// Which field of the metric result is summarised: `value` or `time`.
    pub quantity: String,
    pub requested: usize,
    pub evaluated: usize,
    pub failed: usize,
    pub summarised: usize,
    pub status_counts: std::collections::BTreeMap<String, usize>,
    /// `(probability, quantile)` pairs; empty when nothing could be summarised.
    pub quantiles: Vec<(f64, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_deviation: Option<f64>,
    /// Issue #255: an indicator's counts, rate and declared interval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indicator: Option<IndicatorSummary>,
    /// Issue #255: a count's histogram and zero-event fraction (its mean, standard deviation and
    /// quantiles are the fields above).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<CountSummary>,
    /// Issue #255: a censoring-aware event-time summary; there is never a mean of event times.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_time: Option<EventTimeSummary>,
    /// Issue #255: a series' pointwise summary over the same realisations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series: Vec<SeriesPointSummary>,
}

/// An indicator over a subject's realisations. `rate` is `true / (true + false)` with its Monte
/// Carlo standard error; `bounds_over_requested` bound it over every requested realisation, with
/// unknown, non-ok and failed ones taken as false (lower) or true (upper), so nothing leaves the
/// denominator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IndicatorSummary {
    pub true_count: usize,
    pub false_count: usize,
    pub unknown_count: usize,
    /// Evaluated realisations whose status is not `ok`.
    pub not_ok_count: usize,
    pub failed_count: usize,
    pub requested: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monte_carlo_standard_error: Option<f64>,
    pub bounds_over_requested: (f64, f64),
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<RateInterval>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RateInterval {
    pub method: IntervalMethod,
    pub level: f64,
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CountSummary {
    /// `(count, realisations)` pairs in increasing count order.
    pub histogram: Vec<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_fraction: Option<f64>,
}

/// An event-time distribution over a subject's realisations. Every probability is over the
/// realisations with an `ok` event-time observation; under one common declared horizon the
/// empirical event-free curve is the Kaplan–Meier estimate (no censoring is random here).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventTimeSummary {
    /// Realisations by observation state (`exact_event`, `right_censored`, ...).
    pub state_counts: std::collections::BTreeMap<String, usize>,
    /// `P[T <= t]` at each declared point and at the horizon; the condition already met at the
    /// origin counts as met by every `t`.
    pub event_probability: Vec<EventProbability>,
    /// `mean min(T, horizon)`, a non-event contributing the horizon and an already-met one zero;
    /// bounds where an interval-censored or left-censored observation leaves it undetermined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restricted_mean: Option<Bounds>,
    pub horizon: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventProbability {
    pub time: f64,
    /// Equal to `upper` unless an interval or right censoring straddles `time`.
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Bounds {
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeriesPointSummary {
    pub time: f64,
    pub summarised: usize,
    pub quantiles: Vec<(f64, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_deviation: Option<f64>,
}

/// Steady-state evidence for one realisation (issue #64 stage 3). Steady state is a numerical
/// claim about the *complete component state*, never a label attached to a long simulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SteadyStateEvidence {
    /// `fixed_cycles` (a finite repeated-dose simulation, never reported as converged) or
    /// `periodic_convergence`.
    pub policy: String,
    /// Cycles simulated up to and including the analysed final cycle, and the absolute time
    /// (since the first dose) at which that cycle starts; every reported time is relative to it.
    pub cycles_simulated: usize,
    pub analysed_cycle_start: f64,
    /// Whether the periodic-convergence criterion was met; always `false` for `fixed_cycles`.
    pub converged: bool,
    /// `periodic_convergence` only: the criterion, the state components compared, the residual
    /// (scaled infinity norm of the change in the pre-dose state between successive cycle
    /// boundaries; convergence needs `<= 1` for `consecutive_cycles` boundaries in a row) at every
    /// boundary, and the last one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion: Option<ConvergenceCriterion>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConvergenceCriterion {
    pub norm: String,
    pub state_components: Vec<String>,
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    pub consecutive_cycles: usize,
    pub maximum_cycles: usize,
    pub cycles_attempted: usize,
    pub final_residual: f64,
    /// `residual_history[k - 1]` compares the pre-dose state at the start of cycle `k` with cycle
    /// `k - 1`'s.
    pub residual_history: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DerivedMetricFailure {
    pub subject: SubjectId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_draw: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variability_draw: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_draw: Option<usize>,
    pub message: String,
}
