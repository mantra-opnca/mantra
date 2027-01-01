//! The `mantra.derived-metric-request/v1alpha2` request contract (issues #64 and #255): target
//! endpoint, trajectory semantics, declared derived series, the metric list, the population
//! layer, summary declarations and numerical policy.
//!
//! `v1alpha1` (issue #64) is read losslessly: it is the same document without `series`,
//! `summary`, a metric's `series` or any metric kind #255 added, and every one of its metrics
//! keeps its meaning (`first_crossing`'s `no_crossing` included). A `v1alpha1` document that uses a
//! `v1alpha2` field is refused by name rather than reinterpreted.

use mantra_types::SemanticId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// The metric vocabulary itself is shared with a composition's processed values (issue #317).
pub use mantra_model::metric_contract::{
    BoundaryConvention, BurnInPolicy, ChangeDirection, Comparison, ConditionSpec,
    CrossingDirection, Detection, EventDefinition, EventSide, IncompleteWindowPolicy, MetricKind,
    MetricSpec, OutputKind, PeriodicRegimen, PrevalentConvention, ReferenceSpec, Refractory,
    RefractoryAnchor, RegimenAction, SeriesSpec, SeriesTransform, TiePolicy, WindowAlignment,
};

pub const DERIVED_METRIC_REQUEST_SCHEMA: &str = "mantra.derived-metric-request/v1alpha2";
/// The issue #64 request version, still read.
pub const DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA1: &str = "mantra.derived-metric-request/v1alpha1";
/// The issue #422 request version: `v1alpha2` plus a composite-score target. Only a composite
/// target needs it, so every endpoint-target document keeps its `v1alpha2` version and hash; a
/// `v1alpha2` document with a composite target is refused by name.
pub const DERIVED_METRIC_REQUEST_SCHEMA_V1ALPHA3: &str = "mantra.derived-metric-request/v1alpha3";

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
    /// A compiled endpoint, or (`v1alpha3`, issue #422) a composite item score.
    pub target: MetricTarget,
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
    /// How a FREM model's covariates are treated where subjects are drawn (issue #512): required
    /// of one by `population` and `parameter_uncertainty`, refused everywhere else, and never
    /// defaulted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem_experiment: Option<crate::frem::FremSimulationExperiment>,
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

/// What a request's metrics are computed on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum MetricTarget {
    /// One compiled endpoint's trajectory.
    Endpoint(EndpointTarget),
    /// A composite score of several item endpoints (issue #422, `v1alpha3`).
    Composite(Box<CompositeTarget>),
}

impl From<EndpointTarget> for MetricTarget {
    fn from(target: EndpointTarget) -> Self {
        Self::Endpoint(target)
    }
}

impl MetricTarget {
    /// The endpoint target, or a refusal naming what `what` cannot read of a composite score.
    pub fn endpoint(&self, what: &str) -> mantra_types::Result<&EndpointTarget> {
        match self {
            Self::Endpoint(target) => Ok(target),
            Self::Composite(target) => Err(mantra_types::MantraError::Unsupported(format!(
                "{what} is not defined for a composite-score target (`{}`): it reads one \
                 endpoint's trajectory",
                target.composite.id.0
            ))),
        }
    }

    /// The declared scale; a composite score is in its own declared unit and has none.
    pub fn scale(&self) -> Option<&Scale> {
        match self {
            Self::Endpoint(target) => target.scale.as_ref(),
            Self::Composite(_) => None,
        }
    }

    /// The composite target, if it is one.
    pub fn composite(&self) -> Option<&CompositeTarget> {
        match self {
            Self::Endpoint(_) => None,
            Self::Composite(target) => Some(target),
        }
    }

    /// The id the report is filed under: the endpoint, or the score definition's id.
    pub fn id(&self) -> SemanticId {
        match self {
            Self::Endpoint(target) => target.endpoint.clone(),
            Self::Composite(target) => target.composite.id.clone(),
        }
    }
}

/// A composite item score as a metric target (issue #422, `docs/composite-scores.md`). At each
/// schedule time a `sampled_prediction` reads the score's expectation `E[T(t) | effects]` from its
/// items' laws (never the score of the items' expectations), an `observed_outcome` draws every item
/// and scores the draw, and `probability_of_condition` is the score law's exact tail (or, on a
/// change from a `trajectory_value` reference, the exact law of the realised change, both visits
/// read under the same effects).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompositeTarget {
    /// The score definition (`mantra.score-definition/v1alpha1`), held whole so the request hash
    /// covers it.
    pub composite: mantra_model::score_definition::ScoreDefinition,
    /// Joint item outcomes a nonlinear score's law may enumerate; the default where absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enumeration_limit: Option<u64>,
    /// A declared Monte Carlo estimate of a nonlinear score's law past the enumeration limit;
    /// absent, such a score is refused by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monte_carlo: Option<ScoreMonteCarlo>,
}

/// A declared Monte Carlo estimate of a score's law: `draws` joint item draws per law, keyed by
/// `seed`, the subject and the schedule time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScoreMonteCarlo {
    pub draws: usize,
    pub seed: u64,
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
    /// The window's first time, in the events' time unit; finite, and at most `end`.
    pub start: f64,
    /// The window's last time, in the events' time unit; the window is closed, so it is read.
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
        /// The closed interval of time the metrics reduce over.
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
        /// The sample times, in the events' time unit: at least two, finite and strictly
        /// increasing. Nothing between them is evaluated.
        times: Vec<f64>,
        /// How a metric that needs values between samples (an integral, a crossing, a duration)
        /// joins them.
        interpolation: SampleInterpolation,
        /// Which side of a dose, infusion edge, reset or covariate change a sample time on one
        /// reads (`before` or `after`). Required when a sample time coincides with such a
        /// boundary; otherwise every sample reads `after`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
    },
    /// The *observable* estimand (issue #64, residual unexplained variability): at the explicit
    /// schedule each value is drawn through the target endpoint's own compiled error model — the
    /// sampler `mantra simulate` uses — and the sampled reducers then run on the noisy samples.
    /// A distinct estimand from the residual-free `sampled_prediction` of the same schedule. Needs
    /// a `seed`; noise uses its own keyed stream, so enabling it never shifts latent draws.
    ObservedOutcome {
        /// The sample times, in the events' time unit: at least two, finite and strictly
        /// increasing. Nothing between them is evaluated.
        times: Vec<f64>,
        /// How a metric that needs values between samples (an integral, a crossing, a duration)
        /// joins them.
        interpolation: SampleInterpolation,
        /// Which side of a dose, infusion edge, reset or covariate change a sample time on one
        /// reads (`before` or `after`). Required when a sample time coincides with such a
        /// boundary; otherwise every sample reads `after`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        event_side: Option<EventSide>,
        /// Residual-noise draws per (parameter draw, subject, variability draw).
        noise_draws: usize,
        /// Reporting limits applied to the drawn values. Absent: no value is censored.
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
    /// Lower limit of quantification: a drawn value below it is censored. Finite, and below
    /// `uloq` when both are given; at least one of the two is required.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lloq: Option<f64>,
    /// Upper limit of quantification: a drawn value above it is censored. Finite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uloq: Option<f64>,
    /// What a metric does with a censored sample.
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
    /// Effects given in the request, applied to every subject of the events. Every level the model
    /// has must be given (issue #512): an effect that is not stated is never taken as zero.
    Explicit {
        eta: Vec<f64>,
        /// One vector per occasion group of the subject's schedule, in its order.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        occasion: Vec<Vec<f64>>,
        /// One vector per period group.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        period: Vec<Vec<f64>>,
        /// The effects of every group tier, in the model's order.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        group: Vec<f64>,
    },
    /// A subject's conditional modes (empirical Bayes estimates) read from a versioned artifact
    /// (issue #255): a `mantra diagnostics` report, a `mantra evaluate-population` evaluation or a
    /// fit's estimates. The artifact must record the model the metrics run on (its semantic
    /// hash), the latent effects must be the model's in order, and the modes must have converged;
    /// the metrics run on the events' subject of the same id. EBEs are never reconstructed from
    /// tabular observations. A path is read relative to the request file.
    ///
    /// For a model with occasion, period or group effects the artifact is an `evaluate-population`
    /// evaluation or a fit (issue #512), which hold each subject's effects at every level.
    Ebe {
        #[serde(alias = "diagnostics_report")]
        artifact: PathBuf,
        subject: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NumericsPolicy {
    /// The absolute part of every refinement and tie tolerance, which is
    /// `max(absolute_tolerance, relative_tolerance * |scale|)`; default `1e-8`.
    #[serde(default = "default_absolute_tolerance")]
    pub absolute_tolerance: f64,
    /// The relative part of every refinement and tie tolerance; default `1e-6`.
    #[serde(default = "default_relative_tolerance")]
    pub relative_tolerance: f64,
    /// The most bisections an adaptive refinement takes before its metric is `not_converged`;
    /// default 20.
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
