//! The `mantra.derived-metric-request/v1alpha1` request contract (issue #64): target endpoint,
//! trajectory semantics, the metric list, the population layer, and numerical policy. Schema-
//! stable across all four of the issue's staged phases — `PopulationSpec` and `regimen` are
//! complete now even though only `Typical`/`Individual` and no `regimen` are implemented in
//! Stage 1, so later stages need no breaking schema change.

use mantra_data::DoseAdministration;
use mantra_types::SemanticId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const DERIVED_METRIC_REQUEST_SCHEMA: &str = "mantra.derived-metric-request/v1alpha1";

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
    pub metrics: Vec<MetricSpec>,
    #[serde(default)]
    pub population: PopulationSpec,
    #[serde(default)]
    pub numerics: NumericsPolicy,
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
    /// `integral / (window.end - window.start)`.
    TimeWeightedAverage,
}

// No `deny_unknown_fields` here: serde cannot combine it with `flatten`. Unknown keys are still
// rejected — `MetricKind`'s own `deny_unknown_fields` sees every key `id` does not consume.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MetricSpec {
    /// User-facing report key; CLI/R alias resolution (`auc`, `cmax`, ...) happens upstream of
    /// this type.
    pub id: String,
    #[serde(flatten)]
    pub kind: MetricKind,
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
    /// Stage 1: supported.
    Explicit { eta: Vec<f64> },
    /// Stage 1: type exists; rejected as `MantraError::Unsupported` at compute time until a later
    /// stage wires an EBE lookup.
    Ebe {
        diagnostics_report: PathBuf,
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
