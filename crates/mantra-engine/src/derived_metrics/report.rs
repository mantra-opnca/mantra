//! The `mantra.derived-metric-report/v1alpha1` report contract (issue #64): per-realisation
//! metric results with typed statuses and numerical certificates, population summaries, steady-
//! state evidence, structured failures, and full provenance — mirroring the existing
//! `SimulationReport`/`PopulationDiagnostics` provenance idiom
//! (`crate::simulate::SimulationReport`, `crate::diagnostics::PopulationDiagnostics`).

use crate::derived_metrics::request::{
    DerivedMetricRequest, PopulationSpec, Scale, TrajectorySpec,
};
use mantra_model::GenericOdeSolverPolicy;
use mantra_types::{SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const DERIVED_METRIC_REPORT_SCHEMA: &str = "mantra.derived-metric-report/v1alpha1";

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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RngProvenance {
    pub algorithm: String,
    pub variability_purpose: String,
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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricResult {
    pub id: String,
    pub status: MetricStatus,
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
