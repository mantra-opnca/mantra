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
    /// `None` until Stage 3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steady_state: Option<SteadyStateEvidence>,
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
    pub metrics: Vec<MetricResult>,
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

/// Stage 3.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SteadyStateEvidence {
    pub cycles_attempted: usize,
    pub final_residual_norm: f64,
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    pub converged: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DerivedMetricFailure {
    pub subject: SubjectId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_draw: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variability_draw: Option<usize>,
    pub message: String,
}
