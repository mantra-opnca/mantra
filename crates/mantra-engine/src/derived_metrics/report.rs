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
    pub threads: usize,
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

/// Stage 2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationSummary {
    pub metric_id: String,
    pub requested: usize,
    pub successful: usize,
    pub failed: usize,
    pub quantiles: Vec<(f64, f64)>,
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
