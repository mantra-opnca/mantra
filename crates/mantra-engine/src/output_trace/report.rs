//! The `mantra.output-trace-report/v1alpha1` report contract (issue #100): typed rows, scalar
//! subject/run quantities, structured failures and complete provenance.

use super::request::{OutputTraceRequest, Side};
use mantra_model::GenericOdeSolverPolicy;
use mantra_types::SemanticId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const OUTPUT_TRACE_REPORT_SCHEMA: &str = "mantra.output-trace-report/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputTraceReport {
    pub schema_version: String,
    pub model_id: SemanticId,
    pub model_hash: String,
    /// `mantra_data::semantic_fingerprint` of the event document.
    pub event_fingerprint: String,
    pub scenario_fingerprint: String,
    pub request_hash: String,
    pub request: OutputTraceRequest,
    pub provenance: OutputTraceProvenance,
    pub rows: Vec<TraceRow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subject_values: Vec<SubjectValues>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub run_values: Vec<QuantityValue>,
    /// Counts keep failed rows and subjects in every denominator.
    pub requested_rows: usize,
    pub failed_rows: usize,
    pub failed_subjects: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<OutputTraceFailure>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputTraceProvenance {
    /// Echo of the context kind, e.g. `typical_for_subject`.
    pub context: String,
    /// Hashes of the supplied evaluation artifact, when one was used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation_model_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation_event_fingerprint: Option<String>,
    pub solver: GenericOdeSolverPolicy,
    pub threads: usize,
    /// Named numerical approximations in force (never silent), e.g. a smooth-imputed covariate
    /// resampled at event times on a closed-form kernel. Empty when every read is exact.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub approximations: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RowOrigin {
    Event,
    Time,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TraceRow {
    pub subject: String,
    pub time: f64,
    pub origin: RowOrigin,
    /// Index of the row in the request's schedule expansion for this subject.
    pub requested_row: usize,
    pub side: Side,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_row: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<i32>,
    /// Snake-case event state name of the source record (`observed`, `dose`, `reset`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<SemanticId>,
    /// The occasion group (a pooled draw index, as `explicit_latents` addresses occasion-level
    /// values) in force at the row; present only for an occasion-level or `iov_lumped` model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion_group: Option<usize>,
    /// The occasion instance (chronological ordinal) in force at the row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion: Option<usize>,
    /// The subject-global period group in force at the row; present only with a period block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub period_group: Option<usize>,
    pub values: Vec<QuantityValue>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ValueStatus {
    Ok,
    NonFinite,
    Unavailable,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuantityValue {
    pub id: SemanticId,
    pub status: ValueStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectValues {
    pub subject: String,
    pub values: Vec<QuantityValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputTraceFailure {
    pub subject: String,
    pub message: String,
}
