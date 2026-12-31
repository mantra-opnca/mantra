//! `mantra.geometric-residual-report/v1alpha1`.

/// What each record's distance, direction and law are, and how records are counted: the engine's,
/// which the population diagnostics report too.
pub use mantra_engine::geometric::{
    FootPoint, GeometricFailure, GeometricRecord, ProjectionStatus, RecordCounts, RecordLaw,
};
use mantra_fit::rtr_core::{RtrCoreIteration, RtrCoreReason};
use mantra_types::{SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const GEOMETRIC_RESIDUAL_REPORT_SCHEMA: &str = "mantra.geometric-residual-report/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometricResidualReport {
    pub schema_version: String,
    /// The package the curves are of, at the values it was given with.
    pub model_semantic_hash: String,
    pub request: crate::request::GeometricResidualRequest,
    pub metric: Metric,
    /// What the curves' random effects are, and under which likelihood a mode was sought.
    pub random_effects: String,
    pub records: Vec<GeometricRecord>,
    pub counts: RecordCounts,
    pub loss: Loss,
    /// Subjects whose curve could not be predicted or resolved, and records whose law failed. They
    /// stay in the counts.
    pub failures: Vec<GeometricFailure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<MinimumDistanceResult>,
}

/// The geometry every distance was measured in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Metric {
    pub time_scale: f64,
    pub response_scale: f64,
    pub interval_start: f64,
    pub interval_end: f64,
    pub time_unit: Unit,
    pub response_unit: Unit,
    /// Whether the endpoint declares the unit the response scale was checked against.
    pub response_unit_verified: bool,
    /// The dispersion `s` the law's columns are read at, if there are any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispersion: Option<f64>,
    /// The support of the law's normalization.
    pub support: String,
    pub signed_distance: String,
}

/// The sum of the squared distances: absent where an observed record was not measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Loss {
    pub objective: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sum_of_squared_distances: Option<f64>,
    /// What the number may not be used for.
    pub not_a_likelihood: String,
}

/// The minimum-distance fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MinimumDistanceResult {
    pub objective: String,
    pub optimizer: String,
    pub converged: bool,
    pub reason: RtrCoreReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Absent where the loss could not be evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_loss: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss: Option<f64>,
    pub estimates: Vec<MinimumDistanceEstimate>,
    /// Why there is no covariance.
    pub uncertainty: String,
    pub iterations: Vec<RtrCoreIteration>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MinimumDistanceEstimate {
    pub parameter: SemanticId,
    pub start: f64,
    pub estimate: f64,
}
