//! `mantra.geometric-residual-report/v1alpha1`.

use mantra_fit::rtr_core::{RtrCoreIteration, RtrCoreReason};
use mantra_types::{SemanticId, SubjectId, Unit};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionStatus {
    /// One nearest point inside the interval, where the scaled vector is perpendicular to the
    /// scaled tangent.
    Interior,
    /// The nearest point is an end of the interval and need not be perpendicular.
    AtStart,
    AtEnd,
    /// Several points of the curve are equally near: `feet` lists them and no direction is given.
    Tie,
}

/// A nearest point of the curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FootPoint {
    pub time: f64,
    pub response: f64,
}

/// One observed record against its subject's curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometricRecord {
    pub subject: SubjectId,
    pub source_row: usize,
    pub time: f64,
    pub observation: f64,
    /// The curve at the recorded time, and the ordinary residual there.
    pub prediction: f64,
    pub vertical_residual: f64,
    pub status: ProjectionStatus,
    /// Every nearest point, in time order: one unless `status` is `tie`.
    pub feet: Vec<FootPoint>,
    pub distance: f64,
    /// The distance with the sign of the vertical residual.
    pub signed_distance: f64,
    /// Observation minus foot, in time and response units and in the metric's; absent at a tie.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scaled_vector: Option<[f64; 2]>,
    /// The scaled vector along the scaled tangent, over the distance: the cosine of their angle,
    /// zero at a perpendicular foot. Absent at a tie and at a distance of zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tangential_cosine: Option<f64>,
    /// How far below the squared distance the search leaves the true one able to lie.
    pub squared_distance_gap: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub law: Option<RecordLaw>,
}

/// The normalized law `exp(-d^2 / (2 s^2)) / Z(t)` of the response at the record's time.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordLaw {
    pub negative_log_density: f64,
    pub log_normalizer: f64,
    pub mean: f64,
    pub standard_deviation: f64,
    /// The probability of a response at or below the observation: uniform under the law.
    pub probability: f64,
    /// Its standard normal quantile; absent where the probability is 0 or 1 to the last bit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_score: Option<f64>,
    /// What the last refinement moved the normalizer by, relative to it.
    pub quadrature_error: f64,
    /// The nearest-point searches the normalizer took.
    pub searches: usize,
}

/// The endpoint's records by state; only observed ones are measured.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordCounts {
    pub observed: usize,
    pub measured: usize,
    pub missing: usize,
    pub excluded: usize,
    pub ties: usize,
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometricFailure {
    pub subject: SubjectId,
    /// The record, or none where the subject's whole curve failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_row: Option<usize>,
    pub reason: String,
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
