//! The `mantra.surface-exploration-report/v1alpha1` contract and the streamable point table.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const SURFACE_EXPLORATION_REPORT_SCHEMA: &str = "mantra.surface-exploration-report/v1alpha1";
pub const POINT_TABLE_SCHEMA: &str = "mantra.surface-exploration-point/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Lineage {
    pub model_sha256: String,
    pub events_sha256: String,
    pub request_sha256: String,
    pub runtime_policy_sha256: String,
    pub engine_version: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExplorationReport {
    pub schema_version: String,
    pub lineage: Lineage,
    pub anchor: AnchorRecord,
    /// The model's complete chart-coordinate labels, so `coordinate` names are checkable.
    pub coordinate_labels: Vec<String>,
    pub natural_parameter_names: Vec<String>,
    pub axes: Vec<ResolvedAxis>,
    pub nuisance_treatment: String,
    pub random_effect_treatment: String,
    pub evaluands: Vec<EvaluandRecord>,
    pub design: String,
    pub denominators: Denominators,
    pub summaries: Vec<SummaryResult>,
    pub point_table: PointTableRecord,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnchorRecord {
    pub kind: String,
    pub coordinates: Vec<f64>,
    pub natural_values: Vec<f64>,
    /// `laplace_continuous_observed_nll` at the anchor, or the failure that prevented it.
    pub nll: Option<f64>,
    pub failure: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedAxis {
    pub coordinate: String,
    pub coordinate_index: usize,
    pub chart: String,
    pub anchor_value: f64,
    pub min: f64,
    pub max: f64,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluandRecord {
    pub id: String,
    pub kind: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Denominators {
    pub requested: usize,
    pub attempted: usize,
    pub successful: usize,
    pub failed: usize,
    /// Profile points whose nuisance optimization hit its iteration cap or stalled; they stay in
    /// `successful` for the objective value they reached but are flagged, never dropped.
    pub profile_not_converged: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PointTableRecord {
    pub filename: String,
    pub point_schema: String,
    pub rows: usize,
    pub sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointStatus {
    Evaluated,
    /// Evaluated, but the nuisance profile did not meet its gradient tolerance.
    ProfileNotConverged,
    EvaluationFailed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PointRecord {
    pub point_id: usize,
    /// Tensor-grid design only; empty for a Sobol' design.
    pub grid_index: Vec<usize>,
    /// Sobol' design only: which independent scramble, and the index within it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replicate: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence_index: Option<usize>,
    /// Saltelli design only: `A`, `B` or `AB:<coordinate>` (A with that column taken from B).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    pub axis_values: Vec<f64>,
    pub status: PointStatus,
    pub nll: Option<f64>,
    /// Full chart coordinates at the evaluated point (the nuisance optimum for a profile).
    pub coordinates: Option<Vec<f64>>,
    pub natural_values: Option<Vec<f64>>,
    pub gradient_max_norm: Option<f64>,
    pub iterations: usize,
    pub evaluations: usize,
    pub failure: Option<String>,
    /// Chart gradient of the objective restricted to the scanned axes (`gradient_activity` only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis_gradient: Option<Vec<f64>>,
    /// Why the gradient is missing at an otherwise evaluated point; never silently dropped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_failure: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummaryResult {
    ProfileConfidenceSet {
        evaluand: String,
        level: f64,
        calibration: String,
        degrees_of_freedom: usize,
        /// Half the chi-square quantile: the admitted drop in objective from the minimum.
        threshold: f64,
        reference_minimum: f64,
        reference_minimum_source: String,
        points_in_set: usize,
        points_evaluated: usize,
        /// One axis only: chart-coordinate crossings by linear interpolation of the grid.
        lower_crossing: Option<f64>,
        upper_crossing: Option<f64>,
        range_ended_before_lower_crossing: Option<bool>,
        range_ended_before_upper_crossing: Option<bool>,
    },
    SobolIndices(SobolIndicesResult),
    GradientActivity(GradientActivityResult),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SobolIndicesResult {
    pub evaluand: String,
    pub estimator: String,
    /// The input measure the indices are defined under (the only one this design can express).
    pub measure: String,
    pub replicates: usize,
    pub points_per_matrix: usize,
    /// Pick-freeze rows (one `A`, `B` and `d` `AB` points) over all replicates, and how many had
    /// every point evaluated. The objective indices are conditional on the complete rows.
    pub rows_total: usize,
    pub rows_complete: usize,
    pub selection_conditioning: String,
    pub clipping_policy: String,
    /// Mean over replicates of the per-replicate output variance (complete rows).
    pub variance: Option<f64>,
    pub indices: Vec<AxisIndex>,
    /// Indices of the indicator `1[evaluation failed]` over *all* rows: which axes drive failure.
    pub failure_indicator: FailureIndicatorIndices,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AxisIndex {
    pub coordinate: String,
    /// Raw estimates (replicate means); not clipped.
    pub first_order: Option<f64>,
    pub total: Option<f64>,
    pub first_order_clipped: Option<f64>,
    pub total_clipped: Option<f64>,
    /// True when a raw estimate lay outside [0, 1] and the clipped copy differs.
    pub clipped: bool,
    /// Sample SD across replicates (needs at least two); the sampling uncertainty of the mean is
    /// this over the square root of the replicate count.
    pub first_order_replicate_sd: Option<f64>,
    pub total_replicate_sd: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailureIndicatorIndices {
    pub failure_probability: f64,
    pub rows_used: usize,
    /// `None` when no point failed (the indicator is constant and has no variance to attribute).
    pub indices: Option<Vec<AxisIndex>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GradientActivityResult {
    pub evaluand: String,
    pub measure: String,
    pub gradient: String,
    pub coordinates: Vec<String>,
    pub points_total: usize,
    /// Points with an objective value and a gradient; the others are counted, not dropped.
    pub points_used: usize,
    pub points_gradient_failed: usize,
    /// `C = mean(g g^T)` over the used points, in chart coordinates (unscaled).
    pub matrix: Vec<Vec<f64>>,
    /// Descending; `eigenvectors[k]` belongs to `eigenvalues[k]`.
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: Vec<Vec<f64>>,
    pub dgsm: Vec<DgsmEntry>,
    pub value_variance: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DgsmEntry {
    pub coordinate: String,
    /// `nu_i = E[(df/dx_i)^2]`.
    pub nu: f64,
    /// Kucherenko-Iooss bound `S_T,i <= (b-a)^2 nu_i / (pi^2 V)` for a uniform factor on `[a, b]`.
    pub total_index_upper_bound: Option<f64>,
}
