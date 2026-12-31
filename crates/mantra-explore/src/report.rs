//! The `mantra.surface-exploration-report/v1alpha1` contract and the streamable point table.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const SURFACE_EXPLORATION_REPORT_SCHEMA: &str = "mantra.surface-exploration-report/v1alpha1";
pub const POINT_TABLE_SCHEMA: &str = "mantra.surface-exploration-point/v1alpha1";
pub const POINT_STREAM_HEADER_SCHEMA: &str = "mantra.surface-exploration-stream/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Lineage {
    pub model_sha256: String,
    pub events_sha256: String,
    pub request_sha256: String,
    pub runtime_policy_sha256: String,
    pub engine_version: String,
}

/// What a point stream was produced under, written as its first line (`{"stream_header": ...}`).
///
/// A resumed stream is only meaningful beside the points it was scored with: the same request, the
/// same objective (`marginal_approximation`, node count and grid factor) and the same anchor. The
/// header records each so `--resume` can refuse a stream from a different one, naming both sides,
/// rather than splice points scored under different objectives into one surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StreamHeader {
    pub schema_version: String,
    /// SHA-256 of the *parsed* request re-serialised canonically, so reformatting the request file
    /// does not matter but any change to its content does.
    pub request_sha256: String,
    /// The request's objective declaration, resolved (`n = 1` is `LaplaceContinuous`): what the
    /// nll evaluand scores unless `objective_name` says otherwise.
    pub marginal_approximation: mantra_model::MarginalApproximation,
    /// The objective the points score where it is not `marginal_approximation`'s
    /// (`FixedEffectsLikelihood` for a plan with no random effect, a supplied objective's name);
    /// absent otherwise, and in a stream written before it was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_name: Option<String>,
    pub anchor_kind: String,
    /// The anchor's chart coordinates: held nuisance coordinates take their values from here.
    pub anchor_coordinates: Vec<f64>,
}

impl StreamHeader {
    /// `Ok(())` when `self` (the stream's) records what `current` (this run's) does, otherwise the
    /// mismatching fields, each naming both values.
    pub fn check_matches(&self, current: &StreamHeader) -> Result<(), String> {
        let mut differences = Vec::new();
        if self.schema_version != current.schema_version {
            differences.push(format!(
                "stream schema {:?} vs {:?}",
                self.schema_version, current.schema_version
            ));
        }
        if self.marginal_approximation != current.marginal_approximation {
            differences.push(format!(
                "objective (marginal_approximation) {} in the stream vs {} in this request",
                serde_json::to_string(&self.marginal_approximation).unwrap_or_default(),
                serde_json::to_string(&current.marginal_approximation).unwrap_or_default()
            ));
        }
        if self.objective_name != current.objective_name {
            differences.push(format!(
                "objective {} in the stream vs {} in this run",
                self.objective_name
                    .as_deref()
                    .unwrap_or("(the declared approximation)"),
                current
                    .objective_name
                    .as_deref()
                    .unwrap_or("(the declared approximation)")
            ));
        }
        if self.request_sha256 != current.request_sha256 {
            differences.push(format!(
                "request hash {} in the stream vs {} for this request",
                self.request_sha256, current.request_sha256
            ));
        }
        if self.anchor_kind != current.anchor_kind {
            differences.push(format!(
                "anchor kind {:?} in the stream vs {:?}",
                self.anchor_kind, current.anchor_kind
            ));
        }
        if self.anchor_coordinates.len() != current.anchor_coordinates.len()
            || self
                .anchor_coordinates
                .iter()
                .zip(&current.anchor_coordinates)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            differences.push("anchor coordinates differ (a different model or fit report)".into());
        }
        if differences.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "the resume stream was not produced by this request and anchor: {}",
                differences.join("; ")
            ))
        }
    }
}

/// One NDJSON line carrying the header, so it is distinguishable from a point row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StreamHeaderLine {
    pub stream_header: StreamHeader,
}

/// Parses a point stream: the header line (absent for a stream written before headers existed) and
/// its point rows.
pub fn parse_point_stream(text: &str) -> Result<(Option<StreamHeader>, Vec<PointRecord>), String> {
    let mut header = None;
    let mut points = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        if line.trim_start().starts_with("{\"stream_header\"") {
            let parsed: StreamHeaderLine =
                serde_json::from_str(line).map_err(|e| format!("line {}: {e}", index + 1))?;
            if index != 0 || header.replace(parsed.stream_header).is_some() {
                return Err(format!(
                    "line {}: a stream header must be the first line, exactly once",
                    index + 1
                ));
            }
        } else {
            points.push(
                serde_json::from_str::<PointRecord>(line)
                    .map_err(|e| format!("line {}: {e}", index + 1))?,
            );
        }
    }
    Ok((header, points))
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
    /// What the Laplace evaluations behind the anchor and the points said of their blocks' mode
    /// searches (issue #283). Absent where every search converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<mantra_information::BlockEvaluationReport>,
    /// A tensor grid's frame coordinate (issue #361): held at each of its `values` in turn, the
    /// grid over `axes` repeated per value. Absent without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_axis: Option<ResolvedAxis>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnchorRecord {
    pub kind: String,
    pub coordinates: Vec<f64>,
    pub natural_values: Vec<f64>,
    /// The evaluand's value at the anchor, or the failure that prevented it.
    pub value: Option<f64>,
    pub failure: Option<String>,
    /// The blocks whose conditional-mode search stopped short in the evaluation behind `value`
    /// (issue #283). Absent where every search converged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unconverged_blocks: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedAxis {
    /// The coordinate's label, for display.
    pub coordinate: String,
    /// The declared thing it moves (issue #507). Absent from a report written before it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<mantra_model::chart_coordinate::CoordinateTarget>,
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
    /// Profile points whose optimum sits on a user-declared chart bound: the value is the
    /// bounded minimum, not a free one. Counted in `successful`, flagged, never dropped.
    #[serde(default)]
    pub profile_at_bound: usize,
    /// Multi-start profile points whose converged starts reached different objective values
    /// (the reported value is the lowest; the disagreement is the finding). Counted in
    /// `successful`, flagged, never dropped.
    #[serde(default)]
    pub multi_start_disagreement: usize,
    /// Points whose value was read at a conditional-mode search that stopped short (issue #283):
    /// counted in `successful` for the value they have, flagged, never dropped. Absent when zero.
    #[serde(default, skip_serializing_if = "mantra_types::omit::none")]
    pub unconverged_points: usize,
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
    /// Converged on the bounded problem, with a nuisance coordinate active at a declared bound.
    ProfileAtBound,
    EvaluationFailed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PointRecord {
    pub point_id: usize,
    /// Tensor-grid design only; empty for a Sobol' design.
    pub grid_index: Vec<usize>,
    /// The index of the point's value of the report's frame axis (issue #361); absent without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_index: Option<usize>,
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
    pub value: Option<f64>,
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
    /// Profile only: set when the warm start failed and the point was re-profiled from the anchor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_fallback: Option<String>,
    /// Multi-start profile only: every start (primary first) with its own outcome.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub starts: Vec<StartOutcome>,
    /// Multi-start profile only: converged starts differ by more than the agreement tolerance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_start_disagreement: Option<bool>,
    /// `fisher_radial` design only: which ray and radius this point sits on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radial: Option<RadialTag>,
    /// The blocks whose conditional-mode search stopped short in the evaluation behind `value`
    /// (issue #283): the value is read away from those blocks' modes. Absent where every search
    /// converged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unconverged_blocks: Vec<String>,
}

/// One start of a multi-start profile. `label` is `primary` or the request's start label.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StartOutcome {
    pub label: String,
    /// `converged`, `at_bound`, `not_converged` or `evaluation_failed`.
    pub status: String,
    pub value: Option<f64>,
    pub gradient_max_norm: Option<f64>,
    pub iterations: usize,
    pub evaluations: usize,
    pub failure: Option<String>,
    /// Whether this start produced the reported optimum.
    pub selected: bool,
}

/// A point on a Fisher-radial ray. `direction` is `None` (radius 0) for the center point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RadialTag {
    pub direction: Option<usize>,
    /// `+1` or `-1`; `0` for the center.
    pub sign: i8,
    pub radius: f64,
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
    MorrisElementaryEffects(MorrisResult),
    GradientActivity(GradientActivityResult),
    FisherRadialAudit(FisherRadialAuditResult),
    Projections(ProjectionsResult),
    GridDifferential(GridDifferentialResult),
}

/// What a `grid_differential` summary kept (issue #363): each point's gradient is its
/// `axis_gradient` in the point table, over `coordinates`; this says what it is and counts the
/// points that have none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridDifferentialResult {
    pub evaluand: String,
    pub gradient: String,
    /// The scanned axes the gradient is restricted to, in the point table's order (a frame
    /// coordinate is not among them).
    pub coordinates: Vec<String>,
    pub points_total: usize,
    /// Points with an objective value and a gradient.
    pub points_with_gradient: usize,
    /// Points with an objective value whose gradient failed; each keeps its reason.
    pub points_gradient_failed: usize,
    /// Points whose evaluation failed: no value, so no gradient was asked for.
    pub points_failed: usize,
    /// Profiled surfaces only: points whose nuisance optimization did not converge. Their
    /// gradient is kept but is not the profile's (the envelope theorem does not apply there).
    #[serde(default)]
    pub points_not_converged: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectionsResult {
    pub evaluand: String,
    pub bins: usize,
    /// What a cell's `min_value`/`mean_value` are: over the evaluated points in the cell, with the
    /// failed points counted beside them (never imputed). Under `profiled` treatment each value is
    /// already a profile over the nuisance coordinates; under `held_at_anchor` it is a slice value.
    pub reading: String,
    pub axes: Vec<AxisProjection>,
    pub pairs: Vec<PairProjection>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AxisProjection {
    pub coordinate: String,
    /// `bins + 1` edges over the axis's resolved box.
    pub edges: Vec<f64>,
    pub cells: Vec<ProjectionCell>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PairProjection {
    pub x: String,
    pub y: String,
    pub x_edges: Vec<f64>,
    pub y_edges: Vec<f64>,
    /// Row-major with `y` fastest: `cells[ix * bins + iy]`.
    pub cells: Vec<ProjectionCell>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectionCell {
    pub points: usize,
    pub failed: usize,
    pub evaluated: usize,
    pub min_value: Option<f64>,
    pub mean_value: Option<f64>,
    pub min_point_id: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FisherRadialAuditResult {
    pub evaluand: String,
    /// Which metric, in which chart, with which restriction to the axes.
    pub metric: String,
    pub curve: String,
    pub coordinates: Vec<String>,
    /// The metric the radii are measured in (the Schur complement when profiled).
    pub metric_matrix: Vec<Vec<f64>>,
    /// Profiled only: the plain sub-block `G_AA`, so the held-vs-profiled metric gap is visible.
    pub held_block_matrix: Option<Vec<Vec<f64>>>,
    pub center_nll: Option<f64>,
    pub center_failure: Option<String>,
    pub directions: Vec<RadialDirectionResult>,
    /// Geodesic only: worst `|g(w, w) - 1|` along any integrated ray (the integrator's own check).
    pub geodesic_max_norm_drift: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RadialDirectionResult {
    pub label: String,
    /// Unit-Fisher-norm direction in chart coordinates over the axes.
    pub vector: Vec<f64>,
    pub entries: Vec<RadialEntry>,
    /// Smallest radius at which the `+` / `-` ray failed to evaluate: where the surface or its
    /// curve ends. `None` when every requested radius evaluated.
    pub first_failure_radius_plus: Option<f64>,
    pub first_failure_radius_minus: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RadialEntry {
    pub radius: f64,
    pub f_plus: Option<f64>,
    pub f_minus: Option<f64>,
    /// `2 (f(+r) - f0) / r^2` and the same for `-r`; each carries the slope of an anchor that
    /// is not a stationary point.
    pub q_plus: Option<f64>,
    pub q_minus: Option<f64>,
    /// `(f(+r) + f(-r) - 2 f0) / r^2`: the slope-free (even) part, 1 where the metric is the
    /// curvature.
    pub q_even: Option<f64>,
    /// `(f(+r) - f(-r)) / (2 r)`: the odd part (directional slope at small `r`).
    pub odd_slope: Option<f64>,
    /// `(f(+r) - f(-r)) / (f(+r) + f(-r) - 2 f0)`: odd over even. Absent when the even part is
    /// not positive.
    pub odd_to_even: Option<f64>,
}

/// The `morris_elementary_effects` summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MorrisResult {
    pub evaluand: String,
    pub scheme: String,
    pub measure: String,
    pub effect_scale: String,
    pub trajectories: usize,
    pub selection_conditioning: String,
    pub factors: Vec<MorrisFactor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<BootstrapRecord>,
}

/// One factor's elementary effects: an axis, or a declared group of axes (whose effect has no
/// sign, so no `mu` or `sigma`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MorrisFactor {
    pub id: String,
    pub axes: Vec<String>,
    /// Each axis's chart range `[min, max]`, the unit its effects are per.
    pub chart_ranges: Vec<[f64; 2]>,
    pub effects_total: usize,
    pub effects_evaluated: usize,
    pub effects_failed: usize,
    pub mu: Option<f64>,
    pub mu_star: Option<f64>,
    pub sigma: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mu_interval: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mu_star_interval: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_interval: Option<[f64; 2]>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<BootstrapRecord>,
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
    /// Percentile-bootstrap interval of the replicate mean, when a bootstrap was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_order_interval: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_interval: Option<[f64; 2]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapRecord {
    pub resamples: usize,
    pub seed: u64,
    pub level: f64,
    pub method: String,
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
    /// Profiled surfaces only: points whose nuisance optimization did not converge, excluded from
    /// the matrix because the envelope theorem does not apply there (counted, not dropped).
    #[serde(default)]
    pub points_not_converged: usize,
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
