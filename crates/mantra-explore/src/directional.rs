//! Profile likelihood along a declared direction of the chart (issue #47).
//!
//! A coordinate profile fixes one chart coordinate and re-optimizes the rest. A *directional*
//! profile fixes `t = u . (x - x0)` for a declared unit vector `u` and re-optimizes everything in the
//! Euclidean orthogonal complement of `u`, so the weak eigendirection of an information matrix, which
//! is generally a combination of coordinates, can be profiled without pretending to be one.
//!
//! The implementation is a change of basis, not a second optimizer: the surface is re-expressed in
//! the orthonormal frame `[u, q_1, ..., q_{n-1}]`, the scanned axis is the first frame coordinate, and
//! the existing grid/profile driver (`explore_surface_with`, with its warm starts, convergence
//! labels and failure rows) runs unmodified. The profile is the same for every choice of the
//! complement's basis, because the constraint set `{x : u . (x - x0) = t}` does not depend on it.
//!
//! The direction is orthogonal-complement-profiled in the *chart's Euclidean geometry*; a different
//! declared metric would profile a different (oblique) slice, and none is substituted.

use mantra_data::SegmentedPopulation;
use mantra_model::chart_coordinate::{
    labels_of, ChartCoordinate, CoordinateRange, CoordinateTarget,
};
use mantra_model::{ApproximationKind, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::report::{Lineage, PointStatus};
use crate::request::*;
use crate::run::{explore_surface_with, with_surface_context, ExploreOptions, SurfaceContext};

pub const DIRECTIONAL_PROFILE_REQUEST_SCHEMA: &str = "mantra.directional-profile-request/v1alpha2";
/// The version that named coordinates by label: read, and its labels refused where they are
/// resolved, with the typed form to write.
pub const DIRECTIONAL_PROFILE_REQUEST_SCHEMA_V1ALPHA1: &str =
    "mantra.directional-profile-request/v1alpha1";
pub const DIRECTIONAL_PROFILE_SCHEMA: &str = "mantra.directional-profile/v1alpha1";

/// One component of a chart direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionComponent {
    /// The declared parameter or random effect the coordinate moves.
    #[serde(alias = "coordinate")]
    pub target: CoordinateTarget,
    /// The direction's length along it, per unit of its chart.
    pub component: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionalProfileRequest {
    pub schema_version: String,
    /// Components of the direction; unlisted chart coordinates are exactly zero. Normalized to unit
    /// Euclidean norm in the chart, and the normalized direction is echoed in the result.
    pub direction: Vec<DirectionComponent>,
    /// The profile is scanned on `t in [-half_range, +half_range]`, in chart distance along the
    /// unit direction.
    pub half_range: f64,
    /// The grid has `2 * points_per_side + 1` points, `t = 0` included exactly.
    pub points_per_side: usize,
    /// Nuisance optimizer policy. Bounds and extra starts name model chart coordinates, which a
    /// rotated frame has no counterpart for, so both must be empty (an explicit rejection).
    #[serde(default)]
    pub profile: ProfilePolicy,
    #[serde(default, skip_serializing_if = "MarginalApproximation::is_default")]
    pub marginal_approximation: MarginalApproximation,
}

impl DirectionalProfileRequest {
    pub fn validate(&self) -> Result<(), String> {
        if ![
            DIRECTIONAL_PROFILE_REQUEST_SCHEMA,
            DIRECTIONAL_PROFILE_REQUEST_SCHEMA_V1ALPHA1,
        ]
        .contains(&self.schema_version.as_str())
        {
            return Err(format!(
                "unsupported schema_version {:?}; expected {DIRECTIONAL_PROFILE_REQUEST_SCHEMA}",
                self.schema_version
            ));
        }
        if self.direction.is_empty() {
            return Err("a directional profile needs a non-empty direction".into());
        }
        for (i, c) in self.direction.iter().enumerate() {
            if !c.component.is_finite() {
                return Err(format!("direction component {} is not finite", c.target));
            }
            if self.direction[..i].iter().any(|d| d.target == c.target) {
                return Err(format!("direction names coordinate {} twice", c.target));
            }
        }
        if self.direction.iter().all(|c| c.component == 0.0) {
            return Err("the direction is the zero vector".into());
        }
        if !(self.half_range.is_finite() && self.half_range > 0.0) {
            return Err("half_range must be positive and finite".into());
        }
        if self.points_per_side == 0 {
            return Err("points_per_side must be positive".into());
        }
        if !self.profile.bounds.is_empty() || !self.profile.extra_starts.is_empty() {
            return Err(
                "a directional profile cannot honour chart-coordinate bounds or extra starts: \
                 its nuisance coordinates are the complement of the direction, not model \
                 coordinates; declare none, or use a coordinate profile"
                    .into(),
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionalProfilePoint {
    /// Chart distance along the unit direction from the anchor.
    pub t: f64,
    pub status: PointStatus,
    /// The objective minimized over the orthogonal complement at this `t`.
    pub profiled_objective: Option<f64>,
    /// `profiled_objective(t) - profiled_objective(0)`; absent when either end failed.
    pub change_from_profile_at_zero: Option<f64>,
    /// Full chart coordinates of the nuisance optimum.
    pub chart_coordinates: Option<Vec<f64>>,
    pub gradient_max_norm: Option<f64>,
    pub failure: Option<String>,
    /// The blocks whose conditional-mode search stopped short in the evaluation behind
    /// `profiled_objective` (issue #283). Absent where every search converged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unconverged_blocks: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionalProfileDenominators {
    pub requested: usize,
    pub evaluated: usize,
    pub profile_not_converged: usize,
    pub profile_at_bound: usize,
    pub evaluation_failed: usize,
    /// Points whose value was read at a conditional-mode search that stopped short (issue
    /// #283), counted in their own status as well. Absent when zero.
    #[serde(default, skip_serializing_if = "mantra_types::omit::none")]
    pub unconverged_points: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionalProfile {
    pub schema_version: String,
    pub lineage: Lineage,
    pub coordinate_labels: Vec<String>,
    pub anchor_coordinates: Vec<f64>,
    /// The unit direction actually profiled, over every chart coordinate in label order.
    pub unit_direction: Vec<f64>,
    pub objective: String,
    pub nuisance_treatment: String,
    /// The objective at the anchor itself (all nuisance coordinates at the anchor).
    pub anchor_objective: Option<f64>,
    pub points: Vec<DirectionalProfilePoint>,
    pub denominators: DirectionalProfileDenominators,
    /// What the Laplace evaluations behind the anchor and the points said of their blocks' mode
    /// searches (issue #283). Absent where every search converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<mantra_information::BlockEvaluationReport>,
}

/// Orthonormal frame whose first column is the unit vector `u` (Householder reflection).
fn frame_with_first_column(u: &[f64]) -> Vec<Vec<f64>> {
    let n = u.len();
    // v = u + sign(u0) e0 avoids cancellation; H = I - 2 v v^T / v^T v maps e0 to -sign(u0) u.
    let sign = if u[0] >= 0.0 { 1.0 } else { -1.0 };
    let mut v = u.to_vec();
    v[0] += sign;
    let vv: f64 = v.iter().map(|x| x * x).sum();
    let mut q = vec![vec![0.0; n]; n]; // q[row][col]
    for (i, row) in q.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            *entry = if i == j { 1.0 } else { 0.0 } - 2.0 * v[i] * v[j] / vv;
        }
    }
    // First column is -sign(u0) u; flip it so the scanned coordinate increases along +u.
    for row in q.iter_mut() {
        row[0] *= -sign;
    }
    q
}

fn apply_frame(anchor: &[f64], q: &[Vec<f64>], z: &[f64]) -> Vec<f64> {
    anchor
        .iter()
        .enumerate()
        .map(|(i, a)| a + q[i].iter().zip(z).map(|(qij, zj)| qij * zj).sum::<f64>())
        .collect()
}

/// Profiles `ctx`'s objective along `request.direction`. The surface is any `SurfaceContext`, so the
/// production driver is exercised on analytic surfaces with closed-form profiles.
pub fn directional_profile_on(
    request: &DirectionalProfileRequest,
    ctx: &SurfaceContext<'_>,
    lineage: Lineage,
) -> Result<DirectionalProfile, String> {
    request.validate()?;
    let n = ctx.coordinates.len();
    let mut direction = vec![0.0; n];
    for c in &request.direction {
        let index = crate::run::coordinate_index(ctx, "the direction", &c.target)?;
        direction[index] = c.component;
    }
    let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    let unit: Vec<f64> = direction.iter().map(|x| x / norm).collect();
    let q = frame_with_first_column(&unit);

    let frame: Vec<ChartCoordinate> = std::iter::once("direction".to_string())
        .chain((1..n).map(|k| format!("complement_{k}")))
        .map(ChartCoordinate::unmodelled)
        .collect();
    let anchor = ctx.anchor.clone();
    let objective = |z: &[f64]| (ctx.objective)(&apply_frame(&anchor, &q, z));
    let natural = |z: &[f64]| (ctx.natural)(&apply_frame(&anchor, &q, z));
    let to_model = |z: &[f64]| apply_frame(&anchor, &q, z);
    let rotated = SurfaceContext {
        anchor_kind: ctx.anchor_kind.clone(),
        coordinates: frame,
        plan: None,
        natural_parameter_names: ctx.natural_parameter_names.clone(),
        anchor: vec![0.0; n],
        evaluand_description: ctx.evaluand_description.clone(),
        gradient_objective: ctx.gradient_objective.clone(),
        objective_name: ctx.objective_name.clone(),
        random_effect_treatment: ctx.random_effect_treatment.clone(),
        objective: &objective,
        // The memo is keyed in the model's chart, where `objective` evaluates.
        blocks: ctx.blocks.map(|blocks| crate::run::SurfaceBlocks {
            memo: blocks.memo,
            to_model: Some(&to_model),
        }),
        natural: &natural,
        gradient: None,
        metric: None,
        metric_description: String::new(),
    };

    let approximation = request.marginal_approximation.resolve();
    let adaptive = match approximation.kind() {
        ApproximationKind::Laplace => false,
        ApproximationKind::AdaptiveGaussHermite(_) => true,
        ApproximationKind::ExpectedCurvature => {
            return Err(crate::request::EXPECTED_CURVATURE_REFUSAL.into());
        }
    };
    let evaluand = if adaptive {
        EvaluandSpec {
            id: "nll".into(),
            kind: EvaluandKind::AdaptiveGaussHermiteObservedNll,
            metric: None,
            derived_metric: None,
            supplied: None,
        }
    } else {
        EvaluandSpec::laplace_nll("nll")
    };
    let inner = ExplorationRequest {
        schema_version: SURFACE_EXPLORATION_REQUEST_SCHEMA.into(),
        anchor: AnchorSpec::Model,
        axes: vec![AxisSpec {
            target: CoordinateTarget::parameter("direction"),
            range: Some(CoordinateRange::chart(
                -request.half_range,
                request.half_range,
            )),
        }],
        nuisance_treatment: NuisanceTreatment::Profiled {
            profile: request.profile.clone(),
        },
        evaluands: vec![evaluand],
        design: DesignSpec::TensorGrid {
            points_per_axis: 2 * request.points_per_side + 1,
            max_candidates: 2 * request.points_per_side + 1,
            frame: None,
        },
        summaries: Vec::new(),
        marginal_approximation: request.marginal_approximation,
    };
    let exploration = explore_surface_with(
        &inner,
        &rotated,
        lineage.clone(),
        &ExploreOptions::default(),
    )?;

    // The grid is symmetric with an odd number of points, so the centre is the point at grid index
    // `points_per_side`. It is found by index and snapped to exactly 0: `min + (max - min) * k / (n - 1)`
    // lands at ~1e-17 for many ranges, and matching `t == 0.0` would silently lose the reference.
    let centre = request.points_per_side;
    let zero = exploration
        .points
        .iter()
        .find(|p| p.grid_index.first() == Some(&centre))
        .and_then(|p| p.value);
    let mut denominators = DirectionalProfileDenominators {
        requested: exploration.points.len(),
        evaluated: 0,
        profile_not_converged: 0,
        profile_at_bound: 0,
        evaluation_failed: 0,
        unconverged_points: exploration.report.denominators.unconverged_points,
    };
    let points = exploration
        .points
        .iter()
        .map(|p| {
            match p.status {
                PointStatus::Evaluated => denominators.evaluated += 1,
                PointStatus::ProfileNotConverged => denominators.profile_not_converged += 1,
                PointStatus::ProfileAtBound => denominators.profile_at_bound += 1,
                PointStatus::EvaluationFailed => denominators.evaluation_failed += 1,
            }
            DirectionalProfilePoint {
                t: if p.grid_index.first() == Some(&centre) {
                    0.0
                } else {
                    p.axis_values[0]
                },
                status: p.status,
                profiled_objective: p.value,
                change_from_profile_at_zero: p.value.zip(zero).map(|(v, z)| v - z),
                // Map the rotated-frame optimum back to the model's chart coordinates.
                chart_coordinates: p.coordinates.as_ref().map(|z| apply_frame(&anchor, &q, z)),
                gradient_max_norm: p.gradient_max_norm,
                failure: p.failure.clone(),
                unconverged_blocks: p.unconverged_blocks.clone(),
            }
        })
        .collect();

    Ok(DirectionalProfile {
        schema_version: DIRECTIONAL_PROFILE_SCHEMA.into(),
        lineage,
        coordinate_labels: labels_of(&ctx.coordinates),
        anchor_coordinates: anchor.clone(),
        unit_direction: unit,
        objective: ctx.evaluand_description.clone(),
        nuisance_treatment: "profiled over the Euclidean orthogonal complement of the direction \
             in the model's chart coordinates"
            .into(),
        anchor_objective: exploration.report.anchor.value,
        points,
        denominators,
        block_evaluations: exploration.report.block_evaluations.clone(),
    })
}

/// Profiles the observed-data population objective of `plan` along `request.direction`, scoring each
/// point exactly as a coordinate exploration does (conditional modes re-solved at every point).
pub fn run_directional_profile(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &DirectionalProfileRequest,
    policy: &RuntimePolicy,
    lineage: Lineage,
) -> Result<DirectionalProfile, String> {
    request.validate()?;
    let approximation = request.marginal_approximation.resolve();
    let adaptive = match approximation.kind() {
        ApproximationKind::Laplace => false,
        ApproximationKind::AdaptiveGaussHermite(_) => true,
        ApproximationKind::ExpectedCurvature => {
            return Err(crate::request::EXPECTED_CURVATURE_REFUSAL.into());
        }
    };
    let context_request = ExplorationRequest {
        schema_version: SURFACE_EXPLORATION_REQUEST_SCHEMA.into(),
        anchor: AnchorSpec::Model,
        axes: vec![AxisSpec {
            target: request.direction[0].target.clone(),
            range: Some(CoordinateRange::chart(-1.0, 1.0)),
        }],
        nuisance_treatment: NuisanceTreatment::HeldAtAnchor,
        evaluands: vec![if adaptive {
            EvaluandSpec {
                id: "nll".into(),
                kind: EvaluandKind::AdaptiveGaussHermiteObservedNll,
                metric: None,
                derived_metric: None,
                supplied: None,
            }
        } else {
            EvaluandSpec::laplace_nll("nll")
        }],
        design: DesignSpec::TensorGrid {
            points_per_axis: 2,
            max_candidates: 2,
            frame: None,
        },
        summaries: Vec::new(),
        marginal_approximation: request.marginal_approximation,
    };
    context_request.validate()?;
    let model_hash = lineage.model_sha256.clone();
    with_surface_context(
        plan,
        population,
        &context_request,
        policy,
        &model_hash,
        |ctx| directional_profile_on(request, ctx, lineage),
    )
}
