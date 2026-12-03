//! Opt-in intrinsic curvature and varying-metric geodesic probes (issue #48).
//!
//! The metric is a *field* `theta -> G(theta)`: every evaluation rebuilds the declared
//! [`InformationKind`] at the perturbed chart coordinates. Nothing is regularized, clipped, or
//! dropped unless the request names a ridge, in which case the geometry reported is that of
//! `G + lambda I`. See `docs/curvature-geodesics.md` for the derivation and sign convention.

use std::cell::{Cell, RefCell};

use mantra_data::SegmentedPopulation;
use mantra_information::{information_totals, InformationKind, InformationMatrix};
use mantra_manifolds::{
    curvature_at, integrate_geodesic, sectional_curvature, GeodesicPath, GeodesicTermination,
    MetricTensor,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{Diagnostic, MantraError, Result, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{
    branch_at_coordinates, chart_parameter_values, model_at_chart_coordinates, symmetric_eigen,
    ClassedPrediction, EigenSystem, GeometryChart, GeometryModeCache, NamedValue, ParameterLoading,
    ProbeBranch,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SectionalPlaneRule {
    /// Each requested weak eigendirection paired with the strongest (best-resolved) eigendirection.
    WeakVsStrongest,
    /// Every unordered pair among the requested weak eigendirections.
    AllWeakPairs,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "policy", rename_all = "snake_case", deny_unknown_fields)]
pub enum MetricRegularization {
    /// No regularization: a non-SPD metric anywhere in the stencil or path is a reported failure.
    None,
    /// Geometry of `G + lambda I`, applied at every metric evaluation.
    Ridge { lambda: f64 },
}

impl MetricRegularization {
    fn ridge(self) -> f64 {
        match self {
            Self::None => 0.0,
            Self::Ridge { lambda } => lambda,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CurvatureRequest {
    /// Relative central-difference step for the metric field (scaled by `max(|x|, 1)` per
    /// coordinate); the primary curvature value uses this step.
    pub metric_derivative_step: f64,
    /// The comparison step is `metric_derivative_step / refinement_factor` (> 1).
    pub refinement_factor: f64,
    /// Relative disagreement between the two steps (or between `n` and `2n` geodesic steps) above
    /// which a value is flagged unstable rather than presented as evidence.
    pub stability_tolerance: f64,
    /// Absolute floor in the stability comparison, so curvature near zero is not judged relatively.
    pub stability_absolute_floor: f64,
    pub sectional_plane_rule: SectionalPlaneRule,
    /// Number of weak eigendirections (weakest first) used for sectional planes and geodesics.
    pub direction_count: usize,
    /// Metric length (affine time for unit-speed geodesics) of each geodesic branch; `None` skips
    /// geodesic probes.
    pub geodesic_information_distance: Option<f64>,
    pub geodesic_integration_steps: usize,
    pub max_path_samples: usize,
    pub regularization: MetricRegularization,
}

impl Default for CurvatureRequest {
    fn default() -> Self {
        Self {
            metric_derivative_step: 1e-3,
            refinement_factor: 2.0,
            stability_tolerance: 0.05,
            stability_absolute_floor: 1e-6,
            sectional_plane_rule: SectionalPlaneRule::WeakVsStrongest,
            direction_count: 1,
            geodesic_information_distance: Some(1.0),
            geodesic_integration_steps: 16,
            max_path_samples: 9,
            regularization: MetricRegularization::None,
        }
    }
}

impl CurvatureRequest {
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            (
                "curvature.metric_derivative_step",
                self.metric_derivative_step,
            ),
            ("curvature.stability_tolerance", self.stability_tolerance),
            (
                "curvature.stability_absolute_floor",
                self.stability_absolute_floor,
            ),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(MantraError::Validation(format!(
                    "{name} must be positive and finite"
                )));
            }
        }
        if !self.refinement_factor.is_finite() || self.refinement_factor <= 1.0 {
            return Err(MantraError::Validation(
                "curvature.refinement_factor must be finite and greater than 1".into(),
            ));
        }
        if self.direction_count == 0 {
            return Err(MantraError::Validation(
                "curvature.direction_count must be positive".into(),
            ));
        }
        if let Some(distance) = self.geodesic_information_distance {
            if !distance.is_finite() || distance <= 0.0 {
                return Err(MantraError::Validation(
                    "curvature.geodesic_information_distance must be positive and finite".into(),
                ));
            }
        }
        if self.geodesic_integration_steps == 0 || self.max_path_samples < 2 {
            return Err(MantraError::Validation(
                "curvature.geodesic_integration_steps must be positive and max_path_samples >= 2"
                    .into(),
            ));
        }
        if let MetricRegularization::Ridge { lambda } = self.regularization {
            if !lambda.is_finite() || lambda <= 0.0 {
                return Err(MantraError::Validation(
                    "curvature ridge lambda must be positive and finite".into(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricEvaluationCounts {
    pub requested: usize,
    pub evaluated: usize,
    pub failed: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricFailureEvidence {
    pub coordinates: Vec<f64>,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricFieldProvenance {
    pub information_kind: InformationKind,
    pub chart: String,
    pub parameters: Vec<String>,
    pub evaluation_coordinates: Vec<NamedValue>,
    pub expectation: String,
    pub random_effect_treatment: String,
    pub observation_model: String,
    pub censoring_treatment: String,
    pub missing_treatment: String,
    /// Damping the information layer itself applied at the anchor (issue #155), not a ridge.
    pub information_layer_regularization: f64,
    /// The only regularization the geometry applied (default `none`).
    pub regularization: MetricRegularization,
    pub metric_field: String,
    pub metric_evaluations: MetricEvaluationCounts,
    pub max_relative_asymmetry: f64,
    pub first_failure: Option<MetricFailureEvidence>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SectionalCurvatureEntry {
    pub rule: SectionalPlaneRule,
    pub direction_indices: [usize; 2],
    pub eigenvalues: [f64; 2],
    pub loadings: [Vec<ParameterLoading>; 2],
    pub status: Status,
    pub value: Option<f64>,
    pub refined_value: Option<f64>,
    pub relative_delta: Option<f64>,
    pub stable: Option<bool>,
    /// `<u,u><v,v> - <u,v>^2` in the declared metric at the anchor.
    pub denominator: Option<f64>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CurvatureReport {
    pub status: Status,
    pub diagnostics: Vec<Diagnostic>,
    pub dimension: usize,
    pub sign_convention: String,
    /// Relative per-coordinate steps `h` and `h / refinement_factor`, and the actual absolute steps.
    pub metric_derivative_step: f64,
    pub refined_metric_derivative_step: f64,
    pub coordinate_steps: Vec<f64>,
    pub scalar_curvature: Option<f64>,
    pub refined_scalar_curvature: Option<f64>,
    pub scalar_relative_delta: Option<f64>,
    pub scalar_stable: Option<bool>,
    pub plane_selection_rule: SectionalPlaneRule,
    pub sectional: Vec<SectionalCurvatureEntry>,
    /// Max |R^l_ijk + R^l_jik| and first-Bianchi residual of the computed tensor.
    pub antisymmetry_residual: Option<f64>,
    pub bianchi_residual: Option<f64>,
    pub metric_evaluations: MetricEvaluationCounts,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeodesicPathPoint {
    pub time: f64,
    pub coordinates: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeodesicTerminationReport {
    /// `completed`, `metric_failure`, or `non_finite_state`.
    pub reason: String,
    pub time: Option<f64>,
    pub coordinates: Option<Vec<f64>>,
    pub message: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeodesicRefinement {
    pub integration_steps: usize,
    pub endpoint: Vec<f64>,
    /// `|| endpoint(2n) - endpoint(n) ||_G0 / requested metric length`.
    pub relative_endpoint_delta: Option<f64>,
    pub stable: bool,
    pub termination: GeodesicTerminationReport,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeodesicBranch {
    pub sign: i8,
    pub status: Status,
    pub initial_coordinates: Vec<f64>,
    /// Metric-normalized initial tangent in chart coordinates (`G(v,v) = 1`), signed.
    pub initial_tangent: Vec<f64>,
    /// Derivative of the natural-scale parameter values along the initial tangent.
    pub natural_scale_tangent: Vec<NamedValue>,
    /// Why `natural_scale_tangent` is empty, where its computation failed (issue #363): an
    /// unavailable tangent, never a zero one. Absent where it was computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub natural_scale_tangent_failure: Option<String>,
    /// The natural-scale parameter values at `initial_coordinates` (issue #363): where the
    /// natural-scale tangent sits. Absent in a report written before the field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initial_natural_values: Vec<NamedValue>,
    pub requested_affine_time: f64,
    pub achieved_affine_time: f64,
    pub requested_metric_length: f64,
    pub achieved_metric_length: f64,
    pub endpoint: Vec<f64>,
    pub path: Vec<GeodesicPathPoint>,
    pub max_norm_drift: f64,
    pub min_metric_eigenvalue: f64,
    pub integration_method: String,
    pub integration_steps: usize,
    pub steps_completed: usize,
    pub metric_derivative_step: f64,
    pub refinement: Option<GeodesicRefinement>,
    pub termination: GeodesicTerminationReport,
    pub endpoint_evaluation: Option<ProbeBranch>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeodesicProbe {
    pub direction_index: usize,
    /// Eigenvalue of the declared (possibly regularized) metric at the anchor.
    pub eigenvalue: f64,
    pub normalization: String,
    pub branches: Vec<GeodesicBranch>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeodesicProbesReport {
    pub status: Status,
    pub diagnostics: Vec<Diagnostic>,
    pub requested_information_distance: f64,
    pub attempted_branches: usize,
    pub completed_branches: usize,
    pub failed_branches: usize,
    pub probes: Vec<GeodesicProbe>,
    pub metric_evaluations: MetricEvaluationCounts,
}

/// Everything the curvature/geodesic layer adds to a [`super::GeometryReport`].
#[derive(Debug)]
pub(crate) struct CurvatureOutput {
    pub provenance: MetricFieldProvenance,
    pub curvature: CurvatureReport,
    pub geodesics: Option<GeodesicProbesReport>,
}

/// Information kinds whose operator is a symmetric tensor field (a candidate Riemannian metric).
/// Observed Hessians away from a stationary point do not transform as a metric because of the score
/// term, and are rejected rather than reported as intrinsic curvature.
pub(crate) fn tensorial_metric_support(kind: InformationKind) -> std::result::Result<(), String> {
    use InformationKind::*;
    match kind {
        PopulationObservedHessian
        | PopulationConditionalNllObservedHessian
        | PopulationLaplaceNllObservedHessian
        | PopulationAgqNllObservedHessian { .. }
        | PopulationMixtureAgqNllObservedHessian { .. }
        | PopulationMixtureLaplaceNllObservedHessian => Err(format!(
            "{kind:?} is an observed negative Hessian: away from a stationary point it does not \
             transform as a metric tensor (score term), so intrinsic curvature/geodesics are \
             rejected; a chart-local observed-curvature diagnostic would need a separately named, \
             validated opt-in"
        )),
        MonteCarloExpectedFim => Err(format!(
            "{kind:?} is rejected for curvature/geodesics: a fixed-seed (common random numbers) \
             Monte Carlo metric is smooth under derivative-step refinement but its curvature does \
             not converge with replicates or agree across seeds (validation/curvature_geometry \
             replicate sweep), so step-stability is not evidence that it is the curvature of the \
             expected information; use the deterministic expected-information kinds"
        )),
        _ => Ok(()),
    }
}

struct MetricProvider<'a> {
    kind: InformationKind,
    chart: GeometryChart,
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    fd_step: f64,
    ridge: f64,
    requested: Cell<usize>,
    failed: Cell<usize>,
    max_asymmetry: Cell<f64>,
    first_failure: RefCell<Option<MetricFailureEvidence>>,
}

impl MetricProvider<'_> {
    fn counts(&self) -> MetricEvaluationCounts {
        MetricEvaluationCounts {
            requested: self.requested.get(),
            evaluated: self.requested.get() - self.failed.get(),
            failed: self.failed.get(),
        }
    }

    fn since(&self, before: &MetricEvaluationCounts) -> MetricEvaluationCounts {
        let now = self.counts();
        MetricEvaluationCounts {
            requested: now.requested - before.requested,
            evaluated: now.evaluated - before.evaluated,
            failed: now.failed - before.failed,
        }
    }

    fn metric_at(&self, x: &[f64]) -> Result<MetricTensor> {
        self.requested.set(self.requested.get() + 1);
        let result = self.build(x);
        if let Err(error) = &result {
            self.failed.set(self.failed.get() + 1);
            let mut first = self.first_failure.borrow_mut();
            if first.is_none() {
                *first = Some(MetricFailureEvidence {
                    coordinates: x.to_vec(),
                    message: error.to_string(),
                });
            }
        }
        result
    }

    #[allow(clippy::needless_range_loop)]
    fn build(&self, x: &[f64]) -> Result<MetricTensor> {
        let updated = model_at_chart_coordinates(self.chart, self.model, x)?;
        let decomposition = information_totals(
            self.kind,
            &updated,
            self.population,
            self.policy,
            self.fd_step,
        )?;
        if !decomposition.failed_subjects.is_empty() {
            return Err(MantraError::Numerical(format!(
                "{} subject(s) failed numerical evaluation inside the metric field; a partial \
                 metric is never used",
                decomposition.failed_subjects.len()
            )));
        }
        let mut values = decomposition.information.values;
        let n = values.len();
        let scale = values
            .iter()
            .flatten()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let mut asym = 0.0_f64;
        for i in 0..n {
            for j in 0..i {
                asym = asym.max((values[i][j] - values[j][i]).abs() / scale);
            }
        }
        self.max_asymmetry.set(self.max_asymmetry.get().max(asym));
        if asym > 1e-6 {
            return Err(MantraError::Numerical(format!(
                "metric field is not symmetric (relative asymmetry {asym:.3e})"
            )));
        }
        for i in 0..n {
            for j in 0..i {
                let mean = 0.5 * (values[i][j] + values[j][i]);
                values[i][j] = mean;
                values[j][i] = mean;
            }
            values[i][i] += self.ridge;
        }
        match MetricTensor::new(values.clone()) {
            Ok(metric) => Ok(metric),
            Err(error) => {
                let min_eigenvalue = symmetric_eigen(&values)
                    .map(|e| e.values.iter().copied().fold(f64::INFINITY, f64::min));
                Err(MantraError::Numerical(match min_eigenvalue {
                    Ok(min) => format!("{error}; minimum eigenvalue {min:.6e}"),
                    Err(_) => error.to_string(),
                }))
            }
        }
    }
}

fn relative_delta(a: f64, b: f64, floor: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(floor)
}

fn termination_report(termination: &GeodesicTermination) -> GeodesicTerminationReport {
    match termination {
        GeodesicTermination::Completed => GeodesicTerminationReport {
            reason: "completed".into(),
            time: None,
            coordinates: None,
            message: None,
        },
        GeodesicTermination::MetricFailure {
            time,
            coordinates,
            message,
        } => GeodesicTerminationReport {
            reason: "metric_failure".into(),
            time: Some(*time),
            coordinates: Some(coordinates.clone()),
            message: Some(message.clone()),
        },
        GeodesicTermination::NonFiniteState { time } => GeodesicTerminationReport {
            reason: "non_finite_state".into(),
            time: Some(*time),
            coordinates: None,
            message: None,
        },
    }
}

fn loadings(labels: &[String], vector: &[f64]) -> Vec<ParameterLoading> {
    labels
        .iter()
        .zip(vector)
        .map(|(parameter, loading)| ParameterLoading {
            parameter: parameter.clone(),
            loading: *loading,
            squared_loading: loading * loading,
        })
        .collect()
}

fn natural_scale_tangent(
    chart: GeometryChart,
    model: &ExecutableModelPlan,
    labels: &[String],
    coordinates: &[f64],
    tangent: &[f64],
) -> Result<Vec<NamedValue>> {
    let eps = 1e-6;
    let shifted = |sign: f64| -> Result<Vec<NamedValue>> {
        let x: Vec<f64> = coordinates
            .iter()
            .zip(tangent)
            .map(|(c, v)| c + sign * eps * v)
            .collect();
        let updated = model_at_chart_coordinates(chart, model, &x)?;
        Ok(chart_parameter_values(chart, &updated, labels))
    };
    let plus = shifted(1.0)?;
    let minus = shifted(-1.0)?;
    Ok(plus
        .into_iter()
        .zip(minus)
        .map(|(p, m)| NamedValue {
            parameter: p.parameter,
            value: (p.value - m.value) / (2.0 * eps),
        })
        .collect())
}

fn diag(code: &str, status: Status, message: String) -> Diagnostic {
    Diagnostic {
        code: code.into(),
        status,
        message,
        context: Default::default(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_curvature(
    request: &CurvatureRequest,
    kind: InformationKind,
    chart: GeometryChart,
    information: &InformationMatrix,
    eigensystem: &EigenSystem,
    anchor: &[f64],
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    fd_step: f64,
    baseline_predictions: &[ClassedPrediction],
    baseline_objective: f64,
    mode_cache: &mut GeometryModeCache,
) -> Result<CurvatureOutput> {
    request.validate()?;
    let n = anchor.len();
    let provider = MetricProvider {
        kind,
        chart,
        model,
        population,
        policy,
        fd_step,
        ridge: request.regularization.ridge(),
        requested: Cell::new(0),
        failed: Cell::new(0),
        max_asymmetry: Cell::new(0.0),
        first_failure: RefCell::new(None),
    };
    let field = |x: &[f64]| provider.metric_at(x);
    let labels = &information.parameters;
    let mut curvature_diagnostics = Vec::new();

    // Anchor eligibility: the metric must be SPD *as declared* before anything is differentiated.
    let before = provider.counts();
    let anchor_metric = field(anchor);
    let mut report = CurvatureReport {
        status: Status::Ok,
        diagnostics: Vec::new(),
        dimension: n,
        sign_convention: "R^l_{ijk} = d_i Gamma^l_{jk} - d_j Gamma^l_{ik} + Gamma^m_{jk} \
                          Gamma^l_{im} - Gamma^m_{ik} Gamma^l_{jm}; K(u,v) = <R(u,v)v,u> / \
                          (<u,u><v,v> - <u,v>^2); unit sphere K = +1"
            .into(),
        metric_derivative_step: request.metric_derivative_step,
        refined_metric_derivative_step: request.metric_derivative_step / request.refinement_factor,
        coordinate_steps: Vec::new(),
        scalar_curvature: None,
        refined_scalar_curvature: None,
        scalar_relative_delta: None,
        scalar_stable: None,
        plane_selection_rule: request.sectional_plane_rule,
        sectional: Vec::new(),
        antisymmetry_residual: None,
        bianchi_residual: None,
        metric_evaluations: provider.counts(),
    };

    let eigenvalue_shift = request.regularization.ridge();
    let total = eigensystem.values.len();
    let weak_count = request.direction_count.min(total);
    // Weakest first (the eigensystem is sorted descending).
    let weak_indices: Vec<usize> = (total - weak_count..total).rev().collect();

    let mut geodesics = None;
    match anchor_metric {
        Err(error) => {
            report.status = Status::Failed;
            curvature_diagnostics.push(diag(
                "metric_not_positive_definite_at_anchor",
                Status::Failed,
                format!(
                    "the declared metric is not symmetric positive definite at the anchor, so \
                     intrinsic curvature and geodesics are not computable: {error}"
                ),
            ));
            report.metric_evaluations = provider.since(&before);
            if request.geodesic_information_distance.is_some() {
                geodesics = Some(GeodesicProbesReport {
                    status: Status::Failed,
                    diagnostics: vec![diag(
                        "geodesics_not_computable",
                        Status::Failed,
                        "anchor metric is not SPD; no geodesic branch was integrated".into(),
                    )],
                    requested_information_distance: request
                        .geodesic_information_distance
                        .unwrap_or_default(),
                    attempted_branches: 2 * weak_indices.len(),
                    completed_branches: 0,
                    failed_branches: 2 * weak_indices.len(),
                    probes: Vec::new(),
                    metric_evaluations: provider.since(&before),
                });
            }
        }
        Ok(anchor_metric) => {
            // ---- curvature ----
            let curvature_before = provider.counts();
            let coarse = if n == 1 {
                None
            } else {
                Some(curvature_at(anchor, request.metric_derivative_step, &field))
            };
            let fine = if n == 1 {
                None
            } else {
                Some(curvature_at(
                    anchor,
                    request.metric_derivative_step / request.refinement_factor,
                    &field,
                ))
            };
            if n == 1 {
                report.scalar_curvature = Some(0.0);
                report.refined_scalar_curvature = Some(0.0);
                report.scalar_relative_delta = Some(0.0);
                report.scalar_stable = Some(true);
                report.antisymmetry_residual = Some(0.0);
                report.bianchi_residual = Some(0.0);
                curvature_diagnostics.push(diag(
                    "dimension_one_intrinsic_curvature_zero",
                    Status::Ok,
                    "a one-dimensional metric has zero intrinsic curvature and no sectional \
                     planes (its Levi-Civita connection may still be nonzero in this chart)"
                        .into(),
                ));
            } else {
                match (coarse.unwrap(), fine.unwrap()) {
                    (Ok(coarse), Ok(fine)) => {
                        report.coordinate_steps = coarse.coordinate_steps.clone();
                        let delta = relative_delta(
                            coarse.scalar,
                            fine.scalar,
                            request.stability_absolute_floor,
                        );
                        let stable = delta <= request.stability_tolerance;
                        report.scalar_curvature = Some(coarse.scalar);
                        report.refined_scalar_curvature = Some(fine.scalar);
                        report.scalar_relative_delta = Some(delta);
                        report.scalar_stable = Some(stable);
                        report.antisymmetry_residual = Some(coarse.antisymmetry_residual);
                        report.bianchi_residual = Some(coarse.bianchi_residual);
                        if !stable {
                            report.status = Status::Warning;
                            curvature_diagnostics.push(diag(
                                "curvature_step_refinement_disagreement",
                                Status::Warning,
                                format!(
                                    "scalar curvature changed by {delta:.3e} (relative) between \
                                     steps h and h/{}; the value is not stable evidence",
                                    request.refinement_factor
                                ),
                            ));
                        }
                        // sectional planes
                        let mut planes: Vec<[usize; 2]> = Vec::new();
                        match request.sectional_plane_rule {
                            SectionalPlaneRule::WeakVsStrongest => {
                                for &w in &weak_indices {
                                    if w != 0 {
                                        planes.push([w, 0]);
                                    }
                                }
                            }
                            SectionalPlaneRule::AllWeakPairs => {
                                for (a, &i) in weak_indices.iter().enumerate() {
                                    for &j in &weak_indices[a + 1..] {
                                        planes.push([i, j]);
                                    }
                                }
                            }
                        }
                        for [i, j] in planes {
                            let u = &eigensystem.vectors[i];
                            let v = &eigensystem.vectors[j];
                            let entry_values = (
                                sectional_curvature(&coarse, u, v),
                                sectional_curvature(&fine, u, v),
                            );
                            let mut entry = SectionalCurvatureEntry {
                                rule: request.sectional_plane_rule,
                                direction_indices: [i, j],
                                eigenvalues: [
                                    eigensystem.values[i] + eigenvalue_shift,
                                    eigensystem.values[j] + eigenvalue_shift,
                                ],
                                loadings: [loadings(labels, u), loadings(labels, v)],
                                status: Status::Ok,
                                value: None,
                                refined_value: None,
                                relative_delta: None,
                                stable: None,
                                denominator: None,
                                error: None,
                            };
                            match entry_values {
                                (Ok(a), Ok(b)) => {
                                    let d = relative_delta(
                                        a.value,
                                        b.value,
                                        request.stability_absolute_floor,
                                    );
                                    let stable = d <= request.stability_tolerance;
                                    entry.value = Some(a.value);
                                    entry.refined_value = Some(b.value);
                                    entry.relative_delta = Some(d);
                                    entry.stable = Some(stable);
                                    entry.denominator = Some(a.denominator);
                                    if !stable {
                                        entry.status = Status::Warning;
                                        report.status = report.status.max_warning();
                                    }
                                }
                                (Err(error), _) | (_, Err(error)) => {
                                    entry.status = Status::Failed;
                                    entry.error = Some(error.to_string());
                                    report.status = Status::Failed;
                                }
                            }
                            report.sectional.push(entry);
                        }
                    }
                    (Err(error), _) | (_, Err(error)) => {
                        report.status = Status::Failed;
                        let first = provider.first_failure.borrow().clone();
                        curvature_diagnostics.push(diag(
                            "metric_evaluation_failed_in_curvature_stencil",
                            Status::Failed,
                            format!(
                                "the derivative stencil left the region where the declared metric \
                                 is computable and SPD: {error}{}",
                                first
                                    .map(|f| format!(" (first failure at {:?})", f.coordinates))
                                    .unwrap_or_default()
                            ),
                        ));
                    }
                }
            }
            report.metric_evaluations = provider.since(&curvature_before);

            // ---- geodesics ----
            if let Some(distance) = request.geodesic_information_distance {
                let geodesic_before = provider.counts();
                let mut probes = Vec::new();
                let (mut attempted, mut completed, mut failed) = (0usize, 0usize, 0usize);
                let mut geodesic_diagnostics = Vec::new();
                let mut section_status = Status::Ok;
                for &index in &weak_indices {
                    let raw = &eigensystem.vectors[index];
                    let norm2: f64 = (0..n)
                        .map(|a| {
                            (0..n)
                                .map(|b| anchor_metric.values()[a][b] * raw[a] * raw[b])
                                .sum::<f64>()
                        })
                        .sum();
                    let unit: Vec<f64> = raw.iter().map(|x| x / norm2.sqrt()).collect();
                    let mut branches = Vec::new();
                    for sign in [-1i8, 1] {
                        attempted += 1;
                        let tangent: Vec<f64> = unit.iter().map(|x| f64::from(sign) * x).collect();
                        let branch = geodesic_branch(
                            request,
                            distance,
                            sign,
                            anchor,
                            &tangent,
                            &anchor_metric,
                            &field,
                            chart,
                            model,
                            labels,
                            population,
                            policy,
                            fd_step,
                            baseline_predictions,
                            baseline_objective,
                            mode_cache,
                        );
                        let healthy = branch.status != Status::Failed;
                        if healthy {
                            completed += 1;
                        } else {
                            failed += 1;
                        }
                        if branch.status == Status::Failed {
                            section_status = Status::Failed;
                        } else if branch.status == Status::Warning
                            && section_status != Status::Failed
                        {
                            section_status = Status::Warning;
                        }
                        branches.push(branch);
                    }
                    probes.push(GeodesicProbe {
                        direction_index: index,
                        eigenvalue: eigensystem.values[index] + eigenvalue_shift,
                        normalization: "G(v,v) = 1 at the anchor metric".into(),
                        branches,
                    });
                }
                if failed > 0 {
                    geodesic_diagnostics.push(diag(
                        "geodesic_branch_failed",
                        Status::Failed,
                        format!(
                            "{failed} of {attempted} geodesic branch(es) terminated before the \
                             requested length (metric failure/domain exit); they remain in the \
                             report with their termination reason"
                        ),
                    ));
                }
                geodesics = Some(GeodesicProbesReport {
                    status: section_status,
                    diagnostics: geodesic_diagnostics,
                    requested_information_distance: distance,
                    attempted_branches: attempted,
                    completed_branches: completed,
                    failed_branches: failed,
                    probes,
                    metric_evaluations: provider.since(&geodesic_before),
                });
            }
        }
    }
    report.diagnostics = curvature_diagnostics;
    let provenance = MetricFieldProvenance {
        information_kind: kind,
        chart: information.chart.clone(),
        parameters: information.parameters.clone(),
        evaluation_coordinates: information
            .parameters
            .iter()
            .zip(anchor)
            .map(|(parameter, value)| NamedValue {
                parameter: parameter.clone(),
                value: *value,
            })
            .collect(),
        expectation: information.expectation.clone(),
        random_effect_treatment: information.random_effect_treatment.clone(),
        observation_model: information.observation_model.clone(),
        censoring_treatment: information.censoring_treatment.clone(),
        missing_treatment: information.missing_treatment.clone(),
        information_layer_regularization: information.regularization,
        regularization: request.regularization,
        metric_field: "theta -> information_decomposition(information_kind) rebuilt at the \
                       perturbed chart coordinates (never the frozen anchor matrix)"
            .into(),
        metric_evaluations: provider.counts(),
        max_relative_asymmetry: provider.max_asymmetry.get(),
        first_failure: provider.first_failure.borrow().clone(),
    };
    Ok(CurvatureOutput {
        provenance,
        curvature: report,
        geodesics,
    })
}

trait StatusExt {
    fn max_warning(self) -> Status;
}

impl StatusExt for Status {
    /// Raises `Ok` to `Warning`, leaves every stronger status alone.
    fn max_warning(self) -> Status {
        if self == Status::Ok {
            Status::Warning
        } else {
            self
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn geodesic_branch<F>(
    request: &CurvatureRequest,
    distance: f64,
    sign: i8,
    anchor: &[f64],
    tangent: &[f64],
    anchor_metric: &MetricTensor,
    field: &F,
    chart: GeometryChart,
    model: &ExecutableModelPlan,
    labels: &[String],
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    fd_step: f64,
    baseline_predictions: &[ClassedPrediction],
    baseline_objective: f64,
    mode_cache: &mut GeometryModeCache,
) -> GeodesicBranch
where
    F: Fn(&[f64]) -> Result<MetricTensor>,
{
    let n = anchor.len();
    let run = |steps: usize| -> Result<GeodesicPath> {
        integrate_geodesic(
            anchor,
            tangent,
            distance,
            steps,
            request.metric_derivative_step,
            request.max_path_samples,
            field,
        )
    };
    let (natural, natural_failure) =
        match natural_scale_tangent(chart, model, labels, anchor, tangent) {
            Ok(values) => (values, None),
            Err(error) => (Vec::new(), Some(error.to_string())),
        };
    let natural_base = model_at_chart_coordinates(chart, model, anchor)
        .map(|at| chart_parameter_values(chart, &at, labels))
        .unwrap_or_default();
    let base = run(request.geodesic_integration_steps);
    let path = match base {
        Ok(path) => path,
        Err(error) => {
            return GeodesicBranch {
                sign,
                status: Status::Failed,
                initial_coordinates: anchor.to_vec(),
                initial_tangent: tangent.to_vec(),
                natural_scale_tangent: natural,
                natural_scale_tangent_failure: natural_failure,
                initial_natural_values: natural_base,
                requested_affine_time: distance,
                achieved_affine_time: 0.0,
                requested_metric_length: distance,
                achieved_metric_length: 0.0,
                endpoint: anchor.to_vec(),
                path: Vec::new(),
                max_norm_drift: 0.0,
                min_metric_eigenvalue: f64::NAN,
                integration_method: "rk4_fixed_step".into(),
                integration_steps: request.geodesic_integration_steps,
                steps_completed: 0,
                metric_derivative_step: request.metric_derivative_step,
                refinement: None,
                termination: GeodesicTerminationReport {
                    reason: "metric_failure".into(),
                    time: Some(0.0),
                    coordinates: Some(anchor.to_vec()),
                    message: Some(error.to_string()),
                },
                endpoint_evaluation: None,
            };
        }
    };
    let mut status = if path.termination == GeodesicTermination::Completed {
        Status::Ok
    } else {
        Status::Failed
    };
    // 2n refinement: a path that cannot be reproduced at twice the resolution is not evidence.
    let refinement = match run(2 * request.geodesic_integration_steps) {
        Ok(fine) => {
            let completed = fine.termination == GeodesicTermination::Completed;
            let delta =
                (completed && path.termination == GeodesicTermination::Completed).then(|| {
                    let diff: Vec<f64> = fine
                        .endpoint
                        .iter()
                        .zip(&path.endpoint)
                        .map(|(a, b)| a - b)
                        .collect();
                    let norm2: f64 = (0..n)
                        .map(|a| {
                            (0..n)
                                .map(|b| anchor_metric.values()[a][b] * diff[a] * diff[b])
                                .sum::<f64>()
                        })
                        .sum();
                    norm2.max(0.0).sqrt() / distance
                });
            let stable = delta.is_some_and(|d| d <= request.stability_tolerance);
            if !stable && status == Status::Ok {
                status = Status::Warning;
            }
            Some(GeodesicRefinement {
                integration_steps: 2 * request.geodesic_integration_steps,
                endpoint: fine.endpoint.clone(),
                relative_endpoint_delta: delta,
                stable,
                termination: termination_report(&fine.termination),
            })
        }
        Err(_) => {
            if status == Status::Ok {
                status = Status::Warning;
            }
            None
        }
    };
    let chart_delta: Vec<f64> = path
        .endpoint
        .iter()
        .zip(anchor)
        .map(|(e, a)| e - a)
        .collect();
    let endpoint_evaluation = (path.steps_completed > 0).then(|| {
        branch_at_coordinates(
            sign,
            chart_delta,
            &path.endpoint,
            baseline_predictions,
            baseline_objective,
            model,
            population,
            policy,
            // An adaptive kind never reaches the geodesic layer (`tensorial_metric_support`
            // rejects it by name), so the endpoint is always scored by the Laplace objective.
            mantra_model::MarginalApproximation::LaplaceContinuous,
            fd_step,
            chart,
            labels,
            mode_cache,
        )
    });
    if endpoint_evaluation
        .as_ref()
        .is_some_and(|e| e.status == Status::Failed)
    {
        status = Status::Failed;
    }
    GeodesicBranch {
        sign,
        status,
        initial_coordinates: anchor.to_vec(),
        initial_tangent: tangent.to_vec(),
        natural_scale_tangent: natural,
        natural_scale_tangent_failure: natural_failure,
        initial_natural_values: natural_base,
        requested_affine_time: distance,
        achieved_affine_time: path.achieved_time,
        requested_metric_length: distance,
        // Unit-speed geodesic: metric length equals affine time.
        achieved_metric_length: path.achieved_time,
        endpoint: path.endpoint.clone(),
        path: path
            .samples
            .iter()
            .map(|s| GeodesicPathPoint {
                time: s.time,
                coordinates: s.coordinates.clone(),
            })
            .collect(),
        max_norm_drift: path.max_norm_drift,
        min_metric_eigenvalue: path.min_metric_eigenvalue,
        integration_method: "rk4_fixed_step".into(),
        integration_steps: request.geodesic_integration_steps,
        steps_completed: path.steps_completed,
        metric_derivative_step: request.metric_derivative_step,
        refinement,
        termination: termination_report(&path.termination),
        endpoint_evaluation,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{analyze_geometry, GeometryRequest};
    use super::*;
    use mantra_data::load_event_document;
    use mantra_model::ModelPackage;

    fn package() -> ModelPackage {
        serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
    }

    fn population() -> SegmentedPopulation {
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        mantra_data::compile_event_document(&loaded.document).unwrap()
    }

    fn request(kind: InformationKind) -> GeometryRequest {
        GeometryRequest {
            information_kind: kind,
            weak_direction_count: 2,
            curvature: Some(CurvatureRequest {
                direction_count: 2,
                geodesic_information_distance: Some(0.5),
                geodesic_integration_steps: 8,
                max_path_samples: 5,
                ..CurvatureRequest::default()
            }),
            ..GeometryRequest::default()
        }
    }

    #[test]
    fn oral_baseline_reports_stable_small_curvature_with_full_provenance() {
        let report = analyze_geometry(
            &package(),
            &population(),
            &RuntimePolicy::default(),
            &request(InformationKind::IndividualExpectedFimAtEtaZero),
        )
        .unwrap();
        let curvature = report.curvature.as_ref().unwrap();
        assert_eq!(curvature.scalar_stable, Some(true));
        assert!(curvature.scalar_curvature.unwrap().abs() < 0.1);
        assert!(curvature.antisymmetry_residual.unwrap() < 1e-6);
        let provenance = report.metric_field_provenance.as_ref().unwrap();
        assert_eq!(provenance.regularization, MetricRegularization::None);
        assert_eq!(provenance.metric_evaluations.failed, 0);
        assert!(provenance.metric_evaluations.requested > 1, "frozen metric");
        let geodesics = report.geodesic_probes.as_ref().unwrap();
        assert_eq!(geodesics.attempted_branches, 4);
        assert_eq!(geodesics.completed_branches, 4);
        for branch in geodesics.probes.iter().flat_map(|p| &p.branches) {
            assert_eq!(branch.termination.reason, "completed");
            assert!(branch.max_norm_drift < 1e-4);
            // metric-normalized: G(v,v) = 1 at the anchor
            assert!(branch.refinement.as_ref().unwrap().stable);
            assert!(branch.endpoint_evaluation.is_some());
            // The natural-scale tangent sits at the natural values of the base point (issue
            // #363): on this log chart, exp of each coordinate, and the tangent's image is that
            // value times the chart component to the central difference's accuracy.
            assert!(branch.natural_scale_tangent_failure.is_none());
            assert_eq!(branch.initial_natural_values.len(), 3);
            for ((natural, slope), (coordinate, component)) in branch
                .initial_natural_values
                .iter()
                .zip(&branch.natural_scale_tangent)
                .zip(
                    branch
                        .initial_coordinates
                        .iter()
                        .zip(&branch.initial_tangent),
                )
            {
                assert_eq!(natural.parameter, slope.parameter);
                assert!(
                    (natural.value - mantra_types::math::exp(*coordinate)).abs()
                        < 1e-12 * natural.value
                );
                assert!(
                    (slope.value - natural.value * component).abs() < 1e-8 * natural.value,
                    "{slope:?}"
                );
            }
            let written = serde_json::to_value(branch).unwrap();
            assert!(written.get("natural_scale_tangent_failure").is_none());
            assert!(written.get("initial_natural_values").is_some());
        }
    }

    #[test]
    fn observed_hessian_kinds_are_rejected_not_reported_as_intrinsic() {
        // The two full-theta Laplace Hessians run on the theta chart (issue #258) and so reach
        // this rejection instead of the old chart/parameter-count guard.
        for kind in [
            InformationKind::PopulationObservedHessian,
            InformationKind::PopulationConditionalNllObservedHessian,
            InformationKind::PopulationLaplaceNllObservedHessian,
        ] {
            let report = analyze_geometry(
                &package(),
                &population(),
                &RuntimePolicy::default(),
                &request(kind),
            )
            .unwrap();
            // `Unsupported` only overrides an `Ok`/`Warning` status: the exact Laplace Hessians
            // are indefinite away from an optimum (status `Failed`), and a failure is not masked.
            if kind == InformationKind::PopulationObservedHessian {
                assert_eq!(report.status, Status::Unsupported, "{kind:?}");
            } else {
                assert!(
                    matches!(report.status, Status::Unsupported | Status::Failed),
                    "{kind:?}: {:?}",
                    report.status
                );
            }
            assert!(
                report.curvature.is_none() && report.geodesic_probes.is_none(),
                "{kind:?}"
            );
            assert!(
                report
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "curvature_unsupported_for_information_kind"),
                "{kind:?}"
            );
        }
    }

    #[test]
    fn rank_deficient_opg_fails_explicitly_without_regularizing() {
        // One-subject score outer product has rank <= 1 < p.
        let mut one = population();
        one.subjects.truncate(1);
        let report = analyze_geometry(
            &package(),
            &one,
            &RuntimePolicy::default(),
            &request(InformationKind::SubjectScoreOuterProduct),
        )
        .unwrap();
        let curvature = report.curvature.as_ref().unwrap();
        assert_eq!(curvature.status, Status::Failed);
        assert!(curvature.scalar_curvature.is_none());
        assert!(curvature
            .diagnostics
            .iter()
            .any(|d| d.code == "metric_not_positive_definite_at_anchor"));
        let geodesics = report.geodesic_probes.as_ref().unwrap();
        assert_eq!(geodesics.failed_branches, geodesics.attempted_branches);
        assert!(geodesics.attempted_branches > 0);
        // No branch was integrated from an anchor whose metric is not SPD: none is listed.
        assert!(geodesics.probes.is_empty());
        assert_eq!(report.status, Status::Failed);
        assert_eq!(
            report.metric_field_provenance.unwrap().regularization,
            MetricRegularization::None
        );
    }

    #[test]
    fn explicit_ridge_is_recorded_and_makes_rank_deficient_metric_computable() {
        let mut one = population();
        one.subjects.truncate(1);
        let mut req = request(InformationKind::SubjectScoreOuterProduct);
        req.curvature.as_mut().unwrap().regularization =
            MetricRegularization::Ridge { lambda: 1.0 };
        let report = analyze_geometry(&package(), &one, &RuntimePolicy::default(), &req).unwrap();
        let provenance = report.metric_field_provenance.unwrap();
        assert_eq!(
            provenance.regularization,
            MetricRegularization::Ridge { lambda: 1.0 }
        );
        assert!(report.curvature.unwrap().scalar_curvature.is_some());
    }

    #[test]
    fn monte_carlo_metric_is_rejected_because_step_stability_is_not_evidence() {
        // The replicate sweep in validation/curvature_geometry shows a fixed-seed MC metric passes
        // step refinement while its curvature scatters across seeds and replicate counts.
        let mut one = population();
        one.subjects.truncate(1);
        let report = analyze_geometry(
            &package(),
            &one,
            &RuntimePolicy::default(),
            &request(InformationKind::MonteCarloExpectedFim),
        )
        .unwrap();
        assert_eq!(report.status, Status::Unsupported);
        assert!(report.curvature.is_none() && report.geodesic_probes.is_none());
        let message = report
            .diagnostics
            .iter()
            .find(|d| d.code == "curvature_unsupported_for_information_kind")
            .map(|d| d.message.clone())
            .unwrap();
        assert!(message.contains("common random numbers"), "{message}");
    }

    #[test]
    fn old_schema_version_is_rejected() {
        let req = GeometryRequest {
            schema_version: "mantra.geometry-request/v1alpha1".into(),
            ..GeometryRequest::default()
        };
        assert!(req.validate().is_err());
    }

    #[test]
    fn an_unstable_refinement_is_a_warning_and_weak_pairs_are_planes() {
        let mut request = request(InformationKind::IndividualExpectedFimAtEtaZero);
        let curvature = request.curvature.as_mut().unwrap();
        // A tolerance below any change the two steps can make: the change is reported, never
        // hidden.
        curvature.stability_tolerance = 1e-300;
        curvature.sectional_plane_rule = SectionalPlaneRule::AllWeakPairs;
        curvature.geodesic_information_distance = None;
        let report = analyze_geometry(
            &package(),
            &population(),
            &RuntimePolicy::default(),
            &request,
        )
        .unwrap();
        let curvature = report.curvature.as_ref().unwrap();
        assert_eq!(curvature.scalar_stable, Some(false));
        assert_eq!(curvature.status, Status::Warning);
        assert!(curvature
            .diagnostics
            .iter()
            .any(|d| d.code == "curvature_step_refinement_disagreement"));
        assert!(!curvature.sectional.is_empty());
    }

    #[test]
    fn a_branch_whose_path_fails_at_its_first_step_keeps_its_tangent_and_names_why() {
        let model = package().compile().unwrap();
        let anchor = model.free_fixed_coordinates();
        let labels: Vec<String> = model
            .free_fixed_parameter_ids()
            .iter()
            .map(|id| id.0.clone())
            .collect();
        let n = anchor.len();
        let tangent: Vec<f64> = (0..n).map(|k| if k == 0 { 1.0 } else { 0.0 }).collect();
        let identity: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
            .collect();
        let anchor_metric = MetricTensor::new(identity).unwrap();
        let field = |_: &[f64]| -> Result<MetricTensor> {
            Err(MantraError::Numerical("the metric field failed".into()))
        };
        let request = CurvatureRequest {
            geodesic_integration_steps: 4,
            ..CurvatureRequest::default()
        };
        let mut cache = GeometryModeCache::None;
        let branch = geodesic_branch(
            &request,
            0.5,
            -1,
            &anchor,
            &tangent,
            &anchor_metric,
            &field,
            GeometryChart::FixedEffect,
            &model,
            &labels,
            &population(),
            &RuntimePolicy::default(),
            1e-5,
            &[],
            0.0,
            &mut cache,
        );
        assert_eq!(branch.status, Status::Failed);
        assert_eq!(branch.sign, -1);
        assert_eq!(branch.initial_tangent, tangent);
        assert_eq!(branch.endpoint, anchor);
        assert!(branch.path.is_empty() && branch.steps_completed == 0);
        assert_eq!(branch.termination.reason, "metric_failure");
        assert!(branch
            .termination
            .message
            .as_deref()
            .unwrap()
            .contains("the metric field failed"));
        // The natural-scale tangent and its base point do not need the metric field.
        assert!(branch.natural_scale_tangent_failure.is_none());
        assert_eq!(branch.natural_scale_tangent.len(), n);
        assert_eq!(branch.initial_natural_values.len(), n);
        // A state that is not finite is reported as such.
        let report = termination_report(&GeodesicTermination::NonFiniteState { time: 0.25 });
        assert_eq!(
            (report.reason.as_str(), report.time, report.coordinates),
            ("non_finite_state", Some(0.25), None)
        );
    }
}
