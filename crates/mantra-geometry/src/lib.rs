//! Derived geometry diagnostics for explicitly declared information operators.

use mantra_types::math;
pub mod curvature;
pub mod laplace_adequacy;
pub mod laplace_information;
pub mod profile_probes;

use mantra_data::SegmentedPopulation;
use mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_period_and_group;
use mantra_engine::occasions::{build_subject_schedules_with_period, SubjectPeriodSchedule};
use mantra_engine::{
    evaluate_population_with_approximation, simulate_subject_predictions,
    simulate_subject_with_group, Prediction,
};
use mantra_information::{
    information_decomposition, population_group_chain_laplace_nll_closure,
    population_group_laplace_nll_closure, population_group_occasion_laplace_nll_closure,
    population_laplace_nll_implicit_adjoint_gradient, population_occasion_laplace_nll_closure,
    InformationDecomposition, InformationKind, InformationMatrix, ObjectiveEvaluation,
    OccasionClosureSettings, RecordInformationContribution, SubjectInformationContribution,
};
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::ProbabilitySimplexPoint;
use mantra_model::{
    ApproximationKind, ChartBlock, CoordinateTarget, ExecutableModelPlan, GenericOdeSolverPolicy,
    MarginalApproximation, ModelPackage, RuntimePolicy,
};
use mantra_types::{Diagnostic, MantraError, Provenance, Result, Status, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const GEOMETRY_REQUEST_SCHEMA: &str = "mantra.geometry-request/v1alpha2";
pub const GEOMETRY_REPORT_SCHEMA: &str = "mantra.geometry-report/v1alpha2";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometryRequest {
    pub schema_version: String,
    pub information_kind: InformationKind,
    pub finite_difference_step: f64,
    pub rank_relative_tolerance: f64,
    pub ill_condition_threshold: f64,
    pub fixed_chart_radius: f64,
    pub information_distance: f64,
    pub information_scaled_chart_radius_cap: f64,
    pub weak_direction_count: usize,
    /// Compare the exact implicit-adjoint gradient with the approximation that holds the
    /// conditional mode fixed, measured in the dual of this report's declared information metric.
    #[serde(default)]
    pub ebe_sensitivity_diagnostic: bool,
    /// Opt-in intrinsic curvature and varying-metric geodesic probes of the declared metric field
    /// (issue #48). Much more expensive than the pointwise report, so never unconditional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curvature: Option<curvature::CurvatureRequest>,
    /// Opt-in profile-likelihood probes along the weak eigendirections (issue #47). Executed by the
    /// composing entry point in `mantra-api`, never by `analyze_geometry`, which refuses it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_probes: Option<profile_probes::ProfileProbeRequest>,
}

impl Default for GeometryRequest {
    fn default() -> Self {
        Self {
            schema_version: GEOMETRY_REQUEST_SCHEMA.into(),
            information_kind: InformationKind::IndividualExpectedFimAtEtaZero,
            finite_difference_step: 1e-5,
            rank_relative_tolerance: 1e-10,
            ill_condition_threshold: 1e8,
            fixed_chart_radius: 0.1,
            information_distance: 1.0,
            information_scaled_chart_radius_cap: 0.5,
            weak_direction_count: 1,
            ebe_sensitivity_diagnostic: false,
            curvature: None,
            profile_probes: None,
        }
    }
}

impl GeometryRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != GEOMETRY_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported geometry request schema {}",
                self.schema_version
            )));
        }
        for (name, value) in [
            ("finite_difference_step", self.finite_difference_step),
            ("rank_relative_tolerance", self.rank_relative_tolerance),
            ("ill_condition_threshold", self.ill_condition_threshold),
            ("fixed_chart_radius", self.fixed_chart_radius),
            ("information_distance", self.information_distance),
            (
                "information_scaled_chart_radius_cap",
                self.information_scaled_chart_radius_cap,
            ),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(MantraError::Validation(format!(
                    "{name} must be positive and finite"
                )));
            }
        }
        if self.weak_direction_count == 0 {
            return Err(MantraError::Validation(
                "weak_direction_count must be positive".into(),
            ));
        }
        if let Some(curvature) = &self.curvature {
            curvature.validate()?;
        }
        if let Some(profile_probes) = &self.profile_probes {
            profile_probes.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterLoading {
    pub parameter: String,
    pub loading: f64,
    pub squared_loading: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EigenDirection {
    pub index: usize,
    pub eigenvalue: f64,
    pub loadings: Vec<ParameterLoading>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpectralSummary {
    pub symmetry_error: f64,
    pub eigenvalues: Vec<f64>,
    pub directions: Vec<EigenDirection>,
    pub numerical_rank: usize,
    pub entropy_effective_rank: f64,
    pub resolved_condition_number: Option<f64>,
    pub full_condition_number: Option<f64>,
    pub relative_eigenvalue_tolerance: f64,
    pub absolute_eigenvalue_tolerance: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionProjection {
    pub direction_index: usize,
    pub eigenvalue: f64,
    pub projected_information: f64,
    pub fraction_of_direction_information: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectGeometryContribution {
    pub subject: SubjectId,
    pub values: Vec<Vec<f64>>,
    pub trace: f64,
    pub trace_fraction: Option<f64>,
    pub weak_direction_projections: Vec<DirectionProjection>,
}

/// One `population_mixture` class's additive share of the class-marginalized observed Hessian's
/// theta block (issue #260): `sum_i P_ik * (H_ik - (g_ik - g_bar_i)(g_ik - g_bar_i)^T)`, with
/// `P_ik` the posterior class responsibility. The shares sum to the theta block exactly; the
/// Louis between-class term is allocated to the class whose gradient deviates from the posterior
/// mean, so a share is an attribution, not that class's own curvature, and may be indefinite.
/// Fitted-weight rows/columns are not allocated to classes and are zero here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MixtureClassGeometryContribution {
    pub class: String,
    /// `sum_i P_ik`: how many subjects the posterior assigns to this class.
    pub expected_subjects: f64,
    pub values: Vec<Vec<f64>>,
    pub trace: f64,
    pub trace_fraction: Option<f64>,
    pub weak_direction_projections: Vec<DirectionProjection>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordGeometryContribution {
    pub subject: SubjectId,
    pub source_row: usize,
    pub time: f64,
    /// Endpoint the record was observed on (issue #46); omitted for single-endpoint records that
    /// do not name one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    pub record_state: String,
    pub included: bool,
    pub treatment: String,
    pub values: Vec<Vec<f64>>,
    pub trace: f64,
    pub trace_fraction: Option<f64>,
    pub weak_direction_projections: Vec<DirectionProjection>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProbeScaling {
    FixedChartRadius,
    UnitInformationDistance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProbePrediction {
    pub subject: SubjectId,
    pub source_row: usize,
    pub time: f64,
    /// Endpoint id of the prediction; present only for multi-endpoint models (issue #46).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// `population_mixture` class this prediction was computed under (issue #258): a mixture plan
    /// has no single eta=0 prediction, so each record appears once per declared class. Omitted for
    /// a plan with no mixture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_class: Option<String>,
    pub baseline_prediction: f64,
    pub perturbed_prediction: f64,
    pub prediction_change: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NamedValue {
    pub parameter: String,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProbeBranch {
    pub sign: i8,
    pub status: Status,
    pub chart_delta: Vec<f64>,
    pub parameter_values: Vec<NamedValue>,
    pub population_objective: Option<f64>,
    pub objective_change: Option<f64>,
    pub predictions: Vec<ProbePrediction>,
    pub error: Option<String>,
    /// The blocks whose conditional-mode search stopped short in the evaluation behind
    /// `population_objective` (issue #283). Absent where every search converged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unconverged_blocks: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeakDirectionProbe {
    pub direction_index: usize,
    pub eigenvalue: f64,
    pub scaling: ProbeScaling,
    pub requested_distance: f64,
    pub chart_radius: f64,
    pub achieved_information_distance: f64,
    pub capped: bool,
    pub branches: Vec<ProbeBranch>,
    /// The declared metric's own prediction of the realized objective change, beside the realized
    /// change (issue #47). Absent when either branch failed: a failed branch has no realized change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quadratic_check: Option<QuadraticCheck>,
}

/// Compares the quadratic model `1/2 eps^2 lambda` of the declared information metric with the
/// realized `LaplaceContinuous` (or declared-approximation) objective change along one weak
/// direction. The two branches are combined as the symmetric mean `(d+ + d-) / 2`, which cancels
/// the first-order (gradient) term exactly, so away from a stationary point the mean still
/// isolates the second-order term up to an `O(eps^2)` remainder; the antisymmetric part
/// `(d+ - d-) / 2` is the gradient term itself, kept so a non-stationary anchor is visible.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuadraticCheck {
    /// `1/2 chart_radius^2 eigenvalue`.
    pub predicted_objective_change: f64,
    pub symmetric_mean_objective_change: f64,
    pub antisymmetric_objective_change: f64,
    /// `symmetric_mean / predicted`; absent when the prediction is not positive.
    pub ratio: Option<f64>,
    /// Whether the declared information is the curvature of the scored objective itself. Only then
    /// is a ratio near 1 expected as the radius shrinks; for an expected-information, Gauss-Newton or
    /// score-outer-product kind the ratio measures how far that metric is from the objective's own
    /// curvature at this point and is not a failure when it differs from 1.
    pub metric_is_objective_curvature: bool,
}

/// Whether `kind` is the curvature of the objective that `branch_at_coordinates` scores.
pub(crate) fn information_is_objective_curvature(kind: InformationKind) -> bool {
    matches!(
        kind,
        InformationKind::PopulationObservedHessian
            | InformationKind::PopulationLaplaceNllObservedHessian
            | InformationKind::PopulationAgqNllObservedHessian { .. }
            | InformationKind::PopulationMixtureLaplaceNllObservedHessian
            | InformationKind::PopulationMixtureAgqNllObservedHessian { .. }
    )
}

fn quadratic_check(
    eigenvalue: f64,
    radius: f64,
    branches: &[ProbeBranch],
    metric_is_objective_curvature: bool,
) -> Option<QuadraticCheck> {
    let change = |sign: i8| {
        branches
            .iter()
            .find(|branch| branch.sign == sign && branch.status != Status::Failed)
            .and_then(|branch| branch.objective_change)
    };
    let (minus, plus) = (change(-1)?, change(1)?);
    let predicted = 0.5 * radius * radius * eigenvalue;
    let mean = 0.5 * (plus + minus);
    Some(QuadraticCheck {
        predicted_objective_change: predicted,
        symmetric_mean_objective_change: mean,
        antisymmetric_objective_change: 0.5 * (plus - minus),
        ratio: (predicted > 0.0 && predicted.is_finite()).then(|| mean / predicted),
        metric_is_objective_curvature,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometryReport {
    pub schema_version: String,
    pub status: Status,
    pub diagnostics: Vec<Diagnostic>,
    pub provenance: Provenance,
    pub request: GeometryRequest,
    pub runtime_policy: RuntimePolicy,
    pub evaluation_coordinates: Vec<NamedValue>,
    /// What each of `evaluation_coordinates` moves, by the ids the model declares (issue #507):
    /// how a reader names one. Absent from a report written before it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coordinate_targets: Vec<CoordinateTarget>,
    pub information: InformationMatrix,
    pub spectrum: SpectralSummary,
    pub subject_contributions: Vec<SubjectGeometryContribution>,
    pub record_contributions: Vec<RecordGeometryContribution>,
    /// Per-class attribution of the theta block, present only for a `population_mixture` plan
    /// (issue #260).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mixture_class_contributions: Vec<MixtureClassGeometryContribution>,
    pub weak_direction_probes: Vec<WeakDirectionProbe>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ebe_sensitivity: Option<EbeSensitivityGeometry>,
    /// Which metric field was differentiated, in which chart, at which point (issue #48).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_field_provenance: Option<curvature::MetricFieldProvenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curvature: Option<curvature::CurvatureReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geodesic_probes: Option<curvature::GeodesicProbesReport>,
    /// Profile-likelihood probes along the weak eigendirections (issue #47); empty unless requested.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profile_probes: Vec<profile_probes::WeakDirectionProfileProbe>,
    /// What the population objective's evaluations, at the analysed point and at each probe and
    /// geodesic endpoint, said of their blocks' mode searches (issue #283). Absent where every
    /// search converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<mantra_information::BlockEvaluationReport>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EbeSensitivityGeometry {
    pub parameters: Vec<String>,
    pub chart: String,
    pub metric_information_kind: InformationKind,
    pub full_gradient_covector: Vec<f64>,
    pub stop_gradient_covector: Vec<f64>,
    pub correction_covector: Vec<f64>,
    pub full_dual_metric_norm: f64,
    pub stop_dual_metric_norm: f64,
    pub correction_dual_metric_norm: f64,
    pub correction_to_full_ratio: Option<f64>,
    pub full_stop_dual_metric_cosine: Option<f64>,
    pub resolved_metric_rank: usize,
    pub max_adjoint_solve_relative_residual: f64,
    pub interpretation: String,
}

/// The symmetric eigensolver lives in `mantra-manifolds` (issue #275: one production solver), and is
/// re-exported here for the callers that reach it through the geometry crate.
pub use mantra_manifolds::{symmetric_eigen, EigenSystem};

/// `v^T M v` for a square matrix `M`.
pub fn quadratic(matrix: &[Vec<f64>], vector: &[f64]) -> f64 {
    matrix
        .iter()
        .zip(vector)
        .map(|(row, left)| {
            left * row
                .iter()
                .zip(vector)
                .map(|(value, right)| value * right)
                .sum::<f64>()
        })
        .sum()
}

fn dual_metric_inner(
    left: &[f64],
    right: &[f64],
    eigensystem: &EigenSystem,
    tolerance: f64,
) -> f64 {
    eigensystem
        .values
        .iter()
        .zip(&eigensystem.vectors)
        .filter(|(value, _)| **value > tolerance)
        .map(|(value, vector)| {
            let l: f64 = left.iter().zip(vector).map(|(a, b)| a * b).sum();
            let r: f64 = right.iter().zip(vector).map(|(a, b)| a * b).sum();
            l * r / value
        })
        .sum()
}

fn trace(matrix: &[Vec<f64>]) -> f64 {
    matrix.iter().enumerate().map(|(i, row)| row[i]).sum()
}

/// Mirrors `InformationKind`'s `#[serde(rename_all = "snake_case")]` mapping so provenance
/// can report which operator actually produced this report instead of a stale constant.
fn information_kind_label(kind: InformationKind) -> String {
    // The grid factor is named only when it is not the default, so every label written before the
    // factor was selectable is unchanged.
    let factor_suffix = |factor: mantra_model::GridFactor| {
        if factor.is_default() {
            String::new()
        } else {
            format!("_{}", factor.name())
        }
    };
    // Likewise the anchor.
    let anchor_suffix = |anchor: mantra_model::GridAnchor| {
        if anchor.is_default() {
            String::new()
        } else {
            format!("_{}", anchor.name())
        }
    };
    if let InformationKind::PopulationAgqNllObservedHessian {
        nodes_per_dimension,
        grid_factor,
        anchor,
    } = kind
    {
        return format!(
            "population_agq_nll_observed_hessian_{nodes_per_dimension}_nodes{}{}",
            factor_suffix(grid_factor),
            anchor_suffix(anchor)
        );
    }
    if let InformationKind::PopulationMixtureAgqNllObservedHessian {
        nodes_per_dimension,
        grid_factor,
        anchor,
    } = kind
    {
        return format!(
            "population_mixture_agq_nll_observed_hessian_{nodes_per_dimension}_nodes{}{}",
            factor_suffix(grid_factor),
            anchor_suffix(anchor)
        );
    }
    if let InformationKind::FirstOrderFisherRao {
        variant,
        linearization,
    } = kind
    {
        return match linearization {
            mantra_information::linearization::LinearizationPoint::Zero => {
                format!("first_order_fisher_rao_{}", variant.name())
            }
            mantra_information::linearization::LinearizationPoint::ConditionalMode => {
                format!("first_order_conditional_fisher_rao_{}", variant.name())
            }
        };
    }
    if let InformationKind::PriorMomentGaussianFisherRao {
        variant,
        points_per_dimension,
    } = kind
    {
        return format!(
            "prior_moment_gaussian_fisher_rao_{}_{points_per_dimension}_points",
            variant.name()
        );
    }
    let label: &'static str = match kind {
        InformationKind::IndividualExpectedFimAtEtaZero => "individual_expected_fim_at_eta_zero",
        InformationKind::EventTimeExpectedInformationAtEtaZero => {
            "event_time_expected_information_at_eta_zero"
        }
        InformationKind::ConditionalGaussNewton => "conditional_gauss_newton",
        InformationKind::PopulationExpectedCurvatureNllObservedHessian => {
            "population_expected_curvature_nll_observed_hessian"
        }
        InformationKind::PopulationObservedHessian => "population_observed_hessian",
        InformationKind::SubjectScoreOuterProduct => "subject_score_outer_product",
        InformationKind::OmegaExpectedInformationLogCholesky => {
            "omega_expected_information_log_cholesky"
        }
        InformationKind::ResidualExpectedInformationLogPositive => {
            "residual_expected_information_log_positive"
        }
        InformationKind::PopulationConditionalNllObservedHessian => {
            "population_conditional_nll_observed_hessian"
        }
        InformationKind::PopulationLaplaceNllObservedHessian => {
            "population_laplace_nll_observed_hessian"
        }
        InformationKind::MonteCarloExpectedFim => "monte_carlo_expected_fim",
        InformationKind::LaplaceExpectedScoreInformation => "laplace_expected_score_information",
        InformationKind::CompleteDataLouis => "complete_data_louis",
        InformationKind::PopulationMixtureLaplaceNllObservedHessian => {
            "population_mixture_laplace_nll_observed_hessian"
        }
        InformationKind::FixedEffectExpectedFimAtLatentZero => {
            "fixed_effect_expected_fim_at_latent_zero"
        }
        InformationKind::FixedEffectConditionalGaussNewtonLatentModes => {
            "fixed_effect_conditional_gauss_newton_latent_modes"
        }
        InformationKind::VarianceComponentExpectedInformationLogCholesky => {
            "variance_component_expected_information_log_cholesky"
        }
        InformationKind::PopulationAgqNllObservedHessian { .. }
        | InformationKind::PopulationMixtureAgqNllObservedHessian { .. }
        | InformationKind::FirstOrderFisherRao { .. }
        | InformationKind::PriorMomentGaussianFisherRao { .. } => {
            unreachable!("handled above")
        }
    };
    label.to_string()
}

fn projection(
    matrix: &[Vec<f64>],
    weak_indices: &[usize],
    eigensystem: &EigenSystem,
) -> Vec<DirectionProjection> {
    weak_indices
        .iter()
        .map(|index| {
            let projected = quadratic(matrix, &eigensystem.vectors[*index]);
            let eigenvalue = eigensystem.values[*index];
            DirectionProjection {
                direction_index: *index,
                eigenvalue,
                projected_information: projected,
                fraction_of_direction_information: if eigenvalue.abs() > 1e-14 {
                    Some(projected / eigenvalue)
                } else {
                    None
                },
            }
        })
        .collect()
}

fn spectrum(
    information: &InformationMatrix,
    request: &GeometryRequest,
) -> Result<(SpectralSummary, EigenSystem, Vec<usize>)> {
    let eigensystem = symmetric_eigen(&information.values)?;
    let max_abs = eigensystem
        .values
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    let tolerance = request.rank_relative_tolerance * max_abs.max(1.0);
    let positive: Vec<f64> = eigensystem
        .values
        .iter()
        .copied()
        .filter(|value| *value > tolerance)
        .collect();
    let numerical_rank = positive.len();
    let positive_sum: f64 = positive.iter().sum();
    let entropy_effective_rank = if positive_sum > 0.0 {
        math::exp(
            -positive
                .iter()
                .map(|value| {
                    // A share that underflows to zero contributes its limit, zero, not NaN.
                    let probability = value / positive_sum;
                    if probability > 0.0 {
                        probability * math::ln(probability)
                    } else {
                        0.0
                    }
                })
                .sum::<f64>(),
        )
    } else {
        0.0
    };
    let resolved_condition_number = positive.last().map(|smallest| positive[0] / smallest);
    let full_condition_number = if numerical_rank == eigensystem.values.len() {
        resolved_condition_number
    } else {
        None
    };
    let directions = eigensystem
        .values
        .iter()
        .enumerate()
        .map(|(index, eigenvalue)| EigenDirection {
            index,
            eigenvalue: *eigenvalue,
            loadings: information
                .parameters
                .iter()
                .zip(&eigensystem.vectors[index])
                .map(|(parameter, loading)| ParameterLoading {
                    parameter: parameter.clone(),
                    loading: *loading,
                    squared_loading: loading * loading,
                })
                .collect(),
        })
        .collect();
    let count = request.weak_direction_count.min(eigensystem.values.len());
    let weak_indices = (eigensystem.values.len() - count..eigensystem.values.len())
        .rev()
        .collect();
    Ok((
        SpectralSummary {
            symmetry_error: eigensystem.symmetry_error,
            eigenvalues: eigensystem.values.clone(),
            directions,
            numerical_rank,
            entropy_effective_rank,
            resolved_condition_number,
            full_condition_number,
            relative_eigenvalue_tolerance: request.rank_relative_tolerance,
            absolute_eigenvalue_tolerance: tolerance,
        },
        eigensystem,
        weak_indices,
    ))
}

fn subject_geometry(
    contributions: &[SubjectInformationContribution],
    total_trace: f64,
    weak_indices: &[usize],
    eigensystem: &EigenSystem,
) -> Vec<SubjectGeometryContribution> {
    contributions
        .iter()
        .map(|item| {
            let item_trace = trace(&item.values);
            SubjectGeometryContribution {
                subject: item.subject.clone(),
                values: item.values.clone(),
                trace: item_trace,
                trace_fraction: (total_trace.abs() > 1e-14).then_some(item_trace / total_trace),
                weak_direction_projections: projection(&item.values, weak_indices, eigensystem),
            }
        })
        .collect()
}

fn mixture_class_geometry(
    closure: Option<&mantra_information::PopulationMixtureClosure>,
    total_trace: f64,
    weak_indices: &[usize],
    eigensystem: &EigenSystem,
) -> Vec<MixtureClassGeometryContribution> {
    let Some(closure) = closure else {
        return Vec::new();
    };
    // The report's matrix may carry trailing fitted-weight rows; class shares cover the theta
    // block and are zero-padded to that dimension.
    let dimension = eigensystem.values.len();
    closure
        .class_contributions
        .iter()
        .map(|class| {
            let mut values = vec![vec![0.0; dimension]; dimension];
            for (row, source) in values.iter_mut().zip(&class.values) {
                row[..source.len()].copy_from_slice(source);
            }
            let class_trace = trace(&values);
            MixtureClassGeometryContribution {
                class: class.class.0.clone(),
                expected_subjects: class.expected_subjects,
                trace: class_trace,
                trace_fraction: (total_trace.abs() > 1e-14).then_some(class_trace / total_trace),
                weak_direction_projections: projection(&values, weak_indices, eigensystem),
                values,
            }
        })
        .collect()
}

fn record_geometry(
    contributions: &[RecordInformationContribution],
    total_trace: f64,
    weak_indices: &[usize],
    eigensystem: &EigenSystem,
) -> Vec<RecordGeometryContribution> {
    contributions
        .iter()
        .map(|item| {
            let item_trace = trace(&item.values);
            RecordGeometryContribution {
                subject: item.subject.clone(),
                source_row: item.source_row,
                time: item.time,
                endpoint: item.endpoint.clone(),
                record_state: item.record_state.clone(),
                included: item.included,
                treatment: item.treatment.clone(),
                values: item.values.clone(),
                trace: item_trace,
                trace_fraction: (total_trace.abs() > 1e-14).then_some(item_trace / total_trace),
                weak_direction_projections: projection(&item.values, weak_indices, eigensystem),
            }
        })
        .collect()
}

/// Which coordinate chart `analyze_geometry`'s probe/perturbation machinery must operate on for a
/// given [`InformationKind`] (issue #226). Matched exhaustively over `InformationKind` with no
/// wildcard arm below, so a future kind reporting yet another chart is a compile error here rather
/// than a silent fixed-effect-chart assumption — the bug this enum exists to prevent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GeometryChart {
    FixedEffect,
    OmegaLogCholesky,
    ResidualLogPositive,
    /// The theta block of `mantra-information`'s Laplace/IFT operators (issue #258): free fixed
    /// coordinates, then free residual log coordinates, then Omega log-Cholesky, in
    /// `theta_parameter_names`'s order. Every kind on this chart reaches `analyze_geometry` only on
    /// an eta-only plan (the occasion/group/Pi/Rho/Sigma-group guards reject the rest), so the
    /// trailing Pi/Rho/Sigma-group segments are always empty. A mixture's fitted class weights are
    /// not part of the theta operator and so not part of this chart.
    Theta,
}

/// The marginal approximation the declared information kind differentiates: the probes and the
/// baseline score exactly that objective, never the Laplace one beside an adaptive operator
/// (issue #252).
pub fn objective_approximation(kind: InformationKind) -> MarginalApproximation {
    match kind {
        InformationKind::PopulationAgqNllObservedHessian {
            nodes_per_dimension,
            grid_factor,
            anchor,
        }
        | InformationKind::PopulationMixtureAgqNllObservedHessian {
            nodes_per_dimension,
            grid_factor,
            anchor,
        } => MarginalApproximation::from_spec(
            mantra_model::AgqSpec::new(nodes_per_dimension.get(), grid_factor).anchored(anchor),
        )
        .unwrap_or(MarginalApproximation::LaplaceContinuous),
        InformationKind::PopulationExpectedCurvatureNllObservedHessian => {
            MarginalApproximation::LaplaceExpectedCurvatureContinuous
        }
        // Every other kind's probes and baseline score the Laplace objective.
        InformationKind::IndividualExpectedFimAtEtaZero
        | InformationKind::EventTimeExpectedInformationAtEtaZero
        | InformationKind::ConditionalGaussNewton
        | InformationKind::PopulationObservedHessian
        | InformationKind::SubjectScoreOuterProduct
        | InformationKind::OmegaExpectedInformationLogCholesky
        | InformationKind::ResidualExpectedInformationLogPositive
        | InformationKind::PopulationConditionalNllObservedHessian
        | InformationKind::PopulationLaplaceNllObservedHessian
        | InformationKind::MonteCarloExpectedFim
        | InformationKind::LaplaceExpectedScoreInformation
        | InformationKind::PopulationMixtureLaplaceNllObservedHessian
        | InformationKind::FixedEffectExpectedFimAtLatentZero
        | InformationKind::FixedEffectConditionalGaussNewtonLatentModes
        | InformationKind::VarianceComponentExpectedInformationLogCholesky
        | InformationKind::FirstOrderFisherRao { .. }
        | InformationKind::PriorMomentGaussianFisherRao { .. }
        | InformationKind::CompleteDataLouis => MarginalApproximation::LaplaceContinuous,
    }
}

fn geometry_chart_for(kind: InformationKind) -> Result<GeometryChart> {
    use InformationKind::*;
    match kind {
        IndividualExpectedFimAtEtaZero
        | EventTimeExpectedInformationAtEtaZero
        | ConditionalGaussNewton
        | PopulationObservedHessian
        | SubjectScoreOuterProduct
        | MonteCarloExpectedFim
        | FixedEffectExpectedFimAtLatentZero
        | FixedEffectConditionalGaussNewtonLatentModes => Ok(GeometryChart::FixedEffect),
        PopulationConditionalNllObservedHessian
        | PopulationLaplaceNllObservedHessian
        | PopulationMixtureLaplaceNllObservedHessian => Ok(GeometryChart::Theta),
        OmegaExpectedInformationLogCholesky => Ok(GeometryChart::OmegaLogCholesky),
        ResidualExpectedInformationLogPositive => Ok(GeometryChart::ResidualLogPositive),
        // The adaptive observed Hessian lives on the same theta chart as the Laplace one; the
        // probes below score the adaptive objective it differentiates (`objective_approximation`).
        PopulationAgqNllObservedHessian { .. } => Ok(GeometryChart::Theta),
        PopulationMixtureAgqNllObservedHessian { .. } => Err(MantraError::Unsupported(
            "analyze_geometry does not consume PopulationMixtureAgqNllObservedHessian: the \
             per-class attribution and class-weight probes it would need are only validated \
             for the Laplace mixture (issue #252)"
                .into(),
        )),
        PopulationExpectedCurvatureNllObservedHessian => Err(MantraError::Unsupported(
            "analyze_geometry does not consume PopulationExpectedCurvatureNllObservedHessian: its \
             probes, curvature and geodesics are validated for the Laplace and adaptive \
             Gauss-Hermite objectives only (issue #222)"
                .into(),
        )),
        LaplaceExpectedScoreInformation => Err(MantraError::Unsupported(
            "analyze_geometry does not consume LaplaceExpectedScoreInformation: it is a Monte \
             Carlo average over declared virtual subjects, evaluated by `mantra identifiability` \
             (issue #216)"
                .into(),
        )),
        CompleteDataLouis => Err(MantraError::Unsupported(
            "analyze_geometry does not consume CompleteDataLouis: it is a Monte Carlo estimate \
             over declared chains, evaluated by `mantra information --louis-request` (issue #54)"
                .into(),
        )),
        PriorMomentGaussianFisherRao { .. } => Err(MantraError::Unsupported(
            "analyze_geometry does not consume PriorMomentGaussianFisherRao: its probes score the \
             Laplace objective, which is not the prior-moment Gaussian law this information \
             belongs to (issue #222)"
                .into(),
        )),
        FirstOrderFisherRao { .. } => Err(MantraError::Unsupported(
            "analyze_geometry does not consume FirstOrderFisherRao: its probes score the Laplace \
             objective, which is not the first-order marginal law this information belongs to \
             (issue #49)"
                .into(),
        )),
        VarianceComponentExpectedInformationLogCholesky => Err(MantraError::Unsupported(
            "analyze_geometry does not support VarianceComponentExpectedInformationLogCholesky \
             (its own chart is the occasion/group variance-component coordinates, not one this \
             crate's probe/perturbation machinery handles; a plan that could reach this kind is \
             already rejected upstream by the occasion/group and information-layer guards it \
             requires)"
                .into(),
        )),
    }
}

/// This chart's baseline coordinates on `model`. Issue #199's held-parameter substitution
/// (`free_fixed_coordinates`/`free_residual_log_coordinates`, a provable no-op for every model
/// without a held entry) generalizes here to the Omega log-Cholesky chart via
/// `SpdPoint::coordinates`, built on `model.free_omega_matrix()` (the reduced, replica/held-free
/// submatrix `mantra-information`'s own Omega expected-information operator differentiates).
fn chart_baseline_coordinates(
    chart: GeometryChart,
    model: &ExecutableModelPlan,
) -> Result<Vec<f64>> {
    match chart {
        GeometryChart::FixedEffect => Ok(model.free_fixed_coordinates()),
        GeometryChart::ResidualLogPositive => Ok(model.free_residual_log_coordinates()),
        GeometryChart::OmegaLogCholesky => model.free_omega_chart_point()?.coordinates(),
        GeometryChart::Theta => {
            let mut coordinates = model.free_fixed_coordinates();
            coordinates.extend(model.free_residual_log_coordinates());
            coordinates.extend(model.free_omega_chart_point()?.coordinates()?);
            coordinates.extend(mixture_weight_coordinates(model)?);
            Ok(coordinates)
        }
    }
}

/// What each coordinate of [`chart_baseline_coordinates`] moves, in its order.
fn chart_targets(chart: GeometryChart, model: &ExecutableModelPlan) -> Vec<CoordinateTarget> {
    let blocks = match chart {
        GeometryChart::FixedEffect => vec![ChartBlock::Fixed],
        GeometryChart::ResidualLogPositive => vec![ChartBlock::Residual],
        GeometryChart::OmegaLogCholesky => vec![ChartBlock::Omega],
        GeometryChart::Theta => {
            let mut blocks = vec![ChartBlock::Fixed, ChartBlock::Residual, ChartBlock::Omega];
            if mixture_weight_dimension(model) > 0 {
                blocks.push(ChartBlock::MixtureWeights);
            }
            blocks
        }
    };
    model
        .chart_coordinates(&blocks)
        .into_iter()
        .map(|coordinate| coordinate.target)
        .collect()
}

/// `model` with its Omega block rebuilt from `coordinates` (the free log-Cholesky coordinates).
fn model_with_omega_coordinates(
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<ExecutableModelPlan> {
    model.with_free_omega_coordinates(coordinates)
}

/// Rebuilds `model` at `coordinates` expressed in `chart`. The residual chart deliberately reuses
/// `with_free_residual_log_coordinates` rather than `mantra_manifolds::log_retract`: the model
/// setter already applies each residual parameter's own declared domain chart (log, shifted-log,
/// logit, identity), while `log_retract` hardcodes a pure `exp` map and would silently regress a
/// non-log residual domain.
fn model_at_chart_coordinates(
    chart: GeometryChart,
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<ExecutableModelPlan> {
    match chart {
        GeometryChart::FixedEffect => model.with_free_fixed_coordinates(coordinates),
        GeometryChart::ResidualLogPositive => model.with_free_residual_log_coordinates(coordinates),
        GeometryChart::OmegaLogCholesky => model_with_omega_coordinates(model, coordinates),
        GeometryChart::Theta => {
            let (p, r) = (
                model.free_fixed_parameter_ids().len(),
                model.free_residual_parameter_ids().len(),
            );
            let omega = model.omega_coordinate_dimension();
            let weights = mixture_weight_dimension(model);
            let expected = p + r + omega + weights;
            if coordinates.len() != expected {
                return Err(MantraError::Validation(format!(
                    "the theta chart expects {expected} coordinate(s) ({p} fixed, {r} residual, \
                     {omega} Omega, {weights} mixture weight) but received {}",
                    coordinates.len()
                )));
            }
            // Each setter recompiles from the plan it is given, so they chain: the residual and
            // Omega updates start from the fixed-effect-updated plan, never the original.
            let with_fixed = model.with_free_fixed_coordinates(&coordinates[..p])?;
            let with_residual =
                with_fixed.with_free_residual_log_coordinates(&coordinates[p..p + r])?;
            let with_omega =
                model_with_omega_coordinates(&with_residual, &coordinates[p + r..p + r + omega])?;
            if weights == 0 {
                return Ok(with_omega);
            }
            // Last, so no later recompiling setter can revert it (`with_mixture_weights` updates
            // both the compiled-plan and source-model copies).
            let classes = model
                .population_mixture
                .as_ref()
                .map_or(0, |m| m.classes.len());
            let point =
                ProbabilitySimplexPoint::from_coordinates(classes, &coordinates[p + r + omega..])?;
            with_omega.with_mixture_weights(point.probabilities)
        }
    }
}

/// This chart's current parameter values on `model`, labeled to match `information.parameters`'
/// order. The fixed-effect and residual charts are self-labeling (`fixed_parameter_values`/
/// `residual_parameter_values` already return `(name, value)` pairs); the Omega chart's own
/// `free_omega_matrix()` returns bare values, read out in the same lower-triangular `(i, j)` order
/// `mantra_information`'s `omega_coordinate_names` uses, so it is zipped against the caller's
/// already-correct `labels` (post issue #226's `mantra-information` label fix) instead.
fn chart_parameter_values(
    chart: GeometryChart,
    model: &ExecutableModelPlan,
    labels: &[String],
) -> Vec<NamedValue> {
    match chart {
        GeometryChart::FixedEffect => model
            .fixed_parameter_values()
            .into_iter()
            .map(|(parameter, value)| NamedValue { parameter, value })
            .collect(),
        GeometryChart::ResidualLogPositive => model
            .residual_parameter_values()
            .into_iter()
            .map(|(parameter, value)| NamedValue { parameter, value })
            .collect(),
        GeometryChart::OmegaLogCholesky => omega_named_values(model, labels),
        GeometryChart::Theta => {
            let mut values: Vec<NamedValue> = model
                .fixed_parameter_values()
                .into_iter()
                .chain(model.residual_parameter_values())
                .map(|(parameter, value)| NamedValue { parameter, value })
                .collect();
            let omega_labels = labels.get(values.len()..).unwrap_or_default();
            values.extend(omega_named_values(model, omega_labels));
            // Fitted mixture weights, when they are coordinates, trail the Omega block.
            let weight_labels = labels.get(values.len()..).unwrap_or_default();
            if let Ok(coordinates) = mixture_weight_coordinates(model) {
                values.extend(
                    weight_labels
                        .iter()
                        .zip(coordinates)
                        .map(|(parameter, value)| NamedValue {
                            parameter: parameter.clone(),
                            value,
                        }),
                );
            }
            values
        }
    }
}

/// The free Omega matrix's lower triangle, `(i, j)` order, at the chart's coordinate cells (a
/// declared structure's zeros left out, issue #34), zipped against `labels`.
fn omega_named_values(model: &ExecutableModelPlan, labels: &[String]) -> Vec<NamedValue> {
    let matrix = model.free_omega_matrix();
    let values: Vec<f64> = model
        .omega_free_coordinate_entries()
        .into_iter()
        .map(|(i, j)| matrix[i][j])
        .collect();
    labels
        .iter()
        .zip(values)
        .map(|(parameter, value)| NamedValue {
            parameter: parameter.clone(),
            value,
        })
        .collect()
}

/// This chart's `[offset, offset + len)` segment within `theta_parameter_names`'s ordering
/// (`mantra-information`'s Laplace-adjoint theta layout: fixed, then residual, then Omega
/// log-Cholesky, then Pi/Rho/Sigma-group). Used to slice the EBE-sensitivity adjoint gradient by
/// position rather than by name equality, since the Omega/residual charts' own parameter labels
/// never match `theta_parameter_names`'s generic `omega_log_cholesky_{a}_{b}`-style names even
/// though the underlying coordinates are identical by position.
fn theta_segment(chart: GeometryChart, model: &ExecutableModelPlan) -> (usize, usize) {
    let p = model.free_fixed_parameter_ids().len();
    let r = model.free_residual_parameter_ids().len();
    match chart {
        GeometryChart::FixedEffect => (0, p),
        GeometryChart::ResidualLogPositive => (p, r),
        GeometryChart::OmegaLogCholesky => (p + r, model.omega_coordinate_dimension()),
        GeometryChart::Theta => (0, p + r + model.omega_coordinate_dimension()),
    }
}

/// `K - 1` when the plan's `population_mixture` fits its class weights (they are coordinates of
/// the theta chart, issue #260), else `0`: `Fixed` weights are held, not coordinates.
fn mixture_weight_dimension(model: &ExecutableModelPlan) -> usize {
    mantra_information::mixture_weight_coordinate_names(model).len()
}

/// The fitted class weights' additive-log-ratio coordinates (`ProbabilitySimplexPoint`'s
/// convention, last class the reference); empty when the weights are not fitted.
fn mixture_weight_coordinates(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    match &model.population_mixture {
        Some(mixture) if mixture_weight_dimension(model) > 0 => {
            ProbabilitySimplexPoint::new(mixture.weights.values().to_vec())?.coordinates()
        }
        _ => Ok(Vec::new()),
    }
}

fn eta_zero_predictions(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<Prediction>> {
    let mut predictions = Vec::new();
    for subject in &population.subjects {
        // Issue #81 axis 3 phase 7: `simulate_subject_predictions`, not the public
        // `simulate_subject` (which still rejects a residual-effect-binding-bearing plan by
        // design, per its own doc comment) — a binding only ever perturbs a downstream residual
        // *scale*, never the mean prediction this baseline needs, and this internal diagnostic
        // never surfaces these predictions to a user as "the simulation output".
        predictions.extend(simulate_subject_predictions(
            model,
            subject,
            &vec![0.0; model.eta_dimension()],
            generic_ode_solver,
        )?);
    }
    Ok(predictions)
}

/// [`eta_zero_predictions`], occasion/group-aware (issue #81 axis 1 item C, phase C-xiv, geometry
/// for the two fixed-effect kinds only): "predictions at latent = 0" for whichever family the
/// compiled plan declares. Occasion/period-only and group+occasion both go through
/// `simulate_subject_occasion_aware_with_period_and_group`, whose own `group: &[f64]` parameter
/// accepts an empty slice when `model.group_dimension() == 0` (occasion-only), so one call
/// covers both; a group-only plan (any tier depth/branching — the deterministic kernel is
/// tier-structure-agnostic, only the flat group vector's width matters) uses
/// `simulate_subject_with_group`. Falls through to the pre-existing eta-only
/// [`eta_zero_predictions`] unchanged for a plan with neither block, so every already-tested
/// eta-only report stays bit for bit what it was.
fn family_aware_eta_zero_predictions_for_plan(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<Prediction>> {
    if model.occasion_block.is_some() {
        let zero_group = vec![0.0; model.group_dimension()];
        let mut predictions = Vec::new();
        for subject in &population.subjects {
            let (schedule, period_schedule) = build_subject_schedules_with_period(model, subject)?;
            let m = period_schedule
                .as_ref()
                .map_or(0, SubjectPeriodSchedule::group_count);
            let latent_zero = vec![
                0.0;
                model.eta_dimension()
                    + model.kappa_dimension() * schedule.group_count()
                    + model.period_dimension() * m
            ];
            predictions.extend(simulate_subject_occasion_aware_with_period_and_group(
                model,
                subject,
                &schedule,
                period_schedule.as_ref(),
                &latent_zero,
                &zero_group,
                generic_ode_solver,
            )?);
        }
        Ok(predictions)
    } else if !model.group_chain.is_empty() {
        let zero_eta = vec![0.0; model.eta_dimension()];
        let zero_group = vec![0.0; model.group_dimension()];
        let mut predictions = Vec::new();
        for subject in &population.subjects {
            predictions.extend(simulate_subject_with_group(
                model,
                subject,
                &zero_eta,
                &zero_group,
                generic_ode_solver,
            )?);
        }
        Ok(predictions)
    } else {
        eta_zero_predictions(model, population, generic_ode_solver)
    }
}

/// One eta=0 prediction, tagged with the `population_mixture` class it was computed under (issue
/// #258); `None` on a plan with no mixture.
#[derive(Debug, Clone)]
struct ClassedPrediction {
    mixture_class: Option<String>,
    prediction: Prediction,
}

/// [`family_aware_eta_zero_predictions_for_plan`], mixture-aware (issue #258). A
/// `population_mixture` plan has no single "prediction at latent = 0": every
/// `mixture_select`/`mixture_condition` leaf resolves only once a class is bound, so the
/// predictions are computed once per declared class (classes in declared order, each via the same
/// `bind_mixture_class` the class-marginalized objective uses) and every prediction carries its
/// class. A plan without a mixture returns its predictions untagged, unchanged.
fn family_aware_eta_zero_predictions(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<ClassedPrediction>> {
    let Some(mixture) = &model.population_mixture else {
        return Ok(family_aware_eta_zero_predictions_for_plan(
            model,
            population,
            generic_ode_solver,
        )?
        .into_iter()
        .map(|prediction| ClassedPrediction {
            mixture_class: None,
            prediction,
        })
        .collect());
    };
    let mut classed = Vec::new();
    for class in &mixture.classes {
        let class_model = mantra_engine::bind_mixture_class(model, class)?;
        classed.extend(
            family_aware_eta_zero_predictions_for_plan(
                &class_model,
                population,
                generic_ode_solver,
            )?
            .into_iter()
            .map(|prediction| ClassedPrediction {
                mixture_class: Some(class.id.0.clone()),
                prediction,
            }),
        );
    }
    Ok(classed)
}

/// A warm-start cache for [`family_aware_population_objective`]'s group-bearing families (issue
/// #81 axis 1): one variant per family, holding exactly the cache type that family's own
/// population closure already accepts as `warm_start` (built for `mantra-fit`'s trust-region
/// loops — `crate::group_execution::GroupModeCache`/`GroupChainModeCache`/`GroupOccasionModeCache`,
/// each a `BTreeMap<String, Vec<f64>>` keyed by group/root label). [`Self::for_model`] picks the
/// variant once per `analyze_geometry` run, valid for every subsequent call in that run: a chart
/// perturbation only ever changes numeric fixed/Omega/residual coordinates, never a plan's
/// occasion/group structure, so the family — and therefore which cache variant applies — never
/// changes mid-run.
enum GeometryModeCache {
    None,
    Group(mantra_engine::group_execution::GroupModeCache),
    GroupChain(mantra_engine::group_chain_execution::GroupChainModeCache),
    GroupOccasion(mantra_engine::group_occasion_execution::GroupOccasionModeCache),
}

impl GeometryModeCache {
    fn for_model(model: &ExecutableModelPlan) -> Self {
        let has_occasion = model.occasion_block.is_some();
        let has_group = !model.group_chain.is_empty();
        match (has_occasion, has_group) {
            (false, true) => {
                let single_tier =
                    model.group_chain.len() == 1 && model.group_chain[0].parent.is_none();
                if single_tier {
                    GeometryModeCache::Group(mantra_engine::group_execution::GroupModeCache::new())
                } else {
                    GeometryModeCache::GroupChain(
                        mantra_engine::group_chain_execution::GroupChainModeCache::new(),
                    )
                }
            }
            (true, true) => GeometryModeCache::GroupOccasion(
                mantra_engine::group_occasion_execution::GroupOccasionModeCache::new(),
            ),
            _ => GeometryModeCache::None,
        }
    }
}

/// The population objective (`LaplaceContinuous`, or the declared adaptive Gauss-Hermite one on a plain plan, issue #252), occasion/group-aware (issue #81 axis 1 item C,
/// phase C-xiv): dispatches to each family's own already-validated population closure and
/// extracts `.objective`, mirroring `information_decomposition`'s own dispatch. Single-tier
/// group-only plans route through `group_population_closure` rather than `group_chain_
/// population_closure` (even though the latter's own scope guard accepts a single tier too) —
/// bit-for-bit parity between the two at tier depth 1 has not been independently verified here
/// either, the same caution `fixed_effect_expected_fim_decomposition` (mantra-information)
/// applies. `logdet_step` reuses `GeometryRequest.finite_difference_step` — no new request field
/// needed. Falls through to the pre-existing eta-only `evaluate_population` unchanged for a plan
/// with neither block.
///
/// **Warm-start cache (issue #81 axis 1), previously a named, not-attempted limitation**: the
/// group-bearing families are seeded from `mode_cache` (built once per `analyze_geometry` run by
/// [`GeometryModeCache::for_model`]) instead of always cold-starting, and record each call's
/// converged mode back into it via each closure's own `record_modes` — the exact write-on-success
/// discipline `crate::group_fit`'s trust-region loop already uses, extended from "across optimizer
/// iterations" to "across `analyze_geometry`'s probe branches of one fixed model." Recording
/// happens whenever the joint mode search itself succeeds, independent of whether `probe_branch`'s
/// own later prediction-alignment check subsequently marks that branch `Status::Failed` — a
/// deliberate, narrow simplification: the mode found is a legitimate warm start for the next
/// branch regardless of an unrelated downstream mismatch, not a claim that every recorded branch
/// is scientifically accepted the way `group_fit`'s own accepted-step gating is.
fn family_aware_population_objective(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    logdet_step: f64,
    mode_cache: &mut GeometryModeCache,
) -> Result<ObjectiveEvaluation> {
    let has_occasion = model.occasion_block.is_some();
    let has_group = !model.group_chain.is_empty();
    match (has_occasion, has_group) {
        (true, false) => {
            let closure = population_occasion_laplace_nll_closure(
                model,
                population,
                policy,
                &OccasionClosureSettings::default(),
                None,
            )?;
            let objective = closure.objective.ok_or_else(|| {
                MantraError::Numerical(
                    "population_occasion_laplace_nll_closure: at least one subject failed \
                     evaluation, no population objective to report"
                        .into(),
                )
            })?;
            Ok(ObjectiveEvaluation {
                objective,
                blocks: closure.objective_block_evaluations(),
            })
        }
        (false, true) => {
            mantra_engine::group_membership::require_connected_group_tree(
                model,
                "analyze_geometry",
            )?;
            let single_tier = model.group_chain.len() == 1 && model.group_chain[0].parent.is_none();
            if single_tier {
                let cache = match mode_cache {
                    GeometryModeCache::Group(cache) => cache,
                    _ => unreachable!(
                        "GeometryModeCache::for_model chose the matching variant for this model \
                         shape"
                    ),
                };
                let closure = population_group_laplace_nll_closure(
                    model,
                    population,
                    policy,
                    logdet_step,
                    Some(&*cache),
                )?;
                closure.record_modes(cache);
                Ok(ObjectiveEvaluation {
                    objective: closure.objective,
                    blocks: closure.objective_block_evaluations(),
                })
            } else {
                let cache = match mode_cache {
                    GeometryModeCache::GroupChain(cache) => cache,
                    _ => unreachable!(
                        "GeometryModeCache::for_model chose the matching variant for this model \
                         shape"
                    ),
                };
                let closure = population_group_chain_laplace_nll_closure(
                    model,
                    population,
                    policy,
                    logdet_step,
                    Some(&*cache),
                )?;
                closure.record_modes(cache);
                Ok(ObjectiveEvaluation {
                    objective: closure.objective,
                    blocks: closure.objective_block_evaluations(),
                })
            }
        }
        (true, true) => {
            let cache = match mode_cache {
                GeometryModeCache::GroupOccasion(cache) => cache,
                _ => unreachable!(
                    "GeometryModeCache::for_model chose the matching variant for this model shape"
                ),
            };
            let closure = population_group_occasion_laplace_nll_closure(
                model,
                population,
                policy,
                logdet_step,
                Some(&*cache),
            )?;
            closure.record_modes(cache);
            Ok(ObjectiveEvaluation {
                objective: closure.objective,
                blocks: closure.objective_block_evaluations(),
            })
        }
        // The plain subject-level plan scores the declared marginal approximation (issue #252): the
        // same objective the information operator of this request differentiates. The occasion and
        // group families have their own joint Laplace objectives and never reach an adaptive kind.
        (false, false) => {
            let evaluation = evaluate_population_with_approximation(
                model,
                population,
                policy,
                approximation,
                None,
                None,
            )?;
            Ok(ObjectiveEvaluation {
                objective: evaluation.objective_value()?,
                blocks: mantra_information::block_evaluations::of_population_evaluation(
                    &evaluation,
                ),
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn probe_branch(
    sign: i8,
    radius: f64,
    vector: &[f64],
    baseline_coordinates: &[f64],
    baseline_predictions: &[ClassedPrediction],
    baseline_objective: f64,
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    logdet_step: f64,
    chart: GeometryChart,
    labels: &[String],
    mode_cache: &mut GeometryModeCache,
) -> ProbeBranch {
    let chart_delta: Vec<f64> = vector
        .iter()
        .map(|value| f64::from(sign) * radius * value)
        .collect();
    let coordinates: Vec<f64> = baseline_coordinates
        .iter()
        .zip(&chart_delta)
        .map(|(coordinate, delta)| coordinate + delta)
        .collect();
    branch_at_coordinates(
        sign,
        chart_delta,
        &coordinates,
        baseline_predictions,
        baseline_objective,
        model,
        population,
        policy,
        approximation,
        logdet_step,
        chart,
        labels,
        mode_cache,
    )
}

/// Evaluates the population objective and eta-zero predictions at explicit chart `coordinates`
/// (a straight probe endpoint or a geodesic endpoint) with the weak-direction probes' semantics.
#[allow(clippy::too_many_arguments)]
fn branch_at_coordinates(
    sign: i8,
    chart_delta: Vec<f64>,
    coordinates: &[f64],
    baseline_predictions: &[ClassedPrediction],
    baseline_objective: f64,
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    logdet_step: f64,
    chart: GeometryChart,
    labels: &[String],
    mode_cache: &mut GeometryModeCache,
) -> ProbeBranch {
    let evaluated = (|| -> Result<(ExecutableModelPlan, ObjectiveEvaluation, Vec<ClassedPrediction>)> {
        let updated = model_at_chart_coordinates(chart, model, coordinates)?;
        let objective = family_aware_population_objective(
            &updated,
            population,
            policy,
            approximation,
            logdet_step,
            mode_cache,
        )?;
        let predictions =
            family_aware_eta_zero_predictions(&updated, population, policy.generic_ode_solver)?;
        if predictions.len() != baseline_predictions.len()
            || predictions
                .iter()
                .zip(baseline_predictions)
                .any(|(perturbed, baseline)| {
                    perturbed.mixture_class != baseline.mixture_class
                        || perturbed.prediction.subject != baseline.prediction.subject
                        || perturbed.prediction.source_row != baseline.prediction.source_row
                        || perturbed.prediction.time != baseline.prediction.time
                })
        {
            return Err(MantraError::Numerical(
                "perturbation prediction records do not match the baseline stream".into(),
            ));
        }
        Ok((updated, objective, predictions))
    })();
    match evaluated {
        Ok((updated, evaluation, predictions)) => ProbeBranch {
            sign,
            status: Status::Ok,
            chart_delta,
            parameter_values: chart_parameter_values(chart, &updated, labels),
            population_objective: Some(evaluation.objective),
            objective_change: Some(evaluation.objective - baseline_objective),
            unconverged_blocks: evaluation.unconverged_blocks(),
            predictions: predictions
                .iter()
                .zip(baseline_predictions)
                .map(|(perturbed, baseline)| ProbePrediction {
                    subject: perturbed.prediction.subject.clone(),
                    source_row: perturbed.prediction.source_row,
                    time: perturbed.prediction.time,
                    endpoint: (updated.endpoints.len() > 1).then(|| {
                        updated.endpoints[perturbed.prediction.endpoint]
                            .id
                            .0
                            .clone()
                    }),
                    mixture_class: perturbed.mixture_class.clone(),
                    baseline_prediction: baseline.prediction.prediction,
                    perturbed_prediction: perturbed.prediction.prediction,
                    prediction_change: perturbed.prediction.prediction
                        - baseline.prediction.prediction,
                })
                .collect(),
            error: None,
        },
        Err(error) => ProbeBranch {
            sign,
            status: Status::Failed,
            chart_delta,
            parameter_values: Vec::new(),
            population_objective: None,
            objective_change: None,
            predictions: Vec::new(),
            error: Some(error.to_string()),
            unconverged_blocks: Vec::new(),
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn build_probe(
    direction_index: usize,
    eigenvalue: f64,
    scaling: ProbeScaling,
    requested_distance: f64,
    radius: f64,
    capped: bool,
    vector: &[f64],
    baseline_coordinates: &[f64],
    baseline_predictions: &[ClassedPrediction],
    baseline_objective: f64,
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    logdet_step: f64,
    chart: GeometryChart,
    labels: &[String],
    mode_cache: &mut GeometryModeCache,
) -> WeakDirectionProbe {
    // An explicit loop, not `[-1, 1].into_iter().map(...)`, so `mode_cache` threads through as one
    // straightforward `&mut` borrow per branch rather than through a `FnMut` closure invoked twice.
    let mut branches = Vec::with_capacity(2);
    for sign in [-1, 1] {
        branches.push(probe_branch(
            sign,
            radius,
            vector,
            baseline_coordinates,
            baseline_predictions,
            baseline_objective,
            model,
            population,
            policy,
            approximation,
            logdet_step,
            chart,
            labels,
            mode_cache,
        ));
    }
    WeakDirectionProbe {
        direction_index,
        eigenvalue,
        scaling,
        requested_distance,
        chart_radius: radius,
        achieved_information_distance: radius * eigenvalue.max(0.0).sqrt(),
        capped,
        branches,
        quadratic_check: None,
    }
}

pub fn analyze_geometry(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GeometryRequest,
) -> Result<GeometryReport> {
    package.validate()?;
    request.validate()?;
    if request.profile_probes.is_some() {
        return Err(MantraError::Unsupported(
            "profile_probes re-optimize the nuisance coordinates with the mantra-explore \
             optimizer, which this crate cannot depend on; call \
             `mantra_api::geometry_probes::analyze_geometry_with_profile_probes` (or the `mantra \
             geometry` command) instead of `analyze_geometry`"
                .into(),
        ));
    }
    let model = package.compile()?;
    // Issue #81 axis 1 item C, phase C-xiv: real geometry support for the two fixed-effect
    // kinds (occasion/group-aware Gauss-Newton blocks, whose `parameters`/dimension are exactly
    // `model.free_fixed_coordinate_labels()`/`p`). Only these two kinds support an occasion/group
    // block at all; the Omega and residual charts (issue #226) have no occasion/group-covariance
    // generalization in `mantra-information` today, so they still route through the rejection
    // guards below like every other eta-only-only kind.
    let occasion_group_aware = matches!(
        request.information_kind,
        InformationKind::FixedEffectExpectedFimAtLatentZero
            | InformationKind::FixedEffectConditionalGaussNewtonLatentModes
    );
    if occasion_group_aware {
        // Issue #81 axis 3 phase 7: mirrors `information_decomposition`'s identical split — these
        // two kinds dispatch to occasion/group-specific closures not yet extended to resolve a
        // residual-effect binding at a nonzero conditional mode. Stays blanket-guarded until
        // phases 8-10.
        mantra_engine::reject_residual_effect_bindings(&model, "analyze_geometry")?;
    } else {
        mantra_engine::reject_occasion_level_random_effects(&model, "analyze_geometry")?;
        mantra_engine::reject_group_level_random_effects(&model, "analyze_geometry")?;
        // Issue #81 axis 3 phase 7: every other kind is eta-only and now supports a Subject-level
        // binding, since `information_decomposition` (which this function delegates its entire
        // computation to below) does.
        mantra_engine::reject_non_subject_residual_effect_bindings(&model, "analyze_geometry")?;
    }
    // Issue #226: which chart the declared kind's probe/perturbation machinery must operate on.
    // `VarianceComponentExpectedInformationLogCholesky` is rejected by `geometry_chart_for` itself
    // (its own chart is the occasion/group variance-component coordinates, not one this crate's
    // machinery below handles); every other kind maps onto the fixed-effect, Omega log-Cholesky,
    // or residual log-positive chart.
    let chart = geometry_chart_for(request.information_kind)?;
    let mut mixture_class_closure = None;
    let InformationDecomposition {
        information,
        subjects,
        records,
        failed_subjects,
    } = if request.information_kind == InformationKind::PopulationMixtureLaplaceNllObservedHessian {
        // The mixture closure also yields the per-class attribution (issue #260), so it is
        // evaluated once here rather than through `information_decomposition`'s dispatcher.
        let closure =
            mantra_information::population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                &model, population, policy, None,
            )?;
        let decomposition = mantra_information::mixture_hessian_with_weight_coordinates(
            &model, population, &closure,
        )?;
        mixture_class_closure = Some(closure);
        decomposition
    } else {
        information_decomposition(
            request.information_kind,
            &model,
            population,
            policy,
            request.finite_difference_step,
        )?
    };
    let baseline_coordinates = chart_baseline_coordinates(chart, &model)?;
    if information.parameters.len() != baseline_coordinates.len() {
        return Err(MantraError::Numerical(format!(
            "analyze_geometry: the declared information operator has {} parameter(s) but the \
             {chart:?} chart has {} coordinate(s); this is an internal inconsistency between \
             mantra-information's labeling and mantra-geometry's chart, not a request error",
            information.parameters.len(),
            baseline_coordinates.len()
        )));
    }
    let coordinate_targets = chart_targets(chart, &model);
    if coordinate_targets.len() != baseline_coordinates.len() {
        return Err(MantraError::Numerical(format!(
            "analyze_geometry: the {chart:?} chart has {} coordinate(s) but {} of them are named; \
             this is an internal inconsistency, not a request error",
            baseline_coordinates.len(),
            coordinate_targets.len()
        )));
    }
    let (spectral_summary, eigensystem, weak_indices) = spectrum(&information, request)?;
    let total_trace = trace(&information.values);
    let mut diagnostics = Vec::new();
    let mut status = Status::Ok;
    let symmetry_failed = eigensystem.symmetry_error > request.rank_relative_tolerance;
    if symmetry_failed {
        diagnostics.push(Diagnostic {
            code: "information_not_symmetric".into(),
            status: Status::Failed,
            message: "relative symmetry error exceeds the declared tolerance".into(),
            context: Default::default(),
        });
    }
    let materially_indefinite = eigensystem
        .values
        .iter()
        .any(|value| *value < -spectral_summary.absolute_eigenvalue_tolerance);
    if materially_indefinite {
        diagnostics.push(Diagnostic {
            code: "information_materially_indefinite".into(),
            status: Status::Failed,
            message: "an eigenvalue is negative beyond the declared numerical tolerance".into(),
            context: Default::default(),
        });
    }
    if symmetry_failed || materially_indefinite {
        status = Status::Failed;
    } else if spectral_summary.numerical_rank < information.parameters.len() {
        status = Status::NotIdentifiable;
        diagnostics.push(Diagnostic {
            code: "information_rank_deficient".into(),
            status: Status::NotIdentifiable,
            message: "the declared expected-information operator is numerically rank deficient"
                .into(),
            context: Default::default(),
        });
    } else if spectral_summary
        .full_condition_number
        .is_some_and(|condition| condition > request.ill_condition_threshold)
    {
        status = Status::Warning;
        diagnostics.push(Diagnostic {
            code: "information_ill_conditioned".into(),
            status: Status::Warning,
            message: "the condition number exceeds the declared threshold".into(),
            context: Default::default(),
        });
    }
    // Only the Fisher-weighted-Jacobian operators (eta=0 expected FIM and conditional
    // Gauss-Newton, and their occasion/group-aware generalizations — `accumulate_fixed_
    // information`'s own per-record sum is the same Gauss-Newton/LLOQ-blind approximation as
    // the eta-only kinds) approximate censored records by ignoring LLOQ; the observed-Hessian and
    // score-OPG operators differentiate the true BLQ/M3 conditional likelihood, so warning
    // about an "ignored" approximation there would be false.
    let ignores_censoring_curvature = matches!(
        request.information_kind,
        InformationKind::IndividualExpectedFimAtEtaZero
            | InformationKind::ConditionalGaussNewton
            | InformationKind::FixedEffectExpectedFimAtLatentZero
            | InformationKind::FixedEffectConditionalGaussNewtonLatentModes
    );
    if ignores_censoring_curvature
        && records
            .iter()
            .any(|record| record.record_state == "censored")
    {
        if status == Status::Ok {
            status = Status::Warning;
        }
        diagnostics.push(Diagnostic {
            code: "censoring_ignored_design_approximation".into(),
            status: Status::Warning,
            message: "censored sampling times use the uncensored continuous-outcome expected-information approximation; LLOQ values are ignored".into(),
            context: Default::default(),
        });
    }
    if !failed_subjects.is_empty() {
        if status == Status::Ok {
            status = Status::Warning;
        }
        diagnostics.push(Diagnostic {
            code: "information_subjects_failed_evaluation".into(),
            status: Status::Warning,
            message: format!(
                "{} of {} subject(s) failed numerical evaluation while building this information \
                 decomposition; the reported information/spectrum reflect only the accepted subset",
                failed_subjects.len(),
                failed_subjects.len() + subjects.len()
            ),
            context: [(
                "failed_subjects".to_string(),
                failed_subjects
                    .iter()
                    .map(|s| s.0.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
            )]
            .into_iter()
            .collect(),
        });
    }
    let baseline_predictions =
        family_aware_eta_zero_predictions(&model, population, policy.generic_ode_solver)?;
    // Issue #81 axis 1: one cache for the whole run (see `GeometryModeCache::for_model`'s own doc
    // comment for why a chart perturbation never invalidates the variant chosen here).
    let mut mode_cache = GeometryModeCache::for_model(&model);
    let approximation = objective_approximation(request.information_kind);
    let baseline = family_aware_population_objective(
        &model,
        population,
        policy,
        approximation,
        request.finite_difference_step,
        &mut mode_cache,
    )?;
    let baseline_objective = baseline.objective;
    let mut weak_direction_probes = Vec::new();
    for index in &weak_indices {
        let eigenvalue = eigensystem.values[*index];
        weak_direction_probes.push(build_probe(
            *index,
            eigenvalue,
            ProbeScaling::FixedChartRadius,
            request.fixed_chart_radius,
            request.fixed_chart_radius,
            false,
            &eigensystem.vectors[*index],
            &baseline_coordinates,
            &baseline_predictions,
            baseline_objective,
            &model,
            population,
            policy,
            approximation,
            request.finite_difference_step,
            chart,
            &information.parameters,
            &mut mode_cache,
        ));
        let ideal_radius = if eigenvalue > spectral_summary.absolute_eigenvalue_tolerance {
            request.information_distance / eigenvalue.sqrt()
        } else {
            f64::INFINITY
        };
        let radius = ideal_radius.min(request.information_scaled_chart_radius_cap);
        let capped =
            !ideal_radius.is_finite() || ideal_radius > request.information_scaled_chart_radius_cap;
        if capped {
            if status == Status::Ok {
                status = Status::Warning;
            }
            diagnostics.push(Diagnostic {
                code: "information_distance_probe_capped".into(),
                status: Status::Warning,
                message: format!(
                    "information-normalized probe for direction {} was capped in chart coordinates",
                    index
                ),
                context: Default::default(),
            });
        }
        weak_direction_probes.push(build_probe(
            *index,
            eigenvalue,
            ProbeScaling::UnitInformationDistance,
            request.information_distance,
            radius,
            capped,
            &eigensystem.vectors[*index],
            &baseline_coordinates,
            &baseline_predictions,
            baseline_objective,
            &model,
            population,
            policy,
            approximation,
            request.finite_difference_step,
            chart,
            &information.parameters,
            &mut mode_cache,
        ));
    }
    let metric_is_objective_curvature =
        information_is_objective_curvature(request.information_kind);
    for probe in &mut weak_direction_probes {
        probe.quadratic_check = quadratic_check(
            probe.eigenvalue,
            probe.chart_radius,
            &probe.branches,
            metric_is_objective_curvature,
        );
    }
    if weak_direction_probes
        .iter()
        .flat_map(|probe| &probe.branches)
        .any(|branch| branch.status == Status::Failed)
    {
        status = Status::Failed;
        diagnostics.push(Diagnostic {
            code: "weak_direction_probe_failed".into(),
            status: Status::Failed,
            message:
                "one or more perturbation branches failed; failed branches remain in the report"
                    .into(),
            context: Default::default(),
        });
    }
    let (metric_field_provenance, curvature_report, geodesic_probes) = match &request.curvature {
        None => (None, None, None),
        Some(curvature_request) => {
            if let Err(reason) = curvature::tensorial_metric_support(request.information_kind) {
                if matches!(status, Status::Ok | Status::Warning) {
                    status = Status::Unsupported;
                }
                diagnostics.push(Diagnostic {
                    code: "curvature_unsupported_for_information_kind".into(),
                    status: Status::Unsupported,
                    message: reason,
                    context: Default::default(),
                });
                (None, None, None)
            } else {
                let output = curvature::analyze_curvature(
                    curvature_request,
                    request.information_kind,
                    chart,
                    &information,
                    &eigensystem,
                    &baseline_coordinates,
                    &model,
                    population,
                    policy,
                    request.finite_difference_step,
                    &baseline_predictions,
                    baseline_objective,
                    &mut mode_cache,
                )?;
                let worst = [
                    Some(output.curvature.status),
                    output.geodesics.as_ref().map(|g| g.status),
                ]
                .into_iter()
                .flatten()
                .find(|s| *s == Status::Failed);
                if worst.is_some() {
                    status = Status::Failed;
                    diagnostics.push(Diagnostic {
                        code: "curvature_or_geodesic_section_failed".into(),
                        status: Status::Failed,
                        message: "curvature or a geodesic branch failed; details and failure \
                                  counts are in the curvature/geodesic_probes sections"
                            .into(),
                        context: Default::default(),
                    });
                } else if (output.curvature.status == Status::Warning
                    || output
                        .geodesics
                        .as_ref()
                        .is_some_and(|g| g.status == Status::Warning))
                    && status == Status::Ok
                {
                    status = Status::Warning;
                }
                (
                    Some(output.provenance),
                    Some(output.curvature),
                    output.geodesics,
                )
            }
        }
    };
    let ebe_sensitivity = if request.ebe_sensitivity_diagnostic {
        if let ApproximationKind::AdaptiveGaussHermite(nodes) = approximation.kind() {
            // The STOP-gradient closure differentiates the Laplace objective with the empirical
            // Bayes estimates held fixed; it has no adaptive Gauss-Hermite counterpart, and a
            // Laplace STOP-gradient beside an adaptive information operator would mix objectives.
            return Err(MantraError::Unsupported(format!(
                "ebe_sensitivity_diagnostic is not supported with PopulationAgqNllObservedHessian \
                 ({}): the STOP-gradient it contracts is the \
                 LaplaceContinuous one (issue #252)",
                nodes.label()
            )));
        }
        if occasion_group_aware {
            // `population_laplace_nll_implicit_adjoint_gradient` is the eta-only STOP-gradient
            // closure with no occasion/group-aware sibling built this phase — an explicit,
            // named rejection here rather than letting that function's own eta-only guard
            // produce a less specific error deeper in the call stack.
            return Err(MantraError::Unsupported(
                "ebe_sensitivity_diagnostic is not yet supported together with an occasion- or \
                 group-level random-effect block (issue #81 axis 1 item C, phase C-xiv): the \
                 STOP-gradient closure it needs has no occasion/group-aware sibling built yet"
                    .into(),
            ));
        }
        let adjoint = population_laplace_nll_implicit_adjoint_gradient(&model, population, policy)?;
        // Issue #226: slice the Laplace-adjoint theta layout by this chart's own segment offset
        // rather than by name equality — the Omega/residual charts' parameter labels never match
        // `theta_parameter_names`'s generic `omega_log_cholesky_{a}_{b}`-style names even though
        // the underlying coordinates are identical by position (the fixed-effect chart's own
        // segment happens to share exact names with `information.parameters` too, but that was
        // always a coincidence of both sides using `free_fixed_coordinate_labels()`).
        let (offset, len) = theta_segment(chart, &model);
        if adjoint.gradient.gradient.parameters.len() < offset + len
            || len != information.parameters.len()
        {
            return Err(MantraError::Validation(
                "EBE-sensitivity geometry requires the declared information operator's chart segment to match the Laplace gradient's theta layout in both offset and length".into(),
            ));
        }
        if materially_indefinite {
            return Err(MantraError::Validation(
                "EBE-sensitivity dual norms require a positive-semidefinite declared information operator".into(),
            ));
        }
        let full = adjoint.gradient.gradient.values[offset..offset + len].to_vec();
        let stop = adjoint.stop_values[offset..offset + len].to_vec();
        let correction = adjoint.ebe_sensitivity_correction[offset..offset + len].to_vec();
        let inner = |a: &[f64], b: &[f64]| {
            dual_metric_inner(
                a,
                b,
                &eigensystem,
                spectral_summary.absolute_eigenvalue_tolerance,
            )
        };
        let full_norm = inner(&full, &full).max(0.0).sqrt();
        let stop_norm = inner(&stop, &stop).max(0.0).sqrt();
        let correction_norm = inner(&correction, &correction).max(0.0).sqrt();
        let cosine = (full_norm > 0.0 && stop_norm > 0.0)
            .then(|| (inner(&full, &stop) / (full_norm * stop_norm)).clamp(-1.0, 1.0));
        Some(EbeSensitivityGeometry {
            parameters: information.parameters.clone(),
            chart: information.chart.clone(),
            metric_information_kind: information.kind,
            full_gradient_covector: full,
            stop_gradient_covector: stop,
            correction_covector: correction,
            full_dual_metric_norm: full_norm,
            stop_dual_metric_norm: stop_norm,
            correction_dual_metric_norm: correction_norm,
            correction_to_full_ratio: (full_norm > 0.0).then_some(correction_norm / full_norm),
            full_stop_dual_metric_cosine: cosine,
            resolved_metric_rank: spectral_summary.numerical_rank,
            max_adjoint_solve_relative_residual: adjoint.max_adjoint_solve_relative_residual,
            interpretation: "diagnostic only: STOP holds conditional modes fixed and is not an exact LaplaceContinuous gradient; norms use the pseudoinverse on the declared metric's resolved positive eigenspace".into(),
        })
    } else {
        None
    };
    // The theta chart contains the fixed effects, which do move the eta=0 predictions.
    if matches!(
        chart,
        GeometryChart::OmegaLogCholesky | GeometryChart::ResidualLogPositive
    ) {
        // Issue #226: eta=0 predictions depend only on fixed effects/the structural model, never
        // on Omega covariance or residual-error weighting, so every `prediction_change` in this
        // chart's weak-direction probes is `0.0` by construction — not a sign anything failed.
        // `objective_change` (which does depend on Omega/residual) is this chart's real signal.
        diagnostics.push(Diagnostic {
            code: "eta_zero_predictions_invariant_under_declared_chart".into(),
            status: Status::Ok,
            message: "predictions at latent = 0 do not depend on this chart's own coordinates \
                      (Omega/residual-error parameters); population_objective/objective_change is \
                      the primary diagnostic signal for this chart's weak-direction probes"
                .into(),
            context: Default::default(),
        });
    }
    if let Some(mixture) = &model.population_mixture {
        let overridden: Vec<&str> = mixture
            .classes
            .iter()
            .filter(|class| {
                mantra_information::mixture_class_omega_override_segment(&model, class).is_some()
            })
            .map(|class| class.id.0.as_str())
            .collect();
        if !overridden.is_empty() {
            let all = overridden.len() == mixture.classes.len();
            if all && status == Status::Ok {
                status = Status::Warning;
            }
            diagnostics.push(Diagnostic {
                code: if all {
                    "mixture_omega_coordinates_inert"
                } else {
                    "mixture_class_omega_overridden"
                }
                .into(),
                status: if all { Status::Warning } else { Status::Ok },
                message: format!(
                    "the theta chart's Omega coordinates are the plan's own subject-block \
                     covariance, which only classes WITHOUT a declared covariance override use; \
                     class(es) {} carry a fixed override, are never perturbed by an Omega probe, \
                     and contribute exactly zero to the Omega rows/columns of the information{}",
                    overridden.join(", "),
                    if all {
                        " — every class overrides, so the Omega block is identically zero"
                    } else {
                        ""
                    }
                ),
                context: [("classes".to_string(), overridden.join(", "))]
                    .into_iter()
                    .collect(),
            });
        }
        diagnostics.push(Diagnostic {
            code: if mixture_weight_dimension(&model) > 0 {
                "mixture_weights_are_chart_coordinates"
            } else {
                "mixture_weights_held_not_coordinates"
            }
            .into(),
            status: Status::Ok,
            message: if mixture_weight_dimension(&model) > 0 {
                "the fitted class weights are the trailing additive-log-ratio coordinates of the \
                 information matrix and the chart (last class is the reference); class \
                 contributions do not allocate their rows/columns"
                    .into()
            } else {
                "the class weights are declared Fixed: they are held at their declared values, \
                 not coordinates, so the information describes the remaining parameters \
                 conditional on them"
                    .into()
            },
            context: Default::default(),
        });
        diagnostics.push(Diagnostic {
            code: "probe_predictions_are_per_mixture_class".into(),
            status: Status::Ok,
            message: format!(
                "population_mixture {} has no single prediction at latent = 0: every probe \
                 prediction is reported once per declared class (tagged mixture_class) and is \
                 conditional on that class; population_objective/objective_change is the \
                 class-marginalized Laplace objective",
                mixture.id.0
            ),
            context: Default::default(),
        });
    }
    let block_evaluations = geometry_block_evaluations(
        &baseline,
        block_kind(&model),
        &weak_direction_probes,
        geodesic_probes.as_ref(),
    );
    if let Some(record) = &block_evaluations {
        diagnostics.extend(mantra_information::block_evaluations::diagnostics(record));
        if status == Status::Ok {
            status = Status::Warning;
        }
    }
    Ok(GeometryReport {
        schema_version: GEOMETRY_REPORT_SCHEMA.into(),
        status,
        diagnostics,
        provenance: Provenance {
            engine: "mantra".into(),
            engine_version: env!("CARGO_PKG_VERSION").into(),
            model_hash: package.semantic_hash()?,
            objective: Some(approximation.kind().declared_objective_name()),
            information_kind: Some(information_kind_label(information.kind)),
            coordinate_chart: information.chart.clone(),
            execution: policy.execution.provenance(),
        },
        request: request.clone(),
        runtime_policy: policy.clone(),
        evaluation_coordinates: information
            .parameters
            .iter()
            .zip(&baseline_coordinates)
            .map(|(parameter, value)| NamedValue {
                parameter: parameter.clone(),
                value: *value,
            })
            .collect(),
        coordinate_targets,
        information,
        spectrum: spectral_summary,
        subject_contributions: subject_geometry(
            &subjects,
            total_trace,
            &weak_indices,
            &eigensystem,
        ),
        record_contributions: record_geometry(&records, total_trace, &weak_indices, &eigensystem),
        mixture_class_contributions: mixture_class_geometry(
            mixture_class_closure.as_ref(),
            total_trace,
            &weak_indices,
            &eigensystem,
        ),
        weak_direction_probes,
        ebe_sensitivity,
        metric_field_provenance,
        curvature: curvature_report,
        geodesic_probes,
        profile_probes: Vec::new(),
        block_evaluations,
    })
}

/// What one of `model`'s Laplace blocks is, as its population objective evaluates it.
fn block_kind(model: &ExecutableModelPlan) -> mantra_information::BlockKind {
    use mantra_information::BlockKind;
    match (model.occasion_block.is_some(), model.group_chain.is_empty()) {
        (true, true) => BlockKind::SubjectWithOccasions,
        (false, true) => BlockKind::Subject,
        (true, false) => BlockKind::GroupWithOccasions,
        (false, false) if model.group_chain.len() == 1 && model.group_chain[0].parent.is_none() => {
            BlockKind::Group
        }
        (false, false) => BlockKind::GroupChainUnit,
    }
}

/// The record of the population objective's evaluations behind the report (issue #283): the
/// analysed point's, the reported point, and every probe and geodesic endpoint that has a value.
fn geometry_block_evaluations(
    baseline: &ObjectiveEvaluation,
    kind: mantra_information::BlockKind,
    weak_direction_probes: &[WeakDirectionProbe],
    geodesic_probes: Option<&curvature::GeodesicProbesReport>,
) -> Option<mantra_information::BlockEvaluationReport> {
    let mut evaluations = mantra_information::BlockEvaluations::default();
    evaluations.record(baseline.blocks.iter().cloned());
    let total = baseline.blocks.len();
    let branches = weak_direction_probes
        .iter()
        .flat_map(|probe| &probe.branches)
        .chain(
            geodesic_probes
                .into_iter()
                .flat_map(|report| &report.probes)
                .flat_map(|probe| &probe.branches)
                .filter_map(|branch| branch.endpoint_evaluation.as_ref()),
        );
    for branch in branches.filter(|branch| branch.population_objective.is_some()) {
        evaluations.record_unconverged(total, &branch.unconverged_blocks);
    }
    mantra_information::block_evaluations::report(
        &evaluations,
        kind,
        total,
        &baseline.blocks,
        mantra_information::BlockReader::Geometry,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, load_event_document};

    /// The Louis information is a Monte Carlo estimate over declared chains: geometry's probes do
    /// not consume it, and the refusal says where it is evaluated (issue #54).
    #[test]
    fn geometry_refuses_the_louis_information_by_name() {
        let Err(error) = geometry_chart_for(InformationKind::CompleteDataLouis) else {
            panic!("the Louis information has no geometry chart");
        };
        let error = error.to_string();
        assert!(
            error.contains("does not consume CompleteDataLouis")
                && error.contains("--louis-request"),
            "{error}"
        );
    }

    /// Every unit variant's provenance label is the kind's own serde name, and each parameterized
    /// kind names its parameters (a non-default grid factor only when it is not the default).
    #[test]
    fn information_kind_labels_mirror_the_wire_names_and_name_their_parameters() {
        use mantra_information::first_order_marginal::FirstOrderInformationVariant;
        use mantra_information::linearization::LinearizationPoint;
        use mantra_model::GridFactor;
        use InformationKind::*;
        for kind in [
            EventTimeExpectedInformationAtEtaZero,
            IndividualExpectedFimAtEtaZero,
            ConditionalGaussNewton,
            PopulationExpectedCurvatureNllObservedHessian,
            PopulationObservedHessian,
            SubjectScoreOuterProduct,
            OmegaExpectedInformationLogCholesky,
            ResidualExpectedInformationLogPositive,
            PopulationConditionalNllObservedHessian,
            PopulationLaplaceNllObservedHessian,
            MonteCarloExpectedFim,
            LaplaceExpectedScoreInformation,
            CompleteDataLouis,
            PopulationMixtureLaplaceNllObservedHessian,
            FixedEffectExpectedFimAtLatentZero,
            FixedEffectConditionalGaussNewtonLatentModes,
            VarianceComponentExpectedInformationLogCholesky,
        ] {
            let wire = serde_json::to_value(kind).unwrap();
            assert_eq!(
                Some(information_kind_label(kind).as_str()),
                wire.as_str(),
                "{kind:?}"
            );
        }
        let five = std::num::NonZeroUsize::new(5).unwrap();
        for (kind, expected) in [
            (
                PopulationAgqNllObservedHessian {
                    nodes_per_dimension: five,
                    grid_factor: GridFactor::LowerCholeskyOfInverse,
                    anchor: mantra_model::GridAnchor::default(),
                },
                "population_agq_nll_observed_hessian_5_nodes",
            ),
            (
                PopulationAgqNllObservedHessian {
                    nodes_per_dimension: five,
                    grid_factor: GridFactor::InverseTransposeCholesky,
                    anchor: mantra_model::GridAnchor::default(),
                },
                "population_agq_nll_observed_hessian_5_nodes_inverse_transpose_cholesky",
            ),
            (
                PopulationMixtureAgqNllObservedHessian {
                    nodes_per_dimension: five,
                    grid_factor: GridFactor::InverseTransposeCholesky,
                    anchor: mantra_model::GridAnchor::default(),
                },
                "population_mixture_agq_nll_observed_hessian_5_nodes_inverse_transpose_cholesky",
            ),
            (
                FirstOrderFisherRao {
                    variant: FirstOrderInformationVariant::BlockDiagonal,
                    linearization: LinearizationPoint::Zero,
                },
                "first_order_fisher_rao_block_diagonal",
            ),
            (
                FirstOrderFisherRao {
                    variant: FirstOrderInformationVariant::Full,
                    linearization: LinearizationPoint::ConditionalMode,
                },
                "first_order_conditional_fisher_rao_full",
            ),
            (
                PriorMomentGaussianFisherRao {
                    variant: FirstOrderInformationVariant::Full,
                    points_per_dimension: 3,
                },
                "prior_moment_gaussian_fisher_rao_full_3_points",
            ),
        ] {
            assert_eq!(information_kind_label(kind), expected, "{kind:?}");
        }
    }

    /// Issue #52: geometry has no Π block, so an occasion-level model is rejected up front.
    #[test]
    fn geometry_rejects_occasion_level_random_effects() {
        let package: ModelPackage = serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap();
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov.events.json"
        ))
        .unwrap();
        let population = mantra_data::compile_event_document(&loaded.document).unwrap();
        let error = analyze_geometry(
            &package,
            &population,
            &RuntimePolicy::default(),
            &GeometryRequest::default(),
        )
        .unwrap_err();
        assert!(
            matches!(&error, MantraError::Unsupported(m) if m.starts_with("analyze_geometry")),
            "{error}"
        );
    }

    /// Issue #81 axis 1 item C, phase C-xiv: `analyze_geometry` now produces a real report for an
    /// occasion-bearing model with either new fixed-effect kind — a finite, symmetric,
    /// correctly-dimensioned information matrix, evaluation coordinates matching the model's own
    /// fixed-effect values, and at least one weak-direction probe with a successful branch (not
    /// merely "doesn't error").
    #[test]
    fn geometry_supports_the_two_fixed_effect_kinds_on_an_occasion_only_model() {
        let package: ModelPackage = serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap();
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov.events.json"
        ))
        .unwrap();
        let population = mantra_data::compile_event_document(&loaded.document).unwrap();
        for kind in [
            InformationKind::FixedEffectExpectedFimAtLatentZero,
            InformationKind::FixedEffectConditionalGaussNewtonLatentModes,
        ] {
            let report = analyze_geometry(
                &package,
                &population,
                &RuntimePolicy::default(),
                &GeometryRequest {
                    information_kind: kind,
                    ..GeometryRequest::default()
                },
            )
            .unwrap();
            assert_eq!(report.information.kind, kind);
            let p = report.information.parameters.len();
            assert_eq!(p, 3, "log_CL, log_V, log_Ka");
            assert_eq!(report.evaluation_coordinates.len(), p);
            for row in &report.information.values {
                assert_eq!(row.len(), p);
                for value in row {
                    assert!(value.is_finite());
                }
            }
            assert!(
                !report.weak_direction_probes.is_empty(),
                "{kind:?}: expected at least one weak-direction probe"
            );
            assert!(
                report
                    .weak_direction_probes
                    .iter()
                    .flat_map(|probe| &probe.branches)
                    .any(|branch| branch.status == Status::Ok),
                "{kind:?}: expected at least one successful probe branch"
            );
        }
    }

    /// A one-compartment-oral package with a Subject-level residual-effect binding (`SIGMA_PROP`
    /// bound to `ETA_CL`) spliced into `residual_effects`, mirroring `mantra-information`'s own
    /// `residual_fixture` convention.
    fn residual_bound_package() -> ModelPackage {
        let mut model_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        model_value["scientific_model"]["residual_effects"] = serde_json::json!([{
            "id": "ROG_SIGMA_PROP",
            "scale": "SIGMA_PROP",
            "effect": "ETA_CL"
        }]);
        serde_json::from_value(model_value).unwrap()
    }

    fn one_compartment_oral_population() -> SegmentedPopulation {
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        mantra_data::compile_event_document(&loaded.document).unwrap()
    }

    /// Issue #81 axis 3 phase 7: every eta-only `InformationKind` this crate supports now handles
    /// a Subject-level residual-effect binding, since `analyze_geometry` delegates its entire
    /// computation to `information_decomposition`, already verified for this case. A wiring check
    /// (the underlying math already has its own dedicated coverage in `mantra-information`), not a
    /// re-derivation.
    #[test]
    fn geometry_supports_a_subject_level_residual_effect_binding() {
        let package = residual_bound_package();
        let population = one_compartment_oral_population();
        for kind in [
            InformationKind::IndividualExpectedFimAtEtaZero,
            InformationKind::ConditionalGaussNewton,
            InformationKind::OmegaExpectedInformationLogCholesky,
            InformationKind::ResidualExpectedInformationLogPositive,
        ] {
            let report = analyze_geometry(
                &package,
                &population,
                &RuntimePolicy::default(),
                &GeometryRequest {
                    information_kind: kind,
                    ..GeometryRequest::default()
                },
            )
            .unwrap_or_else(|error| {
                panic!("{kind:?} should support a Subject-level residual-effect binding: {error}")
            });
            for row in &report.information.values {
                for &value in row {
                    assert!(value.is_finite(), "{kind:?}: non-finite information value");
                }
            }
        }
    }

    /// Issue #81 axis 3 phase 7: a Subject-level residual-effect binding combined with an
    /// occasion/group-bearing plan is a distinct, still-unsupported combination — mirrors
    /// `mantra-information`'s identical test and rationale.
    #[test]
    fn geometry_still_rejects_a_residual_effect_binding_combined_with_an_occasion_block() {
        let mut model_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap();
        model_value["scientific_model"]["residual_effects"] = serde_json::json!([{
            "id": "ROG_SIGMA_PROP",
            "scale": "SIGMA_PROP",
            "effect": "ETA_CL"
        }]);
        let package: ModelPackage = serde_json::from_value(model_value).unwrap();
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov.events.json"
        ))
        .unwrap();
        let population = mantra_data::compile_event_document(&loaded.document).unwrap();

        let error = analyze_geometry(
            &package,
            &population,
            &RuntimePolicy::default(),
            &GeometryRequest {
                information_kind: InformationKind::FixedEffectConditionalGaussNewtonLatentModes,
                ..GeometryRequest::default()
            },
        )
        .expect_err("a residual-effect binding combined with an occasion block must still reject");
        assert!(
            matches!(&error, MantraError::Unsupported(m) if m.contains("issue #81")),
            "{error}"
        );
    }

    /// The group+occasion combination (issue #81 axis 1 item C): `analyze_geometry` produces a
    /// real report for the two fixed-effect kinds on the real `one_compartment_iv_bolus_group_iov`
    /// fixture, and `VarianceComponentExpectedInformationLogCholesky` — deliberately out of scope
    /// for geometry this phase — stays rejected exactly as before.
    #[test]
    fn geometry_supports_the_two_fixed_effect_kinds_on_a_group_occasion_model() {
        let package: ModelPackage = serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_iv_bolus_group_iov.model.json"
        ))
        .unwrap();
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_iv_bolus_group_iov.events.json"
        ))
        .unwrap();
        let population = mantra_data::compile_event_document(&loaded.document).unwrap();
        for kind in [
            InformationKind::FixedEffectExpectedFimAtLatentZero,
            InformationKind::FixedEffectConditionalGaussNewtonLatentModes,
        ] {
            let report = analyze_geometry(
                &package,
                &population,
                &RuntimePolicy::default(),
                &GeometryRequest {
                    information_kind: kind,
                    ..GeometryRequest::default()
                },
            )
            .unwrap();
            assert_eq!(report.information.kind, kind);
            assert_eq!(report.information.parameters.len(), 2, "log_CL, log_V");
        }
        let error = analyze_geometry(
            &package,
            &population,
            &RuntimePolicy::default(),
            &GeometryRequest {
                information_kind: InformationKind::VarianceComponentExpectedInformationLogCholesky,
                ..GeometryRequest::default()
            },
        )
        .unwrap_err();
        assert!(
            matches!(&error, MantraError::Unsupported(m) if m.starts_with("analyze_geometry")),
            "{error}"
        );
    }

    /// A single-tier group-only model (no occasion block) — the third of the three occasion/group
    /// shapes geometry now supports, splicing a `SITE` group block onto `one_compartment_oral`
    /// exactly the way `mantra_information::tests::group_fixture` does.
    #[test]
    fn geometry_supports_the_two_fixed_effect_kinds_on_a_group_only_model() {
        let mut model_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        model_value["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOG_SITE",
                "effects": ["KAPPA_SITE"],
                "covariance": [[0.01]],
                "level": {"group": {"covariate": "SITE"}}
            }));
        let package: ModelPackage = serde_json::from_value(model_value).unwrap();

        let mut events_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        events_value["covariates"] = serde_json::json!([{
            "id": "SITE", "value": {"type": "categorical", "levels": ["S1", "S2"]},
            "missingness": {"policy": "forbidden"}
        }]);
        let records = events_value["records"].as_array_mut().unwrap();
        records.push(serde_json::json!({
            "subject": "subject-1", "time": 0.0, "order": null, "source_row": 1000,
            "kind": "covariate_value", "covariate": "SITE", "value": "S1"
        }));
        records.push(serde_json::json!({
            "subject": "subject-2", "time": 0.0, "order": null, "source_row": 1001,
            "kind": "covariate_value", "covariate": "SITE", "value": "S1"
        }));
        let document =
            mantra_data::load_event_document(&serde_json::to_vec(&events_value).unwrap())
                .unwrap()
                .document;
        let population = mantra_data::compile_event_document(&document).unwrap();

        for kind in [
            InformationKind::FixedEffectExpectedFimAtLatentZero,
            InformationKind::FixedEffectConditionalGaussNewtonLatentModes,
        ] {
            let report = analyze_geometry(
                &package,
                &population,
                &RuntimePolicy::default(),
                &GeometryRequest {
                    information_kind: kind,
                    ..GeometryRequest::default()
                },
            )
            .unwrap();
            assert_eq!(report.information.kind, kind);
            assert_eq!(
                report.information.parameters.len(),
                3,
                "log_CL, log_V, log_Ka"
            );
            for row in &report.information.values {
                for value in row {
                    assert!(value.is_finite());
                }
            }
        }
    }

    /// Issue #81 axis 1: `GeometryModeCache` must actually be populated by
    /// `family_aware_population_objective` (via each closure's own `record_modes`), and warm-
    /// starting a second, identical call from that cache must converge to the same objective as a
    /// cold start — the whole point of a warm start is a faster path to the same answer, never a
    /// different one.
    #[test]
    fn geometry_mode_cache_is_populated_and_warm_starting_does_not_change_the_objective() {
        let mut model_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        model_value["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOG_SITE",
                "effects": ["KAPPA_SITE"],
                "covariance": [[0.01]],
                "level": {"group": {"covariate": "SITE"}}
            }));
        let package: ModelPackage = serde_json::from_value(model_value).unwrap();
        let model = package.compile().unwrap();

        let mut events_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        events_value["covariates"] = serde_json::json!([{
            "id": "SITE", "value": {"type": "categorical", "levels": ["S1", "S2"]},
            "missingness": {"policy": "forbidden"}
        }]);
        let records = events_value["records"].as_array_mut().unwrap();
        records.push(serde_json::json!({
            "subject": "subject-1", "time": 0.0, "order": null, "source_row": 1000,
            "kind": "covariate_value", "covariate": "SITE", "value": "S1"
        }));
        records.push(serde_json::json!({
            "subject": "subject-2", "time": 0.0, "order": null, "source_row": 1001,
            "kind": "covariate_value", "covariate": "SITE", "value": "S1"
        }));
        let document =
            mantra_data::load_event_document(&serde_json::to_vec(&events_value).unwrap())
                .unwrap()
                .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        let policy = RuntimePolicy::default();

        let mut cache = GeometryModeCache::for_model(&model);
        let GeometryModeCache::Group(_) = &cache else {
            panic!("expected a single-tier Group cache for this fixture");
        };
        let cold_objective = family_aware_population_objective(
            &model,
            &population,
            &policy,
            MarginalApproximation::LaplaceContinuous,
            1e-4,
            &mut cache,
        )
        .unwrap()
        .objective;
        let GeometryModeCache::Group(group_cache) = &cache else {
            unreachable!()
        };
        assert!(
            group_cache.seed_for("S1").is_some(),
            "record_modes should have populated the cache after a successful evaluation"
        );

        let warm_objective = family_aware_population_objective(
            &model,
            &population,
            &policy,
            MarginalApproximation::LaplaceContinuous,
            1e-4,
            &mut cache,
        )
        .unwrap()
        .objective;
        assert!(
            (cold_objective - warm_objective).abs() < 1e-9,
            "cold={cold_objective} warm={warm_objective}"
        );
    }

    fn test_information(values: Vec<Vec<f64>>) -> InformationMatrix {
        let dimension = values.len();
        InformationMatrix {
            kind: InformationKind::IndividualExpectedFimAtEtaZero,
            parameters: (0..dimension).map(|index| format!("p{index}")).collect(),
            chart: "test".into(),
            expectation: "test".into(),
            random_effect_treatment: "test".into(),
            observation_model: "test".into(),
            censoring_treatment: "test".into(),
            missing_treatment: "test".into(),
            regularization: 0.0,
            factorization_status: "test".into(),
            values,
        }
    }

    #[test]
    fn eigenanalysis_recovers_rotated_known_spectrum() {
        let root_half = 0.5_f64.sqrt();
        let matrix = vec![vec![3.0, 2.0], vec![2.0, 3.0]];
        let result = symmetric_eigen(&matrix).unwrap();
        let reference = mantra_reference::symmetric_2x2_eigenvalues(3.0, 2.0, 3.0);
        assert!((result.values[0] - reference[0]).abs() < 1e-12);
        assert!((result.values[1] - reference[1]).abs() < 1e-12);
        assert!((result.vectors[0][0] - root_half).abs() < 1e-12);
        assert!((result.vectors[0][1] - root_half).abs() < 1e-12);
        for (value, vector) in result.values.iter().zip(&result.vectors) {
            let residual: f64 = matrix
                .iter()
                .zip(vector)
                .map(|(row, component)| {
                    let product: f64 = row.iter().zip(vector).map(|(a, b)| a * b).sum();
                    (product - value * component).powi(2)
                })
                .sum();
            assert!(residual.sqrt() < 1e-12);
        }
    }

    #[test]
    fn rank_deficient_spectrum_is_not_inflated() {
        let information = test_information(vec![vec![1.0, 1.0], vec![1.0, 1.0]]);
        let (summary, _, _) = spectrum(&information, &GeometryRequest::default()).unwrap();
        assert_eq!(summary.numerical_rank, 1);
        assert!(summary.full_condition_number.is_none());
        assert!((summary.entropy_effective_rank - 1.0).abs() < 1e-12);
    }

    #[test]
    fn repeated_ill_conditioned_and_indefinite_spectra_remain_explicit() {
        let repeated = symmetric_eigen(&[
            vec![4.0, 0.0, 0.0],
            vec![0.0, 4.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ])
        .unwrap();
        assert_eq!(repeated.values, vec![4.0, 4.0, 1.0]);

        let request = GeometryRequest {
            rank_relative_tolerance: 1e-14,
            ..GeometryRequest::default()
        };
        let ill_conditioned = test_information(vec![vec![1.0, 0.0], vec![0.0, 1e-12]]);
        let (summary, _, _) = spectrum(&ill_conditioned, &request).unwrap();
        assert_eq!(summary.numerical_rank, 2);
        assert!(summary.full_condition_number.unwrap() > request.ill_condition_threshold);

        let indefinite = symmetric_eigen(&[vec![2.0, 0.0], vec![0.0, -0.1]]).unwrap();
        assert!(indefinite.values[1] < -0.09);
    }

    #[test]
    fn report_recomposes_records_and_probes_match_independent_oral_formula() {
        let package: ModelPackage = serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let records = loaded.document.records;
        let population = compile_events(&records).unwrap();
        let report = analyze_geometry(
            &package,
            &population,
            &RuntimePolicy::default(),
            &GeometryRequest::default(),
        )
        .unwrap();
        assert_eq!(report.status, Status::Warning);
        assert_eq!(report.record_contributions.len(), records.len());
        assert_eq!(report.spectrum.numerical_rank, 3);
        assert_eq!(report.weak_direction_probes.len(), 2);
        for i in 0..3 {
            for j in 0..3 {
                let recomposed: f64 = report
                    .record_contributions
                    .iter()
                    .map(|record| record.values[i][j])
                    .sum();
                assert!((recomposed - report.information.values[i][j]).abs() < 1e-10);
            }
        }
        let fixed_probe = &report.weak_direction_probes[0];
        assert_eq!(fixed_probe.scaling, ProbeScaling::FixedChartRadius);
        let delta_norm = fixed_probe.branches[0]
            .chart_delta
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        assert!((delta_norm - 0.1).abs() < 1e-12);
        let branch = &fixed_probe.branches[0];
        let value = |name: &str| {
            branch
                .parameter_values
                .iter()
                .find(|item| item.parameter == name)
                .unwrap()
                .value
        };
        let first = branch
            .predictions
            .iter()
            .find(|prediction| prediction.source_row == 1)
            .unwrap();
        let reference = mantra_reference::one_compartment_oral(
            100.0,
            value("CL"),
            value("V"),
            value("Ka"),
            first.time,
        );
        assert!((first.perturbed_prediction - reference).abs() < 1e-12);

        let capped_request = GeometryRequest {
            information_scaled_chart_radius_cap: 0.01,
            ..GeometryRequest::default()
        };
        let capped = analyze_geometry(
            &package,
            &population,
            &RuntimePolicy::default(),
            &capped_request,
        )
        .unwrap();
        assert!(capped.weak_direction_probes[1].capped);
        assert!(capped
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "information_distance_probe_capped"));
    }

    #[test]
    fn ebe_sensitivity_geometry_reports_dual_metric_stop_correction() {
        let package: ModelPackage = serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let population = compile_events(&loaded.document.records).unwrap();
        let request = GeometryRequest {
            ebe_sensitivity_diagnostic: true,
            ..GeometryRequest::default()
        };
        let report =
            analyze_geometry(&package, &population, &RuntimePolicy::default(), &request).unwrap();
        let diagnostic = report.ebe_sensitivity.unwrap();
        assert_eq!(diagnostic.parameters, report.information.parameters);
        assert!(diagnostic.full_dual_metric_norm.is_finite());
        assert!(diagnostic.correction_dual_metric_norm.is_finite());
        assert!(diagnostic.max_adjoint_solve_relative_residual < 1e-10);
        for i in 0..diagnostic.parameters.len() {
            assert!(
                (diagnostic.full_gradient_covector[i]
                    - diagnostic.stop_gradient_covector[i]
                    - diagnostic.correction_covector[i])
                    .abs()
                    < 1e-10
            );
        }
    }

    /// Issue #226: `analyze_geometry` on the Omega log-Cholesky chart. The fixture has 3 free etas
    /// (no replication/holding), so this chart's dimension is 6 — distinct from the fixed-effect
    /// chart's `p = 3` — so any accidental fallback to `model.free_fixed_coordinates()` is caught
    /// by dimension alone, and `evaluation_coordinates`' *values* are checked against an
    /// independently computed `SpdPoint::coordinates()`, which the old `.zip()`-truncation bug
    /// would have silently mismatched rather than errored.
    #[test]
    fn geometry_supports_omega_chart_on_an_eta_only_model() {
        let package: ModelPackage = serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let population = compile_events(&loaded.document.records).unwrap();
        let request = GeometryRequest {
            information_kind: InformationKind::OmegaExpectedInformationLogCholesky,
            ..GeometryRequest::default()
        };
        let report =
            analyze_geometry(&package, &population, &RuntimePolicy::default(), &request).unwrap();
        assert_eq!(
            report.information.kind,
            InformationKind::OmegaExpectedInformationLogCholesky
        );
        assert_eq!(
            report.information.parameters.len(),
            6,
            "3x3 free Omega -> 6 log-Cholesky coordinates"
        );
        assert_ne!(
            report.information.parameters.len(),
            3,
            "must not fall back to the p=3 fixed-effect chart"
        );
        assert_eq!(report.evaluation_coordinates.len(), 6);

        let model = package.compile().unwrap();
        let expected_coordinates = model
            .free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap();
        for (named, expected) in report
            .evaluation_coordinates
            .iter()
            .zip(&expected_coordinates)
        {
            assert!(
                (named.value - expected).abs() < 1e-10,
                "{named:?} vs {expected}"
            );
        }

        assert!(
            report
                .weak_direction_probes
                .iter()
                .flat_map(|probe| &probe.branches)
                .any(|branch| branch.status == Status::Ok
                    && branch
                        .objective_change
                        .is_some_and(|change| change.abs() > 1e-8)
                    && branch
                        .predictions
                        .iter()
                        .all(|prediction| prediction.prediction_change.abs() < 1e-10)),
            "expected at least one successful probe with a nonzero objective_change and \
             zero prediction_change (eta=0 predictions don't depend on Omega)"
        );
        assert!(report
            .diagnostics
            .iter()
            .any(|d| d.code == "eta_zero_predictions_invariant_under_declared_chart"));
    }

    /// Issue #226: `analyze_geometry` on the residual log-positive chart. The fixture has 2
    /// residual parameters (`SIGMA_ADD`, `SIGMA_PROP`) — distinct from both `p = 3` and the
    /// Omega chart's dimension 6.
    #[test]
    fn geometry_supports_residual_chart_on_an_eta_only_model() {
        let package: ModelPackage = serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let population = compile_events(&loaded.document.records).unwrap();
        let request = GeometryRequest {
            information_kind: InformationKind::ResidualExpectedInformationLogPositive,
            ..GeometryRequest::default()
        };
        let report =
            analyze_geometry(&package, &population, &RuntimePolicy::default(), &request).unwrap();
        assert_eq!(
            report.information.kind,
            InformationKind::ResidualExpectedInformationLogPositive
        );
        assert_eq!(
            report.information.parameters.len(),
            2,
            "SIGMA_ADD, SIGMA_PROP"
        );
        assert_ne!(
            report.information.parameters.len(),
            3,
            "must not fall back to the p=3 fixed-effect chart"
        );
        assert_eq!(report.evaluation_coordinates.len(), 2);

        let model = package.compile().unwrap();
        let expected_coordinates = model.free_residual_log_coordinates();
        for (named, expected) in report
            .evaluation_coordinates
            .iter()
            .zip(&expected_coordinates)
        {
            assert!(
                (named.value - expected).abs() < 1e-10,
                "{named:?} vs {expected}"
            );
        }

        assert!(
            report
                .weak_direction_probes
                .iter()
                .flat_map(|probe| &probe.branches)
                .any(|branch| branch.status == Status::Ok
                    && branch
                        .objective_change
                        .is_some_and(|change| change.abs() > 1e-8)
                    && branch
                        .predictions
                        .iter()
                        .all(|prediction| prediction.prediction_change.abs() < 1e-10)),
            "expected at least one successful probe with a nonzero objective_change and \
             zero prediction_change (eta=0 predictions don't depend on residual error)"
        );
    }

    /// Issue #226: EBE-sensitivity slices the Laplace-adjoint theta layout by this chart's own
    /// segment offset (`theta_segment`), not by name equality — proving `full == stop +
    /// correction` still holds elementwise for the Omega/residual segments, exactly as it already
    /// does for the fixed-effect segment.
    #[test]
    fn geometry_ebe_sensitivity_works_for_omega_and_residual_charts() {
        let package: ModelPackage = serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let population = compile_events(&loaded.document.records).unwrap();
        for kind in [
            InformationKind::OmegaExpectedInformationLogCholesky,
            InformationKind::ResidualExpectedInformationLogPositive,
        ] {
            let request = GeometryRequest {
                information_kind: kind,
                ebe_sensitivity_diagnostic: true,
                ..GeometryRequest::default()
            };
            let report =
                analyze_geometry(&package, &population, &RuntimePolicy::default(), &request)
                    .unwrap();
            let diagnostic = report.ebe_sensitivity.unwrap();
            assert_eq!(diagnostic.parameters, report.information.parameters);
            assert!(diagnostic.full_dual_metric_norm.is_finite());
            assert!(diagnostic.correction_dual_metric_norm.is_finite());
            for i in 0..diagnostic.parameters.len() {
                assert!(
                    (diagnostic.full_gradient_covector[i]
                        - diagnostic.stop_gradient_covector[i]
                        - diagnostic.correction_covector[i])
                        .abs()
                        < 1e-8,
                    "{kind:?} index {i}"
                );
            }
        }
    }

    #[test]
    fn non_default_information_kind_dispatches_and_declares_itself() {
        let package: ModelPackage = serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let population = compile_events(&loaded.document.records).unwrap();

        let gauss_newton_request = GeometryRequest {
            information_kind: InformationKind::ConditionalGaussNewton,
            ..GeometryRequest::default()
        };
        let report = analyze_geometry(
            &package,
            &population,
            &RuntimePolicy::default(),
            &gauss_newton_request,
        )
        .unwrap();
        assert_eq!(
            report.information.kind,
            InformationKind::ConditionalGaussNewton
        );
        assert_eq!(
            report.provenance.information_kind.as_deref(),
            Some("conditional_gauss_newton")
        );
        assert!(report
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "censoring_ignored_design_approximation"));

        // The observed-Hessian operator differentiates the true censored likelihood, so the
        // "LLOQ ignored" diagnostic must not fire even though the fixture has a censored
        // record (unlike the Fisher-weighted-Jacobian kinds checked above).
        let hessian_request = GeometryRequest {
            information_kind: InformationKind::PopulationObservedHessian,
            ..GeometryRequest::default()
        };
        let hessian_report = analyze_geometry(
            &package,
            &population,
            &RuntimePolicy::default(),
            &hessian_request,
        )
        .unwrap();
        assert_eq!(
            hessian_report.provenance.information_kind.as_deref(),
            Some("population_observed_hessian")
        );
        assert!(!hessian_report
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "censoring_ignored_design_approximation"));
        assert!(hessian_report
            .record_contributions
            .iter()
            .all(|record| record.treatment.contains("subject granularity")
                || (record.record_state == "missing"
                    && record
                        .treatment
                        .contains("explicit zero direct contribution"))));
    }
    fn theta_kind_fixture() -> (ModelPackage, SegmentedPopulation) {
        let package: ModelPackage = serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        let loaded = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let population = compile_events(&loaded.document.records).unwrap();
        (package, population)
    }

    /// The oral fixture with `CL_i` rewritten to a two-class `population_mixture_condition`
    /// (mirrors `mantra_information`'s `mixture_fixture()` test helper).
    fn theta_mixture_package() -> ModelPackage {
        use mantra_model::{
            Expression, MixtureClass, MixtureConditionTarget, MixtureWeights, PopulationMixture,
            SemanticId,
        };
        let (mut package, _) = theta_kind_fixture();
        package.scientific_model.population_mixture = Some(PopulationMixture {
            id: SemanticId("COHORT".into()),
            classes: ["SLOW", "FAST"]
                .map(|id| MixtureClass {
                    id: SemanticId(id.into()),
                    random_effect_covariance_overrides: std::collections::BTreeMap::new(),
                    random_effect_covariance_cholesky_overrides: Default::default(),
                })
                .to_vec(),
            weights: MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
        });
        package.scientific_model.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                Expression::MixtureCondition {
                    target: Box::new(MixtureConditionTarget {
                        mixture: SemanticId("COHORT".into()),
                        equal_to: Some(SemanticId("SLOW".into())),
                        not_equal_to: None,
                    }),
                    then: Box::new(Expression::Constant { value: 2.0 }),
                    otherwise: Box::new(Expression::Constant { value: 8.0 }),
                },
                Expression::Exp {
                    arg: Box::new(Expression::RandomEffect {
                        id: SemanticId("ETA_CL".into()),
                    }),
                },
            ],
        };
        package
    }

    /// Issue #258: the three theta-dimensional observed-Hessian kinds ran on the p-coordinate
    /// fixed-effect chart and failed the dimension guard. They now run on the theta chart
    /// (fixed ++ residual ++ Omega), whose dimension must equal the operator's, and the probes must
    /// move all three blocks.
    #[test]
    fn geometry_supports_theta_chart_for_the_observed_hessian_kinds() {
        let (package, population) = theta_kind_fixture();
        let mixture = theta_mixture_package();
        for (kind, package, label) in [
            (
                InformationKind::PopulationConditionalNllObservedHessian,
                &package,
                "population_conditional_nll_observed_hessian",
            ),
            (
                InformationKind::PopulationLaplaceNllObservedHessian,
                &package,
                "population_laplace_nll_observed_hessian",
            ),
            (
                InformationKind::PopulationMixtureLaplaceNllObservedHessian,
                &mixture,
                "population_mixture_laplace_nll_observed_hessian",
            ),
        ] {
            let model = package.compile().unwrap();
            let (p, r, omega) = (
                model.free_fixed_parameter_ids().len(),
                model.free_residual_parameter_ids().len(),
                model.omega_coordinate_dimension(),
            );
            assert!(p > 0 && r > 0 && omega > 0, "every block must be present");
            let report = analyze_geometry(
                package,
                &population,
                &RuntimePolicy::default(),
                &GeometryRequest {
                    information_kind: kind,
                    ..GeometryRequest::default()
                },
            )
            .unwrap_or_else(|error| panic!("{kind:?}: {error}"));
            assert_eq!(report.information.kind, kind);
            assert_eq!(report.provenance.information_kind.as_deref(), Some(label));
            assert_eq!(
                report.information.parameters.len(),
                p + r + omega,
                "{kind:?}"
            );
            assert_eq!(report.evaluation_coordinates.len(), p + r + omega);
            let expected = chart_baseline_coordinates(GeometryChart::Theta, &model).unwrap();
            for ((named, label), expected) in report
                .evaluation_coordinates
                .iter()
                .zip(&report.information.parameters)
                .zip(&expected)
            {
                assert_eq!(&named.parameter, label);
                assert!((named.value - expected).abs() < 1e-12, "{kind:?} {named:?}");
            }
            // Predictions at eta = 0 move with the fixed-effect segment of this chart, so the
            // Omega/residual-only "predictions are invariant" note must not be attached.
            assert!(
                !report
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "eta_zero_predictions_invariant_under_declared_chart"),
                "{kind:?}"
            );
            assert!(
                !report.weak_direction_probes.is_empty()
                    && report
                        .weak_direction_probes
                        .iter()
                        .flat_map(|probe| &probe.branches)
                        .any(|branch| branch.status == Status::Ok),
                "{kind:?}: expected at least one successful probe branch"
            );
        }
    }

    /// Issue #258: probing every direction of the theta chart must reach both the fixed-effect
    /// block (predictions change) and the Omega/residual blocks (objective changes while
    /// predictions do not). A chart that silently dropped a block would fail one of the two.
    #[test]
    fn theta_chart_probes_reach_the_prediction_and_covariance_blocks() {
        let (package, population) = theta_kind_fixture();
        let model = package.compile().unwrap();
        let dimension = model.free_fixed_parameter_ids().len()
            + model.free_residual_parameter_ids().len()
            + model.omega_coordinate_dimension();
        let report = analyze_geometry(
            &package,
            &population,
            &RuntimePolicy::default(),
            &GeometryRequest {
                information_kind: InformationKind::PopulationLaplaceNllObservedHessian,
                weak_direction_count: dimension,
                ..GeometryRequest::default()
            },
        )
        .unwrap();
        let branches: Vec<&ProbeBranch> = report
            .weak_direction_probes
            .iter()
            .flat_map(|probe| &probe.branches)
            .filter(|branch| branch.status == Status::Ok)
            .collect();
        let moves_predictions = |branch: &&ProbeBranch| {
            branch
                .predictions
                .iter()
                .any(|prediction| prediction.prediction_change.abs() > 1e-10)
        };
        assert!(
            branches.iter().any(moves_predictions),
            "a probe along a direction loading on the fixed effects must move eta=0 predictions"
        );
        // Eigendirections of the full Hessian mix the blocks, so no probe moves only one of them;
        // instead require that across the probes every block's coordinates actually moved.
        let baseline = &report.evaluation_coordinates;
        let (p, r) = (
            model.free_fixed_parameter_ids().len(),
            model.free_residual_parameter_ids().len(),
        );
        for (block, range) in [
            ("fixed", 0..p),
            ("residual", p..p + r),
            ("omega", p + r..dimension),
        ] {
            assert!(
                branches.iter().any(|branch| {
                    assert_eq!(branch.parameter_values.len(), dimension);
                    range.clone().any(|index| {
                        (branch.parameter_values[index].value - baseline[index].value).abs() > 1e-9
                    })
                }),
                "no probe moved any {block} coordinate"
            );
        }
        assert!(
            branches.iter().any(|branch| branch
                .objective_change
                .is_some_and(|change| change.abs() > 1e-10)),
            "probes must change the objective"
        );
        assert!(report
            .weak_direction_probes
            .iter()
            .flat_map(|probe| &probe.branches)
            .flat_map(|branch| &branch.predictions)
            .all(|prediction| prediction.mixture_class.is_none()));
    }

    /// Issue #258: a `population_mixture` plan has no single eta=0 prediction, so each probe record
    /// is reported once per declared class, tagged, and the classes genuinely differ (the fixture
    /// gives them a 4x clearance ratio) — an implementation that ignored the class, or bound only
    /// the first, would produce identical or missing per-class series.
    #[test]
    fn mixture_theta_probes_report_predictions_per_class() {
        let (_, population) = theta_kind_fixture();
        let package = theta_mixture_package();
        let report = analyze_geometry(
            &package,
            &population,
            &RuntimePolicy::default(),
            &GeometryRequest {
                information_kind: InformationKind::PopulationMixtureLaplaceNllObservedHessian,
                ..GeometryRequest::default()
            },
        )
        .unwrap();
        assert!(report
            .diagnostics
            .iter()
            .any(|d| d.code == "probe_predictions_are_per_mixture_class"));
        let branch = report
            .weak_direction_probes
            .iter()
            .flat_map(|probe| &probe.branches)
            .find(|branch| branch.status == Status::Ok)
            .expect("one successful probe branch");
        let series = |class: &str| -> Vec<&ProbePrediction> {
            branch
                .predictions
                .iter()
                .filter(|prediction| prediction.mixture_class.as_deref() == Some(class))
                .collect()
        };
        let (slow, fast) = (series("SLOW"), series("FAST"));
        assert!(!slow.is_empty());
        assert_eq!(
            slow.len(),
            fast.len(),
            "every record appears once per class"
        );
        assert_eq!(slow.len() + fast.len(), branch.predictions.len());
        for (slow, fast) in slow.iter().zip(&fast) {
            assert_eq!(
                (slow.source_row, slow.time),
                (fast.source_row, fast.time),
                "classes are aligned record by record"
            );
        }
        assert!(
            slow.iter().zip(&fast).any(|(slow, fast)| {
                (slow.baseline_prediction - fast.baseline_prediction).abs()
                    > 1e-6 * slow.baseline_prediction.abs().max(1e-12)
            }),
            "per-class baselines must differ under a 4x clearance ratio"
        );
    }

    /// [`theta_mixture_package`] with a covariance override on the named classes and the given
    /// weights (issue #260).
    fn theta_mixture_package_with(
        overridden: &[&str],
        weights: mantra_model::MixtureWeights,
    ) -> ModelPackage {
        use mantra_model::SemanticId;
        let mut package = theta_mixture_package();
        let mixture = package
            .scientific_model
            .population_mixture
            .as_mut()
            .unwrap();
        mixture.weights = weights;
        for class in &mut mixture.classes {
            if overridden.contains(&class.id.0.as_str()) {
                class.random_effect_covariance_overrides.insert(
                    SemanticId("IIV".into()),
                    vec![
                        vec![0.25, 0.02, 0.0],
                        vec![0.02, 0.20, 0.0],
                        vec![0.0, 0.0, 0.30],
                    ],
                );
            }
        }
        package
    }

    fn mixture_geometry_report(package: &ModelPackage) -> GeometryReport {
        let (_, population) = theta_kind_fixture();
        analyze_geometry(
            package,
            &population,
            &RuntimePolicy::default(),
            &GeometryRequest {
                information_kind: InformationKind::PopulationMixtureLaplaceNllObservedHessian,
                ..GeometryRequest::default()
            },
        )
        .unwrap()
    }

    /// Issue #260 (Q2): the theta chart's Omega coordinates are the plan's own covariance, which a
    /// class with a declared override never uses. When every class overrides, the Omega rows and
    /// columns of the operator must be identically zero, an Omega probe must leave the objective
    /// unchanged, and the report must say so — the naive reading (a nonzero Omega block that no
    /// probe can move) was the pre-fix behavior.
    #[test]
    fn mixture_omega_coordinates_are_inert_when_every_class_overrides() {
        let package = theta_mixture_package_with(
            &["SLOW", "FAST"],
            mantra_model::MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
        );
        let report = mixture_geometry_report(&package);
        let model = package.compile().unwrap();
        let omega_start = report.information.parameters.len() - model.omega_coordinate_dimension();
        for row in omega_start..report.information.values.len() {
            for column in 0..report.information.values.len() {
                assert_eq!(
                    report.information.values[row][column], 0.0,
                    "Omega row {row} must be zero when every class overrides"
                );
                assert_eq!(report.information.values[column][row], 0.0);
            }
        }
        let diagnostic = report
            .diagnostics
            .iter()
            .find(|d| d.code == "mixture_omega_coordinates_inert")
            .expect("all-override plan must be flagged");
        assert_eq!(diagnostic.status, Status::Warning);
        // The chart's Omega segment cannot move the objective.
        let baseline = chart_baseline_coordinates(GeometryChart::Theta, &model).unwrap();
        let (_, population) = theta_kind_fixture();
        let mut cache = GeometryModeCache::for_model(&model);
        let policy = RuntimePolicy::default();
        let objective_at = |plan: &ExecutableModelPlan, cache: &mut GeometryModeCache| {
            family_aware_population_objective(
                plan,
                &population,
                &policy,
                MarginalApproximation::LaplaceContinuous,
                1e-4,
                cache,
            )
            .unwrap()
            .objective
        };
        let before = objective_at(&model, &mut cache);
        let mut moved = baseline.clone();
        for value in &mut moved[omega_start..] {
            *value += 0.3;
        }
        let moved_model = model_at_chart_coordinates(GeometryChart::Theta, &model, &moved).unwrap();
        assert!((objective_at(&moved_model, &mut cache) - before).abs() < 1e-9);
    }

    /// Issue #260 (Q2): with an override on one class only, that class is named, no warning is
    /// raised, and the Omega block is nonzero (the other class still uses it).
    #[test]
    fn mixture_partial_override_is_named_and_the_omega_block_stays_live() {
        let package = theta_mixture_package_with(
            &["FAST"],
            mantra_model::MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
        );
        let report = mixture_geometry_report(&package);
        let diagnostic = report
            .diagnostics
            .iter()
            .find(|d| d.code == "mixture_class_omega_overridden")
            .expect("partial override must be named");
        assert_eq!(diagnostic.context.get("classes").unwrap(), "FAST");
        assert!(!report
            .diagnostics
            .iter()
            .any(|d| d.code == "mixture_omega_coordinates_inert"));
        let model = package.compile().unwrap();
        let omega_start = report.information.parameters.len() - model.omega_coordinate_dimension();
        assert!((omega_start..report.information.values.len())
            .any(|i| report.information.values[i][i].abs() > 1e-6));
    }

    /// Issue #260 (Q4): the per-class shares reproduce the information matrix exactly, the
    /// expected class counts sum to the subject count, and every class is reported.
    #[test]
    fn mixture_class_contributions_decompose_the_reported_information() {
        let (_, population) = theta_kind_fixture();
        let package = theta_mixture_package();
        let report = mixture_geometry_report(&package);
        assert_eq!(report.mixture_class_contributions.len(), 2);
        let n = report.information.values.len();
        for a in 0..n {
            for b in 0..n {
                let total: f64 = report
                    .mixture_class_contributions
                    .iter()
                    .map(|class| class.values[a][b])
                    .sum();
                let reference = report.information.values[a][b];
                assert!(
                    (total - reference).abs() < 1e-9 * reference.abs().max(1.0),
                    "[{a}][{b}]: classes sum to {total}, information is {reference}"
                );
            }
        }
        let count: f64 = report
            .mixture_class_contributions
            .iter()
            .map(|class| class.expected_subjects)
            .sum();
        assert!((count - population.subjects.len() as f64).abs() < 1e-9);
        assert!(report
            .mixture_class_contributions
            .iter()
            .all(|class| !class.weak_direction_projections.is_empty()));
    }

    /// Issue #260 (Q3): fitted weights are the trailing chart coordinate — labelled, perturbed by
    /// the probes, and decomposed per subject — while `Fixed` weights add nothing.
    #[test]
    fn mixture_fitted_weights_are_chart_coordinates() {
        let fixed = mixture_geometry_report(&theta_mixture_package());
        assert!(fixed
            .diagnostics
            .iter()
            .any(|d| d.code == "mixture_weights_held_not_coordinates"));
        let fitted_package = theta_mixture_package_with(
            &[],
            mantra_model::MixtureWeights::Fit {
                initial: vec![0.35, 0.65],
            },
        );
        let fitted = mixture_geometry_report(&fitted_package);
        assert_eq!(
            fitted.information.parameters.len(),
            fixed.information.parameters.len() + 1
        );
        assert_eq!(
            fitted.information.parameters.last().unwrap(),
            "mixture_weight_log_ratio_SLOW_vs_FAST"
        );
        let expected = math::ln(0.35_f64 / 0.65);
        let last = fitted.evaluation_coordinates.last().unwrap();
        assert!((last.value - expected).abs() < 1e-12);
        assert!(fitted
            .diagnostics
            .iter()
            .any(|d| d.code == "mixture_weights_are_chart_coordinates"));
        // Probes move the weight coordinate: some branch reports a different weight value.
        assert!(fitted
            .weak_direction_probes
            .iter()
            .flat_map(|probe| &probe.branches)
            .filter(|branch| branch.status == Status::Ok)
            .flat_map(|branch| &branch.parameter_values)
            .any(
                |value| value.parameter == "mixture_weight_log_ratio_SLOW_vs_FAST"
                    && (value.value - expected).abs() > 1e-9
            ));
        // Per-subject shares still sum to the total, weight rows included.
        let n = fitted.information.values.len();
        for a in 0..n {
            for b in 0..n {
                let total: f64 = fitted
                    .subject_contributions
                    .iter()
                    .map(|subject| subject.values[a][b])
                    .sum();
                let reference = fitted.information.values[a][b];
                assert!((total - reference).abs() < 1e-9 * reference.abs().max(1.0));
            }
        }
        // Retraction round-trips the weight coordinate.
        let model = fitted_package.compile().unwrap();
        let base = chart_baseline_coordinates(GeometryChart::Theta, &model).unwrap();
        let mut moved = base.clone();
        *moved.last_mut().unwrap() += 0.4;
        let updated = model_at_chart_coordinates(GeometryChart::Theta, &model, &moved).unwrap();
        let round_trip = chart_baseline_coordinates(GeometryChart::Theta, &updated).unwrap();
        for (a, b) in moved.iter().zip(&round_trip) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }

    /// Issue #258: a non-mixture plan reports `mixture_class` nowhere, so existing report JSON is
    /// unchanged by the new field.
    #[test]
    fn non_mixture_probe_predictions_omit_the_mixture_class_field() {
        let (package, population) = theta_kind_fixture();
        let report = analyze_geometry(
            &package,
            &population,
            &RuntimePolicy::default(),
            &GeometryRequest::default(),
        )
        .unwrap();
        assert!(!serde_json::to_string(&report)
            .unwrap()
            .contains("mixture_class"));
    }

    /// Issue #258: the theta chart's retraction moves each of the three blocks. Each setter
    /// recompiles from the plan it receives, so a chained implementation that reused the original
    /// plan would silently revert an earlier block's update — assert every block moved at once.
    #[test]
    fn theta_chart_retraction_moves_every_block_and_round_trips() {
        let (package, _) = theta_kind_fixture();
        let model = package.compile().unwrap();
        let base = chart_baseline_coordinates(GeometryChart::Theta, &model).unwrap();
        let (p, r) = (
            model.free_fixed_parameter_ids().len(),
            model.free_residual_parameter_ids().len(),
        );
        let moved: Vec<f64> = base
            .iter()
            .enumerate()
            .map(|(i, value)| value + 0.01 * (i as f64 + 1.0))
            .collect();
        let updated = model_at_chart_coordinates(GeometryChart::Theta, &model, &moved).unwrap();
        let round_trip = chart_baseline_coordinates(GeometryChart::Theta, &updated).unwrap();
        assert_eq!(round_trip.len(), moved.len());
        for (index, (a, b)) in round_trip.iter().zip(&moved).enumerate() {
            let block = if index < p {
                "fixed"
            } else if index < p + r {
                "residual"
            } else {
                "omega"
            };
            assert!(
                (a - b).abs() < 1e-9,
                "{block} coordinate {index}: {a} vs {b}"
            );
        }
        let named = chart_parameter_values(
            GeometryChart::Theta,
            &updated,
            &(0..moved.len())
                .map(|i| format!("theta_{i}"))
                .collect::<Vec<_>>(),
        );
        assert_eq!(named.len(), moved.len());
        let error = model_at_chart_coordinates(GeometryChart::Theta, &model, &moved[1..])
            .expect_err("a wrong-length coordinate vector must be rejected, not truncated");
        assert!(matches!(error, MantraError::Validation(_)), "{error}");
        assert_eq!(
            theta_segment(GeometryChart::Theta, &model),
            (0, moved.len())
        );
    }

    /// Issue #258 / #199: a held residual parameter drops out of the theta chart's baseline and
    /// retraction exactly as it drops out of `theta_parameter_names`.
    #[test]
    fn theta_chart_excludes_held_parameters() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let (package, _) = theta_kind_fixture();
        let plan = package.compile().unwrap();
        let full = chart_baseline_coordinates(GeometryChart::Theta, &plan).unwrap();
        let request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("SIGMA_PROP".into()),
        }]);
        let held = resolve_held_parameters(&package.scientific_model, &request).unwrap();
        let held_plan = plan.with_held_parameters(&held).unwrap();
        let reduced = chart_baseline_coordinates(GeometryChart::Theta, &held_plan).unwrap();
        assert_eq!(reduced.len(), full.len() - 1);
        let round_trip = chart_baseline_coordinates(
            GeometryChart::Theta,
            &model_at_chart_coordinates(GeometryChart::Theta, &held_plan, &reduced).unwrap(),
        )
        .unwrap();
        assert_eq!(round_trip.len(), reduced.len());
    }
}
