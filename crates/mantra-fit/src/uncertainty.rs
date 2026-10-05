//! Supported, provider-neutral population-parameter uncertainty contracts.
//!
//! The first supported provider is geometry-first uncertainty. Every result names its
//! realized-data/expected operator, chart, random-effect treatment, covariance approximation,
//! and numerical regularization. Optional draws additionally name their construction. Covariance
//! and draws are local frequentist approximations, not posterior samples or exact confidence
//! regions.

use crate::geometric_uncertainty::{
    affine_draw, connection_corrected_draw, standard_normal_draws, ExperimentalMetricKind,
    ExperimentalMetricProvenance, NaturalParameterDescriptor, ParameterDerivation, ParameterPoint,
    PopulationMetricField,
};
use crate::FitResult;
use mantra_data::SegmentedPopulation;
use mantra_engine::SubjectFailure;
use mantra_manifolds::MetricTensor;
use mantra_model::{ModelPackage, RuntimePolicy, ScientificModel};
use mantra_types::{Diagnostic, MantraError, Result, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const PARAMETER_UNCERTAINTY_REQUEST_SCHEMA: &str =
    "mantra.parameter-uncertainty-request/v1alpha1";
pub const PARAMETER_UNCERTAINTY_REPORT_SCHEMA: &str =
    "mantra.parameter-uncertainty-report/v1alpha1";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UncertaintyProvider {
    #[default]
    Geometry,
    /// Iterative sampling-importance-resampling over the declared `LaplaceContinuous`
    /// objective (issue #108, `crate::sir`).
    Sir,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MetricOperator {
    #[default]
    FullObservedLaplaceHessian,
    ExpectedBlockProductInformation,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParameterChart {
    #[default]
    ModelDeclaredProduct,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DrawConstruction {
    Affine,
    ConnectionAware,
    /// The draws are the final resample of an iterative SIR run (`crate::sir`), not an
    /// affine/connection pushforward of a local metric. Only `sir::estimate_sir_uncertainty`
    /// emits it; geometry requests reject it.
    SamplingImportanceResampling,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct UncertaintyDrawRequest {
    pub count: usize,
    pub seed: u64,
    pub construction: DrawConstruction,
    pub quantile_probabilities: Vec<f64>,
    pub metric_derivative_step: f64,
    pub maximum_failure_fraction: f64,
}

impl Default for UncertaintyDrawRequest {
    fn default() -> Self {
        Self {
            count: 1_000,
            seed: 20260908,
            construction: DrawConstruction::Affine,
            quantile_probabilities: vec![0.025, 0.5, 0.975],
            metric_derivative_step: 2e-4,
            maximum_failure_fraction: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricRegularizationPolicy {
    pub initial_relative_ridge: f64,
    pub multiplier: f64,
    pub maximum_attempts: usize,
}

impl Default for MetricRegularizationPolicy {
    fn default() -> Self {
        Self {
            initial_relative_ridge: 1e-6,
            multiplier: 10.0,
            maximum_attempts: 14,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DofvQualificationPolicy {
    /// One-sided DKW tail probability, e.g. 0.01 for a 99% band.
    pub alpha: f64,
}

impl Default for DofvQualificationPolicy {
    fn default() -> Self {
        Self { alpha: 0.01 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterUncertaintyRequest {
    pub schema_version: String,
    #[serde(default)]
    pub provider: UncertaintyProvider,
    #[serde(default)]
    pub metric_operator: MetricOperator,
    #[serde(default)]
    pub chart: ParameterChart,
    #[serde(default = "default_finite_difference_step")]
    pub finite_difference_step: f64,
    #[serde(default)]
    pub regularization: MetricRegularizationPolicy,
    #[serde(default)]
    pub draws: Option<UncertaintyDrawRequest>,
    #[serde(default)]
    pub d_ofv: Option<DofvQualificationPolicy>,
}

fn default_finite_difference_step() -> f64 {
    1e-4
}

impl Default for ParameterUncertaintyRequest {
    fn default() -> Self {
        Self {
            schema_version: PARAMETER_UNCERTAINTY_REQUEST_SCHEMA.into(),
            provider: UncertaintyProvider::Geometry,
            metric_operator: MetricOperator::FullObservedLaplaceHessian,
            chart: ParameterChart::ModelDeclaredProduct,
            finite_difference_step: default_finite_difference_step(),
            regularization: MetricRegularizationPolicy::default(),
            draws: None,
            d_ofv: None,
        }
    }
}

impl ParameterUncertaintyRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != PARAMETER_UNCERTAINTY_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported parameter uncertainty request schema {}",
                self.schema_version
            )));
        }
        if self.provider != UncertaintyProvider::Geometry {
            return Err(MantraError::Validation(
                "the geometry uncertainty request supports only provider `geometry`; SIR has its own request (`mantra sir`)".into(),
            ));
        }
        validate_regularization_and_draws(
            self.finite_difference_step,
            &self.regularization,
            &self.draws,
            &self.d_ofv,
        )
    }
}

/// The regularization/draws/dOFV checks common to [`ParameterUncertaintyRequest::validate`] and
/// `OccasionParameterUncertaintyRequest::validate` (`occasion_uncertainty.rs`) — a pure extraction,
/// no behavior change for the eta-only request.
pub(crate) fn validate_regularization_and_draws(
    finite_difference_step: f64,
    regularization: &MetricRegularizationPolicy,
    draws: &Option<UncertaintyDrawRequest>,
    d_ofv: &Option<DofvQualificationPolicy>,
) -> Result<()> {
    if !finite_difference_step.is_finite() || finite_difference_step <= 0.0 {
        return Err(MantraError::Validation(
            "finite_difference_step must be positive and finite".into(),
        ));
    }
    if !regularization.initial_relative_ridge.is_finite()
        || regularization.initial_relative_ridge <= 0.0
        || !regularization.multiplier.is_finite()
        || regularization.multiplier <= 1.0
        || regularization.maximum_attempts == 0
    {
        return Err(MantraError::Validation(
            "regularization requires a positive finite initial ridge, multiplier greater than one, and at least one attempt".into(),
        ));
    }
    if let Some(draws) = draws {
        if draws.construction == DrawConstruction::SamplingImportanceResampling {
            return Err(MantraError::Validation(
                "SamplingImportanceResampling draws are produced by the SIR provider (`mantra sir`), not requested from the geometry provider".into(),
            ));
        }
        if draws.count < 2 {
            return Err(MantraError::Validation(
                "parameter uncertainty draw count must be at least two".into(),
            ));
        }
        if !draws.metric_derivative_step.is_finite() || draws.metric_derivative_step <= 0.0 {
            return Err(MantraError::Validation(
                "metric_derivative_step must be positive and finite".into(),
            ));
        }
        if !draws.maximum_failure_fraction.is_finite()
            || draws.maximum_failure_fraction < 0.0
            || draws.maximum_failure_fraction >= 1.0
        {
            return Err(MantraError::Validation(
                "maximum_failure_fraction must be in [0,1)".into(),
            ));
        }
        if draws.quantile_probabilities.is_empty()
            || draws
                .quantile_probabilities
                .iter()
                .any(|p| !p.is_finite() || *p <= 0.0 || *p >= 1.0)
            || draws
                .quantile_probabilities
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
        {
            return Err(MantraError::Validation(
                "quantile_probabilities must be non-empty, strictly increasing, and in (0,1)"
                    .into(),
            ));
        }
    }
    if let Some(d_ofv) = d_ofv {
        if draws.is_none() {
            return Err(MantraError::Validation(
                "d_ofv assessment requires uncertainty draws".into(),
            ));
        }
        if !d_ofv.alpha.is_finite() || d_ofv.alpha <= 0.0 || d_ofv.alpha >= 1.0 {
            return Err(MantraError::Validation(
                "d_ofv alpha must be in (0,1)".into(),
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuantileValue {
    pub probability: f64,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScaleSummary {
    pub estimate: f64,
    pub variance: Option<f64>,
    pub standard_deviation: Option<f64>,
    pub median: Option<f64>,
    pub quantiles: Vec<QuantileValue>,
    pub minimum_lower_boundary_distance: Option<f64>,
    pub minimum_upper_boundary_distance: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterSummary {
    pub descriptor: NaturalParameterDescriptor,
    /// `None` for a natural parameter that isn't independently estimated (a covariance-
    /// replication `TiedTo`/`FixedZero` entry, issues #98/#186) — it has no coordinate of its
    /// own to summarize, and none is fabricated. Always `Some` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate: Option<ScaleSummary>,
    pub natural: ScaleSummary,
    pub relative_standard_error_percent: Option<f64>,
    pub relative_standard_error_status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MatrixSummary {
    pub parameters: Vec<String>,
    pub method: String,
    pub covariance: Option<Vec<Vec<f64>>>,
    pub correlation: Option<Vec<Vec<Option<f64>>>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UncertaintyDraw {
    pub draw: usize,
    pub status: Status,
    pub standard_normal: Vec<f64>,
    pub coordinates: Option<Vec<f64>>,
    pub natural_values: Option<Vec<f64>>,
    pub objective: Option<f64>,
    pub delta_objective: Option<f64>,
    pub d_ofv: Option<f64>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawCounts {
    pub requested: usize,
    pub evaluated: usize,
    pub successful: usize,
    pub failed: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DofvQualification {
    pub degrees_of_freedom: usize,
    pub empirical_cdf_direction: String,
    pub evaluated_draws: usize,
    pub maximum_chi_square_cdf_excess_over_empirical: Option<f64>,
    pub one_sided_dkw_allowance: Option<f64>,
    pub cdf_adequate: bool,
    pub below_fitted_objective: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawQualification {
    pub failure_fraction: f64,
    pub maximum_failure_fraction: f64,
    pub failure_fraction_adequate: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitQualification {
    pub converged: bool,
    pub total_subjects: usize,
    pub evaluated_subjects: usize,
    pub failed_subjects: usize,
    pub all_subjects_evaluated: bool,
    pub no_subject_failures: bool,
    pub no_boundary_diagnostics: bool,
    pub failures: Vec<SubjectFailure>,
    pub boundary_diagnostics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UncertaintyQualification {
    pub qualified: bool,
    pub fit: FitQualification,
    pub draws: Option<DrawQualification>,
    pub d_ofv: Option<DofvQualification>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UncertaintyProvenance {
    pub provider: UncertaintyProvider,
    pub metric: ExperimentalMetricProvenance,
    pub chart: String,
    pub covariance_approximation: String,
    pub draw_construction: Option<DrawConstruction>,
    pub draw_approximation: Option<String>,
    pub sampling_stream: Option<String>,
    pub d_ofv_assessment: String,
    pub effective_relative_ridge: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricReport {
    pub parameters: Vec<String>,
    pub values: Vec<Vec<f64>>,
    pub log_determinant: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterUncertaintyReport {
    pub schema_version: String,
    pub status: Status,
    pub diagnostics: Vec<Diagnostic>,
    pub source_model_hash: String,
    pub fitted_model_hash: String,
    pub request: ParameterUncertaintyRequest,
    pub runtime_policy: RuntimePolicy,
    pub fitted_point: ParameterPoint,
    pub parameters: Vec<NaturalParameterDescriptor>,
    pub metric: MetricReport,
    pub provenance: UncertaintyProvenance,
    pub counts: DrawCounts,
    pub draws: Vec<UncertaintyDraw>,
    pub parameter_summaries: Vec<ParameterSummary>,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
    pub draw_coordinate_matrix_summary: Option<MatrixSummary>,
    pub draw_natural_matrix_summary: Option<MatrixSummary>,
    pub qualification: UncertaintyQualification,
}

pub(crate) fn validate_fit_structure(
    base: &ScientificModel,
    fitted: &ScientificModel,
    held: Option<&mantra_model::held::HeldParameterRequest>,
) -> Result<()> {
    let mut normalized = fitted.clone();
    if normalized.parameters.len() != base.parameters.len()
        || normalized.random_effects.len() != base.random_effects.len()
    {
        return Err(MantraError::Validation(
            "fit result does not match the supplied model package structure".into(),
        ));
    }
    for (actual, expected) in normalized.parameters.iter_mut().zip(&base.parameters) {
        actual.value = expected.value;
    }
    for (actual, expected) in normalized
        .random_effects
        .iter_mut()
        .zip(&base.random_effects)
    {
        actual.covariance = expected.covariance.clone();
    }
    // Issue #175: `population_mixture`'s `MixtureWeights::Fit.initial` is a fitted quantity
    // exactly like `parameters[].value`/`random_effects[].covariance` above — a fit is expected
    // to move it, so it's normalized away here too, not compared structurally.
    if let (Some(actual_mixture), Some(expected_mixture)) = (
        normalized.population_mixture.as_mut(),
        base.population_mixture.as_ref(),
    ) {
        if let (
            mantra_model::MixtureWeights::Fit {
                initial: actual_initial,
            },
            mantra_model::MixtureWeights::Fit {
                initial: expected_initial,
            },
        ) = (&mut actual_mixture.weights, &expected_mixture.weights)
        {
            *actual_initial = expected_initial.clone();
        }
    }
    if normalized != *base {
        return Err(MantraError::Validation(
            "fit result differs from the supplied model package beyond fitted parameter values and Omega".into(),
        ));
    }
    // Issue #199: the check above only establishes that *some* value/covariance changed where
    // holding permits it; it says nothing about whether a held entry specifically stayed put.
    // `random_effects[].effects` (block membership/order) was left untouched by the zeroing
    // above and is therefore already known identical between `base` and `fitted` at this point,
    // so the same index into a block's `effects` names the same effect in both.
    if let Some(held_request) = held {
        use mantra_model::held::HeldTarget;
        for target in &held_request.held {
            match target {
                HeldTarget::Parameter { id } => {
                    let base_value = base
                        .parameters
                        .iter()
                        .find(|p| p.id == *id)
                        .map(|p| p.value);
                    let fitted_value = fitted
                        .parameters
                        .iter()
                        .find(|p| p.id == *id)
                        .map(|p| p.value);
                    if base_value != fitted_value {
                        return Err(MantraError::Validation(format!(
                            "held parameter {} drifted from its declared value between the \
                             source model and the fitted result ({base_value:?} vs {fitted_value:?})",
                            id.0
                        )));
                    }
                }
                HeldTarget::RandomEffectGroup { block, effects } => {
                    let base_block = base
                        .random_effects
                        .iter()
                        .find(|b| b.id == *block)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "held-parameter request names random-effect block {}, which the \
                                 source model does not declare",
                                block.0
                            ))
                        })?;
                    let fitted_block = fitted
                        .random_effects
                        .iter()
                        .find(|b| b.id == *block)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "held-parameter request names random-effect block {}, which the \
                                 fitted model does not declare",
                                block.0
                            ))
                        })?;
                    for effect in effects {
                        let index = base_block
                            .effects
                            .iter()
                            .position(|e| e == effect)
                            .ok_or_else(|| {
                                MantraError::Validation(format!(
                                    "held-parameter request names effect {}, which is not one of \
                                     block {}'s own effects",
                                    effect.0, block.0
                                ))
                            })?;
                        if base_block.covariance[index] != fitted_block.covariance[index] {
                            return Err(MantraError::Validation(format!(
                                "held random-effect group effect {} (block {}) drifted from its \
                                 declared covariance row between the source model and the \
                                 fitted result",
                                effect.0, block.0
                            )));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn metric_kind(operator: MetricOperator) -> ExperimentalMetricKind {
    match operator {
        MetricOperator::FullObservedLaplaceHessian => {
            ExperimentalMetricKind::ObservedLaplaceHessian
        }
        MetricOperator::ExpectedBlockProductInformation => {
            ExperimentalMetricKind::ExpectedBlockProduct
        }
    }
}

fn regularized_field_and_metric<'a>(
    model: &'a mantra_model::ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    request: &ParameterUncertaintyRequest,
) -> Result<(PopulationMetricField<'a>, MetricTensor, f64)> {
    regularized_field_and_metric_for(
        model,
        population,
        policy,
        metric_kind(request.metric_operator),
        request.finite_difference_step,
        &request.regularization,
    )
}

pub(crate) fn regularized_field_and_metric_for<'a>(
    model: &'a mantra_model::ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    kind: ExperimentalMetricKind,
    finite_difference_step: f64,
    regularization: &MetricRegularizationPolicy,
) -> Result<(PopulationMetricField<'a>, MetricTensor, f64)> {
    let mut ridge = regularization.initial_relative_ridge;
    let mut last_error = None;
    for _ in 0..regularization.maximum_attempts {
        let field = PopulationMetricField::new(
            model,
            population,
            policy,
            kind,
            finite_difference_step,
            ridge,
        )?;
        match field.metric_at(&field.coordinates()?) {
            Ok(metric) => return Ok((field, metric, ridge)),
            Err(error) => last_error = Some(error),
        }
        ridge *= regularization.multiplier;
    }
    Err(last_error.unwrap_or_else(|| {
        MantraError::Numerical("declared metric regularization attempts were exhausted".into())
    }))
}

pub(crate) fn empirical_quantile(values: &[f64], probability: f64) -> f64 {
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let position = probability * (ordered.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    ordered[lower] + (position - lower as f64) * (ordered[upper] - ordered[lower])
}

pub(crate) fn scale_summary(
    values: &[f64],
    estimate: f64,
    variance: f64,
    probabilities: &[f64],
    lower: Option<f64>,
    upper: Option<f64>,
) -> ScaleSummary {
    let variance = (variance.is_finite() && variance >= 0.0).then_some(variance);
    ScaleSummary {
        estimate,
        variance,
        standard_deviation: variance.map(f64::sqrt),
        median: (!values.is_empty()).then(|| empirical_quantile(values, 0.5)),
        quantiles: probabilities
            .iter()
            .filter(|_| !values.is_empty())
            .map(|probability| QuantileValue {
                probability: *probability,
                value: empirical_quantile(values, *probability),
            })
            .collect(),
        minimum_lower_boundary_distance: (!values.is_empty())
            .then(|| {
                lower.map(|bound| {
                    values
                        .iter()
                        .map(|value| value - bound)
                        .fold(f64::INFINITY, f64::min)
                })
            })
            .flatten(),
        minimum_upper_boundary_distance: (!values.is_empty())
            .then(|| {
                upper.map(|bound| {
                    values
                        .iter()
                        .map(|value| bound - value)
                        .fold(f64::INFINITY, f64::min)
                })
            })
            .flatten(),
    }
}

pub(crate) fn covariance_summary(
    parameters: Vec<String>,
    method: impl Into<String>,
    covariance: Vec<Vec<f64>>,
) -> MatrixSummary {
    let d = parameters.len();
    let correlation = (0..d)
        .map(|i| {
            (0..d)
                .map(|j| {
                    let denominator = (covariance[i][i] * covariance[j][j]).sqrt();
                    (denominator.is_finite() && denominator > 0.0)
                        .then_some(covariance[i][j] / denominator)
                })
                .collect()
        })
        .collect();
    MatrixSummary {
        parameters,
        method: method.into(),
        covariance: Some(covariance),
        correlation: Some(correlation),
    }
}

pub(crate) fn empirical_matrix_summary(
    parameters: Vec<String>,
    rows: &[Vec<f64>],
) -> MatrixSummary {
    if rows.len() < 2 {
        return MatrixSummary {
            parameters,
            method: "empirical covariance of successful draws".into(),
            covariance: None,
            correlation: None,
        };
    }
    let d = parameters.len();
    let means: Vec<f64> = (0..d)
        .map(|column| rows.iter().map(|row| row[column]).sum::<f64>() / rows.len() as f64)
        .collect();
    let mut covariance = vec![vec![0.0; d]; d];
    for row in rows {
        for i in 0..d {
            for j in 0..d {
                covariance[i][j] += (row[i] - means[i]) * (row[j] - means[j]);
            }
        }
    }
    for row in &mut covariance {
        for value in row {
            *value /= (rows.len() - 1) as f64;
        }
    }
    covariance_summary(
        parameters,
        "empirical covariance of successful draws",
        covariance,
    )
}

pub(crate) fn inverse_metric(metric: &MetricTensor) -> Result<Vec<Vec<f64>>> {
    let dimension = metric.dimension();
    let mut inverse = vec![vec![0.0; dimension]; dimension];
    for column in 0..dimension {
        let mut basis = vec![0.0; dimension];
        basis[column] = 1.0;
        let solution = metric.inverse_action(&basis)?;
        for row in 0..dimension {
            inverse[row][column] = solution[row];
        }
    }
    Ok(inverse)
}

/// `J * coordinate * J^T`. `jacobian` is `natural_dimension x coordinate_dimension` — square
/// (`natural_dimension == coordinate_dimension`) for every model without covariance replication
/// (issues #98/#186), rectangular (more natural rows than free coordinate columns) for one with
/// it, since a replica's natural entry has no coordinate of its own. The inner contraction must
/// run over `coordinate`'s own dimension, not `jacobian`'s row count, or a rectangular Jacobian
/// indexes past the end of each row.
pub(crate) fn delta_covariance(jacobian: &[Vec<f64>], coordinate: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let natural_dimension = jacobian.len();
    let coordinate_dimension = coordinate.len();
    let mut result = vec![vec![0.0; natural_dimension]; natural_dimension];
    for i in 0..natural_dimension {
        for j in 0..natural_dimension {
            result[i][j] = (0..coordinate_dimension)
                .flat_map(|a| {
                    (0..coordinate_dimension)
                        .map(move |b| jacobian[i][a] * coordinate[a][b] * jacobian[j][b])
                })
                .sum();
        }
    }
    result
}

// Numerical Recipes-style regularized lower incomplete gamma. The independent validation oracle
// uses SciPy and therefore does not share this production implementation.
fn ln_gamma(value: f64) -> f64 {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = value - 1.0;
    let mut x = COEFFICIENTS[0];
    for (index, coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
        x += coefficient / (z + index as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn regularized_gamma_p(shape: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let log_gamma = ln_gamma(shape);
    if x < shape + 1.0 {
        let mut term = 1.0 / shape;
        let mut sum = term;
        let mut adjusted_shape = shape;
        for _ in 0..10_000 {
            adjusted_shape += 1.0;
            term *= x / adjusted_shape;
            sum += term;
            if term.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        (sum * (-x + shape * x.ln() - log_gamma).exp()).clamp(0.0, 1.0)
    } else {
        let mut b = x + 1.0 - shape;
        let mut c = 1.0 / f64::MIN_POSITIVE.sqrt();
        let mut d = 1.0 / b;
        let mut h = d;
        for index in 1..10_000 {
            let i = index as f64;
            let an = -i * (i - shape);
            b += 2.0;
            d = an * d + b;
            if d.abs() < f64::MIN_POSITIVE.sqrt() {
                d = f64::MIN_POSITIVE.sqrt();
            }
            c = b + an / c;
            if c.abs() < f64::MIN_POSITIVE.sqrt() {
                c = f64::MIN_POSITIVE.sqrt();
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        (1.0 - (-x + shape * x.ln() - log_gamma).exp() * h).clamp(0.0, 1.0)
    }
}

pub(crate) fn chi_square_cdf(value: f64, degrees_of_freedom: usize) -> f64 {
    if value <= 0.0 {
        0.0
    } else {
        regularized_gamma_p(degrees_of_freedom as f64 / 2.0, value / 2.0)
    }
}

pub(crate) fn d_ofv_qualification(
    values: &[f64],
    dimension: usize,
    policy: &DofvQualificationPolicy,
    below_fitted_objective: usize,
) -> DofvQualification {
    let (maximum_excess, allowance, cdf_adequate) = if values.is_empty() {
        (None, None, false)
    } else {
        let mut ordered = values.to_vec();
        ordered.sort_by(f64::total_cmp);
        let maximum = ordered
            .iter()
            .enumerate()
            .map(|(index, value)| {
                // The supremum of F_chi-square - F_empirical occurs at the left limit of
                // an empirical jump, where the empirical CDF is index / n.
                chi_square_cdf(*value, dimension) - index as f64 / ordered.len() as f64
            })
            .fold(0.0, f64::max);
        let allowance = (policy.alpha.recip().ln() / (2.0 * ordered.len() as f64)).sqrt();
        (Some(maximum), Some(allowance), maximum <= allowance)
    };
    DofvQualification {
        degrees_of_freedom: dimension,
        empirical_cdf_direction: "dOFV quantile curve at or below chi-square; equivalently chi-square CDF does not exceed the empirical CDF beyond the one-sided band".into(),
        evaluated_draws: values.len(),
        maximum_chi_square_cdf_excess_over_empirical: maximum_excess,
        one_sided_dkw_allowance: allowance,
        cdf_adequate,
        below_fitted_objective,
    }
}

/// Validates the package and fit, then recompiles the fitted plan exactly as every supported
/// population uncertainty provider needs it: series-backed covariates bound, occasion rules
/// checked against the event declarations, and the fit's held parameters re-applied. Returns the
/// source and fitted model hashes with the plan.
pub fn compile_fitted_plan(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
) -> Result<(String, String, mantra_model::ExecutableModelPlan)> {
    package.validate()?;
    validate_fit_structure(&package.scientific_model, &fit.model, fit.held.as_ref())?;

    let source_model_hash = package.semantic_hash()?;
    let mut fitted_package = package.clone();
    fitted_package.scientific_model = fit.model.clone();
    let fitted_model_hash = fitted_package.semantic_hash()?;
    let model = fitted_package.compile()?;
    // Issue #211: `compile()` never checks an occasion rule's series/tag references against the
    // event document's declarations either (same reasoning as the covariate check below) — this
    // recompiled plan bypasses `mantra_cli`'s `compile_checked` chokepoint entirely, so a
    // `--model` that declares an occasion-level block needs its own check here.
    if let Some(occasion_block) = model.occasion_block.as_ref() {
        mantra_engine::occasions::validate_rule_against_declarations(
            &occasion_block.rule,
            &population.declarations,
        )?;
    }
    // Issue #60, Stage 2: `compile()` alone never classifies/binds a series-backed covariate
    // (model and data are separate artifacts) — this recompiled plan needs the same
    // classify-then-bind pass `mantra_cli`'s own `compile_checked` already runs, or every
    // series-backed-covariate-aware evaluator below fails with "unresolved fixed parameter or
    // covariate" the moment this function's regenerated plan — not the original fitted one — is
    // evaluated. A provable no-op for every model that reads no covariate.
    let model =
        mantra_engine::covariates::bind_series_backed_covariates(model, &population.declarations)?;
    // Issue #199: `compile()` never carries a held annotation (holding lives outside
    // `ScientificModel` entirely) — re-resolve and re-apply whatever this fit held, so
    // `natural_parameter_descriptors()`/`coordinates()` below see the identical held set the fit
    // itself used, rather than treating every parameter as independently estimated.
    let model = match &fit.held {
        Some(request) => {
            let held = mantra_model::held::resolve_held_parameters(
                &fitted_package.scientific_model,
                request,
            )?;
            model.with_held_parameters(&held)?
        }
        None => model,
    };
    Ok((source_model_hash, fitted_model_hash, model))
}

/// Issue #100: the output-trace report of a finished plain population fit, evaluated on the
/// fitted model: fitted estimates, and the fit's own conditional modes as the `conditional_modes`
/// context. The report records the fitted package's model hash (what the estimates were produced
/// from), so it is stamped against the fit's evaluation rather than the source package.
pub fn fitted_output_trace(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    event_fingerprint: &str,
    request: &mantra_engine::output_trace::OutputTraceRequest,
    solver: mantra_model::GenericOdeSolverPolicy,
    threads: usize,
) -> Result<mantra_engine::output_trace::OutputTraceReport> {
    let (_, fitted_hash, plan) = compile_fitted_plan(package, fit, population)?;
    let inputs = mantra_engine::output_trace::OutputTraceInputs {
        model_hash: fitted_hash.clone(),
        event_fingerprint: event_fingerprint.to_string(),
        solver,
        threads,
        evaluation: Some(mantra_engine::output_trace::EvaluationArtifact {
            evaluation: (&fit.population_evaluation).into(),
            model_hash: Some(fitted_hash),
            event_fingerprint: Some(event_fingerprint.to_string()),
        }),
    };
    mantra_engine::output_trace::compute_output_traces(&plan, population, request, &inputs)
}

/// Per-parameter coordinate/natural summaries of a set of successful draws. The reported
/// `variance` of each scale is supplied by the caller (`coordinate_variance` per free
/// coordinate, `natural_variance` per natural parameter): the geometry provider passes its
/// model-based delta-method variances, the SIR provider the empirical variance of its resample.
pub(crate) fn build_parameter_summaries(
    parameters: &[NaturalParameterDescriptor],
    fitted_point: &ParameterPoint,
    successful_points: &[ParameterPoint],
    probabilities: &[f64],
    coordinate_variance: &[f64],
    natural_variance: &[f64],
) -> Vec<ParameterSummary> {
    // Issues #98/#186: `parameters`/`fitted_point.natural_values` (one entry per natural
    // parameter, including a replica's) is longer than `coordinates`/`fitted_point.coordinates`
    // (one entry per *free* coordinate) whenever the model declares covariance replication. A
    // natural parameter has its own coordinate iff it is `Independent` (never a replica or a
    // forced-zero cross term) — and, walked in `parameters`' own declared order, the k-th
    // `Independent` entry is exactly the k-th coordinate (`natural_parameter_descriptors()` and
    // `coordinates()`/`apply_coordinates()` build both lists in the identical fixed/residual/
    // omega-lower-triangle order, and covariance replication only ever removes entries from the
    // *tail* of that correspondence, never reorders it). A `TiedTo`/`FixedZero` parameter has no
    // coordinate of its own; its `coordinate` summary is honestly omitted rather than fabricated.
    let mut coordinate_index_of = Vec::with_capacity(parameters.len());
    let mut next_coordinate_index = 0usize;
    for descriptor in parameters {
        if matches!(descriptor.derivation, ParameterDerivation::Independent) {
            coordinate_index_of.push(Some(next_coordinate_index));
            next_coordinate_index += 1;
        } else {
            coordinate_index_of.push(None);
        }
    }
    debug_assert_eq!(next_coordinate_index, fitted_point.coordinates.len());
    parameters
        .iter()
        .enumerate()
        .map(|(index, descriptor)| {
            let natural_values = successful_points
                .iter()
                .map(|point| point.natural_values[index])
                .collect::<Vec<_>>();
            let coordinate = coordinate_index_of[index].map(|coordinate_index| {
                let coordinate_values = successful_points
                    .iter()
                    .map(|point| point.coordinates[coordinate_index])
                    .collect::<Vec<_>>();
                scale_summary(
                    &coordinate_values,
                    fitted_point.coordinates[coordinate_index],
                    coordinate_variance[coordinate_index],
                    probabilities,
                    None,
                    None,
                )
            });
            let mut natural = scale_summary(
                &natural_values,
                fitted_point.natural_values[index],
                natural_variance[index],
                probabilities,
                descriptor.lower_bound,
                descriptor.upper_bound,
            );
            // Issue #199: a held parameter's natural-scale variance/SD would otherwise come out
            // as an honest-looking but misleading exact `0.0` from the delta method (its
            // natural-Jacobian row is all-zero: it depends on no free coordinate) — force `None`
            // instead, per `ParameterDerivation::HeldFixed`'s own contract. `median`/`quantiles`/
            // boundary distances are left alone: since a held value never moves across draws,
            // they honestly all equal the declared value, which is not a fabricated claim.
            if matches!(descriptor.derivation, ParameterDerivation::HeldFixed { .. }) {
                natural.variance = None;
                natural.standard_deviation = None;
            }
            let relative_standard_error_percent = descriptor
                .percent_rse_meaningful
                .then(|| {
                    natural
                        .standard_deviation
                        .map(|sd| 100.0 * sd / fitted_point.natural_values[index].abs())
                })
                .flatten()
                .filter(|value| value.is_finite());
            ParameterSummary {
                descriptor: descriptor.clone(),
                coordinate,
                natural,
                relative_standard_error_percent,
                relative_standard_error_status: if relative_standard_error_percent.is_some() {
                    "reported_for_natural_ratio_scale".into()
                } else {
                    "omitted_for_non_ratio_coupled_or_undefined_quantity".into()
                },
            }
        })
        .collect()
}

pub fn estimate_parameter_uncertainty(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &ParameterUncertaintyRequest,
) -> Result<ParameterUncertaintyReport> {
    request.validate()?;
    let (source_model_hash, fitted_model_hash, model) =
        compile_fitted_plan(package, fit, population)?;
    let (field, metric, effective_ridge) =
        regularized_field_and_metric(&model, population, policy, request)?;
    let coordinates = field.coordinates()?;
    let fitted_point = field.parameter_point_at(&coordinates)?;
    let parameters = field.natural_parameter_descriptors()?;
    let parameter_names = parameters
        .iter()
        .map(|descriptor| descriptor.parameter.clone())
        .collect::<Vec<_>>();
    // Issues #98/#186: `coordinate_names` (one per *free* coordinate) and `parameter_names`
    // (one per natural parameter, including a replica's) are the same length and order for every
    // model without covariance replication, but diverge once a replica removes a natural
    // parameter's own coordinate — each must pair with the summary built on its own dimension
    // (`coordinate_covariance`/`coordinate_rows` vs. `natural_covariance`/`natural_rows`), never
    // the other's.
    let coordinate_names = field.parameter_names()?;
    let coordinate_covariance = inverse_metric(&metric)?;
    let natural_covariance =
        delta_covariance(&fitted_point.natural_jacobian, &coordinate_covariance);
    let base_objective = request
        .d_ofv
        .as_ref()
        .map(|_| field.laplace_nll_at(&coordinates))
        .transpose()?;
    let connection = match request.draws.as_ref().map(|draws| draws.construction) {
        Some(DrawConstruction::ConnectionAware) => {
            Some(field.connection(request.draws.as_ref().unwrap().metric_derivative_step)?)
        }
        _ => None,
    };
    let normals = request.draws.as_ref().map_or_else(Vec::new, |draws| {
        standard_normal_draws(draws.seed, draws.count, coordinates.len())
    });
    let mut draws = Vec::with_capacity(normals.len());
    let mut successful_points = Vec::new();
    let mut d_ofv_values = Vec::new();
    let mut below_fitted_objective = 0;
    for (index, normal) in normals.into_iter().enumerate() {
        let construction = request.draws.as_ref().unwrap().construction;
        let outcome = match (construction, &connection) {
            (DrawConstruction::Affine, _) => affine_draw(&coordinates, &metric, &normal, 1.0),
            (DrawConstruction::ConnectionAware, Some(connection)) => {
                connection_corrected_draw(&coordinates, &metric, connection, &normal, 1.0)
            }
            (DrawConstruction::ConnectionAware, None) => unreachable!(),
            (DrawConstruction::SamplingImportanceResampling, _) => {
                unreachable!("rejected by request validation")
            }
        }
        .and_then(|draw_coordinates| {
            let point = field.parameter_point_at(&draw_coordinates)?;
            let objective = request
                .d_ofv
                .as_ref()
                .map(|_| field.laplace_nll_at(&draw_coordinates))
                .transpose()?;
            Ok((point, objective))
        });
        match outcome {
            Ok((point, objective)) => {
                let delta = objective
                    .zip(base_objective)
                    .map(|(value, base)| value - base);
                if let Some(delta) = delta {
                    below_fitted_objective += usize::from(delta < -1e-8);
                    d_ofv_values.push(2.0 * delta);
                }
                draws.push(UncertaintyDraw {
                    draw: index,
                    status: Status::Ok,
                    standard_normal: normal,
                    coordinates: Some(point.coordinates.clone()),
                    natural_values: Some(point.natural_values.clone()),
                    objective,
                    delta_objective: delta,
                    d_ofv: delta.map(|value| 2.0 * value),
                    error: None,
                });
                successful_points.push(point);
            }
            Err(error) => draws.push(UncertaintyDraw {
                draw: index,
                status: Status::Failed,
                standard_normal: normal,
                coordinates: None,
                natural_values: None,
                objective: None,
                delta_objective: None,
                d_ofv: None,
                error: Some(error.to_string()),
            }),
        }
    }

    let probabilities = request
        .draws
        .as_ref()
        .map_or(&[][..], |draws| draws.quantile_probabilities.as_slice());
    let parameter_summaries = build_parameter_summaries(
        &parameters,
        &fitted_point,
        &successful_points,
        probabilities,
        &(0..coordinates.len())
            .map(|i| coordinate_covariance[i][i])
            .collect::<Vec<_>>(),
        &(0..parameters.len())
            .map(|i| natural_covariance[i][i])
            .collect::<Vec<_>>(),
    );
    let coordinate_rows = successful_points
        .iter()
        .map(|point| point.coordinates.clone())
        .collect::<Vec<_>>();
    let natural_rows = successful_points
        .iter()
        .map(|point| point.natural_values.clone())
        .collect::<Vec<_>>();
    let requested_draws = request.draws.as_ref().map_or(0, |draws| draws.count);
    let counts = DrawCounts {
        requested: requested_draws,
        evaluated: requested_draws,
        successful: successful_points.len(),
        failed: requested_draws - successful_points.len(),
    };
    let fit_qualification = FitQualification {
        converged: fit.converged,
        total_subjects: population.subjects.len(),
        evaluated_subjects: fit.population_evaluation.evaluated_subjects,
        failed_subjects: fit.population_evaluation.failed_subjects,
        all_subjects_evaluated: fit.population_evaluation.evaluated_subjects
            == population.subjects.len(),
        no_subject_failures: fit.population_evaluation.failed_subjects == 0,
        no_boundary_diagnostics: fit.boundary_diagnostics.is_empty(),
        failures: fit.population_evaluation.failures.clone(),
        boundary_diagnostics: fit.boundary_diagnostics.clone(),
    };
    let draw_qualification = request.draws.as_ref().map(|draw_request| {
        let failure_fraction = counts.failed as f64 / counts.requested as f64;
        DrawQualification {
            failure_fraction,
            maximum_failure_fraction: draw_request.maximum_failure_fraction,
            failure_fraction_adequate: failure_fraction <= draw_request.maximum_failure_fraction,
        }
    });
    let d_ofv = request.d_ofv.as_ref().map(|policy| {
        d_ofv_qualification(
            &d_ofv_values,
            coordinates.len(),
            policy,
            below_fitted_objective,
        )
    });
    let fit_qualified = fit_qualification.converged
        && fit_qualification.all_subjects_evaluated
        && fit_qualification.no_subject_failures
        && fit_qualification.no_boundary_diagnostics;
    let qualified = fit_qualified
        && draw_qualification
            .as_ref()
            .is_none_or(|draws| draws.failure_fraction_adequate)
        && d_ofv
            .as_ref()
            .is_none_or(|d_ofv| d_ofv.cdf_adequate && d_ofv.below_fitted_objective == 0);
    let mut diagnostics = Vec::new();
    if !qualified {
        diagnostics.push(Diagnostic {
            code: "parameter_uncertainty_unqualified".into(),
            status: Status::Warning,
            message: "parameter uncertainty did not satisfy every enabled fit, draw, and dOFV qualification condition".into(),
            context: BTreeMap::new(),
        });
    }
    let metric_provenance = field.provenance()?;
    Ok(ParameterUncertaintyReport {
        schema_version: PARAMETER_UNCERTAINTY_REPORT_SCHEMA.into(),
        status: if qualified { Status::Ok } else { Status::Warning },
        diagnostics,
        source_model_hash,
        fitted_model_hash,
        request: request.clone(),
        runtime_policy: policy.clone(),
        fitted_point,
        parameters,
        metric: MetricReport {
            parameters: field.parameter_names()?,
            values: metric.values().to_vec(),
            log_determinant: metric.log_determinant(),
        },
        provenance: UncertaintyProvenance {
            provider: request.provider,
            metric: metric_provenance,
            chart: "declared fixed-effect domains; declared residual domains; Omega row-major log-Cholesky".into(),
            covariance_approximation: "coordinate covariance is the inverse selected metric; natural covariance is its first-order Jacobian delta-method pushforward".into(),
            draw_construction: request.draws.as_ref().map(|draws| draws.construction),
            draw_approximation: request.draws.as_ref().map(|draws| match draws.construction {
                DrawConstruction::Affine => "tangent Gaussian with affine coordinate retraction",
                DrawConstruction::ConnectionAware => "second-order Levi-Civita connection correction to the tangent Gaussian; not a Riemannian normal distribution",
                DrawConstruction::SamplingImportanceResampling => unreachable!("rejected by request validation"),
            }.into()),
            sampling_stream: request.draws.as_ref().map(|_| "KeyedRng(seed, draw, __population__, tangent_standard_normal)".into()),
            d_ofv_assessment: if request.d_ofv.is_some() {
                "enabled: every successful draw is evaluated under LaplaceContinuous and compared with the fitted objective".into()
            } else {
                "disabled: no per-draw LaplaceContinuous objective evaluations".into()
            },
            effective_relative_ridge: effective_ridge,
        },
        counts,
        draws,
        parameter_summaries,
        coordinate_matrix_summary: covariance_summary(
            coordinate_names.clone(),
            "inverse selected metric in the declared coordinate chart",
            coordinate_covariance,
        ),
        natural_matrix_summary: covariance_summary(
            parameter_names.clone(),
            "first-order Jacobian delta-method pushforward of inverse selected metric",
            natural_covariance,
        ),
        draw_coordinate_matrix_summary: request.draws.as_ref().map(|_| {
            empirical_matrix_summary(coordinate_names, &coordinate_rows)
        }),
        draw_natural_matrix_summary: request
            .draws
            .as_ref()
            .map(|_| empirical_matrix_summary(parameter_names, &natural_rows)),
        qualification: UncertaintyQualification {
            qualified,
            fit: fit_qualification,
            draws: draw_qualification,
            d_ofv,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi_square_cdf_matches_closed_form_and_reference_quantile() {
        let value = 2.75;
        assert!((chi_square_cdf(value, 2) - (1.0 - (-value / 2.0).exp())).abs() < 1e-13);
        assert!((chi_square_cdf(3.841_458_820_694_124, 1) - 0.95).abs() < 2e-12);
    }

    #[test]
    fn request_defaults_to_covariance_only_and_rejects_invalid_draws() {
        let default = ParameterUncertaintyRequest::default();
        assert!(default.draws.is_none());
        assert!(default.d_ofv.is_none());
        assert!(default.validate().is_ok());

        let request = ParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                count: 1,
                ..UncertaintyDrawRequest::default()
            }),
            ..ParameterUncertaintyRequest::default()
        };
        assert!(request.validate().is_err());

        let request = ParameterUncertaintyRequest {
            d_ofv: Some(DofvQualificationPolicy::default()),
            ..ParameterUncertaintyRequest::default()
        };
        assert!(request.validate().is_err());
    }

    #[test]
    fn keyed_draws_are_repeated_seed_stable_and_draw_count_prefix_stable() {
        let short = standard_normal_draws(20260908, 4, 3);
        let repeated = standard_normal_draws(20260908, 4, 3);
        let long = standard_normal_draws(20260908, 12, 3);
        let other_seed = standard_normal_draws(20260909, 4, 3);
        assert_eq!(short, repeated);
        assert_eq!(short, long[..4]);
        assert_ne!(short, other_seed);
    }

    /// A model where `ETA_KA` is declared `same` as `ETA_CL` (issues #98/#186): full-round-trip
    /// coverage of `estimate_parameter_uncertainty` against the non-gated
    /// `ExpectedBlockProductInformation` metric operator, catching the three bugs found while
    /// building `validation/covariance_replication/`'s worked example (a rectangular-Jacobian
    /// out-of-bounds panic in `delta_covariance`, a coordinate/natural parameter-name mix-up in
    /// the matrix summaries, and an unconditional exact-closure call inside `parameter_names()`).
    fn replicated_package() -> mantra_model::ModelPackage {
        use mantra_model::{
            AdministrationRoute, CovarianceReplicationGroup, Endpoint, Expression,
            IndividualParameter, ObservationLikelihood, ParameterDomain, ParameterRole,
            PopulationParameter, PredictionSource, RandomEffectBlock, ScientificModel, SemanticId,
            StructuralComponent, Unit, MODEL_PACKAGE_SCHEMA,
        };
        let model = ScientificModel {
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("Ka".into()),
                    value: 1.2,
                    unit: Unit::new("1/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_PROP".into()),
                    value: 0.1,
                    unit: Unit::new("1").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: SemanticId("OMEGA".into()),
                effects: vec![
                    SemanticId("ETA_CL".into()),
                    SemanticId("ETA_V".into()),
                    SemanticId("ETA_KA".into()),
                ],
                covariance: vec![
                    vec![0.09, 0.00, 0.00],
                    vec![0.00, 0.16, 0.00],
                    vec![0.00, 0.00, 0.09],
                ],
                level: Default::default(),
                same: vec![CovarianceReplicationGroup {
                    source: vec![SemanticId("ETA_CL".into())],
                    replicas: vec![vec![SemanticId("ETA_KA".into())]],
                }],
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("V".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_V".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("Ka_i".into()),
                    unit: Unit::new("1/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("Ka".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_KA".into()),
                                }),
                            },
                        ],
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::ExtravascularFirstOrder),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: Some(SemanticId("Ka_i".into())),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::ProportionalNormal {
                    sigma_prop: SemanticId("SIGMA_PROP".into()),
                },
            }],
        };
        mantra_model::ModelPackage {
            schema_version: MODEL_PACKAGE_SCHEMA.into(),
            scientific_model: model,
            data_bindings: Vec::new(),
            capability_requirements: Vec::new(),
            extensions: Default::default(),
        }
    }

    #[test]
    fn estimate_parameter_uncertainty_round_trips_a_covariance_replicated_model() {
        let package = replicated_package();
        let model = package.compile().unwrap();
        let events = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let population = mantra_data::compile_events(&events.document.records).unwrap();
        let policy = RuntimePolicy::default();
        let population_evaluation =
            mantra_engine::evaluate_population(&model, &population, &policy).unwrap();
        let fit = FitResult {
            optimizer: "test_fixture_not_a_real_fit".into(),
            metric: "n/a".into(),
            model: package.scientific_model.clone(),
            objective: population_evaluation.objective.unwrap(),
            converged: false,
            iterations: Vec::new(),
            uncertainty: None,
            boundary_diagnostics: Vec::new(),
            diagnostics: None,
            population_evaluation,
            held: None,
            laplace_gradient_backend: None,
            stopped_at_noise_floor: false,
        };
        let request = ParameterUncertaintyRequest {
            metric_operator: MetricOperator::ExpectedBlockProductInformation,
            ..ParameterUncertaintyRequest::default()
        };
        let report =
            estimate_parameter_uncertainty(&package, &fit, &population, &policy, &request).unwrap();

        let by_name = |name: &str| {
            report
                .parameter_summaries
                .iter()
                .find(|summary| summary.descriptor.parameter == name)
                .unwrap_or_else(|| panic!("missing summary {name}"))
        };
        let source = by_name("omega_variance[ETA_CL]");
        let replica = by_name("omega_variance[ETA_KA]");
        assert!(source.coordinate.is_some());
        assert!(
            replica.coordinate.is_none(),
            "a replica has no coordinate of its own"
        );
        assert_eq!(source.natural.estimate, replica.natural.estimate);
        assert_eq!(
            source.natural.standard_deviation,
            replica.natural.standard_deviation
        );
        let fixed_zero = by_name("omega_covariance[ETA_KA,ETA_CL]");
        assert!(fixed_zero.coordinate.is_none());
        assert_eq!(fixed_zero.natural.estimate, 0.0);
        assert_eq!(fixed_zero.natural.standard_deviation, Some(0.0));

        // Coordinate-space and natural-space matrix summaries must each carry their own,
        // differently-sized label list (issue found via this test: they were swapped).
        assert_eq!(
            report.coordinate_matrix_summary.parameters.len(),
            model.omega_coordinate_dimension() + 4 // + fixed(CL,V,Ka) + residual(SIGMA_PROP)
        );
        assert_eq!(
            report.natural_matrix_summary.parameters.len(),
            report.parameter_summaries.len()
        );
        assert!(report.coordinate_matrix_summary.parameters[0].starts_with("log_"));
    }

    /// Issue #199: `mantra uncertainty` must report a held parameter's derivation as
    /// `HeldFixed`, with no coordinate of its own and no fabricated `Some(0.0)` standard
    /// deviation — `validate_fit_structure` must accept the (legitimately unchanged) held value,
    /// and `FitResult::held` must be enough on its own to carry the holding forward through a
    /// fresh recompile from `package`/`fit.model` (neither of which stores a held annotation).
    #[test]
    fn estimate_parameter_uncertainty_reports_held_fixed_with_no_fabricated_se() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;

        let package = replicated_package();
        let model = package.compile().unwrap();
        let held_request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("V".into()),
        }]);
        let held = resolve_held_parameters(&package.scientific_model, &held_request).unwrap();
        let held_model = model.with_held_parameters(&held).unwrap();

        let events = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let population = mantra_data::compile_events(&events.document.records).unwrap();
        let policy = RuntimePolicy::default();
        let population_evaluation =
            mantra_engine::evaluate_population(&held_model, &population, &policy).unwrap();
        let fit = FitResult {
            optimizer: "test_fixture_not_a_real_fit".into(),
            metric: "n/a".into(),
            model: package.scientific_model.clone(),
            objective: population_evaluation.objective.unwrap(),
            converged: false,
            iterations: Vec::new(),
            uncertainty: None,
            boundary_diagnostics: Vec::new(),
            diagnostics: None,
            population_evaluation,
            held: held_model.held_parameter_request(),
            laplace_gradient_backend: None,
            stopped_at_noise_floor: false,
        };
        let request = ParameterUncertaintyRequest {
            metric_operator: MetricOperator::ExpectedBlockProductInformation,
            ..ParameterUncertaintyRequest::default()
        };
        let report =
            estimate_parameter_uncertainty(&package, &fit, &population, &policy, &request).unwrap();

        let v = report
            .parameter_summaries
            .iter()
            .find(|summary| summary.descriptor.parameter == "V")
            .unwrap();
        assert!(
            matches!(
                v.descriptor.derivation,
                ParameterDerivation::HeldFixed { declared_value } if declared_value == 20.0
            ),
            "V must be reported HeldFixed at its declared value: {:?}",
            v.descriptor.derivation
        );
        assert!(
            v.coordinate.is_none(),
            "a held parameter has no coordinate of its own"
        );
        assert_eq!(v.natural.estimate, 20.0);
        assert_eq!(
            v.natural.standard_deviation, None,
            "a held parameter must report no fabricated standard deviation"
        );
        assert_eq!(v.natural.variance, None);

        // The independently-estimated CL must still get a genuine coordinate and SE.
        let cl = report
            .parameter_summaries
            .iter()
            .find(|summary| summary.descriptor.parameter == "CL")
            .unwrap();
        assert!(matches!(
            cl.descriptor.derivation,
            ParameterDerivation::Independent
        ));
        assert!(cl.coordinate.is_some());
    }

    /// A tampered held value must be rejected explicitly rather than silently accepted, since a
    /// drifted held parameter would make every reported quantity for the rest of the model
    /// unreliable (its "fixed" quantity secretly moved).
    #[test]
    fn validate_fit_structure_rejects_a_drifted_held_value() {
        use mantra_model::held::{HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;

        let package = replicated_package();
        let mut fitted = package.scientific_model.clone();
        fitted
            .parameters
            .iter_mut()
            .find(|p| p.id.0 == "V")
            .unwrap()
            .value = 99.0;
        let held_request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("V".into()),
        }]);
        let error = validate_fit_structure(&package.scientific_model, &fitted, Some(&held_request))
            .unwrap_err();
        assert!(error.to_string().contains("held parameter"));
        assert!(error.to_string().contains("drifted"));
    }
}
