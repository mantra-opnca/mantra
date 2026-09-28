//! Multi-tier group-hub (issue #81 axis 1 item D1) parameter-uncertainty reporting — the sibling
//! of `group_uncertainty.rs` for a `group_chain` forming a single tree of any depth/branching,
//! built on [`crate::geometric_uncertainty_group_chain::GroupChainMetricField`]. See that module's
//! doc comment: items A/B and `ConnectionAware` draws are ported from the single-tier module.
//! Every purely numeric helper this needs is reused verbatim from `uncertainty.rs`, not duplicated.

use crate::geometric_uncertainty::{
    affine_draw, connection_corrected_draw, standard_normal_draws, ParameterPoint,
};
use crate::geometric_uncertainty_group_chain::{
    GroupChainExperimentalMetricKind, GroupChainMetricField, GroupChainMetricProvenance,
    GroupChainNaturalParameterDescriptor,
};
use crate::group_chain_fit::GroupChainFitResult;
use crate::uncertainty::{
    covariance_summary, d_ofv_qualification, delta_covariance, empirical_matrix_summary,
    inverse_metric, scale_summary, validate_fit_structure, validate_regularization_and_draws,
    DofvQualification, DofvQualificationPolicy, DrawConstruction, DrawCounts, DrawQualification,
    MatrixSummary, MetricRegularizationPolicy, MetricReport, ParameterChart, ScaleSummary,
    UncertaintyDraw, UncertaintyDrawRequest, UncertaintyProvider,
};
use mantra_data::SegmentedPopulation;
use mantra_manifolds::MetricTensor;
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{Diagnostic, MantraError, Result, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const GROUP_CHAIN_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA: &str =
    "mantra.group-chain-parameter-uncertainty-request/v1alpha1";
pub const GROUP_CHAIN_PARAMETER_UNCERTAINTY_REPORT_SCHEMA: &str =
    "mantra.group-chain-parameter-uncertainty-report/v1alpha1";

fn group_chain_default_finite_difference_step() -> f64 {
    1e-4
}

fn group_chain_default_logdet_finite_difference_step() -> f64 {
    1e-4
}

/// The multi-tier sibling of [`crate::group_uncertainty::GroupParameterUncertaintyRequest`]. No
/// `metric_operator` field, same reason: only one metric kind is in scope this round.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupChainParameterUncertaintyRequest {
    pub schema_version: String,
    #[serde(default)]
    pub provider: UncertaintyProvider,
    #[serde(default)]
    pub chart: ParameterChart,
    #[serde(default = "group_chain_default_finite_difference_step")]
    pub finite_difference_step: f64,
    #[serde(default = "group_chain_default_logdet_finite_difference_step")]
    pub logdet_finite_difference_step: f64,
    #[serde(default)]
    pub regularization: MetricRegularizationPolicy,
    #[serde(default)]
    pub draws: Option<UncertaintyDrawRequest>,
    #[serde(default)]
    pub d_ofv: Option<DofvQualificationPolicy>,
}

impl Default for GroupChainParameterUncertaintyRequest {
    fn default() -> Self {
        Self {
            schema_version: GROUP_CHAIN_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA.into(),
            provider: UncertaintyProvider::Geometry,
            chart: ParameterChart::ModelDeclaredProduct,
            finite_difference_step: group_chain_default_finite_difference_step(),
            logdet_finite_difference_step: group_chain_default_logdet_finite_difference_step(),
            regularization: MetricRegularizationPolicy::default(),
            draws: None,
            d_ofv: None,
        }
    }
}

impl GroupChainParameterUncertaintyRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != GROUP_CHAIN_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported group-chain parameter uncertainty request schema {}",
                self.schema_version
            )));
        }
        if !self.logdet_finite_difference_step.is_finite()
            || self.logdet_finite_difference_step <= 0.0
        {
            return Err(MantraError::Validation(
                "logdet_finite_difference_step must be finite and positive".into(),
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupChainParameterSummary {
    pub descriptor: GroupChainNaturalParameterDescriptor,
    pub coordinate: ScaleSummary,
    pub natural: ScaleSummary,
    pub relative_standard_error_percent: Option<f64>,
    pub relative_standard_error_status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupChainFitQualification {
    pub converged: bool,
    pub total_units: usize,
    pub non_converged_units: usize,
    pub no_non_converged_units: bool,
    pub no_boundary_diagnostics: bool,
    pub boundary_diagnostics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupChainUncertaintyQualification {
    pub qualified: bool,
    pub fit: GroupChainFitQualification,
    pub draws: Option<DrawQualification>,
    pub d_ofv: Option<DofvQualification>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupChainUncertaintyProvenance {
    pub provider: UncertaintyProvider,
    pub metric: GroupChainMetricProvenance,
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
pub struct GroupChainParameterUncertaintyReport {
    pub schema_version: String,
    pub status: Status,
    pub diagnostics: Vec<Diagnostic>,
    pub source_model_hash: String,
    pub fitted_model_hash: String,
    pub request: GroupChainParameterUncertaintyRequest,
    pub runtime_policy: RuntimePolicy,
    pub fitted_point: ParameterPoint,
    pub parameters: Vec<GroupChainNaturalParameterDescriptor>,
    pub metric: MetricReport,
    pub provenance: GroupChainUncertaintyProvenance,
    pub counts: DrawCounts,
    pub draws: Vec<UncertaintyDraw>,
    pub parameter_summaries: Vec<GroupChainParameterSummary>,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
    pub draw_coordinate_matrix_summary: Option<MatrixSummary>,
    pub draw_natural_matrix_summary: Option<MatrixSummary>,
    pub qualification: GroupChainUncertaintyQualification,
}

fn regularized_group_chain_field_and_metric<'a>(
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    request: &GroupChainParameterUncertaintyRequest,
) -> Result<(GroupChainMetricField<'a>, MetricTensor, f64)> {
    let mut ridge = request.regularization.initial_relative_ridge;
    let mut last_error = None;
    for _ in 0..request.regularization.maximum_attempts {
        let field = GroupChainMetricField::new(
            model,
            population,
            policy,
            GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            request.finite_difference_step,
            request.logdet_finite_difference_step,
            ridge,
        )?;
        match field.metric_at(&field.coordinates()?) {
            Ok(metric) => return Ok((field, metric, ridge)),
            Err(error) => last_error = Some(error),
        }
        ridge *= request.regularization.multiplier;
    }
    Err(last_error.unwrap_or_else(|| {
        MantraError::Numerical("declared metric regularization attempts were exhausted".into())
    }))
}

pub fn estimate_group_chain_parameter_uncertainty(
    package: &ModelPackage,
    fit: &GroupChainFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GroupChainParameterUncertaintyRequest,
) -> Result<GroupChainParameterUncertaintyReport> {
    request.validate()?;
    package.validate()?;
    validate_fit_structure(&package.scientific_model, &fit.model, None)?;

    let source_model_hash = package.semantic_hash()?;
    let mut fitted_package = package.clone();
    fitted_package.scientific_model = fit.model.clone();
    let fitted_model_hash = fitted_package.semantic_hash()?;
    let model = fitted_package.compile()?;
    let model =
        mantra_engine::covariates::bind_series_backed_covariates(model, &population.declarations)?;
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "estimate_group_chain_parameter_uncertainty needs a group-level random-effect \
             block; use estimate_parameter_uncertainty for an eta-only fit"
                .into(),
        ));
    }
    // Issue #81 axis 3 phase 5: defense in depth alongside `GroupChainMetricField::new`'s own
    // guard — no engine-level closure/information-module support for a residual-effect binding at
    // any level yet (phase 9 adds Group).
    mantra_engine::reject_residual_effect_bindings(
        &model,
        "estimate_group_chain_parameter_uncertainty",
    )?;
    let (field, metric, effective_ridge) =
        regularized_group_chain_field_and_metric(&model, population, policy, request)?;
    let coordinates = field.coordinates()?;
    let fitted_point = field.parameter_point_at(&coordinates)?;
    let parameters = field.natural_parameter_descriptors()?;
    let parameter_names = parameters
        .iter()
        .map(|descriptor| descriptor.parameter.clone())
        .collect::<Vec<_>>();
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

    let parameter_summaries = parameters
        .iter()
        .enumerate()
        .map(|(index, descriptor)| {
            let coordinate_values = successful_points
                .iter()
                .map(|point| point.coordinates[index])
                .collect::<Vec<_>>();
            let natural_values = successful_points
                .iter()
                .map(|point| point.natural_values[index])
                .collect::<Vec<_>>();
            let probabilities = request
                .draws
                .as_ref()
                .map_or(&[][..], |draws| draws.quantile_probabilities.as_slice());
            let coordinate = scale_summary(
                &coordinate_values,
                fitted_point.coordinates[index],
                coordinate_covariance[index][index],
                probabilities,
                None,
                None,
            );
            let natural = scale_summary(
                &natural_values,
                fitted_point.natural_values[index],
                natural_covariance[index][index],
                probabilities,
                descriptor.lower_bound,
                descriptor.upper_bound,
            );
            let relative_standard_error_percent = descriptor
                .percent_rse_meaningful
                .then(|| {
                    natural
                        .standard_deviation
                        .map(|sd| 100.0 * sd / fitted_point.natural_values[index].abs())
                })
                .flatten()
                .filter(|value| value.is_finite());
            GroupChainParameterSummary {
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
        .collect();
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
    let non_converged_units = fit.unit_closures.iter().filter(|c| !c.converged).count();
    let fit_qualification = GroupChainFitQualification {
        converged: fit.converged,
        total_units: fit.unit_count,
        non_converged_units,
        no_non_converged_units: non_converged_units == 0,
        no_boundary_diagnostics: fit.boundary_diagnostics.is_empty(),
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
        && fit_qualification.no_non_converged_units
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
            code: "group_chain_parameter_uncertainty_unqualified".into(),
            status: Status::Warning,
            message: "group-chain parameter uncertainty did not satisfy every enabled fit, \
                      draw, and dOFV qualification condition"
                .into(),
            context: BTreeMap::new(),
        });
    }
    let metric_provenance = field.provenance()?;
    Ok(GroupChainParameterUncertaintyReport {
        schema_version: GROUP_CHAIN_PARAMETER_UNCERTAINTY_REPORT_SCHEMA.into(),
        status: if qualified {
            Status::Ok
        } else {
            Status::Warning
        },
        diagnostics,
        source_model_hash,
        fitted_model_hash,
        request: request.clone(),
        runtime_policy: policy.clone(),
        fitted_point,
        parameters,
        metric: MetricReport {
            parameters: field.parameter_names(),
            values: metric.values().to_vec(),
            log_determinant: metric.log_determinant(),
        },
        provenance: GroupChainUncertaintyProvenance {
            provider: request.provider,
            metric: metric_provenance,
            chart: "declared fixed-effect domains; declared residual domains; Omega row-major \
                    log-Cholesky; one Sigma_tier row-major log-Cholesky block per declared tier"
                .into(),
            covariance_approximation: "coordinate covariance is the inverse selected metric; \
                                        natural covariance is its first-order Jacobian \
                                        delta-method pushforward"
                .into(),
            draw_construction: request.draws.as_ref().map(|draws| draws.construction),
            draw_approximation: request
                .draws
                .as_ref()
                .map(|_| "tangent Gaussian with affine coordinate retraction".to_string()),
            sampling_stream: request
                .draws
                .as_ref()
                .map(|_| "KeyedRng(seed, draw, __population__, tangent_standard_normal)".into()),
            d_ofv_assessment: if request.d_ofv.is_some() {
                "enabled: every successful draw is evaluated under LaplaceContinuous and \
                 compared with the fitted objective"
                    .into()
            } else {
                "disabled: no per-draw LaplaceContinuous objective evaluations".into()
            },
            effective_relative_ridge: effective_ridge,
        },
        counts,
        draws,
        parameter_summaries,
        coordinate_matrix_summary: covariance_summary(
            parameter_names.clone(),
            "inverse selected metric in the declared coordinate chart",
            coordinate_covariance,
        ),
        natural_matrix_summary: covariance_summary(
            parameter_names.clone(),
            "first-order Jacobian delta-method pushforward of inverse selected metric",
            natural_covariance,
        ),
        draw_coordinate_matrix_summary: request
            .draws
            .as_ref()
            .map(|_| empirical_matrix_summary(parameter_names.clone(), &coordinate_rows)),
        draw_natural_matrix_summary: request
            .draws
            .as_ref()
            .map(|_| empirical_matrix_summary(parameter_names, &natural_rows)),
        qualification: GroupChainUncertaintyQualification {
            qualified,
            fit: fit_qualification,
            draws: draw_qualification,
            d_ofv,
        },
    })
}
