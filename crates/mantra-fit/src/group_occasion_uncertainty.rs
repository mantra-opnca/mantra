//! Group + occasion/period (issue #81 axis 1 item C, phase C-xi) parameter-uncertainty
//! reporting — the sibling of `group_uncertainty.rs` built on
//! [`crate::geometric_uncertainty_group_occasion::GroupOccasionMetricField`] instead of
//! `GroupMetricField`. See that module's doc comment for the chart and metric-kind decisions this
//! reuses. Every purely numeric helper this needs is reused verbatim from `uncertainty.rs` via
//! `pub(crate)` visibility, not duplicated — see that module for the covariance/delta-method/draw/
//! dOFV math.

use crate::geometric_uncertainty::{
    affine_draw, connection_corrected_draw, standard_normal_draws, ParameterPoint,
};
use crate::geometric_uncertainty_group_occasion::{
    GroupOccasionExperimentalMetricKind, GroupOccasionMetricField, GroupOccasionMetricProvenance,
    GroupOccasionNaturalParameterDescriptor,
};
use crate::group_occasion_fit::GroupOccasionFitResult;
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

pub const GROUP_OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA: &str =
    "mantra.group-occasion-parameter-uncertainty-request/v1alpha1";
pub const GROUP_OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA: &str =
    "mantra.group-occasion-parameter-uncertainty-report/v1alpha1";

fn group_occasion_default_finite_difference_step() -> f64 {
    1e-4
}

fn group_occasion_default_logdet_finite_difference_step() -> f64 {
    1e-4
}

/// The group+occasion/period sibling of
/// [`crate::group_uncertainty::GroupParameterUncertaintyRequest`]. No `metric_operator` field:
/// only one group+occasion metric kind is in scope this round
/// (`GroupOccasionExperimentalMetricKind`'s own doc comment says why).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupOccasionParameterUncertaintyRequest {
    pub schema_version: String,
    #[serde(default)]
    pub provider: UncertaintyProvider,
    #[serde(default)]
    pub chart: ParameterChart,
    #[serde(default = "group_occasion_default_finite_difference_step")]
    pub finite_difference_step: f64,
    /// The population closure's own logdet-gradient finite-difference step
    /// (`GroupOccasionMetricField::laplace_nll_at`'s own doc comment says why this is separate
    /// from `finite_difference_step`, which is the expected-information residual-block step).
    #[serde(default = "group_occasion_default_logdet_finite_difference_step")]
    pub logdet_finite_difference_step: f64,
    #[serde(default)]
    pub regularization: MetricRegularizationPolicy,
    #[serde(default)]
    pub draws: Option<UncertaintyDrawRequest>,
    #[serde(default)]
    pub d_ofv: Option<DofvQualificationPolicy>,
}

impl Default for GroupOccasionParameterUncertaintyRequest {
    fn default() -> Self {
        Self {
            schema_version: GROUP_OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA.into(),
            provider: UncertaintyProvider::Geometry,
            chart: ParameterChart::ModelDeclaredProduct,
            finite_difference_step: group_occasion_default_finite_difference_step(),
            logdet_finite_difference_step: group_occasion_default_logdet_finite_difference_step(),
            regularization: MetricRegularizationPolicy::default(),
            draws: None,
            d_ofv: None,
        }
    }
}

impl GroupOccasionParameterUncertaintyRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != GROUP_OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported group+occasion parameter uncertainty request schema {}",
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
pub struct GroupOccasionParameterSummary {
    pub descriptor: GroupOccasionNaturalParameterDescriptor,
    pub coordinate: ScaleSummary,
    pub natural: ScaleSummary,
    pub relative_standard_error_percent: Option<f64>,
    pub relative_standard_error_status: String,
}

/// The group+occasion/period sibling of
/// [`crate::group_uncertainty::GroupFitQualification`], sourced from [`GroupOccasionFitResult`].
/// Simpler than the eta-only/occasion-only cases for the same reason `GroupFitQualification` is:
/// `population_group_occasion_laplace_nll_closure` has no partial-failure capture at all (any
/// group's failure aborts the whole call), so there is no evaluated/failed-group count to report,
/// only convergence at group granularity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupOccasionFitQualification {
    pub converged: bool,
    pub total_groups: usize,
    pub non_converged_groups: usize,
    pub no_non_converged_groups: bool,
    pub no_boundary_diagnostics: bool,
    pub boundary_diagnostics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupOccasionUncertaintyQualification {
    pub qualified: bool,
    pub fit: GroupOccasionFitQualification,
    pub draws: Option<DrawQualification>,
    pub d_ofv: Option<DofvQualification>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupOccasionUncertaintyProvenance {
    pub provider: UncertaintyProvider,
    pub metric: GroupOccasionMetricProvenance,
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
pub struct GroupOccasionParameterUncertaintyReport {
    pub schema_version: String,
    pub status: Status,
    pub diagnostics: Vec<Diagnostic>,
    pub source_model_hash: String,
    pub fitted_model_hash: String,
    pub request: GroupOccasionParameterUncertaintyRequest,
    pub runtime_policy: RuntimePolicy,
    pub fitted_point: ParameterPoint,
    pub parameters: Vec<GroupOccasionNaturalParameterDescriptor>,
    pub metric: MetricReport,
    pub provenance: GroupOccasionUncertaintyProvenance,
    pub counts: DrawCounts,
    pub draws: Vec<UncertaintyDraw>,
    pub parameter_summaries: Vec<GroupOccasionParameterSummary>,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
    pub draw_coordinate_matrix_summary: Option<MatrixSummary>,
    pub draw_natural_matrix_summary: Option<MatrixSummary>,
    pub qualification: GroupOccasionUncertaintyQualification,
}

fn regularized_group_occasion_field_and_metric<'a>(
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    request: &GroupOccasionParameterUncertaintyRequest,
) -> Result<(GroupOccasionMetricField<'a>, MetricTensor, f64)> {
    let mut ridge = request.regularization.initial_relative_ridge;
    let mut last_error = None;
    for _ in 0..request.regularization.maximum_attempts {
        let field = GroupOccasionMetricField::new(
            model,
            population,
            policy,
            GroupOccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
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

pub fn estimate_group_occasion_parameter_uncertainty(
    package: &ModelPackage,
    fit: &GroupOccasionFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GroupOccasionParameterUncertaintyRequest,
) -> Result<GroupOccasionParameterUncertaintyReport> {
    request.validate()?;
    package.validate()?;
    // `fit_trust_region_group_occasion_experimental` rejects any held declaration explicitly
    // (`initial.reject_any_held`), so `GroupOccasionFitResult` carries no held field.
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
            "estimate_group_occasion_parameter_uncertainty needs a group-level random-effect \
             block; use estimate_occasion_parameter_uncertainty for an occasion-only fit"
                .into(),
        ));
    }
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "estimate_group_occasion_parameter_uncertainty needs an occasion-level \
             random-effect block; use estimate_group_parameter_uncertainty for a group-only fit"
                .into(),
        ));
    }
    // Issue #81 axis 3 phase 10: no guard needed any more, mirroring `GroupOccasionMetricField::
    // new`'s identical phase 10 change.
    let (field, metric, effective_ridge) =
        regularized_group_occasion_field_and_metric(&model, population, policy, request)?;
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
            GroupOccasionParameterSummary {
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
    let non_converged_groups = fit.group_closures.iter().filter(|c| !c.converged).count();
    let fit_qualification = GroupOccasionFitQualification {
        converged: fit.converged,
        total_groups: fit.group_count,
        non_converged_groups,
        no_non_converged_groups: non_converged_groups == 0,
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
        && fit_qualification.no_non_converged_groups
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
            code: "group_occasion_parameter_uncertainty_unqualified".into(),
            status: Status::Warning,
            message: "group+occasion parameter uncertainty did not satisfy every enabled fit, \
                      draw, and dOFV qualification condition"
                .into(),
            context: BTreeMap::new(),
        });
    }
    let metric_provenance = field.provenance()?;
    Ok(GroupOccasionParameterUncertaintyReport {
        schema_version: GROUP_OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA.into(),
        status: if qualified { Status::Ok } else { Status::Warning },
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
        provenance: GroupOccasionUncertaintyProvenance {
            provider: request.provider,
            metric: metric_provenance,
            chart: "declared fixed-effect domains; declared residual domains; Omega/Pi/Rho/\
                    Sigma_group row-major log-Cholesky"
                .into(),
            covariance_approximation: "coordinate covariance is the inverse selected metric; \
                                        natural covariance is its first-order Jacobian \
                                        delta-method pushforward"
                .into(),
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
        qualification: GroupOccasionUncertaintyQualification {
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
    use crate::geometric_uncertainty_group_occasion::GroupOccasionNaturalParameterKind;
    use crate::group_occasion_fit::{
        fit_trust_region_group_occasion_experimental, GroupOccasionFitConfig,
    };
    use crate::FitConfig;
    use mantra_data::{
        CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
        EventRecord, MissingnessDeclaration, SegmentedPopulation, SubjectEvents,
    };
    use mantra_model::load_model_package;
    use mantra_types::SubjectId;
    use serde_json::json;

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-10,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    const TRUE_CL: f64 = 5.0;
    const TRUE_V: f64 = 20.0;
    const TRUE_SIGMA_ADD: f64 = 0.3;
    const TRUE_OMEGA_VAR: f64 = 0.04;
    const TRUE_PI_VAR: f64 = 0.03;
    const TRUE_SIGMA_GROUP_VAR: f64 = 0.09;
    const N_GROUPS: usize = 8;
    const SUBJECTS_PER_GROUP: usize = 4;
    const SAMPLE_TIMES: [f64; 2] = [0.5, 4.0];

    /// Plain xorshift RNG, the same convention `group_uncertainty.rs`'s own tests use.
    struct Rng {
        state: u64,
    }

    impl Rng {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }
        fn uniform(&mut self) -> f64 {
            let mut x = self.state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.state = x;
            (x >> 11) as f64 / (1_u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            let (u1, u2) = (self.uniform().max(1e-12), self.uniform());
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    fn one_compartment_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
        (dose / v) * (-(cl / v) * t).exp()
    }

    /// Deliberately off in every block (fixed effect, omega, pi, and sigma_group) relative to
    /// the `TRUE_*` constants `generate_population` draws from — mirrors `group_uncertainty.rs`'s
    /// own integration test's perturbed start.
    fn perturbed_start_plan() -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "group-occasion-uncertainty-test",
                "parameters": [
                    {"id": "CL", "value": 3.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": TRUE_V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": 0.6, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.16]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.10]],
                     "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}},
                    {"id": "IOG", "effects": ["KAPPA_SITE"], "covariance": [[0.25]],
                     "level": {"group": {"covariate": "SITE"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "random_effect", "id": "ETA_CL"},
                                {"op": "random_effect", "id": "KAPPA_CL"}]},
                            {"op": "random_effect", "id": "KAPPA_SITE"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    fn subject_events(id: &str, site: &str, dv: [f64; 4]) -> SubjectEvents {
        let covariate = EventRecord {
            endpoint: None,
            subject: SubjectId(id.into()),
            time: 0.0,
            order: Some(-1),
            source_row: 0,
            event: EventKind::CovariateValue {
                covariate: "SITE".into(),
                value: Some(mantra_data::SeriesValue::Level(site.into())),
                missing: None,
            },
        };
        let dose_at = |time: f64, row: usize| EventRecord {
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: row,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        };
        let observation_at = |time: f64, row: usize, value: f64| EventRecord {
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: row,
            event: EventKind::Observation { value },
        };
        SubjectEvents {
            subject: SubjectId(id.into()),
            events: vec![
                covariate,
                dose_at(0.0, 1),
                observation_at(SAMPLE_TIMES[0], 2, dv[0]),
                observation_at(SAMPLE_TIMES[1], 3, dv[1]),
                dose_at(12.0, 4),
                observation_at(12.0 + SAMPLE_TIMES[0], 5, dv[2]),
                observation_at(12.0 + SAMPLE_TIMES[1], 6, dv[3]),
            ],
        }
    }

    fn generate_population(seed: u64) -> SegmentedPopulation {
        let mut rng = Rng::new(seed);
        let mut subjects = Vec::with_capacity(N_GROUPS * SUBJECTS_PER_GROUP);
        for group in 0..N_GROUPS {
            let site = format!("S{group}");
            let kappa_g = TRUE_SIGMA_GROUP_VAR.sqrt() * rng.normal();
            for member in 0..SUBJECTS_PER_GROUP {
                let eta_i = TRUE_OMEGA_VAR.sqrt() * rng.normal();
                let kappa_occ_1 = TRUE_PI_VAR.sqrt() * rng.normal();
                let kappa_occ_2 = TRUE_PI_VAR.sqrt() * rng.normal();
                let cl_1 = TRUE_CL * (eta_i + kappa_occ_1 + kappa_g).exp();
                let cl_2 = TRUE_CL * (eta_i + kappa_occ_2 + kappa_g).exp();
                let dv = [
                    (one_compartment_bolus(cl_1, TRUE_V, 100.0, SAMPLE_TIMES[0])
                        + TRUE_SIGMA_ADD * rng.normal())
                    .max(0.01),
                    (one_compartment_bolus(cl_1, TRUE_V, 100.0, SAMPLE_TIMES[1])
                        + TRUE_SIGMA_ADD * rng.normal())
                    .max(0.01),
                    (one_compartment_bolus(cl_2, TRUE_V, 100.0, SAMPLE_TIMES[0])
                        + TRUE_SIGMA_ADD * rng.normal())
                    .max(0.01),
                    (one_compartment_bolus(cl_2, TRUE_V, 100.0, SAMPLE_TIMES[1])
                        + TRUE_SIGMA_ADD * rng.normal())
                    .max(0.01),
                ];
                let id = format!("g{group}s{member}");
                subjects.push(subject_events(&id, &site, dv));
            }
        }
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        SegmentedPopulation {
            subjects,
            total_records,
            declarations: EventDeclarations {
                covariates: vec![CovariateDeclaration {
                    id: "SITE".into(),
                    value: DeclaredValueType::Categorical {
                        levels: (0..N_GROUPS).map(|g| format!("S{g}")).collect(),
                    },
                    missingness: MissingnessDeclaration::Forbidden,
                }],
                ..EventDeclarations::default()
            },
        }
    }

    fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let population = generate_population(0x1234_5678_9ABC_DEF0);
        (perturbed_start_plan(), population)
    }

    fn package_for(model: &ExecutableModelPlan) -> ModelPackage {
        load_model_package(
            &serde_json::to_vec(&json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": model.model,
                "data_bindings": [],
                "capability_requirements": [],
                "extensions": {}
            }))
            .unwrap(),
        )
        .unwrap()
        .package
    }

    /// Fits a group+occasion fixture, estimates group+occasion uncertainty with draws and dOFV
    /// enabled, and checks the report qualifies and a dense cross term (Omega x Sigma_group)
    /// survived into the reported metric — mirroring
    /// `group_uncertainty::tests::round_trip_estimates_dense_uncertainty_with_draws_and_d_ofv`.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn round_trip_estimates_dense_uncertainty_with_draws_and_d_ofv() {
        let (model, population) = fixture();
        let policy = policy();
        let fit = fit_trust_region_group_occasion_experimental(
            &model,
            &population,
            &policy,
            &GroupOccasionFitConfig {
                fit: FitConfig {
                    max_iterations: 500,
                    ..FitConfig::default()
                },
                logdet_step: 1e-4,
            },
        )
        .unwrap();
        assert!(fit.converged, "{:?}", fit.iterations.last());
        let package = package_for(&model);
        let request = GroupOccasionParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                // Kept small deliberately, mirroring `group_uncertainty.rs`'s own reasoning:
                // `GroupOccasionMetricField::laplace_nll_at` calls the full population closure
                // per draw, a genuinely more expensive per-draw cost this unit test keeps small.
                count: 40,
                ..UncertaintyDrawRequest::default()
            }),
            d_ofv: Some(DofvQualificationPolicy::default()),
            ..GroupOccasionParameterUncertaintyRequest::default()
        };
        let report = estimate_group_occasion_parameter_uncertainty(
            &package,
            &fit,
            &population,
            &policy,
            &request,
        )
        .unwrap();
        assert_eq!(report.status, Status::Ok, "{:?}", report.diagnostics);
        assert!(report.qualification.qualified);
        assert!(report.qualification.d_ofv.as_ref().unwrap().cdf_adequate);

        let omega_index = report
            .parameters
            .iter()
            .position(|descriptor| {
                descriptor.kind == GroupOccasionNaturalParameterKind::OmegaVariance
            })
            .unwrap();
        let sigma_group_index = report
            .parameters
            .iter()
            .position(|descriptor| {
                descriptor.kind == GroupOccasionNaturalParameterKind::SigmaGroupVariance
            })
            .unwrap();
        assert!(
            report.metric.values[omega_index][sigma_group_index].abs() > 0.0,
            "expected a nonzero dense omega x sigma_group cross term in the reported metric"
        );
        assert_eq!(
            report.metric.values[omega_index][sigma_group_index],
            report.metric.values[sigma_group_index][omega_index]
        );

        let coordinate_covariance = report.coordinate_matrix_summary.covariance.unwrap();
        for (i, row) in coordinate_covariance.iter().enumerate() {
            assert!(
                row[i].is_finite() && row[i] > 0.0,
                "diagonal {i} not positive finite"
            );
        }
    }

    /// Issue #81 axis 3 phase 10: `estimate_group_occasion_parameter_uncertainty` now supports a
    /// Group-level residual-effect binding end to end — a real fit-then-estimate-uncertainty round
    /// trip, mirroring `group_uncertainty.rs`'s own phase 9e test one axis over.
    #[test]
    fn estimates_uncertainty_for_a_group_level_residual_effect_binding() {
        let mut model = perturbed_start_plan().model;
        model
            .residual_effects
            .push(mantra_model::ResidualEffectBinding {
                id: mantra_model::SemanticId("ROG_SIGMA".into()),
                scale: mantra_model::SemanticId("SIGMA_ADD".into()),
                effect: mantra_model::SemanticId("KAPPA_SITE".into()),
            });
        let model = model.compile().unwrap();
        assert_eq!(
            model.residual_effect_bindings[0].level,
            mantra_model::ResidualEffectLevel::Group(0)
        );
        let population = generate_population(0x1234_5678_9ABC_DEF0);
        let policy = policy();
        // This identity-metric MVP fitter is documented as needing many iterations on some
        // cohorts; the bar here is material progress, not `converged`, mirroring `group_occasion_
        // fit.rs`'s own bar for its Group-level test.
        let fit = fit_trust_region_group_occasion_experimental(
            &model,
            &population,
            &policy,
            &GroupOccasionFitConfig {
                fit: FitConfig {
                    max_iterations: 500,
                    ..FitConfig::default()
                },
                logdet_step: 1e-4,
            },
        )
        .expect("a Group-level residual-effect binding should fit end to end");
        let package = package_for(&model);
        let report = estimate_group_occasion_parameter_uncertainty(
            &package,
            &fit,
            &population,
            &policy,
            &GroupOccasionParameterUncertaintyRequest::default(),
        )
        .unwrap();
        assert!(
            matches!(report.status, Status::Ok | Status::Warning),
            "{:?}",
            report.diagnostics
        );
        let coordinate_covariance = report.coordinate_matrix_summary.covariance.unwrap();
        for (i, row) in coordinate_covariance.iter().enumerate() {
            assert!(
                row[i].is_finite() && row[i] > 0.0,
                "diagonal {i} not positive finite"
            );
        }
    }
}
