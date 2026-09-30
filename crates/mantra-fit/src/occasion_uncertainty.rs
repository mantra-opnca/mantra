//! Occasion-aware (issue #52 Stage 4) parameter-uncertainty reporting — the sibling of
//! `uncertainty.rs` for a model with an occasion-level random-effect block, built on
//! [`crate::geometric_uncertainty_occasion::OccasionMetricField`]. See that module's doc comment
//! for the chart and metric-kind decisions this reuses. Every purely numeric helper this needs
//! (ridge escalation shape aside) is reused verbatim from `uncertainty.rs` via `pub(crate)`
//! visibility, not duplicated — see that module for the covariance/delta-method/draw/dOFV math.

use crate::geometric_uncertainty::{
    affine_draw, connection_corrected_draw, standard_normal_draws, ParameterPoint,
};
use crate::geometric_uncertainty_occasion::{
    OccasionExperimentalMetricKind, OccasionMetricField, OccasionMetricProvenance,
    OccasionNaturalParameterDescriptor,
};
use crate::occasion_fit::OccasionFitResult;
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

pub const OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA: &str =
    "mantra.occasion-parameter-uncertainty-request/v1alpha1";
pub const OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA: &str =
    "mantra.occasion-parameter-uncertainty-report/v1alpha1";

fn occasion_default_finite_difference_step() -> f64 {
    1e-4
}

/// The occasion-aware sibling of [`crate::uncertainty::ParameterUncertaintyRequest`]. No
/// `metric_operator` field: only one occasion-aware metric kind is in scope this round
/// (`OccasionExperimentalMetricKind`'s own doc comment says why), so there is nothing to select.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionParameterUncertaintyRequest {
    pub schema_version: String,
    #[serde(default)]
    pub provider: UncertaintyProvider,
    #[serde(default)]
    pub chart: ParameterChart,
    #[serde(default = "occasion_default_finite_difference_step")]
    pub finite_difference_step: f64,
    #[serde(default)]
    pub regularization: MetricRegularizationPolicy,
    #[serde(default)]
    pub draws: Option<UncertaintyDrawRequest>,
    #[serde(default)]
    pub d_ofv: Option<DofvQualificationPolicy>,
}

impl Default for OccasionParameterUncertaintyRequest {
    fn default() -> Self {
        Self {
            schema_version: OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA.into(),
            provider: UncertaintyProvider::Geometry,
            chart: ParameterChart::ModelDeclaredProduct,
            finite_difference_step: occasion_default_finite_difference_step(),
            regularization: MetricRegularizationPolicy::default(),
            draws: None,
            d_ofv: None,
        }
    }
}

impl OccasionParameterUncertaintyRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != OCCASION_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported occasion parameter uncertainty request schema {}",
                self.schema_version
            )));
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
pub struct OccasionParameterSummary {
    pub descriptor: OccasionNaturalParameterDescriptor,
    pub coordinate: ScaleSummary,
    pub natural: ScaleSummary,
    pub relative_standard_error_percent: Option<f64>,
    pub relative_standard_error_status: String,
}

/// The occasion-aware sibling of [`crate::uncertainty::FitQualification`], sourced from
/// [`OccasionFitResult`]/its `occasion_population_evaluation` rather than `FitResult`/
/// `PopulationEvaluation`. `non_converged_subjects`/`no_non_converged_subjects` is a genuinely
/// occasion-specific qualification axis: a subject's `[eta; kappa]` mode not converging at the
/// fitted point is a real failure mode `FitResult` has no analog of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionFitQualification {
    pub converged: bool,
    pub total_subjects: usize,
    pub evaluated_subjects: usize,
    pub failed_subjects: usize,
    pub non_converged_subjects: usize,
    pub all_subjects_evaluated: bool,
    pub no_subject_failures: bool,
    pub no_non_converged_subjects: bool,
    pub no_boundary_diagnostics: bool,
    pub failures: Vec<mantra_engine::occasion_population::OccasionSubjectFailure>,
    pub boundary_diagnostics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionUncertaintyQualification {
    pub qualified: bool,
    pub fit: OccasionFitQualification,
    pub draws: Option<DrawQualification>,
    pub d_ofv: Option<DofvQualification>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionUncertaintyProvenance {
    pub provider: UncertaintyProvider,
    pub metric: OccasionMetricProvenance,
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
pub struct OccasionParameterUncertaintyReport {
    pub schema_version: String,
    pub status: Status,
    pub diagnostics: Vec<Diagnostic>,
    pub source_model_hash: String,
    pub fitted_model_hash: String,
    pub request: OccasionParameterUncertaintyRequest,
    pub runtime_policy: RuntimePolicy,
    pub fitted_point: ParameterPoint,
    pub parameters: Vec<OccasionNaturalParameterDescriptor>,
    pub metric: MetricReport,
    pub provenance: OccasionUncertaintyProvenance,
    pub counts: DrawCounts,
    pub draws: Vec<UncertaintyDraw>,
    pub parameter_summaries: Vec<OccasionParameterSummary>,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
    pub draw_coordinate_matrix_summary: Option<MatrixSummary>,
    pub draw_natural_matrix_summary: Option<MatrixSummary>,
    pub qualification: OccasionUncertaintyQualification,
}

fn regularized_occasion_field_and_metric<'a>(
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    request: &OccasionParameterUncertaintyRequest,
) -> Result<(OccasionMetricField<'a>, MetricTensor, f64)> {
    let mut ridge = request.regularization.initial_relative_ridge;
    let mut last_error = None;
    for _ in 0..request.regularization.maximum_attempts {
        let field = OccasionMetricField::new(
            model,
            population,
            policy,
            OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            request.finite_difference_step,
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

pub fn estimate_occasion_parameter_uncertainty(
    package: &ModelPackage,
    fit: &OccasionFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &OccasionParameterUncertaintyRequest,
) -> Result<OccasionParameterUncertaintyReport> {
    request.validate()?;
    package.validate()?;
    // Issue #199: occasion-aware fitting rejects any held declaration explicitly
    // (`fit_trust_region_occasion_experimental`), so `OccasionFitResult` carries no held field.
    validate_fit_structure(&package.scientific_model, &fit.model, None)?;

    let source_model_hash = package.semantic_hash()?;
    let mut fitted_package = package.clone();
    fitted_package.scientific_model = fit.model.clone();
    let fitted_model_hash = fitted_package.semantic_hash()?;
    let model = fitted_package.compile()?;
    // Issue #60, Stage 2: see `estimate_parameter_uncertainty`'s identical comment — this
    // recompiled plan needs its own classify-then-bind pass, a provable no-op for every model
    // that reads no covariate.
    let model =
        mantra_engine::covariates::bind_series_backed_covariates(model, &population.declarations)?;
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "estimate_occasion_parameter_uncertainty needs an occasion-level random-effect \
             block; use estimate_parameter_uncertainty for an eta-only fit"
                .into(),
        ));
    }
    // Issue #81 axis 3 phase 8e: defense in depth alongside `OccasionMetricField::new`'s own guard
    // (mirroring this module's existing pattern of re-checking invariants at more than one layer)
    // — phase 8b/8d extended the underlying engine/expected-information machinery to resolve a
    // Subject-/Occasion-level binding correctly; `Group` still needs phase 9's own structure.
    mantra_engine::reject_group_residual_effect_bindings(
        &model,
        "estimate_occasion_parameter_uncertainty",
    )?;
    // Issue #211: this function is always on the occasion-block path once the check above
    // passes — validate its rule's series/tag references against the event document's
    // declarations, mirroring the covariate check above (this recompiled plan bypasses
    // `mantra_cli`'s `compile_checked` chokepoint entirely).
    mantra_engine::occasions::validate_rule_against_declarations(
        &model.occasion_block.as_ref().expect("checked above").rule,
        &population.declarations,
    )?;
    let (field, metric, effective_ridge) =
        regularized_occasion_field_and_metric(&model, population, policy, request)?;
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
            OccasionParameterSummary {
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
    let failures: Vec<_> = fit
        .occasion_population_evaluation
        .subjects
        .iter()
        .filter_map(|outcome| match outcome {
            mantra_engine::occasion_population::OccasionSubjectOutcome::Failed(failure) => {
                Some(failure.clone())
            }
            _ => None,
        })
        .collect();
    let fit_qualification = OccasionFitQualification {
        converged: fit.converged,
        total_subjects: fit.occasion_population_evaluation.total_subjects,
        evaluated_subjects: fit.occasion_population_evaluation.evaluated_subjects,
        failed_subjects: fit.occasion_population_evaluation.failed_subjects,
        non_converged_subjects: fit.non_converged_subjects,
        all_subjects_evaluated: fit.occasion_population_evaluation.evaluated_subjects
            == fit.occasion_population_evaluation.total_subjects,
        no_subject_failures: fit.occasion_population_evaluation.failed_subjects == 0,
        no_non_converged_subjects: fit.non_converged_subjects == 0,
        no_boundary_diagnostics: fit.boundary_diagnostics.is_empty(),
        failures,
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
        && fit_qualification.no_non_converged_subjects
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
            code: "occasion_parameter_uncertainty_unqualified".into(),
            status: Status::Warning,
            message: "occasion-aware parameter uncertainty did not satisfy every enabled fit, \
                      draw, and dOFV qualification condition"
                .into(),
            context: BTreeMap::new(),
        });
    }
    let metric_provenance = field.provenance()?;
    Ok(OccasionParameterUncertaintyReport {
        schema_version: OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA.into(),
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
        provenance: OccasionUncertaintyProvenance {
            provider: request.provider,
            metric: metric_provenance,
            chart: "declared fixed-effect domains; declared residual domains; Omega row-major \
                    log-Cholesky; Pi row-major log-Cholesky"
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
        qualification: OccasionUncertaintyQualification {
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
    use crate::geometric_uncertainty_occasion::OccasionNaturalParameterKind;
    use crate::occasion_fit::tests::{fit_config, iov_plan, synthetic_cohort, START, TRUTH};
    use crate::occasion_fit::{fit_trust_region_occasion_experimental, OccasionInnerTreatment};
    use mantra_model::load_model_package;
    use serde_json::json;

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-7,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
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

    /// Fits an IOV fixture, estimates occasion-aware uncertainty with draws and dOFV enabled, and
    /// checks the report qualifies and the dense omega x pi cross term survived into the reported
    /// metric — the property that distinguishes this from `assemble_occasion_metric`'s own
    /// block-diagonal metric.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn round_trip_estimates_dense_uncertainty_with_draws_and_d_ofv() {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let start = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let policy = policy();
        let fit = fit_trust_region_occasion_experimental(
            &start,
            &population,
            &policy,
            &fit_config(OccasionInnerTreatment::WarmStartWithPredictor),
        )
        .unwrap();
        assert!(fit.converged);
        let package = package_for(&start);
        let request = OccasionParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                count: 200,
                ..UncertaintyDrawRequest::default()
            }),
            d_ofv: Some(DofvQualificationPolicy::default()),
            ..OccasionParameterUncertaintyRequest::default()
        };
        let report =
            estimate_occasion_parameter_uncertainty(&package, &fit, &population, &policy, &request)
                .unwrap();
        assert_eq!(report.status, Status::Ok, "{:?}", report.diagnostics);
        assert!(report.qualification.qualified);
        assert!(report.qualification.d_ofv.as_ref().unwrap().cdf_adequate);

        let omega_index = report
            .parameters
            .iter()
            .position(|descriptor| descriptor.kind == OccasionNaturalParameterKind::OmegaVariance)
            .unwrap();
        let pi_index = report
            .parameters
            .iter()
            .position(|descriptor| descriptor.kind == OccasionNaturalParameterKind::PiVariance)
            .unwrap();
        assert!(
            report.metric.values[omega_index][pi_index].abs() > 0.0,
            "expected a nonzero dense omega x pi cross term in the reported metric"
        );
        assert_eq!(
            report.metric.values[omega_index][pi_index],
            report.metric.values[pi_index][omega_index]
        );

        let coordinate_covariance = report.coordinate_matrix_summary.covariance.unwrap();
        for (i, row) in coordinate_covariance.iter().enumerate() {
            assert!(
                row[i].is_finite() && row[i] > 0.0,
                "diagonal {i} not positive finite"
            );
        }
    }

    /// Issue #81 axis 3 phase 8e: `estimate_occasion_parameter_uncertainty` now supports a
    /// Subject-level residual-effect binding end to end (`OccasionMetricField::new`'s guard was
    /// narrowed in phase 8e, resting on phase 8d's `occasion_expected_information_blocks_cached`
    /// fix) — a real fit-then-estimate-uncertainty round trip, not just a unit-level check.
    #[test]
    fn estimates_uncertainty_for_a_subject_level_residual_effect_binding() {
        use crate::occasion_fit::tests::iov_plan_with_residual_binding;

        let plan = iov_plan_with_residual_binding(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&plan, 8);
        let policy = policy();
        let config = crate::occasion_fit::OccasionFitConfig {
            fit: crate::FitConfig {
                max_iterations: 100,
                ..fit_config(OccasionInnerTreatment::WarmStartWithPredictor).fit
            },
            ..fit_config(OccasionInnerTreatment::WarmStartWithPredictor)
        };
        let fit =
            fit_trust_region_occasion_experimental(&plan, &population, &policy, &config).unwrap();
        assert!(fit.converged, "{:?}", fit.iterations.last());
        let package = package_for(&plan);
        let report = estimate_occasion_parameter_uncertainty(
            &package,
            &fit,
            &population,
            &policy,
            &OccasionParameterUncertaintyRequest::default(),
        )
        .unwrap();
        assert_eq!(report.status, Status::Ok, "{:?}", report.diagnostics);
        let coordinate_covariance = report.coordinate_matrix_summary.covariance.unwrap();
        for (i, row) in coordinate_covariance.iter().enumerate() {
            assert!(
                row[i].is_finite() && row[i] > 0.0,
                "diagonal {i} not positive finite"
            );
        }
    }
}
