//! Occasion-aware (issue #52 Stage 4) parameter-uncertainty reporting — the sibling of
//! `uncertainty.rs` for a model with an occasion-level random-effect block, built on
//! [`crate::geometric_uncertainty_occasion::OccasionMetricField`]. See that module's doc comment
//! for the chart and metric-kind decisions this reuses. Every purely numeric helper this needs
//! (ridge escalation shape aside) is reused verbatim from `uncertainty.rs` via `pub(crate)`
//! visibility, not duplicated — see that module for the covariance/delta-method/draw/dOFV math.

use crate::geometric_uncertainty::ParameterPoint;
use crate::geometric_uncertainty_occasion::{
    OccasionExperimentalMetricKind, OccasionMetricField, OccasionMetricProvenance,
    OccasionNaturalParameterDescriptor,
};
use crate::occasion_fit::OccasionFitResult;
use crate::uncertainty::{
    validate_regularization_and_draws, DofvQualification, DofvQualificationPolicy,
    DrawConstruction, DrawCounts, DrawQualification, MatrixSummary, MetricRegularizationPolicy,
    MetricReport, ParameterChart, ScaleSummary, UncertaintyDraw, UncertaintyDrawRequest,
    UncertaintyProvider,
};
use crate::uncertainty_pipeline::{
    compile_unheld_fit, d_ofv_assessment, draw_approximation, escalate_ridge, matrix_summaries,
    run_uncertainty, sampling_stream, unqualified_diagnostics, RegularizedField, UncertaintyRun,
    COVARIANCE_APPROXIMATION,
};
use mantra_data::SegmentedPopulation;
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{Diagnostic, MantraError, Result, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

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
    /// Absent for a parameter relation's dependent (issue #98), which owns no coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate: Option<ScaleSummary>,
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
    /// What became of the selected metric at the fitted point (issue #106).
    pub metric: crate::metric_spectrum::MetricOutcome,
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
    /// The selected metric at the fitted point before any ridge (issue #106).
    pub metric_spectrum: crate::metric_spectrum::MetricSpectrum,
    pub provenance: OccasionUncertaintyProvenance,
    pub counts: DrawCounts,
    pub draws: Vec<UncertaintyDraw>,
    pub parameter_summaries: Vec<OccasionParameterSummary>,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
    pub draw_coordinate_matrix_summary: Option<MatrixSummary>,
    pub draw_natural_matrix_summary: Option<MatrixSummary>,
    pub qualification: OccasionUncertaintyQualification,
    /// What the objective evaluations behind the draws said of their Laplace blocks (issue
    /// #283). Absent where every mode search converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<mantra_information::BlockEvaluationReport>,
    /// The local Gaussian approximation of the posterior of a fit under a population prior
    /// (issue #202), which then qualifies the report. Absent for every fit without a prior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posterior_local: Option<crate::population_prior::PosteriorLocalReport>,
}

fn regularized_occasion_field_and_metric<'a>(
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    request: &OccasionParameterUncertaintyRequest,
) -> Result<RegularizedField<OccasionMetricField<'a>>> {
    escalate_ridge(
        &request.regularization,
        |_| "occasion-aware expected block-product information".into(),
        |ridge| {
            OccasionMetricField::new(
                model,
                population,
                policy,
                OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                request.finite_difference_step,
                ridge,
            )
        },
    )
}

pub fn estimate_occasion_parameter_uncertainty(
    package: &ModelPackage,
    fit: &OccasionFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &OccasionParameterUncertaintyRequest,
) -> Result<OccasionParameterUncertaintyReport> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        estimate_occasion_parameter_uncertainty_in_region(package, fit, population, policy, request)
    })?
}

/// [`estimate_occasion_parameter_uncertainty`], inside the region it opened.
fn estimate_occasion_parameter_uncertainty_in_region(
    package: &ModelPackage,
    fit: &OccasionFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &OccasionParameterUncertaintyRequest,
) -> Result<OccasionParameterUncertaintyReport> {
    request.validate()?;
    crate::population_prior::posterior::refuse_frequentist_calibration(
        fit.population_prior.is_some(),
        request.draws.is_some(),
        request.d_ofv.is_some(),
        "the structured parameter uncertainty",
    )?;
    let (source_model_hash, fitted_model_hash, model) =
        compile_unheld_fit(package, &fit.model, fit.held.as_ref(), population)?;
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
    let RegularizedField {
        field,
        metric,
        ridge: effective_ridge,
        spectrum,
        unregularized,
        units,
    } = regularized_occasion_field_and_metric(&model, population, policy, request)?;
    let run = run_uncertainty(
        &field,
        &metric,
        request.draws.as_ref(),
        request.d_ofv.as_ref(),
    )?;
    let parameter_summaries = run
        .square_summaries(request.draws.as_ref())
        .into_iter()
        .map(|summary| OccasionParameterSummary {
            descriptor: summary.descriptor,
            coordinate: summary.coordinate,
            natural: summary.natural,
            relative_standard_error_percent: summary.relative_standard_error_percent,
            relative_standard_error_status: summary.relative_standard_error_status,
        })
        .collect();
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
    let fit_qualified = fit_qualification.converged
        && fit_qualification.all_subjects_evaluated
        && fit_qualification.no_subject_failures
        && fit_qualification.no_non_converged_subjects
        && fit_qualification.no_boundary_diagnostics;
    // Issue #202: a prior-informed fit's report is qualified by its posterior's curvature.
    let posterior_local = match fit.population_prior.as_deref() {
        Some(record) => {
            let coordinates = field.coordinates()?;
            let point = crate::read_coordinates(&model)?;
            let layout = point.layout();
            Some(crate::population_prior::posterior::posterior_local(
                crate::population_prior::posterior::PosteriorInputs {
                    record,
                    plan: &model,
                    layout,
                    order: crate::population_prior::VectorOrder::Chart,
                    likelihood: &unregularized,
                    units: &units,
                    coordinates: &coordinates,
                    coordinate_names: run.parameter_names.clone(),
                    natural_names: run.parameter_names.clone(),
                    natural_jacobian: &run.fitted_point.natural_jacobian,
                    regularization: &request.regularization,
                },
            )?)
        }
        None => None,
    };
    let qualified = run.qualified(
        fit_qualified,
        posterior_local
            .as_ref()
            .map_or(spectrum.outcome, |posterior| {
                posterior.metric_spectrum.outcome
            }),
    );
    let diagnostics = unqualified_diagnostics(
        qualified,
        "occasion_parameter_uncertainty_unqualified",
        "occasion-aware parameter uncertainty did not satisfy every enabled fit, draw, and dOFV qualification condition",
        &spectrum,
        run.block_evaluations.as_ref(),
    );
    let metric_provenance = field.provenance()?;
    let UncertaintyRun {
        fitted_point,
        parameters,
        parameter_names,
        coordinate_covariance,
        natural_covariance,
        draws,
        counts,
        draw_qualification,
        d_ofv,
        block_evaluations,
        ..
    } = run;
    let mut matrices = matrix_summaries(
        parameter_names.clone(),
        parameter_names,
        coordinate_covariance,
        natural_covariance,
        &draws,
        request.draws.is_some(),
    );
    if posterior_local.is_some() {
        for summary in [&mut matrices.coordinate, &mut matrices.natural] {
            summary.method = format!(
                "{}: {}",
                crate::population_prior::LIKELIHOOD_METRIC_AT_POPULATION_PRIOR_MODE,
                summary.method
            );
        }
    }
    Ok(OccasionParameterUncertaintyReport {
        schema_version: OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA.into(),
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
        provenance: OccasionUncertaintyProvenance {
            provider: request.provider,
            metric: metric_provenance,
            chart: "declared fixed-effect domains; declared residual domains; Omega row-major \
                    log-Cholesky; Pi row-major log-Cholesky"
                .into(),
            covariance_approximation: COVARIANCE_APPROXIMATION.into(),
            draw_construction: request.draws.as_ref().map(|draws| draws.construction),
            draw_approximation: draw_approximation(request.draws.as_ref()),
            sampling_stream: sampling_stream(request.draws.as_ref()),
            d_ofv_assessment: d_ofv_assessment(request.d_ofv.is_some()),
            effective_relative_ridge: effective_ridge,
        },
        counts,
        draws: draws.draws,
        parameter_summaries,
        coordinate_matrix_summary: matrices.coordinate,
        natural_matrix_summary: matrices.natural,
        draw_coordinate_matrix_summary: matrices.draw_coordinate,
        draw_natural_matrix_summary: matrices.draw_natural,
        qualification: OccasionUncertaintyQualification {
            qualified,
            fit: fit_qualification,
            metric: spectrum.outcome,
            draws: draw_qualification,
            d_ofv,
        },
        metric_spectrum: spectrum,
        block_evaluations,
        posterior_local,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometric_uncertainty_occasion::OccasionNaturalParameterKind;
    use crate::occasion_fit::tests::{fit_config, iov_plan, synthetic_cohort, START, TRUTH};
    use crate::occasion_fit::{fit_trust_region_occasion, OccasionInnerTreatment};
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
        let fit = fit_trust_region_occasion(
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
        let fit = fit_trust_region_occasion(&plan, &population, &policy, &config).unwrap();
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
