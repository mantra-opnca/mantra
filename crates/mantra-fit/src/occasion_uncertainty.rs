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
use crate::observation_limits::{expected_information_limits, LimitMetric};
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
    /// The lower limits of quantification the records were reported under (issue #51): the metric
    /// is then the expected information of the reported records. Absent, a report over censored
    /// records names them and is not qualified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_limits: Option<crate::observation_limits::ObservationLimitsRequest>,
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
            observation_limits: None,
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
        if let Some(limits) = &self.observation_limits {
            limits.validate(self.draws.as_ref())?;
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
    /// What the expected information under declared limits was estimated from (issue #51); absent
    /// where the request declares none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_limits: Option<crate::observation_limits::ObservationLimitsReport>,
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
    limits: Option<&'a LimitMetric>,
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
            .map(|field| field.with_limits(limits))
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
    crate::group_lasso::refuse_penalized_record(
        fit.group_lasso.as_deref(),
        "estimate_occasion_parameter_uncertainty",
    )?;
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
        model
            .occasion_block
            .as_ref()
            .expect("checked above")
            .observed_rule("the occasion-aware parameter uncertainty")?,
        &population.declarations,
    )?;
    let limits = LimitMetric::of(request.observation_limits.as_ref(), &model, population)?;
    let RegularizedField {
        field,
        metric,
        ridge: effective_ridge,
        spectrum,
        unregularized,
        units,
    } = regularized_occasion_field_and_metric(
        &model,
        population,
        policy,
        request,
        limits.as_ref(),
    )?;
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
    let fit_qualification = occasion_fit_qualification(fit);
    let fit_qualified = fit_qualification.converged
        && fit_qualification.all_subjects_evaluated
        && fit_qualification.no_subject_failures
        && fit_qualification.no_non_converged_subjects
        && fit_qualification.no_boundary_diagnostics;
    // Issue #202: a prior-informed fit's report is qualified by its posterior's curvature.
    let mut posterior_local = match fit.population_prior.as_deref() {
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
                    coordinate_names: field.parameter_names(),
                    natural_names: run.parameter_names.clone(),
                    natural_jacobian: &run.fitted_point.natural_jacobian,
                    regularization: &request.regularization,
                    conditional_held: &[],
                    subjects: population.subjects.len(),
                },
            )?)
        }
        None => None,
    };
    let (observation_limits, censored) =
        expected_information_limits(limits.as_ref(), &model, population, policy)?;
    let qualified = run.qualified(
        fit_qualified && censored.is_none(),
        posterior_local
            .as_ref()
            .map_or(spectrum.outcome, |posterior| {
                posterior.metric_spectrum.outcome
            }),
    );
    let mut diagnostics = unqualified_diagnostics(
        qualified,
        "occasion_parameter_uncertainty_unqualified",
        "occasion-aware parameter uncertainty did not satisfy every enabled fit, draw, and dOFV qualification condition",
        &spectrum,
        run.block_evaluations.as_ref(),
    );
    diagnostics.extend(censored);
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
    // One name per free coordinate, one per natural entry (issue #325: a held entry has a natural
    // name and no coordinate).
    let mut matrices = matrix_summaries(
        field.parameter_names(),
        parameter_names,
        coordinate_covariance,
        natural_covariance,
        &draws,
        request.draws.is_some(),
    );
    crate::population_prior::posterior::name_likelihood_block(
        &mut posterior_local,
        &mut matrices.coordinate,
        &mut matrices.natural,
    );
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
            log_determinant: Some(metric.log_determinant()),
        },
        provenance: OccasionUncertaintyProvenance {
            provider: request.provider,
            metric: metric_provenance,
            chart: format!(
                "declared fixed-effect domains; declared residual domains; Omega row-major \
                 log-Cholesky; Pi row-major log-Cholesky{}",
                if model.period_block.is_some() {
                    "; Rho row-major log-Cholesky"
                } else {
                    ""
                }
            ),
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
        observation_limits,
        posterior_local,
    })
}

/// What an occasion fit says of its own qualification for an uncertainty report (shared by the
/// geometric provider and SIR, issue #237).
pub(crate) fn occasion_fit_qualification(fit: &OccasionFitResult) -> OccasionFitQualification {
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
    OccasionFitQualification {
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
    }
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

        // Issue #53: the same fit read over one record known only to lie below its value. The
        // metric weights it as a reported value, so the report says so and is not qualified.
        let mut censored = population.clone();
        let record = censored
            .subjects
            .iter_mut()
            .flat_map(|subject| &mut subject.events)
            .find(|record| matches!(record.event, mantra_data::EventKind::Observation { .. }))
            .unwrap();
        if let mantra_data::EventKind::Observation { value } = record.event {
            record.event = mantra_data::EventKind::left_censored(value);
        }
        let unqualified = estimate_occasion_parameter_uncertainty(
            &package,
            &fit,
            &censored,
            &policy,
            &OccasionParameterUncertaintyRequest::default(),
        )
        .unwrap();
        assert!(!unqualified.qualification.qualified);
        assert!(unqualified
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "censored_records_counted_as_reported"));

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

    /// The occasion field's metric, natural entries and descriptors over a plan with one parameter or
    /// group held (issue #325), against the same field over the plan with nothing held, at one
    /// point: the held coordinate leaves the metric (its principal sub-matrix, since the held
    /// numbers are an index exclusion), the natural entries are unchanged, the held entry's row is
    /// all zero and every other row is the free field's with the held column dropped, and the
    /// descriptors tag the held entry alone. A layout that still counted the held coordinate, or
    /// aligned a natural row to a coordinate by position, fails one of these.
    #[test]
    fn a_held_occasion_field_is_the_free_one_without_the_held_coordinate() {
        use crate::geometric_uncertainty::ParameterDerivation;
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let policy = policy();
        let plan = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let kind =
            OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms;
        let step = occasion_default_finite_difference_step();
        let free = OccasionMetricField::new(&plan, &population, &policy, kind, step, 0.0).unwrap();
        let free_names = free.parameter_names();
        let free_coordinates = free.coordinates().unwrap();
        let (free_metric, _) = free.unregularized_metric_at(&free_coordinates).unwrap();
        let free_point = free.parameter_point_at(&free_coordinates).unwrap();
        let id = |name: &str| SemanticId(name.into());
        let cases = [
            (HeldTarget::Parameter { id: id("V") }, "V", "V"),
            (
                HeldTarget::Parameter {
                    id: id("SIGMA_ADD"),
                },
                "SIGMA_ADD",
                "SIGMA_ADD",
            ),
            (
                HeldTarget::RandomEffectGroup {
                    block: id("IIV"),
                    effects: vec![id("ETA_CL")],
                },
                "omega_variance[ETA_CL]",
                "omega_variance[ETA_CL]",
            ),
            (
                HeldTarget::RandomEffectGroup {
                    block: id("IOV"),
                    effects: vec![id("KAPPA_CL")],
                },
                "pi_variance[KAPPA_CL]",
                "pi_variance[KAPPA_CL]",
            ),
        ];
        for (target, coordinate_name, natural_name) in cases {
            let request = HeldParameterRequest::new(vec![target]);
            let held_plan = plan
                .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
                .unwrap();
            let held = OccasionMetricField::new(&held_plan, &population, &policy, kind, step, 0.0)
                .unwrap();
            let dropped = free_names
                .iter()
                .position(|name| name == coordinate_name)
                .unwrap();
            let kept: Vec<usize> = (0..free_names.len()).filter(|c| *c != dropped).collect();
            let label = format!("holding {coordinate_name}");
            let names = held.parameter_names();
            assert_eq!(
                names,
                kept.iter()
                    .map(|c| free_names[*c].clone())
                    .collect::<Vec<_>>(),
                "{label}: the coordinate names"
            );
            let coordinates = held.coordinates().unwrap();
            assert_eq!(
                coordinates,
                kept.iter()
                    .map(|c| free_coordinates[*c])
                    .collect::<Vec<_>>(),
                "{label}: the coordinates"
            );
            let (metric, _) = held.unregularized_metric_at(&coordinates).unwrap();
            for (a, &ca) in kept.iter().enumerate() {
                for (b, &cb) in kept.iter().enumerate() {
                    let want = free_metric[ca][cb];
                    assert!(
                        (metric[a][b] - want).abs() <= 1e-9 * (1.0 + want.abs()),
                        "{label}: metric ({a}, {b}): {} against {want}",
                        metric[a][b]
                    );
                }
            }
            let point = held.parameter_point_at(&coordinates).unwrap();
            // The held number is the plan's own to the bit; the free ones went round a chart.
            assert_eq!(point.natural_values.len(), free_point.natural_values.len());
            for (a, b) in point.natural_values.iter().zip(&free_point.natural_values) {
                assert!(
                    (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                    "{label}: {a} vs {b}"
                );
            }
            let descriptors = held.natural_parameter_descriptors().unwrap();
            let held_row = descriptors
                .iter()
                .position(|descriptor| descriptor.parameter == natural_name)
                .unwrap();
            for (row, descriptor) in descriptors.iter().enumerate() {
                match (&descriptor.derivation, row == held_row) {
                    (Some(ParameterDerivation::HeldFixed { declared_value }), true) => {
                        assert_eq!(*declared_value, point.natural_values[row], "{label}");
                    }
                    (None, false) => {}
                    other => panic!("{label}: row {row} ({}): {other:?}", descriptor.parameter),
                }
                for (a, &ca) in kept.iter().enumerate() {
                    let want = if row == held_row {
                        0.0
                    } else {
                        free_point.natural_jacobian[row][ca]
                    };
                    assert_eq!(
                        point.natural_jacobian[row][a], want,
                        "{label}: ({row}, {a})"
                    );
                }
            }
            // The natural vector names the coordinates it came from, held entries corrected.
            let back = held
                .coordinates_from_natural_values(&point.natural_values)
                .unwrap();
            for (a, b) in back.iter().zip(&coordinates) {
                assert!(
                    (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                    "{label}: {a} vs {b}"
                );
            }
        }
    }

    /// Issue #325: the occasion fit's parameter-uncertainty report of a fit holding a parameter and
    /// a Pi group. A held entry reports its declared number and no standard error, the free ones
    /// report theirs, and what is free is no more uncertain than in the all-free report (fixing a
    /// number can only remove uncertainty, never add it).
    #[test]
    fn a_held_occasion_fit_reports_no_standard_error_on_what_it_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let policy = policy();
        let config = fit_config(OccasionInnerTreatment::WarmStart);
        let free_start = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let free_fit = fit_trust_region_occasion(&free_start, &population, &policy, &config)
            .expect("the all-free control fits");
        let request = OccasionParameterUncertaintyRequest::default();
        let free_report = estimate_occasion_parameter_uncertainty(
            &package_for(&free_start),
            &free_fit,
            &population,
            &policy,
            &request,
        )
        .unwrap();
        // Draws and the dOFV check run on the free coordinates too: a draw never moves a held number.
        let draws_request = OccasionParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                count: 40,
                ..UncertaintyDrawRequest::default()
            }),
            d_ofv: Some(DofvQualificationPolicy::default()),
            ..OccasionParameterUncertaintyRequest::default()
        };
        let held_request = HeldParameterRequest::new(vec![
            HeldTarget::Parameter {
                id: SemanticId("V".into()),
            },
            HeldTarget::RandomEffectGroup {
                block: SemanticId("IOV".into()),
                effects: vec![SemanticId("KAPPA_CL".into())],
            },
        ]);
        let start = iov_plan(START.0, 20.0, START.2, 0.04, START.4);
        let held_plan = start
            .with_held_parameters(&resolve_held_parameters(&start.model, &held_request).unwrap())
            .unwrap();
        let fit = fit_trust_region_occasion(&held_plan, &population, &policy, &config)
            .expect("the held occasion fit");
        let report = estimate_occasion_parameter_uncertainty(
            &package_for(&start),
            &fit,
            &population,
            &policy,
            &request,
        )
        .expect("the report of a held occasion fit");
        let with_draws = estimate_occasion_parameter_uncertainty(
            &package_for(&start),
            &fit,
            &population,
            &policy,
            &draws_request,
        )
        .expect("draws and the dOFV check on a held occasion fit");
        assert!(!with_draws.draws.is_empty());
        for draw in &with_draws.draws {
            if let Some(point) = draw.natural_values.as_ref() {
                let v = report
                    .parameter_summaries
                    .iter()
                    .position(|p| p.descriptor.parameter == "V")
                    .unwrap();
                assert_eq!(point[v], 20.0, "a draw moved the held V");
            }
        }
        assert_eq!(
            report.parameter_summaries.len(),
            free_report.parameter_summaries.len()
        );
        for (held, free) in report
            .parameter_summaries
            .iter()
            .zip(&free_report.parameter_summaries)
        {
            let name = &held.descriptor.parameter;
            if name == "V" || name == "pi_variance[KAPPA_CL]" {
                assert!(
                    matches!(
                        held.descriptor.derivation,
                        Some(crate::geometric_uncertainty::ParameterDerivation::HeldFixed { .. })
                    ),
                    "{name}"
                );
                assert!(held.natural.standard_deviation.is_none(), "{name}");
                assert!(held.coordinate.is_none(), "{name}");
            } else {
                let held_sd = held.natural.standard_deviation.expect(name);
                let free_sd = free.natural.standard_deviation.expect(name);
                assert!(held_sd > 0.0 && held_sd.is_finite(), "{name}");
                // Different optima by an optimizer tolerance: a small allowance.
                assert!(
                    held_sd <= free_sd * 1.05,
                    "{name}: {held_sd} against {free_sd}"
                );
            }
        }
        let coordinates = report
            .coordinate_matrix_summary
            .covariance
            .as_ref()
            .unwrap();
        assert_eq!(coordinates.len(), report.metric.values.len());
        assert_eq!(
            coordinates.len(),
            report.parameter_summaries.len() - 2,
            "two held entries own no coordinate"
        );
    }

    /// A held interior covariance cell and a held correlation on the occasion field (issue #325):
    /// the natural entries' Jacobian over the free coordinates against central differences of the
    /// natural entries the recompiled plan reads at perturbed coordinates (every entry, the
    /// dependent factor entry's chain included), and the cell tagged as the single-level report
    /// tags it.
    #[test]
    fn a_held_occasion_cell_has_the_natural_jacobian_of_its_chart() {
        let package = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap()
        .package;
        assert_held_cell_jacobian(
            &package,
            "IIV",
            ["ETA_CL", "ETA_V"],
            "omega_covariance[ETA_V,ETA_CL]",
        );
    }

    /// The same on Pi (issue #325): the occasion level's two effects, `KAPPA_CL` and `KAPPA_V`,
    /// each reaching its individual parameter, their covariance held, or their correlation.
    #[test]
    fn a_held_pi_cell_has_the_natural_jacobian_of_its_chart() {
        let mut value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap();
        let model = &mut value["scientific_model"];
        model["random_effects"][1]["effects"] = serde_json::json!(["KAPPA_CL", "KAPPA_V"]);
        model["random_effects"][1]["covariance"] =
            serde_json::json!([[0.04, 0.012], [0.012, 0.03]]);
        model["individual_parameters"][1]["expression"] = serde_json::json!({
            "op": "multiply", "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "add", "args": [
                    {"op": "random_effect", "id": "ETA_V"},
                    {"op": "random_effect", "id": "KAPPA_V"}]}}]
        });
        let package = load_model_package(&serde_json::to_vec(&value).unwrap())
            .unwrap()
            .package;
        assert_held_cell_jacobian(
            &package,
            "IOV",
            ["KAPPA_CL", "KAPPA_V"],
            "pi_covariance[KAPPA_V,KAPPA_CL]",
        );
    }

    fn assert_held_cell_jacobian(
        package: &ModelPackage,
        block_id: &str,
        pair: [&str; 2],
        cell_parameter: &str,
    ) {
        use crate::geometric_uncertainty::ParameterDerivation;
        use mantra_model::held::{HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let package = package.clone();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        let policy = policy();
        let kind =
            OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms;
        let id = |name: &str| SemanticId(name.into());
        for correlation in [false, true] {
            let effects = [id(pair[0]), id(pair[1])];
            let block = id(block_id);
            let request = HeldParameterRequest::new(vec![if correlation {
                HeldTarget::CorrelationCell { block, effects }
            } else {
                HeldTarget::CovarianceCell { block, effects }
            }]);
            let plan = crate::uncertainty::compile_with_held(&package, Some(&request), &population)
                .unwrap();
            let field = OccasionMetricField::new(
                &plan,
                &population,
                &policy,
                kind,
                occasion_default_finite_difference_step(),
                0.0,
            )
            .unwrap();
            let label = if correlation {
                "held correlation"
            } else {
                "held cell"
            };
            let coordinates = field.coordinates().unwrap();
            // The cell's own coordinate is gone: five of the six Omega cells, three effects.
            let free_plan = compile_unheld(&package, &population);
            let free = OccasionMetricField::new(
                &free_plan,
                &population,
                &policy,
                kind,
                occasion_default_finite_difference_step(),
                0.0,
            )
            .unwrap();
            assert_eq!(
                coordinates.len(),
                free.coordinates().unwrap().len() - 1,
                "{label}"
            );
            let point = field.parameter_point_at(&coordinates).unwrap();
            let natural = |at: &[f64]| field.parameter_point_at(at).unwrap().natural_values;
            let h = 1e-6;
            for c in 0..coordinates.len() {
                let (mut up, mut down) = (coordinates.clone(), coordinates.clone());
                up[c] += h;
                down[c] -= h;
                let (up, down) = (natural(&up), natural(&down));
                for row in 0..up.len() {
                    let fd = (up[row] - down[row]) / (2.0 * h);
                    let exact = point.natural_jacobian[row][c];
                    assert!(
                        (fd - exact).abs() <= 1e-6 * (1.0 + exact.abs()),
                        "{label}: d natural[{row}] / d coordinate {c}: {fd} against {exact}"
                    );
                }
            }
            let descriptors = field.natural_parameter_descriptors().unwrap();
            let cell = descriptors
                .iter()
                .find(|d| d.parameter == cell_parameter)
                .unwrap();
            match (&cell.derivation, correlation) {
                (Some(ParameterDerivation::HeldCorrelation { .. }), true)
                | (Some(ParameterDerivation::HeldFixed { .. }), false) => {}
                other => panic!("{label}: the held cell is tagged {other:?}"),
            }
            assert_eq!(
                descriptors
                    .iter()
                    .filter(|d| d.derivation.is_some())
                    .count(),
                1,
                "{label}: only the cell is tagged"
            );
        }
    }

    fn compile_unheld(
        package: &ModelPackage,
        population: &mantra_data::SegmentedPopulation,
    ) -> ExecutableModelPlan {
        crate::uncertainty::compile_with_held(package, None, population).unwrap()
    }
}
