//! Multi-tier group-hub (issue #81 axis 1 item D1) parameter-uncertainty reporting — the sibling
//! of `group_uncertainty.rs` for a `group_chain` forming a single tree of any depth/branching,
//! built on [`crate::geometric_uncertainty_group_chain::GroupChainMetricField`]. See that module's
//! doc comment: items A/B and `ConnectionAware` draws are ported from the single-tier module.
//! Every purely numeric helper this needs is reused verbatim from `uncertainty.rs`, not duplicated.

use crate::geometric_uncertainty::ParameterPoint;
use crate::geometric_uncertainty_group_chain::{
    GroupChainExperimentalMetricKind, GroupChainMetricField, GroupChainMetricProvenance,
    GroupChainNaturalParameterDescriptor,
};
use crate::group_chain_fit::GroupChainFitResult;
use crate::observation_limits::{expected_information_limits, LimitMetric};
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
    /// The lower limits of quantification the records were reported under (issue #51): the metric
    /// is then the expected information of the reported records. Absent, a report over censored
    /// records names them and is not qualified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_limits: Option<crate::observation_limits::ObservationLimitsRequest>,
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
            observation_limits: None,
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
pub struct GroupChainParameterSummary {
    pub descriptor: GroupChainNaturalParameterDescriptor,
    /// Absent for a parameter relation's dependent (issue #98), which owns no coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate: Option<ScaleSummary>,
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
    /// What became of the selected metric at the fitted point (issue #106).
    pub metric: crate::metric_spectrum::MetricOutcome,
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
    /// The selected metric at the fitted point before any ridge (issue #106).
    pub metric_spectrum: crate::metric_spectrum::MetricSpectrum,
    pub provenance: GroupChainUncertaintyProvenance,
    pub counts: DrawCounts,
    pub draws: Vec<UncertaintyDraw>,
    pub parameter_summaries: Vec<GroupChainParameterSummary>,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
    pub draw_coordinate_matrix_summary: Option<MatrixSummary>,
    pub draw_natural_matrix_summary: Option<MatrixSummary>,
    pub qualification: GroupChainUncertaintyQualification,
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

fn regularized_group_chain_field_and_metric<'a>(
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    request: &GroupChainParameterUncertaintyRequest,
    limits: Option<&'a LimitMetric>,
) -> Result<RegularizedField<GroupChainMetricField<'a>>> {
    escalate_ridge(
        &request.regularization,
        |_| "group-chain expected block-product information".into(),
        |ridge| {
            GroupChainMetricField::new(
            model,
            population,
            policy,
            GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            request.finite_difference_step,
            request.logdet_finite_difference_step,
            ridge,
        )
            .map(|field| field.with_limits(limits))
        },
    )
}

pub fn estimate_group_chain_parameter_uncertainty(
    package: &ModelPackage,
    fit: &GroupChainFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GroupChainParameterUncertaintyRequest,
) -> Result<GroupChainParameterUncertaintyReport> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        estimate_group_chain_parameter_uncertainty_in_region(
            package, fit, population, policy, request,
        )
    })?
}

/// [`estimate_group_chain_parameter_uncertainty`], inside the region it opened.
fn estimate_group_chain_parameter_uncertainty_in_region(
    package: &ModelPackage,
    fit: &GroupChainFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GroupChainParameterUncertaintyRequest,
) -> Result<GroupChainParameterUncertaintyReport> {
    request.validate()?;
    crate::group_lasso::refuse_penalized_record(
        fit.group_lasso.as_deref(),
        "estimate_group_chain_parameter_uncertainty",
    )?;
    crate::population_prior::posterior::refuse_frequentist_calibration(
        fit.population_prior.is_some(),
        request.draws.is_some(),
        request.d_ofv.is_some(),
        "the structured parameter uncertainty",
    )?;
    let (source_model_hash, fitted_model_hash, model) =
        compile_unheld_fit(package, &fit.model, fit.held.as_ref(), population)?;
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "estimate_group_chain_parameter_uncertainty needs a group-level random-effect \
             block; use estimate_parameter_uncertainty for an eta-only fit"
                .into(),
        ));
    }
    // Issue #81 axis 3 phase 9e: no guard needed any more, mirroring `GroupChainMetricField::new`'s
    // identical phase 9e change.
    let limits = LimitMetric::of(request.observation_limits.as_ref(), &model, population)?;
    let RegularizedField {
        field,
        metric,
        ridge: effective_ridge,
        spectrum,
        unregularized,
        units,
    } = regularized_group_chain_field_and_metric(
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
        .map(|summary| GroupChainParameterSummary {
            descriptor: summary.descriptor,
            coordinate: summary.coordinate,
            natural: summary.natural,
            relative_standard_error_percent: summary.relative_standard_error_percent,
            relative_standard_error_status: summary.relative_standard_error_status,
        })
        .collect();
    let non_converged_units = fit.unit_closures.iter().filter(|c| !c.converged).count();
    let fit_qualification = GroupChainFitQualification {
        converged: fit.converged,
        total_units: fit.unit_count,
        non_converged_units,
        no_non_converged_units: non_converged_units == 0,
        no_boundary_diagnostics: fit.boundary_diagnostics.is_empty(),
        boundary_diagnostics: fit.boundary_diagnostics.clone(),
    };
    let fit_qualified = fit_qualification.converged
        && fit_qualification.no_non_converged_units
        && fit_qualification.no_boundary_diagnostics;
    // Issue #202: a prior-informed fit's report is qualified by its posterior's curvature.
    let mut posterior_local = match fit.population_prior.as_deref() {
        Some(record) => {
            let coordinates = field.coordinates()?;
            let layout = &crate::geometric_uncertainty_group_chain::group_chain_layout(&model)?;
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
        "group_chain_parameter_uncertainty_unqualified",
        "group-chain parameter uncertainty did not satisfy every enabled fit, draw, and dOFV qualification condition",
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
            log_determinant: Some(metric.log_determinant()),
        },
        provenance: GroupChainUncertaintyProvenance {
            provider: request.provider,
            metric: metric_provenance,
            chart: "declared fixed-effect domains; declared residual domains; Omega row-major \
                    log-Cholesky; one Sigma_tier row-major log-Cholesky block per declared tier"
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
        qualification: GroupChainUncertaintyQualification {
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
