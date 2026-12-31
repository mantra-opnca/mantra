//! Group + occasion/period (issue #81 axis 1 item C, phase C-xi) parameter-uncertainty
//! reporting — the sibling of `group_uncertainty.rs` built on
//! [`crate::geometric_uncertainty_group_occasion::GroupOccasionMetricField`] instead of
//! `GroupMetricField`. See that module's doc comment for the chart and metric-kind decisions this
//! reuses. Every purely numeric helper this needs is reused verbatim from `uncertainty.rs` via
//! `pub(crate)` visibility, not duplicated — see that module for the covariance/delta-method/draw/
//! dOFV math.

use crate::geometric_uncertainty::ParameterPoint;
use crate::geometric_uncertainty_group_occasion::{
    GroupOccasionExperimentalMetricKind, GroupOccasionMetricField, GroupOccasionMetricProvenance,
    GroupOccasionNaturalParameterDescriptor,
};
use crate::group_occasion_fit::GroupOccasionFitResult;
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
    /// The lower limits of quantification the records were reported under (issue #51): the metric
    /// is then the expected information of the reported records. Absent, a report over censored
    /// records names them and is not qualified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_limits: Option<crate::observation_limits::ObservationLimitsRequest>,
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
            observation_limits: None,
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
pub struct GroupOccasionParameterSummary {
    pub descriptor: GroupOccasionNaturalParameterDescriptor,
    /// Absent for a parameter relation's dependent (issue #98), which owns no coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate: Option<ScaleSummary>,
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
    /// What became of the selected metric at the fitted point (issue #106).
    pub metric: crate::metric_spectrum::MetricOutcome,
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
    /// The selected metric at the fitted point before any ridge (issue #106).
    pub metric_spectrum: crate::metric_spectrum::MetricSpectrum,
    pub provenance: GroupOccasionUncertaintyProvenance,
    pub counts: DrawCounts,
    pub draws: Vec<UncertaintyDraw>,
    pub parameter_summaries: Vec<GroupOccasionParameterSummary>,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
    pub draw_coordinate_matrix_summary: Option<MatrixSummary>,
    pub draw_natural_matrix_summary: Option<MatrixSummary>,
    pub qualification: GroupOccasionUncertaintyQualification,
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

fn regularized_group_occasion_field_and_metric<'a>(
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    request: &GroupOccasionParameterUncertaintyRequest,
    limits: Option<&'a LimitMetric>,
) -> Result<RegularizedField<GroupOccasionMetricField<'a>>> {
    escalate_ridge(
        &request.regularization,
        |_| "group-occasion expected block-product information".into(),
        |ridge| {
            GroupOccasionMetricField::new(
        model,
        population,
        policy,
        GroupOccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
        request.finite_difference_step,
        request.logdet_finite_difference_step,
        ridge,
        )
            .map(|field| field.with_limits(limits))
        },
    )
}

pub fn estimate_group_occasion_parameter_uncertainty(
    package: &ModelPackage,
    fit: &GroupOccasionFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GroupOccasionParameterUncertaintyRequest,
) -> Result<GroupOccasionParameterUncertaintyReport> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        estimate_group_occasion_parameter_uncertainty_in_region(
            package, fit, population, policy, request,
        )
    })?
}

/// [`estimate_group_occasion_parameter_uncertainty`], inside the region it opened.
fn estimate_group_occasion_parameter_uncertainty_in_region(
    package: &ModelPackage,
    fit: &GroupOccasionFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GroupOccasionParameterUncertaintyRequest,
) -> Result<GroupOccasionParameterUncertaintyReport> {
    request.validate()?;
    crate::group_lasso::refuse_penalized_record(
        fit.group_lasso.as_deref(),
        "estimate_group_occasion_parameter_uncertainty",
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
    let limits = LimitMetric::of(request.observation_limits.as_ref(), &model, population)?;
    let RegularizedField {
        field,
        metric,
        ridge: effective_ridge,
        spectrum,
        unregularized,
        units,
    } = regularized_group_occasion_field_and_metric(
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
        .map(|summary| GroupOccasionParameterSummary {
            descriptor: summary.descriptor,
            coordinate: summary.coordinate,
            natural: summary.natural,
            relative_standard_error_percent: summary.relative_standard_error_percent,
            relative_standard_error_status: summary.relative_standard_error_status,
        })
        .collect();
    let non_converged_groups = fit.group_closures.iter().filter(|c| !c.converged).count();
    let fit_qualification = GroupOccasionFitQualification {
        converged: fit.converged,
        total_groups: fit.group_count,
        non_converged_groups,
        no_non_converged_groups: non_converged_groups == 0,
        no_boundary_diagnostics: fit.boundary_diagnostics.is_empty(),
        boundary_diagnostics: fit.boundary_diagnostics.clone(),
    };
    let fit_qualified = fit_qualification.converged
        && fit_qualification.no_non_converged_groups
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
        "group_occasion_parameter_uncertainty_unqualified",
        "group+occasion parameter uncertainty did not satisfy every enabled fit, draw, and dOFV qualification condition",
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
    Ok(GroupOccasionParameterUncertaintyReport {
        schema_version: GROUP_OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA.into(),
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
        provenance: GroupOccasionUncertaintyProvenance {
            provider: request.provider,
            metric: metric_provenance,
            chart: "declared fixed-effect domains; declared residual domains; Omega/Pi/Rho/\
                    Sigma_group row-major log-Cholesky"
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
        qualification: GroupOccasionUncertaintyQualification {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometric_uncertainty_group_occasion::GroupOccasionNaturalParameterKind;
    use crate::group_occasion_fit::{fit_trust_region_group_occasion, GroupOccasionFitConfig};
    use crate::FitConfig;
    use mantra_data::{
        CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
        EventRecord, MissingnessDeclaration, SegmentedPopulation, SubjectEvents,
    };
    use mantra_model::load_model_package;
    use mantra_types::math;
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
            (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
        }
    }

    fn one_compartment_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
        (dose / v) * math::exp(-(cl / v) * t)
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
            record_values: Default::default(),
            nominal_time: None,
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
            record_values: Default::default(),
            nominal_time: None,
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
            record_values: Default::default(),
            nominal_time: None,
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
                let cl_1 = TRUE_CL * math::exp(eta_i + kappa_occ_1 + kappa_g);
                let cl_2 = TRUE_CL * math::exp(eta_i + kappa_occ_2 + kappa_g);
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
    /// enabled, and checks that the fit, the metric and the draws qualify while the dOFV test
    /// does not, and that a dense cross term (Omega x Sigma_group) survived into the reported
    /// metric (after
    /// `group_uncertainty::tests::round_trip_estimates_dense_uncertainty_with_draws_and_d_ofv`).
    ///
    /// The dOFV test fails here because the objective is not quadratic over a draw's reach, and
    /// that is a correct outcome. With the marginal fixed block (issue #330), the metric matches
    /// the objective's Hessian at the fit: every diagonal within 2% and every correlation within
    /// 0.05. CL and V are quadratic to three digits out to two standard deviations. The variance
    /// coordinates of these 8 groups are not: `2 dOFV / k^2` along Omega's coordinate is 0.24 at
    /// -2 SD and 2.75 at +2 SD (Pi's 0.54 and 1.59), so the draws overshoot chi-square.
    /// The conditional fixed block used before #330 made CL and V far too precise, which held
    /// their two degrees of freedom below chi-square and let this report qualify.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn round_trip_estimates_dense_uncertainty_with_draws_and_d_ofv() {
        let (model, population) = fixture();
        let policy = policy();
        let fit = fit_trust_region_group_occasion(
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
                // Each draw calls the full population closure
                // (`GroupOccasionMetricField::laplace_nll_at`). With 200 draws the dOFV excess
                // (0.16) is clear of the one-sided allowance (0.11); with 40 it was 0.25 against
                // 0.24.
                count: 200,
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
        let qualification = &report.qualification;
        assert!(qualification.fit.converged && qualification.fit.no_non_converged_groups);
        assert!(qualification.fit.no_boundary_diagnostics);
        assert_eq!(
            qualification.metric,
            crate::metric_spectrum::MetricOutcome::PositiveDefinite
        );
        assert!(
            qualification
                .draws
                .as_ref()
                .unwrap()
                .failure_fraction_adequate
        );
        let d_ofv = qualification.d_ofv.as_ref().unwrap();
        assert_eq!(d_ofv.evaluated_draws, 200);
        assert_eq!(
            (d_ofv.below_fitted_objective, d_ofv.unconverged_draws),
            (0, 0)
        );
        let excess = d_ofv.maximum_chi_square_cdf_excess_over_empirical.unwrap();
        let allowance = d_ofv.one_sided_dkw_allowance.unwrap();
        assert!(
            !d_ofv.cdf_adequate && excess > allowance,
            "the dOFV test was expected to find the draws above chi-square: excess {excess}, \
             allowance {allowance}"
        );
        assert!(!qualification.qualified);
        assert_eq!(report.status, Status::Warning);
        assert!(report
            .diagnostics
            .iter()
            .any(|d| d.code == "group_occasion_parameter_uncertainty_unqualified"));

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
        let mut model = perturbed_start_plan().model.clone();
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
        let fit = fit_trust_region_group_occasion(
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

    /// The group+occasion field's metric, natural entries and descriptors over a plan with one
    /// parameter or group held (issue #325), against the same field over the plan with nothing
    /// held, at one point: the held coordinate leaves the metric (its principal sub-matrix, since
    /// the held numbers are an index exclusion), the natural entries are unchanged, the held
    /// entry's row is all zero and every other row is the free field's with the held column
    /// dropped, and the descriptors tag the held entry alone.
    #[test]
    fn a_held_group_occasion_field_is_the_free_one_without_the_held_coordinate() {
        use crate::geometric_uncertainty::ParameterDerivation;
        use crate::geometric_uncertainty_group_occasion::{
            GroupOccasionExperimentalMetricKind, GroupOccasionMetricField,
        };
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let (plan, population) = fixture();
        let policy = policy();
        let kind = GroupOccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms;
        let free =
            GroupOccasionMetricField::new(&plan, &population, &policy, kind, 1e-4, 1e-4, 0.0)
                .unwrap();
        let free_names = free.parameter_names();
        let free_coordinates = free.coordinates().unwrap();
        let (free_metric, _) = free.unregularized_metric_at(&free_coordinates).unwrap();
        let free_point = free.parameter_point_at(&free_coordinates).unwrap();
        let id = |name: &str| SemanticId(name.into());
        let cases = [
            (HeldTarget::Parameter { id: id("V") }, "V"),
            (
                HeldTarget::Parameter {
                    id: id("SIGMA_ADD"),
                },
                "SIGMA_ADD",
            ),
            (
                HeldTarget::RandomEffectGroup {
                    block: id("IIV"),
                    effects: vec![id("ETA_CL")],
                },
                "omega_variance[ETA_CL]",
            ),
            (
                HeldTarget::RandomEffectGroup {
                    block: id("IOV"),
                    effects: vec![id("KAPPA_CL")],
                },
                "pi_variance[KAPPA_CL]",
            ),
        ];
        for (target, name) in cases {
            let request = HeldParameterRequest::new(vec![target]);
            let held_plan = plan
                .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
                .unwrap();
            let held = GroupOccasionMetricField::new(
                &held_plan,
                &population,
                &policy,
                kind,
                1e-4,
                1e-4,
                0.0,
            )
            .unwrap();
            let dropped = free_names.iter().position(|n| n == name).unwrap();
            let kept: Vec<usize> = (0..free_names.len()).filter(|c| *c != dropped).collect();
            let label = format!("holding {name}");
            assert_eq!(
                held.parameter_names(),
                kept.iter()
                    .map(|c| free_names[*c].clone())
                    .collect::<Vec<_>>(),
                "{label}: the coordinate names"
            );
            let coordinates = held.coordinates().unwrap();
            assert_eq!(coordinates.len(), kept.len(), "{label}");
            let (metric, _) = held.unregularized_metric_at(&coordinates).unwrap();
            for (a, &ca) in kept.iter().enumerate() {
                for (b, &cb) in kept.iter().enumerate() {
                    let want = free_metric[ca][cb];
                    assert!(
                        (metric[a][b] - want).abs() <= 1e-8 * (1.0 + want.abs()),
                        "{label}: metric ({a}, {b}): {} against {want}",
                        metric[a][b]
                    );
                }
            }
            let point = held.parameter_point_at(&coordinates).unwrap();
            assert_eq!(point.natural_values.len(), free_point.natural_values.len());
            let descriptors = held.natural_parameter_descriptors().unwrap();
            let held_row = descriptors
                .iter()
                .position(|descriptor| descriptor.parameter == name)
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
        }
    }

    /// Issue #325: the group+occasion fitter reads a held request and its report tags the held
    /// entries with no standard error.
    #[test]
    fn a_held_group_occasion_fit_reports_no_standard_error_on_what_it_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let (start, population) = fixture();
        let policy = policy();
        let request = HeldParameterRequest::new(vec![
            HeldTarget::Parameter {
                id: SemanticId("V".into()),
            },
            HeldTarget::RandomEffectGroup {
                block: SemanticId("IOV".into()),
                effects: vec![SemanticId("KAPPA_CL".into())],
            },
        ]);
        let held = start
            .with_held_parameters(&resolve_held_parameters(&start.model, &request).unwrap())
            .unwrap();
        let fit = fit_trust_region_group_occasion(
            &held,
            &population,
            &policy,
            &GroupOccasionFitConfig {
                fit: FitConfig {
                    max_iterations: 40,
                    ..FitConfig::default()
                },
                logdet_step: 1e-4,
            },
        )
        .expect("the held group+occasion fit");
        let report = estimate_group_occasion_parameter_uncertainty(
            &package_for(&start),
            &fit,
            &population,
            &policy,
            &GroupOccasionParameterUncertaintyRequest::default(),
        )
        .expect("the report of a held group+occasion fit");
        let mut held_rows = 0;
        for summary in &report.parameter_summaries {
            let name = &summary.descriptor.parameter;
            if name == "V" || name == "pi_variance[KAPPA_CL]" {
                held_rows += 1;
                assert!(
                    matches!(
                        summary.descriptor.derivation,
                        Some(crate::geometric_uncertainty::ParameterDerivation::HeldFixed { .. })
                    ),
                    "{name}"
                );
                assert!(summary.natural.standard_deviation.is_none(), "{name}");
                assert!(summary.coordinate.is_none(), "{name}");
            } else {
                let sd = summary.natural.standard_deviation.expect(name);
                assert!(sd > 0.0 && sd.is_finite(), "{name}");
            }
        }
        assert_eq!(held_rows, 2);
        let coordinates = report
            .coordinate_matrix_summary
            .covariance
            .as_ref()
            .unwrap();
        assert_eq!(coordinates.len(), report.parameter_summaries.len() - 2);
    }
}
