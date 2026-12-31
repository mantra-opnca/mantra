//! Group-hub (issue #81 axis 1, phase 4b-ii-D-iii) parameter-uncertainty reporting — the sibling
//! of `occasion_uncertainty.rs` for a model with a single, unparented group-level random-effect
//! block, built on [`crate::geometric_uncertainty_group::GroupMetricField`]. See that module's
//! doc comment for the chart and metric-kind decisions this reuses. Every purely numeric helper
//! this needs is reused verbatim from `uncertainty.rs` via `pub(crate)` visibility, not
//! duplicated — see that module for the covariance/delta-method/draw/dOFV math.

use crate::geometric_uncertainty::ParameterPoint;
use crate::geometric_uncertainty_group::{
    GroupExperimentalMetricKind, GroupMetricField, GroupMetricProvenance,
    GroupNaturalParameterDescriptor,
};
use crate::group_fit::GroupFitResult;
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

pub const GROUP_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA: &str =
    "mantra.group-parameter-uncertainty-request/v1alpha1";
pub const GROUP_PARAMETER_UNCERTAINTY_REPORT_SCHEMA: &str =
    "mantra.group-parameter-uncertainty-report/v1alpha1";

fn group_default_finite_difference_step() -> f64 {
    1e-4
}

fn group_default_logdet_finite_difference_step() -> f64 {
    1e-4
}

/// The group-hub sibling of [`crate::occasion_uncertainty::OccasionParameterUncertaintyRequest`].
/// No `metric_operator` field: only one group-hub metric kind is in scope this round
/// (`GroupExperimentalMetricKind`'s own doc comment says why), so there is nothing to select.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupParameterUncertaintyRequest {
    pub schema_version: String,
    #[serde(default)]
    pub provider: UncertaintyProvider,
    #[serde(default)]
    pub chart: ParameterChart,
    #[serde(default = "group_default_finite_difference_step")]
    pub finite_difference_step: f64,
    /// The population closure's own logdet-gradient finite-difference step
    /// (`GroupMetricField::laplace_nll_at`'s own doc comment says why this is separate from
    /// `finite_difference_step`, which is the expected-information residual-block step).
    #[serde(default = "group_default_logdet_finite_difference_step")]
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

impl Default for GroupParameterUncertaintyRequest {
    fn default() -> Self {
        Self {
            schema_version: GROUP_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA.into(),
            provider: UncertaintyProvider::Geometry,
            chart: ParameterChart::ModelDeclaredProduct,
            finite_difference_step: group_default_finite_difference_step(),
            logdet_finite_difference_step: group_default_logdet_finite_difference_step(),
            regularization: MetricRegularizationPolicy::default(),
            draws: None,
            d_ofv: None,
            observation_limits: None,
        }
    }
}

impl GroupParameterUncertaintyRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != GROUP_PARAMETER_UNCERTAINTY_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported group parameter uncertainty request schema {}",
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
pub struct GroupParameterSummary {
    pub descriptor: GroupNaturalParameterDescriptor,
    /// Absent for a parameter relation's dependent (issue #98), which owns no coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate: Option<ScaleSummary>,
    pub natural: ScaleSummary,
    pub relative_standard_error_percent: Option<f64>,
    pub relative_standard_error_status: String,
}

/// The group-hub sibling of [`crate::occasion_uncertainty::OccasionFitQualification`], sourced
/// from [`GroupFitResult`]. Simpler than the occasion case: `population_group_laplace_nll_closure`
/// has no partial-failure capture at all (any group's failure aborts the whole call — see that
/// function's own doc comment), so there is no evaluated/failed-group count to report, only
/// convergence at group granularity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupFitQualification {
    pub converged: bool,
    pub total_groups: usize,
    pub non_converged_groups: usize,
    pub no_non_converged_groups: bool,
    pub no_boundary_diagnostics: bool,
    pub boundary_diagnostics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupUncertaintyQualification {
    pub qualified: bool,
    pub fit: GroupFitQualification,
    /// What became of the selected metric at the fitted point (issue #106).
    pub metric: crate::metric_spectrum::MetricOutcome,
    pub draws: Option<DrawQualification>,
    pub d_ofv: Option<DofvQualification>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupUncertaintyProvenance {
    pub provider: UncertaintyProvider,
    pub metric: GroupMetricProvenance,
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
pub struct GroupParameterUncertaintyReport {
    pub schema_version: String,
    pub status: Status,
    pub diagnostics: Vec<Diagnostic>,
    pub source_model_hash: String,
    pub fitted_model_hash: String,
    pub request: GroupParameterUncertaintyRequest,
    pub runtime_policy: RuntimePolicy,
    pub fitted_point: ParameterPoint,
    pub parameters: Vec<GroupNaturalParameterDescriptor>,
    pub metric: MetricReport,
    /// The selected metric at the fitted point before any ridge (issue #106).
    pub metric_spectrum: crate::metric_spectrum::MetricSpectrum,
    pub provenance: GroupUncertaintyProvenance,
    pub counts: DrawCounts,
    pub draws: Vec<UncertaintyDraw>,
    pub parameter_summaries: Vec<GroupParameterSummary>,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
    pub draw_coordinate_matrix_summary: Option<MatrixSummary>,
    pub draw_natural_matrix_summary: Option<MatrixSummary>,
    pub qualification: GroupUncertaintyQualification,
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

fn regularized_group_field_and_metric<'a>(
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    request: &GroupParameterUncertaintyRequest,
    limits: Option<&'a LimitMetric>,
) -> Result<RegularizedField<GroupMetricField<'a>>> {
    escalate_ridge(
        &request.regularization,
        |_| "group expected block-product information".into(),
        |ridge| {
            GroupMetricField::new(
                model,
                population,
                policy,
                GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                request.finite_difference_step,
                request.logdet_finite_difference_step,
                ridge,
            )
            .map(|field| field.with_limits(limits))
        },
    )
}

pub fn estimate_group_parameter_uncertainty(
    package: &ModelPackage,
    fit: &GroupFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GroupParameterUncertaintyRequest,
) -> Result<GroupParameterUncertaintyReport> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        estimate_group_parameter_uncertainty_in_region(package, fit, population, policy, request)
    })?
}

/// [`estimate_group_parameter_uncertainty`], inside the region it opened.
fn estimate_group_parameter_uncertainty_in_region(
    package: &ModelPackage,
    fit: &GroupFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &GroupParameterUncertaintyRequest,
) -> Result<GroupParameterUncertaintyReport> {
    request.validate()?;
    crate::group_lasso::refuse_penalized_record(
        fit.group_lasso.as_deref(),
        "estimate_group_parameter_uncertainty",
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
            "estimate_group_parameter_uncertainty needs a group-level random-effect block; use \
             estimate_parameter_uncertainty for an eta-only fit"
                .into(),
        ));
    }
    // Issue #81 axis 3 phase 9e: no guard needed any more, mirroring `GroupMetricField::new`'s
    // identical phase 9e change.
    let limits = LimitMetric::of(request.observation_limits.as_ref(), &model, population)?;
    let RegularizedField {
        field,
        metric,
        ridge: effective_ridge,
        spectrum,
        unregularized,
        units,
    } = regularized_group_field_and_metric(&model, population, policy, request, limits.as_ref())?;
    let run = run_uncertainty(
        &field,
        &metric,
        request.draws.as_ref(),
        request.d_ofv.as_ref(),
    )?;
    let parameter_summaries = run
        .square_summaries(request.draws.as_ref())
        .into_iter()
        .map(|summary| GroupParameterSummary {
            descriptor: summary.descriptor,
            coordinate: summary.coordinate,
            natural: summary.natural,
            relative_standard_error_percent: summary.relative_standard_error_percent,
            relative_standard_error_status: summary.relative_standard_error_status,
        })
        .collect();
    let non_converged_groups = fit.group_closures.iter().filter(|c| !c.converged).count();
    let fit_qualification = GroupFitQualification {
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
        "group_parameter_uncertainty_unqualified",
        "group-hub parameter uncertainty did not satisfy every enabled fit, draw, and dOFV qualification condition",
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
    Ok(GroupParameterUncertaintyReport {
        schema_version: GROUP_PARAMETER_UNCERTAINTY_REPORT_SCHEMA.into(),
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
        provenance: GroupUncertaintyProvenance {
            provider: request.provider,
            metric: metric_provenance,
            chart: "declared fixed-effect domains; declared residual domains; Omega row-major \
                    log-Cholesky; Sigma_group row-major log-Cholesky"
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
        qualification: GroupUncertaintyQualification {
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
    use crate::geometric_uncertainty_group::GroupNaturalParameterKind;
    use crate::group_fit::{fit_trust_region_group, GroupFitConfig};
    use crate::FitConfig;
    use mantra_data::{
        CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
        EventRecord, MissingnessDeclaration, SegmentedPopulation, SubjectEvents,
    };
    use mantra_model::{
        load_model_package, AdministrationRoute, Endpoint, Expression, IndividualParameter,
        ObservationLikelihood, ParameterDomain, ParameterRole, PopulationParameter,
        PredictionSource, RandomEffectBlock, RandomEffectLevel, ScientificModel, SemanticId,
        StructuralComponent, Unit,
    };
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
    const TRUE_SIGMA_GROUP_VAR: f64 = 0.09;
    const N_GROUPS: usize = 8;
    const SUBJECTS_PER_GROUP: usize = 3;
    const SAMPLE_TIMES: [f64; 3] = [0.5, 1.0, 4.0];

    /// Plain xorshift RNG, the same convention `crates/mantra-fit/tests/group_fit.rs` and
    /// `crates/mantra-fit/tests/support/nested_group_hub.rs` use — genuinely noisy data is
    /// required here (not the small hand-picked DV values `group_population_closure.rs`'s own
    /// gradient-matching tests use), since a fit that converges to a degenerate near-zero Omega
    /// on smooth data makes its own metric singular and every draw fail.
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

    fn group_model(
        cl: f64,
        v: f64,
        sigma_add: f64,
        omega_var: f64,
        sigma_group_var: f64,
    ) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: SemanticId("group-uncertainty-test".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA".into()),
                    value: sigma_add,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Nonnegative,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![
                RandomEffectBlock {
                    id: SemanticId("IIV_CL".into()),
                    effects: vec![SemanticId("ETA_CL".into())],
                    covariance: vec![vec![omega_var]],
                    level: RandomEffectLevel::Subject,
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
                RandomEffectBlock {
                    id: SemanticId("IOG_SITE".into()),
                    effects: vec![SemanticId("KAPPA_SITE".into())],
                    covariance: vec![vec![sigma_group_var]],
                    level: RandomEffectLevel::Group {
                        covariate: SemanticId("SITE".into()),
                        parent: None,
                    },
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
            ],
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
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        Expression::RandomEffect {
                                            id: SemanticId("ETA_CL".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: SemanticId("KAPPA_SITE".into()),
                                        },
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: std::collections::BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA".into()),
                },
            }],
            covariates: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            interface: None,
        };
        model.compile().expect("a group-bearing model compiles")
    }

    fn subject_events(id: &str, site: &str, observations: &[f64]) -> SubjectEvents {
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
        let dose = EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time: 0.0,
            order: None,
            source_row: 1,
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
        let mut events = vec![covariate, dose];
        for (index, (&time, &value)) in SAMPLE_TIMES.iter().zip(observations).enumerate() {
            events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time,
                order: None,
                source_row: 2 + index,
                event: EventKind::Observation { value },
            });
        }
        SubjectEvents {
            subject: SubjectId(id.into()),
            events,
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
                let cl_i = TRUE_CL * math::exp(eta_i + kappa_g);
                let observations: Vec<f64> = SAMPLE_TIMES
                    .iter()
                    .map(|&t| {
                        let pred = one_compartment_bolus(cl_i, TRUE_V, 100.0, t);
                        (pred + TRUE_SIGMA_ADD * rng.normal()).max(0.01)
                    })
                    .collect();
                let id = format!("g{group}s{member}");
                subjects.push(subject_events(&id, &site, &observations));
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

    /// The perturbed-start model the fit begins from — deliberately off in every block (fixed
    /// effect, omega, and sigma_group), mirroring `group_fit.rs`'s own integration test.
    fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let population = generate_population(0x9E37_79B9_7F4A_7C15);
        let start = group_model(3.0, TRUE_V, 0.6, 0.16, 0.25);
        (start, population)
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

    /// Fits a group-hub fixture, estimates group-hub uncertainty with draws and dOFV enabled, and
    /// checks the report qualifies and the dense omega x sigma_group cross term survived into the
    /// reported metric — mirroring
    /// `occasion_uncertainty::tests::round_trip_estimates_dense_uncertainty_with_draws_and_d_ofv`.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn round_trip_estimates_dense_uncertainty_with_draws_and_d_ofv() {
        let (model, population) = fixture();
        let policy = policy();
        let fit = fit_trust_region_group(
            &model,
            &population,
            &policy,
            &GroupFitConfig {
                fit: FitConfig {
                    max_iterations: 100,
                    ..FitConfig::default()
                },
                logdet_step: 1e-4,
            },
        )
        .unwrap();
        assert!(fit.converged, "{:?}", fit.iterations.last());
        let package = package_for(&model);
        let request = GroupParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                // Kept small deliberately: unlike `OccasionMetricField::laplace_nll_at` (a
                // lightweight objective-only evaluator), `GroupMetricField::laplace_nll_at` calls
                // the full population closure per draw (its own doc comment explains why), so
                // each dOFV draw here re-solves every group's own mode plus its logdet-gradient
                // finite-difference re-solves — a genuinely more expensive per-draw cost this
                // unit test keeps small rather than paying for statistical power it doesn't need.
                count: 40,
                ..UncertaintyDrawRequest::default()
            }),
            d_ofv: Some(DofvQualificationPolicy::default()),
            ..GroupParameterUncertaintyRequest::default()
        };
        let report =
            estimate_group_parameter_uncertainty(&package, &fit, &population, &policy, &request)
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
        let unqualified = estimate_group_parameter_uncertainty(
            &package,
            &fit,
            &censored,
            &policy,
            &GroupParameterUncertaintyRequest::default(),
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
            .position(|descriptor| descriptor.kind == GroupNaturalParameterKind::OmegaVariance)
            .unwrap();
        let sigma_group_index = report
            .parameters
            .iter()
            .position(|descriptor| descriptor.kind == GroupNaturalParameterKind::SigmaGroupVariance)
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

    /// Issue #81 axis 3 phase 9e: `estimate_group_parameter_uncertainty` now supports a Group-level
    /// residual-effect binding end to end — a real fit-then-estimate-uncertainty round trip, not
    /// just a unit-level check.
    #[test]
    fn estimates_uncertainty_for_a_group_level_residual_effect_binding() {
        let (mut model, population) = fixture();
        model
            .model
            .residual_effects
            .push(mantra_model::ResidualEffectBinding {
                id: SemanticId("ROG_SIGMA".into()),
                scale: SemanticId("SIGMA".into()),
                effect: SemanticId("KAPPA_SITE".into()),
            });
        let model = model.model.compile().unwrap();
        assert_eq!(
            model.residual_effect_bindings[0].level,
            mantra_model::ResidualEffectLevel::Group(0)
        );
        let policy = policy();
        let fit = fit_trust_region_group(
            &model,
            &population,
            &policy,
            &GroupFitConfig {
                fit: FitConfig {
                    max_iterations: 100,
                    ..FitConfig::default()
                },
                logdet_step: 1e-4,
            },
        )
        .unwrap();
        assert!(fit.converged, "{:?}", fit.iterations.last());
        let package = package_for(&model);
        let report = estimate_group_parameter_uncertainty(
            &package,
            &fit,
            &population,
            &policy,
            &GroupParameterUncertaintyRequest::default(),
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

    /// The group field's metric, natural entries and descriptors over a plan with one parameter or
    /// group held (issue #325), against the same field over the plan with nothing held, at one
    /// point: the held coordinate leaves the metric (its principal sub-matrix, since the held
    /// numbers are an index exclusion), the natural entries are unchanged, the held entry's row is
    /// all zero and every other row is the free field's with the held column dropped, and the
    /// descriptors tag the held entry alone.
    #[test]
    fn a_held_group_field_is_the_free_one_without_the_held_coordinate() {
        use crate::geometric_uncertainty::ParameterDerivation;
        use crate::geometric_uncertainty_group::{GroupExperimentalMetricKind, GroupMetricField};
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        let (plan, population) = fixture();
        let policy = policy();
        let kind = GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms;
        let (step, logdet) = (
            group_default_finite_difference_step(),
            group_default_logdet_finite_difference_step(),
        );
        let free =
            GroupMetricField::new(&plan, &population, &policy, kind, step, logdet, 0.0).unwrap();
        let free_names = free.parameter_names();
        let free_coordinates = free.coordinates().unwrap();
        let (free_metric, _) = free.unregularized_metric_at(&free_coordinates).unwrap();
        let free_point = free.parameter_point_at(&free_coordinates).unwrap();
        let id = |name: &str| SemanticId(name.into());
        let cases = [
            (HeldTarget::Parameter { id: id("V") }, "V"),
            (HeldTarget::Parameter { id: id("SIGMA") }, "SIGMA"),
            (
                HeldTarget::RandomEffectGroup {
                    block: id("IIV_CL"),
                    effects: vec![id("ETA_CL")],
                },
                "omega_variance[ETA_CL]",
            ),
        ];
        for (target, name) in cases {
            let request = HeldParameterRequest::new(vec![target]);
            let held_plan = plan
                .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
                .unwrap();
            let held =
                GroupMetricField::new(&held_plan, &population, &policy, kind, step, logdet, 0.0)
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
            for (a, b) in point.natural_values.iter().zip(&free_point.natural_values) {
                assert!(
                    (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                    "{label}: {a} vs {b}"
                );
            }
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

    /// Issue #325: the group fit's parameter-uncertainty report of a fit holding a structural
    /// parameter and the subject-level Omega group: a held entry reports its declared number and no
    /// standard error, the free ones report theirs, and the covariance is over the free coordinates.
    #[test]
    fn a_held_group_fit_reports_no_standard_error_on_what_it_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        let (start, population) = fixture();
        let policy = policy();
        let held_request = HeldParameterRequest::new(vec![
            HeldTarget::Parameter {
                id: SemanticId("V".into()),
            },
            HeldTarget::RandomEffectGroup {
                block: SemanticId("IIV_CL".into()),
                effects: vec![SemanticId("ETA_CL".into())],
            },
        ]);
        let held_plan = start
            .with_held_parameters(&resolve_held_parameters(&start.model, &held_request).unwrap())
            .unwrap();
        let fit = fit_trust_region_group(
            &held_plan,
            &population,
            &policy,
            &GroupFitConfig {
                fit: FitConfig {
                    max_iterations: 100,
                    ..FitConfig::default()
                },
                logdet_step: 1e-4,
            },
        )
        .expect("the held group fit");
        let report = estimate_group_parameter_uncertainty(
            &package_for(&start),
            &fit,
            &population,
            &policy,
            &GroupParameterUncertaintyRequest::default(),
        )
        .expect("the report of a held group fit");
        let mut held_rows = 0;
        for summary in &report.parameter_summaries {
            let name = &summary.descriptor.parameter;
            if name == "V" || name == "omega_variance[ETA_CL]" {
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
