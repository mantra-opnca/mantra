//! Stage 4, objective, uncertainty and predictive evidence: the candidate refitted under the
//! declared population objective, its uncertainty report, the values the project comparison
//! reads (estimates, spectrum, audit, subject terms), and the declared predictive protocol: the
//! held-out leave-subjects-out refits and the in-sample NPDE, each under its own name. Nothing
//! in-sample is called held-out.

use std::collections::BTreeMap;

use mantra_data::{CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::diagnostics::{
    compute_population_diagnostics, DiagnosticsConfig, PopulationDiagnostics,
};
use mantra_fit::occasion_fit::OccasionFitConfig;
use mantra_fit::occasion_uncertainty::{
    OccasionParameterUncertaintyRequest, OccasionUncertaintyQualification,
};
use mantra_fit::uncertainty::{compile_fitted_plan, UncertaintyQualification};
use mantra_fit::{AnyFitConfig, AnyFitResult, AnyUncertaintyRequest};
use mantra_fit::{
    ConditionalHessianAudit, FitConfig, FitResult, MetricSpectrum, OptimizerKind,
    ParameterUncertaintyRequest,
};

/// What `fit_candidate` never returns: it fits a candidate single-level or occasion-level.
const NOT_A_CANDIDATE_STRUCTURE: &str =
    "a screening candidate is fitted single-level or occasion-level (fit_candidate)";
use mantra_information::BlockEvaluationReport;
use mantra_model::{ExecutableModelPlan, MarginalApproximation, ModelPackage, RuntimePolicy};
use mantra_project::comparison::{
    audit, check_values, event_counts, objective_declaration, parameter_estimates,
    settings as comparison_settings, spectrum, subject_terms, CandidateResult, CheckValues,
    LoadedFit,
};
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::StageRecord;
use crate::failure::{FailureClass, FailureRecord, Stage};
use crate::request::{HeldOutSpec, NpdeSpec};

/// What the ledger keeps of a fit; the full result is a bundle artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitSummary {
    pub objective: f64,
    pub objective_name: String,
    pub converged: bool,
    pub stopped_at_noise_floor: bool,
    /// Why an unconverged fit stopped, from its trace: `iteration_budget` (the request's
    /// `max_iterations` reached), or the optimizer's own last rejection by name
    /// (`trust-region-collapsed`: the radius hit its floor with every trial refused; ...).
    /// Absent for a converged fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unconverged_stop: Option<String>,
    pub optimizer: String,
    pub iterations: u64,
    pub evaluated_subjects: u64,
    pub failed_subjects: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boundary_diagnostics: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_audit: Option<ConditionalHessianAudit>,
    /// Blocks whose mode search stopped short, as the fit reports them (issue #276); absent for
    /// a single-level fit, which carries none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<BlockEvaluationReport>,
    pub artifact: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UncertaintySummary {
    pub qualification: Qualification,
    pub metric_spectrum: MetricSpectrum,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<BlockEvaluationReport>,
    /// Every parameter of the fitted model with its natural-scale estimate and standard
    /// deviation, as the uncertainty report gives them. Recorded where the request's policy reads
    /// them (`extension_equivalence`, which reads the intervals of the parameters an extension
    /// adds); absent otherwise, so a report without the margins is the bytes it always was.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parameters: Vec<ParameterInterval>,
}

/// One parameter of a fitted model, on its natural scale (`ScaleSummary::natural` of the
/// uncertainty report).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterInterval {
    pub parameter: String,
    pub kind: ParameterIntervalKind,
    /// Absent where the report's estimate is not finite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate: Option<f64>,
    /// Absent where the report gives none, or none that is finite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_deviation: Option<f64>,
}

/// What a parameter is, as far as the extension equivalence margins read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParameterIntervalKind {
    /// A fixed effect on the real line (a covariate coefficient, for instance).
    Coefficient,
    /// The variance of a random effect, at subject (Omega) or occasion (Pi) level.
    RandomEffectVariance,
    /// Anything else: a positive or bounded fixed effect, a residual scale, a covariance, a
    /// mixing weight.
    Other,
}

fn finite(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite())
}

/// Every parameter's natural-scale interval from a population fit's uncertainty report.
pub fn population_intervals(
    report: &mantra_fit::ParameterUncertaintyReport,
) -> Vec<ParameterInterval> {
    use mantra_fit::geometric_uncertainty::NaturalParameterKind as K;
    report
        .parameter_summaries
        .iter()
        .map(|summary| ParameterInterval {
            parameter: summary.descriptor.parameter.clone(),
            kind: match summary.descriptor.kind {
                K::FixedReal => ParameterIntervalKind::Coefficient,
                K::OmegaVariance => ParameterIntervalKind::RandomEffectVariance,
                _ => ParameterIntervalKind::Other,
            },
            estimate: finite(Some(summary.natural.estimate)),
            standard_deviation: finite(summary.natural.standard_deviation),
        })
        .collect()
}

/// Every parameter's natural-scale interval from an occasion-aware fit's uncertainty report.
pub fn occasion_intervals(
    report: &mantra_fit::OccasionParameterUncertaintyReport,
) -> Vec<ParameterInterval> {
    use mantra_fit::geometric_uncertainty_occasion::OccasionNaturalParameterKind as K;
    report
        .parameter_summaries
        .iter()
        .map(|summary| ParameterInterval {
            parameter: summary.descriptor.parameter.clone(),
            kind: match summary.descriptor.kind {
                K::FixedReal => ParameterIntervalKind::Coefficient,
                K::OmegaVariance | K::PiVariance => ParameterIntervalKind::RandomEffectVariance,
                _ => ParameterIntervalKind::Other,
            },
            estimate: finite(Some(summary.natural.estimate)),
            standard_deviation: finite(summary.natural.standard_deviation),
        })
        .collect()
}

/// An uncertainty report's qualification, by the fitter that wrote it. Serialized as the
/// fitter's own record (untagged), so a population fit's is the bytes it always was.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Qualification {
    Population(UncertaintyQualification),
    Occasion(OccasionUncertaintyQualification),
}

impl Qualification {
    pub fn qualified(&self) -> bool {
        match self {
            Self::Population(q) => q.qualified,
            Self::Occasion(q) => q.qualified,
        }
    }

    pub fn metric(&self) -> mantra_fit::metric_spectrum::MetricOutcome {
        match self {
            Self::Population(q) => q.metric,
            Self::Occasion(q) => q.metric,
        }
    }
}

/// One held-out fold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FoldOutcome {
    pub fold: u64,
    pub held_out_subjects: Vec<String>,
    pub training_subjects: u64,
    pub training_fit_converged: Option<bool>,
    pub training_objective: Option<f64>,
    /// The held-out subjects' marginal objective under the training fit, by the declared
    /// objective's name; absent where a fit or an evaluation failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_objective: Option<f64>,
    pub held_out_failed_subjects: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<FailureRecord>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldOut {
    /// `held_out_leave_subjects_out`.
    pub protocol: String,
    pub objective_name: String,
    pub folds: Vec<FoldOutcome>,
    /// The sum over folds of the held-out objective, where every fold has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summed_held_out_objective: Option<f64>,
    pub folds_completed: u64,
    pub assignment_seed: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NpdeSummary {
    /// `in_sample_npde`.
    pub protocol: String,
    pub replicates: u64,
    pub seed: u64,
    pub records: u64,
    pub records_without_npde: u64,
    /// The records without an NPDE value by their record state (`observed`, `censored`,
    /// `missing`, `excluded`, `aggregate`): a censored record has no NPDE by construction, an
    /// observed one only where the simulation could not give one, and the two are never lumped.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub records_without_npde_by_state: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance: Option<f64>,
    pub artifact: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Predictive {
    pub held_out_leave_subjects_out: StageRecord<HeldOut>,
    pub in_sample_npde: StageRecord<NpdeSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObjectiveOutput {
    pub fit: FitSummary,
    pub uncertainty: StageRecord<UncertaintySummary>,
    /// What the project comparison reads of this fit (issue #290), unchanged.
    pub comparison_result: CandidateResult,
    /// The ranking-gated comparison rules that do not hold against the reference, by word
    /// (`mantra_project::comparison::commensurability`); empty where every one holds or where
    /// this is the reference.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ranking_mismatches: Vec<String>,
    pub predictive: Predictive,
}

/// What the orchestrator keeps of a fitted candidate beyond the ledger: the full result, the
/// fitted package and plan, the comparison's check values and the diagnostics.
pub struct Fitted {
    pub result: AnyFitResult,
    pub fitted_package: ModelPackage,
    pub fitted_model_hash: String,
    pub fitted_plan: ExecutableModelPlan,
    pub loaded: LoadedFit,
    pub check_values: CheckValues,
    pub diagnostics: Option<PopulationDiagnostics>,
    pub fold_results: Vec<AnyFitResult>,
}

pub const OPERATOR_FIT: &str = "population_fit";

pub struct FitSettings<'a> {
    pub optimizer: OptimizerKind,
    pub config: &'a FitConfig,
    pub approximation: MarginalApproximation,
    pub uncertainty: &'a ParameterUncertaintyRequest,
    pub held_out: &'a HeldOutSpec,
    pub npde: &'a NpdeSpec,
    /// The occasion-aware fitter's configuration and uncertainty request, where the request
    /// declares one (`objective.occasion`).
    pub occasion: Option<&'a OccasionFitConfig>,
    pub occasion_uncertainty: Option<&'a OccasionParameterUncertaintyRequest>,
    /// Whether the uncertainty summary records every parameter's interval (where the policy
    /// declares extension equivalence margins).
    pub record_parameter_intervals: bool,
}

/// Fits a candidate with the fitter its plan needs: a plan with an occasion-level block with the
/// declared occasion-aware fitter, every other with the request's optimizer. The result is that
/// fitter's own record.
pub fn fit_candidate(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    settings: &FitSettings<'_>,
) -> Result<AnyFitResult> {
    let resolved = if plan.occasion_block.is_some() {
        let config = settings.occasion.ok_or_else(|| {
            refuse("an occasion-level candidate needs the request's objective.occasion")
        })?;
        AnyFitConfig::Occasion {
            optimizer: mantra_fit::OptimizerKind::Rtr,
            config: config.clone(),
        }
    } else {
        AnyFitConfig::SingleLevel {
            optimizer: settings.optimizer,
            config: settings.config.clone(),
        }
    };
    mantra_fit::fit_resolved(plan, population, policy, &resolved)
}

/// The fitted plan of a candidate: its package with the fitted model, compiled and bound to the
/// data as the CLI binds it, and the fitted package's hash.
pub fn compile_fitted(
    package: &ModelPackage,
    fit: &AnyFitResult,
    population: &SegmentedPopulation,
) -> Result<(String, ExecutableModelPlan)> {
    match fit {
        AnyFitResult::SingleLevel(result) => {
            compile_fitted_plan(package, result, population).map(|(_, hash, plan)| (hash, plan))
        }
        structured @ (AnyFitResult::Occasion(_)
        | AnyFitResult::Group(_)
        | AnyFitResult::GroupChain(_)
        | AnyFitResult::GroupOccasion(_)
        | AnyFitResult::SegmentedOccasion(_)) => {
            let mut fitted = package.clone();
            fitted.scientific_model = structured.model().clone();
            let hash = fitted.semantic_hash()?;
            let plan = mantra_fit::uncertainty::compile_with_held(&fitted, None, population)?;
            Ok((hash, plan))
        }
    }
}

fn iterations_of(fit: &AnyFitResult) -> &[mantra_fit::FitIteration] {
    fit.iterations()
}

fn boundary_diagnostics_of(fit: &AnyFitResult) -> Vec<String> {
    fit.boundary_diagnostics().to_vec()
}

/// The stream screening's fold draw is keyed by.
pub const FOLD_ASSIGNMENT_STREAM: &str = "screening.fold_assignment";

/// Leave-subjects-out fold assignment (`mantra_engine::rng::leave_subjects_out_folds` under
/// screening's own stream): the draw is keyed by the seed and the events' semantic fingerprint,
/// never by the request, so a request that changes its policy, budget or thresholds on the same
/// data keeps its folds, and only other data redraws them.
pub fn fold_assignment(
    population: &SegmentedPopulation,
    folds: usize,
    seed: u64,
    event_fingerprint: &str,
) -> BTreeMap<String, usize> {
    let subjects: Vec<String> = population
        .subjects
        .iter()
        .map(|s| s.subject.0.clone())
        .collect();
    mantra_engine::rng::leave_subjects_out_folds(
        &subjects,
        folds,
        seed,
        event_fingerprint,
        FOLD_ASSIGNMENT_STREAM,
    )
}

/// Why an unconverged fit stopped: the iteration budget, or the last iteration's rejection by
/// its name where the optimizer stopped itself short of the budget.
fn unconverged_stop(result: &AnyFitResult, max_iterations: usize) -> Option<String> {
    if result.converged() {
        return None;
    }
    let iterations = iterations_of(result);
    let last = iterations.last();
    Some(match last.and_then(|it| it.rejection_reason) {
        Some(reason) if iterations.len() < max_iterations => reason.name().to_string(),
        _ if iterations.len() >= max_iterations => "iteration_budget".to_string(),
        _ => "other".to_string(),
    })
}

/// Runs the fit, the uncertainty report, the comparison values and the predictive protocol.
#[allow(clippy::too_many_arguments)]
pub fn run(
    candidate: &str,
    package: &ModelPackage,
    plan: &ExecutableModelPlan,
    events: &CanonicalEventDocument,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    settings: &FitSettings<'_>,
    assignment: &BTreeMap<String, usize>,
    event_fingerprint: &str,
) -> (StageRecord<ObjectiveOutput>, Option<Fitted>) {
    let mut result = match fit_candidate(plan, population, policy, settings) {
        Ok(result) => result,
        Err(error) => {
            return (
                StageRecord::failed(
                    candidate,
                    Stage::Objective,
                    FailureClass::of_fit_error(&error),
                    OPERATOR_FIT,
                    "fit_error",
                    error.to_string(),
                    None,
                ),
                None,
            )
        }
    };
    let objective_name = result.objective_name();

    // Uncertainty at the fitted point; a failure is a record, the fit stays usable. Each
    // fitter's report keeps no thread or lane count in its copy of the runtime policy: neither
    // changes a result, the bundle's runtime-policy file records them, and a candidate's
    // artifacts are byte-identical across thread counts.
    let request = match &result {
        AnyFitResult::SingleLevel(_) => {
            AnyUncertaintyRequest::SingleLevel(settings.uncertainty.clone())
        }
        AnyFitResult::Occasion(_) => AnyUncertaintyRequest::Occasion(
            settings.occasion_uncertainty.cloned().unwrap_or_default(),
        ),
        AnyFitResult::Group(_)
        | AnyFitResult::GroupChain(_)
        | AnyFitResult::GroupOccasion(_)
        | AnyFitResult::SegmentedOccasion(_) => unreachable!("{NOT_A_CANDIDATE_STRUCTURE}"),
    };
    // The fit names a failure too, so its bundle is partial (issue #323).
    let uncertainty = match mantra_fit::record_uncertainty_for(
        package,
        &mut result,
        population,
        policy,
        &request,
    ) {
        Some(reason) => StageRecord::failed(
            candidate,
            Stage::Objective,
            FailureClass::UncertaintyEstimation,
            "parameter_uncertainty",
            "uncertainty_error",
            reason,
            None,
        ),
        None => {
            let summary = match &mut result {
                AnyFitResult::SingleLevel(fit) => {
                    let report = fit.uncertainty.as_mut().expect("recorded above");
                    report.runtime_policy.num_threads = None;
                    report.runtime_policy.lanes = None;
                    UncertaintySummary {
                        qualification: Qualification::Population(report.qualification.clone()),
                        metric_spectrum: report.metric_spectrum.clone(),
                        block_evaluations: report.block_evaluations.clone(),
                        parameters: if settings.record_parameter_intervals {
                            population_intervals(report)
                        } else {
                            Vec::new()
                        },
                    }
                }
                AnyFitResult::Occasion(fit) => {
                    let report = fit.uncertainty.as_mut().expect("recorded above");
                    report.runtime_policy.num_threads = None;
                    report.runtime_policy.lanes = None;
                    UncertaintySummary {
                        qualification: Qualification::Occasion(report.qualification.clone()),
                        metric_spectrum: report.metric_spectrum.clone(),
                        block_evaluations: report.block_evaluations.clone(),
                        parameters: if settings.record_parameter_intervals {
                            occasion_intervals(report)
                        } else {
                            Vec::new()
                        },
                    }
                }
                AnyFitResult::Group(_)
                | AnyFitResult::GroupChain(_)
                | AnyFitResult::GroupOccasion(_)
                | AnyFitResult::SegmentedOccasion(_) => unreachable!("{NOT_A_CANDIDATE_STRUCTURE}"),
            };
            StageRecord::completed(summary)
        }
    };

    let (fitted_model_hash, fitted_plan) = match compile_fitted(package, &result, population) {
        Ok(fitted) => fitted,
        Err(error) => {
            return (
                StageRecord::failed(
                    candidate,
                    Stage::Objective,
                    FailureClass::CompileRejection,
                    OPERATOR_FIT,
                    "fitted_plan_failed",
                    error.to_string(),
                    None,
                ),
                None,
            )
        }
    };
    let mut fitted_package = package.clone();
    fitted_package.scientific_model = result.model().clone();

    let loaded = LoadedFit {
        result: result.clone(),
        config: Some(settings.config.clone()),
        policy: policy.clone(),
        events: events.clone(),
        model: package.scientific_model.clone(),
        effective_digest: event_fingerprint.into(),
    };
    let counts = event_counts(events);
    let estimates = parameter_estimates(&loaded);
    let check_values = check_values(&loaded, &counts, &estimates);
    let (marginal, quadrature) = objective_declaration(&loaded);
    let comparison_result = CandidateResult {
        attempt_id: candidate.into(),
        objective: result.objective(),
        objective_name: objective_name.clone(),
        quadrature,
        converged: result.converged(),
        stopped_at_noise_floor: result.stopped_at_noise_floor(),
        optimizer: result.optimizer().to_string(),
        settings: comparison_settings(&loaded, &marginal),
        parameters: estimates,
        spectrum: spectrum(&loaded),
        audit: audit(&loaded),
        subjects: subject_terms(&loaded, &counts),
        groups: Vec::new(),
    };

    let (held_out, fold_results) = held_out_folds(
        candidate,
        package,
        plan,
        population,
        policy,
        settings,
        assignment,
        &objective_name,
    );
    let (npde, diagnostics) = match &result {
        AnyFitResult::SingleLevel(fit) => in_sample_npde(
            candidate,
            &fitted_plan,
            &fitted_model_hash,
            population,
            policy,
            fit,
            settings.npde,
        ),
        // The population diagnostics' simulated NPDE is defined for subject-level plans; the
        // occasion-aware diagnostics carry kappa shrinkage and empirical Bayes estimates only.
        AnyFitResult::Occasion(_) => (
            StageRecord::unsupported(
                candidate,
                Stage::Objective,
                "in_sample_npde",
                "npde_not_defined_for_occasion_plans",
                "the in-sample NPDE simulates subject-level plans; an occasion-level plan's \
                 diagnostics carry kappa shrinkage and empirical Bayes estimates, not NPDE",
            ),
            None,
        ),
        AnyFitResult::Group(_)
        | AnyFitResult::GroupChain(_)
        | AnyFitResult::GroupOccasion(_)
        | AnyFitResult::SegmentedOccasion(_) => unreachable!("{NOT_A_CANDIDATE_STRUCTURE}"),
    };

    let output = ObjectiveOutput {
        fit: FitSummary {
            objective: result.objective(),
            objective_name,
            converged: result.converged(),
            stopped_at_noise_floor: result.stopped_at_noise_floor(),
            unconverged_stop: unconverged_stop(&result, settings.config.max_iterations),
            optimizer: result.optimizer().to_string(),
            iterations: iterations_of(&result).len() as u64,
            evaluated_subjects: match &result {
                AnyFitResult::SingleLevel(r) => r.population_evaluation.evaluated_subjects,
                AnyFitResult::Occasion(r) => r.occasion_population_evaluation.evaluated_subjects,
                AnyFitResult::Group(_)
                | AnyFitResult::GroupChain(_)
                | AnyFitResult::GroupOccasion(_)
                | AnyFitResult::SegmentedOccasion(_) => unreachable!("{NOT_A_CANDIDATE_STRUCTURE}"),
            } as u64,
            failed_subjects: match &result {
                AnyFitResult::SingleLevel(r) => r.population_evaluation.failed_subjects,
                AnyFitResult::Occasion(r) => r.occasion_population_evaluation.failed_subjects,
                AnyFitResult::Group(_)
                | AnyFitResult::GroupChain(_)
                | AnyFitResult::GroupOccasion(_)
                | AnyFitResult::SegmentedOccasion(_) => unreachable!("{NOT_A_CANDIDATE_STRUCTURE}"),
            } as u64,
            boundary_diagnostics: boundary_diagnostics_of(&result),
            conditional_hessian_audit: result.conditional_hessian_audit().cloned(),
            block_evaluations: result.occasion().and_then(|r| r.block_evaluations.clone()),
            artifact: crate::candidate_artifact(candidate, "fit"),
        },
        uncertainty,
        comparison_result,
        ranking_mismatches: Vec::new(),
        predictive: Predictive {
            held_out_leave_subjects_out: held_out,
            in_sample_npde: npde,
        },
    };
    (
        StageRecord::completed(output),
        Some(Fitted {
            result,
            fitted_package,
            fitted_model_hash,
            fitted_plan,
            loaded,
            check_values,
            diagnostics,
            fold_results,
        }),
    )
}

#[allow(clippy::too_many_arguments)]
fn held_out_folds(
    candidate: &str,
    package: &ModelPackage,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    settings: &FitSettings<'_>,
    assignment: &BTreeMap<String, usize>,
    objective_name: &str,
) -> (StageRecord<HeldOut>, Vec<AnyFitResult>) {
    let folds = settings.held_out.folds;
    let mut outcomes = Vec::with_capacity(folds);
    let mut fold_results = Vec::new();
    for fold in 0..folds {
        let in_fold = |subject: &str| assignment.get(subject).copied() == Some(fold);
        let held = population.filter_subjects(|s| in_fold(&s.subject.0));
        let training = population.filter_subjects(|s| !in_fold(&s.subject.0));
        let mut held_out_subjects: Vec<String> =
            held.subjects.iter().map(|s| s.subject.0.clone()).collect();
        held_out_subjects.sort();
        let mut outcome = FoldOutcome {
            fold: fold as u64,
            held_out_subjects,
            training_subjects: training.subjects.len() as u64,
            training_fit_converged: None,
            training_objective: None,
            held_out_objective: None,
            held_out_failed_subjects: 0,
            failure: None,
        };
        let failure = |code: &str, message: String| FailureRecord {
            candidate: candidate.into(),
            stage: Stage::Objective,
            class: FailureClass::PredictiveSimulation,
            operator_or_objective: format!("held_out_leave_subjects_out fold {fold}"),
            code: code.into(),
            message,
            attempted_fallback: None,
            partial_usable: false,
        };
        if held.subjects.is_empty() || training.subjects.is_empty() {
            outcome.failure = Some(failure(
                "fold_empty",
                "the fold holds out no subject, or leaves none to train on".into(),
            ));
            outcomes.push(outcome);
            continue;
        }
        let training_fit = match fit_candidate(plan, &training, policy, settings) {
            Ok(fit) => fit,
            Err(error) => {
                outcome.failure = Some(failure("training_fit_error", error.to_string()));
                outcomes.push(outcome);
                continue;
            }
        };
        outcome.training_fit_converged = Some(training_fit.converged());
        outcome.training_objective = Some(training_fit.objective());
        // The held-out subjects' marginal objective under the training fit, by the fit's own
        // objective: the declared approximation, or the occasion-aware joint Laplace.
        let evaluation = compile_fitted(package, &training_fit, &held).and_then(
            |(_, fold_plan)| -> Result<(Option<f64>, usize, usize)> {
                match &training_fit {
                    AnyFitResult::SingleLevel(_) => {
                        mantra_engine::agq::evaluate_population_with_approximation(
                            &fold_plan,
                            &held,
                            policy,
                            settings.approximation,
                            None,
                            None,
                        )
                        .map(|e| (e.objective, e.failed_subjects, e.total_subjects))
                    }
                    AnyFitResult::Occasion(_) => {
                        mantra_engine::occasion_population::evaluate_population_occasion_aware(
                            &fold_plan,
                            &held,
                            &mantra_fit::occasion_fit::settings_for(policy),
                        )
                        .map(|e| (e.objective, e.failed_subjects, e.total_subjects))
                    }
                    AnyFitResult::Group(_)
                    | AnyFitResult::GroupChain(_)
                    | AnyFitResult::GroupOccasion(_)
                    | AnyFitResult::SegmentedOccasion(_) => {
                        unreachable!("{NOT_A_CANDIDATE_STRUCTURE}")
                    }
                }
            },
        );
        match evaluation {
            Ok((objective, failed_subjects, total_subjects)) => {
                outcome.held_out_failed_subjects = failed_subjects as u64;
                if failed_subjects == 0 {
                    outcome.held_out_objective = objective;
                }
                if outcome.held_out_objective.is_none() {
                    outcome.failure = Some(failure(
                        "held_out_evaluation_incomplete",
                        format!(
                            "{failed_subjects} of {total_subjects} held-out subjects failed to \
                             evaluate; no objective is summed over a partial fold"
                        ),
                    ));
                }
            }
            Err(error) => {
                outcome.failure = Some(failure("held_out_evaluation_error", error.to_string()));
            }
        }
        fold_results.push(training_fit);
        outcomes.push(outcome);
    }
    let completed = outcomes
        .iter()
        .filter(|o| o.held_out_objective.is_some())
        .count();
    let summed = (completed == outcomes.len() && !outcomes.is_empty())
        .then(|| outcomes.iter().filter_map(|o| o.held_out_objective).sum());
    let output = HeldOut {
        protocol: "held_out_leave_subjects_out".into(),
        objective_name: objective_name.into(),
        folds: outcomes,
        summed_held_out_objective: summed,
        folds_completed: completed as u64,
        assignment_seed: settings.held_out.seed,
    };
    let record = if summed.is_some() {
        StageRecord::completed(output)
    } else {
        let first = output
            .folds
            .iter()
            .find_map(|o| o.failure.clone())
            .map(|f| f.message)
            .unwrap_or_default();
        StageRecord::failed(
            candidate,
            Stage::Objective,
            FailureClass::PredictiveSimulation,
            "held_out_leave_subjects_out",
            "held_out_fold_failed",
            first,
            Some(output),
        )
    };
    (record, fold_results)
}

fn in_sample_npde(
    candidate: &str,
    fitted_plan: &ExecutableModelPlan,
    fitted_model_hash: &str,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    result: &FitResult,
    spec: &NpdeSpec,
) -> (StageRecord<NpdeSummary>, Option<PopulationDiagnostics>) {
    let config = DiagnosticsConfig {
        npde_replicates: spec.replicates,
        npde_seed: Some(spec.seed),
        enable_shash: Some(false),
    };
    match compute_population_diagnostics(
        fitted_plan,
        population,
        fitted_model_hash,
        policy,
        &result.population_evaluation,
        &config,
    ) {
        Ok(diagnostics) => {
            let values: Vec<f64> = diagnostics
                .residuals
                .iter()
                .filter_map(|r| r.npde)
                .collect();
            let mut by_state: BTreeMap<String, u64> = BTreeMap::new();
            for r in diagnostics.residuals.iter().filter(|r| r.npde.is_none()) {
                let state = serde_json::to_value(r.record_state)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default();
                *by_state.entry(state).or_default() += 1;
            }
            let n = values.len() as f64;
            let mean = (n > 0.0).then(|| values.iter().sum::<f64>() / n);
            let variance = mean
                .filter(|_| n > 1.0)
                .map(|m| values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0));
            let summary = NpdeSummary {
                protocol: "in_sample_npde".into(),
                replicates: spec.replicates as u64,
                seed: spec.seed,
                records: diagnostics.residuals.len() as u64,
                records_without_npde: (diagnostics.residuals.len() - values.len()) as u64,
                records_without_npde_by_state: by_state,
                mean,
                variance,
                artifact: crate::candidate_artifact(candidate, "diagnostics"),
            };
            (StageRecord::completed(summary), Some(diagnostics))
        }
        Err(error) => (
            StageRecord::failed(
                candidate,
                Stage::Objective,
                FailureClass::PredictiveSimulation,
                "in_sample_npde",
                "npde_failed",
                error.to_string(),
                None,
            ),
            None,
        ),
    }
}

/// A fit-free error type for the orchestrator's own refusals.
pub fn refuse(message: impl Into<String>) -> mantra_types::MantraError {
    mantra_types::MantraError::Validation(message.into())
}

pub type OrchestratorResult<T> = Result<T>;
