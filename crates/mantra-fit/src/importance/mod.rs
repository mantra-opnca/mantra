//! The importance-sampling evaluation stage (issue #54, `docs/saem.md`; the evaluation-only mode
//! issue #304 scopes): an estimate of the exact marginal likelihood at a point, each subject's
//! integral sampled from a proposal centred at its conditional mode with the conditional
//! covariance the Laplace term's own factor gives (`mantra_engine::importance_sampling`).
//!
//! It is what follows a SAEM stage in a pipeline: SAEM estimates and computes no marginal
//! likelihood; this evaluates one at SAEM's estimates and moves no parameter. It is named
//! `ImportanceSamplingContinuous`, never `LaplaceContinuous`: no Laplace approximation enters the
//! value (the Laplace evaluation only places the proposals), the value is a Monte Carlo estimate
//! with its standard error and its bias reported, and it is qualified only where every subject's
//! weights pass the declared effective-sample-size rule and no draw failed. Population updates
//! from importance draws (importance-sampling EM) are issue #304's and are refused by name.

use mantra_data::SegmentedPopulation;
use mantra_engine::conditional_sampler::subject_whitening;
use mantra_engine::importance_sampling::{
    subject_importance_estimate, ImportanceKey, ImportanceProposal, ImportanceSettings,
    SubjectImportanceEstimate,
};
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::expectation_maximization::SubjectUpdateFailure;
use crate::run_context::FitRunContext;
use crate::{FitConfig, OptimizerKind};

/// The stage's name, as a result and a stage header report it.
pub const IMPORTANCE_SAMPLING_OBJECTIVE: &str = "ImportanceSamplingContinuous";
const ENTRY_POINT: &str = "evaluate_importance_sampling";
const WHAT: &str = "the importance-sampling evaluation stage (issue #54)";
/// The run id of every draw stream of the stage.
const STREAM_RUN: &str = "importance-sampling/v1";

/// The declared rules of the stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceSamplingPolicy {
    pub seed: u64,
    /// Draws per subject.
    pub draws: usize,
    pub proposal: ImportanceProposal,
    /// A multiplier on the proposal's scale: one is the conditional covariance at the mode.
    pub proposal_scale: f64,
    /// The smallest effective sample size of a subject's weights for the estimate to be
    /// qualified.
    pub minimum_effective_sample_size: f64,
    /// Population updates from the draws. Zero, an evaluation at the point given, is the only
    /// value this release runs: importance-sampling EM is issue #304's.
    pub population_updates: usize,
}

impl Default for ImportanceSamplingPolicy {
    fn default() -> Self {
        Self {
            seed: 20_260_054,
            draws: 1000,
            proposal: ImportanceProposal::StudentT {
                degrees_of_freedom: 4.0,
            },
            proposal_scale: 1.0,
            minimum_effective_sample_size: 100.0,
            population_updates: 0,
        }
    }
}

impl ImportanceSamplingPolicy {
    pub(crate) fn settings(&self) -> ImportanceSettings {
        ImportanceSettings {
            draws: self.draws,
            proposal: self.proposal,
            proposal_scale: self.proposal_scale,
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.settings().validate()?;
        if self.population_updates != 0 {
            return Err(MantraError::Unsupported(format!(
                "importance_sampling.population_updates is {}: this stage evaluates the marginal \
                 likelihood at the point it is given and moves no parameter; population updates \
                 from importance draws (importance-sampling EM) are issue #304",
                self.population_updates
            )));
        }
        if !(self.minimum_effective_sample_size.is_finite()
            && self.minimum_effective_sample_size >= 1.0
            && self.minimum_effective_sample_size <= self.draws as f64)
        {
            return Err(MantraError::Validation(format!(
                "importance_sampling.minimum_effective_sample_size must lie between one and the \
                 number of draws ({}), got {}",
                self.draws, self.minimum_effective_sample_size
            )));
        }
        Ok(())
    }
}

/// One subject's estimate beside the Laplace term its proposal was placed by.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceSubject {
    pub subject: SubjectId,
    /// `-ln L_hat`, this subject's term of the objective.
    pub negative_log_likelihood: f64,
    /// The subject's `LaplaceContinuous` term at the same point, for comparison.
    pub laplace_negative_log_likelihood: f64,
    #[serde(flatten)]
    pub estimate: SubjectImportanceEstimate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceEvaluationResult {
    pub objective_name: String,
    /// The evaluator that placed the proposals (each subject's conditional mode and covariance),
    /// and whose value at the same point `laplace_objective` is.
    pub proposal_evaluator: String,
    pub optimizer: String,
    pub metric: String,
    pub rules: ImportanceSamplingPolicy,
    /// The model the likelihood was evaluated at: the stage's start, unchanged.
    #[schemars(with = "serde_json::Value")]
    pub model: ScientificModel,
    /// `-sum_i ln L_hat_i` over every subject. Zero where a subject has no estimate
    /// (`finite_accepted_point` is then false and `failures` names it).
    pub objective: f64,
    /// The standard error of `objective`: the subjects' delta-method errors in quadrature.
    pub standard_error: f64,
    /// By how much `objective` overstates the exact negative log-likelihood in expectation, to
    /// second order: half the sum of the subjects' squared standard errors (the logarithm of an
    /// unbiased estimate is biased down). Reported, never subtracted.
    pub expected_bias: f64,
    /// The proposal evaluator's value at the same point.
    pub laplace_objective: f64,
    /// Every subject has an estimate, no draw failed and every subject's effective sample size
    /// is at least the declared minimum.
    pub qualified: bool,
    /// Why not, where it is not.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unqualified: Vec<String>,
    pub converged: bool,
    pub stop: String,
    pub finite_accepted_point: bool,
    pub total_subjects: usize,
    pub draws_per_subject: usize,
    pub failed_draws: usize,
    pub zero_weight_draws: usize,
    pub smallest_effective_sample_size: f64,
    /// The subjects with no estimate: no conditional covariance to place a proposal by, or no
    /// draw with a weight.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SubjectUpdateFailure>,
    pub subjects: Vec<ImportanceSubject>,
    pub boundary_diagnostics: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<mantra_types::ExecutionProvenance>,
}

/// Evaluates `ImportanceSamplingContinuous` at `initial` (see the module doc). `config` must
/// declare that objective; the rules are `config.importance_sampling`'s.
pub fn evaluate_importance_sampling(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<ImportanceEvaluationResult> {
    crate::population_prior::require_read_by(config, ENTRY_POINT)?;
    crate::model_events_support::check_model_events_fit_on(
        OptimizerKind::ImportanceSampling,
        initial,
        config,
        ENTRY_POINT,
    )?;
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        evaluate_in_region(initial, population, policy, config)
    })?
}

#[allow(clippy::too_many_lines)]
fn evaluate_in_region(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<ImportanceEvaluationResult> {
    crate::first_order::validate_population_objective(OptimizerKind::ImportanceSampling, config)?;
    policy.generic_ode_solver.tolerances.validate()?;
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    let initial = bound.as_ref();
    crate::catalog::validate_plan_structure(initial, ENTRY_POINT)?;
    // What the observation term and a single subject-level prior block do not cover.
    mantra_engine::reject_population_mixture_for_fitting(initial, WHAT)?;
    mantra_engine::reject_occasion_level_random_effects(initial, WHAT)?;
    mantra_engine::reject_group_level_random_effects(initial, WHAT)?;
    mantra_engine::reject_iov_lumped(initial, WHAT)?;
    mantra_engine::reject_frem_covariate_density(initial, WHAT)?;
    mantra_engine::reject_non_subject_residual_effect_bindings(initial, WHAT)?;
    if initial.omega_held.iter().any(|group| group.zero) {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: a held-zero random effect has no whitened conditional mode to centre a \
             proposal at"
        )));
    }
    let rules = config.importance_sampling.clone().unwrap_or_default();
    rules.validate()?;
    // The proposals' placement: each subject's conditional mode and the covariance the Laplace
    // term's own factor gives, with a failed subject named rather than failing the evaluation.
    let mut stage_policy = policy.clone();
    stage_policy.retain_conditional_covariance = true;
    stage_policy.capture_subject_failures = true;
    stage_policy.retry_captured_subjects = true;
    let run = FitRunContext::start(initial, population, &stage_policy, config)?;
    let evaluation = &run.evaluation;
    let whitening = subject_whitening(initial)?;
    let settings = rules.settings();
    let solver = stage_policy.generic_ode_solver;
    let key = ImportanceKey {
        seed: rules.seed,
        run: STREAM_RUN,
        iteration: 0,
    };
    let indices: Vec<usize> = (0..population.subjects.len()).collect();
    let estimates = mantra_exec::map(Axis::Subject, &indices, |&i| {
        let subject = &population.subjects[i];
        let failed = |stage: &str, message: String| SubjectUpdateFailure {
            subject: subject.subject.clone(),
            stage: stage.into(),
            message,
        };
        let found = evaluation
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject);
        let placed = found.and_then(|s| {
            Some((
                s.eta_whitened.as_ref()?,
                s.conditional_covariance_whitened.as_ref()?,
                s.laplace_nll,
            ))
        });
        let Some((centre, covariance, laplace)) = placed else {
            return Err(
                match evaluation
                    .failures
                    .iter()
                    .find(|f| f.subject == subject.subject)
                {
                    Some(failure) => failed(
                        &format!("{:?}", failure.stage).to_lowercase(),
                        failure.message.clone(),
                    ),
                    None => failed(
                        "conditional_covariance",
                        "the evaluation kept no whitened mode or conditional covariance to place \
                         a proposal by"
                            .into(),
                    ),
                },
            );
        };
        let plan = mantra_engine::covariates::bind_subject_covariates(initial, subject)
            .map_err(|e| failed("covariate_binding", e.to_string()))?;
        let plan = plan.as_ref().unwrap_or(initial);
        let estimate = subject_importance_estimate(
            plan, subject, &whitening, centre, covariance, key, &settings, solver,
        )
        .map_err(|e| failed("importance_weights", e.to_string()))?;
        Ok(ImportanceSubject {
            subject: subject.subject.clone(),
            negative_log_likelihood: -estimate.log_likelihood,
            laplace_negative_log_likelihood: laplace,
            estimate,
        })
    });
    let order = stage_policy.execution.reduction();
    let mut objective = Accumulator::scalar(order);
    let mut variance = Accumulator::scalar(order);
    let mut subjects = Vec::new();
    let mut failures = Vec::new();
    for outcome in estimates {
        match outcome {
            Ok(subject) => {
                objective.add(&subject.negative_log_likelihood);
                variance.add(&(subject.estimate.standard_error * subject.estimate.standard_error));
                subjects.push(subject);
            }
            Err(failure) => failures.push(failure),
        }
    }
    let variance = variance.finish();
    let finite_accepted_point = failures.is_empty();
    let objective = if finite_accepted_point {
        objective.finish()
    } else {
        0.0
    };
    let failed_draws: usize = subjects.iter().map(|s| s.estimate.failed_draws).sum();
    let zero_weight_draws: usize = subjects.iter().map(|s| s.estimate.zero_weight_draws).sum();
    let smallest = subjects
        .iter()
        .map(|s| s.estimate.effective_sample_size)
        .fold(f64::INFINITY, f64::min);
    let mut unqualified = Vec::new();
    if !failures.is_empty() {
        unqualified.push(format!(
            "{} of {} subjects have no estimate",
            failures.len(),
            population.subjects.len()
        ));
    }
    if failed_draws > 0 {
        unqualified.push(format!(
            "{failed_draws} draws failed numerically; each stays in its subject's denominator \
             with no weight"
        ));
    }
    let thin: Vec<&ImportanceSubject> = subjects
        .iter()
        .filter(|s| s.estimate.effective_sample_size < rules.minimum_effective_sample_size)
        .collect();
    if let Some(worst) = thin.iter().min_by(|a, b| {
        a.estimate
            .effective_sample_size
            .total_cmp(&b.estimate.effective_sample_size)
    }) {
        unqualified.push(format!(
            "{} subjects have an effective sample size below {} (the smallest, {:.1}, is subject \
             {}'s)",
            thin.len(),
            rules.minimum_effective_sample_size,
            worst.estimate.effective_sample_size,
            worst.subject.0
        ));
    }
    let mut boundary_diagnostics = vec![format!(
        "{IMPORTANCE_SAMPLING_OBJECTIVE} is a Monte Carlo estimate of the exact marginal \
         likelihood at the point given: no parameter was moved and no stationarity test applied"
    )];
    boundary_diagnostics.extend(
        unqualified
            .iter()
            .map(|why| format!("{IMPORTANCE_SAMPLING_OBJECTIVE} is not qualified: {why}")),
    );
    Ok(ImportanceEvaluationResult {
        objective_name: IMPORTANCE_SAMPLING_OBJECTIVE.into(),
        proposal_evaluator: evaluation.objective_name.clone(),
        optimizer: OptimizerKind::ImportanceSampling.name().into(),
        metric: "none: an evaluation at the point given".into(),
        model: initial.model.clone(),
        objective,
        standard_error: variance.sqrt(),
        expected_bias: 0.5 * variance,
        laplace_objective: run.likelihood_objective(),
        qualified: unqualified.is_empty(),
        unqualified,
        converged: false,
        stop: "evaluation_only".into(),
        finite_accepted_point,
        total_subjects: population.subjects.len(),
        draws_per_subject: rules.draws,
        failed_draws,
        zero_weight_draws,
        smallest_effective_sample_size: if smallest.is_finite() { smallest } else { 0.0 },
        failures,
        subjects,
        boundary_diagnostics,
        held: initial.held_parameter_request(),
        execution: (!policy.execution.is_default()).then(|| policy.execution.provenance()),
        rules,
    })
}
