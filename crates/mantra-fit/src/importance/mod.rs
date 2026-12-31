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
//!
//! Issue #304 adds, on request (`diagnostics`, off by default so an evaluation that does not ask
//! keeps its bytes), what an effective sample size cannot show: the Pareto `k` of each subject's
//! weights, and two probes, each the same estimate repeated on its own stream with one thing
//! changed (a heavier tail; the proposal centred at the weights' own mean), reported as a
//! difference with its standard error. A population prior is read as an added term, as every
//! fitter reads one: the objective is then `map(ImportanceSamplingContinuous)`.

mod arms;

pub use arms::ImportanceClassEstimate;
use mantra_data::SegmentedPopulation;
use mantra_engine::conditional_sampler::subject_whitening;
use mantra_engine::importance_sampling::{
    draw_subjects, pareto_k_hat, pareto_k_threshold, ImportanceKey, ImportanceProposal,
    ImportanceSettings, ProposalSampler, SubjectImportanceDraws, SubjectImportanceEstimate,
};
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::expectation_maximization::occasion_replicas::OccasionReplicas;
use crate::expectation_maximization::SubjectUpdateFailure;
use crate::held_zero_form::HeldAtZero;
use crate::run_context::FitRunContext;
use crate::{FitConfig, OptimizerKind};

/// The stage's name, as a result and a stage header report it.
pub const IMPORTANCE_SAMPLING_OBJECTIVE: &str = "ImportanceSamplingContinuous";
const ENTRY_POINT: &str = "evaluate_importance_sampling";
const WHAT: &str = "the importance-sampling evaluation stage (issue #54)";
/// The run id of every draw stream of the stage.
const STREAM_RUN: &str = "importance-sampling/v1";
/// The run ids of the probes' streams: each its own, so a probe shares no draw with the estimate.
const TAIL_PROBE_RUN: &str = "importance-sampling/v1/tail-probe";
const MODE_PROBE_RUN: &str = "importance-sampling/v1/mode-probe";

/// The tail probe: the estimate repeated with a Student's t proposal of fewer degrees of freedom.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TailProbe {
    /// More than two, and fewer than the estimate's own proposal has where it is a Student's t.
    pub degrees_of_freedom: f64,
}

/// What an evaluation reports beyond its estimate (issue #304). Off by default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceDiagnosticsRequest {
    /// Each subject's Pareto `k` of its weights, against `min(1 - 1/log10 S, 0.7)`.
    #[serde(default)]
    pub pareto_k: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_probe: Option<TailProbe>,
    /// The estimate repeated with each subject's proposal centred at its weights' own mean.
    #[serde(default)]
    pub mode_probe: bool,
}

impl ImportanceDiagnosticsRequest {
    fn is_off(&self) -> bool {
        *self == Self::default()
    }
}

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
    /// value this stage runs: importance-sampling EM is the `importance-em` optimizer.
    pub population_updates: usize,
    /// Diagnostics beyond the estimate (issue #304); none by default.
    #[serde(default, skip_serializing_if = "ImportanceDiagnosticsRequest::is_off")]
    pub diagnostics: ImportanceDiagnosticsRequest,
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
            diagnostics: ImportanceDiagnosticsRequest::default(),
        }
    }
}

/// A probe's outcome for one subject.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProbeOutcome {
    Estimated {
        /// The probe's `-ln L_hat`.
        negative_log_likelihood: f64,
        /// The probe's value minus the estimate's.
        difference: f64,
        /// The difference's standard error: the two independent estimates' in quadrature.
        standard_error: f64,
    },
    /// The probe has no estimate (every draw without a weight, or no proposal).
    Failed { message: String },
}

/// What a subject's diagnostics found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceSubjectDiagnostics {
    /// The Pareto `k` of the subject's weights; none where the tail cannot be fitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_probe: Option<ProbeOutcome>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_probe: Option<ProbeOutcome>,
}

/// A probe over the population.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProbeSummary {
    /// The probe's objective minus the estimate's, over the subjects both estimated.
    pub objective_difference: f64,
    /// Its standard error: every such subject's difference error in quadrature.
    pub standard_error: f64,
    /// Subjects whose probe differs from the estimate by more than four of its standard errors.
    pub subjects_beyond_four_standard_errors: Vec<SubjectId>,
    /// Subjects the probe could not estimate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_subjects: Vec<SubjectId>,
}

/// What the requested diagnostics found over the population.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceDiagnosticsSummary {
    /// `min(1 - 1/log10 S, 0.7)` for the declared draws, where Pareto `k` was asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto_k_threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub largest_pareto_k: Option<f64>,
    /// Subjects whose `k` exceeds the threshold or could not be fitted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subjects_above_pareto_threshold: Vec<SubjectId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_probe: Option<ProbeSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_probe: Option<ProbeSummary>,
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
                 from importance draws are the importance-em optimizer's (issue #304)",
                self.population_updates
            )));
        }
        if let Some(probe) = self.diagnostics.tail_probe {
            let heavier = match self.proposal {
                ImportanceProposal::StudentT { degrees_of_freedom } => {
                    probe.degrees_of_freedom < degrees_of_freedom
                }
                ImportanceProposal::Normal => true,
            };
            if !(probe.degrees_of_freedom.is_finite() && probe.degrees_of_freedom > 2.0 && heavier)
            {
                return Err(MantraError::Validation(format!(
                    "importance_sampling.diagnostics.tail_probe.degrees_of_freedom must exceed two \
                     and be fewer than the proposal's own, got {}",
                    probe.degrees_of_freedom
                )));
            }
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
    /// The subject's `LaplaceContinuous` term at the same point, for comparison. Absent where the
    /// subject has none and its proposal is the prior (a plan with `model_events` only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace_negative_log_likelihood: Option<f64>,
    #[serde(flatten)]
    pub estimate: SubjectImportanceEstimate,
    /// On a population mixture (issue #308), each class's own integral behind the estimate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub classes: Vec<ImportanceClassEstimate>,
    /// What the requested diagnostics found for this subject (issue #304).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<ImportanceSubjectDiagnostics>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceEvaluationResult {
    pub objective_name: String,
    /// The evaluator that placed the proposals (each subject's conditional mode and covariance),
    /// and whose value at the same point `laplace_objective` is.
    pub proposal_evaluator: String,
    /// The population prior read as an added term (issue #202): `objective` is then the estimate
    /// plus the prior's negative log density, `map(ImportanceSamplingContinuous)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<Box<crate::population_prior::PopulationPriorRecord>>,
    /// What the requested diagnostics found (issue #304).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<ImportanceDiagnosticsSummary>,
    pub optimizer: String,
    pub metric: String,
    pub rules: ImportanceSamplingPolicy,
    /// The model the likelihood was evaluated at: the stage's start, unchanged.
    #[schemars(with = "serde_json::Value")]
    pub model: ScientificModel,
    /// `-sum_i ln L_hat_i` over every subject, plus a population prior's negative log density
    /// where one is declared. Zero where a subject has no estimate (`finite_accepted_point` is
    /// then false and `failures` names it).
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
    /// The single-level form the stage ran on, where the plan has occasion effects (issue #308):
    /// `model` is in the package's own form, the stage's trace and effects are in this one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_level_form: Option<String>,
    /// Where random effects are held at zero (issue #494), that the evaluation ran on the model
    /// without them: `model` is in the package's own form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_zero_form: Option<String>,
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
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    // Issue #494: a plan with effects held at zero is evaluated without them.
    if let Some(held) = HeldAtZero::of(&bound, config)? {
        let result = evaluate_importance_sampling(held.plan(), population, policy, &held.config)?;
        return held.importance(result);
    }
    // Issue #308: a plan with occasion effects runs in its single-level form.
    if let Some(form) = OccasionReplicas::of(&bound, population, policy, WHAT)? {
        let threads = policy.num_threads;
        let mut result =
            mantra_engine::prepared::region(&form.population.subjects, threads, || {
                evaluate_in_region(Some(&bound), &form.plan, &form.population, policy, config)
            })??;
        // An evaluation moves no parameter.
        result.model = bound.model.clone();
        result.single_level_form = Some(form.note());
        return Ok(result);
    }
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        evaluate_in_region(None, initial, population, policy, config)
    })?
}

/// The draws held together where a batch back end takes them, over the subjects of a group.
const DRAWS_AT_ONCE: usize = 1 << 20;

#[allow(clippy::too_many_lines)]
pub(crate) fn evaluate_in_region(
    named: Option<&ExecutableModelPlan>,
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
    // What the integrals over a subject's own effects do not cover. A FREM subject's observed
    // covariates are part of the integrand, and a mixture's classes (a FREM cell table's among
    // them) an integral each (issue #308).
    mantra_engine::reject_free_omega_sigma_reads(initial, WHAT)?;
    mantra_engine::reject_occasion_level_random_effects(initial, WHAT)?;
    mantra_engine::reject_group_level_random_effects(initial, WHAT)?;
    mantra_engine::reject_non_subject_residual_effect_bindings(initial, WHAT)?;
    let rules = config.importance_sampling.clone().unwrap_or_default();
    rules.validate()?;
    let exact = initial.eta_dimension() == 0;
    if exact && !rules.diagnostics.is_off() {
        return Err(MantraError::Validation(format!(
            "{WHAT}: `importance_sampling.diagnostics` examines a proposal, and a model with no \
             random effect has no integral to propose draws for: its likelihood is exact"
        )));
    }
    // The proposals' placement: each subject's conditional mode and the covariance the Laplace
    // term's own factor gives, with a failed subject named rather than failing the evaluation.
    let mut stage_policy = policy.clone();
    stage_policy.retain_conditional_covariance = true;
    stage_policy.capture_subject_failures = true;
    stage_policy.retry_captured_subjects = true;
    let run = FitRunContext::start_evaluation(
        named.unwrap_or(initial),
        initial,
        population,
        &stage_policy,
        config,
    )?;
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
    let prior = prior_proposal(initial);
    // With no random effect a subject's marginal likelihood is its records' likelihood, which the
    // evaluation above has already read: one point with all the weight, and no Monte Carlo error.
    let exact_of = |i: usize| {
        let id = &population.subjects[i].subject;
        let found = evaluation.subjects.iter().find(|s| s.subject == *id);
        match found {
            Some(found) => Ok(ImportanceSubject {
                subject: id.clone(),
                negative_log_likelihood: found.laplace_nll,
                laplace_negative_log_likelihood: Some(found.laplace_nll),
                estimate: SubjectImportanceEstimate {
                    log_likelihood: -found.laplace_nll,
                    standard_error: 0.0,
                    effective_sample_size: 1.0,
                    largest_normalized_weight: 1.0,
                    draws: 1,
                    zero_weight_draws: 0,
                    failed_draws: 0,
                    first_failure: None,
                },
                classes: Vec::new(),
                diagnostics: None,
            }),
            None => {
                let failure = evaluation.failures.iter().find(|f| f.subject == *id);
                Err(SubjectUpdateFailure {
                    subject: id.clone(),
                    stage: "likelihood".into(),
                    message: failure.map_or_else(
                        || "the evaluation returned no likelihood".into(),
                        |failure| failure.message.clone(),
                    ),
                })
            }
        }
    };
    let estimate_of = |i: usize, drawn: Option<SubjectImportanceDraws>| {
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
        let placed = found
            .and_then(|s| Some((arms::placements(s)?, Some(s.laplace_nll))))
            .or_else(|| Some((vec![arms::prior_placement(prior.as_ref()?)], None)));
        let Some((placed, laplace)) = placed else {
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
        let id = subject.subject.0.as_str();
        let arms = arms::arms(plan, &whitening, &placed)
            .map_err(|e| failed("covariate_binding", e.to_string()))?;
        let centres: Vec<&[f64]> = placed.iter().map(|p| p.centre).collect();
        let draw_with = |run: &str, centres: &[&[f64]], settings: &ImportanceSettings| {
            arms::draw(
                &arms,
                centres,
                subject,
                ImportanceKey { run, ..key },
                solver,
                settings,
            )
        };
        let draws = drawn
            .map_or_else(
                || draw_with(STREAM_RUN, &centres, &settings),
                |drawn| Ok(vec![drawn]),
            )
            .map_err(|e| failed("importance_weights", e.to_string()))?;
        let (estimate, classes) = arms::estimate(&arms, &draws, id)
            .map_err(|e| failed("importance_weights", e.to_string()))?;
        let request = rules.diagnostics;
        let diagnostics = (!request.is_off()).then(|| {
            let probe =
                |run: &str, centres: &[&[f64]], settings: &ImportanceSettings| match draw_with(
                    run, centres, settings,
                )
                .and_then(|probe| arms::estimate(&arms, &probe, id))
                {
                    Ok((probe, _)) => ProbeOutcome::Estimated {
                        negative_log_likelihood: -probe.log_likelihood,
                        difference: estimate.log_likelihood - probe.log_likelihood,
                        standard_error: (probe.standard_error * probe.standard_error
                            + estimate.standard_error * estimate.standard_error)
                            .sqrt(),
                    },
                    Err(error) => ProbeOutcome::Failed {
                        message: error.to_string(),
                    },
                };
            let log_weights = arms::log_weights(&arms, &draws);
            ImportanceSubjectDiagnostics {
                pareto_k: if request.pareto_k {
                    pareto_k_hat(&log_weights)
                } else {
                    None
                },
                tail_probe: request.tail_probe.map(|tail| {
                    let heavier = ImportanceSettings {
                        proposal: ImportanceProposal::StudentT {
                            degrees_of_freedom: tail.degrees_of_freedom,
                        },
                        ..settings
                    };
                    probe(TAIL_PROBE_RUN, &centres, &heavier)
                }),
                mode_probe: request.mode_probe.then(|| {
                    // Each integral's weights' own mean: a proposal centred where the integrand's
                    // mass is rather than at its mode.
                    let means = arms::weighted_means(&centres, &draws);
                    let means: Vec<&[f64]> = means.iter().map(Vec::as_slice).collect();
                    probe(MODE_PROBE_RUN, &means, &settings)
                }),
            }
        });
        Ok(ImportanceSubject {
            subject: subject.subject.clone(),
            negative_log_likelihood: -estimate.log_likelihood,
            laplace_negative_log_likelihood: laplace,
            classes,
            estimate,
            diagnostics,
        })
    };
    let estimates: Vec<_> = if exact {
        indices.iter().map(|&i| exact_of(i)).collect()
    } else if mantra_engine::ode_batch::is_installed() {
        // Subjects a group at a time: their draws go to the back end together.
        let mut estimates = Vec::with_capacity(indices.len());
        let group = (DRAWS_AT_ONCE / settings.draws.max(1)).max(1);
        for group in indices.chunks(group) {
            let bound = mantra_exec::map(Axis::Subject, group, |&i| {
                let subject = &population.subjects[i];
                mantra_engine::covariates::bind_subject_covariates(initial, subject)
            });
            // A subject with no proposal or no plan draws nothing here and is named below.
            let (mut places, mut subjects, mut samples) = (Vec::new(), Vec::new(), Vec::new());
            for (place, (&i, bound)) in group.iter().zip(&bound).enumerate() {
                let subject = &population.subjects[i];
                let found = evaluation
                    .subjects
                    .iter()
                    .find(|s| s.subject == subject.subject);
                let sampler = found.and_then(|s| {
                    ProposalSampler::new(
                        whitening.dimension(),
                        s.eta_whitened.as_ref()?,
                        s.conditional_covariance_whitened.as_ref()?,
                        key,
                        &settings,
                        subject.subject.0.as_str(),
                    )
                    .ok()
                });
                if let (Some(sampler), Ok(bound)) = (sampler, bound) {
                    places.push(place);
                    subjects.push((bound.as_ref().unwrap_or(initial), subject));
                    samples.push((sampler, SubjectImportanceDraws::default()));
                }
            }
            draw_subjects(&subjects, &whitening, solver, settings.draws, &mut samples)?;
            let mut drawn: Vec<_> = group.iter().map(|_| None).collect();
            for (place, (_, draws)) in places.into_iter().zip(samples) {
                drawn[place] = Some(draws);
            }
            let places: Vec<usize> = (0..group.len()).collect();
            estimates.extend(mantra_exec::map(Axis::Subject, &places, |&place| {
                estimate_of(group[place], drawn[place].clone())
            }));
        }
        estimates
    } else {
        mantra_exec::map(Axis::Subject, &indices, |&i| estimate_of(i, None))
    };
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
    let likelihood = if finite_accepted_point {
        objective.finish()
    } else {
        0.0
    };
    // A population prior, read once at the point evaluated, outside every likelihood routine.
    let population_prior = match &run.prior {
        Some(prior) => Some(Box::new(prior.resolved.record(
            IMPORTANCE_SAMPLING_OBJECTIVE,
            likelihood,
            &prior.factor_values_at(initial)?,
        ))),
        None => None,
    };
    let objective = match &population_prior {
        Some(record) if finite_accepted_point => record.components.total,
        _ => likelihood,
    };
    let diagnostics =
        (!rules.diagnostics.is_off()).then(|| diagnostics_summary(&rules, &subjects, order));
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
        .filter(|s| {
            !exact && s.estimate.effective_sample_size < rules.minimum_effective_sample_size
        })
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
    let mut boundary_diagnostics = vec![if exact {
        format!(
            "the model has no random effect, so {IMPORTANCE_SAMPLING_OBJECTIVE} is {} itself: \
             evaluated once per subject and not sampled, no parameter was moved and no stationarity test applied",
            mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME
        )
    } else {
        format!(
            "{IMPORTANCE_SAMPLING_OBJECTIVE} is a Monte Carlo estimate of the exact marginal \
             likelihood at the point given: no parameter was moved and no stationarity test applied"
        )
    }];
    let by_prior: Vec<&str> = subjects
        .iter()
        .filter(|s| s.laplace_negative_log_likelihood.is_none())
        .map(|s| s.subject.0.as_str())
        .collect();
    if !by_prior.is_empty() {
        boundary_diagnostics.push(format!(
            "{} of {} subjects have no Laplace term here (a model-triggered event makes their \
             density jump) and were drawn from the prior's own location and scale: {}",
            by_prior.len(),
            population.subjects.len(),
            by_prior.join(", ")
        ));
    }
    boundary_diagnostics.extend(
        unqualified
            .iter()
            .map(|why| format!("{IMPORTANCE_SAMPLING_OBJECTIVE} is not qualified: {why}")),
    );
    Ok(ImportanceEvaluationResult {
        single_level_form: None,
        held_zero_form: None,
        objective_name: IMPORTANCE_SAMPLING_OBJECTIVE.into(),
        proposal_evaluator: evaluation.objective_name.clone(),
        population_prior,
        diagnostics,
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
        draws_per_subject: if exact { 1 } else { rules.draws },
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

/// The proposal of a subject with no conditional mode, as a whitened centre and covariance: the
/// prior's own. Only on a plan with `model_events`, whose rules make a subject's density jump, so
/// that a mode search can end where there is no curvature to scale a proposal by. An importance
/// estimate is unbiased under any proposal that covers the prior; what this one costs is
/// effective sample size, which is reported. Everywhere else, and on a mixture, a subject without
/// a mode stays a named failure.
pub(crate) fn prior_proposal(plan: &ExecutableModelPlan) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    if plan.model_events.is_empty() || plan.population_mixture.is_some() {
        return None;
    }
    let q = subject_whitening(plan).ok()?.dimension();
    let identity = (0..q)
        .map(|a| (0..q).map(|b| f64::from(u8::from(a == b))).collect())
        .collect();
    Some((vec![0.0; q], identity))
}

/// What the requested diagnostics found over the subjects that have an estimate.
fn diagnostics_summary(
    rules: &ImportanceSamplingPolicy,
    subjects: &[ImportanceSubject],
    order: mantra_types::ReductionOrder,
) -> ImportanceDiagnosticsSummary {
    let request = rules.diagnostics;
    let found = |s: &ImportanceSubject| {
        s.diagnostics
            .clone()
            .unwrap_or(ImportanceSubjectDiagnostics {
                pareto_k: None,
                tail_probe: None,
                mode_probe: None,
            })
    };
    let (mut threshold, mut largest, mut above) = (None, None, Vec::new());
    if request.pareto_k {
        let limit = pareto_k_threshold(rules.draws);
        threshold = Some(limit);
        for subject in subjects {
            match found(subject).pareto_k {
                Some(k) => {
                    largest = Some(largest.map_or(k, |l: f64| l.max(k)));
                    if k > limit {
                        above.push(subject.subject.clone());
                    }
                }
                None => above.push(subject.subject.clone()),
            }
        }
    }
    let summarize = |pick: &dyn Fn(&ImportanceSubjectDiagnostics) -> Option<ProbeOutcome>| {
        let mut difference = Accumulator::scalar(order);
        let mut variance = Accumulator::scalar(order);
        let (mut beyond, mut failed) = (Vec::new(), Vec::new());
        for subject in subjects {
            match pick(&found(subject)) {
                Some(ProbeOutcome::Estimated {
                    difference: d,
                    standard_error,
                    ..
                }) => {
                    difference.add(&d);
                    variance.add(&(standard_error * standard_error));
                    if d.abs() > 4.0 * standard_error {
                        beyond.push(subject.subject.clone());
                    }
                }
                Some(ProbeOutcome::Failed { .. }) | None => failed.push(subject.subject.clone()),
            }
        }
        ProbeSummary {
            objective_difference: difference.finish(),
            standard_error: variance.finish().sqrt(),
            subjects_beyond_four_standard_errors: beyond,
            failed_subjects: failed,
        }
    };
    ImportanceDiagnosticsSummary {
        pareto_k_threshold: threshold,
        largest_pareto_k: largest,
        subjects_above_pareto_threshold: above,
        tail_probe: request
            .tail_probe
            .map(|_| summarize(&|d| d.tail_probe.clone())),
        mode_probe: request
            .mode_probe
            .then(|| summarize(&|d| d.mode_probe.clone())),
    }
}
