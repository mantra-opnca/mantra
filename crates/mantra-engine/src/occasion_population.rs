//! Occasion-aware population objective (issue #52 Stage 2, RQ2–RQ4): the sum over subjects of each
//! subject's occasion-aware Laplace NLL, at the plan's own θ, Ω and Π, under one declared latent
//! treatment. This is evaluation only. It has no derivatives with respect to θ, Ω or Π, and fitting
//! with a Π block remains Stage 4; the variance-component evidence searches (ω, π) outside it.
//!
//! Subjects run in parallel but are reduced in subject order, so the objective is bitwise identical
//! for any thread count. A subject whose evaluation errors is reported and leaves the objective
//! undefined; a non-converged subject keeps its value in the sum and is counted, never dropped.

use mantra_data::SegmentedPopulation;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::composed_latent_treatment::{
    evaluate_subject_occasion_aware_composed, CarryOverTreatment, ComposedCarrier,
    ComposedLatentTreatmentPolicy, ComposedLatentTreatmentResult,
};
use crate::occasion_execution::{
    evaluate_subject_occasion_aware_laplace_detailed_and_period, KappaCoordinateProvenance,
};
use crate::occasions::{build_subject_period_schedule, build_subject_schedule};
use std::collections::BTreeMap;

/// Warm-start seeds for each subject's occasion-aware mode search (issue #52 Stage 4): the last
/// accepted full-width mode `[eta; kappa_group_0; ...]` per subject, the `(eta, kappa)` sibling of
/// the eta-only `crate::SubjectModeCache`. Every Stage 2 evaluation cold-started from zero; an outer
/// optimizer re-evaluating the same subjects at nearby population parameters reuses the last mode
/// instead. Only the `JointLaplace` treatment consumes it — the composed pipeline's screened and
/// truncated searches run in their own reduced coordinates and keep their cold starts.
#[derive(Debug, Clone, Default)]
pub struct OccasionSubjectModeCache {
    modes: BTreeMap<SubjectId, Vec<f64>>,
}

impl OccasionSubjectModeCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn seed_for(&self, subject: &SubjectId) -> Option<&[f64]> {
        self.modes.get(subject).map(Vec::as_slice)
    }

    pub fn record(&mut self, subject: SubjectId, mode: Vec<f64>) {
        self.modes.insert(subject, mode);
    }

    /// Records every evaluated subject's mode from a population evaluation; failed subjects keep
    /// whatever seed they had.
    pub fn record_from_evaluation(&mut self, evaluation: &OccasionPopulationEvaluation) {
        for outcome in &evaluation.subjects {
            if let OccasionSubjectOutcome::Evaluated(subject) = outcome {
                self.record(subject.subject.clone(), subject.mode.clone());
            }
        }
    }

    pub fn len(&self) -> usize {
        self.modes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modes.is_empty()
    }
}

/// Decision Gate 1's population carry-over budget, in nats (issue #52).
///
/// It is an absolute number, not one scaled by the cohort size, because what it protects — the
/// population objective's comparability between two parameter values, against a likelihood-ratio
/// resolution of order a nat — does not scale with the number of subjects either.
///
/// It bounds *honestly estimated* accumulated error, and only that: at `π = 0.57` on 60 subjects it
/// brought a +0.138 nat offset to +0.041 for 7 re-runs. It does **not** catch a far root, whose
/// estimate is small by construction (+27.58 nats became +27.53) — that is the mode guard's job,
/// and neither guard substitutes for the other.
pub const PRODUCTION_POPULATION_CARRY_OVER_BUDGET_NATS: f64 = 0.1;

/// The latent treatment every subject is evaluated under.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OccasionPopulationTreatment {
    /// Full-width `joint_laplace`.
    JointLaplace,
    /// The composed pipeline, with an explicit policy
    /// ([`ComposedLatentTreatmentPolicy::production`] is Decision Gate 1's).
    Composed(ComposedLatentTreatmentPolicy),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OccasionPopulationSettings {
    pub treatment: OccasionPopulationTreatment,
    /// Gradient-norm tolerance of each subject's mode search.
    pub tolerance: f64,
    pub max_iterations: usize,
    pub generic_ode_solver: GenericOdeSolverPolicy,
    /// A ceiling, in nats, on the estimated carry-over error the *population* objective may carry
    /// from kept `block_elimination` results. `None` applies no population-level guard.
    ///
    /// A per-subject tolerance cannot bound this: it admits each subject on its own, and the
    /// accepted errors then add up over however many subjects the cohort has
    /// (`validation/iov/README.md` §6). When the total exceeds the budget, the subjects with the
    /// largest estimated error are re-evaluated on the full-width carrier, worst first, until the
    /// remaining total is within it. Only composed treatments have anything to guard.
    pub population_carry_over_budget: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionSubjectEvaluation {
    pub subject: SubjectId,
    pub group_count: usize,
    /// Full width `[eta; kappa_group_0; ...]` at whichever treatment was run (issue #52 Stage 3):
    /// retained for both treatments, not only `Composed` (which also carries its own copy on
    /// `composed`), since Stage 3's population-level candidates need every subject's kappa mode
    /// regardless of which Stage 2 treatment produced it.
    pub mode: Vec<f64>,
    /// Diagonal of the posterior covariance at `mode`, same order as `mode`.
    pub posterior_variance: Vec<f64>,
    pub kappa_coordinate_provenance: Vec<KappaCoordinateProvenance>,
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    /// The `logdet(H)` inside `laplace_nll` (`conditional_nll + 0.5*logdet - 0.5*n*ln 2π`), the
    /// same quantity `SubjectEvaluation::hessian_log_determinant` reports for the plain path.
    /// Under `Composed` it is the chosen carrier's own: the arrow form of the truncated Hessian
    /// for block elimination, the reduced problem's after structural marginalization. `None` for
    /// results written before it was reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hessian_log_determinant: Option<f64>,
    pub iterations: usize,
    pub converged: bool,
    /// The composed result in full, for the composed treatment.
    pub composed: Option<ComposedLatentTreatmentResult>,
    /// `laplace_nll` decomposed into each endpoint's data term at the joint mode, the prior by
    /// level (subject, occasion, period) and the Laplace correction (issue #225). Absent on an
    /// evaluation written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::SubjectObjectiveDecomposition>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionSubjectFailure {
    pub subject: SubjectId,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum OccasionSubjectOutcome {
    Evaluated(Box<OccasionSubjectEvaluation>),
    Failed(OccasionSubjectFailure),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionPopulationEvaluation {
    /// `Σ laplace_nll` over every subject; `None` when any subject failed.
    pub objective: Option<f64>,
    pub total_subjects: usize,
    pub evaluated_subjects: usize,
    pub failed_subjects: usize,
    /// Evaluated subjects whose mode search did not converge (their values are in the sum).
    pub non_converged_subjects: usize,
    /// Composed subjects whose reported value came from the full-width fallback.
    pub fallback_subjects: usize,
    /// `Σ |estimated nats error|` over the kept block results, before any budget pass — the
    /// population-level counterpart of the per-subject check. Reported whether or not a budget is
    /// set, and `0.0` when nothing kept a block result.
    pub estimated_carry_over_error_nats: f64,
    /// The same sum after the budget pass; equal to `estimated_carry_over_error_nats` when no
    /// budget was set or none was needed.
    pub estimated_carry_over_error_nats_after_budget: f64,
    /// Subjects the budget pass re-evaluated on the full-width carrier.
    pub budget_reruns: usize,
    /// Subjects that kept a block result the policy never asked for a nats estimate of, so the two
    /// sums above do not account for them. Non-zero only under
    /// `CarryOverCheck::NormalizedSensitivity`, where a population budget cannot bound anything.
    pub unestimated_block_subjects: usize,
    /// One outcome per subject, in subject order.
    pub subjects: Vec<OccasionSubjectOutcome>,
    /// Identity of the model and events this evaluation was produced from; stamped by the CLI
    /// (see [`crate::EvaluationSource`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<crate::EvaluationSource>,
    /// `objective` decomposed (issue #225), summed in subject order as `objective` is. Absent on
    /// an evaluation written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::PopulationObjectiveDecomposition>>,
}

/// One subject under one treatment. Errors are returned as `Failed` outcomes, never propagated.
fn evaluate_one(
    model: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    rule: &mantra_model::OccasionRule,
    treatment: OccasionPopulationTreatment,
    settings: &OccasionPopulationSettings,
    seed: Option<&[f64]>,
) -> OccasionSubjectOutcome {
    let evaluated = build_subject_schedule(rule, subject).and_then(|schedule| {
        let group_count = schedule.group_count();
        match treatment {
            OccasionPopulationTreatment::JointLaplace => {
                let period_schedule = match &model.period_block {
                    Some(period_block) => Some(build_subject_period_schedule(
                        &schedule,
                        &period_block.rule,
                        subject,
                    )?),
                    None => None,
                };
                evaluate_subject_occasion_aware_laplace_detailed_and_period(
                    model,
                    subject,
                    &schedule,
                    period_schedule.as_ref(),
                    settings.tolerance,
                    settings.max_iterations,
                    settings.generic_ode_solver,
                    seed,
                )
            }
            .map(|detailed| detailed.result)
            .map(|result| {
                let kappa_coordinate_provenance =
                    vec![KappaCoordinateProvenance::Estimated; result.mode.len()];
                OccasionSubjectEvaluation {
                    subject: subject.subject.clone(),
                    group_count,
                    mode: result.mode,
                    posterior_variance: result.posterior_variance,
                    kappa_coordinate_provenance,
                    conditional_nll: result.conditional_nll,
                    laplace_nll: result.laplace_nll,
                    hessian_log_determinant: Some(result.hessian_log_determinant),
                    iterations: result.iterations,
                    converged: result.converged,
                    composed: None,
                    objective_decomposition: result.objective_decomposition,
                }
            }),
            OccasionPopulationTreatment::Composed(policy) => {
                // Issue #81 Stage 2a phase 5d: `Composed`'s screening, structural
                // marginalization, and block/joint carriers are all period-aware now; the period
                // schedule is rebuilt per subject exactly as `JointLaplace`'s own arm does.
                let period_schedule = match &model.period_block {
                    Some(period_block) => Some(build_subject_period_schedule(
                        &schedule,
                        &period_block.rule,
                        subject,
                    )?),
                    None => None,
                };
                evaluate_subject_occasion_aware_composed(
                    model,
                    subject,
                    &schedule,
                    period_schedule.as_ref(),
                    &policy,
                    settings.tolerance,
                    settings.max_iterations,
                    settings.generic_ode_solver,
                )
                .map(|mut result| {
                    let objective_decomposition = result.objective_decomposition.take();
                    let mode = result.mode.clone();
                    let posterior_variance = result.posterior_variance.clone();
                    let kappa_coordinate_provenance = result.kappa_coordinate_provenance.clone();
                    OccasionSubjectEvaluation {
                        subject: subject.subject.clone(),
                        group_count,
                        mode,
                        posterior_variance,
                        kappa_coordinate_provenance,
                        conditional_nll: result.conditional_nll,
                        laplace_nll: result.laplace_nll,
                        hessian_log_determinant: result.hessian_log_determinant,
                        iterations: result.iterations,
                        converged: result.converged,
                        composed: Some(result),
                        objective_decomposition,
                    }
                })
            }
        }
    });
    match evaluated {
        Ok(evaluation) => OccasionSubjectOutcome::Evaluated(Box::new(evaluation)),
        Err(error) => OccasionSubjectOutcome::Failed(OccasionSubjectFailure {
            subject: subject.subject.clone(),
            message: error.to_string(),
        }),
    }
}

/// Whether a subject kept a block result, and the estimated carry-over error it carries.
///
/// `None` for a joint-carried, fallen-back, or failed subject: those contribute nothing to the
/// budget. `Some(None)` for a kept block result with no estimate to its name — which is what a
/// `CarryOverCheck::NormalizedSensitivity` policy produces, since it never asks for one. Those are
/// counted separately rather than summed as zero, because a budget cannot bound what was not
/// estimated.
fn kept_block_error(outcome: &OccasionSubjectOutcome) -> Option<Option<f64>> {
    let OccasionSubjectOutcome::Evaluated(evaluation) = outcome else {
        return None;
    };
    let composed = evaluation.composed.as_ref()?;
    if composed.fallback.is_some() || composed.carrier != ComposedCarrier::BlockElimination {
        return None;
    }
    Some(
        composed
            .block_attempt
            .as_ref()
            .and_then(|attempt| attempt.carry_over_estimate.as_ref())
            .map(|estimate| estimate.estimated_nats_error.abs()),
    )
}

/// `Σ |estimated nats error|` over kept block results, and how many kept one without an estimate.
fn population_carry_over_error(subjects: &[OccasionSubjectOutcome]) -> (f64, usize) {
    let mut total = 0.0;
    let mut unestimated = 0;
    for kept in subjects.iter().filter_map(kept_block_error) {
        match kept {
            Some(error) => total += error,
            None => unestimated += 1,
        }
    }
    (total, unestimated)
}

/// Evaluates the occasion-aware population objective (issue #52 Stage 2). Errs when the plan has no
/// occasion-level block; per-subject errors are reported in the result instead.
pub fn evaluate_population_occasion_aware(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    settings: &OccasionPopulationSettings,
) -> Result<OccasionPopulationEvaluation> {
    evaluate_population_occasion_aware_with_cache(model, population, settings, None)
}

/// [`evaluate_population_occasion_aware`], warm-starting each `JointLaplace` subject's mode search
/// from `cache` when it holds a seed for that subject (issue #52 Stage 4). The result is the same
/// objective up to the mode search's own tolerance; it is not bitwise identical to a cold start,
/// since the search takes a different path. Record the accepted modes back with
/// [`OccasionSubjectModeCache::record_from_evaluation`].
pub fn evaluate_population_occasion_aware_with_cache(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    settings: &OccasionPopulationSettings,
    cache: Option<&OccasionSubjectModeCache>,
) -> Result<OccasionPopulationEvaluation> {
    if !model.group_chain.is_empty() {
        return Err(MantraError::Unsupported(
            "evaluate_population_occasion_aware does not yet support a group-level \
random-effect block combined with an occasion/period block (issue #81 axis 1 item C): mantra \
diagnostics has no group-aware occasion evaluation path yet"
                .into(),
        ));
    }
    let seed_for = |subject: &SubjectId| cache.and_then(|cache| cache.seed_for(subject));
    let rule = &model
        .occasion_block
        .as_ref()
        .ok_or_else(|| {
            MantraError::Validation(
                "evaluate_population_occasion_aware needs an occasion-level block".into(),
            )
        })?
        .observed_rule("evaluate_population_occasion_aware")?;
    let mut ordered: Vec<_> = population.subjects.iter().collect();
    ordered.sort_by(|left, right| left.subject.cmp(&right.subject));

    let mut subjects: Vec<OccasionSubjectOutcome> =
        mantra_exec::map(mantra_exec::Axis::Subject, &ordered, |subject| {
            evaluate_one(
                model,
                subject,
                rule,
                settings.treatment,
                settings,
                seed_for(&subject.subject),
            )
        });

    let (estimated_carry_over_error_nats, unestimated_block_subjects) =
        population_carry_over_error(&subjects);
    let mut estimated_carry_over_error_nats_after_budget = estimated_carry_over_error_nats;
    let mut budget_reruns = 0;
    if let (Some(budget), OccasionPopulationTreatment::Composed(policy)) =
        (settings.population_carry_over_budget, settings.treatment)
    {
        // Worst first, ties broken on subject order, so the re-run set is a deterministic function
        // of the first pass — which is itself thread-count independent.
        let mut ranked: Vec<(usize, f64)> = subjects
            .iter()
            .enumerate()
            .filter_map(|(index, outcome)| Some((index, kept_block_error(outcome)??)))
            .collect();
        ranked.sort_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(left.0.cmp(&right.0))
        });
        let mut remaining = estimated_carry_over_error_nats;
        let mut rerun: Vec<usize> = Vec::new();
        for (index, error) in ranked {
            if remaining <= budget {
                break;
            }
            remaining -= error;
            rerun.push(index);
        }
        if !rerun.is_empty() {
            // The same trimming and screening, on the full-width carrier: exactly the path the
            // per-subject fallback would have taken.
            let fallback_treatment =
                OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy {
                    carry_over: CarryOverTreatment::Joint,
                    ..policy
                });
            let replacements: Vec<(usize, OccasionSubjectOutcome)> =
                mantra_exec::map(mantra_exec::Axis::Subject, &rerun, |&index| {
                    (
                        index,
                        evaluate_one(
                            model,
                            ordered[index],
                            rule,
                            fallback_treatment,
                            settings,
                            seed_for(&ordered[index].subject),
                        ),
                    )
                });
            for (index, outcome) in replacements {
                subjects[index] = outcome;
            }
            budget_reruns = rerun.len();
            estimated_carry_over_error_nats_after_budget = population_carry_over_error(&subjects).0;
        }
    }

    let mut objective = 0.0;
    let (mut evaluated, mut failed, mut non_converged, mut fallback) = (0, 0, 0, 0);
    for outcome in &subjects {
        match outcome {
            OccasionSubjectOutcome::Evaluated(evaluation) => {
                evaluated += 1;
                objective += evaluation.laplace_nll;
                if !evaluation.converged {
                    non_converged += 1;
                }
                if evaluation
                    .composed
                    .as_ref()
                    .is_some_and(|result| result.fallback.is_some())
                {
                    fallback += 1;
                }
            }
            OccasionSubjectOutcome::Failed(_) => failed += 1,
        }
    }
    let objective = (failed == 0).then_some(objective);
    let failed_events: Vec<&mantra_data::SubjectEvents> = subjects
        .iter()
        .zip(&ordered)
        .filter(|(outcome, _)| matches!(outcome, OccasionSubjectOutcome::Failed(_)))
        .map(|(_, subject)| *subject)
        .collect();
    let objective_decomposition = crate::objective_decomposition::population_decomposition(
        model,
        mantra_model::LAPLACE_CONTINUOUS_NAME,
        subjects.iter().filter_map(|outcome| match outcome {
            OccasionSubjectOutcome::Evaluated(e) => Some(e.objective_decomposition.as_deref()),
            OccasionSubjectOutcome::Failed(_) => None,
        }),
        &failed_events,
        objective,
        mantra_types::ReductionOrder::OrderedLeftFold,
        subjects.len(),
        failed,
    )?;
    Ok(OccasionPopulationEvaluation {
        objective_decomposition: Some(Box::new(objective_decomposition)),
        objective,
        total_subjects: subjects.len(),
        evaluated_subjects: evaluated,
        failed_subjects: failed,
        non_converged_subjects: non_converged,
        fallback_subjects: fallback,
        estimated_carry_over_error_nats,
        estimated_carry_over_error_nats_after_budget,
        budget_reruns,
        unestimated_block_subjects,
        subjects,
        source: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_elimination::BlockSearchDirection;
    use crate::composed_latent_treatment::{CarryOverCheck, CarryOverTreatment};
    use crate::iov_test_support::{dose, oral_ka_iov_plan, oral_qd_subject};
    use mantra_data::SubjectEvents;

    fn renamed(mut subject: SubjectEvents, name: &str) -> SubjectEvents {
        subject.subject = SubjectId(name.into());
        for record in &mut subject.events {
            record.subject = subject.subject.clone();
        }
        subject
    }

    fn population(subjects: Vec<SubjectEvents>) -> SegmentedPopulation {
        SegmentedPopulation {
            total_records: subjects.iter().map(|s| s.events.len()).sum(),
            subjects,
            declarations: Default::default(),
        }
    }

    /// One eta, one occasion kappa, one group kappa on a declared `SITE` covariate — the smallest
    /// model exercising issue #81 axis 1 item C's own combination, used only to confirm the
    /// combination is rejected by name (phase C-xiii); never resolves group membership against a
    /// real population.
    fn group_occasion_plan() -> ExecutableModelPlan {
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-population-group-occasion-guard-test",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                     "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "join_first"}}},
                    {"id": "IOG", "effects": ["KAPPA_GROUP"], "covariance": [[0.06]],
                     "level": {"group": {"covariate": "SITE"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "random_effect", "id": "ETA_CL"},
                                {"op": "random_effect", "id": "KAPPA_CL"}]},
                            {"op": "random_effect", "id": "KAPPA_GROUP"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [{"kind": "one_compartment_linear", "id": "PK",
                    "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// Issue #81 axis 1 item C, phase C-xiii: `evaluate_population_occasion_aware` — the choke
    /// point every occasion-diagnostics call for an occasion-bearing model passes through — now
    /// rejects a group+occasion combination by an explicit, named guard instead of an accidental
    /// dimension-mismatch error deep inside per-subject evaluation.
    #[test]
    fn evaluate_population_occasion_aware_rejects_a_group_level_random_effect_block() {
        let plan = group_occasion_plan();
        let empty = population(Vec::new());
        let settings = settings(OccasionPopulationTreatment::JointLaplace);
        let error = evaluate_population_occasion_aware(&plan, &empty, &settings).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("evaluate_population_occasion_aware"),
            "{message}"
        );
        assert!(message.contains("issue #81 axis 1 item C"), "{message}");
    }

    fn cohort() -> SegmentedPopulation {
        population(vec![
            renamed(
                oral_qd_subject(6, &[(0, 1.0), (0, 4.0), (5, 2.0)], 1.2),
                "c",
            ),
            renamed(oral_qd_subject(8, &[(3, 6.0)], 0.8), "a"),
            renamed(
                oral_qd_subject(5, &[(1, 2.0), (2, 12.0), (4, 3.0)], 1.0),
                "b",
            ),
        ])
    }

    fn settings(treatment: OccasionPopulationTreatment) -> OccasionPopulationSettings {
        OccasionPopulationSettings {
            treatment,
            tolerance: 1e-8,
            max_iterations: 100,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
            population_carry_over_budget: None,
        }
    }

    fn composed() -> OccasionPopulationTreatment {
        OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy {
            structural_marginalization: true,
            screening: crate::composed_latent_treatment::ScreeningRule::RelativeInformation {
                threshold: 0.01,
            },
            carry_over: CarryOverTreatment::BlockElimination {
                check: CarryOverCheck::LookaheadOneStep {
                    tolerance: crate::composed_latent_treatment::CarryOverTolerance::Absolute {
                        nats: 0.01,
                    },
                },
                direction: BlockSearchDirection::LookaheadJacobian,
                mode_guard: None,
            },
        })
    }

    /// The objective is the subject-ordered sum of each subject's own evaluator, for both
    /// treatments; a wrong implementation that sums in scheduling order, or reports only
    /// converged subjects, fails the exact equality or the counts.
    #[test]
    fn objective_is_the_sum_of_per_subject_evaluations_in_subject_order() {
        let plan = oral_ka_iov_plan(0.3);
        let cohort = cohort();
        let rule = &plan
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap();
        for treatment in [OccasionPopulationTreatment::JointLaplace, composed()] {
            let settings = settings(treatment);
            let result = evaluate_population_occasion_aware(&plan, &cohort, &settings).unwrap();
            assert_eq!(result.total_subjects, 3);
            assert_eq!(result.evaluated_subjects, 3);
            assert_eq!(result.failed_subjects, 0);
            let mut expected = 0.0;
            let names: Vec<_> = result
                .subjects
                .iter()
                .map(|outcome| match outcome {
                    OccasionSubjectOutcome::Evaluated(e) => e.subject.0.clone(),
                    OccasionSubjectOutcome::Failed(f) => panic!("{}", f.message),
                })
                .collect();
            assert_eq!(names, ["a", "b", "c"]);
            for name in ["a", "b", "c"] {
                let subject = cohort
                    .subjects
                    .iter()
                    .find(|s| s.subject.0 == name)
                    .unwrap();
                let schedule = build_subject_schedule(rule, subject).unwrap();
                expected += match treatment {
                    OccasionPopulationTreatment::JointLaplace => {
                        crate::occasion_execution::evaluate_subject_occasion_aware_laplace(
                            &plan,
                            subject,
                            &schedule,
                            settings.tolerance,
                            settings.max_iterations,
                            settings.generic_ode_solver,
                        )
                        .unwrap()
                        .laplace_nll
                    }
                    OccasionPopulationTreatment::Composed(policy) => {
                        evaluate_subject_occasion_aware_composed(
                            &plan,
                            subject,
                            &schedule,
                            None,
                            &policy,
                            settings.tolerance,
                            settings.max_iterations,
                            settings.generic_ode_solver,
                        )
                        .unwrap()
                        .laplace_nll
                    }
                };
            }
            assert_eq!(result.objective, Some(expected));
        }
    }

    /// Issue #225: an occasion-aware subject's term decomposes into its data term at the joint
    /// mode, the prior at each level it is added at (the subject's Omega once, Pi once per
    /// occasion group, Rho once per period group) and the Laplace correction, under every
    /// treatment, and the population's into their sums.
    #[test]
    fn an_occasion_aware_objective_decomposes_by_level_under_every_treatment() {
        use crate::objective_decomposition::{CorrectionCarrier, SharedTermKind, TermLevel};
        let pi = 0.3;
        let rho = 0.2;
        let joint = OccasionPopulationTreatment::JointLaplace;
        let mut carriers_seen = std::collections::BTreeSet::new();
        for (plan, periods) in [
            (oral_ka_iov_plan(pi), false),
            (oral_ka_iov_period_plan(pi, rho), true),
        ] {
            let cohort = cohort();
            let rule = &plan
                .occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap();
            let unscreened = |carry_over| {
                OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy {
                    screening: crate::composed_latent_treatment::ScreeningRule::None,
                    carry_over,
                    ..match composed() {
                        OccasionPopulationTreatment::Composed(policy) => policy,
                        _ => unreachable!(),
                    }
                })
            };
            let block = match composed() {
                OccasionPopulationTreatment::Composed(policy) => policy.carry_over,
                _ => unreachable!(),
            };
            for treatment in [
                joint,
                composed(),
                unscreened(block),
                unscreened(CarryOverTreatment::Joint),
            ] {
                let result =
                    evaluate_population_occasion_aware(&plan, &cohort, &settings(treatment))
                        .unwrap();
                let mut prior_blocks = (0, 0, 0);
                for outcome in &result.subjects {
                    let OccasionSubjectOutcome::Evaluated(e) = outcome else {
                        panic!("{outcome:?}");
                    };
                    let d = e.objective_decomposition.as_ref().unwrap();
                    assert_eq!(d.objective_nll.to_bits(), e.laplace_nll.to_bits());
                    let reconciliation = d.reconciliation.as_ref().unwrap();
                    assert!(reconciliation.within_tolerance, "{reconciliation:?}");
                    let level = |level: TermLevel| {
                        d.shared.iter().find(|t| {
                            t.term == SharedTermKind::RandomEffectPrior && t.level == level
                        })
                    };
                    let subject_prior = level(TermLevel::Subject).unwrap();
                    assert_eq!(subject_prior.blocks, 1);
                    assert_eq!(subject_prior.dimension, Some(3));
                    prior_blocks.0 += 1;
                    let occasion = level(TermLevel::Occasion);
                    prior_blocks.1 += occasion.map_or(0, |t| t.blocks);
                    assert_eq!(level(TermLevel::Period).is_some(), periods);
                    prior_blocks.2 += level(TermLevel::Period).map_or(0, |t| t.blocks);
                    let subject = cohort
                        .subjects
                        .iter()
                        .find(|s| s.subject == e.subject)
                        .unwrap();
                    let schedule = build_subject_schedule(rule, subject).unwrap();
                    if treatment == joint && !periods {
                        // Every group searched: one Pi block per occasion group, and the terms by
                        // hand at the reported mode.
                        assert_eq!(occasion.unwrap().blocks, schedule.group_count());
                        let k = schedule.group_count();
                        let kappa = &e.mode[3..3 + k];
                        let expected = kappa
                            .iter()
                            .map(|x| {
                                0.5 * x * x / (pi * pi)
                                    + 0.5
                                        * mantra_types::math::ln(
                                            2.0 * std::f64::consts::PI * pi * pi,
                                        )
                            })
                            .sum::<f64>();
                        assert!(
                            (occasion.unwrap().nll - expected).abs() < 1e-10,
                            "{} vs {expected}",
                            occasion.unwrap().nll
                        );
                        let data =
                            crate::iov_test_support::data_nll(&plan, subject, &schedule, &e.mode);
                        assert!((d.endpoints[0].data_nll - data).abs() < 1e-9 * (1.0 + data.abs()));
                        assert!(d.shared.iter().all(|t| t.carrier.is_none()));
                    }
                    if let Some(composed) = &e.composed {
                        let carrier = d
                            .shared
                            .iter()
                            .find(|t| t.term == SharedTermKind::LaplaceCorrection)
                            .unwrap()
                            .carrier;
                        carriers_seen.insert(format!("{carrier:?}"));
                        if !composed.shrunk_coordinates.is_empty() {
                            assert_eq!(carrier, Some(CorrectionCarrier::ShrunkLiftedMode));
                        } else if composed.carrier
                            == crate::composed_latent_treatment::ComposedCarrier::BlockElimination
                        {
                            assert_eq!(carrier, Some(CorrectionCarrier::BlockEliminationTruncated));
                        }
                        // The full subject's records, a trimmed group's included.
                        assert_eq!(
                            d.endpoints[0].records.observed,
                            d.endpoints[0].records.scored
                        );
                    }
                }
                let p = result.objective_decomposition.as_ref().unwrap();
                assert_eq!(
                    p.total_nll.unwrap().to_bits(),
                    result.objective.unwrap().to_bits()
                );
                assert!(p.reconciliation.as_ref().unwrap().within_tolerance);
                let population_blocks = |level| {
                    p.shared
                        .iter()
                        .find(|t| t.term == SharedTermKind::RandomEffectPrior && t.level == level)
                        .map_or(0, |t| t.blocks)
                };
                assert_eq!(population_blocks(TermLevel::Subject), prior_blocks.0);
                assert_eq!(population_blocks(TermLevel::Occasion), prior_blocks.1);
                assert_eq!(population_blocks(TermLevel::Period), prior_blocks.2);
            }
        }
        // The composed runs reached the block and the screened carriers, not only the joint one.
        assert_eq!(
            carriers_seen.len(),
            3,
            "the cohort must exercise the shrunk, block and joint carriers: {carriers_seen:?}"
        );
    }

    fn budgeted(treatment: OccasionPopulationTreatment, budget: f64) -> OccasionPopulationSettings {
        OccasionPopulationSettings {
            population_carry_over_budget: Some(budget),
            ..settings(treatment)
        }
    }

    /// A budget can only bound what was estimated. Under a check that never produces a nats
    /// estimate, kept block results are counted rather than summed as zero, so the reported
    /// population error cannot be read as "nothing is wrong".
    #[test]
    fn kept_block_results_without_an_estimate_are_counted_not_summed_as_zero() {
        let plan = oral_ka_iov_plan(0.3);
        let cohort = cohort();
        let sensitivity = OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy {
            structural_marginalization: true,
            screening: crate::composed_latent_treatment::ScreeningRule::RelativeInformation {
                threshold: 0.01,
            },
            carry_over: CarryOverTreatment::BlockElimination {
                check: CarryOverCheck::NormalizedSensitivity {
                    tolerance: f64::INFINITY,
                },
                direction: BlockSearchDirection::LookaheadJacobian,
                mode_guard: None,
            },
        });
        let result =
            evaluate_population_occasion_aware(&plan, &cohort, &settings(sensitivity)).unwrap();
        // Everything kept its block result, and none of them carries an estimate.
        assert_eq!(result.fallback_subjects, 0, "{result:?}");
        assert_eq!(result.unestimated_block_subjects, result.evaluated_subjects);
        assert_eq!(result.estimated_carry_over_error_nats, 0.0);

        // The nats check on the same cohort estimates every one of them.
        let estimated =
            evaluate_population_occasion_aware(&plan, &cohort, &settings(composed())).unwrap();
        assert_eq!(estimated.unestimated_block_subjects, 0);
        assert!(estimated.estimated_carry_over_error_nats > 0.0);
    }

    /// The population-level guard a per-subject tolerance cannot provide (issue #52 Gate 1): each
    /// subject is admitted on its own, and the accepted errors then add up over the cohort.
    #[test]
    fn the_budget_reruns_the_worst_subjects_until_the_population_estimate_is_within_it() {
        let plan = oral_ka_iov_plan(0.3);
        let cohort = cohort();
        let unguarded =
            evaluate_population_occasion_aware(&plan, &cohort, &settings(composed())).unwrap();
        let total = unguarded.estimated_carry_over_error_nats;
        assert!(total > 0.0, "total={total}");
        assert_eq!(unguarded.budget_reruns, 0);
        assert_eq!(
            unguarded.estimated_carry_over_error_nats_after_budget,
            total
        );

        // The per-subject errors, worst first: the budget should remove exactly the prefix it needs.
        let mut errors: Vec<f64> = unguarded
            .subjects
            .iter()
            .filter_map(kept_block_error)
            .flatten()
            .collect();
        assert_eq!(unguarded.unestimated_block_subjects, 0);
        errors.sort_by(|left, right| right.partial_cmp(left).unwrap());
        assert!(errors.len() >= 2, "errors={errors:?}");

        // A budget below the total but above it less the worst subject: one re-run, and no more.
        let budget = total - 0.5 * errors[0];
        let guarded =
            evaluate_population_occasion_aware(&plan, &cohort, &budgeted(composed(), budget))
                .unwrap();
        assert_eq!(guarded.budget_reruns, 1, "{guarded:?}");
        let after = guarded.estimated_carry_over_error_nats_after_budget;
        assert!(after <= budget, "after={after} budget={budget}");
        assert!(
            (after - (total - errors[0])).abs() < 1e-12,
            "after={after} expected={}",
            total - errors[0]
        );
        // The estimate before the pass is the unguarded one: the report is of the same quantity.
        assert_eq!(guarded.estimated_carry_over_error_nats, total);
        // The re-run subject moved the objective; every other subject's value is untouched.
        assert_ne!(
            guarded.objective.unwrap().to_bits(),
            unguarded.objective.unwrap().to_bits()
        );

        // A budget of zero sends every kept block result to the full-width carrier.
        let all =
            evaluate_population_occasion_aware(&plan, &cohort, &budgeted(composed(), 0.0)).unwrap();
        assert_eq!(all.budget_reruns, errors.len());
        assert_eq!(all.estimated_carry_over_error_nats_after_budget, 0.0);

        // A budget above the total does nothing at all, bitwise.
        let slack =
            evaluate_population_occasion_aware(&plan, &cohort, &budgeted(composed(), total * 2.0))
                .unwrap();
        assert_eq!(slack.budget_reruns, 0);
        assert_eq!(
            slack.objective.unwrap().to_bits(),
            unguarded.objective.unwrap().to_bits()
        );
    }

    /// The budget pass picks its re-run set from the first pass's own results, so it cannot make the
    /// objective depend on how the work was scheduled.
    #[test]
    fn a_budgeted_objective_is_bitwise_identical_across_thread_counts() {
        let plan = oral_ka_iov_plan(0.3);
        let cohort = cohort();
        let total = evaluate_population_occasion_aware(&plan, &cohort, &settings(composed()))
            .unwrap()
            .estimated_carry_over_error_nats;
        let run = |threads: usize| {
            mantra_exec::scope(Some(threads), || {
                let result = evaluate_population_occasion_aware(
                    &plan,
                    &cohort,
                    &budgeted(composed(), 0.25 * total),
                )
                .unwrap();
                (result.objective.unwrap(), result.budget_reruns)
            })
            .unwrap()
        };
        let (one, one_reruns) = run(1);
        let (four, four_reruns) = run(4);
        assert!(one_reruns > 0);
        assert_eq!(one_reruns, four_reruns);
        assert_eq!(one.to_bits(), four.to_bits());
    }

    #[test]
    fn objective_is_bitwise_identical_across_thread_counts() {
        let plan = oral_ka_iov_plan(0.3);
        let cohort = cohort();
        let run = |threads: usize| {
            mantra_exec::scope(Some(threads), || {
                evaluate_population_occasion_aware(&plan, &cohort, &settings(composed()))
                    .unwrap()
                    .objective
                    .unwrap()
            })
            .unwrap()
        };
        assert_eq!(run(1).to_bits(), run(4).to_bits());
    }

    /// Issue #81 Stage 2a phase 4: the same bitwise thread-count invariance, under `JointLaplace`
    /// on a period-bearing cohort.
    #[test]
    fn joint_laplace_objective_is_bitwise_identical_across_thread_counts_with_a_period_block() {
        let plan = oral_ka_iov_period_plan(0.3, 0.2);
        let cohort = cohort();
        let run = |threads: usize| {
            mantra_exec::scope(Some(threads), || {
                evaluate_population_occasion_aware(
                    &plan,
                    &cohort,
                    &settings(OccasionPopulationTreatment::JointLaplace),
                )
                .unwrap()
                .objective
                .unwrap()
            })
            .unwrap()
        };
        assert_eq!(run(1).to_bits(), run(4).to_bits());
    }

    /// A subject whose evaluation errors stays in the denominators and leaves the objective
    /// undefined, instead of being skipped from the sum.
    #[test]
    fn a_failed_subject_is_reported_and_leaves_the_objective_undefined() {
        let plan = oral_ka_iov_plan(0.3);
        let mut subjects = cohort().subjects;
        // An IV dose on the extravascular model is an explicit kernel error.
        let mut broken = renamed(oral_qd_subject(3, &[(1, 2.0)], 1.0), "broken");
        let mut iv = dose(12.0, broken.events.len(), 50.0);
        iv.subject = broken.subject.clone();
        broken.events.push(iv);
        broken
            .events
            .sort_by(|left, right| left.time.total_cmp(&right.time));
        for (row, record) in broken.events.iter_mut().enumerate() {
            record.source_row = row;
        }
        subjects.push(broken);
        let result = evaluate_population_occasion_aware(
            &plan,
            &population(subjects),
            &settings(OccasionPopulationTreatment::JointLaplace),
        )
        .unwrap();
        assert_eq!(result.total_subjects, 4);
        assert_eq!(result.evaluated_subjects, 3);
        assert_eq!(result.failed_subjects, 1);
        assert_eq!(result.objective, None);
        assert!(result.subjects.iter().any(|outcome| matches!(
            outcome,
            OccasionSubjectOutcome::Failed(failure) if failure.subject.0 == "broken"
        )));
    }

    #[test]
    fn a_plan_without_an_occasion_block_is_rejected() {
        let mut plan = oral_ka_iov_plan(0.3);
        plan.occasion_block = None;
        assert!(evaluate_population_occasion_aware(
            &plan,
            &cohort(),
            &settings(OccasionPopulationTreatment::JointLaplace)
        )
        .is_err());
    }

    // ----- issue #52 Stage 4: the (eta, kappa) mode cache -----

    /// A warm start from the last accepted mode must land on the same mode (the objective is
    /// unchanged) and must not need more Newton iterations than the cold start did — at the same
    /// population parameters it starts converged, so the search ends on its first check.
    #[test]
    fn warm_start_from_the_cache_reaches_the_same_mode_in_fewer_iterations() {
        let plan = oral_ka_iov_plan(0.3);
        let cohort = cohort();
        // A tolerance every subject of this cohort reaches cold (the module's 1e-8 default leaves
        // one subject at the iteration cap, where "starts converged" has no meaning).
        let settings = OccasionPopulationSettings {
            tolerance: 1e-6,
            max_iterations: 200,
            ..settings(OccasionPopulationTreatment::JointLaplace)
        };
        let cold = evaluate_population_occasion_aware(&plan, &cohort, &settings).unwrap();
        assert_eq!(cold.non_converged_subjects, 0, "fixture must converge cold");
        let mut cache = OccasionSubjectModeCache::new();
        assert!(cache.is_empty());
        cache.record_from_evaluation(&cold);
        assert_eq!(cache.len(), cohort.subjects.len());
        let warm =
            evaluate_population_occasion_aware_with_cache(&plan, &cohort, &settings, Some(&cache))
                .unwrap();
        assert!(
            (warm.objective.unwrap() - cold.objective.unwrap()).abs() < 1e-6,
            "{:?} vs {:?}",
            warm.objective,
            cold.objective
        );
        for (cold_outcome, warm_outcome) in cold.subjects.iter().zip(&warm.subjects) {
            let (OccasionSubjectOutcome::Evaluated(cold), OccasionSubjectOutcome::Evaluated(warm)) =
                (cold_outcome, warm_outcome)
            else {
                panic!("every subject evaluates");
            };
            assert!(
                cold.iterations > 1,
                "{}: cold start must actually search",
                cold.subject.0
            );
            assert_eq!(
                warm.iterations, 1,
                "{}: warm start begins converged",
                warm.subject.0
            );
            for (a, b) in cold.mode.iter().zip(&warm.mode) {
                assert!((a - b).abs() < 1e-6, "{}: {a} vs {b}", cold.subject.0);
            }
        }
        // A seed of the wrong width is a caller error, surfaced as that subject's own failure
        // rather than propagated (per-subject errors never abort the population).
        let mut wrong = OccasionSubjectModeCache::new();
        wrong.record(SubjectId("a".into()), vec![0.0; 2]);
        let mixed =
            evaluate_population_occasion_aware_with_cache(&plan, &cohort, &settings, Some(&wrong))
                .unwrap();
        assert_eq!(mixed.failed_subjects, 1);
        assert!(mixed.objective.is_none());
        assert!(matches!(
            &mixed.subjects[0],
            OccasionSubjectOutcome::Failed(failure) if failure.subject.0 == "a" && failure.message.contains("latent width")
        ));
    }

    /// `oral_ka_iov_plan`'s model, with a genuinely-wired (not synthetic no-op) period-level block:
    /// `KAPPA_PERIOD` is added alongside `KAPPA_KA` in `Ka_i`'s exponent. The period trigger is
    /// "every dose" — the same as the occasion trigger — so each single-dose occasion instance
    /// nests exactly one period group (`M == K` per subject): a non-trivial but structurally
    /// simple case (issue #81 Stage 2a phase 4).
    fn oral_ka_iov_period_plan(pi: f64, rho: f64) -> ExecutableModelPlan {
        let plan = oral_ka_iov_plan(pi);
        let mut value = serde_json::to_value(&plan.model).unwrap();
        value["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOP",
                "effects": ["KAPPA_PERIOD"],
                "covariance": [[rho * rho]],
                "level": {"period": {
                    "trigger": {"kind": "dose"},
                    "sharing": {"mode": "independent"},
                    "before_first_boundary": "own_occasion"
                }}
            }));
        let ka_i = &mut value["individual_parameters"][2];
        assert_eq!(ka_i["id"], "Ka_i");
        let exponent = ka_i["expression"]["args"][1]["arg"].clone();
        ka_i["expression"]["args"][1]["arg"] = serde_json::json!({
            "op": "add",
            "args": [exponent, {"op": "random_effect", "id": "KAPPA_PERIOD"}]
        });
        let period_model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        period_model.compile().unwrap()
    }

    /// Issue #81 Stage 2a phase 4: `JointLaplace` supports a period-block model, and its objective
    /// equals the direct sum of `evaluate_subject_occasion_aware_laplace_detailed_and_period` over
    /// subjects — a cross-check against the same period-aware carrier
    /// `occasion_information.rs`/`occasion_population_closure.rs` also build on, independent of
    /// this module's own dispatch/aggregation code.
    #[test]
    fn joint_laplace_supports_a_period_block_model_and_matches_the_carrier_directly() {
        let plan = oral_ka_iov_period_plan(0.3, 0.2);
        let cohort = cohort();
        let settings = settings(OccasionPopulationTreatment::JointLaplace);
        let result = evaluate_population_occasion_aware(&plan, &cohort, &settings).unwrap();
        assert_eq!(result.failed_subjects, 0);
        let rule = &plan
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap();
        let period_rule = &plan.period_block.as_ref().unwrap().rule;
        let mut expected = 0.0;
        for subject in &cohort.subjects {
            let occasion_schedule = build_subject_schedule(rule, subject).unwrap();
            let period_schedule =
                build_subject_period_schedule(&occasion_schedule, period_rule, subject).unwrap();
            assert_eq!(
                period_schedule.group_count(),
                occasion_schedule.group_count()
            );
            let detailed = crate::occasion_execution::evaluate_subject_occasion_aware_laplace_detailed_and_period(
                &plan,
                subject,
                &occasion_schedule,
                Some(&period_schedule),
                settings.tolerance,
                settings.max_iterations,
                settings.generic_ode_solver,
                None,
            )
            .unwrap();
            expected += detailed.result.laplace_nll;
        }
        assert!(
            (result.objective.unwrap() - expected).abs() < 1e-8,
            "{:?} vs {expected}",
            result.objective
        );
    }

    /// Issue #81 Stage 2a phase 5d: `Composed` now genuinely supports a period-block model —
    /// screening, structural marginalization, and the block/joint carriers are all period-aware
    /// — landing every subject within a generous tolerance of `JointLaplace`'s own objective
    /// (not bit-for-bit: `Composed` may fall a subject back to a screened/reduced search, or use
    /// `block_elimination`'s washout-truncated approximation, either of which is a different path
    /// to a nearby stationary point, not the identical one).
    #[test]
    fn composed_supports_a_period_block_model_and_lands_near_joint_laplace() {
        let plan = oral_ka_iov_period_plan(0.3, 0.2);
        let cohort = cohort();
        let composed_result =
            evaluate_population_occasion_aware(&plan, &cohort, &settings(composed())).unwrap();
        assert_eq!(composed_result.failed_subjects, 0);
        let joint_result = evaluate_population_occasion_aware(
            &plan,
            &cohort,
            &settings(OccasionPopulationTreatment::JointLaplace),
        )
        .unwrap();
        assert_eq!(joint_result.failed_subjects, 0);
        let composed_objective = composed_result.objective.unwrap();
        let joint_objective = joint_result.objective.unwrap();
        let relative =
            (composed_objective - joint_objective).abs() / joint_objective.abs().max(1.0);
        assert!(
            relative < 0.05,
            "composed={composed_objective} joint={joint_objective}"
        );
    }
}
