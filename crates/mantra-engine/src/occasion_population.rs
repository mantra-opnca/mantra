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
use rayon::prelude::*;

use crate::composed_latent_treatment::{
    evaluate_subject_occasion_aware_composed, ComposedLatentTreatmentPolicy,
    ComposedLatentTreatmentResult,
};
use crate::occasion_execution::evaluate_subject_occasion_aware_laplace;
use crate::occasions::build_subject_schedule;

/// The latent treatment every subject is evaluated under.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OccasionPopulationTreatment {
    /// Full-width `joint_laplace`.
    JointLaplace,
    /// The composed pipeline, with an explicit policy (it has no default).
    Composed(ComposedLatentTreatmentPolicy),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OccasionPopulationSettings {
    pub treatment: OccasionPopulationTreatment,
    /// Gradient-norm tolerance of each subject's mode search.
    pub tolerance: f64,
    pub max_iterations: usize,
    pub generic_ode_solver: GenericOdeSolverPolicy,
}

#[derive(Debug, Clone)]
pub struct OccasionSubjectEvaluation {
    pub subject: SubjectId,
    pub group_count: usize,
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    pub iterations: usize,
    pub converged: bool,
    /// The composed result in full, for the composed treatment.
    pub composed: Option<ComposedLatentTreatmentResult>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OccasionSubjectFailure {
    pub subject: SubjectId,
    pub message: String,
}

#[derive(Debug, Clone)]
pub enum OccasionSubjectOutcome {
    Evaluated(Box<OccasionSubjectEvaluation>),
    Failed(OccasionSubjectFailure),
}

#[derive(Debug, Clone)]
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
    /// One outcome per subject, in subject order.
    pub subjects: Vec<OccasionSubjectOutcome>,
}

/// Evaluates the occasion-aware population objective (issue #52 Stage 2). Errs when the plan has no
/// occasion-level block; per-subject errors are reported in the result instead.
pub fn evaluate_population_occasion_aware(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    settings: &OccasionPopulationSettings,
) -> Result<OccasionPopulationEvaluation> {
    let rule = &model
        .occasion_block
        .as_ref()
        .ok_or_else(|| {
            MantraError::Validation(
                "evaluate_population_occasion_aware needs an occasion-level block".into(),
            )
        })?
        .rule;
    let mut ordered: Vec<_> = population.subjects.iter().collect();
    ordered.sort_by(|left, right| left.subject.cmp(&right.subject));

    let subjects: Vec<OccasionSubjectOutcome> = ordered
        .par_iter()
        .map(|subject| {
            let evaluated = build_subject_schedule(rule, subject).and_then(|schedule| {
                let group_count = schedule.group_count();
                match settings.treatment {
                    OccasionPopulationTreatment::JointLaplace => {
                        evaluate_subject_occasion_aware_laplace(
                            model,
                            subject,
                            &schedule,
                            settings.tolerance,
                            settings.max_iterations,
                            settings.generic_ode_solver,
                        )
                        .map(|result| OccasionSubjectEvaluation {
                            subject: subject.subject.clone(),
                            group_count,
                            conditional_nll: result.conditional_nll,
                            laplace_nll: result.laplace_nll,
                            iterations: result.iterations,
                            converged: result.converged,
                            composed: None,
                        })
                    }
                    OccasionPopulationTreatment::Composed(policy) => {
                        evaluate_subject_occasion_aware_composed(
                            model,
                            subject,
                            &schedule,
                            &policy,
                            settings.tolerance,
                            settings.max_iterations,
                            settings.generic_ode_solver,
                        )
                        .map(|result| OccasionSubjectEvaluation {
                            subject: subject.subject.clone(),
                            group_count,
                            conditional_nll: result.conditional_nll,
                            laplace_nll: result.laplace_nll,
                            iterations: result.iterations,
                            converged: result.converged,
                            composed: Some(result),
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
        })
        .collect();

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
    Ok(OccasionPopulationEvaluation {
        objective: (failed == 0).then_some(objective),
        total_subjects: subjects.len(),
        evaluated_subjects: evaluated,
        failed_subjects: failed,
        non_converged_subjects: non_converged,
        fallback_subjects: fallback,
        subjects,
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
        let rule = &plan.occasion_block.as_ref().unwrap().rule;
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
                        evaluate_subject_occasion_aware_laplace(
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

    #[test]
    fn objective_is_bitwise_identical_across_thread_counts() {
        let plan = oral_ka_iov_plan(0.3);
        let cohort = cohort();
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    evaluate_population_occasion_aware(&plan, &cohort, &settings(composed()))
                        .unwrap()
                        .objective
                        .unwrap()
                })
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
}
