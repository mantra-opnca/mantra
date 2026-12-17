//! Issue #17, stage 7: when an evaluation has failed subjects, a step is judged on the subjects
//! both evaluations hold, and those sums are taken in the order the objective itself is summed in.
//! A fit in the relaxed mode that judged its steps on left folds would compare two associations of
//! the same terms.

use super::support::*;
use crate::run_context::{FitRunContext, Trial};
use crate::*;
use mantra_engine::{EvaluationStage, PopulationEvaluation, SubjectErrorKind, SubjectFailure};
use mantra_model::RuntimePolicy;
use mantra_types::{ExecutionPolicy, NumericalMode, ReductionOrder, SubjectId};

/// Four terms whose left fold is one and whose pairwise tree is zero: `1e16 + 1` is `1e16`.
const TERMS: [f64; 4] = [1e16, 1.0, -1e16, 1.0];
/// Four terms that sum to a half in either order.
const CANDIDATE: [f64; 4] = [0.5, 0.0, 0.0, 0.0];

fn with_terms(mut evaluation: PopulationEvaluation, terms: [f64; 4]) -> PopulationEvaluation {
    evaluation.subjects.truncate(4);
    for (subject, term) in evaluation.subjects.iter_mut().zip(terms) {
        subject.laplace_nll = term;
    }
    // A failure is what makes a step be judged on the subjects both evaluations hold.
    evaluation.failures = vec![SubjectFailure {
        subject: SubjectId("absent".into()),
        stage: EvaluationStage::ConditionalModeSearch,
        error_kind: SubjectErrorKind::NumericalDivergence,
        message: "a subject neither evaluation holds".into(),
        partial_state: None,
    }];
    evaluation
}

#[test]
fn the_sums_a_step_is_judged_on_are_taken_in_the_declared_order() {
    let population = truth_population();
    let model = perturbed_initial_model();
    let config = FitConfig::default();
    for (mode, order, current_sum) in [
        (NumericalMode::Strict, ReductionOrder::OrderedLeftFold, 1.0),
        (NumericalMode::Relaxed, ReductionOrder::PairwiseTree, 0.0),
    ] {
        let policy = RuntimePolicy {
            execution: ExecutionPolicy {
                numerical_mode: mode,
                ..ExecutionPolicy::default()
            },
            ..RuntimePolicy::default()
        };
        let mut run = FitRunContext::start(&model, &population, &policy, &config).unwrap();
        assert!(run.evaluation.subjects.len() >= 4);
        let candidate = with_terms(run.evaluation.clone(), CANDIDATE);
        run.evaluation = with_terms(run.evaluation.clone(), TERMS);
        let candidate_trial = Trial {
            model: model.clone(),
            evaluation: candidate.clone(),
            objective: 6.0,
            population_prior: 0.0,
            mixture_seeds: None,
        };

        assert_eq!(
            run.common_subject_objectives(&candidate_trial),
            (current_sum, 0.5),
            "{mode:?}"
        );
        assert_eq!(
            run.reduction_on_surviving_subjects(&candidate_trial),
            Some(current_sum - 0.5),
            "{mode:?}"
        );
        // With the threshold at the current objective, the step is taken exactly when the
        // candidate's sum is no larger than the current one: a half against one, or against zero.
        assert_eq!(
            is_step_acceptable_armijo(
                &run.evaluation,
                &candidate,
                (7.0, 0.0),
                (6.0, 0.0),
                7.0,
                order
            ),
            current_sum >= 0.5,
            "{mode:?}"
        );
        // And the run's own test of a trial takes that order from its policy.
        run.objective = 7.0;
        assert_eq!(
            run.accepts(&candidate_trial, 7.0),
            current_sum >= 0.5,
            "{mode:?}"
        );
    }
}
