//! The two-start evaluation of a reported point (issue #392), on the hidden-Markov FEV1 example,
//! whose subjects' conditionals have several modes at the package's values.

use crate::conditional_hessian_audit::ModeStart;
use crate::two_start::{evaluate, not_converged_reason, two_start_evaluation};
use crate::FitConfig;
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{PopulationEvaluation, SubjectModeCache};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let package = load_model_package(include_bytes!(
        "../../../../examples/models/hmm-fev1/model.json"
    ))
    .unwrap()
    .package;
    let events = load_event_document(include_bytes!(
        "../../../../examples/models/hmm-fev1/events.json"
    ))
    .unwrap();
    (
        package.compile().unwrap(),
        compile_event_document(&events.document).unwrap(),
    )
}

fn threads(count: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(count),
        ..RuntimePolicy::default()
    }
}

/// The evaluation with every subject's search started at `seed`, as a fit's warm start is.
fn seeded(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    seed: f64,
) -> PopulationEvaluation {
    let mut cache = SubjectModeCache::new();
    for subject in &population.subjects {
        cache.record(subject.subject.clone(), vec![seed]);
    }
    evaluate(
        plan,
        population,
        policy,
        &FitConfig::default(),
        Some(&cache),
        None,
    )
    .unwrap()
}

fn named(modes: &[crate::conditional_hessian_audit::StartDependentMode]) -> Vec<(&str, ModeStart)> {
    modes
        .iter()
        .map(|mode| (mode.block.as_str(), mode.kept))
        .collect()
}

/// Fails under a closing evaluation that keeps the warm start's mode: from a start at -0.6, six
/// subjects' searches stop on a mode 5 to 11 nats above the one a search from the prior mean
/// finds, and the reported objective then depends on the path.
#[test]
fn the_reported_point_keeps_each_subjects_lower_mode_whatever_the_start() {
    let (plan, population) = fixture();
    let policy = threads(1);
    let config = FitConfig::default();
    let cold = evaluate(&plan, &population, &policy, &config, None, None).unwrap();

    let warm = seeded(&plan, &population, &policy, -0.6);
    let warm_objective = warm.objective_value().unwrap();
    let two = two_start_evaluation(&plan, &population, &policy, &config, warm).unwrap();
    assert_eq!(
        named(&two.start_dependent_modes),
        ["s06", "s07", "s10", "s15", "s16", "s18"]
            .map(|subject| (subject, ModeStart::PriorMean))
            .to_vec()
    );
    for mode in &two.start_dependent_modes {
        assert!(mode.prior_mean_start_joint_objective < mode.warm_start_joint_objective - 5.0);
    }
    // Every subject is at the mode the prior-mean search found, which here is the lower for all.
    let objective = two.evaluation.objective_value().unwrap();
    assert!(
        (objective - cold.objective_value().unwrap()).abs() < 1e-8,
        "{objective} against {}",
        cold.objective_value().unwrap()
    );
    assert!(objective < warm_objective - 1.0);
    let reason = not_converged_reason(warm_objective, &two).unwrap().unwrap();
    assert!(
        reason.starts_with("not converged") && reason.contains("subject s06"),
        "{reason}"
    );

    // From -0.4, s02's warm search finds a mode two nats below the prior mean's: it is kept and
    // named, the point does not move, and the fit is not unconverged by it.
    let warm = seeded(&plan, &population, &policy, -0.4);
    let warm_objective = warm.objective_value().unwrap();
    let two = two_start_evaluation(&plan, &population, &policy, &config, warm.clone()).unwrap();
    assert_eq!(
        named(&two.start_dependent_modes),
        vec![("s02", ModeStart::WarmStart)]
    );
    assert_eq!(two.evaluation.objective_value().unwrap(), warm_objective);
    assert_eq!(
        serde_json::to_value(&two.evaluation).unwrap(),
        serde_json::to_value(&warm).unwrap()
    );
    assert_eq!(not_converged_reason(warm_objective, &two).unwrap(), None);
}

/// A point whose warm modes are the prior-mean search's own is returned unchanged, with nothing
/// named, and the comparison is the same on one thread and on four.
#[test]
fn agreeing_starts_change_nothing_and_the_choice_is_thread_invariant() {
    let (plan, population) = fixture();
    let config = FitConfig::default();
    let one = threads(1);
    let cold = evaluate(&plan, &population, &one, &config, None, None).unwrap();
    let mut cache = SubjectModeCache::new();
    cache.record_from_population(&cold);
    let warm = evaluate(&plan, &population, &one, &config, Some(&cache), None).unwrap();
    let two = two_start_evaluation(&plan, &population, &one, &config, warm.clone()).unwrap();
    assert!(two.start_dependent_modes.is_empty());
    assert_eq!(
        serde_json::to_value(&two.evaluation).unwrap(),
        serde_json::to_value(&warm).unwrap()
    );

    let run = |policy: &RuntimePolicy| {
        let warm = seeded(&plan, &population, policy, -0.6);
        let two = two_start_evaluation(&plan, &population, policy, &config, warm).unwrap();
        (
            serde_json::to_value(&two.evaluation).unwrap(),
            two.start_dependent_modes,
        )
    };
    assert_eq!(run(&one), run(&threads(4)));
}
