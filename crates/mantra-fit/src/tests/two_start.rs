//! The two-start evaluation of a reported point (issue #392), on the hidden-Markov FEV1 fixture (the
//! univariate example before issue #385), whose subjects' conditionals have several modes there.

use crate::conditional_hessian_audit::ModeStart;
use crate::two_start::{evaluate, not_converged_reason, two_start_evaluation};
use crate::FitConfig;
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{PopulationEvaluation, SubjectModeCache};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let package = load_model_package(include_bytes!(
        "../../../../fixtures/hidden_markov_fev1_emission_treatment.model.json"
    ))
    .unwrap()
    .package;
    let events = load_event_document(include_bytes!(
        "../../../../fixtures/hidden_markov_fev1_emission_treatment.events.json"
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

/// Fails under a closing evaluation that keeps the warm start's mode: from a start at -0.6, seven
/// subjects' searches stop on a mode above the one the cold search finds (six of them 5 to 11
/// nats above; s02's lower mode is the one a cold search reaches only from its extra starts,
/// issue #386), and the reported objective then depends on the path.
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
        ["s02", "s06", "s07", "s10", "s15", "s16", "s18"]
            .map(|subject| (subject, ModeStart::PriorMean))
            .to_vec()
    );
    for mode in &two.start_dependent_modes {
        assert!(
            mode.prior_mean_start_joint_objective < mode.warm_start_joint_objective - 1.0,
            "{mode:?}"
        );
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

    // From -0.4, s02's warm search finds a mode two nats below the one a search from the prior
    // mean alone reaches (an evaluation seeded at zero searches from that one start): it is kept
    // and named, the point does not move, and the fit is not unconverged by it.
    let warm = seeded(&plan, &population, &policy, -0.4);
    let warm_objective = warm.objective_value().unwrap();
    let two = crate::two_start::merge_two_starts(
        &plan,
        &population,
        &policy,
        &config,
        warm.clone(),
        seeded(&plan, &population, &policy, 0.0),
        ModeStart::WarmStart,
    )
    .unwrap();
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

/// A run whose warm modes are the higher ones from a start at -0.6, and an episode that moves
/// nothing and reports a converged stop: what a fit that stopped on the warm surface hands over.
fn stuck_run<'a>(
    plan: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    config: &'a FitConfig,
) -> crate::run_context::FitRunContext<'a> {
    let mut run =
        crate::run_context::FitRunContext::start(plan, population, policy, config).unwrap();
    let warm = seeded(plan, population, policy, -0.6);
    run.cache = SubjectModeCache::new();
    run.cache.record_from_population(&warm);
    run.objective = warm.objective_value().unwrap();
    run.evaluation = warm;
    run
}

fn converged_episode(
    calls: &std::cell::Cell<usize>,
) -> impl FnMut(
    &mut crate::run_context::FitRunContext<'_>,
    usize,
) -> mantra_types::Result<crate::episode::EpisodeEnd>
       + '_ {
    move |_, _| {
        calls.set(calls.get() + 1);
        Ok(crate::episode::EpisodeEnd::new(
            true,
            None,
            crate::episode::EpisodeStop::Gradient,
        ))
    }
}

/// Fails under a fitter that stops where its closing evaluation finds lower modes (issue #385):
/// the run adopts the six subjects' prior-mean modes, resumes one episode from them, and reports
/// the lower objective as converged, with the resumption named.
#[test]
fn a_fit_resumes_from_the_lower_modes_its_closing_evaluation_finds() {
    let (plan, population) = fixture();
    let policy = threads(1);
    let config = FitConfig::default();
    let cold = evaluate(&plan, &population, &policy, &config, None, None)
        .unwrap()
        .objective_value()
        .unwrap();
    let calls = std::cell::Cell::new(0);
    let mut driver = crate::episode::LineSearchDriver {
        run: stuck_run(&plan, &population, &policy, &config),
        episode: converged_episode(&calls),
    };
    let stuck = driver.run.objective;
    let driven = crate::saddle_audit::drive(&mut driver).unwrap();
    assert_eq!(
        calls.get(),
        2,
        "the first episode and one resumed from the lower modes"
    );
    assert_eq!(driven.lower_mode_resumes.len(), 1);
    assert_eq!(
        driven.lower_mode_resumes[0].subjects,
        ["s02", "s06", "s07", "s10", "s15", "s16", "s18"]
    );
    assert_eq!(driven.lower_mode_resumes[0].from, stuck);
    let result = crate::saddle_audit::finish(driver.run, ("test", "test"), driven).unwrap();
    assert!(result.converged, "{:?}", result.boundary_diagnostics);
    assert!(
        (result.objective - cold).abs() < 1e-8,
        "{} against {cold}",
        result.objective
    );
    assert!(result.objective < stuck - 1.0);
    assert!(result
        .boundary_diagnostics
        .iter()
        .any(|line| line.starts_with("lower_mode_resume:") && line.contains("subject s06")));
    assert!(!result
        .boundary_diagnostics
        .iter()
        .any(|line| line.starts_with("not converged")));
    let decomposition = result.objective_decomposition.as_deref().unwrap();
    assert!(decomposition
        .accepted
        .iter()
        .any(|point| point.cause == crate::objective_trace::AcceptanceCause::LowerModes));
}

/// With no budget left the fit does not resume: it reports the lower modes' objective as not
/// converged, as before issue #385, from the closing evaluation it ran once.
#[test]
fn a_fit_with_no_budget_left_reports_the_lower_modes_as_not_converged() {
    let (plan, population) = fixture();
    let policy = threads(1);
    let config = FitConfig {
        max_iterations: 0,
        ..FitConfig::default()
    };
    let calls = std::cell::Cell::new(0);
    let mut driver = crate::episode::LineSearchDriver {
        run: stuck_run(&plan, &population, &policy, &config),
        episode: converged_episode(&calls),
    };
    let driven = crate::saddle_audit::drive(&mut driver).unwrap();
    assert_eq!(calls.get(), 1);
    assert!(driven.lower_mode_resumes.is_empty());
    let result = crate::saddle_audit::finish(driver.run, ("test", "test"), driven).unwrap();
    assert!(!result.converged);
    assert!(result
        .boundary_diagnostics
        .iter()
        .any(|line| line.starts_with("not converged") && line.contains("subject s06")));
}

/// The fixture under a two-class population mixture (issue #400): each class's conditional is
/// searched from its own warm start, so each is compared apart.
fn mixture_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let mut document: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../../fixtures/hidden_markov_fev1_emission_treatment.model.json"
    ))
    .unwrap();
    document["scientific_model"]["population_mixture"] = serde_json::json!({
        "id": "COHORT", "classes": [{"id": "LOW"}, {"id": "HIGH"}],
        "weights": {"kind": "fixed", "values": [0.4, 0.6]}});
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    (plan, fixture().1)
}

/// Every class of every subject warm-started at `seed`.
fn class_seeded(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    seed: f64,
) -> mantra_engine::MixtureModeCache {
    let mut cache = mantra_engine::MixtureModeCache::new();
    for class in &plan.population_mixture.as_ref().unwrap().classes {
        for subject in &population.subjects {
            cache
                .class_mut(&class.id)
                .record(subject.subject.clone(), vec![seed]);
        }
    }
    cache
}

/// Fails under a closing evaluation that keeps a mixture's warm evaluation (issue #400): each
/// class of each subject is compared apart, named with its class, kept at its lower mode, and the
/// subject's term is the mixture at the kept modes, so the objective is the prior-mean one.
#[test]
fn a_mixture_keeps_each_classs_lower_mode() {
    let (plan, population) = mixture_fixture();
    let policy = threads(1);
    let config = FitConfig::default();
    let cold = evaluate(&plan, &population, &policy, &config, None, None).unwrap();
    let seeds = class_seeded(&plan, &population, -0.6);
    let warm = evaluate(&plan, &population, &policy, &config, None, Some(&seeds)).unwrap();
    let warm_objective = warm.objective_value().unwrap();
    let two = two_start_evaluation(&plan, &population, &policy, &config, warm).unwrap();

    let named: Vec<(&str, Option<&str>)> = two
        .start_dependent_modes
        .iter()
        .map(|mode| (mode.block.as_str(), mode.class.as_deref()))
        .collect();
    assert!(named.contains(&("s06", Some("LOW"))), "{named:?}");
    assert!(named.contains(&("s06", Some("HIGH"))), "{named:?}");
    assert!(two
        .start_dependent_modes
        .iter()
        .all(|mode| mode.class.is_some() && mode.kept == ModeStart::PriorMean));
    let objective = two.evaluation.objective_value().unwrap();
    assert!(
        (objective - cold.objective_value().unwrap()).abs() < 1e-8,
        "{objective} against {}",
        cold.objective_value().unwrap()
    );
    assert!(objective < warm_objective - 1.0);
    // The classes' next searches start where the reported point holds each class.
    let kept = two.mixture_seeds.as_ref().unwrap();
    for subject in &two.evaluation.subjects {
        for class in &subject.mixture.as_ref().unwrap().classes {
            assert_eq!(
                kept.class(&class.class).unwrap().seed_for(&subject.subject),
                Some(class.evaluation.eta.as_slice())
            );
        }
    }
    let reason = not_converged_reason(warm_objective, &two).unwrap().unwrap();
    assert!(reason.contains("subject s06,"), "{reason}");
    assert_eq!(reason.matches("subject s06").count(), 1, "{reason}");
}

/// A mixture fit that stopped on its classes' higher modes resumes from the lower ones through
/// the single-level episode path (issues #385, #400).
#[test]
fn a_mixture_fit_resumes_from_its_classes_lower_modes() {
    let (plan, population) = mixture_fixture();
    let policy = threads(1);
    let config = FitConfig::default();
    let cold = evaluate(&plan, &population, &policy, &config, None, None)
        .unwrap()
        .objective_value()
        .unwrap();
    let mut run =
        crate::run_context::FitRunContext::start(&plan, &population, &policy, &config).unwrap();
    let seeds = class_seeded(&plan, &population, -0.6);
    let warm = evaluate(&plan, &population, &policy, &config, None, Some(&seeds)).unwrap();
    run.mixture_cache = seeds;
    run.cache = SubjectModeCache::new();
    run.cache.record_from_population(&warm);
    run.objective = warm.objective_value().unwrap();
    run.evaluation = warm;
    let stuck = run.objective;
    let calls = std::cell::Cell::new(0);
    let mut driver = crate::episode::LineSearchDriver {
        run,
        episode: converged_episode(&calls),
    };
    let driven = crate::saddle_audit::drive(&mut driver).unwrap();
    assert_eq!(calls.get(), 2);
    assert_eq!(driven.lower_mode_resumes.len(), 1);
    assert!(driven.lower_mode_resumes[0]
        .subjects
        .contains(&"s06".to_string()));
    let result = crate::saddle_audit::finish(driver.run, ("test", "test"), driven).unwrap();
    assert!(result.converged, "{:?}", result.boundary_diagnostics);
    assert!(
        (result.objective - cold).abs() < 1e-8,
        "{} against {cold}",
        result.objective
    );
    assert!(result.objective < stuck - 1.0);
}

/// The per-class comparison is the same on one thread and on four.
#[test]
fn a_mixtures_comparison_is_thread_invariant() {
    let (plan, population) = mixture_fixture();
    let config = FitConfig::default();
    let run = |policy: &RuntimePolicy| {
        let seeds = class_seeded(&plan, &population, -0.6);
        let warm = evaluate(&plan, &population, policy, &config, None, Some(&seeds)).unwrap();
        let two = two_start_evaluation(&plan, &population, policy, &config, warm).unwrap();
        (
            serde_json::to_value(&two.evaluation).unwrap(),
            two.start_dependent_modes,
        )
    };
    assert_eq!(run(&threads(1)), run(&threads(4)));
}
