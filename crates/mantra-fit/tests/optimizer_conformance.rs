//! Issue #231: contracts every production optimizer shares, checked through the public API so they
//! hold across the plumbing consolidation.
//!
//! These are the cheap, always-on half of the characterization baseline. The exact-float half is
//! `just consolidation-invariance` (`validation/optimizer_consolidation/README.md`), which compares
//! two builds on one machine; nothing here pins a float.

use mantra_data::SegmentedPopulation;
use mantra_fit::{
    fit_bfgs, fit_euclidean, fit_fisher, fit_lbfgs, fit_natural_gradient, fit_rbfgs, fit_rtr,
    fit_with_optimizer, FitConfig, FitResult, OptimizerKind,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::Result;

type DirectEntry =
    fn(&ExecutableModelPlan, &SegmentedPopulation, &RuntimePolicy, &FitConfig) -> Result<FitResult>;

/// Every production optimizer with its direct entry point; `JointSimultaneous` has no
/// `FitResult`-returning one (its dispatch-versus-direct check lives beside its config in `lib.rs`).
const OPTIMIZERS: [(OptimizerKind, Option<DirectEntry>); 8] = [
    (OptimizerKind::NaturalGradient, Some(fit_natural_gradient)),
    (OptimizerKind::Fisher, Some(fit_fisher)),
    (OptimizerKind::Euclidean, Some(fit_euclidean)),
    (OptimizerKind::Bfgs, Some(fit_bfgs)),
    (OptimizerKind::Lbfgs, Some(fit_lbfgs)),
    (OptimizerKind::Rbfgs, Some(fit_rbfgs)),
    (OptimizerKind::Rtr, Some(fit_rtr)),
    (OptimizerKind::JointSimultaneous, None),
];

fn load(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = mantra_data::load_event_document(events).unwrap().document;
    (
        plan,
        mantra_data::compile_event_document(&document).unwrap(),
    )
}

fn simple() -> (ExecutableModelPlan, SegmentedPopulation) {
    load(
        include_bytes!("../../../validation/basic/fixtures/simple_initial.model.json"),
        include_bytes!("../../../validation/basic/fixtures/simple_population.events.json"),
    )
}

/// [`simple`] with every subject present twice, the copy under its own id: whatever fails in one
/// subject at a trial point fails in its copy too.
fn simple_with_twins() -> (ExecutableModelPlan, SegmentedPopulation) {
    let (plan, mut population) = simple();
    let twins: Vec<_> = population
        .subjects
        .iter()
        .map(|subject| {
            let id = mantra_types::SubjectId(format!("{}-twin", subject.subject.0));
            let mut twin = subject.clone();
            twin.subject = id.clone();
            for event in &mut twin.events {
                event.subject = id.clone();
            }
            twin
        })
        .collect();
    population.subjects.extend(twins);
    population.total_records *= 2;
    (plan, population)
}

/// Three subjects, one of which cannot be evaluated.
fn one_failing_subject() -> (ExecutableModelPlan, SegmentedPopulation) {
    load(
        include_bytes!(
            "../../../validation/error-handling/fixtures/oral_1eta_lognormal.model.json"
        ),
        include_bytes!("../../../validation/error-handling/fixtures/mixed_population.events.json"),
    )
}

fn iterations(max_iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations,
        ..FitConfig::default()
    }
}

/// The whole result as text, minus the per-thread evaluation counters and the backend the
/// dispatcher resolves and records (a direct call records neither the same way).
fn comparable(mut result: FitResult) -> String {
    for iteration in &mut result.iterations {
        iteration.evaluations = Default::default();
    }
    result.laplace_gradient_backend = None;
    serde_json::to_string_pretty(&result).unwrap()
}

/// The dispatcher adds validation and bookkeeping around an entry point, never arithmetic: the
/// fitted model, objective, convergence flag, labels, diagnostics and trace are the entry point's.
#[test]
fn dispatch_returns_exactly_what_the_entry_point_computes() {
    let (plan, population) = simple();
    let policy = RuntimePolicy::default();
    let config = iterations(3);
    for (kind, direct) in OPTIMIZERS {
        let Some(direct) = direct else { continue };
        let dispatched = fit_with_optimizer(kind, &plan, &population, &policy, &config).unwrap();
        assert_eq!(dispatched.iterations.len(), 3, "{kind:?} ran its budget");
        let direct = direct(&plan, &population, &policy, &config).unwrap();
        assert_eq!(comparable(dispatched), comparable(direct), "{kind:?}");
    }
}

/// A fit is bitwise independent of the thread count for every optimizer, evaluation counts
/// included: the whole serialized result is identical at 1 and 4 threads.
#[test]
fn every_optimizer_is_bitwise_identical_across_thread_counts() {
    let (plan, population) = simple();
    let config = iterations(2);
    for (kind, _) in OPTIMIZERS {
        let at = |threads| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            let result = fit_with_optimizer(kind, &plan, &population, &policy, &config).unwrap();
            serde_json::to_string_pretty(&result).unwrap()
        };
        assert_eq!(at(1), at(4), "{kind:?}");
    }
    // The joint step's other state (issue #282) evaluates its blocks through other functions.
    let non_centered = FitConfig {
        latent_coordinates: mantra_fit::LatentCoordinates::NonCentered,
        ..iterations(3)
    };
    let at = |threads| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        let result = fit_with_optimizer(
            OptimizerKind::JointSimultaneous,
            &plan,
            &population,
            &policy,
            &non_centered,
        )
        .unwrap();
        assert!(result.optimizer.contains("latent_coordinates=non-centered"));
        serde_json::to_string_pretty(&result).unwrap()
    };
    assert_eq!(at(1), at(4), "JointSimultaneous, non-centered");
}

/// Issue #264: when a trial point fails in several subjects, the subject its `rejection_detail`
/// names is the first failing one in canonical order, not whichever worker reported first — so the
/// trace is identical across thread counts and repeated runs.
///
/// The forcing fit: every subject of the eight-subject `basic` fixture is present twice, a mode
/// search may take two iterations, and the trust region starts at a radius of 120. The first trial
/// is then rejected on a `LaplaceLogDeterminant` failure of a subject and of its copy, which
/// fail together, so two workers race to report: the copy was seen first in one of two
/// single runs while this was set up. Which subject fails first in canonical order is the
/// search's business and has changed with it (`simple-02`, then `simple-01`); that it is the same
/// one at every thread count is what is held. (The fixture alone with a radius of 1000 used to
/// fail in `simple-01` and `simple-02`; since the mode search runs in the basis where the eta
/// prior is the identity, issue #280, no radius makes a subject of it fail at all.)
///
/// The fit declares no covariance pivot floor (issue #278). At this radius the first trial's Omega
/// has a smallest Cholesky pivot of `1.2e-15` of its variance, past the default floor, and with it
/// the fit refuses the point by name before any subject is evaluated: what is under test here is
/// the report of a point that was evaluated and failed.
#[test]
fn a_rejected_trial_names_the_same_subject_at_every_thread_count() {
    let (plan, population) = simple_with_twins();
    let config = FitConfig {
        max_iterations: 8,
        initial_step: 120.0,
        covariance_pivot_floor: Some(0.0),
        ..FitConfig::default()
    };
    let at = |threads| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            eta_max_iterations: 2,
            ..RuntimePolicy::default()
        };
        let result =
            fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy, &config).unwrap();
        let details: Vec<Option<String>> = result
            .iterations
            .iter()
            .map(|i| i.rejection_detail.clone())
            .collect();
        (details, comparable(result))
    };
    let (reference_details, reference) = at(1);
    let named: Vec<&String> = reference_details
        .iter()
        .flatten()
        .filter(|d| d.contains("subject simple-0") && d.contains(" failed during "))
        .collect();
    assert!(
        !named.is_empty(),
        "the forcing fit no longer rejects a trial on a subject failure: {reference_details:?}"
    );
    // A subject and its copy fail together, and the subject sorts first.
    assert!(
        named.iter().all(|d| !d.contains("-twin failed during ")),
        "a copy was named before its original: {reference_details:?}"
    );
    for threads in [1, 2, 4, 8] {
        for run in 0..30 {
            let (details, serialized) = at(threads);
            assert_eq!(details, reference_details, "{threads} threads, run {run}");
            assert_eq!(serialized, reference, "{threads} threads, run {run}: fit");
        }
    }
}

/// A subject that fails stays in the denominator: every optimizer that accepts captured failures
/// reports the same one failed subject out of three in its final evaluation, rather than
/// returning a clean two-subject fit.
#[test]
fn a_captured_subject_failure_stays_in_every_optimizers_report() {
    let (plan, population) = one_failing_subject();
    let policy = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    let mut reported = 0;
    for (kind, _) in OPTIMIZERS {
        let result = match fit_with_optimizer(kind, &plan, &population, &policy, &iterations(3)) {
            Ok(result) => result,
            // `JointSimultaneous` has no per-subject capture; it must fail, not drop the subject.
            Err(error) => {
                assert_eq!(kind, OptimizerKind::JointSimultaneous, "{kind:?}: {error}");
                continue;
            }
        };
        let evaluation = &result.population_evaluation;
        assert_eq!(evaluation.total_subjects, 3, "{kind:?}");
        assert_eq!(evaluation.failed_subjects, 1, "{kind:?}");
        assert_eq!(evaluation.evaluated_subjects, 2, "{kind:?}");
        assert_eq!(evaluation.failures.len(), 1, "{kind:?}");
        reported += 1;
    }
    assert_eq!(reported, 7);
}

/// What a trace entry carries is part of the public result: line-search optimizers report a step
/// length and no radius; trust-region optimizers report the radius they solved in.
#[test]
fn trace_entries_carry_the_fields_their_family_defines() {
    let (plan, population) = simple();
    let policy = RuntimePolicy::default();
    for (kind, _) in OPTIMIZERS {
        let result = fit_with_optimizer(kind, &plan, &population, &policy, &iterations(2)).unwrap();
        let trust_region = matches!(kind, OptimizerKind::Rtr | OptimizerKind::JointSimultaneous);
        for (index, iteration) in result.iterations.iter().enumerate() {
            assert_eq!(iteration.iteration, index, "{kind:?}");
            assert_eq!(
                iteration.trust_region_radius.is_some(),
                trust_region,
                "{kind:?}"
            );
            assert!(iteration.objective.is_finite(), "{kind:?}");
            assert!(iteration.gradient_norm.is_finite(), "{kind:?}");
        }
        assert!(
            result.iterations[0].evaluations.objective > 0,
            "{kind:?} counts its objective evaluations"
        );
    }
}

/// A candidate population evaluation is counted as a trial: an iteration that took a step
/// evaluated at least one candidate, and the trace says so.
///
/// Fails under: an optimizer's search evaluating candidates without counting them, which R-BFGS
/// did (its trace reported zero trials for every step it took).
#[test]
fn an_iteration_that_took_a_step_counts_the_trial_it_evaluated() {
    let (plan, population) = simple();
    let policy = RuntimePolicy::default();
    for (kind, _) in OPTIMIZERS {
        // `JointSimultaneous` steps on a joint objective over fixed effects and random effects
        // that is not a population evaluation; its trace counts only the initial one.
        if kind == OptimizerKind::JointSimultaneous {
            continue;
        }
        let result = fit_with_optimizer(kind, &plan, &population, &policy, &iterations(3)).unwrap();
        let stepped = result
            .iterations
            .iter()
            .filter(|iteration| iteration.step > 0.0)
            .collect::<Vec<_>>();
        assert!(!stepped.is_empty(), "{kind:?} took a step");
        for iteration in stepped {
            assert!(
                iteration.evaluations.trial >= 1,
                "{kind:?} iteration {} reports {:?}",
                iteration.iteration,
                iteration.evaluations
            );
        }
    }
}

/// A fit's trace counts that fit's evaluations only, whether it is reached through the dispatcher
/// or called directly.
///
/// Fails under: only the dispatcher resetting the per-thread counters, so a second direct call on
/// the same thread reported the first fit's closing evaluations in its first trace entry.
#[test]
fn a_direct_entry_point_starts_its_evaluation_counts_from_zero() {
    let (plan, population) = simple();
    let policy = RuntimePolicy::default();
    let config = iterations(2);
    for (kind, direct) in OPTIMIZERS {
        let Some(direct) = direct else { continue };
        let first = direct(&plan, &population, &policy, &config).unwrap();
        let second = direct(&plan, &population, &policy, &config).unwrap();
        assert_eq!(
            first.iterations[0].evaluations, second.iterations[0].evaluations,
            "{kind:?}"
        );
        let dispatched = fit_with_optimizer(kind, &plan, &population, &policy, &config).unwrap();
        assert_eq!(
            dispatched.iterations[0].evaluations, second.iterations[0].evaluations,
            "{kind:?}"
        );
    }
}
