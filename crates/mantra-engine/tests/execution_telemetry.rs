//! The execution counters of `mantra_engine::telemetry` (issue #17, stage 0).
//!
//! Telemetry is process-global, so this file holds exactly one test: an integration test binary is
//! its own process, and a single test in it cannot be counted into by another.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{evaluate_population, telemetry};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn plan(relative: &str) -> ExecutableModelPlan {
    load_model_package(&std::fs::read(root().join(relative)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(relative: &str) -> SegmentedPopulation {
    let loaded = load_event_document(&std::fs::read(root().join(relative)).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn counted(operation: impl FnOnce()) -> telemetry::ExecutionTelemetry {
    telemetry::reset();
    telemetry::enable();
    operation();
    telemetry::disable();
    telemetry::execution_snapshot()
}

#[test]
fn execution_counters_count_what_an_evaluation_repeats() {
    let oral = plan("fixtures/one_compartment_oral.model.json");
    let oral_population = population("fixtures/one_compartment_oral.events.json");
    let subjects = oral_population.subjects.len() as u64;
    let pooled = RuntimePolicy {
        num_threads: Some(2),
        ..RuntimePolicy::default()
    };

    // Off by default: an evaluation leaves every counter at zero.
    telemetry::reset();
    evaluate_population(&oral, &oral_population, &pooled).unwrap();
    let silent = telemetry::execution_snapshot();
    assert_eq!(silent.pool_builds, 0);
    assert_eq!(silent.event_stream_lowerings, 0);
    assert_eq!(silent.conditional_nll_hessian_calls, 0);
    assert_eq!(silent.line_searches, 0);

    // A requested thread count is a region the caller enters. The caller keeps the pool it
    // entered, so the uncounted evaluation above already built it and this one builds nothing;
    // a different width builds one. The ambient pool is neither entered nor built.
    let with_pool = counted(|| {
        evaluate_population(&oral, &oral_population, &pooled).unwrap();
    });
    assert_eq!((with_pool.pool_builds, with_pool.regions_entered), (0, 1));
    let wider = counted(|| {
        let wider = RuntimePolicy {
            num_threads: Some(3),
            ..RuntimePolicy::default()
        };
        evaluate_population(&oral, &oral_population, &wider).unwrap();
        evaluate_population(&oral, &oral_population, &wider).unwrap();
    });
    assert_eq!((wider.pool_builds, wider.regions_entered), (1, 2));
    let ambient = counted(|| {
        evaluate_population(&oral, &oral_population, &RuntimePolicy::default()).unwrap();
    });
    assert_eq!((ambient.pool_builds, ambient.regions_entered), (0, 0));
    for snapshot in [&with_pool, &wider, &ambient] {
        assert_eq!(snapshot.thread_requests_not_honoured, 0);
        assert_eq!(snapshot.outer_axes, 0);
        assert_eq!(snapshot.regions_inside_leaf_tasks, 0);
    }
    // One population evaluation is one leaf axis over the subjects, however it was scheduled.
    assert_eq!(
        (with_pool.leaf_axes, with_pool.subject_tasks),
        (1, subjects)
    );
    assert_eq!((ambient.leaf_axes, ambient.subject_tasks), (1, subjects));
    assert_eq!(wider.subject_tasks, 2 * subjects);
    assert_eq!(with_pool.group_tasks, 0);

    // The counts are a property of the evaluation, not of how it was scheduled.
    let without_regions = telemetry::ExecutionTelemetry {
        regions_entered: 0,
        regions_inherited: ambient.regions_inherited,
        ..with_pool.clone()
    };
    assert_eq!(without_regions, ambient);

    // Every conditional-mode search runs at least one Hessian-carrying iteration. Every
    // subject-level evaluation of the conditional objective used to lower the subject's event
    // stream again; an evaluation of the population now prepares it (`mantra_engine::prepared`)
    // and lowers each subject's stream once, however many passes read it. Two evaluations that
    // share no region each prepare their own.
    assert!(with_pool.conditional_nll_hessian_calls >= subjects);
    assert!(
        with_pool.conditional_nll_value_calls + with_pool.conditional_nll_hessian_calls
            > 5 * subjects
    );
    assert_eq!(with_pool.event_stream_lowerings, subjects);
    assert_eq!(wider.event_stream_lowerings, 2 * subjects);

    // Line-search bookkeeping closes: every search ends in exactly one of four ways, each search
    // that was not a noise step evaluated the objective at its starting point, and each trial
    // evaluated it once more.
    assert_eq!(
        with_pool.line_searches,
        with_pool.line_search_noise_steps
            + with_pool.line_search_first_trial_accepted
            + with_pool.line_search_later_trial_accepted
            + with_pool.line_search_exhausted
    );
    assert!(with_pool.line_search_trials >= with_pool.line_search_first_trial_accepted);
    assert_eq!(
        with_pool.conditional_nll_value_calls,
        with_pool.line_searches + with_pool.line_search_trials
    );
    assert_eq!(with_pool.leaf_axes_outside_regions, 0);
    assert_eq!(with_pool.covariate_plan_binds, 0);
    assert_eq!(with_pool.mixture_class_plan_binds, 0);

    // A covariate model binds the subject on every value-only evaluation of that subject, which
    // is every line-search trial.
    let covariate = plan("validation/covariates/fixtures/initial_covariate.model.json");
    let covariate_population = population("validation/covariates/fixtures/population.events.json");
    let bound = counted(|| {
        evaluate_population(&covariate, &covariate_population, &pooled).unwrap();
    });
    assert!(bound.conditional_nll_value_calls > covariate_population.subjects.len() as u64);
    assert!(bound.covariate_plan_binds >= bound.conditional_nll_value_calls);
    // Binding a subject's covariate values shares the compiled plan: thousands of binds, and
    // not one copy of the plan's body.
    assert!(bound.covariate_plan_binds > 100);
    assert_eq!(bound.plan_body_copies, 0);
    // Whether the model reads a covariate is asked on every bind and answered from one scan of
    // the plan's expressions, made at most once after the plan was compiled.
    assert!(bound.plan_data_read_scans <= 1);
    // Binding a subject's covariates leaves its records where they are: its stream is still
    // lowered once for the evaluation.
    assert_eq!(
        bound.event_stream_lowerings,
        covariate_population.subjects.len() as u64
    );

    // A mixture model binds one plan per class per subject evaluation.
    let mixture = plan("validation/population_mixture/fixtures/two_class_recovery.model.json");
    let classes = counted(|| {
        evaluate_population(&mixture, &oral_population, &pooled).unwrap();
    });
    assert_eq!(classes.mixture_class_plan_binds, 2 * subjects);

    // `reset` clears them.
    telemetry::reset();
    assert_eq!(
        telemetry::execution_snapshot().event_stream_lowerings,
        0,
        "reset must clear the execution counters"
    );
}
