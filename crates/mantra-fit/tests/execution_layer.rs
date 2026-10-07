//! How a fit, an uncertainty report and an importance-sampling run use the execution layer
//! (issue #17, stage 1).
//!
//! The execution counters are process-global, so this file holds exactly one test.

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_engine::telemetry::{self, ExecutionTelemetry};
use mantra_fit::{
    estimate_sir_uncertainty, fit_with_optimizer, FitConfig, FitResult, OptimizerKind, SirRequest,
    SirStage,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};

fn fixture() -> (ModelPackage, SegmentedPopulation) {
    let package = load_model_package(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/positive_initial.model.json"
    ))
    .unwrap()
    .package;
    let events = load_event_document(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/population.events.json"
    ))
    .unwrap();
    (package, compile_events(&events.document.records).unwrap())
}

fn counted<R>(operation: impl FnOnce() -> R) -> (R, ExecutionTelemetry) {
    telemetry::reset();
    telemetry::enable();
    let result = operation();
    telemetry::disable();
    (result, telemetry::execution_snapshot())
}

fn threads(count: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(count),
        ..RuntimePolicy::default()
    }
}

#[test]
fn a_fit_enters_one_region_and_outer_fits_equal_the_fit_run_alone() {
    let (package, population) = fixture();
    let plan = package.compile().unwrap();
    let config = FitConfig {
        max_iterations: 8,
        ..FitConfig::default()
    };
    let fit = |policy: &RuntimePolicy| -> FitResult {
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, policy, &config).unwrap()
    };

    // One fit under a thread request enters one region and builds one pool. Every population
    // evaluation, gradient and Hessian-vector product inside it asks for the same thread count
    // and inherits that region; before the execution layer each of them built a pool of its own.
    let (alone, counters) = counted(|| fit(&threads(2)));
    assert_eq!((counters.pool_builds, counters.regions_entered), (1, 1));
    assert!(
        counters.regions_inherited >= 8,
        "an 8-iteration fit evaluates the population at least once per iteration: {counters:?}"
    );
    assert_eq!(counters.thread_requests_not_honoured, 0);
    // No leaf axis of the fit runs outside the region: the fixed-effect metric maps subjects
    // through an operator that takes no policy, and used to run on the ambient pool whatever
    // thread count the fit was given.
    assert_eq!(counters.leaf_axes_outside_regions, 0);
    assert_eq!(counters.outer_axes, 0);
    // Subjects are the only leaf axis of this fit, mapped whole every time, and no subject task
    // opens parallel work of its own.
    let subjects = population.subjects.len() as u64;
    assert_eq!(counters.subject_tasks, counters.leaf_axes * subjects);
    assert_eq!(counters.regions_inside_leaf_tasks, 0);

    // The same fit as the tasks of an outer axis: each worker's fit inherits the worker's private
    // pool, builds nothing, and returns exactly what the fit returns alone, evaluation counts
    // included (they are kept per thread, so a fit started on top of another one would corrupt
    // them).
    let (together, outer) = counted(|| {
        mantra_exec::map_outer(mantra_exec::Axis::Replicate, Some(3), 6, |_| {
            fit(&threads(2))
        })
        .unwrap()
    });
    let alone = serde_json::to_value(&alone).unwrap();
    assert!(alone["iterations"]
        .as_array()
        .is_some_and(|iterations| iterations.len() >= 2));
    for (index, fitted) in together.iter().enumerate() {
        assert_eq!(
            serde_json::to_value(fitted).unwrap(),
            alone,
            "outer fit {index}"
        );
    }
    assert_eq!((outer.outer_axes, outer.outer_axis_workers), (1, 3));
    assert_eq!(
        outer.pool_builds, 3,
        "one private pool per worker, none per fit"
    );
    assert_eq!(outer.regions_entered, 0);
    assert_eq!(outer.thread_requests_not_honoured, 0);
    assert_eq!(outer.leaf_axes_outside_regions, 0);
    assert_eq!(outer.subject_tasks, 6 * counters.subject_tasks);
    assert_eq!(outer.regions_inside_leaf_tasks, 0);

    // Importance sampling: the candidate draws are the outer axis, inside the requested width.
    let (_, sir) = counted(|| {
        let fitted: FitResult = serde_json::from_slice(include_bytes!(
            "../../../validation/geometric_uncertainty/reports/positive_fit.json"
        ))
        .unwrap();
        estimate_sir_uncertainty(
            &package,
            &fitted,
            &population,
            &threads(3),
            &SirRequest {
                schedule: vec![SirStage {
                    candidates: 24,
                    resamples: 8,
                }],
                ..SirRequest::default()
            },
        )
        .unwrap()
    });
    assert_eq!((sir.outer_axes, sir.outer_axis_workers), (1, 3));
    assert_eq!(
        sir.pool_builds, 4,
        "the caller's region and three draw workers: {sir:?}"
    );
    assert_eq!(sir.thread_requests_not_honoured, 0);
    assert_eq!(sir.leaf_axes_outside_regions, 0);

    // The simultaneous fitter evaluates its merit through its own subject loop.
    let (_, simultaneous) = counted(|| {
        fit_with_optimizer(
            OptimizerKind::JointSimultaneous,
            &plan,
            &population,
            &threads(2),
            &FitConfig {
                max_iterations: 3,
                ..FitConfig::default()
            },
        )
        .unwrap()
    });
    assert!(simultaneous.leaf_axes > 0);
    assert_eq!(simultaneous.leaf_axes_outside_regions, 0);
    assert_eq!(simultaneous.thread_requests_not_honoured, 0);
    assert_eq!(sir.regions_inside_leaf_tasks, 0);

    // The counts are deterministic, so the README's table is this test's own output: written
    // with `MANTRA_WRITE_EVIDENCE` set, compared with the committed report otherwise.
    let layer = |snapshot: &ExecutionTelemetry| {
        serde_json::json!({
            "pool_builds": snapshot.pool_builds,
            "regions_entered": snapshot.regions_entered,
            "regions_inherited": snapshot.regions_inherited,
            "outer_axes": snapshot.outer_axes,
            "outer_axis_workers": snapshot.outer_axis_workers,
            "leaf_axes": snapshot.leaf_axes,
            "subject_tasks": snapshot.subject_tasks,
            "regions_inside_leaf_tasks": snapshot.regions_inside_leaf_tasks,
            "leaf_axes_outside_regions": snapshot.leaf_axes_outside_regions,
            "thread_requests_not_honoured": snapshot.thread_requests_not_honoured,
        })
    };
    let evidence = serde_json::json!({
        "issue": 17,
        "stage": 1,
        "fixture": "validation/geometric_uncertainty (positive_initial model, population events)",
        "subjects": subjects,
        "rows": [
            {"workload": "one fit, 8 rtr iterations", "threads_requested": 2,
             "counters": layer(&counters)},
            {"workload": "six such fits as an outer axis", "threads_requested": 3,
             "counters": layer(&outer)},
            {"workload": "importance sampling, 24 candidate draws", "threads_requested": 3,
             "counters": layer(&sir)},
        ],
    });
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/execution/reports/execution_layer_counters.json");
    if std::env::var_os("MANTRA_WRITE_EVIDENCE").is_some() {
        std::fs::write(
            &path,
            serde_json::to_string_pretty(&evidence).unwrap() + "\n",
        )
        .unwrap();
    } else {
        let committed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            committed, evidence,
            "the execution-layer counters changed: rerun `just execution-layer-counters`"
        );
    }
}
