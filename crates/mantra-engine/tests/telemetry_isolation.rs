//! A recorder counts its own run and nothing else (issue #174). A population evaluation recorded
//! while other threads run the same kind of work unrecorded counts exactly what it counts alone;
//! before recorders, the counters were process-global and a test read whatever else its binary
//! was running.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{evaluate_population, telemetry};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverPolicy,
    RuntimePolicy,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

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

/// The snapshot without the one field that is a wall time.
fn without_wall_time(mut snapshot: telemetry::TelemetrySnapshot) -> telemetry::TelemetrySnapshot {
    for row in &mut snapshot.by_order {
        row.construction_wall_time_ns = 0;
        row.mean_construction_wall_time_ns = 0.0;
    }
    snapshot
}

#[test]
fn a_recorded_evaluation_counts_the_same_beside_unrecorded_work() {
    let model = plan("fixtures/generic_ode_multi_route.model.json");
    let subjects = population("fixtures/generic_ode_multi_route.events.json");
    let policy = RuntimePolicy {
        num_threads: Some(2),
        generic_ode_solver: GenericOdeSolverPolicy {
            backend: GenericOdeBackendChoice::Integrator,
            ..GenericOdeSolverPolicy::default()
        },
        ..RuntimePolicy::default()
    };
    // Unrecorded first: the region's pool is built here, so neither recorded run below builds one.
    let unrecorded = evaluate_population(&model, &subjects, &policy).unwrap();
    let (alone, recorder) =
        telemetry::record(|| evaluate_population(&model, &subjects, &policy).unwrap());
    let (alone_solver, alone_execution) = (recorder.snapshot(), recorder.execution());
    assert!(alone_solver.total_segment_solves > 0);
    assert!(alone_solver.subject_evaluations > 0);
    assert!(alone.objective.is_some());
    // Recording changes no result.
    assert_eq!(
        alone.objective.map(f64::to_bits),
        unrecorded.objective.map(f64::to_bits),
        "a recorded evaluation moved"
    );

    let stop = AtomicBool::new(false);
    // Unrecorded evaluations completed: the control that the work beside the recorder was real.
    let noise = AtomicU64::new(0);
    let (beside_solver, beside_execution) = std::thread::scope(|threads| {
        for _ in 0..3 {
            threads.spawn(|| {
                // The default policy too: `auto` solves count their explicit attempts.
                let default_policy = RuntimePolicy::default();
                while !stop.load(Ordering::SeqCst) {
                    evaluate_population(&model, &subjects, &policy).unwrap();
                    evaluate_population(&model, &subjects, &default_policy).unwrap();
                    noise.fetch_add(1, Ordering::SeqCst);
                }
            });
        }
        // Wait for the noise to be running before recording, and record until it has run beside.
        let waiting = Instant::now();
        while noise.load(Ordering::SeqCst) == 0 {
            assert!(waiting.elapsed() < Duration::from_secs(120));
            std::thread::yield_now();
        }
        let recorder = telemetry::Recorder::new();
        let from = noise.load(Ordering::SeqCst);
        recorder.run(|| {
            evaluate_population(&model, &subjects, &policy).unwrap();
            while noise.load(Ordering::SeqCst) < from + 2 {
                assert!(waiting.elapsed() < Duration::from_secs(240));
                std::thread::yield_now();
            }
        });
        stop.store(true, Ordering::SeqCst);
        (recorder.snapshot(), recorder.execution())
    });
    assert_eq!(
        without_wall_time(beside_solver),
        without_wall_time(alone_solver)
    );
    assert_eq!(beside_execution, alone_execution);
}
