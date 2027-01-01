//! Issue #136 decision-gate profiling round 1 (allocation half): counts total heap allocations
//! and bytes across the same Tier 6 (`tier6_mm_oral_sparse`) `Rtr` fit that
//! `profile_generic_ode_tape.rs` samples with pprof, then divides by the same
//! `mantra_engine::telemetry`-derived RHS/Jacobian call-count lower bound to get an approximate
//! allocations-per-call figure — the other half of #136's "allocations and nanoseconds per
//! RHS/JVP call" ask.
//!
//! **Purely diagnostic — no production code changes.** Kept as a separate binary from
//! `profile_generic_ode_tape.rs` on purpose: `examples/support/heap.rs`'s standing convention is
//! that allocator-instrumentation runs and wall-clock/pprof runs are never combined in one
//! process, since counting every allocation is itself far slower than the thing being measured
//! and would skew both the flamegraph's sample distribution and the fit's own wall time. Mirrors
//! `crates/mantra-model/examples/higher_order_dual_scaling.rs`'s `CountingAllocator` pattern.
//!
//! On-demand only (`just generic-ode-tape-evaluator-profile`) — see
//! `validation/generic_ode_tape_evaluator/README.md`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use mantra_data::{compile_events, load_event_document};
use mantra_engine::{simulate_population_stochastic, telemetry, SimulationConfig};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, RuntimePolicy};

#[path = "support/calibration_ladder.rs"]
mod calibration_ladder_support;
use calibration_ladder_support::population_from_simulated_replicate;

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static ALLOCATED_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

const FIT_ITERATIONS: usize = 10;

/// Matches `profile_generic_ode_tape.rs`'s (and `calibration_ladder.rs`'s) own seed, so this
/// spike's simulated dataset is drawn from the same keyed-ChaCha8 stream point.
const SEED: u64 = 20260910;

fn allocation_snapshot() -> (usize, usize) {
    (
        ALLOCATIONS.load(Ordering::Relaxed),
        ALLOCATED_BYTES.load(Ordering::Relaxed),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures_dir = root.join("validation/calibration_ladder/fixtures");
    let tape_reports_dir = root.join("validation/generic_ode_tape_evaluator/reports");
    fs::create_dir_all(&tape_reports_dir)?;

    let events_path = fixtures_dir.join("tier6_mm_oral_sparse.events.json");
    let truth_model_path = fixtures_dir.join("tier6_mm_oral_sparse_truth.model.json");
    let initial_model_path = fixtures_dir.join("tier6_mm_oral_sparse_initial.model.json");

    let events_bytes = fs::read(&events_path)?;
    let truth_bytes = fs::read(&truth_model_path)?;
    let initial_bytes = fs::read(&initial_model_path)?;

    let event_res = load_event_document(&events_bytes)?;
    let population = compile_events(&event_res.document.records)?;
    let truth_plan = load_model_package(&truth_bytes)?.package.compile()?;
    let initial_plan = load_model_package(&initial_bytes)?.package.compile()?;

    let policy = RuntimePolicy {
        num_threads: Some(1),
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };

    // Same rationale as profile_generic_ode_tape.rs: the checked-in events file's own
    // observation values are simulated-observation placeholders, not real data.
    let run_id = "generic-ode-tape-evaluator-allocations".to_string();
    let sim_config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: SEED,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: Some(run_id.clone()),
        capture_failures: true,
        generic_ode_solver: policy.generic_ode_solver,
    };
    let simulation_report =
        simulate_population_stochastic(&truth_plan, &population, &sim_config, &policy, &run_id)?;
    let (replicate_population, _simulated_subject_count) =
        population_from_simulated_replicate(&population, &simulation_report, 0);

    let config = FitConfig {
        max_iterations: FIT_ITERATIONS,
        gradient_tolerance: 1e-4,
        objective_tolerance: 1e-9,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    let recorder = telemetry::Recorder::new();
    let (fit, before, after) = recorder.run(|| {
        println!(
            "Counting allocations for Rtr fit on tier6_mm_oral_sparse (single-thread, {} iterations)...",
            config.max_iterations
        );
        let before = allocation_snapshot();
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &initial_plan,
            &replicate_population,
            &policy,
            &config,
        );
        let after = allocation_snapshot();
        (fit, before, after)
    });
    let fit = fit?;

    let snapshot = recorder.snapshot();

    let total_allocations = after.0 - before.0;
    let total_allocated_bytes = after.1 - before.1;
    let total_newton_iterations: u64 = snapshot.by_order.iter().map(|o| o.newton_iterations).sum();
    let total_linear_solver_setups: u64 = snapshot
        .by_order
        .iter()
        .map(|o| o.linear_solver_setups)
        .sum();
    let rhs_and_jacobian_calls_lower_bound = total_newton_iterations + total_linear_solver_setups;

    let allocations_per_call_upper_bound = if rhs_and_jacobian_calls_lower_bound > 0 {
        total_allocations as f64 / rhs_and_jacobian_calls_lower_bound as f64
    } else {
        0.0
    };
    let bytes_per_call_upper_bound = if rhs_and_jacobian_calls_lower_bound > 0 {
        total_allocated_bytes as f64 / rhs_and_jacobian_calls_lower_bound as f64
    } else {
        0.0
    };

    let summary = serde_json::json!({
        "schema_version": "mantra.validation.generic-ode-tape-evaluator-allocations/v1alpha1",
        "description": "Issue #136 decision-gate profiling: total heap allocations across a \
            Tier 6 generic_ode fit, divided by the same telemetry-derived RHS/Jacobian call-count \
            lower bound profile_generic_ode_tape.rs uses. Caveat: this counts EVERY allocation in \
            the fit (optimizer bookkeeping, uncertainty machinery if any, population-loop \
            allocations), not only ones inside ode_derivative_forward/evaluate_expression_forward \
            -- so the per-call figures below are upper bounds on what a tape rewrite could save,
            not an isolated measurement of the map/tree-walk path alone.",
        "fixture": "tier6_mm_oral_sparse",
        "optimizer": "rtr",
        "threads": 1,
        "max_iterations": config.max_iterations,
        "converged": fit.converged,
        "final_objective": fit.objective,
        "total_allocations": total_allocations,
        "total_allocated_bytes": total_allocated_bytes,
        "total_newton_iterations": total_newton_iterations,
        "total_linear_solver_setups": total_linear_solver_setups,
        "rhs_and_jacobian_calls_lower_bound": rhs_and_jacobian_calls_lower_bound,
        "allocations_per_call_upper_bound": allocations_per_call_upper_bound,
        "bytes_per_call_upper_bound": bytes_per_call_upper_bound,
    });

    let summary_path = tape_reports_dir.join("generic_ode_tape_evaluator_allocations.json");
    fs::write(&summary_path, serde_json::to_vec_pretty(&summary)?)?;
    println!("Wrote {}", summary_path.display());
    println!(
        "{} total allocations ({} bytes) over {} calls lower bound => ~{:.1} allocations/call, ~{:.0} bytes/call (upper bounds)",
        total_allocations,
        total_allocated_bytes,
        rhs_and_jacobian_calls_lower_bound,
        allocations_per_call_upper_bound,
        bytes_per_call_upper_bound,
    );

    Ok(())
}
