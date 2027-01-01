//! Issue #136 decision-gate profiling round 1: pprof/flamegraph sampling of a `generic_ode`
//! population fit, to see what fraction of wall time is actually spent in the per-RHS-call
//! `BTreeMap` construction and tree-walk expression evaluation #136 flags, versus diffsol's own
//! stepping/linear-algebra.
//!
//! **Purely diagnostic — no production code changes.** Mirrors `profile_large_scale.rs`'s
//! pattern exactly (single-threaded pprof-wrapped `fit_with_optimizer` call, checked-in
//! flamegraph SVG plus a top-self-time-function JSON summary) applied to the Tier 6
//! (`tier6_mm_oral_sparse`) calibration-ladder fixture, which is the exact fixture #136's own
//! motivation section names ("It can therefore matter substantially on Tier 6 despite its
//! two-state physical model").
//!
//! Also reads `mantra_engine::telemetry`'s existing (zero-new-code) per-order counters —
//! `newton_iterations` and `linear_solver_setups` are diffsol's own per-solve counts of RHS
//! residual evaluations and Jacobian/LU factorizations respectively — to convert this run's total
//! wall time into an approximate nanoseconds-per-RHS-call and nanoseconds-per-Jacobian-call
//! figure, dividing the flamegraph's self-time share for map-construction/tree-walk-evaluation
//! frames against those call counts. See `validation/generic_ode_tape_evaluator/README.md` for
//! the full method and the resulting decision-gate recommendation.
//!
//! Allocation counts are measured separately by
//! `generic_ode_tape_evaluator_allocations.rs` (same fixture, same fit config, no pprof) — per
//! `examples/support/heap.rs`'s standing convention, allocator instrumentation and wall-clock
//! timing are never combined in one run.
//!
//! On-demand only (`just generic-ode-tape-evaluator-profile`) — deliberately not part of `just
//! validation`, matching every other research-spike precedent in this repo
//! (`generic_ode_solver_comparison`, `logdet_chart_curvature_spike`, `validation/profiling`).

#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::{simulate_population_stochastic, telemetry, SimulationConfig};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, RuntimePolicy};
#[cfg(unix)]
use pprof::{ProfilerGuardBuilder, Report};

#[path = "support/calibration_ladder.rs"]
mod calibration_ladder_support;
use calibration_ladder_support::population_from_simulated_replicate;

/// Small enough that a handful of iterations still finishes in a few seconds (Tier 6 is 8
/// subjects/32 records), but enough Newton/BDF activity for pprof's 1000 Hz sampler and the
/// telemetry counters below to accumulate a meaningful number of samples.
const FIT_ITERATIONS: usize = 10;

/// Matches `calibration_ladder.rs`'s own seed, so this spike's simulated dataset is drawn from
/// the same keyed-ChaCha8 stream point as that harness's replicate 0.
const SEED: u64 = 20260910;

/// pprof samples with unix signals; there is no sampler to wrap elsewhere.
#[cfg(not(unix))]
fn main() {
    eprintln!("this profiling example needs pprof, which samples only on unix");
    std::process::exit(2);
}

#[cfg(unix)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures_dir = root.join("validation/calibration_ladder/fixtures");
    let assets_dir = root.join("validation/profiling/assets");
    let tape_reports_dir = root.join("validation/generic_ode_tape_evaluator/reports");
    fs::create_dir_all(&assets_dir)?;
    fs::create_dir_all(&tape_reports_dir)?;

    let events_path = fixtures_dir.join("tier6_mm_oral_sparse.events.json");
    let truth_model_path = fixtures_dir.join("tier6_mm_oral_sparse_truth.model.json");
    let initial_model_path = fixtures_dir.join("tier6_mm_oral_sparse_initial.model.json");

    println!("Loading tier6_mm_oral_sparse fixtures...");
    let events_bytes = fs::read(&events_path)?;
    let truth_bytes = fs::read(&truth_model_path)?;
    let initial_bytes = fs::read(&initial_model_path)?;

    let event_res = load_event_document(&events_bytes)?;
    let population = compile_events(&event_res.document.records)?;
    let truth_plan = load_model_package(&truth_bytes)?.package.compile()?;
    let initial_plan = load_model_package(&initial_bytes)?.package.compile()?;

    // Single-threaded, same rationale as profile_large_scale.rs: every sampled stack attributes
    // to one clean call chain instead of being smeared across rayon workers.
    let policy = RuntimePolicy {
        num_threads: Some(1),
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };

    // tier6_mm_oral_sparse.events.json's own observation values are simulated-observation
    // placeholders (DV=0.0), not real data — fitting against them directly diverges every
    // subject. `calibration_ladder.rs` never fits that file directly either: it always draws a
    // fresh dataset from the truth model first. Mirror that exactly (replicate 0, same seed) so
    // this profiling run exercises a realistic conditional-mode search instead of a degenerate
    // all-zero-residual one.
    let run_id = "generic-ode-tape-evaluator-profile".to_string();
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
    let (replicate_population, _simulated_subjects) =
        population_from_simulated_replicate(&population, &simulation_report, 0);

    println!(
        "Simulated replicate loaded: {} subjects, {} total events/records.",
        replicate_population.subjects.len(),
        replicate_population.total_records
    );

    let config = FitConfig {
        max_iterations: FIT_ITERATIONS,
        gradient_tolerance: 1e-4,
        objective_tolerance: 1e-9,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    let recorder = telemetry::Recorder::new();
    let (guard, fit, fit_wall_time_ns) =
        recorder.run(|| -> Result<_, Box<dyn std::error::Error>> {
            println!(
                "Profiling Rtr fit on tier6_mm_oral_sparse (single-thread, {} iterations)...",
                config.max_iterations
            );
            let guard = ProfilerGuardBuilder::default()
                .frequency(1000)
                .blocklist(&["libc", "libgcc", "pthread", "vdso"])
                .build()?;

            let fit_start = Instant::now();
            let fit = fit_with_optimizer(
                OptimizerKind::Rtr,
                &initial_plan,
                &replicate_population,
                &policy,
                &config,
            )?;
            let fit_wall_time_ns = fit_start.elapsed().as_nanos() as u64;
            Ok((guard, fit, fit_wall_time_ns))
        })?;

    let snapshot = recorder.snapshot();

    let report = guard.report().build()?;

    let svg_path = assets_dir.join("generic_ode_tape_tier6_fit.svg");
    report.flamegraph(File::create(&svg_path)?)?;
    println!("Wrote {}", svg_path.display());

    let top_frames = top_self_time(&report, 40);
    let total_samples: isize = top_frames
        .iter()
        .filter_map(|f| f.get("samples").and_then(|v| v.as_i64()))
        .sum::<i64>() as isize
        + other_samples(&report, &top_frames);

    // Frames whose self time is the per-RHS/JVP-call `BTreeMap` construction and the
    // `evaluate_expression_forward`/`ode_derivative_forward` tree-walk #136 flags — matched by
    // substring against the demangled symbol name so this stays correct across inlining
    // decisions (a `collect`/`BTreeMap` frame inlined into its caller still carries the caller's
    // name, e.g. `mantra_engine::ode::...`).
    let map_and_tree_walk_needles = [
        "ode_derivative_forward",
        "evaluate_expression_forward",
        "evaluate_expression",
        "evaluate_individual_forward",
        "evaluate_individual",
        "BTreeMap",
        "btree",
    ];
    let map_and_tree_walk_samples: isize = top_frames
        .iter()
        .filter(|f| {
            let name = f.get("function").and_then(|v| v.as_str()).unwrap_or("");
            map_and_tree_walk_needles
                .iter()
                .any(|needle| name.contains(needle))
        })
        .filter_map(|f| f.get("samples").and_then(|v| v.as_i64()))
        .sum::<i64>() as isize;

    let map_and_tree_walk_share = if total_samples > 0 {
        map_and_tree_walk_samples as f64 / total_samples as f64
    } else {
        0.0
    };

    let value_order = order_telemetry(&snapshot, "value");
    let first_order = order_telemetry(&snapshot, "first");
    let second_order = order_telemetry(&snapshot, "second");
    let higher_order = order_telemetry(&snapshot, "higher");
    let total_newton_iterations: u64 = snapshot.by_order.iter().map(|o| o.newton_iterations).sum();
    let total_linear_solver_setups: u64 = snapshot
        .by_order
        .iter()
        .map(|o| o.linear_solver_setups)
        .sum();
    // Every Newton iteration costs at least one RHS residual evaluation; every accepted/rejected
    // step that needed a fresh Jacobian costs one Jacobian evaluation (a `linear_solver_setups`
    // event). This total is therefore a lower bound on the number of RHS/Jacobian-shaped calls
    // into `ode_derivative_forward` this run made — the true count is higher (diffsol's own
    // divided-difference/JVP machinery calls the RHS closure additional times per Jacobian
    // build), so the derived ns/call figures below are upper bounds, not exact.
    let rhs_and_jacobian_calls_lower_bound = total_newton_iterations + total_linear_solver_setups;

    let ns_attributable_to_map_and_tree_walk = if fit_wall_time_ns > 0 {
        (fit_wall_time_ns as f64 * map_and_tree_walk_share) as u64
    } else {
        0
    };
    let ns_per_rhs_or_jacobian_call_upper_bound = if rhs_and_jacobian_calls_lower_bound > 0 {
        ns_attributable_to_map_and_tree_walk as f64 / rhs_and_jacobian_calls_lower_bound as f64
    } else {
        0.0
    };

    let summary = serde_json::json!({
        "schema_version": "mantra.validation.generic-ode-tape-evaluator/v1alpha1",
        "description": "Issue #136 decision-gate profiling: pprof self-time share of BTreeMap \
            construction and tree-walk expression evaluation inside a Tier 6 generic_ode fit, \
            plus telemetry-derived RHS/Jacobian call-count lower bounds.",
        "fixture": "tier6_mm_oral_sparse",
        "optimizer": "rtr",
        "threads": 1,
        "max_iterations": config.max_iterations,
        "converged": fit.converged,
        "final_objective": fit.objective,
        "fit_wall_time_ns": fit_wall_time_ns,
        "pprof_total_samples": total_samples,
        "map_and_tree_walk_samples": map_and_tree_walk_samples,
        "map_and_tree_walk_self_time_share": map_and_tree_walk_share,
        "telemetry_by_order": {
            "value": value_order,
            "first": first_order,
            "second": second_order,
            "higher": higher_order,
        },
        "total_newton_iterations": total_newton_iterations,
        "total_linear_solver_setups": total_linear_solver_setups,
        "rhs_and_jacobian_calls_lower_bound": rhs_and_jacobian_calls_lower_bound,
        "ns_attributable_to_map_and_tree_walk": ns_attributable_to_map_and_tree_walk,
        "ns_per_rhs_or_jacobian_call_upper_bound": ns_per_rhs_or_jacobian_call_upper_bound,
        "top_self_time_frames": top_frames,
    });

    let summary_path = tape_reports_dir.join("generic_ode_tape_evaluator_profile.json");
    fs::write(&summary_path, serde_json::to_vec_pretty(&summary)?)?;
    println!("Wrote {}", summary_path.display());

    println!(
        "map+tree-walk self-time share: {:.1}% of {} samples ({} calls lower bound, ~{:.0} ns/call upper bound)",
        map_and_tree_walk_share * 100.0,
        total_samples,
        rhs_and_jacobian_calls_lower_bound,
        ns_per_rhs_or_jacobian_call_upper_bound,
    );

    Ok(())
}

fn order_telemetry(snapshot: &telemetry::TelemetrySnapshot, label: &str) -> serde_json::Value {
    let order = snapshot
        .by_order
        .iter()
        .find(|o| o.order == label)
        .expect("SolveOrder label always present in a snapshot");
    serde_json::to_value(order).expect("OrderTelemetry serializes")
}

/// Sums per-sample counts by leaf (innermost) frame symbol name and returns the top `n` by sample
/// count, as a coarse "self time" ranking. Copied from `profile_large_scale.rs` (examples are not
/// a shared library, so this repo's convention is to duplicate small helpers like this one rather
/// than introduce cross-example coupling).
#[cfg(unix)]
fn top_self_time(report: &Report, n: usize) -> Vec<serde_json::Value> {
    let mut counts: HashMap<String, isize> = HashMap::new();
    for (frames, count) in report.data.iter() {
        if let Some(leaf) = frames.frames.first().and_then(|symbols| symbols.first()) {
            *counts.entry(leaf.name()).or_insert(0) += count;
        }
    }
    let mut ranked: Vec<_> = counts.into_iter().collect();
    ranked.sort_by_key(|(_, samples)| std::cmp::Reverse(*samples));
    ranked.truncate(n);
    ranked
        .into_iter()
        .map(|(function, samples)| serde_json::json!({"function": function, "samples": samples}))
        .collect()
}

/// Samples belonging to leaf frames outside the top `n` already ranked by [`top_self_time`], so
/// `total_samples` in the summary reflects the whole run, not just the truncated top list.
#[cfg(unix)]
fn other_samples(report: &Report, top: &[serde_json::Value]) -> isize {
    let mut counts: HashMap<String, isize> = HashMap::new();
    for (frames, count) in report.data.iter() {
        if let Some(leaf) = frames.frames.first().and_then(|symbols| symbols.first()) {
            *counts.entry(leaf.name()).or_insert(0) += count;
        }
    }
    let top_names: std::collections::HashSet<&str> = top
        .iter()
        .filter_map(|f| f.get("function").and_then(|v| v.as_str()))
        .collect();
    counts
        .into_iter()
        .filter(|(name, _)| !top_names.contains(name.as_str()))
        .map(|(_, samples)| samples)
        .sum()
}
