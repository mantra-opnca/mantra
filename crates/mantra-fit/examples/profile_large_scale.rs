//! pprof/flamegraph profiling of the large_scale closure-heavy fit phase (issue #90).
//!
//! Mirrors `large_scale_sparse_multidose_validation.rs`'s Phase 3 fit call (same
//! fixtures, same `FitConfig`), but forced to a single thread so every sampled
//! stack attributes cleanly to one call chain instead of being smeared across
//! rayon worker threads, and wrapped in a `pprof::ProfilerGuard` to produce a
//! checked-in flamegraph SVG plus a top-self-time-function JSON summary.
//!
//! This is exploratory investigation, not a correctness gate — see
//! `validation/profiling/README.md`. Regenerate with `just profile-large-scale`.

#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;

use mantra_data::compile_events;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, RuntimePolicy};
#[cfg(unix)]
use pprof::{ProfilerGuardBuilder, Report};

/// pprof samples with unix signals; there is no sampler to wrap elsewhere.
#[cfg(not(unix))]
fn main() {
    eprintln!("this profiling example needs pprof, which samples only on unix");
    std::process::exit(2);
}

#[cfg(unix)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures_dir = root.join("validation/large_scale/fixtures");
    let assets_dir = root.join("validation/profiling/assets");
    let reports_dir = root.join("validation/profiling/reports");
    fs::create_dir_all(&assets_dir)?;
    fs::create_dir_all(&reports_dir)?;

    let events_path = fixtures_dir.join("sparse_multidose_study.events.json");
    let initial_model_path = fixtures_dir.join("sparse_multidose_study_initial.model.json");

    println!("Loading large_scale fixtures...");
    let events_bytes = fs::read(&events_path)?;
    let initial_bytes = fs::read(&initial_model_path)?;

    let event_res = mantra_data::load_event_document(&events_bytes)?;
    let population = compile_events(&event_res.document.records)?;
    let initial_plan = load_model_package(&initial_bytes)?.package.compile()?;

    println!(
        "Population loaded: {} subjects, {} total events/records.",
        population.subjects.len(),
        population.total_records
    );

    // Single-threaded: attributes cleanly to one call stack instead of N rayon
    // workers, and matches the single-thread numbers already used as the
    // closure-dominance reference in validation/large_scale's checked-in report.
    let policy = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 2,
        gradient_tolerance: 1e-4,
        objective_tolerance: 1e-4,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    println!(
        "Profiling NaturalGradient fit (single-thread, {} iterations)...",
        config.max_iterations
    );
    let guard = ProfilerGuardBuilder::default()
        .frequency(1000)
        .blocklist(&["libc", "libgcc", "pthread", "vdso"])
        .build()?;

    let fit = fit_with_optimizer(
        OptimizerKind::NaturalGradient,
        &initial_plan,
        &population,
        &policy,
        &config,
    )?;

    let report = guard.report().build()?;

    let svg_path = assets_dir.join("large_scale_closure_phase.svg");
    report.flamegraph(File::create(&svg_path)?)?;
    println!("Wrote {}", svg_path.display());

    let summary_path = reports_dir.join("large_scale_closure_phase.profile_summary.json");
    fs::write(
        &summary_path,
        serde_json::to_vec_pretty(&serde_json::json!({
            "target": "large_scale_closure_phase",
            "optimizer": "natural-gradient",
            "threads": 1,
            "max_iterations": config.max_iterations,
            "converged": fit.converged,
            "final_objective": fit.objective,
            "top_self_time_frames": top_self_time(&report, 25),
        }))?,
    )?;
    println!("Wrote {}", summary_path.display());

    Ok(())
}

/// Sums per-sample counts by leaf (innermost) frame symbol name and returns the
/// top `n` by sample count, as a coarse "self time" ranking.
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
