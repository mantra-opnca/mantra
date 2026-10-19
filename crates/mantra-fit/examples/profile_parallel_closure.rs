//! Low-thread profiling for issue #95's exact population Laplace closure scaling audit.

#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;
use std::time::Instant;

use mantra_data::compile_events;
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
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
    let fixtures = root.join("validation/large_scale/fixtures");
    let assets = root.join("validation/profiling/assets");
    let reports = root.join("validation/profiling/reports");
    fs::create_dir_all(&assets)?;
    fs::create_dir_all(&reports)?;

    let event_bytes = fs::read(fixtures.join("sparse_multidose_study.events.json"))?;
    let model_bytes = fs::read(fixtures.join("sparse_multidose_study_initial.model.json"))?;
    let population = compile_events(
        &mantra_data::load_event_document(&event_bytes)?
            .document
            .records,
    )?;
    let model = load_model_package(&model_bytes)?.package.compile()?;

    for threads in [2, 4] {
        println!("Profiling exact full Laplace NLL closure at {threads} threads...");
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        let guard = ProfilerGuardBuilder::default()
            .frequency(1000)
            .blocklist(&["libc", "libgcc", "vdso"])
            .build()?;
        let start = Instant::now();
        let (gradient, hessian) =
            population_laplace_nll_implicit_function_theorem_closure(&model, &population, &policy)?;
        let wall_clock_s = start.elapsed().as_secs_f64();
        let report = guard.report().build()?;

        let stem = format!("parallel_closure_{threads}t");
        report.flamegraph(File::create(assets.join(format!("{stem}.svg")))?)?;
        fs::write(
            reports.join(format!("{stem}.profile_summary.json")),
            serde_json::to_vec_pretty(&serde_json::json!({
                "target": "population_laplace_nll_implicit_function_theorem_closure",
                "threads": threads,
                "wall_clock_s": wall_clock_s,
                "gradient_dimension": gradient.gradient.values.len(),
                "hessian_dimension": hessian.information.values.len(),
                "top_self_time_frames": top_self_time(&report, 30),
            }))?,
        )?;
    }
    Ok(())
}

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
