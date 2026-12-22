//! pprof/flamegraph profiling of optimizer_scaling tier4 (D=13, issue #90).
//!
//! Tier4 (2-compartment mammillary, 16 subjects, D=13 unconstrained coordinates)
//! is the extreme outlier in `optimizer_scaling_benchmark.rs`'s live-measured
//! data: ~68-93s for just 4 iterations, vs. 0.5-10s for tiers 1-3 (D=5,8,11).
//! Cost explodes with parameter dimension, not subject count, consistent with
//! the population Laplace closure's per-subject tensor work. This binary
//! mirrors that example's tier4 fixture loading and 7-optimizer loop, forced
//! to a single thread per optimizer, producing one flamegraph SVG per
//! optimizer plus a combined top-self-time JSON summary.
//!
//! Tiers 1-3 are deliberately out of scope for this first pass. This is
//! exploratory investigation, not a correctness gate — see
//! `validation/profiling/README.md`. Regenerate with
//! `just profile-optimizer-scaling-tier4`.

#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;

use mantra_data::compile_events;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, EtaOptimizerMode, RuntimePolicy};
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
    let fixtures_dir = root.join("validation/optimizer_scaling/fixtures");
    let assets_dir = root.join("validation/profiling/assets");
    let reports_dir = root.join("validation/profiling/reports");
    fs::create_dir_all(&assets_dir)?;
    fs::create_dir_all(&reports_dir)?;

    let initial_path = fixtures_dir.join("tier4_2cmt_mammillary_initial.model.json");
    let events_path = fixtures_dir.join("tier4_2cmt_mammillary.events.json");

    println!("Loading optimizer_scaling tier4 fixtures (D=13, 2-cmt mammillary)...");
    let initial_bytes = fs::read(&initial_path)?;
    let events_bytes = fs::read(&events_path)?;

    let initial_plan = load_model_package(&initial_bytes)?.package.compile()?;
    let event_doc = mantra_data::load_event_document(&events_bytes)?;
    let population = compile_events(&event_doc.document.records)?;

    println!(
        "Population loaded: {} subjects, {} total events/records.",
        population.subjects.len(),
        population.total_records
    );

    let optimizers = [
        (OptimizerKind::NaturalGradient, "natural-gradient", false),
        (OptimizerKind::Fisher, "fisher", true),
        (OptimizerKind::Bfgs, "bfgs", false),
        (OptimizerKind::Lbfgs, "lbfgs", false),
        (OptimizerKind::Rbfgs, "rbfgs", false),
        (OptimizerKind::Rtr, "rtr", false),
        (OptimizerKind::Euclidean, "euclidean", false),
    ];
    OptimizerKind::require_accounted_for(
        &optimizers.map(|(kind, _, _)| kind),
        &[
            (OptimizerKind::JointSimultaneous, "joint-simultaneous iterates theta and eta together, so its step is not comparable per iteration (see validation/joint_simultaneous_step)"),
            (OptimizerKind::Gage, "a population search has no per-iteration step to compare; its cost per candidate and per generation is recorded in validation/global_start"),
            (OptimizerKind::CmaEs, "a population search has no per-iteration step to compare; its cost per candidate and per generation is recorded in validation/global_start"),
            (OptimizerKind::Multistart, "its local fits are the local optimizer the request names, measured under that optimizer's own row; scoring its starts is the cost per candidate recorded in validation/global_start"),
            (OptimizerKind::Ess, "an experimental population search (issue #418): no per-iteration step to compare; its local fits are the local optimizer the request names, measured under that optimizer's own row, and its cost per candidate is a population search's, recorded in validation/global_start"),
            (OptimizerKind::FullFisherRaoTrustRegion, "optimizes another objective (FirstOrderGaussianContinuous, issue #305) and returns a stage result; its own step costs are measured in validation/first_order_recovery"),
            (OptimizerKind::IterativeTwoStage, "a recovery stage (IterativeTwoStageGaussian, issue #307) whose result is a stage result; its own costs are measured in validation/first_order_recovery and validation/large_scale"),
            (OptimizerKind::Saem, "a reference stage (StochasticApproximationEm, issue #54) whose result is a stage result; its own costs are measured in validation/saem and validation/large_scale"),
            (OptimizerKind::ImportanceSampling, "an evaluation of the marginal likelihood at a point (ImportanceSamplingContinuous, issue #54), with no step to time; its cost is measured in validation/saem and validation/large_scale"),
            (OptimizerKind::ImportanceEm, "an EM stage (ImportanceSamplingEm, issue #304) whose result is a stage result; its own costs are measured in validation/importance_em and validation/large_scale"),
            (
                OptimizerKind::Variational,
                "a variational stage: its result is a bound's point, not a marginal fit (issue #55)",
            ),
            (OptimizerKind::Nuts, "a posterior sampler (BayesianJointContinuous, issue #304) whose result is draws, not a fit; its cost per effective draw is measured in validation/posterior_sampling"),
            (OptimizerKind::MetropolisGibbs, "a posterior sampler (BayesianJointContinuous, issue #304) whose result is draws, not a fit; its cost per effective draw is measured in validation/posterior_sampling"),
            (OptimizerKind::Npag, "NPAG (DiscreteMixingContinuous, issue #304), whose result is a support distribution, not a fit; it takes no per-iteration step and its costs are measured in validation/nonparametric"),
            (OptimizerKind::GroupLasso, "a penalized fit (issue #368) needs declared groups of real-domain coefficients, which this model has none of; it is held in tests/group_lasso_catalog.rs and timed in validation/covariates_bayesian"),
        ],
    )
    .expect("every catalog optimizer is run or explicitly excluded");

    // Single-threaded for every optimizer: attributes cleanly to one call
    // stack per fit rather than smearing samples across rayon workers.
    let default_policy = RuntimePolicy {
        num_threads: Some(1),
        ..RuntimePolicy::default()
    };
    let fisher_policy = RuntimePolicy {
        num_threads: Some(1),
        eta_optimizer: EtaOptimizerMode::FisherScoring,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        max_iterations: 4,
        gradient_tolerance: 1e-4,
        objective_tolerance: 1e-4,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    let mut per_optimizer = Vec::new();

    for (kind, label, use_fisher_policy) in optimizers {
        println!(
            "Profiling {label} (single-thread, {} iterations)...",
            config.max_iterations
        );
        let policy = if use_fisher_policy {
            &fisher_policy
        } else {
            &default_policy
        };

        let guard = ProfilerGuardBuilder::default()
            .frequency(1000)
            .blocklist(&["libc", "libgcc", "pthread", "vdso"])
            .build()?;

        let fit_res = fit_with_optimizer(kind, &initial_plan, &population, policy, &config);

        let report = guard.report().build()?;
        let svg_path = assets_dir.join(format!("optimizer_scaling_tier4_{label}.svg"));
        report.flamegraph(File::create(&svg_path)?)?;
        println!("  Wrote {}", svg_path.display());

        per_optimizer.push(serde_json::json!({
            "optimizer": label,
            "converged": fit_res.as_ref().map(|f| f.converged).unwrap_or(false),
            "final_objective": fit_res.as_ref().map(|f| f.objective).ok(),
            "error": fit_res.as_ref().err().map(|e| e.to_string()),
            "top_self_time_frames": top_self_time(&report, 25),
        }));
    }

    let summary_path = reports_dir.join("optimizer_scaling_tier4.profile_summary.json");
    fs::write(
        &summary_path,
        serde_json::to_vec_pretty(&serde_json::json!({
            "target": "optimizer_scaling_tier4",
            "dimension": {"p_fixed": 5, "q_random": 3, "dim_omega": 6, "r_residual": 2, "d_total": 13},
            "threads": 1,
            "max_iterations": config.max_iterations,
            "optimizers": per_optimizer,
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
