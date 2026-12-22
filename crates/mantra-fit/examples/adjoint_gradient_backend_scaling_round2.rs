//! Issue #89 round 2: an unconfounded wall-time-to-convergence read at `D = 13`, plus a new
//! `D = 19` tier and a peak-memory axis.
//!
//! Round 1 (`adjoint_gradient_backend_benchmark.rs`) found a real, mechanism-explained wall-time
//! win pairing `LaplaceGradientBackend::ImplicitAdjoint` with `NaturalGradient`, `Fisher`,
//! `Euclidean`, `Bfgs`, `Lbfgs`, and `Rbfgs` through `D = 11`, but its `D = 13` tier is confounded:
//! several cells show `converged: false` on at least one backend at the shared 30-iteration
//! budget, so those comparisons are "wall time for a fixed iteration count," not "wall time to
//! tolerance."
//!
//! Re-reading round 1's own raw report
//! (`validation/adjoint_laplace/reports/gradient_backend_optimizer_scaling_benchmark.json`) shows
//! the confound is narrower than it looked: at `D = 13`, only `euclidean` and `lbfgs` actually hit
//! the 30-iteration cap (`iterations_count == 30`). `fisher` (4-5 iters), `rbfgs` (5-6 iters), and
//! `natural-gradient` (21 iters) all terminate early via `run_descent`'s line-search failure path
//! (`mantra-fit/src/lib.rs`'s `else { break; }`, hit when none of 20 step-halving trials produces
//! an acceptable step) — a numerical stall unrelated to the iteration budget. Raising
//! `max_iterations` cannot fix those three rows; the fit terminates entirely on the first failed
//! line search regardless of how many iterations remain. This benchmark therefore:
//!
//! - Raises `max_iterations` from round 1's 30 to 100, holding `gradient_tolerance =
//!   objective_tolerance = 1e-4` fixed (unchanged from round 1) so the iteration-budget variable
//!   is isolated on its own: any cell still non-convergent at 100 iterations is unambiguously a
//!   real stall, not a budget artifact.
//! - Classifies every cell's `stop_reason` (`gradient_or_objective_tolerance_met`,
//!   `iteration_budget_exhausted`, or `line_search_stalled`) purely from already-available data
//!   (`converged`, `iterations_count`, `max_iterations`) — no core `mantra-fit` changes.
//! - Adds a new `D = 19` tier (`tier5_3cmt_mammillary`, a 3-compartment mammillary model with IIV
//!   on 4 of 7 fixed effects; see `validation/scripts/generate_optimizer_scaling_study.py`) to see
//!   whether the `D <= 11` win keeps growing, plateaus, or reverses past `D = 13`.
//! - Adds the same `memory-benchmark` peak-live-heap allocator instrumentation as
//!   `optimizer_scaling_benchmark.rs`, as a wall-clock-independent signal for the "adjoint avoids
//!   4th-order tensor storage" claim.
//!
//! Only re-runs Tier 4 (`D = 13`) and the new Tier 5 (`D = 19`) — Tiers 1-3 are already
//! unconfounded per round 1 and are not re-run. Exploratory comparative research, not a
//! correctness/scientific-invariant gate — deliberately not part of `just validation`. See
//! `validation/adjoint_laplace/README.md` §6b.
//!
//! Generates `validation/adjoint_laplace/reports/gradient_backend_optimizer_scaling_round2.json`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use mantra_data::compile_events;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, LaplaceGradientBackend, RuntimePolicy};

#[cfg(feature = "memory-benchmark")]
#[path = "support/heap.rs"]
mod heap;

#[cfg(feature = "memory-benchmark")]
#[global_allocator]
static GLOBAL_ALLOCATOR: heap::TrackingAllocator = heap::TrackingAllocator;

#[cfg(feature = "memory-benchmark")]
fn run_benchmark<T>(operation: impl FnOnce() -> T) -> (T, Option<serde_json::Value>) {
    let (result, memory) = heap::measure(operation);
    (result, Some(memory))
}

#[cfg(not(feature = "memory-benchmark"))]
fn run_benchmark<T>(operation: impl FnOnce() -> T) -> (T, Option<serde_json::Value>) {
    (operation(), None)
}

struct TierMeta {
    tier_idx: usize,
    name: &'static str,
    description: &'static str,
    p_fixed: usize,
    q_random: usize,
    dim_omega: usize,
    r_residual: usize,
    d_total: usize,
}

fn stop_reason(converged: bool, iterations_count: usize, max_iterations: usize) -> &'static str {
    if converged {
        "gradient_or_objective_tolerance_met"
    } else if iterations_count >= max_iterations {
        "iteration_budget_exhausted"
    } else {
        "line_search_stalled"
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures_dir = root.join("validation/optimizer_scaling/fixtures");
    let reports_dir = root.join("validation/adjoint_laplace/reports");
    fs::create_dir_all(&reports_dir)?;
    let timing_report_path = reports_dir.join("gradient_backend_optimizer_scaling_round2.json");

    let tier4 = TierMeta {
        tier_idx: 4,
        name: "tier4_2cmt_mammillary",
        description: "2-compartment mammillary",
        p_fixed: 5,
        q_random: 3,
        dim_omega: 6,
        r_residual: 2,
        d_total: 13,
    };
    let tier5 = TierMeta {
        tier_idx: 5,
        name: "tier5_3cmt_mammillary",
        description: "3-compartment mammillary",
        p_fixed: 7,
        q_random: 4,
        dim_omega: 10,
        r_residual: 2,
        d_total: 19,
    };
    // The `memory-benchmark` allocator-tracking instrumentation is empirically 30-1000x slower
    // than the plain timing pass at these tiers (observed directly: a single Tier-5 `bfgs` /
    // `full-implicit-closure` cell took 1132s instrumented vs 41s uninstrumented for the same 5
    // iterations), and its O(D^4)-scale intermediate tensor allocation volume at D=19 risked
    // exhausting host memory during development of this benchmark (the run was killed by the
    // system's own low-memory protection). Tier 5's memory footprint is therefore only measured
    // at Tier 4 (D=13) scale, which completed safely; Tier 5's peak-memory comparison is disclosed
    // as not measured, not silently omitted — see `validation/adjoint_laplace/README.md` §6b.
    let tiers: Vec<&TierMeta> = if cfg!(feature = "memory-benchmark") {
        vec![&tier4]
    } else {
        vec![&tier4, &tier5]
    };

    // The six backend-switchable optimizers (see module doc). `use_fisher_scoring` mirrors round
    // 1's convention of pairing `Fisher` with `eta_optimizer: FisherScoring`.
    let optimizers = [
        (OptimizerKind::NaturalGradient, "natural-gradient", false),
        (OptimizerKind::Fisher, "fisher", true),
        (OptimizerKind::Euclidean, "euclidean", false),
        (OptimizerKind::Bfgs, "bfgs", false),
        (OptimizerKind::Lbfgs, "lbfgs", false),
        (OptimizerKind::Rbfgs, "rbfgs", false),
    ];
    OptimizerKind::require_accounted_for(
        &optimizers.map(|(kind, _, _)| kind),
        &[
            (
                OptimizerKind::Rtr,
                "measured separately below: its Hessian action changes with the backend too",
            ),
            (
                OptimizerKind::JointSimultaneous,
                "outside this study: it assembles its own joint Hessian rather than consuming a Laplace gradient backend",
            ),
            (
                OptimizerKind::Gage,
                "outside this study: a population search ranks values and consumes no gradient",
            ),
            (
                OptimizerKind::CmaEs,
                "outside this study: a population search ranks values and consumes no gradient",
            ),
            (
                OptimizerKind::Multistart,
                "outside this study: its local fits are `rtr` fits, measured as rtr; its start scoring consumes no gradient",
            ),
            (
                OptimizerKind::Ess,
                "outside this study: an experimental population search (issue #418) whose local fits are the local optimizer's, measured under its row; its candidates consume no gradient",
            ),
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

    let backends = [
        (
            LaplaceGradientBackend::FullImplicitClosure,
            "full-implicit-closure",
        ),
        (LaplaceGradientBackend::ImplicitAdjoint, "implicit-adjoint"),
    ];

    // Peak live-heap bytes for a fit is dominated by per-iteration closure tensor allocations
    // (Jacobians/Hessians/4th-order tensors), which are the same size on iteration 1 as iteration
    // 100 — `SubjectModeCache` (mantra-engine) is bounded by subject count and does not grow
    // across iterations. The memory-instrumented pass therefore needs only a handful of real
    // closure evaluations to observe the same peak the full run would show, at a fraction of the
    // 30-40x allocator-tracking wall-time overhead observed empirically at these tiers. Only the
    // timing pass needs the full budget to reach genuine convergence.
    let max_iterations = if cfg!(feature = "memory-benchmark") {
        2
    } else {
        100
    };
    let config = FitConfig {
        max_iterations,
        gradient_tolerance: 1e-4,
        objective_tolerance: 1e-4,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    let mut tier_reports = Vec::new();

    println!("==========================================================================");
    println!("MANTRA Adjoint Gradient Backend x Optimizer Benchmark (Issue #89 round 2)");
    println!(
        "Dimensions: D = {} | {max_iterations} max iterations per (optimizer, backend){}",
        if cfg!(feature = "memory-benchmark") {
            "13 (memory pass only; D=19 skipped, see module docs)"
        } else {
            "13, 19"
        },
        if cfg!(feature = "memory-benchmark") {
            " (peak allocation is per-iteration-stationary, so a short run suffices)"
        } else {
            ""
        }
    );
    println!("==========================================================================");

    for tier in &tiers {
        println!(
            "\n>>> Tier {}: {} (D = {} unconstrained coordinates)",
            tier.tier_idx, tier.description, tier.d_total
        );
        println!(
            "    p_fixed = {}, q_random = {}, dim(Omega) = {}, r_residual = {}",
            tier.p_fixed, tier.q_random, tier.dim_omega, tier.r_residual
        );

        let initial_path = fixtures_dir.join(format!("{}_initial.model.json", tier.name));
        let truth_path = fixtures_dir.join(format!("{}_truth.model.json", tier.name));
        let events_path = fixtures_dir.join(format!("{}.events.json", tier.name));

        let initial_bytes = fs::read(&initial_path)?;
        let truth_bytes = fs::read(&truth_path)?;
        let events_bytes = fs::read(&events_path)?;

        let initial_pkg = load_model_package(&initial_bytes)?.package;
        let truth_pkg = load_model_package(&truth_bytes)?.package;
        let initial_plan = initial_pkg.compile()?;

        let event_doc = mantra_data::load_event_document(&events_bytes)?;
        let population = compile_events(&event_doc.document.records)?;

        let mut truth_params = BTreeMap::new();
        for p in &truth_pkg.scientific_model.parameters {
            truth_params.insert(p.id.0.clone(), p.value);
        }

        let mut optimizer_results = Vec::new();
        let mut wall_ms_by_backend: BTreeMap<&str, BTreeMap<&str, f64>> = BTreeMap::new();

        for (kind, label, use_fisher_scoring) in optimizers {
            for (backend, backend_label) in backends {
                print!("  Running {label:<18} / {backend_label:<20} ... ");
                io::stdout().flush().unwrap();

                let policy = RuntimePolicy {
                    laplace_gradient_backend: backend,
                    eta_optimizer: if use_fisher_scoring {
                        mantra_model::EtaOptimizerMode::FisherScoring
                    } else {
                        mantra_model::EtaOptimizerMode::default()
                    },
                    ..integrated_policy()
                };

                let start = Instant::now();
                let (fit_attempt, measured_memory) = run_benchmark(|| {
                    fit_with_optimizer(kind, &initial_plan, &population, &policy, &config)
                });
                let elapsed = start.elapsed();
                let wall_ms = elapsed.as_secs_f64() * 1000.0;

                match fit_attempt {
                    Ok(result) => {
                        let iters = result.iterations.len();
                        let final_grad_norm = result
                            .iterations
                            .last()
                            .map(|it| it.gradient_norm)
                            .unwrap_or(0.0);
                        let reason = stop_reason(result.converged, iters, config.max_iterations);

                        println!(
                            "done in {:>7.1} ms (iters: {:>3}, final NLL: {:.4}, converged: {}, stop: {})",
                            wall_ms, iters, result.objective, result.converged, reason
                        );

                        let mut final_params = BTreeMap::new();
                        let mut rel_errors = BTreeMap::new();
                        let mut sum_err = 0.0;
                        let mut count_err = 0;
                        for p in &result.model.parameters {
                            final_params.insert(p.id.0.clone(), p.value);
                            if let Some(&tv) = truth_params.get(&p.id.0) {
                                let err = 100.0 * (p.value - tv).abs() / tv.abs();
                                rel_errors.insert(p.id.0.clone(), err);
                                sum_err += err;
                                count_err += 1;
                            }
                        }
                        let mean_rel_error = if count_err > 0 {
                            sum_err / count_err as f64
                        } else {
                            0.0
                        };

                        wall_ms_by_backend
                            .entry(label)
                            .or_default()
                            .insert(backend_label, wall_ms);

                        let mut entry = serde_json::json!({
                            "optimizer": label,
                            "backend": backend_label,
                            "internal_name": result.optimizer,
                            "metric": result.metric,
                            "status": if result.converged { "converged" } else { "max_iterations" },
                            "converged": result.converged,
                            "stop_reason": reason,
                            "iterations_count": iters,
                            "wall_clock_ms": wall_ms,
                            "final_objective": result.objective,
                            "final_gradient_norm": final_grad_norm,
                            "mean_parameter_rel_error_pct": mean_rel_error,
                            "parameter_relative_errors": rel_errors,
                        });
                        if let Some(memory) = measured_memory {
                            entry["memory"] = memory;
                        }
                        optimizer_results.push(entry);
                    }
                    Err(e) => {
                        println!("failed in {wall_ms:>7.1} ms with error: {e}");
                        let mut entry = serde_json::json!({
                            "optimizer": label,
                            "backend": backend_label,
                            "status": "failed_numerical",
                            "converged": false,
                            "stop_reason": "numerical_error",
                            "wall_clock_ms": wall_ms,
                            "error": e.to_string(),
                        });
                        if let Some(memory) = measured_memory {
                            entry["memory"] = memory;
                        }
                        optimizer_results.push(entry);
                    }
                }
            }
        }

        // Rtr: FullImplicitClosure only, fixed reference row (ImplicitAdjoint is rejected by
        // `validate_laplace_gradient_backend_optimizer_compatibility`, so it is not a valid
        // second row for this optimizer).
        {
            let label = "rtr";
            print!("  Running {label:<18} / full-implicit-closure (reference) ... ");
            io::stdout().flush().unwrap();
            let policy = integrated_policy();
            let start = Instant::now();
            let (fit_attempt, measured_memory) = run_benchmark(|| {
                fit_with_optimizer(
                    OptimizerKind::Rtr,
                    &initial_plan,
                    &population,
                    &policy,
                    &config,
                )
            });
            let elapsed = start.elapsed();
            let wall_ms = elapsed.as_secs_f64() * 1000.0;
            match fit_attempt {
                Ok(result) => {
                    let iters = result.iterations.len();
                    let reason = stop_reason(result.converged, iters, config.max_iterations);
                    println!(
                        "done in {:>7.1} ms (iters: {:>3}, final NLL: {:.4}, converged: {}, stop: {})",
                        wall_ms, iters, result.objective, result.converged, reason
                    );
                    let mut entry = serde_json::json!({
                        "optimizer": label,
                        "backend": "full-implicit-closure",
                        "internal_name": result.optimizer,
                        "metric": result.metric,
                        "status": if result.converged { "converged" } else { "max_iterations" },
                        "converged": result.converged,
                        "stop_reason": reason,
                        "iterations_count": iters,
                        "wall_clock_ms": wall_ms,
                        "final_objective": result.objective,
                        "note": "mandatory full observed Hessian; not backend-switchable (issue #89)",
                    });
                    if let Some(memory) = measured_memory {
                        entry["memory"] = memory;
                    }
                    optimizer_results.push(entry);
                }
                Err(e) => {
                    println!("failed in {wall_ms:>7.1} ms with error: {e}");
                    let mut entry = serde_json::json!({
                        "optimizer": label,
                        "backend": "full-implicit-closure",
                        "status": "failed_numerical",
                        "converged": false,
                        "stop_reason": "numerical_error",
                        "wall_clock_ms": wall_ms,
                        "error": e.to_string(),
                    });
                    if let Some(memory) = measured_memory {
                        entry["memory"] = memory;
                    }
                    optimizer_results.push(entry);
                }
            }
        }

        let mut wall_time_ratios = Vec::new();
        for (label, backend_times) in &wall_ms_by_backend {
            if let (Some(&full), Some(&adjoint)) = (
                backend_times.get("full-implicit-closure"),
                backend_times.get("implicit-adjoint"),
            ) {
                wall_time_ratios.push(serde_json::json!({
                    "optimizer": label,
                    "implicit_adjoint_over_full_wall_time_ratio": adjoint / full,
                }));
            }
        }

        tier_reports.push(serde_json::json!({
            "tier": tier.tier_idx,
            "name": tier.name,
            "description": tier.description,
            "p_fixed": tier.p_fixed,
            "q_random": tier.q_random,
            "dim_omega": tier.dim_omega,
            "r_residual": tier.r_residual,
            "d_total": tier.d_total,
            "optimizers": optimizer_results,
            "implicit_adjoint_over_full_wall_time_ratio_by_optimizer": wall_time_ratios,
        }));
    }

    let payload = serde_json::json!({
        "benchmark": "adjoint_gradient_backend_optimizer_scaling",
        "issue": 89,
        "round": 2,
        "note": "Only re-runs round 1's Tier 4 (D=13) plus a new Tier 5 (D=19); Tiers 1-3 are \
                 unconfounded per round 1 and are not re-run here.",
        "config": {
            "max_iterations": config.max_iterations,
            "gradient_tolerance": config.gradient_tolerance,
            "objective_tolerance": config.objective_tolerance,
            "initial_step": config.initial_step,
        },
        "memory_measurement": if cfg!(feature = "memory-benchmark") {
            serde_json::json!({
                "metric": "rust_global_allocator_live_bytes",
                "scope": "each fit after model and population fixture loading",
                "excludes": ["thread stacks", "native-library allocations", "allocator bookkeeping", "process RSS"],
                "timing_note": "memory-instrumented timings are not performance evidence"
            })
        } else {
            serde_json::Value::Null
        },
        "tiers": tier_reports,
    });

    let report_path = if cfg!(feature = "memory-benchmark") {
        reports_dir.join("gradient_backend_optimizer_scaling_round2_memory.json")
    } else {
        timing_report_path
    };
    fs::write(&report_path, serde_json::to_vec_pretty(&payload)?)?;
    println!("\nWrote benchmark report to {}", report_path.display());

    Ok(())
}

/// The integrator, also for a `generic_ode` compilation proves affine in its state: this study
/// measures or validates the integrator's own solves (issue #139).
fn integrator() -> mantra_model::GenericOdeSolverPolicy {
    mantra_model::GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..mantra_model::GenericOdeSolverPolicy::default()
    }
}

/// The default runtime policy on the integrator (issue #139); see [`integrator`].
fn integrated_policy() -> mantra_model::RuntimePolicy {
    mantra_model::RuntimePolicy {
        generic_ode_solver: integrator(),
        ..mantra_model::RuntimePolicy::default()
    }
}
