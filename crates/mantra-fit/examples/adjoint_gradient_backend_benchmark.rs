//! Issue #89 round 1: does pairing the exact implicit-adjoint gradient (issue #36,
//! `LaplaceGradientBackend::ImplicitAdjoint`) with the already-wired information-metric
//! (`NaturalGradient`/`Fisher`), Euclidean, or BFGS/L-BFGS/R-BFGS secant curvature give a real
//! fit-level wall-time-to-convergence win over the default `FullImplicitClosure` backend — not
//! merely a cheaper per-gradient evaluation (already shown by
//! `mantra-information`'s `adjoint_laplace_benchmark` example) — and does any such win grow with
//! joint parameter dimension?
//!
//! `NaturalGradient`, `Fisher`, `Euclidean`, `Bfgs`, `Lbfgs`, and `Rbfgs` all compute their
//! gradient via `mantra_fit::full_gradient`, which is switchable on
//! `RuntimePolicy.laplace_gradient_backend`; their curvature/metric objects
//! (expected-information, observed-diagonal, or secant) are computed independently of the
//! gradient backend, so pairing them with `ImplicitAdjoint` needed zero new production code —
//! only this benchmark, which nothing has run before. `Rtr` is run once, `FullImplicitClosure`
//! only, as a fixed reference: it hardwires the full closure for its mandatory trust-region
//! Hessian and rejects `ImplicitAdjoint` explicitly (see
//! `validate_laplace_gradient_backend_optimizer_compatibility` in `mantra-fit/src/lib.rs`).
//!
//! Reuses the four dimension-scaled fixtures from issue #75/#84
//! (`validation/optimizer_scaling/fixtures/`, `D = 5, 8, 11, 13`) rather than inventing a new
//! fixture. Exploratory comparative research, not a correctness/scientific-invariant gate —
//! deliberately not part of `just validation`. See `validation/adjoint_laplace/README.md` §6a.
//!
//! Generates `validation/adjoint_laplace/reports/gradient_backend_optimizer_scaling_benchmark.json`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use mantra_data::compile_events;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, LaplaceGradientBackend, RuntimePolicy};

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures_dir = root.join("validation/optimizer_scaling/fixtures");
    let reports_dir = root.join("validation/adjoint_laplace/reports");
    fs::create_dir_all(&reports_dir)?;
    let report_path = reports_dir.join("gradient_backend_optimizer_scaling_benchmark.json");

    let tiers = [
        TierMeta {
            tier_idx: 1,
            name: "tier1_1cmt_add",
            description: "1-compartment additive error",
            p_fixed: 3,
            q_random: 1,
            dim_omega: 1,
            r_residual: 1,
            d_total: 5,
        },
        TierMeta {
            tier_idx: 2,
            name: "tier2_1cmt_comb",
            description: "1-compartment combined error",
            p_fixed: 3,
            q_random: 2,
            dim_omega: 3,
            r_residual: 2,
            d_total: 8,
        },
        TierMeta {
            tier_idx: 3,
            name: "tier3_1cmt_full_iiv",
            description: "1-compartment full IIV",
            p_fixed: 3,
            q_random: 3,
            dim_omega: 6,
            r_residual: 2,
            d_total: 11,
        },
        TierMeta {
            tier_idx: 4,
            name: "tier4_2cmt_mammillary",
            description: "2-compartment mammillary",
            p_fixed: 5,
            q_random: 3,
            dim_omega: 6,
            r_residual: 2,
            d_total: 13,
        },
    ];

    // The six backend-switchable optimizers (see module doc). `use_fisher_scoring` mirrors
    // `optimizer_ablation_benchmark.rs`/`optimizer_scaling_benchmark.rs`'s own convention of
    // pairing `Fisher` with `eta_optimizer: FisherScoring` for genuine Fisher-preconditioning
    // end to end.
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

    let config = FitConfig {
        max_iterations: 30,
        gradient_tolerance: 1e-4,
        objective_tolerance: 1e-4,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    let mut tier_reports = Vec::new();

    println!("==========================================================================");
    println!("MANTRA Adjoint Gradient Backend x Optimizer Benchmark (Issue #89 round 1)");
    println!("Dimensions: D = 5, 8, 11, 13 | 30 max iterations per (optimizer, backend)");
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
                let fit_attempt =
                    fit_with_optimizer(kind, &initial_plan, &population, &policy, &config);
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

                        println!(
                            "done in {:>7.1} ms (iters: {:>2}, final NLL: {:.4}, converged: {})",
                            wall_ms, iters, result.objective, result.converged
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

                        optimizer_results.push(serde_json::json!({
                            "optimizer": label,
                            "backend": backend_label,
                            "internal_name": result.optimizer,
                            "metric": result.metric,
                            "status": if result.converged { "converged" } else { "max_iterations" },
                            "converged": result.converged,
                            "iterations_count": iters,
                            "wall_clock_ms": wall_ms,
                            "final_objective": result.objective,
                            "final_gradient_norm": final_grad_norm,
                            "mean_parameter_rel_error_pct": mean_rel_error,
                            "parameter_relative_errors": rel_errors,
                        }));
                    }
                    Err(e) => {
                        println!("failed in {wall_ms:>7.1} ms with error: {e}");
                        optimizer_results.push(serde_json::json!({
                            "optimizer": label,
                            "backend": backend_label,
                            "status": "failed_numerical",
                            "converged": false,
                            "wall_clock_ms": wall_ms,
                            "error": e.to_string(),
                        }));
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
            let fit_attempt = fit_with_optimizer(
                OptimizerKind::Rtr,
                &initial_plan,
                &population,
                &policy,
                &config,
            );
            let elapsed = start.elapsed();
            let wall_ms = elapsed.as_secs_f64() * 1000.0;
            match fit_attempt {
                Ok(result) => {
                    println!(
                        "done in {:>7.1} ms (iters: {:>2}, final NLL: {:.4}, converged: {})",
                        wall_ms,
                        result.iterations.len(),
                        result.objective,
                        result.converged
                    );
                    optimizer_results.push(serde_json::json!({
                        "optimizer": label,
                        "backend": "full-implicit-closure",
                        "internal_name": result.optimizer,
                        "metric": result.metric,
                        "status": if result.converged { "converged" } else { "max_iterations" },
                        "converged": result.converged,
                        "iterations_count": result.iterations.len(),
                        "wall_clock_ms": wall_ms,
                        "final_objective": result.objective,
                        "note": "mandatory full observed Hessian; not backend-switchable (issue #89)",
                    }));
                }
                Err(e) => {
                    println!("failed in {wall_ms:>7.1} ms with error: {e}");
                    optimizer_results.push(serde_json::json!({
                        "optimizer": label,
                        "backend": "full-implicit-closure",
                        "status": "failed_numerical",
                        "converged": false,
                        "wall_clock_ms": wall_ms,
                        "error": e.to_string(),
                    }));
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
        "round": 1,
        "config": {
            "max_iterations": config.max_iterations,
            "gradient_tolerance": config.gradient_tolerance,
            "objective_tolerance": config.objective_tolerance,
            "initial_step": config.initial_step,
        },
        "tiers": tier_reports,
    });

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
