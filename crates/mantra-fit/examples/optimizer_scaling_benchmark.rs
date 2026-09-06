//! Comprehensive population optimizer parameter scaling benchmark across 4 multi-compartment tiers:
//! Tier 1: 1-compartment extravascular additive (D = 3 fixed + 1 Omega + 1 residual = 5 coordinates)
//! Tier 2: 1-compartment extravascular combined (D = 3 fixed + 3 Omega + 2 residual = 8 coordinates)
//! Tier 3: 1-compartment extravascular full IIV (D = 3 fixed + 6 Omega + 2 residual = 11 coordinates)
//! Tier 4: 2-compartment mammillary extravascular (D = 5 fixed + 6 Omega + 2 residual = 13 coordinates)
//!
//! Evaluates all 7 population optimizers:
//! 1. Natural Gradient (block-diagonal FIM: individual Fisher + observed Omega/residual curvature)
//! 2. Fisher Scoring (full REML expected FIM across all blocks)
//! 3. BFGS (dense Euclidean quasi-Newton with Powell damping)
//! 4. L-BFGS (limited-memory quasi-Newton, m=10, with Powell damping)
//! 5. Riemannian BFGS (isometric vector transport on the product manifold)
//! 6. Riemannian Trust-Region (truncated Steihaug-CG on Fisher tangent space)
//! 7. Euclidean baseline (steepest descent)
//!
//! Emits machine-readable benchmark report: `validation/optimizer_scaling/reports/optimizer_scaling_benchmark.json`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

use mantra_data::compile_events;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, RuntimePolicy};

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
    let reports_dir = root.join("validation/optimizer_scaling/reports");
    let assets_dir = root.join("validation/optimizer_scaling/assets");
    fs::create_dir_all(&reports_dir)?;
    fs::create_dir_all(&assets_dir)?;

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

    let optimizers = [
        (OptimizerKind::NaturalGradient, "natural-gradient", false),
        (OptimizerKind::Fisher, "fisher", true),
        (OptimizerKind::Bfgs, "bfgs", false),
        (OptimizerKind::Lbfgs, "lbfgs", false),
        (OptimizerKind::Rbfgs, "rbfgs", false),
        (OptimizerKind::Rtr, "rtr", false),
        (OptimizerKind::Euclidean, "euclidean", false),
    ];

    let default_policy = RuntimePolicy::default();
    let fisher_policy = RuntimePolicy {
        eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
        ..RuntimePolicy::default()
    };

    let config = FitConfig {
        max_iterations: 4,
        gradient_tolerance: 1e-4,
        objective_tolerance: 1e-4,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    let mut tier_reports = Vec::new();

    println!("==========================================================================");
    println!("MANTRA Population Optimizer Parameter Scaling Benchmark (Issue #75)");
    println!("Dimensions: D = 5, 8, 11, 13 | 4 max iterations per optimizer");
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

        // Map truth parameters
        let mut truth_params = BTreeMap::new();
        for p in &truth_pkg.scientific_model.parameters {
            truth_params.insert(p.id.0.clone(), p.value);
        }
        let mut truth_omega_diag = Vec::new();
        if let Some(re) = truth_pkg.scientific_model.random_effects.first() {
            for i in 0..re.covariance.len() {
                truth_omega_diag.push(re.covariance[i][i]);
            }
        }

        let mut optimizer_results = Vec::new();

        for (kind, label, use_fisher_policy) in optimizers {
            print!("  Running {label:<18} ... ");
            io::stdout().flush().unwrap();

            let pol = if use_fisher_policy {
                &fisher_policy
            } else {
                &default_policy
            };

            let start = Instant::now();
            let fit_res = fit_with_optimizer(kind, &initial_plan, &population, pol, &config);
            let elapsed = start.elapsed();
            let wall_ms = elapsed.as_secs_f64() * 1000.0;

            match fit_res {
                Ok(result) => {
                    let iters = result.iterations.len();
                    let avg_step_ms = if iters > 0 {
                        wall_ms / iters as f64
                    } else {
                        wall_ms
                    };
                    let init_obj = result
                        .iterations
                        .first()
                        .map(|it| it.objective)
                        .unwrap_or(result.objective);
                    let final_obj = result.objective;
                    let delta_nll = init_obj - final_obj;
                    let final_grad_norm = result
                        .iterations
                        .last()
                        .map(|it| it.gradient_norm)
                        .unwrap_or(0.0);

                    println!(
                        "done in {:>6.1} ms (iters: {:>2}, avg step: {:>5.1} ms, ΔNLL: {:>7.2}, converged: {})",
                        wall_ms, iters, avg_step_ms, delta_nll, result.converged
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

                    optimizer_results.push(serde_json::json!({
                        "optimizer": label,
                        "internal_name": result.optimizer,
                        "metric": result.metric,
                        "converged": result.converged,
                        "iterations_count": iters,
                        "wall_clock_ms": wall_ms,
                        "avg_step_time_ms": avg_step_ms,
                        "initial_objective": init_obj,
                        "final_objective": final_obj,
                        "delta_nll": delta_nll,
                        "final_gradient_norm": final_grad_norm,
                        "mean_parameter_rel_error_pct": mean_rel_error,
                        "parameter_relative_errors": rel_errors,
                        "iterations": result.iterations,
                    }));
                }
                Err(err) => {
                    println!("failed in {:>6.1} ms with error: {err}", wall_ms);
                    optimizer_results.push(serde_json::json!({
                        "optimizer": label,
                        "converged": false,
                        "status": "failed_numerical",
                        "wall_clock_ms": wall_ms,
                        "error": err.to_string(),
                    }));
                }
            }
        }

        tier_reports.push(serde_json::json!({
            "tier": tier.tier_idx,
            "name": tier.name,
            "description": tier.description,
            "dimension": {
                "p_fixed": tier.p_fixed,
                "q_random": tier.q_random,
                "dim_omega": tier.dim_omega,
                "r_residual": tier.r_residual,
                "d_total": tier.d_total,
            },
            "optimizers": optimizer_results,
        }));
    }

    let report_path = reports_dir.join("optimizer_scaling_benchmark.json");
    let summary_payload = serde_json::json!({
        "benchmark": "population_optimizer_parameter_scaling",
        "description": "Empirical scaling of 6 population optimizers with parameter dimensionality D (Issue #75)",
        "config": {
            "max_iterations": config.max_iterations,
            "gradient_tolerance": config.gradient_tolerance,
            "objective_tolerance": config.objective_tolerance,
            "initial_step": config.initial_step,
        },
        "tiers": tier_reports,
    });

    fs::write(&report_path, serde_json::to_vec_pretty(&summary_payload)?)?;
    println!("\n==========================================================================");
    println!(
        "Wrote comprehensive scaling report to {}",
        report_path.display()
    );
    println!("==========================================================================");

    Ok(())
}
