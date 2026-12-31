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
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::compile_events;
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_fit::global_search::{CoordinateBox, CoordinateRange};
use mantra_fit::{
    fit_with_optimizer, ConventionalTrustRegion, FitConfig, OptimizerKind, TrustRegionStep,
};

/// Issue #413: half the width of the conventional step's box on every coordinate, in chart units
/// about the tier's start: wide enough that no tier's four iterations reach a side.
const CONVENTIONAL_HALF_WIDTH: f64 = 3.0;
use mantra_model::{load_model_package, RuntimePolicy};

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

/// Issue #168: `just validation` ran this benchmark's full 4-tier x 8-optimizer sweep every
/// commit with no reduced variant, while an on-demand `optimizer-scaling` recipe duplicated the
/// same full sweep again just to add a memory-profiling pass. `--tiers` lets `just validation`
/// invoke a smoke slice (default: all 4 tiers, unchanged) while the on-demand recipe keeps the
/// full sweep explicit; `--output` keeps the smoke and full reports from colliding on disk.
fn parse_args() -> (Vec<usize>, PathBuf) {
    let mut tiers = vec![1, 2, 3, 4];
    let mut output = None;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--tiers" => {
                tiers = args[i + 1]
                    .split(',')
                    .map(|s| {
                        s.parse()
                            .expect("--tiers takes a comma-separated integer list")
                    })
                    .collect();
                i += 2;
            }
            "--output" => {
                output = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = output.unwrap_or_else(|| {
        root.join("validation/optimizer_scaling/reports/optimizer_scaling_benchmark.json")
    });
    (tiers, output)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (tier_filter, timing_report_path) = parse_args();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures_dir = root.join("validation/optimizer_scaling/fixtures");
    let reports_dir = root.join("validation/optimizer_scaling/reports");
    let assets_dir = root.join("validation/optimizer_scaling/assets");
    fs::create_dir_all(&reports_dir)?;
    fs::create_dir_all(&assets_dir)?;
    let mut previous_memory = BTreeMap::new();
    let mut previous_memory_measurement = serde_json::Value::Null;
    if !cfg!(feature = "memory-benchmark") && timing_report_path.exists() {
        let previous: serde_json::Value = serde_json::from_slice(&fs::read(&timing_report_path)?)?;
        previous_memory_measurement = previous
            .get("memory_measurement")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        if let Some(tiers) = previous.get("tiers").and_then(|value| value.as_array()) {
            for tier in tiers {
                let tier_number = tier.get("tier").and_then(|value| value.as_u64());
                let optimizers = tier.get("optimizers").and_then(|value| value.as_array());
                if let (Some(tier_number), Some(optimizers)) = (tier_number, optimizers) {
                    for optimizer in optimizers {
                        if let (Some(name), Some(memory)) = (
                            optimizer.get("optimizer").and_then(|value| value.as_str()),
                            optimizer.get("memory"),
                        ) {
                            previous_memory
                                .insert((tier_number as usize, name.to_string()), memory.clone());
                        }
                    }
                }
            }
        }
    }

    let tiers: Vec<TierMeta> = [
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
    ]
    .into_iter()
    .filter(|tier| tier_filter.contains(&tier.tier_idx))
    .collect();

    // Issue #152: generalized from a `use_fisher_policy: bool` marker to this small enum so a
    // third policy variant (`RtrMatrixFree`) could be added alongside `Default`/`FisherScoring`
    // without inventing a second bool.
    #[derive(Clone, Copy)]
    enum PolicyVariant {
        Default,
        FisherScoring,
        RtrMatrixFree,
        ConventionalTrustRegion,
    }

    let optimizers = [
        (
            OptimizerKind::NaturalGradient,
            "natural-gradient",
            PolicyVariant::Default,
        ),
        (
            OptimizerKind::Fisher,
            "fisher",
            PolicyVariant::FisherScoring,
        ),
        (OptimizerKind::Bfgs, "bfgs", PolicyVariant::Default),
        (OptimizerKind::Lbfgs, "lbfgs", PolicyVariant::Default),
        (OptimizerKind::Rbfgs, "rbfgs", PolicyVariant::Default),
        (OptimizerKind::Rtr, "rtr", PolicyVariant::Default),
        (
            OptimizerKind::Rtr,
            "rtr-matrix-free",
            PolicyVariant::RtrMatrixFree,
        ),
        // Issue #413: rtr with its declared Coleman-Li step over a box of CONVENTIONAL_HALF_WIDTH
        // chart units about the start on every coordinate, the same dense Hessian as `rtr`.
        (
            OptimizerKind::Rtr,
            "rtr-conventional-trust-region",
            PolicyVariant::ConventionalTrustRegion,
        ),
        (
            OptimizerKind::Euclidean,
            "euclidean",
            PolicyVariant::Default,
        ),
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

    let default_policy = RuntimePolicy::default();
    let fisher_policy = RuntimePolicy {
        eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
        ..RuntimePolicy::default()
    };
    // Issue #152: exercises RTR's matrix-free `RtrHessianAction` (the joint
    // `HessianVectorScope::JointRtrOrder` operator) instead of the dense closure. Every tier here
    // has `p_fixed <= 5`, well under the measured `p <= 9` crossover threshold
    // (`validation/laplace_joint_hessian_vector_spike/README.md`), so this row is expected to match
    // `rtr`'s numerics closely but run slower — a confirming result, not a regression.
    let rtr_matrix_free_policy = RuntimePolicy {
        laplace_gradient_backend: mantra_model::LaplaceGradientBackend::ImplicitAdjoint,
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
    let dims: Vec<String> = tiers.iter().map(|t| t.d_total.to_string()).collect();
    println!(
        "Dimensions: D = {} | 4 max iterations per optimizer",
        dims.join(", ")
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

        // Issue #413: the conventional step's box, every coordinate named as `mantra explore`
        // names it, offset about the tier's start.
        let conventional_config = FitConfig {
            trust_region_step: TrustRegionStep::Conventional(ConventionalTrustRegion {
                bounds: PopulationMetricField::new(
                    &initial_plan,
                    &population,
                    &default_policy,
                    ExperimentalMetricKind::ObservedLaplaceHessian,
                    1e-4,
                    0.0,
                )?
                .chart_coordinates()
                .into_iter()
                .map(|coordinate| CoordinateBox {
                    target: coordinate.target,
                    range: CoordinateRange::chart_offset(
                        -CONVENTIONAL_HALF_WIDTH,
                        CONVENTIONAL_HALF_WIDTH,
                    ),
                    scale: None,
                })
                .collect(),
                scales: Vec::new(),
            }),
            ..config.clone()
        };

        let mut optimizer_results = Vec::new();

        for (kind, label, policy_variant) in optimizers {
            print!("  Running {label:<18} ... ");
            io::stdout().flush().unwrap();

            let pol = match policy_variant {
                PolicyVariant::Default | PolicyVariant::ConventionalTrustRegion => &default_policy,
                PolicyVariant::FisherScoring => &fisher_policy,
                PolicyVariant::RtrMatrixFree => &rtr_matrix_free_policy,
            };
            let row_config = match policy_variant {
                PolicyVariant::ConventionalTrustRegion => &conventional_config,
                PolicyVariant::Default
                | PolicyVariant::FisherScoring
                | PolicyVariant::RtrMatrixFree => &config,
            };

            let start = Instant::now();
            let (fit_res, measured_memory) = run_benchmark(|| {
                fit_with_optimizer(kind, &initial_plan, &population, pol, row_config)
            });
            let memory = measured_memory.or_else(|| {
                previous_memory
                    .get(&(tier.tier_idx, label.to_string()))
                    .cloned()
            });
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

                    let mut entry = serde_json::json!({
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
                    });
                    if let Some(memory) = memory {
                        entry["memory"] = memory;
                    }
                    optimizer_results.push(entry);
                }
                Err(err) => {
                    println!(
                        "failed in {:>6.1} ms (captured as failed_numerical in report, not a suite failure): {err}",
                        wall_ms
                    );
                    let mut entry = serde_json::json!({
                        "optimizer": label,
                        "converged": false,
                        "status": "failed_numerical",
                        "wall_clock_ms": wall_ms,
                        "error": err.to_string(),
                    });
                    if let Some(memory) = memory {
                        entry["memory"] = memory;
                    }
                    optimizer_results.push(entry);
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

    let report_path = if cfg!(feature = "memory-benchmark") {
        reports_dir.join("optimizer_scaling_memory.json")
    } else {
        timing_report_path
    };
    let summary_payload = serde_json::json!({
        "benchmark": "population_optimizer_parameter_scaling",
        "description": "Empirical scaling of 6 population optimizers with parameter dimensionality D (Issue #75)",
        "memory_measurement": if cfg!(feature = "memory-benchmark") {
            serde_json::json!({
                "metric": "peak live Rust heap",
                "scope": "each fit after model and population fixture loading",
                "excludes": ["thread stacks", "native-library allocations", "allocator bookkeeping", "process RSS"],
                "timing_note": "memory-instrumented timings are not performance evidence"
            })
        } else {
            previous_memory_measurement
        },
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
