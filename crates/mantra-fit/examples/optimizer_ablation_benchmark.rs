//! Quantitative benchmark across population optimizer comparators:
//! 1. Natural Gradient (product manifold with Fisher fixed + observed Omega/residual curvature)
//! 2. Fisher Scoring (full REML expected information across all blocks)
//! 3. BFGS (dense Euclidean quasi-Newton with Powell damping)
//! 4. L-BFGS (limited-memory Euclidean quasi-Newton, m=10, with Powell damping)
//! 5. Euclidean (unconditioned steepest descent)
//!
//! Generates `validation/optimizers/reports/optimizer_ablation_benchmark.json`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::compile_events;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, RuntimePolicy};

/// Issue #168: this benchmark ran a fixed 30-iteration budget across all 7 optimizers every
/// commit inside `just validation` (64s measured), with no reduced variant. `--max-iterations`
/// lets `just validation` invoke a smoke slice (fewer iterations, same optimizer set — full
/// breadth, reduced depth, same trade-off `calibration_ladder.rs`'s `--replicates` makes) while
/// `just optimizer-ablation` keeps the full 30-iteration budget on demand. No downstream script
/// asserts a specific convergence status for this report (`plot_optimizer_diagnostics.py` just
/// plots whatever is there), so shortening the budget can't spuriously fail anything — it only
/// weakens how close to convergence the smoke slice's evidence gets, same as a smaller
/// `--replicates` weakens the calibration ladder's confidence interval.
fn parse_args() -> (usize, PathBuf) {
    let mut max_iterations = 30usize;
    let mut output = None;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--max-iterations" => {
                max_iterations = args[i + 1]
                    .parse()
                    .expect("--max-iterations takes an integer");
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
        root.join("validation/optimizers/reports/optimizer_ablation_benchmark.json")
    });
    (max_iterations, output)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (max_iterations, report_path) = parse_args();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let initial_path = root.join("validation/basic/fixtures/simple_initial.model.json");
    let events_path = root.join("validation/basic/fixtures/simple_population.events.json");
    let truth_path = root.join("validation/basic/fixtures/simple_truth.model.json");

    let initial_bytes = fs::read(&initial_path)?;
    let events_bytes = fs::read(&events_path)?;
    let truth_bytes = fs::read(&truth_path)?;

    let initial_package = load_model_package(&initial_bytes)?.package;
    let truth_package = load_model_package(&truth_bytes)?.package;
    let initial_plan = initial_package.compile()?;

    let event_res = mantra_data::load_event_document(&events_bytes)?;
    let population = compile_events(&event_res.document.records)?;

    let policy = RuntimePolicy::default();
    let fisher_policy = RuntimePolicy {
        eta_optimizer: mantra_model::EtaOptimizerMode::FisherScoring,
        ..RuntimePolicy::default()
    };

    let config = FitConfig {
        max_iterations,
        gradient_tolerance: 1e-4,
        objective_tolerance: 1e-4,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    // Truth parameters map for accuracy benchmarking
    let mut truth_params = BTreeMap::new();
    for p in &truth_package.scientific_model.parameters {
        truth_params.insert(p.id.0.clone(), p.value);
    }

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

    let mut benchmark_results = Vec::new();

    println!("Starting Population Optimizer Benchmark ({max_iterations} max iterations)...");
    for (kind, label, use_fisher_policy) in optimizers {
        print!("  Running {label:<18} ... ");
        io::stdout().flush().unwrap();
        let pol = if use_fisher_policy {
            &fisher_policy
        } else {
            &policy
        };

        let start = Instant::now();
        let fit_attempt = fit_with_optimizer(kind, &initial_plan, &population, pol, &config);
        let elapsed = start.elapsed();

        match fit_attempt {
            Ok(result) => {
                println!(
                    "done in {:>6.1} ms (iters: {:>2}, final NLL: {:.4}, converged: {})",
                    elapsed.as_secs_f64() * 1000.0,
                    result.iterations.len(),
                    result.objective,
                    result.converged
                );

                let mut final_params = BTreeMap::new();
                let mut param_rel_errors = BTreeMap::new();
                for p in &result.model.parameters {
                    final_params.insert(p.id.0.clone(), p.value);
                    if let Some(&truth_val) = truth_params.get(&p.id.0) {
                        let err = 100.0 * (p.value - truth_val).abs() / truth_val.abs();
                        param_rel_errors.insert(p.id.0.clone(), err);
                    }
                }

                benchmark_results.push(serde_json::json!({
                    "optimizer": label,
                    "internal_name": result.optimizer,
                    "metric_description": result.metric,
                    "status": if result.converged { "converged" } else { "max_iterations" },
                    "converged": result.converged,
                    "iterations_count": result.iterations.len(),
                    "wall_clock_ms": elapsed.as_secs_f64() * 1000.0,
                    "initial_objective": result.iterations.first().map(|i| i.objective).unwrap_or(result.objective),
                    "final_objective": result.objective,
                    "final_gradient_norm": result.iterations.last().map(|i| i.gradient_norm).unwrap_or(0.0),
                    "iterations": result.iterations,
                    "final_parameters": final_params,
                    "parameter_relative_error_pct": param_rel_errors,
                }));
            }
            Err(e) => {
                println!(
                    "failed in {:>6.1} ms (captured as failed_numerical in report, not a suite failure): {e}",
                    elapsed.as_secs_f64() * 1000.0
                );
                benchmark_results.push(serde_json::json!({
                    "optimizer": label,
                    "status": "failed_numerical",
                    "converged": false,
                    "wall_clock_ms": elapsed.as_secs_f64() * 1000.0,
                    "error": e.to_string(),
                }));
            }
        }
    }

    let assets_dir = root.join("validation/optimizers/assets");
    if let Some(report_dir) = report_path.parent() {
        fs::create_dir_all(report_dir)?;
    }
    fs::create_dir_all(&assets_dir)?;

    let payload = serde_json::json!({
        "benchmark": "population_optimizer_ablation",
        "dataset": "simple_population (8 subjects, 72 observations)",
        "model": "one_compartment_oral",
        "config": {
            "max_iterations": config.max_iterations,
            "gradient_tolerance": config.gradient_tolerance,
            "objective_tolerance": config.objective_tolerance,
            "initial_step": config.initial_step,
        },
        "results": benchmark_results,
    });

    fs::write(&report_path, serde_json::to_vec_pretty(&payload)?)?;
    println!("Wrote benchmark report to {}", report_path.display());

    Ok(())
}
