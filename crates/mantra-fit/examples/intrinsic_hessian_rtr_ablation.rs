//! Issue #167 research ablation: does RTR's default retraction-pullback Hessian
//! (`fit_rtr`, $\mathcal{H}_k = G^{-1}H_{\text{euc}}$) or the opt-in connection-aware intrinsic
//! Hessian (`fit_rtr_intrinsic_experimental`, `crates/mantra-fit/src/intrinsic_hessian.rs`) give a
//! better RTR trajectory on real `LaplaceContinuous` population fits?
//!
//! Same metric, same closure, same tCG solver, same curvature-disagreement fallback, same starts
//! and tolerances on each fixture — the only difference between the two runs on a given fixture is
//! whether the trust-region quadratic model includes the Christoffel correction term. On-demand
//! only (`just intrinsic-hessian-ablation`), not part of `just validation` — this is a research
//! spike, not a regression gate, matching this repo's other `*_spike`/`*_ablation` examples.
//!
//! Five fixtures probe where the issue's derivation says the two Hessians are most likely to
//! diverge (away from stationary points, i.e. the early/hardest iterations) and least likely to
//! (near convergence):
//! 1. `tier1_well_conditioned` — `validation/optimizer_scaling`'s 1-compartment additive-error
//!    tier (D=5): the easy case, expect little difference.
//! 2. `tier4_moderate` — the 2-compartment mammillary tier (D=13): more coordinates, still
//!    well-conditioned.
//! 3. `mixed_domain_chart` — `validation/geometric_uncertainty`'s real/positive/bounded mixed
//!    chart, where the metric's coordinate dependence (and hence the connection term) is least
//!    trivial.
//! 4. `near_singular_omega` — `simple_population`'s Omega perturbed to near-singular
//!    (CL/V correlation ~0.999): stresses `assemble_metric`'s regularization/damping path this
//!    ablation's numerical metric Jacobian differentiates through.
//! 5. `tier6_generic_ode_nonlinear` — `validation/calibration_ladder`'s Michaelis-Menten oral
//!    sparse tier: the nonlinear `generic_ode` fixture issue #167 explicitly asks for.
//!
//! Emits `validation/riemannian_hessian_ablation/reports/intrinsic_hessian_rtr_ablation.json`.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_engine::{simulate_population_stochastic, SimulationConfig};
use mantra_fit::{fit_rtr, fit_rtr_intrinsic_experimental, FitConfig, FitResult};
use mantra_model::{load_model_package, ExecutableModelPlan, ParameterRole, RuntimePolicy};
use mantra_types::Result;

#[path = "support/calibration_ladder.rs"]
mod calibration_ladder_support;
use calibration_ladder_support::population_from_simulated_replicate;

#[cfg(feature = "memory-benchmark")]
#[path = "support/heap.rs"]
mod heap;

#[cfg(feature = "memory-benchmark")]
#[global_allocator]
static GLOBAL_ALLOCATOR: heap::TrackingAllocator = heap::TrackingAllocator;

#[cfg(feature = "memory-benchmark")]
fn run_timed<T>(operation: impl FnOnce() -> T) -> (T, f64, Option<serde_json::Value>) {
    let start = Instant::now();
    let (result, memory) = heap::measure(operation);
    (result, start.elapsed().as_secs_f64() * 1000.0, Some(memory))
}

#[cfg(not(feature = "memory-benchmark"))]
fn run_timed<T>(operation: impl FnOnce() -> T) -> (T, f64, Option<serde_json::Value>) {
    let start = Instant::now();
    let result = operation();
    (result, start.elapsed().as_secs_f64() * 1000.0, None)
}

fn parse_args() -> (usize, PathBuf) {
    let mut max_iterations = 15usize;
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
        root.join(
            "validation/riemannian_hessian_ablation/reports/intrinsic_hessian_rtr_ablation.json",
        )
    });
    (max_iterations, output)
}

struct Fixture {
    name: &'static str,
    description: &'static str,
    initial_plan: ExecutableModelPlan,
    population: SegmentedPopulation,
    dimension: (usize, usize, usize), // (p fixed, o omega, r residual)
}

fn dimension_of(initial_bytes: &[u8], plan: &ExecutableModelPlan) -> (usize, usize, usize) {
    let package = load_model_package(initial_bytes).unwrap().package;
    let p = package
        .scientific_model
        .parameters
        .iter()
        .filter(|param| param.role == ParameterRole::Structural)
        .count();
    let r = package
        .scientific_model
        .parameters
        .iter()
        .filter(|param| param.role == ParameterRole::Residual)
        .count();
    let q = plan.eta_dimension();
    let o = q * (q + 1) / 2;
    (p, o, r)
}

/// Fixture 4: `simple_population`'s Omega perturbed so `ETA_CL`/`ETA_V` are correlated ~0.999
/// (top-left 2x2 determinant ~2.7e-6 against diagonal entries ~0.03-0.05) — a near-singular Omega
/// stress case constructed on the fly (no dedicated fixture file exists for this in the repo yet).
fn near_singular_omega_bytes(root: &Path) -> Vec<u8> {
    let path = root.join("validation/basic/fixtures/simple_initial.model.json");
    let mut value: serde_json::Value =
        serde_json::from_slice(&fs::read(path).unwrap()).expect("valid model JSON");
    let covariance = &mut value["scientific_model"]["random_effects"][0]["covariance"];
    let var_cl = covariance[0][0].as_f64().unwrap();
    let var_v = covariance[1][1].as_f64().unwrap();
    let near_singular_cov = 0.999 * (var_cl * var_v).sqrt();
    covariance[0][1] = serde_json::json!(near_singular_cov);
    covariance[1][0] = serde_json::json!(near_singular_cov);
    serde_json::to_vec(&value).unwrap()
}

fn load_fixture(
    name: &'static str,
    description: &'static str,
    initial_bytes: &[u8],
    events_bytes: &[u8],
) -> Fixture {
    let initial_plan = load_model_package(initial_bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population =
        compile_events(&load_event_document(events_bytes).unwrap().document.records).unwrap();
    let dimension = dimension_of(initial_bytes, &initial_plan);
    Fixture {
        name,
        description,
        initial_plan,
        population,
        dimension,
    }
}

fn build_fixtures(root: &Path) -> Vec<Fixture> {
    let read = |rel: &str| fs::read(root.join(rel)).unwrap();

    let mut fixtures = Vec::new();

    fixtures.push(load_fixture(
        "tier1_well_conditioned",
        "1-compartment additive-error tier (D=5), well-conditioned",
        &read("validation/optimizer_scaling/fixtures/tier1_1cmt_add_initial.model.json"),
        &read("validation/optimizer_scaling/fixtures/tier1_1cmt_add.events.json"),
    ));

    fixtures.push(load_fixture(
        "tier4_moderate",
        "2-compartment mammillary tier (D=13), moderate size, still well-conditioned",
        &read("validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary_initial.model.json"),
        &read("validation/optimizer_scaling/fixtures/tier4_2cmt_mammillary.events.json"),
    ));

    fixtures.push(load_fixture(
        "mixed_domain_chart",
        "real/positive/bounded mixed parameter chart",
        &read("validation/geometric_uncertainty/fixtures/mixed_domain_initial.model.json"),
        &read("validation/geometric_uncertainty/fixtures/population.events.json"),
    ));

    let near_singular_bytes = near_singular_omega_bytes(root);
    fixtures.push(load_fixture(
        "near_singular_omega",
        "simple_population with ETA_CL/ETA_V correlation ~0.999 (near-singular Omega)",
        &near_singular_bytes,
        &read("validation/basic/fixtures/simple_population.events.json"),
    ));

    fixtures.push(build_tier6_fixture(root));

    fixtures
}

/// Tier 6's checked-in `tier6_mm_oral_sparse.events.json` carries a placeholder `value: 0.0` on
/// every observation record (`calibration_ladder.rs`'s own harness overwrites these from a real
/// simulation before fitting; the memory-carried note "Calibration-ladder zero observations" is
/// exactly this — an intentional placeholder, not real data). Fitting against the placeholders
/// directly drives the model into a numerically pathological region and both RTR variants'
/// generic_ode solver diverges identically regardless of Hessian choice — not an informative
/// comparison. This mirrors `calibration_ladder.rs::run_replicate`'s own
/// simulate-then-substitute-then-fit pattern (replicate 0, seed fixed for reproducibility) so the
/// fixture actually exercises Tier 6's nonlinear kinetics as issue #167 intends.
fn build_tier6_fixture(root: &Path) -> Fixture {
    let initial_bytes = fs::read(
        root.join("validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_initial.model.json"),
    )
    .unwrap();
    let truth_bytes = fs::read(
        root.join("validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_truth.model.json"),
    )
    .unwrap();
    let events_bytes = fs::read(
        root.join("validation/calibration_ladder/fixtures/tier6_mm_oral_sparse.events.json"),
    )
    .unwrap();

    let initial_plan = load_model_package(&initial_bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let truth_plan = load_model_package(&truth_bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let template_population =
        compile_events(&load_event_document(&events_bytes).unwrap().document.records).unwrap();

    let policy = RuntimePolicy::default();
    let sim_config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: 167,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: Some("intrinsic-hessian-ablation-tier6".into()),
        capture_failures: true,
        generic_ode_solver: policy.generic_ode_solver,
    };
    let simulation_report = simulate_population_stochastic(
        &truth_plan,
        &template_population,
        &sim_config,
        &policy,
        "intrinsic-hessian-ablation-tier6",
    )
    .expect("tier6 truth simulation must succeed");
    let (population, simulated_subjects) =
        population_from_simulated_replicate(&template_population, &simulation_report, 0);
    assert_eq!(
        simulated_subjects,
        template_population.subjects.len(),
        "tier6 simulation must produce data for every subject"
    );

    let dimension = dimension_of(&initial_bytes, &initial_plan);
    Fixture {
        name: "tier6_generic_ode_nonlinear",
        description: "Michaelis-Menten oral sparse tier (nonlinear generic_ode), freshly simulated",
        initial_plan,
        population,
        dimension,
    }
}

fn summarize(
    label: &str,
    outcome: Result<FitResult>,
    wall_clock_ms: f64,
    memory: Option<serde_json::Value>,
) -> serde_json::Value {
    match outcome {
        Ok(result) => {
            let used_fallback_iterations = result
                .iterations
                .iter()
                .filter(|it| it.used_curvature_fallback == Some(true))
                .count();
            serde_json::json!({
                "variant": label,
                "status": if result.converged { "converged" } else { "max_iterations" },
                "converged": result.converged,
                "iterations_count": result.iterations.len(),
                "used_curvature_fallback_iterations": used_fallback_iterations,
                "wall_clock_ms": wall_clock_ms,
                "peak_memory": memory,
                "initial_objective": result.iterations.first().map(|i| i.objective).unwrap_or(result.objective),
                "final_objective": result.objective,
                "final_gradient_norm": result.iterations.last().map(|i| i.gradient_norm).unwrap_or(0.0),
                "rejected_iterations": result
                    .iterations
                    .iter()
                    .filter(|it| it.step == 0.0 && it.rejection_reason.is_some())
                    .count(),
            })
        }
        Err(e) => serde_json::json!({
            "variant": label,
            "status": "failed_numerical",
            "converged": false,
            "wall_clock_ms": wall_clock_ms,
            "peak_memory": memory,
            "error": e.to_string(),
        }),
    }
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (max_iterations, report_path) = parse_args();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");

    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations,
        gradient_tolerance: 1e-4,
        objective_tolerance: 1e-4,
        initial_step: 1.0,
        ..FitConfig::default()
    };

    let fixtures = build_fixtures(&root);
    let mut fixture_results = Vec::new();

    println!("Intrinsic vs. retraction-pullback RTR Hessian ablation ({max_iterations} max iterations)...");
    for fixture in &fixtures {
        let (p, o, r) = fixture.dimension;
        let d = p + o + r;
        println!(
            "  Fixture {:<28} (p={p}, omega={o}, residual={r}, D={d}): {}",
            fixture.name, fixture.description
        );

        print!("    pullback (fit_rtr)             ... ");
        io::stdout().flush().unwrap();
        let (pullback_outcome, pullback_ms, pullback_mem) =
            run_timed(|| fit_rtr(&fixture.initial_plan, &fixture.population, &policy, &config));
        match &pullback_outcome {
            Ok(r) => println!(
                "done in {pullback_ms:>7.1} ms (iters: {:>2}, final NLL: {:.4}, converged: {})",
                r.iterations.len(),
                r.objective,
                r.converged
            ),
            Err(e) => println!("failed in {pullback_ms:>7.1} ms: {e}"),
        }

        print!("    intrinsic (fit_rtr_intrinsic_experimental) ... ");
        io::stdout().flush().unwrap();
        let (intrinsic_outcome, intrinsic_ms, intrinsic_mem) = run_timed(|| {
            fit_rtr_intrinsic_experimental(
                &fixture.initial_plan,
                &fixture.population,
                &policy,
                &config,
            )
        });
        match &intrinsic_outcome {
            Ok(r) => println!(
                "done in {intrinsic_ms:>7.1} ms (iters: {:>2}, final NLL: {:.4}, converged: {})",
                r.iterations.len(),
                r.objective,
                r.converged
            ),
            Err(e) => println!("failed in {intrinsic_ms:>7.1} ms: {e}"),
        }

        let pullback_summary = summarize("pullback", pullback_outcome, pullback_ms, pullback_mem);
        let intrinsic_summary =
            summarize("intrinsic", intrinsic_outcome, intrinsic_ms, intrinsic_mem);

        // Cost accounting is deterministic given D (module doc "Cost" in intrinsic_hessian.rs):
        // 2*D extra assemble_metric calls per outer RTR iteration attempted by the intrinsic
        // variant, on top of the one every outer iteration already pays for the trust-region ball.
        let intrinsic_iterations = intrinsic_summary["iterations_count"].as_u64().unwrap_or(0);
        let extra_assemble_metric_calls = 2 * d as u64 * intrinsic_iterations;

        fixture_results.push(serde_json::json!({
            "fixture": fixture.name,
            "description": fixture.description,
            "dimension": {"p_fixed": p, "o_omega": o, "r_residual": r, "d_total": d},
            "pullback": pullback_summary,
            "intrinsic": intrinsic_summary,
            "intrinsic_extra_assemble_metric_calls": extra_assemble_metric_calls,
        }));
    }

    if let Some(report_dir) = report_path.parent() {
        fs::create_dir_all(report_dir)?;
    }

    let payload = serde_json::json!({
        "benchmark": "intrinsic_vs_pullback_rtr_hessian_ablation",
        "issue": 167,
        "config": {
            "max_iterations": config.max_iterations,
            "gradient_tolerance": config.gradient_tolerance,
            "objective_tolerance": config.objective_tolerance,
            "initial_step": config.initial_step,
        },
        "fixtures": fixture_results,
    });

    fs::write(&report_path, serde_json::to_vec_pretty(&payload)?)?;
    println!("Wrote ablation report to {}", report_path.display());

    Ok(())
}
