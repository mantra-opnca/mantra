//! Issue #162: is the calibration ladder's truth the finite-sample optimum of each replicate's
//! objective, or do fits land on a lower-NLL point — and by how much?
//!
//! The ladder "calibrates to" the generating truth, but the estimator minimizes the replicate's
//! finite-sample `LaplaceContinuous` NLL. A fit landing below NLL(truth) is what a working MLE
//! should do; the calibration question is whether truth sits further above that minimum than
//! likelihood theory allows. If the objective is calibrated for a design, the likelihood-ratio
//! statistic `2 * (NLL(truth) - NLL(fit))` is approximately chi-square with p = number of
//! estimated parameters, and truth falls inside the 95% likelihood-ratio region about 95% of the
//! time. A heavier tail says the example case itself (design, subject count, Laplace
//! approximation) does not support "the fit recovers truth at nominal rates", independently of
//! the optimizer. For every replicate with a successful harness record in the checked-in report
//! this binary:
//!
//! 1. regenerates the *identical* replicate datasets (same `simulate_population_stochastic` call,
//!    seed, run id, and replicate count as the harness — never the CLI's differently-salted
//!    stream, see the ladder README's "External validation" point 1);
//! 2. rebuilds the harness's fitted point from the report's estimates and re-evaluates the
//!    objective there (must reproduce the report's `objective`: dataset identity check);
//! 3. evaluates the objective at the true generating parameters;
//! 4. continues from the harness's fitted point with `Rtr` (a minimum check: any further drop is
//!    folded into the likelihood-ratio statistic by the analysis script).
//!
//! Every evaluation or fit failure is recorded, never dropped (AGENTS.md). Analysis lives in
//! `validation/scripts/analyze_calibration_optimum_audit.py`; Tier 0's exact closed-form
//! counterpart is `validation/scripts/audit_calibration_optimum_tier0.py`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_engine::{evaluate_population, simulate_population_stochastic, SimulationConfig};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};

#[path = "support/calibration_ladder.rs"]
mod calibration_ladder_support;
use calibration_ladder_support::{
    population_from_simulated_replicate, truth_natural_parameter_map,
};

struct Args {
    tiers: Vec<usize>,
    /// Audit only the first N replicates of each tier (smoke runs); datasets are still simulated
    /// with the report's full replicate count so they are provably the harness's own.
    limit: Option<usize>,
    report: PathBuf,
    output: PathBuf,
}

fn parse_args() -> Args {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut args = Args {
        tiers: vec![1, 2, 6],
        limit: None,
        report: root.join("validation/calibration_ladder/reports/calibration_ladder_full.json"),
        output: root.join("validation/calibration_ladder/reports/optimum_audit_full.json"),
    };
    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i + 1 < argv.len() {
        let value = &argv[i + 1];
        match argv[i].as_str() {
            "--tiers" => {
                args.tiers = value
                    .split(',')
                    .map(|t| t.parse().expect("--tiers takes e.g. 1,2,6"))
                    .collect()
            }
            "--limit" => args.limit = Some(value.parse().expect("integer")),
            "--report" => args.report = PathBuf::from(value),
            "--output" => args.output = PathBuf::from(value),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    args
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures_dir = root.join("validation/calibration_ladder/fixtures");
    let report: serde_json::Value = serde_json::from_slice(&fs::read(&args.report)?)?;
    let seed = report["seed"].as_u64().ok_or("report has no seed")?;
    let mut tier_reports = Vec::new();
    for &tier_index in &args.tiers {
        let tier = report["tiers"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|tier| tier["tier"].as_u64() == Some(tier_index as u64))
            .ok_or_else(|| format!("report has no tier {tier_index}"))?;
        tier_reports.push(audit_tier(tier_index, tier, seed, &fixtures_dir, &args)?);
    }
    let combined = serde_json::json!({
        "schema_version": "mantra.calibration-ladder-optimum-audit/v1alpha1",
        "generator": "crates/mantra-fit/examples/calibration_ladder_optimum_audit.rs",
        "issue": 162,
        "report": args.report,
        "seed": seed,
        "tiers": tier_reports,
    });
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.output, serde_json::to_vec_pretty(&combined)?)?;
    println!("wrote {}", args.output.display());
    Ok(())
}

fn audit_tier(
    tier_index: usize,
    report_tier: &serde_json::Value,
    seed: u64,
    fixtures_dir: &Path,
    args: &Args,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let name = report_tier["name"].as_str().ok_or("tier has no name")?;
    let harness_records: BTreeMap<u64, serde_json::Value> = report_tier["replicates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|record| Some((record["replicate"].as_u64()?, record.clone())))
        .collect();
    let simulated_replicates = harness_records.len();
    let audited = args.limit.map_or(simulated_replicates, |limit| {
        limit.min(simulated_replicates)
    });
    println!(">>> Tier {tier_index}: {name} ({audited} of {simulated_replicates} replicates)");

    let truth_pkg = load_model_package(&fs::read(
        fixtures_dir.join(format!("{name}_truth.model.json")),
    )?)?
    .package;
    let initial_pkg = load_model_package(&fs::read(
        fixtures_dir.join(format!("{name}_initial.model.json")),
    )?)?
    .package;
    let truth_plan = truth_pkg.compile()?;
    let event_doc =
        load_event_document(&fs::read(fixtures_dir.join(format!("{name}.events.json")))?)?;
    let population = compile_events(&event_doc.document.records)?;

    // Identical to the harness's policy and simulation call.
    let policy = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    let run_id = format!("calibration-ladder-tier{tier_index}");
    let sim_config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: simulated_replicates,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: Some(run_id.clone()),
        capture_failures: true,
        generic_ode_solver: policy.generic_ode_solver,
    };
    let simulation_report =
        simulate_population_stochastic(&truth_plan, &population, &sim_config, &policy, &run_id)?;
    let truth_values = truth_natural_parameter_map(&truth_pkg);

    // Replicates run in parallel; each fit is single-threaded. MANTRA's per-subject parallel sum
    // is bitwise thread-count invariant (validation/parallel/), so this does not change results.
    let fit_policy = RuntimePolicy {
        num_threads: Some(1),
        ..policy.clone()
    };
    let done = AtomicUsize::new(0);
    let records: Vec<serde_json::Value> = mantra_exec::map_outer(mantra_exec::Axis::Replicate, None, audited, |replicate| {
            let (replicate_population, count) =
                population_from_simulated_replicate(&population, &simulation_report, replicate);
            let record = if count < population.subjects.len() {
                serde_json::json!({
                    "replicate": replicate,
                    "status": "simulation_incomplete",
                    "error": format!("simulation captured only {count} of {} subjects", population.subjects.len()),
                })
            } else {
                audit_replicate(
                    replicate,
                    &replicate_population,
                    &truth_pkg,
                    &initial_pkg,
                    &fit_policy,
                    harness_records.get(&(replicate as u64)),
                )
            };
            let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
            if finished.is_multiple_of(25) {
                println!("    {finished}/{audited} replicates audited");
            }
            record
        }).unwrap();

    Ok(serde_json::json!({
        "tier": tier_index,
        "name": name,
        "truth": truth_values,
        "replicates": records,
    }))
}

fn audit_replicate(
    replicate: usize,
    population: &SegmentedPopulation,
    truth_pkg: &ModelPackage,
    initial_pkg: &ModelPackage,
    policy: &RuntimePolicy,
    harness_record: Option<&serde_json::Value>,
) -> serde_json::Value {
    let Some(harness) = harness_record.filter(|r| r["status"] == "success") else {
        return serde_json::json!({
            "replicate": replicate,
            "status": "no_harness_fit",
            "harness_record": harness_record,
        });
    };
    let harness_objective = harness["objective"].as_f64().unwrap_or(f64::NAN);

    let objective_at = |pkg: &ModelPackage| -> Result<f64, String> {
        let plan = pkg.compile().map_err(|error| error.to_string())?;
        evaluate_population(&plan, population, policy)
            .and_then(|evaluation| evaluation.objective_value())
            .map_err(|error| error.to_string())
    };

    // The harness's own fitted point, rebuilt from the report's natural-scale estimates.
    // Re-evaluating the objective there checks that this audit sees the harness's dataset.
    let harness_point = package_with_estimates(initial_pkg, harness);
    let objective_at_harness_point = objective_at(&harness_point);
    let objective_at_truth = objective_at(truth_pkg);

    // Minimum check: continue from the harness's fitted point with `Rtr`'s exact second-order
    // model. If the harness point is a genuine minimum this moves it by ~nothing; any drop it does
    // find is added to the truth-vs-fit gap so the likelihood-ratio statistic is measured at a
    // real minimum rather than wherever the harness's stopping rule fired.
    let config = FitConfig {
        max_iterations: 250,
        initial_step: 1.0,
        objective_tolerance: 1e-9,
        ..FitConfig::default()
    };
    let polish = harness_point
        .compile()
        .map_err(|error| error.to_string())
        .and_then(|plan| {
            fit_with_optimizer(OptimizerKind::Rtr, &plan, population, policy, &config)
                .map_err(|error| error.to_string())
        });
    let polish_summary = match &polish {
        Ok(fit) => serde_json::json!({
            "status": "success",
            "objective": fit.objective,
            "improvement_over_harness": harness_objective - fit.objective,
            "converged": fit.converged,
            "iterations": fit.iterations.len(),
            "final_gradient_norm": fit.iterations.last().map(|it| it.gradient_norm),
            "estimates": natural_estimates(initial_pkg, fit),
        }),
        Err(error) => serde_json::json!({"status": "fit_error", "error": error}),
    };

    serde_json::json!({
        "replicate": replicate,
        "status": "success",
        "harness_objective": harness_objective,
        "objective_at_harness_point": objective_at_harness_point.as_ref().ok(),
        "objective_at_harness_point_error": objective_at_harness_point.as_ref().err(),
        "objective_at_truth": objective_at_truth.as_ref().ok(),
        "objective_at_truth_error": objective_at_truth.as_ref().err(),
        "rtr_polish": polish_summary,
    })
}

/// `initial_pkg` with every parameter/Omega entry replaced by a harness report record's
/// `per_parameter` natural-scale estimate (the inverse of `truth_natural_parameter_map`'s naming).
fn package_with_estimates(initial_pkg: &ModelPackage, record: &serde_json::Value) -> ModelPackage {
    let estimates: BTreeMap<String, f64> = record["per_parameter"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| {
            Some((
                p["parameter"].as_str()?.to_string(),
                p["estimate"].as_f64()?,
            ))
        })
        .collect();
    let mut pkg = initial_pkg.clone();
    for parameter in &mut pkg.scientific_model.parameters {
        if let Some(&value) = estimates.get(&parameter.id.0) {
            parameter.value = value;
        }
    }
    for block in &mut pkg.scientific_model.random_effects {
        let effects = block.effects.clone();
        for (row, eta_row) in effects.iter().enumerate() {
            for (col, eta_col) in effects.iter().enumerate() {
                let key = match row.cmp(&col) {
                    std::cmp::Ordering::Equal => format!("omega_variance[{}]", eta_row.0),
                    std::cmp::Ordering::Greater => {
                        format!("omega_covariance[{},{}]", eta_row.0, eta_col.0)
                    }
                    std::cmp::Ordering::Less => {
                        format!("omega_covariance[{},{}]", eta_col.0, eta_row.0)
                    }
                };
                if let Some(&value) = estimates.get(&key) {
                    block.covariance[row][col] = value;
                }
            }
        }
    }
    pkg
}

fn natural_estimates(initial_pkg: &ModelPackage, fit: &FitResult) -> BTreeMap<String, f64> {
    let mut fitted = initial_pkg.clone();
    fitted.scientific_model = fit.model.clone();
    truth_natural_parameter_map(&fitted)
}
