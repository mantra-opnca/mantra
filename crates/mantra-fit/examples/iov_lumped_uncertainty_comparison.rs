//! Issue #183 round 4: the apples-to-apples uncertainty comparison the round-2/3 research spike
//! (`validation/iov_lumped_eta/README.md`) left open. Rounds 2/3 found the `iov_lumped`
//! representation's reported standard errors for CL/V noticeably larger than the occasion-level
//! (kappa/Pi) representation's own, from a *single* simulated replicate — leaving unresolved
//! whether that gap is a real property of the `iov_lumped` representation's information geometry
//! or an artifact of comparing two structurally different metric families (the occasion arm's
//! dense expected-information metric, with Omega x Pi/Pi x residual cross-terms that have no
//! analog in the generic, Pi-less chart, vs. the lumped arm's generic metrics). Building a unified
//! metric is out of scope here (the occasion Laplace closure deliberately excludes the
//! log-determinant's curvature — see `validation/occasion_logdet_backend_spike/README.md`'s own
//! negative/open Research Question A). This harness instead answers the question empirically: a
//! Monte Carlo coverage study, structurally mirroring `calibration_ladder.rs`'s own seeded
//! keyed-ChaCha8 replicate design and empirical-quantile coverage check rather than inventing a
//! new one.
//!
//! Per replicate, simulated from the shared `iov_lumped` truth model
//! (`validation/iov_lumped_eta/fixtures/truth.model.json` — `simulate_population_stochastic`
//! cannot reach an occasion-level model directly, so truth is always generated in the `iov_lumped`
//! representation, exactly as `generate_fixture.py`'s own RQ-a design already established), three
//! arms are fit and their uncertainty estimated against the identical simulated dataset:
//!   - `occasion`: `fit_trust_region_occasion` + `estimate_occasion_parameter_uncertainty`
//!   - `lumped_expected_block_product`: `fit_with_optimizer(Rtr)` +
//!     `estimate_parameter_uncertainty` with `MetricOperator::ExpectedBlockProductInformation` —
//!     the true apples-to-apples pairing against the occasion arm (both expected-information-family)
//!   - `lumped_full_observed_laplace_hessian`: the same fit, `MetricOperator::FullObservedLaplaceHessian`
//!     (default) — a secondary/diagnostic arm, not the primary comparator
//!
//! Per AGENTS.md's invariant that estimator/simulation failures remain in denominators and
//! reports: a replicate whose simulation is short a subject, or whose fit/uncertainty call errors
//! for a given arm, still emits a record for that arm with `status != "success"`, never silently
//! dropped. Aggregation and gating happen in
//! `validation/scripts/verify_iov_lumped_uncertainty_comparison.py`, not here.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_engine::{simulate_population_stochastic, SimulationConfig, SimulationReport};
use mantra_fit::geometric_uncertainty::ParameterDerivation;
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::{
    estimate_occasion_parameter_uncertainty, estimate_parameter_uncertainty, fit_with_optimizer,
    FitConfig, MetricOperator, OccasionParameterUncertaintyRequest, OptimizerKind,
    ParameterUncertaintyRequest, QuantileValue, UncertaintyDrawRequest,
};
use mantra_information::LogdetGradientCandidate;
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};

#[path = "support/calibration_ladder.rs"]
mod calibration_ladder_support;
use calibration_ladder_support::{
    empirical_95_coverage, population_from_simulated_replicate, truth_natural_parameter_map,
};

/// Maps an arm's own raw natural-parameter name onto a name shared across arms for comparison.
/// `CL`/`V`/`SIGMA_ADD`/`omega_variance[ETA_V]` are spelled identically in both representations
/// (see `validation/iov_lumped_eta/generate_fixture.py`'s shared parameter/random-effect ids). The
/// "one shared occasion-to-occasion variance" concept is spelled differently in each: the occasion
/// arm's `pi_variance[KAPPA_CL]` vs. the lumped arm's `omega_variance[ETA_CL_OCC1]` (the `same`
/// tie's source — `ETA_CL_OCC2`/`ETA_CL_OCC3` are `ParameterDerivation::TiedTo` copies of it,
/// filtered out by the caller before this function ever sees them, exactly as round 2/3's own
/// manual comparison table used only the source's reported value).
fn canonical_parameter(raw: &str) -> Option<&'static str> {
    match raw {
        "CL" => Some("CL"),
        "V" => Some("V"),
        "SIGMA_ADD" => Some("SIGMA_ADD"),
        "omega_variance[ETA_V]" => Some("omega_variance[ETA_V]"),
        "pi_variance[KAPPA_CL]" => Some("shared_occasion_variance"),
        "omega_variance[ETA_CL_OCC1]" => Some("shared_occasion_variance"),
        _ => None,
    }
}

fn truth_lookup(canonical: &str, truth_values: &BTreeMap<String, f64>) -> Option<f64> {
    let key = if canonical == "shared_occasion_variance" {
        "omega_variance[ETA_CL_OCC1]"
    } else {
        canonical
    };
    truth_values.get(key).copied()
}

fn per_parameter_entry(
    canonical: &'static str,
    truth: f64,
    estimate: f64,
    standard_error: Option<f64>,
    quantiles: &[QuantileValue],
) -> serde_json::Value {
    let relative_bias_percent = if truth != 0.0 {
        Some(100.0 * (estimate - truth) / truth)
    } else {
        None
    };
    let covered_95_empirical = empirical_95_coverage(quantiles, truth);
    serde_json::json!({
        "parameter": canonical,
        "truth": truth,
        "estimate": estimate,
        "standard_error": standard_error,
        "relative_bias_percent": relative_bias_percent,
        "covered_95_empirical": covered_95_empirical,
    })
}

fn parse_args() -> (usize, u64, PathBuf) {
    let mut replicates = 20usize;
    let mut seed = 20260917u64;
    let mut output = None;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--replicates" => {
                replicates = args[i + 1].parse().expect("--replicates takes an integer");
                i += 2;
            }
            "--seed" => {
                seed = args[i + 1].parse().expect("--seed takes an integer");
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
        root.join("validation/iov_lumped_eta/reports/uncertainty_comparison.json")
    });
    (replicates, seed, output)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (replicates, seed, output_path) = parse_args();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures_dir = root.join("validation/iov_lumped_eta/fixtures");
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }

    println!("==========================================================================");
    println!("MANTRA iov_lumped uncertainty comparison (Issue #183 round 4)");
    println!("{replicates} replicates | seed {seed}");
    println!("==========================================================================");

    let truth_bytes = fs::read(fixtures_dir.join("truth.model.json"))?;
    let occasion_bytes = fs::read(fixtures_dir.join("initial_occasion.model.json"))?;
    let lumped_bytes = fs::read(fixtures_dir.join("initial_iov_lumped.model.json"))?;
    let events_bytes = fs::read(fixtures_dir.join("population.events.json"))?;

    let truth_pkg = load_model_package(&truth_bytes)?.package;
    let occasion_pkg = load_model_package(&occasion_bytes)?.package;
    let lumped_pkg = load_model_package(&lumped_bytes)?.package;
    let truth_plan = truth_pkg.compile()?;
    let occasion_plan = occasion_pkg.compile()?;
    let lumped_plan = lumped_pkg.compile()?;

    let event_doc = load_event_document(&events_bytes)?;
    let population = compile_events(&event_doc.document.records)?;

    let policy = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };

    let run_id = "iov-lumped-uncertainty-comparison".to_string();
    let sim_config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: Some(run_id.clone()),
        capture_failures: true,
        generic_ode_solver: policy.generic_ode_solver,
    };
    let simulation_report =
        simulate_population_stochastic(&truth_plan, &population, &sim_config, &policy, &run_id)?;

    let truth_values = truth_natural_parameter_map(&truth_pkg);

    let mut replicate_records = Vec::with_capacity(replicates);
    for replicate in 0..replicates {
        let start = Instant::now();
        let record = run_replicate(
            replicate,
            seed,
            &population,
            &simulation_report,
            &occasion_pkg,
            &occasion_plan,
            &lumped_pkg,
            &lumped_plan,
            &policy,
            &truth_values,
        );
        let runtime_ms = start.elapsed().as_secs_f64() * 1000.0;
        let mut record = record;
        record["runtime_ms"] = serde_json::json!(runtime_ms);
        println!(
            "  replicate {replicate}: occasion={} lumped_ebp={} lumped_foh={} ({:.0} ms)",
            record["occasion"]["status"],
            record["lumped_expected_block_product"]["status"],
            record["lumped_full_observed_laplace_hessian"]["status"],
            runtime_ms,
        );
        replicate_records.push(record);
    }

    let combined = serde_json::json!({
        "schema_version": "mantra.iov-lumped-uncertainty-comparison-report/v1alpha1",
        "generator": "crates/mantra-fit/examples/iov_lumped_uncertainty_comparison.rs",
        "seed": seed,
        "replicates": replicates,
        "truth": truth_values,
        "records": replicate_records,
    });
    fs::write(&output_path, serde_json::to_vec_pretty(&combined)?)?;
    println!("\nwrote {}", output_path.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_replicate(
    replicate: usize,
    seed: u64,
    population: &SegmentedPopulation,
    simulation_report: &SimulationReport,
    occasion_pkg: &ModelPackage,
    occasion_plan: &ExecutableModelPlan,
    lumped_pkg: &ModelPackage,
    lumped_plan: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    truth_values: &BTreeMap<String, f64>,
) -> serde_json::Value {
    let (replicate_population, simulated_subject_count) =
        population_from_simulated_replicate(population, simulation_report, replicate);
    if simulated_subject_count < population.subjects.len() {
        let error = serde_json::json!({
            "status": "simulation_error",
            "error": format!(
                "simulation captured only {simulated_subject_count} of {} subjects",
                population.subjects.len()
            ),
        });
        return serde_json::json!({
            "replicate": replicate,
            "occasion": error.clone(),
            "lumped_expected_block_product": error.clone(),
            "lumped_full_observed_laplace_hessian": error,
        });
    }

    let occasion_arm = run_occasion_arm(
        replicate,
        seed,
        &replicate_population,
        occasion_pkg,
        occasion_plan,
        policy,
        truth_values,
    );
    let (lumped_ebp, lumped_foh) = run_lumped_arms(
        replicate,
        seed,
        &replicate_population,
        lumped_pkg,
        lumped_plan,
        policy,
        truth_values,
    );

    serde_json::json!({
        "replicate": replicate,
        "occasion": occasion_arm,
        "lumped_expected_block_product": lumped_ebp,
        "lumped_full_observed_laplace_hessian": lumped_foh,
    })
}

fn run_occasion_arm(
    replicate: usize,
    seed: u64,
    population: &SegmentedPopulation,
    package: &ModelPackage,
    plan: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    truth_values: &BTreeMap<String, f64>,
) -> serde_json::Value {
    // Matches the reproduction commands `validation/iov_lumped_eta/README.md` already recorded
    // (`mantra fit ... --max-iterations 60` on the occasion-level model). A 20-replicate smoke run of this harness
    // found V's empirical (across-replicate) coverage undershoots nominal at this scale; a
    // side-check confirmed this is not `calibration_ladder.rs`'s documented premature-stopping
    // mechanism (tightening `objective_tolerance` to 1e-9 with `max_iterations: 200` reproduced
    // byte-for-byte-close point estimates and SEs) — it is a real property of this K=3/50-subject
    // design's finite-sample sampling variability for V specifically, and affects the occasion and
    // `lumped_expected_block_product` arms identically (see the round 4 writeup), so it isn't a
    // representational difference between them and isn't worth paying 2x the wall time to chase.
    let config = OccasionFitConfig {
        fit: FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStartWithPredictor,
        logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
            step: 1e-4,
        },
        metric_density: Default::default(),
    };
    let fit_result = match fit_trust_region_occasion(plan, population, policy, &config) {
        Ok(result) => result,
        Err(error) => {
            return serde_json::json!({"status": "fit_error", "error": error.to_string()});
        }
    };

    let uncertainty = match estimate_occasion_parameter_uncertainty(
        package,
        &fit_result,
        population,
        policy,
        &OccasionParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                seed: seed.wrapping_add(replicate as u64),
                ..UncertaintyDrawRequest::default()
            }),
            ..OccasionParameterUncertaintyRequest::default()
        },
    ) {
        Ok(report) => report,
        Err(error) => {
            return serde_json::json!({"status": "uncertainty_error", "error": error.to_string()});
        }
    };

    let mut per_parameter = Vec::new();
    for summary in &uncertainty.parameter_summaries {
        let Some(canonical) = canonical_parameter(&summary.descriptor.parameter) else {
            continue;
        };
        let Some(truth) = truth_lookup(canonical, truth_values) else {
            continue;
        };
        per_parameter.push(per_parameter_entry(
            canonical,
            truth,
            summary.natural.estimate,
            summary.natural.standard_deviation,
            &summary.natural.quantiles,
        ));
    }

    serde_json::json!({
        "status": "success",
        "converged": fit_result.converged,
        "objective": fit_result.objective,
        "iterations": fit_result.iterations.len(),
        "per_parameter": per_parameter,
    })
}

fn run_lumped_arms(
    replicate: usize,
    seed: u64,
    population: &SegmentedPopulation,
    package: &ModelPackage,
    plan: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    truth_values: &BTreeMap<String, f64>,
) -> (serde_json::Value, serde_json::Value) {
    // Matches `validation/iov_lumped_eta/README.md`'s own reproduction commands
    // (`mantra fit ... --max-iterations 100`) — see the occasion arm's config comment above for
    // why this stays at `FitConfig::default()`'s tolerance rather than `calibration_ladder.rs`'s
    // tighter one.
    let config = FitConfig {
        max_iterations: 100,
        ..FitConfig::default()
    };
    let fit_result = match fit_with_optimizer(OptimizerKind::Rtr, plan, population, policy, &config)
    {
        Ok(result) => result,
        Err(error) => {
            let error = serde_json::json!({"status": "fit_error", "error": error.to_string()});
            return (error.clone(), error);
        }
    };

    let ebp = lumped_uncertainty_arm(
        replicate,
        seed,
        package,
        &fit_result,
        population,
        policy,
        truth_values,
        MetricOperator::ExpectedBlockProductInformation,
    );
    let foh = lumped_uncertainty_arm(
        replicate,
        seed,
        package,
        &fit_result,
        population,
        policy,
        truth_values,
        MetricOperator::FullObservedLaplaceHessian,
    );
    (ebp, foh)
}

#[allow(clippy::too_many_arguments)]
fn lumped_uncertainty_arm(
    replicate: usize,
    seed: u64,
    package: &ModelPackage,
    fit_result: &mantra_fit::FitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    truth_values: &BTreeMap<String, f64>,
    metric_operator: MetricOperator,
) -> serde_json::Value {
    let uncertainty = match estimate_parameter_uncertainty(
        package,
        fit_result,
        population,
        policy,
        &ParameterUncertaintyRequest {
            metric_operator,
            draws: Some(UncertaintyDrawRequest {
                seed: seed.wrapping_add(replicate as u64),
                ..UncertaintyDrawRequest::default()
            }),
            ..ParameterUncertaintyRequest::default()
        },
    ) {
        Ok(report) => report,
        Err(error) => {
            return serde_json::json!({"status": "uncertainty_error", "error": error.to_string()});
        }
    };

    let mut per_parameter = Vec::new();
    for summary in &uncertainty.parameter_summaries {
        if summary.descriptor.derivation != ParameterDerivation::Independent {
            // Skips `same`-tied replicas (`ETA_CL_OCC2`/`ETA_CL_OCC3`): their reported value is an
            // exact copy of the source's, and round 2/3's own comparison table only ever quoted
            // the source (`omega_variance[ETA_CL_OCC1]`).
            continue;
        }
        let Some(canonical) = canonical_parameter(&summary.descriptor.parameter) else {
            continue;
        };
        let Some(truth) = truth_lookup(canonical, truth_values) else {
            continue;
        };
        per_parameter.push(per_parameter_entry(
            canonical,
            truth,
            summary.natural.estimate,
            summary.natural.standard_deviation,
            &summary.natural.quantiles,
        ));
    }

    serde_json::json!({
        "status": "success",
        "converged": fit_result.converged,
        "objective": fit_result.objective,
        "iterations": fit_result.iterations.len(),
        "per_parameter": per_parameter,
    })
}
