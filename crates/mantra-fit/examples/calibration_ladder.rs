//! G1 simulation-estimation calibration ladder (issue #10): for each of spec §7.10's Tiers 0, 1,
//! 2, and 6 (Tiers 3/4/5/7/8/9 are explicitly out of scope for this issue — see
//! `validation/calibration_ladder/README.md`), draws `--replicates` independent, seeded,
//! keyed-ChaCha8 Monte Carlo replicate datasets from a known truth model, refits each from a
//! perturbed initial model via `fit_with_optimizer`, and records per-replicate recovery: bias,
//! coverage, convergence, boundary diagnostics, and Laplace-vs-quadrature error. Aggregation and
//! gating happen in `validation/scripts/verify_calibration_ladder.py`, not here — this binary
//! only emits the per-replicate artifact contract (spec §7.11).
//!
//! Per AGENTS.md's invariant that estimator/simulation failures remain in denominators and
//! reports: a replicate whose fit call errors, or whose simulated dataset is short a subject
//! (e.g. a captured simulation failure), is still emitted as a record with `status != "success"`,
//! never silently dropped from the output.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::{
    compile_events, load_event_document, EventKind, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::{
    observation_nll, simulate_population_stochastic, simulate_subject, SimulationConfig,
    SimulationReport,
};
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, FitResult, OptimizerKind,
    ParameterUncertaintyRequest, UncertaintyDrawRequest,
};
use mantra_model::{
    load_model_package, EtaOptimizerMode, ExecutableModelPlan, GenericOdeSolverPolicy,
    ModelPackage, ParameterRole, RuntimePolicy,
};
use mantra_reference::marginal_likelihood::{
    reference_marginal_loglik_1d, reference_marginal_loglik_2d,
    reference_normal_intercept_marginal_loglik,
};

struct TierSpec {
    index: usize,
    name: &'static str,
    /// Number of random effects — bounds the Laplace-vs-quadrature oracle used: Tier 0 (index 0)
    /// is the only tier using the exact normal-intercept closed form; every other tier uses a
    /// quadrature oracle keyed off this dimension (1 = univariate, 2 = the bivariate
    /// adaptive-quadrature oracle). No calibration-ladder tier currently exceeds 2; a tier that
    /// did would need the AGQ oracle extended or the Laplace-vs-quadrature check skipped for it
    /// (see `marginal_likelihood.rs`'s module doc — the general case is issue #53 / G3 scope).
    eta_dimension: usize,
    /// Population-level optimizer this tier's harness fit uses. Issue #133's investigation found
    /// `NaturalGradient` never actually reaching Tier 6's optimum on its stiff `generic_ode`
    /// Michaelis-Menten surface within the shared 250-iteration budget — most replicates plateau
    /// far from the truth, and roughly a fifth land in a degenerate `KM -> 0` basin `Rtr`'s exact
    /// implicit-function-theorem Hessian never does (see `validation/calibration_ladder/README.md`'s
    /// Tier 6 section for the full replicate-level evidence). Tiers 0/1/2's closed-form kernels
    /// show no such gap, so they keep the original `NaturalGradient` default rather than adopting
    /// `Rtr` as a side effect of this decision.
    optimizer: OptimizerKind,
}

const TIERS: &[TierSpec] = &[
    TierSpec {
        index: 0,
        name: "tier0_normal_intercept",
        eta_dimension: 1,
        optimizer: OptimizerKind::NaturalGradient,
    },
    TierSpec {
        index: 1,
        name: "tier1_1cmt_iv_rich",
        eta_dimension: 2,
        optimizer: OptimizerKind::NaturalGradient,
    },
    TierSpec {
        index: 2,
        name: "tier2_1cmt_oral_sparse",
        eta_dimension: 2,
        optimizer: OptimizerKind::NaturalGradient,
    },
    TierSpec {
        index: 6,
        name: "tier6_mm_oral_sparse",
        eta_dimension: 1,
        optimizer: OptimizerKind::Rtr,
    },
];

fn parse_args() -> (usize, Option<usize>, u64, PathBuf, EtaOptimizerMode) {
    let mut replicates = 20usize;
    let mut tier6_replicates = None;
    let mut seed = 20260910u64;
    let mut output = None;
    let mut eta_optimizer = EtaOptimizerMode::DampedNewton;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--replicates" => {
                replicates = args[i + 1].parse().expect("--replicates takes an integer");
                i += 2;
            }
            "--tier6-replicates" => {
                tier6_replicates = Some(
                    args[i + 1]
                        .parse()
                        .expect("--tier6-replicates takes an integer"),
                );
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
            "--eta-optimizer" => {
                eta_optimizer = match args[i + 1].as_str() {
                    "fisher-scoring" => EtaOptimizerMode::FisherScoring,
                    "trust-region" => EtaOptimizerMode::TrustRegion,
                    "damped-newton" => EtaOptimizerMode::DampedNewton,
                    other => panic!(
                        "--eta-optimizer expects damped-newton|fisher-scoring|trust-region, got '{other}'"
                    ),
                };
                i += 2;
            }
            _ => i += 1,
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = output.unwrap_or_else(|| {
        root.join("validation/calibration_ladder/reports/calibration_ladder.json")
    });
    (replicates, tier6_replicates, seed, output, eta_optimizer)
}

/// Per-tier replicate count. Tier 6's `generic_ode` Michaelis-Menten eta-mode search is
/// measurably more expensive per subject/replicate than the other tiers' closed-form analytical
/// kernels (see `validation/calibration_ladder/README.md`'s cost note and the corresponding
/// side-discovery issue) — defaulting it to a smaller fraction of `--replicates` keeps the ladder
/// affordable without an explicit `--tier6-replicates` override.
fn replicates_for_tier(
    tier: &TierSpec,
    replicates: usize,
    tier6_replicates: Option<usize>,
) -> usize {
    if tier.index == 6 {
        tier6_replicates.unwrap_or_else(|| replicates.clamp(1, 5))
    } else {
        replicates
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (replicates, tier6_replicates, seed, output_path, eta_optimizer) = parse_args();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures_dir = root.join("validation/calibration_ladder/fixtures");
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }

    println!("==========================================================================");
    println!("MANTRA G1 Simulation-Estimation Calibration Ladder (Issue #10)");
    println!(
        "Tiers 0, 1, 2, 6 | {replicates} replicates/tier (Tier 6: {}) | seed {seed} | eta_optimizer {eta_optimizer:?}",
        replicates_for_tier(&TIERS[3], replicates, tier6_replicates)
    );
    println!("==========================================================================");

    let mut tier_reports = Vec::new();
    for tier in TIERS {
        let tier_replicates = replicates_for_tier(tier, replicates, tier6_replicates);
        println!(
            "\n>>> Tier {}: {} ({tier_replicates} replicates)",
            tier.index, tier.name
        );
        let report = run_tier(tier, &fixtures_dir, tier_replicates, seed, eta_optimizer)?;
        tier_reports.push(report);
    }

    let combined = serde_json::json!({
        "schema_version": "mantra.calibration-ladder-report/v1alpha1",
        "generator": "crates/mantra-fit/examples/calibration_ladder.rs",
        "seed": seed,
        "replicates_per_tier": replicates,
        "tier6_replicates": replicates_for_tier(&TIERS[3], replicates, tier6_replicates),
        "tiers": tier_reports,
    });
    fs::write(&output_path, serde_json::to_vec_pretty(&combined)?)?;
    println!("\nwrote {}", output_path.display());
    Ok(())
}

fn run_tier(
    tier: &TierSpec,
    fixtures_dir: &Path,
    replicates: usize,
    seed: u64,
    eta_optimizer: EtaOptimizerMode,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let truth_bytes = fs::read(fixtures_dir.join(format!("{}_truth.model.json", tier.name)))?;
    let initial_bytes = fs::read(fixtures_dir.join(format!("{}_initial.model.json", tier.name)))?;
    let events_bytes = fs::read(fixtures_dir.join(format!("{}.events.json", tier.name)))?;

    let truth_pkg = load_model_package(&truth_bytes)?.package;
    let initial_pkg = load_model_package(&initial_bytes)?.package;
    let truth_plan = truth_pkg.compile()?;
    let initial_plan = initial_pkg.compile()?;

    let event_doc = load_event_document(&events_bytes)?;
    let population = compile_events(&event_doc.document.records)?;

    let policy = RuntimePolicy {
        capture_subject_failures: true,
        eta_optimizer,
        ..RuntimePolicy::default()
    };

    let run_id = format!("calibration-ladder-tier{}", tier.index);
    let sim_config = SimulationConfig {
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

    // Exports the exact simulated datasets this run fits, so an external comparator (e.g. an
    // independent R/nlmixr2 fit) can be checked against precisely the same data MANTRA saw —
    // never a separately re-simulated dataset under the same replicate label. This matters
    // because the keyed-ChaCha8 stream is salted by the `model_hash` argument passed to
    // `simulate_population_stochastic` (here, a fixed per-tier string), which differs from what
    // `mantra simulate` would use (the model's real semantic hash) for the same seed/replicate
    // index — so a dataset re-simulated via the CLI is NOT the same dataset as this harness's,
    // even at the same replicate index.
    let datasets_dir = fixtures_dir
        .parent()
        .ok_or("fixtures_dir has no parent")?
        .join("reports")
        .join("datasets");
    fs::create_dir_all(&datasets_dir)?;
    let mut dataset_csv = String::from("replicate,subject,time,source_row,value\n");
    for record in &simulation_report.records {
        if let Some(value) = record.simulated_observation {
            dataset_csv.push_str(&format!(
                "{},{},{},{},{}\n",
                record.replicate, record.subject.0, record.time, record.source_row, value
            ));
        }
    }
    fs::write(datasets_dir.join(format!("{}.csv", tier.name)), dataset_csv)?;

    let truth_values = truth_natural_parameter_map(&truth_pkg);

    let mut replicate_records = Vec::with_capacity(replicates);
    for replicate in 0..replicates {
        let start = Instant::now();
        let outcome = run_replicate(
            tier,
            replicate,
            seed,
            &population,
            &simulation_report,
            &initial_pkg,
            &initial_plan,
            &policy,
            &truth_values,
        );
        let runtime_ms = start.elapsed().as_secs_f64() * 1000.0;
        replicate_records.push(match outcome {
            Ok(mut value) => {
                value["runtime_ms"] = serde_json::json!(runtime_ms);
                value
            }
            Err(message) => serde_json::json!({
                "replicate": replicate,
                "status": "fit_error",
                "error": message,
                "runtime_ms": runtime_ms,
            }),
        });
    }

    let success_count = replicate_records
        .iter()
        .filter(|record| record.get("status").and_then(|s| s.as_str()) == Some("success"))
        .count();
    println!("    {success_count}/{replicates} replicates completed successfully");

    Ok(serde_json::json!({
        "tier": tier.index,
        "name": tier.name,
        "eta_dimension": tier.eta_dimension,
        "truth": truth_values,
        "replicates": replicate_records,
    }))
}

#[allow(clippy::too_many_arguments)]
fn run_replicate(
    tier: &TierSpec,
    replicate: usize,
    seed: u64,
    population: &SegmentedPopulation,
    simulation_report: &SimulationReport,
    initial_pkg: &ModelPackage,
    initial_plan: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    truth_values: &BTreeMap<String, f64>,
) -> Result<serde_json::Value, String> {
    let (replicate_population, simulated_subject_count) =
        population_from_simulated_replicate(population, simulation_report, replicate);
    if simulated_subject_count < population.subjects.len() {
        return Err(format!(
            "simulation captured only {simulated_subject_count} of {} subjects for this replicate",
            population.subjects.len()
        ));
    }

    // `FitConfig::default()`'s objective_tolerance (1e-4) causes premature stopping: an
    // external-comparator check (an independent `lme4::lmer` ML fit on identical simulated Tier
    // 0 data, via `crates/mantra-fit/examples/tol_diag.rs`) found the default config declaring
    // `converged: true` at iteration 51 with a true gradient norm of ~23 — the objective-plateau
    // criterion fires in a shallow direction long before the optimum is reached. The same
    // dataset at `objective_tolerance = 1e-9` takes 179 iterations (~48s) and reaches a gradient
    // norm of 0.076, a genuine optimum. All four tiers use this tight tolerance with a
    // `max_iterations = 250` budget, since they all need real convergence to make any calibration
    // claim at all. Tier 6 used to keep a cheaper default tolerance/budget (30 iterations, loose
    // tolerance) purely because its `generic_ode` Michaelis-Menten eta-mode search was
    // prohibitively expensive per iteration (issue #112) — now that #112 is fixed (a 250-iteration
    // fit is tens of seconds, not 23+ CPU-minutes), Tier 6 gets the same budget as everyone else;
    // keeping it on the old loose tolerance was measured (while diagnosing #113) to leave omega
    // and `SIGMA_ADD` substantially inflated purely from stopping too early, not from any
    // remaining identifiability problem.
    //
    // Tier 6 used to reduce its initial step below the other tiers' default 1.0, keeping the
    // very first natural-gradient trial point closer to the perturbed initial model (its stiff
    // kinetics could otherwise push `Vmax_i`/`Ka_i` into a numerically pathological region before
    // the metric had adapted, and diffsol's nonlinear solver would fail outright rather than
    // converge slowly). That concern was specific to `NaturalGradient`'s line search; `Rtr`'s own
    // trust-region radius already starts from `initial_step.max(1.0)` regardless (`rtr.rs`), so
    // Tier 6 no longer needs a reduced value now that it uses `Rtr` (see `TierSpec::optimizer`).
    let config = FitConfig {
        max_iterations: 250,
        initial_step: 1.0,
        objective_tolerance: 1e-9,
        ..FitConfig::default()
    };
    let fit_result = fit_with_optimizer(
        tier.optimizer,
        initial_plan,
        &replicate_population,
        policy,
        &config,
    )
    .map_err(|error| error.to_string())?;

    // Issues #132/#134: a naive symmetric Wald interval (`estimate +/- 1.96 * standard_error`) on
    // the natural (constrained) scale under-covers `omega_*`/`SIGMA_*` parameters near their
    // positive/PSD boundary — confirmed at full scale (n=500) to be a persistent property, not a
    // sample-size artifact. Requesting draws here reuses the already-supported, already-validated
    // geometric-uncertainty draw mechanism (`validation/geometric_uncertainty/`): each draw is a
    // Gaussian tangent vector in the (unconstrained) coordinate chart, pushed through the *exact*
    // nonlinear chart-to-natural map, so the resulting empirical quantiles are asymmetric exactly
    // where the boundary skews the true sampling distribution. Cost is negligible — the population
    // Hessian is evaluated once per replicate regardless of `draws`, and each draw afterward is
    // just a cached-Cholesky whiten plus a cheap analytic forward map (no ODE solve, no per-subject
    // conditional-mode search). The draw seed is derived from this replicate's own index so the
    // 1,000 tangent draws vary across Monte Carlo replicates instead of repeating identical noise.
    // `d_ofv` stays unset: it would add a full population objective evaluation per draw, which this
    // fix doesn't need.
    let uncertainty = estimate_parameter_uncertainty(
        initial_pkg,
        &fit_result,
        &replicate_population,
        policy,
        &ParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                seed: seed.wrapping_add(replicate as u64),
                ..UncertaintyDrawRequest::default()
            }),
            ..ParameterUncertaintyRequest::default()
        },
    )
    .map_err(|error| error.to_string())?;

    let mut per_parameter = Vec::new();
    for summary in &uncertainty.parameter_summaries {
        let Some(&truth) = truth_values.get(&summary.descriptor.parameter) else {
            continue;
        };
        let estimate = summary.natural.estimate;
        let standard_error = summary.natural.standard_deviation;
        let relative_bias_percent = 100.0 * (estimate - truth) / truth;
        let covered_95 = standard_error.map(|se| (estimate - truth).abs() <= 1.959964 * se);
        // Empirical draw-based coverage: the two `natural` quantiles nearest 0.025/0.975 (the
        // default `quantile_probabilities`), asymmetric and boundary-respecting by construction —
        // see the comment above `estimate_parameter_uncertainty` for why. `None` when draws failed
        // to produce enough of the requested quantiles for this parameter (e.g. every draw
        // rejected), so the verifier can fall back to `covered_95`.
        let covered_95_empirical = empirical_95_coverage(&summary.natural.quantiles, truth);
        per_parameter.push(serde_json::json!({
            "parameter": summary.descriptor.parameter,
            "truth": truth,
            "estimate": estimate,
            "standard_error": standard_error,
            "relative_bias_percent": relative_bias_percent,
            "covered_95": covered_95,
            "covered_95_empirical": covered_95_empirical,
        }));
    }

    let laplace_vs_quadrature_abs_error =
        laplace_vs_quadrature_error(tier, initial_pkg, &fit_result, &replicate_population)?;

    Ok(serde_json::json!({
        "replicate": replicate,
        "status": "success",
        "converged": fit_result.converged,
        "uncertainty_qualified": uncertainty.qualification.qualified,
        "objective": fit_result.objective,
        "iterations": fit_result.iterations.len(),
        "boundary_diagnostics": fit_result.boundary_diagnostics,
        "boundary_categories": categorize_boundary_diagnostics(&fit_result.boundary_diagnostics),
        "failed_subjects": fit_result.population_evaluation.failed_subjects,
        "per_parameter": per_parameter,
        "laplace_vs_quadrature_abs_error": laplace_vs_quadrature_abs_error,
    }))
}

/// Finds the two `quantiles` entries nearest probability 0.025 and 0.975 (the default
/// `quantile_probabilities`, but matched by value rather than a hardcoded index so this stays
/// correct if a caller ever requests a different set) and reports whether `truth` falls between
/// them. Returns `None` when `quantiles` is empty (draws not requested, or every draw failed to
/// produce a valid point for this parameter), so callers can fall back to the Wald-based check.
fn empirical_95_coverage(quantiles: &[mantra_fit::QuantileValue], truth: f64) -> Option<bool> {
    if quantiles.is_empty() {
        return None;
    }
    let lower = quantiles
        .iter()
        .min_by(|a, b| {
            (a.probability - 0.025)
                .abs()
                .total_cmp(&(b.probability - 0.025).abs())
        })?
        .value;
    let upper = quantiles
        .iter()
        .min_by(|a, b| {
            (a.probability - 0.975)
                .abs()
                .total_cmp(&(b.probability - 0.975).abs())
        })?
        .value;
    Some(lower <= truth && truth <= upper)
}

/// Rebuilds a `SegmentedPopulation` with this replicate's simulated observation values
/// substituted in, keyed by `(subject, source_row)`. Subjects with no records for this replicate
/// (a captured simulation failure) are dropped from the returned population rather than left with
/// stale placeholder values; the caller compares the returned count against the truth
/// population's subject count to detect this rather than silently fitting on placeholder data.
fn population_from_simulated_replicate(
    population: &SegmentedPopulation,
    report: &SimulationReport,
    replicate: usize,
) -> (SegmentedPopulation, usize) {
    let mut values: BTreeMap<(String, usize), f64> = BTreeMap::new();
    let mut simulated_subjects: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    for record in &report.records {
        if record.replicate != replicate {
            continue;
        }
        simulated_subjects.insert(record.subject.0.clone());
        if let Some(value) = record.simulated_observation {
            values.insert((record.subject.0.clone(), record.source_row), value);
        }
    }

    let mut replicate_population = population.clone();
    replicate_population
        .subjects
        .retain(|subject| simulated_subjects.contains(&subject.subject.0));
    replicate_population.total_records = replicate_population
        .subjects
        .iter()
        .map(|subject| subject.events.len())
        .sum();

    for subject in &mut replicate_population.subjects {
        for event in &mut subject.events {
            if let EventKind::Observation { value } = &mut event.event {
                if let Some(&simulated) = values.get(&(subject.subject.0.clone(), event.source_row))
                {
                    *value = simulated;
                }
            }
        }
    }

    let simulated_subject_count = replicate_population.subjects.len();
    (replicate_population, simulated_subject_count)
}

fn truth_natural_parameter_map(truth_pkg: &ModelPackage) -> BTreeMap<String, f64> {
    let mut map = BTreeMap::new();
    for parameter in &truth_pkg.scientific_model.parameters {
        map.insert(parameter.id.0.clone(), parameter.value);
    }
    for block in &truth_pkg.scientific_model.random_effects {
        for (row, eta_row) in block.effects.iter().enumerate() {
            for (col, eta_col) in block.effects.iter().enumerate() {
                if row == col {
                    map.insert(
                        format!("omega_variance[{}]", eta_row.0),
                        block.covariance[row][col],
                    );
                } else if row > col {
                    map.insert(
                        format!("omega_covariance[{},{}]", eta_row.0, eta_col.0),
                        block.covariance[row][col],
                    );
                }
            }
        }
    }
    map
}

/// Buckets `FitResult::boundary_diagnostics`'s free-text messages by the exact prefixes emitted
/// in `crates/mantra-fit/src/lib.rs`'s `boundary_diagnostics` function.
fn categorize_boundary_diagnostics(diagnostics: &[String]) -> serde_json::Value {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for line in diagnostics {
        let category = if line.contains("did not converge") {
            "unconverged_subject_modes"
        } else if line.contains("failed numerical evaluation") {
            "subject_evaluation_failures"
        } else if line.contains("boundary of the positive-definite cone") {
            "omega_boundary"
        } else if line.contains("near-singular") {
            "omega_near_singular"
        } else if line.contains("near-boundary IIV correlation") {
            "iiv_correlation_near_boundary"
        } else if line.contains("collapsed toward zero") {
            "residual_scale_collapsed"
        } else {
            "other"
        };
        *counts.entry(category).or_insert(0) += 1;
    }
    serde_json::json!(counts)
}

fn cholesky_lower_2x2(omega: &[Vec<f64>]) -> [[f64; 2]; 2] {
    let a = omega[0][0];
    let b = omega[1][0];
    let d = omega[1][1];
    let l11 = a.max(0.0).sqrt();
    let l21 = if l11 > 0.0 { b / l11 } else { 0.0 };
    let l22 = (d - l21 * l21).max(0.0).sqrt();
    [[l11, 0.0], [l21, l22]]
}

/// Recompiles the fitted point into a plan and computes `|(-Laplace objective) - (quadrature or
/// closed-form marginal log-likelihood)|` — this issue's "Laplace-vs-quadrature error" metric.
/// Tier 0 is the only tier using the exact normal-intercept closed form (it is the only tier
/// whose structural model actually *is* `y = theta + eta + sigma*err`); every other tier uses a
/// general quadrature oracle keyed off `eta_dimension` regardless of its dynamics — 1 random
/// effect (Tier 6, since #113's redesign) uses the univariate oracle, 2 (Tiers 1/2) the bivariate
/// one. See `marginal_likelihood.rs` for the scope limit.
fn laplace_vs_quadrature_error(
    tier: &TierSpec,
    initial_pkg: &ModelPackage,
    fit_result: &FitResult,
    replicate_population: &SegmentedPopulation,
) -> Result<f64, String> {
    let mut fitted_pkg = initial_pkg.clone();
    fitted_pkg.scientific_model = fit_result.model.clone();

    let quadrature_loglik = if tier.index == 0 {
        let theta = fitted_pkg
            .scientific_model
            .parameters
            .iter()
            .find(|parameter| matches!(parameter.role, ParameterRole::Structural))
            .map(|parameter| parameter.value)
            .ok_or_else(|| {
                "tier0 fitted model missing a structural (THETA) parameter".to_string()
            })?;
        let sigma = fitted_pkg
            .scientific_model
            .parameters
            .iter()
            .find(|parameter| matches!(parameter.role, ParameterRole::Residual))
            .map(|parameter| parameter.value)
            .ok_or_else(|| {
                "tier0 fitted model missing a residual (SIGMA_ADD) parameter".to_string()
            })?;
        let omega = fitted_pkg
            .scientific_model
            .random_effects
            .first()
            .map(|block| block.covariance[0][0].max(0.0).sqrt())
            .ok_or_else(|| "tier0 fitted model missing Omega".to_string())?;

        replicate_population
            .subjects
            .iter()
            .map(|subject| {
                let y: Vec<f64> = subject
                    .events
                    .iter()
                    .filter_map(|event| match &event.event {
                        EventKind::Observation { value } => Some(*value),
                        _ => None,
                    })
                    .collect();
                reference_normal_intercept_marginal_loglik(&y, theta, omega, sigma)
            })
            .sum::<f64>()
    } else if tier.eta_dimension == 1 {
        let fitted_plan = fitted_pkg.compile().map_err(|error| error.to_string())?;
        let omega = fitted_plan.omega[0][0].max(0.0).sqrt();
        let mut total = 0.0;
        for subject in &replicate_population.subjects {
            total += subject_marginal_loglik_1d(&fitted_plan, subject, omega);
        }
        total
    } else {
        let fitted_plan = fitted_pkg.compile().map_err(|error| error.to_string())?;
        let omega_chol = cholesky_lower_2x2(&fitted_plan.omega);
        let mut total = 0.0;
        for subject in &replicate_population.subjects {
            total += subject_marginal_loglik_2d(&fitted_plan, subject, omega_chol);
        }
        total
    };

    Ok((-fit_result.objective - quadrature_loglik).abs())
}

fn subject_marginal_loglik_1d(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    omega: f64,
) -> f64 {
    let data_conditional_nll = |eta: f64| -> f64 {
        simulate_subject(plan, subject, &[eta], GenericOdeSolverPolicy::default())
            .and_then(|predictions| observation_nll(&predictions, &plan.residual))
            .unwrap_or(f64::INFINITY)
    };
    // Issue #133 follow-up: `reference_marginal_loglik_1d` now windows its Simpson quadrature
    // around the located conditional mode instead of spreading `intervals` panels across the
    // full `[-6, 6]` prior-scale domain (see `mantra-reference`'s `marginal_likelihood` module
    // doc), so 64 panels is now a matter of tightening residual Simpson error, not a matter of
    // whether the posterior gets sampled at all. Measured against a 32768-panel truth on this
    // harness's own Tier 6 fixture at a converged RTR fit: 16 panels left a 1.25-nat total error
    // across 8 subjects, 64 panels left 0.0015 — for a 4x, not order-of-magnitude, extra cost
    // (each panel here is a full `generic_ode` solve). Same truncation/interval convention as
    // `subject_marginal_loglik_2d` below — an audit-level check, not a high-precision scientific
    // claim.
    reference_marginal_loglik_1d(data_conditional_nll, omega, 6.0, 64)
}

fn subject_marginal_loglik_2d(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    omega_chol: [[f64; 2]; 2],
) -> f64 {
    let data_conditional_nll = |eta1: f64, eta2: f64| -> f64 {
        simulate_subject(
            plan,
            subject,
            &[eta1, eta2],
            GenericOdeSolverPolicy::default(),
        )
        .and_then(|predictions| observation_nll(&predictions, &plan.residual))
        .unwrap_or(f64::INFINITY)
    };
    // Issue #133 follow-up: as in `subject_marginal_loglik_1d` above, `reference_marginal_loglik_2d`
    // now windows its nested Simpson quadrature around a located joint mode rather than spreading
    // `intervals`^2 panels across the full `[-6, 6]^2` prior-scale domain, so 65x65 = 4225
    // evaluations/subject is a residual-error safety margin, not the difference between sampling
    // the posterior at all and missing it entirely.
    reference_marginal_loglik_2d(data_conditional_nll, omega_chol, 6.0, 64)
}
