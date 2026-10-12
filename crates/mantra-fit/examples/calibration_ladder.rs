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
    observation_nll, simulate_population_stochastic, simulate_subject, telemetry, SimulationConfig,
    SimulationReport,
};
use mantra_fit::joint_simultaneous::{
    fit_joint_simultaneous_experimental, EtaInitialization, JointSimultaneousConfig,
    JointStepControl, LogDetCurvature, PerSubjectSafeguard, SimultaneousMerit, TrustRegionMetric,
};
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, FitResult, OptimizerKind,
    ParameterUncertaintyRequest, UncertaintyDrawRequest,
};
use mantra_model::{
    load_model_package, EtaOptimizerMode, EtaPredictorMode, ExecutableModelPlan,
    GenericOdeSolverPolicy, ModelPackage, ParameterRole, RuntimePolicy,
};
use mantra_reference::marginal_likelihood::{
    reference_marginal_loglik_1d, reference_marginal_loglik_2d,
    reference_normal_intercept_marginal_loglik,
};

#[path = "support/calibration_ladder.rs"]
mod calibration_ladder_support;
use calibration_ladder_support::{
    empirical_95_coverage, population_from_simulated_replicate, truth_natural_parameter_map,
};

/// Which population optimizer the harness fits with (issue #21 round 2, step 4). `Rtr` (the
/// default) reproduces every prior invocation's output byte-for-byte; `JointSimultaneous` routes
/// the same fixtures, tolerances, and reported quantities through
/// `fit_joint_simultaneous_experimental` instead. The merit stays hardcoded at
/// `SimultaneousMerit::LaplaceAtCurrentEta` (`JointPenalized` is already established as biased
/// everywhere — see `validation/joint_simultaneous_step/README.md`). Its other three knobs are
/// exposed as flags, each defaulting to round 2's own winner so every prior `JointSimultaneous`
/// invocation still reproduces byte-for-byte: `--joint-step-control` (default `trust-region`, see
/// below), `--logdet-curvature` (default `secant` — the per-subject SR1 secant model, step 2's
/// winner: the exact fourth-order model reaches the same fixed points at several times the
/// per-trial cost), `--eta-initialization` (default `conditional-modes`), `--trust-region-metric`
/// (default `block-jacobi`, round 3), and `--per-subject-safeguard` (default `disabled`, round 5).
/// Issue #21 round 2, step 5 prep sweeps these across Tier 2 to check whether any is masking or
/// causing part of Tier 2's convergence-budget gap (§6/§8/§10).
///
/// `--dataset-label` (issue #21 round 6) names the exported dataset files: `full` writes the
/// canonical `reports/datasets/<tier>.csv` every comparator reads, any other label writes
/// `reports/datasets/<tier>_{label}.csv`. The default is `smoke`, matching the default replicate
/// count, so only a run that says `--dataset-label full` can replace the full-scale export (issue
/// #273: with the old default of an unmarked name, a bare 20-replicate run overwrote it).
///
/// Step control (`--joint-step-control`) defaults to `TrustRegion`, not step 3's
/// Levenberg-Marquardt: on this ladder's own Tier 2 (smoke scale, seed 20260910),
/// Levenberg-Marquardt failed 2/20 replicates outright (`the damped joint Hessian is not
/// numerically positive definite at any damping up to 1e12`) while the trust region succeeded on
/// all 20 at comparable cost — the opposite ranking from
/// `validation/optimizer_scaling`'s Tier 4 fixture (D=13 mammillary, not a ladder tier), where
/// from the conditional modes the trust region does not confirm convergence in 200 iterations
/// while Levenberg-Marquardt reaches the fixed point (`validation/joint_simultaneous_step/README.md`
/// §3 has the current counts, §3b those of September 2026, when this default was chosen). Neither
/// control dominates the other in general; this default is chosen for *this* harness's tiers on
/// measured evidence, and both remain reachable for comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PopulationOptimizer {
    Rtr,
    JointSimultaneous,
}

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
    /// implicit-function-theorem Hessian never does. Issue #152's own full-scale (n=500) rerun of
    /// Tiers 0/1/2 under `Rtr` then found the same pattern there too — most sharply on Tier 1,
    /// where `NaturalGradient`'s `converged` flag was true on only 52/500 replicates against
    /// `Rtr`'s 500/500, with bias/coverage numbers matching to within Monte Carlo noise and
    /// 3-7x faster wall time on every tier (see `validation/calibration_ladder/README.md`'s
    /// "Decision: `Rtr` becomes every tier's optimizer" section) — so all four tiers use `Rtr`.
    optimizer: OptimizerKind,
}

const TIERS: &[TierSpec] = &[
    TierSpec {
        index: 0,
        name: "tier0_normal_intercept",
        eta_dimension: 1,
        optimizer: OptimizerKind::Rtr,
    },
    TierSpec {
        index: 1,
        name: "tier1_1cmt_iv_rich",
        eta_dimension: 2,
        optimizer: OptimizerKind::Rtr,
    },
    TierSpec {
        index: 2,
        name: "tier2_1cmt_oral_sparse",
        eta_dimension: 2,
        optimizer: OptimizerKind::Rtr,
    },
    TierSpec {
        index: 6,
        name: "tier6_mm_oral_sparse",
        eta_dimension: 1,
        optimizer: OptimizerKind::Rtr,
    },
];

#[allow(clippy::type_complexity)]
fn parse_args() -> (
    usize,
    Option<usize>,
    u64,
    PathBuf,
    EtaOptimizerMode,
    EtaPredictorMode,
    PopulationOptimizer,
    JointStepControl,
    LogDetCurvature,
    EtaInitialization,
    TrustRegionMetric,
    PerSubjectSafeguard,
    String,
) {
    let mut replicates = 20usize;
    let mut tier6_replicates = None;
    let mut seed = 20260910u64;
    let mut output = None;
    let mut eta_optimizer = EtaOptimizerMode::DampedNewton;
    let mut eta_predictor = EtaPredictorMode::Off;
    let mut population_optimizer = PopulationOptimizer::Rtr;
    let mut joint_step_control = JointStepControl::TrustRegion;
    let mut logdet_curvature = LogDetCurvature::Secant;
    let mut eta_initialization = EtaInitialization::ConditionalModes;
    let mut trust_region_metric = TrustRegionMetric::BlockJacobi;
    let mut per_subject_safeguard = PerSubjectSafeguard::Disabled;
    let mut dataset_label = String::from("smoke");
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
            // Issues #141/#142: sweeps the IFT predictor-corrector eta warm start
            // (`RuntimePolicy.eta_predictor`) across the ladder's real 250-iteration/1e-9
            // budget, now that #142 wires it into `Rtr` (every tier's outer optimizer — see
            // `TierSpec::optimizer`'s doc comment). Default `off` reproduces every prior
            // invocation's output byte-for-byte.
            "--eta-predictor" => {
                eta_predictor = match args[i + 1].as_str() {
                    "accepted-step" => EtaPredictorMode::AcceptedStep,
                    "accepted-step-and-line-search" => EtaPredictorMode::AcceptedStepAndLineSearch,
                    "off" => EtaPredictorMode::Off,
                    other => panic!(
                        "--eta-predictor expects off|accepted-step|accepted-step-and-line-search, got '{other}'"
                    ),
                };
                i += 2;
            }
            "--population-optimizer" => {
                population_optimizer = match args[i + 1].as_str() {
                    "rtr" => PopulationOptimizer::Rtr,
                    "joint-simultaneous" => PopulationOptimizer::JointSimultaneous,
                    other => panic!(
                        "--population-optimizer expects rtr|joint-simultaneous, got '{other}'"
                    ),
                };
                i += 2;
            }
            "--joint-step-control" => {
                joint_step_control = match args[i + 1].as_str() {
                    "levenberg-marquardt" => JointStepControl::LevenbergMarquardt,
                    "trust-region" => JointStepControl::TrustRegion,
                    other => panic!(
                        "--joint-step-control expects levenberg-marquardt|trust-region, got '{other}'"
                    ),
                };
                i += 2;
            }
            // Issue #21 round 2, step 5 prep: exposes the joint step's remaining log-determinant
            // curvature model as a flag instead of hardcoding `Secant` (step 2's winner), so a
            // sweep can check whether `Exact` changes Tier 2's convergence-budget gap (§6).
            // `LogDetCurvature::Excluded` (round 1's superseded no-curvature model, a known linear
            // convergence tail) is deliberately not reachable here — not part of this sweep.
            "--logdet-curvature" => {
                logdet_curvature = match args[i + 1].as_str() {
                    "secant" => LogDetCurvature::Secant,
                    "exact" => LogDetCurvature::Exact,
                    other => panic!("--logdet-curvature expects secant|exact, got '{other}'"),
                };
                i += 2;
            }
            // Issue #21 round 2, step 5 prep: exposes eta's starting point for the joint step as a
            // flag instead of hardcoding `ConditionalModes`, for the same Tier 2 sweep.
            "--eta-initialization" => {
                eta_initialization = match args[i + 1].as_str() {
                    "conditional-modes" => EtaInitialization::ConditionalModes,
                    "zero" => EtaInitialization::Zero,
                    other => {
                        panic!("--eta-initialization expects conditional-modes|zero, got '{other}'")
                    }
                };
                i += 2;
            }
            // Issue #21 round 3: exposes the trust-region step's preconditioner as a flag.
            // `BlockJacobi` (the default, round 2's model) never reads the theta-eta coupling
            // block; `SchurCorrected` corrects the theta-theta block to the arrow matrix's Schur
            // complement, the same correction `arrow_step`'s `LevenbergMarquardt` path already
            // computes exactly every iteration — an information-geometry-motivated candidate for
            // Tier 2's correlated-random-effects convergence gap (§6/§8).
            "--trust-region-metric" => {
                trust_region_metric = match args[i + 1].as_str() {
                    "block-jacobi" => TrustRegionMetric::BlockJacobi,
                    "schur-corrected" => TrustRegionMetric::SchurCorrected,
                    other => panic!(
                        "--trust-region-metric expects block-jacobi|schur-corrected, got '{other}'"
                    ),
                };
                i += 2;
            }
            // Issue #21 round 5: caps each subject's own eta step (raw Euclidean, 100.0) after the
            // step is solved, and rejects an otherwise-accepted step if any subject's own merit got
            // substantially worse even though the aggregate improved — a fix for the mechanism
            // round 4 traced (a single accepted step can send one subject's eta into a near-flat
            // curvature direction the aggregate agreement ratio can't see). `disabled` (the
            // default) reproduces every prior invocation's output byte-for-byte.
            "--per-subject-safeguard" => {
                per_subject_safeguard = match args[i + 1].as_str() {
                    "disabled" => PerSubjectSafeguard::Disabled,
                    "enabled" => PerSubjectSafeguard::Enabled,
                    other => {
                        panic!("--per-subject-safeguard expects disabled|enabled, got '{other}'")
                    }
                };
                i += 2;
            }
            // A footgun found in issue #21 round 6: `reports/datasets/<tier>.csv` is a *shared*
            // filename keyed only by tier name, written by every invocation regardless of
            // `--replicates` — so a smoke-scale run (20 replicates) silently overwrites the
            // full-scale run's (500 replicates) exported dataset, and vice versa, even though
            // `audit_calibration_optimum_tier0.py` and this README hardcode that path expecting
            // the full-scale content. `full` is the full-scale path byte-for-byte
            // (`reports/datasets/<tier>.csv`); any other label, the default `smoke` included,
            // appends `_{label}` to the filename (`reports/datasets/<tier>_{label}.csv`) instead
            // of overwriting it.
            "--dataset-label" => {
                dataset_label = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = output.unwrap_or_else(|| {
        root.join("validation/calibration_ladder/reports/calibration_ladder.json")
    });
    (
        replicates,
        tier6_replicates,
        seed,
        output,
        eta_optimizer,
        eta_predictor,
        population_optimizer,
        joint_step_control,
        logdet_curvature,
        eta_initialization,
        trust_region_metric,
        per_subject_safeguard,
        dataset_label,
    )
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
    let (
        replicates,
        tier6_replicates,
        seed,
        output_path,
        eta_optimizer,
        eta_predictor,
        population_optimizer,
        joint_step_control,
        logdet_curvature,
        eta_initialization,
        trust_region_metric,
        per_subject_safeguard,
        dataset_label,
    ) = parse_args();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixtures_dir = root.join("validation/calibration_ladder/fixtures");
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }

    println!("==========================================================================");
    println!("MANTRA G1 Simulation-Estimation Calibration Ladder (Issue #10)");
    println!(
        "Tiers 0, 1, 2, 6 | {replicates} replicates/tier (Tier 6: {}) | seed {seed} | eta_optimizer {eta_optimizer:?} | eta_predictor {eta_predictor:?} | population_optimizer {population_optimizer:?}{}",
        replicates_for_tier(&TIERS[3], replicates, tier6_replicates),
        match population_optimizer {
            PopulationOptimizer::JointSimultaneous => format!(
                " | joint_step_control {joint_step_control:?} | logdet_curvature {logdet_curvature:?} | eta_initialization {eta_initialization:?} | trust_region_metric {trust_region_metric:?} | per_subject_safeguard {per_subject_safeguard:?}"
            ),
            PopulationOptimizer::Rtr => String::new(),
        }
    );
    println!("==========================================================================");

    let mut tier_reports = Vec::new();
    for tier in TIERS {
        let tier_replicates = replicates_for_tier(tier, replicates, tier6_replicates);
        println!(
            "\n>>> Tier {}: {} ({tier_replicates} replicates)",
            tier.index, tier.name
        );
        let report = run_tier(
            tier,
            &fixtures_dir,
            tier_replicates,
            seed,
            eta_optimizer,
            eta_predictor,
            population_optimizer,
            joint_step_control,
            logdet_curvature,
            eta_initialization,
            trust_region_metric,
            per_subject_safeguard,
            &dataset_label,
        )?;
        tier_reports.push(report);
    }

    let combined = serde_json::json!({
        "schema_version": "mantra.calibration-ladder-report/v1alpha1",
        "generator": "crates/mantra-fit/examples/calibration_ladder.rs",
        "seed": seed,
        "replicates_per_tier": replicates,
        "tier6_replicates": replicates_for_tier(&TIERS[3], replicates, tier6_replicates),
        "eta_predictor": format!("{eta_predictor:?}"),
        "population_optimizer": format!("{population_optimizer:?}"),
        "joint_step_control": format!("{joint_step_control:?}"),
        "logdet_curvature": format!("{logdet_curvature:?}"),
        "eta_initialization": format!("{eta_initialization:?}"),
        "trust_region_metric": format!("{trust_region_metric:?}"),
        "per_subject_safeguard": format!("{per_subject_safeguard:?}"),
        "tiers": tier_reports,
    });
    fs::write(&output_path, serde_json::to_vec_pretty(&combined)?)?;
    println!("\nwrote {}", output_path.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_tier(
    tier: &TierSpec,
    fixtures_dir: &Path,
    replicates: usize,
    seed: u64,
    eta_optimizer: EtaOptimizerMode,
    eta_predictor: EtaPredictorMode,
    population_optimizer: PopulationOptimizer,
    joint_step_control: JointStepControl,
    logdet_curvature: LogDetCurvature,
    eta_initialization: EtaInitialization,
    trust_region_metric: TrustRegionMetric,
    per_subject_safeguard: PerSubjectSafeguard,
    dataset_label: &str,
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
        eta_predictor,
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
    // even at the same replicate index. The filename is suffixed by `dataset_label` (`full`, which
    // the full-scale justfile recipes pass, is the unsuffixed canonical name; the default `smoke`
    // and any other label are suffixed) so a smoke-scale run never overwrites the full-scale run's
    // export or vice versa (issue #21 round 6 found this exact collision: a smoke run had silently
    // clobbered the committed full-scale dataset every consumer of the un-suffixed path expects).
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
    if dataset_label.is_empty() {
        return Err("--dataset-label must not be empty: pass `full` for the canonical name".into());
    }
    let dataset_filename = if dataset_label == "full" {
        format!("{}.csv", tier.name)
    } else {
        format!("{}_{}.csv", tier.name, dataset_label)
    };
    fs::write(datasets_dir.join(dataset_filename), dataset_csv)?;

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
            population_optimizer,
            joint_step_control,
            logdet_curvature,
            eta_initialization,
            trust_region_metric,
            per_subject_safeguard,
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
    population_optimizer: PopulationOptimizer,
    joint_step_control: JointStepControl,
    logdet_curvature: LogDetCurvature,
    eta_initialization: EtaInitialization,
    trust_region_metric: TrustRegionMetric,
    per_subject_safeguard: PerSubjectSafeguard,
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
    // Issue #141: per-replicate solver telemetry (mean conditional-mode/eta iterations, total BDF
    // steps, predictor seed attempts/fallback rate) for the broader eta_predictor cost/benefit
    // evaluation #138's spike asked for. Safe to reset/enable/snapshot/disable per replicate
    // because `run_tier`'s replicate loop is strictly sequential (no rayon/threading in this
    // file) — a concurrent evaluation would make these process-global counters cross-contaminate
    // between replicates.
    telemetry::reset();
    telemetry::enable();
    // Issue #21 round 2, step 4: `JointSimultaneous` routes through the joint step instead of
    // `tier.optimizer`, at the same tolerances, and re-evaluates its own final theta as an
    // ordinary `FitResult` (`JointSimultaneousResult::fit`) so every downstream consumer here
    // (uncertainty, `per_parameter`, the Laplace-vs-quadrature audit) is unchanged code. Its own
    // joint gradient norm is Euclidean over `(theta, eta_1..N)`, not `Rtr`'s Fisher-metric norm,
    // so `config.gradient_tolerance` means a different physical quantity for the two arms; that
    // is recorded, not hidden, in `joint_simultaneous.gradient_tolerance_is_euclidean` below.
    let (fit_outcome, joint_extra): (
        Result<FitResult, mantra_types::MantraError>,
        Option<serde_json::Value>,
    ) = match population_optimizer {
        PopulationOptimizer::Rtr => (
            fit_with_optimizer(
                tier.optimizer,
                initial_plan,
                &replicate_population,
                policy,
                &config,
            ),
            None,
        ),
        PopulationOptimizer::JointSimultaneous => {
            let joint_config = JointSimultaneousConfig {
                fit: config.clone(),
                merit: SimultaneousMerit::LaplaceAtCurrentEta,
                eta_initialization,
                logdet_curvature,
                step_control: joint_step_control,
                trust_region_metric,
                per_subject_safeguard,
            };
            match fit_joint_simultaneous_experimental(
                initial_plan,
                &replicate_population,
                policy,
                &joint_config,
            ) {
                Ok(joint_result) => {
                    let extra = serde_json::json!({
                        "merit_value": joint_result.merit_value,
                        "trial_evaluations": joint_result.counters.trial_evaluations,
                        "mode_searches": joint_result.counters.mode_searches,
                        "final_eta_distance_to_modes": joint_result.final_eta_distance_to_modes,
                        "joint_converged": joint_result.converged,
                        "step_control": format!("{joint_step_control:?}"),
                        "logdet_curvature": format!("{logdet_curvature:?}"),
                        "eta_initialization": format!("{eta_initialization:?}"),
                        "trust_region_metric": format!("{trust_region_metric:?}"),
                        "per_subject_safeguard": format!("{per_subject_safeguard:?}"),
                        "gradient_tolerance_is_euclidean": true,
                    });
                    (Ok(joint_result.fit), Some(extra))
                }
                Err(error) => (Err(error), None),
            }
        }
    };
    let solver_telemetry = telemetry::snapshot();
    telemetry::disable();
    let fit_result = fit_outcome.map_err(|error| error.to_string())?;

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
        "joint_simultaneous": joint_extra,
        "solver_telemetry": {
            "mean_conditional_mode_iterations": solver_telemetry.mean_conditional_mode_iterations,
            "total_bdf_steps": solver_telemetry.total_bdf_steps,
            "predictor_seed_attempts": solver_telemetry.predictor_seed_attempts,
            "predictor_seed_used": solver_telemetry.predictor_seed_used,
            "predictor_seed_fallback_rate": solver_telemetry.predictor_seed_fallback_rate,
        },
    }))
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
        } else if line.contains("coordinate with negligible information") {
            // Issue #278: a variance or residual scale going to zero is reported where the fit's
            // metric finds its coordinate uninformed, not by a threshold on the number.
            "uninformed_metric_coordinate"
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
            .and_then(|predictions| observation_nll(&predictions, plan.primary_residual()))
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
        .and_then(|predictions| observation_nll(&predictions, plan.primary_residual()))
        .unwrap_or(f64::INFINITY)
    };
    // Issue #133 follow-up: as in `subject_marginal_loglik_1d` above, `reference_marginal_loglik_2d`
    // now windows its nested Simpson quadrature around a located joint mode rather than spreading
    // `intervals`^2 panels across the full `[-6, 6]^2` prior-scale domain, so 65x65 = 4225
    // evaluations/subject is a residual-error safety margin, not the difference between sampling
    // the posterior at all and missing it entirely.
    reference_marginal_loglik_2d(data_conditional_nll, omega_chol, 6.0, 64)
}
