//! Issue #162, Tiers 1/2/6: does the design (subject count) determine whether the finite-sample
//! NLL minimum sits at truth at nominal likelihood-ratio rates, and is there a residual bias even
//! at effectively infinite sample size?
//!
//! Reuses the checked-in Monte Carlo replicates rather than simulating new ones: for a scale
//! factor K, every consecutive group of K of the harness's R replicates is concatenated (subjects
//! renamed to stay unique) into one K*N-subject dataset and fit once. Since total subjects fit
//! across a scale factor's `R/K` groups is always `R*N` regardless of K, the whole sweep costs
//! about `len(scales)` times one baseline harness run, not `sum(K)` times.
//!
//! Two questions share this one mechanism:
//! - **Design-scaling (Step B)**: for each K, the per-group likelihood-ratio statistic
//!   `2 * (NLL(truth) - NLL(fit))` should be chi-square-`p` and truth should fall outside its own
//!   95% likelihood region about 5% of the time; `analyze_calibration_optimum_audit.py` checks
//!   whether that fraction converges to 5% as K grows.
//! - **Pooled/asymptotic bias (Step A)**: the largest K (all R replicates in one group) gives a
//!   single near-zero-variance fit — its estimate is a plug-in for the *expected*-NLL minimizer,
//!   isolating asymptotic (Laplace/design) bias from finite-sample noise (Tier 0's closed-form
//!   analogue is `audit_calibration_optimum_tier0.py`'s `pooled_bias`). Every group at every scale
//!   also gets full `estimate_parameter_uncertainty` (SE, z-score, empirical coverage), so a
//!   per-parameter SD-vs-reported-SE ratio or coverage anomaly noticed at the baseline scale (not
//!   only the 5 parameters #162 originally named) can be tracked across scales directly: shrinking
//!   toward nominal means finite-sample noise, staying put means a persistent SE-construction
//!   issue for that parameter.
//!
//! Every fit failure is recorded, never dropped (AGENTS.md). Optimizer matches each tier's
//! checked-in harness choice (`calibration_ladder.rs`'s `TierSpec::optimizer`), polished by `Rtr`
//! from the fitted point as a minimum check (mirrors `calibration_ladder_optimum_audit.rs`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use mantra_data::{
    compile_events, load_event_document, EventRecord, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::{evaluate_population, simulate_population_stochastic, SimulationConfig};
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, FitConfig, FitResult, OptimizerKind,
    ParameterUncertaintyRequest, UncertaintyDrawRequest,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_types::SubjectId;

#[path = "support/calibration_ladder.rs"]
mod calibration_ladder_support;
use calibration_ladder_support::{
    empirical_95_coverage, population_from_simulated_replicate, truth_natural_parameter_map,
};

/// Must match `calibration_ladder.rs`'s `TIERS` (name, optimizer); Tier 0 is excluded (it has an
/// exact closed-form counterpart in `audit_calibration_optimum_tier0.py`).
const TIERS: &[(usize, &str, OptimizerKind)] = &[
    (1, "tier1_1cmt_iv_rich", OptimizerKind::NaturalGradient),
    (2, "tier2_1cmt_oral_sparse", OptimizerKind::NaturalGradient),
    (6, "tier6_mm_oral_sparse", OptimizerKind::Rtr),
];

struct Args {
    tiers: Vec<usize>,
    scales: Vec<usize>,
    replicates: usize,
    seed: u64,
    output: PathBuf,
}

fn parse_args() -> Args {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut args = Args {
        tiers: vec![1, 2, 6],
        scales: vec![1, 2, 4, 8],
        replicates: 500,
        seed: 20260910,
        output: root.join("validation/calibration_ladder/reports/design_scaling_full.json"),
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
            "--scales" => {
                args.scales = value
                    .split(',')
                    .map(|s| s.parse().expect("--scales takes e.g. 1,2,4,8"))
                    .collect()
            }
            "--replicates" => args.replicates = value.parse().expect("integer"),
            "--seed" => args.seed = value.parse().expect("integer"),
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
    let mut tier_reports = Vec::new();
    for &tier_index in &args.tiers {
        let &(_, name, optimizer) = TIERS
            .iter()
            .find(|(index, ..)| *index == tier_index)
            .ok_or("--tiers supports 1, 2, 6 (Tier 0 has its own exact-oracle script)")?;
        println!(">>> Tier {tier_index}: {name}");
        tier_reports.push(run_tier(tier_index, name, optimizer, &fixtures_dir, &args)?);
    }
    let combined = serde_json::json!({
        "schema_version": "mantra.calibration-ladder-design-scaling/v1alpha1",
        "generator": "crates/mantra-fit/examples/calibration_ladder_design_scaling.rs",
        "issue": 162,
        "seed": args.seed,
        "replicates": args.replicates,
        "scales": args.scales,
        "tiers": tier_reports,
    });
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args.output, serde_json::to_vec_pretty(&combined)?)?;
    println!("wrote {}", args.output.display());
    Ok(())
}

fn run_tier(
    tier_index: usize,
    name: &str,
    optimizer: OptimizerKind,
    fixtures_dir: &Path,
    args: &Args,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let truth_pkg = load_model_package(&fs::read(
        fixtures_dir.join(format!("{name}_truth.model.json")),
    )?)?
    .package;
    let truth_plan = truth_pkg.compile()?;
    let event_doc =
        load_event_document(&fs::read(fixtures_dir.join(format!("{name}.events.json")))?)?;
    let population = compile_events(&event_doc.document.records)?;
    let truth_values = truth_natural_parameter_map(&truth_pkg);

    let policy = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    let run_id = format!("calibration-ladder-tier{tier_index}");
    let sim_config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: args.seed,
        replicates: args.replicates,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: Some(run_id.clone()),
        capture_failures: true,
        generic_ode_solver: policy.generic_ode_solver,
    };
    let simulation_report =
        simulate_population_stochastic(&truth_plan, &population, &sim_config, &policy, &run_id)?;

    let base_populations: Vec<SegmentedPopulation> = (0..args.replicates)
        .map(|replicate| {
            let (pop, count) =
                population_from_simulated_replicate(&population, &simulation_report, replicate);
            assert_eq!(
                count,
                population.subjects.len(),
                "replicate {replicate} missing subjects"
            );
            pop
        })
        .collect();

    let mut scale_reports = Vec::new();
    for &scale in &args.scales {
        if scale == 0 || scale > args.replicates {
            continue;
        }
        let groups: Vec<&[SegmentedPopulation]> = base_populations.chunks_exact(scale).collect();
        println!(
            "    scale {scale}x: {} groups of {scale} replicate(s)",
            groups.len()
        );
        // Sequential over groups (matches `calibration_ladder.rs`'s own harness loop), each fit
        // using the ambient default rayon pool for per-subject parallelism. A nested
        // `par_iter` of single-thread-pool fits (as in `calibration_ladder_optimum_audit.rs`)
        // overflowed the stack once every group also ran a full `estimate_parameter_uncertainty`
        // draw pass — total subject-fit work is scale-invariant (§ module doc), so sequential
        // execution here costs no more wall time overall, just less across-group overlap.
        let mut group_results = Vec::with_capacity(groups.len());
        for (group_index, group) in groups.iter().enumerate() {
            let combined = combine_populations(group);
            group_results.push(fit_group(
                &truth_pkg,
                &truth_values,
                &combined,
                optimizer,
                &policy,
                args.seed.wrapping_add(group_index as u64),
            ));
            let finished = group_index + 1;
            if finished % 25 == 0 || finished == groups.len() {
                println!("      {finished}/{} groups fit", groups.len());
            }
        }
        scale_reports.push(serde_json::json!({
            "scale": scale,
            "subjects_per_group": scale * population.subjects.len(),
            "groups": group_results,
        }));
    }

    Ok(serde_json::json!({
        "tier": tier_index,
        "name": name,
        "optimizer": format!("{optimizer:?}"),
        "truth": truth_values,
        "base_subjects": population.subjects.len(),
        "scales": scale_reports,
    }))
}

/// Concatenates a group of already-fully-simulated replicate populations into one, renaming every
/// subject `{original_id}-r{index_within_group}` so identical subject ids across replicates (every
/// replicate reuses the same subject-id scheme) don't collide.
fn combine_populations(group: &[SegmentedPopulation]) -> SegmentedPopulation {
    let mut subjects = Vec::new();
    for (index, population) in group.iter().enumerate() {
        for subject in &population.subjects {
            let renamed_id = SubjectId(format!("{}-r{index}", subject.subject.0));
            let events: Vec<EventRecord> = subject
                .events
                .iter()
                .map(|event| EventRecord {
                    endpoint: None,
                    subject: renamed_id.clone(),
                    ..event.clone()
                })
                .collect();
            subjects.push(SubjectEvents {
                subject: renamed_id,
                events,
            });
        }
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        declarations: Default::default(),
        subjects,
        total_records,
    }
}

fn fit_group(
    truth_pkg: &ModelPackage,
    truth_values: &BTreeMap<String, f64>,
    population: &SegmentedPopulation,
    optimizer: OptimizerKind,
    policy: &RuntimePolicy,
    draw_seed: u64,
) -> serde_json::Value {
    let config = FitConfig {
        max_iterations: 250,
        initial_step: 1.0,
        objective_tolerance: 1e-9,
        ..FitConfig::default()
    };
    let objective_at_truth = truth_pkg
        .compile()
        .map_err(|e| e.to_string())
        .and_then(|plan| {
            evaluate_population(&plan, population, policy)
                .and_then(|e| e.objective_value())
                .map_err(|e| e.to_string())
        });

    // Fit from truth: the audit question is "is truth close to the minimum", which needs a
    // reliable path to that minimum, not a check of the harness's own from-a-perturbed-start path
    // (that's `calibration_ladder_optimum_audit.rs`'s job for the baseline scale already).
    let fit = truth_pkg
        .compile()
        .map_err(|e| e.to_string())
        .and_then(|plan| {
            fit_with_optimizer(optimizer, &plan, population, policy, &config)
                .map_err(|e| e.to_string())
        });
    let Ok(fit) = fit else {
        return serde_json::json!({
            "status": "fit_error", "error": fit.err(),
            "objective_at_truth": objective_at_truth.ok(),
        });
    };

    // Minimum check: Rtr continuing from the fit, same rationale as the optimum audit.
    let mut fitted_pkg = truth_pkg.clone();
    fitted_pkg.scientific_model = fit.model.clone();
    let polish = fitted_pkg
        .compile()
        .map_err(|e| e.to_string())
        .and_then(|plan| {
            fit_with_optimizer(OptimizerKind::Rtr, &plan, population, policy, &config)
                .map_err(|e| e.to_string())
        });
    let (best_objective, best_fit) = match &polish {
        Ok(polished) if polished.objective < fit.objective => (polished.objective, polished),
        _ => (fit.objective, &fit),
    };

    let mut result = serde_json::json!({
        "status": "success",
        "objective_at_truth": objective_at_truth.ok(),
        "fit_objective": fit.objective,
        "converged": fit.converged,
        "iterations": fit.iterations.len(),
        "polish_objective": polish.as_ref().ok().map(|p| p.objective),
        "best_objective": best_objective,
        "estimates": natural_estimates(truth_pkg, best_fit),
    });

    // Full uncertainty (SE, z-score, and empirical draw-based coverage) at *every* group, not
    // just the largest scale: the question this answers — does a parameter's SD/SE ratio and
    // coverage shrink toward nominal as the design (subject count) grows, or stay stuck — needs
    // the curve across scales, not just the single asymptotic (largest-K) point. Same draw
    // mechanism and cost profile as the harness (`calibration_ladder.rs`), so this is no more
    // expensive per group than the checked-in baseline run already pays.
    result["uncertainty"] = match estimate_parameter_uncertainty(
        truth_pkg,
        best_fit,
        population,
        policy,
        &ParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                seed: draw_seed,
                ..UncertaintyDrawRequest::default()
            }),
            ..ParameterUncertaintyRequest::default()
        },
    ) {
        Ok(uncertainty) => {
            let per_parameter: Vec<_> = uncertainty
                .parameter_summaries
                .iter()
                .filter_map(|summary| {
                    let truth = *truth_values.get(&summary.descriptor.parameter)?;
                    let se = summary.natural.standard_deviation?;
                    Some(serde_json::json!({
                        "parameter": summary.descriptor.parameter,
                        "estimate": summary.natural.estimate,
                        "standard_error": se,
                        "z_score": (summary.natural.estimate - truth) / se,
                        "covered_95_empirical": empirical_95_coverage(&summary.natural.quantiles, truth),
                    }))
                })
                .collect();
            serde_json::json!({"status": "success", "per_parameter": per_parameter})
        }
        Err(error) => {
            serde_json::json!({"status": "uncertainty_error", "error": error.to_string()})
        }
    };
    result
}

fn natural_estimates(truth_pkg: &ModelPackage, fit: &FitResult) -> BTreeMap<String, f64> {
    let mut fitted = truth_pkg.clone();
    fitted.scientific_model = fit.model.clone();
    truth_natural_parameter_map(&fitted)
}
