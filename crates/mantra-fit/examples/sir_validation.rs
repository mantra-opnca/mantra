//! Issue #108 validation harness: the supported iterative SIR provider on the qualified #39
//! fixtures, repeated across seeds and compared across proposal sources and policies under
//! identical fitted point, normal streams, candidate counts, measure, failure handling and
//! (where stated) adaptation.
//!
//! Writes `validation/sir/reports/sir_study{,_smoke}.json` (per-run diagnostics for every arm and
//! seed) and `sir_oracle_runs{,_smoke}.json` (full retained-candidate reports for one seed per arm
//! plus a simulation-consumption record, for `validation/scripts/verify_sir_oracle.py`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mantra_data::compile_events;
use mantra_fit::{
    estimate_sir_uncertainty, FitResult, SirAdaptation, SirFirstProposalPolicy, SirProposalSource,
    SirProposalWidthPolicy, SirReport, SirRequest, SirResampling, SirStage, SirTypeInflation,
};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

const BASE_SEED: u64 = 20_260_930;

struct Mode {
    name: &'static str,
    seeds: usize,
    schedule: Vec<SirStage>,
}

fn stage(candidates: usize, resamples: usize) -> SirStage {
    SirStage {
        candidates,
        resamples,
    }
}

fn parse_mode() -> (Mode, PathBuf) {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "full";
    let mut output_dir = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                mode = match args[i + 1].as_str() {
                    "smoke" => "smoke",
                    "full" => "full",
                    other => panic!("--mode expects smoke|full, got '{other}'"),
                };
                i += 2;
            }
            "--output-dir" => {
                output_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = output_dir.unwrap_or_else(|| root.join("validation/sir/reports"));
    let mode = if mode == "smoke" {
        Mode {
            name: "smoke",
            seeds: 3,
            schedule: vec![stage(200, 50), stage(200, 100)],
        }
    } else {
        Mode {
            name: "full",
            seeds: 10,
            schedule: vec![stage(1000, 200), stage(1000, 400), stage(1000, 500)],
        }
    };
    (mode, dir)
}

/// One named arm. Everything not listed is the request default, so an arm differs from the
/// conventional arm only in what its name says.
struct Arm {
    name: &'static str,
    role: &'static str,
    /// Retain full candidate records for the independent oracle (one seed per fixture).
    oracle: bool,
    build: fn(&mut SirRequest),
}

fn arms() -> Vec<Arm> {
    vec![
        Arm {
            name: "block_covariance_weighted_adaptation",
            role: "conventional proposal, MANTRA-native explicit policy (with replacement, weighted second-moment adaptation)",
            oracle: true,
            build: |r| {
                r.adaptation = SirAdaptation::WeightedSecondMoment;
            },
        },
        Arm {
            name: "block_covariance_no_adaptation",
            role: "conventional proposal reused every iteration (control for adaptation)",
            oracle: false,
            build: |_| {},
        },
        Arm {
            name: "block_covariance_psn_compat",
            role: "named compatibility policy: capped no-replacement resampling + Box-Cox resample adaptation with correlation cap 0.8 (not a claim of PsN equivalence)",
            oracle: true,
            build: |r| {
                r.resampling = SirResampling::CappedNoReplacement;
                r.adaptation = SirAdaptation::ResampleBoxCox {
                    correlation_cap: Some(0.8),
                };
            },
        },
        Arm {
            name: "full_observed_geometry_weighted_adaptation",
            role: "optional geometry proposal (full observed Laplace Hessian), same policy as the conventional arm",
            oracle: true,
            build: |r| {
                r.proposal_source = SirProposalSource::FullObservedGeometry;
                r.adaptation = SirAdaptation::WeightedSecondMoment;
            },
        },
        Arm {
            name: "expected_product_geometry_weighted_adaptation",
            role: "optional geometry proposal (expected block product), same policy as the conventional arm",
            oracle: false,
            build: |r| {
                r.proposal_source = SirProposalSource::ExpectedProductGeometry;
                r.adaptation = SirAdaptation::WeightedSecondMoment;
            },
        },
        Arm {
            name: "under_dispersed_proposal_control",
            role: "control: conventional proposal shrunk to 5% variance, no inflation policy, no adaptation",
            oracle: false,
            build: |r| {
                r.initial_variance_inflation = 0.05;
            },
        },
        Arm {
            name: "under_dispersed_proposal_inflated",
            role: "the same 5% proposal with the InflateWhenUnderDispersed width policy (maximum factor 100)",
            oracle: true,
            build: |r| {
                r.initial_variance_inflation = 0.05;
                r.proposal_width = SirProposalWidthPolicy::InflateWhenUnderDispersed {
                    maximum_factor: 100.0,
                };
            },
        },
        Arm {
            name: "under_dispersed_first_proposal_screened",
            role: "the same 5% proposal under first-proposal screening (redraw iteration 1 with a widened proposal until its dOFV curve is not significantly below chi-square)",
            oracle: true,
            build: |r| {
                r.initial_variance_inflation = 0.05;
                r.first_proposal = SirFirstProposalPolicy::ScreenAndInflate {
                    maximum_attempts: 6,
                    maximum_factor: 10.0,
                };
            },
        },
        Arm {
            name: "omega_sd_inflated_1_5",
            role: "PsN-style per-type inflation: Omega standard deviations x1.5 in the conventional proposal, other types unchanged",
            oracle: false,
            build: |r| {
                r.initial_inflation = SirTypeInflation {
                    fixed_effect_sd: 1.0,
                    residual_sd: 1.0,
                    omega_sd: 1.5,
                };
            },
        },
    ]
}

fn iteration_summary(iteration: &mantra_fit::SirIteration) -> Value {
    json!({
        "iteration": iteration.iteration,
        "candidates_requested": iteration.candidates_requested,
        "candidates_successful": iteration.candidates_successful,
        "candidates_outside_domain": iteration.candidates_outside_domain,
        "candidates_evaluation_failed": iteration.candidates_evaluation_failed,
        "resamples": iteration.resamples_requested,
        "distinct_resampled_candidates": iteration.distinct_resampled_candidates,
        "effective_sample_size": iteration.effective_sample_size,
        "maximum_normalized_weight": iteration.maximum_normalized_weight,
        "proposal_variance_inflation": iteration.proposal.variance_inflation,
        "proposal_mean_d_ofv": iteration.proposal_d_ofv.mean_d_ofv,
        "proposal_under_dispersed": iteration.proposal_under_dispersed,
        "recommended_variance_inflation": iteration.recommended_variance_inflation,
        "resample_mean_d_ofv": iteration.resample_d_ofv.mean_d_ofv,
        "resample_empirical_df_ratio": iteration.resample_d_ofv.empirical_df_ratio,
        "resample_cdf_adequate": iteration.resample_d_ofv.qualification.cdf_adequate,
        "resample_maximum_chi_square_cdf_excess": iteration.resample_d_ofv.qualification.maximum_chi_square_cdf_excess_over_empirical,
        "resample_dkw_allowance": iteration.resample_d_ofv.qualification.one_sided_dkw_allowance,
        "resample_below_fitted_objective": iteration.resample_d_ofv.below_fitted_objective,
        "resample_significantly_below_chi_square": iteration.resample_d_ofv.significantly_below_chi_square,
        "resample_maximum_empirical_cdf_excess": iteration.resample_d_ofv.maximum_empirical_cdf_excess_over_chi_square,
        "proposal_significantly_below_chi_square": iteration.proposal_d_ofv.significantly_below_chi_square,
        "proposal_maximum_empirical_cdf_excess": iteration.proposal_d_ofv.maximum_empirical_cdf_excess_over_chi_square,
        "resample_d_ofv_values": iteration.resample_d_ofv_values,
    })
}

fn run_summary(seed: u64, report: &SirReport, seconds: f64) -> Value {
    let final_summaries: Vec<Value> = report
        .uncertainty
        .parameter_summaries
        .iter()
        .map(|summary| {
            json!({
                "parameter": summary.descriptor.parameter,
                "estimate": summary.natural.estimate,
                "natural_sd": summary.natural.standard_deviation,
                "natural_median": summary.natural.median,
                "relative_standard_error_percent": summary.relative_standard_error_percent,
                "quantiles": summary.natural.quantiles,
            })
        })
        .collect();
    json!({
        "seed": seed,
        "seconds": seconds,
        "status": report.status,
        "qualified": report.uncertainty.qualification.qualified,
        "candidate_counts": report.candidate_counts,
        "first_proposal_screening": report.first_proposal_screening,
        "stopping": report.stopping,
        "iterations": report.iterations.iter().map(iteration_summary).collect::<Vec<_>>(),
        "final_parameter_summaries": final_summaries,
        "asymmetry": report.asymmetry,
    })
}

fn run_fixture(
    root: &Path,
    fixture: &str,
    initial_model: &str,
    fit_path: &str,
    mode: &Mode,
) -> Result<(Value, Value), Box<dyn std::error::Error>> {
    let package = load_model_package(&fs::read(root.join(initial_model))?)?.package;
    let fit: FitResult = serde_json::from_slice(&fs::read(root.join(fit_path))?)?;
    let events = mantra_data::load_event_document(&fs::read(
        root.join("validation/geometric_uncertainty/fixtures/population.events.json"),
    )?)?;
    let population = compile_events(&events.document.records)?;
    let omega_terms = fit.model.random_effects[0].effects.len()
        * (fit.model.random_effects[0].effects.len() + 1)
        / 2;
    // The issue's qualification gates: refuse to treat SIR as evidence on an unqualified fit.
    let diagnostics = fit
        .diagnostics
        .as_ref()
        .ok_or_else(|| format!("{fixture} has no population diagnostics"))?;
    let max_shrinkage = diagnostics
        .eta_shrinkage
        .iter()
        .map(|entry| entry.sd_shrinkage_percent.abs())
        .fold(0.0, f64::max);
    if !fit.converged
        || population.subjects.len() < 10 * omega_terms
        || fit.population_evaluation.failed_subjects != 0
        || fit.population_evaluation.evaluated_subjects != population.subjects.len()
        || !fit.boundary_diagnostics.is_empty()
        || max_shrinkage > 20.0
    {
        return Err(format!("{fixture} failed the SIR qualification gates").into());
    }
    let policy = RuntimePolicy::default();
    let mut arm_reports = Vec::new();
    let mut oracle_runs = Vec::new();
    for arm in arms() {
        let mut runs = Vec::new();
        for replicate in 0..mode.seeds {
            let seed = BASE_SEED + 1000 * replicate as u64;
            let mut request = SirRequest {
                schedule: mode.schedule.clone(),
                seed,
                retain_candidates: replicate == 0 && arm.oracle,
                ..SirRequest::default()
            };
            (arm.build)(&mut request);
            let started = Instant::now();
            let report = estimate_sir_uncertainty(&package, &fit, &population, &policy, &request)?;
            let seconds = started.elapsed().as_secs_f64();
            runs.push(run_summary(seed, &report, seconds));
            if replicate == 0 && arm.oracle {
                oracle_runs.push(json!({
                    "fixture": fixture,
                    "arm": arm.name,
                    "report": report,
                }));
            }
        }
        arm_reports.push(json!({
            "arm": arm.name,
            "role": arm.role,
            "runs": runs,
        }));
        eprintln!("{fixture}: finished arm {}", arm.name);
    }
    let fixture_report = json!({
        "fixture": fixture,
        "fit_report": fit_path,
        "fit_objective": fit.objective,
        "subjects": population.subjects.len(),
        "dimension": fit.model.parameters.len() + omega_terms,
        "qualification": {
            "converged": fit.converged,
            "subjects_per_free_omega_term": population.subjects.len() as f64 / omega_terms as f64,
            "failed_subjects": fit.population_evaluation.failed_subjects,
            "boundary_diagnostics": fit.boundary_diagnostics,
            "maximum_eta_sd_shrinkage_percent": max_shrinkage,
        },
        "fitted_parameters": fit.model.parameters.iter().map(|p| json!({"id": p.id.0, "value": p.value})).collect::<Vec<_>>(),
        "fitted_omega": fit.model.random_effects[0].covariance,
        "arms": arm_reports,
    });
    Ok((fixture_report, json!(oracle_runs)))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mode, output_dir) = parse_mode();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let suffix = if mode.name == "smoke" { "_smoke" } else { "" };
    let fixtures = [
        (
            "positive_only_well_characterized_oral",
            "validation/geometric_uncertainty/fixtures/positive_initial.model.json",
            "validation/geometric_uncertainty/reports/positive_fit.json",
        ),
        (
            "mixed_real_bounded_well_characterized_oral",
            "validation/geometric_uncertainty/fixtures/mixed_domain_initial.model.json",
            "validation/geometric_uncertainty/reports/mixed_domain_fit.json",
        ),
    ];
    let mut fixture_reports = Vec::new();
    let mut oracle_runs = Vec::new();
    for (name, model, fit) in fixtures {
        let (report, oracle) = run_fixture(&root, name, model, fit, &mode)?;
        fixture_reports.push(report);
        oracle_runs.extend(oracle.as_array().unwrap().iter().cloned());
    }
    fs::create_dir_all(&output_dir)?;
    let study = json!({
        "schema_version": "mantra.sir-validation-study/v1alpha1",
        "mode": mode.name,
        "base_seed": BASE_SEED,
        "seeds": mode.seeds,
        "schedule": mode.schedule,
        "objective": "LaplaceContinuous",
        "fixtures": fixture_reports,
    });
    fs::write(
        output_dir.join(format!("sir_study{suffix}.json")),
        serde_json::to_vec_pretty(&study)?,
    )?;
    fs::write(
        output_dir.join(format!("sir_oracle_runs{suffix}.json")),
        serde_json::to_vec(&json!({
            "schema_version": "mantra.sir-oracle-runs/v1alpha1",
            "mode": mode.name,
            "runs": oracle_runs,
        }))?,
    )?;
    println!("wrote SIR validation study to {}", output_dir.display());
    Ok(())
}
