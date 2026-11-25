//! Issue #355's evidence: SAEM and importance-sampling EM on records that are not Gaussian
//! observations (left-censored concentrations on an additive normal error, and `poisson` counts),
//! the importance-sampling evaluation and the Louis information on the same records, each against
//! the exact marginal likelihood by an independent quadrature (`tests/support/record_families.rs`).
//! Writes `validation/saem/reports/records.json`, which `render_saem.py` turns into the README's
//! section 7 and `saem_records_evidence.py` into its figure.

#![allow(clippy::needless_range_loop)]

#[path = "../tests/support/record_families.rs"]
mod record_families;

use std::path::{Path, PathBuf};

use mantra_data::SegmentedPopulation;
use mantra_fit::expectation_maximization::{latent_centering, MuDesign};
use mantra_fit::{
    evaluate_importance_sampling, fit_importance_em, fit_saem, fit_with_optimizer, FitConfig,
    ImportanceEmPolicy, ImportanceSamplingPolicy, OptimizerKind, PopulationObjective, SaemPolicy,
};
use mantra_information::louis::{complete_data_louis_information, LouisRequest};
use mantra_information::theta_parameter_names;
use mantra_manifolds::CovarianceChart;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use record_families::{
    censored_share, observed_information, population_nll, reference_fit, simulate, Family, Record,
    ReferenceFit,
};
use serde_json::{json, Value};

const SUBJECTS: usize = 60;
const SAEM_SEEDS: [u64; 3] = [1, 2, 3];
const IMPORTANCE_SEEDS: [u64; 3] = [1, 2, 3];
const IMPORTANCE_EM_SEEDS: [u64; 3] = [1, 2, 3];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn data_seed(family: Family) -> u64 {
    match family {
        Family::Censored => 355,
        Family::Poisson => 3550,
    }
}

fn threads(count: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(count),
        ..RuntimePolicy::default()
    }
}

/// The plan of a fitted model, in the package it was fitted from.
fn plan_of(family: Family, model: &mantra_model::ScientificModel) -> ExecutableModelPlan {
    let mut document = record_families::package(family, family.start());
    document["scientific_model"] = serde_json::to_value(model).unwrap();
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// A plan's chart coordinates in the closures' order.
fn chart(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut values = plan.free_fixed_coordinates();
    values.extend(plan.free_residual_log_coordinates());
    values.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    values
}

/// The schedule of every SAEM run here: 40 burn-in and 60 averaging iterations, two chains.
fn saem_rules(seed: u64) -> SaemPolicy {
    SaemPolicy {
        seed,
        chains: 2,
        adaptation_iterations: 30,
        burn_in_iterations: 40,
        accumulation_iterations: 60,
        retained_iterations: 60,
        ..SaemPolicy::default()
    }
}

fn saem_config(rules: SaemPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(rules),
        ..FitConfig::default()
    }
}

/// One estimate against the reference fit: per coordinate in the reference's standard errors,
/// their root mean square and worst, and the exact negative log-likelihood above the reference
/// optimum.
fn against_reference(
    family: Family,
    reference: &[Vec<Record>],
    fit: &ReferenceFit,
    names: &[String],
    estimate: &[f64],
) -> Value {
    let scaled: Vec<f64> = (0..names.len())
        .map(|k| (estimate[k] - fit.chart[k]) / fit.standard_errors[k])
        .collect();
    let rms = (scaled.iter().map(|d| d * d).sum::<f64>() / scaled.len() as f64).sqrt();
    let worst = (0..scaled.len())
        .max_by(|&a, &b| scaled[a].abs().total_cmp(&scaled[b].abs()))
        .unwrap();
    json!({
        "chart": estimate,
        "in_standard_errors": scaled,
        "distance_rms": rms,
        "worst_coordinate": names[worst],
        "worst_in_standard_errors": scaled[worst],
        "exact_nll_above_optimum": population_nll(family, reference, estimate) - fit.objective,
    })
}

/// The population with every censored record left out: the control that discards what the
/// censored records say (it is the data a fit ignoring them sees).
fn without_censored(population: &SegmentedPopulation) -> SegmentedPopulation {
    let mut kept = population.clone();
    for subject in &mut kept.subjects {
        subject.events.retain(|record| {
            !matches!(
                record.event,
                mantra_data::EventKind::CensoredObservation { .. }
            )
        });
    }
    kept
}

fn family_study(family: Family) -> Value {
    let (population, reference) = simulate(family, SUBJECTS, data_seed(family));
    let start = record_families::plan(family, family.start());
    let names = theta_parameter_names(&start);
    assert_eq!(
        chart(&start),
        family.start().chart(),
        "the reference chart is production's"
    );
    let started = std::time::Instant::now();
    let fit = reference_fit(family, &reference);
    eprintln!(
        "{}: reference fit {:.1} s",
        family.key(),
        started.elapsed().as_secs_f64()
    );
    let policy = RuntimePolicy::default();
    let compare = |estimate: &[f64]| against_reference(family, &reference, &fit, &names, estimate);

    let mut fits = Vec::new();
    // The production Laplace fit.
    let laplace = fit_with_optimizer(
        OptimizerKind::Rtr,
        &start,
        &population,
        &policy,
        &FitConfig {
            max_iterations: 200,
            ..FitConfig::default()
        },
    )
    .unwrap();
    let mut row = compare(&chart(&plan_of(family, &laplace.model)));
    row["method"] = json!("LaplaceContinuous (rtr)");
    row["stop"] = json!(if laplace.converged {
        "converged"
    } else {
        "not converged"
    });
    fits.push(row);
    // The SAEM stage over seeds.
    for seed in SAEM_SEEDS {
        let started = std::time::Instant::now();
        let saem = fit_saem(&start, &population, &policy, &saem_config(saem_rules(seed))).unwrap();
        eprintln!(
            "{}: saem seed {seed} {:.1} s",
            family.key(),
            started.elapsed().as_secs_f64()
        );
        let mut row = compare(&chart(&plan_of(family, &saem.model)));
        row["method"] = json!("SAEM");
        row["seed"] = json!(seed);
        row["stop"] = json!(serde_json::to_value(saem.stop).unwrap());
        row["failed_subjects"] = json!(saem.failures.len());
        row["failed_proposals"] = json!(saem
            .chains
            .proposals
            .iter()
            .map(|k| k.failed)
            .sum::<usize>());
        row["proposals"] = json!(saem
            .chains
            .proposals
            .iter()
            .map(|k| k.proposed)
            .sum::<usize>());
        row["acceptance"] = json!(saem
            .chains
            .proposals
            .iter()
            .map(|k| k.acceptance())
            .collect::<Vec<_>>());
        row["newton_decrement"] =
            json!(saem.stationarity.as_ref().and_then(|s| s.newton_decrement));
        row["first_failed_proposal"] = json!(saem
            .chains
            .failed_proposals
            .first()
            .map(|(_, message)| message.clone()));
        fits.push(row);
    }
    // Importance-sampling EM, the other consumer of the M-step over draws, on both fixtures. On
    // the counts a far-tail draw keeps a positive weight where the rate is tiny; the M-step's
    // second-order pass over it is taken in the rate's binary units (issue #356).
    for seed in IMPORTANCE_EM_SEEDS {
        let started = std::time::Instant::now();
        let config = FitConfig {
            population_objective: PopulationObjective::ImportanceSamplingEm,
            importance_em: Some(ImportanceEmPolicy {
                seed,
                ..ImportanceEmPolicy::default()
            }),
            ..FitConfig::default()
        };
        let result = fit_importance_em(&start, &population, &policy, &config).unwrap();
        eprintln!(
            "{}: importance EM seed {seed} {:.1} s",
            family.key(),
            started.elapsed().as_secs_f64()
        );
        let mut row = compare(&chart(&plan_of(family, &result.model)));
        row["method"] = json!("importance-sampling EM");
        row["seed"] = json!(seed);
        row["stop"] = json!(serde_json::to_value(result.stop).unwrap());
        row["failed_subjects"] = json!(result.failures.len());
        row["iterations"] = json!(result.iterations.len());
        // Every draw an iteration evaluated, appended draws included, and the ones that failed.
        row["failed_draws"] = json!(result
            .iterations
            .iter()
            .map(|iteration| iteration.failed_draws)
            .sum::<usize>());
        row["draws_evaluated"] = json!(result.draws_evaluated);
        row["final_evaluation_failed_draws"] = json!(result.final_evaluation.failed_draws);
        row["first_failed_draw"] = json!(result
            .final_evaluation
            .subjects
            .iter()
            .find_map(|s| s.estimate.first_failure.clone()));
        fits.push(row);
    }
    // The control: the censored records left out.
    if family == Family::Censored {
        let dropped = without_censored(&population);
        let saem = fit_saem(&start, &dropped, &policy, &saem_config(saem_rules(1))).unwrap();
        let mut row = compare(&chart(&plan_of(family, &saem.model)));
        row["method"] = json!("SAEM, censored records left out (control)");
        row["seed"] = json!(1);
        row["stop"] = json!(serde_json::to_value(saem.stop).unwrap());
        row["failed_subjects"] = json!(saem.failures.len());
        fits.push(row);
    }

    // The importance-sampling evaluation at the reference optimum.
    let at_optimum = record_families::plan(
        family,
        record_families::Values::from_chart(family, &fit.chart),
    );
    let mut importance = Vec::new();
    for seed in IMPORTANCE_SEEDS {
        let config = FitConfig {
            population_objective: PopulationObjective::ImportanceSamplingContinuous,
            importance_sampling: Some(ImportanceSamplingPolicy {
                seed,
                draws: 2000,
                ..ImportanceSamplingPolicy::default()
            }),
            ..FitConfig::default()
        };
        let result =
            evaluate_importance_sampling(&at_optimum, &population, &policy, &config).unwrap();
        importance.push(json!({
            "seed": seed,
            "draws": result.draws_per_subject,
            "objective": result.objective,
            "standard_error": result.standard_error,
            "minus_exact": result.objective - fit.objective,
            "in_standard_errors": (result.objective - fit.objective) / result.standard_error,
            "laplace_minus_exact": result.laplace_objective - fit.objective,
            "smallest_effective_sample_size": result.smallest_effective_sample_size,
            "failed_draws": result.failed_draws,
            "first_failure": result.subjects.iter().find_map(|s| s.estimate.first_failure.clone()),
            "unqualified": result.unqualified,
            "qualified": result.qualified,
        }));
    }

    // The Louis information at the truth against the exact observed information there.
    let truth = record_families::plan(family, family.truth());
    let design = MuDesign::new(
        &truth,
        population
            .subjects
            .iter()
            .map(mantra_engine::covariates::resolve_subject_covariates)
            .collect(),
    );
    let centering = latent_centering(&truth, &design).unwrap();
    let request = LouisRequest {
        seed: 1,
        chains: 8,
        burn_in_sweeps: 200,
        draws: 1000,
        ..LouisRequest::default()
    };
    let louis = complete_data_louis_information(&truth, &population, &policy, &centering, &request)
        .unwrap();
    assert_eq!(louis.information.parameters, names);
    let exact = observed_information(family, &reference, &family.truth().chart());
    let louis_rows: Vec<Value> = (0..names.len())
        .map(|k| {
            let value = louis.information.values[k][k];
            let error = louis.standard_error[k][k];
            json!({"parameter": names[k], "exact": exact[k][k], "louis": value,
                   "standard_error": error, "in_standard_errors": (value - exact[k][k]) / error})
        })
        .collect();
    let mut worst_scaled: f64 = 0.0;
    let mut worst_z: f64 = 0.0;
    for a in 0..names.len() {
        for b in 0..names.len() {
            let scale = (exact[a][a] * exact[b][b]).sqrt();
            worst_scaled =
                worst_scaled.max((louis.information.values[a][b] - exact[a][b]).abs() / scale);
            worst_z = worst_z.max(
                ((louis.information.values[a][b] - exact[a][b]) / louis.standard_error[a][b]).abs(),
            );
        }
    }

    // The SAEM stage's bytes at several thread counts, on a short schedule.
    let short = SaemPolicy {
        seed: 7,
        burn_in_iterations: 6,
        accumulation_iterations: 6,
        adaptation_iterations: 4,
        ..SaemPolicy::default()
    };
    let one = serde_json::to_vec(
        &fit_saem(
            &start,
            &population,
            &threads(1),
            &saem_config(short.clone()),
        )
        .unwrap(),
    )
    .unwrap();
    let thread_invariance: Vec<Value> = [2usize, 4, 8]
        .iter()
        .map(|&count| {
            let other = serde_json::to_vec(
                &fit_saem(
                    &start,
                    &population,
                    &threads(count),
                    &saem_config(short.clone()),
                )
                .unwrap(),
            )
            .unwrap();
            json!({"threads": count, "identical_to_one_thread": other == one})
        })
        .collect();

    json!({
        "family": family.key(),
        "label": family.name(),
        "subjects": SUBJECTS,
        "records": reference.iter().map(Vec::len).sum::<usize>(),
        "censored_share": censored_share(&reference),
        "parameters": names,
        "truth": family.truth().chart(),
        "start": family.start().chart(),
        "reference": {
            "chart": fit.chart,
            "objective": fit.objective,
            "standard_errors": fit.standard_errors,
        },
        "saem_rules": saem_rules(1),
        "fits": fits,
        "importance": importance,
        "louis": {
            "request": request,
            "diagonal": louis_rows,
            "worst_scaled": worst_scaled,
            "worst_in_standard_errors": worst_z,
            "standard_error_degrees_of_freedom": louis.standard_error_degrees_of_freedom,
            "factorization_status": louis.information.factorization_status,
            "censoring_treatment": louis.information.censoring_treatment,
            "failed_proposals": louis.proposals.iter().map(|k| k.failed).sum::<usize>(),
            "worst_split_r_hat": louis.worst_r_hat.as_ref().map(|r| r.0),
        },
        "thread_invariance": thread_invariance,
    })
}

fn main() {
    let report = json!({
        "schema": "mantra.saem-records-evidence/v1alpha1",
        "issue": 355,
        "families": [family_study(Family::Censored), family_study(Family::Poisson)],
    });
    let dir = root().join("validation/saem/reports");
    std::fs::create_dir_all(&dir).unwrap();
    let mut bytes = serde_json::to_vec_pretty(&report).unwrap();
    bytes.push(b'\n');
    std::fs::write(dir.join("records.json"), bytes).unwrap();
    println!("wrote validation/saem/reports/records.json");
}
