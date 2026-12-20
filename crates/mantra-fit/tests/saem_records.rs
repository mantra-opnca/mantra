//! Issue #355: the SAEM stage, importance-sampling EM, the importance-sampling evaluation and the
//! Louis information on records that are not Gaussian observations (left-censored concentrations
//! on an additive normal error, `poisson` counts), each against the exact marginal likelihood by
//! an independent quadrature (`support/record_families.rs`), and the M-step over draws' refusals.
//!
//! The plausible wrong implementation these tests target is a censored record scored by its
//! density at the limit rather than by its tail probability: each comparison also shows that the
//! result is far from what that implementation gives.

#![allow(clippy::needless_range_loop)]

#[path = "support/record_families.rs"]
mod record_families;

use mantra_engine::chain_diagnostics::batch_means_error;
use mantra_engine::conditional_sampler::{
    subject_whitening, ConditionalChain, SweepKey, SweepSettings,
};
use mantra_fit::expectation_maximization::{latent_centering, MuDesign};
use mantra_fit::{
    evaluate_importance_sampling, fit_importance_em, fit_iterative_two_stage, fit_saem, FitConfig,
    ImportanceEmPolicy, ImportanceSamplingPolicy, IterativeTwoStagePolicy, PopulationObjective,
    SaemPolicy,
};
use mantra_information::louis::{complete_data_louis_information, LouisRequest};
use mantra_manifolds::CovarianceChart;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_reference::marginal_likelihood::reference_marginal_loglik_1d;
use record_families::{
    data_nll, data_nll_scored, observed_information, population_nll_scored, simulate,
    subject_marginal_nll, subject_posterior_mean, Family, Record, Scoring, Values,
};

const FAMILIES: [Family; 2] = [Family::Censored, Family::Poisson];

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

#[test]
fn the_reference_rules_agree_and_read_the_production_chart() {
    for family in FAMILIES {
        let (_, reference) = simulate(family, 12, 355);
        let truth = family.truth();
        for records in &reference {
            // The fixed Simpson rule against the windowed oracle of `marginal_likelihood.rs`.
            let fixed = subject_marginal_nll(family, &truth, records);
            let windowed = -reference_marginal_loglik_1d(
                |eta| data_nll(family, &truth, records, eta),
                truth.omega.sqrt(),
                8.0,
                256,
            );
            assert!(
                (fixed - windowed).abs() < 1e-8,
                "{family:?}: {fixed} against {windowed}"
            );
        }
        for values in [family.truth(), family.start()] {
            let plan = record_families::plan(family, values);
            let x = values.chart();
            assert_eq!(chart(&plan).len(), x.len());
            for (a, b) in chart(&plan).iter().zip(&x) {
                assert!((a - b).abs() < 1e-14, "{family:?}: {a} against {b}");
            }
            let back = Values::from_chart(family, &x);
            for (a, b) in back.chart().iter().zip(&x) {
                assert!((a - b).abs() < 1e-14);
            }
        }
    }
    // The censored fixture has a meaningful share of its records below the limit.
    let (_, reference) = simulate(Family::Censored, 60, 355);
    let share = record_families::censored_share(&reference);
    assert!((0.2..0.4).contains(&share), "{share}");
}

#[test]
fn the_production_observation_term_is_each_records_reference_likelihood() {
    // What the sampler's target, the draws' surrogate and the importance weights read.
    for family in FAMILIES {
        let truth = family.truth();
        let plan = record_families::plan(family, truth);
        let (population, reference) = simulate(family, 8, 355);
        for (subject, records) in population.subjects.iter().zip(&reference) {
            for eta in [-0.6, 0.0, 0.8] {
                let production = mantra_engine::observation_nll_at_eta(
                    &plan,
                    subject,
                    &[eta],
                    GenericOdeSolverPolicy::default(),
                )
                .unwrap();
                let exact = data_nll(family, &truth, records, eta);
                assert!(
                    (production - exact).abs() < 1e-9 * exact.abs().max(1.0),
                    "{family:?} {}: {production} against {exact}",
                    subject.subject.0
                );
                if records
                    .iter()
                    .any(|r| matches!(r, Record::BelowLimit { .. }))
                {
                    let wrong =
                        data_nll_scored(family, &truth, records, eta, Scoring::DensityAtLimit);
                    assert!((production - wrong).abs() > 1e-3);
                }
            }
        }
    }
}

#[test]
fn the_conditional_sampler_draws_the_censored_and_count_posteriors() {
    let solver = GenericOdeSolverPolicy::default();
    for family in FAMILIES {
        let truth = family.truth();
        let plan = record_families::plan(family, truth);
        let whitening = subject_whitening(&plan).unwrap();
        let (population, reference) = simulate(family, 60, 355);
        // The subjects with the most censored records (every subject for the counts' first few).
        let mut order: Vec<usize> = (0..reference.len()).collect();
        order.sort_by_key(|&i| {
            std::cmp::Reverse(
                reference[i]
                    .iter()
                    .filter(|r| matches!(r, Record::BelowLimit { .. }))
                    .count(),
            )
        });
        let mut told_apart = false;
        for &i in order.iter().take(3) {
            let subject = &population.subjects[i];
            let mut draws = vec![Vec::new(); 4];
            for (chain_index, series) in draws.iter_mut().enumerate() {
                let mut chain =
                    ConditionalChain::start(&plan, subject, &whitening, vec![0.0], solver).unwrap();
                for iteration in 0..1200 {
                    let settings = SweepSettings {
                        adapt: iteration < 200,
                        ..SweepSettings::default()
                    };
                    let key = SweepKey {
                        seed: 355,
                        run: "saem-records/sampler",
                        iteration,
                        chain: chain_index,
                    };
                    chain.sweep(&plan, subject, &whitening, key, &settings, solver);
                    if iteration >= 200 {
                        series.push(chain.eta(&whitening)[0]);
                    }
                }
                assert_eq!(chain.counts.iter().map(|k| k.failed).sum::<usize>(), 0);
            }
            let mean = draws.iter().flatten().sum::<f64>() / (4.0 * 1000.0);
            let (error, _) = batch_means_error(&draws, 20).unwrap();
            let exact = subject_posterior_mean(family, &truth, &reference[i], Scoring::Exact);
            assert!(
                (mean - exact).abs() < 5.0 * error,
                "{family:?} {}: chain mean {mean} against {exact} (se {error})",
                subject.subject.0
            );
            if family == Family::Censored {
                let wrong =
                    subject_posterior_mean(family, &truth, &reference[i], Scoring::DensityAtLimit);
                told_apart |= (mean - wrong).abs() > 8.0 * error;
            }
        }
        if family == Family::Censored {
            assert!(
                told_apart,
                "the comparison cannot tell the tail from the density"
            );
        }
    }
}

#[test]
fn importance_sampling_estimates_the_exact_marginal_on_censored_and_count_records() {
    for family in FAMILIES {
        let truth = family.truth();
        let plan = record_families::plan(family, truth);
        let (population, reference) = simulate(family, 30, 355);
        let exact = population_nll_scored(family, &reference, &truth.chart(), Scoring::Exact);
        for seed in 1..=3u64 {
            let config = FitConfig {
                population_objective: PopulationObjective::ImportanceSamplingContinuous,
                importance_sampling: Some(ImportanceSamplingPolicy {
                    seed,
                    draws: 2000,
                    ..ImportanceSamplingPolicy::default()
                }),
                ..FitConfig::default()
            };
            let result = evaluate_importance_sampling(
                &plan,
                &population,
                &RuntimePolicy::default(),
                &config,
            )
            .unwrap();
            // A count's rate underflows to zero far in the proposal's tail, where the value pass
            // fails: such a draw is counted, stays in its subject's denominator with no weight,
            // and unqualifies the estimate; nothing else does here.
            let failed: usize = result
                .subjects
                .iter()
                .map(|s| s.estimate.failed_draws)
                .sum();
            assert_eq!(failed, result.failed_draws);
            assert!(result.subjects.iter().all(|s| s.estimate.draws == 2000));
            if family == Family::Censored {
                assert_eq!(result.failed_draws, 0);
            }
            assert_eq!(
                result.qualified,
                result.failed_draws == 0,
                "{:?}",
                result.unqualified
            );
            assert!(result.smallest_effective_sample_size > 1000.0);
            let z = (result.objective - exact) / result.standard_error;
            assert!(
                z.abs() < 4.0,
                "{family:?} seed {seed}: {z} standard errors from the exact"
            );
            if family == Family::Censored {
                let wrong = population_nll_scored(
                    family,
                    &reference,
                    &truth.chart(),
                    Scoring::DensityAtLimit,
                );
                assert!(
                    (result.objective - wrong).abs() > 50.0 * result.standard_error,
                    "the comparison cannot tell the tail from the density"
                );
            }
        }
    }
}

#[test]
fn the_louis_information_is_the_exact_observed_information_on_censored_and_count_records() {
    for family in FAMILIES {
        let truth = family.truth();
        let plan = record_families::plan(family, truth);
        let (population, reference) = simulate(family, 30, 355);
        let design = MuDesign::new(
            &plan,
            population
                .subjects
                .iter()
                .map(mantra_engine::covariates::resolve_subject_covariates)
                .collect(),
        );
        let centering = latent_centering(&plan, &design).unwrap();
        let louis = complete_data_louis_information(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &centering,
            &LouisRequest {
                seed: 355,
                chains: 4,
                burn_in_sweeps: 150,
                draws: 600,
                ..LouisRequest::default()
            },
        )
        .unwrap();
        let exact = observed_information(family, &reference, &truth.chart());
        let n = exact.len();
        assert_eq!(louis.information.values.len(), n);
        for a in 0..n {
            for b in 0..n {
                let scale = (exact[a][a] * exact[b][b]).sqrt();
                let difference = louis.information.values[a][b] - exact[a][b];
                assert!(
                    difference.abs() < 0.15 * scale,
                    "{family:?} [{a}][{b}]: {} against {}",
                    louis.information.values[a][b],
                    exact[a][b]
                );
                // A t with three degrees of freedom: a wide bound on the error's own scale.
                assert!(
                    difference.abs() < 10.0 * louis.standard_error[a][b],
                    "{family:?} [{a}][{b}]: {difference} against a standard error of {}",
                    louis.standard_error[a][b]
                );
            }
        }
        // A count's rate underflows far in a walk's reach, and such a proposal is a failure,
        // counted and named; the censored records give none.
        let failed: usize = louis.proposals.iter().map(|k| k.failed).sum();
        assert_eq!(failed > 0, !louis.failed_proposals.is_empty());
        if family == Family::Censored {
            assert_eq!(failed, 0);
        }
    }
}

fn saem_config(rules: SaemPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(rules),
        ..FitConfig::default()
    }
}

/// A fitted model's chart coordinates.
fn chart_of(family: Family, model: &mantra_model::ScientificModel) -> Vec<f64> {
    let mut document = record_families::package(family, family.start());
    document["scientific_model"] = serde_json::to_value(model).unwrap();
    chart(
        &load_model_package(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap(),
    )
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn saem_and_importance_em_recover_the_exact_estimate_on_censored_and_count_records() {
    for family in FAMILIES {
        let (population, reference) = simulate(family, 60, 355);
        let fit = record_families::reference_fit(family, &reference);
        let start = record_families::plan(family, family.start());
        let rules = SaemPolicy {
            seed: 1,
            chains: 2,
            adaptation_iterations: 30,
            burn_in_iterations: 40,
            accumulation_iterations: 60,
            retained_iterations: 60,
            ..SaemPolicy::default()
        };
        let saem = fit_saem(
            &start,
            &population,
            &RuntimePolicy::default(),
            &saem_config(rules),
        )
        .unwrap();
        let mut models = vec![("SAEM", saem.model)];
        // Importance-sampling EM takes both: on the counts a far-tail draw keeps a positive
        // weight where the rate is below `1e-154`, and the M-step's second-order pass over it is
        // finite (issue #356).
        let importance = fit_importance_em(
            &start,
            &population,
            &RuntimePolicy::default(),
            &FitConfig {
                population_objective: PopulationObjective::ImportanceSamplingEm,
                importance_em: Some(ImportanceEmPolicy::default()),
                ..FitConfig::default()
            },
        )
        .unwrap();
        assert!(
            importance.failures.is_empty(),
            "{family:?}: {:?}",
            importance.failures
        );
        models.push(("importance EM", importance.model));
        for (label, model) in &models {
            let estimate = chart_of(family, model);
            let rms = ((0..estimate.len())
                .map(|k| ((estimate[k] - fit.chart[k]) / fit.standard_errors[k]).powi(2))
                .sum::<f64>()
                / estimate.len() as f64)
                .sqrt();
            assert!(
                rms < 0.35,
                "{family:?} {label}: {rms} standard errors from the exact estimate"
            );
        }
    }
}

/// Issue #440: the iterative two-stage stage on the censored records. Its fixed point is a
/// Gaussian-moment approximation, not the maximum-likelihood estimate, so the test bounds its
/// distance from the exact estimate (by quadrature) rather than asking for it; the bound is the
/// recovery stage's job, a start for a `LaplaceContinuous` stage.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_iterative_two_stage_fixed_point_on_censored_records_lies_near_the_exact_estimate() {
    let family = Family::Censored;
    let (population, reference) = simulate(family, 60, 355);
    let fit = record_families::reference_fit(family, &reference);
    let start = record_families::plan(family, family.start());
    let result = fit_iterative_two_stage(
        &start,
        &population,
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: 200,
            population_objective: PopulationObjective::IterativeTwoStageGaussian,
            iterative_two_stage: Some(IterativeTwoStagePolicy::default()),
            ..FitConfig::default()
        },
    )
    .unwrap();
    let estimate = chart_of(family, &result.model);
    let distances: Vec<f64> = (0..estimate.len())
        .map(|k| (estimate[k] - fit.chart[k]) / fit.standard_errors[k])
        .collect();
    let rms = (distances.iter().map(|d| d * d).sum::<f64>() / distances.len() as f64).sqrt();
    eprintln!(
        "stop {:?}; distances in SE {distances:?}; rms {rms}",
        result.stop
    );
    assert!(rms < 0.5, "{rms} standard errors from the exact estimate");
}

/// A fixture's plan with one record of `population` turned into a censored record: the
/// draw-based M-step's refusal of a censored record on a likelihood it has no evidence for.
fn with_a_censored_count() -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    let family = Family::Poisson;
    let (mut population, _) = simulate(family, 4, 355);
    let record = population.subjects[0]
        .events
        .iter_mut()
        .find(|r| matches!(r.event, mantra_data::EventKind::Observation { .. }))
        .unwrap();
    record.event = mantra_data::EventKind::left_censored(1.0);
    (record_families::plan(family, family.truth()), population)
}

#[test]
fn the_draw_m_step_takes_censored_and_count_records_and_refuses_the_rest_by_name() {
    let short = SaemPolicy {
        burn_in_iterations: 2,
        accumulation_iterations: 2,
        adaptation_iterations: 1,
        ..SaemPolicy::default()
    };
    let importance = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(ImportanceEmPolicy {
            iterations: 1,
            draws: 50,
            ..ImportanceEmPolicy::default()
        }),
        ..FitConfig::default()
    };
    let two_stage = FitConfig {
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        iterative_two_stage: Some(IterativeTwoStagePolicy::default()),
        ..FitConfig::default()
    };
    let policy = RuntimePolicy::default();
    for family in FAMILIES {
        let (population, _) = simulate(family, 10, 355);
        let plan = record_families::plan(family, family.start());
        // SAEM and importance-sampling EM run on both (issue #356 lifted importance-sampling
        // EM's refusal of the counts).
        fit_saem(&plan, &population, &policy, &saem_config(short.clone())).unwrap();
        fit_importance_em(&plan, &population, &policy, &importance).unwrap();
        // The iterative two-stage stage takes the left-censored records (issue #440: its spread
        // term reads their `-ln Phi` curvature) and keeps its refusal of the counts.
        match family {
            Family::Censored => {
                fit_iterative_two_stage(&plan, &population, &policy, &two_stage).unwrap();
            }
            Family::Poisson => {
                let error = fit_iterative_two_stage(&plan, &population, &policy, &two_stage)
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains("the first release covers continuous likelihoods only"),
                    "{error}"
                );
            }
        }
    }
    // A family with no evidence is refused, naming what is not shown.
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let load = |path: &str| {
        load_model_package(&std::fs::read(root.join(path)).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    };
    let events = |path: &str| {
        let document =
            mantra_data::load_event_document(&std::fs::read(root.join(path)).unwrap()).unwrap();
        mantra_data::compile_event_document(&document.document).unwrap()
    };
    let negative_binomial =
        load("validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json");
    let counts =
        events("validation/custom_likelihood/fixtures/one_compartment_poisson.events.json");
    let (censored_count_plan, censored_counts) = with_a_censored_count();
    for (plan, population, needles) in [
        (
            &negative_binomial,
            &counts,
            &["negative_binomial likelihood", "is not shown"][..],
        ),
        (
            &censored_count_plan,
            &censored_counts,
            &["censored record on a poisson likelihood", "censored slot"][..],
        ),
    ] {
        let saem = fit_saem(plan, population, &policy, &saem_config(short.clone()))
            .unwrap_err()
            .to_string();
        let importance_em = fit_importance_em(plan, population, &policy, &importance)
            .unwrap_err()
            .to_string();
        for needle in needles {
            assert!(saem.contains(needle), "{needle}: {saem}");
            assert!(importance_em.contains(needle), "{needle}: {importance_em}");
        }
        assert!(saem.contains("SAEM"), "{saem}");
    }
}
