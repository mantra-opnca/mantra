//! Issue #308: SAEM and importance-sampling EM on every record family whose refusal said only that
//! recovery was not shown: negative binomial, Bernoulli, exponential waiting times, the library's
//! discrete families, a mixed likelihood and an observed-lag likelihood. Each stage is held to the
//! exact maximum-likelihood estimate of an independent quadrature (`support/draw_families.rs`).

#[path = "support/draw_families.rs"]
mod draw_families;
#[path = "support/record_families.rs"]
mod record_families;

use draw_families::{cases, Case};
use mantra_fit::{
    fit_importance_em, fit_saem, FitConfig, ImportanceEmPolicy, PopulationObjective, SaemPolicy,
};
use mantra_manifolds::CovarianceChart;
use mantra_model::{load_model_package, RuntimePolicy, ScientificModel};

/// The production observation term is each family's definition, up to the constants a built-in
/// kind drops: the difference is the same at every random effect.
#[test]
fn every_familys_observation_term_is_its_definition() {
    for case in cases() {
        let small = Case {
            subjects: 6,
            ..case
        };
        let truth = small.truth();
        let plan = small.plan(&truth);
        let (population, reference) = small.simulate(308);
        for (subject, values) in population.subjects.iter().zip(&reference) {
            let gap = |eta: f64| {
                mantra_engine::observation_nll_at_eta(
                    &plan,
                    subject,
                    &[eta],
                    RuntimePolicy::default().generic_ode_solver,
                )
                .unwrap()
                    - small.data_nll(&truth, values, eta)
            };
            let constant = gap(0.0);
            for eta in [-1.3, -0.4, 0.7, 1.6] {
                let scale = small.data_nll(&truth, values, eta).abs().max(1.0);
                assert!(
                    (gap(eta) - constant).abs() < 1e-9 * scale,
                    "{} at {eta}: {} against {constant}",
                    small.key,
                    gap(eta)
                );
            }
        }
    }
}

fn estimate(case: &Case, model: &ScientificModel) -> Vec<f64> {
    let mut document = case.package(&case.start());
    document["scientific_model"] = serde_json::to_value(model).unwrap();
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut chart = plan.free_fixed_coordinates();
    chart.extend(plan.free_residual_log_coordinates());
    chart.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    chart
}

/// SAEM's and importance EM's estimates on `key`'s data against the exact marginal's maximum, in
/// its standard errors.
fn recovers_the_exact_estimate(key: &str) {
    let policy = RuntimePolicy::default();
    let case = cases().into_iter().find(|c| c.key == key).unwrap();
    let (population, reference) = case.simulate(308);
    let exact = case.reference_fit(&reference);
    let start = case.plan(&case.start());
    let check = |stage: &str, model: &ScientificModel, seconds: f64| {
        let distances: Vec<f64> = estimate(&case, model)
            .iter()
            .zip(&exact.chart)
            .zip(&exact.standard_errors)
            .map(|((x, e), se)| (x - e) / se)
            .collect();
        let rms = (distances.iter().map(|d| d * d).sum::<f64>() / distances.len() as f64).sqrt();
        println!(
            "{key} {stage}: rms {rms:.3} of {distances:.3?} in {seconds:.0} s; exact {:.3?} se {:.3?}",
            exact.chart, exact.standard_errors
        );
        rms < 0.35
    };
    let began = std::time::Instant::now();
    let saem = fit_saem(
        &start,
        &population,
        &policy,
        &FitConfig {
            population_objective: PopulationObjective::StochasticApproximationEm,
            saem: Some(SaemPolicy {
                seed: 1,
                chains: 2,
                adaptation_iterations: 30,
                burn_in_iterations: 60,
                accumulation_iterations: 80,
                retained_iterations: 80,
                ..SaemPolicy::default()
            }),
            ..FitConfig::default()
        },
    )
    .unwrap();
    let by_saem = check("SAEM", &saem.model, began.elapsed().as_secs_f64());
    let began = std::time::Instant::now();
    let importance = fit_importance_em(
        &start,
        &population,
        &policy,
        &FitConfig {
            population_objective: PopulationObjective::ImportanceSamplingEm,
            importance_em: Some(ImportanceEmPolicy::default()),
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert!(importance.failures.is_empty());
    let by_importance = check(
        "importance EM",
        &importance.model,
        began.elapsed().as_secs_f64(),
    );
    assert!(by_saem && by_importance, "see the distances above");
}

/// One test per lifted family, so that a slow or missed one is named.
macro_rules! recoveries {
    ($($family:ident),* $(,)?) => {
        mod recovery {
            $(
                #[test]
                #[ignore = "heavy: run with just check-heavy"]
                fn $family() {
                    super::recovers_the_exact_estimate(stringify!($family));
                }
            )*
        }

        #[test]
        fn every_lifted_family_has_a_recovery() {
            let tested = [$(stringify!($family)),*];
            assert_eq!(cases().iter().map(|c| c.key).collect::<Vec<_>>(), tested);
        }
    };
}

recoveries!(
    negative_binomial,
    bernoulli_logit,
    exponential_tte,
    neg_binomial_2,
    binomial,
    bernoulli,
    beta_binomial,
    geometric,
    shifted_binomial,
    ordered_logistic,
    zero_inflated_poisson,
    censored_normal,
    binary_markov,
);
