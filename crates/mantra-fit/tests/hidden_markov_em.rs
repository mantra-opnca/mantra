//! Issue #404: the M-step over draws (SAEM, importance-sampling EM) and the importance-sampling
//! evaluation on a hidden chain. A chain's forward-algorithm marginal is a subject-level term,
//! not a sum of record terms; every one of these readers takes the subject's whole observation
//! term, and the evaluation is held here to an independent quadrature of the exact marginal. The
//! stages' recovery on a chain is part of issue #308.

#[path = "support/logit_chain.rs"]
mod logit_chain;

use mantra_data::SubjectEvents;
use mantra_engine::{observation_nll_for_plan, simulate_subject};
use mantra_fit::{
    evaluate_importance_sampling, fit_importance_em, fit_iterative_two_stage, fit_saem, FitConfig,
    ImportanceEmPolicy, ImportanceSamplingPolicy, IterativeTwoStagePolicy, PopulationObjective,
    SaemPolicy,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::math::{ln, log_sum_exp};

/// The quadrature's box in prior SDs and its step, in the prior-whitened coordinates. The
/// logit chain's conditionals are broad: the trapezoid rule's error at this step is far below
/// the estimate's standard error.
const BOUND: f64 = 7.2;
const STEP: f64 = 0.4;

/// `-ln ∫ p(y | L w) N(w; 0, I) dw` by the trapezoid rule on a square grid in `w`: no mode, no
/// proposal, the production observation term as the integrand.
fn quadrature(plan: &ExecutableModelPlan, subject: &SubjectEvents, policy: &RuntimePolicy) -> f64 {
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)
        .unwrap()
        .unwrap_or_else(|| plan.clone());
    let lower = mantra_model::cholesky(&plan.omega).unwrap();
    assert_eq!(lower.len(), 2);
    let side = (2.0 * BOUND / STEP).round() as usize + 1;
    let at = |k: usize| -BOUND + STEP * k as f64;
    let mut terms = Vec::with_capacity(side * side);
    for i in 0..side {
        for j in 0..side {
            let w = [at(i), at(j)];
            let eta = [lower[0][0] * w[0], lower[1][0] * w[0] + lower[1][1] * w[1]];
            let nll = simulate_subject(&bound, subject, &eta, policy.generic_ode_solver)
                .and_then(|predictions| observation_nll_for_plan(&predictions, &bound))
                .unwrap();
            terms.push(-nll - 0.5 * (w[0] * w[0] + w[1] * w[1]));
        }
    }
    -(log_sum_exp(&terms) + 2.0 * ln(STEP) - ln(2.0 * std::f64::consts::PI))
}

/// Fails under importance weights that are not each subject's whole forward marginal: the
/// estimate is held within four standard errors of the quadrature on three independent streams.
#[test]
fn importance_sampling_estimates_a_hidden_chains_exact_marginal() {
    let truth = logit_chain::plan(true, true);
    let population = logit_chain::simulated(&truth, 4, 404);
    let policy = RuntimePolicy::default();
    let exact: f64 = population
        .subjects
        .iter()
        .map(|subject| quadrature(&truth, subject, &policy))
        .sum();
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
        let result = evaluate_importance_sampling(&truth, &population, &policy, &config).unwrap();
        assert_eq!(result.failed_draws, 0);
        assert!(result.qualified, "{:?}", result.unqualified);
        let z = (result.objective - exact) / result.standard_error;
        assert!(
            z.abs() < 4.0,
            "seed {seed}: {} is {z} standard errors from the quadrature's {exact}",
            result.objective
        );
    }
}

/// SAEM and importance-sampling EM take a hidden chain (issue #404); the iterative two-stage
/// stage keeps its refusal, since its spread term is not derived for one.
#[test]
fn the_draw_m_step_takes_a_hidden_chain() {
    let truth = logit_chain::plan(true, true);
    let population = logit_chain::simulated(&truth, 8, 404);
    let policy = RuntimePolicy::default();
    let saem = FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(SaemPolicy {
            adaptation_iterations: 1,
            burn_in_iterations: 2,
            accumulation_iterations: 2,
            retained_iterations: 2,
            ..SaemPolicy::default()
        }),
        ..FitConfig::default()
    };
    let fit = fit_saem(&truth, &population, &policy, &saem).unwrap();
    assert!(fit.objective.unwrap().is_finite());
    let importance = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(ImportanceEmPolicy {
            iterations: 1,
            draws: 50,
            ..ImportanceEmPolicy::default()
        }),
        ..FitConfig::default()
    };
    let fit = fit_importance_em(&truth, &population, &policy, &importance).unwrap();
    assert!(fit.objective.is_finite());
}

/// One two-stage iteration on a chain (issue #308): the rate's intercept and variance move to the
/// moments of each subject's mode and curvature, found here by search and by differences of the
/// chain's own marginal, which the test above holds to a quadrature.
#[test]
fn a_two_stage_iteration_on_a_chain_takes_its_marginals_modes_and_curvatures() {
    let truth = logit_chain::plan(true, false);
    let population = logit_chain::simulated(&truth, 12, 404);
    let policy = RuntimePolicy {
        eta_tolerance: 1e-8,
        ..RuntimePolicy::default()
    };
    let config = FitConfig {
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        iterative_two_stage: Some(IterativeTwoStagePolicy::default()),
        max_iterations: 1,
        ..FitConfig::default()
    };
    let found = fit_iterative_two_stage(&truth, &population, &policy, &config).unwrap();
    assert!(found.iterations[0].accepted, "{:?}", found.iterations[0]);
    let gaussians: Vec<(f64, f64)> = population
        .subjects
        .iter()
        .map(|subject| {
            let joint = |eta: f64| {
                mantra_engine::observation_nll_at_eta(
                    &truth,
                    subject,
                    &[eta],
                    policy.generic_ode_solver,
                )
                .unwrap()
                    + 0.5 * eta * eta / logit_chain::OMEGA_R0
            };
            let slopes = |x: f64| {
                let h = 2e-3;
                let (low, mid, high) = (joint(x - h), joint(x), joint(x + h));
                ((high - low) / (2.0 * h), (high - 2.0 * mid + low) / (h * h))
            };
            let mut mode = (-20..=20)
                .map(|i| 0.05 * f64::from(i))
                .min_by(|a, b| joint(*a).total_cmp(&joint(*b)))
                .unwrap();
            for _ in 0..8 {
                let (slope, curvature) = slopes(mode);
                mode -= slope / curvature;
            }
            (mode, 1.0 / slopes(mode).1)
        })
        .collect();
    let n = gaussians.len() as f64;
    let mean = gaussians.iter().map(|g| g.0).sum::<f64>() / n;
    let variance = gaussians
        .iter()
        .map(|g| (g.0 - mean) * (g.0 - mean) + g.1)
        .sum::<f64>()
        / n;
    let start = logit_chain::estimate(&truth.model, "R0");
    let moved = mantra_types::math::ln(logit_chain::estimate(&found.model, "R0") / start);
    let omega = found.model.random_effects[0].covariance[0][0];
    assert!((moved - mean).abs() < 1e-3, "{moved} against {mean}");
    assert!(
        (omega / variance - 1.0).abs() < 1e-3,
        "{omega} against {variance}"
    );
}
