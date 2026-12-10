//! Issue #385: parameter recovery through the default optimizer for a hidden chain whose
//! transition logit is an expression, `TCB + BETA * TRT + ETA_T`.
//!
//! One data set of 200 subjects (half treated, 26 weekly counts) is simulated from the seizure
//! chain of `support/logit_chain.rs` and fitted by `Rtr` on five-node adaptive Gauss-Hermite
//! quadrature from a start with no treatment effect and the intercept moved off. The fit must
//! converge, reach an objective no higher than the truth's under the same approximation, and
//! recover the two logit coordinates; the control, fitted without the treatment term, is worse by
//! many nats. On `LaplaceContinuous` the same fit stops short of the convergence test next to
//! subjects the audit names (`validation/hidden_markov_likelihoods/README.md`).

#[path = "support/logit_chain.rs"]
mod logit_chain;

use logit_chain::*;
use mantra_engine::evaluate_population_with_approximation;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{MarginalApproximation, RuntimePolicy};
use std::num::NonZeroUsize;

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_default_optimizer_recovers_a_treatment_effect_on_a_transition_logit() {
    let truth = plan(true, true);
    let population = simulated(&truth, 200, 1);
    let quadrature = MarginalApproximation::AdaptiveGaussHermiteContinuous {
        nodes_per_dimension: NonZeroUsize::new(5).unwrap(),
        grid_factor: Default::default(),
        anchor: mantra_model::GridAnchor::default(),
    };
    let config = FitConfig {
        max_iterations: 120,
        marginal_approximation: quadrature,
        ..FitConfig::default()
    };
    // The study's declared conditional-mode tolerance (`hidden_markov_logit_evidence`).
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        ..RuntimePolicy::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Rtr,
        &perturbed(&truth),
        &population,
        &policy,
        &config,
    )
    .unwrap();
    assert!(
        fit.metric.contains("Monte Carlo score outer product"),
        "{}",
        fit.metric
    );
    assert!(fit.converged, "the fit did not converge");
    let at_truth = evaluate_population_with_approximation(
        &truth,
        &population,
        &policy,
        quadrature,
        None,
        None,
    )
    .unwrap()
    .objective_value()
    .unwrap();
    assert!(
        fit.objective <= at_truth,
        "{} above the truth's {at_truth}",
        fit.objective
    );
    for (id, tolerance) in [("TCB", 0.35), ("BETA", 0.5)] {
        let value = TRUTH.iter().find(|(p, _)| *p == id).unwrap().1;
        let got = estimate(&fit.model, id);
        assert!(
            (got - value).abs() < tolerance,
            "{id}: estimated {got}, truth {value}"
        );
    }
    let control = fit_with_optimizer(
        OptimizerKind::Rtr,
        &perturbed(&plan(false, true)),
        &population,
        &policy,
        &config,
    )
    .unwrap();
    assert!(
        control.objective > fit.objective + 5.0,
        "without the treatment term {} vs {}",
        control.objective,
        fit.objective
    );
}
