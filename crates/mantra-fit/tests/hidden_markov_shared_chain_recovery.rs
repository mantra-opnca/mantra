//! Issue #386: a chain shared by FEV1 and a patient-reported outcome, with their correlation within
//! each state, is recovered by the default optimizer on `LaplaceContinuous`, and the same chain with
//! independent emissions fits the same data decisively worse. The full study, five data sets, is
//! `just hidden-markov-shared-chain-evidence` (`validation/hidden_markov_likelihoods/README.md`).

#[path = "support/shared_chain.rs"]
mod shared_chain;

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{MarginalApproximation, RuntimePolicy};
use shared_chain::*;

const SUBJECTS: usize = 120;

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn a_shared_chain_and_its_correlations_are_recovered_and_independence_is_rejected() {
    let truth = plan(true);
    let population = simulated(&truth, SUBJECTS, 1);
    let policy = RuntimePolicy::default();
    let config = FitConfig {
        max_iterations: 120,
        ..FitConfig::default()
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
    assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
    let at_truth = mantra_engine::evaluate_population_with_approximation(
        &truth,
        &population,
        &policy,
        MarginalApproximation::LaplaceContinuous,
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
    for (id, tolerance) in CRITERIA {
        let fitted = estimate(&fit.model, id);
        assert!(
            (fitted - value(id)).abs() < tolerance,
            "{id}: {fitted} against {} (criterion ±{tolerance})",
            value(id)
        );
    }
    let control = fit_with_optimizer(
        OptimizerKind::Rtr,
        &perturbed(&plan(false)),
        &population,
        &policy,
        &config,
    )
    .unwrap();
    assert!(
        control.objective > fit.objective + 10.0,
        "independent emissions {} against the correlated chain's {}",
        control.objective,
        fit.objective
    );
}
