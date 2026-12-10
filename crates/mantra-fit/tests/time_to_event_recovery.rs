//! Issue #387: parameter recovery through the default optimizer for a `time_to_event` endpoint
//! whose hazard is driven by the trajectory.
//!
//! The truth is a bolus into one compartment eliminating at `K exp(ETA_K)`, observed in its amount
//! with a proportional error, and a hazard affine in the amount, `h = H0 + B A`, declared once as
//! the endpoint's prediction. Three data sets of 300 subjects are simulated from it: each subject's
//! event time is drawn by inverting its cumulative hazard along its own solve and censored at the
//! end of follow-up (the subject's `FU` covariate). The default `Rtr` fits each from a start moved off the
//! truth, on the Monte Carlo score metric, whose replicates draw event times in turn. The control
//! fits the first data set with the hazard held constant (`B` at zero): its objective is worse by
//! many nats, so the trajectory carried information the fit used.

#[path = "support/trajectory_hazard.rs"]
mod trajectory_hazard;

use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::RuntimePolicy;
use trajectory_hazard::*;

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_default_optimizer_recovers_a_trajectory_driven_hazard_and_a_constant_hazard_does_not() {
    let truth = plan(true);
    let config = FitConfig {
        max_iterations: 80,
        ..FitConfig::default()
    };
    let policy = RuntimePolicy::default();
    let mut first = None;
    for seed in [1, 2, 3] {
        let population = simulated(&truth, 300, seed);
        let events = population
            .subjects
            .iter()
            .flat_map(|s| &s.events)
            .filter(|r| {
                r.endpoint.as_ref().is_some_and(|e| e.0 == "EVENT")
                    && matches!(r.event, mantra_data::EventKind::Observation { .. })
            })
            .count();
        assert!(events > 150 && events < 290, "seed {seed}: {events} events");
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
        assert!(fit.converged, "seed {seed}: the fit did not converge");
        let at_truth = mantra_engine::evaluate_population(&truth, &population, &policy)
            .unwrap()
            .objective_value()
            .unwrap();
        assert!(
            fit.objective <= at_truth,
            "seed {seed}: {} above the truth's {at_truth}",
            fit.objective
        );
        for (id, value) in TRUTH {
            let got = estimate(&fit.model, id);
            let tolerance = if id == "B" || id == "H0" { 0.25 } else { 0.1 };
            assert!(
                (got / value - 1.0).abs() < tolerance,
                "seed {seed}, {id}: estimated {got}, truth {value}"
            );
        }
        if first.is_none() {
            first = Some((population, fit.objective));
        }
    }
    let (population, objective) = first.unwrap();
    let control = fit_with_optimizer(
        OptimizerKind::Rtr,
        &perturbed(&plan(false)),
        &population,
        &policy,
        &config,
    )
    .unwrap();
    assert!(
        control.objective > objective + 5.0,
        "constant hazard {} vs trajectory-driven {objective}",
        control.objective
    );
}
