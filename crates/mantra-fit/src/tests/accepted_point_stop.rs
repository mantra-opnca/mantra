//! Issue #270: a line-search optimizer that cannot compute the derivatives it continues from, at a
//! point its search has just accepted, keeps the step and ends the fit there. The fit is not
//! converged and its report says why. At the start point the same failure is the caller's error.

use super::support::*;
use crate::trust_region::refresh_fault::{self, Stage};
use crate::*;
use mantra_model::RuntimePolicy;

const LINE_SEARCH: [OptimizerKind; 6] = [
    OptimizerKind::NaturalGradient,
    OptimizerKind::Fisher,
    OptimizerKind::Euclidean,
    OptimizerKind::Bfgs,
    OptimizerKind::Lbfgs,
    OptimizerKind::Rbfgs,
];

fn fit(optimizer: OptimizerKind) -> mantra_types::Result<FitResult> {
    fit_with_optimizer(
        optimizer,
        &perturbed_initial_model(),
        &truth_population(),
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: 60,
            ..FitConfig::default()
        },
    )
}

fn says_it_stopped(result: &FitResult) -> bool {
    result.boundary_diagnostics.iter().any(|line| {
        line.contains("stopped at the last point it accepted")
            && line.contains("injected refresh fault")
    })
}

/// What a fit that stopped after its first step must be: one trace entry with a step in it, the
/// objective the undisturbed fit had after that step, not converged, and a report that says so.
fn ended_after_its_first_step(stopped: &FitResult, clean: &FitResult, optimizer: OptimizerKind) {
    assert!(
        !refresh_fault::armed(),
        "{optimizer:?}: the fault was not met"
    );
    assert!(!stopped.converged, "{optimizer:?}");
    assert_eq!(stopped.iterations.len(), 1, "{optimizer:?}");
    assert!(stopped.iterations[0].step > 0.0, "{optimizer:?}");
    let after_first_step = clean.iterations[1].objective;
    assert!(after_first_step < clean.iterations[0].objective);
    assert!(
        (stopped.objective - after_first_step).abs() < 1e-8,
        "{optimizer:?}: {} against {after_first_step}",
        stopped.objective
    );
    assert!(
        says_it_stopped(stopped),
        "{optimizer:?}: {:?}",
        stopped.boundary_diagnostics
    );
}

#[test]
fn a_line_search_fit_ends_at_the_point_it_accepted_when_its_gradient_fails_there() {
    for optimizer in LINE_SEARCH {
        let clean = fit(optimizer).unwrap();
        assert!(
            clean.iterations.len() > 2 && !says_it_stopped(&clean),
            "{optimizer:?}"
        );

        // The gradient at the start point passes; the one at the first accepted point fails.
        refresh_fault::arm_after(Stage::Derivatives, 1);
        let stopped = fit(optimizer).unwrap();
        ended_after_its_first_step(&stopped, &clean, optimizer);

        // At the start point there is no accepted point to end at.
        refresh_fault::arm(Stage::Derivatives);
        let error = fit(optimizer).unwrap_err().to_string();
        assert!(
            error.contains("injected refresh fault"),
            "{optimizer:?}: {error}"
        );
        assert!(!refresh_fault::armed());
    }
}

/// The Riemannian quasi-Newton fit also needs the metric at the new point.
#[test]
fn a_riemannian_quasi_newton_fit_ends_at_the_point_it_accepted_when_its_metric_fails_there() {
    let clean = fit(OptimizerKind::Rbfgs).unwrap();
    refresh_fault::arm(Stage::Metric);
    let stopped = fit(OptimizerKind::Rbfgs).unwrap();
    ended_after_its_first_step(&stopped, &clean, OptimizerKind::Rbfgs);
}

/// Issue #502: a step kept without its derivatives is kept only while its point can be evaluated
/// again. Where the closing evaluation fails there too, the fit ends at the point before the
/// step, with both reasons, where it was once lost whole. Fails for a fit that returns the
/// closing evaluation's error, and for one reported at the step's point.
#[test]
fn a_kept_step_whose_point_cannot_be_evaluated_again_is_not_kept() {
    for optimizer in [
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Rbfgs,
    ] {
        let clean = fit(optimizer).unwrap();
        refresh_fault::arm_after(Stage::Derivatives, 1);
        refresh_fault::arm_closing();
        let stopped = fit(optimizer).unwrap();
        assert!(
            !refresh_fault::armed() && !refresh_fault::closing_armed(),
            "{optimizer:?}: a fault was not met"
        );
        assert!(!stopped.converged, "{optimizer:?}");
        assert_eq!(stopped.iterations.len(), 1, "{optimizer:?}");
        // The start's objective to the modes' tolerance (its searches start elsewhere now), not
        // the one after the first step.
        let (start, after) = (clean.iterations[0].objective, clean.iterations[1].objective);
        assert!(after < start - 1e-3, "{optimizer:?}");
        assert!(
            (stopped.objective - start).abs() < 1e-6,
            "{optimizer:?}: {} against {start}",
            stopped.objective
        );
        assert!(
            stopped.boundary_diagnostics.iter().any(|line| {
                line.contains("stopped at the point before the last step it accepted")
                    && line.contains("injected refresh fault")
                    && line.contains("injected closing fault")
            }),
            "{optimizer:?}: {:?}",
            stopped.boundary_diagnostics
        );
        assert!(!says_it_stopped(&stopped), "{optimizer:?}");
    }
}
