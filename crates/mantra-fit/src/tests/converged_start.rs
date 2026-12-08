//! A start that already meets the gradient test is a finished fit: every optimizer reports it
//! converged after one trace entry that takes no step, and returns the model it was given.

use super::support::*;
use crate::*;
use mantra_model::RuntimePolicy;

#[test]
fn every_optimizer_reports_a_start_that_meets_the_gradient_test_without_moving() {
    let initial = perturbed_initial_model();
    let population = truth_population();
    for optimizer in OptimizerKind::ALL {
        // The first-order recovery step optimizes another objective and returns a stage
        // result, not a marginal fit (issue #305; `tests/first_order_recovery.rs`).
        if !optimizer.fits_marginal_objective() {
            continue;
        }
        // A penalized fit needs coefficients to penalize (issue #368): `tests/group_lasso_catalog.rs`.
        if optimizer.is_penalized() {
            continue;
        }
        // A population search takes no step and has no trace entry to stop on: what it reports
        // at a start is `tests/global_search_fit.rs`'s.
        if optimizer.is_population_search() {
            continue;
        }
        let name = optimizer.spec().name;
        let result = fit_with_optimizer(
            optimizer,
            &initial,
            &population,
            &RuntimePolicy::default(),
            &FitConfig {
                max_iterations: 5,
                gradient_tolerance: 1e300,
                ..FitConfig::default()
            },
        )
        .unwrap();
        assert!(result.converged, "{name}");
        assert_eq!(result.iterations.len(), 1, "{name}");
        let entry = &result.iterations[0];
        assert_eq!(entry.iteration, 0, "{name}");
        assert_eq!(entry.step, 0.0, "{name}");
        assert!(
            (entry.objective - result.objective).abs() <= 1e-12 * result.objective.abs(),
            "{name}: {} vs {}",
            entry.objective,
            result.objective
        );
        assert_eq!(result.model, initial.model, "{name}: the fit moved");
        // The trust-region families say why the loop ended in the entry itself.
        if matches!(
            optimizer.spec().family,
            OptimizerFamily::TrustRegion | OptimizerFamily::JointTrustRegion
        ) {
            assert_eq!(
                entry.rejection_reason,
                Some(IterationRejectionReason::AlreadyConverged),
                "{name}"
            );
        }
    }
}
