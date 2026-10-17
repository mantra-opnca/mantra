//! How the joint simultaneous fit treats the point it is handed: a start that already meets the
//! gradient test is reported as such, and a population with no subjects is refused by name.

use super::support::*;
use crate::*;
use mantra_data::SegmentedPopulation;
use mantra_model::RuntimePolicy;
use mantra_types::MantraError;

fn fit(
    population: &SegmentedPopulation,
    config: FitConfig,
) -> mantra_types::Result<joint_simultaneous::JointSimultaneousResult> {
    joint_simultaneous::fit_joint_simultaneous_experimental(
        &perturbed_initial_model(),
        population,
        &RuntimePolicy::default(),
        &crate::dispatch::joint_simultaneous_production_config(config),
    )
}

/// With a gradient tolerance every start meets, the fit takes no step: it is converged at the
/// start, says so in a trace entry that carries no step and the reason, and leaves the model where
/// it was. With the default tolerance the same start iterates.
#[test]
fn a_start_that_meets_the_gradient_test_is_reported_converged_without_a_step() {
    let population = truth_population();
    let met = fit(
        &population,
        FitConfig {
            max_iterations: 5,
            gradient_tolerance: 1e300,
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert!(met.converged);
    assert_eq!(met.iterations.len(), 1);
    let entry = &met.iterations[0];
    assert_eq!(entry.iteration, 0);
    assert_eq!(entry.step, 0.0);
    assert_eq!(
        entry.rejection_reason,
        Some(IterationRejectionReason::AlreadyConverged)
    );
    assert_eq!(entry.objective, met.merit_value);
    assert_eq!(met.fit.model, perturbed_initial_model().model);

    let iterating = fit(
        &population,
        FitConfig {
            max_iterations: 3,
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert!(iterating.iterations.len() > 1);
    assert!(iterating
        .iterations
        .iter()
        .all(|entry| entry.rejection_reason != Some(IterationRejectionReason::AlreadyConverged)));
}

#[test]
fn a_population_with_no_subjects_is_refused_by_name() {
    let empty = SegmentedPopulation {
        subjects: Vec::new(),
        total_records: 0,
        declarations: Default::default(),
    };
    match fit(&empty, FitConfig::default()) {
        Err(MantraError::Validation(message)) => {
            assert_eq!(message, "the population has no subjects")
        }
        other => panic!("{:?}", other.err()),
    }
}
