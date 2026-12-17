//! A mode search answered without a pass (issue #434, `warm_start_converged`): from a mode its own
//! search converged at, under a plan of the same structure and parameter bits, the shortcut
//! answers exactly where the search would stop at its first test, with the search's eta and
//! whitened mode to the bit, and declines everywhere else: other parameter values, another
//! compilation of the same package, a tolerance the earlier gradient does not meet.

use mantra_data::{compile_events, load_event_document};
use mantra_engine::{evaluate_population, evaluate_subject_seeded, warm_start_converged};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

const MODEL: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
const EVENTS: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.events.json");

fn compiled() -> ExecutableModelPlan {
    load_model_package(MODEL)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn a_search_from_a_converged_mode_is_answered_exactly_where_it_stops_at_once() {
    let plan = compiled();
    let events = load_event_document(EVENTS).unwrap().document;
    let population = compile_events(&events.records).unwrap();
    let (fixed, residual) = (plan.fixed_coordinates(), plan.residual_log_coordinates());
    // Two value updates of one plan with the same values: one structure, the same bits.
    let first = plan
        .with_free_population_values(&fixed, &residual, None)
        .unwrap();
    let second = plan
        .with_free_population_values(&fixed, &residual, None)
        .unwrap();
    let mut moved = fixed.clone();
    moved[0] += 1e-3;
    let other_values = plan
        .with_free_population_values(&moved, &residual, None)
        .unwrap();
    let other_structure = compiled();

    let policy = RuntimePolicy::default();
    let evaluation = evaluate_population(&first, &population, &policy).unwrap();
    let tight = RuntimePolicy {
        eta_tolerance: 1e-300,
        ..RuntimePolicy::default()
    };
    let mut answered = 0;
    let mut declined_tight = 0;
    for (subject, at) in population.subjects.iter().zip(&evaluation.subjects) {
        let read = at
            .mode_observation_gradient
            .get()
            .expect("a converged search keeps what it read at its mode");
        for (policy, tight_policy) in [(&policy, false), (&tight, true)] {
            let search = evaluate_subject_seeded(&second, subject, policy, Some(&at.eta)).unwrap();
            let stops_at_once =
                search.converged && !search.stopped_at_noise_floor && search.iterations == 1;
            match warm_start_converged(&second, policy, &at.eta, read) {
                Some((eta, whitened)) => {
                    assert!(
                        stops_at_once,
                        "{}: answered a search that moves",
                        subject.subject.0
                    );
                    assert_eq!(bits(&eta), bits(&search.eta));
                    assert_eq!(
                        whitened.as_deref().map(bits),
                        search.eta_whitened.as_deref().map(bits)
                    );
                    answered += 1;
                }
                None => {
                    assert!(
                        !stops_at_once,
                        "{}: declined a search that stops at its first test",
                        subject.subject.0
                    );
                    declined_tight += usize::from(tight_policy);
                }
            }
        }
        assert!(warm_start_converged(&other_values, &policy, &at.eta, read).is_none());
        assert!(warm_start_converged(&other_structure, &policy, &at.eta, read).is_none());
    }
    assert_eq!(answered, population.subjects.len());
    assert_eq!(declined_tight, population.subjects.len());
}
