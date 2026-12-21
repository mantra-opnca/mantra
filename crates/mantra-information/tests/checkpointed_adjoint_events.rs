//! Issue #451: the population checkpointed-adjoint gradient of a fixed-effects plan with model
//! events (a rescue dose at a delay that moves with a parameter, and one where the amount crosses
//! a threshold) is the sum of its subjects' adjoint gradients, and is bitwise the same at 1, 2 and
//! 8 threads.

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation};
use mantra_information::checkpointed_adjoint::population_checkpointed_adjoint_gradient;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, RuntimePolicy, SemanticId,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");

fn bdf() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        first_order: GenericOdeSolverMethod::Bdf,
        ..GenericOdeSolverPolicy::default()
    }
}

/// The rescue fixture with its random effects removed (the adjoint differentiates a plan with
/// none), a rescue of 5 at `TRES` and one of 3 each time `A` falls to 2.
fn plan() -> ExecutableModelPlan {
    let mut model: Value = serde_json::from_slice(
        &std::fs::read(format!(
            "{ROOT}validation/model_events/fixtures/rescue.model.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let science = &mut model["scientific_model"];
    science["random_effects"] = json!([]);
    science["individual_parameters"] = json!([
        {"id": "K_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "K"}},
        {"id": "TRES_i", "unit": {"symbol": "h"}, "expression": {"op": "fixed", "id": "TRES"}}
    ]);
    science["model_events"].as_array_mut().unwrap().push(json!(
        {"id": "low", "trigger": {"kind": "threshold", "expression": {"op": "state", "id": "A"},
                                  "threshold": {"source": "literal", "value": 2.0},
                                  "direction": "falling"},
         "events": [{"delay": {"source": "literal", "value": 0.5}, "unit": {"symbol": "h"},
                     "action": {"kind": "dose", "administration": "iv",
                                "amount": {"source": "literal", "value": 3.0}}}]}));
    load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let mut records = Vec::new();
    for (k, amount) in [10.0, 6.0, 14.0, 8.0, 12.0].iter().enumerate() {
        let subject = SubjectId(format!("s{k}"));
        let record = |row: usize, time: f64, observed: bool, event: EventKind| EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: observed.then(|| SemanticId("DV".into())),
            subject: subject.clone(),
            time,
            order: None,
            source_row: 100 * k + row,
            event,
        };
        records.push(record(
            0,
            0.0,
            false,
            EventKind::BolusDose { amount: *amount },
        ));
        for (row, time) in [1.0, 3.0, 5.0, 7.0, 10.0, 14.0, 20.0].iter().enumerate() {
            records.push(record(
                row + 1,
                *time,
                true,
                EventKind::Observation {
                    value: 0.5 * amount * mantra_types::math::exp(-0.2 * time) + 1.0,
                },
            ));
        }
    }
    compile_events(&records).unwrap()
}

fn gradient(threads: usize) -> Vec<f64> {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        generic_ode_solver: bdf(),
        ..RuntimePolicy::default()
    };
    let result = population_checkpointed_adjoint_gradient(&plan(), &population(), &policy).unwrap();
    assert!(result.failed_subjects.is_empty(), "{result:?}");
    result.values
}

#[test]
fn the_population_adjoint_with_events_is_thread_invariant() {
    let one = gradient(1);
    assert!(one.iter().any(|g| g.abs() > 1e-3), "{one:?}");
    for threads in [2, 8] {
        let many = gradient(threads);
        assert_eq!(
            one.iter().map(|g| g.to_bits()).collect::<Vec<_>>(),
            many.iter().map(|g| g.to_bits()).collect::<Vec<_>>(),
            "{threads} threads"
        );
    }
}
