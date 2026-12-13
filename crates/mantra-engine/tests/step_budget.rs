//! Every `generic_ode` solve stops at the engine's step budget, the forward-sensitivity solve as
//! well as the value-only one: a system that needs far more steps than the budget fails as
//! `StepBudgetExceeded` on both, where the sensitivity solve used to run on unbounded. The same
//! system run slowly enough to fit inside the budget solves on both, so the failure is the
//! budget's and nothing else's.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{simulate_subject_predictions, simulate_subject_with_sensitivities};
use mantra_model::{
    ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverPolicy, ModelPackage,
};
use mantra_types::{MantraError, OdeSolverFailureKind};
use serde_json::{json, Value};

fn population() -> SegmentedPopulation {
    let document = load_event_document(include_bytes!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap()
    .document;
    compile_event_document(&document).unwrap()
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

/// The fixture's dose and records on an undamped oscillator at angular frequency `W` per hour:
/// every period costs an implicit stepper tens of steps, so `W` sets how many the solve needs.
fn oscillator(frequency: f64) -> ExecutableModelPlan {
    let mut package: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let model = &mut package["scientific_model"];
    let w = json!({"op": "fixed", "id": "W"});
    model["components"] = json!([{
        "kind": "generic_ode",
        "id": "PK",
        "compartments": ["Depot", "Central"],
        "derivatives": [
            {"op": "multiply", "args": [w, state("Central")]},
            {"op": "negate", "arg": {"op": "multiply", "args": [w, state("Depot")]}}
        ],
        "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}}
    }]);
    model["parameters"].as_array_mut().unwrap().push(json!({
        "id": "W", "value": frequency, "unit": {"symbol": "1/h"}, "domain": "positive",
        "role": "structural"
    }));
    model["endpoints"][0]["prediction"] = json!({"compartment": {"id": "Central"}});
    let package: ModelPackage = serde_json::from_value(package).unwrap();
    package.compile().unwrap()
}

fn is_out_of_budget(error: &MantraError) -> bool {
    matches!(
        error,
        MantraError::OdeSolverFailure {
            kind: OdeSolverFailureKind::StepBudgetExceeded,
            ..
        }
    )
}

#[test]
fn a_sensitivity_solve_stops_at_the_step_budget_as_a_value_solve_does() {
    let population = population();
    let subject = &population.subjects[0];
    // The oscillator is affine in its state, so the integrator is asked for by name: the matrix
    // exponential takes no steps.
    let policy = GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    };

    // About ten periods over the fixture's day: inside the budget on both solves.
    let slow = oscillator(2.5);
    simulate_subject_predictions(&slow, subject, &[0.0; 3], policy).unwrap();
    simulate_subject_with_sensitivities(&slow, subject, &[0.0; 3], policy).unwrap();

    // About a thousand periods: past the budget, which both solves meet by name.
    let fast = oscillator(250.0);
    let value = simulate_subject_predictions(&fast, subject, &[0.0; 3], policy).unwrap_err();
    assert!(is_out_of_budget(&value), "{value}");
    let sensitivity =
        simulate_subject_with_sensitivities(&fast, subject, &[0.0; 3], policy).unwrap_err();
    assert!(is_out_of_budget(&sensitivity), "{sensitivity}");
}
