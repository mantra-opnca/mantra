//! Every `generic_ode` solve stops at the engine's step budget, the forward-sensitivity solve as
//! well as the value-only one: a system that needs far more steps than the budget fails as
//! `StepBudgetExceeded` on both, where the sensitivity solve used to run on unbounded. The same
//! system run slowly enough to fit inside the budget solves on both, so the failure is the
//! budget's and nothing else's.
//!
//! The budget is declared (`GenericOdeTolerances::step_budget`, issue #414): a raised one lets the
//! same system finish, a lowered one stops a system the default lets through, on every stepper. So
//! is whether a first-order solve's sensitivities take part in its step-size control
//! (`sensitivity_error_control`): left out, the solve takes the value solve's steps, so its states
//! are the value solve's bit for bit, and its derivatives still agree with differences of values.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{simulate_subject_predictions, simulate_subject_with_sensitivities};
use mantra_model::{
    ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GenericOdeTolerances, ModelPackage, SensitivityErrorControl,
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

fn integrator(tolerances: GenericOdeTolerances) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        tolerances,
        ..GenericOdeSolverPolicy::default()
    }
}

fn budget(steps: usize) -> GenericOdeTolerances {
    GenericOdeTolerances {
        step_budget: steps,
        ..GenericOdeTolerances::default()
    }
}

#[test]
fn the_declared_step_budget_is_the_one_every_solve_stops_at() {
    let population = population();
    let subject = &population.subjects[0];

    // A raised budget lets the system the default stops finish, on both solves.
    let fast = oscillator(250.0);
    let raised = integrator(budget(200_000));
    simulate_subject_predictions(&fast, subject, &[0.0; 3], raised).unwrap();
    simulate_subject_with_sensitivities(&fast, subject, &[0.0; 3], raised).unwrap();

    // A lowered one stops the system the default lets through, on every stepper, and says so.
    let slow = oscillator(2.5);
    let lowered = integrator(budget(20));
    let value = simulate_subject_predictions(&slow, subject, &[0.0; 3], lowered).unwrap_err();
    assert!(is_out_of_budget(&value), "{value}");
    assert!(value.to_string().contains("20-step budget"), "{value}");
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Esdirk34,
        GenericOdeSolverMethod::Rodas4,
        GenericOdeSolverMethod::Rodas4Jet,
    ] {
        let policy = GenericOdeSolverPolicy {
            value_only: method,
            first_order: method,
            ..lowered
        };
        let value = simulate_subject_predictions(&slow, subject, &[0.0; 3], policy).unwrap_err();
        let sensitivity =
            simulate_subject_with_sensitivities(&slow, subject, &[0.0; 3], policy).unwrap_err();
        for error in [value, sensitivity] {
            assert!(is_out_of_budget(&error), "{method:?}: {error}");
            assert!(
                error.to_string().contains("20-step budget"),
                "{method:?}: {error}"
            );
        }
    }
}

#[test]
fn sensitivities_left_out_of_step_control_ride_the_value_solve_s_steps() {
    let population = population();
    let subject = &population.subjects[0];
    let plan = oscillator(2.5);
    let w = plan
        .fixed_parameter_ids
        .iter()
        .position(|id| id.0 == "W")
        .unwrap();
    let with = |control| {
        integrator(GenericOdeTolerances {
            sensitivity_error_control: control,
            ..GenericOdeTolerances::default()
        })
    };
    let included = with(SensitivityErrorControl::Included);
    let excluded = with(SensitivityErrorControl::Excluded);
    // The fewest steps each solve needs, read off the declared budget it stops at.
    let fewest = |solve: &dyn Fn(GenericOdeSolverPolicy) -> bool,
                  policy: GenericOdeSolverPolicy| {
        let (mut low, mut high) = (1, 5_000);
        while low < high {
            let middle = (low + high) / 2;
            let mut at = policy;
            at.tolerances.step_budget = middle;
            if solve(at) {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        low
    };
    let value = |policy| simulate_subject_predictions(&plan, subject, &[0.0; 3], policy).is_ok();
    let first =
        |policy| simulate_subject_with_sensitivities(&plan, subject, &[0.0; 3], policy).is_ok();
    let (value_steps, counted_steps, left_out_steps) = (
        fewest(&value, excluded),
        fewest(&first, included),
        fewest(&first, excluded),
    );
    // Counted in the error test, the sensitivities ask for more steps than the state does (1333
    // against 1120 here); left out, the solve takes no more than the value solve's (1058).
    assert!(
        left_out_steps < counted_steps && left_out_steps <= value_steps,
        "value {value_steps}, counted {counted_steps}, left out {left_out_steps}"
    );
    let left_out =
        simulate_subject_with_sensitivities(&plan, subject, &[0.0; 3], excluded).unwrap();

    // The derivatives carried along the state's steps are still derivatives: against the closed
    // form, `Central = -100 sin(W t)` from the fixture's 100 mg dose at zero, so
    // `d Central / d log W = -100 W t cos(W t)`. Left out of the error test they are about twice
    // as far from it as counted (at most 8.5e-6 against 4.3e-6 of the value here), and no further.
    let w_value = 2.5;
    for row in &left_out {
        let t = row.prediction.time;
        let exact = -100.0 * w_value * t * mantra_types::math::cos(w_value * t);
        let error = (row.fixed_log_derivatives[w] - exact).abs() / (1.0 + exact.abs());
        assert!(
            error < 2e-5,
            "t = {t}: {} against {exact}",
            row.fixed_log_derivatives[w]
        );
    }
}
