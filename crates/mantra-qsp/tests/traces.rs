//! `mantra qsp simulate --states --fluxes` (issue #329, slice 3; `docs/qsp.md`, "Trajectories"):
//! each declared reaction's flux held to its own rate law at the traced states, the conserved
//! totals of `fixtures/reactions/binding.model.json` (`L + R <-> C`) flat and moved by a dose by
//! exactly its amount, the traced complex equal to the endpoint, an output at a dose's time read
//! before the dose, the flux refused for a model that declares no reaction, and each trace's unit
//! from the declared state units.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::trajectories::{simulate, simulate_with, QuantityTrajectory, TraceSelection};
use serde_json::{json, Value};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);

fn package_from(value: &Value) -> ModelPackage {
    load_model_package(&serde_json::to_vec(value).unwrap())
        .unwrap()
        .package
}

fn fixture() -> Value {
    serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap()
}

fn parameter(package: &ModelPackage, id: &str) -> f64 {
    package
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

const DOSE: f64 = 3.0;
const DOSE_TIME: f64 = 1.0;

/// One experiment from the declared initial state, a dose of ligand at `DOSE_TIME`, outputs
/// before, at and after it.
fn protocol() -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-traces",
        "context_of_use": {
            "question": "How does a ligand dose move the bound complex?",
            "intended_outputs": ["complex concentration", "states", "binding flux"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{
            "id": "dosed",
            "condition": "baseline",
            "split": "calibration",
            "initial_state": {"policy": "declared"},
            "interventions": [{"time": DOSE_TIME, "order": 1, "action":
                {"kind": "dose", "administration": "iv", "amount": DOSE}}],
            "outputs": [{"endpoint": "COMPLEX", "times": [0.0, 0.25, 0.5, DOSE_TIME, 2.0, 4.0]}]
        }]
    }))
    .unwrap()
}

fn quantity<'a>(set: &'a [QuantityTrajectory], id: &str) -> &'a QuantityTrajectory {
    set.iter().find(|q| q.id == id).unwrap()
}

fn tight() -> RuntimePolicy {
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.tolerances.rtol = 1e-11;
    policy.generic_ode_solver.tolerances.atol = 1e-13;
    policy
}

#[test]
fn each_flux_is_its_reaction_s_rate_law_at_the_traced_states_and_the_totals_are_conserved() {
    let package = package_from(&fixture());
    let traces = TraceSelection {
        states: true,
        fluxes: true,
    };
    let trajectories = simulate_with(&package, &protocol(), Some(9), traces, &tight()).unwrap();
    let experiment = &trajectories.experiments[0];
    assert_eq!(experiment.trace_failure, None);
    let names: Vec<&str> = experiment.states.iter().map(|q| q.id.as_str()).collect();
    assert_eq!(names, ["L", "R", "C"]);
    assert_eq!(experiment.fluxes.len(), 1);
    let (l, r, c) = (
        quantity(&experiment.states, "L"),
        quantity(&experiment.states, "R"),
        quantity(&experiment.states, "C"),
    );
    let flux = quantity(&experiment.fluxes, "binding");
    // Each distinct time once: six declared and nine on the grid from 0 to 4 (0, 0.5, 1, 2 and 4
    // shared), in time order.
    assert_eq!(l.times, [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]);
    assert_eq!(flux.times, l.times);
    // A state's declared unit, and a flux's: its states' one unit per the protocol's time unit.
    assert_eq!(l.unit.as_deref(), Some("nmol"));
    assert_eq!(flux.unit.as_deref(), Some("nmol/h"));

    let (kon, koff, v) = (
        parameter(&package, "KON"),
        parameter(&package, "KOFF"),
        parameter(&package, "V"),
    );
    let (l0, r0) = (parameter(&package, "L0") * v, parameter(&package, "R0") * v);
    for i in 0..l.times.len() {
        // The concentration-basis mass-action flux in amount per time, from the traced amounts.
        let law = kon * l.values[i] * r.values[i] / v - koff * c.values[i];
        assert!(
            (flux.values[i] - law).abs() <= 1e-12 * law.abs().max(1.0),
            "flux at {}: {} against {law}",
            l.times[i],
            flux.values[i]
        );
        // R + C never moves; L + C moves by the dose, which an output at its time reads before.
        let dosed = if l.times[i] > DOSE_TIME { DOSE } else { 0.0 };
        assert!(
            (r.values[i] + c.values[i] - r0).abs() <= 1e-9,
            "R + C at {}",
            l.times[i]
        );
        assert!(
            (l.values[i] + c.values[i] - l0 - dosed).abs() <= 1e-9,
            "L + C at {}",
            l.times[i]
        );
    }
    // Binding runs forward from an empty complex.
    assert!(flux.values[0] > 0.0);
    assert_eq!(c.values[0], 0.0);

    // The traced complex is the endpoint's prediction, C / V, at every output time.
    let endpoint = &experiment.endpoints[0];
    for (time, value) in endpoint.times.iter().zip(&endpoint.values) {
        let i = c.times.iter().position(|t| t == time).unwrap();
        assert!(
            (c.values[i] / v - value).abs() <= 1e-9 * value.abs().max(1e-3),
            "C / V at {time}: {} against {value}",
            c.values[i] / v
        );
    }
}

#[test]
fn traces_leave_the_endpoints_unchanged_and_are_absent_unless_asked_for() {
    let package = package_from(&fixture());
    let plain = simulate(&package, &protocol(), Some(5), &RuntimePolicy::default()).unwrap();
    assert!(plain.experiments[0].states.is_empty());
    let traced = simulate_with(
        &package,
        &protocol(),
        Some(5),
        TraceSelection {
            states: true,
            fluxes: false,
        },
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(
        traced.experiments[0].endpoints,
        plain.experiments[0].endpoints
    );
    assert!(traced.experiments[0].fluxes.is_empty());
    assert_eq!(traced.experiments[0].states.len(), 3);
    let json = serde_json::to_value(&plain).unwrap();
    assert!(json["experiments"][0].get("states").is_none());
}

#[test]
fn a_flux_is_refused_for_a_model_that_declares_no_reaction() {
    let mut value = fixture();
    value["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("reactions");
    let package = package_from(&value);
    let error = simulate_with(
        &package,
        &protocol(),
        None,
        TraceSelection {
            states: false,
            fluxes: true,
        },
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("declares no reactions"), "{error}");
    // States need no declaration.
    let states = simulate_with(
        &package,
        &protocol(),
        None,
        TraceSelection {
            states: true,
            fluxes: false,
        },
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(states.experiments[0].states.len(), 3);
}

#[test]
fn a_state_with_no_declared_unit_and_its_reactions_carry_none() {
    let mut model = fixture();
    model["scientific_model"]["components"][0]["state_units"]
        .as_object_mut()
        .unwrap()
        .remove("C");
    let traces = TraceSelection {
        states: true,
        fluxes: true,
    };
    let trajectories = simulate_with(
        &package_from(&model),
        &protocol(),
        None,
        traces,
        &RuntimePolicy::default(),
    )
    .unwrap();
    let experiment = &trajectories.experiments[0];
    assert_eq!(
        quantity(&experiment.states, "L").unit.as_deref(),
        Some("nmol")
    );
    assert_eq!(quantity(&experiment.states, "C").unit, None);
    // `binding` touches C, whose unit is not declared: its flux's unit is not assumed.
    assert_eq!(quantity(&experiment.fluxes, "binding").unit, None);
}
