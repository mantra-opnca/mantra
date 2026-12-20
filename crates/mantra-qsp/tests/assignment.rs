//! A protocol's period-start state assignment (issue #329, slice 3; `docs/qsp.md`, "State
//! assignments"): a `reset` action naming the model's declared assignment `wash`, which sets the
//! free ligand of `fixtures/reactions/binding.model.json` (`L + R <-> C`) to zero, a medium change.
//! The oracle is the network's own conservation: `R + C` never moves, and after the wash `L + C`
//! holds the complex the wash left, so a kernel that reset every state, kept the ligand, or applied
//! the declared initial state instead fails.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::protocol::QspProtocol;
use mantra_qsp::trajectories::{simulate_with, QuantityTrajectory, TraceSelection};
use serde_json::{json, Value};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);
const WASH: f64 = 2.0;

fn package(assignments: Value) -> ModelPackage {
    let mut model: Value = serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap();
    model["scientific_model"]["components"][0]["assignments"] = assignments;
    load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
}

fn wash() -> Value {
    json!([{"id": "wash", "values": {"L": {"source": "literal", "value": 0.0}}}])
}

fn protocol(assignment: &str) -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-wash",
        "context_of_use": {
            "question": "How much complex survives a washout of the free ligand?",
            "intended_outputs": ["complex concentration", "states"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{
            "id": "washed",
            "condition": "baseline",
            "split": "calibration",
            "initial_state": {"policy": "declared"},
            "interventions": [{"time": WASH, "order": 1, "action":
                {"kind": "reset", "assignment": assignment}}],
            "outputs": [{"endpoint": "COMPLEX", "times": [0.5, 1.0, WASH, 2.5, 3.0, 4.0]}]
        }]
    }))
    .unwrap()
}

fn tight() -> RuntimePolicy {
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.tolerances.rtol = 1e-11;
    policy.generic_ode_solver.tolerances.atol = 1e-13;
    policy
}

fn quantity<'a>(set: &'a [QuantityTrajectory], id: &str) -> &'a QuantityTrajectory {
    set.iter().find(|q| q.id == id).unwrap()
}

#[test]
fn a_wash_sets_the_ligand_and_leaves_the_bound_states() {
    let traces = TraceSelection {
        states: true,
        fluxes: false,
    };
    let trajectories =
        simulate_with(&package(wash()), &protocol("wash"), None, traces, &tight()).unwrap();
    let experiment = &trajectories.experiments[0];
    assert_eq!(experiment.trace_failure, None);
    let (l, r, c) = (
        quantity(&experiment.states, "L"),
        quantity(&experiment.states, "R"),
        quantity(&experiment.states, "C"),
    );
    assert_eq!(l.times, [0.5, 1.0, WASH, 2.5, 3.0, 4.0]);
    let r0 = r.values[0] + c.values[0];
    // At the wash's own time the output reads before it: the ligand is still there.
    let at = l.times.iter().position(|t| *t == WASH).unwrap();
    assert!(
        l.values[at] > 1e-3,
        "free ligand before the wash: {}",
        l.values[at]
    );
    for i in 0..l.times.len() {
        assert!(
            (r.values[i] + c.values[i] - r0).abs() <= 1e-9,
            "R + C at {}",
            l.times[i]
        );
        if l.times[i] > WASH {
            // After the wash only bound ligand is left, and L + C holds it.
            assert!(
                (l.values[i] + c.values[i] - c.values[at]).abs() <= 1e-9,
                "L + C at {}: {} against {}",
                l.times[i],
                l.values[i] + c.values[i],
                c.values[at]
            );
            assert!(
                c.values[i] < c.values[at],
                "the complex dissociates after the wash"
            );
        }
    }
}

#[test]
fn an_undeclared_assignment_is_refused_by_name() {
    let error = simulate_with(
        &package(wash()),
        &protocol("medium"),
        None,
        TraceSelection::default(),
        &tight(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("\"medium\"") && error.contains("declared: wash"),
        "{error}"
    );
}
