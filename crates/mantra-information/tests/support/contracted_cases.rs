//! The plans and populations the contracted adjoint's tests share (issue #455).
#![allow(dead_code)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    RuntimePolicy,
};
use serde_json::{json, Value};

pub fn read(path: &str) -> Vec<u8> {
    std::fs::read(format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

pub fn read_json(path: &str) -> Value {
    serde_json::from_slice(&read(path)).unwrap()
}

pub fn population(events: &Value) -> SegmentedPopulation {
    let bytes = serde_json::to_vec(events).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

pub fn compile(model: &Value, population: &SegmentedPopulation) -> ExecutableModelPlan {
    let plan = load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
        .unwrap()
}

pub fn policy(method: GenericOdeSolverMethod) -> RuntimePolicy {
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.higher_order = method;
    policy.generic_ode_solver.backend = GenericOdeBackendChoice::Integrator;
    policy
}

pub const EXPLICIT: [GenericOdeSolverMethod; 2] = [
    GenericOdeSolverMethod::Tsit45Jet,
    GenericOdeSolverMethod::Vern7Jet,
];

/// Absorption, then elimination that saturates, with an infusion, a bolus, an extravascular dose
/// and a reset, two endpoints (a compartment, and an output that reads a parameter and a random
/// effect), an additive and a prediction-dependent residual variance and a correlated Omega.
pub fn saturable() -> (Value, Value) {
    let unit = |symbol: &str| json!({"symbol": symbol});
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let state = |id: &str| json!({"op": "state", "id": id});
    let individual = |id: &str| json!({"op": "individual", "id": id});
    let lognormal = |id: &str, eta: &str| {
        json!({"op": "multiply", "args": [fixed(id),
            {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]})
    };
    let parameter = |id: &str, value: f64, symbol: &str, role: &str| json!({"id": id, "value": value, "unit": unit(symbol), "domain": "positive", "role": role});
    let absorbed = json!({"op": "multiply", "args": [individual("Ka_i"), state("Depot")]});
    let model = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "saturable",
            "parameters": [
                parameter("VMAX", 30.0, "mg/h", "structural"),
                parameter("KM", 60.0, "mg", "structural"),
                parameter("KA", 0.9, "1/h", "structural"),
                parameter("V", 25.0, "L", "structural"),
                parameter("SIGMA_ADD", 3.0, "mg", "residual"),
                parameter("SIGMA_A", 0.1, "mg/L", "residual"),
                parameter("SIGMA_P", 0.15, "1", "residual"),
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_VMAX", "ETA_V"],
                "covariance": [[0.09, 0.03], [0.03, 0.04]]}],
            "individual_parameters": [
                {"id": "Vmax_i", "unit": unit("mg/h"), "expression": lognormal("VMAX", "ETA_VMAX")},
                {"id": "Km_i", "unit": unit("mg"), "expression": fixed("KM")},
                {"id": "Ka_i", "unit": unit("1/h"), "expression": fixed("KA")},
                {"id": "V_i", "unit": unit("L"), "expression": lognormal("V", "ETA_V")},
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Depot", "Central"],
                "derivatives": [
                    {"op": "negate", "arg": absorbed},
                    {"op": "subtract", "left": absorbed, "right": {"op": "divide",
                        "numerator": {"op": "multiply",
                            "args": [individual("Vmax_i"), state("Central")]},
                        "denominator": {"op": "add",
                            "args": [individual("Km_i"), state("Central")]}}},
                ],
                "dosing": {"mode": "routes", "iv": {"compartment": "Central"},
                    "extravascular": {"compartment": "Depot", "kind": "direct"}},
            }],
            "interface": {"outputs": [{"id": "CONC", "unit": unit("mg/L"), "expression": {
                "op": "divide", "numerator": state("Central"),
                "denominator": individual("V_i")}}]},
            "endpoints": [
                {"id": "AMOUNT", "component": "PK",
                 "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}},
                {"id": "CONC", "component": "PK", "prediction": {"output": {"id": "CONC"}},
                 "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_A",
                    "sigma_prop": "SIGMA_P"}},
            ],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    });
    let mut records = Vec::new();
    for (s, scale) in [(0usize, 1.0), (1, 1.25), (2, 0.8)] {
        let subject = format!("s{s}");
        let row = |records: &Vec<Value>| records.len();
        let mut push = |time: f64, order: Option<i32>, body: Value| {
            let mut record = body;
            let at = row(&records);
            record["subject"] = json!(subject);
            record["time"] = json!(time);
            record["order"] = json!(order);
            record["source_row"] = json!(at);
            records.push(record);
        };
        push(
            0.0,
            Some(0),
            json!({"kind": "dose", "administration": "iv", "amount": 80.0}),
        );
        push(
            2.0,
            Some(0),
            json!({"kind": "dose", "administration": "iv", "amount": 60.0, "rate": 30.0,
                "duration": 2.0}),
        );
        push(
            6.0,
            Some(0),
            json!({"kind": "dose", "administration": "extravascular", "amount": 100.0}),
        );
        push(14.0, Some(0), json!({"kind": "reset"}));
        push(
            14.0,
            Some(1),
            json!({"kind": "dose", "administration": "iv", "amount": 50.0}),
        );
        for (time, value) in [
            (1.0, 62.0),
            (3.0, 72.0),
            (5.0, 60.0),
            (8.0, 88.0),
            (15.0, 36.0),
        ] {
            push(
                time,
                None,
                json!({"kind": "observation", "endpoint": "AMOUNT",
                "value": value * scale}),
            );
        }
        for (time, value) in [(1.5, 2.3), (4.0, 3.2), (9.0, 3.3), (12.0, 2.2), (16.0, 1.1)] {
            push(
                time,
                None,
                json!({"kind": "observation", "endpoint": "CONC",
                "value": value / scale}),
            );
        }
    }
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records,
    });
    (model, events)
}

pub fn neural() -> (Value, Value) {
    (
        read_json("fixtures/neural_hybrid_ode.model.json"),
        read_json("fixtures/neural_hybrid_ode.events.json"),
    )
}
