//! `A(t) = A0 exp(-K t)`, two experiments whose records disagree: every quantity #450's tests need
//! has a closed form in `a = ln A0` and `K`.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::{QspMeasurements, QspProtocol};
use serde_json::{json, Value};

pub const TIMES: [f64; 4] = [0.5, 1.0, 2.0, 4.0];
/// `ln y` of each experiment's records: near lines of slopes -0.45 and -0.75.
pub const LOG_VALUES: [(&str, [f64; 4]); 2] = [
    ("slow", [1.42, 1.10, 0.76, -0.22]),
    ("fast", [1.36, 0.98, 0.17, -1.31]),
];

/// The largest elimination rate a `limited` package has a value at.
pub const KMAX: f64 = 0.7;

/// The package. A `limited` one's dynamics have no value from `K = KMAX` on, and are the same
/// below it: the derivative carries `exp(0 * log(1 - K / KMAX))`.
pub fn package(limited: bool) -> ModelPackage {
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let mut rate = vec![
        json!({"op": "constant", "value": -1.0}),
        fixed("K"),
        json!({"op": "state", "id": "A"}),
    ];
    if limited {
        rate.push(json!({"op": "exp", "arg": {"op": "multiply", "args": [
            {"op": "constant", "value": 0.0},
            {"op": "log", "arg": {
                "op": "subtract",
                "left": {"op": "constant", "value": 1.0},
                "right": {"op": "divide", "numerator": fixed("K"), "denominator": fixed("KMAX")}
            }}
        ]}}));
    }
    let parameter = |id: &str, value: f64, role: &str, unit: &str| {
        json!({"id": id, "value": value, "domain": "positive", "role": role,
               "unit": {"symbol": unit}})
    };
    let mut parameters = vec![
        parameter("A0", 4.0, "structural", "nmol"),
        parameter("K", 0.5, "structural", "1/h"),
        parameter("SIGMA", 0.3, "residual", "nmol"),
    ];
    if limited {
        parameters.push(parameter("KMAX", KMAX, "structural", "1/h"));
    }
    let model = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "capability_requirements": ["pk.generic_ode"],
        "data_bindings": [],
        "extensions": {},
        "scientific_model": {
            "id": "decay",
            "parameters": parameters,
            "individual_parameters": [
                {"id": "A0_i", "unit": {"symbol": "nmol"}, "expression": fixed("A0")}
            ],
            "random_effects": [],
            "components": [{
                "id": "DECAY", "kind": "generic_ode", "compartments": ["A"],
                "state_units": {"A": {"symbol": "nmol"}},
                "initial_state": {"A": {"source": "individual", "id": "A0_i"}},
                "dosing": {"mode": "direct", "dose_compartment": "A"},
                "derivatives": [{"op": "multiply", "args": rate}],
            }],
            "interface": {"outputs": [
                {"id": "AMOUNT", "expression": {"op": "state", "id": "A"}}
            ]},
            "endpoints": [{
                "id": "AMOUNT", "component": "DECAY", "unit": {"symbol": "nmol"},
                "prediction": {"output": {"id": "AMOUNT"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"},
            }],
        },
    });
    load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
}

pub fn protocol() -> QspProtocol {
    let experiment = |id: &str| {
        json!({"id": id, "condition": "baseline", "split": "calibration",
               "initial_state": {"policy": "declared"}, "interventions": [],
               "outputs": [{"endpoint": "AMOUNT", "times": TIMES}]})
    };
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "decay",
        "context_of_use": {"question": "How fast does it decay?",
                           "intended_outputs": ["amount"]},
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [experiment("slow"), experiment("fast")]
    }))
    .unwrap()
}

pub fn measurements() -> QspMeasurements {
    let rows: Vec<Value> = LOG_VALUES
        .iter()
        .flat_map(|(id, values)| {
            TIMES.iter().zip(values).map(move |(t, v)| {
                json!({"experiment": id, "endpoint": "AMOUNT", "time": t,
                       "record": {"kind": "observation", "value": mantra_types::math::exp(*v)}})
            })
        })
        .collect();
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-measurements/v1alpha1", "protocol": "decay", "rows": rows
    }))
    .unwrap()
}

pub fn policy(threads: usize) -> RuntimePolicy {
    let mut policy = RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    };
    policy.generic_ode_solver.tolerances.rtol = 1e-10;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}
