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

/// [`saturable`] with declared state values: a constant start; a start that reads a fixed effect; one
/// that reads it with a random effect, twice; a reset of one state mid-record to such a start; resets
/// to a state assignment, whose value is not the start's, one state left as it is; a start that
/// multiplies another individual parameter; and a start and a reset to it while a covariate the
/// dynamics read changes. `BASE`, `WASH` and `CONC0` enter through the declared amounts alone.
pub fn declared_states() -> Vec<(&'static str, Value, Value)> {
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let effect = |id: &str| json!({"op": "random_effect", "id": id});
    let literal = |value: f64| json!({"source": "literal", "value": value});
    let individual = |id: &str| json!({"source": "individual", "id": id});
    let exp = |arg: Value| json!({"op": "exp", "arg": arg});
    // `BASE exp(ETA_VMAX) (1 + ETA_V^2)`: curved in both effects at once.
    let curved = json!({"op": "multiply", "args": [fixed("BASE"), exp(effect("ETA_VMAX")),
        {"op": "add", "args": [{"op": "constant", "value": 1.0},
            {"op": "multiply", "args": [effect("ETA_V"), effect("ETA_V")]}]}]});
    // `WASH exp(ETA_V) / (1 + BASE / KM)`.
    let washout = json!({"op": "divide",
        "numerator": {"op": "multiply", "args": [fixed("WASH"), exp(effect("ETA_V"))]},
        "denominator": {"op": "add", "args": [{"op": "constant", "value": 1.0},
            {"op": "divide", "numerator": fixed("BASE"),
             "denominator": fixed("KM")}]}});
    let case = |parameters: &[&str], amounts: &[(&str, &Value)], component: Value, reset: Value| {
        let (mut model, mut events) = saturable();
        let scientific = &mut model["scientific_model"];
        for id in parameters {
            let (value, symbol) = match *id {
                "BASE" => (45.0, "mg"),
                "WASH" => (70.0, "mg"),
                "CONC0" => (1.8, "mg/L"),
                "WT_REF" => (80.0, "kg"),
                other => panic!("no parameter {other}"),
            };
            scientific["parameters"].as_array_mut().unwrap().insert(
                0,
                json!({"id": id, "value": value, "unit": {"symbol": symbol}, "domain": "positive",
                    "role": "structural"}),
            );
        }
        for (id, expression) in amounts {
            scientific["individual_parameters"]
                .as_array_mut()
                .unwrap()
                .push(json!({"id": id, "unit": {"symbol": "mg"}, "expression": expression}));
        }
        for (key, value) in component.as_object().unwrap() {
            scientific["components"][0][key] = value.clone();
        }
        for record in events["records"].as_array_mut().unwrap() {
            if record["kind"] == "reset" {
                for (key, value) in reset.as_object().unwrap() {
                    record[key] = value.clone();
                }
            }
        }
        (model, events)
    };
    let product = json!({"op": "multiply",
        "args": [fixed("CONC0"), {"op": "individual", "id": "V_i"}]});
    let weight = json!({"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
        "denominator": fixed("WT_REF")});
    // `WT` rises twice before the reset, in the dynamics alone: a start that reads a covariate that
    // changes within the subject is refused when the plan is bound.
    let changing = |(mut model, mut events): (Value, Value)| {
        let scientific = &mut model["scientific_model"];
        scientific["covariates"] = json!([{"id": "WT", "imputation": "step_forward"}]);
        let maximum = &mut scientific["individual_parameters"][0]["expression"];
        *maximum = json!({"op": "multiply", "args": [maximum.take(), weight]});
        events["series"] = json!([{"id": "WT", "missingness": {"policy": "forbidden"},
            "value": {"type": "numeric", "unit": "kg", "lower": 20.0, "upper": 200.0}}]);
        let records = events["records"].as_array_mut().unwrap();
        for record in records.iter_mut() {
            if record["time"] == 0.0 {
                record["order"] = json!(1);
            }
        }
        for subject in ["s0", "s1", "s2"] {
            for (time, value) in [(0.0, 60.0), (4.5, 90.0), (10.5, 120.0)] {
                let row = records.len();
                records.push(
                    json!({"kind": "series_event", "series": "WT", "value": value,
                    "subject": subject, "time": time, "order": 0, "source_row": row}),
                );
            }
        }
        (model, events)
    };
    let started = |value: Value| json!({"initial_state": {"Central": value}});
    let base = fixed("BASE");
    [
        (
            "a constant start",
            case(&[], &[], started(literal(45.0)), json!({})),
        ),
        (
            "a start on a fixed effect",
            case(
                &["BASE"],
                &[("BASE_i", &base)],
                started(individual("BASE_i")),
                json!({}),
            ),
        ),
        (
            "a start on random effects",
            case(
                &["BASE"],
                &[("BASE_i", &curved)],
                started(individual("BASE_i")),
                json!({}),
            ),
        ),
        (
            "a reset of one state",
            case(
                &["BASE"],
                &[("BASE_i", &curved)],
                json!({"initial_state": {"Central": individual("BASE_i"),
                    "Depot": literal(20.0)}}),
                json!({"compartments": ["Central"]}),
            ),
        ),
        (
            "a state assignment",
            case(
                &["BASE", "WASH"],
                &[("BASE_i", &curved), ("WASH_i", &washout)],
                json!({"initial_state": {"Central": individual("BASE_i")},
                    "assignments": [
                        {"id": "unused", "values": {"Depot": literal(5.0)}},
                        {"id": "washout", "values": {"Central": individual("WASH_i")}}]}),
                json!({"assignment": "washout"}),
            ),
        ),
        (
            "a state assignment from a zero start",
            case(
                &["BASE", "WASH"],
                &[("WASH_i", &washout)],
                json!({"assignments": [
                    {"id": "washout", "values": {"Central": individual("WASH_i")}}]}),
                json!({"assignment": "washout"}),
            ),
        ),
        (
            "a start on another individual parameter",
            case(
                &["CONC0"],
                &[("START_i", &product)],
                started(individual("START_i")),
                json!({}),
            ),
        ),
        (
            "a start, a reset to it and a changing covariate in the dynamics",
            changing(case(
                &["BASE", "WT_REF"],
                &[("START_i", &curved)],
                started(individual("START_i")),
                json!({"compartments": ["Central"]}),
            )),
        ),
    ]
    .into_iter()
    .map(|(label, (model, events))| (label, model, events))
    .collect()
}

pub fn neural() -> (Value, Value) {
    (
        read_json("fixtures/neural_hybrid_ode.model.json"),
        read_json("fixtures/neural_hybrid_ode.events.json"),
    )
}
