//! Issue #303, Stage 6: a clock read only by an output, through a derived-metric trajectory.
//!
//! The dynamics `dA/dt = -K A` read no clock; the output `A/V + B * time_since(last dose)` does.
//! A trajectory read is a limit of the trajectory, so at a dose instant its own side decides: the
//! left limit still counts from the previous dose, the right limit from this one. The plausible
//! wrong implementations, each of which this file was written against: the clock's declared side
//! used at a `before` read (the left limit off by `B * 12`, and an integral whose last panel never
//! settles), and the clock kept as a solver stop although no dynamics read it (an integrator
//! integral that stops certifying). Expected values are closed forms derived here.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::derived_metrics::{compute_derived_metrics, DerivedMetricRequest};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, RuntimePolicy,
};
use mantra_types::math;
use serde_json::{json, Value};

const K: f64 = 0.2;
const V: f64 = 10.0;
const B: f64 = 0.05;
const AMOUNT: f64 = 100.0;
const DOSES: [f64; 2] = [0.0, 12.0];
const END: f64 = 24.0;

fn plan() -> ExecutableModelPlan {
    let clock = json!({"op": "time_since", "anchor": {"kind": "dose", "basis": "record"},
                       "select": "last", "side": "after", "unit": {"symbol": "h"}});
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "clock-trajectory",
            "parameters": [
                {"id": "K", "value": K, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "B", "value": B, "unit": {"symbol": "mg/L/h"}, "domain": "real", "role": "structural"},
                {"id": "SIG", "value": 0.3, "unit": {"symbol": "mg/L"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.09]]}],
            "individual_parameters": [{"id": "K_i", "unit": {"symbol": "1/h"}, "expression":
                {"op": "multiply", "args": [{"op": "fixed", "id": "K"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}],
                "dosing": {"mode": "routes", "iv": {"compartment": "A"}},
                "state_units": {"A": {"symbol": "mg"}}}],
            "interface": {"outputs": [{"id": "CONC", "unit": {"symbol": "mg/L"}, "expression":
                {"op": "add", "args": [
                    {"op": "divide", "numerator": {"op": "state", "id": "A"},
                        "denominator": {"op": "fixed", "id": "V"}},
                    {"op": "multiply", "args": [{"op": "fixed", "id": "B"},
                        {"op": "select", "cmp": "ge",
                            "lhs": {"op": "has_time_anchor", "clock": clock},
                            "rhs": {"op": "constant", "value": 1.0},
                            "then": clock, "otherwise": {"op": "constant", "value": 0.0}}]}]}}]},
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"output": {"id": "CONC"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}]
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "iiv.lognormal", "clock.event_time"],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let mut records: Vec<Value> = DOSES
        .iter()
        .map(|&time| {
            json!({"time": time, "order": 0, "kind": "dose", "administration": "iv",
                   "amount": AMOUNT, "subject": "1"})
        })
        .collect();
    records.push(
        json!({"time": 6.0, "order": 1, "kind": "observation", "endpoint": "DV",
                        "value": 5.0, "subject": "1"}),
    );
    for (row, record) in records.iter_mut().enumerate() {
        record["source_row"] = json!(row);
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    compile_event_document(
        &load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document,
    )
    .unwrap()
}

/// The concentration `A(t)/V` of the superposed boluses, doses at `t` included or not.
fn concentration(t: f64, include_dose_at_t: bool) -> f64 {
    DOSES
        .iter()
        .filter(|&&d| d < t || (include_dose_at_t && d == t))
        .map(|&d| AMOUNT / V * math::exp(-K * (t - d)))
        .sum()
}

/// `int_0^24 A/V + B * time_since(last dose) dt`: each dose's exponential tail plus
/// `B * (12^2/2 + 12^2/2)`.
fn auc() -> f64 {
    let pk: f64 = DOSES
        .iter()
        .map(|&d| AMOUNT / V * (1.0 - math::exp(-K * (END - d))) / K)
        .sum();
    pk + B * (0.5 * 12.0 * 12.0 + 0.5 * 12.0 * 12.0)
}

fn report(backend: GenericOdeBackendChoice) -> Value {
    let request: DerivedMetricRequest = serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-request/v1alpha1",
        "target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": END},
                       "event_side": "after"},
        "metrics": [
            {"id": "auc", "kind": "integral"},
            {"id": "left", "kind": "value_at_time", "time": 12.0, "event_side": "before"},
            {"id": "right", "kind": "value_at_time", "time": 12.0, "event_side": "after"}
        ],
        "population": {"kind": "typical"}
    }))
    .unwrap();
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.backend = backend;
    let report =
        compute_derived_metrics(&plan(), &population(), &request, &policy, "hash").unwrap();
    serde_json::to_value(report).unwrap()
}

fn metric(report: &Value, id: &str) -> (f64, String) {
    let found = report["results"][0]["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == id)
        .unwrap();
    (
        found["value"].as_f64().unwrap(),
        found["status"].as_str().unwrap().to_owned(),
    )
}

#[test]
fn an_output_clock_is_integrated_and_read_from_either_side_of_a_dose() {
    // The model's dynamics read no clock, so the matrix exponential runs it by default.
    for (backend, tolerance) in [
        (GenericOdeBackendChoice::Auto, 1e-9),
        (GenericOdeBackendChoice::Integrator, 1e-5),
    ] {
        let report = report(backend);
        let (value, status) = metric(&report, "auc");
        assert_eq!(status, "ok", "{backend:?}: the integral did not certify");
        assert!(
            (value - auc()).abs() < tolerance * auc(),
            "{backend:?}: {value} against {}",
            auc()
        );
        // The left limit counts from the dose at 0, the right one from the dose at 12.
        let (left, _) = metric(&report, "left");
        let (right, _) = metric(&report, "right");
        let want_left = concentration(12.0, false) + B * 12.0;
        let want_right = concentration(12.0, true);
        assert!(
            (left - want_left).abs() < tolerance * want_left,
            "{backend:?}: left {left} against {want_left}"
        );
        assert!(
            (right - want_right).abs() < tolerance * want_right,
            "{backend:?}: right {right} against {want_right}"
        );
    }
}
