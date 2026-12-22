//! Issue #22, DAE slice 1: what the compilation of a `generic_ode` component's algebraic variables
//! refuses by name, and the structural matching `inspect-model` reports.

use mantra_model::ExecutableModelPlan;
use serde_json::{json, Value};

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn sub(left: Value, right: Value) -> Value {
    json!({"op": "subtract", "left": left, "right": right})
}

fn mul(a: Value, b: Value) -> Value {
    json!({"op": "multiply", "args": [a, b]})
}

/// `X' = -Z`, with `algebraic` replacing the declared algebraic variables (by default
/// `0 = Z - K X`).
fn package(algebraic: Value) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "dae",
            "parameters": [
                {"id": "K", "value": 0.4, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "mg"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [],
            "individual_parameters": [],
            "components": [{
                "kind": "generic_ode",
                "id": "PK",
                "compartments": ["X"],
                "derivatives": [{"op": "negate", "arg": state("Z")}],
                "algebraic": algebraic,
                "initial_state": {"X": {"source": "literal", "value": 1.0}},
                "dosing": {"mode": "direct", "dose_compartment": "X"}
            }],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "X"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "capability_requirements": [],
        "extensions": {}
    })
}

fn variable(id: &str, constraint: Value) -> Value {
    json!({"id": id, "unit": {"symbol": "mg/h"}, "constraint": constraint})
}

fn compile(document: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    mantra_model::load_model_package(document.to_string().as_bytes())?
        .package
        .compile()
}

fn refused(document: &Value, needle: &str) {
    let error = compile(document).expect_err("refused").to_string();
    assert!(error.contains(needle), "expected `{needle}` in: {error}");
}

fn rate() -> Value {
    sub(state("Z"), mul(fixed("K"), state("X")))
}

#[test]
fn the_summary_reports_each_variable_its_guess_and_its_matched_constraint() {
    // The first constraint reads only Z2, so the matching must give it Z2 and the second Z1: a
    // matching taken in declaration order would pair the first with Z1, which it does not read.
    let document = package(json!([
        {"id": "Z1", "unit": {"symbol": "mg/h"}, "guess": 0.25,
         "constraint": sub(state("Z2"), mul(fixed("K"), state("X")))},
        {"id": "Z2", "unit": {"symbol": "mg/h"},
         "constraint": sub(state("Z1"), state("Z2"))}
    ]));
    let mut document = document;
    document["scientific_model"]["components"][0]["derivatives"] =
        json!([{"op": "negate", "arg": state("Z1")}]);
    let plan = compile(&document).unwrap();
    let algebraic = plan.algebraic().expect("compiled algebraic variables");
    assert_eq!(
        algebraic
            .ids()
            .iter()
            .map(|id| id.0.as_str())
            .collect::<Vec<_>>(),
        vec!["Z1", "Z2"]
    );
    assert_eq!(algebraic.matching, vec![1, 0]);
    let summary = algebraic.summary();
    assert_eq!(
        summary["variables"],
        json!([
            {"id": "Z1", "guess": 0.25, "matched_constraint": 1},
            {"id": "Z2", "guess": 0.0, "matched_constraint": 0}
        ])
    );
    assert!(summary["solved_by"]
        .as_str()
        .unwrap()
        .starts_with("nested elimination"));
    // A component with no algebraic variable has none.
    let mut plain = package(json!([]));
    plain["scientific_model"]["components"][0]["derivatives"] =
        json!([{"op": "negate", "arg": mul(fixed("K"), state("X"))}]);
    assert!(compile(&plain).unwrap().algebraic().is_none());
}

#[test]
fn what_the_dae_slice_cannot_hold_is_refused_by_name() {
    assert!(compile(&package(json!([variable("Z", rate())]))).is_ok());
    // An id that a compartment or a parameter already holds, read as the variable.
    for id in ["K", "X"] {
        let colliding = package(json!([
            variable("Z", rate()),
            variable(id, sub(state(id), mul(fixed("K"), state("X"))))
        ]));
        refused(&colliding, "names a compartment or a parameter");
    }
    // The same variable twice.
    refused(
        &package(json!([variable("Z", rate()), variable("Z", rate())])),
        "declares algebraic variable Z twice",
    );
    // A constraint that reads the event time (`K t` is dimensionless).
    let kt = mul(fixed("K"), json!({"op": "time", "unit": {"symbol": "h"}}));
    refused(
        &package(json!([variable(
            "Z",
            sub(state("Z"), mul(mul(fixed("K"), state("X")), kt))
        )])),
        "reads the event time",
    );
    // A constraint that determines no algebraic variable: g_z is structurally singular.
    let kx = mul(fixed("K"), state("X"));
    refused(
        &package(json!([variable("Z", sub(kx.clone(), kx.clone()))])),
        "structurally singular",
    );
    // Two constraints that both read only Z: no matching gives each its own variable.
    let mut two = package(json!([variable("Z", rate()), variable("W", rate())]));
    two["scientific_model"]["components"][0]["derivatives"] =
        json!([{"op": "negate", "arg": json!({"op": "add", "args": [state("Z"), state("W")]})}]);
    refused(&two, "structurally singular");
}
