use crate::ModelPackage;

const BASE: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");

fn compile(json: &str) -> mantra_types::Result<crate::ExecutableModelPlan> {
    let package: ModelPackage = serde_json::from_str(json).expect("fixture parses");
    package.compile()
}

fn mutate(from: &str, to: &str) -> String {
    assert!(BASE.contains(from), "fixture lacks {from}");
    BASE.replacen(from, to, 1)
}

fn message(json: &str) -> String {
    compile(json).expect_err("must be rejected").to_string()
}

const V_I: &str = r#""id": "V_i", "unit": {"symbol": "L"}"#;

#[test]
fn consistent_units_compile() {
    let plan = compile(BASE).expect("baseline compiles");
    assert!(
        plan.unit_report.unverified.is_empty(),
        "{:?}",
        plan.unit_report
    );
}

#[test]
fn empty_and_nonsense_individual_units_are_rejected() {
    let empty = mutate(V_I, r#""id": "V_i", "unit": {"symbol": ""}"#);
    assert!(message(&empty).contains("individual parameter V_i"));
    let nonsense = mutate(V_I, r#""id": "V_i", "unit": {"symbol": "flurble"}"#);
    assert!(message(&nonsense).contains("not valid UCUM"));
}

#[test]
fn declared_unit_must_match_the_expression_including_scale() {
    // V is authored in L; declaring the individual volume in mL is a scale error, not a
    // dimension error, and must still fail because no conversion is inserted.
    let scale = mutate(V_I, r#""id": "V_i", "unit": {"symbol": "mL"}"#);
    let m = message(&scale);
    assert!(m.contains("different scale"), "{m}");
    let dimension = mutate(V_I, r#""id": "V_i", "unit": {"symbol": "h"}"#);
    assert!(message(&dimension).contains("declared"));
}

#[test]
fn mixed_addition_and_transcendental_of_dimensioned_are_rejected() {
    let e = mutate(
        r#"{"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}"#,
        r#"{"op": "exp", "arg": {"op": "fixed", "id": "CL"}}"#,
    );
    assert!(message(&e).contains("exp needs a dimensionless argument"));
    let a = mutate(
        r#"{"op": "multiply", "args": [{"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}"#,
        r#"{"op": "add", "args": [{"op": "fixed", "id": "V"}, {"op": "fixed", "id": "Ka"}]}"#,
    );
    assert!(message(&a).contains("sum mixes"));
}

#[test]
fn component_roles_are_checked() {
    let m = mutate(
        r#""clearance": "CL_i", "volume": "V_i""#,
        r#""clearance": "V_i", "volume": "V_i""#,
    );
    assert!(message(&m).contains("clearance `V_i`"));
    let m = mutate(
        r#""absorption_rate": "Ka_i""#,
        r#""absorption_rate": "V_i""#,
    );
    assert!(message(&m).contains("absorption rate"));
}

#[test]
fn a_rescaled_parameter_without_an_explicit_conversion_is_rejected() {
    let m = mutate(
        r#""id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}"#,
        r#""id": "CL", "value": 4.0, "unit": {"symbol": "mL/min"}"#,
    );
    assert!(message(&m).contains("different scale"));
}
