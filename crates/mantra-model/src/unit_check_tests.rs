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
    // The fixture's endpoint declares no unit, and that is the only thing left unverified.
    assert_eq!(
        plan.unit_report.unverified,
        vec!["endpoint DV: declares no unit, so its likelihood is not unit-checked".to_string()],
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

const ENDPOINT: &str = r#""prediction": "central_concentration", "likelihood""#;
const GENERIC: &str = include_str!("../../../fixtures/generic_ode_transit_fixed_n.model.json");
const DERIVATIVE: &str = r#"{"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V_i"}}"#;

fn with_endpoint_unit(unit: &str) -> String {
    mutate(
        ENDPOINT,
        &format!(
            r#""unit": {{"symbol": "{unit}"}}, "prediction": "central_concentration", "likelihood""#
        ),
    )
}

fn generic(from: &str, to: &str) -> String {
    assert!(GENERIC.contains(from), "generic fixture lacks {from}");
    GENERIC.replacen(from, to, 1)
}

fn with_state_unit(unit: &str) -> String {
    generic(
        r#""dosing": {"#,
        &format!(r#""state_units": {{"Central": {{"symbol": "{unit}"}}}}, "dosing": {{"#),
    )
}

#[test]
fn a_declared_endpoint_unit_checks_the_residual_scale() {
    let ok = compile(&with_endpoint_unit("mg/L")).expect("mg/L matches SIGMA_ADD");
    assert!(ok.unit_report.unverified.is_empty(), "{:?}", ok.unit_report);
    let scale = message(&with_endpoint_unit("ng/mL"));
    assert!(
        scale.contains("additive residual SD") && scale.contains("different scale"),
        "{scale}"
    );
    let dimension = message(&with_endpoint_unit("mg"));
    assert!(dimension.contains("additive residual SD"), "{dimension}");
}

#[test]
fn a_proportional_residual_must_be_a_plain_number() {
    let m = mutate(
        r#""id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}"#,
        r#""id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "mg/L"}"#,
    );
    assert!(message(&m).contains("proportional residual SD"));
}

#[test]
fn generic_ode_derivatives_are_checked_against_declared_state_units() {
    let plan = compile(&with_state_unit("mg")).expect("mg state with a 1/h rate");
    let implied = &plan.unit_report.implied_time_units;
    assert_eq!(implied.len(), 1, "{:?}", plan.unit_report);
    assert!((implied[0].1.scale() - 3600.0).abs() < 1e-9, "{implied:?}");
    // Dropping the volume leaves clearance (L/h) times an amount: not state/time.
    let wrong =
        with_state_unit("mg").replacen(DERIVATIVE, r#"{"op": "individual", "id": "CL_i"}"#, 1);
    let m = message(&wrong);
    assert!(m.contains("derivative must have that per time"), "{m}");
}

#[test]
fn an_undeclared_state_unit_is_reported_not_assumed() {
    let plan = compile(GENERIC).expect("compiles gradually");
    assert!(plan.unit_report.implied_time_units.is_empty());
    assert!(
        plan.unit_report
            .unverified
            .iter()
            .any(|n| n.contains("declares no unit (state_units)")),
        "{:?}",
        plan.unit_report
    );
}

#[test]
fn transit_dosing_roles_and_compartment_predictions_are_checked() {
    let m = generic(r#""rate": "KTR_i""#, r#""rate": "V_i""#);
    assert!(message(&m).contains("transit rate"));
    let with_endpoint = with_state_unit("mg").replacen(
        r#""prediction": {"compartment": {"id": "Central"}}"#,
        r#""unit": {"symbol": "mg/L"}, "prediction": {"compartment": {"id": "Central"}}"#,
        1,
    );
    let m = message(&with_endpoint);
    assert!(m.contains("predicts compartment `Central`"), "{m}");
}

#[test]
fn zero_order_elimination_rate_must_be_an_amount_per_time() {
    let mut value: serde_json::Value = serde_json::from_str(BASE).unwrap();
    let component = &mut value["scientific_model"]["components"][0];
    let volume = component["volume"].clone();
    *component = serde_json::json!({
        "kind": "one_compartment_zero_order_elimination",
        "id": "PK",
        "k0": "V_i",
        "volume": volume,
    });
    let m = message(&value.to_string());
    assert!(m.contains("zero-order elimination rate"), "{m}");
}

fn custom_endpoint(observed: &str, sigma_unit: &str) -> String {
    let mut value: serde_json::Value = serde_json::from_str(BASE).unwrap();
    let model = &mut value["scientific_model"];
    model["parameters"][3]["unit"] = serde_json::json!({"symbol": sigma_unit});
    model["endpoints"][0] = serde_json::json!({
        "id": "DV", "component": "PK", "prediction": "central_concentration",
        "unit": {"symbol": "mg/L"},
        "likelihood": {"kind": "custom", "parameters": ["SIGMA_ADD"],
                        "observed_nll": serde_json::from_str::<serde_json::Value>(observed).unwrap()},
    });
    value.to_string()
}

const RESIDUAL: &str = r#"{"op": "divide",
    "numerator": {"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}},
    "denominator": {"op": "fixed", "id": "SIGMA_ADD"}}"#;

#[test]
fn a_custom_likelihood_needs_a_standardized_residual_and_a_plain_number() {
    let nll = format!(
        r#"{{"op": "multiply", "args": [{{"op": "constant", "value": 0.5}}, {RESIDUAL}, {RESIDUAL}]}}"#
    );
    compile(&custom_endpoint(&nll, "mg/L")).expect("(y - pred)/sigma is dimensionless");
    let m = message(&custom_endpoint(&nll, "ng/mL"));
    assert!(m.contains("observed_nll") || m.contains("mixes"), "{m}");
    // The normalization `ln(sigma)` of a dimensioned SD is allowed inside a likelihood.
    let with_log = format!(
        r#"{{"op": "add", "args": [{{"op": "log", "arg": {{"op": "fixed", "id": "SIGMA_ADD"}}}}, {{"op": "multiply", "args": [{{"op": "constant", "value": 0.5}}, {RESIDUAL}, {RESIDUAL}]}}]}}"#
    );
    compile(&custom_endpoint(&with_log, "mg/L")).expect("ln of a dimensioned SD is a constant");
    // A bare `y - pred` is a concentration, not a negative log density.
    let bare =
        r#"{"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}}"#;
    let m = message(&custom_endpoint(bare, "mg/L"));
    assert!(m.contains("negative log density"), "{m}");
}
