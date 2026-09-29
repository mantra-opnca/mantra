//! Issue #97: the production compiler's `omega`/`sigma` leaf values against the reference's
//! clean-room evaluation, on a covariance with off-diagonal structure, in every form and both
//! orders of an off-diagonal cell. The reference computes each cell from the definitions
//! (`reference_omega_leaf_value`) and evaluates the whole individual-parameter expression itself, so
//! a production error in the variance/SD/correlation conventions, the `sigma` form, or the cell
//! lookup shows up as a mismatch against an independent number.

use mantra_model::{
    load_model_package, omega_leaf_synthetic_id, ExecutableModelPlan, Expression, OmegaForm,
};
use mantra_reference::likelihood::{reference_evaluate_expression, reference_omega_leaf_value};
use mantra_types::SemanticId;
use serde_json::{json, Value};
use std::collections::BTreeMap;

const COVARIANCE: [[f64; 2]; 2] = [[0.09, 0.03], [0.03, 0.05]];
const CL: f64 = 4.0;
const V: f64 = 20.0;
const SIGMA_PROP: f64 = 0.2;

fn cell(row: &str, col: &str, form: &str) -> Value {
    json!({"op": "omega", "block": "IIV", "row": row, "col": col, "form": form})
}

fn cl_expression() -> Value {
    json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "CL"},
        {"op": "add", "args": [
            {"op": "constant", "value": 1.0},
            {"op": "multiply", "args": [{"op": "constant", "value": 0.5}, cell("ETA_CL", "ETA_CL", "variance")]},
            {"op": "multiply", "args": [{"op": "constant", "value": 0.25}, cell("ETA_CL", "ETA_CL", "sd")]},
            {"op": "multiply", "args": [{"op": "constant", "value": 2.0}, cell("ETA_V", "ETA_CL", "variance")]},
            {"op": "multiply", "args": [{"op": "constant", "value": 3.0}, cell("ETA_CL", "ETA_V", "sd")]},
            {"op": "multiply", "args": [{"op": "constant", "value": 0.7}, cell("ETA_V", "ETA_CL", "sd")]}]}]})
}

fn v_expression() -> Value {
    json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "V"},
        {"op": "add", "args": [
            {"op": "constant", "value": 1.0},
            {"op": "multiply", "args": [
                {"op": "constant", "value": 4.0},
                {"op": "sigma", "id": "SIGMA_PROP", "form": "variance"}]},
            {"op": "sigma", "id": "SIGMA_PROP", "form": "scale"}]}]})
}

fn document() -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "omega-sigma-reference",
            "parameters": [
                {"id": "CL", "value": CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": SIGMA_PROP, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V"], "covariance": COVARIANCE}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": cl_expression()},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": v_expression()}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "conc", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn plan() -> ExecutableModelPlan {
    load_model_package(serde_json::to_vec(&document()).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

/// The parameter map a reference evaluation of an expression reads: the declared parameters, and
/// every `omega` cell the expression names, each computed by the reference from the covariance.
fn reference_parameters(expression: &Value) -> BTreeMap<SemanticId, f64> {
    let mut params: BTreeMap<SemanticId, f64> = BTreeMap::new();
    params.insert(SemanticId("CL".into()), CL);
    params.insert(SemanticId("V".into()), V);
    params.insert(SemanticId("SIGMA_PROP".into()), SIGMA_PROP);
    let effects = ["ETA_CL", "ETA_V"];
    let covariance: Vec<Vec<f64>> = COVARIANCE.iter().map(|row| row.to_vec()).collect();
    let mut stack = vec![expression];
    while let Some(node) = stack.pop() {
        match node {
            Value::Object(object) => {
                if object.get("op") == Some(&json!("omega")) {
                    let name = |key: &str| object[key].as_str().unwrap().to_owned();
                    let (row, col) = (name("row"), name("col"));
                    let form = match object["form"].as_str().unwrap() {
                        "variance" => OmegaForm::Variance,
                        _ => OmegaForm::Sd,
                    };
                    let index = |effect: &str| effects.iter().position(|e| *e == effect).unwrap();
                    let value =
                        reference_omega_leaf_value(&covariance, index(&row), index(&col), form)
                            .unwrap();
                    params.insert(
                        omega_leaf_synthetic_id(
                            &SemanticId(name("block")),
                            &SemanticId(row),
                            &SemanticId(col),
                            form,
                        ),
                        value,
                    );
                }
                stack.extend(object.values());
            }
            Value::Array(items) => stack.extend(items),
            _ => {}
        }
    }
    params
}

fn reference_value(expression: &Value) -> f64 {
    let parsed: Expression = serde_json::from_value(expression.clone()).unwrap();
    reference_evaluate_expression(
        &parsed,
        0.0,
        None,
        mantra_model::CensoringLimits::NONE,
        &reference_parameters(expression),
    )
    .unwrap()
}

#[test]
fn the_compiled_plan_agrees_with_the_reference_on_every_form_and_cell_order() {
    let values = plan().individual_values(&[0.0, 0.0]).unwrap();
    let (cl, v) = (values.clearance.value, values.volume.value);
    let (expected_cl, expected_v) = (
        reference_value(&cl_expression()),
        reference_value(&v_expression()),
    );
    assert!(
        (cl - expected_cl).abs() < 1e-12 * expected_cl,
        "{cl} vs {expected_cl}"
    );
    assert!(
        (v - expected_v).abs() < 1e-12 * expected_v,
        "{v} vs {expected_v}"
    );
}

#[test]
fn the_reference_conventions_are_the_stated_ones() {
    // Hand-computed from the definitions, so the reference and production cannot share a slip:
    // corr = 0.03 / sqrt(0.09 * 0.05), sd = sqrt(0.09), sigma variance = 0.2^2.
    let covariance: Vec<Vec<f64>> = COVARIANCE.iter().map(|row| row.to_vec()).collect();
    let corr = 0.03 / (0.09_f64 * 0.05).sqrt();
    assert!(
        (reference_omega_leaf_value(&covariance, 0, 1, OmegaForm::Sd).unwrap() - corr).abs()
            < 1e-15
    );
    assert!(
        (reference_omega_leaf_value(&covariance, 1, 0, OmegaForm::Sd).unwrap() - corr).abs()
            < 1e-15
    );
    assert!(
        (reference_omega_leaf_value(&covariance, 0, 0, OmegaForm::Sd).unwrap() - 0.3).abs() < 1e-15
    );
    assert_eq!(
        reference_omega_leaf_value(&covariance, 1, 0, OmegaForm::Variance).unwrap(),
        0.03
    );
    assert!(reference_omega_leaf_value(&[vec![0.0]], 0, 0, OmegaForm::Sd).is_err());
    // The variance and SD forms of the same cell are different numbers, and the two cell orders of
    // an off-diagonal agree.
    assert_ne!(
        reference_omega_leaf_value(&covariance, 0, 0, OmegaForm::Variance).unwrap(),
        reference_omega_leaf_value(&covariance, 0, 0, OmegaForm::Sd).unwrap()
    );
}
