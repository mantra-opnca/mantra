//! Issue #68: the production `linear_algebra` node against the reference's independent evaluation
//! (cofactor expansion and Cramer's rule, never elimination), on the motivating case: conditional
//! slopes from a 5x5 baseline covariance read through `omega` cells.
//!
//! Etas 1-3 are biomarker baselines, eta 4 the progression-rate baseline and eta 5 the severity
//! index baseline. The slopes of severity on the other four are `Sigma_xx^-1 Sigma_xy` with
//! `Sigma_xx` the leading 4x4 block, so the matrix entries are diagonal and off-diagonal cells.

#![allow(clippy::needless_range_loop)]

use mantra_model::{
    load_model_package, omega_leaf_synthetic_id, CensoringLimits, ExecutableModelPlan, Expression,
    OmegaForm,
};
use mantra_reference::likelihood::{reference_evaluate_expression, reference_omega_leaf_value};
use mantra_types::SemanticId;
use serde_json::{json, Value};
use std::collections::BTreeMap;

const EFFECTS: [&str; 5] = ["BM1", "BM2", "BM3", "PROG", "SEV"];
/// Symmetric positive definite, with every off-diagonal nonzero.
const COVARIANCE: [[f64; 5]; 5] = [
    [0.50, 0.12, 0.08, 0.10, 0.15],
    [0.12, 0.40, 0.10, -0.06, 0.09],
    [0.08, 0.10, 0.35, 0.05, -0.04],
    [0.10, -0.06, 0.05, 0.30, 0.11],
    [0.15, 0.09, -0.04, 0.11, 0.45],
];
/// The clearance must stay positive; every result is shifted by this and the shift removed.
const SHIFT: f64 = 100.0;

fn cell(row: usize, col: usize) -> Value {
    json!({"op": "omega", "block": "IIV", "row": EFFECTS[row], "col": EFFECTS[col],
           "form": "variance"})
}

fn block_matrix(n: usize) -> Vec<Value> {
    (0..n * n).map(|k| cell(k / n, k % n)).collect()
}

fn linear_algebra(function: &str, n: usize, extra: Value) -> Value {
    let mut node = json!({"op": "linear_algebra", "function": function, "n": n,
                          "matrix": block_matrix(n)});
    for (key, value) in extra.as_object().unwrap() {
        node[key] = value.clone();
    }
    node
}

/// Conditional slope of severity on component `index` of the leading four effects.
fn slope(index: usize) -> Value {
    let vector: Vec<Value> = (0..4).map(|i| cell(i, 4)).collect();
    linear_algebra("solve", 4, json!({"vector": vector, "index": index}))
}

fn plan(expression: &Value) -> ExecutableModelPlan {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "linear-algebra-reference",
            "parameters": [
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": EFFECTS, "covariance": COVARIANCE}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "add", "args": [
                    {"op": "constant", "value": SHIFT}, expression.clone()]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "conc", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

fn production_value(expression: &Value) -> f64 {
    plan(expression)
        .individual_values(&[0.0; 5])
        .unwrap()
        .clearance
        .value
        - SHIFT
}

fn reference_value(expression: &Value) -> f64 {
    let covariance: Vec<Vec<f64>> = COVARIANCE.iter().map(|row| row.to_vec()).collect();
    let mut params: BTreeMap<SemanticId, f64> = BTreeMap::new();
    for row in 0..5 {
        for col in 0..5 {
            params.insert(
                omega_leaf_synthetic_id(
                    &SemanticId("IIV".into()),
                    &SemanticId(EFFECTS[row].into()),
                    &SemanticId(EFFECTS[col].into()),
                    OmegaForm::Variance,
                ),
                reference_omega_leaf_value(&covariance, row, col, OmegaForm::Variance).unwrap(),
            );
        }
    }
    let parsed: Expression = serde_json::from_value(expression.clone()).unwrap();
    reference_evaluate_expression(&parsed, 0.0, None, CensoringLimits::NONE, &params).unwrap()
}

fn close(production: f64, reference: f64, what: &str) {
    assert!(
        (production - reference).abs() < 1e-9 * reference.abs().max(1.0),
        "{what}: production {production} vs reference {reference}"
    );
}

#[test]
fn conditional_slopes_from_a_five_by_five_covariance_agree_with_the_reference() {
    for index in 0..4 {
        let expression = slope(index);
        close(
            production_value(&expression),
            reference_value(&expression),
            &format!("slope[{index}]"),
        );
    }
}

/// The slopes are checked against the defining equation `Sigma_xx beta = Sigma_xy`, which neither
/// the production elimination nor the reference's Cramer's rule is involved in.
#[test]
fn the_slopes_satisfy_the_normal_equations() {
    let beta: Vec<f64> = (0..4).map(|i| production_value(&slope(i))).collect();
    for row in 0..4 {
        let lhs: f64 = (0..4).map(|col| COVARIANCE[row][col] * beta[col]).sum();
        assert!(
            (lhs - COVARIANCE[row][4]).abs() < 1e-12,
            "row {row}: {lhs} vs {}",
            COVARIANCE[row][4]
        );
    }
}

#[test]
fn determinant_inverse_entries_and_quadratic_form_agree_with_the_reference() {
    let vector: Vec<Value> = (0..5).map(|i| cell(i, i)).collect();
    let cases = [
        ("det", linear_algebra("det", 5, json!({}))),
        (
            "inverse_entry(0, 4)",
            linear_algebra("inverse_entry", 5, json!({"row": 0, "col": 4})),
        ),
        (
            "inverse_entry(3, 3)",
            linear_algebra("inverse_entry", 5, json!({"row": 3, "col": 3})),
        ),
        (
            "quad_form",
            linear_algebra("quad_form", 5, json!({"vector": vector})),
        ),
    ];
    for (name, expression) in cases {
        close(
            production_value(&expression),
            reference_value(&expression),
            name,
        );
    }
}

#[test]
fn the_reference_matches_the_two_by_two_closed_form() {
    // A hand-computed anchor so the reference and production cannot share a slip: for
    // [[2, 1], [1, 3]], det = 5 and A^-1 = [[3, -1], [-1, 2]] / 5.
    let matrix: Vec<Value> = [2.0, 1.0, 1.0, 3.0]
        .iter()
        .map(|v| json!({"op": "constant", "value": v}))
        .collect();
    let eval = |node: Value| {
        let parsed: Expression = serde_json::from_value(node).unwrap();
        reference_evaluate_expression(&parsed, 0.0, None, CensoringLimits::NONE, &BTreeMap::new())
            .unwrap()
    };
    let node = |function: &str, extra: Value| {
        let mut node = json!({"op": "linear_algebra", "function": function, "n": 2,
                              "matrix": matrix});
        for (key, value) in extra.as_object().unwrap() {
            node[key] = value.clone();
        }
        node
    };
    assert!((eval(node("det", json!({}))) - 5.0).abs() < 1e-14);
    assert!((eval(node("inverse_entry", json!({"row": 0, "col": 1}))) + 0.2).abs() < 1e-14);
    assert!((eval(node("inverse_entry", json!({"row": 1, "col": 1}))) - 0.4).abs() < 1e-14);
}
