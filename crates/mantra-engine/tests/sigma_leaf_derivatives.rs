//! Issue #97, stage 2: a `sigma` leaf in an individual-parameter expression makes the structural
//! prediction a function of a residual coordinate. The plain Laplace derivative chain must carry
//! that dependence at every order, checked here against central differences of the value (second
//! order) and of the next-lower analytic order (third and fourth), on a model whose CL and V both
//! read a residual parameter and whose endpoint owns two residual parameters, so a shadow axis
//! folded onto the wrong residual coordinate cannot pass.

use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::{
    conditional_nll, conditional_nll_joint_gradient_hessian,
    conditional_nll_joint_hessian_vector_jet, conditional_nll_joint_higher_order_derivatives,
    conditional_nll_joint_third_order_derivatives,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy, HigherOrderDual,
};
use serde_json::{json, Value};

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn document(cl_reads: Value, v_reads: Value) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "sigma-leaf-derivatives",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.05, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"},
                {"id": "SIGMA_PROP", "value": 0.2, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V"], "covariance": [[0.09, 0.0], [0.0, 0.05]]}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
                    cl_reads]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "V"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}},
                    v_reads]}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "conc", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(serde_json::to_vec(document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

fn sigma(id: &str, form: &str) -> Value {
    json!({"op": "sigma", "id": id, "form": form})
}

/// `CL_i` reads `exp(3 * SIGMA_PROP)` (scale form); `V_i` reads `1 + 5 * SIGMA_ADD^2` (variance
/// form) — a different residual coordinate and a nonlinear (squared) read.
fn plan() -> ExecutableModelPlan {
    compile(&document(
        json!({"op": "exp", "arg": {"op": "multiply", "args": [
            {"op": "constant", "value": 3.0}, sigma("SIGMA_PROP", "scale")]}}),
        json!({"op": "add", "args": [
            {"op": "constant", "value": 1.0},
            {"op": "multiply", "args": [{"op": "constant", "value": 5.0}, sigma("SIGMA_ADD", "variance")]}]}),
    ))
}

fn subject() -> SubjectEvents {
    let records = r#"{"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0},
        {"subject":"s1","time":1.0,"order":null,"source_row":1,"kind":"observation","value":4.1},
        {"subject":"s1","time":3.0,"order":null,"source_row":2,"kind":"observation","value":2.7},
        {"subject":"s1","time":6.0,"order":null,"source_row":3,"kind":"observation","value":1.4}"#;
    let document: Value = serde_json::from_str(&format!(
        r#"{{"schema_version":"mantra.events/v1alpha5","records":[{records}]}}"#
    ))
    .unwrap();
    let loaded = load_event_document(serde_json::to_vec(&document).unwrap().as_slice()).unwrap();
    let population: SegmentedPopulation = compile_event_document(&loaded.document).unwrap();
    population.subjects.into_iter().next().unwrap()
}

/// `plan` moved to the joint `[fixed_log; residual_log]` coordinate `x[..p + r]`.
fn moved(plan: &ExecutableModelPlan, x: &[f64]) -> ExecutableModelPlan {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    plan.with_fixed_log_coordinates(&x[..p])
        .and_then(|m| m.with_residual_log_coordinates(&x[p..p + r]))
        .unwrap()
}

fn base_point(plan: &ExecutableModelPlan, eta: &[f64]) -> Vec<f64> {
    let mut x = plan.fixed_log_coordinates();
    x.extend(plan.residual_log_coordinates());
    x.extend_from_slice(eta);
    x
}

const ETA: [f64; 2] = [0.12, -0.08];

#[test]
fn the_plan_reads_the_residual_coordinates_it_names() {
    let plan = plan();
    // residual order is the endpoint likelihood's field order: SIGMA_ADD, SIGMA_PROP.
    assert_eq!(plan.structural_sigma_reads(), vec![0, 1]);
}

#[test]
fn joint_gradient_and_hessian_match_finite_differences_including_the_sigma_axes() {
    let plan = plan();
    let subject = subject();
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let x0 = base_point(&plan, &ETA);
    let (_, gradient, hessian) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, solver()).unwrap();
    let objective = |x: &[f64]| {
        let m = moved(&plan, x);
        conditional_nll(&m, &subject, &x[p + r..], solver()).map_err(|e| e.to_string())
    };
    let (fd_gradient, fd_hessian) =
        mantra_reference::finite_difference_gradient_hessian(&x0, 1e-4, &objective).unwrap();
    for (i, (a, b)) in gradient.iter().zip(&fd_gradient).enumerate() {
        assert!(
            (a - b).abs() < 1e-4 * a.abs().max(1.0),
            "gradient[{i}]: {a} vs {b}"
        );
    }
    for (i, (row_a, row_b)) in hessian.iter().zip(&fd_hessian).enumerate() {
        for (j, (a, b)) in row_a.iter().zip(row_b).enumerate() {
            assert!(
                (a - b).abs() < 1e-3 * a.abs().max(1.0),
                "hessian[{i}][{j}]: {a} vs {b}"
            );
        }
    }
}

#[test]
fn a_constant_sigma_seed_would_fail_the_same_check() {
    // The plan with the sigma reads replaced by their literal values has the same objective at the
    // base point but no dependence on the residual coordinates through the prediction; its
    // residual-row gradient must differ from the leaf plan's, so the check above discriminates.
    let leaf = plan();
    let literal = compile(&document(
        json!({"op": "exp", "arg": {"op": "multiply", "args": [
            {"op": "constant", "value": 3.0}, {"op": "constant", "value": 0.2}]}}),
        json!({"op": "add", "args": [
            {"op": "constant", "value": 1.0},
            {"op": "multiply", "args": [{"op": "constant", "value": 5.0}, {"op": "constant", "value": 0.0025}]}]}),
    ));
    let subject = subject();
    let (v_leaf, g_leaf, _) =
        conditional_nll_joint_gradient_hessian(&leaf, &subject, &ETA, solver()).unwrap();
    let (v_lit, g_lit, _) =
        conditional_nll_joint_gradient_hessian(&literal, &subject, &ETA, solver()).unwrap();
    assert!((v_leaf - v_lit).abs() < 1e-12);
    let p = leaf.fixed_parameter_ids.len();
    assert!((g_leaf[p] - g_lit[p]).abs() > 1e-3);
    assert!((g_leaf[p + 1] - g_lit[p + 1]).abs() > 1e-3);
}

fn dual_at(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    x: &[f64],
    order: u8,
) -> HigherOrderDual {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let m = moved(plan, x);
    if order == 3 {
        conditional_nll_joint_third_order_derivatives(
            &m,
            subject,
            &x[p + r..],
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap()
    } else {
        conditional_nll_joint_higher_order_derivatives(
            &m,
            subject,
            &x[p + r..],
            GradingPolicy::Dense,
            solver(),
        )
        .unwrap()
    }
}

#[test]
fn third_and_fourth_order_tensors_match_finite_differences_of_the_next_lower_order() {
    let plan = plan();
    let subject = subject();
    let n = base_point(&plan, &ETA).len();
    let x0 = base_point(&plan, &ETA);
    let d4 = dual_at(&plan, &subject, &x0, 4);
    let h = 1e-4;
    for l in 0..n {
        let shifted = |sign: f64| {
            let mut x = x0.clone();
            x[l] += sign * h;
            x
        };
        let up = dual_at(&plan, &subject, &shifted(1.0), 4);
        let dn = dual_at(&plan, &subject, &shifted(-1.0), 4);
        for i in 0..n {
            for j in i..n {
                // third order: d(d2[i][j])/dx_l
                let fd2 = (up.d2[i][j] - dn.d2[i][j]) / (2.0 * h);
                let a = d4.d3[[i, j, l]];
                assert!(
                    (a - fd2).abs() < 1e-4 * a.abs().max(1.0),
                    "d3[{i},{j},{l}]: {a} vs {fd2}"
                );
                for k in j..n {
                    let fd3 = (up.d3[[i, j, k]] - dn.d3[[i, j, k]]) / (2.0 * h);
                    let a = d4.d4[[i, j, k, l]];
                    assert!(
                        (a - fd3).abs() < 1e-3 * a.abs().max(1.0),
                        "d4[{i},{j},{k},{l}]: {a} vs {fd3}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_hessian_vector_jet_contracts_the_ordinary_tensor_against_the_direction() {
    let plan = plan();
    let subject = subject();
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let q = ETA.len();
    let direction: Vec<f64> = (0..p + r).map(|i| 0.3 + 0.2 * i as f64).collect();
    let jet = conditional_nll_joint_hessian_vector_jet(&plan, &subject, &ETA, &direction, solver())
        .unwrap();
    let x0 = base_point(&plan, &ETA);
    let dense = dual_at(&plan, &subject, &x0, 4);
    let t = p + r + q;
    for e in 0..q {
        let eta_axis = p + r + e;
        let expected: f64 = (0..p + r)
            .map(|c| direction[c] * dense.d2[eta_axis][c])
            .sum();
        let actual = jet.d2[eta_axis][t];
        assert!(
            (actual - expected).abs() < 1e-8 * expected.abs().max(1.0),
            "{actual} vs {expected}"
        );
    }
    // A direction component along a residual coordinate reaches the jet through the shadow axis.
    let expected_third: f64 = (0..p + r)
        .map(|c| direction[c] * dense.d3[[p + r, p + r + 1, c]])
        .sum();
    let actual_third = jet.d3[[p + r, p + r + 1, t]];
    assert!(
        (actual_third - expected_third).abs() < 1e-8 * expected_third.abs().max(1.0),
        "{actual_third} vs {expected_third}"
    );
}
