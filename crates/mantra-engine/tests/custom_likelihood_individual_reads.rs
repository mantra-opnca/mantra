//! Issue #402: a `custom` likelihood that reads an individual parameter. The compiler accepted the leaf, but the
//! engine scores a record from its prediction, its state and the likelihood's own parameters, so it
//! failed at run time with "unresolved individual parameter". Compilation now holds the parameter as
//! a constant state of the `generic_ode` and the likelihood reads it on the record. The value is
//! checked against a hand computation from the subject's predictions and the parameter computed
//! from its definition, the derivatives against finite differences, and the refusal by name.

#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::{
    conditional_nll, conditional_nll_gradient_hessian, conditional_nll_joint_gradient_hessian,
    simulate_subject,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use serde_json::{json, Value};

const ETA: [f64; 3] = [0.1, -0.2, 0.15];

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

/// The Poisson fixture with a custom Poisson NLL whose mean is `C * <individual>`, the prediction
/// scaled by a dimensionless individual parameter (`SV_i = exp(ETA_V)`, the individual volume over
/// the typical one, by default).
fn document(individual: &str) -> Value {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
    ))
    .unwrap();
    document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "SV_i", "unit": {"symbol": "1"},
            "expression": {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}}));
    let lambda = json!({"op": "multiply", "args": [{"op": "prediction"},
        {"op": "individual", "id": individual}]});
    document["scientific_model"]["endpoints"][0]["likelihood"] = json!({
        "kind": "custom", "parameters": [],
        "observed_nll": {"op": "subtract", "left": lambda,
            "right": {"op": "multiply", "args": [{"op": "observation"},
                {"op": "log", "arg": lambda}]}}});
    document
}

fn compile(document: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(document).unwrap())?
        .package
        .compile()
}

fn subject() -> SubjectEvents {
    let document = load_event_document(include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
    ))
    .unwrap()
    .document;
    compile_event_document(&document).unwrap().subjects[0].clone()
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() < tolerance * (1.0 + a.abs().max(b.abs()))
}

#[test]
fn the_value_is_the_poisson_nll_at_the_individual_scale() {
    let plan = compile(&document("SV_i")).unwrap();
    let subject = subject();
    let predictions = simulate_subject(&plan, &subject, &ETA, solver()).unwrap();
    // `SV_i = exp(ETA_V)`, computed here from its definition.
    let scale = math::exp(ETA[1]);
    let expected: f64 = predictions
        .iter()
        .filter_map(|p| p.observation.map(|y| (p.prediction, y)))
        .map(|(c, y)| c * scale - y * math::ln(c * scale))
        .sum();
    assert!(expected.is_finite() && predictions.iter().any(|p| p.observation.is_some()));
    // The conditional NLL adds the random-effect prior; the same model scoring nothing gives it.
    let prior = {
        let mut silent = document("SV_i");
        silent["scientific_model"]["endpoints"][0]["likelihood"]["observed_nll"] =
            json!({"op": "constant", "value": 0.0});
        conditional_nll(&compile(&silent).unwrap(), &subject, &ETA, solver()).unwrap()
    };
    let value = conditional_nll(&plan, &subject, &ETA, solver()).unwrap();
    assert!(
        close(value - prior, expected, 1e-9),
        "{} vs hand {expected}",
        value - prior
    );
    // The individual parameter is read at the subject's effect, not frozen at its typical value.
    let other = conditional_nll(&plan, &subject, &[ETA[0], 0.3, ETA[2]], solver()).unwrap();
    assert!((value - other).abs() > 1e-3);
}

#[test]
fn the_derivatives_match_finite_differences() {
    let plan = compile(&document("SV_i")).unwrap();
    let subject = subject();
    let p = plan.fixed_parameter_ids.len();
    let mut x: Vec<f64> = plan
        .fixed_parameter_values()
        .iter()
        .map(|(_, v)| math::ln(*v))
        .collect();
    x.extend(ETA);
    let objective = |y: &[f64]| {
        let moved = plan.with_fixed_log_coordinates(&y[..p]).unwrap();
        conditional_nll(&moved, &subject, &y[p..], solver()).unwrap()
    };
    let (value, gradient, hessian) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, solver()).unwrap();
    assert!(close(value, objective(&x), 1e-12));
    let shifted = |i: usize, hi: f64, j: usize, hj: f64| {
        let mut y = x.clone();
        y[i] += hi;
        y[j] += hj;
        objective(&y)
    };
    let h = 1e-5;
    for i in 0..x.len() {
        let fd = (shifted(i, h, i, 0.0) - shifted(i, -h, i, 0.0)) / (2.0 * h);
        assert!(
            close(fd, gradient[i], 1e-6),
            "gradient[{i}] fd {fd} ad {}",
            gradient[i]
        );
    }
    let h = 1e-4;
    for i in 0..x.len() {
        for j in 0..=i {
            let fd = (shifted(i, h, j, h) - shifted(i, h, j, -h) - shifted(i, -h, j, h)
                + shifted(i, -h, j, -h))
                / (4.0 * h * h);
            assert!(
                close(fd, hessian[i][j], 1e-4),
                "hessian[{i}][{j}] fd {fd} ad {}",
                hessian[i][j]
            );
        }
    }
    let (_, eta_gradient, eta_hessian) =
        conditional_nll_gradient_hessian(&plan, &subject, &ETA, solver()).unwrap();
    for a in 0..ETA.len() {
        assert!(close(eta_gradient[a], gradient[p + a], 1e-10));
        for b in 0..ETA.len() {
            assert!(close(eta_hessian[a][b], hessian[p + a][p + b], 1e-10));
        }
    }
}

#[test]
fn an_individual_parameter_that_reads_time_is_refused_by_name() {
    let mut document = document("GROW_i");
    document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(
            json!({"id": "GROW_i", "unit": {"symbol": "1"}, "expression": {"op": "multiply",
            "args": [{"op": "individual", "id": "SV_i"},
                {"op": "exp", "arg": {"op": "multiply", "args": [
                    {"op": "divide", "numerator": {"op": "fixed", "id": "Ka"},
                        "denominator": {"op": "constant", "value": 100.0}},
                    {"op": "time", "unit": {"symbol": "h"}}]}}]}}),
        );
    let error = compile(&document).unwrap_err().to_string();
    assert!(
        error.contains("reads individual parameter GROW_i, which reads time"),
        "{error}"
    );
}

/// A structural parameter read through `fixed` is held the same way, by a synthetic individual
/// parameter: `C * SV_i * V / V` scores what `C * SV_i` does, and the fixed `V`'s two reads cancel
/// in the value while its log coordinate still reaches the prediction.
#[test]
fn a_structural_parameter_read_through_fixed_is_held_like_an_individual_one() {
    let base = compile(&document("SV_i")).unwrap();
    let mut through_fixed = document("SV_i");
    let ratio = json!({"op": "divide", "numerator": {"op": "fixed", "id": "V"},
        "denominator": {"op": "fixed", "id": "V"}});
    for side in ["left", "right"] {
        let lambda = if side == "left" {
            &mut through_fixed["scientific_model"]["endpoints"][0]["likelihood"]["observed_nll"]
                ["left"]
        } else {
            &mut through_fixed["scientific_model"]["endpoints"][0]["likelihood"]["observed_nll"]
                ["right"]["args"][1]["arg"]
        };
        lambda["args"].as_array_mut().unwrap().push(ratio.clone());
    }
    let plan = compile(&through_fixed).unwrap();
    let subject = subject();
    let a = conditional_nll(&base, &subject, &ETA, solver()).unwrap();
    let b = conditional_nll(&plan, &subject, &ETA, solver()).unwrap();
    assert!(close(a, b, 1e-12), "{a} vs {b}");
    let (_, ga, _) =
        conditional_nll_joint_gradient_hessian(&base, &subject, &ETA, solver()).unwrap();
    let (_, gb, _) =
        conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, solver()).unwrap();
    for i in 0..ga.len() {
        assert!(
            close(ga[i], gb[i], 1e-9),
            "gradient[{i}] {} vs {}",
            ga[i],
            gb[i]
        );
    }
}

#[test]
fn a_fisher_weight_that_reads_a_subject_level_value_is_refused_by_name() {
    let mut document = document("SV_i");
    document["scientific_model"]["endpoints"][0]["likelihood"]["fisher_weight"] = json!({"op": "divide", "numerator": {"op": "individual", "id": "SV_i"},
            "denominator": {"op": "prediction"}});
    let error = compile(&document).unwrap_err().to_string();
    assert!(
        error.contains("fisher_weight reads SV_i, a subject-level value"),
        "{error}"
    );
}
