//! A time-invariant covariate a `generic_ode` right-hand side reads reaches every derivative order
//! of the solve once the plan is bound to the subject, and an unbound plan is refused by name
//! (issue #34). The right-hand side runs inside the integrator's closures, which cannot return an
//! error: before the check a plan the caller had not bound reported a nonlinear solver failure at
//! `t = 0` from every sensitivity solve, while its value-only solve (which binds itself) worked.

use mantra_engine::covariates::bind_subject_covariates;
use mantra_engine::{
    conditional_nll_gradient, conditional_nll_joint_higher_order_derivatives,
    simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use serde_json::{json, Value};

const CP: f64 = 1.5;

/// The PD child of `validation/model_composition`'s `pkpd_irm`, whose derivatives read the
/// covariate `CP` directly; with `literal`, every `CP` leaf is the number it is bound to.
fn plan(literal: bool) -> ExecutableModelPlan {
    fn replace(node: &mut Value) {
        match node {
            Value::Object(map) if map.get("op") == Some(&json!("covariate")) => {
                *node = json!({"op": "constant", "value": CP});
            }
            Value::Object(map) => map.values_mut().for_each(replace),
            Value::Array(items) => items.iter_mut().for_each(replace),
            _ => {}
        }
    }
    let root = format!("{}/../..", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(format!(
        "{root}/validation/model_composition/fixtures/pd_irm.model.json"
    ))
    .unwrap();
    let mut model: Value = serde_json::from_slice(&bytes).unwrap();
    if literal {
        replace(&mut model["scientific_model"]["components"]);
        model["scientific_model"]
            .as_object_mut()
            .unwrap()
            .remove("interface");
    }
    load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject() -> mantra_data::SubjectEvents {
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "CP", "value": {"type": "numeric", "unit": "mg/L"},
                        "missingness": {"policy": "forbidden"}}],
        "records": [
            {"subject": "s", "time": 0.0, "order": null, "source_row": 0,
             "kind": "covariate_value", "covariate": "CP", "value": CP},
            {"subject": "s", "time": 2.0, "order": null, "source_row": 1,
             "kind": "observation", "value": 25.0},
            {"subject": "s", "time": 8.0, "order": null, "source_row": 2,
             "kind": "observation", "value": 20.0}]});
    let document = mantra_data::load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

#[test]
fn a_bound_covariate_reaches_every_derivative_order_and_an_unbound_one_is_named() {
    let subject = subject();
    let solver = GenericOdeSolverPolicy::default();
    let eta = [0.1];
    let unbound = plan(false);
    for error in [
        simulate_subject_with_sensitivities(&unbound, &subject, &eta, solver).err(),
        conditional_nll_gradient(&unbound, &subject, &eta, solver).err(),
        conditional_nll_joint_higher_order_derivatives(
            &unbound,
            &subject,
            &eta,
            GradingPolicy::Dense,
            solver,
        )
        .err(),
    ] {
        let message = error.expect("an unbound plan is refused").to_string();
        assert!(message.contains("unresolved covariate CP"), "{message}");
    }

    let bound = bind_subject_covariates(&unbound, &subject)
        .unwrap()
        .unwrap();
    let literal = plan(true);
    let (value, gradient) = conditional_nll_gradient(&bound, &subject, &eta, solver).unwrap();
    let (literal_value, literal_gradient) =
        conditional_nll_gradient(&literal, &subject, &eta, solver).unwrap();
    assert_eq!(value, literal_value);
    assert_eq!(gradient, literal_gradient);
    let higher = conditional_nll_joint_higher_order_derivatives(
        &bound,
        &subject,
        &eta,
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    let literal_higher = conditional_nll_joint_higher_order_derivatives(
        &literal,
        &subject,
        &eta,
        GradingPolicy::Dense,
        solver,
    )
    .unwrap();
    assert_eq!(higher.value, literal_higher.value);
}
