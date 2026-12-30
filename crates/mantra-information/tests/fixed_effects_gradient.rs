//! The gradient of a plan with no random effect (issue #476) is taken without the theta-by-theta
//! block no output reads. It is the derivative of the objective, it is the gradient taken beside
//! a curvature, and the jet a curvature operator shares with it still holds that block.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient_cached_shared, HessianVectorScope,
    PopulationLaplaceHessianVectorOperator, ThirdOrderJetMemo,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math::exp;
use serde_json::{json, Value};

const MODEL: &[u8] = include_bytes!("../../../fixtures/generic_ode_multi_route.model.json");
const EVENTS: &[u8] = include_bytes!("../../../fixtures/generic_ode_multi_route.events.json");

/// `expression` with every random effect at zero.
fn without_effects(expression: &mut Value) {
    match expression {
        Value::Object(node) if node.get("op") == Some(&json!("random_effect")) => {
            *expression = json!({"op": "constant", "value": 0.0});
        }
        Value::Object(node) => node.values_mut().for_each(without_effects),
        Value::Array(items) => items.iter_mut().for_each(without_effects),
        _ => {}
    }
}

/// The fixture without its random effects, the parameter `id` scaled by `exp(step)`.
fn plan(id: &str, step: f64) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(MODEL).unwrap();
    let model = &mut document["scientific_model"];
    model["random_effects"] = json!([]);
    without_effects(&mut model["individual_parameters"]);
    for parameter in model["parameters"].as_array_mut().unwrap() {
        if parameter["id"] == *id {
            parameter["value"] = json!(parameter["value"].as_f64().unwrap() * exp(step));
        }
    }
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    compile_event_document(&load_event_document(EVENTS).unwrap().document).unwrap()
}

fn gradient(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    jets: Option<&ThirdOrderJetMemo>,
) -> (Vec<String>, Vec<f64>) {
    let out = population_laplace_nll_implicit_adjoint_gradient_cached_shared(
        plan,
        population,
        &RuntimePolicy::default(),
        None,
        jets,
    )
    .unwrap();
    assert!(out.failed_subjects.is_empty());
    (
        out.gradient.gradient.parameters,
        out.gradient.gradient.values,
    )
}

#[test]
fn the_gradient_without_random_effects_is_the_objectives_and_the_shared_ones() {
    let (here, population) = (plan("", 0.0), population());
    assert_eq!(here.eta_dimension(), 0);
    let (names, alone) = gradient(&here, &population, None);
    let (_, shared) = gradient(&here, &population, Some(&ThirdOrderJetMemo::new()));
    assert_eq!(names.len(), here.model.parameters.len());
    for ((name, a), b) in names.iter().zip(&alone).zip(&shared) {
        assert_eq!(a.to_bits(), b.to_bits(), "{name}: {a} against {b}");
    }
    let value = |id: &str, step: f64| {
        mantra_engine::evaluate_population(&plan(id, step), &population, &RuntimePolicy::default())
            .unwrap()
            .objective
            .unwrap()
    };
    let h = 1e-4;
    let largest = alone.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
    assert!(largest > 1.0, "a gradient at rest shows nothing: {alone:?}");
    for (parameter, (name, g)) in here.model.parameters.iter().zip(names.iter().zip(&alone)) {
        let id = parameter.id.0.as_str();
        assert!(name.contains(id), "{name} is not {id}");
        let difference = (value(id, h) - value(id, -h)) / (2.0 * h);
        assert!(
            (g - difference).abs() < 1e-5 * largest,
            "{name}: {g} against {difference}"
        );
    }
}

/// Fails where the gradient leaves a jet without its theta-by-theta block in the memo.
#[test]
fn the_jet_shared_with_the_curvature_keeps_its_second_order_block() {
    let (here, population) = (plan("", 0.0), population());
    let policy = RuntimePolicy::default();
    let jets = ThirdOrderJetMemo::new();
    let (names, _) = gradient(&here, &population, Some(&jets));
    let product = |jets: Option<&ThirdOrderJetMemo>, k: usize| {
        let operator = PopulationLaplaceHessianVectorOperator::new_with_scope_shared(
            &here,
            &population,
            &policy,
            None,
            HessianVectorScope::JointRtrOrder,
            jets,
        )
        .unwrap();
        let mut v = vec![0.0; names.len()];
        v[k] = 1.0;
        operator
            .apply_with_logdet_directional_trace(&v)
            .unwrap()
            .hvp
    };
    let mut read = false;
    for k in 0..names.len() {
        let own = product(None, k);
        read |= own.iter().any(|x| x.abs() > 1e-3);
        assert_eq!(product(Some(&jets), k), own, "column {k}");
    }
    assert!(read, "a curvature of zero shows nothing");
}
