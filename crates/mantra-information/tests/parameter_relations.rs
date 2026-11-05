//! Issue #98: a theta relation is the model it lowers to.
//!
//! A model declaring a parameter relation is compared with the same model written by hand, its
//! dependent replaced by the relation's expression of the source and auxiliary: the population
//! objective, the exact Laplace gradient and its Hessian agree bit for bit, over every kind and
//! domain form, a vector factor, and a chain of relations. A naive lowering that kept the dependent
//! as its own coordinate would add a coordinate and fail every comparison.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::evaluate_population;
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

const MODEL: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");
const EVENTS: &str = include_str!("../../../fixtures/one_compartment_oral.events.json");

fn population() -> SegmentedPopulation {
    compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap()
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn parameter(id: &str, value: f64, unit: &str, domain: Value) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": "structural"})
}

/// The fixture with `Ka` read as `fixed(KA_DEP)`, the parameters `extra` added after the
/// fixture's own, and `relations` declared.
fn with_relation(extra: &[Value], relations: Value, ka_reads: Value) -> Value {
    let mut document: Value = serde_json::from_str(MODEL).unwrap();
    let model = &mut document["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["id"] != "Ka");
    parameters.extend(extra.iter().cloned());
    model["individual_parameters"][2]["expression"]["args"][0] = ka_reads;
    if !relations.as_array().unwrap().is_empty() {
        model["parameter_relations"] = relations;
    }
    document
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn assert_same_model(related: &Value, by_hand: &Value) {
    let related = compile(related);
    let by_hand = compile(by_hand);
    assert_eq!(related.fixed_parameter_ids, by_hand.fixed_parameter_ids);
    let population = population();
    let objective = |plan: &ExecutableModelPlan| {
        evaluate_population(plan, &population, &policy())
            .unwrap()
            .objective
            .unwrap()
    };
    assert_eq!(objective(&related).to_bits(), objective(&by_hand).to_bits());
    let (gradient_r, hessian_r) =
        population_laplace_nll_implicit_function_theorem_closure(&related, &population, &policy())
            .unwrap();
    let (gradient_h, hessian_h) =
        population_laplace_nll_implicit_function_theorem_closure(&by_hand, &population, &policy())
            .unwrap();
    assert_eq!(
        gradient_r.gradient.parameters,
        gradient_h.gradient.parameters
    );
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&gradient_r.gradient.values),
        bits(&gradient_h.gradient.values)
    );
    assert_eq!(
        serde_json::to_value(&hessian_r.information.values).unwrap(),
        serde_json::to_value(&hessian_h.information.values).unwrap()
    );
}

fn one_plus(x: Value) -> Value {
    json!({"op": "add", "args": [{"op": "constant", "value": 1.0}, x]})
}

#[test]
fn a_ratio_ordering_is_the_model_it_lowers_to() {
    // Ka = KA_REF (1 + D) with KA_REF = 0.8, D = 0.5: 1.2, the fixture's own value.
    let extra = [
        parameter("KA_DEP", 1.2, "1/h", json!("positive")),
        parameter("KA_REF", 0.8, "1/h", json!("positive")),
        parameter("D_KA", 0.5, "1", json!("positive")),
    ];
    for (kind, gap) in [("gt", "positive"), ("ge", "nonnegative")] {
        let mut extra = extra.clone();
        extra[2]["domain"] = json!(gap);
        let related = with_relation(
            &extra,
            json!([{"id": "R", "kind": kind, "dependent": ["KA_DEP"], "source": ["KA_REF"],
                    "auxiliary": "D_KA", "form": "ratio"}]),
            fixed("KA_DEP"),
        );
        let by_hand = with_relation(
            &extra[1..],
            json!([]),
            json!({"op": "multiply", "args": [fixed("KA_REF"), one_plus(fixed("D_KA"))]}),
        );
        assert_same_model(&related, &by_hand);
    }
}

#[test]
fn a_downward_ratio_and_a_difference_are_the_models_they_lower_to() {
    let lt = with_relation(
        &[
            parameter("KA_DEP", 1.2, "1/h", json!("positive")),
            parameter("KA_REF", 1.8, "1/h", json!("positive")),
            parameter("D_KA", 0.5, "1", json!("positive")),
        ],
        json!([{"id": "R", "kind": "lt", "dependent": ["KA_DEP"], "source": ["KA_REF"],
                "auxiliary": "D_KA", "form": "ratio"}]),
        fixed("KA_DEP"),
    );
    let lt_by_hand = with_relation(
        &[
            parameter("KA_REF", 1.8, "1/h", json!("positive")),
            parameter("D_KA", 0.5, "1", json!("positive")),
        ],
        json!([]),
        json!({"op": "divide", "numerator": fixed("KA_REF"), "denominator": one_plus(fixed("D_KA"))}),
    );
    assert_same_model(&lt, &lt_by_hand);
    let gt = with_relation(
        &[
            parameter("KA_DEP", 1.2, "1/h", json!("positive")),
            parameter("KA_REF", 0.9, "1/h", json!("positive")),
            parameter("D_KA", 0.3, "1/h", json!("positive")),
        ],
        json!([{"id": "R", "kind": "gt", "dependent": ["KA_DEP"], "source": ["KA_REF"],
                "auxiliary": "D_KA", "form": "difference"}]),
        fixed("KA_DEP"),
    );
    let gt_by_hand = with_relation(
        &[
            parameter("KA_REF", 0.9, "1/h", json!("positive")),
            parameter("D_KA", 0.3, "1/h", json!("positive")),
        ],
        json!([]),
        json!({"op": "add", "args": [fixed("KA_REF"), fixed("D_KA")]}),
    );
    assert_same_model(&gt, &gt_by_hand);
}

#[test]
fn a_chain_of_relations_lowers_from_its_root() {
    // KA_REF < KA_MID < KA_DEP, each by its own ratio gap.
    let related = with_relation(
        &[
            parameter("KA_DEP", 1.2, "1/h", json!("positive")),
            parameter("KA_MID", 0.8, "1/h", json!("positive")),
            parameter("KA_REF", 0.5, "1/h", json!("positive")),
            parameter("D_TOP", 0.5, "1", json!("positive")),
            parameter("D_LOW", 0.6, "1", json!("positive")),
        ],
        // Declared top first: the order of declaration does not matter.
        json!([
            {"id": "TOP", "kind": "gt", "dependent": ["KA_DEP"], "source": ["KA_MID"],
             "auxiliary": "D_TOP", "form": "ratio"},
            {"id": "LOW", "kind": "gt", "dependent": ["KA_MID"], "source": ["KA_REF"],
             "auxiliary": "D_LOW", "form": "ratio"}
        ]),
        fixed("KA_DEP"),
    );
    let mid = json!({"op": "multiply", "args": [fixed("KA_REF"), one_plus(fixed("D_LOW"))]});
    let by_hand = with_relation(
        &[
            parameter("KA_REF", 0.5, "1/h", json!("positive")),
            parameter("D_TOP", 0.5, "1", json!("positive")),
            parameter("D_LOW", 0.6, "1", json!("positive")),
        ],
        json!([]),
        json!({"op": "multiply", "args": [mid, one_plus(fixed("D_TOP"))]}),
    );
    assert_same_model(&related, &by_hand);
}

#[test]
fn a_vector_factor_shares_one_coordinate() {
    // [CL, V] = F [CL_REF, V_REF]: one factor for two dependents.
    let mut document: Value = serde_json::from_str(MODEL).unwrap();
    let model = &mut document["scientific_model"];
    model["parameters"].as_array_mut().unwrap().extend([
        parameter("CL_REF", 2.0, "L/h", json!("positive")),
        parameter("V_REF", 10.0, "L", json!("positive")),
        parameter("F", 2.0, "1", json!("positive")),
    ]);
    model["parameter_relations"] = json!([{"id": "SCALE", "kind": "factor",
        "dependent": ["CL", "V"], "source": ["CL_REF", "V_REF"], "auxiliary": "F"}]);
    let related = document.clone();
    let model = &mut document["scientific_model"];
    model.as_object_mut().unwrap().remove("parameter_relations");
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "CL" && p["id"] != "V");
    for (index, source) in [(0, "CL_REF"), (1, "V_REF")] {
        model["individual_parameters"][index]["expression"]["args"][0] =
            json!({"op": "multiply", "args": [fixed(source), fixed("F")]});
    }
    let plan = compile(&related);
    assert_eq!(
        plan.fixed_parameter_ids
            .iter()
            .map(|id| id.0.as_str())
            .collect::<Vec<_>>(),
        ["Ka", "CL_REF", "V_REF", "F"]
    );
    assert_same_model(&related, &document);
}
