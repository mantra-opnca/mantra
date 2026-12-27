//! Issue #315: the first-order Gaussian law of an occasion-level plan, `V = J blockdiag(Omega,
//! Pi x K) J^T + R` with every kappa linearized at zero.
//!
//! - With one occasion per subject and `KAPPA_CL` entering `log CL` exactly as `ETA_CL` does, the
//!   law is the single-level law with `omega_CL + pi_CL` in Omega's place: the value agrees to
//!   rounding, a wrong block offset or a missing kappa sandwich does not.
//! - The score is the gradient of the value over every block, Pi's included, by central
//!   differences over the plan's own coordinate setters.
//! - The conditional and prior-moment laws, and every law on a group-level plan, are refused by
//!   name.
//!
//! `validation/first_order_gaussian` holds the independent oracle.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::linearization::LinearizationPoint;
use mantra_information::{
    first_order_gaussian_evaluation, FirstOrderBlock, FirstOrderInformationVariant, FirstOrderWant,
};
use mantra_manifolds::covariance_chart::CovarianceChart;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

const MODEL: &str =
    include_str!("../../../fixtures/one_compartment_oral_iov_formulation.model.json");
const EVENTS: &str = include_str!("../../../fixtures/one_compartment_oral_iov.events.json");

fn compile(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(events: &Value) -> SegmentedPopulation {
    let document = load_event_document(&serde_json::to_vec(events).unwrap()).unwrap();
    compile_event_document(&document.document).unwrap()
}

fn evaluate(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    point: LinearizationPoint,
    want: FirstOrderWant,
) -> mantra_types::Result<mantra_information::FirstOrderEvaluation> {
    first_order_gaussian_evaluation(
        plan,
        population,
        point,
        FirstOrderInformationVariant::Full,
        want,
        &RuntimePolicy::default(),
    )
}

fn value(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> f64 {
    evaluate(
        plan,
        population,
        LinearizationPoint::Zero,
        FirstOrderWant::Value,
    )
    .unwrap()
    .value
    .unwrap()
}

fn coordinates(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x = plan.free_fixed_coordinates();
    x.extend(plan.free_residual_log_coordinates());
    x.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    x.extend(plan.free_pi_chart_point().unwrap().coordinates().unwrap());
    x
}

fn at(plan: &ExecutableModelPlan, x: &[f64]) -> ExecutableModelPlan {
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    let o = plan.omega_coordinate_dimension();
    plan.with_free_fixed_coordinates(&x[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&x[p..p + r])
        .unwrap()
        .with_free_omega_coordinates(&x[p + r..p + r + o])
        .unwrap()
        .with_free_pi_coordinates(&x[p + r + o..])
        .unwrap()
}

/// Wrong implementations: a kappa column read at the wrong offset, Pi left out of `V`, or Pi
/// counted once per subject instead of once per occasion.
#[test]
fn one_occasion_per_subject_is_the_single_level_law_with_omega_plus_pi() {
    let model: Value = serde_json::from_str(MODEL).unwrap();
    let mut events: Value = serde_json::from_str(EVENTS).unwrap();
    // Every dose the same formulation: one pooled occasion per subject.
    for record in events["records"].as_array_mut().unwrap() {
        if record["kind"] == "dose" {
            record["tags"]["formulation"] = json!("tablet");
        }
    }
    let population = population(&events);
    let occasion = compile(&model);
    let mut single = model.clone();
    let science = &mut single["scientific_model"];
    science["random_effects"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    let pi = model["scientific_model"]["random_effects"][1]["covariance"][0][0]
        .as_f64()
        .unwrap();
    let omega = science["random_effects"][0]["covariance"][0][0]
        .as_f64()
        .unwrap();
    science["random_effects"][0]["covariance"][0][0] = json!(omega + pi);
    science["individual_parameters"][0]["expression"]["args"][1]["arg"] =
        json!({"op": "random_effect", "id": "ETA_CL"});
    let single = compile(&single);
    let want = value(&single, &population);
    let got = value(&occasion, &population);
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{got} vs {want}"
    );
    // Two occasions per subject are another law.
    let two = value(
        &occasion,
        &self::population(&serde_json::from_str(EVENTS).unwrap()),
    );
    let two_single = value(
        &single,
        &self::population(&serde_json::from_str(EVENTS).unwrap()),
    );
    assert!((two - two_single).abs() > 1e-6, "{two} vs {two_single}");
}

#[test]
fn the_score_is_the_gradient_of_the_value_on_every_block_with_pi() {
    score_is_the_gradient(
        &compile(&serde_json::from_str(MODEL).unwrap()),
        &population(&serde_json::from_str(EVENTS).unwrap()),
        1e-6,
    );
}

/// The same with a model-triggered dose whose time an occasion effect moves (issue #308): the
/// score carries the dose's timing derivative into every occasion's columns.
#[test]
fn the_score_is_the_gradient_with_model_triggered_events() {
    let mut model: Value = serde_json::from_str(include_str!(
        "../../../validation/model_events/fixtures/rescue.model.json"
    ))
    .unwrap();
    let science = &mut model["scientific_model"];
    science["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(json!({
        "id": "IOV", "effects": ["KAPPA_K", "KAPPA_T"], "covariance": [[0.04, 0.0], [0.0, 0.03]],
        "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
            "before_first_boundary": "own_occasion"}}}));
    for (i, (eta, kappa)) in [("ETA_K", "KAPPA_K"), ("ETA_T", "KAPPA_T")]
        .iter()
        .enumerate()
    {
        let parameter = ["K", "TRES"][i];
        science["individual_parameters"][i]["expression"] = json!({"op": "multiply", "args": [
            {"op": "fixed", "id": parameter}, {"op": "exp", "arg": {"op": "add", "args": [
                {"op": "random_effect", "id": eta}, {"op": "random_effect", "id": kappa}]}}]});
    }
    let mut events: Value = serde_json::from_str(include_str!(
        "../../../validation/model_events/fixtures/rescue.events.json"
    ))
    .unwrap();
    let records = events["records"].as_array_mut().unwrap();
    let mut second = records[0].clone();
    second["time"] = json!(24.0);
    second["source_row"] = json!(8);
    records.push(second);
    for (i, time) in [25.0, 28.0, 33.0].iter().enumerate() {
        let mut record = records[1].clone();
        record["time"] = json!(time);
        record["source_row"] = json!(9 + i);
        records.push(record);
    }
    score_is_the_gradient(&compile(&model), &population(&events), 1e-4);
}

fn score_is_the_gradient(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    tolerance: f64,
) {
    let evaluation = evaluate(
        plan,
        population,
        LinearizationPoint::Zero,
        FirstOrderWant::ValueScoreFisher,
    )
    .unwrap();
    assert!(evaluation.failures.is_empty(), "{:?}", evaluation.failures);
    let pi = evaluation.layout.span(FirstOrderBlock::Pi);
    assert!(!pi.is_empty());
    assert_eq!(
        evaluation.layout.parameters[pi.start],
        "pi_log_cholesky_0_0"
    );
    let score = evaluation.score.clone().unwrap();
    let x = coordinates(plan);
    assert_eq!(score.len(), x.len());
    let h = 1e-5;
    for a in 0..x.len() {
        let mut up = x.clone();
        up[a] += h;
        let mut down = x.clone();
        down[a] -= h;
        let fd =
            (value(&at(plan, &up), population) - value(&at(plan, &down), population)) / (2.0 * h);
        assert!(
            (score[a] - fd).abs() <= tolerance * fd.abs().max(1.0),
            "d/d{}: {} vs {fd}",
            evaluation.layout.parameters[a],
            score[a]
        );
    }
    let fisher = evaluation.fisher.unwrap();
    assert_eq!(fisher.parameters, evaluation.layout.parameters);
    for a in 0..x.len() {
        assert!(fisher.values[a][a] >= 0.0);
        for b in 0..x.len() {
            assert_eq!(fisher.values[a][b], fisher.values[b][a]);
        }
    }
}

#[test]
fn the_single_level_laws_and_a_group_level_plan_are_refused_by_name() {
    let plan = compile(&serde_json::from_str(MODEL).unwrap());
    let population = population(&serde_json::from_str(EVENTS).unwrap());
    let error = evaluate(
        &plan,
        &population,
        LinearizationPoint::ConditionalMode,
        FirstOrderWant::Value,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("occasion-level random effects"), "{error}");
    let group = compile(
        &serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_iv_bolus_group_only.model.json"
        ))
        .unwrap(),
    );
    let group_population = self::population(
        &serde_json::from_str(include_str!(
            "../../../fixtures/one_compartment_iv_bolus_group_iov.events.json"
        ))
        .unwrap(),
    );
    let error = evaluate(
        &group,
        &group_population,
        LinearizationPoint::Zero,
        FirstOrderWant::Value,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("group-level random effects"), "{error}");
}
