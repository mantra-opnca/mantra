//! A subject's gradient under a population mixture where a class gives its records no density: the
//! class is left out of the sum over classes with its weight kept, so the mixture's term is the
//! other class's plus `-ln` of that class's weight. Read as a failure, the subject would have no
//! value; with the weights renormalized over the classes left, the weight's term would vanish.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::subject_gradient::PopulationPoint;
use mantra_information::SubjectGradientProgram;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use serde_json::{json, Value};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/posterior_sbc/fixtures/iv_bolus.model.json"
);

fn bolus() -> Value {
    serde_json::from_slice(&std::fs::read(MODEL).unwrap()).unwrap()
}

fn compiled(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The IV bolus with a clearance of each class, the weights 0.25 and 0.75 estimated.
fn mixture(slow: f64, fast: f64) -> ExecutableModelPlan {
    let mut model = bolus();
    let scientific = &mut model["scientific_model"];
    let parameters = scientific["parameters"].as_array_mut().unwrap();
    let mut other = parameters[0].clone();
    (parameters[0]["id"], parameters[0]["value"]) = (json!("CL_SLOW"), json!(slow));
    (other["id"], other["value"]) = (json!("CL_FAST"), json!(fast));
    parameters.insert(1, other);
    scientific["individual_parameters"][0]["expression"]["args"][0] = json!({
        "op": "mixture_condition", "mixture": "COHORT", "equal_to": "SLOW",
        "then": {"op": "fixed", "id": "CL_SLOW"},
        "otherwise": {"op": "fixed", "id": "CL_FAST"}});
    scientific["population_mixture"] = json!({"id": "COHORT",
        "classes": [{"id": "SLOW"}, {"id": "FAST"}],
        "weights": {"kind": "fit", "initial": [0.25, 0.75]}});
    compiled(&model)
}

/// 100 mg at time zero into 20 L, with samples at 1 h and 12 h.
fn population() -> SegmentedPopulation {
    let mut records = vec![
        json!({"subject": "s1", "time": 0.0, "order": 0, "source_row": 0,
        "kind": "dose", "administration": "iv", "amount": 100.0}),
    ];
    for (row, (time, value)) in [(1.0, 4.0), (12.0, 0.5)].into_iter().enumerate() {
        records.push(json!({"subject": "s1", "time": time, "order": null,
            "source_row": row + 1, "kind": "observation", "value": value}));
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

#[test]
fn a_class_with_no_density_leaves_the_other_with_its_own_weight() {
    let population = population();
    let subject = &population.subjects[0];
    let solver = GenericOdeSolverPolicy::default();
    let w = [0.3, -0.2];
    // At CL = 800 the prediction at 12 h is near 1e-208 and its variance is zero, far from 0.5.
    let both = mixture(4.0, 800.0);
    let point = PopulationPoint::new(&both, None, solver).unwrap();
    let at = point.subject(subject).unwrap();
    let mixed = at
        .joint_gradient(&w, &mut SubjectGradientProgram::default())
        .unwrap();

    let alone = compiled(&bolus());
    let alone_point = PopulationPoint::new(&alone, None, solver).unwrap();
    let one = alone_point.subject(subject).unwrap();
    let slow = one
        .joint_gradient(&w, &mut SubjectGradientProgram::default())
        .unwrap();
    let weight = -math::ln(0.25);
    let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-10 * (1.0 + b.abs()), "{a} vs {b}");
    close(mixed.conditional_nll, slow.conditional_nll + weight);
    for (a, b) in mixed.latent_gradient.iter().zip(&slow.latent_gradient) {
        close(*a, *b);
    }
    // The other class's clearance moves nothing, and the weight's coordinate has
    // `-d ln(pi) / d logit = -(1 - pi)`.
    let mut theta = mixed.theta_gradient.clone();
    close(theta.pop().unwrap(), -0.75);
    assert_eq!(theta.remove(1), 0.0);
    assert_eq!(theta.len(), slow.theta_gradient.len());
    for (a, b) in theta.iter().zip(&slow.theta_gradient) {
        close(*a, *b);
    }

    // The two reads that hold the shared parameters give the same numbers.
    let (value, gradient) = at.latent_gradient(&w).unwrap();
    close(value, mixed.conditional_nll);
    for (a, b) in gradient.iter().zip(&mixed.latent_gradient) {
        close(*a, *b);
    }
    close(
        at.observation_value(&w).unwrap(),
        one.observation_value(&w).unwrap() + weight,
    );
}

#[test]
fn a_subject_no_class_gives_a_density_is_refused_as_a_density_of_zero() {
    let population = population();
    let neither = mixture(900.0, 800.0);
    let point = PopulationPoint::new(&neither, None, GenericOdeSolverPolicy::default()).unwrap();
    let at = point.subject(&population.subjects[0]).unwrap();
    let w = [0.0, 0.0];
    let error = at
        .joint_gradient(&w, &mut SubjectGradientProgram::default())
        .unwrap_err();
    assert!(
        error.to_string().contains("zero_residual_variance"),
        "{error}"
    );
    assert!(at.is_zero_density(&w, &error));
    assert!(at.observation_value(&w).is_err());
    // One class with a density is enough for the subject to have one.
    let either = mixture(4.0, 800.0);
    let point = PopulationPoint::new(&either, None, GenericOdeSolverPolicy::default()).unwrap();
    let at = point.subject(&population.subjects[0]).unwrap();
    assert!(!at.is_zero_density(&w, &error));
}
