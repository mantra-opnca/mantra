//! Issue #49: the design criteria's declared semantics and refusals. The criteria's values,
//! gradients and optima against an independent oracle are `validation/design_criteria`.

use mantra_data::CanonicalEventDocument;
use mantra_design::sampling::*;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};
use std::path::PathBuf;

fn load(kind: &str) -> (ModelPackage, CanonicalEventDocument) {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_sampling/fixtures");
    let model = std::fs::read_to_string(fixtures.join(format!("{kind}.model.json"))).unwrap();
    let events = std::fs::read_to_string(fixtures.join(format!("{kind}.events.json"))).unwrap();
    (
        serde_json::from_str(&model).unwrap(),
        serde_json::from_str(&events).unwrap(),
    )
}

/// An evaluate-only request on the #45 oral fixture (eta-zero FIM, 24 subjects).
fn request(
    criterion: Value,
    parameters: Value,
    singularity: Option<Value>,
) -> ExperimentalDesignRequest {
    let subjects: Vec<String> = (1..=24).map(|i| format!("subject-{i}")).collect();
    let mut r = json!({
        "schema_version": EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        "information": {"operator": {"kind": "individual_expected_fim_at_eta_zero", "step": 1e-6},
                        "local_point": {"coordinates": [
                            {"target": {"kind": "parameter", "id": "CL"}, "natural_value": 4.0},
                            {"target": {"kind": "parameter", "id": "V"}, "natural_value": 20.0},
                            {"target": {"kind": "parameter", "id": "Ka"}, "natural_value": 1.2}]}},
        "parameters": parameters,
        "criterion": criterion,
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "all", "subjects": subjects, "samples": [
                       {"id": "s1", "time": 2.0}, {"id": "s2", "time": 6.0}, {"id": "s3", "time": 12.0}]}]},
        "search": {"mode": {"kind": "evaluate_only", "designs": []}, "starts": 1, "seed": 1,
                   "max_iterations": 1, "gradient_tolerance": 1e-6, "start_spread": 1.0},
    });
    if let Some(s) = singularity {
        r["singularity"] = s;
    }
    serde_json::from_value(r).unwrap()
}

fn run(req: &ExperimentalDesignRequest) -> Result<ExperimentalDesignReport, String> {
    let (package, template) = load("oral");
    run_experimental_design(&package, &template, req, &RuntimePolicy::default())
        .map_err(|e| e.to_string())
}

fn value(req: &ExperimentalDesignRequest) -> f64 {
    run(req).unwrap().baseline.value.unwrap()
}

#[test]
fn the_schur_complement_and_the_principal_block_are_different_questions() {
    let interest = json!([{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}]);
    let schur = value(&request(
        json!({"kind": "d"}),
        json!({"treatment": {"treatment": "schur_complement", "interest": interest}}),
        None,
    ));
    let block = value(&request(
        json!({"kind": "d"}),
        json!({"treatment": {"treatment": "principal_block", "interest": interest}}),
        None,
    ));
    let full = value(&request(json!({"kind": "d"}), json!({}), None));
    // log det G = log det G_NN + log det (Schur complement); the principal block is larger.
    assert!(block > schur + 1e-3, "principal {block} vs Schur {schur}");
    let nuisance = value(&request(
        json!({"kind": "d"}),
        json!({"treatment": {"treatment": "principal_block", "interest": [{"kind": "parameter", "id": "Ka"}]}}),
        None,
    ));
    assert!(
        (full - (schur + nuisance)).abs() < 1e-10,
        "{full} vs {schur} + {nuisance}"
    );
}

#[test]
fn an_a_weight_must_be_positive_semidefinite_and_in_the_criterion_chart() {
    let parameters = json!({"treatment": {"treatment": "schur_complement", "interest": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}]}});
    let indefinite = json!({"kind": "a", "weight": {"targets": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}], "values": [[1.0, 2.0], [2.0, 1.0]]}});
    let error = run(&request(indefinite, parameters.clone(), None)).unwrap_err();
    assert!(error.contains("positive semidefinite"), "{error}");
    // Ka is of the criterion chart but is a nuisance here.
    let foreign = json!({"kind": "a", "weight": {"targets": [{"kind": "parameter", "id": "Ka"}], "values": [[1.0]]}});
    let error = run(&request(foreign, parameters.clone(), None)).unwrap_err();
    assert!(error.contains("not a parameter of interest"), "{error}");
    let twice = json!({"kind": "a", "weight": {"targets": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "CL"}], "values": [[1.0, 0.0], [0.0, 1.0]]}});
    let error = run(&request(twice, parameters.clone(), None)).unwrap_err();
    assert!(error.contains("CL is repeated"), "{error}");
    let unknown = json!({"kind": "d"});
    let error = run(&request(
        unknown,
        json!({"treatment": {"treatment": "schur_complement", "interest": [{"kind": "parameter", "id": "K"}]}}),
        None,
    ))
    .unwrap_err();
    assert!(
        error.contains(
            "parameters.treatment: the model has no coordinate for K; it has CL (log scale)"
        ),
        "{error}"
    );
}

#[test]
fn a_contrast_outside_the_range_of_a_singular_information_is_not_estimable() {
    // One sample for three parameters: the eta-zero FIM is rank one.
    let (package, template) = load("oral");
    let mut one = template.clone();
    let mut seen = std::collections::BTreeSet::new();
    one.records
        .retain(|r| !r.event.is_observation() || seen.insert(r.subject.0.clone()));
    let mut req = request(
        json!({"kind": "c", "contrast": {"source": "explicit", "targets": [{"kind": "parameter", "id": "CL"}], "values": [1.0]}}),
        json!({}),
        Some(json!({"policy": "pseudo_inverse", "rank_tolerance": 1e-10})),
    );
    req.design.groups[0].samples.truncate(1);
    let report = run_experimental_design(&package, &one, &req, &RuntimePolicy::default()).unwrap();
    let message = report.baseline.message.unwrap_or_default();
    assert!(
        report.baseline.value.is_none() && message.contains("not estimable"),
        "{message}"
    );
    // The D-criterion under the same policy is the pseudo-determinant of rank one.
    req.criterion = CriterionSpec::D;
    let report = run_experimental_design(&package, &one, &req, &RuntimePolicy::default()).unwrap();
    let at = report.baseline.worlds[0].terms[0].at.as_ref().unwrap();
    assert_eq!(at.rank, 1);
    assert!(at
        .regularization
        .as_ref()
        .unwrap()
        .contains("pseudo-inverse"));
    // and without an opt-in policy the same design is not evaluable
    req.singularity = SingularityPolicy::default();
    let report = run_experimental_design(&package, &one, &req, &RuntimePolicy::default()).unwrap();
    assert!(report.baseline.value.is_none());
    assert!(report.baseline.message.unwrap().contains("rank deficient"));
}

#[test]
fn a_ridge_is_named_on_every_value_it_touches() {
    let req = request(
        json!({"kind": "d"}),
        json!({}),
        Some(json!({"policy": "ridge", "ridge": 1e-3})),
    );
    let report = run(&req).unwrap();
    let at = report.baseline.worlds[0].terms[0].at.as_ref().unwrap();
    assert!(at.regularization.as_ref().unwrap().contains("ridge"));
    let plain = value(&request(json!({"kind": "d"}), json!({}), None));
    assert!(report.baseline.value.unwrap() > plain);
}

#[test]
fn a_compound_criterion_keeps_every_component() {
    let compound = json!({"kind": "compound", "components": [
        {"id": "precision", "criterion": {"kind": "d"}, "weight": 0.7, "reference": {"kind": "baseline"}},
        {"id": "clearance", "criterion": {"kind": "c", "contrast": {"source": "explicit", "targets": [{"kind": "parameter", "id": "CL"}], "values": [1.0]}},
         "weight": 0.3, "reference": {"kind": "declared", "value": -0.002, "source": "a declared clearance variance"}}]});
    let report = run(&request(compound, json!({}), None)).unwrap();
    let terms = &report.baseline.worlds[0].terms;
    assert_eq!(terms.len(), 2);
    // At the baseline the D component's efficiency against the baseline is one.
    assert!(terms[0].log_efficiency.unwrap().abs() < 1e-12);
    let c_value = terms[1].at.as_ref().unwrap().value;
    let expected = 0.7 * 0.0 + 0.3 * (math::ln(0.002) - math::ln(-c_value));
    assert!((report.baseline.value.unwrap() - expected).abs() < 1e-12);
    assert_eq!(report.criterion.terms.len(), 2);
    assert_eq!(
        report.criterion.terms[1].references.as_ref().unwrap(),
        &vec![-0.002]
    );
}

#[test]
fn a_minimax_rule_needs_a_single_base_criterion() {
    let mut req = request(
        json!({"kind": "compound", "components": [
            {"id": "x", "criterion": {"kind": "d"}, "weight": 1.0, "reference": {"kind": "baseline"}}]}),
        json!({}),
        None,
    );
    req.uncertainty = serde_json::from_value(json!({"kind": "robust",
        "worlds": {"source": "scenarios", "scenarios": [
            {"id": "a", "weight": 0.5, "parameters": {"CL": 3.0}},
            {"id": "b", "weight": 0.5, "parameters": {"CL": 5.0}}]},
        "rule": {"rule": "minimax_efficiency", "references": {"kind": "computed"}}}))
    .unwrap();
    let error = run(&req).unwrap_err();
    assert!(
        error.contains("minimax-efficiency rule needs one base criterion"),
        "{error}"
    );
}

fn with_worlds(uncertainty: Value) -> ExperimentalDesignRequest {
    let mut req = request(json!({"kind": "d"}), json!({}), None);
    req.uncertainty = serde_json::from_value(uncertainty).unwrap();
    req
}

fn two_scenarios(b: Value, weight_b: f64) -> Value {
    json!({"source": "scenarios", "scenarios": [
        {"id": "a", "weight": 0.5, "parameters": {"CL": 3.0}},
        {"id": "b", "weight": weight_b, "parameters": b}]})
}

/// A world whose information is not evaluable makes the aggregate not evaluable: it stays in the
/// denominator, never averaged away over the worlds that evaluated.
#[test]
fn a_failed_world_makes_the_aggregate_not_evaluable() {
    // At Ka = 1e6 /h absorption is over before the first sample: nothing informs log Ka.
    let req =
        with_worlds(json!({"kind": "bayesian", "worlds": two_scenarios(json!({"Ka": 1e6}), 0.5)}));
    let report = run(&req).unwrap();
    let baseline = &report.baseline;
    assert!(baseline.value.is_none(), "{baseline:?}");
    assert_eq!(baseline.status, EvaluationStatus::NotEvaluable);
    let message = baseline.message.as_deref().unwrap();
    assert!(message.contains('b'), "{message}");
    assert!(baseline.worlds[0].value.is_some());
    assert!(baseline.worlds[1].value.is_none());
}

#[test]
fn world_weights_are_never_renormalized() {
    let req =
        with_worlds(json!({"kind": "bayesian", "worlds": two_scenarios(json!({"CL": 5.0}), 0.4)}));
    let error = run(&req).unwrap_err();
    assert!(error.contains("never renormalized"), "{error}");
}

/// The expected utility is the weighted mean of the worlds' criteria; the criterion of the expected
/// information is a different quantity (log det is concave, so it is the larger by Jensen); CVaR at
/// `alpha = 1` is the mean and at the smallest weight the worst world.
#[test]
fn the_bayesian_formulations_and_cvar_are_what_they_say() {
    let worlds = two_scenarios(json!({"CL": 5.0, "Ka": 2.0}), 0.5);
    let expected = run(&with_worlds(json!({"kind": "bayesian", "worlds": worlds}))).unwrap();
    let per_world: Vec<f64> = expected
        .baseline
        .worlds
        .iter()
        .map(|w| w.terms[0].at.as_ref().unwrap().value)
        .collect();
    let mean = 0.5 * per_world[0] + 0.5 * per_world[1];
    assert!((expected.baseline.value.unwrap() - mean).abs() < 1e-12);
    let of_mean = value(&with_worlds(json!({"kind": "bayesian", "worlds": worlds,
        "formulation": "criterion_of_expected_information"})));
    assert!(of_mean > mean + 1e-6, "{of_mean} vs {mean}");
    let cvar = |alpha: f64| {
        value(&with_worlds(json!({"kind": "robust", "worlds": worlds,
            "rule": {"rule": "cvar", "alpha": alpha}})))
    };
    assert!((cvar(1.0) - mean).abs() < 1e-12);
    let worst = per_world[0].min(per_world[1]);
    assert!((cvar(0.5) - worst).abs() < 1e-12);
    assert!((cvar(0.1) - worst).abs() < 1e-12);
    // Three quarters: all of the worst world and half of the other.
    let best = per_world[0].max(per_world[1]);
    assert!((cvar(0.75) - (0.5 * worst + 0.25 * best) / 0.75).abs() < 1e-12);
}
