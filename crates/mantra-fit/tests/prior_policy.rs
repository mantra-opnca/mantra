//! Issue #383: prior policies derive a declared prior from a base prior by recorded steps. Each
//! step is held to a closed form computed here from the declared numbers, so the plausible wrong
//! version (a precision sub-block for a marginal, a relabelled coefficient for a recentred
//! prior, a tiny SD for a hold) fails.

use mantra_fit::population_prior::{
    apply_prior_policy, check_population_prior, structural_redundancies, PopulationPriorDocument,
    PopulationPriorFactor, PriorPolicyRequest,
};
use mantra_model::ModelPackage;
use serde_json::{json, Value};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A Gaussian over (log CL, log V, BETA_WT) on the chart, correlated, with a precision multiplier.
fn base() -> PopulationPriorDocument {
    serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "description": "historical",
        "factors": [{
            "kind": "multivariate_normal", "parameters": ["CL", "V", "BETA_WT"],
            "measure": "chart", "charts": ["log_positive", "log_positive", "identity"],
            "mean": [1.1, 3.2, 0.75],
            "covariance": [[0.04, 0.01, 0.012], [0.01, 0.09, 0.0], [0.012, 0.0, 0.01]],
            "precision_multiplier": 2.0
        }]
    }))
    .unwrap()
}

fn policy(steps: Value) -> PriorPolicyRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.prior-policy/v1alpha1", "label": "test", "steps": steps}))
    .unwrap()
}

/// The effective covariance of the base: declared / multiplier.
fn effective(i: usize, j: usize) -> f64 {
    let c = [[0.04, 0.01, 0.012], [0.01, 0.09, 0.0], [0.012, 0.0, 0.01]];
    c[i][j] / 2.0
}

fn gaussian(factor: &PopulationPriorFactor) -> (Vec<String>, Vec<f64>, Vec<Vec<f64>>) {
    match factor {
        PopulationPriorFactor::MultivariateNormal {
            parameters,
            mean,
            covariance: Some(covariance),
            precision: None,
            precision_multiplier: None,
            ..
        } => (parameters.clone(), mean.clone(), covariance.clone()),
        other => panic!("not an untruncated covariance-form Gaussian: {other:?}"),
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-14 * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn releasing_a_coefficient_keeps_the_marginal_of_the_rest_never_the_precision_block() {
    let out = apply_prior_policy(
        &base(),
        &policy(json!([
        {"kind": "release", "parameters": ["BETA_WT"]}])),
    )
    .unwrap();
    let (names, mean, covariance) = gaussian(&out.document.factors[0]);
    assert_eq!(names, ["CL", "V"]);
    assert_eq!(mean, [1.1, 3.2]);
    // The marginal: the covariance's (CL, V) block, effective.
    for (i, j) in [(0, 0), (0, 1), (1, 1)] {
        assert!(close(covariance[i][j], effective(i, j)), "{covariance:?}");
    }
    // The conditional on BETA_WT (what the precision's sub-block inverts to) is smaller in CL:
    // C_CL,CL - C_CL,B^2 / C_B,B; it is not what was written.
    let conditional = effective(0, 0) - effective(0, 2).powi(2) / effective(2, 2);
    assert!((covariance[0][0] - conditional).abs() > 1e-4);
    // The record names the base and the step; the base's provenance is kept.
    let record = out.document.policy.as_ref().unwrap();
    assert_eq!(record.base_digest, base().digest().unwrap());
    assert_eq!(record.steps.len(), 1);
    assert_eq!(out.document.description.as_deref(), Some("historical"));
    assert!(out.held.is_none());
}

#[test]
fn weakening_one_coordinate_divides_its_variance_and_keeps_every_correlation() {
    let w = 0.25;
    let out = apply_prior_policy(
        &base(),
        &policy(json!([
        {"kind": "weaken", "parameters": ["BETA_WT"], "precision_multiplier": w}])),
    )
    .unwrap();
    let (_, _, covariance) = gaussian(&out.document.factors[0]);
    assert!(close(covariance[2][2], effective(2, 2) / w));
    assert!(close(covariance[0][0], effective(0, 0)));
    assert!(close(covariance[1][1], effective(1, 1)));
    let correlation = |c: &Vec<Vec<f64>>, i: usize, j: usize| c[i][j] / (c[i][i] * c[j][j]).sqrt();
    let declared: Vec<Vec<f64>> = (0..3)
        .map(|i| (0..3).map(|j| effective(i, j)).collect())
        .collect();
    assert!(close(
        correlation(&covariance, 0, 2),
        correlation(&declared, 0, 2)
    ));
    // A multiplier of one or above is no weakening.
    for bad in [1.0, 2.0, 0.0] {
        let error = apply_prior_policy(
            &base(),
            &policy(json!([
            {"kind": "weaken", "parameters": ["CL"], "precision_multiplier": bad}])),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("(0, 1)"), "{error}");
    }
}

#[test]
fn recentring_maps_the_typical_value_and_coefficient_by_the_linear_transform() {
    // log CL' = log CL + s BETA_WT: mean A m, covariance A C A', A = [[1, 0, s], [0, 1, 0], [0, 0, 1]]
    // over (CL, V, BETA_WT).
    let s = mantra_types::math::ln(60.0 / 70.0);
    let out = apply_prior_policy(
        &base(),
        &policy(json!([
        {"kind": "recenter", "typical": "CL", "coefficient": "BETA_WT", "shift": s}])),
    )
    .unwrap();
    let (names, mean, covariance) = gaussian(&out.document.factors[0]);
    assert_eq!(names, ["CL", "V", "BETA_WT"]);
    assert!(close(mean[0], 1.1 + s * 0.75));
    let a = [[1.0, 0.0, s], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for i in 0..3 {
        for j in 0..3 {
            let mut want = 0.0;
            for k in 0..3 {
                for l in 0..3 {
                    want += a[i][k] * effective(k, l) * a[j][l];
                }
            }
            assert!(
                close(covariance[i][j], want),
                "[{i}][{j}] {} vs {want}",
                covariance[i][j]
            );
        }
    }
    // Two independent chart normals are merged into the correlated Gaussian the map makes.
    let separate: PopulationPriorDocument = serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": [
            {"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
             "family": {"kind": "normal", "mean": 1.1, "dispersion": {"sd": 0.2}}},
            {"kind": "scalar", "parameter": "BETA_WT", "measure": "chart", "chart": "identity",
             "family": {"kind": "normal", "mean": 0.75, "dispersion": {"sd": 0.1}}}]}))
    .unwrap();
    let out = apply_prior_policy(
        &separate,
        &policy(json!([
        {"kind": "recenter", "typical": "CL", "coefficient": "BETA_WT", "shift": s}])),
    )
    .unwrap();
    assert_eq!(out.document.factors.len(), 1);
    let (_, _, c) = gaussian(&out.document.factors[0]);
    assert!(close(c[0][0], 0.04 + s * s * 0.01));
    assert!(close(c[0][1], s * 0.01));
    assert!(close(c[1][1], 0.01));
    // A typical value with a prior over an unpenalized coefficient has no proper recentred prior.
    let error = apply_prior_policy(
        &base(),
        &policy(json!([
        {"kind": "release", "parameters": ["BETA_WT"]},
        {"kind": "recenter", "typical": "CL", "coefficient": "BETA_WT", "shift": s}])),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("step 1 (recenter)") && error.contains("declare"),
        "{error}"
    );
}

#[test]
fn hold_releases_and_returns_a_held_request_and_targets_are_counted_once() {
    let out = apply_prior_policy(
        &base(),
        &policy(json!([
        {"kind": "hold", "parameters": ["BETA_WT"]},
        {"kind": "skeptical_deviation", "parameter": "DELTA_WT", "sd": 0.2}])),
    )
    .unwrap();
    let held = out.held.expect("a held request");
    assert_eq!(
        serde_json::to_value(&held).unwrap()["held"][0]["id"],
        "BETA_WT"
    );
    assert_eq!(out.document.policy.as_ref().unwrap().held, ["BETA_WT"]);
    // The deviation's prior is a centred normal on its own value.
    let deviation = serde_json::to_value(&out.document.factors[1]).unwrap();
    assert_eq!(deviation["parameter"], "DELTA_WT");
    assert_eq!(deviation["family"]["mean"], 0.0);
    assert_eq!(deviation["family"]["dispersion"]["sd"], 0.2);
    // A target factor on a covered coordinate would count it twice.
    let error = apply_prior_policy(
        &base(),
        &policy(json!([{"kind": "proper_weak_target", "factors": [
        {"kind": "scalar", "parameter": "BETA_WT", "measure": "natural",
         "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 1.0}}}]}])),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("release it first"), "{error}");
    // Released first, it is the proper weak target policy.
    let out = apply_prior_policy(
        &base(),
        &policy(json!([
        {"kind": "release", "parameters": ["BETA_WT"]},
        {"kind": "proper_weak_target", "factors": [
            {"kind": "scalar", "parameter": "BETA_WT", "measure": "natural",
             "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 1.0}}}]}])),
    )
    .unwrap();
    assert_eq!(out.document.factors.len(), 2);
}

/// The #238 nested fixture with clearance's weight exponent written as `BETA_WT + DELTA_WT`.
fn redundant_package(split: bool) -> ModelPackage {
    let path = root().join("validation/model_discrimination/fixtures/nested_full.model.json");
    let mut package: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let model = &mut package["scientific_model"];
    let mut beta = model["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "BETA_WT")
        .unwrap()
        .clone();
    beta["id"] = json!("DELTA_WT");
    model["parameters"].as_array_mut().unwrap().push(beta);
    let exponent = if split {
        // Each coefficient on its own predictor: log weight, and weight itself.
        json!({"op": "add", "args": [
            {"op": "multiply", "args": [{"op": "fixed", "id": "BETA_WT"},
                {"op": "log", "arg": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                                       "denominator": {"op": "constant", "value": 70.0}}}]},
            {"op": "multiply", "args": [{"op": "fixed", "id": "DELTA_WT"},
                {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                 "denominator": {"op": "constant", "value": 70.0}}]}]})
    } else {
        json!({"op": "multiply", "args": [
            {"op": "add", "args": [{"op": "fixed", "id": "BETA_WT"}, {"op": "fixed", "id": "DELTA_WT"}]},
            {"op": "log", "arg": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                                   "denominator": {"op": "constant", "value": 70.0}}}]})
    };
    model["individual_parameters"][0]["expression"]["args"][1]["arg"] = exponent;
    mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
}

fn population() -> mantra_data::SegmentedPopulation {
    let path = root().join("validation/model_discrimination/fixtures/pk_weight.events.json");
    let events = mantra_data::load_event_document(&std::fs::read(path).unwrap())
        .unwrap()
        .document;
    mantra_data::compile_event_document(&events).unwrap()
}

#[test]
fn two_coefficients_on_one_predictor_are_a_structural_redundancy_and_two_predictors_are_not() {
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        redundant_package(false).compile().unwrap(),
        &population().declarations,
    )
    .unwrap();
    let found = structural_redundancies(&plan, &population()).unwrap();
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(
        (found[0].first.as_str(), found[0].second.as_str()),
        ("BETA_WT", "DELTA_WT")
    );
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        redundant_package(true).compile().unwrap(),
        &population().declarations,
    )
    .unwrap();
    assert!(structural_redundancies(&plan, &population())
        .unwrap()
        .is_empty());
    // The derived prior resolves against the model it is for.
    let out = apply_prior_policy(
        &base(),
        &policy(json!([
        {"kind": "release", "parameters": ["BETA_WT"]},
        {"kind": "skeptical_deviation", "parameter": "DELTA_WT", "sd": 0.2}])),
    )
    .unwrap();
    check_population_prior(&out.document, &plan).unwrap();
}
