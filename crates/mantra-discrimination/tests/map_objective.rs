//! Issue #383, Milestone 1: `map_objective_difference` compares two models each fitted under its
//! own declared population prior. Its value is the difference of the two minimized MAP
//! objectives, each split into its likelihood and prior parts; every other statistic and every
//! accelerator refuses a fit under a prior, and its thresholds are never nominal.

use std::collections::BTreeMap;
use std::path::PathBuf;

use mantra_data::CanonicalEventDocument;
use mantra_discrimination::study::{NoStore, StudyInputs};
use mantra_discrimination::{apply, run_study, DiscriminationRequest};
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::math;
use serde_json::{json, Value};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/model_discrimination/fixtures")
}

fn package(name: &str) -> ModelPackage {
    mantra_model::load_model_package(&std::fs::read(fixtures().join(name)).unwrap())
        .unwrap()
        .package
}

fn events() -> CanonicalEventDocument {
    mantra_data::load_event_document(&std::fs::read(fixtures().join("linear.events.json")).unwrap())
        .unwrap()
        .document
}

/// A normal prior on the slope's natural value, a normalized density on the real line.
fn slope_prior(mean: f64, sd: f64) -> Value {
    json!({"schema_version": "mantra.population-prior/v1alpha1", "factors": [
        {"kind": "scalar", "parameter": "THETA", "measure": "natural",
         "family": {"kind": "normal", "mean": mean, "dispersion": {"sd": sd}}}]})
}

const SD: f64 = 0.05;

/// The linear pair with the slope estimated, the residual and the random effect held: model A
/// under a prior centred at 1.0 and B under one centred at 1.25, so the two models differ only
/// in what their priors say.
fn request(edit: impl Fn(&mut Value)) -> DiscriminationRequest {
    let held = json!({"schema_version": "mantra.held-parameter-request/v1alpha1", "held": [
        {"kind": "parameter", "id": "SIGMA_ADD"},
        {"kind": "random_effect_group", "block": "IIV", "effects": ["ETA"]}]});
    let mut document = json!({
        "schema_version": "mantra.model-discrimination-request/v1alpha1",
        "models": {
            "a": {"label": "slope prior at 1.0",
                  "fit": {"held": held, "population_prior": slope_prior(1.0, SD)}},
            "b": {"label": "slope prior at 1.25",
                  "fit": {"held": held, "population_prior": slope_prior(1.25, SD)}}},
        "statistic": {"kind": "map_objective_difference"},
        "decision": {"reject_a_above": {"provider": "fixed", "value": 1.0},
                     "reject_b_below": {"provider": "fixed", "value": -1.0}},
        "scenarios": [{"id": "under_a", "generator": {"kind": "a"}}],
        "replicates": {"evaluation": 3},
        "seed": 383,
    });
    edit(&mut document);
    serde_json::from_value(document).unwrap()
}

fn run_apply(request: &DiscriminationRequest) -> mantra_types::Result<Value> {
    let report = apply(
        &package("linear_a.model.json"),
        &package("linear_b.model.json"),
        &events(),
        request,
        &RuntimePolicy::default(),
        None,
    )?;
    Ok(serde_json::to_value(report).unwrap())
}

/// `-log` of the normal density, written out here.
fn normal_nll(x: f64, mean: f64, sd: f64) -> f64 {
    0.5 * math::ln(2.0 * std::f64::consts::PI * sd * sd) + (x - mean).powi(2) / (2.0 * sd * sd)
}

#[test]
fn the_statistic_is_the_difference_of_the_two_posterior_modes_with_their_parts() {
    let report = run_apply(&request(|_| {})).unwrap();
    let observed = &report["observed"];
    assert_eq!(observed["objective_name"], "map(LaplaceContinuous)");
    let statistic = &observed["statistic"];
    let parts = statistic["map_parts"].as_array().expect("the MAP parts");
    let (a, b) = (&parts[0], &parts[1]);
    let value = statistic["value"].as_f64().unwrap();
    let total = |p: &Value| p["total"].as_f64().unwrap();
    // T = MAP_A - MAP_B, and each total is its likelihood plus its prior part.
    assert!((value - (total(a) - total(b))).abs() < 1e-12);
    for part in [a, b] {
        let sum = part["likelihood"].as_f64().unwrap() + part["population_prior"].as_f64().unwrap();
        assert!((sum - total(part)).abs() < 1e-9 * total(part).abs().max(1.0));
    }
    // Each prior part is that model's own normal density at its own estimate, normalized: a
    // part read from the other model's prior, or without its constant, fails here.
    for (side, part, mean) in [("a", a, 1.0), ("b", b, 1.25)] {
        let slope = observed[side]["estimates"]["THETA"].as_f64().unwrap();
        let want = normal_nll(slope, mean, SD);
        let got = part["population_prior"].as_f64().unwrap();
        assert!((got - want).abs() < 1e-9, "model {side}: {got} vs {want}");
    }
    // The two priors pull the slope apart, so the two modes differ.
    let slope = |side: &str| observed[side]["estimates"]["THETA"].as_f64().unwrap();
    assert!(slope("a") < slope("b"), "{} vs {}", slope("a"), slope("b"));
}

#[test]
fn a_study_calibrates_the_map_statistic_empirically() {
    let request = request(|document| {
        document["decision"] = json!({
            "reject_a_above": {"provider": "empirical", "scenario": "under_a", "level": 0.25},
            "reject_b_below": {"provider": "never"}});
        document["replicates"] = json!({"calibration": 4, "evaluation": 3});
    });
    let (a, b) = (
        package("linear_a.model.json"),
        package("linear_b.model.json"),
    );
    let template = events();
    let externals = BTreeMap::new();
    let design_events = BTreeMap::new();
    let report = run_study(&StudyInputs {
        a: &a,
        b: &b,
        externals: &externals,
        template: &template,
        design_events: &design_events,
        request: &request,
        policy: &RuntimePolicy::default(),
        store: &NoStore,
    })
    .unwrap();
    let report = serde_json::to_value(report).unwrap();
    assert_eq!(report["statistic"]["kind"], "map_objective_difference");
    let threshold = &report["designs"][0]["thresholds"][0];
    assert!(
        threshold["value"].as_f64().is_some(),
        "the empirical threshold has a value: {threshold}"
    );
    let counts = &report["designs"][0]["cells"][0]["counts"];
    assert_eq!(counts["requested"], 3, "{counts}");
    assert_eq!(counts["statistic_valid"], 3, "{counts}");
    assert_eq!(counts["failed"], 0, "{counts}");
}

fn refusal(edit: impl Fn(&mut Value)) -> String {
    request(edit).validate().unwrap_err().to_string()
}

#[test]
fn the_request_refuses_what_a_map_comparison_cannot_mean() {
    // The statistic without priors would be the log-score difference misnamed.
    let error = refusal(|d| {
        d["models"]["b"]["fit"]
            .as_object_mut()
            .unwrap()
            .remove("population_prior");
    });
    assert!(error.contains("both models must declare"), "{error}");
    // A likelihood statistic of fits under priors.
    let error = refusal(|d| d["statistic"] = json!({"kind": "log_score_difference"}));
    assert!(error.contains("not marginal likelihoods"), "{error}");
    // No nominal reference.
    let error = refusal(|d| {
        d["decision"]["reject_a_above"] = json!({"provider": "nominal", "reference": "standard_normal", "level": 0.05, "regular": true});
    });
    assert!(error.contains("MAP objective difference"), "{error}");
    // A fixed threshold where a prior is known only up to a constant.
    let error = refusal(|d| {
        d["models"]["a"]["fit"]["population_prior"]["factors"] =
            json!([{"kind": "flat", "parameters": ["THETA"], "measure": "natural"}]);
    });
    assert!(error.contains("up to a constant"), "{error}");
    // Unit additivity.
    let error = refusal(|d| {
        d["decision"]["distinguishable_above"] = json!({"provider": "fixed", "value": 1.0});
    });
    assert!(error.contains("no unit additivity"), "{error}");
}

#[test]
fn a_prior_that_names_no_parameter_of_its_model_fails_the_request_before_any_fit() {
    let request = request(|d| {
        d["models"]["b"]["fit"]["population_prior"]["factors"][0]["parameter"] = json!("KA");
    });
    let error = run_apply(&request).unwrap_err().to_string();
    assert!(error.contains("model b: population_prior"), "{error}");
}

#[test]
fn the_accelerators_refuse_fits_under_a_prior() {
    let (a, b) = (
        package("linear_a.model.json"),
        package("linear_b.model.json"),
    );
    let template = events();
    let externals = BTreeMap::new();
    let design_events = BTreeMap::new();
    let request = request(|_| {});
    let policy = RuntimePolicy::default();
    let inputs = StudyInputs {
        a: &a,
        b: &b,
        externals: &externals,
        template: &template,
        design_events: &design_events,
        request: &request,
        policy: &policy,
        store: &NoStore,
    };
    let error = mantra_discrimination::geometry::run_geometry(&inputs)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("a geometry analysis is not defined"),
        "{error}"
    );
    let error =
        mantra_discrimination::mapped::run_mapped(&mantra_discrimination::mapped::MappedInputs {
            a: &a,
            b: &b,
            externals: &externals,
            template: &template,
            design_events: &design_events,
            request: &request,
            policy: &policy,
            calibrated: None,
        })
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("a mapped analysis is not defined"),
        "{error}"
    );
}
