//! Issue #71: the unit each metric kind is computed in, as the decision request's unit check
//! derives it (the `metric_unit` table in `units.rs`), one kind at a time. A target unit that is
//! the metric's own passes; one of another dimension or scale is refused by name. A metric on a
//! derived series, and an event document that declares no units, leave nothing to compare.

use mantra_design::{run_decision, DecisionRequest};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

fn fixtures(with_event_units: bool) -> (mantra_model::ModelPackage, Value) {
    let root = format!(
        "{}/../../validation/decision/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    // The fixture's endpoint declares no unit; give it mg/L so metric units are derivable.
    let text = std::fs::read_to_string(format!("{root}/decision_oral.model.json"))
        .unwrap()
        .replacen(
            r#""prediction": "central_concentration""#,
            r#""unit": {"symbol": "mg/L"}, "prediction": "central_concentration""#,
            1,
        );
    assert!(text.contains(r#""unit": {"symbol": "mg/L"}, "prediction""#));
    let package = load_model_package(text.as_bytes()).unwrap().package;
    let mut events: Value = serde_json::from_slice(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
    .unwrap();
    if !with_event_units {
        events.as_object_mut().unwrap().remove("units");
    }
    (package, events)
}

fn attempt_with(request: Value, with_event_units: bool) -> Result<(), String> {
    let (package, events) = fixtures(with_event_units);
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document = mantra_data::load_event_document(&serde_json::to_vec(&events).unwrap())
        .unwrap()
        .document;
    let request: DecisionRequest = serde_json::from_value(request).unwrap();
    run_decision(
        &model,
        &document,
        &request,
        &RuntimePolicy::default(),
        &hash,
    )
    .map(|_| ())
    .map_err(|e| e.to_string())
}

fn attempt(request: Value) -> Result<(), String> {
    attempt_with(request, true)
}

fn metric_ref(kind: Value) -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 24.0}, "event_side": "after"},
           "metric": kind})
}

fn request_on(metric: Value, target_unit: &str) -> Value {
    json!({"schema_version": "mantra.decision-request/v1alpha1",
           "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                          "domain": {"kind": "discrete", "values": [100.0]}, "unit": "mg"}],
           "criteria": [{"id": "loss", "role": "objective",
                         "statistic": {"kind": "target_loss", "metric": metric,
                                       "error": "absolute", "target": 1.0, "reduction": "rmse",
                                       "unit": target_unit}}],
           "strategy": {"kind": "enumerate"}})
}

fn request(kind: Value, target_unit: &str) -> Value {
    request_on(metric_ref(kind), target_unit)
}

/// `right` is the unit the metric is computed in and passes; `wrong` is refused, naming the
/// criterion's target unit and the unit the metric is computed in.
fn assert_metric_unit(kind: Value, right: &str, wrong: &str) {
    attempt(request(kind.clone(), right))
        .unwrap_or_else(|e| panic!("{kind}: `{right}` is the metric's unit, refused: {e}"));
    let error = attempt(request(kind.clone(), wrong)).unwrap_err();
    assert!(
        error.contains(&format!(
            "criterion `loss` target unit: declared `{wrong}` but the metric is computed in a unit"
        )),
        "{kind}: {error}"
    );
}

fn condition() -> Value {
    json!({"comparison": "greater_than", "threshold": 1.0})
}

fn reference() -> Value {
    json!({"kind": "trajectory_value", "time": 2.0})
}

#[test]
fn a_change_from_reference_is_in_the_endpoint_unit_and_a_percent_change_in_percent() {
    assert_metric_unit(
        json!({"kind": "change_from_reference_at_time", "reference": reference(),
               "direction": "decrease", "time": 10.0}),
        "mg/L",
        "mg",
    );
    assert_metric_unit(
        json!({"kind": "percent_change_from_reference_at_time", "reference": reference(),
               "direction": "decrease", "time": 10.0}),
        "%",
        "mg/L",
    );
    // A percent is a dimensionless unit of scale 1/100: a bare `1` is the same dimension at
    // another scale, so it is refused with the scale hint.
    let error = attempt(request(
        json!({"kind": "percent_change_from_reference_at_time", "reference": reference(),
               "direction": "decrease", "time": 10.0}),
        "1",
    ))
    .unwrap_err();
    assert!(error.contains("same dimension, different scale"), "{error}");
}

#[test]
fn probabilities_and_fractions_are_dimensionless() {
    assert_metric_unit(
        json!({"kind": "condition_fraction", "condition": condition(),
               "times": [2.0, 6.0, 10.0]}),
        "1",
        "h",
    );
    assert_metric_unit(
        json!({"kind": "condition_duration_fraction", "condition": condition()}),
        "1",
        "mg/L",
    );
}

#[test]
fn crossing_times_and_event_free_time_are_in_the_events_time_unit() {
    assert_metric_unit(
        json!({"kind": "last_crossing", "threshold": 1.0, "direction": "falling"}),
        "h",
        "mg",
    );
    assert_metric_unit(
        json!({"kind": "time_of_nth_crossing", "threshold": 1.0, "direction": "rising", "n": 1}),
        "h",
        "min",
    );
    assert_metric_unit(
        json!({"kind": "restricted_event_free_time", "condition": condition(),
               "origin": 0.0, "horizon": 24.0}),
        "h",
        "mg/L",
    );
}

#[test]
fn a_burden_is_the_endpoint_unit_times_time_and_a_slope_the_endpoint_unit_per_time() {
    assert_metric_unit(
        json!({"kind": "excess_integral", "threshold": 1.0}),
        "mg.h/L",
        "mg/L",
    );
    assert_metric_unit(
        json!({"kind": "deficit_integral", "threshold": 1.0}),
        "mg.h/L",
        "h",
    );
    assert_metric_unit(
        json!({"kind": "slope_at_time", "time": 10.0, "side": "after"}),
        "mg/L/h",
        "mg/L",
    );
    assert_metric_unit(
        json!({"kind": "maximum_rate_of_change"}),
        "mg/L/h",
        "mg.h/L",
    );
    assert_metric_unit(json!({"kind": "minimum_rate_of_change"}), "mg/L/h", "1");
}

#[test]
fn a_scaled_target_is_in_its_declared_output_unit() {
    let mut scaled = metric_ref(json!({"kind": "maximum"}));
    scaled["target"]["scale"] = json!({"factor": 1000.0, "output_unit": "ug/L"});
    attempt(request_on(scaled.clone(), "ug/L")).expect("the scaled Cmax is in ug/L");
    let error = attempt(request_on(scaled, "mg/L")).unwrap_err();
    assert!(
        error.contains("declared `mg/L` but the metric is computed in a unit of scale")
            && error.contains("same dimension, different scale"),
        "{error}"
    );
}

#[test]
fn a_metric_on_a_derived_series_is_not_compared_here() {
    // The series' unit is derived and checked by the engine, so a declared target unit is not
    // compared with one here: even a unit of another dimension is not refused by this check.
    let mut on_series = metric_ref(json!({"kind": "value_at_time", "time": 10.0}));
    on_series["series"] = json!([{"id": "decrease", "transform": {
        "kind": "percent_change_from_reference", "direction": "decrease",
        "reference": {"kind": "trajectory_value", "time": 2.0}}}]);
    on_series["metric_series"] = json!("decrease");
    let plain = metric_ref(json!({"kind": "value_at_time", "time": 10.0}));
    let refused = attempt(request_on(plain, "h")).unwrap_err();
    assert!(refused.contains("declared `h`"), "{refused}");
    let result = attempt(request_on(on_series, "h"));
    if let Err(error) = &result {
        assert!(
            !error.contains("but the metric is computed in a unit"),
            "the design check compared a series metric: {error}"
        );
    }
}

#[test]
fn an_event_document_without_units_checks_only_that_a_unit_parses() {
    // With no event units, a decision unit is not compared with the events' amount unit and a
    // time-valued metric has no unit to compare with.
    let tmax = json!({"kind": "time_of_maximum", "tie": "first"});
    let mut decision_in_hours = request(tmax.clone(), "mg");
    decision_in_hours["decisions"][0]["unit"] = json!("h");
    attempt_with(decision_in_hours.clone(), false)
        .expect("no event units: nothing to compare the decision's unit with");
    let error = attempt_with(decision_in_hours, true).unwrap_err();
    assert!(
        error.contains("decision `dose`: unit `h` is not the event document's unit"),
        "{error}"
    );
    // A unit that does not parse is still refused.
    let mut nonsense = request(tmax, "h");
    nonsense["decisions"][0]["unit"] = json!("flurble");
    let error = attempt_with(nonsense, false).unwrap_err();
    assert!(error.contains("decision `dose` unit"), "{error}");
}

#[test]
fn an_attainment_condition_unit_is_checked_against_its_metric() {
    let attainment = |unit: &str| {
        json!({"schema_version": "mantra.decision-request/v1alpha1",
               "decisions": [{"id": "dose", "kind": "event_amount",
                              "selector": {"kind": "all_doses"},
                              "domain": {"kind": "discrete", "values": [100.0]}, "unit": "mg"}],
               "criteria": [{"id": "hit", "role": "objective", "direction": "maximize",
                             "statistic": {"kind": "attainment", "conditions": [
                                 {"metric": metric_ref(json!({"kind": "maximum"})),
                                  "relation": ">=", "value": 1.0, "unit": unit}]}}],
               "strategy": {"kind": "enumerate"}})
    };
    attempt(attainment("mg/L")).expect("Cmax is in mg/L");
    let error = attempt(attainment("mg.h/L")).unwrap_err();
    assert!(
        error.contains("criterion `hit` condition unit: declared `mg.h/L`"),
        "{error}"
    );
}

/// With no event units an integral, a burden and a slope have no time unit to be computed in, so
/// a declared target unit is not compared with one: the same unit the event units refuse passes.
#[test]
fn without_event_units_a_time_weighted_metric_has_no_unit_to_compare() {
    for kind in [
        json!({"kind": "integral"}),
        json!({"kind": "excess_integral", "threshold": 1.0}),
        json!({"kind": "slope_at_time", "time": 10.0, "side": "after"}),
    ] {
        let error = attempt_with(request(kind.clone(), "h"), true).unwrap_err();
        assert!(
            error.contains("declared `h` but the metric is computed in a unit"),
            "{kind}: {error}"
        );
        attempt_with(request(kind.clone(), "h"), false)
            .unwrap_or_else(|e| panic!("{kind}: no event units, yet refused: {e}"));
    }
}
