//! Issue #71: a decision request's declared units are checked against the event document and the
//! metric they are compared with, instead of being free provenance strings.

use mantra_design::{run_decision, DecisionRequest};
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::{json, Value};

fn attempt(request: Value) -> Result<(), String> {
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
    let hash = package.semantic_hash().unwrap();
    let model = package.compile().unwrap();
    let document = mantra_data::load_event_document(
        &std::fs::read(format!("{root}/decision_oral.events.json")).unwrap(),
    )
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

fn metric(kind: Value) -> Value {
    json!({"target": {"endpoint": "DV"},
           "trajectory": {"kind": "continuous_prediction",
                          "window": {"start": 0.0, "end": 24.0}, "event_side": "after"},
           "metric": kind})
}

fn request(unit: &str, target_unit: Option<&str>, metric_kind: Value) -> Value {
    let mut statistic = json!({"kind": "target_loss", "metric": metric(metric_kind),
                               "error": "log_ratio", "target": 40.0, "reduction": "rmse"});
    if let Some(unit) = target_unit {
        statistic["unit"] = json!(unit);
    }
    json!({"schema_version": "mantra.decision-request/v1alpha1",
           "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                          "domain": {"kind": "continuous", "lower": 5.0, "upper": 500.0,
                                     "initial": 20.0},
                          "unit": unit}],
           "criteria": [{"id": "auc", "role": "objective", "statistic": statistic}],
           "strategy": {"kind": "optimize"}})
}

#[test]
fn a_decision_unit_must_be_the_event_documents_unit_for_its_field() {
    let integral = json!({"kind": "integral"});
    attempt(request("mg", None, integral.clone())).expect("mg is the events' amount unit");
    let scale = attempt(request("ug", None, integral.clone())).unwrap_err();
    assert!(scale.contains("different scale"), "{scale}");
    let dimension = attempt(request("h", None, integral.clone())).unwrap_err();
    assert!(
        dimension.contains("event_amount") || dimension.contains("EventAmount"),
        "{dimension}"
    );
    let nonsense = attempt(request("flurble", None, integral)).unwrap_err();
    assert!(nonsense.contains("not valid UCUM"), "{nonsense}");
}

#[test]
fn a_target_unit_must_be_the_unit_the_metric_is_computed_in() {
    let integral = json!({"kind": "integral"});
    // AUC of a mg/L endpoint over hours is mg.h/L.
    attempt(request("mg", Some("mg.h/L"), integral.clone())).expect("mg.h/L is the AUC unit");
    let scaled = attempt(request("mg", Some("ug.h/mL"), integral.clone()));
    assert!(
        scaled.is_ok(),
        "ug/mL is the same scale as mg/L: {scaled:?}"
    );
    let wrong_scale = attempt(request("mg", Some("ng.h/mL"), integral.clone())).unwrap_err();
    assert!(wrong_scale.contains("different scale"), "{wrong_scale}");
    let wrong_dimension = attempt(request("mg", Some("mg/L"), integral)).unwrap_err();
    assert!(wrong_dimension.contains("target unit"), "{wrong_dimension}");
    // A Cmax is in the endpoint's own unit; a time-valued metric in the events' time unit.
    let cmax = json!({"kind": "maximum"});
    attempt(request("mg", Some("mg/L"), cmax.clone())).expect("Cmax is mg/L");
    assert!(attempt(request("mg", Some("ug/L"), cmax)).is_err());
    let tmax = json!({"kind": "time_of_maximum", "tie": "first"});
    attempt(request("mg", Some("h"), tmax.clone())).expect("Tmax is in hours");
    assert!(attempt(request("mg", Some("min"), tmax)).is_err());
}
