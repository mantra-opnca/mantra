//! The intended-use report's value of a fitted plan (issue #324): a typical prediction that
//! overflows is a named failure, never a value in the retained envelope.

mod support;

use std::collections::BTreeMap;

use mantra_model::GenericOdeSolverPolicy;
use mantra_screening::{IntendedUseDeclaration, IntendedUseSummary};
use support::*;

/// The base plan with its clearance and volume both scaled by `scale`: the same elimination
/// rate, and concentrations `1 / scale` times the base's.
fn plan_scaled(scale: f64) -> mantra_model::ExecutableModelPlan {
    let mut model: serde_json::Value =
        serde_json::from_slice(&base_model_bytes()).unwrap_or_else(|e| panic!("{e}"));
    let parameters = model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap_or_else(|| panic!("parameters"));
    for id in ["CL", "V"] {
        let p = parameters
            .iter_mut()
            .find(|p| p["id"] == id)
            .unwrap_or_else(|| panic!("{id}"));
        let value = p["value"].as_f64().unwrap_or_else(|| panic!("{id} value"));
        p["value"] = serde_json::json!(value * scale);
    }
    let bytes = serde_json::to_vec(&model).unwrap_or_else(|e| panic!("{e}"));
    mantra_model::load_model_package(&bytes)
        .unwrap_or_else(|e| panic!("{e}"))
        .package
        .compile()
        .unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn an_overflowing_typical_prediction_is_a_named_failure() {
    let declaration = IntendedUseDeclaration {
        summary: IntendedUseSummary::TypicalPrediction,
        time: 4.0,
        dose: 1e300,
        route: mantra_data::DoseAdministration::Extravascular,
        practical_equivalence_ratio: 1.25,
        rationale: "an overflow".into(),
    };
    let events = mantra_data::load_event_document(
        &std::fs::read(root().join(BASE_EVENTS)).unwrap_or_else(|e| panic!("{e}")),
    )
    .unwrap_or_else(|e| panic!("{e}"))
    .document;
    let plans = BTreeMap::from([
        ("cand:finite".to_string(), plan_scaled(1.0)),
        ("cand:overflow".to_string(), plan_scaled(1e-300)),
    ]);
    let report = mantra_screening::intended_use::report(
        &declaration,
        &plans,
        &events,
        &[],
        GenericOdeSolverPolicy::default(),
    );
    let finite = &report.values["cand:finite"];
    assert!(
        finite.value.is_some_and(|v| v.is_finite() && v > 0.0),
        "{finite:?}"
    );
    assert_eq!(finite.failure, None);
    let overflow = &report.values["cand:overflow"];
    assert_eq!(overflow.value, None);
    let failure = overflow.failure.as_deref().unwrap_or_default();
    assert!(failure.starts_with("non-finite prediction"), "{failure}");
}
