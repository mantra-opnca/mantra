//! The words a screening report writes for its policy's presets and levers are the words its
//! request is read in: each word round-trips through the request's own serialization, so a
//! report never names a lever the request cannot declare.

use mantra_screening::{PolicyPreset, PolicySpec, SeparationLaw, StabilityArmRule};
use serde_json::json;

fn serialized<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_value(value)
        .unwrap()
        .as_str()
        .unwrap()
        .to_string()
}

#[test]
fn every_preset_word_is_its_serialized_name_and_its_number() {
    for preset in PolicyPreset::ALL {
        assert_eq!(preset.word(), serialized(&preset));
        assert_eq!(preset.word(), format!("v{}", preset.number()));
        assert_eq!(PolicyPreset::from_number(preset.number()), Some(preset));
    }
    assert_eq!(PolicyPreset::from_number(7), None);
}

#[test]
fn every_lever_word_is_its_serialized_name() {
    for law in [
        SeparationLaw::PredictedLawsAtEtaZero,
        SeparationLaw::FirstOrderMarginalLaws,
    ] {
        assert_eq!(law.word(), serialized(&law));
    }
    let rules = [
        StabilityArmRule::AnyChange,
        StabilityArmRule::ScaledMargin,
        StabilityArmRule::ContradictionOnly,
        StabilityArmRule::ScaledMarginAndContradictionOnly,
    ];
    for rule in rules {
        assert_eq!(rule.word(), serialized(&rule));
    }
    // The presets' own levers name the laws and rules the words above describe.
    assert_eq!(
        PolicyPreset::V2.levers().separation_law.word(),
        "predicted_laws_at_eta_zero"
    );
    assert_eq!(
        PolicyPreset::V3.levers().stability_arm_rule.word(),
        "any_change"
    );
}

#[test]
fn a_policy_is_labelled_by_its_id_and_preset() {
    let policy = |preset: Option<&str>| -> PolicySpec {
        let mut value = json!({
            "id": "screen-a",
            "reference": {"kind": "base"},
            "objective_margin": 2.0,
            "separation_threshold": 5.0,
            "baselines": []
        });
        if let Some(preset) = preset {
            value["preset"] = json!(preset);
        }
        serde_json::from_value(value).unwrap()
    };
    assert_eq!(policy(None).label(), "screen-a");
    assert_eq!(policy(Some("v3")).label(), "screen-a/v3");
    assert_eq!(policy(Some("v2")).label(), "screen-a/v2");
}
