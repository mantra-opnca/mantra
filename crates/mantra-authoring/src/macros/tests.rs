use serde_json::{json, Value};

use super::*;
use crate::test_support::fixture;
use crate::{apply_operations, Gate};
use mantra_model::ParameterDomain;

fn empty() -> Vec<u8> {
    serde_json::to_vec(&json!({
        "schema_version": mantra_model::MODEL_PACKAGE_SCHEMA,
        "scientific_model": {"id": "m", "parameters": [], "random_effects": [],
            "individual_parameters": [], "components": [], "endpoints": []},
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
    .unwrap()
}

fn variability(effect: &str, spread: Spread) -> Option<Variability> {
    Some(Variability {
        effect: effect.into(),
        block: "IIV".into(),
        spread,
    })
}

/// A macro is its expansion: the three operations an author would have typed, in that order,
/// with the expression the text `CL * exp(ETA_CL)` parses to.
#[test]
fn a_structural_parameter_expands_to_the_three_operations_an_author_would_type() {
    let expansion = structural_parameter(
        "CL",
        4.0,
        "L/h",
        ParameterDomain::Positive,
        "CL_i",
        Mapping::Exponential,
        variability("ETA_CL", Spread::Variance(0.09)),
    )
    .unwrap();
    let words: Vec<&str> = expansion.operations.iter().map(|o| o.word()).collect();
    assert_eq!(
        words,
        ["add_parameter", "add_random_effect", "add_individual"]
    );
    let mut declarations = Declarations::default();
    declarations.parameters.insert("CL".into());
    declarations.random_effects.insert("ETA_CL".into());
    let typed = vec![
        TransformOperation::AddParameter {
            id: "CL".into(),
            value: 4.0,
            unit: "L/h".into(),
            domain: ParameterDomain::Positive,
            role: mantra_model::ParameterRole::Structural,
        },
        TransformOperation::AddRandomEffect {
            effect: "ETA_CL".into(),
            block: "IIV".into(),
            variance: 0.09,
        },
        TransformOperation::AddIndividual {
            id: "CL_i".into(),
            unit: "L/h".into(),
            expression: parse("CL * exp(ETA_CL)", &declarations).unwrap(),
        },
    ];
    assert_eq!(expansion.operations, typed);
    let by_macro = apply_operations(&empty(), &expansion.operations, Gate::Load).unwrap();
    let by_hand = apply_operations(&empty(), &typed, Gate::Load).unwrap();
    assert_eq!(by_macro.bytes, by_hand.bytes);
    assert_eq!(expansion.record.arguments["expression"], "CL * exp(ETA_CL)");
}

/// The mistake the macro exists to catch: a standard deviation where a variance is stored. Given
/// as an SD it is squared and both numbers are reported; given as both, or as neither, refused.
#[test]
fn a_spread_is_a_variance_or_a_standard_deviation_stated_never_assumed() {
    let sd = Spread::of(None, Some(0.3)).unwrap().resolve().unwrap();
    assert_eq!(sd.given, SpreadForm::Sd);
    assert_eq!(sd.variance, 0.3 * 0.3);
    assert_eq!(sd.sd, 0.3);
    let variance = Spread::of(Some(0.3), None).unwrap().resolve().unwrap();
    assert_eq!(variance.given, SpreadForm::Variance);
    assert_eq!(variance.variance, 0.3);
    assert_eq!(variance.sd, 0.3f64.sqrt());
    // The two readings of `0.3` are different models.
    assert!((sd.variance - variance.variance).abs() > 0.2);
    let both = Spread::of(Some(0.09), Some(0.3)).unwrap_err();
    assert!(both.contains("both given") && both.contains("allowed: one of --variance, --sd"));
    assert!(Spread::of(None, None)
        .unwrap_err()
        .contains("none is assumed"));
    assert!(Spread::Sd(-0.3)
        .resolve()
        .unwrap_err()
        .contains("found -0.3"));
    assert!(Spread::Variance(0.0).resolve().is_err());

    let effect = random_effect("ETA_V", "IIV", Spread::Sd(0.3)).unwrap();
    assert_eq!(
        effect.operations,
        [TransformOperation::AddRandomEffect {
            effect: "ETA_V".into(),
            block: "IIV".into(),
            variance: 0.3 * 0.3
        }]
    );
    assert_eq!(effect.record.resolved["ETA_V"]["given"], "sd");
    assert_eq!(
        effect.record.resolved["ETA_V"]["variance"],
        json!(0.3 * 0.3)
    );
}

#[test]
fn a_mapping_and_its_effect_are_stated_together_or_refused() {
    let none = |v| {
        structural_parameter(
            "V",
            20.0,
            "L",
            ParameterDomain::Positive,
            "V_i",
            Mapping::None,
            v,
        )
    };
    let plain = none(None).unwrap();
    assert_eq!(plain.operations.len(), 2);
    assert_eq!(plain.record.arguments["expression"], "V");
    assert!(none(variability("ETA_V", Spread::Sd(0.3)))
        .unwrap_err()
        .contains("allowed: exponential, additive, proportional"));
    for mapping in [
        Mapping::Exponential,
        Mapping::Additive,
        Mapping::Proportional,
    ] {
        let refused = structural_parameter(
            "V",
            20.0,
            "L",
            ParameterDomain::Positive,
            "V_i",
            mapping,
            None,
        )
        .unwrap_err();
        assert!(refused.contains("--effect ID --block BLOCK"), "{refused}");
    }
    let additive = structural_parameter(
        "E0",
        1.0,
        "1",
        ParameterDomain::Real,
        "E0_i",
        Mapping::Additive,
        variability("ETA_E0", Spread::Sd(0.5)),
    )
    .unwrap();
    assert_eq!(additive.record.arguments["expression"], "E0 + ETA_E0");
    let proportional = Mapping::Proportional.text("F", Some("ETA_F"));
    assert_eq!(proportional, "F * (1 + ETA_F)");
    for word in Mapping::WORDS {
        assert!(Mapping::parse(word).is_some());
    }
    assert!(Mapping::parse("lognormal").is_none());
}

/// A correlation is the covariance at the variances the package stores, and the report says
/// all three.
#[test]
fn a_correlation_is_resolved_against_the_stored_variances() {
    let document: Value =
        serde_json::from_slice(&fixture("fixtures/one_compartment_oral.model.json")).unwrap();
    // ETA_CL and ETA_KA have variances 0.09 and 0.16.
    let expansion = correlation(&document, "ETA_CL", "ETA_KA", 0.5).unwrap();
    let expected = 0.5 * (0.09f64 * 0.16).sqrt();
    assert_eq!(
        expansion.operations,
        [TransformOperation::SetCovariance {
            row: "ETA_CL".into(),
            column: "ETA_KA".into(),
            value: expected
        }]
    );
    assert_eq!(expansion.record.resolved["covariance"], json!(expected));
    assert_eq!(
        expansion.record.resolved["variances"]["ETA_KA"],
        json!(0.16)
    );
    let applied = apply_operations(
        &fixture("fixtures/one_compartment_oral.model.json"),
        &expansion.operations,
        Gate::Compile,
    )
    .unwrap();
    let after: Value = serde_json::from_slice(&applied.bytes).unwrap();
    let covariance = &after["scientific_model"]["random_effects"][0]["covariance"];
    assert_eq!(covariance[0][2], json!(expected));
    assert_eq!(covariance[2][0], json!(expected));
    for refused in [1.0, -1.0, 1.5, f64::NAN] {
        assert!(correlation(&document, "ETA_CL", "ETA_KA", refused)
            .unwrap_err()
            .contains("strictly between -1 and 1"));
    }
    assert!(correlation(&document, "ETA_CL", "ETA_CL", 0.5).is_err());
    assert!(correlation(&document, "ETA_CL", "ETA_Q", 0.5)
        .unwrap_err()
        .contains("no random effect `ETA_Q`"));
}
