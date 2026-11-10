//! Refusal arms and small accessors of the unit engine, the declared unit definitions and the
//! sample quantiles (issue #324): each case names the refusal it expects and pairs it with a
//! valid input that passes.

use std::collections::BTreeMap;

use mantra_types::quantile::{quantile, quantile_sorted, QuantileType};
use mantra_types::unit_definitions::{
    EquivalenceBasis, MolarMass, PotencyEquivalence, SubstanceDefinition, UnitDefinitions,
    UNIT_DEFINITIONS_SCHEMA,
};
use mantra_types::units::{engine, Quantity, UnitDimension, UnitError, UnitSignature};
use mantra_types::Unit;

fn sig(symbol: &str) -> UnitSignature {
    engine()
        .signature(symbol)
        .unwrap_or_else(|e| panic!("{symbol}: {e}"))
}

#[test]
fn the_engine_names_itself_and_canonicalizes_only_valid_codes() {
    assert_eq!(engine().name(), "ucum-units (UCUM c/s)");
    let a = engine().canonical("mg/L").unwrap_or_else(|e| panic!("{e}"));
    let c = engine()
        .canonical("mg/mL")
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(!a.is_empty());
    assert_ne!(a, c, "mg/L and mg/mL differ in scale");
    match engine().canonical(" mg") {
        Err(UnitError::Invalid { reason, .. }) => assert!(reason.contains("whitespace")),
        other => panic!("padded code accepted: {other:?}"),
    }
}

#[test]
fn exponents_list_the_seven_ucum_dimensions_then_amount() {
    // L T M A Θ Q J N
    assert_eq!(
        sig("mg/L").dimension().exponents(),
        [-3, 0, 1, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        sig("umol/h").dimension().exponents(),
        [0, -1, 0, 0, 0, 0, 0, 1]
    );
    assert_eq!(UnitDimension::DIMENSIONLESS.exponents(), [0; 8]);
}

#[test]
fn a_non_positive_or_non_finite_scale_is_refused() {
    let d = sig("mg").dimension();
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        match UnitSignature::new(d, bad) {
            Err(e @ UnitError::BadScale { .. }) => {
                assert!(e.to_string().contains("non-positive scale"), "{e}");
                assert!(e.to_string().contains("<M>"), "{e}");
            }
            other => panic!("scale {bad} accepted: {other:?}"),
        }
    }
    let ok = UnitSignature::new(d, 1e-3).unwrap_or_else(|e| panic!("{e}"));
    assert!((ok.factor_to(&sig("g")).unwrap_or_else(|e| panic!("{e}")) - 1e-3).abs() < 1e-18);
}

#[test]
fn a_product_or_quotient_whose_scale_leaves_the_doubles_is_refused() {
    let big = UnitSignature::new(sig("m").dimension(), 1e200).unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(big.mul(&big), Err(UnitError::BadScale { .. })));
    let tiny = UnitSignature::new(sig("m").dimension(), 1e-200).unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(tiny.div(&big), Err(UnitError::BadScale { .. })));
    // In range, the scales multiply and divide.
    let km = sig("km");
    assert!((km.mul(&km).unwrap_or_else(|e| panic!("{e}")).scale() - 1e6).abs() < 1e-6);
    assert!((km.div(&sig("mm")).unwrap_or_else(|e| panic!("{e}")).scale() - 1e6).abs() < 1e-6);
}

#[test]
fn substance_exponents_power_and_root_exactly() {
    let one = |e: i8| BTreeMap::from([("morphine".to_string(), e)]);
    let mg = sig("mg").with_substances(one(1));
    let squared = mg.powi(2).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(squared.substances(), &one(2));
    let root = squared.sqrt().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(root.substances(), &one(1));
    assert!((root.scale() - 1e-3).abs() < 1e-18);
    match mg.mul(&sig("g")).unwrap_or_else(|e| panic!("{e}")).sqrt() {
        Err(UnitError::NoRoot { dimension, degree }) => {
            assert_eq!(degree, 2);
            assert!(dimension.contains("{morphine}"), "{dimension}");
        }
        other => panic!("odd substance exponent rooted: {other:?}"),
    }
    let huge = sig("1").with_substances(one(100));
    assert_eq!(huge.powi(2), Err(UnitError::Overflow));
}

#[test]
fn a_special_or_offset_unit_is_refused_as_non_multiplicative() {
    for code in ["Cel", "[degF]", "[pH]"] {
        match engine().signature(code) {
            Err(e @ UnitError::NonMultiplicative { .. }) => {
                assert!(e.to_string().contains("not multiplicative"), "{code}: {e}");
            }
            other => panic!("{code} accepted: {other:?}"),
        }
    }
    assert!(engine().signature("K").is_ok());
}

#[test]
fn a_leading_division_counts_amount_in_the_denominator() {
    assert_eq!(sig("/mol").dimension().amount_exponent(), -1);
    assert_eq!(sig("/(mmol.h)").dimension().amount_exponent(), -1);
    assert_eq!(sig("/h").dimension().amount_exponent(), 0);
}

#[test]
fn quantities_subtract_in_the_left_operand_unit() {
    let a = Quantity::parse(1.0, "g").unwrap_or_else(|e| panic!("{e}"));
    let b = Quantity::parse(250.0, "mg").unwrap_or_else(|e| panic!("{e}"));
    let d = a.checked_sub(&b).unwrap_or_else(|e| panic!("{e}"));
    assert!((d.value() - 0.75).abs() < 1e-15);
    assert_eq!(d.unit(), a.unit());
    let litre = Quantity::parse(1.0, "L").unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(
        a.checked_sub(&litre),
        Err(UnitError::Mismatch { .. })
    ));
}

fn substance(id: &str, grams_per_mole: Option<f64>, reference: bool) -> SubstanceDefinition {
    SubstanceDefinition {
        id: id.to_string(),
        molar_mass: grams_per_mole.map(|value| MolarMass {
            value,
            unit: Unit {
                symbol: "g/mol".to_string(),
            },
        }),
        reference,
        source: None,
    }
}

fn opioids() -> UnitDefinitions {
    UnitDefinitions {
        schema_version: UNIT_DEFINITIONS_SCHEMA.to_string(),
        description: None,
        substances: vec![
            substance("morphine", Some(285.34), true),
            substance("hydromorphone", Some(285.34), false),
            substance("tapentadol", None, false),
        ],
        equivalences: vec![PotencyEquivalence {
            substance: "hydromorphone".to_string(),
            reference: "morphine".to_string(),
            factor: 4.0,
            basis: EquivalenceBasis::Mass,
            source: None,
        }],
    }
}

fn refusal_of(doc: &UnitDefinitions) -> String {
    match doc.resolve() {
        Ok(_) => panic!("document resolved"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn an_equivalence_to_an_undeclared_or_from_a_reference_substance_is_refused() {
    assert!(opioids().resolve().is_ok());
    let mut doc = opioids();
    doc.equivalences[0].reference = "methadone".into();
    let e = refusal_of(&doc);
    assert!(e.contains("no such reference substance is declared"), "{e}");
    let mut doc = opioids();
    doc.equivalences[0].substance = "morphine".into();
    let e = refusal_of(&doc);
    assert!(e.contains("never declared as a source"), "{e}");
}

#[test]
fn merging_a_molar_mass_with_none_is_refused_and_names_both() {
    let a = opioids().resolve().unwrap_or_else(|e| panic!("{e}"));
    let mut doc = opioids();
    doc.substances[2].molar_mass = Some(MolarMass {
        value: 221.34,
        unit: Unit {
            symbol: "g/mol".into(),
        },
    });
    let b = doc.resolve().unwrap_or_else(|e| panic!("{e}"));
    let e = match a.merge(&b) {
        Ok(_) => panic!("conflicting molar masses merged"),
        Err(e) => e.to_string(),
    };
    assert!(e.contains("`tapentadol` is declared differently"), "{e}");
    assert!(e.contains("molar mass none vs 221.34 g/mol"), "{e}");
}

#[test]
fn a_conversion_through_a_mixed_mass_and_amount_unit_is_refused() {
    let d = opioids().resolve().unwrap_or_else(|e| panic!("{e}"));
    let e = match d.conversion("g{morphine}/mol{morphine}", "/mol{morphine}") {
        Ok(c) => panic!("converted: {c:?}"),
        Err(e) => e.to_string(),
    };
    assert!(
        e.contains("mixes mass and amount-of-substance atoms of `morphine`"),
        "{e}"
    );
}

#[test]
fn quantile_types_number_themselves_in_order() {
    let all = [
        QuantileType::Type1,
        QuantileType::Type2,
        QuantileType::Type3,
        QuantileType::Type4,
        QuantileType::Type5,
        QuantileType::Type6,
        QuantileType::Type7,
        QuantileType::Type8,
        QuantileType::Type9,
    ];
    let numbers: Vec<u8> = all.iter().map(|t| t.number()).collect();
    assert_eq!(numbers, (1..=9).collect::<Vec<u8>>());
}

#[test]
fn type_3_takes_the_even_order_statistic_at_a_tie() {
    // n = 4, p = 0.625: n p - 1/2 = 2 exactly, j = 2 is even, so the 2nd order statistic.
    let x = [10.0, 20.0, 30.0, 40.0];
    assert_eq!(quantile_sorted(&x, 0.625, QuantileType::Type3), Some(20.0));
    // p = 0.375: n p - 1/2 = 1, j = 1 is odd, so the next one up.
    assert_eq!(quantile_sorted(&x, 0.375, QuantileType::Type3), Some(20.0));
    // p = 0.875: n p - 1/2 = 3, odd: the 4th.
    assert_eq!(quantile_sorted(&x, 0.875, QuantileType::Type3), Some(40.0));
    let (q, dropped) = quantile(
        &[40.0, f64::NAN, 10.0, 30.0, 20.0],
        0.625,
        QuantileType::Type3,
    );
    assert_eq!((q, dropped), (Some(20.0), 1));
}
