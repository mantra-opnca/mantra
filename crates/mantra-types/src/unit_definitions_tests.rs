use super::*;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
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

fn equivalence(from: &str, to: &str, factor: f64, basis: EquivalenceBasis) -> PotencyEquivalence {
    PotencyEquivalence {
        substance: from.to_string(),
        reference: to.to_string(),
        factor,
        basis,
        source: None,
    }
}

const MORPHINE: f64 = 285.34;
const OXYCODONE: f64 = 315.36;
const CREATININE: f64 = 113.12;

fn opioids() -> UnitDefinitions {
    UnitDefinitions {
        schema_version: UNIT_DEFINITIONS_SCHEMA.to_string(),
        description: None,
        substances: vec![
            substance("morphine", Some(MORPHINE), true),
            substance("hydromorphone", Some(MORPHINE), false),
            substance("oxycodone", Some(OXYCODONE), false),
            substance("creatinine", Some(CREATININE), false),
            substance("tapentadol", None, false),
        ],
        equivalences: vec![
            equivalence("hydromorphone", "morphine", 4.0, EquivalenceBasis::Mass),
            equivalence("oxycodone", "morphine", 1.5, EquivalenceBasis::Mass),
        ],
    }
}

fn defs() -> ResolvedUnitDefinitions {
    opioids().resolve().unwrap_or_else(|e| panic!("{e}"))
}

fn factor(from: &str, to: &str) -> f64 {
    defs()
        .conversion(from, to)
        .unwrap_or_else(|e| panic!("{from} -> {to}: {e}"))
        .factor
}

fn refusal(from: &str, to: &str) -> String {
    match defs().conversion(from, to) {
        Ok(c) => panic!("{from} -> {to} must be refused, got {c:?}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn molar_mass_conversions_match_hand_computed_factors() {
    // 1 mg = 1e-3 g; / 285.34 g/mol = 3.5046e-6 mol = 3504.6 nmol.
    assert!(close(
        factor("mg{morphine}", "nmol{morphine}"),
        1e6 / MORPHINE
    ));
    assert!(close(
        factor("nmol{morphine}", "mg{morphine}"),
        MORPHINE / 1e6
    ));
    // 1 ng/mL = 1 ug/L = 1e-6 g/L; / 285.34 = 3.5046e-9 mol/L.
    assert!(close(
        factor("ng{morphine}/mL", "nmol{morphine}/L"),
        1e3 / MORPHINE
    ));
    // Serum creatinine: 1 mg/dL = 0.01 g/L; / 113.12 = 88.40 umol/L, the clinical constant.
    let creatinine = factor("mg{creatinine}/dL", "umol{creatinine}/L");
    assert!(close(creatinine, 1e4 / CREATININE));
    assert!((creatinine - 88.4).abs() < 0.01);
    let c = defs()
        .conversion("mg{morphine}", "nmol{morphine}")
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(c.basis, ConversionBasis::MolarMass);
    assert!(matches!(
        c.steps.as_slice(),
        [ConversionStep::MolarMass { grams_per_mole, .. }] if close(*grams_per_mole, MORPHINE)
    ));
}

#[test]
fn equivalences_convert_to_and_from_their_reference() {
    assert!(close(factor("mg{hydromorphone}", "mg{morphine}"), 4.0));
    assert!(close(factor("mg{morphine}", "mg{hydromorphone}"), 0.25));
    assert!(close(factor("ug{hydromorphone}", "mg{morphine}"), 4e-3));
    // 1 mg oxycodone = 1.5 mg morphine = 1.5e-3 / 285.34 mol = 5.2569 umol of morphine.
    // Oxycodone's own molar mass must not enter: the equivalence is on a mass basis.
    assert!(close(
        factor("mg{oxycodone}", "umol{morphine}"),
        1.5e3 / MORPHINE
    ));
    // From moles of oxycodone, its molar mass enters first.
    assert!(close(
        factor("umol{oxycodone}", "mg{morphine}"),
        OXYCODONE * 1e-3 * 1.5
    ));
    let c = defs()
        .conversion("mg{oxycodone}", "umol{morphine}")
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(c.basis, ConversionBasis::EquivalenceAndMolarMass);
    assert_eq!(c.steps.len(), 2);
}

#[test]
fn an_amount_basis_equivalence_uses_both_molar_masses() {
    // 1 mg X = 0.01 mmol X (100 g/mol) -> 0.02 mmol R (factor 2) -> 4 mg R (200 g/mol).
    let doc = UnitDefinitions {
        schema_version: UNIT_DEFINITIONS_SCHEMA.to_string(),
        description: None,
        substances: vec![
            substance("X", Some(100.0), false),
            substance("R", Some(200.0), true),
        ],
        equivalences: vec![equivalence("X", "R", 2.0, EquivalenceBasis::Amount)],
    };
    let d = doc.resolve().unwrap_or_else(|e| panic!("{e}"));
    let c = d
        .conversion("mg{X}", "mg{R}")
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(close(c.factor, 4.0), "{}", c.factor);
    assert!(close(
        d.conversion("mmol{X}", "mmol{R}")
            .unwrap_or_else(|e| panic!("{e}"))
            .factor,
        2.0
    ));
}

#[test]
fn substances_are_base_dimensions() {
    let d = defs();
    let morphine = d
        .signature("mg{morphine}")
        .unwrap_or_else(|e| panic!("{e}"));
    let hydromorphone = d
        .signature("mg{hydromorphone}")
        .unwrap_or_else(|e| panic!("{e}"));
    let plain = d.signature("mg").unwrap_or_else(|e| panic!("{e}"));
    assert!(!morphine.is_commensurable(&hydromorphone));
    assert!(!morphine.is_commensurable(&plain));
    assert!(morphine.is_commensurable(
        &d.signature("ug{morphine}")
            .unwrap_or_else(|e| panic!("{e}"))
    ));
    // A relative potency: mass cancels, the substances do not.
    let ratio = d
        .signature("mg{morphine}/mg{hydromorphone}")
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(ratio.dimension().is_dimensionless());
    assert_eq!(ratio.substances().get("morphine:mass"), Some(&1));
    assert_eq!(ratio.substances().get("hydromorphone:mass"), Some(&-1));
    assert!(!ratio.is_dimensionless() || !ratio.substances().is_empty());
    // A concentration times a clearance keeps the substance.
    let rate = d
        .signature("mg{morphine}/L")
        .and_then(|c| {
            c.mul(&d.signature("L/h")?)
                .map_err(|e| MantraError::Validation(e.to_string()))
        })
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(rate.is_commensurable(
        &d.signature("ug{morphine}/min")
            .unwrap_or_else(|e| panic!("{e}"))
    ));
    // A substance's mass and its amount are two dimensions: morphine's molar mass keeps its
    // substance, so it turns morphine's amount into morphine's mass and nothing else into
    // anything (an oxycodone mass, or an untagged one, stays refused).
    let molar = d
        .signature("g{morphine}/mol{morphine}")
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(molar.substances().get("morphine:mass"), Some(&1));
    assert_eq!(molar.substances().get("morphine:amount"), Some(&-1));
    let read = |code: &str| d.signature(code).unwrap_or_else(|e| panic!("{e}"));
    let times_molar = |code: &str| read(code).mul(&molar).unwrap();
    assert!(times_molar("umol{morphine}").is_commensurable(&read("ug{morphine}")));
    assert!(!times_molar("umol{oxycodone}").is_commensurable(&read("ug{oxycodone}")));
    assert!(!times_molar("umol").is_commensurable(&read("ug")));
    // So does the unit of a molar conversion factor, `nmol{morphine}/mg{morphine}`.
    let per = read("nmol{morphine}").div(&read("mg{morphine}")).unwrap();
    assert!(read("mg{morphine}")
        .mul(&per)
        .unwrap()
        .is_commensurable(&read("nmol{morphine}")));
    assert!(!read("mg{oxycodone}")
        .mul(&per)
        .unwrap()
        .is_commensurable(&read("nmol{oxycodone}")));
    assert!(!read("mg")
        .mul(&per)
        .unwrap()
        .is_commensurable(&read("nmol")));
    // Exponents follow the atom and its position.
    let inverse = d
        .signature("L/(mg{morphine}.h)")
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(inverse.substances().get("morphine:mass"), Some(&-1));
    let squared = d
        .signature("mg2{morphine}")
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(squared.substances().get("morphine:mass"), Some(&2));
}

#[test]
fn undeclared_annotations_keep_their_ucum_meaning() {
    let d = defs();
    let r = d.read("mL/min/{1.73_m2}").unwrap_or_else(|e| panic!("{e}"));
    assert!(r.signature.substances().is_empty());
    assert_eq!(r.ignored_annotations, vec!["1.73_m2".to_string()]);
    assert!(d
        .read("{au}")
        .unwrap_or_else(|e| panic!("{e}"))
        .signature
        .is_dimensionless());
    // With no definitions, a would-be substance is ignored and listed, as UCUM reads it.
    let none = ResolvedUnitDefinitions::none();
    let r = none.read("mg{morphine}").unwrap_or_else(|e| panic!("{e}"));
    assert!(r
        .signature
        .is_commensurable(&none.signature("mg").unwrap_or_else(|e| panic!("{e}"))));
    assert_eq!(r.ignored_annotations, vec!["morphine".to_string()]);
}

#[test]
fn a_declared_annotation_must_follow_a_mass_or_amount() {
    let d = defs();
    for code in [
        "umol/L{creatinine}",
        "{morphine}",
        "h{morphine}",
        "mg/L{morphine}",
    ] {
        let e = d.read(code).expect_err(code).to_string();
        assert!(e.contains("substance annotation"), "{code}: {e}");
    }
}

#[test]
fn conversions_that_are_not_declared_are_refused_by_name() {
    assert!(refusal("mg", "nmol{morphine}").contains("neither adds nor removes"));
    assert!(refusal("mg{morphine}", "mg").contains("neither adds nor removes"));
    assert!(refusal("mg{hydromorphone}", "mg{oxycodone}").contains("no equivalence"));
    assert!(refusal("mg{tapentadol}", "umol{tapentadol}").contains("molar mass of `tapentadol`"));
    assert!(refusal("mg{morphine}/L", "nmol{morphine}/h").contains("no conversion"));
    assert!(refusal("mg{morphine}/mg{hydromorphone}", "1").contains("more than one substance"));
    assert!(refusal("mg2{morphine}", "nmol{morphine}").contains("exponent"));
    let none = ResolvedUnitDefinitions::none();
    let e = none
        .conversion("mg", "mmol")
        .expect_err("mg -> mmol without definitions")
        .to_string();
    assert!(e.contains("no unit definitions are in scope"), "{e}");
    // Plain scale conversions go through unchanged.
    let c = none
        .conversion("mg/L", "ng/mL")
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(close(c.factor, 1e3));
    assert_eq!(c.basis, ConversionBasis::Ucum);
}

type Mutation = Box<dyn Fn(&mut UnitDefinitions)>;

#[test]
fn malformed_documents_are_refused_by_name() {
    let cases: Vec<(&str, Mutation)> = vec![
        (
            "schema_version",
            Box::new(|d| d.schema_version = "x".into()),
        ),
        (
            "declared twice",
            Box::new(|d| {
                d.substances
                    .push(substance("morphine", Some(MORPHINE), true))
            }),
        ),
        (
            "not a mass per amount",
            Box::new(|d| {
                d.substances[0].molar_mass = Some(MolarMass {
                    value: 1.0,
                    unit: Unit {
                        symbol: "g/L".into(),
                    },
                })
            }),
        ),
        (
            "not positive",
            Box::new(|d| {
                if let Some(m) = d.substances[0].molar_mass.as_mut() {
                    m.value = -1.0;
                }
            }),
        ),
        (
            "must be ASCII",
            Box::new(|d| d.substances[1].id = "hydro morphone".into()),
        ),
        (
            "not declared `reference: true`",
            Box::new(|d| d.equivalences[0].reference = "oxycodone".into()),
        ),
        (
            "declared twice",
            Box::new(|d| {
                let again = d.equivalences[0].clone();
                d.equivalences.push(again);
            }),
        ),
        (
            "no such substance",
            Box::new(|d| d.equivalences[0].substance = "codeine".into()),
        ),
        (
            "not positive and finite",
            Box::new(|d| d.equivalences[0].factor = 0.0),
        ),
    ];
    for (expected, mutate) in cases {
        let mut doc = opioids();
        mutate(&mut doc);
        let e = doc.resolve().expect_err(expected).to_string();
        assert!(e.contains(expected), "expected `{expected}` in: {e}");
    }
}

#[test]
fn merging_agrees_or_refuses() {
    let a = defs();
    let mut doc = opioids();
    doc.description = Some("the same constants".into());
    let b = doc.resolve().unwrap_or_else(|e| panic!("{e}"));
    let merged = a.merge(&b).unwrap_or_else(|e| panic!("{e}"));
    assert!(merged.substance_ids().any(|id| id == "oxycodone"));
    assert!(a.merge(&ResolvedUnitDefinitions::none()).is_ok());
    let mut other = opioids();
    if let Some(m) = other.substances[0].molar_mass.as_mut() {
        m.value = 285.0;
    }
    let e = a
        .merge(&other.resolve().unwrap_or_else(|e| panic!("{e}")))
        .expect_err("conflicting molar mass")
        .to_string();
    assert!(e.contains("declared differently"), "{e}");
    let mut other = opioids();
    other.equivalences[0].factor = 5.0;
    let e = a
        .merge(&other.resolve().unwrap_or_else(|e| panic!("{e}")))
        .expect_err("conflicting equivalence")
        .to_string();
    assert!(e.contains("declared differently"), "{e}");
}

#[test]
fn the_digest_is_canonical() {
    let a = opioids().digest().unwrap_or_else(|e| panic!("{e}"));
    let json = serde_json::to_string_pretty(&opioids()).unwrap_or_else(|e| panic!("{e}"));
    let back: UnitDefinitions = serde_json::from_str(&json).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(a, back.digest().unwrap_or_else(|e| panic!("{e}")));
    let mut changed = opioids();
    changed.equivalences[1].factor = 1.6;
    assert_ne!(a, changed.digest().unwrap_or_else(|e| panic!("{e}")));
    assert_eq!(defs().digest(), Some(a.as_str()));
}
