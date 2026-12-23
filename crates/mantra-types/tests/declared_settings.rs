//! Declared settings this crate checks on its own (issue #324): a state start's equilibration
//! refuses each number of the wrong sign and names the field; the ODE gradient realization reads
//! exactly its two names; a molar mass in a unit that does not parse is refused naming its
//! substance; the base-2 exponential and logarithm are each other's inverse.

use mantra_types::equilibration::{RootMethod, StartEquilibration};
use mantra_types::unit_definitions::{
    MolarMass, SubstanceDefinition, UnitDefinitions, UNIT_DEFINITIONS_SCHEMA,
};
use mantra_types::{math, MantraError, OdeGradientRealization, Unit};
use std::collections::BTreeMap;

fn equilibration() -> StartEquilibration {
    StartEquilibration {
        method: RootMethod::Newton,
        residual_tolerance: 1e-10,
        absolute_floor: 1e-12,
        max_iterations: 50,
        covariates: BTreeMap::new(),
        assignment: None,
    }
}

fn refusal(declared: &StartEquilibration) -> String {
    match declared.validate() {
        Err(MantraError::Validation(message)) => message,
        other => panic!("{declared:?}: {other:?}"),
    }
}

#[test]
fn an_equilibration_refuses_each_undeclarable_number_by_its_field() {
    let mut declared = equilibration();
    declared.covariates.insert("DOSE".into(), 2.5);
    declared.assignment = Some("wash".into());
    assert!(declared.validate().is_ok());

    let mut zero = equilibration();
    zero.residual_tolerance = 0.0;
    assert!(refusal(&zero).contains("residual_tolerance must be finite and positive; got 0"));
    let mut floor = equilibration();
    floor.absolute_floor = f64::INFINITY;
    assert!(refusal(&floor).contains("absolute_floor must be finite and positive"));
    let mut none = equilibration();
    none.max_iterations = 0;
    assert_eq!(
        refusal(&none),
        "a state start's equilibration max_iterations must be at least one"
    );
    let mut blank = equilibration();
    blank.assignment = Some("  ".into());
    assert_eq!(
        refusal(&blank),
        "a state start's equilibration names a blank state assignment"
    );
    let mut covariate = equilibration();
    covariate.covariates.insert("WT".into(), f64::NAN);
    assert_eq!(
        refusal(&covariate),
        "a state start's equilibration sets covariate WT to NaN, which is not finite"
    );
}

#[test]
fn the_ode_gradient_realization_reads_exactly_its_names() {
    assert_eq!(
        OdeGradientRealization::NAMES,
        &["forward", "checkpointed_adjoint", "contracted_adjoint"]
    );
    assert_eq!(
        OdeGradientRealization::parse("forward"),
        Some(OdeGradientRealization::Forward)
    );
    assert_eq!(
        OdeGradientRealization::parse("checkpointed_adjoint"),
        Some(OdeGradientRealization::CheckpointedAdjoint)
    );
    assert_eq!(
        OdeGradientRealization::parse("contracted_adjoint"),
        Some(OdeGradientRealization::ContractedAdjoint)
    );
    assert!(!OdeGradientRealization::CheckpointedAdjoint.is_forward());
    assert!(!OdeGradientRealization::ContractedAdjoint.is_forward());
    assert_eq!(OdeGradientRealization::parse("adjoint"), None);
}

#[test]
fn a_molar_mass_in_a_unit_that_does_not_parse_is_refused_naming_its_substance() {
    let document = |symbol: &str| UnitDefinitions {
        schema_version: UNIT_DEFINITIONS_SCHEMA.to_string(),
        description: None,
        substances: vec![SubstanceDefinition {
            id: "morphine".into(),
            molar_mass: Some(MolarMass {
                value: 285.34,
                unit: Unit {
                    symbol: symbol.into(),
                },
            }),
            reference: true,
            source: None,
        }],
        equivalences: Vec::new(),
    };
    assert!(document("g/mol").resolve().is_ok());
    match document("g/notaunit").resolve() {
        Err(MantraError::Validation(message)) => assert!(
            message.contains("substance `morphine` molar mass:"),
            "{message}"
        ),
        other => panic!("{other:?}"),
    }
}

#[test]
fn base_two_exponential_and_logarithm_invert_each_other() {
    assert_eq!(math::exp2(10.0), 1024.0);
    assert_eq!(math::log2(1024.0), 10.0);
    assert_eq!(math::exp2(-1.0), 0.5);
    for x in [-3.25, 0.0, 0.5, 7.75] {
        assert!((math::log2(math::exp2(x)) - x).abs() < 1e-15);
    }
}
