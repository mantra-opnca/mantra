//! Exact continuous null (issue #61): an amount readout of a one-compartment IV bolus depends on
//! the parameters only through CL/V, so the information operator has the joint scale direction
//! (1, 1) in (log CL, log V) as its null and the ratio as the estimable combination, not two
//! independently unidentifiable coordinates.

mod support;

use mantra_identifiability::*;
use support::*;

const MODEL: &str = include_str!(
    "../../../validation/identifiability_design/fixtures/amount_one_compartment.model.json"
);
const EVENTS: &str = include_str!(
    "../../../validation/identifiability_design/fixtures/amount_one_compartment.events.json"
);

#[test]
fn amount_readout_reports_the_joint_scale_null_and_the_identifiable_ratio() {
    let (package, population) = load(MODEL, EVENTS);
    let report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    assert_eq!(
        report.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
    let point = &report.points[0];
    let spectrum = point.spectrum.as_ref().unwrap();
    assert_eq!(spectrum.numerical_rank, 1);
    assert_eq!(spectrum.null_dimension, 1);

    let null = &point.null_combinations[0];
    let coefficient = |name: &str| {
        null.terms
            .iter()
            .find(|t| t.parameter.ends_with(name))
            .unwrap_or_else(|| panic!("{name} missing from {null:?}"))
            .loading
    };
    // null combination: log CL + log V (equal coefficients), so scaling both together is invisible
    assert!((coefficient("CL") - 1.0).abs() < 1e-6);
    assert!((coefficient("V") - 1.0).abs() < 1e-6);
    // estimable combination: log CL - log V, the (log) elimination rate
    let estimable = &point.estimable_combinations[0];
    let cl = estimable
        .terms
        .iter()
        .find(|t| t.parameter.ends_with("CL"))
        .unwrap()
        .loading;
    let v = estimable
        .terms
        .iter()
        .find(|t| t.parameter.ends_with('V'))
        .unwrap()
        .loading;
    assert!(
        (cl + v).abs() < 1e-6,
        "estimable combination must be CL - V, got {estimable:?}"
    );

    // neither coordinate is individually unidentifiable: each axis is half in the null subspace
    for membership in &point.membership {
        assert!(!membership.isolated_null_coordinate);
        assert!((membership.null - 0.5).abs() < 1e-6, "{membership:?}");
    }
}

#[test]
fn the_null_subspace_receives_no_information_from_any_record() {
    let (package, population) = load(MODEL, EVENTS);
    let report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    let contributions = report.points[0]
        .contributions
        .iter()
        .find(|c| c.class == DirectionClass::Null)
        .unwrap();
    assert!(contributions.total_projected_information.abs() < 1e-8);
    for row in contributions
        .by_subject
        .iter()
        .chain(&contributions.by_record_state)
    {
        assert!(row.projected_information.abs() < 1e-8, "{row:?}");
    }
    // while the informed direction takes everything from the observed records
    let informed = report.points[0]
        .contributions
        .iter()
        .find(|c| c.class == DirectionClass::Informed)
        .unwrap();
    let observed = informed
        .by_record_state
        .iter()
        .find(|r| r.key == "observed")
        .unwrap();
    assert!((observed.fraction.unwrap() - 1.0).abs() < 1e-9);
}
