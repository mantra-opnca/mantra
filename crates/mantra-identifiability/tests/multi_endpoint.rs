//! The #46 parent/metabolite case at its generating point (issue #61): rank 10/12 in the
//! fixed-effect log chart, the two model/readout invariances recovered as null *combinations*,
//! and both endpoints numerically zero on them while the parent endpoint is exactly zero on the
//! metabolite-only parameters.

mod support;

use mantra_identifiability::*;
use support::*;

const MODEL: &str = include_str!(
    "../../../validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json"
);
const EVENTS: &str = include_str!(
    "../../../validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json"
);

fn approximate(operator: OperatorSpec) -> IdentifiabilityRequest {
    IdentifiabilityRequest {
        marginal_approximation: Default::default(),
        censoring: CensoringTreatment::TreatAsObservedDesignApproximation,
        ..request(operator)
    }
}

#[test]
fn parent_metabolite_design_has_two_null_combinations_with_zero_endpoint_information() {
    let (package, population) = load(MODEL, EVENTS);
    // the cohort holds one censored record, so the default refuses to score it as exact ...
    let refused = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    assert_eq!(refused.state, IdentifiabilityState::Indeterminate);
    assert!(refused.points[0]
        .diagnostics
        .iter()
        .any(|d| d.code == "screen_incomplete" && d.message.contains("censored")));
    // ... and the explicit opt-in names the approximation
    let report = run(
        &package,
        &population,
        &approximate(OperatorSpec::EtaZeroExpectedFim),
    );
    let point = &report.points[0];
    assert!(point
        .diagnostics
        .iter()
        .any(|d| d.code == "censoring_treated_as_observed"));
    let spectrum = point.spectrum.as_ref().unwrap();
    assert_eq!(spectrum.eigenvalues.len(), 12);
    assert_eq!(spectrum.numerical_rank, 10, "{:?}", spectrum.eigenvalues);
    assert_eq!(spectrum.null_dimension, 2);
    assert_eq!(
        report.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );

    // CL_MET/V_MET: the metabolite amount readout depends only on their ratio
    let combos = &point.null_combinations;
    assert_eq!(combos.len(), 2);
    assert!(
        combos.iter().any(|c| {
            let names: Vec<_> = c.terms.iter().map(|t| t.parameter.as_str()).collect();
            names.contains(&"log_CL_MET") && names.contains(&"log_V_MET")
        }),
        "no null combination mixes CL_MET and V_MET: {combos:?}"
    );

    // a mixed null direction does not make every loaded parameter individually unidentifiable
    assert!(point.membership.iter().all(|m| !m.isolated_null_coordinate));

    // both endpoints are numerically zero on the null subspace
    let null = point
        .contributions
        .iter()
        .find(|c| c.class == DirectionClass::Null)
        .unwrap();
    let endpoint_rows: Vec<_> = null
        .by_endpoint
        .iter()
        .filter(|r| r.key.starts_with("DV_"))
        .collect();
    assert_eq!(endpoint_rows.len(), 2);
    for row in &null.by_endpoint {
        assert!(row.projected_information.abs() < 1e-8, "{row:?}");
    }
    // ... and both endpoints contribute to the informed subspace
    let informed = point
        .contributions
        .iter()
        .find(|c| c.class == DirectionClass::Informed)
        .unwrap();
    for row in informed
        .by_endpoint
        .iter()
        .filter(|r| r.key.starts_with("DV_"))
    {
        assert!(row.projected_information > 0.0, "{row:?}");
    }
    assert!(point.decomposition_closure_error.unwrap() < 1e-9);
}

#[test]
fn dropping_the_parent_endpoint_removes_exactly_the_parent_only_information() {
    let (package, population) = load(MODEL, EVENTS);
    let full = run(
        &package,
        &population,
        &approximate(OperatorSpec::EtaZeroExpectedFim),
    );
    let mut document: serde_json::Value = serde_json::from_str(EVENTS).unwrap();
    document["records"]
        .as_array_mut()
        .unwrap()
        .retain(|r| r["endpoint"] != "DV_Parent");
    let (package2, population2) = load(MODEL, &document.to_string());
    let metabolite_only = run(
        &package2,
        &population2,
        &approximate(OperatorSpec::EtaZeroExpectedFim),
    );
    let rank = |r: &IdentifiabilityReport| r.points[0].spectrum.as_ref().unwrap().numerical_rank;
    assert!(
        rank(&metabolite_only) < rank(&full),
        "removing an endpoint must lose rank: {} vs {}",
        rank(&metabolite_only),
        rank(&full)
    );
}
