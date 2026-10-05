//! Design ablations (issue #61): early/late time removal, dose-route change, and the difference
//! between individual and population information, each altering the expected subspace in the
//! analytically predicted way.

mod support;

use mantra_identifiability::*;
use serde_json::{json, Value};
use support::*;

const MODEL: &str = include_str!("../../../validation/design_sampling/fixtures/oral.model.json");
const EVENTS: &str = include_str!("../../../validation/design_sampling/fixtures/oral.events.json");

fn with_observation_times(times: &[f64]) -> String {
    let mut document: Value = serde_json::from_str(EVENTS).unwrap();
    let records = document["records"].as_array_mut().unwrap();
    let mut template = Vec::new();
    let mut row = 0usize;
    for r in records.iter().filter(|r| r["kind"] == "dose") {
        template.push(r.clone());
    }
    let mut out = Vec::new();
    for dose in template {
        let subject = dose["subject"].clone();
        let mut dose = dose;
        dose["source_row"] = json!(row);
        row += 1;
        out.push(dose);
        for t in times {
            out.push(
                json!({"subject": subject, "time": t, "order": null, "source_row": row,
                            "kind": "observation", "value": 1.0}),
            );
            row += 1;
        }
    }
    *records = out;
    document.to_string()
}

fn report_for(events: &str) -> IdentifiabilityReport {
    let (package, population) = load(MODEL, events);
    run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    )
}

#[test]
fn late_only_sampling_leaves_the_absorption_rate_weak_not_the_clearance() {
    // Past ~5 absorption half-lives dC/dlog(Ka) is exponentially small, so the sole weak
    // direction is the one that loads on log_Ka; the early-inclusive design has none.
    let full = report_for(&with_observation_times(&[1.0, 2.0, 6.0, 12.0, 24.0]));
    let late = report_for(&with_observation_times(&[18.0, 24.0, 36.0, 48.0]));
    assert_eq!(
        full.state,
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    );
    let spectrum = late.points[0].spectrum.as_ref().unwrap();
    assert_ne!(
        late.state,
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    );
    let weakest = &spectrum.directions[spectrum.directions.len() - 1];
    assert!(matches!(
        weakest.class,
        DirectionClass::Weak | DirectionClass::Null
    ));
    let ka_loading = weakest
        .loadings
        .iter()
        .find(|l| l.parameter.ends_with("Ka"))
        .map_or(0.0, |l| l.loading.abs());
    assert!(
        ka_loading > 0.9,
        "weakest direction should be log_Ka, got {weakest:?}"
    );
    // and the information it carries is orders of magnitude below the early-inclusive design's
    let full_spectrum = full.points[0].spectrum.as_ref().unwrap();
    assert!(
        spectrum.smallest_eigenvalue < 1e-3 * full_spectrum.smallest_eigenvalue,
        "{} vs {}",
        spectrum.smallest_eigenvalue,
        full_spectrum.smallest_eigenvalue
    );
}

#[test]
fn early_only_sampling_with_two_times_cannot_support_three_coordinates() {
    let early = report_for(&with_observation_times(&[0.25, 0.5]));
    let spectrum = early.points[0].spectrum.as_ref().unwrap();
    assert_eq!(spectrum.numerical_rank, 2);
    assert_eq!(
        early.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
}

#[test]
fn a_dose_route_the_model_does_not_declare_is_a_failed_point_not_a_coerced_design() {
    // An intravenous bolus into an extravascular-first-order model is an explicit validation
    // error in the engine; the assessment reports a failed, indeterminate point carrying that
    // error, and counts it in the denominators, instead of scoring some other design.
    let mut document: Value =
        serde_json::from_str(&with_observation_times(&[0.5, 1.0, 2.0, 6.0, 12.0])).unwrap();
    for record in document["records"].as_array_mut().unwrap() {
        if record["kind"] == "dose" {
            record["administration"] = json!("iv");
        }
    }
    let (package, population) = load(MODEL, &document.to_string());
    let report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    assert_eq!(report.state, IdentifiabilityState::Indeterminate);
    assert_eq!(report.denominators.points_failed, 1);
    assert_eq!(report.denominators.points_assessed, 0);
    let point = &report.points[0];
    assert!(point.spectrum.is_none());
    assert!(point
        .error
        .as_ref()
        .unwrap()
        .contains("intravenous bolus dose event used with a one_compartment_linear model"));
}

#[test]
fn individual_information_can_be_null_while_the_population_design_is_not() {
    // One observation per subject: each subject alone has rank 1 for any three coordinates.
    // Staggering the three sampling times across subjects makes the population operator full
    // rank. Neither statement generalizes to the other.
    let times = [2.0, 6.0, 12.0];
    let mut document: Value = serde_json::from_str(EVENTS).unwrap();
    let records = document["records"].as_array_mut().unwrap();
    let mut out = Vec::new();
    let mut row = 0usize;
    let subjects: Vec<Value> = records
        .iter()
        .filter(|r| r["kind"] == "dose")
        .cloned()
        .collect();
    for (subject_index, mut dose) in subjects.into_iter().enumerate() {
        let subject = dose["subject"].clone();
        dose["source_row"] = json!(row);
        row += 1;
        out.push(dose);
        out.push(
            json!({"subject": subject, "time": times[subject_index % 3], "order": null,
                        "source_row": row, "kind": "observation", "value": 1.0}),
        );
        row += 1;
    }
    *records = out;
    let (package, population) = load(MODEL, &document.to_string());
    let population_report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    assert_eq!(
        population_report.state,
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    );
    let first = population.filter_subjects(|s| s.subject.0 == population.subjects[0].subject.0);
    let individual = run(&package, &first, &request(OperatorSpec::EtaZeroExpectedFim));
    assert_eq!(
        individual.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
    assert_eq!(
        individual.points[0]
            .spectrum
            .as_ref()
            .unwrap()
            .numerical_rank,
        1
    );
    // the limitations text names the random-effect treatment instead of claiming either
    assert!(population_report
        .limitations
        .iter()
        .any(|l| l.contains("population level") && l.contains("does not claim")));
}
