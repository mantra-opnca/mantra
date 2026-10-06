//! Record states stay distinct (issue #61): missing and excluded observations contribute zero
//! information but remain counted, realized observed values are never read by the expected
//! design calculation, and a censored record is never silently scored as an exact observation.

mod support;

use mantra_identifiability::*;
use serde_json::{json, Value};
use support::*;

const MODEL: &str = include_str!("../../../validation/design_sampling/fixtures/oral.model.json");
const EVENTS: &str = include_str!("../../../validation/design_sampling/fixtures/oral.events.json");

fn transform(f: impl Fn(&mut Value)) -> String {
    let mut document: Value = serde_json::from_str(EVENTS).unwrap();
    for record in document["records"].as_array_mut().unwrap() {
        f(record);
    }
    document.to_string()
}

fn spectrum_of(events: &str, request: &IdentifiabilityRequest) -> IdentifiabilityReport {
    let (package, population) = load(MODEL, events);
    run(&package, &population, request)
}

#[test]
fn realized_values_are_not_read_by_the_expected_design_calculation() {
    let base = spectrum_of(EVENTS, &request(OperatorSpec::EtaZeroExpectedFim));
    let changed = transform(|r| {
        if r["kind"] == "observation" {
            r["value"] = json!(123.456);
        }
    });
    let altered = spectrum_of(&changed, &request(OperatorSpec::EtaZeroExpectedFim));
    assert_eq!(
        base.points[0].spectrum.as_ref().unwrap().eigenvalues,
        altered.points[0].spectrum.as_ref().unwrap().eigenvalues
    );
}

#[test]
fn missing_and_excluded_records_add_no_information_but_stay_counted() {
    let base = spectrum_of(EVENTS, &request(OperatorSpec::EtaZeroExpectedFim));
    let late_dropped = transform(|r| {
        if r["kind"] == "observation" && r["time"] == 12.0 {
            *r = json!({"subject": r["subject"], "time": 12.0, "order": null,
                        "source_row": r["source_row"], "kind": "missing_observation"});
        }
    });
    let late_excluded = transform(|r| {
        if r["kind"] == "observation" && r["time"] == 12.0 {
            *r = json!({"subject": r["subject"], "time": 12.0, "order": null,
                        "source_row": r["source_row"], "kind": "excluded_observation",
                        "value": 0.5, "reason": "assay failure"});
        }
    });
    let missing = spectrum_of(&late_dropped, &request(OperatorSpec::EtaZeroExpectedFim));
    let excluded = spectrum_of(&late_excluded, &request(OperatorSpec::EtaZeroExpectedFim));

    let subjects = base.points[0].record_counts["observed"] / 3;
    assert_eq!(missing.points[0].record_counts["missing"], subjects);
    assert_eq!(excluded.points[0].record_counts["excluded"], subjects);
    assert_eq!(missing.points[0].record_counts["observed"], 2 * subjects);

    // zero information from the dropped records, exactly as if the time were never sampled
    let two_times = {
        let mut document: Value = serde_json::from_str(EVENTS).unwrap();
        document["records"]
            .as_array_mut()
            .unwrap()
            .retain(|r| !(r["kind"] == "observation" && r["time"] == 12.0));
        document.to_string()
    };
    let truncated = spectrum_of(&two_times, &request(OperatorSpec::EtaZeroExpectedFim));
    let eigenvalues =
        |r: &IdentifiabilityReport| r.points[0].spectrum.as_ref().unwrap().eigenvalues.clone();
    for ((a, b), c) in eigenvalues(&missing)
        .iter()
        .zip(eigenvalues(&excluded).iter())
        .zip(eigenvalues(&truncated).iter())
    {
        assert!((a - c).abs() <= 1e-9 * c.abs().max(1.0), "{a} vs {c}");
        assert!((b - c).abs() <= 1e-9 * c.abs().max(1.0), "{b} vs {c}");
    }
    // and strictly less information than the full design
    assert!(eigenvalues(&missing)[0] < eigenvalues(&base)[0]);
    // the by-record-state rollup lists the dropped records with zero projected information
    let informed = missing.points[0]
        .contributions
        .iter()
        .find(|c| c.class == DirectionClass::Informed)
        .unwrap();
    let row = informed
        .by_record_state
        .iter()
        .find(|r| r.key == "missing")
        .unwrap();
    assert_eq!(row.records, subjects);
    assert_eq!(row.projected_information, 0.0);
}

#[test]
fn a_censored_record_is_refused_unless_the_approximation_is_declared() {
    let censored = transform(|r| {
        if r["kind"] == "observation" && r["time"] == 12.0 && r["subject"] == "subject-1" {
            *r = json!({"subject": r["subject"], "time": 12.0, "order": null,
                        "source_row": r["source_row"], "kind": "censored_observation", "lloq": 0.5});
        }
    });
    let refused = spectrum_of(&censored, &request(OperatorSpec::EtaZeroExpectedFim));
    assert_eq!(refused.state, IdentifiabilityState::Indeterminate);
    assert_eq!(refused.points[0].record_counts["censored"], 1);

    let accepted = spectrum_of(
        &censored,
        &IdentifiabilityRequest {
            marginal_approximation: Default::default(),
            censoring: CensoringTreatment::TreatAsObservedDesignApproximation,
            ..request(OperatorSpec::EtaZeroExpectedFim)
        },
    );
    assert_eq!(
        accepted.state,
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    );
    assert!(accepted.points[0]
        .diagnostics
        .iter()
        .any(|d| d.code == "censoring_treated_as_observed"));
}

#[test]
fn a_pre_fit_request_with_a_fitted_point_or_the_reverse_is_an_error() {
    let (package, population) = load(MODEL, EVENTS);
    let mut fitted = lineage();
    fitted.fitted_model_hash = Some("fit".into());
    let plan = plan_of(&package);
    let error = assess(
        &plan,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
        &mantra_model::RuntimePolicy::default(),
        fitted,
    )
    .unwrap_err();
    assert!(error.to_string().contains("post_fit"), "{error}");
    let post = IdentifiabilityRequest {
        marginal_approximation: Default::default(),
        mode: AssessmentMode::PostFit,
        ..request(OperatorSpec::EtaZeroExpectedFim)
    };
    let error = assess(
        &plan,
        &population,
        &post,
        &mantra_model::RuntimePolicy::default(),
        lineage(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("--fit-report"), "{error}");
}
