//! The pre-fit Laplace expected score information over every coordinate (issue #216).
//!
//! A random intercept/slope trajectory measured with error has four unknowns behind its
//! measurements' covariance: two variances, their covariance and the error. With `m` measurement
//! times the covariance has `m (m + 1) / 2` entries, so one measurement leaves four nulls, two
//! times one, and a repeat or a third time none. The two-times null mixes the residual coordinate
//! with the Omega coordinates, so the separate Omega and residual blocks cannot see it; this
//! operator does, before any fit. The pathway-overlap check of a FREM trajectory runs beside it.

mod support;

use mantra_data::{EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_identifiability::*;
use mantra_model::{ModelPackage, SemanticId};
use mantra_types::SubjectId;
use serde_json::{json, Value};
use support::*;

const LINEAR: &str =
    include_str!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.model.json");
const FLAT: &str =
    include_str!("../../../validation/frem/longitudinal/fixtures/flat_trajectory.model.json");
const LINEAR_EVENTS: &str =
    include_str!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.events.json");

/// The linear trajectory without its response: the covariate process measured with error alone.
fn measurement_only() -> ModelPackage {
    let mut model: Value = serde_json::from_str(LINEAR).unwrap();
    let sm = &mut model["scientific_model"];
    let keep = ["A0", "A1", "SIGMA_W"];
    let parameters: Vec<Value> = sm["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| keep.contains(&p["id"].as_str().unwrap()))
        .cloned()
        .collect();
    sm["parameters"] = json!(parameters);
    sm["random_effects"][0]["effects"] = json!(["ETA_B0", "ETA_B1"]);
    sm["random_effects"][0]["covariance"] = json!([[0.16, -0.004], [-0.004, 0.0009]]);
    let individuals: Vec<Value> = sm["individual_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["id"] != "MU_i")
        .cloned()
        .collect();
    sm["individual_parameters"] = json!(individuals);
    let endpoints: Vec<Value> = sm["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["id"] == "WT_OBS")
        .cloned()
        .collect();
    sm["endpoints"] = json!(endpoints);
    sm["interface"]["outputs"] = json!([]);
    let trajectory = &mut sm["frem"]["trajectories"][0];
    trajectory["associated_effects"] = json!([]);
    trajectory["structural"] = json!(false);
    trajectory["structural_parameters"] = json!([]);
    serde_json::from_value(model).unwrap()
}

/// Twenty subjects, each measured at `times` (a time listed twice is a repeat).
fn design(times: &[f64]) -> SegmentedPopulation {
    let subjects: Vec<SubjectEvents> = (0..20)
        .map(|i| {
            let subject = SubjectId(format!("S{i:02}"));
            SubjectEvents {
                subject: subject.clone(),
                events: times
                    .iter()
                    .enumerate()
                    .map(|(row, &time)| EventRecord {
                        record_values: Default::default(),
                        nominal_time: None,
                        subject: subject.clone(),
                        time,
                        order: None,
                        source_row: i * times.len() + row,
                        endpoint: Some(SemanticId("WT".into())),
                        event: EventKind::Observation { value: 3.2 },
                    })
                    .collect(),
            }
        })
        .collect();
    SegmentedPopulation {
        total_records: subjects.iter().map(|s| s.events.len()).sum(),
        subjects,
        declarations: Default::default(),
    }
}

fn operator() -> OperatorSpec {
    OperatorSpec::LaplaceExpectedScoreInformation {
        virtual_subjects: 8,
        seed: 20_261_024,
        interval_half_width_se: 2.0,
        conditional_hessian_flag_below: 0.0,
    }
}

#[test]
fn the_operator_finds_each_sparse_design_s_nulls_before_a_fit() {
    let package = measurement_only();
    for (times, nulls) in [
        (vec![0.0], 4),
        (vec![0.0, 10.0], 1),
        (vec![0.0, 0.0, 10.0], 0),
        (vec![0.0, 5.0, 10.0], 0),
    ] {
        let report = run(&package, &design(&times), &request(operator()));
        let spectrum = report.points[0].spectrum.as_ref().unwrap();
        assert_eq!(
            spectrum.null_dimension, nulls,
            "{times:?}: {:?}",
            spectrum.eigenvalues
        );
        assert_eq!(
            report.state,
            if nulls > 0 {
                IdentifiabilityState::LocallyUnidentifiableUnderDesign
            } else {
                IdentifiabilityState::LocallyIdentifiedAtTestedPoints
            },
            "{times:?}"
        );
        // Every coordinate is in the operator: fixed effects, the residual and Omega's.
        assert_eq!(report.operator.parameters.len(), 6, "{times:?}");
        assert!(report.operator.stochastic.is_some());
        assert!(report.operator.expectation.contains("unit diagonal"));
    }
}

/// The two-times null is a combination of the residual and the variance components: neither the
/// Omega block nor the residual block alone holds it, so the separately named blocks call the
/// design identified where it is not.
#[test]
fn the_separate_blocks_miss_the_null_that_mixes_them() {
    let package = measurement_only();
    let two_times = design(&[0.0, 10.0]);
    for block in [
        OperatorSpec::OmegaExpectedInformation,
        OperatorSpec::ResidualExpectedInformation,
    ] {
        let report = run(&package, &two_times, &request(block.clone()));
        let spectrum = report.points[0].spectrum.as_ref().unwrap();
        assert_eq!(spectrum.null_dimension, 0, "{block:?}");
    }
    let report = run(&package, &two_times, &request(operator()));
    let point = &report.points[0];
    assert_eq!(point.spectrum.as_ref().unwrap().null_dimension, 1);
    // The null carries both the residual and Omega coordinates.
    let null = &point.null_combinations[0];
    let names: Vec<&str> = null
        .terms
        .iter()
        .map(|term| term.parameter.as_str())
        .collect();
    assert!(names.iter().any(|n| n.contains("SIGMA_W")), "{names:?}");
    assert!(names.iter().any(|n| n.contains("omega")), "{names:?}");
}

/// A trajectory whose two pathways trade against each other (a flat trajectory read linearly)
/// is a null of the design in the report, before a fit refuses it; a random slope separates them.
#[test]
fn the_pathway_overlap_check_runs_before_a_fit() {
    let population = mantra_data::compile_event_document(
        &mantra_data::load_event_document(LINEAR_EVENTS.as_bytes())
            .unwrap()
            .document,
    )
    .unwrap();
    let flat: ModelPackage = serde_json::from_str(FLAT).unwrap();
    let report = run(
        &flat,
        &population,
        &request(OperatorSpec::OmegaExpectedInformation),
    );
    let check = report.pathway_overlap.as_ref().unwrap();
    assert_eq!(check.nulls().count(), 1);
    assert_eq!(
        report.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
    assert!(report
        .diagnostics
        .iter()
        .any(|d| d.code == "trajectory_pathways_not_separable"));
    let linear: ModelPackage = serde_json::from_str(LINEAR).unwrap();
    let report = run(
        &linear,
        &population,
        &request(OperatorSpec::OmegaExpectedInformation),
    );
    assert_eq!(report.pathway_overlap.as_ref().unwrap().nulls().count(), 0);
    // A model with no overlapping trajectory has no section.
    let report = run(
        &measurement_only(),
        &design(&[0.0, 5.0]),
        &request(operator()),
    );
    assert!(report.pathway_overlap.is_none());
}
