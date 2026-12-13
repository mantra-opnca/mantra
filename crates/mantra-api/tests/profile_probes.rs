//! The geometry report with profile probes (issue #47): a probe whose profile cannot complete stays
//! in the report with its status instead of being dropped, and the report's status and diagnostics
//! say so. The values of a completed profile against the straight probe are checked where the
//! quadratic is known, in `mantra-geometry`'s `weak_direction_quadratic` test.

use mantra_api::geometry_probes::analyze_geometry_with_profile_probes;
use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_geometry::profile_probes::{ProfileProbePointStatus, ProfileProbeRequest};
use mantra_geometry::{GeometryReport, GeometryRequest};
use mantra_information::InformationKind;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_types::{SemanticId, Status, SubjectId};
use serde_json::json;

fn package() -> ModelPackage {
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "agq-geometry",
                "parameters": [
                    {"id": "KE", "value": 0.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA", "value": 5.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[0.6]]}],
                "individual_parameters": [
                    {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "KE"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}}
                ],
                "components": [{
                    "kind": "matrix_exponential", "id": "PK", "compartments": ["Central"], "transfers": [],
                    "eliminations": [{"compartment": "Central", "rate": "ke"}],
                    "dose_compartment": "Central"
                }],
                "endpoints": [{"id": "DV", "component": "PK",
                               "prediction": {"compartment": {"id": "Central"}},
                               "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package
}

fn population() -> SegmentedPopulation {
    let rows: [(&str, &[(f64, f64)]); 5] = [
        ("a", &[(2.0, 61.0), (9.0, 14.0)]),
        ("b", &[(3.0, 40.0)]),
        ("c", &[(1.5, 78.0)]),
        ("d", &[(6.0, 12.0)]),
        ("e", &[(4.0, 55.0)]),
    ];
    let mut records = Vec::new();
    for (name, observations) in rows {
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(name.into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        });
        for (row, (time, value)) in observations.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: Some(SemanticId("DV".into())),
                subject: SubjectId(name.into()),
                time: *time,
                order: None,
                source_row: row + 1,
                event: EventKind::Observation { value: *value },
            });
        }
    }
    compile_events(&records).unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn request(kind: InformationKind, probes: Option<ProfileProbeRequest>) -> GeometryRequest {
    GeometryRequest {
        information_kind: kind,
        finite_difference_step: 1e-5,
        fixed_chart_radius: 0.05,
        profile_probes: probes,
        ..GeometryRequest::default()
    }
}

#[test]
fn without_profile_probes_the_report_is_the_geometry_report_alone() {
    let report = analyze_geometry_with_profile_probes(
        &package(),
        &population(),
        &policy(),
        &request(InformationKind::PopulationLaplaceNllObservedHessian, None),
    )
    .unwrap();
    assert!(report.profile_probes.is_empty());
    assert!(!report.weak_direction_probes.is_empty());
}

#[test]
fn probe_settings_are_validated_before_anything_runs() {
    let error = analyze_geometry_with_profile_probes(
        &package(),
        &population(),
        &policy(),
        &GeometryRequest {
            fixed_chart_radius: -1.0,
            ..request(
                InformationKind::PopulationLaplaceNllObservedHessian,
                Some(Default::default()),
            )
        },
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("fixed_chart_radius"), "{error}");
}

/// The profile of every weak direction that the straight probes selected, in their order: none is
/// dropped, whatever became of its profile.
fn assert_one_profile_per_straight_probe(report: &GeometryReport) {
    assert_eq!(
        report.profile_probes.len(),
        report.weak_direction_probes.len()
    );
    for (profile, straight) in report
        .profile_probes
        .iter()
        .zip(&report.weak_direction_probes)
    {
        assert_eq!(profile.direction_index, straight.direction_index);
        assert_eq!(profile.eigenvalue, straight.eigenvalue);
        assert_eq!(profile.chart_radius, straight.chart_radius);
        assert_eq!(profile.scaling, straight.scaling);
        assert_eq!(profile.capped, straight.capped);
    }
}

#[test]
fn a_profile_that_runs_out_of_iterations_keeps_every_point_and_warns() {
    let report = analyze_geometry_with_profile_probes(
        &package(),
        &population(),
        &policy(),
        &request(
            InformationKind::PopulationLaplaceNllObservedHessian,
            Some(ProfileProbeRequest {
                points_per_side: 2,
                max_iterations: 1,
                ..ProfileProbeRequest::default()
            }),
        ),
    )
    .unwrap();
    assert_eq!(report.status, Status::Warning);
    assert!(report
        .diagnostics
        .iter()
        .any(|d| d.code == "profile_probe_points_incomplete" && d.status == Status::Warning));
    assert_one_profile_per_straight_probe(&report);
    for probe in &report.profile_probes {
        assert_eq!(probe.status, Status::Warning);
        assert_eq!(probe.error, None);
        // 2 * points_per_side + 1 points, `t = 0` and `+-radius` included, none dropped.
        assert_eq!(probe.points.len(), 5);
        assert!(probe
            .points
            .iter()
            .all(|p| p.status == ProfileProbePointStatus::ProfileNotConverged));
        let denominators = probe.denominators.as_ref().unwrap();
        assert_eq!(denominators.requested, 5);
        assert_eq!(denominators.profile_not_converged, 5);
        // The straight probe's own quadratic prediction is carried beside every point.
        for point in &probe.points {
            let expected = 0.5 * point.t * point.t * probe.eigenvalue;
            assert!(
                (point.quadratic_prediction - expected).abs() <= 1e-15 * expected.abs().max(1.0)
            );
        }
        let ts: Vec<f64> = probe.points.iter().map(|p| p.t).collect();
        assert_eq!(ts.first().map(|t| -t), ts.last().copied());
        assert!(ts.contains(&0.0));
        // The profiled direction is a unit vector over every chart coordinate of the report.
        let norm: f64 = probe.unit_direction.iter().map(|v| v.value * v.value).sum();
        assert!((norm - 1.0).abs() < 1e-12, "{norm}");
        assert_eq!(
            probe.unit_direction.len(),
            report.information.parameters.len()
        );
    }
}

#[test]
fn a_profile_that_cannot_run_stays_in_the_report_as_a_failed_probe_with_its_error() {
    // The Omega and residual information blocks are labelled in their own charts, which are not
    // the model's chart coordinates a profile can move: the profile refuses by naming the label.
    for (kind, label) in [
        (
            InformationKind::OmegaExpectedInformationLogCholesky,
            "omega_cholesky_log_diag[ETA_KE]",
        ),
        (
            InformationKind::ResidualExpectedInformationLogPositive,
            "SIGMA",
        ),
    ] {
        let report = analyze_geometry_with_profile_probes(
            &package(),
            &population(),
            &policy(),
            &request(kind, Some(ProfileProbeRequest::default())),
        )
        .unwrap();
        assert_eq!(report.status, Status::Failed, "{kind:?}");
        assert!(report
            .diagnostics
            .iter()
            .any(|d| d.code == "profile_probe_failed" && d.status == Status::Failed));
        assert_one_profile_per_straight_probe(&report);
        for probe in &report.profile_probes {
            assert_eq!(probe.status, Status::Failed);
            assert!(probe.points.is_empty() && probe.denominators.is_none());
            assert!(probe.anchor_objective.is_none());
            let error = probe.error.as_ref().unwrap();
            assert!(
                error.contains(&format!(
                    "direction coordinate \"{label}\" is not a model chart coordinate"
                )),
                "{error}"
            );
            // The direction the straight probe moved along is still reported.
            assert!(!probe.unit_direction.is_empty());
        }
    }
}
