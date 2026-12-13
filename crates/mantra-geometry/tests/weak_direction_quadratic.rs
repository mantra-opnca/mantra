//! Issue #47: the weak-direction probe's realized objective change against the declared metric's
//! own quadratic prediction `1/2 eps^2 lambda` (spec section 10, "weak-direction interpretation").
//!
//! The oracle is the Taylor expansion itself: with the exact implicit-function-theorem Hessian of the
//! scored objective, the symmetric mean `(d+ + d-)/2` equals `1/2 eps^2 lambda + O(eps^4)`, so the
//! ratio's distance from 1 must shrink like `eps^2` as the radius shrinks, at a point that is *not*
//! stationary (the gradient term cancels in the symmetric mean). A step-size error (`eps` for `eps^2`),
//! an inverted eigenvalue, or the antisymmetric part leaking into the mean each break that scaling.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_geometry::{analyze_geometry, GeometryRequest, ProbeScaling};
use mantra_information::InformationKind;
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_types::{SemanticId, SubjectId};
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

fn ratio_at(kind: InformationKind, radius: f64) -> mantra_geometry::QuadraticCheck {
    let report = analyze_geometry(
        &package(),
        &population(),
        &policy(),
        &GeometryRequest {
            information_kind: kind,
            finite_difference_step: 1e-5,
            fixed_chart_radius: radius,
            ..GeometryRequest::default()
        },
    )
    .unwrap();
    let probe = report
        .weak_direction_probes
        .iter()
        .find(|probe| probe.scaling == ProbeScaling::FixedChartRadius)
        .expect("fixed-radius probe");
    probe
        .quadratic_check
        .clone()
        .expect("both branches succeeded")
}

#[test]
fn objective_curvature_prediction_converges_quadratically_in_the_radius() {
    let kind = InformationKind::PopulationLaplaceNllObservedHessian;
    let errors: Vec<f64> = [0.08, 0.04, 0.02]
        .iter()
        .map(|radius| {
            let check = ratio_at(kind, *radius);
            assert!(check.metric_is_objective_curvature);
            (check.ratio.expect("positive prediction") - 1.0).abs()
        })
        .collect();
    // O(eps^2): halving the radius divides the error by about four.
    for pair in errors.windows(2) {
        let factor = pair[0] / pair[1];
        assert!(
            (3.0..5.5).contains(&factor),
            "error should shrink ~4x per halving, got {errors:?}"
        );
    }
    assert!(errors[2] < 5e-3, "{errors:?}");
}

#[test]
fn the_expected_information_prediction_is_flagged_as_not_the_objective_curvature() {
    let check = ratio_at(InformationKind::IndividualExpectedFimAtEtaZero, 0.05);
    assert!(!check.metric_is_objective_curvature);
    assert!(check.predicted_objective_change > 0.0);
}

#[test]
fn analyze_geometry_refuses_profile_probes_instead_of_dropping_them() {
    // Profiles need the explore optimizer; a plain `analyze_geometry` call that silently returned a
    // report without the requested probes would read as "no profile finding".
    let error = analyze_geometry(
        &package(),
        &population(),
        &policy(),
        &GeometryRequest {
            profile_probes: Some(Default::default()),
            ..GeometryRequest::default()
        },
    )
    .unwrap_err();
    assert!(error
        .to_string()
        .contains("analyze_geometry_with_profile_probes"));
}
