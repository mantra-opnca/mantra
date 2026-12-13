//! Issue #252 follow-up: `analyze_geometry` with the adaptive Gauss-Hermite observed Hessian.
//!
//! The information operator, the weak-direction probes' objective changes and the provenance all
//! name and score the *same* objective. The oracle is `mantra_reference::agq` (its own Hermite rule,
//! mode search and Hessian), fed only the production conditional density. Each test fails under the
//! plausible wrong implementation it targets: probes scored by the Laplace objective beside an
//! adaptive operator, a provenance that still says `LaplaceContinuous`, curvature of an observed
//! Hessian reported as intrinsic, or the Laplace STOP-gradient diagnostic offered for an adaptive
//! kind.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::conditional_nll;
use mantra_geometry::{analyze_geometry, GeometryRequest, WeakDirectionProbe};
use mantra_information::InformationKind;
use mantra_manifolds::SpdPoint;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, ModelPackage, RuntimePolicy,
};
use mantra_reference::agq::{reference_agq_nll, Variant};
use mantra_types::{SemanticId, SubjectId};
use serde_json::json;
use std::num::NonZeroUsize;

const NODES: usize = 5;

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

fn request(kind: InformationKind) -> GeometryRequest {
    GeometryRequest {
        information_kind: kind,
        finite_difference_step: 1e-5,
        ..GeometryRequest::default()
    }
}

fn agq_kind(nodes: usize) -> InformationKind {
    InformationKind::PopulationAgqNllObservedHessian {
        nodes_per_dimension: NonZeroUsize::new(nodes).unwrap(),
        grid_factor: Default::default(),
        anchor: mantra_model::GridAnchor::default(),
    }
}

/// `theta = [log_KE, log_SIGMA, omega_log_cholesky_0_0]` -> the independent reference total.
fn reference_total(theta: &[f64], nodes: usize, variant: Variant) -> f64 {
    let base: ExecutableModelPlan = package().compile().unwrap();
    let (fixed, rest) = theta.split_at(1);
    let (residual, omega) = rest.split_at(1);
    let plan = base
        .with_fixed_log_coordinates(fixed)
        .unwrap()
        .with_residual_log_coordinates(residual)
        .unwrap();
    let matrix = SpdPoint::from_coordinates(1, omega)
        .unwrap()
        .matrix()
        .clone();
    let plan = plan.with_omega(&matrix).unwrap();
    population()
        .subjects
        .iter()
        .map(|subject| {
            let q = |eta: &[f64]| -> f64 {
                conditional_nll(&plan, subject, eta, GenericOdeSolverPolicy::default())
                    .unwrap_or(f64::INFINITY)
            };
            reference_agq_nll(&q, &[0.0], nodes, variant)
                .expect("reference mode search converges")
                .nll
        })
        .sum()
}

fn probe_point(baseline: &[f64], probe: &WeakDirectionProbe, branch: usize) -> Vec<f64> {
    baseline
        .iter()
        .zip(&probe.branches[branch].chart_delta)
        .map(|(b, d)| b + d)
        .collect()
}

#[test]
fn adaptive_probes_score_the_adaptive_objective_and_the_provenance_says_so() {
    let report = analyze_geometry(
        &package(),
        &population(),
        &policy(),
        &request(agq_kind(NODES)),
    )
    .unwrap();
    assert_eq!(
        report.provenance.objective.as_deref(),
        Some("AdaptiveGaussHermiteContinuous (5 nodes per dimension)")
    );
    assert!(report
        .provenance
        .information_kind
        .as_deref()
        .unwrap()
        .contains("population_agq_nll_observed_hessian_5"));
    let baseline: Vec<f64> = report
        .evaluation_coordinates
        .iter()
        .map(|c| c.value)
        .collect();
    assert_eq!(baseline.len(), 3);
    let base_ref = reference_total(&baseline, NODES, Variant::Correct);
    let base_laplace = reference_total(&baseline, 1, Variant::Correct);
    let mut separated_from_laplace = 0.0_f64;
    for probe in &report.weak_direction_probes {
        for (index, branch) in probe.branches.iter().enumerate() {
            let point = probe_point(&baseline, probe, index);
            let expected = reference_total(&point, NODES, Variant::Correct) - base_ref;
            let change = branch.objective_change.expect("branch evaluated");
            assert!(
                (change - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                "objective change {change} vs independent reference {expected}"
            );
            // The same probe scored by the Laplace objective is a different number on this data,
            // and a reference without the Gaussian correction is far from the adaptive one.
            let laplace_change = reference_total(&point, 1, Variant::Correct) - base_laplace;
            separated_from_laplace = separated_from_laplace.max((change - laplace_change).abs());
            let wrong = reference_total(&point, NODES, Variant::OmitGaussianCorrection)
                - reference_total(&baseline, NODES, Variant::OmitGaussianCorrection);
            assert!(
                (change - wrong).abs() > 1e-3,
                "an uncorrected reference must not reproduce the probe ({change} vs {wrong})"
            );
        }
    }
    assert!(
        separated_from_laplace > 1e-3,
        "the data must separate the adaptive probe from the Laplace probe ({separated_from_laplace})"
    );
}

#[test]
fn the_adaptive_operator_and_its_probes_collapse_to_laplace_at_one_node() {
    let adaptive_one =
        analyze_geometry(&package(), &population(), &policy(), &request(agq_kind(1))).unwrap();
    let laplace = analyze_geometry(
        &package(),
        &population(),
        &policy(),
        &request(InformationKind::PopulationLaplaceNllObservedHessian),
    )
    .unwrap();
    assert_eq!(
        adaptive_one.provenance.objective.as_deref(),
        Some("LaplaceContinuous")
    );
    for (a, b) in adaptive_one
        .information
        .values
        .iter()
        .flatten()
        .zip(laplace.information.values.iter().flatten())
    {
        assert!((a - b).abs() <= 1e-8 * b.abs().max(1.0), "{a} vs {b}");
    }
    for (pa, pb) in adaptive_one
        .weak_direction_probes
        .iter()
        .zip(&laplace.weak_direction_probes)
    {
        for (ba, bb) in pa.branches.iter().zip(&pb.branches) {
            let (a, b) = (ba.objective_change.unwrap(), bb.objective_change.unwrap());
            assert!((a - b).abs() <= 1e-8 * b.abs().max(1.0), "{a} vs {b}");
        }
    }
}

#[test]
fn the_adaptive_information_differs_from_the_laplace_information_on_weak_data() {
    let adaptive = analyze_geometry(
        &package(),
        &population(),
        &policy(),
        &request(agq_kind(NODES)),
    )
    .unwrap();
    let laplace = analyze_geometry(
        &package(),
        &population(),
        &policy(),
        &request(InformationKind::PopulationLaplaceNllObservedHessian),
    )
    .unwrap();
    let gap = adaptive
        .information
        .values
        .iter()
        .flatten()
        .zip(laplace.information.values.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(gap > 1e-3, "operators must differ on this data ({gap})");
}

#[test]
fn curvature_of_an_adaptive_observed_hessian_is_rejected_by_name() {
    let mut with_curvature = request(agq_kind(NODES));
    with_curvature.curvature = Some(Default::default());
    let report = analyze_geometry(&package(), &population(), &policy(), &with_curvature).unwrap();
    assert!(report.curvature.is_none());
    let diagnostic = report
        .diagnostics
        .iter()
        .find(|d| d.code == "curvature_unsupported_for_information_kind")
        .expect("curvature must be reported unsupported, not silently dropped");
    assert!(
        diagnostic
            .message
            .contains("PopulationAgqNllObservedHessian")
            && diagnostic
                .message
                .contains("does not transform as a metric"),
        "{}",
        diagnostic.message
    );
}

#[test]
fn the_laplace_stop_gradient_diagnostic_is_not_offered_for_an_adaptive_kind() {
    let mut ebe = request(agq_kind(NODES));
    ebe.ebe_sensitivity_diagnostic = true;
    let error = analyze_geometry(&package(), &population(), &policy(), &ebe)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("ebe_sensitivity_diagnostic")
            && error.contains("PopulationAgqNllObservedHessian"),
        "{error}"
    );
}
