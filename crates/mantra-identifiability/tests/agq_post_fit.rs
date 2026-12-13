//! Issue #252 follow-up: post-fit identifiability of an adaptive Gauss-Hermite fit.
//!
//! The oracle is `mantra_reference::agq` (its own Hermite rule, mode search and Hessian), fed only
//! the production conditional density; the operator is compared with second differences of that
//! reference objective and the directional probes with its values. Each test fails under the
//! plausible wrong implementation it targets: the Laplace Hessian under the adaptive name, a
//! Laplace slice of an adaptive fit's objective, an observed Hessian treated as positive
//! semidefinite by construction, or an operator whose name and declared objective disagree.

#![allow(clippy::needless_range_loop)]

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::conditional_nll;
use mantra_identifiability::*;
use mantra_information::InformationKind;
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::SpdPoint;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation,
    ModelPackage, RuntimePolicy,
};
use mantra_reference::agq::{reference_agq_nll, Variant};
use mantra_types::{SemanticId, SubjectId};
use serde_json::json;

const NODES: usize = 5;

fn package() -> ModelPackage {
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "agq-identifiability",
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
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    }
}

fn lineage() -> Lineage {
    Lineage {
        model_hash: "m".into(),
        event_fingerprint: "e".into(),
        request_hash: "r".into(),
        fitted_model_hash: Some("fit".into()),
        engine_version: "test".into(),
    }
}

fn adaptive(nodes: usize) -> MarginalApproximation {
    MarginalApproximation::from_nodes(nodes).unwrap()
}

fn request(
    operator: OperatorSpec,
    approximation: MarginalApproximation,
    probe: Option<DirectionalProbeSpec>,
) -> IdentifiabilityRequest {
    IdentifiabilityRequest {
        schema_version: IDENTIFIABILITY_REQUEST_SCHEMA.into(),
        mode: AssessmentMode::PostFit,
        operator,
        // Every direction short of the strongest is "weak", so the probe has something to slice.
        thresholds: ThresholdSpec {
            null: Threshold {
                absolute: 0.0,
                relative: 1e-12,
            },
            weak: Threshold {
                absolute: 0.0,
                relative: 0.999,
            },
        },
        evaluation_points: Vec::new(),
        censoring: CensoringTreatment::TreatAsObservedDesignApproximation,
        loading_display_threshold: 0.05,
        time_windows: Vec::new(),
        robustness: RobustnessSpec::default(),
        deficient_membership_threshold: 0.5,
        post_fit: PostFitSpec {
            directional_probe: probe,
            ..PostFitSpec::default()
        },
        ambiguity_probe: None,
        marginal_approximation: approximation,
    }
}

fn adaptive_operator() -> OperatorSpec {
    OperatorSpec::AdaptiveGaussHermiteObservedHessian {
        block: HessianBlock::FullTheta,
    }
}

fn run(request: &IdentifiabilityRequest) -> IdentifiabilityReport {
    let plan = package().compile().unwrap();
    assess_post_fit(&plan, &plan, &population(), request, &policy(), lineage()).unwrap()
}

/// `theta = [log_KE, log_SIGMA, omega_log_cholesky_0_0]` -> the independent reference total.
fn reference_total(theta: &[f64], nodes: usize) -> f64 {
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
            reference_agq_nll(&q, &[0.0], nodes, Variant::Correct)
                .expect("reference mode search converges")
                .nll
        })
        .sum()
}

fn base_theta() -> Vec<f64> {
    let plan = package().compile().unwrap();
    let mut theta = plan.fixed_log_coordinates();
    theta.extend(plan.residual_log_coordinates());
    theta.extend(plan.omega_chart_point().unwrap().coordinates().unwrap());
    theta
}

/// Second differences of the reference objective: the Hessian the operator must report.
fn reference_hessian(nodes: usize, h: f64) -> Vec<Vec<f64>> {
    let theta = base_theta();
    let n = theta.len();
    let f = |t: &[f64]| reference_total(t, nodes);
    let center = f(&theta);
    let shifted = |i: usize, di: f64, j: usize, dj: f64| {
        let mut t = theta.clone();
        t[i] += di;
        t[j] += dj;
        f(&t)
    };
    let mut hessian = vec![vec![0.0; n]; n];
    for i in 0..n {
        hessian[i][i] = (shifted(i, h, i, 0.0) - 2.0 * center + shifted(i, -h, i, 0.0)) / (h * h);
        for j in 0..i {
            let value = (shifted(i, h, j, h) - shifted(i, h, j, -h) - shifted(i, -h, j, h)
                + shifted(i, -h, j, -h))
                / (4.0 * h * h);
            hessian[i][j] = value;
            hessian[j][i] = value;
        }
    }
    hessian
}

#[test]
fn the_adaptive_operator_is_the_curvature_of_the_adaptive_reference_not_the_laplace_one() {
    let report = run(&request(adaptive_operator(), adaptive(NODES), None));
    assert_eq!(
        report.operator.kind,
        InformationKind::PopulationAgqNllObservedHessian {
            nodes_per_dimension: std::num::NonZeroUsize::new(NODES).unwrap(),
            grid_factor: Default::default(),
            anchor: mantra_model::GridAnchor::default(),
        }
    );
    // An observed Hessian is not positive semidefinite by construction; the report must say so.
    assert!(!report.operator.positive_semidefinite_by_construction);
    let spectrum = report.points[0].spectrum.as_ref().unwrap();
    let eigenvalues = &spectrum.eigenvalues;

    let reference = reference_hessian(NODES, 2e-3);
    let laplace = reference_hessian(1, 2e-3);
    // The operator's eigenvalues are those of the reference Hessian (symmetric 3 x 3).
    let eigen = |m: &[Vec<f64>]| {
        let matrix = nalgebra::DMatrix::from_fn(3, 3, |i, j| 0.5 * (m[i][j] + m[j][i]));
        let mut values: Vec<f64> = matrix
            .symmetric_eigen()
            .eigenvalues
            .iter()
            .copied()
            .collect();
        values.sort_by(|a, b| b.total_cmp(a));
        values
    };
    let (reference_values, laplace_values) = (eigen(&reference), eigen(&laplace));
    let mut sorted = eigenvalues.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    for (operator, expected) in sorted.iter().zip(&reference_values) {
        assert!(
            (operator - expected).abs() <= 2e-3 * expected.abs().max(1.0),
            "operator eigenvalue {operator} vs independent reference {expected}"
        );
    }
    let separation = sorted
        .iter()
        .zip(&laplace_values)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        separation > 1e-2,
        "the adaptive and Laplace Hessians must differ on this data ({separation})"
    );
}

#[test]
fn directional_probes_slice_the_adaptive_objective_of_the_fit() {
    let spec = DirectionalProbeSpec {
        directions: 3,
        steps: vec![-0.3, 0.3],
    };
    let adaptive_report = run(&request(
        adaptive_operator(),
        adaptive(NODES),
        Some(spec.clone()),
    ));
    let probes = &adaptive_report
        .post_fit
        .as_ref()
        .expect("post-fit section")
        .directional_probes;
    assert!(
        !probes.is_empty(),
        "the loose weak threshold must leave something to probe"
    );
    let theta = base_theta();
    let base = reference_total(&theta, NODES);
    let base_laplace = reference_total(&theta, 1);
    let mut separation = 0.0_f64;
    for probe in probes {
        // One fixed effect: the unit direction is +-1 on log_KE.
        let sign = probe.fixed_effect_direction[0].loading.signum();
        for point in &probe.points {
            let mut moved = theta.clone();
            moved[0] += point.step * sign;
            let expected = reference_total(&moved, NODES) - base;
            let change = point.objective_change.expect("probe point evaluated");
            assert!(
                (change - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                "step {}: probe {change} vs independent reference {expected}",
                point.step
            );
            let laplace_change = reference_total(&moved, 1) - base_laplace;
            separation = separation.max((change - laplace_change).abs());
        }
    }
    assert!(
        separation > 1e-3,
        "the adaptive probe must differ from the Laplace probe on this data ({separation})"
    );
}

#[test]
fn operator_and_declared_objective_must_name_the_same_surface() {
    let laplace_operator = OperatorSpec::LaplaceObservedHessian {
        block: HessianBlock::FullTheta,
    };
    let cases: [(IdentifiabilityRequest, &[&str]); 5] = [
        (
            request(
                adaptive_operator(),
                MarginalApproximation::LaplaceContinuous,
                None,
            ),
            &[
                "adaptive_gauss_hermite_observed_hessian",
                "marginal_approximation",
            ],
        ),
        (
            request(adaptive_operator(), adaptive(1), None),
            &[
                "adaptive_gauss_hermite_observed_hessian",
                "LaplaceContinuous",
            ],
        ),
        (
            request(laplace_operator, adaptive(NODES), None),
            &[
                "laplace_observed_hessian",
                "adaptive_gauss_hermite_observed_hessian",
            ],
        ),
        (
            request(OperatorSpec::ScoreOuterProduct, adaptive(NODES), None),
            &["score_outer_product", "LaplaceContinuous"],
        ),
        (
            {
                let mut pre_fit = request(OperatorSpec::EtaZeroExpectedFim, adaptive(NODES), None);
                pre_fit.mode = AssessmentMode::PreFitDesign;
                pre_fit
            },
            &["post_fit", "marginal_approximation"],
        ),
    ];
    for (request, needles) in cases {
        let error = request.validate().unwrap_err().to_string();
        for needle in needles {
            assert!(error.contains(needle), "{needle} missing from: {error}");
        }
    }
    // The adaptive operator is a realized-data one: it cannot be a pre-fit design operator.
    let mut pre_fit = request(adaptive_operator(), adaptive(NODES), None);
    pre_fit.mode = AssessmentMode::PreFitDesign;
    assert!(pre_fit.validate().is_err());
}
