//! Machine-readable evidence that `mantra geometry` and `mantra identifiability` consume the
//! adaptive Gauss-Hermite objective (issue #252 follow-up): `agq_consumer_evidence [OUTPUT.json]`.
//!
//! One weakly identified, skewed one-eta model (sparse data, wide prior). The oracle is the *true*
//! marginal integral by unwindowed composite Simpson over the whole prior domain (an algorithm
//! unrelated to Gauss-Hermite): its Hessian is taken by second differences over the three free
//! coordinates `[log_KE, log_SIGMA, omega_log_cholesky_0_0]`. The report holds, per objective
//! (Laplace and adaptive n = 3, 5, 9):
//!
//! - `geometry`: the spectrum of `analyze_geometry`'s information operator against the oracle
//!   Hessian's, and each weak-direction probe branch's objective change against the oracle's;
//! - `identifiability`: the spectrum of the post-fit operator against the oracle's, the class
//!   counts it reports, and the directional probes' objective changes against the oracle's.

#![allow(clippy::needless_range_loop)]

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{observation_nll, simulate_subject};
use mantra_geometry::{analyze_geometry, GeometryRequest};
use mantra_identifiability::*;
use mantra_information::InformationKind;
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::SpdPoint;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation,
    ModelPackage, RuntimePolicy,
};
use mantra_reference::variability::reference_simpson_normal_expectation_on_interval;
use mantra_types::math;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};
use std::num::NonZeroUsize;

const OMEGA: f64 = 0.6;

fn package() -> ModelPackage {
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "agq-consumer-evidence",
                "parameters": [
                    {"id": "KE", "value": 0.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA", "value": 5.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[OMEGA]]}],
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

/// `-ln E_z[exp(-g(z))]`, `z ~ N(0, 1)`, by composite Simpson over `[-9, 9]`.
fn neg_log_marginal(g: &dyn Fn(f64) -> f64, intervals: usize) -> f64 {
    let (lo, hi) = (-9.0, 9.0);
    let minimum = (0..=400)
        .map(|i| g(lo + (hi - lo) * i as f64 / 400.0))
        .fold(f64::INFINITY, f64::min);
    let integral = reference_simpson_normal_expectation_on_interval(
        |z| math::exp(-(g(z) - minimum)),
        lo,
        hi,
        intervals,
    );
    minimum - math::ln(integral)
}

fn plan_at(theta: &[f64]) -> ExecutableModelPlan {
    let base = package().compile().unwrap();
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
    plan.with_omega(&matrix).unwrap()
}

fn base_theta() -> Vec<f64> {
    let plan = package().compile().unwrap();
    let mut theta = plan.fixed_log_coordinates();
    theta.extend(plan.residual_log_coordinates());
    theta.extend(plan.omega_chart_point().unwrap().coordinates().unwrap());
    theta
}

/// The true total negative log marginal at `theta`, the prior scale being the plan's own Omega.
fn oracle_total(people: &SegmentedPopulation, theta: &[f64]) -> f64 {
    let candidate = plan_at(theta);
    let scale = candidate.omega[0][0].sqrt();
    people
        .subjects
        .iter()
        .map(|subject| {
            let data_nll = |z: f64| -> f64 {
                simulate_subject(
                    &candidate,
                    subject,
                    &[scale * z],
                    GenericOdeSolverPolicy::default(),
                )
                .and_then(|predictions| observation_nll(&predictions, candidate.primary_residual()))
                .unwrap_or(f64::INFINITY)
            };
            let coarse = neg_log_marginal(&data_nll, 4000);
            let fine = neg_log_marginal(&data_nll, 8000);
            assert!(
                (coarse - fine).abs() < 1e-7,
                "the Simpson oracle must be converged ({coarse} vs {fine})"
            );
            fine
        })
        .sum()
}

fn oracle_hessian(people: &SegmentedPopulation, h: f64) -> Vec<Vec<f64>> {
    let theta = base_theta();
    let n = theta.len();
    let center = oracle_total(people, &theta);
    let shifted = |i: usize, di: f64, j: usize, dj: f64| {
        let mut t = theta.clone();
        t[i] += di;
        t[j] += dj;
        oracle_total(people, &t)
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

fn spectrum(matrix: &[Vec<f64>]) -> Vec<f64> {
    let n = matrix.len();
    let m = nalgebra::DMatrix::from_fn(n, n, |i, j| 0.5 * (matrix[i][j] + matrix[j][i]));
    let mut values: Vec<f64> = m.symmetric_eigen().eigenvalues.iter().copied().collect();
    values.sort_by(|a, b| b.total_cmp(a));
    values
}

fn kind_for(nodes: usize) -> InformationKind {
    match NonZeroUsize::new(nodes).filter(|n| n.get() > 1) {
        Some(nodes_per_dimension) => InformationKind::PopulationAgqNllObservedHessian {
            nodes_per_dimension,
            grid_factor: Default::default(),
            anchor: mantra_model::GridAnchor::default(),
        },
        None => InformationKind::PopulationLaplaceNllObservedHessian,
    }
}

fn label(nodes: usize) -> String {
    if nodes == 1 {
        "Laplace (1 node)".into()
    } else {
        format!("adaptive n = {nodes}")
    }
}

fn main() {
    let output = std::env::args().nth(1);
    let people = population();
    let theta = base_theta();
    let oracle_h = oracle_hessian(&people, 5e-3);
    let oracle_spectrum = spectrum(&oracle_h);
    let oracle_base = oracle_total(&people, &theta);
    let node_counts = [1usize, 3, 5, 9];

    let mut geometry = Vec::new();
    let mut identifiability = Vec::new();
    for &nodes in &node_counts {
        // -- geometry
        let report = analyze_geometry(
            &package(),
            &people,
            &policy(),
            &GeometryRequest {
                information_kind: kind_for(nodes),
                finite_difference_step: 1e-5,
                ..GeometryRequest::default()
            },
        )
        .unwrap();
        let operator = spectrum(&report.information.values);
        let baseline: Vec<f64> = report
            .evaluation_coordinates
            .iter()
            .map(|c| c.value)
            .collect();
        let mut probe_rows = Vec::new();
        for probe in &report.weak_direction_probes {
            for branch in &probe.branches {
                let point: Vec<f64> = baseline
                    .iter()
                    .zip(&branch.chart_delta)
                    .map(|(b, d)| b + d)
                    .collect();
                probe_rows.push(json!({
                    "scaling": format!("{:?}", probe.scaling),
                    "objective_change": branch.objective_change,
                    "oracle_change": oracle_total(&people, &point) - oracle_base,
                }));
            }
        }
        geometry.push(json!({
            "objective": label(nodes),
            "nodes_per_dimension": nodes,
            "provenance_objective": report.provenance.objective,
            "spectrum": operator,
            "probes": probe_rows,
        }));

        // -- identifiability (post-fit, thresholds loose enough to leave directions to probe)
        let approximation = MarginalApproximation::from_nodes(nodes).unwrap();
        let operator_spec = if nodes == 1 {
            OperatorSpec::LaplaceObservedHessian {
                block: HessianBlock::FullTheta,
            }
        } else {
            OperatorSpec::AdaptiveGaussHermiteObservedHessian {
                block: HessianBlock::FullTheta,
            }
        };
        let request = IdentifiabilityRequest {
            schema_version: IDENTIFIABILITY_REQUEST_SCHEMA.into(),
            mode: AssessmentMode::PostFit,
            operator: operator_spec,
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
                directional_probe: Some(DirectionalProbeSpec {
                    directions: 3,
                    steps: vec![-0.3, 0.3],
                }),
                ..PostFitSpec::default()
            },
            ambiguity_probe: None,
            marginal_approximation: approximation,
        };
        let plan = package().compile().unwrap();
        let assessed = assess_post_fit(
            &plan,
            &plan,
            &people,
            &request,
            &policy(),
            Lineage {
                model_hash: "evidence".into(),
                event_fingerprint: "evidence".into(),
                request_hash: "evidence".into(),
                fitted_model_hash: Some("evidence".into()),
                engine_version: env!("CARGO_PKG_VERSION").into(),
            },
        )
        .unwrap();
        let spectrum_report = assessed.points[0].spectrum.as_ref().unwrap();
        let mut sorted = spectrum_report.eigenvalues.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let mut directional = Vec::new();
        for probe in &assessed.post_fit.as_ref().unwrap().directional_probes {
            let sign = probe.fixed_effect_direction[0].loading.signum();
            for point in &probe.points {
                let mut moved = theta.clone();
                moved[0] += point.step * sign;
                directional.push(json!({
                    "step": point.step,
                    "objective_change": point.objective_change,
                    "oracle_change": oracle_total(&people, &moved) - oracle_base,
                }));
            }
        }
        identifiability.push(json!({
            "objective": label(nodes),
            "nodes_per_dimension": nodes,
            "operator_kind": format!("{:?}", assessed.operator.kind),
            "positive_semidefinite_by_construction": assessed.operator.positive_semidefinite_by_construction,
            "spectrum": sorted,
            "directional_probes": directional,
        }));
    }

    let report: Value = json!({
        "schema": "agq-consumer-evidence/v1",
        "model": "one-eta IV bolus, KE with exp(eta), omega 0.6, 5 sparse subjects",
        "oracle": "unwindowed composite Simpson over [-9, 9] sigma of the prior, 4000 vs 8000 panels; Hessian by second differences, step 5e-3",
        "coordinates": ["log_KE", "log_SIGMA", "omega_log_cholesky_0_0"],
        "oracle_spectrum": oracle_spectrum,
        "geometry": geometry,
        "identifiability": identifiability,
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match output {
        Some(path) => std::fs::write(path, text + "\n").unwrap(),
        None => println!("{text}"),
    }
}
