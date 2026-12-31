//! Surface exploration of the adaptive Gauss-Hermite objective (issue #252 follow-up).
//!
//! The oracle is `mantra_reference::agq`: its own Hermite rule, its own finite-difference mode
//! search and Hessian, fed only the production conditional density. Each test fails under the
//! plausible wrong implementation it targets: a surface that is still the Laplace term under the
//! adaptive name, a gradient that is the Laplace adjoint evaluated at an adaptive surface, a radial
//! metric that is the Laplace Hessian, or a request whose evaluand and objective disagree.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::conditional_nll;
use mantra_explore::*;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_reference::agq::{reference_agq_nll, Variant};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

const NODES: usize = 5;

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

fn plan() -> ExecutableModelPlan {
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "agq-explore",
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
    .compile()
    .unwrap()
}

/// Sparse, noisy, skewed: one observation for most subjects so the posterior is far from Gaussian
/// and the adaptive value differs from the Laplace one by a visible margin.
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

fn explore(request: Value) -> Result<Exploration, String> {
    let request: ExplorationRequest = serde_json::from_value(request).map_err(|e| e.to_string())?;
    run_exploration(
        &plan(),
        &population(),
        &request,
        &RuntimePolicy {
            eta_tolerance: 1e-11,
            eta_max_iterations: 400,
            ..RuntimePolicy::default()
        },
        lineage(),
    )
}

fn base_request(evaluand: Value, design: Value, summaries: Value) -> Value {
    json!({
        "schema_version": "mantra.surface-exploration-request/v1alpha2",
        "anchor": {"kind": "model"},
        "marginal_approximation": {"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": NODES},
        "axes": [{"target": {"kind": "parameter", "id": "KE"}, "range": {"kind": "chart_offset_from_anchor", "min": -0.3, "max": 0.3}}],
        "nuisance_treatment": {"kind": "held_at_anchor"},
        "evaluands": [evaluand],
        "design": design,
        "summaries": summaries,
    })
}

/// The independent reference total at `log_KE = c`, every other coordinate at the anchor.
fn reference_total(log_ke: f64, nodes: usize, variant: Variant) -> f64 {
    let plan = plan();
    let mut coordinates = plan.fixed_log_coordinates();
    coordinates[0] = log_ke;
    let candidate = plan.with_fixed_log_coordinates(&coordinates).unwrap();
    population()
        .subjects
        .iter()
        .map(|subject| {
            let q = |eta: &[f64]| -> f64 {
                conditional_nll(&candidate, subject, eta, GenericOdeSolverPolicy::default())
                    .unwrap_or(f64::INFINITY)
            };
            reference_agq_nll(&q, &[0.0], nodes, variant)
                .expect("reference mode search converges")
                .nll
        })
        .sum()
}

fn grid_request(evaluand_kind: &str, nodes: Option<usize>) -> Value {
    let mut request = base_request(
        json!({"id": "nll", "kind": evaluand_kind}),
        json!({"kind": "tensor_grid", "points_per_axis": 5}),
        json!([]),
    );
    match nodes {
        Some(n) => {
            request["marginal_approximation"]["nodes_per_dimension"] = json!(n);
        }
        None => {
            request
                .as_object_mut()
                .unwrap()
                .remove("marginal_approximation");
        }
    }
    request
}

#[test]
fn the_adaptive_surface_is_the_independent_reference_not_the_laplace_term() {
    let adaptive = explore(grid_request(
        "adaptive_gauss_hermite_observed_nll",
        Some(NODES),
    ))
    .unwrap();
    let laplace = explore(grid_request("laplace_continuous_observed_nll", None)).unwrap();
    assert_eq!(adaptive.points.len(), 5);
    let mut largest_gap_to_laplace = 0.0_f64;
    for (a, l) in adaptive.points.iter().zip(&laplace.points) {
        let value = a.value.expect("adaptive point evaluates");
        let reference = reference_total(a.axis_values[0], NODES, Variant::Correct);
        assert!(
            (value - reference).abs() <= 1e-6 * value.abs().max(1.0),
            "log_KE {}: explore {value} vs independent reference {reference}",
            a.axis_values[0]
        );
        // A reference that drops the Gaussian correction, or the normalization, is far away.
        for wrong in [Variant::OmitGaussianCorrection, Variant::DropNormalization] {
            let wrong_total = reference_total(a.axis_values[0], NODES, wrong);
            assert!(
                (value - wrong_total).abs() > 1e-2,
                "{wrong:?} must not reproduce the surface ({value} vs {wrong_total})"
            );
        }
        largest_gap_to_laplace =
            largest_gap_to_laplace.max((value - l.value.expect("laplace point evaluates")).abs());
    }
    assert!(
        largest_gap_to_laplace > 1e-2,
        "sparse skewed data must separate the adaptive surface from the Laplace one \
         (largest gap {largest_gap_to_laplace})"
    );
    let report = &adaptive.report;
    assert!(report.evaluands[0]
        .description
        .contains("AdaptiveGaussHermiteContinuous (5 nodes per dimension)"));
    assert!(report
        .random_effect_treatment
        .contains("AdaptiveGaussHermiteContinuous"));
}

#[test]
fn one_node_request_resolves_to_laplace_and_is_rejected_for_the_adaptive_evaluand() {
    // `n = 1` is LaplaceContinuous: the adaptive-named evaluand has nothing to score, and the
    // Laplace-named one is accepted with the declared one-node request, bit for bit.
    let error = explore(grid_request("adaptive_gauss_hermite_observed_nll", Some(1))).unwrap_err();
    assert!(
        error.contains("adaptive_gauss_hermite_observed_nll")
            && error.contains("LaplaceContinuous"),
        "{error}"
    );
    let one_node = explore(grid_request("laplace_continuous_observed_nll", Some(1))).unwrap();
    let default = explore(grid_request("laplace_continuous_observed_nll", None)).unwrap();
    for (a, b) in one_node.points.iter().zip(&default.points) {
        assert_eq!(
            a.value.unwrap().to_bits(),
            b.value.unwrap().to_bits(),
            "a one-node request is the Laplace surface byte for byte"
        );
    }
}

#[test]
fn evaluand_metric_and_objective_must_name_the_same_surface() {
    // Laplace-named evaluand under an adaptive declaration.
    let error = explore(grid_request("laplace_continuous_observed_nll", Some(NODES))).unwrap_err();
    assert!(
        error.contains("laplace_continuous_observed_nll")
            && error.contains("AdaptiveGaussHermiteContinuous (5 nodes per dimension)")
            && error.contains("adaptive_gauss_hermite_observed_nll"),
        "{error}"
    );
    // Adaptive-named evaluand with no declaration.
    let error = explore(grid_request("adaptive_gauss_hermite_observed_nll", None)).unwrap_err();
    assert!(error.contains("marginal_approximation"), "{error}");
    // Laplace Hessian metric on an adaptive surface, and the adaptive metric on a Laplace one.
    let mut metric = base_request(
        json!({"id": "logdet", "kind": "metric_log_determinant", "metric": "observed_laplace_hessian"}),
        json!({"kind": "tensor_grid", "points_per_axis": 3}),
        json!([]),
    );
    let error = explore(metric.clone()).unwrap_err();
    assert!(
        error.contains("observed_laplace_hessian")
            && error.contains("observed_adaptive_gauss_hermite_hessian"),
        "{error}"
    );
    metric["evaluands"][0]["metric"] = json!("observed_adaptive_gauss_hermite_hessian");
    metric
        .as_object_mut()
        .unwrap()
        .remove("marginal_approximation");
    let error = explore(metric).unwrap_err();
    assert!(
        error.contains("observed_adaptive_gauss_hermite_hessian")
            && error.contains("marginal_approximation"),
        "{error}"
    );
}

#[test]
fn gradient_activity_uses_the_adaptive_gradient() {
    let request = base_request(
        json!({"id": "nll", "kind": "adaptive_gauss_hermite_observed_nll"}),
        json!({"kind": "scrambled_sobol", "log2_points": 3, "replicates": 1, "seed": 7}),
        json!([{"kind": "gradient_activity", "evaluand": "nll"}]),
    );
    let exploration = explore(request).unwrap();
    let Some(SummaryResult::GradientActivity(activity)) = exploration.report.summaries.first()
    else {
        panic!("expected a gradient_activity summary");
    };
    assert!(
        activity.gradient.contains("AdaptiveGaussHermiteContinuous"),
        "{}",
        activity.gradient
    );
    assert_eq!(activity.points_gradient_failed, 0);
    let h = 1e-5;
    let mut laplace_separation = 0.0_f64;
    for point in &exploration.points {
        let gradient = point.axis_gradient.as_ref().expect("gradient present")[0];
        let c = point.axis_values[0];
        let fd = (reference_total(c + h, NODES, Variant::Correct)
            - reference_total(c - h, NODES, Variant::Correct))
            / (2.0 * h);
        assert!(
            (gradient - fd).abs() <= 2e-4 * fd.abs().max(1.0),
            "log_KE {c}: explore gradient {gradient} vs reference finite difference {fd}"
        );
        // The Laplace objective's slope at the same point (one node), same oracle.
        let laplace_fd = (reference_total(c + h, 1, Variant::Correct)
            - reference_total(c - h, 1, Variant::Correct))
            / (2.0 * h);
        laplace_separation = laplace_separation.max((gradient - laplace_fd).abs());
    }
    assert!(
        laplace_separation > 1e-2,
        "the data must separate the adaptive gradient from the Laplace one ({laplace_separation})"
    );
}

#[test]
fn radial_audit_with_the_adaptive_hessian_is_the_surface_curvature() {
    let request = base_request(
        json!({"id": "nll", "kind": "adaptive_gauss_hermite_observed_nll"}),
        json!({
            "kind": "fisher_radial",
            "radii": [0.02],
            "directions": "coordinate_axes",
            "curve": {"kind": "chart_ray"},
            "metric": "observed_adaptive_gauss_hermite_hessian"
        }),
        json!([{"kind": "fisher_radial_audit", "evaluand": "nll"}]),
    );
    let mut request = request;
    request["axes"] = json!([{"target": {"kind": "parameter", "id": "KE"}}]);
    let exploration = explore(request).unwrap();
    let Some(SummaryResult::FisherRadialAudit(audit)) = exploration.report.summaries.first() else {
        panic!("expected a fisher_radial_audit summary");
    };
    assert!(
        audit.metric.contains("AdaptiveGaussHermiteContinuous"),
        "{}",
        audit.metric
    );
    let anchor = plan().fixed_log_coordinates()[0];
    let h = 1e-3;
    let second = (reference_total(anchor + h, NODES, Variant::Correct)
        - 2.0 * reference_total(anchor, NODES, Variant::Correct)
        + reference_total(anchor - h, NODES, Variant::Correct))
        / (h * h);
    let metric = audit.metric_matrix[0][0];
    assert!(
        (metric - second).abs() <= 2e-3 * second.abs().max(1.0),
        "adaptive observed Hessian {metric} vs reference second difference {second}"
    );
    // And it is not the Laplace curvature of the same data.
    let laplace_second = (reference_total(anchor + h, 1, Variant::Correct)
        - 2.0 * reference_total(anchor, 1, Variant::Correct)
        + reference_total(anchor - h, 1, Variant::Correct))
        / (h * h);
    assert!(
        (metric - laplace_second).abs() > 1e-2,
        "the adaptive curvature must differ from the Laplace curvature ({metric} vs {laplace_second})"
    );
}

#[test]
fn a_structured_plan_rejects_the_adaptive_surface_by_name() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    let package = load_model_package(
        &std::fs::read(format!(
            "{root}validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
        ))
        .unwrap(),
    )
    .unwrap()
    .package;
    let plan = package.compile().unwrap();
    let request: ExplorationRequest = serde_json::from_value(base_request(
        json!({"id": "nll", "kind": "adaptive_gauss_hermite_observed_nll"}),
        json!({"kind": "tensor_grid", "points_per_axis": 3}),
        json!([]),
    ))
    .unwrap();
    let mut request = request;
    request.axes[0].target = CoordinateTarget::parameter("CL");
    let error = run_exploration(
        &plan,
        &population(),
        &request,
        &RuntimePolicy::default(),
        lineage(),
    )
    .unwrap_err();
    assert!(error.contains("AdaptiveGaussHermiteContinuous"), "{error}");
}

/// The directional driver on a real plan scores the declared adaptive objective: its anchor value
/// is the independent reference total, not the Laplace one; the expected-curvature objective is
/// refused by name before any work.
#[test]
fn a_directional_profile_scores_the_declared_adaptive_objective() {
    let request = |approximation: Value| -> DirectionalProfileRequest {
        serde_json::from_value(json!({
            "schema_version": DIRECTIONAL_PROFILE_REQUEST_SCHEMA,
            "direction": [{"target": {"kind": "parameter", "id": "KE"}, "component": 1.0}],
            "half_range": 0.1,
            "points_per_side": 1,
            "marginal_approximation": approximation,
        }))
        .unwrap()
    };
    let policy = RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    };
    let profile = run_directional_profile(
        &plan(),
        &population(),
        &request(
            json!({"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": NODES}),
        ),
        &policy,
        lineage(),
    )
    .unwrap();
    let anchor = plan().fixed_log_coordinates()[0];
    let reference = reference_total(anchor, NODES, Variant::Correct);
    let value = profile.anchor_objective.expect("the anchor evaluates");
    assert!(
        (value - reference).abs() <= 1e-6 * reference.abs().max(1.0),
        "{value} vs {reference}"
    );
    assert!((value - reference_total(anchor, 1, Variant::Correct)).abs() > 1e-2);
    assert_eq!(profile.points.len(), 3);
    assert_eq!(profile.denominators.requested, 3);
    // Profiling over the complement can only lower the objective at t = 0.
    let centre = profile.points[1].profiled_objective.unwrap();
    assert!(centre <= value + 1e-9, "{centre} vs {value}");

    let err = run_directional_profile(
        &plan(),
        &population(),
        &request(json!({"kind": "laplace_expected_curvature_continuous"})),
        &policy,
        lineage(),
    )
    .unwrap_err();
    assert!(
        err.starts_with("surface exploration does not score LaplaceExpectedCurvatureContinuous"),
        "{err}"
    );
}

/// The Laplace surface's retained gradient is the implicit-adjoint chart gradient: it matches the
/// independent one-node reference's central difference at every grid point.
#[test]
fn a_grid_differential_of_the_laplace_surface_is_the_reference_slope() {
    let mut request = grid_request("laplace_continuous_observed_nll", None);
    request["design"]["points_per_axis"] = json!(3);
    request["summaries"] = json!([{"kind": "grid_differential", "evaluand": "nll"}]);
    let exploration = explore(request).unwrap();
    let Some(SummaryResult::GridDifferential(differential)) = exploration.report.summaries.first()
    else {
        panic!("expected a grid_differential summary");
    };
    assert!(
        differential
            .gradient
            .starts_with("exact implicit-adjoint chart gradient of the observed LaplaceContinuous"),
        "{}",
        differential.gradient
    );
    assert_eq!(differential.points_with_gradient, 3);
    let h = 1e-5;
    for point in &exploration.points {
        let gradient = point.axis_gradient.as_ref().expect("gradient present")[0];
        let c = point.axis_values[0];
        let fd = (reference_total(c + h, 1, Variant::Correct)
            - reference_total(c - h, 1, Variant::Correct))
            / (2.0 * h);
        assert!(
            (gradient - fd).abs() <= 2e-4 * fd.abs().max(1.0),
            "log_KE {c}: explore gradient {gradient} vs reference finite difference {fd}"
        );
    }
}

/// The smallest eigenvalue of the observed Laplace Hessian is bounded by its log-axis curvature
/// (a Rayleigh quotient, here the reference's second difference) and, where the spectrum is
/// positive, by its geometric mean, which the log-determinant evaluand reads; an anchor declared
/// as a fit report is named.
#[test]
fn the_smallest_observed_eigenvalue_is_bounded_by_the_curvature_and_the_spectrum() {
    let run = |kind: &str| {
        let mut request = grid_request(kind, None);
        request["evaluands"][0]["metric"] = json!("observed_laplace_hessian");
        request["design"]["points_per_axis"] = json!(3);
        request["anchor"] = json!({"kind": "fit_report"});
        explore(request).unwrap()
    };
    let smallest = run("metric_min_eigenvalue");
    let logdet = run("metric_log_determinant");
    assert_eq!(smallest.report.anchor.kind, "fit_report");
    assert_eq!(smallest.header.anchor_kind, "fit_report");
    assert!(smallest.report.evaluands[0]
        .description
        .starts_with("smallest eigenvalue of the full-dimension observed Hessian"));
    assert!(smallest
        .report
        .random_effect_treatment
        .starts_with("observed information: conditional eta modes solved per subject"));
    let d = smallest.report.coordinate_labels.len() as f64;
    assert_eq!(d, 3.0);
    let h = 1e-3;
    for (m, l) in smallest.points.iter().zip(&logdet.points) {
        let c = m.axis_values[0];
        let min = m.value.expect("the spectrum exists");
        let second = (reference_total(c + h, 1, Variant::Correct)
            - 2.0 * reference_total(c, 1, Variant::Correct)
            + reference_total(c - h, 1, Variant::Correct))
            / (h * h);
        assert!(
            min <= second * (1.0 + 1e-3),
            "log_KE {c}: {min} vs {second}"
        );
        // Away from an optimum the observed Hessian may be indefinite: the log-determinant is
        // then refused by name exactly where the smallest eigenvalue is not positive.
        match l.value {
            Some(l) => {
                assert!(min > 0.0, "log_KE {c}: {min}");
                assert!(
                    min <= math_exp(l / d) * (1.0 + 1e-12),
                    "log_KE {c}: {min} vs {l}"
                );
            }
            None => {
                assert!(min <= 0.0, "log_KE {c}: {min}");
                assert!(l
                    .failure
                    .as_deref()
                    .unwrap()
                    .starts_with("metric is not positive definite"));
            }
        }
    }
}

fn math_exp(x: f64) -> f64 {
    mantra_types::math::exp(x)
}

/// A derived-metric evaluand reads the quantity it names at the typical realisation: the time a
/// one-compartment bolus falls through half its dose is `ln 2 / KE` at every scanned `KE`; a
/// subject the data do not hold fails every point by name.
#[test]
fn a_derived_metric_time_is_the_closed_form_and_an_unknown_subject_fails_every_point() {
    let request = |subject: &str| {
        base_request(
            json!({"id": "half", "kind": "derived_metric", "derived_metric": {
                "request": {
                    "schema_version": "mantra.derived-metric-request/v1alpha1",
                    "target": {"endpoint": "DV"},
                    "trajectory": {"kind": "continuous_prediction",
                                   "window": {"start": 0.0, "end": 100.0}, "event_side": "after"},
                    "metrics": [{"id": "half", "kind": "first_crossing", "threshold": 50.0,
                                 "direction": "falling"}],
                    "population": {"kind": "typical"}},
                "metric": "half", "subject": subject, "quantity": "time"}}),
            json!({"kind": "tensor_grid", "points_per_axis": 3}),
            json!([]),
        )
    };
    let laplace = |mut r: Value| {
        r.as_object_mut().unwrap().remove("marginal_approximation");
        r
    };
    let exploration = explore(laplace(request("a"))).unwrap();
    assert_eq!(exploration.report.denominators.failed, 0);
    for point in &exploration.points {
        let ke = mantra_types::math::exp(point.axis_values[0]);
        let expected = std::f64::consts::LN_2 / ke;
        let got = point.value.unwrap();
        assert!(
            (got - expected).abs() < 1e-6 * expected,
            "KE {ke}: {got} vs {expected}"
        );
    }
    let missing = explore(laplace(request("nobody"))).unwrap();
    assert_eq!(missing.report.denominators.failed, 3);
    for point in &missing.points {
        assert_eq!(
            point.failure.as_deref(),
            Some("subject \"nobody\" has no derived-metric result")
        );
    }
}
