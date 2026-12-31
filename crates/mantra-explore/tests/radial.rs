//! Stage 4 evidence: the Fisher-radial audit against closed forms. A quadratic whose Hessian is the
//! metric has q = 1 at every radius; `e^x - x - 1` has a known asymmetric q; a metric `e^{2x}` has
//! the exact geodesic `x(r) = ln(1 + r)`; and a natural-scale ray leaves the positive domain at a
//! radius the curve predicts. A wrong radius normalization, a dropped sign or a swallowed failure
//! would each miss one of these.

use mantra_explore::*;
use mantra_model::chart_coordinate::ChartLaw;
use mantra_model::ParameterDomain;
use mantra_types::math;

type Obj = dyn Fn(&[f64]) -> Result<f64, String> + Sync;
type Met = dyn Fn(&[f64]) -> Result<Vec<Vec<f64>>, String> + Sync;

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

fn request(
    labels: &[&str],
    nuisance: NuisanceTreatment,
    radii: &[f64],
    directions: RadialDirections,
    curve: RadialCurve,
) -> ExplorationRequest {
    ExplorationRequest {
        schema_version: SURFACE_EXPLORATION_REQUEST_SCHEMA.into(),
        marginal_approximation: Default::default(),
        anchor: AnchorSpec::Model,
        axes: labels
            .iter()
            .map(|l| AxisSpec {
                target: CoordinateTarget::parameter(*l),
                range: None,
            })
            .collect(),
        nuisance_treatment: nuisance,
        evaluands: vec![EvaluandSpec {
            id: "f".into(),
            kind: EvaluandKind::LaplaceContinuousObservedNll,
            metric: None,
            derived_metric: None,
            supplied: None,
        }],
        design: DesignSpec::FisherRadial {
            radii: radii.to_vec(),
            directions,
            curve,
            metric: RadialMetric::default(),
        },
        summaries: vec![SummarySpec::FisherRadialAudit {
            evaluand: "f".into(),
        }],
    }
}

fn run(
    labels: &[&str],
    charts: &[&str],
    request: &ExplorationRequest,
    f: &Obj,
    metric: &Met,
) -> Result<Exploration, String> {
    let natural = |c: &[f64]| Ok(c.to_vec());
    let names: Vec<String> = labels.iter().map(|s| (*s).into()).collect();
    let ctx = SurfaceContext {
        anchor_kind: "model".into(),
        coordinates: names
            .iter()
            .zip(charts)
            .map(|(name, chart)| ChartCoordinate {
                law: ChartLaw::Domain(match *chart {
                    "log_positive" => ParameterDomain::Positive,
                    _ => ParameterDomain::Real,
                }),
                ..ChartCoordinate::unmodelled(name)
            })
            .collect(),
        natural_parameter_names: names,
        anchor: vec![0.0; labels.len()],
        plan: None,
        evaluand_description: "analytic".into(),
        gradient_objective: None,
        objective_name: None,
        random_effect_treatment: "none".into(),
        objective: f,
        blocks: None,
        natural: &natural,
        gradient: None,
        metric: Some(metric),
        metric_description: "analytic metric".into(),
    };
    explore_surface(request, &ctx, lineage())
}

fn audit(out: &Exploration) -> &FisherRadialAuditResult {
    let Some(SummaryResult::FisherRadialAudit(a)) = out.report.summaries.first() else {
        panic!("expected a fisher_radial_audit summary");
    };
    a
}

const H: [[f64; 2]; 2] = [[2.0, 0.6], [0.6, 1.0]];

fn quadratic(x: &[f64]) -> Result<f64, String> {
    Ok(0.5 * (H[0][0] * x[0] * x[0] + 2.0 * H[0][1] * x[0] * x[1] + H[1][1] * x[1] * x[1]))
}

fn flat_metric(_: &[f64]) -> Result<Vec<Vec<f64>>, String> {
    Ok(H.iter().map(|r| r.to_vec()).collect())
}

#[test]
fn quadratic_has_unit_q_for_every_direction_curve_and_radius() {
    let radii = [0.1, 0.5, 2.0, 5.0];
    for directions in [
        RadialDirections::CoordinateAxes,
        RadialDirections::MetricEigenvectors,
    ] {
        for curve in [
            RadialCurve::ChartRay,
            RadialCurve::NaturalRay,
            RadialCurve::Geodesic {
                steps_per_interval: 4,
                metric_step: 1e-3,
            },
        ] {
            let req = request(
                &["a", "b"],
                NuisanceTreatment::HeldAtAnchor,
                &radii,
                directions,
                curve,
            );
            let out = run(
                &["a", "b"],
                &["identity"; 2],
                &req,
                &quadratic,
                &flat_metric,
            )
            .unwrap();
            let a = audit(&out);
            assert_eq!(a.directions.len(), 2);
            assert_eq!(out.report.denominators.failed, 0);
            for dir in &a.directions {
                for e in &dir.entries {
                    for q in [e.q_plus, e.q_minus, e.q_even] {
                        let q = q.expect("evaluated");
                        assert!(
                            (q - 1.0).abs() < 1e-9,
                            "{directions:?} {curve:?} r={} q={q}",
                            e.radius
                        );
                    }
                    assert!(e.odd_slope.unwrap().abs() < 1e-9);
                }
            }
        }
    }
}

#[test]
fn nonlinear_surface_matches_the_closed_form_and_exposes_the_asymmetry() {
    // f = e^x - x - 1 is stationary at 0 with f'' = 1; the constant metric 1 is the anchor Fisher.
    let f = |x: &[f64]| Ok(math::exp(x[0]) - x[0] - 1.0);
    let g = |_: &[f64]| Ok(vec![vec![1.0]]);
    let radii = [0.25, 1.0, 2.0];
    let req = request(
        &["a"],
        NuisanceTreatment::HeldAtAnchor,
        &radii,
        RadialDirections::CoordinateAxes,
        RadialCurve::ChartRay,
    );
    let out = run(&["a"], &["identity"], &req, &f, &g).unwrap();
    let a = audit(&out);
    for e in &a.directions[0].entries {
        let r = e.radius;
        let qp = 2.0 * (math::exp(r) - r - 1.0) / (r * r);
        let qm = 2.0 * (math::exp(-r) + r - 1.0) / (r * r);
        assert!((e.q_plus.unwrap() - qp).abs() < 1e-12);
        assert!((e.q_minus.unwrap() - qm).abs() < 1e-12);
        assert!((e.q_even.unwrap() - 2.0 * (math::cosh(r) - 1.0) / (r * r)).abs() < 1e-12);
        assert!(
            (e.odd_slope.unwrap() - (math::exp(r) - math::exp(-r) - 2.0 * r) / (2.0 * r)).abs()
                < 1e-12
        );
    }
    // The positive side is stiffer than the metric says, the negative side softer.
    let last = a.directions[0].entries.last().unwrap();
    assert!(last.q_plus.unwrap() > 1.5 && last.q_minus.unwrap() < 1.0);
    assert!(last.odd_to_even.unwrap() > 0.0);
}

#[test]
fn geodesic_follows_the_exact_curve_of_a_varying_metric() {
    // g(x) = e^{2x}: arc length is e^x - 1, so the geodesic from 0 with unit speed is ln(1 + s).
    let f = |x: &[f64]| Ok(x[0]);
    let g = |x: &[f64]| Ok(vec![vec![math::exp(2.0 * x[0])]]);
    let radii = [0.25, 0.5, 0.75];
    let req = request(
        &["a"],
        NuisanceTreatment::HeldAtAnchor,
        &radii,
        RadialDirections::CoordinateAxes,
        RadialCurve::Geodesic {
            steps_per_interval: 20,
            metric_step: 1e-4,
        },
    );
    let out = run(&["a"], &["identity"], &req, &f, &g).unwrap();
    for p in &out.points {
        let tag = p.radial.as_ref().unwrap();
        if tag.direction.is_none() {
            continue;
        }
        let exact = math::ln(1.0 + f64::from(tag.sign) * tag.radius);
        assert!(
            (p.axis_values[0] - exact).abs() < 1e-6,
            "sign {} r {}: {} vs {exact}",
            tag.sign,
            tag.radius,
            p.axis_values[0]
        );
    }
    assert!(audit(&out).geodesic_max_norm_drift.unwrap() < 1e-6);
    // The chart ray at the same radii lands elsewhere, so the arm is not a relabelled chart ray.
    let ray = request(
        &["a"],
        NuisanceTreatment::HeldAtAnchor,
        &radii,
        RadialDirections::CoordinateAxes,
        RadialCurve::ChartRay,
    );
    let chart = run(&["a"], &["identity"], &ray, &f, &g).unwrap();
    assert!((chart.points[3].axis_values[0] - out.points[3].axis_values[0]).abs() > 0.01);
}

#[test]
fn natural_ray_leaves_the_positive_domain_at_a_predicted_radius_and_keeps_the_failures() {
    let f = |x: &[f64]| Ok(0.5 * x[0] * x[0]);
    let g = |_: &[f64]| Ok(vec![vec![1.0]]);
    let radii = [0.5, 1.0, 2.0];
    let req = request(
        &["log_a"],
        NuisanceTreatment::HeldAtAnchor,
        &radii,
        RadialDirections::CoordinateAxes,
        RadialCurve::NaturalRay,
    );
    let out = run(&["log_a"], &["log_positive"], &req, &f, &g).unwrap();
    let a = audit(&out);
    let d = &a.directions[0];
    assert_eq!(d.first_failure_radius_minus, Some(1.0));
    assert_eq!(d.first_failure_radius_plus, None);
    // Two minus-side points failed and stay in the denominators; nothing was dropped.
    assert_eq!(out.report.denominators.requested, 1 + 6);
    assert_eq!(out.report.denominators.failed, 2);
    let q = d.entries[0].q_plus.unwrap();
    assert!((q - 2.0 * 0.5 * math::ln(1.5f64).powi(2) / 0.25).abs() < 1e-12);
    assert!(out
        .points
        .iter()
        .filter(|p| p.status == PointStatus::EvaluationFailed)
        .all(|p| p.failure.as_deref().unwrap().contains("positive domain")));
    // The same radii on the chart ray never fail: the failures belong to the curve.
    let chart = request(
        &["log_a"],
        NuisanceTreatment::HeldAtAnchor,
        &radii,
        RadialDirections::CoordinateAxes,
        RadialCurve::ChartRay,
    );
    let chart = run(&["log_a"], &["log_positive"], &chart, &f, &g).unwrap();
    assert_eq!(chart.report.denominators.failed, 0);
}

#[test]
fn objective_failures_stay_in_the_denominators_and_set_the_first_failure_radius() {
    let f = |x: &[f64]| {
        if x[0] > 0.6 {
            Err("surface ends".to_string())
        } else {
            Ok(0.5 * x[0] * x[0])
        }
    };
    let g = |_: &[f64]| Ok(vec![vec![1.0]]);
    let radii = [0.25, 0.5, 1.0, 2.0];
    let req = request(
        &["a"],
        NuisanceTreatment::HeldAtAnchor,
        &radii,
        RadialDirections::CoordinateAxes,
        RadialCurve::ChartRay,
    );
    let out = run(&["a"], &["identity"], &req, &f, &g).unwrap();
    let a = audit(&out);
    assert_eq!(a.directions[0].first_failure_radius_plus, Some(1.0));
    assert_eq!(a.directions[0].first_failure_radius_minus, None);
    assert_eq!(out.report.denominators.failed, 2);
    assert_eq!(out.report.denominators.attempted, 9);
    assert!(a.directions[0].entries[2].q_even.is_none());
}

#[test]
fn profiled_radii_use_the_schur_complement_and_the_held_block_is_reported() {
    // Axis `a` only: profiling `b` out of H leaves the Schur complement 2 - 0.36 = 1.64.
    let req = request(
        &["a"],
        NuisanceTreatment::Profiled {
            profile: ProfilePolicy::default(),
        },
        &[0.5, 1.0],
        RadialDirections::CoordinateAxes,
        RadialCurve::ChartRay,
    );
    let out = run(
        &["a", "b"],
        &["identity"; 2],
        &req,
        &quadratic,
        &flat_metric,
    )
    .unwrap();
    let a = audit(&out);
    assert!((a.metric_matrix[0][0] - (2.0 - 0.36)).abs() < 1e-12);
    assert!((a.held_block_matrix.as_ref().unwrap()[0][0] - 2.0).abs() < 1e-12);
    for e in &a.directions[0].entries {
        assert!((e.q_even.unwrap() - 1.0).abs() < 1e-5, "{:?}", e);
    }
    // The held surface has curvature 2, so against the profiled metric it reads 2 / 1.64.
    let held = request(
        &["a"],
        NuisanceTreatment::HeldAtAnchor,
        &[0.5],
        RadialDirections::CoordinateAxes,
        RadialCurve::ChartRay,
    );
    let out = run(
        &["a", "b"],
        &["identity"; 2],
        &held,
        &quadratic,
        &flat_metric,
    )
    .unwrap();
    assert!((audit(&out).metric_matrix[0][0] - 2.0).abs() < 1e-12);
}

#[test]
fn request_validation_rejects_ambiguous_radial_requests() {
    let base = request(
        &["a"],
        NuisanceTreatment::HeldAtAnchor,
        &[0.5, 1.0],
        RadialDirections::CoordinateAxes,
        RadialCurve::ChartRay,
    );
    base.validate().unwrap();
    let mut with_range = base.clone();
    with_range.axes[0].range = Some(CoordinateRange::chart(-1.0, 1.0));
    assert!(with_range.validate().unwrap_err().contains("radii"));
    let mut descending = base.clone();
    descending.design = DesignSpec::FisherRadial {
        radii: vec![1.0, 0.5],
        directions: RadialDirections::CoordinateAxes,
        curve: RadialCurve::ChartRay,
        metric: RadialMetric::default(),
    };
    assert!(descending.validate().is_err());
    let mut profiled_geodesic = base.clone();
    profiled_geodesic.design = DesignSpec::FisherRadial {
        radii: vec![0.5],
        directions: RadialDirections::CoordinateAxes,
        curve: RadialCurve::Geodesic {
            steps_per_interval: 2,
            metric_step: 1e-3,
        },
        metric: RadialMetric::default(),
    };
    profiled_geodesic.nuisance_treatment = NuisanceTreatment::Profiled {
        profile: ProfilePolicy::default(),
    };
    assert!(profiled_geodesic
        .validate()
        .unwrap_err()
        .contains("held_at_anchor"));
    let mut tensor = base.clone();
    tensor.design = DesignSpec::TensorGrid {
        points_per_axis: 3,
        max_candidates: 100,
        frame: None,
    };
    assert!(tensor.validate().unwrap_err().contains("range is required"));
    let mut no_design = base;
    no_design.design = DesignSpec::TensorGrid {
        points_per_axis: 3,
        max_candidates: 100,
        frame: None,
    };
    no_design.axes[0].range = Some(CoordinateRange::chart(-1.0, 1.0));
    assert!(no_design
        .validate()
        .unwrap_err()
        .contains("fisher_radial_audit"));
}

/// Each defect of the metric the radii are measured in is refused by name before any point is
/// scored: a non-positive axis diagonal, an indefinite restricted metric, a nuisance block with no
/// Schur complement.
#[test]
fn a_metric_the_radii_cannot_be_measured_in_is_refused_by_name() {
    let go = |axes: &[&str], nuisance: NuisanceTreatment, directions, metric: [[f64; 2]; 2]| {
        let req = request(axes, nuisance, &[0.5], directions, RadialCurve::ChartRay);
        let g = move |_: &[f64]| Ok(metric.iter().map(|r| r.to_vec()).collect());
        run(&["a", "b"], &["identity"; 2], &req, &quadratic, &g).unwrap_err()
    };
    let held = || NuisanceTreatment::HeldAtAnchor;
    let profiled = || NuisanceTreatment::Profiled {
        profile: ProfilePolicy::default(),
    };
    let err = go(
        &["a"],
        held(),
        RadialDirections::CoordinateAxes,
        [[0.0, 0.0], [0.0, 1.0]],
    );
    assert!(
        err.contains("metric diagonal for \"a\" is not positive"),
        "{err}"
    );
    let err = go(
        &["a", "b"],
        held(),
        RadialDirections::MetricEigenvectors,
        [[1.0, 2.0], [2.0, 1.0]],
    );
    assert!(
        err.contains("the restricted metric is not positive definite"),
        "{err}"
    );
    let err = go(
        &["a"],
        profiled(),
        RadialDirections::CoordinateAxes,
        [[2.0, 0.0], [0.0, 0.0]],
    );
    assert!(
        err.contains(
            "the nuisance block of the metric is not positive definite; no Schur complement"
        ),
        "{err}"
    );
}

/// A profiled request whose axes are every coordinate has no nuisance to profile: the metric is the
/// full one, and the held block is that same matrix.
#[test]
fn a_profile_with_no_nuisance_coordinate_measures_radii_in_the_full_metric() {
    let req = request(
        &["a", "b"],
        NuisanceTreatment::Profiled {
            profile: ProfilePolicy::default(),
        },
        &[0.5],
        RadialDirections::CoordinateAxes,
        RadialCurve::ChartRay,
    );
    let out = run(
        &["a", "b"],
        &["identity"; 2],
        &req,
        &quadratic,
        &flat_metric,
    )
    .unwrap();
    let a = audit(&out);
    let full: Vec<Vec<f64>> = H.iter().map(|r| r.to_vec()).collect();
    assert_eq!(a.metric_matrix, full);
    assert_eq!(a.held_block_matrix.as_ref(), Some(&full));
    for d in &a.directions {
        assert!((d.entries[0].q_even.unwrap() - 1.0).abs() < 1e-9, "{d:?}");
    }
}

/// A geodesic whose metric fails part-way is dead from that radius on: every later point on that
/// side keeps the failure and stays in the denominators, the other side is unaffected.
#[test]
fn a_geodesic_that_meets_a_failing_metric_fails_from_that_radius_on() {
    let f = |x: &[f64]| Ok(0.5 * x[0] * x[0]);
    let g = |x: &[f64]| {
        if x[0] > 0.3 {
            Err("metric undefined past 0.3".to_string())
        } else {
            Ok(vec![vec![1.0]])
        }
    };
    let req = request(
        &["a"],
        NuisanceTreatment::HeldAtAnchor,
        &[0.25, 0.5, 1.0],
        RadialDirections::CoordinateAxes,
        RadialCurve::Geodesic {
            steps_per_interval: 4,
            metric_step: 1e-3,
        },
    );
    let out = run(&["a"], &["identity"], &req, &f, &g).unwrap();
    let a = audit(&out);
    assert_eq!(a.directions[0].first_failure_radius_plus, Some(0.5));
    assert_eq!(a.directions[0].first_failure_radius_minus, None);
    assert_eq!(out.report.denominators.failed, 2);
    for p in &out.points {
        let tag = p.radial.as_ref().unwrap();
        if tag.sign == 1 && tag.radius > 0.25 {
            assert_eq!(p.status, PointStatus::EvaluationFailed);
            assert!(
                p.failure
                    .as_deref()
                    .unwrap()
                    .starts_with("geodesic integration failed before radius 0.5"),
                "{:?}",
                p.failure
            );
        } else {
            assert_ne!(p.status, PointStatus::EvaluationFailed, "{tag:?}");
        }
    }
}
