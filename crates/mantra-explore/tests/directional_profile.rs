//! Issue #47: the directional profile against closed forms.
//!
//! For `f(x) = 1/2 x^T H x + kappa (u . x)^3` the profile along the unit vector `u` is exactly
//! `p(t) = t^2 / (2 u^T H^-1 u) + kappa t^3`: the quadratic coefficient is the Schur complement of
//! `H` over the complement of `u`, *not* the straight slice's `u^T H u / 2`, and the cubic term is
//! carried through unchanged because it depends on `t` alone. A profile that held the complement at
//! the anchor reproduces the slice coefficient, so these comparisons fail under it; an
//! eigenvector-only oracle would not, because there the slice and the profile agree.

use mantra_explore::*;

const H: [[f64; 3]; 3] = [[2.0, 1.8, 0.0], [1.8, 2.0, 0.0], [0.0, 0.0, 3.0]];
const KAPPA: f64 = 0.4;

fn unit(direction: [f64; 3]) -> [f64; 3] {
    let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    direction.map(|x| x / norm)
}

fn surface(u: [f64; 3]) -> impl Fn(&[f64]) -> Result<f64, String> + Sync {
    move |c: &[f64]| {
        let mut v = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                v += 0.5 * c[i] * H[i][j] * c[j];
            }
        }
        let t: f64 = (0..3).map(|i| u[i] * c[i]).sum();
        Ok(v + KAPPA * t.powi(3))
    }
}

/// `u^T H^-1 u` by solving `H w = u` with the 3x3 closed form (Cramer's rule).
fn inverse_quadratic(u: [f64; 3]) -> f64 {
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(H);
    let w: Vec<f64> = (0..3)
        .map(|k| {
            let mut m = H;
            for i in 0..3 {
                m[i][k] = u[i];
            }
            det(m) / d
        })
        .collect();
    (0..3).map(|i| u[i] * w[i]).sum()
}

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

fn request(direction: [f64; 3]) -> DirectionalProfileRequest {
    DirectionalProfileRequest {
        schema_version: DIRECTIONAL_PROFILE_REQUEST_SCHEMA.into(),
        direction: ["x", "y", "z"]
            .iter()
            .zip(direction)
            .map(|(coordinate, component)| DirectionComponent {
                target: CoordinateTarget::parameter(*coordinate),
                component,
            })
            .collect(),
        half_range: 2.0,
        points_per_side: 4,
        profile: ProfilePolicy {
            gradient_tolerance: 1e-9,
            ..ProfilePolicy::default()
        },
        marginal_approximation: Default::default(),
    }
}

fn run(
    request: &DirectionalProfileRequest,
    objective: &(dyn Fn(&[f64]) -> Result<f64, String> + Sync),
    anchor: Vec<f64>,
) -> Result<DirectionalProfile, String> {
    let natural = |c: &[f64]| Ok(c.to_vec());
    let ctx = SurfaceContext {
        anchor_kind: "model".into(),
        coordinates: ["x", "y", "z"].map(ChartCoordinate::unmodelled).to_vec(),
        natural_parameter_names: vec!["x".into(), "y".into(), "z".into()],
        anchor,
        plan: None,
        evaluand_description: "analytic quadratic plus a cubic in t".into(),
        gradient_objective: None,
        objective_name: None,
        random_effect_treatment: "none".into(),
        objective,
        blocks: None,
        natural: &natural,
        gradient: None,
        metric: None,
        metric_description: String::new(),
    };
    directional_profile_on(request, &ctx, lineage())
}

#[test]
fn the_profile_is_the_schur_complement_curve_not_the_straight_slice() {
    for raw in [[1.0, 0.5, 0.3], [1.0, 0.0, 0.0], [-0.3, 1.0, -0.7]] {
        let u = unit(raw);
        let profile = run(&request(raw), &surface(u), vec![0.0; 3]).unwrap();
        let schur = 1.0 / inverse_quadratic(u);
        let slice = (0..3)
            .map(|i| (0..3).map(|j| u[i] * H[i][j] * u[j]).sum::<f64>())
            .sum::<f64>();
        // The two coefficients genuinely differ for these directions (the slice overstates).
        if raw != [0.0, 0.0, 1.0] {
            assert!(
                slice > schur * 1.05,
                "direction {raw:?} cannot discriminate"
            );
        }
        assert_eq!(profile.points.len(), 9);
        assert_eq!(profile.denominators.evaluated, 9, "{profile:?}");
        for point in &profile.points {
            let expected = 0.5 * schur * point.t * point.t + KAPPA * point.t.powi(3);
            let got = point.change_from_profile_at_zero.expect("evaluated");
            assert!(
                (got - expected).abs() < 1e-7 * (1.0 + expected.abs()),
                "direction {raw:?} t={}: profile {got} vs closed form {expected}",
                point.t
            );
            // The reported nuisance optimum lies on the constraint hyperplane u . (x - x0) = t.
            let x = point.chart_coordinates.as_ref().expect("coordinates");
            let along: f64 = (0..3).map(|i| u[i] * x[i]).sum();
            assert!((along - point.t).abs() < 1e-9, "{along} vs {}", point.t);
        }
        // The cubic term makes the profile asymmetric: +t and -t differ by exactly 2 kappa t^3.
        let plus = profile
            .points
            .last()
            .unwrap()
            .change_from_profile_at_zero
            .unwrap();
        let minus = profile
            .points
            .first()
            .unwrap()
            .change_from_profile_at_zero
            .unwrap();
        assert!((plus - minus - 2.0 * KAPPA * 8.0).abs() < 1e-6);
    }
}

#[test]
fn the_direction_is_normalized_and_echoed() {
    let u = unit([2.0, 1.0, 0.6]);
    let profile = run(&request([2.0, 1.0, 0.6]), &surface(u), vec![0.0; 3]).unwrap();
    for (got, want) in profile.unit_direction.iter().zip(u) {
        assert!((got - want).abs() < 1e-12);
    }
    // A scaled direction names the same profile.
    let scaled = run(&request([4.0, 2.0, 1.2]), &surface(u), vec![0.0; 3]).unwrap();
    for (a, b) in profile.points.iter().zip(&scaled.points) {
        assert_eq!(a.t, b.t);
        assert!((a.profiled_objective.unwrap() - b.profiled_objective.unwrap()).abs() < 1e-9);
    }
}

#[test]
fn an_off_origin_anchor_shifts_the_profile_coordinates_not_its_shape() {
    let u = unit([1.0, 0.5, 0.3]);
    let anchor = vec![0.7, -0.4, 0.2];
    let profile = run(&request([1.0, 0.5, 0.3]), &surface(u), anchor.clone()).unwrap();
    // `t` is measured from the anchor along u; the nuisance optimum is a point of the original chart.
    for point in &profile.points {
        let x = point.chart_coordinates.as_ref().unwrap();
        let along: f64 = (0..3).map(|i| u[i] * (x[i] - anchor[i])).sum();
        assert!((along - point.t).abs() < 1e-9);
    }
    assert_eq!(profile.anchor_coordinates, anchor);
}

#[test]
fn bounds_extra_starts_and_unknown_or_zero_directions_are_rejected() {
    let u = unit([1.0, 0.0, 0.0]);
    let objective = surface(u);
    let mut with_bounds = request([1.0, 0.0, 0.0]);
    with_bounds.profile.bounds = vec![ChartBound {
        target: CoordinateTarget::parameter("y"),
        range: CoordinateRange::Chart([Some(-1.0), None]),
    }];
    assert!(run(&with_bounds, &objective, vec![0.0; 3])
        .unwrap_err()
        .contains("bounds"));
    let mut unknown = request([1.0, 0.0, 0.0]);
    unknown.direction[0].target = CoordinateTarget::parameter("w");
    assert!(run(&unknown, &objective, vec![0.0; 3])
        .unwrap_err()
        .contains("no coordinate for w"));
    assert!(run(&request([0.0, 0.0, 0.0]), &objective, vec![0.0; 3])
        .unwrap_err()
        .contains("zero vector"));
}

#[test]
fn a_failed_point_stays_in_the_denominator() {
    let u = unit([1.0, 0.5, 0.3]);
    let inner = surface(u);
    // The objective fails far along +u; those rows must be reported, not dropped.
    let failing = move |c: &[f64]| -> Result<f64, String> {
        let t: f64 = (0..3).map(|i| u[i] * c[i]).sum();
        if t > 1.5 {
            Err("synthetic evaluation failure".into())
        } else {
            inner(c)
        }
    };
    let profile = run(&request([1.0, 0.5, 0.3]), &failing, vec![0.0; 3]).unwrap();
    assert_eq!(profile.denominators.requested, 9);
    assert!(profile.denominators.evaluation_failed >= 1, "{profile:?}");
    assert_eq!(
        profile.denominators.requested,
        profile.denominators.evaluated
            + profile.denominators.profile_not_converged
            + profile.denominators.profile_at_bound
            + profile.denominators.evaluation_failed
    );
    assert!(profile.points.iter().any(|p| p
        .failure
        .as_deref()
        .is_some_and(|f| f.contains("synthetic"))));
}

#[test]
fn the_reference_point_is_found_when_the_grid_centre_is_not_exactly_zero() {
    // half_range = 0.1 with 3 points per side puts the centre at ~1.4e-17 in floating point, so a
    // lookup by `t == 0.0` loses the profile at zero and every change is reported as absent.
    let u = unit([1.0, 0.5, 0.3]);
    let mut request = request([1.0, 0.5, 0.3]);
    request.half_range = 0.1;
    request.points_per_side = 3;
    let profile = run(&request, &surface(u), vec![0.0; 3]).unwrap();
    let centre = &profile.points[3];
    assert_eq!(centre.t, 0.0);
    assert_eq!(centre.change_from_profile_at_zero, Some(0.0));
    let schur = 1.0 / inverse_quadratic(u);
    for point in &profile.points {
        let expected = 0.5 * schur * point.t * point.t + KAPPA * point.t.powi(3);
        let got = point.change_from_profile_at_zero.expect("reference found");
        assert!(
            (got - expected).abs() < 1e-7,
            "t={}: {got} vs {expected}",
            point.t
        );
    }
}

/// The directional driver scores what the request declares: a surface under the adaptive
/// Gauss-Hermite declaration is profiled by the same Schur-complement curve (the analytic surface
/// does not depend on the label), and the expected-curvature objective is refused by name.
#[test]
fn the_declared_objective_is_carried_or_refused_by_name() {
    let raw = [1.0, 0.5, 0.3];
    let u = unit(raw);
    let mut adaptive = request(raw);
    adaptive.marginal_approximation =
        mantra_model::MarginalApproximation::AdaptiveGaussHermiteContinuous {
            nodes_per_dimension: std::num::NonZeroUsize::new(3).unwrap(),
            grid_factor: Default::default(),
            anchor: Default::default(),
        };
    let profile = run(&adaptive, &surface(u), vec![0.0; 3]).unwrap();
    let laplace = run(&request(raw), &surface(u), vec![0.0; 3]).unwrap();
    assert_eq!(profile.denominators.evaluated, 9);
    for (a, l) in profile.points.iter().zip(&laplace.points) {
        assert_eq!(a.t, l.t);
        assert_eq!(a.profiled_objective, l.profiled_objective);
    }
    let schur = 1.0 / inverse_quadratic(u);
    let last = profile.points.last().unwrap();
    let expected = 0.5 * schur * 4.0 + KAPPA * 8.0;
    assert!((last.change_from_profile_at_zero.unwrap() - expected).abs() < 1e-7 * expected);

    let mut curvature = request(raw);
    curvature.marginal_approximation =
        mantra_model::MarginalApproximation::LaplaceExpectedCurvatureContinuous;
    let err = run(&curvature, &surface(u), vec![0.0; 3]).unwrap_err();
    assert!(
        err.starts_with("surface exploration does not score LaplaceExpectedCurvatureContinuous"),
        "{err}"
    );
}
