//! Metric tensors, their jets, geodesic integration and vector transport: the closed-form values
//! of what they compute and the refusal each malformed request gets by name. A failing metric
//! field is injected by call count, so the stage of the integrator that met the failure is the
//! thing under test.

use mantra_types::math;
use std::cell::Cell;

use mantra_manifolds::{
    curvature_at, exponential_map, finite_difference_metric_jet, integrate_geodesic,
    isometric_vector_transport, riemannian_inner_product, sectional_curvature,
    transport_coordinate_tangent, GeodesicConfig, GeodesicTermination, MetricJet, MetricTensor,
};
use mantra_types::{MantraError, Result};

fn message<T: std::fmt::Debug>(result: Result<T>) -> String {
    result.expect_err("expected a refusal").to_string()
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance, "{a} vs {b}");
}

fn flat_1d(_: &[f64]) -> Result<MetricTensor> {
    MetricTensor::new(vec![vec![2.0]])
}

/// A flat one-dimensional metric that fails, with `injected`, on its `fail_at`-th call (1-based).
fn failing_on_call(counter: &Cell<usize>, fail_at: usize) -> Result<MetricTensor> {
    counter.set(counter.get() + 1);
    if counter.get() == fail_at {
        Err(MantraError::Validation("injected".into()))
    } else {
        flat_1d(&[])
    }
}

// ---- MetricTensor -----------------------------------------------------------------------------

#[test]
fn a_metric_tensor_must_be_square_finite_symmetric_and_positive_definite() {
    assert_eq!(
        message(MetricTensor::new(vec![])),
        "validation error: metric tensor must be a non-empty square matrix"
    );
    assert_eq!(
        message(MetricTensor::new(vec![vec![1.0, 0.0], vec![0.0]])),
        "validation error: metric tensor must be a non-empty square matrix"
    );
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            message(MetricTensor::new(vec![vec![1.0, 0.0], vec![0.0, bad]])),
            "validation error: metric tensor entries must be finite"
        );
    }
    let asymmetric = message(MetricTensor::new(vec![vec![1.0, 0.5], vec![0.0, 1.0]]));
    assert!(asymmetric.contains("must be symmetric: entry (0, 1) is 0.5 but (1, 0) is 0"));
    // Symmetric with an eigenvalue of -1: a numerical, not a structural, refusal.
    assert_eq!(
        message(MetricTensor::new(vec![vec![1.0, 2.0], vec![2.0, 1.0]])),
        "numerical failure: metric tensor is not positive definite"
    );
}

#[test]
fn a_metric_tensor_reports_its_factor_log_determinant_and_inverse_action() {
    let tensor = MetricTensor::new(vec![vec![4.0, 2.0], vec![2.0, 5.0]]).unwrap();
    assert_eq!(tensor.dimension(), 2);
    assert_eq!(tensor.values(), &[vec![4.0, 2.0], vec![2.0, 5.0]]);
    // L L^T = G with L = [[2, 0], [1, 2]]; det G = 16.
    let lower = tensor.cholesky_lower();
    close(lower[0][0], 2.0, 1e-15);
    close(lower[1][0], 1.0, 1e-15);
    close(lower[1][1], 2.0, 1e-15);
    close(tensor.log_determinant(), math::ln(16.0_f64), 1e-14);

    // G x = (1, 2) with G = [[4, 1], [1, 3]]: x = (1, 7) / 11.
    let g = MetricTensor::new(vec![vec![4.0, 1.0], vec![1.0, 3.0]]).unwrap();
    let x = g.inverse_action(&[1.0, 2.0]).unwrap();
    close(x[0], 1.0 / 11.0, 1e-15);
    close(x[1], 7.0 / 11.0, 1e-15);
    assert_eq!(
        message(g.inverse_action(&[1.0])),
        "validation error: metric inverse-action dimension mismatch"
    );
    assert_eq!(
        message(g.whiten_standard_normal(&[1.0, 2.0, 3.0])),
        "validation error: metric whitening dimension mismatch"
    );
}

// ---- MetricJet and its finite-difference construction -----------------------------------------

#[test]
fn a_metric_jet_checks_its_step_shape_and_finiteness() {
    let metric = MetricTensor::new(vec![vec![1.0]]).unwrap();
    let ok = vec![vec![vec![0.5]]];
    for step in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            message(MetricJet::new(metric.clone(), ok.clone(), step)),
            "validation error: metric-derivative coordinate step must be finite and positive"
        );
    }
    for bad_shape in [
        vec![],
        vec![vec![vec![0.5]], vec![vec![0.5]]],
        vec![vec![vec![0.5, 0.5]]],
        vec![vec![vec![0.5], vec![0.5]]],
    ] {
        assert_eq!(
            message(MetricJet::new(metric.clone(), bad_shape, 1e-4)),
            "validation error: metric derivative tensor dimension mismatch"
        );
    }
    assert_eq!(
        message(MetricJet::new(
            metric.clone(),
            vec![vec![vec![f64::NAN]]],
            1e-4
        )),
        "validation error: metric derivative entries must be finite"
    );
    let jet = MetricJet::new(metric, ok, 1e-4).unwrap();
    assert_eq!(jet.coordinate_step, 1e-4);
}

#[test]
fn the_finite_difference_jet_of_a_quadratic_metric_is_exact_and_refuses_inconsistent_fields() {
    // G(x) = 1 + x^2 has dG/dx = 2x, which a central difference reproduces exactly.
    let quadratic = |x: &[f64]| MetricTensor::new(vec![vec![1.0 + x[0] * x[0]]]);
    let jet = finite_difference_metric_jet(&[2.0], 1e-3, &quadratic).unwrap();
    close(jet.derivatives[0][0][0], 4.0, 1e-8);
    close(jet.metric.values()[0][0], 5.0, 1e-15);
    assert_eq!(jet.coordinate_step, 1e-3);

    assert_eq!(
        message(finite_difference_metric_jet(&[2.0], 0.0, &quadratic)),
        "validation error: metric-derivative coordinate step must be finite and positive"
    );
    // A field of the wrong dimension for the coordinates.
    assert_eq!(
        message(finite_difference_metric_jet(&[2.0, 3.0], 1e-3, &quadratic)),
        "validation error: metric field dimension does not match coordinates"
    );
    // A field that changes dimension once it is perturbed.
    let unstable = |x: &[f64]| {
        if x[0] == 2.0 {
            MetricTensor::new(vec![vec![1.0]])
        } else {
            MetricTensor::new(vec![vec![1.0, 0.0], vec![0.0, 1.0]])
        }
    };
    assert_eq!(
        message(finite_difference_metric_jet(&[2.0], 1e-3, &unstable)),
        "validation error: metric field changed dimension under perturbation"
    );
}

// ---- exponential map ----------------------------------------------------------------------------

#[test]
fn the_exponential_map_refuses_a_malformed_request_by_name() {
    let config = GeodesicConfig::default();
    assert_eq!(config.integration_steps, 16);
    assert_eq!(config.metric_derivative_step, 1e-4);
    let mismatch = "validation error: geodesic coordinate/tangent dimension mismatch";
    assert_eq!(
        message(exponential_map(&[], &[], config, flat_1d)),
        mismatch
    );
    assert_eq!(
        message(exponential_map(&[0.0], &[1.0, 2.0], config, flat_1d)),
        mismatch
    );
    let invalid = "validation error: invalid geodesic integration configuration or state";
    let bad_configs = [
        GeodesicConfig {
            integration_steps: 0,
            ..config
        },
        GeodesicConfig {
            metric_derivative_step: 0.0,
            ..config
        },
        GeodesicConfig {
            metric_derivative_step: f64::NAN,
            ..config
        },
    ];
    for bad in bad_configs {
        assert_eq!(
            message(exponential_map(&[0.0], &[1.0], bad, flat_1d)),
            invalid
        );
    }
    assert_eq!(
        message(exponential_map(&[f64::NAN], &[1.0], config, flat_1d)),
        invalid
    );
    assert_eq!(
        message(exponential_map(&[0.0], &[f64::INFINITY], config, flat_1d)),
        invalid
    );
}

#[test]
fn a_flat_metric_geodesic_is_a_straight_line_at_constant_velocity() {
    let result = exponential_map(&[1.0], &[3.0], GeodesicConfig::default(), flat_1d).unwrap();
    close(result.coordinates[0], 4.0, 1e-13);
    close(result.velocity[0], 3.0, 1e-13);
    assert_eq!(result.integration_steps, 16);
    assert_eq!(result.metric_derivative_step, 1e-4);
}

#[test]
fn a_metric_failure_in_any_runge_kutta_stage_is_returned_not_swallowed() {
    // One coordinate, so each right-hand side reads the metric three times: stages k1, k2, k3, k4
    // are calls 1-3, 4-6, 7-9 and 10-12.
    for (stage, fail_at) in [("k1", 1), ("k2", 4), ("k3", 7), ("k4", 10)] {
        let counter = Cell::new(0);
        let config = GeodesicConfig {
            integration_steps: 1,
            metric_derivative_step: 1e-4,
        };
        let error = message(exponential_map(&[0.0], &[1.0], config, |_| {
            failing_on_call(&counter, fail_at)
        }));
        assert_eq!(error, "validation error: injected", "stage {stage}");
    }
}

#[test]
fn a_geodesic_that_overflows_is_a_numerical_failure_not_a_state() {
    let config = GeodesicConfig {
        integration_steps: 1,
        metric_derivative_step: 1e-4,
    };
    assert_eq!(
        message(exponential_map(&[0.0], &[1e308], config, flat_1d)),
        "numerical failure: geodesic integration produced a non-finite state"
    );
}

// ---- integrate_geodesic ---------------------------------------------------------------------------

#[test]
fn a_geodesic_path_refuses_a_malformed_request_by_name() {
    let invalid = "validation error: invalid geodesic path configuration or state";
    let run =
        |coordinates: &[f64], tangent: &[f64], time: f64, steps: usize, h: f64, samples: usize| {
            message(integrate_geodesic(
                coordinates,
                tangent,
                time,
                steps,
                h,
                samples,
                &flat_1d,
            ))
        };
    assert_eq!(run(&[], &[], 1.0, 4, 1e-4, 3), invalid);
    assert_eq!(run(&[0.0], &[1.0, 2.0], 1.0, 4, 1e-4, 3), invalid);
    assert_eq!(run(&[0.0], &[1.0], 1.0, 0, 1e-4, 3), invalid);
    assert_eq!(run(&[0.0], &[1.0], 1.0, 4, 1e-4, 1), invalid);
    assert_eq!(run(&[0.0], &[1.0], 0.0, 4, 1e-4, 3), invalid);
    assert_eq!(run(&[0.0], &[1.0], f64::NAN, 4, 1e-4, 3), invalid);
    assert_eq!(run(&[0.0], &[1.0], 1.0, 4, 0.0, 3), invalid);
    assert_eq!(run(&[f64::NAN], &[1.0], 1.0, 4, 1e-4, 3), invalid);
}

#[test]
fn a_completed_flat_path_is_sampled_on_the_stride_and_conserves_the_norm() {
    let path = integrate_geodesic(&[0.0], &[1.0], 1.0, 4, 1e-4, 3, &flat_1d).unwrap();
    assert_eq!(path.termination, GeodesicTermination::Completed);
    assert_eq!(path.steps_completed, 4);
    assert_eq!(path.achieved_time, 1.0);
    assert_eq!(path.requested_time, 1.0);
    // At most 3 samples over 4 steps: the start and every second step.
    let times: Vec<f64> = path.samples.iter().map(|s| s.time).collect();
    assert_eq!(times, vec![0.0, 0.5, 1.0]);
    close(path.samples[1].coordinates[0], 0.5, 1e-14);
    close(path.endpoint[0], 1.0, 1e-14);
    close(path.endpoint_velocity[0], 1.0, 1e-14);
    assert_eq!(path.min_metric_eigenvalue, 2.0);
    assert!(path.max_norm_drift < 1e-14);
}

#[test]
fn a_metric_failure_ends_the_path_at_the_last_valid_state_and_says_where_it_met_it() {
    // Call 1 reads the metric at the start. A step then makes 12 reads inside the stages (calls
    // 2-13 for the first step) and a thirteenth to validate the accepted point (14); the second
    // step's stages are calls 15-26 and its validation call 27.
    let config_steps = 4;
    let in_stage = Cell::new(0);
    let path = integrate_geodesic(&[0.0], &[1.0], 1.0, config_steps, 1e-4, 5, &|_| {
        failing_on_call(&in_stage, 16)
    })
    .unwrap();
    // The failure was inside the second step's stages: the reported coordinates are the state
    // before that step, which is the state after the first.
    let GeodesicTermination::MetricFailure {
        time,
        coordinates,
        message,
    } = &path.termination
    else {
        panic!("expected a metric failure, got {:?}", path.termination);
    };
    assert_eq!(*time, 0.5);
    close(coordinates[0], 0.25, 1e-14);
    assert_eq!(message, "validation error: injected");
    assert_eq!(path.steps_completed, 1);
    assert_eq!(path.achieved_time, 0.25);
    close(path.endpoint[0], 0.25, 1e-14);

    let at_validation = Cell::new(0);
    let path = integrate_geodesic(&[0.0], &[1.0], 1.0, config_steps, 1e-4, 5, &|_| {
        failing_on_call(&at_validation, 27)
    })
    .unwrap();
    let GeodesicTermination::MetricFailure {
        time,
        coordinates,
        message,
    } = &path.termination
    else {
        panic!("expected a metric failure, got {:?}", path.termination);
    };
    // The failing point is the second step's accepted one, x = 0.5, which is reported as the
    // place the metric failed, while the path's own endpoint stays the last accepted state.
    assert_eq!(*time, 0.5);
    close(coordinates[0], 0.5, 1e-14);
    assert_eq!(message, "validation error: injected");
    assert_eq!(path.steps_completed, 1);
    close(path.endpoint[0], 0.25, 1e-14);
    assert_eq!(path.samples.len(), 2);
}

#[test]
fn a_path_whose_state_overflows_stops_with_a_non_finite_termination() {
    let path = integrate_geodesic(&[0.0], &[1e308], 1.0, 1, 1e-4, 2, &flat_1d).unwrap();
    assert_eq!(
        path.termination,
        GeodesicTermination::NonFiniteState { time: 1.0 }
    );
    assert_eq!(path.steps_completed, 0);
    assert_eq!(path.achieved_time, 0.0);
    assert_eq!(path.endpoint, vec![0.0]);
}

// ---- curvature entry points -------------------------------------------------------------------------

#[test]
fn curvature_refuses_a_bad_step_and_a_bad_or_degenerate_plane() {
    let flat_2d = |_: &[f64]| MetricTensor::new(vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
    for step in [0.0, -1e-3, f64::NAN] {
        assert_eq!(
            message(curvature_at(&[0.0, 0.0], step, &flat_2d)),
            "validation error: curvature derivative step must be finite and positive"
        );
    }
    let point = curvature_at(&[0.0, 0.0], 1e-3, &flat_2d).unwrap();
    // A flat plane has zero sectional curvature and the unit area of the coordinate square.
    let plane = sectional_curvature(&point, &[1.0, 0.0], &[0.0, 1.0]).unwrap();
    close(plane.value, 0.0, 1e-9);
    close(plane.denominator, 1.0, 1e-15);
    assert_eq!(
        message(sectional_curvature(&point, &[1.0], &[0.0, 1.0])),
        "validation error: sectional-curvature direction dimension mismatch"
    );
    assert_eq!(
        message(sectional_curvature(&point, &[1.0, 0.0], &[0.0, 1.0, 0.0])),
        "validation error: sectional-curvature direction dimension mismatch"
    );
    // Parallel directions span no plane.
    assert_eq!(
        message(sectional_curvature(&point, &[1.0, 0.0], &[2.0, 0.0])),
        "numerical failure: sectional-curvature plane is degenerate"
    );
}

// ---- vector transport -------------------------------------------------------------------------------

#[test]
fn coordinate_transport_is_the_identity() {
    assert_eq!(
        transport_coordinate_tangent(&[1.0, -2.0, 3.5]),
        vec![1.0, -2.0, 3.5]
    );
    assert!(transport_coordinate_tangent(&[]).is_empty());
}

#[test]
fn isometric_transport_solves_the_target_factor_against_the_source_factor_image() {
    // L_x = I and L_y = diag(2, 4): eta solves L_y^T eta = L_x^T v = v, so eta = v / diag.
    let identity = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let scaled = vec![vec![2.0, 0.0], vec![0.0, 4.0]];
    let moved = isometric_vector_transport(&identity, &scaled, &[2.0, 4.0]).unwrap();
    assert_eq!(moved, vec![1.0, 1.0]);

    // A non-diagonal target factor exercises the back-substitution: L_y = [[1, 0], [3, 1]],
    // so L_y^T = [[1, 3], [0, 1]] and L_y^T eta = (7, 2) gives eta = (1, 2).
    let skew = vec![vec![1.0, 0.0], vec![3.0, 1.0]];
    let moved = isometric_vector_transport(&identity, &skew, &[7.0, 2.0]).unwrap();
    assert_eq!(moved, vec![1.0, 2.0]);

    // The source factor enters through its transpose: L_x = [[1, 0], [3, 1]] gives
    // L_x^T v = (v0 + 3 v1, v1).
    let moved = isometric_vector_transport(&skew, &identity, &[1.0, 2.0]).unwrap();
    assert_eq!(moved, vec![7.0, 2.0]);
}

#[test]
fn isometric_transport_refuses_mismatched_dimensions_and_a_non_positive_diagonal() {
    let two = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let one = vec![vec![1.0]];
    let error = message(isometric_vector_transport(&one, &two, &[1.0, 2.0]));
    assert_eq!(
        error,
        "validation error: metric Cholesky factor dimension mismatch: tangent=2, L_x=1, L_y=2"
    );
    assert!(message(isometric_vector_transport(&two, &one, &[1.0, 2.0])).contains("L_x=2, L_y=1"));
    for diag in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let bad = vec![vec![1.0, 0.0], vec![0.0, diag]];
        let error = message(isometric_vector_transport(&two, &bad, &[1.0, 2.0]));
        assert!(
            error.starts_with("validation error: metric Cholesky diagonal at 1 is not positive"),
            "{diag}: {error}"
        );
    }
}

#[test]
fn the_riemannian_inner_product_is_the_euclidean_one_of_the_factor_images() {
    // G = L L^T with L = [[2, 0], [1, 3]]: L^T u = (2 u0 + u1, 3 u1).
    let lower = vec![vec![2.0, 0.0], vec![1.0, 3.0]];
    let value = riemannian_inner_product(&lower, &[1.0, 0.0], &[0.0, 1.0]).unwrap();
    // (2, 0) . (1, 3) = 2.
    assert_eq!(value, 2.0);
    let norm = riemannian_inner_product(&lower, &[1.0, 1.0], &[1.0, 1.0]).unwrap();
    // L^T (1, 1) = (3, 3): 18.
    assert_eq!(norm, 18.0);
    assert_eq!(
        message(riemannian_inner_product(&lower, &[1.0], &[1.0, 1.0])),
        "validation error: dimension mismatch in inner product"
    );
    assert_eq!(
        message(riemannian_inner_product(&lower, &[1.0, 1.0], &[1.0])),
        "validation error: dimension mismatch in inner product"
    );
    assert_eq!(
        message(riemannian_inner_product(
            &lower[..1],
            &[1.0, 1.0],
            &[1.0, 1.0]
        )),
        "validation error: dimension mismatch in inner product"
    );
}

// ---- the matrix-free operator boundary ------------------------------------------------------------------

#[test]
fn an_operators_explicit_matrix_has_the_images_of_the_basis_vectors_as_columns() {
    use mantra_manifolds::MatrixFreeOperator;
    // A deliberately non-symmetric operator, so a transposed assembly would show.
    struct Skew;
    impl MatrixFreeOperator for Skew {
        fn dimension(&self) -> usize {
            3
        }
        fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
            // [[1, 2, 0], [0, 3, 4], [5, 0, 6]] v
            Ok(vec![
                v[0] + 2.0 * v[1],
                3.0 * v[1] + 4.0 * v[2],
                5.0 * v[0] + 6.0 * v[2],
            ])
        }
    }
    assert_eq!(
        Skew.to_explicit_matrix().unwrap(),
        vec![
            vec![1.0, 2.0, 0.0],
            vec![0.0, 3.0, 4.0],
            vec![5.0, 0.0, 6.0]
        ]
    );
    struct Failing;
    impl MatrixFreeOperator for Failing {
        fn dimension(&self) -> usize {
            2
        }
        fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
            if v[1] == 1.0 {
                Err(MantraError::Numerical("second column failed".into()))
            } else {
                Ok(v.to_vec())
            }
        }
    }
    assert_eq!(
        message(Failing.to_explicit_matrix()),
        "numerical failure: second column failed"
    );
}
