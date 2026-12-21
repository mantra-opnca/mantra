//! The adaptive second-order path (issue #445): a closed-form oscillator, the embedded geodesic of a
//! sum of exponentials against the Levi-Civita geodesic of the same pullback metric integrated by
//! `integrate_geodesic` from the metric field, and each way a path ends.

use mantra_manifolds::{
    integrate_geodesic, integrate_second_order_path, MetricTensor, SecondOrderPathConfig,
    SecondOrderTermination,
};
use mantra_types::{math, MantraError, Result};
use nalgebra::{DMatrix, DVector};

fn config(max_time: f64, tolerance: f64) -> SecondOrderPathConfig {
    SecondOrderPathConfig {
        max_time,
        initial_step: 1e-2,
        relative_tolerance: tolerance,
        absolute_tolerance: tolerance,
        max_steps: 100_000,
        min_step: 1e-12,
    }
}

#[test]
fn an_oscillator_follows_its_closed_form() {
    let path = integrate_second_order_path(
        &[0.0],
        &[1.0],
        &config(3.0, 1e-11),
        &|x: &[f64], _: &[f64]| Ok(vec![-x[0]]),
        &mut |_| None,
    )
    .unwrap();
    assert_eq!(path.termination, SecondOrderTermination::Completed);
    let end = path.samples.last().unwrap();
    assert_eq!(end.time, 3.0);
    assert!((end.coordinates[0] - mantra_types::math::sin(3.0)).abs() < 1e-9);
    assert!((end.velocity[0] - mantra_types::math::cos(3.0)).abs() < 1e-9);
    // The error test chose the steps: a tighter tolerance takes more of them.
    let looser = integrate_second_order_path(
        &[0.0],
        &[1.0],
        &config(3.0, 1e-6),
        &|x: &[f64], _: &[f64]| Ok(vec![-x[0]]),
        &mut |_| None,
    )
    .unwrap();
    assert!(looser.accepted_steps < path.accepted_steps);
}

const TIMES: [f64; 4] = [0.5, 1.0, 2.0, 4.0];

/// `r_i(c) = exp(-e^{c_1} t_i) + exp(-e^{c_2} t_i)`: the Jacobian and the directional second
/// derivative `D^2 r[v, v]` in closed form.
fn jacobian_and_curvature(c: &[f64], v: &[f64]) -> (DMatrix<f64>, DVector<f64>) {
    let mut jacobian = DMatrix::zeros(TIMES.len(), 2);
    let mut second = DVector::zeros(TIMES.len());
    for (i, t) in TIMES.iter().enumerate() {
        for a in 0..2 {
            let k = math::exp(c[a]);
            let decay = math::exp(-k * t);
            jacobian[(i, a)] = -k * t * decay;
            second[i] += v[a] * v[a] * (-k * t + k * k * t * t) * decay;
        }
    }
    (jacobian, second)
}

#[test]
fn the_embedded_geodesic_is_the_levi_civita_geodesic_of_the_pullback_metric() {
    let start = [math::ln(0.3), math::ln(1.5)];
    let (jacobian, _) = jacobian_and_curvature(&start, &[0.0, 0.0]);
    let metric = jacobian.transpose() * &jacobian;
    let direction = [1.0, -0.5];
    let speed = (DVector::from_row_slice(&direction).transpose()
        * &metric
        * DVector::from_row_slice(&direction))[(0, 0)]
        .sqrt();
    let velocity = [direction[0] / speed, direction[1] / speed];
    let embedded = |c: &[f64], v: &[f64]| -> Result<Vec<f64>> {
        let (jacobian, second) = jacobian_and_curvature(c, v);
        let normal = jacobian.transpose() * &jacobian;
        let rhs = -(jacobian.transpose() * second);
        let solved = normal
            .lu()
            .solve(&rhs)
            .ok_or_else(|| MantraError::Numerical("singular".into()))?;
        Ok(solved.iter().copied().collect())
    };
    // The geodesic meets the coincident-rate boundary near t = 0.270; compare short of it.
    let time = 0.15;
    let path = integrate_second_order_path(
        &start,
        &velocity,
        &config(time, 1e-11),
        &embedded,
        &mut |_| None,
    )
    .unwrap();
    assert_eq!(path.termination, SecondOrderTermination::Completed);
    let metric_at = |c: &[f64]| -> Result<MetricTensor> {
        let (jacobian, _) = jacobian_and_curvature(c, &[0.0, 0.0]);
        let g = jacobian.transpose() * &jacobian;
        MetricTensor::new(vec![vec![g[(0, 0)], g[(0, 1)]], vec![g[(1, 0)], g[(1, 1)]]])
    };
    let levi_civita =
        integrate_geodesic(&start, &velocity, time, 2000, 1e-5, 2, &metric_at).unwrap();
    let end = path.samples.last().unwrap();
    for a in 0..2 {
        assert!(
            (end.coordinates[a] - levi_civita.endpoint[a]).abs() < 1e-6,
            "coordinate {a}: {} against {}",
            end.coordinates[a],
            levi_civita.endpoint[a]
        );
        assert!((end.velocity[a] - levi_civita.endpoint_velocity[a]).abs() < 1e-5);
    }
    // A geodesic keeps its metric speed.
    let g = metric_at(&end.coordinates).unwrap();
    let speed2: f64 = (0..2)
        .map(|i| {
            (0..2)
                .map(|j| g.values()[i][j] * end.velocity[i] * end.velocity[j])
                .sum::<f64>()
        })
        .sum();
    assert!((speed2 - 1.0).abs() < 1e-8, "{speed2}");
}

#[test]
fn a_stop_test_ends_the_path_at_the_point_it_read() {
    let path = integrate_second_order_path(
        &[0.0],
        &[1.0],
        &config(10.0, 1e-9),
        &|_: &[f64], _: &[f64]| Ok(vec![0.0]),
        &mut |sample| (sample.coordinates[0] > 2.0).then(|| "past two".to_string()),
    )
    .unwrap();
    let end = path.samples.last().unwrap();
    assert!(end.coordinates[0] > 2.0);
    assert_eq!(
        path.termination,
        SecondOrderTermination::Stopped {
            time: end.time,
            reason: "past two".into()
        }
    );
}

#[test]
fn an_acceleration_that_fails_ahead_shrinks_the_step_then_ends_the_path() {
    let path = integrate_second_order_path(
        &[0.0],
        &[1.0],
        &config(10.0, 1e-9),
        &|x: &[f64], _: &[f64]| {
            if x[0] > 1.0 {
                Err(MantraError::Numerical("past the edge".into()))
            } else {
                Ok(vec![0.0])
            }
        },
        &mut |_| None,
    )
    .unwrap();
    match &path.termination {
        SecondOrderTermination::AccelerationFailure {
            coordinates,
            message,
            ..
        } => {
            assert!(message.contains("past the edge"));
            assert!(coordinates[0] > 1.0 && coordinates[0] < 1.0 + 1e-9);
        }
        other => panic!("{other:?}"),
    }
    // The last accepted state is kept and is on the near side of the failure.
    let end = path.samples.last().unwrap();
    assert!(end.coordinates[0] <= 1.0 && end.coordinates[0] > 1.0 - 1e-9);
    assert!(path.rejected_steps > 0);
}

#[test]
fn a_step_budget_and_an_invalid_configuration_are_named() {
    let mut limited = config(10.0, 1e-9);
    limited.max_steps = 3;
    let path = integrate_second_order_path(
        &[0.0],
        &[1.0],
        &limited,
        &|x: &[f64], _: &[f64]| Ok(vec![-x[0]]),
        &mut |_| None,
    )
    .unwrap();
    assert!(matches!(
        path.termination,
        SecondOrderTermination::StepLimit { .. }
    ));
    assert_eq!(path.accepted_steps, 3);
    let mut invalid = config(1.0, 1e-9);
    invalid.min_step = 1.0;
    let refused = integrate_second_order_path(
        &[0.0],
        &[1.0],
        &invalid,
        &|x: &[f64], _: &[f64]| Ok(vec![-x[0]]),
        &mut |_| None,
    )
    .expect_err("refused");
    assert!(refused.to_string().contains("smallest step"));
}

fn oscillator(x: &[f64], _: &[f64]) -> Result<Vec<f64>> {
    Ok(vec![-x[0]])
}

#[test]
fn a_start_that_is_empty_mismatched_or_not_finite_is_refused() {
    let settings = config(1.0, 1e-9);
    for (coordinates, velocity) in [
        (vec![], vec![]),
        (vec![0.0, 1.0], vec![1.0]),
        (vec![f64::NAN], vec![1.0]),
        (vec![0.0], vec![f64::INFINITY]),
    ] {
        let refused = integrate_second_order_path(
            &coordinates,
            &velocity,
            &settings,
            &oscillator,
            &mut |_| None,
        )
        .expect_err("refused");
        assert!(
            refused
                .to_string()
                .contains("finite coordinates and a velocity of their length"),
            "{refused}"
        );
    }
}

#[test]
fn a_stop_test_may_end_the_path_at_its_start() {
    let path = integrate_second_order_path(
        &[0.5],
        &[1.0],
        &config(1.0, 1e-9),
        &oscillator,
        &mut |sample| (sample.time == 0.0).then(|| "at the start".to_string()),
    )
    .unwrap();
    assert_eq!(
        path.termination,
        SecondOrderTermination::Stopped {
            time: 0.0,
            reason: "at the start".into()
        }
    );
    assert_eq!(path.samples.len(), 1);
    assert_eq!(path.samples[0].coordinates, vec![0.5]);
    assert_eq!(path.acceleration_evaluations, 0);
    assert_eq!(path.accepted_steps, 0);
}

#[test]
fn an_acceleration_of_the_wrong_length_fails_the_path_at_its_start() {
    let path = integrate_second_order_path(
        &[0.25],
        &[1.0],
        &config(1.0, 1e-9),
        &|_: &[f64], _: &[f64]| Ok(vec![0.0, 0.0]),
        &mut |_| None,
    )
    .unwrap();
    assert_eq!(
        path.termination,
        SecondOrderTermination::AccelerationFailure {
            time: 0.0,
            coordinates: vec![0.25],
            message: "numerical failure: the acceleration returned 2 components for 1 coordinates"
                .into(),
        }
    );
    assert_eq!(path.acceleration_evaluations, 1);
    assert_eq!(path.samples.len(), 1);
    assert_eq!(path.accepted_steps, 0);
}

#[test]
fn a_trial_state_that_is_never_finite_ends_the_path_at_the_smallest_step() {
    let settings = config(1.0, 1e-9);
    let path = integrate_second_order_path(
        &[0.0],
        &[1.0],
        &settings,
        &|_: &[f64], _: &[f64]| Ok(vec![f64::INFINITY]),
        &mut |_| None,
    )
    .unwrap();
    // Each failed trial quarters the step; the last trial is the first whose quarter falls below
    // the smallest step.
    let mut step = settings.initial_step;
    let mut rejected = 1;
    while 0.25 * step >= settings.min_step {
        step *= 0.25;
        rejected += 1;
    }
    assert_eq!(
        path.termination,
        SecondOrderTermination::NonFiniteState { time: step }
    );
    assert_eq!(path.rejected_steps, rejected);
    assert_eq!(path.accepted_steps, 0);
    assert_eq!(path.samples.len(), 1);
    // Only the start's acceleration was evaluated: every trial failed before its first stage.
    assert_eq!(path.acceleration_evaluations, 1);
}

#[test]
fn an_error_test_that_needs_a_step_below_the_smallest_ends_the_path() {
    let mut settings = config(1.0, 1e-12);
    settings.min_step = settings.initial_step;
    // A stiff oscillator: the first trial's error estimate is far above one, so the step would
    // shrink by the smallest factor, 0.2, below the smallest step.
    let path = integrate_second_order_path(
        &[1.0],
        &[0.0],
        &settings,
        &|x: &[f64], _: &[f64]| Ok(vec![-1e6 * x[0]]),
        &mut |_| None,
    )
    .unwrap();
    assert_eq!(
        path.termination,
        SecondOrderTermination::StepUnderflow {
            time: 0.0,
            step: settings.initial_step * 0.2
        }
    );
    assert_eq!(path.rejected_steps, 1);
    assert_eq!(path.accepted_steps, 0);
    assert_eq!(path.acceleration_evaluations, 7);
}

#[test]
fn a_zero_error_estimate_grows_the_step_by_the_largest_factor() {
    let path = integrate_second_order_path(
        &[1.0],
        &[0.0],
        &config(10.0, 1e-9),
        &|_: &[f64], _: &[f64]| Ok(vec![0.0]),
        &mut |_| None,
    )
    .unwrap();
    assert_eq!(path.termination, SecondOrderTermination::Completed);
    // Steps 0.01, 0.05, 0.25, 1.25, 6.25, then the remainder to t = 10.
    let times: Vec<f64> = path.samples.iter().map(|sample| sample.time).collect();
    let expected = [0.0, 0.01, 0.06, 0.31, 1.56, 7.81, 10.0];
    assert_eq!(times.len(), expected.len());
    for (time, expected) in times.iter().zip(expected) {
        assert!((time - expected).abs() < 1e-12, "{time} against {expected}");
    }
    assert!(path
        .samples
        .iter()
        .all(|sample| sample.coordinates == vec![1.0] && sample.velocity == vec![0.0]));
    assert_eq!(path.rejected_steps, 0);
}
