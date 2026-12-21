//! Every way the generic path and metric-field routines end, each case written with one boxed
//! acceleration, metric field and stop test, so that every case runs the same monomorphization of
//! `integrate_second_order_path`, `finite_difference_metric_jet`, `exponential_map`, `curvature_at`
//! and `integrate_geodesic` (issue #445's path, issue #324's coverage floors): a closure type per
//! case would split the cases across instantiations that each run only a few of the branches.
//! Each case asserts the termination, the point it names and the values it reports.

use std::cell::Cell;
use std::rc::Rc;

use mantra_manifolds::{
    curvature_at, exponential_map, finite_difference_metric_jet, integrate_geodesic,
    integrate_second_order_path, CholeskyPattern, GeodesicConfig, GeodesicTermination,
    MetricTensor, PathSample, SecondOrderPath, SecondOrderPathConfig, SecondOrderTermination,
};
use mantra_types::{math, MantraError, Result};

type Acceleration = Box<dyn Fn(&[f64], &[f64]) -> Result<Vec<f64>>>;
type Stop = Box<dyn FnMut(&PathSample) -> Option<String>>;
type Field = Box<dyn Fn(&[f64]) -> Result<MetricTensor>>;

fn config(max_time: f64, initial_step: f64, tolerance: f64) -> SecondOrderPathConfig {
    SecondOrderPathConfig {
        max_time,
        initial_step,
        relative_tolerance: tolerance,
        absolute_tolerance: tolerance,
        max_steps: 100_000,
        min_step: 1e-9,
    }
}

fn path(
    coordinates: &[f64],
    velocity: &[f64],
    config: &SecondOrderPathConfig,
    acceleration: Acceleration,
    mut stop: Stop,
) -> Result<SecondOrderPath> {
    integrate_second_order_path(coordinates, velocity, config, &acceleration, &mut stop)
}

fn oscillator() -> Acceleration {
    Box::new(|x: &[f64], _: &[f64]| Ok(vec![-x[0]]))
}

fn never() -> Stop {
    Box::new(|_: &PathSample| None)
}

#[test]
fn an_invalid_configuration_or_start_is_refused() {
    let mut bad = config(1.0, 0.1, 1e-8);
    bad.max_steps = 0;
    assert!(matches!(
        path(&[0.0], &[1.0], &bad, oscillator(), never()),
        Err(MantraError::Validation(_))
    ));
    for (x, v) in [
        (vec![], vec![]),
        (vec![0.0], vec![1.0, 2.0]),
        (vec![f64::NAN], vec![1.0]),
    ] {
        match path(&x, &v, &config(1.0, 0.1, 1e-8), oscillator(), never()) {
            Err(MantraError::Validation(message)) => {
                assert!(message.contains("finite coordinates"), "{message}")
            }
            other => panic!("{x:?}, {v:?}: {other:?}"),
        }
    }
}

#[test]
fn an_oscillator_completes_after_rejecting_a_first_step_too_long_for_its_tolerance() {
    let done = path(
        &[0.0],
        &[1.0],
        &config(2.0, 1.5, 1e-10),
        oscillator(),
        never(),
    )
    .unwrap();
    assert_eq!(done.termination, SecondOrderTermination::Completed);
    assert!(
        done.rejected_steps > 0,
        "the 1.5-long first step fails 1e-10"
    );
    let end = done.samples.last().unwrap();
    assert_eq!(end.time, 2.0);
    assert_eq!(done.achieved_time, 2.0);
    assert!((end.coordinates[0] - math::sin(2.0)).abs() < 1e-8);
    assert!((end.velocity[0] - math::cos(2.0)).abs() < 1e-8);
    assert_eq!(done.samples.len(), done.accepted_steps + 1);
    assert!(done.acceleration_evaluations > 6 * done.accepted_steps);
}

#[test]
fn a_stop_test_ends_the_path_at_its_start_or_at_the_point_it_read() {
    let at_start = path(
        &[0.0],
        &[1.0],
        &config(1.0, 0.1, 1e-8),
        oscillator(),
        Box::new(|sample: &PathSample| (sample.time == 0.0).then(|| "start".to_string())),
    )
    .unwrap();
    assert_eq!(
        at_start.termination,
        SecondOrderTermination::Stopped {
            time: 0.0,
            reason: "start".into()
        }
    );
    assert_eq!(at_start.samples.len(), 1);
    assert_eq!(at_start.acceleration_evaluations, 0);

    let later = path(
        &[0.0],
        &[1.0],
        &config(3.0, 0.1, 1e-8),
        oscillator(),
        Box::new(|sample: &PathSample| {
            (sample.coordinates[0] > 0.5).then(|| format!("x = {}", sample.coordinates[0]))
        }),
    )
    .unwrap();
    let SecondOrderTermination::Stopped { time, reason } = &later.termination else {
        panic!("{:?}", later.termination)
    };
    let last = later.samples.last().unwrap();
    assert_eq!(*time, last.time);
    assert!(last.coordinates[0] > 0.5 && reason.starts_with("x = "));
    assert!(later.samples[later.samples.len() - 2].coordinates[0] <= 0.5);
}

#[test]
fn a_step_budget_ends_the_path_where_it_was_reached() {
    let mut limited = config(10.0, 0.1, 1e-8);
    limited.max_steps = 3;
    let path = path(&[0.0], &[1.0], &limited, oscillator(), never()).unwrap();
    assert_eq!(path.accepted_steps, 3);
    assert_eq!(
        path.termination,
        SecondOrderTermination::StepLimit {
            time: path.achieved_time
        }
    );
    assert!(path.achieved_time > 0.0 && path.achieved_time < 10.0);
}

#[test]
fn an_acceleration_that_fails_or_has_the_wrong_length_at_the_start_ends_the_path_there() {
    let failed = path(
        &[0.25],
        &[1.0],
        &config(1.0, 0.1, 1e-8),
        Box::new(|_: &[f64], _: &[f64]| Err(MantraError::Numerical("no field here".into()))),
        never(),
    )
    .unwrap();
    assert_eq!(
        failed.termination,
        SecondOrderTermination::AccelerationFailure {
            time: 0.0,
            coordinates: vec![0.25],
            message: MantraError::Numerical("no field here".into()).to_string(),
        }
    );
    assert_eq!(failed.acceleration_evaluations, 1);

    let wrong = path(
        &[0.0],
        &[1.0],
        &config(1.0, 0.1, 1e-8),
        Box::new(|_: &[f64], _: &[f64]| Ok(vec![0.0, 0.0])),
        never(),
    )
    .unwrap();
    let SecondOrderTermination::AccelerationFailure { message, .. } = &wrong.termination else {
        panic!("{:?}", wrong.termination)
    };
    assert!(
        message.contains("returned 2 components for 1 coordinates"),
        "{message}"
    );
}

#[test]
fn an_acceleration_that_fails_ahead_shrinks_the_step_then_ends_the_path_at_its_edge() {
    let failed = path(
        &[0.0],
        &[1.0],
        &config(5.0, 1.0, 1e-8),
        Box::new(|x: &[f64], _: &[f64]| {
            if x[0] > 0.5 {
                Err(MantraError::Numerical(format!("outside at {}", x[0])))
            } else {
                Ok(vec![0.0])
            }
        }),
        never(),
    )
    .unwrap();
    // The first trial's stages leave the domain, so the step shrinks and the path advances
    // before a trial at the smallest step still fails.
    assert!(failed.rejected_steps > 1);
    assert!(failed.accepted_steps > 0);
    let SecondOrderTermination::AccelerationFailure {
        time,
        coordinates,
        message,
    } = &failed.termination
    else {
        panic!("{:?}", failed.termination)
    };
    assert!(
        coordinates[0] > 0.5 && message.contains("outside at"),
        "{message}"
    );
    assert!(*time > failed.achieved_time && *time - 0.5 < 1e-6, "{time}");
    assert!(failed.samples.last().unwrap().coordinates[0] <= 0.5);
}

#[test]
fn a_trial_state_that_is_never_finite_ends_the_path_at_the_smallest_step() {
    let path = path(
        &[0.0],
        &[1.0],
        &config(1.0, 0.1, 1e-8),
        Box::new(|_: &[f64], _: &[f64]| Ok(vec![f64::INFINITY])),
        never(),
    )
    .unwrap();
    let SecondOrderTermination::NonFiniteState { time } = path.termination else {
        panic!("{:?}", path.termination)
    };
    assert_eq!(path.accepted_steps, 0);
    assert!(time > 0.0 && time < 1e-8, "{time}");
}

#[test]
fn an_error_estimate_that_overflows_shrinks_the_step_until_it_underflows() {
    // Every stage is finite (a bounded acceleration of size 1e200 that turns with the position),
    // but against an absolute tolerance its error estimate overflows: the step is quartered each
    // time until it is below the smallest.
    let mut tolerance = config(1.0, 0.1, 1e-8);
    tolerance.relative_tolerance = 1e-300;
    let path = path(
        &[0.0],
        &[0.0],
        &tolerance,
        Box::new(|x: &[f64], _: &[f64]| Ok(vec![1e200 * mantra_types::math::cos(x[0])])),
        never(),
    )
    .unwrap();
    let SecondOrderTermination::StepUnderflow { time, step } = path.termination else {
        panic!("{:?}", path.termination)
    };
    assert_eq!(time, 0.0);
    assert!((0.25e-9..1e-9).contains(&step), "{step}");
    assert_eq!(path.accepted_steps, 0);
    assert!(path.rejected_steps >= 13);
}

#[test]
fn an_error_test_needing_a_step_below_the_smallest_ends_the_path() {
    let mut strict = config(2.0, 1.5, 1e-14);
    strict.min_step = 1.0;
    let path = path(&[0.0], &[1.0], &strict, oscillator(), never()).unwrap();
    let SecondOrderTermination::StepUnderflow { time, step } = path.termination else {
        panic!("{:?}", path.termination)
    };
    assert_eq!(time, 0.0);
    assert!((0.2 * 1.5..1.0).contains(&step), "{step}");
}

fn metric(values: Vec<Vec<f64>>) -> Result<MetricTensor> {
    MetricTensor::new(values)
}

/// The metric of the round sphere in (polar, azimuth) coordinates.
fn sphere() -> Field {
    Box::new(|x: &[f64]| {
        let s = math::sin(x[0]);
        metric(vec![vec![1.0, 0.0], vec![0.0, s * s]])
    })
}

fn flat(n: usize) -> Field {
    Box::new(move |_: &[f64]| {
        metric(
            (0..n)
                .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
                .collect(),
        )
    })
}

#[test]
fn a_metric_jet_differences_its_field_and_refuses_an_inconsistent_one() {
    let quadratic: Field = Box::new(|x: &[f64]| metric(vec![vec![1.0 + x[0] * x[0]]]));
    let jet = finite_difference_metric_jet(&[0.75], 1e-3, &quadratic).unwrap();
    assert_eq!(jet.metric.values()[0][0], 1.5625);
    assert!((jet.derivatives[0][0][0] - 1.5).abs() < 1e-12);

    let refusal = |field: Field, step: f64| match finite_difference_metric_jet(&[0.5], step, &field)
    {
        Err(MantraError::Validation(message)) => message,
        other => panic!("{other:?}"),
    };
    assert!(refusal(flat(1), 0.0).contains("must be finite and positive"));
    assert!(refusal(flat(2), 1e-3).contains("does not match coordinates"));
    let changing: Field = Box::new(|x: &[f64]| {
        if x[0] == 0.5 {
            metric(vec![vec![1.0]])
        } else {
            metric(vec![vec![1.0, 0.0], vec![0.0, 1.0]])
        }
    });
    assert!(refusal(changing, 1e-3).contains("changed dimension under perturbation"));
    let failing: Field = Box::new(|x: &[f64]| {
        if x[0] == 0.5 {
            metric(vec![vec![1.0]])
        } else {
            Err(MantraError::Numerical("off the chart".into()))
        }
    });
    assert!(matches!(
        finite_difference_metric_jet(&[0.5], 1e-3, &failing),
        Err(MantraError::Numerical(_))
    ));
}

#[test]
fn the_exponential_map_follows_a_flat_line_and_refuses_what_it_cannot_integrate() {
    let line = exponential_map(
        &[1.0, -2.0],
        &[0.5, 3.0],
        GeodesicConfig::default(),
        flat(2),
    )
    .unwrap();
    assert!((line.coordinates[0] - 1.5).abs() < 1e-12);
    assert!((line.coordinates[1] - 1.0).abs() < 1e-12);
    assert_eq!(line.velocity, vec![0.5, 3.0]);
    assert_eq!(line.integration_steps, 16);

    let validation = |result: Result<_>| match result {
        Err(MantraError::Validation(message)) => message,
        other => panic!("{other:?}"),
    };
    assert!(validation(exponential_map(
        &[0.0],
        &[1.0, 1.0],
        GeodesicConfig::default(),
        flat(1)
    ))
    .contains("dimension mismatch"));
    let none = GeodesicConfig {
        integration_steps: 0,
        ..GeodesicConfig::default()
    };
    assert!(validation(exponential_map(&[0.0], &[1.0], none, flat(1))).contains("invalid geodesic"));
    match exponential_map(&[0.0], &[f64::MAX], GeodesicConfig::default(), flat(1)) {
        Err(MantraError::Numerical(message)) => {
            assert!(message.contains("non-finite"), "{message}")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn curvature_is_read_from_the_field_and_a_bad_step_is_refused() {
    let at = curvature_at(&[1.0, 0.3], 1e-4, &sphere()).unwrap();
    assert!((at.scalar - 2.0).abs() < 1e-4, "{}", at.scalar);
    assert!(at.antisymmetry_residual < 1e-8);
    assert_eq!(at.coordinate_steps, vec![1e-4, 1e-4]);
    assert!(
        curvature_at(&[0.0, 0.0], 1e-4, &flat(2))
            .unwrap()
            .scalar
            .abs()
            < 1e-12
    );
    match curvature_at(&[1.0, 0.3], f64::NAN, &sphere()) {
        Err(MantraError::Validation(message)) => {
            assert!(message.contains("curvature derivative step"), "{message}")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_geodesic_path_ends_on_every_failure_with_its_last_valid_state() {
    let line = integrate_geodesic(&[0.0], &[1.0], 1.0, 4, 1e-4, 3, &flat(1)).unwrap();
    assert_eq!(line.termination, GeodesicTermination::Completed);
    assert_eq!(line.steps_completed, 4);
    assert!((line.endpoint[0] - 1.0).abs() < 1e-12);
    // Every other grid point and the end, at most three samples.
    assert_eq!(line.samples.len(), 3);
    assert_eq!(line.min_metric_eigenvalue, 1.0);

    assert!(matches!(
        integrate_geodesic(&[0.0], &[1.0], 1.0, 0, 1e-4, 3, &flat(1)),
        Err(MantraError::Validation(_))
    ));

    // A field that fails beyond 0.6 fails inside the third step's stages: the path keeps the
    // second step's state.
    let bounded: Field = Box::new(|x: &[f64]| {
        if x[0] > 0.6 {
            Err(MantraError::Numerical("beyond".into()))
        } else {
            metric(vec![vec![1.0]])
        }
    });
    let stopped = integrate_geodesic(&[0.0], &[1.0], 1.0, 4, 1e-4, 5, &bounded).unwrap();
    let GeodesicTermination::MetricFailure {
        time, coordinates, ..
    } = &stopped.termination
    else {
        panic!("{:?}", stopped.termination)
    };
    assert_eq!(*time, 0.75);
    assert!((coordinates[0] - 0.5).abs() < 1e-12);
    assert_eq!(stopped.steps_completed, 2);

    // One evaluation at the start, then per step four connections of three evaluations each and
    // the accepted point's: the fourteenth evaluation is the first accepted point's.
    let calls = Rc::new(Cell::new(0usize));
    let counted = calls.clone();
    let fails_once: Field = Box::new(move |_: &[f64]| {
        counted.set(counted.get() + 1);
        if counted.get() == 14 {
            Err(MantraError::Numerical("at the grid point".into()))
        } else {
            metric(vec![vec![1.0]])
        }
    });
    let stopped = integrate_geodesic(&[0.0], &[1.0], 1.0, 4, 1e-4, 5, &fails_once).unwrap();
    let GeodesicTermination::MetricFailure {
        time, coordinates, ..
    } = &stopped.termination
    else {
        panic!("{:?}", stopped.termination)
    };
    assert_eq!(*time, 0.25);
    assert!((coordinates[0] - 0.25).abs() < 1e-12);
    assert_eq!(stopped.steps_completed, 0);
    assert_eq!(calls.get(), 14);

    let escaping = integrate_geodesic(&[0.0], &[f64::MAX], 1.0, 1, 1e-4, 2, &flat(1)).unwrap();
    assert_eq!(
        escaping.termination,
        GeodesicTermination::NonFiniteState { time: 1.0 }
    );
    assert_eq!(escaping.endpoint, vec![0.0]);
}

#[test]
fn a_pattern_refuses_factor_jets_at_the_wrong_number_of_coordinates() {
    let pattern = CholeskyPattern::dense(2);
    assert_eq!(pattern.coordinate_count(), 3);
    match pattern.factor_jets(&[0.0, 0.0], false) {
        Err(MantraError::Validation(message)) => {
            assert!(message.contains("coordinate count mismatch"), "{message}")
        }
        other => panic!("{other:?}"),
    }
    let jets = pattern.factor_jets(&[0.0, 0.5, 0.0], true).unwrap();
    assert_eq!(jets.lower[1][0], 0.5);
}
