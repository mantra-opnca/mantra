//! A path of a second-order system `x'' = a(x, x')` by an adaptive Dormand-Prince 5(4) pair
//! (issue #445): the geodesic of a metric given by its acceleration, such as the embedded form
//! `J'J v' = -J' D^2 r[v, v]` of a prediction map's pullback metric, which is the Levi-Civita
//! geodesic of `G = J'J` written without the metric's derivatives ([`crate::integrate_geodesic`]
//! integrates the same path from a metric field, by fixed-step RK4 and differenced Christoffel
//! symbols).
//!
//! The step is chosen by the pair's error estimate alone. A caller's stop test reads every accepted
//! point and may end the path with its own reason; an acceleration that fails at a trial point
//! shrinks the step, and one that still fails at the smallest step ends the path with the failure,
//! keeping the last accepted state. No outcome is an `Err`: only an invalid configuration is.

use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::PathSample;

/// The integration's declared settings; every field is part of the analysis request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecondOrderPathConfig {
    /// The affine time the path is integrated to unless it stops sooner.
    pub max_time: f64,
    /// The first trial step.
    pub initial_step: f64,
    /// Relative tolerance of the error test on every coordinate of `(x, x')`.
    pub relative_tolerance: f64,
    /// Absolute tolerance of the same test.
    pub absolute_tolerance: f64,
    /// Accepted steps after which the path ends with [`SecondOrderTermination::StepLimit`].
    pub max_steps: usize,
    /// A step below this ends the path ([`SecondOrderTermination::StepUnderflow`], or the
    /// acceleration's failure when a failure shrank it).
    pub min_step: f64,
}

impl SecondOrderPathConfig {
    fn validate(&self) -> Result<()> {
        let positive = |value: f64| value.is_finite() && value > 0.0;
        if !positive(self.max_time)
            || !positive(self.initial_step)
            || !positive(self.relative_tolerance)
            || !(self.absolute_tolerance.is_finite() && self.absolute_tolerance >= 0.0)
            || !positive(self.min_step)
            || self.min_step > self.initial_step
            || self.max_steps == 0
        {
            return Err(MantraError::Validation(
                "a second-order path needs a positive finite time, first step, relative \
                 tolerance and smallest step (at most the first), a nonnegative absolute \
                 tolerance and at least one step"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Why a path ended.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SecondOrderTermination {
    /// The path reached `max_time`.
    Completed,
    /// The caller's stop test ended it at an accepted point.
    Stopped { time: f64, reason: String },
    /// The acceleration failed at every trial down to the smallest step.
    AccelerationFailure {
        time: f64,
        coordinates: Vec<f64>,
        message: String,
    },
    /// A trial state was not finite at the smallest step.
    NonFiniteState { time: f64 },
    /// The error test required a step below the smallest.
    StepUnderflow { time: f64, step: f64 },
    /// `max_steps` accepted steps were taken.
    StepLimit { time: f64 },
}

/// The accepted points of a path, its counts and its termination.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecondOrderPath {
    pub achieved_time: f64,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub acceleration_evaluations: usize,
    /// Every accepted point, the start first.
    pub samples: Vec<PathSample>,
    pub termination: SecondOrderTermination,
}

// Dormand and Prince (1980), the 5(4) pair with the fifth-order solution propagated.
const C: [f64; 7] = [0.0, 0.2, 0.3, 0.8, 8.0 / 9.0, 1.0, 1.0];
const A: [[f64; 6]; 7] = [
    [0.0; 6],
    [0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
    [
        19372.0 / 6561.0,
        -25360.0 / 2187.0,
        64448.0 / 6561.0,
        -212.0 / 729.0,
        0.0,
        0.0,
    ],
    [
        9017.0 / 3168.0,
        -355.0 / 33.0,
        46732.0 / 5247.0,
        49.0 / 176.0,
        -5103.0 / 18656.0,
        0.0,
    ],
    [
        35.0 / 384.0,
        0.0,
        500.0 / 1113.0,
        125.0 / 192.0,
        -2187.0 / 6784.0,
        11.0 / 84.0,
    ],
];
const B5: [f64; 7] = [
    35.0 / 384.0,
    0.0,
    500.0 / 1113.0,
    125.0 / 192.0,
    -2187.0 / 6784.0,
    11.0 / 84.0,
    0.0,
];
const B4: [f64; 7] = [
    5179.0 / 57600.0,
    0.0,
    7571.0 / 16695.0,
    393.0 / 640.0,
    -92097.0 / 339200.0,
    187.0 / 2100.0,
    1.0 / 40.0,
];

/// Integrates `x'' = acceleration(x, x')` from `(coordinates, velocity)`. `stop` reads each
/// accepted point (the start included) and returns a reason to end the path there.
pub fn integrate_second_order_path<A, S>(
    coordinates: &[f64],
    velocity: &[f64],
    config: &SecondOrderPathConfig,
    acceleration: &A,
    stop: &mut S,
) -> Result<SecondOrderPath>
where
    A: Fn(&[f64], &[f64]) -> Result<Vec<f64>>,
    S: FnMut(&PathSample) -> Option<String>,
{
    config.validate()?;
    let n = coordinates.len();
    if n == 0 || velocity.len() != n || coordinates.iter().chain(velocity).any(|x| !x.is_finite()) {
        return Err(MantraError::Validation(
            "a second-order path starts from finite coordinates and a velocity of their length"
                .into(),
        ));
    }
    let rhs = |state: &[f64]| -> Result<Vec<f64>> {
        let accel = acceleration(&state[..n], &state[n..])?;
        if accel.len() != n {
            return Err(MantraError::Numerical(format!(
                "the acceleration returned {} components for {n} coordinates",
                accel.len()
            )));
        }
        Ok(state[n..].iter().copied().chain(accel).collect())
    };
    let mut evaluations = 0usize;
    let start = PathSample {
        time: 0.0,
        coordinates: coordinates.to_vec(),
        velocity: velocity.to_vec(),
    };
    let mut path = SecondOrderPath {
        achieved_time: 0.0,
        accepted_steps: 0,
        rejected_steps: 0,
        acceleration_evaluations: 0,
        samples: vec![start.clone()],
        termination: SecondOrderTermination::Completed,
    };
    if let Some(reason) = stop(&start) {
        path.termination = SecondOrderTermination::Stopped { time: 0.0, reason };
        return Ok(path);
    }
    let mut state: Vec<f64> = coordinates.iter().chain(velocity).copied().collect();
    evaluations += 1;
    let mut first = match rhs(&state) {
        Ok(k) => k,
        Err(error) => {
            path.acceleration_evaluations = evaluations;
            path.termination = SecondOrderTermination::AccelerationFailure {
                time: 0.0,
                coordinates: coordinates.to_vec(),
                message: error.to_string(),
            };
            return Ok(path);
        }
    };
    let mut time = 0.0;
    let mut step = config.initial_step;
    loop {
        if time >= config.max_time {
            break;
        }
        if path.accepted_steps >= config.max_steps {
            path.termination = SecondOrderTermination::StepLimit { time };
            break;
        }
        let h = step.min(config.max_time - time);
        // The stages of one trial; a failed stage is reported with the point it failed at.
        let mut stages: Vec<Vec<f64>> = vec![first.clone()];
        let mut failure: Option<(Vec<f64>, String)> = None;
        for (i, row) in A.iter().enumerate().skip(1) {
            let point: Vec<f64> = (0..2 * n)
                .map(|j| state[j] + h * (0..i).map(|s| row[s] * stages[s][j]).sum::<f64>())
                .collect();
            if point.iter().any(|x| !x.is_finite()) {
                failure = Some((point[..n].to_vec(), "non-finite trial state".into()));
                break;
            }
            evaluations += 1;
            match rhs(&point) {
                Ok(k) => stages.push(k),
                Err(error) => {
                    failure = Some((point[..n].to_vec(), error.to_string()));
                    break;
                }
            }
        }
        if let Some((at, message)) = failure {
            path.rejected_steps += 1;
            let shrunk = 0.25 * h;
            if shrunk < config.min_step {
                path.termination = if message == "non-finite trial state" {
                    SecondOrderTermination::NonFiniteState { time: time + h }
                } else {
                    SecondOrderTermination::AccelerationFailure {
                        time: time + h * C[stages.len()],
                        coordinates: at,
                        message,
                    }
                };
                break;
            }
            step = shrunk;
            continue;
        }
        let next: Vec<f64> = (0..2 * n)
            .map(|j| state[j] + h * (0..7).map(|s| B5[s] * stages[s][j]).sum::<f64>())
            .collect();
        let error = (0..2 * n)
            .map(|j| {
                let estimate = h * (0..7).map(|s| (B5[s] - B4[s]) * stages[s][j]).sum::<f64>();
                let scale = config.absolute_tolerance
                    + config.relative_tolerance * state[j].abs().max(next[j].abs());
                (estimate / scale).powi(2)
            })
            .sum::<f64>()
            / (2 * n) as f64;
        let error = error.sqrt();
        let factor = if error == 0.0 {
            5.0
        } else {
            (0.9 * mantra_types::math::powf(error, -0.2)).clamp(0.2, 5.0)
        };
        if !error.is_finite() || error > 1.0 {
            path.rejected_steps += 1;
            let shrunk = h * if error.is_finite() { factor } else { 0.25 };
            if shrunk < config.min_step {
                path.termination = SecondOrderTermination::StepUnderflow { time, step: shrunk };
                break;
            }
            step = shrunk;
            continue;
        }
        time += h;
        state = next;
        first = stages.pop().expect("seven stages");
        path.accepted_steps += 1;
        path.achieved_time = time;
        let sample = PathSample {
            time,
            coordinates: state[..n].to_vec(),
            velocity: state[n..].to_vec(),
        };
        let reason = stop(&sample);
        path.samples.push(sample);
        if let Some(reason) = reason {
            path.termination = SecondOrderTermination::Stopped { time, reason };
            break;
        }
        step = h * factor;
    }
    path.acceleration_evaluations = evaluations;
    Ok(path)
}
