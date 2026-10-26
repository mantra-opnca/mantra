//! Analytic surfaces with known minima for the population search studies (issue #306), shared by
//! `global_start_oracle` and `global_start_study`, each of which uses part of it.
#![allow(dead_code)]

use mantra_fit::global_search::{
    Evaluation, FailureReason, Outcome, SearchObjective, SearchSpace, Work,
};
use mantra_types::math;

/// Himmelblau's four minima, all of value zero.
pub const HIMMELBLAU_MINIMA: [[f64; 2]; 4] = [
    [3.0, 2.0],
    [-2.805118, 3.131312],
    [-3.779310, -3.283186],
    [3.584428, -1.848126],
];

#[derive(Clone, Copy, Debug)]
pub enum Surface {
    Himmelblau,
    /// Rastrigin in `n` dimensions, rotated by Givens rotations of 0.5 rad over consecutive
    /// coordinate pairs and shifted, so that a coordinate-wise search pays for the rotation. Its
    /// global minimum (value zero) is the shift.
    RotatedRastrigin(usize),
    /// Himmelblau with no value where `x > 1`.
    HimmelblauHalfFailing,
    /// No value anywhere except the strip `x < -4.5`.
    MostlyFailing,
    /// Himmelblau with no value where `x > -1`.
    RightFailing,
}

impl Surface {
    pub fn name(self) -> String {
        match self {
            Self::Himmelblau => "himmelblau".into(),
            Self::RotatedRastrigin(n) => format!("rotated_rastrigin_{n}"),
            Self::HimmelblauHalfFailing => "himmelblau_half_failing".into(),
            Self::MostlyFailing => "mostly_failing".into(),
            Self::RightFailing => "right_failing".into(),
        }
    }

    pub fn dimension(self) -> usize {
        match self {
            Self::RotatedRastrigin(n) => n,
            _ => 2,
        }
    }

    /// The Rastrigin shift: the global minimum.
    pub fn rastrigin_minimum(n: usize) -> Vec<f64> {
        (0..n).map(|j| 0.7 - 0.25 * j as f64).collect()
    }

    pub fn value(self, x: &[f64]) -> Option<f64> {
        match self {
            Self::HimmelblauHalfFailing if x[0] > 1.0 => return None,
            Self::MostlyFailing if x[0] >= -4.5 => return None,
            Self::RightFailing if x[0] > -1.0 => return None,
            _ => {}
        }
        Some(match self {
            Self::RotatedRastrigin(n) => {
                let shift = Self::rastrigin_minimum(n);
                let mut y: Vec<f64> = x.iter().zip(&shift).map(|(a, b)| a - b).collect();
                let (c, s) = (math::cos(0.5), math::sin(0.5));
                for j in 0..n.saturating_sub(1) {
                    let (a, b) = (y[j], y[j + 1]);
                    y[j] = c * a - s * b;
                    y[j + 1] = s * a + c * b;
                }
                10.0 * n as f64
                    + y.iter()
                        .map(|v| v * v - 10.0 * math::cos(2.0 * std::f64::consts::PI * v))
                        .sum::<f64>()
            }
            _ => (x[0] * x[0] + x[1] - 11.0).powi(2) + (x[0] + x[1] * x[1] - 7.0).powi(2),
        })
    }

    /// The box `[-5, 5]^n` with coordinates `x0, x1, ...`, started at the origin.
    pub fn space(self) -> SearchSpace {
        let n = self.dimension();
        SearchSpace::analytic(
            (0..n).map(|j| format!("x{j}")).collect(),
            vec![-5.0; n],
            vec![5.0; n],
            vec![0.0; n],
        )
    }
}

impl SearchObjective for Surface {
    fn evaluate(&self, x: &[f64]) -> Evaluation {
        let work = Work {
            evaluated: true,
            subject_evaluations: 1,
            mode_iterations: 0,
        };
        match self.value(x) {
            Some(value) => Evaluation {
                outcome: Outcome::Finite { value },
                work,
            },
            None => Evaluation {
                outcome: Outcome::Failed {
                    reason: FailureReason::EvaluationError,
                    detail: "no value here".into(),
                    unconverged_blocks: Vec::new(),
                },
                work,
            },
        }
    }

    fn name(&self) -> String {
        Surface::name(*self)
    }
}
