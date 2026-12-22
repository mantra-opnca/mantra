//! One subject's posterior at fixed shared parameters (issue #55): a descent of its own term of
//! the bound on the iteration's draws. Subjects share nothing, so the searches run side by side
//! and each is the same bits at any thread count.

use super::objective::{SubjectTerm, VariationalObjective};
use super::{PosteriorFamily, PosteriorOptimizer};
use crate::bfgs::QuasiNewton;
use mantra_information::subject_gradient::SubjectPoint;
use mantra_types::Result;

/// A step is halved at most this many times.
const HALVINGS: usize = 25;
/// The longest natural-gradient step tried, in the posterior's own Fisher norm (standard
/// deviations of its mean): a posterior must be able to follow the shared parameters it is a
/// function of, and a rich subject's is a small fraction of the prior's width.
pub(super) const MAXIMUM_NATURAL_STEP: f64 = 5.0;
/// The sufficient-decrease constant of every search of the stage.
pub(super) const ARMIJO: f64 = 1e-4;
/// The curvature pairs a limited-memory state keeps.
pub(super) const HISTORY: usize = 20;

/// Where a subject's search ended.
#[derive(Debug, Clone)]
pub(super) struct PosteriorPoint {
    pub parameters: Vec<f64>,
    pub term: SubjectTerm,
    pub evaluations: usize,
    /// Trial points that could not be evaluated: each shortened its step.
    pub failed_trials: usize,
}

/// The squared norm of a posterior gradient the stops read: the Fisher norm where the family has
/// one, the Euclidean norm of its parameters otherwise.
pub(super) fn squared_norm(family: PosteriorFamily, k: usize, p: &[f64], gradient: &[f64]) -> f64 {
    if family.has_natural_gradient() {
        family.natural_direction(k, p, gradient).1
    } else {
        gradient.iter().map(|g| g * g).sum()
    }
}

/// How far a decrease below the value's own rounding is still taken for one.
pub(super) fn slack(value: f64) -> f64 {
    1e-13 * value.abs().max(1.0)
}

/// Records a curvature pair, unless it holds none: the shared update blends a pair with `s . y`
/// under `1e-8` into the identity, which near an optimum replaces the curvature learned by one the
/// objective does not have.
pub(super) fn remember(memory: &mut QuasiNewton, s: Vec<f64>, y: Vec<f64>) {
    if s.iter().zip(&y).map(|(s, y)| s * y).sum::<f64>() > 1e-8 {
        memory.update(s, y);
    }
}

/// Subject `i`'s posterior after at most `steps` accepted steps from `start`.
pub(super) fn search(
    objective: &VariationalObjective<'_>,
    at: &SubjectPoint<'_>,
    i: usize,
    start: &[f64],
    optimizer: PosteriorOptimizer,
    steps: usize,
    tolerance: f64,
) -> Result<PosteriorPoint> {
    let (family, k) = (objective.family, objective.k);
    // The steps read the posterior's gradient alone; the population's is taken once, at the end.
    let latent_only = steps > 0 && at.has_latent_pass();
    let term = |p: &[f64]| {
        if latent_only {
            objective.posterior_term(at, i, p)
        } else {
            objective.subject_term(at, i, p)
        }
    };
    let mut found = PosteriorPoint {
        parameters: start.to_vec(),
        term: term(start)?,
        evaluations: 1,
        failed_trials: 0,
    };
    let mut memory = QuasiNewton::new(start.len(), Some(HISTORY));
    for _ in 0..steps {
        let gradient = found.term.posterior_gradient.clone();
        let (direction, slope, mut size) = match optimizer {
            PosteriorOptimizer::NaturalGradient => {
                let (direction, square) = family.natural_direction(k, &found.parameters, &gradient);
                (
                    direction,
                    -square,
                    (MAXIMUM_NATURAL_STEP / square.sqrt()).min(1.0),
                )
            }
            PosteriorOptimizer::Lbfgs => {
                let (direction, slope) = memory.direction(&gradient);
                (direction, slope, 1.0)
            }
        };
        if squared_norm(family, k, &found.parameters, &gradient).sqrt() <= tolerance {
            break;
        }
        let value = found.term.value();
        let mut accepted = false;
        for _ in 0..HALVINGS {
            let trial = match optimizer {
                PosteriorOptimizer::NaturalGradient => {
                    family.retract(k, &found.parameters, &direction, size)
                }
                PosteriorOptimizer::Lbfgs => found
                    .parameters
                    .iter()
                    .zip(&direction)
                    .map(|(p, d)| p + size * d)
                    .collect(),
            };
            found.evaluations += 1;
            match term(&trial) {
                Ok(term) if term.value() <= value + ARMIJO * size * slope + slack(value) => {
                    if optimizer == PosteriorOptimizer::Lbfgs {
                        remember(
                            &mut memory,
                            trial
                                .iter()
                                .zip(&found.parameters)
                                .map(|(a, b)| a - b)
                                .collect(),
                            term.posterior_gradient
                                .iter()
                                .zip(&gradient)
                                .map(|(a, b)| a - b)
                                .collect(),
                        );
                    }
                    found.parameters = trial;
                    found.term = term;
                    accepted = true;
                    break;
                }
                Ok(_) => {}
                Err(_) => found.failed_trials += 1,
            }
            size *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    if latent_only {
        found.term = objective.subject_term(at, i, &found.parameters)?;
        found.evaluations += 1;
    }
    Ok(found)
}
