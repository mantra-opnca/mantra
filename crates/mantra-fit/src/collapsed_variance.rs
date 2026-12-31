//! Whether a structured fit's line search, or its penalized iteration, stopped at a variance it
//! had carried to zero that the objective does not want there (issue #494).
//!
//! A variance is stepped on its logarithm. As it goes to zero the objective stops depending on
//! that coordinate, so its gradient vanishes whether or not zero is the variance's estimate, and
//! a gradient test passes: `fisher` and `rbfgs` ended "converged" 0.94 nats above `rtr`'s
//! interior optimum on the occasion cohort of `validation/structured_optimizers`.
//!
//! The question is put to the objective itself. Each logged coordinate a line search has carried
//! at least [`FAR_BELOW_START`] chart units below where the fit started is raised, alone, to a few
//! values between the two, and the objective is evaluated there. Where none is resolvably lower
//! the variance stays at zero and nothing changes, to the bit. Where one is, the point is no
//! optimum: the fit takes the lowest and its optimizer goes on from it with the budget left, at
//! most [`REOPENINGS`] times, and is then reported as not converged. How far a coordinate moved
//! only selects what is asked; the objective gives the answer. `rtr` is not asked: it steps in the
//! model Hessian and keeps its own stops. The group LASSO is asked, although it steps in the same
//! Hessian: it has no trust region, and one long proximal Newton step carried an occasion's log
//! variance to -18. No penalty reads a variance, so what raising one takes off the likelihood it
//! takes off the penalized objective too.

use crate::chart_units::ChartUnit;
use crate::structured_line_search::StructuredLineSearchProblem;
use crate::structured_two_start::StructuredTwoStart;
use mantra_types::Result;

/// How far below its start, in units of its logarithm, a coordinate is before it is asked about.
const FAR_BELOW_START: f64 = 3.0;

/// Where a coordinate is raised to: this many units of its logarithm below its start.
const RAISED_TO: [f64; 5] = [0.0, 1.0, 2.0, 3.0, 5.0];

/// How many times a fit goes on from a raised variance before it is reported as not converged.
const REOPENINGS: usize = 3;

/// One variance raised from where the line search left it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Reopening {
    /// The coordinate, as the plan's chart names it.
    pub(crate) coordinate: String,
    pub(crate) from: f64,
    pub(crate) to: f64,
}

/// What a fit found of its collapsed variances.
#[derive(Debug)]
pub(crate) struct Reopenings {
    /// The iteration asked, as a message names it, and how the message ends.
    iteration: &'static str,
    remedy: &'static str,
    taken: Vec<Reopening>,
    /// Why the fit is not converged, where it could not go on from a raised variance.
    unresolved: Option<String>,
}

impl Reopenings {
    pub(crate) fn of_a_line_search() -> Self {
        Self {
            iteration: "line search",
            remedy: ". rtr fits this plan's structure in the model Hessian (issue #494)",
            taken: Vec::new(),
            unresolved: None,
        }
    }

    pub(crate) fn of_a_penalized_fit() -> Self {
        Self {
            iteration: "proximal Newton iteration",
            remedy: " (issue #494)",
            ..Self::of_a_line_search()
        }
    }

    /// The fit's boundary lines.
    pub(crate) fn lines(self) -> Vec<String> {
        let mut lines: Vec<String> = self
            .taken
            .iter()
            .map(|r| {
                format!(
                    "collapsed_variance_reopened: the {} had carried {} to where its \
                     log chart is flat and its gradient test passed there, but the objective is \
                     lower with it raised ({:.6} to {:.6}), so the fit went on from there (issue \
                     #494)",
                    self.iteration, r.coordinate, r.from, r.to
                )
            })
            .collect();
        lines.extend(self.unresolved);
        lines
    }
}

/// Runs `episode` on `problem` with `budget` iterations and, while it converges at a collapsed
/// variance whose raising lowers the objective, goes on from the raised point. `start` is the
/// point the fit started from.
pub(crate) fn run_reopening<P: StructuredLineSearchProblem + StructuredTwoStart>(
    problem: &mut P,
    start: &[f64],
    budget: usize,
    found: &mut Reopenings,
    mut episode: impl FnMut(&mut P, usize) -> Result<crate::trust_region::TrustRegionOutcome>,
) -> Result<crate::trust_region::TrustRegionOutcome> {
    let first = problem.iterations_recorded();
    let mut left = budget;
    loop {
        let mut outcome = episode(problem, left)?;
        if !outcome.converged {
            return Ok(outcome);
        }
        let Some((candidate, reopening)) = raised(problem, start)? else {
            return Ok(outcome);
        };
        let recorded = problem.iterations_recorded();
        left = budget.saturating_sub(recorded - first);
        let coordinate = reopening.coordinate.clone();
        let (from, to) = (reopening.from, reopening.to);
        let adopted = problem.commit(candidate, recorded).is_ok();
        if adopted {
            found.taken.push(reopening);
        }
        if !adopted || left == 0 || found.taken.len() > REOPENINGS {
            outcome.converged = false;
            outcome.stopped_at_noise_floor = false;
            found.unresolved = Some(format!(
                "collapsed_variance: the gradient test passed with {coordinate} carried to where \
                 its log chart is flat, but the objective is lower with it raised ({from:.6} to \
                 {to:.6}), so that point is no optimum; {}, and the fit is not converged{}",
                if !adopted {
                    "the derivatives could not be computed at the raised point"
                } else if left == 0 {
                    "no iteration was left to go on from the raised point"
                } else {
                    "the optimizer carried it back each time it went on from the raised point"
                },
                found.remedy
            ));
            return Ok(outcome);
        }
        problem.set_iteration_offset(recorded);
    }
}

/// The lowest point reached by raising one collapsed coordinate, where the objective resolves it
/// from the current one. A raised point that cannot be evaluated is no answer and is passed over.
fn raised<P: StructuredLineSearchProblem>(
    problem: &mut P,
    start: &[f64],
) -> Result<Option<(P::Candidate, Reopening)>> {
    let units = problem.chart_units()?;
    let point = problem.point().to_vec();
    let objective = problem.objective();
    let resolution =
        mantra_engine::joint_objective_gap(objective).max(problem.line_search_noise_floor());
    let mut best: Option<(P::Candidate, usize, f64)> = None;
    for index in problem.fixed_effect_count()..point.len() {
        if units.get(index) != Some(&ChartUnit::ONE)
            || start[index] - point[index] < FAR_BELOW_START
        {
            continue;
        }
        for below in RAISED_TO {
            let value = start[index] - below;
            if value - point[index] < 1.0 {
                continue;
            }
            let mut trial = point.clone();
            trial[index] = value;
            let Ok(candidate) = problem.evaluate(trial) else {
                continue;
            };
            let Some(reduction) = problem.actual_reduction(&candidate) else {
                continue;
            };
            if reduction > resolution && best.as_ref().is_none_or(|(_, _, r)| reduction > *r) {
                best = Some((candidate, index, reduction));
            }
        }
    }
    Ok(best.map(|(candidate, index, reduction)| {
        let reopening = Reopening {
            coordinate: problem.coordinate_name(index),
            from: objective,
            to: objective - reduction,
        };
        (candidate, reopening)
    }))
}
