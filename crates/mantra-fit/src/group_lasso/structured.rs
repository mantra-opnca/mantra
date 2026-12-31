//! The group LASSO on an occasion- or group-level plan (issues #368 and #494,
//! `docs/group-lasso.md` section 9): the same proximal Newton solver as a single-level fit's
//! ([`super::solver`]), reading a structured fitter's own problem.
//!
//! The problem supplies the objective, its gradient and the curvature its trust region steps by.
//! A trial is one evaluation of the problem, and the step the solver takes adopts that same
//! evaluation, so a value it accepted is the value of the point it moves to. The convergence test
//! is the proximal condition at the reported point, after the closing two-start comparison.

use std::cell::RefCell;

use mantra_types::{MantraError, Result};

use super::catalog::{meets_the_condition, proximal_condition, GroupLassoRecord, Reached};
use super::fit::{GroupLassoRequest, Layout};
use super::solver::{proximal_newton_traced, ProximalFailure, SmoothEvaluation, SmoothObjective};
use crate::episode::EpisodeStop;
use crate::structured_line_search::StructuredLineSearchProblem;
use crate::trust_region::{TrustRegionOutcome, TrustRegionProblem};
use crate::{FitConfig, FitIteration};

/// A penalized fit's record and the line that says what the estimate is.
pub(crate) struct Penalized {
    record: GroupLassoRecord,
    statement: String,
}

/// The penalized iteration over a fit's episodes: a fit resumed from lower modes continues it.
pub(crate) struct PenalizedRun<'a> {
    request: &'a GroupLassoRequest,
    layout: Layout,
    iterations: usize,
    settled: bool,
    no_step: Option<ProximalFailure>,
    path: Vec<(f64, f64)>,
}

impl<'a> PenalizedRun<'a> {
    /// The request of `config` resolved against the problem's own coordinates, at its start.
    pub(crate) fn of<P: StructuredLineSearchProblem>(
        problem: &P,
        config: &'a FitConfig,
    ) -> Result<Self> {
        let request = config
            .group_lasso
            .as_deref()
            .expect("validate_for requires the request");
        request.check()?;
        Ok(Self {
            request,
            layout: request.layout(&problem.chart_coordinates()?)?,
            iterations: 0,
            settled: false,
            no_step: None,
            path: Vec::new(),
        })
    }

    /// The request's own budget: a penalized fit reads no other.
    pub(crate) fn budget(&self) -> usize {
        self.request.max_iterations
    }

    /// Runs the solver on `problem` from its current point for at most `budget` iterations.
    pub(crate) fn episode<P: StructuredLineSearchProblem>(
        &mut self,
        problem: &mut P,
        budget: usize,
    ) -> Result<TrustRegionOutcome> {
        let start = problem.point().to_vec();
        let stepped = Stepped {
            request: self.request,
            layout: &self.layout,
            at: RefCell::new(At {
                problem,
                trial: None,
                iteration: 0,
            }),
        };
        let (solution, stop) = proximal_newton_traced(
            &stepped,
            &self.layout.units,
            &self.layout.penalty,
            self.request.lambda,
            &start,
            budget,
        )
        .map_err(|failure| {
            MantraError::Numerical(format!("the group LASSO has no fit: {failure}"))
        })?;
        let penalized = solution.value + solution.penalty;
        let At {
            problem, iteration, ..
        } = stepped.at.into_inner();
        // A step whose predicted decrease is below what two evaluations of one point can differ
        // by is no failure to decrease: the iteration ended at the objective's resolution.
        let resolution =
            problem.line_search_noise_floor() + mantra_engine::joint_objective_gap(penalized);
        let at_resolution = matches!(
            &stop.no_step,
            Some(ProximalFailure::NoStep { predicted, .. }) if predicted.abs() <= resolution
        );
        if stop.settled || stop.no_step.is_some() {
            let entry = entry(self.request, &self.layout, problem, iteration);
            problem.record(FitIteration {
                rejection_detail: stop
                    .no_step
                    .as_ref()
                    .map(|failure| crate::result::rejection_detail_text(&failure.to_string())),
                ..entry
            });
        }
        self.iterations += solution.iterations;
        self.settled = stop.settled || at_resolution;
        self.path.extend(stop.path);
        let ended = match &stop.no_step {
            _ if stop.settled => EpisodeStop::Gradient,
            Some(_) if at_resolution => EpisodeStop::NoiseFloor,
            Some(_) => EpisodeStop::NoStep,
            None => EpisodeStop::Budget,
        };
        self.no_step = stop.no_step;
        Ok(TrustRegionOutcome {
            converged: self.settled,
            stopped_at_noise_floor: at_resolution,
            stop: ended,
        })
    }

    /// The record at the problem's reported point, which decides whether the fit converged.
    pub(crate) fn finish<P: TrustRegionProblem>(
        self,
        problem: &P,
        outcome: &mut TrustRegionOutcome,
    ) -> Penalized {
        let penalty = penalty_at(self.request, &self.layout, problem.point());
        let reached = Reached {
            x: problem.point(),
            gradient: problem.gradient(),
            likelihood: problem.objective(),
            penalty,
            iterations: self.iterations,
            settled: self.settled,
            path: &self.path,
        };
        let record = reached.record(
            self.request,
            &self.layout,
            mantra_model::LAPLACE_CONTINUOUS_NAME,
        );
        outcome.converged = outcome.converged
            && meets_the_condition(record.settled, record.kkt_residual, record.components.total);
        let statement = record.statement(self.no_step.as_ref());
        Penalized { record, statement }
    }
}

/// Puts a penalized fit's statement first among a result's diagnostics and gives the result's
/// objective, the likelihood plus the penalty, with the record; any other fit's `objective` is
/// returned as it is.
pub(crate) fn report(
    penalized: Option<Penalized>,
    objective: f64,
    boundary_diagnostics: &mut Vec<String>,
) -> (f64, Option<Box<GroupLassoRecord>>) {
    match penalized {
        Some(Penalized { record, statement }) => {
            boundary_diagnostics.insert(0, statement);
            (record.components.total, Some(Box::new(record)))
        }
        None => (objective, None),
    }
}

fn penalty_at(request: &GroupLassoRequest, layout: &Layout, x: &[f64]) -> f64 {
    let gamma: Vec<f64> = x.iter().zip(&layout.units).map(|(x, u)| x * u).collect();
    layout.penalty.value(request.lambda, &gamma)
}

/// A trace entry at the problem's point: the penalized objective, and the proximal condition's
/// residual where another fit's entry has its gradient norm.
fn entry<P: TrustRegionProblem>(
    request: &GroupLassoRequest,
    layout: &Layout,
    problem: &P,
    iteration: usize,
) -> FitIteration {
    let x = problem.point();
    let (_, residual) = proximal_condition(request, layout, x, problem.gradient());
    FitIteration {
        iteration,
        objective: problem.objective() + penalty_at(request, layout, x),
        gradient_norm: residual,
        step: 0.0,
        ..Default::default()
    }
}

struct At<'p, P: TrustRegionProblem> {
    problem: &'p mut P,
    /// The last trial evaluated: its point, the evaluation, and its value.
    trial: Option<(Vec<f64>, P::Candidate, f64)>,
    iteration: usize,
}

impl<P: TrustRegionProblem> At<'_, P> {
    /// Whether `x` is the point the problem is at. The solver's coordinates are scaled by the
    /// request's units and back, which can move the last bits of the start.
    fn is_here(&self, x: &[f64]) -> bool {
        self.problem
            .point()
            .iter()
            .zip(x)
            .all(|(a, b)| (a - b).abs() <= 4.0 * f64::EPSILON * a.abs().max(b.abs()))
    }

    fn read(&mut self, x: &[f64]) -> std::result::Result<f64, String> {
        if let Some((point, _, value)) = &self.trial {
            if point == x {
                return Ok(*value);
            }
        }
        let candidate = self
            .problem
            .evaluate(x.to_vec())
            .map_err(|error| error.to_string())?;
        let reduction = self
            .problem
            .actual_reduction(&candidate)
            .ok_or("a block the current point holds has no term there")?;
        let value = self.problem.objective() - reduction;
        if !value.is_finite() {
            return Err("the objective is not finite there".into());
        }
        self.trial = Some((x.to_vec(), candidate, value));
        Ok(value)
    }
}

/// A structured fitter's problem as the solver's smooth objective.
struct Stepped<'p, P: TrustRegionProblem> {
    request: &'p GroupLassoRequest,
    layout: &'p Layout,
    at: RefCell<At<'p, P>>,
}

impl<P: TrustRegionProblem> SmoothObjective for Stepped<'_, P> {
    fn evaluate(&self, x: &[f64]) -> std::result::Result<SmoothEvaluation, String> {
        let mut guard = self.at.borrow_mut();
        let at = &mut *guard;
        if !at.is_here(x) {
            at.read(x)?;
            let (point, candidate, _) = at.trial.take().expect("the trial just read");
            let step =
                super::solver::norm(at.problem.point().iter().zip(&point).map(|(a, b)| b - a));
            let before = entry(self.request, self.layout, at.problem, at.iteration);
            // A refused adoption leaves the problem where it was; the solver halves the step.
            at.problem
                .commit(candidate, at.iteration)
                .map_err(|error| error.to_string())?;
            at.problem.record(FitIteration { step, ..before });
            at.iteration += 1;
        }
        let hessian = at
            .problem
            .hessian()
            .to_explicit_matrix()
            .map_err(|error| error.to_string())?;
        Ok(SmoothEvaluation {
            value: at.problem.objective(),
            gradient: at.problem.gradient().to_vec(),
            hessian,
        })
    }

    fn value(&self, x: &[f64]) -> std::result::Result<f64, String> {
        let mut guard = self.at.borrow_mut();
        let at = &mut *guard;
        if at.is_here(x) {
            return Ok(at.problem.objective());
        }
        at.read(x)
    }
}
