//! The catalog's line-search optimizers on a caller's own objective (issue #329).
//!
//! An objective that is not a population likelihood (`mantra-qsp`'s weighted residual cost, for
//! one) supplies its value, gradient, model Hessian and metric through
//! [`crate::rtr_core::ManifoldObjective`], as it does for `rtr_core`'s trust region. This module
//! runs it through the same line-search core the structured fitters use
//! (`structured_line_search::run_structured_line_search`): the same directions (`euclidean`,
//! `fisher`, `natural-gradient`, `bfgs`, `lbfgs`, `rbfgs`), the same Armijo search, the same
//! quasi-Newton states and the same stops. Nothing of the step logic is written again here, and
//! `rtr` is not touched: an objective is minimized by `rtr_core::minimize_on_manifold` or by this,
//! as its caller declares.
//!
//! The coordinates are the objective's own natural coordinates (an unconstrained `Real` chart).
//! A trial is decided on the objective's value-only evaluation where it has one
//! ([`crate::rtr_core::ManifoldObjective::trial_value`]), its decrease measured against the
//! current point's value from the same kind of evaluation; only an accepted trial is evaluated in
//! full, for the gradient, metric and Hessian the next direction reads. `fisher`,
//! `natural-gradient` and `rbfgs` read the objective's metric and refuse one that supplies none;
//! the other three read none. With every coordinate a fixed effect, `natural-gradient` steps
//! along the metric's own natural gradient, as `fisher` does.

use crate::chart_units::ChartUnit;
use crate::rtr::DenseHessianAction;
use crate::rtr_core::ManifoldObjective;
use crate::structured_line_search::{
    is_structured_line_search, needs_expected_metric, run_structured_line_search,
    StructuredLineSearchProblem,
};
use crate::trust_region::{identity_metric, TrustRegionProblem};
use crate::{FitConfig, FitIteration, OptimizerKind};
use mantra_engine::prior_whitened_curvature::BlockCurvature;
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::cholesky;
use mantra_types::{MantraError, Result};

/// Why a line search on a caller's objective stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectiveLineSearchStop {
    /// The gradient met `gradient_tolerance`, or the caller's declared predicted-decrease test
    /// held.
    GradientTolerance,
    /// An accepted step no longer moved the objective, with the gradient inside the plateau bound.
    ObjectivePlateau,
    /// The search accepted no step that the objective could tell from its own error.
    NoiseFloor,
    /// The search accepted no step, with the gradient outside the plateau bound.
    NoStep,
    /// A point was accepted but its derivatives could not be computed there; the search ended at
    /// the point before it.
    StoppedAtAcceptedPoint,
    /// The iteration budget ran out.
    MaxIterations,
}

/// The point a line search ended at, with its record.
#[derive(Debug, Clone)]
pub struct ObjectiveLineSearchResult {
    /// The objective's natural coordinates at the end.
    pub natural: Vec<f64>,
    /// The objective there, from the evaluation trials are decided on.
    pub value: f64,
    pub converged: bool,
    pub stop: ObjectiveLineSearchStop,
    /// `sqrt(g' G^-1 g)` at the end, under the objective's metric (the identity where it supplies
    /// none): the norm the declared predicted-decrease test reads, whatever the optimizer.
    pub metric_gradient_norm: f64,
    pub iterations: Vec<FitIteration>,
}

/// A trial point the objective could evaluate, with its value.
struct Candidate {
    point: Vec<f64>,
    value: f64,
}

struct ObjectiveProblem<'o> {
    objective: &'o mut dyn ManifoldObjective,
    /// Whether the optimizer reads the metric: such an objective must supply one.
    reads_metric: bool,
    point: Vec<f64>,
    value: f64,
    gradient: Vec<f64>,
    metric: Vec<Vec<f64>>,
    metric_factor: Vec<Vec<f64>>,
    hessian: Vec<Vec<f64>>,
    /// `g' G^-1 g / 2` below this is converged (the caller's declared test).
    predicted_decrease_tolerance: Option<f64>,
    trace: Vec<FitIteration>,
}

/// The derivatives of a full evaluation at `point`, or why there are none.
struct Derivatives {
    gradient: Vec<f64>,
    metric: Vec<Vec<f64>>,
    metric_factor: Vec<Vec<f64>>,
    hessian: Vec<Vec<f64>>,
    value: f64,
}

impl<'o> ObjectiveProblem<'o> {
    fn derivatives(&mut self, point: &[f64]) -> Result<Derivatives> {
        let at = self.objective.evaluate(point)?;
        let note = || at.note.clone().unwrap_or_else(|| "no reason given".into());
        let value = match at.value {
            Some(value) if at.feasible && value.is_finite() => value,
            _ => {
                return Err(MantraError::Numerical(format!(
                    "the objective could not be evaluated at the point: {}",
                    note()
                )))
            }
        };
        if at.gradient.len() != point.len() || at.gradient.iter().any(|g| !g.is_finite()) {
            return Err(MantraError::Numerical(format!(
                "the objective's gradient is not defined at the point: {}",
                note()
            )));
        }
        let metric =
            match at.metric {
                Some(metric) => metric,
                None if self.reads_metric => return Err(MantraError::Validation(
                    "this line-search optimizer reads the objective's metric, and the objective \
                     supplies none"
                        .into(),
                )),
                None => identity_metric(point.len()),
            };
        let metric_factor = cholesky(&metric).map_err(|_| {
            MantraError::Numerical(
                "the objective's metric is not numerically positive definite at the point".into(),
            )
        })?;
        let hessian = at.hessian.unwrap_or_else(|| metric.clone());
        Ok(Derivatives {
            gradient: at.gradient,
            metric,
            metric_factor,
            hessian,
            value,
        })
    }

    /// The value trials are compared on: the value-only evaluation where the objective has one.
    fn trial_value(&mut self, point: &[f64], full: f64) -> Result<f64> {
        match self.objective.trial_value(point) {
            Some(value) => value,
            None => Ok(full),
        }
    }

    fn adopt(&mut self, point: Vec<f64>, value: f64, derivatives: Derivatives) {
        self.point = point;
        self.value = value;
        self.gradient = derivatives.gradient;
        self.metric = derivatives.metric;
        self.metric_factor = derivatives.metric_factor;
        self.hessian = derivatives.hessian;
    }

    /// `sqrt(g' G^-1 g)` at the current point.
    fn metric_gradient_norm(&self) -> Result<f64> {
        let natural = mantra_engine::solve_cholesky(&self.metric_factor, &self.gradient)?;
        Ok(self
            .gradient
            .iter()
            .zip(&natural)
            .map(|(g, n)| g * n)
            .sum::<f64>()
            .max(0.0)
            .sqrt())
    }
}

impl TrustRegionProblem for ObjectiveProblem<'_> {
    type Candidate = Candidate;

    fn point(&self) -> &[f64] {
        &self.point
    }
    fn objective(&self) -> f64 {
        self.value
    }
    fn gradient(&self) -> &[f64] {
        &self.gradient
    }
    fn metric(&self) -> &[Vec<f64>] {
        &self.metric
    }
    fn metric_factor(&self) -> &[Vec<f64>] {
        &self.metric_factor
    }
    fn hessian(&self) -> Box<dyn MatrixFreeOperator + '_> {
        Box::new(DenseHessianAction {
            h_euc: &self.hessian,
        })
    }
    fn evaluate(&mut self, candidate_point: Vec<f64>) -> Result<Candidate> {
        let value = match self.objective.trial_value(&candidate_point) {
            Some(value) => value?,
            None => {
                let at = self.objective.evaluate(&candidate_point)?;
                match at.value {
                    Some(value) if at.feasible => value,
                    _ => {
                        return Err(MantraError::Numerical(format!(
                            "the objective could not be evaluated at the trial: {}",
                            at.note.unwrap_or_else(|| "no reason given".into())
                        )))
                    }
                }
            }
        };
        if !value.is_finite() {
            return Err(MantraError::Numerical(
                "the objective is not finite at the trial".into(),
            ));
        }
        Ok(Candidate {
            point: candidate_point,
            value,
        })
    }
    fn actual_reduction(&self, candidate: &Candidate) -> Option<f64> {
        Some(self.value - candidate.value)
    }
    fn commit(&mut self, candidate: Candidate, _iteration: usize) -> Result<()> {
        // An error leaves the problem at the point it had: nothing is adopted before the full
        // evaluation succeeds.
        let derivatives = self.derivatives(&candidate.point)?;
        self.adopt(candidate.point, candidate.value, derivatives);
        Ok(())
    }
    fn record(&mut self, entry: FitIteration) {
        self.trace.push(entry);
    }
    fn block_curvatures(&self) -> Vec<BlockCurvature> {
        Vec::new()
    }
}

impl StructuredLineSearchProblem for ObjectiveProblem<'_> {
    fn line_search_noise_floor(&self) -> f64 {
        0.0
    }
    fn fixed_effect_count(&self) -> usize {
        self.point.len()
    }
    fn chart_units(&self) -> Result<Vec<ChartUnit>> {
        Ok(vec![ChartUnit::ONE; self.point.len()])
    }
    fn meets_declared_stop(&self) -> Result<bool> {
        Ok(match self.predicted_decrease_tolerance {
            Some(tolerance) => 0.5 * self.metric_gradient_norm()?.powi(2) < tolerance,
            None => false,
        })
    }
}

/// Whether `optimizer` is one of the line-search optimizers [`minimize_by_line_search`] runs.
pub fn is_line_search_optimizer(optimizer: OptimizerKind) -> bool {
    is_structured_line_search(optimizer)
}

/// Minimizes `objective` from `start` by the line-search optimizer `optimizer` (`euclidean`,
/// `fisher`, `natural-gradient`, `bfgs`, `lbfgs` or `rbfgs`; any other is refused by name) under
/// `config`'s budget, tolerances and line-search policy. Where `predicted_decrease_tolerance` is
/// given, the search is also converged where `g' G^-1 g / 2` under the objective's metric falls
/// below it, the test `rtr_core` reads as its metric gradient norm at `sqrt(2 t)`.
pub fn minimize_by_line_search(
    objective: &mut dyn ManifoldObjective,
    start: &[f64],
    optimizer: OptimizerKind,
    config: &FitConfig,
    predicted_decrease_tolerance: Option<f64>,
) -> Result<ObjectiveLineSearchResult> {
    if !is_structured_line_search(optimizer) {
        return Err(MantraError::Unsupported(format!(
            "a caller's objective is minimized by a line-search optimizer (euclidean, fisher, \
             natural-gradient, bfgs, lbfgs, rbfgs) or by rtr's own trust region; {} is neither",
            optimizer.name()
        )));
    }
    let mut problem = ObjectiveProblem {
        objective,
        reads_metric: needs_expected_metric(optimizer),
        point: start.to_vec(),
        value: f64::NAN,
        gradient: Vec::new(),
        metric: Vec::new(),
        metric_factor: Vec::new(),
        hessian: Vec::new(),
        predicted_decrease_tolerance,
        trace: Vec::new(),
    };
    let derivatives = problem.derivatives(start)?;
    let value = problem.trial_value(start, derivatives.value)?;
    problem.adopt(start.to_vec(), value, derivatives);
    let outcome = run_structured_line_search(&mut problem, config, optimizer)?;
    use crate::episode::EpisodeStop;
    let stop = match outcome.stop {
        EpisodeStop::Gradient => ObjectiveLineSearchStop::GradientTolerance,
        EpisodeStop::Plateau => ObjectiveLineSearchStop::ObjectivePlateau,
        EpisodeStop::NoiseFloor => ObjectiveLineSearchStop::NoiseFloor,
        EpisodeStop::NoStep => ObjectiveLineSearchStop::NoStep,
        EpisodeStop::StoppedAtAcceptedPoint => ObjectiveLineSearchStop::StoppedAtAcceptedPoint,
        EpisodeStop::Budget => ObjectiveLineSearchStop::MaxIterations,
        other @ (EpisodeStop::ConditionalHessianStop
        | EpisodeStop::RadiusCollapsed
        | EpisodeStop::FixedPoint
        | EpisodeStop::SupportChanged) => {
            return Err(MantraError::Numerical(format!(
                "the line search on a caller's objective ended on `{}`, which it cannot reach",
                other.name()
            )))
        }
    };
    Ok(ObjectiveLineSearchResult {
        metric_gradient_norm: problem.metric_gradient_norm()?,
        natural: problem.point,
        value: problem.value,
        converged: outcome.converged,
        stop,
        iterations: problem.trace,
    })
}
