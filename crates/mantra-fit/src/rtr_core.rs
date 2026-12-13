//! An objective-generic Riemannian trust-region core (issue #66 stage 4).
//!
//! `rtr::fit_rtr_with_hessian_action` is the population fitter: its outer loop is welded to the
//! Laplace objective, its mode caches and its Fisher metric, and stays untouched. This module is the
//! same trust-region algorithm — the Steihaug-Toint tCG, the agreement ratio, the radius rule with
//! its bounded resets and the objective-plateau rule are *the shared functions of `rtr.rs`*, not
//! copies — stated over any objective supplied on a [`ProductManifold`].
//!
//! # Coordinates
//!
//! The iterate lives in the manifold's unconstrained chart coordinates `z` (log for a positive
//! factor, logit for a bounded one, the identity for a real one); a retraction is the chart's own
//! `from_coordinates`, so every iterate is feasible for the declared domain by construction. The
//! objective is stated in natural coordinates `x` and supplies its value, natural gradient, a
//! natural-coordinate Hessian *model* and a natural-coordinate metric; the core pulls them back:
//!
//! * `g_z = J^T g_x`,
//! * `H_z = J^T H_x J + sum_i g_i d2x_i/dz2`, the second term being the chart's exact curvature
//!   (zero for a real factor, `x` for a log-positive one, `(u-l) s (1-s) (1-2s)` for a bounded one,
//!   both diagonal; a dense `K x K` block per time for the ordered-simplex additive-log-ratio
//!   chart, from `OrderedSimplexPoint::second_coordinate_derivatives`),
//! * `G_z = J^T G_x J + ridge I`.
//!
//! Only `Real`, `LogPositive`, `Bounded` and `OrderedSimplex` factors have a chart whose curvature
//! term is implemented exactly; every other factor is an explicit `Unsupported`.
//!
//! # Feasibility
//!
//! A hard constraint is a trial-step acceptance condition: an infeasible or not-evaluable trial is
//! rejected and the radius shrinks (`rho = None`), never converted into an undocumented penalty. The
//! start point must be feasible.

#![allow(clippy::needless_range_loop)]

use crate::rtr::{
    cauchy_point_fallback, curvature_disagreement_ratio, rtr_plateau_converged,
    steihaug_toint_tcg_with, update_trust_region_radius,
};
use crate::FitConfig;
use mantra_information::MatrixFreeOperator;
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint, ProductPointFactor};
use mantra_model::cholesky;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What an objective returns at one natural-coordinate point.
#[derive(Debug, Clone)]
pub struct ObjectiveEvaluation {
    /// The objective (to minimize). `None` when it cannot be evaluated (a failed candidate).
    pub value: Option<f64>,
    /// Every hard constraint holds. A trial that is not feasible is rejected.
    pub feasible: bool,
    /// `d value / d x` (natural coordinates). Empty when not differentiable.
    pub gradient: Vec<f64>,
    /// A natural-coordinate Hessian model `d2 value / d x d x`; `None` uses the metric.
    pub hessian: Option<Vec<Vec<f64>>>,
    /// The natural-coordinate metric `G_x`; `None` is the identity.
    pub metric: Option<Vec<Vec<f64>>>,
    /// Why the gradient is missing or the point is infeasible, for the trace.
    pub note: Option<String>,
}

pub trait ManifoldObjective {
    /// Evaluates at natural coordinates `x` (the concatenation of the factors' natural values).
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation>;

    /// The value alone at a trial point, for an objective whose value costs less than
    /// [`Self::evaluate`] (a solve without sensitivities). The trial is accepted or refused on
    /// it, and only an accepted trial is evaluated in full; an `Err` refuses the trial as a failed
    /// full evaluation does. `None` (the default) evaluates every trial in full.
    fn trial_value(&mut self, _natural: &[f64]) -> Option<Result<f64>> {
        None
    }

    /// A Hessian model of the objective in the chart coordinates at `point` (the chart's curvature
    /// included), used in place of the pulled-back natural Hessian of [`Self::evaluate`]. Asked
    /// once per iteration, at the accepted point only. `None` (the default) keeps the pull-back.
    fn chart_hessian(
        &mut self,
        _manifold: &ProductManifold,
        _point: &ProductPoint,
    ) -> Result<Option<Vec<Vec<f64>>>> {
        Ok(None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RtrCoreConfig {
    pub max_iterations: usize,
    /// Convergence of the metric gradient norm `sqrt(g_z^T G_z^-1 g_z)`.
    pub gradient_tolerance: f64,
    pub objective_tolerance: f64,
    pub initial_radius: f64,
    pub minimum_radius: f64,
    pub maximum_radius: f64,
    /// Added to `J^T G_x J` so the metric stays positive definite where `J` degenerates.
    pub metric_ridge: f64,
    pub cg_tolerance: f64,
    /// Which metric the trust region and the preconditioner use.
    pub metric_frame: MetricFrame,
}

/// The frame the trust-region metric is stated in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MetricFrame {
    /// `G_z = I`: the Euclidean metric of the chart coordinates (the explicit comparator).
    Chart,
    /// `G_z = J^T G_x J + ridge I`: the objective's natural-coordinate metric pulled back.
    Natural,
}

impl Default for RtrCoreConfig {
    fn default() -> Self {
        Self {
            max_iterations: 60,
            gradient_tolerance: 1e-8,
            objective_tolerance: 1e-12,
            initial_radius: 1.0,
            minimum_radius: 1e-12,
            maximum_radius: 1e3,
            metric_ridge: 1e-10,
            cg_tolerance: 1e-10,
            metric_frame: MetricFrame::Natural,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RtrCoreIteration {
    pub iteration: usize,
    pub value: f64,
    pub gradient_norm: f64,
    pub radius: f64,
    pub step_norm: f64,
    /// Actual over predicted reduction of the trial; `None` when the trial was infeasible or not
    /// evaluable.
    pub rho: Option<f64>,
    pub accepted: bool,
    pub hit_boundary: bool,
    /// `tcg`, or `cauchy` when the curvature-disagreement guard replaced the Newton model.
    pub subproblem: String,
    pub note: Option<String>,
    /// The natural coordinates of the trial point this iteration evaluated (accepted or not).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trial_natural: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RtrCoreReason {
    GradientTolerance,
    ObjectivePlateau,
    /// The radius collapsed with no accepted step: at a constraint-limited point or a genuine stall.
    RadiusCollapsed,
    MaxIterations,
    /// The gradient is not defined at the iterate (a nonsmooth criterion): never smoothed.
    NotDifferentiable,
    /// The start point is infeasible or not evaluable; nothing was run.
    InfeasibleStart,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActiveBound {
    /// Index into the natural-coordinate vector.
    pub coordinate: usize,
    pub bound: String,
    pub value: f64,
    /// `d value / d x`: positive at a lower bound (the objective would rise moving inward)…
    pub gradient: f64,
}

#[derive(Debug, Clone)]
pub struct RtrCoreResult {
    pub natural: Vec<f64>,
    pub value: f64,
    pub gradient_norm: f64,
    pub converged: bool,
    pub reason: RtrCoreReason,
    pub iterations: Vec<RtrCoreIteration>,
    pub evaluations: usize,
    /// Natural-gradient KKT status at each bound of the domain.
    pub active_bounds: Vec<ActiveBound>,
    pub detail: Option<String>,
}

struct Pulled {
    value: f64,
    grad_z: Vec<f64>,
    hessian_z: Vec<Vec<f64>>,
    metric_z: Vec<Vec<f64>>,
    lower: Vec<Vec<f64>>,
}

fn supported_charts(manifold: &ProductManifold) -> Result<()> {
    for factor in &manifold.factors {
        if !matches!(
            factor,
            ManifoldFactor::Real { .. }
                | ManifoldFactor::LogPositive { .. }
                | ManifoldFactor::Bounded { .. }
                | ManifoldFactor::OrderedSimplex { .. }
                | ManifoldFactor::ProbabilitySimplex { .. }
                | ManifoldFactor::WindowedSequence { .. }
        ) {
            return Err(MantraError::Unsupported(format!(
                "the objective-generic RTR core supports real, log-positive, bounded, \
ordered-simplex, probability-simplex and windowed-sequence factors (exact chart curvature); \
{factor:?} is not implemented"
            )));
        }
    }
    Ok(())
}

/// Adds the chart-curvature term `sum_i g_i d2 x_i / dz_j dz_l` of the natural-space gradient
/// `g` to `hessian_z`. Real, log-positive and bounded charts are diagonal; the ordered-simplex
/// (additive-log-ratio) chart contributes a dense `K x K` block from its exact second
/// coordinate derivatives.
fn add_chart_curvature(
    manifold: &ProductManifold,
    point: &ProductPoint,
    natural: &[f64],
    gradient: &[f64],
    hessian_z: &mut [Vec<f64>],
) -> Result<()> {
    // A factor's natural values and its chart coordinates can differ in number (a probability
    // simplex has one natural value more), so the two are tracked apart.
    let (mut at, mut column) = (0, 0);
    // `sum_i g_i d2 x_i / dz_j dz_l` over one factor's block of `count` coordinates.
    fn dense(
        hessian_z: &mut [Vec<f64>],
        gradient: &[f64],
        second: &[Vec<Vec<f64>>],
        at: usize,
        column: usize,
        count: usize,
    ) {
        for (row, block) in second.iter().enumerate() {
            let g = gradient[at + row];
            for j in 0..count {
                for l in 0..count {
                    hessian_z[column + j][column + l] += g * block[j][l];
                }
            }
        }
    }
    for (factor, point_factor) in manifold.factors.iter().zip(&point.factors) {
        match (factor, point_factor) {
            (ManifoldFactor::Real { dimension }, _) => {
                at += dimension;
                column += dimension;
            }
            (ManifoldFactor::LogPositive { dimension }, _) => {
                for j in 0..*dimension {
                    hessian_z[column + j][column + j] += gradient[at + j] * natural[at + j];
                }
                at += dimension;
                column += dimension;
            }
            (ManifoldFactor::Bounded { bounds }, _) => {
                for (k, (l, u)) in bounds.iter().enumerate() {
                    let s = (natural[at + k] - l) / (u - l);
                    let curvature = (u - l) * s * (1.0 - s) * (1.0 - 2.0 * s);
                    hessian_z[column + k][column + k] += gradient[at + k] * curvature;
                }
                at += bounds.len();
                column += bounds.len();
            }
            (
                ManifoldFactor::OrderedSimplex { count, .. },
                ProductPointFactor::OrderedSimplex(pt),
            ) => {
                dense(
                    hessian_z,
                    gradient,
                    &pt.second_coordinate_derivatives()?,
                    at,
                    column,
                    *count,
                );
                at += count;
                column += count;
            }
            (
                ManifoldFactor::ProbabilitySimplex { count },
                ProductPointFactor::ProbabilitySimplex(pt),
            ) => {
                dense(
                    hessian_z,
                    gradient,
                    &pt.second_coordinate_derivatives()?,
                    at,
                    column,
                    count - 1,
                );
                at += count;
                column += count - 1;
            }
            (
                ManifoldFactor::WindowedSequence { spec },
                ProductPointFactor::WindowedSequence(pt),
            ) => {
                dense(
                    hessian_z,
                    gradient,
                    &pt.second_coordinate_derivatives()?,
                    at,
                    column,
                    spec.count(),
                );
                at += spec.count();
                column += spec.count();
            }
            _ => {
                return Err(MantraError::Unsupported(
                    "unsupported factor in the RTR core curvature pull-back".into(),
                ))
            }
        }
    }
    Ok(())
}

/// Whether each chart coordinate of `manifold` is in units of one (a log, a logit, a simplex or
/// an ordered-times coordinate, a logged Cholesky diagonal) or in the units of the quantity it
/// charts (the identity chart of a real number, a strict-lower Cholesky entry, whose row scale
/// this search is not given).
fn unit_free_coordinates(manifold: &ProductManifold) -> Vec<bool> {
    let mut unit_free = Vec::new();
    for factor in &manifold.factors {
        match factor {
            ManifoldFactor::Real { dimension } => unit_free.extend(vec![false; *dimension]),
            ManifoldFactor::SpdCholesky { dimension } => {
                for i in 0..*dimension {
                    unit_free.extend((0..=i).map(|j| i == j));
                }
            }
            ManifoldFactor::LogPositive { .. }
            | ManifoldFactor::Bounded { .. }
            | ManifoldFactor::OrderedSimplex { .. }
            | ManifoldFactor::ProbabilitySimplex { .. }
            | ManifoldFactor::WindowedSequence { .. } => {
                unit_free.extend(vec![true; factor.coordinate_dimension()])
            }
        }
    }
    unit_free
}

fn pull_back(
    manifold: &ProductManifold,
    point: &ProductPoint,
    evaluation: &ObjectiveEvaluation,
    config: &RtrCoreConfig,
) -> Result<Pulled> {
    let (natural, jacobian) = point.natural_and_coordinate_jacobian(manifold)?;
    let n = natural.len();
    let d = manifold.total_coordinate_dimension();
    if evaluation.gradient.len() != n {
        return Err(MantraError::Numerical(
            "the objective has no gradient at this point".into(),
        ));
    }
    let mut grad_z = vec![0.0; d];
    for j in 0..d {
        for i in 0..n {
            grad_z[j] += jacobian[i][j] * evaluation.gradient[i];
        }
    }
    let identity = |n: usize| -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| (0..n).map(|j| f64::from(i == j)).collect())
            .collect()
    };
    let g_x = evaluation.metric.clone().unwrap_or_else(|| identity(n));
    let h_x = evaluation.hessian.clone().unwrap_or_else(|| g_x.clone());
    let sandwich = |m: &[Vec<f64>]| -> Vec<Vec<f64>> {
        let mut mj = vec![vec![0.0; d]; n];
        for i in 0..n {
            for j in 0..d {
                for k in 0..n {
                    mj[i][j] += m[i][k] * jacobian[k][j];
                }
            }
        }
        let mut out = vec![vec![0.0; d]; d];
        for a in 0..d {
            for b in 0..d {
                for i in 0..n {
                    out[a][b] += jacobian[i][a] * mj[i][b];
                }
            }
        }
        out
    };
    let mut hessian_z = sandwich(&h_x);
    add_chart_curvature(
        manifold,
        point,
        &natural,
        &evaluation.gradient,
        &mut hessian_z,
    )?;
    let mut metric_z = match config.metric_frame {
        MetricFrame::Natural => sandwich(&g_x),
        MetricFrame::Chart => identity(d),
    };
    // The ridge in each coordinate's own chart unit (issue #278). A logged, logit or simplex
    // coordinate is in units of one, and there the ridge is the number itself: it is what lets a
    // search that runs into a domain bound stop, where the pulled-back metric and gradient both
    // vanish with the chart's Jacobian and their ratio does not. A coordinate on the identity
    // chart is in the units of its quantity, which no constant is comparable with: its ridge is
    // that fraction of its own metric entry, where the absolute number was nothing beside a
    // metric in small units and everything beside one in large ones.
    for (j, unit_free) in unit_free_coordinates(manifold).into_iter().enumerate() {
        metric_z[j][j] += if unit_free {
            config.metric_ridge
        } else {
            config.metric_ridge * metric_z[j][j].abs()
        };
    }
    let lower = cholesky(&metric_z)?;
    Ok(Pulled {
        value: evaluation.value.unwrap_or(f64::NAN),
        grad_z,
        hessian_z,
        metric_z,
        lower,
    })
}

struct DenseOperator<'a>(&'a [Vec<f64>]);

impl MatrixFreeOperator for DenseOperator<'_> {
    fn dimension(&self) -> usize {
        self.0.len()
    }
    fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
        Ok(self
            .0
            .iter()
            .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
            .collect())
    }
}

fn inner(g: &[Vec<f64>], a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..a.len() {
        let mut gb = 0.0;
        for j in 0..b.len() {
            gb += g[i][j] * b[j];
        }
        sum += a[i] * gb;
    }
    sum
}

fn solve_lower(lower: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
    // Solves L L^T x = rhs.
    let n = rhs.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = rhs[i];
        for k in 0..i {
            s -= lower[i][k] * y[k];
        }
        y[i] = s / lower[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in i + 1..n {
            s -= lower[k][i] * x[k];
        }
        x[i] = s / lower[i][i];
    }
    x
}

/// Natural-gradient KKT status at the domain bounds of `point`.
fn active_bounds(
    manifold: &ProductManifold,
    natural: &[f64],
    gradient: &[f64],
) -> Vec<ActiveBound> {
    let mut out = Vec::new();
    let mut offset = 0;
    for factor in &manifold.factors {
        match factor {
            ManifoldFactor::Bounded { bounds } => {
                for (k, (l, u)) in bounds.iter().enumerate() {
                    let i = offset + k;
                    let tolerance = 1e-6 * (u - l);
                    if natural[i] - l <= tolerance && gradient.get(i).is_some_and(|g| *g > 0.0) {
                        out.push(ActiveBound {
                            coordinate: i,
                            bound: "lower".into(),
                            value: *l,
                            gradient: gradient[i],
                        });
                    }
                    if u - natural[i] <= tolerance && gradient.get(i).is_some_and(|g| *g < 0.0) {
                        out.push(ActiveBound {
                            coordinate: i,
                            bound: "upper".into(),
                            value: *u,
                            gradient: gradient[i],
                        });
                    }
                }
                offset += bounds.len();
            }
            other => offset += other.natural_dimension(),
        }
    }
    out
}

/// The Riemannian step's length in the metric and the decrease its quadratic model predicts.
fn riemannian_model(
    metric_inner: &dyn Fn(&[f64], &[f64]) -> f64,
    operator: &DenseOperator<'_>,
    grad_z: &[f64],
    step: &[f64],
) -> Result<(f64, f64)> {
    let step_norm = metric_inner(step, step).max(0.0).sqrt();
    let hs = operator.apply(step)?;
    let predicted = -(grad_z.iter().zip(step).map(|(g, s)| g * s).sum::<f64>()
        + 0.5 * step.iter().zip(&hs).map(|(s, h)| s * h).sum::<f64>());
    Ok((step_norm, predicted))
}

fn natural_of(manifold: &ProductManifold, point: &ProductPoint) -> Result<Vec<f64>> {
    Ok(point.natural_and_coordinate_jacobian(manifold)?.0)
}

/// Which step the core takes (issue #413).
#[derive(Debug, Clone, Copy)]
pub enum CoreStep<'a> {
    /// The Riemannian trust region: the truncated conjugate-gradient solve in the metric.
    Riemannian,
    /// The conventional (Coleman-Li) trust region over a declared box of the chart coordinates
    /// (`crate::conventional_trust_region`), with fides's acceptance and radius rules.
    Conventional(&'a crate::StepGeometry),
}

/// Minimizes `objective` over `manifold` from `start` by Riemannian trust region in chart
/// coordinates.
pub fn minimize_on_manifold(
    manifold: &ProductManifold,
    objective: &mut dyn ManifoldObjective,
    start: &ProductPoint,
    config: &RtrCoreConfig,
) -> Result<RtrCoreResult> {
    minimize_on_manifold_with(manifold, objective, start, config, CoreStep::Riemannian)
}

/// Minimizes `objective` over `manifold` from `start` by the trust region `step` names, in chart
/// coordinates. Under [`CoreStep::Riemannian`] this is [`minimize_on_manifold`]. Under
/// [`CoreStep::Conventional`] the step, its acceptance and its radius are the conventional trust
/// region's, its gradient test reads the metric gradient norm under the box's scaling
/// (`scaled_metric_gradient_norm`), and the start must lie strictly inside the box; evaluation,
/// screening, the plateau test and the trace are shared.
pub fn minimize_on_manifold_with(
    manifold: &ProductManifold,
    objective: &mut dyn ManifoldObjective,
    start: &ProductPoint,
    config: &RtrCoreConfig,
    core_step: CoreStep<'_>,
) -> Result<RtrCoreResult> {
    supported_charts(manifold)?;
    if let CoreStep::Conventional(geometry) = core_step {
        let z = start.coordinates()?;
        if z.len() != geometry.unit.len() {
            return Err(MantraError::Validation(format!(
                "conventional trust region: the box has {} coordinates and the chart {}",
                geometry.unit.len(),
                z.len()
            )));
        }
        if !geometry.strictly_contains(&z) {
            return Err(MantraError::Validation(
                "conventional trust region: start_outside_box: the start is not strictly inside \
                 the declared box; a start is never clipped"
                    .into(),
            ));
        }
    }
    let fit_config = FitConfig {
        max_iterations: config.max_iterations,
        gradient_tolerance: config.gradient_tolerance,
        objective_tolerance: config.objective_tolerance,
        // `RtrCoreConfig` is its own API (it declares its radius bounds itself) and does not take
        // a `FitConfig`: it runs the historical stopping rules (issue #263).
        stopping: crate::StoppingPolicy::default(),
        ..FitConfig::default()
    };
    let mut point = start.clone();
    let mut natural = natural_of(manifold, &point)?;
    let mut evaluations = 1;
    let mut evaluation = objective.evaluate(&natural)?;
    // The current point's value from `trial_value`, once asked for (a screened search only).
    let mut current_screen: Option<f64> = None;
    if evaluation.value.is_none() || !evaluation.feasible {
        return Ok(RtrCoreResult {
            value: evaluation.value.unwrap_or(f64::NAN),
            gradient_norm: f64::NAN,
            converged: false,
            reason: RtrCoreReason::InfeasibleStart,
            iterations: Vec::new(),
            evaluations,
            active_bounds: Vec::new(),
            detail: evaluation
                .note
                .clone()
                .or_else(|| Some("the start point is infeasible or not evaluable".into())),
            natural,
        });
    }
    let mut delta = config.initial_radius;
    let mut delta_before_stall = delta;
    let mut resets = 0usize;
    let mut trace = Vec::new();
    let mut last_grad_norm = f64::NAN;
    let mut reason = RtrCoreReason::MaxIterations;
    let mut detail = None;

    for iteration in 0..config.max_iterations {
        if evaluation.gradient.is_empty() {
            reason = RtrCoreReason::NotDifferentiable;
            detail = evaluation.note.clone();
            break;
        }
        let mut pulled = pull_back(manifold, &point, &evaluation, config)?;
        if let Some(hessian) = objective.chart_hessian(manifold, &point)? {
            let d = pulled.grad_z.len();
            if hessian.len() != d || hessian.iter().any(|row| row.len() != d) {
                return Err(MantraError::Numerical(
                    "the objective's chart Hessian model has the wrong dimension".into(),
                ));
            }
            pulled.hessian_z = hessian;
        }
        let riemann_gradient = solve_lower(&pulled.lower, &pulled.grad_z);
        let grad_norm_sq: f64 = pulled
            .grad_z
            .iter()
            .zip(&riemann_gradient)
            .map(|(a, b)| a * b)
            .sum();
        let grad_norm = match core_step {
            CoreStep::Riemannian => grad_norm_sq.max(0.0).sqrt(),
            CoreStep::Conventional(geometry) => {
                crate::conventional_trust_region::scaled_metric_gradient_norm(
                    &point.coordinates()?,
                    &pulled.grad_z,
                    &pulled.metric_z,
                    geometry,
                )?
            }
        };
        last_grad_norm = grad_norm;
        if grad_norm < config.gradient_tolerance {
            reason = RtrCoreReason::GradientTolerance;
            break;
        }
        let operator = DenseOperator(&pulled.hessian_z);
        let metric_inner = |a: &[f64], b: &[f64]| inner(&pulled.metric_z, a, b);
        let precondition = |v: &[f64]| -> Result<Vec<f64>> { Ok(solve_lower(&pulled.lower, v)) };
        // Same guard as the population fitter: when the Rayleigh quotient of the Hessian along the
        // Riemannian gradient disagrees with the metric's, the Newton model is not trusted.
        let conventional = match core_step {
            CoreStep::Riemannian => None,
            CoreStep::Conventional(geometry) => {
                Some(crate::conventional_trust_region::conventional_step(
                    &point.coordinates()?,
                    &pulled.grad_z,
                    &pulled.hessian_z,
                    geometry,
                    delta,
                )?)
            }
        };
        let chi = if conventional.is_some() {
            0.0
        } else {
            curvature_disagreement_ratio(&riemann_gradient, grad_norm_sq, &operator)?
        };
        let (step, hit_boundary, subproblem) = if let Some(c) = &conventional {
            (c.step.clone(), !c.interior, c.kind.label())
        } else if !chi.is_finite() {
            let (s, h) = cauchy_point_fallback(&riemann_gradient, grad_norm_sq, chi, delta);
            (s, h, "cauchy")
        } else {
            let (s, h) = steihaug_toint_tcg_with(
                &metric_inner,
                &precondition,
                &pulled.grad_z,
                &operator,
                delta,
                config.cg_tolerance,
            )?;
            (s, h, "tcg")
        };
        let (step_norm, predicted) = match &conventional {
            Some(c) => (c.step_norm, c.predicted_reduction),
            None => riemannian_model(&metric_inner, &operator, &pulled.grad_z, &step)?,
        };

        let mut rho = None;
        let mut accepted = false;
        let mut note = None;
        let mut trial_state: Option<(ProductPoint, Vec<f64>, ObjectiveEvaluation)> = None;
        let mut accepted_reduction = 0.0;
        let mut next_screen = None;
        // A step the chart cannot carry (a retraction or its natural values refused) is a refused
        // trial, as an objective that fails at the trial is: the radius shrinks, the search goes on.
        let formed = point
            .retract(manifold, &step, 1.0)
            .and_then(|p| natural_of(manifold, &p).map(|natural| (p, natural)));
        let trial_record = formed.as_ref().ok().map(|(_, natural)| natural.clone());
        match formed {
            Err(error) => note = Some(format!("trial point not formed: {error}")),
            Ok((trial_point, trial_natural)) => {
                evaluations += 1;
                // A trial with a cheaper value (`trial_value`) is decided on it; only an accepted
                // one is evaluated in full, for the derivatives the next iteration reads.
                // The decrease is measured between two values of the same kind: a screened
                // trial against the current point's screened value (solved once per point), never
                // against its full value, which differs by the solver's tolerance.
                let (trial, reference, screened_only) = match objective.trial_value(&trial_natural)
                {
                    Some(Ok(value)) => {
                        if current_screen.is_none() {
                            evaluations += 1;
                            current_screen = match objective.trial_value(&natural) {
                                Some(Ok(v)) if v.is_finite() => Some(v),
                                _ => None,
                            };
                        }
                        match current_screen {
                            Some(reference) => (
                                Ok(ObjectiveEvaluation {
                                    value: Some(value),
                                    feasible: true,
                                    gradient: Vec::new(),
                                    hessian: None,
                                    metric: None,
                                    note: None,
                                }),
                                reference,
                                true,
                            ),
                            // The current point has no screened value: decide this trial in full.
                            None => (objective.evaluate(&trial_natural), pulled.value, false),
                        }
                    }
                    Some(Err(error)) => (Err(error), pulled.value, true),
                    None => (objective.evaluate(&trial_natural), pulled.value, false),
                };
                match trial {
                    Ok(trial) => match (trial.value, trial.feasible) {
                        (Some(value), true) if value.is_finite() => {
                            let actual = reference - value;
                            match &conventional {
                                Some(c) => {
                                    let ratio = crate::conventional_trust_region::agreement_ratio(
                                        actual, c,
                                    );
                                    rho = Some(ratio);
                                    accepted = crate::conventional_trust_region::accepts(
                                        crate::conventional_trust_region::TrialOutcome::Ratio(
                                            ratio,
                                        ),
                                    );
                                }
                                None => {
                                    rho = Some(if predicted > 0.0 {
                                        actual / predicted
                                    } else if actual > 0.0 {
                                        1.0
                                    } else {
                                        -1.0
                                    });
                                    accepted = rho
                                        .is_some_and(|r| r > crate::DEFAULT_ACCEPTANCE_RATIO)
                                        && actual > 0.0;
                                }
                            }
                            if accepted && screened_only {
                                evaluations += 1;
                                match objective.evaluate(&trial_natural) {
                                    Ok(full)
                                        if full.feasible
                                            && full.value.is_some_and(f64::is_finite) =>
                                    {
                                        trial_state = Some((trial_point, trial_natural, full));
                                        accepted_reduction = actual;
                                        next_screen = Some(value);
                                    }
                                    Ok(full) => {
                                        accepted = false;
                                        note = Some(format!(
                                            "trial accepted on its value, its full evaluation \
                                             not evaluable: {}",
                                            full.note.unwrap_or_else(|| "no value".into())
                                        ));
                                    }
                                    Err(error) => {
                                        accepted = false;
                                        note = Some(format!(
                                            "trial accepted on its value, its full evaluation \
                                             failed: {error}"
                                        ));
                                    }
                                }
                            } else if accepted {
                                trial_state = Some((trial_point, trial_natural, trial));
                                accepted_reduction = actual;
                            }
                        }
                        (_, false) => {
                            note = Some(trial.note.unwrap_or_else(|| "infeasible trial".into()))
                        }
                        _ => {
                            note = Some(trial.note.unwrap_or_else(|| "trial not evaluable".into()))
                        }
                    },
                    Err(error) => note = Some(format!("trial failed: {error}")),
                }
            }
        }
        let actual_reduction = if trial_state.is_some() {
            accepted_reduction
        } else {
            0.0
        };
        let entry = RtrCoreIteration {
            iteration,
            value: pulled.value,
            gradient_norm: grad_norm,
            radius: delta,
            step_norm,
            rho,
            accepted,
            hit_boundary,
            subproblem: subproblem.into(),
            note,
            trial_natural: trial_record,
        };
        // Issue #76: the finalized iteration, as the trace stores it.
        mantra_exec::progress::iteration(
            mantra_exec::progress::Loop::DesignSearch,
            &mantra_exec::progress::IterationSnapshot {
                iteration: entry.iteration,
                objective: entry.value,
                gradient_norm: entry.gradient_norm,
                step: if entry.accepted { entry.step_norm } else { 0.0 },
                trust_region_radius: Some(entry.radius),
                rejection: (!entry.accepted).then_some("not-accepted"),
                rejection_detail: entry.note.as_deref(),
            },
        );
        trace.push(entry);
        let plateau = rtr_plateau_converged(
            accepted,
            actual_reduction,
            pulled.value,
            step_norm,
            grad_norm,
            &fit_config,
        );
        if accepted {
            delta_before_stall = delta;
        }
        let collapsed = match &conventional {
            // fides's radius rule, with no reset schedule: the radius collapses below the
            // minimum.
            Some(c) => {
                use crate::conventional_trust_region::{next_radius, TrialOutcome};
                let outcome = match rho {
                    Some(ratio) => TrialOutcome::Ratio(ratio),
                    None => TrialOutcome::Failed,
                };
                // A trial accepted on its value whose full evaluation then failed is a failed
                // trial for the radius, as it is for the step.
                let outcome = if !accepted && rho.is_some_and(|r| r > 0.0) {
                    TrialOutcome::Failed
                } else {
                    outcome
                };
                delta = next_radius(delta, outcome, c, config.maximum_radius);
                !accepted && delta < config.minimum_radius
            }
            None => {
                let update = update_trust_region_radius(
                    delta,
                    delta_before_stall,
                    resets,
                    rho,
                    hit_boundary,
                    step_norm,
                    accepted,
                    config.minimum_radius,
                    config.maximum_radius,
                );
                delta = update.delta;
                resets = update.resets_since_last_accept;
                update.collapsed
            }
        };
        if let Some((next_point, next_natural, next_evaluation)) = trial_state {
            point = next_point;
            natural = next_natural;
            evaluation = next_evaluation;
            current_screen = next_screen;
        }
        if plateau {
            reason = RtrCoreReason::ObjectivePlateau;
            break;
        }
        if collapsed {
            reason = RtrCoreReason::RadiusCollapsed;
            break;
        }
    }
    let converged = matches!(
        reason,
        RtrCoreReason::GradientTolerance | RtrCoreReason::ObjectivePlateau
    );
    Ok(RtrCoreResult {
        value: evaluation.value.unwrap_or(f64::NAN),
        gradient_norm: last_grad_norm,
        converged,
        reason,
        iterations: trace,
        evaluations,
        active_bounds: active_bounds(manifold, &natural, &evaluation.gradient),
        natural,
        detail,
    })
}

#[allow(dead_code)]
fn _factor_marker(_: &ProductPointFactor) {}

#[cfg(test)]
mod tests {
    use super::*;

    /// f(x) = (x0 - 3)^2 + 10 (x1 - 0.2)^2 on x0 > 0 (log chart), x1 in (0, 1) (logit chart).
    struct Quadratic;

    impl ManifoldObjective for Quadratic {
        fn evaluate(&mut self, x: &[f64]) -> Result<ObjectiveEvaluation> {
            Ok(ObjectiveEvaluation {
                value: Some((x[0] - 3.0).powi(2) + 10.0 * (x[1] - 0.2).powi(2)),
                feasible: true,
                gradient: vec![2.0 * (x[0] - 3.0), 20.0 * (x[1] - 0.2)],
                hessian: Some(vec![vec![2.0, 0.0], vec![0.0, 20.0]]),
                metric: None,
                note: None,
            })
        }
    }

    fn manifold() -> ProductManifold {
        ProductManifold::new(vec![
            ManifoldFactor::LogPositive { dimension: 1 },
            ManifoldFactor::Bounded {
                bounds: vec![(0.0, 1.0)],
            },
        ])
    }

    /// `f(s y)` for `f(x) = (x0 - 3)^2 + 10 (x1 - 0.2)^2`, on the identity chart of `y = x / s`
    /// with the metric the Euclidean one of `x`: the same problem with its coordinates written in
    /// units `1 / s` times as large.
    struct InUnits(f64);

    impl ManifoldObjective for InUnits {
        fn evaluate(&mut self, y: &[f64]) -> Result<ObjectiveEvaluation> {
            let s = self.0;
            let x = [s * y[0], s * y[1]];
            Ok(ObjectiveEvaluation {
                value: Some((x[0] - 3.0).powi(2) + 10.0 * (x[1] - 0.2).powi(2)),
                feasible: true,
                gradient: vec![s * 2.0 * (x[0] - 3.0), s * 20.0 * (x[1] - 0.2)],
                hessian: Some(vec![vec![s * s * 2.0, 0.0], vec![0.0, s * s * 20.0]]),
                metric: Some(vec![vec![s * s, 0.0], vec![0.0, s * s]]),
                note: None,
            })
        }
    }

    /// Issue #278: on the identity chart of a real number the metric ridge is a fraction of the
    /// coordinate's own metric entry. Added as an absolute `1e-10` it replaced a metric of scale
    /// `2^-50` outright (coordinates in units `2^25` times larger), and the search measured its
    /// gradient and its trust region in a metric that was not the problem's: it stopped after a
    /// different number of iterations at another point.
    #[test]
    fn the_search_does_not_depend_on_the_units_of_its_coordinates() {
        let m = ProductManifold::new(vec![ManifoldFactor::Real { dimension: 2 }]);
        let run = |exponent: i32| {
            let s = 2f64.powi(exponent);
            let start = ProductPoint::from_coordinates(&m, &[1.0 / s, 1.0 / s]).unwrap();
            let result =
                minimize_on_manifold(&m, &mut InUnits(s), &start, &RtrCoreConfig::default())
                    .unwrap();
            assert!(result.converged, "2^{exponent}: {:?}", result.reason);
            (
                result.iterations.len(),
                [s * result.natural[0], s * result.natural[1]],
            )
        };
        let (iterations, minimum) = run(0);
        assert!((minimum[0] - 3.0).abs() < 1e-6 && (minimum[1] - 0.2).abs() < 1e-6);
        for exponent in [-25, 25] {
            let (other_iterations, other) = run(exponent);
            assert_eq!(other_iterations, iterations, "2^{exponent}");
            for (a, b) in other.iter().zip(&minimum) {
                assert!(
                    (a - b).abs() < 1e-9,
                    "2^{exponent}: {other:?} against {minimum:?}"
                );
            }
        }
    }

    /// A step the chart cannot carry is a refused trial, never the end of the search. Three
    /// times in windows `[0, 10]` with gaps of one, pushed toward their upper ends: a first step
    /// of chart length 100 saturates every logistic coordinate, the second time lands within an
    /// ulp of its end and the third has no representable time left inside its window, so the
    /// retraction refuses the point. That trial is refused by name, the radius shrinks, and the
    /// search goes on to accept a step.
    #[test]
    fn a_trial_point_the_chart_cannot_form_is_a_refused_trial() {
        use mantra_manifolds::windowed_sequence::WindowedSequenceSpec;
        struct Later;
        impl ManifoldObjective for Later {
            fn evaluate(&mut self, t: &[f64]) -> Result<ObjectiveEvaluation> {
                Ok(ObjectiveEvaluation {
                    value: Some(-(t[0] + t[1] + t[2])),
                    feasible: true,
                    gradient: vec![-1.0; 3],
                    hessian: Some(vec![vec![0.0; 3]; 3]),
                    metric: None,
                    note: None,
                })
            }
        }
        let m = ProductManifold::new(vec![ManifoldFactor::WindowedSequence {
            spec: WindowedSequenceSpec {
                lower: vec![0.0; 3],
                upper: vec![10.0; 3],
                gaps: vec![1.0, 1.0],
            },
        }]);
        let start = ProductPoint::from_coordinates(&m, &[0.0; 3]).unwrap();
        let config = RtrCoreConfig {
            initial_radius: 100.0,
            maximum_radius: 100.0,
            max_iterations: 20,
            metric_frame: MetricFrame::Chart,
            ..RtrCoreConfig::default()
        };
        let result = minimize_on_manifold(&m, &mut Later, &start, &config).unwrap();
        let first = &result.iterations[0];
        assert!(!first.accepted);
        assert!(first.trial_natural.is_none());
        let note = first.note.as_deref().unwrap();
        assert!(
            note.starts_with("trial point not formed:") && note.contains("strictly inside"),
            "{note}"
        );
        assert!(result.iterations[1].radius < first.radius);
        assert!(result.iterations.iter().any(|i| i.accepted));
        assert!(result.value < -(0.0 + 1.0 + 2.0) - 1.0, "{}", result.value);
    }

    /// Rosenbrock's function on the identity chart, with its exact Hessian: from `(-1.2, 1)` the
    /// trust region refuses trials along the way, which the screened search must refuse alike.
    /// `screen` answers `trial_value`; `full` counts full evaluations and fails the one numbered
    /// `fail_full` (zero-based), if any.
    struct Rosenbrock {
        screen: bool,
        offset: f64,
        full: usize,
        fail_full: Option<usize>,
    }

    impl Rosenbrock {
        fn value(x: &[f64]) -> f64 {
            (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
        }
    }

    impl ManifoldObjective for Rosenbrock {
        fn evaluate(&mut self, x: &[f64]) -> Result<ObjectiveEvaluation> {
            let call = self.full;
            self.full += 1;
            if self.fail_full == Some(call) {
                return Err(mantra_types::MantraError::Numerical(
                    "solver gave up".into(),
                ));
            }
            let (a, b) = (x[0], x[1]);
            Ok(ObjectiveEvaluation {
                value: Some(Self::value(x)),
                feasible: true,
                gradient: vec![
                    -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
                    200.0 * (b - a * a),
                ],
                hessian: Some(vec![
                    vec![2.0 - 400.0 * (b - a * a) + 800.0 * a * a, -400.0 * a],
                    vec![-400.0 * a, 200.0],
                ]),
                metric: None,
                note: None,
            })
        }

        fn trial_value(&mut self, x: &[f64]) -> Option<Result<f64>> {
            self.screen.then(|| Ok(Self::value(x) + self.offset))
        }
    }

    /// A trial decided on its value alone takes the same steps as one evaluated in full, and only
    /// an accepted trial pays for its derivatives.
    #[test]
    fn a_trial_decided_on_its_value_alone_takes_the_same_steps() {
        let m = ProductManifold::new(vec![ManifoldFactor::Real { dimension: 2 }]);
        let start = ProductPoint::from_coordinates(&m, &[-1.2, 1.0]).unwrap();
        let run = |screen: bool| {
            let mut objective = Rosenbrock {
                screen,
                offset: 0.0,
                full: 0,
                fail_full: None,
            };
            let result =
                minimize_on_manifold(&m, &mut objective, &start, &RtrCoreConfig::default())
                    .unwrap();
            (result, objective.full)
        };
        let (plain, plain_full) = run(false);
        let (screened, screened_full) = run(true);
        assert!(plain.converged, "{:?}", plain.reason);
        assert_eq!(screened.iterations, plain.iterations);
        assert_eq!(screened.natural, plain.natural);
        let accepted = plain.iterations.iter().filter(|i| i.accepted).count();
        let refused = plain.iterations.len() - accepted;
        assert!(refused > 0, "the case must refuse a trial to test anything");
        assert_eq!(plain_full, 1 + plain.iterations.len());
        assert_eq!(screened_full, 1 + accepted);
    }

    /// A trial accepted on its value whose full evaluation then fails is a refused trial, named
    /// in the trace, and the search goes on from where it was.
    #[test]
    fn a_screened_trial_whose_full_evaluation_fails_is_refused() {
        let m = ProductManifold::new(vec![ManifoldFactor::Real { dimension: 2 }]);
        let start = ProductPoint::from_coordinates(&m, &[-1.2, 1.0]).unwrap();
        let mut objective = Rosenbrock {
            screen: true,
            offset: 0.0,
            full: 0,
            fail_full: Some(1),
        };
        let result =
            minimize_on_manifold(&m, &mut objective, &start, &RtrCoreConfig::default()).unwrap();
        let first_accepted = result
            .iterations
            .iter()
            .position(|i| i.rho.is_some_and(|r| r > crate::DEFAULT_ACCEPTANCE_RATIO))
            .unwrap();
        let refused = &result.iterations[first_accepted];
        assert!(!refused.accepted);
        assert!(
            refused.note.as_deref().is_some_and(
                |n| n.contains("full evaluation failed: ") && n.contains("solver gave up")
            ),
            "{:?}",
            refused.note
        );
        assert_eq!(result.iterations[first_accepted + 1].value, refused.value);
        assert!(result.converged, "{:?}", result.reason);
    }

    /// A screened value that differs from the full one (a solve without sensitivities agrees with
    /// one that carries them only to its tolerance; here by a whole unit) is compared only with the
    /// current point's screened value, so the difference cancels and the search still descends.
    #[test]
    fn a_screened_trial_is_compared_with_a_screened_value() {
        let m = ProductManifold::new(vec![ManifoldFactor::Real { dimension: 2 }]);
        let start = ProductPoint::from_coordinates(&m, &[-1.2, 1.0]).unwrap();
        let mut objective = Rosenbrock {
            screen: true,
            offset: 1.0,
            full: 0,
            fail_full: None,
        };
        let result =
            minimize_on_manifold(&m, &mut objective, &start, &RtrCoreConfig::default()).unwrap();
        assert!(result.converged, "{:?}", result.reason);
        assert!(
            (result.natural[0] - 1.0).abs() < 1e-6 && (result.natural[1] - 1.0).abs() < 1e-6,
            "{:?}",
            result.natural
        );
    }

    #[test]
    fn finds_the_interior_minimum_of_a_chart_constrained_quadratic() {
        let m = manifold();
        let start = ProductPoint::from_coordinates(&m, &[0.0, 1.0]).unwrap();
        let result =
            minimize_on_manifold(&m, &mut Quadratic, &start, &RtrCoreConfig::default()).unwrap();
        assert!(result.converged, "{:?}", result.reason);
        assert!(
            (result.natural[0] - 3.0).abs() < 1e-6,
            "{:?}",
            result.natural
        );
        assert!(
            (result.natural[1] - 0.2).abs() < 1e-6,
            "{:?}",
            result.natural
        );
        assert!(result.active_bounds.is_empty());
    }

    #[test]
    fn a_minimum_on_a_domain_bound_is_reported_as_an_active_bound() {
        // Minimum of (x1 - 2)^2 over (0, 1) is the upper bound x1 = 1.
        struct AtBound;
        impl ManifoldObjective for AtBound {
            fn evaluate(&mut self, x: &[f64]) -> Result<ObjectiveEvaluation> {
                Ok(ObjectiveEvaluation {
                    value: Some((x[0] - 2.0).powi(2)),
                    feasible: true,
                    gradient: vec![2.0 * (x[0] - 2.0)],
                    hessian: Some(vec![vec![2.0]]),
                    metric: None,
                    note: None,
                })
            }
        }
        let m = ProductManifold::new(vec![ManifoldFactor::Bounded {
            bounds: vec![(0.0, 1.0)],
        }]);
        let start = ProductPoint::from_coordinates(&m, &[0.0]).unwrap();
        let config = RtrCoreConfig {
            max_iterations: 200,
            gradient_tolerance: 1e-12,
            ..RtrCoreConfig::default()
        };
        let result = minimize_on_manifold(&m, &mut AtBound, &start, &config).unwrap();
        assert!(result.natural[0] > 1.0 - 1e-5, "{:?}", result.natural);
        assert_eq!(result.active_bounds.len(), 1);
        assert_eq!(result.active_bounds[0].bound, "upper");
        assert!(result.active_bounds[0].gradient < 0.0);
    }

    /// A logit coordinate is in units of one, and its ridge is the number itself (issue #278):
    /// at a bound the pulled-back gradient and metric both vanish with the chart's Jacobian while
    /// their ratio, the gradient in natural units, does not, so with a ridge that vanishes too (a
    /// fraction of the metric) the search creeps toward the bound until its iterations run out.
    #[test]
    fn a_search_that_runs_into_a_bound_stops_there() {
        struct Downhill;
        impl ManifoldObjective for Downhill {
            fn evaluate(&mut self, x: &[f64]) -> Result<ObjectiveEvaluation> {
                Ok(ObjectiveEvaluation {
                    value: Some((x[0] - 25.0).powi(2) / 400.0),
                    feasible: true,
                    gradient: vec![(x[0] - 25.0) / 200.0],
                    hessian: Some(vec![vec![1.0 / 200.0]]),
                    metric: Some(vec![vec![1.0 / 200.0]]),
                    note: None,
                })
            }
        }
        let m = ProductManifold::new(vec![ManifoldFactor::Bounded {
            bounds: vec![(1.0, 20.0)],
        }]);
        let start = ProductPoint::from_coordinates(&m, &[0.0]).unwrap();
        let result =
            minimize_on_manifold(&m, &mut Downhill, &start, &RtrCoreConfig::default()).unwrap();
        assert!(
            result.converged,
            "{:?} after {} iterations",
            result.reason,
            result.iterations.len()
        );
        assert!(result.natural[0] > 20.0 - 1e-6, "{:?}", result.natural);
        assert_eq!(result.active_bounds.len(), 1);
    }

    #[test]
    fn an_infeasible_trial_is_rejected_not_penalised() {
        // Feasible region x0 <= 2 with unconstrained minimum at 3: the iterate must stop at the
        // boundary of the feasible set, every trial beyond it rejected.
        struct Capped;
        impl ManifoldObjective for Capped {
            fn evaluate(&mut self, x: &[f64]) -> Result<ObjectiveEvaluation> {
                Ok(ObjectiveEvaluation {
                    value: Some((x[0] - 3.0).powi(2)),
                    feasible: x[0] <= 2.0,
                    gradient: vec![2.0 * (x[0] - 3.0)],
                    hessian: Some(vec![vec![2.0]]),
                    metric: None,
                    note: Some("x0 > 2".into()),
                })
            }
        }
        let m = ProductManifold::new(vec![ManifoldFactor::LogPositive { dimension: 1 }]);
        let start = ProductPoint::from_coordinates(&m, &[0.0]).unwrap();
        let config = RtrCoreConfig {
            max_iterations: 200,
            ..RtrCoreConfig::default()
        };
        let result = minimize_on_manifold(&m, &mut Capped, &start, &config).unwrap();
        assert!(result.natural[0] <= 2.0);
        assert!(result.natural[0] > 1.99, "{:?}", result.natural);
        assert!(result.iterations.iter().any(|i| i.rho.is_none()));
    }

    /// f(t) = sum_k (t_k - target_k)^2 on ordered times in (0, T).
    struct TimeQuadratic {
        target: Vec<f64>,
    }

    impl ManifoldObjective for TimeQuadratic {
        fn evaluate(&mut self, t: &[f64]) -> Result<ObjectiveEvaluation> {
            let n = t.len();
            Ok(ObjectiveEvaluation {
                value: Some(
                    t.iter()
                        .zip(&self.target)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum(),
                ),
                feasible: true,
                gradient: t
                    .iter()
                    .zip(&self.target)
                    .map(|(a, b)| 2.0 * (a - b))
                    .collect(),
                hessian: Some(
                    (0..n)
                        .map(|i| (0..n).map(|j| if i == j { 2.0 } else { 0.0 }).collect())
                        .collect(),
                ),
                metric: None,
                note: None,
            })
        }
    }

    #[test]
    fn ordered_simplex_hessian_pull_back_matches_finite_differences_of_the_chart_gradient() {
        // z-space Hessian of f(t(z)) must equal the central difference of its exact z-gradient.
        let m = ProductManifold::new(vec![ManifoldFactor::OrderedSimplex {
            max_time: 10.0,
            count: 3,
        }]);
        let coords = [0.3, -0.4, 0.2];
        let target = vec![2.0, 5.0, 8.5];
        let mut objective = TimeQuadratic { target };
        let config = RtrCoreConfig::default();
        let pulled_at = |z: &[f64], objective: &mut TimeQuadratic| {
            let point = ProductPoint::from_coordinates(&m, z).unwrap();
            let natural = natural_of(&m, &point).unwrap();
            let evaluation = objective.evaluate(&natural).unwrap();
            pull_back(&m, &point, &evaluation, &config).unwrap()
        };
        let base = pulled_at(&coords, &mut objective);
        let h = 1e-6;
        for j in 0..3 {
            let mut plus = coords;
            let mut minus = coords;
            plus[j] += h;
            minus[j] -= h;
            let gp = pulled_at(&plus, &mut objective).grad_z;
            let gm = pulled_at(&minus, &mut objective).grad_z;
            for l in 0..3 {
                let fd = (gp[l] - gm[l]) / (2.0 * h);
                assert!(
                    (fd - base.hessian_z[l][j]).abs() < 1e-5 * (1.0 + fd.abs()),
                    "H[{l}][{j}] = {} vs FD {fd}",
                    base.hessian_z[l][j]
                );
            }
        }
    }

    #[test]
    fn finds_the_ordered_times_minimising_a_time_space_quadratic() {
        let m = ProductManifold::new(vec![ManifoldFactor::OrderedSimplex {
            max_time: 10.0,
            count: 3,
        }]);
        let start = ProductPoint::from_coordinates(&m, &[0.0, 0.0, 0.0]).unwrap();
        let mut objective = TimeQuadratic {
            target: vec![2.0, 5.0, 8.5],
        };
        let config = RtrCoreConfig {
            max_iterations: 200,
            gradient_tolerance: 1e-10,
            ..RtrCoreConfig::default()
        };
        let result = minimize_on_manifold(&m, &mut objective, &start, &config).unwrap();
        assert!(result.converged, "{:?}", result.reason);
        for (t, want) in result.natural.iter().zip([2.0, 5.0, 8.5]) {
            assert!((t - want).abs() < 1e-5, "{:?}", result.natural);
        }
        assert!(result.natural.windows(2).all(|w| w[0] < w[1]));
        assert!(result.active_bounds.is_empty());
    }

    #[test]
    fn an_infeasible_start_is_reported_not_run() {
        struct Never;
        impl ManifoldObjective for Never {
            fn evaluate(&mut self, _: &[f64]) -> Result<ObjectiveEvaluation> {
                Ok(ObjectiveEvaluation {
                    value: Some(0.0),
                    feasible: false,
                    gradient: vec![0.0],
                    hessian: None,
                    metric: None,
                    note: None,
                })
            }
        }
        let m = ProductManifold::new(vec![ManifoldFactor::Real { dimension: 1 }]);
        let start = ProductPoint::from_coordinates(&m, &[0.0]).unwrap();
        let result =
            minimize_on_manifold(&m, &mut Never, &start, &RtrCoreConfig::default()).unwrap();
        assert_eq!(result.reason, RtrCoreReason::InfeasibleStart);
        assert!(!result.converged);
        assert!(result.iterations.is_empty());
    }
}
