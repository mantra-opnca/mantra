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
//! * `H_z = J^T H_x J + diag(g_x . d2x/dz2)`, the second term being the chart's exact curvature
//!   (zero for a real factor, `x` for a log-positive one, `(u-l) s (1-s) (1-2s)` for a bounded one),
//! * `G_z = J^T G_x J + ridge I`.
//!
//! Only `Real`, `LogPositive` and `Bounded` factors have a diagonal chart whose curvature term is
//! exact; every other factor is an explicit `Unsupported`.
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

fn diagonal_charts(manifold: &ProductManifold) -> Result<()> {
    for factor in &manifold.factors {
        if !matches!(
            factor,
            ManifoldFactor::Real { .. }
                | ManifoldFactor::LogPositive { .. }
                | ManifoldFactor::Bounded { .. }
        ) {
            return Err(MantraError::Unsupported(format!(
                "the objective-generic RTR core supports real, log-positive and bounded factors \
(diagonal charts with exact curvature); {factor:?} is not implemented"
            )));
        }
    }
    Ok(())
}

/// `d2 x / d z2` per coordinate at the natural point `x` (diagonal charts only).
fn chart_curvature(manifold: &ProductManifold, natural: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(natural.len());
    for factor in &manifold.factors {
        match factor {
            ManifoldFactor::Real { dimension } => out.extend(vec![0.0; *dimension]),
            ManifoldFactor::LogPositive { dimension } => {
                out.extend_from_slice(&natural[out.len()..out.len() + dimension]);
            }
            ManifoldFactor::Bounded { bounds } => {
                let base = out.len();
                for (offset, (l, u)) in bounds.iter().enumerate() {
                    let x = natural[base + offset];
                    let s = (x - l) / (u - l);
                    let curvature = (u - l) * s * (1.0 - s) * (1.0 - 2.0 * s);
                    out.push(curvature);
                }
            }
            _ => unreachable!("checked by diagonal_charts"),
        }
    }
    out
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
    let curvature = chart_curvature(manifold, &natural);
    let mut hessian_z = sandwich(&h_x);
    for j in 0..d {
        hessian_z[j][j] += evaluation.gradient[j] * curvature[j];
    }
    let mut metric_z = match config.metric_frame {
        MetricFrame::Natural => sandwich(&g_x),
        MetricFrame::Chart => identity(d),
    };
    for j in 0..d {
        metric_z[j][j] += config.metric_ridge;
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

fn natural_of(manifold: &ProductManifold, point: &ProductPoint) -> Result<Vec<f64>> {
    Ok(point.natural_and_coordinate_jacobian(manifold)?.0)
}

/// Minimizes `objective` over `manifold` from `start` by Riemannian trust region in chart
/// coordinates.
pub fn minimize_on_manifold(
    manifold: &ProductManifold,
    objective: &mut dyn ManifoldObjective,
    start: &ProductPoint,
    config: &RtrCoreConfig,
) -> Result<RtrCoreResult> {
    diagonal_charts(manifold)?;
    let fit_config = FitConfig {
        max_iterations: config.max_iterations,
        gradient_tolerance: config.gradient_tolerance,
        objective_tolerance: config.objective_tolerance,
        ..FitConfig::default()
    };
    let mut point = start.clone();
    let mut natural = natural_of(manifold, &point)?;
    let mut evaluations = 1;
    let mut evaluation = objective.evaluate(&natural)?;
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
        let pulled = pull_back(manifold, &point, &evaluation, config)?;
        let riemann_gradient = solve_lower(&pulled.lower, &pulled.grad_z);
        let grad_norm_sq: f64 = pulled
            .grad_z
            .iter()
            .zip(&riemann_gradient)
            .map(|(a, b)| a * b)
            .sum();
        let grad_norm = grad_norm_sq.max(0.0).sqrt();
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
        let chi = curvature_disagreement_ratio(&riemann_gradient, grad_norm_sq, &operator)?;
        let (step, hit_boundary, subproblem) = if !chi.is_finite() {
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
        let step_norm = metric_inner(&step, &step).max(0.0).sqrt();
        let hs = operator.apply(&step)?;
        let predicted = -(pulled
            .grad_z
            .iter()
            .zip(&step)
            .map(|(g, s)| g * s)
            .sum::<f64>()
            + 0.5 * step.iter().zip(&hs).map(|(s, h)| s * h).sum::<f64>());

        let mut rho = None;
        let mut accepted = false;
        let mut note = None;
        let mut trial_state: Option<(ProductPoint, Vec<f64>, ObjectiveEvaluation)> = None;
        let trial_point = point.retract(manifold, &step, 1.0)?;
        let trial_natural = natural_of(manifold, &trial_point)?;
        evaluations += 1;
        match objective.evaluate(&trial_natural) {
            Ok(trial) => match (trial.value, trial.feasible) {
                (Some(value), true) if value.is_finite() => {
                    let actual = pulled.value - value;
                    rho = Some(if predicted > 0.0 {
                        actual / predicted
                    } else if actual > 0.0 {
                        1.0
                    } else {
                        -1.0
                    });
                    accepted = rho.is_some_and(|r| r > 1e-4) && actual > 0.0;
                    if accepted {
                        trial_state = Some((trial_point, trial_natural, trial));
                    }
                }
                (_, false) => note = Some(trial.note.unwrap_or_else(|| "infeasible trial".into())),
                _ => note = Some(trial.note.unwrap_or_else(|| "trial not evaluable".into())),
            },
            Err(error) => note = Some(format!("trial failed: {error}")),
        }
        let actual_reduction = trial_state
            .as_ref()
            .and_then(|(_, _, t)| t.value)
            .map_or(0.0, |v| pulled.value - v);
        trace.push(RtrCoreIteration {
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
        });
        let plateau = rtr_plateau_converged(
            accepted,
            actual_reduction,
            step_norm,
            grad_norm,
            &fit_config,
        );
        if accepted {
            delta_before_stall = delta;
        }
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
        if let Some((next_point, next_natural, next_evaluation)) = trial_state {
            point = next_point;
            natural = next_natural;
            evaluation = next_evaluation;
        }
        if plateau {
            reason = RtrCoreReason::ObjectivePlateau;
            break;
        }
        if update.collapsed {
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
