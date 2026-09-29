//! Geometry-aware continuous optimization and the scan comparator (issue #66, stage 4).
//!
//! The decision coordinates form a product manifold built from the declared domains (a bounded
//! logit chart per continuous coordinate, a real chart per covariate-policy coefficient). The
//! objective, its exact gradient (stage 3), a named Hessian model and a named metric are handed to
//! the objective-generic trust-region core in `mantra-fit::rtr_core`; the population fitter is not
//! involved and no decision is ever a model parameter. A hard constraint is a trial-acceptance
//! condition, never a hidden penalty; a soft constraint contributes its declared penalty.

#![allow(clippy::needless_range_loop)]

use crate::evaluate::{select, CStat, Context};
use crate::report::{
    ActiveDecisionBound, Assignment, CandidateResult, CandidateStatus, OptimizationResult,
    ScanCheck, Selection, StartResult,
};
use crate::request::{
    Combination, DecisionDomain, DesignMetric, Direction, ErrorKind, ErrorReduction, HessianModel,
    OptimizeSpec, Relation, Role, ScanSpec,
};
use mantra_engine::derived_metrics::SensitivityStatus;
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, MetricFrame, ObjectiveEvaluation, RtrCoreConfig,
    RtrCoreReason,
};
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_types::{MantraError, Result};

fn unsupported(message: impl Into<String>) -> MantraError {
    MantraError::Unsupported(message.into())
}

/// The continuous coordinate layout of a request.
struct Layout {
    manifold: ProductManifold,
    /// `(lower, upper)` per coordinate for a bounded one, `None` for a real one.
    bounds: Vec<Option<(f64, f64)>>,
}

impl Context<'_> {
    fn continuous_layout(&self) -> Result<Layout> {
        let mut factors = Vec::new();
        let mut bounds = Vec::new();
        for decision in &self.binding.decisions {
            let Some((lower, upper, _)) = decision.continuous else {
                return Err(unsupported(format!(
                    "decision `{}` is discrete: `optimize` and `scan` handle continuous \
decisions; a mixed discrete/continuous request is solved by enumerating the discrete outer \
choices (issue #66 stage 6)",
                    decision.id
                )));
            };
            if decision.policy.is_some() {
                factors.push(ManifoldFactor::Real { dimension: 2 });
                bounds.extend([None, None]);
            } else {
                factors.push(ManifoldFactor::Bounded {
                    bounds: vec![(lower, upper); decision.arity],
                });
                bounds.extend(vec![Some((lower, upper)); decision.arity]);
            }
        }
        Ok(Layout {
            manifold: ProductManifold::new(factors),
            bounds,
        })
    }

    fn assignment_of(&self, natural: &[f64]) -> Assignment {
        let mut assignment = Assignment::new();
        let mut offset = 0;
        for decision in &self.binding.decisions {
            assignment.insert(
                decision.id.clone(),
                natural[offset..offset + decision.arity].to_vec(),
            );
            offset += decision.arity;
        }
        assignment
    }

    fn natural_of(&self, assignment: &Assignment) -> Result<Vec<f64>> {
        let mut natural = Vec::new();
        for decision in &self.binding.decisions {
            let values = assignment.get(&decision.id).ok_or_else(|| {
                MantraError::Validation(format!("a start misses decision `{}`", decision.id))
            })?;
            if values.len() != decision.arity {
                return Err(MantraError::Validation(format!(
                    "decision `{}` needs {} coordinate(s), a start has {}",
                    decision.id,
                    decision.arity,
                    values.len()
                )));
            }
            natural.extend_from_slice(values);
        }
        Ok(natural)
    }

    fn default_start(&self) -> Result<Assignment> {
        let mut assignment = Assignment::new();
        for decision in &self.binding.decisions {
            if decision.policy.is_some() {
                return Err(MantraError::Validation(format!(
                    "decision `{}` is a covariate policy: give an explicit start (`starts`)",
                    decision.id
                )));
            }
            let (lower, upper, initial) =
                decision.continuous.expect("checked by continuous_layout");
            assignment.insert(
                decision.id.clone(),
                vec![initial.unwrap_or(0.5 * (lower + upper)); decision.arity],
            );
        }
        Ok(assignment)
    }

    /// A covariate policy's resolved event value must stay inside the decision's declared domain.
    fn policy_range_violation(&self, assignment: &Assignment) -> Option<String> {
        for decision in &self.binding.decisions {
            let (Some(_), Some((lower, upper, _))) = (&decision.policy, decision.continuous) else {
                continue;
            };
            let values = &assignment[&decision.id];
            for record in &decision.records {
                let (value, _) = decision.resolve_value(record, values);
                if !(value >= lower && value <= upper) {
                    return Some(format!(
                        "infeasible: policy `{}` resolves to {value} outside [{lower}, {upper}]",
                        decision.id
                    ));
                }
            }
        }
        None
    }

    fn coordinate_to_z(bound: Option<(f64, f64)>, x: f64) -> f64 {
        match bound {
            Some((l, u)) => {
                let s = ((x - l) / (u - l)).clamp(1e-9, 1.0 - 1e-9);
                (s / (1.0 - s)).ln()
            }
            None => x,
        }
    }

    pub(crate) fn optimize(
        &self,
        spec: &OptimizeSpec,
    ) -> Result<(Vec<CandidateResult>, Selection, OptimizationResult)> {
        if matches!(self.request.combination, Combination::Lexicographic) {
            return Err(unsupported(
                "`optimize` scalarises the objectives; lexicographic and Pareto search over \
continuous decisions are issue #66 stage 6",
            ));
        }
        let layout = self.continuous_layout()?;
        let starts: Vec<Assignment> = if spec.starts.is_empty() {
            vec![self.default_start()?]
        } else {
            spec.starts.clone()
        };
        let (metric_name, metric_description, frame) = match spec.metric {
            DesignMetric::EuclideanChart => (
                "euclidean_chart",
                "G = I in the chart coordinates (log/logit of the natural domain)",
                MetricFrame::Chart,
            ),
            DesignMetric::TargetJacobianPullback { .. } => (
                "target_jacobian_pullback",
                "G = E[J_m^T W J_m] + ridge over the scaled target metrics of the objective and \
soft criteria (W = 1/scale^2, expectation over the declared realisations), pulled back to the chart",
                MetricFrame::Natural,
            ),
            DesignMetric::ObjectiveGaussNewton { .. } => (
                "objective_gauss_newton",
                "the positive-semidefinite Gauss-Newton curvature of the declared least-squares \
target loss, pulled back to the chart",
                MetricFrame::Natural,
            ),
        };
        let ridge = match spec.metric {
            DesignMetric::EuclideanChart => 1e-12,
            DesignMetric::TargetJacobianPullback { ridge }
            | DesignMetric::ObjectiveGaussNewton { ridge } => ridge,
        };
        let config = RtrCoreConfig {
            max_iterations: spec.max_iterations,
            gradient_tolerance: spec.gradient_tolerance,
            metric_ridge: ridge,
            metric_frame: frame,
            ..RtrCoreConfig::default()
        };
        let coordinates = self.coordinates();
        let mut candidates = Vec::new();
        let mut results = Vec::new();
        let mut any_fallback = false;
        for (index, start) in starts.iter().enumerate() {
            let natural = self.natural_of(start)?;
            let z: Vec<f64> = natural
                .iter()
                .zip(&layout.bounds)
                .map(|(x, b)| Self::coordinate_to_z(*b, *x))
                .collect();
            let start_point = ProductPoint::from_coordinates(&layout.manifold, &z)?;
            let mut objective = DesignObjective {
                ctx: self,
                spec,
                bounds: &layout.bounds,
                evaluations: 0,
                fallback: false,
            };
            let outcome =
                minimize_on_manifold(&layout.manifold, &mut objective, &start_point, &config)?;
            any_fallback |= objective.fallback;
            let final_point = self.assignment_of(&outcome.natural);
            let candidate = self.evaluate_candidate(candidates.len(), final_point.clone());
            let active_constraints = candidate
                .criteria
                .iter()
                .filter(|c| c.role == Role::HardConstraint)
                .filter(|c| match (c.margin, c.bound) {
                    (Some(margin), Some(bound)) => margin.abs() <= 1e-6 * bound.abs().max(1.0),
                    _ => false,
                })
                .map(|c| c.id.clone())
                .collect();
            let constraint_limited = outcome.reason == RtrCoreReason::RadiusCollapsed
                && outcome.iterations.iter().any(|i| {
                    i.rho.is_none()
                        && i.note
                            .as_deref()
                            .is_some_and(|n| n.starts_with("infeasible"))
                });
            results.push(StartResult {
                index,
                start: start.clone(),
                final_point,
                candidate: candidate.index,
                cost: Some(outcome.value).filter(|v| v.is_finite()),
                recheck_cost: candidate.cost,
                converged: outcome.converged,
                reason: outcome.reason,
                detail: outcome.detail.clone(),
                gradient_norm: outcome.gradient_norm,
                evaluations: outcome.evaluations,
                hessian_model_used: match (spec.hessian, objective.fallback) {
                    (HessianModel::FiniteDifferenceOfGradient, _) => {
                        "finite_difference_of_gradient".into()
                    }
                    (HessianModel::GaussNewton, false) => "gauss_newton".into(),
                    (HessianModel::GaussNewton, true) => "gauss_newton_with_metric_fallback".into(),
                },
                active_bounds: outcome
                    .active_bounds
                    .iter()
                    .map(|bound| ActiveDecisionBound {
                        decision: coordinates[bound.coordinate].decision.clone(),
                        component: coordinates[bound.coordinate].component.clone(),
                        bound: bound.bound.clone(),
                        value: bound.value,
                        gradient: bound.gradient,
                    })
                    .collect(),
                active_constraints,
                constraint_limited,
                iterations: outcome.iterations,
            });
            candidates.push(candidate);
        }
        let selection = select(self, &candidates);
        let best_start = selection.selected;
        let scan_check = match &spec.verify_scan {
            Some(scan) => {
                let (scan_candidates, scan_selection) = self.scan(scan)?;
                let best = scan_selection
                    .selected
                    .map(|index| scan_candidates[index].clone());
                let optimum_cost = best_start.and_then(|i| candidates[i].cost);
                let scan_cost = best.as_ref().and_then(|c| c.cost);
                Some(ScanCheck {
                    points: scan_candidates.len(),
                    best_scan_point: best
                        .as_ref()
                        .map(|c| c.assignment.clone())
                        .unwrap_or_default(),
                    best_scan_cost: scan_cost,
                    optimum_cost,
                    optimum_at_least_as_good: match (optimum_cost, scan_cost) {
                        (Some(o), Some(s)) => o <= s + 1e-9 * s.abs().max(1.0),
                        (Some(_), None) => true,
                        _ => false,
                    },
                    feasible_points: scan_candidates
                        .iter()
                        .filter(|c| c.status == CandidateStatus::Evaluated && c.feasible)
                        .count(),
                })
            }
            None => None,
        };
        Ok((
            candidates,
            selection,
            OptimizationResult {
                metric: metric_name.into(),
                metric_description: metric_description.into(),
                hessian_model: match spec.hessian {
                    HessianModel::GaussNewton => "gauss_newton".into(),
                    HessianModel::FiniteDifferenceOfGradient => {
                        "finite_difference_of_gradient".into()
                    }
                },
                coordinates,
                starts: results,
                best_start,
                scan_check,
                note: format!(
                    "Riemannian trust region in the chart of a product manifold built from the \
declared domains; the gradient is the certified forward-mode decision gradient (stage 3); a hard \
constraint is a trial-acceptance condition, never a hidden penalty.{}",
                    if any_fallback {
                        " Some objective criterion has no Gauss-Newton form and used the metric as \
its curvature."
                    } else {
                        ""
                    }
                ),
            },
        ))
    }

    /// A tensor-grid scan of the continuous box through the ordinary candidate evaluator.
    pub(crate) fn scan(&self, spec: &ScanSpec) -> Result<(Vec<CandidateResult>, Selection)> {
        let layout = self.continuous_layout()?;
        if spec.points_per_axis < 2 {
            return Err(MantraError::Validation(
                "`points_per_axis` must be at least 2".into(),
            ));
        }
        if layout.bounds.iter().any(Option::is_none) {
            return Err(unsupported(
                "a covariate policy's coefficients have no declared box to scan",
            ));
        }
        let dimension = layout.bounds.len();
        let total = spec
            .points_per_axis
            .checked_pow(dimension as u32)
            .filter(|t| *t <= spec.max_candidates)
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "the scan grid has {}^{dimension} points, above `max_candidates` = {}",
                    spec.points_per_axis, spec.max_candidates
                ))
            })?;
        let mut candidates = Vec::with_capacity(total);
        for n in 0..total {
            let mut rest = n;
            let mut natural = vec![0.0; dimension];
            for axis in (0..dimension).rev() {
                let (l, u) = layout.bounds[axis].expect("checked above");
                let k = rest % spec.points_per_axis;
                rest /= spec.points_per_axis;
                natural[axis] = l + (u - l) * k as f64 / (spec.points_per_axis - 1) as f64;
            }
            candidates.push(self.evaluate_candidate(n, self.assignment_of(&natural)));
        }
        let selection = select(self, &candidates);
        Ok((candidates, selection))
    }
}

struct DesignObjective<'a, 'b> {
    ctx: &'a Context<'b>,
    spec: &'a OptimizeSpec,
    bounds: &'a [Option<(f64, f64)>],
    evaluations: usize,
    fallback: bool,
}

/// One point's cost, its gradient (when every needed criterion is differentiable) and the
/// Gauss-Newton curvature and metric matrices.
struct CostData {
    cost: Option<f64>,
    feasible: bool,
    gradient: Vec<f64>,
    gauss_newton: Option<Vec<Vec<f64>>>,
    pullback: Option<Vec<Vec<f64>>>,
    objective_metric: Option<Vec<Vec<f64>>>,
    note: Option<String>,
}

fn outer(a: &[f64], b: &[f64], scale: f64, into: &mut [Vec<f64>]) {
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            into[i][j] += scale * x * y;
        }
    }
}

impl DesignObjective<'_, '_> {
    fn cost_data(&self, natural: &[f64]) -> CostData {
        let ctx = self.ctx;
        let empty = |note: String, feasible: bool| CostData {
            cost: None,
            feasible,
            gradient: Vec::new(),
            gauss_newton: None,
            pullback: None,
            objective_metric: None,
            note: Some(note),
        };
        let point = ctx.assignment_of(natural);
        if let Some(message) = ctx.policy_range_violation(&point) {
            return empty(message, false);
        }
        let evaluated = match ctx.evaluate_point(&point) {
            Ok(evaluated) => evaluated,
            Err(error) => return empty(format!("candidate not evaluable: {error}"), false),
        };
        let d = evaluated.dimension;
        let mut cost = 0.0;
        let mut gradient = vec![0.0; d];
        let mut gradient_ok = true;
        let mut note = None;
        let mut feasible = true;
        let mut gauss_newton = vec![vec![0.0; d]; d];
        let mut have_gn = false;
        let mut pullback = vec![vec![0.0; d]; d];
        let mut have_pullback = false;
        let mut objective_metric = vec![vec![0.0; d]; d];
        let mut have_objective_metric = false;
        let weighted = matches!(ctx.request.combination, Combination::Weighted);
        for (index, (spec, result)) in ctx
            .request
            .criteria
            .iter()
            .zip(&evaluated.criteria)
            .enumerate()
        {
            if let Some(reason) = &result.not_evaluable {
                return empty(
                    format!(
                        "infeasible: criterion `{}` not evaluable: {reason}",
                        spec.id
                    ),
                    false,
                );
            }
            let (status, grad, reason) = &evaluated.gradients[index];
            let value = result.value.unwrap_or(f64::NAN);
            match spec.role {
                Role::HardConstraint => {
                    if result.satisfied != Some(true) {
                        feasible = false;
                        note.get_or_insert(format!(
                            "infeasible: hard constraint `{}` violated (margin {:?})",
                            spec.id, result.margin
                        ));
                    }
                }
                Role::Report => {}
                Role::Objective | Role::SoftConstraint => {
                    let objective = spec.role == Role::Objective;
                    let coefficient = if objective {
                        let sign = match crate::evaluate::objective_direction(spec) {
                            Direction::Minimize => 1.0,
                            Direction::Maximize => -1.0,
                        };
                        sign * if weighted {
                            spec.weight.unwrap_or(1.0) / spec.scale.unwrap_or(1.0)
                        } else {
                            1.0
                        }
                    } else {
                        // A soft constraint adds `weight * violation / scale`.
                        let (Some(relation), Some(bound)) = (spec.relation, spec.bound) else {
                            continue;
                        };
                        let violation = relation.violation(value, bound);
                        cost += result.penalty.unwrap_or(0.0);
                        if violation > 0.0 {
                            let sign = match relation {
                                Relation::GreaterEqual => -1.0,
                                Relation::LessEqual => 1.0,
                            };
                            let c = sign * spec.weight.unwrap_or(0.0) / spec.scale.unwrap_or(1.0);
                            if *status == SensitivityStatus::Differentiable {
                                for (total, g) in gradient.iter_mut().zip(grad) {
                                    *total += c * g;
                                }
                            } else {
                                gradient_ok = false;
                                note.get_or_insert(format!(
                                    "criterion `{}` is not differentiable: {}",
                                    spec.id,
                                    reason.clone().unwrap_or_default()
                                ));
                            }
                        } else if relation.margin(value, bound).abs() < 1e-12 {
                            gradient_ok = false;
                            note.get_or_insert(format!(
                                "soft constraint `{}` sits exactly on its bound (a kink)",
                                spec.id
                            ));
                        }
                        // The metric sees the soft criterion's rows too.
                        if let Some(rows) = &evaluated.rows[index] {
                            let w = 1.0 / spec.scale.unwrap_or(1.0).powi(2);
                            for (_, g) in rows {
                                outer(g, g, w / rows.len() as f64, &mut pullback);
                            }
                            have_pullback = true;
                        }
                        continue;
                    };
                    cost += coefficient * value;
                    if *status == SensitivityStatus::Differentiable {
                        for (total, g) in gradient.iter_mut().zip(grad) {
                            *total += coefficient * g;
                        }
                    } else {
                        gradient_ok = false;
                        note.get_or_insert(format!(
                            "criterion `{}` is not differentiable: {}",
                            spec.id,
                            reason.clone().unwrap_or_default()
                        ));
                    }
                    if let Some(rows) = &evaluated.rows[index] {
                        let w = 1.0 / spec.scale.unwrap_or(1.0).powi(2);
                        for (_, g) in rows {
                            outer(g, g, w / rows.len() as f64, &mut pullback);
                        }
                        have_pullback = true;
                        if let CStat::TargetLoss {
                            error,
                            target,
                            reduction,
                            ..
                        } = &ctx.criteria[index].stat
                        {
                            let n = rows.len() as f64;
                            let mut s = vec![vec![0.0; d]; d];
                            for (m, g) in rows {
                                let d_error = match error {
                                    ErrorKind::Absolute => 1.0,
                                    ErrorKind::Relative => 1.0 / target,
                                    ErrorKind::LogRatio => 1.0 / m,
                                };
                                let de: Vec<f64> = g.iter().map(|x| x * d_error).collect();
                                outer(&de, &de, 1.0 / n, &mut s);
                            }
                            match reduction {
                                ErrorReduction::MeanSquaredError => {
                                    for i in 0..d {
                                        for j in 0..d {
                                            gauss_newton[i][j] += coefficient * 2.0 * s[i][j];
                                            objective_metric[i][j] +=
                                                coefficient.abs() * 2.0 * s[i][j];
                                        }
                                    }
                                    have_gn = true;
                                    have_objective_metric = true;
                                }
                                ErrorReduction::Rmse if value > 0.0 => {
                                    for i in 0..d {
                                        for j in 0..d {
                                            gauss_newton[i][j] += coefficient
                                                * (s[i][j] / value - grad[i] * grad[j] / value);
                                            objective_metric[i][j] +=
                                                coefficient.abs() * s[i][j] / value;
                                        }
                                    }
                                    have_gn = true;
                                    have_objective_metric = true;
                                }
                                ErrorReduction::MeanAbsoluteError | ErrorReduction::Rmse => {
                                    for i in 0..d {
                                        for j in 0..d {
                                            objective_metric[i][j] += coefficient.abs() * s[i][j];
                                        }
                                    }
                                    have_objective_metric = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        CostData {
            cost: Some(cost),
            feasible,
            gradient: if gradient_ok { gradient } else { Vec::new() },
            gauss_newton: have_gn.then_some(gauss_newton),
            pullback: have_pullback.then_some(pullback),
            objective_metric: have_objective_metric.then_some(objective_metric),
            note,
        }
    }

    fn central_hessian(&self, natural: &[f64], base: &CostData) -> Option<Vec<Vec<f64>>> {
        let n = natural.len();
        let mut hessian = vec![vec![0.0; n]; n];
        for j in 0..n {
            let (lo, hi) = match self.bounds[j] {
                Some((l, u)) => (l, u),
                None => (f64::NEG_INFINITY, f64::INFINITY),
            };
            let h = match self.bounds[j] {
                Some((l, u)) => 1e-5 * (u - l),
                None => 1e-5 * (1.0 + natural[j].abs()),
            };
            let (xp, xm) = ((natural[j] + h).min(hi), (natural[j] - h).max(lo));
            if xp <= xm {
                return None;
            }
            let at = |x: f64| {
                let mut moved = natural.to_vec();
                moved[j] = x;
                self.cost_data(&moved)
            };
            let (up, down) = (at(xp), at(xm));
            let (gp, gm) = (
                if up.gradient.is_empty() {
                    &base.gradient
                } else {
                    &up.gradient
                },
                if down.gradient.is_empty() {
                    &base.gradient
                } else {
                    &down.gradient
                },
            );
            if up.gradient.is_empty() || down.gradient.is_empty() || !up.feasible && !down.feasible
            {
                return None;
            }
            for i in 0..n {
                hessian[i][j] = (gp[i] - gm[i]) / (xp - xm);
            }
        }
        for i in 0..n {
            for j in 0..i {
                let mean = 0.5 * (hessian[i][j] + hessian[j][i]);
                hessian[i][j] = mean;
                hessian[j][i] = mean;
            }
        }
        Some(hessian)
    }
}

impl ManifoldObjective for DesignObjective<'_, '_> {
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
        self.evaluations += 1;
        let data = self.cost_data(natural);
        let mut hessian = None;
        let mut metric = match self.spec.metric {
            DesignMetric::EuclideanChart => None,
            DesignMetric::TargetJacobianPullback { .. } => data.pullback.clone(),
            DesignMetric::ObjectiveGaussNewton { .. } => data.objective_metric.clone(),
        };
        if metric.is_none() && !matches!(self.spec.metric, DesignMetric::EuclideanChart) {
            // No criterion offers this metric's rows: fall back to the other named source, never
            // to an unnamed one.
            metric = data
                .pullback
                .clone()
                .or_else(|| data.objective_metric.clone());
        }
        if data.cost.is_some() && data.feasible && !data.gradient.is_empty() {
            match self.spec.hessian {
                HessianModel::GaussNewton => match &data.gauss_newton {
                    Some(h) => hessian = Some(h.clone()),
                    None => self.fallback = true,
                },
                HessianModel::FiniteDifferenceOfGradient => {
                    hessian = self.central_hessian(natural, &data);
                }
            }
        }
        Ok(ObjectiveEvaluation {
            value: data.cost,
            feasible: data.feasible,
            gradient: data.gradient,
            hessian,
            metric,
            note: data.note,
        })
    }
}

/// Reserved for the DecisionDomain reference in docs.
#[allow(dead_code)]
fn _domain_marker(_: &DecisionDomain) {}
