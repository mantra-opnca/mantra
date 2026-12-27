//! Geometry-aware continuous optimization and the scan comparator (issue #66, stage 4).
//!
//! The decision coordinates form a product manifold built from the declared domains (a bounded
//! logit chart per continuous coordinate, a real chart per covariate-policy coefficient). The
//! objective, its exact gradient (stage 3), a named Hessian model and a named metric are handed to
//! the objective-generic trust-region core in `mantra-fit::rtr_core`; the population fitter is not
//! involved and no decision is ever a model parameter. A hard constraint is a trial-acceptance
//! condition, never a hidden penalty; a soft constraint contributes its declared penalty.

#![allow(clippy::needless_range_loop)]

use crate::evaluate::{enumerate_assignments, select, CStat, Context};
use crate::report::{
    ActiveDecisionBound, Assignment, CandidateResult, CandidateStatus, DecisionGrid,
    DecisionGridAxis, LevelResult, OptimizationResult, ScanCheck, Selection, StartResult,
    DECISION_GRID_ORDER,
};
use crate::request::{
    Combination, DesignMetric, Direction, ErrorKind, ErrorReduction, HessianModel, OptimizeSpec,
    Relation, Role, ScanSpec,
};
use mantra_engine::derived_metrics::SensitivityStatus;
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, MetricFrame, ObjectiveEvaluation, RtrCoreConfig,
    RtrCoreReason,
};
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_types::math;
use mantra_types::{MantraError, Result};

fn unsupported(message: impl Into<String>) -> MantraError {
    MantraError::Unsupported(message.into())
}

/// The continuous (free) coordinates of a request: the product manifold, each coordinate's box and
/// its index in the full coordinate vector. Discrete decisions are outer branches, never free.
pub(crate) struct Layout {
    pub(crate) manifold: ProductManifold,
    /// `(lower, upper)` per free coordinate for a bounded one, `None` for a real one.
    bounds: Vec<Option<(f64, f64)>>,
    /// Index of each free coordinate in the full coordinate vector.
    pub(crate) free: Vec<usize>,
}

/// How the objective is presented to the trust region.
#[derive(Clone)]
enum Mode {
    /// The request's combination (`constrained_objective` or `weighted`).
    Combined,
    /// One priority level of a lexicographic search: minimise criterion `active` subject to the
    /// earlier levels' costs staying under their caps (`criterion index, cap`).
    Level {
        active: usize,
        first: bool,
        caps: Vec<(usize, f64)>,
    },
}

/// One outer branch: fixed discrete choices, and (with `fit_cutpoints`) fixed cutpoints.
pub(crate) struct Branch {
    pub(crate) frozen: Assignment,
    cutpoints: Option<Vec<f64>>,
}

impl Context<'_> {
    pub(crate) fn free_layout(&self) -> Result<Layout> {
        let mut factors = Vec::new();
        let mut bounds = Vec::new();
        let mut free = Vec::new();
        let mut offset = 0;
        for decision in &self.binding.decisions {
            if let Some((lower, upper, _)) = decision.continuous {
                if decision.policy.is_some() {
                    factors.push(ManifoldFactor::Real { dimension: 2 });
                    bounds.extend([None, None]);
                } else {
                    factors.push(ManifoldFactor::Bounded {
                        bounds: vec![(lower, upper); decision.arity],
                    });
                    bounds.extend(vec![Some((lower, upper)); decision.arity]);
                }
                free.extend(offset..offset + decision.arity);
            }
            offset += decision.arity;
        }
        if factors.is_empty() {
            return Err(MantraError::Validation(
                "no decision has a continuous domain: there is nothing to optimize or scan; use \
`enumerate` for discrete decisions"
                    .into(),
            ));
        }
        Ok(Layout {
            manifold: ProductManifold::new(factors),
            bounds,
            free,
        })
    }

    fn discrete_arities(&self) -> Vec<(String, usize, Vec<f64>)> {
        self.binding
            .decisions
            .iter()
            .filter(|d| d.continuous.is_none())
            .map(|d| (d.id.clone(), d.arity, d.values.clone()))
            .collect()
    }

    /// The full assignment from the free coordinates and a branch's fixed discrete choices.
    pub(crate) fn assemble(&self, frozen: &Assignment, free_values: &[f64]) -> Assignment {
        let mut assignment = Assignment::new();
        let mut cursor = 0;
        for decision in &self.binding.decisions {
            if decision.continuous.is_some() {
                assignment.insert(
                    decision.id.clone(),
                    free_values[cursor..cursor + decision.arity].to_vec(),
                );
                cursor += decision.arity;
            } else {
                assignment.insert(decision.id.clone(), frozen[&decision.id].clone());
            }
        }
        assignment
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

    pub(crate) fn natural_of(&self, assignment: &Assignment) -> Result<Vec<f64>> {
        let mut natural = Vec::new();
        for decision in &self.binding.decisions {
            let values = assignment.get(&decision.id).ok_or_else(|| {
                MantraError::Validation(format!("a point misses decision `{}`", decision.id))
            })?;
            if values.len() != decision.arity {
                return Err(MantraError::Validation(format!(
                    "decision `{}` needs {} coordinate(s), a point has {}",
                    decision.id,
                    decision.arity,
                    values.len()
                )));
            }
            natural.extend_from_slice(values);
        }
        Ok(natural)
    }

    /// The free coordinates of a start (continuous decisions only; a discrete entry is ignored).
    pub(crate) fn free_of_start(&self, start: &Assignment) -> Result<Vec<f64>> {
        let mut free = Vec::new();
        for decision in &self.binding.decisions {
            if decision.continuous.is_none() {
                continue;
            }
            let values = start.get(&decision.id).ok_or_else(|| {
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
            free.extend_from_slice(values);
        }
        Ok(free)
    }

    pub(crate) fn default_start(&self) -> Result<Assignment> {
        let mut assignment = Assignment::new();
        for decision in &self.binding.decisions {
            let Some((lower, upper, initial)) = decision.continuous else {
                continue;
            };
            if decision.policy.is_some() {
                return Err(MantraError::Validation(format!(
                    "decision `{}` is a covariate policy: give an explicit start (`starts`)",
                    decision.id
                )));
            }
            assignment.insert(
                decision.id.clone(),
                vec![initial.unwrap_or(0.5 * (lower + upper)); decision.arity],
            );
        }
        Ok(assignment)
    }

    /// A covariate policy's resolved event value must stay inside the decision's declared domain.
    pub(crate) fn policy_range_violation(&self, assignment: &Assignment) -> Option<String> {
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
                math::ln(s / (1.0 - s))
            }
            None => x,
        }
    }

    /// Outer branches: every discrete assignment, and with `fit_cutpoints` every admissible
    /// cutpoint subset. A branch with cutpoints carries its own re-bound request.
    pub(crate) fn branches(
        &self,
        spec: &OptimizeSpec,
    ) -> Result<(Vec<Branch>, Vec<Option<crate::request::DecisionRequest>>)> {
        let discrete = enumerate_assignments(&self.discrete_arities(), spec.max_branches)?;
        let mut branches = Vec::new();
        let mut requests = Vec::new();
        match &spec.fit_cutpoints {
            None => {
                for frozen in discrete {
                    branches.push(Branch {
                        frozen,
                        cutpoints: None,
                    });
                    requests.push(None);
                }
            }
            Some(search) => {
                let variable = self
                    .request
                    .decisions
                    .iter()
                    .find(|d| d.id == search.decision)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "`fit_cutpoints` names unknown decision `{}`",
                            search.decision
                        ))
                    })?;
                let bands = variable.bands.as_ref().ok_or_else(|| {
                    MantraError::Validation(format!(
                        "decision `{}` has no `bands`, so it has no cutpoints to fit",
                        search.decision
                    ))
                })?;
                if search.min_group_size == 0 {
                    return Err(MantraError::Validation(
                        "`min_group_size` must be at least 1".into(),
                    ));
                }
                let covariates =
                    crate::bind::subject_covariate_values(self.template, &bands.covariate)?;
                let mut edges: Vec<f64> = if search.cutpoint_candidates.is_empty() {
                    let mut all: Vec<f64> = covariates.values().copied().collect();
                    all.sort_by(f64::total_cmp);
                    all.dedup();
                    all.into_iter().skip(1).collect()
                } else {
                    search.cutpoint_candidates.clone()
                };
                edges.sort_by(f64::total_cmp);
                edges.dedup();
                let k = bands.band_count();
                let mut subsets = Vec::new();
                for combo in crate::factor::combinations(edges.len(), k - 1) {
                    let cutpoints: Vec<f64> = combo.iter().map(|i| edges[*i]).collect();
                    let probe = crate::request::OrderedBands {
                        covariate: bands.covariate.clone(),
                        cutpoints: cutpoints.clone(),
                    };
                    let mut sizes = vec![0usize; k];
                    for cov in covariates.values() {
                        sizes[probe.band_of(*cov)] += 1;
                    }
                    if sizes.iter().all(|s| *s >= search.min_group_size) {
                        subsets.push(cutpoints);
                    }
                }
                if subsets.is_empty() {
                    return Err(MantraError::Validation(
                        "no cutpoint subset satisfies `min_group_size`".into(),
                    ));
                }
                if subsets.len().saturating_mul(discrete.len()) > spec.max_branches {
                    return Err(MantraError::Validation(format!(
                        "{} cutpoint subsets x {} discrete branches exceed `max_branches` = {}",
                        subsets.len(),
                        discrete.len(),
                        spec.max_branches
                    )));
                }
                for cutpoints in subsets {
                    for frozen in &discrete {
                        branches.push(Branch {
                            frozen: frozen.clone(),
                            cutpoints: Some(cutpoints.clone()),
                        });
                        requests.push(Some(crate::factor::with_cutpoints(
                            self.request,
                            &search.decision,
                            cutpoints.clone(),
                        )));
                    }
                }
            }
        }
        Ok((branches, requests))
    }

    fn lexicographic_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = self
            .request
            .criteria
            .iter()
            .enumerate()
            .filter(|(_, c)| c.role == Role::Objective)
            .map(|(i, _)| i)
            .collect();
        order.sort_by_key(|i| self.request.criteria[*i].priority.unwrap_or(u32::MAX));
        order
    }

    pub(crate) fn optimize(
        &self,
        spec: &OptimizeSpec,
    ) -> Result<(Vec<CandidateResult>, Selection, OptimizationResult)> {
        if matches!(self.request.combination, Combination::Pareto) {
            return Err(unsupported(
                "`pareto` describes a front, which `optimize` (a single trust-region run) does not \
trace: use `pareto_optimize` to approximate the front, `scan` or `enumerate` for a finite set, or a \
`weighted` combination to optimize one point",
            ));
        }
        let lexicographic = matches!(self.request.combination, Combination::Lexicographic);
        let order = self.lexicographic_order();
        if lexicographic {
            for (position, index) in order.iter().enumerate() {
                let tolerance = self.request.criteria[*index].tie_tolerance.unwrap_or(0.0);
                if position + 1 < order.len()
                    && tolerance.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
                {
                    return Err(MantraError::Validation(format!(
                        "a continuous lexicographic search needs a positive `tie_tolerance` on \
every non-final objective: `{}` has none, so its feasible set would be a single point",
                        self.request.criteria[*index].id
                    )));
                }
            }
        }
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
        let starts: Vec<Assignment> = if spec.starts.is_empty() {
            vec![self.default_start()?]
        } else {
            spec.starts.clone()
        };
        let (branches, requests) = self.branches(spec)?;
        // Contexts re-bound to each branch's cutpoints (the plain context when none).
        let rebound: Vec<Option<Context<'_>>> = requests
            .iter()
            .map(|request| request.as_ref().map(|r| self.rebind(r)).transpose())
            .collect::<Result<_>>()?;
        let mut candidates: Vec<CandidateResult> = Vec::new();
        let mut results = Vec::new();
        let mut any_fallback = false;
        for (branch, ctx_b) in branches.iter().zip(&rebound) {
            let ctx_b: &Context<'_> = ctx_b.as_ref().unwrap_or(self);
            let layout = ctx_b.free_layout()?;
            for start in &starts {
                let free_start = ctx_b.free_of_start(start)?;
                let mut z: Vec<f64> = free_start
                    .iter()
                    .zip(&layout.bounds)
                    .map(|(x, b)| Self::coordinate_to_z(*b, *x))
                    .collect();
                let levels_to_run: Vec<Mode> = if lexicographic {
                    Vec::new()
                } else {
                    vec![Mode::Combined]
                };
                let mut level_results = Vec::new();
                let mut caps: Vec<(usize, f64)> = Vec::new();
                let mut outcome = None;
                let mut fallback_here = false;
                let mut last_objective_cost = None;
                let steps: Vec<Mode> = if lexicographic {
                    order
                        .iter()
                        .enumerate()
                        .map(|(position, index)| Mode::Level {
                            active: *index,
                            first: position == 0,
                            caps: Vec::new(),
                        })
                        .collect()
                } else {
                    levels_to_run
                };
                let mut evaluations = 0;
                for (position, step) in steps.iter().enumerate() {
                    let mode = match step {
                        Mode::Level { active, first, .. } => Mode::Level {
                            active: *active,
                            first: *first,
                            caps: caps.clone(),
                        },
                        other => other.clone(),
                    };
                    let start_point = ProductPoint::from_coordinates(&layout.manifold, &z)?;
                    let mut objective = DesignObjective {
                        ctx: ctx_b,
                        spec,
                        layout: &layout,
                        frozen: &branch.frozen,
                        mode: mode.clone(),
                        evaluations: 0,
                        fallback: false,
                    };
                    let run = minimize_on_manifold(
                        &layout.manifold,
                        &mut objective,
                        &start_point,
                        &config,
                    )?;
                    evaluations += run.evaluations;
                    fallback_here |= objective.fallback;
                    if let Mode::Level { active, .. } = &mode {
                        let full =
                            ctx_b.natural_of(&ctx_b.assemble(&branch.frozen, &run.natural))?;
                        let cost = objective.cost_data(&full).objective_costs;
                        let level_cost = cost.iter().find(|(i, _)| i == active).map(|(_, c)| *c);
                        let spec_c = &self.request.criteria[*active];
                        level_results.push(LevelResult {
                            priority: spec_c.priority.unwrap_or(0),
                            criterion: spec_c.id.clone(),
                            cost: level_cost,
                            caps: caps
                                .iter()
                                .map(|(i, cap)| (self.request.criteria[*i].id.clone(), *cap))
                                .collect(),
                            converged: run.converged,
                            reason: run.reason,
                            iterations: run.iterations.len(),
                        });
                        last_objective_cost = level_cost;
                        if let (Some(level_cost), true) = (level_cost, position + 1 < steps.len()) {
                            caps.push((*active, level_cost + spec_c.tie_tolerance.unwrap_or(0.0)));
                        }
                    }
                    let stop = matches!(
                        run.reason,
                        RtrCoreReason::InfeasibleStart | RtrCoreReason::NotDifferentiable
                    );
                    z = run
                        .natural
                        .iter()
                        .zip(&layout.bounds)
                        .map(|(x, b)| Self::coordinate_to_z(*b, *x))
                        .collect();
                    outcome = Some(run);
                    if stop {
                        break;
                    }
                }
                let outcome = outcome.expect("at least one level runs");
                any_fallback |= fallback_here;
                let final_point = ctx_b.assemble(&branch.frozen, &outcome.natural);
                let candidate = ctx_b.evaluate_candidate(candidates.len(), final_point.clone());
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
                let free_coordinates: Vec<_> = layout
                    .free
                    .iter()
                    .map(|i| coordinates[*i].clone())
                    .collect();
                results.push(StartResult {
                    index: results.len(),
                    branch: branch.frozen.clone(),
                    cutpoints: branch.cutpoints.clone(),
                    levels: level_results,
                    start: start.clone(),
                    final_point,
                    candidate: candidate.index,
                    cost: if lexicographic {
                        last_objective_cost
                    } else {
                        Some(outcome.value).filter(|v| v.is_finite())
                    },
                    recheck_cost: candidate
                        .cost
                        .or_else(|| candidate.cost_vector.last().copied()),
                    converged: outcome.converged,
                    reason: outcome.reason,
                    detail: outcome.detail.clone(),
                    gradient_norm: outcome.gradient_norm,
                    evaluations,
                    hessian_model_used: match (spec.hessian, fallback_here) {
                        (HessianModel::FiniteDifferenceOfGradient, _) => {
                            "finite_difference_of_gradient".into()
                        }
                        (HessianModel::GaussNewton, false) => "gauss_newton".into(),
                        (HessianModel::GaussNewton, true) => {
                            "gauss_newton_with_metric_fallback".into()
                        }
                    },
                    active_bounds: outcome
                        .active_bounds
                        .iter()
                        .map(|bound| ActiveDecisionBound {
                            decision: free_coordinates[bound.coordinate].decision.clone(),
                            component: free_coordinates[bound.coordinate].component.clone(),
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
declared domains; discrete decisions{} are outer branches, every one attempted and reported; the \
gradient is the certified forward-mode decision gradient (stage 3); a hard constraint is a \
trial-acceptance condition, never a hidden penalty.{}{}",
                    if spec.fit_cutpoints.is_some() {
                        " and cutpoint subsets"
                    } else {
                        ""
                    },
                    if lexicographic {
                        " Lexicographic levels are optimised in priority order, each under the earlier \
levels' cost plus their tie_tolerance as a feasibility cap."
                    } else {
                        ""
                    },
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

    /// The grid a tensor-grid `scan` with `declare_grid` spans (issue #372), in the order `scan`
    /// builds its candidates: the discrete assignments are the outer product (their slots first,
    /// the last fastest) and the continuous coordinates the inner one, each node computed by the
    /// same expression, so an axis value is its candidates' assignment to the bit. A covariate
    /// policy's coefficients never appear: `scan` refuses them, having no box to scan.
    pub(crate) fn scan_grid(&self, spec: &ScanSpec) -> Result<DecisionGrid> {
        let per_axis = match (spec.points_per_axis, &spec.scrambled_sobol) {
            (Some(n), None) => n,
            (_, Some(_)) => {
                return Err(MantraError::Validation(
                    "`declare_grid` writes a tensor grid's axes, and a `scrambled_sobol` scan's \
points are not a grid: declare `points_per_axis`"
                        .into(),
                ))
            }
            (None, None) => {
                return Err(MantraError::Validation(
                    "a scan names exactly one of `points_per_axis` and `scrambled_sobol`".into(),
                ))
            }
        };
        let declared = |id: &str| {
            self.request
                .decisions
                .iter()
                .find(|d| d.id == id)
                .expect("a bound decision is declared")
        };
        let mut axes = Vec::new();
        for (id, arity, values) in self.discrete_arities() {
            let decision = declared(&id);
            axes.extend((0..arity).map(|slot| DecisionGridAxis {
                decision: id.clone(),
                slot,
                kind: decision.kind,
                unit: Some(decision.unit.clone()),
                values: values.clone(),
            }));
        }
        for decision in &self.binding.decisions {
            let Some((l, u, _)) = decision.continuous else {
                continue;
            };
            if decision.policy.is_some() {
                return Err(unsupported(
                    "a covariate policy's coefficients have no declared box to scan",
                ));
            }
            let declared = declared(&decision.id);
            let values: Vec<f64> = (0..per_axis)
                .map(|k| l + (u - l) * k as f64 / (per_axis - 1) as f64)
                .collect();
            axes.extend((0..decision.arity).map(|slot| DecisionGridAxis {
                decision: decision.id.clone(),
                slot,
                kind: declared.kind,
                unit: Some(declared.unit.clone()),
                values: values.clone(),
            }));
        }
        Ok(DecisionGrid {
            order: DECISION_GRID_ORDER.to_string(),
            axes,
        })
    }

    /// A tensor-grid scan of the continuous box (times every discrete assignment) through the
    /// ordinary candidate evaluator.
    pub(crate) fn scan(&self, spec: &ScanSpec) -> Result<(Vec<CandidateResult>, Selection)> {
        let layout = self.free_layout()?;
        if layout.bounds.iter().any(Option::is_none) {
            return Err(unsupported(
                "a covariate policy's coefficients have no declared box to scan",
            ));
        }
        let dimension = layout.bounds.len();
        let discrete = enumerate_assignments(&self.discrete_arities(), spec.max_candidates)?;
        let per_assignment = match (spec.points_per_axis, &spec.scrambled_sobol) {
            (Some(_), Some(_)) | (None, None) => {
                return Err(MantraError::Validation(
                    "a scan names exactly one of `points_per_axis` and `scrambled_sobol`".into(),
                ))
            }
            (Some(n), None) => {
                if n < 2 {
                    return Err(MantraError::Validation(
                        "`points_per_axis` must be at least 2".into(),
                    ));
                }
                n.checked_pow(dimension as u32)
            }
            (None, Some(sobol)) => {
                if !(1..=24).contains(&sobol.log2_points) {
                    return Err(MantraError::Validation(
                        "`scrambled_sobol.log2_points` must be in 1..=24".into(),
                    ));
                }
                if dimension == 0 || dimension > mantra_explore::MAX_SOBOL_DIMENSIONS {
                    return Err(unsupported(format!(
                        "a Sobol' scan needs 1..={} continuous coordinates, got {dimension}",
                        mantra_explore::MAX_SOBOL_DIMENSIONS
                    )));
                }
                Some(1usize << sobol.log2_points)
            }
        };
        let grid = per_assignment
            .and_then(|g| g.checked_mul(discrete.len()))
            .filter(|t| *t <= spec.max_candidates)
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "the scan has more than `max_candidates` = {} points ({} discrete assignments, \
{dimension} continuous coordinates)",
                    spec.max_candidates,
                    discrete.len()
                ))
            })?;
        let points = grid / discrete.len().max(1);
        let mut assignments = Vec::with_capacity(grid);
        let sequence = match &spec.scrambled_sobol {
            Some(sobol) => Some(
                mantra_explore::ScrambledSobol::new(dimension, sobol.seed, 0, true)
                    .map_err(MantraError::Validation)?,
            ),
            None => None,
        };
        for frozen in &discrete {
            for n in 0..points {
                let mut free = vec![0.0; dimension];
                match (&sequence, spec.points_per_axis) {
                    (Some(sequence), _) => {
                        let u = sequence.point(n as u64);
                        for axis in 0..dimension {
                            let (l, up) = layout.bounds[axis].expect("checked above");
                            free[axis] = l + (up - l) * u[axis];
                        }
                    }
                    (None, Some(per_axis)) => {
                        let mut rest = n;
                        for axis in (0..dimension).rev() {
                            let (l, u) = layout.bounds[axis].expect("checked above");
                            let k = rest % per_axis;
                            rest /= per_axis;
                            free[axis] = l + (u - l) * k as f64 / (per_axis - 1) as f64;
                        }
                    }
                    (None, None) => unreachable!("validated above"),
                }
                assignments.push(self.assemble(frozen, &free));
            }
        }
        let candidates = if sequence.is_some() {
            // Independent points, collected by stable index. Candidates are the outer axis (each
            // evaluates its criteria over a simulated population), so they run on independent
            // workers within the requested thread count.
            mantra_exec::map_outer(
                mantra_exec::Axis::Candidate,
                self.policy.num_threads,
                assignments.len(),
                |index| self.evaluate_candidate(index, assignments[index].clone()),
            )?
        } else {
            // Issue #76: the grid's candidates are counted here, as `map_outer` counts a sequence's.
            let done = mantra_exec::progress::counter(
                mantra_exec::progress::Unit::Axis(mantra_exec::Axis::Candidate),
                Some(assignments.len()),
            );
            assignments
                .into_iter()
                .enumerate()
                .map(|(index, assignment)| {
                    let candidate = mantra_exec::progress::nested(|| {
                        self.evaluate_candidate(index, assignment)
                    });
                    done.tick();
                    candidate
                })
                .collect()
        };
        let selection = select(self, &candidates);
        Ok((candidates, selection))
    }
}

/// The natural-coordinate derivatives of the request's combined cost at one point (issue #66, the
/// delta covariance): the full gradient (`None` when some criterion is not differentiable there) and
/// the central-difference Hessian over the free coordinates.
pub(crate) struct CostDerivatives {
    /// Index of each free coordinate in the full coordinate vector.
    pub free: Vec<usize>,
    pub gradient: Option<Vec<f64>>,
    pub hessian: Option<Vec<Vec<f64>>>,
}

impl Context<'_> {
    /// The combined cost's gradient (and, with `with_hessian`, its finite-difference Hessian) at
    /// `assignment` in this context, over a request with no discrete branch. The same
    /// `DesignObjective` arithmetic the optimizer itself steps with, so nothing is re-derived.
    pub(crate) fn cost_derivatives(
        &self,
        spec: &OptimizeSpec,
        assignment: &Assignment,
        with_hessian: bool,
    ) -> Result<CostDerivatives> {
        let layout = self.free_layout()?;
        let (branches, requests) = self.branches(spec)?;
        if branches.len() != 1 || requests.iter().any(Option::is_some) {
            return Err(unsupported(
                "cost derivatives need one branch: no discrete decision and no fitted cutpoints",
            ));
        }
        let objective = DesignObjective {
            ctx: self,
            spec,
            layout: &layout,
            frozen: &branches[0].frozen,
            mode: Mode::Combined,
            evaluations: 0,
            fallback: false,
        };
        let natural = self.natural_of(assignment)?;
        let data = objective.cost_data(&natural);
        let gradient = (!data.gradient.is_empty()).then(|| data.gradient.clone());
        let hessian = if with_hessian {
            gradient.as_ref().and_then(|full| {
                let free_values = self.free_of_start(assignment).ok()?;
                let free_gradient: Vec<f64> = layout.free.iter().map(|i| full[*i]).collect();
                objective.central_hessian(&free_values, &free_gradient)
            })
        } else {
            None
        };
        Ok(CostDerivatives {
            free: layout.free.clone(),
            gradient,
            hessian,
        })
    }
}

struct DesignObjective<'a, 'b> {
    ctx: &'a Context<'b>,
    spec: &'a OptimizeSpec,
    layout: &'a Layout,
    frozen: &'a Assignment,
    mode: Mode,
    evaluations: usize,
    fallback: bool,
}

/// One point's cost, its gradient (when every needed criterion is differentiable) and the
/// Gauss-Newton curvature and metric matrices, all in the *full* coordinate vector.
struct CostData {
    cost: Option<f64>,
    feasible: bool,
    gradient: Vec<f64>,
    gauss_newton: Option<Vec<Vec<f64>>>,
    pullback: Option<Vec<Vec<f64>>>,
    objective_metric: Option<Vec<Vec<f64>>>,
    /// The signed cost of each objective criterion (`criterion index, cost`), the first priority
    /// level's including the soft penalties.
    objective_costs: Vec<(usize, f64)>,
    note: Option<String>,
    /// The evaluation was refused as unsupported (a model this path cannot differentiate, such
    /// as one whose dynamics read a clock, issue #303): the search fails by name, never records
    /// the start as a candidate it could not move.
    refusal: Option<String>,
}

fn outer(a: &[f64], b: &[f64], scale: f64, into: &mut [Vec<f64>]) {
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            into[i][j] += scale * x * y;
        }
    }
}

fn restrict_matrix(matrix: &[Vec<f64>], free: &[usize]) -> Vec<Vec<f64>> {
    free.iter()
        .map(|i| free.iter().map(|j| matrix[*i][*j]).collect())
        .collect()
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
            objective_costs: Vec::new(),
            note: Some(note),
            refusal: None,
        };
        let point = ctx.assignment_of(natural);
        if let Some(message) = ctx.policy_range_violation(&point) {
            return empty(message, false);
        }
        let evaluated = match ctx.evaluate_point(&point) {
            Ok(evaluated) => evaluated,
            Err(MantraError::Unsupported(reason)) => {
                let mut data = empty(format!("candidate not evaluable: {reason}"), false);
                data.refusal = Some(reason);
                return data;
            }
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
        // Soft penalties: they belong to the combined cost / the first priority level only.
        let penalty_total: f64 = ctx
            .request
            .criteria
            .iter()
            .zip(&evaluated.criteria)
            .filter(|(spec, _)| spec.role == Role::SoftConstraint)
            .map(|(_, result)| result.penalty.unwrap_or(0.0))
            .sum();
        let first_objective = ctx.lexicographic_order().first().copied();
        let mut objective_costs = Vec::new();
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
                    if objective {
                        let sign = match crate::evaluate::objective_direction(spec) {
                            Direction::Minimize => 1.0,
                            Direction::Maximize => -1.0,
                        };
                        let own = sign * value
                            + if Some(index) == first_objective {
                                penalty_total
                            } else {
                                0.0
                            };
                        objective_costs.push((index, own));
                        if let Mode::Level { active, caps, .. } = &self.mode {
                            if let Some((_, cap)) = caps.iter().find(|(i, _)| *i == index) {
                                if own > *cap {
                                    feasible = false;
                                    note.get_or_insert(format!(
                                        "infeasible: earlier priority level `{}` exceeds its cap \
({own} > {cap})",
                                        spec.id
                                    ));
                                }
                            }
                            if index != *active {
                                continue;
                            }
                        }
                    } else if let Mode::Level { first, .. } = &self.mode {
                        if !*first {
                            continue;
                        }
                    }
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
                            let total: f64 = rows.iter().map(|(_, _, r)| r).sum();
                            for (_, g, r) in rows {
                                outer(g, g, w * r / total, &mut pullback);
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
                        // Each row's weight (issue #452: its VP's, relative to the largest; one
                        // otherwise): the pullback is `sum r J'J / sum r`.
                        let total: f64 = rows.iter().map(|(_, _, r)| r).sum();
                        for (_, g, r) in rows {
                            outer(g, g, w * r / total, &mut pullback);
                        }
                        have_pullback = true;
                        if let CStat::TargetLoss {
                            error,
                            target,
                            reduction,
                            ..
                        } = &ctx.criteria[index].stat
                        {
                            let mut s = vec![vec![0.0; d]; d];
                            for (m, g, r) in rows {
                                let d_error = match error {
                                    ErrorKind::Absolute => 1.0,
                                    ErrorKind::Relative => 1.0 / target,
                                    ErrorKind::LogRatio => 1.0 / m,
                                };
                                let de: Vec<f64> = g.iter().map(|x| x * d_error).collect();
                                outer(&de, &de, r / total, &mut s);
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
            objective_costs,
            note,
            refusal: None,
        }
    }

    /// The full natural vector for free coordinates `free_values`.
    fn expand(&self, free_values: &[f64]) -> Vec<f64> {
        let assignment = self.ctx.assemble(self.frozen, free_values);
        self.ctx
            .natural_of(&assignment)
            .expect("an assembled assignment is complete")
    }

    fn central_hessian(&self, free_values: &[f64], base_gradient: &[f64]) -> Option<Vec<Vec<f64>>> {
        let n = free_values.len();
        let free = &self.layout.free;
        let mut hessian = vec![vec![0.0; n]; n];
        for j in 0..n {
            let (lo, hi) = match self.layout.bounds[j] {
                Some((l, u)) => (l, u),
                None => (f64::NEG_INFINITY, f64::INFINITY),
            };
            let h = match self.layout.bounds[j] {
                Some((l, u)) => 1e-5 * (u - l),
                None => 1e-5 * (1.0 + free_values[j].abs()),
            };
            let (xp, xm) = ((free_values[j] + h).min(hi), (free_values[j] - h).max(lo));
            if xp <= xm {
                return None;
            }
            let at = |x: f64| {
                let mut moved = free_values.to_vec();
                moved[j] = x;
                self.cost_data(&self.expand(&moved))
            };
            let (up, down) = (at(xp), at(xm));
            if up.gradient.is_empty() || down.gradient.is_empty() {
                return None;
            }
            let _ = base_gradient;
            for i in 0..n {
                hessian[i][j] = (up.gradient[free[i]] - down.gradient[free[i]]) / (xp - xm);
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
    fn evaluate(&mut self, free_values: &[f64]) -> Result<ObjectiveEvaluation> {
        self.evaluations += 1;
        let data = self.cost_data(&self.expand(free_values));
        if let Some(reason) = data.refusal {
            return Err(MantraError::Unsupported(format!(
                "the continuous decision search cannot evaluate this model: {reason}"
            )));
        }
        let free = &self.layout.free;
        let gradient: Vec<f64> = if data.gradient.is_empty() {
            Vec::new()
        } else {
            free.iter().map(|i| data.gradient[*i]).collect()
        };
        let restricted = |m: &Option<Vec<Vec<f64>>>| m.as_ref().map(|m| restrict_matrix(m, free));
        let mut hessian = None;
        let mut metric = match self.spec.metric {
            DesignMetric::EuclideanChart => None,
            DesignMetric::TargetJacobianPullback { .. } => restricted(&data.pullback),
            DesignMetric::ObjectiveGaussNewton { .. } => restricted(&data.objective_metric),
        };
        if metric.is_none() && !matches!(self.spec.metric, DesignMetric::EuclideanChart) {
            // No criterion offers this metric's rows: fall back to the other named source, never
            // to an unnamed one.
            metric = restricted(&data.pullback).or_else(|| restricted(&data.objective_metric));
        }
        if data.cost.is_some() && data.feasible && !gradient.is_empty() {
            match self.spec.hessian {
                HessianModel::GaussNewton => match &data.gauss_newton {
                    Some(h) => hessian = Some(restrict_matrix(h, free)),
                    None => self.fallback = true,
                },
                HessianModel::FiniteDifferenceOfGradient => {
                    hessian = self.central_hessian(free_values, &gradient);
                }
            }
        }
        Ok(ObjectiveEvaluation {
            value: data.cost,
            feasible: data.feasible,
            gradient,
            hessian,
            metric,
            note: data.note,
        })
    }
}
