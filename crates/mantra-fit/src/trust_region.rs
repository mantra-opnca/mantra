//! The one Riemannian trust-region loop the trust-region fitters share (issue #231): the
//! tCG-or-Cauchy step, the predicted reduction, the agreement ratio, acceptance, the radius update,
//! the trace entry and the stopping tests. A fitter supplies its objective, derivatives, metric and
//! how a candidate is evaluated and adopted, as a [`TrustRegionProblem`].
//!
//! `joint_simultaneous.rs` and `rtr_core.rs` run different state machines and share only the step
//! primitives in `rtr.rs`, not this loop.

use crate::block_evaluations::{BlockEvaluation, BlockEvaluations};
use crate::chart_units::ChartUnit;
use crate::rbfgs::riemannian_inner_product;
use crate::rtr::{
    cauchy_point_fallback, curvature_disagreement_ratio_from_product, rtr_plateau_converged,
    steihaug_toint_tcg_tracked, update_trust_region_radius, DenseHessianAction,
    CURVATURE_DISAGREEMENT_CEILING,
};
use crate::run_context::stamped;
use crate::{FitConfig, FitIteration, IterationRejectionReason, OptimizerFamily};
use mantra_engine::prior_whitened_curvature::BlockCurvature;
use mantra_engine::solve_cholesky;
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

/// The objective a trust-region fit minimizes, at its current accepted point.
///
/// The chart gradient and Hessian action are Euclidean in the fitter's own coordinates; the metric
/// `G` and its Cholesky factor `L` turn them into the Riemannian gradient and inner products.
pub(crate) trait TrustRegionProblem {
    /// A candidate point that evaluated; adopted by [`Self::commit`] or dropped.
    type Candidate;

    fn point(&self) -> &[f64];
    fn objective(&self) -> f64;
    fn gradient(&self) -> &[f64];
    fn metric(&self) -> &[Vec<f64>];
    fn metric_factor(&self) -> &[Vec<f64>];
    /// The Hessian action of the trust-region model at the current point.
    fn hessian(&self) -> Box<dyn MatrixFreeOperator + '_>;
    /// Whether a Hessian-vector product is expensive enough that the step solve should reuse the
    /// ones it already formed (issue #254) instead of asking for more.
    fn reuse_hessian_products(&self) -> bool {
        false
    }

    /// Evaluates the objective at `point + step`. An error rejects the step and is reported in
    /// the trace; it does not end the fit.
    fn evaluate(&mut self, candidate_point: Vec<f64>) -> Result<Self::Candidate>;
    /// The objective decrease the candidate achieves, or `None` when it cannot be compared with
    /// the current evaluation because a subject the current one holds dropped out.
    fn actual_reduction(&self, candidate: &Self::Candidate) -> Option<f64>;
    /// Adopts an accepted candidate and refreshes the gradient, Hessian and metric there. An
    /// error means the refresh failed and the problem is back at the point it had, caches
    /// included: the loop rejects the step and goes on from that point (issue #270).
    fn commit(&mut self, candidate: Self::Candidate, iteration: usize) -> Result<()>;
    /// Appends a trace entry.
    fn record(&mut self, entry: FitIteration);
    /// The Laplace blocks of the current point with their prior-whitened curvature (issue #271),
    /// for the opt-in stop on a nearly singular one.
    fn block_curvatures(&self) -> Vec<BlockCurvature>;
    /// Evaluates the current point again with every conditional-mode search started afresh, not
    /// from the warm start the point was reached with, and refreshes the gradient, Hessian and
    /// metric there (issue #34). It adopts each subject's lower mode of the two (issue #392), or
    /// the fresh evaluation where the plan does not compare two starts, and returns the fresh
    /// evaluation's objective. `Ok(None)` for a problem that cannot. An error leaves the problem at
    /// the point and evaluation it had.
    fn reevaluate_cold(&mut self) -> Result<Option<f64>> {
        Ok(None)
    }
    /// What one of the blocks [`Self::reevaluate_cold`] compares is called in the trace.
    fn reevaluated_block(&self) -> &'static str {
        "subject"
    }
    /// What the objective cannot resolve at the current point apart from its conditional modes:
    /// `generic_ode` solver error (issue #254). Zero unless the problem says otherwise.
    fn objective_noise_floor(&self) -> f64 {
        0.0
    }
    /// Whether the point just accepted asks for the fit to continue over other coordinates (the
    /// segmented fit's count law on a face of its simplex, issue #293): the loop then ends with
    /// [`crate::episode::EpisodeStop::SupportChanged`] and the caller starts the next episode.
    fn support_changed(&self) -> bool {
        false
    }
    /// The box and units of a conventional trust-region step (issue #413) over this problem's
    /// coordinates, resolved against its own chart at its current point. A problem whose chart
    /// is not a plan's Laplace-closure chart refuses it by name.
    fn conventional_geometry(
        &self,
        _request: &crate::ConventionalTrustRegion,
    ) -> Result<crate::StepGeometry> {
        Err(MantraError::Unsupported(
            "trust_region_step = conventional: this fitter's trust region steps in coordinates \
             that are not a plan's chart (issue #413)"
                .into(),
        ))
    }
}

/// [`TrustRegionProblem::conventional_geometry`] for a problem stepping `structure`'s chart of
/// `plan` (the chart a population search boxes, `global_search::structured::StructuredChart`):
/// the request resolved there in the chart's theta order, carried to the problem's own order.
/// A fitter steps the joint coordinates' own order (`JointCoordinates::to_vec`: Omega before the
/// residual parameters), so a coordinate is matched to the chart's through that permutation, and
/// the point must then be the chart's coordinates bit for bit. A point that is not (a mixture's
/// weights appended, say) is refused by name.
pub(crate) fn plan_chart_geometry(
    structure: mantra_engine::LatentStructure,
    plan: &ExecutableModelPlan,
    point: &[f64],
    request: &crate::ConventionalTrustRegion,
) -> Result<crate::StepGeometry> {
    use crate::global_search::SearchChart;
    if crate::mixture_weight_chart_point(plan)?.is_some() {
        return Err(MantraError::Unsupported(
            "trust_region_step = conventional: a population mixture's fitted class weights are \
             stepped on their own chart, which has no box (issue #413); fix the weights or take \
             rtr's own step"
                .into(),
        ));
    }
    let chart = crate::global_search::structured::StructuredChart {
        structure,
        base: plan,
    };
    let Some(order) = plan_chart_order(&chart, point)? else {
        return Err(MantraError::Unsupported(format!(
            "trust_region_step = conventional: this fit steps {} coordinates that are not the \
             plan's {} chart coordinates (issue #413)",
            point.len(),
            chart.coordinates()?.len()
        )));
    };
    Ok(crate::resolve_geometry(&chart, plan, request)?.reordered(&order))
}

/// Where each coordinate of `chart` sits in a problem's `point`: `order[p]` is the problem's index
/// of the chart's coordinate `p`. `None` where the point is not the chart's coordinates, bit for
/// bit, under the joint coordinates' own permutation.
fn plan_chart_order(
    chart: &crate::global_search::structured::StructuredChart<'_>,
    point: &[f64],
) -> Result<Option<Vec<usize>>> {
    use crate::global_search::SearchChart;
    let theta = chart.coordinates()?;
    let n = point.len();
    let same = |order: &[usize]| {
        order.len() == n
            && theta.len() == n
            && order
                .iter()
                .enumerate()
                .all(|(position, &index)| theta[position].to_bits() == point[index].to_bits())
    };
    let identity: Vec<usize> = (0..n).collect();
    if same(&identity) {
        return Ok(Some(identity));
    }
    let joint = crate::read_coordinates(chart.base)?;
    if joint.to_vec().len() != n {
        return Ok(None);
    }
    let indices: Vec<f64> = (0..n).map(|index| index as f64).collect();
    let order: Vec<usize> = joint
        .with_vec(&indices)
        .to_theta_order_vec()
        .into_iter()
        .map(|index| index as usize)
        .collect();
    Ok(same(&order).then_some(order))
}

/// What each coordinate of a problem's `point` moves, in the problem's own order: `structure`'s
/// chart of `plan`, whose coordinates `point` must be.
pub(crate) fn plan_chart_coordinates(
    structure: mantra_engine::LatentStructure,
    plan: &ExecutableModelPlan,
    point: &[f64],
) -> Result<Vec<mantra_model::chart_coordinate::ChartCoordinate>> {
    use crate::global_search::SearchChart;
    let chart = crate::global_search::structured::StructuredChart {
        structure,
        base: plan,
    };
    let coordinates = chart.chart_coordinates()?;
    let order = plan_chart_order(&chart, point)?.filter(|order| order.len() == coordinates.len());
    let Some(order) = order else {
        return Err(MantraError::Validation(format!(
            "this fit steps {} coordinates that are not the plan's {} chart coordinates",
            point.len(),
            coordinates.len()
        )));
    };
    let mut placed: Vec<_> = order.into_iter().zip(coordinates).collect();
    placed.sort_by_key(|(at, _)| *at);
    Ok(placed
        .into_iter()
        .map(|(_, coordinate)| coordinate)
        .collect())
}

/// What `structure`'s chart of `plan` calls coordinate `index` of a problem's `point`, or its
/// place where the point is not that chart's coordinates.
pub(crate) fn plan_coordinate_name(
    structure: mantra_engine::LatentStructure,
    plan: &ExecutableModelPlan,
    point: &[f64],
    index: usize,
) -> String {
    use crate::global_search::SearchChart;
    let chart = crate::global_search::structured::StructuredChart {
        structure,
        base: plan,
    };
    let named = || {
        let order = plan_chart_order(&chart, point).ok()??;
        let place = order.iter().position(|&at| at == index)?;
        Some(chart.chart_coordinates().ok()?.get(place)?.describe())
    };
    named().unwrap_or_else(|| format!("chart coordinate {index}"))
}

/// The gradient's Riemannian direction and the norm the stop tests: the metric norm, or under a
/// conventional step its scaled metric norm, which vanishes at an optimum on the box (issue #413).
fn measured_gradient(
    problem: &impl TrustRegionProblem,
    geometry: Option<&crate::StepGeometry>,
) -> Result<(Vec<f64>, f64)> {
    let (grad_riemann, grad_norm) = riemannian_gradient(problem)?;
    Ok(match geometry {
        None => (grad_riemann, grad_norm),
        Some(geometry) => {
            let norm = crate::conventional_trust_region::scaled_metric_gradient_norm(
                problem.point(),
                problem.gradient(),
                problem.metric(),
                geometry,
            )?;
            (grad_riemann, norm)
        }
    })
}

/// The trust-region model's Hessian at the current point as a dense symmetric matrix, from its
/// action on the unit vectors (issue #413: the conventional step's subspace solve needs it whole).
fn dense_model_hessian(problem: &impl TrustRegionProblem) -> Result<Vec<Vec<f64>>> {
    let n = problem.point().len();
    let action = problem.hessian();
    let mut columns = Vec::with_capacity(n);
    for j in 0..n {
        let mut unit = vec![0.0; n];
        unit[j] = 1.0;
        columns.push(action.apply(&unit)?);
    }
    Ok((0..n)
        .map(|i| {
            (0..n)
                .map(|j| 0.5 * (columns[j][i] + columns[i][j]))
                .collect()
        })
        .collect())
}

/// The metric a structured fit's problem carries (issue #314): the expected information its
/// fitter assembles, or the identity, for an optimizer that reads no metric (`euclidean`, `bfgs`,
/// `lbfgs`), which then never pays for an assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProblemMetric {
    ExpectedInformation,
    Identity,
}

/// The `dimension`-square identity, as a metric and as its own Cholesky factor.
pub(crate) fn identity_metric(dimension: usize) -> Vec<Vec<f64>> {
    (0..dimension)
        .map(|i| {
            (0..dimension)
                .map(|j| if i == j { 1.0 } else { 0.0 })
                .collect()
        })
        .collect()
}

/// How a trust-region fit ended.
pub(crate) struct TrustRegionOutcome {
    pub(crate) converged: bool,
    /// The fit ended because no step could be told apart from the objective's own error (issue
    /// #34; the line search's counterpart is issue #268's): `converged` is then `true` with the
    /// gradient norm above `gradient_tolerance` and inside the plateau bound.
    pub(crate) stopped_at_noise_floor: bool,
    /// Which test ended the loop (issue #286).
    pub(crate) stop: crate::episode::EpisodeStop,
}

fn riemannian_gradient(problem: &impl TrustRegionProblem) -> Result<(Vec<f64>, f64)> {
    let grad_riemann = solve_cholesky(problem.metric_factor(), problem.gradient())?;
    let grad_norm = riemannian_inner_product(problem.metric(), &grad_riemann, &grad_riemann)
        .abs()
        .sqrt();
    Ok((grad_riemann, grad_norm))
}

/// Runs the trust-region loop to convergence, radius collapse, the objective's resolution or the
/// iteration budget.
///
/// The objective is evaluated at conditional modes searched to `eta_tolerance`, each search started
/// from the modes of the point before, so two evaluations of one point can differ by more than the
/// decrease the model predicts near an optimum (issue #34: a warm-started base sat `3e-7` below a
/// fresh evaluation of the same point while `1e-8` was left to gain, and every trial was refused
/// until the iteration cap). Inside the plateau gradient bound
/// (`gradient_tolerance * plateau_gradient_multiplier`, the bound an accepted plateau step and the
/// line search's stop are held to, issues #178 and #268), a refused trial that evaluated is met
/// first by evaluating the current point afresh ([`TrustRegionProblem::reevaluate_cold`]). The
/// difference between the two evaluations measures what the objective cannot resolve there. A
/// later refused trial whose predicted decrease is below that, or a radius that collapses with
/// every trial since the last step evaluated, ends the fit at the objective's resolution.
pub(crate) fn run_trust_region<P: TrustRegionProblem>(
    problem: &mut P,
    config: &FitConfig,
) -> Result<TrustRegionOutcome> {
    run_trust_region_for(problem, config, config.max_iterations)
}

/// [`run_trust_region`] for at most `budget` iterations: one episode of a fit the saddle audit
/// may continue (issue #286), from a fresh radius.
pub(crate) fn run_trust_region_for<P: TrustRegionProblem>(
    problem: &mut P,
    config: &FitConfig,
    budget: usize,
) -> Result<TrustRegionOutcome> {
    use crate::episode::EpisodeStop;
    config.validate_for(OptimizerFamily::TrustRegion, "run_trust_region")?;
    // Issue #413: a conventional step over the declared box, resolved once at the start against
    // the problem's own chart. A matrix-free Hessian is refused: the step needs it whole.
    let geometry = match &config.trust_region_step {
        crate::TrustRegionStep::Riemannian => None,
        crate::TrustRegionStep::Conventional(request) => {
            if problem.reuse_hessian_products() {
                return Err(MantraError::Unsupported(
                    "trust_region_step = conventional needs the model's Hessian whole, and this \
                     fit's Hessian is a matrix-free action too expensive to form (issue #413)"
                        .into(),
                ));
            }
            let geometry = problem.conventional_geometry(request)?;
            geometry.require_start_inside(problem.point())?;
            Some(geometry)
        }
    };
    let (mut grad_riemann, mut grad_norm) = measured_gradient(problem, geometry.as_ref())?;

    let (delta_min, delta_max) = config.stopping.radius_bounds();
    let mut delta = config
        .stopping
        .starting_radius(config.initial_step.max(1.0));
    let acceptance_ratio = config.stopping.acceptance_ratio();
    let mut delta_before_stall = delta;
    let mut resets_since_last_accept = 0usize;
    let mut converged = grad_norm < config.gradient_tolerance;
    let plateau_bound = config.gradient_tolerance * config.plateau_gradient_multiplier;
    let mut base_reevaluated = false;
    let mut resolution = problem.objective_noise_floor();
    let mut resolved_since_step = true;
    let mut stopped_at_noise_floor = false;
    let mut stop = if converged {
        EpisodeStop::Gradient
    } else {
        EpisodeStop::Budget
    };

    for iteration in 0..budget {
        crate::run_context::attempt_started();
        if converged {
            problem.record(FitIteration {
                iteration,
                objective: problem.objective(),
                gradient_norm: grad_norm,
                step: 0.0,
                trust_region_radius: Some(delta),
                rejection_reason: Some(IterationRejectionReason::AlreadyConverged),
                used_curvature_fallback: None,
                rejection_detail: None,
                ..Default::default()
            });
            break;
        }
        if let Some(detail) =
            crate::conditional_hessian_audit::stop_detail(config, || problem.block_curvatures())
        {
            problem.record(crate::conditional_hessian_audit::stop_entry(
                iteration,
                problem.objective(),
                grad_norm,
                Some(delta),
                detail,
            ));
            stop = EpisodeStop::ConditionalHessianStop;
            break;
        }

        let radius_this_iteration = delta;
        let objective_before = problem.objective();

        // Steihaug-Toint tCG stopping tolerance
        let cg_tol = (grad_norm.sqrt() * 0.1).min(0.1) * grad_norm;

        let conventional = match &geometry {
            None => None,
            Some(geometry) => Some(crate::conventional_trust_region::conventional_step(
                problem.point(),
                problem.gradient(),
                &dense_model_hessian(problem)?,
                geometry,
                delta,
            )?),
        };
        let (eta, hit_boundary, step_norm, pred_reduction, used_curvature_fallback) =
            if let Some(c) = &conventional {
                (
                    c.step.clone(),
                    !c.interior,
                    c.step_norm,
                    c.predicted_reduction,
                    false,
                )
            } else {
                let hessian = problem.hessian();
                // Curvature-disagreement check (issue #144): decide whether G^{-1} H_euc can be
                // trusted as this iteration's Newton model before solving the tCG subproblem.
                let grad_norm_sq = grad_norm * grad_norm;
                let h_grad = hessian.apply(&grad_riemann)?;
                let chi =
                    curvature_disagreement_ratio_from_product(&grad_riemann, grad_norm_sq, &h_grad);
                let used_curvature_fallback = chi >= CURVATURE_DISAGREEMENT_CEILING;
                // Issue #254: with an expensive action the product above seeds tCG's first iteration
                // (its p_0 is -grad_riemann) and tCG returns H_euc * eta from the products it formed,
                // instead of one more solve for the predicted reduction.
                let reuse_products = problem.reuse_hessian_products();

                let (eta, hit_boundary, tcg_h_eta) = if used_curvature_fallback {
                    // kappa_grad = chi * grad_norm_sq recovers the Rayleigh-quotient numerator
                    // without repeating the matvec.
                    let kappa_grad = chi * grad_norm_sq;
                    let (eta, hit_boundary) =
                        cauchy_point_fallback(&grad_riemann, grad_norm_sq, kappa_grad, delta);
                    (eta, hit_boundary, None)
                } else {
                    let metric = problem.metric();
                    let factor = problem.metric_factor();
                    let (eta, hit_boundary, h_eta) = steihaug_toint_tcg_tracked(
                        &|a, b| riemannian_inner_product(metric, a, b),
                        &|v| solve_cholesky(factor, v),
                        problem.gradient(),
                        hessian.as_ref(),
                        delta,
                        cg_tol,
                        reuse_products.then_some(h_grad.as_slice()),
                    )?;
                    (eta, hit_boundary, reuse_products.then_some(h_eta))
                };

                let step_norm = riemannian_inner_product(problem.metric(), &eta, &eta)
                    .abs()
                    .sqrt();

                // Predicted reduction: m(0) - m(eta) = -g_euc^T eta - 1/2 eta^T H_euc eta
                let h_eta = match tcg_h_eta {
                    Some(h_eta) => h_eta,
                    None => hessian.apply(&eta)?,
                };
                let g_dot_eta: f64 = problem
                    .gradient()
                    .iter()
                    .zip(&eta)
                    .map(|(g, e)| g * e)
                    .sum();
                let eta_h_eta: f64 = eta.iter().zip(&h_eta).map(|(e, h)| e * h).sum();
                let pred_reduction = -g_dot_eta - 0.5 * eta_h_eta;
                (
                    eta,
                    hit_boundary,
                    step_norm,
                    pred_reduction,
                    used_curvature_fallback,
                )
            };

        let candidate_point: Vec<f64> = problem
            .point()
            .iter()
            .zip(&eta)
            .map(|(&xi, &ei)| xi + ei)
            .collect();
        let trial = problem.evaluate(candidate_point);

        let mut step_accepted = false;
        let mut actual_reduction = 0.0;
        let mut rho: Option<f64> = None;
        let mut rejection_reason: Option<IterationRejectionReason> = None;
        let mut rejection_detail: Option<String> = None;

        match trial {
            Ok(candidate) => match problem.actual_reduction(&candidate) {
                Some(reduction) => {
                    actual_reduction = reduction;
                    let (computed_rho, accept) = match &conventional {
                        Some(c) => {
                            let ratio =
                                crate::conventional_trust_region::agreement_ratio(reduction, c);
                            (
                                ratio,
                                crate::conventional_trust_region::accepts(
                                    crate::conventional_trust_region::TrialOutcome::Ratio(ratio),
                                ),
                            )
                        }
                        None => {
                            let ratio = if pred_reduction.abs() > 1e-14 {
                                actual_reduction / pred_reduction
                            } else if actual_reduction > 0.0 {
                                1.0
                            } else {
                                0.0
                            };
                            (ratio, ratio > acceptance_ratio)
                        }
                    };
                    rho = Some(computed_rho);

                    if accept {
                        match problem.commit(candidate, iteration) {
                            Ok(()) => {
                                step_accepted = true;
                                (grad_riemann, grad_norm) =
                                    measured_gradient(problem, geometry.as_ref())?;
                            }
                            // A point the fit cannot be continued from is not a step. The
                            // agreement ratio is dropped with it, so the radius shrinks as it
                            // does for a candidate that did not evaluate.
                            Err(error) => {
                                rho = None;
                                rejection_detail = Some(crate::rejection_detail(&error));
                                rejection_reason =
                                    Some(IterationRejectionReason::CandidateDerivativeError);
                            }
                        }
                    } else {
                        rejection_reason = Some(IterationRejectionReason::PoorModelAgreement);
                    }
                }
                // Dropped working subjects: reject step
                None => {
                    rejection_reason = Some(IterationRejectionReason::SubjectEvaluationDropout);
                }
            },
            Err(error) => {
                rejection_detail = Some(crate::rejection_detail(&error));
                rejection_reason = Some(IterationRejectionReason::CandidateEvaluationError);
            }
        }

        let resolved_rejection = !step_accepted
            && matches!(
                rejection_reason,
                Some(IterationRejectionReason::PoorModelAgreement)
            );
        if !step_accepted && !resolved_rejection {
            resolved_since_step = false;
        }

        let collapsed = match &conventional {
            // fides's radius rule (issue #413), with no reset schedule: the radius collapses
            // below the minimum. A trial that did not evaluate, or whose point could not be
            // continued from, is a failed trial.
            Some(c) => {
                use crate::conventional_trust_region::{next_radius, TrialOutcome};
                let outcome = match rho {
                    Some(ratio) => TrialOutcome::Ratio(ratio),
                    None => TrialOutcome::Failed,
                };
                delta = next_radius(delta, outcome, c, delta_max);
                !step_accepted && delta < delta_min
            }
            None => {
                let radius_update = update_trust_region_radius(
                    delta,
                    delta_before_stall,
                    resets_since_last_accept,
                    rho,
                    hit_boundary,
                    step_norm,
                    step_accepted,
                    delta_min,
                    delta_max,
                );
                delta = radius_update.delta;
                resets_since_last_accept = radius_update.resets_since_last_accept;
                radius_update.collapsed
            }
        };
        if step_accepted {
            delta_before_stall = delta;
        }
        if collapsed {
            rejection_reason = Some(IterationRejectionReason::TrustRegionCollapsed);
        }

        // The stop at the objective's resolution (see this function's doc comment). The trace
        // entry of a refused trial records the fresh evaluation and the objective it gave.
        let mut at_resolution = false;
        if step_accepted {
            base_reevaluated = false;
            resolution = problem.objective_noise_floor();
            resolved_since_step = true;
        } else if resolved_rejection && grad_norm < plateau_bound {
            if !base_reevaluated {
                base_reevaluated = true;
                let warm = problem.objective();
                if let Ok(Some(fresh)) = problem.reevaluate_cold() {
                    let adopted = problem.objective();
                    resolution = resolution.max((warm - fresh).abs());
                    (grad_riemann, grad_norm) = measured_gradient(problem, geometry.as_ref())?;
                    rejection_detail = Some(if adopted == fresh {
                        format!(
                            "the current point was evaluated again from fresh conditional-mode \
                             searches: objective {warm} -> {fresh}"
                        )
                    } else {
                        format!(
                            "the current point was evaluated again from fresh conditional-mode \
                             searches (objective {fresh}) and each {} kept the lower of its \
                             two modes: objective {warm} -> {adopted}",
                            problem.reevaluated_block()
                        )
                    });
                }
            } else if pred_reduction < resolution {
                at_resolution = true;
                rejection_detail = Some(format!(
                    "the predicted decrease {pred_reduction:e} is below what the objective \
                     resolves here ({resolution:e})"
                ));
            }
        }

        problem.record(FitIteration {
            iteration,
            objective: problem.objective(),
            gradient_norm: grad_norm,
            step: if step_accepted { step_norm } else { 0.0 },
            trust_region_radius: Some(radius_this_iteration),
            rejection_reason: if step_accepted {
                None
            } else {
                rejection_reason
            },
            used_curvature_fallback: Some(used_curvature_fallback),
            rejection_detail: if step_accepted {
                None
            } else {
                rejection_detail
            },
            ..Default::default()
        });

        if at_resolution {
            converged = true;
            stopped_at_noise_floor = true;
            stop = EpisodeStop::NoiseFloor;
            break;
        }
        if step_accepted && problem.support_changed() {
            converged = false;
            stop = EpisodeStop::SupportChanged;
            break;
        }
        if grad_norm < config.gradient_tolerance {
            converged = true;
            stop = EpisodeStop::Gradient;
            break;
        }

        // An accepted step that no longer moves the objective, is itself tiny, and leaves the
        // gradient inside the plateau bound (issue #246: without the step gate a slow descent
        // along a flat valley reads as convergence).
        let on_plateau = rtr_plateau_converged(
            step_accepted,
            actual_reduction,
            objective_before,
            step_norm,
            grad_norm,
            config,
        );
        if on_plateau {
            converged = true;
            stop = EpisodeStop::Plateau;
            break;
        }

        if collapsed {
            if resolved_since_step && grad_norm < plateau_bound {
                converged = true;
                stopped_at_noise_floor = true;
                stop = EpisodeStop::NoiseFloor;
            } else {
                stop = EpisodeStop::RadiusCollapsed;
            }
            break;
        }
    }

    Ok(TrustRegionOutcome {
        converged,
        stopped_at_noise_floor,
        stop,
    })
}

/// Symmetric-rank-one update of `b`, the secant model of the log-determinant's curvature, from the
/// step `s` and the change `y` of the log-determinant gradient over it (issue #246). The
/// conditional-term Hessian omits that curvature, so along a flat valley (where it dominates) the
/// quadratic model over-predicts the step and the trust region stays small for thousands of
/// iterations. SR1, not BFGS, because the log-determinant's Hessian is not positive definite; the
/// update is skipped when its denominator is unreliable.
pub(crate) fn sr1_update(b: &mut [Vec<f64>], s: &[f64], y: &[f64]) {
    let d = s.len();
    let r: Vec<f64> = (0..d)
        .map(|i| y[i] - b[i].iter().zip(s).map(|(bij, sj)| bij * sj).sum::<f64>())
        .collect();
    let denom: f64 = r.iter().zip(s).map(|(ri, si)| ri * si).sum();
    let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
    let sn = s.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(denom.is_finite()) || denom.abs() < 1e-8 * rn * sn || sn == 0.0 {
        return;
    }
    for i in 0..d {
        for j in 0..d {
            b[i][j] += r[i] * r[j] / denom;
        }
    }
}

/// What a latent-structure fitter that steps under the identity metric supplies: its Laplace
/// closure (objective, gradient and Hessian in one evaluation), the warm-start cache the closure
/// reads, and its coordinate chart.
pub(crate) trait LatentClosure {
    type Cache: Clone + Default;
    type Closure;

    /// What one of the closure's blocks is (issue #400).
    fn block_kind(&self) -> crate::BlockKind;
    /// Each block's conditional-mode search, in the closure's order (issue #400).
    fn unit_searches(closure: &Self::Closure) -> Vec<crate::structured_two_start::UnitSearch>;
    /// The warm starts at `base`'s modes, except the blocks in `kept`, which start at `other`'s.
    fn kept_cache(
        base: &Self::Closure,
        other: &Self::Closure,
        kept: &std::collections::BTreeSet<(String, Option<String>)>,
    ) -> Self::Cache;
    /// Test seam: warm starts at `value` in every latent coordinate of every block of `closure`.
    #[cfg(test)]
    fn uniform_cache(closure: &Self::Closure, value: f64) -> Self::Cache;

    fn evaluate(&self, model: &ExecutableModelPlan, cache: &Self::Cache) -> Result<Self::Closure>;
    /// Seeds the cache from an accepted closure; a rejected trial never writes to it.
    fn record_modes(closure: &Self::Closure, cache: &mut Self::Cache);
    fn objective(closure: &Self::Closure) -> f64;
    /// The model at a point of the fitter's chart.
    fn model_at(&self, model: &ExecutableModelPlan, point: &[f64]) -> Result<ExecutableModelPlan>;
    /// The closure's derivatives in the fitter's chart order.
    fn derivatives(&self, closure: &Self::Closure) -> ClosureDerivatives;
    /// The closure's Laplace blocks with their prior-whitened curvature (issue #271).
    fn block_curvatures(
        &self,
        model: &ExecutableModelPlan,
        closure: &Self::Closure,
    ) -> Vec<BlockCurvature>;
    /// What the closure says of each of its blocks (issue #276): whether a factorization behind
    /// its terms was damped and whether a mode search behind them stopped short.
    fn blocks(closure: &Self::Closure) -> Vec<BlockEvaluation>;
    /// The runtime policy the closure is evaluated under.
    fn policy(&self) -> &mantra_model::RuntimePolicy;
    /// Each coordinate's chart unit at `model`, in the fitter's point order (issue #278).
    fn chart_units(&self, model: &ExecutableModelPlan) -> Result<Vec<ChartUnit>>;
    /// The expected-information metric at `model` before any ridge or prior, in the fitter's
    /// point order (issue #314: what `fisher`, `natural-gradient` and `rbfgs` step in), its
    /// fixed-effect block under `config.fixed_effect_metric`, conditional modes seeded from
    /// `cache`.
    fn expected_metric(
        &self,
        model: &ExecutableModelPlan,
        cache: &Self::Cache,
        config: &FitConfig,
    ) -> Result<Vec<Vec<f64>>>;
    /// The closure's evaluation units (a group, a chain's root unit) by label in the order the
    /// objective sums them, each with its decomposition (issue #225), and the subjects in them.
    /// Empty for a closure that records none.
    fn units(
        _closure: &Self::Closure,
    ) -> Vec<(
        String,
        Option<&mantra_engine::objective_decomposition::SubjectObjectiveDecomposition>,
        usize,
    )> {
        Vec::new()
    }
}

/// What a Laplace closure differentiates exactly and what it does not: the gradient is the whole
/// objective's, the Hessian is the conditional term's alone. The curvature of the
/// `0.5 log det` term is not computed (it would take third and fourth derivatives of the joint
/// objective); `logdet_gradient` is that term's share of the gradient, which a secant estimate of
/// its curvature is built from.
pub(crate) struct ClosureDerivatives {
    pub(crate) gradient: Vec<f64>,
    pub(crate) hessian: Vec<Vec<f64>>,
    pub(crate) logdet_gradient: Vec<f64>,
}

/// A dense Hessian the action owns (a model Hessian that is a sum built per iteration).
pub(crate) struct OwnedDenseHessian(pub(crate) Vec<Vec<f64>>);

impl MatrixFreeOperator for OwnedDenseHessian {
    fn dimension(&self) -> usize {
        self.0.len()
    }
    fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
        DenseHessianAction { h_euc: &self.0 }.apply(v)
    }
}

/// `exact + estimate`, entry by entry: the model Hessian of a fit whose closure leaves the
/// log-determinant curvature to a secant estimate.
pub(crate) fn model_hessian(exact: &[Vec<f64>], estimate: &[Vec<f64>]) -> OwnedDenseHessian {
    OwnedDenseHessian(
        exact
            .iter()
            .zip(estimate)
            .map(|(hr, br)| hr.iter().zip(br).map(|(h, b)| h + b).collect())
            .collect(),
    )
}

/// A [`LatentClosure`] as a trust-region or line-search problem. Acceptance always uses the exact
/// closure objective, so the preconditioner changes the path, never the fitted point. The metric
/// is the identity (`rtr` and the optimizers that read no metric), or the structure's expected
/// information (issue #314), refreshed at every adopted point. The model Hessian is the closure's
/// conditional-term Hessian plus a secant estimate of the log-determinant curvature it leaves out.
pub(crate) struct LatentClosureProblem<'a, S: LatentClosure> {
    structure: &'a S,
    /// The fit's configuration where the problem carries the expected-information metric.
    metric_config: Option<&'a FitConfig>,
    pub(crate) model: ExecutableModelPlan,
    point: Vec<f64>,
    cache: S::Cache,
    pub(crate) closure: S::Closure,
    derivatives: ClosureDerivatives,
    /// Symmetric-rank-one estimate of the log-determinant curvature the closure leaves out,
    /// built from the change of the log-determinant gradient over accepted steps.
    logdet_curvature: Vec<Vec<f64>>,
    metric: Vec<Vec<f64>>,
    metric_factor: Vec<Vec<f64>>,
    /// The fit's covariance pivot floor (`FitConfig::covariance_pivot_floor`).
    covariance_pivot_floor: f64,
    pub(crate) trace: Vec<FitIteration>,
    /// What every closure the fit evaluated said of its blocks (issue #276): the start, and each
    /// trial that evaluated, adopted or refused.
    pub(crate) evaluations: BlockEvaluations,
    /// The fit's population prior (issue #202), bound to the fitter's own point vector: the
    /// objective, gradient and Hessian are the closure's plus the prior's.
    pub(crate) prior: Option<crate::population_prior::BoundPopulationPrior>,
    prior_value: f64,
    /// Closure evaluations the fit asked for: the start and every trial, refused, failed or
    /// adopted (issue #315: a stage's cost).
    pub(crate) closure_evaluations: usize,
    /// The objective decomposed at the start and at every committed point (issue #225).
    pub(crate) decompositions: crate::objective_trace::AcceptedDecompositions,
    /// What the next trace entry's iteration is numbered after: a run resumed from lower modes
    /// continues the trace (issue #400).
    iteration_offset: usize,
}

impl<'a, S: LatentClosure> LatentClosureProblem<'a, S> {
    /// The current point decomposed over the closure's units, with the population prior's term
    /// (issue #225); `None` where the closure records no decompositions.
    pub(crate) fn point_decomposition(
        &self,
        with_units: bool,
    ) -> Option<crate::objective_trace::PointDecomposition> {
        let units = S::units(&self.closure);
        if units.is_empty() {
            return None;
        }
        let subjects = units.iter().map(|(_, _, members)| members).sum();
        let population = mantra_engine::objective_decomposition::population_decomposition(
            &self.model,
            mantra_model::LAPLACE_CONTINUOUS_NAME,
            units.iter().map(|(_, d, _)| *d),
            &[],
            Some(S::objective(&self.closure)),
            mantra_types::ReductionOrder::OrderedLeftFold,
            subjects,
            0,
        )
        .ok()?;
        crate::objective_trace::point_of(
            Some(&population),
            units.into_iter().map(|(name, d, _)| (name, d)).collect(),
            self.prior.is_some().then_some(self.prior_value),
            with_units,
        )
    }
    /// The problem at its start point. `metric_config` is the fit's configuration where the
    /// problem carries the expected-information metric, `None` for the identity.
    pub(crate) fn start(
        structure: &'a S,
        model: ExecutableModelPlan,
        point: Vec<f64>,
        mut cache: S::Cache,
        covariance_pivot_floor: f64,
        prior: Option<crate::population_prior::BoundPopulationPrior>,
        metric_config: Option<&'a FitConfig>,
    ) -> Result<Self> {
        let closure = structure.evaluate(&model, &cache)?;
        let mut evaluations = BlockEvaluations::default();
        evaluations.record(S::blocks(&closure));
        S::record_modes(&closure, &mut cache);
        let derivatives = with_prior(structure.derivatives(&closure), &prior, &point)?;
        let prior_value = match &prior {
            Some(prior) => prior.value(&point)?,
            None => 0.0,
        };
        let d = derivatives.gradient.len();
        let (metric, metric_factor) =
            metric_at(structure, metric_config, &model, &cache, &prior, &point)?;
        let mut problem = Self {
            structure,
            metric_config,
            model,
            point,
            cache,
            closure,
            derivatives,
            logdet_curvature: vec![vec![0.0; d]; d],
            metric,
            metric_factor,
            covariance_pivot_floor,
            trace: Vec::new(),
            evaluations,
            prior,
            prior_value,
            closure_evaluations: 1,
            decompositions: Default::default(),
            iteration_offset: 0,
        };
        problem.decompositions =
            crate::objective_trace::AcceptedDecompositions::new(problem.point_decomposition(true));
        Ok(problem)
    }

    /// The current point evaluated with every search started at `seeds`: an evaluation the fit ran,
    /// so counted and recorded as a trial's is, adopted or not.
    fn evaluate_current_from(&mut self, seeds: &S::Cache) -> Result<S::Closure> {
        self.closure_evaluations += 1;
        let closure = self.structure.evaluate(&self.model, seeds)?;
        self.evaluations.record(S::blocks(&closure));
        Ok(closure)
    }

    /// Makes the candidate the current point, with the derivatives and metric there. `step` is the
    /// step that reached it, or `None` for the current point evaluated afresh (issue #408): the
    /// secant estimate of the log-determinant curvature, which reads a step, is then left as it
    /// is. Everything that can fail is computed before anything is replaced, so an error leaves
    /// the problem where it was (issue #270).
    fn adopt(
        &mut self,
        (model, point, closure): (ExecutableModelPlan, Vec<f64>, S::Closure),
        step: Option<&[f64]>,
    ) -> Result<()> {
        let prior_value = match &self.prior {
            Some(prior) => Some(prior.value(&point)?),
            None => None,
        };
        let next = with_prior(self.structure.derivatives(&closure), &self.prior, &point)?;
        #[cfg(test)]
        refresh_fault::check(refresh_fault::Stage::Derivatives)?;
        let mut cache = self.cache.clone();
        S::record_modes(&closure, &mut cache);
        let metric = match self.metric_config {
            Some(_) => Some(metric_at(
                self.structure,
                self.metric_config,
                &model,
                &cache,
                &self.prior,
                &point,
            )?),
            None => None,
        };
        #[cfg(test)]
        refresh_fault::check(refresh_fault::Stage::Metric)?;

        if let Some(value) = prior_value {
            self.prior_value = value;
        }
        (self.model, self.point, self.closure) = (model, point, closure);
        self.cache = cache;
        if let Some((metric, factor)) = metric {
            (self.metric, self.metric_factor) = (metric, factor);
        }
        match step {
            Some(step) => {
                let logdet_change: Vec<f64> = next
                    .logdet_gradient
                    .iter()
                    .zip(&self.derivatives.logdet_gradient)
                    .map(|(n, o)| n - o)
                    .collect();
                sr1_update(&mut self.logdet_curvature, step, &logdet_change);
            }
            None => self
                .decompositions
                .next_is(crate::objective_trace::AcceptanceCause::ColdReevaluation),
        }
        self.derivatives = next;
        let point = self.point_decomposition(false);
        self.decompositions.accept(point);
        Ok(())
    }

    /// The fit's population-prior record at the current point (issue #202); `None` without one.
    pub(crate) fn population_prior_record(
        &self,
    ) -> Result<Option<Box<crate::population_prior::PopulationPriorRecord>>> {
        let Some(prior) = &self.prior else {
            return Ok(None);
        };
        Ok(Some(Box::new(prior.record(
            &self.point,
            mantra_model::LAPLACE_CONTINUOUS_NAME,
            S::objective(&self.closure),
        )?)))
    }
}

/// A metric and its lower Cholesky factor.
type MetricAndFactor = (Vec<Vec<f64>>, Vec<Vec<f64>>);

/// The metric of a [`LatentClosureProblem`] at `model` and its factor: the identity, or the
/// structure's expected information with the prior's metric, factored under the fit ridge.
fn metric_at<S: LatentClosure>(
    structure: &S,
    metric_config: Option<&FitConfig>,
    model: &ExecutableModelPlan,
    cache: &S::Cache,
    prior: &Option<crate::population_prior::BoundPopulationPrior>,
    point: &[f64],
) -> Result<MetricAndFactor> {
    let Some(config) = metric_config else {
        return Ok((identity_metric(point.len()), identity_metric(point.len())));
    };
    let values = structure.expected_metric(model, cache, config)?;
    crate::metric_assembly::factor_fit_metric(
        values,
        &structure.chart_units(model)?,
        model,
        prior.as_ref().map(|prior| (prior, point)),
        config.metric_ridge,
        "group-level expected-information metric",
    )
}

/// A closure's derivatives plus the population prior's gradient and exact Hessian at `point`
/// (issue #202). The log-determinant gradient a secant model differences stays the closure's.
fn with_prior(
    mut derivatives: ClosureDerivatives,
    prior: &Option<crate::population_prior::BoundPopulationPrior>,
    point: &[f64],
) -> Result<ClosureDerivatives> {
    if let Some(prior) = prior {
        let term = prior.term(point)?;
        for (value, add) in derivatives.gradient.iter_mut().zip(&term.gradient) {
            *value += add;
        }
        for (row, add_row) in derivatives.hessian.iter_mut().zip(&term.hessian) {
            for (value, add) in row.iter_mut().zip(add_row) {
                *value += add;
            }
        }
    }
    Ok(derivatives)
}

impl<S: LatentClosure> TrustRegionProblem for LatentClosureProblem<'_, S> {
    type Candidate = (ExecutableModelPlan, Vec<f64>, S::Closure);

    fn conventional_geometry(
        &self,
        request: &crate::ConventionalTrustRegion,
    ) -> Result<crate::StepGeometry> {
        let structure = match self.latent_structure() {
            Some(structure) => structure,
            None => {
                return Err(MantraError::Unsupported(
                    "trust_region_step = conventional: a latent closure over subjects has no \
                     group chart to box (issue #413)"
                        .into(),
                ))
            }
        };
        plan_chart_geometry(structure, &self.model, &self.point, request)
    }

    fn point(&self) -> &[f64] {
        &self.point
    }
    fn objective(&self) -> f64 {
        if self.prior.is_some() {
            S::objective(&self.closure) + self.prior_value
        } else {
            S::objective(&self.closure)
        }
    }
    fn gradient(&self) -> &[f64] {
        &self.derivatives.gradient
    }
    fn metric(&self) -> &[Vec<f64>] {
        &self.metric
    }
    fn metric_factor(&self) -> &[Vec<f64>] {
        &self.metric_factor
    }
    fn hessian(&self) -> Box<dyn MatrixFreeOperator + '_> {
        Box::new(model_hessian(
            &self.derivatives.hessian,
            &self.logdet_curvature,
        ))
    }

    fn evaluate(&mut self, candidate_point: Vec<f64>) -> Result<Self::Candidate> {
        let model = self.structure.model_at(&self.model, &candidate_point)?;
        crate::chart::require_covariance_pivots_above_floor(&model, self.covariance_pivot_floor)?;
        self.closure_evaluations += 1;
        let closure = self.structure.evaluate(&model, &self.cache)?;
        // Counted whether or not the trial is then adopted: its objective is what decides.
        self.evaluations.record(S::blocks(&closure));
        Ok((model, candidate_point, closure))
    }
    fn actual_reduction(&self, candidate: &Self::Candidate) -> Option<f64> {
        let candidate_prior = match &self.prior {
            Some(prior) => prior.value(&candidate.1).ok()?,
            None => 0.0,
        };
        if self.prior.is_some() {
            Some(self.objective() - (S::objective(&candidate.2) + candidate_prior))
        } else {
            Some(self.objective() - S::objective(&candidate.2))
        }
    }
    fn commit(&mut self, candidate: Self::Candidate, _iteration: usize) -> Result<()> {
        let step: Vec<f64> = candidate
            .1
            .iter()
            .zip(&self.point)
            .map(|(c, x)| c - x)
            .collect();
        self.adopt(candidate, Some(&step))
    }
    fn reevaluate_cold(&mut self) -> Result<Option<f64>> {
        use crate::structured_two_start::{compare, kept_from_warm_start};
        let warm = S::unit_searches(&self.closure);
        if warm.is_empty() {
            return Ok(None);
        }
        let cold = self.evaluate_current_from(&S::Cache::default())?;
        let fresh = S::objective(&cold)
            + if self.prior.is_some() {
                self.prior_value
            } else {
                0.0
            };
        let kept = kept_from_warm_start(&compare(&warm, &S::unit_searches(&cold)));
        let closure = if kept.is_empty() {
            cold
        } else {
            let seeds = S::kept_cache(&cold, &self.closure, &kept);
            self.evaluate_current_from(&seeds)?
        };
        self.adopt((self.model.clone(), self.point.clone(), closure), None)?;
        Ok(Some(fresh))
    }
    fn reevaluated_block(&self) -> &'static str {
        self.structure.block_kind().noun(1)
    }
    fn record(&mut self, entry: FitIteration) {
        let entry = FitIteration {
            iteration: entry.iteration + self.iteration_offset,
            ..entry
        };
        self.decompositions.label(&entry);
        self.trace.push(stamped(entry));
    }
    fn block_curvatures(&self) -> Vec<BlockCurvature> {
        self.structure.block_curvatures(&self.model, &self.closure)
    }
}

impl<S: LatentClosure> crate::structured_two_start::StructuredTwoStart
    for LatentClosureProblem<'_, S>
{
    fn block_kind(&self) -> crate::BlockKind {
        self.structure.block_kind()
    }
    fn closing_comparison(
        &mut self,
    ) -> Result<crate::structured_two_start::ClosingComparison<Self::Candidate>> {
        use crate::structured_two_start::{compare, kept_from_prior_mean, ClosingComparison};
        let warm = S::unit_searches(&self.closure);
        if warm.is_empty() {
            return Ok(ClosingComparison::unchanged(Vec::new()));
        }
        // Every block from the prior mean: a closure that fails as a whole leaves the point.
        let Ok(cold) = self.evaluate_current_from(&S::Cache::default()) else {
            return Ok(ClosingComparison::unchanged(Vec::new()));
        };
        let modes = compare(&warm, &S::unit_searches(&cold));
        let kept = kept_from_prior_mean(&modes);
        if kept.is_empty() {
            return Ok(ClosingComparison::unchanged(modes));
        }
        let seeds = S::kept_cache(&self.closure, &cold, &kept);
        let Ok(closure) = self.evaluate_current_from(&seeds) else {
            return Ok(ClosingComparison::unchanged(modes));
        };
        let objective = S::objective(&closure)
            + if self.prior.is_some() {
                self.prior_value
            } else {
                0.0
            };
        Ok(ClosingComparison {
            modes,
            kept: Some(((self.model.clone(), self.point.clone(), closure), objective)),
        })
    }
    fn iterations_recorded(&self) -> usize {
        self.trace.len()
    }
    fn set_iteration_offset(&mut self, offset: usize) {
        self.iteration_offset = offset;
    }
    fn next_is_lower_modes(&mut self) {
        self.decompositions
            .next_is(crate::objective_trace::AcceptanceCause::LowerModes);
    }
    #[cfg(test)]
    fn model_id_for_test(&self) -> String {
        self.model.model.id.0.clone()
    }
    #[cfg(test)]
    fn rewarm_for_test(&mut self, value: f64) -> Result<()> {
        let seeds = S::uniform_cache(&self.closure, value);
        self.closure = self.structure.evaluate(&self.model, &seeds)?;
        self.cache = seeds;
        S::record_modes(&self.closure, &mut self.cache);
        Ok(())
    }
}

impl<S: LatentClosure> crate::structured_line_search::StructuredLineSearchProblem
    for LatentClosureProblem<'_, S>
{
    fn line_search_noise_floor(&self) -> f64 {
        // The prior is computed in closed form: only the likelihood carries evaluation noise.
        mantra_engine::population_objective_noise_floor(
            &self.model,
            self.structure.policy(),
            S::objective(&self.closure),
        )
    }
    fn fixed_effect_count(&self) -> usize {
        crate::chart_units::fixed_chart_units(&self.model).len()
    }
    fn chart_units(&self) -> Result<Vec<ChartUnit>> {
        self.structure.chart_units(&self.model)
    }
    fn coordinate_name(&self, index: usize) -> String {
        match self.latent_structure() {
            Some(structure) => plan_coordinate_name(structure, &self.model, &self.point, index),
            None => format!("chart coordinate {index}"),
        }
    }
    fn chart_coordinates(&self) -> Result<Vec<mantra_model::chart_coordinate::ChartCoordinate>> {
        match self.latent_structure() {
            Some(structure) => plan_chart_coordinates(structure, &self.model, &self.point),
            None => Err(crate::structured_line_search::no_plan_chart()),
        }
    }
}

impl<S: LatentClosure> LatentClosureProblem<'_, S> {
    /// The structure whose plan chart this problem steps; `None` for a closure over subjects.
    fn latent_structure(&self) -> Option<mantra_engine::LatentStructure> {
        use mantra_engine::LatentStructure as L;
        match self.structure.block_kind() {
            crate::BlockKind::Group => Some(L::Group),
            crate::BlockKind::GroupChainUnit => Some(L::GroupChain),
            crate::BlockKind::GroupWithOccasions => Some(L::GroupOccasion),
            crate::BlockKind::Subject
            | crate::BlockKind::SubjectMixtureClass
            | crate::BlockKind::SubjectWithOccasions
            | crate::BlockKind::SubjectSegmentation => None,
        }
    }
}

/// What the tests of [`TrustRegionProblem::commit`] read from a fitter's problem beyond the trait.
#[cfg(test)]
pub(crate) trait CommitProbe: TrustRegionProblem {
    /// Everything `commit` may replace that the trait does not show: the model, its evaluation,
    /// the warm-start caches and the fitter's own bookkeeping.
    fn hidden_state(&self) -> String;
    /// What a trial evaluation produced.
    fn trial(candidate: &Self::Candidate) -> String;
    fn trace(&self) -> &[FitIteration];
}

#[cfg(test)]
impl<S: LatentClosure> CommitProbe for LatentClosureProblem<'_, S>
where
    S::Closure: std::fmt::Debug,
    S::Cache: std::fmt::Debug,
{
    fn hidden_state(&self) -> String {
        format!(
            "{:?}",
            (
                &self.model.model,
                &self.closure,
                &self.cache,
                &self.derivatives.logdet_gradient,
                &self.logdet_curvature,
                self.prior_value,
            )
        )
    }
    fn trial(candidate: &Self::Candidate) -> String {
        format!("{:?}", candidate.2)
    }
    fn trace(&self) -> &[FitIteration] {
        &self.trace
    }
}

/// Test seam for [`TrustRegionProblem::commit`]: makes the next refresh on this thread fail once
/// it has done the named stage's work, so a test can check that a commit which fails leaves its
/// problem where it was.
#[cfg(test)]
pub(crate) mod refresh_fault {
    use mantra_types::{MantraError, Result};
    use std::cell::Cell;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Stage {
        Derivatives,
        Metric,
    }

    thread_local! {
        /// The stage to fail, and how many of its checks pass first.
        static ARMED: Cell<Option<(Stage, usize)>> = const { Cell::new(None) };
    }

    pub(crate) fn arm(stage: Stage) {
        arm_after(stage, 0);
    }

    /// Fails the check of `stage` that follows `passing` checks of it.
    pub(crate) fn arm_after(stage: Stage, passing: usize) {
        ARMED.with(|armed| armed.set(Some((stage, passing))));
    }

    pub(crate) fn armed() -> bool {
        ARMED.with(|armed| armed.get().is_some())
    }

    thread_local! {
        /// Whether the next closing evaluation of a single-level run fails.
        static CLOSING: Cell<bool> = const { Cell::new(false) };
    }

    /// Fails the next closing evaluation on this thread, once.
    pub(crate) fn arm_closing() {
        CLOSING.with(|armed| armed.set(true));
    }

    pub(crate) fn closing_armed() -> bool {
        CLOSING.with(Cell::get)
    }

    pub(crate) fn check_closing() -> Result<()> {
        if CLOSING.with(|armed| armed.replace(false)) {
            return Err(MantraError::Numerical("injected closing fault".into()));
        }
        Ok(())
    }

    pub(crate) fn check(stage: Stage) -> Result<()> {
        ARMED.with(|armed| match armed.get() {
            Some((at, 0)) if at == stage => {
                armed.set(None);
                Err(MantraError::Numerical(format!(
                    "injected refresh fault after {stage:?}"
                )))
            }
            Some((at, passing)) if at == stage => {
                armed.set(Some((at, passing - 1)));
                Ok(())
            }
            _ => Ok(()),
        })
    }
}
