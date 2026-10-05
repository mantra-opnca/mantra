//! The one Riemannian trust-region loop the trust-region fitters share (issue #231): the
//! tCG-or-Cauchy step, the predicted reduction, the agreement ratio, acceptance, the radius update,
//! the trace entry and the stopping tests. A fitter supplies its objective, derivatives, metric and
//! how a candidate is evaluated and adopted, as a [`TrustRegionProblem`].
//!
//! `joint_simultaneous.rs` and `rtr_core.rs` run different state machines and share only the step
//! primitives in `rtr.rs`, not this loop.

use crate::rbfgs::riemannian_inner_product;
use crate::rtr::{
    cauchy_point_fallback, curvature_disagreement_ratio_from_product, rtr_plateau_converged,
    steihaug_toint_tcg_tracked, update_trust_region_radius, DenseHessianAction,
    CURVATURE_DISAGREEMENT_CEILING,
};
use crate::run_context::stamped;
use crate::{FitConfig, FitIteration, IterationRejectionReason};
use mantra_engine::solve_cholesky;
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::ExecutableModelPlan;
use mantra_types::Result;

/// When an accepted step that barely moved the objective ends the fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlateauRule {
    // The fitters on this rule (occasion, intrinsic, RTR) move onto the controller next.
    #[allow(dead_code)]
    /// [`rtr_plateau_converged`]: an absolute objective change below `objective_tolerance`, a
    /// step shorter than `1e-5`, and a gradient inside the plateau bound (issue #246).
    AbsoluteWithStepGate,
    /// An objective change below `objective_tolerance * (1 + |objective|)` at the accepted point
    /// and a gradient inside the plateau bound, with no step gate.
    RelativeToAcceptedObjective,
}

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
    /// Adopts an accepted candidate and refreshes the gradient, Hessian and metric there.
    fn commit(&mut self, candidate: Self::Candidate, iteration: usize) -> Result<()>;
    /// Appends a trace entry.
    fn record(&mut self, entry: FitIteration);
}

fn riemannian_gradient(problem: &impl TrustRegionProblem) -> Result<(Vec<f64>, f64)> {
    let grad_riemann = solve_cholesky(problem.metric_factor(), problem.gradient())?;
    let grad_norm = riemannian_inner_product(problem.metric(), &grad_riemann, &grad_riemann)
        .abs()
        .sqrt();
    Ok((grad_riemann, grad_norm))
}

/// Runs the trust-region loop to convergence, radius collapse or the iteration budget; returns
/// whether it converged.
pub(crate) fn run_trust_region<P: TrustRegionProblem>(
    problem: &mut P,
    config: &FitConfig,
    plateau: PlateauRule,
) -> Result<bool> {
    let (mut grad_riemann, mut grad_norm) = riemannian_gradient(problem)?;

    let mut delta = config.initial_step.max(1.0);
    let delta_max = 100.0;
    let delta_min = 1e-12;
    let mut delta_before_stall = delta;
    let mut resets_since_last_accept = 0usize;
    let mut converged = grad_norm < config.gradient_tolerance;

    for iteration in 0..config.max_iterations {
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

        let radius_this_iteration = delta;

        // Steihaug-Toint tCG stopping tolerance
        let cg_tol = (grad_norm.sqrt() * 0.1).min(0.1) * grad_norm;

        let (eta, hit_boundary, step_norm, pred_reduction, used_curvature_fallback) = {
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
                    let computed_rho = if pred_reduction.abs() > 1e-14 {
                        actual_reduction / pred_reduction
                    } else if actual_reduction > 0.0 {
                        1.0
                    } else {
                        0.0
                    };
                    rho = Some(computed_rho);

                    if computed_rho > 1e-4 {
                        step_accepted = true;
                        problem.commit(candidate, iteration)?;
                        (grad_riemann, grad_norm) = riemannian_gradient(problem)?;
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
        if step_accepted {
            delta_before_stall = delta;
        }
        if radius_update.collapsed {
            rejection_reason = Some(IterationRejectionReason::TrustRegionCollapsed);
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

        if grad_norm < config.gradient_tolerance {
            converged = true;
            break;
        }

        let on_plateau = match plateau {
            PlateauRule::AbsoluteWithStepGate => rtr_plateau_converged(
                step_accepted,
                actual_reduction,
                step_norm,
                grad_norm,
                config,
            ),
            PlateauRule::RelativeToAcceptedObjective => {
                step_accepted
                    && actual_reduction.abs()
                        <= config.objective_tolerance * (1.0 + problem.objective().abs())
                    && grad_norm < config.gradient_tolerance * config.plateau_gradient_multiplier
            }
        };
        if on_plateau {
            converged = true;
            break;
        }

        if radius_update.collapsed {
            break;
        }
    }

    Ok(converged)
}

/// What a latent-structure fitter that steps under the identity metric supplies: its Laplace
/// closure (objective, gradient and Hessian in one evaluation), the warm-start cache the closure
/// reads, and its coordinate chart.
pub(crate) trait LatentClosure {
    type Cache;
    type Closure;

    fn evaluate(&self, model: &ExecutableModelPlan, cache: &Self::Cache) -> Result<Self::Closure>;
    /// Seeds the cache from an accepted closure; a rejected trial never writes to it.
    fn record_modes(closure: &Self::Closure, cache: &mut Self::Cache);
    fn objective(closure: &Self::Closure) -> f64;
    /// The model at a point of the fitter's chart.
    fn model_at(&self, model: &ExecutableModelPlan, point: &[f64]) -> Result<ExecutableModelPlan>;
    /// The closure's gradient and Hessian in the fitter's chart order.
    fn derivatives(&self, closure: &Self::Closure) -> (Vec<f64>, Vec<Vec<f64>>);
}

/// A [`LatentClosure`] as a trust-region problem under the identity metric: acceptance always uses
/// the exact closure objective, so the absent preconditioner changes the path, never the fitted
/// point.
pub(crate) struct IdentityMetricProblem<'a, S: LatentClosure> {
    structure: &'a S,
    pub(crate) model: ExecutableModelPlan,
    point: Vec<f64>,
    cache: S::Cache,
    pub(crate) closure: S::Closure,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    identity: Vec<Vec<f64>>,
    pub(crate) trace: Vec<FitIteration>,
}

impl<'a, S: LatentClosure> IdentityMetricProblem<'a, S> {
    pub(crate) fn start(
        structure: &'a S,
        model: ExecutableModelPlan,
        point: Vec<f64>,
        mut cache: S::Cache,
    ) -> Result<Self> {
        let closure = structure.evaluate(&model, &cache)?;
        S::record_modes(&closure, &mut cache);
        let (gradient, hessian) = structure.derivatives(&closure);
        let d = gradient.len();
        let identity = (0..d)
            .map(|i| (0..d).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
            .collect();
        Ok(Self {
            structure,
            model,
            point,
            cache,
            closure,
            gradient,
            hessian,
            identity,
            trace: Vec::new(),
        })
    }
}

impl<S: LatentClosure> TrustRegionProblem for IdentityMetricProblem<'_, S> {
    type Candidate = (ExecutableModelPlan, Vec<f64>, S::Closure);

    fn point(&self) -> &[f64] {
        &self.point
    }
    fn objective(&self) -> f64 {
        S::objective(&self.closure)
    }
    fn gradient(&self) -> &[f64] {
        &self.gradient
    }
    fn metric(&self) -> &[Vec<f64>] {
        &self.identity
    }
    fn metric_factor(&self) -> &[Vec<f64>] {
        &self.identity
    }
    fn hessian(&self) -> Box<dyn MatrixFreeOperator + '_> {
        Box::new(DenseHessianAction {
            h_euc: &self.hessian,
        })
    }

    fn evaluate(&mut self, candidate_point: Vec<f64>) -> Result<Self::Candidate> {
        let model = self.structure.model_at(&self.model, &candidate_point)?;
        let closure = self.structure.evaluate(&model, &self.cache)?;
        Ok((model, candidate_point, closure))
    }
    fn actual_reduction(&self, candidate: &Self::Candidate) -> Option<f64> {
        Some(self.objective() - S::objective(&candidate.2))
    }
    fn commit(&mut self, candidate: Self::Candidate, _iteration: usize) -> Result<()> {
        (self.model, self.point, self.closure) = candidate;
        S::record_modes(&self.closure, &mut self.cache);
        (self.gradient, self.hessian) = self.structure.derivatives(&self.closure);
        Ok(())
    }
    fn record(&mut self, entry: FitIteration) {
        self.trace.push(stamped(entry));
    }
}
