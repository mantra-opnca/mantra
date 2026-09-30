//! Group+occasion/period trust-region Newton fitter (issue #81 axis 1 item C, phase C-vi).
//!
//! **Not part of the production optimizer surface** — reachable only from `mantra
//! fit-group-occasion`, a dedicated CLI subcommand, mirroring `group_fit.rs`/`occasion_fit.rs`'s
//! own precedent of one CLI verb per structurally distinct latent treatment.
//!
//! **Method, declared.** A Riemannian trust-region Newton method on the product chart
//! `[fixed_log; omega_log_cholesky; pi_log_cholesky; rho_log_cholesky?; sigma_group_log_cholesky;
//! residual_log]`, accepting every step against the exact `LaplaceContinuous` population objective
//! under the group-hub joint-Laplace latent treatment when the group hub's own members are
//! themselves occasion/period-block subjects
//! (`mantra_information::population_group_occasion_laplace_nll_closure`). `fit_rtr`'s
//! Steihaug-Toint solver, curvature-disagreement fallback, and radius rule are reused unchanged —
//! identical machinery to `group_fit.rs`, just built on the wider closure phase C-iv computes.
//!
//! **Metric: identity**, mirroring `group_fit.rs`'s own scope decision and reasoning exactly (an
//! absent preconditioner changes the convergence path, never the fitted point, since acceptance
//! always uses the exact objective). A declared expected-information metric for this combined
//! case is deferred, exactly as it originally was for the group-only case before phase 4b-ii-D
//! built one — a legitimate follow-up, not attempted here.
//!
//! **Warm-start caching**, mirroring `group_fit.rs`'s own phase 4b-ii-F fix: a master
//! `GroupOccasionModeCache` seeds every group's mode search from its last *accepted* value.

use mantra_data::SegmentedPopulation;
use mantra_engine::group_occasion_execution::GroupOccasionModeCache;
use mantra_engine::solve_cholesky;
use mantra_information::{
    population_group_occasion_laplace_nll_closure, GroupOccasionPopulationClosure,
};
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::rbfgs::riemannian_inner_product;
use crate::rtr::{
    cauchy_point_fallback, curvature_disagreement_ratio, steihaug_toint_tcg,
    update_trust_region_radius, DenseHessianAction, CURVATURE_DISAGREEMENT_CEILING,
};
use crate::{
    apply_coordinates, covariance_boundary_diagnostics, read_coordinates, FitConfig, FitIteration,
    IterationRejectionReason, JointCoordinates,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupOccasionFitConfig {
    pub fit: FitConfig,
    pub logdet_step: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupOccasionFitResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    pub boundary_diagnostics: Vec<String>,
    pub group_count: usize,
    /// Every group's own joint mode, Laplace NLL, convergence status, and arrow-derived posterior
    /// variance at the final accepted point — computed as part of the fit's own objective/
    /// gradient loop, so surfacing it here is free, mirroring `GroupFitResult::group_closures`.
    pub group_closures: Vec<mantra_information::GroupOccasionLaplaceClosure>,
    /// Populated by an uncertainty orchestration layer, mirroring
    /// `GroupFitResult::uncertainty` (issue #81 axis 1 item C, phase C-xi) — `mantra
    /// fit-group-occasion` adds this by calling
    /// [`crate::group_occasion_uncertainty::estimate_group_occasion_parameter_uncertainty`]
    /// unless `--no-uncertainty` is passed. `None` on a fit result that has not yet had
    /// uncertainty estimated against it (`#[serde(default)]` keeps older bundled
    /// `GroupOccasionFitResult` JSON deserializing).
    #[serde(default)]
    pub uncertainty:
        Option<crate::group_occasion_uncertainty::GroupOccasionParameterUncertaintyReport>,
}

/// `[fixed(p); residual(r); omega(o); pi(k); rho(u); sigma_group(t)]` (`theta` order) index of
/// chart-order coordinate `i` (`[fixed(p); omega(o); pi(k); rho(u); sigma_group(t); residual(r)]`)
/// — the group+occasion/period sibling of `group_fit::chart_to_theta`
/// (which always has `k = u = 0`) and `occasion_fit::chart_to_theta` (which always has `t = 0`),
/// generalizing both to every block simultaneously nonzero.
#[allow(clippy::too_many_arguments)]
fn chart_to_theta(i: usize, p: usize, o: usize, k: usize, u: usize, t: usize, r: usize) -> usize {
    if i < p {
        i
    } else if i < p + o + k + u + t {
        p + r + (i - p)
    } else {
        p + (i - p - o - k - u - t)
    }
}

#[allow(clippy::needless_range_loop)]
fn derivatives_at_chart(
    coordinates: &JointCoordinates,
    closure: &GroupOccasionPopulationClosure,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let p = coordinates.fixed.len();
    let o = coordinates.omega.len();
    let k = coordinates.pi.len();
    let u = coordinates.rho.len();
    let t = coordinates.sigma_group.len();
    let r = coordinates.residual.len();
    let d = p + o + k + u + t + r;
    let mut gradient = vec![0.0; d];
    let mut hessian = vec![vec![0.0; d]; d];
    for i in 0..d {
        let ti = chart_to_theta(i, p, o, k, u, t, r);
        gradient[i] = closure.gradient[ti];
        for j in 0..d {
            hessian[i][j] = closure.hessian[ti][chart_to_theta(j, p, o, k, u, t, r)];
        }
    }
    (gradient, hessian)
}

/// Fits a model with a single, unparented group-level random-effect block combined with an
/// occasion (and optionally period) block (see the module doc).
pub fn fit_trust_region_group_occasion_experimental(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupOccasionFitConfig,
) -> Result<GroupOccasionFitResult> {
    if initial.group_chain.len() != 1 || initial.group_chain[0].parent.is_some() {
        return Err(MantraError::Validation(
            "fit_trust_region_group_occasion_experimental needs a compiled plan with exactly \
one, unparented group-level random-effect block (issue #81 axis 1 item C scope)"
                .into(),
        ));
    }
    if initial.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "fit_trust_region_group_occasion_experimental needs an occasion-level random-effect \
block; use mantra fit-group for a group-only plan"
                .into(),
        ));
    }
    initial.reject_any_held("fit_trust_region_group_occasion_experimental")?;
    // Issue #81 axis 3 phase 10: no guard needed any more — `conditional_nll_occasion_aware_with_
    // group_joint_gradient_hessian` resolves a Subject/Occasion/Period/Group-level residual-effect
    // binding correctly, and this identity-metric MVP fitter needs no fitter-layer expected-
    // information code (confirmed by grep, not assumed), mirroring `group_fit.rs`'s phase 9d guard
    // removal.
    let fit = &config.fit;

    let mut model = initial.clone();
    let mut coordinates = read_coordinates(&model)?;
    let mut x_k = coordinates.to_vec();

    let mut cache = GroupOccasionModeCache::new();
    let evaluate = |model: &ExecutableModelPlan,
                    cache: &GroupOccasionModeCache|
     -> Result<GroupOccasionPopulationClosure> {
        population_group_occasion_laplace_nll_closure(
            model,
            population,
            policy,
            config.logdet_step,
            Some(cache),
        )
    };

    let mut current_closure = evaluate(&model, &cache)?;
    current_closure.record_modes(&mut cache);
    let mut current_obj = current_closure.objective;
    let (mut gradient, mut hessian) = derivatives_at_chart(&coordinates, &current_closure);
    // Identity metric (see module doc): `g_k`/`lower_k` are the identity matrix, so
    // `riemannian_inner_product`/`solve_cholesky` against them reduce to the ordinary Euclidean
    // inner product/identity solve.
    let d = gradient.len();
    let g_k: Vec<Vec<f64>> = (0..d)
        .map(|i| (0..d).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    let lower_k = g_k.clone();
    let mut grad_riemann = solve_cholesky(&lower_k, &gradient)?;
    let mut grad_norm = riemannian_inner_product(&g_k, &grad_riemann, &grad_riemann)
        .abs()
        .sqrt();

    let mut delta = fit.initial_step.max(1.0);
    let delta_max = 100.0;
    let delta_min = 1e-12;
    let mut delta_before_stall = delta;
    let mut resets_since_last_accept = 0usize;
    let mut trace = Vec::with_capacity(fit.max_iterations);
    let mut converged = grad_norm < fit.gradient_tolerance;

    for iteration in 0..fit.max_iterations {
        if converged {
            trace.push(FitIteration {
                evaluations: mantra_engine::eval_counts::take_delta(),
                iteration,
                objective: current_obj,
                gradient_norm: grad_norm,
                step: 0.0,
                trust_region_radius: Some(delta),
                rejection_reason: Some(IterationRejectionReason::AlreadyConverged),
                used_curvature_fallback: None,
                rejection_detail: None,
            });
            break;
        }
        let radius_this_iteration = delta;
        let cg_tol = (grad_norm.sqrt() * 0.1).min(0.1) * grad_norm;
        let action = DenseHessianAction { h_euc: &hessian };
        let grad_norm_sq = grad_norm * grad_norm;
        let chi = curvature_disagreement_ratio(&grad_riemann, grad_norm_sq, &action)?;
        let used_curvature_fallback = chi >= CURVATURE_DISAGREEMENT_CEILING;
        let (eta, hit_boundary) = if used_curvature_fallback {
            cauchy_point_fallback(&grad_riemann, grad_norm_sq, chi * grad_norm_sq, delta)
        } else {
            steihaug_toint_tcg(&g_k, &lower_k, &gradient, &action, delta, cg_tol)?
        };
        let step_norm = riemannian_inner_product(&g_k, &eta, &eta).abs().sqrt();
        let h_eta = action.apply(&eta)?;
        let g_dot_eta: f64 = gradient.iter().zip(&eta).map(|(g, e)| g * e).sum();
        let eta_h_eta: f64 = eta.iter().zip(&h_eta).map(|(e, h)| e * h).sum();
        let pred_reduction = -g_dot_eta - 0.5 * eta_h_eta;

        let candidate_x: Vec<f64> = x_k.iter().zip(&eta).map(|(x, e)| x + e).collect();
        let candidate_coords = coordinates.with_vec(&candidate_x);
        let trial = apply_coordinates(&model, &candidate_coords).and_then(|candidate_model| {
            evaluate(&candidate_model, &cache).map(|c| (candidate_model, c))
        });

        let mut step_accepted = false;
        let mut actual_reduction = 0.0;
        let mut rho: Option<f64> = None;
        let mut rejection_reason = None;
        let mut rejection_detail: Option<String> = None;
        match trial {
            Ok((candidate_model, candidate_closure)) => {
                let candidate_obj = candidate_closure.objective;
                actual_reduction = current_obj - candidate_obj;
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
                    model = candidate_model;
                    coordinates = candidate_coords;
                    x_k = candidate_x;
                    current_obj = candidate_obj;
                    current_closure = candidate_closure;
                    current_closure.record_modes(&mut cache);
                    let (next_gradient, next_hessian) =
                        derivatives_at_chart(&coordinates, &current_closure);
                    gradient = next_gradient;
                    hessian = next_hessian;
                    grad_riemann = solve_cholesky(&lower_k, &gradient)?;
                    grad_norm = riemannian_inner_product(&g_k, &grad_riemann, &grad_riemann)
                        .abs()
                        .sqrt();
                } else {
                    rejection_reason = Some(IterationRejectionReason::PoorModelAgreement);
                }
            }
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
        trace.push(FitIteration {
            evaluations: mantra_engine::eval_counts::take_delta(),
            iteration,
            objective: current_obj,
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
        });
        if grad_norm < fit.gradient_tolerance {
            converged = true;
            break;
        }
        if step_accepted
            && actual_reduction.abs() <= fit.objective_tolerance * (1.0 + current_obj.abs())
            && grad_norm < fit.gradient_tolerance * fit.plateau_gradient_multiplier
        {
            converged = true;
            break;
        }
        if radius_update.collapsed {
            break;
        }
    }

    let mut boundary_diagnostics = Vec::new();
    let non_converged_groups = current_closure
        .group_closures
        .iter()
        .filter(|g| !g.converged)
        .count();
    if non_converged_groups > 0 {
        boundary_diagnostics.push(format!(
            "{non_converged_groups} of {} groups' [kappa_g; latent_1..latent_m] mode did not \
converge at the fitted point",
            current_closure.group_closures.len()
        ));
    }
    boundary_diagnostics.extend(covariance_boundary_diagnostics(&model)?);

    Ok(GroupOccasionFitResult {
        optimizer: "group_occasion_trust_region_experimental".into(),
        metric: "identity (issue #81 axis 1 item C phase C-vi: no expected-information metric \
built this phase, see module doc)"
            .into(),
        model: model.model.clone(),
        objective: current_obj,
        converged,
        iterations: trace,
        boundary_diagnostics,
        group_count: current_closure.group_closures.len(),
        group_closures: current_closure.group_closures,
        uncertainty: None,
    })
}
