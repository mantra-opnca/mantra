//! Multi-tier group-hub trust-region Newton fitter (issue #81 axis 1 item D1 production support).
//!
//! Same method, scope, and metric decision as `group_fit.rs`'s own single-tier fitter, generalized
//! to a genuine `group_chain` tree (`group_membership::require_connected_group_tree`) built on
//! phase 3's `group_chain_population_closure`. Unlike `group_fit.rs`, no `chart_to_theta` remap is
//! needed: `group_chain_theta_coordinates`'s own `[fixed_log; residual_log; omega_log_cholesky;
//! sigma_tier_0_log_cholesky; ...]` order is used directly as this fitter's coordinate chart
//! (there is no shared `JointCoordinates`/`read_coordinates` type to reuse across a variable
//! number of per-tier SPD blocks, so this fitter does not participate in that shared
//! infrastructure — mirroring how `group_fit.rs`/`occasion_fit.rs` are themselves each their own
//! dedicated CLI subcommand path, not a case of `OptimizerKind`).
//!
//! **Metric: identity**, same reasoning as `group_fit.rs` — acceptance always uses the exact
//! closure objective, so an absent preconditioner changes the convergence path, never the fitted
//! point. A separate declared expected-information module now backs parameter uncertainty
//! (`group_chain_information.rs`/`geometric_uncertainty_group_chain.rs`), but the fit's own
//! trust-region step still never uses it as a preconditioner, exactly like `group_fit.rs`.
//!
//! **Warm-start caching** via `mantra_engine::group_chain_execution::GroupChainModeCache`, keyed
//! by root label, mirroring `group_fit.rs`'s own `GroupModeCache` usage exactly.
//!
//! **Caveat carried from item D1/RQ6's decision-gate sweep** (`validation/nested_random_effects/
//! README.md`): a chain deeper than one tier has no bias-free guarantee — the middle tier's own
//! bias against the exact oracle does not shrink with more studies the way the single-tier case's
//! did. `GroupChainFitResult::metric` names this explicitly so a caller cannot mistake this for a
//! validated-unbiased estimator.

use mantra_data::SegmentedPopulation;
use mantra_engine::group_chain_execution::GroupChainModeCache;
use mantra_engine::solve_cholesky;
use mantra_information::{
    group_chain_model_at_theta, group_chain_theta_coordinates,
    population_group_chain_laplace_nll_closure, GroupChainPopulationClosure,
};
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::Result;
use serde::{Deserialize, Serialize};

use crate::rbfgs::riemannian_inner_product;
use crate::rtr::{
    cauchy_point_fallback, curvature_disagreement_ratio, steihaug_toint_tcg,
    update_trust_region_radius, DenseHessianAction, CURVATURE_DISAGREEMENT_CEILING,
};
use crate::{covariance_boundary_diagnostics, FitConfig, FitIteration, IterationRejectionReason};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupChainFitConfig {
    pub fit: FitConfig,
    pub logdet_step: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupChainFitResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    pub boundary_diagnostics: Vec<String>,
    pub unit_count: usize,
    /// Every top-level unit's own joint mode, Laplace NLL, convergence status, and arrow-derived
    /// posterior variance at the final accepted point.
    pub unit_closures: Vec<mantra_information::GroupChainLaplaceClosure>,
    /// Populated by an uncertainty orchestration layer, mirroring
    /// [`crate::group_fit::GroupFitResult::uncertainty`] — `mantra fit-group` adds this by calling
    /// [`crate::group_chain_uncertainty::estimate_group_chain_parameter_uncertainty`] unless
    /// `--no-uncertainty` is passed. `None` on a fit result that has not yet had uncertainty
    /// estimated against it.
    #[serde(default)]
    pub uncertainty: Option<crate::group_chain_uncertainty::GroupChainParameterUncertaintyReport>,
}

/// Fits a model with a `group_chain` forming a single tree of any depth/branching (see the module
/// doc's caveat).
pub fn fit_trust_region_group_chain_experimental(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupChainFitConfig,
) -> Result<GroupChainFitResult> {
    // Per-thread counters outlive a fit; start this one's trace from zero.
    mantra_engine::eval_counts::reset();
    mantra_engine::group_membership::require_connected_group_tree(
        initial,
        "fit_trust_region_group_chain_experimental",
    )?;
    initial.reject_any_held("fit_trust_region_group_chain_experimental")?;
    // Issue #81 axis 3 phase 9d: no guard needed any more, mirroring `fit_trust_region_group_
    // experimental`'s identical phase 9d change — this fitter's identity metric uses gradient/
    // Hessian from `population_group_chain_laplace_nll_closure`, already confirmed to need zero
    // changes for a Subject- or Group-level residual-effect binding (phase 9b).
    let fit = &config.fit;

    let mut model = initial.clone();
    let mut x_k = group_chain_theta_coordinates(&model)?;

    let mut cache = GroupChainModeCache::new();
    let evaluate = |model: &ExecutableModelPlan,
                    cache: &GroupChainModeCache|
     -> Result<GroupChainPopulationClosure> {
        population_group_chain_laplace_nll_closure(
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
    let mut gradient = current_closure.gradient.clone();
    let mut hessian = current_closure.hessian.clone();
    let d = gradient.len();
    // Identity metric (see module doc).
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
        let trial = group_chain_model_at_theta(&model, &candidate_x).and_then(|candidate_model| {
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
                    x_k = candidate_x;
                    current_obj = candidate_obj;
                    current_closure = candidate_closure;
                    current_closure.record_modes(&mut cache);
                    gradient = current_closure.gradient.clone();
                    hessian = current_closure.hessian.clone();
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
    let non_converged_units = current_closure
        .unit_closures
        .iter()
        .filter(|u| !u.converged)
        .count();
    if non_converged_units > 0 {
        boundary_diagnostics.push(format!(
            "{non_converged_units} of {} units' [hub; eta] mode did not converge at the fitted \
point",
            current_closure.unit_closures.len()
        ));
    }
    boundary_diagnostics.extend(covariance_boundary_diagnostics(&model)?);

    Ok(GroupChainFitResult {
        optimizer: "group_chain_trust_region_experimental".into(),
        metric: "identity (issue #81 axis 1 item D1: the fit itself always uses the identity \
metric, see module doc -- a separate expected-information module now backs parameter uncertainty, \
see group_chain_uncertainty.rs; the decision-gate sweep found the middle-tier bias does not \
shrink with more studies, unlike the single-tier case -- see \
validation/nested_random_effects/README.md)"
            .into(),
        model: model.model.clone(),
        objective: current_obj,
        converged,
        iterations: trace,
        boundary_diagnostics,
        unit_count: current_closure.unit_closures.len(),
        unit_closures: current_closure.unit_closures,
        uncertainty: None,
    })
}
