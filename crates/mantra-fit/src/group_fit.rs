//! Group-hub trust-region Newton fitter (issue #81 axis 1 phase 4b-ii-E).
//!
//! **Not part of the production optimizer surface** — reachable only from `mantra fit-group`, a
//! dedicated CLI subcommand, mirroring `occasion_fit.rs`'s own status (unreachable from
//! `fit_with_optimizer`/`OptimizerKind`) and the same precedent set for occasion-level fitting.
//!
//! **Method, declared.** A Riemannian trust-region Newton method on the product chart `[fixed_log;
//! omega_log_cholesky; sigma_group_log_cholesky; residual_log]`, accepting every step against the
//! exact `LaplaceContinuous` population objective under the group-hub joint-Laplace latent
//! treatment (`mantra_information::population_group_laplace_nll_closure`). Its quadratic model
//! uses that closure's own exact conditional-term implicit-function-theorem Hessian and envelope
//! gradient, plus the Laplace log-determinant gradient (central-finite-difference candidate,
//! phase 4b-ii-C's only one). `fit_rtr`'s Steihaug-Toint solver, curvature-disagreement fallback,
//! and radius rule are reused unchanged.
//!
//! **Metric: identity.** Unlike `occasion_fit.rs`'s `assemble_occasion_metric` (an
//! expected-information block-diagonal preconditioner), this phase uses the identity metric — an
//! ordinary (unpreconditioned) trust-region Newton-CG on the exact observed Hessian. Because
//! acceptance always uses the exact objective, an imperfect (or absent) preconditioner changes the
//! convergence path, never the fitted point — the same argument `assemble_occasion_metric`'s own
//! doc comment makes for its block-diagonal approximation, one step further. A declared
//! expected-information metric for the group-hub case is a legitimate follow-up if the identity
//! metric is ever found to cost real iterations on a production-scale cohort, not attempted here.
//!
//! **Warm-start caching (issue #81 axis 1 phase 4b-ii-F).** A master
//! `mantra_engine::group_execution::GroupModeCache`, mirroring `occasion_fit.rs`'s
//! `OccasionSubjectModeCache`, seeds every group's mode search from its last *accepted* value
//! rather than a cold `[0,...,0]` start. Only accepted trust-region steps write to the master
//! cache — a rejected trial's evaluation reads the master cache but never mutates it, so no
//! rollback logic is needed. Paired with a second, more consequential fix in
//! `group_joint_mode_search` itself: every one of the logdet gradient's own `2*theta_dim`
//! per-group re-solves was *already* warm-started (seeded from the unperturbed mode within the
//! same closure evaluation) but used the plain `LineSearchMerit::ObjectiveValue`, whose
//! exact-decrease requirement a warm-started search cannot satisfy in floating point — so those
//! re-solves were silently burning their full `eta_max_iterations` budget on every call, the same
//! stall pattern `occasion_execution.rs` already documents and works around with
//! `LineSearchMerit::ObjectiveValueWithRoundoffSlack`.
//!
//! **What this did and did not fix, verified against the real MBMA trial-nested fixture**
//! (`biomarker_meta_analysis.trial_nested.model.json`, 4 groups × 5 subjects, nonlinear
//! `generic_ode` + `aggregate_likelihood`): before this phase, `mantra fit-group` did not finish
//! in 15+ minutes at 15 iterations (killed, inconclusive — the merit stall above). After, 8
//! iterations complete in ~9.5 minutes with the gradient norm dropping three orders of magnitude
//! (1217 → 2109 → 777 → 115 → 15.0 → 23.8 → 8.6 → 0.82) — the pathological "never finishes"
//! failure mode is gone and the fit is genuinely converging, not merely surviving. What remains is
//! a real, separate cost: each iteration still costs on the order of a minute, so a full run to
//! `RuntimePolicy::default()`'s gradient tolerance (`1e-5`) at this scale should still budget on
//! the order of ten to twenty minutes, not the sub-second cost of the small closed-form synthetic
//! model in `crates/mantra-fit/tests/group_fit.rs` — recorded here so phase 4b-ii-G's own
//! real-fixture recovery run sizes its iteration/time budget accordingly rather than assuming this
//! fix made the real fixture cheap outright.

use mantra_data::SegmentedPopulation;
use mantra_engine::group_execution::GroupModeCache;
use mantra_engine::solve_cholesky;
use mantra_information::{population_group_laplace_nll_closure, GroupPopulationClosure};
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
pub struct GroupFitConfig {
    pub fit: FitConfig,
    pub logdet_step: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupFitResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    pub boundary_diagnostics: Vec<String>,
    pub group_count: usize,
    /// Every group's own joint mode, Laplace NLL, convergence status, and arrow-derived posterior
    /// variance at the final accepted point — computed as part of the fit's own objective/gradient
    /// loop, so surfacing it here is free.
    pub group_closures: Vec<mantra_information::GroupLaplaceClosure>,
    /// Populated by an uncertainty orchestration layer, mirroring
    /// [`crate::occasion_fit::OccasionFitResult::uncertainty`] — `mantra fit-group` adds this by
    /// calling [`crate::group_uncertainty::estimate_group_parameter_uncertainty`] unless
    /// `--no-uncertainty` is passed. `None` on a fit result that has not yet had uncertainty
    /// estimated against it (`#[serde(default)]` keeps older bundled `GroupFitResult` JSON
    /// deserializing).
    #[serde(default)]
    pub uncertainty: Option<crate::group_uncertainty::GroupParameterUncertaintyReport>,
}

/// `[fixed(p); residual(r); omega(o); sigma_group(t)]` (`theta` order) index of chart-order
/// coordinate `i` (`[fixed(p); omega(o); sigma_group(t); residual(r)]`) — the group-hub analogue
/// of `occasion_fit::chart_to_theta`, with `pi`/`rho` always zero-width (a group-bearing plan
/// never also carries an occasion/period block).
fn chart_to_theta(i: usize, p: usize, o: usize, t: usize, r: usize) -> usize {
    if i < p {
        i
    } else if i < p + o {
        p + r + (i - p)
    } else if i < p + o + t {
        p + r + o + (i - p - o)
    } else {
        p + (i - p - o - t)
    }
}

#[allow(clippy::needless_range_loop)]
fn derivatives_at_chart(
    coordinates: &JointCoordinates,
    closure: &GroupPopulationClosure,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let p = coordinates.fixed.len();
    let o = coordinates.omega.len();
    let t = coordinates.sigma_group.len();
    let r = coordinates.residual.len();
    let d = p + o + t + r;
    let mut gradient = vec![0.0; d];
    let mut hessian = vec![vec![0.0; d]; d];
    for i in 0..d {
        let ti = chart_to_theta(i, p, o, t, r);
        gradient[i] = closure.gradient[ti];
        for j in 0..d {
            hessian[i][j] = closure.hessian[ti][chart_to_theta(j, p, o, t, r)];
        }
    }
    (gradient, hessian)
}

/// Fits a model with a single, unparented group-level random-effect block (see the module doc).
pub fn fit_trust_region_group_experimental(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &GroupFitConfig,
) -> Result<GroupFitResult> {
    if initial.group_chain.len() != 1 || initial.group_chain[0].parent.is_some() {
        return Err(MantraError::Validation(
            "fit_trust_region_group_experimental needs a compiled plan with exactly one, \
unparented group-level random-effect block (issue #81 axis 1 phase 4b-ii+ scope)"
                .into(),
        ));
    }
    initial.reject_any_held("fit_trust_region_group_experimental")?;
    // Issue #81 axis 3 phase 9d: no guard needed any more. This fitter uses an identity metric
    // (see the module doc) with gradient/Hessian from `population_group_laplace_nll_closure`,
    // already confirmed to need zero changes for a Subject- or Group-level residual-effect binding
    // (phase 9b) — the only two levels a group-only (no occasion/period block) model could ever
    // declare.
    let fit = &config.fit;

    let mut model = initial.clone();
    let mut coordinates = read_coordinates(&model)?;
    let mut x_k = coordinates.to_vec();

    // Not captured by a persistent closure: the loop below needs to mutate `cache` after an
    // accepted step while `evaluate` is still in scope, so `cache` is passed explicitly at each
    // call site instead.
    let mut cache = GroupModeCache::new();
    let evaluate =
        |model: &ExecutableModelPlan, cache: &GroupModeCache| -> Result<GroupPopulationClosure> {
            population_group_laplace_nll_closure(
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
            "{non_converged_groups} of {} groups' [kappa_g; eta] mode did not converge at the \
fitted point",
            current_closure.group_closures.len()
        ));
    }
    boundary_diagnostics.extend(covariance_boundary_diagnostics(&model)?);

    Ok(GroupFitResult {
        optimizer: "group_trust_region_experimental".into(),
        metric: "identity (issue #81 axis 1 phase 4b-ii-E: no expected-information metric built \
this phase, see module doc)"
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
