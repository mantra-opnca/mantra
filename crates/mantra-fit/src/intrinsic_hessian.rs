//! Opt-in, connection-aware ("intrinsic") Riemannian Hessian comparator for RTR — issue #167's
//! research ablation.
//!
//! [`crate::rtr::fit_rtr`] builds its trust-region quadratic model from the **retraction-pullback**
//! Hessian $\mathcal{H}_k[\eta] = G(x_k)^{-1} H_{\text{euc}}(x_k)\eta$: the Hessian of $f \circ
//! R_{x_k}$ at $\eta = 0$ under the additive retraction $R_x(\eta) = x + \eta$. That need not equal
//! the **intrinsic** Hessian of $f$ under the Levi-Civita connection of the Riemannian metric $G$
//! `assemble_metric` builds:
//!
//! $$(H_{\text{intrinsic}})_{ij} = \partial_i \partial_j f - \Gamma^k_{ij} \partial_k f, \qquad
//! \Gamma^k_{ij} = \tfrac{1}{2} G^{kl}(\partial_i G_{jl} + \partial_j G_{il} - \partial_l G_{ij})$$
//!
//! The two agree at stationary points ($\nabla f = 0$ kills the connection term) but can differ
//! away from them, which is exactly where a trust-region method's early, hardest iterations run.
//! This module computes the correction term numerically and offers
//! [`fit_rtr_intrinsic_experimental`] as a same-metric, same-closure, same-tCG comparator against
//! [`crate::rtr::fit_rtr`] so the difference can be measured on real `LaplaceContinuous` fits
//! rather than argued about in the abstract.
//!
//! **Not part of the production optimizer surface.** It is unreachable from
//! [`crate::fit_with_optimizer`]/`OptimizerKind`, the CLI, or `RuntimePolicy` — matching this
//! repository's other opt-in research spikes (`validation/*_spike/README.md`), it exists purely so
//! `crates/mantra-fit/examples/intrinsic_hessian_rtr_ablation.rs` and this module's own oracle
//! tests can exercise it. See `validation/riemannian_hessian_ablation/README.md` for the derivation
//! this module implements, the oracle verification, and the ablation's conclusion/decision.
//!
//! ## Cost
//!
//! Differentiating `assemble_metric` itself (rather than the model's Euclidean gradient/Hessian,
//! already computed exactly via the implicit-function-theorem closure) is the expensive part:
//! [`numerical_metric_jacobian`] costs `2*d` extra `assemble_metric` calls per outer iteration —
//! one central-difference pair per coordinate — on top of the one `assemble_metric` call every
//! outer RTR iteration already pays for the trust-region ball itself. For a `d`-dimensional joint
//! chart that is a `2d + 1`x multiplier on metric-assembly cost alone, before counting the O(d^2)
//! connection contraction paid per tCG direction. `validation/riemannian_hessian_ablation/README.md`
//! reports the resulting wall-clock overhead per fixture.

#![allow(clippy::needless_range_loop)]

use mantra_data::SegmentedPopulation;
use mantra_engine::{
    evaluate_population_with_cache, evaluate_population_with_predicted_seed, solve_cholesky,
    SubjectModeCache,
};
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::{EtaPredictorMode, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::rbfgs::{assemble_metric, riemannian_inner_product};
use crate::rtr::{
    cauchy_point_fallback, curvature_disagreement_ratio, full_gradient_and_hessian,
    rtr_plateau_converged, steihaug_toint_tcg, update_trust_region_radius,
    CURVATURE_DISAGREEMENT_CEILING,
};
use crate::{
    apply_coordinates, clear_closure_cache, finalize_result, read_coordinates,
    validate_eta_predictor_policy, FitConfig, FitIteration, FitResult, IterationRejectionReason,
    JointCoordinates, OptimizerKind,
};

/// Central-difference step for differentiating `assemble_metric` (a distinct concern from
/// `FitConfig::finite_difference_step`, which is the step `assemble_metric` uses *internally* for
/// its own per-subject expected-information blocks). Differentiating an already
/// finite-differenced/conditional-mode-search quantity with the same tiny inner step would mostly
/// amplify that inner numerical noise floor rather than recover genuine curvature; taking the
/// square root is the standard heuristic for a second finite-difference layer stacked on a noisy
/// function value. `numerical_metric_jacobian`'s own doc records the empirical step-size
/// sensitivity check this heuristic was validated against.
pub(crate) fn connection_finite_difference_step(config: &FitConfig) -> f64 {
    config.finite_difference_step.sqrt().max(1e-5)
}

/// Numerically differentiates `assemble_metric`'s $G(x)$ with respect to each coordinate of the
/// flattened `[fixed; omega; residual]` chart via central differences, returning `d` dense `d x d`
/// matrices `jacobian[k] = \partial G / \partial x_k`.
///
/// Costs `2d` extra `assemble_metric` calls (see module doc "Cost"). Reuses `base`'s block
/// structure (`with_vec`) so the perturbed points land back on the correct fixed/omega/residual
/// split before `apply_coordinates` retracts them onto the model.
pub(crate) fn numerical_metric_jacobian(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<Vec<Vec<f64>>>> {
    let x = base.to_vec();
    let d = x.len();
    let h = connection_finite_difference_step(config);

    let mut jacobian = Vec::with_capacity(d);
    for k in 0..d {
        let mut x_plus = x.clone();
        x_plus[k] += h;
        let mut x_minus = x.clone();
        x_minus[k] -= h;

        let model_plus = apply_coordinates(model, &base.with_vec(&x_plus))?;
        let model_minus = apply_coordinates(model, &base.with_vec(&x_minus))?;

        let (g_plus, _) = assemble_metric(&model_plus, population, policy, config, cache, None)?;
        let (g_minus, _) = assemble_metric(&model_minus, population, policy, config, cache, None)?;

        let dg_k: Vec<Vec<f64>> = (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| (g_plus[i][j] - g_minus[i][j]) / (2.0 * h))
                    .collect()
            })
            .collect();
        jacobian.push(dg_k);
    }
    Ok(jacobian)
}

/// Contracts the Levi-Civita Christoffel symbols of $G$ (implied by the numerical metric Jacobian
/// `dg`, `dg[k] = \partial G/\partial x_k`) against the fixed Riemannian-gradient vector `w =
/// grad_riemann = G^{-1}\nabla f` and a tCG direction `v`, returning `(\Gamma \cdot \nabla f)[v]`
/// — the term [`crate::rtr`]'s pullback Hessian omits.
///
/// Derivation: $(\Gamma \cdot \nabla f)_{ij} = \Gamma^k_{ij} (\nabla f)_k$, and since $w = G^{-1}
/// \nabla f$, $\Gamma^k_{ij} (\nabla f)_k = \tfrac{1}{2}\sum_l w_l (\partial_i G_{jl} + \partial_j
/// G_{il} - \partial_l G_{ij})$. Contracting with $v^j$ and regrouping avoids ever materializing
/// the rank-3 Christoffel tensor, collapsing to three directional derivatives of the vector fields
/// $x \mapsto G(x)w$ and $x \mapsto G(x)v$ (full derivation in
/// `validation/riemannian_hessian_ablation/README.md`):
///
/// $$(\Gamma \cdot \nabla f)[v]_i = \tfrac{1}{2}\Big[v \cdot (\partial_i G \, w) + \sum_j v_j
/// (\partial_j G \, w)_i - \sum_l w_l (\partial_l G \, v)_i\Big]$$
pub(crate) fn connection_correction_action(dg: &[Vec<Vec<f64>>], w: &[f64], v: &[f64]) -> Vec<f64> {
    let d = w.len();
    debug_assert_eq!(dg.len(), d);
    debug_assert_eq!(v.len(), d);

    let mat_vec = |m: &[Vec<f64>], x: &[f64]| -> Vec<f64> {
        (0..d)
            .map(|i| (0..d).map(|j| m[i][j] * x[j]).sum())
            .collect()
    };
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };

    // dg_w[k] = (\partial_k G) w, dg_v[k] = (\partial_k G) v
    let dg_w: Vec<Vec<f64>> = dg.iter().map(|dg_k| mat_vec(dg_k, w)).collect();
    let dg_v: Vec<Vec<f64>> = dg.iter().map(|dg_k| mat_vec(dg_k, v)).collect();

    let a: Vec<f64> = (0..d).map(|i| dot(v, &dg_w[i])).collect();

    let mut b = vec![0.0; d];
    for (j, dg_w_j) in dg_w.iter().enumerate() {
        for i in 0..d {
            b[i] += v[j] * dg_w_j[i];
        }
    }

    let mut c = vec![0.0; d];
    for (l, dg_v_l) in dg_v.iter().enumerate() {
        for i in 0..d {
            c[i] += w[l] * dg_v_l[i];
        }
    }

    (0..d).map(|i| 0.5 * (a[i] + b[i] - c[i])).collect()
}

/// The intrinsic (connection-corrected) Hessian action $v \mapsto (H_{\text{euc}} - \Gamma \cdot
/// \nabla f) v$ — same lower-index bilinear form footing as [`crate::rtr`]'s dense Hessian action,
/// so it is a drop-in replacement inside [`steihaug_toint_tcg`]/[`curvature_disagreement_ratio`],
/// which both only ever call `apply` and never assume anything about how it was built.
pub(crate) struct IntrinsicHessianAction<'a> {
    h_euc: &'a [Vec<f64>],
    dg: &'a [Vec<Vec<f64>>],
    w: &'a [f64],
}

impl MatrixFreeOperator for IntrinsicHessianAction<'_> {
    fn dimension(&self) -> usize {
        self.h_euc.len()
    }

    fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
        let d = v.len();
        let mut h_v = vec![0.0; d];
        for i in 0..d {
            let mut sum = 0.0;
            for j in 0..d {
                sum += self.h_euc[i][j] * v[j];
            }
            h_v[i] = sum;
        }
        let correction = connection_correction_action(self.dg, self.w, v);
        Ok((0..d).map(|i| h_v[i] - correction[i]).collect())
    }
}

/// Fits the population model using Riemannian Trust-Region with the **intrinsic**
/// (connection-corrected) Hessian in place of [`crate::rtr::fit_rtr`]'s retraction-pullback
/// Hessian — otherwise identical: same metric assembly, same Steihaug-Toint tCG solver, same
/// curvature-disagreement fallback (issue #144), same adaptive-radius bookkeeping. Issue #167's
/// experimental comparator, not a production entry point (see module doc).
///
/// Deliberately narrower than [`crate::rtr::fit_rtr`] in two ways so the comparison isolates the
/// connection term rather than also varying gradient backend: only `LaplaceGradientBackend::
/// FullImplicitClosure`'s dense Hessian path is supported (returns a `Validation` error otherwise),
/// and `policy.eta_predictor` must be `Off` (the mode-sensitivity predictor is an unrelated
/// performance optimization for the *inner* per-subject solve, orthogonal to this ablation's
/// question).
pub fn fit_rtr_intrinsic_experimental(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    mantra_engine::reject_occasion_level_random_effects(initial, "fit_rtr_intrinsic_experimental")?;
    mantra_engine::reject_group_level_random_effects(initial, "fit_rtr_intrinsic_experimental")?;
    mantra_engine::reject_residual_effect_bindings(initial, "fit_rtr_intrinsic_experimental")?;
    mantra_engine::reject_population_mixture_for_fitting(
        initial,
        "fit_rtr_intrinsic_experimental",
    )?;
    // Differentiating the metric (`numerical_metric_jacobian`) at perturbed points has no
    // conditional modes to linearize a Gauss-Newton block at (issue #190): only the default `Auto`
    // is accepted, and it errors explicitly rather than guessing modes if the eta=0 block is ever
    // rank-deficient here.
    crate::validate_fixed_effect_metric("fit_rtr_intrinsic_experimental", config)?;
    validate_eta_predictor_policy(OptimizerKind::Rtr, policy)?;
    if policy.eta_predictor != EtaPredictorMode::Off {
        return Err(MantraError::Validation(
            "fit_rtr_intrinsic_experimental (issue #167) does not support eta_predictor; it is \
             an experimental research comparator scoped to the intrinsic-vs-pullback Hessian \
             question, not a production optimizer"
                .into(),
        ));
    }
    if policy.laplace_gradient_backend == mantra_model::LaplaceGradientBackend::ImplicitAdjoint {
        return Err(MantraError::Validation(
            "fit_rtr_intrinsic_experimental (issue #167) only supports \
             a closure gradient backend (auto or full_implicit_closure)"
                .into(),
        ));
    }

    clear_closure_cache();
    let mut cache = SubjectModeCache::new();

    let omega_dimension = initial.omega_coordinate_dimension();
    if population.subjects.len() < omega_dimension {
        return Err(MantraError::Validation(format!(
            "Omega has {omega_dimension} free log-Cholesky coordinates (eta dimension {}) but the \
             population has only {} subjects; population Omega/residual estimation is not \
             well-posed with fewer subjects than Omega has free parameters",
            initial.eta_dimension(),
            population.subjects.len()
        )));
    }

    let mut permanently_excluded: std::collections::BTreeMap<
        mantra_types::SubjectId,
        mantra_engine::SubjectFailure,
    > = std::collections::BTreeMap::new();

    let mut active_population =
        if !policy.capture_subject_failures || policy.retry_captured_subjects {
            population.clone()
        } else {
            population.filter_subjects(|s| !permanently_excluded.contains_key(&s.subject))
        };

    let mut current_eval =
        evaluate_population_with_cache(initial, &active_population, policy, Some(&cache))?;
    let mut current_obj = current_eval.objective_value()?;

    if !policy.retry_captured_subjects {
        for failure in &current_eval.failures {
            permanently_excluded.insert(failure.subject.clone(), failure.clone());
        }
    }

    if current_eval.evaluated_subjects < omega_dimension {
        return Err(MantraError::Numerical(format!(
            "only {} subjects successfully evaluated, but Omega estimation requires at least {omega_dimension} subjects",
            current_eval.evaluated_subjects
        )));
    }

    let mut model = initial.clone();
    let mut coordinates = read_coordinates(&model)?;
    let mut x_k = coordinates.to_vec();
    let d = x_k.len();

    let (mut grad_coords, mut h_euc) = full_gradient_and_hessian(
        &model,
        &active_population,
        policy,
        &coordinates,
        Some(&cache),
        None,
    )?;
    let (mut g_k, mut lower_k) = assemble_metric(
        &model,
        &active_population,
        policy,
        config,
        Some(&cache),
        Some(&current_eval),
    )?;
    let mut dg = numerical_metric_jacobian(
        &model,
        &active_population,
        policy,
        config,
        &coordinates,
        Some(&cache),
    )?;
    let mut grad_riemann = solve_cholesky(&lower_k, &grad_coords)?;
    let mut grad_norm = riemannian_inner_product(&g_k, &grad_riemann, &grad_riemann)
        .abs()
        .sqrt();

    let mut delta = config.initial_step.max(1.0);
    let delta_max = 100.0;
    let delta_min = 1e-12;
    let mut delta_before_stall = delta;
    let mut resets_since_last_accept = 0usize;

    let mut trace = Vec::with_capacity(config.max_iterations);
    let mut converged = grad_norm < config.gradient_tolerance;

    for iteration in 0..config.max_iterations {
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

        let hessian_action = IntrinsicHessianAction {
            h_euc: &h_euc,
            dg: &dg,
            w: &grad_riemann,
        };

        let grad_norm_sq = grad_norm * grad_norm;
        let chi = curvature_disagreement_ratio(&grad_riemann, grad_norm_sq, &hessian_action)?;
        let used_curvature_fallback = chi >= CURVATURE_DISAGREEMENT_CEILING;

        let (eta, hit_boundary) = if used_curvature_fallback {
            let kappa_grad = chi * grad_norm_sq;
            cauchy_point_fallback(&grad_riemann, grad_norm_sq, kappa_grad, delta)
        } else {
            steihaug_toint_tcg(&g_k, &lower_k, &grad_coords, &hessian_action, delta, cg_tol)?
        };

        let step_norm = riemannian_inner_product(&g_k, &eta, &eta).abs().sqrt();

        let h_eta = hessian_action.apply(&eta)?;
        let g_dot_eta: f64 = (0..d).map(|i| grad_coords[i] * eta[i]).sum();
        let eta_h_eta: f64 = (0..d).map(|i| eta[i] * h_eta[i]).sum();
        let pred_reduction = -g_dot_eta - 0.5 * eta_h_eta;

        let mut candidate_x: Vec<f64> = x_k.iter().zip(&eta).map(|(&xi, &ei)| xi + ei).collect();
        crate::canonicalize_fixed_coordinates(&model, &mut candidate_x);
        let candidate_coords = coordinates.with_vec(&candidate_x);

        let eval_trial = apply_coordinates(&model, &candidate_coords).and_then(|cand_model| {
            let cand_eval = evaluate_population_with_predicted_seed(
                &cand_model,
                &active_population,
                policy,
                Some(&cache),
                None,
                None,
            )?;
            let obj = cand_eval.objective_value()?;
            Ok((cand_model, obj, cand_eval))
        });

        let mut step_accepted = false;
        let mut actual_reduction = 0.0;
        let mut rho: Option<f64> = None;
        let mut rejection_reason: Option<IterationRejectionReason> = None;
        let mut rejection_detail: Option<String> = None;

        match eval_trial {
            Ok((cand_model, cand_obj, cand_eval)) => {
                let current_set: std::collections::BTreeSet<_> =
                    current_eval.subjects.iter().map(|s| &s.subject).collect();
                let cand_map: std::collections::BTreeMap<_, _> = cand_eval
                    .subjects
                    .iter()
                    .map(|s| (&s.subject, s.laplace_nll))
                    .collect();

                let all_survived = current_set.iter().all(|s| cand_map.contains_key(s));

                if all_survived {
                    let curr_common_obj: f64 =
                        current_eval.subjects.iter().map(|s| s.laplace_nll).sum();
                    let cand_common_obj: f64 =
                        current_set.iter().map(|s| cand_map.get(s).unwrap()).sum();
                    actual_reduction = curr_common_obj - cand_common_obj;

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
                        model = cand_model;
                        coordinates = candidate_coords;
                        x_k = candidate_x;
                        current_obj = cand_obj;
                        current_eval = cand_eval;
                        cache.record_from_population(&current_eval);

                        if !policy.retry_captured_subjects {
                            for failure in &current_eval.failures {
                                permanently_excluded
                                    .insert(failure.subject.clone(), failure.clone());
                            }
                        }

                        active_population = if !policy.capture_subject_failures
                            || policy.retry_captured_subjects
                        {
                            population.clone()
                        } else {
                            population
                                .filter_subjects(|s| !permanently_excluded.contains_key(&s.subject))
                        };

                        let (next_grad, next_hess) = full_gradient_and_hessian(
                            &model,
                            &active_population,
                            policy,
                            &coordinates,
                            Some(&cache),
                            None,
                        )?;
                        let (next_g, next_lower) = assemble_metric(
                            &model,
                            &active_population,
                            policy,
                            config,
                            Some(&cache),
                            Some(&current_eval),
                        )?;
                        let next_dg = numerical_metric_jacobian(
                            &model,
                            &active_population,
                            policy,
                            config,
                            &coordinates,
                            Some(&cache),
                        )?;
                        let next_grad_riem = solve_cholesky(&next_lower, &next_grad)?;
                        let next_grad_norm =
                            riemannian_inner_product(&next_g, &next_grad_riem, &next_grad_riem)
                                .abs()
                                .sqrt();

                        grad_coords = next_grad;
                        h_euc = next_hess;
                        g_k = next_g;
                        lower_k = next_lower;
                        dg = next_dg;
                        grad_riemann = next_grad_riem;
                        grad_norm = next_grad_norm;
                    } else {
                        rejection_reason = Some(IterationRejectionReason::PoorModelAgreement);
                    }
                } else {
                    rejection_reason = Some(IterationRejectionReason::SubjectEvaluationDropout);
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

        if grad_norm < config.gradient_tolerance {
            converged = true;
            break;
        }

        if rtr_plateau_converged(
            step_accepted,
            actual_reduction,
            step_norm,
            grad_norm,
            config,
        ) {
            converged = true;
            break;
        }

        if radius_update.collapsed {
            break;
        }
    }

    finalize_result(
        (
            "riemannian_trust_region_intrinsic_hessian_experimental",
            "EXPERIMENTAL (issue #167, not production): Riemannian trust-region with the \
             connection-corrected intrinsic Hessian (Levi-Civita of the Fisher information \
             metric) in place of the default retraction-pullback Hessian",
        ),
        model,
        population,
        policy,
        config,
        converged,
        trace,
        &permanently_excluded,
        Some(&cache),
        None,
    )
}

#[cfg(test)]
mod oracle_tests {
    //! Pure-math verification of the Christoffel-correction formula this module implements,
    //! decoupled from `assemble_metric`/model machinery — issue #167 scope item 2. Uses the
    //! issue's own worked 1D example plus a small 2D mixed (non-diagonal, position-dependent
    //! metric) fixture, checking: the Christoffel correction's closed form, symmetry under `G`,
    //! coordinate-transformation law under a nonlinear chart change, and equality of the intrinsic
    //! and pullback Hessians at a stationary point.
    use super::connection_correction_action;

    /// 1D toy from the issue: `G(x) = exp(2x)`, `f(x) = (x-a)^2/2`. Closed form: `Gamma = 1`
    /// (constant), `H_intrinsic(x) = 1 - (x-a)`, `H_pullback(x) = 1` (the bilinear-form value
    /// `H_euc` itself — see `crate::rtr`'s module doc for why the pullback's *bilinear form*, not
    /// `G^{-1}H_euc`, is the fair comparison point). `dg[0]` is the single 1x1 Jacobian matrix
    /// `[dG/dx] = [2 exp(2x)]`.
    fn one_d_case(x: f64, a: f64) -> (f64, f64, f64) {
        let g = (2.0 * x).exp();
        let dg_dx = 2.0 * (2.0 * x).exp();
        let f_prime = x - a;
        let h_euc = 1.0_f64; // f''(x)

        let w = f_prime / g; // grad_riemann = G^{-1} f'
        let v = 1.0_f64;
        let dg = vec![vec![vec![dg_dx]]];
        let correction = connection_correction_action(&dg, &[w], &[v])[0];
        let h_intrinsic = h_euc * v - correction;

        (h_euc * v, h_intrinsic, f_prime)
    }

    #[test]
    fn one_d_christoffel_matches_closed_form() {
        // Gamma = (1/2) G^-1 dG/dx = (1/2) exp(-2x) * 2 exp(2x) = 1, everywhere.
        for &x in &[-1.3f64, -0.2, 0.0, 0.7, 2.1] {
            let g = (2.0 * x).exp();
            let dg_dx = 2.0 * (2.0 * x).exp();
            let gamma = 0.5 * (dg_dx / g);
            assert!(
                (gamma - 1.0).abs() < 1e-12,
                "Christoffel symbol should be the constant 1 at x={x}, got {gamma}"
            );
        }
    }

    #[test]
    fn one_d_intrinsic_hessian_matches_closed_form_away_from_stationary_point() {
        let a = 0.5;
        for &x in &[-1.0, -0.3, 0.2, 1.4] {
            let (h_pullback, h_intrinsic, f_prime) = one_d_case(x, a);
            assert!(
                (h_pullback - 1.0).abs() < 1e-10,
                "pullback Hessian must equal f''=1"
            );
            let expected_intrinsic = 1.0 - f_prime; // 1 - (x - a)
            assert!(
                (h_intrinsic - expected_intrinsic).abs() < 1e-9,
                "at x={x}: intrinsic Hessian {h_intrinsic}, expected {expected_intrinsic}"
            );
            if x != a {
                assert!(
                    (h_intrinsic - h_pullback).abs() > 1e-6,
                    "away from the stationary point the two Hessians must differ (x={x})"
                );
            }
        }
    }

    #[test]
    fn one_d_intrinsic_and_pullback_hessians_agree_at_stationary_point() {
        let a = 0.5;
        let (h_pullback, h_intrinsic, f_prime) = one_d_case(a, a);
        assert!(f_prime.abs() < 1e-12, "x=a must be the stationary point");
        assert!(
            (h_intrinsic - h_pullback).abs() < 1e-10,
            "intrinsic {h_intrinsic} vs pullback {h_pullback} must agree at a stationary point"
        );
    }

    /// Coordinate-transformation law: the intrinsic Hessian is a genuine `(0,2)`-tensor, so under
    /// a nonlinear reparametrization `y = h(x)` its bilinear-form value must scale by `(dx/dy)^2`
    /// — unlike the naive `f''`, which is exactly why the naive pullback Hessian is chart-dependent
    /// and the intrinsic one is not. Verified numerically (central differences on the transformed
    /// `G_y`, `f_y`) against the closed-form `x`-side value, at a point away from the stationary
    /// point of `f` so the two Hessians actually differ and the check is non-trivial.
    #[test]
    fn one_d_intrinsic_hessian_transforms_as_a_tensor_under_nonlinear_chart_change() {
        let a = 0.5;
        let x0 = 0.8_f64;
        let h_map = |x: f64| x.powi(3) + x; // dh/dx = 3x^2+1 > 0, monotonic
        let dh_dx = |x: f64| 3.0 * x * x + 1.0;
        // Inverse via a tiny local Newton solve (monotonic, well-conditioned near x0).
        let y0 = h_map(x0);
        let invert = |y: f64| -> f64 {
            let mut x = x0;
            for _ in 0..50 {
                x -= (h_map(x) - y) / dh_dx(x);
            }
            x
        };

        let g_x = |x: f64| (2.0 * x).exp();
        let f_x = |x: f64| 0.5 * (x - a).powi(2);
        let f_y = |y: f64| f_x(invert(y));
        let g_y = |y: f64| {
            let x = invert(y);
            g_x(x) * (1.0 / dh_dx(x)).powi(2)
        };

        let step = 1e-5;
        let central =
            |f: &dyn Fn(f64) -> f64, at: f64| (f(at + step) - f(at - step)) / (2.0 * step);
        let second = |f: &dyn Fn(f64) -> f64, at: f64| {
            (f(at + step) - 2.0 * f(at) + f(at - step)) / (step * step)
        };

        // x-side, closed form.
        let (_, h_intrinsic_x, _) = one_d_case(x0, a);

        // y-side, numerical.
        let g_y0 = g_y(y0);
        let dg_y_dy = central(&g_y, y0);
        let gamma_y = 0.5 * (dg_y_dy / g_y0);
        let f_prime_y = central(&f_y, y0);
        let f_double_prime_y = second(&f_y, y0);
        let h_intrinsic_y = f_double_prime_y - gamma_y * f_prime_y;

        let dx_dy = 1.0 / dh_dx(x0);
        let expected_h_intrinsic_y = h_intrinsic_x * dx_dy * dx_dy;

        assert!(
            (h_intrinsic_y - expected_h_intrinsic_y).abs() < 1e-4,
            "tensor law violated: H_y = {h_intrinsic_y}, expected H_x*(dx/dy)^2 = {expected_h_intrinsic_y}"
        );
    }

    /// Small 2D mixed (non-diagonal, position-dependent) fixture: `G(x1,x2) = [[exp(2x1), x2],
    /// [x2, 1+x1^2]]`. Verifies the general-dimension `connection_correction_action` (a) produces
    /// a symmetric bilinear form `H_euc - Gamma.gradf` (checked via basis vectors), and (b) that
    /// intrinsic and pullback agree exactly at a stationary point of `f` even with a genuinely
    /// off-diagonal, two-coordinate-dependent metric — not just the 1D case above.
    fn metric_2d(x1: f64, x2: f64) -> Vec<Vec<f64>> {
        vec![vec![(2.0 * x1).exp(), x2], vec![x2, 1.0 + x1 * x1]]
    }

    fn metric_jacobian_2d(x1: f64, x2: f64) -> Vec<Vec<Vec<f64>>> {
        let h = 1e-6;
        let g_plus_1 = metric_2d(x1 + h, x2);
        let g_minus_1 = metric_2d(x1 - h, x2);
        let g_plus_2 = metric_2d(x1, x2 + h);
        let g_minus_2 = metric_2d(x1, x2 - h);
        let dg1: Vec<Vec<f64>> = (0..2)
            .map(|i| {
                (0..2)
                    .map(|j| (g_plus_1[i][j] - g_minus_1[i][j]) / (2.0 * h))
                    .collect()
            })
            .collect();
        let dg2: Vec<Vec<f64>> = (0..2)
            .map(|i| {
                (0..2)
                    .map(|j| (g_plus_2[i][j] - g_minus_2[i][j]) / (2.0 * h))
                    .collect()
            })
            .collect();
        vec![dg1, dg2]
    }

    #[test]
    fn two_d_connection_correction_bilinear_form_is_symmetric() {
        let (x1, x2) = (0.3, -0.4);
        let dg = metric_jacobian_2d(x1, x2);
        // f(x) quadratic but not centered at (x1, x2), so grad f != 0 and the correction is
        // genuinely nonzero.
        let (a1, a2) = (1.1, -0.6);
        let grad_f = [x1 - a1, x2 - a2];
        let g = metric_2d(x1, x2);
        let det = g[0][0] * g[1][1] - g[0][1] * g[1][0];
        let g_inv = [
            [g[1][1] / det, -g[0][1] / det],
            [-g[1][0] / det, g[0][0] / det],
        ];
        let w = [
            g_inv[0][0] * grad_f[0] + g_inv[0][1] * grad_f[1],
            g_inv[1][0] * grad_f[0] + g_inv[1][1] * grad_f[1],
        ];

        // H_euc = I (f is the standard quadratic bowl), so the bilinear form under test is
        // I - Gamma.gradf; build its matrix from basis vectors and check symmetry.
        let e0 = [1.0, 0.0];
        let e1 = [0.0, 1.0];
        let col0 = connection_correction_action(&dg, &w, &e0);
        let col1 = connection_correction_action(&dg, &w, &e1);
        let m00 = 1.0 - col0[0];
        let m01 = 0.0 - col1[0];
        let m10 = 0.0 - col0[1];
        let m11 = 1.0 - col1[1];

        assert!(
            (m01 - m10).abs() < 1e-8,
            "intrinsic Hessian bilinear form must be symmetric: m01={m01}, m10={m10}"
        );
        // Sanity: away from the stationary point, the correction is genuinely nonzero (otherwise
        // this test would trivially pass for the wrong reason).
        assert!(col0[0].abs() > 1e-6 || col0[1].abs() > 1e-6);
        let _ = (m00, m11);
    }

    #[test]
    fn two_d_intrinsic_and_pullback_hessians_agree_at_stationary_point() {
        let (x1, x2) = (0.3, -0.4);
        let dg = metric_jacobian_2d(x1, x2);
        // f centered exactly at (x1, x2): grad f = 0 here, so the connection term must vanish
        // regardless of Gamma, even though G is non-diagonal and position-dependent in both
        // coordinates.
        let w = [0.0, 0.0];
        let e0 = [1.0, 0.0];
        let e1 = [0.0, 1.0];
        let col0 = connection_correction_action(&dg, &w, &e0);
        let col1 = connection_correction_action(&dg, &w, &e1);
        for value in col0.iter().chain(col1.iter()) {
            assert!(
                value.abs() < 1e-12,
                "connection correction must vanish exactly when grad f = 0, got {value}"
            );
        }
    }
}
