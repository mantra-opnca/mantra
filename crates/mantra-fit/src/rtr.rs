//! Riemannian Trust-Region (RTR) optimizer on the product manifold
//! $\mathcal{M} = \mathbb{R}^p \times \operatorname{SPD}(q) \times \mathbb{R}_+^r$.
//!
//! RTR solves the trust-region subproblem in tangent space $T_{x_k}\mathcal{M}$ endowed with the
//! Fisher Information Riemannian metric $\langle u, v \rangle_{x_k} = u^T G(x_k) v$:
//!
//! $$\min_{\eta \in T_{x_k}\mathcal{M}, \|\eta\|_{x_k} \le \Delta_k} m_k(\eta) = f(x_k) + \langle \operatorname{grad} f(x_k), \eta \rangle_{x_k} + \frac{1}{2} \langle \mathcal{H}_k[\eta], \eta \rangle_{x_k}$$
//!
//! where $\operatorname{grad} f(x_k) = G(x_k)^{-1} \nabla f(x_k)$ is the Riemannian gradient, and
//! $\mathcal{H}_k[\eta] = G(x_k)^{-1} H_{\text{euc}}(x_k) \eta$ is the Riemannian Hessian operator
//! derived from the exact implicit-function-theorem population Hessian $H_{\text{euc}} = \nabla^2 f(x_k)$
//! (issue #27).
//!
//! Subproblems are solved via Steihaug-Toint truncated conjugate gradient (tCG):
//! 1. Handles positive, zero, and negative curvature directions gracefully.
//! 2. Finds the exact positive boundary intersection $\tau > 0$ such that $\|\eta + \tau p\|_{x_k} = \Delta_k$
//!    when negative curvature ($p^T H p \le 0$) or boundary transgression is encountered.
//! 3. Evaluates model vs. actual objective reduction $\rho_k = \frac{\Delta f}{\Delta m}$
//!    along retraction $R_{x_k}(\eta) = x_k + \eta$, dynamically expanding or shrinking trust-region radius $\Delta_k$.

#![allow(clippy::needless_range_loop)]

use mantra_data::SegmentedPopulation;
use mantra_engine::{evaluate_population_with_cache, solve_cholesky, SubjectModeCache};
use mantra_information::population_laplace_nll_implicit_function_theorem_closure_cached;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::rbfgs::{assemble_metric, riemannian_inner_product};
use crate::{
    apply_coordinates, block_offsets, clear_closure_cache, finalize_result, read_coordinates,
    validate_eta_predictor_policy, FitConfig, FitIteration, FitResult, JointCoordinates,
    OptimizerKind,
};

/// Computes the exact population Laplace NLL gradient and Hessian in coordinate order
/// `[fixed; omega; residual]`.
fn full_gradient_and_hessian(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let candidate = apply_coordinates(model, base)?;
    let (p, r) = block_offsets(&candidate);
    let o = base.omega.len();
    let d = p + o + r;

    let (gradient_decomp, hessian_decomp) =
        population_laplace_nll_implicit_function_theorem_closure_cached(
            &candidate, population, policy, cache,
        )?;

    let theta = &gradient_decomp.gradient.values;
    let h_raw = &hessian_decomp.information.values;

    let coord_to_closure = |i: usize| -> usize {
        if i < p {
            i
        } else if i < p + o {
            p + r + (i - p)
        } else {
            p + (i - p - o)
        }
    };

    let mut grad = vec![0.0; d];
    for i in 0..d {
        grad[i] = theta[coord_to_closure(i)];
    }

    let mut hess = vec![vec![0.0; d]; d];
    for i in 0..d {
        let ci = coord_to_closure(i);
        for j in 0..d {
            let cj = coord_to_closure(j);
            hess[i][j] = h_raw[ci][cj];
        }
    }

    Ok((grad, hess))
}

/// Solves the scalar boundary root equation $\|\eta + \tau p\|_G^2 = \Delta^2$ for positive $\tau > 0$:
/// $\langle p, p \rangle_G \tau^2 + 2 \langle \eta, p \rangle_G \tau + (\langle \eta, \eta \rangle_G - \Delta^2) = 0$.
fn solve_boundary_intersection(g: &[Vec<f64>], eta: &[f64], p: &[f64], delta: f64) -> f64 {
    let p_dot_p = riemannian_inner_product(g, p, p);
    let eta_dot_p = riemannian_inner_product(g, eta, p);
    let eta_dot_eta = riemannian_inner_product(g, eta, eta);
    let c = eta_dot_eta - delta * delta;

    if p_dot_p <= 1e-16 {
        return 0.0;
    }

    let disc = (eta_dot_p * eta_dot_p - p_dot_p * c).max(0.0);
    (-eta_dot_p + disc.sqrt()) / p_dot_p
}

/// Steihaug-Toint truncated conjugate gradient (tCG) on tangent space $T_{x_k}\mathcal{M}$ endowed
/// with metric $G(x_k)$.
///
/// Solves:
/// $$
/// \min_{\eta \in \mathbb{R}^d, \|\eta\|_G \le \Delta}
/// g_{\text{euc}}^T \eta + \frac{1}{2} \eta^T H_{\text{euc}} \eta
/// $$
/// Returns $(\eta, \text{hit\_boundary})$.
fn steihaug_toint_tcg(
    g_metric: &[Vec<f64>],
    lower: &[Vec<f64>],
    g_euc: &[f64],
    h_euc: &[Vec<f64>],
    delta: f64,
    cg_tolerance: f64,
) -> Result<(Vec<f64>, bool)> {
    let d = g_euc.len();
    let mut eta = vec![0.0; d];

    // Initial Riemannian gradient r_0 = G^{-1} g_euc
    let mut r = solve_cholesky(lower, g_euc)?;
    let mut p: Vec<f64> = r.iter().map(|&ri| -ri).collect();

    let mut r_dot_r = riemannian_inner_product(g_metric, &r, &r);
    if r_dot_r.sqrt() < cg_tolerance {
        return Ok((eta, false));
    }

    for _ in 0..d {
        // Compute H_euc * p
        let mut hp = vec![0.0; d];
        for i in 0..d {
            let mut sum = 0.0;
            for j in 0..d {
                sum += h_euc[i][j] * p[j];
            }
            hp[i] = sum;
        }

        // Curvature kappa = p^T H_euc p = <p, G^{-1} H_euc p>_G
        let kappa: f64 = (0..d).map(|i| p[i] * hp[i]).sum();

        if kappa <= 0.0 {
            // Negative or zero curvature: follow ray to boundary of trust region
            let tau = solve_boundary_intersection(g_metric, &eta, &p, delta);
            for i in 0..d {
                eta[i] += tau * p[i];
            }
            return Ok((eta, true));
        }

        let alpha = r_dot_r / kappa;
        let mut next_eta = eta.clone();
        for i in 0..d {
            next_eta[i] += alpha * p[i];
        }

        let next_norm_sq = riemannian_inner_product(g_metric, &next_eta, &next_eta);
        if next_norm_sq >= delta * delta {
            // Candidate exceeds trust region: find boundary intersection
            let tau = solve_boundary_intersection(g_metric, &eta, &p, delta);
            for i in 0..d {
                eta[i] += tau * p[i];
            }
            return Ok((eta, true));
        }

        eta = next_eta;

        // Riemannian operator action: H_riem[p] = G^{-1} (H_euc * p)
        let h_riem_p = solve_cholesky(lower, &hp)?;
        for i in 0..d {
            r[i] += alpha * h_riem_p[i];
        }

        let next_r_dot_r = riemannian_inner_product(g_metric, &r, &r);
        if next_r_dot_r.sqrt() < cg_tolerance {
            return Ok((eta, false));
        }

        let beta = next_r_dot_r / r_dot_r;
        for i in 0..d {
            p[i] = -r[i] + beta * p[i];
        }
        r_dot_r = next_r_dot_r;
    }

    Ok((eta, false))
}

/// Fits the population model using Riemannian Trust-Region (RTR) on the product manifold.
pub fn fit_rtr(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    validate_eta_predictor_policy(OptimizerKind::Rtr, policy)?;
    clear_closure_cache();
    let mut cache = SubjectModeCache::new();

    let omega_dimension = initial.eta_dimension() * (initial.eta_dimension() + 1) / 2;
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

    let (mut grad_coords, mut hess_coords) = full_gradient_and_hessian(
        &model,
        &active_population,
        policy,
        &coordinates,
        Some(&cache),
    )?;

    let (mut g_k, mut lower_k) =
        assemble_metric(&model, &active_population, policy, config, Some(&cache))?;
    let grad_riemann = solve_cholesky(&lower_k, &grad_coords)?;
    let mut grad_norm = riemannian_inner_product(&g_k, &grad_riemann, &grad_riemann)
        .abs()
        .sqrt();

    let mut delta = config.initial_step.max(1.0);
    let delta_max = 100.0;
    let delta_min = 1e-12;

    let mut trace = Vec::with_capacity(config.max_iterations);
    let mut converged = grad_norm < config.gradient_tolerance;

    for iteration in 0..config.max_iterations {
        if converged {
            trace.push(FitIteration {
                iteration,
                objective: current_obj,
                gradient_norm: grad_norm,
                step: 0.0,
            });
            break;
        }

        // Steihaug-Toint tCG stopping tolerance
        let cg_tol = (grad_norm.sqrt() * 0.1).min(0.1) * grad_norm;
        let (eta, hit_boundary) =
            steihaug_toint_tcg(&g_k, &lower_k, &grad_coords, &hess_coords, delta, cg_tol)?;

        let step_norm = riemannian_inner_product(&g_k, &eta, &eta).abs().sqrt();

        // Predicted reduction: m(0) - m(eta) = -g_euc^T eta - 1/2 eta^T H_euc eta
        let mut h_eta = vec![0.0; d];
        for i in 0..d {
            for j in 0..d {
                h_eta[i] += hess_coords[i][j] * eta[j];
            }
        }
        let g_dot_eta: f64 = (0..d).map(|i| grad_coords[i] * eta[i]).sum();
        let eta_h_eta: f64 = (0..d).map(|i| eta[i] * h_eta[i]).sum();
        let pred_reduction = -g_dot_eta - 0.5 * eta_h_eta;

        // Retraction to product manifold
        let candidate_x: Vec<f64> = x_k.iter().zip(&eta).map(|(&xi, &ei)| xi + ei).collect();
        let candidate_coords = coordinates.with_vec(&candidate_x);

        let eval_trial = apply_coordinates(&model, &candidate_coords).and_then(|cand_model| {
            let cand_eval = evaluate_population_with_cache(
                &cand_model,
                &active_population,
                policy,
                Some(&cache),
            )?;
            let obj = cand_eval.objective_value()?;
            Ok((cand_model, obj, cand_eval))
        });

        let mut step_accepted = false;
        let mut actual_reduction = 0.0;

        match eval_trial {
            Ok((cand_model, cand_obj, cand_eval)) => {
                let current_set: std::collections::BTreeSet<_> =
                    current_eval.subjects.iter().map(|s| &s.subject).collect();
                let cand_map: std::collections::BTreeMap<_, _> = cand_eval
                    .subjects
                    .iter()
                    .map(|s| (&s.subject, s.laplace_nll))
                    .collect();

                let mut all_survived = true;
                for curr_subj in &current_set {
                    if !cand_map.contains_key(curr_subj) {
                        all_survived = false;
                        break;
                    }
                }

                if all_survived {
                    let curr_common_obj: f64 =
                        current_eval.subjects.iter().map(|s| s.laplace_nll).sum();
                    let cand_common_obj: f64 =
                        current_set.iter().map(|s| cand_map.get(s).unwrap()).sum();
                    actual_reduction = curr_common_obj - cand_common_obj;

                    let rho = if pred_reduction.abs() > 1e-14 {
                        actual_reduction / pred_reduction
                    } else if actual_reduction > 0.0 {
                        1.0
                    } else {
                        0.0
                    };

                    // Adjust trust-region radius based on agreement ratio
                    if rho < 0.25 {
                        delta = (0.25 * delta).max(delta_min);
                    } else if rho > 0.75 && (hit_boundary || step_norm >= 0.8 * delta) {
                        delta = (2.0 * delta).min(delta_max);
                    }

                    // Step acceptance test
                    if rho > 1e-4 {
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

                        // Re-evaluate derivatives at new iterate
                        let (next_grad, next_hess) = full_gradient_and_hessian(
                            &model,
                            &active_population,
                            policy,
                            &coordinates,
                            Some(&cache),
                        )?;
                        let (next_g, next_lower) = assemble_metric(
                            &model,
                            &active_population,
                            policy,
                            config,
                            Some(&cache),
                        )?;
                        let next_grad_riem = solve_cholesky(&next_lower, &next_grad)?;
                        let next_grad_norm =
                            riemannian_inner_product(&next_g, &next_grad_riem, &next_grad_riem)
                                .abs()
                                .sqrt();

                        grad_coords = next_grad;
                        hess_coords = next_hess;
                        g_k = next_g;
                        lower_k = next_lower;
                        grad_norm = next_grad_norm;
                    }
                } else {
                    // Dropped working subjects: shrink trust region and reject step
                    delta = (0.25 * delta).max(delta_min);
                }
            }
            Err(_) => {
                // Evaluation failure: shrink trust region and reject step
                delta = (0.25 * delta).max(delta_min);
            }
        }

        trace.push(FitIteration {
            iteration,
            objective: current_obj,
            gradient_norm: grad_norm,
            step: if step_accepted { step_norm } else { 0.0 },
        });

        if grad_norm < config.gradient_tolerance {
            converged = true;
            break;
        }

        if step_accepted && actual_reduction.abs() < config.objective_tolerance && step_norm < 1e-5
        {
            converged = true;
            break;
        }

        if delta <= delta_min {
            break;
        }
    }

    finalize_result(
        (
            "riemannian_trust_region_product_manifold",
            "Riemannian trust-region (Steihaug-Toint tCG) on product manifold with Fisher information metric and exact implicit-function-theorem Hessian",
        ),
        model,
        population,
        policy,
        config,
        converged,
        trace,
        &permanently_excluded,
        Some(&cache),
    )
}
