//! Quasi-Newton optimizers (dense BFGS and limited-memory L-BFGS with Powell damping)
//! on the unconstrained product-manifold coordinates.

#![allow(clippy::needless_range_loop)]

use crate::{
    apply_coordinates, clear_closure_cache, finalize_result, full_gradient,
    full_gradient_with_sensitivities, is_step_acceptable_armijo, read_coordinates,
    record_sensitivity, validate_eta_predictor_backend, FitConfig, FitIteration, FitResult,
};
use mantra_data::SegmentedPopulation;
use mantra_engine::{
    evaluate_population_with_cache, evaluate_population_with_predicted_seed, MixtureModeCache,
    SubjectModeCache,
};
use mantra_model::{EtaPredictorMode, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn l2_norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

pub fn mat_vec(mat: &[Vec<f64>], vec: &[f64]) -> Vec<f64> {
    mat.iter().map(|row| dot(row, vec)).collect()
}

pub fn eye(dim: usize) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; dim]; dim];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

pub fn axpy_add(x: &[f64], p: &[f64], alpha: f64) -> Vec<f64> {
    x.iter().zip(p).map(|(xi, pi)| xi + alpha * pi).collect()
}

pub fn update_b(b: &[Vec<f64>], bs: &[f64], s_bs: f64, r: &[f64], s_r: f64) -> Vec<Vec<f64>> {
    let dim = b.len();
    let mut next = vec![vec![0.0; dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            let term1 = (bs[i] * bs[j]) / s_bs;
            let term2 = (r[i] * r[j]) / s_r;
            next[i][j] = b[i][j] - term1 + term2;
        }
    }
    for i in 0..dim {
        for j in 0..i {
            let avg = 0.5 * (next[i][j] + next[j][i]);
            next[i][j] = avg;
            next[j][i] = avg;
        }
    }
    next
}

pub fn update_h(h: &[Vec<f64>], s: &[f64], r: &[f64], rho: f64) -> Vec<Vec<f64>> {
    let dim = h.len();
    let hr = mat_vec(h, r);
    let mut w = vec![vec![0.0; dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            w[i][j] = h[i][j] - rho * hr[i] * s[j];
        }
    }
    let mut rt_w = vec![0.0; dim];
    for j in 0..dim {
        for k in 0..dim {
            rt_w[j] += r[k] * w[k][j];
        }
    }
    let mut next = vec![vec![0.0; dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            next[i][j] = w[i][j] - rho * s[i] * rt_w[j] + rho * s[i] * s[j];
        }
    }
    for i in 0..dim {
        for j in 0..i {
            let avg = 0.5 * (next[i][j] + next[j][i]);
            next[i][j] = avg;
            next[j][i] = avg;
        }
    }
    next
}

pub fn compute_lbfgs_direction(g: &[f64], history: &[(Vec<f64>, Vec<f64>, f64)]) -> Vec<f64> {
    if history.is_empty() {
        return g.iter().map(|v| -v).collect();
    }
    let m = history.len();
    let mut q = g.to_vec();
    let mut alphas = vec![0.0; m];

    // First loop: from newest to oldest
    for i in (0..m).rev() {
        let (s, r, rho) = &history[i];
        let alpha = rho * dot(s, &q);
        alphas[i] = alpha;
        for j in 0..q.len() {
            q[j] -= alpha * r[j];
        }
    }

    // Initial scaling: gamma = (s_{k-1}^T r_{k-1}) / (r_{k-1}^T r_{k-1})
    let (s_last, r_last, _) = &history[m - 1];
    let gamma = dot(s_last, r_last) / dot(r_last, r_last).max(1e-12);
    let mut res: Vec<f64> = q.iter().map(|v| gamma * v).collect();

    // Second loop: from oldest to newest
    for i in 0..m {
        let (s, r, rho) = &history[i];
        let beta = rho * dot(r, &res);
        let diff = alphas[i] - beta;
        for j in 0..res.len() {
            res[j] += diff * s[j];
        }
    }

    // res is H_k * g_k, so descent direction is -res
    res.iter().map(|v| -v).collect()
}

/// Runs quasi-Newton optimization (either dense BFGS or limited-memory L-BFGS with Powell damping).
pub(crate) fn run_quasi_newton(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    method: (&str, &str),
    is_limited_memory: bool,
    history_size: usize,
) -> Result<FitResult> {
    validate_eta_predictor_backend(policy)?;
    clear_closure_cache();
    let mut cache = SubjectModeCache::new();
    let mut mixture_cache = MixtureModeCache::new();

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
    let mut trace = Vec::new();
    let mut converged = false;
    let mut stopped_at_noise_floor = false;

    let coordinates = read_coordinates(&model)?;
    let mut x_k = coordinates.to_vec();
    let dim = x_k.len();

    let mut h_k = eye(dim);
    let mut b_k = eye(dim);
    let mut lbfgs_history: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();

    // Issue #138: record this (already-accepted) point's mode sensitivity for the first outer
    // iteration's line-search trials below — see the identical pattern/rationale in
    // `run_descent`.
    let current_grad_coords = if policy.eta_predictor != EtaPredictorMode::Off {
        let (gradient, sensitivities) = full_gradient_with_sensitivities(
            &model,
            &active_population,
            policy,
            &coordinates,
            Some(&cache),
            Some(&mixture_cache),
        )?;
        record_sensitivity(
            sensitivities,
            coordinates.to_theta_order_vec(),
            coordinates.weights().len(),
            &mut cache,
            &mut mixture_cache,
        );
        gradient
    } else {
        full_gradient(
            &model,
            &active_population,
            policy,
            &coordinates,
            Some(&cache),
            Some(&mixture_cache),
        )?
    };
    let mut g_k = current_grad_coords.to_vec();
    let mut norm = l2_norm(&g_k);

    for iteration in 0..config.max_iterations {
        if norm < config.gradient_tolerance {
            converged = true;
            trace.push(FitIteration {
                evaluations: mantra_engine::eval_counts::take_delta(),
                iteration,
                objective: current_obj,
                gradient_norm: norm,
                step: 0.0,
                ..Default::default()
            });
            break;
        }

        // Determine descent direction p_k such that candidate is x_k + alpha * p_k
        let p_k: Vec<f64> = if is_limited_memory {
            compute_lbfgs_direction(&g_k, &lbfgs_history)
        } else {
            mat_vec(&h_k, &g_k).iter().map(|v| -v).collect()
        };

        // Ensure p_k is a descent direction
        let g_dot_p = dot(&g_k, &p_k);
        let (p_k, g_dot_p) = if g_dot_p >= 0.0 {
            let fallback: Vec<f64> = g_k.iter().map(|v| -v).collect();
            let fallback_dot = dot(&g_k, &fallback);
            (fallback, fallback_dot)
        } else {
            (p_k, g_dot_p)
        };

        // Backtracking line search with Armijo condition
        let c1 = 1e-4;
        let mut alpha = config.initial_step;
        let mut accepted = None;
        // Issue #254: once the predicted decrease `-alpha * g.p` is below what the objective can
        // resolve, a further halving cannot be told apart from solver error; see `NoiseFloorStop`.
        let mut noise_stop = crate::NoiseFloorStop::new(&model, policy, current_obj);

        for trial in 0..25 {
            if noise_stop.unresolvable(trial, alpha, g_dot_p) {
                break;
            }
            let mut candidate_x = axpy_add(&x_k, &p_k, alpha);
            crate::canonicalize_fixed_coordinates(&model, &mut candidate_x);
            let candidate_coords = coordinates.with_vec(&candidate_x);
            // See the identical rationale in `run_descent`: `AcceptedStep` only predicts the
            // first (undamped) trial each outer iteration; `AcceptedStepAndLineSearch` predicts
            // every serial trial from the same accepted base recorded above/at the previous
            // accept-commit.
            let predict_this_trial = match policy.eta_predictor {
                EtaPredictorMode::AcceptedStepAndLineSearch => true,
                EtaPredictorMode::AcceptedStep => trial == 0,
                EtaPredictorMode::Off => false,
            };
            let target_theta = predict_this_trial.then(|| candidate_coords.to_theta_order_vec());
            if let Ok(candidate_model) = apply_coordinates(&model, &candidate_coords) {
                mantra_engine::eval_counts::bump_trial();
                if let Ok(candidate_eval) = evaluate_population_with_predicted_seed(
                    &candidate_model,
                    &active_population,
                    policy,
                    Some(&cache),
                    target_theta.as_deref(),
                    Some(&mixture_cache),
                ) {
                    if let Ok(candidate_obj) = candidate_eval.objective_value() {
                        noise_stop.observe(candidate_obj);
                        let arm_threshold = current_obj + c1 * alpha * g_dot_p;
                        if is_step_acceptable_armijo(
                            &current_eval,
                            &candidate_eval,
                            current_obj,
                            candidate_obj,
                            arm_threshold,
                        ) {
                            accepted = Some((
                                candidate_model,
                                candidate_coords,
                                candidate_x,
                                candidate_obj,
                                candidate_eval,
                            ));
                            break;
                        }
                    } else {
                        noise_stop.failed();
                    }
                } else {
                    noise_stop.failed();
                }
            } else {
                noise_stop.failed();
            }
            alpha *= 0.5;
        }

        trace.push(FitIteration {
            evaluations: mantra_engine::eval_counts::take_delta(),
            iteration,
            objective: current_obj,
            gradient_norm: norm,
            step: if accepted.is_some() { alpha } else { 0.0 },
            ..Default::default()
        });

        if let Some((next_model, next_coords, next_x, next_obj, next_eval)) = accepted {
            cache.record_from_population(&next_eval);
            let current_common_obj: f64 = current_eval.subjects.iter().map(|s| s.laplace_nll).sum();
            let current_set: std::collections::BTreeSet<_> =
                current_eval.subjects.iter().map(|s| &s.subject).collect();
            let cand_common_obj: f64 = next_eval
                .subjects
                .iter()
                .filter(|s| current_set.contains(&s.subject))
                .map(|s| s.laplace_nll)
                .sum();
            let diff = (current_common_obj - cand_common_obj).abs();
            if diff <= config.objective_tolerance * (1.0 + current_common_obj.abs())
                && norm < config.gradient_tolerance * config.plateau_gradient_multiplier
            {
                converged = true;
                model = next_model;
                break;
            }

            if !policy.retry_captured_subjects {
                for failure in &next_eval.failures {
                    permanently_excluded.insert(failure.subject.clone(), failure.clone());
                }
            }

            active_population =
                if !policy.capture_subject_failures || policy.retry_captured_subjects {
                    population.clone()
                } else {
                    population.filter_subjects(|s| !permanently_excluded.contains_key(&s.subject))
                };

            let s_k: Vec<f64> = next_x.iter().zip(&x_k).map(|(nx, x)| nx - x).collect();
            // Issue #138: `next_coords` is the newly accepted base — record its sensitivity for
            // the *next* outer iteration's line-search trials, same as the pre-loop computation
            // above.
            let next_grad_coords = if policy.eta_predictor != EtaPredictorMode::Off {
                let (gradient, sensitivities) = full_gradient_with_sensitivities(
                    &next_model,
                    &active_population,
                    policy,
                    &next_coords,
                    Some(&cache),
                    Some(&mixture_cache),
                )?;
                record_sensitivity(
                    sensitivities,
                    next_coords.to_theta_order_vec(),
                    next_coords.weights().len(),
                    &mut cache,
                    &mut mixture_cache,
                );
                gradient
            } else {
                full_gradient(
                    &next_model,
                    &active_population,
                    policy,
                    &next_coords,
                    Some(&cache),
                    Some(&mixture_cache),
                )?
            };
            let next_g = next_grad_coords.to_vec();
            let y_k: Vec<f64> = next_g.iter().zip(&g_k).map(|(ng, g)| ng - g).collect();

            let s_dot_y = dot(&s_k, &y_k);
            let s_norm_sq = dot(&s_k, &s_k);

            if s_norm_sq > 1e-20 {
                if is_limited_memory {
                    let r_k = if s_dot_y > 1e-8 {
                        y_k
                    } else {
                        let theta = 0.8 * s_norm_sq / (s_norm_sq - s_dot_y);
                        y_k.iter()
                            .zip(&s_k)
                            .map(|(y, s)| theta * y + (1.0 - theta) * s)
                            .collect()
                    };
                    let s_dot_r = dot(&s_k, &r_k);
                    if s_dot_r > 1e-12 {
                        if lbfgs_history.len() >= history_size {
                            lbfgs_history.remove(0);
                        }
                        lbfgs_history.push((s_k, r_k, 1.0 / s_dot_r));
                    }
                } else {
                    let bs = mat_vec(&b_k, &s_k);
                    let s_dot_bs = dot(&s_k, &bs);
                    let (_, r_k) = if s_dot_y >= 0.2 * s_dot_bs {
                        (1.0, y_k)
                    } else {
                        let th = (0.8 * s_dot_bs) / (s_dot_bs - s_dot_y).max(1e-12);
                        let r: Vec<f64> = y_k
                            .iter()
                            .zip(&bs)
                            .map(|(y, b)| th * y + (1.0 - th) * b)
                            .collect();
                        (th, r)
                    };
                    let s_dot_r = dot(&s_k, &r_k);
                    if s_dot_r > 1e-12 && s_dot_bs > 1e-12 {
                        b_k = update_b(&b_k, &bs, s_dot_bs, &r_k, s_dot_r);
                        let rho = 1.0 / s_dot_r;
                        h_k = update_h(&h_k, &s_k, &r_k, rho);
                    }
                }
            }

            model = next_model;
            x_k = next_x;
            g_k = next_g;
            current_obj = next_obj;
            current_eval = next_eval;
            norm = l2_norm(&g_k);
        } else {
            if noise_stop.engaged() {
                converged = true;
                stopped_at_noise_floor = true;
            }
            break;
        }
    }

    crate::with_noise_floor_stop(
        finalize_result(
            method,
            model,
            population,
            policy,
            config,
            converged,
            trace,
            &permanently_excluded,
            Some(&cache),
            Some(&mixture_cache),
        )?,
        stopped_at_noise_floor,
    )
}

/// Fits a population model using dense Euclidean BFGS with Powell damping
/// on the unconstrained product-manifold coordinates.
pub fn fit_bfgs(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    mantra_engine::reject_occasion_level_random_effects(initial, "fit_bfgs")?;
    mantra_engine::reject_group_level_random_effects(initial, "fit_bfgs")?;
    // Issue #81 axis 3 phase 6: `run_quasi_newton`/`full_gradient` already carry a Subject-level
    // residual-effect binding's correct gradient (phase 4a's engine work); the BFGS curvature
    // approximation is built entirely from gradient history, not any separate residual-aware
    // machinery of its own.
    mantra_engine::reject_non_subject_residual_effect_bindings(initial, "fit_bfgs")?;
    crate::validate_fixed_effect_metric("fit_bfgs", config)?;
    run_quasi_newton(
        initial,
        population,
        policy,
        config,
        (
            "damped_bfgs_product_manifold",
            "Euclidean quasi-Newton (Powell-damped dense BFGS in unconstrained product-manifold coordinates)",
        ),
        false,
        0,
    )
}

/// Fits a population model using limited-memory Euclidean L-BFGS with Powell damping
/// on the unconstrained product-manifold coordinates.
pub fn fit_lbfgs(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    mantra_engine::reject_occasion_level_random_effects(initial, "fit_lbfgs")?;
    mantra_engine::reject_group_level_random_effects(initial, "fit_lbfgs")?;
    // Issue #81 axis 3 phase 6: same reasoning as `fit_bfgs` — the limited-memory curvature
    // approximation is built entirely from gradient history.
    mantra_engine::reject_non_subject_residual_effect_bindings(initial, "fit_lbfgs")?;
    crate::validate_fixed_effect_metric("fit_lbfgs", config)?;
    run_quasi_newton(
        initial,
        population,
        policy,
        config,
        (
            "damped_lbfgs_product_manifold",
            "Euclidean quasi-Newton (Powell-damped limited-memory L-BFGS, m=10, in unconstrained product-manifold coordinates)",
        ),
        true,
        10,
    )
}
