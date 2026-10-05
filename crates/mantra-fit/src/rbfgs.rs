//! Riemannian Quasi-Newton BFGS (R-BFGS) optimizer on the product manifold
//! $\mathcal{M} = \mathbb{R}^p \times \operatorname{SPD}(q) \times \mathbb{R}_+^r$.
//!
//! Unlike transformed-coordinate Euclidean BFGS, R-BFGS:
//! 1. Equips the product manifold with the block-diagonal Fisher Information Metric $G(x) \succ 0$.
//! 2. Computes the true Riemannian gradient $\operatorname{grad} f(x) = G(x)^{-1} \nabla f(x)$.
//! 3. Transports tangent vectors and inverse Hessian operators between distinct tangent spaces
//!    $T_{x_k}\mathcal{M}$ and $T_{x_{k+1}}\mathcal{M}$ using the isometric vector transport
//!    $\mathcal{T}_{x_k \to x_{k+1}}(v) = L_{k+1}^{-T} L_k^T v$, where $G = L L^T$.
//! 4. Employs Powell (1978) damping under the Riemannian metric $\langle \cdot, \cdot \rangle_{x_{k+1}}$.
//! 5. Updates the Riemannian inverse Hessian operator $\mathcal{H}_k: T_x\mathcal{M} \to T_x\mathcal{M}$
//!    satisfying the Riemannian secant equation $\mathcal{H}_{k+1} \bar{y}_k = s_k$.

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use mantra_data::SegmentedPopulation;
use mantra_engine::{
    evaluate_population_with_cache, evaluate_population_with_predicted_seed, solve_cholesky,
    solve_cholesky_transpose_back_substitution, PopulationEvaluation, SubjectModeCache,
};
use mantra_model::{cholesky, EtaPredictorMode, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::{
    apply_coordinates, clear_closure_cache, finalize_result, fixed_effect_metric, full_gradient,
    full_gradient_with_sensitivities, is_step_acceptable_armijo, omega_expected_information_metric,
    read_coordinates, residual_expected_information_metric, validate_eta_predictor_policy,
    FitConfig, FitIteration, FitResult, OptimizerKind,
};

/// Fits the population model using Riemannian BFGS (R-BFGS) on the product manifold.
pub fn fit_rbfgs(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    mantra_engine::reject_occasion_level_random_effects(initial, "fit_rbfgs")?;
    mantra_engine::reject_group_level_random_effects(initial, "fit_rbfgs")?;
    // Issue #81 axis 3 phase 6: same fix as `fit_fisher` — the block-diagonal Fisher Information
    // Metric this optimizer's own Riemannian machinery is built on now resolves a Subject-level
    // residual-effect binding at each subject's own eta.
    mantra_engine::reject_non_subject_residual_effect_bindings(initial, "fit_rbfgs")?;
    // Issue #175: mirrors `fit_rtr`'s own restriction — the class-marginalized closure
    // `full_gradient`/`assemble_metric` dispatch to only covers the dense `FullImplicitClosure`
    // backend, independent of `eta_predictor`.
    if initial.population_mixture.is_some()
        && policy.laplace_gradient_backend == mantra_model::LaplaceGradientBackend::ImplicitAdjoint
    {
        return Err(MantraError::Unsupported(
            "fit_rbfgs does not yet support fitting a population_mixture model (issue #175) with \
a non-default laplace_gradient_backend — only the default FullImplicitClosure backend is \
supported"
                .into(),
        ));
    }
    validate_eta_predictor_policy(OptimizerKind::Rbfgs, policy)?;
    clear_closure_cache();
    let mut cache = SubjectModeCache::new();
    let mut mixture_cache = mantra_engine::MixtureModeCache::new();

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

    // Issue #142: record this (already-accepted) point's mode sensitivity for the first outer
    // iteration's line-search trials below — see the identical pattern/rationale in
    // `run_descent`/`bfgs.rs`.
    let mut grad_coords = if policy.eta_predictor != EtaPredictorMode::Off {
        let (gradient, sensitivities) = full_gradient_with_sensitivities(
            &model,
            &active_population,
            policy,
            &coordinates,
            Some(&cache),
            Some(&mixture_cache),
        )?;
        crate::record_sensitivity(
            sensitivities,
            coordinates.to_theta_order_vec(),
            coordinates.weights().len(),
            &mut cache,
            &mut mixture_cache,
        );
        gradient.to_vec()
    } else {
        full_gradient(
            &model,
            &active_population,
            policy,
            &coordinates,
            Some(&cache),
            Some(&mixture_cache),
        )?
        .to_vec()
    };

    // Assemble initial Riemannian metric tensor G(x_0) and Cholesky factor L_0
    let (g_0, mut lower_k) = assemble_metric(
        &model,
        &active_population,
        policy,
        config,
        Some(&cache),
        Some(&current_eval),
    )?;
    let mut grad_riemann = solve_cholesky(&lower_k, &grad_coords)?;
    let mut grad_norm = riemannian_norm(&g_0, &grad_riemann);

    // Inverse Hessian operator H_0: T_{x_0}M -> T_{x_0}M initialized to identity
    let mut h_k = identity_matrix(d);

    let mut trace = Vec::with_capacity(config.max_iterations);
    let mut converged = grad_norm < config.gradient_tolerance;
    let mut stopped_at_noise_floor = false;

    for iteration in 0..config.max_iterations {
        if converged {
            trace.push(FitIteration {
                evaluations: mantra_engine::eval_counts::take_delta(),
                iteration,
                objective: current_obj,
                gradient_norm: grad_norm,
                step: 0.0,
                ..Default::default()
            });
            break;
        }

        // Search direction p_k = -H_k grad_riemann in T_{x_k}M
        let mut p_k = vec![0.0; d];
        for i in 0..d {
            let mut sum = 0.0;
            for j in 0..d {
                sum += h_k[i][j] * grad_riemann[j];
            }
            p_k[i] = -sum;
        }

        // Inner product <grad_riemann, p_k>_G = grad_coords^T * p_k
        let mut g_dot_p = dot_product(&grad_coords, &p_k);

        // Safeguard: if not a descent direction due to numerical drift, reset H_k to identity
        if g_dot_p >= 0.0 {
            h_k = identity_matrix(d);
            for i in 0..d {
                p_k[i] = -grad_riemann[i];
            }
            g_dot_p = dot_product(&grad_coords, &p_k);
            if g_dot_p >= 0.0 {
                g_dot_p = -1e-8;
            }
        }

        // Backtracking line search with Armijo condition along retraction R_{x_k}(alpha * p_k)
        let c1 = 1e-4;
        let mut alpha = config.initial_step;
        let mut accepted = None;
        // Issue #254: see `NoiseFloorStop`.
        let mut noise_stop = crate::NoiseFloorStop::new(&model, policy, current_obj);

        for trial in 0..25 {
            if noise_stop.unresolvable(trial, alpha, g_dot_p) {
                break;
            }
            let mut candidate_x = axpy_add(&x_k, &p_k, alpha);
            crate::canonicalize_fixed_coordinates(&model, &mut candidate_x);
            let candidate_coords = coordinates.with_vec(&candidate_x);
            // See the identical rationale in `run_descent`/`bfgs.rs`: `AcceptedStep` only predicts
            // the first (undamped) trial each outer iteration; `AcceptedStepAndLineSearch`
            // predicts every serial trial from the same accepted base recorded above/at the
            // previous accept-commit.
            let predict_this_trial = match policy.eta_predictor {
                EtaPredictorMode::AcceptedStepAndLineSearch => true,
                EtaPredictorMode::AcceptedStep => trial == 0,
                EtaPredictorMode::Off => false,
            };
            let target_theta = predict_this_trial.then(|| candidate_coords.to_theta_order_vec());
            if let Ok(candidate_model) = apply_coordinates(&model, &candidate_coords) {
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
                                alpha,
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

        let (next_model, next_coords, next_x, next_obj, next_eval, accepted_alpha) = match accepted
        {
            Some(acc) => acc,
            None => {
                trace.push(FitIteration {
                    evaluations: mantra_engine::eval_counts::take_delta(),
                    iteration,
                    objective: current_obj,
                    gradient_norm: grad_norm,
                    step: 0.0,
                    ..Default::default()
                });
                if noise_stop.engaged() {
                    converged = true;
                    stopped_at_noise_floor = true;
                }
                break;
            }
        };

        cache.record_from_population(&next_eval);

        trace.push(FitIteration {
            evaluations: mantra_engine::eval_counts::take_delta(),
            iteration,
            objective: current_obj,
            gradient_norm: grad_norm,
            step: accepted_alpha,
            ..Default::default()
        });

        if !policy.retry_captured_subjects {
            for failure in &next_eval.failures {
                permanently_excluded.insert(failure.subject.clone(), failure.clone());
            }
        }

        active_population = if !policy.capture_subject_failures || policy.retry_captured_subjects {
            population.clone()
        } else {
            population.filter_subjects(|s| !permanently_excluded.contains_key(&s.subject))
        };

        // Issue #142: `next_coords` is the newly accepted base — record its sensitivity for the
        // *next* outer iteration's line-search trials, same as the pre-loop computation above.
        // Issue #175: like `assemble_metric`'s own fallback just below, a numerical failure
        // recomputing the gradient at the just-accepted point is handled gracefully (accept the
        // step, stop) rather than propagated — the accepted point itself already evaluated
        // successfully (it passed the trial loop's own `evaluate_population_with_predicted_seed`
        // above), so this is a re-derivative-at-an-already-good-point failure, not evidence the
        // accepted step was bad. Previously unreachable for a `population_mixture` plan with
        // `eta_predictor` on (blocked entirely by `fit_rbfgs`'s guard), so this failure mode was
        // never exercised on this branch before.
        let next_grad_coords = if policy.eta_predictor != EtaPredictorMode::Off {
            match full_gradient_with_sensitivities(
                &next_model,
                &active_population,
                policy,
                &next_coords,
                Some(&cache),
                Some(&mixture_cache),
            ) {
                Ok((gradient, sensitivities)) => {
                    crate::record_sensitivity(
                        sensitivities,
                        next_coords.to_theta_order_vec(),
                        next_coords.weights().len(),
                        &mut cache,
                        &mut mixture_cache,
                    );
                    gradient.to_vec()
                }
                Err(_) => {
                    model = next_model;
                    break;
                }
            }
        } else {
            full_gradient(
                &next_model,
                &active_population,
                policy,
                &next_coords,
                Some(&cache),
                Some(&mixture_cache),
            )?
            .to_vec()
        };

        // Assemble G(x_{k+1}) and L_{k+1}
        let (next_g, next_lower) = match assemble_metric(
            &next_model,
            &active_population,
            policy,
            config,
            Some(&cache),
            Some(&next_eval),
        ) {
            Ok(pair) => pair,
            Err(_) => {
                // If metric assembly fails at candidate, accept step and terminate gracefully
                model = next_model;
                break;
            }
        };

        let next_grad_riemann = solve_cholesky(&next_lower, &next_grad_coords)?;
        let next_grad_norm = riemannian_norm(&next_g, &next_grad_riemann);

        // Check convergence on common subjects
        let current_common_obj: f64 = current_eval.subjects.iter().map(|s| s.laplace_nll).sum();
        let current_set: std::collections::BTreeSet<_> =
            current_eval.subjects.iter().map(|s| &s.subject).collect();
        let cand_common_obj: f64 = next_eval
            .subjects
            .iter()
            .filter(|s| current_set.contains(&s.subject))
            .map(|s| s.laplace_nll)
            .sum();
        let rel_obj_change =
            (current_common_obj - cand_common_obj).abs() / (current_common_obj.abs() + 1.0);
        if next_grad_norm < config.gradient_tolerance
            || (rel_obj_change < config.objective_tolerance
                && next_grad_norm < config.gradient_tolerance * config.plateau_gradient_multiplier)
        {
            converged = true;
        }

        // --- Riemannian BFGS Update via Isometric Vector Transport ---
        // Tangent step in T_{x_k}M: alpha * p_k
        let step_k: Vec<f64> = p_k.iter().map(|&p| accepted_alpha * p).collect();

        // Transport step_k to T_{x_{k+1}}M: s_k = T_{k -> k+1}(step_k)
        let s_k = match transport_forward(&lower_k, &next_lower, &step_k) {
            Ok(s) => s,
            Err(_) => break,
        };

        // Transport grad_riemann to T_{x_{k+1}}M: g_k^{trans} = T_{k -> k+1}(grad_riemann)
        let g_trans = match transport_forward(&lower_k, &next_lower, &grad_riemann) {
            Ok(g) => g,
            Err(_) => break,
        };

        // Riemannian gradient difference in T_{x_{k+1}}M: y_k = grad_{k+1} - g_k^{trans}
        let y_k: Vec<f64> = next_grad_riemann
            .iter()
            .zip(&g_trans)
            .map(|(a, b)| a - b)
            .collect();

        // Transport inverse Hessian operator: \tilde{H}_k = T H_k T^{-1}
        let h_tilde = match transport_operator(&h_k, &lower_k, &next_lower) {
            Ok(h) => h,
            Err(_) => identity_matrix(d),
        };

        // Solve \tilde{H}_k * b_s = s_k for b_s = \tilde{B}_k * s_k
        let b_s = solve_general_system(&h_tilde, &s_k).unwrap_or_else(|_| s_k.clone());

        // Riemannian inner products at x_{k+1}: <s_k, y_k>_{k+1} and <s_k, b_s>_{k+1}
        let sy = riemannian_inner_product(&next_g, &s_k, &y_k);
        let sb = riemannian_inner_product(&next_g, &s_k, &b_s);

        // Powell (1978) damping under the Riemannian metric:
        // Ensure <s_k, \bar{y}_k>_{k+1} >= 0.2 <s_k, \tilde{B}_k s_k>_{k+1}
        let (y_bar, sy_bar) = if sb > 0.0 && sy < 0.2 * sb {
            let theta = (0.8 * sb) / (sb - sy);
            let y_damped: Vec<f64> = y_k
                .iter()
                .zip(&b_s)
                .map(|(&y, &b)| theta * y + (1.0 - theta) * b)
                .collect();
            let sy_d = riemannian_inner_product(&next_g, &s_k, &y_damped);
            (y_damped, sy_d)
        } else {
            (y_k, sy)
        };

        // If Riemannian curvature is strictly positive, update H_{k+1}
        if sy_bar > 1e-12 {
            let rho = 1.0 / sy_bar;
            // eta = G_{k+1} * y_bar
            let eta = matrix_vector_mul(&next_g, &y_bar);

            // Compute H_{k+1} = V \tilde{H}_k V^* + rho * s_k * (G_{k+1} s_k)^T
            let mut next_h = vec![vec![0.0; d]; d];
            let mut ej = vec![0.0; d];
            for j in 0..d {
                ej[j] = 1.0;
                // V^* ej = ej - (rho * s_k^T * G_{k+1} * ej) * y_bar
                let s_dot_g_ej = riemannian_inner_product(&next_g, &s_k, &ej);
                let v_star_ej: Vec<f64> = ej
                    .iter()
                    .zip(&y_bar)
                    .map(|(&e, &yb)| e - rho * s_dot_g_ej * yb)
                    .collect();

                // w2 = \tilde{H}_k * (V^* ej)
                let w2 = matrix_vector_mul(&h_tilde, &v_star_ej);

                // w3 = V * w2 = w2 - (rho * y_bar^T * G_{k+1} * w2) * s_k
                let eta_dot_w2 = dot_product(&eta, &w2);
                let col: Vec<f64> = w2
                    .iter()
                    .zip(&s_k)
                    .map(|(&w, &s)| w - rho * eta_dot_w2 * s + rho * s_dot_g_ej * s)
                    .collect();

                for i in 0..d {
                    next_h[i][j] = col[i];
                }
                ej[j] = 0.0;
            }
            h_k = next_h;
        } else {
            h_k = h_tilde;
        }

        // Advance iterates
        model = next_model;
        coordinates = next_coords;
        x_k = next_x;
        current_obj = next_obj;
        current_eval = next_eval;
        grad_coords = next_grad_coords;
        grad_riemann = next_grad_riemann;
        grad_norm = next_grad_norm;
        lower_k = next_lower;
    }

    crate::with_noise_floor_stop(
        finalize_result(
            (
                "damped_rbfgs_product_manifold",
                "Riemannian BFGS with isometric vector transport on product manifold (Fisher-preconditioned metric)",
            ),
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

/// Assembles the product manifold metric tensor $G(x) \succ 0$ and its Cholesky factor $L$ ($G = L L^T$).
///
/// `cache`, when present, warm-starts each subject's conditional-mode search for the
/// Omega/residual expected-information blocks (issue #118); `expected_fim_eta_zero` is unaffected
/// since it is evaluated at eta zero, not the conditional mode. The fixed-effect block follows
/// `config.fixed_effect_metric` (issue #190); `evaluation` is the population evaluation at
/// `model` itself, supplying the conditional modes a Gauss-Newton fixed block linearizes at.
pub(crate) fn assemble_metric(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    cache: Option<&SubjectModeCache>,
    evaluation: Option<&PopulationEvaluation>,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    mantra_engine::eval_counts::bump_metric();
    let step = config.finite_difference_step;
    let fixed_metric = fixed_effect_metric(model, population, policy, config, evaluation)?;
    let omega_metric = omega_expected_information_metric(model, population, policy, step, cache)?;
    let residual_metric =
        residual_expected_information_metric(model, population, policy, step, cache)?;
    // Issue #175: `population_mixture`'s `MixtureWeights::Fit` simplex block has no closed-form
    // Fisher-type expected-information derivation (no exact `E[score score^T]` exists for a K-way
    // class marginal in general — the same reason the plan is already declared
    // `ExpectedInformationSupport::MonteCarloScore`). `mixture_weight_bhhh_metric` gives the
    // documented treatment for that case instead: an observed-data BHHH/empirical-score-outer-
    // product estimator built from the already-computed per-subject weight scores (see its own doc
    // comment for how this differs in mechanism from `monte_carlo_score_information`'s simulated-
    // replicate estimator for the other three blocks).
    let weight_metric = if matches!(
        model.population_mixture.as_ref().map(|m| &m.weights),
        Some(mantra_model::MixtureWeights::Fit { .. })
    ) {
        crate::mixture_weight_bhhh_metric(model, population, policy)?
    } else {
        Vec::new()
    };
    let weight_dimension = weight_metric.len();

    let p = fixed_metric.len();
    let o = omega_metric.len();
    let r = residual_metric.len();
    let d = p + o + r + weight_dimension;

    let mut g = vec![vec![0.0; d]; d];
    for i in 0..p {
        for j in 0..p {
            g[i][j] = fixed_metric[i][j];
        }
    }
    for i in 0..o {
        for j in 0..o {
            g[p + i][p + j] = omega_metric[i][j];
        }
    }
    for i in 0..r {
        for j in 0..r {
            g[p + o + i][p + o + j] = residual_metric[i][j];
        }
    }
    for i in 0..weight_dimension {
        for j in 0..weight_dimension {
            g[p + o + r + i][p + o + r + j] = weight_metric[i][j];
        }
    }

    // Ridge regularization to ensure strict positive-definiteness
    let mut ridge = config.metric_ridge;
    for _ in 0..5 {
        let mut g_reg = g.clone();
        for i in 0..d {
            g_reg[i][i] += ridge * g_reg[i][i].abs().max(1.0);
        }
        if let Ok(lower) = cholesky(&g_reg) {
            return Ok((g_reg, lower));
        }
        ridge *= 10.0;
    }

    Err(MantraError::Numerical(
        "failed to Cholesky factorize Riemannian metric tensor".into(),
    ))
}

/// Isometric vector transport from $T_{x_k}\mathcal{M}$ to $T_{x_{k+1}}\mathcal{M}$:
/// $\mathcal{T}(v) = L_{k+1}^{-T} L_k^T v$.
pub(crate) fn transport_forward(
    lower_k: &[Vec<f64>],
    lower_next: &[Vec<f64>],
    v: &[f64],
) -> Result<Vec<f64>> {
    let n = lower_k.len();
    let mut u = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in i..n {
            sum += lower_k[j][i] * v[j];
        }
        u[i] = sum;
    }
    solve_cholesky_transpose_back_substitution(lower_next, &u)
}

/// Inverse isometric vector transport from $T_{x_{k+1}}\mathcal{M}$ to $T_{x_k}\mathcal{M}$:
/// $\mathcal{T}^{-1}(w) = L_k^{-T} L_{k+1}^T w$.
pub(crate) fn transport_backward(
    lower_k: &[Vec<f64>],
    lower_next: &[Vec<f64>],
    w: &[f64],
) -> Result<Vec<f64>> {
    let n = lower_next.len();
    let mut u = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in i..n {
            sum += lower_next[j][i] * w[j];
        }
        u[i] = sum;
    }
    solve_cholesky_transpose_back_substitution(lower_k, &u)
}

/// Transports operator $\mathcal{H}_k: T_{x_k}\mathcal{M} \to T_{x_k}\mathcal{M}$ to
/// $\widetilde{\mathcal{H}}_k: T_{x_{k+1}}\mathcal{M} \to T_{x_{k+1}}\mathcal{M}$:
/// $\widetilde{\mathcal{H}}_k(w) = \mathcal{T}(\mathcal{H}_k(\mathcal{T}^{-1}(w)))$.
fn transport_operator(
    h_k: &[Vec<f64>],
    lower_k: &[Vec<f64>],
    lower_next: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let n = h_k.len();
    let mut h_tilde = vec![vec![0.0; n]; n];
    let mut ej = vec![0.0; n];

    for j in 0..n {
        ej[j] = 1.0;
        let back = transport_backward(lower_k, lower_next, &ej)?;
        let h_back = matrix_vector_mul(h_k, &back);
        let col_j = transport_forward(lower_k, lower_next, &h_back)?;
        for i in 0..n {
            h_tilde[i][j] = col_j[i];
        }
        ej[j] = 0.0;
    }
    Ok(h_tilde)
}

pub(crate) fn riemannian_inner_product(g: &[Vec<f64>], u: &[f64], v: &[f64]) -> f64 {
    let n = u.len();
    let mut sum = 0.0;
    for i in 0..n {
        let mut gv_i = 0.0;
        for j in 0..n {
            gv_i += g[i][j] * v[j];
        }
        sum += u[i] * gv_i;
    }
    sum
}

fn riemannian_norm(g: &[Vec<f64>], v: &[f64]) -> f64 {
    riemannian_inner_product(g, v, v).abs().sqrt()
}

fn dot_product(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn matrix_vector_mul(m: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let rows = m.len();
    let cols = v.len();
    let mut out = vec![0.0; rows];
    for i in 0..rows {
        let mut sum = 0.0;
        for j in 0..cols {
            sum += m[i][j] * v[j];
        }
        out[i] = sum;
    }
    out
}

fn identity_matrix(n: usize) -> Vec<Vec<f64>> {
    let mut id = vec![vec![0.0; n]; n];
    for i in 0..n {
        id[i][i] = 1.0;
    }
    id
}

fn axpy_add(base: &[f64], direction: &[f64], alpha: f64) -> Vec<f64> {
    base.iter()
        .zip(direction)
        .map(|(x, d)| x + alpha * d)
        .collect()
}

/// Solves $A x = b$ for small square matrix $A$ via Gaussian elimination with partial pivoting.
fn solve_general_system(a: &[Vec<f64>], b: &[f64]) -> Result<Vec<f64>> {
    let n = a.len();
    if b.len() != n {
        return Err(MantraError::Validation("system dimension mismatch".into()));
    }
    let mut aug: Vec<Vec<f64>> = a
        .iter()
        .zip(b)
        .map(|(row, &rhs)| {
            let mut r = row.clone();
            r.push(rhs);
            r
        })
        .collect();

    for col in 0..n {
        let mut max_row = col;
        let mut max_val = aug[col][col].abs();
        for row in (col + 1)..n {
            if aug[row][col].abs() > max_val {
                max_val = aug[row][col].abs();
                max_row = row;
            }
        }
        if max_val < 1e-14 {
            return Err(MantraError::Numerical("singular matrix in solve".into()));
        }
        aug.swap(col, max_row);

        let pivot = aug[col][col];
        for j in col..=n {
            aug[col][j] /= pivot;
        }

        for row in 0..n {
            if row != col {
                let factor = aug[row][col];
                for j in col..=n {
                    let val = aug[col][j];
                    aug[row][j] -= factor * val;
                }
            }
        }
    }

    Ok((0..n).map(|i| aug[i][n]).collect())
}
