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
    solve_cholesky, solve_cholesky_transpose_back_substitution, PopulationEvaluation,
    SubjectModeCache,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::episode::{EpisodeEnd, EpisodeStop};
use crate::line_search::{armijo_backtrack, LineSearchPolicy};
use crate::metric_assembly::{place_blocks, ridge_cholesky, RidgeSchedule};
use crate::run_context::FitRunContext;
use crate::{
    fixed_effect_metric, omega_expected_information_metric, read_coordinates,
    residual_expected_information_metric, validate_eta_predictor_policy, FitConfig, FitIteration,
    FitResult, OptimizerKind, PlateauObjective,
};

/// Fits the population model using Riemannian BFGS (R-BFGS) on the product manifold.
pub fn fit_rbfgs(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    // Issue #81 axis 3 phase 6: same fix as `fit_fisher` — the block-diagonal Fisher Information
    // Metric this optimizer's own Riemannian machinery is built on now resolves a Subject-level
    // residual-effect binding at each subject's own eta.
    crate::catalog::validate_plan_structure(initial, OptimizerKind::Rbfgs.spec().entry_point)?;
    // Issue #175: mirrors `fit_rtr`'s own restriction — the class-marginalized closure
    // `full_gradient`/`assemble_metric` dispatch to only covers the dense `FullImplicitClosure`
    // backend, independent of `eta_predictor`.
    if initial.population_mixture.is_some()
        && policy.laplace_gradient_backend == mantra_model::LaplaceGradientBackend::ImplicitAdjoint
    {
        return Err(MantraError::Unsupported(
            "fit_rbfgs does not fit a population_mixture model (issue #175) with the \
ImplicitAdjoint laplace_gradient_backend: the adjoint sweeps one class's Laplace term, and a \
mixture's gradient weights every class's; use the default FullImplicitClosure backend"
                .into(),
        ));
    }
    validate_eta_predictor_policy(OptimizerKind::Rbfgs, policy)?;
    config.validate_for(
        OptimizerKind::Rbfgs.spec().family,
        OptimizerKind::Rbfgs.spec().entry_point,
    )?;
    let line_search = LineSearchPolicy::QUASI_NEWTON.declared(&config.stopping);
    let run = FitRunContext::start(initial, population, policy, config)?;
    let mut driver = crate::episode::LineSearchDriver {
        run,
        episode: |run: &mut FitRunContext<'_>, budget: usize| {
            rbfgs_episode(run, budget, &line_search)
        },
    };
    let driven = crate::saddle_audit::drive(&mut driver)?;
    crate::saddle_audit::finish(
        driver.run,
        (
            "damped_rbfgs_product_manifold",
            "Riemannian BFGS with isometric vector transport on product manifold (Fisher-preconditioned metric)",
        ),
        driven,
    )
}

/// The gradient, metric and Riemannian gradient an [`rbfgs_episode`] starts from.
type EpisodeStart = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>);

/// One R-BFGS episode from the run's current point, with the inverse-Hessian operator reset to
/// the identity.
fn rbfgs_episode(
    run: &mut FitRunContext<'_>,
    budget: usize,
    line_search: &LineSearchPolicy,
) -> Result<EpisodeEnd> {
    let config = run.config;
    let policy = run.policy;
    let mut coordinates = read_coordinates(&run.model)?;
    let mut x_k = coordinates.to_vec();
    let d = x_k.len();

    // Issue #142: `run.gradient` records this (already-accepted) point's mode sensitivity for the
    // first outer iteration's line-search trials below, as in `run_descent`/`bfgs.rs`.
    let start = (|| -> Result<EpisodeStart> {
        let grad_coords = run.gradient(&coordinates)?.to_vec();
        // Assemble initial Riemannian metric tensor G(x_0) and Cholesky factor L_0
        let (g_0, lower_k) = assemble_metric(
            &run.model,
            &run.active_population,
            policy,
            config,
            Some(&run.cache),
            Some(&run.evaluation),
            run.prior.as_ref().map(|prior| &prior.bound),
        )?;
        let grad_riemann = solve_cholesky(&lower_k, &grad_coords)?;
        Ok((grad_coords, g_0, lower_k, grad_riemann))
    })();
    let (mut grad_coords, g_0, mut lower_k, mut grad_riemann) = match start {
        Ok(start) => start,
        // At a point the saddle audit accepted (issue #286) the fit ends there.
        Err(error) if run.is_resumed() => {
            run.stop_at_accepted_point(None, &error);
            return Ok(EpisodeEnd::new(
                false,
                None,
                EpisodeStop::StoppedAtAcceptedPoint,
            ));
        }
        Err(error) => return Err(error),
    };
    let mut grad_norm = riemannian_norm(&g_0, &grad_riemann);

    // Inverse Hessian operator H_0: T_{x_0}M -> T_{x_0}M initialized to identity
    let mut operator = RiemannianBfgs::new(d);

    let mut converged = (grad_norm < config.gradient_tolerance).then_some(EpisodeStop::Gradient);

    for iteration in 0..budget {
        crate::run_context::attempt_started();
        if let Some(stop) = converged {
            run.push(FitIteration {
                iteration,
                objective: run.objective,
                gradient_norm: grad_norm,
                step: 0.0,
                ..Default::default()
            });
            return Ok(EpisodeEnd::new(true, None, stop));
        }
        if run.stops_on_a_nearly_singular_block(iteration, grad_norm) {
            return Ok(EpisodeEnd::new(
                false,
                None,
                EpisodeStop::ConditionalHessianStop,
            ));
        }

        // Search direction p_k = -H_k grad_riemann in T_{x_k}M, reset to steepest descent where
        // numerical drift left it ascending.
        let (p_k, g_dot_p) = operator.direction(&grad_coords, &grad_riemann);

        // Backtracking line search with Armijo condition along retraction R_{x_k}(alpha * p_k)
        let search = armijo_backtrack(run, line_search, config.initial_step, g_dot_p, |alpha| {
            let mut candidate_x = axpy_add(&x_k, &p_k, alpha);
            crate::canonicalize_fixed_coordinates(&run.model, &mut candidate_x);
            (coordinates.with_vec(&candidate_x), candidate_x)
        });

        let (next, next_coords, next_x, accepted_alpha) = match search.accepted {
            Some(step) => (step.trial, step.coordinates, step.point, step.alpha),
            None => {
                run.push(FitIteration {
                    iteration,
                    objective: run.objective,
                    gradient_norm: grad_norm,
                    step: 0.0,
                    ..Default::default()
                });
                if search.stopped_without_step(config, grad_norm) {
                    return Ok(EpisodeEnd::new(
                        true,
                        Some(crate::acceptance::ResolutionStop::LineSearch),
                        EpisodeStop::NoiseFloor,
                    ));
                }
                return Ok(EpisodeEnd::new(false, None, EpisodeStop::NoStep));
            }
        };

        run.cache.record_from_population(&next.evaluation);

        run.push(FitIteration {
            iteration,
            objective: run.objective,
            gradient_norm: grad_norm,
            step: accepted_alpha,
            ..Default::default()
        });

        run.record_failures_and_refresh_population(&next.evaluation);

        // Issue #142: `next_coords` is the newly accepted base — record its sensitivity for the
        // *next* outer iteration's line-search trials, same as the pre-loop computation above.
        // Issues #175, #270: the accepted point evaluated, so a gradient, a metric or a transport
        // that cannot be computed there is not evidence the step was bad. The step is kept and the
        // fit ends at it, with the reason in the report
        // (`FitRunContext::stop_at_accepted_point`), as in every line-search optimizer.
        let next_grad_coords = match run.gradient_at(&next.model, &next_coords) {
            Ok(gradient) => gradient.to_vec(),
            Err(error) => {
                run.stop_at_accepted_point(Some(next), &error);
                return Ok(EpisodeEnd::new(
                    false,
                    None,
                    EpisodeStop::StoppedAtAcceptedPoint,
                ));
            }
        };

        // Assemble G(x_{k+1}) and L_{k+1}
        let next_metric = assemble_metric(
            &next.model,
            &run.active_population,
            policy,
            config,
            Some(&run.cache),
            Some(&next.evaluation),
            run.prior.as_ref().map(|prior| &prior.bound),
        );
        #[cfg(test)]
        let next_metric = next_metric.and_then(|metric| {
            use crate::trust_region::refresh_fault;
            refresh_fault::check(refresh_fault::Stage::Metric)?;
            Ok(metric)
        });
        let (next_g, next_lower) = match next_metric {
            Ok(pair) => pair,
            Err(error) => {
                run.stop_at_accepted_point(Some(next), &error);
                return Ok(EpisodeEnd::new(
                    false,
                    None,
                    EpisodeStop::StoppedAtAcceptedPoint,
                ));
            }
        };

        let next_grad_riemann = match solve_cholesky(&next_lower, &next_grad_coords) {
            Ok(gradient) => gradient,
            Err(error) => {
                run.stop_at_accepted_point(Some(next), &error);
                return Ok(EpisodeEnd::new(
                    false,
                    None,
                    EpisodeStop::StoppedAtAcceptedPoint,
                ));
            }
        };
        let next_grad_norm = riemannian_norm(&next_g, &next_grad_riemann);

        // Check convergence on common subjects
        let (current_common_obj, cand_common_obj) = run.common_subject_objectives(&next);
        let objective_change = (current_common_obj - cand_common_obj).abs();
        let objective_plateau = match config
            .stopping
            .plateau_objective
            .resolve(PlateauObjective::Relative)
        {
            PlateauObjective::Absolute => objective_change < config.objective_tolerance,
            _ => objective_change / (current_common_obj.abs() + 1.0) < config.objective_tolerance,
        };
        if next_grad_norm < config.gradient_tolerance {
            converged = Some(EpisodeStop::Gradient);
        } else if objective_plateau
            && next_grad_norm < config.gradient_tolerance * config.plateau_gradient_multiplier
        {
            converged = Some(EpisodeStop::Plateau);
        }

        // --- Riemannian BFGS Update via Isometric Vector Transport ---
        // Tangent step in T_{x_k}M: alpha * p_k
        let step_k: Vec<f64> = p_k.iter().map(|&p| accepted_alpha * p).collect();
        if let Err(error) = operator.update(
            &lower_k,
            &next_g,
            &next_lower,
            &step_k,
            &grad_riemann,
            &next_grad_riemann,
        ) {
            return Ok(match converged {
                // Converged at the new point: the transport was for a step it will not take.
                Some(stop) => {
                    run.set_point(next);
                    EpisodeEnd::new(true, None, stop)
                }
                None => {
                    run.stop_at_accepted_point(Some(next), &error);
                    EpisodeEnd::new(false, None, EpisodeStop::StoppedAtAcceptedPoint)
                }
            });
        }

        // Advance iterates
        run.set_point(next);
        coordinates = next_coords;
        x_k = next_x;
        grad_coords = next_grad_coords;
        grad_riemann = next_grad_riemann;
        grad_norm = next_grad_norm;
        lower_k = next_lower;
    }

    Ok(match converged {
        Some(stop) => EpisodeEnd::new(true, None, stop),
        None => EpisodeEnd::new(false, None, EpisodeStop::Budget),
    })
}

/// The Riemannian inverse-Hessian operator of R-BFGS, carried between tangent spaces by the
/// isometric transport of the metric's Cholesky factors. Shared by the single-level loop above
/// and the structured line search (issue #314).
pub(crate) struct RiemannianBfgs {
    h_k: Vec<Vec<f64>>,
}

impl RiemannianBfgs {
    /// The identity operator over `d` coordinates.
    pub(crate) fn new(d: usize) -> Self {
        Self {
            h_k: identity_matrix(d),
        }
    }

    /// `p = -H grad_riemann` and `<grad_riemann, p>_G = grad_coords . p`; where that is not a
    /// descent direction the operator is reset to the identity and `p = -grad_riemann`.
    pub(crate) fn direction(
        &mut self,
        grad_coords: &[f64],
        grad_riemann: &[f64],
    ) -> (Vec<f64>, f64) {
        let d = grad_riemann.len();
        let mut p_k = vec![0.0; d];
        for i in 0..d {
            let mut sum = 0.0;
            for j in 0..d {
                sum += self.h_k[i][j] * grad_riemann[j];
            }
            p_k[i] = -sum;
        }

        // Inner product <grad_riemann, p_k>_G = grad_coords^T * p_k
        let mut g_dot_p = dot_product(grad_coords, &p_k);

        // Safeguard: if not a descent direction due to numerical drift, reset H_k to identity
        if g_dot_p >= 0.0 {
            self.h_k = identity_matrix(d);
            for i in 0..d {
                p_k[i] = -grad_riemann[i];
            }
            g_dot_p = dot_product(grad_coords, &p_k);
            if g_dot_p >= 0.0 {
                g_dot_p = -1e-8;
            }
        }
        (p_k, g_dot_p)
    }

    /// The update across the accepted tangent step `step_k` at `x_k` (factor `lower_k`) to
    /// `x_{k+1}` (metric `next_g`, factor `next_lower`), from the Riemannian gradients at both.
    /// An error is a transport that could not be formed; the operator is then unchanged.
    pub(crate) fn update(
        &mut self,
        lower_k: &[Vec<f64>],
        next_g: &[Vec<f64>],
        next_lower: &[Vec<f64>],
        step_k: &[f64],
        grad_riemann: &[f64],
        next_grad_riemann: &[f64],
    ) -> Result<()> {
        let d = step_k.len();
        // Transport step_k to T_{x_{k+1}}M: s_k = T_{k -> k+1}(step_k)
        let s_k = transport_forward(lower_k, next_lower, step_k)?;

        // Transport grad_riemann to T_{x_{k+1}}M: g_k^{trans} = T_{k -> k+1}(grad_riemann)
        let g_trans = transport_forward(lower_k, next_lower, grad_riemann)?;

        // Riemannian gradient difference in T_{x_{k+1}}M: y_k = grad_{k+1} - g_k^{trans}
        let y_k: Vec<f64> = next_grad_riemann
            .iter()
            .zip(&g_trans)
            .map(|(a, b)| a - b)
            .collect();

        // Transport inverse Hessian operator: \tilde{H}_k = T H_k T^{-1}
        let h_tilde = match transport_operator(&self.h_k, lower_k, next_lower) {
            Ok(h) => h,
            Err(_) => identity_matrix(d),
        };

        // Solve \tilde{H}_k * b_s = s_k for b_s = \tilde{B}_k * s_k
        let b_s = solve_general_system(&h_tilde, &s_k).unwrap_or_else(|_| s_k.clone());

        // Riemannian inner products at x_{k+1}: <s_k, y_k>_{k+1} and <s_k, b_s>_{k+1}
        let sy = riemannian_inner_product(next_g, &s_k, &y_k);
        let sb = riemannian_inner_product(next_g, &s_k, &b_s);

        // Powell (1978) damping under the Riemannian metric:
        // Ensure <s_k, \bar{y}_k>_{k+1} >= 0.2 <s_k, \tilde{B}_k s_k>_{k+1}
        let (y_bar, sy_bar) = if sb > 0.0 && sy < 0.2 * sb {
            let theta = (0.8 * sb) / (sb - sy);
            let y_damped: Vec<f64> = y_k
                .iter()
                .zip(&b_s)
                .map(|(&y, &b)| theta * y + (1.0 - theta) * b)
                .collect();
            let sy_d = riemannian_inner_product(next_g, &s_k, &y_damped);
            (y_damped, sy_d)
        } else {
            (y_k, sy)
        };

        // If Riemannian curvature is strictly positive, update H_{k+1}
        if sy_bar > 1e-12 {
            let rho = 1.0 / sy_bar;
            // eta = G_{k+1} * y_bar
            let eta = matrix_vector_mul(next_g, &y_bar);

            // Compute H_{k+1} = V \tilde{H}_k V^* + rho * s_k * (G_{k+1} s_k)^T
            let mut next_h = vec![vec![0.0; d]; d];
            let mut ej = vec![0.0; d];
            for j in 0..d {
                ej[j] = 1.0;
                // V^* ej = ej - (rho * s_k^T * G_{k+1} * ej) * y_bar
                let s_dot_g_ej = riemannian_inner_product(next_g, &s_k, &ej);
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
            self.h_k = next_h;
        } else {
            self.h_k = h_tilde;
        }
        Ok(())
    }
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
    prior: Option<&crate::population_prior::BoundPopulationPrior>,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let (g, units) =
        assemble_metric_values(model, population, policy, config, cache, evaluation, prior)?;
    let floors = crate::chart_units::metric_floors(&units, g.len())?;
    ridge_cholesky(&g, &RidgeSchedule::fit_metric(config.metric_ridge), &floors).ok_or_else(|| {
        MantraError::Numerical("failed to Cholesky factorize Riemannian metric tensor".into())
    })
}

/// [`assemble_metric`]'s matrix before any ridge, with the chart units of its coordinates: a
/// saddle audit reads it as it is (issue #286). A fit's population prior (issue #202) adds its
/// positive semidefinite metric, before a coordinate the likelihood leaves uninformed is refused:
/// the prior informs it.
pub(crate) fn assemble_metric_values(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    cache: Option<&SubjectModeCache>,
    evaluation: Option<&PopulationEvaluation>,
    prior: Option<&crate::population_prior::BoundPopulationPrior>,
) -> Result<(Vec<Vec<f64>>, Vec<crate::chart_units::ChartUnit>)> {
    mantra_engine::eval_counts::bump_metric();
    let step = config.finite_difference_step;
    let fixed_metric = fixed_effect_metric(model, population, policy, config, evaluation)?;
    let omega_metric = omega_expected_information_metric(
        model,
        population,
        policy,
        config.marginal_approximation,
        step,
        cache,
    )?;
    let residual_metric = residual_expected_information_metric(
        model,
        population,
        policy,
        config.marginal_approximation,
        step,
        cache,
    )?;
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
        crate::mixture_weight_bhhh_metric_for(
            model,
            population,
            policy,
            config.marginal_approximation,
        )?
    } else {
        Vec::new()
    };

    // A FREM plan's covariate block (issue #212; `frem_metric`).
    let frem_metric = crate::frem_metric::frem_complete_data_metric(model, population)?;
    // Chart order `[fixed; omega; frem; residual; weights]`, cross blocks dropped.
    let mut g = place_blocks(&[
        fixed_metric,
        omega_metric,
        frem_metric,
        residual_metric,
        weight_metric,
    ]);
    if let Some(prior) = prior {
        prior.add_metric(&crate::read_coordinates(model)?.to_vec(), &mut g)?;
    }
    // Ridge regularization to ensure strict positive-definiteness
    // Ridge regularization, each coordinate's floor in its own chart unit (issue #278).
    let units = {
        use crate::chart_units::{chart_units_in, ChartBlock};
        chart_units_in(
            model,
            &[
                ChartBlock::Fixed,
                ChartBlock::Omega,
                ChartBlock::Frem,
                ChartBlock::Residual,
                ChartBlock::MixtureWeights,
            ],
        )?
    };
    crate::chart_units::require_informed_own_entries(
        &g,
        &units,
        &model.free_fixed_coordinate_labels(),
        "fixed-effect metric",
    )?;
    Ok((g, units))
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
