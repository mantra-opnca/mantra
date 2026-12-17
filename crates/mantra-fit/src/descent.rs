//! The damped-descent optimizers: natural gradient, Fisher scoring and the Euclidean comparator.
//! They share one loop and differ in how a direction is built from the gradient.

use crate::chart_units::ChartUnit;
use crate::episode::{EpisodeEnd, EpisodeStop};
use crate::line_search::{armijo_backtrack, LineSearchPolicy};
use crate::run_context::FitRunContext;
use crate::*;
use mantra_data::SegmentedPopulation;
use mantra_engine::{solve_cholesky, PopulationEvaluation, SubjectModeCache};
use mantra_information::{
    population_mixture_agq_nll_closure_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached,
};
use mantra_model::{cholesky, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use mantra_types::{MantraError, Result};

/// Diagonal (cross-coordinate terms within the block ignored) of the exact population `laplace_nll`
/// Hessian, restricted to one block, via `population_laplace_nll_implicit_function_theorem_closure`
/// (issue #27) — the exact closed-form replacement for this function's former finite-difference
/// body. Used both as the natural-gradient preconditioner for the Omega/residual blocks and,
/// inverted, as their observed-information standard errors, so the optimizer and the reported
/// uncertainty never diverge. Only the diagonal is *used*; the full exact off-diagonal curvature is
/// available from the same closure call should a future block-dense metric want it.
#[allow(dead_code)]
pub(crate) fn block_diagonal_curvature(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    block: Block,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<f64>> {
    let candidate = apply_coordinates(model, base)?;
    let (_, hessian_decomposition) =
        evaluate_cached_closure(&candidate, population, policy, approximation, base, cache)?;
    let hessian = &hessian_decomposition.information.values;
    Ok(base
        .layout()
        .theta_range(block.kind())
        .map(|i| hessian[i][i])
        .collect())
}

/// The Omega and residual diagonal curvature blocks together, via a *single*
/// `population_laplace_nll_implicit_function_theorem_closure` call — used by
/// `fit_natural_gradient`'s per-iteration direction computation instead of two separate
/// `block_diagonal_curvature` calls, halving the number of exact-closure evaluations in that hot
/// loop (the closure itself does third/fourth-order tensor work per subject, so avoiding redundant
/// calls materially matters for fit performance, unlike the one-off uncertainty-reporting callers
/// of `block_diagonal_curvature`, which stay as separate calls for clarity).
pub(crate) fn omega_and_residual_diagonal_curvature(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let candidate = apply_coordinates(model, base)?;
    // Issue #175: `fit_natural_gradient`'s Omega/residual blocks use *observed* diagonal curvature
    // (unlike `fit_fisher`'s dense expected-information blocks); for a `population_mixture` plan,
    // that's the already-FD-validated class-marginalized Hessian's own diagonal (Louis' identity),
    // not a new derivation — it's not routed through `CLOSURE_CACHE` (that cache is keyed for the
    // non-mixture closure only), so this always recomputes for a mixture plan.
    let hessian_values = if candidate.population_mixture.is_some() {
        match crate::adaptive_closure::mixture_grid(approximation)? {
            // The class-marginalized adaptive Hessian's diagonal (issue #252).
            Some(nodes) => {
                population_mixture_agq_nll_closure_cached(
                    &candidate, population, policy, nodes, None,
                )?
                .hessian
                .information
                .values
            }
            None => {
                population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                    &candidate, population, policy, None,
                )?
                .hessian
                .information
                .values
            }
        }
    } else {
        evaluate_cached_closure(&candidate, population, policy, approximation, base, cache)?
            .1
            .information
            .values
    };
    let diagonal = |kind| {
        base.layout()
            .theta_range(kind)
            .map(|i| hessian_values[i][i])
            .collect()
    };
    Ok((
        diagonal(ParameterBlockKind::Omega),
        diagonal(ParameterBlockKind::Residual),
        diagonal(ParameterBlockKind::Frem),
    ))
}

/// Regularized Newton-like step for a diagonal metric: the curvature magnitude is floored and
/// ridge-inflated exactly like the dense fixed-effect metric's diagonal, so a locally flat or
/// slightly non-convex coordinate still yields a bounded, descent-compatible direction (the
/// backtracking line search is what actually guarantees descent, not the sign of the curvature
/// estimate itself).
///
/// Both floors are in the coordinate's own chart unit (`units`, issue #278): `1e-8` of a unit of
/// information under the curvature and one unit under the ridge. With a unit of one, which is
/// every coordinate but a strict-lower entry of a covariance's factor, they are the `1e-8` and
/// the `1` they were.
pub(crate) fn diagonal_direction(
    gradient: &[f64],
    curvature: &[f64],
    ridge: f64,
    units: &[ChartUnit],
) -> Vec<f64> {
    debug_assert_eq!(units.len(), gradient.len(), "one chart unit per coordinate");
    gradient
        .iter()
        .zip(curvature)
        .zip(units)
        .map(|((g, h), unit)| {
            let floor = unit.information_floor();
            let magnitude = h.abs().max(1e-8 * floor);
            g / (magnitude + ridge * magnitude.max(floor))
        })
        .collect()
}

/// The chart units of the three blocks every single-level fitter has (issue #278).
pub(crate) struct BlockUnits {
    pub(crate) fixed: Vec<ChartUnit>,
    pub(crate) omega: Vec<ChartUnit>,
    pub(crate) frem: Vec<ChartUnit>,
    pub(crate) residual: Vec<ChartUnit>,
}

pub(crate) fn block_units(model: &ExecutableModelPlan) -> Result<BlockUnits> {
    use crate::chart_units::{chart_units_in, ChartBlock};
    Ok(BlockUnits {
        fixed: chart_units_in(model, &[ChartBlock::Fixed])?,
        omega: chart_units_in(model, &[ChartBlock::Omega])?,
        frem: chart_units_in(model, &[ChartBlock::Frem])?,
        residual: chart_units_in(model, &[ChartBlock::Residual])?,
    })
}

/// Shared damped-descent loop for both comparators below: they differ only in how a joint
/// direction is built from the current point and its joint gradient.
pub(crate) fn run_descent(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    method: (&str, &str),
    gradient_use: GradientUse,
    direction_of: impl Fn(
        &ExecutableModelPlan,
        &JointCoordinates,
        &JointCoordinates,
        &SegmentedPopulation,
        &SubjectModeCache,
        &PopulationEvaluation,
        Option<&PriorMetric>,
    ) -> Result<JointCoordinates>,
) -> Result<FitResult> {
    validate_eta_predictor_backend(policy)?;
    config.validate_for(OptimizerFamily::LineSearch, method.0)?;
    let line_search = LineSearchPolicy::DESCENT.declared(&config.stopping);
    let mut run = FitRunContext::start(initial, population, policy, config)?;
    if gradient_use == GradientUse::BesideCurvature {
        run.reads_curvature_beside_gradient();
    }
    let mut driver = crate::episode::LineSearchDriver {
        run,
        episode: |run: &mut FitRunContext<'_>, budget: usize| {
            descent_episode(run, budget, &line_search, &direction_of)
        },
    };
    let driven = crate::saddle_audit::drive(&mut driver)?;
    crate::saddle_audit::finish(driver.run, method, driven)
}

/// One episode of [`run_descent`] from the run's current point.
fn descent_episode(
    run: &mut FitRunContext<'_>,
    budget: usize,
    line_search: &LineSearchPolicy,
    direction_of: &impl Fn(
        &ExecutableModelPlan,
        &JointCoordinates,
        &JointCoordinates,
        &SegmentedPopulation,
        &SubjectModeCache,
        &PopulationEvaluation,
        Option<&PriorMetric>,
    ) -> Result<JointCoordinates>,
) -> Result<EpisodeEnd> {
    let config = run.config;
    let resumed = run.is_resumed();

    for iteration in 0..budget {
        crate::run_context::attempt_started();
        // `coordinates` is the last accepted point (`initial`, or last iteration's accepted
        // candidate), so the sensitivities `run.gradient` records are the accepted base this
        // iteration's line-search trials predict from (issue #138).
        let coordinates = read_coordinates(&run.model)?;
        // Issue #270: after the first iteration this point is one a line search accepted. A
        // gradient or a direction that cannot be computed there ends the fit at it, with the
        // reason in the report; at the start point it is the caller's error. An episode the
        // saddle audit resumed (issue #286) starts at a point the audit accepted.
        let gradient = match run.gradient(&coordinates) {
            Ok(gradient) => gradient,
            Err(error) if iteration > 0 || resumed => {
                run.stop_at_accepted_point(None, &error);
                return Ok(EpisodeEnd::new(
                    false,
                    None,
                    EpisodeStop::StoppedAtAcceptedPoint,
                ));
            }
            Err(error) => return Err(error),
        };
        let norm = joint_norm(&gradient);
        if norm < config.gradient_tolerance {
            run.push(FitIteration {
                iteration,
                objective: run.objective,
                gradient_norm: norm,
                step: 0.0,
                ..Default::default()
            });
            return Ok(EpisodeEnd::new(true, None, EpisodeStop::Gradient));
        }
        if run.stops_on_a_nearly_singular_block(iteration, norm) {
            return Ok(EpisodeEnd::new(
                false,
                None,
                EpisodeStop::ConditionalHessianStop,
            ));
        }

        mantra_engine::eval_counts::bump_metric();
        let prior_metric = PriorMetric::at(run, &coordinates)?;
        let direction = match direction_of(
            &run.model,
            &coordinates,
            &gradient,
            &run.active_population,
            &run.cache,
            &run.evaluation,
            prior_metric.as_ref(),
        ) {
            Ok(direction) => direction,
            Err(error) if iteration > 0 || resumed => {
                run.stop_at_accepted_point(None, &error);
                return Ok(EpisodeEnd::new(
                    false,
                    None,
                    EpisodeStop::StoppedAtAcceptedPoint,
                ));
            }
            Err(error) => return Err(error),
        };
        // Found while investigating issue #133: `run_descent` was the one production line search
        // still accepting any decrease at all, unlike `bfgs.rs`/`rbfgs.rs`'s Armijo-gated search.
        // Bringing it in line is a correct, theoretically-motivated hardening on its own (a large,
        // badly-scaled trial step can otherwise claim credit for a decrease far smaller than its
        // step size predicts) — measured against #133's own Tier 6 replicates, it left every
        // outcome unchanged (the accepted-but-barely-decreasing steps observed there came from
        // truly large absolute objective drops that already satisfy a c1=1e-4 Armijo bound, not
        // from marginal ones this guards against), so it is not itself a #133 fix; kept as a
        // correctness improvement in its own right, independent of that issue's resolution below.
        // Does not touch #114 (the `converged` flag's own false-positive/false-negative
        // criteria), which this change leaves exactly as before.
        //
        // `step_joint` computes `coordinates - alpha * direction` (an implicit-Newton-style
        // convention: `direction = M^{-1} gradient` from an SPD `M`, not the actual move applied),
        // so the move actually taken is `p = -direction` and the directional derivative to check
        // is `g^T p = -(g^T direction)`.
        let g_dot_p = -joint_dot(&gradient, &direction);
        let (direction, g_dot_p) = if g_dot_p >= 0.0 {
            // `direction_of` should always return a descent direction for an SPD-regularized
            // metric (`g^T M^{-1} g > 0`); this fallback is the same safety net `bfgs.rs` uses for
            // its own quasi-Newton direction, not an expected steady-state path here. The
            // fallback direction is `gradient` itself (not `-gradient`): `step_joint` will negate
            // it, giving the standard steepest-descent move `coordinates - alpha * gradient`.
            let fallback_dot = -joint_dot(&gradient, &gradient);
            (gradient.clone(), fallback_dot)
        } else {
            (direction, g_dot_p)
        };
        let search = armijo_backtrack(run, line_search, config.initial_step, g_dot_p, |alpha| {
            let mut candidate = step_joint(&coordinates, &direction, alpha);
            canonicalize_fixed_coordinates(&run.model, candidate.fixed_mut());
            (candidate, ())
        });

        run.push(FitIteration {
            iteration,
            objective: run.objective,
            gradient_norm: norm,
            step: search.step(),
            ..Default::default()
        });

        if let Some(step) = search.accepted {
            let candidate = step.trial;
            let (current_common_obj, cand_common_obj) = run.common_subject_objectives(&candidate);
            let diff = current_common_obj - cand_common_obj;

            run.cache.record_from_population(&candidate.evaluation);
            run.record_failures_and_refresh_population(&candidate.evaluation);
            run.set_point(candidate);

            let objective_bound = match config
                .stopping
                .plateau_objective
                .resolve(PlateauObjective::Relative)
            {
                PlateauObjective::Absolute => config.objective_tolerance,
                _ => config.objective_tolerance * (1.0 + current_common_obj.abs()),
            };
            if diff <= objective_bound
                && norm < config.gradient_tolerance * config.plateau_gradient_multiplier
            {
                return Ok(EpisodeEnd::new(true, None, EpisodeStop::Plateau));
            }
        } else {
            if search.stopped_without_step(config, norm) {
                return Ok(EpisodeEnd::new(
                    true,
                    Some(crate::acceptance::ResolutionStop::LineSearch),
                    EpisodeStop::NoiseFloor,
                ));
            }
            return Ok(EpisodeEnd::new(false, None, EpisodeStop::NoStep));
        }
    }
    Ok(EpisodeEnd::new(false, None, EpisodeStop::Budget))
}

/// Ridge-regularizes a dense expected-information metric and solves for the natural-gradient
/// direction against `gradient` — shared by every dense (non-diagonal) block across
/// `fit_natural_gradient` and `fit_fisher`.
///
/// The ridge is `ridge * max(|a_ii|, one unit of information in the coordinate's own chart
/// unit)` (`units`, issue #278).
pub(crate) fn dense_natural_gradient_direction(
    mut metric: Vec<Vec<f64>>,
    gradient: &[f64],
    ridge: f64,
    units: &[ChartUnit],
) -> Result<Vec<f64>> {
    let floors = crate::chart_units::metric_floors(units, metric.len())?;
    crate::metric_assembly::add_relative_ridge(&mut metric, ridge, &floors);
    let lower = cholesky(&metric).map_err(|_| {
        MantraError::Numerical("regularized expected-information metric is not SPD".into())
    })?;
    solve_cholesky(&lower, gradient)
}

/// Jointly fits fixed effects, dense Omega, and residual-error scales with a block-diagonal
/// natural-gradient metric: the dense individual-expected-FIM-at-eta-zero block for fixed
/// effects (unchanged from the original fixed-effect-only slice), and a diagonal
/// observed-curvature block each for Omega (log-Cholesky chart) and residual scales
/// (log-positive chart). Cross-block curvature is approximated as zero.
pub fn fit_natural_gradient(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    // Issue #81 axis 3 phase 6: `omega_and_residual_diagonal_curvature`'s non-mixture branch
    // reads `evaluate_cached_closure`'s Hessian diagonal directly — the same phase-4a-verified
    // engine IFT closure `full_gradient`/`fit_rtr` already use, with no separate residual-binding
    // machinery of its own.
    crate::catalog::validate_plan_structure(
        initial,
        OptimizerKind::NaturalGradient.spec().entry_point,
    )?;
    run_descent(
        initial,
        population,
        policy,
        config,
        (
            "damped_natural_gradient_product_manifold",
            "block_diagonal: individual_expected_fim_at_eta_zero (fixed effects, dense) + \
             diagonal observed curvature (Omega, log-Cholesky) + diagonal observed curvature \
             (residual, log-positive) + BHHH weight-block metric for a population_mixture plan \
             (issue #175); cross-block curvature approximated as zero",
        ),
        GradientUse::BesideCurvature,
        |model, coordinates, gradient, active_population, cache, evaluation, prior| {
            let mut fixed_metric =
                fixed_effect_metric(model, active_population, policy, config, Some(evaluation))?;
            PriorMetric::add_block(prior, ParameterBlockKind::Fixed, &mut fixed_metric);
            let units = block_units(model)?;
            crate::chart_units::require_informed_own_entries(
                &fixed_metric,
                &units.fixed,
                &model.free_fixed_coordinate_labels(),
                "fixed-effect metric",
            )?;
            let fixed_direction = dense_natural_gradient_direction(
                fixed_metric,
                gradient.fixed(),
                config.metric_ridge,
                &units.fixed,
            )?;
            let (mut omega_curvature, mut residual_curvature, mut frem_curvature) =
                omega_and_residual_diagonal_curvature(
                    model,
                    active_population,
                    policy,
                    config.marginal_approximation,
                    coordinates,
                    Some(cache),
                )?;
            PriorMetric::add_diagonal(prior, ParameterBlockKind::Omega, &mut omega_curvature);
            PriorMetric::add_diagonal(prior, ParameterBlockKind::Residual, &mut residual_curvature);
            PriorMetric::add_diagonal(prior, ParameterBlockKind::Frem, &mut frem_curvature);
            let omega_direction = diagonal_direction(
                gradient.omega(),
                &omega_curvature,
                config.metric_ridge,
                &units.omega,
            );
            let residual_direction = diagonal_direction(
                gradient.residual(),
                &residual_curvature,
                config.metric_ridge,
                &units.residual,
            );
            // A FREM plan's covariate block (issue #212): its own diagonal observed curvature.
            let frem_direction = diagonal_direction(
                gradient.frem(),
                &frem_curvature,
                config.metric_ridge,
                &units.frem,
            );
            debug_assert!(
                gradient.pi().is_empty()
                    && gradient.rho().is_empty()
                    && gradient.sigma_group().is_empty(),
                "descent optimizers reject occasion/period/group blocks"
            );
            // Issue #175: `mixture_weight_bhhh_metric`'s own doc comment explains why this is the
            // documented treatment rather than a closed-form expected-information block.
            let weight_direction = if gradient.weights().is_empty() {
                Vec::new()
            } else {
                let weight_metric = mixture_weight_bhhh_metric_for(
                    model,
                    active_population,
                    policy,
                    config.marginal_approximation,
                )?;
                dense_natural_gradient_direction(
                    weight_metric,
                    gradient.weights(),
                    config.metric_ridge,
                    &crate::chart_units::unit_free(gradient.weights().len()),
                )?
            };
            JointCoordinates::from_blocks(vec![
                (ParameterBlockKind::Fixed, fixed_direction),
                (ParameterBlockKind::Omega, omega_direction),
                (ParameterBlockKind::Frem, frem_direction),
                (ParameterBlockKind::Residual, residual_direction),
                (ParameterBlockKind::MixtureWeights, weight_direction),
            ])
        },
    )
}

/// Euclidean steepest-descent comparator over the identical product-manifold chart: no metric
/// preconditioning in any block, just the joint gradient normalized by its own norm.
pub fn fit_euclidean(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    // Issue #81 axis 3 phase 6: `full_gradient` already carries a Subject-level residual-effect
    // binding's correct gradient (phase 4a's engine work), and this comparator consumes that
    // gradient directly with no separate curvature/metric machinery of its own — the exact
    // `d2f5671`-style guard-lift precedent for `population_mixture`'s weight block.
    crate::catalog::validate_plan_structure(initial, OptimizerKind::Euclidean.spec().entry_point)?;
    validate_fixed_effect_metric(OptimizerKind::Euclidean.spec().entry_point, config)?;
    run_descent(
        initial,
        population,
        policy,
        config,
        (
            "euclidean_steepest_descent_product_manifold",
            "identity in the product-manifold chart (log-fixed-effect x log-Cholesky-Omega x log-residual x mixture-weight simplex)",
        ),
        GradientUse::Alone,
        |_model, _coordinates, gradient, _active_population, _cache, _evaluation, _prior| {
            // Every block, the mixture weights included (issue #175: `full_gradient` already
            // populates them from the closure's own weight score).
            let scale = joint_norm(gradient).max(1.0);
            Ok(gradient.map(|_, value| value / scale))
        },
    )
}

/// Comparator/ablation of `fit_natural_gradient` that is fully Fisher-preconditioned in every
/// block rather than only the fixed-effect one: the dense individual-expected-FIM-at-eta-zero
/// block for fixed effects (identical to `fit_natural_gradient`), and the dense linearized
/// (REML-style) expected-information block each for Omega (log-Cholesky chart) and
/// residual-error scales (log-positive chart) — replacing `fit_natural_gradient`'s diagonal
/// *observed*-curvature approximation for those two blocks with `mantra-information`'s
/// `expected_information_omega_log_cholesky`/`expected_information_residual_log_positive`.
/// Cross-block curvature is still approximated as zero, matching every other comparator here.
///
/// Callers should also pass a `RuntimePolicy` with `eta_optimizer: FisherScoring` to get genuine
/// Fisher-preconditioning end to end: the conditional-mode (EBE) solves nested inside every
/// objective/gradient evaluation this function performs otherwise stay on the damped-Newton
/// observed-Hessian path regardless of which of these two fitters is called.
pub fn fit_fisher(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    // Issue #81 axis 3 phase 6: `fixed_effect_metric`/`omega_expected_information_metric`/
    // `residual_expected_information_metric` all now resolve a Subject-level residual-effect
    // binding at each subject's own eta (`weighted_jacobian_decomposition`/
    // `subject_linearization`'s phase-6 fix in `mantra-information`) — this was a real,
    // independently-verified gap, not a mechanical guard-lift like the other three optimizers.
    crate::catalog::validate_plan_structure(initial, OptimizerKind::Fisher.spec().entry_point)?;
    run_descent(
        initial,
        population,
        policy,
        config,
        (
            "damped_natural_gradient_product_manifold_fisher",
            "block_diagonal: individual_expected_fim_at_eta_zero (fixed effects, dense) + \
             linearized expected information (Omega, log-Cholesky, dense) + linearized expected \
             information (residual, log-positive, dense) + BHHH weight-block metric for a \
             population_mixture plan (issue #175); cross-block curvature approximated as zero",
        ),
        GradientUse::Alone,
        |model, _coordinates, gradient, active_population, cache, evaluation, prior| {
            let step = config.finite_difference_step;
            let mut fixed_metric =
                fixed_effect_metric(model, active_population, policy, config, Some(evaluation))?;
            PriorMetric::add_block(prior, ParameterBlockKind::Fixed, &mut fixed_metric);
            let units = block_units(model)?;
            crate::chart_units::require_informed_own_entries(
                &fixed_metric,
                &units.fixed,
                &model.free_fixed_coordinate_labels(),
                "fixed-effect metric",
            )?;
            let fixed_direction = dense_natural_gradient_direction(
                fixed_metric,
                gradient.fixed(),
                config.metric_ridge,
                &units.fixed,
            )?;
            // Issue #175: for a `population_mixture` plan, `model.uses_monte_carlo_information()`
            // is already true, so both of these already dispatch to `monte_carlo_metric`'s own
            // mixture-aware branch — no new code needed for the fixed/omega/residual blocks.
            let mut omega_metric = omega_expected_information_metric(
                model,
                active_population,
                policy,
                config.marginal_approximation,
                step,
                Some(cache),
            )?;
            PriorMetric::add_block(prior, ParameterBlockKind::Omega, &mut omega_metric);
            let omega_direction = dense_natural_gradient_direction(
                omega_metric,
                gradient.omega(),
                config.metric_ridge,
                &units.omega,
            )?;
            let mut residual_metric = residual_expected_information_metric(
                model,
                active_population,
                policy,
                config.marginal_approximation,
                step,
                Some(cache),
            )?;
            PriorMetric::add_block(prior, ParameterBlockKind::Residual, &mut residual_metric);
            let residual_direction = dense_natural_gradient_direction(
                residual_metric,
                gradient.residual(),
                config.metric_ridge,
                &units.residual,
            )?;
            // A FREM plan's covariate block (issue #212): its complete-data Fisher block.
            let frem_direction = if gradient.frem().is_empty() {
                Vec::new()
            } else {
                let mut frem_metric =
                    crate::frem_metric::frem_complete_data_metric(model, active_population)?;
                PriorMetric::add_block(prior, ParameterBlockKind::Frem, &mut frem_metric);
                dense_natural_gradient_direction(
                    frem_metric,
                    gradient.frem(),
                    config.metric_ridge,
                    &units.frem,
                )?
            };
            debug_assert!(
                gradient.pi().is_empty()
                    && gradient.rho().is_empty()
                    && gradient.sigma_group().is_empty(),
                "descent optimizers reject occasion/period/group blocks"
            );
            let weight_direction = if gradient.weights().is_empty() {
                Vec::new()
            } else {
                let weight_metric = mixture_weight_bhhh_metric_for(
                    model,
                    active_population,
                    policy,
                    config.marginal_approximation,
                )?;
                dense_natural_gradient_direction(
                    weight_metric,
                    gradient.weights(),
                    config.metric_ridge,
                    &crate::chart_units::unit_free(gradient.weights().len()),
                )?
            };
            JointCoordinates::from_blocks(vec![
                (ParameterBlockKind::Fixed, fixed_direction),
                (ParameterBlockKind::Omega, omega_direction),
                (ParameterBlockKind::Frem, frem_direction),
                (ParameterBlockKind::Residual, residual_direction),
                (ParameterBlockKind::MixtureWeights, weight_direction),
            ])
        },
    )
}

/// The population prior's positive semidefinite metric at a point, in the run's chart order
/// (issue #202): what a block-diagonal metric adds to each of its blocks. Cross-block entries a
/// block-diagonal metric drops are dropped from the prior's too, as from the likelihood's; the
/// gradient carries the prior exactly.
pub(crate) struct PriorMetric {
    matrix: Vec<Vec<f64>>,
    layout: crate::CoordinateLayout,
}

impl PriorMetric {
    pub(crate) fn at(
        run: &crate::run_context::FitRunContext<'_>,
        coordinates: &JointCoordinates,
    ) -> Result<Option<Self>> {
        let Some(prior) = &run.prior else {
            return Ok(None);
        };
        let x = coordinates.to_vec();
        let mut matrix = vec![vec![0.0; x.len()]; x.len()];
        prior.bound.add_metric(&x, &mut matrix)?;
        Ok(Some(Self {
            matrix,
            layout: coordinates.layout().clone(),
        }))
    }

    /// Adds the prior's block over `kind` to a dense block metric.
    pub(crate) fn add_block(
        prior: Option<&Self>,
        kind: ParameterBlockKind,
        metric: &mut [Vec<f64>],
    ) {
        let Some(prior) = prior else { return };
        let range = prior.layout.range(kind);
        for (a, i) in range.clone().enumerate() {
            for (b, j) in range.clone().enumerate() {
                metric[a][b] += prior.matrix[i][j];
            }
        }
    }

    /// Adds the diagonal of the prior's block over `kind` to a diagonal curvature.
    pub(crate) fn add_diagonal(
        prior: Option<&Self>,
        kind: ParameterBlockKind,
        diagonal: &mut [f64],
    ) {
        let Some(prior) = prior else { return };
        for (a, i) in prior.layout.range(kind).enumerate() {
            diagonal[a] += prior.matrix[i][i];
        }
    }
}
