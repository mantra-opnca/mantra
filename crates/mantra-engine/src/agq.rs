//! Adaptive Gauss-Hermite population marginal objective, value path (issue #252).
//!
//! `AdaptiveGaussHermiteContinuous { n }` approximates each subject's marginal integral
//! `int exp(-Q_i(eta; theta)) d eta` on a tensor grid centred at the conditional mode `eta_hat`
//! and scaled by the exact, undamped conditional Hessian `H` (`L L^T = H^-1`). Mode search, the
//! Hessian and the normalized `Q` (the prior's normalization included) are the ones
//! `LaplaceContinuous` uses; only the final reduction differs, and at `n = 1` the grid is the one
//! point `eta_hat` with weight 1, which this module never reaches (`n = 1` resolves to the
//! existing Laplace path upstream, so there is one one-node implementation).
//!
//! See `mantra_model::quadrature` for the node/weight convention and the subject-term formula.
//! The node sum is evaluated in log space with an online log-sum-exp, grid points are generated
//! lazily, and nodes are visited in a fixed lexicographic order inside the subject task, so the
//! result is bitwise identical across thread counts (subjects are reduced serially in canonical
//! order by the caller).

use crate::prior_whitening::{inverse_from_cholesky, PriorWhitening};
use crate::{
    classify_subject_error, covariates, eval_counts, evaluate_subject_detailed_seeded,
    logdet_from_cholesky, observation_nll_gradient_hessian_internal,
    reject_group_level_random_effects, reject_non_subject_residual_effect_bindings,
    reject_occasion_level_random_effects, solve_cholesky, EvaluationStage, PopulationEvaluation,
    PopulationStatus, SubjectErrorKind, SubjectEvaluation, SubjectFailure, SubjectModeCache,
    SubjectPartialState,
};
use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::{
    cholesky, AgqRule, AgqSpec, ApproximationKind, ExecutableModelPlan, GridAnchor, GridFactor,
    MarginalApproximation, MarginalApproximationDeclaration, OnlineLogSumExp, PriorFlooredAnchor,
    QuadratureGrid, RuntimePolicy,
};
use mantra_types::math;
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Grid byproducts of one subject's adaptive Gauss-Hermite evaluation. They cost nothing beyond
/// the node values already computed, and tell a reader whether the grid resolved the posterior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectQuadrature {
    pub nodes_per_dimension: usize,
    /// Nodes this subject evaluated (`n^q`, or 1 when `q = 0`).
    pub nodes: usize,
    /// The one-node Laplace term at the same mode, `Q(eta_hat) + 1/2 ln|H| - q/2 ln 2 pi`.
    pub laplace_nll: f64,
    /// `ln(L_n / L_1) = laplace_nll - marginal_nll`: how much the grid moved this subject's
    /// log-marginal away from the Laplace value (positive when the grid finds more mass).
    pub log_marginal_gain: f64,
    /// Effective number of nodes `1 / sum_k w_k^2` of the posterior node weights
    /// `w = softmax(ln p + |x|^2 - Q)`. Near 1 means a single node carries the integral.
    pub effective_nodes: f64,
    /// Posterior node-weight mass on the outermost grid shell (any coordinate at the first or last
    /// 1-D node). Present only for `n >= 3`; for `n <= 2` every node is on the shell. Large mass
    /// here says the grid is truncating the posterior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outer_shell_mass: Option<f64>,
}

/// Refuses every scope the first production release does not integrate (issue #252): each is an
/// explicit error, never a silent one-node fallback.
pub fn reject_adaptive_quadrature_scope(
    model: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    entry_point: &str,
) -> Result<()> {
    reject_occasion_level_random_effects(model, entry_point)?;
    reject_group_level_random_effects(model, entry_point)?;
    reject_non_subject_residual_effect_bindings(model, entry_point)?;
    crate::reject_frem_covariate_density(model, entry_point)?;
    if !model.held_zero_omega_indices().is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point}: AdaptiveGaussHermiteContinuous does not support held-zero random-effect \
             variances (the grid would integrate a reduced subspace whose derivative contract is \
             not defined; issue #252)"
        )));
    }
    if policy.unidentifiable_eta_policy == mantra_model::UnidentifiableEtaPolicy::ShrinkToPriorMean
    {
        return Err(MantraError::Unsupported(format!(
            "{entry_point}: AdaptiveGaussHermiteContinuous does not support \
             unidentifiable_eta_policy = shrink_to_prior_mean (it evaluates the Laplace \
             log-determinant at a lifted, non-stationary point and the screening is piecewise in \
             the parameters, so the grid has no defined derivative contract; issue #252)"
        )));
    }
    Ok(())
}

fn subject_failure(
    subject: &SubjectEvents,
    stage: EvaluationStage,
    kind: SubjectErrorKind,
    message: String,
    iteration: usize,
    eta: Vec<f64>,
) -> SubjectFailure {
    SubjectFailure {
        subject: subject.subject.clone(),
        stage,
        error_kind: kind,
        message,
        partial_state: Some(SubjectPartialState {
            iteration,
            eta,
            gradient_norm: None,
        }),
    }
}

/// One subject's adaptive Gauss-Hermite marginal. The returned evaluation has the Laplace mode,
/// Hessian and diagnostics, with `laplace_nll` replaced by the grid marginal and `quadrature`
/// carrying the byproducts (including the one-node Laplace term).
pub(crate) fn evaluate_subject_agq(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
    grid: &QuadratureGrid,
    rule: &AgqRule,
    spec: AgqSpec,
) -> std::result::Result<SubjectEvaluation, SubjectFailure> {
    let factor = spec.grid_factor;
    let mut evaluation = evaluate_subject_detailed_seeded(model, subject, policy, seed)?;
    let q = evaluation.eta.len();
    let eta_hat = evaluation.eta.clone();

    let bound;
    let model = match covariates::bind_subject_covariates(model, subject) {
        Ok(Some(plan)) => {
            bound = plan;
            &bound
        }
        Ok(None) => model,
        Err(err) => {
            return Err(subject_failure(
                subject,
                EvaluationStage::Predictions,
                classify_subject_error(&err),
                err.to_string(),
                0,
                eta_hat,
            ))
        }
    };

    let laplace_nll = evaluation.laplace_nll;
    let log_det = evaluation.hessian_log_determinant;
    let conditional_at_mode = evaluation.conditional_nll;

    // The grid is `eta_hat + A x` with `A A^T = H^-1`. `H` is read in the basis `eta = L z` where
    // `Omega = L L^T` is the identity (issue #280): there it is `W = I + L^T A_obs L`, and
    // `H^-1 = L W^-1 L^T` without `Omega^-1`. The lower Cholesky factor of `H^-1` is `L` times
    // that of `W^-1`, so the default grid is the same one in either basis; the transposed factor
    // is defined by `H` in the eta basis and is taken from `H^-1` there. `whitened_scale` is
    // `L^-1 A`, a node's displacement in `z`.
    //
    // `q = 0` is the ordinary conditional likelihood: one effective grid point, no scaling.
    let node_failure = |stage: EvaluationStage, kind: SubjectErrorKind, message: String| {
        subject_failure(
            subject,
            stage,
            kind,
            message,
            evaluation.iterations,
            eta_hat.clone(),
        )
    };
    let not_positive_definite = |err: MantraError| {
        node_failure(
            EvaluationStage::LaplaceLogDeterminant,
            SubjectErrorKind::NonPositiveDefiniteHessian,
            err.to_string(),
        )
    };
    // The grid's anchor (`GridAnchor`): `W` itself, or `W` floored at the prior along every
    // whitened direction where its eigenvalue is below one. `anchor_raise` is `ln|W_f| - ln|W|`, the
    // grid's log-determinant over the Laplace one; zero, and `W` the anchor bit for bit, wherever no
    // eigenvalue is below one.
    let mut anchor_raise = 0.0;
    let (whitening, z_hat, whitened_scale) = if q == 0 {
        (
            PriorWhitening::new(Vec::new(), 0).map_err(not_positive_definite)?,
            Vec::new(),
            Vec::new(),
        )
    } else {
        let whitening = model
            .omega_lower()
            .map(<[Vec<f64>]>::to_vec)
            .and_then(PriorWhitening::single)
            .map_err(not_positive_definite)?;
        let z_hat = whitening
            .coordinates(&eta_hat)
            .map_err(not_positive_definite)?;
        let observation = observation_nll_gradient_hessian_internal(
            model,
            subject,
            &eta_hat,
            policy.generic_ode_solver,
        )
        .map_err(|err| {
            node_failure(
                EvaluationStage::FinalHessian,
                classify_subject_error(&err),
                err.to_string(),
            )
        })?;
        let mut whitened_hessian = whitening.curvature(&observation.hessian);
        for (i, row) in whitened_hessian.iter_mut().enumerate() {
            row[i] += 1.0;
        }
        // The undamped Hessian that defines `LaplaceContinuous`; a failed factorization is a typed
        // subject failure, never regularized.
        let lower_w = cholesky(&whitened_hessian).map_err(not_positive_definite)?;
        let inverse_w = inverse_from_cholesky(&lower_w).map_err(not_positive_definite)?;
        debug_assert!(
            (logdet_from_cholesky(&lower_w) - whitening.prior_log_determinant() - log_det).abs()
                <= 1e-6 * log_det.abs().max(1.0)
        );
        let (lower_w, inverse_w) = match spec.anchor {
            GridAnchor::ConditionalHessian => (lower_w, inverse_w),
            GridAnchor::PriorFloored => {
                match PriorFlooredAnchor::of(&whitened_hessian).map_err(not_positive_definite)? {
                    None => (lower_w, inverse_w),
                    Some(floored) => {
                        let lower_f = cholesky(floored.matrix()).map_err(not_positive_definite)?;
                        let inverse_f =
                            inverse_from_cholesky(&lower_f).map_err(not_positive_definite)?;
                        anchor_raise =
                            logdet_from_cholesky(&lower_f) - logdet_from_cholesky(&lower_w);
                        (lower_f, inverse_f)
                    }
                }
            }
        };
        let whitened_scale = match factor {
            GridFactor::LowerCholeskyOfInverse => cholesky(&inverse_w).map_err(|err| {
                node_failure(
                    EvaluationStage::LaplaceLogDeterminant,
                    SubjectErrorKind::NonPositiveDefiniteHessian,
                    format!("lower Cholesky factor of the inverse conditional Hessian: {err}"),
                )
            })?,
            GridFactor::InverseTransposeCholesky => {
                // `H^-1 = L W^-1 L^T`, column by column, then its upper factor `L_H^-T`.
                let mut inverse = vec![vec![0.0; q]; q];
                for j in 0..q {
                    let mut unit = vec![0.0; q];
                    unit[j] = 1.0;
                    let column = whitening.latent(
                        &solve_cholesky(&lower_w, &whitening.covector(&unit))
                            .map_err(not_positive_definite)?,
                    );
                    for (i, value) in column.into_iter().enumerate() {
                        inverse[i][j] = value;
                    }
                }
                let inverse: Vec<Vec<f64>> = (0..q)
                    .map(|i| {
                        (0..q)
                            .map(|j| 0.5 * (inverse[i][j] + inverse[j][i]))
                            .collect()
                    })
                    .collect();
                let scale = mantra_model::upper_triangular_factor(&inverse).map_err(|err| {
                    node_failure(
                        EvaluationStage::LaplaceLogDeterminant,
                        SubjectErrorKind::NonPositiveDefiniteHessian,
                        format!("upper factor of the inverse conditional Hessian: {err}"),
                    )
                })?;
                // `L^-1 A`, a column at a time.
                let mut whitened = vec![vec![0.0; q]; q];
                for j in 0..q {
                    let column: Vec<f64> = (0..q).map(|i| scale[i][j]).collect();
                    for (i, value) in whitening
                        .coordinates(&column)
                        .map_err(not_positive_definite)?
                        .into_iter()
                        .enumerate()
                    {
                        whitened[i][j] = value;
                    }
                }
                whitened
            }
        };
        (whitening, z_hat, whitened_scale)
    };

    let n = grid.nodes_per_dimension();
    let mut value = OnlineLogSumExp::new(0);
    let mut squared = OnlineLogSumExp::new(0);
    let mut outer = OnlineLogSumExp::new(0);
    let mut nodes = 0usize;
    // The plan and the subject are the same at every node (issue #425).
    let mut node_value =
        crate::kernel_program::SubjectValue::new(model, subject, policy.generic_ode_solver);
    for point in grid.points(std::sync::Arc::new(rule.clone())) {
        let node_z: Vec<f64> = (0..q)
            .map(|i| {
                z_hat[i]
                    + (0..q)
                        .map(|j| whitened_scale[i][j] * point.z[j])
                        .sum::<f64>()
            })
            .collect();
        let node_eta = whitening.latent(&node_z);
        let node_nll = if point.x_norm_sq == 0.0 {
            // The grid centre is exactly `eta_hat` (every `z` is zero); the mode's own value.
            conditional_at_mode
        } else {
            match node_value.observation_nll(&node_eta) {
                Ok(v) => v + whitening.prior_nll(&node_z),
                Err(err) => {
                    return Err(subject_failure(
                        subject,
                        EvaluationStage::QuadratureNode,
                        classify_subject_error(&err),
                        format!("node {} {:?}: {err}", point.ordinal, point.index),
                        point.ordinal,
                        node_eta,
                    ))
                }
            }
        };
        if !node_nll.is_finite() {
            return Err(subject_failure(
                subject,
                EvaluationStage::QuadratureNode,
                SubjectErrorKind::NumericalDivergence,
                format!(
                    "non-finite conditional objective {node_nll} at quadrature node {} {:?}",
                    point.ordinal, point.index
                ),
                point.ordinal,
                node_eta,
            ));
        }
        let g = point.ln_weight + point.x_norm_sq - node_nll;
        value.push(g, &[]);
        squared.push(2.0 * g, &[]);
        if n >= 3 && point.index.iter().any(|&i| i == 0 || i + 1 == n) {
            outer.push(g, &[]);
        }
        nodes += 1;
    }

    let log_sum = value.log_sum_exp();
    let marginal_nll =
        0.5 * (log_det + anchor_raise) - 0.5 * q as f64 * math::ln(2.0 * PI) - log_sum;
    let effective_nodes = math::exp(2.0 * log_sum - squared.log_sum_exp());
    let outer_shell_mass = if q > 0 && n >= 3 {
        Some(math::exp(outer.log_sum_exp() - log_sum))
    } else {
        None
    };
    evaluation.laplace_nll = marginal_nll;
    // The grid's marginal in place of the Laplace correction: the marginal minus the conditional
    // objective at the mode, over the same endpoint terms and prior (issue #225).
    evaluation.objective_decomposition = evaluation.objective_decomposition.as_ref().map(|d| {
        use crate::objective_decomposition::{SharedPart, SharedTermKind, TermLevel};
        Box::new(
            d.with_term(
                Some(SharedTermKind::LaplaceCorrection),
                SharedPart::new(
                    SharedTermKind::QuadratureCorrection,
                    TermLevel::Subject,
                    marginal_nll - evaluation.conditional_nll,
                    marginal_nll.abs() + evaluation.conditional_nll.abs(),
                )
                .dimension(q)
                .nodes(n),
                marginal_nll,
            ),
        )
    });
    evaluation.quadrature = Some(SubjectQuadrature {
        nodes_per_dimension: n,
        nodes,
        laplace_nll,
        log_marginal_gain: laplace_nll - marginal_nll,
        effective_nodes,
        outer_shell_mass,
    });
    Ok(evaluation)
}

/// One subject's class-marginalized adaptive Gauss-Hermite term for a `population_mixture` plan:
/// each class is bound with its covariance override, searched from its own seed and integrated on
/// its own grid ([`evaluate_subject_agq`]), then combined exactly as the Laplace mixture is
/// (`-logsumexp_k(ln w_k - AGQ_ik)`). A class that fails keeps its stage and kind and names the
/// class in the message.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_subject_mixture_agq(
    model: &ExecutableModelPlan,
    mixture: &mantra_model::PopulationMixture,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
    mixture_cache: Option<&crate::MixtureModeCache>,
    target_theta: Option<&[f64]>,
    grid: &QuadratureGrid,
    rule: &AgqRule,
    spec: AgqSpec,
) -> std::result::Result<SubjectEvaluation, SubjectFailure> {
    let admissible = crate::frem::admissible_classes(model, subject).map_err(|err| {
        subject_failure(
            subject,
            EvaluationStage::Predictions,
            classify_subject_error(&err),
            err.to_string(),
            0,
            Vec::new(),
        )
    })?;
    let mut classes = Vec::with_capacity(admissible.len());
    for (class, &weight) in admissible
        .iter()
        .map(|&index| (&mixture.classes[index], &mixture.weights.values()[index]))
    {
        let class_model = crate::bind_mixture_class(model, class).map_err(|err| {
            subject_failure(
                subject,
                EvaluationStage::Predictions,
                classify_subject_error(&err),
                format!("mixture class {}: {err}", class.id.0),
                0,
                Vec::new(),
            )
        })?;
        let class_seed = mixture_cache
            .and_then(|cache| cache.class(&class.id))
            .and_then(|class_cache| {
                target_theta
                    .and_then(|theta| class_cache.predicted_seed_for(&subject.subject, theta))
                    .or_else(|| class_cache.seed_for(&subject.subject).map(<[f64]>::to_vec))
            });
        let class_seed = class_seed.as_deref().or(seed);
        let evaluation =
            evaluate_subject_agq(&class_model, subject, policy, class_seed, grid, rule, spec)
                .map_err(|mut failure| {
                    failure.message = format!("mixture class {}: {}", class.id.0, failure.message);
                    failure
                })?;
        classes.push((class.id.clone(), weight, evaluation));
    }
    Ok(crate::combine_mixture_classes(classes))
}

/// The population objective under `approximation` (issue #252). `LaplaceContinuous` (including
/// `AdaptiveGaussHermiteContinuous { 1 }`, which resolves to it) is the existing
/// [`crate::evaluate_population_with_predicted_seed`] path byte for byte; a multi-node request
/// evaluates the adaptive grid for every subject and reports under its own objective name with the
/// full declaration. Subjects are evaluated in parallel and reduced serially in canonical subject
/// order.
pub fn evaluate_population_with_approximation(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    cache: Option<&SubjectModeCache>,
    target_theta: Option<&[f64]>,
) -> Result<PopulationEvaluation> {
    evaluate_population_with_approximation_and_mixture_cache(
        model,
        population,
        policy,
        approximation,
        cache,
        target_theta,
        None,
    )
}

/// [`evaluate_population_with_approximation`] for a `population_mixture` plan with a per-class
/// warm-start store: each class's conditional mode is searched from its own last-accepted (or
/// predicted) seed, exactly as the Laplace mixture evaluation does. The grid is evaluated inside
/// each class (the mixture marginal is `-logsumexp_k(ln w_k - AGQ_ik)`, and a weighted sum of class
/// integrals is exactly the integral of the mixture density, so quadrature belongs inside the
/// class marginals).
pub fn evaluate_population_with_approximation_and_mixture_cache(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    cache: Option<&SubjectModeCache>,
    target_theta: Option<&[f64]>,
    mixture_cache: Option<&crate::MixtureModeCache>,
) -> Result<PopulationEvaluation> {
    let laplace = matches!(approximation.kind(), ApproximationKind::Laplace);
    let mut evaluation = approximation_population_terms(
        model,
        population,
        policy,
        approximation,
        cache,
        target_theta,
        mixture_cache,
    )?;
    // The Laplace path attached its own.
    if !laplace {
        crate::objective_decomposition::attach_population_decomposition(
            model,
            population,
            &mut evaluation,
            policy.execution.reduction(),
        )?;
    }
    Ok(evaluation)
}

/// [`evaluate_population_with_approximation_and_mixture_cache`] before a non-Laplace evaluation's
/// decomposition is attached.
fn approximation_population_terms(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    cache: Option<&SubjectModeCache>,
    target_theta: Option<&[f64]>,
    mixture_cache: Option<&crate::MixtureModeCache>,
) -> Result<PopulationEvaluation> {
    /// How each subject's term is taken beside the Laplace search.
    enum SubjectRule {
        Grid {
            grid: QuadratureGrid,
            rule: std::sync::Arc<AgqRule>,
            spec: AgqSpec,
        },
        ExpectedCurvature,
    }
    const ENTRY: &str = "evaluate_population_with_approximation";
    // Issue #389: with no random effect there is nothing to integrate, and every approximation is
    // the likelihood itself, `FixedEffectsLikelihood`.
    if model.eta_dimension() == 0 {
        policy.generic_ode_solver.tolerances.validate()?;
        return crate::evaluate_population_with_predicted_seed(
            model,
            population,
            policy,
            cache,
            target_theta,
            mixture_cache,
        );
    }
    let (subject_rule, mut declaration) = match approximation.kind() {
        ApproximationKind::Laplace => {
            policy.generic_ode_solver.tolerances.validate()?;
            return crate::evaluate_population_with_predicted_seed(
                model,
                population,
                policy,
                cache,
                target_theta,
                mixture_cache,
            );
        }
        ApproximationKind::AdaptiveGaussHermite(spec) => {
            policy.generic_ode_solver.tolerances.validate()?;
            eval_counts::bump_objective();
            reject_adaptive_quadrature_scope(model, policy, ENTRY)?;
            let grid = QuadratureGrid::plan(
                spec.nodes_per_dimension,
                model.eta_dimension(),
                policy.max_quadrature_points_per_subject,
            )?;
            let rule = AgqRule::cached(spec.nodes_per_dimension)?;
            let declaration = MarginalApproximationDeclaration::for_grid(
                &grid,
                spec,
                policy.max_quadrature_points_per_subject,
            );
            (SubjectRule::Grid { grid, rule, spec }, declaration)
        }
        ApproximationKind::ExpectedCurvature => {
            policy.generic_ode_solver.tolerances.validate()?;
            eval_counts::bump_objective();
            crate::expected_curvature::reject_expected_curvature_scope(model, policy, ENTRY)?;
            (
                SubjectRule::ExpectedCurvature,
                MarginalApproximationDeclaration::for_expected_curvature(model.eta_dimension()),
            )
        }
    };
    let objective_name = declaration.objective_name.clone();
    crate::sde_kalman::refuse_without_exact_law(model, &objective_name)?;

    let resolve_seed = |subject_id: &SubjectId| -> Option<Vec<f64>> {
        if let Some(theta) = target_theta {
            if let Some(seed) = cache.and_then(|c| c.predicted_seed_for(subject_id, theta)) {
                return Some(seed);
            }
        }
        cache
            .and_then(|c| c.seed_for(subject_id))
            .map(<[f64]>::to_vec)
    };

    let mut ordered_subjects: Vec<_> = population.subjects.iter().collect();
    ordered_subjects.sort_by(|left, right| left.subject.cmp(&right.subject));
    let total_subjects = ordered_subjects.len();

    if total_subjects == 0 {
        if policy.capture_subject_failures {
            return Ok(PopulationEvaluation {
                frem: None,
                objective_name,
                status: PopulationStatus::Failed,
                objective: None,
                total_subjects: 0,
                evaluated_subjects: 0,
                failed_subjects: 0,
                subjects: Vec::new(),
                failures: Vec::new(),
                population_failure: Some("population contains zero subjects".into()),
                marginal_approximation: Some(Box::new(declaration)),
                source: None,
                objective_decomposition: None,
                latent_effects: Vec::new(),
            });
        }
        return Err(MantraError::Validation(
            "population contains zero subjects".into(),
        ));
    }

    let evaluate_all = || -> Vec<std::result::Result<SubjectEvaluation, SubjectFailure>> {
        mantra_exec::map(mantra_exec::Axis::Subject, &ordered_subjects, |subject| {
            let seed = resolve_seed(&subject.subject);
            let (grid, rule, spec) = match &subject_rule {
                SubjectRule::ExpectedCurvature => {
                    return crate::expected_curvature::evaluate_subject_expected_curvature(
                        model,
                        subject,
                        policy,
                        seed.as_deref(),
                    );
                }
                SubjectRule::Grid { grid, rule, spec } => (grid, rule, *spec),
            };
            if let Some(mixture) = &model.population_mixture {
                if model.binding.resolved_mixture_class.is_empty() {
                    return evaluate_subject_mixture_agq(
                        model,
                        mixture,
                        subject,
                        policy,
                        seed.as_deref(),
                        mixture_cache,
                        target_theta,
                        grid,
                        rule,
                        spec,
                    );
                }
            }
            evaluate_subject_agq(model, subject, policy, seed.as_deref(), grid, rule, spec)
        })
    };
    let results = crate::prepared::region(&population.subjects, policy.num_threads, evaluate_all)?;

    let mut subjects = Vec::new();
    let mut failures = Vec::new();
    let mut objective = mantra_exec::reduce::Accumulator::scalar(policy.execution.reduction());
    let mut unconverged = 0;
    for result in results {
        match result {
            Ok(evaluation) => {
                objective.add(&evaluation.laplace_nll);
                if !evaluation.converged {
                    unconverged += 1;
                }
                subjects.push(evaluation);
            }
            Err(failure) => {
                if !policy.capture_subject_failures {
                    // Canonical order: the first failing subject is the one named, independent of
                    // scheduling (every outcome was collected before this fold).
                    return Err(MantraError::Numerical(format!(
                        "subject {} failed during {:?}: {} (hint: to accept this failure and continue evaluating remaining subjects that support a stable model, rerun with --capture-failures or RuntimePolicy.capture_subject_failures = true; note: opting in does not fix the error, it accepts and reports it)",
                        failure.subject.0, failure.stage, failure.message
                    )));
                }
                failures.push(failure);
            }
        }
    }
    declaration.failed_subjects = failures.iter().map(|f| f.subject.0.clone()).collect();

    let evaluated_subjects = subjects.len();
    let failed_subjects = unconverged + failures.len();
    if evaluated_subjects == 0 {
        return Ok(PopulationEvaluation {
            frem: None,
            objective_name,
            status: PopulationStatus::Failed,
            objective: None,
            total_subjects,
            evaluated_subjects: 0,
            failed_subjects,
            subjects,
            failures,
            population_failure: Some(format!(
                "all {total_subjects} subjects in the population failed numerical evaluation"
            )),
            marginal_approximation: Some(Box::new(declaration)),
            source: None,
            objective_decomposition: None,
            latent_effects: Vec::new(),
        });
    }
    let status = if !failures.is_empty() {
        PopulationStatus::PartialSuccess
    } else if unconverged > 0 {
        PopulationStatus::Unconverged
    } else {
        PopulationStatus::Converged
    };
    Ok(PopulationEvaluation {
        frem: None,
        objective_name,
        status,
        objective: Some(objective.finish()),
        total_subjects,
        evaluated_subjects,
        failed_subjects,
        subjects,
        failures,
        population_failure: None,
        marginal_approximation: Some(Box::new(declaration)),
        source: None,
        objective_decomposition: None,
        latent_effects: Vec::new(),
    })
}
