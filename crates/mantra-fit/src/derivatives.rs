//! The joint gradient of the population objective in the fit's chart, under either gradient
//! backend, with the mode sensitivities the eta predictor seeds from.

use crate::adaptive_closure::{adaptive_closure, ClosureNeeds};
use crate::*;
use mantra_data::SegmentedPopulation;
use mantra_engine::{MixtureModeCache, SubjectModeCache};
use mantra_information::{
    population_agq_nll_observed_hessian_cached,
    population_laplace_nll_implicit_adjoint_gradient_cached_shared,
    population_laplace_nll_implicit_function_theorem_closure_subject_level_cached,
    population_mixture_laplace_nll_implicit_adjoint_gradient_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached,
    SubjectSensitivityMap,
};
use mantra_model::{
    ExecutableModelPlan, GenericOdeSolverMethod, LaplaceGradientBackend, LogDetHessianModel,
    MarginalApproximation, RuntimePolicy,
};
use mantra_types::{MantraError, OdeGradientRealization, Result, SemanticId, SubjectId};

pub(crate) fn evaluate_cached_closure(
    candidate: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
) -> Result<(
    mantra_information::PopulationGradientDecomposition,
    mantra_information::SubjectLevelInformation,
)> {
    let flat = base.to_vec();
    let approximation = approximation.resolve();
    if let Some((grad, hess)) = cached_closure(&flat, approximation) {
        return Ok((grad, hess));
    }
    let (gradient, hessian) = if let Some(rule) =
        crate::adaptive_closure::NonLaplace::of(approximation)
    {
        // The gradient and observed Hessian of the declared objective itself (adaptive
        // Gauss-Hermite, issue #252; expected-curvature Laplace, issue #222), named as such in
        // their own `kind`, never as the Laplace operators.
        let agq = match rule {
            crate::adaptive_closure::NonLaplace::Grid(nodes) => {
                population_agq_nll_observed_hessian_cached(
                    candidate, population, policy, nodes, cache,
                )?
            }
            crate::adaptive_closure::NonLaplace::ExpectedCurvature => {
                mantra_information::expected_curvature_closure::population_expected_curvature_nll_closure_cached(
                    candidate, population, policy, cache, true,
                )?
            }
        };
        record_unconverged_closure_subjects(&agq.unconverged_subjects);
        record_failed_closure_subjects(&agq.failed_subjects);
        let hessian = agq.hessian.ok_or_else(|| {
            MantraError::Numerical(format!(
                "the {} closure returned no Hessian",
                approximation.objective_name()
            ))
        })?;
        (agq.gradient, hessian)
    } else {
        let (gradient, hessian, _sensitivities, unconverged_subjects, damped_subjects) =
            population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
                candidate, population, policy, cache,
            )?;
        record_unconverged_closure_subjects(&unconverged_subjects);
        record_damped_closure_subjects(&damped_subjects);
        record_failed_closure_subjects(&hessian.failed_subjects);
        (gradient, hessian)
    };
    CLOSURE_CACHE.with(|c| {
        *c.borrow_mut() = Some((flat, approximation, gradient.clone(), hessian.clone()));
    });
    Ok((gradient, hessian))
}

/// Runs `closure` with `CLOSURE_CACHE` empty and puts back what it held. The cache is keyed by the
/// point and not by the population, so a closure of another population at a fit's own point (issue
/// #401's survival to entry) must neither read it nor leave anything in it.
pub(crate) fn outside_closure_cache<T>(closure: impl FnOnce() -> T) -> T {
    let held = CLOSURE_CACHE.with(|c| c.borrow_mut().take());
    let result = closure();
    CLOSURE_CACHE.with(|c| *c.borrow_mut() = held);
    result
}

/// The closure `CLOSURE_CACHE` holds at `flat` under `approximation`, if it holds that point.
pub(crate) fn cached_closure(
    flat: &[f64],
    approximation: MarginalApproximation,
) -> Option<(
    mantra_information::PopulationGradientDecomposition,
    mantra_information::SubjectLevelInformation,
)> {
    CLOSURE_CACHE.with(|c| {
        if let Some((cached_coords, cached_approximation, grad, hess)) = &*c.borrow() {
            if cached_coords.as_slice() == flat && *cached_approximation == approximation {
                return Some((grad.clone(), hess.clone()));
            }
        }
        None
    })
}

/// What a gradient's caller reads at the same point after it (issue #425).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GradientUse {
    /// The gradient alone: no closure curvature is read at this point (`bfgs`, `lbfgs`,
    /// `euclidean`, `fisher`, `rbfgs`, whose metrics, where they have one, are expected
    /// information).
    Alone,
    /// The closure's Hessian is read at the same point next (natural gradient's diagonal
    /// curvature), so the gradient comes from the one closure that also gives it.
    BesideCurvature,
}

/// Whether a third- and a fourth-order pass of `candidate` take the same steps, so share every
/// slot both compute (issues #425, #435). A plan that is not numerically integrated takes no
/// error-controlled step. On the integrator, the default third/fourth-order method (`bdf`) steps
/// on a norm over the whole augmented state, derivative slots included, so a jet of another
/// width takes other steps and its gradient moves at the solver's tolerance (`4.6e-9` relative on
/// the Michaelis-Menten `generic_ode` fixture). `rodas4_jet`, `tsit45_jet` (issue #434) and
/// `vern7_jet` (issue #437) step on
/// the primal alone (`rodas4_jet_stages`, `tsit45_jet`'s error norm), which both jets compute by the
/// same arithmetic. A gradient-only
/// optimizer reaches this on an integrated plan only with the full closure declared: `Auto` gives
/// it the implicit adjoint there (`crate::dispatch::resolve_gradient_backend`).
fn steps_independent_of_jet_width(candidate: &ExecutableModelPlan, policy: &RuntimePolicy) -> bool {
    let solver = &policy.generic_ode_solver;
    !candidate.is_numerically_integrated(solver.backend)
        || matches!(
            solver.higher_order,
            GenericOdeSolverMethod::Rodas4Jet
                | GenericOdeSolverMethod::Tsit45Jet
                | GenericOdeSolverMethod::Vern7Jet
        )
}

/// The `LaplaceContinuous` closure's gradient at `base` for a caller that reads `use_` (issue
/// #425). Where the gradient is read alone, the pass's steps do not depend on its jet's width
/// ([`steps_independent_of_jet_width`]) and the policy asks for the exact log-determinant
/// curvature, the closure is taken without that curvature: the third-order, gradient-graded jet
/// in place of the fourth-order one. Its gradient is the exact closure's bit for bit there
/// (`gradient_alone_is_the_closure_gradient_to_the_bit`), because the gradient reads only slots
/// both jets compute by the same arithmetic. The narrower closure's Hessian is not the exact one,
/// so it never enters `CLOSURE_CACHE`, where a curvature reader at the same point would find it;
/// a point the cache holds is read from it.
fn laplace_closure_gradient(
    candidate: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
    use_: GradientUse,
) -> Result<mantra_information::PopulationGradientDecomposition> {
    let alone = use_ == GradientUse::Alone
        && policy.logdet_hessian == LogDetHessianModel::Exact
        && steps_independent_of_jet_width(candidate, policy);
    if alone {
        let approximation = MarginalApproximation::LaplaceContinuous.resolve();
        if let Some((gradient, _)) = cached_closure(&base.to_vec(), approximation) {
            return Ok(gradient);
        }
        let narrow = RuntimePolicy {
            logdet_hessian: LogDetHessianModel::Excluded,
            ..policy.clone()
        };
        let (gradient, hessian, _sensitivities, unconverged_subjects, damped_subjects) =
            population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
                candidate, population, &narrow, cache,
            )?;
        record_unconverged_closure_subjects(&unconverged_subjects);
        record_damped_closure_subjects(&damped_subjects);
        record_failed_closure_subjects(&hessian.failed_subjects);
        return Ok(gradient);
    }
    let (gradient, _) = evaluate_cached_closure(
        candidate,
        population,
        policy,
        MarginalApproximation::LaplaceContinuous,
        base,
        cache,
    )?;
    Ok(gradient)
}

/// Exact gradient of the population `laplace_nll` objective, split into `JointCoordinates`'s three
/// blocks, via a *single* `population_laplace_nll_implicit_function_theorem_closure` call (issue
/// #27) — the exact closed-form replacement for this function's former finite-difference body
/// (which separately central-differenced each block). `base` is applied to `model` first since the
/// closure evaluates at a single point, not perturbations of it.
///
/// `cache`, when present, warm-starts each subject's conditional-mode search on a
/// `CLOSURE_CACHE` miss (issue #118), instead of it restarting from zero. `mixture_cache`, when the
/// plan is a `population_mixture` plan, gives each class's own conditional-mode search the same
/// cross-outer-iteration warm start under `FullImplicitClosure` (issue #175 — previously always
/// cold-started every class on every call, even outside the `eta_predictor` extension this
/// threading was added for); unused under `ImplicitAdjoint`, which never accepts a cache at all.
pub(crate) fn full_gradient(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<JointCoordinates> {
    full_gradient_sharing_jets(
        model,
        population,
        policy,
        approximation,
        base,
        cache,
        mixture_cache,
        None,
        GradientUse::BesideCurvature,
    )
}

/// [`full_gradient`] for a caller that reads `use_` at the same point next (issue #425,
/// [`GradientUse`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn full_gradient_for(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
    use_: GradientUse,
) -> Result<JointCoordinates> {
    full_gradient_sharing_jets(
        model,
        population,
        policy,
        approximation,
        base,
        cache,
        mixture_cache,
        None,
        use_,
    )
}

/// [`full_gradient`] whose `ImplicitAdjoint` (non-mixture) branch shares each subject's
/// third-order jet through `jets` with a Hessian-vector operator built at the same point
/// (issue #254). `jets` must be scoped to the point `base` describes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn full_gradient_sharing_jets(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
    jets: Option<&mantra_information::ThirdOrderJetMemo>,
    use_: GradientUse,
) -> Result<JointCoordinates> {
    mantra_engine::eval_counts::bump_gradient();
    let candidate = apply_coordinates(model, base)?;
    if let Some(nodes) = crate::adaptive_closure::NonLaplace::of(approximation) {
        // Issue #252: the gradient of the adaptive Gauss-Hermite objective itself (class-marginalized
        // for a mixture), so the line search compares AGQ values against an AGQ gradient. Never a
        // Laplace gradient.
        let closure = adaptive_closure(
            &candidate,
            population,
            policy,
            nodes,
            cache,
            mixture_cache,
            ClosureNeeds {
                weight_coordinates: base.weights().len(),
                ..ClosureNeeds::default()
            },
        )?;
        return base.with_theta_order_blocks(&closure.theta_gradient, closure.weight_gradient());
    }
    // Issue #175: `Bfgs`/`Lbfgs` (via `run_quasi_newton`) also support `ImplicitAdjoint` for a
    // `population_mixture` plan now (gradient-only, via `population_mixture_laplace_nll_implicit_adjoint_gradient_cached`
    // — no Hessian, since this backend never forms one); `Rtr`'s own guard still restricts it to
    // `FullImplicitClosure` (needs a mixture-aware Hessian-vector operator this backend doesn't
    // have yet). Unlike `rtr::full_gradient_and_hessian`, no `coord_to_closure` permutation is
    // needed here: this function's own final field slicing already reads `theta` in the closure's
    // native `[fixed; residual; omega; pi]` order (matching the non-mixture branch below), rather
    // than the dense-Hessian-matrix order Rtr's trust-region metric requires.
    let (theta, weight): (Vec<f64>, Option<Vec<f64>>) = if candidate.population_mixture.is_some() {
        match policy.laplace_gradient_backend {
            LaplaceGradientBackend::Auto | LaplaceGradientBackend::FullImplicitClosure => {
                let closure =
                    population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                        &candidate,
                        population,
                        policy,
                        mixture_cache,
                    )?;
                record_unconverged_closure_subjects(&closure.unconverged_subjects);
                record_damped_closure_subjects(&closure.damped_subjects);
                record_failed_closure_subjects(&closure.hessian.failed_subjects);
                (
                    closure.gradient.gradient.values,
                    closure.weight.map(|w| w.gradient),
                )
            }
            LaplaceGradientBackend::ImplicitAdjoint => {
                let adjoint = population_mixture_laplace_nll_implicit_adjoint_gradient_cached(
                    &candidate, population, policy,
                )?;
                record_unconverged_closure_subjects(&adjoint.unconverged_subjects);
                record_damped_closure_subjects(&adjoint.damped_subjects);
                (
                    adjoint.gradient.gradient.values,
                    adjoint.weight.map(|w| w.gradient),
                )
            }
        }
    } else if policy.execution.ode_gradient == OdeGradientRealization::ContractedAdjoint {
        // The declared contracted adjoint (issue #455): the implicit adjoint's assembly over one
        // forward solve and one backward sweep per subject.
        let adjoint =
            mantra_information::population_laplace_nll_implicit_adjoint_gradient_contracted(
                &candidate, population, policy, cache,
            )?
            .gradient;
        record_unconverged_closure_subjects(&adjoint.unconverged_subjects);
        record_damped_closure_subjects(&adjoint.damped_subjects);
        record_failed_closure_subjects(&adjoint.failed_subjects);
        (adjoint.gradient.gradient.values, None)
    } else if policy.execution.ode_gradient == OdeGradientRealization::CheckpointedAdjoint {
        // The declared checkpointed adjoint (issue #329, slice 5): a plan with no random effect,
        // its records differentiated by one backward solve per subject (`dispatch` refused every
        // other plan and optimizer before the fit began).
        let adjoint =
            mantra_information::checkpointed_adjoint::population_checkpointed_adjoint_gradient(
                &candidate, population, policy,
            )?;
        record_failed_closure_subjects(&adjoint.failed_subjects);
        (adjoint.values, None)
    } else {
        let theta = match policy.laplace_gradient_backend {
            LaplaceGradientBackend::Auto | LaplaceGradientBackend::FullImplicitClosure => {
                laplace_closure_gradient(&candidate, population, policy, base, cache, use_)?
                    .gradient
                    .values
            }
            LaplaceGradientBackend::ImplicitAdjoint => {
                // A plan with networks takes the weights' block from the network itself where its
                // every call is evaluated once per subject (issue #103): the same gradient, at a
                // cost linear in the weights. A call inside the dynamics has no such reduction; it
                // takes the forward jet without its theta-by-theta block, with each call fused,
                // also linear in the weights (`network_forward`).
                let adjoint = if !candidate.has_network_weights() {
                    population_laplace_nll_implicit_adjoint_gradient_cached_shared(
                        &candidate, population, policy, cache, jets,
                    )?
                } else {
                    match mantra_information::population_laplace_nll_implicit_adjoint_gradient_network_reverse(
                        &candidate, population, policy, cache,
                    )? {
                        Ok(adjoint) => adjoint,
                        Err(_) => mantra_information::population_laplace_nll_implicit_adjoint_gradient_network_forward(
                            &candidate, population, policy, cache,
                        )?,
                    }
                };
                record_unconverged_closure_subjects(&adjoint.unconverged_subjects);
                record_damped_closure_subjects(&adjoint.damped_subjects);
                record_failed_closure_subjects(&adjoint.failed_subjects);
                adjoint.gradient.gradient.values
            }
        };
        (theta, None)
    };
    if !base.weights().is_empty() && weight.is_none() {
        return Err(MantraError::Numerical(
            "full_gradient: JointCoordinates carries mixture weight coordinates but the closure \
returned no weight block (issue #175)"
                .into(),
        ));
    }
    // This closure family (`population_laplace_nll_implicit_*`) never produces a group-bearing
    // `theta` -- `fit_with_optimizer` rejects a group-bearing plan before any optimizer using
    // `full_gradient` is ever reached, so `base`'s group block is always empty here.
    base.with_theta_order_blocks(&theta, weight.unwrap_or_default())
}

/// Same as [`full_gradient`], but also returns each subject's `d(eta_hat)/d(theta)` mode
/// sensitivity from the *same* closure evaluation (issue #138's predictor-corrector) — no second
/// solve. Requires `policy.laplace_gradient_backend == FullImplicitClosure` (enforced by
/// [`validate_eta_predictor_policy`] before any optimizer entry point calls this); the
/// `ImplicitAdjoint` backend never forms this sensitivity by design. Also refreshes
/// `CLOSURE_CACHE` with this call's `(gradient, hessian)` result, exactly as
/// `evaluate_cached_closure` would, so a same-iteration `omega_and_residual_diagonal_curvature`/
/// `block_diagonal_curvature` call at the identical coordinate still hits the memo instead of
/// redoing the third/fourth-order tensor assembly (see `CLOSURE_CACHE`'s doc comment).
///
/// Issue #175: for a `population_mixture` plan, returns [`SensitivityRecord::Mixture`] instead —
/// each class's own `d(eta_hat)/d(theta)` from
/// [`mantra_information::population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached`],
/// mirroring `rtr::full_gradient_and_hessian_with_sensitivities`'s identical mixture branch (the
/// two exist separately only because this crate's dense-Hessian-matrix order needs
/// `coord_to_closure`'s permutation and RTR's own file does, while this function returns no
/// Hessian at all). `MixtureWeights::Fit`'s weight block has no `d(eta_hat)/d(theta)` sensitivity
/// of its own (a class's own conditional mode is independent of the mixture weight by the
/// envelope theorem — `mixture_information.rs`'s own doc comment); it is carried through exactly
/// like `full_gradient`'s own `weight` handling, appended as `JointCoordinates.weights`, with no
/// sensitivity recorded for it (`record_sensitivity` already strips exactly this many trailing
/// coordinates before recording into `mixture_cache`).
pub(crate) fn full_gradient_with_sensitivities(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<(JointCoordinates, SensitivityRecord)> {
    let candidate = apply_coordinates(model, base)?;

    if let Some(nodes) = crate::adaptive_closure::NonLaplace::of(approximation) {
        // Issue #252: the same exact mode sensitivity `d eta_hat / d theta` (the adaptive grid is
        // centred at the Laplace mode), from the adaptive closure's own evaluation.
        let closure = adaptive_closure(
            &candidate,
            population,
            policy,
            nodes,
            cache,
            mixture_cache,
            ClosureNeeds {
                sensitivities: true,
                weight_coordinates: base.weights().len(),
                ..ClosureNeeds::default()
            },
        )?;
        let blocks =
            base.with_theta_order_blocks(&closure.theta_gradient, closure.weight_gradient())?;
        let record = closure.sensitivities.ok_or_else(|| {
            MantraError::Numerical("the adaptive closure returned no sensitivities".into())
        })?;
        return Ok((blocks, record));
    }

    if candidate.population_mixture.is_some() {
        let (closure, sensitivities, eta_hat) =
            population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
                &candidate, population, policy, mixture_cache,
            )?;
        record_unconverged_closure_subjects(&closure.unconverged_subjects);
        record_damped_closure_subjects(&closure.damped_subjects);
        record_failed_closure_subjects(&closure.hessian.failed_subjects);
        if !base.weights().is_empty() && closure.weight.is_none() {
            return Err(MantraError::Numerical(
                "full_gradient_with_sensitivities: JointCoordinates carries mixture weight \
coordinates but the closure returned no weight block (issue #175)"
                    .into(),
            ));
        }
        let weight = closure.weight.map(|w| w.gradient);
        let theta = closure.gradient.gradient.values;
        return Ok((
            base.with_theta_order_blocks(&theta, weight.unwrap_or_default())?,
            SensitivityRecord::Mixture {
                sensitivities,
                eta_hat,
            },
        ));
    }

    let flat = base.to_vec();
    let (
        gradient_decomposition,
        hessian_decomposition,
        sensitivities,
        unconverged_subjects,
        damped_subjects,
    ) = population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
        &candidate, population, policy, cache,
    )?;
    record_unconverged_closure_subjects(&unconverged_subjects);
    record_damped_closure_subjects(&damped_subjects);
    record_failed_closure_subjects(&hessian_decomposition.failed_subjects);
    CLOSURE_CACHE.with(|c| {
        *c.borrow_mut() = Some((
            flat,
            MarginalApproximation::LaplaceContinuous,
            gradient_decomposition.clone(),
            hessian_decomposition.clone(),
        ));
    });
    let theta = gradient_decomposition.gradient.values;
    Ok((
        // Issue #175: unreachable with a nonempty weights block — the eta-predictor path is
        // explicitly rejected for a population_mixture plan (fit_rtr's own guard).
        base.with_theta_order_blocks(&theta, Vec::new())?,
        SensitivityRecord::Single(sensitivities),
    ))
}

/// Either the non-mixture per-subject `d(eta_hat)/d(theta)` sensitivity map, or (issue #175) its
/// per-class analogue for a `population_mixture` plan — returned by
/// [`full_gradient_with_sensitivities`]/`rtr::full_gradient_and_hessian_with_sensitivities` for
/// every predictor-wired optimizer's accept-commit points to record into the right cache.
pub(crate) enum SensitivityRecord {
    Single(SubjectSensitivityMap),
    Mixture {
        sensitivities: std::collections::BTreeMap<SemanticId, SubjectSensitivityMap>,
        eta_hat:
            std::collections::BTreeMap<SemanticId, std::collections::BTreeMap<SubjectId, Vec<f64>>>,
    },
}

/// Records a [`SensitivityRecord`] into the right cache(s) at an accept-commit point — the mixture
/// analogue of `cache.record_predictor_state(theta_base, sensitivities)` also updates each class's
/// own accepted `eta_hat` first, since (unlike the non-mixture path, which gets `eta_hat` from
/// `cache.record_from_population(&current_eval)` on the trial-evaluation's own reporting path) the
/// per-class `eta_hat` is only available from this same sensitivities closure call.
///
/// `weight_len` (issue #175, `MixtureWeights::Fit` + `eta_predictor`): `theta_base` is
/// `coordinates.to_theta_order_vec()`, which appends the mixture weight simplex block after
/// `[fixed; residual; omega]` whenever the plan fits its weights (`JointCoordinates::to_theta_order_vec`).
/// Each class's own recorded sensitivity has no weight column — a class's conditional mode is
/// independent of the mixture weight by the envelope theorem (`mixture_information.rs`'s own doc
/// comment) — so the `Mixture` branch strips exactly `weight_len` trailing coordinates from
/// `theta_base` before recording, keeping `SubjectModeCache::try_predict`'s own `target_theta.len()
/// == theta_base.len()` check meaningful rather than accidentally satisfied by two mismatched
/// lengths that happen to agree. Callers pass `coordinates.weights.len()` (always `0` outside a
/// `MixtureWeights::Fit` plan, so this is a no-op everywhere else); the `Single` branch never has
/// weight coordinates to strip regardless of what's passed.
pub(crate) fn record_sensitivity(
    record: SensitivityRecord,
    theta_base: Vec<f64>,
    weight_len: usize,
    cache: &mut SubjectModeCache,
    mixture_cache: &mut MixtureModeCache,
) {
    match record {
        SensitivityRecord::Single(sensitivities) => {
            cache.record_predictor_state(theta_base, sensitivities);
        }
        SensitivityRecord::Mixture {
            sensitivities,
            eta_hat,
        } => {
            for (class_id, class_eta_hat) in eta_hat {
                let class_cache = mixture_cache.class_mut(&class_id);
                for (subject, eta) in class_eta_hat {
                    class_cache.record(subject, eta);
                }
            }
            let theta_base_for_classes = &theta_base[..theta_base.len() - weight_len];
            for (class_id, class_sensitivities) in sensitivities {
                mixture_cache
                    .class_mut(&class_id)
                    .record_predictor_state(theta_base_for_classes.to_vec(), class_sensitivities);
            }
        }
    }
}
