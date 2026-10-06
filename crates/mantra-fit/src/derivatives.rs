//! The joint gradient of the population objective in the fit's chart, under either gradient
//! backend, with the mode sensitivities the eta predictor seeds from.

use crate::*;
use mantra_data::SegmentedPopulation;
use mantra_engine::{MixtureModeCache, SubjectModeCache};
use mantra_information::{
    population_agq_nll_gradient_cached, population_agq_nll_observed_hessian_cached,
    population_laplace_nll_implicit_adjoint_gradient_cached_shared,
    population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged,
    population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached,
    population_mixture_agq_nll_closure_cached,
    population_mixture_agq_nll_closure_with_sensitivities_cached,
    population_mixture_laplace_nll_implicit_adjoint_gradient_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached,
    SubjectSensitivityMap,
};
use mantra_model::{
    ExecutableModelPlan, LaplaceGradientBackend, MarginalApproximation, RuntimePolicy,
};
use mantra_types::{MantraError, Result, SemanticId, SubjectId};

pub(crate) fn evaluate_cached_closure(
    candidate: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    base: &JointCoordinates,
    cache: Option<&SubjectModeCache>,
) -> Result<(
    mantra_information::PopulationGradientDecomposition,
    mantra_information::InformationDecomposition,
)> {
    let flat = base.to_vec();
    let approximation = approximation.resolve();
    let cached = CLOSURE_CACHE.with(|c| {
        if let Some((cached_coords, cached_approximation, grad, hess)) = &*c.borrow() {
            if cached_coords == &flat && *cached_approximation == approximation {
                return Some((grad.clone(), hess.clone()));
            }
        }
        None
    });
    if let Some((grad, hess)) = cached {
        return Ok((grad, hess));
    }
    let (gradient, hessian) = if let Some(nodes) = approximation.quadrature_nodes() {
        // The adaptive Gauss-Hermite gradient and observed Hessian of the same finite-`n` objective
        // (issue #252); named as such in their own `kind`, never as the Laplace operators.
        let agq = population_agq_nll_observed_hessian_cached(
            candidate, population, policy, nodes, cache,
        )?;
        record_unconverged_closure_subjects(&agq.unconverged_subjects);
        record_failed_closure_subjects(&agq.failed_subjects);
        let hessian = agq.hessian.ok_or_else(|| {
            MantraError::Numerical("the adaptive Gauss-Hermite closure returned no Hessian".into())
        })?;
        (agq.gradient, hessian)
    } else {
        let (gradient, hessian, unconverged_subjects, damped_subjects) =
            population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged(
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
) -> Result<JointCoordinates> {
    mantra_engine::eval_counts::bump_gradient();
    let candidate = apply_coordinates(model, base)?;
    if let Some(nodes) = approximation.quadrature_nodes() {
        // Issue #252: the gradient of the adaptive Gauss-Hermite objective itself, so the line
        // search compares AGQ values against an AGQ gradient. Never a Laplace gradient.
        if candidate.population_mixture.is_some() {
            // The class-marginalized adaptive objective, fitted weight block included.
            let closure = population_mixture_agq_nll_closure_cached(
                &candidate,
                population,
                policy,
                nodes,
                mixture_cache,
            )?;
            record_unconverged_closure_subjects(&closure.unconverged_subjects);
            record_failed_closure_subjects(&closure.hessian.failed_subjects);
            if !base.weights().is_empty() && closure.weight.is_none() {
                return Err(MantraError::Numerical(
                    "full_gradient: JointCoordinates carries mixture weight coordinates but the \
adaptive closure returned no weight block (issue #252)"
                        .into(),
                ));
            }
            let weight = closure.weight.map(|w| w.gradient).unwrap_or_default();
            return base.with_theta_order_blocks(&closure.gradient.gradient.values, weight);
        }
        let agq = population_agq_nll_gradient_cached(&candidate, population, policy, nodes, cache)?;
        record_unconverged_closure_subjects(&agq.unconverged_subjects);
        record_failed_closure_subjects(&agq.failed_subjects);
        return base.with_theta_order_blocks(&agq.gradient.gradient.values, Vec::new());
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
    } else {
        let theta = match policy.laplace_gradient_backend {
            LaplaceGradientBackend::Auto | LaplaceGradientBackend::FullImplicitClosure => {
                let (gradient_decomposition, _) = evaluate_cached_closure(
                    &candidate,
                    population,
                    policy,
                    MarginalApproximation::LaplaceContinuous,
                    base,
                    cache,
                )?;
                gradient_decomposition.gradient.values
            }
            LaplaceGradientBackend::ImplicitAdjoint => {
                let adjoint = population_laplace_nll_implicit_adjoint_gradient_cached_shared(
                    &candidate, population, policy, cache, jets,
                )?;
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

    if let Some(nodes) = approximation.quadrature_nodes() {
        // Issue #252: the same exact mode sensitivity `d eta_hat / d theta` (the adaptive grid is
        // centred at the Laplace mode), from the AGQ gradient's own closure evaluation.
        if candidate.population_mixture.is_some() {
            let (closure, sensitivities, eta_hat) =
                population_mixture_agq_nll_closure_with_sensitivities_cached(
                    &candidate,
                    population,
                    policy,
                    nodes,
                    mixture_cache,
                )?;
            record_unconverged_closure_subjects(&closure.unconverged_subjects);
            record_failed_closure_subjects(&closure.hessian.failed_subjects);
            if !base.weights().is_empty() && closure.weight.is_none() {
                return Err(MantraError::Numerical(
                    "full_gradient_with_sensitivities: JointCoordinates carries mixture weight \
coordinates but the adaptive closure returned no weight block (issue #252)"
                        .into(),
                ));
            }
            let weight = closure.weight.map(|w| w.gradient).unwrap_or_default();
            return Ok((
                base.with_theta_order_blocks(&closure.gradient.gradient.values, weight)?,
                SensitivityRecord::Mixture {
                    sensitivities,
                    eta_hat,
                },
            ));
        }
        let agq = population_agq_nll_gradient_cached(&candidate, population, policy, nodes, cache)?;
        record_unconverged_closure_subjects(&agq.unconverged_subjects);
        record_failed_closure_subjects(&agq.failed_subjects);
        return Ok((
            base.with_theta_order_blocks(&agq.gradient.gradient.values, Vec::new())?,
            SensitivityRecord::Single(agq.sensitivities),
        ));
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
    ) = population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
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
