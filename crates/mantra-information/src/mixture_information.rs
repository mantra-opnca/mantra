//! Class-marginalized population Laplace NLL gradient/Hessian for a `population_mixture`-bearing
//! plan (issue #175).
//!
//! Each mixture class, once bound via `mantra_engine::bind_mixture_class`, is an ordinary
//! non-mixture plan (only `resolved_mixture_class`/that class's own `random_effect_covariance_overrides`
//! differ), so its own Laplace NLL gradient/Hessian w.r.t. shared `theta = [fixed_log; residual_log;
//! omega_log_cholesky]` is already exactly produced by
//! [`subject_laplace_implicit_function_theorem_closure_with_precomputed_cached`] — no new structural
//! derivative code is needed here, only a closed-form combination across the K already-
//! differentiated per-class closures (the standard finite-mixture score/Hessian identity, the same
//! algebra behind Louis' identity for EM). Per subject `i`, with `nll_ik(theta)` the class-`k`
//! Laplace NLL, `g_ik`/`H_ik` its gradient/Hessian, `w_k` the class weight (`Fixed` or `Fit`, see
//! below), and posterior `P_ik = w_k * exp(-nll_ik) / S_i` (`S_i = sum_k w_k * exp(-nll_ik)`,
//! matching `mantra_engine::evaluate_subject_seeded_mixture`'s own posterior exactly):
//!
//! - gradient: `sum_k P_ik * g_ik` (a posterior-weighted average of per-class gradients).
//! - Hessian: `sum_k P_ik * H_ik - sum_k P_ik * (g_ik - g_bar)(g_ik - g_bar)^T`, `g_bar = sum_k
//!   P_ik * g_ik` — expected per-class curvature *minus* the between-class score covariance
//!   (Louis' missing-information identity: observed information = expected-complete information
//!   minus missing information; the minus sign carries through unchanged working in NLL rather
//!   than log-likelihood, since both the complete-data Hessian and the covariance term keep the
//!   same overall sign under negation). Derived directly from `d/d(theta_b)[sum_k P_ik * g_ik]`
//!   via the quotient rule on `P_ik = w_k*exp(-nll_ik)/S_i` and FD-validated in this module's own
//!   tests — an earlier version of this module had the sign backwards (`+` instead of `-`), which
//!   passed a sparse gradient-only check but failed the Hessian FD oracle at every theta
//!   coordinate whose random effect's typical value actually differs by class.
//!
//! `MixtureWeights::Fit` additionally differentiates the weights themselves, in *natural*
//! (unconstrained pre-chart) `w_k` coordinates, by the same quotient-rule derivation:
//! `d(marginal_nll)/d(w_k) = -P_ik/w_k`, `d²/d(w_k)d(w_l) = (P_ik/w_k)*(P_il/w_l)` (every `k, l`
//! pair, including `k = l`, since `nll_ik` never depends on any weight), and `d²/d(w_k)d(theta_c)
//! = (P_ik/w_k)*(g_ik[c] - g_bar[c])`. `subject_mixture_closure` always computes these three (they
//! reuse quantities already in hand — negligible extra cost); the population aggregator below only
//! chains them through `mantra_manifolds::ProbabilitySimplexPoint`'s additive-log-ratio chart
//! (`coordinate_jacobian`/`second_coordinate_derivatives`, by the ordinary multivariable chain
//! rule) and exposes the resulting `K - 1`-dimensional block when `mixture.weights` is `Fit`. The
//! chart Jacobian/Hessian tensor is the *same* simplex point for every subject (weights are a
//! population-level quantity, not per-subject), so it is built once, outside the per-subject loop.
//!
//! Each class's per-subject conditional-mode search is run twice: once via
//! `evaluate_subject_detailed_seeded` to get `nll_ik` (needed for the posterior weight, which the
//! gradient/Hessian closure below does not itself return), and once — warm-started from the first
//! call's `eta_hat`, so it converges immediately — via the exact closure to get `g_ik`/`H_ik`.
//! Like `evaluate_subject_seeded_mixture`, this has no partial-subject-failure capture support
//! (`RuntimePolicy.capture_subject_failures` is not consulted): any class evaluation failure for
//! any subject fails the whole population closure.
use mantra_types::math;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    bind_mixture_class, evaluate_subject_detailed_seeded, MixtureModeCache, SubjectModeCache,
};
use mantra_exec::reduce::Accumulator;
#[cfg(test)]
use mantra_manifolds::CovarianceChart;
use mantra_model::{
    AgqRule, AgqSpec, ExecutableModelPlan, GridFactor, MixtureWeights, PopulationMixture,
    QuadratureGrid, RuntimePolicy,
};
use mantra_types::{MantraError, ReductionOrder, Result, SemanticId, SubjectId};

use crate::agq_closure::subject_agq_closure_cached;
use crate::population_conditional_nll_closure::{
    subject_laplace_implicit_adjoint_gradient_with_precomputed_cached,
    subject_laplace_implicit_function_theorem_closure_with_precomputed_cached,
    theta_parameter_names, OmegaPrecomputedDerivatives, PopulationGradientDecomposition,
    PopulationGradientKind, PopulationGradientVector, SubjectGradientContribution,
    SubjectSensitivityMap,
};
use crate::{
    factorization_status, observation_model_label, zero_matrix, InformationDecomposition,
    InformationKind, InformationMatrix, SubjectInformationContribution,
};

/// The grid and rule of the adaptive Gauss-Hermite objective when each class term is integrated
/// on one (issue #252); `None` is the one-node Laplace class term.
type Marginal<'a> = Option<(&'a QuadratureGrid, &'a AgqRule, GridFactor)>;

pub(crate) fn logsumexp(terms: &[f64]) -> f64 {
    let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    max + math::ln(terms.iter().map(|term| math::exp(term - max)).sum::<f64>())
}

/// The closure-order `theta` range (`[fixed; residual; omega_log_cholesky; ...]`) of the plan's
/// base Omega coordinates when `class` declares a covariance override for the plan's subject-level
/// random-effect block, else `None` (issue #260).
///
/// `bind_mixture_class` replaces the subject Omega with the override before any class is
/// evaluated, so the marginal objective's dependence on the plan's own Omega comes only through
/// classes *without* an override. A per-class closure is nevertheless differentiated with respect
/// to the Omega *of the bound plan* — the override matrix — and those derivatives, summed into the
/// shared base-Omega `theta` slots, are derivatives of an objective that does not exist (they
/// disagree in sign and size with a finite difference of the true objective). Every consumer of a
/// per-class closure must therefore drop an overridden class's Omega-segment derivatives, which are
/// exactly zero, before combining classes.
pub fn mixture_class_omega_override_segment(
    model: &ExecutableModelPlan,
    class: &mantra_model::MixtureClass,
) -> Option<std::ops::Range<usize>> {
    let block = model
        .model
        .random_effects
        .iter()
        .find(|block| block.level.is_subject())?;
    class.random_effect_covariance_overrides.get(&block.id)?;
    let start =
        model.free_fixed_coordinate_labels().len() + model.free_residual_coordinate_labels().len();
    Some(start..start + model.omega_coordinate_dimension())
}

/// Zeroes `segment` of a `theta`-indexed vector (a gradient).
pub fn mask_theta_vector(vector: &mut [f64], segment: &std::ops::Range<usize>) {
    for value in &mut vector[segment.clone()] {
        *value = 0.0;
    }
}

/// Zeroes `segment`'s rows and columns of a `theta x theta` matrix (a Hessian).
pub fn mask_theta_square(matrix: &mut [Vec<f64>], segment: &std::ops::Range<usize>) {
    for (row_index, row) in matrix.iter_mut().enumerate() {
        if segment.contains(&row_index) {
            row.iter_mut().for_each(|value| *value = 0.0);
        } else {
            for value in &mut row[segment.clone()] {
                *value = 0.0;
            }
        }
    }
}

/// Zeroes `segment`'s rows of a `theta x q` matrix (a theta-eta cross block).
pub fn mask_theta_rows(matrix: &mut [Vec<f64>], segment: &std::ops::Range<usize>) {
    for row in &mut matrix[segment.clone()] {
        row.iter_mut().for_each(|value| *value = 0.0);
    }
}

/// Zeroes `segment`'s columns of a `q x theta` matrix (`d(eta_hat)/d(theta)`).
pub fn mask_theta_columns(matrix: &mut [Vec<f64>], segment: &std::ops::Range<usize>) {
    for row in matrix {
        for value in &mut row[segment.clone()] {
            *value = 0.0;
        }
    }
}

struct SubjectMixtureClosure {
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    /// This subject's per-class additive share of `hessian` (issue #260), `K` matrices:
    /// `P_ik * (H_ik - (g_ik - g_bar)(g_ik - g_bar)^T)`. They sum to `hessian` exactly — the
    /// Louis missing-information term is itself a sum over classes, so it is allocated to the
    /// class whose gradient deviates.
    class_hessians: Vec<Vec<Vec<f64>>>,
    /// `P_ik`, `K`-length: this subject's posterior class responsibilities.
    posterior: Vec<f64>,
    converged: bool,
    damping: f64,
    /// This subject's own contribution to `d(marginal_nll)/d(w_k)` in *natural* (unconstrained,
    /// pre-simplex-chart) weight coordinates: `-P_ik/w_k` (this module's own doc comment). Always
    /// computed (cheap — pure re-use of `posterior`/`weights` already in hand) regardless of
    /// whether `mixture.weights` is `Fixed` or `Fit`; the population aggregator below decides
    /// whether to expose it, chained through the simplex chart, based on that variant.
    weight_gradient: Vec<f64>,
    /// `d²(marginal_nll)/d(w_k)/d(w_l) = (P_ik/w_k)*(P_il/w_l)`, `K x K`.
    weight_hessian: Vec<Vec<f64>>,
    /// `d²(marginal_nll)/d(w_k)/d(theta_c) = (P_ik/w_k)*(g_ik[c] - g_bar[c])`, `K x theta_dim`.
    weight_theta_cross: Vec<Vec<f64>>,
    /// This subject's own accepted `eta_hat` for each class, in `mixture.classes` order — issue
    /// #175's `eta_predictor` extension: always captured (cheap — it's `evaluation.eta`, already in
    /// hand), regardless of whether the predictor is in use, mirroring `weight_gradient`'s own
    /// "always compute, let the caller decide whether to expose" pattern.
    per_class_eta_hat: Vec<Vec<f64>>,
    /// This subject's own `d(eta_hat)/d(theta)` for each class, in `mixture.classes` order — from
    /// the same per-class closure call `gradients`/`hessians` already come from
    /// (`SubjectLaplaceImplicitFunctionTheoremClosure::eta_theta_sensitivity`), previously discarded
    /// here.
    per_class_sensitivity: Vec<Vec<Vec<f64>>>,
    /// The classes the subject was evaluated under, as indices into `mixture.classes`, in the
    /// order of `per_class_eta_hat` and `per_class_sensitivity`: every class, except on a FREM
    /// cell table, where a subject is evaluated under the cells its observed categories allow
    /// (issue #302). Every other per-class field is `K`-long, zero at a class it cannot be in,
    /// which is the exact derivative there (its posterior is zero).
    classes: Vec<usize>,
    /// The classes' joint passes offered to a lane pass and how many it computed (issue #17);
    /// zero with no lanes asked for.
    class_passes_offered: usize,
    class_passes_in_lanes: usize,
}

/// Combines every class's own exact `theta`-gradient/Hessian for one subject via the
/// posterior-weighted finite-mixture identity (this module's own doc comment). `cache`, when
/// present, warm-starts each class's *first* conditional-mode search (`evaluate_subject_detailed_seeded`
/// below) from that class's own last-accepted `eta_hat` instead of cold-starting every outer
/// iteration (issue #175's `eta_predictor` extension also closes this pre-existing, predictor-
/// independent inefficiency: this closure previously had no cross-iteration warm start at all).
#[allow(clippy::too_many_arguments)]
fn subject_mixture_closure(
    model: &ExecutableModelPlan,
    mixture: &PopulationMixture,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    theta_dim: usize,
    cache: Option<&MixtureModeCache>,
    marginal: Marginal<'_>,
    with_hessian: bool,
) -> Result<SubjectMixtureClosure> {
    let all_weights = mixture.weights.values();
    let admissible = mantra_engine::frem::admissible_classes(model, subject)?;
    let admitted: Vec<&mantra_model::MixtureClass> =
        admissible.iter().map(|&k| &mixture.classes[k]).collect();
    let weights: Vec<f64> = admissible.iter().map(|&k| all_weights[k]).collect();
    let mut nll = Vec::with_capacity(admitted.len());
    let mut gradients: Vec<Vec<f64>> = Vec::with_capacity(admitted.len());
    let mut hessians: Vec<Vec<Vec<f64>>> = Vec::with_capacity(admitted.len());
    let mut per_class_eta_hat: Vec<Vec<f64>> = Vec::with_capacity(admitted.len());
    let mut per_class_sensitivity: Vec<Vec<Vec<f64>>> = Vec::with_capacity(admitted.len());
    let mut converged = true;
    let mut damping = 0.0_f64;

    // What a class brings to its closure: its plan, its mode and what warm-starts the closure
    // from it.
    struct ClassAtMode {
        model: ExecutableModelPlan,
        evaluation: mantra_engine::SubjectEvaluation,
        warm_start: SubjectModeCache,
        precomputed: OmegaPrecomputedDerivatives,
    }
    // (objective term, gradient, Hessian, mode sensitivity, converged, damping)
    type ClassTerm = (f64, Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>, bool, f64);
    let at_mode = |class: &mantra_model::MixtureClass| -> Result<ClassAtMode> {
        let class_model = bind_mixture_class(model, class)?;
        let seed = cache
            .and_then(|c| c.class(&class.id))
            .and_then(|c| c.seed_for(&subject.subject));
        let evaluation = evaluate_subject_detailed_seeded(&class_model, subject, policy, seed)
            .map_err(|failure| {
                MantraError::Numerical(format!(
                    "subject {} failed evaluating mixture class {} during {:?}: {}",
                    failure.subject.0, class.id.0, failure.stage, failure.message
                ))
            })?;
        let mut warm_start = SubjectModeCache::new();
        warm_start.record(subject.subject.clone(), evaluation.eta.clone());
        let precomputed = OmegaPrecomputedDerivatives::for_omega(&class_model)?;
        Ok(ClassAtMode {
            model: class_model,
            evaluation,
            warm_start,
            precomputed,
        })
    };
    let laplace_term = |held: &ClassAtMode,
                        closure: crate::SubjectLaplaceImplicitFunctionTheoremClosure|
     -> ClassTerm {
        (
            held.evaluation.laplace_nll,
            closure.gradient,
            closure.hessian,
            closure.eta_theta_sensitivity,
            closure.converged,
            closure.eta_hessian_damping,
        )
    };
    // The class's term of the declared objective, its exact gradient and curvature, and its mode
    // sensitivity: the one-node Laplace closure, or (issue #252) the adaptive grid's own closure
    // through the node map. The finite-mixture algebra below is the same for both: it only needs
    // a smooth per-class `nll_ik(theta)` with its first two derivatives.
    let term = |held: &ClassAtMode| -> Result<ClassTerm> {
        match marginal {
            None => Ok(laplace_term(
                held,
                subject_laplace_implicit_function_theorem_closure_with_precomputed_cached(
                    &held.model,
                    subject,
                    policy,
                    &held.precomputed,
                    Some(&held.warm_start),
                )?,
            )),
            Some((grid, rule, factor)) => {
                let closure = subject_agq_closure_cached(
                    &held.model,
                    subject,
                    policy,
                    &held.precomputed,
                    grid,
                    rule,
                    factor,
                    Some(&held.warm_start),
                    with_hessian,
                )?;
                // A gradient-only call (`with_hessian == false`) evaluates the class's first-order
                // node blocks and carries an empty curvature that the caller never reads.
                let hessian = if with_hessian {
                    closure.hessian.ok_or_else(|| {
                        MantraError::Numerical(
                            "the adaptive Gauss-Hermite closure returned no Hessian".into(),
                        )
                    })?
                } else {
                    Vec::new()
                };
                Ok((
                    closure.marginal_nll,
                    closure.gradient,
                    hessian,
                    closure.eta_theta_sensitivity,
                    closure.converged,
                    0.0,
                ))
            }
        }
    };

    // Each class in turn, or, with lanes asked for (issue #17), the Laplace closures of all the
    // classes around one lane pass: a class's closure is its mode, one joint pass there and an
    // assembly, and the passes of a subject's classes differ in their plans and their modes and
    // not in the subject's records. Each class computes what it computes either way. A failure is
    // the first failing class's, at its own first failing part, as it is in turn: a later
    // class's work cannot change an earlier class's.
    let lanes = mantra_engine::lane_passes::requested(policy)?;
    let (mut class_passes_offered, mut class_passes_in_lanes) = (0usize, 0usize);
    let classes: Vec<(ClassAtMode, ClassTerm)> = if lanes > 1 && marginal.is_none() {
        use crate::population_conditional_nll_closure::{
            laplace_at_mode, laplace_closure_at_mode, laplace_joint_pass,
        };
        use crate::subject_axis::AtJointPass;
        let held: Vec<Result<ClassAtMode>> = admitted.iter().map(|class| at_mode(class)).collect();
        let at_modes: Vec<Option<Result<_>>> = held
            .iter()
            .map(|held| {
                let held = held.as_ref().ok()?;
                Some(laplace_at_mode(
                    &held.model,
                    subject,
                    policy,
                    &held.precomputed,
                    Some(&held.warm_start),
                ))
            })
            .collect();
        let reached: Vec<usize> = (0..at_modes.len())
            .filter(|&at| matches!(at_modes[at], Some(Ok(_))))
            .collect();
        let seats: Vec<(&ExecutableModelPlan, &[f64])> = reached
            .iter()
            .map(|&at| match &at_modes[at] {
                Some(Ok(at_mode)) => (at_mode.plan(), at_mode.eta()),
                _ => unreachable!("only the classes that reached their pass are seated"),
            })
            .collect();
        let pass = laplace_joint_pass(model, policy);
        let (derivatives, in_lanes) =
            mantra_engine::lane_passes::conditional_nll_joint_derivatives_at(
                subject,
                &seats,
                pass.max_order,
                pass.grading,
                lanes,
                policy.generic_ode_solver,
            );
        class_passes_offered = seats.len();
        class_passes_in_lanes = in_lanes;
        let mut derivatives = derivatives.into_iter();
        let terms: Vec<Result<ClassTerm>> = held
            .iter()
            .zip(&at_modes)
            .map(|(held, at_mode)| {
                let held = held.as_ref().map_err(Clone::clone)?;
                let at_mode = at_mode
                    .as_ref()
                    .expect("a class with a mode has a closure up to it")
                    .as_ref()
                    .map_err(Clone::clone)?;
                let higher = derivatives.next().expect("one derivative per seat")?;
                let closure = laplace_closure_at_mode(at_mode, policy, &held.precomputed, &higher)?;
                Ok(laplace_term(held, closure))
            })
            .collect();
        drop(at_modes);
        let mut classes = Vec::with_capacity(held.len());
        for (held, term) in held.into_iter().zip(terms) {
            classes.push((held?, term?));
        }
        classes
    } else {
        let mut terms = Vec::with_capacity(admitted.len());
        for class in &admitted {
            let held = at_mode(class)?;
            let term = term(&held)?;
            terms.push((held, term));
        }
        terms
    };

    for (class, (held, term)) in admitted.iter().copied().zip(classes) {
        let evaluation = held.evaluation;
        let (
            class_nll,
            class_gradient_raw,
            class_hessian_raw,
            class_sensitivity,
            closure_converged,
            closure_damping,
        ) = term;
        if class_gradient_raw.len() != theta_dim {
            return Err(MantraError::Numerical(format!(
                "mixture class {} produced a theta gradient of dimension {}, expected {theta_dim}",
                class.id.0,
                class_gradient_raw.len()
            )));
        }
        converged = converged && evaluation.converged && closure_converged;
        damping = damping.max(closure_damping);
        nll.push(class_nll);
        per_class_eta_hat.push(evaluation.eta.clone());
        let mut sensitivity = class_sensitivity;
        let mut class_gradient = class_gradient_raw;
        let mut class_hessian = class_hessian_raw;
        if let Some(segment) = mixture_class_omega_override_segment(model, class) {
            mask_theta_vector(&mut class_gradient, &segment);
            if with_hessian {
                mask_theta_square(&mut class_hessian, &segment);
            }
            mask_theta_columns(&mut sensitivity, &segment);
        }
        per_class_sensitivity.push(sensitivity);
        gradients.push(class_gradient);
        hessians.push(class_hessian);
    }

    let ln_terms: Vec<f64> = weights
        .iter()
        .zip(&nll)
        .map(|(weight, subject_nll)| math::ln(*weight) - subject_nll)
        .collect();
    let log_marginal = logsumexp(&ln_terms);
    let posterior: Vec<f64> = ln_terms
        .iter()
        .map(|term| math::exp(term - log_marginal))
        .collect();

    let mut g_bar = vec![0.0; theta_dim];
    for (probability, gradient) in posterior.iter().zip(&gradients) {
        for (total, value) in g_bar.iter_mut().zip(gradient) {
            *total += probability * value;
        }
    }

    let mut hessian = zero_matrix(if with_hessian { theta_dim } else { 0 });
    let mut class_hessians: Vec<Vec<Vec<f64>>> = Vec::with_capacity(hessians.len());
    for ((probability, class_hessian), class_gradient) in
        posterior.iter().zip(&hessians).zip(&gradients)
    {
        if !with_hessian {
            break;
        }
        let mut share = zero_matrix(theta_dim);
        for a in 0..theta_dim {
            let da = class_gradient[a] - g_bar[a];
            for b in 0..theta_dim {
                let db = class_gradient[b] - g_bar[b];
                share[a][b] = probability * (class_hessian[a][b] - da * db);
                hessian[a][b] += share[a][b];
            }
        }
        class_hessians.push(share);
    }

    // `P_ik / w_k` recurs in every weight-block formula below (this module's own doc comment),
    // over all `K` classes: zero at a class the subject cannot be in.
    let k = all_weights.len();
    let mut posterior_over_weight = vec![0.0; k];
    for (&class, (p, w)) in admissible.iter().zip(posterior.iter().zip(&weights)) {
        posterior_over_weight[class] = p / w;
    }
    let weight_gradient: Vec<f64> = posterior_over_weight.iter().map(|pw| -pw).collect();
    let mut weight_hessian = zero_matrix(if with_hessian { k } else { 0 });
    let mut weight_theta_cross = vec![vec![0.0; theta_dim]; if with_hessian { k } else { 0 }];
    if with_hessian {
        for a in 0..k {
            for b in 0..k {
                weight_hessian[a][b] = posterior_over_weight[a] * posterior_over_weight[b];
            }
        }
        for (&class_index, class_gradient) in admissible.iter().zip(&gradients) {
            for c in 0..theta_dim {
                weight_theta_cross[class_index][c] =
                    posterior_over_weight[class_index] * (class_gradient[c] - g_bar[c]);
            }
        }
    }
    let (posterior, class_hessians) = if admissible.len() == k {
        (posterior, class_hessians)
    } else {
        let mut full_posterior = vec![0.0; k];
        let mut full_shares = if with_hessian {
            vec![zero_matrix(theta_dim); k]
        } else {
            Vec::new()
        };
        for (position, &class) in admissible.iter().enumerate() {
            full_posterior[class] = posterior[position];
        }
        for (&class, share) in admissible.iter().zip(class_hessians) {
            full_shares[class] = share;
        }
        (full_posterior, full_shares)
    };

    Ok(SubjectMixtureClosure {
        gradient: g_bar,
        hessian,
        class_hessians,
        posterior,
        converged,
        damping,
        weight_gradient,
        weight_hessian,
        weight_theta_cross,
        per_class_eta_hat,
        per_class_sensitivity,
        classes: admissible,
        class_passes_offered,
        class_passes_in_lanes,
    })
}

/// One subject's own additive contribution to [`PopulationMixtureWeightBlock::gradient`], in the
/// same `(K-1)`-dim additive-log-ratio chart coordinates — issue #175's weight-block BHHH/empirical
/// score metric (`mantra_fit::mixture_weight_bhhh_metric`) sums the outer product of these across
/// subjects, mirroring how `monte_carlo_score_information`'s own per-subject theta score already
/// backs the fixed/omega/residual blocks' Monte Carlo metric for a mixture plan.
#[derive(Debug, Clone)]
pub struct SubjectMixtureWeightGradientContribution {
    pub subject: SubjectId,
    pub values: Vec<f64>,
}

/// The additive-log-ratio (`mantra_manifolds::ProbabilitySimplexPoint`) weight-block gradient,
/// Hessian, and cross-block with `theta`, present only when `mixture.weights` is
/// `MixtureWeights::Fit`. `K - 1` coordinates: `ProbabilitySimplexPoint::coordinates`'s own
/// convention (the last class is the reference; see its doc comment).
#[derive(Debug, Clone)]
pub struct PopulationMixtureWeightBlock {
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    /// `(K-1) x theta_dim`: `d²(marginal_nll)/d(phi_a)/d(theta_c)`.
    pub theta_cross: Vec<Vec<f64>>,
    /// Each subject's own additive contribution to `gradient` — `subject_scores.iter().map(|s|
    /// &s.values).fold(vec![0.0; K-1], ...)` equals `gradient` exactly, since this is a pure
    /// decomposition of an already-additive sum, not a new quantity.
    pub subject_scores: Vec<SubjectMixtureWeightGradientContribution>,
    /// Each subject's own additive share of `hessian` and `theta_cross` (issue #260), so a
    /// weight-augmented operator can report per-subject contributions that sum to the total.
    pub subject_hessians: Vec<SubjectMixtureWeightHessianContribution>,
}

/// One subject's additive share of [`PopulationMixtureWeightBlock::hessian`] and
/// [`PopulationMixtureWeightBlock::theta_cross`].
#[derive(Debug, Clone)]
pub struct SubjectMixtureWeightHessianContribution {
    pub subject: SubjectId,
    /// `(K-1) x (K-1)`.
    pub hessian: Vec<Vec<f64>>,
    /// `(K-1) x theta_dim`.
    pub theta_cross: Vec<Vec<f64>>,
}

/// The full result of [`population_mixture_laplace_nll_implicit_function_theorem_closure_cached`]:
/// the mixture analogue of
/// `population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged`'s
/// `(gradient, hessian, unconverged_subjects, damped_subjects)` tuple, plus an optional weight
/// block present only for `MixtureWeights::Fit`.
#[derive(Debug, Clone)]
pub struct PopulationMixtureClosure {
    pub gradient: PopulationGradientDecomposition,
    pub hessian: crate::SubjectLevelInformation,
    pub unconverged_subjects: Vec<SubjectId>,
    pub damped_subjects: Vec<SubjectId>,
    pub weight: Option<PopulationMixtureWeightBlock>,
    /// One entry per declared class, in declaration order (issue #260): each class's additive
    /// share of `hessian.information`, summing to it exactly.
    pub class_contributions: Vec<PopulationMixtureClassContribution>,
}

/// One class's additive share of the class-marginalized theta Hessian (issue #260):
/// `sum_i P_ik * (H_ik - (g_ik - g_bar_i)(g_ik - g_bar_i)^T)`, where `H_ik`/`g_ik` are subject `i`
/// class `k`'s own exact Laplace Hessian/gradient (an overridden class's base-Omega rows and
/// columns are zero, see [`mixture_class_omega_override_segment`]) and `P_ik` is the posterior
/// class responsibility. The shares sum to the marginal Hessian exactly, but a share is *not*
/// that class's own curvature: the Louis between-class term is allocated to the class whose
/// gradient deviates from the posterior mean, so a share can be indefinite.
#[derive(Debug, Clone)]
pub struct PopulationMixtureClassContribution {
    pub class: SemanticId,
    /// `sum_i P_ik`: how many subjects the posterior assigns to this class.
    pub expected_subjects: f64,
    pub values: Vec<Vec<f64>>,
}

/// Shared body of [`population_mixture_laplace_nll_implicit_function_theorem_closure_cached`] and
/// [`population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached`]:
/// returns both the aggregated closure and the raw per-subject [`SubjectMixtureClosure`] results
/// (which already carry each class's `per_class_eta_hat`/`per_class_sensitivity`, computed
/// unconditionally by `subject_mixture_closure` — negligible extra cost, same pattern as the
/// always-computed weight-block quantities above), so the sensitivities variant needs no separate
/// per-subject evaluation pass. `cache`, when present, warm-starts each class's conditional-mode
/// search from that class's own last-accepted `eta_hat` (issue #175's `eta_predictor` extension;
/// see `subject_mixture_closure`'s own doc comment).
fn population_mixture_closure_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&MixtureModeCache>,
    caller: &str,
    marginal: Marginal<'_>,
) -> Result<(
    PopulationMixtureClosure,
    Vec<(SubjectId, SubjectMixtureClosure)>,
)> {
    let mixture = model.population_mixture.as_ref().ok_or_else(|| {
        MantraError::Unsupported(format!("{caller} needs a population_mixture-bearing plan"))
    })?;

    let names = theta_parameter_names(model);
    let theta_dim = names.len();

    // A subject's classes share a lane pass inside its task, which reads the population's
    // lowered columns (issue #17).
    let lanes = mantra_engine::lane_passes::requested(policy)?;
    let evaluate_all = || -> Vec<(SubjectId, Result<SubjectMixtureClosure>)> {
        if lanes > 1 {
            mantra_engine::lane_passes::build_columns(&population.subjects);
        }
        mantra_exec::map(
            mantra_exec::Axis::Subject,
            &population.subjects,
            |subject| {
                let closure = subject_mixture_closure(
                    model, mixture, subject, policy, theta_dim, cache, marginal, true,
                );
                (subject.subject.clone(), closure)
            },
        )
    };
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, evaluate_all)?;
    // Re-derives today's exact fail-fast contract (any subject's own error aborts the whole call)
    // from the per-subject `Result`s above -- kept as a separate step so the batched sibling below
    // can reduce each population's own subject results independently instead (issue #229).
    let results: Vec<(SubjectId, SubjectMixtureClosure)> = results
        .into_iter()
        .map(|(id, result)| result.map(|closure| (id, closure)))
        .collect::<Result<Vec<_>>>()?;
    count_class_passes(results.iter().map(|(_, closure)| closure));
    assemble_population_mixture_closure(
        model,
        mixture,
        population,
        &names,
        theta_dim,
        policy.execution.reduction(),
        results,
    )
}

/// Adds the classes' joint passes of `closures` to the caller's count of passes offered to lanes
/// and taken in them.
fn count_class_passes<'a>(closures: impl Iterator<Item = &'a SubjectMixtureClosure>) {
    let (offered, in_lanes) = closures.fold((0, 0), |(offered, in_lanes), closure| {
        (
            offered + closure.class_passes_offered,
            in_lanes + closure.class_passes_in_lanes,
        )
    });
    mantra_engine::eval_counts::bump_lane_passes(offered, in_lanes);
}

/// Chains natural-weight (`w_k`) derivatives of the marginal NLL through the additive-log-ratio
/// simplex chart (`phi`, `K - 1` coordinates): `(d/d(phi), d²/d(phi)², d²/d(phi)d(theta))`.
/// Linear in its three natural-coordinate inputs, so applying it to each subject's pieces and
/// summing equals applying it to the sums.
fn chain_weight_block(
    jacobian: &[Vec<f64>],
    second_derivatives: &[Vec<Vec<f64>>],
    theta_dim: usize,
    weight_gradient_natural: &[f64],
    weight_hessian_natural: &[Vec<f64>],
    weight_theta_cross_natural: &[Vec<f64>],
) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let num_classes = weight_gradient_natural.len();
    let free_dim = num_classes - 1;

    // `d(marginal_nll)/d(phi_a) = sum_k [d(marginal_nll)/d(w_k)] * [dw_k/d(phi_a)]`.
    let mut phi_gradient = vec![0.0; free_dim];
    for class_index in 0..num_classes {
        for a in 0..free_dim {
            phi_gradient[a] += weight_gradient_natural[class_index] * jacobian[class_index][a];
        }
    }

    // `d²(marginal_nll)/d(phi_a)/d(phi_b) = sum_k sum_l [d²/d(w_k)d(w_l)] * J[k][a] * J[l][b]
    // + sum_k [d(marginal_nll)/d(w_k)] * [d²w_k/d(phi_a)d(phi_b)]`.
    let mut phi_hessian = zero_matrix(free_dim);
    for a in 0..free_dim {
        for b in 0..free_dim {
            let mut value = 0.0;
            for k_index in 0..num_classes {
                for l_index in 0..num_classes {
                    value += weight_hessian_natural[k_index][l_index]
                        * jacobian[k_index][a]
                        * jacobian[l_index][b];
                }
                value += weight_gradient_natural[k_index] * second_derivatives[k_index][a][b];
            }
            phi_hessian[a][b] = value;
        }
    }

    // `d²(marginal_nll)/d(phi_a)/d(theta_c) = sum_k [d²/d(w_k)d(theta_c)] * J[k][a]`.
    let mut phi_theta_cross = vec![vec![0.0; theta_dim]; free_dim];
    for a in 0..free_dim {
        for c in 0..theta_dim {
            let mut value = 0.0;
            for k_index in 0..num_classes {
                value += weight_theta_cross_natural[k_index][c] * jacobian[k_index][a];
            }
            phi_theta_cross[a][c] = value;
        }
    }
    (phi_gradient, phi_hessian, phi_theta_cross)
}

/// Names of the `K - 1` additive-log-ratio coordinates of a fitted `population_mixture`'s class
/// weights (`ProbabilitySimplexPoint`'s own convention: the last declared class is the
/// reference), empty unless `mixture.weights` is `MixtureWeights::Fit` (issue #260).
pub fn mixture_weight_coordinate_names(model: &ExecutableModelPlan) -> Vec<String> {
    let Some(mixture) = &model.population_mixture else {
        return Vec::new();
    };
    if !matches!(mixture.weights, MixtureWeights::Fit { .. }) {
        return Vec::new();
    }
    // A FREM cell table's coordinates are its cells' relative logits (issue #302).
    if let Some(cells) = model.frem().and_then(|block| block.categories.as_ref()) {
        let reference = cells.cell_label(cells.cells.len() - 1);
        return (0..cells.cells.len() - 1)
            .map(|class| {
                format!(
                    "frem_cell_logit[{}]_vs_[{reference}]",
                    cells.cell_label(class)
                )
            })
            .collect();
    }
    let reference = &mixture.classes[mixture.classes.len() - 1].id.0;
    mixture
        .classes
        .iter()
        .take(mixture.classes.len() - 1)
        .map(|class| format!("mixture_weight_log_ratio_{}_vs_{}", class.id.0, reference))
        .collect()
}

/// The class-marginalized observed Hessian with the fitted class weights as coordinates (issue
/// #260): `closure.hessian` (`theta`) extended by the `K - 1` additive-log-ratio weight
/// coordinates and their exact cross block, so a `MixtureWeights::Fit` plan's spectrum no longer
/// silently drops a parameter the objective depends on. With `Fixed` weights there is no weight
/// block and `closure.hessian` is returned unchanged. Per-subject contributions carry each
/// subject's own weight shares and still sum to the total; record contributions stay the explicit
/// zeros of the subject-granularity closure, at the extended dimension.
pub fn mixture_hessian_with_weight_coordinates(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    closure: &PopulationMixtureClosure,
) -> Result<InformationDecomposition> {
    let Some(weight) = &closure.weight else {
        return Ok(closure
            .hessian
            .clone()
            .with_record_entries(population, MIXTURE_RECORD_TREATMENT));
    };
    let theta_dim = closure.hessian.information.values.len();
    let names = mixture_weight_coordinate_names(model);
    let free_dim = names.len();
    if weight.hessian.len() != free_dim
        || weight.subject_hessians.len() != closure.hessian.subjects.len()
    {
        return Err(MantraError::Numerical(
            "mixture weight block does not match the declared class count or the subject list"
                .into(),
        ));
    }
    let extend = |theta_block: &[Vec<f64>], cross: &[Vec<f64>], weight_block: &[Vec<f64>]| {
        let mut values = zero_matrix(theta_dim + free_dim);
        for a in 0..theta_dim {
            values[a][..theta_dim].copy_from_slice(&theta_block[a]);
        }
        for i in 0..free_dim {
            for c in 0..theta_dim {
                values[theta_dim + i][c] = cross[i][c];
                values[c][theta_dim + i] = cross[i][c];
            }
            values[theta_dim + i][theta_dim..].copy_from_slice(&weight_block[i]);
        }
        values
    };

    let mut information = closure.hessian.information.clone();
    information.values = extend(&information.values, &weight.theta_cross, &weight.hessian);
    information.parameters.extend(names);
    information.chart.push_str(
        "; additive-log-ratio (fitted population_mixture class weights, last class is the \
reference)",
    );
    information.expectation.push_str(
        "; the fitted class weights are coordinates, differentiated exactly via the posterior \
class responsibilities",
    );
    information.factorization_status = factorization_status(&information.values);

    let subjects = closure
        .hessian
        .subjects
        .iter()
        .zip(&weight.subject_hessians)
        .map(|(subject, shares)| {
            debug_assert_eq!(subject.subject, shares.subject);
            SubjectInformationContribution {
                subject: subject.subject.clone(),
                values: extend(&subject.values, &shares.theta_cross, &shares.hessian),
                damping: subject.damping,
            }
        })
        .collect();
    Ok(crate::SubjectLevelInformation {
        information,
        subjects,
        failed_subjects: closure.hessian.failed_subjects.clone(),
    }
    .with_record_entries(population, MIXTURE_RECORD_TREATMENT))
}

/// What a record's entry says in the report of a class-marginalized closure.
const MIXTURE_RECORD_TREATMENT: &str = "class-marginalized implicit-function-theorem closure stops at subject granularity; record-level attribution is not defined for a profiled, class-marginalized objective's gradient/Hessian";

/// Shared post-dispatch assembly for [`population_mixture_closure_cached`] and its batched
/// sibling [`population_mixture_closure_batched_cached`] (issue #229): identical to that
/// function's own body, factored out so a batched multi-population dispatch cannot silently
/// diverge from the single-population path.
fn assemble_population_mixture_closure(
    model: &ExecutableModelPlan,
    mixture: &PopulationMixture,
    population: &SegmentedPopulation,
    names: &[String],
    theta_dim: usize,
    order: ReductionOrder,
    results: Vec<(SubjectId, SubjectMixtureClosure)>,
) -> Result<(
    PopulationMixtureClosure,
    Vec<(SubjectId, SubjectMixtureClosure)>,
)> {
    let num_classes = mixture.classes.len();
    let mut gradient_values = Accumulator::vector(order, theta_dim);
    let mut hessian_values = Accumulator::matrix(order, theta_dim, theta_dim);
    let mut gradient_subjects = Vec::with_capacity(results.len());
    let mut hessian_subjects = Vec::with_capacity(results.len());
    let mut unconverged_subjects = Vec::new();
    let mut damped_subjects = Vec::new();
    // Natural (pre-simplex-chart) weight-space sums, additive across subjects exactly like the
    // theta gradient/Hessian — only chained through the chart (and only exposed) below when
    // `mixture.weights` is `Fit`; computing them unconditionally here is cheap (elementwise reuse
    // of quantities `subject_mixture_closure` already built).
    let mut weight_gradient_natural = Accumulator::vector(order, num_classes);
    let mut weight_hessian_natural = Accumulator::matrix(order, num_classes, num_classes);
    let mut weight_theta_cross_natural = Accumulator::matrix(order, num_classes, theta_dim);
    // One pair of sums per class: its share of the Hessian and its expected number of subjects.
    let mut class_shares: Vec<_> = mixture
        .classes
        .iter()
        .map(|_| {
            (
                Accumulator::matrix(order, theta_dim, theta_dim),
                Accumulator::scalar(order),
            )
        })
        .collect();

    for (subject_events, (subject_id, closure)) in population.subjects.iter().zip(&results) {
        debug_assert_eq!(&subject_events.subject, subject_id);
        for (((values, expected_subjects), share), probability) in class_shares
            .iter_mut()
            .zip(&closure.class_hessians)
            .zip(&closure.posterior)
        {
            values.add(share);
            expected_subjects.add(probability);
        }
        gradient_values.add(&closure.gradient);
        hessian_values.add(&closure.hessian);
        weight_gradient_natural.add(&closure.weight_gradient);
        weight_hessian_natural.add(&closure.weight_hessian);
        weight_theta_cross_natural.add(&closure.weight_theta_cross);
        gradient_subjects.push(SubjectGradientContribution {
            subject: subject_id.clone(),
            values: closure.gradient.clone(),
        });
        hessian_subjects.push(SubjectInformationContribution {
            subject: subject_id.clone(),
            values: closure.hessian.clone(),
            damping: closure.damping,
        });
        if !closure.converged {
            unconverged_subjects.push(subject_id.clone());
        }
        if closure.damping > 0.0 {
            damped_subjects.push(subject_id.clone());
        }
    }
    let (gradient_values, hessian_values) = (gradient_values.finish(), hessian_values.finish());
    let (weight_gradient_natural, weight_hessian_natural, weight_theta_cross_natural) = (
        weight_gradient_natural.finish(),
        weight_hessian_natural.finish(),
        weight_theta_cross_natural.finish(),
    );
    let class_contributions: Vec<PopulationMixtureClassContribution> = mixture
        .classes
        .iter()
        .zip(class_shares)
        .map(
            |(class, (values, expected_subjects))| PopulationMixtureClassContribution {
                class: class.id.clone(),
                expected_subjects: expected_subjects.finish(),
                values: values.finish(),
            },
        )
        .collect();

    let random_effect_treatment = "each class's own conditional mode differentiated exactly via \
the implicit function theorem, identically to a non-mixture plan; the discrete class assignment \
is marginalized via the posterior-weighted finite-mixture score/Hessian identity (not a \
continuous random effect, and not treated as one)"
        .to_string();
    let chart =
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega)".to_string();
    let censoring_treatment = "BLQ/M3 likelihood contribution included via the declared \
conditional likelihood, per class; not separately decomposed by record for this operator"
        .to_string();
    let missing_treatment =
        "excluded from the likelihood; not separately decomposed by record for this operator"
            .to_string();

    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind: PopulationGradientKind::PopulationMixtureLaplaceNllGradient,
            parameters: names.to_vec(),
            chart: chart.clone(),
            expectation:
                "none - exact total derivative of the class-marginalized (population_mixture) \
Laplace NLL objective at the realized data and current theta"
                    .into(),
            random_effect_treatment: random_effect_treatment.clone(),
            observation_model: observation_model_label(model),
            censoring_treatment: censoring_treatment.clone(),
            missing_treatment: missing_treatment.clone(),
            values: gradient_values,
        },
        subjects: gradient_subjects,
    };
    let regularization = hessian_subjects
        .iter()
        .map(|s| s.damping)
        .fold(0.0_f64, f64::max);
    let hessian = crate::SubjectLevelInformation {
        information: InformationMatrix {
            kind: InformationKind::PopulationMixtureLaplaceNllObservedHessian,
            parameters: names.to_vec(),
            chart,
            expectation: "none - exact total derivative (observed curvature) of the \
class-marginalized (population_mixture) Laplace NLL objective at the realized data and current \
theta"
                .into(),
            random_effect_treatment,
            observation_model: observation_model_label(model),
            censoring_treatment,
            missing_treatment,
            regularization,
            factorization_status: factorization_status(&hessian_values),
            values: hessian_values,
        },
        subjects: hessian_subjects,
        failed_subjects: Vec::new(),
    };

    let weight = if matches!(mixture.weights, MixtureWeights::Fit { .. }) {
        let simplex =
            mantra_manifolds::ProbabilitySimplexPoint::new(mixture.weights.values().to_vec())?;
        let jacobian = simplex.coordinate_jacobian()?;
        let second_derivatives = simplex.second_coordinate_derivatives()?;
        let free_dim = num_classes - 1;

        let (phi_gradient, phi_hessian, phi_theta_cross) = chain_weight_block(
            &jacobian,
            &second_derivatives,
            theta_dim,
            &weight_gradient_natural,
            &weight_hessian_natural,
            &weight_theta_cross_natural,
        );

        // Per-subject phi-space score (issue #175's weight-block BHHH metric): chart-chain each
        // subject's own natural `weight_gradient` (already computed by `subject_mixture_closure`,
        // summed into `weight_gradient_natural` above) through the *same* population-level
        // `jacobian` — the simplex point is a population, not per-subject, quantity, so one
        // jacobian applies to every subject. This is a pure decomposition of the additive sum
        // already computed above, not a new per-subject evaluation.
        let subject_scores: Vec<SubjectMixtureWeightGradientContribution> = results
            .iter()
            .map(|(subject_id, closure)| {
                let mut phi_score = vec![0.0; free_dim];
                for (class_index, weight_gradient) in closure.weight_gradient.iter().enumerate() {
                    for (a, phi) in phi_score.iter_mut().enumerate() {
                        *phi += weight_gradient * jacobian[class_index][a];
                    }
                }
                SubjectMixtureWeightGradientContribution {
                    subject: subject_id.clone(),
                    values: phi_score,
                }
            })
            .collect();

        // Each subject's own additive share of `hessian`/`theta_cross`: the same chain applied to
        // that subject's natural-coordinate pieces (the chain is linear in them, so these sum to
        // the population block exactly).
        let subject_hessians: Vec<SubjectMixtureWeightHessianContribution> = results
            .iter()
            .map(|(subject_id, closure)| {
                let (_, hessian, theta_cross) = chain_weight_block(
                    &jacobian,
                    &second_derivatives,
                    theta_dim,
                    &closure.weight_gradient,
                    &closure.weight_hessian,
                    &closure.weight_theta_cross,
                );
                SubjectMixtureWeightHessianContribution {
                    subject: subject_id.clone(),
                    hessian,
                    theta_cross,
                }
            })
            .collect();

        Some(PopulationMixtureWeightBlock {
            gradient: phi_gradient,
            hessian: phi_hessian,
            theta_cross: phi_theta_cross,
            subject_scores,
            subject_hessians,
        })
    } else {
        None
    };

    Ok((
        PopulationMixtureClosure {
            gradient,
            hessian,
            unconverged_subjects,
            damped_subjects,
            weight,
            class_contributions,
        },
        results,
    ))
}

/// Same per-subject computation as [`population_mixture_closure_cached`], but over several
/// independent replicate populations in one rayon dispatch instead of one dispatch per population
/// (issue #229). Each returned entry corresponds to one input population, in order; a population
/// whose own subject dispatch or assembly failed is that entry's own `Err`, independent of every
/// other population -- a failure in one replicate does not abort the batch.
#[allow(clippy::type_complexity)]
fn population_mixture_closure_batched_cached(
    model: &ExecutableModelPlan,
    populations: &[SegmentedPopulation],
    policy: &RuntimePolicy,
    cache: Option<&MixtureModeCache>,
    caller: &str,
    marginal: Marginal<'_>,
) -> Result<
    Vec<
        Result<(
            PopulationMixtureClosure,
            Vec<(SubjectId, SubjectMixtureClosure)>,
        )>,
    >,
> {
    let mixture = model.population_mixture.as_ref().ok_or_else(|| {
        MantraError::Unsupported(format!("{caller} needs a population_mixture-bearing plan"))
    })?;
    let names = theta_parameter_names(model);
    let theta_dim = names.len();

    // Population-major, subject-minor: the exact order a sequential loop calling the
    // single-population function once per population, in population order, would consume.
    let mut work: Vec<(usize, usize)> = Vec::new();
    for (p_idx, population) in populations.iter().enumerate() {
        for s_idx in 0..population.subjects.len() {
            work.push((p_idx, s_idx));
        }
    }
    let lanes = mantra_engine::lane_passes::requested(policy)?;
    let evaluate_all = || -> Vec<(usize, SubjectId, Result<SubjectMixtureClosure>)> {
        if lanes > 1 {
            for population in populations {
                mantra_engine::lane_passes::build_columns(&population.subjects);
            }
        }
        mantra_exec::map(mantra_exec::Axis::Subject, &work, |&(p_idx, s_idx)| {
            let subject = &populations[p_idx].subjects[s_idx];
            let closure = subject_mixture_closure(
                model, mixture, subject, policy, theta_dim, cache, marginal, true,
            );
            (p_idx, subject.subject.clone(), closure)
        })
    };
    let results = mantra_engine::prepared::region_over(
        populations
            .iter()
            .map(|population| population.subjects.as_slice()),
        policy.num_threads,
        evaluate_all,
    )?;

    let mut per_population: Vec<Vec<(SubjectId, Result<SubjectMixtureClosure>)>> =
        (0..populations.len()).map(|_| Vec::new()).collect();
    for (p_idx, subject_id, result) in results {
        per_population[p_idx].push((subject_id, result));
    }

    Ok(per_population
        .into_iter()
        .zip(populations)
        .map(|(results, population)| {
            let results: Vec<(SubjectId, SubjectMixtureClosure)> = results
                .into_iter()
                .map(|(id, result)| result.map(|closure| (id, closure)))
                .collect::<Result<Vec<_>>>()?;
            count_class_passes(results.iter().map(|(_, closure)| closure));
            assemble_population_mixture_closure(
                model,
                mixture,
                population,
                &names,
                theta_dim,
                policy.execution.reduction(),
                results,
            )
        })
        .collect())
}

/// Exact population-level gradient and curvature of the class-marginalized `laplace_nll`
/// objective for a `population_mixture`-bearing plan, summed additively across subjects — the
/// mixture analogue of `population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged`.
/// Returns an error if `model.population_mixture` is `None`. For `MixtureWeights::Fit`, also
/// returns the weight-block gradient/Hessian/cross-block, chained through the simplex chart from
/// the natural-`w`-space quantities `subject_mixture_closure` already computes (this module's own
/// doc comment derives `d(marginal_nll)/d(w_k)` and its second derivatives). `cache`, when present,
/// warm-starts each class's conditional-mode search from its own last-accepted `eta_hat` (issue
/// #175's `eta_predictor` extension; `None` reproduces this function's pre-extension behavior
/// exactly — always cold-starting every class every call).
pub fn population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&MixtureModeCache>,
) -> Result<PopulationMixtureClosure> {
    let (closure, _results) = population_mixture_closure_cached(
        model,
        population,
        policy,
        cache,
        "population_mixture_laplace_nll_implicit_function_theorem_closure_cached",
        None,
    )?;
    Ok(closure)
}

/// Same per-subject computation as
/// [`population_mixture_laplace_nll_implicit_function_theorem_closure_cached`], but over several
/// independent replicate populations in **one** rayon dispatch instead of one dispatch per
/// population (issue #229 -- see
/// [`population_laplace_nll_implicit_adjoint_gradient_batched_cached`](
/// crate::population_conditional_nll_closure::population_laplace_nll_implicit_adjoint_gradient_batched_cached)
/// for the general rationale). `cache` applies identically to every replicate; every existing
/// caller of this pattern (`monte_carlo_score_information`'s mixture branch) already passes
/// `None`.
pub fn population_mixture_laplace_nll_implicit_function_theorem_closure_batched_cached(
    model: &ExecutableModelPlan,
    populations: &[SegmentedPopulation],
    policy: &RuntimePolicy,
    cache: Option<&MixtureModeCache>,
) -> Result<Vec<Result<PopulationMixtureClosure>>> {
    Ok(population_mixture_closure_batched_cached(
        model,
        populations,
        policy,
        cache,
        "population_mixture_laplace_nll_implicit_function_theorem_closure_batched_cached",
        None,
    )?
    .into_iter()
    .map(|result| result.map(|(closure, _results)| closure))
    .collect())
}

/// Same as [`population_mixture_laplace_nll_implicit_function_theorem_closure_cached`], but also
/// returns each class's own `d(eta_hat)/d(theta)` mode sensitivity and accepted `eta_hat`, keyed by
/// `MixtureClass::id` — the mixture analogue of
/// `population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached`, for issue
/// #175's `eta_predictor` extension (`Rtr`/`FullImplicitClosure` only; see that non-mixture
/// function's own doc comment for why there is no `target_theta` parameter — the gradient/Hessian
/// closure is only ever evaluated at the current accepted `theta`, never at a trial candidate).
#[allow(clippy::type_complexity)]
pub fn population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&MixtureModeCache>,
) -> Result<(
    PopulationMixtureClosure,
    std::collections::BTreeMap<SemanticId, SubjectSensitivityMap>,
    std::collections::BTreeMap<SemanticId, std::collections::BTreeMap<SubjectId, Vec<f64>>>,
)> {
    mixture_closure_with_sensitivities(
        model,
        population,
        policy,
        cache,
        "population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached",
        None,
    )
}

/// The exact gradient and observed curvature of the class-marginalized adaptive Gauss-Hermite
/// objective of a `population_mixture` plan (issue #252): `marginal_nll_i = -logsumexp_k(ln w_k -
/// AGQ_ik)` with `AGQ_ik` class `k`'s own finite-`n` term. The finite-mixture score/Hessian algebra
/// above is unchanged (it needs only a smooth per-class `nll_ik` and its first two derivatives);
/// each class's derivatives are the adaptive node map's, so quadrature is inside the class
/// marginals, where a weighted sum of class integrals is exactly the integral of the mixture
/// density. The weight block (`MixtureWeights::Fit`) is the same algebra in `-P_ik / w_k`, and the
/// result is labelled `PopulationMixtureAgqNllObservedHessian`, never Laplace. `nodes_per_dimension
/// = 1` reproduces the Laplace closure.
pub fn population_mixture_agq_nll_closure_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    spec: impl Into<AgqSpec>,
    cache: Option<&MixtureModeCache>,
) -> Result<PopulationMixtureClosure> {
    let (closure, _, _) = population_mixture_agq_nll_closure_with_sensitivities_cached(
        model, population, policy, spec, cache,
    )?;
    Ok(closure)
}

/// [`population_mixture_agq_nll_closure_cached`] plus each class's mode sensitivity and accepted
/// mode, for the eta predictor (see the Laplace twin).
#[allow(clippy::type_complexity)]
pub fn population_mixture_agq_nll_closure_with_sensitivities_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    spec: impl Into<AgqSpec>,
    cache: Option<&MixtureModeCache>,
) -> Result<(
    PopulationMixtureClosure,
    std::collections::BTreeMap<SemanticId, SubjectSensitivityMap>,
    std::collections::BTreeMap<SemanticId, std::collections::BTreeMap<SubjectId, Vec<f64>>>,
)> {
    const ENTRY: &str = "population_mixture_agq_nll_closure_with_sensitivities_cached";
    let spec: AgqSpec = spec.into();
    mantra_engine::reject_adaptive_quadrature_scope(model, policy, ENTRY)?;
    let grid = QuadratureGrid::plan(
        spec.nodes_per_dimension,
        model.eta_dimension(),
        policy.max_quadrature_points_per_subject,
    )?;
    let rule = AgqRule::cached(spec.nodes_per_dimension)?;
    let (mut closure, sensitivities, eta_hats) = mixture_closure_with_sensitivities(
        model,
        population,
        policy,
        cache,
        ENTRY,
        Some((&grid, &rule, spec.grid_factor)),
    )?;
    relabel_as_adaptive(&mut closure, spec)?;
    Ok((closure, sensitivities, eta_hats))
}

/// The assembler labels every closure it builds as the Laplace mixture; an adaptive closure is
/// relabelled with its own gradient kind and `PopulationMixtureAgqNllObservedHessian`, and its
/// prose says what it differentiates.
fn relabel_as_adaptive(closure: &mut PopulationMixtureClosure, spec: AgqSpec) -> Result<()> {
    let nodes = std::num::NonZeroUsize::new(spec.nodes_per_dimension)
        .ok_or_else(|| MantraError::Validation("nodes_per_dimension must be at least 1".into()))?;
    let name =
        mantra_model::ApproximationKind::AdaptiveGaussHermite(spec).declared_objective_name();
    closure.gradient.gradient.kind = PopulationGradientKind::PopulationMixtureAgqNllGradient;
    closure.gradient.gradient.expectation = format!(
        "none - exact total derivative of the class-marginalized (population_mixture) {name} NLL \
objective at the realized data and current theta"
    );
    closure.hessian.information.kind = InformationKind::PopulationMixtureAgqNllObservedHessian {
        nodes_per_dimension: nodes,
        grid_factor: spec.grid_factor,
    };
    closure.hessian.information.expectation = format!(
        "none - exact total derivative (observed curvature) of the class-marginalized \
(population_mixture) {name} NLL objective at the realized data and current theta"
    );
    Ok(())
}

#[allow(clippy::type_complexity)]
fn mixture_closure_with_sensitivities(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&MixtureModeCache>,
    caller: &str,
    marginal: Marginal<'_>,
) -> Result<(
    PopulationMixtureClosure,
    std::collections::BTreeMap<SemanticId, SubjectSensitivityMap>,
    std::collections::BTreeMap<SemanticId, std::collections::BTreeMap<SubjectId, Vec<f64>>>,
)> {
    let mixture = model.population_mixture.as_ref().ok_or_else(|| {
        MantraError::Unsupported(format!("{caller} needs a population_mixture-bearing plan"))
    })?;
    let (closure, results) =
        population_mixture_closure_cached(model, population, policy, cache, caller, marginal)?;

    let mut sensitivities: std::collections::BTreeMap<SemanticId, SubjectSensitivityMap> = mixture
        .classes
        .iter()
        .map(|class| (class.id.clone(), SubjectSensitivityMap::new()))
        .collect();
    let mut eta_hats: std::collections::BTreeMap<
        SemanticId,
        std::collections::BTreeMap<SubjectId, Vec<f64>>,
    > = mixture
        .classes
        .iter()
        .map(|class| (class.id.clone(), std::collections::BTreeMap::new()))
        .collect();

    for (subject_id, subject_closure) in &results {
        for (class, (eta_hat, sensitivity)) in subject_closure
            .classes
            .iter()
            .map(|&k| &mixture.classes[k])
            .zip(
                subject_closure
                    .per_class_eta_hat
                    .iter()
                    .zip(&subject_closure.per_class_sensitivity),
            )
        {
            eta_hats
                .get_mut(&class.id)
                .expect("populated above from mixture.classes")
                .insert(subject_id.clone(), eta_hat.clone());
            sensitivities
                .get_mut(&class.id)
                .expect("populated above from mixture.classes")
                .insert(subject_id.clone(), sensitivity.clone());
        }
    }

    Ok((closure, sensitivities, eta_hats))
}

// ---------------------------------------------------------------------------------------------
// `ImplicitAdjoint` backend (issue #175): a leaner, gradient-only twin of the closure above, for
// `Bfgs`/`Lbfgs` fitting under `LaplaceGradientBackend::ImplicitAdjoint`. `ImplicitAdjoint` never
// forms a Hessian, so the posterior-weighted combination here is only the gradient half of the
// identity this module's own doc comment derives (`sum_k P_ik * g_ik`) — no Louis'-identity
// curvature-correction term, since there is no Hessian to correct.
// ---------------------------------------------------------------------------------------------

struct SubjectMixtureAdjointClosure {
    gradient: Vec<f64>,
    converged: bool,
    damping: f64,
    /// Same natural (pre-simplex-chart), always-computed `-P_ik/w_k` quantity as
    /// `SubjectMixtureClosure::weight_gradient` — see that field's own doc comment.
    weight_gradient: Vec<f64>,
}

/// Combines every class's own exact `theta`-gradient for one subject, via `ImplicitAdjoint`'s
/// gradient-only per-class closure instead of `subject_mixture_closure`'s full IFT closure.
fn subject_mixture_adjoint_closure(
    model: &ExecutableModelPlan,
    mixture: &PopulationMixture,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    theta_dim: usize,
) -> Result<SubjectMixtureAdjointClosure> {
    let all_weights = mixture.weights.values();
    let admissible = mantra_engine::frem::admissible_classes(model, subject)?;
    let weights: Vec<f64> = admissible.iter().map(|&k| all_weights[k]).collect();
    let mut nll = Vec::with_capacity(admissible.len());
    let mut gradients: Vec<Vec<f64>> = Vec::with_capacity(admissible.len());
    let mut converged = true;
    let mut damping = 0.0_f64;

    for class in admissible.iter().map(|&k| &mixture.classes[k]) {
        let class_model = bind_mixture_class(model, class)?;
        let evaluation = evaluate_subject_detailed_seeded(&class_model, subject, policy, None)
            .map_err(|failure| {
                MantraError::Numerical(format!(
                    "subject {} failed evaluating mixture class {} during {:?}: {}",
                    failure.subject.0, class.id.0, failure.stage, failure.message
                ))
            })?;
        let mut warm_start = SubjectModeCache::new();
        warm_start.record(subject.subject.clone(), evaluation.eta.clone());
        let class_precomputed = OmegaPrecomputedDerivatives::for_omega(&class_model)?;
        let adjoint = subject_laplace_implicit_adjoint_gradient_with_precomputed_cached(
            &class_model,
            subject,
            policy,
            &class_precomputed,
            Some(&warm_start),
        )?;
        if adjoint.gradient.len() != theta_dim {
            return Err(MantraError::Numerical(format!(
                "mixture class {} produced an adjoint theta gradient of dimension {}, expected \
{theta_dim}",
                class.id.0,
                adjoint.gradient.len()
            )));
        }
        converged = converged && evaluation.converged && adjoint.converged;
        damping = damping.max(adjoint.eta_hessian_damping);
        nll.push(evaluation.laplace_nll);
        let mut class_gradient = adjoint.gradient;
        if let Some(segment) = mixture_class_omega_override_segment(model, class) {
            mask_theta_vector(&mut class_gradient, &segment);
        }
        gradients.push(class_gradient);
    }

    let ln_terms: Vec<f64> = weights
        .iter()
        .zip(&nll)
        .map(|(weight, subject_nll)| math::ln(*weight) - subject_nll)
        .collect();
    let log_marginal = logsumexp(&ln_terms);
    let posterior: Vec<f64> = ln_terms
        .iter()
        .map(|term| math::exp(term - log_marginal))
        .collect();

    let mut g_bar = vec![0.0; theta_dim];
    for (probability, gradient) in posterior.iter().zip(&gradients) {
        for (total, value) in g_bar.iter_mut().zip(gradient) {
            *total += probability * value;
        }
    }

    let mut weight_gradient = vec![0.0; all_weights.len()];
    for (&class, (p, w)) in admissible.iter().zip(posterior.iter().zip(&weights)) {
        weight_gradient[class] = -(p / w);
    }

    Ok(SubjectMixtureAdjointClosure {
        gradient: g_bar,
        converged,
        damping,
        weight_gradient,
    })
}

/// The `ImplicitAdjoint`-backend analogue of [`PopulationMixtureWeightBlock`]: gradient and
/// per-subject scores only, no Hessian/theta-cross block — this backend never forms one.
#[derive(Debug, Clone)]
pub struct PopulationMixtureAdjointWeightBlock {
    pub gradient: Vec<f64>,
    pub subject_scores: Vec<SubjectMixtureWeightGradientContribution>,
}

/// The `ImplicitAdjoint`-backend analogue of [`PopulationMixtureClosure`]: gradient only, no
/// Hessian.
#[derive(Debug, Clone)]
pub struct PopulationMixtureAdjointGradient {
    pub gradient: PopulationGradientDecomposition,
    pub unconverged_subjects: Vec<SubjectId>,
    pub damped_subjects: Vec<SubjectId>,
    pub weight: Option<PopulationMixtureAdjointWeightBlock>,
}

/// Exact population-level gradient of the class-marginalized `laplace_nll` objective for a
/// `population_mixture`-bearing plan, via the `ImplicitAdjoint` backend's conditional-mode adjoint
/// equation instead of the dense implicit-function-theorem closure — the mixture analogue of
/// `population_laplace_nll_implicit_adjoint_gradient_cached`. Returns an error if
/// `model.population_mixture` is `None`.
///
/// Validated against [`population_mixture_laplace_nll_implicit_function_theorem_closure_cached`]'s
/// own already-FD-validated gradient in this module's own tests: both are exact gradients of the
/// identical class-marginalized objective, computed via genuinely different code paths (dense
/// closure vs. conditional-mode adjoint equation per class), so they must agree to tight
/// tolerance — a strong, independent cross-check beyond finite differencing alone.
pub fn population_mixture_laplace_nll_implicit_adjoint_gradient_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<PopulationMixtureAdjointGradient> {
    let mixture = model.population_mixture.as_ref().ok_or_else(|| {
        MantraError::Unsupported(
            "population_mixture_laplace_nll_implicit_adjoint_gradient_cached needs a \
population_mixture-bearing plan"
                .into(),
        )
    })?;

    let names = theta_parameter_names(model);
    let theta_dim = names.len();

    let evaluate_all = || -> Result<Vec<(SubjectId, SubjectMixtureAdjointClosure)>> {
        mantra_exec::try_map(
            mantra_exec::Axis::Subject,
            &population.subjects,
            |subject| {
                let closure =
                    subject_mixture_adjoint_closure(model, mixture, subject, policy, theta_dim)?;
                Ok((subject.subject.clone(), closure))
            },
        )
    };
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, evaluate_all)??;

    let parts: Vec<GradientOnlySubject<'_>> = results
        .iter()
        .map(|(subject, closure)| GradientOnlySubject {
            subject,
            gradient: &closure.gradient,
            weight_gradient: &closure.weight_gradient,
            converged: closure.converged,
            damping: closure.damping,
        })
        .collect();
    let GradientOnlyAggregate {
        gradient_values,
        gradient_subjects,
        unconverged_subjects,
        damped_subjects,
        weight,
    } = aggregate_gradient_only(mixture, theta_dim, policy.execution.reduction(), &parts)?;

    let random_effect_treatment = "each class's own conditional mode differentiated exactly via \
the ImplicitAdjoint conditional-mode adjoint equation, identically to a non-mixture plan; the \
discrete class assignment is marginalized via the posterior-weighted finite-mixture score \
identity (not a continuous random effect, and not treated as one); gradient only, no Hessian"
        .to_string();
    let chart =
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega)".to_string();

    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind: PopulationGradientKind::PopulationMixtureLaplaceNllGradientViaImplicitAdjoint,
            parameters: names,
            chart,
            expectation:
                "none - exact total derivative of the class-marginalized (population_mixture) \
Laplace NLL objective at the realized data and current theta"
                    .into(),
            random_effect_treatment,
            observation_model: observation_model_label(model),
            censoring_treatment: "BLQ/M3 likelihood contribution included via the declared \
conditional likelihood, per class; not separately decomposed by record for this operator"
                .into(),
            missing_treatment:
                "excluded from the likelihood; not separately decomposed by record for this \
operator"
                    .into(),
            values: gradient_values,
        },
        subjects: gradient_subjects,
    };

    Ok(PopulationMixtureAdjointGradient {
        gradient,
        unconverged_subjects,
        damped_subjects,
        weight,
    })
}

/// One subject's contribution to a gradient-only class-marginalized result (the `ImplicitAdjoint`
/// backend's and the adaptive gradient-only path's shared shape).
struct GradientOnlySubject<'a> {
    subject: &'a SubjectId,
    gradient: &'a [f64],
    /// Natural (pre-simplex-chart) `-P_ik / w_k`, `K`-length.
    weight_gradient: &'a [f64],
    converged: bool,
    damping: f64,
}

struct GradientOnlyAggregate {
    gradient_values: Vec<f64>,
    gradient_subjects: Vec<SubjectGradientContribution>,
    unconverged_subjects: Vec<SubjectId>,
    damped_subjects: Vec<SubjectId>,
    weight: Option<PopulationMixtureAdjointWeightBlock>,
}

/// Sums per-subject mixture gradients and, for `MixtureWeights::Fit`, chains the natural weight
/// gradient (and each subject's own) through the additive-log-ratio simplex chart. The one
/// aggregation both gradient-only entry points use, so they cannot disagree on the chart chain.
fn aggregate_gradient_only(
    mixture: &PopulationMixture,
    theta_dim: usize,
    order: ReductionOrder,
    subjects: &[GradientOnlySubject<'_>],
) -> Result<GradientOnlyAggregate> {
    let num_classes = mixture.classes.len();
    let mut gradient_values = Accumulator::vector(order, theta_dim);
    let mut gradient_subjects = Vec::with_capacity(subjects.len());
    let mut unconverged_subjects = Vec::new();
    let mut damped_subjects = Vec::new();
    let mut weight_gradient_natural = Accumulator::vector(order, num_classes);

    for part in subjects {
        gradient_values.add_slice(part.gradient);
        weight_gradient_natural.add_slice(part.weight_gradient);
        gradient_subjects.push(SubjectGradientContribution {
            subject: part.subject.clone(),
            values: part.gradient.to_vec(),
        });
        if !part.converged {
            unconverged_subjects.push(part.subject.clone());
        }
        if part.damping > 0.0 {
            damped_subjects.push(part.subject.clone());
        }
    }
    let (gradient_values, weight_gradient_natural) =
        (gradient_values.finish(), weight_gradient_natural.finish());

    let weight = if matches!(mixture.weights, MixtureWeights::Fit { .. }) {
        let simplex =
            mantra_manifolds::ProbabilitySimplexPoint::new(mixture.weights.values().to_vec())?;
        let jacobian = simplex.coordinate_jacobian()?;
        let free_dim = num_classes - 1;

        let mut phi_gradient = vec![0.0; free_dim];
        for (class_index, weight_gradient) in weight_gradient_natural.iter().enumerate() {
            for (a, phi) in phi_gradient.iter_mut().enumerate() {
                *phi += weight_gradient * jacobian[class_index][a];
            }
        }

        let subject_scores: Vec<SubjectMixtureWeightGradientContribution> = subjects
            .iter()
            .map(|part| {
                let mut phi_score = vec![0.0; free_dim];
                for (class_index, weight_gradient) in part.weight_gradient.iter().enumerate() {
                    for (a, phi) in phi_score.iter_mut().enumerate() {
                        *phi += weight_gradient * jacobian[class_index][a];
                    }
                }
                SubjectMixtureWeightGradientContribution {
                    subject: part.subject.clone(),
                    values: phi_score,
                }
            })
            .collect();

        Some(PopulationMixtureAdjointWeightBlock {
            gradient: phi_gradient,
            subject_scores,
        })
    } else {
        None
    };

    Ok(GradientOnlyAggregate {
        gradient_values,
        gradient_subjects,
        unconverged_subjects,
        damped_subjects,
        weight,
    })
}

/// The gradient-only class-marginalized adaptive Gauss-Hermite result (issue #252): the
/// finite-mixture score identity `sum_k P_ik g_ik` over each class's adaptive gradient, evaluated
/// with first-order node blocks, with the fitted-weight gradient and every class's mode
/// sensitivity. It forms no Hessian (and so no Louis term); a caller that needs curvature uses
/// [`population_mixture_agq_nll_closure_with_sensitivities_cached`].
#[derive(Debug, Clone)]
pub struct PopulationMixtureAgqGradient {
    pub gradient: PopulationGradientDecomposition,
    pub unconverged_subjects: Vec<SubjectId>,
    pub weight: Option<PopulationMixtureAdjointWeightBlock>,
}

/// [`PopulationMixtureAgqGradient`] plus each class's mode sensitivity and accepted mode, for the
/// eta predictor (see the Laplace twin).
#[allow(clippy::type_complexity)]
pub fn population_mixture_agq_nll_gradient_with_sensitivities_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    spec: impl Into<AgqSpec>,
    cache: Option<&MixtureModeCache>,
) -> Result<(
    PopulationMixtureAgqGradient,
    std::collections::BTreeMap<SemanticId, SubjectSensitivityMap>,
    std::collections::BTreeMap<SemanticId, std::collections::BTreeMap<SubjectId, Vec<f64>>>,
)> {
    const ENTRY: &str = "population_mixture_agq_nll_gradient_with_sensitivities_cached";
    let spec: AgqSpec = spec.into();
    mantra_engine::reject_adaptive_quadrature_scope(model, policy, ENTRY)?;
    let mixture = model.population_mixture.as_ref().ok_or_else(|| {
        MantraError::Unsupported(format!("{ENTRY} needs a population_mixture-bearing plan"))
    })?;
    let grid = QuadratureGrid::plan(
        spec.nodes_per_dimension,
        model.eta_dimension(),
        policy.max_quadrature_points_per_subject,
    )?;
    let rule = AgqRule::cached(spec.nodes_per_dimension)?;
    let marginal: Marginal<'_> = Some((&grid, &rule, spec.grid_factor));
    let names = theta_parameter_names(model);
    let theta_dim = names.len();

    let evaluate_all = || -> Result<Vec<(SubjectId, SubjectMixtureClosure)>> {
        mantra_exec::try_map(
            mantra_exec::Axis::Subject,
            &population.subjects,
            |subject| {
                let closure = subject_mixture_closure(
                    model, mixture, subject, policy, theta_dim, cache, marginal, false,
                )?;
                Ok((subject.subject.clone(), closure))
            },
        )
    };
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, evaluate_all)??;

    let parts: Vec<GradientOnlySubject<'_>> = results
        .iter()
        .map(|(subject, closure)| GradientOnlySubject {
            subject,
            gradient: &closure.gradient,
            weight_gradient: &closure.weight_gradient,
            converged: closure.converged,
            damping: closure.damping,
        })
        .collect();
    let GradientOnlyAggregate {
        gradient_values,
        gradient_subjects,
        unconverged_subjects,
        weight,
        ..
    } = aggregate_gradient_only(mixture, theta_dim, policy.execution.reduction(), &parts)?;

    let name =
        mantra_model::ApproximationKind::AdaptiveGaussHermite(spec).declared_objective_name();
    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind: PopulationGradientKind::PopulationMixtureAgqNllGradient,
            parameters: names,
            chart: "log-positive (fixed effects, residual parameters); log-cholesky (Omega)"
                .to_string(),
            expectation: format!(
                "none - exact total derivative of the class-marginalized (population_mixture) \
{name} NLL objective at the realized data and current theta"
            ),
            random_effect_treatment: "each class's own conditional mode differentiated exactly via \
the implicit function theorem, identically to a non-mixture plan, with quadrature inside each class \
marginal; the discrete class assignment is marginalized via the posterior-weighted finite-mixture \
score identity (not a continuous random effect, and not treated as one); gradient only, evaluated \
with first-order node blocks"
                .to_string(),
            observation_model: observation_model_label(model),
            censoring_treatment: "BLQ/M3 likelihood contribution included via the declared \
conditional likelihood, per class; not separately decomposed by record for this operator"
                .to_string(),
            missing_treatment: "excluded from the likelihood; not separately decomposed by record \
for this operator"
                .to_string(),
            values: gradient_values,
        },
        subjects: gradient_subjects,
    };

    let mut sensitivities: std::collections::BTreeMap<SemanticId, SubjectSensitivityMap> = mixture
        .classes
        .iter()
        .map(|class| (class.id.clone(), SubjectSensitivityMap::new()))
        .collect();
    let mut eta_hats: std::collections::BTreeMap<
        SemanticId,
        std::collections::BTreeMap<SubjectId, Vec<f64>>,
    > = mixture
        .classes
        .iter()
        .map(|class| (class.id.clone(), std::collections::BTreeMap::new()))
        .collect();
    for (subject_id, subject_closure) in &results {
        for (class, (eta_hat, sensitivity)) in subject_closure
            .classes
            .iter()
            .map(|&k| &mixture.classes[k])
            .zip(
                subject_closure
                    .per_class_eta_hat
                    .iter()
                    .zip(&subject_closure.per_class_sensitivity),
            )
        {
            eta_hats
                .get_mut(&class.id)
                .expect("populated above from mixture.classes")
                .insert(subject_id.clone(), eta_hat.clone());
            sensitivities
                .get_mut(&class.id)
                .expect("populated above from mixture.classes")
                .insert(subject_id.clone(), sensitivity.clone());
        }
    }

    Ok((
        PopulationMixtureAgqGradient {
            gradient,
            unconverged_subjects,
            weight,
        },
        sensitivities,
        eta_hats,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, EventKind, EventRecord};
    use mantra_engine::evaluate_subject_seeded;
    use mantra_manifolds::SpdPoint;
    use mantra_model::{load_model_package, Expression, MixtureConditionTarget};
    use mantra_types::SemanticId;

    /// The standard oral one-compartment fixture, with `CL_i` rewritten to a `mixture_condition`
    /// picking a very different clearance per class, and a 2-class `population_mixture` declared
    /// — mirrors `mantra_engine`'s own `mixture_fixture()` test helper (issue #175).
    fn mixture_fixture() -> ExecutableModelPlan {
        mixture_package()
            .compile()
            .expect("mixture fixture compiles")
    }

    fn mixture_package() -> mantra_model::ModelPackage {
        use mantra_model::MixtureClass;
        let mut package = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package;
        package.scientific_model.population_mixture = Some(PopulationMixture {
            id: SemanticId("COHORT".into()),
            classes: vec![
                MixtureClass {
                    id: SemanticId("SLOW".into()),
                    random_effect_covariance_overrides: std::collections::BTreeMap::new(),
                    random_effect_covariance_cholesky_overrides: Default::default(),
                },
                MixtureClass {
                    id: SemanticId("FAST".into()),
                    random_effect_covariance_overrides: std::collections::BTreeMap::new(),
                    random_effect_covariance_cholesky_overrides: Default::default(),
                },
            ],
            weights: MixtureWeights::Fixed {
                values: vec![0.5, 0.5],
            },
        });
        package.scientific_model.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                Expression::MixtureCondition {
                    target: Box::new(MixtureConditionTarget {
                        mixture: SemanticId("COHORT".into()),
                        equal_to: Some(SemanticId("SLOW".into())),
                        not_equal_to: None,
                    }),
                    then: Box::new(Expression::Constant { value: 2.0 }),
                    otherwise: Box::new(Expression::Constant { value: 8.0 }),
                },
                Expression::Exp {
                    arg: Box::new(Expression::RandomEffect {
                        id: SemanticId("ETA_CL".into()),
                    }),
                },
            ],
        };
        package
    }

    /// Two richly observed subjects (enough timepoints to identify all three random effects, so
    /// each class's conditional-mode search has one well-conditioned mode rather than a nearly
    /// flat/degenerate landscape that a warm-started re-solve could wander away from) with
    /// different dose/observation patterns, so the population gradient/Hessian isn't just one
    /// subject's contribution doubled — a real test of the additive aggregation.
    fn mixture_population() -> SegmentedPopulation {
        let mut records = vec![EventRecord {
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::ExtravascularDose { amount: 100.0 },
        }];
        for (i, (time, value)) in [
            (0.5, 3.0_f64),
            (1.0, 4.2),
            (2.0, 3.6),
            (4.0, 1.9),
            (8.0, 0.5),
        ]
        .into_iter()
        .enumerate()
        {
            records.push(EventRecord {
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value },
            });
        }
        records.push(EventRecord {
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s2".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::ExtravascularDose { amount: 150.0 },
        });
        for (i, (time, value)) in [
            (0.5, 4.0_f64),
            (1.5, 5.5),
            (3.0, 4.0),
            (6.0, 1.6),
            (10.0, 0.4),
        ]
        .into_iter()
        .enumerate()
        {
            records.push(EventRecord {
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s2".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value },
            });
        }
        compile_events(&records).unwrap()
    }

    /// Just subject `s1`'s own records from [`mixture_population`] — an independent, one-subject
    /// population for the per-subject weight-score FD oracle below. Because the marginal NLL is
    /// additive across subjects and each subject's own posterior/gradient never depends on any
    /// other subject, `s1`'s contribution computed here must equal `s1`'s contribution when the
    /// full two-subject `mixture_population()` is used instead — a property the sum-consistency
    /// test also checks directly.
    fn single_subject_mixture_population() -> SegmentedPopulation {
        let mut records = vec![EventRecord {
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::ExtravascularDose { amount: 100.0 },
        }];
        for (i, (time, value)) in [
            (0.5, 3.0_f64),
            (1.0, 4.2),
            (2.0, 3.6),
            (4.0, 1.9),
            (8.0, 0.5),
        ]
        .into_iter()
        .enumerate()
        {
            records.push(EventRecord {
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value },
            });
        }
        compile_events(&records).unwrap()
    }

    /// Rebuilds `model` at `theta = [fixed_log; residual_log; omega_log_cholesky]` — mirrors
    /// `crate::tests::apply_theta`, duplicated here since it's test-only and this module has no
    /// held-parameter/replica cases to share the more general machinery for.
    fn apply_theta(model: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_ids().len();
        let free_dim = model.omega_free_dimension();
        let (fixed_log, rest) = theta.split_at(p);
        let (residual_log, omega_coordinates) = rest.split_at(r);
        let updated = model
            .with_fixed_log_coordinates(fixed_log)
            .unwrap()
            .with_residual_log_coordinates(residual_log)
            .unwrap();
        let free_omega = SpdPoint::from_coordinates(free_dim, omega_coordinates)
            .unwrap()
            .into_matrix();
        let omega = model.expand_omega_like(&free_omega);
        updated.with_omega(&omega).unwrap()
    }

    fn theta_coordinates(model: &ExecutableModelPlan) -> Vec<f64> {
        let mut theta = model.fixed_log_coordinates();
        theta.extend(model.residual_log_coordinates());
        theta.extend(
            model
                .free_omega_chart_point()
                .unwrap()
                .coordinates()
                .unwrap(),
        );
        theta
    }

    /// Independent oracle: the TRUE class-marginalized population objective, read straight from
    /// `evaluate_subject_seeded` (which dispatches to `evaluate_subject_seeded_mixture` and never
    /// touches this module's own closed-form combination) at every perturbed theta.
    fn population_marginal_laplace_nll(
        model: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        policy: &RuntimePolicy,
    ) -> f64 {
        population
            .subjects
            .iter()
            .map(|subject| {
                evaluate_subject_seeded(model, subject, policy, None)
                    .unwrap()
                    .laplace_nll
            })
            .sum()
    }

    #[test]
    fn population_mixture_gradient_matches_finite_difference_oracle() {
        let model = mixture_fixture();
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        assert!(
            closure.unconverged_subjects.is_empty(),
            "unconverged subjects: {:?}",
            closure.unconverged_subjects
        );

        let theta0 = theta_coordinates(&model);
        let objective = |plan: &ExecutableModelPlan| {
            population_marginal_laplace_nll(plan, &population, &policy)
        };

        let h = 1e-4;
        for c in 0..theta0.len() {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (objective(&apply_theta(&model, &plus))
                - objective(&apply_theta(&model, &minus)))
                / (2.0 * h);
            let analytic = closure.gradient.gradient.values[c];
            assert!(
                (analytic - fd).abs() < 1e-2 * fd.abs().max(1.0),
                "c={c}: analytic={analytic}, fd={fd}"
            );
        }
    }

    #[test]
    fn population_mixture_hessian_matches_finite_difference_oracle() {
        let model = mixture_fixture();
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        assert!(
            closure.unconverged_subjects.is_empty(),
            "unconverged subjects: {:?}",
            closure.unconverged_subjects
        );
        let hessian = &closure.hessian;

        let theta0 = theta_coordinates(&model);
        let objective = |plan: &ExecutableModelPlan| {
            population_marginal_laplace_nll(plan, &population, &policy)
        };
        let center = objective(&model);

        let h = 1e-3;
        for c in 0..theta0.len() {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (objective(&apply_theta(&model, &plus)) - 2.0 * center
                + objective(&apply_theta(&model, &minus)))
                / (h * h);
            let analytic = hessian.information.values[c][c];
            assert!(
                (analytic - fd).abs() < 3e-1 * fd.abs().max(1.0),
                "diag c={c}: analytic={analytic}, fd={fd}"
            );
        }

        // A representative mixed partial (fixed effect vs. Omega) via a mixed central-difference
        // stencil.
        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_ids().len();
        let (a, b) = (0usize, p + r);
        let h2 = 2e-3;
        let mixed = {
            let mut pp = theta0.clone();
            let mut pm = theta0.clone();
            let mut mp = theta0.clone();
            let mut mm = theta0.clone();
            pp[a] += h2;
            pp[b] += h2;
            pm[a] += h2;
            pm[b] -= h2;
            mp[a] -= h2;
            mp[b] += h2;
            mm[a] -= h2;
            mm[b] -= h2;
            (objective(&apply_theta(&model, &pp))
                - objective(&apply_theta(&model, &pm))
                - objective(&apply_theta(&model, &mp))
                + objective(&apply_theta(&model, &mm)))
                / (4.0 * h2 * h2)
        };
        assert!(
            (hessian.information.values[a][b] - mixed).abs() < 3e-1 * mixed.abs().max(1.0),
            "mixed ({a},{b}): analytic={}, fd={mixed}",
            hessian.information.values[a][b]
        );

        let n = theta0.len();
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (hessian.information.values[i][j] - hessian.information.values[j][i]).abs()
                        < 1e-8,
                    "hessian not symmetric at [{i}][{j}]"
                );
            }
        }
    }

    trait FitWeightsForTest {
        fn with_fit_weights_for_test(self, initial: Vec<f64>) -> Self;
    }

    impl FitWeightsForTest for ExecutableModelPlan {
        fn with_fit_weights_for_test(mut self, initial: Vec<f64>) -> Self {
            self.population_mixture.as_mut().unwrap().weights = MixtureWeights::Fit { initial };
            self
        }
    }

    /// A mixture whose FAST class declares its own Omega (issue #260): the marginal objective
    /// then depends on the plan's base Omega only through the SLOW class.
    fn mixture_fixture_with_fast_omega_override() -> ExecutableModelPlan {
        let mut package = mixture_package();
        package
            .scientific_model
            .population_mixture
            .as_mut()
            .unwrap()
            .classes[1]
            .random_effect_covariance_overrides
            .insert(
                SemanticId("IIV".into()),
                vec![
                    vec![0.25, 0.02, 0.0],
                    vec![0.02, 0.20, 0.0],
                    vec![0.0, 0.0, 0.30],
                ],
            );
        package.compile().expect("override fixture compiles")
    }

    /// Issue #260: with an Omega override on one class the marginal objective depends on the
    /// plan's base Omega only through the non-overridden class. The class-marginalized gradient
    /// must match a finite difference of the *true* objective (read from `evaluate_subject_seeded`,
    /// which never touches this module) on every coordinate — before the fix, the six Omega rows
    /// differentiated the override matrix instead and disagreed in sign and size — and its Hessian
    /// must match a central difference of that same analytic gradient.
    #[test]
    fn population_mixture_with_omega_override_matches_finite_difference_oracle() {
        let model = mixture_fixture_with_fast_omega_override();
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        let closure_at = |plan: &ExecutableModelPlan| {
            population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                plan,
                &population,
                &policy,
                None,
            )
            .unwrap()
        };
        let closure = closure_at(&model);
        assert!(closure.unconverged_subjects.is_empty());
        let theta0 = theta_coordinates(&model);
        let objective = |plan: &ExecutableModelPlan| {
            population_marginal_laplace_nll(plan, &population, &policy)
        };
        let shifted = |c: usize, delta: f64| {
            let mut theta = theta0.clone();
            theta[c] += delta;
            apply_theta(&model, &theta)
        };
        let h = 1e-4;
        let mut omega_gradient_norm = 0.0_f64;
        let p_plus_r = theta0.len() - model.omega_coordinate_dimension();
        for c in 0..theta0.len() {
            let fd = (objective(&shifted(c, h)) - objective(&shifted(c, -h))) / (2.0 * h);
            let analytic = closure.gradient.gradient.values[c];
            assert!(
                (analytic - fd).abs() < 1e-4 * fd.abs().max(1.0),
                "gradient c={c}: analytic={analytic}, fd={fd}"
            );
            if c >= p_plus_r {
                omega_gradient_norm += analytic * analytic;
            }
        }
        // Not vacuous: the SLOW class still feels the base Omega.
        assert!(omega_gradient_norm.sqrt() > 1e-3);

        let hessian = &closure.hessian.information.values;
        for c in 0..theta0.len() {
            let plus = closure_at(&shifted(c, h)).gradient.gradient.values;
            let minus = closure_at(&shifted(c, -h)).gradient.gradient.values;
            for (row, ((a, b), analytic_row)) in plus.iter().zip(&minus).zip(hessian).enumerate() {
                let fd = (a - b) / (2.0 * h);
                assert!(
                    (analytic_row[c] - fd).abs() < 1e-3 * fd.abs().max(1.0),
                    "hessian [{row}][{c}]: analytic={}, fd of gradient={fd}",
                    analytic_row[c]
                );
            }
        }
    }

    /// Issue #260: the `ImplicitAdjoint` gradient must agree with the dense closure under an
    /// override (both mask the overridden class; the finite-difference test above is the
    /// independent oracle for the dense one).
    #[test]
    fn population_mixture_adjoint_gradient_matches_dense_closure_with_omega_override() {
        let model = mixture_fixture_with_fast_omega_override();
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        let dense = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        let adjoint = population_mixture_laplace_nll_implicit_adjoint_gradient_cached(
            &model,
            &population,
            &policy,
        )
        .unwrap();
        for (c, (a, d)) in adjoint
            .gradient
            .gradient
            .values
            .iter()
            .zip(&dense.gradient.gradient.values)
            .enumerate()
        {
            assert!((a - d).abs() < 1e-6 * d.abs().max(1.0), "c={c}: {a} vs {d}");
        }
    }

    /// Issue #260: the per-class shares sum to the marginal Hessian, the expected class counts sum
    /// to the subject count, and an overridden class's share has no base-Omega rows or columns —
    /// while the non-overridden class's share does.
    #[test]
    fn population_mixture_class_contributions_sum_to_the_hessian() {
        let model = mixture_fixture_with_fast_omega_override();
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        assert_eq!(closure.class_contributions.len(), 2);
        let hessian = &closure.hessian.information.values;
        let theta_dim = hessian.len();
        for (a, row) in hessian.iter().enumerate() {
            for (b, reference) in row.iter().enumerate() {
                let total: f64 = closure
                    .class_contributions
                    .iter()
                    .map(|class| class.values[a][b])
                    .sum();
                assert!(
                    (total - reference).abs() < 1e-9 * reference.abs().max(1.0),
                    "[{a}][{b}]: classes sum to {total}, hessian is {reference}"
                );
            }
        }
        let expected: f64 = closure
            .class_contributions
            .iter()
            .map(|class| class.expected_subjects)
            .sum();
        assert!((expected - population.subjects.len() as f64).abs() < 1e-9);

        // Class order is declaration order: SLOW (no override), FAST (override). The Louis term
        // lets even the FAST share couple Omega to the other coordinates only through the
        // between-class deviation, but its pure Omega-Omega *curvature* part is zero, so the FAST
        // share's Omega diagonal is the (non-positive) between-class correction alone.
        let omega = (theta_dim - model.omega_coordinate_dimension())..theta_dim;
        let fast = &closure.class_contributions[1].values;
        let slow = &closure.class_contributions[0].values;
        for c in omega.clone() {
            assert!(
                fast[c][c] <= 1e-12,
                "FAST omega diagonal {c} = {}",
                fast[c][c]
            );
        }
        assert!(omega.clone().any(|c| slow[c][c] > 1e-6));
    }

    /// Issue #260: with fitted weights, the weight-augmented decomposition carries the exact weight
    /// block, per-subject shares that sum to the total, and is symmetric; with fixed weights it is
    /// the plain theta Hessian (no coordinate is invented for a held weight).
    #[test]
    fn mixture_hessian_with_weight_coordinates_extends_and_decomposes_exactly() {
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        let mut model = mixture_fixture_with_fast_omega_override();
        let fixed = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        let unchanged =
            mixture_hessian_with_weight_coordinates(&model, &population, &fixed).unwrap();
        assert_eq!(
            unchanged.information.values,
            fixed.hessian.information.values
        );
        assert!(mixture_weight_coordinate_names(&model).is_empty());

        model = model.with_fit_weights_for_test(vec![0.35, 0.65]);
        let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        let theta_dim = closure.hessian.information.values.len();
        let augmented =
            mixture_hessian_with_weight_coordinates(&model, &population, &closure).unwrap();
        let n = theta_dim + 1;
        assert_eq!(augmented.information.values.len(), n);
        assert_eq!(
            augmented.information.parameters.last().unwrap(),
            "mixture_weight_log_ratio_SLOW_vs_FAST"
        );
        let weight = closure.weight.as_ref().unwrap();
        assert_eq!(
            augmented.information.values[theta_dim][theta_dim],
            weight.hessian[0][0]
        );
        for c in 0..theta_dim {
            assert_eq!(
                augmented.information.values[theta_dim][c],
                weight.theta_cross[0][c]
            );
            assert_eq!(
                augmented.information.values[c][theta_dim],
                weight.theta_cross[0][c]
            );
            for d in 0..theta_dim {
                assert_eq!(
                    augmented.information.values[c][d],
                    closure.hessian.information.values[c][d]
                );
            }
        }
        for a in 0..n {
            for b in 0..n {
                let total: f64 = augmented
                    .subjects
                    .iter()
                    .map(|subject| subject.values[a][b])
                    .sum();
                let reference = augmented.information.values[a][b];
                assert!(
                    (total - reference).abs() < 1e-9 * reference.abs().max(1.0),
                    "subjects sum to {total} at [{a}][{b}], total is {reference}"
                );
                assert!((reference - augmented.information.values[b][a]).abs() < 1e-9);
            }
        }
        assert!(augmented
            .records
            .iter()
            .all(|record| record.values.len() == n));
    }

    /// Issue #175's `eta_predictor` extension: a `MixtureModeCache` only changes which seed each
    /// class's conditional-mode search starts from, never the analytic answer at convergence — the
    /// gradient/Hessian from a call seeded with every class's own already-converged `eta_hat` must
    /// match the from-cold-start baseline to tight tolerance (this is a warm-start optimization, not
    /// a different derivation).
    #[test]
    fn population_mixture_cache_only_changes_warm_start_not_the_answer() {
        let model = mixture_fixture();
        let population = mixture_population();
        let policy = RuntimePolicy::default();

        let baseline = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();

        let (_, _, eta_hat) =
            population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
                &model, &population, &policy, None,
            )
            .unwrap();
        let mut cache = MixtureModeCache::new();
        for (class_id, class_eta_hat) in eta_hat {
            let class_cache = cache.class_mut(&class_id);
            for (subject, eta) in class_eta_hat {
                class_cache.record(subject, eta);
            }
        }

        let warm = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            Some(&cache),
        )
        .unwrap();

        for (c, (a, b)) in baseline
            .gradient
            .gradient
            .values
            .iter()
            .zip(&warm.gradient.gradient.values)
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-9 * a.abs().max(1.0),
                "gradient c={c} changed by warm start: cold={a}, warm={b}"
            );
        }
        for (i, (row_a, row_b)) in baseline
            .hessian
            .information
            .values
            .iter()
            .zip(&warm.hessian.information.values)
            .enumerate()
        {
            for (j, (a, b)) in row_a.iter().zip(row_b).enumerate() {
                assert!(
                    (a - b).abs() < 1e-9 * a.abs().max(1.0),
                    "hessian [{i}][{j}] changed by warm start: cold={a}, warm={b}"
                );
            }
        }
    }

    /// Per-class `eta_hat`/`eta_theta_sensitivity` returned by the sensitivities-cached function
    /// must match a direct, independently-constructed call to the same non-mixture closure on that
    /// one bound class — confirming the population-level plumbing (issue #175) only re-keys
    /// quantities `subject_mixture_closure` already computes, without transforming them.
    #[test]
    fn population_mixture_sensitivities_match_direct_per_class_closure() {
        let model = mixture_fixture();
        let mixture = model.population_mixture.as_ref().unwrap();
        let population = mixture_population();
        let policy = RuntimePolicy::default();

        let (_, sensitivities, eta_hat) =
            population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
                &model, &population, &policy, None,
            )
            .unwrap();

        for class in &mixture.classes {
            let class_model = bind_mixture_class(&model, class).unwrap();
            let class_precomputed = OmegaPrecomputedDerivatives::for_omega(&class_model).unwrap();
            for subject in &population.subjects {
                let direct =
                    subject_laplace_implicit_function_theorem_closure_with_precomputed_cached(
                        &class_model,
                        subject,
                        &policy,
                        &class_precomputed,
                        None,
                    )
                    .unwrap();

                let expected_eta = &eta_hat[&class.id][&subject.subject];
                for (a, b) in direct.eta_hat.iter().zip(expected_eta) {
                    assert!(
                        (a - b).abs() < 1e-6,
                        "class {}, subject {}: eta_hat mismatch: direct={a}, plumbed={b}",
                        class.id.0,
                        subject.subject.0
                    );
                }

                let expected_sensitivity = &sensitivities[&class.id][&subject.subject];
                for (row_a, row_b) in direct
                    .eta_theta_sensitivity
                    .iter()
                    .zip(expected_sensitivity)
                {
                    for (a, b) in row_a.iter().zip(row_b) {
                        assert!(
                            (a - b).abs() < 1e-6 * a.abs().max(1.0),
                            "class {}, subject {}: sensitivity mismatch: direct={a}, plumbed={b}",
                            class.id.0,
                            subject.subject.0
                        );
                    }
                }
            }
        }
    }

    /// Rebuilds `model` at both `theta` (as [`apply_theta`]) and mixture weights `phi` (the
    /// additive-log-ratio chart coordinates `ProbabilitySimplexPoint::from_coordinates` decodes).
    fn apply_theta_and_weights(
        model: &ExecutableModelPlan,
        theta: &[f64],
        phi: &[f64],
        num_classes: usize,
    ) -> ExecutableModelPlan {
        let mut updated = apply_theta(model, theta);
        let point =
            mantra_manifolds::ProbabilitySimplexPoint::from_coordinates(num_classes, phi).unwrap();
        updated.population_mixture.as_mut().unwrap().weights = MixtureWeights::Fit {
            initial: point.probabilities,
        };
        updated
    }

    /// Issue #175: `MixtureWeights::Fit`'s weight-block gradient/Hessian (chained through
    /// `ProbabilitySimplexPoint`'s additive-log-ratio chart) against an independent oracle —
    /// `evaluate_subject_seeded`'s own true class-marginalized value, read at a perturbed weight
    /// point via `mixture.weights.values()` (which reads `Fit`'s `initial` exactly like `Fixed`'s
    /// `values`, so this exercises no special-cased evaluation path). Starts from an intentionally
    /// asymmetric weight point (0.35/0.65, not 0.5/0.5) so the gradient isn't trivially zero by
    /// symmetry.
    #[test]
    fn population_mixture_weight_gradient_hessian_and_cross_term_match_finite_difference_oracle() {
        let mut model = mixture_fixture();
        let initial_weights = vec![0.35, 0.65];
        model.population_mixture.as_mut().unwrap().weights = MixtureWeights::Fit {
            initial: initial_weights.clone(),
        };
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        let num_classes = 2;

        let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        let weight = closure
            .weight
            .as_ref()
            .expect("MixtureWeights::Fit produces a weight block");

        let theta0 = theta_coordinates(&model);
        let phi0 = mantra_manifolds::ProbabilitySimplexPoint::new(initial_weights)
            .unwrap()
            .coordinates()
            .unwrap();
        assert_eq!(phi0.len(), 1, "2 classes -> 1 free simplex coordinate");
        let objective = |theta: &[f64], phi: &[f64]| {
            population_marginal_laplace_nll(
                &apply_theta_and_weights(&model, theta, phi, num_classes),
                &population,
                &policy,
            )
        };

        let h = 1e-4;
        for a in 0..phi0.len() {
            let mut plus = phi0.clone();
            let mut minus = phi0.clone();
            plus[a] += h;
            minus[a] -= h;
            let fd = (objective(&theta0, &plus) - objective(&theta0, &minus)) / (2.0 * h);
            let analytic = weight.gradient[a];
            assert!(
                (analytic - fd).abs() < 1e-2 * fd.abs().max(1.0),
                "phi gradient a={a}: analytic={analytic}, fd={fd}"
            );
        }

        let center = objective(&theta0, &phi0);
        let h2 = 1e-3;
        for a in 0..phi0.len() {
            let mut plus = phi0.clone();
            let mut minus = phi0.clone();
            plus[a] += h2;
            minus[a] -= h2;
            let fd =
                (objective(&theta0, &plus) - 2.0 * center + objective(&theta0, &minus)) / (h2 * h2);
            let analytic = weight.hessian[a][a];
            assert!(
                (analytic - fd).abs() < 3e-1 * fd.abs().max(1.0),
                "phi hessian a={a}: analytic={analytic}, fd={fd}"
            );
        }

        // Mixed partial: phi[0] against theta coordinate 0 (a fixed effect).
        let h3 = 2e-3;
        let mixed = {
            let mut theta_plus = theta0.clone();
            let mut theta_minus = theta0.clone();
            theta_plus[0] += h3;
            theta_minus[0] -= h3;
            let mut phi_plus = phi0.clone();
            let mut phi_minus = phi0.clone();
            phi_plus[0] += h3;
            phi_minus[0] -= h3;
            (objective(&theta_plus, &phi_plus)
                - objective(&theta_plus, &phi_minus)
                - objective(&theta_minus, &phi_plus)
                + objective(&theta_minus, &phi_minus))
                / (4.0 * h3 * h3)
        };
        assert!(
            (weight.theta_cross[0][0] - mixed).abs() < 3e-1 * mixed.abs().max(1.0),
            "weight-theta cross (0,0): analytic={}, fd={mixed}",
            weight.theta_cross[0][0]
        );
    }

    /// Issue #175's weight-block BHHH metric needs `PopulationMixtureWeightBlock::subject_scores`
    /// to actually decompose `gradient` — a pure elementwise-sum check, not an FD oracle (that's
    /// the next test), but the one most likely to catch an indexing bug in the per-subject pass.
    #[test]
    fn population_mixture_weight_subject_scores_sum_to_the_population_gradient() {
        let mut model = mixture_fixture();
        model.population_mixture.as_mut().unwrap().weights = MixtureWeights::Fit {
            initial: vec![0.35, 0.65],
        };
        let population = mixture_population();
        let policy = RuntimePolicy::default();

        let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        let weight = closure
            .weight
            .as_ref()
            .expect("MixtureWeights::Fit produces a weight block");
        assert_eq!(weight.subject_scores.len(), population.subjects.len());

        let mut summed = vec![0.0; weight.gradient.len()];
        for contribution in &weight.subject_scores {
            assert_eq!(contribution.values.len(), weight.gradient.len());
            for (total, value) in summed.iter_mut().zip(&contribution.values) {
                *total += value;
            }
        }
        for (a, (total, expected)) in summed.iter().zip(&weight.gradient).enumerate() {
            assert!(
                (total - expected).abs() < 1e-10,
                "phi gradient sum mismatch at a={a}: summed subject scores={total}, population \
gradient={expected}"
            );
        }
    }

    /// Independent per-subject oracle for `subject_scores`: on a **one-subject** population,
    /// finite-difference *that subject's own* marginal NLL term in `phi` directly (the same
    /// FD-oracle pattern `population_mixture_weight_gradient_hessian_and_cross_term_match_finite_difference_oracle`
    /// already uses at the population level, restricted to one subject) — a genuinely independent
    /// check, not a weaker "doesn't panic" test, and distinct from the sum-consistency check above
    /// (which would pass even if every per-subject score were wrong in the same way).
    #[test]
    fn population_mixture_subject_weight_score_matches_independent_single_subject_finite_difference_oracle(
    ) {
        let mut model = mixture_fixture();
        let initial_weights = vec![0.35, 0.65];
        model.population_mixture.as_mut().unwrap().weights = MixtureWeights::Fit {
            initial: initial_weights.clone(),
        };
        let population = single_subject_mixture_population();
        let policy = RuntimePolicy::default();
        let num_classes = 2;

        let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        let weight = closure
            .weight
            .as_ref()
            .expect("MixtureWeights::Fit produces a weight block");
        assert_eq!(weight.subject_scores.len(), 1);
        let subject_score = &weight.subject_scores[0].values;

        // On a one-subject population, that subject's own score must equal the population
        // gradient exactly (it's the only contributor) — checked here as a sanity precondition
        // for treating `subject_score` and `weight.gradient` as the same FD target below.
        for (a, (subject_value, population_value)) in
            subject_score.iter().zip(&weight.gradient).enumerate()
        {
            assert!(
                (subject_value - population_value).abs() < 1e-10,
                "single-subject score should equal the population gradient at a={a}: \
subject={subject_value}, population={population_value}"
            );
        }

        let theta0 = theta_coordinates(&model);
        let phi0 = mantra_manifolds::ProbabilitySimplexPoint::new(initial_weights)
            .unwrap()
            .coordinates()
            .unwrap();
        assert_eq!(phi0.len(), 1, "2 classes -> 1 free simplex coordinate");
        let objective = |phi: &[f64]| {
            population_marginal_laplace_nll(
                &apply_theta_and_weights(&model, &theta0, phi, num_classes),
                &population,
                &policy,
            )
        };

        let h = 1e-4;
        for a in 0..phi0.len() {
            let mut plus = phi0.clone();
            let mut minus = phi0.clone();
            plus[a] += h;
            minus[a] -= h;
            let fd = (objective(&plus) - objective(&minus)) / (2.0 * h);
            let analytic = subject_score[a];
            assert!(
                (analytic - fd).abs() < 1e-2 * fd.abs().max(1.0),
                "subject phi score a={a}: analytic={analytic}, fd={fd}"
            );
        }
    }

    /// Issue #175: `population_mixture_laplace_nll_implicit_adjoint_gradient_cached` (the
    /// `ImplicitAdjoint` backend's mixture gradient) must agree with the already-FD-validated
    /// `FullImplicitClosure` mixture gradient — both are exact gradients of the identical
    /// class-marginalized objective, computed via genuinely different code paths (dense
    /// implicit-function-theorem closure per class vs. conditional-mode adjoint equation per
    /// class). A strong, independent cross-check beyond FD alone: a bug specific to one backend's
    /// own per-class gradient machinery would show up as a mismatch here even if that backend's
    /// own (nonexistent, for `ImplicitAdjoint`) FD test would have missed it.
    #[test]
    fn population_mixture_implicit_adjoint_gradient_matches_full_implicit_closure_gradient() {
        let model = mixture_fixture();
        let population = mixture_population();
        let policy = RuntimePolicy::default();

        let dense = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        let adjoint = population_mixture_laplace_nll_implicit_adjoint_gradient_cached(
            &model,
            &population,
            &policy,
        )
        .unwrap();

        assert_eq!(
            dense.gradient.gradient.values.len(),
            adjoint.gradient.gradient.values.len()
        );
        for (c, (dense_value, adjoint_value)) in dense
            .gradient
            .gradient
            .values
            .iter()
            .zip(&adjoint.gradient.gradient.values)
            .enumerate()
        {
            assert!(
                (dense_value - adjoint_value).abs() < 1e-6 * dense_value.abs().max(1.0),
                "theta gradient c={c}: FullImplicitClosure={dense_value}, ImplicitAdjoint={adjoint_value}"
            );
        }
    }

    /// The `MixtureWeights::Fit` analogue: the adjoint backend's phi-space weight gradient must
    /// also agree with the dense closure's own already-FD-validated weight gradient.
    #[test]
    fn population_mixture_implicit_adjoint_weight_gradient_matches_full_implicit_closure() {
        let mut model = mixture_fixture();
        model.population_mixture.as_mut().unwrap().weights = MixtureWeights::Fit {
            initial: vec![0.35, 0.65],
        };
        let population = mixture_population();
        let policy = RuntimePolicy::default();

        let dense = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        let adjoint = population_mixture_laplace_nll_implicit_adjoint_gradient_cached(
            &model,
            &population,
            &policy,
        )
        .unwrap();

        let dense_weight = dense.weight.as_ref().unwrap();
        let adjoint_weight = adjoint.weight.as_ref().unwrap();
        for (a, (dense_value, adjoint_value)) in dense_weight
            .gradient
            .iter()
            .zip(&adjoint_weight.gradient)
            .enumerate()
        {
            assert!(
                (dense_value - adjoint_value).abs() < 1e-6 * dense_value.abs().max(1.0),
                "phi gradient a={a}: FullImplicitClosure={dense_value}, ImplicitAdjoint={adjoint_value}"
            );
        }
    }

    #[test]
    fn population_mixture_adjoint_rejects_a_non_mixture_plan() {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        match population_mixture_laplace_nll_implicit_adjoint_gradient_cached(
            &model,
            &population,
            &policy,
        ) {
            Err(MantraError::Unsupported(_)) => {}
            other => panic!("expected an explicit rejection, got {other:?}"),
        }
    }

    #[test]
    fn population_mixture_rejects_a_non_mixture_plan() {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = mixture_population();
        let policy = RuntimePolicy::default();
        match population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &model,
            &population,
            &policy,
            None,
        ) {
            Err(MantraError::Unsupported(_)) => {}
            other => panic!("expected an explicit rejection, got {other:?}"),
        }
    }

    /// Issue #229: `population_mixture_laplace_nll_implicit_function_theorem_closure_batched_cached`
    /// dispatches several populations' subject evaluations in one rayon call instead of one call
    /// per population. Locks in the property the fix depends on: the batched call over N
    /// populations reproduces exactly what calling the single-population function N times, in
    /// order, gives -- at `num_threads: None`, `Some(1)`, and `Some(4)`.
    #[test]
    fn batched_matches_sequential_calls_across_thread_counts() {
        let model = mixture_fixture();
        let population = mixture_population();
        let populations = vec![population.clone(), population.clone(), population];

        for num_threads in [None, Some(1), Some(4)] {
            let policy = RuntimePolicy {
                num_threads,
                ..RuntimePolicy::default()
            };
            let sequential: Vec<(Vec<f64>, Vec<Vec<f64>>)> = populations
                .iter()
                .map(|population| {
                    let closure =
                        population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                            &model, population, &policy, None,
                        )
                        .unwrap();
                    (
                        closure.gradient.gradient.values,
                        closure.hessian.information.values,
                    )
                })
                .collect();
            let batched: Vec<(Vec<f64>, Vec<Vec<f64>>)> =
                population_mixture_laplace_nll_implicit_function_theorem_closure_batched_cached(
                    &model,
                    &populations,
                    &policy,
                    None,
                )
                .unwrap()
                .into_iter()
                .map(|result| {
                    let closure = result.unwrap();
                    (
                        closure.gradient.gradient.values,
                        closure.hessian.information.values,
                    )
                })
                .collect();
            assert_eq!(sequential, batched, "num_threads = {num_threads:?}");
        }
    }
}
