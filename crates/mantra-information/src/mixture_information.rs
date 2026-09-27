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

use rayon::prelude::*;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    bind_mixture_class, evaluate_subject_detailed_seeded, MixtureModeCache, SubjectModeCache,
};
use mantra_model::{ExecutableModelPlan, MixtureWeights, PopulationMixture, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId, SubjectId};

use crate::population_conditional_nll_closure::{
    subject_laplace_implicit_adjoint_gradient_with_precomputed_cached,
    subject_laplace_implicit_function_theorem_closure_with_precomputed_cached,
    theta_parameter_names, OmegaPrecomputedDerivatives, PopulationGradientDecomposition,
    PopulationGradientKind, PopulationGradientVector, SubjectGradientContribution,
    SubjectSensitivityMap,
};
use crate::{
    add_matrix, factorization_status, observation_model_label, subject_only_record_contributions,
    zero_matrix, InformationDecomposition, InformationKind, InformationMatrix,
    SubjectInformationContribution,
};

pub(crate) fn logsumexp(terms: &[f64]) -> f64 {
    let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    max + terms
        .iter()
        .map(|term| (term - max).exp())
        .sum::<f64>()
        .ln()
}

struct SubjectMixtureClosure {
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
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
}

/// Combines every class's own exact `theta`-gradient/Hessian for one subject via the
/// posterior-weighted finite-mixture identity (this module's own doc comment). `cache`, when
/// present, warm-starts each class's *first* conditional-mode search (`evaluate_subject_detailed_seeded`
/// below) from that class's own last-accepted `eta_hat` instead of cold-starting every outer
/// iteration (issue #175's `eta_predictor` extension also closes this pre-existing, predictor-
/// independent inefficiency: this closure previously had no cross-iteration warm start at all).
fn subject_mixture_closure(
    model: &ExecutableModelPlan,
    mixture: &PopulationMixture,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    theta_dim: usize,
    cache: Option<&MixtureModeCache>,
) -> Result<SubjectMixtureClosure> {
    let weights = mixture.weights.values();
    let mut nll = Vec::with_capacity(mixture.classes.len());
    let mut gradients: Vec<Vec<f64>> = Vec::with_capacity(mixture.classes.len());
    let mut hessians: Vec<Vec<Vec<f64>>> = Vec::with_capacity(mixture.classes.len());
    let mut per_class_eta_hat: Vec<Vec<f64>> = Vec::with_capacity(mixture.classes.len());
    let mut per_class_sensitivity: Vec<Vec<Vec<f64>>> = Vec::with_capacity(mixture.classes.len());
    let mut converged = true;
    let mut damping = 0.0_f64;

    for class in &mixture.classes {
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
        let class_precomputed = OmegaPrecomputedDerivatives::for_omega(&class_model)?;
        let closure = subject_laplace_implicit_function_theorem_closure_with_precomputed_cached(
            &class_model,
            subject,
            policy,
            &class_precomputed,
            Some(&warm_start),
        )?;
        if closure.gradient.len() != theta_dim {
            return Err(MantraError::Numerical(format!(
                "mixture class {} produced a theta gradient of dimension {}, expected {theta_dim}",
                class.id.0,
                closure.gradient.len()
            )));
        }
        converged = converged && evaluation.converged && closure.converged;
        damping = damping.max(closure.eta_hessian_damping);
        nll.push(evaluation.laplace_nll);
        per_class_eta_hat.push(evaluation.eta.clone());
        per_class_sensitivity.push(closure.eta_theta_sensitivity.clone());
        gradients.push(closure.gradient);
        hessians.push(closure.hessian);
    }

    let ln_terms: Vec<f64> = weights
        .iter()
        .zip(&nll)
        .map(|(weight, subject_nll)| weight.ln() - subject_nll)
        .collect();
    let log_marginal = logsumexp(&ln_terms);
    let posterior: Vec<f64> = ln_terms
        .iter()
        .map(|term| (term - log_marginal).exp())
        .collect();

    let mut g_bar = vec![0.0; theta_dim];
    for (probability, gradient) in posterior.iter().zip(&gradients) {
        for (total, value) in g_bar.iter_mut().zip(gradient) {
            *total += probability * value;
        }
    }

    let mut hessian = zero_matrix(theta_dim);
    for ((probability, class_hessian), class_gradient) in
        posterior.iter().zip(&hessians).zip(&gradients)
    {
        for a in 0..theta_dim {
            let da = class_gradient[a] - g_bar[a];
            for b in 0..theta_dim {
                let db = class_gradient[b] - g_bar[b];
                hessian[a][b] += probability * (class_hessian[a][b] - da * db);
            }
        }
    }

    // `P_ik / w_k` recurs in every weight-block formula below (this module's own doc comment).
    let posterior_over_weight: Vec<f64> =
        posterior.iter().zip(weights).map(|(p, w)| p / w).collect();
    let weight_gradient: Vec<f64> = posterior_over_weight.iter().map(|pw| -pw).collect();
    let k = weights.len();
    let mut weight_hessian = zero_matrix(k);
    for a in 0..k {
        for b in 0..k {
            weight_hessian[a][b] = posterior_over_weight[a] * posterior_over_weight[b];
        }
    }
    let mut weight_theta_cross = vec![vec![0.0; theta_dim]; k];
    for (class_index, class_gradient) in gradients.iter().enumerate() {
        for c in 0..theta_dim {
            weight_theta_cross[class_index][c] =
                posterior_over_weight[class_index] * (class_gradient[c] - g_bar[c]);
        }
    }

    Ok(SubjectMixtureClosure {
        gradient: g_bar,
        hessian,
        converged,
        damping,
        weight_gradient,
        weight_hessian,
        weight_theta_cross,
        per_class_eta_hat,
        per_class_sensitivity,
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
}

/// The full result of [`population_mixture_laplace_nll_implicit_function_theorem_closure_cached`]:
/// the mixture analogue of
/// `population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged`'s
/// `(gradient, hessian, unconverged_subjects, damped_subjects)` tuple, plus an optional weight
/// block present only for `MixtureWeights::Fit`.
#[derive(Debug, Clone)]
pub struct PopulationMixtureClosure {
    pub gradient: PopulationGradientDecomposition,
    pub hessian: InformationDecomposition,
    pub unconverged_subjects: Vec<SubjectId>,
    pub damped_subjects: Vec<SubjectId>,
    pub weight: Option<PopulationMixtureWeightBlock>,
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
) -> Result<(
    PopulationMixtureClosure,
    Vec<(SubjectId, SubjectMixtureClosure)>,
)> {
    let mixture = model.population_mixture.as_ref().ok_or_else(|| {
        MantraError::Unsupported(format!("{caller} needs a population_mixture-bearing plan"))
    })?;

    let names = theta_parameter_names(model);
    let theta_dim = names.len();

    let evaluate_all = || -> Vec<(SubjectId, Result<SubjectMixtureClosure>)> {
        population
            .subjects
            .par_iter()
            .map(|subject| {
                let closure =
                    subject_mixture_closure(model, mixture, subject, policy, theta_dim, cache);
                (subject.subject.clone(), closure)
            })
            .collect()
    };
    let results = if let Some(threads) = policy.num_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|error| {
                MantraError::Numerical(format!("failed to initialize thread pool: {error}"))
            })?;
        pool.install(evaluate_all)
    } else {
        evaluate_all()
    };
    // Re-derives today's exact fail-fast contract (any subject's own error aborts the whole call)
    // from the per-subject `Result`s above -- kept as a separate step so the batched sibling below
    // can reduce each population's own subject results independently instead (issue #229).
    let results: Vec<(SubjectId, SubjectMixtureClosure)> = results
        .into_iter()
        .map(|(id, result)| result.map(|closure| (id, closure)))
        .collect::<Result<Vec<_>>>()?;
    assemble_population_mixture_closure(model, mixture, population, &names, theta_dim, results)
}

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
    results: Vec<(SubjectId, SubjectMixtureClosure)>,
) -> Result<(
    PopulationMixtureClosure,
    Vec<(SubjectId, SubjectMixtureClosure)>,
)> {
    let num_classes = mixture.classes.len();
    let mut gradient_values = vec![0.0; theta_dim];
    let mut hessian_values = zero_matrix(theta_dim);
    let mut gradient_subjects = Vec::with_capacity(results.len());
    let mut hessian_subjects = Vec::with_capacity(results.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    let mut unconverged_subjects = Vec::new();
    let mut damped_subjects = Vec::new();
    // Natural (pre-simplex-chart) weight-space sums, additive across subjects exactly like the
    // theta gradient/Hessian — only chained through the chart (and only exposed) below when
    // `mixture.weights` is `Fit`; computing them unconditionally here is cheap (elementwise reuse
    // of quantities `subject_mixture_closure` already built).
    let mut weight_gradient_natural = vec![0.0; num_classes];
    let mut weight_hessian_natural = zero_matrix(num_classes);
    let mut weight_theta_cross_natural = vec![vec![0.0; theta_dim]; num_classes];

    for (subject_events, (subject_id, closure)) in population.subjects.iter().zip(&results) {
        debug_assert_eq!(&subject_events.subject, subject_id);
        for (total, value) in gradient_values.iter_mut().zip(&closure.gradient) {
            *total += value;
        }
        add_matrix(&mut hessian_values, &closure.hessian);
        for (total, value) in weight_gradient_natural
            .iter_mut()
            .zip(&closure.weight_gradient)
        {
            *total += value;
        }
        add_matrix(&mut weight_hessian_natural, &closure.weight_hessian);
        for (total_row, value_row) in weight_theta_cross_natural
            .iter_mut()
            .zip(&closure.weight_theta_cross)
        {
            for (total, value) in total_row.iter_mut().zip(value_row) {
                *total += value;
            }
        }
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
        record_contributions.extend(subject_only_record_contributions(
            subject_events,
            theta_dim,
            "class-marginalized implicit-function-theorem closure stops at subject granularity; \
record-level attribution is not defined for a profiled, class-marginalized objective's \
gradient/Hessian",
        ));
    }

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
    let hessian = InformationDecomposition {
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
        records: record_contributions,
        failed_subjects: Vec::new(),
    };

    let weight = if matches!(mixture.weights, MixtureWeights::Fit { .. }) {
        let simplex =
            mantra_manifolds::ProbabilitySimplexPoint::new(mixture.weights.values().to_vec())?;
        let jacobian = simplex.coordinate_jacobian()?;
        let second_derivatives = simplex.second_coordinate_derivatives()?;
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

        Some(PopulationMixtureWeightBlock {
            gradient: phi_gradient,
            hessian: phi_hessian,
            theta_cross: phi_theta_cross,
            subject_scores,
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
    let evaluate_all = || -> Vec<(usize, SubjectId, Result<SubjectMixtureClosure>)> {
        work.par_iter()
            .map(|&(p_idx, s_idx)| {
                let subject = &populations[p_idx].subjects[s_idx];
                let closure =
                    subject_mixture_closure(model, mixture, subject, policy, theta_dim, cache);
                (p_idx, subject.subject.clone(), closure)
            })
            .collect()
    };
    let results = if let Some(threads) = policy.num_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|error| {
                MantraError::Numerical(format!("failed to initialize thread pool: {error}"))
            })?;
        pool.install(evaluate_all)
    } else {
        evaluate_all()
    };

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
            assemble_population_mixture_closure(
                model, mixture, population, &names, theta_dim, results,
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
    let mixture = model.population_mixture.as_ref().ok_or_else(|| {
        MantraError::Unsupported(
            "population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached \
needs a population_mixture-bearing plan"
                .into(),
        )
    })?;
    let (closure, results) = population_mixture_closure_cached(
        model,
        population,
        policy,
        cache,
        "population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached",
    )?;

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
        for (class, (eta_hat, sensitivity)) in mixture.classes.iter().zip(
            subject_closure
                .per_class_eta_hat
                .iter()
                .zip(&subject_closure.per_class_sensitivity),
        ) {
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
    let weights = mixture.weights.values();
    let mut nll = Vec::with_capacity(mixture.classes.len());
    let mut gradients: Vec<Vec<f64>> = Vec::with_capacity(mixture.classes.len());
    let mut converged = true;
    let mut damping = 0.0_f64;

    for class in &mixture.classes {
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
        gradients.push(adjoint.gradient);
    }

    let ln_terms: Vec<f64> = weights
        .iter()
        .zip(&nll)
        .map(|(weight, subject_nll)| weight.ln() - subject_nll)
        .collect();
    let log_marginal = logsumexp(&ln_terms);
    let posterior: Vec<f64> = ln_terms
        .iter()
        .map(|term| (term - log_marginal).exp())
        .collect();

    let mut g_bar = vec![0.0; theta_dim];
    for (probability, gradient) in posterior.iter().zip(&gradients) {
        for (total, value) in g_bar.iter_mut().zip(gradient) {
            *total += probability * value;
        }
    }

    let weight_gradient: Vec<f64> = posterior
        .iter()
        .zip(weights)
        .map(|(p, w)| -(p / w))
        .collect();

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
        population
            .subjects
            .par_iter()
            .map(|subject| {
                let closure =
                    subject_mixture_adjoint_closure(model, mixture, subject, policy, theta_dim)?;
                Ok((subject.subject.clone(), closure))
            })
            .collect()
    };
    let results = if let Some(threads) = policy.num_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|error| {
                MantraError::Numerical(format!("failed to initialize thread pool: {error}"))
            })?;
        pool.install(evaluate_all)?
    } else {
        evaluate_all()?
    };

    let num_classes = mixture.classes.len();
    let mut gradient_values = vec![0.0; theta_dim];
    let mut gradient_subjects = Vec::with_capacity(results.len());
    let mut unconverged_subjects = Vec::new();
    let mut damped_subjects = Vec::new();
    let mut weight_gradient_natural = vec![0.0; num_classes];

    for (subject_id, closure) in &results {
        for (total, value) in gradient_values.iter_mut().zip(&closure.gradient) {
            *total += value;
        }
        for (total, value) in weight_gradient_natural
            .iter_mut()
            .zip(&closure.weight_gradient)
        {
            *total += value;
        }
        gradient_subjects.push(SubjectGradientContribution {
            subject: subject_id.clone(),
            values: closure.gradient.clone(),
        });
        if !closure.converged {
            unconverged_subjects.push(subject_id.clone());
        }
        if closure.damping > 0.0 {
            damped_subjects.push(subject_id.clone());
        }
    }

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

        Some(PopulationMixtureAdjointWeightBlock {
            gradient: phi_gradient,
            subject_scores,
        })
    } else {
        None
    };

    Ok(PopulationMixtureAdjointGradient {
        gradient,
        unconverged_subjects,
        damped_subjects,
        weight,
    })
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
                },
                MixtureClass {
                    id: SemanticId("FAST".into()),
                    random_effect_covariance_overrides: std::collections::BTreeMap::new(),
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
        package.compile().expect("mixture fixture compiles")
    }

    /// Two richly observed subjects (enough timepoints to identify all three random effects, so
    /// each class's conditional-mode search has one well-conditioned mode rather than a nearly
    /// flat/degenerate landscape that a warm-started re-solve could wander away from) with
    /// different dose/observation patterns, so the population gradient/Hessian isn't just one
    /// subject's contribution doubled — a real test of the additive aggregation.
    fn mixture_population() -> SegmentedPopulation {
        let mut records = vec![EventRecord {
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
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value },
            });
        }
        records.push(EventRecord {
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
            .matrix;
        let omega = model.expand_omega_like(&free_omega);
        updated.with_omega(&omega).unwrap()
    }

    fn theta_coordinates(model: &ExecutableModelPlan) -> Vec<f64> {
        let mut theta = model.fixed_log_coordinates();
        theta.extend(model.residual_log_coordinates());
        theta.extend(
            SpdPoint::new(model.free_omega_matrix())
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
