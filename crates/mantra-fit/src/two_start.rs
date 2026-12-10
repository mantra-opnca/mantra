//! The two-start evaluation of a point a fit reports (issue #392): every subject's
//! conditional-mode search runs from its warm start and from the prior mean, and the mode with
//! the lower joint objective `-ln p(y_i | eta) - ln p(eta)` is the one reported. A subject whose
//! two searches end at joint objectives the evaluation resolves apart has more than one local
//! mode; it is named in the conditional-Hessian audit (issue #271), whichever start won.
//!
//! The choice is a fixed function of each subject's two searches, each keyed only by the subject,
//! so it is the same on any number of threads.

use mantra_data::SegmentedPopulation;
use mantra_engine::{
    evaluate_population_with_predicted_seed, MixtureModeCache, PopulationEvaluation,
    SubjectModeCache,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::Result;

use crate::conditional_hessian_audit::{ModeStart, StartDependentMode};
use crate::FitConfig;

/// Two joint objectives closer than this, relative to `max(1, |value|)`, are one mode: two
/// converged searches of one mode differ by about the square of their gradient tolerance.
pub(crate) const JOINT_OBJECTIVE_RESOLUTION: f64 = 1e-6;

fn resolved_gap(reference: f64) -> f64 {
    JOINT_OBJECTIVE_RESOLUTION * reference.abs().max(1.0)
}

/// What the two-start evaluation of a point found.
#[derive(Debug, Clone)]
pub(crate) struct TwoStartEvaluation {
    /// The evaluation at each subject's lower mode: the warm evaluation itself, unchanged, where
    /// no subject's prior-mean search found a lower one.
    pub evaluation: PopulationEvaluation,
    /// Every subject whose two searches disagree, in subject order.
    pub start_dependent_modes: Vec<StartDependentMode>,
}

impl TwoStartEvaluation {
    fn unchanged(evaluation: PopulationEvaluation) -> Self {
        Self {
            evaluation,
            start_dependent_modes: Vec::new(),
        }
    }

    /// The subjects whose prior-mean mode replaced their warm one.
    pub fn switched(&self) -> impl Iterator<Item = &StartDependentMode> {
        self.start_dependent_modes
            .iter()
            .filter(|mode| mode.kept == ModeStart::PriorMean)
    }
}

/// One evaluation of `model` under the fit's declared marginal approximation, every search
/// started at the modes `cache` holds, or afresh with `None`.
pub(crate) fn evaluate(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    cache: Option<&SubjectModeCache>,
    mixture_cache: Option<&MixtureModeCache>,
) -> Result<PopulationEvaluation> {
    if crate::adaptive_closure::NonLaplace::of(config.marginal_approximation).is_some() {
        mantra_engine::evaluate_population_with_approximation_and_mixture_cache(
            model,
            population,
            policy,
            config.marginal_approximation,
            cache,
            None,
            mixture_cache,
        )
    } else {
        evaluate_population_with_predicted_seed(
            model,
            population,
            policy,
            cache,
            None,
            mixture_cache,
        )
    }
}

/// Whether the two-start comparison applies to `model`. A population mixture keeps its warm
/// evaluation: each class is warm-started from that class's own mode (issue #175), and a
/// subject's term is a mixture over classes, not one mode. A plan with no random effect has no
/// mode to search.
pub(crate) fn compares_two_starts(model: &ExecutableModelPlan) -> bool {
    model.population_mixture.is_none() && model.eta_dimension() > 0
}

/// The two-start evaluation of `model`, given its warm evaluation. A prior-mean evaluation that
/// fails as a whole leaves the warm one.
pub(crate) fn two_start_evaluation(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    warm: PopulationEvaluation,
) -> Result<TwoStartEvaluation> {
    if !compares_two_starts(model) {
        return Ok(TwoStartEvaluation::unchanged(warm));
    }
    match evaluate(model, population, policy, config, None, None) {
        Ok(cold) => merge_two_starts(
            model,
            population,
            policy,
            config,
            warm,
            cold,
            ModeStart::WarmStart,
        ),
        Err(_) => Ok(TwoStartEvaluation::unchanged(warm)),
    }
}

/// Each subject at the lower of its modes in `warm` and in `cold`, the evaluation of the same
/// point with every search started at the prior mean. A subject whose two searches end within
/// [`JOINT_OBJECTIVE_RESOLUTION`] of each other has one mode, and takes `agreeing`'s search: the
/// closing evaluation keeps the warm one, so a fit whose starts agree is byte-identical, and
/// `rtr`'s fresh re-evaluation the fresh one, which is what it adopted before (issue #34). A
/// subject whose prior-mean search failed keeps its warm mode, and one whose warm search failed
/// its fresh one. A search that did not converge is not a mode: it is never kept over a converged
/// one, and a disagreement is only recorded against a converged search.
pub(crate) fn merge_two_starts(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    warm: PopulationEvaluation,
    cold: PopulationEvaluation,
    agreeing: ModeStart,
) -> Result<TwoStartEvaluation> {
    let cold_by_subject: std::collections::BTreeMap<_, _> = cold
        .subjects
        .iter()
        .map(|subject| (subject.subject.clone(), subject))
        .collect();
    let mut modes = Vec::new();
    for warm_subject in &warm.subjects {
        let Some(cold_subject) = cold_by_subject.get(&warm_subject.subject) else {
            continue;
        };
        let (warm_value, cold_value) = (warm_subject.conditional_nll, cold_subject.conditional_nll);
        if !warm_value.is_finite() || !cold_value.is_finite() {
            continue;
        }
        let gap = resolved_gap(warm_value);
        let kept = if cold_subject.converged && cold_value < warm_value - gap {
            ModeStart::PriorMean
        } else if warm_subject.converged && cold_subject.converged && warm_value < cold_value - gap
        {
            ModeStart::WarmStart
        } else {
            continue;
        };
        modes.push(StartDependentMode {
            block: warm_subject.subject.0.clone(),
            kept,
            warm_start_joint_objective: warm_value,
            prior_mean_start_joint_objective: cold_value,
            warm_start_term: warm_subject.laplace_nll,
            prior_mean_start_term: cold_subject.laplace_nll,
        });
    }
    let overriding: std::collections::BTreeSet<&str> = modes
        .iter()
        .filter(|mode| mode.kept != agreeing)
        .map(|mode| mode.block.as_str())
        .collect();
    let (base, other) = match agreeing {
        ModeStart::WarmStart => (&warm, &cold),
        ModeStart::PriorMean => (&cold, &warm),
    };
    if overriding.is_empty() {
        let evaluation = match agreeing {
            ModeStart::WarmStart => warm,
            ModeStart::PriorMean => cold,
        };
        return Ok(TwoStartEvaluation {
            evaluation,
            start_dependent_modes: modes,
        });
    }
    // Every subject starts at the mode it keeps, a converged mode, where its search stops; a
    // subject the base evaluation failed starts where the other one left it, if anywhere.
    let mut seeds = SubjectModeCache::new();
    for subject in &other.subjects {
        seeds.record(subject.subject.clone(), subject.eta.clone());
    }
    for subject in &base.subjects {
        if !overriding.contains(subject.subject.0.as_str()) {
            seeds.record(subject.subject.clone(), subject.eta.clone());
        }
    }
    let evaluation = evaluate(model, population, policy, config, Some(&seeds), None)?;
    Ok(TwoStartEvaluation {
        evaluation,
        start_dependent_modes: modes,
    })
}

/// Why a fit whose reported point moved to lower modes is not converged, or `None` where the move
/// did not lower the population objective by more than it resolves. The optimizer stopped on the
/// objective its warm modes gave; at the lower modes the objective is another surface, whose
/// stationary point it did not test.
pub(crate) fn not_converged_reason(
    warm_objective: f64,
    two_start: &TwoStartEvaluation,
) -> Result<Option<String>> {
    let switched: Vec<&str> = two_start
        .switched()
        .map(|mode| mode.block.as_str())
        .collect();
    if switched.is_empty() {
        return Ok(None);
    }
    let lower = two_start.evaluation.objective_value()?;
    Ok(
        (lower < warm_objective - resolved_gap(warm_objective)).then(|| {
            format!(
            "not converged: at the fitted point the conditional-mode searches started from the \
             prior mean found lower modes than the warm starts the optimizer stopped on, for {}, \
             and the objective at those modes is {lower} where it stopped at {warm_objective}; \
             its stopping test was passed on the warm modes' objective, not this one (issue #392)",
            crate::conditional_hessian_audit::named(&switched, |subject| format!(
                "subject {subject}"
            ))
        )
        }),
    )
}
