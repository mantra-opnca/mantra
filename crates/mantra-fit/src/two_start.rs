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
use mantra_information::block_evaluations::BlockKind;

/// Two joint objectives closer than `mantra_engine::JOINT_OBJECTIVE_RESOLUTION`, relative to
/// `max(1, |value|)`, are one mode.
fn resolved_gap(reference: f64) -> f64 {
    mantra_engine::joint_objective_gap(reference)
}

/// What the two-start evaluation of a point found.
#[derive(Debug, Clone)]
pub(crate) struct TwoStartEvaluation {
    /// The evaluation at each subject's lower mode: the warm evaluation itself, unchanged, where
    /// no subject's prior-mean search found a lower one.
    pub evaluation: PopulationEvaluation,
    /// Every subject whose two searches disagree, in subject order (and class order within a
    /// subject, under a population mixture).
    pub start_dependent_modes: Vec<StartDependentMode>,
    /// Under a population mixture, each class's modes in `evaluation`, where it is not the warm
    /// evaluation: the class caches a run adopting it starts its next searches from (issue #400).
    /// The flat cache only holds each subject's MAP class.
    pub mixture_seeds: Option<MixtureModeCache>,
}

impl TwoStartEvaluation {
    fn unchanged(evaluation: PopulationEvaluation) -> Self {
        Self {
            evaluation,
            start_dependent_modes: Vec::new(),
            mixture_seeds: None,
        }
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

/// Whether the two-start comparison applies to `model`. A plan with no random effect has no mode
/// to search. A population mixture compares each class's two searches apart (issue #400): each
/// class is warm-started from its own mode (issue #175), and a subject's term is the mixture of
/// its classes' terms at the modes kept.
pub(crate) fn compares_two_starts(model: &ExecutableModelPlan) -> bool {
    model.eta_dimension() > 0
}

/// One block's conditional-mode search as the two-start comparison reads it: a subject, a
/// subject's class, a subject with its occasions, a group or a chain unit (issue #400).
#[derive(Debug, Clone)]
pub(crate) struct BlockSearch<'a> {
    pub label: &'a str,
    pub class: Option<&'a str>,
    /// `-ln p(y | latent) - ln p(latent)` at the mode the search reached.
    pub joint_objective: f64,
    /// The block's term of the objective there.
    pub term: f64,
    pub converged: bool,
}

/// The comparison of one block's two searches, or `None` where they end at one mode (within
/// [`mantra_engine::JOINT_OBJECTIVE_RESOLUTION`]), either value is not finite, or neither is a
/// converged search that wins. A search that did not converge is not a mode: it is never kept
/// over a converged one, and a disagreement is only recorded against a converged search.
pub(crate) fn compare_block(
    warm: &BlockSearch<'_>,
    cold: &BlockSearch<'_>,
) -> Option<StartDependentMode> {
    let (warm_value, cold_value) = (warm.joint_objective, cold.joint_objective);
    if !warm_value.is_finite() || !cold_value.is_finite() {
        return None;
    }
    let gap = resolved_gap(warm_value);
    let kept = if cold.converged && cold_value < warm_value - gap {
        ModeStart::PriorMean
    } else if warm.converged && cold.converged && warm_value < cold_value - gap {
        ModeStart::WarmStart
    } else {
        return None;
    };
    Some(StartDependentMode {
        block: warm.label.to_string(),
        class: warm.class.map(str::to_string),
        kept,
        warm_start_joint_objective: warm_value,
        prior_mean_start_joint_objective: cold_value,
        warm_start_term: warm.term,
        prior_mean_start_term: cold.term,
    })
}

/// [`compare_block`] over every block `warm` and `cold` both hold, matched by label and class, in
/// `warm`'s order.
pub(crate) fn compare_blocks(
    warm: &[BlockSearch<'_>],
    cold: &[BlockSearch<'_>],
) -> Vec<StartDependentMode> {
    let cold_by_block: std::collections::BTreeMap<_, _> = cold
        .iter()
        .map(|search| ((search.label, search.class), search))
        .collect();
    warm.iter()
        .filter_map(|warm_search| {
            let cold_search = cold_by_block.get(&(warm_search.label, warm_search.class))?;
            compare_block(warm_search, cold_search)
        })
        .collect()
}

/// The blocks of a population evaluation: each subject, or under a population mixture each of
/// its classes.
fn subject_searches(evaluation: &PopulationEvaluation) -> Vec<BlockSearch<'_>> {
    let mut searches = Vec::new();
    for subject in &evaluation.subjects {
        match &subject.mixture {
            None => searches.push(BlockSearch {
                label: subject.subject.0.as_str(),
                class: None,
                joint_objective: subject.conditional_nll,
                term: subject.laplace_nll,
                converged: subject.converged,
            }),
            Some(mixture) => searches.extend(mixture.classes.iter().map(|class| BlockSearch {
                label: subject.subject.0.as_str(),
                class: Some(class.class.0.as_str()),
                joint_objective: class.evaluation.conditional_nll,
                term: class.evaluation.laplace_nll,
                converged: class.evaluation.converged,
            })),
        }
    }
    searches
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
/// [`mantra_engine::JOINT_OBJECTIVE_RESOLUTION`] of each other has one mode, and takes `agreeing`'s search: the
/// closing evaluation keeps the warm one, so a fit whose starts agree is byte-identical, and
/// `rtr`'s fresh re-evaluation the fresh one, which is what it adopted before (issue #34). A
/// subject whose prior-mean search failed keeps its warm mode, and one whose warm search failed
/// its fresh one ([`compare_block`]). Under a population mixture each class of each subject is
/// compared and kept apart (issue #400), and the subject's term is the mixture at the kept modes.
pub(crate) fn merge_two_starts(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    warm: PopulationEvaluation,
    cold: PopulationEvaluation,
    agreeing: ModeStart,
) -> Result<TwoStartEvaluation> {
    let modes = compare_blocks(&subject_searches(&warm), &subject_searches(&cold));
    let overriding: std::collections::BTreeSet<(&str, Option<&str>)> = modes
        .iter()
        .filter(|mode| mode.kept != agreeing)
        .map(|mode| (mode.block.as_str(), mode.class.as_deref()))
        .collect();
    let (base, other) = match agreeing {
        ModeStart::WarmStart => (&warm, &cold),
        ModeStart::PriorMean => (&cold, &warm),
    };
    let mixture = model.population_mixture.is_some();
    if overriding.is_empty() {
        let mixture_seeds = (mixture && agreeing == ModeStart::PriorMean)
            .then(|| class_seeds(&cold, &cold, &Default::default()));
        let evaluation = match agreeing {
            ModeStart::WarmStart => warm,
            ModeStart::PriorMean => cold,
        };
        return Ok(TwoStartEvaluation {
            evaluation,
            start_dependent_modes: modes,
            mixture_seeds,
        });
    }
    if mixture {
        // Every class of every subject starts at the mode it keeps, from its own class cache.
        let seeds = class_seeds(base, other, &overriding);
        let evaluation = evaluate(model, population, policy, config, None, Some(&seeds))?;
        let mixture_seeds = class_seeds(&evaluation, &evaluation, &Default::default());
        return Ok(TwoStartEvaluation {
            evaluation,
            start_dependent_modes: modes,
            mixture_seeds: Some(mixture_seeds),
        });
    }
    // Every subject starts at the mode it keeps, a converged mode, where its search stops; a
    // subject the base evaluation failed starts where the other one left it, if anywhere.
    let mut seeds = SubjectModeCache::new();
    for subject in &other.subjects {
        seeds.record(subject.subject.clone(), subject.eta.clone());
    }
    for subject in &base.subjects {
        if !overriding.contains(&(subject.subject.0.as_str(), None)) {
            seeds.record(subject.subject.clone(), subject.eta.clone());
        }
    }
    let evaluation = evaluate(model, population, policy, config, Some(&seeds), None)?;
    Ok(TwoStartEvaluation {
        evaluation,
        start_dependent_modes: modes,
        mixture_seeds: None,
    })
}

/// Each class's modes under a population mixture: `base`'s, except the `(subject, class)` blocks
/// in `overriding`, which take `other`'s; a block `base` failed takes `other`'s too, if any.
fn class_seeds(
    base: &PopulationEvaluation,
    other: &PopulationEvaluation,
    overriding: &std::collections::BTreeSet<(&str, Option<&str>)>,
) -> MixtureModeCache {
    let mut seeds = MixtureModeCache::new();
    let mut record = |evaluation: &PopulationEvaluation, keep: &dyn Fn(&str, &str) -> bool| {
        for subject in &evaluation.subjects {
            let Some(mixture) = &subject.mixture else {
                continue;
            };
            for class in &mixture.classes {
                if keep(subject.subject.0.as_str(), class.class.0.as_str()) {
                    seeds
                        .class_mut(&class.class)
                        .record(subject.subject.clone(), class.evaluation.eta.clone());
                }
            }
        }
    };
    record(other, &|_, _| true);
    record(base, &|subject, class| {
        !overriding.contains(&(subject, Some(class)))
    });
    seeds
}

/// Why a fit whose reported point moved to lower modes is not converged, or `None` where the move
/// did not lower the population objective by more than it resolves. The optimizer stopped on the
/// objective its warm modes gave; at the lower modes the objective is another surface, whose
/// stationary point it did not test.
pub(crate) fn not_converged_reason(
    warm_objective: f64,
    two_start: &TwoStartEvaluation,
) -> Result<Option<String>> {
    Ok(lower_modes_reason(
        warm_objective,
        two_start.evaluation.objective_value()?,
        &two_start.start_dependent_modes,
        BlockKind::Subject,
    ))
}

/// [`not_converged_reason`] for any fitter's blocks (issue #400): `lower_objective` is the
/// objective at the kept modes, `modes` what the comparison found, `kind` what a block is.
pub(crate) fn lower_modes_reason(
    warm_objective: f64,
    lower_objective: f64,
    modes: &[StartDependentMode],
    kind: BlockKind,
) -> Option<String> {
    let switched = switched_blocks(modes);
    if switched.is_empty() {
        return None;
    }
    let noun = kind.noun(1);
    (lower_objective < warm_objective - resolved_gap(warm_objective)).then(|| {
        format!(
            "not converged: at the fitted point the conditional-mode searches started from the \
             prior mean found lower modes than the warm starts the optimizer stopped on, for {}, \
             and the objective at those modes is {lower_objective} where it stopped at \
             {warm_objective}; its stopping test was passed on the warm modes' objective, not \
             this one (issue #392)",
            crate::conditional_hessian_audit::named(&switched, |block| format!("{noun} {block}"))
        )
    })
}

/// The labels of the blocks whose prior-mean mode the comparison kept, each once, in order: a
/// subject with several classes switched is named once.
pub(crate) fn switched_blocks(modes: &[StartDependentMode]) -> Vec<String> {
    let mut blocks: Vec<String> = Vec::new();
    for mode in modes
        .iter()
        .filter(|mode| mode.kept == ModeStart::PriorMean)
    {
        if blocks.last() != Some(&mode.block) {
            blocks.push(mode.block.clone());
        }
    }
    blocks
}
