//! A fit of subjects who were seen only because they survived to entry (issue #401).
//!
//! Under `origin_population` the random effects follow the law of the population the subjects came
//! from, so each subject's likelihood is divided by the marginal probability of being event-free
//! at entry. That probability is a marginal likelihood of its own, of the records
//! `mantra_engine::time_to_event::declare_entry_law` derives, and is computed here by the same
//! closures as the fit's. Its negative logarithm is *subtracted* from the objective, once per
//! evaluation, outside every likelihood routine and cache, as a population prior is added.
//!
//! Its searches always start at the prior mean, so its value depends on the parameters alone. A
//! subject it cannot score, or whose mode search stopped short, fails the evaluation by name: a
//! subject missing from one side only would move the objective by its whole likelihood. The fit's
//! metric is the information of the same subjects drawn as entrants (`metric_blocks`): a difference
//! of two informations need not be positive semidefinite, and simulating the origin population
//! rejects draws without bound where a trial point makes survival to entry rare. The metric steers
//! the steps and never the point.

use crate::derivatives::{full_gradient_for, outside_closure_cache, GradientUse};
use crate::{FitConfig, FitResult, JointCoordinates, OptimizerKind};
use mantra_data::SegmentedPopulation;
use mantra_engine::time_to_event::{
    declare_entry_law, entry_law_is_declared, EntryLaw, EntryLawPopulations,
};
use mantra_engine::PopulationEvaluation;
use mantra_model::{ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::sync::Arc;

/// The entry law a fit was made under (issue #401).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EntryLawRecord {
    pub law: EntryLaw,
    /// The name of the objective the fit minimized.
    pub objective: String,
    /// Under `origin_population`, the two parts of the objective: `scored - survival_to_entry`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<EntrySelectionComponents>,
}

/// The parts of a survival-selected objective, each a negative log-likelihood.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EntrySelectionComponents {
    /// The records, with risk counted from the state start.
    pub scored: f64,
    /// Every subject event-free at its entry.
    pub survival_to_entry: f64,
    /// The survival-selected objective: `scored - survival_to_entry`.
    pub value: f64,
    /// Each subject's part of `survival_to_entry`: its term of the objective is its scored term
    /// less this.
    pub subjects: Vec<SubjectSurvivalToEntry>,
}

/// One subject's negative log-likelihood of being event-free at its entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectSurvivalToEntry {
    pub subject: SubjectId,
    pub survival_to_entry: f64,
}

impl EntrySelectionComponents {
    /// The parts at one point: `at_entry` is the evaluation of the subjects event-free at entry.
    fn new(scored: f64, at_entry: &PopulationEvaluation) -> Result<Self> {
        let survival_to_entry = at_entry.objective_value()?;
        Ok(Self {
            scored,
            survival_to_entry,
            value: scored - survival_to_entry,
            subjects: at_entry
                .subjects
                .iter()
                .map(|subject| SubjectSurvivalToEntry {
                    subject: subject.subject.clone(),
                    survival_to_entry: subject.laplace_nll,
                })
                .collect(),
        })
    }
}

/// The name of the objective minimized under `origin_population`. The one place it is spelled.
pub fn survival_selected_objective_name(objective: &str) -> String {
    format!("survival_selected({objective})")
}

/// The metric note of a survival-selected fit.
pub(crate) const METRIC_NOTE: &str = "; the information of the same subjects drawn as entrants, \
    without the survival-to-entry term the objective, gradient and Hessian subtract (issue #401)";

/// The populations of a fit under its declared law, and the configuration its fitter runs with.
pub(crate) struct UnderEntryLaw {
    pub(crate) law: EntryLaw,
    pub(crate) scored: SegmentedPopulation,
    pub(crate) config: FitConfig,
}

/// Applies the fit's entry law; `None` for a plan with no delayed entry, and for a population the
/// law was already declared for.
pub(crate) fn apply(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &FitConfig,
) -> Result<Option<UnderEntryLaw>> {
    if config.entry_law.is_none() && entry_law_is_declared(population) {
        return Ok(None);
    }
    let under = checked_request(optimizer, config)?;
    let Some(populations) = declare_entry_law(plan, population, config.entry_law)? else {
        return Ok(None);
    };
    let law = config
        .entry_law
        .expect("a population is given only under a declared law");
    Ok(Some(UnderEntryLaw {
        law,
        scored: populations.scored,
        config: FitConfig {
            entry_selection: populations.normalizer.map(Arc::new),
            ..under
        },
    }))
}

/// `config` without its entry law, which `optimizer` can fit under: what its fitter then reads.
pub(crate) fn checked_request(optimizer: OptimizerKind, config: &FitConfig) -> Result<FitConfig> {
    if config.entry_law == Some(EntryLaw::OriginPopulation) {
        if !carries_the_survival_term(optimizer) {
            return Err(MantraError::Unsupported(format!(
                "entry law origin_population: {} does not carry the survival-to-entry term of a \
                 survival-selected objective; fit with rtr, rbfgs, bfgs, lbfgs, \
                 natural-gradient, fisher or euclidean (issue #401)",
                optimizer.name()
            )));
        }
        let beside = if config.population_prior.is_some() {
            Some("a population prior")
        } else if !config.saddle_audit.is_default() {
            Some("a saddle audit")
        } else {
            None
        };
        if let Some(beside) = beside {
            return Err(MantraError::Unsupported(format!(
                "entry law origin_population: {beside} does not read the survival-to-entry term \
                 of a survival-selected objective (issue #401)"
            )));
        }
    }
    Ok(FitConfig {
        entry_law: None,
        ..config.clone()
    })
}

/// Whether `optimizer` steps through the shared run context, whose objective, gradient and
/// Hessian subtract the survival to entry.
fn carries_the_survival_term(optimizer: OptimizerKind) -> bool {
    match optimizer {
        OptimizerKind::NaturalGradient
        | OptimizerKind::Fisher
        | OptimizerKind::Euclidean
        | OptimizerKind::Bfgs
        | OptimizerKind::Lbfgs
        | OptimizerKind::Rbfgs
        | OptimizerKind::Rtr => true,
        OptimizerKind::JointSimultaneous
        | OptimizerKind::Gage
        | OptimizerKind::CmaEs
        | OptimizerKind::Multistart
        | OptimizerKind::Ess
        | OptimizerKind::GroupLasso
        | OptimizerKind::FullFisherRaoTrustRegion
        | OptimizerKind::IterativeTwoStage
        | OptimizerKind::Saem
        | OptimizerKind::ImportanceSampling
        | OptimizerKind::ImportanceEm
        | OptimizerKind::Variational
        | OptimizerKind::Nuts
        | OptimizerKind::MetropolisGibbs
        | OptimizerKind::Npag => false,
    }
}

/// Refuses an entry point that was handed a law nobody applied: it would score an unmarked
/// population.
pub(crate) fn require_applied(config: &FitConfig, entry_point: &str) -> Result<()> {
    if let Some(law) = config.entry_law {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not apply an entry law ({}); fit through \
             mantra_fit::fit_with_optimizer or mantra_fit::stage::fit_stage (issue #401)",
            law.name()
        )));
    }
    Ok(())
}

/// What the survival to entry of the subjects `at_entry` adds to an objective at `model`: the
/// negative of their negative log-likelihood of being event-free there.
pub(crate) fn added_value(
    model: &ExecutableModelPlan,
    at_entry: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
) -> Result<f64> {
    Ok(-evaluation_at_entry(model, at_entry, policy, approximation)?.objective_value()?)
}

/// The subjects `at_entry` scored as event-free there, every one of them and every search ended.
fn evaluation_at_entry(
    model: &ExecutableModelPlan,
    at_entry: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
) -> Result<PopulationEvaluation> {
    let evaluation = mantra_engine::evaluate_population_with_approximation(
        model,
        at_entry,
        policy,
        approximation,
        None,
        None,
    )?;
    require_every_subject(&evaluation, "the survival to entry")?;
    if let Some(subject) = evaluation.subjects.iter().find(|s| !s.converged) {
        return Err(MantraError::Numerical(format!(
            "the conditional-mode search behind the survival to entry of subject {} stopped short \
             (issue #401)",
            subject.subject.0
        )));
    }
    Ok(evaluation)
}

/// The survival-to-entry term of a run at its declared marginal approximation.
#[derive(Debug, Clone)]
pub(crate) struct RunEntrySelection {
    at_entry: Arc<SegmentedPopulation>,
    approximation: MarginalApproximation,
}

impl RunEntrySelection {
    pub(crate) fn of(config: &FitConfig) -> Option<Self> {
        config.entry_selection.clone().map(|at_entry| Self {
            at_entry,
            approximation: config.marginal_approximation,
        })
    }

    /// What the term adds to the objective at `model`: the negative of the subjects' negative
    /// log-likelihood of being event-free at entry.
    /// It stands beside `scored`, the records' evaluation at the same point.
    pub(crate) fn value_beside(
        &self,
        scored: &PopulationEvaluation,
        model: &ExecutableModelPlan,
        policy: &RuntimePolicy,
    ) -> Result<f64> {
        require_every_subject(scored, "the scored records")?;
        added_value(model, &self.at_entry, policy, self.approximation)
    }

    /// The term's gradient at `coordinates`, already negated.
    pub(crate) fn gradient(
        &self,
        model: &ExecutableModelPlan,
        coordinates: &JointCoordinates,
        policy: &RuntimePolicy,
    ) -> Result<JointCoordinates> {
        let gradient = outside_closure_cache(|| {
            full_gradient_for(
                model,
                &self.at_entry,
                policy,
                self.approximation,
                coordinates,
                None,
                None,
                GradientUse::Alone,
            )
        })?;
        let negated: Vec<f64> = gradient.to_vec().iter().map(|value| -value).collect();
        Ok(gradient.with_vec(&negated))
    }

    /// The term's gradient and exact Hessian in the fit's chart order, both already negated.
    pub(crate) fn derivatives(
        &self,
        model: &ExecutableModelPlan,
        coordinates: &JointCoordinates,
        policy: &RuntimePolicy,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let (mut gradient, mut hessian) = outside_closure_cache(|| {
            crate::rtr::full_gradient_and_hessian(
                model,
                &self.at_entry,
                policy,
                self.approximation,
                coordinates,
                None,
                None,
            )
        })?;
        gradient
            .iter_mut()
            .chain(hessian.iter_mut().flatten())
            .for_each(|value| *value = -*value);
        Ok((gradient, hessian))
    }
}

/// Refuses an evaluation that lost a subject: the two sides of a survival-selected objective are
/// over the same subjects or it is not one.
pub(crate) fn require_every_subject(evaluation: &PopulationEvaluation, what: &str) -> Result<()> {
    if let Some(failure) = evaluation.failures.first() {
        return Err(MantraError::Numerical(format!(
            "{what} could not be scored for {} of {} subjects (the first: {}); a \
             survival-selected objective is over every subject (issue #401)",
            evaluation.failures.len(),
            evaluation.total_subjects,
            failure.subject.0
        )));
    }
    Ok(())
}

/// The record of a survival-selected fit at its closing evaluation; `None` for every other fit.
pub(crate) fn closing_record(
    config: &FitConfig,
    fitted: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    evaluation: &PopulationEvaluation,
    scored: f64,
) -> Result<Option<Box<EntryLawRecord>>> {
    let Some(selection) = RunEntrySelection::of(config) else {
        return Ok(None);
    };
    require_every_subject(evaluation, "the scored records")?;
    let at_entry =
        evaluation_at_entry(fitted, &selection.at_entry, policy, selection.approximation)?;
    Ok(Some(Box::new(EntryLawRecord {
        law: EntryLaw::OriginPopulation,
        objective: survival_selected_objective_name(&evaluation.objective_name),
        selection: Some(EntrySelectionComponents::new(scored, &at_entry)?),
    })))
}

/// The record of `evaluation`, made of the records scored under `law` (issue #401): under
/// `origin_population` with the survival to entry of the subjects `at_entry`, whose difference is
/// the objective the record names.
pub fn evaluation_record(
    law: EntryLaw,
    model: &ExecutableModelPlan,
    at_entry: Option<&SegmentedPopulation>,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    evaluation: &PopulationEvaluation,
) -> Result<EntryLawRecord> {
    let Some(at_entry) = at_entry else {
        return Ok(*unselected_record(law, &evaluation.objective_name));
    };
    require_every_subject(evaluation, "the scored records")?;
    Ok(EntryLawRecord {
        law,
        objective: survival_selected_objective_name(&evaluation.objective_name),
        selection: Some(EntrySelectionComponents::new(
            evaluation.objective_value()?,
            &evaluation_at_entry(model, at_entry, policy, approximation)?,
        )?),
    })
}

/// The record of a fit whose objective is its records' own, under `law`.
pub(crate) fn unselected_record(law: EntryLaw, objective: &str) -> Box<EntryLawRecord> {
    Box::new(EntryLawRecord {
        law,
        objective: objective.to_owned(),
        selection: None,
    })
}

/// The population a reader of `fit` evaluates at the fitted `plan`: `population` under the fit's
/// entry law. A survival-selected fit is refused, since a reader of its scored records alone would
/// leave out the survival to entry.
pub fn population_read_by<'a>(
    fit: &FitResult,
    plan: &ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    reader: &str,
) -> Result<Cow<'a, SegmentedPopulation>> {
    refuse_survival_selected(fit, reader)?;
    Ok(match populations_of(fit, plan, population)? {
        Some(populations) => Cow::Owned(populations.scored),
        None => Cow::Borrowed(population),
    })
}

/// `population` under the law `fit` was made under; `None` for a fit with no delayed entry. A
/// reader that takes the scored records from it also subtracts its normalizer.
pub(crate) fn populations_of(
    fit: &FitResult,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<Option<EntryLawPopulations>> {
    match &fit.entry_law {
        Some(record) => declare_entry_law(plan, population, Some(record.law)),
        None => Ok(None),
    }
}

/// Refuses a survival-selected fit in a reader that would take it for its scored records' own
/// marginal likelihood.
pub fn refuse_survival_selected(fit: &FitResult, reader: &str) -> Result<()> {
    match fit.entry_law.as_deref() {
        Some(record) if record.selection.is_some() => Err(MantraError::Unsupported(format!(
            "{reader} does not read a fit of {}: it would leave out the survival-to-entry term \
             (issue #401)",
            record.objective
        ))),
        _ => Ok(()),
    }
}
