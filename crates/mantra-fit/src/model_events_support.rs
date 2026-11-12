//! Which fits of a plan with `model_events` rules are verified (issues #194, #326).
//!
//! One table, read by every fit entry point (`fit_with_optimizer`, the first-order and iterative
//! two-stage stages, the fit pipeline and `AnyFitConfig::resolve`) and by the CLI, so no entry
//! can skip it. An entry is lifted only together with the evidence that verifies it with
//! generated events (`docs/model-events.md`); everything else is refused by name.

use mantra_engine::LatentStructure;
use mantra_model::model_events::{CompiledTrigger, ModelEventRule, ModelEventTrigger};
use mantra_model::quadrature::ApproximationKind;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::{FitConfig, OptimizerKind, PopulationObjective};

/// What the verified fits are, stated once for every refusal.
const VERIFIED: &str = "a plan with `model_events` rules is fitted by the single-level \
                        `LaplaceContinuous` objective through `rtr` only (docs/model-events.md)";

fn refuse(what: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "{what} is not verified with model-triggered events (issues #194, #326): {VERIFIED}"
    ))
}

/// Refuses, by name, a fit request on a plan with `model_events` rules that is not verified with
/// generated events. A plan without rules passes unchanged.
pub fn check_model_events_fit(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    structure: LatentStructure,
    config: &FitConfig,
) -> Result<()> {
    if plan.model_events.is_empty() {
        return Ok(());
    }
    if plan
        .model_events
        .rules
        .iter()
        .any(|rule| matches!(rule.trigger, CompiledTrigger::Threshold { .. }))
    {
        return Err(refuse(
            "a fit with a threshold trigger, whose crossing is located by root finding",
        ));
    }
    if plan
        .model_events
        .rules
        .iter()
        .any(|rule| rule.guard.is_some())
    {
        return Err(refuse(
            "a fit with a guarded rule, whose decision is read from the trajectory",
        ));
    }
    if structure != LatentStructure::SingleLevel {
        return Err(refuse(&format!("the fit of a {} plan", structure.name())));
    }
    if optimizer != OptimizerKind::Rtr {
        return Err(refuse(&format!("the `{}` optimizer", optimizer.name())));
    }
    match config.marginal_approximation.kind() {
        ApproximationKind::Laplace => {}
        ApproximationKind::ExpectedCurvature => {
            return Err(refuse("the expected-curvature Laplace approximation"));
        }
        ApproximationKind::AdaptiveGaussHermite(_) => {
            return Err(refuse("adaptive Gauss-Hermite quadrature"));
        }
    }
    if !matches!(
        config.population_objective,
        PopulationObjective::MarginalIntegral
    ) {
        return Err(refuse(&format!(
            "the {} population objective",
            config.population_objective.name(config)
        )));
    }
    if config.global_search.is_some() {
        return Err(refuse("a population search"));
    }
    if config.population_prior.is_some() {
        return Err(refuse("a population prior"));
    }
    if !config.saddle_audit.is_default() {
        return Err(refuse("the saddle audit"));
    }
    Ok(())
}

/// [`check_model_events_fit`] for a caller that has the structure at hand only through the plan.
pub fn check_model_events_fit_on(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    config: &FitConfig,
    entry_point: &str,
) -> Result<()> {
    if plan.model_events.is_empty() {
        return Ok(());
    }
    let structure = mantra_engine::latent_structure(plan, entry_point)?;
    check_model_events_fit(optimizer, plan, structure, config)
}

/// The trigger part of the table, read from the declared rules before a plan is compiled (the
/// CLI checks a command's model on load): `None` when every trigger is verified for a fit.
pub fn unverified_fit_trigger(rules: &[ModelEventRule]) -> Option<String> {
    rules
        .iter()
        .find(|rule| {
            matches!(rule.trigger, ModelEventTrigger::Threshold { .. }) || rule.guard.is_some()
        })
        .map(|rule| {
            let what = if rule.guard.is_some() {
                "a guard, whose decision is read from the trajectory"
            } else {
                "a threshold trigger, whose crossing is located by root finding"
            };
            format!(
                "rule `{}` has {what}; a fit with one is not verified with model-triggered events \
                 (issues #194, #326)",
                rule.id.0
            )
        })
}
