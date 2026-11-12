//! Which fits of a plan with `model_events` rules are verified (issues #194, #326).
//!
//! One table, read by every fit entry point (`fit_with_optimizer`, the first-order and iterative
//! two-stage stages, the fit pipeline and `AnyFitConfig::resolve`) and by the CLI, so no entry
//! can skip it. An entry is lifted only together with the evidence that verifies it with
//! generated events (`docs/model-events.md`); everything else is refused by name.

use mantra_engine::LatentStructure;
use mantra_model::quadrature::ApproximationKind;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};

use crate::{FitConfig, OptimizerKind, PopulationObjective};

/// What the verified fits are, stated once for every refusal.
const VERIFIED: &str = "a plan with `model_events` rules is fitted by the `LaplaceContinuous` \
                        objective through `rtr` only, on any latent structure \
                        (docs/model-events.md)";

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
    // Thresholds and guards are decided on the trajectory at each evaluation; a trial whose
    // decision falls in a refusal band (a tangential crossing, a near-zero guard margin) is a
    // refused trial named in the trace, and a start in one is the fit's error (issue #326).
    // Every latent structure's fitter runs the full derivative scope, which carries generated
    // events (issue #326, `validation/model_events/structured`).
    let _ = structure;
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
