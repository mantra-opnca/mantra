//! A fit with no coordinate to estimate (issue #382): every parameter held, as a simple hypothesis
//! is. Every marginal optimizer reports it the same way, as one evaluation of the declared
//! objective at the package's values: converged at iteration 0 with no step taken, and its
//! parameter uncertainty not applicable rather than failed. A stage that is not a marginal fit
//! refuses it by name before any work.

use crate::{FitConfig, FitIteration, FitResult, OptimizerKind};
use mantra_data::SegmentedPopulation;
use mantra_model::{ExecutableModelPlan, MixtureWeights, RuntimePolicy};
use mantra_types::{MantraError, Result};

/// The coordinates a fit of `plan` estimates, by name: every free fixed effect, residual scale and
/// covariance coordinate in `mantra-information`'s theta order (a `same` replica and a held cell
/// contribute none), then the class weights of a mixture whose weights are fitted, one fewer than
/// the classes (the simplex's chart).
pub fn estimated_coordinate_names(plan: &ExecutableModelPlan) -> Vec<String> {
    let mut names = mantra_information::theta_parameter_names(plan);
    if let Some(mixture) = &plan.population_mixture {
        if let MixtureWeights::Fit { .. } = mixture.weights {
            let classes = &mixture.classes;
            for class in classes.iter().take(classes.len().saturating_sub(1)) {
                names.push(format!("mixture_weight_alr[{}]", class.id.0));
            }
        }
    }
    names
}

/// Whether `plan` leaves a fit nothing to estimate.
pub fn estimates_no_coordinate(plan: &ExecutableModelPlan) -> bool {
    estimated_coordinate_names(plan).is_empty()
}

/// What a fit with no estimated coordinate says of itself, under the objective it evaluated.
pub(crate) fn provenance_line(objective: &str, optimizer: OptimizerKind) -> String {
    format!(
        "no coordinate is estimated (every parameter is held): this fit is one evaluation of \
         {objective} at the package's values, converged at iteration 0 with no step taken; the \
         requested optimizer ({}) had nothing to step (issue #382)",
        optimizer.name()
    )
}

/// Why such a fit has no parameter uncertainty: nothing was estimated, so there is nothing to
/// report, which is not a failure (issue #382).
pub const UNCERTAINTY_NOT_APPLICABLE: &str =
    "no coordinate was estimated (every parameter is held), so there is no parameter uncertainty \
     to report (issue #382)";

/// The single-level fit of a plan with no estimated coordinate: the run's own start evaluation,
/// recorded as iteration 0, and its own closing report.
pub(crate) fn evaluate_as_fit(
    optimizer: OptimizerKind,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FitResult> {
    let mut run = crate::run_context::FitRunContext::start(initial, population, policy, config)?;
    crate::run_context::attempt_started();
    run.push(FitIteration {
        iteration: 0,
        objective: run.objective,
        gradient_norm: 0.0,
        step: 0.0,
        ..Default::default()
    });
    let mut result = run.finish(
        (
            optimizer.name(),
            "none: no coordinate is estimated, so no metric was assembled",
        ),
        true,
        None,
    )?;
    let line = provenance_line(&result.population_evaluation.objective_name, optimizer);
    result.fit_metric_provenance.insert(0, line);
    result.uncertainty_not_applicable = Some(UNCERTAINTY_NOT_APPLICABLE.to_string());
    Ok(result)
}

/// Refuses a stage that is not a marginal fit for a plan with nothing to estimate, by name: a
/// sampler, an EM iteration or a first-order law has no step to take and no estimate to report.
pub(crate) fn refuse_for_stage(plan: &ExecutableModelPlan, stage: &str) -> Result<()> {
    if estimates_no_coordinate(plan) {
        return Err(MantraError::Validation(format!(
            "{stage} has no coordinate to estimate: every parameter is held. A plan with nothing \
             to estimate is one evaluation of its objective; run a marginal fit, which reports it \
             as one, or `mantra evaluate-population` (issue #382)"
        )));
    }
    Ok(())
}
