//! The gradient of a plan with no random effect taken by the checkpointed adjoint (issue #329,
//! slice 5; `OdeGradientRealization::CheckpointedAdjoint`): each subject's records differentiated
//! by one backward solve over the checkpoints of its forward solve
//! (`mantra_engine::conditional_nll_adjoint_gradient` on `bdf`,
//! `mantra_engine::contracted_adjoint::ExplicitAdjoint` on an explicit stepper), whatever the number
//! of coordinates, then summed over subjects in the policy's order. The same derivative as the forward closures', to the
//! solver's tolerance, never their bits.

use crate::population_conditional_nll_closure::{
    free_theta_prefix_positions, theta_parameter_names,
};
use mantra_data::SegmentedPopulation;
use mantra_engine::contracted_adjoint::ExplicitAdjoint;
use mantra_exec::reduce::Accumulator;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};

/// The population gradient over the plan's free `[fixed; residual]` coordinates, in the closures'
/// theta order, and the subjects a captured failure kept out of it.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointedAdjointGradient {
    pub parameters: Vec<String>,
    pub values: Vec<f64>,
    pub failed_subjects: Vec<SubjectId>,
}

/// Refuses a plan the checkpointed adjoint does not differentiate as a whole objective: one with a
/// random effect, whose marginal objective needs the conditional modes' derivatives and the
/// Laplace term, which one backward solve of the records does not give.
pub fn refuse_unless_fixed_effects(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    if !model.eta_ids.is_empty()
        || model.population_mixture.is_some()
        || model.occasion_block.is_some()
        || model.group_dimension() > 0
    {
        return Err(MantraError::Unsupported(format!(
            "{entry_point}: the checkpointed adjoint (`--ode-gradient checkpointed_adjoint`, issue \
             #329) gives the gradient of a plan with no random effect, whose objective is its \
             records' likelihood; this plan declares random effects, whose marginal objective \
             also reads the conditional modes' derivatives"
        )));
    }
    Ok(())
}

/// The gradient of `model`'s records over `population` by the checkpointed adjoint.
pub fn population_checkpointed_adjoint_gradient(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<CheckpointedAdjointGradient> {
    refuse_unless_fixed_effects(model, "population_checkpointed_adjoint_gradient")?;
    let parameters = theta_parameter_names(model);
    let positions = free_theta_prefix_positions(model);
    debug_assert_eq!(parameters.len(), positions.len());
    let solver = policy.generic_ode_solver;
    let explicit = ExplicitAdjoint::is_declared(solver)
        .then(|| ExplicitAdjoint::new(model, solver))
        .transpose()?;
    let evaluate_all = || {
        mantra_exec::map(
            mantra_exec::Axis::Subject,
            &population.subjects,
            |subject| {
                let result = (|| {
                    let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)?;
                    let plan = bound.as_ref().unwrap_or(model);
                    let raw = match &explicit {
                        Some(explicit) => {
                            explicit.observation_gradient(plan, subject, &[], solver)?.1
                        }
                        None => mantra_engine::conditional_nll_adjoint_gradient(
                            plan,
                            subject,
                            &[],
                            solver,
                        )?,
                    };
                    Ok(positions.iter().map(|&k| raw[k]).collect::<Vec<f64>>())
                })();
                (subject.subject.clone(), result)
            },
        )
    };
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, evaluate_all)?;
    let (accepted, failed_subjects) = crate::subject_axis::settle(
        results,
        policy,
        "checkpointed-adjoint gradient evaluation",
        population.subjects.len(),
        |_, error| error,
    )?;
    let mut values = Accumulator::vector(policy.execution.reduction(), parameters.len());
    for (_, gradient) in &accepted {
        values.add_slice(gradient);
    }
    Ok(CheckpointedAdjointGradient {
        parameters,
        values: values.finish(),
        failed_subjects,
    })
}
