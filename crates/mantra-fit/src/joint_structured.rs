//! The joint-simultaneous optimizer on occasion- and group-level plans (issue #494).
//!
//! The joint step carries each unit's random effects as a state of the fit, so it needs units that
//! are independent given the population parameters. A structured plan has such units in its
//! single-level form (`expectation_maximization/occasion_replicas.rs`): a subject with an effect
//! per occasion, a root group with its members' effects stacked, the replicas sharing one
//! covariance. The step runs there unchanged, over the package's own coordinates one for one, and
//! the `LaplaceContinuous` of the two forms is the same function of them.
//!
//! What is reported is the structure's own fitter's reading of the point the step ends at, with no
//! step of its own ([`StructuredDriver::AtPoint`]): its objective, audit, two-start comparison and
//! uncertainty are those of every other fit of that structure. The path is the joint step's.

use mantra_data::SegmentedPopulation;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::any_fit::{fit_resolved_driven, AnyFitConfig, AnyFitResult};
use crate::expectation_maximization::occasion_replicas::OccasionReplicas;
use crate::structured_line_search::StructuredDriver;
use crate::{FitConfig, OptimizerKind};

/// Fits the structured `plan` by the joint step under `resolved`.
pub(crate) fn fit(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    resolved: &AnyFitConfig,
) -> Result<AnyFitResult> {
    let optimizer = OptimizerKind::JointSimultaneous;
    let config: &FitConfig = resolved.fit_config();
    let bound = crate::dispatch::bind_for_fit(plan, population)?;
    let plan = bound.as_ref();
    let form =
        OccasionReplicas::of(plan, population, policy, optimizer.name())?.ok_or_else(|| {
            MantraError::Validation(format!(
                "{}: a structured fit was asked of a single-level plan",
                optimizer.name()
            ))
        })?;
    let joint = crate::joint_simultaneous::fit_named(
        plan,
        &form.plan,
        &form.population,
        policy,
        &crate::dispatch::joint_simultaneous_production_config(config.clone()),
    )?;
    let reached = plan.with_model_values(form.restored(&joint.model)?)?;
    let mut result = fit_resolved_driven(
        &reached,
        population,
        policy,
        resolved,
        StructuredDriver::AtPoint {
            optimizer,
            converged: joint.converged,
        },
    )?;
    if let Some(decomposition) = result.objective_decomposition_mut() {
        decomposition.trace_kind = crate::objective_trace::TraceKind::JointMerit;
    }
    result.take_joint_path(joint.optimizer, joint.metric, joint.iterations, form.note());
    Ok(result)
}
