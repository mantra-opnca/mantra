//! The joint pass a fit takes where its caller left the choice to the plan (issue #476).
//!
//! The factored joint pass (`mantra_engine::factored_joint`, issue #434) gives the direct pass's
//! derivatives to rounding and is faster on every plan it covers. `auto` takes it wherever a fit
//! reads a joint pass and the plan is covered, and the direct pass elsewhere. The choice is made
//! once, from the plan, the data and the request, before any evaluation: never from a numerical
//! failure, a timing, a thread count or a lane count, so a fit's bits do not depend on them. An
//! explicit `direct` or `factored` is never overridden.

use mantra_data::SegmentedPopulation;
use mantra_model::{ApproximationKind, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{ExecutionPolicy, JointPassRealization};

use crate::{FitConfig, FitResult, OptimizerKind};

/// The pass `policy` asks for, `auto` resolved for the marginal fit of `plan` by `optimizer`.
pub fn resolve_joint_pass(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> JointPassRealization {
    match policy.execution.joint_pass {
        JointPassRealization::Auto
            if reads_a_joint_pass(optimizer, plan, config) && covers(plan, population, policy) =>
        {
            JointPassRealization::Factored
        }
        asked => asked.taken(),
    }
}

/// `policy` with its joint pass set to `pass`.
pub(crate) fn with_joint_pass(policy: &RuntimePolicy, pass: JointPassRealization) -> RuntimePolicy {
    RuntimePolicy {
        execution: ExecutionPolicy {
            joint_pass: pass,
            ..policy.execution
        },
        ..policy.clone()
    }
}

/// `policy` for a report on `fit`: an ODE solver left to the fit is the one the fit chose
/// (`crate::ode_solver`), and `auto` is the pass the fit ran under where it covers `plan`,
/// the fitted plan as the report compiled it, so the fit's `execution` entry names the report's
/// pass too.
pub(crate) fn for_a_report(
    policy: &RuntimePolicy,
    fit: &FitResult,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> RuntimePolicy {
    let policy = &crate::ode_solver::with_the_fits_solver(policy, fit.execution.as_ref());
    let pass = match policy.execution.joint_pass {
        JointPassRealization::Auto
            if fit
                .execution
                .is_some_and(|execution| !execution.joint_pass.is_direct())
                && covers(plan, population, policy) =>
        {
            JointPassRealization::Factored
        }
        asked => asked.taken(),
    };
    with_joint_pass(policy, pass)
}

/// Whether the factored pass takes every subject of `population` under `plan`: the plan's own
/// refusals, and an equilibrated state start or a steady-state reset (issue #495), which the pass
/// refuses by subject.
pub(crate) fn covers(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> bool {
    policy.execution.ode_gradient.is_forward()
        && population.subjects.iter().all(|subject| {
            subject.start_equilibration().is_none() && !subject.has_steady_state_reset()
        })
        && mantra_engine::factored_joint::refusal(plan, policy.generic_ode_solver).is_none()
}

/// Whether the fit takes a joint pass of third or fourth order at all, so that naming one in its
/// result says something of it.
pub(crate) fn reads_a_joint_pass(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    config: &FitConfig,
) -> bool {
    // A plan with no random effect has no mode, and one with nothing to estimate no derivative.
    if plan.eta_dimension() == 0 || crate::no_estimated_coordinate::estimates_no_coordinate(plan) {
        return false;
    }
    match config.marginal_approximation.kind() {
        ApproximationKind::Laplace | ApproximationKind::AdaptiveGaussHermite(_) => {}
        // Its closure takes the records' own jets.
        ApproximationKind::ExpectedCurvature => return false,
    }
    match crate::dispatch::derivative_reader(optimizer, config) {
        Some(
            OptimizerKind::NaturalGradient
            | OptimizerKind::Fisher
            | OptimizerKind::Euclidean
            | OptimizerKind::Bfgs
            | OptimizerKind::Lbfgs
            | OptimizerKind::Rbfgs
            | OptimizerKind::Rtr
            | OptimizerKind::GroupLasso,
        ) => true,
        // The joint step assembles its own second-order blocks; a stage takes no joint pass; a
        // search with no polish evaluates the objective alone.
        Some(
            OptimizerKind::JointSimultaneous
            | OptimizerKind::FullFisherRaoTrustRegion
            | OptimizerKind::IterativeTwoStage
            | OptimizerKind::Saem
            | OptimizerKind::ImportanceSampling
            | OptimizerKind::ImportanceEm
            | OptimizerKind::Variational
            | OptimizerKind::Nuts
            | OptimizerKind::MetropolisGibbs
            | OptimizerKind::Npag
            | OptimizerKind::Gage
            | OptimizerKind::CmaEs
            | OptimizerKind::Multistart
            | OptimizerKind::Ess,
        )
        | None => false,
    }
}
