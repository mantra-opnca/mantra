//! One ODE solver chosen per fit (issue #476).
//!
//! A `generic_ode` fit runs on the solver its caller declared, or, where the caller left it to the
//! fit (`OdeSolverChoice::PerFit`), on one solver the fit chooses once, before its first
//! evaluation, and keeps throughout. The candidates are the explicit pairs whose steps read the
//! state's value alone, `vern7_jet` and then `tsit45_jet`: the first that takes the plan by its own
//! refusals. Both the candidate and the declared solver solve every subject once for values at the
//! starting parameters and the prior mean, and the candidate is taken only where every one of its
//! solves arrives and their steps together are at most [`STEP_RATIO_LIMIT`] of the declared
//! solver's. The choice reads step counts and named failures, never a time, a thread count or a
//! lane count, so it is the same on every machine that gives the same bits.
//!
//! The same comparison is made again at every point the fit accepts, and every solve of the fit is
//! watched ([`ExplicitWatch`]): a solve that fails in the stepper, or an accepted point where the
//! candidate is no longer the cheaper, ends the attempt, and the whole fit starts again from its
//! start on the declared solver. A fit is never finished on two solvers. The result names the
//! solver in its `execution` entry and the choice, its probe and any restart in its `ode_solver`
//! entry.

use std::sync::{Arc, Mutex};

use mantra_data::SegmentedPopulation;
use mantra_engine::explicit_watch::ExplicitWatch;
use mantra_engine::LatentStructure;
use mantra_model::{
    ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeLinearSolver, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::{
    ExecutionPolicy, ExecutionProvenance, JointPassRealization, MantraError, OdeSolverChoice,
    Result,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{FitConfig, FitIteration, OptimizerKind};

/// The most steps the explicit candidate may take, as a fraction of the declared solver's, at a
/// point where a fit chooses it or keeps it.
pub const STEP_RATIO_LIMIT: f64 = 1.0;

/// Why a fit ran on the solver it did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OdeSolverReason {
    /// Every subject's solve arrived on the explicit pair in few enough steps.
    ExplicitTakesFewerSteps,
    /// No explicit pair takes the plan, or the factored joint pass does not cover it on one; the
    /// refusal is in `detail`.
    ExplicitRefused,
    /// A solve at the start failed on the explicit pair, by its step budget, its pace, its smallest
    /// step or a state that is not finite.
    StiffAtStart,
    /// Every solve at the start arrived, in too many steps.
    ExplicitTakesMoreSteps,
    /// A solve at the start failed on the declared solver, which leaves nothing to compare.
    DeclaredFailsAtStart,
    /// The request fixes another choice that only the declared solver was measured with, or that
    /// the explicit pairs do not take; it is named in `detail`.
    HeldByTheRequest,
    /// The fit started on the explicit pair and was started again: a solve on it failed.
    StiffDuringTheFit,
    /// The fit started on the explicit pair and was started again: at a point it accepted the pair
    /// was no longer the cheaper.
    MoreStepsDuringTheFit,
    /// The fit started on the explicit pair and was started again: it ended in an error there.
    ExplicitFitFailed,
}

/// The value-only solves a choice compared: every subject once, at the starting parameters and the
/// prior mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OdeSolverProbe {
    pub explicit: OdeSolverChoice,
    pub subjects: usize,
    /// Accepted steps over every subject on the declared solver, and on the explicit pair, which
    /// counts the steps of a solve that was given up.
    pub declared_steps: u64,
    pub explicit_steps: u64,
    /// Subjects whose solve failed on the explicit pair.
    pub explicit_failures: usize,
}

/// What a fit threw away when it started again on the declared solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OdeSolverRestart {
    /// The solver the discarded attempt ran on.
    pub from: OdeSolverChoice,
    /// Iterations the attempt had completed, over every stage of a pipeline; it ended in the next.
    pub completed_iterations: usize,
    /// The population objective evaluations, gradients and metric assemblies of those iterations.
    pub discarded_objective_evaluations: u64,
    pub discarded_gradient_evaluations: u64,
    pub discarded_metric_assemblies: u64,
}

/// How a fit that was left to choose its ODE solver chose it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OdeSolverRecord {
    /// The solver the fit ran on throughout; `declared` is the runtime policy's own.
    pub solver: OdeSolverChoice,
    pub reason: OdeSolverReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe: Option<OdeSolverProbe>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart: Option<OdeSolverRestart>,
}

/// The explicit candidates in the order they are tried.
const CANDIDATES: [OdeSolverChoice; 2] = [OdeSolverChoice::Vern7Jet, OdeSolverChoice::Tsit45Jet];

fn method_of(choice: OdeSolverChoice) -> Option<GenericOdeSolverMethod> {
    match choice {
        OdeSolverChoice::Vern7Jet => Some(GenericOdeSolverMethod::Vern7Jet),
        OdeSolverChoice::Tsit45Jet => Some(GenericOdeSolverMethod::Tsit45Jet),
        OdeSolverChoice::Declared | OdeSolverChoice::PerFit => None,
    }
}

/// `solver` on `choice`'s method at every derivative order, its tolerances unchanged.
fn solver_on(solver: GenericOdeSolverPolicy, choice: OdeSolverChoice) -> GenericOdeSolverPolicy {
    match method_of(choice) {
        Some(method) => GenericOdeSolverPolicy {
            value_only: method,
            first_order: method,
            second_order: method,
            higher_order: method,
            ..solver
        },
        None => solver,
    }
}

/// `policy` on `choice`: resolved, so nothing under it chooses again.
fn policy_on(policy: &RuntimePolicy, choice: OdeSolverChoice) -> RuntimePolicy {
    RuntimePolicy {
        execution: ExecutionPolicy {
            ode_solver: choice.taken(),
            ..policy.execution
        },
        generic_ode_solver: solver_on(policy.generic_ode_solver, choice),
        ..policy.clone()
    }
}

/// `policy` with the solver it declares and no choice left.
pub(crate) fn on_the_declared_solver(policy: &RuntimePolicy) -> RuntimePolicy {
    policy_on(policy, OdeSolverChoice::Declared)
}

/// `policy` for work that reads a fit: where the solver was left to the fit, the one the fit's
/// `execution` entry names, at the policy's own tolerances and step budget. A policy that declares
/// its solver is returned as it is.
pub fn with_the_fits_solver(
    policy: &RuntimePolicy,
    execution: Option<&ExecutionProvenance>,
) -> RuntimePolicy {
    if policy.execution.ode_solver != OdeSolverChoice::PerFit {
        return policy.clone();
    }
    policy_on(
        policy,
        execution.map_or(OdeSolverChoice::Declared, |execution| execution.ode_solver),
    )
}

/// [`with_the_fits_solver`] of the solver policy alone, for work that takes nothing else of a
/// runtime policy.
pub fn the_fits_solver(
    solver: GenericOdeSolverPolicy,
    execution: Option<&ExecutionProvenance>,
) -> GenericOdeSolverPolicy {
    execution.map_or(solver, |execution| solver_on(solver, execution.ode_solver))
}

/// Whether a fit of `plan` by `optimizer` is one whose solver may be left to it: a single-level
/// `LaplaceContinuous` or adaptive Gauss-Hermite fit by an optimizer that reads a joint pass, of a
/// plan an integrator solves. Every other fit keeps the declared solver and records nothing.
pub(crate) fn may_choose(
    optimizer: OptimizerKind,
    plan: &ExecutableModelPlan,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> bool {
    optimizer.fits_marginal_objective()
        && plan.is_numerically_integrated(policy.generic_ode_solver.backend)
        && matches!(
            mantra_engine::latent_structure(plan, "the ODE solver choice"),
            Ok(LatentStructure::SingleLevel)
        )
        && crate::joint_pass::reads_a_joint_pass(optimizer, plan, config)
}

/// What the request fixes that keeps the declared solver.
fn held_by_the_request(policy: &RuntimePolicy) -> Option<String> {
    let defaults = GenericOdeSolverPolicy::default();
    let solver = policy.generic_ode_solver;
    let methods = |solver: GenericOdeSolverPolicy| {
        (
            solver.value_only,
            solver.first_order,
            solver.second_order,
            solver.higher_order,
        )
    };
    if methods(solver) != methods(defaults) {
        return Some("the request names a solver method".into());
    }
    if solver.backend == GenericOdeBackendChoice::AffineSplit {
        return Some("the request declares the affine split".into());
    }
    if solver.linear_solver != GenericOdeLinearSolver::default() {
        return Some("the request declares the implicit methods' linear solver".into());
    }
    if !policy.execution.ode_gradient.is_forward() {
        return Some("the request declares an adjoint gradient".into());
    }
    if policy.execution.joint_pass == JointPassRealization::Direct {
        return Some("the request declares the direct joint pass".into());
    }
    None
}

/// One solver's value-only solves of every subject at `plan`'s parameters and the prior mean.
struct Probe {
    steps: u64,
    /// Subjects whose solve failed, and the first failure that is not the solver's own.
    failures: usize,
    refusal: Option<String>,
}

fn probe(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    solver: GenericOdeSolverPolicy,
) -> Probe {
    let eta = vec![0.0; plan.eta_dimension()];
    let solved = mantra_exec::map(mantra_exec::Axis::Subject, &population.subjects, |subject| {
        // A watch of its own, so that one subject's failure leaves every other subject's count
        // what it is.
        let ((outcome, recorder), _) = ExplicitWatch::run(|_| {
            mantra_engine::telemetry::record(|| {
                mantra_engine::simulate_subject_predictions(plan, subject, &eta, solver)
            })
        });
        (outcome.err(), recorder.snapshot().total_bdf_steps)
    });
    Probe {
        steps: solved.iter().map(|(_, steps)| steps).sum(),
        failures: solved.iter().filter(|(error, _)| error.is_some()).count(),
        refusal: solved
            .into_iter()
            .filter_map(|(error, _)| error)
            .find(|error| !matches!(error, MantraError::OdeSolverFailure { .. }))
            .map(|error| error.to_string()),
    }
}

fn cheap_enough(explicit: u64, declared: u64) -> bool {
    explicit as f64 <= STEP_RATIO_LIMIT * declared as f64
}

/// The solver for a fit of `plan` that may choose one.
fn choose(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> OdeSolverRecord {
    let kept = |reason, detail, probe| OdeSolverRecord {
        solver: OdeSolverChoice::Declared,
        reason,
        detail,
        probe,
        restart: None,
    };
    if let Some(held) = held_by_the_request(policy) {
        return kept(OdeSolverReason::HeldByTheRequest, Some(held), None);
    }
    let mut refusals = Vec::new();
    for candidate in CANDIDATES {
        let on = solver_on(policy.generic_ode_solver, candidate);
        let name = candidate.name();
        if let Some(refusal) = mantra_engine::factored_joint::refusal(plan, on) {
            refusals.push(format!("{name}: {refusal}"));
            continue;
        }
        if population
            .subjects
            .iter()
            .any(|subject| subject.start_equilibration().is_some())
        {
            refusals.push(format!(
                "{name}: a subject starts at an equilibrium, which the factored joint pass refuses"
            ));
            continue;
        }
        let explicit = probe(plan, population, on);
        if let Some(refusal) = explicit.refusal {
            refusals.push(format!("{name}: {refusal}"));
            continue;
        }
        let declared = probe(plan, population, policy.generic_ode_solver);
        let record = OdeSolverProbe {
            explicit: candidate,
            subjects: population.subjects.len(),
            declared_steps: declared.steps,
            explicit_steps: explicit.steps,
            explicit_failures: explicit.failures,
        };
        return if declared.failures > 0 {
            kept(OdeSolverReason::DeclaredFailsAtStart, None, Some(record))
        } else if explicit.failures > 0 {
            kept(OdeSolverReason::StiffAtStart, None, Some(record))
        } else if !cheap_enough(explicit.steps, declared.steps) {
            kept(OdeSolverReason::ExplicitTakesMoreSteps, None, Some(record))
        } else {
            OdeSolverRecord {
                solver: candidate,
                reason: OdeSolverReason::ExplicitTakesFewerSteps,
                detail: None,
                probe: Some(record),
                restart: None,
            }
        };
    }
    kept(
        OdeSolverReason::ExplicitRefused,
        Some(refusals.join("; ")),
        None,
    )
}

/// The attempt on an explicit pair that is running, as task context of its fit.
struct Attempt {
    watch: Arc<ExplicitWatch>,
    explicit: GenericOdeSolverPolicy,
    declared: GenericOdeSolverPolicy,
    /// The declared solver's steps at the start: an accepted point where the pair takes no more
    /// than its share of them needs no second solve.
    declared_steps: u64,
    progress: Mutex<Progress>,
}

#[derive(Default)]
struct Progress {
    iterations: usize,
    objective: u64,
    gradient: u64,
    metric: u64,
    more_steps: bool,
}

/// Compares the solvers again at a point the fit accepted, and gives the explicit pair up where it
/// is no longer the cheaper. Nothing outside an attempt.
pub(crate) fn point_accepted(plan: &ExecutableModelPlan, population: &SegmentedPopulation) {
    let Some(attempt) = mantra_exec::context::<Attempt>() else {
        return;
    };
    if attempt.watch.given_up() {
        return;
    }
    let explicit = probe(plan, population, attempt.explicit);
    if explicit.failures > 0 {
        attempt.watch.give_up();
        return;
    }
    if cheap_enough(explicit.steps, attempt.declared_steps) {
        return;
    }
    let declared = probe(plan, population, attempt.declared);
    if declared.failures == 0 && !cheap_enough(explicit.steps, declared.steps) {
        attempt.progress.lock().expect("the attempt's progress").more_steps = true;
        attempt.watch.give_up();
    }
}

/// Counts an iteration the attempt completed before it was given up.
pub(crate) fn iteration_completed(entry: &FitIteration) {
    let Some(attempt) = mantra_exec::context::<Attempt>() else {
        return;
    };
    if attempt.watch.given_up() {
        return;
    }
    let mut progress = attempt.progress.lock().expect("the attempt's progress");
    progress.iterations += 1;
    progress.objective += entry.evaluations.objective;
    progress.gradient += entry.evaluations.gradient;
    progress.metric += entry.evaluations.metric;
}

/// Runs `fit` on the solver it chooses for `plan` at its start, and again from its start on the
/// declared solver where the explicit pair has to be given up. `fit` is a function of the policy
/// alone.
pub(crate) fn run_on_one_solver<T>(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    fit: impl Fn(&RuntimePolicy) -> Result<T>,
) -> Result<(T, OdeSolverRecord)> {
    let mut record =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
            choose(plan, population, policy)
        })?;
    let declared = policy_on(policy, OdeSolverChoice::Declared);
    if record.solver == OdeSolverChoice::Declared {
        return Ok((fit(&declared)?, record));
    }
    let chosen = policy_on(policy, record.solver);
    let ((outcome, attempt), given_up) = ExplicitWatch::run(|watch| {
        let attempt = Arc::new(Attempt {
            watch: Arc::clone(watch),
            explicit: chosen.generic_ode_solver,
            declared: declared.generic_ode_solver,
            declared_steps: record.probe.map_or(0, |probe| probe.declared_steps),
            progress: Mutex::default(),
        });
        let outcome = mantra_exec::with_context(Arc::clone(&attempt), || fit(&chosen));
        (outcome, attempt)
    });
    let failed = match outcome {
        Ok(value) if !given_up => return Ok((value, record)),
        Err(error @ MantraError::Io(_)) => return Err(error),
        Ok(_) => None,
        Err(error) => Some(error),
    };
    let progress = attempt.progress.lock().expect("the attempt's progress");
    record.reason = if progress.more_steps {
        OdeSolverReason::MoreStepsDuringTheFit
    } else if given_up {
        OdeSolverReason::StiffDuringTheFit
    } else {
        record.detail = failed.map(|error| error.to_string());
        OdeSolverReason::ExplicitFitFailed
    };
    record.restart = Some(OdeSolverRestart {
        from: record.solver,
        completed_iterations: progress.iterations,
        discarded_objective_evaluations: progress.objective,
        discarded_gradient_evaluations: progress.gradient,
        discarded_metric_assemblies: progress.metric,
    });
    record.solver = OdeSolverChoice::Declared;
    Ok((fit(&declared)?, record))
}
