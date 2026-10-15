//! Solver and loop telemetry for diagnosing `generic_ode` fitting cost (issue #112 follow-up).
//!
//! Before this module, nothing in `crates/*/src` counted an ODE solve, a BDF step, a Newton
//! iteration, or an eta iteration outside a single subject's own [`crate::SubjectEvaluation`].
//! Every timing number in the repository was a whole-call lump sum produced by a binary under
//! `examples/`, which is why issue #112 could only be partially resolved: the measured symptom
//! ("~170-230 steps per solve regardless of segment duration") had at least three candidate
//! explanations — a Newton corrector running out of iterations, a start-up step-size ramp paid
//! afresh at every segment boundary, and a flat absolute tolerance applied across augmented
//! components whose magnitudes span many decades — and no way to tell them apart.
//!
//! diffsol already tracks exactly the counters that separate those three
//! (`OdeSolverStatistics`: steps, error-test failures, Newton iterations, Newton convergence
//! failures, and Jacobian/LU setups broken down by *cause*). This module accumulates them across
//! the many short segment solves a subject evaluation performs, split by derivative order, and
//! adds the loop-level counts (subject evaluations, conditional-mode iterations) that diffsol
//! cannot know about.
//!
//! **This is a diagnostic, not runtime policy.** Recording is process-global and off by default;
//! it is deliberately *not* a [`mantra_model::RuntimePolicy`] field, because policy is a
//! serialized artifact that travels in run bundles and schemas, and whether this process is
//! counting its own ODE steps is not a property of the scientific analysis being requested.
//! Enabling it changes no numerical result: every counter is a `Relaxed` atomic add on a path
//! that has just finished an adaptive implicit solve.
//!
//! Counters are additive across threads, so a rayon-parallel population evaluation accumulates
//! correctly, but the totals are *not* a deterministic function of thread count in the way
//! objective values are — a scheduling difference cannot change a step count, but a failed and
//! retried subject can. Treat these as cost evidence, never as a correctness gate.

use mantra_types::OdeSolverFailureKind;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Which derivative order a `generic_ode` segment solve was carrying. The four classes have
/// materially different augmented state widths and are driven by different callers, so lumping
/// them together hides the thing worth seeing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveOrder {
    /// Plain `bdf`, no sensitivity equations at all (`solve_ode_segment_value_only`, issue #117).
    /// Split out from `First` because measurement showed it has a completely different cost
    /// profile from the native sensitivity solve below, not just a smaller one.
    Value,
    /// Value and first-order forward sensitivities, via diffsol's native `bdf_sens`.
    First,
    /// Forward-over-forward second order (eta-only or joint `[fixed_log; eta]`).
    Second,
    /// Forward-over-forward third/fourth order.
    Higher,
    /// Issue #128: a `k`-direction first-order forward JVP via the plain-diffsol augmented-state
    /// pattern (`solve_ode_segment_directional`), bypassing diffsol's native `_sens` machinery
    /// entirely — a different cost profile from `First` even when `k` happens to equal
    /// `fixed_parameter_ids.len() + eta_ids.len()`, since `First` always pays for the full dense
    /// sensitivity augmentation.
    Directional,
    /// Issue #129 round 1: a checkpointed discrete-adjoint (vector-Jacobian product) solve via
    /// diffsol's native `rhs_adjoint_implicit`/`bdf_solver_adjoint` machinery
    /// (`solve_ode_segment_adjoint`). Unlike every other bucket, the *forward* pass here is plain
    /// (no augmentation at all — value-only, width `n`), and the cost this bucket measures is
    /// dominated by the single backward pass, which is independent of parameter count. Recorded
    /// separately from `Value`/`Directional` because both its forward and backward passes have a
    /// different cost profile from either.
    Adjoint,
    /// Issue #129 research question 2: a `(q+1)`-wide forward-over-forward second-order solve
    /// seeded with `q` dense eta-basis directions plus exactly one extra fixed-effect directional
    /// tangent (`seed_eta_second_order_theta_directional`), read off as `Qηθ_fixed · v` without
    /// ever forming the full joint Hessian. Distinct from `Second` because its augmented width is
    /// `q+1` regardless of `p`, not `q` (eta-only) or `p+q` (joint) — lumping it into `Second`
    /// would hide exactly the kind of shape difference that bucket already exists to separate out.
    ConditionalModeDirectional,
    /// Issue #129 research question 3: the widened `(p+q+1)`-dimensional joint fourth-order jet
    /// (`GradingPolicy::HessianVector`) underlying the exact matrix-free Laplace Hessian-vector
    /// product — one extra eta-typed direction column appended to `Second`/`Higher`'s own
    /// `[fixed_log; eta]` carrier, at a `HessianVector`-graded (not `Hessian`-graded) `d3`/`d4`
    /// cost profile. Distinct from `ConditionalModeDirectional` because this bucket runs at
    /// `max_order = 4` (needed for the Laplace log-determinant's own theta-sensitivity), not that
    /// bucket's second-order-only augmented solve.
    HessianVector,
}

impl SolveOrder {
    fn index(self) -> usize {
        match self {
            SolveOrder::Value => 0,
            SolveOrder::First => 1,
            SolveOrder::Second => 2,
            SolveOrder::Higher => 3,
            SolveOrder::Directional => 4,
            SolveOrder::Adjoint => 5,
            SolveOrder::ConditionalModeDirectional => 6,
            SolveOrder::HessianVector => 7,
        }
    }

    fn label(self) -> &'static str {
        match self {
            SolveOrder::Value => "value",
            SolveOrder::First => "first",
            SolveOrder::Second => "second",
            SolveOrder::Higher => "higher",
            SolveOrder::Directional => "directional",
            SolveOrder::Adjoint => "adjoint",
            SolveOrder::ConditionalModeDirectional => "conditional_mode_directional",
            SolveOrder::HessianVector => "hessian_vector",
        }
    }
}

const ORDER_COUNT: usize = 8;

static ENABLED: AtomicBool = AtomicBool::new(false);

// One array per counter, indexed by `SolveOrder::index`. Declared individually rather than as a
// struct-of-atomics so the hot path is a plain indexed `fetch_add` with no pointer chasing.
#[allow(clippy::declare_interior_mutable_const)]
const ZERO_COUNTER: AtomicU64 = AtomicU64::new(0);
static SOLVES: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static STEPS: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static ERROR_TEST_FAILURES: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static NEWTON_ITERATIONS: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static NEWTON_FAILURES: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static LU_SETUPS: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static LU_SETUPS_FROM_CONVERGENCE_FAIL: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static LU_SETUPS_FROM_ERROR_TEST_FAIL: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static AUGMENTED_STATE_WIDTH_SUM: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static SEGMENT_TARGETS: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
// Wall-clock nanoseconds spent in `OdeBuilder::build()` (construction + diffsol's internal HNW
// `h0` search), timed by the caller with `std::time::Instant` — diffsol's own `OdeSolverStatistics`
// has no counter for this (issue #120: this is what a `reset`-based redesign would actually save,
// as opposed to the BDF order/step-size ramp, which `reset` cannot preserve — see `ode.rs`'s
// `record_solve_telemetry` doc).
static CONSTRUCTION_WALL_TIME_NS: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
// Issue #14: the work behind a step, which the step counts alone do not show. diffsol's
// operators count right-hand-side calls, Jacobian evaluations and Jacobian-vector products
// (`OpStatistics`); the Rosenbrock steppers count their own, back-solves included. A solve that
// failed is counted too, with the work it did, under `FAILED_SOLVES` rather than `SOLVES`.
static RHS_EVALUATIONS: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static JACOBIAN_EVALUATIONS: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static JACOBIAN_PRODUCTS: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static BACK_SOLVES: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
// Steps a drive loop rejected after diffsol accepted them, because no step could start from the
// solution they reached (issue #14).
static DOMAIN_ROLLBACKS: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
static FAILED_SOLVES: [AtomicU64; ORDER_COUNT] = [ZERO_COUNTER; ORDER_COUNT];
const FAILURE_KIND_COUNT: usize = 6;
static FAILURES_BY_KIND: [AtomicU64; FAILURE_KIND_COUNT] = [ZERO_COUNTER; FAILURE_KIND_COUNT];

fn failure_index(kind: OdeSolverFailureKind) -> usize {
    match kind {
        OdeSolverFailureKind::SingularStageMatrix => 0,
        OdeSolverFailureKind::MinimumStepSizeReached => 1,
        OdeSolverFailureKind::StepBudgetExceeded => 2,
        OdeSolverFailureKind::NonlinearSolverDiverged => 3,
        OdeSolverFailureKind::Other => 4,
        OdeSolverFailureKind::NonFiniteState => 5,
    }
}

static SUBJECT_EVALUATIONS: AtomicU64 = AtomicU64::new(0);
static SUBJECT_EVALUATIONS_UNCONVERGED: AtomicU64 = AtomicU64::new(0);
static CONDITIONAL_MODE_ITERATIONS: AtomicU64 = AtomicU64::new(0);

// Issue #138's IFT predictor-corrector warm start: counts how often a predicted seed was
// actually used vs. fell back (to the last-accepted `eta_hat`, or cold start), split by fallback
// cause so a spike report can tell "predictor wasn't attempted here" apart from "predictor
// produced a non-finite/dimension-mismatched seed and was rejected".
static PREDICTOR_SEED_ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static PREDICTOR_SEED_USED: AtomicU64 = AtomicU64::new(0);
static PREDICTOR_SEED_FALLBACK_NONFINITE: AtomicU64 = AtomicU64::new(0);
static PREDICTOR_SEED_FALLBACK_UNAVAILABLE: AtomicU64 = AtomicU64::new(0);

// Issue #128 round 3: per-direction closure-call counters for the two closures round 2's
// batched-vs-dense investigation named as the likely source of *additional* (beyond Newton
// iteration count) overhead in diffsol's native sensitivity path — diffsol's own
// `OdeSolverStatistics` has no RHS/Jacobian/sens call-count field at all, so this can only be
// counted at the call site. Deliberately flat (not per-`SolveOrder`): each counter only ever fires
// from exactly one closure in exactly one solve path (`First`'s native `sens` closure,
// `Directional`'s block-diagonal `jac` closure), so a full `ORDER_COUNT`-wide array would be
// mostly unused.
static NATIVE_SENS_CLOSURE_CALLS: AtomicU64 = AtomicU64::new(0);
/// Issue #270: the explicit attempts of `GenericOdeSolverMethod::Auto` solves, how many fell back
/// to the implicit stepper, how many of those were given up for their pace before the step
/// budget, and the steps the attempts that fell back had taken.
static AUTO_EXPLICIT_ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static AUTO_EXPLICIT_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static AUTO_EXPLICIT_GIVEN_UP_ON_PACE: AtomicU64 = AtomicU64::new(0);
static AUTO_EXPLICIT_STEPS_DISCARDED: AtomicU64 = AtomicU64::new(0);
static DIRECTIONAL_JAC_CLOSURE_CALLS: AtomicU64 = AtomicU64::new(0);

// Issue #17, stage 0: counts of the per-call structural work a population evaluation repeats today,
// so the execution-layer and prepared-population work has a measured baseline to be compared with.
// Flat counters, read by [`execution_snapshot`]; kept out of [`TelemetrySnapshot`] so the
// `--solver-telemetry` document does not change shape.
static COVARIATE_PLAN_BINDS: AtomicU64 = AtomicU64::new(0);
/// `mantra_model::plan_body_copies()` at the last `reset`: that counter only grows.
static PLAN_BODY_COPIES_AT_RESET: AtomicU64 = AtomicU64::new(0);
static PLAN_COMPILES_AT_RESET: AtomicU64 = AtomicU64::new(0);
/// `mantra_model::plan_data_read_scans()` at the last `reset`, likewise.
static PLAN_DATA_READ_SCANS_AT_RESET: AtomicU64 = AtomicU64::new(0);
static MIXTURE_CLASS_PLAN_BINDS: AtomicU64 = AtomicU64::new(0);
static EVENT_STREAM_LOWERINGS: AtomicU64 = AtomicU64::new(0);
static RECORD_REPORT_ENTRIES: AtomicU64 = AtomicU64::new(0);
static CONDITIONAL_NLL_CALLS: [AtomicU64; CONDITIONAL_ORDER_COUNT] =
    [ZERO_COUNTER; CONDITIONAL_ORDER_COUNT];
static LINE_SEARCHES: AtomicU64 = AtomicU64::new(0);
static LINE_SEARCH_NOISE_STEPS: AtomicU64 = AtomicU64::new(0);
static LINE_SEARCH_FIRST_TRIAL_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static LINE_SEARCH_LATER_TRIAL_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static LINE_SEARCH_EXHAUSTED: AtomicU64 = AtomicU64::new(0);
static LINE_SEARCH_TRIALS: AtomicU64 = AtomicU64::new(0);

/// Turns recording on. Off by default; call [`reset`] first if a previous phase already recorded.
pub fn enable() {
    ENABLED.store(true, Ordering::Relaxed);
    mantra_exec::set_counting(true);
}

/// Turns recording off without clearing the counters, so a snapshot can be taken afterwards.
pub fn disable() {
    ENABLED.store(false, Ordering::Relaxed);
    mantra_exec::set_counting(false);
}

/// Whether recording is currently on.
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Clears every counter. Does not change the enabled flag.
pub fn reset() {
    mantra_exec::reset_counters();
    PLAN_BODY_COPIES_AT_RESET.store(mantra_model::plan_body_copies(), Ordering::Relaxed);
    PLAN_DATA_READ_SCANS_AT_RESET.store(mantra_model::plan_data_read_scans(), Ordering::Relaxed);
    PLAN_COMPILES_AT_RESET.store(mantra_model::plan_compiles(), Ordering::Relaxed);
    for order in 0..ORDER_COUNT {
        for counter in [
            &SOLVES,
            &STEPS,
            &ERROR_TEST_FAILURES,
            &NEWTON_ITERATIONS,
            &NEWTON_FAILURES,
            &LU_SETUPS,
            &LU_SETUPS_FROM_CONVERGENCE_FAIL,
            &LU_SETUPS_FROM_ERROR_TEST_FAIL,
            &AUGMENTED_STATE_WIDTH_SUM,
            &SEGMENT_TARGETS,
            &CONSTRUCTION_WALL_TIME_NS,
            &RHS_EVALUATIONS,
            &JACOBIAN_EVALUATIONS,
            &JACOBIAN_PRODUCTS,
            &BACK_SOLVES,
            &DOMAIN_ROLLBACKS,
            &FAILED_SOLVES,
        ] {
            counter[order].store(0, Ordering::Relaxed);
        }
    }
    for counter in &FAILURES_BY_KIND {
        counter.store(0, Ordering::Relaxed);
    }
    for counter in MAMMILLARY_SEGMENT_EXPONENTIALS
        .iter()
        .chain(&MAMMILLARY_RESPONSE_EXPONENTIALS)
    {
        counter.store(0, Ordering::Relaxed);
    }
    SUBJECT_EVALUATIONS.store(0, Ordering::Relaxed);
    SUBJECT_EVALUATIONS_UNCONVERGED.store(0, Ordering::Relaxed);
    CONDITIONAL_MODE_ITERATIONS.store(0, Ordering::Relaxed);
    PREDICTOR_SEED_ATTEMPTS.store(0, Ordering::Relaxed);
    PREDICTOR_SEED_USED.store(0, Ordering::Relaxed);
    PREDICTOR_SEED_FALLBACK_NONFINITE.store(0, Ordering::Relaxed);
    PREDICTOR_SEED_FALLBACK_UNAVAILABLE.store(0, Ordering::Relaxed);
    NATIVE_SENS_CLOSURE_CALLS.store(0, Ordering::Relaxed);
    AUTO_EXPLICIT_ATTEMPTS.store(0, Ordering::Relaxed);
    AUTO_EXPLICIT_FALLBACKS.store(0, Ordering::Relaxed);
    AUTO_EXPLICIT_GIVEN_UP_ON_PACE.store(0, Ordering::Relaxed);
    AUTO_EXPLICIT_STEPS_DISCARDED.store(0, Ordering::Relaxed);
    DIRECTIONAL_JAC_CLOSURE_CALLS.store(0, Ordering::Relaxed);
    for counter in [
        &COVARIATE_PLAN_BINDS,
        &MIXTURE_CLASS_PLAN_BINDS,
        &EVENT_STREAM_LOWERINGS,
        &RECORD_REPORT_ENTRIES,
        &LINE_SEARCHES,
        &LINE_SEARCH_NOISE_STEPS,
        &LINE_SEARCH_FIRST_TRIAL_ACCEPTED,
        &LINE_SEARCH_LATER_TRIAL_ACCEPTED,
        &LINE_SEARCH_EXHAUSTED,
        &LINE_SEARCH_TRIALS,
    ] {
        counter.store(0, Ordering::Relaxed);
    }
    for counter in &CONDITIONAL_NLL_CALLS {
        counter.store(0, Ordering::Relaxed);
    }
}

/// Which derivative order one subject-level conditional-objective call carried (issue #17).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConditionalOrder {
    /// The value alone: every line-search trial and every adaptive Gauss-Hermite value node.
    Value,
    /// Value and eta-gradient.
    Gradient,
    /// Value, eta-gradient and eta-Hessian: one per conditional-mode Newton iteration.
    Hessian,
    /// The joint `[fixed; residual; eta]` gradient or gradient and Hessian.
    Joint,
    /// The joint third- and fourth-order derivatives behind the Laplace closure.
    JointHigher,
}

const CONDITIONAL_ORDER_COUNT: usize = 5;

impl ConditionalOrder {
    fn index(self) -> usize {
        match self {
            ConditionalOrder::Value => 0,
            ConditionalOrder::Gradient => 1,
            ConditionalOrder::Hessian => 2,
            ConditionalOrder::Joint => 3,
            ConditionalOrder::JointHigher => 4,
        }
    }
}

/// Records one subject bound to its covariate values.
pub fn record_covariate_plan_bind() {
    if is_enabled() {
        COVARIATE_PLAN_BINDS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Records one plan bound to a `population_mixture` class (a clone, or a recompile when the class
/// overrides the random-effect covariance).
pub fn record_mixture_class_plan_bind() {
    if is_enabled() {
        MIXTURE_CLASS_PLAN_BINDS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Records one lowering of a subject's event stream for execution: the per-simulation clone, sort
/// and scheduler build a prepared population would do once.
pub fn record_event_stream_lowering() {
    if is_enabled() {
        EVENT_STREAM_LOWERINGS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Records `entries` per-record report entries enumerated for a subject-level operator: one
/// classified source record with its explicit zero matrix each. A report enumerates them; an
/// optimizer's own calls should enumerate none.
pub fn record_report_entries(entries: usize) {
    if is_enabled() {
        RECORD_REPORT_ENTRIES.fetch_add(entries as u64, Ordering::Relaxed);
    }
}

/// Records one subject-level conditional-objective call of the given order.
pub fn record_conditional_nll_call(order: ConditionalOrder) {
    if is_enabled() {
        CONDITIONAL_NLL_CALLS[order.index()].fetch_add(1, Ordering::Relaxed);
    }
}

/// How one conditional-mode backtracking line search ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineSearchEnd {
    /// The full step was taken unevaluated because the predicted decrease was under the noise floor.
    NoiseStep,
    /// A trial was accepted; `trials` counts the objective evaluations made, the accepted one included.
    Accepted { trials: u64 },
    /// No trial was accepted.
    Exhausted { trials: u64 },
    /// The full step was evaluated, could not be told from the starting point at the objective's
    /// resolution, and was taken: one evaluation, and a noise step.
    Undecided,
}

/// Records one conditional-mode line search. A search accepted on its first trial is the case in
/// which evaluating several trial steps at once would have been wasted work.
pub fn record_line_search(end: LineSearchEnd) {
    if !is_enabled() {
        return;
    }
    LINE_SEARCHES.fetch_add(1, Ordering::Relaxed);
    match end {
        LineSearchEnd::NoiseStep => {
            LINE_SEARCH_NOISE_STEPS.fetch_add(1, Ordering::Relaxed);
        }
        LineSearchEnd::Accepted { trials } => {
            LINE_SEARCH_TRIALS.fetch_add(trials, Ordering::Relaxed);
            if trials == 1 {
                LINE_SEARCH_FIRST_TRIAL_ACCEPTED.fetch_add(1, Ordering::Relaxed);
            } else {
                LINE_SEARCH_LATER_TRIAL_ACCEPTED.fetch_add(1, Ordering::Relaxed);
            }
        }
        LineSearchEnd::Exhausted { trials } => {
            LINE_SEARCH_TRIALS.fetch_add(trials, Ordering::Relaxed);
            LINE_SEARCH_EXHAUSTED.fetch_add(1, Ordering::Relaxed);
        }
        LineSearchEnd::Undecided => {
            LINE_SEARCH_TRIALS.fetch_add(1, Ordering::Relaxed);
            LINE_SEARCH_NOISE_STEPS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// A point-in-time read of the execution counters (issue #17).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExecutionTelemetry {
    /// Thread pools built (`mantra_exec`).
    pub pool_builds: u64,
    /// Parallel regions that crossed from their caller's thread into a pool.
    pub regions_entered: u64,
    /// Parallel regions that ran in the pool of the region enclosing them.
    pub regions_inherited: u64,
    /// Regions that asked for a thread count on a pool the execution layer did not build, and so
    /// did not get it. Zero unless an outer loop bypasses the execution layer.
    pub thread_requests_not_honoured: u64,
    /// Outer axes run on independent workers, and the workers they used.
    pub outer_axes: u64,
    pub outer_axis_workers: u64,
    /// Leaf axes mapped in parallel, and the tasks they ran on the subject and group axes.
    pub leaf_axes: u64,
    /// Leaf axes mapped outside every region (`mantra_exec`): they ran on the ambient pool
    /// whatever thread count was requested. An analysis under a thread request should map none.
    pub leaf_axes_outside_regions: u64,
    pub subject_tasks: u64,
    pub group_tasks: u64,
    /// Regions and axes opened from inside a leaf task (`mantra_exec`): a leaf task should open
    /// none.
    pub regions_inside_leaf_tasks: u64,
    /// Subjects bound to their covariate values. Each used to copy the whole compiled plan; a
    /// bind now shares the plan's body (see `plan_body_copies`).
    pub covariate_plan_binds: u64,
    /// Compiled plan bodies copied because a plan sharing one was written to
    /// (`mantra_model::plan_body_copies`), since the last `reset`. Counted whether or not
    /// recording is on, and by every thread of the process.
    pub plan_body_copies: u64,
    /// Model compilations (`mantra_model::plan_compiles`), since the last `reset`: the first
    /// one and every recompiling setter. Counted like `plan_body_copies`.
    pub plan_compiles: u64,
    /// Scans of a plan body's expressions for the covariate leaves they read
    /// (`mantra_model::plan_data_read_scans`), since the last `reset`. A bind used to make
    /// several; a body is now scanned once. Counted like `plan_body_copies`.
    pub plan_data_read_scans: u64,
    /// Plans bound to a mixture class.
    pub mixture_class_plan_binds: u64,
    /// Subject event streams lowered for execution.
    pub event_stream_lowerings: u64,
    /// Per-record report entries enumerated for subject-level operators (`mantra-information`).
    /// A fit should enumerate none: it reads an operator's numbers, not its report.
    pub record_report_entries: u64,
    pub conditional_nll_value_calls: u64,
    pub conditional_nll_gradient_calls: u64,
    pub conditional_nll_hessian_calls: u64,
    pub conditional_nll_joint_calls: u64,
    pub conditional_nll_joint_higher_calls: u64,
    pub line_searches: u64,
    pub line_search_noise_steps: u64,
    pub line_search_first_trial_accepted: u64,
    pub line_search_later_trial_accepted: u64,
    pub line_search_exhausted: u64,
    /// Objective evaluations made by line-search trials.
    pub line_search_trials: u64,
    /// `line_search_first_trial_accepted / (line_searches - line_search_noise_steps)`.
    pub line_search_first_trial_acceptance: f64,
}

/// Reads the execution counters.
pub fn execution_snapshot() -> ExecutionTelemetry {
    let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
    let calls = |order: ConditionalOrder| load(&CONDITIONAL_NLL_CALLS[order.index()]);
    let line_searches = load(&LINE_SEARCHES);
    let noise_steps = load(&LINE_SEARCH_NOISE_STEPS);
    let first = load(&LINE_SEARCH_FIRST_TRIAL_ACCEPTED);
    let regions = mantra_exec::counters();
    ExecutionTelemetry {
        pool_builds: regions.pool_builds,
        regions_entered: regions.regions_entered,
        regions_inherited: regions.regions_inherited,
        thread_requests_not_honoured: regions.requests_not_honoured,
        outer_axes: regions.outer_maps,
        outer_axis_workers: regions.outer_workers,
        leaf_axes: regions.leaf_maps,
        leaf_axes_outside_regions: regions.leaf_maps_outside_regions,
        subject_tasks: regions.leaf_tasks_on(mantra_exec::Axis::Subject),
        group_tasks: regions.leaf_tasks_on(mantra_exec::Axis::Group),
        regions_inside_leaf_tasks: regions.regions_inside_leaf_tasks,
        covariate_plan_binds: load(&COVARIATE_PLAN_BINDS),
        plan_body_copies: mantra_model::plan_body_copies()
            .saturating_sub(load(&PLAN_BODY_COPIES_AT_RESET)),
        plan_compiles: mantra_model::plan_compiles().saturating_sub(load(&PLAN_COMPILES_AT_RESET)),
        plan_data_read_scans: mantra_model::plan_data_read_scans()
            .saturating_sub(load(&PLAN_DATA_READ_SCANS_AT_RESET)),
        mixture_class_plan_binds: load(&MIXTURE_CLASS_PLAN_BINDS),
        event_stream_lowerings: load(&EVENT_STREAM_LOWERINGS),
        record_report_entries: load(&RECORD_REPORT_ENTRIES),
        conditional_nll_value_calls: calls(ConditionalOrder::Value),
        conditional_nll_gradient_calls: calls(ConditionalOrder::Gradient),
        conditional_nll_hessian_calls: calls(ConditionalOrder::Hessian),
        conditional_nll_joint_calls: calls(ConditionalOrder::Joint),
        conditional_nll_joint_higher_calls: calls(ConditionalOrder::JointHigher),
        line_searches,
        line_search_noise_steps: noise_steps,
        line_search_first_trial_accepted: first,
        line_search_later_trial_accepted: load(&LINE_SEARCH_LATER_TRIAL_ACCEPTED),
        line_search_exhausted: load(&LINE_SEARCH_EXHAUSTED),
        line_search_trials: load(&LINE_SEARCH_TRIALS),
        line_search_first_trial_acceptance: ratio(first, line_searches - noise_steps),
    }
}

/// Records one call of diffsol's native per-direction `sens` closure inside `solve_ode_segment`
/// (issue #128 round 3). A no-op when recording is disabled.
pub fn record_native_sens_closure_call() {
    if is_enabled() {
        NATIVE_SENS_CLOSURE_CALLS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Records one call of the block-diagonal Newton preconditioner's `jac` closure inside
/// `solve_ode_segment_directional` (issue #128 round 3). A no-op when recording is disabled.
pub fn record_directional_jac_closure_call() {
    if is_enabled() {
        DIRECTIONAL_JAC_CLOSURE_CALLS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Which outcome a predictor-corrector seed attempt (issue #138) had for one subject evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictorSeedOutcome {
    /// A finite predicted seed was built and used to warm-start the conditional-mode search.
    Used,
    /// The predictor produced a non-finite (NaN/Inf) coordinate and was rejected; the caller fell
    /// back to the last-accepted `eta_hat` (or cold start).
    FallbackNonFinite,
    /// No predictor state was available yet for this subject/coordinate (e.g. first outer
    /// iteration, or predictor policy off) — not a rejection, just nothing to predict from.
    FallbackUnavailable,
}

/// Records one predictor-corrector seed attempt (issue #138). A no-op when recording is disabled,
/// same as every other counter in this module.
pub fn record_predictor_seed_attempt(outcome: PredictorSeedOutcome) {
    if !is_enabled() {
        return;
    }
    PREDICTOR_SEED_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    match outcome {
        PredictorSeedOutcome::Used => PREDICTOR_SEED_USED.fetch_add(1, Ordering::Relaxed),
        PredictorSeedOutcome::FallbackNonFinite => {
            PREDICTOR_SEED_FALLBACK_NONFINITE.fetch_add(1, Ordering::Relaxed)
        }
        PredictorSeedOutcome::FallbackUnavailable => {
            PREDICTOR_SEED_FALLBACK_UNAVAILABLE.fetch_add(1, Ordering::Relaxed)
        }
    };
}

/// The generator dimensions the mammillary matrix-exponential counters keep apart; a larger
/// generator is counted in the last bucket.
const EXPONENTIAL_DIMENSIONS: usize = 65;
// Issue #92: matrix exponentials formed by `mammillary_linear`'s inferred backend, by the
// dimension of the augmented generator, for a segment step and for an absorption-history
// response.
static MAMMILLARY_SEGMENT_EXPONENTIALS: [AtomicU64; EXPONENTIAL_DIMENSIONS] =
    [ZERO_COUNTER; EXPONENTIAL_DIMENSIONS];
static MAMMILLARY_RESPONSE_EXPONENTIALS: [AtomicU64; EXPONENTIAL_DIMENSIONS] =
    [ZERO_COUNTER; EXPONENTIAL_DIMENSIONS];

/// What one matrix exponential of the mammillary matrix-exponential backend was formed for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExponentialUse {
    /// The step of the disposition and its depots over a segment.
    Segment,
    /// One dose's absorption-history input convolved with the disposition.
    AbsorptionResponse,
}

/// Records one matrix exponential of a `dimension`-square generator formed by the mammillary
/// matrix-exponential backend.
pub(crate) fn record_mammillary_exponential(purpose: ExponentialUse, dimension: usize) {
    if !is_enabled() {
        return;
    }
    let bucket = dimension.min(EXPONENTIAL_DIMENSIONS - 1);
    let counters = match purpose {
        ExponentialUse::Segment => &MAMMILLARY_SEGMENT_EXPONENTIALS,
        ExponentialUse::AbsorptionResponse => &MAMMILLARY_RESPONSE_EXPONENTIALS,
    };
    counters[bucket].fetch_add(1, Ordering::Relaxed);
}

/// Matrix exponentials one kernel backend formed at one generator dimension (issue #92).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MatrixExponentialTelemetry {
    /// The authored component kind.
    pub kernel: String,
    /// The backend that formed them.
    pub backend: String,
    /// `segment` (the step of the state) or `absorption_response` (a dose history's input).
    pub purpose: String,
    /// The augmented generator's dimension; the last bucket counts every larger one.
    pub dimension: usize,
    pub exponentials: u64,
}

fn mammillary_exponential_rows() -> Vec<MatrixExponentialTelemetry> {
    let mut rows = Vec::new();
    for (purpose, counters) in [
        ("segment", &MAMMILLARY_SEGMENT_EXPONENTIALS),
        ("absorption_response", &MAMMILLARY_RESPONSE_EXPONENTIALS),
    ] {
        for (dimension, counter) in counters.iter().enumerate() {
            let exponentials = counter.load(Ordering::Relaxed);
            if exponentials > 0 {
                rows.push(MatrixExponentialTelemetry {
                    kernel: "mammillary_linear".into(),
                    backend: "matrix_exponential".into(),
                    purpose: purpose.into(),
                    dimension,
                    exponentials,
                });
            }
        }
    }
    rows
}

/// Records the explicit attempt of one `Auto` solve, and whether it fell back.
pub(crate) fn record_auto_explicit_attempt(fell_back: bool) {
    if !is_enabled() {
        return;
    }
    AUTO_EXPLICIT_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    if fell_back {
        AUTO_EXPLICIT_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Records the steps an explicit attempt had taken when its drive stopped it, for its pace or
/// for its budget.
pub(crate) fn record_auto_explicit_steps_discarded(steps: usize, for_its_pace: bool) {
    if !is_enabled() {
        return;
    }
    AUTO_EXPLICIT_STEPS_DISCARDED.fetch_add(steps as u64, Ordering::Relaxed);
    if for_its_pace {
        AUTO_EXPLICIT_GIVEN_UP_ON_PACE.fetch_add(1, Ordering::Relaxed);
    }
}

/// The diffsol-side counters for one segment solve, as read from `OdeSolverStatistics` and the
/// right-hand side's `OpStatistics` after the stepping loop finishes or fails.
#[derive(Debug, Clone, Copy, Default)]
pub struct SegmentSolveStatistics {
    pub steps: u64,
    pub error_test_failures: u64,
    pub newton_iterations: u64,
    pub newton_failures: u64,
    pub linear_solver_setups: u64,
    pub linear_solver_setups_from_convergence_fail: u64,
    pub linear_solver_setups_from_error_test_fail: u64,
    /// Right-hand-side calls (a forward-differenced Jacobian's columns included).
    pub rhs_evaluations: u64,
    /// Jacobian matrices evaluated, by the closure or by forward differences.
    pub jacobian_evaluations: u64,
    /// Jacobian-vector products.
    pub jacobian_products: u64,
    /// Linear back-solves with a factored stage matrix, where the stepper counts them (the
    /// Rosenbrock steppers: one per stage). diffsol does not count its own; a Newton iteration
    /// makes one.
    pub back_solves: u64,
    /// Steps rejected after diffsol accepted them: the solution a step reached lay outside the
    /// right-hand side's domain, so no step could start from it (`ode.rs`'s `DomainRollback`).
    pub domain_rollbacks: u64,
    /// How the solve failed, if it did.
    pub failure: Option<OdeSolverFailureKind>,
}

/// Records one `generic_ode` segment (or batched run) solve, completed or failed.
///
/// `augmented_state_width` is the full diffsol state length, so
/// `augmented_state_width_sum / solves` in a snapshot gives the mean augmented width actually
/// integrated — the quantity the graded-jet work is meant to move. `targets` is the number of
/// record times the solve wrote out, which is 1 for a per-record solve and >1 for a batched
/// observation run, so `segment_targets / solves` shows how much batching is actually happening.
/// `construction_wall_time_ns` is the caller-measured wall time of the `OdeBuilder::build()` call
/// that produced this solve's solver instance — kept as a plain argument rather than a
/// `SegmentSolveStatistics` field because it is timed by the caller, not read from diffsol's own
/// `OdeSolverStatistics`.
pub fn record_segment_solve(
    order: SolveOrder,
    augmented_state_width: usize,
    targets: usize,
    statistics: SegmentSolveStatistics,
    construction_wall_time_ns: u64,
) {
    if !is_enabled() {
        return;
    }
    let i = order.index();
    match statistics.failure {
        None => SOLVES[i].fetch_add(1, Ordering::Relaxed),
        Some(kind) => {
            FAILURES_BY_KIND[failure_index(kind)].fetch_add(1, Ordering::Relaxed);
            FAILED_SOLVES[i].fetch_add(1, Ordering::Relaxed)
        }
    };
    RHS_EVALUATIONS[i].fetch_add(statistics.rhs_evaluations, Ordering::Relaxed);
    JACOBIAN_EVALUATIONS[i].fetch_add(statistics.jacobian_evaluations, Ordering::Relaxed);
    JACOBIAN_PRODUCTS[i].fetch_add(statistics.jacobian_products, Ordering::Relaxed);
    BACK_SOLVES[i].fetch_add(statistics.back_solves, Ordering::Relaxed);
    DOMAIN_ROLLBACKS[i].fetch_add(statistics.domain_rollbacks, Ordering::Relaxed);
    AUGMENTED_STATE_WIDTH_SUM[i].fetch_add(augmented_state_width as u64, Ordering::Relaxed);
    SEGMENT_TARGETS[i].fetch_add(targets as u64, Ordering::Relaxed);
    CONSTRUCTION_WALL_TIME_NS[i].fetch_add(construction_wall_time_ns, Ordering::Relaxed);
    STEPS[i].fetch_add(statistics.steps, Ordering::Relaxed);
    ERROR_TEST_FAILURES[i].fetch_add(statistics.error_test_failures, Ordering::Relaxed);
    NEWTON_ITERATIONS[i].fetch_add(statistics.newton_iterations, Ordering::Relaxed);
    NEWTON_FAILURES[i].fetch_add(statistics.newton_failures, Ordering::Relaxed);
    LU_SETUPS[i].fetch_add(statistics.linear_solver_setups, Ordering::Relaxed);
    LU_SETUPS_FROM_CONVERGENCE_FAIL[i].fetch_add(
        statistics.linear_solver_setups_from_convergence_fail,
        Ordering::Relaxed,
    );
    LU_SETUPS_FROM_ERROR_TEST_FAIL[i].fetch_add(
        statistics.linear_solver_setups_from_error_test_fail,
        Ordering::Relaxed,
    );
}

/// Records one completed conditional-mode (empirical-Bayes) search for one subject.
pub fn record_subject_evaluation(iterations: usize, converged: bool) {
    if !is_enabled() {
        return;
    }
    SUBJECT_EVALUATIONS.fetch_add(1, Ordering::Relaxed);
    if !converged {
        SUBJECT_EVALUATIONS_UNCONVERGED.fetch_add(1, Ordering::Relaxed);
    }
    CONDITIONAL_MODE_ITERATIONS.fetch_add(iterations as u64, Ordering::Relaxed);
}

/// Per-derivative-order totals plus the derived per-solve means that make them readable.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OrderTelemetry {
    pub order: String,
    pub solves: u64,
    pub segment_targets: u64,
    pub steps: u64,
    pub error_test_failures: u64,
    pub newton_iterations: u64,
    pub newton_failures: u64,
    pub linear_solver_setups: u64,
    pub linear_solver_setups_from_convergence_fail: u64,
    pub linear_solver_setups_from_error_test_fail: u64,
    /// Mean diffsol state length integrated per solve.
    pub mean_augmented_state_width: f64,
    /// Mean BDF steps per solve. The ~170-230 figure issue #112 measured.
    pub mean_steps_per_solve: f64,
    /// Mean record times written out per solve; 1.0 means no observation-run batching happened.
    pub mean_targets_per_solve: f64,
    /// Mean Newton iterations per accepted-or-rejected step. **This is the #116 discriminator.**
    /// diffsol's default `max_nonlinear_solver_iterations` is 10; a value near that cap means the
    /// corrector is the constraint, and a value near 1-2 means it is not.
    pub mean_newton_iterations_per_step: f64,
    /// Fraction of steps rejected by the local error test. High means accuracy-limited.
    pub error_test_failure_rate: f64,
    /// Total wall-clock nanoseconds spent in `OdeBuilder::build()` across every solve of this
    /// order (issue #120: the slice a `reset`-based redesign would actually save).
    pub construction_wall_time_ns: u64,
    /// Mean `OdeBuilder::build()` wall-clock nanoseconds per solve of this order.
    pub mean_construction_wall_time_ns: f64,
    /// Issue #14: right-hand-side calls, Jacobian evaluations, Jacobian-vector products and
    /// counted back-solves (see `SegmentSolveStatistics`), and the solves that failed. Every
    /// other counter in this row includes the work of a failed solve; `solves` does not count it.
    #[serde(default)]
    pub rhs_evaluations: u64,
    #[serde(default)]
    pub jacobian_evaluations: u64,
    #[serde(default)]
    pub jacobian_products: u64,
    #[serde(default)]
    pub back_solves: u64,
    #[serde(default)]
    pub domain_rollbacks: u64,
    #[serde(default)]
    pub failed_solves: u64,
}

/// Failed `generic_ode` solves by their typed kind (issue #14).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SolverFailureCounts {
    pub singular_stage_matrix: u64,
    pub minimum_step_size_reached: u64,
    pub step_budget_exceeded: u64,
    pub nonlinear_solver_diverged: u64,
    #[serde(default)]
    pub non_finite_state: u64,
    pub other: u64,
}

/// A point-in-time read of every counter.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TelemetrySnapshot {
    pub schema_version: String,
    pub by_order: Vec<OrderTelemetry>,
    pub subject_evaluations: u64,
    pub subject_evaluations_unconverged: u64,
    pub conditional_mode_iterations: u64,
    /// Mean damped-Newton / Fisher-scoring iterations per conditional-mode search.
    pub mean_conditional_mode_iterations: f64,
    /// Total `generic_ode` segment solves across every order.
    pub total_segment_solves: u64,
    /// Total BDF steps across every order — the single number to watch shrink.
    pub total_bdf_steps: u64,
    /// Issue #138 IFT predictor-corrector: total seed attempts, how many produced a used
    /// prediction vs. fell back, and the derived fallback rate — the decision-gate evidence the
    /// issue's "Evaluation" section asks for (predictor fallback rate).
    pub predictor_seed_attempts: u64,
    pub predictor_seed_used: u64,
    pub predictor_seed_fallback_nonfinite: u64,
    pub predictor_seed_fallback_unavailable: u64,
    pub predictor_seed_fallback_rate: f64,
    /// Issue #128 round 3: total calls to diffsol's native per-direction `sens` closure across
    /// every `First`-order solve in the snapshot window.
    pub native_sens_closure_calls: u64,
    /// Issue #128 round 3: total calls to the block-diagonal `jac` closure across every
    /// `Directional`-order solve in the snapshot window.
    pub directional_jac_closure_calls: u64,
    /// `native_sens_closure_calls / by_order[First].solves`.
    pub mean_native_sens_closure_calls_per_solve: f64,
    /// `directional_jac_closure_calls / by_order[Directional].solves`.
    pub mean_directional_jac_closure_calls_per_solve: f64,
    /// Issue #270: explicit (`tsit45`) attempts made by `auto` solves. An attempt that fell back
    /// is a failed solve in its `by_order` row and in `solver_failures` (issue #14), with the
    /// steps it took.
    #[serde(default)]
    pub auto_explicit_attempts: u64,
    /// Those that fell back to `bdf`.
    #[serde(default)]
    pub auto_explicit_fallbacks: u64,
    /// The drives of those attempts that were given up for their pace before the step budget.
    #[serde(default)]
    pub auto_explicit_given_up_on_pace: u64,
    /// Steps taken by drives that were given up or ran out of budget: the work a fallback throws
    /// away.
    #[serde(default)]
    pub auto_explicit_steps_discarded: u64,
    /// Issue #14: failed solves by kind, across every order.
    #[serde(default)]
    pub solver_failures: SolverFailureCounts,
    /// Issue #92: matrix exponentials formed by a backend compilation inferred, by generator
    /// dimension; empty (and absent from the JSON) when none was.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matrix_exponential_propagations: Vec<MatrixExponentialTelemetry>,
}

pub const TELEMETRY_SNAPSHOT_SCHEMA: &str = "mantra.solver-telemetry/v1alpha1";

fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

/// Reads every counter. Safe to call while recording is on, though a concurrent evaluation makes
/// the individual counters mutually slightly stale.
pub fn snapshot() -> TelemetrySnapshot {
    let mut by_order = Vec::with_capacity(ORDER_COUNT);
    let mut total_segment_solves = 0;
    let mut total_bdf_steps = 0;
    for order in [
        SolveOrder::Value,
        SolveOrder::First,
        SolveOrder::Second,
        SolveOrder::Higher,
        SolveOrder::Directional,
        SolveOrder::Adjoint,
        SolveOrder::ConditionalModeDirectional,
        SolveOrder::HessianVector,
    ] {
        let i = order.index();
        let load = |c: &[AtomicU64; ORDER_COUNT]| c[i].load(Ordering::Relaxed);
        let solves = load(&SOLVES);
        let steps = load(&STEPS);
        let error_test_failures = load(&ERROR_TEST_FAILURES);
        let newton_iterations = load(&NEWTON_ITERATIONS);
        total_segment_solves += solves;
        total_bdf_steps += steps;
        by_order.push(OrderTelemetry {
            order: order.label().to_string(),
            solves,
            segment_targets: load(&SEGMENT_TARGETS),
            steps,
            error_test_failures,
            newton_iterations,
            newton_failures: load(&NEWTON_FAILURES),
            linear_solver_setups: load(&LU_SETUPS),
            linear_solver_setups_from_convergence_fail: load(&LU_SETUPS_FROM_CONVERGENCE_FAIL),
            linear_solver_setups_from_error_test_fail: load(&LU_SETUPS_FROM_ERROR_TEST_FAIL),
            mean_augmented_state_width: ratio(load(&AUGMENTED_STATE_WIDTH_SUM), solves),
            mean_steps_per_solve: ratio(steps, solves),
            mean_targets_per_solve: ratio(load(&SEGMENT_TARGETS), solves),
            construction_wall_time_ns: load(&CONSTRUCTION_WALL_TIME_NS),
            mean_construction_wall_time_ns: ratio(load(&CONSTRUCTION_WALL_TIME_NS), solves),
            // Steps here are *accepted* steps; error-test failures are rejected trial steps that
            // also ran the corrector, so the denominator is their sum.
            mean_newton_iterations_per_step: ratio(newton_iterations, steps + error_test_failures),
            error_test_failure_rate: ratio(error_test_failures, steps + error_test_failures),
            rhs_evaluations: load(&RHS_EVALUATIONS),
            jacobian_evaluations: load(&JACOBIAN_EVALUATIONS),
            jacobian_products: load(&JACOBIAN_PRODUCTS),
            back_solves: load(&BACK_SOLVES),
            domain_rollbacks: load(&DOMAIN_ROLLBACKS),
            failed_solves: load(&FAILED_SOLVES),
        });
    }
    let subject_evaluations = SUBJECT_EVALUATIONS.load(Ordering::Relaxed);
    let conditional_mode_iterations = CONDITIONAL_MODE_ITERATIONS.load(Ordering::Relaxed);
    let predictor_seed_attempts = PREDICTOR_SEED_ATTEMPTS.load(Ordering::Relaxed);
    let predictor_seed_used = PREDICTOR_SEED_USED.load(Ordering::Relaxed);
    let predictor_seed_fallback_nonfinite =
        PREDICTOR_SEED_FALLBACK_NONFINITE.load(Ordering::Relaxed);
    let predictor_seed_fallback_unavailable =
        PREDICTOR_SEED_FALLBACK_UNAVAILABLE.load(Ordering::Relaxed);
    let native_sens_closure_calls = NATIVE_SENS_CLOSURE_CALLS.load(Ordering::Relaxed);
    let directional_jac_closure_calls = DIRECTIONAL_JAC_CLOSURE_CALLS.load(Ordering::Relaxed);
    let first_solves = by_order[SolveOrder::First.index()].solves;
    let directional_solves = by_order[SolveOrder::Directional.index()].solves;
    TelemetrySnapshot {
        schema_version: TELEMETRY_SNAPSHOT_SCHEMA.to_string(),
        by_order,
        subject_evaluations,
        subject_evaluations_unconverged: SUBJECT_EVALUATIONS_UNCONVERGED.load(Ordering::Relaxed),
        conditional_mode_iterations,
        mean_conditional_mode_iterations: ratio(conditional_mode_iterations, subject_evaluations),
        total_segment_solves,
        total_bdf_steps,
        predictor_seed_attempts,
        predictor_seed_used,
        predictor_seed_fallback_nonfinite,
        predictor_seed_fallback_unavailable,
        predictor_seed_fallback_rate: ratio(
            predictor_seed_fallback_nonfinite + predictor_seed_fallback_unavailable,
            predictor_seed_attempts,
        ),
        native_sens_closure_calls,
        directional_jac_closure_calls,
        mean_native_sens_closure_calls_per_solve: ratio(native_sens_closure_calls, first_solves),
        mean_directional_jac_closure_calls_per_solve: ratio(
            directional_jac_closure_calls,
            directional_solves,
        ),
        auto_explicit_attempts: AUTO_EXPLICIT_ATTEMPTS.load(Ordering::Relaxed),
        auto_explicit_fallbacks: AUTO_EXPLICIT_FALLBACKS.load(Ordering::Relaxed),
        auto_explicit_given_up_on_pace: AUTO_EXPLICIT_GIVEN_UP_ON_PACE.load(Ordering::Relaxed),
        auto_explicit_steps_discarded: AUTO_EXPLICIT_STEPS_DISCARDED.load(Ordering::Relaxed),
        solver_failures: {
            let load = |kind| FAILURES_BY_KIND[failure_index(kind)].load(Ordering::Relaxed);
            SolverFailureCounts {
                singular_stage_matrix: load(OdeSolverFailureKind::SingularStageMatrix),
                minimum_step_size_reached: load(OdeSolverFailureKind::MinimumStepSizeReached),
                step_budget_exceeded: load(OdeSolverFailureKind::StepBudgetExceeded),
                nonlinear_solver_diverged: load(OdeSolverFailureKind::NonlinearSolverDiverged),
                non_finite_state: load(OdeSolverFailureKind::NonFiniteState),
                other: load(OdeSolverFailureKind::Other),
            }
        },
        matrix_exponential_propagations: mammillary_exponential_rows(),
    }
}

/// Guards the process-global counters above so tests that call `enable`/`reset`/`snapshot` don't
/// race each other — used by this module's own tests, by `ode::tests`' batching-regression tests
/// (issue #124), and by `occasion_execution::tests`' `generic_ode` occasion-aware tests (issue
/// #173), which are the only other places in this crate that touch telemetry state.
#[cfg(test)]
pub(crate) static TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Locks [`TEST_SERIAL`], recovering from a poisoned mutex instead of panicking (issue #173): a
/// single unrelated test panic while holding the guard used to poison it permanently, so every
/// later test in the same run that took the guard purely defensively (never touching the counters
/// itself) panicked too — turning one real failure into a cascade of unrelated-looking ones. The
/// counters this guards are already only ever read/written under the lock, so inheriting a
/// possibly-torn state from a panicked holder is a non-issue: the next caller's own `reset()`
/// clears it before use.
#[cfg(test)]
pub(crate) fn test_guard() -> std::sync::MutexGuard<'static, ()> {
    TEST_SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(steps: u64, newton: u64) -> SegmentSolveStatistics {
        SegmentSolveStatistics {
            steps,
            newton_iterations: newton,
            ..Default::default()
        }
    }

    #[test]
    fn disabled_recording_leaves_every_counter_at_zero() {
        let _guard = test_guard();
        reset();
        disable();
        record_segment_solve(SolveOrder::Second, 14, 1, stats(200, 400), 1_000);
        record_subject_evaluation(6, true);
        let snap = snapshot();
        assert_eq!(snap.total_segment_solves, 0);
        assert_eq!(snap.total_bdf_steps, 0);
        assert_eq!(snap.subject_evaluations, 0);
        assert_eq!(
            snap.by_order[SolveOrder::Second.index()].construction_wall_time_ns,
            0
        );
    }

    #[test]
    fn snapshot_separates_orders_and_derives_the_newton_discriminator() {
        let _guard = test_guard();
        reset();
        enable();
        // Two second-order solves: 100 accepted steps and 25 rejected, 250 Newton iterations.
        for _ in 0..2 {
            record_segment_solve(
                SolveOrder::Second,
                14,
                1,
                SegmentSolveStatistics {
                    steps: 50,
                    error_test_failures: 12,
                    newton_iterations: 125,
                    ..Default::default()
                },
                3_000,
            );
        }
        // One higher-order solve on a batched run of 3 targets.
        record_segment_solve(SolveOrder::Higher, 420, 3, stats(180, 200), 500);
        record_subject_evaluation(6, true);
        record_subject_evaluation(200, false);
        disable();

        let snap = snapshot();
        let second = &snap.by_order[SolveOrder::Second.index()];
        assert_eq!(second.solves, 2);
        assert_eq!(second.steps, 100);
        assert_eq!(second.mean_steps_per_solve, 50.0);
        assert_eq!(second.mean_augmented_state_width, 14.0);
        assert_eq!(second.mean_targets_per_solve, 1.0);
        // 250 Newton iterations over 100 accepted + 24 rejected steps.
        assert!((second.mean_newton_iterations_per_step - 250.0 / 124.0).abs() < 1e-12);
        assert!((second.error_test_failure_rate - 24.0 / 124.0).abs() < 1e-12);
        // Two solves, 3,000 ns each recorded above.
        assert_eq!(second.construction_wall_time_ns, 6_000);
        assert_eq!(second.mean_construction_wall_time_ns, 3_000.0);

        let higher = &snap.by_order[SolveOrder::Higher.index()];
        assert_eq!(higher.solves, 1);
        assert_eq!(higher.mean_targets_per_solve, 3.0);
        assert_eq!(higher.mean_augmented_state_width, 420.0);
        assert_eq!(higher.construction_wall_time_ns, 500);

        // First order and value-only both untouched.
        assert_eq!(snap.by_order[SolveOrder::First.index()].solves, 0);
        assert_eq!(snap.by_order[SolveOrder::Value.index()].solves, 0);

        assert_eq!(snap.total_segment_solves, 3);
        assert_eq!(snap.total_bdf_steps, 280);
        assert_eq!(snap.subject_evaluations, 2);
        assert_eq!(snap.subject_evaluations_unconverged, 1);
        assert_eq!(snap.conditional_mode_iterations, 206);
        assert_eq!(snap.mean_conditional_mode_iterations, 103.0);
        reset();
    }

    #[test]
    fn reset_clears_counters_but_not_the_enabled_flag() {
        let _guard = test_guard();
        reset();
        enable();
        record_segment_solve(SolveOrder::First, 6, 1, stats(10, 20), 2_000);
        assert_eq!(snapshot().total_bdf_steps, 10);
        assert_eq!(
            snapshot().by_order[SolveOrder::First.index()].construction_wall_time_ns,
            2_000
        );
        reset();
        assert_eq!(snapshot().total_bdf_steps, 0);
        assert_eq!(
            snapshot().by_order[SolveOrder::First.index()].construction_wall_time_ns,
            0
        );
        assert!(is_enabled());
        disable();
    }
}
