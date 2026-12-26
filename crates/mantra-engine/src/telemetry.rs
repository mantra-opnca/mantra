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
//! **This is a diagnostic, not runtime policy.** A [`Recorder`] counts the work run inside it
//! ([`Recorder::run`], [`record`]) and nothing else: it is installed as `mantra_exec` task
//! context, so it reaches every worker the work fans out to, and two recorders, or a recorder and
//! work nobody records, never see each other's counts (issue #174; the process-global switch it
//! replaced let any test read every other test's work). It is deliberately *not* a
//! [`mantra_model::RuntimePolicy`] field, because policy is a serialized artifact that travels in
//! run bundles and schemas, and whether this process is counting its own ODE steps is not a
//! property of the scientific analysis being requested. Recording changes no numerical result:
//! every counter is a `Relaxed` atomic add, and with no recorder anywhere in the process a count
//! is one relaxed load.
//!
//! Counters are additive across threads, so a parallel population evaluation accumulates
//! correctly, but the totals are *not* a deterministic function of thread count in the way
//! objective values are — a scheduling difference cannot change a step count, but a failed and
//! retried subject can. Treat these as cost evidence, never as a correctness gate.

use mantra_types::OdeSolverFailureKind;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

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
const FAILURE_KIND_COUNT: usize = 6;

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

fn zeros<const N: usize>() -> [AtomicU64; N] {
    std::array::from_fn(|_| AtomicU64::new(0))
}

/// The counts of one [`Recorder`]. Each per-order array is indexed by `SolveOrder::index`.
struct EngineCounters {
    solves: [AtomicU64; ORDER_COUNT],
    steps: [AtomicU64; ORDER_COUNT],
    error_test_failures: [AtomicU64; ORDER_COUNT],
    newton_iterations: [AtomicU64; ORDER_COUNT],
    newton_failures: [AtomicU64; ORDER_COUNT],
    lu_setups: [AtomicU64; ORDER_COUNT],
    lu_setups_from_convergence_fail: [AtomicU64; ORDER_COUNT],
    lu_setups_from_error_test_fail: [AtomicU64; ORDER_COUNT],
    augmented_state_width_sum: [AtomicU64; ORDER_COUNT],
    segment_targets: [AtomicU64; ORDER_COUNT],
    /// Wall-clock nanoseconds spent in `OdeBuilder::build()` (construction + diffsol's internal
    /// HNW `h0` search), timed by the caller with `std::time::Instant`: diffsol's own
    /// `OdeSolverStatistics` has no counter for this (issue #120: this is what a `reset`-based
    /// redesign would actually save, as opposed to the BDF order/step-size ramp, which `reset`
    /// cannot preserve; see `ode.rs`'s `record_solve_telemetry` doc).
    construction_wall_time_ns: [AtomicU64; ORDER_COUNT],
    /// Issue #14: the work behind a step, which the step counts alone do not show. diffsol's
    /// operators count right-hand-side calls, Jacobian evaluations and Jacobian-vector products
    /// (`OpStatistics`); the Rosenbrock steppers count their own, back-solves included. A solve
    /// that failed is counted too, with the work it did, under `failed_solves` rather than
    /// `solves`.
    rhs_evaluations: [AtomicU64; ORDER_COUNT],
    jacobian_evaluations: [AtomicU64; ORDER_COUNT],
    jacobian_products: [AtomicU64; ORDER_COUNT],
    back_solves: [AtomicU64; ORDER_COUNT],
    /// Steps a drive loop rejected after diffsol accepted them, because no step could start from
    /// the solution they reached (issue #14).
    domain_rollbacks: [AtomicU64; ORDER_COUNT],
    failed_solves: [AtomicU64; ORDER_COUNT],
    failures_by_kind: [AtomicU64; FAILURE_KIND_COUNT],
    subject_evaluations: AtomicU64,
    subject_evaluations_unconverged: AtomicU64,
    conditional_mode_iterations: AtomicU64,
    /// Issue #138's IFT predictor-corrector warm start: how often a predicted seed was used or
    /// fell back (to the last-accepted `eta_hat`, or cold start), split by fallback cause so a
    /// spike report can tell "predictor wasn't attempted here" apart from "predictor produced a
    /// non-finite/dimension-mismatched seed and was rejected".
    predictor_seed_attempts: AtomicU64,
    predictor_seed_used: AtomicU64,
    predictor_seed_fallback_nonfinite: AtomicU64,
    predictor_seed_fallback_unavailable: AtomicU64,
    /// Issue #128: calls of the two closures named as a source of overhead beyond the Newton
    /// iteration count in diffsol's native sensitivity path, which `OdeSolverStatistics` does not
    /// count. Flat, not per order: each fires from one closure in one solve path (`First`'s native
    /// `sens` closure, `Directional`'s block-diagonal `jac` closure).
    native_sens_closure_calls: AtomicU64,
    directional_jac_closure_calls: AtomicU64,
    /// Issue #270: the explicit attempts of `GenericOdeSolverMethod::Auto` solves, how many fell
    /// back to the implicit stepper, how many of those were given up for their pace before the
    /// step budget, and the steps the attempts that fell back had taken.
    auto_explicit_attempts: AtomicU64,
    auto_explicit_fallbacks: AtomicU64,
    auto_explicit_given_up_on_pace: AtomicU64,
    auto_explicit_steps_discarded: AtomicU64,
    /// Issue #483: the solves `rodas4_static_bdf` was asked for, and those `bdf` answered, by
    /// reason ([`StaticOrderReturn`]).
    static_order_solves: AtomicU64,
    static_order_returned: [AtomicU64; 4],
    /// Issue #17, stage 0: the per-call structural work a population evaluation repeats, read by
    /// [`Recorder::execution`]; kept out of [`TelemetrySnapshot`] so the `--solver-telemetry`
    /// document does not change shape.
    covariate_plan_binds: AtomicU64,
    /// `mantra_model`'s plan work, reported through its plan-count sink.
    plan_body_copies: AtomicU64,
    plan_compiles: AtomicU64,
    plan_value_updates: AtomicU64,
    plan_data_read_scans: AtomicU64,
    mixture_class_plan_binds: AtomicU64,
    event_stream_lowerings: AtomicU64,
    record_report_entries: AtomicU64,
    conditional_nll_calls: [AtomicU64; CONDITIONAL_ORDER_COUNT],
    line_searches: AtomicU64,
    line_search_noise_steps: AtomicU64,
    line_search_first_trial_accepted: AtomicU64,
    line_search_later_trial_accepted: AtomicU64,
    line_search_exhausted: AtomicU64,
    line_search_trials: AtomicU64,
    /// Issue #92: matrix exponentials formed by `mammillary_linear`'s inferred backend, by the
    /// dimension of the augmented generator, for a segment step and for an absorption-history
    /// response.
    mammillary_segment_exponentials: [AtomicU64; EXPONENTIAL_DIMENSIONS],
    mammillary_response_exponentials: [AtomicU64; EXPONENTIAL_DIMENSIONS],
}

impl EngineCounters {
    fn new() -> Self {
        Self {
            solves: zeros(),
            steps: zeros(),
            error_test_failures: zeros(),
            newton_iterations: zeros(),
            newton_failures: zeros(),
            lu_setups: zeros(),
            lu_setups_from_convergence_fail: zeros(),
            lu_setups_from_error_test_fail: zeros(),
            augmented_state_width_sum: zeros(),
            segment_targets: zeros(),
            construction_wall_time_ns: zeros(),
            rhs_evaluations: zeros(),
            jacobian_evaluations: zeros(),
            jacobian_products: zeros(),
            back_solves: zeros(),
            domain_rollbacks: zeros(),
            failed_solves: zeros(),
            failures_by_kind: zeros(),
            subject_evaluations: AtomicU64::new(0),
            subject_evaluations_unconverged: AtomicU64::new(0),
            conditional_mode_iterations: AtomicU64::new(0),
            predictor_seed_attempts: AtomicU64::new(0),
            predictor_seed_used: AtomicU64::new(0),
            predictor_seed_fallback_nonfinite: AtomicU64::new(0),
            predictor_seed_fallback_unavailable: AtomicU64::new(0),
            native_sens_closure_calls: AtomicU64::new(0),
            directional_jac_closure_calls: AtomicU64::new(0),
            auto_explicit_attempts: AtomicU64::new(0),
            auto_explicit_fallbacks: AtomicU64::new(0),
            auto_explicit_given_up_on_pace: AtomicU64::new(0),
            auto_explicit_steps_discarded: AtomicU64::new(0),
            static_order_solves: AtomicU64::new(0),
            static_order_returned: Default::default(),
            covariate_plan_binds: AtomicU64::new(0),
            plan_body_copies: AtomicU64::new(0),
            plan_compiles: AtomicU64::new(0),
            plan_value_updates: AtomicU64::new(0),
            plan_data_read_scans: AtomicU64::new(0),
            mixture_class_plan_binds: AtomicU64::new(0),
            event_stream_lowerings: AtomicU64::new(0),
            record_report_entries: AtomicU64::new(0),
            conditional_nll_calls: zeros(),
            line_searches: AtomicU64::new(0),
            line_search_noise_steps: AtomicU64::new(0),
            line_search_first_trial_accepted: AtomicU64::new(0),
            line_search_later_trial_accepted: AtomicU64::new(0),
            line_search_exhausted: AtomicU64::new(0),
            line_search_trials: AtomicU64::new(0),
            mammillary_segment_exponentials: zeros(),
            mammillary_response_exponentials: zeros(),
        }
    }
}

/// Calls `f` with the counts of every recorder counting the calling task's work.
fn each(mut f: impl FnMut(&EngineCounters)) {
    mantra_exec::recording::each_active(|recording| {
        if let Some(counters) = recording.extension::<EngineCounters>() {
            f(counters);
        }
    });
}

/// Counts `mantra_model`'s plan work into the recorders the work belongs to.
fn count_plan_work(count: mantra_model::PlanCount) {
    each(|c| {
        match count {
            mantra_model::PlanCount::BodyCopy => &c.plan_body_copies,
            mantra_model::PlanCount::Compile => &c.plan_compiles,
            mantra_model::PlanCount::ValueUpdate => &c.plan_value_updates,
            mantra_model::PlanCount::DataReadScan => &c.plan_data_read_scans,
        }
        .fetch_add(1, Ordering::Relaxed);
    });
}

/// Counts the solver and loop work run inside it (issue #174): see the module documentation.
pub struct Recorder {
    recording: Arc<mantra_exec::recording::Recording>,
    counters: Arc<EngineCounters>,
}

impl Default for Recorder {
    fn default() -> Self {
        Self::new()
    }
}

impl Recorder {
    pub fn new() -> Self {
        static SINK: std::sync::Once = std::sync::Once::new();
        SINK.call_once(|| {
            mantra_model::set_plan_count_sink(count_plan_work);
        });
        let counters = Arc::new(EngineCounters::new());
        Self {
            recording: mantra_exec::recording::Recording::with_extension(
                Arc::clone(&counters) as Arc<dyn std::any::Any + Send + Sync>
            ),
            counters,
        }
    }

    /// Runs `work`, counting it. A recorder may run several pieces of work; its counts add up.
    pub fn run<R>(&self, work: impl FnOnce() -> R) -> R {
        self.recording.run(work)
    }

    /// Every solver and loop count of this recorder's runs so far.
    pub fn snapshot(&self) -> TelemetrySnapshot {
        snapshot_of(&self.counters)
    }

    /// The execution counts of this recorder's runs so far.
    pub fn execution(&self) -> ExecutionTelemetry {
        execution_of(&self.counters, &self.recording.counters())
    }
}

/// Runs `work` with a new [`Recorder`] counting it, and returns both.
pub fn record<R>(work: impl FnOnce() -> R) -> (R, Recorder) {
    let recorder = Recorder::new();
    let value = recorder.run(work);
    (value, recorder)
}

/// Whether a recorder counts the calling task's work: a count whose inputs cost something to read
/// gathers them only then.
pub fn is_recording() -> bool {
    let mut recording = false;
    each(|_| recording = true);
    recording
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
    each(|c| {
        c.covariate_plan_binds.fetch_add(1, Ordering::Relaxed);
    });
}

/// Records one plan bound to a `population_mixture` class (a clone, or a recompile when the class
/// overrides the random-effect covariance).
pub fn record_mixture_class_plan_bind() {
    each(|c| {
        c.mixture_class_plan_binds.fetch_add(1, Ordering::Relaxed);
    });
}

/// Records one lowering of a subject's event stream for execution: the per-simulation clone, sort
/// and scheduler build a prepared population would do once.
pub fn record_event_stream_lowering() {
    each(|c| {
        c.event_stream_lowerings.fetch_add(1, Ordering::Relaxed);
    });
}

/// Records `entries` per-record report entries enumerated for a subject-level operator: one
/// classified source record with its explicit zero matrix each. A report enumerates them; an
/// optimizer's own calls should enumerate none.
pub fn record_report_entries(entries: usize) {
    each(|c| {
        c.record_report_entries
            .fetch_add(entries as u64, Ordering::Relaxed);
    });
}

/// Records one subject-level conditional-objective call of the given order.
pub fn record_conditional_nll_call(order: ConditionalOrder) {
    each(|c| {
        c.conditional_nll_calls[order.index()].fetch_add(1, Ordering::Relaxed);
    });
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
    each(|c| {
        c.line_searches.fetch_add(1, Ordering::Relaxed);
        match end {
            LineSearchEnd::NoiseStep => {
                c.line_search_noise_steps.fetch_add(1, Ordering::Relaxed);
            }
            LineSearchEnd::Accepted { trials } => {
                c.line_search_trials.fetch_add(trials, Ordering::Relaxed);
                if trials == 1 {
                    c.line_search_first_trial_accepted
                        .fetch_add(1, Ordering::Relaxed);
                } else {
                    c.line_search_later_trial_accepted
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            LineSearchEnd::Exhausted { trials } => {
                c.line_search_trials.fetch_add(trials, Ordering::Relaxed);
                c.line_search_exhausted.fetch_add(1, Ordering::Relaxed);
            }
            LineSearchEnd::Undecided => {
                c.line_search_trials.fetch_add(1, Ordering::Relaxed);
                c.line_search_noise_steps.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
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
    /// (`mantra_model::PlanCount::BodyCopy`), by the recorder's own work.
    pub plan_body_copies: u64,
    /// Model compilations (`mantra_model::PlanCount::Compile`): the first one and every
    /// recompiling setter. Counted like `plan_body_copies`.
    pub plan_compiles: u64,
    /// Population values written into a plan without compiling
    /// (`mantra_model::PlanCount::ValueUpdate`, issue #304): what a fitter's or sampler's move of
    /// the population point costs where values reach nothing a compilation would change.
    pub plan_value_updates: u64,
    /// Scans of a plan body's expressions for the covariate leaves they read
    /// (`mantra_model::PlanCount::DataReadScan`). A bind used to make several; a body is now
    /// scanned once. Counted like `plan_body_copies`.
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

/// The execution counts of `c`, with the execution layer's own counts of the same recording.
fn execution_of(
    c: &EngineCounters,
    regions: &mantra_exec::ExecutionCounters,
) -> ExecutionTelemetry {
    let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
    let calls = |order: ConditionalOrder| load(&c.conditional_nll_calls[order.index()]);
    let line_searches = load(&c.line_searches);
    let noise_steps = load(&c.line_search_noise_steps);
    let first = load(&c.line_search_first_trial_accepted);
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
        covariate_plan_binds: load(&c.covariate_plan_binds),
        plan_body_copies: load(&c.plan_body_copies),
        plan_compiles: load(&c.plan_compiles),
        plan_value_updates: load(&c.plan_value_updates),
        plan_data_read_scans: load(&c.plan_data_read_scans),
        mixture_class_plan_binds: load(&c.mixture_class_plan_binds),
        event_stream_lowerings: load(&c.event_stream_lowerings),
        record_report_entries: load(&c.record_report_entries),
        conditional_nll_value_calls: calls(ConditionalOrder::Value),
        conditional_nll_gradient_calls: calls(ConditionalOrder::Gradient),
        conditional_nll_hessian_calls: calls(ConditionalOrder::Hessian),
        conditional_nll_joint_calls: calls(ConditionalOrder::Joint),
        conditional_nll_joint_higher_calls: calls(ConditionalOrder::JointHigher),
        line_searches,
        line_search_noise_steps: noise_steps,
        line_search_first_trial_accepted: first,
        line_search_later_trial_accepted: load(&c.line_search_later_trial_accepted),
        line_search_exhausted: load(&c.line_search_exhausted),
        line_search_trials: load(&c.line_search_trials),
        line_search_first_trial_acceptance: ratio(first, line_searches - noise_steps),
    }
}

/// Records one call of diffsol's native per-direction `sens` closure inside `solve_ode_segment`
/// (issue #128 round 3). Counted only inside a recorder.
pub fn record_native_sens_closure_call() {
    each(|c| {
        c.native_sens_closure_calls.fetch_add(1, Ordering::Relaxed);
    });
}

/// Records one call of the block-diagonal Newton preconditioner's `jac` closure inside
/// `solve_ode_segment_directional` (issue #128 round 3). Counted only inside a recorder.
pub fn record_directional_jac_closure_call() {
    each(|c| {
        c.directional_jac_closure_calls
            .fetch_add(1, Ordering::Relaxed);
    });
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

/// Records one predictor-corrector seed attempt (issue #138). Counted only inside a recorder,
/// like every other count in this module.
pub fn record_predictor_seed_attempt(outcome: PredictorSeedOutcome) {
    each(|c| {
        c.predictor_seed_attempts.fetch_add(1, Ordering::Relaxed);
        match outcome {
            PredictorSeedOutcome::Used => c.predictor_seed_used.fetch_add(1, Ordering::Relaxed),
            PredictorSeedOutcome::FallbackNonFinite => c
                .predictor_seed_fallback_nonfinite
                .fetch_add(1, Ordering::Relaxed),
            PredictorSeedOutcome::FallbackUnavailable => c
                .predictor_seed_fallback_unavailable
                .fetch_add(1, Ordering::Relaxed),
        };
    });
}

/// The generator dimensions the mammillary matrix-exponential counters keep apart; a larger
/// generator is counted in the last bucket.
const EXPONENTIAL_DIMENSIONS: usize = 65;
// Issue #92: matrix exponentials formed by `mammillary_linear`'s inferred backend, by the
// dimension of the augmented generator, for a segment step and for an absorption-history
// response.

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
    each(|c| {
        let bucket = dimension.min(EXPONENTIAL_DIMENSIONS - 1);
        let counters = match purpose {
            ExponentialUse::Segment => &c.mammillary_segment_exponentials,
            ExponentialUse::AbsorptionResponse => &c.mammillary_response_exponentials,
        };
        counters[bucket].fetch_add(1, Ordering::Relaxed);
    });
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

fn mammillary_exponential_rows(c: &EngineCounters) -> Vec<MatrixExponentialTelemetry> {
    let mut rows = Vec::new();
    for (purpose, counters) in [
        ("segment", &c.mammillary_segment_exponentials),
        ("absorption_response", &c.mammillary_response_exponentials),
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

/// Why the fixed-order attempt of a `rodas4_static_bdf` solve gave up (issue #483).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StaticOrderReturn {
    Pivot,
    StepSize,
    Rejections,
    StepBudget,
}

/// Each [`StaticOrderReturn`], in its order, as a result states it.
const STATIC_ORDER_RETURNS: [&str; 4] = [
    "the fixed elimination order refused a stage matrix",
    "the step fell below its least size",
    "too many steps were rejected",
    "the step budget ran out",
];

/// The solves `rodas4_static_bdf` was asked for (issue #483). Counts of the declared method's own
/// decisions, which follow from each solve's inputs: the same on any number of threads, except
/// where a solve's failure ends a batch, whose later solves may then not have run.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StaticOrderSolves {
    /// The solves asked of the method.
    pub solves: u64,
    /// Of those, the ones handed to `bdf`, by reason.
    pub returned_to_bdf: std::collections::BTreeMap<String, u64>,
}

/// Records one solve of `rodas4_static_bdf`, and why it went to `bdf` where it did.
pub(crate) fn record_static_order_solve(returned: Option<StaticOrderReturn>) {
    each(|c| {
        c.static_order_solves.fetch_add(1, Ordering::Relaxed);
        if let Some(reason) = returned {
            c.static_order_returned[reason as usize].fetch_add(1, Ordering::Relaxed);
        }
    });
}

fn static_order_of(c: &EngineCounters) -> Option<StaticOrderSolves> {
    let solves = c.static_order_solves.load(Ordering::Relaxed);
    (solves > 0).then(|| StaticOrderSolves {
        solves,
        returned_to_bdf: STATIC_ORDER_RETURNS
            .iter()
            .zip(&c.static_order_returned)
            .map(|(reason, count)| (reason.to_string(), count.load(Ordering::Relaxed)))
            .filter(|(_, count)| *count > 0)
            .collect(),
    })
}

/// Records the explicit attempt of one `Auto` solve, and whether it fell back.
pub(crate) fn record_auto_explicit_attempt(fell_back: bool) {
    each(|c| {
        c.auto_explicit_attempts.fetch_add(1, Ordering::Relaxed);
        if fell_back {
            c.auto_explicit_fallbacks.fetch_add(1, Ordering::Relaxed);
        }
    });
}

/// Records the steps an explicit attempt had taken when its drive stopped it, for its pace or
/// for its budget.
pub(crate) fn record_auto_explicit_steps_discarded(steps: usize, for_its_pace: bool) {
    each(|c| {
        c.auto_explicit_steps_discarded
            .fetch_add(steps as u64, Ordering::Relaxed);
        if for_its_pace {
            c.auto_explicit_given_up_on_pace
                .fetch_add(1, Ordering::Relaxed);
        }
    });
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
    each(|c| {
        let i = order.index();
        match statistics.failure {
            None => c.solves[i].fetch_add(1, Ordering::Relaxed),
            Some(kind) => {
                c.failures_by_kind[failure_index(kind)].fetch_add(1, Ordering::Relaxed);
                c.failed_solves[i].fetch_add(1, Ordering::Relaxed)
            }
        };
        c.rhs_evaluations[i].fetch_add(statistics.rhs_evaluations, Ordering::Relaxed);
        c.jacobian_evaluations[i].fetch_add(statistics.jacobian_evaluations, Ordering::Relaxed);
        c.jacobian_products[i].fetch_add(statistics.jacobian_products, Ordering::Relaxed);
        c.back_solves[i].fetch_add(statistics.back_solves, Ordering::Relaxed);
        c.domain_rollbacks[i].fetch_add(statistics.domain_rollbacks, Ordering::Relaxed);
        c.augmented_state_width_sum[i].fetch_add(augmented_state_width as u64, Ordering::Relaxed);
        c.segment_targets[i].fetch_add(targets as u64, Ordering::Relaxed);
        c.construction_wall_time_ns[i].fetch_add(construction_wall_time_ns, Ordering::Relaxed);
        c.steps[i].fetch_add(statistics.steps, Ordering::Relaxed);
        c.error_test_failures[i].fetch_add(statistics.error_test_failures, Ordering::Relaxed);
        c.newton_iterations[i].fetch_add(statistics.newton_iterations, Ordering::Relaxed);
        c.newton_failures[i].fetch_add(statistics.newton_failures, Ordering::Relaxed);
        c.lu_setups[i].fetch_add(statistics.linear_solver_setups, Ordering::Relaxed);
        c.lu_setups_from_convergence_fail[i].fetch_add(
            statistics.linear_solver_setups_from_convergence_fail,
            Ordering::Relaxed,
        );
        c.lu_setups_from_error_test_fail[i].fetch_add(
            statistics.linear_solver_setups_from_error_test_fail,
            Ordering::Relaxed,
        );
    });
}

/// Records one completed conditional-mode (empirical-Bayes) search for one subject.
pub fn record_subject_evaluation(iterations: usize, converged: bool) {
    each(|c| {
        c.subject_evaluations.fetch_add(1, Ordering::Relaxed);
        if !converged {
            c.subject_evaluations_unconverged
                .fetch_add(1, Ordering::Relaxed);
        }
        c.conditional_mode_iterations
            .fetch_add(iterations as u64, Ordering::Relaxed);
    });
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
    /// Issue #483: absent where no solve was asked of `rodas4_static_bdf`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub static_order: Option<StaticOrderSolves>,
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

/// Every count of `c`. Safe to take while the recorder runs, though a concurrent evaluation makes
/// the individual counters mutually slightly stale.
fn snapshot_of(c: &EngineCounters) -> TelemetrySnapshot {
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
        let solves = load(&c.solves);
        let steps = load(&c.steps);
        let error_test_failures = load(&c.error_test_failures);
        let newton_iterations = load(&c.newton_iterations);
        total_segment_solves += solves;
        total_bdf_steps += steps;
        by_order.push(OrderTelemetry {
            order: order.label().to_string(),
            solves,
            segment_targets: load(&c.segment_targets),
            steps,
            error_test_failures,
            newton_iterations,
            newton_failures: load(&c.newton_failures),
            linear_solver_setups: load(&c.lu_setups),
            linear_solver_setups_from_convergence_fail: load(&c.lu_setups_from_convergence_fail),
            linear_solver_setups_from_error_test_fail: load(&c.lu_setups_from_error_test_fail),
            mean_augmented_state_width: ratio(load(&c.augmented_state_width_sum), solves),
            mean_steps_per_solve: ratio(steps, solves),
            mean_targets_per_solve: ratio(load(&c.segment_targets), solves),
            construction_wall_time_ns: load(&c.construction_wall_time_ns),
            mean_construction_wall_time_ns: ratio(load(&c.construction_wall_time_ns), solves),
            // Steps here are *accepted* steps; error-test failures are rejected trial steps that
            // also ran the corrector, so the denominator is their sum.
            mean_newton_iterations_per_step: ratio(newton_iterations, steps + error_test_failures),
            error_test_failure_rate: ratio(error_test_failures, steps + error_test_failures),
            rhs_evaluations: load(&c.rhs_evaluations),
            jacobian_evaluations: load(&c.jacobian_evaluations),
            jacobian_products: load(&c.jacobian_products),
            back_solves: load(&c.back_solves),
            domain_rollbacks: load(&c.domain_rollbacks),
            failed_solves: load(&c.failed_solves),
        });
    }
    let subject_evaluations = c.subject_evaluations.load(Ordering::Relaxed);
    let conditional_mode_iterations = c.conditional_mode_iterations.load(Ordering::Relaxed);
    let predictor_seed_attempts = c.predictor_seed_attempts.load(Ordering::Relaxed);
    let predictor_seed_used = c.predictor_seed_used.load(Ordering::Relaxed);
    let predictor_seed_fallback_nonfinite =
        c.predictor_seed_fallback_nonfinite.load(Ordering::Relaxed);
    let predictor_seed_fallback_unavailable = c
        .predictor_seed_fallback_unavailable
        .load(Ordering::Relaxed);
    let native_sens_closure_calls = c.native_sens_closure_calls.load(Ordering::Relaxed);
    let directional_jac_closure_calls = c.directional_jac_closure_calls.load(Ordering::Relaxed);
    let first_solves = by_order[SolveOrder::First.index()].solves;
    let directional_solves = by_order[SolveOrder::Directional.index()].solves;
    TelemetrySnapshot {
        schema_version: TELEMETRY_SNAPSHOT_SCHEMA.to_string(),
        by_order,
        subject_evaluations,
        subject_evaluations_unconverged: c.subject_evaluations_unconverged.load(Ordering::Relaxed),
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
        auto_explicit_attempts: c.auto_explicit_attempts.load(Ordering::Relaxed),
        auto_explicit_fallbacks: c.auto_explicit_fallbacks.load(Ordering::Relaxed),
        auto_explicit_given_up_on_pace: c.auto_explicit_given_up_on_pace.load(Ordering::Relaxed),
        auto_explicit_steps_discarded: c.auto_explicit_steps_discarded.load(Ordering::Relaxed),
        static_order: static_order_of(c),
        solver_failures: {
            let load = |kind| c.failures_by_kind[failure_index(kind)].load(Ordering::Relaxed);
            SolverFailureCounts {
                singular_stage_matrix: load(OdeSolverFailureKind::SingularStageMatrix),
                minimum_step_size_reached: load(OdeSolverFailureKind::MinimumStepSizeReached),
                step_budget_exceeded: load(OdeSolverFailureKind::StepBudgetExceeded),
                nonlinear_solver_diverged: load(OdeSolverFailureKind::NonlinearSolverDiverged),
                non_finite_state: load(OdeSolverFailureKind::NonFiniteState),
                other: load(OdeSolverFailureKind::Other),
            }
        },
        matrix_exponential_propagations: mammillary_exponential_rows(c),
    }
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
    fn work_outside_every_recorder_is_not_counted() {
        let recorder = Recorder::new();
        record_segment_solve(SolveOrder::Second, 14, 1, stats(200, 400), 1_000);
        record_subject_evaluation(6, true);
        assert!(!is_recording());
        let snap = recorder.snapshot();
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
        let ((), recorder) = record(|| {
            assert!(is_recording());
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
        });

        let snap = recorder.snapshot();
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
    }

    /// A recorder inside another counts what runs inside it, and the outer one counts that too; a
    /// recorder run again keeps adding.
    #[test]
    fn nested_recorders_add_up() {
        let outer = Recorder::new();
        let inner = Recorder::new();
        outer.run(|| {
            record_segment_solve(SolveOrder::First, 6, 1, stats(10, 20), 2_000);
            inner.run(|| record_segment_solve(SolveOrder::First, 6, 1, stats(5, 5), 0));
        });
        inner.run(|| record_segment_solve(SolveOrder::First, 6, 1, stats(1, 1), 0));
        assert_eq!(outer.snapshot().total_bdf_steps, 15);
        assert_eq!(inner.snapshot().total_bdf_steps, 6);
        assert_eq!(
            outer.snapshot().by_order[SolveOrder::First.index()].construction_wall_time_ns,
            2_000
        );
    }

    /// Plan work reported by `mantra_model` reaches the recorder that runs it, and no other: a
    /// compile recorded while other threads compile unrecorded counts what the same compile
    /// counts alone.
    #[test]
    fn plan_compilations_are_counted_by_the_recorder_that_runs_them() {
        let model = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package;
        let alone = record(|| model.compile().unwrap())
            .1
            .execution()
            .plan_compiles;
        assert!(alone > 0);
        let stop = std::sync::atomic::AtomicBool::new(false);
        let unrecorded = AtomicU64::new(0);
        let beside = Recorder::new();
        let recorded = std::thread::scope(|threads| {
            for _ in 0..3 {
                threads.spawn(|| {
                    while !stop.load(Ordering::SeqCst) {
                        model.compile().unwrap();
                        unrecorded.fetch_add(1, Ordering::SeqCst);
                    }
                });
            }
            let (_, recorder) = record(|| {
                for _ in 0..20 {
                    model.compile().unwrap();
                }
                // The unrecorded compiles ran while this recorder was counting.
                while unrecorded.load(Ordering::SeqCst) < 3 {
                    std::thread::yield_now();
                }
            });
            stop.store(true, Ordering::SeqCst);
            recorder
        });
        assert_eq!(recorded.execution().plan_compiles, 20 * alone);
        assert_eq!(beside.execution().plan_compiles, 0);
    }

    /// The `--solver-telemetry` document (`mantra.solver-telemetry/v1alpha1`): its keys are its
    /// contract, so a change to them is a change of the schema version, never a side effect.
    #[test]
    fn the_solver_telemetry_document_keeps_its_keys() {
        let document = serde_json::to_value(Recorder::new().snapshot()).unwrap();
        // Sorted on both sides: the keys are the contract, their order in the file is not.
        let keys = |value: &serde_json::Value| -> Vec<String> {
            let mut keys: Vec<String> = value.as_object().unwrap().keys().cloned().collect();
            keys.sort();
            keys
        };
        let sorted = |expected: &[&str]| -> Vec<String> {
            let mut expected: Vec<String> = expected.iter().map(|key| key.to_string()).collect();
            expected.sort();
            expected
        };
        assert_eq!(
            keys(&document),
            sorted(&[
                "schema_version",
                "by_order",
                "subject_evaluations",
                "subject_evaluations_unconverged",
                "conditional_mode_iterations",
                "mean_conditional_mode_iterations",
                "total_segment_solves",
                "total_bdf_steps",
                "predictor_seed_attempts",
                "predictor_seed_used",
                "predictor_seed_fallback_nonfinite",
                "predictor_seed_fallback_unavailable",
                "predictor_seed_fallback_rate",
                "native_sens_closure_calls",
                "directional_jac_closure_calls",
                "mean_native_sens_closure_calls_per_solve",
                "mean_directional_jac_closure_calls_per_solve",
                "auto_explicit_attempts",
                "auto_explicit_fallbacks",
                "auto_explicit_given_up_on_pace",
                "auto_explicit_steps_discarded",
                "solver_failures",
            ])
        );
        assert_eq!(document["schema_version"], TELEMETRY_SNAPSHOT_SCHEMA);
        let rows = document["by_order"].as_array().unwrap();
        let orders: Vec<&str> = rows
            .iter()
            .map(|row| row["order"].as_str().unwrap())
            .collect();
        assert_eq!(
            orders,
            [
                "value",
                "first",
                "second",
                "higher",
                "directional",
                "adjoint",
                "conditional_mode_directional",
                "hessian_vector"
            ]
        );
        assert_eq!(
            keys(&rows[0]),
            sorted(&[
                "order",
                "solves",
                "segment_targets",
                "steps",
                "error_test_failures",
                "newton_iterations",
                "newton_failures",
                "linear_solver_setups",
                "linear_solver_setups_from_convergence_fail",
                "linear_solver_setups_from_error_test_fail",
                "mean_augmented_state_width",
                "mean_steps_per_solve",
                "mean_targets_per_solve",
                "mean_newton_iterations_per_step",
                "error_test_failure_rate",
                "construction_wall_time_ns",
                "mean_construction_wall_time_ns",
                "rhs_evaluations",
                "jacobian_evaluations",
                "jacobian_products",
                "back_solves",
                "domain_rollbacks",
                "failed_solves",
            ])
        );
        assert_eq!(
            keys(&document["solver_failures"]),
            sorted(&[
                "singular_stage_matrix",
                "minimum_step_size_reached",
                "step_budget_exceeded",
                "nonlinear_solver_diverged",
                "non_finite_state",
                "other",
            ])
        );
    }
}
