//! diffsol-backed executor for `StructuralComponent::GenericOde` components — the arbitrary-ODE
//! event-propagation path alongside `propagate`'s closed-form analytical kernel (see
//! `crate::simulate_subject_forward`). Segment/event handling mirrors that kernel's own
//! `State`/`propagate` shape exactly: one diffsol solve per elapsed interval between consecutive
//! event records, boundary effects (bolus/infusion) applied outside the solver. diffsol's own
//! native `.reset(...)`/mass-matrix event machinery is not used, matching the validated pattern
//! in `validation/solver-spike/README.md`.
//!
//! Capability boundary (see `docs/architecture.md` and issue #29/#30): this module gives
//! first-order forward sensitivities in `[fixed_log; eta]` coordinates natively from diffsol's own
//! `rhs_sens_implicit`/`bdf_sens` machinery (`solve_ode_segment`). Value-only simulation instead
//! uses `solve_ode_segment_value_only`'s plain `rhs_implicit`/`bdf` (issue #117): solver telemetry
//! found diffsol's native sensitivity Newton corrector far more expensive per step than this
//! module's own hand-rolled augmented solves for this workload, so a value-only caller — a
//! backtracking line-search trial evaluation, a final-prediction build — no longer pays for
//! sensitivities it discards. diffsol's public sensitivity API is first-order only, with no native
//! second-order (Hessian) forward-sensitivity solve — issue #30 closes that gap, at every order up
//! to fourth, without diffsol's help, via
//! **forward-over-forward sensitivity ODEs**: `mantra_model::ExecutableModelPlan::
//! ode_derivative_forward` is already generic over `DualNumber`, so seeding the ODE **state**
//! itself as a `SecondOrderDual`/`HigherOrderDual` whose derivative tensors already carry the
//! state's own accumulated sensitivities makes evaluating that same expression evaluator at the
//! dual-valued state yield the augmented sensitivity-ODE's own RHS (value and every
//! sensitivity-order's own ODE RHS) simultaneously, via each dual-number type's already-validated
//! chain rule — no hand-derived product-rule terms. The augmented state is integrated by diffsol's
//! *plain* (non-`_sens`) implicit solver (`solve_ode_segment_second_order`/
//! `solve_ode_segment_higher_order`), using a block-diagonal, order-broadcast Newton preconditioner
//! (see those functions' doc comments) rather than diffsol's own sensitivity machinery. At third/
//! fourth order the augmented state uses the same canonical (non-decreasing) multi-indices as
//! `HigherOrderDual`'s symmetric packed tensors. An exact derivative tensor is invariant under
//! index permutation (Clairaut's theorem), and dense packing at this crate's typical joint
//! dimensions is numerically intractable (confirmed empirically: a two-compartment,
//! joint-dimension-5 fixture's augmented diffsol solve did not finish in five minutes with dense
//! packing, and finishes in low single-digit seconds with symmetric packing).
//!
//! `evaluate_subject`/`evaluate_population` (this crate's root), `conditional_nll_joint_gradient_hessian`,
//! and `conditional_nll_joint_higher_order_derivatives` all now fully support `GenericOde` models
//! under either `EtaOptimizerMode` — unlocking, through `mantra-information`'s
//! implicit-function-theorem closures, `mantra-fit`'s population-level fitting and
//! `mantra-information`'s observed-information reports for `GenericOde` as well. (Issue #35 removed
//! this module's own `evaluate_subject_conditional_mode`/`evaluate_population_conditional_mode`,
//! which had become byte-for-byte duplicates of those crate-root entry points once `GenericOde`
//! support landed; conditional-mode fitting for `GenericOde` models now goes through
//! `crate::evaluate_subject`/`crate::evaluate_population` like every other kernel.) Issue #31
//! closes the last capability gap: a genuinely nonlinear-RHS fixture
//! (`fixtures/one_compartment_iv_bolus_michaelis_menten`, `State`-dependent denominator) validated
//! to state/first-/second-order against `mantra_reference::nonlinear_ode`'s closed-form Lambert-W
//! oracle (`validation/ode/README.md`'s Michaelis-Menten section) — no linearity assumption exists
//! anywhere in this module's executor, only in `mantra-reference::ode`'s matrix-exponential oracle
//! used for the other fixtures. Third-/fourth-order validation against *this* nonlinear oracle is
//! not attempted (the linear fixture's monomial/pure-exponential higher-order trick does not
//! transfer to a Lambert-W closed form — see that README section and
//! `mantra_reference::nonlinear_ode`'s module doc for why); those orders' `GenericOde` code paths
//! still have generic correctness coverage via this module's own
//! `generic_ode_joint_higher_order_dual_matches_analytical_kernel_at_fixed_point`-style tests.

// Every per-compartment loop indexes several parallel arrays (state, derivative scratch, packed
// output, inflow rates) by the compartment index; an iterator over one of them would hide that.
#![allow(clippy::needless_range_loop)]

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::rc::Rc;

use diffsol::{
    AdjointOdeSolverMethod, Context as _, DenseMatrix, FaerSparseLU, FaerSparseMat, FaerVec,
    NalgebraLU, NalgebraMat, NalgebraVec, OdeBuilder, OdeEquations, OdeSolverMethod,
    OdeSolverProblem, OdeSolverState as _, Op as _, Vector as _,
};
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{
    canonical_tuples, retained_indices_order3, retained_indices_order4, CompiledComponent,
    CompiledGenericOdeDosing, CompiledOdeComponent, DoseLanding, DoseShape, DualNumber,
    ExecutableModelPlan, FirstOrderFixed, ForwardValue, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, GenericOdeTolerances, GenericOdeTransitValues, Grading, GradingPolicy,
    HigherOrderDual, SecondOrderDual, SecondOrderFixed, Tensor2, Tensor3, Tensor4,
};
use mantra_types::{MantraError, Result, SemanticId};

use crate::carrier::SecondOrderCarrier;
use crate::occasions::SubjectOccasionSchedule;

/// Multiple of `rtol * max(1, |objective|)` below which a predicted objective decrease
/// cannot be told apart from solver error (issue #253: the line search stalled at predicted
/// decreases ~1e-11 against an objective carrying ~1e-8 of solver noise).
const OBJECTIVE_NOISE_SAFETY: f64 = 10.0;

/// Resolution of the conditional objective at a given value `objective`, for the kernel `plan`
/// runs: `OBJECTIVE_NOISE_SAFETY * rtol * max(1, |objective|)` for a `generic_ode` component on
/// its integrator (whose objective is evaluated through an error-controlled integrator), and
/// exactly `0.0` for the analytical and matrix-exponential kernels and a `generic_ode` executed by
/// the matrix exponential (issue #139), whose objective is deterministic to rounding. A zero floor
/// disables every noise-aware shortcut, so those kernels are bitwise unchanged.
pub(crate) fn objective_noise_floor(
    plan: &ExecutableModelPlan,
    solver: GenericOdeSolverPolicy,
    objective: f64,
) -> f64 {
    if plan.is_numerically_integrated(solver.backend) {
        OBJECTIVE_NOISE_SAFETY * solver.tolerances.rtol * objective.abs().max(1.0)
    } else {
        0.0
    }
}
use crate::shared_block_solver::{SharedBlockLU, SharedBlockLayoutGuard};
use crate::{telemetry, Prediction, PredictionRecordState};

type M = NalgebraMat<f64>;
type LS = NalgebraLU<f64>;
type V = NalgebraVec<f64>;

/// Issue #130 Phase 1: drop-in replacement for `LS` at the augmented (second-order/directional)
/// Newton solve sites, exploiting the shared-diagonal-block structure documented on
/// `solve_ode_segment_second_order`. See `crate::shared_block_solver`'s module doc comment.
type SharedBlockDenseLS = SharedBlockLU<M>;

/// Matrix/vector/linear-solver backend used only by `solve_ode_segment_higher_order`'s augmented
/// third/fourth-order joint (fixed-effect + eta) closure state. That state packs a symmetric
/// mixed-partial tensor per compartment (`chunk_len` per `SymmetricIndex`, e.g. 210 at joint
/// dimension 6 through order 4) and is `n_compartments * chunk_len` wide — hundreds of entries for
/// realistic models. Unlike `M`/`V`/`LS` above (used by the plain forward solve and the eta-only
/// second-order conditional-mode search, both small), the Jacobian `jac` below *supplies* is
/// genuinely sparse: it is computed one `chunk_len`-sized "slot" at a time, and each slot's
/// output depends only on that same slot's input across compartments — block-diagonal with
/// `chunk_len` independent `n_compartments x n_compartments` blocks, not the dense
/// `n_compartments*chunk_len` square matrix a dense solver would factor.
///
/// Note what that sentence does and does not claim. It describes the Jacobian this module
/// *hands to diffsol*, which is deliberately approximate. The **true** Jacobian of the augmented
/// system is block *lower triangular*, not block diagonal: by Faà di Bruno, slot `alpha`'s
/// augmented RHS depends on every slot whose multi-index is a sub-multiset of `alpha`, so e.g.
/// `d(F_{(i,j)})/d(x_{(i)}) = f_yy * x_{(j)}` is nonzero. The coupling is created inside
/// `HigherOrderDual`'s own arithmetic, not by the expression tree (which only ever reads
/// `State{id}` *value* leaves), which is why it is easy to miss. Dropping the strictly-lower part
/// is legitimate — see `solve_ode_segment_second_order`'s doc comment for the argument that an
/// approximate Jacobian changes the Newton convergence *rate* and not the root — and the sparsity
/// detection below is honest because diffsol probes the supplied `jac`, never the true one.
/// `FaerSparseLU`/`FaerSparseMat` let diffsol's own
/// `OdeBuilder::build()` auto-detect this sparsity (via NaN-propagation probing of `jac`, its
/// existing JVP closure — no hand-written sparsity pattern needed) and factor only the nonzero
/// blocks, rather than a dense `chunk_len^2`-times-larger factorization (issue #112: this dense
/// factorization was the dominant cost of every `fit_natural_gradient` iteration on a `generic_ode`
/// model, ~16s CPU/call at joint dimension 6). `faer` is a default feature of the `diffsol` crate,
/// so no `Cargo.toml` change is needed for these types to be available.
type HigherOrderM = FaerSparseMat<f64>;
type HigherOrderLS = FaerSparseLU<f64>;
type HigherOrderV = FaerVec<f64>;

/// Issue #130 Phase 1: drop-in replacement for `HigherOrderLS` at the higher-order augmented
/// Newton solve sites, exploiting the same shared-diagonal-block structure as
/// `SharedBlockDenseLS`. See `crate::shared_block_solver`'s module doc comment.
type SharedBlockSparseLS = SharedBlockLU<HigherOrderM>;

/// Deterministic (not wall-clock) safety valve for `solve_ode_segment_second_order`/
/// `solve_ode_segment_higher_order`'s implicit BDF integration (issue #112): diffsol's own
/// `OdeSolverOptions` only bounds *consecutive* nonlinear-solver/error-test failures, not the
/// total number of adaptive steps a solve takes, so a numerically-difficult trial point the outer
/// fit optimizer's backtracking line search visits (never a point actually reported to the user —
/// only ever a candidate weighed against the current best) can otherwise grind through many tiny
/// steps for seconds at a time instead of failing fast, without ever tripping diffsol's own
/// counters. Measured normal-case cost on the calibration ladder's `generic_ode` Michaelis-Menten
/// fixture (`validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_*`) at a well-conditioned
/// point: ~186 steps/solve on average for the higher-order path (max observed well under 500);
/// this budget is set at roughly 25x that ceiling so it only fires in the pathological regime this
/// session measured directly (single rejected trial points costing 10-17s CPU each, 5-10x a normal
/// point), never on a legitimately-slower-but-fine one. A step-count budget (rather than a
/// wall-clock one) keeps `RuntimePolicy::deterministic` meaningful: the same inputs always accept
/// or reject the same way, independent of machine load.
///
/// This is the default of the declared budget, `GenericOdeTolerances::step_budget` (issue #414),
/// which every drive and [`generic_ode_solver_options`] read from the solve's runtime policy.
#[cfg(test)]
const GENERIC_ODE_STEP_BUDGET: usize = mantra_model::DEFAULT_GENERIC_ODE_STEP_BUDGET;

/// The forward-sensitivity tolerances of a first-order solve, set only where the sensitivities
/// take part in its step-size control (`GenericOdeTolerances::sensitivity_error_control`, issue
/// #414). diffsol counts them in a step's error test exactly when both are set.
trait SensitivityTolerances: Sized {
    fn sensitivity_tolerances(
        self,
        control: mantra_model::SensitivityErrorControl,
        rtol: f64,
        atol: Vec<f64>,
    ) -> Self;
}

impl<M: diffsol::Matrix<T = f64>, A, B, C, D, E, F> SensitivityTolerances
    for diffsol::OdeBuilder<M, A, B, C, D, E, F>
{
    fn sensitivity_tolerances(
        self,
        control: mantra_model::SensitivityErrorControl,
        rtol: f64,
        atol: Vec<f64>,
    ) -> Self {
        match control {
            mantra_model::SensitivityErrorControl::Included => self.sens_rtol(rtol).sens_atol(atol),
            mantra_model::SensitivityErrorControl::Excluded => self,
        }
    }
}

/// Issue #131: diffsol's step-size controller leaves `h` unchanged in the dead-zone
/// `[max_timestep_shrink, min_timestep_growth]` (`OdeSolverOptions` doc comment,
/// diffsol-0.16.2/src/ode_solver/problem.rs:45-97). `BdfConfig`/`SdirkConfig`
/// (config.rs:53-109) both default `min_timestep_growth` to the same hard `2.0` as
/// `max_timestep_growth`, so growth only ever happens as an instantaneous 2x jump gated on the
/// ideal PI-controller factor crossing exactly 2.0, rather than growing every step the accuracy
/// margin allows it to. Narrowing the dead-zone lets `h` grow sooner, which is a real,
/// unconditional win: on `validation/dose_boundary_restart/`'s fixture, mean steps/solve drop
/// ~26-28% at every segment length tested (short/long/interleaved alike), not just in the
/// near-`atol` "quiet tail" that motivated this. It does *not*, however, close the duration
/// scaling ratio itself (2.467 -> 2.387 for the 24h-vs-168h comparison, from a 1.5/1.2/1.1
/// sweep) — most of that disproportion has a separate, unresolved cause (see #131's closing
/// comment). Must stay `> max_timestep_shrink`'s default (0.9); `1.1` was the most conservative
/// of the three candidates tried and the only one with zero error-test failures in the dominant
/// `"value"` telemetry bucket at both segment lengths (`1.2`/`1.5` each showed at least one
/// nonzero rate). Raising `max_timestep_growth` above its default `2.0` was tried too (up to
/// `8.0`) and rejected: it cuts steps further but roughly quadruples the `"second"`-order
/// (sensitivity) bucket's error-test-failure rate and introduces nonzero failures in `"value"`
/// — not worth the robustness cost for a metric (the ratio) it doesn't actually fix.
const GENERIC_ODE_MIN_TIMESTEP_GROWTH: f64 = 1.1;

/// Narrows diffsol's Bdf/Esdirk34 step-growth dead-zone (#131). Deliberately excludes Tsit45
/// (`ExplicitRkConfig::new`, config.rs:141-160, already defaults `min_timestep_growth=1.0` /
/// `max_timestep_shrink=1.0` — an already-empty dead-zone this override would otherwise
/// newly introduce) and Rodas4 (MANTRA's own stepper, never reads `problem.ode_options`).
fn narrow_quiet_tail_growth_deadzone<Eqn: OdeEquations<T = f64>>(
    problem: &mut OdeSolverProblem<Eqn>,
    method: GenericOdeSolverMethod,
) {
    if matches!(
        method,
        GenericOdeSolverMethod::Bdf | GenericOdeSolverMethod::Esdirk34
    ) {
        problem.ode_options.min_timestep_growth = Some(GENERIC_ODE_MIN_TIMESTEP_GROWTH);
    }
}

/// The smallest step a diffsol stepper may take (issue #270). diffsol's own floor is `1e-13` in
/// the model's time unit whatever the model: a time scale, not a tolerance. A solve starts at its
/// own time zero, where a step of any size advances it, and a process running at `1e7` per unit
/// time (target binding at a high dose) needs first steps below that floor to hold a state that
/// starts at zero to the absolute tolerance. The first-order solve of such a subject stopped at
/// time zero as `MinimumStepSizeReached`. This floor only keeps the step a normal number. A step
/// that fails its error test or its Newton iteration at every size still ends here: each failure
/// shrinks it by a tenth or more.
const GENERIC_ODE_MIN_TIMESTEP: f64 = 1e-30;

/// The options every `generic_ode` problem is solved under, set in one place: the step-growth
/// dead-zone of [`narrow_quiet_tail_growth_deadzone`], the step floor
/// ([`GENERIC_ODE_MIN_TIMESTEP`]), and (issue #270) how many Newton convergence failures a solve
/// may meet and how many error-test failures one step of an implicit stepper may.
///
/// diffsol counts those failures over the whole life of a solver, never resets the count, and
/// stops the solve as `TooManyNonlinearSolverFailures` past `max_nonlinear_solver_failures`, 50 by
/// default. That is a budget, not a sign of divergence: the second- and higher-order solves hand
/// an implicit stepper a block-diagonal Jacobian, so a failure followed by a smaller step is
/// routine there (3 to 45 a run on the fixture of the issue), and a long run was stopped for
/// retries spread over a thousand steps. A solve may now retry as often as it may step (the
/// declared step budget, `GenericOdeTolerances::step_budget`). One that cannot converge at any step size still ends inside a
/// single step: each further failure shrinks the step by 0.3, down to the minimum step size.
///
/// diffsol also stops a step that fails its error test forty times in a row. A step that has
/// grown to the slow time scale and then meets a transition on the fast one (a receptor that
/// comes free once the ligand is used up, at binding 64 times the fixture's) needs more shrinks
/// than that to get under it, and the first-order solve was stopped there with a step that was
/// still converging. An implicit step may now shrink until it passes or reaches the minimum step
/// size. An explicit stepper keeps diffsol's forty: repeated error-test failures are how it meets
/// stiffness, and `GenericOdeSolverMethod::Auto` falls back from them.
fn generic_ode_solver_options<Eqn: OdeEquations<T = f64>>(
    problem: &mut OdeSolverProblem<Eqn>,
    method: GenericOdeSolverMethod,
    budget: usize,
) {
    narrow_quiet_tail_growth_deadzone(problem, method);
    problem.ode_options.max_nonlinear_solver_failures = budget;
    problem.ode_options.min_timestep = GENERIC_ODE_MIN_TIMESTEP;
    if matches!(
        method,
        GenericOdeSolverMethod::Bdf | GenericOdeSolverMethod::Esdirk34
    ) {
        problem.ode_options.max_error_test_failures = budget;
    }
}

/// Issue #251: whether `error` is the typed symptom of an explicit stepper hitting stiffness, i.e.
/// the failures `GenericOdeSolverMethod::Auto` falls back from. Issue #14 adds an accepted step
/// with a non-finite state (`NonFiniteState`): the explicit stepper's error test cannot see the NaN
/// a stage outside the right-hand side's domain produces, where the implicit stepper's corrector
/// fails on it and shrinks the step, so the fallback is the remedy. Anything else (a non-finite
/// state handed to a segment from outside a step, a validation error, a singular stage matrix of
/// an implicit method) is not evidence that an implicit stepper would do better and propagates
/// unchanged.
fn is_explicit_stiffness_failure(error: &MantraError) -> bool {
    matches!(
        error,
        MantraError::OdeSolverFailure {
            kind: mantra_types::OdeSolverFailureKind::StepBudgetExceeded
                | mantra_types::OdeSolverFailureKind::MinimumStepSizeReached
                | mantra_types::OdeSolverFailureKind::NonFiniteState,
            ..
        }
    )
}

/// [`require_finite_step`] for the states diffsol's own first-order loop wrote out, one column per
/// target (it shows MANTRA no step).
fn require_finite_dense<M: diffsol::DenseMatrix<T = f64>>(y: &M, time: f64) -> Result<()> {
    for column in 0..y.ncols() {
        for row in 0..y.nrows() {
            if !y.get_index(row, column).is_finite() {
                return Err(MantraError::OdeSolverFailure {
                    kind: mantra_types::OdeSolverFailureKind::NonFiniteState,
                    message: format!(
                        "generic_ode solve failed: the stepper wrote out a non-finite state after \
                         t={time} (a stage left the right-hand side's domain and the error test \
                         did not see it)"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Refuses an accepted step whose state is not finite (issue #14): see
/// `OdeSolverFailureKind::NonFiniteState`.
fn require_finite_step<V: diffsol::Vector<T = f64>>(y: &V, time: f64) -> Result<()> {
    if (0..y.len()).all(|i| y.get_index(i).is_finite()) {
        return Ok(());
    }
    Err(MantraError::OdeSolverFailure {
        kind: mantra_types::OdeSolverFailureKind::NonFiniteState,
        message: format!(
            "generic_ode solve failed: the stepper accepted a non-finite state at t={time} (a \
             stage left the right-hand side's domain and the error test did not see it)"
        ),
    })
}

/// Resolves `GenericOdeSolverMethod::Auto` for one retry-safe solve (issue #251): runs `solve`
/// with `Tsit45`, and with `Bdf` if that fails with [`is_explicit_stiffness_failure`]. Every other
/// method is passed straight through, so explicit policies are bit-for-bit what they were. `solve`
/// must be a pure function of its captured inputs; the entry points that cannot be retried (they
/// accumulate into a caller-owned integral) reject `Auto` instead of calling this.
///
/// The explicit attempt is watched for its pace ([`StepCount`]), so that on a stiff model it is
/// given up long before its step budget (issue #270).
fn solve_with_auto_fallback<T>(
    method: GenericOdeSolverMethod,
    mut solve: impl FnMut(GenericOdeSolverMethod) -> Result<T>,
) -> Result<T> {
    if method != GenericOdeSolverMethod::Auto {
        return solve(method);
    }
    let attempt = {
        let _paced = ExplicitAttemptOfAuto::begin();
        solve(GenericOdeSolverMethod::Tsit45)
    };
    match attempt {
        Err(error) if is_explicit_stiffness_failure(&error) => {
            crate::telemetry::record_auto_explicit_attempt(true);
            solve(GenericOdeSolverMethod::Bdf)
        }
        other => {
            crate::telemetry::record_auto_explicit_attempt(false);
            other
        }
    }
}

thread_local! {
    /// Whether this thread is inside the explicit attempt of a `GenericOdeSolverMethod::Auto`
    /// solve: the one case in which a drive loop judges a stepper by its pace.
    static EXPLICIT_ATTEMPT_OF_AUTO: Cell<bool> = const { Cell::new(false) };
}

/// Marks the explicit attempt of an `Auto` solve for as long as it lives.
struct ExplicitAttemptOfAuto;

impl ExplicitAttemptOfAuto {
    fn begin() -> Self {
        EXPLICIT_ATTEMPT_OF_AUTO.with(|inside| inside.set(true));
        Self
    }

    fn is_running() -> bool {
        EXPLICIT_ATTEMPT_OF_AUTO.with(Cell::get)
    }
}

impl Drop for ExplicitAttemptOfAuto {
    fn drop(&mut self) {
        EXPLICIT_ATTEMPT_OF_AUTO.with(|inside| inside.set(false));
    }
}

/// How often the explicit attempt of an `Auto` solve looks at its own pace, in steps.
const AUTO_PACE_WINDOW: usize = 250;

/// The explicit attempt of an `Auto` solve is given up when reaching the end of its run inside
/// the step budget would take more than this many times the pace of its last
/// [`AUTO_PACE_WINDOW`] steps.
///
/// An explicit stepper on a stiff model is held by stability to a pace that does not pick up, so
/// its attempt used to run all of its step budget on every solve before the
/// implicit stepper took over: about 60% of a default fit's time on the stiff fixtures of issue
/// #270. An attempt that does finish starts slower than it ends, which is what the margin is for.
/// Over twelve fits of nine models, no attempt that finished ever needed more than 5.2 times its
/// recent pace at a look, and at 20 every one of those fits returned the bits it returned with no
/// look at all (`validation/execution/README.md`, section 12).
const AUTO_PACE_SHORTFALL: f64 = 20.0;

/// The steps one drive of a stepper has taken, against its budget and, inside the explicit
/// attempt of an `Auto` solve, against its own pace.
struct StepCount {
    taken: usize,
    /// The declared step budget (`GenericOdeTolerances::step_budget`, issue #414).
    budget: usize,
    /// How far the run had come at the last look, when the attempt is paced.
    paced_from: Option<f64>,
}

impl StepCount {
    fn start(budget: usize) -> Self {
        Self {
            taken: 0,
            budget,
            paced_from: ExplicitAttemptOfAuto::is_running().then_some(0.0),
        }
    }

    /// Counts a step that left the run `covered` of the way to `horizon`.
    fn take(&mut self, covered: f64, horizon: f64) -> Result<()> {
        self.taken += 1;
        let budget = self.budget;
        let out_of_budget = self.taken > budget;
        // No look on the budget's last step: nothing is left to judge, and the next call may be
        // the one that arrives.
        let too_slow = self.taken < budget
            && self.taken.is_multiple_of(AUTO_PACE_WINDOW)
            && self.paced_from.as_mut().is_some_and(|from| {
                let recent = (covered - std::mem::replace(from, covered)) / AUTO_PACE_WINDOW as f64;
                let needed = (horizon - covered) / (budget - self.taken) as f64;
                needed > AUTO_PACE_SHORTFALL * recent
            });
        if !(out_of_budget || too_slow) {
            return Ok(());
        }
        if self.paced_from.is_some() {
            crate::telemetry::record_auto_explicit_steps_discarded(self.taken, too_slow);
        }
        Err(MantraError::OdeSolverFailure {
            kind: mantra_types::OdeSolverFailureKind::StepBudgetExceeded,
            message: if too_slow {
                format!(
                    "generic_ode explicit attempt given up after {} steps: reaching the target \
                     time inside the {budget}-step budget would take more than \
                     {AUTO_PACE_SHORTFALL} times its recent pace",
                    self.taken
                )
            } else {
                format!(
                    "generic_ode solve exceeded the {budget}-step \
                     budget without reaching the target time"
                )
            },
        })
    }
}

/// The error for a dispatch reached with an unresolved `Auto`: either a path that cannot retry (so
/// `Auto` is unsupported there) or a caller that skipped [`solve_with_auto_fallback`].
fn auto_method_unsupported() -> MantraError {
    MantraError::Unsupported(
        "GenericOdeSolverMethod::Auto is not supported by this generic_ode path (it cannot retry a          failed solve); choose bdf or tsit45 explicitly"
            .into(),
    )
}

/// Classifies a diffsol failure by the underlying typed error diffsol itself raised, rather than
/// substring-matching a stringified message (issue #137 phase 3: "record singular stage-matrix
/// and minimum-step failures as typed solver failures"). `diffsol-la`'s `LinearSolverError` family
/// (`LuSolveFailed`/`LuNotInitialized`/`KluFailedToAnalyze`/`KluFailedToFactorize`) all indicate
/// the same underlying condition for this module's purposes: the current Newton/stage matrix
/// couldn't be factored, i.e. a singular (or numerically singular) stage matrix.
fn classify_diffsol_error(error: &diffsol::DiffsolError) -> mantra_types::OdeSolverFailureKind {
    use diffsol::DiffsolError;
    use diffsol_la::error::LinearSolverError;
    use mantra_types::OdeSolverFailureKind;

    match error {
        DiffsolError::LaError(diffsol::LaError::LinearSolverError(
            LinearSolverError::LuSolveFailed
            | LinearSolverError::LuNotInitialized
            | LinearSolverError::KluFailedToAnalyze
            | LinearSolverError::KluFailedToFactorize,
        )) => OdeSolverFailureKind::SingularStageMatrix,
        DiffsolError::OdeSolverError(diffsol::error::OdeSolverError::StepSizeTooSmall {
            ..
        }) => OdeSolverFailureKind::MinimumStepSizeReached,
        DiffsolError::OdeSolverError(
            diffsol::error::OdeSolverError::TooManyNonlinearSolverFailures { .. }
            | diffsol::error::OdeSolverError::TooManyErrorTestFailures { .. },
        ) => OdeSolverFailureKind::NonlinearSolverDiverged,
        _ => OdeSolverFailureKind::Other,
    }
}

/// Wraps a diffsol solve-time failure (`step`/`interpolate`) as a typed
/// `MantraError::OdeSolverFailure`, classified via [`classify_diffsol_error`].
fn ode_solver_failure(context: &str, error: diffsol::DiffsolError) -> MantraError {
    MantraError::OdeSolverFailure {
        kind: classify_diffsol_error(&error),
        message: format!("{context}: {error}"),
    }
}

/// The solution a diffsol solver holds at its current time (issue #14), which is what the engine
/// reports and restarts from. diffsol's `Bdf` leaves its *predictor* in `state().y` after an
/// accepted step (`state.y.copy_from(&self.y_predict)`, still so in 0.17) and carries the corrected
/// solution in its history: the one its error test controls, its next step starts from, and its
/// own `interpolate` and `solve_dense` return. Reading `state().y` made a target that landed on a
/// step, and the state a segment handed the next, the predictor, and every other target the
/// corrector. A Runge-Kutta solver's `state().y` is its solution. Sensitivities, `state().s`, are
/// the corrected ones in either case.
trait StepSolution<'a, Eqn: diffsol::OdeEquations + 'a>: diffsol::OdeSolverMethod<'a, Eqn> {
    fn solution_into(&self, y: &mut Eqn::V) -> std::result::Result<(), diffsol::DiffsolError> {
        y.copy_from(self.state().y);
        Ok(())
    }

    /// The solution at the solver's current time, read from `state().y` where that is it.
    fn solution(&self) -> Result<std::borrow::Cow<'_, Eqn::V>> {
        Ok(std::borrow::Cow::Borrowed(self.state().y))
    }
}

impl<'a, M, Eqn, LS, AugmentedEqn> StepSolution<'a, Eqn>
    for diffsol::Bdf<'a, Eqn, LS, M, AugmentedEqn>
where
    Eqn: diffsol::OdeEquationsImplicit + 'a,
    AugmentedEqn: diffsol::AugmentedOdeEquations<Eqn> + diffsol::OdeEquationsImplicit,
    M: diffsol::DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    Eqn::V: diffsol::DefaultDenseMatrix,
    LS: diffsol::LinearSolver<Eqn::M>,
    for<'b> &'b Eqn::V: diffsol::VectorRef<Eqn::V>,
    for<'b> &'b Eqn::M: diffsol_la::MatrixRef<Eqn::M>,
{
    fn solution_into(&self, y: &mut Eqn::V) -> std::result::Result<(), diffsol::DiffsolError> {
        self.interpolate_inplace(self.state().t, y)
    }

    fn solution(&self) -> Result<std::borrow::Cow<'_, Eqn::V>> {
        self.interpolate(self.state().t)
            .map(std::borrow::Cow::Owned)
            .map_err(|e| ode_solver_failure("generic_ode solve failed", e))
    }
}

impl<'a, M, Eqn, AugmentedEqn, LS> StepSolution<'a, Eqn>
    for diffsol::Sdirk<'a, Eqn, LS, M, AugmentedEqn>
where
    LS: diffsol::LinearSolver<Eqn::M>,
    M: diffsol::DenseMatrix<T = Eqn::T, V = Eqn::V, C = Eqn::C>,
    Eqn: diffsol::OdeEquationsImplicit + 'a,
    Eqn::V: diffsol::DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
    AugmentedEqn: diffsol::AugmentedOdeEquationsImplicit<Eqn>,
{
}

impl<'a, Eqn, M, AugmentedEqn> StepSolution<'a, Eqn>
    for diffsol::ExplicitRk<'a, Eqn, M, AugmentedEqn>
where
    Eqn: diffsol::OdeEquations + 'a,
    M: diffsol::DenseMatrix<V = Eqn::V, T = Eqn::T, C = Eqn::C>,
    AugmentedEqn: diffsol::AugmentedOdeEquations<Eqn>,
    Eqn::V: diffsol::DefaultDenseMatrix<T = Eqn::T, C = Eqn::C>,
{
}

thread_local! {
    /// Steps the current drive loop rejected after diffsol accepted them, for [`recorded`].
    static DOMAIN_ROLLBACKS: Cell<u64> = const { Cell::new(0) };
}

/// A solution a drive loop can restart from: its time, state and (on the first-order path)
/// sensitivities, and how many of the run's targets had been written out when it was reached.
#[derive(Clone)]
struct RestartPoint<V> {
    time: f64,
    y: V,
    s: Vec<V>,
    written: usize,
}

/// Issue #14: diffsol accepts a step on its error estimate alone, and the solution it accepts can
/// lie outside the right-hand side's domain: an amount corrected to a hair below zero, well inside
/// the absolute tolerance, in a model that takes the amount's square root. No step can start from
/// there at any size, so the next one shrinks to diffsol's minimum and the solve fails; and as
/// BDF's next prediction can still be inside the domain, it may accept several such solutions
/// before one fails.
///
/// A drive keeps the solution it started from, and nothing else, until a step fails. If the
/// right-hand side then refuses the solution the solver holds, the drive starts over from its
/// start, checked: from then on, after every step diffsol accepts, the right-hand side is
/// evaluated at the solution, and a step that reached a solution it refuses is rejected, as a
/// Rosenbrock stepper rejects a trial whose stage leaves the domain. The solver restarts, at first
/// order, from the last solution the right-hand side accepted, with 0.3 times the rejected step
/// (diffsol's own factor after a Newton failure). A failure at a solution the right-hand side
/// accepts is the stepper's own and is returned as it was, as is a restart under diffsol's minimum
/// step. A drive in which no step fails pays nothing, and takes the steps it took before.
struct DomainRollback<V> {
    start: RestartPoint<V>,
    start_step: f64,
    /// Once checked: the last solution the right-hand side accepted, and the one being judged.
    verified: Option<(RestartPoint<V>, RestartPoint<V>)>,
    sensitivities: bool,
}

impl<V: diffsol::Vector<T = f64>> DomainRollback<V> {
    /// Holds the solution `solver` starts from.
    fn start<'a, Eqn, S>(solver: &S, sensitivities: bool) -> Result<Self>
    where
        Eqn: diffsol::OdeEquations<V = V, T = f64> + 'a,
        S: StepSolution<'a, Eqn>,
    {
        DOMAIN_ROLLBACKS.with(|count| count.set(0));
        let mut start = RestartPoint {
            time: 0.0,
            y: solver.state().y.clone(),
            s: Vec::new(),
            written: 0,
        };
        Self::fill(&mut start, solver, sensitivities)?;
        Ok(Self {
            start,
            start_step: solver.state().h,
            verified: None,
            sensitivities,
        })
    }

    fn fill<'a, Eqn, S>(point: &mut RestartPoint<V>, solver: &S, sensitivities: bool) -> Result<()>
    where
        Eqn: diffsol::OdeEquations<V = V, T = f64> + 'a,
        S: StepSolution<'a, Eqn>,
    {
        point.time = solver.state().t;
        solver
            .solution_into(&mut point.y)
            .map_err(|e| ode_solver_failure("generic_ode solve failed", e))?;
        if sensitivities {
            let s = solver.state().s;
            if point.s.len() == s.len() {
                for (to, from) in point.s.iter_mut().zip(s) {
                    to.copy_from(from);
                }
            } else {
                point.s = s.to_vec();
            }
        }
        Ok(())
    }

    /// Whether the right-hand side refuses `y`: it returns a non-finite rate where the model
    /// refuses a point (`tape_forward`).
    fn refused<'a, Eqn, S>(solver: &S, y: &V, time: f64) -> bool
    where
        Eqn: diffsol::OdeEquations<V = V, T = f64> + 'a,
        S: StepSolution<'a, Eqn>,
    {
        use diffsol::NonLinearOp;
        let mut rate = y.clone();
        solver.problem().eqn.rhs().call_inplace(y, time, &mut rate);
        (0..rate.len()).any(|i| !rate.get_index(i).is_finite())
    }

    fn rejected(y: &V) {
        crate::step_trace::record_rejected_trial(y.len(), |i| y.get_index(i));
        DOMAIN_ROLLBACKS.with(|count| count.set(count.get() + 1));
    }

    /// After `solver` failed with `error`: starts the drive over, checked, and returns the step to
    /// restart with from [`Self::restart_point`], or returns `error`.
    fn failed<'a, Eqn, S>(&mut self, solver: &S, error: diffsol::DiffsolError) -> Result<f64>
    where
        Eqn: diffsol::OdeEquations<V = V, T = f64> + 'a,
        S: StepSolution<'a, Eqn>,
    {
        let failure = || ode_solver_failure("generic_ode solve failed", error);
        if self.verified.is_some() {
            return Err(failure());
        }
        let mut reached = self.start.clone();
        Self::fill(&mut reached, solver, self.sensitivities)?;
        if !Self::refused(solver, &reached.y, reached.time)
            || Self::refused(solver, &self.start.y, self.start.time)
        {
            return Err(failure());
        }
        Self::rejected(&reached.y);
        self.verified = Some((self.start.clone(), reached));
        Ok(self.start_step)
    }

    /// After `solver` accepted a step: once checked, rejects it if the right-hand side refuses the
    /// solution it reached, returning the step to restart with from [`Self::restart_point`].
    fn judge<'a, Eqn, S>(&mut self, solver: &S) -> Result<Option<f64>>
    where
        Eqn: diffsol::OdeEquations<V = V, T = f64> + 'a,
        S: StepSolution<'a, Eqn>,
    {
        use diffsol::OdeSolverConfig;
        let Some((verified, candidate)) = self.verified.as_mut() else {
            return Ok(None);
        };
        Self::fill(candidate, solver, self.sensitivities)?;
        if !Self::refused(solver, &candidate.y, candidate.time) {
            std::mem::swap(verified, candidate);
            return Ok(None);
        }
        let step = 0.3 * (candidate.time - verified.time);
        if step < *solver.config().as_base_ref().minimum_timestep {
            return Err(MantraError::OdeSolverFailure {
                kind: mantra_types::OdeSolverFailureKind::MinimumStepSizeReached,
                message: format!(
                    "generic_ode solve failed: the step from t = {} reached a solution the \
                     right-hand side refuses, and cannot shrink under the minimum step",
                    verified.time
                ),
            });
        }
        Self::rejected(&candidate.y);
        Ok(Some(step))
    }

    /// Records that `written` targets were written out by the solution [`Self::judge`] accepted.
    fn written(&mut self, written: usize) {
        if let Some((verified, _)) = self.verified.as_mut() {
            verified.written = written;
        }
    }

    /// The solution a restart starts from: the last the right-hand side accepted.
    fn restart_point(&self) -> &RestartPoint<V> {
        self.verified
            .as_ref()
            .map_or(&self.start, |(verified, _)| verified)
    }

    /// Restarts `solver` from [`Self::restart_point`] with `step`.
    fn restart<'a, Eqn, S>(&self, solver: &mut S, step: f64)
    where
        Eqn: diffsol::OdeEquations<V = V, T = f64> + 'a,
        S: StepSolution<'a, Eqn>,
    {
        use diffsol::NonLinearOp;
        let point = self.restart_point();
        let mut rate = point.y.clone();
        solver
            .problem()
            .eqn
            .rhs()
            .call_inplace(&point.y, point.time, &mut rate);
        let state = solver.state_mut();
        state.y.copy_from(&point.y);
        state.dy.copy_from(&rate);
        *state.t = point.time;
        *state.h = step;
    }

    /// [`Self::restart`] for a solver carrying forward sensitivities, whose rates are
    /// `J s_i + f_p e_i` at the restart point, as diffsol computes them when it starts a solve.
    fn restart_with_sensitivities<'a, Eqn, S>(&self, solver: &mut S, step: f64)
    where
        Eqn: diffsol::OdeEquationsImplicitSens<V = V, T = f64> + 'a,
        S: StepSolution<'a, Eqn>,
    {
        use diffsol::NonLinearOp;
        self.restart(solver, step);
        let point = self.restart_point();
        let mut sensitivity_rates = point.s.clone();
        {
            let rate = solver.state().dy.clone();
            let mut sensitivity_rhs = diffsol::SensRhs::new(&solver.problem().eqn, true);
            sensitivity_rhs.update_state(&point.y, &rate, point.time);
            for (i, (s, ds)) in point.s.iter().zip(&mut sensitivity_rates).enumerate() {
                sensitivity_rhs.set_param_index(i);
                sensitivity_rhs.call_inplace(s, point.time, ds);
            }
        }
        let state = solver.state_mut();
        for (to, from) in state.s.iter_mut().zip(&point.s) {
            to.copy_from(from);
        }
        for (to, from) in state.ds.iter_mut().zip(&sensitivity_rates) {
            to.copy_from(from);
        }
    }
}

/// Shows a state watch (issue #14) an accepted step's state.
fn watch_accepted<V: diffsol::Vector<T = f64>>(y: &V, time: f64) {
    if crate::step_trace::is_watching() {
        crate::step_trace::record_accepted_state(time, y.len(), |i| y.get_index(i));
    }
}

/// Shows a state watch (issue #14) a state written out to a target time.
fn watch_output<V: diffsol::Vector<T = f64>>(y: &V, time: f64) {
    if crate::step_trace::is_watching() {
        crate::step_trace::record_output_state(time, y.len(), |i| y.get_index(i));
    }
}

/// Whether a run's target at `target` is read from the step a solver stopped on at `reached`
/// (`step` its step size). diffsol reports its stop time reached once the solver is within
/// `100 eps (|t| + |h|)` of it (`handle_tstop`), so a step shortened to land on the stop time can
/// stop an ulp short of it, and a target there lies past the step: diffsol refuses to interpolate
/// at it. Such a target is the stop time to rounding and is read at `reached`; a target past that
/// allowance was not reached, which is an error, never a value read off the step.
fn read_at_stop(target: f64, reached: f64, step: f64) -> Result<bool> {
    if target < reached {
        return Ok(false);
    }
    let allowance = 100.0 * f64::EPSILON * (reached.abs() + step.abs());
    if target - reached <= allowance {
        Ok(true)
    } else {
        Err(MantraError::OdeSolverFailure {
            kind: mantra_types::OdeSolverFailureKind::Other,
            message: format!(
                "generic_ode solve failed: the solver stopped at t = {reached}, short of the \
                 target t = {target} by more than rounding"
            ),
        })
    }
}

/// A drive's stop time, handed to diffsol only before the step that can reach it (issue #420).
///
/// diffsol checks its stop time at the end of every step (`handle_tstop`). Where the next step
/// would pass it, the step is shortened to land on it, and BDF rescales its history to the new
/// step (`_update_step_size`), whose length can be any small fraction of the one just taken. The
/// targets inside the step just taken are read after that, through BDF's interpolant, which takes
/// the rescaled history up to the k-th power of `(t - t_n) / h` at order k. Between a step of
/// 0.086 h and a remainder of 1.2e-5 h, at order 5, a concentration was read 2.6e-5 off, at
/// rtol 1e-8; an adaptive integral whose node read it could not converge.
///
/// So the stop time is armed once the step about to be taken reaches it, by diffsol's own
/// allowance, after the targets of the step before were read. Until then `handle_tstop` changes
/// nothing, so the steps are diffsol's, bit for bit; only the reads in the step before the shortened
/// one move, to the history before its rescaling. A step that lands on the stop time unarmed is
/// reported as reaching it, as diffsol would have. A drive that restarts from a rollback point once
/// armed arms again at once, as before. A Runge-Kutta stepper interpolates from the step it took,
/// which the stop time does not touch.
struct StopTime {
    stop: f64,
    armed: bool,
}

impl StopTime {
    fn new(stop: f64) -> Self {
        Self { stop, armed: false }
    }

    /// diffsol's allowance for having reached a stop time (`handle_tstop`).
    fn allowance(t: f64, h: f64) -> f64 {
        100.0 * f64::EPSILON * (t.abs() + h.abs())
    }

    /// Before a step: hands diffsol the stop time if the step can reach it.
    fn arm<'a, Eqn, S>(&mut self, solver: &mut S) -> std::result::Result<(), diffsol::DiffsolError>
    where
        Eqn: diffsol::OdeEquations + diffsol::Op<T = f64> + 'a,
        S: diffsol::OdeSolverMethod<'a, Eqn>,
    {
        let (t, h) = (solver.state().t, solver.state().h);
        if !self.armed && t + h > self.stop - Self::allowance(t, h) {
            solver.set_stop_time(self.stop)?;
            self.armed = true;
        }
        Ok(())
    }

    /// After a step: what diffsol reported, or that the stop time was reached where a step landed
    /// on it unarmed.
    fn stopped<'a, Eqn, S>(
        &mut self,
        solver: &S,
        stopped: diffsol::OdeSolverStopReason<f64>,
    ) -> diffsol::OdeSolverStopReason<f64>
    where
        Eqn: diffsol::OdeEquations + diffsol::Op<T = f64> + 'a,
        S: diffsol::OdeSolverMethod<'a, Eqn>,
    {
        let (t, h) = (solver.state().t, solver.state().h);
        if !self.armed
            && matches!(stopped, diffsol::OdeSolverStopReason::InternalTimestep)
            && (t - self.stop).abs() <= Self::allowance(t, h)
        {
            self.armed = true;
            return diffsol::OdeSolverStopReason::TstopReached;
        }
        stopped
    }

    /// After a restart from a rollback point: the stop time again, if it was armed.
    fn rearm<'a, Eqn, S>(
        &mut self,
        solver: &mut S,
    ) -> std::result::Result<(), diffsol::DiffsolError>
    where
        Eqn: diffsol::OdeEquations + diffsol::Op<T = f64> + 'a,
        S: diffsol::OdeSolverMethod<'a, Eqn>,
    {
        if self.armed {
            solver.set_stop_time(self.stop)?;
        }
        Ok(())
    }
}

/// Drives `solver` from its current state to `dt` via diffsol's manual step loop, shared across
/// every `GenericOdeSolverMethod` whose concrete diffsol type differs (`Bdf<LS>`/`Sdirk<LS>`/
/// `ExplicitRk`) but which all implement `OdeSolverMethod` (issue #137 phase 2). Used by the
/// single-target `solve_ode_segment*` functions, which only need the final state once `dt` is
/// reached — no interpolation. See `solve_ode_run_higher_order`'s doc comment for why this project
/// drives diffsol manually instead of using its own `solve_dense`.
/// `base_time` is the absolute time the segment starts at, which only the step trace reads.
/// `reads_time` says the right-hand side reads time ([`rhs_reads_time`]); its first step is then
/// estimated inside the segment ([`keep_first_probe_inside`]).
fn drive_generic_ode_segment<'a, Eqn, S>(
    solver: &mut S,
    budget: usize,
    base_time: f64,
    dt: f64,
    reads_time: bool,
) -> Result<()>
where
    Eqn: diffsol::OdeEquations + diffsol::Op<T = f64> + 'a,
    S: StepSolution<'a, Eqn>,
{
    drive_generic_ode_segment_watched(solver, budget, base_time, dt, reads_time, |_| {}, None)
}

/// diffsol's first step, estimated again inside the solve where the right-hand side reads time
/// (issue #303).
///
/// diffsol estimates a solve's first step by Hairer, Norsett and Wanner's rule: from the
/// right-hand side at the start and once more at `t0 + h0`, `h0 = 0.01 |y| / |y'|` in the error
/// norm, a hundredth of the state's time constant whatever the solve's length. Where the state
/// barely moves at the start, that probe lies far past the solve's end. A right-hand side that does
/// not read time sees there only a small move of the state along `y'`. One that reads time (the
/// event time, a clock, a smooth covariate, a transit input) is evaluated at an instant the solve
/// never reaches, under inputs that are not this segment's. A newborn's weight, whose input has
/// not begun and whose loss rate starts near zero, put the probe 20,000 h past birth, where a rate
/// growing as `exp(0.0448 t)` overflows: the estimate's curvature was enormous, the first step near
/// `1e-50`, and the joint higher-order solve failed at birth below the step floor. Where the
/// right-hand side reads time and the probe lies past `end`, the estimate is made again by the same
/// rule with the probe at `end`, as the Rosenbrock steppers' own estimate always takes it
/// (`rodas4::starting_step`). Every other first step is diffsol's, bit for bit.
fn keep_first_probe_inside<'a, Eqn, S>(solver: &mut S, end: f64)
where
    Eqn: diffsol::OdeEquations + diffsol::Op<T = f64> + 'a,
    S: diffsol::OdeSolverMethod<'a, Eqn>,
{
    use diffsol::{NonLinearOp, Vector};
    let (t0, y0, f0) = {
        let state = solver.state();
        (state.t, state.y.clone(), state.dy.clone())
    };
    let problem = solver.problem();
    let norm = |v: &Eqn::V| v.squared_norm(&y0, &problem.atol, problem.rtol).sqrt();
    let (d0, d1) = (norm(&y0), norm(&f0));
    let h0 = if d0 < 1e-5 || d1 < 1e-5 {
        1e-6
    } else {
        0.01 * (d0 / d1)
    };
    let span = end - t0;
    if span <= 0.0 || t0 + h0 <= end {
        return;
    }
    let mut y1 = y0.clone();
    y1.axpy(span, &f0, 1.0);
    let mut change = problem.eqn.rhs().call(&y1, t0 + span);
    change.axpy(-1.0, &f0, 1.0);
    let d2 = norm(&change) / span;
    // diffsol's comparisons, so that a non-finite curvature leaves the step it would.
    let max_d = if d2 < d1 { d1 } else { d2 };
    let h1 = if max_d < 1e-15 {
        (span * 1e-3).max(1e-6)
    } else {
        mantra_types::math::powf(0.01 / max_d, 1.0 / (1.0 + solver.order() as f64))
    };
    let mut h = 100.0 * span;
    if h > h1 {
        h = h1;
    }
    *solver.state_mut().h = h;
}

/// Shows `dense` (issue #326) the step `solver` just took from `previous` (both relative to
/// `base_time`), with its dense output.
fn show_dense_step<'a, Eqn, S>(
    solver: &S,
    base_time: f64,
    previous: f64,
    dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<()>
where
    Eqn: diffsol::OdeEquations + diffsol::Op<T = f64> + 'a,
    S: StepSolution<'a, Eqn>,
{
    let Some(dense) = dense else {
        return Ok(());
    };
    let reached = solver.state().t;
    let mut at = |time: f64| -> Result<Vec<f64>> {
        // A watcher names instants as `base_time + t`; taking `base_time` off again can round a
        // step's own start to just before it, which the Runge-Kutta steppers' interpolation
        // refuses (BDF's and Rodas4's do not), so the instant is held inside the step.
        let relative = (time - base_time).max(previous);
        let y = if relative >= reached {
            solver.solution()?.into_owned()
        } else {
            solver
                .interpolate(relative)
                .map_err(|e| ode_solver_failure("generic_ode solve failed", e))?
        };
        Ok((0..y.len()).map(|i| y.get_index(i)).collect())
    };
    dense.step(base_time + previous, base_time + reached, &mut at)
}

/// [`drive_generic_ode_segment`], with `after_step` shown the solver after every internal step and
/// `dense` (issue #326) every accepted step, the last one included, with the stepper's dense output.
fn drive_generic_ode_segment_watched<'a, Eqn, S>(
    solver: &mut S,
    budget: usize,
    base_time: f64,
    dt: f64,
    reads_time: bool,
    mut after_step: impl FnMut(&S),
    mut dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<()>
where
    Eqn: diffsol::OdeEquations + diffsol::Op<T = f64> + 'a,
    S: StepSolution<'a, Eqn>,
{
    if reads_time {
        keep_first_probe_inside(solver, dt);
    }
    let mut stop_time = StopTime::new(dt);
    stop_time
        .arm(solver)
        .map_err(|e| MantraError::Numerical(format!("generic_ode solve failed: {e}")))?;
    let mut steps = StepCount::start(budget);
    let mut rollback = DomainRollback::start(solver, false)?;
    // Where the step being taken starts, for `dense`.
    let mut previous = solver.state().t;
    loop {
        // Either a step to restart with from the rollback's restart point, or the step taken.
        stop_time
            .arm(solver)
            .map_err(|e| ode_solver_failure("generic_ode solve failed", e))?;
        let next = match solver.step() {
            Ok(stopped) => {
                let stopped = stop_time.stopped(solver, stopped);
                match rollback.judge(solver)? {
                    Some(step) => ControlFlow::Break(step),
                    None => ControlFlow::Continue(stopped),
                }
            }
            Err(error) => {
                steps = StepCount::start(budget);
                ControlFlow::Break(rollback.failed(solver, error)?)
            }
        };
        let stopped = match next {
            ControlFlow::Break(step) => {
                rollback.restart(solver, step);
                previous = rollback.restart_point().time;
                stop_time
                    .rearm(solver)
                    .map_err(|e| ode_solver_failure("generic_ode solve failed", e))?;
                continue;
            }
            ControlFlow::Continue(stopped) => stopped,
        };
        match stopped {
            diffsol::OdeSolverStopReason::TstopReached => {
                // The step taken, never `h`: unarmed (#424), `h` is the next step's proposal
                // before a stop time shortens it.
                crate::step_trace::record_ode_step(
                    base_time + solver.state().t,
                    solver.state().t - previous,
                );
                let y = solver.solution()?;
                watch_accepted(&*y, base_time + solver.state().t);
                require_finite_step(&*y, base_time + solver.state().t)?;
                watch_output(&*y, base_time + solver.state().t);
                show_dense_step(
                    solver,
                    base_time,
                    previous,
                    crate::model_events_detect::again(&mut dense),
                )?;
                break;
            }
            diffsol::OdeSolverStopReason::InternalTimestep => {
                // The step taken, never `h`: unarmed (#424), `h` is the next step's proposal
                // before a stop time shortens it.
                crate::step_trace::record_ode_step(
                    base_time + solver.state().t,
                    solver.state().t - previous,
                );
                let y = solver.solution()?;
                watch_accepted(&*y, base_time + solver.state().t);
                require_finite_step(&*y, base_time + solver.state().t)?;
                steps.take(solver.state().t, dt)?;
                after_step(solver);
                show_dense_step(
                    solver,
                    base_time,
                    previous,
                    crate::model_events_detect::again(&mut dense),
                )?;
                previous = solver.state().t;
            }
            diffsol::OdeSolverStopReason::RootFound(..) => {
                unreachable!("generic_ode never configures a root/event operator on this problem")
            }
        }
    }
    Ok(())
}

/// The run-batched (multi-target) sibling of [`drive_generic_ode_segment`]: drives `solver` to
/// `last_dt`, draining every one of `remaining_targets` (all `> 0` relative to `base_time`, sorted
/// ascending) as it goes via a direct state read (when a target coincides with an accepted step)
/// or `interpolate` (otherwise) — this file's own established dense-output convention (see
/// `solve_ode_run_higher_order`'s doc comment), reused unchanged across every
/// `GenericOdeSolverMethod`. `unpack` converts one raw solver-state vector plus its absolute
/// target time into the caller's own per-order result type (`OdeState`/`OdeStateSecondOrder`/
/// `OdeStateHigherOrder`).
fn drive_generic_ode_run<'a, Eqn, S, R>(
    solver: &mut S,
    budget: usize,
    remaining_targets: &[f64],
    base_time: f64,
    last_dt: f64,
    unpack: impl FnMut(&Eqn::V, f64) -> R,
) -> Result<Vec<R>>
where
    Eqn: diffsol::OdeEquations + diffsol::Op<T = f64> + 'a,
    S: StepSolution<'a, Eqn>,
{
    drive_generic_ode_run_watched(
        solver,
        budget,
        remaining_targets,
        base_time,
        last_dt,
        unpack,
        |_| {},
        None,
    )
}

/// [`drive_generic_ode_run`], with `after_step` shown the solver after every internal step and
/// `dense` (issue #326) every accepted step, the last one included, with the stepper's dense output.
#[allow(clippy::too_many_arguments)]
fn drive_generic_ode_run_watched<'a, Eqn, S, R>(
    solver: &mut S,
    budget: usize,
    remaining_targets: &[f64],
    base_time: f64,
    last_dt: f64,
    mut unpack: impl FnMut(&Eqn::V, f64) -> R,
    mut after_step: impl FnMut(&S),
    mut dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<Vec<R>>
where
    Eqn: diffsol::OdeEquations + diffsol::Op<T = f64> + 'a,
    S: StepSolution<'a, Eqn>,
{
    let mut results = Vec::with_capacity(remaining_targets.len());
    let mut next_idx = 0usize;
    let mut stop_time = StopTime::new(last_dt);
    stop_time
        .arm(solver)
        .map_err(|e| MantraError::Numerical(format!("generic_ode solve failed: {e}")))?;
    let mut steps = StepCount::start(budget);
    let mut rollback = DomainRollback::start(solver, false)?;
    // Where the step being taken starts, for `dense`.
    let mut previous = solver.state().t;
    loop {
        // Either a step to restart with from the rollback's restart point, or the step taken.
        stop_time
            .arm(solver)
            .map_err(|e| ode_solver_failure("generic_ode solve failed", e))?;
        let next = match solver.step() {
            Ok(stopped) => {
                let stopped = stop_time.stopped(solver, stopped);
                match rollback.judge(solver)? {
                    Some(step) => ControlFlow::Break(step),
                    None => ControlFlow::Continue(stopped),
                }
            }
            Err(error) => {
                steps = StepCount::start(budget);
                ControlFlow::Break(rollback.failed(solver, error)?)
            }
        };
        let stopped = match next {
            ControlFlow::Break(step) => {
                rollback.restart(solver, step);
                previous = rollback.restart_point().time;
                stop_time
                    .rearm(solver)
                    .map_err(|e| ode_solver_failure("generic_ode solve failed", e))?;
                // What was written out after the restart point is written again.
                next_idx = rollback.restart_point().written;
                results.truncate(next_idx);
                continue;
            }
            ControlFlow::Continue(stopped) => stopped,
        };
        match stopped {
            diffsol::OdeSolverStopReason::TstopReached => {
                // The step taken, never `h`: unarmed (#424), `h` is the next step's proposal
                // before a stop time shortens it.
                crate::step_trace::record_ode_step(
                    base_time + solver.state().t,
                    solver.state().t - previous,
                );
                let y_step = solver.solution()?;
                watch_accepted(&*y_step, base_time + solver.state().t);
                require_finite_step(&*y_step, base_time + solver.state().t)?;
                // `last_dt` (this step's arrival time) is `>=` every remaining target by
                // construction, so every one of them is now drainable — not just the last, as an
                // earlier version of this loop assumed. That assumption held under BDF's
                // characteristically fine-grained steps but was already wrong in general: nothing
                // stops the *final* accepted step (the one landing exactly on `last_dt`, reported
                // here rather than as `InternalTimestep`) from also being the first step whose
                // interval covers two or more still-pending targets — exactly what an adaptive
                // explicit method's much larger steps make routine (issue #137 phase 2 exposed
                // this via `Tsit45`, which panicked the `debug_assert_eq!` this comment replaces).
                while next_idx < remaining_targets.len() {
                    let dt_target = remaining_targets[next_idx] - base_time;
                    let state = solver.state();
                    let value = if read_at_stop(dt_target, state.t, state.h)? {
                        watch_output(&*y_step, remaining_targets[next_idx]);
                        unpack(&y_step, remaining_targets[next_idx])
                    } else {
                        let y = solver
                            .interpolate(dt_target)
                            .map_err(|e| ode_solver_failure("generic_ode solve failed", e))?;
                        watch_output(&y, remaining_targets[next_idx]);
                        unpack(&y, remaining_targets[next_idx])
                    };
                    results.push(value);
                    next_idx += 1;
                }
                show_dense_step(
                    solver,
                    base_time,
                    previous,
                    crate::model_events_detect::again(&mut dense),
                )?;
                break;
            }
            diffsol::OdeSolverStopReason::InternalTimestep => {
                // The step taken, never `h`: unarmed (#424), `h` is the next step's proposal
                // before a stop time shortens it.
                crate::step_trace::record_ode_step(
                    base_time + solver.state().t,
                    solver.state().t - previous,
                );
                let y_step = solver.solution()?;
                watch_accepted(&*y_step, base_time + solver.state().t);
                require_finite_step(&*y_step, base_time + solver.state().t)?;
                steps.take(solver.state().t, last_dt)?;
                while next_idx < remaining_targets.len()
                    && remaining_targets[next_idx] - base_time <= solver.state().t
                {
                    let dt_target = remaining_targets[next_idx] - base_time;
                    let value = if dt_target == solver.state().t {
                        watch_output(&*y_step, remaining_targets[next_idx]);
                        unpack(&y_step, remaining_targets[next_idx])
                    } else {
                        let y = solver
                            .interpolate(dt_target)
                            .map_err(|e| ode_solver_failure("generic_ode solve failed", e))?;
                        watch_output(&y, remaining_targets[next_idx]);
                        unpack(&y, remaining_targets[next_idx])
                    };
                    results.push(value);
                    next_idx += 1;
                }
                rollback.written(next_idx);
                after_step(solver);
                show_dense_step(
                    solver,
                    base_time,
                    previous,
                    crate::model_events_detect::again(&mut dense),
                )?;
                previous = solver.state().t;
            }
            diffsol::OdeSolverStopReason::RootFound(..) => {
                unreachable!("generic_ode never configures a root/event operator on this problem")
            }
        }
    }
    Ok(results)
}

/// The state and forward sensitivities at each of `t_eval` (sorted ascending, none before the
/// solver's time), one column per time: diffsol's own `solve_dense_sensitivities` as this file's
/// loop (issue #14), so that a step can be rejected after diffsol accepted it (see
/// [`DomainRollback`]). Same stop time and same steps; a drive with no rollback returns what
/// diffsol's returned, bit for bit, except at a time inside the step before one shortened to the
/// stop time, which is read before diffsol rescales its history for it ([`StopTime`]).
#[allow(clippy::type_complexity)]
fn drive_generic_ode_sensitivity_run<'a, Eqn, S>(
    solver: &mut S,
    budget: usize,
    t_eval: &[f64],
    reads_time: bool,
) -> Result<(
    <Eqn::V as diffsol::DefaultDenseMatrix>::M,
    Vec<<Eqn::V as diffsol::DefaultDenseMatrix>::M>,
)>
where
    Eqn: diffsol::OdeEquationsImplicitSens + diffsol::Op<T = f64> + 'a,
    Eqn::V: diffsol::DefaultDenseMatrix,
    S: StepSolution<'a, Eqn>,
{
    use diffsol::{Matrix, Op, Vector, VectorViewMut};
    let failure = |e| ode_solver_failure("generic_ode solve failed", e);
    let nstates = solver.problem().eqn.rhs().nstates();
    let nparams = solver.problem().eqn.rhs().nparams();
    let ctx = solver.problem().context().clone();
    let mut states =
        <Eqn::V as diffsol::DefaultDenseMatrix>::M::zeros(nstates, t_eval.len(), ctx.clone());
    let mut sensitivities = vec![states.clone(); nparams];
    let mut y = Eqn::V::zeros(nstates, ctx.clone());
    let mut s = vec![Eqn::V::zeros(nstates, ctx); nparams];
    let Some(&stop) = t_eval.last() else {
        return Ok((states, sensitivities));
    };
    if reads_time {
        keep_first_probe_inside(solver, stop);
    }
    let mut stop_time = StopTime::new(stop);
    stop_time.arm(solver).map_err(failure)?;
    // The same step budget as every other drive (`GENERIC_ODE_STEP_BUDGET`): diffsol's own
    // loop, which this one ports, has none, and a residual cost's polish from a wide start once
    // spent hours in one such solve.
    let mut steps = StepCount::start(budget);
    let mut rollback = DomainRollback::start(solver, true)?;
    let mut col = 0;
    loop {
        // Either a step to restart with from the rollback's restart point, or the step taken.
        stop_time.arm(solver).map_err(failure)?;
        let next = match solver.step() {
            Ok(stopped) => {
                let stopped = stop_time.stopped(solver, stopped);
                match rollback.judge(solver)? {
                    Some(step) => ControlFlow::Break(step),
                    None => ControlFlow::Continue(stopped),
                }
            }
            Err(error) => {
                steps = StepCount::start(budget);
                ControlFlow::Break(rollback.failed(solver, error)?)
            }
        };
        let stopped = match next {
            ControlFlow::Break(step) => {
                rollback.restart_with_sensitivities(solver, step);
                stop_time.rearm(solver).map_err(failure)?;
                col = rollback.restart_point().written;
                continue;
            }
            ControlFlow::Continue(stopped) => stopped,
        };
        // At the stop time, a target the solver stopped short of by rounding is read where it
        // stopped (`read_at_stop`); diffsol's own loop asserts there is none.
        while col < t_eval.len() {
            let state = solver.state();
            let at = if t_eval[col] <= state.t {
                t_eval[col]
            } else if matches!(stopped, diffsol::OdeSolverStopReason::TstopReached)
                && read_at_stop(t_eval[col], state.t, state.h)?
            {
                state.t
            } else {
                break;
            };
            solver.interpolate_inplace(at, &mut y).map_err(failure)?;
            solver
                .interpolate_sens_inplace(at, &mut s)
                .map_err(failure)?;
            states.column_mut(col).copy_from(&y);
            for (matrix, s_j) in sensitivities.iter_mut().zip(&s) {
                matrix.column_mut(col).copy_from(s_j);
            }
            col += 1;
        }
        match stopped {
            diffsol::OdeSolverStopReason::InternalTimestep => {
                steps.take(solver.state().t, stop)?;
                rollback.written(col);
            }
            diffsol::OdeSolverStopReason::TstopReached => break,
            diffsol::OdeSolverStopReason::RootFound(..) => {
                unreachable!("generic_ode never configures a root/event operator on this problem")
            }
        }
    }
    Ok((states, sensitivities))
}

/// The checkpointed adjoint's forward pass (issue #129): diffsol's own
/// `solve_dense_with_checkpointing` as this file's loop, for a problem with no root (the adjoint
/// splits a subject at every dose boundary after t = 0). It records the same checkpoints, one
/// every 500 steps as diffsol's default, with the samples since the last one for the final
/// segment's Hermite interpolant, and writes the same columns, the problem's outputs at each of
/// `times` (sorted ascending, none before the solver's time). A drive whose stop time is reached
/// exactly returns what diffsol's returned, bit for bit, except at a time inside the step before one
/// shortened to the stop time ([`StopTime`]); its checkpoints are diffsol's.
///
/// It differs where the solver stops a rounding short of the stop time (`read_at_stop`): a target
/// there is read where it stopped. diffsol's loop asserts no target is left and panics, which a
/// BDF solve does for some stop times. Returns, beside the checkpoints and the columns, the time
/// the solver reached, which the backward pass must be given for such a target: it applies a
/// time's seed only at or before the end of the forward solve.
#[allow(clippy::type_complexity)]
fn drive_checkpointed_forward_run<'a, Eqn, S>(
    solver: &mut S,
    budget: usize,
    times: &[f64],
) -> Result<(
    diffsol::CheckpointingPath<Eqn, S::State>,
    Vec<Vec<f64>>,
    f64,
)>
where
    Eqn: diffsol::OdeEquations + diffsol::Op<T = f64> + 'a,
    S: diffsol::OdeSolverMethod<'a, Eqn>,
{
    use diffsol::{NonLinearOp, Op, Vector};
    const STEPS_BETWEEN_CHECKPOINTS: usize = 500;
    let failure = |e| ode_solver_failure("generic_ode adjoint forward solve failed", e);
    if solver.problem().integrate_out || solver.problem().eqn.root().is_some() {
        return Err(MantraError::Numerical(
            "checkpointed adjoint: the forward pass drives a problem with no root and \
outputs read from the state"
                .into(),
        ));
    }
    let Some(&stop) = times.last() else {
        return Err(MantraError::Numerical(
            "checkpointed adjoint: a forward pass needs a time to stop at".into(),
        ));
    };
    let ctx = solver.problem().context().clone();
    let nstates = solver.problem().eqn.rhs().nstates();
    let mut y = Eqn::V::zeros(nstates, ctx.clone());
    let mut output = solver
        .problem()
        .eqn
        .out()
        .map(|out| Eqn::V::zeros(out.nout(), ctx));
    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(times.len());

    let mut stop_time = StopTime::new(stop);
    stop_time.arm(solver).map_err(failure)?;
    // The samples since the last checkpoint: `(t, y, dy)` at each accepted step.
    let sample = |solver: &S, ts: &mut Vec<f64>, ys: &mut Vec<Eqn::V>, ydots: &mut Vec<Eqn::V>| {
        ts.push(solver.state().t);
        ys.push(solver.state().y.clone());
        ydots.push(solver.state().dy.clone());
    };
    let mut checkpoints = vec![solver.state_clone()];
    let (mut ts, mut ys, mut ydots) = (Vec::new(), Vec::new(), Vec::new());
    sample(solver, &mut ts, &mut ys, &mut ydots);
    let mut steps_since_checkpoint = 0;
    let mut steps = StepCount::start(budget);
    loop {
        let stopped = solver.step().map_err(failure)?;
        let stopped = stop_time.stopped(solver, stopped);
        let at_stop = matches!(stopped, diffsol::OdeSolverStopReason::TstopReached);
        // The targets in the step just taken are read before the stop time is armed for the next
        // ([`StopTime`]); the sample and any checkpoint after, as diffsol held them before.
        while columns.len() < times.len() {
            let state = solver.state();
            let target = times[columns.len()];
            let at = if target <= state.t {
                target
            } else if at_stop && read_at_stop(target, state.t, state.h)? {
                state.t
            } else {
                break;
            };
            solver.interpolate_inplace(at, &mut y).map_err(failure)?;
            let read = match (solver.problem().eqn.out(), output.as_mut()) {
                (Some(out), Some(output)) => {
                    out.call_inplace(&y, at, output);
                    &*output
                }
                _ => &y,
            };
            columns.push((0..read.len()).map(|i| read.get_index(i)).collect());
        }
        match stopped {
            diffsol::OdeSolverStopReason::InternalTimestep => {
                steps.take(solver.state().t, stop)?;
                stop_time.arm(solver).map_err(failure)?;
                sample(solver, &mut ts, &mut ys, &mut ydots);
                steps_since_checkpoint += 1;
                if steps_since_checkpoint > STEPS_BETWEEN_CHECKPOINTS {
                    checkpoints.push(solver.checkpoint());
                    (ts, ys, ydots) = (Vec::new(), Vec::new(), Vec::new());
                    sample(solver, &mut ts, &mut ys, &mut ydots);
                    steps_since_checkpoint = 0;
                }
            }
            diffsol::OdeSolverStopReason::TstopReached => {}
            diffsol::OdeSolverStopReason::RootFound(..) => {
                unreachable!("the checkpointed adjoint's forward problem has no root")
            }
        }
        if at_stop {
            break;
        }
    }
    sample(solver, &mut ts, &mut ys, &mut ydots);
    checkpoints.push(solver.state_clone());
    let last_segment = diffsol::HermiteInterpolator::new(ys, ydots, ts);
    let start = checkpoints.len() - 2;
    let checkpointing =
        diffsol::Checkpointing::new::<S>(None, start, checkpoints, Some(last_segment));
    Ok((vec![checkpointing], columns, solver.state().t))
}

/// diffsol's `bdf_solver_adjoint` (issue #129) with its first step chosen where diffsol's own
/// choice would leave the forward solve. diffsol starts the backward pass from the forward pass's
/// last step and replaces it by its step-size estimate, which evaluates the adjoint equations once
/// at `h0` before the backward pass's start (`h0 = 0.01 |y|/|y'|`, about a hundredth of the
/// adjoint's fastest time constant, or `1e-6`): on a forward solve shorter than that, the forward
/// solution is read before its start, and diffsol unwraps the refusal and panics. That happens
/// to a chunk the adjoint splits short, as a one-minute infusion is. There the backward pass
/// starts from the forward pass's last step, the step diffsol assigns before its estimate, which
/// lies within the solve; everywhere else the estimate is diffsol's, bit for bit.
#[allow(clippy::type_complexity)]
fn bdf_adjoint_solver<'a, Eqn, S>(
    problem: &'a OdeSolverProblem<Eqn>,
    checkpointer: diffsol::CheckpointingPath<Eqn, S::State>,
    forward: S,
    nout: usize,
) -> std::result::Result<
    diffsol::Bdf<'a, Eqn, LS, M, diffsol::AdjointEquations<'a, Eqn, S>>,
    diffsol::DiffsolError,
>
where
    Eqn: diffsol::OdeEquationsImplicitAdjoint<T = f64, V = V, M = M, C = diffsol::NalgebraContext>
        + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    use diffsol::OdeSolverState;
    let mut augmented = problem.adjoint_equations(checkpointer, Some(forward), Some(nout));
    let last_h = augmented.last_h();
    let t = augmented.last_t();
    let mut newton = diffsol::NewtonNonlinearSolver::new(LS::default(), diffsol::NoLineSearch);
    let mut state =
        diffsol::BdfState::new_without_initialise_augmented_at(problem, &mut augmented, t)?;
    *state.as_mut().t = t;
    if let Some(h) = last_h {
        *state.as_mut().h = -h;
    }
    state.as_mut().set_consistent(problem, &mut newton)?;
    state
        .as_mut()
        .set_consistent_augmented(problem, &mut augmented, &mut newton)?;
    // The point diffsol's estimate evaluates at, as `set_step_size` computes it.
    let probe = {
        let current = state.as_ref();
        let d0 = current
            .y
            .squared_norm(current.y, &problem.atol, problem.rtol)
            .sqrt();
        let d1 = current
            .dy
            .squared_norm(current.y, &problem.atol, problem.rtol)
            .sqrt();
        if d0 < 1e-5 || d1 < 1e-5 {
            1e-6
        } else {
            0.01 * (d0 / d1)
        }
    };
    if last_h.is_none() || t - probe >= problem.t0 {
        let h = state.as_ref().h;
        state
            .as_mut()
            .set_step_size(h, &problem.atol, problem.rtol, &augmented, 1);
    }
    problem.bdf_solver_adjoint_from_state::<LS, _>(state, augmented)
}

/// Hands one solve's diffsol-side counters to [`crate::telemetry`], whether it finished or failed
/// (issue #14: a failed solve's work was lost), and returns its result.
///
/// diffsol already tracks exactly what is needed to tell apart the three candidate explanations
/// for issue #112's "~170-230 steps per solve regardless of segment duration": Newton iterations
/// (is the corrector the constraint?), local error-test failures (is accuracy the constraint?),
/// and Jacobian/LU setups broken down by cause. Nothing read these before; the step counters in
/// the loops below existed only to trip `GENERIC_ODE_STEP_BUDGET` and were then discarded.
///
/// `augmented_state_width` is the full diffsol state length and `targets` the number of record
/// times this solve wrote out (1 for a per-record solve, more for a batched observation run), so
/// the snapshot can report how wide the integrated system actually was and how much batching
/// happened. `construction_wall_time_ns` is the caller-measured wall time of the `OdeBuilder::build()`
/// call that produced this solve's solver instance — diffsol's own `OdeSolverStatistics` has no
/// counter for construction or its internal Hairer-Norsett-Wanner `h0` search (issue #120: this is
/// the slice a `reset`-based redesign would actually be able to save, as opposed to the BDF
/// order/step-size ramp below, which a `reset` cannot preserve — see
/// `crates/mantra-engine/src/telemetry.rs`'s `CONSTRUCTION_WALL_TIME_NS` doc). Costs a handful of
/// relaxed atomic adds, and only when telemetry is enabled.
fn recorded<Eqn, R>(
    result: Result<R>,
    order: telemetry::SolveOrder,
    augmented_state_width: usize,
    targets: usize,
    statistics: &diffsol::ode_solver::OdeSolverStatistics,
    problem: &diffsol::OdeSolverProblem<Eqn>,
    construction_wall_time_ns: u64,
) -> Result<R>
where
    Eqn: diffsol::OdeEquations + diffsol::Op<T = f64>,
{
    let domain_rollbacks = DOMAIN_ROLLBACKS.with(|count| count.replace(0));
    if !telemetry::is_recording() {
        return result;
    }
    let operator = diffsol::Op::statistics(&problem.eqn);
    telemetry::record_segment_solve(
        order,
        augmented_state_width,
        targets,
        telemetry::SegmentSolveStatistics {
            steps: statistics.number_of_steps as u64,
            error_test_failures: statistics.number_of_error_test_failures as u64,
            newton_iterations: statistics.number_of_nonlinear_solver_iterations as u64,
            newton_failures: statistics.number_of_nonlinear_solver_fails as u64,
            linear_solver_setups: statistics.number_of_linear_solver_setups as u64,
            linear_solver_setups_from_convergence_fail: (statistics
                .number_of_linear_solver_setups_from_first_convergence_fail
                + statistics.number_of_linear_solver_setups_from_second_convergence_fail)
                as u64,
            linear_solver_setups_from_error_test_fail: statistics
                .number_of_linear_solver_setups_from_error_test_fail
                as u64,
            rhs_evaluations: operator.number_of_calls as u64,
            jacobian_evaluations: operator.number_of_matrix_evals as u64,
            jacobian_products: operator.number_of_jac_muls as u64,
            back_solves: 0,
            domain_rollbacks,
            failure: result.as_ref().err().map(failure_kind),
        },
        construction_wall_time_ns,
    );
    result
}

/// The typed kind of a failed `generic_ode` solve, for telemetry: a solver failure's own kind,
/// `Other` for any other error a solve returned.
pub(crate) fn failure_kind(error: &MantraError) -> mantra_types::OdeSolverFailureKind {
    match error {
        MantraError::OdeSolverFailure { kind, .. } => *kind,
        _ => mantra_types::OdeSolverFailureKind::Other,
    }
}

/// A `GenericOde` component's boundary state at one event-record time: each compartment's value
/// plus its exact forward derivatives in the same `[fixed_log; eta]` coordinate order
/// `ForwardValue` uses everywhere else in this crate, and the currently active exogenous infusion
/// rate (plain data, never differentiated — dosing amounts and rates are never model parameters).
#[derive(Debug, Clone)]
struct OdeState {
    compartments: Vec<ForwardValue>,
    /// The constant inflow rate in force into each compartment (issue #259: a route set can
    /// infuse two compartments at once); all zero without an active finite-duration dose.
    infusion_rates: Vec<f64>,
    /// Resolved `(nominal_time, amount)` dose history for `Transit` dosing (issue #93) —
    /// empty and unused for `Direct` dosing, mirroring `transit_absorption.rs`'s own
    /// non-collapsible history (t^(N-1) does not compose across segments).
    transit_history: Vec<(f64, f64)>,
    time: f64,
}

/// `id -> position in the [fixed_log_coordinates(); eta_ids] joint coordinate` — thin alias for
/// `ExecutableModelPlan::coordinate_index` (issue #214: moved to `mantra-model` so every kernel's
/// seeding, not just `generic_ode`'s, can share it).
fn coordinate_index(model: &ExecutableModelPlan) -> BTreeMap<SemanticId, usize> {
    model.coordinate_index()
}

/// Seeds every declared population parameter and every eta as a `ForwardValue` in the joint
/// `[fixed_log_coordinates(); eta_ids]` coordinate — thin alias for
/// `ExecutableModelPlan::seed_fixed_and_random` (issue #214: moved to `mantra-model` so every
/// kernel's first-order seeding, not just `generic_ode`'s, can share one implementation).
pub(crate) fn seed_fixed_and_random(
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> (
    BTreeMap<SemanticId, ForwardValue>,
    BTreeMap<SemanticId, ForwardValue>,
) {
    model.seed_fixed_and_random(eta)
}

/// Group-aware sibling of `seed_fixed_and_random` — thin alias for
/// `ExecutableModelPlan::seed_fixed_and_random_with_group` (issue #81 axis 1, phase 4b-i).
pub(crate) fn seed_fixed_and_random_with_group(
    model: &ExecutableModelPlan,
    eta: &[f64],
    group: &[f64],
) -> (
    BTreeMap<SemanticId, ForwardValue>,
    BTreeMap<SemanticId, ForwardValue>,
) {
    model.seed_fixed_and_random_with_group(eta, Some(group))
}

/// Seeds every declared population parameter and every eta as a `ForwardValue` carrying `k =
/// directions.len()` caller-chosen tangent columns — thin alias for
/// `ExecutableModelPlan::seed_fixed_and_random_directional` (issue #214).
pub(crate) fn seed_fixed_and_random_directional(
    model: &ExecutableModelPlan,
    eta: &[f64],
    directions: &[Vec<f64>],
) -> (
    BTreeMap<SemanticId, ForwardValue>,
    BTreeMap<SemanticId, ForwardValue>,
) {
    model.seed_fixed_and_random_directional(eta, directions)
}

/// Every time-invariant covariate a `generic_ode` right-hand side reads is in the `fixed` map a
/// solve starts from (issue #34). The right-hand side runs inside the integrator's closures, which
/// cannot return an error, so a covariate missing from that map surfaced as a nonlinear solver
/// failure at `t = 0` instead of as itself. It is missing exactly when the plan was not bound to
/// the subject's covariates ([`crate::covariates::bind_subject_covariates`]), which
/// `simulate_subject_predictions` does itself and the derivative entry points leave to their
/// callers. A series-backed covariate is not checked: it reaches the solve through its
/// breakpoints or its interpolator, not through this map.
pub(crate) fn require_bound_covariates<T>(
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, T>,
) -> Result<()> {
    let Some((leaves, _, _)) = model.ode_tape_leaf_ids() else {
        return Ok(());
    };
    let covariates = model.covariate_ids();
    match leaves.iter().find(|id| {
        covariates.contains(*id)
            && !model.series_backed_covariates.contains_key(*id)
            && !model.has_covariate_occurred_series.contains_key(*id)
            && !fixed.contains_key(*id)
    }) {
        Some(id) => Err(MantraError::Validation(format!(
            "unresolved covariate {} in the generic_ode right-hand side: the plan is not bound \
             to this subject's covariates (covariates::bind_subject_covariates)",
            id.0
        ))),
        None => Ok(()),
    }
}

/// Walks the right-hand-side tape for a stepper. Every walk a stepper makes (right-hand side,
/// Jacobian, sensitivity and adjoint closures) goes through here, so a state watch (issue #14,
/// `step_trace::watched_states`) sees each evaluation point and whether it left a function's
/// domain; with no watch it is `ode_tape_forward`.
pub(crate) fn tape_forward<T: DualNumber>(
    plan: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    state: &BTreeMap<SemanticId, T>,
    scratch: &mut Vec<T>,
) -> Result<()> {
    let result = plan.ode_tape_forward(fixed, random, state, scratch);
    // A point with a non-finite input is a probe, not a trial: diffsol finds a Jacobian's
    // sparsity by evaluating it on NaN tangents while it builds the solver.
    if crate::step_trace::is_watching() && state.values().all(DualNumber::is_finite) {
        if let Ok(ode) = generic_ode_kernel(plan) {
            crate::step_trace::record_tape_evaluation(
                ode.compartments
                    .iter()
                    .map(|id| state.get(id).map_or(f64::NAN, |value| value.value())),
                result.is_err(),
            );
        }
    }
    result
}

/// [`tape_forward`] on the third-order carrier with the tape's network calls fused where they can
/// be (`ExecutableModelPlan::ode_tape_forward_fused`, issue #103).
pub(crate) fn tape_forward_fused(
    plan: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, HigherOrderDual>,
    random: &BTreeMap<SemanticId, HigherOrderDual>,
    state: &BTreeMap<SemanticId, HigherOrderDual>,
    scratch: &mut Vec<HigherOrderDual>,
    fusion: &mut mantra_model::NetworkFusion,
) -> Result<()> {
    let result = plan.ode_tape_forward_fused(fixed, random, state, scratch, fusion);
    if crate::step_trace::is_watching() && state.values().all(DualNumber::is_finite) {
        if let Ok(ode) = generic_ode_kernel(plan) {
            crate::step_trace::record_tape_evaluation(
                ode.compartments
                    .iter()
                    .map(|id| state.get(id).map_or(f64::NAN, |value| value.value())),
                result.is_err(),
            );
        }
    }
    result
}

pub(crate) fn generic_ode_kernel(model: &ExecutableModelPlan) -> Result<&CompiledOdeComponent> {
    match &model.kernel {
        CompiledComponent::GenericOde(ode) => Ok(ode),
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::MatrixExponential(_) => Err(MantraError::Unsupported(
            "this function requires a generic_ode component".into(),
        )),
    }
}

/// An explicit `Unsupported` error for a component with a transit input, on execution paths that
/// do not (yet, or ever — see each call site) support transit dosing (issue #93): the matrix-free
/// directional/JVP path (issue #128) and occasion-aware execution, neither of which this landing
/// extends to transit forcing. Every path that *does* support a transit input handles it itself.
fn require_no_transit(ode: &CompiledOdeComponent) -> Result<()> {
    if has_transit(ode) {
        return Err(MantraError::Unsupported(
            "transit dosing (issue #93) is not supported on this generic_ode execution path \
(matrix-free directional derivatives and occasion-aware execution stay Direct-only for this \
landing)"
                .into(),
        ));
    }
    Ok(())
}

/// What a dose does to a `generic_ode` state (issue #259), once the route table has admitted it
/// and the component's landings have said where it goes. `A` is the number type of the dose's
/// amount or rate: `f64` for a statically lowered record, a derivative-carrying value for a
/// resolved one.
pub(crate) enum OdeDoseEffect<A> {
    /// A bolus: the compartment's amount jumps.
    Jump { index: usize, amount: A },
    /// A dose entering through the transit input: it joins the transit dose history.
    Transit { amount: A },
    /// A finite-duration dose starts: a constant inflow into the compartment's balance.
    InflowStart { index: usize, rate: A },
    /// A finite-duration dose stops.
    InflowStop { index: usize, rate: A },
}

/// A finite-duration dose starts: its constant inflow joins the compartment's active rate.
fn start_inflow(infusion_rates: &mut [f64], index: usize, rate: f64) {
    infusion_rates[index] += rate;
}

/// A finite-duration dose stops: its inflow leaves the compartment's active rate.
pub(crate) fn stop_inflow(infusion_rates: &mut [f64], index: usize, rate: f64) -> Result<()> {
    if infusion_rates[index] + 1e-12 < rate {
        return Err(MantraError::Validation(
            "infusion stop exceeds active rate".into(),
        ));
    }
    infusion_rates[index] = (infusion_rates[index] - rate).max(0.0);
    Ok(())
}

/// Where a dose of `shape` lands, or the route table's rejection of it.
fn dose_landing(ode: &CompiledOdeComponent, shape: DoseShape) -> Result<DoseLanding> {
    ode.landings
        .of(shape)
        .ok_or_else(|| crate::dose_route::rejection(&ode.routes, shape))
}

pub(crate) fn finite_dose_index(
    ode: &CompiledOdeComponent,
    administration: mantra_data::DoseAdministration,
) -> Result<usize> {
    let shape = match administration {
        mantra_data::DoseAdministration::Iv => DoseShape::IvInfusion,
        mantra_data::DoseAdministration::Extravascular => DoseShape::ExtravascularFinite,
    };
    match dose_landing(ode, shape)? {
        DoseLanding::Compartment(index) => Ok(index),
        DoseLanding::Transit => Err(crate::dose_route::rejection(&ode.routes, shape)),
    }
}

pub(crate) fn instantaneous_effect<A>(
    ode: &CompiledOdeComponent,
    shape: DoseShape,
    amount: A,
) -> Result<OdeDoseEffect<A>> {
    Ok(match dose_landing(ode, shape)? {
        DoseLanding::Compartment(index) => OdeDoseEffect::Jump { index, amount },
        DoseLanding::Transit => OdeDoseEffect::Transit { amount },
    })
}

/// The effect of a statically lowered dose record, `None` for any other record.
fn static_dose_effect(
    ode: &CompiledOdeComponent,
    event: &EventKind,
) -> Result<Option<OdeDoseEffect<f64>>> {
    crate::dose_route::admit_event(&ode.routes, event)?;
    Ok(match *event {
        EventKind::BolusDose { amount } => {
            Some(instantaneous_effect(ode, DoseShape::IvBolus, amount)?)
        }
        EventKind::ExtravascularDose { amount } => Some(instantaneous_effect(
            ode,
            DoseShape::ExtravascularInstantaneous,
            amount,
        )?),
        EventKind::InfusionStart {
            rate,
            administration,
        } => Some(OdeDoseEffect::InflowStart {
            index: finite_dose_index(ode, administration)?,
            rate,
        }),
        EventKind::InfusionStop {
            rate,
            administration,
        } => Some(OdeDoseEffect::InflowStop {
            index: finite_dose_index(ode, administration)?,
            rate,
        }),
        _ => None,
    })
}

/// The effect of a resolved dose action.
fn action_dose_effect<T: DualNumber>(
    ode: &CompiledOdeComponent,
    action: crate::dose_events::Action<T>,
) -> Result<OdeDoseEffect<T>> {
    crate::dose_route::admit_action(&ode.routes, &action)?;
    match action {
        crate::dose_events::Action::Bolus { amount } => {
            instantaneous_effect(ode, DoseShape::IvBolus, amount)
        }
        crate::dose_events::Action::Extravascular { amount, .. } => {
            instantaneous_effect(ode, DoseShape::ExtravascularInstantaneous, amount)
        }
        crate::dose_events::Action::InfusionStart {
            rate,
            administration,
            ..
        } => Ok(OdeDoseEffect::InflowStart {
            index: finite_dose_index(ode, administration)?,
            rate,
        }),
        crate::dose_events::Action::InfusionStop {
            rate,
            administration,
            ..
        } => Ok(OdeDoseEffect::InflowStop {
            index: finite_dose_index(ode, administration)?,
            rate,
        }),
    }
}

/// Whether the component has a transit input (its dose history, forcing term and reset rule).
fn has_transit(ode: &CompiledOdeComponent) -> bool {
    matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. })
}

/// The compartment the transit input feeds, when the component has one.
fn transit_target_index(ode: &CompiledOdeComponent) -> Option<usize> {
    match &ode.dosing {
        CompiledGenericOdeDosing::Transit {
            target_compartment, ..
        } => ode
            .compartments
            .iter()
            .position(|c| c == target_compartment),
        CompiledGenericOdeDosing::Direct { .. } => None,
    }
}

/// `ktr`/`n`/`bioavailability`, resolved once per solve call (`GenericOdeDosing::Transit`'s own
/// fields are ordinary once-per-subject individual parameters, not per-dose — issue #93), or
/// `None` for `Direct` dosing. Every RHS/Jacobian/sensitivity closure that supports transit
/// dosing resolves this *once* outside its `move` closure (mirroring `fixed_map`/`random_map`'s
/// own "build once, reuse every call" convention — issue #136) and calls [`sum_transit_forcing`]
/// per call, since only the summation depends on the closure's own per-call time `t`.
fn resolve_generic_ode_transit_values<T: DualNumber>(
    ode: &CompiledOdeComponent,
    plan: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
) -> Result<Option<GenericOdeTransitValues<T>>> {
    if !matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. }) {
        return Ok(None);
    }
    Ok(Some(
        plan.generic_ode_transit_values_forward(fixed, random)?,
    ))
}

/// Sums the transit input-rate forcing (issue #93) over the pruned-eligible `history` at absolute
/// time `t`, given already-resolved `values` (see [`resolve_generic_ode_transit_values`]).
/// `None` (`Direct` dosing, or no dose has occurred yet) contributes zero.
fn sum_transit_forcing<T: DualNumber>(
    values: &Option<GenericOdeTransitValues<T>>,
    dimension: usize,
    history: &[(f64, f64)],
    dt_cutoff: f64,
    t: f64,
) -> Result<T> {
    let Some(values) = values else {
        return Ok(T::constant(0.0, dimension));
    };
    let mut total = T::constant(0.0, dimension);
    for &(t_dose, amount) in history {
        if t_dose > t {
            continue;
        }
        let elapsed = t - t_dose;
        if elapsed > dt_cutoff {
            continue;
        }
        let rate = crate::transit_absorption::transit_input_rate(
            &values.transit_rate,
            &values.transit_shape,
            values.bioavailability.as_ref(),
            amount,
            elapsed,
        )?;
        total = total.add(&rate);
    }
    Ok(total)
}

/// The decision tangent of the transit input-rate forcing (issue #66) at absolute time `t`, one
/// entry per decision coordinate: for history entry `j` with amount `A_j` and start `tau_j`,
/// `r_j(t) = A_j F g(t - tau_j)` with `g` the Erlang density of shape `n` and rate `ktr`, so
/// `d r_j / d delta = (dA_j / A_j) r_j - (d tau_j) rho_j`, `rho_j = r_j ((n - 1)/e - ktr)` at
/// `e = t - tau_j`. `tangents[j]` is `(d A_j / d delta, d tau_j / d delta)`. The parameters' own
/// derivative columns are not part of this block: a decision is independent of the model.
fn transit_tangent_forcing(
    values: &GenericOdeTransitValues<ForwardValue>,
    history: &[(f64, f64)],
    tangents: &[(Vec<f64>, Vec<f64>)],
    dt_cutoff: f64,
    t: f64,
    dimension: usize,
) -> Result<Vec<f64>> {
    let mut out = vec![0.0; dimension];
    let (ktr, shape) = (values.transit_rate.value, values.transit_shape.value);
    for (&(t_dose, amount), (d_amount, d_time)) in history.iter().zip(tangents) {
        let elapsed = t - t_dose;
        if elapsed <= 1e-15 || elapsed > dt_cutoff || amount == 0.0 {
            continue;
        }
        let rate = crate::transit_absorption::transit_input_rate(
            &values.transit_rate,
            &values.transit_shape,
            values.bioavailability.as_ref(),
            amount,
            elapsed,
        )?
        .value;
        let slope = rate * ((shape - 1.0) / elapsed - ktr);
        for (column, total) in out.iter_mut().enumerate() {
            *total += d_amount[column] / amount * rate - d_time[column] * slope;
        }
    }
    Ok(out)
}

/// The dose-history pruning cutoff for `Transit` dosing (issue #93), resolved once per segment
/// from plain-`f64` parameter values — a pure numerical bound on the *active history list*, no
/// sensitivity needed (see `transit_absorption::generic_ode_transit_dose_pruning_cutoff`'s own
/// doc). `f64::INFINITY` (no pruning; harmless, since a `Direct`-dosed component never builds a
/// history to prune) for `Direct` dosing.
fn generic_ode_transit_dt_cutoff(
    ode: &CompiledOdeComponent,
    plan: &ExecutableModelPlan,
    fixed_values: &BTreeMap<SemanticId, f64>,
    random_values: &BTreeMap<SemanticId, f64>,
) -> Result<f64> {
    if !matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. }) {
        return Ok(f64::INFINITY);
    }
    let fixed0: BTreeMap<SemanticId, ForwardValue> = fixed_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let random0: BTreeMap<SemanticId, ForwardValue> = random_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let values = plan.generic_ode_transit_values_forward(&fixed0, &random0)?;
    Ok(
        crate::transit_absorption::generic_ode_transit_dose_pruning_cutoff(
            values.transit_rate.value,
            values.transit_shape.value,
        ),
    )
}

/// `GenericOdeSolverMethod::Rodas4Jet` (issue #145) is wired in at `first_order`/`second_order`/
/// `higher_order`. Not at `value_only`: there is no dual/jet content to propagate at that order
/// (the physical state carries no derivative information at all), so the existing widened-`f64`
/// `Rodas4` path already *is* the degenerate physical-state-width case there (`chunk_len == 1`) —
/// a `Rodas4Jet` arm would be a no-op alias, not a second implementation, so this is a permanent
/// scope boundary, not a deferral. Also not at the directional/matrix-free variants (issue #128)
/// this phase. Selecting `Rodas4Jet` at an unwired order is a validation error, not a silent
/// fallback to `Rodas4`.
fn rodas4_jet_unimplemented_order() -> MantraError {
    MantraError::Unsupported(
        "GenericOdeSolverMethod::Rodas4Jet is implemented only at first_order/second_order/\
         higher_order; select Rodas4 or another method for this derivative order"
            .into(),
    )
}

/// What one `generic_ode` integrator solve runs under beyond its method: the policy's tolerances
/// (which it dereferences to) and whether the declared affine split is in force (issue #437,
/// `GenericOdeBackendChoice::AffineSplit`), which the explicit jet steppers alone run.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Integration {
    pub(crate) tolerances: GenericOdeTolerances,
    pub(crate) affine_split: bool,
}

impl std::ops::Deref for Integration {
    type Target = GenericOdeTolerances;

    fn deref(&self) -> &GenericOdeTolerances {
        &self.tolerances
    }
}

impl Integration {
    /// `solver`'s, refused by name where it declares the affine split with a stepper at some
    /// order that does not run it: the split is one law at every order, so every order's method
    /// is an explicit jet stepper.
    pub(crate) fn of(solver: &GenericOdeSolverPolicy) -> Result<Self> {
        let affine_split = solver.backend == mantra_model::GenericOdeBackendChoice::AffineSplit;
        if affine_split {
            for (order, method) in [
                ("value_only", solver.value_only),
                ("first_order", solver.first_order),
                ("second_order", solver.second_order),
                ("higher_order", solver.higher_order),
            ] {
                if crate::tsit45_jet::ExplicitPair::of(method).is_none() {
                    return Err(MantraError::Unsupported(format!(
                        "the affine_split backend (`--generic-ode-backend affine_split`) runs on \
the explicit jet steppers alone, and {order} selects {:?}; select tsit45_jet or vern7_jet at every \
order (`--generic-ode-solver-value-only`, `-first-order`, `-second-order`, `-higher-order`)",
                        method
                    )));
                }
            }
        }
        Ok(Self {
            tolerances: solver.tolerances,
            affine_split,
        })
    }
}

/// `GenericOdeSolverMethod::Tsit45Jet` (issue #434) runs at `value_only`, `first_order`,
/// `second_order` and `higher_order`. The directional (matrix-free, issue #128) solves carry a
/// decision's tangent of an infusion's rate and of a transit history, which the jet right-hand
/// side does not take: they refuse it by name and fall back to nothing.
fn tsit45_jet_directional_unsupported(method: GenericOdeSolverMethod) -> MantraError {
    let name = crate::tsit45_jet::ExplicitPair::of(method)
        .map_or("GenericOdeSolverMethod::Tsit45Jet", |pair| {
            pair.method_name()
        });
    MantraError::Unsupported(format!(
        "{name} does not run the directional (matrix-free) solves; select bdf, esdirk34, tsit45 \
         or rodas4 for --generic-ode-solver-first-order on this path"
    ))
}

/// The absolute time a segment's right-hand-side closures add to the solver's own time: diffsol
/// integrates each segment from 0, so its closures add the segment's start; the Rosenbrock
/// steppers integrate on the absolute event-time axis, so theirs add nothing (issue #303). A
/// closure that reads time (the event time, a smooth covariate, a transit input) then reads the
/// same absolute time whichever stepper calls it.
fn closure_time_base(method: GenericOdeSolverMethod, segment_start: f64) -> f64 {
    match method {
        GenericOdeSolverMethod::Rodas4
        | GenericOdeSolverMethod::Rodas4Jet
        | GenericOdeSolverMethod::Tsit45Jet
        | GenericOdeSolverMethod::Vern7Jet => 0.0,
        _ => segment_start,
    }
}

/// Whether a segment's right-hand side reads time (issue #303): the event time or a smooth
/// covariate (both in `smooth`), or a transit input. A Rosenbrock stepper then evaluates each
/// stage at its own time with the `f_t` term.
fn rhs_reads_time(
    ode: &CompiledOdeComponent,
    smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
) -> bool {
    !smooth.is_empty() || matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. })
}

/// One diffsol solve advancing `state` by `target - state.time`, always computing first-order
/// forward sensitivities (dimension is always `fixed_parameter_ids.len() + eta_ids.len() >= 2`,
/// since `compile()` requires at least one structural fixed parameter and a non-empty
/// random-effect block — there is no zero-dimension "value only" diffsol path; `simulate_subject`
/// simply discards the derivatives it doesn't need). Every dosing/infusion boundary is applied
/// by the caller (`simulate_subject_ode_forward`) outside this function, exactly like the spike's
/// proven per-segment pattern (`validation/solver-spike/README.md`): diffsol only ever integrates
/// one smooth segment at a time, seeded from an already-known `(y0, dy0/dp)`.
#[allow(clippy::too_many_arguments)]
fn solve_ode_segment(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeState,
    target: f64,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    coordinate_of: &BTreeMap<SemanticId, usize>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
    smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
) -> Result<OdeState> {
    let reads_time = rhs_reads_time(ode, smooth);
    if method == GenericOdeSolverMethod::Auto {
        return solve_with_auto_fallback(method, |m| {
            solve_ode_segment(
                ode,
                plan,
                state,
                target,
                fixed,
                random,
                coordinate_of,
                m,
                tolerances,
                smooth,
            )
        });
    }
    let dt = target - state.time;
    if dt < 0.0 {
        return Err(MantraError::Validation(
            "events are not time ordered".into(),
        ));
    }
    if dt == 0.0 {
        return Ok(state.clone());
    }

    let n = ode.compartments.len();
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());

    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    for compartment in &state.compartments {
        if !compartment.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite state passed to the generic_ode solver".into(),
            ));
        }
    }

    let transit_index = transit_target_index(ode);

    let y0: Vec<f64> = state.compartments.iter().map(|c| c.value).collect();
    let dy0_dp: Vec<Vec<f64>> = (0..dimension)
        .map(|k| {
            state
                .compartments
                .iter()
                .map(|c| c.derivatives[k])
                .collect()
        })
        .collect();

    let compartment_ids = ode.compartments.clone();
    // Data slots (no coordinate) that carry derivatives keep them (issue #303, Stage 5).
    let data_tangents: BTreeMap<SemanticId, Vec<f64>> = fixed
        .iter()
        .filter(|(id, value)| {
            !coordinate_of.contains_key(*id) && value.derivatives.iter().any(|d| *d != 0.0)
        })
        .map(|(id, value)| (id.clone(), value.derivatives.clone()))
        .collect();
    let sens_data_tangents = data_tangents.clone();
    let fixed_values: BTreeMap<SemanticId, f64> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let random_values: BTreeMap<SemanticId, f64> = random
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    // Per-parameter `dp/dtheta` chain-rule factor for whichever chart each fixed effect's
    // declared `ParameterDomain` actually uses (identity for `Real`, `p` for `Positive`,
    // `2 sqrt(p)` for `Nonnegative`, a logistic factor for `Bounded`) — see
    // `ParameterDomain::coordinate_derivatives`.
    // `seed_fixed_and_random` already looks this up the same way when seeding the plain
    // (non-diffsol-native) sensitivity paths; the `sens` closure below needs its own copy because
    // it only captures raw `f64` values, not `ForwardValue`s.
    let fixed_chart_derivative: BTreeMap<SemanticId, f64> = plan
        .model
        .parameters
        .iter()
        .map(|parameter| {
            (
                parameter.id.clone(),
                parameter.domain.coordinate_derivatives(parameter.value).0,
            )
        })
        .collect();
    let infusion_rates = state.infusion_rates.clone();
    let transit_history = state.transit_history.clone();
    let dt_cutoff = generic_ode_transit_dt_cutoff(ode, plan, &fixed_values, &random_values)?;
    // Absolute time in the closures below is `segment_start + t` (`closure_time_base`).
    let segment_start = closure_time_base(method, state.time);

    let rhs_plan = plan.clone();
    let rhs_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: `fixed_map`/`random_map` depend only on
    // `fixed_values`/`random_values` (captured, unchanged across calls), never on this closure's
    // own `x`/`y` arguments, so building them once here — instead of on every single RHS
    // evaluation diffsol performs (many per step, many steps per solve) — is a pure
    // allocation-count reduction with no effect on the value computed.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    // Issue #93: resolved once here, alongside `fixed_map`/`random_map` themselves (`None` for
    // `Direct` dosing — `sum_transit_forcing` then contributes zero unconditionally).
    let rhs_transit_values =
        resolve_generic_ode_transit_values(ode, plan, &fixed_map, &random_map)?;
    let rhs_transit_history = transit_history.clone();
    let rhs_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let rhs_state = RefCell::new(state_leaf_template(&rhs_compartments, 0));
    let rhs_smooth = smooth.clone();
    let rhs_infusion_rates = infusion_rates.clone();
    // Issue #411: the same leaves as slices, written in place per call.
    let rhs_leaves = RefCell::new(IndexedLeaves::new(
        plan,
        &compartment_ids,
        &fixed_values,
        &random_values,
        smooth,
        0,
    ));
    let rhs = move |x: &V, _p: &V, t: f64, y: &mut V| {
        let forcing_at = |time: f64| {
            sum_transit_forcing(
                &rhs_transit_values,
                0,
                &rhs_transit_history,
                dt_cutoff,
                time,
            )
            .map(|value| value.value)
            .unwrap_or(f64::NAN)
        };
        if let Some(leaves) = rhs_leaves.borrow_mut().as_mut() {
            leaves.set_point(x, None, segment_start + t);
            let ok = leaves.forward(&rhs_plan, x, None, n);
            let forcing = forcing_at(segment_start + t);
            for i in 0..n {
                let base = if ok {
                    rhs_plan
                        .ode_tape_compartment(&leaves.scratch, i)
                        .map(|value| value.value)
                        .unwrap_or(f64::NAN)
                } else {
                    f64::NAN
                };
                y[i] = base
                    + (rhs_infusion_rates[i]
                        + if Some(i) == transit_index {
                            forcing
                        } else {
                            0.0
                        });
            }
            return;
        }
        let mut state_map = rhs_state.borrow_mut();
        for (i, id) in rhs_compartments.iter().enumerate() {
            set_state_leaf(&mut state_map, id, x[i], None);
        }
        // A domain violation (e.g. log of a negative value) mid-step is expected during an
        // implicit solver's exploratory Newton iterations; propagate it as NaN so diffsol's own
        // step-size controller can reject and retry, rather than treating every transient domain
        // excursion as a hard failure (diffsol's own solve still fails with a typed
        // `DiffsolError` if the stepper cannot recover — see the caller's error mapping). Issue
        // #136 round 2: `ode_tape_forward` evaluates every compartment in one pass; on `Err` the
        // tape may have only partially overwritten `scratch` (later slots could hold a stale
        // value from a previous call), so every compartment must fall back to NaN together, not
        // just the one that actually failed — this is a superset of the old per-compartment NaN
        // set, never a subset, so it cannot make diffsol accept a step it previously rejected.
        let mut scratch = rhs_scratch.borrow_mut();
        // Issue #60, Stage 3: a `Smooth`-imputed covariate is a genuine function of `t` (diffsol's
        // own internal integration time, not just the segment's endpoints), unlike every other
        // entry in `fixed_map` (constant for the whole segment) — see `smooth_covariate_fixed_map`.
        let ok = if rhs_smooth.is_empty() {
            tape_forward(&rhs_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok()
        } else {
            let fixed_map =
                smooth_covariate_fixed_map(&fixed_map, &rhs_smooth, segment_start + t, 0);
            tape_forward(&rhs_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok()
        };
        let forcing = forcing_at(segment_start + t);
        for i in 0..n {
            let base = if ok {
                rhs_plan
                    .ode_tape_compartment(&scratch, i)
                    .map(|value| value.value)
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
            y[i] = base
                + (rhs_infusion_rates[i]
                    + if Some(i) == transit_index {
                        forcing
                    } else {
                        0.0
                    });
        }
    };

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`v`, so build once (see the
    // identical optimization on the `rhs` closure above).
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
        .collect();
    let jac_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let jac_state = RefCell::new(state_leaf_template(&jac_compartments, 1));
    // Issue #256, gate D stages 3 and 4: one tape pass of width `n + dimension` per state gives the Jacobian (for the `jac`
    // closure) and the sensitivity matrix (for the `sens` closure) instead of one width-1 pass per call.
    let sens_columns = (smooth.is_empty()
        && !matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. }))
    .then(|| {
        Rc::new(FirstOrderSensColumns::new(
            plan,
            &compartment_ids,
            &fixed_values,
            &random_values,
            coordinate_of,
            &fixed_chart_derivative,
            &data_tangents,
            dimension,
            true,
        ))
    });
    let jac_columns = sens_columns.clone();
    let jac_smooth = smooth.clone();
    let jac_leaves = RefCell::new(IndexedLeaves::new(
        plan,
        &compartment_ids,
        &fixed_values,
        &random_values,
        smooth,
        1,
    ));
    let jac = move |x: &V, _p: &V, t: f64, v: &V, y: &mut V| {
        if let Some(columns) = &jac_columns {
            if columns.try_jvp(x, v, y) {
                return;
            }
        }
        if let Some(leaves) = jac_leaves.borrow_mut().as_mut() {
            leaves.set_point(x, Some(v), segment_start + t);
            let ok = leaves.forward(&jac_plan, x, Some(v), n);
            for i in 0..n {
                y[i] = if ok {
                    jac_plan
                        .ode_tape_compartment(&leaves.scratch, i)
                        .map(|value| value.derivatives[0])
                        .unwrap_or(f64::NAN)
                } else {
                    f64::NAN
                };
            }
            return;
        }
        let mut state_map = jac_state.borrow_mut();
        for (i, id) in jac_compartments.iter().enumerate() {
            set_state_leaf(&mut state_map, id, x[i], Some(v[i]));
        }
        let mut scratch = jac_scratch.borrow_mut();
        let ok = if jac_smooth.is_empty() {
            tape_forward(&jac_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok()
        } else {
            let fixed_map =
                smooth_covariate_fixed_map(&fixed_map, &jac_smooth, segment_start + t, 1);
            tape_forward(&jac_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok()
        };
        for i in 0..n {
            y[i] = if ok {
                jac_plan
                    .ode_tape_compartment(&scratch, i)
                    .map(|value| value.derivatives[0])
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
        }
    };

    let sens_plan = plan.clone();
    let sens_compartments = compartment_ids.clone();
    let sens_fixed = fixed_values.clone();
    let sens_random = random_values.clone();
    let sens_coordinate_of = coordinate_of.clone();
    let sens_chart_derivative = fixed_chart_derivative.clone();
    let sens_smooth = smooth.clone();
    // Issue #136 round 2, increment 3: each id's `value` field is invariant for the whole
    // segment-solve (captured `sens_fixed`/`sens_random`); only the single tangent scalar in
    // `derivatives[0]` genuinely varies with `v` each call. Build the template map once with the
    // correct keys/values and mutate only that one scalar per call instead of `.collect()`-ing a
    // fresh `BTreeMap` (with fresh `Vec` derivative allocations) every RHS/Jacobian evaluation.
    // Issue #60, Stage 3: a `Smooth`-imputed covariate id's `.value` is *not* invariant across the
    // segment (unlike every other entry) — the per-call loop below additionally overwrites it from
    // `sens_smooth`'s interpolator at the current `t`, alongside the tangent it already mutates.
    let sens_fixed_template: RefCell<BTreeMap<SemanticId, ForwardValue>> = RefCell::new(
        sens_fixed
            .iter()
            .map(|(id, value)| {
                (
                    id.clone(),
                    ForwardValue {
                        value: *value,
                        derivatives: vec![0.0],
                    },
                )
            })
            .collect(),
    );
    let sens_random_template: RefCell<BTreeMap<SemanticId, ForwardValue>> = RefCell::new(
        sens_random
            .iter()
            .map(|(id, value)| {
                (
                    id.clone(),
                    ForwardValue {
                        value: *value,
                        derivatives: vec![0.0],
                    },
                )
            })
            .collect(),
    );
    let sens_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let sens_transit_plan = plan.clone();
    let sens_transit_history = transit_history.clone();
    // Issue #411: the same leaves as slices, seeded in place per call. A transit forcing resolves its parameters from the maps
    // on every call, so that dosing keeps them.
    let sens_leaves = RefCell::new(
        (!matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. }))
            .then(|| {
                IndexedLeaves::new(
                    plan,
                    &compartment_ids,
                    &fixed_values,
                    &random_values,
                    smooth,
                    1,
                )?
                .with_seeds(
                    plan,
                    coordinate_of,
                    &fixed_chart_derivative,
                    &data_tangents,
                )
            })
            .flatten(),
    );
    let sens = move |x: &V, _p: &V, t: f64, v: &V, y: &mut V| {
        telemetry::record_native_sens_closure_call();
        if let Some(columns) = &sens_columns {
            if columns.try_column(x, v, y) {
                return;
            }
        }
        if let Some(leaves) = sens_leaves.borrow_mut().as_mut() {
            leaves.set_point(x, None, segment_start + t);
            leaves.seed(v);
            let ok = leaves.forward(&sens_plan, x, None, n);
            // The map path adds a zero forcing outside transit dosing, which turns a `-0.0` into `+0.0`.
            let no_forcing = 0.0;
            for i in 0..n {
                y[i] = if ok {
                    sens_plan
                        .ode_tape_compartment(&leaves.scratch, i)
                        .map(|value| value.derivatives[0])
                        .unwrap_or(f64::NAN)
                } else {
                    f64::NAN
                } + no_forcing;
            }
            return;
        }
        let state_map: BTreeMap<SemanticId, ForwardValue> = sens_compartments
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), ForwardValue::constant(x[i], 1)))
            .collect();
        // Each fixed effect's optimization coordinate is a chart over its declared
        // `ParameterDomain` (`Real` -> identity, `Positive` -> log, `Nonnegative` -> square,
        // `Bounded` -> logit, `GreaterThan` -> shifted log); `fixed_chart_derivative` carries that chart's `dp/dtheta` (see
        // `ParameterDomain::coordinate_derivatives`, and `seed_fixed_and_random`, which seeds the
        // non-diffsol-native sensitivity paths the same way). A unit step `v[idx]` along the
        // optimization-coordinate direction therefore seeds a tangent of `v[idx] * dp/dtheta` on
        // the *natural*-scale `Fixed{id}` this component's derivative expressions actually
        // evaluate. Random effects have no such chart — `eta` coordinates are the natural
        // `RandomEffect{id}` value directly, so their seed is the identity `v[idx]`.
        {
            let mut fixed_map = sens_fixed_template.borrow_mut();
            for (id, entry) in fixed_map.iter_mut() {
                entry.derivatives[0] = match sens_coordinate_of.get(id) {
                    Some(&idx) => v[idx] * sens_chart_derivative.get(id).copied().unwrap_or(1.0),
                    None => sens_data_tangents.get(id).map_or(0.0, |tangent| {
                        tangent.iter().enumerate().map(|(k, t)| t * v[k]).sum()
                    }),
                };
                if let Some(interpolator) = sens_smooth.get(id) {
                    entry.value = interpolator.value_at(segment_start + t);
                }
            }
            // A `Smooth`-imputed covariate is never a declared model parameter (see
            // `ScientificModel::covariates`), so it is never a key of `sens_fixed_template`
            // (built from `fixed_values`, itself seeded only from `model.model.parameters`) — the
            // loop above, which only mutates *existing* entries, silently never seeds it. Unlike
            // the `rhs`/`jac` closures (which rebuild their whole `fixed_map` afresh every call via
            // `smooth_covariate_fixed_map`, so a missing key is simply inserted), this closure
            // mutates a cached template in place, so a covariate absent at construction stayed
            // absent forever: `ode_tape_forward` then failed to resolve `Fixed{id}` on every call,
            // regardless of `eta` (issue #217 — this is why every subject failed identically,
            // including ones with an eta far from any actual instability). It plays no role in
            // this closure's own optimization-coordinate tangent (only `theta`/`eta` do), so it is
            // seeded with a zero tangent, exactly like `jac`'s treatment of the same covariate.
            for (id, interpolator) in sens_smooth.iter() {
                fixed_map.insert(
                    id.clone(),
                    ForwardValue {
                        value: interpolator.value_at(segment_start + t),
                        derivatives: vec![0.0],
                    },
                );
            }
        }
        {
            let mut random_map = sens_random_template.borrow_mut();
            for (id, entry) in random_map.iter_mut() {
                entry.derivatives[0] = sens_coordinate_of.get(id).map_or(0.0, |&idx| v[idx]);
            }
        }
        let fixed_map = sens_fixed_template.borrow();
        let random_map = sens_random_template.borrow();
        let mut scratch = sens_scratch.borrow_mut();
        let ok = tape_forward(
            &sens_plan,
            &fixed_map,
            &random_map,
            &state_map,
            &mut scratch,
        )
        .is_ok();
        // Issue #93: `ktr`/`n`/`bioavailability` resolved fresh every call, unlike `rhs`'s
        // once-outside resolution: `fixed_map`/`random_map` here are a mutated-in-place
        // template whose seeded tangent genuinely changes with `v` each call (unlike `rhs`'s
        // constant dimension-0 maps), so the forcing's *parameter* sensitivity must track it.
        // The forcing never depends on state `x`, so this is the only other closure besides
        // `rhs` that needs it â `jac` (state-Jacobian) is correctly unchanged above.
        let forcing =
            resolve_generic_ode_transit_values(ode, &sens_transit_plan, &fixed_map, &random_map)
                .and_then(|values| {
                    sum_transit_forcing(
                        &values,
                        1,
                        &sens_transit_history,
                        dt_cutoff,
                        segment_start + t,
                    )
                })
                .map(|value| value.derivatives[0])
                .unwrap_or(f64::NAN);
        for i in 0..n {
            y[i] = if ok {
                sens_plan
                    .ode_tape_compartment(&scratch, i)
                    .map(|value| value.derivatives[0])
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            } + if Some(i) == transit_index {
                forcing
            } else {
                0.0
            };
        }
    };

    let y0_for_init = y0.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for (i, value) in y0_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };
    let dy0_dp_for_init = dy0_dp.clone();
    let init_sens = move |_p: &V, _t: f64, v: &V, y: &mut V| {
        for i in 0..n {
            y[i] = dy0_dp_for_init
                .iter()
                .enumerate()
                .map(|(k, row)| v[k] * row[i])
                .sum();
        }
    };

    // Mid-range of the tolerance sweep validated in `validation/solver-spike/README.md`
    // (errors around 1e-8-1e-9 against the independent oracle at this tolerance across every
    // fixture shape tested there).
    let rtol = tolerances.rtol;
    let p = vec![0.0; dimension];

    let construction_started = std::time::Instant::now();
    let mut problem = OdeBuilder::<M>::new()
        .p(p)
        .rtol(rtol)
        .atol(tolerances.atol_for_states(&ode.compartments)?)
        .sensitivity_tolerances(
            tolerances.sensitivity_error_control,
            rtol,
            tolerances.atol_for_states(&ode.compartments)?,
        )
        .rhs_sens_implicit(rhs, jac, sens)
        .init_sens(init, init_sens, n)
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;
    generic_ode_solver_options(&mut problem, method, tolerances.step_budget);

    let build_compartments = |y_mat: &M, sens_mats: &[M]| -> Vec<ForwardValue> {
        crate::step_trace::record_output_state(state.time + dt, n, |i| y_mat.get_index(i, 0));
        (0..n)
            .map(|i| {
                let value = y_mat.get_index(i, 0);
                let derivatives: Vec<f64> = (0..dimension)
                    .map(|k| sens_mats[k].get_index(i, 0))
                    .collect();
                ForwardValue { value, derivatives }
            })
            .collect()
    };

    // `n * (1 + dimension)`: diffsol carries the state plus one sensitivity vector per parameter
    // direction internally, so the effective integrated width is not just `n`.
    let compartments = match method {
        GenericOdeSolverMethod::Auto => return Err(auto_method_unsupported()),
        GenericOdeSolverMethod::Bdf => {
            let mut solver = problem.bdf_sens::<LS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            let (y_mat, sens_mats) = recorded(
                drive_generic_ode_sensitivity_run(
                    &mut solver,
                    tolerances.step_budget,
                    &[dt],
                    reads_time,
                ),
                telemetry::SolveOrder::First,
                n * (1 + dimension),
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            require_finite_dense(&y_mat, state.time + dt)?;
            build_compartments(&y_mat, &sens_mats)
        }
        GenericOdeSolverMethod::Esdirk34 => {
            let mut solver = problem.esdirk34_sens::<LS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            let (y_mat, sens_mats) = recorded(
                drive_generic_ode_sensitivity_run(
                    &mut solver,
                    tolerances.step_budget,
                    &[dt],
                    reads_time,
                ),
                telemetry::SolveOrder::First,
                n * (1 + dimension),
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            require_finite_dense(&y_mat, state.time + dt)?;
            build_compartments(&y_mat, &sens_mats)
        }
        GenericOdeSolverMethod::Tsit45 => {
            let mut solver = problem.tsit45_sens().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            let (y_mat, sens_mats) = recorded(
                drive_generic_ode_sensitivity_run(
                    &mut solver,
                    tolerances.step_budget,
                    &[dt],
                    reads_time,
                ),
                telemetry::SolveOrder::First,
                n * (1 + dimension),
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            require_finite_dense(&y_mat, state.time + dt)?;
            build_compartments(&y_mat, &sens_mats)
        }
        GenericOdeSolverMethod::Rodas4
            if matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. }) =>
        {
            // Issue #93: `rhs_aug` below (like this arm's existing smooth-covariate gap) treats
            // the augmented RHS as autonomous in `t` — it never threads diffsol's own integration
            // time through at all, unlike `rhs`/`sens` above. Transit forcing is genuinely
            // time-varying, so silently omitting it here would be a silent wrong answer rather
            // than an explicit capability boundary; select `Bdf`, `Esdirk34`, or `Tsit45` instead.
            return Err(MantraError::Unsupported(
                "GenericOdeSolverMethod::Rodas4 does not support transit dosing (issue #93): its \
augmented-state RHS does not thread integration time through, so the time-varying transit \
forcing cannot be evaluated; select Bdf, Esdirk34, or Tsit45 instead"
                    .into(),
            ));
        }
        GenericOdeSolverMethod::Rodas4 => {
            // No diffsol `OdeSolverMethod`/`_sens` support to hand this method (issue #137 phase
            // 4's mandatory investigation, `rodas4.rs`'s module doc) — so unlike the `Bdf`/
            // `Esdirk34`/`Tsit45` arms above, Rodas4 cannot reuse `problem` (built via
            // `rhs_sens_implicit` for diffsol's own sensitivity augmentation). It builds its own
            // plain augmented state instead, mantra-packed exactly like
            // `solve_ode_segment_second_order`'s own state one order lower (`pack_first_order`) —
            // `problem` above goes unused on this arm, a real but bounded inefficiency (one wasted
            // `OdeBuilder` construction) accepted for this research spike rather than restructuring
            // every method's problem construction to be conditional on `method`.
            let chunk_len = first_order_chunk_len(dimension);
            let augmented_len = augmented_first_order_len(n, dimension);
            let y0_packed: Vec<f64> = state
                .compartments
                .iter()
                .flat_map(pack_first_order)
                .collect();

            let aug_plan = plan.clone();
            let aug_compartments = compartment_ids.clone();
            let aug_fixed = fixed.clone();
            let aug_random = random.clone();
            let rhs_aug_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
            let rhs_infusion_rates = infusion_rates.clone();
            // The stepper hands this closure absolute time (issue #303): the event time and any
            // smooth covariate are read there, as every other method's closures read them.
            let aug_smooth = smooth.clone();
            let rhs_aug = move |x: &V, _p: &V, t: f64, y: &mut V| {
                let state_map: BTreeMap<SemanticId, ForwardValue> = aug_compartments
                    .iter()
                    .enumerate()
                    .map(|(i, id)| {
                        let base = i * chunk_len;
                        (
                            id.clone(),
                            ForwardValue {
                                value: x[base],
                                derivatives: (0..dimension).map(|k| x[base + 1 + k]).collect(),
                            },
                        )
                    })
                    .collect();
                let mut scratch = rhs_aug_scratch.borrow_mut();
                let ok = if aug_smooth.is_empty() {
                    tape_forward(&aug_plan, &aug_fixed, &aug_random, &state_map, &mut scratch)
                        .is_ok()
                } else {
                    let fixed_at =
                        smooth_covariate_fixed_map(&aug_fixed, &aug_smooth, t, dimension);
                    tape_forward(&aug_plan, &fixed_at, &aug_random, &state_map, &mut scratch)
                        .is_ok()
                };
                for i in 0..n {
                    let base = i * chunk_len;
                    let result = if ok {
                        aug_plan.ode_tape_compartment(&scratch, i).ok().cloned()
                    } else {
                        None
                    }
                    .unwrap_or(ForwardValue {
                        value: f64::NAN,
                        derivatives: vec![f64::NAN; dimension],
                    });
                    y[base] = result.value + rhs_infusion_rates[i];
                    for k in 0..dimension {
                        y[base + 1 + k] = result.derivatives[k];
                    }
                }
            };
            // Never actually called: `rodas4_stages` always uses `build_fd_jacobian`'s forward-
            // differenced Jacobian at this (augmented) derivative order, not `rhs_op.jacobian()`
            // (see that function's doc comment) — this identity JVP only satisfies
            // `rhs_implicit`'s type signature and gives diffsol's own sparsity auto-detection a
            // well-defined (if unused) answer during `.build()`.
            let jac_aug = move |_x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
                for i in 0..augmented_len {
                    y[i] = v[i];
                }
            };
            let y0_packed_for_init = y0_packed.clone();
            let init_aug = move |_p: &V, _t: f64, y: &mut V| {
                for (i, value) in y0_packed_for_init.iter().enumerate() {
                    y[i] = *value;
                }
            };
            let aug_problem = OdeBuilder::<M>::new()
                .rtol(rtol)
                .atol(tolerances.atol_for_packed_states(&ode.compartments, chunk_len, 1.0)?)
                .rhs_implicit(rhs_aug, jac_aug)
                .init(init_aug, augmented_len)
                .build()
                .map_err(|e| {
                    MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
                })?;
            let rhs_op = aug_problem.eqn().rhs();
            let ctx = *rhs_op.context();
            let mut y0_v = V::zeros(augmented_len, ctx);
            for (i, value) in y0_packed.iter().enumerate() {
                y0_v.set_index(i, *value);
            }
            let results = crate::rodas4::drive_rodas4_run::<_, LS>(
                &rhs_op,
                augmented_len,
                y0_v,
                state.time,
                &[target],
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                chunk_len,
                n,
                telemetry::SolveOrder::First,
                rhs_reads_time(ode, smooth),
                tolerances.step_budget,
            )?;
            (0..n)
                .map(|i| {
                    let base = i * chunk_len;
                    let chunk: Vec<f64> = (0..chunk_len)
                        .map(|k| results[0].get_index(base + k))
                        .collect();
                    unpack_first_order(&chunk, dimension)
                })
                .collect()
        }
        GenericOdeSolverMethod::Rodas4Jet => {
            let results = crate::rodas4_jet::drive_rodas4_jet_run(
                plan,
                &compartment_ids,
                fixed,
                random,
                smooth,
                &infusion_rates,
                state.compartments.clone(),
                state.time,
                &[target],
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                telemetry::SolveOrder::First,
                tolerances.step_budget,
            )?;
            results
                .into_iter()
                .next()
                .expect("single target produces one result")
        }
        GenericOdeSolverMethod::Tsit45Jet | GenericOdeSolverMethod::Vern7Jet => {
            crate::tsit45_jet::drive_first_order(
                crate::tsit45_jet::ExplicitPair::of(method).expect("an explicit jet method"),
                tolerances.affine_split,
                plan,
                &compartment_ids,
                fixed,
                random,
                smooth,
                &infusion_rates,
                state.compartments.clone(),
                state.time,
                &[target],
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                telemetry::SolveOrder::First,
                tolerances.step_budget,
                None,
            )?
            .into_iter()
            .next()
            .expect("single target produces one result")
        }
    };

    Ok(OdeState {
        compartments,
        infusion_rates: infusion_rates.clone(),
        transit_history: transit_history.clone(),
        time: target,
    })
}

/// Batches every consecutive no-discontinuity target (`targets`, sorted ascending, all `>=
/// state.time`) into ONE `bdf_sens` integration instead of one independent `solve_ode_segment`
/// call per target — the first-order sibling of `solve_ode_run_higher_order` (issue #124; that
/// function's doc comment has the full batching rationale and the step-count evidence from issue
/// #112). Unlike the higher-order and second-order run-batched solves, this needs no hand-rolled
/// step/interpolate loop: diffsol's own `SensitivitiesOdeSolverMethod::solve_dense_sensitivities`
/// (`solve_ode_segment` already calls it, just with a single-element `t_eval`) accepts a
/// multi-element, non-decreasing `t_eval` slice and does that loop internally. Every closure and
/// problem-building step below is identical to `solve_ode_segment`'s; only the solve call and the
/// unpacking of its now-multi-column result differ.
#[allow(clippy::too_many_arguments)]
fn solve_ode_run(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeState,
    targets: &[f64],
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    coordinate_of: &BTreeMap<SemanticId, usize>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
) -> Result<Vec<OdeState>> {
    if method == GenericOdeSolverMethod::Auto {
        return solve_with_auto_fallback(method, |m| {
            solve_ode_run(
                ode,
                plan,
                state,
                targets,
                fixed,
                random,
                coordinate_of,
                m,
                tolerances,
            )
        });
    }
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    for &t in targets {
        if t < state.time {
            return Err(MantraError::Validation(
                "events are not time ordered".into(),
            ));
        }
    }
    let base_time = state.time;
    let last_dt = targets.last().copied().unwrap_or(base_time) - base_time;
    if last_dt == 0.0 {
        // every target coincides with the current time; nothing to integrate.
        return Ok(targets.iter().map(|_| state.clone()).collect());
    }

    let n = ode.compartments.len();
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());

    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    for compartment in &state.compartments {
        if !compartment.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite state passed to the generic_ode solver".into(),
            ));
        }
    }

    require_no_transit(ode)?;

    let y0: Vec<f64> = state.compartments.iter().map(|c| c.value).collect();
    let dy0_dp: Vec<Vec<f64>> = (0..dimension)
        .map(|k| {
            state
                .compartments
                .iter()
                .map(|c| c.derivatives[k])
                .collect()
        })
        .collect();

    let compartment_ids = ode.compartments.clone();
    // Data slots (no coordinate) that carry derivatives keep them (issue #303, Stage 5).
    let data_tangents: BTreeMap<SemanticId, Vec<f64>> = fixed
        .iter()
        .filter(|(id, value)| {
            !coordinate_of.contains_key(*id) && value.derivatives.iter().any(|d| *d != 0.0)
        })
        .map(|(id, value)| (id.clone(), value.derivatives.clone()))
        .collect();
    let sens_data_tangents = data_tangents.clone();
    let fixed_values: BTreeMap<SemanticId, f64> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let random_values: BTreeMap<SemanticId, f64> = random
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let fixed_chart_derivative: BTreeMap<SemanticId, f64> = plan
        .model
        .parameters
        .iter()
        .map(|parameter| {
            (
                parameter.id.clone(),
                parameter.domain.coordinate_derivatives(parameter.value).0,
            )
        })
        .collect();
    let infusion_rates = state.infusion_rates.clone();
    let transit_history = state.transit_history.clone();

    let rhs_plan = plan.clone();
    let rhs_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: `fixed_map`/`random_map` depend only on
    // `fixed_values`/`random_values` (captured, unchanged across calls), never on this closure's
    // own `x`/`y` arguments, so building them once here — instead of on every single RHS
    // evaluation diffsol performs (many per step, many steps per solve) — is a pure
    // allocation-count reduction with no effect on the value computed.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let rhs_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let rhs_state = RefCell::new(state_leaf_template(&rhs_compartments, 0));
    let rhs_infusion_rates = infusion_rates.clone();
    // The same leaves as slices, written in place per call, as `solve_ode_segment` holds them
    // (issue #411): the tape reads the same value from a slice as from a map. A run reads no
    // leaf that moves with time.
    let rhs_leaves = RefCell::new(IndexedLeaves::new(
        plan,
        &compartment_ids,
        &fixed_values,
        &random_values,
        &BTreeMap::new(),
        0,
    ));
    let rhs = move |x: &V, _p: &V, t: f64, y: &mut V| {
        let mut leaves = rhs_leaves.borrow_mut();
        let mut state_map = rhs_state.borrow_mut();
        let mut scratch = rhs_scratch.borrow_mut();
        let (ok, scratch) = if let Some(leaves) = leaves.as_mut() {
            leaves.set_point(x, None, t);
            (leaves.forward(&rhs_plan, x, None, n), &leaves.scratch)
        } else {
            for (i, id) in rhs_compartments.iter().enumerate() {
                set_state_leaf(&mut state_map, id, x[i], None);
            }
            let ok =
                tape_forward(&rhs_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok();
            (ok, &*scratch)
        };
        for i in 0..n {
            let base = if ok {
                rhs_plan
                    .ode_tape_compartment(scratch, i)
                    .map(|value| value.value)
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
            y[i] = base + rhs_infusion_rates[i];
        }
    };

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`v`, so build once (see the
    // identical optimization on the `rhs` closure above).
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
        .collect();
    let jac_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    // Issue #256, gate D stages 3 and 4: one tape pass of width `n + dimension` per state gives the Jacobian (for the `jac`
    // closure) and the sensitivity matrix (for the `sens` closure) instead of one width-1 pass per call.
    let sens_columns = Rc::new(FirstOrderSensColumns::new(
        plan,
        &compartment_ids,
        &fixed_values,
        &random_values,
        coordinate_of,
        &fixed_chart_derivative,
        &data_tangents,
        dimension,
        false,
    ));
    let jac_columns = sens_columns.clone();
    let jac_state = RefCell::new(state_leaf_template(&jac_compartments, 1));
    let jac_leaves = RefCell::new(IndexedLeaves::new(
        plan,
        &compartment_ids,
        &fixed_values,
        &random_values,
        &BTreeMap::new(),
        1,
    ));
    let jac = move |x: &V, _p: &V, t: f64, v: &V, y: &mut V| {
        if jac_columns.try_jvp(x, v, y) {
            return;
        }
        let mut leaves = jac_leaves.borrow_mut();
        let mut state_map = jac_state.borrow_mut();
        let mut scratch = jac_scratch.borrow_mut();
        let (ok, scratch) = if let Some(leaves) = leaves.as_mut() {
            leaves.set_point(x, Some(v), t);
            (leaves.forward(&jac_plan, x, Some(v), n), &leaves.scratch)
        } else {
            for (i, id) in jac_compartments.iter().enumerate() {
                set_state_leaf(&mut state_map, id, x[i], Some(v[i]));
            }
            let ok =
                tape_forward(&jac_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok();
            (ok, &*scratch)
        };
        for i in 0..n {
            y[i] = if ok {
                jac_plan
                    .ode_tape_compartment(scratch, i)
                    .map(|value| value.derivatives[0])
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
        }
    };

    let sens_plan = plan.clone();
    let sens_compartments = compartment_ids.clone();
    let sens_fixed = fixed_values.clone();
    let sens_random = random_values.clone();
    let sens_coordinate_of = coordinate_of.clone();
    let sens_chart_derivative = fixed_chart_derivative.clone();
    // Issue #136 round 2, increment 3: each id's `value` field is invariant for the whole
    // segment-solve (captured `sens_fixed`/`sens_random`); only the single tangent scalar in
    // `derivatives[0]` genuinely varies with `v` each call. Build the template map once with the
    // correct keys/values and mutate only that one scalar per call instead of `.collect()`-ing a
    // fresh `BTreeMap` (with fresh `Vec` derivative allocations) every RHS/Jacobian evaluation.
    let sens_fixed_template: RefCell<BTreeMap<SemanticId, ForwardValue>> = RefCell::new(
        sens_fixed
            .iter()
            .map(|(id, value)| {
                (
                    id.clone(),
                    ForwardValue {
                        value: *value,
                        derivatives: vec![0.0],
                    },
                )
            })
            .collect(),
    );
    let sens_random_template: RefCell<BTreeMap<SemanticId, ForwardValue>> = RefCell::new(
        sens_random
            .iter()
            .map(|(id, value)| {
                (
                    id.clone(),
                    ForwardValue {
                        value: *value,
                        derivatives: vec![0.0],
                    },
                )
            })
            .collect(),
    );
    let sens_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let sens = move |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        telemetry::record_native_sens_closure_call();
        if sens_columns.try_column(x, v, y) {
            return;
        }
        let state_map: BTreeMap<SemanticId, ForwardValue> = sens_compartments
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), ForwardValue::constant(x[i], 1)))
            .collect();
        {
            let mut fixed_map = sens_fixed_template.borrow_mut();
            for (id, entry) in fixed_map.iter_mut() {
                entry.derivatives[0] = match sens_coordinate_of.get(id) {
                    Some(&idx) => v[idx] * sens_chart_derivative.get(id).copied().unwrap_or(1.0),
                    None => sens_data_tangents.get(id).map_or(0.0, |tangent| {
                        tangent.iter().enumerate().map(|(k, t)| t * v[k]).sum()
                    }),
                };
            }
        }
        {
            let mut random_map = sens_random_template.borrow_mut();
            for (id, entry) in random_map.iter_mut() {
                entry.derivatives[0] = sens_coordinate_of.get(id).map_or(0.0, |&idx| v[idx]);
            }
        }
        let fixed_map = sens_fixed_template.borrow();
        let random_map = sens_random_template.borrow();
        let mut scratch = sens_scratch.borrow_mut();
        let ok = tape_forward(
            &sens_plan,
            &fixed_map,
            &random_map,
            &state_map,
            &mut scratch,
        )
        .is_ok();
        for i in 0..n {
            y[i] = if ok {
                sens_plan
                    .ode_tape_compartment(&scratch, i)
                    .map(|value| value.derivatives[0])
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
        }
    };

    let y0_for_init = y0.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for (i, value) in y0_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };
    let dy0_dp_for_init = dy0_dp.clone();
    let init_sens = move |_p: &V, _t: f64, v: &V, y: &mut V| {
        for i in 0..n {
            y[i] = dy0_dp_for_init
                .iter()
                .enumerate()
                .map(|(k, row)| v[k] * row[i])
                .sum();
        }
    };

    let rtol = tolerances.rtol;
    let p = vec![0.0; dimension];

    let construction_started = std::time::Instant::now();
    let mut problem = OdeBuilder::<M>::new()
        .p(p)
        .rtol(rtol)
        .atol(tolerances.atol_for_states(&ode.compartments)?)
        .sensitivity_tolerances(
            tolerances.sensitivity_error_control,
            rtol,
            tolerances.atol_for_states(&ode.compartments)?,
        )
        .rhs_sens_implicit(rhs, jac, sens)
        .init_sens(init, init_sens, n)
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;
    generic_ode_solver_options(&mut problem, method, tolerances.step_budget);

    let mut results: Vec<OdeState> = Vec::with_capacity(targets.len());
    let mut next_idx = 0usize;
    while next_idx < targets.len() && targets[next_idx] == base_time {
        results.push(state.clone());
        next_idx += 1;
    }
    if next_idx == targets.len() {
        return Ok(results);
    }

    let dts: Vec<f64> = targets[next_idx..].iter().map(|&t| t - base_time).collect();
    let build_states = |y_mat: &M, sens_mats: &[M]| -> Vec<OdeState> {
        dts.iter()
            .enumerate()
            .map(|(col, &dt)| {
                crate::step_trace::record_output_state(base_time + dt, n, |i| {
                    y_mat.get_index(i, col)
                });
                let compartments = (0..n)
                    .map(|i| {
                        let value = y_mat.get_index(i, col);
                        let derivatives: Vec<f64> = (0..dimension)
                            .map(|k| sens_mats[k].get_index(i, col))
                            .collect();
                        ForwardValue { value, derivatives }
                    })
                    .collect();
                OdeState {
                    compartments,
                    infusion_rates: infusion_rates.clone(),
                    transit_history: transit_history.clone(),
                    time: base_time + dt,
                }
            })
            .collect()
    };

    // `n * (1 + dimension)`: same accounting as `solve_ode_segment` (diffsol carries the state plus
    // one sensitivity vector per parameter direction internally).
    let extra = match method {
        GenericOdeSolverMethod::Auto => return Err(auto_method_unsupported()),
        GenericOdeSolverMethod::Bdf => {
            let mut solver = problem.bdf_sens::<LS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            let (y_mat, sens_mats) = recorded(
                drive_generic_ode_sensitivity_run(&mut solver, tolerances.step_budget, &dts, false),
                telemetry::SolveOrder::First,
                n * (1 + dimension),
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            require_finite_dense(&y_mat, base_time)?;
            build_states(&y_mat, &sens_mats)
        }
        GenericOdeSolverMethod::Esdirk34 => {
            let mut solver = problem.esdirk34_sens::<LS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            let (y_mat, sens_mats) = recorded(
                drive_generic_ode_sensitivity_run(&mut solver, tolerances.step_budget, &dts, false),
                telemetry::SolveOrder::First,
                n * (1 + dimension),
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            require_finite_dense(&y_mat, base_time)?;
            build_states(&y_mat, &sens_mats)
        }
        GenericOdeSolverMethod::Tsit45 => {
            let mut solver = problem.tsit45_sens().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            let (y_mat, sens_mats) = recorded(
                drive_generic_ode_sensitivity_run(&mut solver, tolerances.step_budget, &dts, false),
                telemetry::SolveOrder::First,
                n * (1 + dimension),
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            require_finite_dense(&y_mat, base_time)?;
            build_states(&y_mat, &sens_mats)
        }
        GenericOdeSolverMethod::Rodas4 => {
            // See `solve_ode_segment`'s Rodas4 arm for why this builds its own plain augmented
            // problem instead of reusing `problem` (built above via `rhs_sens_implicit` for
            // diffsol's own sensitivity augmentation, which Rodas4 has no `OdeSolverMethod` impl
            // to hand that to).
            let chunk_len = first_order_chunk_len(dimension);
            let augmented_len = augmented_first_order_len(n, dimension);
            let y0_packed: Vec<f64> = state
                .compartments
                .iter()
                .flat_map(pack_first_order)
                .collect();

            let aug_plan = plan.clone();
            let aug_compartments = compartment_ids.clone();
            let aug_fixed = fixed.clone();
            let aug_random = random.clone();
            let rhs_aug_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
            let rhs_infusion_rates = infusion_rates.clone();
            let rhs_aug = move |x: &V, _p: &V, _t: f64, y: &mut V| {
                let state_map: BTreeMap<SemanticId, ForwardValue> = aug_compartments
                    .iter()
                    .enumerate()
                    .map(|(i, id)| {
                        let base = i * chunk_len;
                        (
                            id.clone(),
                            ForwardValue {
                                value: x[base],
                                derivatives: (0..dimension).map(|k| x[base + 1 + k]).collect(),
                            },
                        )
                    })
                    .collect();
                let mut scratch = rhs_aug_scratch.borrow_mut();
                let ok = tape_forward(&aug_plan, &aug_fixed, &aug_random, &state_map, &mut scratch)
                    .is_ok();
                for i in 0..n {
                    let base = i * chunk_len;
                    let result = if ok {
                        aug_plan.ode_tape_compartment(&scratch, i).ok().cloned()
                    } else {
                        None
                    }
                    .unwrap_or(ForwardValue {
                        value: f64::NAN,
                        derivatives: vec![f64::NAN; dimension],
                    });
                    y[base] = result.value + rhs_infusion_rates[i];
                    for k in 0..dimension {
                        y[base + 1 + k] = result.derivatives[k];
                    }
                }
            };
            let jac_aug = move |_x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
                for i in 0..augmented_len {
                    y[i] = v[i];
                }
            };
            let y0_packed_for_init = y0_packed.clone();
            let init_aug = move |_p: &V, _t: f64, y: &mut V| {
                for (i, value) in y0_packed_for_init.iter().enumerate() {
                    y[i] = *value;
                }
            };
            let aug_problem = OdeBuilder::<M>::new()
                .rtol(rtol)
                .atol(tolerances.atol_for_packed_states(&ode.compartments, chunk_len, 1.0)?)
                .rhs_implicit(rhs_aug, jac_aug)
                .init(init_aug, augmented_len)
                .build()
                .map_err(|e| {
                    MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
                })?;
            let rhs_op = aug_problem.eqn().rhs();
            let ctx = *rhs_op.context();
            let mut y0_v = V::zeros(augmented_len, ctx);
            for (i, value) in y0_packed.iter().enumerate() {
                y0_v.set_index(i, *value);
            }
            let abs_targets: Vec<f64> = dts.iter().map(|&dt| base_time + dt).collect();
            let raw = crate::rodas4::drive_rodas4_run::<_, LS>(
                &rhs_op,
                augmented_len,
                y0_v,
                base_time,
                &abs_targets,
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                chunk_len,
                n,
                telemetry::SolveOrder::First,
                false,
                tolerances.step_budget,
            )?;
            raw.iter()
                .zip(&dts)
                .map(|(y, &dt)| {
                    let compartments = (0..n)
                        .map(|i| {
                            let base = i * chunk_len;
                            let chunk: Vec<f64> =
                                (0..chunk_len).map(|k| y.get_index(base + k)).collect();
                            unpack_first_order(&chunk, dimension)
                        })
                        .collect();
                    OdeState {
                        compartments,
                        infusion_rates: infusion_rates.clone(),
                        transit_history: transit_history.clone(),
                        time: base_time + dt,
                    }
                })
                .collect()
        }
        GenericOdeSolverMethod::Rodas4Jet => {
            let abs_targets: Vec<f64> = dts.iter().map(|&dt| base_time + dt).collect();
            let raw = crate::rodas4_jet::drive_rodas4_jet_run(
                plan,
                &compartment_ids,
                fixed,
                random,
                &BTreeMap::new(),
                &infusion_rates,
                state.compartments.clone(),
                base_time,
                &abs_targets,
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                telemetry::SolveOrder::First,
                tolerances.step_budget,
            )?;
            raw.into_iter()
                .zip(&dts)
                .map(|(compartments, &dt)| OdeState {
                    compartments,
                    infusion_rates: infusion_rates.clone(),
                    transit_history: transit_history.clone(),
                    time: base_time + dt,
                })
                .collect()
        }
        GenericOdeSolverMethod::Tsit45Jet | GenericOdeSolverMethod::Vern7Jet => {
            let abs_targets: Vec<f64> = dts.iter().map(|&dt| base_time + dt).collect();
            let raw = crate::tsit45_jet::drive_first_order(
                crate::tsit45_jet::ExplicitPair::of(method).expect("an explicit jet method"),
                tolerances.affine_split,
                plan,
                &compartment_ids,
                fixed,
                random,
                &BTreeMap::new(),
                &infusion_rates,
                state.compartments.clone(),
                base_time,
                &abs_targets,
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                telemetry::SolveOrder::First,
                tolerances.step_budget,
                None,
            )?;
            raw.into_iter()
                .zip(&dts)
                .map(|(compartments, &dt)| OdeState {
                    compartments,
                    infusion_rates: infusion_rates.clone(),
                    transit_history: transit_history.clone(),
                    time: base_time + dt,
                })
                .collect()
        }
    };
    results.extend(extra);

    Ok(results)
}

/// The value-only RHS/Jacobian closures and initial state of one `generic_ode` segment starting
/// from `state` — shared by [`solve_ode_segment_value_only`] and
/// [`solve_ode_segment_output_integral`] (issue #64 stage 4) so the integrated output can never be
/// computed against a different vector field than the state it accompanies.
#[allow(clippy::type_complexity)]
fn value_only_segment_system(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeState,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    // What the closures add to the solver's time to read absolute time (`closure_time_base`).
    time_base: f64,
) -> Result<(
    impl Fn(&V, &V, f64, &mut V),
    impl Fn(&V, &V, f64, &V, &mut V),
    Vec<f64>,
)> {
    let n = ode.compartments.len();
    let transit_index = transit_target_index(ode);

    let y0: Vec<f64> = state.compartments.iter().map(|c| c.value).collect();
    let compartment_ids = ode.compartments.clone();
    let fixed_values: BTreeMap<SemanticId, f64> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let random_values: BTreeMap<SemanticId, f64> = random
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let infusion_rates = state.infusion_rates.clone();
    let transit_history = state.transit_history.clone();
    let dt_cutoff = generic_ode_transit_dt_cutoff(ode, plan, &fixed_values, &random_values)?;
    let segment_start = time_base;

    let rhs_plan = plan.clone();
    let rhs_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: `fixed_map`/`random_map` depend only on
    // `fixed_values`/`random_values` (captured, unchanged across calls), never on this closure's
    // own `x`/`y` arguments, so building them once here — instead of on every single RHS
    // evaluation diffsol performs (many per step, many steps per solve) — is a pure
    // allocation-count reduction with no effect on the value computed.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    // Issue #93: resolved once here, alongside `fixed_map`/`random_map` themselves (`None` for
    // `Direct` dosing — `sum_transit_forcing` then contributes zero unconditionally).
    let rhs_transit_values =
        resolve_generic_ode_transit_values(ode, plan, &fixed_map, &random_map)?;
    let rhs_transit_history = transit_history.clone();
    let rhs_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let rhs_state = RefCell::new(state_leaf_template(&rhs_compartments, 0));
    let rhs_smooth = smooth.clone();
    let rhs_infusion_rates = infusion_rates.clone();
    // The same leaves as slices, written in place per call, as `solve_ode_segment` holds them
    // (issue #411): the tape reads the same value from a slice as from a map.
    let rhs_leaves = RefCell::new(IndexedLeaves::new(
        plan,
        &compartment_ids,
        &fixed_values,
        &random_values,
        smooth,
        0,
    ));
    let rhs = move |x: &V, _p: &V, t: f64, y: &mut V| {
        let mut leaves = rhs_leaves.borrow_mut();
        let mut state_map = rhs_state.borrow_mut();
        let mut scratch = rhs_scratch.borrow_mut();
        let (ok, scratch) = if let Some(leaves) = leaves.as_mut() {
            leaves.set_point(x, None, segment_start + t);
            (leaves.forward(&rhs_plan, x, None, n), &leaves.scratch)
        } else {
            for (i, id) in rhs_compartments.iter().enumerate() {
                set_state_leaf(&mut state_map, id, x[i], None);
            }
            let ok = if rhs_smooth.is_empty() {
                tape_forward(&rhs_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok()
            } else {
                let fixed_map =
                    smooth_covariate_fixed_map(&fixed_map, &rhs_smooth, segment_start + t, 0);
                tape_forward(&rhs_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok()
            };
            (ok, &*scratch)
        };
        let forcing = sum_transit_forcing(
            &rhs_transit_values,
            0,
            &rhs_transit_history,
            dt_cutoff,
            segment_start + t,
        )
        .map(|value| value.value)
        .unwrap_or(f64::NAN);
        for i in 0..n {
            let base = if ok {
                rhs_plan
                    .ode_tape_compartment(scratch, i)
                    .map(|value| value.value)
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
            y[i] = base
                + (rhs_infusion_rates[i]
                    + if Some(i) == transit_index {
                        forcing
                    } else {
                        0.0
                    });
        }
    };

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`v`, so build once (see the
    // identical optimization on the `rhs` closure above).
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
        .collect();
    let jac_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let jac_state = RefCell::new(state_leaf_template(&jac_compartments, 1));
    let jac_smooth = smooth.clone();
    let jac_leaves = RefCell::new(IndexedLeaves::new(
        plan,
        &compartment_ids,
        &fixed_values,
        &random_values,
        smooth,
        1,
    ));
    let jac = move |x: &V, _p: &V, t: f64, v: &V, y: &mut V| {
        let mut leaves = jac_leaves.borrow_mut();
        let mut state_map = jac_state.borrow_mut();
        let mut scratch = jac_scratch.borrow_mut();
        let (ok, scratch) = if let Some(leaves) = leaves.as_mut() {
            leaves.set_point(x, Some(v), segment_start + t);
            (leaves.forward(&jac_plan, x, Some(v), n), &leaves.scratch)
        } else {
            for (i, id) in jac_compartments.iter().enumerate() {
                set_state_leaf(&mut state_map, id, x[i], Some(v[i]));
            }
            let ok = if jac_smooth.is_empty() {
                tape_forward(&jac_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok()
            } else {
                let fixed_map =
                    smooth_covariate_fixed_map(&fixed_map, &jac_smooth, segment_start + t, 1);
                tape_forward(&jac_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok()
            };
            (ok, &*scratch)
        };
        for i in 0..n {
            y[i] = if ok {
                jac_plan
                    .ode_tape_compartment(scratch, i)
                    .map(|value| value.derivatives[0])
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
        }
    };

    Ok((rhs, jac, y0))
}

/// The value-only sibling of `solve_ode_segment` (issue #117): plain `rhs_implicit` + `bdf`
/// instead of `rhs_sens_implicit` + `bdf_sens`, with no sensitivity bookkeeping at all.
///
/// This exists because `solve_ode_segment`'s "one path always exercised" design — always
/// computing first-order forward sensitivities and letting a value-only caller discard them —
/// turned out not to hold the cost property its own doc comment claimed. Solver telemetry
/// (`crate::telemetry`, issues #112/#116) measured diffsol's native `bdf_sens` Newton corrector at
/// ~7.4 iterations/step on the calibration ladder's `generic_ode` Michaelis-Menten fixture — close
/// to diffsol's default cap of 10, and nowhere near the ~1.1-1.15 iterations/step this module's own
/// hand-rolled second/higher-order augmented solves achieve — while this path was *also* being
/// called 2.6x more often than the path that actually needs derivatives (line-search trial
/// evaluations and final-prediction builds only ever want the value). Across a 3-iteration Tier 6
/// fit this one path produced 70% of every BDF step taken.
///
/// The `rhs`/`jac` closures below are copy-pasted from `solve_ode_segment` rather than shared,
/// matching this file's existing convention of concrete duplication over premature genericization
/// (see `solve_ode_segment_higher_order`'s doc comment): both evaluate the state-only Jacobian via
/// a local order-1 `ForwardValue` tangent and never reference the outer sensitivity dimension, so
/// the two copies are identical by construction, not merely similar — a change to one is a
/// correctness bug if not mirrored in the other, exactly the failure mode a shared helper would
/// prevent, but this module already accepts that trade for the reasons `solve_ode_segment_higher_order`
/// gives.
#[allow(clippy::too_many_arguments)]
fn solve_ode_segment_value_only(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeState,
    target: f64,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
    smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    mut watch: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<OdeState> {
    let reads_time = rhs_reads_time(ode, smooth);
    if method == GenericOdeSolverMethod::Auto {
        return solve_with_auto_fallback(method, |m| {
            solve_ode_segment_value_only(
                ode,
                plan,
                state,
                target,
                fixed,
                random,
                m,
                tolerances,
                smooth,
                crate::model_events_detect::again(&mut watch),
            )
        });
    }
    let dt = target - state.time;
    if dt < 0.0 {
        return Err(MantraError::Validation(
            "events are not time ordered".into(),
        ));
    }
    if dt == 0.0 {
        return Ok(state.clone());
    }

    let n = ode.compartments.len();

    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    for compartment in &state.compartments {
        if !compartment.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite state passed to the generic_ode solver".into(),
            ));
        }
    }

    if let Some(watch) = crate::model_events_detect::again(&mut watch) {
        let values: Vec<f64> = state.compartments.iter().map(|c| c.value).collect();
        watch.begin(state.time, &values);
    }
    let (rhs, jac, y0) = value_only_segment_system(
        ode,
        plan,
        state,
        fixed,
        random,
        smooth,
        closure_time_base(method, state.time),
    )?;

    let y0_for_init = y0.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for (i, value) in y0_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };

    // Same tolerance choice as `solve_ode_segment`.
    let rtol = tolerances.rtol;

    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());
    let extract = |y: &V| -> Vec<ForwardValue> {
        (0..n)
            .map(|i| ForwardValue::constant(y[i], dimension))
            .collect()
    };

    let construction_started = std::time::Instant::now();
    let mut problem = OdeBuilder::<M>::new()
        .rtol(rtol)
        .atol(tolerances.atol_for_states(&ode.compartments)?)
        .rhs_implicit(rhs, jac)
        .init(init, n)
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;
    generic_ode_solver_options(&mut problem, method, tolerances.step_budget);

    let compartments = match method {
        GenericOdeSolverMethod::Auto => return Err(auto_method_unsupported()),
        GenericOdeSolverMethod::Bdf => {
            let mut solver = problem.bdf::<LS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment_watched(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    reads_time,
                    |_| {},
                    crate::model_events_detect::again(&mut watch),
                ),
                telemetry::SolveOrder::Value,
                n,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Esdirk34 => {
            let mut solver = problem.esdirk34::<LS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment_watched(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    reads_time,
                    |_| {},
                    crate::model_events_detect::again(&mut watch),
                ),
                telemetry::SolveOrder::Value,
                n,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Tsit45 => {
            let mut solver = problem.tsit45().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment_watched(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    reads_time,
                    |_| {},
                    crate::model_events_detect::again(&mut watch),
                ),
                telemetry::SolveOrder::Value,
                n,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Rodas4 => {
            let rhs_op = problem.eqn().rhs();
            let ctx = *rhs_op.context();
            let mut y0_v = V::zeros(n, ctx);
            for (i, value) in y0.iter().enumerate() {
                y0_v.set_index(i, *value);
            }
            let results = crate::rodas4::drive_rodas4_run_watched::<_, LS>(
                &rhs_op,
                n,
                y0_v,
                state.time,
                &[target],
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                1,
                n,
                telemetry::SolveOrder::Value,
                rhs_reads_time(ode, smooth),
                crate::model_events_detect::again(&mut watch),
                tolerances.step_budget,
            )?;
            extract(&results[0])
        }
        GenericOdeSolverMethod::Rodas4Jet => return Err(rodas4_jet_unimplemented_order()),
        GenericOdeSolverMethod::Tsit45Jet | GenericOdeSolverMethod::Vern7Jet => {
            tsit45_jet_value_run(
                method,
                ode,
                plan,
                &state.compartments,
                &state.infusion_rates,
                fixed,
                random,
                smooth,
                state.time,
                &[target],
                tolerances,
                crate::model_events_detect::again(&mut watch),
            )?
            .into_iter()
            .next()
            .expect("single target produces one result")
            .into_iter()
            .map(|value| ForwardValue::constant(value, dimension))
            .collect()
        }
    };

    Ok(OdeState {
        compartments,
        infusion_rates: state.infusion_rates.clone(),
        transit_history: state.transit_history.clone(),
        time: target,
    })
}

/// What an endpoint's window integral integrates: the compartment it observes, or the declared
/// output it observes (issue #420), a function of the state, the parameters and time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntegralReadout {
    Compartment(usize),
    /// An index into the plan's outputs.
    Output(usize),
}

impl IntegralReadout {
    /// What endpoint `endpoint` observes, as [`endpoint_prediction`] reads it.
    fn of(model: &ExecutableModelPlan, endpoint: usize) -> Result<Self> {
        let compiled = &model.endpoints[endpoint];
        match (compiled.compartment_index, compiled.output) {
            (Some(index), _) => Ok(Self::Compartment(index)),
            (None, Some(output)) => Ok(Self::Output(output)),
            (None, None) => Err(central_concentration_unsupported()),
        }
    }
}

/// One segment of the residual-free endpoint trajectory *and* its integral (issue #64 stage 4):
/// the same vector field, initial state, solver and tolerances as
/// [`solve_ode_segment_value_only`] (both build their system through
/// [`value_only_segment_system`]), plus a single output equation `g(x, t)` that diffsol integrates
/// and error-controls itself (`integrate_out`, `out_atol`, `out_rtol`): `x[compartment]`, or a
/// declared output evaluated on the state (issue #420), with the parameters the right-hand side
/// reads at `t` (a smooth covariate, the event time) and its state-direction derivative for
/// `out_jac` from a one-tangent jet.
///
/// Returns the state at `target` and `∫ g dt` over `[state.time, target]`. Only the
/// diffsol-backed methods (`Bdf`, `Esdirk34`, `Tsit45`) carry output integration; MANTRA's own
/// `Rodas4` steppers have none, so they are an explicit `Unsupported` rather than a silent
/// fallback to a different quadrature. An output that cannot be evaluated at a state the solver
/// asks about makes the integral non-finite, which is refused.
#[allow(clippy::too_many_arguments)]
fn solve_ode_segment_output_integral(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeState,
    target: f64,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
    smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    readout: IntegralReadout,
    out_atol: f64,
    out_rtol: f64,
) -> Result<(OdeState, f64)> {
    let reads_time = rhs_reads_time(ode, smooth);
    let dt = target - state.time;
    if dt < 0.0 {
        return Err(MantraError::Validation(
            "events are not time ordered".into(),
        ));
    }
    if dt == 0.0 {
        return Ok((state.clone(), 0.0));
    }
    if matches!(
        method,
        GenericOdeSolverMethod::Rodas4
            | GenericOdeSolverMethod::Rodas4Jet
            | GenericOdeSolverMethod::Tsit45Jet
            | GenericOdeSolverMethod::Vern7Jet
    ) {
        return Err(MantraError::Unsupported(
            "ode_output_integral needs a diffsol-backed generic_ode solver (bdf, esdirk34 or \
             tsit45); the native steppers (rodas4, rodas4_jet, tsit45_jet, vern7_jet) have no output \
             integration"
                .into(),
        ));
    }
    let n = ode.compartments.len();
    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    if state.compartments.iter().any(|c| !c.value.is_finite()) {
        return Err(MantraError::Numerical(
            "non-finite state passed to the generic_ode solver".into(),
        ));
    }
    let (rhs, jac, y0) =
        value_only_segment_system(ode, plan, state, fixed, random, smooth, state.time)?;
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for (i, value) in y0.iter().enumerate() {
            y[i] = *value;
        }
    };
    // A declared output's value (width 0) and state-direction derivative (width 1), read with the
    // parameters the right-hand side reads at the same time.
    let output_reader = |width: usize| {
        let plan = plan.clone();
        let ids = ode.compartments.clone();
        let constant =
            |map: &BTreeMap<SemanticId, ForwardValue>| -> BTreeMap<SemanticId, ForwardValue> {
                map.iter()
                    .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, width)))
                    .collect()
            };
        let (fixed, random) = (constant(fixed), constant(random));
        let leaves = RefCell::new(state_leaf_template(&ids, width));
        let smooth = smooth.clone();
        let segment_start = state.time;
        move |output: usize, x: &V, tangent: Option<&V>, t: f64| -> f64 {
            let mut leaves = leaves.borrow_mut();
            for (i, id) in ids.iter().enumerate() {
                set_state_leaf(&mut leaves, id, x[i], tangent.map(|v| v[i]));
            }
            let fixed = if smooth.is_empty() {
                std::borrow::Cow::Borrowed(&fixed)
            } else {
                std::borrow::Cow::Owned(smooth_covariate_fixed_map(
                    &fixed,
                    &smooth,
                    segment_start + t,
                    width,
                ))
            };
            match plan.evaluate_output_with_state(output, &fixed, &random, &leaves) {
                Ok(value) if tangent.is_some() => value.derivatives[0],
                Ok(value) => value.value,
                Err(_) => f64::NAN,
            }
        }
    };
    let output_value = output_reader(0);
    let output_derivative = output_reader(1);
    let out = move |x: &V, _p: &V, t: f64, y: &mut V| {
        y[0] = match readout {
            IntegralReadout::Compartment(compartment) => x[compartment],
            IntegralReadout::Output(output) => output_value(output, x, None, t),
        };
    };
    let out_jac = move |x: &V, _p: &V, t: f64, v: &V, y: &mut V| {
        y[0] = match readout {
            IntegralReadout::Compartment(compartment) => v[compartment],
            IntegralReadout::Output(output) => output_derivative(output, x, Some(v), t),
        };
    };
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());
    let extract = |y: &V| -> Vec<ForwardValue> {
        (0..n)
            .map(|i| ForwardValue::constant(y[i], dimension))
            .collect()
    };

    // Same state tolerances as `solve_ode_segment_value_only`.
    let mut problem = OdeBuilder::<M>::new()
        .rtol(tolerances.rtol)
        .atol(tolerances.atol_for_states(&ode.compartments)?)
        .rhs_implicit(rhs, jac)
        .init(init, n)
        .out_implicit(out, out_jac, 1)
        .integrate_out(true)
        .out_rtol(out_rtol)
        .out_atol([out_atol])
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;
    generic_ode_solver_options(&mut problem, method, tolerances.step_budget);

    macro_rules! drive {
        ($solver:expr) => {{
            let mut solver = $solver.map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            drive_generic_ode_segment(
                &mut solver,
                tolerances.step_budget,
                state.time,
                dt,
                reads_time,
            )?;
            (extract(&*solver.solution()?), solver.state().g[0])
        }};
    }
    let (compartments, integral) = match method {
        GenericOdeSolverMethod::Auto => return Err(auto_method_unsupported()),
        GenericOdeSolverMethod::Bdf => drive!(problem.bdf::<LS>()),
        GenericOdeSolverMethod::Esdirk34 => drive!(problem.esdirk34::<LS>()),
        GenericOdeSolverMethod::Tsit45 => drive!(problem.tsit45()),
        GenericOdeSolverMethod::Rodas4
        | GenericOdeSolverMethod::Rodas4Jet
        | GenericOdeSolverMethod::Tsit45Jet
        | GenericOdeSolverMethod::Vern7Jet => unreachable!(),
    };
    if !integral.is_finite() {
        return Err(MantraError::Numerical(
            "generic_ode output integral is not finite".into(),
        ));
    }
    Ok((
        OdeState {
            compartments,
            infusion_rates: state.infusion_rates.clone(),
            transit_history: state.transit_history.clone(),
            time: target,
        },
        integral,
    ))
}

/// Batches every consecutive no-discontinuity target (`targets`, sorted ascending, all `>=
/// state.time`) into ONE continuous diffsol integration instead of one independent
/// `solve_ode_segment_value_only` call per target — the value-only sibling of
/// `solve_ode_run_higher_order`/`solve_ode_run_second_order` (issue #126; those functions' doc
/// comments have the full batching rationale and the step-count evidence from issues #112/#124).
/// Solver telemetry gathered for #124 and #125 measured this bucket at 11,238+ solves and
/// ~67-75% of `total_bdf_steps` on the Tier 6 calibration-ladder fixture — the last and largest of
/// the four `SolveOrder` buckets to receive this treatment (`higher`: #112, `first`/`second`:
/// #124, `value`: this issue).
///
/// A direct structural port of `solve_ode_run_higher_order`'s hand-rolled `set_stop_time` +
/// `step()`/`interpolate()` loop (there is no native diffsol multi-target API for the plain,
/// non-`_sens` `bdf` solver `solve_ode_segment_value_only` uses), but at the unaugmented
/// `OdeState`/`ForwardValue` width `n` rather than an augmented sensitivity state — no packing or
/// symmetric-index bookkeeping is needed here at all. The `rhs`/`jac`/`init` closures are
/// copy-pasted from `solve_ode_segment_value_only` rather than shared, a third copy of the same
/// logic under this file's existing convention of concrete duplication over premature
/// genericization (see that function's own doc comment).
#[allow(clippy::too_many_arguments)]
fn solve_ode_run_value_only(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeState,
    targets: &[f64],
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
    mut watch: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<Vec<OdeState>> {
    if method == GenericOdeSolverMethod::Auto {
        return solve_with_auto_fallback(method, |m| {
            solve_ode_run_value_only(
                ode,
                plan,
                state,
                targets,
                fixed,
                random,
                m,
                tolerances,
                crate::model_events_detect::again(&mut watch),
            )
        });
    }
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    for &t in targets {
        if t < state.time {
            return Err(MantraError::Validation(
                "events are not time ordered".into(),
            ));
        }
    }
    let base_time = state.time;
    let last_dt = targets.last().copied().unwrap_or(base_time) - base_time;
    if last_dt == 0.0 {
        // every target coincides with the current time; nothing to integrate.
        return Ok(targets.iter().map(|_| state.clone()).collect());
    }

    let n = ode.compartments.len();

    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    for compartment in &state.compartments {
        if !compartment.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite state passed to the generic_ode solver".into(),
            ));
        }
    }

    require_no_transit(ode)?;
    if let Some(watch) = crate::model_events_detect::again(&mut watch) {
        let values: Vec<f64> = state.compartments.iter().map(|c| c.value).collect();
        watch.begin(state.time, &values);
    }

    let y0: Vec<f64> = state.compartments.iter().map(|c| c.value).collect();
    let compartment_ids = ode.compartments.clone();
    let fixed_values: BTreeMap<SemanticId, f64> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let random_values: BTreeMap<SemanticId, f64> = random
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let infusion_rates = state.infusion_rates.clone();
    let transit_history = state.transit_history.clone();

    let rhs_plan = plan.clone();
    let rhs_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: `fixed_map`/`random_map` depend only on
    // `fixed_values`/`random_values` (captured, unchanged across calls), never on this closure's
    // own `x`/`y` arguments, so building them once here — instead of on every single RHS
    // evaluation diffsol performs (many per step, many steps per solve) — is a pure
    // allocation-count reduction with no effect on the value computed.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let rhs_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let rhs_state = RefCell::new(state_leaf_template(&rhs_compartments, 0));
    let rhs_infusion_rates = infusion_rates.clone();
    // The same leaves as slices, written in place per call, as `solve_ode_segment` holds them
    // (issue #411): the tape reads the same value from a slice as from a map. A run reads no
    // leaf that moves with time.
    let rhs_leaves = RefCell::new(IndexedLeaves::new(
        plan,
        &compartment_ids,
        &fixed_values,
        &random_values,
        &BTreeMap::new(),
        0,
    ));
    let rhs = move |x: &V, _p: &V, t: f64, y: &mut V| {
        let mut leaves = rhs_leaves.borrow_mut();
        let mut state_map = rhs_state.borrow_mut();
        let mut scratch = rhs_scratch.borrow_mut();
        let (ok, scratch) = if let Some(leaves) = leaves.as_mut() {
            leaves.set_point(x, None, t);
            (leaves.forward(&rhs_plan, x, None, n), &leaves.scratch)
        } else {
            for (i, id) in rhs_compartments.iter().enumerate() {
                set_state_leaf(&mut state_map, id, x[i], None);
            }
            let ok =
                tape_forward(&rhs_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok();
            (ok, &*scratch)
        };
        for i in 0..n {
            let base = if ok {
                rhs_plan
                    .ode_tape_compartment(scratch, i)
                    .map(|value| value.value)
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
            y[i] = base + rhs_infusion_rates[i];
        }
    };

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`v`, so build once (see the
    // identical optimization on the `rhs` closure above).
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random_values
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
        .collect();
    let jac_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let jac_state = RefCell::new(state_leaf_template(&jac_compartments, 1));
    let jac_leaves = RefCell::new(IndexedLeaves::new(
        plan,
        &compartment_ids,
        &fixed_values,
        &random_values,
        &BTreeMap::new(),
        1,
    ));
    let jac = move |x: &V, _p: &V, t: f64, v: &V, y: &mut V| {
        let mut leaves = jac_leaves.borrow_mut();
        let mut state_map = jac_state.borrow_mut();
        let mut scratch = jac_scratch.borrow_mut();
        let (ok, scratch) = if let Some(leaves) = leaves.as_mut() {
            leaves.set_point(x, Some(v), t);
            (leaves.forward(&jac_plan, x, Some(v), n), &leaves.scratch)
        } else {
            for (i, id) in jac_compartments.iter().enumerate() {
                set_state_leaf(&mut state_map, id, x[i], Some(v[i]));
            }
            let ok =
                tape_forward(&jac_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok();
            (ok, &*scratch)
        };
        for i in 0..n {
            y[i] = if ok {
                jac_plan
                    .ode_tape_compartment(scratch, i)
                    .map(|value| value.derivatives[0])
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
        }
    };

    let y0_for_init = y0.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for (i, value) in y0_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };

    // Same tolerance choice as `solve_ode_segment`.
    let rtol = tolerances.rtol;

    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());
    let extract = |y: &V, time: f64| -> OdeState {
        let compartments = (0..n)
            .map(|i| ForwardValue::constant(y[i], dimension))
            .collect();
        OdeState {
            compartments,
            infusion_rates: infusion_rates.clone(),
            transit_history: transit_history.clone(),
            time,
        }
    };

    let mut results: Vec<OdeState> = Vec::with_capacity(targets.len());
    let mut next_idx = 0usize;
    while next_idx < targets.len() && targets[next_idx] == base_time {
        results.push(state.clone());
        next_idx += 1;
    }
    if next_idx == targets.len() {
        return Ok(results);
    }
    let remaining_targets = &targets[next_idx..];

    let construction_started = std::time::Instant::now();
    let mut problem = OdeBuilder::<M>::new()
        .rtol(rtol)
        .atol(tolerances.atol_for_states(&ode.compartments)?)
        .rhs_implicit(rhs, jac)
        .init(init, n)
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;
    generic_ode_solver_options(&mut problem, method, tolerances.step_budget);

    match method {
        GenericOdeSolverMethod::Auto => return Err(auto_method_unsupported()),
        GenericOdeSolverMethod::Bdf => {
            let mut solver = problem.bdf::<LS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run_watched(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                    |_| {},
                    crate::model_events_detect::again(&mut watch),
                ),
                telemetry::SolveOrder::Value,
                n,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Esdirk34 => {
            let mut solver = problem.esdirk34::<LS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run_watched(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                    |_| {},
                    crate::model_events_detect::again(&mut watch),
                ),
                telemetry::SolveOrder::Value,
                n,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Tsit45 => {
            let mut solver = problem.tsit45().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run_watched(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                    |_| {},
                    crate::model_events_detect::again(&mut watch),
                ),
                telemetry::SolveOrder::Value,
                n,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Rodas4 => {
            let rhs_op = problem.eqn().rhs();
            let ctx = *rhs_op.context();
            let mut y0_v = V::zeros(n, ctx);
            for (i, value) in y0.iter().enumerate() {
                y0_v.set_index(i, *value);
            }
            let raw = crate::rodas4::drive_rodas4_run_watched::<_, LS>(
                &rhs_op,
                n,
                y0_v,
                base_time,
                remaining_targets,
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                1,
                n,
                telemetry::SolveOrder::Value,
                false,
                crate::model_events_detect::again(&mut watch),
                tolerances.step_budget,
            )?;
            results.extend(
                raw.iter()
                    .zip(remaining_targets)
                    .map(|(y, &time)| extract(y, time)),
            );
        }
        GenericOdeSolverMethod::Rodas4Jet => return Err(rodas4_jet_unimplemented_order()),
        GenericOdeSolverMethod::Tsit45Jet | GenericOdeSolverMethod::Vern7Jet => {
            let raw = tsit45_jet_value_run(
                method,
                ode,
                plan,
                &state.compartments,
                &infusion_rates,
                fixed,
                random,
                &BTreeMap::new(),
                base_time,
                remaining_targets,
                tolerances,
                crate::model_events_detect::again(&mut watch),
            )?;
            results.extend(raw.into_iter().zip(remaining_targets).map(|(y, &time)| {
                OdeState {
                    compartments: y
                        .into_iter()
                        .map(|value| ForwardValue::constant(value, dimension))
                        .collect(),
                    infusion_rates: infusion_rates.clone(),
                    transit_history: transit_history.clone(),
                    time,
                }
            }));
        }
    }

    Ok(results)
}

/// A value-only solve under `tsit45_jet` (issue #434): the jet stepper on jets that carry no
/// derivative, so its values are those every derivative order's solve under the method computes,
/// and a value-only watcher sees each accepted step with its continuous extension.
#[allow(clippy::too_many_arguments)]
fn tsit45_jet_value_run(
    method: GenericOdeSolverMethod,
    ode: &CompiledOdeComponent,
    plan: &ExecutableModelPlan,
    compartments: &[ForwardValue],
    infusion_rates: &[f64],
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    base_time: f64,
    targets: &[f64],
    tolerances: Integration,
    watch: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<Vec<Vec<f64>>> {
    let values = |map: &BTreeMap<SemanticId, ForwardValue>| -> BTreeMap<SemanticId, ForwardValue> {
        map.iter()
            .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 0)))
            .collect()
    };
    let raw = crate::tsit45_jet::drive_first_order(
        crate::tsit45_jet::ExplicitPair::of(method).expect("an explicit jet method"),
        tolerances.affine_split,
        plan,
        &ode.compartments,
        &values(fixed),
        &values(random),
        smooth,
        infusion_rates,
        compartments
            .iter()
            .map(|compartment| ForwardValue::constant(compartment.value, 0))
            .collect(),
        base_time,
        targets,
        tolerances.rtol,
        &tolerances.atol_for_states(&ode.compartments)?,
        telemetry::SolveOrder::Value,
        tolerances.step_budget,
        watch,
    )?;
    Ok(raw
        .into_iter()
        .map(|state| state.iter().map(|value| value.value).collect())
        .collect())
}

/// The jet whose order and grading the higher-order state is packed under: a random effect where
/// there is one, which is always seeded with the plan's grading, and otherwise the first
/// parameter that is not a constant. A covariate is a dense constant in the same map (issue #60),
/// so taking the map's first entry gave a dense packing index whenever a covariate's id sorted
/// before every parameter's, and the graded state then panicked on a slot the grading drops
/// (found under issue #34, whose sequential stages name covariates `ipp.*`).
fn graded_reference<'a>(
    fixed: &'a BTreeMap<SemanticId, HigherOrderDual>,
    random: &'a BTreeMap<SemanticId, HigherOrderDual>,
) -> Option<&'a HigherOrderDual> {
    random
        .values()
        .next()
        .or_else(|| {
            fixed
                .values()
                .find(|value| value.d3.grading() != Grading::dense())
        })
        .or_else(|| fixed.values().next())
}

fn central_concentration_unsupported() -> MantraError {
    MantraError::Unsupported(
        "central_concentration prediction requires a one_compartment_linear component".into(),
    )
}

/// Checks before any solve that every endpoint has a `generic_ode` readout: a named compartment
/// (issue #46) or a declared output (issue #34). `central_concentration` is a property of the
/// analytical kernels and is rejected here.
pub(crate) fn check_endpoint_readouts(model: &ExecutableModelPlan) -> Result<()> {
    for endpoint in &model.endpoints {
        if endpoint.compartment_index.is_none() && endpoint.output.is_none() {
            return Err(central_concentration_unsupported());
        }
    }
    Ok(())
}

/// Observed-compartment index of every endpoint, for a path whose output is linear in the state
/// (the checkpointed adjoint's output rows): an endpoint that observes a declared output, a
/// nonlinear function of the state (issue #34), is refused by name with `context`.
fn linear_endpoint_compartments(model: &ExecutableModelPlan, context: &str) -> Result<Vec<usize>> {
    (0..model.endpoints.len())
        .map(|endpoint| linear_endpoint_compartment(model, endpoint, context))
        .collect()
}

/// The observed compartment of endpoint `endpoint`, for a path that reads the state linearly.
fn linear_endpoint_compartment(
    model: &ExecutableModelPlan,
    endpoint: usize,
    context: &str,
) -> Result<usize> {
    let compiled = &model.endpoints[endpoint];
    if compiled.output.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{context} reads an endpoint's compartment directly; endpoint {} observes a declared \
             output, which it does not evaluate (issue #34)",
            compiled.id.0
        )));
    }
    compiled
        .compartment_index
        .ok_or_else(central_concentration_unsupported)
}

/// What endpoint `endpoint` (an index into `model.endpoints`) observes at the current state, at
/// the derivative order `T` carries: the compartment's own jet for a `compartment` endpoint, and
/// the declared output evaluated on the state's jets for an `output` endpoint (issue #34), so its
/// derivatives are the chain rule through the state's sensitivities.
/// The state endpoint `endpoint`'s likelihood reads at a record (issue #197): the amounts of its
/// `state_reads`, by compartment id, and those amounts in the pass's carrier (`carry`). `None` for
/// an endpoint whose likelihood reads none, so every other record is what it was.
pub(crate) fn read_record_state<T: DualNumber>(
    model: &ExecutableModelPlan,
    endpoint: usize,
    compartments: &[T],
    carry: impl FnOnce(Vec<T>) -> crate::CarriedState,
) -> Result<Option<crate::RecordState>> {
    let reads = &model.endpoints[endpoint].state_reads;
    if reads.is_empty() {
        return Ok(None);
    }
    let ode = generic_ode_kernel(model)?;
    let values = reads
        .iter()
        .map(|&index| (ode.compartments[index].clone(), compartments[index].value()))
        .collect();
    let carried = carry(
        reads
            .iter()
            .map(|&index| compartments[index].clone())
            .collect(),
    );
    Ok(Some(crate::RecordState { values, carried }))
}

pub(crate) fn endpoint_prediction<T: DualNumber>(
    model: &ExecutableModelPlan,
    endpoint: usize,
    compartments: &[T],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
) -> Result<T> {
    let compiled = &model.endpoints[endpoint];
    if let Some(index) = compiled.compartment_index {
        return Ok(compartments[index].clone());
    }
    let Some(output) = compiled.output else {
        return Err(central_concentration_unsupported());
    };
    let state: BTreeMap<SemanticId, T> = generic_ode_kernel(model)?
        .compartments
        .iter()
        .cloned()
        .zip(compartments.iter().cloned())
        .collect();
    model.evaluate_output_with_state(output, fixed, random, &state)
}

/// The `GenericOde` analogue of `crate::simulate_subject_forward`: iterates `subject.events`,
/// advancing state one diffsol solve per elapsed interval, applying each event's boundary effect
/// (bolus/infusion/observation) exactly like the closed-form kernel's own `State`/`propagate`
/// loop. `fixed`/`random` must already be seeded as `ForwardValue`s in the joint
/// `[fixed_log_coordinates(); eta_ids]` coordinate (see `seed_fixed_and_random`).
///
/// `value_only` selects `solve_ode_segment_value_only` (plain `bdf`, no sensitivity equations)
/// instead of `solve_ode_segment` (native diffsol `bdf_sens`) for every segment (issue #117). Both
/// return the same `ForwardValue` shape at `fixed`/`random`'s dimension — `value_only` callers get
/// a correctly-shaped zero-derivative result rather than a differently-typed one, so the returned
/// predictions' derivative fields must never be read when `value_only` is set. `fixed`/`random`
/// themselves needn't change shape between the two modes: `solve_ode_segment_value_only` never
/// reads their `.derivatives`, only `.value`, so passing the same already-seeded maps either way
/// is correct, not merely convenient.
/// The per-compartment state leaves a `generic_ode` tape reads, built once per solve (issue #256).
/// The right-hand-side and Jacobian closures used to rebuild this `BTreeMap` on every call —
/// one `String` clone, one derivative `Vec` and one tree node per compartment, for each of the
/// many calls a step makes — and now only overwrite the numbers in the map they captured, via
/// [`set_state_leaf`]. Every entry is created at the width the call sites previously gave it
/// (`derivative_width` 0 for a value-only rhs, 1 for a Jacobian-vector product).
fn state_leaf_template(
    ids: &[SemanticId],
    derivative_width: usize,
) -> BTreeMap<SemanticId, ForwardValue> {
    ids.iter()
        .map(|id| (id.clone(), ForwardValue::constant(0.0, derivative_width)))
        .collect()
}

/// Overwrites one compartment's leaf in a map from [`state_leaf_template`]: its value, and, for a
/// width-1 template, its single tangent entry. The same numbers a freshly built map held.
fn set_state_leaf(
    map: &mut BTreeMap<SemanticId, ForwardValue>,
    id: &SemanticId,
    value: f64,
    tangent: Option<f64>,
) {
    let leaf = map
        .get_mut(id)
        .expect("a state leaf template holds every compartment id");
    leaf.value = value;
    if let Some(tangent) = tangent {
        leaf.derivatives[0] = tangent;
    }
}

/// What the batched sensitivity columns last computed, keyed by the state they were computed at.
enum SensColumnsState {
    Empty,
    Columns,
    /// The width-`d` pass failed at this state: every column falls back to the width-1 path
    /// without re-running the failing pass `d` times.
    Failed,
}

struct SensColumnsCache {
    state: SensColumnsState,
    x: Vec<f64>,
    /// Column `j` of the `n x d` sensitivity matrix at `columns[j * n .. (j + 1) * n]`.
    columns: Vec<f64>,
    /// Column `k` of the dense `n x n` Jacobian `df/dx` at `jacobian[k * n .. (k + 1) * n]`.
    jacobian: Vec<f64>,
    /// Every entry of `jacobian` is finite (a dense `J v` is only trusted then).
    jacobian_finite: bool,
}

/// The whole first-order sensitivity matrix of one `generic_ode` right-hand side, from one tape pass (issue #256, gate D stage 3).
///
/// diffsol fills `df/dp` one column at a time: `sens_inplace` calls the `sens` closure once per
/// coordinate `j`, with `v = e_j`, all at the same state `x` (`op/linear_op.rs`,
/// `_default_sens_inplace`; no sparsity coloring is set on this problem). Each call used to be a
/// width-1 tape pass. A first-order dual's gradient entries are independent of each other, so one
/// width-`d` pass whose seed for coordinate `k` is exactly what the width-1 path seeds for
/// `v = e_k` yields every column bit for bit; the first call at a new `x` runs it and the other
/// `d - 1` calls read their column from the cache.
///
/// [`Self::try_column`] returns `false` — and the caller runs the unchanged width-1 code — when
/// `v` is not exactly a unit vector or when the wide pass fails (a non-finite value in one
/// column must not decide the others). The caller does not build this at all for `Smooth`
/// covariates (the tape then depends on `t`) or transit dosing (the forcing adds a per-direction term).
struct FirstOrderSensColumns {
    plan: Rc<ExecutableModelPlan>,
    n: usize,
    d: usize,
    /// The segment solve's closure adds `0.0` to every output (its dose-compartment forcing term); `-0.0` normalizes there.
    add_zero: bool,
    /// The width-`n + d` tape pass, over `FirstOrderFixed` when its width has an instantiation and the tape allows it.
    pass: Box<dyn SensPass>,
    cache: RefCell<SensColumnsCache>,
}

/// Reads a tangent out of either first-order carrier.
trait Tangents {
    fn tangent(&self, k: usize) -> f64;
}

impl Tangents for ForwardValue {
    fn tangent(&self, k: usize) -> f64 {
        self.derivatives[k]
    }
}

impl<const W: usize> Tangents for FirstOrderFixed<W> {
    fn tangent(&self, k: usize) -> f64 {
        self.derivatives[k]
    }
}

/// One tape pass of a [`FirstOrderSensColumns`], with the carrier chosen once per solve. Called once per distinct state, so the
/// dynamic dispatch is not on the per-operation path.
trait SensPass {
    /// Evaluates the tape at `x` and, when every compartment's derivative came out, fills the Jacobian and the columns of `cache`
    /// and marks it `Columns`. Leaves `cache.state` as the caller set it (`Failed`) otherwise.
    fn run(
        &self,
        plan: &ExecutableModelPlan,
        x: &V,
        n: usize,
        d: usize,
        cache: &mut SensColumnsCache,
    );

    /// The `FirstOrderFixed` width this pass runs over, `None` for the `ForwardValue` maps (read by the tests).
    #[cfg_attr(not(test), allow(dead_code))]
    fn fixed_width(&self) -> Option<usize>;
}

/// Copies the Jacobian (slots `0..n`) and the sensitivity columns (slots `n..n + d`) out of a finished tape pass.
fn read_sens_pass<T: Tangents + DualNumber>(
    plan: &ExecutableModelPlan,
    scratch: &[T],
    n: usize,
    d: usize,
    cache: &mut SensColumnsCache,
) {
    let mut complete = true;
    let mut finite = true;
    for i in 0..n {
        match plan.ode_tape_compartment(scratch, i) {
            Ok(value) => {
                for k in 0..n {
                    finite &= value.tangent(k).is_finite();
                    cache.jacobian[k * n + i] = value.tangent(k);
                }
                for k in 0..d {
                    cache.columns[k * n + i] = value.tangent(n + k);
                }
            }
            Err(_) => complete = false,
        }
    }
    if complete {
        cache.state = SensColumnsState::Columns;
        cache.jacobian_finite = finite;
    }
}

/// The id-keyed maps every first-order caller used before, and still the carrier whenever the fixed one does not apply.
struct DynamicSensPass {
    compartments: Vec<SemanticId>,
    fixed: BTreeMap<SemanticId, ForwardValue>,
    random: BTreeMap<SemanticId, ForwardValue>,
    state: RefCell<BTreeMap<SemanticId, ForwardValue>>,
    scratch: RefCell<Vec<ForwardValue>>,
}

impl SensPass for DynamicSensPass {
    fn run(
        &self,
        plan: &ExecutableModelPlan,
        x: &V,
        n: usize,
        d: usize,
        cache: &mut SensColumnsCache,
    ) {
        let mut state = self.state.borrow_mut();
        for (i, id) in self.compartments.iter().enumerate() {
            set_state_leaf(&mut state, id, x[i], None);
        }
        let mut scratch = self.scratch.borrow_mut();
        if tape_forward(plan, &self.fixed, &self.random, &state, &mut scratch).is_ok() {
            read_sens_pass(plan, &scratch, n, d, cache);
        }
    }

    fn fixed_width(&self) -> Option<usize> {
        None
    }
}

/// [`DynamicSensPass`] over `FirstOrderFixed<W>` with the leaves as slices in the tape's own order (issue #256): the same
/// arithmetic, bit for bit, on the stack and without a string comparison per leaf.
struct FixedSensPass<const W: usize> {
    fixed: Vec<FirstOrderFixed<W>>,
    random: Vec<FirstOrderFixed<W>>,
    state: RefCell<Vec<FirstOrderFixed<W>>>,
    /// The compartment each entry of `state` is the leaf of.
    state_compartment: Vec<usize>,
    scratch: RefCell<Vec<FirstOrderFixed<W>>>,
    /// The tape as a recorded program, where a back end is installed (issue #425).
    program: RefCell<Option<crate::kernel_program::tape_program::TapeProgram>>,
}

impl<const W: usize> FixedSensPass<W> {
    /// `None` when the tape reads a leaf the maps do not hold (the dynamic pass then reports it per call, as it always has).
    fn new(
        plan: &ExecutableModelPlan,
        compartments: &[SemanticId],
        fixed: &BTreeMap<SemanticId, ForwardValue>,
        random: &BTreeMap<SemanticId, ForwardValue>,
        state: &BTreeMap<SemanticId, ForwardValue>,
    ) -> Option<Self> {
        let (fixed_ids, random_ids, state_ids) = plan.ode_tape_leaf_ids()?;
        let slice = |map: &BTreeMap<SemanticId, ForwardValue>, ids: &[SemanticId]| {
            ids.iter()
                .map(|id| {
                    map.get(id)
                        .map(FirstOrderFixed::<W>::from_forward)
                        .or_else(|| {
                            // An unset dose-input slot is no input (issue #197).
                            mantra_model::is_dose_input_slot(id)
                                .then(|| FirstOrderFixed::<W>::constant(0.0, W))
                        })
                })
                .collect::<Option<Vec<_>>>()
        };
        let state_compartment = state_ids
            .iter()
            .map(|id| compartments.iter().position(|c| c == id))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            fixed: slice(fixed, fixed_ids)?,
            random: slice(random, random_ids)?,
            state: RefCell::new(slice(state, state_ids)?),
            state_compartment,
            scratch: RefCell::new(Vec::new()),
            program: RefCell::new(crate::kernel_program::tape_program::TapeProgram::for_plan(
                plan, W,
            )),
        })
    }

    /// The tape at the leaves as set, by its recorded program (issue #425), written where the
    /// walk writes it; `false` where the walk must run.
    fn run_in_program(
        &self,
        plan: &ExecutableModelPlan,
        state: &[FirstOrderFixed<W>],
        scratch: &mut Vec<FirstOrderFixed<W>>,
    ) -> bool {
        let mut program = self.program.borrow_mut();
        let Some(program) = program.as_mut() else {
            return false;
        };
        program.inputs.clear();
        for leaf in self.fixed.iter().chain(&self.random).chain(state) {
            program.inputs.push(leaf.value);
            program.inputs.extend_from_slice(&leaf.derivatives);
        }
        if !program.run(plan) {
            return false;
        }
        if scratch.len() != program.slots {
            *scratch = vec![FirstOrderFixed::<W>::constant(0.0, W); program.slots];
        }
        // `as_chunks::<{W + 1}>` needs an expression in a const argument, which is not stable.
        #[allow(clippy::chunks_exact_to_as_chunks)]
        for (&slot, output) in program
            .output_slots
            .iter()
            .zip(program.outputs.chunks_exact(W + 1))
        {
            scratch[slot] = FirstOrderFixed {
                value: output[0],
                derivatives: std::array::from_fn(|coordinate| output[1 + coordinate]),
            };
        }
        true
    }
}

impl<const W: usize> SensPass for FixedSensPass<W> {
    fn run(
        &self,
        plan: &ExecutableModelPlan,
        x: &V,
        n: usize,
        d: usize,
        cache: &mut SensColumnsCache,
    ) {
        let mut state = self.state.borrow_mut();
        for (leaf, &compartment) in state.iter_mut().zip(&self.state_compartment) {
            leaf.value = x[compartment];
        }
        let mut scratch = self.scratch.borrow_mut();
        let ok = self.run_in_program(plan, &state, &mut scratch)
            || plan
                .ode_tape_forward_indexed(&self.fixed, &self.random, &state, &mut scratch)
                .is_ok();
        if (0..x.len()).all(|i| x[i].is_finite()) {
            crate::step_trace::record_tape_evaluation((0..n).map(|i| x[i]), !ok);
        }
        if ok {
            read_sens_pass(plan, &scratch, n, d, cache);
        }
    }

    fn fixed_width(&self) -> Option<usize> {
        Some(W)
    }
}

/// The pass for a `FirstOrderSensColumns` of width `n + d`: fixed-width when it applies, else the maps.
fn sens_pass(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: BTreeMap<SemanticId, ForwardValue>,
    random: BTreeMap<SemanticId, ForwardValue>,
    state: BTreeMap<SemanticId, ForwardValue>,
    width: usize,
    allow_fixed: bool,
) -> Box<dyn SensPass> {
    // A width of one, a wider one than `FIRST_ORDER_FIXED_MAX`, a tape with a `sin`/`cos`/`tan`
    // op and a tape reading a leaf the maps lack stay on `ForwardValue`.
    let chosen = if !allow_fixed || plan.ode_tape_has_trigonometry() || width < 2 {
        None
    } else {
        crate::carrier::with_fixed_first_order_width!(
            width,
            const W => FixedSensPass::<W>::new(plan, compartments, &fixed, &random, &state)
            .map(|pass| Box::new(pass) as Box<dyn SensPass>),
            otherwise None
        )
    };
    chosen.unwrap_or_else(|| {
        Box::new(DynamicSensPass {
            compartments: compartments.to_vec(),
            fixed,
            random,
            state: RefCell::new(state),
            scratch: RefCell::new(Vec::new()),
        })
    })
}

/// How the sensitivity closure seeds one fixed leaf's tangent from a parameter direction `v`: the same expression the map path
/// evaluates per id, resolved once.
enum LeafSeed {
    /// An optimization coordinate: `v[idx] * dp/dtheta`.
    Coordinate(usize, f64),
    /// A data slot that carries derivatives (issue #303, Stage 5): `sum_k tangent[k] * v[k]`.
    Data(Vec<f64>),
    /// No tangent, or a smooth leaf whose value is set at each call's time.
    None,
}

/// The right-hand-side tape's leaves of one segment solve as slices in [`ExecutableModelPlan::ode_tape_leaf_ids`]'s order
/// (issue #411), resolved once from the id maps the closures are handed. A call writes the state, the time-dependent leaves and
/// the seeded tangents in place and looks up no id; the tape reads the same value from a slice as from a map
/// (`ode_tape_forward_indexed`, issue #256), so every result keeps its bits. A smooth-imputed covariate or the event time takes
/// its interpolated value at each call's time with a zero tangent, as `smooth_covariate_fixed_map` writes it.
struct IndexedLeaves {
    fixed: Vec<ForwardValue>,
    random: Vec<ForwardValue>,
    state: Vec<ForwardValue>,
    /// The compartment each entry of `state` is the leaf of.
    state_compartment: Vec<usize>,
    /// Each smooth leaf of `fixed`, with its interpolator.
    smooth: Vec<(usize, crate::covariates::SeriesInterpolator)>,
    fixed_seed: Vec<LeafSeed>,
    /// The coordinate of each entry of `random`, if it has one.
    random_coordinate: Vec<Option<usize>>,
    scratch: Vec<ForwardValue>,
    /// The carriers' dimension, which a tape that reads no leaf cannot be asked for.
    dimension: usize,
    /// The tape as a recorded program, where a back end is installed (issue #425).
    program: Option<crate::kernel_program::tape_program::TapeProgram>,
}

impl IndexedLeaves {
    /// `None` when the tape reads a leaf the maps do not hold: the map path then reports it per call, as it always has.
    fn new(
        plan: &ExecutableModelPlan,
        compartments: &[SemanticId],
        fixed: &BTreeMap<SemanticId, f64>,
        random: &BTreeMap<SemanticId, f64>,
        smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
        dimension: usize,
    ) -> Option<Self> {
        let (fixed_ids, random_ids, state_ids) = plan.ode_tape_leaf_ids()?;
        let mut smooth_leaves = Vec::new();
        let fixed_leaves = fixed_ids
            .iter()
            .enumerate()
            .map(|(index, id)| {
                if let Some(interpolator) = smooth.get(id) {
                    smooth_leaves.push((index, interpolator.clone()));
                    return Some(ForwardValue::constant(0.0, dimension));
                }
                fixed
                    .get(id)
                    .map(|value| ForwardValue::constant(*value, dimension))
                    .or_else(|| {
                        // An unset dose-input slot is no input (issue #197), as the map path reads it.
                        mantra_model::is_dose_input_slot(id)
                            .then(|| ForwardValue::constant(0.0, dimension))
                    })
            })
            .collect::<Option<Vec<_>>>()?;
        let random_leaves = random_ids
            .iter()
            .map(|id| {
                random
                    .get(id)
                    .map(|value| ForwardValue::constant(*value, dimension))
            })
            .collect::<Option<Vec<_>>>()?;
        let state_compartment = state_ids
            .iter()
            .map(|id| compartments.iter().position(|c| c == id))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            fixed: fixed_leaves,
            random: random_leaves,
            state: vec![ForwardValue::constant(0.0, dimension); state_compartment.len()],
            state_compartment,
            smooth: smooth_leaves,
            fixed_seed: Vec::new(),
            random_coordinate: Vec::new(),
            scratch: Vec::new(),
            dimension,
            program: crate::kernel_program::tape_program::TapeProgram::for_plan(plan, dimension),
        })
    }

    /// Resolves how the sensitivity closure seeds each leaf's tangent, from the maps it seeds them from per call.
    fn with_seeds(
        mut self,
        plan: &ExecutableModelPlan,
        coordinate_of: &BTreeMap<SemanticId, usize>,
        chart_derivative: &BTreeMap<SemanticId, f64>,
        data_tangents: &BTreeMap<SemanticId, Vec<f64>>,
    ) -> Option<Self> {
        let (fixed_ids, random_ids, _) = plan.ode_tape_leaf_ids()?;
        self.fixed_seed = fixed_ids
            .iter()
            .enumerate()
            .map(|(index, id)| {
                if self.smooth.iter().any(|(leaf, _)| *leaf == index) {
                    return LeafSeed::None;
                }
                match coordinate_of.get(id) {
                    Some(&idx) => {
                        LeafSeed::Coordinate(idx, chart_derivative.get(id).copied().unwrap_or(1.0))
                    }
                    None => data_tangents
                        .get(id)
                        .map_or(LeafSeed::None, |tangent| LeafSeed::Data(tangent.clone())),
                }
            })
            .collect();
        self.random_coordinate = random_ids
            .iter()
            .map(|id| coordinate_of.get(id).copied())
            .collect();
        Some(self)
    }

    /// Writes the state `x` (and, for a directional pass, its tangent `v`) into the state leaves and every smooth leaf's value at
    /// `t`.
    fn set_point(&mut self, x: &V, tangent: Option<&V>, t: f64) {
        for (leaf, &compartment) in self.state.iter_mut().zip(&self.state_compartment) {
            leaf.value = x[compartment];
            if let Some(v) = tangent {
                leaf.derivatives[0] = v[compartment];
            }
        }
        for (index, interpolator) in &self.smooth {
            self.fixed[*index].value = interpolator.value_at(t);
        }
    }

    /// Seeds every fixed and random leaf's tangent along the parameter direction `v`.
    fn seed(&mut self, v: &V) {
        for (leaf, seed) in self.fixed.iter_mut().zip(&self.fixed_seed) {
            match seed {
                LeafSeed::Coordinate(idx, chart) => leaf.derivatives[0] = v[*idx] * chart,
                LeafSeed::Data(tangent) => {
                    leaf.derivatives[0] = tangent.iter().enumerate().map(|(k, t)| t * v[k]).sum()
                }
                LeafSeed::None => leaf.derivatives[0] = 0.0,
            }
        }
        for (leaf, coordinate) in self.random.iter_mut().zip(&self.random_coordinate) {
            leaf.derivatives[0] = coordinate.map_or(0.0, |idx| v[idx]);
        }
    }

    /// Walks the tape at the leaves as set. A state watch (issue #14) sees the point as [`tape_forward`] shows it: every
    /// compartment's amount, when each compartment's leaf (the state `x`, with its tangent `v` if any) is finite.
    fn forward(
        &mut self,
        plan: &ExecutableModelPlan,
        x: &V,
        tangent: Option<&V>,
        n: usize,
    ) -> bool {
        let ok = self.forward_in_program(plan)
            || plan
                .ode_tape_forward_indexed_at(
                    &self.fixed,
                    &self.random,
                    &self.state,
                    self.dimension,
                    &mut self.scratch,
                )
                .is_ok();
        if crate::step_trace::is_watching()
            && (0..n).all(|i| x[i].is_finite() && tangent.is_none_or(|v| v[i].is_finite()))
        {
            crate::step_trace::record_tape_evaluation((0..n).map(|i| x[i]), !ok);
        }
        ok
    }
}

impl IndexedLeaves {
    /// The tape at the leaves as set, by its recorded program (issue #425): each compartment's
    /// derivative written where the walk writes it, with the walk's bits. `false` with no
    /// program, or where none answers at this point; the walk then runs.
    fn forward_in_program(&mut self, plan: &ExecutableModelPlan) -> bool {
        let Some(program) = self.program.as_mut() else {
            return false;
        };
        program.inputs.clear();
        for leaf in self.fixed.iter().chain(&self.random).chain(&self.state) {
            program.inputs.push(leaf.value);
            program.inputs.extend_from_slice(&leaf.derivatives);
        }
        // The program's own width: a right-hand side that reads no state has no state leaf to
        // read it from (issue #425; `segmented_iov`'s `TRAJ' = slope` met that).
        let dimension = program.width();
        if !program.run(plan) {
            return false;
        }
        if self.scratch.len() != program.slots {
            self.scratch = vec![ForwardValue::constant(0.0, dimension); program.slots];
        }
        for (&slot, output) in program
            .output_slots
            .iter()
            .zip(program.outputs.chunks_exact(dimension + 1))
        {
            let written = &mut self.scratch[slot];
            written.value = output[0];
            written.derivatives.clear();
            written.derivatives.extend_from_slice(&output[1..]);
        }
        true
    }
}

impl FirstOrderSensColumns {
    /// Seeds column `j` of every parameter exactly as the width-1 `sens` closure does for `v = e_j`: `v[idx] * chart` for a fixed
    /// effect (`0.0` when the id has no coordinate), `v[idx]` for a random effect, with `v[idx]` the literal `1.0` or `0.0`.
    #[allow(clippy::too_many_arguments)]
    fn new(
        plan: &Rc<ExecutableModelPlan>,
        compartments: &[SemanticId],
        fixed_values: &BTreeMap<SemanticId, f64>,
        random_values: &BTreeMap<SemanticId, f64>,
        coordinate_of: &BTreeMap<SemanticId, usize>,
        chart_derivative: &BTreeMap<SemanticId, f64>,
        data_tangents: &BTreeMap<SemanticId, Vec<f64>>,
        d: usize,
        add_zero: bool,
    ) -> Self {
        Self::build(
            plan,
            compartments,
            fixed_values,
            random_values,
            coordinate_of,
            chart_derivative,
            data_tangents,
            d,
            add_zero,
            true,
        )
    }

    /// [`Self::new`], with `allow_fixed = false` keeping the pass on `ForwardValue` (the reference the fixed pass is held to).
    #[allow(clippy::too_many_arguments)]
    fn build(
        plan: &Rc<ExecutableModelPlan>,
        compartments: &[SemanticId],
        fixed_values: &BTreeMap<SemanticId, f64>,
        random_values: &BTreeMap<SemanticId, f64>,
        coordinate_of: &BTreeMap<SemanticId, usize>,
        chart_derivative: &BTreeMap<SemanticId, f64>,
        data_tangents: &BTreeMap<SemanticId, Vec<f64>>,
        d: usize,
        add_zero: bool,
        allow_fixed: bool,
    ) -> Self {
        let unit = |idx: usize, j: usize| if idx == j { 1.0 } else { 0.0 };
        let n = compartments.len();
        let fixed = fixed_values
            .iter()
            .map(|(id, value)| {
                let chart = chart_derivative.get(id).copied().unwrap_or(1.0);
                // Slots `0..n` carry the state tangents (zero for a parameter), slots `n..n + d` the parameter seeds.
                let derivatives = (0..n + d)
                    .map(|slot| {
                        slot.checked_sub(n)
                            .map_or(0.0, |j| match coordinate_of.get(id) {
                                Some(&idx) => unit(idx, j) * chart,
                                // A data slot that carries derivatives (issue #303's spread
                                // input) keeps its own.
                                None => data_tangents.get(id).map_or(0.0, |tangent| tangent[j]),
                            })
                    })
                    .collect();
                (
                    id.clone(),
                    ForwardValue {
                        value: *value,
                        derivatives,
                    },
                )
            })
            .collect();
        let random = random_values
            .iter()
            .map(|(id, value)| {
                let derivatives = (0..n + d)
                    .map(|slot| {
                        slot.checked_sub(n).map_or(0.0, |j| {
                            coordinate_of.get(id).map_or(0.0, |&idx| unit(idx, j))
                        })
                    })
                    .collect();
                (
                    id.clone(),
                    ForwardValue {
                        value: *value,
                        derivatives,
                    },
                )
            })
            .collect();
        // State leaf `i` carries the unit tangent `e_i` in slot `i`: slot `k` of the result is column `k` of `df/dx`.
        let mut state = state_leaf_template(compartments, n + d);
        for (i, id) in compartments.iter().enumerate() {
            state
                .get_mut(id)
                .expect("a state leaf template holds every compartment id")
                .derivatives[i] = 1.0;
        }
        Self {
            plan: plan.clone(),
            n,
            d,
            add_zero,
            pass: sens_pass(plan, compartments, fixed, random, state, n + d, allow_fixed),
            cache: RefCell::new(SensColumnsCache {
                state: SensColumnsState::Empty,
                x: vec![0.0; n],
                columns: vec![0.0; n * d],
                jacobian: vec![0.0; n * n],
                jacobian_finite: false,
            }),
        }
    }

    /// `Some(j)` when the first `len` entries of `v` are bit-for-bit the unit vector `e_j`.
    fn unit_direction(v: &V, len: usize) -> Option<usize> {
        let mut found = None;
        for k in 0..len {
            let bits = v[k].to_bits();
            if bits == 1.0f64.to_bits() {
                if found.is_some() {
                    return None;
                }
                found = Some(k);
            } else if bits != 0 {
                return None;
            }
        }
        found
    }

    /// The cache at state `x`, filling it from one tape pass of width `n + d` when `x` is new: columns `0..n` are the Jacobian
    /// `df/dx` (state leaves seeded with unit tangents), columns `n..n + d` the sensitivity matrix `df/dp`. Tangent slots do not
    /// interact, so the sensitivity columns are the same bits the width-`d` pass gave.
    fn at_state(&self, x: &V) -> std::cell::RefMut<'_, SensColumnsCache> {
        let mut cache = self.cache.borrow_mut();
        let same_state = !matches!(cache.state, SensColumnsState::Empty)
            && (0..self.n).all(|i| cache.x[i].to_bits() == x[i].to_bits());
        if same_state {
            return cache;
        }
        for i in 0..self.n {
            cache.x[i] = x[i];
        }
        cache.state = SensColumnsState::Failed;
        cache.jacobian_finite = false;
        self.pass.run(&self.plan, x, self.n, self.d, &mut cache);
        cache
    }

    fn try_column(&self, x: &V, v: &V, y: &mut V) -> bool {
        let Some(j) = Self::unit_direction(v, self.d) else {
            return false;
        };
        let cache = self.at_state(x);
        if !matches!(cache.state, SensColumnsState::Columns) {
            return false;
        }
        for i in 0..self.n {
            let base = cache.columns[j * self.n + i];
            y[i] = if self.add_zero { base + 0.0 } else { base };
        }
        true
    }

    /// `y = (df/dx) v` for the `jac` closure, from the cached dense Jacobian. A unit `v = e_k` is column `k`, the width-1 pass's
    /// bits; any other finite `v` is the dense product, summed in column order, which rounds differently from the tape's tangent
    /// propagation (issue #256, stage 4). `false` (the caller runs the tape) for a non-finite `v`, a non-finite Jacobian entry or a
    /// failed pass.
    fn try_jvp(&self, x: &V, v: &V, y: &mut V) -> bool {
        let n = self.n;
        if (0..n).any(|k| !v[k].is_finite()) {
            return false;
        }
        let cache = self.at_state(x);
        if !matches!(cache.state, SensColumnsState::Columns) || !cache.jacobian_finite {
            return false;
        }
        if let Some(k) = Self::unit_direction(v, n) {
            for i in 0..n {
                y[i] = cache.jacobian[k * n + i];
            }
            return true;
        }
        for i in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                sum += cache.jacobian[k * n + i] * v[k];
            }
            y[i] = sum;
        }
        true
    }
}

/// Clones `base` with every `Smooth`-imputed series-backed covariate's entry overridden by its
/// interpolated value at `t` (issue #60, Stage 3) — called once per RHS/Jacobian/sensitivity
/// evaluation inside a `generic_ode` segment solve whenever `smooth` is non-empty, since (unlike a
/// `StepForward`/`StepBackward` covariate, frozen for the whole segment via
/// `apply_due_series_breakpoints`) a smooth-imputed one is a genuine function of continuous
/// integration time, not a per-segment constant. Callers skip calling this entirely (and use
/// `base` unmodified) when `smooth` is empty — the overwhelmingly common case, and the only one
/// worth optimizing: solving even a single segment can call the RHS hundreds of times, so this
/// clone must never happen for a model that reads no smooth-imputed covariate.
fn smooth_covariate_fixed_map<T: DualNumber>(
    base: &BTreeMap<SemanticId, T>,
    smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    t: f64,
    dimension: usize,
) -> BTreeMap<SemanticId, T> {
    let mut map = base.clone();
    for (id, interpolator) in smooth {
        map.insert(id.clone(), T::constant(interpolator.value_at(t), dimension));
    }
    map
}

/// `fixed` with every `Smooth`-imputed covariate at its interpolated value at `t`, for reading a
/// record at `t`: an endpoint that observes a declared output (issue #34) may read such a
/// covariate (through an individual parameter, a concentration `A / V_i` with `V_i` a function of
/// weight), which only the right-hand side's own closures otherwise evaluate. Borrowed, at no
/// cost, when the subject has none.
#[allow(clippy::too_many_arguments)]
fn fixed_at_record<'a, T: DualNumber>(
    fixed: &'a BTreeMap<SemanticId, T>,
    smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    clocks: &BTreeMap<SemanticId, f64>,
    reads_time: bool,
    t: f64,
    dimension: usize,
) -> std::borrow::Cow<'a, BTreeMap<SemanticId, T>> {
    if smooth.is_empty() && clocks.is_empty() && !reads_time {
        return std::borrow::Cow::Borrowed(fixed);
    }
    let mut map = smooth_covariate_fixed_map(fixed, smooth, t, dimension);
    // Issue #303: a record reads its own event time, whether or not the dynamics read it.
    if reads_time {
        map.insert(
            mantra_model::time_leaf_synthetic_id(),
            T::constant(t, dimension),
        );
    }
    // Issue #303: a record reads each anchored clock with its own side of an anchor at its
    // instant, which the dynamics' piecewise slots do not encode.
    for (id, value) in clocks {
        map.insert(id.clone(), T::constant(*value, dimension));
    }
    std::borrow::Cow::Owned(map)
}

/// One value-only segment; when `integral` is `Some` and the segment lies inside its window, the
/// segment is solved with diffsol's output integration and its integral added to `integral.value`.
#[allow(clippy::too_many_arguments)]
fn solve_value_only_segment_or_window_integral(
    ode: &CompiledOdeComponent,
    model: &ExecutableModelPlan,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeState,
    target: f64,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
    smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    integral: Option<&mut WindowIntegral>,
    watch: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<OdeState> {
    let Some(window) = integral else {
        return solve_ode_segment_value_only(
            ode, plan, state, target, fixed, random, method, tolerances, smooth, watch,
        );
    };
    if watch.is_some() {
        return Err(MantraError::Unsupported(
            "a threshold is not located in a solve that integrates an output window (issue #326)"
                .into(),
        ));
    }
    let (from, to) = (state.time, target);
    if to <= window.start || from >= window.end {
        // Wholly outside (a segment that only touches an edge has no interior overlap).
        return solve_ode_segment_value_only(
            ode, plan, state, target, fixed, random, method, tolerances, smooth, None,
        );
    }
    if from < window.start || to > window.end {
        return Err(MantraError::Numerical(format!(
            "output-integral window [{}, {}] has an edge inside the solver segment [{from}, {to}]; \
             window edges must be event records",
            window.start, window.end
        )));
    }
    let (next, value) = solve_ode_segment_output_integral(
        ode,
        plan,
        state,
        target,
        fixed,
        random,
        method,
        tolerances,
        smooth,
        IntegralReadout::of(model, window.endpoint)?,
        window.absolute_tolerance,
        window.relative_tolerance,
    )?;
    window.value += value;
    window.segments += 1;
    Ok(next)
}

/// An error-controlled integral of what one endpoint observes, its compartment or its declared
/// output (issue #420), over a closed window (issue #64 stage 4), accumulated by
/// [`simulate_subject_ode_forward_integrating`] from diffsol's own output integration, one segment
/// at a time.
///
/// The window edges must be records of the event stream (the caller injects `analysis_probe`
/// records there), so every segment lies wholly inside or wholly outside the window; a segment that
/// straddles an edge is an internal error rather than a silently prorated contribution.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WindowIntegral {
    /// Index into `ExecutableModelPlan::endpoints`.
    pub endpoint: usize,
    pub start: f64,
    pub end: f64,
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    /// Sum of the per-segment integrals inside `[start, end]`.
    pub value: f64,
    /// Number of segments that contributed.
    pub segments: usize,
}

/// A processed value's snapshot of a `generic_ode` solve state (issue #317).
macro_rules! processed_snapshot {
    ($state:expr, $fixed:expr) => {
        processed_snapshot!($state, $fixed, None)
    };
    ($state:expr, $fixed:expr, $instant:expr) => {
        crate::processed::Snapshot {
            time: $state.time,
            compartments: $state.compartments.clone(),
            infusion_rates: $state.infusion_rates.clone(),
            transit_history: $state.transit_history.clone(),
            fixed: $fixed.clone(),
            instant: $instant,
        }
    };
}

/// A value-only branch of a `generic_ode` solve restarted from a processed value's snapshot
/// (issue #317): the compartments at each target, by the value-only solvers the subject's own
/// solve uses, with the snapshot's data slots held (they are constant until the next stop).
pub(crate) fn processed_value_branch<'a>(
    ode: &'a CompiledOdeComponent,
    plan: &'a Rc<ExecutableModelPlan>,
    random: &'a BTreeMap<SemanticId, ForwardValue>,
    solver: GenericOdeSolverPolicy,
    smooth: &'a BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
) -> impl FnMut(&crate::processed::Snapshot<ForwardValue>, &[f64]) -> Result<Vec<Vec<f64>>> + 'a {
    let batch =
        smooth.is_empty() && !matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. });
    move |snapshot, targets| {
        let start = OdeState {
            compartments: snapshot.compartments.clone(),
            infusion_rates: snapshot.infusion_rates.clone(),
            transit_history: snapshot.transit_history.clone(),
            time: snapshot.time,
        };
        let values =
            |state: &OdeState| -> Vec<f64> { state.compartments.iter().map(|c| c.value).collect() };
        let mut pending: Vec<f64> = targets
            .iter()
            .copied()
            .filter(|&t| t > start.time)
            .collect();
        pending.dedup();
        let mut reached: Vec<(f64, Vec<f64>)> = Vec::with_capacity(pending.len());
        if batch && !pending.is_empty() {
            let states = solve_ode_run_value_only(
                ode,
                plan,
                &start,
                &pending,
                &snapshot.fixed,
                random,
                solver.value_only,
                Integration::of(&solver)?,
                None,
            )?;
            reached.extend(pending.iter().copied().zip(states.iter().map(values)));
        } else {
            let mut state = start.clone();
            for &target in &pending {
                state = solve_ode_segment_value_only(
                    ode,
                    plan,
                    &state,
                    target,
                    &snapshot.fixed,
                    random,
                    solver.value_only,
                    Integration::of(&solver)?,
                    smooth,
                    None,
                )?;
                reached.push((target, values(&state)));
            }
        }
        Ok(targets
            .iter()
            .map(|&t| {
                reached
                    .iter()
                    .find(|(time, _)| *time == t)
                    .map_or_else(|| values(&start), |(_, v)| v.clone())
            })
            .collect())
    }
}

pub(crate) fn simulate_subject_ode_forward(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    value_only: bool,
    solver: GenericOdeSolverPolicy,
    // Issue #64 stage 1: when `Some` (value-only only), an `EventKind::AnalysisProbe` record
    // pushes a `TrajectoryPoint` reading the endpoint's compartment exactly as an observation of
    // that endpoint would, instead of a `Prediction`.
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, ForwardValue)>> {
    simulate_subject_ode_forward_integrating(
        model, subject, fixed, random, value_only, solver, probes, None,
    )
}

/// [`simulate_subject_ode_forward`] plus, when `integral` is `Some` (value-only only), the
/// error-controlled integral of the endpoint compartment over the integral's window. Run-batching
/// is switched off for such a call: batching shares one solver across records, which has no
/// per-segment integral to attribute.
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_ode_forward_integrating(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    value_only: bool,
    solver: GenericOdeSolverPolicy,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    integral: Option<&mut WindowIntegral>,
) -> Result<Vec<(Prediction, ForwardValue)>> {
    simulate_subject_ode_forward_integrating_with(
        model, subject, fixed, random, value_only, solver, probes, integral, None,
    )
}

/// The value-only solve of [`simulate_subject_ode_forward_integrating`] with `watch` shown where
/// every segment begins and every accepted step with its dense output (issue #326: the located
/// crossings of a threshold trigger, `model_events_detect`).
pub(crate) fn simulate_subject_ode_forward_integrating_watched(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    solver: GenericOdeSolverPolicy,
    watch: &mut dyn crate::model_events_detect::DenseStep,
) -> Result<Vec<(Prediction, ForwardValue)>> {
    simulate_subject_ode_forward_integrating_with(
        model,
        subject,
        fixed,
        random,
        true,
        solver,
        None,
        None,
        Some(watch),
    )
}

#[allow(clippy::too_many_arguments)]
fn simulate_subject_ode_forward_integrating_with(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    value_only: bool,
    solver: GenericOdeSolverPolicy,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    mut integral: Option<&mut WindowIntegral>,
    mut watch: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<Vec<(Prediction, ForwardValue)>> {
    if integral.is_some() && !value_only {
        return Err(MantraError::Unsupported(
            "an output integral is only evaluated on the value-only generic_ode path".into(),
        ));
    }
    let ode = generic_ode_kernel(model)?;
    require_bound_covariates(model, fixed)?;
    // Issue #93: `Transit` dosing's forcing term is a genuine function of *continuous* time
    // (like a `Smooth`-imputed covariate), so the observation-run batching optimization below
    // (which assumes the RHS is constant across a run's targets) cannot apply — every record
    // goes through the segment path instead, exactly like the existing `smooth.is_empty()` gate
    // already does for smooth covariates.
    let is_transit = matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. });
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());
    let n = ode.compartments.len();
    check_endpoint_readouts(model)?;

    let plan = Rc::new(model.clone());
    let coordinate_of = coordinate_index(model);
    // Declared baseline (issue #105); a reset event reseeds from the same values.
    let initial = crate::initial_state::InitialState::evaluate(model, subject, |time| {
        model.initial_state_forward(fixed, random, dimension, time)
    })?;
    let mut state = OdeState {
        compartments: (0..n)
            .map(|index| crate::initial_state::amount_or_zero(initial.at_start(), index, dimension))
            .collect(),
        infusion_rates: vec![0.0; n],
        transit_history: Vec::new(),
        time: subject.state_start(),
    };
    // Issue #60, Stage 2: series-backed covariates change value at declared breakpoints partway
    // through the subject's timeline. `fixed` becomes an owned, per-segment-mutable map (a
    // provable no-op when `model.series_backed_covariates` is empty, since `breakpoints` is then
    // empty and `fixed` is never mutated past this initial clone); a breakpoint at or before t=0
    // seeds it immediately, exactly like a time-invariant covariate. A model that reads the
    // covariate before its first declared change point hits the ordinary "unresolved fixed
    // parameter or covariate" error — `ExecutableModelPlan::series_scoped_parameters_for` already
    // guarantees only a structural kernel parameter can read it, never a context outside this loop.
    let mut fixed = fixed.clone();
    let mut breakpoints = crate::covariates::generic_ode_breakpoints(model, subject)?;
    crate::covariates::apply_due_series_breakpoints(
        &mut breakpoints,
        &mut fixed,
        state.time,
        dimension,
    );
    let mut jumps = crate::switch_jumps::Jumps::resolve(
        model,
        subject,
        &mut fixed,
        random,
        &mut breakpoints,
        solver,
    )?;
    // Issue #317: a reference value is this solve, at this order, of its own model.
    let mut reference = |plan: &ExecutableModelPlan,
                         events: &SubjectEvents,
                         slots: &BTreeMap<SemanticId, ForwardValue>|
     -> Result<Vec<ForwardValue>> {
        Ok(simulate_subject_ode_forward_integrating(
            plan, events, slots, random, value_only, solver, None, None,
        )?
        .into_iter()
        .map(|(_, carrier)| carrier)
        .collect())
    };
    // Issue #317: the subject's processed values, evaluated inside this solve.
    let mut processed = crate::processed::SubjectProcessed::resolve(
        model,
        subject,
        &mut fixed,
        &mut breakpoints,
        dimension,
        !value_only,
        &mut reference,
    )?;
    let processed_random: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, v)| (id.clone(), ForwardValue::constant(v.value, 0)))
        .collect();
    // Issue #60, Stage 3: every `Smooth`-imputed covariate the model reads, resolved once per
    // subject — a provable no-op (`resolve_subject_smooth_covariates` returns an empty map) unless
    // the model actually declares one. Threaded into every segment solve below so its RHS/
    // Jacobian/sensitivity closures can evaluate it continuously at whatever integration time
    // diffsol lands on, rather than freezing it for the whole segment like a step-imputed
    // covariate. Its presence also disables the observation-run batching optimization just below
    // (`!smooth.is_empty()` in both run-detection loops): a smooth-imputed covariate makes every
    // record boundary a genuine value change, not just a state-continuous waypoint, so a run must
    // never span more than one record while it varies.
    let smooth = crate::covariates::resolve_subject_smooth_covariates(model, subject)?;
    // A branch at this solve's own derivative order, for the carriers of a processed value.
    let mut carrier_branch = |snapshot: &crate::processed::Snapshot<ForwardValue>,
                              target: f64|
     -> Result<Vec<ForwardValue>> {
        let state = OdeState {
            compartments: snapshot.compartments.clone(),
            infusion_rates: snapshot.infusion_rates.clone(),
            transit_history: snapshot.transit_history.clone(),
            time: snapshot.time,
        };
        Ok(solve_ode_segment(
            ode,
            &plan,
            &state,
            target,
            &snapshot.fixed,
            random,
            &coordinate_of,
            solver.first_order,
            Integration::of(&solver)?,
            &smooth,
        )?
        .compartments)
    };
    let subject_clocks = crate::clocks::SubjectClocks::resolve(model, subject)?;
    let mut predictions = Vec::new();
    // A model with `dose_values` keeps nominal doses and resolves each bolus against the pre-dose
    // amounts (issue #99); every other model is lowered statically as before.
    let lowered = crate::dose_events::events_for_execution(model, subject)?;
    let dose_context = crate::dose_events::styles::seeded(model, &fixed, random);
    let mut scheduler =
        crate::dose_events::EventScheduler::new(model, &lowered, dose_context.as_ref())?;
    // The registers each dose value reads (issue #326).
    scheduler.set_registers(jumps.register_rows());

    // `value_only` batches maximal observation-like runs into one `solve_ode_run_value_only` call,
    // the same run-detection technique the branch below already uses (issue #126, following up on
    // #124's first-/second-order batching once telemetry showed the value-only path — left
    // unbatched by #124's scoping — had become the dominant `total_bdf_steps` bucket). A pending
    // series-covariate breakpoint (issue #60, Stage 2) ends a run early, exactly like a non-
    // observation-like record already does; a `Smooth`-imputed covariate (Stage 3) forbids forming
    // a run at all, since neither run-batched solve function evaluates it continuously.
    if value_only {
        let events = &lowered.events;
        let mut i = 0usize;
        while i < events.len() {
            // Issue #317: a window whose end every record there has acted on closes now.
            if events.get(i).is_none_or(|r| r.time > state.time) {
                for k in processed.due(state.time, true) {
                    let mut branch =
                        processed_value_branch(ode, &plan, &processed_random, solver, &smooth);
                    processed.close(
                        k,
                        model,
                        subject,
                        &state.compartments,
                        &processed_random,
                        random,
                        &mut branch,
                        &mut carrier_branch,
                        &mut fixed,
                    )?;
                }
            }
            let run_start = i;
            while i < events.len()
                && is_observation_like(&events[i].event)
                && breakpoints
                    .first()
                    .is_none_or(|bp| bp.time > events[i].time)
                && smooth.is_empty()
                && !is_transit
                && integral.is_none()
            {
                i += 1;
            }
            if i > run_start {
                let targets: Vec<f64> = events[run_start..i].iter().map(|r| r.time).collect();
                let run_states = solve_ode_run_value_only(
                    ode,
                    &plan,
                    &state,
                    &targets,
                    &fixed,
                    random,
                    solver.value_only,
                    Integration::of(&solver)?,
                    crate::model_events_detect::again(&mut watch),
                )?;
                for (record, run_state) in events[run_start..i].iter().zip(run_states) {
                    state = run_state;
                    push_value_prediction_or_probe(
                        &mut predictions,
                        probes.as_deref_mut(),
                        subject,
                        record,
                        &state,
                        model,
                        &fixed_at_record(
                            &fixed,
                            &smooth,
                            &subject_clocks.at(subject, record.time, Some(record.source_row)),
                            model.reads_time,
                            record.time,
                            dimension,
                        ),
                        random,
                    )?;
                }
                continue;
            }

            let next_time = events.get(i).map(|r| r.time).unwrap_or(f64::INFINITY);
            if breakpoints.first().is_some_and(|bp| bp.time <= next_time) {
                let breakpoint_time = breakpoints[0].time;
                state = solve_value_only_segment_or_window_integral(
                    ode,
                    model,
                    &plan,
                    &state,
                    breakpoint_time,
                    &fixed,
                    random,
                    solver.value_only,
                    Integration::of(&solver)?,
                    &smooth,
                    integral.as_deref_mut(),
                    crate::model_events_detect::again(&mut watch),
                )?;
                let before = processed
                    .wants(state.time)
                    .then(|| processed_snapshot!(state, fixed));
                jumps.cross_due(
                    model,
                    &ode.compartments,
                    &breakpoints,
                    state.time,
                    &mut state.compartments,
                    &state.infusion_rates,
                    &mut fixed,
                    random,
                )?;
                let instant = before
                    .as_ref()
                    .and_then(|_| jumps.moving_instant(&breakpoints, state.time));
                crate::covariates::apply_due_series_breakpoints(
                    &mut breakpoints,
                    &mut fixed,
                    state.time,
                    dimension,
                );
                if let Some(before) = before {
                    processed.on_stop(
                        state.time,
                        &before,
                        &processed_snapshot!(state, fixed, instant),
                    )?;
                    for k in processed.due(state.time, false) {
                        let mut branch =
                            processed_value_branch(ode, &plan, &processed_random, solver, &smooth);
                        processed.close(
                            k,
                            model,
                            subject,
                            &state.compartments,
                            &processed_random,
                            random,
                            &mut branch,
                            &mut carrier_branch,
                            &mut fixed,
                        )?;
                    }
                }
                continue;
            }

            let record = &events[i];
            state = solve_value_only_segment_or_window_integral(
                ode,
                model,
                &plan,
                &state,
                record.time,
                &fixed,
                random,
                solver.value_only,
                Integration::of(&solver)?,
                &smooth,
                integral.as_deref_mut(),
                crate::model_events_detect::again(&mut watch),
            )?;
            apply_ode_boundary_effect(
                ode,
                model,
                &initial,
                dimension,
                &mut state,
                record,
                Some(crate::dose_events::DoseSite::subject(&mut scheduler)),
                Some((&mut jumps, &mut breakpoints)),
            )?;
            if matches!(record.event, EventKind::Dose { .. }) {
                processed.on_dose(model, subject, record, &jumps, &mut breakpoints)?;
            }
            // The state a record's action leaves, where an `at_trigger` value reads it (#326).
            jumps.after_record(record.source_row, &state.compartments);
            if !is_observation_like(&record.event) && processed.wants(record.time) {
                processed.on_action(record.time, &processed_snapshot!(state, fixed));
            }
            push_value_prediction_or_probe(
                &mut predictions,
                probes.as_deref_mut(),
                subject,
                record,
                &state,
                model,
                &fixed_at_record(
                    &fixed,
                    &smooth,
                    &subject_clocks.at(subject, record.time, Some(record.source_row)),
                    model.reads_time,
                    record.time,
                    dimension,
                ),
                random,
            )?;
            i += 1;
        }
        crate::record_data::attach_record_data(
            model,
            subject,
            predictions.iter_mut().map(|(prediction, _)| prediction),
        )?;
        return Ok(predictions);
    }

    // A maximal run of `is_observation_like` records never mutates compartmental state, so it can
    // be integrated as one continuous `bdf_sens` solve instead of `solve_ode_segment` restarting a
    // fresh solver at every record (issue #124; the first-order sibling of
    // `simulate_subject_ode_forward_higher_order`'s already-proven run-batching loop, issue #112).
    // A pending series-covariate breakpoint (issue #60, Stage 2) ends a run early, exactly like a
    // non-observation-like record already does.
    let events = &lowered.events;
    let mut i = 0usize;
    while i < events.len() {
        // Issue #317: a window whose end every record there has acted on closes now.
        if events.get(i).is_none_or(|r| r.time > state.time) {
            for k in processed.due(state.time, true) {
                let mut branch =
                    processed_value_branch(ode, &plan, &processed_random, solver, &smooth);
                processed.close(
                    k,
                    model,
                    subject,
                    &state.compartments,
                    &processed_random,
                    random,
                    &mut branch,
                    &mut carrier_branch,
                    &mut fixed,
                )?;
            }
        }
        let run_start = i;
        while i < events.len()
            && is_observation_like(&events[i].event)
            && breakpoints
                .first()
                .is_none_or(|bp| bp.time > events[i].time)
            && smooth.is_empty()
            && !is_transit
        {
            i += 1;
        }
        if i > run_start {
            let targets: Vec<f64> = events[run_start..i].iter().map(|r| r.time).collect();
            let run_states = solve_ode_run(
                ode,
                &plan,
                &state,
                &targets,
                &fixed,
                random,
                &coordinate_of,
                solver.first_order,
                Integration::of(&solver)?,
            )?;
            for (record, run_state) in events[run_start..i].iter().zip(run_states) {
                state = run_state;
                push_value_prediction_or_probe(
                    &mut predictions,
                    probes.as_deref_mut(),
                    subject,
                    record,
                    &state,
                    model,
                    &fixed_at_record(
                        &fixed,
                        &smooth,
                        &subject_clocks.at(subject, record.time, Some(record.source_row)),
                        model.reads_time,
                        record.time,
                        dimension,
                    ),
                    random,
                )?;
            }
            continue;
        }

        let next_time = events.get(i).map(|r| r.time).unwrap_or(f64::INFINITY);
        if breakpoints.first().is_some_and(|bp| bp.time <= next_time) {
            let breakpoint_time = breakpoints[0].time;
            state = solve_ode_segment(
                ode,
                &plan,
                &state,
                breakpoint_time,
                &fixed,
                random,
                &coordinate_of,
                solver.first_order,
                Integration::of(&solver)?,
                &smooth,
            )?;
            let before = processed
                .wants(state.time)
                .then(|| processed_snapshot!(state, fixed));
            jumps.cross_due(
                model,
                &ode.compartments,
                &breakpoints,
                state.time,
                &mut state.compartments,
                &state.infusion_rates,
                &mut fixed,
                random,
            )?;
            let instant = before
                .as_ref()
                .and_then(|_| jumps.moving_instant(&breakpoints, state.time));
            crate::covariates::apply_due_series_breakpoints(
                &mut breakpoints,
                &mut fixed,
                state.time,
                dimension,
            );
            if let Some(before) = before {
                processed.on_stop(
                    state.time,
                    &before,
                    &processed_snapshot!(state, fixed, instant),
                )?;
                for k in processed.due(state.time, false) {
                    let mut branch =
                        processed_value_branch(ode, &plan, &processed_random, solver, &smooth);
                    processed.close(
                        k,
                        model,
                        subject,
                        &state.compartments,
                        &processed_random,
                        random,
                        &mut branch,
                        &mut carrier_branch,
                        &mut fixed,
                    )?;
                }
            }
            continue;
        }

        let record = &events[i];
        state = solve_ode_segment(
            ode,
            &plan,
            &state,
            record.time,
            &fixed,
            random,
            &coordinate_of,
            solver.first_order,
            Integration::of(&solver)?,
            &smooth,
        )?;
        apply_ode_boundary_effect(
            ode,
            model,
            &initial,
            dimension,
            &mut state,
            record,
            Some(crate::dose_events::DoseSite::subject(&mut scheduler)),
            Some((&mut jumps, &mut breakpoints)),
        )?;
        if matches!(record.event, EventKind::Dose { .. }) {
            processed.on_dose(model, subject, record, &jumps, &mut breakpoints)?;
        }
        // The state a record's action leaves, where an `at_trigger` value reads it (#326).
        jumps.after_record(record.source_row, &state.compartments);
        if !is_observation_like(&record.event) && processed.wants(record.time) {
            processed.on_action(record.time, &processed_snapshot!(state, fixed));
        }
        // Issue #217: this single-record fallback (reached for every record once a `Smooth`-
        // imputed covariate disables the run-batching optimization above, via `smooth.is_empty()`
        // in the inner `while`'s guard — previously *every* record, observation-like or not, took
        // this branch) must push a prediction exactly like its run-batched and `value_only`
        // siblings do; it never did, so every observation silently vanished from the returned
        // list rather than erroring, surfacing downstream as a missing-prediction/empty-
        // sensitivities failure far from this cause.
        push_value_prediction_or_probe(
            &mut predictions,
            probes.as_deref_mut(),
            subject,
            record,
            &state,
            model,
            &fixed_at_record(
                &fixed,
                &smooth,
                &subject_clocks.at(subject, record.time, Some(record.source_row)),
                model.reads_time,
                record.time,
                dimension,
            ),
            random,
        )?;
        i += 1;
    }
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions)
}

/// Occasion-aware value-only `generic_ode` simulation (issue #52 Stage 2, broadening the thin
/// vertical slice to the second Stage 2-supported kernel). Mirrors
/// `simulate_subject_ode_forward`'s `value_only` branch exactly — the same run-batching, the same
/// `solve_ode_segment_value_only`/`solve_ode_run_value_only`/`apply_ode_boundary_effect`/
/// `push_forward_value_prediction` primitives, all untouched — except: (1) it walks
/// `mantra_engine::occasions::lower_for_execution`'s switch-annotated stream instead of the plain
/// `mantra_data::lower_doses_for_execution` one, and (2) the `random` map is rebuilt from `latent`
/// at width 0 (value-only — no derivative tracking at all, matching the one-compartment kernel's
/// own value-order choice in `occasion_execution.rs`) whenever the active group changes, holding
/// both eta *and* the active group's own kappa ids. Every `generic_ode` derivative expression
/// that references a kappa id resolves through this same `random` map exactly as an eta reference
/// already does — no new evaluator logic, since `Expression::RandomEffect{id}` has always
/// resolved by a plain map lookup.
///
/// An `OccasionSwitch` record itself carries no state mutation (state still advances to its own
/// time via `solve_ode_segment_value_only` first, exactly as every other record does): only the
/// `random` map changes, immediately before the switch record's own step. `is_observation_like`
/// already excludes `OccasionSwitch`, so a switch always ends a batched observation run on its
/// own, without any change to that predicate.
///
/// The subject's resolved group vector is also in scope alongside eta/kappa/period (issue #81
/// axis 1 item C: group + occasion/period combination) — constant across the whole subject
/// (never rebuilt on a switch, unlike kappa/period), so it is chained into `seed_random`'s
/// returned map unconditionally rather than keyed by the active (occasion, period) pair.
/// `group.is_empty()` is bit-for-bit the pre-item-C behavior (`Expression::RandomEffect{id}`
/// resolves nothing for an id the map has no entry for, and no group-level id exists in a
/// group-less model's own `group_chain`), which is how every pre-item-C call site stays
/// unaffected.
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_ode_occasion_aware_forward_and_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&crate::occasions::SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    solver: GenericOdeSolverPolicy,
    // Issue #100: when `Some`, an `EventKind::AnalysisProbe` record pushes a `TrajectoryPoint`
    // read under the occasion/period pair in force at the probe, instead of a `Prediction`.
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    // Issue #326: a decision round's watcher, shown every accepted step's dense output.
    mut watch: Option<&mut dyn crate::model_events_detect::DenseStep>,
) -> Result<Vec<Prediction>> {
    let group_dim = model.group_dimension();
    if group.len() != group_dim {
        return Err(MantraError::Validation(format!(
            "group dimension {} does not match the compiled group chain's dimension {group_dim}",
            group.len()
        )));
    }
    let ode = generic_ode_kernel(model)?;
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let k = schedule.group_count();
    let s = model.period_dimension();
    if s > 0 && period_schedule.is_none() {
        return Err(MantraError::Validation(
            "model declares a period-level random-effect block but no period schedule was \
supplied to simulate_subject_ode_occasion_aware_forward"
                .into(),
        ));
    }
    let m = period_schedule.map_or(0, crate::occasions::SubjectPeriodSchedule::group_count);
    let expected = q + r * k + s * m;
    if latent.len() != expected {
        return Err(MantraError::Validation(format!(
            "latent dimension {} does not match [eta; kappa; period] dimension {expected} (q={q}, r={r}, K={k}, s={s}, M={m})",
            latent.len(),
        )));
    }
    let eta = &latent[..q];
    let n = ode.compartments.len();
    let plan = Rc::new(model.clone());
    let mut fixed: BTreeMap<SemanticId, ForwardValue> = model
        .model
        .parameters
        .iter()
        .map(|parameter| {
            (
                parameter.id.clone(),
                ForwardValue::constant(parameter.value, 0),
            )
        })
        .collect();
    // The subject's time-invariant covariates, then the series-backed ones (issue #245): a
    // breakpoint changes `fixed` in place and the pair in force keeps integrating under it, so a
    // covariate change is a segment boundary exactly like an occasion boundary is, with state
    // continuous across it. `smooth` covariates are continuous functions of integration time and
    // are read inside the segment solve instead.
    model.extend_fixed_with_covariates(&mut fixed);
    require_bound_covariates(model, &fixed)?;
    crate::switch_jumps::reject(model, "occasion-aware generic_ode execution")?;
    let mut breakpoints = crate::covariates::generic_ode_breakpoints(model, subject)?;
    crate::covariates::apply_due_series_breakpoints(
        &mut breakpoints,
        &mut fixed,
        subject.state_start(),
        0,
    );
    let smooth = crate::covariates::resolve_subject_smooth_covariates(model, subject)?;
    let subject_clocks = crate::clocks::SubjectClocks::resolve(model, subject)?;
    let empty_kappa: [f64; 0] = [];
    let group_kappa = |group: usize| -> &[f64] {
        if r == 0 || group >= k {
            &empty_kappa
        } else {
            &latent[q + group * r..q + (group + 1) * r]
        }
    };
    let period_base = q + r * k;
    let empty_period: [f64; 0] = [];
    let group_period_kappa = |period_group: usize| -> &[f64] {
        if s == 0 || period_group >= m {
            &empty_period
        } else {
            &latent[period_base + period_group * s..period_base + (period_group + 1) * s]
        }
    };
    // Issue #81 Stage 2a phase 3b: `period_group` is a *global* period-group index (already
    // resolved by `build_subject_period_schedule`'s own numbering), appended to the same flat
    // `random` map after the occasion kappa block. `s == 0` (no period block) makes this chain
    // empty, degenerating bit for bit.
    // Renamed to avoid shadowing this closure's own `group: usize` (occasion-group index)
    // parameter below, mirroring `simulate_subject_ode_occasion_aware_second_order_pass_with_
    // fixed_and_group`'s own reasoning for the identical rename.
    let group_vector = group;
    let seed_random = |group: usize, period_group: usize| -> BTreeMap<SemanticId, ForwardValue> {
        model
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().copied())
            .chain(
                model
                    .occasion_block
                    .iter()
                    .flat_map(|occasion_block| occasion_block.kappa_ids.iter().cloned())
                    .zip(group_kappa(group).iter().copied()),
            )
            .chain(
                model
                    .period_block
                    .iter()
                    .flat_map(|period_block| period_block.kappa_ids.iter().cloned())
                    .zip(group_period_kappa(period_group).iter().copied()),
            )
            .chain(
                model
                    .group_chain
                    .iter()
                    .flat_map(|tier| tier.group_effect_ids.iter().cloned())
                    .zip(group_vector.iter().copied()),
            )
            .map(|(id, value)| (id, ForwardValue::constant(value, 0)))
            .collect()
    };

    // A model with `dose_values` keeps each dose at its nominal time and resolves its bolus against
    // the pre-dose amounts under the parameters of the dose's own (occasion group, period group)
    // pair (issues #99, #197).
    let lowered = crate::occasions::grouped_execution_stream(model, subject, schedule)?;
    let periods = crate::occasions::period_groups_for_stream(&lowered, subject, period_schedule)?;
    let contexts =
        crate::occasions::DoseContexts::build(schedule, period_schedule, |group, period| {
            Ok(crate::dose_events::styles::seeded(
                model,
                &fixed,
                &seed_random(group, period),
            ))
        })?;
    let mut scheduler =
        crate::dose_events::EventScheduler::<ForwardValue>::for_groups(model, &lowered.events);
    let mut active_group = lowered.groups.first().copied().unwrap_or(0);
    let mut active_period_group = periods.first().copied().unwrap_or(0);
    let mut random = seed_random(active_group, active_period_group);
    // The model's generated events (issue #194), each resolved under the occasion and period of
    // its trigger's record, and carried as stops and exact jumps.
    let mut jumps = occasion_generated_jumps(
        model,
        subject,
        &lowered,
        &periods,
        &fixed,
        &random,
        &seed_random,
        &mut breakpoints,
        solver,
        &crate::model_events_detect::OccasionSolve {
            latent: latent.to_vec(),
            group: group_vector.to_vec(),
        },
    )?;
    // The registers each dose value reads (issue #326).
    if let Some(jumps) = &jumps {
        scheduler.set_registers(jumps.register_rows());
    }
    // The baseline is re-evaluated with the active (occasion, period) pair's kappa at time zero
    // and at every reset (issue #105), never carried from an earlier occasion or period.
    let initial = model.initial_state_forward(&fixed, &random, 0, subject.state_start())?;
    let mut state = OdeState {
        compartments: (0..n)
            .map(|index| crate::initial_state::amount_or_zero(&initial, index, 0))
            .collect(),
        infusion_rates: vec![0.0; n],
        transit_history: Vec::new(),
        time: subject.state_start(),
    };
    let mut predictions: Vec<(Prediction, ForwardValue)> = Vec::new();

    let events = &lowered.events.events;
    let groups = &lowered.groups;
    let mut i = 0usize;
    while i < events.len() {
        let next_time = events[i].time;
        if breakpoints.first().is_some_and(|bp| bp.time <= next_time) {
            let breakpoint_time = breakpoints[0].time;
            state = solve_ode_segment_value_only(
                ode,
                &plan,
                &state,
                breakpoint_time,
                &fixed,
                &random,
                solver.value_only,
                Integration::of(&solver)?,
                &smooth,
                crate::model_events_detect::again(&mut watch),
            )?;
            if let Some(jumps) = &jumps {
                // A deferred dose of another (occasion, period) pair arriving here switches the
                // solve to its pair, as a recorded lag's does (issue #197).
                let after = jumps
                    .landing_pair(&breakpoints, state.time)
                    .filter(|pair| *pair != (active_group, active_period_group))
                    .map(|pair| (pair, seed_random(pair.0, pair.1)));
                jumps.cross_due_into(
                    model,
                    &ode.compartments,
                    &breakpoints,
                    state.time,
                    &mut state.compartments,
                    &state.infusion_rates,
                    &mut fixed,
                    &random,
                    after.as_ref().map(|(pair, map)| (*pair, map)),
                )?;
                if let Some(((group, period), map)) = after {
                    active_group = group;
                    active_period_group = period;
                    random = map;
                }
            }
            crate::covariates::apply_due_series_breakpoints(
                &mut breakpoints,
                &mut fixed,
                state.time,
                0,
            );
            continue;
        }
        if groups[i] != active_group || periods[i] != active_period_group {
            // The interval ending at the switch belongs to the *outgoing* (occasion, period)
            // pair: integrate it under that pair's parameters before reseeding (see the matching
            // comment in `occasion_execution::simulate_subject_occasion_aware_with_period`).
            state = solve_ode_segment_value_only(
                ode,
                &plan,
                &state,
                events[i].time,
                &fixed,
                &random,
                solver.value_only,
                Integration::of(&solver)?,
                &smooth,
                crate::model_events_detect::again(&mut watch),
            )?;
            active_group = groups[i];
            active_period_group = periods[i];
            random = seed_random(active_group, active_period_group);
        }
        let run_start = i;
        while i < events.len()
            && groups[i] == active_group
            && periods[i] == active_period_group
            && is_observation_like(&events[i].event)
            && breakpoints
                .first()
                .is_none_or(|bp| bp.time > events[i].time)
            && smooth.is_empty()
        {
            i += 1;
        }
        if i > run_start {
            let targets: Vec<f64> = events[run_start..i].iter().map(|r| r.time).collect();
            let run_states = solve_ode_run_value_only(
                ode,
                &plan,
                &state,
                &targets,
                &fixed,
                &random,
                solver.value_only,
                Integration::of(&solver)?,
                crate::model_events_detect::again(&mut watch),
            )?;
            for (record, run_state) in events[run_start..i].iter().zip(run_states) {
                state = run_state;
                push_value_prediction_or_probe(
                    &mut predictions,
                    probes.as_deref_mut(),
                    subject,
                    record,
                    &state,
                    model,
                    &fixed_at_record(
                        &fixed,
                        &smooth,
                        &subject_clocks.at(subject, record.time, Some(record.source_row)),
                        model.reads_time,
                        record.time,
                        0,
                    ),
                    &random,
                )?;
            }
            continue;
        }

        let record = &events[i];
        state = solve_ode_segment_value_only(
            ode,
            &plan,
            &state,
            record.time,
            &fixed,
            &random,
            solver.value_only,
            Integration::of(&solver)?,
            &smooth,
            crate::model_events_detect::again(&mut watch),
        )?;
        if !matches!(record.event, EventKind::OccasionSwitch { .. }) {
            let baseline = crate::initial_state::InitialState::constant(
                if matches!(record.event, EventKind::Reset { .. }) {
                    model.initial_state_forward(&fixed, &random, 0, record.time)?
                } else {
                    Vec::new()
                },
            );
            // A dose it defers belongs to this record's (occasion, period) pair (issue #197).
            if let Some(jumps) = jumps.as_mut() {
                jumps.set_pending_pair(Some((active_group, active_period_group)));
            }
            apply_ode_boundary_effect(
                ode,
                model,
                &baseline,
                0,
                &mut state,
                record,
                Some(crate::dose_events::DoseSite {
                    scheduler: &mut scheduler,
                    group: contexts.key(active_group, active_period_group),
                    context: contexts.of(active_group, active_period_group),
                }),
                jumps.as_mut().map(|jumps| (jumps, &mut breakpoints)),
            )?;
            push_value_prediction_or_probe(
                &mut predictions,
                probes.as_deref_mut(),
                subject,
                record,
                &state,
                model,
                &fixed_at_record(
                    &fixed,
                    &smooth,
                    &subject_clocks.at(subject, record.time, Some(record.source_row)),
                    model.reads_time,
                    record.time,
                    0,
                ),
                &random,
            )?;
        }
        i += 1;
    }
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions
        .into_iter()
        .map(|(prediction, _)| prediction)
        .collect())
}

/// The (occasion, period) pair a chain of generated events reads (issues #194, #326): a record's
/// own, the pair in force at an instant (the last record's at or before it), or the first.
#[derive(Debug, Clone)]
pub(crate) struct RootPairs {
    by_row: BTreeMap<usize, (usize, usize)>,
    by_time: Vec<(f64, (usize, usize))>,
    first: (usize, usize),
}

impl RootPairs {
    fn of(lowered: &crate::occasions::GroupedStream<'_>, periods: &[usize]) -> Self {
        let pairs: Vec<(f64, usize, (usize, usize))> = lowered
            .events
            .events
            .iter()
            .zip(lowered.groups.iter().zip(periods.iter()))
            .map(|(record, (group, period))| (record.time, record.source_row, (*group, *period)))
            .collect();
        Self {
            by_row: pairs.iter().map(|(_, row, pair)| (*row, *pair)).collect(),
            by_time: pairs.iter().map(|(time, _, pair)| (*time, *pair)).collect(),
            first: (
                lowered.groups.first().copied().unwrap_or(0),
                periods.first().copied().unwrap_or(0),
            ),
        }
    }

    fn pair(&self, root: crate::model_events::ChainRoot) -> (usize, usize) {
        match root {
            crate::model_events::ChainRoot::Start => self.first,
            crate::model_events::ChainRoot::Row(row) => {
                self.by_row.get(&row).copied().unwrap_or(self.first)
            }
            crate::model_events::ChainRoot::Time(time) => {
                let count = self.by_time.partition_point(|(at, _)| *at <= time);
                count
                    .checked_sub(1)
                    .map_or(self.first, |index| self.by_time[index].1)
            }
        }
    }
}

/// Moves `dual`'s derivatives in a window of `block`-wide blocks starting at `prefix` `n` blocks
/// older, as the carried state's are at each switch ([`shift_kappa_blocks`]); refuses, naming
/// `tier`, a nonzero derivative that would leave the window (issue #326, decision gate 4).
fn shift_window(
    dual: &mut SecondOrderDual,
    prefix: usize,
    block: usize,
    window: usize,
    n: usize,
    tier: &str,
) -> Result<()> {
    if n == 0 || block == 0 {
        return Ok(());
    }
    let leaving = prefix..prefix + (n * block).min(window);
    let width = dual.gradient.len();
    let nonzero = leaving.clone().any(|i| {
        dual.gradient[i] != 0.0
            || (0..width).any(|j| dual.hessian[i][j] != 0.0 || dual.hessian[j][i] != 0.0)
    });
    if nonzero {
        return Err(MantraError::Unsupported(format!(
            "a generated event is applied after its {tier} left a truncated derivative scope's \
             window, and its time or value moves with that {tier}'s effects (issue #326); use the \
             full scope or a wider lookahead"
        )));
    }
    for _ in 0..n.min(window / block) {
        shift_kappa_blocks(dual, prefix, block, window);
    }
    Ok(())
}

/// One value-only solve of an occasion-level subject with `watch` shown every accepted step
/// (issue #326): a decision round on the occasion-aware loop, its occasion and period schedules
/// built from `subject` as the round sees it.
pub(crate) fn simulate_subject_ode_occasion_aware_watched(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    latent: &[f64],
    group: &[f64],
    solver: GenericOdeSolverPolicy,
    watch: &mut dyn crate::model_events_detect::DenseStep,
) -> Result<()> {
    let block = model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation("an occasion-aware decision round needs an occasion block".into())
    })?;
    let schedule = crate::occasions::build_subject_schedule(
        block.observed_rule("an occasion-aware decision round")?,
        subject,
    )?;
    let periods = match &model.period_block {
        Some(period) => Some(crate::occasions::build_subject_period_schedule(
            &schedule,
            &period.rule,
            subject,
        )?),
        None => None,
    };
    simulate_subject_ode_occasion_aware_forward_and_group(
        model,
        subject,
        &schedule,
        periods.as_ref(),
        latent,
        group,
        solver,
        None,
        Some(watch),
    )
    .map(|_| ())
}

/// The jumps of a subject's generated events under an occasion-aware loop (issue #194), or `None`
/// for a model that declares no rule: each event is resolved under the occasion and period of the
/// record that triggers its chain, and reaches the solve as a stop and an exact jump. A tie of a
/// generated event with a supplied record, which is where an occasion boundary falls, is refused
/// by name when the schedule is resolved.
#[allow(clippy::too_many_arguments)]
fn occasion_generated_jumps<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    lowered: &crate::occasions::GroupedStream<'_>,
    periods: &[usize],
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    seed_random: &dyn Fn(usize, usize) -> BTreeMap<SemanticId, T>,
    breakpoints: &mut Vec<crate::covariates::SeriesCovariateBreakpoint>,
    solver: GenericOdeSolverPolicy,
    occasion: &crate::model_events_detect::OccasionSolve,
) -> Result<Option<crate::switch_jumps::Jumps<T>>> {
    if model.model_events.is_empty() {
        // A dose the model defers (a lag, a spread, a model-timed infusion) is carried by the
        // jumps too (issue #197).
        if !crate::dose_events::resolves_doses_at_execution(model) {
            return Ok(None);
        }
        return crate::switch_jumps::Jumps::for_occasions(
            model,
            subject,
            None,
            fixed,
            random,
            breakpoints,
        )
        .map(Some);
    }
    let roots = RootPairs::of(lowered, periods);
    let schedule = crate::model_events::resolve_occasion_schedule(
        model,
        subject,
        fixed,
        occasion,
        &|root| {
            let (group, period) = roots.pair(root);
            seed_random(group, period)
        },
        solver,
    )?;
    crate::switch_jumps::Jumps::from_generated(model, subject, schedule, fixed, random, breakpoints)
        .map(Some)
}

/// Queues a dose that a `generic_ode` resolved at its nominal record with a positive lag to be
/// applied at its shifted time (issue #303, Stage 5): its stop and its jump join `jumps`. A loop
/// that carries no jumps refuses it by name, as does a transit input.
fn defer_lagged_dose<T: DualNumber>(
    ode: &CompiledOdeComponent,
    jumps: Option<(
        &mut crate::switch_jumps::Jumps<T>,
        &mut Vec<crate::covariates::SeriesCovariateBreakpoint>,
    )>,
    record: &mantra_data::EventRecord,
    spread: Option<f64>,
    time: &crate::dose_events::EventTime<T>,
    action: crate::dose_events::Action<T>,
) -> Result<()> {
    let Some((jumps, breakpoints)) = jumps else {
        return Err(MantraError::Unsupported(
            "this generic_ode execution path applies model dose_values without a lag only (issue \
#99)"
                .into(),
        ));
    };
    match action_dose_effect(ode, action)? {
        OdeDoseEffect::Jump { index, amount } => match spread {
            Some(width) => {
                jumps.defer_spread_dose(breakpoints, record.time, time, index, amount, width)
            }
            None => jumps.defer_dose(breakpoints, record.source_row, time, index, amount),
        },
        OdeDoseEffect::Transit { .. } => Err(MantraError::Unsupported(
            "a lagged model dose into a transit-dosed generic_ode is not supported: its absorption \
history starts at the dose time (issue #99)"
                .into(),
        )),
        OdeDoseEffect::InflowStart { .. } | OdeDoseEffect::InflowStop { .. } => {
            unreachable!("a lagged instantaneous dose resolves to a bolus or extravascular")
        }
    }
}

/// Queues an infusion whose duration or rate the model supplies (issue #326) as a dose input: its
/// rate (with its derivatives) from `time` to `stop`, through the jumps' input slots. A loop that
/// carries no jumps refuses it by name.
fn defer_model_infusion<T: DualNumber>(
    ode: &CompiledOdeComponent,
    jumps: Option<(
        &mut crate::switch_jumps::Jumps<T>,
        &mut Vec<crate::covariates::SeriesCovariateBreakpoint>,
    )>,
    time: &crate::dose_events::EventTime<T>,
    stop: &crate::dose_events::EventTime<T>,
    start: crate::dose_events::Action<T>,
) -> Result<()> {
    let Some((jumps, breakpoints)) = jumps else {
        return Err(MantraError::Unsupported(
            "this generic_ode execution path does not carry an infusion whose duration or rate \
the model supplies (issues #99, #326)"
                .into(),
        ));
    };
    match action_dose_effect(ode, start)? {
        OdeDoseEffect::InflowStart { index, rate } => {
            jumps.defer_infusion(breakpoints, index, rate, time, stop)
        }
        _ => unreachable!("an infusion's start is an inflow"),
    }
}

/// Applies a dose/infusion event's boundary effect to `state` in place — shared by both of
/// `simulate_subject_ode_forward`'s branches' dose/infusion-fallback cases (both call
/// `solve_ode_segment*` per record there and then need the same mutation applied). A no-op for
/// `is_observation_like` records, but as of #126 neither branch's fallback is ever actually
/// reached with one: every maximal run of observation-like records is consumed by that branch's
/// own run-detection loop first (`solve_ode_run_value_only`/`solve_ode_run`), so this only ever
/// fires for dose/infusion records, alongside `push_forward_value_prediction`'s no-op handling of
/// the same case. `EventKind::Dose` is unreachable because unified doses are lowered before
/// execution.
#[allow(clippy::too_many_arguments)]
fn apply_ode_boundary_effect<'a>(
    ode: &CompiledOdeComponent,
    model: &ExecutableModelPlan,
    initial: &crate::initial_state::InitialState<ForwardValue>,
    dimension: usize,
    state: &mut OdeState,
    record: &'a mantra_data::EventRecord,
    scheduler: Option<crate::dose_events::DoseSite<'_, 'a, ForwardValue>>,
    jumps: Option<(
        &mut crate::switch_jumps::Jumps<ForwardValue>,
        &mut Vec<crate::covariates::SeriesCovariateBreakpoint>,
    )>,
) -> Result<()> {
    let table = model.kernel.route_table();
    match record.event {
        // A state start (issue #303) carries no action: the state already begins at its time.
        EventKind::StateStart => Ok(()),
        EventKind::Dose { .. } => {
            // Only reached for a model with `dose_values`, whose nominal doses are resolved here
            // against the pre-dose amounts (issue #99); the callers that cannot resolve pass no
            // scheduler and are rejected upstream.
            let scheduler = scheduler.ok_or_else(|| {
                MantraError::Unsupported(
                    "this generic_ode execution path does not resolve model dose_values (issue #99)"
                        .into(),
                )
            })?;
            let resolved = crate::dose_events::resolve_now_or_later_in(
                scheduler,
                record,
                &mut || crate::dose_events::amounts_by_name(&ode.compartments, &state.compartments),
                &table,
            )?;
            let action = match resolved {
                crate::dose_events::Resolved::Now(action) => action,
                crate::dose_events::Resolved::Later { time, action } => {
                    let spread = crate::switch_jumps::lag_spread(model, record);
                    return defer_lagged_dose(ode, jumps, record, spread, &time, action);
                }
                crate::dose_events::Resolved::Infusion { time, stop, start } => {
                    return defer_model_infusion(ode, jumps, &time, &stop, start);
                }
            };
            match action_dose_effect(ode, action)? {
                OdeDoseEffect::Jump { index, amount } => {
                    state.compartments[index] = state.compartments[index].add(&amount);
                }
                OdeDoseEffect::Transit { amount } => {
                    state.transit_history.push((record.time, amount.value));
                }
                OdeDoseEffect::InflowStart { .. } | OdeDoseEffect::InflowStop { .. } => {
                    unreachable!(
                        "a nominal instantaneous dose resolves to a bolus or extravascular"
                    )
                }
            }
            Ok(())
        }
        EventKind::SeriesEvent { .. }
        | EventKind::CovariateValue { .. }
        | EventKind::CalendarOrigin { .. }
        | EventKind::CovariateMeasurement { .. }
        | EventKind::OccasionSwitch { .. } => {
            unreachable!(
                "unified doses, series events, and occasion switches are lowered before execution"
            )
        }
        EventKind::Reset { ref compartments } => {
            // A component with a transit input keeps a dose history that is pure superposition
            // with no persistent state, exactly like `transit_absorption_linear`'s own reset
            // rule: only the empty-list (full) reset is exact, and it discards the whole history.
            if has_transit(ode) {
                if !compartments.is_empty() {
                    return Err(MantraError::Unsupported(
                        "a transit-dosed generic_ode supports only a reset of every compartment \
(no compartment names): absorption-history state cannot be partially reset (issue #93, mirroring \
transit_absorption_linear's own rule)"
                            .into(),
                    ));
                }
                state.transit_history.clear();
            }
            for index in crate::initial_state::reset_indices(model, compartments)? {
                state.compartments[index] = crate::initial_state::amount_or_zero(
                    initial.at_reset(record.time),
                    index,
                    dimension,
                );
            }
            Ok(())
        }
        EventKind::BolusDose { .. }
        | EventKind::ExtravascularDose { .. }
        | EventKind::InfusionStart { .. }
        | EventKind::InfusionStop { .. } => {
            match static_dose_effect(ode, &record.event)?.expect("a dose record has an effect") {
                OdeDoseEffect::Jump { index, amount } => {
                    state.compartments[index] =
                        state.compartments[index].add(&ForwardValue::constant(amount, dimension));
                }
                OdeDoseEffect::Transit { amount } => {
                    state.transit_history.push((record.time, amount));
                }
                OdeDoseEffect::InflowStart { index, rate } => {
                    state.infusion_rates[index] += rate;
                }
                OdeDoseEffect::InflowStop { index, rate } => {
                    if state.infusion_rates[index] + 1e-12 < rate {
                        return Err(MantraError::Validation(
                            "infusion stop exceeds active rate".into(),
                        ));
                    }
                    state.infusion_rates[index] = (state.infusion_rates[index] - rate).max(0.0);
                }
            }
            Ok(())
        }
        EventKind::Observation { .. }
        | EventKind::CensoredObservation { .. }
        | EventKind::AggregateObservation { .. }
        | EventKind::MissingObservation
        | EventKind::ExcludedObservation { .. } => Ok(()),
        // A trajectory probe (issue #64) carries no state action, exactly like an observation
        // record: it never mutates compartment state, only reads it elsewhere.
        EventKind::AnalysisProbe { .. } => Ok(()),
    }
}

/// Routes a value-only observation-like record: an `EventKind::AnalysisProbe` (issue #64) pushes
/// an internal `TrajectoryPoint` reading the endpoint's compartment exactly as an observation of
/// that endpoint would, never a `Prediction`; every other record takes the ordinary path.
#[allow(clippy::too_many_arguments)]
fn push_value_prediction_or_probe(
    predictions: &mut Vec<(Prediction, ForwardValue)>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    subject: &SubjectEvents,
    record: &mantra_data::EventRecord,
    state: &OdeState,
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
) -> Result<()> {
    if let EventKind::AnalysisProbe { side } = &record.event {
        let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
        if let Some(sink) = probes {
            let observed =
                endpoint_prediction(model, endpoint, &state.compartments, fixed, random)?;
            sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                time: record.time,
                amounts: None,
                endpoint,
                value: observed.value,
                gradient: observed.derivatives,
                side: *side,
                state: (!matches!(
                    generic_ode_kernel(model)?.dosing,
                    CompiledGenericOdeDosing::Transit { .. }
                ))
                .then(|| state.compartments.iter().map(|c| c.value).collect()),
                generator: None,
            });
        }
        return Ok(());
    }
    push_forward_value_prediction(predictions, subject, record, state, model, fixed, random)
}

/// Shared prediction-push logic for every observation-like `EventKind`, the `ForwardValue` sibling
/// of `push_observation_prediction` (this file's own "duplicate rather than genericize"
/// convention — see `solve_ode_segment_value_only`'s doc comment). Called for both
/// `value_only`/dose-boundary per-record solves and run-batched observation solves in
/// `simulate_subject_ode_forward`, since both need the identical four-way match.
fn push_forward_value_prediction(
    predictions: &mut Vec<(Prediction, ForwardValue)>,
    subject: &SubjectEvents,
    record: &mantra_data::EventRecord,
    state: &OdeState,
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
) -> Result<()> {
    let (record_state, observation, lloq, uloq, exclusion_reason) = match &record.event {
        EventKind::Observation { value } => (
            PredictionRecordState::Observed,
            Some(*value),
            None,
            None,
            None,
        ),
        EventKind::CensoredObservation { lloq, uloq, .. } => {
            (PredictionRecordState::Censored, None, *lloq, *uloq, None)
        }
        EventKind::AggregateObservation {
            value, lloq, uloq, ..
        } => (PredictionRecordState::Aggregate, *value, *lloq, *uloq, None),
        EventKind::MissingObservation => (PredictionRecordState::Missing, None, None, None, None),
        EventKind::ExcludedObservation { value, reason } => (
            PredictionRecordState::Excluded,
            *value,
            None,
            None,
            Some(reason.clone()),
        ),
        // A dose/infusion record still reaches this function on the `value_only`/dose-boundary
        // per-record path above, which pushes no prediction for it.
        EventKind::Dose { .. }
        | EventKind::BolusDose { .. }
        | EventKind::ExtravascularDose { .. }
        | EventKind::InfusionStart { .. }
        | EventKind::InfusionStop { .. }
        | EventKind::Reset { .. }
        | EventKind::StateStart => return Ok(()),
        EventKind::SeriesEvent { .. }
        | EventKind::CovariateValue { .. }
        | EventKind::CalendarOrigin { .. }
        | EventKind::CovariateMeasurement { .. }
        | EventKind::OccasionSwitch { .. } => {
            unreachable!("series events and occasion switches are lowered before execution")
        }
        // TODO(issue #64 stage 1): a probe pushes an internal `TrajectoryPoint`, never a
        // `Prediction` — the caller diverts to that separate path before reaching this shared
        // prediction-push helper, once `derived_metrics::probe` wiring lands.
        EventKind::AnalysisProbe { .. } => {
            unreachable!("analysis probes never push a Prediction through this helper")
        }
    };
    let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
    let dual = endpoint_prediction(model, endpoint, &state.compartments, fixed, random)?;
    let read = read_record_state(
        model,
        endpoint,
        &state.compartments,
        crate::CarriedState::First,
    )?;
    predictions.push((
        Prediction {
            record_values: Default::default(),
            state: read,
            clocks: None,
            subject: subject.subject.clone(),
            time: record.time,
            source_row: record.source_row,
            endpoint,
            prediction: dual.value,
            record_state,
            observation,
            lloq,
            uloq,
            exclusion_reason,
            lag: None,
            summary: None,
        },
        dual,
    ));
    Ok(())
}

/// Packs a `ForwardValue` into a flat `[value, derivatives(dimension)]` chunk — the augmented
/// diffsol state representation `solve_ode_segment`/`solve_ode_run`'s `Rodas4` arm integrates with
/// diffsol's *plain* (non-`_sens`) solver, since Rodas4 has no `OdeSolverMethod` impl to hand
/// diffsol's own `bdf_sens`/`esdirk34_sens`/`tsit45_sens`-style sensitivity augmentation to (issue
/// #137 phase 4's mandatory investigation found no such trait support — see `rodas4.rs`'s module
/// doc). Same per-compartment packing convention as `pack_second_order`, one order lower. Round-
/// trips exactly with `unpack_first_order`.
fn pack_first_order(dual: &ForwardValue) -> Vec<f64> {
    let mut packed = Vec::with_capacity(first_order_chunk_len(dual.derivatives.len()));
    packed.push(dual.value);
    packed.extend_from_slice(&dual.derivatives);
    packed
}

/// Inverse of `pack_first_order`: `chunk` must be exactly one compartment's
/// `first_order_chunk_len(dimension)`-long slice.
fn unpack_first_order(chunk: &[f64], dimension: usize) -> ForwardValue {
    ForwardValue {
        value: chunk[0],
        derivatives: chunk[1..1 + dimension].to_vec(),
    }
}

/// Per-entry absolute tolerance of a packed augmented state of `augmented_len / chunk_len`
/// compartments (issue #256, gate C): the value slot of each compartment (offset 0 of its chunk, as
/// `pack_second_order` and `HigherOrderDual::pack_into` lay it out) keeps `tolerances.atol`, every
/// derivative slot gets `tolerances.deriv_atol()`. With a factor of 1 this is the uniform vector
/// every solve used before the factor existed.
/// A state named in `tolerances.state_atol` (issue #34) takes its own value in place of `atol`,
/// on its value slot and, times the factor, on its derivative slots.
fn augmented_atol(
    tolerances: GenericOdeTolerances,
    compartments: &[SemanticId],
    augmented_len: usize,
    chunk_len: usize,
) -> Result<Vec<f64>> {
    let atol =
        tolerances.atol_for_packed_states(compartments, chunk_len, tolerances.deriv_atol_factor)?;
    debug_assert_eq!(atol.len(), augmented_len);
    Ok(atol)
}

/// Number of scalars one compartment's `ForwardValue` occupies in the packed augmented state:
/// `1` (value) + `dimension` (first-order derivatives).
fn first_order_chunk_len(dimension: usize) -> usize {
    1 + dimension
}

fn augmented_first_order_len(n_compartments: usize, dimension: usize) -> usize {
    n_compartments * first_order_chunk_len(dimension)
}

/// One diffsol solve advancing `state` by `target - state.time`, computing a `k`-direction
/// first-order forward Jacobian-vector product (issue #128) via the same augmented-state design as
/// `solve_ode_segment_second_order`, one order lower: each compartment's `ForwardValue` (value plus
/// `k` caller-chosen directional derivatives, from `seed_fixed_and_random_directional`) is packed
/// into diffsol's plain (non-`_sens`) state vector via `pack_first_order`/`unpack_first_order`, and
/// `ExecutableModelPlan::ode_derivative_forward::<ForwardValue>` produces the augmented system's RHS
/// directly from the pre-seeded `fixed`/`random` — diffsol never probes a parameter direction
/// itself, unlike `solve_ode_segment`'s diffsol-native `sens` closure. This is what lets `k` be
/// smaller than `fixed_parameter_ids.len() + eta_ids.len()`: diffsol's own `_sens` API always
/// integrates one sensitivity vector per parameter (`solve_ode_segment`'s doc comment), with no
/// evidence it accepts fewer directions than parameters.
///
/// The Newton `jac` closure is the identical block-diagonal, order-broadcast state-Jacobian
/// preconditioner `solve_ode_segment_second_order` uses (see that function's doc comment for the
/// correctness argument): the residual `rhs` above is always exact, so an approximate Jacobian only
/// affects Newton's convergence rate, not the root it converges to.
#[allow(clippy::too_many_arguments)]
fn solve_ode_segment_directional(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeState,
    target: f64,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
    // The derivative of the constant infusion forcing in each tangent column (issue #66 stage 3),
    // per compartment (issue #259: a route set can infuse several): empty unless a decision seeds
    // an infusion's rate. Entry `i` is the `dr/dv` of the inflow into compartment `i`.
    forcing_gradient: &[Vec<f64>],
    // Issue #66: the decision tangents of a `Transit`-dosed component's dose history, parallel to
    // `state.transit_history`. `Some` only from the decision probes; every other caller passes
    // `None` and a transit-dosed component stays an explicit `Unsupported` there.
    transit_tangents: Option<&[(Vec<f64>, Vec<f64>)]>,
) -> Result<OdeState> {
    if method == GenericOdeSolverMethod::Auto {
        return solve_with_auto_fallback(method, |m| {
            solve_ode_segment_directional(
                ode,
                plan,
                state,
                target,
                fixed,
                random,
                m,
                tolerances,
                forcing_gradient,
                transit_tangents,
            )
        });
    }
    let dt = target - state.time;
    if dt < 0.0 {
        return Err(MantraError::Validation(
            "events are not time ordered".into(),
        ));
    }
    if dt == 0.0 {
        return Ok(state.clone());
    }

    let n = ode.compartments.len();
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());
    let chunk_len = first_order_chunk_len(dimension);
    let augmented_len = augmented_first_order_len(n, dimension);

    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    for compartment in &state.compartments {
        if !compartment.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite state passed to the generic_ode solver".into(),
            ));
        }
    }

    // Only the decision probes carry transit tangents; every other caller keeps a component with
    // a transit input an explicit `Unsupported`.
    if transit_tangents.is_none() {
        require_no_transit(ode)?;
    }
    let transit_index = transit_target_index(ode);

    let y0_packed: Vec<f64> = state
        .compartments
        .iter()
        .flat_map(pack_first_order)
        .collect();

    let compartment_ids = ode.compartments.clone();
    let infusion_rates = state.infusion_rates.clone();
    let transit_history = state.transit_history.clone();

    let rhs_plan = plan.clone();
    let rhs_compartments = compartment_ids.clone();
    let rhs_fixed = fixed.clone();
    let rhs_random = random.clone();
    let rhs_forcing = forcing_gradient.to_vec();
    // The transit input forcing and its decision tangent, resolved once per segment (issue #66).
    let transit_setup = match transit_tangents {
        Some(tangents) => {
            let values = resolve_generic_ode_transit_values(ode, plan, fixed, random)?;
            let fixed_plain: BTreeMap<SemanticId, f64> = fixed
                .iter()
                .map(|(id, value)| (id.clone(), value.value))
                .collect();
            let random_plain: BTreeMap<SemanticId, f64> = random
                .iter()
                .map(|(id, value)| (id.clone(), value.value))
                .collect();
            let cutoff = generic_ode_transit_dt_cutoff(ode, plan, &fixed_plain, &random_plain)?;
            Some((values, tangents.to_vec(), cutoff))
        }
        None => None,
    };
    let transit_values_cell = transit_setup
        .as_ref()
        .and_then(|(values, _, _)| values.clone());
    let rhs_transit_history = transit_history.clone();
    let segment_start = state.time;
    let rhs_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let rhs_infusion_rates = infusion_rates.clone();
    let rhs = move |x: &V, _p: &V, time: f64, y: &mut V| {
        let state_map: BTreeMap<SemanticId, ForwardValue> = rhs_compartments
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let base = i * chunk_len;
                let chunk: Vec<f64> = (0..chunk_len).map(|k| x[base + k]).collect();
                (id.clone(), unpack_first_order(&chunk, dimension))
            })
            .collect();
        let mut scratch = rhs_scratch.borrow_mut();
        let ok = tape_forward(&rhs_plan, &rhs_fixed, &rhs_random, &state_map, &mut scratch).is_ok();
        for i in 0..n {
            let derivative = if ok {
                rhs_plan.ode_tape_compartment(&scratch, i).ok()
            } else {
                None
            }
            .cloned()
            .unwrap_or_else(|| ForwardValue {
                value: f64::NAN,
                derivatives: vec![f64::NAN; dimension],
            });
            let mut packed = pack_first_order(&derivative);
            packed[0] += rhs_infusion_rates[i];
            if let Some(gradients) = rhs_forcing.get(i) {
                for (column, gradient) in gradients.iter().enumerate() {
                    packed[1 + column] += gradient;
                }
            }
            if Some(i) == transit_index {
                if let Some((Some(values), tangents, cutoff)) = &transit_setup {
                    let at = segment_start + time;
                    let value = sum_transit_forcing(
                        &transit_values_cell,
                        dimension,
                        &rhs_transit_history,
                        *cutoff,
                        at,
                    );
                    let tangent = transit_tangent_forcing(
                        values,
                        &rhs_transit_history,
                        tangents,
                        *cutoff,
                        at,
                        dimension,
                    );
                    match (value, tangent) {
                        (Ok(value), Ok(tangent)) => {
                            packed[0] += value.value;
                            for (column, forcing) in tangent.iter().enumerate() {
                                packed[1 + column] += forcing;
                            }
                        }
                        _ => packed.iter_mut().for_each(|entry| *entry = f64::NAN),
                    }
                }
            }
            let base = i * chunk_len;
            for (k, value) in packed.into_iter().enumerate() {
                y[base + k] = value;
            }
        }
    };

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`v`, so build once.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let jac_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let jac_state = RefCell::new(state_leaf_template(&jac_compartments, 1));
    let jac = move |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        telemetry::record_directional_jac_closure_call();
        for slot in 0..chunk_len {
            if (0..n).all(|i| v[i * chunk_len + slot] == 0.0) {
                for i in 0..n {
                    y[i * chunk_len + slot] = 0.0;
                }
                continue;
            }
            let mut state_map = jac_state.borrow_mut();
            for (i, id) in jac_compartments.iter().enumerate() {
                let base = i * chunk_len;
                set_state_leaf(&mut state_map, id, x[base], Some(v[base + slot]));
            }
            let mut scratch = jac_scratch.borrow_mut();
            let ok =
                tape_forward(&jac_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok();
            for i in 0..n {
                let base = i * chunk_len;
                y[base + slot] = if ok {
                    jac_plan
                        .ode_tape_compartment(&scratch, i)
                        .map(|value| value.derivatives[0])
                        .unwrap_or(f64::NAN)
                } else {
                    f64::NAN
                };
            }
        }
    };

    let y0_packed_for_init = y0_packed.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for (i, value) in y0_packed_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };

    let rtol = tolerances.rtol;

    let extract = |y: &V| -> Vec<ForwardValue> {
        (0..n)
            .map(|i| {
                let base = i * chunk_len;
                let chunk: Vec<f64> = (0..chunk_len).map(|k| y[base + k]).collect();
                unpack_first_order(&chunk, dimension)
            })
            .collect()
    };

    let construction_started = std::time::Instant::now();
    let mut problem = OdeBuilder::<M>::new()
        .rtol(rtol)
        .atol(tolerances.atol_for_packed_states(&ode.compartments, chunk_len, 1.0)?)
        .rhs_implicit(rhs, jac)
        .init(init, augmented_len)
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;
    generic_ode_solver_options(&mut problem, method, tolerances.step_budget);

    // Issue #130 Phase 1: shares one `f_y` factorization across every augmented slot instead of
    // diffsol factoring the whole `augmented_len`-square block-diagonal matrix (see
    // `crate::shared_block_solver`). Held for the whole match: harmless for the `Tsit45`/`Rodas4`
    // arms below, which never construct a `SharedBlockDenseLS`.
    let _shared_block_layout_guard =
        SharedBlockLayoutGuard::new(n, chunk_len, vec![Vec::new(); chunk_len]);
    let compartments = match method {
        GenericOdeSolverMethod::Auto => return Err(auto_method_unsupported()),
        GenericOdeSolverMethod::Bdf => {
            let mut solver = problem.bdf::<SharedBlockDenseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    false,
                ),
                telemetry::SolveOrder::Directional,
                augmented_len,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Esdirk34 => {
            let mut solver = problem.esdirk34::<SharedBlockDenseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    false,
                ),
                telemetry::SolveOrder::Directional,
                augmented_len,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Tsit45 => {
            let mut solver = problem.tsit45().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    false,
                ),
                telemetry::SolveOrder::Directional,
                augmented_len,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Rodas4 => {
            let rhs_op = problem.eqn().rhs();
            let ctx = *rhs_op.context();
            let mut y0_v = V::zeros(augmented_len, ctx);
            for (i, value) in y0_packed.iter().enumerate() {
                y0_v.set_index(i, *value);
            }
            let results = crate::rodas4::drive_rodas4_run::<_, LS>(
                &rhs_op,
                augmented_len,
                y0_v,
                state.time,
                &[target],
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                chunk_len,
                n,
                telemetry::SolveOrder::Directional,
                false,
                tolerances.step_budget,
            )?;
            extract(&results[0])
        }
        GenericOdeSolverMethod::Rodas4Jet => return Err(rodas4_jet_unimplemented_order()),
        GenericOdeSolverMethod::Tsit45Jet | GenericOdeSolverMethod::Vern7Jet => {
            return Err(tsit45_jet_directional_unsupported(method))
        }
    };

    Ok(OdeState {
        compartments,
        infusion_rates: infusion_rates.clone(),
        transit_history: transit_history.clone(),
        time: target,
    })
}

/// Batches every consecutive no-discontinuity target into ONE continuous diffsol integration
/// instead of one independent `solve_ode_segment_directional` call per target — the directional-JVP
/// sibling of `solve_ode_run_second_order`, packed via `pack_first_order`/`unpack_first_order`
/// instead of the second-order symmetric packing.
#[allow(clippy::too_many_arguments)]
fn solve_ode_run_directional(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeState,
    targets: &[f64],
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
) -> Result<Vec<OdeState>> {
    if method == GenericOdeSolverMethod::Auto {
        return solve_with_auto_fallback(method, |m| {
            solve_ode_run_directional(ode, plan, state, targets, fixed, random, m, tolerances)
        });
    }
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    for &t in targets {
        if t < state.time {
            return Err(MantraError::Validation(
                "events are not time ordered".into(),
            ));
        }
    }
    let base_time = state.time;
    let last_dt = targets.last().copied().unwrap_or(base_time) - base_time;
    if last_dt == 0.0 {
        return Ok(targets.iter().map(|_| state.clone()).collect());
    }

    let n = ode.compartments.len();
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());
    let chunk_len = first_order_chunk_len(dimension);
    let augmented_len = augmented_first_order_len(n, dimension);

    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    for compartment in &state.compartments {
        if !compartment.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite state passed to the generic_ode solver".into(),
            ));
        }
    }

    require_no_transit(ode)?;

    let y0_packed: Vec<f64> = state
        .compartments
        .iter()
        .flat_map(pack_first_order)
        .collect();

    let compartment_ids = ode.compartments.clone();
    let infusion_rates = state.infusion_rates.clone();
    let transit_history = state.transit_history.clone();

    let rhs_plan = plan.clone();
    let rhs_compartments = compartment_ids.clone();
    let rhs_fixed = fixed.clone();
    let rhs_random = random.clone();
    let rhs_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let rhs_infusion_rates = infusion_rates.clone();
    let rhs = move |x: &V, _p: &V, _t: f64, y: &mut V| {
        let state_map: BTreeMap<SemanticId, ForwardValue> = rhs_compartments
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let base = i * chunk_len;
                let chunk: Vec<f64> = (0..chunk_len).map(|k| x[base + k]).collect();
                (id.clone(), unpack_first_order(&chunk, dimension))
            })
            .collect();
        let mut scratch = rhs_scratch.borrow_mut();
        let ok = tape_forward(&rhs_plan, &rhs_fixed, &rhs_random, &state_map, &mut scratch).is_ok();
        for i in 0..n {
            let derivative = if ok {
                rhs_plan.ode_tape_compartment(&scratch, i).ok()
            } else {
                None
            }
            .cloned()
            .unwrap_or_else(|| ForwardValue {
                value: f64::NAN,
                derivatives: vec![f64::NAN; dimension],
            });
            let mut packed = pack_first_order(&derivative);
            packed[0] += rhs_infusion_rates[i];
            let base = i * chunk_len;
            for (k, value) in packed.into_iter().enumerate() {
                y[base + k] = value;
            }
        }
    };

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`v`, so build once.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let jac_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let jac_state = RefCell::new(state_leaf_template(&jac_compartments, 1));
    let jac = move |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        telemetry::record_directional_jac_closure_call();
        for slot in 0..chunk_len {
            if (0..n).all(|i| v[i * chunk_len + slot] == 0.0) {
                for i in 0..n {
                    y[i * chunk_len + slot] = 0.0;
                }
                continue;
            }
            let mut state_map = jac_state.borrow_mut();
            for (i, id) in jac_compartments.iter().enumerate() {
                let base = i * chunk_len;
                set_state_leaf(&mut state_map, id, x[base], Some(v[base + slot]));
            }
            let mut scratch = jac_scratch.borrow_mut();
            let ok =
                tape_forward(&jac_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok();
            for i in 0..n {
                let base = i * chunk_len;
                y[base + slot] = if ok {
                    jac_plan
                        .ode_tape_compartment(&scratch, i)
                        .map(|value| value.derivatives[0])
                        .unwrap_or(f64::NAN)
                } else {
                    f64::NAN
                };
            }
        }
    };

    let y0_packed_for_init = y0_packed.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for (i, value) in y0_packed_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };

    let rtol = tolerances.rtol;

    let extract = |y: &V, time: f64| -> OdeState {
        let mut compartments = Vec::with_capacity(n);
        for i in 0..n {
            let base = i * chunk_len;
            let chunk: Vec<f64> = (0..chunk_len).map(|k| y[base + k]).collect();
            compartments.push(unpack_first_order(&chunk, dimension));
        }
        OdeState {
            compartments,
            infusion_rates: infusion_rates.clone(),
            transit_history: transit_history.clone(),
            time,
        }
    };

    let mut results: Vec<OdeState> = Vec::with_capacity(targets.len());
    let mut next_idx = 0usize;
    while next_idx < targets.len() && targets[next_idx] == base_time {
        results.push(state.clone());
        next_idx += 1;
    }
    if next_idx == targets.len() {
        return Ok(results);
    }
    let remaining_targets = &targets[next_idx..];

    let construction_started = std::time::Instant::now();
    let mut problem = OdeBuilder::<M>::new()
        .rtol(rtol)
        .atol(tolerances.atol_for_packed_states(&ode.compartments, chunk_len, 1.0)?)
        .rhs_implicit(rhs, jac)
        .init(init, augmented_len)
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;
    generic_ode_solver_options(&mut problem, method, tolerances.step_budget);

    // Issue #130 Phase 1: see `solve_ode_segment_directional`'s identical guard for rationale.
    let _shared_block_layout_guard =
        SharedBlockLayoutGuard::new(n, chunk_len, vec![Vec::new(); chunk_len]);
    match method {
        GenericOdeSolverMethod::Auto => return Err(auto_method_unsupported()),
        GenericOdeSolverMethod::Bdf => {
            let mut solver = problem.bdf::<SharedBlockDenseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                ),
                telemetry::SolveOrder::Directional,
                augmented_len,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Esdirk34 => {
            let mut solver = problem.esdirk34::<SharedBlockDenseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                ),
                telemetry::SolveOrder::Directional,
                augmented_len,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Tsit45 => {
            let mut solver = problem.tsit45().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                ),
                telemetry::SolveOrder::Directional,
                augmented_len,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Rodas4 => {
            let rhs_op = problem.eqn().rhs();
            let ctx = *rhs_op.context();
            let mut y0_v = V::zeros(augmented_len, ctx);
            for (i, value) in y0_packed.iter().enumerate() {
                y0_v.set_index(i, *value);
            }
            let raw = crate::rodas4::drive_rodas4_run::<_, LS>(
                &rhs_op,
                augmented_len,
                y0_v,
                base_time,
                remaining_targets,
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                chunk_len,
                n,
                telemetry::SolveOrder::Directional,
                false,
                tolerances.step_budget,
            )?;
            results.extend(
                raw.iter()
                    .zip(remaining_targets)
                    .map(|(y, &time)| extract(y, time)),
            );
        }
        GenericOdeSolverMethod::Rodas4Jet => return Err(rodas4_jet_unimplemented_order()),
        GenericOdeSolverMethod::Tsit45Jet | GenericOdeSolverMethod::Vern7Jet => {
            return Err(tsit45_jet_directional_unsupported(method))
        }
    }

    Ok(results)
}

/// The directional-JVP sibling of `simulate_subject_ode_forward` (issue #128): drives
/// `solve_ode_segment_directional`/`solve_ode_run_directional` instead of `solve_ode_segment`/
/// `solve_ode_run`, over `fixed`/`random` already seeded with `k` caller-chosen directions by
/// `seed_fixed_and_random_directional` rather than the full parameter-count standard basis. Event
/// batching and boundary-effect application are identical to (and reused from) the first-order
/// path — both are dimension-generic and read `dimension` from the seeded `ForwardValue`s'
/// `derivatives.len()`, not from `fixed_parameter_ids.len() + eta_ids.len()`.
pub(crate) fn simulate_subject_ode_forward_directional(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<(Prediction, ForwardValue)>> {
    // A model whose doses resolve at execution (model `dose_values`, issue #197) runs on the
    // scheduler: a dose that reads the state, a model lag's moving instant, a rate or a stop that
    // moves with the parameters.
    if crate::dose_events::resolves_doses_at_execution(model) {
        if matches!(
            generic_ode_kernel(model)?.dosing,
            CompiledGenericOdeDosing::Transit { .. }
        ) {
            return Err(MantraError::Unsupported(
                "simulate_subject_ode_forward_directional does not resolve doses into a \
transit-dosed generic_ode (issue #93)"
                    .into(),
            ));
        }
        if model.model.has_lag_spread() {
            return Err(MantraError::Unsupported(
                "simulate_subject_ode_forward_directional does not carry a spread dose's input, \
which changes with time between events (issue #303); the forward first-order pass does"
                    .into(),
            ));
        }
        // A dose input's slope reads the event time; nothing here spreads a dose, so it is zero.
        let mut at = fixed.clone();
        if model.reads_time {
            let width = fixed
                .values()
                .next()
                .map_or(0, |value| value.derivatives.len());
            at.entry(mantra_model::time_leaf_synthetic_id())
                .or_insert_with(|| ForwardValue::constant(0.0, width));
        }
        let mut predictions = Vec::new();
        simulate_subject_ode_scheduled_directional(
            model,
            subject,
            &at,
            random,
            solver,
            None,
            Some(&mut predictions),
        )?;
        crate::record_data::attach_record_data(
            model,
            subject,
            predictions.iter_mut().map(|(prediction, _)| prediction),
        )?;
        return Ok(predictions);
    }
    let ode = generic_ode_kernel(model)?;
    require_bound_covariates(model, fixed)?;
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());
    let n = ode.compartments.len();
    check_endpoint_readouts(model)?;

    let plan = Rc::new(model.clone());
    // Declared baseline (issue #105); a reset event reseeds from the same values.
    let initial = crate::initial_state::InitialState::evaluate(model, subject, |time| {
        model.initial_state_forward(fixed, random, dimension, time)
    })?;
    let mut state = OdeState {
        compartments: (0..n)
            .map(|index| crate::initial_state::amount_or_zero(initial.at_start(), index, dimension))
            .collect(),
        infusion_rates: vec![0.0; n],
        transit_history: Vec::new(),
        time: subject.state_start(),
    };
    let mut predictions = Vec::new();
    let lowered = crate::dose_events::lowered_events(subject)?;

    let events = &lowered.events;
    let mut i = 0usize;
    while i < events.len() {
        let run_start = i;
        while i < events.len() && is_observation_like(&events[i].event) {
            i += 1;
        }
        if i > run_start {
            let targets: Vec<f64> = events[run_start..i].iter().map(|r| r.time).collect();
            let run_states = solve_ode_run_directional(
                ode,
                &plan,
                &state,
                &targets,
                fixed,
                random,
                solver.first_order,
                Integration::of(&solver)?,
            )?;
            for (record, run_state) in events[run_start..i].iter().zip(run_states) {
                state = run_state;
                push_forward_value_prediction(
                    &mut predictions,
                    subject,
                    record,
                    &state,
                    model,
                    fixed,
                    random,
                )?;
            }
            continue;
        }

        let record = &events[i];
        state = solve_ode_segment_directional(
            ode,
            &plan,
            &state,
            record.time,
            fixed,
            random,
            solver.first_order,
            Integration::of(&solver)?,
            &[],
            None,
        )?;
        apply_ode_boundary_effect(
            ode, model, &initial, dimension, &mut state, record, None, None,
        )?;
        i += 1;
    }
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions)
}

/// The right-hand side `f(y) + r` (the per-compartment inflows `r`) at plain values (no derivative columns), for the
/// event-boundary corrections of [`simulate_subject_ode_decision_probes`].
fn ode_rhs_values(
    plan: &ExecutableModelPlan,
    ode: &CompiledOdeComponent,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    compartments: &[ForwardValue],
    infusion_rates: &[f64],
) -> Result<Vec<f64>> {
    let constant =
        |map: &BTreeMap<SemanticId, ForwardValue>| -> BTreeMap<SemanticId, ForwardValue> {
            map.iter()
                .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 0)))
                .collect()
        };
    let state: BTreeMap<SemanticId, ForwardValue> = ode
        .compartments
        .iter()
        .cloned()
        .zip(
            compartments
                .iter()
                .map(|compartment| ForwardValue::constant(compartment.value, 0)),
        )
        .collect();
    let mut scratch = Vec::new();
    plan.ode_tape_forward(&constant(fixed), &constant(random), &state, &mut scratch)?;
    (0..ode.compartments.len())
        .map(|index| {
            let value = plan.ode_tape_compartment(&scratch, index)?.value;
            Ok(value + infusion_rates[index])
        })
        .collect()
}

/// Trajectory probes of a decision-seeded plan on a `Direct`-dosed `generic_ode` component
/// (issue #66 stage 3): the decision block rides the first-order tangent columns of the
/// directional solver, and the scheduler resolves every dose (lag, infusion stop, moved nominal
/// time) with derivative-carrying event times.
///
/// # Event-boundary calculus
///
/// Between events the tangent columns hold `P = dS/dδ` at *fixed* time. An event at a time
/// `t_j(δ)` that a decision moves (`t' = dt_j/dδ`) changes the state's total derivative along the
/// moving boundary, `D = P + f t'`, and the action's own jump adds `dA`; the partial at fixed time
/// afterwards is `P⁺ = P + (f⁻ − f⁺) t' + dA e_dose`, with `f⁻`/`f⁺` the right-hand side before and
/// after the action. A moved infusion's rate adds the constant forcing derivative `dr` to the
/// dosed compartment's tangent columns for as long as it runs (`forcing_gradient`).
pub(crate) fn simulate_subject_ode_decision_probes(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    solver: GenericOdeSolverPolicy,
    probes: &mut Vec<crate::derived_metrics::probe::TrajectoryPoint>,
) -> Result<()> {
    crate::reject_time_varying_inputs(model, "decision sensitivities on a generic_ode component")?;
    simulate_subject_ode_scheduled_directional(
        model,
        subject,
        fixed,
        random,
        solver,
        Some(probes),
        None,
    )
}

/// The directional solve of a `generic_ode` subject whose doses its scheduler resolves (issue
/// #197): the loop of [`simulate_subject_ode_decision_probes`] (its event-boundary calculus, the
/// moving instants of a model lag or a model-timed infusion's end, the forcing derivative of a
/// rate that depends on the parameters), answering the subject's probes into `probes` and its
/// observation-class records into `predictions`.
fn simulate_subject_ode_scheduled_directional(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    solver: GenericOdeSolverPolicy,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    mut predictions: Option<&mut Vec<(Prediction, ForwardValue)>>,
) -> Result<()> {
    let ode = generic_ode_kernel(model)?;
    require_bound_covariates(model, fixed)?;
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());
    let n = ode.compartments.len();
    let plan = Rc::new(model.clone());
    let initial = crate::initial_state::InitialState::evaluate(model, subject, |time| {
        model.initial_state_forward(fixed, random, dimension, time)
    })?;
    let mut state = OdeState {
        compartments: (0..n)
            .map(|index| crate::initial_state::amount_or_zero(initial.at_start(), index, dimension))
            .collect(),
        infusion_rates: vec![0.0; n],
        transit_history: Vec::new(),
        time: subject.state_start(),
    };
    let mut forcing = vec![vec![0.0; dimension]; n];
    // `Transit` dosing (issue #66): every dose appends to the history, whose tangent columns are
    // `(d amount, d start)` per decision coordinate; the forcing they induce is time-varying, so
    // the solver evaluates it inside the right-hand side (`transit_tangent_forcing`).
    let is_transit = matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. });
    let transit_shape = if is_transit {
        Some(
            model
                .generic_ode_transit_values_forward(fixed, random)?
                .transit_shape
                .value,
        )
    } else {
        None
    };
    let mut history_tangents: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let events = crate::dose_events::events_for_execution(model, subject)?;
    let dose_context = crate::dose_events::styles::seeded(model, fixed, random);
    let mut scheduler =
        crate::dose_events::EventScheduler::new(model, &events, dose_context.as_ref())?;
    let mut sink = Vec::new();
    while let Some(step) = scheduler.pop() {
        state = solve_ode_segment_directional(
            ode,
            &plan,
            &state,
            step.time.value,
            fixed,
            random,
            solver.first_order,
            Integration::of(&solver)?,
            &forcing,
            is_transit.then_some(history_tangents.as_slice()),
        )?;
        let moving = step.time.dual.as_ref().map(|dual| dual.derivatives.clone());
        let before = match &moving {
            Some(_) => Some(ode_rhs_values(
                model,
                ode,
                fixed,
                random,
                &state.compartments,
                &state.infusion_rates,
            )?),
            None => None,
        };
        let slot = scheduler.settle(step.slot, &step.time, &mut || {
            crate::dose_events::amounts_by_name(&ode.compartments, &state.compartments)
        })?;
        let Some(slot) = slot else {
            // A dose queued for its shifted start: the state has only advanced to its nominal time.
            continue;
        };
        match slot {
            crate::dose_events::Slot::Action(action) => match action_dose_effect(ode, action)? {
                OdeDoseEffect::Transit { amount } => {
                    let d_time = step
                        .time
                        .dual
                        .as_ref()
                        .map_or_else(|| vec![0.0; dimension], |dual| dual.derivatives.clone());
                    if transit_shape.is_some_and(|shape| shape < 2.0)
                        && d_time.iter().any(|g| *g != 0.0)
                    {
                        return Err(MantraError::Unsupported(
                            "a decision that moves a dose time or lag through a transit-dosed \
generic_ode needs transit shape n >= 2: the input-rate density's time derivative is unbounded (n < 2) \
or jumps (n = 1) at the dose start, which no smooth tangent equation represents"
                                .into(),
                        ));
                    }
                    state.transit_history.push((step.time.value, amount.value));
                    history_tangents.push((amount.derivatives.clone(), d_time));
                }
                OdeDoseEffect::Jump { index, amount } => {
                    state.compartments[index] = state.compartments[index].add(&amount);
                }
                OdeDoseEffect::InflowStart { index, rate } => {
                    start_inflow(&mut state.infusion_rates, index, rate.value);
                    for (total, column) in forcing[index].iter_mut().zip(&rate.derivatives) {
                        *total += column;
                    }
                }
                OdeDoseEffect::InflowStop { index, rate } => {
                    state.infusion_rates[index] =
                        (state.infusion_rates[index] - rate.value).max(0.0);
                    for (total, column) in forcing[index].iter_mut().zip(&rate.derivatives) {
                        *total -= column;
                    }
                }
            },
            crate::dose_events::Slot::Record(record) => match &record.event {
                EventKind::Reset { compartments } => {
                    if is_transit {
                        // As for value execution: a transit history is pure superposition, so
                        // only a reset of every compartment is exact, and it discards the history.
                        if !compartments.is_empty() {
                            return Err(MantraError::Unsupported(
                                "a transit-dosed generic_ode supports only a reset of every \
compartment (no compartment names): absorption-history state cannot be partially reset (issue \
#93)"
                                    .into(),
                            ));
                        }
                        state.transit_history.clear();
                        history_tangents.clear();
                    }
                    for index in crate::initial_state::reset_indices(model, compartments)? {
                        state.compartments[index] = crate::initial_state::amount_or_zero(
                            initial.at_reset(record.time),
                            index,
                            dimension,
                        );
                    }
                }
                EventKind::AnalysisProbe { .. } => {
                    if let Some(probes) = probes.as_deref_mut() {
                        push_value_prediction_or_probe(
                            &mut sink,
                            Some(probes),
                            subject,
                            record,
                            &state,
                            model,
                            fixed,
                            random,
                        )?;
                    }
                }
                event if is_observation_like(event) => {
                    if let Some(predictions) = predictions.as_deref_mut() {
                        push_forward_value_prediction(
                            predictions,
                            subject,
                            record,
                            &state,
                            model,
                            fixed,
                            random,
                        )?;
                    }
                }
                _ => {}
            },
            crate::dose_events::Slot::Deferred(_) => {
                unreachable!("deferred doses are settled before the action match")
            }
        }
        if let (Some(gradient), Some(before)) = (moving, before) {
            let after = ode_rhs_values(
                model,
                ode,
                fixed,
                random,
                &state.compartments,
                &state.infusion_rates,
            )?;
            for (index, compartment) in state.compartments.iter_mut().enumerate() {
                for (column, t_prime) in gradient.iter().enumerate() {
                    compartment.derivatives[column] += (before[index] - after[index]) * t_prime;
                }
            }
        }
    }
    Ok(())
}

/// Builds a `Prediction` from a plain (non-`ForwardValue`) compartment value — the value-only
/// sibling of `push_forward_value_prediction`, needed by
/// `simulate_subject_ode_forward_adjoint` because its forward pass never carries tangents (see
/// that function's doc comment for why). Unlike `push_forward_value_prediction`, this returns the
/// built `Prediction` directly instead of pushing a `(Prediction, _)` pair, since there is no
/// paired dual value here to carry alongside it.
fn value_only_prediction(
    subject: &SubjectEvents,
    record: &mantra_data::EventRecord,
    endpoint: usize,
    prediction: f64,
) -> Option<Prediction> {
    let (record_state, observation, lloq, uloq, exclusion_reason) = match &record.event {
        EventKind::Observation { value } => (
            PredictionRecordState::Observed,
            Some(*value),
            None,
            None,
            None,
        ),
        EventKind::CensoredObservation { lloq, uloq, .. } => {
            (PredictionRecordState::Censored, None, *lloq, *uloq, None)
        }
        EventKind::AggregateObservation {
            value, lloq, uloq, ..
        } => (PredictionRecordState::Aggregate, *value, *lloq, *uloq, None),
        EventKind::MissingObservation => (PredictionRecordState::Missing, None, None, None, None),
        EventKind::ExcludedObservation { value, reason } => (
            PredictionRecordState::Excluded,
            *value,
            None,
            None,
            Some(reason.clone()),
        ),
        EventKind::Dose { .. }
        | EventKind::BolusDose { .. }
        | EventKind::ExtravascularDose { .. }
        | EventKind::InfusionStart { .. }
        | EventKind::InfusionStop { .. }
        | EventKind::Reset { .. }
        | EventKind::StateStart => return None,
        EventKind::SeriesEvent { .. }
        | EventKind::CovariateValue { .. }
        | EventKind::CalendarOrigin { .. }
        | EventKind::CovariateMeasurement { .. }
        | EventKind::OccasionSwitch { .. } => {
            unreachable!("series events and occasion switches are lowered before execution")
        }
        // TODO(issue #64 stage 1): a probe never produces a `Prediction`; the caller diverts to
        // a separate `TrajectoryPoint` push before reaching this helper once
        // `derived_metrics::probe` wiring lands.
        EventKind::AnalysisProbe { .. } => {
            unreachable!("analysis probes never push a Prediction through this helper")
        }
    };
    Some(Prediction {
        record_values: Default::default(),
        state: None,
        clocks: None,
        subject: subject.subject.clone(),
        time: record.time,
        source_row: record.source_row,
        endpoint,
        prediction,
        record_state,
        observation,
        lloq,
        uloq,
        exclusion_reason,
        lag: None,
        summary: None,
    })
}

/// How one adjoint chunk connects to its neighbours across a *partial* reset (issue #105).
#[derive(Default)]
struct AdjointChunkLink {
    /// Amounts carried in from the previous chunk's end (the survivors of the reset that opens
    /// this chunk); `None` for the first chunk and after a full reset, where nothing survives.
    carried_state: Option<Vec<f64>>,
    /// End-of-chunk time and the cotangent `M * mu_next` on the end state; `None` when nothing
    /// downstream depends on this chunk's end state.
    terminal: Option<AdjointTerminal>,
    /// Stop after the forward solve and return only the end state (no `dgdu`, no backward pass).
    forward_only: bool,
    /// The subject's observed lags (issue #82, stage 6), derived from the whole subject before it
    /// is split at resets: a chunk holds only its own records and shifted times, so it could not
    /// derive a lag that crosses a reset. `None` for a plan whose likelihoods read no lag leaf.
    lags:
        Option<std::collections::BTreeMap<crate::observed_lag::LagKey, mantra_types::ObservedLag>>,
    /// Transit-absorbed doses given before this chunk (since the last reset), as `(time, amount)`
    /// in the chunk's own shifted time, so negative: their absorption continues into it. A chunk
    /// holds only its own records, so without them a split after a transit dose dropped its
    /// forcing from every later chunk.
    transit_history: Vec<(f64, f64)>,
    /// Also report `dL/dr_c = integral of mu_c` over the chunk for a constant inflow `r_c` into
    /// each compartment (issue #197): what an infusion rate that depends on the parameters adds to
    /// the gradient, through `n` extra parameters that enter the right-hand side as inflows.
    rate_cotangents: bool,
}

struct AdjointTerminal {
    time: f64,
    seed: Vec<f64>,
}

/// A record's cotangent in the adjoint: `d(objective)/d(prediction)`, and, where its likelihood
/// reads the state (issue #197), `d(objective)/d(amount)` for each compartment it reads, in the
/// endpoint's `state_reads` order.
pub(crate) struct RecordCotangent {
    pub prediction: f64,
    pub state: Vec<f64>,
}

struct AdjointChunkResult {
    predictions: Vec<Prediction>,
    gradient: Vec<f64>,
    /// State at `AdjointTerminal::time`, when a terminal was requested.
    terminal_state: Option<Vec<f64>>,
    /// `dL/dy0` for the chunk's initial state, when a carried state was supplied.
    dy0: Option<Vec<f64>>,
    /// `dL/dr_c` for an inflow into each compartment over the chunk, when requested.
    rate_cotangent: Option<Vec<f64>>,
}

/// Checkpointed adjoint across `reset` events (issue #105). diffsol's discrete adjoint restarts
/// from a state jump `y+ = R(y-)`, but a reset to baseline has `dR/dy = 0` on the reset compartments
/// and diffsol's adjoint reset step does not reproduce the exact gradient for a singular state
/// Jacobian (measured against a finite-difference truth at ~1e-3 relative error, versus ~1e-5 for
/// the same trajectory built from a plain dose). So no reset event is handed to diffsol: the subject
/// is split at each reset into independent adjoint problems (time shifted so the reset lands at
/// t=0, where it is folded into the initial condition together with its parameter-dependent
/// baseline), and the chunks are chained here. Active infusion rates carry across the split, since a
/// reset changes amounts only.
///
/// A *full* reset severs the future from the past, so the per-chunk gradients (each already the
/// exact derivative of its own records) are simply summed. A *partial* reset `y0' = M y + (1-M) b`
/// couples the chunks through the surviving compartments `M`: a forward-only pass collects each
/// chunk's end state, then the chunks are solved backwards with the cotangent
/// `mu = M * dL_{downstream}/dy0` seeded on the previous chunk's end state (an extra identity output
/// at the reset time) and `dL/dy0` read from extra identity parameters on the initial condition.
pub(crate) fn simulate_subject_ode_forward_adjoint(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeMap<SemanticId, f64>,
    dgdu: impl Fn(&Prediction) -> Result<RecordCotangent>,
    solver: GenericOdeSolverPolicy,
) -> Result<(Vec<Prediction>, Vec<f64>)> {
    if crate::dose_events::resolves_doses_at_execution(model) {
        // Model `dose_values` (issue #197): every dose is resolved once, in a value pass, with
        // its derivatives in the parameters and in the state it reads, and the chain below carries
        // what each adds to the gradient across its boundaries.
        let resolved = resolve_adjoint_doses(model, subject, fixed, random, solver)?;
        // A dose input's slope reads the event time; nothing spreads a dose here.
        let mut fixed = fixed.clone();
        if model.reads_time {
            fixed
                .entry(mantra_model::time_leaf_synthetic_id())
                .or_insert(0.0);
        }
        return adjoint_chain(
            model,
            subject,
            &resolved.events,
            &fixed,
            random,
            &dgdu,
            solver,
            Some(&resolved),
        );
    }
    let lowered = crate::dose_events::lowered_events(subject)?;
    adjoint_chain(
        model,
        subject,
        &lowered.events,
        fixed,
        random,
        &dgdu,
        solver,
        None,
    )
}

/// The chunk chain of [`simulate_subject_ode_forward_adjoint`] over `events`, a lowered stream of
/// `subject`'s records. With `resolved` (issue #197) the stream is the one the doses' resolution
/// wrote: every boundary is chained, a split also falls where a dose read the state (a
/// `StateStart` marker), and each dose's jump terms are added at its boundaries.
#[allow(clippy::too_many_arguments)]
fn adjoint_chain(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    events: &[mantra_data::EventRecord],
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeMap<SemanticId, f64>,
    dgdu: &dyn Fn(&Prediction) -> Result<RecordCotangent>,
    solver: GenericOdeSolverPolicy,
    resolved: Option<&ResolvedAdjointDoses>,
) -> Result<(Vec<Prediction>, Vec<f64>)> {
    let lags = model
        .uses_observed_lag()
        .then(|| crate::observed_lag::observed_lags(model, subject))
        .transpose()?;
    let ode = generic_ode_kernel(model)?;
    require_bound_covariates(model, fixed)?;
    // Issue #261: a bolus after t = 0 is also a split point. Its state jump is `y+ = y- + amount`
    // (all compartments survive), i.e. a partial reset that keeps everything, so the chunk chain
    // below carries the end state across it exactly as for a reset. Handing the jump to diffsol as
    // a root + reset instead left the post-jump checkpoint segment mis-resolved whenever an
    // observation lay long after the dose (a depot bolus after t = 0: adjoint gradient off by up to
    // 100%). An infusion start or stop after t = 0 is a split point too (it changes no amount, so
    // every compartment survives it): handed to diffsol as a root + identity reset, the forward
    // pass ran in diffsol's own loop, which panics where its root finder interpolates past its
    // step or the solver stops a rounding short of its stop time. Split, every chunk is one
    // continuous solve with no root, driven by `drive_checkpointed_forward_run`. Simultaneous
    // boundaries share one chunk (the later ones fold into its initial state).
    let mut split_at: Vec<usize> = Vec::new();
    for (index, record) in events.iter().enumerate() {
        if record.time <= 0.0 {
            continue;
        }
        let splits = match record.event {
            EventKind::Reset { .. } => true,
            // Where a resolved dose read the state (issue #197).
            EventKind::StateStart => resolved.is_some(),
            EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. } => !matches!(
                static_dose_effect(ode, &record.event)?,
                Some(OdeDoseEffect::Transit { .. })
            ),
            _ => false,
        };
        // A boundary at the same instant as the previous split, with no observation between them,
        // folds into that chunk's initial state; otherwise it would open an empty zero-length chunk.
        let joins_previous_split = split_at.last().is_some_and(|&last| {
            events[last].time == record.time
                && !events[last..index]
                    .iter()
                    .any(|between| is_observation_like(&between.event))
        });
        if splits && !joins_previous_split {
            split_at.push(index);
        }
    }
    if split_at.is_empty() && resolved.is_none() {
        let result = simulate_subject_ode_forward_adjoint_chunk(
            model,
            subject,
            fixed,
            random,
            dgdu,
            solver,
            &AdjointChunkLink {
                lags: lags.clone(),
                ..AdjointChunkLink::default()
            },
        )?;
        return Ok((result.predictions, result.gradient));
    }
    let n = ode.compartments.len();
    // `survivors[k]`: compartments the boundary opening chunk `k + 1` leaves untouched — all of
    // them for a bolus, the complement of the reset set for a reset.
    let mut survivors: Vec<Vec<bool>> = Vec::with_capacity(split_at.len());
    for &index in &split_at {
        let mask = match &events[index].event {
            EventKind::Reset { compartments } => {
                let reset = crate::initial_state::reset_indices(model, compartments)?;
                (0..n).map(|i| !reset.contains(&i)).collect()
            }
            _ => vec![true; n],
        };
        survivors.push(mask);
    }
    // A boundary needs chaining only if some compartment survives it; with resolved doses every
    // boundary is chained, the first chunk's start included, where a dose reads the state.
    let linked: Vec<bool> = survivors
        .iter()
        .map(|mask| resolved.is_some() || mask.iter().any(|&kept| kept))
        .collect();
    let mut bounds = vec![0usize];
    bounds.extend(&split_at);
    bounds.push(events.len());
    let chunk_count = bounds.len() - 1;
    let mut origins = Vec::with_capacity(chunk_count);
    let mut end_times: Vec<Option<f64>> = Vec::with_capacity(chunk_count);
    let mut chunk_subjects = Vec::with_capacity(chunk_count);
    let mut chunk_transit: Vec<Vec<(f64, f64)>> = Vec::with_capacity(chunk_count);
    for (chunk_index, window) in bounds.windows(2).enumerate() {
        let (start, end) = (window[0], window[1]);
        // A split at the very first record (a bolus after t = 0 with nothing before it) leaves chunk
        // 0 empty and starts chunk 1 at index 0 too, so the chunk index, not `start`, marks the first.
        let origin = if chunk_index == 0 {
            0.0
        } else {
            events[start].time
        };
        origins.push(origin);
        end_times.push((end < events.len()).then(|| events[end].time - origin));
        // A reset clears the transit history (a transit-dosed model resets every compartment or
        // none), so only the transit doses after the last reset before this chunk carry into it.
        let after_reset = events[..start]
            .iter()
            .rposition(|earlier| matches!(earlier.event, EventKind::Reset { .. }))
            .map_or(0, |index| index + 1);
        let mut carried_transit = Vec::new();
        if chunk_index != 0 {
            for earlier in &events[after_reset..start] {
                if let Some(OdeDoseEffect::Transit { amount }) =
                    static_dose_effect(ode, &earlier.event)?
                {
                    carried_transit.push((earlier.time - origin, amount));
                }
            }
        }
        chunk_transit.push(carried_transit);
        let mut chunk: Vec<mantra_data::EventRecord> = Vec::with_capacity(end - start + 1);
        for (offset, record) in events[start..end].iter().enumerate() {
            let mut shifted = record.clone();
            shifted.time -= origin;
            chunk.push(shifted);
            if chunk_index != 0 && offset == 0 {
                // Infusions in force at the boundary carry across it (a reset or a bolus changes
                // amounts only), each into its own route's compartment.
                for administration in [
                    mantra_data::DoseAdministration::Iv,
                    mantra_data::DoseAdministration::Extravascular,
                ] {
                    let carried: f64 = events[..start]
                        .iter()
                        .map(|earlier| match earlier.event {
                            EventKind::InfusionStart {
                                rate,
                                administration: route,
                            } if route == administration => rate,
                            EventKind::InfusionStop {
                                rate,
                                administration: route,
                            } if route == administration => -rate,
                            _ => 0.0,
                        })
                        .sum::<f64>()
                        .max(0.0);
                    if carried > 0.0 {
                        chunk.push(mantra_data::EventRecord {
                            record_values: Default::default(),
                            nominal_time: None,
                            endpoint: None,
                            subject: record.subject.clone(),
                            time: 0.0,
                            order: record.order,
                            source_row: record.source_row,
                            event: EventKind::InfusionStart {
                                rate: carried,
                                administration,
                            },
                        });
                    }
                }
            }
        }
        chunk_subjects.push(SubjectEvents {
            subject: subject.subject.clone(),
            events: chunk,
        });
    }

    // Forward pass: each partially reset boundary needs the end state of the chunk before it.
    let mut carried: Vec<Option<Vec<f64>>> = vec![None; chunk_count];
    if let Some(resolved) = resolved {
        carried[0] = Some(resolved.baseline.clone());
    }
    let rate_cotangents = resolved.is_some_and(|resolved| !resolved.infusions.is_empty());
    for k in 0..chunk_count - 1 {
        if !linked[k] {
            continue;
        }
        let link = AdjointChunkLink {
            carried_state: carried[k].clone(),
            terminal: Some(AdjointTerminal {
                time: end_times[k].expect("a chunk before a reset has an end time"),
                seed: vec![0.0; n],
            }),
            forward_only: true,
            lags: lags.clone(),
            transit_history: chunk_transit[k].clone(),
            rate_cotangents: false,
        };
        let result = simulate_subject_ode_forward_adjoint_chunk(
            model,
            &chunk_subjects[k],
            fixed,
            random,
            dgdu,
            solver,
            &link,
        )?;
        carried[k + 1] = result.terminal_state;
    }

    // Backward pass, last chunk first, threading the cotangent on each chunk's end state.
    let mut per_chunk: Vec<Vec<Prediction>> = vec![Vec::new(); chunk_count];
    let mut gradient = vec![0.0; model.fixed_parameter_ids.len() + model.eta_ids.len()];
    let mut seed: Option<Vec<f64>> = None;
    let mut terms = resolved.map(AdjointDoseCotangents::new);
    for k in (0..chunk_count).rev() {
        let link = AdjointChunkLink {
            carried_state: carried[k].clone(),
            terminal: seed.take().map(|seed| AdjointTerminal {
                time: end_times[k].expect("a chunk before a reset has an end time"),
                seed,
            }),
            forward_only: false,
            lags: lags.clone(),
            transit_history: chunk_transit[k].clone(),
            rate_cotangents,
        };
        let result = simulate_subject_ode_forward_adjoint_chunk(
            model,
            &chunk_subjects[k],
            fixed,
            random,
            dgdu,
            solver,
            &link,
        )?;
        for (total, part) in gradient.iter_mut().zip(&result.gradient) {
            *total += part;
        }
        let mut predictions = result.predictions;
        for prediction in &mut predictions {
            prediction.time += origins[k];
        }
        per_chunk[k] = predictions;
        // The resolved doses' terms at this chunk's opening boundary (issue #197): what reaches
        // the gradient directly, and the cotangent impulse on the state a dose read here.
        let impulse = match (&mut terms, resolved) {
            (Some(terms), Some(resolved)) => Some(
                terms.at_boundary(
                    model,
                    ode,
                    resolved,
                    origins[k],
                    carried[k]
                        .as_deref()
                        .expect("every resolved boundary carries its state"),
                    result
                        .dy0
                        .as_deref()
                        .expect("every resolved boundary reports dL/dy0"),
                    result.rate_cotangent.as_deref(),
                    &mut gradient,
                )?,
            ),
            _ => None,
        };
        if k == 0 {
            if let (Some(resolved), Some(dy0)) = (resolved, result.dy0.as_deref()) {
                // The first chunk starts from the baseline, carried: its own dependence on the
                // parameters, and the impulse of a dose that read it at time zero.
                let impulse = impulse.clone().unwrap_or_else(|| vec![0.0; n]);
                for (i, row) in resolved.baseline_sens.iter().enumerate() {
                    for (total, d) in gradient.iter_mut().zip(row) {
                        *total += (dy0[i] + impulse[i]) * d;
                    }
                }
            }
        }
        if k > 0 && linked[k - 1] {
            let dy0 = result
                .dy0
                .expect("a chunk with a carried state reports dL/dy0");
            let mut next: Vec<f64> = dy0
                .iter()
                .zip(&survivors[k - 1])
                .map(|(value, &kept)| if kept { *value } else { 0.0 })
                .collect();
            if let Some(impulse) = impulse {
                for (total, part) in next.iter_mut().zip(impulse) {
                    *total += part;
                }
            }
            seed = Some(next);
        }
    }
    Ok((per_chunk.into_iter().flatten().collect(), gradient))
}

/// One resolved dose's jump in the adjoint (issue #197): an amount `amount` into compartment
/// `index` at `at`, a time that moves where `time` carries derivatives. `amount` and `time` are
/// duals over `[fixed_log; eta; y]`, `y` the state the dose read at its record (`read`).
struct AdjointJumpTerm {
    read: f64,
    at: f64,
    index: usize,
    amount: ForwardValue,
    time: Option<ForwardValue>,
}

/// One resolved infusion in the adjoint (issue #197): `rate` into `index` from `start_at` to
/// `stop_at`, each end moving where its dual carries derivatives, in the coordinates of
/// [`AdjointJumpTerm`].
struct AdjointInfusionTerm {
    read: f64,
    index: usize,
    rate: ForwardValue,
    start_at: f64,
    start: Option<ForwardValue>,
    stop_at: f64,
    stop: Option<ForwardValue>,
}

/// What resolving a subject's model `dose_values` gives the adjoint (issue #197): the lowered
/// stream the chunks solve (each dose at its resolved value and time, a `StateStart` marker where
/// a dose read the state), the terms each dose adds at its boundaries, and the baseline the first
/// chunk starts from with its derivatives.
struct ResolvedAdjointDoses {
    events: Vec<mantra_data::EventRecord>,
    jumps: Vec<AdjointJumpTerm>,
    infusions: Vec<AdjointInfusionTerm>,
    baseline: Vec<f64>,
    baseline_sens: Vec<Vec<f64>>,
    fixed: BTreeMap<SemanticId, ForwardValue>,
    random: BTreeMap<SemanticId, ForwardValue>,
    /// `p + q`: where the state's coordinates start in a term's dual.
    parameters: usize,
}

/// Resolves every dose of `subject` for the adjoint (issue #197): a value pass whose scheduler
/// evaluates each dose's sources on a dual over `[fixed_log; eta; y]`, `y` the pre-dose amounts
/// seeded as unit tangents of their own, so a term's partials in the parameters and in the state
/// it read are both exact.
fn resolve_adjoint_doses(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeMap<SemanticId, f64>,
    solver: GenericOdeSolverPolicy,
) -> Result<ResolvedAdjointDoses> {
    let ode = generic_ode_kernel(model)?;
    if matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. }) {
        return Err(MantraError::Unsupported(
            "the checkpointed adjoint does not resolve doses into a transit-dosed generic_ode \
(issue #93)"
                .into(),
        ));
    }
    if model.model.has_lag_spread() {
        return Err(MantraError::Unsupported(
            "the checkpointed adjoint does not carry a spread dose's input, which changes with \
time between events (issue #303); the forward passes do"
                .into(),
        ));
    }
    let n = ode.compartments.len();
    let eta: Vec<f64> = model.eta_ids.iter().map(|id| random[id]).collect();
    let (seed_fixed, seed_random) = seed_fixed_and_random(model, &eta);
    let parameters = model.fixed_parameter_ids.len() + model.eta_ids.len();
    let width = parameters + n;
    let mut fixed0: BTreeMap<SemanticId, ForwardValue> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    if model.reads_time {
        // Only a dose input's slope reads it here, and nothing spreads a dose.
        fixed0
            .entry(mantra_model::time_leaf_synthetic_id())
            .or_insert_with(|| ForwardValue::constant(0.0, 0));
    }
    let random0: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let initial = model.initial_state_forward(&seed_fixed, &seed_random, parameters, 0.0)?;
    let baseline: Vec<f64> = (0..n)
        .map(|i| {
            initial
                .get(i)
                .and_then(Option::as_ref)
                .map_or(0.0, |a| a.value)
        })
        .collect();
    let baseline_sens: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            initial
                .get(i)
                .and_then(Option::as_ref)
                .map_or_else(|| vec![0.0; parameters], |a| a.derivatives.clone())
        })
        .collect();
    let widen = move |mut value: ForwardValue| {
        value.derivatives.resize(width, 0.0);
        value
    };
    let context = crate::dose_events::DoseContext::new(seed_fixed, seed_random, parameters)
        .embedded(width, widen);
    let stream = crate::dose_events::events_for_execution(model, subject)?;
    let read_time: BTreeMap<usize, f64> = stream
        .events
        .iter()
        .filter(|record| matches!(record.event, EventKind::Dose { .. }))
        .map(|record| (record.source_row, record.time))
        .collect();
    let mut scheduler = crate::dose_events::EventScheduler::new(model, &stream, Some(&context))?;
    let plan = Rc::new(model.clone());
    let smooth = BTreeMap::new();
    let mut state = OdeState {
        compartments: baseline
            .iter()
            .map(|value| ForwardValue::constant(*value, 0))
            .collect(),
        infusion_rates: vec![0.0; n],
        transit_history: Vec::new(),
        time: 0.0,
    };
    let mut events = Vec::new();
    let mut jumps = Vec::new();
    let mut infusions: Vec<AdjointInfusionTerm> = Vec::new();
    let mut open: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut dose_times: Vec<f64> = Vec::new();
    while let Some(step) = scheduler.pop() {
        state = solve_ode_segment_value_only(
            ode,
            &plan,
            &state,
            step.time.value,
            &fixed0,
            &random0,
            solver.value_only,
            Integration::of(&solver)?,
            &smooth,
            None,
        )?;
        let pre: Vec<ForwardValue> = state
            .compartments
            .iter()
            .enumerate()
            .map(|(i, amount)| {
                let mut derivatives = vec![0.0; width];
                derivatives[parameters + i] = 1.0;
                ForwardValue {
                    value: amount.value,
                    derivatives,
                }
            })
            .collect();
        let mut read = || crate::dose_events::amounts_by_name(&ode.compartments, &pre);
        let source_row = step.source_row;
        if let crate::dose_events::Slot::Deferred(record) = &step.slot {
            dose_times.push(record.time);
            if record.time > 0.0 {
                let mut marker = (*record).clone();
                marker.event = EventKind::StateStart;
                events.push(marker);
            }
        }
        let Some(slot) = scheduler.settle(step.slot, &step.time, &mut read)? else {
            continue;
        };
        let action = match slot {
            crate::dose_events::Slot::Record(record) => {
                if let EventKind::Reset { compartments } = &record.event {
                    let values = model.initial_state_forward(&fixed0, &random0, 0, record.time)?;
                    for index in crate::initial_state::reset_indices(model, compartments)? {
                        state.compartments[index] =
                            crate::initial_state::amount_or_zero(&values, index, 0);
                    }
                }
                events.push(record.clone());
                continue;
            }
            crate::dose_events::Slot::Action(action) => action,
            crate::dose_events::Slot::Deferred(_) => {
                unreachable!("a deferred dose is settled into an action or queued")
            }
        };
        let at = step.time.value;
        dose_times.push(at);
        let read = *read_time.get(&source_row).ok_or_else(|| {
            MantraError::Validation(format!(
                "a resolved dose action at source row {source_row} has no nominal record"
            ))
        })?;
        let mut record = mantra_data::EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.subject.clone(),
            time: at,
            order: None,
            source_row,
            event: EventKind::StateStart,
        };
        let administration = match &action {
            crate::dose_events::Action::InfusionStart { administration, .. }
            | crate::dose_events::Action::InfusionStop { administration, .. } => {
                Some(*administration)
            }
            _ => None,
        };
        let static_event =
            |value: f64, shape: &crate::dose_events::Action<ForwardValue>| match shape {
                crate::dose_events::Action::Bolus { .. } => EventKind::BolusDose { amount: value },
                crate::dose_events::Action::Extravascular { .. } => {
                    EventKind::ExtravascularDose { amount: value }
                }
                crate::dose_events::Action::InfusionStart { .. } => EventKind::InfusionStart {
                    rate: value,
                    administration: administration.expect("an infusion names its route"),
                },
                crate::dose_events::Action::InfusionStop { .. } => EventKind::InfusionStop {
                    rate: value,
                    administration: administration.expect("an infusion names its route"),
                },
            };
        let shape = match &action {
            crate::dose_events::Action::Bolus { amount } => crate::dose_events::Action::Bolus {
                amount: amount.clone(),
            },
            crate::dose_events::Action::Extravascular { amount, .. } => {
                crate::dose_events::Action::Extravascular {
                    amount: amount.clone(),
                    extras: BTreeMap::new(),
                }
            }
            crate::dose_events::Action::InfusionStart { rate, .. } => {
                crate::dose_events::Action::InfusionStart {
                    rate: rate.clone(),
                    administration: administration.expect("an infusion names its route"),
                    extras: BTreeMap::new(),
                }
            }
            crate::dose_events::Action::InfusionStop { rate, .. } => {
                crate::dose_events::Action::InfusionStop {
                    rate: rate.clone(),
                    administration: administration.expect("an infusion names its route"),
                    extras: BTreeMap::new(),
                }
            }
        };
        let moving = step.time.dual.clone();
        match action_dose_effect(ode, action)? {
            OdeDoseEffect::Jump { index, amount } => {
                state.compartments[index] =
                    ForwardValue::constant(state.compartments[index].value + amount.value, 0);
                record.event = static_event(amount.value, &shape);
                jumps.push(AdjointJumpTerm {
                    read,
                    at,
                    index,
                    amount,
                    time: moving,
                });
            }
            OdeDoseEffect::InflowStart { index, rate } => {
                state.infusion_rates[index] += rate.value;
                record.event = static_event(rate.value, &shape);
                open.insert((source_row, index), infusions.len());
                infusions.push(AdjointInfusionTerm {
                    read,
                    index,
                    rate,
                    start_at: at,
                    start: moving,
                    stop_at: f64::INFINITY,
                    stop: None,
                });
            }
            OdeDoseEffect::InflowStop { index, rate } => {
                state.infusion_rates[index] = (state.infusion_rates[index] - rate.value).max(0.0);
                record.event = static_event(rate.value, &shape);
                let term = open.remove(&(source_row, index)).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "an infusion stop at source row {source_row} has no start"
                    ))
                })?;
                infusions[term].stop_at = at;
                infusions[term].stop = moving;
            }
            OdeDoseEffect::Transit { .. } => unreachable!("transit dosing was refused above"),
        }
        events.push(record);
    }
    // A reset at a dose's time, or at time zero, has no declared order against the dose's read
    // and jump in this chain: refused by name.
    for record in &events {
        if let EventKind::Reset { .. } = record.event {
            if record.time <= 0.0 || dose_times.contains(&record.time) {
                return Err(MantraError::Unsupported(format!(
                    "the checkpointed adjoint does not chain a reset at time {} beside a dose the \
model resolves there or at time zero (issue #197)",
                    record.time
                )));
            }
        }
    }
    Ok(ResolvedAdjointDoses {
        events,
        jumps,
        infusions,
        baseline,
        baseline_sens,
        fixed: fixed0,
        random: random0,
        parameters,
    })
}

/// The cotangents of the resolved doses' quantities, filled boundary by boundary as the adjoint
/// runs backwards (issue #197).
struct AdjointDoseCotangents {
    amount: Vec<Option<f64>>,
    time: Vec<Option<f64>>,
    rate: Vec<f64>,
    start: Vec<Option<f64>>,
    stop: Vec<Option<f64>>,
}

impl AdjointDoseCotangents {
    fn new(resolved: &ResolvedAdjointDoses) -> Self {
        Self {
            amount: vec![None; resolved.jumps.len()],
            time: vec![None; resolved.jumps.len()],
            rate: vec![0.0; resolved.infusions.len()],
            start: vec![None; resolved.infusions.len()],
            stop: vec![None; resolved.infusions.len()],
        }
    }

    /// At the boundary `at`, where the state is `y_minus` before its actions and `dy0` is
    /// `dL/dy` just after them: each rate's integral over the chunk that opens here, each
    /// action's own cotangent (`dL/dA = dL/dy_c`, `dL/dtau = dL/dy . (f- - f+)`), and, for each
    /// dose that read the state here, its parameter gradient (into `gradient`) and the impulse on
    /// the state it read (returned).
    #[allow(clippy::too_many_arguments)]
    fn at_boundary(
        &mut self,
        model: &ExecutableModelPlan,
        ode: &CompiledOdeComponent,
        resolved: &ResolvedAdjointDoses,
        at: f64,
        y_minus: &[f64],
        dy0: &[f64],
        rate_cotangent: Option<&[f64]>,
        gradient: &mut [f64],
    ) -> Result<Vec<f64>> {
        let n = y_minus.len();
        if let Some(cotangent) = rate_cotangent {
            for (term, total) in resolved.infusions.iter().zip(&mut self.rate) {
                if term.start_at <= at && at < term.stop_at {
                    *total += cotangent[term.index];
                }
            }
        }
        let moves = |time: &Option<ForwardValue>| {
            time.as_ref()
                .is_some_and(|dual| dual.derivatives.iter().any(|g| *g != 0.0))
        };
        let jumps_here: Vec<usize> = (0..resolved.jumps.len())
            .filter(|&j| resolved.jumps[j].at == at)
            .collect();
        let starts_here: Vec<usize> = (0..resolved.infusions.len())
            .filter(|&i| resolved.infusions[i].start_at == at)
            .collect();
        let stops_here: Vec<usize> = (0..resolved.infusions.len())
            .filter(|&i| resolved.infusions[i].stop_at == at)
            .collect();
        let moving = jumps_here.iter().any(|&j| moves(&resolved.jumps[j].time))
            || starts_here
                .iter()
                .any(|&i| moves(&resolved.infusions[i].start))
            || stops_here
                .iter()
                .any(|&i| moves(&resolved.infusions[i].stop));
        let actions = jumps_here.len() + starts_here.len() + stops_here.len();
        if moving && actions > 1 {
            return Err(MantraError::Unsupported(format!(
                "a dose instant the model moves falls at {at} together with another action there; \
its derivative is one-sided (issue #197)"
            )));
        }
        let d_time = if moving {
            let rates = |after: bool| -> Vec<f64> {
                let mut rates = vec![0.0; n];
                for term in &resolved.infusions {
                    let active = if after {
                        term.start_at <= at && at < term.stop_at
                    } else {
                        term.start_at < at && at <= term.stop_at
                    };
                    if active {
                        rates[term.index] += term.rate.value;
                    }
                }
                rates
            };
            let mut y_plus = y_minus.to_vec();
            for &j in &jumps_here {
                y_plus[resolved.jumps[j].index] += resolved.jumps[j].amount.value;
            }
            let state = |values: &[f64]| -> Vec<ForwardValue> {
                values
                    .iter()
                    .map(|v| ForwardValue::constant(*v, 0))
                    .collect()
            };
            let before = ode_rhs_values(
                model,
                ode,
                &resolved.fixed,
                &resolved.random,
                &state(y_minus),
                &rates(false),
            )?;
            let after = ode_rhs_values(
                model,
                ode,
                &resolved.fixed,
                &resolved.random,
                &state(&y_plus),
                &rates(true),
            )?;
            (0..n).map(|i| dy0[i] * (before[i] - after[i])).sum()
        } else {
            0.0
        };
        for &j in &jumps_here {
            self.amount[j] = Some(dy0[resolved.jumps[j].index]);
            self.time[j] = Some(d_time);
        }
        for &i in &starts_here {
            self.start[i] = Some(d_time);
        }
        for &i in &stops_here {
            self.stop[i] = Some(d_time);
        }
        let p = resolved.parameters;
        let mut impulse = vec![0.0; n];
        let mut add = |weight: f64, dual: &ForwardValue| {
            for (k, d) in dual.derivatives.iter().enumerate() {
                if k < p {
                    gradient[k] += weight * d;
                } else {
                    impulse[k - p] += weight * d;
                }
            }
        };
        let unresolved = || {
            MantraError::Numerical(
                "checkpointed adjoint: a dose's cotangent was read before its boundary was reached"
                    .into(),
            )
        };
        for (j, term) in resolved.jumps.iter().enumerate() {
            if term.read != at {
                continue;
            }
            add(self.amount[j].ok_or_else(unresolved)?, &term.amount);
            if let Some(time) = &term.time {
                add(self.time[j].ok_or_else(unresolved)?, time);
            }
        }
        for (i, term) in resolved.infusions.iter().enumerate() {
            if term.read != at {
                continue;
            }
            add(self.rate[i], &term.rate);
            if let Some(start) = &term.start {
                add(self.start[i].ok_or_else(unresolved)?, start);
            }
            if let Some(stop) = &term.stop {
                // A stop past the subject's last record moves nothing it reads.
                if let Some(d_stop) = self.stop[i] {
                    add(d_stop, stop);
                }
            }
        }
        Ok(impulse)
    }
}

/// Checkpointed discrete-adjoint (vector-Jacobian product) primitive for `generic_ode` (issue
/// #129 round 1, the transpose/reverse-mode counterpart to issue #128's forward directional JVP):
/// computes the exact gradient of a scalar linear functional of the predictions — here,
/// `conditional_nll_adjoint_gradient`'s caller supplies `d(conditional_nll)/d(prediction_i)` per
/// record via `crate::record_nll_joint_derivatives` — with respect to the joint
/// `[fixed_log_coordinates(); eta_ids]` coordinate in **one backward diffsol solve**, independent
/// of parameter count, using diffsol's native `rhs_adjoint_implicit` adjoint equations and its
/// checkpoint types (`Checkpointing`, `HermiteInterpolator`), recorded by this file's own forward
/// loop (`drive_checkpointed_forward_run`) and solved backwards from a state built by
/// `bdf_adjoint_solver`, rather than a hand-rolled checkpoint/replay buffer.
///
/// **Scope (round 1):** subjects whose event sequence, after `lower_doses_for_execution`, reduces
/// to a single continuous integration span — at most one `BolusDose` at time `0.0`, followed only
/// by observation-like records; no `InfusionStart`/`InfusionStop`/`ExtravascularDose`/reset
/// anywhere. Anything else returns `MantraError::Unsupported` rather than attempting a partial or
/// approximate checkpoint scheme across event boundaries (round 2's punch list, see issue #129).
/// This restriction is what makes the forward pass's initial state `y0` exactly
/// parameter-independent (`dy0/dtheta = 0`, since a dose *amount* is subject data, never a model
/// parameter) — the reason `init_sens_adjoint` below is the zero closure rather than needing to
/// thread `dy0/dtheta` through the way `solve_ode_segment`'s native-sensitivity path does.
///
/// **The forward pass here is genuinely value-only** (plain `f64` compartments, no
/// `ForwardValue`/dual augmentation at all) — unlike every other solve order in this module,
/// because diffsol's adjoint machinery does its own sensitivity bookkeeping in the backward pass.
/// The transpose actions diffsol's adjoint callbacks need — `(∂f/∂y)^T v` (`rhs_adjoint`) and
/// `(∂f/∂θ)^T v` (`rhs_sens_adjoint`) — are built the same way this module's other Newton `jac`
/// preconditioners are: one forward-mode `ForwardValue` unit-tangent probe of
/// `ExecutableModelPlan::ode_derivative_forward` per state/parameter column, assembled into the
/// (small, state-count-sized) transpose product directly. No reverse-mode AD infrastructure is
/// needed, and no dense trajectory-length Jacobian is ever built. `rhs_sens_adjoint` applies each
/// fixed parameter's chart-derivative factor (`ParameterDomain::coordinate_derivatives`) to its
/// natural-scale transpose product before diffsol integrates it, mirroring how
/// `solve_ode_segment`'s own `sens` closure applies the same factor on the forward-seeding side —
/// so the returned gradient is already in the same `[fixed_log_coordinates(); eta_ids]`
/// coordinate every other derivative primitive in this crate uses.
///
/// `fixed`/`random` are plain natural-scale parameter values (see `plain_fixed_and_random`).
/// `dgdu` is diffsol's own name for `d(objective)/d(output)` at each observation time, in the same
/// order as the subject's observation-like records; the caller builds it from
/// `record_nll_joint_derivatives`'s `local_gradient[0]` (see `conditional_nll_adjoint_gradient`).
/// Returns `(predictions, gradient)`: `predictions` mirrors `simulate_subject_ode_forward`'s own
/// four-way record-state handling (`value_only_prediction`), and `gradient` has length
/// `fixed_parameter_ids.len() + eta_ids.len()`.
fn simulate_subject_ode_forward_adjoint_chunk(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeMap<SemanticId, f64>,
    dgdu: impl Fn(&Prediction) -> Result<RecordCotangent>,
    solver: GenericOdeSolverPolicy,
    link: &AdjointChunkLink,
) -> Result<AdjointChunkResult> {
    // A chunk solves the lowered stream it is handed: a model's `dose_values` were resolved into
    // it by `resolve_adjoint_doses` (issue #197).
    let ode = generic_ode_kernel(model)?;
    require_bound_covariates(model, fixed)?;
    if solver.first_order != GenericOdeSolverMethod::Bdf {
        return Err(MantraError::Unsupported(format!(
            "checkpointed adjoint (issue #129 round 1) supports only the bdf generic_ode solver method, not {:?}",
            solver.first_order
        )));
    }
    let n = ode.compartments.len();
    let dimension = model.fixed_parameter_ids.len() + model.eta_ids.len();
    // One output row per endpoint (issue #46): row `e` reads endpoint `e`'s compartment, so each
    // record's prediction and its `dL/dy` seed sit in its own endpoint's row.
    let endpoint_compartments =
        linear_endpoint_compartments(model, "the checkpointed generic_ode adjoint")?;
    let endpoint_count = endpoint_compartments.len();
    let transit_index = transit_target_index(ode);
    // Issue #93: unlike bolus/infusion, a transit-routed dose never jumps `y0` — it enters
    // continuously through the forcing term, starting at exactly zero at its own nominal time — so
    // it opens no chunk (the wrapper splits only at a bolus, an infusion boundary or a reset).
    // Doses are instead collected into a plain `(time, amount)` history below, alongside the event
    // loop that already walks every record, after the earlier chunks' doses still absorbing.
    let is_transit = matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. });

    let lowered = crate::dose_events::lowered_events(subject)?;
    let events = &lowered.events;

    // issue #129 round 2: a subject's events may freely interleave observation-like records with
    // `BolusDose`/`InfusionStart`/`InfusionStop` boundaries. A dose amount or infusion rate is
    // subject data, never a model parameter, so every such boundary has a zero parameter-Jacobian.
    // No boundary after t = 0 reaches this function: the wrapper splits the subject at every bolus
    // (issue #261) and every infusion start or stop, so each opens a chunk and is a t = 0 boundary
    // of it, folded into `y0` and the chunk's constant inflow rates below. A chunk is then one
    // continuous solve with no diffsol root or reset.
    // Declared baseline (issue #105) and its exact derivatives in the `[fixed_log; eta]` chart:
    // `baseline_value[i]`/`baseline_sens[i][k]` are compartment `i`'s starting (and reset) amount and
    // `d(amount)/d(theta_k)`. A parameter-valued baseline makes `dy0/dtheta` nonzero, which the
    // adjoint must account for in `init_sens_adjoint` (and at every reset in `reset_sens_adjoint`).
    let eta_vector: Vec<f64> = model.eta_ids.iter().map(|id| random[id]).collect();
    let (seed_fixed, seed_random) = seed_fixed_and_random(model, &eta_vector);
    let baseline = model.initial_state_forward(&seed_fixed, &seed_random, dimension, 0.0)?;
    let baseline_value: Vec<f64> = (0..n)
        .map(|i| {
            baseline
                .get(i)
                .and_then(Option::as_ref)
                .map_or(0.0, |a| a.value)
        })
        .collect();
    let baseline_sens: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            baseline
                .get(i)
                .and_then(Option::as_ref)
                .map_or_else(|| vec![0.0; dimension], |a| a.derivatives.clone())
        })
        .collect();
    // A carried state (the survivors of a partial reset, issue #105) starts the chunk instead of the
    // baseline; its theta-dependence is accounted for by the previous chunk's terminal cotangent, so
    // its rows carry no sensitivity here. The chunk's opening reset then overwrites the reset rows
    // with the baseline value and sensitivity, exactly as for the first chunk.
    let (mut y0, mut y0_sens) = match &link.carried_state {
        Some(state) => (state.clone(), vec![vec![0.0; dimension]; n]),
        None => (baseline_value.clone(), baseline_sens.clone()),
    };
    let mut initial_infusion_rates = vec![0.0; n];
    let mut observation_records: Vec<&mantra_data::EventRecord> = Vec::new();
    // Issue #93: every transit dose in this chunk, regardless of timing — `t=0` and later doses
    // are treated identically (both just entries in the same flat history), unlike bolus/infusion
    // above which must special-case `t=0` as a `y0` jump. The history starts with the transit
    // doses of earlier chunks, still absorbing (`AdjointChunkLink::transit_history`).
    let mut transit_history: Vec<(f64, f64)> = link.transit_history.clone();
    for record in events {
        if is_observation_like(&record.event) {
            observation_records.push(record);
            continue;
        }
        match &record.event {
            // A state start (issue #303) carries no action: the state already begins at its time.
            EventKind::StateStart => {}
            EventKind::Reset { compartments } => {
                // A reset after t=0 was split into its own independent adjoint problem by the
                // wrapper below, so only a t=0 reset (folded into the initial condition like any
                // other t=0 boundary) reaches this loop.
                debug_assert!(record.time == 0.0);
                if is_transit {
                    if !compartments.is_empty() {
                        return Err(MantraError::Unsupported(
                            "a transit-dosed generic_ode supports only a reset of every \
compartment (no compartment names): absorption-history state cannot be partially reset (issue \
#93, mirroring transit_absorption_linear's own rule)"
                                .into(),
                        ));
                    }
                    transit_history.clear();
                }
                for i in crate::initial_state::reset_indices(model, compartments)? {
                    y0[i] = baseline_value[i];
                    y0_sens[i] = baseline_sens[i].clone();
                }
            }
            EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. } => {
                match static_dose_effect(ode, &record.event)?.expect("a dose record has an effect")
                {
                    OdeDoseEffect::Transit { amount } => {
                        transit_history.push((record.time, amount));
                    }
                    // A boundary at exactly `t = 0` is folded into the initial condition.
                    OdeDoseEffect::Jump { index, amount } if record.time == 0.0 => {
                        y0[index] += amount;
                    }
                    OdeDoseEffect::InflowStart { index, rate } if record.time == 0.0 => {
                        initial_infusion_rates[index] += rate;
                    }
                    OdeDoseEffect::InflowStop { index, rate } if record.time == 0.0 => {
                        initial_infusion_rates[index] -= rate;
                    }
                    // The wrapper splits the subject at every bolus and infusion boundary after
                    // t = 0, so each opens a chunk and is folded in above.
                    OdeDoseEffect::Jump { .. }
                    | OdeDoseEffect::InflowStart { .. }
                    | OdeDoseEffect::InflowStop { .. } => {
                        return Err(MantraError::Numerical(
                            "checkpointed adjoint: a dose boundary after t = 0 reached a chunk \
unsplit (issues #129, #261)"
                                .into(),
                        ));
                    }
                }
            }
            EventKind::Dose { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("unified doses, series events, and occasion switches are lowered before execution")
            }
            EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. }
            | EventKind::AnalysisProbe { .. } => {
                unreachable!("observation-like records are handled above")
            }
        }
    }
    if observation_records.is_empty() && link.terminal.is_none() {
        return Ok(AdjointChunkResult {
            predictions: Vec::new(),
            gradient: vec![0.0; dimension],
            terminal_state: None,
            dy0: link.carried_state.as_ref().map(|_| vec![0.0; n]),
            rate_cotangent: link.rate_cotangents.then(|| vec![0.0; n]),
        });
    }
    // One column per distinct observation time: records of different endpoints observed at the
    // same time (a parent and its metabolite) share a column and read their own endpoint's row.
    // Times are sorted, so a repeat is always the previous column.
    let time_scale_for_columns = observation_records
        .iter()
        .fold(1.0_f64, |acc, record| acc.max(record.time.abs()));
    let mut times: Vec<f64> = Vec::with_capacity(observation_records.len());
    let mut record_columns: Vec<usize> = Vec::with_capacity(observation_records.len());
    for record in &observation_records {
        match times.last() {
            Some(&last) if (record.time - last).abs() <= 1e-9 * time_scale_for_columns => {
                record_columns.push(times.len() - 1);
            }
            _ => {
                times.push(record.time);
                record_columns.push(times.len() - 1);
            }
        }
    }

    let time_scale = times
        .iter()
        .chain(link.terminal.iter().map(|terminal| &terminal.time))
        .fold(1.0_f64, |acc, &t| acc.max(t.abs()));
    let boundary_epsilon = 1e-9 * time_scale;
    // The end-of-chunk state is observed through `n` extra identity outputs at the reset time
    // (`terminal_column`), sharing the last observation's column when it falls on that time.
    // A likelihood that reads the state (issue #197) seeds the state itself at its records, so the
    // identity outputs are read at every column then, not only at the end.
    let reads_state = model
        .endpoints
        .iter()
        .any(|endpoint| !endpoint.state_reads.is_empty());
    let extra_outputs = if link.terminal.is_some() || reads_state {
        n
    } else {
        0
    };
    let output_count = endpoint_count + extra_outputs;
    let terminal_column = link.terminal.as_ref().map(|terminal| match times.last() {
        Some(&last) if (last - terminal.time).abs() <= boundary_epsilon => times.len() - 1,
        _ => {
            times.push(terminal.time);
            times.len() - 1
        }
    });
    // `dL/dy0` is read from `n` extra identity parameters on the initial condition.
    let extra_params = if link.carried_state.is_some() { n } else { 0 };
    // `dL/dr` is read from `n` more, each an inflow into its compartment (issue #197).
    let rate_params = if link.rate_cotangents { n } else { 0 };
    let parameter_count = dimension + extra_params + rate_params;

    let param_id_at: Vec<SemanticId> = model
        .fixed_parameter_ids
        .iter()
        .chain(model.eta_ids.iter())
        .cloned()
        .collect();
    let fixed_chart_derivative: BTreeMap<SemanticId, f64> = model
        .model
        .parameters
        .iter()
        .map(|parameter| {
            (
                parameter.id.clone(),
                parameter.domain.coordinate_derivatives(parameter.value).0,
            )
        })
        .collect();

    let plan = Rc::new(model.clone());
    let compartment_ids = ode.compartments.clone();

    // Issue #93: resolved once for the whole chunk solve — `t` below is already chunk-relative
    // (matching `active_infusion_rate_at`'s own convention, since every event in this chunk was
    // shifted by `- origin` before reaching this function), so no `segment_start` offset is
    // needed here, unlike the non-adjoint solve orders' per-record segments.
    let dt_cutoff = generic_ode_transit_dt_cutoff(ode, &plan, fixed, random)?;
    let adjoint_fixed_dim0: BTreeMap<SemanticId, ForwardValue> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let adjoint_random_dim0: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let adjoint_transit_values =
        resolve_generic_ode_transit_values(ode, &plan, &adjoint_fixed_dim0, &adjoint_random_dim0)?;
    let adjoint_transit_history = transit_history.clone();

    let rhs_plan = plan.clone();
    let rhs_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`t`, so build once (see the
    // identical optimization on `solve_ode_segment`'s own `rhs` closure).
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 0)))
        .collect();
    let rhs_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let rhs_state = RefCell::new(state_leaf_template(&rhs_compartments, 0));
    let rhs_transit_values = adjoint_transit_values.clone();
    let rhs_transit_history = adjoint_transit_history.clone();
    let rhs_initial_infusion_rates = initial_infusion_rates.clone();
    let rhs = move |x: &V, _p: &V, t: f64, y: &mut V| {
        let mut state_map = rhs_state.borrow_mut();
        for (i, id) in rhs_compartments.iter().enumerate() {
            set_state_leaf(&mut state_map, id, x[i], None);
        }
        // Constant over the chunk: every infusion boundary after t = 0 opens a chunk.
        let rhs_infusion_rates = &rhs_initial_infusion_rates;
        let mut scratch = rhs_scratch.borrow_mut();
        let ok = tape_forward(&rhs_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok();
        // A domain violation inside `transit_input_rate` propagates as NaN, matching
        // `ode_tape_forward`'s own convention just above.
        let forcing =
            sum_transit_forcing(&rhs_transit_values, 0, &rhs_transit_history, dt_cutoff, t)
                .map(|value| value.value)
                .unwrap_or(f64::NAN);
        for i in 0..n {
            let base = if ok {
                rhs_plan
                    .ode_tape_compartment(&scratch, i)
                    .map(|value| value.value)
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
            y[i] = base
                + (rhs_infusion_rates[i]
                    + if Some(i) == transit_index {
                        forcing
                    } else {
                        0.0
                    });
        }
    };

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`v`, so build once.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
        .collect();
    let jac_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let jac_state = RefCell::new(state_leaf_template(&jac_compartments, 1));
    let jac = move |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        let mut state_map = jac_state.borrow_mut();
        for (i, id) in jac_compartments.iter().enumerate() {
            set_state_leaf(&mut state_map, id, x[i], Some(v[i]));
        }
        let mut scratch = jac_scratch.borrow_mut();
        let ok = tape_forward(&jac_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok();
        for i in 0..n {
            y[i] = if ok {
                jac_plan
                    .ode_tape_compartment(&scratch, i)
                    .map(|value| value.derivatives[0])
                    .unwrap_or(f64::NAN)
            } else {
                f64::NAN
            };
        }
    };

    // `(∂f/∂y)^T v`, negated per diffsol's `AdjointRhs` convention (see this function's doc
    // comment): **one batched `n`-wide unit-tangent probe per row** (issue #129 round 2 —
    // round 1's per-column loop rebuilt a fresh `state_map` and called `ode_derivative_forward`
    // once per (row, column) pair, O(n^2) calls; packing all `n` simultaneous unit directions into
    // one `ForwardValue::derivatives` vector per row, the same batching `solve_ode_segment_directional`
    // already uses for the forward JVP, drops this to O(n) calls and one map build).
    let radj_plan = plan.clone();
    let radj_compartments = compartment_ids.clone();
    let radj_fixed = fixed.clone();
    let radj_random = random.clone();
    // Issue #136 round 2, increment 3: `fixed_map`/`random_map` are `ForwardValue::constant`
    // (zero derivatives) with no dependency on `x`/`v` — round 1 deferred these as "genuinely
    // call-varying" alongside `state_map`, but only `state_map` actually varies; hoist the other
    // two exactly like the `rhs`/`jac` closures above.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = radj_fixed
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, n)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = radj_random
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, n)))
        .collect();
    // `state_map`'s derivative structure (row `i`'s one-hot vector) is fixed for the whole
    // segment-solve; only `value` varies per call, so build the template once and mutate `value`
    // in place per call instead of rebuilding the map from scratch.
    let radj_state_template: RefCell<BTreeMap<SemanticId, ForwardValue>> = RefCell::new(
        radj_compartments
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let mut derivatives = vec![0.0; n];
                derivatives[i] = 1.0;
                (
                    id.clone(),
                    ForwardValue {
                        value: 0.0,
                        derivatives,
                    },
                )
            })
            .collect(),
    );
    let radj_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let rhs_adjoint = move |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        {
            let mut state_map = radj_state_template.borrow_mut();
            for (i, id) in radj_compartments.iter().enumerate() {
                if let Some(entry) = state_map.get_mut(id) {
                    entry.value = x[i];
                }
            }
        }
        let state_map = radj_state_template.borrow();
        let mut scratch = radj_scratch.borrow_mut();
        let ok = tape_forward(
            &radj_plan,
            &fixed_map,
            &random_map,
            &state_map,
            &mut scratch,
        )
        .is_ok();
        let mut acc = vec![0.0; n];
        for row in 0..n {
            let derivatives = if ok {
                radj_plan.ode_tape_compartment(&scratch, row).ok()
            } else {
                None
            }
            .map(|value| value.derivatives.clone())
            .unwrap_or_else(|| vec![f64::NAN; n]);
            let v_row = v[row];
            for col in 0..n {
                acc[col] += derivatives[col] * v_row;
            }
        }
        for col in 0..n {
            y[col] = -acc[col];
        }
    };

    // `(∂f/∂θ)^T v` in the `[fixed_log_coordinates(); eta_ids]` coordinate, negated per the same
    // convention: **one batched `(p+q)`-wide unit-tangent probe per row** (issue #129 round 2,
    // same batching as `rhs_adjoint` above — round 1's per-parameter-column loop is now one probe
    // per row instead of one probe per (row, parameter) pair), then rescaled by each parameter's
    // chart derivative (identity for etas — see this function's doc comment).
    let rsadj_plan = plan.clone();
    let rsadj_compartments = compartment_ids.clone();
    let rsadj_fixed = fixed.clone();
    let rsadj_random = random.clone();
    let rsadj_param_at = param_id_at.clone();
    let rsadj_chart = fixed_chart_derivative.clone();
    let rsadj_param_index: BTreeMap<SemanticId, usize> = param_id_at
        .iter()
        .enumerate()
        .map(|(k, id)| (id.clone(), k))
        .collect();
    let rsadj_k_dim = rsadj_param_at.len();
    // Issue #136 round 2, increment 3: `fixed_map`/`random_map`'s one-hot derivative vectors
    // depend only on `rsadj_param_index`/`k_dim` (both fixed for the whole segment-solve), never
    // on `x`/`v` — round 1 deferred these as "genuinely call-varying" alongside `state_map`, but
    // only `state_map` actually varies; hoist the other two exactly like `rhs`/`jac` above.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = rsadj_fixed
        .iter()
        .map(|(id, value)| {
            let mut derivatives = vec![0.0; rsadj_k_dim];
            if let Some(&k) = rsadj_param_index.get(id) {
                derivatives[k] = 1.0;
            }
            (
                id.clone(),
                ForwardValue {
                    value: *value,
                    derivatives,
                },
            )
        })
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = rsadj_random
        .iter()
        .map(|(id, value)| {
            let mut derivatives = vec![0.0; rsadj_k_dim];
            if let Some(&k) = rsadj_param_index.get(id) {
                derivatives[k] = 1.0;
            }
            (
                id.clone(),
                ForwardValue {
                    value: *value,
                    derivatives,
                },
            )
        })
        .collect();
    // `state_map`'s derivative vector is always all-zero and fixed-width; only `value` varies per
    // call, so build the template once and mutate `value` in place per call.
    let rsadj_state_template: RefCell<BTreeMap<SemanticId, ForwardValue>> = RefCell::new(
        rsadj_compartments
            .iter()
            .map(|id| {
                (
                    id.clone(),
                    ForwardValue {
                        value: 0.0,
                        derivatives: vec![0.0; rsadj_k_dim],
                    },
                )
            })
            .collect(),
    );
    let rsadj_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    // Issue #93: `fixed_map`/`random_map` just above already carry the batched `k_dim`-wide
    // one-hot natural-parameter tangent `rhs_sens_adjoint` itself uses, so resolving
    // `ktr`/`n`/`bioavailability` against those same maps gives `d(ktr)/d(theta_k)` for every `k`
    // simultaneously, in the same *natural*-parameter space `acc`/`chart` below already work in
    // (the chart rescale to the optimization coordinate is applied once, after accumulation,
    // exactly like every other row's contribution).
    let rsadj_transit_values =
        resolve_generic_ode_transit_values(ode, &rsadj_plan, &fixed_map, &random_map)?;
    let rsadj_transit_history = adjoint_transit_history.clone();
    let rhs_sens_adjoint = move |x: &V, _p: &V, t: f64, v: &V, y: &mut V| {
        let k_dim = rsadj_k_dim;
        {
            let mut state_map = rsadj_state_template.borrow_mut();
            for (i, id) in rsadj_compartments.iter().enumerate() {
                if let Some(entry) = state_map.get_mut(id) {
                    entry.value = x[i];
                }
            }
        }
        let state_map = rsadj_state_template.borrow();
        let mut scratch = rsadj_scratch.borrow_mut();
        let ok = tape_forward(
            &rsadj_plan,
            &fixed_map,
            &random_map,
            &state_map,
            &mut scratch,
        )
        .is_ok();
        let mut acc = vec![0.0; k_dim];
        for row in 0..n {
            let derivatives = if ok {
                rsadj_plan.ode_tape_compartment(&scratch, row).ok()
            } else {
                None
            }
            .map(|value| value.derivatives.clone())
            .unwrap_or_else(|| vec![f64::NAN; k_dim]);
            let v_row = v[row];
            for k in 0..k_dim {
                acc[k] += derivatives[k] * v_row;
            }
        }
        // Issue #93: the forcing term only ever contributes to `dose_index`'s row (state-
        // independent, so never to any other row's own Jacobian) — its `d/d(theta_k)` folds into
        // `acc` the same way that row's tape derivative would have, before the chart rescale.
        let forcing_derivatives = sum_transit_forcing(
            &rsadj_transit_values,
            k_dim,
            &rsadj_transit_history,
            dt_cutoff,
            t,
        )
        .map(|value| value.derivatives)
        .unwrap_or_else(|_| vec![f64::NAN; k_dim]);
        if let Some(target) = transit_index {
            let v_dose = v[target];
            for k in 0..k_dim {
                acc[k] += forcing_derivatives[k] * v_dose;
            }
        }
        for (k, id) in rsadj_param_at.iter().enumerate() {
            let chart = rsadj_chart.get(id).copied().unwrap_or(1.0);
            y[k] = -acc[k] * chart;
        }
        // The extra `dL/dy0` parameters do not enter the right-hand side; an inflow parameter
        // enters its compartment's row with derivative one.
        for k in k_dim..k_dim + extra_params {
            y[k] = 0.0;
        }
        for i in 0..rate_params {
            y[k_dim + extra_params + i] = -v[i];
        }
    };

    let y0_for_init = y0.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for (i, value) in y0_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };
    // `-(dy0/dtheta)^T v` (diffsol's negated adjoint convention, like every closure here).
    let init_sens_adjoint = move |_p: &V, _t: f64, v: &V, y: &mut V| {
        for k in 0..dimension {
            let mut acc = 0.0;
            for (i, row) in y0_sens.iter().enumerate() {
                acc += row[k] * v[i];
            }
            y[k] = -acc;
        }
        // Extra parameter `dimension + i` is `y0[i]` itself (`dy0/dp = 1`), so its adjoint is `-v[i]`.
        for i in 0..extra_params {
            y[dimension + i] = -v[i];
        }
        // An inflow parameter does not move the initial state.
        for i in 0..rate_params {
            y[dimension + extra_params + i] = 0.0;
        }
    };

    // Outputs `0..endpoint_count` are the endpoints' compartments; the next `extra_outputs` are the
    // identity map on the state.
    let out_compartments = endpoint_compartments.clone();
    let out = move |x: &V, _p: &V, _t: f64, y: &mut V| {
        for (e, &compartment) in out_compartments.iter().enumerate() {
            y[e] = x[compartment];
        }
        for i in 0..extra_outputs {
            y[out_compartments.len() + i] = x[i];
        }
    };
    let jac_compartments = endpoint_compartments.clone();
    let out_jac_mul = move |_x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        for (e, &compartment) in jac_compartments.iter().enumerate() {
            y[e] = v[compartment];
        }
        for i in 0..extra_outputs {
            y[jac_compartments.len() + i] = v[i];
        }
    };
    let adj_compartments = endpoint_compartments.clone();
    let out_adj_mul = move |_x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        let offset = adj_compartments.len();
        for i in 0..n {
            let endpoint: f64 = adj_compartments
                .iter()
                .enumerate()
                .filter(|(_, &compartment)| compartment == i)
                .map(|(e, _)| v[e])
                .sum();
            let identity = if extra_outputs > 0 {
                v[offset + i]
            } else {
                0.0
            };
            y[i] = -(endpoint + identity);
        }
    };
    let out_sens_adj = move |_x: &V, _p: &V, _t: f64, _v: &V, y: &mut V| {
        for k in 0..parameter_count {
            y[k] = 0.0;
        }
    };

    // Issue #93: transit forcing's own *derivative* in ktr/n is far more sharply peaked (in time)
    // than the state trajectory it feeds — the state is a smoothed integral of that forcing, so
    // diffsol's forward step-size control (driven by the state's own error estimate) can pass
    // adequately for the state while under-resolving `rhs_sens_adjoint`'s reused checkpoint grid
    // for these two parameters specifically (empirically: the default tolerance below gave a
    // ktr/n gradient error of 2.8%/70% against the dense/finite-difference ground truth; two
    // orders tighter brings both under 1%, see `generic_ode_transit_dosing_adjoint_matches_dense_
    // gradient`). `Direct` dosing keeps the original, already-validated tolerance unchanged.
    let (rtol, atol) = if is_transit {
        (1e-13, 1e-15)
    } else {
        (1e-10, 1e-12)
    };

    let construction_started = std::time::Instant::now();
    let mut problem = OdeBuilder::<M>::new()
        .p(vec![0.0; parameter_count])
        .rtol(rtol)
        .atol(vec![atol; n])
        .sens_rtol(rtol)
        .sens_atol(vec![atol; n])
        .rhs_adjoint_implicit(rhs, jac, rhs_adjoint, rhs_sens_adjoint)
        .init_adjoint(init, init_sens_adjoint, n)
        .out_adjoint_implicit(out, out_jac_mul, out_adj_mul, out_sens_adj, output_count)
        .build()
        .map_err(|e| {
            MantraError::Numerical(format!("generic_ode adjoint solver setup failed: {e}"))
        })?;
    generic_ode_solver_options(
        &mut problem,
        GenericOdeSolverMethod::Bdf,
        solver.tolerances.step_budget,
    );

    let mut s = problem.bdf::<LS>().map_err(|e| {
        MantraError::Numerical(format!("generic_ode adjoint solver setup failed: {e}"))
    })?;
    let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
    let (checkpointer, forward_soln, reached) = recorded(
        drive_checkpointed_forward_run(&mut s, solver.tolerances.step_budget, &times),
        telemetry::SolveOrder::Adjoint,
        n,
        times.len(),
        s.get_statistics(),
        s.problem(),
        construction_wall_time_ns,
    )?;

    let terminal_state = terminal_column.map(|column| {
        (0..n)
            .map(|i| forward_soln[column][endpoint_count + i])
            .collect::<Vec<f64>>()
    });
    if link.forward_only {
        return Ok(AdjointChunkResult {
            predictions: Vec::new(),
            gradient: vec![0.0; dimension],
            terminal_state,
            dy0: None,
            rate_cotangent: None,
        });
    }

    let mut predictions = Vec::with_capacity(observation_records.len());
    let ctx = *problem.context();
    let mut dgdu_mat = ctx.dense_mat_zeros::<V>(output_count, times.len());
    for (record, &column) in observation_records.iter().copied().zip(&record_columns) {
        let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
        let pred = forward_soln[column][endpoint];
        let Some(mut prediction) = value_only_prediction(subject, record, endpoint, pred) else {
            continue;
        };
        prediction.lag = link
            .lags
            .as_ref()
            .and_then(|lags| lags.get(&(prediction.source_row, endpoint)).copied());
        // The state the record's likelihood reads (issue #197), from the identity outputs.
        let reads = &model.endpoints[endpoint].state_reads;
        if !reads.is_empty() {
            prediction.state = Some(crate::RecordState {
                values: reads
                    .iter()
                    .map(|&i| {
                        (
                            ode.compartments[i].clone(),
                            forward_soln[column][endpoint_count + i],
                        )
                    })
                    .collect(),
                carried: crate::CarriedState::None,
            });
        }
        // Records of one endpoint that share a time share a cell; their seeds add.
        let contribution = dgdu(&prediction)?;
        let seeded = dgdu_mat.get_index(endpoint, column);
        dgdu_mat.set_index(endpoint, column, seeded + contribution.prediction);
        for (&i, seed) in reads.iter().zip(&contribution.state) {
            let seeded = dgdu_mat.get_index(endpoint_count + i, column);
            dgdu_mat.set_index(endpoint_count + i, column, seeded + seed);
        }
        predictions.push(prediction);
    }
    if let (Some(column), Some(terminal)) = (terminal_column, &link.terminal) {
        for (i, seed) in terminal.seed.iter().enumerate() {
            let seeded = dgdu_mat.get_index(endpoint_count + i, column);
            dgdu_mat.set_index(endpoint_count + i, column, seeded + seed);
        }
    }

    let adjoint_solver = bdf_adjoint_solver(&problem, checkpointer, s, 1).map_err(|e| {
        MantraError::Numerical(format!("generic_ode adjoint backward solve failed: {e}"))
    })?;
    // The backward pass applies a time's seed only at or before the forward solve's end, so a
    // last time read where the solver stopped a rounding short of it is given as that time.
    if let Some(last) = times.last_mut() {
        *last = last.min(reached);
    }
    let (state, _) = adjoint_solver
        .solve_adjoint_backwards_pass(&times, &[&dgdu_mat])
        .map_err(|e| ode_solver_failure("generic_ode adjoint backward solve failed", e))?;
    let sg = state.into_common().sg;
    let gradient: Vec<f64> = (0..dimension).map(|k| sg[0][k]).collect();
    let dy0 = (extra_params > 0).then(|| (0..n).map(|i| sg[0][dimension + i]).collect());
    let rate_cotangent = (rate_params > 0).then(|| {
        (0..n)
            .map(|i| sg[0][dimension + extra_params + i])
            .collect()
    });

    Ok(AdjointChunkResult {
        predictions,
        gradient,
        terminal_state,
        dy0,
        rate_cotangent,
    })
}

/// Seeds `fixed`/`random` as plain natural-scale `f64` values (no `ForwardValue`/dual at all) —
/// `simulate_subject_ode_forward_adjoint`'s own seeding, since its forward pass never carries
/// tangents (see that function's doc comment).
pub(crate) fn plain_fixed_and_random(
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> (BTreeMap<SemanticId, f64>, BTreeMap<SemanticId, f64>) {
    let fixed = model
        .model
        .parameters
        .iter()
        .map(|parameter| (parameter.id.clone(), parameter.value))
        .collect();
    let random = model
        .eta_ids
        .iter()
        .cloned()
        .zip(eta.iter().copied())
        .collect();
    (fixed, random)
}

/// Packs a `SecondOrderDual` into a flat `[value, gradient(dimension), hessian(dimension^2,
/// dense row-major)]` chunk — the augmented diffsol state representation
/// `solve_ode_segment_second_order` integrates with diffsol's *plain* (non-`_sens`) solver, since
/// diffsol's own sensitivity API is first-order only (see this module's doc comment). Round-trips
/// exactly with `unpack_second_order` (`second_order_pack_unpack_round_trips`).
fn pack_second_order(dual: &SecondOrderDual) -> Vec<f64> {
    let dimension = dual.gradient.len();
    let mut packed = Vec::with_capacity(second_order_chunk_len(dimension));
    packed.push(dual.value);
    packed.extend_from_slice(&dual.gradient);
    packed.extend_from_slice(dual.hessian.as_flat());
    packed
}

/// Inverse of `pack_second_order`: `chunk` must be exactly one compartment's
/// `second_order_chunk_len(dimension)`-long slice.
fn unpack_second_order(chunk: &[f64], dimension: usize) -> SecondOrderDual {
    let value = chunk[0];
    let gradient = chunk[1..1 + dimension].to_vec();
    let hessian = mantra_model::FlatSquare::from_flat(
        dimension,
        chunk[1 + dimension..1 + dimension + dimension * dimension].to_vec(),
    );
    SecondOrderDual {
        value,
        gradient,
        hessian,
    }
}

/// Number of scalars one compartment's `SecondOrderDual` occupies in the packed augmented state:
/// `1` (value) + `dimension` (gradient) + `dimension^2` (dense Hessian).
fn second_order_chunk_len(dimension: usize) -> usize {
    1 + dimension + dimension * dimension
}

/// Issue #130 Phase 2 (second-order only so far): for `pack_second_order`'s dense, non-canonical
/// `[value, d1[0..dimension], d2[0..dimension][0..dimension]]` layout, the flat slot indices whose
/// augmented RHS has a genuine Faà-di-Bruno dependency on `beta`'s own state component — i.e. every
/// slot whose multi-index is a proper super-multiset of `beta`'s. `beta == 0` (value) affects every
/// higher-order slot (the empty multi-index is a sub-multiset of everything); `beta == 1 + i`
/// (gradient `i`) affects every Hessian slot touching index `i` (`hess[i][*]` and `hess[*][i]`,
/// since the dense layout stores both symmetric halves); a Hessian slot (order 2, the top order
/// `SecondOrderDual` carries) has no dependents, so this returns `Vec::new()` for it. Used by
/// `ode.rs`'s `jac` closure (forward direction: which outputs does probing `beta` affect) and, via
/// [`second_order_coupling_dependencies`], by `SharedBlockLU` (reverse: which inputs does solving
/// `alpha` need).
fn second_order_coupling_affected(beta: usize, dimension: usize, chunk_len: usize) -> Vec<usize> {
    if beta == 0 {
        (1..chunk_len).collect()
    } else if beta <= dimension {
        let i = beta - 1;
        let mut affected: Vec<usize> = (0..dimension)
            .flat_map(|j| {
                [
                    1 + dimension + i * dimension + j,
                    1 + dimension + j * dimension + i,
                ]
            })
            .collect();
        affected.sort_unstable();
        affected.dedup();
        affected
    } else {
        Vec::new()
    }
}

/// The inverse of [`second_order_coupling_affected`] — for each slot `alpha`, the lower-order
/// slots its own augmented RHS depends on, in the exact form `SharedBlockLU`'s forward substitution
/// needs (see `crate::shared_block_solver`). Every `beta` in `dependencies[alpha]` has strictly
/// lower packed-slot index than `alpha`, and the packed layout is already ordered by increasing
/// derivative order, so solving slots `0..chunk_len` in order guarantees every dependency is
/// already solved by the time it's needed.
fn second_order_coupling_dependencies(dimension: usize, chunk_len: usize) -> Vec<Vec<usize>> {
    let mut dependencies = vec![Vec::new(); chunk_len];
    for beta in 0..chunk_len {
        for alpha in second_order_coupling_affected(beta, dimension, chunk_len) {
            dependencies[alpha].push(beta);
        }
    }
    dependencies
}

/// Issue #130 Phase 2: FD step-size convention for [`solve_ode_segment_second_order`]'s off-diagonal
/// coupling probes — same rationale as `rodas4::build_fd_jacobian`'s `FD_RELATIVE_STEP`/
/// `FD_STEP_FLOOR` (`sqrt(f64::EPSILON)`, floored so a near-zero probe still gets a usable step),
/// adapted to a Jacobian-*vector*-product step (scaled by the probe direction's own norm, not a
/// single component) rather than a per-column step.
const SECOND_ORDER_COUPLING_FD_RELATIVE_STEP: f64 = 1.490_116_119_384_765_6e-8;
const SECOND_ORDER_COUPLING_FD_NORM_FLOOR: f64 = 1e-8;

/// Per-thread storage `evaluate_augmented_second_order_rhs` reuses between calls.
struct SecondOrderRhsWorkspace {
    state_map: BTreeMap<SemanticId, SecondOrderDual>,
    chunk: Vec<f64>,
}

thread_local! {
    static SECOND_ORDER_RHS: RefCell<SecondOrderRhsWorkspace> = const {
        RefCell::new(SecondOrderRhsWorkspace {
            state_map: BTreeMap::new(),
            chunk: Vec::new(),
        })
    };
}

/// Shared by `solve_ode_segment_second_order`'s `rhs` closure and its Phase 2 off-diagonal coupling
/// probes: one full nonlinear evaluation of the augmented second-order RHS at packed state `x`,
/// written into `y`. Factored out so the coupling probes below can call the *exact* same RHS the
/// residual uses (never an approximation), matching `rodas4::build_fd_jacobian`'s own rationale for
/// forward-differencing the real RHS rather than hand-deriving Faà-di-Bruno coupling formulas.
#[allow(clippy::too_many_arguments)]
fn evaluate_augmented_second_order_rhs(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    fixed: &BTreeMap<SemanticId, SecondOrderDual>,
    random: &BTreeMap<SemanticId, SecondOrderDual>,
    scratch: &mut Vec<SecondOrderDual>,
    infusion_rates: &[f64],
    dimension: usize,
    chunk_len: usize,
    n: usize,
    x: &V,
    y: &mut V,
) {
    // The unpacked state is reused from the previous call on this thread: this runs on every
    // solver step, and rebuilding the map (a key `String`, a chunk `Vec`, a gradient and a Hessian
    // per compartment) was a large share of the second-order solve's allocations. Not re-entrant:
    // nothing the tape evaluator calls comes back here.
    SECOND_ORDER_RHS.with(|cell| {
        let workspace = &mut *cell.borrow_mut();
        let state_map = &mut workspace.state_map;
        let chunk = &mut workspace.chunk;
        chunk.resize(chunk_len, 0.0);
        for (i, id) in compartments.iter().enumerate() {
            let base = i * chunk_len;
            for (k, slot) in chunk.iter_mut().enumerate() {
                *slot = x[base + k];
            }
            match state_map.get_mut(id) {
                Some(dual) if dual.gradient.len() == dimension => {
                    dual.value = chunk[0];
                    dual.gradient.copy_from_slice(&chunk[1..1 + dimension]);
                    dual.hessian
                        .as_flat_mut()
                        .copy_from_slice(&chunk[1 + dimension..]);
                }
                _ => {
                    state_map.insert(id.clone(), unpack_second_order(chunk, dimension));
                }
            }
        }
        let ok = tape_forward(plan, fixed, random, state_map, scratch).is_ok();
        for i in 0..n {
            let base = i * chunk_len;
            let nan;
            let derivative = match if ok {
                plan.ode_tape_compartment(scratch, i).ok()
            } else {
                None
            } {
                Some(derivative) => derivative,
                None => {
                    nan = SecondOrderDual::constant(f64::NAN, dimension);
                    &nan
                }
            };
            // `pack_second_order` written straight into the solver's output vector.
            y[base] = derivative.value + infusion_rates[i];
            for (k, value) in derivative.gradient.iter().enumerate() {
                y[base + 1 + k] = *value;
            }
            for (k, value) in derivative.hessian.as_flat().iter().enumerate() {
                y[base + 1 + dimension + k] = *value;
            }
        }
    });
}

/// The widest second-order jet the fixed-width right-hand side is instantiated for (issue #256,
/// gate D stage 2). Wider jets, and any solve with a `Smooth` covariate override, use the dynamic
/// `SecondOrderDual` path above, which is the reference the fixed path is bit-identical to.
const FIXED_WIDTH_RHS_MAX: usize = 8;

/// [`evaluate_augmented_second_order_rhs`] over `SecondOrderFixed<N>`: the same unpack, tape walk
/// and pack, with the fixed and random leaves converted once per solve and every jet on the stack.
/// The tape's arithmetic is bit-identical to the dynamic path's (`SecondOrderFixed`'s own test and
/// `validation/generic_ode_speed/reports/stage2_256_invariance.json`), including the NaN a failed
/// tape evaluation packs.
struct FixedWidthRhs<const N: usize> {
    /// The tape's leaves as slices in its own order (`ExecutableModelPlan::ode_tape_leaf_ids`), so no id is compared per call.
    fixed: Vec<SecondOrderFixed<N>>,
    random: Vec<SecondOrderFixed<N>>,
    state: RefCell<Vec<SecondOrderFixed<N>>>,
    /// The compartment each entry of `state` is the leaf of.
    state_compartment: Vec<usize>,
    scratch: RefCell<Vec<SecondOrderFixed<N>>>,
    /// The tape as a recorded program, where a back end is installed (issue #425).
    program: RefCell<Option<crate::kernel_program::tape_program::TapeProgram>>,
}

impl<const N: usize> FixedWidthRhs<N> {
    /// `None` for a jet of another width, or when the tape reads a leaf the maps do not hold (the dynamic path then reports it per
    /// call, as it always has).
    fn new(
        plan: &ExecutableModelPlan,
        compartments: &[SemanticId],
        fixed: &BTreeMap<SemanticId, SecondOrderDual>,
        random: &BTreeMap<SemanticId, SecondOrderDual>,
    ) -> Option<Self> {
        if !fixed
            .values()
            .chain(random.values())
            .all(|value| value.gradient.len() == N && value.hessian.len() == N)
        {
            return None;
        }
        let (fixed_ids, random_ids, state_ids) = plan.ode_tape_leaf_ids()?;
        let slice = |map: &BTreeMap<SemanticId, SecondOrderDual>, ids: &[SemanticId]| {
            ids.iter()
                .map(|id| {
                    map.get(id)
                        .map(SecondOrderFixed::<N>::from_dynamic)
                        .or_else(|| {
                            // An unset dose-input slot is no input (issue #197).
                            mantra_model::is_dose_input_slot(id)
                                .then(|| SecondOrderFixed::<N>::constant(0.0, N))
                        })
                })
                .collect::<Option<Vec<_>>>()
        };
        let state_compartment = state_ids
            .iter()
            .map(|id| compartments.iter().position(|c| c == id))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            fixed: slice(fixed, fixed_ids)?,
            random: slice(random, random_ids)?,
            state: RefCell::new(vec![
                SecondOrderFixed::<N>::constant(0.0, N);
                state_ids.len()
            ]),
            state_compartment,
            scratch: RefCell::new(Vec::new()),
            program: RefCell::new(
                crate::kernel_program::tape_program::TapeProgram::second_order(plan, N),
            ),
        })
    }

    /// The tape at the leaves as set, by its recorded program (issue #425), written where the
    /// walk writes it; `false` where the walk must run.
    fn run_in_program(
        &self,
        plan: &ExecutableModelPlan,
        state: &[SecondOrderFixed<N>],
        scratch: &mut Vec<SecondOrderFixed<N>>,
    ) -> bool {
        let mut program = self.program.borrow_mut();
        let Some(program) = program.as_mut() else {
            return false;
        };
        program.inputs.clear();
        for leaf in self.fixed.iter().chain(&self.random).chain(state) {
            program.inputs.push(leaf.value);
            program.inputs.extend_from_slice(&leaf.gradient);
            for row in &leaf.hessian {
                program.inputs.extend_from_slice(row);
            }
        }
        if !program.run(plan) {
            return false;
        }
        if scratch.len() != program.slots {
            *scratch = vec![SecondOrderFixed::<N>::constant(0.0, N); program.slots];
        }
        // `as_chunks` needs an expression in a const argument, which is not stable.
        #[allow(clippy::chunks_exact_to_as_chunks)]
        for (&slot, output) in program
            .output_slots
            .iter()
            .zip(program.outputs.chunks_exact(1 + N + N * N))
        {
            scratch[slot] = SecondOrderFixed {
                value: output[0],
                gradient: std::array::from_fn(|i| output[1 + i]),
                hessian: std::array::from_fn(|i| {
                    std::array::from_fn(|j| output[1 + N + i * N + j])
                }),
            };
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        plan: &ExecutableModelPlan,
        infusion_rates: &[f64],
        chunk_len: usize,
        n: usize,
        x: &V,
        y: &mut V,
    ) {
        let mut state = self.state.borrow_mut();
        for (dual, &compartment) in state.iter_mut().zip(&self.state_compartment) {
            let base = compartment * chunk_len;
            dual.value = x[base];
            for k in 0..N {
                dual.gradient[k] = x[base + 1 + k];
                for l in 0..N {
                    dual.hessian[k][l] = x[base + 1 + N + k * N + l];
                }
            }
        }
        let mut scratch = self.scratch.borrow_mut();
        let ok = self.run_in_program(plan, &state, &mut scratch)
            || plan
                .ode_tape_forward_indexed(&self.fixed, &self.random, &state, &mut scratch)
                .is_ok();
        if (0..x.len()).all(|i| x[i].is_finite()) {
            crate::step_trace::record_tape_evaluation((0..n).map(|i| x[i * chunk_len]), !ok);
        }
        for i in 0..n {
            let base = i * chunk_len;
            let derivative = if ok {
                plan.ode_tape_compartment(&scratch, i).ok().copied()
            } else {
                None
            };
            // The dynamic path's failure value: a NaN value with a zero gradient and Hessian.
            let derivative = derivative.unwrap_or_else(|| SecondOrderFixed::constant(f64::NAN, N));
            y[base] = derivative.value + infusion_rates[i];
            for k in 0..N {
                y[base + 1 + k] = derivative.gradient[k];
                for l in 0..N {
                    y[base + 1 + N + k * N + l] = derivative.hessian[k][l];
                }
            }
        }
    }
}

/// One width's [`FixedWidthRhs`], chosen once per solve from the seeded jet width.
enum FastSecondOrderRhs {
    W1(FixedWidthRhs<1>),
    W2(FixedWidthRhs<2>),
    W3(FixedWidthRhs<3>),
    W4(FixedWidthRhs<4>),
    W5(FixedWidthRhs<5>),
    W6(FixedWidthRhs<6>),
    W7(FixedWidthRhs<7>),
    W8(FixedWidthRhs<8>),
}

/// What every call to the second-order augmented right-hand side shares for one solve: the plan,
/// the compartments, the seeded `fixed` / `random` leaves, and either a fixed-width fast path (the
/// seeded width is 1..=[`FIXED_WIDTH_RHS_MAX`]) or the dynamic `SecondOrderDual` scratch.
struct SecondOrderRhsEvaluator {
    plan: Rc<ExecutableModelPlan>,
    compartments: Vec<SemanticId>,
    fixed: BTreeMap<SemanticId, SecondOrderDual>,
    random: BTreeMap<SemanticId, SecondOrderDual>,
    dynamic_scratch: RefCell<Vec<SecondOrderDual>>,
    fast: Option<FastSecondOrderRhs>,
}

impl SecondOrderRhsEvaluator {
    fn new(
        plan: &Rc<ExecutableModelPlan>,
        compartments: &[SemanticId],
        fixed: &BTreeMap<SemanticId, SecondOrderDual>,
        random: &BTreeMap<SemanticId, SecondOrderDual>,
    ) -> Self {
        let width = fixed
            .values()
            .next()
            .map_or(0, |value| value.gradient.len());
        let fast = match width {
            1 => FixedWidthRhs::new(plan, compartments, fixed, random).map(FastSecondOrderRhs::W1),
            2 => FixedWidthRhs::new(plan, compartments, fixed, random).map(FastSecondOrderRhs::W2),
            3 => FixedWidthRhs::new(plan, compartments, fixed, random).map(FastSecondOrderRhs::W3),
            4 => FixedWidthRhs::new(plan, compartments, fixed, random).map(FastSecondOrderRhs::W4),
            5 => FixedWidthRhs::new(plan, compartments, fixed, random).map(FastSecondOrderRhs::W5),
            6 => FixedWidthRhs::new(plan, compartments, fixed, random).map(FastSecondOrderRhs::W6),
            7 => FixedWidthRhs::new(plan, compartments, fixed, random).map(FastSecondOrderRhs::W7),
            8 => FixedWidthRhs::new(plan, compartments, fixed, random).map(FastSecondOrderRhs::W8),
            _ => None,
        };
        debug_assert!(width <= FIXED_WIDTH_RHS_MAX || fast.is_none());
        Self {
            plan: plan.clone(),
            compartments: compartments.to_vec(),
            fixed: fixed.clone(),
            random: random.clone(),
            dynamic_scratch: RefCell::new(Vec::new()),
            fast,
        }
    }

    /// One evaluation at packed state `x` into `y`. `fixed_override` is a per-call replacement of
    /// the `fixed` leaves (a `Smooth` covariate's value at the current time); it always takes the
    /// dynamic path, since the fixed-width leaves are converted once.
    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &self,
        fixed_override: Option<&BTreeMap<SemanticId, SecondOrderDual>>,
        infusion_rates: &[f64],
        dimension: usize,
        chunk_len: usize,
        n: usize,
        x: &V,
        y: &mut V,
    ) {
        if fixed_override.is_none() {
            let plan = &*self.plan;
            macro_rules! fast {
                ($rhs:expr) => {
                    return $rhs.evaluate(plan, infusion_rates, chunk_len, n, x, y)
                };
            }
            match &self.fast {
                Some(FastSecondOrderRhs::W1(rhs)) => fast!(rhs),
                Some(FastSecondOrderRhs::W2(rhs)) => fast!(rhs),
                Some(FastSecondOrderRhs::W3(rhs)) => fast!(rhs),
                Some(FastSecondOrderRhs::W4(rhs)) => fast!(rhs),
                Some(FastSecondOrderRhs::W5(rhs)) => fast!(rhs),
                Some(FastSecondOrderRhs::W6(rhs)) => fast!(rhs),
                Some(FastSecondOrderRhs::W7(rhs)) => fast!(rhs),
                Some(FastSecondOrderRhs::W8(rhs)) => fast!(rhs),
                None => {}
            }
        }
        evaluate_augmented_second_order_rhs(
            &self.plan,
            &self.compartments,
            fixed_override.unwrap_or(&self.fixed),
            &self.random,
            &mut self.dynamic_scratch.borrow_mut(),
            infusion_rates,
            dimension,
            chunk_len,
            n,
            x,
            y,
        );
    }
}

fn augmented_second_order_len(n_compartments: usize, dimension: usize) -> usize {
    n_compartments * second_order_chunk_len(dimension)
}

/// A `GenericOde` component's boundary state at one event-record time, tracked to second order:
/// each compartment's value plus its exact gradient *and* Hessian in whichever coordinate
/// `fixed`/`random` were seeded with (eta-only via `seed_eta_second_order`, or wider once a joint
/// seeding function exists) — the `SecondOrderDual` sibling of `OdeState`.
#[derive(Debug, Clone)]
struct OdeStateSecondOrder {
    compartments: Vec<SecondOrderDual>,
    infusion_rates: Vec<f64>,
    /// Resolved `(nominal_time, amount)` dose history for `Transit` dosing (issue #93) —
    /// empty and unused for `Direct` dosing, mirroring `transit_absorption.rs`'s own
    /// non-collapsible history (t^(N-1) does not compose across segments).
    transit_history: Vec<(f64, f64)>,
    time: f64,
}

/// One diffsol solve advancing `state` by `target - state.time`, computing exact second-order
/// forward-over-forward sensitivities via the augmented-state design in this module's doc comment:
/// each compartment's `SecondOrderDual` is packed into diffsol's plain (non-`_sens`) state vector,
/// and `ExecutableModelPlan::ode_derivative_forward::<SecondOrderDual>` — already generic,
/// unchanged from the analytical kernel's own use of it — produces the augmented system's RHS
/// (value, gradient-ODE-RHS, Hessian-ODE-RHS) in one evaluation per compartment, with zero
/// hand-derived product-rule terms.
///
/// The Newton `jac` closure diffsol needs for its implicit BDF step uses a block-diagonal,
/// order-broadcast preconditioner: for each of the `second_order_chunk_len` sensitivity-order
/// "slots" (the value slot, then each gradient slot, then each Hessian slot), the Jacobian of
/// *that slot's own* augmented-RHS entry with respect to *that same slot's own* state entry is
/// exactly `f_y` (the ordinary state-only Jacobian) — independent of which slot, since only the
/// value slot's own `y` enters every compartment's derivative expression at all (a `GenericOde`
/// component's `Expression` tree references `State{id}` leaves directly; it never differentiates
/// through the *sensitivity* variables). This is legitimate even though it is not the augmented
/// system's *exact* Jacobian (which would need third derivatives of the original RHS to capture
/// cross-slot coupling): BDF's implicit stage solves a root defined by the exact residual (`rhs`,
/// computed via the full `SecondOrderDual` evaluation above at every Newton iterate); an
/// approximate Jacobian only affects the correction step's convergence rate toward that root, not
/// which root is found. Reuses exactly the same order-1 JVP evaluation `solve_ode_segment`'s own
/// `jac` closure performs, just once per slot instead of once overall.
///
/// Diffsol never sees the whole-trajectory state; this integrates one segment at a time from an
/// already-known `(value, gradient, Hessian)` boundary, exactly like `solve_ode_segment`.
#[allow(clippy::too_many_arguments)]
fn solve_ode_segment_second_order(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeStateSecondOrder,
    target: f64,
    fixed: &BTreeMap<SemanticId, SecondOrderDual>,
    random: &BTreeMap<SemanticId, SecondOrderDual>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
    order: telemetry::SolveOrder,
    smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
) -> Result<OdeStateSecondOrder> {
    let reads_time = rhs_reads_time(ode, smooth);
    if method == GenericOdeSolverMethod::Auto {
        return solve_with_auto_fallback(method, |m| {
            solve_ode_segment_second_order(
                ode, plan, state, target, fixed, random, m, tolerances, order, smooth,
            )
        });
    }
    let dt = target - state.time;
    if dt < 0.0 {
        return Err(MantraError::Validation(
            "events are not time ordered".into(),
        ));
    }
    if dt == 0.0 {
        return Ok(state.clone());
    }

    let n = ode.compartments.len();
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.gradient.len());
    let chunk_len = second_order_chunk_len(dimension);
    let augmented_len = augmented_second_order_len(n, dimension);

    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    for compartment in &state.compartments {
        if !compartment.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite state passed to the generic_ode solver".into(),
            ));
        }
    }

    let transit_index = transit_target_index(ode);

    let y0_packed: Vec<f64> = state
        .compartments
        .iter()
        .flat_map(pack_second_order)
        .collect();

    let compartment_ids = ode.compartments.clone();
    let infusion_rates = state.infusion_rates.clone();
    let transit_history = state.transit_history.clone();
    // Absolute time in the closures below is `segment_start + t` (`closure_time_base`).
    let segment_start = closure_time_base(method, state.time);
    // Issue #93: resolved once at full `SecondOrderDual` order (gradient + Hessian already
    // seeded in `fixed`/`random`, unlike `solve_ode_segment`'s per-direction `sens` probing), and
    // packed the same way `derivatives[i]`'s own tape output is below — `None` for `Direct`
    // dosing, so `sum_transit_forcing` contributes zero unconditionally. The off-diagonal
    // coupling probes (Phase 2, below) never need it: they evaluate
    // `evaluate_augmented_second_order_rhs` at two `x` values and subtract, and the forcing is
    // state-independent, so it would cancel exactly even if included — cleaner to just omit it
    // there rather than thread a state-independent term through a state-Jacobian computation.
    let rhs_fixed_values: BTreeMap<SemanticId, f64> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let rhs_random_values: BTreeMap<SemanticId, f64> = random
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let dt_cutoff =
        generic_ode_transit_dt_cutoff(ode, plan, &rhs_fixed_values, &rhs_random_values)?;
    let rhs_transit_values = resolve_generic_ode_transit_values(ode, plan, fixed, random)?;
    let rhs_transit_history = transit_history.clone();

    let rhs_eval = SecondOrderRhsEvaluator::new(plan, &compartment_ids, fixed, random);
    let rhs_smooth = smooth.clone();
    let rhs_infusion_rates = infusion_rates.clone();
    let rhs = move |x: &V, _p: &V, t: f64, y: &mut V| {
        // Issue #215: the `SecondOrderDual` sibling of `solve_ode_segment`'s identical `Smooth`
        // handling (issue #60, Stage 3) — a `Smooth`-imputed covariate is a genuine function of
        // diffsol's own segment-local `t`, offset back to the subject's absolute timeline by
        // `segment_start` (see `solve_ode_segment`'s doc comment on that offset).
        let fixed_now = if rhs_smooth.is_empty() {
            None
        } else {
            Some(smooth_covariate_fixed_map(
                &rhs_eval.fixed,
                &rhs_smooth,
                segment_start + t,
                dimension,
            ))
        };
        rhs_eval.evaluate(
            fixed_now.as_ref(),
            &rhs_infusion_rates,
            dimension,
            chunk_len,
            n,
            x,
            y,
        );
        // A domain violation inside `transit_input_rate` (exploratory Newton iterations probing
        // a non-positive `ktr`/`n`) propagates as NaN here too, matching `ode_tape_forward`'s own
        // convention above — diffsol's step-size controller rejects and retries.
        let forcing_packed = sum_transit_forcing(
            &rhs_transit_values,
            dimension,
            &rhs_transit_history,
            dt_cutoff,
            segment_start + t,
        )
        .map(|forcing| pack_second_order(&forcing))
        .unwrap_or_else(|_| vec![f64::NAN; chunk_len]);
        if let Some(target) = transit_index {
            let base = target * chunk_len;
            for (k, delta) in forcing_packed.into_iter().enumerate() {
                y[base + k] += delta;
            }
        }
    };

    // Issue #130 Phase 2: off-diagonal coupling captures -- a second, `SecondOrderDual`-based
    // evaluation path alongside the diagonal probe below, used only for slots with higher-order
    // dependents (value, each gradient component) to finite-difference the coupling terms
    // `SharedBlockLU` forward-substitutes with (see `evaluate_augmented_second_order_rhs` and
    // `second_order_coupling_affected`'s doc comments).
    let coupling_eval = SecondOrderRhsEvaluator::new(plan, &compartment_ids, fixed, random);
    let coupling_dependencies = second_order_coupling_dependencies(dimension, chunk_len);
    let coupling_smooth = smooth.clone();
    // Issue #130 Phase 2 cost fix: `rhs(x)` is the same for every slot *and every `jac()` call*
    // within one linearisation point (diffsol calls `jac()` many times with the same `x`, varying
    // `v`, to assemble one matrix) — caching it here, keyed by `x`'s own values, instead of inside
    // the closure body (which recomputed it fresh on every call touching a coupling-bearing slot)
    // cuts a decision-gate run's coupling-probe RHS evaluations roughly in half. Issue #215: a
    // `Smooth`-imputed covariate makes the baseline `t`-dependent too (not just `x`-dependent), so
    // the cache key gains `t` alongside `x` — a provable no-op when `smooth` is empty, since `t`
    // is then irrelevant to the evaluation and every call shares one `x`-only cache exactly as
    // before.
    let coupling_baseline_cache: RefCell<Option<(Vec<f64>, f64, V)>> = RefCell::new(None);

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`v`, so build once.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let jac_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let jac_state = RefCell::new(state_leaf_template(&jac_compartments, 1));
    let jac_smooth = smooth.clone();
    let rhs_infusion_rates = infusion_rates.clone();
    let jac = move |x: &V, _p: &V, t: f64, v: &V, y: &mut V| {
        // Issue #130 Phase 2: a Hessian output slot can now receive contributions from three
        // different `slot` iterations below (value, and its two gradient indices), and those
        // additions must land on a known-zero base regardless of visitation order — so every
        // position is explicitly zeroed once up front, and every write below is `+=`, never `=`.
        for k in 0..n * chunk_len {
            y[k] = 0.0;
        }
        // Issue #215: computed once per `jac` call (not per `slot`), since a `Smooth`-imputed
        // covariate's value depends only on `t`, which is fixed for the whole call — mirrors
        // `solve_ode_segment`'s `jac` closure's identical single override per call.
        let fixed_map_now = if jac_smooth.is_empty() {
            None
        } else {
            Some(smooth_covariate_fixed_map(
                &fixed_map,
                &jac_smooth,
                segment_start + t,
                1,
            ))
        };
        let coupling_fixed_now = if jac_smooth.is_empty() {
            None
        } else {
            Some(smooth_covariate_fixed_map(
                &coupling_eval.fixed,
                &coupling_smooth,
                segment_start + t,
                dimension,
            ))
        };
        for slot in 0..chunk_len {
            // See the identical optimization (and its correctness argument) in
            // `solve_ode_segment_higher_order`'s `jac` closure: a JVP restricted to one tensor
            // slot is linear in that slot's `v` entries alone, so an all-zero slot contributes
            // exactly zero (to its own diagonal *and* to Phase 2's off-diagonal coupling targets,
            // by the same linearity argument) and every probe below can be skipped.
            if (0..n).all(|i| v[i * chunk_len + slot] == 0.0) {
                continue;
            }
            let mut state_map = jac_state.borrow_mut();
            for (i, id) in jac_compartments.iter().enumerate() {
                let base = i * chunk_len;
                set_state_leaf(&mut state_map, id, x[base], Some(v[base + slot]));
            }
            {
                let mut scratch = jac_scratch.borrow_mut();
                let ok = tape_forward(
                    &jac_plan,
                    fixed_map_now.as_ref().unwrap_or(&fixed_map),
                    &random_map,
                    &state_map,
                    &mut scratch,
                )
                .is_ok();
                for i in 0..n {
                    let base = i * chunk_len;
                    let diagonal = if ok {
                        jac_plan
                            .ode_tape_compartment(&scratch, i)
                            .map(|value| value.derivatives[0])
                            .unwrap_or(f64::NAN)
                    } else {
                        f64::NAN
                    };
                    y[base + slot] += diagonal;
                }
            }

            // Issue #130 Phase 2: off-diagonal coupling, restricted to slots with higher-order
            // dependents (value, each gradient component) — a Hessian slot's own probe has none.
            let affected = second_order_coupling_affected(slot, dimension, chunk_len);
            if affected.is_empty() {
                continue;
            }
            let ctx = *x.context();

            {
                let mut cache = coupling_baseline_cache.borrow_mut();
                let stale = match cache.as_ref() {
                    Some((cached_x, cached_t, _)) => {
                        *cached_t != t || (0..n * chunk_len).any(|k| cached_x[k] != x[k])
                    }
                    None => true,
                };
                if stale {
                    let mut baseline = V::zeros(n * chunk_len, ctx);
                    coupling_eval.evaluate(
                        coupling_fixed_now.as_ref(),
                        &rhs_infusion_rates,
                        dimension,
                        chunk_len,
                        n,
                        x,
                        &mut baseline,
                    );
                    let x_snapshot: Vec<f64> = (0..n * chunk_len).map(|k| x[k]).collect();
                    *cache = Some((x_snapshot, t, baseline));
                }
            }

            // Jacobian-vector-product step, scaled to the probe direction's own norm (not a
            // single component's magnitude) since `v` at this slot may differ per compartment —
            // same relative-step convention as `rodas4::build_fd_jacobian`, adapted from a
            // per-column to a per-direction step.
            let mut norm_v_sq = 0.0;
            let mut norm_x_sq = 0.0;
            for i in 0..n {
                let vi = v[i * chunk_len + slot];
                let xi = x[i * chunk_len + slot];
                norm_v_sq += vi * vi;
                norm_x_sq += xi * xi;
            }
            let h = SECOND_ORDER_COUPLING_FD_RELATIVE_STEP * (1.0 + norm_x_sq.sqrt())
                / norm_v_sq.sqrt().max(SECOND_ORDER_COUPLING_FD_NORM_FLOOR);

            let mut x_perturbed = x.clone();
            for i in 0..n {
                let base = i * chunk_len;
                x_perturbed[base + slot] = x[base + slot] + h * v[base + slot];
            }
            let mut perturbed = V::zeros(n * chunk_len, ctx);
            coupling_eval.evaluate(
                coupling_fixed_now.as_ref(),
                &rhs_infusion_rates,
                dimension,
                chunk_len,
                n,
                &x_perturbed,
                &mut perturbed,
            );

            let cache = coupling_baseline_cache.borrow();
            let baseline = &cache.as_ref().expect("populated just above").2;
            for i in 0..n {
                let base = i * chunk_len;
                for &alpha in &affected {
                    y[base + alpha] += (perturbed[base + alpha] - baseline[base + alpha]) / h;
                }
            }
        }
    };

    let y0_packed_for_init = y0_packed.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for (i, value) in y0_packed_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };

    // Same tolerance choice as `solve_ode_segment` (mid-range of the tolerance sweep validated in
    // `validation/solver-spike/README.md`).
    let rtol = tolerances.rtol;

    let extract = |y: &V| -> Vec<SecondOrderDual> {
        (0..n)
            .map(|i| {
                let base = i * chunk_len;
                let chunk: Vec<f64> = (0..chunk_len).map(|k| y[base + k]).collect();
                unpack_second_order(&chunk, dimension)
            })
            .collect()
    };

    let construction_started = std::time::Instant::now();
    let mut problem = OdeBuilder::<M>::new()
        .rtol(rtol)
        .atol(augmented_atol(
            tolerances.tolerances,
            &ode.compartments,
            augmented_len,
            chunk_len,
        )?)
        .rhs_implicit(rhs, jac)
        .init(init, augmented_len)
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;
    generic_ode_solver_options(&mut problem, method, tolerances.step_budget);

    // Issue #130 Phase 1+2: shares one `f_y` factorization across every augmented slot (Phase 1,
    // see `solve_ode_segment_directional`'s identical rationale) *and* forward-substitutes the
    // `jac` closure's new off-diagonal coupling terms (Phase 2, this function only so far) via
    // `coupling_dependencies` — see `crate::shared_block_solver`'s module doc comment.
    let _shared_block_layout_guard =
        SharedBlockLayoutGuard::new(n, chunk_len, coupling_dependencies);
    let compartments = match method {
        GenericOdeSolverMethod::Auto => return Err(auto_method_unsupported()),
        GenericOdeSolverMethod::Bdf => {
            let mut solver = problem.bdf::<SharedBlockDenseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    reads_time,
                ),
                order,
                augmented_len,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Esdirk34 => {
            let mut solver = problem.esdirk34::<SharedBlockDenseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    reads_time,
                ),
                order,
                augmented_len,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Tsit45 => {
            let mut solver = problem.tsit45().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    reads_time,
                ),
                order,
                augmented_len,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Rodas4 => {
            let rhs_op = problem.eqn().rhs();
            let ctx = *rhs_op.context();
            let mut y0_v = V::zeros(augmented_len, ctx);
            for (i, value) in y0_packed.iter().enumerate() {
                y0_v.set_index(i, *value);
            }
            let results = crate::rodas4::drive_rodas4_run::<_, LS>(
                &rhs_op,
                augmented_len,
                y0_v,
                state.time,
                &[target],
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                chunk_len,
                n,
                order,
                rhs_reads_time(ode, smooth),
                tolerances.step_budget,
            )?;
            extract(&results[0])
        }
        GenericOdeSolverMethod::Rodas4Jet => {
            let results = crate::rodas4_jet::drive_rodas4_jet_run(
                plan,
                &compartment_ids,
                fixed,
                random,
                smooth,
                &infusion_rates,
                state.compartments.clone(),
                state.time,
                &[target],
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                order,
                tolerances.step_budget,
            )?;
            results
                .into_iter()
                .next()
                .expect("single target produces one result")
        }
        GenericOdeSolverMethod::Tsit45Jet | GenericOdeSolverMethod::Vern7Jet => {
            crate::tsit45_jet::drive_second_order(
                crate::tsit45_jet::ExplicitPair::of(method).expect("an explicit jet method"),
                tolerances.affine_split,
                plan,
                &compartment_ids,
                fixed,
                random,
                smooth,
                &infusion_rates,
                state.compartments.clone(),
                state.time,
                &[target],
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                order,
                tolerances.step_budget,
                None,
            )?
            .into_iter()
            .next()
            .expect("single target produces one result")
        }
    };

    Ok(OdeStateSecondOrder {
        compartments,
        infusion_rates: infusion_rates.clone(),
        transit_history: transit_history.clone(),
        time: target,
    })
}

/// Batches every consecutive no-discontinuity target (`targets`, sorted ascending, all `>=
/// state.time`) into ONE continuous diffsol integration instead of one independent
/// `solve_ode_segment_second_order` call per target — the `SecondOrderDual` sibling of
/// `solve_ode_run_higher_order` (issue #124; that function's doc comment has the full batching
/// rationale and the step-count evidence from issue #112). A direct structural port: it uses the
/// same low-level primitives (`bdf::<LS>()`, manual `step()`/`interpolate()` loop, the identical
/// block-diagonal order-broadcast `jac` closure with the same zero-slot skip) that
/// `solve_ode_segment_second_order` already uses, packed/unpacked via `pack_second_order`/
/// `unpack_second_order` instead of the higher-order path's `SymmetricIndex` (there is no
/// theta-graded-jet concept at second order — issue #119 is `HigherOrderDual`-only).
#[allow(clippy::too_many_arguments)]
fn solve_ode_run_second_order(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeStateSecondOrder,
    targets: &[f64],
    fixed: &BTreeMap<SemanticId, SecondOrderDual>,
    random: &BTreeMap<SemanticId, SecondOrderDual>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
    order: telemetry::SolveOrder,
) -> Result<Vec<OdeStateSecondOrder>> {
    if method == GenericOdeSolverMethod::Auto {
        return solve_with_auto_fallback(method, |m| {
            solve_ode_run_second_order(
                ode, plan, state, targets, fixed, random, m, tolerances, order,
            )
        });
    }
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    for &t in targets {
        if t < state.time {
            return Err(MantraError::Validation(
                "events are not time ordered".into(),
            ));
        }
    }
    let base_time = state.time;
    let last_dt = targets.last().copied().unwrap_or(base_time) - base_time;
    if last_dt == 0.0 {
        // every target coincides with the current time; nothing to integrate.
        return Ok(targets.iter().map(|_| state.clone()).collect());
    }

    let n = ode.compartments.len();
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.gradient.len());
    let chunk_len = second_order_chunk_len(dimension);
    let augmented_len = augmented_second_order_len(n, dimension);

    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    for compartment in &state.compartments {
        if !compartment.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite state passed to the generic_ode solver".into(),
            ));
        }
    }

    require_no_transit(ode)?;

    // The jet steppers step the jets as they are: no packed system, right-hand-side closure or
    // diffsol problem is built for them.
    if matches!(
        method,
        GenericOdeSolverMethod::Rodas4Jet
            | GenericOdeSolverMethod::Tsit45Jet
            | GenericOdeSolverMethod::Vern7Jet
    ) {
        let at_start = targets.iter().take_while(|&&t| t == base_time).count();
        let remaining_targets = &targets[at_start..];
        let atol = tolerances.atol_for_states(&ode.compartments)?;
        let raw = if method == GenericOdeSolverMethod::Rodas4Jet {
            crate::rodas4_jet::drive_rodas4_jet_run(
                plan,
                &ode.compartments,
                fixed,
                random,
                &BTreeMap::new(),
                &state.infusion_rates,
                state.compartments.clone(),
                base_time,
                remaining_targets,
                tolerances.rtol,
                &atol,
                order,
                tolerances.step_budget,
            )?
        } else {
            crate::tsit45_jet::drive_second_order(
                crate::tsit45_jet::ExplicitPair::of(method).expect("an explicit jet method"),
                tolerances.affine_split,
                plan,
                &ode.compartments,
                fixed,
                random,
                &BTreeMap::new(),
                &state.infusion_rates,
                state.compartments.clone(),
                base_time,
                remaining_targets,
                tolerances.rtol,
                &atol,
                order,
                tolerances.step_budget,
                None,
            )?
        };
        return Ok(std::iter::repeat_n(state.clone(), at_start)
            .chain(
                raw.into_iter()
                    .zip(remaining_targets)
                    .map(|(compartments, &time)| OdeStateSecondOrder {
                        compartments,
                        infusion_rates: state.infusion_rates.clone(),
                        transit_history: state.transit_history.clone(),
                        time,
                    }),
            )
            .collect());
    }

    let y0_packed: Vec<f64> = state
        .compartments
        .iter()
        .flat_map(pack_second_order)
        .collect();

    let compartment_ids = ode.compartments.clone();
    let infusion_rates = state.infusion_rates.clone();
    let transit_history = state.transit_history.clone();

    let rhs_eval = SecondOrderRhsEvaluator::new(plan, &compartment_ids, fixed, random);
    let rhs_infusion_rates = infusion_rates.clone();
    let rhs = move |x: &V, _p: &V, _t: f64, y: &mut V| {
        rhs_eval.evaluate(None, &rhs_infusion_rates, dimension, chunk_len, n, x, y);
    };

    // Issue #130 Phase 2: off-diagonal coupling captures -- mirrors
    // `solve_ode_segment_second_order`'s identical captures; see that function's own comment and
    // `evaluate_augmented_second_order_rhs`/`second_order_coupling_affected`'s doc comments.
    let coupling_eval = SecondOrderRhsEvaluator::new(plan, &compartment_ids, fixed, random);
    let coupling_dependencies = second_order_coupling_dependencies(dimension, chunk_len);
    // Issue #130 Phase 2 cost fix: see `solve_ode_segment_second_order`'s identical cache for
    // rationale.
    let coupling_baseline_cache: RefCell<Option<(Vec<f64>, V)>> = RefCell::new(None);

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`v`, so build once.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let jac_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let jac_state = RefCell::new(state_leaf_template(&jac_compartments, 1));
    let rhs_infusion_rates = infusion_rates.clone();
    let jac = move |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| {
        // Issue #130 Phase 2: see `solve_ode_segment_second_order`'s identical zero-init comment.
        for k in 0..n * chunk_len {
            y[k] = 0.0;
        }
        for slot in 0..chunk_len {
            if (0..n).all(|i| v[i * chunk_len + slot] == 0.0) {
                continue;
            }
            let mut state_map = jac_state.borrow_mut();
            for (i, id) in jac_compartments.iter().enumerate() {
                let base = i * chunk_len;
                set_state_leaf(&mut state_map, id, x[base], Some(v[base + slot]));
            }
            {
                let mut scratch = jac_scratch.borrow_mut();
                let ok = tape_forward(&jac_plan, &fixed_map, &random_map, &state_map, &mut scratch)
                    .is_ok();
                for i in 0..n {
                    let base = i * chunk_len;
                    let diagonal = if ok {
                        jac_plan
                            .ode_tape_compartment(&scratch, i)
                            .map(|value| value.derivatives[0])
                            .unwrap_or(f64::NAN)
                    } else {
                        f64::NAN
                    };
                    y[base + slot] += diagonal;
                }
            }

            let affected = second_order_coupling_affected(slot, dimension, chunk_len);
            if affected.is_empty() {
                continue;
            }
            let ctx = *x.context();

            {
                let mut cache = coupling_baseline_cache.borrow_mut();
                let stale = match cache.as_ref() {
                    Some((cached_x, _)) => (0..n * chunk_len).any(|k| cached_x[k] != x[k]),
                    None => true,
                };
                if stale {
                    let mut baseline = V::zeros(n * chunk_len, ctx);
                    coupling_eval.evaluate(
                        None,
                        &rhs_infusion_rates,
                        dimension,
                        chunk_len,
                        n,
                        x,
                        &mut baseline,
                    );
                    let x_snapshot: Vec<f64> = (0..n * chunk_len).map(|k| x[k]).collect();
                    *cache = Some((x_snapshot, baseline));
                }
            }

            let mut norm_v_sq = 0.0;
            let mut norm_x_sq = 0.0;
            for i in 0..n {
                let vi = v[i * chunk_len + slot];
                let xi = x[i * chunk_len + slot];
                norm_v_sq += vi * vi;
                norm_x_sq += xi * xi;
            }
            let h = SECOND_ORDER_COUPLING_FD_RELATIVE_STEP * (1.0 + norm_x_sq.sqrt())
                / norm_v_sq.sqrt().max(SECOND_ORDER_COUPLING_FD_NORM_FLOOR);

            let mut x_perturbed = x.clone();
            for i in 0..n {
                let base = i * chunk_len;
                x_perturbed[base + slot] = x[base + slot] + h * v[base + slot];
            }
            let mut perturbed = V::zeros(n * chunk_len, ctx);
            coupling_eval.evaluate(
                None,
                &rhs_infusion_rates,
                dimension,
                chunk_len,
                n,
                &x_perturbed,
                &mut perturbed,
            );

            let cache = coupling_baseline_cache.borrow();
            let baseline = &cache.as_ref().expect("populated just above").1;
            for i in 0..n {
                let base = i * chunk_len;
                for &alpha in &affected {
                    y[base + alpha] += (perturbed[base + alpha] - baseline[base + alpha]) / h;
                }
            }
        }
    };

    let y0_packed_for_init = y0_packed.clone();
    let init = move |_p: &V, _t: f64, y: &mut V| {
        for (i, value) in y0_packed_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };

    let rtol = tolerances.rtol;

    let extract = |y: &V, time: f64| -> OdeStateSecondOrder {
        let mut compartments = Vec::with_capacity(n);
        for i in 0..n {
            let base = i * chunk_len;
            let chunk: Vec<f64> = (0..chunk_len).map(|k| y[base + k]).collect();
            compartments.push(unpack_second_order(&chunk, dimension));
        }
        OdeStateSecondOrder {
            compartments,
            infusion_rates: infusion_rates.clone(),
            transit_history: transit_history.clone(),
            time,
        }
    };

    let mut results: Vec<OdeStateSecondOrder> = Vec::with_capacity(targets.len());
    let mut next_idx = 0usize;
    while next_idx < targets.len() && targets[next_idx] == base_time {
        results.push(state.clone());
        next_idx += 1;
    }
    if next_idx == targets.len() {
        return Ok(results);
    }
    let remaining_targets = &targets[next_idx..];

    let construction_started = std::time::Instant::now();
    let mut problem = OdeBuilder::<M>::new()
        .rtol(rtol)
        .atol(augmented_atol(
            tolerances.tolerances,
            &ode.compartments,
            augmented_len,
            chunk_len,
        )?)
        .rhs_implicit(rhs, jac)
        .init(init, augmented_len)
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;
    generic_ode_solver_options(&mut problem, method, tolerances.step_budget);

    // Issue #130 Phase 1+2: see `solve_ode_segment_second_order`'s identical guard for rationale
    // -- most real evaluation call sites (any subject with more than one observation) route
    // through this batched sibling rather than the single-segment function, so Phase 2 needs to be
    // here too for the decision gate to reflect actual usage.
    let _shared_block_layout_guard =
        SharedBlockLayoutGuard::new(n, chunk_len, coupling_dependencies);
    match method {
        GenericOdeSolverMethod::Auto => return Err(auto_method_unsupported()),
        GenericOdeSolverMethod::Bdf => {
            let mut solver = problem.bdf::<SharedBlockDenseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                ),
                order,
                augmented_len,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Esdirk34 => {
            let mut solver = problem.esdirk34::<SharedBlockDenseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                ),
                order,
                augmented_len,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Tsit45 => {
            let mut solver = problem.tsit45().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                ),
                order,
                augmented_len,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Rodas4 => {
            let rhs_op = problem.eqn().rhs();
            let ctx = *rhs_op.context();
            let mut y0_v = V::zeros(augmented_len, ctx);
            for (i, value) in y0_packed.iter().enumerate() {
                y0_v.set_index(i, *value);
            }
            let raw = crate::rodas4::drive_rodas4_run::<_, LS>(
                &rhs_op,
                augmented_len,
                y0_v,
                base_time,
                remaining_targets,
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                chunk_len,
                n,
                order,
                false,
                tolerances.step_budget,
            )?;
            results.extend(
                raw.iter()
                    .zip(remaining_targets)
                    .map(|(y, &time)| extract(y, time)),
            );
        }
        GenericOdeSolverMethod::Rodas4Jet
        | GenericOdeSolverMethod::Tsit45Jet
        | GenericOdeSolverMethod::Vern7Jet => {
            unreachable!("the jet steppers are driven before the packed system is built")
        }
    }

    Ok(results)
}

/// Seeds fixed effects (held constant: zero gradient/Hessian) and every eta (identity gradient,
/// zero Hessian) as `SecondOrderDual` at eta-only dimension `q` — thin alias for
/// `ExecutableModelPlan::seed_eta_second_order` (issue #214).
pub(crate) fn seed_eta_second_order(
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> (
    BTreeMap<SemanticId, SecondOrderDual>,
    BTreeMap<SemanticId, SecondOrderDual>,
) {
    model.seed_eta_second_order(eta, None, None, None, &[])
}

/// Seeds fixed effects and every eta as `SecondOrderDual` in the joint `[fixed_log; eta]`
/// coordinate — thin alias for `ExecutableModelPlan::seed_joint_second_order` (issue #214).
pub(crate) fn seed_joint_second_order(
    model: &ExecutableModelPlan,
    eta: &[f64],
) -> (
    BTreeMap<SemanticId, SecondOrderDual>,
    BTreeMap<SemanticId, SecondOrderDual>,
) {
    model.seed_joint_second_order(eta, None, None, None, &[])
}

/// Group-aware sibling of `seed_joint_second_order` — thin alias for
/// `ExecutableModelPlan::seed_joint_second_order`'s own `group` parameter (issue #81 axis 1 phase
/// 4b-ii-A).
pub(crate) fn seed_joint_second_order_with_group(
    model: &ExecutableModelPlan,
    eta: &[f64],
    group: &[f64],
) -> (
    BTreeMap<SemanticId, SecondOrderDual>,
    BTreeMap<SemanticId, SecondOrderDual>,
) {
    model.seed_joint_second_order(eta, None, None, Some(group), &[])
}

/// Seeds fixed effects and every eta as `SecondOrderDual` at dimension `q + 1` for the theta-
/// directional mixed second-order cross term — thin alias for
/// `ExecutableModelPlan::seed_eta_second_order_theta_directional` (issue #214).
pub(crate) fn seed_eta_second_order_theta_directional(
    model: &ExecutableModelPlan,
    eta: &[f64],
    theta_fixed_direction: &[f64],
) -> (
    BTreeMap<SemanticId, SecondOrderDual>,
    BTreeMap<SemanticId, SecondOrderDual>,
) {
    model.seed_eta_second_order_theta_directional(eta, theta_fixed_direction)
}

/// The `SecondOrderDual` sibling of `simulate_subject_ode_forward`, needed for `DampedNewton`
/// eta-optimization and the `LaplaceContinuous` objective's Laplace log-determinant term (issue
/// #30). `fixed`/`random` must already be seeded as `SecondOrderDual`s (`seed_eta_second_order`
/// today; a wider joint `[fixed_log; eta]` seeding function is a later extension of this same
/// function, unchanged, since dimension is read off the seeded maps exactly like
/// `simulate_subject_ode_forward`).
pub(crate) fn simulate_subject_ode_forward_second_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, SecondOrderDual>,
    random: &BTreeMap<SemanticId, SecondOrderDual>,
    solver: GenericOdeSolverPolicy,
    order: telemetry::SolveOrder,
) -> Result<Vec<(Prediction, SecondOrderDual)>> {
    simulate_subject_ode_forward_second_order_probing(
        model, subject, fixed, random, solver, order, None,
    )
}

/// [`simulate_subject_ode_forward_second_order`] that also answers runtime-only
/// `EventKind::AnalysisProbe` records (issue #65): each pushes a `TrajectoryPoint` carrying the
/// endpoint compartment's gradient at the seeded width.
pub(crate) fn simulate_subject_ode_forward_second_order_probing(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, SecondOrderDual>,
    random: &BTreeMap<SemanticId, SecondOrderDual>,
    solver: GenericOdeSolverPolicy,
    order: telemetry::SolveOrder,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, SecondOrderDual)>> {
    let ode = generic_ode_kernel(model)?;
    require_bound_covariates(model, fixed)?;
    // Issue #93: see `simulate_subject_ode_forward`'s identical reasoning — transit forcing is a
    // genuine function of continuous time, so it disables the run-batching optimization below.
    let is_transit = matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. });
    let table = model.kernel.route_table();
    let dimension = fixed
        .values()
        .next()
        .map_or(0, |value| value.gradient.len());
    let n = ode.compartments.len();
    check_endpoint_readouts(model)?;

    let plan = Rc::new(model.clone());
    let initial = crate::initial_state::InitialState::evaluate(model, subject, |time| {
        model.initial_state_forward(fixed, random, dimension, time)
    })?;
    let mut state = OdeStateSecondOrder {
        compartments: (0..n)
            .map(|index| crate::initial_state::amount_or_zero(initial.at_start(), index, dimension))
            .collect(),
        infusion_rates: vec![0.0; n],
        transit_history: Vec::new(),
        time: subject.state_start(),
    };
    // Issue #60, Stage 2: see `simulate_subject_ode_forward`'s identical preamble for the
    // reasoning — a provable no-op when `model.series_backed_covariates` is empty.
    let mut fixed = fixed.clone();
    let mut breakpoints = crate::covariates::generic_ode_breakpoints(model, subject)?;
    let apply_due = |breakpoints: &mut Vec<crate::covariates::SeriesCovariateBreakpoint>,
                     fixed: &mut BTreeMap<SemanticId, SecondOrderDual>,
                     at_time: f64| {
        while breakpoints.first().is_some_and(|bp| bp.time <= at_time) {
            let bp = breakpoints.remove(0);
            if !bp.stop_only {
                fixed.insert(bp.id, SecondOrderDual::constant(bp.value, dimension));
            }
        }
    };
    apply_due(&mut breakpoints, &mut fixed, state.time);
    let mut jumps = crate::switch_jumps::Jumps::resolve(
        model,
        subject,
        &mut fixed,
        random,
        &mut breakpoints,
        solver,
    )?;
    // Issue #317: a reference value is this solve, at this order, of its own model.
    let mut reference = |plan: &ExecutableModelPlan,
                         events: &SubjectEvents,
                         slots: &BTreeMap<SemanticId, SecondOrderDual>|
     -> Result<Vec<SecondOrderDual>> {
        Ok(simulate_subject_ode_forward_second_order_probing(
            plan, events, slots, random, solver, order, None,
        )?
        .into_iter()
        .map(|(_, carrier)| carrier)
        .collect())
    };
    // Issue #317: the subject's processed values, evaluated inside this solve.
    let mut processed = crate::processed::SubjectProcessed::resolve(
        model,
        subject,
        &mut fixed,
        &mut breakpoints,
        dimension,
        true,
        &mut reference,
    )?;
    let processed_random: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, v)| (id.clone(), ForwardValue::constant(v.value(), 0)))
        .collect();
    // Issue #60, Stage 3 / issue #215: every `Smooth`-imputed covariate the model reads, resolved
    // once per subject — a provable no-op unless the model actually declares one. Threaded into
    // every segment solve below (`solve_ode_segment_second_order`) so its RHS/Jacobian closures
    // can evaluate it continuously at whatever integration time diffsol lands on, mirroring
    // `simulate_subject_ode_forward`'s identical precedent — only `solve_ode_segment_second_order`
    // gets the interpolator threaded in, not the batched `solve_ode_run_second_order`.
    let smooth = crate::covariates::resolve_subject_smooth_covariates(model, subject)?;
    // A branch at this solve's own derivative order, for the carriers of a processed value.
    let mut carrier_branch = |snapshot: &crate::processed::Snapshot<SecondOrderDual>,
                              target: f64|
     -> Result<Vec<SecondOrderDual>> {
        let state = OdeStateSecondOrder {
            compartments: snapshot.compartments.clone(),
            infusion_rates: snapshot.infusion_rates.clone(),
            transit_history: snapshot.transit_history.clone(),
            time: snapshot.time,
        };
        Ok(solve_ode_segment_second_order(
            ode,
            &plan,
            &state,
            target,
            &snapshot.fixed,
            random,
            solver.second_order,
            Integration::of(&solver)?,
            order,
            &smooth,
        )?
        .compartments)
    };
    let subject_clocks = crate::clocks::SubjectClocks::resolve(model, subject)?;
    let mut predictions = Vec::new();
    let lowered = crate::dose_events::events_for_execution(model, subject)?;
    let dose_context = crate::dose_events::styles::seeded(model, &fixed, random);
    let mut scheduler =
        crate::dose_events::EventScheduler::new(model, &lowered, dose_context.as_ref())?;
    // The registers each dose value reads (issue #326).
    scheduler.set_registers(jumps.register_rows());

    // Run-batched: same rationale and shape as `simulate_subject_ode_forward`'s sensitivity branch
    // and `simulate_subject_ode_forward_higher_order` (issue #124/#112) — a maximal run of
    // `is_observation_like` records is one continuous `solve_ode_run_second_order` integration
    // instead of `solve_ode_segment_second_order` restarting per record; dose/infusion records fall
    // back to a single-record solve since they need a boundary effect applied between solves. A
    // pending series-covariate breakpoint (issue #60, Stage 2) ends a run early, exactly like a
    // non-observation-like record already does. A `Smooth`-imputed covariate (issue #215) disables
    // batching entirely (`smooth.is_empty()` below), the same first-order precedent.
    let events = &lowered.events;
    let mut i = 0usize;
    while i < events.len() {
        // Issue #317: a window whose end every record there has acted on closes now.
        if events.get(i).is_none_or(|r| r.time > state.time) {
            for k in processed.due(state.time, true) {
                let mut branch =
                    processed_value_branch(ode, &plan, &processed_random, solver, &smooth);
                processed.close(
                    k,
                    model,
                    subject,
                    &state.compartments,
                    &processed_random,
                    random,
                    &mut branch,
                    &mut carrier_branch,
                    &mut fixed,
                )?;
            }
        }
        let run_start = i;
        while i < events.len()
            && is_observation_like(&events[i].event)
            && breakpoints
                .first()
                .is_none_or(|bp| bp.time > events[i].time)
            && smooth.is_empty()
            && !is_transit
        {
            i += 1;
        }
        if i > run_start {
            let targets: Vec<f64> = events[run_start..i].iter().map(|r| r.time).collect();
            let run_states = solve_ode_run_second_order(
                ode,
                &plan,
                &state,
                &targets,
                &fixed,
                random,
                solver.second_order,
                Integration::of(&solver)?,
                order,
            )?;
            for (record, run_state) in events[run_start..i].iter().zip(run_states) {
                state = run_state;
                push_second_order_prediction_or_probe(
                    &mut predictions,
                    probes.as_deref_mut(),
                    subject,
                    record,
                    &state,
                    model,
                    &fixed_at_record(
                        &fixed,
                        &smooth,
                        &subject_clocks.at(subject, record.time, Some(record.source_row)),
                        model.reads_time,
                        record.time,
                        dimension,
                    ),
                    random,
                )?;
            }
            continue;
        }

        let next_time = events.get(i).map(|r| r.time).unwrap_or(f64::INFINITY);
        if breakpoints.first().is_some_and(|bp| bp.time <= next_time) {
            let breakpoint_time = breakpoints[0].time;
            state = solve_ode_segment_second_order(
                ode,
                &plan,
                &state,
                breakpoint_time,
                &fixed,
                random,
                solver.second_order,
                Integration::of(&solver)?,
                order,
                &smooth,
            )?;
            let before = processed
                .wants(state.time)
                .then(|| processed_snapshot!(state, fixed));
            jumps.cross_due(
                model,
                &ode.compartments,
                &breakpoints,
                state.time,
                &mut state.compartments,
                &state.infusion_rates,
                &mut fixed,
                random,
            )?;
            let instant = before
                .as_ref()
                .and_then(|_| jumps.moving_instant(&breakpoints, state.time));
            apply_due(&mut breakpoints, &mut fixed, state.time);
            if let Some(before) = before {
                processed.on_stop(
                    state.time,
                    &before,
                    &processed_snapshot!(state, fixed, instant),
                )?;
                for k in processed.due(state.time, false) {
                    let mut branch =
                        processed_value_branch(ode, &plan, &processed_random, solver, &smooth);
                    processed.close(
                        k,
                        model,
                        subject,
                        &state.compartments,
                        &processed_random,
                        random,
                        &mut branch,
                        &mut carrier_branch,
                        &mut fixed,
                    )?;
                }
            }
            continue;
        }

        let record = &events[i];
        state = solve_ode_segment_second_order(
            ode,
            &plan,
            &state,
            record.time,
            &fixed,
            random,
            solver.second_order,
            Integration::of(&solver)?,
            order,
            &smooth,
        )?;
        match record.event {
            // A state start (issue #303) carries no action: the state already begins at its time.
            EventKind::StateStart => {}
            EventKind::Dose { .. } => {
                let resolved = crate::dose_events::resolve_now_or_later_in(
                    crate::dose_events::DoseSite::subject(&mut scheduler),
                    record,
                    &mut || {
                        crate::dose_events::amounts_by_name(&ode.compartments, &state.compartments)
                    },
                    &table,
                )?;
                let action = match resolved {
                    crate::dose_events::Resolved::Now(action) => action,
                    crate::dose_events::Resolved::Later { time, action } => {
                        defer_lagged_dose(
                            ode,
                            Some((&mut jumps, &mut breakpoints)),
                            record,
                            crate::switch_jumps::lag_spread(model, record),
                            &time,
                            action,
                        )?;
                        processed.on_dose(model, subject, record, &jumps, &mut breakpoints)?;
                        i += 1;
                        continue;
                    }
                    crate::dose_events::Resolved::Infusion { time, stop, start } => {
                        defer_model_infusion(
                            ode,
                            Some((&mut jumps, &mut breakpoints)),
                            &time,
                            &stop,
                            start,
                        )?;
                        processed.on_dose(model, subject, record, &jumps, &mut breakpoints)?;
                        i += 1;
                        continue;
                    }
                };
                match action_dose_effect(ode, action)? {
                    OdeDoseEffect::Jump { index, amount } => {
                        state.compartments[index] = state.compartments[index].add(&amount);
                    }
                    OdeDoseEffect::Transit { amount } => {
                        state.transit_history.push((record.time, amount.value));
                    }
                    OdeDoseEffect::InflowStart { .. } | OdeDoseEffect::InflowStop { .. } => {
                        unreachable!(
                            "a nominal instantaneous dose resolves to a bolus or extravascular"
                        )
                    }
                }
                processed.on_dose(model, subject, record, &jumps, &mut breakpoints)?;
            }
            EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("unified doses, series events, and occasion switches are lowered before execution")
            }
            // A metric probe (issue #64) only ever runs through the value-only forward path —
            // `TrajectoryEvaluator` needs no derivative of the trajectory, so it never reaches a
            // higher-order kernel evaluation like this one.
            EventKind::AnalysisProbe { .. } => {
                unreachable!(
                    "analysis probes are not evaluated through higher-order derivative paths"
                )
            }
            EventKind::Reset { ref compartments } => {
                if is_transit {
                    if !compartments.is_empty() {
                        return Err(MantraError::Unsupported(
                            "a transit-dosed generic_ode supports only a reset of every \
compartment (no compartment names): absorption-history state cannot be partially reset (issue \
#93, mirroring transit_absorption_linear's own rule)"
                                .into(),
                        ));
                    }
                    state.transit_history.clear();
                }
                for index in crate::initial_state::reset_indices(model, compartments)? {
                    state.compartments[index] = crate::initial_state::amount_or_zero(
                        initial.at_reset(record.time),
                        index,
                        dimension,
                    );
                }
            }
            EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. } => {
                match static_dose_effect(ode, &record.event)?.expect("a dose record has an effect")
                {
                    OdeDoseEffect::Jump { index, amount } => {
                        state.compartments[index] = state.compartments[index]
                            .add(&SecondOrderDual::constant(amount, dimension));
                    }
                    OdeDoseEffect::Transit { amount } => {
                        state.transit_history.push((record.time, amount));
                    }
                    OdeDoseEffect::InflowStart { index, rate } => {
                        start_inflow(&mut state.infusion_rates, index, rate);
                    }
                    OdeDoseEffect::InflowStop { index, rate } => {
                        stop_inflow(&mut state.infusion_rates, index, rate)?;
                    }
                }
            }
            EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. } => {
                // Issue #215: a `Smooth`-imputed covariate disables the batching loop above
                // entirely (`smooth.is_empty()` in this function's own preamble), so an
                // observation-like record can reach this single-record fallback now — push its
                // prediction directly, the same call the batched branch above makes, rather than
                // assuming it was already consumed by a run.
                push_second_order_prediction_or_probe(
                    &mut predictions,
                    probes.as_deref_mut(),
                    subject,
                    record,
                    &state,
                    model,
                    &fixed_at_record(
                        &fixed,
                        &smooth,
                        &subject_clocks.at(subject, record.time, Some(record.source_row)),
                        model.reads_time,
                        record.time,
                        dimension,
                    ),
                    random,
                )?;
            }
        }
        // The state a record's action leaves, where an `at_trigger` value reads it (#326).
        jumps.after_record(record.source_row, &state.compartments);
        if !is_observation_like(&record.event) && processed.wants(record.time) {
            processed.on_action(record.time, &processed_snapshot!(state, fixed));
        }
        i += 1;
    }
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions)
}

/// One prediction from [`simulate_subject_ode_occasion_aware_second_order_pass`]: its dual is at
/// global width `q + r·K` for the full pass, or at local width `q + r` (`[eta; own group's kappa]`)
/// for the washout-truncated pass, in which case `group` says which kappa block it belongs to.
pub(crate) struct OccasionSecondOrderRecord {
    pub prediction: Prediction,
    pub dual: SecondOrderDual,
    /// Truncated passes only: the group owning each kappa slot block of `dual`, oldest first and
    /// the active group last (`lookahead + 1` entries; `None` before that many segments exist).
    /// Empty for the full pass, whose duals are already indexed globally.
    pub live_groups: Vec<Option<usize>>,
    /// The active occasion's live period groups owning `dual`'s trailing period slot blocks,
    /// oldest first (issue #81 Stage 2a phase 7: a window, like `live_groups`, rather than the
    /// pre-phase-7 single entry). `None` for the full pass (already indexed globally) or wherever
    /// the model has no period block.
    pub live_period_groups: Vec<Option<usize>>,
}

impl OccasionSecondOrderRecord {
    /// For a truncated pass's record: the global latent index of each local dual slot, or `None`
    /// for a kappa or period slot with no segment yet (its derivatives are exactly zero). `s == 0`
    /// (no period block) degenerates exactly to the pre-phase-5 kappa-only mapping —
    /// `kappa_groups` is the subject's total occasion-group count `K`, needed to place a period
    /// slot after the *entire* kappa block, mirroring `period_slot_map`'s global-storage
    /// convention.
    pub(crate) fn global_slots(
        &self,
        q: usize,
        r: usize,
        s: usize,
        kappa_groups: usize,
    ) -> Vec<Option<usize>> {
        let mut slots: Vec<Option<usize>> = (0..q).map(Some).collect();
        for group in &self.live_groups {
            slots.extend((0..r).map(|offset| group.map(|group| q + group * r + offset)));
        }
        if s > 0 {
            for period_group in &self.live_period_groups {
                slots.extend((0..s).map(|offset| {
                    period_group
                        .map(|period_group| q + r * kappa_groups + period_group * s + offset)
                }));
            }
        }
        slots
    }
}

/// Which derivatives an occasion-aware second-order pass keeps (issue #52 Stage 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DerivativeScope {
    /// Every dual at the subject's global width `q + r·K` (`+ s·M` with a period block, issue #81
    /// Stage 2a phase 5): exact carry-over.
    Full,
    /// Every dual at local width `q + (lookahead + 1)·r + (period_lookahead + 1)·s`: `[eta; kappa
    /// of the last lookahead + 1 occasion segments; period-kappa of the last period_lookahead + 1
    /// period groups within the *current* occasion]`. The kappa window behaves exactly as it did
    /// before issue #81 Stage 2a phase 5 (unaffected by a period switch that isn't also an
    /// occasion switch — periods nest *inside* an occasion, so kappa does not change until the
    /// occasion does). The period window (issue #81 Stage 2a phase 7) genuinely widens with
    /// `period_lookahead` across a *period-only* switch, exactly mirroring the kappa window one
    /// tier deeper — but it is reset to a single fresh block at every *occasion* switch rather than
    /// shifted, never straddling an occasion boundary: a period group belongs to exactly one
    /// occasion group by construction (`periods_nested_in_group`), and `ArrowSchur::nested_with_
    /// period`'s leaf structure assumes every live period slot at any time belongs to the single
    /// current occasion's own leaf, which a period window confined within one occasion preserves
    /// exactly. `s = 0` degenerates exactly to the pre-phase-5 `q + (lookahead + 1)·r`;
    /// `period_lookahead = 0` degenerates exactly to the pre-phase-7 single-block-always-reset
    /// period tail. At an occasion switch the oldest kappa block is dropped (and reported) and the
    /// rest shift one block older, the entering group taking the last one, and the period window is
    /// reset fresh (an occasion switch always starts a new period sub-schedule too); at a
    /// period-only switch the period window's oldest block is dropped (and reported) and the rest
    /// shift one block older, exactly like the kappa window's own mechanism. See
    /// `CarryOverTracker::drop_at_switch`/`drop_period_at_switch` and
    /// `LiveSegments::enter`/`enter_period_only`.
    Truncated {
        lookahead: usize,
        period_lookahead: usize,
    },
}

impl DerivativeScope {
    pub(crate) fn width(self, q: usize, r: usize, s: usize, n: usize) -> usize {
        match self {
            DerivativeScope::Full => n,
            DerivativeScope::Truncated {
                lookahead,
                period_lookahead,
            } => q + (lookahead + 1) * r + (period_lookahead + 1) * s,
        }
    }
}

/// The (occasion, period) pairs owning a truncated pass's kappa/period slot blocks, oldest first
/// (issue #52 Stage 2, extended by issue #81 Stage 2a phases 5 and 7). `period_groups` is a
/// separate window from `groups` (issue #81 Stage 2a phase 7: it can hold more than one live
/// period group, confined to the current occasion — see `DerivativeScope::Truncated`'s doc); its
/// entries are unread wherever `s == 0`.
#[derive(Debug, Clone)]
pub(crate) struct LiveSegments {
    pub groups: Vec<Option<usize>>,
    /// The active occasion's live period groups, oldest first, the active one last (issue #81
    /// Stage 2a phase 7) — reset to a single fresh entry at every occasion switch, shifted like
    /// `groups` at every period-only switch.
    pub period_groups: Vec<Option<usize>>,
    period_lookahead: usize,
}

impl LiveSegments {
    pub(crate) fn new(
        lookahead: usize,
        period_lookahead: usize,
        first_group: usize,
        first_period_group: usize,
    ) -> Self {
        let mut groups = vec![None; lookahead];
        groups.push(Some(first_group));
        let mut period_groups = vec![None; period_lookahead];
        period_groups.push(Some(first_period_group));
        Self {
            groups,
            period_groups,
            period_lookahead,
        }
    }

    /// An occasion switch: shifts the kappa window exactly as before issue #81 Stage 2a phase 5,
    /// and resets the period window to a single fresh entry (issue #81 Stage 2a phase 7) — an
    /// occasion switch always starts a new period sub-schedule, so nothing from the outgoing
    /// occasion's own period window carries into it.
    pub(crate) fn enter(&mut self, group: usize, period_group: usize) {
        self.groups.remove(0);
        self.groups.push(Some(group));
        self.period_groups = vec![None; self.period_lookahead];
        self.period_groups.push(Some(period_group));
    }

    /// A period-only switch (occasion unchanged): the kappa window is untouched; the period window
    /// shifts exactly like the kappa window's own mechanism (issue #81 Stage 2a phase 7).
    pub(crate) fn enter_period_only(&mut self, period_group: usize) {
        self.period_groups.remove(0);
        self.period_groups.push(Some(period_group));
    }
}

pub(crate) struct OccasionSecondOrderPass {
    pub records: Vec<OccasionSecondOrderRecord>,
    /// Washout-truncated pass only: for each occasion switch, the largest gradient norm (in state
    /// units) of any compartment with respect to the outgoing group's kappa — exactly the
    /// first-order carry-over sensitivity the truncation discards. Empty for the full pass.
    pub dropped_carry_over_sensitivity: Vec<f64>,
    /// Washout-truncated pass only: for each switch, the largest over compartments of that
    /// compartment's dropped first- *and* second-order derivatives (the larger of the gradient norm
    /// and the Hessian Frobenius norm over the kappa slots) divided by its peak `|state|` over the
    /// whole pass — a unitless fraction that falls to zero under washout. See [`CarryOverTracker`].
    pub normalized_dropped_carry_over_sensitivity: Vec<f64>,
}

/// Collects the washout truncation's dropped carry-over sensitivity per switch and per compartment,
/// together with each compartment's peak `|state|` over the pass (issue #52 Stage 2).
///
/// Both orders are counted because the truncation discards both: the carried state's gradient and
/// its Hessian rows/columns in the outgoing kappa slots. The second order matters on its own. For
/// first-order loss it is `|k·T·(k·T − 1)|·s` against the gradient's `k·T·s`, and it enters the
/// Laplace `logdet` through the residual-weighted curvature term, so a first-order-only diagnostic
/// under-reports where the data disagree with the typical profile.
///
/// The normalization is by the *peak*, not by the state at the switch: for first-order loss
/// `s = A·exp(−k·e^κ·T)`, `(∂s/∂κ)/s = −k·e^κ·T` grows as the occasion washes out, so an at-switch
/// ratio would flag exactly the switches the truncation handles best. The peak is taken over the
/// snapshots the pass visits (after every record, and at every switch), so a sparsely sampled
/// compartment can under-estimate it — which only makes the normalized value larger (conservative).
#[derive(Debug, Default)]
pub(crate) struct CarryOverTracker {
    peaks: Vec<f64>,
    per_switch: Vec<Vec<f64>>,
}

impl CarryOverTracker {
    pub(crate) fn observe<'a, C: SecondOrderCarrier + 'a>(
        &mut self,
        compartments: impl IntoIterator<Item = &'a C>,
    ) {
        for (index, compartment) in compartments.into_iter().enumerate() {
            if self.peaks.len() <= index {
                self.peaks.resize(index + 1, 0.0);
            }
            self.peaks[index] = self.peaks[index].max(compartment.value().abs());
        }
    }

    /// Shared by every axis/caller below (issue #81 Stage 2a phase 7 sets aside this file's own
    /// "duplicate rather than genericize" convention here, since the kappa and period axes — and an
    /// occasion switch's full-window period reset — are now the identical computation over
    /// different windows): the largest raw dropped *gradient* norm and the per-compartment "both
    /// orders" (gradient-or-Hessian) norm for the block `[prefix, prefix + block)`, judged against
    /// the window `[prefix, prefix + window_width)`, then shifts that window one block older via
    /// [`shift_kappa_blocks`] (`block == window_width` drops the *entire* window at once, exactly
    /// [`zero_trailing_derivatives`]`(dual, prefix)`'s effect — an occasion switch's period reset).
    fn block_drop_metric<'a, C: SecondOrderCarrier + 'a>(
        compartments: impl IntoIterator<Item = &'a mut C>,
        prefix: usize,
        block: usize,
        window_width: usize,
    ) -> (f64, Vec<f64>) {
        let oldest = |i: usize| i >= prefix && i < prefix + block;
        let mut first_order = Vec::new();
        let mut both_orders = Vec::new();
        for compartment in compartments {
            let gradient_norm = compartment.gradient_entries()[prefix..prefix + block]
                .iter()
                .map(|g| g * g)
                .sum::<f64>()
                .sqrt();
            let rows = compartment.gradient_entries().len();
            let compartment_rows = &*compartment;
            let hessian_norm = (0..rows)
                .map(|i| (i, compartment_rows.hessian_row(i)))
                .flat_map(|(i, row)| {
                    row.iter()
                        .enumerate()
                        .filter(move |(j, _)| oldest(i) || oldest(*j))
                        .map(|(_, h)| h * h)
                })
                .sum::<f64>()
                .sqrt();
            first_order.push(gradient_norm);
            both_orders.push(gradient_norm.max(hessian_norm));
            shift_kappa_blocks(compartment, prefix, block, window_width);
        }
        (first_order.into_iter().fold(0.0_f64, f64::max), both_orders)
    }

    /// Records the switch's dropped derivatives — the oldest kappa slot block `q..q + r` — and
    /// shifts the remaining kappa blocks one block older, leaving the last block zero for the
    /// entering group, within the kappa window's own extent `kappa_window_width =
    /// (lookahead + 1)·r` (issue #81 Stage 2a phase 5: a trailing period window beyond that extent,
    /// if any, is untouched — a separate concern the caller handles with
    /// [`Self::drop_period_at_switch`]/[`Self::merge_period_reset`], issue #81 Stage 2a phase 7).
    /// Returns the largest raw dropped *gradient* norm (`dropped_carry_over_sensitivity`'s
    /// established meaning) and pushes this switch's own per-compartment entry.
    pub(crate) fn drop_at_switch<'a, C: SecondOrderCarrier + 'a>(
        &mut self,
        compartments: impl IntoIterator<Item = &'a mut C>,
        q: usize,
        r: usize,
        kappa_window_width: usize,
    ) -> f64 {
        let (max_first_order, both_orders) =
            Self::block_drop_metric(compartments, q, r, kappa_window_width);
        self.per_switch.push(both_orders);
        max_first_order
    }

    /// A period-only switch (issue #81 Stage 2a phase 7): drops the period window's oldest block
    /// and shifts the rest, exactly mirroring [`Self::drop_at_switch`]'s kappa mechanism one tier
    /// deeper. A period-only switch has no occasion-switch counterpart for this same subject
    /// timestep, so this pushes its own new per-switch entry.
    pub(crate) fn drop_period_at_switch<'a, C: SecondOrderCarrier + 'a>(
        &mut self,
        compartments: impl IntoIterator<Item = &'a mut C>,
        period_prefix: usize,
        s: usize,
        period_window_width: usize,
    ) -> f64 {
        let (max_first_order, both_orders) =
            Self::block_drop_metric(compartments, period_prefix, s, period_window_width);
        self.per_switch.push(both_orders);
        max_first_order
    }

    /// An occasion switch's period-window reset (issue #81 Stage 2a phase 7): the *entire* period
    /// window, not just its oldest block, is discarded (occasion switches never carry a period
    /// window across the boundary — see `DerivativeScope::Truncated`'s doc). Merges this drop,
    /// compartment by compartment, into the entry [`Self::drop_at_switch`] just pushed for this
    /// same switch (element-wise max) rather than appending a new one, so one switch still produces
    /// exactly one `dropped_carry_over_sensitivity` entry.
    pub(crate) fn merge_period_reset<'a, C: SecondOrderCarrier + 'a>(
        &mut self,
        compartments: impl IntoIterator<Item = &'a mut C>,
        period_prefix: usize,
        period_window_width: usize,
    ) -> f64 {
        let (max_first_order, both_orders) = Self::block_drop_metric(
            compartments,
            period_prefix,
            period_window_width,
            period_window_width,
        );
        match self.per_switch.last_mut() {
            Some(last) => {
                for (existing, new) in last.iter_mut().zip(&both_orders) {
                    *existing = existing.max(*new);
                }
            }
            None => self.per_switch.push(both_orders),
        }
        max_first_order
    }

    /// The normalized per-switch values. A compartment with zero peak can only have dropped a zero
    /// sensitivity; anything else is reported as infinite rather than hidden.
    pub(crate) fn normalized(&self) -> Vec<f64> {
        self.per_switch
            .iter()
            .map(|norms| {
                norms
                    .iter()
                    .enumerate()
                    .map(|(index, &norm)| {
                        let peak = self.peaks.get(index).copied().unwrap_or(0.0);
                        if norm == 0.0 {
                            0.0
                        } else if peak == 0.0 {
                            f64::INFINITY
                        } else {
                            norm / peak
                        }
                    })
                    .fold(0.0_f64, f64::max)
            })
            .collect()
    }
}

/// Occasion-aware second-order `generic_ode` sensitivity (issue #52 Stage 2, wiring `joint_laplace`
/// for the second Stage 2-supported kernel). Mirrors `simulate_subject_ode_forward_second_order`'s
/// run-batched shape exactly — the same `solve_ode_segment_second_order`/`solve_ode_run_second_order`/
/// `push_second_order_prediction` primitives, unchanged — except: (1) it walks
/// `mantra_engine::occasions::lower_for_execution`'s switch-annotated stream instead of the plain
/// `mantra_data::lower_doses_for_execution` one, exactly like
/// `simulate_subject_ode_occasion_aware_forward`'s value-only sibling; and (2) every `SecondOrderDual`
/// is seeded at the subject's *global* latent width `n = latent.len() = q + r·K` from the start
/// (fixed effects held constant with a zero `n`-wide gradient/Hessian, eta at its own fixed global
/// slot for the whole subject, and the *active group's* kappa at its own global slot, rebuilt
/// whenever the active group changes) — unlike the one-compartment kernel, there is no local-width
/// seed-then-embed step here, since a `generic_ode` component's derivative expressions reference
/// `Expression::RandomEffect{id}` directly by id and the existing evaluator already resolves whatever
/// id is in scope in the `random` map, exactly as `simulate_subject_ode_occasion_aware_forward`'s own
/// doc comment explains for the value-only case. Because seeding is already at global width, no
/// `embed()` call is needed on the way out either: a prediction's `SecondOrderDual` gradient/Hessian
/// are already indexed against the full `[eta; kappa_group_0; ...]` latent vector.
///
/// At an `OccasionSwitch` record the state is first advanced to the switch time under the
/// *outgoing* group's `random` map, and only then is the map rebuilt for the entering group, so
/// the interval ending at the switch belongs to the group whose occasion it is.
///
/// With `DerivativeScope::Truncated { lookahead, period_lookahead }` this is instead issue #52
/// Stage 2's truncated pass, which departs from (2): it seeds every dual at local width
/// `q + (lookahead + 1)·r + (period_lookahead + 1)·s` — eta in slots `0..q`, the last
/// `lookahead + 1` occasion segments' own kappa after it (the *active* occasion's last), then the
/// last `period_lookahead + 1` period groups *within the active occasion* (issue #81 Stage 2a
/// phase 5 introduced this tier at a fixed single-block width; phase 7 gave it the same genuine
/// window `lookahead` already had: `s = 0` and `period_lookahead = 0` each degenerate exactly to
/// their own pre-phase width) — and at each switch, after advancing under the outgoing pair, drops
/// every compartment's derivatives in the oldest kappa block and shifts the rest one block older
/// before the entering group takes the last block, *if* the occasion changed (the period window
/// resets to a single fresh block at the same time, since a period group never spans two
/// occasions); at a period-only switch the period window's own oldest block drops and the rest
/// shift, exactly mirroring the kappa mechanism one tier deeper. With `lookahead =
/// period_lookahead = 0` (`block_elimination`'s production default) that drops exactly the
/// carried-over state's dependence on the earlier occasion's kappa and the earlier period's
/// period-kappa: exact once each has washed out, an approximation (reported per switch) otherwise.
/// `fixed_dim` (issue #52 Stage 4) prepends that many live fixed-effect coordinates, seeded
/// through their domain charts exactly like `seed_joint_second_order`, so every dual runs at
/// width `fixed_dim + q + r·K` in the order `[fixed_log; eta; kappa_group_0; ...]`; `0` is the
/// plain latent-only pass. Requires `DerivativeScope::Full` when `fixed_dim > 0` (checked by
/// `occasion_execution::occasion_aware_second_order_pass_with_fixed`, the only caller).
///
/// An additional trailing `group`-dimensional block is appended after the entire `[eta; kappa;
/// period]` latent window (issue #81 axis 1 item C): the subject's own resolved group vector,
/// constant across the whole subject (never switches, unlike kappa/period), seeded exactly like
/// `fixed_dim`'s own prefix block — through `ExecutableModelPlan::seed_joint_second_order`'s
/// already-general `group` argument, just at this pass's own kernel-specific seeding site rather
/// than the individual-parameter-level evaluator the analytical kernel uses. `group.is_empty()`
/// is bit-for-bit the pre-item-C behavior, which is how every pre-item-C call site stays
/// unaffected. `group` non-empty requires `DerivativeScope::Full` (mirroring `fixed_dim`'s own
/// restriction): this pass has no truncated/washout treatment of a combined group+occasion/period
/// latent, and none is attempted here (`GroupOccasionMetricField`'s scope).
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_ode_occasion_aware_second_order_pass_with_fixed_and_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&crate::occasions::SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    solver: GenericOdeSolverPolicy,
    order: telemetry::SolveOrder,
    scope: DerivativeScope,
    fixed_dim: usize,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<OccasionSecondOrderPass> {
    debug_assert!(fixed_dim == 0 || matches!(scope, DerivativeScope::Full));
    debug_assert!(group.is_empty() || matches!(scope, DerivativeScope::Full));
    debug_assert!(probes.is_none() || matches!(scope, DerivativeScope::Full));
    // A period-block model reaching this function without a period schedule at all is rejected by
    // `split_latent`, which `occasion_execution::occasion_aware_second_order_pass_with_fixed` (this
    // function's only caller) runs before dispatch — that invariant holds here already. Truncated
    // scope itself is genuinely period-aware as of issue #81 Stage 2a phase 5.
    let ode = generic_ode_kernel(model)?;
    let table = model.kernel.route_table();
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let k = schedule.group_count();
    let s = model.period_dimension();
    let m = period_schedule.map_or(0, crate::occasions::SubjectPeriodSchedule::group_count);
    if latent.len() != q + r * k + s * m {
        return Err(MantraError::Validation(format!(
            "latent dimension {} does not match [eta; kappa; period] dimension {} (q={q}, r={r}, K={k}, s={s}, M={m})",
            latent.len(),
            q + r * k + s * m
        )));
    }
    let eta = &latent[..q];
    let n = latent.len();
    let group_dim = model.group_dimension();
    if group.len() != group_dim {
        return Err(MantraError::Validation(format!(
            "group dimension {} does not match the compiled group chain's dimension {group_dim}",
            group.len()
        )));
    }
    let width = fixed_dim + scope.width(q, r, s, n) + group_dim;
    let n_compartments = ode.compartments.len();
    let plan = Rc::new(model.clone());
    let mut fixed: BTreeMap<SemanticId, SecondOrderDual> = model
        .model
        .parameters
        .iter()
        .map(|parameter| {
            let mut dual = SecondOrderDual::constant(parameter.value, width);
            if fixed_dim > 0 {
                if let Some(index) = model
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    let (d1, d2, _, _) = parameter.domain.coordinate_derivatives(parameter.value);
                    dual.gradient[index] = d1;
                    dual.hessian[index][index] = d2;
                }
            }
            (parameter.id.clone(), dual)
        })
        .collect();
    // See `simulate_subject_ode_occasion_aware_forward_and_group`: the time-invariant covariates,
    // then the series-backed ones as breakpoints that reseed the pair in force (issue #245). A
    // covariate value is data, so it adds no derivative slot at any scope.
    model.extend_fixed_with_covariates(&mut fixed);
    require_bound_covariates(model, &fixed)?;
    crate::switch_jumps::reject(model, "occasion-aware generic_ode execution")?;
    let mut breakpoints = crate::covariates::generic_ode_breakpoints(model, subject)?;
    crate::covariates::apply_due_series_breakpoints(
        &mut breakpoints,
        &mut fixed,
        subject.state_start(),
        width,
    );
    let smooth = crate::covariates::resolve_subject_smooth_covariates(model, subject)?;
    let subject_clocks = crate::clocks::SubjectClocks::resolve(model, subject)?;
    let empty_kappa: [f64; 0] = [];
    let group_kappa = |group: usize| -> &[f64] {
        if r == 0 || group >= k {
            &empty_kappa
        } else {
            &latent[q + group * r..q + (group + 1) * r]
        }
    };
    let period_base = q + r * k;
    let empty_period: [f64; 0] = [];
    let group_period_kappa = |period_group: usize| -> &[f64] {
        if s == 0 || period_group >= m {
            &empty_period
        } else {
            &latent[period_base + period_group * s..period_base + (period_group + 1) * s]
        }
    };
    // Renamed to avoid shadowing `seed_random`'s own `group: usize` (occasion-group index)
    // parameter below.
    let group_vector = group;
    let seed_random =
        |group: usize, period_group: usize| -> BTreeMap<SemanticId, SecondOrderDual> {
            let mut random = BTreeMap::new();
            for (index, id) in model.eta_ids.iter().cloned().enumerate() {
                let mut gradient = vec![0.0; width];
                gradient[fixed_dim + index] = 1.0;
                random.insert(
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: mantra_model::FlatSquare::zeros(width),
                    },
                );
            }
            if let Some(occasion_block) = &model.occasion_block {
                let kappa = group_kappa(group);
                for (offset, id) in occasion_block.kappa_ids.iter().cloned().enumerate() {
                    // The kappa window is unaffected by a period-only switch (issue #81 Stage 2a
                    // phase 5) — same window-position formula as before phase 5.
                    let global_index = if let DerivativeScope::Truncated { lookahead, .. } = scope {
                        fixed_dim + q + lookahead * r + offset
                    } else {
                        fixed_dim + q + group * r + offset
                    };
                    let mut gradient = vec![0.0; width];
                    gradient[global_index] = 1.0;
                    random.insert(
                        id,
                        SecondOrderDual {
                            value: kappa[offset],
                            gradient,
                            hessian: mantra_model::FlatSquare::zeros(width),
                        },
                    );
                }
            }
            // Under `Full` scope: appended after the entire occasion kappa block, one uniform-`s`-
            // wide slot per *global* period group (issue #81 Stage 2a phase 3b). Under `Truncated`
            // scope: the *last* block of the period window, right after the whole kappa window
            // (`q + (lookahead+1)*r + period_lookahead*s`) — the period-tier analogue of the
            // kappa branch above, one tier deeper (issue #81 Stage 2a phase 7; `period_lookahead
            // = 0` degenerates exactly to the pre-phase-7 single fixed tail position).
            if let Some(period_block) = &model.period_block {
                let period = group_period_kappa(period_group);
                for (offset, id) in period_block.kappa_ids.iter().cloned().enumerate() {
                    let global_index = if let DerivativeScope::Truncated {
                        lookahead,
                        period_lookahead,
                    } = scope
                    {
                        fixed_dim + q + (lookahead + 1) * r + period_lookahead * s + offset
                    } else {
                        fixed_dim + period_base + period_group * s + offset
                    };
                    let mut gradient = vec![0.0; width];
                    gradient[global_index] = 1.0;
                    random.insert(
                        id,
                        SecondOrderDual {
                            value: period[offset],
                            gradient,
                            hessian: mantra_model::FlatSquare::zeros(width),
                        },
                    );
                }
            }
            // The subject's own resolved group vector (issue #81 axis 1 item C): constant across
            // the whole subject, unlike kappa/period, so it needs no per-(occasion,period) window
            // position — always the trailing block, right after the entire `[eta; kappa; period]`
            // latent window (`fixed_dim + n`). Empty when `group_dim == 0`, exactly reproducing
            // the pre-item-C behavior.
            if group_dim > 0 {
                for (offset, id) in model
                    .group_chain
                    .iter()
                    .flat_map(|tier| tier.group_effect_ids.iter().cloned())
                    .enumerate()
                {
                    let global_index = fixed_dim + n + offset;
                    let mut gradient = vec![0.0; width];
                    gradient[global_index] = 1.0;
                    random.insert(
                        id,
                        SecondOrderDual {
                            value: group_vector[offset],
                            gradient,
                            hessian: mantra_model::FlatSquare::zeros(width),
                        },
                    );
                }
            }
            random
        };

    // Each (occasion, period) pair's dose context is seeded exactly like the pair's own `random`
    // map, already at this pass's global width (issues #99, #197).
    let lowered = crate::occasions::grouped_execution_stream(model, subject, schedule)?;
    let periods = crate::occasions::period_groups_for_stream(&lowered, subject, period_schedule)?;
    let contexts =
        crate::occasions::DoseContexts::build(schedule, period_schedule, |group, period| {
            Ok(crate::dose_events::styles::seeded(
                model,
                &fixed,
                &seed_random(group, period),
            ))
        })?;
    let mut scheduler =
        crate::dose_events::EventScheduler::<SecondOrderDual>::for_groups(model, &lowered.events);
    let mut active_group = lowered.groups.first().copied().unwrap_or(0);
    let mut active_period_group = periods.first().copied().unwrap_or(0);
    let mut random = seed_random(active_group, active_period_group);
    // The model's generated events (issue #194): resolved under the occasion and period of each
    // trigger's record, at the pass's own width, and carried as stops and exact jumps.
    let mut jumps = occasion_generated_jumps(
        model,
        subject,
        &lowered,
        &periods,
        &fixed,
        &random,
        &seed_random,
        &mut breakpoints,
        solver,
        &crate::model_events_detect::OccasionSolve {
            latent: latent.to_vec(),
            group: group.to_vec(),
        },
    )?;
    // The registers each dose value reads (issue #326).
    if let Some(jumps) = &jumps {
        scheduler.set_registers(jumps.register_rows());
    }
    // The baseline is re-evaluated with the active (occasion, period) pair's kappa at time zero
    // and at every reset (issue #105). `random` is already at the pass's global width, so no
    // embedding is needed.
    let initial = model.initial_state_forward(&fixed, &random, width, subject.state_start())?;
    let mut state = OdeStateSecondOrder {
        compartments: (0..n_compartments)
            .map(|index| crate::initial_state::amount_or_zero(&initial, index, width))
            .collect(),
        infusion_rates: vec![0.0; n_compartments],
        transit_history: Vec::new(),
        time: subject.state_start(),
    };
    let mut predictions: Vec<(Prediction, SecondOrderDual)> = Vec::new();
    let mut prediction_live_groups: Vec<Vec<Option<usize>>> = Vec::new();
    let mut prediction_live_period_groups: Vec<Vec<Option<usize>>> = Vec::new();
    let mut dropped_carry_over_sensitivity = Vec::new();
    let mut carry_over = CarryOverTracker::default();
    let (lookahead, period_lookahead) = match scope {
        DerivativeScope::Full => (0, 0),
        DerivativeScope::Truncated {
            lookahead,
            period_lookahead,
        } => (lookahead, period_lookahead),
    };
    let kappa_window_width = (lookahead + 1) * r;
    let period_window_width = (period_lookahead + 1) * s;
    let mut live = match scope {
        DerivativeScope::Full => None,
        DerivativeScope::Truncated { .. } => Some(LiveSegments::new(
            lookahead,
            period_lookahead,
            active_group,
            active_period_group,
        )),
    };
    // Issue #326: a truncated scope moves each generated event's derivatives, formed with its
    // root occasion's effects in the window's last block, into the window in force where the
    // solve applies it.
    let root_pairs = RootPairs::of(&lowered, &periods);
    let frame_for = |live: &LiveSegments| -> crate::switch_jumps::FrameFn<SecondOrderDual> {
        let roots = root_pairs.clone();
        let groups = live.groups.clone();
        let period_groups = live.period_groups.clone();
        std::rc::Rc::new(move |root, value: &SecondOrderDual| {
            let (group, period) = roots.pair(root);
            let mut out = value.clone();
            let shift = groups
                .iter()
                .rev()
                .position(|live| *live == Some(group))
                .unwrap_or(lookahead + 1);
            shift_window(&mut out, q, r, kappa_window_width, shift, "occasion")?;
            if s > 0 {
                let shift = if groups.last() == Some(&Some(group)) {
                    period_groups
                        .iter()
                        .rev()
                        .position(|live| *live == Some(period))
                        .unwrap_or(period_lookahead + 1)
                } else {
                    period_lookahead + 1
                };
                shift_window(
                    &mut out,
                    q + kappa_window_width,
                    s,
                    period_window_width,
                    shift,
                    "period",
                )?;
            }
            Ok(out)
        })
    };
    if let (Some(jumps), Some(live)) = (&mut jumps, &live) {
        jumps.set_frame(frame_for(live))?;
    }

    let events = &lowered.events.events;
    let groups = &lowered.groups;
    let mut i = 0usize;
    while i < events.len() {
        if breakpoints
            .first()
            .is_some_and(|bp| bp.time <= events[i].time)
        {
            let breakpoint_time = breakpoints[0].time;
            state = solve_ode_segment_second_order(
                ode,
                &plan,
                &state,
                breakpoint_time,
                &fixed,
                &random,
                solver.second_order,
                Integration::of(&solver)?,
                order,
                &smooth,
            )?;
            carry_over.observe(&state.compartments);
            if let Some(jumps) = &jumps {
                // A deferred dose of another (occasion, period) pair arriving here switches the
                // solve to its pair, as a recorded lag's does (issue #197); only the full scope
                // defers one (above).
                let after = jumps
                    .landing_pair(&breakpoints, state.time)
                    .filter(|pair| *pair != (active_group, active_period_group))
                    .map(|pair| (pair, seed_random(pair.0, pair.1)));
                if after.is_some() && live.is_some() {
                    return Err(MantraError::Unsupported(
                        "a deferred dose arrives in another occasion or period, whose switch a \
truncated occasion derivative scope (block elimination, washout, lookahead) does not carry; use \
the full derivative scope (issue #197)"
                            .into(),
                    ));
                }
                jumps.cross_due_into(
                    model,
                    &ode.compartments,
                    &breakpoints,
                    state.time,
                    &mut state.compartments,
                    &state.infusion_rates,
                    &mut fixed,
                    &random,
                    after.as_ref().map(|(pair, map)| (*pair, map)),
                )?;
                if let Some(((group, period), map)) = after {
                    active_group = group;
                    active_period_group = period;
                    random = map;
                }
            }
            crate::covariates::apply_due_series_breakpoints(
                &mut breakpoints,
                &mut fixed,
                state.time,
                width,
            );
            continue;
        }
        if groups[i] != active_group || periods[i] != active_period_group {
            // The interval ending at the switch belongs to the *outgoing* (occasion, period)
            // pair: integrate it under that pair's parameters before reseeding (see the matching
            // comment in `occasion_execution::simulate_subject_occasion_aware_with_period`).
            state = solve_ode_segment_second_order(
                ode,
                &plan,
                &state,
                events[i].time,
                &fixed,
                &random,
                solver.second_order,
                Integration::of(&solver)?,
                order,
                &smooth,
            )?;
            carry_over.observe(&state.compartments);
            let occasion_changed = groups[i] != active_group;
            if let Some(live) = &mut live {
                if occasion_changed {
                    let mut dropped = carry_over.drop_at_switch(
                        &mut state.compartments,
                        q,
                        r,
                        kappa_window_width,
                    );
                    if s > 0 {
                        let period_dropped = carry_over.merge_period_reset(
                            &mut state.compartments,
                            q + kappa_window_width,
                            period_window_width,
                        );
                        dropped = dropped.max(period_dropped);
                    }
                    dropped_carry_over_sensitivity.push(dropped);
                    live.enter(groups[i], periods[i]);
                    if let Some(jumps) = &mut jumps {
                        jumps.set_frame(frame_for(live))?;
                    }
                } else if s > 0 {
                    let dropped = carry_over.drop_period_at_switch(
                        &mut state.compartments,
                        q + kappa_window_width,
                        s,
                        period_window_width,
                    );
                    dropped_carry_over_sensitivity.push(dropped);
                    live.enter_period_only(periods[i]);
                    if let Some(jumps) = &mut jumps {
                        jumps.set_frame(frame_for(live))?;
                    }
                }
            }
            active_group = groups[i];
            active_period_group = periods[i];
            random = seed_random(active_group, active_period_group);
        }
        let run_start = i;
        while i < events.len()
            && groups[i] == active_group
            && periods[i] == active_period_group
            && is_observation_like(&events[i].event)
            && breakpoints
                .first()
                .is_none_or(|bp| bp.time > events[i].time)
            && smooth.is_empty()
        {
            i += 1;
        }
        if i > run_start {
            let targets: Vec<f64> = events[run_start..i].iter().map(|r| r.time).collect();
            let run_states = solve_ode_run_second_order(
                ode,
                &plan,
                &state,
                &targets,
                &fixed,
                &random,
                solver.second_order,
                Integration::of(&solver)?,
                order,
            )?;
            for (record, run_state) in events[run_start..i].iter().zip(run_states) {
                state = run_state;
                carry_over.observe(&state.compartments);
                if !push_second_order_prediction_or_probe(
                    &mut predictions,
                    probes.as_deref_mut(),
                    subject,
                    record,
                    &state,
                    model,
                    &fixed_at_record(
                        &fixed,
                        &smooth,
                        &subject_clocks.at(subject, record.time, Some(record.source_row)),
                        model.reads_time,
                        record.time,
                        width,
                    ),
                    &random,
                )? {
                    continue;
                }
                prediction_live_groups.push(
                    live.as_ref()
                        .map(|live| live.groups.clone())
                        .unwrap_or_default(),
                );
                prediction_live_period_groups.push(
                    live.as_ref()
                        .map(|live| live.period_groups.clone())
                        .unwrap_or_default(),
                );
            }
            continue;
        }

        let record = &events[i];
        state = solve_ode_segment_second_order(
            ode,
            &plan,
            &state,
            record.time,
            &fixed,
            &random,
            solver.second_order,
            Integration::of(&solver)?,
            order,
            &smooth,
        )?;
        match &record.event {
            // A state start (issue #303) carries no action: the state already begins at its time.
            EventKind::StateStart => {}
            EventKind::OccasionSwitch { .. } => {}
            EventKind::Dose { .. } => {
                // Only a model with `dose_values` keeps a nominal dose in the stream (issue #99).
                require_no_transit(ode)?;
                let resolved = crate::dose_events::resolve_now_or_later_in(
                    crate::dose_events::DoseSite {
                        scheduler: &mut scheduler,
                        group: contexts.key(active_group, active_period_group),
                        context: contexts.of(active_group, active_period_group),
                    },
                    record,
                    &mut || {
                        crate::dose_events::amounts_by_name(&ode.compartments, &state.compartments)
                    },
                    &table,
                )?;
                // A dose it defers belongs to this record's (occasion, period) pair, applied at
                // its instant under that pair's effects (issue #197). A truncated scope does not
                // carry an instant that moves.
                let deferred = match &resolved {
                    crate::dose_events::Resolved::Now(_) => None,
                    crate::dose_events::Resolved::Later { time, .. } => Some(time.clone()),
                    crate::dose_events::Resolved::Infusion { stop, .. } => Some(stop.clone()),
                };
                if let (Some(time), Some(_)) = (&deferred, &live) {
                    crate::dose_events::refuse_moving_instant_in_truncated_scope(
                        time,
                        record.source_row,
                    )?;
                }
                if let Some(jumps) = jumps.as_mut() {
                    jumps.set_pending_pair(Some((active_group, active_period_group)));
                }
                let action = match resolved {
                    crate::dose_events::Resolved::Now(action) => action,
                    crate::dose_events::Resolved::Later { time, action } => {
                        defer_lagged_dose(
                            ode,
                            jumps.as_mut().map(|jumps| (jumps, &mut breakpoints)),
                            record,
                            crate::switch_jumps::lag_spread(model, record),
                            &time,
                            action,
                        )?;
                        i += 1;
                        continue;
                    }
                    crate::dose_events::Resolved::Infusion { time, stop, start } => {
                        defer_model_infusion(
                            ode,
                            jumps.as_mut().map(|jumps| (jumps, &mut breakpoints)),
                            &time,
                            &stop,
                            start,
                        )?;
                        i += 1;
                        continue;
                    }
                };
                match action_dose_effect(ode, action)? {
                    OdeDoseEffect::Jump { index, amount } => {
                        state.compartments[index] = state.compartments[index].add(&amount);
                    }
                    OdeDoseEffect::Transit { .. }
                    | OdeDoseEffect::InflowStart { .. }
                    | OdeDoseEffect::InflowStop { .. } => {
                        unreachable!("a direct nominal dose resolves to a compartment bolus")
                    }
                }
            }
            EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. } => {
                unreachable!(
                    "unified doses, series events, and occasion switches are lowered before execution"
                )
            }
            EventKind::Reset { compartments } => {
                let baseline = model.initial_state_forward(&fixed, &random, width, record.time)?;
                for index in crate::initial_state::reset_indices(model, compartments)? {
                    state.compartments[index] =
                        crate::initial_state::amount_or_zero(&baseline, index, width);
                }
            }
            EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. } => {
                require_no_transit(ode)?;
                match static_dose_effect(ode, &record.event)?.expect("a dose record has an effect")
                {
                    OdeDoseEffect::Jump { index, amount } => {
                        state.compartments[index] = state.compartments[index]
                            .add(&SecondOrderDual::constant(amount, width));
                    }
                    OdeDoseEffect::Transit { .. } => {
                        unreachable!("a component without a transit input has no transit landing")
                    }
                    OdeDoseEffect::InflowStart { index, rate } => {
                        start_inflow(&mut state.infusion_rates, index, rate);
                    }
                    OdeDoseEffect::InflowStop { index, rate } => {
                        stop_inflow(&mut state.infusion_rates, index, rate)?;
                    }
                }
            }
            EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. }
            | EventKind::AnalysisProbe { .. } => {
                // The run loop above consumes every observation-like record unless a smooth
                // covariate forbids batching (issue #245): then each is read here, after its own
                // segment solve, exactly as the run loop reads it.
                debug_assert!(!smooth.is_empty());
                if push_second_order_prediction_or_probe(
                    &mut predictions,
                    probes.as_deref_mut(),
                    subject,
                    record,
                    &state,
                    model,
                    &fixed_at_record(
                        &fixed,
                        &smooth,
                        &subject_clocks.at(subject, record.time, Some(record.source_row)),
                        model.reads_time,
                        record.time,
                        width,
                    ),
                    &random,
                )? {
                    prediction_live_groups.push(
                        live.as_ref()
                            .map(|live| live.groups.clone())
                            .unwrap_or_default(),
                    );
                    prediction_live_period_groups.push(
                        live.as_ref()
                            .map(|live| live.period_groups.clone())
                            .unwrap_or_default(),
                    );
                }
            }
        }
        carry_over.observe(&state.compartments);
        i += 1;
    }
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    let normalized_dropped_carry_over_sensitivity = carry_over.normalized();
    Ok(OccasionSecondOrderPass {
        records: predictions
            .into_iter()
            .zip(prediction_live_groups)
            .zip(prediction_live_period_groups)
            .map(|(((prediction, dual), live_groups), live_period_groups)| {
                OccasionSecondOrderRecord {
                    prediction,
                    dual,
                    live_groups,
                    live_period_groups,
                }
            })
            .collect(),
        dropped_carry_over_sensitivity,
        normalized_dropped_carry_over_sensitivity,
    })
}

/// Drops `dual`'s oldest kappa block (`q..q + r`) and moves every later kappa block one block
/// older, in gradient and Hessian rows/columns alike; the last block becomes zero and the eta
/// block is untouched (issue #52 Stage 2, truncated passes). Operates only within
/// `[q, q + kappa_window_width)` (issue #81 Stage 2a phase 5: `kappa_window_width =
/// (lookahead + 1)·r`) — a trailing period slot beyond that extent, if `dual` has one, is never
/// read or written here, regardless of `dual`'s own total width; the pre-phase-5 caller passed
/// `kappa_window_width = dual.gradient.len() - q` (no period tail), so this is unchanged for it.
/// With a single kappa block this is exactly [`zero_trailing_derivatives`]`(dual, q)`.
pub(crate) fn shift_kappa_blocks<C: SecondOrderCarrier>(
    dual: &mut C,
    q: usize,
    r: usize,
    kappa_window_width: usize,
) {
    let width = q + kappa_window_width;
    let source = |i: usize| if i < q { i } else { i + r };
    // Every source index is >= its destination, and rows/columns are visited in increasing
    // order, so each source entry is read before it is overwritten.
    let gradient = dual.gradient_entries_mut();
    for i in q..width {
        gradient[i] = if i + r < width { gradient[i + r] } else { 0.0 };
    }
    for i in 0..width {
        for j in 0..width {
            let (si, sj) = (source(i), source(j));
            if si == i && sj == j {
                continue;
            }
            let moved = if si < width && sj < width {
                dual.hessian_row(si)[sj]
            } else {
                0.0
            };
            dual.hessian_row_mut(i)[j] = moved;
        }
    }
}

/// Zeroes `dual`'s gradient entries and Hessian rows/columns at indices `>= keep`: the washout
/// truncation's original single-block drop, and [`shift_kappa_blocks`]'s single-kappa-block
/// special case. Issue #81 Stage 2a phase 7 replaced its two production callers (the period tail's
/// unconditional per-switch reset) with genuine windowed shifting via `CarryOverTracker::
/// drop_period_at_switch`/`merge_period_reset`, so no production path calls this anymore — kept as
/// the independent reference shape `block_elimination`'s own
/// `shifting_kappa_blocks_is_the_explicit_block_permutation_and_reduces_to_zeroing_one_block`
/// checks the general (windowed) math against, this file's own "keep the simple case as a test
/// oracle" convention (see `ArrowSchur::contiguous`/`uniform`).
#[allow(dead_code)]
pub(crate) fn zero_trailing_derivatives(dual: &mut SecondOrderDual, keep: usize) {
    for g in &mut dual.gradient[keep..] {
        *g = 0.0;
    }
    for i in 0..dual.hessian.len() {
        for j in 0..dual.hessian.len() {
            if i >= keep || j >= keep {
                dual.hessian[i][j] = 0.0;
            }
        }
    }
}

/// Routes a second-order observation-like record: an `EventKind::AnalysisProbe` (issue #65)
/// pushes a `TrajectoryPoint` carrying the endpoint compartment's joint gradient and returns
/// `false` (no prediction was pushed); every other record takes the ordinary path and returns
/// `true`.
#[allow(clippy::too_many_arguments)]
fn push_second_order_prediction_or_probe(
    predictions: &mut Vec<(Prediction, SecondOrderDual)>,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    subject: &SubjectEvents,
    record: &mantra_data::EventRecord,
    state: &OdeStateSecondOrder,
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, SecondOrderDual>,
    random: &BTreeMap<SemanticId, SecondOrderDual>,
) -> Result<bool> {
    if let EventKind::AnalysisProbe { side } = &record.event {
        let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
        if let Some(sink) = probes {
            let dual = &endpoint_prediction(model, endpoint, &state.compartments, fixed, random)?;
            sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                time: record.time,
                amounts: None,
                endpoint,
                value: dual.value,
                gradient: dual.gradient.clone(),
                side: *side,
                state: (!matches!(
                    generic_ode_kernel(model)?.dosing,
                    CompiledGenericOdeDosing::Transit { .. }
                ))
                .then(|| state.compartments.iter().map(|c| c.value).collect()),
                generator: None,
            });
        }
        return Ok(false);
    }
    push_second_order_prediction(predictions, subject, record, state, model, fixed, random)?;
    Ok(true)
}

/// Shared prediction-push logic for every observation-like `EventKind`, the `SecondOrderDual`
/// sibling of `push_observation_prediction`/`push_forward_value_prediction` (this file's own
/// "duplicate rather than genericize" convention).
fn push_second_order_prediction(
    predictions: &mut Vec<(Prediction, SecondOrderDual)>,
    subject: &SubjectEvents,
    record: &mantra_data::EventRecord,
    state: &OdeStateSecondOrder,
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, SecondOrderDual>,
    random: &BTreeMap<SemanticId, SecondOrderDual>,
) -> Result<()> {
    let (record_state, observation, lloq, uloq, exclusion_reason) = match &record.event {
        EventKind::Observation { value } => (
            PredictionRecordState::Observed,
            Some(*value),
            None,
            None,
            None,
        ),
        EventKind::CensoredObservation { lloq, uloq, .. } => {
            (PredictionRecordState::Censored, None, *lloq, *uloq, None)
        }
        EventKind::AggregateObservation {
            value, lloq, uloq, ..
        } => (PredictionRecordState::Aggregate, *value, *lloq, *uloq, None),
        EventKind::MissingObservation => (PredictionRecordState::Missing, None, None, None, None),
        EventKind::ExcludedObservation { value, reason } => (
            PredictionRecordState::Excluded,
            *value,
            None,
            None,
            Some(reason.clone()),
        ),
        other => {
            unreachable!("push_second_order_prediction called with non-observation event {other:?}")
        }
    };
    let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
    let dual = endpoint_prediction(model, endpoint, &state.compartments, fixed, random)?;
    let read = read_record_state(
        model,
        endpoint,
        &state.compartments,
        crate::CarriedState::Second,
    )?;
    predictions.push((
        Prediction {
            record_values: Default::default(),
            state: read,
            clocks: None,
            subject: subject.subject.clone(),
            time: record.time,
            source_row: record.source_row,
            endpoint,
            prediction: dual.value,
            record_state,
            observation,
            lloq,
            uloq,
            exclusion_reason,
            lag: None,
            summary: None,
        },
        dual,
    ));
    Ok(())
}

/// A canonical symmetric-index scheme for packing a `HigherOrderDual`'s second-/third-/
/// fourth-order tensors into `solve_ode_segment_higher_order`'s augmented diffsol state. An exact
/// derivative tensor is invariant under permutation of its indices (Clairaut's theorem), so
/// storing only one representative per equivalence class — the canonical (sorted) index tuple —
/// loses no information while cutting the per-compartment chunk from a dense `dimension^4`-scaling
/// count down to a `binomial(dimension+3, 4)`-scaling one (126 vs. 781 at this fixture's joint
/// dimension 5 — the difference between a diffsol solve that finishes in seconds and one that
/// doesn't finish in five minutes, confirmed empirically while implementing this). `order3`/
/// `order4` additionally respect `HigherOrderDual`'s own theta-graded jets (issue #119): they list
/// only the multi-indices the fixed-effect/eta duals passed to `build` actually retain, so the
/// augmented state shrinks with the grading too, not just with the dense-symmetric packing.
struct SymmetricIndex {
    dimension: usize,
    /// The order the scheme was built for, 3 or 4. Never inferred from `order4`: under a grading
    /// that keeps no fourth-order slot (every index theta-typed, a plan with no random effect
    /// under the Hessian policy) a fourth-order jet's `order4` is empty and its `d4` is still the
    /// graded tensor of that order, whose sub-indices `d3`'s grading resolves.
    max_order: u8,
    /// How many leading rows of `d2` are short (theta-linear, issue #103; 0 when dense).
    d2_theta: usize,
    order2: Vec<[usize; 2]>,
    order3: Rc<Vec<[usize; 3]>>,
    order4: Rc<Vec<[usize; 4]>>,
    d3_grading: Grading,
    d4_grading: Grading,
    /// `order3[slot]`'s position in a `Tensor3` of `d3_grading`, so `pack`/`unpack` (run on every
    /// right-hand-side evaluation) move values by position instead of re-deriving each packed
    /// offset from its multi-index.
    order3_offsets: Vec<usize>,
    order4_offsets: Vec<usize>,
}

impl SymmetricIndex {
    #[cfg(test)]
    fn build(dimension: usize, max_order: u8, d3_grading: Grading, d4_grading: Grading) -> Self {
        Self::build_shaped(dimension, max_order, 0, d3_grading, d4_grading)
    }

    /// [`Self::build`] for a jet whose `d2` keeps its leading `d2_theta` rows short: the
    /// theta-by-theta pairs are not packed, so the augmented system carries no component for them.
    fn build_shaped(
        dimension: usize,
        max_order: u8,
        d2_theta: usize,
        d3_grading: Grading,
        d4_grading: Grading,
    ) -> Self {
        let order2: Vec<[usize; 2]> = canonical_tuples(dimension, 2)
            .into_iter()
            .map(|v| [v[0], v[1]])
            .filter(|&[i, j]| i >= d2_theta || j >= d2_theta)
            .collect();
        let order3 = retained_indices_order3(dimension, d3_grading);
        let order4 = if max_order >= 4 {
            retained_indices_order4(dimension, d4_grading)
        } else {
            Rc::new(Vec::new())
        };

        let order3_offsets = order3
            .iter()
            .map(|idx| d3_grading.packed_offset(idx, dimension))
            .collect();
        let order4_offsets = order4
            .iter()
            .map(|idx| d4_grading.packed_offset(idx, dimension))
            .collect();

        Self {
            dimension,
            max_order: if max_order >= 4 { 4 } else { 3 },
            d2_theta,
            order2,
            order3,
            order4,
            d3_grading,
            d4_grading,
            order3_offsets,
            order4_offsets,
        }
    }

    fn chunk_len(&self) -> usize {
        1 + self.dimension + self.order2.len() + self.order3.len() + self.order4.len()
    }

    /// Extracts one compartment's `HigherOrderDual` into its packed chunk, reading only the
    /// canonical-slot entries.
    fn pack(&self, dual: &HigherOrderDual) -> Vec<f64> {
        let mut packed = vec![0.0; self.chunk_len()];
        self.pack_into(dual, &mut packed);
        packed
    }

    /// `pack` into an existing `chunk_len()`-long buffer, so the right-hand side (evaluated on
    /// every solver step) does not allocate one chunk per compartment per call.
    fn pack_into(&self, dual: &HigherOrderDual, packed: &mut [f64]) {
        debug_assert_eq!(packed.len(), self.chunk_len());
        packed[0] = dual.value;
        let mut cursor = 1;
        packed[cursor..cursor + dual.d1.len()].copy_from_slice(&dual.d1);
        cursor += dual.d1.len();
        for idx in &self.order2 {
            packed[cursor] = dual.d2.get(idx[0], idx[1]);
            cursor += 1;
        }
        // A right-hand side that is a pure literal evaluates to a dense dual, whose packed layout
        // is not this scheme's; its slots are read through its own grading instead.
        if dual.d3.grading() == self.d3_grading {
            let d3 = dual.d3.as_packed_slice();
            for &offset in &self.order3_offsets {
                packed[cursor] = d3[offset];
                cursor += 1;
            }
        } else {
            for &idx in self.order3.iter() {
                packed[cursor] = dual.d3[idx];
                cursor += 1;
            }
        }
        if self.order4.is_empty() || dual.d4.grading() == self.d4_grading {
            let d4 = dual.d4.as_packed_slice();
            for &offset in &self.order4_offsets {
                packed[cursor] = d4[offset];
                cursor += 1;
            }
        } else {
            for &idx in self.order4.iter() {
                packed[cursor] = dual.d4[idx];
                cursor += 1;
            }
        }
    }

    /// `unpack` into an existing dual of this scheme's shape (every retained slot is overwritten),
    /// allocating only when `dual` does not have that shape yet -- the first call.
    fn unpack_into(&self, chunk: &[f64], dual: &mut HigherOrderDual) {
        let dim = self.dimension;
        let shaped = dual.d1.len() == dim
            && dual.d2.theta() == self.d2_theta
            && dual.d3.grading() == self.d3_grading
            && dual.d3.packed_len() == self.order3_offsets.len()
            && dual.d4.packed_len() == self.order4_offsets.len()
            && dual.max_order == self.max_order
            && (self.max_order < 4 || dual.d4.grading() == self.d4_grading);
        if !shaped {
            *dual = self.unpack(chunk);
            return;
        }
        dual.value = chunk[0];
        dual.d1.copy_from_slice(&chunk[1..1 + dim]);
        let base2 = 1 + dim;
        for (slot, &[i, j]) in self.order2.iter().enumerate() {
            dual.d2.set_symmetric(i, j, chunk[base2 + slot]);
        }
        let base3 = base2 + self.order2.len();
        let d3 = dual.d3.as_packed_mut_slice();
        for (slot, &offset) in self.order3_offsets.iter().enumerate() {
            d3[offset] = chunk[base3 + slot];
        }
        let base4 = base3 + self.order3.len();
        let d4 = dual.d4.as_packed_mut_slice();
        for (slot, &offset) in self.order4_offsets.iter().enumerate() {
            d4[offset] = chunk[base4 + slot];
        }
        dual.max_order = self.max_order;
    }

    /// Inverse of `pack`: writes each canonical-slot value directly into the symmetric tensor
    /// representation used by `HigherOrderDual`, at this scheme's own grading.
    fn unpack(&self, chunk: &[f64]) -> HigherOrderDual {
        let dim = self.dimension;
        let value = chunk[0];
        let d1 = chunk[1..1 + dim].to_vec();
        let base2 = 1 + dim;
        let mut d2 = Tensor2::zeros_theta_linear(dim, self.d2_theta);
        for (slot, &[i, j]) in self.order2.iter().enumerate() {
            d2.set_symmetric(i, j, chunk[base2 + slot]);
        }
        let base3 = base2 + self.order2.len();
        let mut d3 = Tensor3::zeros(dim, self.d3_grading);
        for (slot, &offset) in self.order3_offsets.iter().enumerate() {
            d3.as_packed_mut_slice()[offset] = chunk[base3 + slot];
        }
        let base4 = base3 + self.order3.len();
        let mut d4 = if self.max_order < 4 {
            Tensor4::zeros(0, Grading::dense())
        } else {
            Tensor4::zeros(dim, self.d4_grading)
        };
        for (slot, &offset) in self.order4_offsets.iter().enumerate() {
            d4.as_packed_mut_slice()[offset] = chunk[base4 + slot];
        }
        HigherOrderDual {
            value,
            d1,
            d2,
            d3,
            d4,
            max_order: self.max_order,
        }
    }
}

/// Loads every compartment's packed chunk from the solver state `x` into `state_map`, reusing the
/// duals (and `chunk`) from the previous call: the right-hand side runs on every solver step, and
/// rebuilding the map (a key `String`, a chunk `Vec` and four tensors per compartment) dominated
/// its allocations.
fn load_higher_order_state_map(
    state_map: &mut BTreeMap<SemanticId, HigherOrderDual>,
    chunk: &mut [f64],
    compartments: &[SemanticId],
    index: &SymmetricIndex,
    x: &HigherOrderV,
) {
    let chunk_len = chunk.len();
    for (i, id) in compartments.iter().enumerate() {
        let base = i * chunk_len;
        for (k, slot) in chunk.iter_mut().enumerate() {
            *slot = x[base + k];
        }
        match state_map.get_mut(id) {
            Some(dual) => index.unpack_into(chunk, dual),
            None => {
                state_map.insert(id.clone(), index.unpack(chunk));
            }
        }
    }
}

fn augmented_higher_order_len(n_compartments: usize, index: &SymmetricIndex) -> usize {
    n_compartments * index.chunk_len()
}

/// The packed right-hand side of a higher-order augmented solve, shared between diffsol and
/// [`JetNewton`].
type HigherOrderRhs = Rc<dyn Fn(&HigherOrderV, &HigherOrderV, f64, &mut HigherOrderV)>;

/// The Newton convergence failures a third- or fourth-order solve meets on the block-diagonal
/// matrix before the rest of it is solved on the exact one ([`JetNewton`]). One: a solve whose
/// iteration never fails is, bit for bit, the solve it was, and a solve that fails once is on a
/// model where it will fail again.
const NEWTON_FAILURES_BEFORE_EXACT: usize = 1;

/// The exact Newton matrix of a higher-order augmented solve (issue #270).
///
/// The Jacobian handed to diffsol is block diagonal: one `f_y` per tensor slot. The true one is
/// block lower triangular (see [`HigherOrderM`]), and what is left out grows with the stiffness
/// of the model times the size of its sensitivities. On a stiff model the iteration then fails at
/// step sizes the error test would allow, each failure is followed by a step 0.3 times as long,
/// and the failures set the step count: a fourth-order pass of a target-binding model took up to
/// 135,000 steps a subject where the second-order solve, whose matrix is exact, took 800.
///
/// Written in jet arithmetic the true linearisation is small: `(I - c J) * delta = r`, with `J`
/// the `n x n` Jacobian whose entries are jets and `delta`, `r` one jet per compartment. This
/// holds `J` at the point the block-diagonal Jacobian was last evaluated at, differenced from the
/// packed right-hand side in each compartment's value, and factors `I - c J` with the jet LU of
/// the Rosenbrock stepper for [`SharedBlockLU`] to solve with.
///
/// It takes over only once a solve's Newton iteration has failed
/// ([`NEWTON_FAILURES_BEFORE_EXACT`]); until then the solver is handed nothing and solves with
/// the shared block as before.
struct JetNewton {
    index: Rc<SymmetricIndex>,
    n: usize,
    rhs: HigherOrderRhs,
    /// Where the Jacobian handed to diffsol was last evaluated, and `J` there once it is asked for.
    point: RefCell<Option<(HigherOrderV, f64)>>,
    jacobian: RefCell<Option<Vec<Vec<HigherOrderDual>>>>,
    armed: Cell<bool>,
}

impl JetNewton {
    /// For a stepper with a Newton iteration; `None` for the others.
    fn for_method(
        method: GenericOdeSolverMethod,
        index: &Rc<SymmetricIndex>,
        n: usize,
        rhs: &HigherOrderRhs,
    ) -> Option<Rc<Self>> {
        matches!(
            method,
            GenericOdeSolverMethod::Bdf | GenericOdeSolverMethod::Esdirk34
        )
        .then(|| {
            Rc::new(Self {
                index: index.clone(),
                n,
                rhs: rhs.clone(),
                point: RefCell::new(None),
                jacobian: RefCell::new(None),
                armed: Cell::new(false),
            })
        })
    }

    /// The layout a higher-order solve is run under: its exact matrix where it has one.
    fn layout_guard(
        newton: Option<Rc<Self>>,
        n: usize,
        chunk_len: usize,
    ) -> SharedBlockLayoutGuard {
        match newton {
            Some(newton) => SharedBlockLayoutGuard::with_exact_newton(n, chunk_len, newton),
            None => SharedBlockLayoutGuard::new(n, chunk_len, vec![Vec::new(); chunk_len]),
        }
    }

    /// Called by the `jac` closure: diffsol is evaluating its Jacobian at `(x, t)`.
    fn evaluated_at(newton: &Option<Rc<Self>>, x: &HigherOrderV, t: f64) {
        let Some(newton) = newton else { return };
        let mut point = newton.point.borrow_mut();
        let same = point.as_ref().is_some_and(|(held, at)| {
            *at == t && (0..x.len()).all(|k| held[k].to_bits() == x[k].to_bits())
        });
        if !same {
            *point = Some((x.clone(), t));
            *newton.jacobian.borrow_mut() = None;
        }
    }

    /// Called after every step with the solve's counters so far.
    fn after_step(
        newton: &Option<Rc<Self>>,
        statistics: &diffsol::ode_solver::OdeSolverStatistics,
    ) {
        if let Some(newton) = newton {
            if statistics.number_of_nonlinear_solver_fails >= NEWTON_FAILURES_BEFORE_EXACT {
                newton.armed.set(true);
            }
        }
    }

    /// `J[row][col]`: the jet of `d f_row / d y_col`, differenced in the value of `y_col`.
    fn difference(&self, x: &HigherOrderV, t: f64) -> Vec<Vec<HigherOrderDual>> {
        let chunk_len = self.index.chunk_len();
        let mut base = x.clone();
        (self.rhs)(x, x, t, &mut base);
        let mut jacobian: Vec<Vec<HigherOrderDual>> = vec![Vec::with_capacity(self.n); self.n];
        let mut moved = x.clone();
        let mut there = x.clone();
        let mut chunk = vec![0.0; chunk_len];
        for col in 0..self.n {
            let at = col * chunk_len;
            let held = x[at];
            let h = crate::rodas4::FD_RELATIVE_STEP * held.abs().max(crate::rodas4::FD_STEP_FLOOR);
            moved[at] = held + h;
            (self.rhs)(&moved, &moved, t, &mut there);
            moved[at] = held;
            for (row, entries) in jacobian.iter_mut().enumerate() {
                for (k, slot) in chunk.iter_mut().enumerate() {
                    *slot = (there[row * chunk_len + k] - base[row * chunk_len + k]) / h;
                }
                entries.push(self.index.unpack(&chunk));
            }
        }
        jacobian
    }

    /// The factored `I - c J` at the held point, with `c` read off `diagonal = I - c f_y`: `None`
    /// before a Jacobian was evaluated, where `J` is not finite, where the right-hand side does
    /// not depend on the state (there is nothing to read `c` off, and nothing left out), and where
    /// the matrix is singular.
    fn factored(&self, diagonal: &nalgebra::DMatrix<f64>) -> Option<JetNewtonFactor> {
        let point = self.point.borrow();
        let (x, t) = point.as_ref()?;
        let mut held = self.jacobian.borrow_mut();
        let jacobian = held.get_or_insert_with(|| self.difference(x, *t));
        let (mut row, mut col, mut largest) = (0, 0, 0.0_f64);
        for (i, entries) in jacobian.iter().enumerate() {
            for (j, entry) in entries.iter().enumerate() {
                if !entry.value.is_finite() {
                    return None;
                }
                if entry.value.abs() > largest {
                    (row, col, largest) = (i, j, entry.value.abs());
                }
            }
        }
        if largest == 0.0 {
            return None;
        }
        let identity = if row == col { 1.0 } else { 0.0 };
        let c = (identity - diagonal[(row, col)]) / jacobian[row][col].value;
        let matrix: Vec<Vec<HigherOrderDual>> = jacobian
            .iter()
            .enumerate()
            .map(|(i, entries)| {
                entries
                    .iter()
                    .enumerate()
                    .map(|(j, entry)| {
                        let mut scaled = entry.scale(-c);
                        if i == j {
                            scaled.value += 1.0;
                        }
                        scaled
                    })
                    .collect()
            })
            .collect();
        Some(JetNewtonFactor {
            index: self.index.clone(),
            n: self.n,
            lu: crate::rodas4_jet::JetLu::factor(matrix).ok()?,
        })
    }
}

impl crate::shared_block_solver::ExactNewton for JetNewton {
    fn factor(
        &self,
        diagonal: &nalgebra::DMatrix<f64>,
    ) -> Option<Box<dyn crate::shared_block_solver::ExactNewtonFactor>> {
        if !self.armed.get() {
            return None;
        }
        let factored = self.factored(diagonal)?;
        Some(Box::new(factored))
    }
}

struct JetNewtonFactor {
    index: Rc<SymmetricIndex>,
    n: usize,
    lu: crate::rodas4_jet::JetLu<HigherOrderDual>,
}

impl crate::shared_block_solver::ExactNewtonFactor for JetNewtonFactor {
    fn solve_in_place(&self, state: &mut [f64]) {
        let chunk_len = self.index.chunk_len();
        let mut jets: Vec<HigherOrderDual> = (0..self.n)
            .map(|i| {
                self.index
                    .unpack(&state[i * chunk_len..(i + 1) * chunk_len])
            })
            .collect();
        self.lu.solve_in_place(&mut jets);
        for (i, jet) in jets.iter().enumerate() {
            self.index
                .pack_into(jet, &mut state[i * chunk_len..(i + 1) * chunk_len]);
        }
    }
}

/// A `GenericOde` component's boundary state at one event-record time, tracked to fourth order —
/// the `HigherOrderDual` sibling of `OdeStateSecondOrder`.
#[derive(Debug, Clone)]
struct OdeStateHigherOrder {
    compartments: Vec<HigherOrderDual>,
    infusion_rates: Vec<f64>,
    /// Resolved `(nominal_time, amount)` dose history for `Transit` dosing (issue #93) —
    /// empty and unused for `Direct` dosing, mirroring `transit_absorption.rs`'s own
    /// non-collapsible history (t^(N-1) does not compose across segments).
    transit_history: Vec<(f64, f64)>,
    time: f64,
}

/// The `HigherOrderDual` sibling of `solve_ode_segment_second_order`: same augmented-state
/// packing design (here at `higher_order_chunk_len`), same block-diagonal order-broadcast Newton
/// preconditioner (looped over every one of the — much larger — `higher_order_chunk_len` slots),
/// same plain (non-`_sens`) diffsol integration. Written as its own concrete function rather than
/// generic over the dual-number order, matching this file's existing preference for concrete
/// duplication over premature genericization (`solve_ode_segment`/`solve_ode_segment_second_order`
/// are likewise hand-written siblings, not one generic function).
#[allow(clippy::too_many_arguments)]
fn solve_ode_segment_higher_order(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeStateHigherOrder,
    target: f64,
    fixed: &BTreeMap<SemanticId, HigherOrderDual>,
    random: &BTreeMap<SemanticId, HigherOrderDual>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
    smooth: &BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
) -> Result<OdeStateHigherOrder> {
    let reads_time = rhs_reads_time(ode, smooth);
    if method == GenericOdeSolverMethod::Auto {
        return solve_with_auto_fallback(method, |m| {
            solve_ode_segment_higher_order(
                ode, plan, state, target, fixed, random, m, tolerances, smooth,
            )
        });
    }
    let dt = target - state.time;
    if dt < 0.0 {
        return Err(MantraError::Validation(
            "events are not time ordered".into(),
        ));
    }
    if dt == 0.0 {
        return Ok(state.clone());
    }

    let n = ode.compartments.len();
    let reference = graded_reference(fixed, random);
    let dimension = reference.map_or(0, |value| value.d1.len());
    let max_order = reference.map_or(4, |value| value.max_order);
    let d2_theta = reference.map_or(0, |value| value.d2.theta());
    let d3_grading = reference.map_or_else(Grading::dense, |value| value.d3.grading());
    let d4_grading = reference.map_or_else(Grading::dense, |value| value.d4.grading());
    let index = Rc::new(SymmetricIndex::build_shaped(
        dimension, max_order, d2_theta, d3_grading, d4_grading,
    ));
    let chunk_len = index.chunk_len();
    let augmented_len = augmented_higher_order_len(n, &index);

    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    for compartment in &state.compartments {
        if !compartment.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite state passed to the generic_ode solver".into(),
            ));
        }
    }

    let transit_index = transit_target_index(ode);

    let y0_packed: Vec<f64> = state
        .compartments
        .iter()
        .flat_map(|dual| index.pack(dual))
        .collect();

    let compartment_ids = ode.compartments.clone();
    let infusion_rates = state.infusion_rates.clone();
    let transit_history = state.transit_history.clone();
    // Absolute time in the closures below is `segment_start + t` (`closure_time_base`).
    let segment_start = closure_time_base(method, state.time);
    // Issue #93: resolved once at full `HigherOrderDual` order, mirroring
    // `solve_ode_segment_second_order`'s identical resolve-once-outside-the-closure treatment.
    let rhs_fixed_values: BTreeMap<SemanticId, f64> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let rhs_random_values: BTreeMap<SemanticId, f64> = random
        .iter()
        .map(|(id, value)| (id.clone(), value.value))
        .collect();
    let dt_cutoff =
        generic_ode_transit_dt_cutoff(ode, plan, &rhs_fixed_values, &rhs_random_values)?;
    let rhs_transit_values = resolve_generic_ode_transit_values(ode, plan, fixed, random)?;
    let rhs_transit_history = transit_history.clone();

    let rhs_plan = plan.clone();
    let rhs_index = index.clone();
    let rhs_compartments = compartment_ids.clone();
    let rhs_fixed = fixed.clone();
    let rhs_random = random.clone();
    let rhs_scratch: RefCell<Vec<HigherOrderDual>> = RefCell::new(Vec::new());
    // What this solve decided about the tape's network calls (issue #103), decided on the first
    // right-hand side from the weights, which do not change within it.
    let rhs_fusion = RefCell::new(mantra_model::NetworkFusion::new());
    let rhs_smooth = smooth.clone();
    // The tape as a compiled program where a back end is installed (issue #425); a smooth
    // covariate's per-call leaves are walked.
    let rhs_tape = RefCell::new(if smooth.is_empty() {
        crate::kernel_program::higher_order_tapes::HigherOrderTape::for_plan(plan, fixed, random)
    } else {
        None
    });
    // Reused across calls (the right-hand side runs on every solver step): the unpacked state,
    // the chunk and output buffers, and the two constant packings below.
    let rhs_state_map: RefCell<BTreeMap<SemanticId, HigherOrderDual>> =
        RefCell::new(BTreeMap::new());
    let rhs_chunk: RefCell<Vec<f64>> = RefCell::new(vec![0.0; chunk_len]);
    let rhs_packed: RefCell<Vec<f64>> = RefCell::new(vec![0.0; chunk_len]);
    let zero_forcing = rhs_index.pack(&HigherOrderDual::constant(0.0, dimension));
    let nan_packed = rhs_index.pack(&HigherOrderDual::constant(f64::NAN, dimension));
    let rhs_infusion_rates = infusion_rates.clone();
    let rhs: HigherOrderRhs = Rc::new(
        move |x: &HigherOrderV, _p: &HigherOrderV, t: f64, y: &mut HigherOrderV| {
            let mut state_map = rhs_state_map.borrow_mut();
            load_higher_order_state_map(
                &mut state_map,
                &mut rhs_chunk.borrow_mut(),
                &rhs_compartments,
                &rhs_index,
                x,
            );
            let mut scratch = rhs_scratch.borrow_mut();
            // Issue #215: the `HigherOrderDual` sibling of `solve_ode_segment`/
            // `solve_ode_segment_second_order`'s identical `Smooth` handling (issue #60, Stage 3).
            let fixed_now = if rhs_smooth.is_empty() {
                None
            } else {
                Some(smooth_covariate_fixed_map(
                    &rhs_fixed,
                    &rhs_smooth,
                    segment_start + t,
                    dimension,
                ))
            };
            let mut tape = rhs_tape.borrow_mut();
            let programmed = match (&fixed_now, tape.as_mut()) {
                (None, Some(tape)) => tape.run(&state_map),
                _ => None,
            };
            let ok = programmed.is_some()
                || tape_forward_fused(
                    &rhs_plan,
                    fixed_now.as_ref().unwrap_or(&rhs_fixed),
                    &rhs_random,
                    &state_map,
                    &mut scratch,
                    &mut rhs_fusion.borrow_mut(),
                )
                .is_ok();
            // Issue #93: state-independent, so never touched by the Jacobian probes below (see
            // `solve_ode_segment_second_order`'s identical reasoning); a domain violation inside
            // `transit_input_rate` propagates as NaN, matching `ode_tape_forward`'s own convention.
            // Without transit dosing the forcing is exactly the all-zero packing, computed once.
            let computed_forcing;
            let forcing_packed: &[f64] = if rhs_transit_values.is_none() {
                &zero_forcing
            } else {
                computed_forcing = sum_transit_forcing(
                    &rhs_transit_values,
                    dimension,
                    &rhs_transit_history,
                    dt_cutoff,
                    segment_start + t,
                )
                .map(|forcing| rhs_index.pack(&forcing))
                .unwrap_or_else(|_| vec![f64::NAN; chunk_len]);
                &computed_forcing
            };
            let mut packed = rhs_packed.borrow_mut();
            for i in 0..n {
                let derivative = match programmed {
                    Some(derivatives) => derivatives.get(i),
                    None if ok => rhs_plan.ode_tape_compartment(&scratch, i).ok(),
                    None => None,
                };
                match derivative {
                    Some(derivative) => rhs_index.pack_into(derivative, &mut packed),
                    None => packed.copy_from_slice(&nan_packed),
                }
                packed[0] += rhs_infusion_rates[i];
                if Some(i) == transit_index {
                    for (k, delta) in forcing_packed.iter().enumerate() {
                        packed[k] += delta;
                    }
                }
                let base = i * chunk_len;
                for (k, value) in packed.iter().enumerate() {
                    y[base + k] = *value;
                }
            }
        },
    );
    let jet_newton = JetNewton::for_method(method, &index, n, &rhs);
    let watched_newton = jet_newton.clone();

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`v`, so build once.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let jac_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let jac_state = RefCell::new(state_leaf_template(&jac_compartments, 1));
    let jac_smooth = smooth.clone();
    let jac_newton = jet_newton.clone();
    let jac = move |x: &HigherOrderV,
                    _p: &HigherOrderV,
                    t: f64,
                    v: &HigherOrderV,
                    y: &mut HigherOrderV| {
        JetNewton::evaluated_at(&jac_newton, x, t);
        // Issue #215: computed once per `jac` call, since a `Smooth`-imputed covariate's value
        // depends only on `t`, which is fixed for the whole call — mirrors
        // `solve_ode_segment_second_order`'s identical single override per call.
        let fixed_map_now = if jac_smooth.is_empty() {
            None
        } else {
            Some(smooth_covariate_fixed_map(
                &fixed_map,
                &jac_smooth,
                segment_start + t,
                1,
            ))
        };
        for slot in 0..chunk_len {
            // The JVP restricted to one tensor slot is linear in that slot's `v` entries alone
            // (see this closure's structural doc comment on `HigherOrderM`/`HigherOrderV` above):
            // if every compartment's `v` component at this slot is exactly zero, the slot's
            // contribution to `y` is exactly zero too — skip the `ode_tape_forward` call entirely
            // rather than computing a provably-zero result. diffsol's sparsity-detection probe
            // (and any coloring built from it) sets exactly one (compartment, slot) input nonzero
            // per call, so this turns an O(chunk_len * n) closure evaluation into O(n) for every
            // detection probe — the dominant cost this optimization targets (issue #112).
            if (0..n).all(|i| v[i * chunk_len + slot] == 0.0) {
                for i in 0..n {
                    y[i * chunk_len + slot] = 0.0;
                }
                continue;
            }
            let mut state_map = jac_state.borrow_mut();
            for (i, id) in jac_compartments.iter().enumerate() {
                let base = i * chunk_len;
                set_state_leaf(&mut state_map, id, x[base], Some(v[base + slot]));
            }
            let mut scratch = jac_scratch.borrow_mut();
            let ok = tape_forward(
                &jac_plan,
                fixed_map_now.as_ref().unwrap_or(&fixed_map),
                &random_map,
                &state_map,
                &mut scratch,
            )
            .is_ok();
            for i in 0..n {
                let base = i * chunk_len;
                y[base + slot] = if ok {
                    jac_plan
                        .ode_tape_compartment(&scratch, i)
                        .map(|value| value.derivatives[0])
                        .unwrap_or(f64::NAN)
                } else {
                    f64::NAN
                };
            }
        }
    };

    let y0_packed_for_init = y0_packed.clone();
    let init = move |_p: &HigherOrderV, _t: f64, y: &mut HigherOrderV| {
        for (i, value) in y0_packed_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };

    let rtol = tolerances.rtol;

    let extract = |y: &HigherOrderV| -> Vec<HigherOrderDual> {
        (0..n)
            .map(|i| {
                let base = i * chunk_len;
                let chunk: Vec<f64> = (0..chunk_len).map(|k| y[base + k]).collect();
                index.unpack(&chunk)
            })
            .collect()
    };

    let construction_started = std::time::Instant::now();
    let mut problem = OdeBuilder::<HigherOrderM>::new()
        .rtol(rtol)
        .atol(augmented_atol(
            tolerances.tolerances,
            &ode.compartments,
            augmented_len,
            chunk_len,
        )?)
        .rhs_implicit(
            move |x: &HigherOrderV, p: &HigherOrderV, t: f64, y: &mut HigherOrderV| rhs(x, p, t, y),
            jac,
        )
        .init(init, augmented_len)
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;
    generic_ode_solver_options(&mut problem, method, tolerances.step_budget);

    // Issue #130 Phase 1: see `solve_ode_segment_directional`'s identical guard for rationale.
    let _shared_block_layout_guard = JetNewton::layout_guard(jet_newton, n, chunk_len);
    let compartments = match method {
        GenericOdeSolverMethod::Auto => return Err(auto_method_unsupported()),
        GenericOdeSolverMethod::Bdf => {
            let mut solver = problem.bdf::<SharedBlockSparseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment_watched(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    reads_time,
                    |solver| JetNewton::after_step(&watched_newton, solver.get_statistics()),
                    None,
                ),
                telemetry::SolveOrder::Higher,
                augmented_len,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Esdirk34 => {
            let mut solver = problem.esdirk34::<SharedBlockSparseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment_watched(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    reads_time,
                    |solver| JetNewton::after_step(&watched_newton, solver.get_statistics()),
                    None,
                ),
                telemetry::SolveOrder::Higher,
                augmented_len,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Tsit45 => {
            let mut solver = problem.tsit45().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            recorded(
                drive_generic_ode_segment(
                    &mut solver,
                    tolerances.step_budget,
                    state.time,
                    dt,
                    reads_time,
                ),
                telemetry::SolveOrder::Higher,
                augmented_len,
                1,
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?;
            extract(&*solver.solution()?)
        }
        GenericOdeSolverMethod::Rodas4 => {
            let rhs_op = problem.eqn().rhs();
            let ctx = *rhs_op.context();
            let mut y0_v = HigherOrderV::zeros(augmented_len, ctx);
            for (i, value) in y0_packed.iter().enumerate() {
                y0_v.set_index(i, *value);
            }
            let results = crate::rodas4::drive_rodas4_run::<_, HigherOrderLS>(
                &rhs_op,
                augmented_len,
                y0_v,
                state.time,
                &[target],
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                chunk_len,
                n,
                telemetry::SolveOrder::Higher,
                rhs_reads_time(ode, smooth),
                tolerances.step_budget,
            )?;
            extract(&results[0])
        }
        GenericOdeSolverMethod::Rodas4Jet => {
            let results = crate::rodas4_jet::drive_rodas4_jet_run(
                plan,
                &compartment_ids,
                fixed,
                random,
                smooth,
                &infusion_rates,
                state.compartments.clone(),
                state.time,
                &[target],
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                telemetry::SolveOrder::Higher,
                tolerances.step_budget,
            )?;
            results
                .into_iter()
                .next()
                .expect("single target produces one result")
        }
        GenericOdeSolverMethod::Tsit45Jet | GenericOdeSolverMethod::Vern7Jet => {
            crate::tsit45_jet::drive_higher_order(
                crate::tsit45_jet::ExplicitPair::of(method).expect("an explicit jet method"),
                tolerances.affine_split,
                plan,
                &compartment_ids,
                fixed,
                random,
                smooth,
                &infusion_rates,
                state.compartments.clone(),
                state.time,
                &[target],
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                telemetry::SolveOrder::Higher,
                tolerances.step_budget,
            )?
            .into_iter()
            .next()
            .expect("single target produces one result")
        }
    };

    Ok(OdeStateHigherOrder {
        compartments,
        infusion_rates: infusion_rates.clone(),
        transit_history: transit_history.clone(),
        time: target,
    })
}

/// The `HigherOrderDual` sibling of `solve_ode_segment_higher_order`, batching every consecutive
/// no-discontinuity target (`targets`, sorted ascending, all `>= state.time`) into ONE continuous
/// diffsol integration instead of one independent solve per target. `EventKind::Observation` (and
/// its censored/missing/excluded siblings) never mutate compartmental state, so a run of them
/// between two dosing events has no discontinuity to justify restarting the BDF integrator's
/// order/step-size history — `solve_ode_segment_higher_order`'s one-solve-per-record loop was
/// rebuilding a fresh solver (order 1, small step size) at every one of those redundant
/// boundaries. Measured on `validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_*`
/// (issue #112): per-solve step counts were roughly constant (~170-230) regardless of segment
/// duration (0.4 to 4.5 time units) — the signature of an order/step-size ramp that never finishes
/// before each artificial restart. `simulate_subject_ode_forward_higher_order` calls this once per
/// maximal run of observation-type records and falls back to `solve_ode_segment_higher_order`
/// one-at-a-time only for the dose/infusion records that genuinely need a state discontinuity
/// applied between solves. Follows this file's own convention (`solve_dense`'s internal loop,
/// `ode_solver/method.rs` in diffsol) of writing out already-passed evaluation times via
/// `interpolate` between accepted BDF steps, rather than stopping the integrator at each one.
#[allow(clippy::too_many_arguments)]
fn solve_ode_run_higher_order(
    ode: &CompiledOdeComponent,
    plan: &Rc<ExecutableModelPlan>,
    state: &OdeStateHigherOrder,
    targets: &[f64],
    fixed: &BTreeMap<SemanticId, HigherOrderDual>,
    random: &BTreeMap<SemanticId, HigherOrderDual>,
    method: GenericOdeSolverMethod,
    tolerances: Integration,
) -> Result<Vec<OdeStateHigherOrder>> {
    if method == GenericOdeSolverMethod::Auto {
        return solve_with_auto_fallback(method, |m| {
            solve_ode_run_higher_order(ode, plan, state, targets, fixed, random, m, tolerances)
        });
    }
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    for &t in targets {
        if t < state.time {
            return Err(MantraError::Validation(
                "events are not time ordered".into(),
            ));
        }
    }
    let base_time = state.time;
    let last_dt = targets.last().copied().unwrap_or(base_time) - base_time;
    if last_dt == 0.0 {
        // every target coincides with the current time; nothing to integrate.
        return Ok(targets.iter().map(|_| state.clone()).collect());
    }

    for value in fixed.values().chain(random.values()) {
        if !value.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite parameter passed to the generic_ode solver".into(),
            ));
        }
    }
    for compartment in &state.compartments {
        if !compartment.value.is_finite() {
            return Err(MantraError::Numerical(
                "non-finite state passed to the generic_ode solver".into(),
            ));
        }
    }

    require_no_transit(ode)?;

    // The jet steppers step the jets as they are: no packing index, packed system,
    // right-hand-side closure or diffsol problem is built for them.
    if matches!(
        method,
        GenericOdeSolverMethod::Rodas4Jet
            | GenericOdeSolverMethod::Tsit45Jet
            | GenericOdeSolverMethod::Vern7Jet
    ) {
        let at_start = targets.iter().take_while(|&&t| t == base_time).count();
        let remaining_targets = &targets[at_start..];
        let atol = tolerances.atol_for_states(&ode.compartments)?;
        let raw = if method == GenericOdeSolverMethod::Rodas4Jet {
            crate::rodas4_jet::drive_rodas4_jet_run(
                plan,
                &ode.compartments,
                fixed,
                random,
                &BTreeMap::new(),
                &state.infusion_rates,
                state.compartments.clone(),
                base_time,
                remaining_targets,
                tolerances.rtol,
                &atol,
                telemetry::SolveOrder::Higher,
                tolerances.step_budget,
            )?
        } else {
            crate::tsit45_jet::drive_higher_order(
                crate::tsit45_jet::ExplicitPair::of(method).expect("an explicit jet method"),
                tolerances.affine_split,
                plan,
                &ode.compartments,
                fixed,
                random,
                &BTreeMap::new(),
                &state.infusion_rates,
                state.compartments.clone(),
                base_time,
                remaining_targets,
                tolerances.rtol,
                &atol,
                telemetry::SolveOrder::Higher,
                tolerances.step_budget,
            )?
        };
        return Ok(std::iter::repeat_n(state.clone(), at_start)
            .chain(
                raw.into_iter()
                    .zip(remaining_targets)
                    .map(|(compartments, &time)| OdeStateHigherOrder {
                        compartments,
                        infusion_rates: state.infusion_rates.clone(),
                        transit_history: state.transit_history.clone(),
                        time,
                    }),
            )
            .collect());
    }

    let n = ode.compartments.len();
    let reference = graded_reference(fixed, random);
    let dimension = reference.map_or(0, |value| value.d1.len());
    let max_order = reference.map_or(4, |value| value.max_order);
    let d2_theta = reference.map_or(0, |value| value.d2.theta());
    let d3_grading = reference.map_or_else(Grading::dense, |value| value.d3.grading());
    let d4_grading = reference.map_or_else(Grading::dense, |value| value.d4.grading());
    let index = Rc::new(SymmetricIndex::build_shaped(
        dimension, max_order, d2_theta, d3_grading, d4_grading,
    ));
    let chunk_len = index.chunk_len();
    let augmented_len = augmented_higher_order_len(n, &index);

    let y0_packed: Vec<f64> = state
        .compartments
        .iter()
        .flat_map(|dual| index.pack(dual))
        .collect();

    let compartment_ids = ode.compartments.clone();
    let infusion_rates = state.infusion_rates.clone();
    let transit_history = state.transit_history.clone();

    let rhs_plan = plan.clone();
    let rhs_index = index.clone();
    let rhs_compartments = compartment_ids.clone();
    let rhs_fixed = fixed.clone();
    let rhs_random = random.clone();
    let rhs_scratch: RefCell<Vec<HigherOrderDual>> = RefCell::new(Vec::new());
    // What this solve decided about the tape's network calls (issue #103), decided on the first
    // right-hand side from the weights, which do not change within it.
    let rhs_fusion = RefCell::new(mantra_model::NetworkFusion::new());
    // See the first higher-order right-hand side's.
    let rhs_tape = RefCell::new(
        crate::kernel_program::higher_order_tapes::HigherOrderTape::for_plan(plan, fixed, random),
    );
    // See the first higher-order right-hand side's identical reuse.
    let rhs_state_map: RefCell<BTreeMap<SemanticId, HigherOrderDual>> =
        RefCell::new(BTreeMap::new());
    let rhs_chunk: RefCell<Vec<f64>> = RefCell::new(vec![0.0; chunk_len]);
    let rhs_packed: RefCell<Vec<f64>> = RefCell::new(vec![0.0; chunk_len]);
    let nan_packed = rhs_index.pack(&HigherOrderDual::constant(f64::NAN, dimension));
    let rhs_infusion_rates = infusion_rates.clone();
    let rhs: HigherOrderRhs = Rc::new(
        move |x: &HigherOrderV, _p: &HigherOrderV, _t: f64, y: &mut HigherOrderV| {
            let mut state_map = rhs_state_map.borrow_mut();
            load_higher_order_state_map(
                &mut state_map,
                &mut rhs_chunk.borrow_mut(),
                &rhs_compartments,
                &rhs_index,
                x,
            );
            let mut scratch = rhs_scratch.borrow_mut();
            let mut tape = rhs_tape.borrow_mut();
            let programmed = tape.as_mut().and_then(|tape| tape.run(&state_map));
            let ok = programmed.is_some()
                || tape_forward_fused(
                    &rhs_plan,
                    &rhs_fixed,
                    &rhs_random,
                    &state_map,
                    &mut scratch,
                    &mut rhs_fusion.borrow_mut(),
                )
                .is_ok();
            let mut packed = rhs_packed.borrow_mut();
            for i in 0..n {
                let derivative = match programmed {
                    Some(derivatives) => derivatives.get(i),
                    None if ok => rhs_plan.ode_tape_compartment(&scratch, i).ok(),
                    None => None,
                };
                match derivative {
                    Some(derivative) => rhs_index.pack_into(derivative, &mut packed),
                    None => packed.copy_from_slice(&nan_packed),
                }
                packed[0] += rhs_infusion_rates[i];
                let base = i * chunk_len;
                for (k, value) in packed.iter().enumerate() {
                    y[base + k] = *value;
                }
            }
        },
    );
    let jet_newton = JetNewton::for_method(method, &index, n, &rhs);
    let watched_newton = jet_newton.clone();

    let jac_plan = plan.clone();
    let jac_compartments = compartment_ids.clone();
    // Issue #136 decision-gate profiling: independent of `x`/`v`, so build once.
    let fixed_map: BTreeMap<SemanticId, ForwardValue> = fixed
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let random_map: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value, 1)))
        .collect();
    let jac_scratch: RefCell<Vec<ForwardValue>> = RefCell::new(Vec::new());
    let jac_state = RefCell::new(state_leaf_template(&jac_compartments, 1));
    let jac_newton = jet_newton.clone();
    let jac = move |x: &HigherOrderV,
                    _p: &HigherOrderV,
                    t: f64,
                    v: &HigherOrderV,
                    y: &mut HigherOrderV| {
        JetNewton::evaluated_at(&jac_newton, x, t);
        for slot in 0..chunk_len {
            if (0..n).all(|i| v[i * chunk_len + slot] == 0.0) {
                for i in 0..n {
                    y[i * chunk_len + slot] = 0.0;
                }
                continue;
            }
            let mut state_map = jac_state.borrow_mut();
            for (i, id) in jac_compartments.iter().enumerate() {
                let base = i * chunk_len;
                set_state_leaf(&mut state_map, id, x[base], Some(v[base + slot]));
            }
            let mut scratch = jac_scratch.borrow_mut();
            let ok =
                tape_forward(&jac_plan, &fixed_map, &random_map, &state_map, &mut scratch).is_ok();
            for i in 0..n {
                let base = i * chunk_len;
                y[base + slot] = if ok {
                    jac_plan
                        .ode_tape_compartment(&scratch, i)
                        .map(|value| value.derivatives[0])
                        .unwrap_or(f64::NAN)
                } else {
                    f64::NAN
                };
            }
        }
    };

    let y0_packed_for_init = y0_packed.clone();
    let init = move |_p: &HigherOrderV, _t: f64, y: &mut HigherOrderV| {
        for (i, value) in y0_packed_for_init.iter().enumerate() {
            y[i] = *value;
        }
    };

    let rtol = tolerances.rtol;

    let extract = |y: &HigherOrderV, time: f64| -> OdeStateHigherOrder {
        let mut compartments = Vec::with_capacity(n);
        for i in 0..n {
            let base = i * chunk_len;
            let chunk: Vec<f64> = (0..chunk_len).map(|k| y[base + k]).collect();
            compartments.push(index.unpack(&chunk));
        }
        OdeStateHigherOrder {
            compartments,
            infusion_rates: infusion_rates.clone(),
            transit_history: transit_history.clone(),
            time,
        }
    };

    let mut results: Vec<OdeStateHigherOrder> = Vec::with_capacity(targets.len());
    let mut next_idx = 0usize;
    while next_idx < targets.len() && targets[next_idx] == base_time {
        results.push(state.clone());
        next_idx += 1;
    }
    if next_idx == targets.len() {
        return Ok(results);
    }
    let remaining_targets = &targets[next_idx..];

    let construction_started = std::time::Instant::now();
    let mut problem = OdeBuilder::<HigherOrderM>::new()
        .rtol(rtol)
        .atol(augmented_atol(
            tolerances.tolerances,
            &ode.compartments,
            augmented_len,
            chunk_len,
        )?)
        .rhs_implicit(
            move |x: &HigherOrderV, p: &HigherOrderV, t: f64, y: &mut HigherOrderV| rhs(x, p, t, y),
            jac,
        )
        .init(init, augmented_len)
        .build()
        .map_err(|e| MantraError::Numerical(format!("generic_ode solver setup failed: {e}")))?;
    generic_ode_solver_options(&mut problem, method, tolerances.step_budget);

    // Issue #130 Phase 1: see `solve_ode_segment_directional`'s identical guard for rationale.
    let _shared_block_layout_guard = JetNewton::layout_guard(jet_newton, n, chunk_len);
    match method {
        GenericOdeSolverMethod::Auto => return Err(auto_method_unsupported()),
        GenericOdeSolverMethod::Bdf => {
            let mut solver = problem.bdf::<SharedBlockSparseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run_watched(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                    |solver| JetNewton::after_step(&watched_newton, solver.get_statistics()),
                    None,
                ),
                telemetry::SolveOrder::Higher,
                augmented_len,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Esdirk34 => {
            let mut solver = problem.esdirk34::<SharedBlockSparseLS>().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run_watched(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                    |solver| JetNewton::after_step(&watched_newton, solver.get_statistics()),
                    None,
                ),
                telemetry::SolveOrder::Higher,
                augmented_len,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Tsit45 => {
            let mut solver = problem.tsit45().map_err(|e| {
                MantraError::Numerical(format!("generic_ode solver setup failed: {e}"))
            })?;
            let construction_wall_time_ns = construction_started.elapsed().as_nanos() as u64;
            results.extend(recorded(
                drive_generic_ode_run(
                    &mut solver,
                    tolerances.step_budget,
                    remaining_targets,
                    base_time,
                    last_dt,
                    extract,
                ),
                telemetry::SolveOrder::Higher,
                augmented_len,
                targets.len(),
                solver.get_statistics(),
                solver.problem(),
                construction_wall_time_ns,
            )?);
        }
        GenericOdeSolverMethod::Rodas4 => {
            let rhs_op = problem.eqn().rhs();
            let ctx = *rhs_op.context();
            let mut y0_v = HigherOrderV::zeros(augmented_len, ctx);
            for (i, value) in y0_packed.iter().enumerate() {
                y0_v.set_index(i, *value);
            }
            let raw = crate::rodas4::drive_rodas4_run::<_, HigherOrderLS>(
                &rhs_op,
                augmented_len,
                y0_v,
                base_time,
                remaining_targets,
                rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                chunk_len,
                n,
                telemetry::SolveOrder::Higher,
                false,
                tolerances.step_budget,
            )?;
            results.extend(
                raw.iter()
                    .zip(remaining_targets)
                    .map(|(y, &time)| extract(y, time)),
            );
        }
        GenericOdeSolverMethod::Rodas4Jet
        | GenericOdeSolverMethod::Tsit45Jet
        | GenericOdeSolverMethod::Vern7Jet => {
            unreachable!("the jet steppers are driven before the packed system is built")
        }
    }

    Ok(results)
}

/// Seeds fixed effects and every eta as `HigherOrderDual` in the joint `[fixed_log; eta]`
/// coordinate — thin alias for `ExecutableModelPlan::seed_joint_higher_order_through_directed`
/// (issue #214: moved to `mantra-model` so every kernel's higher-order seeding, not just
/// `generic_ode`'s, can share one implementation).
pub(crate) fn seed_joint_higher_order_through_directed(
    model: &ExecutableModelPlan,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
) -> (
    BTreeMap<SemanticId, HigherOrderDual>,
    BTreeMap<SemanticId, HigherOrderDual>,
) {
    model.seed_joint_higher_order_through_directed(eta, max_order, policy, fixed_direction)
}

/// The `HigherOrderDual` sibling of `simulate_subject_ode_forward_second_order`, needed for the
/// Laplace log-determinant's exact `theta`-sensitivity
/// (`conditional_nll_joint_higher_order_derivatives`, issue #30 milestone 3). `fixed`/`random`
/// must already be seeded via `seed_joint_higher_order`.
pub(crate) fn simulate_subject_ode_forward_higher_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, HigherOrderDual>,
    random: &BTreeMap<SemanticId, HigherOrderDual>,
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<(Prediction, HigherOrderDual)>> {
    simulate_subject_ode_forward_higher_order_driven(model, subject, fixed, random, None, solver)
}

/// An occasion schedule a fourth-order `generic_ode` solve runs under (issue #293): the random
/// effects of each occasion group, already at the subject's global width, swapped in at the first
/// record of the group while the state flows on, with each group's dose context and baseline.
pub(crate) struct OccasionHigherOrderDrive<'a> {
    /// The occasion group of each record of `subject.events`, by position.
    pub record_group: &'a [usize],
    pub random_by_group: Vec<BTreeMap<SemanticId, HigherOrderDual>>,
    pub contexts: crate::occasions::DoseContexts<HigherOrderDual>,
    /// The declared baseline of a group at an event time (empty without one).
    #[allow(clippy::type_complexity)]
    pub baseline: Box<dyn Fn(usize, f64) -> Result<Vec<Option<HigherOrderDual>>> + 'a>,
}

/// [`simulate_subject_ode_forward_higher_order`], under an occasion drive where one is given.
/// Under a drive `random` is ignored (each group's map is the drive's), and what this loop cannot
/// move with the group (a switch or event the model places, a processed value, a dose deferred
/// to a model-sourced instant, transit dosing) is refused by name.
pub(crate) fn simulate_subject_ode_forward_higher_order_driven(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, HigherOrderDual>,
    random: &BTreeMap<SemanticId, HigherOrderDual>,
    drive: Option<&OccasionHigherOrderDrive<'_>>,
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<(Prediction, HigherOrderDual)>> {
    const DRIVEN: &str = "the exact occasion closure's fourth-order generic_ode pass (issue #293)";
    let ode = generic_ode_kernel(model)?;
    // The occasion group of each record, by source row, and the group the solve starts in.
    let group_of_row: std::collections::HashMap<usize, usize> = match drive {
        Some(drive) => {
            crate::switch_jumps::reject(model, DRIVEN)?;
            if !model.model_events.is_empty() {
                return Err(MantraError::Unsupported(format!(
                    "{DRIVEN} does not carry model-triggered events"
                )));
            }
            if matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. }) {
                return Err(MantraError::Unsupported(format!(
                    "{DRIVEN} does not carry transit dosing"
                )));
            }
            if drive.record_group.len() != subject.events.len() {
                return Err(MantraError::Validation(format!(
                    "{DRIVEN}: the schedule assigns {} records, the subject has {}",
                    drive.record_group.len(),
                    subject.events.len()
                )));
            }
            subject
                .events
                .iter()
                .zip(drive.record_group)
                .map(|(record, &group)| (record.source_row, group))
                .collect()
        }
        None => std::collections::HashMap::new(),
    };
    let group_at = |source_row: usize| -> Result<usize> {
        group_of_row.get(&source_row).copied().ok_or_else(|| {
            MantraError::Validation(format!(
                "{DRIVEN}: an executed record (source row {source_row}) has no occasion group"
            ))
        })
    };
    let mut active_group = match (drive, subject.events.first()) {
        (Some(_), Some(first)) => group_at(first.source_row)?,
        _ => 0,
    };
    let random: &BTreeMap<SemanticId, HigherOrderDual> = match drive {
        Some(drive) => drive.random_by_group.get(active_group).ok_or_else(|| {
            MantraError::Validation(format!(
                "{DRIVEN}: no random effects for group {active_group}"
            ))
        })?,
        None => random,
    };
    require_bound_covariates(model, fixed)?;
    // Issue #93: see `simulate_subject_ode_forward`'s identical reasoning — transit forcing is a
    // genuine function of continuous time, so it disables the run-batching optimization below.
    let is_transit = matches!(ode.dosing, CompiledGenericOdeDosing::Transit { .. });
    let table = model.kernel.route_table();
    let dimension = fixed.values().next().map_or(0, |value| value.d1.len());
    let n = ode.compartments.len();
    check_endpoint_readouts(model)?;

    let plan = Rc::new(model.clone());
    // Grading (issue #119) must match `fixed`'s: this zero state is combined with `fixed`/`random`
    // via dual arithmetic inside the RHS closure, and mismatched non-dense gradings there would be
    // a genuine bug, not a case `effective_grading` should paper over.
    let zero_compartment = graded_reference(fixed, random)
        .map(HigherOrderDual::zeros_like)
        .unwrap_or_else(|| HigherOrderDual::constant(0.0, dimension));
    let initial = crate::initial_state::InitialState::evaluate(model, subject, |time| {
        model.initial_state_forward(fixed, random, dimension, time)
    })?;
    let mut state = OdeStateHigherOrder {
        compartments: (0..n)
            .map(
                |index| match initial.at_start().get(index).and_then(Option::as_ref) {
                    Some(amount) => amount.clone(),
                    None => zero_compartment.clone(),
                },
            )
            .collect(),
        infusion_rates: vec![0.0; n],
        transit_history: Vec::new(),
        time: subject.state_start(),
    };
    // Issue #60, Stage 2: see `simulate_subject_ode_forward`'s identical preamble for the
    // reasoning — a provable no-op when `model.series_backed_covariates` is empty. Grading (issue
    // #119): `HigherOrderDual::constant` always builds a Dense-graded zero (matching
    // `mantra_model::ExecutableModelPlan::extend_fixed_with_covariates`'s existing Stage 1
    // precedent for every dual type, covariates included), so a series-backed covariate under a
    // non-Dense grading shares that pre-existing gap rather than introducing a new one; every
    // production caller of this function uses Dense grading.
    let mut fixed = fixed.clone();
    let mut breakpoints = crate::covariates::generic_ode_breakpoints(model, subject)?;
    let apply_due = |breakpoints: &mut Vec<crate::covariates::SeriesCovariateBreakpoint>,
                     fixed: &mut BTreeMap<SemanticId, HigherOrderDual>,
                     at_time: f64| {
        while breakpoints.first().is_some_and(|bp| bp.time <= at_time) {
            let bp = breakpoints.remove(0);
            if !bp.stop_only {
                fixed.insert(bp.id, HigherOrderDual::constant(bp.value, dimension));
            }
        }
    };
    apply_due(&mut breakpoints, &mut fixed, state.time);
    let mut jumps = crate::switch_jumps::Jumps::resolve(
        model,
        subject,
        &mut fixed,
        random,
        &mut breakpoints,
        solver,
    )?;
    // Issue #317: a reference value is this solve, at this order, of its own model.
    let mut reference = |plan: &ExecutableModelPlan,
                         events: &SubjectEvents,
                         slots: &BTreeMap<SemanticId, HigherOrderDual>|
     -> Result<Vec<HigherOrderDual>> {
        Ok(
            simulate_subject_ode_forward_higher_order(plan, events, slots, random, solver)?
                .into_iter()
                .map(|(_, carrier)| carrier)
                .collect(),
        )
    };
    // Issue #317: the subject's processed values, evaluated inside this solve.
    let mut processed = crate::processed::SubjectProcessed::resolve(
        model,
        subject,
        &mut fixed,
        &mut breakpoints,
        dimension,
        true,
        &mut reference,
    )?;
    let processed_random: BTreeMap<SemanticId, ForwardValue> = random
        .iter()
        .map(|(id, v)| (id.clone(), ForwardValue::constant(v.value(), 0)))
        .collect();
    // Issue #60, Stage 3 / issue #215: every `Smooth`-imputed covariate the model reads, resolved
    // once per subject — a provable no-op unless the model actually declares one. Threaded into
    // every segment solve below (`solve_ode_segment_higher_order`) so its RHS/Jacobian closures
    // can evaluate it continuously at whatever integration time diffsol lands on. Its presence
    // also disables the observation-run batching optimization just below (`smooth.is_empty()` in
    // the run-detection loop), mirroring `simulate_subject_ode_forward`'s identical precedent —
    // only `solve_ode_segment_higher_order` gets the interpolator threaded in, not the batched
    // `solve_ode_run_higher_order`.
    let smooth = crate::covariates::resolve_subject_smooth_covariates(model, subject)?;
    // A branch at this solve's own derivative order, for the carriers of a processed value.
    let mut carrier_branch = |snapshot: &crate::processed::Snapshot<HigherOrderDual>,
                              target: f64|
     -> Result<Vec<HigherOrderDual>> {
        let state = OdeStateHigherOrder {
            compartments: snapshot.compartments.clone(),
            infusion_rates: snapshot.infusion_rates.clone(),
            transit_history: snapshot.transit_history.clone(),
            time: snapshot.time,
        };
        Ok(solve_ode_segment_higher_order(
            ode,
            &plan,
            &state,
            target,
            &snapshot.fixed,
            random,
            solver.higher_order,
            Integration::of(&solver)?,
            &smooth,
        )?
        .compartments)
    };
    let subject_clocks = crate::clocks::SubjectClocks::resolve(model, subject)?;
    let mut predictions = Vec::new();
    let lowered = crate::dose_events::events_for_execution(model, subject)?;
    let dose_context = crate::dose_events::styles::seeded(model, &fixed, random);
    let mut scheduler =
        crate::dose_events::EventScheduler::new(model, &lowered, dose_context.as_ref())?;
    // The registers each dose value reads (issue #326).
    scheduler.set_registers(jumps.register_rows());
    let events = &lowered.events;
    // The random effects in force: the subject's, or under a drive the active group's.
    let mut random_now: &BTreeMap<SemanticId, HigherOrderDual> = random;
    let mut i = 0usize;
    while i < events.len() {
        // Issue #317: a window whose end every record there has acted on closes now.
        if events.get(i).is_none_or(|r| r.time > state.time) {
            for k in processed.due(state.time, true) {
                let mut branch =
                    processed_value_branch(ode, &plan, &processed_random, solver, &smooth);
                processed.close(
                    k,
                    model,
                    subject,
                    &state.compartments,
                    &processed_random,
                    random_now,
                    &mut branch,
                    &mut carrier_branch,
                    &mut fixed,
                )?;
            }
        }
        // Under an occasion drive the record's group is in force from its own time on: the state
        // is carried to it under the outgoing group's effects, then the incoming group's are
        // swapped in (the same convention as the occasion loops).
        if let (Some(drive), Some(record)) = (drive, events.get(i)) {
            let group = group_at(record.source_row)?;
            if group != active_group {
                state = solve_ode_segment_higher_order(
                    ode,
                    &plan,
                    &state,
                    record.time,
                    &fixed,
                    random_now,
                    solver.higher_order,
                    Integration::of(&solver)?,
                    &smooth,
                )?;
                active_group = group;
                random_now = &drive.random_by_group[group];
            }
        }
        let run_start = i;
        while i < events.len()
            && drive.is_none_or(|_| {
                group_at(events[i].source_row).is_ok_and(|group| group == active_group)
            })
            && is_observation_like(&events[i].event)
            && breakpoints
                .first()
                .is_none_or(|bp| bp.time > events[i].time)
            && smooth.is_empty()
            && !is_transit
        {
            i += 1;
        }
        if i > run_start {
            // A maximal run of records that never mutate compartmental state: one continuous
            // diffsol integration instead of `i - run_start` independent cold restarts (see
            // `solve_ode_run_higher_order`'s doc comment, issue #112). A pending series-covariate
            // breakpoint (issue #60, Stage 2) ends a run early, exactly like a non-observation-
            // like record already does.
            let targets: Vec<f64> = events[run_start..i].iter().map(|r| r.time).collect();
            let run_states = solve_ode_run_higher_order(
                ode,
                &plan,
                &state,
                &targets,
                &fixed,
                random_now,
                solver.higher_order,
                Integration::of(&solver)?,
            )?;
            for (record, run_state) in events[run_start..i].iter().zip(run_states) {
                state = run_state;
                push_observation_prediction(
                    &mut predictions,
                    subject,
                    record,
                    model,
                    &state.compartments,
                    &fixed_at_record(
                        &fixed,
                        &smooth,
                        &subject_clocks.at(subject, record.time, Some(record.source_row)),
                        model.reads_time,
                        record.time,
                        dimension,
                    ),
                    random_now,
                )?;
            }
            continue;
        }

        let next_time = events.get(i).map(|r| r.time).unwrap_or(f64::INFINITY);
        if breakpoints.first().is_some_and(|bp| bp.time <= next_time) {
            let breakpoint_time = breakpoints[0].time;
            state = solve_ode_segment_higher_order(
                ode,
                &plan,
                &state,
                breakpoint_time,
                &fixed,
                random_now,
                solver.higher_order,
                Integration::of(&solver)?,
                &smooth,
            )?;
            let before = processed
                .wants(state.time)
                .then(|| processed_snapshot!(state, fixed));
            jumps.cross_due(
                model,
                &ode.compartments,
                &breakpoints,
                state.time,
                &mut state.compartments,
                &state.infusion_rates,
                &mut fixed,
                random_now,
            )?;
            let instant = before
                .as_ref()
                .and_then(|_| jumps.moving_instant(&breakpoints, state.time));
            apply_due(&mut breakpoints, &mut fixed, state.time);
            if let Some(before) = before {
                processed.on_stop(
                    state.time,
                    &before,
                    &processed_snapshot!(state, fixed, instant),
                )?;
                for k in processed.due(state.time, false) {
                    let mut branch =
                        processed_value_branch(ode, &plan, &processed_random, solver, &smooth);
                    processed.close(
                        k,
                        model,
                        subject,
                        &state.compartments,
                        &processed_random,
                        random_now,
                        &mut branch,
                        &mut carrier_branch,
                        &mut fixed,
                    )?;
                }
            }
            continue;
        }

        let record = &events[i];
        state = solve_ode_segment_higher_order(
            ode,
            &plan,
            &state,
            record.time,
            &fixed,
            random_now,
            solver.higher_order,
            Integration::of(&solver)?,
            &smooth,
        )?;
        match record.event {
            // A state start (issue #303) carries no action: the state already begins at its time.
            EventKind::StateStart => {}
            EventKind::Dose { .. } => {
                let site = match drive {
                    Some(drive) => crate::dose_events::DoseSite {
                        scheduler: &mut scheduler,
                        group: drive.contexts.key(active_group, 0),
                        context: drive.contexts.of(active_group, 0),
                    },
                    None => crate::dose_events::DoseSite::subject(&mut scheduler),
                };
                let resolved = crate::dose_events::resolve_now_or_later_in(
                    site,
                    record,
                    &mut || {
                        crate::dose_events::amounts_by_name(&ode.compartments, &state.compartments)
                    },
                    &table,
                )?;
                if drive.is_some() && !matches!(resolved, crate::dose_events::Resolved::Now(_)) {
                    return Err(MantraError::Unsupported(format!(
                        "{DRIVEN} does not carry a dose deferred to an instant the model places"
                    )));
                }
                let action = match resolved {
                    crate::dose_events::Resolved::Now(action) => action,
                    crate::dose_events::Resolved::Later { time, action } => {
                        defer_lagged_dose(
                            ode,
                            Some((&mut jumps, &mut breakpoints)),
                            record,
                            crate::switch_jumps::lag_spread(model, record),
                            &time,
                            action,
                        )?;
                        processed.on_dose(model, subject, record, &jumps, &mut breakpoints)?;
                        i += 1;
                        continue;
                    }
                    crate::dose_events::Resolved::Infusion { time, stop, start } => {
                        defer_model_infusion(
                            ode,
                            Some((&mut jumps, &mut breakpoints)),
                            &time,
                            &stop,
                            start,
                        )?;
                        processed.on_dose(model, subject, record, &jumps, &mut breakpoints)?;
                        i += 1;
                        continue;
                    }
                };
                match action_dose_effect(ode, action)? {
                    OdeDoseEffect::Jump { index, amount } => {
                        state.compartments[index] = state.compartments[index].add(&amount);
                    }
                    OdeDoseEffect::Transit { amount } => {
                        state.transit_history.push((record.time, amount.value));
                    }
                    OdeDoseEffect::InflowStart { .. } | OdeDoseEffect::InflowStop { .. } => {
                        unreachable!(
                            "a nominal instantaneous dose resolves to a bolus or extravascular"
                        )
                    }
                }
                processed.on_dose(model, subject, record, &jumps, &mut breakpoints)?;
            }
            EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("unified doses, series events, and occasion switches are lowered before execution")
            }
            // A metric probe (issue #64) only ever runs through the value-only forward path —
            // `TrajectoryEvaluator` needs no derivative of the trajectory, so it never reaches a
            // higher-order kernel evaluation like this one.
            EventKind::AnalysisProbe { .. } => {
                unreachable!(
                    "analysis probes are not evaluated through higher-order derivative paths"
                )
            }
            EventKind::Reset { ref compartments } => {
                if is_transit {
                    if !compartments.is_empty() {
                        return Err(MantraError::Unsupported(
                            "a transit-dosed generic_ode supports only a reset of every \
compartment (no compartment names): absorption-history state cannot be partially reset (issue \
#93, mirroring transit_absorption_linear's own rule)"
                                .into(),
                        ));
                    }
                    state.transit_history.clear();
                }
                // Under a drive the baseline is the active group's (issue #293).
                let group_baseline = match drive {
                    Some(drive) => Some((drive.baseline)(active_group, record.time)?),
                    None => None,
                };
                for index in crate::initial_state::reset_indices(model, compartments)? {
                    let amount = match &group_baseline {
                        Some(baseline) => baseline.get(index).and_then(Option::as_ref),
                        None => initial
                            .at_reset(record.time)
                            .get(index)
                            .and_then(Option::as_ref),
                    };
                    state.compartments[index] = match amount {
                        Some(amount) => amount.clone(),
                        None => zero_compartment.clone(),
                    };
                }
            }
            EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. } => {
                match static_dose_effect(ode, &record.event)?.expect("a dose record has an effect")
                {
                    OdeDoseEffect::Jump { index, amount } => {
                        state.compartments[index] = state.compartments[index]
                            .add(&HigherOrderDual::constant(amount, dimension));
                    }
                    OdeDoseEffect::Transit { amount } => {
                        state.transit_history.push((record.time, amount));
                    }
                    OdeDoseEffect::InflowStart { index, rate } => {
                        start_inflow(&mut state.infusion_rates, index, rate);
                    }
                    OdeDoseEffect::InflowStop { index, rate } => {
                        stop_inflow(&mut state.infusion_rates, index, rate)?;
                    }
                }
            }
            EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. } => {
                // Issue #215: a `Smooth`-imputed covariate disables the batching loop above
                // entirely (`smooth.is_empty()` in this function's own preamble), so an
                // observation-like record can reach this single-record fallback now — push its
                // prediction directly, the same call the batched branch above makes, rather than
                // assuming it was already consumed by a run.
                push_observation_prediction(
                    &mut predictions,
                    subject,
                    record,
                    model,
                    &state.compartments,
                    &fixed_at_record(
                        &fixed,
                        &smooth,
                        &subject_clocks.at(subject, record.time, Some(record.source_row)),
                        model.reads_time,
                        record.time,
                        dimension,
                    ),
                    random_now,
                )?;
            }
        }
        // The state a record's action leaves, where an `at_trigger` value reads it (#326).
        jumps.after_record(record.source_row, &state.compartments);
        if !is_observation_like(&record.event) && processed.wants(record.time) {
            processed.on_action(record.time, &processed_snapshot!(state, fixed));
        }
        i += 1;
    }
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions)
}

/// Whether an `EventKind` never mutates compartmental state — the condition under which
/// `solve_ode_run_higher_order` can batch a record into a continuous multi-target integration
/// instead of forcing a fresh solver restart (issue #112).
pub(crate) fn is_observation_like(event: &EventKind) -> bool {
    matches!(
        event,
        EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. }
            // A trajectory probe (issue #64) never mutates state, so it batches into a run.
            | EventKind::AnalysisProbe { .. }
    )
}

/// Shared prediction-push logic for every observation-like `EventKind`, factored out so
/// `simulate_subject_ode_forward_higher_order`'s run-batched loop and (nothing else, for now —
/// see its single call site) don't duplicate the four-way match per record.
fn push_observation_prediction(
    predictions: &mut Vec<(Prediction, HigherOrderDual)>,
    subject: &SubjectEvents,
    record: &mantra_data::EventRecord,
    model: &ExecutableModelPlan,
    compartments: &[HigherOrderDual],
    fixed: &BTreeMap<SemanticId, HigherOrderDual>,
    random: &BTreeMap<SemanticId, HigherOrderDual>,
) -> Result<()> {
    let (record_state, observation, lloq, uloq, exclusion_reason) = match &record.event {
        EventKind::Observation { value } => (
            PredictionRecordState::Observed,
            Some(*value),
            None,
            None,
            None,
        ),
        EventKind::CensoredObservation { lloq, uloq, .. } => {
            (PredictionRecordState::Censored, None, *lloq, *uloq, None)
        }
        EventKind::AggregateObservation {
            value, lloq, uloq, ..
        } => (PredictionRecordState::Aggregate, *value, *lloq, *uloq, None),
        EventKind::MissingObservation => (PredictionRecordState::Missing, None, None, None, None),
        EventKind::ExcludedObservation { value, reason } => (
            PredictionRecordState::Excluded,
            *value,
            None,
            None,
            Some(reason.clone()),
        ),
        other => {
            unreachable!("push_observation_prediction called with non-observation event {other:?}")
        }
    };
    let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
    let dual = &endpoint_prediction(model, endpoint, compartments, fixed, random)?;
    let read = read_record_state(model, endpoint, compartments, crate::CarriedState::Higher)?;
    predictions.push((
        Prediction {
            record_values: Default::default(),
            state: read,
            clocks: None,
            subject: subject.subject.clone(),
            time: record.time,
            source_row: record.source_row,
            endpoint,
            prediction: dual.value,
            record_state,
            observation,
            lloq,
            uloq,
            exclusion_reason,
            lag: None,
            summary: None,
        },
        dual.clone(),
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
        simulate_subject_with_joint_second_order_sensitivities,
        simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
    };
    use mantra_data::{compile_events, DoseAdministration, EventRecord, SeriesValue};
    use mantra_model::{
        AdministrationRoute, CategoricalConditionTarget, Endpoint, EtaOptimizerMode, Expression,
        GenericOdeDosing, IndividualParameter, ObservationLikelihood, ParameterDomain,
        ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock, RuntimePolicy,
        ScientificModel, StructuralComponent, TransitShape,
    };
    use mantra_types::math;
    use mantra_types::{SubjectId, Unit};

    /// A one-compartment IV-bolus model expressed via `StructuralComponent::GenericOde`
    /// (`dCentral/dt = -(CL_i/V_i) * Central`), physically identical to
    /// `fixtures/one_compartment_iv_bolus`-style analytical fixtures, so the diffsol-backed
    /// prediction has a known closed form (`Dose * exp(-(CL/V) * t)`) to check against.
    /// Issue #411: the segment closures' slices hold the maps' leaves. On a right-hand side that reads the event time, a walk
    /// through [`IndexedLeaves`] gives the map walk's bits at every point: the value pass, a Jacobian direction, and the
    /// sensitivity seeding of a parameter direction with a chart derivative, the time leaf set where the map path's clone sets
    /// it with a zero tangent.
    #[test]
    fn indexed_leaves_walk_the_maps_bits() {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../validation/clocks/fixtures/sine_elimination.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let compartments = generic_ode_kernel(&plan).unwrap().compartments.clone();
        let n = compartments.len();
        let (fixed_ids, random_ids, _) = plan.ode_tape_leaf_ids().unwrap();
        let time = mantra_model::time_leaf_synthetic_id();
        assert!(
            fixed_ids.contains(&time),
            "the fixture's right-hand side reads the time"
        );
        let smooth: BTreeMap<SemanticId, crate::covariates::SeriesInterpolator> = [(
            time.clone(),
            crate::covariates::SeriesInterpolator::event_time(),
        )]
        .into();
        let fixed_values: BTreeMap<SemanticId, f64> = fixed_ids
            .iter()
            .filter(|id| **id != time)
            .enumerate()
            .map(|(i, id)| (id.clone(), 0.3 + 0.17 * i as f64))
            .collect();
        let random_values: BTreeMap<SemanticId, f64> =
            random_ids.iter().map(|id| (id.clone(), -0.11)).collect();
        let coordinate_of: BTreeMap<SemanticId, usize> = fixed_values
            .keys()
            .chain(random_values.keys())
            .enumerate()
            .map(|(i, id)| (id.clone(), i))
            .collect();
        let chart_derivative: BTreeMap<SemanticId, f64> = fixed_values
            .iter()
            .map(|(id, value)| (id.clone(), math::exp(*value)))
            .collect();
        let data_tangents = BTreeMap::new();
        let d = coordinate_of.len();
        let vector =
            |values: Vec<f64>| <V as diffsol::Vector>::from_vec(values, Default::default());
        let map_of = |values: &BTreeMap<SemanticId, f64>,
                      width: usize|
         -> BTreeMap<SemanticId, ForwardValue> {
            values
                .iter()
                .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, width)))
                .collect()
        };
        let bits = |values: Vec<f64>| values.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        let read = |scratch: &[ForwardValue], derivative: bool| {
            (0..n)
                .map(|i| {
                    let value = plan.ode_tape_compartment(scratch, i).unwrap();
                    if derivative {
                        value.derivatives[0]
                    } else {
                        value.value
                    }
                })
                .collect::<Vec<_>>()
        };
        let new = |width| {
            IndexedLeaves::new(
                &plan,
                &compartments,
                &fixed_values,
                &random_values,
                &smooth,
                width,
            )
            .unwrap()
        };
        let mut value_pass = new(0);
        let mut jacobian_pass = new(1);
        let mut sensitivity_pass = new(1)
            .with_seeds(&plan, &coordinate_of, &chart_derivative, &data_tangents)
            .unwrap();
        for (k, t) in [0.0, 0.7, 3.25, 11.0].into_iter().enumerate() {
            let x = vector((0..n).map(|i| 40.0 / (1.0 + i as f64 + k as f64)).collect());
            let v = vector((0..n).map(|i| 0.5 - 0.3 * i as f64).collect());
            let w = vector(
                (0..d)
                    .map(|i| if i == k % d { 1.0 } else { 0.25 * i as f64 })
                    .collect(),
            );
            let mut scratch = Vec::new();

            let mut state = state_leaf_template(&compartments, 0);
            for (i, id) in compartments.iter().enumerate() {
                set_state_leaf(&mut state, id, x[i], None);
            }
            let fixed = smooth_covariate_fixed_map(&map_of(&fixed_values, 0), &smooth, t, 0);
            tape_forward(
                &plan,
                &fixed,
                &map_of(&random_values, 0),
                &state,
                &mut scratch,
            )
            .unwrap();
            value_pass.set_point(&x, None, t);
            assert!(value_pass.forward(&plan, &x, None, n));
            assert_eq!(
                bits(read(&scratch, false)),
                bits(read(&value_pass.scratch, false))
            );

            let mut state = state_leaf_template(&compartments, 1);
            for (i, id) in compartments.iter().enumerate() {
                set_state_leaf(&mut state, id, x[i], Some(v[i]));
            }
            let fixed = smooth_covariate_fixed_map(&map_of(&fixed_values, 1), &smooth, t, 1);
            tape_forward(
                &plan,
                &fixed,
                &map_of(&random_values, 1),
                &state,
                &mut scratch,
            )
            .unwrap();
            jacobian_pass.set_point(&x, Some(&v), t);
            assert!(jacobian_pass.forward(&plan, &x, Some(&v), n));
            assert_eq!(
                bits(read(&scratch, true)),
                bits(read(&jacobian_pass.scratch, true))
            );

            // The sensitivity closure's map path: every fixed and random entry seeded by its coordinate, the time inserted.
            let mut fixed = map_of(&fixed_values, 1);
            for (id, entry) in fixed.iter_mut() {
                entry.derivatives[0] = w[coordinate_of[id]] * chart_derivative[id];
            }
            fixed.insert(time.clone(), ForwardValue::constant(t, 1));
            let mut random = map_of(&random_values, 1);
            for (id, entry) in random.iter_mut() {
                entry.derivatives[0] = w[coordinate_of[id]];
            }
            let state: BTreeMap<SemanticId, ForwardValue> = compartments
                .iter()
                .enumerate()
                .map(|(i, id)| (id.clone(), ForwardValue::constant(x[i], 1)))
                .collect();
            tape_forward(&plan, &fixed, &random, &state, &mut scratch).unwrap();
            sensitivity_pass.set_point(&x, None, t);
            sensitivity_pass.seed(&w);
            assert!(sensitivity_pass.forward(&plan, &x, None, n));
            let expected = read(&scratch, true);
            assert!(
                expected.iter().any(|value| *value != 0.0),
                "the direction moves the right-hand side"
            );
            assert_eq!(bits(expected), bits(read(&sensitivity_pass.scratch, true)));
        }
    }

    /// Issue #411: a tape leaf the maps do not hold leaves the closures on the map path, which names it on each call.
    #[test]
    fn indexed_leaves_refuse_a_leaf_the_maps_lack() {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../validation/clocks/fixtures/sine_elimination.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let compartments = generic_ode_kernel(&plan).unwrap().compartments.clone();
        let (_, random_ids, _) = plan.ode_tape_leaf_ids().unwrap();
        let random: BTreeMap<SemanticId, f64> =
            random_ids.iter().map(|id| (id.clone(), 0.0)).collect();
        // No smooth time leaf and no fixed values: the time and the parameters are missing.
        assert!(IndexedLeaves::new(
            &plan,
            &compartments,
            &BTreeMap::new(),
            &random,
            &BTreeMap::new(),
            0
        )
        .is_none());
    }

    fn one_compartment_generic_ode_model(cl: f64, v: f64) -> ExecutableModelPlan {
        one_compartment_generic_ode_scientific_model(cl, v)
            .compile()
            .unwrap()
    }

    /// The source of [`one_compartment_generic_ode_model`], for a test that changes its
    /// derivative before compiling.
    fn one_compartment_generic_ode_scientific_model(cl: f64, v: f64) -> ScientificModel {
        ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    // Realistic relative to the ~20-100 ng/mL concentrations these fixtures
                    // produce — a much tighter sigma makes the likelihood razor-sharp enough that
                    // `DampedNewton`'s first step from eta=0 under a genuine eta mismatch can
                    // overshoot into a different local stationary point (observed while writing
                    // `generic_ode_conditional_nll_gradient_hessian_matches_analytical_kernel_at_fixed_eta`, a
                    // pre-existing fragility of the shared damped-Newton/backtracking machinery
                    // under a razor-sharp likelihood, not a defect in either kernel's Hessian).
                    value: 5.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                state_units: Default::default(),
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Divide {
                                numerator: Box::new(Expression::Individual {
                                    id: SemanticId("CL_i".into()),
                                }),
                                denominator: Box::new(Expression::Individual {
                                    id: SemanticId("V_i".into()),
                                }),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }],
                dosing: GenericOdeDosing::Direct {
                    dose_compartment: SemanticId("Central".into()),
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        }
    }

    /// The one-compartment `generic_ode` model with elimination `-(CL/V) A^GAMMA`, the exponent an
    /// estimated parameter (issue #14).
    fn power_elimination_model(cl: f64, v: f64, gamma: f64) -> ExecutableModelPlan {
        power_elimination_scientific_model(cl, v, gamma)
            .compile()
            .unwrap()
    }

    /// [`power_elimination_model`] before compilation.
    fn power_elimination_scientific_model(cl: f64, v: f64, gamma: f64) -> ScientificModel {
        let mut model = one_compartment_generic_ode_scientific_model(cl, v);
        model.parameters.push(PopulationParameter {
            id: SemanticId("GAMMA".into()),
            value: gamma,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
        model.individual_parameters.push(IndividualParameter {
            id: SemanticId("GAMMA_i".into()),
            unit: Unit::new("1").unwrap(),
            expression: Expression::Fixed {
                id: SemanticId("GAMMA".into()),
            },
        });
        let StructuralComponent::GenericOde { derivatives, .. } = &mut model.components[0] else {
            unreachable!()
        };
        derivatives[0] = Expression::Negate {
            arg: Box::new(Expression::Multiply {
                args: vec![
                    Expression::Divide {
                        numerator: Box::new(Expression::Individual {
                            id: SemanticId("CL_i".into()),
                        }),
                        denominator: Box::new(Expression::Individual {
                            id: SemanticId("V_i".into()),
                        }),
                    },
                    Expression::Pow {
                        base: Box::new(Expression::State {
                            id: SemanticId("Central".into()),
                        }),
                        exponent: Box::new(Expression::Individual {
                            id: SemanticId("GAMMA_i".into()),
                        }),
                    },
                ],
            }),
        };
        model
    }

    /// The one-compartment `generic_ode` model with elimination `-(CL/V) sqrt(A)^powers`: with two
    /// factors it is linear elimination whose right-hand side is undefined at a negative amount;
    /// with one it empties at a finite time and has no right-hand side past it (issue #14).
    fn sqrt_guarded_elimination_model(cl: f64, v: f64, powers: usize) -> ExecutableModelPlan {
        let mut model = one_compartment_generic_ode_scientific_model(cl, v);
        let StructuralComponent::GenericOde { derivatives, .. } = &mut model.components[0] else {
            unreachable!()
        };
        let mut args = vec![Expression::Divide {
            numerator: Box::new(Expression::Individual {
                id: SemanticId("CL_i".into()),
            }),
            denominator: Box::new(Expression::Individual {
                id: SemanticId("V_i".into()),
            }),
        }];
        for _ in 0..powers {
            args.push(Expression::Sqrt {
                arg: Box::new(Expression::State {
                    id: SemanticId("Central".into()),
                }),
            });
        }
        derivatives[0] = Expression::Negate {
            arg: Box::new(Expression::Multiply { args }),
        };
        model.compile().unwrap()
    }

    /// Issue #14: a state watch records and never steers. The predictions inside one are the
    /// predictions outside it, bit for bit, and it sees what it is there to see: in the quiet tail
    /// (the amount near 1e-29 of the dose by 2 h) the Rosenbrock steppers' grown steps put a stage
    /// below zero (a domain error, a rejected attempt, an evaluation point below zero), and every
    /// accepted and written-out amount is the trajectory.
    #[test]
    fn a_state_watch_sees_the_trials_and_changes_no_result() {
        let (cl, v, dose) = (40.0, 1.0, 1.0e6);
        let plan = sqrt_guarded_elimination_model(cl, v, 2);
        let subject = bolus_then_observations(dose, &[0.1, 2.0]);
        // `bdf` is not here: its corrector's iterates go below zero in this tail and it stops at
        // the minimum step size (`a_newton_corrector_cannot_cross_a_quiet_tail_below_its_domain`).
        for (method, first) in [
            (GenericOdeSolverMethod::Rodas4, false),
            (GenericOdeSolverMethod::Rodas4, true),
            (GenericOdeSolverMethod::Rodas4Jet, true),
        ] {
            let run = || -> Vec<f64> {
                if first {
                    crate::simulate_subject_with_sensitivities(
                        &plan,
                        &subject,
                        &[0.0],
                        GenericOdeSolverPolicy {
                            first_order: method,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                    .iter()
                    .map(|p| p.prediction.prediction)
                    .collect()
                } else {
                    crate::simulate_subject(
                        &plan,
                        &subject,
                        &[0.0],
                        GenericOdeSolverPolicy {
                            value_only: method,
                            ..Default::default()
                        },
                    )
                    .unwrap()
                    .iter()
                    .map(|p| p.prediction)
                    .collect()
                }
            };
            let unwatched = run();
            let (watched, watch) = crate::step_trace::watched_states(1, run);
            assert_eq!(
                unwatched.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
                watched.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
                "{method:?}"
            );
            assert!(watch.tape_evaluations > 0, "{method:?}");
            // Two observation times written out, each the trajectory.
            assert_eq!(watch.outputs.len(), 2, "{method:?}: {:?}", watch.outputs);
            for (output, &p) in watch.outputs.iter().zip(&watched) {
                assert_eq!(output.amounts, vec![p], "{method:?}");
            }
            assert!(!watch.accepted.is_empty(), "{method:?}");
            assert!(
                watch.accepted.iter().all(|s| s.amounts[0] > 0.0),
                "{method:?}"
            );
            {
                assert!(watch.domain_errors > 0, "{method:?}");
                assert!(watch.rejected_trials > 0, "{method:?}");
                assert!(
                    watch.min_evaluated[0] < 0.0,
                    "{method:?}: {:?}",
                    watch.min_evaluated
                );
            }
        }
        // Nothing is collected outside a watch.
        assert!(!crate::step_trace::is_watching());
    }

    /// Issue #14: telemetry records a solve that failed, with the work it did and its typed kind,
    /// where it used to record only solves that finished. `dA/dt = -k sqrt(A)` empties at
    /// `2 sqrt(A0) / k` (5 h here) and has no right-hand side past it, so a solve to 10 h fails.
    #[test]
    fn telemetry_records_a_failed_solve_with_its_work_and_kind() {
        let plan = sqrt_guarded_elimination_model(4.0, 1.0, 1);
        let subject = bolus_then_observations(100.0, &[10.0]);
        for method in [GenericOdeSolverMethod::Bdf, GenericOdeSolverMethod::Rodas4] {
            let (error, recorder) = telemetry::record(|| {
                crate::simulate_subject(
                    &plan,
                    &subject,
                    &[0.0],
                    GenericOdeSolverPolicy {
                        value_only: method,
                        ..Default::default()
                    },
                )
                .expect_err("no right-hand side past the time the amount empties")
            });
            let MantraError::OdeSolverFailure { kind, .. } = error else {
                panic!("{method:?}: expected a typed solver failure, got {error:?}");
            };
            let snapshot = recorder.snapshot();
            let value = &snapshot.by_order[0];
            assert_eq!(value.order, "value");
            assert_eq!(value.solves, 0, "{method:?}");
            assert_eq!(value.failed_solves, 1, "{method:?}");
            assert!(value.steps > 0, "{method:?}: {value:?}");
            assert!(value.rhs_evaluations > 0, "{method:?}: {value:?}");
            let failures = &snapshot.solver_failures;
            let counted = match kind {
                mantra_types::OdeSolverFailureKind::SingularStageMatrix => {
                    failures.singular_stage_matrix
                }
                mantra_types::OdeSolverFailureKind::MinimumStepSizeReached => {
                    failures.minimum_step_size_reached
                }
                mantra_types::OdeSolverFailureKind::StepBudgetExceeded => {
                    failures.step_budget_exceeded
                }
                mantra_types::OdeSolverFailureKind::NonlinearSolverDiverged => {
                    failures.nonlinear_solver_diverged
                }
                mantra_types::OdeSolverFailureKind::NonFiniteState => failures.non_finite_state,
                mantra_types::OdeSolverFailureKind::Other => failures.other,
            };
            assert_eq!(counted, 1, "{method:?}: {kind:?} {failures:?}");
        }
        // Every order has a row, `hessian_vector` included.
        assert_eq!(
            telemetry::Recorder::new()
                .snapshot()
                .by_order
                .last()
                .unwrap()
                .order,
            "hessian_vector"
        );
    }

    /// Issue #14: diffsol's Runge-Kutta error norm is a `max` that drops a NaN, so an explicit step
    /// whose stage left the right-hand side's domain passed its error test with a NaN state, and a
    /// value-only `tsit45` solve of Hill elimination (`pow` of the amount, undefined below zero)
    /// returned NaN predictions with no error. Such a step is now a typed `NonFiniteState`
    /// failure, and `auto` falls back from it to `bdf`, whose corrector refuses the step.
    #[test]
    fn an_explicit_step_into_a_nan_state_is_a_typed_failure_and_auto_falls_back() {
        let state = |id: &str| serde_json::json!({"op": "state", "id": id});
        let hill = serde_json::json!({"op": "pow", "base": state("Central"), "exponent": {"op": "fixed", "id": "H"}});
        let rate = serde_json::json!({"op": "divide",
            "numerator": {"op": "multiply", "args": [{"op": "individual", "id": "VMAX_i"}, hill]},
            "denominator": {"op": "add", "args": [
                {"op": "pow", "base": {"op": "fixed", "id": "KM"}, "exponent": {"op": "fixed", "id": "H"}}, hill]}});
        let parameter = |id: &str, value: f64, role: &str| {
            serde_json::json!({
            "id": id, "value": value, "unit": {"symbol": "1"}, "domain": "positive", "role": role})
        };
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "hill", "parameters": [parameter("VMAX", 50.0, "structural"),
                    parameter("KM", 5.0, "structural"), parameter("H", 1.5, "structural"),
                    parameter("SIGMA", 0.5, "residual")],
                "random_effects": [{"id": "IIV", "effects": ["ETA_VMAX"], "covariance": [[0.09]]}],
                "individual_parameters": [{"id": "VMAX_i", "unit": {"symbol": "1"}, "expression":
                    {"op": "multiply", "args": [{"op": "fixed", "id": "VMAX"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_VMAX"}}]}}],
                "components": [{"kind": "generic_ode", "id": "PK",
                    "compartments": ["Central", "Eliminated"],
                    "derivatives": [{"op": "negate", "arg": rate}, rate],
                    "dosing": {"mode": "direct", "dose_compartment": "Central"}}],
                "endpoints": [{"id": "DV", "component": "PK",
                    "prediction": {"compartment": {"id": "Central"}},
                    "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]},
            "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {}});
        let plan = mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let subject = bolus_then_observations(100.0, &[0.25, 0.5, 1.0, 2.0, 4.0, 8.0]);
        let policy = |method| GenericOdeSolverPolicy {
            value_only: method,
            tolerances: GenericOdeTolerances {
                rtol: 1e-4,
                atol: 1e-6,
                ..Default::default()
            },
            ..Default::default()
        };
        let error = crate::simulate_subject(
            &plan,
            &subject,
            &[0.0],
            policy(GenericOdeSolverMethod::Tsit45),
        )
        .expect_err("an accepted NaN state is a failure, never NaN predictions");
        assert!(
            matches!(
                error,
                MantraError::OdeSolverFailure {
                    kind: mantra_types::OdeSolverFailureKind::NonFiniteState,
                    ..
                }
            ),
            "{error:?}"
        );
        let auto = crate::simulate_subject(
            &plan,
            &subject,
            &[0.0],
            policy(GenericOdeSolverMethod::Auto),
        )
        .unwrap();
        let bdf =
            crate::simulate_subject(&plan, &subject, &[0.0], policy(GenericOdeSolverMethod::Bdf))
                .unwrap();
        for (a, b) in auto.iter().zip(&bdf) {
            assert_eq!(a.prediction.to_bits(), b.prediction.to_bits());
        }
    }

    /// Issue #14: the Rosenbrock steppers' first attempt spanned the whole segment, and on
    /// Michaelis-Menten elimination with `Vmax / Km = 1000` at rtol 1e-4 that single step passed
    /// the embedded error test: the run was one accepted step and ended at an amount of -49 where
    /// the solution is 1e-4. They now start from the Hairer-Wanner starting step and land on the
    /// closed form `A = Km W((A0/Km) exp((A0 - Vmax t)/Km))`, evaluated here in log space.
    #[test]
    fn rosenbrock_steppers_do_not_take_a_whole_segment_on_trust() {
        let (vmax, km, dose) = (50.0, 0.05, 100.0);
        let state = serde_json::json!({"op": "state", "id": "Central"});
        let rate = serde_json::json!({"op": "divide",
            "numerator": {"op": "multiply", "args": [{"op": "individual", "id": "VMAX_i"}, state]},
            "denominator": {"op": "add", "args": [{"op": "fixed", "id": "KM"}, state]}});
        let parameter = |id: &str, value: f64, role: &str| {
            serde_json::json!({
            "id": id, "value": value, "unit": {"symbol": "1"}, "domain": "positive", "role": role})
        };
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "mm", "parameters": [parameter("VMAX", vmax, "structural"),
                    parameter("KM", km, "structural"), parameter("SIGMA", 0.5, "residual")],
                "random_effects": [{"id": "IIV", "effects": ["ETA_VMAX"], "covariance": [[0.09]]}],
                "individual_parameters": [{"id": "VMAX_i", "unit": {"symbol": "1"}, "expression":
                    {"op": "multiply", "args": [{"op": "fixed", "id": "VMAX"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_VMAX"}}]}}],
                "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                    "derivatives": [{"op": "negate", "arg": rate}],
                    "dosing": {"mode": "direct", "dose_compartment": "Central"}}],
                "endpoints": [{"id": "DV", "component": "PK",
                    "prediction": {"compartment": {"id": "Central"}},
                    "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]},
            "data_bindings": [], "capability_requirements": ["pk.generic_ode"], "extensions": {}});
        let plan = mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let times = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0];
        let subject = bolus_then_observations(dose, &times);
        // W(exp(x)) by Newton on w + ln w = x; W(exp(x)) = exp(x) to rounding far below zero.
        let w_of_exp = |x: f64| {
            if x < -40.0 {
                return math::exp(x);
            }
            let mut w = if x > 1.0 {
                x - math::ln(x)
            } else {
                math::exp(x)
            };
            for _ in 0..100 {
                w -= (w + math::ln(w) - x) / (1.0 + 1.0 / w);
            }
            w
        };
        let exact: Vec<f64> = times
            .iter()
            .map(|t| km * w_of_exp(math::ln(dose / km) + (dose - vmax * t) / km))
            .collect();
        let tolerances = GenericOdeTolerances {
            rtol: 1e-4,
            atol: 1e-6,
            ..Default::default()
        };
        let value = crate::simulate_subject(
            &plan,
            &subject,
            &[0.0],
            GenericOdeSolverPolicy {
                value_only: GenericOdeSolverMethod::Rodas4,
                tolerances,
                ..Default::default()
            },
        )
        .unwrap();
        let first = crate::simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &[0.0],
            GenericOdeSolverPolicy {
                first_order: GenericOdeSolverMethod::Rodas4Jet,
                tolerances,
                ..Default::default()
            },
        )
        .unwrap();
        for (i, &exact) in exact.iter().enumerate() {
            for p in [value[i].prediction, first[i].prediction.prediction] {
                assert!(
                    (p - exact).abs() <= 1e-3 * exact.abs().max(1e-3 * dose),
                    "t={}: {p} vs {exact}",
                    times[i]
                );
            }
        }
    }

    /// Issue #14: a stepper must come back from a trial that leaves the right-hand side's domain.
    /// `dA/dt = -k sqrt(A) sqrt(A)` is linear elimination written so that a negative amount is
    /// outside the right-hand side's domain (the closures answer NaN there). In its quiet tail (the
    /// amount is 1e-29 of the dose by 2 h) the error test lets the Rosenbrock steps grow until a
    /// stage lands below zero. Those steppers turned that NaN into a NaN step size and spent their
    /// reject budget; they must instead shrink, recover and land on `A0 exp(-k t)`.
    #[test]
    fn generic_ode_steppers_recover_from_a_trial_outside_the_rhs_domain() {
        let (cl, v, dose) = (40.0, 1.0, 1.0e6);
        let plan = sqrt_guarded_elimination_model(cl, v, 2);
        let times = [0.5, 2.0];
        let subject = bolus_then_observations(dose, &times);
        let exact = |t: f64| dose * math::exp(-cl / v * t);
        let check = |method: GenericOdeSolverMethod, predictions: Vec<f64>| {
            assert!(
                (predictions[0] - exact(0.5)).abs() / exact(0.5) < 1e-4,
                "{method:?}: {predictions:?}"
            );
            // Far below the absolute tolerance (1e-10) by 2 h.
            assert!(
                (predictions[1] - exact(2.0)).abs() < 1e-12,
                "{method:?}: {predictions:?}"
            );
        };
        let (value, watch) = crate::step_trace::watched_states(1, || {
            crate::simulate_subject(
                &plan,
                &subject,
                &[0.0],
                GenericOdeSolverPolicy {
                    value_only: GenericOdeSolverMethod::Rodas4,
                    ..Default::default()
                },
            )
        });
        assert!(watch.domain_errors_at_negative > 0, "{watch:?}");
        check(
            GenericOdeSolverMethod::Rodas4,
            value.unwrap().iter().map(|p| p.prediction).collect(),
        );
        for method in [
            GenericOdeSolverMethod::Rodas4,
            GenericOdeSolverMethod::Rodas4Jet,
        ] {
            let (first, watch) = crate::step_trace::watched_states(1, || {
                crate::simulate_subject_with_sensitivities(
                    &plan,
                    &subject,
                    &[0.0],
                    GenericOdeSolverPolicy {
                        first_order: method,
                        ..Default::default()
                    },
                )
            });
            assert!(watch.domain_errors_at_negative > 0, "{method:?}: {watch:?}");
            check(
                method,
                first
                    .unwrap_or_else(|e| panic!("{method:?}: {e}"))
                    .iter()
                    .map(|p| p.prediction.prediction)
                    .collect(),
            );
        }
    }

    /// Issue #14: an infusion into an empty compartment through `pow` of the amount. `pow` used to
    /// refuse a zero base, so every stepper failed at the infusion's first instant. At a zero
    /// base it now has the value 0 with its one-sided derivatives, and an amount that is zero in
    /// every direction (the empty compartment, its sensitivities zero) gives exactly zero. With
    /// `GAMMA = 1` the solve is `(R/k)(1 - exp(-k t))` and its eta-derivative, at every order;
    /// with `GAMMA = 1.5` every order runs, and `bdf` and `rodas4` agree. Issue #359: at second and
    /// higher order `rodas4` forward-differences the augmented state, and a nudged derivative slot
    /// gives `pow` a zero base carrying derivatives, which it refuses at `GAMMA = 1.5`; the column is
    /// taken from just inside the domain, and `rodas4` agrees with the default policy there too.
    #[test]
    fn an_infusion_into_an_empty_compartment_through_pow_runs_at_every_order() {
        let (cl, v, rate) = (4.0, 20.0, 50.0);
        let k = cl / v;
        let times = [0.5, 2.0, 6.0];
        let mut records = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::InfusionStart {
                rate,
                administration: DoseAdministration::Iv,
            },
        }];
        for (index, &time) in times.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: index + 1,
                event: EventKind::Observation { value: 1.0 },
            });
        }
        let subject = compile_events(&records).unwrap().subjects.remove(0);
        let policy = GenericOdeSolverPolicy::default();

        let plan = power_elimination_model(cl, v, 1.0);
        let exact = |t: f64| rate / k * (1.0 - math::exp(-k * t));
        // d/d eta = k d/dk, with k = CL exp(eta) / V.
        let exact_eta = |t: f64| {
            k * (-rate / (k * k) * (1.0 - math::exp(-k * t)) + rate / k * t * math::exp(-k * t))
        };
        let value = crate::simulate_subject(&plan, &subject, &[0.0], policy).unwrap();
        let first =
            crate::simulate_subject_with_sensitivities(&plan, &subject, &[0.0], policy).unwrap();
        let second = crate::simulate_subject_with_second_order_sensitivities(
            &plan,
            &subject,
            &[0.0],
            policy,
        )
        .unwrap();
        let higher = crate::simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            &subject,
            &[0.0],
            crate::GradingPolicy::Dense,
            policy,
        )
        .unwrap();
        for (i, &t) in times.iter().enumerate() {
            let rel = |got: f64, want: f64| (got / want - 1.0).abs();
            assert!(rel(value[i].prediction, exact(t)) < 1e-6, "value at {t}");
            assert!(
                rel(first[i].prediction.prediction, exact(t)) < 1e-6,
                "first at {t}"
            );
            assert!(
                rel(first[i].eta_derivatives[0], exact_eta(t)) < 1e-5,
                "eta at {t}"
            );
            assert!(
                rel(second[i].prediction.prediction, exact(t)) < 1e-6,
                "second at {t}"
            );
            assert!(
                rel(second[i].eta_gradient[0], exact_eta(t)) < 1e-5,
                "second eta at {t}"
            );
            assert!(rel(higher[i].dual.value, exact(t)) < 1e-6, "higher at {t}");
            // The exponent's own derivative is finite: d/d gamma of A^gamma is A ln A.
            assert!(first[i].fixed_log_derivatives.iter().all(|d| d.is_finite()));
        }

        let plan = power_elimination_model(cl, v, 1.5);
        let rodas = GenericOdeSolverPolicy {
            value_only: GenericOdeSolverMethod::Rodas4,
            first_order: GenericOdeSolverMethod::Rodas4,
            second_order: GenericOdeSolverMethod::Rodas4,
            higher_order: GenericOdeSolverMethod::Rodas4,
            ..Default::default()
        };
        let bdf_value = crate::simulate_subject(&plan, &subject, &[0.0], policy).unwrap();
        let rodas_value = crate::simulate_subject(&plan, &subject, &[0.0], rodas).unwrap();
        let rodas_first =
            crate::simulate_subject_with_sensitivities(&plan, &subject, &[0.0], rodas).unwrap();
        let default_second = crate::simulate_subject_with_second_order_sensitivities(
            &plan,
            &subject,
            &[0.0],
            policy,
        )
        .unwrap();
        let rodas_second =
            crate::simulate_subject_with_second_order_sensitivities(&plan, &subject, &[0.0], rodas)
                .unwrap();
        let default_higher = crate::simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            &subject,
            &[0.0],
            crate::GradingPolicy::Dense,
            policy,
        )
        .unwrap();
        let rodas_higher = crate::simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            &subject,
            &[0.0],
            crate::GradingPolicy::Dense,
            rodas,
        )
        .unwrap();
        let bdf_first =
            crate::simulate_subject_with_sensitivities(&plan, &subject, &[0.0], policy).unwrap();
        for i in 0..times.len() {
            let rel = |a: f64, b: f64| (a / b - 1.0).abs();
            assert!(rel(bdf_value[i].prediction, rodas_value[i].prediction) < 1e-5);
            assert!(
                rel(
                    bdf_first[i].eta_derivatives[0],
                    rodas_first[i].eta_derivatives[0]
                ) < 1e-4
            );
            let (want, got) = (&default_second[i], &rodas_second[i]);
            assert!(
                rel(want.prediction.prediction, got.prediction.prediction) < 1e-5,
                "second-order value at {}",
                times[i]
            );
            assert!(
                rel(want.eta_gradient[0], got.eta_gradient[0]) < 1e-4,
                "second-order eta gradient at {}",
                times[i]
            );
            assert!(
                rel(want.eta_hessian[0][0], got.eta_hessian[0][0]) < 1e-3,
                "second-order eta Hessian at {}: {} against {}",
                times[i],
                got.eta_hessian[0][0],
                want.eta_hessian[0][0]
            );
            assert!(
                rel(default_higher[i].dual.value, rodas_higher[i].dual.value) < 1e-5,
                "higher-order value at {}",
                times[i]
            );
        }
    }

    /// Issue #359: where a derivative slot's difference is refused both at the start and just
    /// inside the domain, `rodas4`'s augmented Jacobian is undefined there, and its second-order
    /// solve refuses by name at the first step instead of shrinking it to the minimum. The amount
    /// enters `pow` negated: zero in every direction at the empty start (value 0), negative once
    /// displaced into the amount's domain.
    #[test]
    fn rodas4_refuses_an_augmented_jacobian_undefined_on_both_sides_of_its_start_by_name() {
        let mut model = power_elimination_scientific_model(4.0, 20.0, 1.5);
        let StructuralComponent::GenericOde { derivatives, .. } = &mut model.components[0] else {
            unreachable!()
        };
        let Expression::Negate { arg } = &mut derivatives[0] else {
            unreachable!()
        };
        let Expression::Multiply { args } = arg.as_mut() else {
            unreachable!()
        };
        let Expression::Pow { base, .. } = &mut args[1] else {
            unreachable!()
        };
        **base = Expression::Negate {
            arg: Box::new(std::mem::replace(
                base.as_mut(),
                Expression::Constant { value: 0.0 },
            )),
        };
        let plan = model.compile().unwrap();
        let records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::InfusionStart {
                    rate: 50.0,
                    administration: DoseAdministration::Iv,
                },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 2.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 1.0 },
            },
        ];
        let subject = compile_events(&records).unwrap().subjects.remove(0);
        let rodas = GenericOdeSolverPolicy {
            second_order: GenericOdeSolverMethod::Rodas4,
            ..Default::default()
        };
        let error =
            crate::simulate_subject_with_second_order_sensitivities(&plan, &subject, &[0.0], rodas)
                .unwrap_err();
        let MantraError::OdeSolverFailure { kind, message } = &error else {
            panic!("{error}")
        };
        assert_eq!(
            *kind,
            mantra_types::OdeSolverFailureKind::Other,
            "{message}"
        );
        assert!(
            message.contains("augmented Jacobian") && message.contains("t=0"),
            "{message}"
        );
    }

    /// Issue #14: `bdf` crosses the same quiet tail. Once the amount is near its absolute
    /// tolerance, a corrected amount a hair below zero passes the error test; the right-hand side
    /// is NaN there, so no step can start from it, and the next step used to shrink to diffsol's
    /// minimum and fail the solve. The drive loops now reject the step that reached it and restart
    /// before it (`DomainRollback`), at every order, and an observation the rejected step had
    /// written out (0.98 h) is written again from the restart.
    #[test]
    fn a_newton_corrector_crosses_a_quiet_tail_below_its_domain() {
        let (cl, v, dose) = (40.0, 1.0, 1.0e6);
        let plan = sqrt_guarded_elimination_model(cl, v, 2);
        let times = [0.5, 0.98, 2.0];
        let subject = bolus_then_observations(dose, &times);
        let exact = |t: f64| dose * math::exp(-cl / v * t);
        let check = |order: &str, predictions: Vec<f64>| {
            assert_eq!(predictions.len(), times.len(), "{order}");
            assert!(
                (predictions[0] - exact(0.5)).abs() / exact(0.5) < 1e-4,
                "{order}: {predictions:?}"
            );
            // Under the absolute tolerance (1e-10) from 0.98 h.
            for (i, &t) in times.iter().enumerate().skip(1) {
                assert!(
                    (predictions[i] - exact(t)).abs() < 1e-10,
                    "{order} at {t}: {predictions:?}"
                );
            }
        };
        let bdf = GenericOdeSolverPolicy {
            second_order: GenericOdeSolverMethod::Bdf,
            ..Default::default()
        };
        let ((value, first, second, higher), recorder) = telemetry::record(|| {
            (
                crate::simulate_subject(&plan, &subject, &[0.0], bdf),
                crate::simulate_subject_with_sensitivities(&plan, &subject, &[0.0], bdf),
                crate::simulate_subject_with_second_order_sensitivities(
                    &plan,
                    &subject,
                    &[0.0],
                    bdf,
                ),
                crate::simulate_subject_with_joint_higher_order_sensitivities(
                    &plan,
                    &subject,
                    &[0.0],
                    crate::GradingPolicy::Dense,
                    bdf,
                ),
            )
        });
        check(
            "value",
            value.unwrap().iter().map(|p| p.prediction).collect(),
        );
        check(
            "first",
            first
                .unwrap()
                .iter()
                .map(|p| p.prediction.prediction)
                .collect(),
        );
        check(
            "second",
            second
                .unwrap()
                .iter()
                .map(|p| p.prediction.prediction)
                .collect(),
        );
        check(
            "higher",
            higher.unwrap().iter().map(|p| p.dual.value).collect(),
        );
        let snapshot = recorder.snapshot();
        for row in &snapshot.by_order {
            assert_eq!(row.failed_solves, 0, "{row:?}");
        }
        let rolled_back: Vec<_> = snapshot
            .by_order
            .iter()
            .map(|row| (row.order.clone(), row.domain_rollbacks))
            .collect();
        assert!(snapshot.by_order[0].domain_rollbacks > 0, "{rolled_back:?}");
        eprintln!("rollbacks by order: {rolled_back:?}");
    }

    /// Issue #14: the rollback on the derivative paths. The first-order solve carries forward
    /// sensitivities through each restart (their rates rebuilt as `J s + f_p`), and the
    /// higher-order solve restarts its whole jet; both land on `A0 exp(-k t)` and on its exact
    /// eta-derivative `-k t A`. Further out the second-order solve crosses the same tail: until
    /// issue #356 its jet of `sqrt` overflowed by about `1e-230` of an amount (`x^-3/2` formed at
    /// the amount) and the solve stopped at its minimum step size; the jet is now taken in the
    /// amount's binary units and the solve lands on the trajectory and its first two
    /// eta-derivatives, `-k t A` and `(k t)^2 A - k t A`.
    #[test]
    fn the_derivative_paths_cross_a_quiet_tail_below_their_domain() {
        let (v, dose) = (1.0, 1.0e3);
        let rollbacks = |recorder: &telemetry::Recorder, order: usize| {
            recorder.snapshot().by_order[order].domain_rollbacks
        };

        let cl = 80.0;
        let plan = sqrt_guarded_elimination_model(cl, v, 2);
        let times = [0.05, 8.0];
        let subject = bolus_then_observations(dose, &times);
        let k = cl / v;
        let exact = |t: f64| dose * math::exp(-k * t);
        let ((first, second), recorder) = telemetry::record(|| {
            (
                crate::simulate_subject_with_sensitivities(
                    &plan,
                    &subject,
                    &[0.0],
                    GenericOdeSolverPolicy::default(),
                ),
                crate::simulate_subject_with_second_order_sensitivities(
                    &plan,
                    &subject,
                    &[0.0],
                    GenericOdeSolverPolicy {
                        second_order: GenericOdeSolverMethod::Bdf,
                        ..Default::default()
                    },
                ),
            )
        });
        let first = first.unwrap();
        assert!(
            rollbacks(&recorder, 1) > 0,
            "the first-order drive never rolled back"
        );
        let early = &first[0];
        assert!((early.prediction.prediction / exact(0.05) - 1.0).abs() < 1e-6);
        let gradient = -k * 0.05 * exact(0.05);
        assert!(
            (early.eta_derivatives[0] / gradient - 1.0).abs() < 1e-6,
            "{early:?}"
        );
        let at_end = &first[1];
        assert!(
            (at_end.prediction.prediction - exact(8.0)).abs() < 1e-10,
            "{at_end:?}"
        );
        assert!(at_end.eta_derivatives[0].abs() < 1e-8, "{at_end:?}");
        let second = second.unwrap();
        let early = &second[0];
        let (kt, amount) = (k * 0.05, exact(0.05));
        assert!((early.prediction.prediction / amount - 1.0).abs() < 1e-6);
        assert!((early.eta_gradient[0] / (-kt * amount) - 1.0).abs() < 1e-6);
        let curvature = (kt * kt - kt) * amount;
        assert!(
            (early.eta_hessian[0][0] / curvature - 1.0).abs() < 1e-5,
            "{early:?}"
        );
        let at_end = &second[1];
        assert!((at_end.prediction.prediction - exact(8.0)).abs() < 1e-10);
        assert!(at_end.eta_gradient[0].abs() < 1e-8, "{at_end:?}");
        assert!(at_end.eta_hessian[0][0].abs() < 1e-8, "{at_end:?}");

        let cl = 20.0;
        let plan = sqrt_guarded_elimination_model(cl, v, 2);
        let times = [0.5, 3.0];
        let subject = bolus_then_observations(dose, &times);
        let k = cl / v;
        let exact = |t: f64| dose * math::exp(-k * t);
        let mut policy = GenericOdeSolverPolicy::default();
        policy.tolerances.atol = 1e-6;
        let (higher, recorder) = telemetry::record(|| {
            crate::simulate_subject_with_joint_higher_order_sensitivities(
                &plan,
                &subject,
                &[0.0],
                crate::GradingPolicy::Dense,
                policy,
            )
        });
        let higher = higher.unwrap();
        assert!(
            rollbacks(&recorder, 3) > 0,
            "the higher-order drive never rolled back"
        );
        // Within a hundred absolute tolerances (1e-6).
        for (i, &t) in times.iter().enumerate() {
            let value = higher[i].dual.value;
            assert!((value - exact(t)).abs() < 1e-4, "{value} at {t}");
        }
    }

    /// diffsol reports its stop time reached once the solver is within rounding of it
    /// (`100 eps (|t| + |h|)`), and an explicit step shortened to land there can stop an ulp short.
    /// A target at the stop time is then read from the step the solver stopped on: interpolating
    /// at it asked diffsol for a time past the step (which it refuses, wording the refusal as a
    /// state modified without a step), and the sensitivity run left its last column unwritten.
    /// Found under issue #212, where the sparse weight/paracetamol design failed 97 fits in 100.
    #[test]
    fn a_target_at_a_stop_time_reached_short_by_rounding_is_read_from_the_last_step() {
        let problem = OdeBuilder::<M>::new()
            .rtol(1e-4)
            .atol(vec![1e-8])
            .p(vec![0.003])
            .rhs_sens_implicit(
                |x: &V, p: &V, _t: f64, y: &mut V| y[0] = -p[0] * x[0],
                |_x: &V, p: &V, _t: f64, v: &V, y: &mut V| y[0] = -p[0] * v[0],
                |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| y[0] = -x[0] * v[0],
            )
            .sens_rtol(1e-4)
            .sens_atol(vec![1e-8])
            .init_sens(
                |_p: &V, _t: f64, y: &mut V| y[0] = 2.0,
                |_p: &V, _t: f64, _v: &V, y: &mut V| y[0] = 0.0,
                1,
            )
            .build()
            .unwrap();
        // Where a solver's last step stops short of `stop`.
        fn stops_short<'a, Eqn, S>(mut solver: S, stop: f64) -> bool
        where
            Eqn: diffsol::OdeEquations<T = f64> + 'a,
            S: OdeSolverMethod<'a, Eqn>,
        {
            solver.set_stop_time(stop).unwrap();
            while !matches!(
                solver.step().unwrap(),
                diffsol::OdeSolverStopReason::TstopReached
            ) {}
            solver.state().t != stop
        }
        // A stop inside the first step makes that step the shortened one, and long against the
        // stop time: `0 + h (stop / h)` can round away from `stop`.
        let first_step = problem.tsit45().unwrap().state().h;
        let grid = (1..4000).map(move |k| first_step * k as f64 / 4000.0);
        let stop = grid
            .clone()
            .find(|&stop| stops_short(problem.tsit45().unwrap(), stop))
            .expect("no stop time in the grid is reached short");
        let sensitivity_stop = grid
            .clone()
            .find(|&stop| stops_short(problem.tsit45_sens().unwrap(), stop))
            .expect("no stop time in the grid is reached short with sensitivities");
        let exact = |t: f64| 2.0 * math::exp(-0.003 * t);

        let values = drive_generic_ode_run(
            &mut problem.tsit45().unwrap(),
            GENERIC_ODE_STEP_BUDGET,
            &[stop],
            0.0,
            stop,
            |y: &V, _t: f64| y[0],
        )
        .unwrap();
        assert!((values[0] / exact(stop) - 1.0).abs() < 1e-5, "{values:?}");

        let (y, s) = drive_generic_ode_sensitivity_run(
            &mut problem.tsit45_sens().unwrap(),
            GENERIC_ODE_STEP_BUDGET,
            &[sensitivity_stop],
            false,
        )
        .unwrap();
        let t = sensitivity_stop;
        assert!(
            (y.get_index(0, 0) / exact(t) - 1.0).abs() < 1e-5,
            "{}",
            y.get_index(0, 0)
        );
        let sensitivity = s[0].get_index(0, 0);
        assert!(
            (sensitivity / (-t * exact(t)) - 1.0).abs() < 1e-5,
            "{sensitivity}"
        );

        // BDF stops short too, and the same loops read its targets.
        let first_step = problem.bdf::<LS>().unwrap().state().h;
        let grid = (1..4000).map(move |k| first_step * k as f64 / 4000.0);
        let stop = grid
            .clone()
            .find(|&stop| stops_short(problem.bdf::<LS>().unwrap(), stop))
            .expect("no stop time in the grid is reached short by bdf");
        let values = drive_generic_ode_run(
            &mut problem.bdf::<LS>().unwrap(),
            GENERIC_ODE_STEP_BUDGET,
            &[stop],
            0.0,
            stop,
            |y: &V, _t: f64| y[0],
        )
        .unwrap();
        assert!((values[0] / exact(stop) - 1.0).abs() < 1e-5, "{values:?}");
        let sensitivity_stop = grid
            .clone()
            .find(|&stop| stops_short(problem.bdf_sens::<LS>().unwrap(), stop))
            .expect("no stop time in the grid is reached short by bdf with sensitivities");
        let (y, s) = drive_generic_ode_sensitivity_run(
            &mut problem.bdf_sens::<LS>().unwrap(),
            GENERIC_ODE_STEP_BUDGET,
            &[sensitivity_stop],
            false,
        )
        .unwrap();
        let t = sensitivity_stop;
        assert!((y.get_index(0, 0) / exact(t) - 1.0).abs() < 1e-5);
        let sensitivity = s[0].get_index(0, 0);
        assert!(
            (sensitivity / (-t * exact(t)) - 1.0).abs() < 1e-5,
            "{sensitivity}"
        );
    }

    /// The checkpointed adjoint's forward pass at a stop time BDF reaches a rounding short of
    /// (issue #129; found after issue #212's fix of the forward loops): diffsol's own
    /// `solve_dense_with_checkpointing` panics there, as no target may be left at the stop, and
    /// its backward pass applies a time's seed only at or before the end of the forward solve, so
    /// given the stop time itself it drops the seed and returns a zero gradient. The forward pass
    /// reads the target where the solver stopped and the backward pass is given that time; the
    /// gradient of `y(T)` for `y' = -p y` is then `-T y(T)`. A stop BDF reaches short lies in its
    /// first step, a solve too short for diffsol's own constructor of the backward pass
    /// (`bdf_adjoint_solver`), which the test holds too.
    #[test]
    fn the_checkpointed_forward_pass_reads_a_stop_reached_short_by_rounding() {
        let problem = OdeBuilder::<M>::new()
            .rtol(1e-10)
            .atol(vec![1e-12])
            .p(vec![0.003])
            .sens_rtol(1e-10)
            .sens_atol(vec![1e-12])
            .rhs_adjoint_implicit(
                |x: &V, p: &V, _t: f64, y: &mut V| y[0] = -p[0] * x[0],
                |_x: &V, p: &V, _t: f64, v: &V, y: &mut V| y[0] = -p[0] * v[0],
                |_x: &V, p: &V, _t: f64, v: &V, y: &mut V| y[0] = p[0] * v[0],
                |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| y[0] = x[0] * v[0],
            )
            .init_adjoint(
                |_p: &V, _t: f64, y: &mut V| y[0] = 2.0,
                |_p: &V, _t: f64, _v: &V, y: &mut V| y[0] = 0.0,
                1,
            )
            .out_adjoint_implicit(
                |x: &V, _p: &V, _t: f64, y: &mut V| y[0] = x[0],
                |_x: &V, _p: &V, _t: f64, v: &V, y: &mut V| y[0] = v[0],
                |_x: &V, _p: &V, _t: f64, v: &V, y: &mut V| y[0] = -v[0],
                |_x: &V, _p: &V, _t: f64, _v: &V, y: &mut V| y[0] = 0.0,
                1,
            )
            .build()
            .unwrap();
        let reached = |stop: f64| {
            let mut solver = problem.bdf::<LS>().unwrap();
            solver.set_stop_time(stop).unwrap();
            while !matches!(
                solver.step().unwrap(),
                diffsol::OdeSolverStopReason::TstopReached
            ) {}
            solver.state().t
        };
        let first_step = problem.bdf::<LS>().unwrap().state().h;
        let stop = (1..4000)
            .map(|k| first_step * k as f64 / 4000.0)
            .find(|&stop| reached(stop) < stop)
            .expect("no stop time in the grid is reached short by bdf");
        let exact = 2.0 * math::exp(-0.003 * stop);

        // diffsol's own loop refuses the stop by panicking.
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = problem
                .bdf::<LS>()
                .unwrap()
                .solve_dense_with_checkpointing(&[stop], None);
        }));
        assert!(refused.is_err());

        let gradient = |backward_time: Option<f64>| {
            let mut solver = problem.bdf::<LS>().unwrap();
            let (checkpointer, columns, reached) =
                drive_checkpointed_forward_run(&mut solver, GENERIC_ODE_STEP_BUDGET, &[stop])
                    .unwrap();
            assert!(reached < stop);
            assert!((columns[0][0] / exact - 1.0).abs() < 1e-5, "{columns:?}");
            let mut dgdu = problem.context().dense_mat_zeros::<V>(1, 1);
            dgdu.set_index(0, 0, 1.0);
            let (state, _) = bdf_adjoint_solver(&problem, checkpointer, solver, 1)
                .unwrap()
                .solve_adjoint_backwards_pass(&[backward_time.unwrap_or(reached)], &[&dgdu])
                .unwrap();
            state.into_common().sg[0][0]
        };
        // diffsol's own constructor of the backward pass panics on so short a solve: its
        // step-size estimate reads the forward solution before its start.
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut solver = problem.bdf::<LS>().unwrap();
            let (checkpointer, _, _) =
                drive_checkpointed_forward_run(&mut solver, GENERIC_ODE_STEP_BUDGET, &[stop])
                    .unwrap();
            let _ = problem.bdf_solver_adjoint::<LS, _>(checkpointer, Some(solver), Some(1));
        }));
        assert!(refused.is_err());
        let truth = -stop * exact;
        let read = gradient(None);
        // diffsol's backward pass at the adjoint's tolerances (`1e-10`, `1e-12`) carries an
        // absolute error near `4e-8` in this gradient on every horizon from `1e-3` to `10`.
        assert!((read - truth).abs() < 1e-7, "{read} vs {truth}");
        // Given the stop time itself, the backward pass drops the seed.
        let dropped = gradient(Some(stop));
        assert!(
            (dropped - truth).abs() > 0.5 * truth.abs(),
            "{dropped} vs {truth}"
        );
    }

    /// Issue #420: a target inside the step before one diffsol shortens to land on its stop time is
    /// read before BDF rescales its history to the shortened step ([`StopTime`]). Read after, the
    /// interpolant takes the history rescaled by `(remainder / h)^k` back up by its inverse: with
    /// the stop a hundred-thousandth of a step past an accepted one, at BDF's high orders, the
    /// read lost every digit. Each drive that reads targets is held to the solution at its
    /// tolerances, and to the steps diffsol takes with its stop time armed throughout.
    #[test]
    fn a_target_in_the_step_before_a_shortened_last_step_keeps_its_digits() {
        let problem = OdeBuilder::<M>::new()
            .rtol(1e-8)
            .atol(vec![1e-10])
            .p(vec![0.003])
            .rhs_sens_implicit(
                |x: &V, p: &V, _t: f64, y: &mut V| y[0] = -p[0] * x[0],
                |_x: &V, p: &V, _t: f64, v: &V, y: &mut V| y[0] = -p[0] * v[0],
                |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| y[0] = -x[0] * v[0],
            )
            .sens_rtol(1e-8)
            .sens_atol(vec![1e-10])
            .init_sens(
                |_p: &V, _t: f64, y: &mut V| y[0] = 2.0,
                |_p: &V, _t: f64, _v: &V, y: &mut V| y[0] = 0.0,
                1,
            )
            .build()
            .unwrap();
        let adjoint = OdeBuilder::<M>::new()
            .rtol(1e-8)
            .atol(vec![1e-10])
            .p(vec![0.003])
            .rhs_adjoint_implicit(
                |x: &V, p: &V, _t: f64, y: &mut V| y[0] = -p[0] * x[0],
                |_x: &V, p: &V, _t: f64, v: &V, y: &mut V| y[0] = -p[0] * v[0],
                |_x: &V, p: &V, _t: f64, v: &V, y: &mut V| y[0] = p[0] * v[0],
                |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| y[0] = x[0] * v[0],
            )
            .init_adjoint(
                |_p: &V, _t: f64, y: &mut V| y[0] = 2.0,
                |_p: &V, _t: f64, _v: &V, y: &mut V| y[0] = 0.0,
                1,
            )
            .build()
            .unwrap();
        let exact = |t: f64| 2.0 * math::exp(-0.003 * t);
        // A solver's accepted steps with no stop time, to its first long one at order five, BDF's
        // highest:
        // the steps, the midpoint of that step and a stop a hundred-thousandth of it past its end.
        fn long_step<'a, Eqn, S>(mut free: S) -> (Vec<f64>, f64, f64)
        where
            Eqn: diffsol::OdeEquations<T = f64> + 'a,
            S: OdeSolverMethod<'a, Eqn>,
        {
            let mut steps = vec![free.state().t];
            loop {
                free.step().unwrap();
                let (left, right) = (*steps.last().unwrap(), free.state().t);
                steps.push(right);
                if free.order() == 5 && right - left > 0.5 {
                    return (steps, 0.5 * (left + right), right + 1e-5 * (right - left));
                }
                assert!(right < 200.0, "BDF never took a long step at order five");
            }
        }

        let (steps, target, stop) = long_step(problem.bdf::<LS>().unwrap());
        let values = drive_generic_ode_run(
            &mut problem.bdf::<LS>().unwrap(),
            GENERIC_ODE_STEP_BUDGET,
            &[target, stop],
            0.0,
            stop,
            |y: &V, _t: f64| y[0],
        )
        .unwrap();
        for (value, t) in values.iter().zip([target, stop]) {
            assert!((value / exact(t) - 1.0).abs() < 1e-6, "{value} at {t}");
        }

        // The steps are diffsol's own with the stop time armed from the start.
        let mut armed = problem.bdf::<LS>().unwrap();
        armed.set_stop_time(stop).unwrap();
        let mut armed_steps = vec![armed.state().t];
        while !matches!(
            armed.step().unwrap(),
            diffsol::OdeSolverStopReason::TstopReached
        ) {
            armed_steps.push(armed.state().t);
        }
        armed_steps.push(armed.state().t);
        let mut drive = problem.bdf::<LS>().unwrap();
        let mut drive_steps = vec![drive.state().t];
        drive_generic_ode_run_watched(
            &mut drive,
            GENERIC_ODE_STEP_BUDGET,
            &[stop],
            0.0,
            stop,
            |y: &V, _t: f64| y[0],
            |solver: &_| drive_steps.push(solver.state().t),
            None,
        )
        .unwrap();
        drive_steps.push(drive.state().t);
        assert_eq!(drive_steps, armed_steps);
        assert_eq!(&armed_steps[..steps.len()], &steps[..]);

        let (_, target, stop) = long_step(problem.bdf_sens::<LS>().unwrap());
        let (y, s) = drive_generic_ode_sensitivity_run(
            &mut problem.bdf_sens::<LS>().unwrap(),
            GENERIC_ODE_STEP_BUDGET,
            &[target, stop],
            false,
        )
        .unwrap();
        for (col, t) in [target, stop].into_iter().enumerate() {
            let value = y.get_index(0, col);
            assert!((value / exact(t) - 1.0).abs() < 1e-6, "{value} at {t}");
            let sensitivity = s[0].get_index(0, col);
            assert!(
                (sensitivity / (-t * exact(t)) - 1.0).abs() < 1e-5,
                "{sensitivity} at {t}"
            );
        }

        let (_, target, stop) = long_step(adjoint.bdf::<LS>().unwrap());
        let mut solver = adjoint.bdf::<LS>().unwrap();
        let (_, columns, reached) =
            drive_checkpointed_forward_run(&mut solver, GENERIC_ODE_STEP_BUDGET, &[target, stop])
                .unwrap();
        assert_eq!(reached, stop);
        for (column, t) in columns.iter().zip([target, stop]) {
            assert!(
                (column[0] / exact(t) - 1.0).abs() < 1e-6,
                "{column:?} at {t}"
            );
        }
    }

    /// Issue #14: a restart rebuilds the sensitivity rates `J s + f_p` exactly as diffsol builds
    /// them when it starts a solve, and a drive restarted from its own start solves the problem
    /// (`y = y0 / (1 + p y0 t)`) as a fresh one does, to the tolerance: not bit for bit, as the
    /// restart enters BDF's first-order start afresh.
    #[test]
    fn a_restart_rebuilds_the_sensitivity_rates_diffsol_starts_from() {
        let problem = OdeBuilder::<M>::new()
            .rtol(1e-8)
            .atol(vec![1e-10])
            .p(vec![2.0])
            .rhs_sens_implicit(
                |x: &V, p: &V, _t: f64, y: &mut V| y[0] = -p[0] * x[0] * x[0],
                |x: &V, p: &V, _t: f64, v: &V, y: &mut V| y[0] = -2.0 * p[0] * x[0] * v[0],
                |x: &V, _p: &V, _t: f64, v: &V, y: &mut V| y[0] = -x[0] * x[0] * v[0],
            )
            .sens_rtol(1e-8)
            .sens_atol(vec![1e-10])
            .init_sens(
                |_p: &V, _t: f64, y: &mut V| y[0] = 3.0,
                |_p: &V, _t: f64, _v: &V, y: &mut V| y[0] = 0.0,
                1,
            )
            .build()
            .unwrap();
        let times = [0.25, 1.0, 4.0];
        let (fresh_y, fresh_s) = drive_generic_ode_sensitivity_run(
            &mut problem.bdf_sens::<LS>().unwrap(),
            GENERIC_ODE_STEP_BUDGET,
            &times,
            false,
        )
        .unwrap();

        let mut solver = problem.bdf_sens::<LS>().unwrap();
        let built = solver.state().ds[0].clone();
        let rollback = DomainRollback::start(&solver, true).unwrap();
        rollback.restart_with_sensitivities(&mut solver, rollback.start_step);
        assert_eq!(solver.state().ds[0][0], built[0]);
        assert!(built[0] != 0.0);
        let (y, s) =
            drive_generic_ode_sensitivity_run(&mut solver, GENERIC_ODE_STEP_BUDGET, &times, false)
                .unwrap();
        let (y0, p) = (3.0, 2.0);
        for (col, &t) in times.iter().enumerate() {
            let exact = y0 / (1.0 + p * y0 * t);
            let exact_sensitivity = -y0 * y0 * t / (1.0 + p * y0 * t).powi(2);
            for (y, s) in [(&y, &s), (&fresh_y, &fresh_s)] {
                assert!((y.get_index(0, col) / exact - 1.0).abs() < 1e-6, "t {t}");
                let sensitivity = s[0].get_index(0, col);
                assert!(
                    (sensitivity / exact_sensitivity - 1.0).abs() < 1e-6,
                    "t {t}"
                );
            }
        }
    }

    /// Issue #93: a one-compartment `generic_ode` model dosed via `GenericOdeDosing::Transit`
    /// (`dCentral/dt = R_in(t) - (CL_i/V_i) * Central`), physically identical to
    /// `transit_absorption_linear` with zero peripherals — used to cross-validate the transit
    /// forcing term against that closed-form kernel's own independently-validated math
    /// (`validation/transit_absorption/README.md`), not just against finite differences.
    fn one_compartment_generic_ode_transit_model(
        cl: f64,
        v: f64,
        ktr: f64,
        n: f64,
    ) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M_transit".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("KTR".into()),
                    value: ktr,
                    unit: Unit::new("1/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("N".into()),
                    value: n,
                    unit: Unit::new("1").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 5.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
                IndividualParameter {
                    id: SemanticId("KTR_i".into()),
                    unit: Unit::new("1/h").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("KTR".into()),
                    },
                },
                IndividualParameter {
                    id: SemanticId("N_i".into()),
                    unit: Unit::new("1").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("N".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                state_units: Default::default(),
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Divide {
                                numerator: Box::new(Expression::Individual {
                                    id: SemanticId("CL_i".into()),
                                }),
                                denominator: Box::new(Expression::Individual {
                                    id: SemanticId("V_i".into()),
                                }),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }],
                dosing: GenericOdeDosing::Transit {
                    target_compartment: SemanticId("Central".into()),
                    rate: SemanticId("KTR_i".into()),
                    n: TransitShape::Parameter(SemanticId("N_i".into())),
                    bioavailability: None,
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    /// The `transit_absorption_linear` sibling of `one_compartment_generic_ode_transit_model`
    /// (issue #93): identical `CL`/`V`/`KTR`/`N`/`ETA_CL` parameters and structure, differing
    /// only in `kind` — used to cross-validate the `generic_ode` transit forcing term against
    /// this independently-validated closed-form kernel.
    fn one_compartment_transit_absorption_linear_model(
        cl: f64,
        v: f64,
        ktr: f64,
        n: f64,
    ) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M_transit_absorption_linear".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("KTR".into()),
                    value: ktr,
                    unit: Unit::new("1/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("N".into()),
                    value: n,
                    unit: Unit::new("1").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 5.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
                IndividualParameter {
                    id: SemanticId("KTR_i".into()),
                    unit: Unit::new("1/h").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("KTR".into()),
                    },
                },
                IndividualParameter {
                    id: SemanticId("N_i".into()),
                    unit: Unit::new("1").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("N".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::TransitAbsorptionLinear {
                routes: None,
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                central_clearance: SemanticId("CL_i".into()),
                central_volume: SemanticId("V_i".into()),
                peripherals: Vec::new(),
                absorption: mantra_model::AbsorptionModel::Transit {
                    rate: SemanticId("KTR_i".into()),
                    n: TransitShape::Parameter(SemanticId("N_i".into())),
                    bioavailability: None,
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    /// A multi-dose extravascular subject for the transit cross-validation tests (issue #93):
    /// `doses` as `(nominal_time, amount)` pairs, plus observation records at `times`.
    fn transit_multi_dose_subject(
        doses: &[(f64, f64)],
        times: &[f64],
    ) -> mantra_data::SubjectEvents {
        let mut records = Vec::new();
        for (index, &(time, amount)) in doses.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: index,
                event: EventKind::ExtravascularDose { amount },
            });
        }
        for (index, &time) in times.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: doses.len() + index,
                event: EventKind::Observation { value: 0.0 },
            });
        }
        compile_events(&records).unwrap().subjects.remove(0)
    }

    /// Issue #93: a `generic_ode` component dosed via `GenericOdeDosing::Transit` reproduces
    /// `transit_absorption_linear`'s own independently-validated closed-form prediction (value
    /// *and* first-order sensitivity) for the physically identical one-compartment system —
    /// `generic_ode`'s endpoint reads the raw compartment *amount*, `transit_absorption_linear`'s
    /// reads *concentration*, so amounts are compared (transit_absorption_linear's prediction
    /// times `V`). Multiple doses (including two close enough to overlap in absorption) exercise
    /// the dose-history summation, not just a single-dose sanity check. Fails under: a missing
    /// `1/Gamma(N)` normalization, a stray `N` vs `N-1` power, a wrong pruning cutoff dropping a
    /// still-active dose, or a dropped chain-rule term in the `sens` closure's forcing
    /// contribution (any of which would move the value or a `fixed_log`/`eta` derivative outside
    /// solver tolerance while the sibling kernel's own independently-validated math stays put).
    #[test]
    fn generic_ode_transit_dosing_matches_transit_absorption_linear() {
        let cl = 4.0;
        let v = 20.0;
        let ktr = 1.2;
        let n = 2.5;
        let doses = [(0.0, 100.0), (8.0, 100.0), (24.0, 100.0)];
        let times = [1.0, 3.0, 6.0, 8.5, 12.0, 24.5, 30.0, 48.0];
        let subject = transit_multi_dose_subject(&doses, &times);
        let eta = vec![0.1];

        let generic_ode_plan = one_compartment_generic_ode_transit_model(cl, v, ktr, n);
        let tal_plan = one_compartment_transit_absorption_linear_model(cl, v, ktr, n);

        // Value-only path.
        let ode_values = simulate_subject(
            &generic_ode_plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let tal_values =
            simulate_subject(&tal_plan, &subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
        assert_eq!(ode_values.len(), times.len());
        assert_eq!(tal_values.len(), times.len());
        for ((ode, tal), &t) in ode_values.iter().zip(&tal_values).zip(times.iter()) {
            let ode_amount = ode.prediction;
            let tal_amount = tal.prediction * v;
            let rel = (ode_amount - tal_amount).abs() / tal_amount.abs().max(1e-6);
            assert!(
                rel < 1e-5,
                "value at t={t}: generic_ode amount {ode_amount}, transit_absorption_linear \
amount {tal_amount} (rel {rel})"
            );
        }

        // First-order forward sensitivities: every `fixed_log` coordinate (CL, V, KTR, N,
        // SIGMA_ADD, in that declaration order in both models) and eta_CL, scaled by `v` the same
        // way the value comparison above is.
        let ode_sens = simulate_subject_with_sensitivities(
            &generic_ode_plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let tal_sens = simulate_subject_with_sensitivities(
            &tal_plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        // `transit_absorption_linear`'s endpoint is concentration = amount / V, so its own
        // `d/d(logV)` carries an extra `-amount/V` chain-rule term from that explicit division
        // that `generic_ode`'s raw-amount endpoint never had in the first place; index 1 is `V`
        // in both models' identical parameter declaration order, so it alone needs that term
        // added back before the two can be compared on the same (amount) footing.
        const V_FIXED_LOG_INDEX: usize = 1;
        for ((ode, tal), &t) in ode_sens.iter().zip(&tal_sens).zip(times.iter()) {
            assert_eq!(
                ode.fixed_log_derivatives.len(),
                tal.fixed_log_derivatives.len()
            );
            for (k, (&ode_d, &tal_d)) in ode
                .fixed_log_derivatives
                .iter()
                .zip(&tal.fixed_log_derivatives)
                .enumerate()
            {
                let mut expected = tal_d * v;
                if k == V_FIXED_LOG_INDEX {
                    expected += tal.prediction.prediction * v;
                }
                let rel = (ode_d - expected).abs() / expected.abs().max(1e-6);
                assert!(
                    rel < 1e-4,
                    "d(amount)/d(fixed_log[{k}]) at t={t}: generic_ode {ode_d}, \
transit_absorption_linear (scaled) {expected} (rel {rel})"
                );
            }
            assert_eq!(ode.eta_derivatives.len(), tal.eta_derivatives.len());
            for (k, (&ode_d, &tal_d)) in ode
                .eta_derivatives
                .iter()
                .zip(&tal.eta_derivatives)
                .enumerate()
            {
                let expected = tal_d * v;
                let rel = (ode_d - expected).abs() / expected.abs().max(1e-6);
                assert!(
                    rel < 1e-4,
                    "d(amount)/d(eta[{k}]) at t={t}: generic_ode {ode_d}, \
transit_absorption_linear (scaled) {expected} (rel {rel})"
                );
            }
        }
    }

    /// Issue #93: the second-order forward-over-forward path (`simulate_subject_ode_forward_
    /// second_order`) reproduces `transit_absorption_linear`'s own eta-gradient and eta-Hessian
    /// for the physically identical system. Unlike the first-order cross-check above, `eta_CL` is
    /// a random effect and `V` a fixed parameter with no dependence on it, so the volume
    /// conversion (`amount = concentration * V`) scales every eta-gradient/-Hessian entry by the
    /// same plain `V` factor with no extra chain-rule term — a real simplification, not a gap in
    /// coverage. Fails under: a missing/extra chain-rule term in `evaluate_augmented_second_order_
    /// rhs`'s forcing contribution (added via `pack_second_order`), or a forcing that leaks into
    /// the off-diagonal coupling probes' state-Jacobian (it must not, since it's state-independent).
    #[test]
    fn generic_ode_transit_dosing_second_order_matches_transit_absorption_linear() {
        let cl = 4.0;
        let v = 20.0;
        let ktr = 1.2;
        let n = 2.5;
        let doses = [(0.0, 100.0), (8.0, 100.0)];
        let times = [1.0, 6.0, 8.5, 18.0];
        let subject = transit_multi_dose_subject(&doses, &times);
        let eta = vec![0.1];

        let generic_ode_plan = one_compartment_generic_ode_transit_model(cl, v, ktr, n);
        let tal_plan = one_compartment_transit_absorption_linear_model(cl, v, ktr, n);

        let ode_sens = simulate_subject_with_second_order_sensitivities(
            &generic_ode_plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let tal_sens = simulate_subject_with_second_order_sensitivities(
            &tal_plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(ode_sens.len(), times.len());
        for ((ode, tal), &t) in ode_sens.iter().zip(&tal_sens).zip(times.iter()) {
            let ode_amount = ode.prediction.prediction;
            let tal_amount = tal.prediction.prediction * v;
            let rel = (ode_amount - tal_amount).abs() / tal_amount.abs().max(1e-6);
            assert!(
                rel < 1e-5,
                "value at t={t}: generic_ode amount {ode_amount}, transit_absorption_linear \
amount {tal_amount} (rel {rel})"
            );

            assert_eq!(ode.eta_gradient.len(), tal.eta_gradient.len());
            for (k, (&ode_d, &tal_d)) in ode.eta_gradient.iter().zip(&tal.eta_gradient).enumerate()
            {
                let expected = tal_d * v;
                let rel = (ode_d - expected).abs() / expected.abs().max(1e-6);
                assert!(
                    rel < 1e-4,
                    "d(amount)/d(eta[{k}]) at t={t}: generic_ode {ode_d}, \
transit_absorption_linear (scaled) {expected} (rel {rel})"
                );
            }

            assert_eq!(ode.eta_hessian.len(), tal.eta_hessian.len());
            for (row, (ode_row, tal_row)) in
                ode.eta_hessian.iter().zip(&tal.eta_hessian).enumerate()
            {
                assert_eq!(ode_row.len(), tal_row.len());
                for (col, (&ode_d, &tal_d)) in ode_row.iter().zip(tal_row).enumerate() {
                    let expected = tal_d * v;
                    let rel = (ode_d - expected).abs() / expected.abs().max(1e-6);
                    assert!(
                        rel < 1e-4,
                        "d2(amount)/d(eta[{row}])d(eta[{col}]) at t={t}: generic_ode {ode_d}, \
transit_absorption_linear (scaled) {expected} (rel {rel})"
                    );
                }
            }
        }
    }

    /// `pack`/`unpack` move values by precomputed packed offsets. They must agree with reading each
    /// slot through the dual's own `Index`, including for a dense dual (a literal right-hand side)
    /// whose packed layout is not the scheme's graded one. Fails under: an offset list built with
    /// the wrong grading or in the wrong order, or a `pack` that trusts the scheme's layout for a
    /// dual that carries another.
    #[test]
    fn symmetric_index_pack_unpack_match_indexed_reads_for_graded_and_dense_duals() {
        let dim = 5;
        let hessian = Grading::hessian(2);
        let index = SymmetricIndex::build(dim, 4, hessian, hessian);
        for dual_grading in [hessian, Grading::dense()] {
            let mut dual =
                HigherOrderDual::dimension_zeros_graded(dim, 4, dual_grading, dual_grading);
            let mut next = 0.5;
            let mut fill = || {
                next += 0.37;
                next
            };
            dual.value = fill();
            for i in 0..dim {
                dual.d1[i] = fill();
                for j in i..dim {
                    let v = fill();
                    dual.d2[i][j] = v;
                    dual.d2[j][i] = v;
                }
            }
            for &idx in index.order3.iter() {
                dual.d3[idx] = fill();
            }
            for &idx in index.order4.iter() {
                dual.d4[idx] = fill();
            }
            let packed = index.pack(&dual);
            let mut expected = vec![dual.value];
            expected.extend_from_slice(&dual.d1);
            expected.extend(index.order2.iter().map(|i| dual.d2[i[0]][i[1]]));
            expected.extend(index.order3.iter().map(|&i| dual.d3[i]));
            expected.extend(index.order4.iter().map(|&i| dual.d4[i]));
            assert_eq!(packed, expected, "pack, dual grading {dual_grading:?}");
            let round_trip = index.unpack(&packed);
            for &idx in index.order3.iter() {
                assert_eq!(round_trip.d3[idx], dual.d3[idx]);
            }
            for &idx in index.order4.iter() {
                assert_eq!(round_trip.d4[idx], dual.d4[idx]);
            }
            assert_eq!(index.pack(&round_trip), packed);
        }
    }

    /// A fourth-order scheme under a grading that keeps no fourth-order slot (every index
    /// theta-typed: a plan with no random effect under the Hessian policy; issue #409) unpacks to a fourth-order jet whose `d4` carries that grading. The scheme
    /// once read its order from `order4.is_empty()` and returned order 3 with a dense `d4`, and the
    /// first product with a fourth-order residual dual then planned a dense `d4` over a graded
    /// `d3` and panicked on a dropped slot.
    #[test]
    fn a_fourth_order_scheme_with_every_slot_dropped_stays_fourth_order() {
        let dim = 4;
        let hessian = Grading::hessian(dim);
        let index = SymmetricIndex::build(dim, 4, hessian, hessian);
        assert!(index.order4.is_empty() && index.order3.is_empty());
        let mut dual = HigherOrderDual::dimension_zeros_graded(dim, 4, hessian, hessian);
        dual.value = 1.5;
        dual.d1[2] = 0.25;
        let packed = index.pack(&dual);
        let unpacked = index.unpack(&packed);
        assert_eq!(unpacked.max_order, 4);
        assert_eq!(unpacked.d4.grading(), hessian);
        let mut reused = HigherOrderDual::dimension_zeros_graded(dim, 4, hessian, hessian);
        index.unpack_into(&packed, &mut reused);
        assert_eq!(reused, unpacked);
        // The product the residual variance forms with such a prediction: a fourth-order dual of
        // the same grading. It completes, at order four.
        let sigma = HigherOrderDual::dimension_zeros_graded(dim, 4, hessian, hessian);
        let product = sigma.multiply(&unpacked);
        assert_eq!(product.max_order, 4);
        // A third-order scheme is still third order.
        let third = SymmetricIndex::build(dim, 3, hessian, hessian).unpack(&packed[..1 + dim + 10]);
        assert_eq!(third.max_order, 3);
    }

    /// Issue #93: the higher-order forward-over-forward path (`simulate_subject_ode_forward_
    /// higher_order`, which reuses the *same* `rhs` closure injection point as the second-order
    /// cross-check above, just packed via `SymmetricIndex` instead of `pack_second_order`)
    /// reproduces `transit_absorption_linear`'s value and joint `[fixed_log; eta]` gradient
    /// (`dual.d1`) at fourth-order grading. Fails under: a `rhs_index.pack`/`unpack` mismatch in
    /// the forcing contribution, or the forcing leaking into a Jacobian probe.
    #[test]
    fn generic_ode_transit_dosing_higher_order_matches_transit_absorption_linear() {
        let cl = 4.0;
        let v = 20.0;
        let ktr = 1.2;
        let n = 2.5;
        let doses = [(0.0, 100.0), (8.0, 100.0)];
        let times = [1.0, 6.0, 8.5, 18.0];
        let subject = transit_multi_dose_subject(&doses, &times);
        let eta = vec![0.1];

        let generic_ode_plan = one_compartment_generic_ode_transit_model(cl, v, ktr, n);
        let tal_plan = one_compartment_transit_absorption_linear_model(cl, v, ktr, n);

        let ode_sens = simulate_subject_with_joint_higher_order_sensitivities(
            &generic_ode_plan,
            &subject,
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let tal_sens = simulate_subject_with_joint_higher_order_sensitivities(
            &tal_plan,
            &subject,
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(ode_sens.len(), times.len());
        const V_FIXED_LOG_INDEX: usize = 1;
        for ((ode, tal), &t) in ode_sens.iter().zip(&tal_sens).zip(times.iter()) {
            let ode_amount = ode.dual.value;
            let tal_amount = tal.dual.value * v;
            let rel = (ode_amount - tal_amount).abs() / tal_amount.abs().max(1e-6);
            assert!(
                rel < 1e-5,
                "value at t={t}: generic_ode amount {ode_amount}, transit_absorption_linear \
amount {tal_amount} (rel {rel})"
            );

            assert_eq!(ode.dual.d1.len(), tal.dual.d1.len());
            for (k, (&ode_d, &tal_d)) in ode.dual.d1.iter().zip(&tal.dual.d1).enumerate() {
                let mut expected = tal_d * v;
                if k == V_FIXED_LOG_INDEX {
                    expected += tal.dual.value * v;
                }
                let rel = (ode_d - expected).abs() / expected.abs().max(1e-6);
                assert!(
                    rel < 1e-4,
                    "d(amount)/d(joint[{k}]) at t={t}: generic_ode {ode_d}, \
transit_absorption_linear (scaled) {expected} (rel {rel})"
                );
            }
        }
    }

    /// Issue #93: the checkpointed adjoint (`conditional_nll_adjoint_gradient`, issue #129) on a
    /// transit-dosed `generic_ode` model matches the dense forward gradient
    /// (`conditional_nll_joint_gradient_hessian`) exactly — the same
    /// `directional_derivative_and_checkpointed_adjoint_use_the_same_charts`-style agreement
    /// check `validation/checkpointed_adjoint_spike/` already established for `Direct`-dosed
    /// `generic_ode`, now exercised with real observations (a nonzero NLL and gradient) rather
    /// than the placeholder-observation predictions the value/sensitivity cross-checks above use.
    /// Per this module's design note, `rhs_adjoint` (the state-Jacobian) needed **no** change for
    /// transit dosing (the forcing is state-independent) — this test is the end-to-end proof that
    /// claim is actually true, not just plausible: only `rhs`/`rhs_sens_adjoint` were touched, and
    /// if the forcing had leaked into (or been wrongly omitted from) the adjoint's state-Jacobian,
    /// the two gradients would disagree here. Fails under: a dropped `d(ktr)/d(theta_k)` term in
    /// `rhs_sens_adjoint`'s batched forcing contribution, or a transit dose wrongly treated as a
    /// `y0` jump (it must not be — see `resolve_immediate_bolus`'s sibling doses in the preamble).
    #[test]
    fn generic_ode_transit_dosing_adjoint_matches_dense_gradient() {
        let cl = 4.0;
        let v = 20.0;
        let ktr = 1.2;
        let n = 2.5;
        let doses = [(0.0, 100.0), (8.0, 100.0)];
        let plan = one_compartment_generic_ode_transit_model(cl, v, ktr, n);
        let mut records: Vec<EventRecord> = doses
            .iter()
            .enumerate()
            .map(|(index, &(time, amount))| EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: index,
                event: EventKind::ExtravascularDose { amount },
            })
            .collect();
        for (index, (time, observed)) in [(1.0, 8.0), (6.0, 12.0), (8.5, 15.0), (18.0, 6.0)]
            .into_iter()
            .enumerate()
        {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: doses.len() + index,
                event: EventKind::Observation { value: observed },
            });
        }
        let subject = compile_events(&records).unwrap().subjects.remove(0);
        let eta = vec![0.1];
        let solver = GenericOdeSolverPolicy::default();

        let (_, dense_gradient, _) =
            crate::conditional_nll_joint_gradient_hessian(&plan, &subject, &eta, solver).unwrap();
        let adjoint_gradient =
            crate::conditional_nll_adjoint_gradient(&plan, &subject, &eta, solver).unwrap();
        assert_eq!(dense_gradient.len(), adjoint_gradient.len());
        // Index 2 (`KTR`) and 3 (`N`) get a looser bound: transit forcing's own *derivative* in
        // these two parameters is far more sharply peaked (in time) than the state trajectory it
        // feeds — the state is a smoothed integral of that forcing, so diffsol's forward
        // step-size control (driven by the *state*'s own error estimate, tightened for transit
        // dosing specifically in `simulate_subject_ode_forward_adjoint_chunk`) leaves the
        // checkpointed replay's resolution of these two derivatives coarser than every other
        // coordinate's, which are all fixed to double-precision-noise agreement (~1e-7). This is
        // a genuine, understood accuracy characteristic of reusing the state's checkpoint grid
        // for a sharply-peaked forcing term — not a bug: `d(nll)/d(log ktr)` and `d(nll)/d(log
        // n)`, computed independently via finite differences of `conditional_nll` (itself only
        // the already-cross-validated value-only path — no sensitivities at all), confirm the
        // *dense* gradient is the accurate one at both indices, and the adjoint tracks it to
        // within 1%.
        let sharp_forcing_indices = [2usize, 3];
        for (k, (&dense, &adj)) in dense_gradient.iter().zip(&adjoint_gradient).enumerate() {
            let rel = (adj - dense).abs() / dense.abs().max(1.0);
            let bound = if sharp_forcing_indices.contains(&k) {
                1e-2
            } else {
                1e-5
            };
            assert!(
                rel < bound,
                "gradient[{k}]: adjoint {adj}, dense {dense} (rel {rel}, bound {bound})"
            );
        }

        // Independent ground truth for the two sharp-forcing indices, via finite differences of
        // `conditional_nll` alone (the value-only path, not sensitivities) — confirms *dense* is
        // the trustworthy reference the adjoint bound above is measured against, not just an
        // arbitrarily preferred baseline. The differences are taken at tight tolerances: at the
        // default ones a relative step of 1e-4 moves the solver's own step sequence, and the
        // difference quotient carried that noise, 0.3% to 0.7% depending on which solution BDF
        // reports at the last observation (issue #14), against 1e-6 here.
        let h = 1e-4;
        let mut tight = solver;
        tight.tolerances.rtol = 1e-12;
        tight.tolerances.atol = 1e-14;
        let solver = tight;
        let fd_dnll_dlogktr = {
            let plus = one_compartment_generic_ode_transit_model(cl, v, ktr * (1.0 + h), n);
            let minus = one_compartment_generic_ode_transit_model(cl, v, ktr * (1.0 - h), n);
            let nll_plus = crate::conditional_nll(&plus, &subject, &eta, solver).unwrap();
            let nll_minus = crate::conditional_nll(&minus, &subject, &eta, solver).unwrap();
            (nll_plus - nll_minus) / (2.0 * h)
        };
        let fd_dnll_dlogn = {
            let plus = one_compartment_generic_ode_transit_model(cl, v, ktr, n * (1.0 + h));
            let minus = one_compartment_generic_ode_transit_model(cl, v, ktr, n * (1.0 - h));
            let nll_plus = crate::conditional_nll(&plus, &subject, &eta, solver).unwrap();
            let nll_minus = crate::conditional_nll(&minus, &subject, &eta, solver).unwrap();
            (nll_plus - nll_minus) / (2.0 * h)
        };
        let rel_ktr = (dense_gradient[2] - fd_dnll_dlogktr).abs() / fd_dnll_dlogktr.abs();
        assert!(
            rel_ktr < 1e-4,
            "dense d(nll)/d(log ktr) {} vs finite difference {fd_dnll_dlogktr} (rel {rel_ktr})",
            dense_gradient[2]
        );
        let rel_n = (dense_gradient[3] - fd_dnll_dlogn).abs() / fd_dnll_dlogn.abs();
        assert!(
            rel_n < 1e-4,
            "dense d(nll)/d(log n) {} vs finite difference {fd_dnll_dlogn} (rel {rel_n})",
            dense_gradient[3]
        );
    }

    /// `one_compartment_generic_ode_model`'s sibling with `CL_i = CL * covariate(WT) *
    /// exp(eta_CL)` (issue #60, Stage 2): `WT` is declared series-backed in the returned plan
    /// (`series_backed_covariates = {"WT": "WT_SERIES"}`), so a subject whose `WT_SERIES` changes
    /// mid-timeline exercises `simulate_subject_ode_forward`'s new breakpoint handling through the
    /// real diffsol solver, not just `covariate_series_breakpoint_spike`'s closed-form stand-in.
    fn one_compartment_generic_ode_model_series_covariate(cl: f64, v: f64) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M_series_covariate".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 5.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Divide {
                                numerator: Box::new(Expression::Covariate {
                                    id: SemanticId("WT".into()),
                                }),
                                denominator: Box::new(Expression::Constant { value: 70.0 }),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                state_units: Default::default(),
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Divide {
                                numerator: Box::new(Expression::Individual {
                                    id: SemanticId("CL_i".into()),
                                }),
                                denominator: Box::new(Expression::Individual {
                                    id: SemanticId("V_i".into()),
                                }),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }],
                dosing: GenericOdeDosing::Direct {
                    dose_compartment: SemanticId("Central".into()),
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        let plan = model.compile().unwrap();
        plan.with_series_backed_covariates(&BTreeMap::from([(
            SemanticId("WT".into()),
            mantra_model::SeriesBackedCovariate {
                series: "WT_SERIES".into(),
                imputation: mantra_model::SeriesImputation::StepForward,
            },
        )]))
        .unwrap()
    }

    /// A bolus at `t=0`, `WT_SERIES` declared `wt1` at `t=0` and changing to `wt2` at `t_break`,
    /// and an observation at every entry of `times` (straddling `t_break`).
    fn bolus_with_series_covariate_and_observations(
        dose: f64,
        wt1: f64,
        wt2: f64,
        t_break: f64,
        times: &[f64],
    ) -> SubjectEvents {
        let mut records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: Some(0),
                source_row: 0,
                event: EventKind::BolusDose { amount: dose },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: Some(1),
                source_row: 1,
                event: EventKind::SeriesEvent {
                    series: "WT_SERIES".into(),
                    value: Some(SeriesValue::Number(wt1)),
                    missing: None,
                },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: t_break,
                order: None,
                source_row: 2,
                event: EventKind::SeriesEvent {
                    series: "WT_SERIES".into(),
                    value: Some(SeriesValue::Number(wt2)),
                    missing: None,
                },
            },
        ];
        for (index, &t) in times.iter().enumerate() {
            let wt = if t < t_break { wt1 } else { wt2 };
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: t,
                order: None,
                source_row: index + 3,
                event: EventKind::Observation {
                    // Placeholder DV; the test below reads `prediction`, not `observation`.
                    value: wt,
                },
            });
        }
        // Built directly rather than through `compile_events` (which rejects any record with
        // declared values, `SeriesEvent` included, without a full `EventDeclarations`) — the
        // records above are already in compiled (time, order, source_row) order.
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events: records,
        }
    }

    /// Closed-form piecewise value for `bolus_with_series_covariate_and_observations`'s system:
    /// `dCentral/dt = -(CL*(WT_i/70)/V) * Central`, `WT_i` the covariate value in force at `t`.
    fn series_covariate_closed_form(
        dose: f64,
        cl: f64,
        v: f64,
        wt1: f64,
        wt2: f64,
        t_break: f64,
        t: f64,
    ) -> f64 {
        let k1 = cl * (wt1 / 70.0) / v;
        if t <= t_break {
            return dose * math::exp(-k1 * t);
        }
        let k2 = cl * (wt2 / 70.0) / v;
        let y_break = dose * math::exp(-k1 * t_break);
        y_break * math::exp(-k2 * (t - t_break))
    }

    /// Fails under: the plausible wrong implementation that silently drops the `WT_SERIES` change
    /// (today's pre-Stage-2 behavior — `SeriesEvent` records are dropped before execution) and so
    /// integrates the whole trajectory at `wt1`; also fails under an implementation that jumps the
    /// *state* at the breakpoint instead of leaving it continuous (issue #60, Stage 2).
    #[test]
    fn generic_ode_series_backed_covariate_matches_closed_form_value_and_sensitivity() {
        let cl = 4.0;
        let v = 20.0;
        let dose = 100.0;
        let wt1 = 50.0;
        let wt2 = 100.0;
        let t_break = 1.3;
        let times = [0.5, 1.0, 1.3, 2.0, 4.0, 8.0];
        let plan = one_compartment_generic_ode_model_series_covariate(cl, v);
        let subject = bolus_with_series_covariate_and_observations(dose, wt1, wt2, t_break, &times);
        let eta = vec![0.0];

        // Value-only path. `1e-5`, not this file's usual unbroken-segment `1e-6`: the breakpoint
        // restarts the solver mid-run (a genuinely different, if still tolerance-accurate,
        // integration path than one continuous solve — the same "tolerance agreement, not exact
        // agreement, is the right bar across a different solver path" precedent as
        // `generic_ode_value_only_path_matches_sensitivity_path_value_within_solver_tolerance`).
        let value_only =
            simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
        assert_eq!(value_only.len(), times.len());
        for (prediction, &t) in value_only.iter().zip(times.iter()) {
            let expected = series_covariate_closed_form(dose, cl, v, wt1, wt2, t_break, t);
            let rel = (prediction.prediction - expected).abs() / expected.abs().max(1e-9);
            assert!(
                rel < 1e-5,
                "t={t}: got={}, expected={expected}",
                prediction.prediction
            );
        }

        // First-order (sensitivity) path: value must agree with the same closed form, and the
        // fixed-log(CL) sensitivity must agree with an independent central finite difference
        // across the *entire* perturbed re-simulation (both segments), the same style as
        // `generic_ode_bolus_matches_closed_form_and_finite_difference_sensitivities`.
        let sensitivities = simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(sensitivities.len(), times.len());
        for (sensitivity, &t) in sensitivities.iter().zip(times.iter()) {
            let expected = series_covariate_closed_form(dose, cl, v, wt1, wt2, t_break, t);
            let got = sensitivity.prediction.prediction;
            let rel = (got - expected).abs() / expected.abs().max(1e-9);
            assert!(rel < 1e-5, "t={t}: got={got} expected={expected}");
        }

        let h: f64 = 1e-4;
        let plan_plus = one_compartment_generic_ode_model_series_covariate(cl * math::exp(h), v);
        let plan_minus = one_compartment_generic_ode_model_series_covariate(cl * math::exp(-h), v);
        let predictions_plus = simulate_subject(
            &plan_plus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let predictions_minus = simulate_subject(
            &plan_minus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for ((sensitivity, plus), minus) in sensitivities
            .iter()
            .zip(predictions_plus.iter())
            .zip(predictions_minus.iter())
        {
            let fd = (plus.prediction - minus.prediction) / (2.0 * h);
            let exact = sensitivity.fixed_log_derivatives[0];
            let scale = exact.abs().max(1.0);
            assert!((fd - exact).abs() / scale < 1e-4, "fd={fd} exact={exact}");
        }
    }

    /// `one_compartment_generic_ode_model_series_covariate`'s exact structure, but with `WT` left
    /// **time-invariant** (no `with_series_backed_covariates` call) — the caller resolves it via
    /// `with_covariates` instead, exactly like a subject with a `covariate_value` record would.
    fn one_compartment_generic_ode_model_time_invariant_covariate(
        cl: f64,
        v: f64,
    ) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M_time_invariant_covariate".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 5.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Divide {
                                numerator: Box::new(Expression::Covariate {
                                    id: SemanticId("WT".into()),
                                }),
                                denominator: Box::new(Expression::Constant { value: 70.0 }),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                state_units: Default::default(),
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Divide {
                                numerator: Box::new(Expression::Individual {
                                    id: SemanticId("CL_i".into()),
                                }),
                                denominator: Box::new(Expression::Individual {
                                    id: SemanticId("V_i".into()),
                                }),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }],
                dosing: GenericOdeDosing::Direct {
                    dose_compartment: SemanticId("Central".into()),
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    /// Issue #187, Stage 3's remaining item: a **time-invariant** covariate reaching `generic_ode`
    /// directly through `mantra-engine::ode`'s own seeding (`ExecutableModelPlan::
    /// seed_fixed_and_random`), not via a series breakpoint, must actually solve — checked against
    /// the exact analytical one-compartment IV bolus decay. Fails under the plausible wrong
    /// implementation that builds `fixed`/`random` from declared population parameters alone
    /// (`seed_fixed_and_random`'s shape before this fix): every RHS/Jacobian evaluation then fails
    /// to resolve `WT`, which `ode.rs`'s `rhs`/`jac` closures silently map to `f64::NAN` rather
    /// than propagating (a domain error mid-solve is otherwise expected and handled by diffsol's
    /// own step rejection), so the solver sees a NaN right-hand side from the very first step and
    /// diverges (`NonlinearSolverDiverged`) instead of surfacing a validation error or a wrong
    /// value — a single-instant `ode_tape_forward`/`ode_derivative_forward` check (as in
    /// `mantra-model`'s own `select_on_a_covariate_is_legal_and_correct_inside_generic_ode_
    /// derivatives`) never exercises this path at all, since it calls the tape directly with a
    /// hand-built `fixed_map` rather than going through the real per-subject solver driver.
    #[test]
    fn generic_ode_time_invariant_covariate_actually_solves() {
        let cl = 4.0;
        let v = 20.0;
        let wt = 55.0;
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let plan = one_compartment_generic_ode_model_time_invariant_covariate(cl, v);
        // `simulate_subject` (the real driver under test) calls `bind_subject_covariates`, which
        // resolves a time-invariant covariate from the *subject's own records*
        // (`resolve_subject_covariates`) and REPLACES `resolved_covariates` wholesale
        // (`with_covariates` is not a merge) — so a `CovariateValue` record is required here, not
        // just `plan.with_covariates(...)` called directly on a plan this driver never sees.
        let mut records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: Some(0),
                source_row: 0,
                event: EventKind::BolusDose { amount: dose },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: Some(1),
                source_row: 1,
                event: EventKind::CovariateValue {
                    covariate: "WT".into(),
                    value: Some(SeriesValue::Number(wt)),
                    missing: None,
                },
            },
        ];
        for (index, &t) in times.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: t,
                order: None,
                source_row: index + 2,
                event: EventKind::Observation { value: 0.0 },
            });
        }
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: records,
        };
        let eta = vec![0.0];
        let k = cl * (wt / 70.0) / v;
        let predictions =
            simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
        assert_eq!(predictions.len(), times.len());
        for (prediction, &t) in predictions.iter().zip(times.iter()) {
            let expected = dose * math::exp(-k * t);
            let rel = (prediction.prediction - expected).abs() / expected.abs().max(1e-9);
            assert!(
                rel < 1e-6,
                "t={t}: got={}, expected={expected}",
                prediction.prediction
            );
        }
    }

    /// `one_compartment_generic_ode_model_time_invariant_covariate`'s categorical sibling: the
    /// elimination rate is wrapped in `select` comparing a `categorical_covariate_equals` leaf
    /// against `1.0` (`categorical_condition("SEX", equal_to: "F", ...)` desugared,
    /// `desugar_categorical_selects_outside_individual_parameters` — issue #187, Stage 3's
    /// remaining item) — `then: 1.0`, `otherwise: SEX_MALE_FACTOR`.
    fn one_compartment_generic_ode_model_categorical_covariate(
        cl: f64,
        v: f64,
        sex_male_factor: f64,
    ) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M_categorical_generic_ode".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SEX_MALE_FACTOR".into()),
                    value: sex_male_factor,
                    unit: Unit::new("1").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 5.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                state_units: Default::default(),
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Divide {
                                numerator: Box::new(Expression::Individual {
                                    id: SemanticId("CL_i".into()),
                                }),
                                denominator: Box::new(Expression::Individual {
                                    id: SemanticId("V_i".into()),
                                }),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                            Expression::CategoricalCondition {
                                target: Box::new(CategoricalConditionTarget {
                                    covariate: SemanticId("SEX".into()),
                                    equal_to: Some("F".into()),
                                    not_equal_to: None,
                                }),
                                then: Box::new(Expression::Constant { value: 1.0 }),
                                otherwise: Box::new(Expression::Fixed {
                                    id: SemanticId("SEX_MALE_FACTOR".into()),
                                }),
                            },
                        ],
                    }),
                }],
                dosing: GenericOdeDosing::Direct {
                    dose_compartment: SemanticId("Central".into()),
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    /// Issue #187, Stage 3's remaining item: a `select`/`categorical_covariate_equals`-conditioned
    /// `generic_ode` derivative must actually solve through `crate::evaluate_subject` — the real
    /// `ConditionalModeSearch` entry point (needing joint/second-order sensitivities via
    /// `SecondOrderDual`, not just the single-instant tape/tree-walk value check
    /// `categorical_condition_desugars_and_is_correct_inside_generic_ode_derivatives` in
    /// `mantra-model` already covers). Checked for both branches (`SEX` = "F" and "M") against the
    /// exact analytical one-compartment IV-bolus decay with the matching elimination-rate scale.
    /// Fails under the plausible wrong implementation this caught building issue #187's own
    /// validation evidence: `mantra-engine::ode`'s `GenericOdeDispatch` methods for every
    /// derivative order beyond first (`seed_eta_second_order`, `seed_joint_second_order`, the
    /// theta-directional cross term, and joint higher-order) called their `mantra-model` seeding
    /// function bare, with no `extend_fixed_with_covariates` merge — so `SEX`'s resolved value
    /// never reached `fixed` for any of them, and `evaluate_augmented_second_order_rhs`'s own
    /// `ode_tape_forward` call silently mapped the resulting "unresolved covariate" error to
    /// `SecondOrderDual::constant(f64::NAN, ..)` rather than propagating it, NaN-poisoning the
    /// solver's own Newton iteration into `NonlinearSolverDiverged` instead of surfacing a
    /// validation error or a correct value — a plain `simulate` (value-only, no sensitivities)
    /// never exercised this path at all, which is exactly why it kept passing throughout.
    #[test]
    fn generic_ode_categorical_covariate_actually_solves_through_conditional_mode_search() {
        let cl = 4.0;
        let v = 20.0;
        let sex_male_factor = 1.6;
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let plan = one_compartment_generic_ode_model_categorical_covariate(cl, v, sex_male_factor);
        for (sex, scale) in [("F", 1.0), ("M", sex_male_factor)] {
            let k = cl * scale / v;
            // Observations set to the *exact* analytical value at eta=0 (not a placeholder 0.0):
            // `evaluate_subject` runs a real `ConditionalModeSearch`, which would otherwise shift
            // `eta_hat` away from 0 to best-fit a placeholder observation, defeating the point of
            // checking against the eta=0 analytical curve at all.
            let mut records = vec![
                EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 0.0,
                    order: Some(0),
                    source_row: 0,
                    event: EventKind::BolusDose { amount: dose },
                },
                EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 0.0,
                    order: Some(1),
                    source_row: 1,
                    event: EventKind::CovariateValue {
                        covariate: "SEX".into(),
                        value: Some(SeriesValue::Level(sex.into())),
                        missing: None,
                    },
                },
            ];
            for (index, &t) in times.iter().enumerate() {
                records.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: t,
                    order: None,
                    source_row: index + 2,
                    event: EventKind::Observation {
                        value: dose * math::exp(-k * t),
                    },
                });
            }
            let subject = SubjectEvents {
                subject: SubjectId("s1".into()),
                events: records,
            };
            let policy = RuntimePolicy::default();
            let evaluation = crate::evaluate_subject(&plan, &subject, &policy)
                .unwrap_or_else(|error| panic!("sex={sex}: {error}"));
            assert!(evaluation.converged, "sex={sex}");
            assert!(
                evaluation.eta[0].abs() < 1e-3,
                "sex={sex}: eta_hat={:?} should be ~0 (observations were generated at eta=0)",
                evaluation.eta
            );
            for (prediction, &t) in evaluation.predictions.iter().zip(times.iter()) {
                let expected = dose * math::exp(-k * t);
                let rel = (prediction.prediction - expected).abs() / expected.abs().max(1e-9);
                assert!(
                    rel < 1e-4,
                    "sex={sex} t={t}: got={}, expected={expected}",
                    prediction.prediction
                );
            }
        }
    }

    /// Issue #60, Stage 3: a `Smooth`-imputed series-backed covariate is evaluated as a genuine
    /// continuous function of `generic_ode`'s own integration time inside the right-hand side, not
    /// frozen at its nearest declared point like `StepForward`/`StepBackward` — checked against an
    /// independently hand-written RK4 integrator (a materially different numerical method from
    /// `generic_ode`'s own adaptive-step diffsol `bdf`, per AGENTS.md's production/reference
    /// independence invariant), not the tape/solver under test. Fails under: an implementation
    /// that (wrongly) treats `Smooth` like a per-segment constant — with two declared points 12h
    /// apart and observations checked deep inside that interior gap, a step-frozen implementation
    /// would read a value off by a large, non-noise fraction of the true interpolated one, which
    /// the trailing "materially differs from the step control" assertion below also checks
    /// directly.
    #[test]
    fn generic_ode_smooth_series_covariate_matches_independent_rk4_reference() {
        let cl = 4.0;
        let v = 20.0;
        let dose = 100.0;
        let wt1 = 50.0;
        let wt2 = 100.0;
        let t_break = 12.0;
        let plan = one_compartment_generic_ode_model_series_covariate(cl, v)
            .with_series_backed_covariates(&BTreeMap::from([(
                SemanticId("WT".into()),
                mantra_model::SeriesBackedCovariate {
                    series: "WT_SERIES".into(),
                    imputation: mantra_model::SeriesImputation::Smooth {
                        curve: mantra_model::SmoothCurve::Linear,
                    },
                },
            )]))
            .unwrap();
        let times = [1.0, 3.0, 6.0, 9.0, 11.0];
        let subject = bolus_with_series_covariate_and_observations(dose, wt1, wt2, t_break, &times);
        let eta = vec![0.0];

        let predictions =
            simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
        assert_eq!(predictions.len(), times.len());

        // Independent RK4 reference: dCentral/dt = -(CL*(WT(t)/70)/V) * Central, WT(t)
        // piecewise-linear between (0, wt1) and (t_break, wt2), flat outside — the exact
        // `SeriesInterpolator::value_at` convention, reimplemented independently here.
        let wt_at = |t: f64| -> f64 {
            if t <= 0.0 {
                return wt1;
            }
            if t >= t_break {
                return wt2;
            }
            wt1 + (wt2 - wt1) * t / t_break
        };
        let rhs = |t: f64, y: f64| -> f64 { -(cl * (wt_at(t) / 70.0) / v) * y };
        let rk4_at = |target: f64| -> f64 {
            let n_steps = 200_000usize;
            let h = target / n_steps as f64;
            let mut y = dose;
            let mut t = 0.0;
            for _ in 0..n_steps {
                let k1 = rhs(t, y);
                let k2 = rhs(t + h / 2.0, y + h / 2.0 * k1);
                let k3 = rhs(t + h / 2.0, y + h / 2.0 * k2);
                let k4 = rhs(t + h, y + h * k3);
                y += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                t += h;
            }
            y
        };

        for (prediction, &t) in predictions.iter().zip(times.iter()) {
            let expected = rk4_at(t);
            let rel = (prediction.prediction - expected).abs() / expected.abs().max(1e-9);
            assert!(
                rel < 1e-4,
                "t={t}: got={}, expected={expected}",
                prediction.prediction
            );
        }

        // A step-imputed control at the same declared points must materially differ mid-gap —
        // otherwise the "smooth" evaluation above could have silently degenerated to a step.
        let step_plan = one_compartment_generic_ode_model_series_covariate(cl, v);
        let step_predictions = simulate_subject(
            &step_plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let mid_index = times.iter().position(|&t| t == 6.0).unwrap();
        let smooth_mid = predictions[mid_index].prediction;
        let step_mid = step_predictions[mid_index].prediction;
        assert!(
            (smooth_mid - step_mid).abs() / step_mid.abs() > 0.01,
            "smooth ({smooth_mid}) and step ({step_mid}) predictions should materially differ mid-gap"
        );
    }

    /// `Rodas4Jet`'s jet right-hand side carries no transit input, so a transit-dosed component is
    /// refused by name there. It used to be solved without its input: an objective of 2375 where
    /// `Bdf` gives 433 on this fixture.
    #[test]
    fn rodas4_jet_refuses_a_transit_dosed_component() {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/generic_ode_transit_fixed_n.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/generic_ode_transit_nonlinear.events.json"
        ))
        .unwrap()
        .document;
        let subject = mantra_data::compile_event_document(&document)
            .unwrap()
            .subjects
            .remove(0);
        let policy = GenericOdeSolverPolicy {
            first_order: GenericOdeSolverMethod::Rodas4Jet,
            ..GenericOdeSolverPolicy::default()
        };
        let eta = vec![0.0; plan.eta_ids.len()];
        let refused = crate::simulate_subject_with_sensitivities(&plan, &subject, &eta, policy)
            .unwrap_err()
            .to_string();
        assert!(refused.contains("transit dosing"), "{refused}");
    }

    /// Issue #303: the Rosenbrock steppers integrate on the absolute time axis and read a smooth
    /// covariate there, each stage at its own time with the `h d_i f_t` term. Before, `Rodas4`'s
    /// value-only and second-order closures added the segment start to an already-absolute time
    /// (the covariate read at twice the time after the first record), and its first-order and
    /// `Rodas4Jet`'s right-hand sides read the covariate frozen at its starting value. Each record is
    /// its own segment here (a smooth covariate disables run batching), so every one of those
    /// faults moves the predictions past the tolerance.
    #[test]
    fn rosenbrock_steppers_read_a_smooth_covariate_at_absolute_time() {
        let (cl, v, dose, wt1, wt2, t_break) = (4.0, 20.0, 100.0, 50.0, 100.0, 12.0);
        let plan = one_compartment_generic_ode_model_series_covariate(cl, v)
            .with_series_backed_covariates(&BTreeMap::from([(
                SemanticId("WT".into()),
                mantra_model::SeriesBackedCovariate {
                    series: "WT_SERIES".into(),
                    imputation: mantra_model::SeriesImputation::Smooth {
                        curve: mantra_model::SmoothCurve::Linear,
                    },
                },
            )]))
            .unwrap();
        let times = [1.0, 3.0, 6.0, 9.0, 11.0];
        let subject = bolus_with_series_covariate_and_observations(dose, wt1, wt2, t_break, &times);
        // The closed form of dA/dt = -(CL (WT(t)/70) / V) A with WT linear on [0, 12].
        let expected = |t: f64| {
            let integral = (cl / (70.0 * v)) * (wt1 * t + 0.5 * (wt2 - wt1) * t * t / t_break);
            dose * math::exp(-integral)
        };
        let check = |label: &str, values: Vec<f64>| {
            assert_eq!(values.len(), times.len(), "{label}");
            for (value, &t) in values.iter().zip(&times) {
                let rel = (value - expected(t)).abs() / expected(t);
                assert!(rel < 1e-5, "{label} t={t}: {value} against {}", expected(t));
            }
        };
        let with = |method| GenericOdeSolverPolicy {
            value_only: method,
            first_order: method,
            second_order: method,
            ..GenericOdeSolverPolicy::default()
        };
        let rodas4 = with(GenericOdeSolverMethod::Rodas4);
        let jet = with(GenericOdeSolverMethod::Rodas4Jet);
        check(
            "rodas4 value",
            simulate_subject(&plan, &subject, &[0.0], rodas4)
                .unwrap()
                .iter()
                .map(|p| p.prediction)
                .collect(),
        );
        for (label, policy) in [("rodas4 first", rodas4), ("rodas4_jet first", jet)] {
            check(
                label,
                crate::simulate_subject_with_sensitivities(&plan, &subject, &[0.0], policy)
                    .unwrap()
                    .iter()
                    .map(|p| p.prediction.prediction)
                    .collect(),
            );
        }
        for (label, policy) in [("rodas4 second", rodas4), ("rodas4_jet second", jet)] {
            check(
                label,
                crate::simulate_subject_with_second_order_sensitivities(
                    &plan,
                    &subject,
                    &[0.0],
                    policy,
                )
                .unwrap()
                .iter()
                .map(|p| p.prediction.prediction)
                .collect(),
            );
        }
    }

    /// Issue #217: the first-order (`simulate_subject_with_sensitivities`) sibling of
    /// `generic_ode_smooth_series_covariate_matches_independent_rk4_reference` — the path
    /// `mantra fit --eta-optimizer fisher-scoring` and `mantra-information`'s own expected-
    /// information closures use, and the one `mantra diagnostics`'s CWRES/IWRES computation goes
    /// through. Never covered by a `Smooth`-imputed-covariate test before: the `SecondOrderDual`/
    /// `HigherOrderDual` drivers issue #215 fixed and validated are a *different* code path
    /// (`solve_ode_segment_second_order`/`_higher_order`, which rebuild their `fixed` map fresh
    /// every RHS/Jacobian call) from this one's diffsol-native `rhs_sens_implicit` augmentation
    /// (`solve_ode_segment`'s `sens` closure, which mutates a cached template in place). Two
    /// distinct bugs hid behind that gap, both unconditional (every `eta`, not a stiffness/
    /// robustness edge case): (1) the `sens` closure's template never gained the covariate id as a
    /// key in the first place (a covariate is never a declared model parameter, so it starts
    /// absent, and the closure's per-call loop only ever *mutates existing* keys), so
    /// `ode_tape_forward` failed to resolve `Fixed{id}` on every sensitivity evaluation; and (2)
    /// once that was fixed, a `Smooth`-imputed covariate disables this driver's run-batching
    /// optimization entirely (`smooth.is_empty()` in the batching loop's own guard), routing every
    /// record — including every observation — through a single-record fallback branch that never
    /// called `push_forward_value_prediction` at all, so the returned sensitivities list came back
    /// empty rather than erroring. Fails under either bug alone: the first as an `Err`, the second
    /// as `sensitivities.len() != times.len()`.
    #[test]
    fn generic_ode_first_order_smooth_series_covariate_matches_independent_rk4_reference() {
        let cl = 4.0;
        let v = 20.0;
        let dose = 100.0;
        let wt1 = 50.0;
        let wt2 = 100.0;
        let t_break = 12.0;
        let plan = smooth_linear_series_covariate_plan(cl, v);
        let times = [1.0, 3.0, 6.0, 9.0, 11.0];
        let subject = bolus_with_series_covariate_and_observations(dose, wt1, wt2, t_break, &times);
        let eta = vec![0.0];

        let sensitivities = simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(sensitivities.len(), times.len());

        // Independent RK4 reference, identical to the value-only/second-order siblings' own.
        let wt_at = |t: f64| -> f64 {
            if t <= 0.0 {
                return wt1;
            }
            if t >= t_break {
                return wt2;
            }
            wt1 + (wt2 - wt1) * t / t_break
        };
        let rhs = |t: f64, y: f64| -> f64 { -(cl * (wt_at(t) / 70.0) / v) * y };
        let rk4_at = |target: f64| -> f64 {
            let n_steps = 200_000usize;
            let h = target / n_steps as f64;
            let mut y = dose;
            let mut t = 0.0;
            for _ in 0..n_steps {
                let k1 = rhs(t, y);
                let k2 = rhs(t + h / 2.0, y + h / 2.0 * k1);
                let k3 = rhs(t + h / 2.0, y + h / 2.0 * k2);
                let k4 = rhs(t + h, y + h * k3);
                y += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                t += h;
            }
            y
        };

        for (sensitivity, &t) in sensitivities.iter().zip(times.iter()) {
            let expected = rk4_at(t);
            let got = sensitivity.prediction.prediction;
            let rel = (got - expected).abs() / expected.abs().max(1e-9);
            assert!(rel < 1e-4, "t={t}: got={got}, expected={expected}");
        }

        // Central finite-difference check of the CL-direction gradient: confirms the
        // *derivative*, not just the value, evaluates the smooth covariate continuously rather
        // than freezing it at the segment start (same style as this test's second-order sibling).
        let cl_index = plan
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        let h: f64 = 1e-4;
        let plan_plus = smooth_linear_series_covariate_plan(cl * math::exp(h), v);
        let plan_minus = smooth_linear_series_covariate_plan(cl * math::exp(-h), v);
        let predictions_plus = simulate_subject(
            &plan_plus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let predictions_minus = simulate_subject(
            &plan_minus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for ((sensitivity, plus), minus) in sensitivities
            .iter()
            .zip(predictions_plus.iter())
            .zip(predictions_minus.iter())
        {
            let fd = (plus.prediction - minus.prediction) / (2.0 * h);
            let exact = sensitivity.fixed_log_derivatives[cl_index];
            let scale = exact.abs().max(1.0);
            assert!((fd - exact).abs() / scale < 5e-4, "fd={fd} exact={exact}");
        }
    }

    fn smooth_linear_series_covariate_plan(cl: f64, v: f64) -> ExecutableModelPlan {
        one_compartment_generic_ode_model_series_covariate(cl, v)
            .with_series_backed_covariates(&BTreeMap::from([(
                SemanticId("WT".into()),
                mantra_model::SeriesBackedCovariate {
                    series: "WT_SERIES".into(),
                    imputation: mantra_model::SeriesImputation::Smooth {
                        curve: mantra_model::SmoothCurve::Linear,
                    },
                },
            )]))
            .unwrap()
    }

    /// Issue #215: the `SecondOrderDual` sibling of
    /// `generic_ode_smooth_series_covariate_matches_independent_rk4_reference` — `DampedNewton`
    /// (`mantra fit`'s *default* eta-optimizer) needs `SecondOrderDual` sensitivities, which
    /// previously rejected a `Smooth`-imputed covariate outright rather than evaluating it
    /// continuously. Same independent RK4 oracle and the same multi-segment observation set (an
    /// observation deep in the *second* segment is exactly the shape that caught the original
    /// segment-local-vs-absolute-time bug — local and absolute time only diverge from the second
    /// segment onward), plus a central finite-difference check of the `CL`-direction gradient to
    /// confirm the *derivative*, not just the value, is evaluated continuously. Fails under: an
    /// implementation that (wrongly) treats `Smooth` like a per-segment constant at this order.
    #[test]
    fn generic_ode_second_order_smooth_series_covariate_matches_independent_rk4_reference() {
        let cl = 4.0;
        let v = 20.0;
        let dose = 100.0;
        let wt1 = 50.0;
        let wt2 = 100.0;
        let t_break = 12.0;
        let plan = smooth_linear_series_covariate_plan(cl, v);
        let times = [1.0, 3.0, 6.0, 9.0, 11.0];
        let subject = bolus_with_series_covariate_and_observations(dose, wt1, wt2, t_break, &times);
        let eta = vec![0.0];

        let sensitivities = simulate_subject_with_joint_second_order_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(sensitivities.len(), times.len());

        // Independent RK4 reference, identical to the first-order sibling test's.
        let wt_at = |t: f64| -> f64 {
            if t <= 0.0 {
                return wt1;
            }
            if t >= t_break {
                return wt2;
            }
            wt1 + (wt2 - wt1) * t / t_break
        };
        let rhs = |t: f64, y: f64| -> f64 { -(cl * (wt_at(t) / 70.0) / v) * y };
        let rk4_at = |target: f64| -> f64 {
            let n_steps = 200_000usize;
            let h = target / n_steps as f64;
            let mut y = dose;
            let mut t = 0.0;
            for _ in 0..n_steps {
                let k1 = rhs(t, y);
                let k2 = rhs(t + h / 2.0, y + h / 2.0 * k1);
                let k3 = rhs(t + h / 2.0, y + h / 2.0 * k2);
                let k4 = rhs(t + h, y + h * k3);
                y += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                t += h;
            }
            y
        };

        for (sensitivity, &t) in sensitivities.iter().zip(times.iter()) {
            let expected = rk4_at(t);
            let got = sensitivity.prediction.prediction;
            let rel = (got - expected).abs() / expected.abs().max(1e-9);
            assert!(rel < 1e-4, "t={t}: got={got}, expected={expected}");
        }

        // Central finite-difference check of the CL-direction gradient: confirms the
        // *derivative*, not just the value, evaluates the smooth covariate continuously rather
        // than freezing it at the segment start — the same style as
        // `generic_ode_series_backed_covariate_matches_closed_form_value_and_sensitivity`.
        let cl_index = plan
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        let h: f64 = 1e-4;
        let plan_plus = smooth_linear_series_covariate_plan(cl * math::exp(h), v);
        let plan_minus = smooth_linear_series_covariate_plan(cl * math::exp(-h), v);
        let predictions_plus = simulate_subject(
            &plan_plus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let predictions_minus = simulate_subject(
            &plan_minus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for ((sensitivity, plus), minus) in sensitivities
            .iter()
            .zip(predictions_plus.iter())
            .zip(predictions_minus.iter())
        {
            let fd = (plus.prediction - minus.prediction) / (2.0 * h);
            let exact = sensitivity.gradient[cl_index];
            let scale = exact.abs().max(1.0);
            // `5e-4`, not this file's usual `1e-4`: the same "tolerance agreement, not exact
            // agreement, across a genuinely different numerical path" precedent as
            // `generic_ode_series_backed_covariate_matches_closed_form_value_and_sensitivity`'s
            // own loosened value tolerance — central-FD truncation noise on a continuously
            // re-evaluated covariate inside a multi-segment solve, still 20x tighter than the
            // step-imputed negative control's 1% "materially differs" bar below.
            assert!((fd - exact).abs() / scale < 5e-4, "fd={fd} exact={exact}");
        }

        // A step-imputed control at the same declared points must materially differ mid-gap —
        // otherwise the "smooth" evaluation above could have silently degenerated to a step.
        let step_plan = one_compartment_generic_ode_model_series_covariate(cl, v);
        let step_sensitivities = simulate_subject_with_joint_second_order_sensitivities(
            &step_plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let mid_index = times.iter().position(|&t| t == 6.0).unwrap();
        let smooth_mid = sensitivities[mid_index].prediction.prediction;
        let step_mid = step_sensitivities[mid_index].prediction.prediction;
        assert!(
            (smooth_mid - step_mid).abs() / step_mid.abs() > 0.01,
            "smooth ({smooth_mid}) and step ({step_mid}) predictions should materially differ mid-gap"
        );
    }

    /// Issue #215: the `HigherOrderDual` sibling of
    /// `generic_ode_second_order_smooth_series_covariate_matches_independent_rk4_reference` —
    /// `conditional_nll_joint_higher_order_derivatives`'s exact Laplace log-determinant
    /// `theta`-sensitivity needs joint `HigherOrderDual` sensitivities, which previously rejected
    /// a `Smooth`-imputed covariate outright. Same independent RK4 oracle, same multi-segment
    /// observation set, and the same central finite-difference check of the `CL`-direction
    /// gradient (read off `HigherOrderDual::d1`) as the second-order sibling. Fails under: an
    /// implementation that (wrongly) treats `Smooth` like a per-segment constant at this order.
    #[test]
    fn generic_ode_higher_order_smooth_series_covariate_matches_independent_rk4_reference() {
        let cl = 4.0;
        let v = 20.0;
        let dose = 100.0;
        let wt1 = 50.0;
        let wt2 = 100.0;
        let t_break = 12.0;
        let plan = smooth_linear_series_covariate_plan(cl, v);
        let times = [1.0, 3.0, 6.0, 9.0, 11.0];
        let subject = bolus_with_series_covariate_and_observations(dose, wt1, wt2, t_break, &times);
        let eta = vec![0.0];

        let sensitivities = simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            &subject,
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(sensitivities.len(), times.len());

        let wt_at = |t: f64| -> f64 {
            if t <= 0.0 {
                return wt1;
            }
            if t >= t_break {
                return wt2;
            }
            wt1 + (wt2 - wt1) * t / t_break
        };
        let rhs = |t: f64, y: f64| -> f64 { -(cl * (wt_at(t) / 70.0) / v) * y };
        let rk4_at = |target: f64| -> f64 {
            let n_steps = 200_000usize;
            let h = target / n_steps as f64;
            let mut y = dose;
            let mut t = 0.0;
            for _ in 0..n_steps {
                let k1 = rhs(t, y);
                let k2 = rhs(t + h / 2.0, y + h / 2.0 * k1);
                let k3 = rhs(t + h / 2.0, y + h / 2.0 * k2);
                let k4 = rhs(t + h, y + h * k3);
                y += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                t += h;
            }
            y
        };

        for (sensitivity, &t) in sensitivities.iter().zip(times.iter()) {
            let expected = rk4_at(t);
            let got = sensitivity.dual.value;
            let rel = (got - expected).abs() / expected.abs().max(1e-9);
            assert!(rel < 1e-4, "t={t}: got={got}, expected={expected}");
        }

        let cl_index = plan
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        let h: f64 = 1e-4;
        let plan_plus = smooth_linear_series_covariate_plan(cl * math::exp(h), v);
        let plan_minus = smooth_linear_series_covariate_plan(cl * math::exp(-h), v);
        let predictions_plus = simulate_subject(
            &plan_plus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let predictions_minus = simulate_subject(
            &plan_minus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for ((sensitivity, plus), minus) in sensitivities
            .iter()
            .zip(predictions_plus.iter())
            .zip(predictions_minus.iter())
        {
            let fd = (plus.prediction - minus.prediction) / (2.0 * h);
            let exact = sensitivity.dual.d1[cl_index];
            let scale = exact.abs().max(1.0);
            // See the second-order sibling test's identical comment on this loosened tolerance.
            assert!((fd - exact).abs() / scale < 5e-4, "fd={fd} exact={exact}");
        }

        let step_plan = one_compartment_generic_ode_model_series_covariate(cl, v);
        let step_sensitivities = simulate_subject_with_joint_higher_order_sensitivities(
            &step_plan,
            &subject,
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let mid_index = times.iter().position(|&t| t == 6.0).unwrap();
        let smooth_mid = sensitivities[mid_index].dual.value;
        let step_mid = step_sensitivities[mid_index].dual.value;
        assert!(
            (smooth_mid - step_mid).abs() / step_mid.abs() > 0.01,
            "smooth ({smooth_mid}) and step ({step_mid}) predictions should materially differ mid-gap"
        );
    }

    /// Issue #60, Stage 3: `StepBackward` (NOCB) end to end through the production
    /// `simulate_subject` entry point — a subject whose `WT_SERIES` is *only* declared starting
    /// after t=0 (`series_event` at t=`t_break`, none earlier), the exact leading-gap case
    /// `StepForward` cannot resolve at all (it would error). Fails under: an implementation that
    /// only handles `StepBackward` for a subject whose first record is at t=0 (the shape every
    /// other test in this module happens to use), or that silently falls back to `StepForward`'s
    /// own breakpoint construction.
    #[test]
    fn generic_ode_step_backward_series_covariate_resolves_before_the_first_declared_record() {
        let cl = 4.0;
        let v = 20.0;
        let dose = 100.0;
        let wt = 88.0;
        let t_break = 3.0;
        let plan = one_compartment_generic_ode_model_series_covariate(cl, v)
            .with_series_backed_covariates(&BTreeMap::from([(
                SemanticId("WT".into()),
                mantra_model::SeriesBackedCovariate {
                    series: "WT_SERIES".into(),
                    imputation: mantra_model::SeriesImputation::StepBackward,
                },
            )]))
            .unwrap();
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 0.0,
                    order: None,
                    source_row: 0,
                    event: EventKind::BolusDose { amount: dose },
                },
                EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: t_break,
                    order: None,
                    source_row: 1,
                    event: EventKind::SeriesEvent {
                        series: "WT_SERIES".into(),
                        value: Some(SeriesValue::Number(wt)),
                        missing: None,
                    },
                },
                EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 1.0,
                    order: None,
                    source_row: 2,
                    event: EventKind::Observation { value: 0.0 },
                },
            ],
        };
        let eta = vec![0.0];
        let predictions =
            simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
        let expected = dose * math::exp(-(cl * (wt / 70.0) / v) * 1.0f64);
        let got = predictions[0].prediction;
        let rel = (got - expected).abs() / expected.abs();
        assert!(rel < 1e-5, "got={got} expected={expected}");
    }

    /// Two-compartment linear transfer system (`A -> B`, elimination from `B` only), rates
    /// `k_ab`/`k_b_elim` widely separated (default 100x) for genuine stiffness — issue #145
    /// phase 2C's independent-oracle fixture: `stiff_linear_transfer_matrix` below builds the
    /// *exact same* rate matrix as a standalone `matrix_exponential::TransferMatrix` (a
    /// production algorithm independently implemented from `generic_ode`'s Rodas4/BDF numerical
    /// integration, per AGENTS.md's production/reference-algorithm-independence invariant), so
    /// `x(t) = matrix_exp(K*t) * x(0)` is a genuine closed-form ground truth, not another
    /// numerically-integrated comparison like every other fixture in this spike.
    fn stiff_linear_generic_ode_model(k_ab: f64, k_b_elim: f64) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("stiff_linear".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("K_AB".into()),
                    value: k_ab,
                    unit: Unit::new("1/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("K_B_ELIM".into()),
                    value: k_b_elim,
                    unit: Unit::new("1/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 1.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_K".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("K_AB_i".into()),
                    unit: Unit::new("1/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("K_AB".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_K".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("K_B_ELIM_i".into()),
                    unit: Unit::new("1/h").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("K_B_ELIM".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                state_units: Default::default(),
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("A".into()), SemanticId("B".into())],
                derivatives: vec![
                    Expression::Negate {
                        arg: Box::new(Expression::Multiply {
                            args: vec![
                                Expression::Individual {
                                    id: SemanticId("K_AB_i".into()),
                                },
                                Expression::State {
                                    id: SemanticId("A".into()),
                                },
                            ],
                        }),
                    },
                    Expression::Subtract {
                        left: Box::new(Expression::Multiply {
                            args: vec![
                                Expression::Individual {
                                    id: SemanticId("K_AB_i".into()),
                                },
                                Expression::State {
                                    id: SemanticId("A".into()),
                                },
                            ],
                        }),
                        right: Box::new(Expression::Multiply {
                            args: vec![
                                Expression::Individual {
                                    id: SemanticId("K_B_ELIM_i".into()),
                                },
                                Expression::State {
                                    id: SemanticId("B".into()),
                                },
                            ],
                        }),
                    },
                ],
                dosing: GenericOdeDosing::Direct {
                    dose_compartment: SemanticId("A".into()),
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("B".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    /// `one_compartment_generic_ode_model` with `CL` declared `domain: ParameterDomain::Real`
    /// instead of `Positive` — regression coverage for issue #111 (the diffsol-native `sens`
    /// closure in `solve_ode_segment` used to hardcode the log-chart's `dp/dtheta = p` factor for
    /// every fixed effect regardless of its declared domain, which is only correct for
    /// `Positive`/`Nonnegative`; `Real`'s chart is the identity, `dp/dtheta = 1`). `cl` is kept
    /// positive and away from `1.0` so the two factors are numerically distinguishable.
    fn one_compartment_generic_ode_model_real_cl(cl: f64, v: f64) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Real,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 5.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                state_units: Default::default(),
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Divide {
                                numerator: Box::new(Expression::Individual {
                                    id: SemanticId("CL_i".into()),
                                }),
                                denominator: Box::new(Expression::Individual {
                                    id: SemanticId("V_i".into()),
                                }),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }],
                dosing: GenericOdeDosing::Direct {
                    dose_compartment: SemanticId("Central".into()),
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    /// The same physical one-compartment IV-bolus model as `one_compartment_generic_ode_model`
    /// (same `CL`/`V`/`SIGMA_ADD`/`ETA_CL` parameters, same `CL_i = CL * exp(ETA_CL)` individual
    /// parameter), expressed instead via `StructuralComponent::OneCompartmentLinear` — the
    /// already-independent closed-form kernel, usable as a cross-kernel consistency oracle for
    /// `DampedNewton`/`LaplaceContinuous` without yet needing `mantra-reference`'s matrix-exponential
    /// oracle (see `generic_ode_conditional_nll_gradient_hessian_matches_analytical_kernel_at_fixed_eta`).
    fn one_compartment_analytical_model(cl: f64, v: f64) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: cl,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: v,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    // Realistic relative to the ~20-100 ng/mL concentrations these fixtures
                    // produce — a much tighter sigma makes the likelihood razor-sharp enough that
                    // `DampedNewton`'s first step from eta=0 under a genuine eta mismatch can
                    // overshoot into a different local stationary point (observed while writing
                    // `generic_ode_conditional_nll_gradient_hessian_matches_analytical_kernel_at_fixed_eta`, a
                    // pre-existing fragility of the shared damped-Newton/backtracking machinery
                    // under a razor-sharp likelihood, not a defect in either kernel's Hessian).
                    value: 5.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    fn bolus_then_observations(dose: f64, times: &[f64]) -> mantra_data::SubjectEvents {
        let mut records = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::BolusDose { amount: dose },
        }];
        for (index, &t) in times.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: t,
                order: None,
                source_row: index + 1,
                event: EventKind::Observation { value: 1.0 },
            });
        }
        compile_events(&records).unwrap().subjects.remove(0)
    }

    /// Like `bolus_then_observations`, but the observed values are the exact closed-form
    /// eta=0 prediction rather than a fixed dummy placeholder — needed for `DampedNewton`
    /// convergence tests, since `bolus_then_observations`'s `value: 1.0` placeholder is wildly
    /// far from any realistic prediction at these doses (NLL/gradient at eta=0 are enormous,
    /// producing a pathologically large first Newton step that overshoots into a numerically
    /// stiff regime for the ODE — a data-fixture artifact, not a defect in the eta-Hessian being
    /// tested by the tests that use this helper).
    fn bolus_then_realistic_observations(
        cl: f64,
        v: f64,
        dose: f64,
        times: &[f64],
    ) -> mantra_data::SubjectEvents {
        let k = cl / v;
        let mut records = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::BolusDose { amount: dose },
        }];
        for (index, &t) in times.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: t,
                order: None,
                source_row: index + 1,
                event: EventKind::Observation {
                    value: dose * math::exp(-k * t),
                },
            });
        }
        compile_events(&records).unwrap().subjects.remove(0)
    }

    #[test]
    fn generic_ode_bolus_matches_closed_form_and_finite_difference_sensitivities() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let subject = bolus_then_observations(dose, &times);

        let eta = vec![0.0];
        let sensitivities = simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(sensitivities.len(), times.len());

        let k = cl / v;
        for (sensitivity, &t) in sensitivities.iter().zip(times.iter()) {
            let expected = dose * math::exp(-k * t);
            let got = sensitivity.prediction.prediction;
            let rel = (got - expected).abs() / expected.abs().max(1e-9);
            assert!(rel < 1e-6, "t={t}: got={got} expected={expected}");
        }

        // Central finite-difference cross-check of the fixed-log(CL) sensitivity, via a
        // perturbed re-simulation of the whole diffsol path — independent of the AD wiring under
        // test (this exercises `jac`/`sens`; the closed-form check above exercises `rhs`/`init`).
        let h: f64 = 1e-4;
        let plan_plus = one_compartment_generic_ode_model(cl * math::exp(h), v);
        let plan_minus = one_compartment_generic_ode_model(cl * math::exp(-h), v);
        let predictions_plus = simulate_subject(
            &plan_plus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let predictions_minus = simulate_subject(
            &plan_minus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for ((sensitivity, plus), minus) in sensitivities
            .iter()
            .zip(predictions_plus.iter())
            .zip(predictions_minus.iter())
        {
            let fd = (plus.prediction - minus.prediction) / (2.0 * h);
            let exact = sensitivity.fixed_log_derivatives[0];
            let scale = exact.abs().max(1.0);
            assert!((fd - exact).abs() / scale < 1e-4, "fd={fd} exact={exact}");
        }
    }

    #[test]
    fn seed_joint_higher_order_through_directed_direction_column_contracts_the_dense_jet() {
        // Issue #129 research question 3: `seed_joint_higher_order_through_directed`'s trailing
        // direction column `t` must equal the ordinary (undirected) jet contracted against the
        // caller's fixed-effect direction, at every retained slot — checked directly against the
        // seeding function itself (no ODE solve needed), with a non-default `chart_scale` applied
        // (issue #146 round 2), since that's the one factor this GenericOde-specific seeder
        // applies that `mantra_model`'s analytical seeders never do.
        let plan = one_compartment_generic_ode_model(4.0, 20.0)
            .with_chart_scale(&[1.0, 2.5, 1.0])
            .unwrap();
        let p = plan.fixed_parameter_ids.len();
        let q = plan.eta_ids.len();
        let n = p + q;
        let eta = vec![0.05];
        let direction = [0.3, -0.6];

        let (dense_fixed, _) =
            seed_joint_higher_order_through_directed(&plan, &eta, 4, GradingPolicy::Dense, None);
        let (directed_fixed, _) = seed_joint_higher_order_through_directed(
            &plan,
            &eta,
            4,
            GradingPolicy::HessianVector,
            Some(&direction),
        );
        let id = plan.fixed_parameter_ids[0].clone();
        let dense_dual = &dense_fixed[&id];
        let directed_dual = &directed_fixed[&id];
        assert_eq!(directed_dual.dimension(), n + 1);
        let t = n;

        let d1_dt: f64 = (0..p).map(|j| direction[j] * dense_dual.d1[j]).sum();
        assert!((directed_dual.d1[t] - d1_dt).abs() < 1e-12);
        for i in 0..n {
            let d2_dt: f64 = (0..p).map(|j| direction[j] * dense_dual.d2[i][j]).sum();
            assert!(
                (directed_dual.d2[i][t] - d2_dt).abs() < 1e-12,
                "d2[{i}][t] mismatch"
            );
        }
        // (eta, t) and (eta, eta, t)-shaped slots: theta-degree 0, always retained.
        for i in p..n {
            let d3_dt: f64 = (0..p)
                .map(|j| direction[j] * dense_dual.d3[[i, i, j]])
                .sum();
            assert!(
                (directed_dual.d3[[i, i, t]] - d3_dt).abs() < 1e-12,
                "d3[{i}][{i}][t] mismatch"
            );
        }
    }

    /// Issue #117: `simulate_subject` (value-only) now routes through
    /// `solve_ode_segment_value_only`'s plain `bdf`, not `solve_ode_segment`'s `bdf_sens`. These
    /// are genuinely different diffsol code paths (different Newton corrector, different implicit
    /// step sequence), so exact bitwise agreement isn't the right bar — solver-tolerance agreement
    /// is (matching this file's own existing `1e-6`/`1e-4` relative tolerances for cross-path
    /// checks elsewhere, e.g. the closed-form check just above). This is the regression guard for
    /// that split: if a future change makes the two paths disagree by more than a couple of
    /// tolerance-widths, one of them is wrong.
    #[test]
    fn generic_ode_value_only_path_matches_sensitivity_path_value_within_solver_tolerance() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let subject = bolus_then_observations(dose, &times);
        let eta = vec![0.0];

        let value_only =
            simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
        let with_sensitivities = simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(value_only.len(), with_sensitivities.len());

        for (value_prediction, sensitivity) in value_only.iter().zip(with_sensitivities.iter()) {
            let a = value_prediction.prediction;
            let b = sensitivity.prediction.prediction;
            let rel = (a - b).abs() / a.abs().max(1.0);
            assert!(
                rel < 1e-6,
                "value-only={a} sensitivity-path={b} rel={rel} at t={}",
                value_prediction.time
            );
        }
    }

    /// Regression coverage for issue #111: the diffsol-native `sens` closure in
    /// `solve_ode_segment` used to hardcode the log-chart's `dp/dtheta = p` chain-rule factor for
    /// every fixed effect, which is only correct when the parameter's declared domain is
    /// `Positive`/`Nonnegative`. For `domain: "real"` (chart is the identity, `dp/dtheta = 1`)
    /// this silently mis-scaled the fixed-effect sensitivity by a factor of `CL` instead of `1`
    /// (and collapsed it to exactly zero were `CL` ever `0.0`) — invisible to the analytical/
    /// matrix kernels' seed-once-then-propagate sensitivity path, and invisible to the
    /// closed-form *value* check above, since only the *sensitivity* was affected.
    #[test]
    fn generic_ode_bolus_real_domain_fixed_effect_sensitivity_matches_finite_difference() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model_real_cl(cl, v);
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let subject = bolus_then_observations(dose, &times);

        let eta = vec![0.0];
        let sensitivities = simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(sensitivities.len(), times.len());

        let k = cl / v;
        for (sensitivity, &t) in sensitivities.iter().zip(times.iter()) {
            let expected = dose * math::exp(-k * t);
            let got = sensitivity.prediction.prediction;
            let rel = (got - expected).abs() / expected.abs().max(1e-9);
            assert!(rel < 1e-6, "t={t}: got={got} expected={expected}");
        }

        // Central finite-difference cross-check of the identity-chart CL sensitivity: an
        // *additive* perturbation of CL's natural value directly (not `cl * exp(+-h)`, since
        // `domain: "real"`'s coordinate chart is the identity, not the log chart). Before the
        // fix, `exact` below was `fd * cl` instead of `fd` (or exactly `0.0` were `cl == 0.0`).
        let h: f64 = 1e-4;
        let plan_plus = one_compartment_generic_ode_model_real_cl(cl + h, v);
        let plan_minus = one_compartment_generic_ode_model_real_cl(cl - h, v);
        let predictions_plus = simulate_subject(
            &plan_plus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let predictions_minus = simulate_subject(
            &plan_minus,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for ((sensitivity, plus), minus) in sensitivities
            .iter()
            .zip(predictions_plus.iter())
            .zip(predictions_minus.iter())
        {
            let fd = (plus.prediction - minus.prediction) / (2.0 * h);
            let exact = sensitivity.fixed_log_derivatives[0];
            let scale = exact.abs().max(1.0);
            assert!((fd - exact).abs() / scale < 1e-4, "fd={fd} exact={exact}");
        }
    }

    #[test]
    fn generic_ode_infusion_segments_match_closed_form() {
        let cl = 4.0;
        let v = 20.0;
        let k = cl / v;
        let rate = 50.0;
        let stop = 2.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::InfusionStart {
                    rate,
                    administration: DoseAdministration::Iv,
                },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 1.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 1.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: stop,
                order: None,
                source_row: 2,
                event: EventKind::InfusionStop {
                    rate,
                    administration: DoseAdministration::Iv,
                },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 5.0,
                order: None,
                source_row: 3,
                event: EventKind::Observation { value: 1.0 },
            },
        ];
        let subject = compile_events(&records).unwrap().subjects.remove(0);
        let predictions =
            simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default()).unwrap();
        assert_eq!(predictions.len(), 2);

        let during_infusion = (rate / k) * (1.0 - math::exp(-k * 1.0f64));
        let at_stop = (rate / k) * (1.0 - math::exp(-k * stop));
        let after_stop = at_stop * math::exp(-k * (5.0 - stop));

        let rel = |got: f64, expected: f64| (got - expected).abs() / expected.abs().max(1e-9);
        assert!(
            rel(predictions[0].prediction, during_infusion) < 1e-6,
            "during infusion: got={} expected={during_infusion}",
            predictions[0].prediction
        );
        assert!(
            rel(predictions[1].prediction, after_stop) < 1e-6,
            "after infusion stop: got={} expected={after_stop}",
            predictions[1].prediction
        );
    }

    #[test]
    fn generic_ode_rejects_extravascular_event() {
        let plan = one_compartment_generic_ode_model(4.0, 20.0);
        let records = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::ExtravascularDose { amount: 100.0 },
        }];
        let subject = compile_events(&records).unwrap().subjects.remove(0);
        let result = simulate_subject(&plan, &subject, &[0.0], GenericOdeSolverPolicy::default());
        assert!(matches!(result, Err(MantraError::Validation(_))));
    }

    #[test]
    fn generic_ode_conditional_mode_supports_damped_newton_and_fisher_scoring_consistently() {
        // `crate::evaluate_subject` is the only conditional-mode entry point for `GenericOde`
        // models now (issue #35 removed this module's own near-duplicate); it must agree with
        // itself across `EtaOptimizerMode`s exactly as it already does for the analytical kernel.
        let plan = one_compartment_generic_ode_model(4.0, 20.0);
        let subject = bolus_then_realistic_observations(4.0, 20.0, 100.0, &[1.0, 2.0]);

        let mut policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::DampedNewton,
            ..RuntimePolicy::default()
        };
        let newton_fit = crate::evaluate_subject(&plan, &subject, &policy).unwrap();
        assert!(newton_fit.converged);
        assert_eq!(newton_fit.predictions.len(), 2);

        policy.eta_optimizer = EtaOptimizerMode::FisherScoring;
        let scoring_fit = crate::evaluate_subject(&plan, &subject, &policy).unwrap();
        assert!(scoring_fit.converged);

        let scale = newton_fit.eta[0].abs().max(1.0);
        assert!(
            (newton_fit.eta[0] - scoring_fit.eta[0]).abs() / scale < 1e-5,
            "newton={:?} scoring={:?}",
            newton_fit.eta,
            scoring_fit.eta
        );
        assert!((newton_fit.laplace_nll - scoring_fit.laplace_nll).abs() < 1e-5);
    }

    /// Issue #149's `mm_stiff` fixture (`VMAX=50`, `KM=0.5`, single random effect `ETA_VMAX`,
    /// `Omega=[[0.04]]`, Michaelis-Menten elimination `dCentral/dt = -VMAX_i*Central/(KM_i+Central)`),
    /// duplicated from `crates/mantra-fit/examples/conditional_mode_hessian_spike.rs`'s
    /// `mm_stiff_model()` (this repo's convention: Cargo examples/tests can't share symbols, so
    /// fixtures are duplicated rather than factored out). Its truth-point conditional-NLL surface
    /// was independently confirmed (exhaustive scalar sweep + finite-difference cross-check,
    /// `validation/conditional_mode_hessian/README.md`) to have exactly one well-behaved,
    /// PD-Hessian global minimum at `eta ~= 3.007425` — +15 prior SDs from zero.
    fn mm_stiff_model() -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("mm_stiff".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("VMAX".into()),
                    value: 50.0,
                    unit: Unit::new("ng/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("KM".into()),
                    value: 0.5,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 1.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_VMAX".into())],
                covariance: vec![vec![0.04]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("VMAX_i".into()),
                    unit: Unit::new("ng/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("VMAX".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_VMAX".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("KM_i".into()),
                    unit: Unit::new("ng/mL").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("KM".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::GenericOde {
                state_units: Default::default(),
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Divide {
                        numerator: Box::new(Expression::Multiply {
                            args: vec![
                                Expression::Individual {
                                    id: SemanticId("VMAX_i".into()),
                                },
                                Expression::State {
                                    id: SemanticId("Central".into()),
                                },
                            ],
                        }),
                        denominator: Box::new(Expression::Add {
                            args: vec![
                                Expression::Individual {
                                    id: SemanticId("KM_i".into()),
                                },
                                Expression::State {
                                    id: SemanticId("Central".into()),
                                },
                            ],
                        }),
                    }),
                }],
                dosing: GenericOdeDosing::Direct {
                    dose_compartment: SemanticId("Central".into()),
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    /// `mm_stiff` subject for a given dose/observation schedule (placeholder `value: 0.0`
    /// observations, matching `conditional_mode_hessian_spike.rs`'s schedule variants exactly —
    /// each variant's independently-confirmed stationary point, per #149's exhaustive sweep +
    /// finite-difference cross-check, is specific to its own schedule).
    fn mm_stiff_subject(dose: f64, times: &[f64]) -> mantra_data::SubjectEvents {
        let mut records = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::BolusDose { amount: dose },
        }];
        for (index, &t) in times.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: t,
                order: None,
                source_row: index + 1,
                event: EventKind::Observation { value: 0.0 },
            });
        }
        compile_events(&records).unwrap().subjects.remove(0)
    }

    /// `mm_stiff`'s truth-point schedule from #149/#150's diagnostic: single bolus dose `100` at
    /// `t=0`, observations at `[0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0]`.
    fn mm_stiff_truth_subject() -> mantra_data::SubjectEvents {
        mm_stiff_subject(
            100.0,
            &[0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0],
        )
    }

    #[test]
    fn damped_newton_converges_on_genuinely_stiff_conditional_mode() {
        // Issue #150: `DampedNewton` used to stall (3/5 seeds) or diverge (1/5 seeds) on this
        // fixture, exhausting `eta_max_iterations` far from the true, independently-confirmed
        // conditional mode `eta~=3.007425` (only seed `0.5` converged before the fix, per
        // `validation/conditional_mode_hessian/reports/conditional_mode_hessian_spike.json`) —
        // this must fail under that plausible-wrong (pre-fix) implementation, not just avoid a
        // panic, matching `validation/README.md`'s testing bar.
        let plan = mm_stiff_model();
        let subject = mm_stiff_truth_subject();
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::DampedNewton,
            ..RuntimePolicy::default()
        };
        let true_minimum = 3.007425;

        for &seed in &[-1.0, -0.5, 0.0, 0.5, 1.0] {
            let evaluation =
                crate::evaluate_subject_detailed_seeded(&plan, &subject, &policy, Some(&[seed]))
                    .unwrap_or_else(|failure| {
                        panic!("seed {seed} failed to evaluate: {failure:?}")
                    });
            assert!(
                evaluation.converged,
                "seed {seed} did not converge: eta={:?} gradient_norm={}",
                evaluation.eta, evaluation.gradient_norm
            );
            assert!(
                (evaluation.eta[0] - true_minimum).abs() < 1e-3,
                "seed {seed} landed at eta={:?}, expected ~{true_minimum}",
                evaluation.eta
            );
        }
    }

    #[test]
    fn damped_newton_converges_across_stiff_schedule_variants() {
        // Folds in #149's deferred "question 3" (does DampedNewton's stall generalize beyond the
        // exact `mm_stiff` truth schedule?) at effectively zero extra investigation cost: these
        // three variants and their stationary points were already independently confirmed PD by
        // #149's own sweep + finite-difference cross-check (Step E,
        // `validation/conditional_mode_hessian/README.md`) — this just sweeps the same 5 seeds
        // against each.
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::DampedNewton,
            ..RuntimePolicy::default()
        };
        let truth_times = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0];
        let variants: [(&str, f64, &[f64], f64); 3] = [
            ("light_dose", 20.0, &truth_times, 1.332258),
            (
                "early_observations_only",
                100.0,
                &[0.1, 0.25, 0.5, 1.0, 1.5, 2.0],
                3.007425,
            ),
            (
                "late_observations_only",
                100.0,
                &[2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0],
                0.035049,
            ),
        ];

        for (label, dose, times, true_minimum) in variants {
            let plan = mm_stiff_model();
            let subject = mm_stiff_subject(dose, times);
            for &seed in &[-1.0, -0.5, 0.0, 0.5, 1.0] {
                let evaluation = crate::evaluate_subject_detailed_seeded(
                    &plan,
                    &subject,
                    &policy,
                    Some(&[seed]),
                )
                .unwrap_or_else(|failure| {
                    panic!("variant {label} seed {seed} failed to evaluate: {failure:?}")
                });
                assert!(
                    evaluation.converged,
                    "variant {label} seed {seed} did not converge: eta={:?} gradient_norm={}",
                    evaluation.eta, evaluation.gradient_norm
                );
                assert!(
                    (evaluation.eta[0] - true_minimum).abs() < 1e-3,
                    "variant {label} seed {seed} landed at eta={:?}, expected ~{true_minimum}",
                    evaluation.eta
                );
            }
        }
    }

    /// A one-compartment linear-elimination model whose `q` random effects are all exchangeable:
    /// every one of them multiplies into the same elimination-rate individual parameter
    /// (`KE_i = KE * exp(eta_0) * ... * exp(eta_{q-1})`), so the data term's eta-eta Hessian is
    /// exactly rank-one (curvature only along the all-ones direction), regularized only by the
    /// diagonal, equal-variance prior. Issue #154 found `DampedNewton` stalling on exactly this
    /// geometry at `q >= 3` (found via `synthetic_generic_ode.rs`'s decoy-eta chain fixture,
    /// reproduced here in miniature so the regression lives in `mantra-engine` itself rather than
    /// depending on `mantra-fit`'s example-support module across a crate boundary).
    fn exchangeable_decoys_model(q: usize) -> ExecutableModelPlan {
        let eta_ids: Vec<SemanticId> = (0..q).map(|i| SemanticId(format!("ETA_{i}"))).collect();
        let mut ke_args = vec![Expression::Fixed {
            id: SemanticId("KE".into()),
        }];
        for eta_id in &eta_ids {
            ke_args.push(Expression::Exp {
                arg: Box::new(Expression::RandomEffect { id: eta_id.clone() }),
            });
        }
        let mut covariance = vec![vec![0.0; q]; q];
        for (i, row) in covariance.iter_mut().enumerate() {
            row[i] = 0.04;
        }
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("exchangeable_decoys".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("KE".into()),
                    value: 0.2,
                    unit: Unit::new("1/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 1.0,
                    unit: Unit::new("ng/mL").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: eta_ids,
                covariance,
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![IndividualParameter {
                id: SemanticId("KE_i".into()),
                unit: Unit::new("1/h").unwrap(),
                expression: Expression::Multiply { args: ke_args },
            }],
            components: vec![StructuralComponent::GenericOde {
                state_units: Default::default(),
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                compartments: vec![SemanticId("Central".into())],
                derivatives: vec![Expression::Negate {
                    arg: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Individual {
                                id: SemanticId("KE_i".into()),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }],
                dosing: GenericOdeDosing::Direct {
                    dose_compartment: SemanticId("Central".into()),
                },
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::Compartment {
                    id: SemanticId("Central".into()),
                },
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    fn exchangeable_decoys_subject() -> mantra_data::SubjectEvents {
        let mut records = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::BolusDose { amount: 100.0 },
        }];
        for (index, &t) in [0.5, 1.0, 2.0, 4.0, 8.0].iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: t,
                order: None,
                source_row: index + 1,
                event: EventKind::Observation { value: 0.0 },
            });
        }
        compile_events(&records).unwrap().subjects.remove(0)
    }

    #[test]
    fn damped_newton_converges_on_exchangeable_decoy_etas() {
        // Issue #154: before the `damped_newton_direction` fix (only compute the Gershgorin
        // damping floor as a fallback when the current damping actually fails, instead of
        // unconditionally forcing damping up to it every call), this stalled at `q=3` and `q=4`
        // — 108 and 164 iterations respectively, `converged=false`, gradient norm ~1e-5/3.8e-5,
        // just above the `1e-5` default tolerance. The tight iteration ceiling below (`q=1,2`
        // converge in 7-8 iterations both before and after the fix) is what makes this fail under
        // that plausible pre-fix implementation rather than merely asserting eventual convergence.
        let policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::DampedNewton,
            ..RuntimePolicy::default()
        };
        for q in [1usize, 2, 3, 4, 6] {
            let plan = exchangeable_decoys_model(q);
            let subject = exchangeable_decoys_subject();
            let evaluation =
                crate::evaluate_subject_detailed_seeded(&plan, &subject, &policy, None)
                    .unwrap_or_else(|failure| panic!("q={q} failed to evaluate: {failure:?}"));
            assert!(
                evaluation.converged,
                "q={q} did not converge: eta={:?} gradient_norm={} iterations={}",
                evaluation.eta, evaluation.gradient_norm, evaluation.iterations
            );
            assert!(
                evaluation.iterations <= 20,
                "q={q} converged but took {} iterations (expected <= 20, matching q=1,2's 7-8); \
                 pre-fix this stalled at 108-164 iterations without converging at all",
                evaluation.iterations
            );
        }
    }

    #[test]
    fn generic_ode_eta_hessian_matches_analytical_kernel_at_fixed_eta() {
        // Same physical ODE, two independent component executors: `GenericOde` (diffsol,
        // forward-over-forward augmented sensitivities under test) and `OneCompartmentLinear`
        // (closed-form `SecondOrderDual` propagation, already validated). Their endpoints are
        // *not* directly comparable, though: `GenericOde`'s `PredictionSource::Compartment` gives
        // the raw compartment state (amount) with no implicit conversion (by design — see
        // `docs/model-ir.md`), while `OneCompartmentLinear`'s `PredictionSource::CentralConcentration`
        // divides by volume (`lib.rs`'s `state.central.divide(&v)`). Both track the *same* amount
        // in the *same* compartment internally, so `ode_prediction / v == analytical_prediction`
        // (and the same linear-scaling relation for its eta-gradient/eta-Hessian) exactly — that
        // scaling relation is the comparison this test makes, rather than trying to reconcile the
        // two endpoints' differing unit conventions at the model-definition level.
        let cl = 4.0;
        let v = 20.0;
        let ode_plan = one_compartment_generic_ode_model(cl, v);
        let analytical_plan = one_compartment_analytical_model(cl, v);
        let subject = bolus_then_observations(100.0, &[0.5, 1.0, 2.0, 4.0]);
        let eta = vec![0.15];

        let ode_sensitivities = simulate_subject_with_second_order_sensitivities(
            &ode_plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let analytical_sensitivities = crate::simulate_subject_with_second_order_sensitivities(
            &analytical_plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(ode_sensitivities.len(), analytical_sensitivities.len());

        for (ode, analytical) in ode_sensitivities
            .iter()
            .zip(analytical_sensitivities.iter())
        {
            let scaled_prediction = ode.prediction.prediction / v;
            let pscale = analytical.prediction.prediction.abs().max(1.0);
            assert!(
                (scaled_prediction - analytical.prediction.prediction).abs() / pscale < 1e-6,
                "ode/v={scaled_prediction} analytical={}",
                analytical.prediction.prediction
            );

            let scaled_gradient = ode.eta_gradient[0] / v;
            let gscale = analytical.eta_gradient[0].abs().max(1.0);
            assert!(
                (scaled_gradient - analytical.eta_gradient[0]).abs() / gscale < 1e-5,
                "ode/v={scaled_gradient} analytical={}",
                analytical.eta_gradient[0]
            );

            let scaled_hessian = ode.eta_hessian[0][0] / v;
            let hscale = analytical.eta_hessian[0][0].abs().max(1.0);
            assert!(
                (scaled_hessian - analytical.eta_hessian[0][0]).abs() / hscale < 1e-4,
                "ode/v={scaled_hessian} analytical={}",
                analytical.eta_hessian[0][0]
            );
        }

        // `DampedNewton` from eta=0 with a small eta mismatch (so the first Newton step stays
        // well-scaled — a highly mismatched starting point can send the shared damped-Newton/
        // backtracking machinery to a distant local stationary point regardless of kernel, a
        // pre-existing property of that optimizer outside this issue's scope) should converge and
        // agree with `FisherScoring` for the `GenericOde` kernel — the actual end-to-end capability
        // this issue unlocks.
        let small_mismatch_subject = bolus_then_realistic_observations(
            cl * math::exp(0.05f64),
            v,
            100.0,
            &[0.5, 1.0, 2.0, 4.0],
        );
        let mut policy = RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::DampedNewton,
            ..RuntimePolicy::default()
        };
        let newton = crate::evaluate_subject(&ode_plan, &small_mismatch_subject, &policy).unwrap();
        assert!(newton.converged);
        policy.eta_optimizer = EtaOptimizerMode::FisherScoring;
        let scoring = crate::evaluate_subject(&ode_plan, &small_mismatch_subject, &policy).unwrap();
        assert!(scoring.converged);
        let scale = scoring.eta[0].abs().max(1.0);
        assert!(
            (newton.eta[0] - scoring.eta[0]).abs() / scale < 1e-4,
            "newton={:?} scoring={:?}",
            newton.eta,
            scoring.eta
        );
    }

    #[test]
    fn generic_ode_joint_second_order_hessian_matches_analytical_kernel_at_fixed_point() {
        // The joint `[fixed_log; eta]` sibling of
        // `generic_ode_eta_hessian_matches_analytical_kernel_at_fixed_eta`. The same
        // `prediction_analytical = prediction_ode / V` relationship holds here too, but *only* for
        // derivative directions that don't themselves differentiate `V` — `V` appears in the
        // analytical kernel's own endpoint denominator (`state.central.divide(&v)`), so any
        // derivative *in the V-direction* picks up an extra quotient-rule term relating the two
        // kernels' Hessians differently. This test therefore compares only the `[CL; eta]`
        // sub-block (value, gradient, and the CL/CL, CL/eta, eta/eta Hessian entries), which is
        // exactly where that extra term vanishes, and leaves the V-direction to the eta-only test's
        // scalar closed-form/finite-difference cross-check (which never differentiates V at all).
        let cl = 4.0;
        let v = 20.0;
        let ode_plan = one_compartment_generic_ode_model(cl, v);
        let analytical_plan = one_compartment_analytical_model(cl, v);
        let subject = bolus_then_observations(100.0, &[0.5, 1.0, 2.0, 4.0]);
        let eta = vec![0.15];

        let cl_index = ode_plan
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        assert_eq!(
            analytical_plan
                .fixed_parameter_ids
                .iter()
                .position(|id| id.0 == "CL")
                .unwrap(),
            cl_index,
            "both fixtures must declare fixed effects in the same order"
        );
        let eta_index = ode_plan.fixed_parameter_ids.len();

        let ode_sensitivities = simulate_subject_with_joint_second_order_sensitivities(
            &ode_plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let analytical_sensitivities =
            crate::simulate_subject_with_joint_second_order_sensitivities(
                &analytical_plan,
                &subject,
                &eta,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
        assert_eq!(ode_sensitivities.len(), analytical_sensitivities.len());

        for (ode, analytical) in ode_sensitivities
            .iter()
            .zip(analytical_sensitivities.iter())
        {
            let pscale = analytical.prediction.prediction.abs().max(1.0);
            assert!(
                (ode.prediction.prediction / v - analytical.prediction.prediction).abs() / pscale
                    < 1e-6
            );

            for &i in &[cl_index, eta_index] {
                let gscale = analytical.gradient[i].abs().max(1.0);
                assert!(
                    (ode.gradient[i] / v - analytical.gradient[i]).abs() / gscale < 1e-5,
                    "index {i}: ode/v={} analytical={}",
                    ode.gradient[i] / v,
                    analytical.gradient[i]
                );
            }
            for &i in &[cl_index, eta_index] {
                for &j in &[cl_index, eta_index] {
                    let hscale = analytical.hessian[i][j].abs().max(1.0);
                    assert!(
                        (ode.hessian[i][j] / v - analytical.hessian[i][j]).abs() / hscale < 1e-4,
                        "index ({i},{j}): ode/v={} analytical={}",
                        ode.hessian[i][j] / v,
                        analytical.hessian[i][j]
                    );
                }
            }
        }
    }

    /// Issue #145 phase 3B.2: `solve_ode_segment_second_order`/`_higher_order` validate
    /// `dt < 0.0` ("events are not time ordered") *before* the `match method` branch that
    /// dispatches to `Rodas4Jet` — this is a compiled `SubjectEvents` can never actually trigger
    /// (`compile_events` sorts by time), so the only way to exercise it is a direct call with a
    /// `target` earlier than `state.time`, exactly as this test does. Confirms `Rodas4Jet`
    /// inherits the same `MantraError::Validation` every other method gets, not a jet-valued
    /// bypass or a panic.
    #[test]
    fn generic_ode_rodas4_jet_rejects_out_of_order_events_like_every_other_method() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let ode = generic_ode_kernel(&plan).unwrap();
        let eta = vec![0.15];

        let (fixed2, random2) = seed_joint_second_order(&plan, &eta);
        let state2 = OdeStateSecondOrder {
            compartments: vec![SecondOrderDual {
                value: 0.0,
                gradient: fixed2
                    .values()
                    .next()
                    .map_or(vec![], |v| vec![0.0; v.gradient.len()]),
                hessian: fixed2
                    .values()
                    .next()
                    .map_or(mantra_model::FlatSquare::zeros(0), |v| {
                        mantra_model::FlatSquare::zeros(v.gradient.len())
                    }),
            }],
            infusion_rates: vec![0.0; 1],
            transit_history: Vec::new(),
            time: 1.0,
        };
        let plan_rc = Rc::new(plan.clone());
        let err = solve_ode_segment_second_order(
            ode,
            &plan_rc,
            &state2,
            0.5, // target < state2.time
            &fixed2,
            &random2,
            GenericOdeSolverMethod::Rodas4Jet,
            Integration::of(&GenericOdeSolverPolicy::default()).unwrap(),
            telemetry::SolveOrder::Second,
            &BTreeMap::new(),
        )
        .expect_err("out-of-order target should be rejected");
        assert!(matches!(err, MantraError::Validation(_)), "got {err:?}");

        let (fixed4, random4) =
            seed_joint_higher_order_through_directed(&plan, &eta, 4, GradingPolicy::Dense, None);
        let dimension4 = fixed4.values().next().unwrap().d1.len();
        let state4 = OdeStateHigherOrder {
            compartments: vec![HigherOrderDual::constant(0.0, dimension4)],
            infusion_rates: vec![0.0; 1],
            transit_history: Vec::new(),
            time: 1.0,
        };
        let err = solve_ode_segment_higher_order(
            ode,
            &plan_rc,
            &state4,
            0.5,
            &fixed4,
            &random4,
            GenericOdeSolverMethod::Rodas4Jet,
            Integration::of(&GenericOdeSolverPolicy::default()).unwrap(),
            &BTreeMap::new(),
        )
        .expect_err("out-of-order target should be rejected");
        assert!(matches!(err, MantraError::Validation(_)), "got {err:?}");
    }

    /// Issue #145 phase 2A: `ForwardValue` (order 1) is a `DualNumber` too, so
    /// `drive_rodas4_jet_run` works unmodified at `first_order` — this is the cross-check
    /// proving the `ode.rs` wiring (not just the generic stepper) is correct at that order,
    /// mirroring `generic_ode_rodas4_jet_second_order_matches_bdf_and_rodas4` one order down.
    #[test]
    fn generic_ode_rodas4_jet_first_order_matches_bdf_and_rodas4() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let subject = bolus_then_observations(100.0, &[0.5, 1.0, 2.0, 4.0]);
        let eta = vec![0.3];

        let bdf = crate::simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let rodas4 = crate::simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy {
                first_order: GenericOdeSolverMethod::Rodas4,
                ..Default::default()
            },
        )
        .unwrap();
        let rodas4_jet = crate::simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy {
                first_order: GenericOdeSolverMethod::Rodas4Jet,
                ..Default::default()
            },
        )
        .unwrap();

        for ((b, r), j) in bdf.iter().zip(&rodas4).zip(&rodas4_jet) {
            let scale = |x: f64| x.abs().max(1.0);
            assert!(
                (j.prediction.prediction - b.prediction.prediction).abs()
                    / scale(b.prediction.prediction)
                    < 1e-5
            );
            assert!(
                (j.prediction.prediction - r.prediction.prediction).abs()
                    / scale(r.prediction.prediction)
                    < 1e-8
            );
            for (jd, bd) in j
                .fixed_log_derivatives
                .iter()
                .chain(&j.eta_derivatives)
                .zip(b.fixed_log_derivatives.iter().chain(&b.eta_derivatives))
            {
                assert!((jd - bd).abs() / scale(*bd) < 1e-4);
            }
        }
    }

    /// Issue #145 phase 1: cross-checks the jet-valued Rodas4 prototype against both the
    /// production default (`bdf`) and the existing widened-`f64` `Rodas4` on the same linear
    /// one-compartment `generic_ode` fixture the rest of this module already validates the
    /// widened-system solvers against. Fails an implementation that silently drops the stage
    /// matrix's own parameter/eta derivative dependence (the failure mode the issue calls out for
    /// a naive jet-valued Jacobian), since every retained derivative order is checked, not just
    /// the predicted value.
    #[test]
    fn generic_ode_rodas4_jet_second_order_matches_bdf_and_rodas4() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let subject = bolus_then_observations(100.0, &[0.5, 1.0, 2.0, 4.0]);
        let eta = vec![0.3];

        let bdf = simulate_subject_with_second_order_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let rodas4 = simulate_subject_with_second_order_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy {
                second_order: GenericOdeSolverMethod::Rodas4,
                ..Default::default()
            },
        )
        .unwrap();
        let rodas4_jet = simulate_subject_with_second_order_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy {
                second_order: GenericOdeSolverMethod::Rodas4Jet,
                ..Default::default()
            },
        )
        .unwrap();

        for ((b, r), j) in bdf.iter().zip(&rodas4).zip(&rodas4_jet) {
            let scale = |x: f64| x.abs().max(1.0);
            assert!(
                (j.prediction.prediction - b.prediction.prediction).abs()
                    / scale(b.prediction.prediction)
                    < 1e-5
            );
            assert!(
                (j.prediction.prediction - r.prediction.prediction).abs()
                    / scale(r.prediction.prediction)
                    < 1e-8
            );
            assert!(
                (j.eta_gradient[0] - b.eta_gradient[0]).abs() / scale(b.eta_gradient[0]) < 1e-4
            );
            assert!(
                (j.eta_hessian[0][0] - b.eta_hessian[0][0]).abs() / scale(b.eta_hessian[0][0])
                    < 1e-3
            );
        }
    }

    /// The `HigherOrderDual` sibling of
    /// `generic_ode_rodas4_jet_second_order_matches_bdf_and_rodas4`, checking every retained
    /// derivative order (value through fourth) instead of just value/gradient/Hessian.
    #[test]
    fn generic_ode_rodas4_jet_higher_order_matches_bdf() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let subject = bolus_then_observations(100.0, &[0.5, 1.0, 2.0, 4.0]);
        let eta = vec![0.15];

        let bdf = crate::simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            &subject,
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let rodas4_jet = crate::simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            &subject,
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy {
                higher_order: GenericOdeSolverMethod::Rodas4Jet,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(bdf.len(), rodas4_jet.len());

        let dimension = plan.fixed_parameter_ids.len() + 1;
        for (b, j) in bdf.iter().zip(&rodas4_jet) {
            let scale = |x: f64| x.abs().max(1.0);
            assert!((j.dual.value - b.dual.value).abs() / scale(b.dual.value) < 1e-5);
            for i in 0..dimension {
                assert!((j.dual.d1[i] - b.dual.d1[i]).abs() / scale(b.dual.d1[i]) < 1e-4);
            }
            for i in 0..dimension {
                for k in 0..dimension {
                    assert!(
                        (j.dual.d2[i][k] - b.dual.d2[i][k]).abs() / scale(b.dual.d2[i][k]) < 1e-3
                    );
                }
            }
        }
    }

    /// Issue #145 phase 2B (decision-gate Q3): calls `crate::rodas4_jet::drive_rodas4_jet_run`
    /// directly (not through `ode.rs`'s call sites, whose `rtol`/`atol` are hardcoded constants)
    /// across four tightening tolerance points, comparing every retained derivative order against
    /// the independent closed-form analytical one-compartment kernel at each point. Makes the
    /// "converges as tolerance tightens, does not claim continuous-flow bitwise equivalence"
    /// qualification in `validation/rodas4_jet_comparison/README.md` a tested claim: fails an
    /// implementation whose discrete-trajectory derivative error does not shrink (or hold) as the
    /// step-size controller is tightened, which a mere single-tolerance cross-check (the other
    /// `generic_ode_rodas4_jet_*` tests) cannot distinguish from a systematic bug that happens to
    /// agree with `bdf` at one specific tolerance.
    #[test]
    fn generic_ode_rodas4_jet_higher_order_converges_to_analytical_kernel_as_tolerance_tightens() {
        let cl = 4.0;
        let v = 20.0;
        let ode_plan = one_compartment_generic_ode_model(cl, v);
        let analytical_plan = one_compartment_analytical_model(cl, v);
        let subject = bolus_then_observations(100.0, &[0.5, 1.0, 2.0, 4.0]);
        let eta = vec![0.15];
        let dose = 100.0;

        let cl_index = ode_plan
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        let eta_index = ode_plan.fixed_parameter_ids.len();
        let directions = [cl_index, eta_index];

        let analytical = crate::simulate_subject_with_joint_higher_order_sensitivities(
            &analytical_plan,
            &subject,
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        let ode = generic_ode_kernel(&ode_plan).unwrap();
        let dosed_compartment = ode.dosing.dosed_compartment();
        let dose_index = ode
            .compartments
            .iter()
            .position(|id| *id == *dosed_compartment)
            .unwrap();
        let targets = [0.5, 1.0, 2.0, 4.0];

        let tolerances = [(1e-6, 1e-8), (1e-8, 1e-10), (1e-10, 1e-12), (1e-12, 1e-14)];
        let mut errors = Vec::with_capacity(tolerances.len());
        for &(rtol, atol) in &tolerances {
            let (fixed, random) = seed_joint_higher_order_through_directed(
                &ode_plan,
                &eta,
                4,
                GradingPolicy::Dense,
                None,
            );
            let dimension = fixed.values().next().unwrap().d1.len();
            let mut y0 = vec![HigherOrderDual::constant(0.0, dimension); ode.compartments.len()];
            y0[dose_index] = y0[dose_index].add(&HigherOrderDual::constant(dose, dimension));

            let results = crate::rodas4_jet::drive_rodas4_jet_run(
                &ode_plan,
                &ode.compartments,
                &fixed,
                &random,
                &BTreeMap::new(),
                &[0.0; 1],
                y0,
                0.0,
                &targets,
                rtol,
                &vec![atol; ode.compartments.len()],
                crate::telemetry::SolveOrder::Higher,
                GENERIC_ODE_STEP_BUDGET,
            )
            .unwrap();

            let scale = |x: f64| x.abs().max(1.0);
            let mut max_error: f64 = 0.0;
            for (state, oracle) in results.iter().zip(&analytical) {
                let dual = &state[0];
                max_error = max_error
                    .max((dual.value / v - oracle.dual.value).abs() / scale(oracle.dual.value));
                for &i in &directions {
                    max_error = max_error
                        .max((dual.d1[i] / v - oracle.dual.d1[i]).abs() / scale(oracle.dual.d1[i]));
                }
                for &i in &directions {
                    for &j in &directions {
                        max_error = max_error.max(
                            (dual.d2[i][j] / v - oracle.dual.d2[i][j]).abs()
                                / scale(oracle.dual.d2[i][j]),
                        );
                    }
                }
            }
            errors.push(max_error);
        }

        for window in errors.windows(2) {
            assert!(
                window[1] <= window[0] * 1.5,
                "error did not shrink/hold as tolerance tightened: {errors:?}"
            );
        }
        assert!(
            *errors.last().unwrap() < 1e-6,
            "tightest-tolerance error {:e} not below the convergence floor: {errors:?}",
            errors.last().unwrap()
        );

        // `validation/rodas4_jet_comparison/README.md` renders this table from the report
        // (`just rodas4-jet-convergence`); with the variable unset the test only asserts.
        if let Ok(directory) = std::env::var("MANTRA_RODAS4_JET_REPORT_DIR") {
            let rows: Vec<serde_json::Value> = tolerances
                .iter()
                .zip(&errors)
                .map(|(&(rtol, atol), &error)| {
                    serde_json::json!({
                        "rtol": rtol, "atol": atol, "max_abs_relative_error": error,
                    })
                })
                .collect();
            let mut report = serde_json::json!({
                "issue": 145,
                "table": "tolerance_convergence",
                "oracle": "analytical one-compartment kernel",
                "derivative_orders": "value, gradient and Hessian, directed at CL and eta",
                "scaled_by": "max(1, |oracle|)",
                "rows": rows,
            });
            crate::evidence_provenance::stamp(
                &mut report,
                &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
            );
            let directory = std::path::Path::new(&directory);
            std::fs::create_dir_all(directory).unwrap();
            std::fs::write(
                directory.join("rodas4_jet_tolerance_convergence.json"),
                serde_json::to_string_pretty(&report).unwrap() + "\n",
            )
            .unwrap();
        }
    }

    /// Issue #145 phase 2C (decision-gate Q2/Q5's independent-oracle scope limit): validates
    /// `rodas4_jet` against a *closed-form* stiff linear-system oracle
    /// (`matrix_exponential::TransferMatrix`/`matrix_exp`, an algorithmically independent
    /// production module per AGENTS.md), not another numerically-integrated comparison like
    /// every other fixture in this spike (`bdf`/`rodas4` cross-checks). Widely separated rates
    /// (`k_ab`/`k_b_elim` differ 100x) make this a genuinely stiff physical system, unlike
    /// `mm_stiff`'s nonlinear-but-not-stiff-by-eigenvalue-separation timescale transition.
    #[test]
    fn generic_ode_rodas4_jet_matches_matrix_exponential_oracle_on_stiff_linear_system() {
        let k_ab = 50.0;
        let k_b_elim = 0.5;
        let eta: Vec<f64> = vec![0.15];
        let dose = 100.0;
        let k_ab_individual = k_ab * math::exp(eta[0]);

        let plan = stiff_linear_generic_ode_model(k_ab, k_b_elim);
        let ode = generic_ode_kernel(&plan).unwrap();
        let dosed_compartment = ode.dosing.dosed_compartment();
        let dose_index = ode
            .compartments
            .iter()
            .position(|id| *id == *dosed_compartment)
            .unwrap();

        let (fixed, random) =
            seed_joint_higher_order_through_directed(&plan, &eta, 4, GradingPolicy::Dense, None);
        let dimension = fixed.values().next().unwrap().d1.len();
        let mut y0 = vec![HigherOrderDual::constant(0.0, dimension); ode.compartments.len()];
        y0[dose_index] = y0[dose_index].add(&HigherOrderDual::constant(dose, dimension));

        let targets = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0];
        let results = crate::rodas4_jet::drive_rodas4_jet_run(
            &plan,
            &ode.compartments,
            &fixed,
            &random,
            &BTreeMap::new(),
            &[0.0; 1],
            y0,
            0.0,
            &targets,
            1e-10,
            &vec![1e-12; ode.compartments.len()],
            crate::telemetry::SolveOrder::Higher,
            GENERIC_ODE_STEP_BUDGET,
        )
        .unwrap();

        // Independent closed-form oracle: x(t) = exp(K*t) * x(0), K built from the *same*
        // individual rate the generic_ode model's own individual-parameter expression computes,
        // via a standalone `TransferMatrix` (never `generic_ode`'s tape/Rodas4 machinery).
        let transfer_matrix = crate::matrix_exponential::TransferMatrix::new(
            vec!["A".into(), "B".into()],
            vec![(0, 1, k_ab_individual)],
            vec![(1, k_b_elim)],
        )
        .unwrap();
        let mut x0 = nalgebra::DMatrix::<f64>::zeros(2, 1);
        x0[(0, 0)] = dose;

        for (state, &t) in results.iter().zip(&targets) {
            let phi =
                crate::matrix_exponential::matrix_exp(&(&transfer_matrix.matrix * t)).unwrap();
            let oracle = &phi * &x0;
            let scale = |x: f64| x.abs().max(1.0);
            for (compartment, oracle_value) in state.iter().zip(oracle.iter()) {
                assert!(
                    (compartment.value - oracle_value).abs() / scale(*oracle_value) < 1e-6,
                    "t={t}: rodas4_jet={} oracle={oracle_value}",
                    compartment.value
                );
            }
        }
    }

    #[test]
    fn generic_ode_joint_higher_order_dual_matches_analytical_kernel_at_fixed_point() {
        // The `HigherOrderDual` (third-/fourth-order, issue #30 milestone 3) sibling of
        // `generic_ode_joint_second_order_hessian_matches_analytical_kernel_at_fixed_point` — same
        // `[CL; eta]` sub-block restriction, same `/ v` scaling rationale (`V`'s own direction is
        // left out because the analytical kernel's endpoint divides by it).
        let cl = 4.0;
        let v = 20.0;
        let ode_plan = one_compartment_generic_ode_model(cl, v);
        let analytical_plan = one_compartment_analytical_model(cl, v);
        let subject = bolus_then_observations(100.0, &[0.5, 1.0, 2.0, 4.0]);
        let eta = vec![0.15];

        let cl_index = ode_plan
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        let eta_index = ode_plan.fixed_parameter_ids.len();
        let directions = [cl_index, eta_index];

        let ode_sensitivities = crate::simulate_subject_with_joint_higher_order_sensitivities(
            &ode_plan,
            &subject,
            &eta,
            GradingPolicy::Dense,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let analytical_sensitivities =
            crate::simulate_subject_with_joint_higher_order_sensitivities(
                &analytical_plan,
                &subject,
                &eta,
                GradingPolicy::Dense,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
        assert_eq!(ode_sensitivities.len(), analytical_sensitivities.len());

        for (ode, analytical) in ode_sensitivities
            .iter()
            .zip(analytical_sensitivities.iter())
        {
            let scale = |x: f64| x.abs().max(1.0);

            assert!(
                (ode.dual.value / v - analytical.dual.value).abs() / scale(analytical.dual.value)
                    < 1e-6
            );
            for &i in &directions {
                assert!(
                    (ode.dual.d1[i] / v - analytical.dual.d1[i]).abs()
                        / scale(analytical.dual.d1[i])
                        < 1e-5
                );
            }
            for &i in &directions {
                for &j in &directions {
                    assert!(
                        (ode.dual.d2[i][j] / v - analytical.dual.d2[i][j]).abs()
                            / scale(analytical.dual.d2[i][j])
                            < 1e-4,
                        "d2[{i}][{j}]: ode/v={} analytical={}",
                        ode.dual.d2[i][j] / v,
                        analytical.dual.d2[i][j]
                    );
                }
            }
            for &i in &directions {
                for &j in &directions {
                    for &k in &directions {
                        assert!(
                            (ode.dual.d3[[i, j, k]] / v - analytical.dual.d3[[i, j, k]]).abs()
                                / scale(analytical.dual.d3[[i, j, k]])
                                < 1e-3,
                            "d3[{i}][{j}][{k}]: ode/v={} analytical={}",
                            ode.dual.d3[[i, j, k]] / v,
                            analytical.dual.d3[[i, j, k]]
                        );
                    }
                }
            }
            for &i in &directions {
                for &j in &directions {
                    for &k in &directions {
                        for &l in &directions {
                            assert!(
                                (ode.dual.d4[[i, j, k, l]] / v - analytical.dual.d4[[i, j, k, l]])
                                    .abs()
                                    / scale(analytical.dual.d4[[i, j, k, l]])
                                    < 1e-2,
                                "d4[{i}][{j}][{k}][{l}]: ode/v={} analytical={}",
                                ode.dual.d4[[i, j, k, l]] / v,
                                analytical.dual.d4[[i, j, k, l]]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn generic_ode_eta_hessian_matches_closed_form_and_finite_difference() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let subject = bolus_then_observations(dose, &times);
        let eta = vec![0.3];

        let sensitivities = simulate_subject_with_second_order_sensitivities(
            &plan,
            &subject,
            &eta,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(sensitivities.len(), times.len());

        // Closed form: pred(eta) = Dose * exp(-k(eta)), k(eta) = (CL/V) * exp(eta) * t, so
        // k'(eta) = k(eta) and d(pred)/deta = -pred*k, d2(pred)/deta2 = pred*k*(k-1).
        for (sensitivity, &t) in sensitivities.iter().zip(times.iter()) {
            let k = (cl / v) * math::exp(eta[0]) * t;
            let pred = sensitivity.prediction.prediction;

            let expected_gradient = -pred * k;
            let got_gradient = sensitivity.eta_gradient[0];
            let gscale = expected_gradient.abs().max(1.0);
            assert!(
                (got_gradient - expected_gradient).abs() / gscale < 1e-6,
                "t={t}: gradient got={got_gradient} expected={expected_gradient}"
            );

            let expected_hessian = pred * k * (k - 1.0);
            let got_hessian = sensitivity.eta_hessian[0][0];
            let hscale = expected_hessian.abs().max(1.0);
            assert!(
                (got_hessian - expected_hessian).abs() / hscale < 1e-6,
                "t={t}: hessian got={got_hessian} expected={expected_hessian}"
            );
        }

        // Central finite-difference cross-check: differencing the exact first-order eta-gradient
        // (`simulate_subject_with_sensitivities`, an independent code path — diffsol's own native
        // `rhs_sens_implicit`/`bdf_sens` first-order machinery — from the augmented second-order
        // solve under test) estimates the Hessian, mirroring
        // `generic_ode_bolus_matches_closed_form_and_finite_difference_sensitivities`'s own
        // value-vs-gradient finite-difference pattern one order up.
        let h = 1e-4;
        let plus = simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &[eta[0] + h],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let minus = simulate_subject_with_sensitivities(
            &plan,
            &subject,
            &[eta[0] - h],
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        for ((sensitivity, plus), minus) in sensitivities.iter().zip(plus.iter()).zip(minus.iter())
        {
            let fd = (plus.eta_derivatives[0] - minus.eta_derivatives[0]) / (2.0 * h);
            let exact = sensitivity.eta_hessian[0][0];
            let scale = exact.abs().max(1.0);
            assert!((fd - exact).abs() / scale < 1e-4, "fd={fd} exact={exact}");
        }
    }

    /// Regression coverage for issue #124: a maximal run of observation records after one bolus
    /// must be integrated as ONE `bdf_sens` solve, not `times.len()` independent per-record
    /// restarts. This is the bar `validation/README.md` sets for a scientific-kernel test — a
    /// value-level closed-form check (like the tests above) would still pass under a plausible
    /// wrong implementation that reverted to per-record solving; only counting solves catches that.
    #[test]
    fn generic_ode_first_order_batches_an_observation_run_into_one_solve() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let subject = bolus_then_observations(dose, &times);
        let eta = vec![0.0];

        let (result, recorder) = crate::telemetry::record(|| {
            simulate_subject_with_sensitivities(
                &plan,
                &subject,
                &eta,
                mantra_model::GenericOdeSolverPolicy {
                    backend: mantra_model::GenericOdeBackendChoice::Integrator,
                    ..mantra_model::GenericOdeSolverPolicy::default()
                },
            )
        });
        let snapshot = recorder.snapshot();
        result.unwrap();

        let first_order = snapshot
            .by_order
            .iter()
            .find(|order| order.order == "first")
            .expect("telemetry always reports every SolveOrder");
        assert_eq!(
            first_order.solves,
            1,
            "one bolus followed by {} observations should batch into a single bdf_sens solve, \
             got {} solves",
            times.len(),
            first_order.solves
        );
        assert_eq!(first_order.segment_targets, times.len() as u64);
    }

    /// Issue #256, gate D stage 3: the batched sensitivity columns are the width-1 `sens` closure's output bit for bit, and a
    /// direction that is not exactly a unit vector is left to the width-1 path.
    #[test]
    fn first_order_sens_columns_equal_the_width_one_passes_bitwise() {
        let plan = Rc::new(one_compartment_generic_ode_model_real_cl(4.0, 20.0));
        let eta = vec![0.0];
        let (fixed_seed, random_seed) = plan.seed_fixed_and_random(&eta);
        let d = fixed_seed.values().next().unwrap().derivatives.len();
        let coordinate_of = plan.coordinate_index();
        let fixed_values: BTreeMap<SemanticId, f64> = fixed_seed
            .iter()
            .map(|(id, v)| (id.clone(), v.value))
            .collect();
        let random_values: BTreeMap<SemanticId, f64> = random_seed
            .iter()
            .map(|(id, v)| (id.clone(), v.value))
            .collect();
        let chart: BTreeMap<SemanticId, f64> = plan
            .model
            .parameters
            .iter()
            .map(|p| (p.id.clone(), p.domain.coordinate_derivatives(p.value).0))
            .collect();
        let compartments: Vec<SemanticId> = plan
            .kernel
            .compartment_names()
            .into_iter()
            .map(SemanticId)
            .collect();
        let n = compartments.len();
        let columns = FirstOrderSensColumns::new(
            &plan,
            &compartments,
            &fixed_values,
            &random_values,
            &coordinate_of,
            &chart,
            &BTreeMap::new(),
            d,
            false,
        );
        let direction = |j: usize, value: f64| {
            let mut v = V::zeros(d, Default::default());
            v.set_index(j, value);
            v
        };
        // The width-1 reference, written out as the `sens` closure computes it.
        let reference = |x: f64, j: usize| -> Vec<u64> {
            let v = direction(j, 1.0);
            let fixed: BTreeMap<SemanticId, ForwardValue> = fixed_values
                .iter()
                .map(|(id, value)| {
                    let seed = coordinate_of
                        .get(id)
                        .map_or(0.0, |&idx| v[idx] * chart.get(id).copied().unwrap_or(1.0));
                    (
                        id.clone(),
                        ForwardValue {
                            value: *value,
                            derivatives: vec![seed],
                        },
                    )
                })
                .collect();
            let random: BTreeMap<SemanticId, ForwardValue> = random_values
                .iter()
                .map(|(id, value)| {
                    let seed = coordinate_of.get(id).map_or(0.0, |&idx| v[idx]);
                    (
                        id.clone(),
                        ForwardValue {
                            value: *value,
                            derivatives: vec![seed],
                        },
                    )
                })
                .collect();
            let state: BTreeMap<SemanticId, ForwardValue> = compartments
                .iter()
                .map(|id| (id.clone(), ForwardValue::constant(x, 1)))
                .collect();
            let mut scratch = Vec::new();
            plan.ode_tape_forward(&fixed, &random, &state, &mut scratch)
                .unwrap();
            (0..n)
                .map(|i| plan.ode_tape_compartment(&scratch, i).unwrap().derivatives[0].to_bits())
                .collect()
        };
        for x_value in [3.7, 0.25, 11.0] {
            let mut x = V::zeros(n, Default::default());
            x.set_index(0, x_value);
            for j in 0..d {
                let mut y = V::zeros(n, Default::default());
                assert!(columns.try_column(&x, &direction(j, 1.0), &mut y));
                let got: Vec<u64> = (0..n).map(|i| y[i].to_bits()).collect();
                assert_eq!(got, reference(x_value, j), "x = {x_value}, column {j}");
            }
        }
        let mut x = V::zeros(n, Default::default());
        x.set_index(0, 3.7);
        let mut y = V::zeros(n, Default::default());
        assert!(
            !columns.try_column(&x, &direction(0, 2.0), &mut y),
            "scaled direction"
        );
        assert!(
            !columns.try_column(&x, &V::zeros(d, Default::default()), &mut y),
            "zero direction"
        );
        let mut two = direction(0, 1.0);
        two.set_index(d - 1, 1.0);
        assert!(!columns.try_column(&x, &two, &mut y), "two nonzero entries");
    }

    /// Issue #256: the sensitivity columns' tape pass runs over `FirstOrderFixed` with indexed leaves when it can, and the Jacobian,
    /// the columns and the finiteness flag it caches are the bits of the `ForwardValue` pass, for a one- and a two-compartment
    /// system. A state the tape cannot evaluate (`NaN` here) leaves both passes `Failed`, so every column falls back to the width-1
    /// path exactly as before.
    #[test]
    fn fixed_first_order_pass_caches_the_dynamic_pass_bits() {
        let plans = [
            Rc::new(one_compartment_generic_ode_model_real_cl(4.0, 20.0)),
            Rc::new(stiff_linear_generic_ode_model(30.0, 0.7)),
        ];
        for plan in plans {
            let eta = vec![0.0; plan.eta_ids.len()];
            let (fixed_seed, random_seed) = plan.seed_fixed_and_random(&eta);
            let d = fixed_seed.values().next().unwrap().derivatives.len();
            let coordinate_of = plan.coordinate_index();
            let fixed_values: BTreeMap<SemanticId, f64> = fixed_seed
                .iter()
                .map(|(id, v)| (id.clone(), v.value))
                .collect();
            let random_values: BTreeMap<SemanticId, f64> = random_seed
                .iter()
                .map(|(id, v)| (id.clone(), v.value))
                .collect();
            let chart: BTreeMap<SemanticId, f64> = plan
                .model
                .parameters
                .iter()
                .map(|p| (p.id.clone(), p.domain.coordinate_derivatives(p.value).0))
                .collect();
            let compartments: Vec<SemanticId> = plan
                .kernel
                .compartment_names()
                .into_iter()
                .map(SemanticId)
                .collect();
            let n = compartments.len();
            let make = |allow_fixed: bool| {
                FirstOrderSensColumns::build(
                    &plan,
                    &compartments,
                    &fixed_values,
                    &random_values,
                    &coordinate_of,
                    &chart,
                    &BTreeMap::new(),
                    d,
                    false,
                    allow_fixed,
                )
            };
            let (fixed_pass, dynamic_pass) = (make(true), make(false));
            assert_eq!(
                fixed_pass.pass.fixed_width(),
                Some(n + d),
                "n = {n}: the fixed pass applies"
            );
            assert_eq!(dynamic_pass.pass.fixed_width(), None);
            let bits = |v: &[f64]| v.iter().map(|e| e.to_bits()).collect::<Vec<_>>();
            for (a, b) in [(3.7, 0.4), (0.25, 1.9), (11.0, 0.0), (1e-3, 2.5)] {
                let mut x = V::zeros(n, Default::default());
                x.set_index(0, a);
                if n > 1 {
                    x.set_index(1, b);
                }
                let (f, g) = (fixed_pass.at_state(&x), dynamic_pass.at_state(&x));
                assert!(
                    matches!(f.state, SensColumnsState::Columns),
                    "n = {n} at {a}, {b}"
                );
                assert!(matches!(g.state, SensColumnsState::Columns));
                assert_eq!(
                    bits(&f.jacobian),
                    bits(&g.jacobian),
                    "n = {n} jacobian at {a}, {b}"
                );
                assert_eq!(
                    bits(&f.columns),
                    bits(&g.columns),
                    "n = {n} columns at {a}, {b}"
                );
                assert_eq!(f.jacobian_finite, g.jacobian_finite);
            }
            let mut bad = V::zeros(n, Default::default());
            bad.set_index(0, f64::NAN);
            assert!(matches!(
                fixed_pass.at_state(&bad).state,
                SensColumnsState::Failed
            ));
            assert!(matches!(
                dynamic_pass.at_state(&bad).state,
                SensColumnsState::Failed
            ));
        }
    }

    /// Issue #256: the fixed-width second-order right-hand side, now reading its leaves as slices in the tape's order, packs the
    /// dynamic path's bits for a one- and a two-compartment system, at several states and with a dose-compartment infusion rate.
    #[test]
    fn fixed_width_second_order_rhs_packs_the_dynamic_paths_bits() {
        for plan in [
            Rc::new(one_compartment_generic_ode_model_real_cl(4.0, 20.0)),
            Rc::new(stiff_linear_generic_ode_model(30.0, 0.7)),
        ] {
            let eta = vec![0.0; plan.eta_ids.len()];
            let (fixed, random) = plan.seed_eta_second_order(&eta, None, None, None, &[]);
            let dimension = eta.len();
            let compartments: Vec<SemanticId> = plan
                .kernel
                .compartment_names()
                .into_iter()
                .map(SemanticId)
                .collect();
            let n = compartments.len();
            let chunk_len = second_order_chunk_len(dimension);
            let fast = SecondOrderRhsEvaluator::new(&plan, &compartments, &fixed, &random);
            assert!(fast.fast.is_some(), "n = {n}: the fixed-width path applies");
            let mut dynamic = SecondOrderRhsEvaluator::new(&plan, &compartments, &fixed, &random);
            dynamic.fast = None;
            for (state, infusion) in [(3.7, 0.0), (0.25, 1.5), (11.0, 0.0)] {
                let mut x = V::zeros(n * chunk_len, Default::default());
                for i in 0..n {
                    let base = i * chunk_len;
                    x.set_index(base, state * (1.0 + 0.3 * i as f64));
                    for k in 0..chunk_len - 1 {
                        x.set_index(
                            base + 1 + k,
                            0.01 * (k as f64 + 1.0) * (1.0 + 0.1 * i as f64),
                        );
                    }
                }
                let mut a = V::zeros(n * chunk_len, Default::default());
                let mut b = V::zeros(n * chunk_len, Default::default());
                // A constant inflow into the first compartment only.
                let mut inflow = vec![0.0; n];
                inflow[0] = infusion;
                fast.evaluate(None, &inflow, dimension, chunk_len, n, &x, &mut a);
                dynamic.evaluate(None, &inflow, dimension, chunk_len, n, &x, &mut b);
                let bits = |v: &V| {
                    (0..n * chunk_len)
                        .map(|i| v[i].to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(&a), bits(&b), "n = {n}, state {state}");
            }
        }
    }

    /// Gate C (issue #256): the value slot of every compartment chunk (offset 0) keeps `atol`, every
    /// derivative slot gets `deriv_atol_factor * atol`, and a factor of 1 is the uniform vector of every
    /// earlier build. A stride error would put the loose tolerance on a value slot (or the tight one on
    /// a derivative slot) for all but the first compartment, which a first-chunk-only check would miss.
    #[test]
    fn augmented_atol_loosens_only_the_derivative_slots() {
        let tolerances = GenericOdeTolerances {
            rtol: 1e-8,
            atol: 1e-10,
            deriv_atol_factor: 1e3,
            state_atol: mantra_model::StateAtol::default(),
            step_budget: GENERIC_ODE_STEP_BUDGET,
            sensitivity_error_control: mantra_model::SensitivityErrorControl::Included,
        };
        let states: Vec<SemanticId> = ["a", "b", "c"]
            .iter()
            .map(|id| SemanticId(id.to_string()))
            .collect();
        let (chunk_len, compartments) = (6, states.len());
        let atol =
            augmented_atol(tolerances, &states, chunk_len * compartments, chunk_len).unwrap();
        assert_eq!(atol.len(), chunk_len * compartments);
        for (i, &a) in atol.iter().enumerate() {
            if i % chunk_len == 0 {
                assert_eq!(a, 1e-10, "slot {i} is a value slot");
            } else {
                assert_eq!(a, 1e-10 * 1e3, "slot {i} is a derivative slot");
            }
        }
        let uniform = augmented_atol(
            GenericOdeTolerances {
                deriv_atol_factor: 1.0,
                ..tolerances
            },
            &states,
            chunk_len * compartments,
            chunk_len,
        )
        .unwrap();
        assert!(uniform.iter().all(|&a| a == 1e-10));
        // Tightening atol moves the derivative slots with it: no absolute floor.
        let tight = augmented_atol(
            GenericOdeTolerances {
                atol: 1e-13,
                ..tolerances
            },
            &states[..1],
            chunk_len,
            chunk_len,
        )
        .unwrap();
        assert_eq!(tight[1], 1e-13 * 1e3);
        // Issue #34: a state's own tolerance covers its chunk only, value and derivative slots.
        let own = augmented_atol(
            GenericOdeTolerances {
                state_atol: mantra_model::StateAtol::new(&[("b".to_string(), 1e-6)].into()),
                ..tolerances
            },
            &states,
            chunk_len * compartments,
            chunk_len,
        )
        .unwrap();
        for (i, &a) in own.iter().enumerate() {
            let state_atol = if i / chunk_len == 1 { 1e-6 } else { 1e-10 };
            let expected = if i % chunk_len == 0 {
                state_atol
            } else {
                state_atol * 1e3
            };
            assert_eq!(a, expected, "slot {i}");
        }
        // A name that is not a state of the solve is refused, not left at the shared tolerance.
        let misspelt = GenericOdeTolerances {
            state_atol: mantra_model::StateAtol::new(&[("B".to_string(), 1e-6)].into()),
            ..tolerances
        };
        let error = augmented_atol(misspelt, &states, chunk_len * compartments, chunk_len)
            .unwrap_err()
            .to_string();
        assert!(error.contains("names 'B', which is not a state"), "{error}");
    }

    /// Issue #256, gate D stage 4: the dense Jacobian serves a unit direction with the width-1 pass's bits, any other finite
    /// direction within rounding of it, and declines a non-finite one; the sensitivity columns are the same bits as before.
    #[test]
    fn first_order_dense_jacobian_jvp_matches_the_tape() {
        let plan = Rc::new(stiff_linear_generic_ode_model(3.0, 0.7));
        let eta = vec![0.0; plan.eta_ids.len()];
        let (fixed_seed, random_seed) = plan.seed_fixed_and_random(&eta);
        let d = fixed_seed.values().next().unwrap().derivatives.len();
        let coordinate_of = plan.coordinate_index();
        let fixed_values: BTreeMap<SemanticId, f64> = fixed_seed
            .iter()
            .map(|(id, v)| (id.clone(), v.value))
            .collect();
        let random_values: BTreeMap<SemanticId, f64> = random_seed
            .iter()
            .map(|(id, v)| (id.clone(), v.value))
            .collect();
        let chart: BTreeMap<SemanticId, f64> = plan
            .model
            .parameters
            .iter()
            .map(|p| (p.id.clone(), p.domain.coordinate_derivatives(p.value).0))
            .collect();
        let compartments: Vec<SemanticId> = plan
            .kernel
            .compartment_names()
            .into_iter()
            .map(SemanticId)
            .collect();
        let n = compartments.len();
        assert!(
            n >= 2,
            "the dense product needs a Jacobian that mixes compartments"
        );
        let columns = FirstOrderSensColumns::new(
            &plan,
            &compartments,
            &fixed_values,
            &random_values,
            &coordinate_of,
            &chart,
            &BTreeMap::new(),
            d,
            false,
        );
        let fixed1: BTreeMap<SemanticId, ForwardValue> = fixed_values
            .iter()
            .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
            .collect();
        let random1: BTreeMap<SemanticId, ForwardValue> = random_values
            .iter()
            .map(|(id, value)| (id.clone(), ForwardValue::constant(*value, 1)))
            .collect();
        // The width-1 reference, written out as the `jac` closure computes it.
        let tape = |x: &V, v: &V| -> Vec<f64> {
            let state: BTreeMap<SemanticId, ForwardValue> = compartments
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    let mut leaf = ForwardValue::constant(x[i], 1);
                    leaf.derivatives[0] = v[i];
                    (id.clone(), leaf)
                })
                .collect();
            let mut scratch = Vec::new();
            plan.ode_tape_forward(&fixed1, &random1, &state, &mut scratch)
                .unwrap();
            (0..n)
                .map(|i| plan.ode_tape_compartment(&scratch, i).unwrap().derivatives[0])
                .collect()
        };
        let vector = |entries: &[f64]| {
            let mut v = V::zeros(n, Default::default());
            for (i, e) in entries.iter().enumerate() {
                v.set_index(i, *e);
            }
            v
        };
        for x_values in [[3.7, 0.4], [0.25, 6.0], [11.0, 1.5]] {
            let x = vector(&x_values);
            for k in 0..n {
                let mut e = vec![0.0; n];
                e[k] = 1.0;
                let v = vector(&e);
                let mut y = V::zeros(n, Default::default());
                assert!(columns.try_jvp(&x, &v, &mut y));
                let got: Vec<u64> = (0..n).map(|i| y[i].to_bits()).collect();
                let want: Vec<u64> = tape(&x, &v).iter().map(|f| f.to_bits()).collect();
                assert_eq!(got, want, "x = {x_values:?}, unit column {k}");
            }
            for s in [[0.3, -1.7], [2.5, 0.01], [-0.8, 0.9]] {
                let v = vector(&s);
                let mut y = V::zeros(n, Default::default());
                assert!(columns.try_jvp(&x, &v, &mut y));
                let want = tape(&x, &v);
                let scale = want.iter().fold(0.0f64, |a, w| a.max(w.abs()));
                for i in 0..n {
                    assert!(
                        (y[i] - want[i]).abs() <= 1e-13 * scale,
                        "x = {x_values:?}, s = {s:?}: {} against {}",
                        y[i],
                        want[i]
                    );
                }
            }
            let mut y = V::zeros(n, Default::default());
            assert!(!columns.try_jvp(&x, &vector(&[f64::NAN, 1.0]), &mut y));
            assert!(!columns.try_jvp(&x, &vector(&[1.0, f64::INFINITY]), &mut y));
        }
    }

    /// The `SecondOrderDual` sibling of `generic_ode_first_order_batches_an_observation_run_into_one_solve`
    /// (issue #124): `simulate_subject_with_second_order_sensitivities` has no `value_only` branch,
    /// so its entire observation run after the bolus must batch into one solve.
    #[test]
    fn generic_ode_second_order_batches_an_observation_run_into_one_solve() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let subject = bolus_then_realistic_observations(cl, v, dose, &times);
        let eta = vec![0.0];

        let (result, recorder) = crate::telemetry::record(|| {
            simulate_subject_with_second_order_sensitivities(
                &plan,
                &subject,
                &eta,
                mantra_model::GenericOdeSolverPolicy {
                    backend: mantra_model::GenericOdeBackendChoice::Integrator,
                    ..mantra_model::GenericOdeSolverPolicy::default()
                },
            )
        });
        let snapshot = recorder.snapshot();
        result.unwrap();

        let second_order = snapshot
            .by_order
            .iter()
            .find(|order| order.order == "second")
            .expect("telemetry always reports every SolveOrder");
        assert_eq!(
            second_order.solves,
            1,
            "one bolus followed by {} observations should batch into a single augmented solve, \
             got {} solves",
            times.len(),
            second_order.solves
        );
        assert_eq!(second_order.segment_targets, times.len() as u64);
    }

    /// The value-only sibling of `generic_ode_first_order_batches_an_observation_run_into_one_solve`
    /// (issue #126): `crate::simulate_subject` routes every `GenericOde` subject through
    /// `simulate_subject_ode_forward(..., value_only: true)`, so its observation run after the
    /// bolus must batch into one solve exactly like the sensitivity-computing branches already do
    /// (#124).
    #[test]
    fn generic_ode_value_only_batches_an_observation_run_into_one_solve() {
        let cl = 4.0;
        let v = 20.0;
        let plan = one_compartment_generic_ode_model(cl, v);
        let dose = 100.0;
        let times = [0.5, 1.0, 2.0, 4.0, 8.0];
        let subject = bolus_then_observations(dose, &times);
        let eta = vec![0.0];

        let (result, recorder) = crate::telemetry::record(|| {
            simulate_subject(
                &plan,
                &subject,
                &eta,
                mantra_model::GenericOdeSolverPolicy {
                    backend: mantra_model::GenericOdeBackendChoice::Integrator,
                    ..mantra_model::GenericOdeSolverPolicy::default()
                },
            )
        });
        let snapshot = recorder.snapshot();
        result.unwrap();

        let value = snapshot
            .by_order
            .iter()
            .find(|order| order.order == "value")
            .expect("telemetry always reports every SolveOrder");
        assert_eq!(
            value.solves,
            1,
            "one bolus followed by {} observations should batch into a single value-only solve, \
             got {} solves",
            times.len(),
            value.solves
        );
        assert_eq!(value.segment_targets, times.len() as u64);
    }

    // Issue #137 phase 3: `classify_diffsol_error` must sort every diffsol failure family the
    // issue calls out into its own typed `OdeSolverFailureKind`, not the generic `Other` bucket a
    // substring match on the stringified error would have produced for all of these alike.
    #[test]
    fn classify_diffsol_error_sorts_singular_stage_matrix_failures() {
        use diffsol_la::error::LinearSolverError;
        for inner in [
            LinearSolverError::LuSolveFailed,
            LinearSolverError::LuNotInitialized,
            LinearSolverError::KluFailedToAnalyze,
            LinearSolverError::KluFailedToFactorize,
        ] {
            let error = diffsol::DiffsolError::LaError(diffsol::LaError::LinearSolverError(inner));
            assert_eq!(
                classify_diffsol_error(&error),
                mantra_types::OdeSolverFailureKind::SingularStageMatrix,
                "{error} should classify as SingularStageMatrix"
            );
        }
    }

    #[test]
    fn classify_diffsol_error_sorts_minimum_step_size_failures() {
        let error = diffsol::DiffsolError::OdeSolverError(
            diffsol::error::OdeSolverError::StepSizeTooSmall { time: 1.5 },
        );
        assert_eq!(
            classify_diffsol_error(&error),
            mantra_types::OdeSolverFailureKind::MinimumStepSizeReached
        );
    }

    #[test]
    fn classify_diffsol_error_sorts_nonlinear_solver_divergence() {
        let too_many_nonlinear = diffsol::DiffsolError::OdeSolverError(
            diffsol::error::OdeSolverError::TooManyNonlinearSolverFailures {
                time: 1.0,
                num_failures: 10,
            },
        );
        let too_many_error_test = diffsol::DiffsolError::OdeSolverError(
            diffsol::error::OdeSolverError::TooManyErrorTestFailures {
                time: 1.0,
                num_failures: 10,
            },
        );
        for error in [too_many_nonlinear, too_many_error_test] {
            assert_eq!(
                classify_diffsol_error(&error),
                mantra_types::OdeSolverFailureKind::NonlinearSolverDiverged,
                "{error} should classify as NonlinearSolverDiverged"
            );
        }
    }

    #[test]
    fn classify_diffsol_error_falls_back_to_other_for_unrelated_failures() {
        let error =
            diffsol::DiffsolError::OdeSolverError(diffsol::error::OdeSolverError::StateNotSet);
        assert_eq!(
            classify_diffsol_error(&error),
            mantra_types::OdeSolverFailureKind::Other
        );
    }

    #[test]
    fn ode_solver_failure_reaches_subject_error_kind_with_its_specific_kind() {
        // `classify_subject_error` (crate root) must read the typed `kind` off
        // `MantraError::OdeSolverFailure` directly rather than falling through its
        // substring-matched `Numerical(String)` arm — this is exactly what distinguishes an ODE
        // solver failure from an outer conditional-mode Newton divergence under the same
        // `SubjectErrorKind` enum.
        for kind in [
            mantra_types::OdeSolverFailureKind::SingularStageMatrix,
            mantra_types::OdeSolverFailureKind::MinimumStepSizeReached,
            mantra_types::OdeSolverFailureKind::StepBudgetExceeded,
            mantra_types::OdeSolverFailureKind::NonlinearSolverDiverged,
            mantra_types::OdeSolverFailureKind::Other,
        ] {
            let error = MantraError::OdeSolverFailure {
                kind,
                message: "contrived for this test".into(),
            };
            assert_eq!(
                crate::classify_subject_error(&error),
                crate::SubjectErrorKind::OdeSolverFailure(kind)
            );
        }
    }

    /// End-to-end: `GENERIC_ODE_STEP_BUDGET` tripping surfaces as a typed `StepBudgetExceeded`
    /// failure, not the generic `Other` bucket a plain `MantraError::Numerical` string would fall
    /// into. Forces the trip deterministically (rather than searching for a pathological fixture)
    /// by driving `drive_generic_ode_segment` with a budget-sized number of trivial steps: a
    /// `set_stop_time` far beyond what fits under `GENERIC_ODE_STEP_BUDGET` at the tiniest
    /// step size diffsol's own adaptive control will still accept for a stiff-in-the-wrong-way
    /// toy problem is impractical to construct reliably, so this test instead calls the shared
    /// step-budget bookkeeping's own error-construction path directly and checks its classification
    /// — the loop structure itself (this budget fires from `InternalTimestep`, not `TstopReached`)
    /// is already exercised by every other passing test in this module without tripping it.
    #[test]
    fn step_budget_exceeded_classifies_as_step_budget_exceeded() {
        let error = MantraError::OdeSolverFailure {
            kind: mantra_types::OdeSolverFailureKind::StepBudgetExceeded,
            message: format!(
                "generic_ode solve exceeded the {GENERIC_ODE_STEP_BUDGET}-step budget without \
                 reaching the target time"
            ),
        };
        assert_eq!(
            crate::classify_subject_error(&error),
            crate::SubjectErrorKind::OdeSolverFailure(
                mantra_types::OdeSolverFailureKind::StepBudgetExceeded
            )
        );
    }
    // ---- Issue #251: `GenericOdeSolverMethod::Auto` and the second-order default -------------------

    fn stepper_failure(kind: mantra_types::OdeSolverFailureKind) -> MantraError {
        MantraError::OdeSolverFailure {
            kind,
            message: "synthetic".into(),
        }
    }

    #[test]
    fn auto_runs_tsit45_first_and_falls_back_to_bdf_only_on_stiffness_symptoms() {
        use mantra_types::OdeSolverFailureKind as Kind;
        let attempts = std::cell::RefCell::new(Vec::new());
        let run = |failure: Option<Kind>| {
            attempts.borrow_mut().clear();
            let result = solve_with_auto_fallback(GenericOdeSolverMethod::Auto, |method| {
                attempts.borrow_mut().push(method);
                match (method, &failure) {
                    (GenericOdeSolverMethod::Tsit45, Some(kind)) => Err(stepper_failure(*kind)),
                    _ => Ok(method),
                }
            });
            (result, attempts.borrow().clone())
        };

        // A solve the explicit stepper completes never touches bdf.
        let (result, tried) = run(None);
        assert_eq!(result.unwrap(), GenericOdeSolverMethod::Tsit45);
        assert_eq!(tried, vec![GenericOdeSolverMethod::Tsit45]);

        // Both typed stiffness symptoms are retried with bdf.
        for kind in [Kind::StepBudgetExceeded, Kind::MinimumStepSizeReached] {
            let (result, tried) = run(Some(kind));
            assert_eq!(result.unwrap(), GenericOdeSolverMethod::Bdf, "{kind:?}");
            assert_eq!(
                tried,
                vec![GenericOdeSolverMethod::Tsit45, GenericOdeSolverMethod::Bdf]
            );
        }

        // Anything else is not evidence an implicit stepper would do better: it propagates, no retry.
        for kind in [
            Kind::NonlinearSolverDiverged,
            Kind::SingularStageMatrix,
            Kind::Other,
        ] {
            let (result, tried) = run(Some(kind));
            assert!(result.is_err(), "{kind:?} must propagate");
            assert_eq!(tried, vec![GenericOdeSolverMethod::Tsit45], "{kind:?}");
        }

        // An explicit method is passed through untouched, including its failure.
        let mut calls = 0;
        let explicit = solve_with_auto_fallback(GenericOdeSolverMethod::Tsit45, |method| {
            calls += 1;
            assert_eq!(method, GenericOdeSolverMethod::Tsit45);
            Err::<(), _>(stepper_failure(Kind::StepBudgetExceeded))
        });
        assert!(explicit.is_err());
        assert_eq!(calls, 1);
    }

    /// The reason `Auto` exists, against an independent oracle: the closed-form Lambert-W solution of
    /// Michaelis-Menten elimination (`mantra_reference::nonlinear_ode`, no shared code with diffsol).
    /// At the same `rtol`, the second-order solve under the shipped default must be markedly closer to
    /// it than explicit `bdf`, in the prediction, the gradient and the Hessian; under the old
    /// `bdf`-everywhere default the ratio is exactly 1.
    #[test]
    fn default_second_order_policy_is_more_accurate_than_bdf_against_the_lambert_w_oracle() {
        let plan = mm_stiff_model();
        let (vmax, km, dose) = (50.0_f64, 0.5_f64, 100.0_f64);
        // Only records while the drug is still present: from t = 2.5 on the true amount is below 1e-19
        // (under `atol`), where a relative error says nothing about either stepper.
        let times = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0];
        let subject = mm_stiff_subject(dose, &times);
        let eta = vec![0.0];

        let default_policy = GenericOdeSolverPolicy::default();
        assert_eq!(default_policy.second_order, GenericOdeSolverMethod::Auto);
        let bdf_policy = GenericOdeSolverPolicy {
            second_order: GenericOdeSolverMethod::Bdf,
            ..default_policy
        };
        let worst_errors = |policy: GenericOdeSolverPolicy| -> [f64; 3] {
            let rows = simulate_subject_with_joint_second_order_sensitivities(
                &plan, &subject, &eta, policy,
            )
            .unwrap();
            assert_eq!(rows.len(), times.len());
            let mut worst = [0.0_f64; 3];
            for (row, &t) in rows.iter().zip(&times) {
                let (a, [d_v, _], [[d_vv, _], _]) =
                    mantra_reference::nonlinear_ode::michaelis_menten_state_and_second_order_sensitivity(
                        vmax, km, dose, t,
                    );
                // Coordinate 0 is log(VMAX) (the eta enters VMAX_i = VMAX*exp(eta), so at eta = 0 it is
                // the same direction): d/dlog = VMAX d/dVMAX and d2/dlog2 = VMAX^2 d2/dVMAX2 + VMAX d/dVMAX.
                let gradient = vmax * d_v;
                let hessian = vmax * vmax * d_vv + vmax * d_v;
                let relative = |got: f64, want: f64| (got - want).abs() / want.abs().max(1e-9);
                worst[0] = worst[0].max(relative(row.prediction.prediction, a));
                worst[1] = worst[1].max(relative(row.gradient[0], gradient));
                worst[2] = worst[2].max(relative(row.hessian[0][0], hessian));
            }
            worst
        };
        let shipped = worst_errors(default_policy);
        let bdf = worst_errors(bdf_policy);
        for (name, (new, old)) in ["prediction", "gradient", "hessian"]
            .into_iter()
            .zip(shipped.into_iter().zip(bdf))
        {
            assert!(
                new < 0.25 * old,
                "{name}: default error {new:e} should be well below bdf's {old:e}"
            );
        }
    }

    /// `Auto` on a genuinely stiff system: the explicit stepper cannot finish within the step budget
    /// (so `Tsit45` alone fails with the typed symptom), and `Auto` must then return exactly what
    /// `Bdf` returns, bit for bit, rather than fail or return the explicit stepper's partial answer.
    #[test]
    fn auto_second_order_falls_back_to_bdf_bitwise_on_a_stiff_system() {
        let plan = stiff_linear_generic_ode_model(1.0e5, 0.5);
        let subject = bolus_then_observations(100.0, &[0.5, 1.0, 2.0]);
        let eta = vec![0.0];
        let with = |method: GenericOdeSolverMethod| {
            simulate_subject_with_joint_second_order_sensitivities(
                &plan,
                &subject,
                &eta,
                GenericOdeSolverPolicy {
                    second_order: method,
                    backend: mantra_model::GenericOdeBackendChoice::Integrator,
                    ..GenericOdeSolverPolicy::default()
                },
            )
        };

        let explicit = with(GenericOdeSolverMethod::Tsit45);
        assert!(
            matches!(
                explicit,
                Err(MantraError::OdeSolverFailure {
                    kind: mantra_types::OdeSolverFailureKind::StepBudgetExceeded,
                    ..
                })
            ),
            "the fixture must be stiff enough to defeat the explicit stepper, got {explicit:?}"
        );

        let bdf = with(GenericOdeSolverMethod::Bdf).unwrap();
        let auto = with(GenericOdeSolverMethod::Auto).unwrap();
        assert_eq!(auto.len(), bdf.len());
        for (a, b) in auto.iter().zip(&bdf) {
            assert_eq!(
                a.prediction.prediction.to_bits(),
                b.prediction.prediction.to_bits()
            );
            assert_eq!(a.gradient, b.gradient);
            assert_eq!(a.hessian, b.hessian);
        }
    }

    #[test]
    fn auto_is_rejected_where_a_failed_solve_cannot_be_retried() {
        let error = auto_method_unsupported();
        assert!(matches!(error, MantraError::Unsupported(_)));
        assert!(error.to_string().contains("Auto"));
    }

    /// Runs a step count over a run that is `covered(k)` of the way to one after `k` steps, until
    /// it stops the run or the run arrives; returns the step it ended on and the error, if any.
    fn counted_run(paced: bool, covered: impl Fn(usize) -> f64) -> (usize, Option<String>) {
        let _attempt = paced.then(ExplicitAttemptOfAuto::begin);
        let mut steps = StepCount::start(GENERIC_ODE_STEP_BUDGET);
        for step in 1.. {
            if covered(step) >= 1.0 {
                return (step, None);
            }
            if let Err(error) = steps.take(covered(step), 1.0) {
                return (step, Some(error.to_string()));
            }
        }
        unreachable!()
    }

    /// Issue #270: the explicit attempt of an `Auto` solve is given up when its last 250 steps say
    /// it cannot arrive inside the budget, and no other drive is judged by its pace.
    #[test]
    fn an_explicit_attempt_of_auto_is_given_up_for_its_pace_and_no_other_drive_is() {
        let budget = GENERIC_ODE_STEP_BUDGET as f64;
        let given_up = |(step, error): (usize, Option<String>)| {
            let error = error.expect("the run was not stopped");
            assert!(
                error.contains(&format!("given up after {step} steps")),
                "{error}"
            );
            step
        };
        let out_of_budget = |(step, error): (usize, Option<String>)| {
            let error = error.expect("the run was not stopped");
            assert!(error.contains("exceeded the 5000-step budget"), "{error}");
            step
        };

        // A steady pace that would need a hundred budgets: gone at the first look.
        let hopeless = |step: usize| step as f64 / (100.0 * budget);
        assert_eq!(given_up(counted_run(true, hopeless)), 250);
        assert_eq!(out_of_budget(counted_run(false, hopeless)), 5001);

        // A steady pace that would need four budgets needs `(4B - k) / (B - k)` times itself
        // after `k` steps, which passes twenty between the looks at 4,000 and 4,250.
        let slow = |step: usize| step as f64 / (4.0 * budget);
        assert_eq!(given_up(counted_run(true, slow)), 4250);
        assert_eq!(out_of_budget(counted_run(false, slow)), 5001);

        // A run that does not advance at all.
        assert_eq!(given_up(counted_run(true, |_| 0.0)), 250);

        // An attempt that starts slowly and picks up: it needs 17 times its pace at the first
        // look, less at every later one, and arrives on step 4,500 paced or not.
        let picks_up = |step: usize| (step as f64 / 4500.0).powi(2);
        assert_eq!(counted_run(true, picks_up), (4500, None));
        assert_eq!(counted_run(false, picks_up), (4500, None));
        // What the rule costs: the same curve arriving on step 4,990 needs 21 times its pace at
        // the first look and is given up, where the budget alone would have let it arrive.
        let barely = |step: usize| (step as f64 / 4990.0).powi(2);
        assert_eq!(given_up(counted_run(true, barely)), 250);
        assert_eq!(counted_run(false, barely), (4990, None));

        // No look on the budget's last step: a run one step short there may still arrive.
        let arrives_late = |step: usize| step as f64 / (budget + 1.0);
        assert_eq!(counted_run(true, arrives_late), (5001, None));
        assert_eq!(counted_run(false, arrives_late), (5001, None));
    }

    #[test]
    fn only_the_explicit_attempt_of_auto_is_marked_for_pacing() {
        let seen = std::cell::RefCell::new(Vec::new());
        let stiff = || stepper_failure(mantra_types::OdeSolverFailureKind::StepBudgetExceeded);
        let result = solve_with_auto_fallback(GenericOdeSolverMethod::Auto, |method| {
            seen.borrow_mut()
                .push((method, ExplicitAttemptOfAuto::is_running()));
            match method {
                GenericOdeSolverMethod::Tsit45 => Err(stiff()),
                _ => Ok(()),
            }
        });
        assert!(result.is_ok());
        assert_eq!(
            *seen.borrow(),
            vec![
                (GenericOdeSolverMethod::Tsit45, true),
                (GenericOdeSolverMethod::Bdf, false)
            ]
        );
        assert!(!ExplicitAttemptOfAuto::is_running());

        // `tsit45` asked for by name is not an attempt of `auto`: it keeps its whole budget.
        seen.borrow_mut().clear();
        let named = solve_with_auto_fallback(GenericOdeSolverMethod::Tsit45, |method| {
            seen.borrow_mut()
                .push((method, ExplicitAttemptOfAuto::is_running()));
            Err::<(), _>(stiff())
        });
        assert!(named.is_err());
        assert_eq!(
            *seen.borrow(),
            vec![(GenericOdeSolverMethod::Tsit45, false)]
        );
    }

    /// On a stiff system `auto` gives its explicit attempt up well inside the budget and returns
    /// what `bdf` returns; `tsit45` by name still runs its budget out.
    #[test]
    fn auto_gives_up_its_explicit_attempt_on_a_stiff_system_inside_the_budget() {
        let plan = stiff_linear_generic_ode_model(1.0e5, 0.5);
        let subject = bolus_then_observations(100.0, &[0.5, 1.0, 2.0]);
        let counted = |method: GenericOdeSolverMethod| {
            let (result, recorder) = crate::telemetry::record(|| {
                simulate_subject_with_joint_second_order_sensitivities(
                    &plan,
                    &subject,
                    &[0.0],
                    GenericOdeSolverPolicy {
                        second_order: method,
                        backend: mantra_model::GenericOdeBackendChoice::Integrator,
                        ..GenericOdeSolverPolicy::default()
                    },
                )
            });
            (result, recorder.snapshot())
        };

        let (auto, counts) = counted(GenericOdeSolverMethod::Auto);
        let (bdf, _) = counted(GenericOdeSolverMethod::Bdf);
        let (auto, bdf) = (auto.unwrap(), bdf.unwrap());
        for (a, b) in auto.iter().zip(&bdf) {
            assert_eq!(
                a.prediction.prediction.to_bits(),
                b.prediction.prediction.to_bits()
            );
            assert_eq!(a.gradient, b.gradient);
            assert_eq!(a.hessian, b.hessian);
        }
        // Two attempts: the stretch that ends at the dose finishes at once, the run after it is
        // the stiff one.
        assert_eq!(
            (
                counts.auto_explicit_attempts,
                counts.auto_explicit_fallbacks
            ),
            (2, 1)
        );
        assert_eq!(
            counts.auto_explicit_given_up_on_pace,
            counts.auto_explicit_fallbacks
        );
        // Gone at the first look, a twentieth of the budget it used to run out.
        assert_eq!(counts.auto_explicit_steps_discarded, 250);

        let (named, counts) = counted(GenericOdeSolverMethod::Tsit45);
        let error = named.unwrap_err().to_string();
        assert!(error.contains("exceeded the 5000-step budget"), "{error}");
        assert_eq!(
            (
                counts.auto_explicit_attempts,
                counts.auto_explicit_steps_discarded
            ),
            (0, 0)
        );
    }

    /// Issue #270: diffsol stops a solve past fifty Newton convergence failures counted over its
    /// whole life, and `generic_ode_solver_options` lets a solve retry as often as it may step.
    /// A stepper handed a Jacobian of zero is a fixed-point iteration: it converges only at small
    /// steps, so it fails every time the controller lengthens the step, all the way through a
    /// solve that is making progress.
    #[test]
    fn a_solve_may_retry_newton_as_often_as_it_may_step() {
        let problem = || {
            OdeBuilder::<M>::new()
                .rtol(1e-8)
                .atol(vec![1e-10])
                .rhs_implicit(
                    |x: &V, _p: &V, _t: f64, y: &mut V| y[0] = -100.0 * x[0],
                    |_x: &V, _p: &V, _t: f64, _v: &V, y: &mut V| y[0] = 0.0,
                )
                .init(|_p: &V, _t: f64, y: &mut V| y[0] = 1.0, 1)
                .build()
                .unwrap()
        };

        let as_diffsol_ships = problem();
        let mut solver = as_diffsol_ships.bdf::<LS>().unwrap();
        let stopped =
            drive_generic_ode_segment(&mut solver, GENERIC_ODE_STEP_BUDGET, 0.0, 2.0, false)
                .unwrap_err();
        assert!(
            stopped
                .to_string()
                .contains("maximum number of nonlinear solver failures"),
            "{stopped}"
        );

        let mut as_solved_here = problem();
        generic_ode_solver_options(
            &mut as_solved_here,
            GenericOdeSolverMethod::Bdf,
            GENERIC_ODE_STEP_BUDGET,
        );
        let mut solver = as_solved_here.bdf::<LS>().unwrap();
        drive_generic_ode_segment(&mut solver, GENERIC_ODE_STEP_BUDGET, 0.0, 2.0, false).unwrap();
        let statistics = solver.get_statistics();
        assert!(
            statistics.number_of_nonlinear_solver_fails > 50,
            "{} failures in {} steps",
            statistics.number_of_nonlinear_solver_fails,
            statistics.number_of_steps
        );
        // y(2) = exp(-200), far under the absolute tolerance.
        assert!(solver.state().y[0].abs() < 1e-9);
    }

    /// Issue #270: what `JetNewton` hands the solver solves the true linearisation of the packed
    /// system, `(I - c J) delta = r` with `J` the Jacobian of the packed right-hand side in every
    /// packed coordinate, and the shared block alone does not. The reference differences the
    /// packed right-hand side coordinate by coordinate and solves densely.
    #[test]
    fn the_jet_newton_factor_solves_the_true_linearisation_of_the_packed_system() {
        use crate::shared_block_solver::ExactNewton;

        let (n, dimension) = (2usize, 2usize);
        let index = Rc::new(SymmetricIndex::build(
            dimension,
            4,
            Grading::dense(),
            Grading::dense(),
        ));
        let chunk_len = index.chunk_len();
        let len = n * chunk_len;
        // f1 = q - p y1 y2 - 5 y2 and f2 = p y1 y2 - q y2 y2, with p and q the two coordinates:
        // bilinear in the state, so every derivative order of one compartment enters the other's.
        // The `5 y2` makes `d f1 / d y2` the largest entry of `f_y`, off the diagonal and unlike
        // its transpose, so the entry `c` is read off matters.
        let rhs_index = index.clone();
        let rhs: HigherOrderRhs = Rc::new(
            move |x: &HigherOrderV, _p: &HigherOrderV, _t: f64, out: &mut HigherOrderV| {
                let read = |i: usize| {
                    let chunk: Vec<f64> = (0..chunk_len).map(|k| x[i * chunk_len + k]).collect();
                    rhs_index.unpack(&chunk)
                };
                let coordinate = |value: f64, at: usize| {
                    let mut dual = HigherOrderDual::constant(value, dimension);
                    dual.d1[at] = 1.0;
                    dual
                };
                let (y1, y2) = (read(0), read(1));
                let (p, q) = (coordinate(0.7, 0), coordinate(1.3, 1));
                let bound = p.multiply(&y1).multiply(&y2);
                let f1 = q.subtract(&bound).subtract(&y2.scale(5.0));
                let f2 = bound.subtract(&q.multiply(&y2).multiply(&y2));
                for (i, f) in [f1, f2].iter().enumerate() {
                    for (k, value) in rhs_index.pack(f).into_iter().enumerate() {
                        out[i * chunk_len + k] = value;
                    }
                }
            },
        );
        let context = diffsol::FaerContext::default();
        let filled = |seed: f64| {
            let mut vector = HigherOrderV::zeros(len, context);
            for k in 0..len {
                vector[k] = 0.2 + math::sin((k as f64 + 1.0) * seed).abs();
            }
            vector
        };
        let x = filled(0.731);
        let r = filled(1.913);

        // The reference: the dense Jacobian of the packed right-hand side, by central differences.
        let mut dense = nalgebra::DMatrix::<f64>::zeros(len, len);
        let (mut above, mut below) = (x.clone(), x.clone());
        for col in 0..len {
            let h = 1e-6 * x[col].abs().max(1.0);
            let mut moved = x.clone();
            moved[col] = x[col] + h;
            rhs(&moved, &moved, 0.0, &mut above);
            moved[col] = x[col] - h;
            rhs(&moved, &moved, 0.0, &mut below);
            for row in 0..len {
                dense[(row, col)] = (above[row] - below[row]) / (2.0 * h);
            }
        }
        let c = 0.37;
        let wanted = (nalgebra::DMatrix::<f64>::identity(len, len) - &dense * c)
            .lu()
            .solve(&nalgebra::DVector::from_fn(len, |k, _| r[k]))
            .unwrap();
        let size = wanted.iter().fold(0.0_f64, |size, v| size.max(v.abs()));

        // What diffsol assembles from the block-diagonal Jacobian: `I - c f_y`, the same in every slot.
        let diagonal = nalgebra::DMatrix::<f64>::from_fn(n, n, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - c * dense[(i * chunk_len, j * chunk_len)]
        });
        let apart = |solved: &[f64]| {
            solved
                .iter()
                .zip(wanted.iter())
                .fold(0.0_f64, |apart, (a, b)| apart.max((a - b).abs()))
                / size
        };

        let newton = JetNewton::for_method(GenericOdeSolverMethod::Bdf, &index, n, &rhs).unwrap();
        let held = Some(newton.clone());
        JetNewton::evaluated_at(&held, &x, 0.0);
        // Not before the solve's Newton iteration has failed.
        assert!(newton.factor(&diagonal).is_none());
        JetNewton::after_step(&held, &diffsol::ode_solver::OdeSolverStatistics::default());
        assert!(newton.factor(&diagonal).is_none());
        JetNewton::after_step(
            &held,
            &diffsol::ode_solver::OdeSolverStatistics {
                number_of_nonlinear_solver_fails: NEWTON_FAILURES_BEFORE_EXACT,
                ..Default::default()
            },
        );
        let factor = newton
            .factor(&diagonal)
            .expect("armed, and the matrix is regular");
        let mut solved: Vec<f64> = (0..len).map(|k| r[k]).collect();
        factor.solve_in_place(&mut solved);
        assert!(apart(&solved) < 1e-6, "{:.3e}", apart(&solved));

        // The control: the shared block, slot by slot, is not that solution.
        let block = diagonal.clone().lu();
        let mut slotwise = vec![0.0; len];
        for slot in 0..chunk_len {
            let part = block
                .solve(&nalgebra::DVector::from_fn(n, |i, _| {
                    r[i * chunk_len + slot]
                }))
                .unwrap();
            for i in 0..n {
                slotwise[i * chunk_len + slot] = part[i];
            }
        }
        assert!(apart(&slotwise) > 1e-2, "{:.3e}", apart(&slotwise));

        // No stepper without a Newton iteration is given one.
        assert!(JetNewton::for_method(GenericOdeSolverMethod::Tsit45, &index, n, &rhs).is_none());
        assert!(
            JetNewton::for_method(GenericOdeSolverMethod::Rodas4Jet, &index, n, &rhs).is_none()
        );
    }
}
