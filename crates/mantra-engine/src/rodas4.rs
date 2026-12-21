//! Rodas4 (Hairer & Wanner, *Solving ODEs II*, IV.7): a linearly-implicit six-stage Rosenbrock
//! method, order 4(3), L-stable and stiffly accurate (issue #137 phase 4 research spike). One
//! Jacobian evaluation and one factorization of the stage matrix per step attempt, six linear
//! back-solves against that *same* factorization — no nonlinear Newton iteration at all, unlike
//! `bdf`/`esdirk34`.
//!
//! # Why this module does not implement `diffsol::OdeSolverMethod`
//!
//! `OdeSolverMethod`'s surface (checkpointing, adjoint solves, root-finding, sensitivity-equation
//! augmentation) has nothing to do with what a from-scratch stepping method needs, and would cost
//! far more to satisfy than it buys. The one piece that surface would have supplied for free —
//! adaptive step-size control — this module implements directly instead (`attempt_step`'s
//! accept/reject loop below), following Hairer & Wanner's own standard recipe (embedded
//! lower-order error estimate, `err_exp = 1/(p_hat+1)` step-size update). `bdf`/`esdirk34`/
//! `tsit45` get diffsol's own step controller for free because they *are* diffsol tableau-driven
//! methods; Rodas4 is not, so it needs its own — the one genuinely new algorithmic piece here,
//! everything else below reuses existing diffsol/mantra machinery.
//!
//! # What *is* reused from diffsol
//!
//! - The exact analytic Jacobian, materialized via [`diffsol::NonLinearOpJacobian::jacobian`] on
//!   `problem.eqn().rhs()` — the *same* operator handle wrapping the *same* `rhs`/`jac` closures
//!   every other `generic_ode` solver method at this call site already uses (built once, from the
//!   same `ExecutableModelPlan::ode_derivative_forward` calls, at every derivative order) — never
//!   a finite-difference Jacobian, per the issue's explicit preference.
//! - The stage linear solve, via `diffsol_la::LinearSolver::set_linearisation`/`solve_in_place`
//!   on the *same* `NalgebraLU`/`FaerSparseLU` backends `ode.rs`'s `LS`/`HigherOrderLS` aliases
//!   already use elsewhere — factor once per step attempt (via [`FixedLinearOp`], a minimal
//!   wrapper around an already-materialized matrix), then six back-solves against the cached
//!   factorization. A singular stage matrix surfaces as `diffsol_la::LinearSolverError`, folded
//!   into [`mantra_types::OdeSolverFailureKind::SingularStageMatrix`] exactly like the other three
//!   methods' own singular-Jacobian failures (see `ode.rs::classify_diffsol_error`).
//!
//! This module never calls `OdeBuilder::bdf`/`esdirk34`/`tsit45`-style solver constructors and
//! implements no diffsol solver trait itself — it only reads `problem.eqn().rhs()` off the
//! *already-built* `OdeSolverProblem` the caller constructed once and shares with the other three
//! methods, so building the problem the caller already needed for `Bdf`/`Esdirk34`/`Tsit45` is
//! never wasted work even when `Rodas4` is selected instead.
//!
//! # Autonomy
//!
//! Dosing and infusion boundaries are applied *outside* the solve (`ode.rs`'s
//! `apply_ode_boundary_effect`), so most `generic_ode` systems are autonomous. A right-hand side
//! that reads the event time (issue #303), a smooth-imputed covariate or a transit input is not:
//! the caller then declares the run non-autonomous, and each stage is evaluated at its own time
//! `t + alpha_i h` with Hairer & Wanner's `h d_i f_t` term (`d_i` the row sums of the `gamma`
//! matrix), `f_t` from a one-sided second-order difference in time that stays inside the step.
//! An autonomous run takes exactly the arithmetic it always did.
//!
//! # Tableau provenance
//!
//! Coefficients are ported as numerical data from FeRx's `Rodas4` (itself transcribed from
//! `OrdinaryDiffEq.jl`'s `Rodas4Tableau`, Hairer & Wanner's own `RODAS` convention) —
//! reimplemented here against diffsol's operator/linear-solver traits per this module's own
//! design, not FeRx's driver; FeRx is a numerical-coefficient source, never a production
//! dependency and never this method's own reference oracle (see `validation/`'s independent
//! cross-checks for that).
use mantra_types::math;

use diffsol::{IndexType, Matrix, NonLinearOpJacobian, Scale, Vector};
use diffsol_la::{
    LinearOp as LaLinearOp, LinearSolver as LaLinearSolver, MatrixSparsity as _,
    MatrixSparsityRef as _,
};
use mantra_types::{MantraError, OdeSolverFailureKind, Result};

use crate::telemetry;

pub(crate) const STAGES: usize = 6;

/// Smallest step size this stepper will attempt before giving up and reporting
/// `MinimumStepSizeReached`, relative to the total remaining integration distance. Prevents an
/// infinite accept/reject shrink loop on a stage matrix that stays singular (or an error estimate
/// that never satisfies tolerance) as `h -> 0`.
pub(crate) const MIN_RELATIVE_STEP: f64 = 1e-12;

/// Hairer & Wanner's RODAS tableau convention: rows `i` use only entries `j < i`; `gamma` is the
/// (constant, diagonal) Rosenbrock parameter; `err_exp = 1/(p_hat+1)` for the embedded
/// lower-order (here 3rd-order) error estimate.
pub(crate) struct Tableau {
    pub(crate) a: [[f64; STAGES]; STAGES],
    pub(crate) c: [[f64; STAGES]; STAGES],
    pub(crate) gamma: f64,
    pub(crate) err_exp: f64,
    /// Stage times as fractions of the step (issue #303): stage `i` reads the right-hand side at
    /// `t + alpha_i h`.
    pub(crate) alpha: [f64; STAGES],
    /// Row sums of the `gamma` matrix (`gamma_i`), the weights of the `h f_t` term (issue #303).
    pub(crate) d: [f64; STAGES],
    /// Dense-output (continuous extension) rows: `kappa_row = sum_i h[row][i] * k_i`. Rodas4 uses
    /// 2 rows (quadratic in the interpolation parameter theta); see [`interpolate_stage_vectors`].
    pub(crate) h: [[f64; STAGES]; 2],
}

/// Rodas4 (Hairer & Wanner, *Solving ODEs II* IV.7): 6 stages, order 4(3), L-stable, stiffly
/// accurate (`b_i = a[STAGES-1][i]`, `b_s = 1`). Coefficients transcribed from FeRx's `RODAS4`
/// constant (itself from `OrdinaryDiffEq.jl`'s `Rodas4Tableau`).
pub(crate) const RODAS4: Tableau = Tableau {
    a: [
        [0.0; STAGES],
        [1.544, 0.0, 0.0, 0.0, 0.0, 0.0],
        [
            0.946_678_528_081_582_6,
            0.255_701_169_898_328_4,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            3.314_825_187_068_521,
            2.896_124_015_972_201,
            0.998_641_913_997_781_7,
            0.0,
            0.0,
            0.0,
        ],
        [
            1.221_224_509_226_641,
            6.019_134_481_288_629,
            12.537_083_329_320_87,
            -0.687_886_036_105_895,
            0.0,
            0.0,
        ],
        [
            1.221_224_509_226_641,
            6.019_134_481_288_629,
            12.537_083_329_320_87,
            -0.687_886_036_105_895,
            1.0,
            0.0,
        ],
    ],
    c: [
        [0.0; STAGES],
        [-5.6688, 0.0, 0.0, 0.0, 0.0, 0.0],
        [
            -2.430_093_356_833_875,
            -0.206_359_915_709_191_5,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            -0.107_352_905_815_137_5,
            -9.594_562_251_023_355,
            -20.470_286_148_096_16,
            0.0,
            0.0,
            0.0,
        ],
        [
            7.496_443_313_967_647,
            -10.246_804_314_643_52,
            -33.999_903_528_199_05,
            11.708_908_932_061_6,
            0.0,
            0.0,
        ],
        [
            8.083_246_795_921_522,
            -7.981_132_988_064_893,
            -31.521_594_328_743_71,
            16.319_305_431_231_36,
            -6.058_818_238_834_054,
            0.0,
        ],
    ],
    gamma: 0.25,
    err_exp: 0.25,
    alpha: [0.0, 0.386, 0.21, 0.63, 1.0, 1.0],
    d: [0.25, -0.1043, 0.1035, -0.036_200_000_000_000_23, 0.0, 0.0],
    h: [
        [
            10.126_235_083_445_86,
            -7.487_995_877_610_167,
            -34.800_918_615_557_47,
            -7.992_771_707_568_823,
            1.025_137_723_295_662,
            0.0,
        ],
        [
            -0.676_280_339_280_125_3,
            6.087_714_651_680_015,
            16.430_843_208_924_78,
            24.767_225_114_183_86,
            -6.594_389_125_716_872,
            0.0,
        ],
    ],
};

/// A minimal `diffsol_la::LinearOp` wrapping an already-materialized matrix `w` — the RODAS stage
/// matrix `W = I/(gamma*h) - J`, built fresh every step attempt from the exact analytic Jacobian.
/// `diffsol_la::LinearOp` is "deliberately decoupled from the richer, time-aware operator traits"
/// (its own doc comment), so this wrapper needs no evaluation point and no `Op`/`NonLinearOp`
/// machinery — just shape, context, and "copy yourself into the solver's storage".
struct FixedLinearOp<'a, M: Matrix> {
    w: &'a M,
}

impl<'a, M: Matrix> LaLinearOp for FixedLinearOp<'a, M> {
    type T = M::T;
    type V = M::V;
    type M = M;
    type C = M::C;

    fn nrows(&self) -> IndexType {
        self.w.nrows()
    }

    fn ncols(&self) -> IndexType {
        self.w.ncols()
    }

    fn context(&self) -> &Self::C {
        self.w.context()
    }

    fn matrix_inplace(&self, y: &mut Self::M) {
        y.copy_from(self.w);
    }

    /// `NalgebraLU` (dense, value/first/second order) never calls this — dense storage needs no
    /// pattern. `FaerSparseLU` (higher order) does: it panics ("Sparsity pattern required for
    /// sparse matrix") if `set_sparsity` hands it `None`, unlike the diffsol-tableau-driven
    /// methods, which build their own solver via `problem.<method>::<HigherOrderLS>()` and so
    /// never go through this wrapper at all. `w`'s own materialized sparsity (from
    /// `Matrix::sparsity`, an `Option<SparsityRef<'_>>`) is exactly the pattern this stage matrix
    /// has every step attempt (same nonzero structure as the Jacobian it's built from, since
    /// `from_diagonal`/`Add` never introduce new nonzeros), just converted to the owned
    /// `Sparsity` this trait's return type needs (`MatrixSparsityRef::to_owned`).
    fn sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.w.sparsity().map(|s| s.to_owned())
    }
}

/// One accepted step's stage increments `k_1..k_6`, kept for dense-output interpolation between
/// this step's start and end (mirrors `ode.rs`'s existing `interpolate`-between-accepted-steps
/// convention for the other three methods, just against this method's own continuous extension).
struct AcceptedStep<V> {
    t_start: f64,
    dt: f64,
    /// The controller's own suggested next step size (`dt * fac`, `fac` computed from *this*
    /// step's achieved error norm, not a fixed growth factor) — using this instead of a flat
    /// multiplier is what lets the integrator recover quickly from an initial step-size guess
    /// that turned out far too large (a single accepted step's own error norm can already imply
    /// several more than the `min(6.0, ...)` cap a fixed 1.x-per-step growth would take many
    /// steps to reach).
    next_dt: f64,
    y_start: V,
    y_end: V,
    stages: Vec<V>,
}

impl<V: Vector<T = f64>> AcceptedStep<V> {
    /// Continuous extension of this step at absolute time `t` (`t_start <= t <= t_start + dt`),
    /// per-component: `u(t_start + theta*dt) = (1-theta)*y0 + theta*(y1 + (1-theta)*inner)`,
    /// `inner = kappa_1 + theta*kappa_2`, `kappa_row = sum_i h[row][i]*k_i` — Rodas4's own
    /// quadratic continuous extension (FeRx's `RosTableau::interpolate`), not the BDF/SDIRK/RK
    /// dense output `ode.rs` otherwise relies on diffsol for.
    fn interpolate(&self, t: f64) -> V {
        let theta = (t - self.t_start) / self.dt;
        let n = self.y_start.len();
        let ctx = self.y_start.context().clone();
        let mut out = V::zeros(n, ctx);
        for i in 0..n {
            let kappa = |row: usize| -> f64 {
                (0..STAGES)
                    .map(|stage| RODAS4.h[row][stage] * self.stages[stage].get_index(i))
                    .sum()
            };
            let inner = kappa(0) + theta * kappa(1);
            let value = (1.0 - theta) * self.y_start.get_index(i)
                + theta * (self.y_end.get_index(i) + (1.0 - theta) * inner);
            out.set_index(i, value);
        }
        out
    }
}

/// Builds `W = I/(gamma*dt) - J` from an already-materialized Jacobian `J`. Uses only the base
/// `Matrix` trait's own scaling/diagonal-construction/addition (`from_diagonal`, `Mul<Scale<T>>`,
/// `Add`) rather than per-element indexing, so this works identically whether `M` is dense
/// (`NalgebraMat`, value/first/second order) or sparse (`FaerSparseMat`, higher order) — the same
/// backend split `ode.rs`'s `M`/`HigherOrderM` aliases already draw for `bdf`/`esdirk34`/`tsit45`.
fn build_stage_matrix<M>(jacobian: &M, dt: f64, gamma: f64) -> M
where
    M: Matrix<T = f64>,
    for<'b> M: std::ops::Add<&'b M, Output = M>,
{
    let n = jacobian.nrows();
    let ctx = jacobian.context().clone();
    let inv_gamma_dt = 1.0 / (gamma * dt);
    let mut diagonal = M::V::zeros(n, ctx);
    for i in 0..n {
        diagonal.set_index(i, inv_gamma_dt);
    }
    let diagonal_matrix = M::from_diagonal(&diagonal);
    (jacobian.clone() * Scale(-1.0)) + &diagonal_matrix
}

/// Relative step-size scale for [`build_fd_jacobian`]'s forward differences: `sqrt(f64::EPSILON)`,
/// the standard forward-difference compromise between truncation error (shrinks with `h`) and
/// floating-point cancellation error (grows as `h -> 0`).
pub(crate) const FD_RELATIVE_STEP: f64 = 1.490_116_119_384_765_6e-8;

/// Floor under [`FD_RELATIVE_STEP`]'s scaling so a component sitting at (or near) zero — an
/// unreached compartment, a Hessian slot before any curvature has accumulated — still gets a
/// usable perturbation instead of `h = 0`.
pub(crate) const FD_STEP_FLOOR: f64 = 1e-8;

/// The *exact* (non-block-diagonal) Jacobian of `rhs_op.call_inplace`, obtained by forward-
/// differencing the augmented right-hand side directly rather than probing the hand-supplied
/// (deliberately block-diagonal-approximate) JVP closure `rhs_op.jacobian` would otherwise use.
///
/// This is what makes Rodas4 viable at second/higher order at all: `rhs_op.call_inplace` already
/// computes the *exact* augmented derivative (the true Faà-di-Bruno cross-slot coupling lives
/// inside `SecondOrderDual`/`HigherOrderDual`'s own arithmetic when the RHS runs, never in the
/// expression tree the hand-written `jac` JVP closures probe — see `ode.rs`'s own doc comment on
/// this, `crate::ode`'s `HigherOrderM` alias doc), so forward-differencing *that* function
/// automatically captures every coupling term without deriving a single Faà-di-Bruno formula by
/// hand. The cost is real and not hidden: `n` extra RHS evaluations per Jacobian (once per step
/// attempt, not per Newton iteration — Rodas4 has none), where a hand-supplied analytic JVP would
/// have cost `O(chunk_len)` slot probes. At second/higher order this reuses `Rhs::M`'s own
/// `Matrix::is_sparse()` to decide dense-vs-sparse storage; the *sparsity pattern* used is always
/// fully dense (every `(row, col)` pair), because deriving the true block-lower-triangular pattern
/// analytically is exactly the work this function exists to avoid — so a sparse `Rhs::M`
/// (`FaerSparseMat`, higher order) gets no sparsity benefit here, reintroducing the dense
/// `augmented_len^2` factorization cost issue #112 originally fixed for `bdf`/`esdirk34`'s own
/// Newton preconditioner. This is a real, measured cost tradeoff for Phase 5 to report, not one
/// this function should paper over with an untested "smarter" sparsity guess.
///
/// # A column refused at the start (issue #359)
///
/// The augmented right-hand side can accept `y` and still refuse a nudge of one of its derivative
/// slots. At an infusion into an empty compartment read through `pow(A, p)` with `1 < p < 2`, the
/// amount and all its derivatives are zero, so the rate is exactly zero (`pow`'s one-sided rule).
/// A nudged derivative slot gives `pow` a zero base that carries derivatives, and the second
/// derivative it would then need, `p(p-1)A^(p-2)`, is infinite. That column has no value at `y`.
/// The point does not depend on the step size, so every attempt from `y` used to fail the same
/// way until the step underflowed. Each such column is now its one-sided limit from inside the
/// domain, matching `pow`'s one-sided derivatives. It is the same forward difference, taken at
/// `y` displaced by every physical slot's own difference step (the stencil the physical columns
/// were just evaluated on, about `1.5e-16` at an empty compartment), so its error stays within
/// what the forward difference already accepts. A column refused there too means the augmented
/// Jacobian is undefined on both sides of `y`, and the step is refused by name rather than
/// shrunk. A Jacobian with no refused column takes exactly the arithmetic it always did. A
/// refused rate at `y` itself is the start's own refusal, left to the step controller as before.
fn build_fd_jacobian<Rhs>(
    rhs_op: &Rhs,
    y: &Rhs::V,
    t: f64,
    n: usize,
    physical_stride: usize,
    physical_count: usize,
) -> Result<Rhs::M>
where
    Rhs: NonLinearOpJacobian<T = f64>,
{
    let ctx = y.context().clone();
    let f0 = {
        let mut out = Rhs::V::zeros(n, ctx.clone());
        rhs_op.call_inplace(y, t, &mut out);
        out
    };
    let finite = |v: &Rhs::V| (0..n).all(|i| v.get_index(i).is_finite());
    let start_accepted = finite(&f0);
    let step = |value: f64| FD_RELATIVE_STEP * value.abs().max(FD_STEP_FLOOR);

    let mut jacobian = if Rhs::M::is_sparse() {
        let indices: Vec<(IndexType, IndexType)> = (0..n)
            .flat_map(|col| (0..n).map(move |row| (row, col)))
            .collect();
        let sparsity = <Rhs::M as Matrix>::Sparsity::try_from_indices(n, n, indices)
            .expect("a fully dense n x n sparsity pattern is always constructible");
        Rhs::M::new_from_sparsity(n, n, Some(sparsity), ctx.clone())
    } else {
        Rhs::M::zeros(n, n, ctx.clone())
    };

    let mut y_pert = y.clone();
    let mut column = Rhs::V::zeros(n, ctx.clone());
    let mut f1 = Rhs::V::zeros(n, ctx.clone());
    let mut refused = Vec::new();
    for j in 0..n {
        let base_j = y.get_index(j);
        let h = step(base_j);
        y_pert.set_index(j, base_j + h);
        rhs_op.call_inplace(&y_pert, t, &mut f1);
        y_pert.set_index(j, base_j);
        if start_accepted && j % physical_stride != 0 && !finite(&f1) {
            refused.push(j);
            continue;
        }
        for i in 0..n {
            column.set_index(i, (f1.get_index(i) - f0.get_index(i)) / h);
        }
        jacobian.set_column(j, &column);
    }
    if refused.is_empty() {
        return Ok(jacobian);
    }

    // The refused columns, from `y` displaced into the domain by the physical columns' stencil.
    let undefined = || MantraError::OdeSolverFailure {
        kind: OdeSolverFailureKind::Other,
        message: format!(
            "rodas4's augmented Jacobian is undefined at t={t}: the right-hand side refuses a \
             difference in a derivative slot both at the step's start and just inside the domain \
             (as pow does at a zero base whose derivative of the carrier's order is infinite); \
             rodas4_jet, bdf and auto do not form this Jacobian"
        ),
    };
    let mut displaced = y.clone();
    for c in 0..physical_count {
        let i = c * physical_stride;
        let base = y.get_index(i);
        displaced.set_index(i, base + step(base));
    }
    let mut f0_displaced = Rhs::V::zeros(n, ctx.clone());
    rhs_op.call_inplace(&displaced, t, &mut f0_displaced);
    if !finite(&f0_displaced) {
        return Err(undefined());
    }
    for j in refused {
        let base_j = displaced.get_index(j);
        let h = step(base_j);
        displaced.set_index(j, base_j + h);
        rhs_op.call_inplace(&displaced, t, &mut f1);
        displaced.set_index(j, base_j);
        if !finite(&f1) {
            return Err(undefined());
        }
        for i in 0..n {
            column.set_index(i, (f1.get_index(i) - f0_displaced.get_index(i)) / h);
        }
        jacobian.set_column(j, &column);
    }
    Ok(jacobian)
}

/// One Rodas4 step attempt from `(y, t)` over `dt`: builds and factors `W`, solves the six stages,
/// and returns `(y_new, stage_vectors, weighted_error_norm)`. Does not decide accept/reject — the
/// caller (`attempt_step`) does, since the same `(y_new, err)` pair is needed either way (a
/// rejected attempt is thrown away, not retried with different bookkeeping).
///
/// The error norm driving accept/reject is computed over the *physical* state components only —
/// `y`'s entries at `{c * physical_stride : c in 0..physical_count}` — never the augmented
/// (sensitivity/Hessian) slots that a second/higher-order augmented vector also carries. This
/// mirrors FeRx's own Rosenbrock stepper exactly: "every comparison branches on `PkNum::val`
/// only, so the derivative rides a step sequence fixed by the value part" (`rosenbrock.rs`'s own
/// module doc) — a deliberate design choice here too, not merely a borrowed convention: this
/// module's *own* accuracy is what the step-size controller is entitled to trust (see
/// [`build_fd_jacobian`] for why even that needed fixing at second/higher order), while an
/// augmented slot's error is whatever the physical state's own step sequence happens to produce
/// for it — exactly how a forward-mode dual number's derivative component rides along with its
/// value component's own arithmetic, never independently verified for its own truncation error.
/// At `physical_stride = 1, physical_count = n` (the value-only call sites, no augmentation),
/// this reduces to the RMS over every component, unchanged from this module's original design.
///
/// The Jacobian used to build `W` is [`build_fd_jacobian`]'s exact (forward-differenced) one at
/// second/higher order, not `rhs_op.jacobian`'s analytic-but-block-diagonal-approximate one —
/// see that function's doc comment. Using the approximate Jacobian here was this module's
/// original design and is what produced the bug that motivated the switch: with no Newton
/// corrector to compensate for it (unlike `bdf`/`esdirk34`, which use the same approximate
/// Jacobian purely as a preconditioner), it directly biased the augmented slots' computed stage
/// values, and — combined with this error norm still covering every slot in the module's first
/// version — stalled the step-size controller outright (`err_norm` plateaued under 1.0 across
/// many orders of magnitude of `dt`, reproduced against a *linear* fixture with an exact,
/// non-approximate physical-state Jacobian block, ruling out nonlinearity as the cause). Where that
/// Jacobian is undefined on both sides of `y` (issue #359), the attempt fails by name instead of
/// returning a non-finite error norm: the Jacobian is taken at `y`, so no smaller step could pass.
#[allow(clippy::too_many_arguments)]
fn rodas4_stages<Rhs, LS>(
    rhs_op: &Rhs,
    n: usize,
    y: &Rhs::V,
    t: f64,
    dt: f64,
    rtol: f64,
    atol: &[f64],
    physical_stride: usize,
    physical_count: usize,
    non_autonomous: bool,
) -> Result<(Rhs::V, Vec<Rhs::V>, f64)>
where
    Rhs: NonLinearOpJacobian<T = f64>,
    for<'b> Rhs::M: std::ops::Add<&'b Rhs::M, Output = Rhs::M>,
    LS: LaLinearSolver<Rhs::M>,
{
    let ctx = y.context().clone();
    // `physical_stride == 1` means no augmentation (value-only): `rhs_op.jacobian` is already the
    // *exact* analytic df/dy there, no cheaper than forward-differencing it and already validated
    // (agrees with `bdf` to ~1e-6). `physical_stride > 1` is a second/higher-order augmented
    // state, where that same analytic Jacobian is only the block-diagonal approximation
    // `bdf`/`esdirk34` use as a Newton preconditioner — see `build_fd_jacobian`'s doc comment for
    // why Rodas4 needs the true one instead.
    let jacobian = if physical_stride > 1 {
        build_fd_jacobian(rhs_op, y, t, n, physical_stride, physical_count)?
    } else {
        rhs_op.jacobian(y, t)
    };
    let w = build_stage_matrix(&jacobian, dt, RODAS4.gamma);

    // A fresh solver every step attempt (the stage matrix is rebuilt from scratch every attempt
    // regardless, so nothing is lost by not reusing one): `set_sparsity` must run before
    // `set_linearisation` to allocate the solver's internal matrix storage
    // (`NalgebraLU`/`FaerSparseLU` both panic "Matrix not set" otherwise) — mirrors
    // `diffsol_la::LinearSolver`'s own doctest sequence.
    let mut solver = LS::default();
    let fixed_op = FixedLinearOp { w: &w };
    LaLinearSolver::set_sparsity(&mut solver, &fixed_op);
    LaLinearSolver::set_linearisation(&mut solver, &fixed_op);

    let f0 = {
        let mut out = Rhs::V::zeros(n, ctx.clone());
        rhs_op.call_inplace(y, t, &mut out);
        out
    };
    // `f_t` at `(y, t)` for a non-autonomous run (issue #303): `(-3 f(t) + 4 f(t + e) - f(t + 2e))
    // / 2e`, second order and one-sided, so it never reads the right-hand side before the step
    // starts (a segment starts at a breakpoint, where it may change).
    let f_t = non_autonomous.then(|| {
        let e = (mantra_types::math::cbrt(f64::EPSILON) * t.abs().max(1.0)).min(0.25 * dt);
        let mut f1 = Rhs::V::zeros(n, ctx.clone());
        rhs_op.call_inplace(y, t + e, &mut f1);
        let mut f2 = Rhs::V::zeros(n, ctx.clone());
        rhs_op.call_inplace(y, t + 2.0 * e, &mut f2);
        let mut out = f0.clone();
        out.axpy(4.0 / (2.0 * e), &f1, -3.0 / (2.0 * e));
        out.axpy(-1.0 / (2.0 * e), &f2, 1.0);
        out
    });

    let mut stages: Vec<Rhs::V> = Vec::with_capacity(STAGES);
    let mut u_stage = Rhs::V::zeros(n, ctx.clone());
    for stage in 0..STAGES {
        // u_i = y + sum_{j<i} a_ij * k_j
        u_stage.copy_from(y);
        for (j, k_j) in stages.iter().enumerate().take(stage) {
            let a_ij = RODAS4.a[stage][j];
            if a_ij != 0.0 {
                u_stage.axpy(a_ij, k_j, 1.0);
            }
        }
        let f_stage = if stage == 0 {
            f0.clone()
        } else {
            let stage_time = if non_autonomous {
                t + RODAS4.alpha[stage] * dt
            } else {
                t
            };
            let mut out = Rhs::V::zeros(n, ctx.clone());
            rhs_op.call_inplace(&u_stage, stage_time, &mut out);
            out
        };
        // rhs_i = f_i + h d_i f_t + (1/dt) * sum_{j<i} c_ij * k_j, the `f_t` term only for a
        // non-autonomous run.
        let mut stage_rhs = f_stage;
        if let Some(f_t) = &f_t {
            let weight = dt * RODAS4.d[stage];
            if weight != 0.0 {
                stage_rhs.axpy(weight, f_t, 1.0);
            }
        }
        for (j, k_j) in stages.iter().enumerate().take(stage) {
            let c_ij = RODAS4.c[stage][j];
            if c_ij != 0.0 {
                stage_rhs.axpy(c_ij / dt, k_j, 1.0);
            }
        }
        LaLinearSolver::solve_in_place(&solver, &mut stage_rhs).map_err(|e| {
            MantraError::OdeSolverFailure {
                kind: OdeSolverFailureKind::SingularStageMatrix,
                message: format!("rodas4 stage {stage} back-solve failed: {e}"),
            }
        })?;
        stages.push(stage_rhs);
    }

    // Stiffly accurate: b_i = a[STAGES-1][i], b_s = 1, so u_new = u_stage (still holding
    // y + sum_{j<STAGES-1} a_{STAGES-1,j}*k_j from the last stage's own state build) + k_{STAGES-1}.
    // The embedded (order 3) solution is u_new - k_{STAGES-1}, so err = k_{STAGES-1} exactly.
    let mut y_new = u_stage;
    y_new.axpy(1.0, &stages[STAGES - 1], 1.0);

    let mut sum_sq = 0.0;
    for (c, state_atol) in atol.iter().enumerate().take(physical_count) {
        let i = c * physical_stride;
        let scale = state_atol + rtol * y.get_index(i).abs().max(y_new.get_index(i).abs());
        let e = stages[STAGES - 1].get_index(i) / scale;
        sum_sq += e * e;
    }
    let err_norm = (sum_sq / physical_count as f64).sqrt();

    Ok((y_new, stages, err_norm))
}

/// Drives one accept/reject-controlled step from `(y, t)` towards (but not necessarily reaching)
/// `t_stop`, returning the accepted step. Mirrors `ode.rs`'s `GENERIC_ODE_STEP_BUDGET`/
/// `MinimumStepSizeReached` failure conventions, just against this method's own controller instead
/// of diffsol's.
#[allow(clippy::too_many_arguments)]
fn attempt_step<Rhs, LS>(
    rhs_op: &Rhs,
    n: usize,
    y: &Rhs::V,
    t: f64,
    dt_guess: f64,
    t_stop: f64,
    rtol: f64,
    atol: &[f64],
    physical_stride: usize,
    physical_count: usize,
    rejects_budget: &mut usize,
    rejected_attempts: &mut u64,
    non_autonomous: bool,
) -> Result<AcceptedStep<Rhs::V>>
where
    Rhs: NonLinearOpJacobian<T = f64>,
    for<'b> Rhs::M: std::ops::Add<&'b Rhs::M, Output = Rhs::M>,
    LS: LaLinearSolver<Rhs::M>,
{
    let min_dt = (t_stop - t) * MIN_RELATIVE_STEP;
    let mut dt = dt_guess.min(t_stop - t);
    loop {
        if dt < min_dt {
            return Err(MantraError::OdeSolverFailure {
                kind: OdeSolverFailureKind::MinimumStepSizeReached,
                message: format!(
                    "rodas4 step size underflowed below {min_dt:e} at t={t} without an \
                     acceptable local error{}",
                    crate::ode::algebraic_note()
                ),
            });
        }
        let (y_new, stages, err_norm) = rodas4_stages::<Rhs, LS>(
            rhs_op,
            n,
            y,
            t,
            dt,
            rtol,
            atol,
            physical_stride,
            physical_count,
            non_autonomous,
        )?;
        let err_norm = crate::step_trace::error_norm(err_norm);

        // Standard I-controller step-size update (Hairer & Wanner II.4), safety-factored and
        // clamped so one lucky/unlucky error estimate can't swing the next attempt by more than
        // 6x growth or 10x shrinkage. A non-finite norm (a trial stage left the right-hand side's
        // domain, which the closures report as NaN) is a rejection that shrinks by the most the
        // controller allows (issue #14): `NaN.clamp` is NaN, which made `dt` NaN, slipped past the
        // `dt < min_dt` test and spent the whole reject budget on attempts that could never pass.
        let safety = 0.9;
        let fac = if !err_norm.is_finite() {
            0.1
        } else if err_norm == 0.0 {
            6.0
        } else {
            (safety * math::powf(err_norm, -RODAS4.err_exp)).clamp(0.1, 6.0)
        };

        if err_norm <= 1.0 {
            return Ok(AcceptedStep {
                t_start: t,
                dt,
                next_dt: dt * fac,
                y_start: y.clone(),
                y_end: y_new,
                stages,
            });
        }
        *rejected_attempts += 1;
        crate::step_trace::record_rejected_trial(n, |i| y_new.get_index(i));
        if *rejects_budget == 0 {
            return Err(MantraError::OdeSolverFailure {
                kind: OdeSolverFailureKind::NonlinearSolverDiverged,
                message: format!(
                    "rodas4 exceeded its per-solve rejected-step budget at t={t} (last \
                     weighted error norm {err_norm:e}){}",
                    crate::ode::algebraic_note()
                ),
            });
        }
        *rejects_budget -= 1;
        dt *= fac;
    }
}

/// The first step a run tries (Hairer, Norsett & Wanner I, II.4): the step at which an explicit
/// Euler step's change in `f` would be the error tolerance, over the physical amounts `y0` with
/// derivative `f0`, `f_at(h)` being the physical derivative at `y0 + h f0`. Issue #14: the
/// first attempt used to span the whole segment, and on a stiff Michaelis-Menten elimination at
/// rtol 1e-4 that one step passed the embedded error test with an amount of half the dose below
/// zero (a relative error of 5e5), the whole run one accepted step.
pub(crate) fn starting_step(
    y0: &[f64],
    f0: &[f64],
    f_at: impl FnOnce(f64) -> Vec<f64>,
    span: f64,
    rtol: f64,
    atol: &[f64],
) -> f64 {
    starting_step_of_order(y0, f0, f_at, span, rtol, atol, RODAS4.err_exp)
}

/// [`starting_step`] for a method whose error estimate is of order `1 / error_exponent - 1`
/// (issue #434: `tsit45_jet`'s fourth-order estimate takes `0.2`).
pub(crate) fn starting_step_of_order(
    y0: &[f64],
    f0: &[f64],
    f_at: impl FnOnce(f64) -> Vec<f64>,
    span: f64,
    rtol: f64,
    atol: &[f64],
    error_exponent: f64,
) -> f64 {
    let n = y0.len().max(1) as f64;
    let scale = |i: usize| atol[i] + rtol * y0[i].abs();
    let rms = |v: &dyn Fn(usize) -> f64| -> f64 {
        ((0..y0.len())
            .map(|i| (v(i) / scale(i)).powi(2))
            .sum::<f64>()
            / n)
            .sqrt()
    };
    let d0 = rms(&|i| y0[i]);
    let d1 = rms(&|i| f0[i]);
    let h0 = if d0 < 1e-5 || d1 < 1e-5 || !d1.is_finite() {
        1e-6
    } else {
        0.01 * d0 / d1
    }
    .min(span);
    let f1 = f_at(h0);
    let d2 = rms(&|i| f1[i] - f0[i]) / h0;
    let largest = if d2.is_finite() {
        d1.max(d2)
    } else {
        f64::INFINITY
    };
    let h1 = if largest <= 1e-15 {
        (h0 * 1e-3).max(1e-6)
    } else if largest.is_finite() {
        math::powf(0.01 / largest, error_exponent)
    } else {
        h0
    };
    (100.0 * h0).min(h1).min(span)
}

/// Advances the augmented state evaluated by `rhs_op` (`problem.eqn().rhs()` — identical to what
/// every other `generic_ode` solver method at this derivative order evaluates) from `y0` at
/// `base_time` through every one of `targets` (absolute times, sorted ascending, all
/// `> base_time`), returning one augmented state per target. `n` is the width of the augmented
/// vector `rhs_op` operates on (the same meaning as every other `solve_ode_run_*` function's own
/// `augmented_len`/`n`).
///
/// The single-target case (`solve_ode_segment_*`'s use) is just `targets = &[target]`; there is no
/// separate "segment" entry point because, unlike diffsol's own solvers, nothing here amortizes
/// solver-construction cost across a batch — the Jacobian and its factorization are rebuilt every
/// step regardless of how many targets are being drained from this call, so run-batching's only
/// benefit for Rodas4 is what it already gives every method: dense-output interpolation instead of
/// per-record integration restarts.
///
/// `physical_stride`/`physical_count` locate the physical (non-augmented) state components
/// within the `n`-wide augmented vector `rhs_op` operates on — see `rodas4_stages`'s doc comment
/// for why the step-size controller reads only those components, never the augmented
/// (sensitivity/Hessian) slots. Pass `(1, n)` at a call site with no augmentation (value-only).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_rodas4_run<Rhs, LS>(
    rhs_op: &Rhs,
    n: usize,
    y0: Rhs::V,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    physical_stride: usize,
    physical_count: usize,
    solve_order: telemetry::SolveOrder,
    non_autonomous: bool,
    budget: usize,
) -> Result<Vec<Rhs::V>>
where
    Rhs: NonLinearOpJacobian<T = f64>,
    for<'b> Rhs::M: std::ops::Add<&'b Rhs::M, Output = Rhs::M>,
    LS: LaLinearSolver<Rhs::M>,
{
    drive_rodas4_run_watched::<Rhs, LS>(
        rhs_op,
        n,
        y0,
        base_time,
        targets,
        rtol,
        atol,
        physical_stride,
        physical_count,
        solve_order,
        non_autonomous,
        None,
        budget,
    )
}

/// [`drive_rodas4_run`], with `dense` (issue #326) shown every accepted step and its continuous
/// extension.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_rodas4_run_watched<Rhs, LS>(
    rhs_op: &Rhs,
    n: usize,
    y0: Rhs::V,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    physical_stride: usize,
    physical_count: usize,
    solve_order: telemetry::SolveOrder,
    non_autonomous: bool,
    dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
    budget: usize,
) -> Result<Vec<Rhs::V>>
where
    Rhs: NonLinearOpJacobian<T = f64>,
    for<'b> Rhs::M: std::ops::Add<&'b Rhs::M, Output = Rhs::M>,
    LS: LaLinearSolver<Rhs::M>,
{
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    let operator_before = rhs_op.statistics();
    let mut accepted_steps: u64 = 0;
    let mut rejected_attempts: u64 = 0;
    let result = rodas4_steps::<Rhs, LS>(
        rhs_op,
        n,
        y0,
        base_time,
        targets,
        rtol,
        atol,
        physical_stride,
        physical_count,
        solve_order,
        &mut accepted_steps,
        &mut rejected_attempts,
        non_autonomous,
        dense,
        budget,
    );

    // Recorded whether the run finished or failed (issue #14). Every attempt, accepted or
    // rejected, builds and factors one stage matrix and back-solves it once per stage; an
    // augmented run forward-differences its Jacobian, which is right-hand-side calls.
    let attempts = accepted_steps + rejected_attempts;
    let operator = rhs_op.statistics();
    telemetry::record_segment_solve(
        solve_order,
        n,
        targets.len(),
        telemetry::SegmentSolveStatistics {
            steps: accepted_steps,
            error_test_failures: rejected_attempts,
            newton_iterations: 0,
            newton_failures: 0,
            // Rodas4 has no Newton corrector, so every attempt (accepted or rejected) factors the
            // stage matrix exactly once — unlike bdf/esdirk34, where a linear-solver setup only
            // happens on a stale-Jacobian refresh, not every Newton iteration.
            linear_solver_setups: attempts,
            linear_solver_setups_from_convergence_fail: 0,
            linear_solver_setups_from_error_test_fail: rejected_attempts,
            rhs_evaluations: (operator.number_of_calls - operator_before.number_of_calls) as u64,
            jacobian_evaluations: if physical_stride > 1 {
                attempts
            } else {
                (operator.number_of_matrix_evals - operator_before.number_of_matrix_evals) as u64
            },
            jacobian_products: (operator.number_of_jac_muls - operator_before.number_of_jac_muls)
                as u64,
            back_solves: attempts * STAGES as u64,
            domain_rollbacks: 0,
            failure: result.as_ref().err().map(crate::ode::failure_kind),
        },
        // Nothing is built: the stage matrix is part of every attempt.
        0,
    );
    result
}

/// The stepping loop of [`drive_rodas4_run`], counting its accepted steps and rejected attempts
/// into the caller's counters so that a failed run's work is still recorded.
#[allow(clippy::too_many_arguments)]
fn rodas4_steps<Rhs, LS>(
    rhs_op: &Rhs,
    n: usize,
    y0: Rhs::V,
    base_time: f64,
    targets: &[f64],
    rtol: f64,
    atol: &[f64],
    physical_stride: usize,
    physical_count: usize,
    solve_order: telemetry::SolveOrder,
    accepted_steps: &mut u64,
    rejected_attempts: &mut u64,
    non_autonomous: bool,
    mut dense: Option<&mut dyn crate::model_events_detect::DenseStep>,
    budget: usize,
) -> Result<Vec<Rhs::V>>
where
    Rhs: NonLinearOpJacobian<T = f64>,
    for<'b> Rhs::M: std::ops::Add<&'b Rhs::M, Output = Rhs::M>,
    LS: LaLinearSolver<Rhs::M>,
{
    let mut results = Vec::with_capacity(targets.len());
    let t_stop = *targets.last().expect("non-empty targets");

    let mut y = y0;
    let mut t = base_time;
    let mut next_idx = 0usize;
    let ctx = y.context().clone();
    let f0 = {
        let mut out = Rhs::V::zeros(n, ctx.clone());
        rhs_op.call_inplace(&y, t, &mut out);
        out
    };
    let physical = |v: &Rhs::V| -> Vec<f64> {
        (0..physical_count)
            .map(|i| v.get_index(i * physical_stride))
            .collect()
    };
    let mut dt_guess = starting_step(
        &physical(&y),
        &physical(&f0),
        |h| {
            let mut y1 = y.clone();
            y1.axpy(h, &f0, 1.0);
            let mut out = Rhs::V::zeros(n, ctx.clone());
            rhs_op.call_inplace(&y1, t + h, &mut out);
            physical(&out)
        },
        t_stop - base_time,
        rtol,
        atol,
    );
    let mut covered = crate::step_trace::is_tracing().then(Vec::new);

    while t < t_stop {
        *accepted_steps += 1;
        if *accepted_steps as usize > budget {
            return Err(MantraError::OdeSolverFailure {
                kind: OdeSolverFailureKind::StepBudgetExceeded,
                message: format!(
                    "rodas4 solve exceeded the {budget}-step budget without \
                     reaching the target time{}",
                    crate::ode::algebraic_note()
                ),
            });
        }
        let mut rejects_budget = budget;
        let step = attempt_step::<Rhs, LS>(
            rhs_op,
            n,
            &y,
            t,
            dt_guess.min(t_stop - t),
            t_stop,
            rtol,
            atol,
            physical_stride,
            physical_count,
            &mut rejects_budget,
            rejected_attempts,
            non_autonomous,
        )?;
        dt_guess = step.next_dt;
        t = step.t_start + step.dt;
        crate::step_trace::record_accepted_state(t, n, |i| step.y_end.get_index(i));
        if let Some(dense) = crate::model_events_detect::again(&mut dense) {
            let mut at = |time: f64| -> Result<Vec<f64>> {
                let y = if time >= t {
                    step.y_end.clone()
                } else {
                    step.interpolate(time)
                };
                Ok((0..physical_count)
                    .map(|i| y.get_index(i * physical_stride))
                    .collect())
            };
            dense.step(step.t_start, t, &mut at)?;
        }

        while next_idx < targets.len() && targets[next_idx] <= t {
            let target = targets[next_idx];
            let value = if target == t {
                step.y_end.clone()
            } else {
                step.interpolate(target)
            };
            crate::step_trace::record_output_state(target, n, |i| value.get_index(i));
            results.push(value);
            if let Some(covered) = covered.as_mut() {
                covered.push(*accepted_steps + *rejected_attempts);
            }
            next_idx += 1;
        }
        y = step.y_end;
    }

    if let Some(attempts_at_target) = covered {
        crate::step_trace::record(crate::step_trace::RunTrace {
            order: solve_order,
            base_time,
            targets: targets.to_vec(),
            attempts_at_target,
            accepted: *accepted_steps,
            rejected: *rejected_attempts,
        });
    }

    debug_assert_eq!(next_idx, targets.len());
    Ok(results)
}
