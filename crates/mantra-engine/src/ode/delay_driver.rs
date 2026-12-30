//! Delay differential equations with constant lags (issue #22, DDE slice 1), solved by the method
//! of steps over the `generic_ode` steppers `bdf` and `tsit45`, at value and first order.
//!
//! A `generic_ode` component whose derivatives read `x_j(t - tau_k)` is not an ODE: its
//! right-hand side reads the solution's own past. The driver here keeps that past in a store of
//! accepted steps and hands the stepper an ordinary right-hand side in which every delayed read is
//! a number taken from the store (or from the state's declared history before the state start).
//! Spike E3 (`validation/differential_classes/notes/dde.md`) fixed what that takes:
//!
//! - **The store.** Each accepted step adds a node `(t, y, y')` and, between nodes, the midpoint
//!   sample `(y, y')` read from the stepper's dense output: a quintic Hermite piece. A cubic piece
//!   is an order below `tsit45`, and the error estimator cannot see it (spike point 1): the error
//!   then stalls near `5.7e-5` at any tolerance. The node derivative is the right-hand side
//!   re-evaluated at the node, never BDF's `dy` (90x worse in the spike). The store is trimmed
//!   behind the longest lookback, so its size is set by the lag, not the horizon.
//! - **Segments no longer than the shortest lag.** Every stop is at most `tau_min` past the last,
//!   so a step never reads a delayed value it has not yet stored.
//! - **Propagated discontinuities.** A jump of a state (a bolus, a reset, an initial value that
//!   differs from the history at the state start, a step in a history series) makes the right-hand
//!   side jump `tau_k` later, its derivative `2 tau_k` later and so on. The driver stops and
//!   restarts the stepper at every such breakpoint to depth [`BREAKPOINT_DEPTH`]; an infusion's
//!   start or stop and a kink of a history series enter one order higher.
//! - **The first step after a restart** is the stepper's own estimate, floored at
//!   [`RESTART_STEP_FLOOR`] times the last step not cut short by a stop: a restart after a jump
//!   otherwise begins from diffsol's tiny probe and pays for it again at every breakpoint.
//!
//! First order: the state carries its sensitivities `s_p = dx/dp` in one augmented solve. A delayed
//! read contributes `s_j(t - tau) - x_j'(t - tau) d tau / d p`, which the carrier evaluates through
//! the same tape: the delayed slot of the fixed map holds a value with exactly those derivatives.
//! Where a lag moves with a parameter, a jump of the state at `t_j` moves the breakpoint at
//! `t_j + tau` with it, and the sensitivity jumps there by `(f^- - f^+) d tau / d p` (the jump
//! correction, spike point 6; without it `dy/d tau` was off by 0.72 to 1.04). A record that lies
//! on such a breakpoint (within [`KINK_BAND`]) has no derivative in the lag and is refused by
//! name on the first-order pass; its value is still computed.
//!
//! Second order and above (DDE slice 2) are [`carried`]: the same stops, store and steppers over
//! a `SecondOrderDual` or `HigherOrderDual` per state, the delayed read a Taylor series in the
//! lag's movement and the jump correction a composition of flows. This first-order driver is
//! unchanged by it, bit for bit.
//!
//! Every other evaluator refuses a plan with delays by name (`ExecutableModelPlan::refuse_delays`);
//! a tape walk that reaches a delayed slot without the driver fails with
//! `mantra_model::delays::not_carried`.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;

use diffsol::{OdeBuilder, OdeEquations, Vector as _};
use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{
    CompiledOdeComponent, DualNumber as _, ExecutableModelPlan, ForwardValue,
    GenericOdeSolverMethod, GenericOdeSolverPolicy, SensitivityErrorControl,
};
use mantra_types::{MantraError, Result, SemanticId};

use super::{
    apply_ode_boundary_effect, fixed_at_record, generic_ode_kernel, generic_ode_solver_options,
    is_observation_like, ode_solver_failure, push_value_prediction_or_probe, require_finite_step,
    smooth_covariate_fixed_map, tape_forward, Integration, OdeState, StepCount, StepSolution,
    StopTime, LS, M, V,
};
use crate::Prediction;

/// How many generations of a discontinuity the driver stops at: a jump at `t_j` is followed to
/// `t_j + k tau` for `k` up to this depth (and every sum of lags of that length). Past it the
/// solution is smooth to the stepper's order, so the error test sees the rest. Fixed, never tuned
/// per solve (owner ruling, issue #22).
pub(crate) const BREAKPOINT_DEPTH: usize = 5;

/// The first step after a restart is at least this fraction of the last step not cut short by a
/// stop (owner ruling, issue #22; spike E3, restart cost).
pub(crate) const RESTART_STEP_FLOOR: f64 = 1e-3;

/// Two instants this close, relative to `max(1, |t|)`, are one stop.
pub(crate) const BREAKPOINT_MERGE: f64 = 1e-12;

/// A record this close to a breakpoint that a parameter lag moves, relative to `max(1, |t|)`,
/// has no derivative in that lag: the first-order pass refuses it by name (owner ruling, issue
/// #22). Fixed; values are computed whatever the distance.
pub(crate) const KINK_BAND: f64 = 1e-9;

/// The store's interpolant between accepted steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum HistoryPieces {
    /// Quintic Hermite through the step's ends and its dense-output midpoint (production).
    Quintic,
    /// Cubic Hermite through the step's ends, every step capped at `cap` times the shortest lag
    /// by rolling stops (the owner's first candidate; measured, not chosen: see the tests).
    #[cfg_attr(not(test), allow(dead_code))]
    Cubic { cap: f64 },
}

/// The interpolant production runs (see [`HistoryPieces`] and the measurement in the tests).
pub(crate) const PRODUCTION_PIECES: HistoryPieces = HistoryPieces::Quintic;

thread_local! {
    /// The most nodes the store held, and how many it was handed, over the last drive on this
    /// thread: what the memory-bound test reads.
    static STORE_PEAK: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

/// `(peak nodes held, nodes pushed)` over the last delayed drive on this thread.
#[cfg(test)]
pub(crate) fn store_peak() -> (usize, usize) {
    STORE_PEAK.with(Cell::get)
}

/// Accepted steps' `(t, y, y')`, flat, with each piece's midpoint sample where the pieces are
/// quintic. Two nodes share a time where `y` or `y'` jumps (left limit first).
struct Store {
    width: usize,
    ts: Vec<f64>,
    ys: Vec<f64>,
    dys: Vec<f64>,
    /// Per node: whether the piece starting there has a midpoint sample.
    has_mid: Vec<bool>,
    mid_ys: Vec<f64>,
    mid_dys: Vec<f64>,
    /// Time-jet entries per node and midpoint (zero in the first-order driver's store).
    jet_width: usize,
    jets: Vec<f64>,
    mid_jets: Vec<f64>,
    peak: usize,
    pushed: usize,
}

/// The quintic Hermite through `(0, 1/2, 1)` with values and scaled derivatives, by confluent
/// divided differences, at `s`: `(p(s), dp/ds(s))`.
fn quintic(data: [f64; 6], scaled: [f64; 3], s: f64) -> (f64, f64) {
    const Z: [f64; 6] = [0.0, 0.0, 0.5, 0.5, 1.0, 1.0];
    let mut table = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        table[i][0] = data[i];
    }
    for i in 1..6 {
        table[i][1] = if Z[i] == Z[i - 1] {
            scaled[i / 2]
        } else {
            (table[i][0] - table[i - 1][0]) / (Z[i] - Z[i - 1])
        };
    }
    for j in 2..6 {
        for i in j..6 {
            table[i][j] = (table[i][j - 1] - table[i - 1][j - 1]) / (Z[i] - Z[i - j]);
        }
    }
    let mut p = table[5][5];
    let mut dp = 0.0;
    for j in (0..5).rev() {
        dp = dp * (s - Z[j]) + p;
        p = p * (s - Z[j]) + table[j][j];
    }
    (p, dp)
}

impl Store {
    fn new(width: usize) -> Self {
        Self::with_jets(width, 0)
    }

    /// A store that also holds `jet_width` time-jet entries per node and midpoint
    /// ([`Self::push_jets`]).
    fn with_jets(width: usize, jet_width: usize) -> Self {
        Self {
            width,
            ts: Vec::new(),
            ys: Vec::new(),
            dys: Vec::new(),
            has_mid: Vec::new(),
            mid_ys: Vec::new(),
            mid_dys: Vec::new(),
            jet_width,
            jets: Vec::new(),
            mid_jets: Vec::new(),
            peak: 0,
            pushed: 0,
        }
    }

    /// Appends a node; `mid` is the midpoint sample of the piece that ends at it.
    fn push(&mut self, t: f64, y: &[f64], dy: &[f64], mid: Option<(&[f64], &[f64])>) {
        let w = self.width;
        self.ts.push(t);
        self.ys.extend_from_slice(&y[..w]);
        self.dys.extend_from_slice(&dy[..w]);
        self.has_mid.push(false);
        self.mid_ys.extend(std::iter::repeat_n(0.0, w));
        self.mid_dys.extend(std::iter::repeat_n(0.0, w));
        if let Some((my, mdy)) = mid {
            let i = self.ts.len() - 2;
            self.has_mid[i] = true;
            self.mid_ys[i * w..(i + 1) * w].copy_from_slice(&my[..w]);
            self.mid_dys[i * w..(i + 1) * w].copy_from_slice(&mdy[..w]);
        }
        self.pushed += 1;
        self.peak = self.peak.max(self.ts.len());
    }

    fn last_time(&self) -> f64 {
        *self.ts.last().expect("the store holds the state start")
    }

    /// `q` moved onto a node within [`BREAKPOINT_MERGE`] of it. A breakpoint `t_j + tau` read back
    /// by the lag is `t_j` only up to rounding (`3.3 - 1.3` is `1.9999999999999998`), and on the
    /// wrong side of a jump at `t_j` the read would take the limit from before it.
    fn snap(&self, q: f64) -> f64 {
        let j = self.ts.partition_point(|&t| t < q);
        [j.checked_sub(1), Some(j)]
            .into_iter()
            .flatten()
            .filter_map(|i| self.ts.get(i).copied())
            .find(|&t| merged(t, q))
            .unwrap_or(q)
    }

    /// Drops every node a read at or after `before` can no longer reach: all but the last node at
    /// or before it. Amortized: the vectors are shifted only once the dropped prefix is large.
    fn trim(&mut self, before: f64) {
        let keep_from = self.ts.partition_point(|&t| t <= before).saturating_sub(1);
        if keep_from < 64.max(self.ts.len() / 2) {
            return;
        }
        let w = self.width;
        self.ts.drain(..keep_from);
        self.has_mid.drain(..keep_from);
        self.ys.drain(..keep_from * w);
        self.dys.drain(..keep_from * w);
        self.mid_ys.drain(..keep_from * w);
        self.mid_dys.drain(..keep_from * w);
        if self.jet_width > 0 {
            let jw = self.jet_width;
            self.jets.drain(..keep_from * jw);
            self.mid_jets.drain(..keep_from * jw);
        }
    }

    fn node(&self, i: usize, derivative: bool, out: &mut [f64]) {
        let w = self.width;
        let source = if derivative { &self.dys } else { &self.ys };
        out.copy_from_slice(&source[i * w..(i + 1) * w]);
    }

    fn piece(&self, i: usize, q: f64, derivative: bool, out: &mut [f64]) {
        let w = self.width;
        let (t0, t1) = (self.ts[i], self.ts[i + 1]);
        let h = t1 - t0;
        let s = (q - t0) / h;
        if self.has_mid[i] {
            for (j, value) in out.iter_mut().enumerate() {
                let data = [
                    self.ys[i * w + j],
                    self.ys[i * w + j],
                    self.mid_ys[i * w + j],
                    self.mid_ys[i * w + j],
                    self.ys[(i + 1) * w + j],
                    self.ys[(i + 1) * w + j],
                ];
                let scaled = [
                    h * self.dys[i * w + j],
                    h * self.mid_dys[i * w + j],
                    h * self.dys[(i + 1) * w + j],
                ];
                let (p, dp) = quintic(data, scaled, s);
                *value = if derivative { dp / h } else { p };
            }
            return;
        }
        let (h00, h10, h01, h11) = if derivative {
            (
                6.0 * s * (s - 1.0) / h,
                (1.0 - s) * (1.0 - 3.0 * s),
                -6.0 * s * (s - 1.0) / h,
                s * (3.0 * s - 2.0),
            )
        } else {
            (
                (1.0 + 2.0 * s) * (1.0 - s) * (1.0 - s),
                h * s * (1.0 - s) * (1.0 - s),
                s * s * (3.0 - 2.0 * s),
                h * s * s * (s - 1.0),
            )
        };
        for (j, value) in out.iter_mut().enumerate() {
            *value = h00 * self.ys[i * w + j]
                + h10 * self.dys[i * w + j]
                + h01 * self.ys[(i + 1) * w + j]
                + h11 * self.dys[(i + 1) * w + j];
        }
    }

    /// `y(q)` or `y'(q)`; `right` takes the right limit at a time two nodes share. Past the last
    /// node (only a stepper's probe for its first step goes there) the last piece is extended.
    fn eval(&self, q: f64, right: bool, derivative: bool, out: &mut [f64]) {
        let len = self.ts.len();
        let extend = |out: &mut [f64]| {
            if len >= 2 && self.ts[len - 1] > self.ts[len - 2] {
                self.piece(len - 2, q, derivative, out);
            } else {
                let w = self.width;
                for (j, value) in out.iter_mut().enumerate() {
                    let (y, dy) = (self.ys[(len - 1) * w + j], self.dys[(len - 1) * w + j]);
                    *value = if derivative {
                        dy
                    } else {
                        y + (q - self.ts[len - 1]) * dy
                    };
                }
            }
        };
        if right {
            let i = self.ts.partition_point(|&t| t <= q).saturating_sub(1);
            if self.ts[i] == q && (!derivative || i + 1 >= len || self.ts[i + 1] == q) {
                return self.node(i, derivative, out);
            }
            if i + 1 >= len {
                return extend(out);
            }
            self.piece(i, q, derivative, out);
        } else {
            let j = self.ts.partition_point(|&t| t < q);
            if j >= len {
                return extend(out);
            }
            if self.ts[j] == q && (!derivative || j == 0 || self.ts[j - 1] == q) {
                return self.node(j, derivative, out);
            }
            self.piece(j.max(1) - 1, q, derivative, out);
        }
    }

    /// Appends the time jets of the node just pushed (and of the midpoint of the piece it ends,
    /// where that piece has one): the rows [`Self::eval_jets`] reads. Only the carriers of second
    /// order and above store jets; the first-order driver's store has none.
    fn push_jets(&mut self, node: &[f64], mid: Option<&[f64]>) {
        let w = self.jet_width;
        self.jets.extend_from_slice(&node[..w]);
        self.mid_jets.extend(std::iter::repeat_n(0.0, w));
        if let Some(mid) = mid {
            let i = self.ts.len() - 2;
            self.mid_jets[i * w..(i + 1) * w].copy_from_slice(&mid[..w]);
        }
    }

    /// The stored time jets at `q` (blocks of `width / blocks` entries, the `b`-th the
    /// `(b + 2)`-th time derivative): on a piece, an entry whose derivative the next block holds
    /// (`sloped`) is the Hermite interpolant through the piece's ends and midpoint with that
    /// derivative (a quintic), and any other (the next block carries one derivative order fewer)
    /// the quadratic through the same three values. Each is computed at its node from the
    /// dynamics, so no stored value is differentiated in time. A node two pieces share is taken on
    /// the `right` or left, as [`Self::eval`] takes it.
    fn eval_jets(
        &self,
        q: f64,
        right: bool,
        blocks: usize,
        sloped: &[bool],
        out: &mut [f64],
    ) -> Result<()> {
        let w = self.jet_width;
        let len = self.ts.len();
        let rows = self.jets.len() / w.max(1);
        let node = |i: usize, out: &mut [f64]| -> Result<()> {
            if i >= rows {
                return Err(MantraError::Numerical(format!(
                    "the delayed read at t = {q} reached a node whose time jets are not stored yet"
                )));
            }
            out.copy_from_slice(&self.jets[i * w..(i + 1) * w]);
            Ok(())
        };
        let piece = if right {
            let i = self.ts.partition_point(|&t| t <= q).saturating_sub(1);
            if self.ts[i] == q {
                return node(i, out);
            }
            i
        } else {
            let j = self.ts.partition_point(|&t| t < q);
            if j < len && self.ts[j] == q {
                return node(j, out);
            }
            j.max(1) - 1
        };
        // Past the last node (a stepper's probe for its first step) the last node's jets hold.
        if piece + 1 >= len {
            return node(len - 1, out);
        }
        if piece + 1 >= rows {
            return node(piece + 1, out);
        }
        let (t0, t1) = (self.ts[piece], self.ts[piece + 1]);
        let h = t1 - t0;
        let s = (q - t0) / h;
        let block = w / blocks;
        let (a, b) = (&self.jets[piece * w..], &self.jets[(piece + 1) * w..]);
        let m = &self.mid_jets[piece * w..];
        let has_mid = self.has_mid[piece];
        for (e, value) in out.iter_mut().enumerate().take(w) {
            let top = e / block + 1 == blocks || !sloped[e];
            *value = match (has_mid, top) {
                (true, false) => {
                    let d = e + block;
                    quintic(
                        [a[e], a[e], m[e], m[e], b[e], b[e]],
                        [h * a[d], h * m[d], h * b[d]],
                        s,
                    )
                    .0
                }
                (true, true) => {
                    a[e] * 2.0 * (s - 0.5) * (s - 1.0) - m[e] * 4.0 * s * (s - 1.0)
                        + b[e] * 2.0 * s * (s - 0.5)
                }
                (false, false) => {
                    let d = e + block;
                    (1.0 + 2.0 * s) * (1.0 - s) * (1.0 - s) * a[e]
                        + h * s * (1.0 - s) * (1.0 - s) * a[d]
                        + s * s * (3.0 - 2.0 * s) * b[e]
                        + h * s * s * (s - 1.0) * b[d]
                }
                (false, true) => (1.0 - s) * a[e] + s * b[e],
            };
        }
        Ok(())
    }
}

/// A state's declared history, evaluated once where it does not vary.
enum PastSource {
    Constant(ForwardValue),
    Varying,
    /// A state no delayed leaf reads.
    Unread,
}

/// Which side of a time two nodes share each delayed read takes.
#[derive(Clone, Copy)]
enum Side {
    /// Every lag on the right (`true`) or the left.
    All(bool),
    /// Lag `k` on the right, every other on the left (one lag's share of a jump).
    Only(usize),
}

/// Everything the stepper's closures and the driver both read.
struct Shared {
    plan: Rc<ExecutableModelPlan>,
    compartments: Vec<SemanticId>,
    n: usize,
    /// Derivative directions carried (`0` on the value-only pass).
    p: usize,
    width: usize,
    start: f64,
    lags: Vec<f64>,
    /// Per lag, `d tau / d p` over the carried directions.
    tangents: Vec<Vec<f64>>,
    moves: Vec<bool>,
    /// `(state, lag, slot)` per distinct delayed read.
    reads: Vec<(usize, usize, SemanticId)>,
    past: Vec<PastSource>,
    /// The carriers the declared history is evaluated over.
    past_fixed: BTreeMap<SemanticId, ForwardValue>,
    past_random: BTreeMap<SemanticId, ForwardValue>,
    store: RefCell<Store>,
    segment_start: Cell<f64>,
    infusion: RefCell<Vec<f64>>,
    fixed: RefCell<BTreeMap<SemanticId, ForwardValue>>,
    random: BTreeMap<SemanticId, ForwardValue>,
    smooth: BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    states: RefCell<BTreeMap<SemanticId, ForwardValue>>,
    scratch: RefCell<Vec<ForwardValue>>,
    rows: RefCell<(Vec<f64>, Vec<f64>)>,
    /// The last Jacobian base point `(t, y, F(t, y))`, reused across one Jacobian's columns.
    jacobian_base: RefCell<Option<JacobianBase>>,
}

/// A Jacobian's base point `(t, y, F(t, y))` (in the carried driver, `(t, y, J)`).
type JacobianBase = (f64, Vec<f64>, Vec<f64>);

/// The drive's stops and every discontinuity source, `(time, order)`.
type Schedule = (Vec<Stop>, Vec<(f64, usize)>);

impl Shared {
    /// The past of the state, at `q`: a row of the store (value or rate), or the declared history.
    fn past_row(&self, q: f64, right: bool, rate_needed: bool) -> Result<()> {
        let q = if merged(q, self.start) {
            self.start
        } else {
            self.store.borrow().snap(q)
        };
        let mut rows = self.rows.borrow_mut();
        let (row, rate) = &mut *rows;
        if q < self.start || (q == self.start && !right) {
            row.fill(0.0);
            rate.fill(0.0);
            for (j, past) in self.past.iter().enumerate() {
                let (value, slope) = match past {
                    PastSource::Unread => continue,
                    PastSource::Constant(value) => (value.clone(), 0.0),
                    PastSource::Varying => {
                        let point = self.plan.delay_history(
                            j,
                            q,
                            self.start,
                            &self.past_fixed,
                            &self.past_random,
                            self.p,
                        )?;
                        (point.value, point.slope)
                    }
                };
                row[j] = value.value;
                for d in 0..self.p {
                    row[self.n * (1 + d) + j] = value.derivatives[d];
                }
                rate[j] = slope;
            }
            return Ok(());
        }
        let store = self.store.borrow();
        store.eval(q, right, false, row);
        if rate_needed {
            store.eval(q, right, true, rate);
        }
        Ok(())
    }

    /// `F(t, y)` of the augmented system into `out`: the state's right-hand side and, per carried
    /// direction, its sensitivity's. `false` where the tape left its domain or the past could not
    /// be read (the stepper then sees a non-finite value and shrinks its step).
    fn augmented(&self, t: f64, y: &[f64], side: Side, out: &mut [f64]) -> bool {
        let ok = self.augmented_checked(t, y, side, out).unwrap_or(false);
        if !ok {
            out.fill(f64::NAN);
        }
        ok
    }

    fn augmented_checked(&self, t: f64, y: &[f64], side: Side, out: &mut [f64]) -> Result<bool> {
        let (n, p) = (self.n, self.p);
        {
            let mut states = self.states.borrow_mut();
            for (i, id) in self.compartments.iter().enumerate() {
                let leaf = states.get_mut(id).expect("a leaf per compartment");
                leaf.value = y[i];
                for d in 0..p {
                    leaf.derivatives[d] = y[n * (1 + d) + i];
                }
            }
        }
        let mut fixed = self.fixed.borrow_mut();
        for (id, interpolator) in &self.smooth {
            if let Some(slot) = fixed.get_mut(id) {
                slot.value = interpolator.value_at(t);
            }
        }
        for k in 0..self.lags.len() {
            let right = match side {
                Side::All(right) => right,
                Side::Only(only) => only == k,
            };
            let q = t - self.lags[k];
            let rate_needed = p > 0 && self.moves[k];
            self.past_row(q, right, rate_needed)?;
            let rows = self.rows.borrow();
            let (row, rate) = &*rows;
            for (j, lag, slot) in &self.reads {
                if *lag != k {
                    continue;
                }
                let leaf = fixed.get_mut(slot).expect("a slot per delayed read");
                leaf.value = row[*j];
                for d in 0..p {
                    let mut value = row[n * (1 + d) + j];
                    if rate_needed {
                        value -= rate[*j] * self.tangents[k][d];
                    }
                    leaf.derivatives[d] = value;
                }
            }
        }
        let states = self.states.borrow();
        let mut scratch = self.scratch.borrow_mut();
        if tape_forward(&self.plan, &fixed, &self.random, &states, &mut scratch).is_err() {
            return Ok(false);
        }
        let infusion = self.infusion.borrow();
        for i in 0..n {
            let rate = self.plan.ode_tape_compartment(&scratch, i)?;
            out[i] = rate.value + infusion[i];
            for d in 0..p {
                out[n * (1 + d) + i] = rate.derivatives[d];
            }
        }
        Ok(out.iter().all(|v| v.is_finite()))
    }
}

/// One stop of the drive: records due there, and whether a propagated discontinuity lies there.
struct Stop {
    time: f64,
    /// Indices into the lowered event stream.
    records: Vec<usize>,
    breakpoint: bool,
    /// Lags through which a jump of the state (order 0) reaches this stop.
    jump_lags: Vec<usize>,
}

/// Where the drive stands between restarts.
struct Progress {
    t: f64,
    y: Vec<f64>,
    carried_step: Option<f64>,
    index: usize,
}

fn merged(a: f64, b: f64) -> bool {
    (a - b).abs() <= BREAKPOINT_MERGE * a.abs().max(b.abs()).max(1.0)
}

/// The breakpoints a jump or kink at each source propagates to, by every lag, to
/// [`BREAKPOINT_DEPTH`], up to `end`: `(time, jump lag)`, the lag set where the source jumps the
/// state (order 0) and this is its first generation.
fn propagate(sources: &[(f64, usize)], lags: &[f64], end: f64) -> Vec<(f64, Option<usize>)> {
    let mut found = Vec::new();
    let mut frontier: Vec<(f64, usize)> = sources.to_vec();
    while let Some((time, order)) = frontier.pop() {
        if order >= BREAKPOINT_DEPTH {
            continue;
        }
        for (k, lag) in lags.iter().enumerate() {
            let next = time + lag;
            if next <= end || merged(next, end) {
                found.push((next, (order == 0).then_some(k)));
                frontier.push((next, order + 1));
            }
        }
    }
    found
}

/// The drive's stops: every record's time and every breakpoint the `sources` (the history's
/// knots and the state start, as the caller found them) and the records' jumps propagate to.
/// Returns the stops in time order and every source, the records' included.
fn schedule(
    events: &[mantra_data::EventRecord],
    start: f64,
    mut sources: Vec<(f64, usize)>,
    lags: &[f64],
    end: f64,
) -> Result<Schedule> {
    for record in events.iter() {
        let order = match &record.event {
            EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::Dose { .. }
            | EventKind::Reset { .. } => 0,
            EventKind::InfusionStart { .. } | EventKind::InfusionStop { .. } => 1,
            _ => continue,
        };
        sources.push((record.time, order));
    }
    let mut stops: Vec<Stop> = Vec::new();
    fn index_of(stops: &mut Vec<Stop>, time: f64) -> usize {
        if let Some(i) = stops.iter().position(|s| merged(s.time, time)) {
            return i;
        }
        stops.push(Stop {
            time,
            records: Vec::new(),
            breakpoint: false,
            jump_lags: Vec::new(),
        });
        stops.len() - 1
    }
    for (r, record) in events.iter().enumerate() {
        if record.time < start && !merged(record.time, start) {
            return Err(MantraError::Validation(format!(
                "a record at t = {} lies before the state start {start}",
                record.time
            )));
        }
        let i = index_of(&mut stops, record.time);
        stops[i].records.push(r);
    }
    for (time, jump_lag) in propagate(&sources, lags, end) {
        if time <= start || merged(time, start) {
            continue;
        }
        let i = index_of(&mut stops, time);
        stops[i].breakpoint = true;
        if let Some(k) = jump_lag {
            if !stops[i].jump_lags.contains(&k) {
                stops[i].jump_lags.push(k);
            }
        }
    }
    stops.sort_by(|a, b| a.time.total_cmp(&b.time));
    Ok((stops, sources))
}

/// Entry point: [`super::simulate_subject_ode_forward`] for a plan with delays.
pub(super) fn simulate_subject_delayed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    value_only: bool,
    solver: GenericOdeSolverPolicy,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, ForwardValue)>> {
    simulate_subject_delayed_with(
        model,
        subject,
        fixed,
        random,
        value_only,
        solver,
        probes,
        PRODUCTION_PIECES,
    )
}

fn refuse(message: String) -> MantraError {
    MantraError::Unsupported(format!("{message} (issue #22, DDE slice 1)"))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_delayed_with(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed_in: &BTreeMap<SemanticId, ForwardValue>,
    random_in: &BTreeMap<SemanticId, ForwardValue>,
    value_only: bool,
    solver: GenericOdeSolverPolicy,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    pieces: HistoryPieces,
) -> Result<Vec<(Prediction, ForwardValue)>> {
    let ode = generic_ode_kernel(model)?;
    let delays = model
        .delays()
        .ok_or_else(|| refuse("the delayed driver was reached for a plan with no delays".into()))?;
    let method = if value_only {
        solver.value_only
    } else {
        solver.first_order
    };
    if !matches!(
        method,
        GenericOdeSolverMethod::Bdf | GenericOdeSolverMethod::Tsit45
    ) {
        return Err(refuse(format!(
            "a model with delayed states is solved by the method of steps on bdf or tsit45 only, \
and the {} pass selects {method:?}",
            if value_only {
                "value-only"
            } else {
                "first-order"
            }
        )));
    }
    let integration = Integration::of(&solver)?;
    if integration.affine_split {
        return Err(refuse(
            "the affine_split backend does not carry delayed states".into(),
        ));
    }
    if matches!(
        integration.linear_solver,
        mantra_model::GenericOdeLinearSolver::Sparse
    ) {
        return Err(refuse(
            "the sparse linear solver is not offered for a model with delayed states; select \
dense or auto (which is dense here)"
                .into(),
        ));
    }
    if !value_only && integration.sensitivity_error_control == SensitivityErrorControl::Excluded {
        return Err(refuse(
            "a model with delayed states tests its sensitivities with its state; \
`sensitivity_error_control = excluded` is not offered"
                .into(),
        ));
    }
    crate::steady_state::refuse(subject, "a model with delayed states")?;
    if subject.start_equilibration().is_some() {
        return Err(refuse(
            "an equilibrated state start is not offered for a model with delayed states: its \
history must be declared"
                .into(),
        ));
    }
    super::require_bound_covariates(model, fixed_in)?;
    super::check_endpoint_readouts(model)?;

    let dimension = fixed_in
        .values()
        .next()
        .map_or(0, |value| value.derivatives.len());
    let p = if value_only { 0 } else { dimension };
    let n = ode.compartments.len();
    let width = n * (1 + p);
    let start = subject.state_start();

    let initial = crate::initial_state::InitialState::evaluate(model, subject, |time| {
        model.initial_state_forward(fixed_in, random_in, dimension, time)
    })?;
    let mut fixed = fixed_in.clone();
    let mut breakpoints = crate::covariates::generic_ode_breakpoints(model, subject)?;
    let mut jumps = crate::switch_jumps::Jumps::resolve(
        model,
        subject,
        &mut fixed,
        random_in,
        &mut breakpoints,
        solver,
    )?;
    if !breakpoints.is_empty() {
        return Err(refuse(
            "a covariate series, clock switch or deferred dose changes the dynamics partway \
through this subject; the delayed driver does not yet stop at those"
                .into(),
        ));
    }
    let smooth = crate::covariates::resolve_subject_smooth_covariates(model, subject)?;
    let subject_clocks = crate::clocks::SubjectClocks::resolve(model, subject)?;
    let lowered = crate::dose_events::events_for_execution(model, subject)?;
    let dose_context = crate::dose_events::styles::seeded(model, &fixed, random_in);
    let mut scheduler =
        crate::dose_events::EventScheduler::new(model, &lowered, dose_context.as_ref())?;
    scheduler.set_registers(jumps.register_rows());
    let events = &lowered.events;

    // Lags and their tangents over the carried directions.
    let mut lags = Vec::with_capacity(delays.lags.len());
    let mut tangents = Vec::with_capacity(delays.lags.len());
    for lag in &delays.lags {
        let value = lag.forward(&fixed, dimension)?;
        if !(value.value.is_finite() && value.value > 0.0) {
            return Err(MantraError::Validation(format!(
                "a delay lag must be positive and finite, got {}",
                value.value
            )));
        }
        lags.push(value.value);
        tangents.push(if p > 0 {
            value.derivatives.clone()
        } else {
            Vec::new()
        });
    }
    let moves: Vec<bool> = tangents
        .iter()
        .map(|t| t.iter().any(|v| *v != 0.0))
        .collect();
    let shortest = lags.iter().copied().fold(f64::INFINITY, f64::min);
    let longest = lags.iter().copied().fold(0.0, f64::max);
    // A parameter lag reads the rate of the past as well; the store keeps twice the lookback
    // there (owner ruling, issue #22), which also covers a jump correction's two-sided read.
    let lookback = if moves.iter().any(|m| *m) {
        2.0 * longest
    } else {
        longest
    };

    // The carriers: the value-only pass solves values alone.
    let to_carrier = |map: &BTreeMap<SemanticId, ForwardValue>| -> BTreeMap<_, _> {
        if p > 0 {
            map.clone()
        } else {
            map.iter()
                .map(|(id, v)| (id.clone(), ForwardValue::constant(v.value, 0)))
                .collect()
        }
    };
    let past_fixed = to_carrier(&fixed);
    let past_random = to_carrier(random_in);
    let mut carrier_fixed = smooth_covariate_fixed_map(&past_fixed, &smooth, start, p);
    for (_, _, slot) in delays
        .reads
        .iter()
        .map(|read| (read.state, read.lag, &read.slot))
    {
        carrier_fixed.insert(slot.clone(), ForwardValue::constant(0.0, p));
    }
    let reads: Vec<(usize, usize, SemanticId)> = delays
        .reads
        .iter()
        .map(|read| (read.state, read.lag, read.slot.clone()))
        .collect();
    let mut past = Vec::with_capacity(n);
    for j in 0..n {
        let read = reads.iter().any(|(state, _, _)| *state == j);
        past.push(if !read {
            PastSource::Unread
        } else if model.delay_history_varies(j) {
            PastSource::Varying
        } else {
            let point = model.delay_history(j, start, start, &past_fixed, &past_random, p)?;
            PastSource::Constant(point.value)
        });
    }

    let shared = Rc::new(Shared {
        plan: Rc::new(model.clone()),
        compartments: ode.compartments.clone(),
        n,
        p,
        width,
        start,
        lags: lags.clone(),
        tangents: tangents.clone(),
        moves: moves.clone(),
        reads,
        past,
        past_fixed,
        past_random,
        store: RefCell::new(Store::new(width)),
        segment_start: Cell::new(start),
        infusion: RefCell::new(vec![0.0; n]),
        fixed: RefCell::new(carrier_fixed),
        random: to_carrier(random_in),
        smooth: smooth.clone(),
        states: RefCell::new(
            ode.compartments
                .iter()
                .map(|id| (id.clone(), ForwardValue::constant(0.0, p)))
                .collect(),
        ),
        scratch: RefCell::new(Vec::new()),
        rows: RefCell::new((vec![0.0; width], vec![0.0; width])),
        jacobian_base: RefCell::new(None),
    });

    // The state start, then each record at the start (a dose at the start jumps the state away
    // from its history there).
    let mut state = OdeState {
        compartments: (0..n)
            .map(|index| crate::initial_state::amount_or_zero(initial.at_start(), index, dimension))
            .collect(),
        infusion_rates: vec![0.0; n],
        transit_history: Vec::new(),
        time: start,
    };

    // The schedule: sources of discontinuity, propagated, merged with the records.
    let end = events.iter().map(|r| r.time).fold(start, f64::max);
    let mut sources: Vec<(f64, usize)> = Vec::new();
    {
        let mut start_order = 1;
        for (j, past) in shared.past.iter().enumerate() {
            if matches!(past, PastSource::Unread) {
                continue;
            }
            let history =
                model.delay_history(j, start, start, &shared.past_fixed, &shared.past_random, p)?;
            let x0 = to_carrier_value(&state.compartments[j], p);
            if history.value.value != x0.value || history.value.derivatives != x0.derivatives {
                start_order = 0;
            }
            for (time, order) in model.delay_history_knots(j, start) {
                if time < start {
                    sources.push((time, order));
                } else {
                    start_order = start_order.min(order);
                }
            }
        }
        sources.push((start, start_order));
    }
    let (stops, _) = schedule(events, start, sources, &lags, end)?;
    let observed_times: Vec<f64> = events
        .iter()
        .filter(|r| is_observation_like(&r.event))
        .map(|r| r.time)
        .collect();

    let mut predictions = Vec::new();
    let mut context = Context {
        ode,
        model,
        subject,
        shared: &shared,
        initial: &initial,
        dimension,
        fixed: &fixed,
        random: random_in,
        smooth: &smooth,
        subject_clocks: &subject_clocks,
        events,
        stops: &stops,
        observed_times: &observed_times,
        predictions: &mut predictions,
        probes,
        scheduler: &mut scheduler,
        jumps: &mut jumps,
        breakpoints: &mut breakpoints,
    };

    // Records at the state start act before the first node is stored.
    let mut y = vec![0.0; width];
    let mut progress_index = 0;
    if stops.first().is_some_and(|s| merged(s.time, start)) {
        state_to_flat(&state, p, &mut y);
        context.act_at_stop(0, &mut y)?;
        progress_index = 1;
    } else {
        state_to_flat(&state, p, &mut y);
    }
    {
        let mut f = vec![0.0; width];
        if !shared.augmented(start, &y, Side::All(true), &mut f) {
            return Err(MantraError::Numerical(format!(
                "the delayed right-hand side is not finite at the state start t = {start}"
            )));
        }
        shared.store.borrow_mut().push(start, &y, &f, None);
    }
    state.time = start;

    let mut progress = Progress {
        t: start,
        y,
        carried_step: None,
        index: progress_index,
    };
    if progress.index < stops.len() {
        let course = Course {
            stops: &stops,
            pieces,
            shortest,
            lookback,
            step_budget: integration.step_budget,
            method,
            end,
        };
        drive(
            &shared,
            &course,
            &mut |index, y| context.act_at_stop(index, y),
            &mut progress,
            &integration,
        )?;
    }
    let store = shared.store.borrow();
    STORE_PEAK.with(|cell| cell.set((store.peak, store.pushed)));
    drop(store);
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions)
}

fn to_carrier_value(value: &ForwardValue, p: usize) -> ForwardValue {
    if p > 0 {
        value.clone()
    } else {
        ForwardValue::constant(value.value, 0)
    }
}

fn state_to_flat(state: &OdeState, p: usize, y: &mut [f64]) {
    let n = state.compartments.len();
    for (i, value) in state.compartments.iter().enumerate() {
        y[i] = value.value;
        for d in 0..p {
            y[n * (1 + d) + i] = value.derivatives[d];
        }
    }
}

/// What one drive reads and writes besides the stepper.
struct Context<'c, 's> {
    ode: &'c CompiledOdeComponent,
    model: &'c ExecutableModelPlan,
    subject: &'c SubjectEvents,
    shared: &'c Rc<Shared>,
    initial: &'c crate::initial_state::InitialState<ForwardValue>,
    dimension: usize,
    fixed: &'c BTreeMap<SemanticId, ForwardValue>,
    random: &'c BTreeMap<SemanticId, ForwardValue>,
    smooth: &'c BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    subject_clocks: &'c crate::clocks::SubjectClocks,
    events: &'s [mantra_data::EventRecord],
    stops: &'c [Stop],
    observed_times: &'c [f64],
    predictions: &'c mut Vec<(Prediction, ForwardValue)>,
    probes: Option<&'c mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    scheduler: &'c mut crate::dose_events::EventScheduler<'s, ForwardValue>,
    jumps: &'c mut crate::switch_jumps::Jumps<ForwardValue>,
    breakpoints: &'c mut Vec<crate::covariates::SeriesCovariateBreakpoint>,
}

impl Context<'_, '_> {
    /// Acts at stop `index`, the state `y` (left limits) in hand: the jump correction of a
    /// parameter lag, then each record in order. Returns whether the state or its inflows changed.
    fn act_at_stop(&mut self, index: usize, y: &mut [f64]) -> Result<bool> {
        let shared = Rc::clone(self.shared);
        let (n, p) = (shared.n, shared.p);
        let stop = &self.stops[index];
        let time = stop.time;
        let mut changed = false;
        if p > 0 && stop.breakpoint {
            for &k in &stop.jump_lags {
                if !shared.moves[k] {
                    continue;
                }
                let mut minus = vec![0.0; shared.width];
                let mut plus = vec![0.0; shared.width];
                if !shared.augmented(time, y, Side::All(false), &mut minus)
                    || !shared.augmented(time, y, Side::Only(k), &mut plus)
                {
                    return Err(MantraError::Numerical(format!(
                        "the delayed right-hand side is not finite at the breakpoint t = {time}"
                    )));
                }
                let jumped = (0..n).any(|i| minus[i] != plus[i]);
                if !jumped {
                    continue;
                }
                let band = KINK_BAND * time.abs().max(1.0);
                let lo = self.observed_times.partition_point(|&t| t < time - band);
                if self
                    .observed_times
                    .get(lo)
                    .is_some_and(|&t| t <= time + band)
                {
                    return Err(MantraError::Unsupported(format!(
                        "a record at t = {} lies on a breakpoint at t = {time} that a parameter \
lag moves: the state's derivative jumps there, so the record has no derivative in the lag. Its \
value is computed on the value pass; the first-order pass refuses it within a band of {KINK_BAND} \
relative to max(1, |t|) (issue #22, DDE slice 1)",
                        self.observed_times[lo]
                    )));
                }
                for d in 0..p {
                    let tangent = shared.tangents[k][d];
                    if tangent == 0.0 {
                        continue;
                    }
                    for i in 0..n {
                        y[n * (1 + d) + i] += (minus[i] - plus[i]) * tangent;
                    }
                }
                changed = true;
            }
        }
        if stop.records.is_empty() {
            return Ok(changed);
        }
        let mut state = OdeState {
            compartments: (0..n)
                .map(|i| ForwardValue {
                    value: y[i],
                    derivatives: if p > 0 {
                        (0..p).map(|d| y[n * (1 + d) + i]).collect()
                    } else {
                        vec![0.0; self.dimension]
                    },
                })
                .collect(),
            infusion_rates: shared.infusion.borrow().clone(),
            transit_history: Vec::new(),
            time,
        };
        let before_rates = state.infusion_rates.clone();
        for &r in &stop.records {
            let record = &self.events[r];
            apply_ode_boundary_effect(
                self.ode,
                self.model,
                self.initial,
                self.dimension,
                &mut state,
                record,
                Some(crate::dose_events::DoseSite::subject(self.scheduler)),
                Some((&mut *self.jumps, &mut *self.breakpoints)),
            )?;
            if !self.breakpoints.is_empty() {
                return Err(refuse(
                    "a dose deferred to a later time is not offered for a model with delayed \
states"
                        .into(),
                ));
            }
            self.jumps
                .after_record(record.source_row, &state.compartments);
            let record_fixed = fixed_at_record(
                self.fixed,
                self.smooth,
                &self
                    .subject_clocks
                    .at(self.subject, record.time, Some(record.source_row)),
                self.model.reads_time,
                record.time,
                self.dimension,
            );
            push_value_prediction_or_probe(
                self.predictions,
                self.probes.as_deref_mut(),
                self.subject,
                record,
                &state,
                self.model,
                &record_fixed,
                self.random,
            )?;
        }
        for (i, value) in state.compartments.iter().enumerate() {
            if y[i] != value.value {
                changed = true;
                y[i] = value.value;
            }
            for d in 0..p {
                if y[n * (1 + d) + i] != value.derivatives[d] {
                    changed = true;
                    y[n * (1 + d) + i] = value.derivatives[d];
                }
            }
        }
        if state.infusion_rates != before_rates {
            changed = true;
            *shared.infusion.borrow_mut() = state.infusion_rates;
        }
        Ok(changed)
    }
}

/// What the stepper's closures and the stop loop read of one carried system: the first-order
/// driver's [`Shared`] or a carrier of second order and above ([`carried`]).
trait System: 'static {
    fn width(&self) -> usize;
    fn store(&self) -> &RefCell<Store>;
    fn segment_start(&self) -> &Cell<f64>;
    /// Forgets the Jacobian's base point (a restart or a stop moved the state).
    fn clear_jacobian(&self);
    /// `F(t, y)` of the augmented system; `false` (and `NaN`s) where it could not be evaluated.
    fn augmented(&self, t: f64, y: &[f64], side: Side, out: &mut [f64]) -> bool;
    /// The Newton iteration's Jacobian times `v` at `(t, x)`: it only steers the implicit
    /// stepper's iteration, never the solution its error test accepts.
    fn jacobian_product(&self, t: f64, x: &[f64], v: &[f64], out: &mut [f64]);
    /// The absolute tolerance of each slot of the augmented state.
    fn atol(&self, integration: &Integration) -> Result<Vec<f64>>;
    /// Called after every node is stored (its delayed reads on the `right` of a shared time or
    /// the left): the carriers of second order and above store its time jets here.
    fn stored(&self, right: bool) -> Result<()> {
        let _ = right;
        Ok(())
    }
}

impl System for Shared {
    fn width(&self) -> usize {
        self.width
    }

    fn store(&self) -> &RefCell<Store> {
        &self.store
    }

    fn segment_start(&self) -> &Cell<f64> {
        &self.segment_start
    }

    fn clear_jacobian(&self) {
        *self.jacobian_base.borrow_mut() = None;
    }

    fn augmented(&self, t: f64, y: &[f64], side: Side, out: &mut [f64]) -> bool {
        Shared::augmented(self, t, y, side, out)
    }

    fn jacobian_product(&self, t: f64, xs: &[f64], vs: &[f64], out: &mut [f64]) {
        // A directional difference of the augmented right-hand side.
        let width = self.width;
        if vs.iter().any(|e| e.is_nan()) {
            for value in out.iter_mut().take(width) {
                *value = f64::NAN;
            }
            return;
        }
        let scale = vs.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
        if scale == 0.0 {
            for value in out.iter_mut().take(width) {
                *value = 0.0;
            }
            return;
        }
        let right = t <= self.segment_start.get();
        let base = {
            let cached = self.jacobian_base.borrow();
            cached
                .as_ref()
                .filter(|(at, point, _)| *at == t && *point == xs)
                .map(|(_, _, f)| f.clone())
        };
        let f0 = base.unwrap_or_else(|| {
            let mut f0 = vec![0.0; width];
            Shared::augmented(self, t, xs, Side::All(right), &mut f0);
            *self.jacobian_base.borrow_mut() = Some((t, xs.to_vec(), f0.clone()));
            f0
        });
        let size = xs.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
        let eps = 1e-7 * (1.0 + size) / scale;
        let moved: Vec<f64> = xs.iter().zip(vs).map(|(x, v)| x + eps * v).collect();
        let mut f1 = vec![0.0; width];
        Shared::augmented(self, t, &moved, Side::All(right), &mut f1);
        for i in 0..width {
            out[i] = (f1[i] - f0[i]) / eps;
        }
    }

    fn atol(&self, integration: &Integration) -> Result<Vec<f64>> {
        let per_state = integration.atol_for_states(&self.compartments)?;
        let mut atol = per_state.clone();
        for _ in 0..self.p {
            atol.extend(per_state.iter().map(|a| a * integration.deriv_atol_factor));
        }
        debug_assert_eq!(atol.len(), self.n * (1 + self.p));
        Ok(atol)
    }
}

/// The stops one drive runs through and the settings it runs them with.
struct Course<'c> {
    stops: &'c [Stop],
    pieces: HistoryPieces,
    shortest: f64,
    lookback: f64,
    step_budget: usize,
    method: GenericOdeSolverMethod,
    end: f64,
}

/// What the driver does at a stop: `act(index, y)` acts at stop `index` on the state `y` (left
/// limits) and returns whether the state or its inflows changed.
type Act<'a> = dyn FnMut(usize, &mut [f64]) -> Result<bool> + 'a;

/// Restarts the stepper at every breakpoint and state change until the last stop.
fn drive<S: System>(
    shared: &Rc<S>,
    course: &Course<'_>,
    act: &mut Act<'_>,
    progress: &mut Progress,
    integration: &Integration,
) -> Result<()> {
    let width = shared.width();
    let restart_state = Rc::new(RefCell::new(progress.y.clone()));

    let rhs_shared = Rc::clone(shared);
    let rhs = move |x: &V, _p: &V, t: f64, out: &mut V| {
        let xs: Vec<f64> = (0..width).map(|i| x.get_index(i)).collect();
        let right = t <= rhs_shared.segment_start().get();
        let mut f = vec![0.0; width];
        rhs_shared.augmented(t, &xs, Side::All(right), &mut f);
        for (i, value) in f.iter().enumerate() {
            out[i] = *value;
        }
    };
    let jac_shared = Rc::clone(shared);
    let jac = move |x: &V, _p: &V, t: f64, v: &V, out: &mut V| {
        let xs: Vec<f64> = (0..width).map(|i| x.get_index(i)).collect();
        let vs: Vec<f64> = (0..width).map(|i| v.get_index(i)).collect();
        let mut product = vec![0.0; width];
        jac_shared.jacobian_product(t, &xs, &vs, &mut product);
        for (i, value) in product.iter().enumerate() {
            out[i] = *value;
        }
    };
    let init_state = Rc::clone(&restart_state);
    let init = move |_p: &V, _t: f64, out: &mut V| {
        let state = init_state.borrow();
        for (i, value) in state.iter().enumerate() {
            out[i] = *value;
        }
    };
    let atol = shared.atol(integration)?;
    let mut problem = OdeBuilder::<M>::new()
        .rtol(integration.rtol)
        .atol(atol)
        .rhs_implicit(rhs, jac)
        .init(init, width)
        .build()
        .map_err(|e| ode_solver_failure("generic_ode delayed solve setup failed", e))?;
    generic_ode_solver_options(&mut problem, course.method, course.step_budget);

    loop {
        problem.t0 = progress.t;
        restart_state.borrow_mut().clone_from(&progress.y);
        shared.segment_start().set(progress.t);
        shared.clear_jacobian();
        let done = match course.method {
            GenericOdeSolverMethod::Bdf => {
                let mut solver = problem
                    .bdf::<LS>()
                    .map_err(|e| ode_solver_failure("generic_ode delayed bdf setup failed", e))?;
                advance(&mut solver, shared, course, act, progress)?
            }
            GenericOdeSolverMethod::Tsit45 => {
                let mut solver = problem.tsit45().map_err(|e| {
                    ode_solver_failure("generic_ode delayed tsit45 setup failed", e)
                })?;
                advance(&mut solver, shared, course, act, progress)?
            }
            other => unreachable!("refused before the drive: {other:?}"),
        };
        if done {
            return Ok(());
        }
    }
}

/// The solution at the solver's time (never BDF's predictor), refused where it is not finite.
fn solution_vec<'a, Eqn, S>(solver: &S, width: usize) -> Result<Vec<f64>>
where
    Eqn: OdeEquations<T = f64, V = V> + 'a,
    S: StepSolution<'a, Eqn>,
{
    let y = solver.solution()?;
    require_finite_step(&*y, solver.state().t)?;
    Ok((0..width).map(|i| y.get_index(i)).collect())
}

/// Steps `solver` through the stops until one asks for a restart (`false`) or the last is
/// reached (`true`).
fn advance<'a, Eqn, Sol, S>(
    solver: &mut Sol,
    shared: &Rc<S>,
    context: &Course<'_>,
    act: &mut Act<'_>,
    progress: &mut Progress,
) -> Result<bool>
where
    Eqn: OdeEquations<T = f64, V = V> + 'a,
    Sol: StepSolution<'a, Eqn>,
    S: System,
{
    let width = shared.width();
    if let Some(carried) = progress.carried_step {
        let floor = RESTART_STEP_FLOOR * carried;
        if solver.state().h < floor {
            *solver.state_mut().h = floor;
        }
    }
    let cap = match context.pieces {
        HistoryPieces::Quintic => context.shortest,
        HistoryPieces::Cubic { cap } => context.shortest * cap.min(1.0),
    };
    let mut count = StepCount::start(context.step_budget);
    let horizon_start = progress.t;
    loop {
        let Some(event) = context.stops.get(progress.index) else {
            return Ok(true);
        };
        let rolling = shared.segment_start().get() + cap;
        let at_event = event.time <= rolling || merged(event.time, rolling);
        let target = if at_event { event.time } else { rolling };
        let mut stop_time = StopTime::new(target);
        loop {
            stop_time
                .arm(solver)
                .map_err(|e| ode_solver_failure("generic_ode delayed solve failed", e))?;
            let before = solver.state().t;
            let reason = solver
                .step()
                .map_err(|e| ode_solver_failure("generic_ode delayed solve failed", e))?;
            let reason = stop_time.stopped(solver, reason);
            let t = solver.state().t;
            count.take(t - horizon_start, context.end - horizon_start)?;
            let reached = matches!(reason, diffsol::OdeSolverStopReason::TstopReached);
            if !reached {
                progress.carried_step = Some(t - before);
            }
            let y = solution_vec(solver, width)?;
            let mut dy = vec![0.0; width];
            shared.augmented(t, &y, Side::All(false), &mut dy);
            let mid = match context.pieces {
                HistoryPieces::Cubic { .. } => None,
                HistoryPieces::Quintic => {
                    let previous = shared.store().borrow().last_time();
                    let t_mid = 0.5 * (previous + t);
                    let at = solver.interpolate(t_mid).map_err(|e| {
                        ode_solver_failure("generic_ode delayed dense output failed", e)
                    })?;
                    let y_mid: Vec<f64> = (0..width).map(|i| at.get_index(i)).collect();
                    let mut dy_mid = vec![0.0; width];
                    shared.augmented(t_mid, &y_mid, Side::All(false), &mut dy_mid);
                    Some((y_mid, dy_mid))
                }
            };
            {
                let mut store = shared.store().borrow_mut();
                store.push(t, &y, &dy, mid.as_ref().map(|(a, b)| (&a[..], &b[..])));
                store.trim(t - context.lookback);
            }
            shared.stored(false)?;
            if reached {
                break;
            }
        }
        progress.t = target;
        shared.segment_start().set(target);
        shared.clear_jacobian();
        if !at_event {
            continue;
        }
        let mut y = solution_vec(solver, width)?;
        let changed = act(progress.index, &mut y)?;
        let breakpoint = event.breakpoint;
        if breakpoint || changed {
            let mut f = vec![0.0; width];
            if !shared.augmented(target, &y, Side::All(true), &mut f) {
                return Err(MantraError::Numerical(format!(
                    "the delayed right-hand side is not finite after the stop at t = {target}"
                )));
            }
            shared.store().borrow_mut().push(target, &y, &f, None);
            shared.stored(true)?;
        }
        progress.index += 1;
        if progress.index >= context.stops.len() {
            return Ok(true);
        }
        if breakpoint || changed {
            progress.y = y;
            return Ok(false);
        }
    }
}

pub(super) mod carried;

#[cfg(test)]
mod tests;
