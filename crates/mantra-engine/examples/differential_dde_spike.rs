//! Research spike E3 of issue #22 (delay differential equations with constant lags), not a
//! scientific-invariant gate and not wired into `just validation`.
//!
//! Question: can MANTRA integrate and differentiate `x'(t) = f(x(t), x(t - tau_1), ..., p)` with
//! constant lags (literal or parameter) and an explicit history `x = phi(t)` for `t <= t0`, by the
//! method of steps over the diffsol driver it already has?
//!
//! The method under test, built here from diffsol 0.16.2 directly (no production code is changed):
//!
//! - one diffsol problem whose right-hand side closure reads the delayed states from a growing
//!   Hermite history of accepted steps (`History`: `(t, y, y')` per accepted step, flat arrays, two
//!   nodes at one time where a jump or a derivative jump sits);
//! - stop times no further apart than the shortest lag (diffsol 0.16.2 has no maximum step), so
//!   no step reaches past the stored history;
//! - a restart (a fresh solver from the same problem, `t0` moved) at each bolus and, by policy, at
//!   each propagated breakpoint `t_j + k tau`;
//! - first-order forward sensitivities as an augmented system whose history also holds the
//!   sensitivities, the lag tangent `-x'(t - tau) dtau/dp`, and the sensitivity jump
//!   `(f^- - f^+) dtau/dp` at `t_j + tau` where an order-0 jump at `t_j` propagates through a
//!   parameter lag.
//!
//! The oracles are `mantra_reference::dde`: the exact method-of-steps closed form of
//! `y' = b y + a y(t - tau)` with boluses by superposition, and a fixed-step RK4 with its own
//! Hermite store and step halving. Derivatives are checked against Richardson-extrapolated central
//! differences of those oracles.
//!
//! Run with `cargo run --release -p mantra-engine --example differential_dde_spike`; it writes
//! `validation/differential_classes/reports/dde.json`.
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use diffsol::{
    NalgebraLU, NalgebraMat, NalgebraVec, OdeBuilder, OdeEquations, OdeSolverMethod,
    OdeSolverStopReason, Vector as _,
};
use mantra_reference::dde::{
    rk4_converged, rk4_method_of_steps, DelaySystem, LinearDelayClosedForm, LinearDelayProblem,
};
use serde_json::{json, Value};

type M = NalgebraMat<f64>;
type V = NalgebraVec<f64>;
type LS = NalgebraLU<f64>;

const MERGE: f64 = 1e-12;

// ---------------------------------------------------------------------------------------------
// Models

struct Partials {
    /// `df/dx`, row-major `n x n`.
    x: Vec<f64>,
    /// `df/dx(t - tau_k)` per lag, row-major `n x n`.
    delayed: Vec<Vec<f64>>,
    /// `df/dp`, row-major `n x np`.
    p: Vec<f64>,
}

trait DelayModel {
    fn dimension(&self) -> usize;
    fn parameters(&self) -> usize;
    fn parameter_names(&self) -> Vec<&'static str>;
    fn lags(&self) -> Vec<f64>;
    /// `d tau_k / d p`.
    fn lag_tangent(&self, lag: usize, parameter: usize) -> f64;
    fn initial(&self) -> Vec<f64>;
    fn history(&self, t: f64) -> Vec<f64>;
    fn history_derivative(&self, t: f64) -> Vec<f64>;
    fn boluses(&self) -> Vec<(f64, Vec<f64>)>;
    fn rhs(&self, t: f64, x: &[f64], delayed: &[Vec<f64>], out: &mut [f64]);
    fn partials(&self, t: f64, x: &[f64], delayed: &[Vec<f64>]) -> Partials;
}

/// `x' = b x + a x(t - tau)`, parameters `[a, b, tau]`.
#[derive(Clone)]
struct LinearDelay {
    a: f64,
    b: f64,
    tau: f64,
    history: f64,
    initial: f64,
    boluses: Vec<(f64, f64)>,
}

impl LinearDelay {
    fn with_parameter(&self, index: usize, value: f64) -> Self {
        let mut copy = self.clone();
        match index {
            0 => copy.a = value,
            1 => copy.b = value,
            _ => copy.tau = value,
        }
        copy
    }
    fn parameter(&self, index: usize) -> f64 {
        [self.a, self.b, self.tau][index]
    }
    fn exact(&self, times: &[f64]) -> Vec<f64> {
        LinearDelayProblem {
            a: self.a,
            b: self.b,
            tau: self.tau,
            history: self.history,
            initial: self.initial,
            boluses: self.boluses.clone(),
        }
        .values(times)
        .expect("closed form")
    }
}

impl DelayModel for LinearDelay {
    fn dimension(&self) -> usize {
        1
    }
    fn parameters(&self) -> usize {
        3
    }
    fn parameter_names(&self) -> Vec<&'static str> {
        vec!["a", "b", "tau"]
    }
    fn lags(&self) -> Vec<f64> {
        vec![self.tau]
    }
    fn lag_tangent(&self, _lag: usize, parameter: usize) -> f64 {
        if parameter == 2 {
            1.0
        } else {
            0.0
        }
    }
    fn initial(&self) -> Vec<f64> {
        vec![self.initial]
    }
    fn history(&self, _t: f64) -> Vec<f64> {
        vec![self.history]
    }
    fn history_derivative(&self, _t: f64) -> Vec<f64> {
        vec![0.0]
    }
    fn boluses(&self) -> Vec<(f64, Vec<f64>)> {
        self.boluses.iter().map(|(t, d)| (*t, vec![*d])).collect()
    }
    fn rhs(&self, _t: f64, x: &[f64], delayed: &[Vec<f64>], out: &mut [f64]) {
        out[0] = self.b * x[0] + self.a * delayed[0][0];
    }
    fn partials(&self, _t: f64, x: &[f64], delayed: &[Vec<f64>]) -> Partials {
        Partials {
            x: vec![self.b],
            delayed: vec![vec![self.a]],
            p: vec![delayed[0][0], x[0], 0.0],
        }
    }
}

/// `x' = -k x + r / (1 + (x(t - tau)/K)^n)`, a delayed negative feedback on production;
/// parameters `[k, r, K, tau]`, `n` literal.
#[derive(Clone)]
struct Feedback {
    k: f64,
    r: f64,
    half: f64,
    hill: i32,
    tau: f64,
    history: f64,
    initial: f64,
    boluses: Vec<(f64, f64)>,
}

impl Feedback {
    fn parameter(&self, index: usize) -> f64 {
        [self.k, self.r, self.half, self.tau][index]
    }
    fn with_parameter(&self, index: usize, value: f64) -> Self {
        let mut copy = self.clone();
        match index {
            0 => copy.k = value,
            1 => copy.r = value,
            2 => copy.half = value,
            _ => copy.tau = value,
        }
        copy
    }
    fn production(&self, delayed: f64) -> f64 {
        self.r / (1.0 + (delayed / self.half).powi(self.hill))
    }
}

impl DelayModel for Feedback {
    fn dimension(&self) -> usize {
        1
    }
    fn parameters(&self) -> usize {
        4
    }
    fn parameter_names(&self) -> Vec<&'static str> {
        vec!["k", "r", "K", "tau"]
    }
    fn lags(&self) -> Vec<f64> {
        vec![self.tau]
    }
    fn lag_tangent(&self, _lag: usize, parameter: usize) -> f64 {
        if parameter == 3 {
            1.0
        } else {
            0.0
        }
    }
    fn initial(&self) -> Vec<f64> {
        vec![self.initial]
    }
    fn history(&self, _t: f64) -> Vec<f64> {
        vec![self.history]
    }
    fn history_derivative(&self, _t: f64) -> Vec<f64> {
        vec![0.0]
    }
    fn boluses(&self) -> Vec<(f64, Vec<f64>)> {
        self.boluses.iter().map(|(t, d)| (*t, vec![*d])).collect()
    }
    fn rhs(&self, _t: f64, x: &[f64], delayed: &[Vec<f64>], out: &mut [f64]) {
        out[0] = -self.k * x[0] + self.production(delayed[0][0]);
    }
    fn partials(&self, _t: f64, x: &[f64], delayed: &[Vec<f64>]) -> Partials {
        let ratio = delayed[0][0] / self.half;
        let g = ratio.powi(self.hill);
        let h = 1.0 / (1.0 + g);
        let n = f64::from(self.hill);
        Partials {
            x: vec![-self.k],
            delayed: vec![vec![
                -self.r * h * h * n * ratio.powi(self.hill - 1) / self.half,
            ]],
            p: vec![-x[0], h, self.r * h * h * n * g / self.half, 0.0],
        }
    }
}

/// `x' = b x + a1 x(t - tau1) + a2 x(t - tau2)`, parameters `[a1, tau1, tau2]`.
#[derive(Clone)]
struct TwoLags {
    a1: f64,
    a2: f64,
    b: f64,
    tau1: f64,
    tau2: f64,
}

impl TwoLags {
    fn parameter(&self, index: usize) -> f64 {
        [self.a1, self.tau1, self.tau2][index]
    }
    fn with_parameter(&self, index: usize, value: f64) -> Self {
        let mut copy = self.clone();
        match index {
            0 => copy.a1 = value,
            1 => copy.tau1 = value,
            _ => copy.tau2 = value,
        }
        copy
    }
}

impl DelayModel for TwoLags {
    fn dimension(&self) -> usize {
        1
    }
    fn parameters(&self) -> usize {
        3
    }
    fn parameter_names(&self) -> Vec<&'static str> {
        vec!["a1", "tau1", "tau2"]
    }
    fn lags(&self) -> Vec<f64> {
        vec![self.tau1, self.tau2]
    }
    fn lag_tangent(&self, lag: usize, parameter: usize) -> f64 {
        if parameter == lag + 1 {
            1.0
        } else {
            0.0
        }
    }
    fn initial(&self) -> Vec<f64> {
        vec![1.0]
    }
    fn history(&self, _t: f64) -> Vec<f64> {
        vec![1.0]
    }
    fn history_derivative(&self, _t: f64) -> Vec<f64> {
        vec![0.0]
    }
    fn boluses(&self) -> Vec<(f64, Vec<f64>)> {
        Vec::new()
    }
    fn rhs(&self, _t: f64, x: &[f64], delayed: &[Vec<f64>], out: &mut [f64]) {
        out[0] = self.b * x[0] + self.a1 * delayed[0][0] + self.a2 * delayed[1][0];
    }
    fn partials(&self, _t: f64, _x: &[f64], delayed: &[Vec<f64>]) -> Partials {
        Partials {
            x: vec![self.b],
            delayed: vec![vec![self.a1], vec![self.a2]],
            p: vec![delayed[0][0], 0.0, 0.0],
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The history store under test

/// Accepted steps' `(t, y, y')`, flat. Two nodes share a time where `y` or `y'` jumps (left limit
/// first). Pieces between nodes are cubic Hermite.
#[derive(Clone)]
struct History {
    width: usize,
    ts: Vec<f64>,
    ys: Vec<f64>,
    dys: Vec<f64>,
    /// Per node: whether the piece starting there carries a midpoint sample `(y, y')` from the
    /// stepper's dense output (a quintic Hermite piece), and the sample.
    has_mid: Vec<bool>,
    mid_ys: Vec<f64>,
    mid_dys: Vec<f64>,
    beyond: Cell<usize>,
}

/// The quintic Hermite through `(0, 1/2, 1)` with values and scaled derivatives, by confluent
/// divided differences, at `s`: `(p(s), dp/ds(s))`.
fn quintic(data: [f64; 6], scaled: [f64; 3], s: f64) -> (f64, f64) {
    let z = [0.0, 0.0, 0.5, 0.5, 1.0, 1.0];
    let mut table = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        table[i][0] = data[i];
    }
    for i in 1..6 {
        table[i][1] = if z[i] == z[i - 1] {
            scaled[i / 2]
        } else {
            (table[i][0] - table[i - 1][0]) / (z[i] - z[i - 1])
        };
    }
    for j in 2..6 {
        for i in j..6 {
            table[i][j] = (table[i][j - 1] - table[i - 1][j - 1]) / (z[i] - z[i - j]);
        }
    }
    let mut p = table[5][5];
    let mut dp = 0.0;
    for j in (0..5).rev() {
        dp = dp * (s - z[j]) + p;
        p = p * (s - z[j]) + table[j][j];
    }
    (p, dp)
}

impl History {
    fn new(width: usize) -> Self {
        Self {
            width,
            ts: Vec::new(),
            ys: Vec::new(),
            dys: Vec::new(),
            has_mid: Vec::new(),
            mid_ys: Vec::new(),
            mid_dys: Vec::new(),
            beyond: Cell::new(0),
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
    }

    fn node(&self, i: usize, out: &mut [f64]) {
        out.copy_from_slice(&self.ys[i * self.width..(i + 1) * self.width]);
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

    /// `y(q)` (or `y'(q)` from the cubic): `right` takes the right limit at a node shared by two
    /// pieces. Past the last node the last piece is extrapolated and counted.
    fn eval(&self, q: f64, right: bool, derivative: bool, out: &mut [f64]) {
        let len = self.ts.len();
        let extrapolate = |out: &mut [f64]| {
            self.beyond.set(self.beyond.get() + 1);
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
            if self.ts[i] == q && !derivative {
                return self.node(i, out);
            }
            if i + 1 >= len {
                return extrapolate(out);
            }
            self.piece(i, q, derivative, out);
        } else {
            let j = self.ts.partition_point(|&t| t < q);
            if j >= len {
                return extrapolate(out);
            }
            if self.ts[j] == q && !derivative {
                return self.node(j, out);
            }
            self.piece(j.max(1) - 1, q, derivative, out);
        }
    }

    /// Bytes a store of this kind holds: `t`, `y`, `y'` per node, and the midpoint sample where
    /// the pieces are quintic.
    fn bytes(&self) -> usize {
        let mids = if self.has_mid.iter().any(|m| *m) {
            self.mid_ys.len() + self.mid_dys.len()
        } else {
            0
        };
        8 * (self.ts.len() + self.ys.len() + self.dys.len() + mids)
    }

    fn bytes_per_node(&self) -> usize {
        self.bytes() / self.ts.len().max(1)
    }

    /// The most nodes inside any window `[t - lookback, t]`, which is what a store trimmed behind
    /// the longest lookback keeps.
    fn window_nodes(&self, lookback: f64) -> usize {
        let mut best = 0;
        let mut start = 0;
        for end in 0..self.ts.len() {
            while self.ts[end] - self.ts[start] > lookback {
                start += 1;
            }
            best = best.max(end - start + 1);
        }
        best
    }
}

// ---------------------------------------------------------------------------------------------
// The driver under test

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Method {
    Bdf,
    Tsit45,
}

impl Method {
    fn name(self) -> &'static str {
        match self {
            Method::Bdf => "bdf",
            Method::Tsit45 => "tsit45",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Breakpoints {
    /// No stop at a propagated breakpoint (boluses still restart).
    None,
    /// Stop there (no step straddles it), keep the solver.
    Stop,
    /// Stop there and restart the solver.
    StopRestart,
}

impl Breakpoints {
    fn name(self) -> &'static str {
        match self {
            Breakpoints::None => "none",
            Breakpoints::Stop => "stop",
            Breakpoints::StopRestart => "stop_restart",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DerivativeSource {
    /// `y'` at a node is the right-hand side re-evaluated at the accepted `(t, y)`.
    Rhs,
    /// `y'` at a node is the solver's own `state().dy` (BDF: `diff[1] / h`, bdf.rs:1476).
    Solver,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HistoryKind {
    /// Cubic Hermite from the step's end values and derivatives.
    Cubic,
    /// Quintic Hermite adding the stepper's dense-output value at each step's midpoint.
    Quintic,
}

impl HistoryKind {
    fn name(self) -> &'static str {
        match self {
            HistoryKind::Cubic => "cubic_hermite",
            HistoryKind::Quintic => "quintic_hermite_dense_midpoint",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Options {
    history: HistoryKind,
    method: Method,
    tolerance: f64,
    breakpoints: Breakpoints,
    propagate_from_boluses: bool,
    jump_correction: bool,
    derivative_source: DerivativeSource,
    sensitivities: bool,
    depth: usize,
    restart_every_stop: bool,
    first_step: FirstStep,
}

/// A restarted solver's first step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FirstStep {
    /// diffsol's estimate `min(100 h0, h1)`, `h0 = 0.01 |y| / |y'|` (state.rs:820-861).
    Diffsol,
    /// The last accepted step that did not end on a stop.
    Carried,
    /// diffsol's estimate, raised to `1e-3` of the carried step where it is smaller.
    Floored,
}

impl FirstStep {
    fn name(self) -> &'static str {
        match self {
            FirstStep::Diffsol => "diffsol_estimate",
            FirstStep::Carried => "carried",
            FirstStep::Floored => "diffsol_estimate_floored_at_1e-3_carried",
        }
    }
}

impl Options {
    fn new(method: Method, tolerance: f64) -> Self {
        Self {
            history: HistoryKind::Quintic,
            method,
            tolerance,
            breakpoints: Breakpoints::StopRestart,
            propagate_from_boluses: true,
            jump_correction: true,
            derivative_source: DerivativeSource::Rhs,
            sensitivities: false,
            depth: 5,
            restart_every_stop: false,
            first_step: FirstStep::Floored,
        }
    }
}

struct Stop {
    time: f64,
    bolus: Option<Vec<f64>>,
    breakpoint: bool,
    /// Lags through which an order-0 jump reaches this time (jump correction).
    jump_lags: Vec<usize>,
    outputs: Vec<usize>,
}

fn schedule(model: &dyn DelayModel, options: &Options, outputs: &[f64], t_end: f64) -> Vec<Stop> {
    let lags = model.lags();
    let t0 = 0.0;
    let continuous = model.initial() == model.history(t0);
    // (time, order, from_bolus, jump_lag)
    let mut found: Vec<(f64, usize, bool, Option<usize>)> = Vec::new();
    let mut frontier: Vec<(f64, usize, bool)> = vec![(t0, usize::from(continuous), false)];
    frontier.extend(model.boluses().iter().map(|(t, _)| (*t, 0, true)));
    while let Some((time, order, from_bolus)) = frontier.pop() {
        if order >= options.depth {
            continue;
        }
        for (k, lag) in lags.iter().enumerate() {
            let next = time + lag;
            if next <= t_end + MERGE {
                found.push((next, order + 1, from_bolus, (order == 0).then_some(k)));
                frontier.push((next, order + 1, from_bolus));
            }
        }
    }
    let mut stops: Vec<Stop> = Vec::new();
    fn add(stops: &mut Vec<Stop>, time: f64) -> usize {
        if let Some(i) = stops.iter().position(|s| (s.time - time).abs() <= MERGE) {
            return i;
        }
        stops.push(Stop {
            time,
            bolus: None,
            breakpoint: false,
            jump_lags: Vec::new(),
            outputs: Vec::new(),
        });
        stops.len() - 1
    }
    for (time, jump) in model.boluses() {
        let i = add(&mut stops, time);
        stops[i].bolus = Some(jump);
    }
    for (index, &time) in outputs.iter().enumerate() {
        let i = add(&mut stops, time);
        stops[i].outputs.push(index);
    }
    add(&mut stops, t_end);
    let keep_breakpoints = options.breakpoints != Breakpoints::None;
    for (time, _order, from_bolus, jump_lag) in found {
        if !keep_breakpoints || (from_bolus && !options.propagate_from_boluses) {
            continue;
        }
        let i = add(&mut stops, time);
        stops[i].breakpoint = true;
        if let Some(k) = jump_lag {
            if !stops[i].jump_lags.contains(&k) {
                stops[i].jump_lags.push(k);
            }
        }
    }
    stops.retain(|s| s.time > t0 + MERGE && s.time <= t_end + MERGE);
    stops.sort_by(|a, b| a.time.total_cmp(&b.time));
    stops
}

struct Shared<'m> {
    model: &'m dyn DelayModel,
    n: usize,
    np: usize,
    width: usize,
    lags: Vec<f64>,
    tangents: Vec<Vec<f64>>,
    history: RefCell<History>,
    segment_start: Cell<f64>,
    solver_rhs: Cell<usize>,
    driver_rhs: Cell<usize>,
    jacobian_products: Cell<usize>,
}

impl Shared<'_> {
    fn delayed_full(&self, q: f64, right: bool) -> Vec<f64> {
        if q < 0.0 || (q == 0.0 && !right) {
            let mut value = self.model.history(q);
            value.resize(self.width, 0.0);
            value
        } else {
            let mut out = vec![0.0; self.width];
            self.history.borrow().eval(q, right, false, &mut out);
            out
        }
    }

    /// `x'(q)`: the history's derivative before `t0`, otherwise `f` at `q` from stored states.
    fn state_rate(&self, q: f64, right: bool) -> Vec<f64> {
        if q < 0.0 || (q == 0.0 && !right) {
            return self.model.history_derivative(q);
        }
        let n = self.n;
        let x = self.delayed_full(q, right)[..n].to_vec();
        let delayed: Vec<Vec<f64>> = self
            .lags
            .iter()
            .map(|lag| self.delayed_full(q - lag, right)[..n].to_vec())
            .collect();
        let mut out = vec![0.0; n];
        self.model.rhs(q, &x, &delayed, &mut out);
        out
    }

    fn state_rhs(&self, t: f64, x: &[f64], right: bool) -> Vec<f64> {
        let delayed: Vec<Vec<f64>> = self
            .lags
            .iter()
            .map(|lag| self.delayed_full(t - lag, right)[..self.n].to_vec())
            .collect();
        let mut out = vec![0.0; self.n];
        self.model.rhs(t, x, &delayed, &mut out);
        out
    }

    fn augmented(&self, t: f64, y: &[f64], right: bool, out: &mut [f64]) {
        let n = self.n;
        let delayed: Vec<Vec<f64>> = self
            .lags
            .iter()
            .map(|lag| self.delayed_full(t - lag, right))
            .collect();
        let states: Vec<Vec<f64>> = delayed.iter().map(|d| d[..n].to_vec()).collect();
        self.model.rhs(t, &y[..n], &states, &mut out[..n]);
        if self.np == 0 {
            return;
        }
        let partials = self.model.partials(t, &y[..n], &states);
        let rates: Vec<Option<Vec<f64>>> = (0..self.lags.len())
            .map(|k| {
                self.tangents[k]
                    .iter()
                    .any(|v| *v != 0.0)
                    .then(|| self.state_rate(t - self.lags[k], right))
            })
            .collect();
        for p in 0..self.np {
            let s = &y[n * (1 + p)..n * (2 + p)];
            for i in 0..n {
                let mut value = partials.p[i * self.np + p];
                for (j, sj) in s.iter().enumerate() {
                    value += partials.x[i * n + j] * sj;
                }
                for (k, lagged) in delayed.iter().enumerate() {
                    for j in 0..n {
                        let mut argument = lagged[n * (1 + p) + j];
                        if let Some(rate) = &rates[k] {
                            argument -= rate[j] * self.tangents[k][p];
                        }
                        value += partials.delayed[k][i * n + j] * argument;
                    }
                }
                out[n * (1 + p) + i] = value;
            }
        }
    }
}

struct Run {
    outputs: Vec<Vec<f64>>,
    steps: usize,
    restarts: usize,
    construction_ns: Vec<u64>,
    wall_ns: u64,
    solver_rhs: usize,
    driver_rhs: usize,
    jacobian_products: usize,
    beyond: usize,
    history: History,
}

struct Progress {
    t: f64,
    carried_step: Option<f64>,
    y: Vec<f64>,
    index: usize,
    steps: usize,
    outputs: Vec<Vec<f64>>,
}

fn vector(y: &V, width: usize) -> Vec<f64> {
    (0..width).map(|i| y.get_index(i)).collect()
}

/// Steps `solver` from its state through the stops until one asks for a restart (`false`) or the
/// end is reached (`true`).
fn advance<'a, Eqn, S>(
    solver: &mut S,
    shared: &Shared<'_>,
    stops: &[Stop],
    options: &Options,
    progress: &mut Progress,
    shortest: f64,
) -> Result<bool, String>
where
    Eqn: OdeEquations<T = f64, V = V> + 'a,
    S: OdeSolverMethod<'a, Eqn>,
{
    let width = shared.width;
    let n = shared.n;
    if let Some(carried) = progress.carried_step {
        let estimate = solver.state().h;
        match options.first_step {
            FirstStep::Diffsol => {}
            FirstStep::Carried => *solver.state_mut().h = carried,
            FirstStep::Floored => {
                if estimate < 1e-3 * carried {
                    *solver.state_mut().h = 1e-3 * carried;
                }
            }
        }
    }
    loop {
        let Some(event) = stops.get(progress.index) else {
            return Ok(true);
        };
        let rolling = shared.segment_start.get() + shortest;
        let at_event = event.time <= rolling + MERGE;
        let stop = if at_event { event.time } else { rolling };
        match solver.set_stop_time(stop) {
            Ok(()) => loop {
                let before = solver.state().t;
                let reason = solver
                    .step()
                    .map_err(|e| format!("step failed at {}: {e}", solver.state().t))?;
                progress.steps += 1;
                let state = solver.state();
                let t = state.t;
                if !matches!(reason, OdeSolverStopReason::TstopReached) {
                    progress.carried_step = Some(t - before);
                }
                let y = vector(state.y, width);
                let dy = match options.derivative_source {
                    DerivativeSource::Solver => vector(state.dy, width),
                    DerivativeSource::Rhs => {
                        let mut f = vec![0.0; width];
                        shared.driver_rhs.set(shared.driver_rhs.get() + 1);
                        shared.augmented(t, &y, false, &mut f);
                        f
                    }
                };
                let mid = match options.history {
                    HistoryKind::Cubic => None,
                    HistoryKind::Quintic => {
                        let previous = *shared.history.borrow().ts.last().expect("a node");
                        let t_mid = 0.5 * (previous + t);
                        let y_mid = vector(
                            &solver
                                .interpolate(t_mid)
                                .map_err(|e| format!("dense output at {t_mid}: {e}"))?,
                            width,
                        );
                        let dy_mid = match options.derivative_source {
                            DerivativeSource::Solver => vector(
                                &solver
                                    .interpolate_dy(t_mid)
                                    .map_err(|e| format!("dense output at {t_mid}: {e}"))?,
                                width,
                            ),
                            DerivativeSource::Rhs => {
                                let mut f = vec![0.0; width];
                                shared.driver_rhs.set(shared.driver_rhs.get() + 1);
                                shared.augmented(t_mid, &y_mid, false, &mut f);
                                f
                            }
                        };
                        Some((y_mid, dy_mid))
                    }
                };
                shared.history.borrow_mut().push(
                    t,
                    &y,
                    &dy,
                    mid.as_ref().map(|(a, b)| (&a[..], &b[..])),
                );
                if matches!(reason, OdeSolverStopReason::TstopReached) {
                    break;
                }
            },
            Err(e) => {
                if (solver.state().t - stop).abs() > 1e-9 * (1.0 + stop.abs()) {
                    return Err(format!("set_stop_time({stop}) failed: {e}"));
                }
            }
        }
        let reached = solver.state().t;
        if (reached - stop).abs() > 1e-9 * (1.0 + stop.abs()) {
            return Err(format!("stopped at {reached}, not {stop}"));
        }
        progress.t = stop;
        shared.segment_start.set(stop);
        let mut y = vector(solver.state().y, width);
        if !at_event {
            if options.restart_every_stop {
                progress.y = y;
                return Ok(false);
            }
            continue;
        }
        for &o in &event.outputs {
            progress.outputs[o] = y.clone();
        }
        let mut restart = options.restart_every_stop
            || (event.breakpoint && options.breakpoints == Breakpoints::StopRestart);
        let mut changed = false;
        if options.jump_correction && shared.np > 0 && !event.jump_lags.is_empty() {
            let x = y[..n].to_vec();
            let minus = shared.state_rhs(stop, &x, false);
            let plus = shared.state_rhs(stop, &x, true);
            shared.driver_rhs.set(shared.driver_rhs.get() + 2);
            for &k in &event.jump_lags {
                for p in 0..shared.np {
                    let tangent = shared.tangents[k][p];
                    if tangent != 0.0 {
                        for i in 0..n {
                            y[n * (1 + p) + i] += (minus[i] - plus[i]) * tangent;
                        }
                        changed = true;
                    }
                }
            }
            restart |= changed;
        }
        if let Some(jump) = &event.bolus {
            for i in 0..n {
                y[i] += jump[i];
            }
            changed = true;
            restart = true;
        }
        if event.breakpoint || changed {
            let mut f = vec![0.0; width];
            shared.driver_rhs.set(shared.driver_rhs.get() + 1);
            shared.augmented(stop, &y, true, &mut f);
            shared.history.borrow_mut().push(stop, &y, &f, None);
        }
        progress.index += 1;
        if progress.index >= stops.len() {
            return Ok(true);
        }
        if restart {
            progress.y = y;
            return Ok(false);
        }
    }
}

fn drive(
    model: &dyn DelayModel,
    options: Options,
    outputs: &[f64],
    t_end: f64,
) -> Result<Run, String> {
    let started = Instant::now();
    let n = model.dimension();
    let np = if options.sensitivities {
        model.parameters()
    } else {
        0
    };
    let width = n * (1 + np);
    let lags = model.lags();
    let shortest = lags.iter().copied().fold(f64::INFINITY, f64::min);
    let tangents: Vec<Vec<f64>> = (0..lags.len())
        .map(|k| (0..np).map(|p| model.lag_tangent(k, p)).collect())
        .collect();
    let shared = Rc::new(Shared {
        model,
        n,
        np,
        width,
        lags,
        tangents,
        history: RefCell::new(History::new(width)),
        segment_start: Cell::new(0.0),
        solver_rhs: Cell::new(0),
        driver_rhs: Cell::new(0),
        jacobian_products: Cell::new(0),
    });
    let mut y0 = model.initial();
    y0.resize(width, 0.0);
    {
        let mut f = vec![0.0; width];
        shared.augmented(0.0, &y0, true, &mut f);
        shared.history.borrow_mut().push(0.0, &y0, &f, None);
    }
    let stops = schedule(model, &options, outputs, t_end);
    let restart_state = Rc::new(RefCell::new(y0.clone()));

    let rhs_shared = Rc::clone(&shared);
    let rhs = move |x: &V, _p: &V, t: f64, out: &mut V| {
        rhs_shared.solver_rhs.set(rhs_shared.solver_rhs.get() + 1);
        let xs = vector(x, width);
        let right = t <= rhs_shared.segment_start.get();
        let mut f = vec![0.0; width];
        rhs_shared.augmented(t, &xs, right, &mut f);
        for (i, value) in f.iter().enumerate() {
            out[i] = *value;
        }
    };
    let jac_shared = Rc::clone(&shared);
    let jac = move |x: &V, _p: &V, t: f64, v: &V, out: &mut V| {
        jac_shared
            .jacobian_products
            .set(jac_shared.jacobian_products.get() + 1);
        let xs = vector(x, width);
        let vs = vector(v, width);
        if vs.iter().any(|e| e.is_nan()) {
            for i in 0..width {
                out[i] = f64::NAN;
            }
            return;
        }
        let scale = vs.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
        if scale == 0.0 {
            for i in 0..width {
                out[i] = 0.0;
            }
            return;
        }
        let size = xs.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
        let eps = 1e-7 * (1.0 + size) / scale;
        let right = t <= jac_shared.segment_start.get();
        let moved: Vec<f64> = xs.iter().zip(&vs).map(|(x, v)| x + eps * v).collect();
        let mut f0 = vec![0.0; width];
        let mut f1 = vec![0.0; width];
        jac_shared.augmented(t, &xs, right, &mut f0);
        jac_shared.augmented(t, &moved, right, &mut f1);
        for i in 0..width {
            out[i] = (f1[i] - f0[i]) / eps;
        }
    };
    let init_state = Rc::clone(&restart_state);
    let init = move |_p: &V, _t: f64, out: &mut V| {
        let state = init_state.borrow();
        for (i, value) in state.iter().enumerate() {
            out[i] = *value;
        }
    };
    let mut problem = OdeBuilder::<M>::new()
        .rtol(options.tolerance)
        .atol(vec![options.tolerance; width])
        .rhs_implicit(rhs, jac)
        .init(init, width)
        .build()
        .map_err(|e| format!("build failed: {e}"))?;

    let mut progress = Progress {
        t: 0.0,
        carried_step: None,
        y: y0,
        index: 0,
        steps: 0,
        outputs: vec![Vec::new(); outputs.len()],
    };
    let mut restarts = 0;
    let mut construction_ns = Vec::new();
    loop {
        problem.t0 = progress.t;
        restart_state.borrow_mut().clone_from(&progress.y);
        shared.segment_start.set(progress.t);
        let constructed = Instant::now();
        let done = match options.method {
            Method::Bdf => {
                let mut solver = problem
                    .bdf::<LS>()
                    .map_err(|e| format!("bdf setup failed: {e}"))?;
                construction_ns.push(constructed.elapsed().as_nanos() as u64);
                advance(
                    &mut solver,
                    &shared,
                    &stops,
                    &options,
                    &mut progress,
                    shortest,
                )?
            }
            Method::Tsit45 => {
                let mut solver = problem
                    .tsit45()
                    .map_err(|e| format!("tsit45 setup failed: {e}"))?;
                construction_ns.push(constructed.elapsed().as_nanos() as u64);
                advance(
                    &mut solver,
                    &shared,
                    &stops,
                    &options,
                    &mut progress,
                    shortest,
                )?
            }
        };
        if done {
            break;
        }
        restarts += 1;
    }
    let history = shared.history.borrow().clone();
    Ok(Run {
        outputs: progress.outputs,
        steps: progress.steps,
        restarts,
        construction_ns,
        wall_ns: started.elapsed().as_nanos() as u64,
        solver_rhs: shared.solver_rhs.get(),
        driver_rhs: shared.driver_rhs.get(),
        jacobian_products: shared.jacobian_products.get(),
        beyond: history.beyond.get(),
        history,
    })
}

// ---------------------------------------------------------------------------------------------
// Helpers

fn max_abs(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn mean(values: &[u64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<u64>() as f64 / values.len() as f64
    }
}

fn run_summary(run: &Run, t_end: f64) -> Value {
    json!({
        "steps": run.steps,
        "steps_per_unit_time": run.steps as f64 / t_end,
        "restarts": run.restarts,
        "solver_rhs_evaluations": run.solver_rhs,
        "driver_rhs_evaluations": run.driver_rhs,
        "jacobian_vector_products": run.jacobian_products,
        "history_lookups_past_the_store": run.beyond,
        "history_nodes": run.history.ts.len(),
        "history_bytes": run.history.bytes(),
        "history_bytes_per_node": run.history.bytes_per_node(),
        "wall_us": run.wall_ns as f64 / 1e3,
        "mean_solver_construction_us": mean(&run.construction_ns) / 1e3,
    })
}

/// Richardson-extrapolated central difference of a vector function of one scalar,
/// `R(d) = (4 D(d/2) - D(d)) / 3`: returns `R(delta/2)` and `max |R(delta) - R(delta/2)|` as its
/// error estimate.
fn richardson<F>(f: F, p: f64, delta: f64) -> (Vec<f64>, f64)
where
    F: Fn(f64) -> Vec<f64>,
{
    let central = |d: f64| -> Vec<f64> {
        f(p + d)
            .iter()
            .zip(f(p - d))
            .map(|(a, b)| (a - b) / (2.0 * d))
            .collect()
    };
    let (d1, d2, d4) = (central(delta), central(0.5 * delta), central(0.25 * delta));
    let extrapolate = |wide: &[f64], narrow: &[f64]| -> Vec<f64> {
        wide.iter()
            .zip(narrow)
            .map(|(w, n)| (4.0 * n - w) / 3.0)
            .collect()
    };
    let coarse = extrapolate(&d1, &d2);
    let fine = extrapolate(&d2, &d4);
    let estimate = max_abs(coarse.iter().zip(&fine).map(|(c, f)| c - f));
    (fine, estimate)
}

fn sensitivity_at(run: &Run, output: usize, parameter: usize) -> f64 {
    // One state in every model here.
    run.outputs[output][1 + parameter]
}

// ---------------------------------------------------------------------------------------------
// Sections

const TOLERANCES: [f64; 5] = [1e-4, 1e-6, 1e-8, 1e-10, 1e-12];

fn l0() -> LinearDelay {
    LinearDelay {
        a: -1.0,
        b: 0.0,
        tau: 1.0,
        history: 1.0,
        initial: 1.0,
        boluses: Vec::new(),
    }
}

fn l0_outputs() -> Vec<f64> {
    (1..=19).map(|i| 0.5 * i as f64 + 0.25).collect()
}

fn closed_form_convergence() -> Value {
    let model = l0();
    let t_end = 10.0;
    let outputs = l0_outputs();
    let exact = model.exact(&outputs);
    let mut rows = Vec::new();
    for kind in [HistoryKind::Cubic, HistoryKind::Quintic] {
        for method in [Method::Tsit45, Method::Bdf] {
            for policy in [
                Breakpoints::None,
                Breakpoints::Stop,
                Breakpoints::StopRestart,
            ] {
                for tolerance in TOLERANCES {
                    let mut options = Options::new(method, tolerance);
                    options.breakpoints = policy;
                    options.history = kind;
                    let row = match drive(&model, options, &outputs, t_end) {
                        Ok(run) => {
                            let error =
                                max_abs(run.outputs.iter().zip(&exact).map(|(y, e)| y[0] - e));
                            json!({
                                "history": kind.name(),
                                "method": method.name(),
                                "breakpoints": policy.name(),
                                "tolerance": tolerance,
                                "max_abs_error": error,
                                "run": run_summary(&run, t_end),
                            })
                        }
                        Err(e) => json!({
                            "history": kind.name(),
                            "method": method.name(),
                            "breakpoints": policy.name(),
                            "tolerance": tolerance,
                            "failure": e,
                        }),
                    };
                    println!("convergence {row}");
                    rows.push(row);
                }
            }
        }
    }
    json!({
        "problem": "y' = -y(t - 1), y = 1 for t <= 0, t in [0, 10]; breakpoints at every integer",
        "outputs": outputs,
        "error_measure": "max |y - closed form| over the outputs (stops, so solver nodes), rtol = atol = tolerance",
        "rows": rows,
    })
}

fn history_interpolation() -> Value {
    let model = l0();
    let t_end = 10.0;
    let form = LinearDelayClosedForm::new(-1.0, 0.0, 1.0, 1.0, 1.0, t_end).expect("closed form");
    let probes: Vec<f64> = (0..5000)
        .map(|i| t_end * (i as f64 + 0.5) / 5000.0)
        .collect();
    let mut rows = Vec::new();
    for (kind, method, source) in [
        (HistoryKind::Cubic, Method::Tsit45, DerivativeSource::Rhs),
        (HistoryKind::Cubic, Method::Tsit45, DerivativeSource::Solver),
        (HistoryKind::Cubic, Method::Bdf, DerivativeSource::Rhs),
        (HistoryKind::Cubic, Method::Bdf, DerivativeSource::Solver),
        (HistoryKind::Quintic, Method::Tsit45, DerivativeSource::Rhs),
        (HistoryKind::Quintic, Method::Bdf, DerivativeSource::Rhs),
        (HistoryKind::Quintic, Method::Bdf, DerivativeSource::Solver),
    ] {
        {
            for tolerance in [1e-6, 1e-8, 1e-10] {
                let mut options = Options::new(method, tolerance);
                options.derivative_source = source;
                options.history = kind;
                let run = match drive(&model, options, &[], t_end) {
                    Ok(run) => run,
                    Err(e) => {
                        let row = json!({
                            "history": kind.name(),
                            "method": method.name(),
                            "tolerance": tolerance,
                            "failure": e,
                        });
                        println!("interpolation {row}");
                        rows.push(row);
                        continue;
                    }
                };
                let history = &run.history;
                let mut node_error = 0.0_f64;
                for (i, &t) in history.ts.iter().enumerate() {
                    node_error =
                        node_error.max((history.ys[i] - form.value(t).expect("value")).abs());
                }
                let mut value = [0.0];
                let mut slope = [0.0];
                let mut interpolation_error = 0.0_f64;
                let mut derivative_error = 0.0_f64;
                for &t in &probes {
                    history.eval(t, false, false, &mut value);
                    history.eval(t, false, true, &mut slope);
                    interpolation_error =
                        interpolation_error.max((value[0] - form.value(t).expect("value")).abs());
                    derivative_error = derivative_error
                        .max((slope[0] - form.derivative(t).expect("derivative")).abs());
                }
                let row = json!({
                    "history": kind.name(),
                    "method": method.name(),
                    "node_derivative": match source { DerivativeSource::Rhs => "rhs_reevaluated", DerivativeSource::Solver => "solver_state_dy" },
                    "tolerance": tolerance,
                    "max_node_error": node_error,
                    "max_interpolation_error": interpolation_error,
                    "max_interpolated_derivative_error": derivative_error,
                    "interpolation_over_node_error": interpolation_error / node_error.max(1e-300),
                    "steps": run.steps,
                });
                println!("interpolation {row}");
                rows.push(row);
            }
        }
    }
    json!({
        "problem": "y' = -y(t - 1), y = 1 for t <= 0, t in [0, 10]",
        "probes": "5000 midpoints of a uniform partition of [0, 10]",
        "rows": rows,
    })
}

fn memory() -> Value {
    let model = l0();
    let feedback = feedback_model();
    let t_end = 10.0;
    let mut rows = Vec::new();
    for method in [Method::Tsit45, Method::Bdf] {
        for kind in [HistoryKind::Cubic, HistoryKind::Quintic] {
            for tolerance in [1e-6, 1e-8, 1e-10] {
                for sensitivities in [false, true] {
                    let mut options = Options::new(method, tolerance);
                    options.sensitivities = sensitivities;
                    options.history = kind;
                    let run = match drive(&model, options, &[], t_end) {
                        Ok(run) => run,
                        Err(e) => {
                            rows.push(json!({"history": kind.name(), "method": method.name(), "tolerance": tolerance, "sensitivities": sensitivities, "failure": e}));
                            continue;
                        }
                    };
                    let width = run.history.width;
                    let lookback = if sensitivities { 2.0 } else { 1.0 };
                    let per_node = run.history.bytes_per_node();
                    let row = json!({
                        "model": "y' = -y(t - 1)",
                        "history": kind.name(),
                        "method": method.name(),
                        "tolerance": tolerance,
                        "sensitivities": sensitivities,
                        "stored_width": width,
                        "bytes_per_node": per_node,
                        "nodes": run.history.ts.len(),
                        "nodes_per_unit_time": run.history.ts.len() as f64 / t_end,
                        "lookback": lookback,
                        "max_nodes_in_lookback_window": run.history.window_nodes(lookback),
                        "bytes_if_trimmed_to_lookback": per_node * run.history.window_nodes(lookback),
                        "bytes_untrimmed": run.history.bytes(),
                    });
                    println!("memory {row}");
                    rows.push(row);
                }
            }
        }
        let mut options = Options::new(method, 1e-8);
        options.sensitivities = true;
        let horizon = 30.0;
        let run = drive(&feedback, options, &[], horizon).expect("solve");
        let width = run.history.width;
        let per_node = run.history.bytes_per_node();
        let row = json!({
            "model": "feedback, tau = 2, bolus at 5",
            "history": options.history.name(),
            "method": method.name(),
            "tolerance": 1e-8,
            "sensitivities": true,
            "stored_width": width,
            "bytes_per_node": per_node,
            "nodes": run.history.ts.len(),
            "nodes_per_unit_time": run.history.ts.len() as f64 / horizon,
            "lookback": 4.0,
            "max_nodes_in_lookback_window": run.history.window_nodes(4.0),
            "bytes_if_trimmed_to_lookback": per_node * run.history.window_nodes(4.0),
            "bytes_untrimmed": run.history.bytes(),
        });
        println!("memory {row}");
        rows.push(row);
    }
    json!({
        "layout": "per node: t plus y and y' of the stored width (states, and each sensitivity's states); a quintic store adds the midpoint y and y' of the piece that starts there",
        "lookback": "tau_max for values; 2 tau_max with a parameter lag, whose tangent reads x'(t - tau) = f(x(t - tau), x(t - 2 tau))",
        "rows": rows,
    })
}

fn restart_cost() -> Value {
    let model = l0();
    let t_end = 10.0;
    let mut rows = Vec::new();
    let exact = model.exact(&l0_outputs());
    for method in [Method::Tsit45, Method::Bdf] {
        for tolerance in [1e-8, 1e-12] {
            for first in [FirstStep::Diffsol, FirstStep::Carried, FirstStep::Floored] {
                for forced in [false, true] {
                    let mut options = Options::new(method, tolerance);
                    options.restart_every_stop = forced;
                    options.first_step = first;
                    let row = match drive(&model, options, &l0_outputs(), t_end) {
                        Ok(run) => {
                            let error =
                                max_abs(run.outputs.iter().zip(&exact).map(|(y, e)| y[0] - e));
                            json!({
                                "method": method.name(),
                                "tolerance": tolerance,
                                "first_step_after_restart": first.name(),
                                "restart_at_every_stop": forced,
                                "max_abs_error": error,
                                "run": run_summary(&run, t_end),
                                "wall_us_per_step": run.wall_ns as f64 / 1e3 / run.steps as f64,
                            })
                        }
                        Err(e) => json!({
                            "method": method.name(),
                            "tolerance": tolerance,
                            "first_step_after_restart": first.name(),
                            "restart_at_every_stop": forced,
                            "failure": e,
                        }),
                    };
                    println!("restart {row}");
                    rows.push(row);
                }
            }
        }
    }
    // A bare construction: the same problem built once, a solver constructed 2000 times.
    let mut micro = Vec::new();
    for method in [Method::Tsit45, Method::Bdf] {
        let evaluations = Rc::new(Cell::new(0usize));
        let counter = Rc::clone(&evaluations);
        let rhs = move |x: &V, _p: &V, _t: f64, out: &mut V| {
            counter.set(counter.get() + 1);
            out[0] = -x[0];
        };
        let jac = |_x: &V, _p: &V, _t: f64, v: &V, out: &mut V| {
            out[0] = -v[0];
        };
        let init = |_p: &V, _t: f64, out: &mut V| out[0] = 1.0;
        let problem = OdeBuilder::<M>::new()
            .rtol(1e-8)
            .atol([1e-8])
            .rhs_implicit(rhs, jac)
            .init(init, 1)
            .build()
            .expect("build");
        let repeats = 2000;
        let before = evaluations.get();
        let started = Instant::now();
        for _ in 0..repeats {
            match method {
                Method::Bdf => {
                    let solver = problem.bdf::<LS>().expect("bdf");
                    std::hint::black_box(solver.state().h);
                }
                Method::Tsit45 => {
                    let solver = problem.tsit45().expect("tsit45");
                    std::hint::black_box(solver.state().h);
                }
            }
        }
        let elapsed = started.elapsed().as_nanos() as f64 / repeats as f64;
        micro.push(json!({
            "method": method.name(),
            "construction_ns": elapsed,
            "rhs_evaluations_per_construction": (evaluations.get() - before) as f64 / repeats as f64,
        }));
    }
    json!({
        "problem": "y' = -y(t - 1), t in [0, 10], stops at the 19 outputs, the integers and every t_seg + tau; y(1) = 0, where a restart under a tight absolute tolerance gets diffsol's first step 0.01 |y| / |y'|",
        "rows": rows,
        "bare_construction_on_a_scalar_ode": micro,
    })
}

fn dose_fixture() -> LinearDelay {
    LinearDelay {
        a: -0.4,
        b: -0.5,
        tau: 1.0,
        history: 1.0,
        initial: 1.0,
        boluses: vec![(0.7, 2.0)],
    }
}

fn dose_outputs() -> Vec<f64> {
    vec![
        0.3, 0.6, 1.2, 1.55, 1.85, 2.5, 2.85, 3.3, 3.85, 4.4, 5.1, 5.9,
    ]
}

fn dose_breakpoints() -> Value {
    let model = dose_fixture();
    let t_end = 6.0;
    let outputs = dose_outputs();
    let exact = model.exact(&outputs);
    let mut rows = Vec::new();
    let variants: [(&str, Breakpoints, bool); 4] = [
        ("no_propagated_breakpoints", Breakpoints::None, true),
        ("without_bolus_propagation", Breakpoints::StopRestart, false),
        ("stop_only", Breakpoints::Stop, true),
        ("stop_and_restart", Breakpoints::StopRestart, true),
    ];
    for method in [Method::Tsit45, Method::Bdf] {
        for (label, policy, from_bolus) in variants {
            for tolerance in [1e-6, 1e-8, 1e-10, 1e-12] {
                let mut options = Options::new(method, tolerance);
                options.breakpoints = policy;
                options.propagate_from_boluses = from_bolus;
                let run = drive(&model, options, &outputs, t_end).expect("solve");
                let errors: Vec<f64> = run
                    .outputs
                    .iter()
                    .zip(&exact)
                    .map(|(y, e)| (y[0] - e).abs())
                    .collect();
                let before = max_abs(
                    outputs
                        .iter()
                        .zip(&errors)
                        .filter(|(t, _)| **t < 1.7)
                        .map(|(_, e)| *e),
                );
                let after = max_abs(
                    outputs
                        .iter()
                        .zip(&errors)
                        .filter(|(t, _)| **t > 1.7)
                        .map(|(_, e)| *e),
                );
                let row = json!({
                    "method": method.name(),
                    "variant": label,
                    "tolerance": tolerance,
                    "max_abs_error_before_td_plus_tau": before,
                    "max_abs_error_after_td_plus_tau": after,
                    "errors": errors,
                    "run": run_summary(&run, t_end),
                });
                println!(
                    "dose {}",
                    json!({"method": method.name(), "variant": label, "tolerance": tolerance, "before": before, "after": after, "steps": run.steps})
                );
                rows.push(row);
            }
        }
    }
    json!({
        "problem": "y' = -0.5 y(t) - 0.4 y(t - 1), y = 1 for t <= 0, bolus 2 at t_d = 0.7, t in [0, 6]",
        "breakpoints": "order-0 jump at 0.7; order k at 0.7 + k (from the bolus) and at k (y' jumps at 0)",
        "outputs": outputs,
        "variants": {
            "no_propagated_breakpoints": "the bolus restarts; no stop at any t_j + k tau",
            "without_bolus_propagation": "stops and restarts at k tau from t0, none at 1.7, 2.7, ...",
            "stop_only": "stops at every propagated breakpoint without restarting the solver",
            "stop_and_restart": "stops and restarts at every propagated breakpoint to depth 5",
        },
        "rows": rows,
    })
}

fn linear_derivatives() -> Value {
    let mut cases = Vec::new();
    // (label, model, outputs, the first time an order-0 jump reaches through the lag)
    let fixtures: Vec<(&str, LinearDelay, Vec<f64>, f64)> = vec![
        (
            "no_bolus_history_continuous",
            LinearDelay {
                boluses: Vec::new(),
                ..dose_fixture()
            },
            vec![0.6, 1.2, 1.85, 2.5, 3.3, 4.4, 5.1, 5.9],
            f64::INFINITY,
        ),
        (
            "history_0_initial_2_a_jump_at_t0",
            LinearDelay {
                history: 0.0,
                initial: 2.0,
                boluses: Vec::new(),
                ..dose_fixture()
            },
            vec![0.6, 1.2, 1.85, 2.5, 3.3, 4.4, 5.1, 5.9],
            1.0,
        ),
        ("bolus_at_0.7", dose_fixture(), dose_outputs(), 1.7),
    ];
    for (label, model, outputs, moving) in fixtures {
        let t_end = 6.0;
        let mut finite = Vec::new();
        let mut finite_error = 0.0_f64;
        for p in 0..3 {
            let base = model.parameter(p);
            let (derivative, estimate) = richardson(
                |value| model.with_parameter(p, value).exact(&outputs),
                base,
                1e-3 * base.abs().max(0.1),
            );
            finite.push(derivative);
            finite_error = finite_error.max(estimate);
        }
        for method in [Method::Tsit45, Method::Bdf] {
            for correction in [true, false] {
                for tolerance in [1e-8, 1e-10] {
                    let mut options = Options::new(method, tolerance);
                    options.sensitivities = true;
                    options.jump_correction = correction;
                    let run = drive(&model, options, &outputs, t_end).expect("solve");
                    let mut per_parameter = serde_json::Map::new();
                    for (p, name) in model.parameter_names().iter().enumerate() {
                        let errors: Vec<f64> = (0..outputs.len())
                            .map(|o| (sensitivity_at(&run, o, p) - finite[p][o]).abs())
                            .collect();
                        let scale = max_abs(finite[p].iter().copied()).max(1e-300);
                        let after = max_abs(
                            outputs
                                .iter()
                                .zip(&errors)
                                .filter(|(t, _)| **t > moving)
                                .map(|(_, e)| *e),
                        );
                        per_parameter.insert(
                            (*name).to_string(),
                            json!({
                                "max_abs_error": max_abs(errors.iter().copied()),
                                "max_abs_error_after_the_moving_breakpoint": after,
                                "relative_to_max_sensitivity": max_abs(errors.iter().copied()) / scale,
                                "errors": errors,
                            }),
                        );
                    }
                    let value_error = max_abs(
                        run.outputs
                            .iter()
                            .zip(model.exact(&outputs))
                            .map(|(y, e)| y[0] - e),
                    );
                    let row = json!({
                        "fixture": label,
                        "method": method.name(),
                        "jump_correction": correction,
                        "tolerance": tolerance,
                        "value_max_abs_error": value_error,
                        "sensitivity": per_parameter,
                        "run": run_summary(&run, t_end),
                    });
                    println!(
                        "linear-derivatives {label} {} correction={correction} tol={tolerance}: {}",
                        method.name(),
                        json!(per_parameter
                            .iter()
                            .map(|(k, v)| (k.clone(), v["max_abs_error"].clone()))
                            .collect::<serde_json::Map<_, _>>())
                    );
                    cases.push(row);
                }
            }
        }
        cases.push(json!({
            "fixture": label,
            "moving_breakpoint": if moving.is_finite() { json!(moving) } else { Value::Null },
            "finite_difference": {
                "outputs": outputs,
                "derivatives_a_b_tau": finite,
                "richardson_error_estimate": finite_error,
            }
        }));
    }
    // The kink: an observation on the moving breakpoint t_d + tau.
    let model = dose_fixture();
    let t_obs = 1.7;
    let at = |tau: f64| model.with_parameter(2, tau).exact(&[t_obs])[0];
    let delta = 1e-6;
    let forward = (at(1.0 + delta) - at(1.0)) / delta;
    let backward = (at(1.0) - at(1.0 - delta)) / delta;
    let predicted_jump = -model.a * 2.0;
    cases.push(json!({
        "fixture": "observation_on_the_moving_breakpoint",
        "t_obs": t_obs,
        "one_sided_derivative_in_tau": {"forward": forward, "backward": backward},
        "difference": backward - forward,
        "predicted_sensitivity_jump": predicted_jump,
        "reading": "y(t_obs; tau) is continuous with a kink where t_d + tau = t_obs: no derivative exists there",
    }));
    println!("kink forward {forward} backward {backward} predicted jump {predicted_jump}");
    json!({
        "problem": "y' = b y(t) + a y(t - tau), a = -0.4, b = -0.5, tau = 1, y = 1 for t <= 0",
        "oracle": "Richardson central differences (delta = 1e-3 max(|p|, 0.1)) of the exact closed form",
        "cases": cases,
    })
}

fn feedback_model() -> Feedback {
    Feedback {
        k: 0.5,
        r: 2.0,
        half: 1.5,
        hill: 4,
        tau: 2.0,
        history: 0.5,
        initial: 0.5,
        boluses: vec![(5.0, 3.0)],
    }
}

fn feedback_outputs() -> Vec<f64> {
    vec![1.3, 3.1, 4.5, 5.5, 6.5, 7.5, 9.3, 12.5, 16.5, 21.5, 27.5]
}

fn feedback_system_values(
    model: &Feedback,
    t_end: f64,
    outputs: &[f64],
    max_step: f64,
    counts: Option<&[usize]>,
) -> Result<(Vec<f64>, Vec<usize>), String> {
    let history_value = model.history;
    let history = move |_t: f64| vec![history_value];
    let copy = model.clone();
    let rhs = move |_t: f64, x: &[f64], d: &[Vec<f64>]| {
        vec![-copy.k * x[0] + copy.r / (1.0 + (d[0][0] / copy.half).powi(copy.hill))]
    };
    let system = DelaySystem {
        dimension: 1,
        lags: vec![model.tau],
        t0: 0.0,
        initial: vec![model.initial],
        history: &history,
        rhs: &rhs,
        jumps: model.boluses.iter().map(|(t, d)| (*t, vec![*d])).collect(),
    };
    let solution = rk4_method_of_steps(&system, t_end, outputs, max_step, counts)?;
    Ok((
        outputs.iter().map(|&t| solution.value(t)[0]).collect(),
        solution.step_counts,
    ))
}

fn feedback_derivatives() -> Value {
    let model = feedback_model();
    let t_end = 30.0;
    let outputs = feedback_outputs();
    let history_value = model.history;
    let history = move |_t: f64| vec![history_value];
    let copy = model.clone();
    let rhs = move |_t: f64, x: &[f64], d: &[Vec<f64>]| {
        vec![-copy.k * x[0] + copy.r / (1.0 + (d[0][0] / copy.half).powi(copy.hill))]
    };
    let system = DelaySystem {
        dimension: 1,
        lags: vec![model.tau],
        t0: 0.0,
        initial: vec![model.initial],
        history: &history,
        rhs: &rhs,
        jumps: model.boluses.iter().map(|(t, d)| (*t, vec![*d])).collect(),
    };
    let oracle_started = Instant::now();
    let converged = rk4_converged(&system, t_end, &outputs, 1e-11, 14).expect("oracle");
    let oracle_ms = oracle_started.elapsed().as_secs_f64() * 1e3;
    let reference: Vec<f64> = converged.values.iter().map(|v| v[0]).collect();
    let counts = converged.step_counts.clone();
    let mut finite = Vec::new();
    let mut finite_error = 0.0_f64;
    for p in 0..4 {
        let base = model.parameter(p);
        let (derivative, estimate) = richardson(
            |value| {
                feedback_system_values(
                    &model.with_parameter(p, value),
                    t_end,
                    &outputs,
                    converged.max_step,
                    Some(&counts),
                )
                .expect("oracle at a perturbed parameter")
                .0
            },
            base,
            1e-3 * base.abs(),
        );
        finite.push(derivative);
        finite_error = finite_error.max(estimate);
    }
    println!(
        "feedback oracle: {} steps, Richardson error {:.2e}, FD estimate {:.2e}",
        converged.steps, converged.error_estimate, finite_error
    );
    let mut rows = Vec::new();
    for method in [Method::Tsit45, Method::Bdf] {
        for correction in [true, false] {
            for tolerance in [1e-6, 1e-8, 1e-10] {
                let mut options = Options::new(method, tolerance);
                options.sensitivities = true;
                options.jump_correction = correction;
                let run = drive(&model, options, &outputs, t_end).expect("solve");
                let value_error =
                    max_abs(run.outputs.iter().zip(&reference).map(|(y, e)| y[0] - e));
                let mut per_parameter = serde_json::Map::new();
                for (p, name) in model.parameter_names().iter().enumerate() {
                    let errors: Vec<f64> = (0..outputs.len())
                        .map(|o| (sensitivity_at(&run, o, p) - finite[p][o]).abs())
                        .collect();
                    let scale = max_abs(finite[p].iter().copied()).max(1e-300);
                    per_parameter.insert(
                        (*name).to_string(),
                        json!({
                            "max_abs_error": max_abs(errors.iter().copied()),
                            "relative_to_max_sensitivity": max_abs(errors.iter().copied()) / scale,
                            "errors": errors,
                        }),
                    );
                }
                println!(
                    "feedback {} correction={correction} tol={tolerance}: value {value_error:.2e} {}",
                    method.name(),
                    json!(per_parameter
                        .iter()
                        .map(|(k, v)| (k.clone(), v["max_abs_error"].clone()))
                        .collect::<serde_json::Map<_, _>>())
                );
                rows.push(json!({
                    "method": method.name(),
                    "jump_correction": correction,
                    "tolerance": tolerance,
                    "value_max_abs_error": value_error,
                    "sensitivity": per_parameter,
                    "run": run_summary(&run, t_end),
                }));
            }
        }
    }
    json!({
        "problem": "x' = -k x + r / (1 + (x(t - tau)/K)^4), k = 0.5, r = 2, K = 1.5, tau = 2, x = 0.5 for t <= 0, bolus 3 at t = 5, t in [0, 30]",
        "outputs": outputs,
        "oracle": {
            "method": "fixed-step RK4 over the breakpoint grid with its own Hermite store, step halved to a Richardson estimate <= 1e-11",
            "values": reference,
            "richardson_error_estimate": converged.error_estimate,
            "max_step": converged.max_step,
            "steps": converged.steps,
            "halvings": converged.halvings,
            "wall_ms": oracle_ms,
            "finite_difference": "Richardson central differences (delta = 1e-3 |p|) of the oracle at fixed per-interval step counts",
            "derivatives_k_r_K_tau": finite,
            "finite_difference_error_estimate": finite_error,
        },
        "rows": rows,
    })
}

fn two_lags() -> Value {
    let model = TwoLags {
        a1: -0.6,
        a2: -0.3,
        b: -0.2,
        tau1: 1.0,
        tau2: 1.7,
    };
    let t_end = 12.0;
    let outputs = vec![0.5, 1.35, 2.35, 3.2, 4.2, 5.55, 6.6, 7.45, 9.0, 11.0];
    let values = |m: &TwoLags, max_step: f64, counts: Option<&[usize]>| {
        let copy = m.clone();
        let history = |_t: f64| vec![1.0];
        let rhs = move |_t: f64, x: &[f64], d: &[Vec<f64>]| {
            vec![copy.b * x[0] + copy.a1 * d[0][0] + copy.a2 * d[1][0]]
        };
        let system = DelaySystem {
            dimension: 1,
            lags: vec![m.tau1, m.tau2],
            t0: 0.0,
            initial: vec![1.0],
            history: &history,
            rhs: &rhs,
            jumps: Vec::new(),
        };
        match counts {
            None => {
                let c = rk4_converged(&system, t_end, &outputs, 1e-11, 14).expect("oracle");
                (
                    c.values.iter().map(|v| v[0]).collect::<Vec<f64>>(),
                    c.step_counts,
                    c.max_step,
                    c.error_estimate,
                )
            }
            Some(counts) => {
                let s = rk4_method_of_steps(&system, t_end, &outputs, max_step, Some(counts))
                    .expect("oracle");
                (
                    outputs.iter().map(|&t| s.value(t)[0]).collect(),
                    s.step_counts,
                    max_step,
                    0.0,
                )
            }
        }
    };
    let (reference, counts, max_step, oracle_error) = values(&model, 0.0, None);
    let mut finite = Vec::new();
    let mut finite_error = 0.0_f64;
    for p in 0..3 {
        let base = model.parameter(p);
        let (derivative, estimate) = richardson(
            |value| values(&model.with_parameter(p, value), max_step, Some(&counts)).0,
            base,
            1e-3 * base.abs(),
        );
        finite.push(derivative);
        finite_error = finite_error.max(estimate);
    }
    let mut rows = Vec::new();
    for method in [Method::Tsit45, Method::Bdf] {
        for tolerance in [1e-8, 1e-10] {
            let mut options = Options::new(method, tolerance);
            options.sensitivities = true;
            let run = drive(&model, options, &outputs, t_end).expect("solve");
            let value_error = max_abs(run.outputs.iter().zip(&reference).map(|(y, e)| y[0] - e));
            let mut per_parameter = serde_json::Map::new();
            for (p, name) in model.parameter_names().iter().enumerate() {
                let error =
                    max_abs((0..outputs.len()).map(|o| sensitivity_at(&run, o, p) - finite[p][o]));
                per_parameter.insert((*name).to_string(), json!(error));
            }
            println!(
                "two lags {} tol={tolerance}: value {value_error:.2e} {}",
                method.name(),
                json!(per_parameter)
            );
            rows.push(json!({
                "method": method.name(),
                "tolerance": tolerance,
                "value_max_abs_error": value_error,
                "sensitivity_max_abs_error": per_parameter,
                "run": run_summary(&run, t_end),
            }));
        }
    }
    json!({
        "problem": "x' = -0.2 x - 0.6 x(t - 1) - 0.3 x(t - 1.7), x = 1 for t <= 0, t in [0, 12]; breakpoints at i + 1.7 j",
        "outputs": outputs,
        "oracle_richardson_error_estimate": oracle_error,
        "finite_difference_error_estimate": finite_error,
        "rows": rows,
    })
}

fn diffsol_api_evidence() -> Value {
    json!([
        {"where": "diffsol-0.16.2/src/ode_solver/checkpointing.rs:16-23", "finding": "HermiteInterpolator<V> holds private ys, ydots, ts vectors"},
        {"where": "diffsol-0.16.2/src/ode_solver/checkpointing.rs:52-54", "finding": "HermiteInterpolator::new(ys, ydots, ts) is public: a whole trajectory in one call"},
        {"where": "diffsol-0.16.2/src/ode_solver/checkpointing.rs:91-120", "finding": "the only other filler is reset(solver, state0, state1): it clears and re-solves between two checkpoints; there is no push of one accepted step"},
        {"where": "diffsol-0.16.2/src/ode_solver/checkpointing.rs:132-143", "finding": "interpolate returns None outside [ts[0], ts[last]] and locates the step by a linear position() scan, and has no left/right choice at a repeated time"},
        {"where": "diffsol-0.16.2/src/lib.rs:419-421", "finding": "Checkpointing, CheckpointingPath and HermiteInterpolator are re-exported publicly"},
        {"where": "diffsol-0.16.2/src/ode_solver/method.rs:106-125", "finding": "OdeSolverMethod::interpolate / interpolate_dy cover the current step only"},
        {"where": "diffsol-0.16.2/src/ode_solver/bdf.rs:1093-1103", "finding": "BDF interpolation refuses a time outside the current step (InterpolationTimeOutsideCurrentStep, InterpolationTimeAfterCurrentTime); the explicit RK steppers do the same (runge_kutta.rs:1094, 1103)"},
        {"where": "diffsol-0.16.2/src/ode_solver/bdf.rs:1476-1477", "finding": "BDF's state.dy is diff[:,1] / h, a backward-difference estimate of y', not f(t, y)"},
        {"where": "diffsol-0.16.2/src/ode_solver/problem.rs:98-130", "finding": "OdeSolverOptions has no maximum step size: the step bound tau_min must come from stop times"},
        {"where": "diffsol-0.16.2/src/ode_solver/problem.rs:172", "finding": "OdeSolverProblem::t0 is a public field: a restart moves t0 and constructs a solver from the same problem, the init closure reading the restart state"},
        {"where": "diffsol-0.16.2/src/ode_solver/bdf.rs:694-731, 1591-1599", "finding": "set_stop_time shortens the step to land on the stop within 100 eps (|t| + |h|) and returns TstopReached; the solver continues after it without a restart"},
        {"where": "diffsol-0.16.2/src/ode_solver/state.rs:801-863", "finding": "a constructed solver's first step is min(100 h0, h1) with h0 = 0.01 |y|/|y'| in the error norm (1e-6 when either norm is below 1e-5): a restart where y crosses zero under a tight atol gets a step near 1e-18"},
        {"where": "diffsol-0.16.2/src/ode_solver/bdf.rs:558-562", "finding": "BDF fails with StepSizeTooSmall below minimum_timestep (default 1e-13, problem.rs:139)"},
        {"where": "diffsol-0.16.2/src/ode_solver/builder.rs:192-199", "finding": "rhs_implicit takes Fn(&V, &V, T, &mut V) closures with no 'static or Send bound: a closure can read a shared Rc<RefCell<History>>"},
    ])
}

fn main() {
    let started = Instant::now();
    let report = json!({
        "study": "issue #22 spike E3: delay differential equations with constant lags by the method of steps over diffsol",
        "status": "research spike; not a validation gate",
        "generated_by": "cargo run --release -p mantra-engine --example differential_dde_spike",
        "diffsol_version": "0.16.2",
        "method_under_test": {
            "history": "flat (t, y, y') per accepted step, y' the right-hand side re-evaluated at the accepted point; by default also the stepper's dense-output y at each step's midpoint with f there (quintic Hermite pieces; cubic pieces are the compared alternative); two nodes at a time where y or y' jumps; right limit read at a segment's first instant, left limit after it",
            "first_step_after_restart": "diffsol's estimate, raised to 1e-3 of the last step that did not end on a stop where it is smaller (the restart section compares diffsol's estimate and the carried step)",
            "step_bound": "stop times at most the shortest lag apart (diffsol has no maximum step)",
            "restart": "OdeSolverProblem::t0 moved and a solver constructed from the same problem; the init closure reads the restart state",
            "breakpoints": "t0 (order 0 if the initial value differs from the history, else 1) and each bolus (order 0), propagated by every lag to depth 5",
            "sensitivities": "augmented forward system [x, dx/dp]; delayed sensitivities from the same history; lag tangent -x'(t - tau) dtau/dp with x'(t - tau) = f evaluated at t - tau from the store; jump (f^- - f^+) dtau/dp at t_j + tau for an order-0 jump at t_j",
            "jacobian": "finite-difference Jacobian-vector products of the augmented right-hand side with the history frozen",
        },
        "diffsol_api_evidence": diffsol_api_evidence(),
        "closed_form_convergence": closed_form_convergence(),
        "history_interpolation": history_interpolation(),
        "memory": memory(),
        "restart_cost": restart_cost(),
        "dose_breakpoints": dose_breakpoints(),
        "linear_derivatives": linear_derivatives(),
        "feedback_derivatives": feedback_derivatives(),
        "two_lags": two_lags(),
    });
    let elapsed = started.elapsed().as_secs_f64();
    let mut report = report;
    report["wall_seconds"] = json!(elapsed);
    let directory = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../validation/differential_classes/reports"
    );
    std::fs::create_dir_all(directory).expect("create the report directory");
    let path = format!("{directory}/dde.json");
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&report).expect("serialize") + "\n",
    )
    .expect("write the report");
    println!("wrote {path} in {elapsed:.1} s");
}
