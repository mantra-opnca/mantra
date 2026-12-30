//! The method-of-steps driver at second order and above (issue #22, DDE slice 2): the same stops,
//! store and steppers as the first-order driver, carrying a `SecondOrderDual` or a
//! `HigherOrderDual` per state, so the conditional-mode searches, the Laplace gradient's
//! third-order pass and the exact Hessian's fourth-order pass reach a model with delays.
//!
//! **The delayed read.** A read `x_j(t - tau(p))` with `tau = tau_0 + delta(p)` is, in the
//! algebra of a carrier whose `delta` has value zero, exactly
//!
//! $$x_j(t - \tau) = \sum_{k=0}^{K} \frac{(-\delta)^k}{k!} X_j^{(k)}(t - \tau_0),$$
//!
//! where `X_j^{(k)}` is the `k`-th time derivative of the stored carrier trajectory (its value and
//! every parameter derivative) and `K` the carrier's order. `X^{(0)}` and `X^{(1)}` are the store's
//! interpolant and its rate (the right-hand side re-evaluated at each node). At first order the
//! sum is the first-order driver's `s_j - x_j' d tau / d p`; at second order it adds
//! `y_pq - y'_p tau_q - y'_q tau_p + y'' tau_p tau_q - y' tau_pq`. Before the state start the
//! declared history is read at the moving instant itself
//! (`ExecutableModelPlan::delay_history_shifted`).
//!
//! **The time jets.** `X^{(k)}`, `k >= 2`, is never a time derivative of the stored interpolant:
//! a node's values carry the stepper's local errors, and the `k`-th derivative of a piece through
//! them amplifies those by `h^-k`, which at fourth order fed back into bdf's error test and drove
//! its step toward zero. Each node (and each piece's midpoint) stores instead its *jets*, computed
//! from the dynamics: the flow of the right-hand side over a time direction `e` appended to the
//! carrier (`Carrier::extend`), exact in that algebra because `e` has value zero, whose `k`-th
//! derivative along `e` is `X^{(k)}` (`Carrier::slice`), carried to parameter order `K - k`, all
//! that `delta^k X^{(k)}` reads. The delayed reads inside that flow are the stored jets' own. On a
//! piece a jet entry is the quintic Hermite through the ends and midpoint with the next jet as its
//! derivative, or, where the next jet carries no entry of that order, the quadratic through the
//! three values ([`super::Store::eval_jets`]).
//!
//! **The jump correction.** A discontinuity of order `o` in a state (`x^(o)` jumps: a bolus is
//! order 0, an infusion's start order 1) reaches the right-hand side through lag `k` at
//! `s + tau_k`, where `s` is where it lies, and the state's `x^(o+1)` jumps there. Where a
//! parameter moves that instant, `t* = t_0 + Delta(p)` with `Delta` the sum of the lag movements
//! along the path that brought it (so `2 tau` from the state start moves by `2 delta`), the carrier
//! is corrected there by composing the flows on either side (`switch_jumps::flow`, exact in the
//! carrier's algebra):
//!
//! $$X^+ = \Phi^+_{-\Delta}\left(\Phi^-_{\Delta}(X^-)\right),$$
//!
//! with `Phi-` reading the delayed values from before the discontinuity and `Phi+` from after it.
//! At first order this is `(f^- - f^+) Delta_p`; the correction of an order-`o` discontinuity is
//! `O(Delta^(o+1))`, so a carrier of order `K` corrects every one with `o < K`: a kink matters at
//! second order. A record within `KINK_BAND` of such an instant has no derivative of order `o + 1`
//! and is refused by name, as at first order.
//!
//! Refused by name where the derivative is not defined or not carried: two corrections at one stop
//! whose instants move differently, or one beside an unmoving discontinuity of order below the
//! carrier's (the order of the two crossings flips with the parameters), a dose or reset at a
//! moving breakpoint (same reason), a smooth covariate series in the dynamics (its own time
//! derivatives would enter the flows), and every method but `bdf`, `tsit45` and `auto`.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{
    CompiledOdeComponent, DualNumber, ExecutableModelPlan, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, HigherOrderDual, SecondOrderDual, SensitivityErrorControl,
};
use mantra_types::{MantraError, Result, SemanticId};

use super::{
    drive, merged, refuse, schedule, Course, HistoryPieces, JacobianBase, Progress, Side, Stop,
    Store, System, BREAKPOINT_DEPTH, KINK_BAND, STORE_PEAK,
};
use crate::ode::{
    action_dose_effect, check_endpoint_readouts, fixed_at_record, generic_ode_kernel,
    graded_reference, is_observation_like, push_observation_prediction,
    push_second_order_prediction_or_probe, require_bound_covariates, smooth_covariate_fixed_map,
    solve_with_auto_fallback, start_inflow, static_dose_effect, stop_inflow, tape_forward,
    unpack_second_order, Integration, OdeDoseEffect, OdeStateSecondOrder, SymmetricIndex,
};
use crate::Prediction;

/// A derivative carrier the driver solves with: how one state's carrier packs into the augmented
/// state (value first), and what this pass does with a record.
pub(crate) trait Carrier: DualNumber + Clone + 'static {
    type Layout: 'static;
    /// The solve's name in a refusal.
    const PASS: &'static str;
    fn layout(
        fixed: &BTreeMap<SemanticId, Self>,
        random: &BTreeMap<SemanticId, Self>,
    ) -> Self::Layout;
    /// Scalars one state occupies.
    fn chunk(layout: &Self::Layout) -> usize;
    /// The highest derivative order carried.
    fn order(layout: &Self::Layout) -> usize;
    /// An exact zero of the carried shape.
    fn zero(layout: &Self::Layout) -> Self;
    fn pack(layout: &Self::Layout, value: &Self, out: &mut [f64]);
    fn unpack(layout: &Self::Layout, chunk: &[f64], into: &mut Self);
    /// The method the policy selects for this pass.
    fn method(solver: &GenericOdeSolverPolicy) -> GenericOdeSolverMethod;
    /// Pushes the prediction (or probe) an observation-like record reads.
    #[allow(clippy::too_many_arguments)]
    fn push(
        predictions: &mut Vec<(Prediction, Self)>,
        probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
        subject: &SubjectEvents,
        record: &mantra_data::EventRecord,
        compartments: &[Self],
        infusion: &[f64],
        model: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, Self>,
        random: &BTreeMap<SemanticId, Self>,
    ) -> Result<()>;
    /// `value` with one direction appended after its own, along which it does not vary: the time
    /// direction of a jet.
    fn extend(layout: &Self::Layout, value: &Self) -> Self;
    /// The appended direction itself: value zero, derivative one along it.
    fn direction(layout: &Self::Layout) -> Self;
    /// `d^k / de^k` of an extended carrier along the appended direction `e`, in the layout's own
    /// shape (its slots above order `K - k` are zero: the extended carrier holds none).
    fn slice(layout: &Self::Layout, extended: &Self, k: usize) -> Self;
    /// The derivative order of each packed entry of one state's chunk.
    fn entry_orders(layout: &Self::Layout) -> Vec<usize>;
}

impl Carrier for SecondOrderDual {
    type Layout = usize;
    const PASS: &'static str = "the second-order";

    fn layout(fixed: &BTreeMap<SemanticId, Self>, random: &BTreeMap<SemanticId, Self>) -> usize {
        fixed
            .values()
            .chain(random.values())
            .next()
            .map_or(0, |value| value.gradient.len())
    }

    fn chunk(dimension: &usize) -> usize {
        1 + dimension + dimension * dimension
    }

    fn order(_: &usize) -> usize {
        2
    }

    fn zero(dimension: &usize) -> Self {
        SecondOrderDual::constant(0.0, *dimension)
    }

    fn pack(dimension: &usize, value: &Self, out: &mut [f64]) {
        let d = *dimension;
        out[0] = value.value;
        out[1..1 + d].copy_from_slice(&value.gradient);
        out[1 + d..1 + d + d * d].copy_from_slice(value.hessian.as_flat());
    }

    fn unpack(dimension: &usize, chunk: &[f64], into: &mut Self) {
        *into = unpack_second_order(chunk, *dimension);
    }

    fn method(solver: &GenericOdeSolverPolicy) -> GenericOdeSolverMethod {
        solver.second_order
    }

    fn push(
        predictions: &mut Vec<(Prediction, Self)>,
        probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
        subject: &SubjectEvents,
        record: &mantra_data::EventRecord,
        compartments: &[Self],
        infusion: &[f64],
        model: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, Self>,
        random: &BTreeMap<SemanticId, Self>,
    ) -> Result<()> {
        let state = OdeStateSecondOrder {
            compartments: compartments.to_vec(),
            infusion_rates: infusion.to_vec(),
            transit_history: Vec::new(),
            time: record.time,
        };
        push_second_order_prediction_or_probe(
            predictions,
            probes,
            subject,
            record,
            &state,
            model,
            fixed,
            random,
        )
        .map(|_| ())
    }

    fn extend(dimension: &usize, value: &Self) -> Self {
        let d = *dimension;
        let mut out = SecondOrderDual::constant(value.value, d + 1);
        out.gradient[..d].copy_from_slice(&value.gradient);
        let (from, to) = (value.hessian.as_flat(), out.hessian.as_flat_mut());
        for i in 0..d {
            to[i * (d + 1)..i * (d + 1) + d].copy_from_slice(&from[i * d..(i + 1) * d]);
        }
        out
    }

    fn direction(dimension: &usize) -> Self {
        let mut out = SecondOrderDual::constant(0.0, dimension + 1);
        out.gradient[*dimension] = 1.0;
        out
    }

    fn slice(dimension: &usize, extended: &Self, k: usize) -> Self {
        let d = *dimension;
        let e = d;
        let h = extended.hessian.as_flat();
        let mut out = SecondOrderDual::constant(0.0, d);
        match k {
            0 => {
                out.value = extended.value;
                out.gradient.copy_from_slice(&extended.gradient[..d]);
                let to = out.hessian.as_flat_mut();
                for i in 0..d {
                    to[i * d..(i + 1) * d].copy_from_slice(&h[i * (d + 1)..i * (d + 1) + d]);
                }
            }
            1 => {
                out.value = extended.gradient[e];
                out.gradient
                    .copy_from_slice(&h[e * (d + 1)..e * (d + 1) + d]);
            }
            2 => out.value = h[e * (d + 1) + e],
            _ => {}
        }
        out
    }

    fn entry_orders(dimension: &usize) -> Vec<usize> {
        let d = *dimension;
        let mut orders = vec![0];
        orders.extend(std::iter::repeat_n(1, d));
        orders.extend(std::iter::repeat_n(2, d * d));
        orders
    }
}

/// The higher-order carrier's packing: the augmented solve's own index, and the zero of its shape.
pub(crate) struct HigherLayout {
    index: SymmetricIndex,
    zero: HigherOrderDual,
    order: usize,
}

impl Carrier for HigherOrderDual {
    type Layout = HigherLayout;
    const PASS: &'static str = "the higher-order";

    fn layout(
        fixed: &BTreeMap<SemanticId, Self>,
        random: &BTreeMap<SemanticId, Self>,
    ) -> HigherLayout {
        let reference = graded_reference(fixed, random);
        let dimension = reference.map_or(0, |value| value.d1.len());
        let max_order = reference.map_or(4, |value| value.max_order);
        let d2_theta = reference.map_or(0, |value| value.d2.theta());
        let d3_grading =
            reference.map_or_else(mantra_model::Grading::dense, |value| value.d3.grading());
        let d4_grading =
            reference.map_or_else(mantra_model::Grading::dense, |value| value.d4.grading());
        HigherLayout {
            index: SymmetricIndex::build_shaped(
                dimension, max_order, d2_theta, d3_grading, d4_grading,
            ),
            zero: reference
                .map(HigherOrderDual::zeros_like)
                .unwrap_or_else(|| HigherOrderDual::constant(0.0, dimension)),
            order: usize::from(max_order),
        }
    }

    fn chunk(layout: &HigherLayout) -> usize {
        layout.index.chunk_len()
    }

    fn order(layout: &HigherLayout) -> usize {
        layout.order
    }

    fn zero(layout: &HigherLayout) -> Self {
        layout.zero.clone()
    }

    fn pack(layout: &HigherLayout, value: &Self, out: &mut [f64]) {
        layout.index.pack_into(value, out);
    }

    fn unpack(layout: &HigherLayout, chunk: &[f64], into: &mut Self) {
        layout.index.unpack_into(chunk, into);
    }

    fn method(solver: &GenericOdeSolverPolicy) -> GenericOdeSolverMethod {
        solver.higher_order
    }

    fn push(
        predictions: &mut Vec<(Prediction, Self)>,
        _probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
        subject: &SubjectEvents,
        record: &mantra_data::EventRecord,
        compartments: &[Self],
        _infusion: &[f64],
        model: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, Self>,
        random: &BTreeMap<SemanticId, Self>,
    ) -> Result<()> {
        if matches!(record.event, EventKind::AnalysisProbe { .. }) {
            return Err(MantraError::Unsupported(
                "analysis probes are not evaluated through higher-order derivative paths".into(),
            ));
        }
        push_observation_prediction(
            predictions,
            subject,
            record,
            model,
            compartments,
            fixed,
            random,
        )
    }

    /// The appended direction is eta-typed (it follows every coordinate of the shape), so a
    /// theta-graded shape keeps every power of it.
    fn extend(layout: &HigherLayout, value: &Self) -> Self {
        let d = layout.zero.dimension();
        let slots: Vec<usize> = (0..d).collect();
        value.embed(&slots, d + 1, value.d3.grading().theta_count())
    }

    fn direction(layout: &HigherLayout) -> Self {
        let d = layout.zero.dimension();
        let mut out = Self::extend(layout, &layout.zero);
        out.d1[d] = 1.0;
        out
    }

    fn slice(layout: &HigherLayout, extended: &Self, k: usize) -> Self {
        let d = layout.zero.dimension();
        let max = usize::from(extended.max_order);
        // The entry of `extended` at the sorted parameter indices `own` and `k` copies of `e`.
        let slot = |own: &[usize]| -> f64 {
            let order = own.len() + k;
            if order > max {
                return 0.0;
            }
            let mut index: Vec<usize> = own.to_vec();
            index.extend(std::iter::repeat_n(d, k));
            match index.len() {
                0 => extended.value,
                1 => extended.d1[index[0]],
                2 => extended.d2.get(index[0], index[1]),
                3 => {
                    let at = [index[0], index[1], index[2]];
                    if extended.d3.retains(at) {
                        extended.d3[at]
                    } else {
                        0.0
                    }
                }
                _ => {
                    let at = [index[0], index[1], index[2], index[3]];
                    if extended.d4.retains(at) {
                        extended.d4[at]
                    } else {
                        0.0
                    }
                }
            }
        };
        let mut out = layout.zero.clone();
        out.value = slot(&[]);
        let own_max = usize::from(out.max_order);
        if k + 1 > max {
            return out;
        }
        for i in 0..d {
            out.d1[i] = slot(&[i]);
        }
        if k + 2 <= max && own_max >= 2 {
            for i in 0..d {
                for j in i..d {
                    if out.d2.retains(i, j) {
                        out.d2.set_symmetric(i, j, slot(&[i, j]));
                    }
                }
            }
        }
        if k + 3 <= max && own_max >= 3 {
            for i in 0..d {
                for j in i..d {
                    for l in j..d {
                        if out.d3.retains([i, j, l]) {
                            out.d3[[i, j, l]] = slot(&[i, j, l]);
                        }
                    }
                }
            }
        }
        out
    }

    /// Each retained entry of the shape marked with its order, packed as a chunk is.
    fn entry_orders(layout: &HigherLayout) -> Vec<usize> {
        let d = layout.zero.dimension();
        let mut marked = layout.zero.clone();
        marked.d1.fill(1.0);
        for i in 0..d {
            for j in i..d {
                if marked.d2.retains(i, j) {
                    marked.d2.set_symmetric(i, j, 2.0);
                }
                for l in j..d {
                    if marked.max_order >= 3 && marked.d3.retains([i, j, l]) {
                        marked.d3[[i, j, l]] = 3.0;
                    }
                    for m in l..d {
                        if marked.max_order >= 4 && marked.d4.retains([i, j, l, m]) {
                            marked.d4[[i, j, l, m]] = 4.0;
                        }
                    }
                }
            }
        }
        let mut packed = vec![0.0; Self::chunk(layout)];
        Self::pack(layout, &marked, &mut packed);
        packed.iter().map(|&order| order as usize).collect()
    }
}

#[cfg(test)]
thread_local! {
    /// Withholds every moving breakpoint's correction on this thread: the evidence that the
    /// derivatives fail visibly without it.
    static WITHOUT_CORRECTION: Cell<bool> = const { Cell::new(false) };
}

/// Whether a test withheld the corrections (never in production).
fn correction_withheld() -> bool {
    #[cfg(test)]
    {
        WITHOUT_CORRECTION.with(Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// A state's declared history, evaluated once where it does not vary.
enum Past<C> {
    Constant(C),
    Varying,
    Unread,
}

/// Which side of a time two nodes share each lag's read takes.
#[derive(Clone, Copy)]
enum Sides<'a> {
    All(bool),
    Only(usize),
    /// The lags of one moving breakpoint on the right, every other on the left.
    Group(&'a [bool]),
}

impl Sides<'_> {
    fn right(&self, k: usize) -> bool {
        match self {
            Sides::All(right) => *right,
            Sides::Only(only) => *only == k,
            Sides::Group(group) => group[k],
        }
    }
}

/// One discontinuity reaching a stop through one lag: the lag counts of its path (the instant
/// moves by their sum of lag movements) and the order of the discontinuity in the state it reads.
struct Crossing<C> {
    lag: usize,
    counts: Vec<usize>,
    order: usize,
    /// `Delta(p)`: how the instant moves, value zero.
    movement: C,
}

/// [`super::propagate`], keeping each crossing's path and order: `(time, lag, counts, order of
/// the discontinuity read)`. The same traversal, so the same floating-point times.
fn crossings(
    sources: &[(f64, usize)],
    lags: &[f64],
    end: f64,
) -> Vec<(f64, usize, Vec<usize>, usize)> {
    let mut found = Vec::new();
    let mut frontier: Vec<(f64, usize, Vec<usize>)> = sources
        .iter()
        .map(|&(time, order)| (time, order, vec![0; lags.len()]))
        .collect();
    while let Some((time, order, counts)) = frontier.pop() {
        if order >= BREAKPOINT_DEPTH {
            continue;
        }
        for (k, lag) in lags.iter().enumerate() {
            let next = time + lag;
            if next <= end || merged(next, end) {
                let mut path = counts.clone();
                path[k] += 1;
                found.push((next, k, path.clone(), order));
                frontier.push((next, order + 1, path));
            }
        }
    }
    found
}

/// `m`: the highest power of any lag's movement that is not identically zero in the carrier's
/// shape, at least 1 (and `K` at most). A theta-graded shape drops every slot past a theta
/// degree, so where each lag moves with fixed effects only, `delta^(m+1)` vanishes, and with it
/// every product of `m + 1` movements (each is fixed-effect only, so the product's every slot has
/// theta degree `m + 1`); a lag that moves with a random effect keeps every power. The delayed
/// read's Taylor series then ends at `delta^m` exactly. The jets past `y^(m)` are not computed,
/// and those through it are exact in every slot such a read can reach: a term the truncation
/// drops from a jet's own delayed reads carries at least `m + 1 - k` movements in `y^(k)`, so it
/// reaches a read only multiplied by `delta^k`, `m + 1` movements in all.
fn jet_order<C: DualNumber>(shifts: &[C], order: usize) -> usize {
    let mut m = 1;
    for shift in shifts.iter().filter(|s| s.has_derivatives()) {
        let mut power = shift.clone();
        for k in 2..=order {
            power = power.multiply(shift);
            if !power.has_derivatives() {
                break;
            }
            m = m.max(k);
        }
    }
    m
}

/// The carriers one algebra evaluates the dynamics over: the layout's own (the stepper and the
/// breakpoint corrections), or with the time direction appended (a node's jets).
struct Space<C> {
    extended: bool,
    dimension: usize,
    fixed: RefCell<BTreeMap<SemanticId, C>>,
    random: BTreeMap<SemanticId, C>,
    past_fixed: BTreeMap<SemanticId, C>,
    past_random: BTreeMap<SemanticId, C>,
    /// Per lag, `-(tau - tau_0)`: how its read's instant moves, value zero.
    shifts: Vec<C>,
    past: Vec<Past<C>>,
    states: RefCell<BTreeMap<SemanticId, C>>,
    scratch: RefCell<Vec<C>>,
}

/// Everything the stepper's closures and the stops read, over carrier `C`.
struct Carried<C: Carrier> {
    plan: Rc<ExecutableModelPlan>,
    compartments: Vec<SemanticId>,
    n: usize,
    chunk: usize,
    width: usize,
    /// The highest derivative order carried, `K`.
    order: usize,
    /// `m`, the highest power of a lag's movement the carrier holds (`delta^(m+1) = 0` in its
    /// shape): the Taylor series of a delayed read stops there, and the jets are `y'' .. y^(m)`.
    /// It is `K` unless the shape drops the higher powers (a lag that moves with fixed effects
    /// only, under a grading that caps their degree); see [`jet_order`].
    jet_order: usize,
    layout: C::Layout,
    start: f64,
    lags: Vec<f64>,
    moves: Vec<bool>,
    reads: Vec<(usize, usize, SemanticId)>,
    store: RefCell<Store>,
    segment_start: Cell<f64>,
    infusion: RefCell<Vec<f64>>,
    /// The event time, where the dynamics read it.
    time_slot: Option<SemanticId>,
    reference: Space<C>,
    /// The appended time direction's algebra, in which a node's jets are computed.
    jet_space: Space<C>,
    /// The time direction `e` itself.
    direction: C,
    /// Per jet entry, whether the next block holds its time derivative: the jet `y^(k)` is
    /// carried to derivative order `K - k`, so an entry of order `K - k` has none.
    sloped: Vec<bool>,
    /// The store's rows at a read: value, rate and the jets `d^k y / dt^k`, `k = 2..=K`.
    rows: RefCell<[Vec<f64>; 3]>,
    /// The value block's Jacobian at its base point `(t, y)`, row-major `n x n`.
    jacobian: RefCell<Option<JacobianBase>>,
}

impl<C: Carrier> Carried<C> {
    fn chunk_of<'a>(&self, row: &'a [f64], j: usize) -> &'a [f64] {
        &row[j * self.chunk..(j + 1) * self.chunk]
    }

    /// A stored chunk as a carrier of `space`.
    fn read(&self, space: &Space<C>, chunk: &[f64], scratch: &mut C) -> C {
        C::unpack(&self.layout, chunk, scratch);
        if space.extended {
            C::extend(&self.layout, scratch)
        } else {
            scratch.clone()
        }
    }

    /// Every delayed slot of `space` at time `t`, the read's instant moved by `elapsed` as well
    /// where given (inside a breakpoint's flow or a node's jet), each lag on the side `sides`
    /// names: `sum_k shift^k / k! y^(k)(t - tau_0)` with `y^(0)`, `y^(1)` the store's interpolant
    /// and rate, `y^(k)` its jets.
    fn fill_delayed(
        &self,
        space: &Space<C>,
        t: f64,
        elapsed: Option<&C>,
        sides: Sides<'_>,
    ) -> Result<()> {
        let mut fixed = space.fixed.borrow_mut();
        if let Some(slot) = &self.time_slot {
            let time = C::constant(t, space.dimension);
            let time = match elapsed {
                Some(elapsed) => time.add(elapsed),
                None => time,
            };
            fixed.insert(slot.clone(), time);
        }
        let mut scratch = C::zero(&self.layout);
        for k in 0..self.lags.len() {
            let right = sides.right(k);
            let shift = match (self.moves[k], elapsed) {
                (true, Some(elapsed)) => Some(space.shifts[k].add(elapsed)),
                (true, None) => Some(space.shifts[k].clone()),
                (false, Some(elapsed)) => Some(elapsed.clone()),
                (false, None) => None,
            };
            let q = t - self.lags[k];
            let q = if merged(q, self.start) {
                self.start
            } else {
                self.store.borrow().snap(q)
            };
            if q < self.start || (q == self.start && !right) {
                for (j, lag, slot) in &self.reads {
                    if *lag != k {
                        continue;
                    }
                    let value = match &space.past[*j] {
                        Past::Unread => continue,
                        Past::Constant(value) => value.clone(),
                        Past::Varying => self.plan.delay_history_shifted(
                            *j,
                            q,
                            shift.as_ref().unwrap_or(&C::constant(0.0, space.dimension)),
                            self.start,
                            &space.past_fixed,
                            &space.past_random,
                            space.dimension,
                        )?,
                    };
                    fixed.insert(slot.clone(), value);
                }
                continue;
            }
            let terms = if shift.is_some() { self.jet_order } else { 0 };
            let mut rows = self.rows.borrow_mut();
            {
                let store = self.store.borrow();
                store.eval(q, right, false, &mut rows[0]);
                if terms >= 1 {
                    store.eval(q, right, true, &mut rows[1]);
                }
                if terms >= 2 {
                    store.eval_jets(q, right, self.jet_order - 1, &self.sloped, &mut rows[2])?;
                }
            }
            for (j, lag, slot) in &self.reads {
                if *lag != k {
                    continue;
                }
                let mut leaf = self.read(space, self.chunk_of(&rows[0], *j), &mut scratch);
                if let Some(shift) = &shift {
                    let mut power = shift.clone();
                    let mut factorial = 1.0;
                    for m in 1..=terms {
                        factorial *= m as f64;
                        let chunk = if m == 1 {
                            self.chunk_of(&rows[1], *j)
                        } else {
                            let at = (m - 2) * self.width + j * self.chunk;
                            &rows[2][at..at + self.chunk]
                        };
                        let term = self.read(space, chunk, &mut scratch);
                        leaf = leaf.add(&power.multiply(&term).scale(1.0 / factorial));
                        if m < terms {
                            power = power.multiply(shift);
                        }
                    }
                }
                fixed.insert(slot.clone(), leaf);
            }
        }
        Ok(())
    }

    /// The tape of `space` at the states and delayed slots in place: each state's rate (with its
    /// inflow), or `None` where the tape left its domain.
    fn rates(&self, space: &Space<C>) -> Result<Option<Vec<C>>> {
        let fixed = space.fixed.borrow();
        let states = space.states.borrow();
        let mut scratch = space.scratch.borrow_mut();
        if tape_forward(&self.plan, &fixed, &space.random, &states, &mut scratch).is_err() {
            return Ok(None);
        }
        let infusion = self.infusion.borrow();
        let mut rates = Vec::with_capacity(self.n);
        for (i, inflow) in infusion.iter().enumerate() {
            let rate = self.plan.ode_tape_compartment(&scratch, i)?;
            rates.push(if *inflow == 0.0 {
                rate.clone()
            } else {
                rate.add(&C::constant(*inflow, space.dimension))
            });
        }
        Ok(Some(rates))
    }

    fn augmented_checked(
        &self,
        t: f64,
        y: &[f64],
        sides: Sides<'_>,
        out: &mut [f64],
    ) -> Result<bool> {
        let space = &self.reference;
        {
            let mut states = space.states.borrow_mut();
            for (i, id) in self.compartments.iter().enumerate() {
                let leaf = states.get_mut(id).expect("a leaf per compartment");
                C::unpack(&self.layout, &y[i * self.chunk..(i + 1) * self.chunk], leaf);
            }
        }
        self.fill_delayed(space, t, None, sides)?;
        let Some(rates) = self.rates(space)? else {
            return Ok(false);
        };
        for (i, rate) in rates.iter().enumerate() {
            C::pack(
                &self.layout,
                rate,
                &mut out[i * self.chunk..(i + 1) * self.chunk],
            );
        }
        Ok(out.iter().all(|v| v.is_finite()))
    }

    fn augmented_sides(&self, t: f64, y: &[f64], sides: Sides<'_>, out: &mut [f64]) -> bool {
        let ok = self.augmented_checked(t, y, sides, out).unwrap_or(false);
        if !ok {
            out.fill(f64::NAN);
        }
        ok
    }

    /// The right-hand side over carriers of `space`, at the carrier instant `time` (a breakpoint's
    /// flow, or a node's jet).
    fn rhs_carriers(
        &self,
        space: &Space<C>,
        x: &[C],
        time: &C,
        sides: Sides<'_>,
    ) -> Result<Vec<C>> {
        {
            let mut states = space.states.borrow_mut();
            for (id, value) in self.compartments.iter().zip(x) {
                states.insert(id.clone(), value.clone());
            }
        }
        let t = time.value();
        let elapsed = time.subtract(&C::constant(t, space.dimension));
        self.fill_delayed(space, t, Some(&elapsed), sides)?;
        let rates = self.rates(space)?.ok_or_else(|| {
            MantraError::Numerical(format!(
                "the delayed right-hand side left its domain at t = {t}"
            ))
        })?;
        if !rates.iter().all(DualNumber::is_finite) {
            return Err(MantraError::Numerical(format!(
                "the delayed right-hand side is not finite at t = {t}"
            )));
        }
        Ok(rates)
    }

    /// The time jets `d^k y / dt^k`, `k = 2..=m`, of the state `y` at `t` (its delayed reads on
    /// the `right` or left), packed block by block: the flow of the dynamics over the time
    /// direction `e`, its `k`-th derivative along `e` being `y^(k)`. The flow's `m` Picard
    /// iterations make every coefficient through `e^m` exact (`e` has value zero; a coefficient
    /// above `e^m` is never read, and no product lowers a power of `e`). The delayed reads inside
    /// it are the stored jets', so no stored value is ever differentiated in time.
    fn jets(&self, t: f64, y: &[f64], right: bool) -> Result<Vec<f64>> {
        let space = &self.jet_space;
        let mut scratch = C::zero(&self.layout);
        let x: Vec<C> = (0..self.n)
            .map(|i| self.read(space, self.chunk_of(y, i), &mut scratch))
            .collect();
        let start = C::constant(t, space.dimension);
        let path = crate::switch_jumps::flow(
            &x,
            &start,
            &self.direction,
            self.jet_order,
            &mut |state: &[C], at: &C| self.rhs_carriers(space, state, at, Sides::All(right)),
        )?;
        let mut out = vec![0.0; (self.jet_order - 1) * self.width];
        for k in 2..=self.jet_order {
            for (i, value) in path.iter().enumerate() {
                let at = (k - 2) * self.width + i * self.chunk;
                C::pack(
                    &self.layout,
                    &C::slice(&self.layout, value, k),
                    &mut out[at..at + self.chunk],
                );
            }
        }
        Ok(out)
    }

    fn pack_states(&self, x: &[C], y: &mut [f64]) {
        for (i, value) in x.iter().enumerate() {
            C::pack(
                &self.layout,
                value,
                &mut y[i * self.chunk..(i + 1) * self.chunk],
            );
        }
    }

    fn unpack_states(&self, y: &[f64]) -> Vec<C> {
        (0..self.n)
            .map(|i| {
                let mut value = C::zero(&self.layout);
                C::unpack(
                    &self.layout,
                    &y[i * self.chunk..(i + 1) * self.chunk],
                    &mut value,
                );
                value
            })
            .collect()
    }
}

impl<C: Carrier> System for Carried<C> {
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
        *self.jacobian.borrow_mut() = None;
    }

    fn augmented(&self, t: f64, y: &[f64], side: Side, out: &mut [f64]) -> bool {
        let sides = match side {
            Side::All(right) => Sides::All(right),
            Side::Only(k) => Sides::Only(k),
        };
        self.augmented_sides(t, y, sides, out)
    }

    /// The value block's Jacobian `J`, by differences, applied to every coefficient block of `v`:
    /// the diagonal blocks of the augmented Jacobian are each `J`, and its blocks below the
    /// diagonal (a lower coefficient's pull on a higher one) are left to the Newton iteration, as
    /// the augmented second- and higher-order solves' own preconditioner leaves them.
    fn jacobian_product(&self, t: f64, x: &[f64], v: &[f64], out: &mut [f64]) {
        let (n, chunk, width) = (self.n, self.chunk, self.width);
        if v.iter().any(|e| e.is_nan()) {
            out[..width].fill(f64::NAN);
            return;
        }
        let cached = self
            .jacobian
            .borrow()
            .as_ref()
            .filter(|(at, point, _)| *at == t && point.as_slice() == x)
            .map(|(_, _, jacobian)| jacobian.clone());
        let jacobian = match cached {
            Some(jacobian) => jacobian,
            None => {
                let right = t <= self.segment_start.get();
                let mut f0 = vec![0.0; width];
                self.augmented_sides(t, x, Sides::All(right), &mut f0);
                let mut jacobian = vec![0.0; n * n];
                let mut moved = x.to_vec();
                let mut f1 = vec![0.0; width];
                for m in 0..n {
                    let eps = 1e-7 * (1.0 + x[m * chunk].abs());
                    moved[m * chunk] = x[m * chunk] + eps;
                    self.augmented_sides(t, &moved, Sides::All(right), &mut f1);
                    moved[m * chunk] = x[m * chunk];
                    for i in 0..n {
                        jacobian[i * n + m] = (f1[i * chunk] - f0[i * chunk]) / eps;
                    }
                }
                *self.jacobian.borrow_mut() = Some((t, x.to_vec(), jacobian.clone()));
                jacobian
            }
        };
        for i in 0..n {
            for c in 0..chunk {
                out[i * chunk + c] = (0..n).map(|m| jacobian[i * n + m] * v[m * chunk + c]).sum();
            }
        }
    }

    fn atol(&self, integration: &Integration) -> Result<Vec<f64>> {
        let per_state = integration.atol_for_states(&self.compartments)?;
        let mut atol = Vec::with_capacity(self.width);
        for value in per_state {
            atol.push(value);
            atol.extend(std::iter::repeat_n(
                value * integration.deriv_atol_factor,
                self.chunk - 1,
            ));
        }
        Ok(atol)
    }

    /// The jets of the node just stored, and of the midpoint of the piece it ends.
    fn stored(&self, right: bool) -> Result<()> {
        if self.jet_order < 2 {
            return Ok(());
        }
        let (t, y, mid) = {
            let store = self.store.borrow();
            let len = store.ts.len();
            let w = self.width;
            let t = store.ts[len - 1];
            let y = store.ys[(len - 1) * w..len * w].to_vec();
            let mid = (len >= 2 && store.has_mid[len - 2]).then(|| {
                (
                    0.5 * (store.ts[len - 2] + t),
                    store.mid_ys[(len - 2) * w..(len - 1) * w].to_vec(),
                )
            });
            (t, y, mid)
        };
        let node = self.jets(t, &y, right)?;
        let mid = match mid {
            Some((t_mid, y_mid)) => Some(self.jets(t_mid, &y_mid, false)?),
            None => None,
        };
        self.store.borrow_mut().push_jets(&node, mid.as_deref());
        Ok(())
    }
}

/// Entry point: the second- or higher-order `generic_ode` solve of a plan with delays.
pub(crate) fn simulate_subject_delayed<C: Carrier>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, C>,
    random: &BTreeMap<SemanticId, C>,
    solver: GenericOdeSolverPolicy,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, C)>> {
    let method = C::method(&solver);
    if !matches!(
        method,
        GenericOdeSolverMethod::Bdf | GenericOdeSolverMethod::Tsit45 | GenericOdeSolverMethod::Auto
    ) {
        return Err(refuse(format!(
            "a model with delayed states is solved by the method of steps on bdf, tsit45 or \
auto only, and {} pass selects {method:?}",
            C::PASS
        )));
    }
    solve_with_auto_fallback(method, |method| {
        let mut found = Vec::new();
        let predictions = simulate_with(
            model,
            subject,
            fixed,
            random,
            solver,
            method,
            probes.is_some().then_some(&mut found),
            super::PRODUCTION_PIECES,
        )?;
        if let Some(sink) = probes.as_deref_mut() {
            sink.extend(found);
        }
        Ok(predictions)
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_with<C: Carrier>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed_in: &BTreeMap<SemanticId, C>,
    random_in: &BTreeMap<SemanticId, C>,
    solver: GenericOdeSolverPolicy,
    method: GenericOdeSolverMethod,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    pieces: HistoryPieces,
) -> Result<Vec<(Prediction, C)>> {
    let ode = generic_ode_kernel(model)?;
    let delays = model
        .delays()
        .ok_or_else(|| refuse("the delayed driver was reached for a plan with no delays".into()))?;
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
    if integration.sensitivity_error_control == SensitivityErrorControl::Excluded {
        return Err(refuse(
            "a model with delayed states tests its derivatives with its state; \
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
    require_bound_covariates(model, fixed_in)?;
    check_endpoint_readouts(model)?;

    let layout = C::layout(fixed_in, random_in);
    let dimension = fixed_in
        .values()
        .chain(random_in.values())
        .next()
        .map_or(0, DualNumber::dimension);
    let order = C::order(&layout);
    let chunk = C::chunk(&layout);
    let n = ode.compartments.len();
    let width = n * chunk;
    let start = subject.state_start();
    let zero = C::zero(&layout);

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
    let time_id = mantra_model::time_leaf_synthetic_id();
    if let Some(id) = smooth.keys().find(|id| **id != time_id) {
        return Err(refuse(format!(
            "{} pass of a model with delayed states does not carry a smoothly interpolated \
covariate ({}) in the dynamics: a moving breakpoint's correction would need its time derivatives",
            C::PASS,
            id.0
        )));
    }
    let subject_clocks = crate::clocks::SubjectClocks::resolve(model, subject)?;
    let lowered = crate::dose_events::events_for_execution(model, subject)?;
    let dose_context = crate::dose_events::styles::seeded(model, &fixed, random_in);
    let mut scheduler =
        crate::dose_events::EventScheduler::new(model, &lowered, dose_context.as_ref())?;
    scheduler.set_registers(jumps.register_rows());
    let events = &lowered.events;

    // Lags and how each read's instant moves.
    let mut lags = Vec::with_capacity(delays.lags.len());
    let mut shifts = Vec::with_capacity(delays.lags.len());
    for lag in &delays.lags {
        let value = lag.forward(&fixed, dimension)?;
        if !(value.value().is_finite() && value.value() > 0.0) {
            return Err(MantraError::Validation(format!(
                "a delay lag must be positive and finite, got {}",
                value.value()
            )));
        }
        lags.push(value.value());
        shifts.push(C::constant(value.value(), dimension).subtract(&value));
    }
    let moves: Vec<bool> = shifts.iter().map(DualNumber::has_derivatives).collect();
    let shortest = lags.iter().copied().fold(f64::INFINITY, f64::min);
    let longest = lags.iter().copied().fold(0.0, f64::max);
    let lookback = if moves.iter().any(|m| *m) {
        2.0 * longest
    } else {
        longest
    };

    let past_fixed = fixed.clone();
    let past_random = random_in.clone();
    let mut carrier_fixed = smooth_covariate_fixed_map(&past_fixed, &smooth, start, dimension);
    for read in &delays.reads {
        carrier_fixed.insert(read.slot.clone(), zero.clone());
    }
    let reads: Vec<(usize, usize, SemanticId)> = delays
        .reads
        .iter()
        .map(|read| (read.state, read.lag, read.slot.clone()))
        .collect();
    let unmoved = C::constant(0.0, dimension);
    let mut past = Vec::with_capacity(n);
    for j in 0..n {
        let read = reads.iter().any(|(state, _, _)| *state == j);
        past.push(if !read {
            Past::Unread
        } else if model.delay_history_varies(j) {
            Past::Varying
        } else {
            Past::Constant(model.delay_history_shifted(
                j,
                start,
                &unmoved,
                start,
                &past_fixed,
                &past_random,
                dimension,
            )?)
        });
    }

    let extend_map = |map: &BTreeMap<SemanticId, C>| -> BTreeMap<SemanticId, C> {
        map.iter()
            .map(|(id, value)| (id.clone(), C::extend(&layout, value)))
            .collect()
    };
    let states_of = |zero: &C| -> RefCell<BTreeMap<SemanticId, C>> {
        RefCell::new(
            ode.compartments
                .iter()
                .map(|id| (id.clone(), zero.clone()))
                .collect(),
        )
    };
    let jet_space = Space {
        extended: true,
        dimension: dimension + 1,
        fixed: RefCell::new(extend_map(&carrier_fixed)),
        random: extend_map(random_in),
        past_fixed: extend_map(&past_fixed),
        past_random: extend_map(&past_random),
        shifts: shifts.iter().map(|s| C::extend(&layout, s)).collect(),
        past: past
            .iter()
            .map(|p| match p {
                Past::Constant(value) => Past::Constant(C::extend(&layout, value)),
                Past::Varying => Past::Varying,
                Past::Unread => Past::Unread,
            })
            .collect(),
        states: states_of(&C::extend(&layout, &zero)),
        scratch: RefCell::new(Vec::new()),
    };
    let reference = Space {
        extended: false,
        dimension,
        fixed: RefCell::new(carrier_fixed),
        random: random_in.clone(),
        past_fixed,
        past_random,
        shifts: shifts.clone(),
        past,
        states: states_of(&zero),
        scratch: RefCell::new(Vec::new()),
    };
    let direction = C::direction(&layout);
    let m = jet_order(&shifts, order);
    let blocks = m.max(1) - 1;
    let entry_orders = C::entry_orders(&layout);
    let sloped: Vec<bool> = (2..=m)
        .flat_map(|k| {
            (0..n).flat_map({
                let entry_orders = &entry_orders;
                move |_| entry_orders.iter().map(move |o| o + k < order && k < m)
            })
        })
        .collect();
    let shared = Rc::new(Carried {
        plan: Rc::new(model.clone()),
        compartments: ode.compartments.clone(),
        n,
        chunk,
        width,
        order,
        jet_order: m,
        layout,
        start,
        lags: lags.clone(),
        moves: moves.clone(),
        reads,
        store: RefCell::new(Store::with_jets(width, blocks * width)),
        segment_start: Cell::new(start),
        infusion: RefCell::new(vec![0.0; n]),
        time_slot: smooth.contains_key(&time_id).then_some(time_id),
        reference,
        jet_space,
        direction,
        sloped,
        rows: RefCell::new([
            vec![0.0; width],
            vec![0.0; width],
            vec![0.0; blocks * width],
        ]),
        jacobian: RefCell::new(None),
    });

    let mut compartments: Vec<C> = (0..n)
        .map(|index| {
            initial
                .at_start()
                .get(index)
                .and_then(Option::as_ref)
                .cloned()
                .unwrap_or_else(|| zero.clone())
        })
        .collect();

    // The schedule: the history's knots, the state start, the records; and the crossings.
    let end = events.iter().map(|r| r.time).fold(start, f64::max);
    let mut sources: Vec<(f64, usize)> = Vec::new();
    {
        let mut start_order = 1;
        let mut history_chunk = vec![0.0; chunk];
        let mut state_chunk = vec![0.0; chunk];
        for (j, past) in shared.reference.past.iter().enumerate() {
            if matches!(past, Past::Unread) {
                continue;
            }
            let history = model.delay_history_shifted(
                j,
                start,
                &unmoved,
                start,
                &shared.reference.past_fixed,
                &shared.reference.past_random,
                dimension,
            )?;
            C::pack(&shared.layout, &history, &mut history_chunk);
            C::pack(&shared.layout, &compartments[j], &mut state_chunk);
            if history_chunk != state_chunk {
                start_order = 0;
            }
            for (time, knot_order) in model.delay_history_knots(j, start) {
                if time < start {
                    sources.push((time, knot_order));
                } else {
                    start_order = start_order.min(knot_order);
                }
            }
        }
        sources.push((start, start_order));
    }
    let (stops, sources) = schedule(events, start, sources, &lags, end)?;
    let mut at_stop: Vec<Vec<Crossing<C>>> = (0..stops.len()).map(|_| Vec::new()).collect();
    for (time, lag, counts, crossing_order) in crossings(&sources, &lags, end) {
        if time <= start || merged(time, start) {
            continue;
        }
        let Some(i) = stops.iter().position(|stop| merged(stop.time, time)) else {
            continue;
        };
        if let Some(known) = at_stop[i]
            .iter_mut()
            .find(|c| c.lag == lag && c.counts == counts)
        {
            known.order = known.order.min(crossing_order);
            continue;
        }
        let mut movement = C::constant(0.0, dimension);
        for (k, count) in counts.iter().enumerate() {
            if *count > 0 && moves[k] {
                movement = movement.subtract(&shifts[k].scale(*count as f64));
            }
        }
        at_stop[i].push(Crossing {
            lag,
            counts,
            order: crossing_order,
            movement,
        });
    }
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
        crossings: &at_stop,
        observed_times: &observed_times,
        predictions: &mut predictions,
        probes,
        scheduler: &mut scheduler,
        jumps: &mut jumps,
        compartments: &mut compartments,
    };

    // Records at the state start act before the first node is stored.
    let mut y = vec![0.0; width];
    let mut progress_index = 0;
    shared.pack_states(context.compartments, &mut y);
    if stops.first().is_some_and(|s| merged(s.time, start)) {
        context.act_at_stop(0, &mut y)?;
        progress_index = 1;
    }
    {
        let mut f = vec![0.0; width];
        if !shared.augmented(start, &y, Side::All(true), &mut f) {
            return Err(MantraError::Numerical(format!(
                "the delayed right-hand side is not finite at the state start t = {start}"
            )));
        }
        shared.store.borrow_mut().push(start, &y, &f, None);
        shared.stored(true)?;
    }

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

/// What one drive reads and writes besides the stepper.
struct Context<'c, 's, C: Carrier> {
    ode: &'c CompiledOdeComponent,
    model: &'c ExecutableModelPlan,
    subject: &'c SubjectEvents,
    shared: &'c Rc<Carried<C>>,
    initial: &'c crate::initial_state::InitialState<C>,
    dimension: usize,
    fixed: &'c BTreeMap<SemanticId, C>,
    random: &'c BTreeMap<SemanticId, C>,
    smooth: &'c BTreeMap<SemanticId, crate::covariates::SeriesInterpolator>,
    subject_clocks: &'c crate::clocks::SubjectClocks,
    events: &'s [mantra_data::EventRecord],
    stops: &'c [Stop],
    crossings: &'c [Vec<Crossing<C>>],
    observed_times: &'c [f64],
    predictions: &'c mut Vec<(Prediction, C)>,
    probes: Option<&'c mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    scheduler: &'c mut crate::dose_events::EventScheduler<'s, C>,
    jumps: &'c mut crate::switch_jumps::Jumps<C>,
    /// The states at the last stop acted on (scratch for the records).
    compartments: &'c mut Vec<C>,
}

/// Whether a record changes the state or its inflows.
fn moves_the_state(event: &EventKind) -> bool {
    matches!(
        event,
        EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::Dose { .. }
            | EventKind::Reset { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. }
    )
}

impl<'s, C: Carrier> Context<'_, 's, C> {
    /// Acts at stop `index`, the state `y` (left limits) in hand: the correction of every
    /// discontinuity a parameter moves there, then each record in order. Returns whether the
    /// state or its inflows changed.
    fn act_at_stop(&mut self, index: usize, y: &mut [f64]) -> Result<bool> {
        let shared = Rc::clone(self.shared);
        let stop = &self.stops[index];
        let time = stop.time;
        let order = shared.order;
        let mut changed = false;
        let crossings = &self.crossings[index];
        let moving: Vec<&Crossing<C>> = crossings
            .iter()
            .filter(|c| c.order < order && c.movement.has_derivatives())
            .filter(|_| !correction_withheld())
            .collect();
        if let Some(first) = moving.first() {
            if moving.iter().any(|c| c.counts != first.counts)
                || crossings
                    .iter()
                    .any(|c| c.order < order && !c.movement.has_derivatives())
            {
                return Err(refuse(format!(
                    "two discontinuities of the delayed reads meet at t = {time}, at least one at \
an instant a parameter lag moves: which comes first changes with the parameters, so {} pass has \
no derivative there",
                    C::PASS
                )));
            }
            if stop
                .records
                .iter()
                .any(|&r| moves_the_state(&self.events[r].event))
            {
                return Err(refuse(format!(
                    "a dose or reset at t = {time} lies on a breakpoint a parameter lag moves: \
whether it acts before or after the breakpoint changes with the parameters, so {} pass has no \
derivative there",
                    C::PASS
                )));
            }
            let mut group = vec![false; shared.lags.len()];
            let mut lowest = order;
            for crossing in &moving {
                group[crossing.lag] = true;
                lowest = lowest.min(crossing.order);
            }
            let x = shared.unpack_states(y);
            let start = C::constant(time, self.dimension);
            let delta = &first.movement;
            let order_k = order;
            let reached = crate::switch_jumps::flow(
                &x,
                &start,
                delta,
                order_k,
                &mut |state: &[C], at: &C| {
                    shared.rhs_carriers(&shared.reference, state, at, Sides::All(false))
                },
            )?;
            let corrected = crate::switch_jumps::flow(
                &reached,
                &start.add(delta),
                &delta.scale(-1.0),
                order_k,
                &mut |state: &[C], at: &C| {
                    shared.rhs_carriers(&shared.reference, state, at, Sides::Group(&group))
                },
            )?;
            let mut corrected_y = vec![0.0; shared.width];
            shared.pack_states(&corrected, &mut corrected_y);
            if corrected_y != y {
                let band = KINK_BAND * time.abs().max(1.0);
                let lo = self.observed_times.partition_point(|&t| t < time - band);
                if self
                    .observed_times
                    .get(lo)
                    .is_some_and(|&t| t <= time + band)
                {
                    return Err(MantraError::Unsupported(format!(
                        "a record at t = {} lies on a breakpoint at t = {time} that a parameter \
lag moves: the state's derivative of order {} jumps there, so the record has no derivative of that \
order in the lag. Its value is computed on the value pass; {} pass refuses it within a band of \
{KINK_BAND} relative to max(1, |t|) (issue #22)",
                        self.observed_times[lo],
                        lowest + 1,
                        C::PASS
                    )));
                }
                y.copy_from_slice(&corrected_y);
                changed = true;
            }
        }
        if stop.records.is_empty() {
            return Ok(changed);
        }
        *self.compartments = shared.unpack_states(y);
        let mut infusion = shared.infusion.borrow().clone();
        let before_rates = infusion.clone();
        let table = self.model.kernel.route_table();
        for &r in &stop.records {
            let record = &self.events[r];
            self.apply_record(record, &mut infusion, &table)?;
            self.jumps
                .after_record(record.source_row, self.compartments.as_slice());
            if !is_observation_like(&record.event) {
                continue;
            }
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
            C::push(
                self.predictions,
                self.probes.as_deref_mut(),
                self.subject,
                record,
                self.compartments.as_slice(),
                &infusion,
                self.model,
                &record_fixed,
                self.random,
            )?;
        }
        let mut after = vec![0.0; shared.width];
        shared.pack_states(self.compartments.as_slice(), &mut after);
        if after != y {
            changed = true;
            y.copy_from_slice(&after);
        }
        if infusion != before_rates {
            changed = true;
            *shared.infusion.borrow_mut() = infusion;
        }
        Ok(changed)
    }

    /// A record's action on the state: the first-order driver's `apply_ode_boundary_effect`, over
    /// this carrier.
    fn apply_record(
        &mut self,
        record: &'s mantra_data::EventRecord,
        infusion: &mut [f64],
        table: &mantra_model::RouteTable,
    ) -> Result<()> {
        let ode = self.ode;
        let dimension = self.dimension;
        match record.event {
            EventKind::StateStart { .. } => Ok(()),
            EventKind::Dose { .. } => {
                let compartments = &*self.compartments;
                let resolved = crate::dose_events::resolve_now_or_later_in(
                    crate::dose_events::DoseSite::subject(self.scheduler),
                    record,
                    &mut || crate::dose_events::amounts_by_name(&ode.compartments, compartments),
                    table,
                )?;
                let action = match resolved {
                    crate::dose_events::Resolved::Now(action) => action,
                    crate::dose_events::Resolved::Later { .. }
                    | crate::dose_events::Resolved::Infusion { .. } => {
                        return Err(refuse(
                            "a dose deferred to a later time is not offered for a model with \
delayed states"
                                .into(),
                        ))
                    }
                };
                match action_dose_effect(ode, action)? {
                    OdeDoseEffect::Jump { index, amount } => {
                        self.compartments[index] = self.compartments[index].add(&amount);
                        Ok(())
                    }
                    OdeDoseEffect::Transit { .. }
                    | OdeDoseEffect::InflowStart { .. }
                    | OdeDoseEffect::InflowStop { .. } => Err(refuse(
                        "a nominal dose of a model with delayed states resolves to a bolus or an \
extravascular dose into a compartment"
                            .into(),
                    )),
                }
            }
            EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!(
                    "unified doses, series events, and occasion switches are lowered before \
execution"
                )
            }
            EventKind::Reset {
                ref compartments,
                ref assignment,
                steady_state: _,
            } => {
                let zero = C::zero(&self.shared.layout);
                for index in crate::initial_state::reset_indices(
                    self.model,
                    compartments,
                    assignment.as_deref(),
                )? {
                    self.compartments[index] = self
                        .initial
                        .at_reset(record.time, assignment.as_deref())
                        .get(index)
                        .and_then(Option::as_ref)
                        .cloned()
                        .unwrap_or_else(|| zero.clone());
                }
                Ok(())
            }
            EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. } => {
                match static_dose_effect(ode, &record.event)?.expect("a dose record has an effect")
                {
                    OdeDoseEffect::Jump { index, amount } => {
                        self.compartments[index] =
                            self.compartments[index].add(&C::constant(amount, dimension));
                    }
                    OdeDoseEffect::Transit { .. } => {
                        return Err(refuse(
                            "transit dosing is not carried for a model with delayed states".into(),
                        ))
                    }
                    OdeDoseEffect::InflowStart { index, rate } => {
                        start_inflow(infusion, index, rate);
                    }
                    OdeDoseEffect::InflowStop { index, rate } => {
                        stop_inflow(infusion, index, rate)?;
                    }
                }
                Ok(())
            }
            EventKind::Observation { .. }
            | EventKind::CensoredObservation { .. }
            | EventKind::AggregateObservation { .. }
            | EventKind::MissingObservation
            | EventKind::ExcludedObservation { .. }
            | EventKind::AnalysisProbe { .. } => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
