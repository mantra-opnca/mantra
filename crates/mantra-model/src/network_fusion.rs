//! A network call evaluated in one step inside a `generic_ode` tape (issue #103).
//!
//! A network is lowered to scalar definitions before compilation (`networks::lower_networks`), so
//! every carrier evaluates it exactly with no network-specific code. On the carrier the network
//! forward gradient runs on, a [`HigherOrderDual`] under [`crate::GradingPolicy::ThetaLinear`]
//! over `p` theta-typed coordinates (the weights among them) and `q` random effects, each of those
//! scalar operations carries `O(p)` entries, and a call has `O(p)` operations: `O(p^2)` per
//! right-hand-side evaluation. This module evaluates such a call from its input coordinates in
//! `O(p)` instead, by the chain rule through the network:
//!
//! - every retained slot of a theta-linear carrier has at most one theta-typed index, so a carrier
//!   is its eta-jet `b` (order 3, `q`-dimensional) plus, per theta-typed coordinate `t`, the eta-jet
//!   `tau_t` (order 2) of its derivative along `t`;
//! - the outputs' eta-jets are the network evaluated on the inputs' eta-jets;
//! - each output's `tau_t` is `sum_i (dy/dx_i) tau_t(x_i) + sum_s (dy/dW_s) tau_t(W_s)`, the first
//!   through the network's Jacobian in its inputs and the second through its weights, both read
//!   as order-2 eta-jets from one forward-over-reverse sweep per output
//!   ([`networks::output_and_input_derivatives`]); a weight's `tau_t` is the constant its seed
//!   puts on its own coordinate.
//!
//! The ops a fused call does not run are fixed when the plan is compiled ([`TapeNetworkCall`]);
//! which calls fuse is decided once per solve from the weights' carriers ([`NetworkFusion`]).
//! Every other carrier, and a call whose weights are not plain seeded coordinates, runs the tape's
//! ops as before.

use std::collections::{BTreeMap, BTreeSet};

use mantra_types::{MantraError, Result, SemanticId};

use crate::fixed_jet::RecordedSecondOrderTapeJet;
use crate::higher_order_dual::RecordedHigherOrderTapeJet;
use crate::lanes::recorded::Recorded;
use crate::lanes::LaneScalar;
use crate::networks::{self, NetworkDeclaration, SweepWeight, WeightSlot};
use crate::{DualNumber, Grading, HigherOrderDual, SecondOrderDual, TapeOp};

/// Where one weight slot of a fused call is read from.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TapeWeight {
    /// A free parameter: its `Fixed` leaf.
    Leaf(SemanticId, usize),
    /// A frozen weight.
    Constant(f64),
}

/// One distinct network call lowered into a `generic_ode` tape: where its input coordinates and
/// outputs are held, where its weights are read, the op at which a fused evaluation writes every
/// output, and the ops it then does not run.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TapeNetworkCall {
    pub(crate) network: NetworkDeclaration,
    pub(crate) coordinates: Vec<usize>,
    /// Per declared output, its slot where the tape reads it.
    pub(crate) outputs: Vec<Option<usize>>,
    pub(crate) weights: Vec<TapeWeight>,
    /// The first output slot: every coordinate is computed before it.
    pub(crate) trigger: usize,
    /// The call's own ops, which nothing but the call reads: its units, its weight reads and its
    /// outputs.
    pub(crate) skipped: Vec<usize>,
}

/// The slots `op` reads.
pub(crate) fn operands(op: &TapeOp) -> Vec<usize> {
    match op {
        TapeOp::Constant(_) | TapeOp::Fixed(..) | TapeOp::RandomEffect(..) | TapeOp::State(..) => {
            Vec::new()
        }
        TapeOp::Add(args) | TapeOp::Multiply(args) => args.clone(),
        TapeOp::LinearAlgebra { matrix, vector, .. } => {
            matrix.iter().chain(vector).copied().collect()
        }
        TapeOp::Subtract(a, b)
        | TapeOp::Divide(a, b)
        | TapeOp::Pow(a, b)
        | TapeOp::Min(a, b)
        | TapeOp::Max(a, b)
        | TapeOp::BoxCox(a, b) => vec![*a, *b],
        TapeOp::Exp(a)
        | TapeOp::Log(a)
        | TapeOp::Sin(a)
        | TapeOp::Cos(a)
        | TapeOp::Tan(a)
        | TapeOp::Asin(a)
        | TapeOp::Acos(a)
        | TapeOp::Atan(a)
        | TapeOp::Sinh(a)
        | TapeOp::Cosh(a)
        | TapeOp::Tanh(a)
        | TapeOp::Asinh(a)
        | TapeOp::Acosh(a)
        | TapeOp::Atanh(a)
        | TapeOp::Logit(a)
        | TapeOp::Expit(a)
        | TapeOp::Lgamma(a)
        | TapeOp::Digamma(a)
        | TapeOp::Special(a, _)
        | TapeOp::Sqrt(a)
        | TapeOp::Abs(a)
        | TapeOp::Negate(a)
        | TapeOp::Softplus(a)
        | TapeOp::Log1pExp(a)
        | TapeOp::Relu(a) => vec![*a],
        TapeOp::Select {
            lhs,
            rhs,
            then_value_slot,
            otherwise_value_slot,
            ..
        } => vec![*lhs, *rhs, *then_value_slot, *otherwise_value_slot],
    }
}

/// The calls of `compiled` lowered into the tape `ops` whose definitions sit at
/// `individual_slots`, each where it can be fused. A call is left out (and runs as its ops) where
/// none of its outputs is in the tape, where a weight is not read through a `Fixed` leaf of its
/// own, or where one of its ops is a `select` or lies in a `select`'s branch.
pub(crate) fn tape_calls(
    ops: &[TapeOp],
    select_branch_starts: &BTreeMap<usize, usize>,
    individual_slots: &BTreeMap<SemanticId, usize>,
    declarations: &[NetworkDeclaration],
    compiled: &[networks::CompiledNetwork],
) -> Vec<TapeNetworkCall> {
    // Every op inside a `select` branch, which runs only when its branch is taken.
    let mut in_branch = vec![false; ops.len()];
    for &select in select_branch_starts.values() {
        if let TapeOp::Select {
            then_range,
            otherwise_range,
            ..
        } = &ops[select]
        {
            for slot in then_range.clone().chain(otherwise_range.clone()) {
                in_branch[slot] = true;
            }
        }
    }
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); ops.len()];
    for (slot, op) in ops.iter().enumerate() {
        for operand in operands(op) {
            readers[operand].push(slot);
        }
    }
    let mut calls = Vec::new();
    for (network, compiled) in declarations.iter().zip(compiled) {
        for call in &compiled.calls {
            if let Some(found) =
                tape_call(ops, &in_branch, &readers, individual_slots, network, call)
            {
                calls.push(found);
            }
        }
    }
    calls
}

fn tape_call(
    ops: &[TapeOp],
    in_branch: &[bool],
    readers: &[Vec<usize>],
    individual_slots: &BTreeMap<SemanticId, usize>,
    network: &NetworkDeclaration,
    call: &networks::CompiledNetworkCall,
) -> Option<TapeNetworkCall> {
    let outputs: Vec<Option<usize>> = call
        .outputs
        .iter()
        .map(|id| individual_slots.get(id).copied())
        .collect();
    let lowered: Vec<usize> = outputs.iter().flatten().copied().collect();
    let trigger = *lowered.iter().min()?;
    let coordinates: Vec<usize> = call
        .coordinates
        .iter()
        .map(|id| individual_slots.get(id).copied())
        .collect::<Option<_>>()?;
    let stops: BTreeSet<usize> = coordinates.iter().copied().collect();
    // The ops between the coordinates and the outputs.
    let mut region = BTreeSet::new();
    let mut pending = lowered.clone();
    while let Some(slot) = pending.pop() {
        if stops.contains(&slot) || !region.insert(slot) {
            continue;
        }
        pending.extend(operands(&ops[slot]));
    }
    if region
        .iter()
        .any(|&slot| in_branch[slot] || matches!(ops[slot], TapeOp::Select { .. }))
    {
        return None;
    }
    // A region op another part of the tape reads must still run, and so must what it reads.
    let outputs_set: BTreeSet<usize> = lowered.iter().copied().collect();
    let mut kept = BTreeSet::new();
    let mut pending: Vec<usize> = region
        .iter()
        .copied()
        .filter(|slot| {
            !outputs_set.contains(slot)
                && readers[*slot].iter().any(|reader| !region.contains(reader))
        })
        .collect();
    while let Some(slot) = pending.pop() {
        if !region.contains(&slot) || !kept.insert(slot) {
            continue;
        }
        pending.extend(operands(&ops[slot]));
    }
    // Each weight is read from its own leaf: the `Fixed` op of its id in the region.
    let leaf_of: BTreeMap<&SemanticId, usize> = region
        .iter()
        .filter_map(|&slot| match &ops[slot] {
            TapeOp::Fixed(id, index) => Some((id, *index)),
            _ => None,
        })
        .collect();
    let mut weights = Vec::new();
    for layer in &network.layers {
        for slot in layer.weights.iter().chain(&layer.bias) {
            weights.push(match slot {
                WeightSlot::Parameter(id) => TapeWeight::Leaf(id.clone(), *leaf_of.get(id)?),
                WeightSlot::Constant(value) => TapeWeight::Constant(*value),
            });
        }
    }
    let skipped = region
        .iter()
        .copied()
        .filter(|slot| !kept.contains(slot) || outputs_set.contains(slot))
        .collect();
    Some(TapeNetworkCall {
        network: network.clone(),
        coordinates,
        outputs,
        weights,
        trigger,
        skipped,
    })
}

/// A weight as a fused call reads it: its value, and the theta-typed coordinates its carrier
/// moves along with the derivative along each.
#[derive(Debug, Clone)]
struct FusedWeight {
    value: f64,
    tangents: Vec<(usize, f64)>,
}

/// What one solve has decided about its tape's network calls: which fuse, with their weights.
/// Built on the first right-hand side it is handed, from the weights' carriers, which do not
/// change within a solve.
#[derive(Debug, Default)]
pub struct NetworkFusion {
    prepared: Option<Prepared>,
}

#[derive(Debug)]
struct Prepared {
    /// Per tape call, its weights where it fuses.
    calls: Vec<Option<Vec<FusedWeight>>>,
    /// Per op, `1 + ` the fused call that does not run it, or 0.
    op_call: Vec<u32>,
    theta: usize,
}

impl NetworkFusion {
    pub fn new() -> Self {
        Self::default()
    }

    /// Decides, once, which of `calls` fuse on these weights: a weight carrier that is a
    /// theta-linear third-order jet depending on theta-typed coordinates only (a seeded fixed
    /// effect). Anything else leaves the call to its ops.
    pub(crate) fn prepare<'w>(
        &mut self,
        calls: &[TapeNetworkCall],
        op_count: usize,
        fixed: impl Fn(&SemanticId, usize) -> Option<&'w HigherOrderDual>,
    ) {
        if self.prepared.is_some() {
            return;
        }
        self.prepared = Some({
            let mut theta = None;
            let mut prepared_calls = Vec::with_capacity(calls.len());
            for call in calls {
                let mut weights = Vec::with_capacity(call.weights.len());
                let mut fuses = true;
                for weight in &call.weights {
                    match weight {
                        TapeWeight::Constant(value) => weights.push(FusedWeight {
                            value: *value,
                            tangents: Vec::new(),
                        }),
                        TapeWeight::Leaf(id, index) => {
                            let Some(carrier) = fixed(id, *index) else {
                                fuses = false;
                                break;
                            };
                            match seeded_weight(carrier) {
                                Some((t, weight)) if theta.is_none_or(|known| known == t) => {
                                    theta = Some(t);
                                    weights.push(weight);
                                }
                                _ => {
                                    fuses = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                prepared_calls.push(fuses.then_some(weights));
            }
            // A call fuses only where its weights put it on a theta-linear carrier.
            if theta.is_none() {
                prepared_calls.iter_mut().for_each(|call| *call = None);
            }
            let mut op_call = vec![0u32; op_count];
            for (index, (call, weights)) in calls.iter().zip(&prepared_calls).enumerate() {
                if weights.is_some() {
                    for &slot in &call.skipped {
                        op_call[slot] = index as u32 + 1;
                    }
                }
            }
            Prepared {
                calls: prepared_calls,
                op_call,
                theta: theta.unwrap_or(0),
            }
        });
    }
}

/// A weight carrier's value and theta-typed tangents, with the carrier's theta count, where it
/// is a theta-linear third-order jet with no eta-typed derivative at any order; `None` otherwise.
fn seeded_weight(carrier: &HigherOrderDual) -> Option<(usize, FusedWeight)> {
    let theta = carrier.d2.theta();
    if theta == 0 || carrier.max_order != 3 {
        return None;
    }
    let eta_free = carrier.d1[theta..].iter().all(|v| *v == 0.0)
        && carrier.d2.as_flat_slice().iter().all(|v| *v == 0.0)
        && carrier.d3.as_packed_slice().iter().all(|v| *v == 0.0);
    if !eta_free {
        return None;
    }
    let tangents = carrier.d1[..theta]
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != 0.0)
        .map(|(t, v)| (t, *v))
        .collect();
    Some((
        theta,
        FusedWeight {
            value: carrier.value,
            tangents,
        },
    ))
}

impl NetworkFusion {
    /// The step [`crate::ExecutableModelPlan::ode_tape_forward_fused`] takes before op `slot`:
    /// at a fused call's trigger, writes every output it reads; `true` for every op the call does
    /// not run, which the walk then skips.
    pub(crate) fn step<T: DualNumber>(
        &self,
        calls: &[TapeNetworkCall],
        slot: usize,
        scratch: &mut [T],
    ) -> Result<bool> {
        let Some(prepared) = &self.prepared else {
            return Ok(false);
        };
        let call = prepared.op_call[slot];
        if call == 0 {
            return Ok(false);
        }
        let index = call as usize - 1;
        let tape_call = &calls[index];
        if slot == tape_call.trigger {
            let weights = prepared.calls[index]
                .as_ref()
                .expect("a call is skipped only where it fuses");
            let coordinates: Vec<&HigherOrderDual> = tape_call
                .coordinates
                .iter()
                .map(|&c| scratch[c].as_higher_order())
                .collect::<Option<_>>()
                .ok_or_else(|| {
                    MantraError::Numerical(
                        "a fused network call's inputs are not on the weights' carrier".into(),
                    )
                })?;
            let outputs = fused_outputs(&tape_call.network, &coordinates, weights, prepared.theta)?;
            for (output, value) in tape_call.outputs.iter().zip(outputs) {
                if let Some(at) = output {
                    let target = scratch[*at].as_higher_order_mut().ok_or_else(|| {
                        MantraError::Numerical(
                            "a fused network call's outputs are not on the weights' carrier".into(),
                        )
                    })?;
                    *target = value;
                }
            }
        }
        Ok(true)
    }
}

/// The eta-jet of `x` (order 3) over the eta-typed coordinates past `theta`.
fn eta_jet<S: LaneScalar>(x: &HigherOrderDual<S>, theta: usize) -> HigherOrderDual<S> {
    let n = x.dimension();
    let q = n - theta;
    let mut jet = HigherOrderDual::dimension_zeros_graded(q, 3, Grading::dense(), Grading::dense());
    jet.value = x.value;
    for a in 0..q {
        jet.d1[a] = x.d1[theta + a];
        for b in a..q {
            jet.d2.set_symmetric(a, b, x.d2.get(theta + a, theta + b));
            for c in b..q {
                jet.d3[[a, b, c]] = x.d3[[theta + a, theta + b, theta + c]];
            }
        }
    }
    jet
}

/// `x`'s eta-jet truncated to order 2.
fn eta_jet2(x: &HigherOrderDual, theta: usize) -> SecondOrderDual {
    let q = x.dimension() - theta;
    let mut jet = SecondOrderDual::constant(x.value, q);
    for a in 0..q {
        jet.gradient[a] = x.d1[theta + a];
        for b in 0..q {
            jet.hessian[a][b] = x.d2.get(theta + a, theta + b);
        }
    }
    jet
}

/// An order-2 eta-jet as the assembly of a fused call's outputs reads it: the walk's
/// [`SecondOrderDual`], or the recording's numbers (issue #425).
pub(crate) trait EtaJet2<S> {
    fn value(&self) -> S;
    fn gradient(&self, a: usize) -> S;
    fn hessian(&self, a: usize, b: usize) -> S;
}

impl EtaJet2<f64> for SecondOrderDual {
    fn value(&self) -> f64 {
        self.value
    }

    fn gradient(&self, a: usize) -> f64 {
        self.gradient[a]
    }

    fn hessian(&self, a: usize, b: usize) -> f64 {
        self.hessian[a][b]
    }
}

/// Refuses `coordinates` that are not theta-linear jets over `theta` theta-typed coordinates of
/// one width, which it returns.
fn fused_width<S: LaneScalar>(
    network: &NetworkDeclaration,
    coordinates: &[&HigherOrderDual<S>],
    theta: usize,
) -> Result<usize> {
    let n = coordinates
        .first()
        .map(|x| x.dimension())
        .ok_or_else(|| MantraError::Validation("a network call with no inputs".into()))?;
    if coordinates
        .iter()
        .any(|x| x.dimension() != n || x.d2.theta() != theta)
    {
        return Err(MantraError::Numerical(format!(
            "network `{}`: a fused call's inputs are not third-order jets of its weights' shape",
            network.id.0
        )));
    }
    Ok(n)
}

/// The outputs of `network` at `coordinates` (theta-linear third-order jets over `theta`
/// theta-typed coordinates and the random effects), each a theta-linear jet of the same shape:
/// see the module documentation.
fn fused_outputs(
    network: &NetworkDeclaration,
    coordinates: &[&HigherOrderDual],
    weights: &[FusedWeight],
    theta: usize,
) -> Result<Vec<HigherOrderDual>> {
    fused_width(network, coordinates, theta)?;
    let value_of = |slot: usize| weights[slot].value;
    let base3: Vec<HigherOrderDual> = coordinates.iter().map(|x| eta_jet(x, theta)).collect();
    let outputs3 = networks::network_outputs(network, value_of, &base3)?;
    let base2: Vec<SecondOrderDual> = coordinates.iter().map(|x| eta_jet2(x, theta)).collect();
    let (_, by_weight, by_input) =
        networks::output_and_input_derivatives(network, value_of, &base2)?;
    Ok(outputs3
        .into_iter()
        .enumerate()
        .map(|(k, base)| {
            let moved = weights
                .iter()
                .zip(&by_weight[k])
                .flat_map(|(weight, g)| weight.tangents.iter().map(move |&(t, c)| (t, c, g)));
            fused_output(coordinates, &base, &by_input[k], moved, theta)
        })
        .collect())
}

/// One output of a fused call from its eta-jet `base`, its derivative `by_input` with respect to
/// each input coordinate, and, for each theta-typed coordinate `t` a weight moves along in the
/// weights' order, `(t, the weight's derivative along t, the output's derivative with respect to
/// the weight)`. One source for the walk and for its recording (issue #425).
fn fused_output<'g, S: LaneScalar, J: EtaJet2<S> + 'g>(
    coordinates: &[&HigherOrderDual<S>],
    base: &HigherOrderDual<S>,
    by_input: &[J],
    by_weight: impl Iterator<Item = (usize, S, &'g J)>,
    theta: usize,
) -> HigherOrderDual<S> {
    let q = base.dimension();
    let zero = S::splat(0.0);
    let mut y = HigherOrderDual::dimension_zeros_shaped(
        theta + q,
        3,
        theta,
        Grading::gradient(theta),
        Grading::dense(),
    );
    y.value = base.value;
    for a in 0..q {
        y.d1[theta + a] = base.d1[a];
        for b in a..q {
            y.d2.set_symmetric(theta + a, theta + b, base.d2.get(a, b));
            for c in b..q {
                y.d3[[theta + a, theta + b, theta + c]] = base.d3[[a, b, c]];
            }
        }
    }
    // An input's derivative along theta-typed coordinate `t`, an order-2 eta-jet, written into
    // reused buffers.
    let mut u1 = vec![zero; q];
    let mut u2 = vec![zero; q * q];
    // `tau_t(y)` accumulated per theta-typed coordinate: value, gradient, hessian.
    let mut value = vec![zero; theta];
    let mut gradient = vec![zero; theta * q];
    let mut hessian = vec![zero; theta * q * q];
    for (x, jacobian) in coordinates.iter().zip(by_input) {
        let j0 = jacobian.value();
        for t in 0..theta {
            let u0 = x.d1[t];
            for a in 0..q {
                u1[a] = x.d2.get(t, theta + a);
                for b in a..q {
                    let v = x.d3[[t, theta + a, theta + b]];
                    u2[a * q + b] = v;
                    u2[b * q + a] = v;
                }
            }
            value[t] += j0 * u0;
            for a in 0..q {
                gradient[t * q + a] += j0 * u1[a] + jacobian.gradient(a) * u0;
                for b in 0..q {
                    hessian[(t * q + a) * q + b] += j0 * u2[a * q + b]
                        + jacobian.gradient(a) * u1[b]
                        + jacobian.gradient(b) * u1[a]
                        + jacobian.hessian(a, b) * u0;
                }
            }
        }
    }
    for (t, c, g) in by_weight {
        value[t] += g.value() * c;
        for a in 0..q {
            gradient[t * q + a] += g.gradient(a) * c;
            for b in 0..q {
                hessian[(t * q + a) * q + b] += g.hessian(a, b) * c;
            }
        }
    }
    for t in 0..theta {
        y.d1[t] = value[t];
        for a in 0..q {
            y.d2.set_symmetric(t, theta + a, gradient[t * q + a]);
            for b in a..q {
                y.d3[[t, theta + a, theta + b]] = hessian[(t * q + a) * q + b];
            }
        }
    }
    y
}

/// Which weights of a tape's fused calls move along which theta-typed coordinates: with the
/// tape's identity and its leaves' shapes, what the fused walk computes. Their values are data.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FusedPattern {
    /// The theta-typed coordinates of the weights' carriers.
    pub(crate) theta: usize,
    /// Per tape call, per weight slot, its coordinates; `None` for a call that is walked.
    pub(crate) calls: Vec<Option<Vec<Vec<u32>>>>,
}

impl NetworkFusion {
    /// What this solve fuses and the numbers its fused weights hold, once decided
    /// ([`Self::prepare`]): `None` where no call fuses. The numbers are, for each fused call in
    /// order, every weight slot's value and then every slot's derivatives along its coordinates.
    pub(crate) fn pattern(&self) -> Option<(FusedPattern, Vec<f64>)> {
        let prepared = self.prepared.as_ref()?;
        if prepared.calls.iter().all(Option::is_none) {
            return None;
        }
        let mut numbers = Vec::new();
        let calls = prepared
            .calls
            .iter()
            .map(|weights| {
                let weights = weights.as_ref()?;
                numbers.extend(weights.iter().map(|weight| weight.value));
                numbers.extend(
                    weights
                        .iter()
                        .flat_map(|weight| weight.tangents.iter().map(|&(_, c)| c)),
                );
                Some(
                    weights
                        .iter()
                        .map(|weight| weight.tangents.iter().map(|&(t, _)| t as u32).collect())
                        .collect(),
                )
            })
            .collect();
        Some((
            FusedPattern {
                theta: prepared.theta,
                calls,
            },
            numbers,
        ))
    }
}

/// A fused weight's value in a recording (issue #425).
#[derive(Clone, Copy)]
struct RecordedWeight(Recorded);

impl SweepWeight<RecordedHigherOrderTapeJet> for RecordedWeight {
    fn times(&self, x: &RecordedHigherOrderTapeJet) -> RecordedHigherOrderTapeJet {
        x.scaled(self.0)
    }

    fn lifted(&self, dimension: usize) -> RecordedHigherOrderTapeJet {
        RecordedHigherOrderTapeJet::lifted(self.0, dimension)
    }
}

impl<const N: usize> SweepWeight<RecordedSecondOrderTapeJet<N>> for RecordedWeight {
    fn times(&self, x: &RecordedSecondOrderTapeJet<N>) -> RecordedSecondOrderTapeJet<N> {
        x.scaled(self.0)
    }

    fn lifted(&self, _dimension: usize) -> RecordedSecondOrderTapeJet<N> {
        RecordedSecondOrderTapeJet::lifted(self.0)
    }
}

/// An order-2 eta-jet of a recording: the value, the gradient, then the hessian by rows.
#[derive(Debug, Clone)]
pub(crate) struct RecordedJet2 {
    pub(crate) q: usize,
    pub(crate) entries: Vec<Recorded>,
}

impl EtaJet2<Recorded> for RecordedJet2 {
    fn value(&self) -> Recorded {
        self.entries[0]
    }

    fn gradient(&self, a: usize) -> Recorded {
        self.entries[1 + a]
    }

    fn hessian(&self, a: usize, b: usize) -> Recorded {
        self.entries[1 + self.q + a * self.q + b]
    }
}

/// `[output][weight slot or input]`, each an order-2 eta-jet.
type RecordedJacobian = Vec<Vec<RecordedJet2>>;

/// The two sweeps of [`fused_outputs`] over recorded numbers: each output's third-order eta-jet
/// and its derivatives with respect to each weight and each input.
pub(crate) fn recorded_sweeps(
    network: &NetworkDeclaration,
    coordinates: &[&HigherOrderDual<Recorded>],
    weights: &[Recorded],
    theta: usize,
) -> Result<(
    Vec<HigherOrderDual<Recorded>>,
    RecordedJacobian,
    RecordedJacobian,
)> {
    let n = fused_width(network, coordinates, theta)?;
    let base3: Vec<_> = coordinates
        .iter()
        .map(|x| RecordedHigherOrderTapeJet(eta_jet(x, theta)))
        .collect();
    let outputs3 = networks::network_outputs(network, |s| RecordedWeight(weights[s]), &base3)?
        .into_iter()
        .map(|jet| jet.0)
        .collect();
    fn second<const N: usize>(
        network: &NetworkDeclaration,
        coordinates: &[&HigherOrderDual<Recorded>],
        weights: &[Recorded],
        theta: usize,
    ) -> Result<(RecordedJacobian, RecordedJacobian)> {
        let base2: Vec<_> = coordinates
            .iter()
            .map(|x| {
                RecordedSecondOrderTapeJet::<N>(crate::SecondOrderFixed {
                    value: x.value,
                    gradient: std::array::from_fn(|a| x.d1[theta + a]),
                    hessian: std::array::from_fn(|a| {
                        std::array::from_fn(|b| x.d2.get(theta + a, theta + b))
                    }),
                })
            })
            .collect();
        let (_, by_weight, by_input) = networks::output_and_input_derivatives(
            network,
            |s| RecordedWeight(weights[s]),
            &base2,
        )?;
        let [by_weight, by_input] = [by_weight, by_input].map(|by| {
            by.into_iter()
                .map(|jets| {
                    jets.into_iter()
                        .map(|jet| RecordedJet2 {
                            q: N,
                            entries: std::iter::once(jet.0.value)
                                .chain(jet.0.gradient)
                                .chain(jet.0.hessian.into_iter().flatten())
                                .collect(),
                        })
                        .collect()
                })
                .collect()
        });
        Ok((by_weight, by_input))
    }
    macro_rules! at_width {
        ($($n:literal)*) => {
            match n - theta {
                $($n => second::<$n>(network, coordinates, weights, theta),)*
                q => Err(MantraError::Numerical(format!(
                    "a fused call over {q} random effects exceeds the widest recorded carrier"
                ))),
            }
        };
    }
    let (by_weight, by_input) = at_width!(0 1 2 3 4 5 6 7 8 9 10 11 12)?;
    Ok((outputs3, by_weight, by_input))
}

/// [`fused_output`] over recorded numbers.
pub(crate) fn recorded_output<'g>(
    coordinates: &[&HigherOrderDual<Recorded>],
    base: &HigherOrderDual<Recorded>,
    by_input: &[RecordedJet2],
    by_weight: impl Iterator<Item = (usize, Recorded, &'g RecordedJet2)>,
    theta: usize,
) -> HigherOrderDual<Recorded> {
    fused_output(coordinates, base, by_input, by_weight, theta)
}

#[cfg(test)]
#[path = "../../support/varied_network.rs"]
mod varied_network;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{load_model_package, ExecutableModelPlan, GradingPolicy};
    use serde_json::Value;

    pub(crate) fn hybrid() -> Value {
        let path = format!(
            "{}/../../fixtures/neural_hybrid_ode.model.json",
            env!("CARGO_MANIFEST_DIR")
        );
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    pub(crate) fn varied() -> Value {
        varied_network::varied(hybrid())
    }

    pub(crate) fn shared() -> Value {
        varied_network::shared(hybrid())
    }

    pub(crate) fn plan_of(model: &Value) -> ExecutableModelPlan {
        load_model_package(&serde_json::to_vec(model).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    fn filled(n: usize, theta: usize, seed: f64) -> HigherOrderDual {
        let mut d = HigherOrderDual::dimension_zeros_shaped(
            n,
            3,
            theta,
            Grading::gradient(theta),
            Grading::dense(),
        );
        let mut counter = seed;
        let mut next = || {
            counter += 0.137;
            crate::math::sin(counter * 5.71)
        };
        d.value = 10.0 + 5.0 * next();
        for i in 0..n {
            d.d1[i] = next();
            for j in d.d2.first_column_from(i)..n {
                d.d2.set_symmetric(i, j, next());
            }
        }
        for &idx in crate::tensor::retained_indices_order3(n, Grading::gradient(theta)).iter() {
            d.d3[idx] = next();
        }
        d
    }

    /// The fused walk writes the scalar walk's outputs at every retained slot, to rounding.
    /// Fails under: a dropped input-Jacobian term (states read through the network), a dropped
    /// or misplaced weight term, the wrong order-2 product (a missing cross term), a skip or
    /// output transform the reverse sweep misses, or a frozen weight given a tangent.
    #[test]
    fn a_fused_call_is_the_scalar_walk_on_theta_linear_jets() {
        for model in [hybrid(), varied()] {
            let plan = plan_of(&model);
            let (fixed_ids, random_ids, state_ids) = plan.ode_tape_leaf_ids().unwrap();
            let (fixed_ids, random_ids, state_ids) =
                (fixed_ids.to_vec(), random_ids.to_vec(), state_ids.to_vec());
            let p = plan.fixed_parameter_ids.len();
            let q = plan.eta_dimension();
            let n = p + q;
            let calls = match &plan.kernel {
                crate::CompiledComponent::GenericOde(kernel) => kernel.tape.network_calls.len(),
                _ => unreachable!(),
            };
            assert!(calls >= 1, "the tape has its network call");
            crate::with_theta_linear_literals(&[(n, p)], || {
                let fixed: BTreeMap<SemanticId, HigherOrderDual> = fixed_ids
                    .iter()
                    .map(|id| {
                        let dual = match plan.fixed_parameter_ids.iter().position(|f| f == id) {
                            Some(i) => HigherOrderDual::seeded_coordinate_through_order(
                                0.4 * crate::math::cos((i as f64) * 0.9),
                                n,
                                3,
                                p,
                                GradingPolicy::ThetaLinear,
                                i,
                                [1.0, 0.0, 0.0, 0.0],
                                None,
                            ),
                            None => <HigherOrderDual as DualNumber>::constant(55.0, n),
                        };
                        (id.clone(), dual)
                    })
                    .collect();
                let random: BTreeMap<SemanticId, HigherOrderDual> = random_ids
                    .iter()
                    .enumerate()
                    .map(|(j, id)| (id.clone(), filled(n, p, 3.0 + j as f64)))
                    .collect();
                let state: BTreeMap<SemanticId, HigherOrderDual> = state_ids
                    .iter()
                    .enumerate()
                    .map(|(j, id)| (id.clone(), filled(n, p, 7.0 + j as f64)))
                    .collect();
                let mut walked = Vec::new();
                plan.ode_tape_forward(&fixed, &random, &state, &mut walked)
                    .unwrap();
                let mut fused = Vec::new();
                let mut fusion = NetworkFusion::new();
                plan.ode_tape_forward_fused(&fixed, &random, &state, &mut fused, &mut fusion)
                    .unwrap();
                assert!(
                    fusion
                        .prepared
                        .as_ref()
                        .unwrap()
                        .calls
                        .iter()
                        .all(Option::is_some),
                    "every call fused"
                );
                for (index, &slot) in plan.ode_tape_output_slots().unwrap().iter().enumerate() {
                    let (want, got) = (&walked[slot], &fused[slot]);
                    let scale = want.d1.iter().fold(want.value.abs(), |m, v| m.max(v.abs()));
                    let close = |a: f64, b: f64, what: &str| {
                        assert!(
                            (a - b).abs() <= 1e-12 * scale.max(1.0),
                            "compartment {index} {what}: fused {b} vs walked {a}"
                        );
                    };
                    close(want.value, got.value, "value");
                    for i in 0..n {
                        close(want.d1[i], got.d1[i], &format!("d1[{i}]"));
                        for j in want.d2.first_column_from(i)..n {
                            close(
                                want.d2.get(i, j),
                                got.d2.get(i, j),
                                &format!("d2[{i}][{j}]"),
                            );
                        }
                    }
                    for &idx in
                        crate::tensor::retained_indices_order3(n, Grading::gradient(p)).iter()
                    {
                        close(want.d3[idx], got.d3[idx], &format!("d3{idx:?}"));
                    }
                }
            });
        }
    }
}
