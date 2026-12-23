//! One reverse sweep of a `generic_ode` tape: the product of its transposed Jacobian with a
//! cotangent of the derivatives, for every leaf at once.
//!
//! The checkpointed adjoint integrates `(df/dtheta)^T v` along its backward solve. Probed forward,
//! one unit tangent per parameter, each product carries every parameter through every operation; the
//! sweep costs a few value walks whatever the parameters' number, which is what a neural ODE needs.
//!
//! An operation's partial derivatives come from the walk's own rule for it ([`execute_tape_op`] on
//! unit tangents of its operands). Only the operations a network is made of are written out here,
//! and a test holds the two to each other.

use super::*;

/// A number with no derivative and nothing on the heap: [`ForwardValue`]'s value bits.
type Plain = FirstOrderFixed<0>;

/// The buffers of a sweep, reused from call to call.
#[derive(Debug, Default)]
pub struct TapeSweep {
    leaves: [Vec<Plain>; 3],
    values: Vec<Plain>,
    slots: Vec<f64>,
    fixed: Vec<f64>,
    random: Vec<f64>,
    state: Vec<f64>,
}

impl TapeSweep {
    /// The product at the fixed leaves, in [`ExecutableModelPlan::ode_tape_leaf_ids`]'s order.
    pub fn fixed(&self) -> &[f64] {
        &self.fixed
    }

    /// The product at the random-effect leaves, in the same order.
    pub fn random(&self) -> &[f64] {
        &self.random
    }

    /// The product at the state leaves, in the same order.
    pub fn state(&self) -> &[f64] {
        &self.state
    }
}

/// `op` reading its operands from slots `0..`, with the slots it reads now.
pub(crate) fn on_own_slots(op: &TapeOp) -> (TapeOp, Vec<usize>) {
    use TapeOp::*;
    let mut read = Vec::new();
    let mut take = |slot: &usize| {
        read.push(*slot);
        read.len() - 1
    };
    let moved = match op {
        Constant(value) => Constant(*value),
        Fixed(id, index) => Fixed(id.clone(), *index),
        RandomEffect(id, index) => RandomEffect(id.clone(), *index),
        State(id, index) => State(id.clone(), *index),
        Add(args) => Add(args.iter().map(&mut take).collect()),
        Multiply(args) => Multiply(args.iter().map(&mut take).collect()),
        Subtract(a, b) => Subtract(take(a), take(b)),
        Divide(a, b) => Divide(take(a), take(b)),
        Pow(a, b) => Pow(take(a), take(b)),
        Min(a, b) => Min(take(a), take(b)),
        Max(a, b) => Max(take(a), take(b)),
        BoxCox(a, b) => BoxCox(take(a), take(b)),
        Exp(a) => Exp(take(a)),
        Log(a) => Log(take(a)),
        Sin(a) => Sin(take(a)),
        Cos(a) => Cos(take(a)),
        Tan(a) => Tan(take(a)),
        Asin(a) => Asin(take(a)),
        Acos(a) => Acos(take(a)),
        Atan(a) => Atan(take(a)),
        Sinh(a) => Sinh(take(a)),
        Cosh(a) => Cosh(take(a)),
        Tanh(a) => Tanh(take(a)),
        Asinh(a) => Asinh(take(a)),
        Acosh(a) => Acosh(take(a)),
        Atanh(a) => Atanh(take(a)),
        Logit(a) => Logit(take(a)),
        Expit(a) => Expit(take(a)),
        Lgamma(a) => Lgamma(take(a)),
        Digamma(a) => Digamma(take(a)),
        Special(a, function) => Special(take(a), *function),
        Sqrt(a) => Sqrt(take(a)),
        Abs(a) => Abs(take(a)),
        Negate(a) => Negate(take(a)),
        Softplus(a) => Softplus(take(a)),
        Log1pExp(a) => Log1pExp(take(a)),
        Relu(a) => Relu(take(a)),
        LinearAlgebra {
            shape,
            matrix,
            vector,
        } => LinearAlgebra {
            shape: *shape,
            matrix: matrix.iter().map(&mut take).collect(),
            vector: vector.iter().map(&mut take).collect(),
        },
        Select { .. } => unreachable!("the sweep follows a select's taken arm itself"),
    };
    (moved, read)
}

/// Adds `cotangent` times `op`'s partials to its operands' slots, by the walk's own rule.
fn pull_back_by_probe(
    op: &TapeOp,
    values: &[Plain],
    cotangent: f64,
    slots: &mut [f64],
) -> Result<()> {
    let (moved, read) = on_own_slots(op);
    let width = read.len();
    let operands: Vec<ForwardValue> = read
        .iter()
        .enumerate()
        .map(|(i, &slot)| {
            let mut operand = ForwardValue::constant(values[slot].value, width);
            operand.derivatives[i] = 1.0;
            operand
        })
        .collect();
    let none: &[ForwardValue] = &[];
    let leaves = TapeLeaves::Slices {
        fixed: none,
        random: none,
        state: none,
    };
    let out = execute_tape_op(
        &moved,
        &operands,
        width,
        leaves,
        ForwardValue::constant(0.0, 0),
    )?;
    for (&slot, partial) in read.iter().zip(&out.derivatives) {
        slots[slot] += cotangent * partial;
    }
    Ok(())
}

/// The same for the operations written out; `false` for any other.
fn pull_back_written(
    op: &TapeOp,
    value: f64,
    values: &[Plain],
    cotangent: f64,
    slots: &mut [f64],
) -> bool {
    match op {
        TapeOp::Add(args) => args.iter().for_each(|&a| slots[a] += cotangent),
        TapeOp::Subtract(a, b) => {
            slots[*a] += cotangent;
            slots[*b] -= cotangent;
        }
        TapeOp::Multiply(args) => {
            for (i, &a) in args.iter().enumerate() {
                let others = args.iter().enumerate().filter(|(j, _)| *j != i);
                slots[a] += others.fold(cotangent, |acc, (_, &b)| acc * values[b].value);
            }
        }
        TapeOp::Divide(a, b) => {
            let share = cotangent / values[*b].value;
            slots[*a] += share;
            slots[*b] -= share * value;
        }
        TapeOp::Negate(a) => slots[*a] -= cotangent,
        TapeOp::Exp(a) => slots[*a] += cotangent * value,
        TapeOp::Tanh(a) => slots[*a] += cotangent * (1.0 - value * value),
        TapeOp::Softplus(a) => {
            slots[*a] += cotangent / (1.0 + mantra_types::math::exp(-values[*a].value))
        }
        _ => return false,
    }
    true
}

impl ExecutableModelPlan {
    /// `sum_i cotangent[i] d(y'_i)/d(leaf)` for every leaf of a `generic_ode` component's tape, by
    /// one value walk and one reverse sweep, into `sweep`. The leaves are values in
    /// [`Self::ode_tape_leaf_ids`]'s order, each with no derivative. A `select` is followed along the
    /// arm it takes. An algebraic component is refused, as every slice walk refuses it.
    pub fn ode_tape_transpose(
        &self,
        fixed: &[ForwardValue],
        random: &[ForwardValue],
        state: &[ForwardValue],
        cotangent: &[f64],
        sweep: &mut TapeSweep,
    ) -> Result<()> {
        let TapeSweep { leaves, values, .. } = sweep;
        for (buffer, given) in leaves.iter_mut().zip([fixed, random, state]) {
            buffer.clear();
            buffer.extend(given.iter().map(|leaf| Plain::constant(leaf.value, 0)));
        }
        let [fixed, random, state] = leaves;
        self.ode_tape_forward_indexed_at(fixed, random, state, 0, values)?;
        let CompiledComponent::GenericOde(kernel) = &self.kernel else {
            unreachable!("the slice walk refused any other component")
        };
        let tape = &kernel.tape;
        let TapeSweep {
            values,
            slots,
            fixed: at_fixed,
            random: at_random,
            state: at_state,
            ..
        } = sweep;
        for (buffer, length) in [
            (&mut *slots, tape.ops.len()),
            (&mut *at_fixed, tape.fixed_leaves.len()),
            (&mut *at_random, tape.random_leaves.len()),
            (&mut *at_state, tape.state_leaves.len()),
        ] {
            buffer.clear();
            buffer.resize(length, 0.0);
        }
        for (&slot, v) in tape.output_slot.iter().zip(cotangent) {
            slots[slot] += v;
        }
        for (slot, op) in tape.ops.iter().enumerate().rev() {
            let cotangent = slots[slot];
            // Also every operation of an arm not taken, whose value is stale.
            if cotangent == 0.0 {
                continue;
            }
            match op {
                TapeOp::Constant(_) => {}
                TapeOp::Fixed(_, index) => at_fixed[*index] += cotangent,
                TapeOp::RandomEffect(_, index) => at_random[*index] += cotangent,
                TapeOp::State(_, index) => at_state[*index] += cotangent,
                TapeOp::Select {
                    lhs,
                    rhs,
                    cmp,
                    then_value_slot,
                    otherwise_value_slot,
                    ..
                } => {
                    let holds = Plain::comparison_holds(*cmp, &values[*lhs], &values[*rhs]);
                    slots[if holds {
                        *then_value_slot
                    } else {
                        *otherwise_value_slot
                    }] += cotangent;
                }
                op => {
                    if !pull_back_written(op, values[slot].value, values, cotangent, slots) {
                        pull_back_by_probe(op, values, cotangent, slots)?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each written-out derivative is the walk's own.
    #[test]
    fn a_written_partial_is_the_walk_s_own() {
        let values: Vec<Plain> = [0.7, -1.3, 2.1]
            .iter()
            .map(|v| Plain::constant(*v, 0))
            .collect();
        let none: &[Plain] = &[];
        let leaves = TapeLeaves::Slices {
            fixed: none,
            random: none,
            state: none,
        };
        for op in [
            TapeOp::Add(vec![0, 1, 0]),
            TapeOp::Subtract(1, 2),
            TapeOp::Multiply(vec![0, 1, 2, 1]),
            TapeOp::Divide(0, 1),
            TapeOp::Negate(2),
            TapeOp::Exp(1),
            TapeOp::Tanh(1),
            TapeOp::Softplus(1),
        ] {
            let value = execute_tape_op(&op, &values, 0, leaves, Plain::constant(0.0, 0))
                .unwrap()
                .value;
            let (mut written, mut probed) = (vec![0.0; 3], vec![0.0; 3]);
            assert!(pull_back_written(&op, value, &values, 1.7, &mut written));
            pull_back_by_probe(&op, &values, 1.7, &mut probed).unwrap();
            for (a, b) in written.iter().zip(&probed) {
                assert!((a - b).abs() <= 1e-14 * b.abs().max(1.0), "{op:?} {a} {b}");
            }
        }
    }
}
