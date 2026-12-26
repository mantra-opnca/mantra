//! A [`ContractedTape`] as a back end reads it (issue #484).
//!
//! The walk and its transpose are the ones this module's parent runs: the same operations in the
//! same order, each a sum or a product but for the functions, which are recorded from the rule the
//! parent calls. A back end that writes the operations down in this order, and skips an operation
//! whose own cotangent is zero where [`ContractedTape::pull`] skips it, has the parent's bits.

use super::*;
use crate::higher_order_dual::log_outer;
use crate::lanes::recorded::{
    record, refuse_recording, HostFunction, HostTest, OuterRule, Recorded, ScalarOp, ScalarProgram,
};
use crate::lanes::{LaneMask, LaneScalar};

/// One operation; its result is the slot of its own position.
#[derive(Debug, Clone, PartialEq)]
pub enum SweepOp {
    Constant(f64),
    Fixed(u32),
    Random(u32),
    State(u32),
    /// From zero, the `terms` in order, then `value(pair.0) * pair.1` in order.
    Sum {
        terms: Vec<u32>,
        pairs: Vec<(u32, u32)>,
    },
    Subtract(u32, u32),
    Negate(u32),
    /// The first slot carries no derivative.
    Scale(u32, u32),
    Multiply(u32, u32),
    Unary(SweepFunction, u32),
    /// A function of two slots, by its position in [`SweepProgram::functions`].
    Binary(usize, u32, u32),
}

/// A function of one slot; the named ones have the derivatives [`Unary::outer`] writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepFunction {
    Exp,
    Tanh,
    Expit,
    Softplus,
    Reciprocal,
    /// By its position in [`SweepProgram::functions`].
    Recorded(usize),
}

/// See the module documentation.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepProgram {
    pub operations: Vec<SweepOp>,
    /// Operations before this one do not read the state: they are walked once where a segment
    /// begins and swept once where it ends.
    pub first_stage: usize,
    pub outputs: Vec<u32>,
    /// Of one argument, to `[phi, phi', phi'', phi''']`; of two, to the value, the two first
    /// derivatives, the second ones `00, 01, 11` and the third ones `000, 001, 011, 111`. A guard
    /// that does not hold is a point where the walk itself fails, or takes another path.
    pub functions: Vec<ScalarProgram>,
    pub fixed_leaves: usize,
    pub random_leaves: usize,
    pub state_leaves: usize,
}

/// The fixed jet over numbers of a recording, with the rules of its `f64` form.
#[derive(Debug, Clone, Copy)]
struct Jet<const M: usize, const P3: usize>(HigherOrderFixed<M, P3, 0, Recorded>);

impl<const M: usize, const P3: usize> Jet<M, P3> {
    fn outer(&self, rule: OuterRule) -> Result<Self> {
        let x = self.0.value;
        if !x.host_test(HostTest::Defined(rule)).all() {
            return Err(rule
                .sequence(x.recorded_value())
                .map(|_| ())
                .expect_err("a rule with no value at a point reports why"));
        }
        let outer = std::array::from_fn(|order| {
            x.host(HostFunction::Outer {
                rule,
                order: order as u8,
            })
        });
        Ok(Self(HigherOrderFixed::compose(&self.0, &outer)))
    }

    fn entries(&self) -> impl Iterator<Item = Recorded> + '_ {
        let jet = &self.0;
        std::iter::once(jet.value)
            .chain(jet.d1)
            .chain(jet.d2.into_iter().flatten())
            .chain(jet.d3)
    }

    fn zip(&self, other: &Self, f: impl Fn(Recorded, Recorded) -> Recorded) -> Self {
        let (a, b) = (&self.0, &other.0);
        Self(HigherOrderFixed {
            value: f(a.value, b.value),
            d1: std::array::from_fn(|i| f(a.d1[i], b.d1[i])),
            d2: std::array::from_fn(|i| std::array::from_fn(|j| f(a.d2[i][j], b.d2[i][j]))),
            d3: std::array::from_fn(|s| f(a.d3[s], b.d3[s])),
            d4: [],
        })
    }

    fn gamma(&self, rule: OuterRule, op: crate::binary_scale::Unary) -> Result<Self> {
        if self.0.value.host_test(HostTest::BelowMargin).all() {
            return crate::binary_scale::unary_in_binary_units(self, op)
                .expect("below the margin a gamma function is taken in binary units");
        }
        self.outer(rule)
    }
}

impl<const M: usize, const P3: usize> DualNumber for Jet<M, P3> {
    fn constant(value: f64, _: usize) -> Self {
        Self(HigherOrderFixed::zero_value(LaneScalar::splat(value)))
    }

    fn duplicate_into(&self, _: Self) -> Self {
        *self
    }

    fn value(&self) -> f64 {
        self.0.value.pinned()
    }

    fn dimension(&self) -> usize {
        M
    }

    fn add(&self, other: &Self) -> Self {
        self.zip(other, |a, b| a + b)
    }

    fn subtract(&self, other: &Self) -> Self {
        self.zip(other, |a, b| a - b)
    }

    fn multiply(&self, other: &Self) -> Self {
        Self(HigherOrderFixed::jet_multiply(&self.0, &other.0))
    }

    fn divide(&self, other: &Self) -> Self {
        Self(HigherOrderFixed::jet_divide(&self.0, &other.0))
    }

    fn scale(&self, factor: f64) -> Self {
        Self(self.0.jet_scale(LaneScalar::splat(factor)))
    }

    fn exp(&self) -> Self {
        Self(HigherOrderFixed::compose(&self.0, &[self.0.value.exp(); 5]))
    }

    /// The `f64` rule's branch at a scale of one is this arithmetic with a factor of one.
    fn log(&self) -> Result<Self> {
        let x = self.0.value;
        if x.at_most(LaneScalar::splat(0.0)).all() {
            return Err(crate::log_of_a_non_positive_value());
        }
        let one: Recorded = LaneScalar::splat(1.0);
        let unit = self.0.jet_scale(one / x.binary_scale());
        let mut out = HigherOrderFixed::compose(&unit, &log_outer(unit.value));
        out.value = x.ln();
        Ok(Self(out))
    }

    fn sin(&self) -> Self {
        let x = self.0.value;
        let (s, c) = (x.host(HostFunction::Sin), x.host(HostFunction::Cos));
        Self(HigherOrderFixed::compose(&self.0, &[s, c, -s, -c, s]))
    }

    fn cos(&self) -> Self {
        let x = self.0.value;
        let (s, c) = (x.host(HostFunction::Sin), x.host(HostFunction::Cos));
        Self(HigherOrderFixed::compose(&self.0, &[c, -s, -c, s, c]))
    }

    fn asin(&self) -> Result<Self> {
        self.outer(OuterRule::Asin)
    }

    fn atan(&self) -> Self {
        self.outer(OuterRule::Atan)
            .expect("atan has a value everywhere")
    }

    fn sqrt(&self) -> Result<Self> {
        if !self.0.value.host_test(HostTest::EvenBinaryScaleIsOne).all() {
            let op = crate::binary_scale::Unary::Sqrt;
            return crate::binary_scale::unary_in_binary_units(self, op)
                .expect("outside the margin a square root is taken in binary units");
        }
        self.outer(OuterRule::Sqrt)
    }

    fn abs(&self) -> Self {
        self.outer(OuterRule::Abs)
            .expect("abs has a value everywhere")
    }

    fn lgamma(&self) -> Result<Self> {
        self.gamma(OuterRule::Lgamma, crate::binary_scale::Unary::Lgamma)
    }

    fn digamma(&self) -> Result<Self> {
        self.gamma(OuterRule::Digamma, crate::binary_scale::Unary::Digamma)
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        if op == SpecialUnary::Trigamma {
            return self.gamma(OuterRule::Special(op), crate::binary_scale::Unary::Trigamma);
        }
        self.outer(OuterRule::Special(op))
    }

    fn min(&self, _: &Self) -> Self {
        unreachable!("the contracted tape refuses `min`")
    }

    fn max(&self, _: &Self) -> Self {
        unreachable!("the contracted tape refuses `max`")
    }

    fn is_finite(&self) -> bool {
        let finite = self.entries().map(LaneScalar::is_finite);
        finite
            .reduce(LaneMask::and)
            .expect("a jet has a value")
            .all()
    }

    fn derivative_order(&self) -> usize {
        3
    }

    fn has_derivatives(&self) -> bool {
        let zero: Recorded = LaneScalar::splat(0.0);
        let none = self.entries().skip(1).map(|entry| entry.equals(zero));
        !none.reduce(LaneMask::and).expect("a jet has slopes").all()
    }

    fn add_scalar_owned(mut self, c: f64) -> Self {
        self.0.value += LaneScalar::splat(c);
        self
    }

    fn pow_owned(self, exponent: Self) -> Result<Self> {
        let zero: Recorded = LaneScalar::splat(0.0);
        if zero.less_than(self.0.value).all() {
            return Ok(exponent.multiply_owned(&self.log()?).exp_owned());
        }
        crate::pow_dual(self, exponent)
    }
}

/// `op` as a program of its arguments, recorded at `at`.
fn recorded<const M: usize, const P3: usize>(
    op: &TapeOp,
    at: [f64; M],
) -> std::result::Result<ScalarProgram, String> {
    let (program, _) = record(&at, |inputs| {
        let operands: [Jet<M, P3>; M] =
            std::array::from_fn(|i| Jet(HigherOrderFixed::coordinate(inputs[i], i)));
        let none: &[Jet<M, P3>] = &[];
        let leaves = TapeLeaves::Slices {
            fixed: none,
            random: none,
            state: none,
        };
        match execute_tape_op(op, &operands, M, leaves, Jet::constant(0.0, M)) {
            Ok(jet) => {
                let mut out = vec![jet.0.value];
                out.extend(jet.0.d1);
                out.extend((0..M).flat_map(|a| (a..M).map(move |b| jet.0.d2[a][b])));
                out.extend(jet.0.d3);
                out
            }
            Err(error) => {
                refuse_recording(error.to_string());
                Vec::new()
            }
        }
    })
    .map_err(|refusal| refusal.to_string())?;
    Ok(live(program))
}

/// `program` without the operations neither an output nor a guard reads.
fn live(program: ScalarProgram) -> ScalarProgram {
    let mut wanted = vec![false; program.ops.len()];
    for &output in &program.outputs {
        wanted[output as usize] = true;
    }
    let reads = |op: &ScalarOp| -> [Option<u32>; 3] {
        match *op {
            ScalarOp::Input(_) | ScalarOp::Const(_) | ScalarOp::MaskConst(_) => [None; 3],
            ScalarOp::Add(a, b)
            | ScalarOp::Sub(a, b)
            | ScalarOp::Mul(a, b)
            | ScalarOp::Div(a, b)
            | ScalarOp::Less(a, b)
            | ScalarOp::AtMost(a, b)
            | ScalarOp::Equals(a, b)
            | ScalarOp::And(a, b)
            | ScalarOp::Or(a, b) => [Some(a), Some(b), None],
            ScalarOp::Neg(a)
            | ScalarOp::Exp(a)
            | ScalarOp::Ln(a)
            | ScalarOp::Squared(a)
            | ScalarOp::Abs(a)
            | ScalarOp::IsFinite(a)
            | ScalarOp::IsPositiveZero(a)
            | ScalarOp::Not(a)
            | ScalarOp::Guard { mask: a, .. }
            | ScalarOp::Host { arg: a, .. }
            | ScalarOp::HostTest { arg: a, .. } => [Some(a), None, None],
            ScalarOp::Select {
                mask,
                when_set,
                otherwise,
            } => [Some(mask), Some(when_set), Some(otherwise)],
        }
    };
    for (at, op) in program.ops.iter().enumerate().rev() {
        wanted[at] |= matches!(op, ScalarOp::Guard { .. });
        if wanted[at] {
            for read in reads(op).into_iter().flatten() {
                wanted[read as usize] = true;
            }
        }
    }
    let mut to = vec![0; program.ops.len()];
    let mut ops = Vec::new();
    for (at, mut op) in program.ops.into_iter().enumerate() {
        if !wanted[at] {
            continue;
        }
        to[at] = ops.len() as u32;
        let new = |slot: &mut u32| *slot = to[*slot as usize];
        match &mut op {
            ScalarOp::Input(_) | ScalarOp::Const(_) | ScalarOp::MaskConst(_) => {}
            ScalarOp::Add(a, b)
            | ScalarOp::Sub(a, b)
            | ScalarOp::Mul(a, b)
            | ScalarOp::Div(a, b)
            | ScalarOp::Less(a, b)
            | ScalarOp::AtMost(a, b)
            | ScalarOp::Equals(a, b)
            | ScalarOp::And(a, b)
            | ScalarOp::Or(a, b) => {
                new(a);
                new(b);
            }
            ScalarOp::Neg(a)
            | ScalarOp::Exp(a)
            | ScalarOp::Ln(a)
            | ScalarOp::Squared(a)
            | ScalarOp::Abs(a)
            | ScalarOp::IsFinite(a)
            | ScalarOp::IsPositiveZero(a)
            | ScalarOp::Not(a)
            | ScalarOp::Guard { mask: a, .. }
            | ScalarOp::Host { arg: a, .. }
            | ScalarOp::HostTest { arg: a, .. } => new(a),
            ScalarOp::Select {
                mask,
                when_set,
                otherwise,
            } => {
                new(mask);
                new(when_set);
                new(otherwise);
            }
        }
        ops.push(op);
    }
    ScalarProgram {
        inputs: program.inputs,
        ops,
        outputs: program
            .outputs
            .iter()
            .map(|&slot| to[slot as usize])
            .collect(),
    }
}

/// Where a function is recorded: the first point at which it has a value. An argument that takes
/// another path than this one's stops the program at a guard.
const POINTS: [f64; 4] = [0.75, 1.5, -0.75, -1.5];

impl ContractedTape {
    /// The tape's operations for a back end, or the function it cannot be given and why.
    pub fn program(&self) -> std::result::Result<SweepProgram, String> {
        let mut known: Vec<&TapeOp> = Vec::new();
        let mut functions = Vec::new();
        let mut function = |op, two: bool| {
            if let Some(at) = known.iter().position(|other| *other == op) {
                return Ok(at);
            }
            let mut refusal = String::new();
            for x in POINTS {
                let program = if two {
                    recorded::<2, 4>(op, [x, 1.25])
                } else {
                    recorded::<1, 1>(op, [x])
                };
                match program {
                    Ok(program) => {
                        known.push(op);
                        functions.push(program);
                        return Ok(known.len() - 1);
                    }
                    Err(why) => refusal = why,
                }
            }
            Err(refusal)
        };
        let operations = self
            .operations
            .iter()
            .map(|operation| {
                Ok(match operation {
                    Operation::Constant(value) => SweepOp::Constant(*value),
                    Operation::Fixed(index) => SweepOp::Fixed(*index as u32),
                    Operation::Random(index) => SweepOp::Random(*index as u32),
                    Operation::State(index) => SweepOp::State(*index as u32),
                    Operation::Sum { terms, pairs } => SweepOp::Sum {
                        terms: self.terms[terms.clone()].to_vec(),
                        pairs: self.pairs[pairs.clone()].to_vec(),
                    },
                    Operation::Subtract(a, b) => SweepOp::Subtract(*a, *b),
                    Operation::Negate(a) => SweepOp::Negate(*a),
                    Operation::Scale(a, b) => SweepOp::Scale(*a, *b),
                    Operation::Multiply(a, b) => SweepOp::Multiply(*a, *b),
                    Operation::Unary(unary, a) => SweepOp::Unary(
                        match unary {
                            Unary::Exp => SweepFunction::Exp,
                            Unary::Tanh => SweepFunction::Tanh,
                            Unary::Expit => SweepFunction::Expit,
                            Unary::Softplus => SweepFunction::Softplus,
                            Unary::Reciprocal => SweepFunction::Reciprocal,
                            Unary::Probed(op) => SweepFunction::Recorded(function(op, false)?),
                        },
                        *a,
                    ),
                    Operation::Binary(op, a, b) => SweepOp::Binary(function(op, true)?, *a, *b),
                })
            })
            .collect::<std::result::Result<_, String>>()?;
        Ok(SweepProgram {
            operations,
            first_stage: self.first_stage,
            outputs: self.outputs.clone(),
            functions,
            fixed_leaves: self.fixed_leaves.len(),
            random_leaves: self.random_leaves.len(),
            state_leaves: self.state_leaves.len(),
        })
    }
}
