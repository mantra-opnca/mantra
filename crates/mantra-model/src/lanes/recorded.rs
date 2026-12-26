//! A lane scalar that writes down what is done to it (issue #425).
//!
//! The closed-form kernels and the fixed-width carriers are written once over [`LaneScalar`].
//! Run over [`Recorded`], that one source yields the flat scalar program of a step at any
//! derivative order: every `f64` operation the scalar evaluation performs, in its order, as a
//! [`ScalarProgram`]. A back end that executes the program's operations one by one, with the same
//! elementary functions and nothing fused or reassociated, returns the scalar evaluation's bits.
//!
//! **A recording follows one path, and says which.** A [`Recorded`] number carries the value it
//! has in the evaluation being recorded, so a kernel's `if` on a mask takes the arm that
//! evaluation takes. Each such decision is written into the program as a guard: the mask and the
//! answer the recording relied on. A program run on inputs that would decide otherwise stops at
//! the guard and returns nothing, so it is never the wrong path's numbers.
//!
//! **Or it takes every path.** [`record_all_arms`] answers a kernel's question about a mask
//! that depends on the inputs as a carrier of several lanes that disagree does: not all, and
//! some. The source then computes both arms and selects, as it does for such lanes, and the
//! program holds no guard for the decision: it is the step on every arm, at the bits of the arm
//! the inputs take, for a back end that cannot leave a program part way.
//!
//! **What cannot be recorded is refused by name.** Host code that reads a recorded number as an
//! `f64`, compares two for equality, or builds one from a closure has left the program: the
//! recording ends as a [`RecordingRefusal`] naming the operation.
//!
//! This is runtime machinery. A program is never part of a model package, a hash or a result.

use std::cell::RefCell;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use mantra_types::math;

use super::{LaneMask, LaneScalar};

/// One instruction of a [`ScalarProgram`]. An instruction's result is named by its position;
/// operands are positions of earlier instructions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalarOp {
    /// The program's input of this index.
    Input(u32),
    Const(f64),
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Div(u32, u32),
    Neg(u32),
    /// `mantra_types::math::exp`.
    Exp(u32),
    /// `mantra_types::math::ln`.
    Ln(u32),
    /// `f64::powi(2)`.
    Squared(u32),
    Abs(u32),
    /// `when_set` where the mask is set, `otherwise` where it is not.
    Select {
        mask: u32,
        when_set: u32,
        otherwise: u32,
    },
    MaskConst(bool),
    Less(u32, u32),
    AtMost(u32, u32),
    /// `==` on `f64`.
    Equals(u32, u32),
    IsFinite(u32),
    /// Exactly `+0.0`.
    IsPositiveZero(u32),
    And(u32, u32),
    Or(u32, u32),
    Not(u32),
    /// The recording decided a branch on this mask being `expected`. It produces no value.
    Guard {
        mask: u32,
        expected: bool,
    },
    /// [`host_value`] of `function` at the operand: one of the engine's own functions, called.
    Host {
        function: HostFunction,
        arg: u32,
    },
    /// [`host_test`] of `test` at the operand.
    HostTest {
        test: HostTest,
        arg: u32,
    },
}

/// A unary function whose value and derivatives at a point the engine writes as a sequence
/// (`asin_outer` and its siblings): what a carrier's chain rule composes with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OuterRule {
    Asin,
    Atan,
    Sqrt,
    Abs,
    Lgamma,
    Digamma,
    Special(crate::SpecialUnary),
}

const SPECIALS: [crate::SpecialUnary; 8] = [
    crate::SpecialUnary::Log1p,
    crate::SpecialUnary::Expm1,
    crate::SpecialUnary::Erf,
    crate::SpecialUnary::LogNdtr,
    crate::SpecialUnary::Trigamma,
    crate::SpecialUnary::Tanh,
    crate::SpecialUnary::Softplus,
    crate::SpecialUnary::Expit,
];

impl OuterRule {
    /// The rule's sequence at `x`: the function's value, then its derivatives.
    pub(crate) fn sequence(self, x: f64) -> crate::Result<[f64; 5]> {
        match self {
            Self::Asin => crate::asin_outer(x),
            Self::Atan => Ok(crate::atan_outer(x)),
            Self::Sqrt => crate::sqrt_outer(x),
            Self::Abs => Ok(crate::abs_outer(x)),
            Self::Lgamma => crate::lgamma_outer(x),
            Self::Digamma => crate::digamma_outer(x),
            Self::Special(op) => crate::special_unary_outer(op, x),
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Asin => 0,
            Self::Atan => 1,
            Self::Sqrt => 2,
            Self::Abs => 3,
            Self::Lgamma => 4,
            Self::Digamma => 5,
            Self::Special(op) => {
                6 + SPECIALS
                    .iter()
                    .position(|special| *special == op)
                    .expect("every special function is listed") as u32
            }
        }
    }

    fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::Asin,
            1 => Self::Atan,
            2 => Self::Sqrt,
            3 => Self::Abs,
            4 => Self::Lgamma,
            5 => Self::Digamma,
            other => Self::Special(*SPECIALS.get(other.checked_sub(6)? as usize)?),
        })
    }
}

/// A function of one number that a program calls and does not spell out: the engine's own, so a
/// back end that calls [`host_value`] returns the engine's bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostFunction {
    /// `mantra_types::math::sin`.
    Sin,
    /// `mantra_types::math::cos`.
    Cos,
    /// [`crate::binary_scale::binary_scale`]: the power of two a carrier's logarithm divides by.
    BinaryScale,
    /// Entry `order` of an [`OuterRule`]'s sequence: `0` the value, `1` the first derivative.
    Outer { rule: OuterRule, order: u8 },
}

/// The entries of a rule's sequence a code can name.
const ORDERS: u32 = 8;

impl HostFunction {
    /// A number a back end can carry in place of the function ([`Self::from_code`]).
    pub fn code(self) -> u32 {
        match self {
            Self::Sin => 0,
            Self::Cos => 1,
            Self::BinaryScale => 2,
            Self::Outer { rule, order } => 3 + rule.code() * ORDERS + u32::from(order),
        }
    }

    pub fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::Sin,
            1 => Self::Cos,
            2 => Self::BinaryScale,
            other => {
                let other = other - 3;
                let order = other % ORDERS;
                Self::Outer {
                    rule: OuterRule::from_code(other / ORDERS)?,
                    order: (order < 5).then_some(order as u8)?,
                }
            }
        })
    }
}

/// `function` at `x`. NaN where an [`OuterRule`] has no value at `x`: a program asks
/// [`HostTest::Defined`] first and is guarded on the answer.
pub fn host_value(function: HostFunction, x: f64) -> f64 {
    match function {
        HostFunction::Sin => math::sin(x),
        HostFunction::Cos => math::cos(x),
        HostFunction::BinaryScale => crate::binary_scale::binary_scale(x),
        HostFunction::Outer { rule, order } => rule
            .sequence(x)
            .map_or(f64::NAN, |sequence| sequence[usize::from(order)]),
    }
}

/// A question about one number that host code answers and a recording guards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostTest {
    /// The rule has a value at the number.
    Defined(OuterRule),
    /// [`crate::binary_scale::even_binary_scale`] of the number is one: a square root is taken
    /// by the carrier's own arithmetic there.
    EvenBinaryScaleIsOne,
    /// The number is positive and below the margin where `lgamma`, `digamma` and `trigamma` are
    /// taken by their recurrences.
    BelowMargin,
}

impl HostTest {
    pub fn code(self) -> u32 {
        match self {
            Self::Defined(rule) => rule.code(),
            Self::EvenBinaryScaleIsOne => 1000,
            Self::BelowMargin => 1001,
        }
    }

    pub fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            1000 => Self::EvenBinaryScaleIsOne,
            1001 => Self::BelowMargin,
            other => Self::Defined(OuterRule::from_code(other)?),
        })
    }
}

/// `test` of `x`.
pub fn host_test(test: HostTest, x: f64) -> bool {
    match test {
        HostTest::Defined(rule) => rule.sequence(x).is_ok(),
        HostTest::EvenBinaryScaleIsOne => crate::binary_scale::even_binary_scale(x) == 1.0,
        HostTest::BelowMargin => crate::binary_scale::below_margin(x),
    }
}

impl ScalarOp {
    /// Whether the instruction's result is a truth value.
    pub fn is_mask(&self) -> bool {
        matches!(
            self,
            Self::MaskConst(_)
                | Self::Less(..)
                | Self::AtMost(..)
                | Self::Equals(..)
                | Self::IsFinite(_)
                | Self::IsPositiveZero(_)
                | Self::And(..)
                | Self::Or(..)
                | Self::Not(_)
                | Self::HostTest { .. }
        )
    }
}

/// Why a recording produced no program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordingRefusal {
    /// Host code read a recorded number as an `f64` (`LaneScalar::lane`).
    HostReadOfValue,
    /// Host code built a number or a mask from a closure (`from_lanes`), which the program cannot
    /// tell from a constant.
    HostBuiltValue,
    /// Two recorded numbers were compared with `==` outside the program.
    HostComparison,
    /// The recorded source reported its own refusal.
    Source(String),
}

impl std::fmt::Display for RecordingRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HostReadOfValue => formatter.write_str("the source reads a number on the host"),
            Self::HostBuiltValue => {
                formatter.write_str("the source builds a number or a mask on the host")
            }
            Self::HostComparison => {
                formatter.write_str("the source compares two numbers on the host")
            }
            Self::Source(reason) => formatter.write_str(reason),
        }
    }
}

/// A straight-line program over `f64` and truth values, with guards. See the module
/// documentation.
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarProgram {
    pub inputs: usize,
    pub ops: Vec<ScalarOp>,
    /// The positions of the instructions whose values the program returns, in order.
    pub outputs: Vec<u32>,
}

/// One slot of an evaluation: a number or a truth value.
#[derive(Clone, Copy)]
union Slot {
    number: f64,
    truth: bool,
}

/// Storage an evaluation reuses, so that running a program allocates nothing once it is warm.
#[derive(Default)]
pub struct ScalarScratch(Vec<Slot>);

impl ScalarProgram {
    /// The number of guards the program holds.
    pub fn guards(&self) -> usize {
        self.ops
            .iter()
            .filter(|op| matches!(op, ScalarOp::Guard { .. }))
            .count()
    }

    /// Runs the program on `inputs`, writing its outputs to `outputs`. Returns `false`, with
    /// `outputs` unspecified, if a guard does not hold: the inputs take another path than the
    /// one recorded.
    ///
    /// Each instruction is the `f64` operation it names, so the outputs are the bits of the
    /// evaluation that was recorded, run on these inputs.
    pub fn evaluate(
        &self,
        inputs: &[f64],
        outputs: &mut [f64],
        scratch: &mut ScalarScratch,
    ) -> bool {
        assert_eq!(inputs.len(), self.inputs, "the program's input count");
        assert_eq!(
            outputs.len(),
            self.outputs.len(),
            "the program's output count"
        );
        let slots = &mut scratch.0;
        slots.clear();
        slots.reserve(self.ops.len());
        // SAFETY: an instruction reads only earlier slots, and reads each as the kind its
        // instruction wrote: `record` builds operands from typed handles (`Recorded` for numbers,
        // `RecordedMask` for truth values), so a number operand names a number and a mask operand
        // a mask.
        let number = |slots: &[Slot], at: u32| unsafe { slots[at as usize].number };
        let truth = |slots: &[Slot], at: u32| unsafe { slots[at as usize].truth };
        for op in &self.ops {
            let slot = match *op {
                ScalarOp::Input(index) => Slot {
                    number: inputs[index as usize],
                },
                ScalarOp::Const(value) => Slot { number: value },
                ScalarOp::Add(a, b) => Slot {
                    number: number(slots, a) + number(slots, b),
                },
                ScalarOp::Sub(a, b) => Slot {
                    number: number(slots, a) - number(slots, b),
                },
                ScalarOp::Mul(a, b) => Slot {
                    number: number(slots, a) * number(slots, b),
                },
                ScalarOp::Div(a, b) => Slot {
                    number: number(slots, a) / number(slots, b),
                },
                ScalarOp::Neg(a) => Slot {
                    number: -number(slots, a),
                },
                ScalarOp::Exp(a) => Slot {
                    number: math::exp(number(slots, a)),
                },
                ScalarOp::Ln(a) => Slot {
                    number: math::ln(number(slots, a)),
                },
                ScalarOp::Squared(a) => Slot {
                    number: number(slots, a).powi(2),
                },
                ScalarOp::Abs(a) => Slot {
                    number: number(slots, a).abs(),
                },
                ScalarOp::Select {
                    mask,
                    when_set,
                    otherwise,
                } => Slot {
                    number: if truth(slots, mask) {
                        number(slots, when_set)
                    } else {
                        number(slots, otherwise)
                    },
                },
                ScalarOp::MaskConst(value) => Slot { truth: value },
                ScalarOp::Less(a, b) => Slot {
                    truth: number(slots, a) < number(slots, b),
                },
                ScalarOp::AtMost(a, b) => Slot {
                    truth: number(slots, a) <= number(slots, b),
                },
                ScalarOp::Equals(a, b) => Slot {
                    truth: number(slots, a) == number(slots, b),
                },
                ScalarOp::IsFinite(a) => Slot {
                    truth: number(slots, a).is_finite(),
                },
                ScalarOp::IsPositiveZero(a) => Slot {
                    truth: crate::is_positive_zero(number(slots, a)),
                },
                ScalarOp::And(a, b) => Slot {
                    truth: truth(slots, a) & truth(slots, b),
                },
                ScalarOp::Or(a, b) => Slot {
                    truth: truth(slots, a) | truth(slots, b),
                },
                ScalarOp::Not(a) => Slot {
                    truth: !truth(slots, a),
                },
                ScalarOp::Guard { mask, expected } => {
                    if truth(slots, mask) != expected {
                        return false;
                    }
                    Slot { truth: expected }
                }
                ScalarOp::Host { function, arg } => Slot {
                    number: host_value(function, number(slots, arg)),
                },
                ScalarOp::HostTest { test, arg } => Slot {
                    truth: host_test(test, number(slots, arg)),
                },
            };
            slots.push(slot);
        }
        for (output, &at) in outputs.iter_mut().zip(&self.outputs) {
            *output = number(slots, at);
        }
        true
    }
}

struct Recording {
    ops: Vec<ScalarOp>,
    /// Masks already guarded, with the answer: a mask is guarded once.
    guarded: Vec<u32>,
    /// A mask that depends on the inputs is answered as lanes that disagree, and not guarded.
    all_arms: bool,
    refusal: Option<RecordingRefusal>,
}

thread_local! {
    static RECORDING: RefCell<Option<Recording>> = const { RefCell::new(None) };
}

fn with_recording<R>(body: impl FnOnce(&mut Recording) -> R) -> R {
    RECORDING.with(|recording| {
        body(
            recording
                .borrow_mut()
                .as_mut()
                .expect("a recorded number is used only inside `record`"),
        )
    })
}

fn push(op: ScalarOp) -> u32 {
    with_recording(|recording| {
        recording.ops.push(op);
        u32::try_from(recording.ops.len() - 1).expect("a program of fewer than 2^32 instructions")
    })
}

fn refuse(refusal: RecordingRefusal) {
    with_recording(|recording| {
        recording.refusal.get_or_insert(refusal);
    });
}

/// Ends the recording in progress on this thread as a refusal the recorded source reports
/// itself (a record kind it does not execute, an error of its scalar loop).
pub fn refuse_recording(reason: impl Into<String>) {
    refuse(RecordingRefusal::Source(reason.into()));
}

/// Records `body` at `inputs`: the program of what `body` computes from them, on the path the
/// evaluation at `inputs` takes, and the values that evaluation returns.
///
/// `body` receives one [`Recorded`] per input and returns the numbers the program returns.
/// Recordings do not nest.
pub fn record(
    inputs: &[f64],
    body: impl FnOnce(&[Recorded]) -> Vec<Recorded>,
) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
    record_as(false, inputs, body)
}

/// [`record`] over every arm: where `body` asks whether a mask that depends on the inputs holds
/// in all lanes or in any, it is told not all and some, so it computes both arms and selects
/// (`lanes::branch`). The program has no guard for such a question and returns `body`'s bits on
/// whichever arm its inputs take, provided `body` is lane source: correct for lanes that
/// disagree. A value host code reads ([`Recorded::pinned`]) is still guarded.
pub fn record_all_arms(
    inputs: &[f64],
    body: impl FnOnce(&[Recorded]) -> Vec<Recorded>,
) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
    record_as(true, inputs, body)
}

fn record_as(
    all_arms: bool,
    inputs: &[f64],
    body: impl FnOnce(&[Recorded]) -> Vec<Recorded>,
) -> Result<(ScalarProgram, Vec<f64>), RecordingRefusal> {
    RECORDING.with(|recording| {
        let previous = recording.borrow_mut().replace(Recording {
            ops: Vec::new(),
            guarded: Vec::new(),
            all_arms,
            refusal: None,
        });
        assert!(previous.is_none(), "recordings do not nest");
    });
    // The recording is taken down even if `body` panics, so a later recording on this thread
    // starts clean.
    struct TakeDown;
    impl Drop for TakeDown {
        fn drop(&mut self) {
            RECORDING.with(|recording| recording.borrow_mut().take());
        }
    }
    let take_down = TakeDown;
    let handles: Vec<Recorded> = inputs
        .iter()
        .enumerate()
        .map(|(index, &value)| Recorded {
            at: push(ScalarOp::Input(
                u32::try_from(index).expect("fewer than 2^32 inputs"),
            )),
            value,
            constant: false,
        })
        .collect();
    let returned = body(&handles);
    let recording = RECORDING
        .with(|recording| recording.borrow_mut().take())
        .expect("the recording `record` opened");
    drop(take_down);
    if let Some(refusal) = recording.refusal {
        return Err(refusal);
    }
    Ok((
        ScalarProgram {
            inputs: inputs.len(),
            ops: recording.ops,
            outputs: returned.iter().map(|number| number.at).collect(),
        },
        returned.iter().map(|number| number.value).collect(),
    ))
}

/// A number of a recording: where the program computes it, and its value in the evaluation
/// being recorded.
#[derive(Debug, Clone, Copy)]
pub struct Recorded {
    at: u32,
    value: f64,
    /// Computed from constants alone: a mask of it decides nothing about the inputs.
    constant: bool,
}

impl Recorded {
    /// The value in the evaluation being recorded. For a test or a caller that wants the
    /// recorded evaluation's result; it is not a way to compute with the number.
    pub fn recorded_value(self) -> f64 {
        self.value
    }

    /// The position of the operation that computes the number.
    pub(crate) fn position(self) -> u32 {
        self.at
    }

    /// This number read as input `index` of the program from here on: the caller of a recording
    /// over representative coordinates (`lanes::looped`) hands it over by that index.
    pub(crate) fn read_as_input(self, index: u32) -> Self {
        Self {
            at: push(ScalarOp::Input(index)),
            value: self.value,
            constant: false,
        }
    }
}

impl PartialEq for Recorded {
    fn eq(&self, other: &Self) -> bool {
        refuse(RecordingRefusal::HostComparison);
        self.value.to_bits() == other.value.to_bits()
    }
}

macro_rules! recorded_binary {
    ($trait:ident, $method:ident, $assign_trait:ident, $assign_method:ident, $op:tt, $variant:ident) => {
        impl $trait for Recorded {
            type Output = Self;

            #[inline]
            fn $method(self, other: Self) -> Self {
                Self {
                    at: push(ScalarOp::$variant(self.at, other.at)),
                    value: self.value $op other.value,
                    constant: self.constant & other.constant,
                }
            }
        }

        impl $assign_trait for Recorded {
            #[inline]
            fn $assign_method(&mut self, other: Self) {
                *self = *self $op other;
            }
        }
    };
}

recorded_binary!(Add, add, AddAssign, add_assign, +, Add);
recorded_binary!(Sub, sub, SubAssign, sub_assign, -, Sub);
recorded_binary!(Mul, mul, MulAssign, mul_assign, *, Mul);
recorded_binary!(Div, div, DivAssign, div_assign, /, Div);

impl Neg for Recorded {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            at: push(ScalarOp::Neg(self.at)),
            value: -self.value,
            constant: self.constant,
        }
    }
}

impl Recorded {
    fn unary(self, op: ScalarOp, value: f64) -> Self {
        Self {
            at: push(op),
            value,
            constant: self.constant,
        }
    }

    /// `function` of the number, as a call of the program.
    pub(crate) fn host(self, function: HostFunction) -> Self {
        self.unary(
            ScalarOp::Host {
                function,
                arg: self.at,
            },
            host_value(function, self.value),
        )
    }

    /// `test` of the number, as a mask of the program.
    pub(crate) fn host_test(self, test: HostTest) -> RecordedMask {
        Self::compare(
            ScalarOp::HostTest { test, arg: self.at },
            host_test(test, self.value),
            self.constant,
        )
    }

    /// The number's value, for host code that computes with it: the program is guarded on the
    /// number being exactly this one, so whatever the host decides from it holds wherever the
    /// program runs. A program pinned on a number that moves between runs stops at its guard
    /// each time and the recorded source answers; it is never wrong. A NaN cannot be pinned
    /// (it equals nothing), and refuses the recording.
    pub(crate) fn pinned(self) -> f64 {
        if self.value.is_nan() {
            refuse(RecordingRefusal::Source(
                "host code read a NaN, which no guard can hold".into(),
            ));
        } else if !self.constant {
            let same = self.equals(LaneScalar::splat(self.value));
            // `0.0 == -0.0`: the sign of a zero is held apart.
            let same = if self.value == 0.0 {
                let positive = self.is_positive_zero();
                same.and(if crate::is_positive_zero(self.value) {
                    positive
                } else {
                    positive.not()
                })
            } else {
                same
            };
            same.all();
        }
        self.value
    }

    /// [`crate::DualNumber::magnitude_exceeds`] of two recorded values: `|best| < |self|` as a
    /// guard of the program, neither value pinned (issue #433).
    pub(crate) fn magnitude_exceeds(self, best: Self) -> bool {
        best.abs()
            .less_than(self.abs())
            .decide_on_one_path("an elimination's pivot choice")
    }

    /// [`crate::DualNumber::negligible_pivot`] of a recorded pivot against recorded `entries`,
    /// as one guard. `tolerance * max|a|` is `max(tolerance * |a|)` to the bit (a product with a
    /// positive constant rounds monotonically), so the test is an `or` over the entries; a NaN
    /// entry, which the `f64` maximum skips, satisfies no `<=`.
    pub(crate) fn negligible_pivot(
        self,
        entries: impl IntoIterator<Item = Self>,
        tolerance: f64,
    ) -> bool {
        let magnitude = self.abs();
        let tolerance: Self = LaneScalar::splat(tolerance);
        let mut negligible = magnitude
            .equals(magnitude)
            .not()
            .or(magnitude.less_than(LaneScalar::splat(1e-300)));
        for entry in entries {
            negligible = negligible.or(magnitude.at_most(tolerance * entry.abs()));
        }
        negligible.decide_on_one_path("an elimination's singular test")
    }

    fn compare(op: ScalarOp, value: bool, constant: bool) -> RecordedMask {
        RecordedMask {
            at: push(op),
            value,
            constant,
        }
    }
}

impl LaneScalar for Recorded {
    type Mask = RecordedMask;
    const LANES: usize = 1;

    fn splat(value: f64) -> Self {
        Self {
            at: push(ScalarOp::Const(value)),
            value,
            constant: true,
        }
    }

    fn from_lanes(mut lane: impl FnMut(usize) -> f64) -> Self {
        refuse(RecordingRefusal::HostBuiltValue);
        Self::splat(lane(0))
    }

    fn lane(self, _lane: usize) -> f64 {
        refuse(RecordingRefusal::HostReadOfValue);
        self.value
    }

    fn exp(self) -> Self {
        self.unary(ScalarOp::Exp(self.at), math::exp(self.value))
    }

    fn ln_ndtr(self) -> Self {
        let rule = OuterRule::Special(crate::SpecialUnary::LogNdtr);
        self.host(HostFunction::Outer { rule, order: 0 })
    }

    fn sqrt(self) -> Self {
        let rule = OuterRule::Sqrt;
        self.host(HostFunction::Outer { rule, order: 0 })
    }

    fn ln(self) -> Self {
        self.unary(ScalarOp::Ln(self.at), math::ln(self.value))
    }

    fn squared(self) -> Self {
        self.unary(ScalarOp::Squared(self.at), self.value.powi(2))
    }

    fn abs(self) -> Self {
        self.unary(ScalarOp::Abs(self.at), self.value.abs())
    }

    fn less_than(self, other: Self) -> RecordedMask {
        Self::compare(
            ScalarOp::Less(self.at, other.at),
            self.value < other.value,
            self.constant & other.constant,
        )
    }

    fn at_most(self, other: Self) -> RecordedMask {
        Self::compare(
            ScalarOp::AtMost(self.at, other.at),
            self.value <= other.value,
            self.constant & other.constant,
        )
    }

    fn equals(self, other: Self) -> RecordedMask {
        Self::compare(
            ScalarOp::Equals(self.at, other.at),
            self.value == other.value,
            self.constant & other.constant,
        )
    }

    fn is_finite(self) -> RecordedMask {
        Self::compare(
            ScalarOp::IsFinite(self.at),
            self.value.is_finite(),
            self.constant,
        )
    }

    fn is_positive_zero(self) -> RecordedMask {
        Self::compare(
            ScalarOp::IsPositiveZero(self.at),
            crate::is_positive_zero(self.value),
            self.constant,
        )
    }

    fn binary_scale(self) -> Self {
        self.host(HostFunction::BinaryScale)
    }

    // No answer: one would be a guard holding the program to inputs of that size.
    fn within_magnitude(self, _bound: f64) -> Option<RecordedMask> {
        None
    }

    fn select(mask: RecordedMask, when_set: Self, otherwise: Self) -> Self {
        Self {
            at: push(ScalarOp::Select {
                mask: mask.at,
                when_set: when_set.at,
                otherwise: otherwise.at,
            }),
            value: if mask.value {
                when_set.value
            } else {
                otherwise.value
            },
            constant: mask.constant & when_set.constant & otherwise.constant,
        }
    }
}

/// A truth value of a recording.
#[derive(Debug, Clone, Copy)]
pub struct RecordedMask {
    at: u32,
    value: bool,
    /// Built from constants alone: reading it decides nothing about the inputs.
    constant: bool,
}

impl PartialEq for RecordedMask {
    fn eq(&self, other: &Self) -> bool {
        refuse(RecordingRefusal::HostComparison);
        self.value == other.value
    }
}

impl RecordedMask {
    /// Whether the mask is answered as lanes that disagree: it depends on the inputs and the
    /// recording takes every arm.
    fn disagrees(self) -> bool {
        !self.constant && with_recording(|recording| recording.all_arms)
    }

    /// [`Self::decide`] for a source that cannot compute both arms and select (elimination's
    /// pivot order, issue #433): a recording of every arm is refused by name.
    fn decide_on_one_path(self, what: &str) -> bool {
        if self.disagrees() {
            refuse_recording(format!("{what} takes one path and cannot record every arm"));
        }
        self.decide()
    }

    /// The mask's value, as host code branching on it reads it: guarded, unless it is a constant.
    fn decide(self) -> bool {
        if !self.constant {
            with_recording(|recording| {
                if !recording.guarded.contains(&self.at) {
                    recording.guarded.push(self.at);
                    recording.ops.push(ScalarOp::Guard {
                        mask: self.at,
                        expected: self.value,
                    });
                }
            });
        }
        self.value
    }
}

impl LaneMask for RecordedMask {
    fn splat(value: bool) -> Self {
        Self {
            at: push(ScalarOp::MaskConst(value)),
            value,
            constant: true,
        }
    }

    fn from_lanes(mut lane: impl FnMut(usize) -> bool) -> Self {
        refuse(RecordingRefusal::HostBuiltValue);
        Self::splat(lane(0))
    }

    fn all(self) -> bool {
        if self.disagrees() {
            return false;
        }
        self.decide()
    }

    fn any(self) -> bool {
        if self.disagrees() {
            return true;
        }
        self.decide()
    }

    fn and(self, other: Self) -> Self {
        Self {
            at: push(ScalarOp::And(self.at, other.at)),
            value: self.value & other.value,
            constant: self.constant & other.constant,
        }
    }

    fn or(self, other: Self) -> Self {
        Self {
            at: push(ScalarOp::Or(self.at, other.at)),
            value: self.value | other.value,
            constant: self.constant & other.constant,
        }
    }

    fn not(self) -> Self {
        Self {
            at: push(ScalarOp::Not(self.at)),
            value: !self.value,
            constant: self.constant,
        }
    }

    fn lane(self, _lane: usize) -> bool {
        self.decide()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::{branch, JetAlgebra};
    use crate::FirstOrderFixed;

    fn carrier(numbers: &[Recorded]) -> FirstOrderFixed<2, Recorded> {
        FirstOrderFixed {
            value: numbers[0],
            derivatives: [numbers[1], numbers[2]],
        }
    }

    fn flat(carrier: &FirstOrderFixed<2, Recorded>) -> Vec<Recorded> {
        vec![
            carrier.value,
            carrier.derivatives[0],
            carrier.derivatives[1],
        ]
    }

    /// `x * exp(-y) / x` where `|x| <= 1`, `x + y` elsewhere: arithmetic, an elementary function
    /// and a branch on a value.
    fn source<T: JetAlgebra>(x: &T, y: &T) -> T {
        use crate::lanes::LaneScalar;
        branch(
            x.value().abs().at_most(T::Scalar::splat(1.0)),
            || x.multiply(&y.scale(-1.0).exp()).divide_owned(x),
            || x.add(y),
        )
    }

    fn scalar_bits(inputs: &[f64]) -> Vec<u64> {
        let pick = |at: usize| FirstOrderFixed::<2> {
            value: inputs[at],
            derivatives: [inputs[at + 1], inputs[at + 2]],
        };
        let out = source(&pick(0), &pick(3));
        vec![
            out.value.to_bits(),
            out.derivatives[0].to_bits(),
            out.derivatives[1].to_bits(),
        ]
    }

    fn recorded(inputs: &[f64]) -> (ScalarProgram, Vec<f64>) {
        record(inputs, |numbers| {
            flat(&source(&carrier(&numbers[..3]), &carrier(&numbers[3..])))
        })
        .expect("the source records")
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    const NEAR: [f64; 6] = [0.3, 1.0, 0.25, 1.7, -0.5, 2.0];
    const FAR: [f64; 6] = [4.5, 1.0, 0.25, 1.7, -0.5, 2.0];

    #[test]
    fn a_recorded_program_gives_the_scalar_carriers_bits_on_its_path() {
        for start in [NEAR, FAR] {
            let (program, values) = recorded(&start);
            assert_eq!(
                bits(&values),
                scalar_bits(&start),
                "the recorded evaluation"
            );
            assert_eq!(program.guards(), 1, "one branch on a value");
            // Other inputs on the same side of the branch.
            let mut moved = start;
            moved[0] *= 1.0625;
            moved[4] = 0.75;
            let mut outputs = [0.0; 3];
            let mut scratch = ScalarScratch::default();
            assert!(program.evaluate(&moved, &mut outputs, &mut scratch));
            assert_eq!(bits(&outputs), scalar_bits(&moved));
            // A program that left out an operation would still pass a comparison with itself:
            // the two paths differ, so a program of the wrong arm fails here.
            assert_ne!(scalar_bits(&NEAR), scalar_bits(&FAR));
        }
    }

    #[test]
    fn inputs_on_another_path_stop_at_the_guard() {
        let (program, _) = recorded(&NEAR);
        let mut outputs = [0.0; 3];
        assert!(!program.evaluate(&FAR, &mut outputs, &mut ScalarScratch::default()));
        let (program, _) = recorded(&FAR);
        assert!(!program.evaluate(&NEAR, &mut outputs, &mut ScalarScratch::default()));
    }

    #[test]
    fn a_branch_on_constants_is_not_a_guard() {
        let (program, _) = record(&[2.0], |numbers| {
            let chosen: FirstOrderFixed<0, Recorded> = branch(
                Recorded::splat(1.0).less_than(Recorded::splat(2.0)),
                || FirstOrderFixed {
                    value: numbers[0] + numbers[0],
                    derivatives: [],
                },
                || unreachable!("one is less than two"),
            );
            vec![chosen.value]
        })
        .expect("records");
        assert_eq!(program.guards(), 0);
    }

    #[test]
    fn host_code_that_reads_or_builds_a_number_is_refused_by_name() {
        let read = record(&[1.0], |numbers| {
            let _ = numbers[0].lane(0);
            vec![numbers[0]]
        });
        assert_eq!(read, Err(RecordingRefusal::HostReadOfValue));
        let built = record(&[1.0], |_| vec![Recorded::from_lanes(|_| 3.0)]);
        assert_eq!(built, Err(RecordingRefusal::HostBuiltValue));
        let compared = record(&[1.0, 1.0], |numbers| {
            let _ = numbers[0] == numbers[1];
            vec![numbers[0]]
        });
        assert_eq!(compared, Err(RecordingRefusal::HostComparison));
        let source = record(&[1.0], |numbers| {
            refuse_recording("a reset record");
            vec![numbers[0]]
        });
        assert_eq!(
            source,
            Err(RecordingRefusal::Source("a reset record".into()))
        );
    }

    #[test]
    fn a_recording_that_panics_leaves_the_thread_clean() {
        let panicked = std::panic::catch_unwind(|| {
            let _ = record(&[1.0], |_| panic!("inside"));
        });
        assert!(panicked.is_err());
        assert!(record(&[1.0], |numbers| vec![numbers[0]]).is_ok());
    }
}
