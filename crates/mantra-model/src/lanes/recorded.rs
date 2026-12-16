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
    RECORDING.with(|recording| {
        let previous = recording.borrow_mut().replace(Recording {
            ops: Vec::new(),
            guarded: Vec::new(),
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
        self.decide()
    }

    fn any(self) -> bool {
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
