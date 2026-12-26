//! A recorded program in two stages (issue #425).
//!
//! Some of a step's inputs change seldom: its rates stay for a pass, its interval recurs on a
//! regular regimen. Every operation that reads only those inputs gives, at the same inputs, the
//! same bits, so it need run once per value of them. [`stage`] splits a [`ScalarProgram`] by
//! that rule into an **early** program of the operations that read only the inputs named early,
//! and a **late** program of the rest, which reads the original inputs followed by the numbers
//! the early program carries over.
//!
//! Nothing is computed differently. Every operation of the original runs in one of the two
//! programs on the operands it had, so the late program's outputs are the original's bit for
//! bit, and the original's guards are split between the two: the pair stops exactly where the
//! original stops. The engine's own step keeps the same factors from one step to the next
//! (`kernel_steps::one_compartment::GapMemo`); this is that reuse, found from the program and
//! not written by hand, so it holds for any recorded step.

use std::collections::HashMap;

use mantra_model::lanes::recorded::{ScalarOp, ScalarProgram};

/// A program split by [`stage`].
#[derive(Debug, Clone, PartialEq)]
pub struct StagedProgram {
    /// Reads the original inputs, of which it uses the early ones; returns the carried numbers.
    pub early: ScalarProgram,
    /// Reads the original inputs followed by the carried numbers; returns the original outputs.
    pub late: ScalarProgram,
}

impl StagedProgram {
    /// How many numbers the early program hands to the late one.
    pub fn carried(&self) -> usize {
        self.early.outputs.len()
    }
}

/// The operands of an operation that are numbers or truth values computed earlier.
fn operands(op: &ScalarOp) -> ([u32; 3], usize) {
    match *op {
        ScalarOp::Input(_) | ScalarOp::Const(_) | ScalarOp::MaskConst(_) => ([0; 3], 0),
        ScalarOp::Neg(a)
        | ScalarOp::Exp(a)
        | ScalarOp::Ln(a)
        | ScalarOp::Squared(a)
        | ScalarOp::Abs(a)
        | ScalarOp::IsFinite(a)
        | ScalarOp::IsPositiveZero(a)
        | ScalarOp::Not(a) => ([a, 0, 0], 1),
        ScalarOp::Host { arg, .. } | ScalarOp::HostTest { arg, .. } => ([arg, 0, 0], 1),
        ScalarOp::Guard { mask, .. } => ([mask, 0, 0], 1),
        ScalarOp::Add(a, b)
        | ScalarOp::Sub(a, b)
        | ScalarOp::Mul(a, b)
        | ScalarOp::Div(a, b)
        | ScalarOp::Less(a, b)
        | ScalarOp::AtMost(a, b)
        | ScalarOp::Equals(a, b)
        | ScalarOp::And(a, b)
        | ScalarOp::Or(a, b) => ([a, b, 0], 2),
        ScalarOp::Select {
            mask,
            when_set,
            otherwise,
        } => ([mask, when_set, otherwise], 3),
    }
}

/// `op` with each operand replaced by `to(operand)`.
fn with_operands(op: &ScalarOp, to: impl Fn(u32) -> u32) -> ScalarOp {
    match *op {
        ScalarOp::Input(_) | ScalarOp::Const(_) | ScalarOp::MaskConst(_) => *op,
        ScalarOp::Neg(a) => ScalarOp::Neg(to(a)),
        ScalarOp::Exp(a) => ScalarOp::Exp(to(a)),
        ScalarOp::Ln(a) => ScalarOp::Ln(to(a)),
        ScalarOp::Squared(a) => ScalarOp::Squared(to(a)),
        ScalarOp::Abs(a) => ScalarOp::Abs(to(a)),
        ScalarOp::IsFinite(a) => ScalarOp::IsFinite(to(a)),
        ScalarOp::IsPositiveZero(a) => ScalarOp::IsPositiveZero(to(a)),
        ScalarOp::Not(a) => ScalarOp::Not(to(a)),
        ScalarOp::Host { function, arg } => ScalarOp::Host {
            function,
            arg: to(arg),
        },
        ScalarOp::HostTest { test, arg } => ScalarOp::HostTest { test, arg: to(arg) },
        ScalarOp::Guard { mask, expected } => ScalarOp::Guard {
            mask: to(mask),
            expected,
        },
        ScalarOp::Add(a, b) => ScalarOp::Add(to(a), to(b)),
        ScalarOp::Sub(a, b) => ScalarOp::Sub(to(a), to(b)),
        ScalarOp::Mul(a, b) => ScalarOp::Mul(to(a), to(b)),
        ScalarOp::Div(a, b) => ScalarOp::Div(to(a), to(b)),
        ScalarOp::Less(a, b) => ScalarOp::Less(to(a), to(b)),
        ScalarOp::AtMost(a, b) => ScalarOp::AtMost(to(a), to(b)),
        ScalarOp::Equals(a, b) => ScalarOp::Equals(to(a), to(b)),
        ScalarOp::And(a, b) => ScalarOp::And(to(a), to(b)),
        ScalarOp::Or(a, b) => ScalarOp::Or(to(a), to(b)),
        ScalarOp::Select {
            mask,
            when_set,
            otherwise,
        } => ScalarOp::Select {
            mask: to(mask),
            when_set: to(when_set),
            otherwise: to(otherwise),
        },
    }
}

/// `program` with every operation written once and none that nothing reads (issue #483): an
/// operation on the operands of an earlier one of its kind is that one, and gives its bits. The
/// guards stay, each once, so it answers and stops exactly where `program` does.
pub(crate) fn compact(program: &ScalarProgram) -> ScalarProgram {
    let mut known = HashMap::new();
    let mut ops: Vec<ScalarOp> = Vec::new();
    let mut at: Vec<u32> = Vec::with_capacity(program.ops.len());
    for op in &program.ops {
        let op = with_operands(op, |operand| at[operand as usize]);
        // What tells it from another of its kind on the same operands.
        let own = match op {
            ScalarOp::Input(index) => u64::from(index),
            ScalarOp::Const(value) => value.to_bits(),
            ScalarOp::MaskConst(truth)
            | ScalarOp::Guard {
                expected: truth, ..
            } => u64::from(truth),
            ScalarOp::Host { function, .. } => u64::from(function.code()),
            ScalarOp::HostTest { test, .. } => u64::from(test.code()),
            ScalarOp::Add(..)
            | ScalarOp::Sub(..)
            | ScalarOp::Mul(..)
            | ScalarOp::Div(..)
            | ScalarOp::Neg(_)
            | ScalarOp::Exp(_)
            | ScalarOp::Ln(_)
            | ScalarOp::Squared(_)
            | ScalarOp::Abs(_)
            | ScalarOp::Select { .. }
            | ScalarOp::Less(..)
            | ScalarOp::AtMost(..)
            | ScalarOp::Equals(..)
            | ScalarOp::IsFinite(_)
            | ScalarOp::IsPositiveZero(_)
            | ScalarOp::And(..)
            | ScalarOp::Or(..)
            | ScalarOp::Not(_) => 0,
        };
        let key = (std::mem::discriminant(&op), operands(&op).0, own);
        at.push(*known.entry(key).or_insert_with(|| {
            ops.push(op);
            ops.len() as u32 - 1
        }));
    }
    let outputs = program.outputs.iter().map(|&output| at[output as usize]);
    let outputs: Vec<u32> = outputs.collect();

    let mut read = vec![false; ops.len()];
    for &output in &outputs {
        read[output as usize] = true;
    }
    for (at, op) in ops.iter().enumerate().rev() {
        if read[at] || matches!(op, ScalarOp::Guard { .. }) {
            read[at] = true;
            let (operands, count) = operands(op);
            for &operand in &operands[..count] {
                read[operand as usize] = true;
            }
        }
    }
    let mut kept = Vec::new();
    let mut place = vec![u32::MAX; ops.len()];
    for (at, op) in ops.iter().enumerate().filter(|(at, _)| read[*at]) {
        place[at] = kept.len() as u32;
        kept.push(with_operands(op, |operand| place[operand as usize]));
    }
    ScalarProgram {
        inputs: program.inputs,
        ops: kept,
        outputs: outputs.iter().map(|&at| place[at as usize]).collect(),
    }
}

/// Where an operation of the original runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// Reads only early inputs.
    Early,
    /// Reads a late input.
    Late,
}

/// Splits `program` into the operations that read only the inputs for which `early_input` holds
/// and the rest. See the module documentation.
pub fn stage(program: &ScalarProgram, early_input: impl Fn(usize) -> bool) -> StagedProgram {
    let ops = &program.ops;
    let stage_of: Vec<Stage> = {
        let mut stages: Vec<Stage> = Vec::with_capacity(ops.len());
        for op in ops {
            let stage = match *op {
                ScalarOp::Input(index) if early_input(index as usize) => Stage::Early,
                ScalarOp::Input(_) => Stage::Late,
                _ => {
                    let (read, count) = operands(op);
                    if read[..count]
                        .iter()
                        .all(|&operand| stages[operand as usize] == Stage::Early)
                    {
                        Stage::Early
                    } else {
                        Stage::Late
                    }
                }
            };
            stages.push(stage);
        }
        stages
    };

    // What the late program takes from the early stage. A number the early program computed is
    // carried. An input, a constant and a truth value are formed again in the late program: an
    // input and a constant cost nothing, and a truth value is not a number to carry, so its
    // operation runs again on operands that are carried in their turn.
    let mut carried = vec![false; ops.len()];
    let mut again = vec![false; ops.len()];
    let mut pending: Vec<u32> = Vec::new();
    let take = |operand: u32, carried: &mut [bool], again: &mut [bool], pending: &mut Vec<u32>| {
        let at = operand as usize;
        if stage_of[at] == Stage::Late || carried[at] || again[at] {
            return;
        }
        let op = &ops[at];
        if matches!(
            op,
            ScalarOp::Input(_) | ScalarOp::Const(_) | ScalarOp::MaskConst(_)
        ) {
            again[at] = true;
        } else if op.is_mask() {
            again[at] = true;
            pending.push(operand);
        } else {
            carried[at] = true;
        }
    };
    for (at, op) in ops.iter().enumerate() {
        if stage_of[at] == Stage::Late {
            let (read, count) = operands(op);
            for &operand in &read[..count] {
                take(operand, &mut carried, &mut again, &mut pending);
            }
        }
    }
    for &output in &program.outputs {
        take(output, &mut carried, &mut again, &mut pending);
    }
    while let Some(mask) = pending.pop() {
        let (read, count) = operands(&ops[mask as usize]);
        for &operand in &read[..count] {
            take(operand, &mut carried, &mut again, &mut pending);
        }
    }

    // The early program: the early guards, the carried numbers and what they read.
    let mut needed = vec![false; ops.len()];
    for at in (0..ops.len()).rev() {
        let guard = matches!(ops[at], ScalarOp::Guard { .. }) && stage_of[at] == Stage::Early;
        if guard || carried[at] {
            needed[at] = true;
        }
        if needed[at] {
            let (read, count) = operands(&ops[at]);
            for &operand in &read[..count] {
                needed[operand as usize] = true;
            }
        }
    }
    let mut early_at = vec![u32::MAX; ops.len()];
    let mut early_ops = Vec::new();
    let mut early_outputs = Vec::new();
    for (at, op) in ops.iter().enumerate() {
        if !needed[at] {
            continue;
        }
        early_at[at] = early_ops.len() as u32;
        early_ops.push(with_operands(op, |operand| early_at[operand as usize]));
        if carried[at] {
            early_outputs.push(early_at[at]);
        }
    }

    // The late program: the carried numbers as inputs after the original's, then every late
    // operation and every early one formed again, in the original's order.
    let mut late_at = vec![u32::MAX; ops.len()];
    let mut late_ops = Vec::new();
    let mut next_carried = program.inputs as u32;
    for (at, _) in ops.iter().enumerate() {
        if carried[at] {
            late_at[at] = late_ops.len() as u32;
            late_ops.push(ScalarOp::Input(next_carried));
            next_carried += 1;
        }
    }
    for (at, op) in ops.iter().enumerate() {
        if stage_of[at] == Stage::Late || again[at] {
            late_at[at] = late_ops.len() as u32;
            late_ops.push(with_operands(op, |operand| late_at[operand as usize]));
        }
    }
    StagedProgram {
        early: ScalarProgram {
            inputs: program.inputs,
            ops: early_ops,
            outputs: early_outputs,
        },
        late: ScalarProgram {
            inputs: next_carried as usize,
            outputs: program
                .outputs
                .iter()
                .map(|&output| late_at[output as usize])
                .collect(),
            ops: late_ops,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel_program::step_program::{OneCompartmentStep, StepOrder};
    use mantra_model::lanes::recorded::ScalarScratch;

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        }
    }

    /// A step's inputs at `[central, gut, infusion, cl, v, ka]` and `interval`.
    fn inputs(
        steps: &OneCompartmentStep,
        depot: bool,
        values: [f64; 6],
        interval: f64,
        seed: u64,
    ) -> Vec<f64> {
        let mut stream = Stream(seed);
        let mut carrier = |value: f64, constant: bool| {
            let mut out = vec![value];
            for _ in 1..steps.entries() {
                let entry = stream.next();
                out.push(if constant { 0.0 } else { entry });
            }
            out
        };
        let [central, gut, infusion, cl, v, ka] = values;
        let amounts = [
            carrier(central, false),
            carrier(gut, false),
            carrier(infusion, true),
        ]
        .concat();
        let mut parameters = [carrier(cl, false), carrier(v, false)].concat();
        if depot {
            parameters.extend(carrier(ka, false));
        }
        let mut out = steps.rates(&parameters);
        out.push(interval);
        out.extend(amounts);
        out
    }

    /// `[central, gut, infusion, cl, v, ka]` and the interval of each arm the step has.
    const ARMS: [([f64; 6], f64); 5] = [
        ([12.0, 40.0, 0.0, 2.0, 10.0, 1.5], 1.5),
        ([12.0, 40.0, 0.0, 2.0, 10.0, 0.25], 1.5),
        ([12.0, 40.0, 3.0, 2.0, 10.0, 1.5], 0.75),
        ([12.0, 40.0, 3.0, 2.0, 10.0, 1.5], 0.0),
        ([-0.0, 40.0, 0.0, 2.0, 10.0, 1.5], 1.5),
    ];

    /// Runs the staged pair as a caller does: the early program, then the late one on the
    /// inputs followed by what the early one carried.
    fn run_staged(
        staged: &StagedProgram,
        at: &[f64],
        outputs: &mut [f64],
        scratch: &mut ScalarScratch,
    ) -> bool {
        let mut carried = vec![0.0; staged.carried()];
        if !staged.early.evaluate(at, &mut carried, scratch) {
            return false;
        }
        let late: Vec<f64> = at.iter().copied().chain(carried).collect();
        staged.late.evaluate(&late, outputs, scratch)
    }

    /// The staged step is the step: on every arm, at every order, at the recorded point and
    /// away from it, the pair stops where the whole program stops and returns its bits; and the
    /// early program of a step holds its exponentials, the late one none.
    #[test]
    fn a_staged_step_is_the_step_and_its_exponentials_are_early() {
        let mut scratch = ScalarScratch::default();
        let (mut held, mut stopped) = (0, 0);
        for order in [
            StepOrder::First(0),
            StepOrder::First(4),
            StepOrder::Second(3),
        ] {
            for depot in [true, false] {
                let steps = OneCompartmentStep::new(order, depot).unwrap();
                for (arm, &(values, interval)) in ARMS.iter().enumerate() {
                    let at = inputs(&steps, depot, values, interval, 7);
                    let (program, _) = steps.record(&at).unwrap();
                    let staged = stage(&program, |input| input < steps.interval_inputs());
                    let exponentials = |program: &ScalarProgram| {
                        program
                            .ops
                            .iter()
                            .filter(|op| matches!(op, ScalarOp::Exp(_) | ScalarOp::Ln(_)))
                            .count()
                    };
                    assert_eq!(
                        exponentials(&staged.early),
                        exponentials(&program),
                        "{order:?}, arm {arm}: every exponential reads only the rates and the interval"
                    );
                    assert_eq!(exponentials(&staged.late), 0, "{order:?}, arm {arm}");
                    assert_eq!(
                        staged.early.guards() + staged.late.guards(),
                        program.guards(),
                        "{order:?}, arm {arm}: each guard runs once"
                    );
                    for &(other_values, other_interval) in &ARMS {
                        let mut moved = other_values;
                        moved[0] *= 1.0625;
                        moved[4] *= 0.96875;
                        let other = inputs(&steps, depot, moved, other_interval, 11);
                        let mut whole = vec![0.0; steps.outputs()];
                        let mut pair = vec![0.0; steps.outputs()];
                        let whole_held = program.evaluate(&other, &mut whole, &mut scratch);
                        assert_eq!(
                            run_staged(&staged, &other, &mut pair, &mut scratch),
                            whole_held,
                            "{order:?}, arm {arm}: the guards"
                        );
                        if whole_held {
                            assert_eq!(bits(&pair), bits(&whole), "{order:?}, arm {arm}");
                            assert_eq!(
                                bits(&pair),
                                bits(&steps.step(&other)),
                                "{order:?}, arm {arm}"
                            );
                            held += 1;
                        } else {
                            stopped += 1;
                        }
                    }
                }
            }
        }
        assert!(
            held >= 30 && stopped >= 30,
            "{held} held, {stopped} stopped"
        );
    }

    /// A compacted program answers and stops where the program does, with its bits. An operation
    /// is merged with its twin alone: not with one on the same operands in the other order, one of
    /// another kind, `-0.0` with `0.0`, or two guards that expect opposite answers.
    #[test]
    fn a_compacted_program_is_the_program_written_once() {
        use mantra_model::lanes::recorded::{record, Recorded};
        use mantra_model::lanes::{LaneMask, LaneScalar};
        let source = |at: &[Recorded]| {
            let (x, y) = (at[0], at[1]);
            let _unread = (x * y).exp();
            let twice = (x - y).exp() + (x - y).exp();
            let zeros = (x - x) * Recorded::splat(-1.0) + Recorded::splat(-0.0);
            if x.less_than(y).all() {
                return vec![x, x, x];
            }
            let backwards = if y.less_than(x).all() { y - x } else { x };
            vec![twice, backwards, zeros + Recorded::splat(0.0) * x]
        };
        let (program, _) = record(&[3.0, 1.0], source).unwrap();
        let compacted = compact(&program);
        let exponentials = |program: &ScalarProgram| {
            let ops = program.ops.iter();
            ops.filter(|op| matches!(op, ScalarOp::Exp(_))).count()
        };
        assert_eq!((exponentials(&program), exponentials(&compacted)), (3, 1));
        assert_eq!(program.guards(), compacted.guards());
        let mut scratch = ScalarScratch::default();
        for at in [
            [3.0, 1.0],
            [-0.0, -5.0],
            [1.0, 3.0],
            [2.0, 2.0],
            [f64::NAN, 1.0],
        ] {
            let (mut whole, mut once) = ([0.0; 3], [0.0; 3]);
            let held = program.evaluate(&at, &mut whole, &mut scratch);
            assert_eq!(
                held,
                compacted.evaluate(&at, &mut once, &mut scratch),
                "{at:?}"
            );
            if held {
                assert_eq!(bits(&whole), bits(&once), "{at:?}");
            }
        }

        let steps = OneCompartmentStep::new(StepOrder::Second(3), true).unwrap();
        let (values, interval) = ARMS[0];
        let at = inputs(&steps, true, values, interval, 3);
        let (program, recorded) = steps.record(&at).unwrap();
        let compacted = compact(&program);
        assert!(compacted.ops.len() < program.ops.len());
        let mut once = vec![0.0; recorded.len()];
        assert!(compacted.evaluate(&at, &mut once, &mut scratch));
        assert_eq!(bits(&recorded), bits(&once));
    }

    /// Whatever inputs are named early, the pair is the program. Staging by a rule that put an
    /// operation in the wrong stage, or carried a truth value as a number, fails here.
    #[test]
    fn any_choice_of_early_inputs_gives_the_program() {
        let mut scratch = ScalarScratch::default();
        let steps = OneCompartmentStep::new(StepOrder::First(2), true).unwrap();
        let mut compared = 0;
        for (arm, &(values, interval)) in ARMS.iter().enumerate() {
            let at = inputs(&steps, true, values, interval, 3);
            let (program, recorded) = steps.record(&at).unwrap();
            for choice in 0..40u64 {
                let early = |input: usize| match choice {
                    0 => false,
                    1 => true,
                    _ => (choice.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (input % 61)) & 1 == 1,
                };
                let staged = stage(&program, early);
                let mut pair = vec![0.0; steps.outputs()];
                assert!(
                    run_staged(&staged, &at, &mut pair, &mut scratch),
                    "arm {arm}, choice {choice}"
                );
                assert_eq!(bits(&pair), bits(&recorded), "arm {arm}, choice {choice}");
                compared += 1;
            }
            // With no input early, only what is formed from constants alone is.
            let nothing = stage(&program, |_| false);
            assert!(nothing
                .early
                .ops
                .iter()
                .all(|op| !matches!(op, ScalarOp::Input(_) | ScalarOp::Exp(_))));
        }
        assert_eq!(compared, 40 * ARMS.len());
    }
}
