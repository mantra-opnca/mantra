//! Every operation a `generic_ode` tape holds, recorded (issue #425) and compared with the walk
//! it was recorded from: at the point recorded, and at every other point of a grid of ordinary
//! and edge values where the program's guards hold. A program that ran where the walk gives
//! other bits, or fails, is the defect this targets; so is a walk that succeeds where the
//! recording was refused for the walk's own error.

use std::collections::BTreeMap;

use crate::lanes::recorded::{RecordingRefusal, ScalarScratch};
use crate::{
    execute_tape_ops_in_range, record_tape, run_every_op, DualNumber, FirstOrderFixed,
    GenericOdeTape, SelectComparison, SemanticId, SpecialUnary, TapeLeaves, TapeOp,
};

/// A tape of `arity` state leaves and one operation on them.
fn tape_of(arity: usize, op: TapeOp) -> GenericOdeTape {
    let ids: Vec<_> = (0..arity)
        .map(|index| SemanticId(format!("s{index}")))
        .collect();
    let mut ops: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(index, id)| TapeOp::State(id.clone(), index))
        .collect();
    ops.push(op);
    GenericOdeTape {
        output_slot: vec![ops.len() - 1],
        ops,
        state_leaves: ids,
        ..GenericOdeTape::default()
    }
}

/// `select(s0 cmp s1, s0 * s2, s1 + s2)`, each branch its own region as the lowering lays it.
fn select_tape(cmp: SelectComparison) -> GenericOdeTape {
    let mut tape = tape_of(3, TapeOp::Multiply(vec![0, 2]));
    tape.ops.push(TapeOp::Add(vec![1, 2]));
    tape.ops.push(TapeOp::Select {
        lhs: 0,
        rhs: 1,
        cmp,
        then_range: 3..4,
        then_value_slot: 3,
        otherwise_range: 4..5,
        otherwise_value_slot: 4,
    });
    tape.select_branch_starts = BTreeMap::from([(3, 5)]);
    tape.output_slot = vec![5];
    tape
}

/// The walk on the `f64` carrier: the output's value and derivatives, or the walk's error.
fn walked<const N: usize>(tape: &GenericOdeTape, state: &[f64]) -> Option<Vec<f64>> {
    // `as_chunks::<{N + 1}>` needs an expression in a const argument, which is not stable.
    #[allow(clippy::chunks_exact_to_as_chunks)]
    let state: Vec<FirstOrderFixed<N>> = state
        .chunks_exact(N + 1)
        .map(|leaf| FirstOrderFixed {
            value: leaf[0],
            derivatives: std::array::from_fn(|coordinate| leaf[1 + coordinate]),
        })
        .collect();
    let mut scratch = vec![<FirstOrderFixed<N> as DualNumber>::constant(0.0, N); tape.ops.len()];
    execute_tape_ops_in_range(
        &tape.ops,
        &tape.select_branch_starts,
        0..tape.ops.len(),
        None,
        N,
        TapeLeaves::Slices {
            fixed: &[],
            random: &[],
            state: &state,
        },
        &mut scratch,
        &mut run_every_op,
    )
    .ok()?;
    let output = scratch[tape.output_slot[0]];
    Some(
        std::iter::once(output.value)
            .chain(output.derivatives)
            .collect(),
    )
}

/// Values a tape meets and the edges of every rule: both zeros, the ends of `asin`'s and
/// `atanh`'s domains, both sides of the binary-unit margin, where the composed `tanh` and
/// `expit` overflow, Box-Cox's switch, ties and integers for `min`, `max` and `pow`.
const VALUES: [f64; 24] = [
    0.0, -0.0, 1.0, -1.0, 0.3, -0.3, 0.5, 2.0, 3.0, -2.0, 1.5, 7.25, 1.0e-3, -1.0e-3, 1.0e-9,
    3.0e-50, 1.0e-200, 6.0e45, 2.0e160, 40.0, -40.0, 400.0, -400.0, 720.0,
];

/// The points of `arity` leaves at `width`: every value for one leaf, and for two or three a
/// spread of pairings that holds each value against itself (ties) and against others.
fn points(arity: usize, width: usize) -> Vec<Vec<f64>> {
    let leaf = |value: f64, salt: usize| {
        let mut entries = vec![value];
        // Derivatives of either sign; every third leaf has none, as a constant has.
        entries.extend((0..width).map(|coordinate| {
            if salt % 3 == 2 {
                0.0
            } else {
                ((salt * 7 + coordinate * 3) % 11) as f64 * 0.25 - 1.25
            }
        }));
        entries
    };
    let count = VALUES.len();
    let tuples: Vec<Vec<usize>> = match arity {
        1 => (0..count).map(|a| vec![a]).collect(),
        2 => (0..count)
            .flat_map(|a| [0, 1, 2, 5, 7, 11].map(|step| vec![a, (a + step) % count]))
            .collect(),
        _ => (0..count)
            .flat_map(|a| {
                [0, 3, 8].map(|step| vec![a, (a + step) % count, (a + 2 * step + 1) % count])
            })
            .collect(),
    };
    tuples
        .into_iter()
        .enumerate()
        .map(|(at, tuple)| {
            tuple
                .into_iter()
                .enumerate()
                .flat_map(|(position, value)| leaf(VALUES[value], at + position))
                .collect()
        })
        .collect()
}

#[derive(Default, Debug)]
struct Tally {
    recorded: usize,
    refused_with_the_walk: usize,
    held_elsewhere: usize,
    stopped: usize,
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn compare<const N: usize>(name: &str, tape: &GenericOdeTape, arity: usize) -> Tally {
    let points = points(arity, N);
    let walks: Vec<_> = points
        .iter()
        .map(|point| walked::<N>(tape, point))
        .collect();
    let mut tally = Tally::default();
    let mut scratch = ScalarScratch::default();
    for (at, point) in points.iter().enumerate() {
        let (program, returned) = match record_tape(tape, N, &[], &[], point) {
            Ok(recorded) => recorded,
            Err(RecordingRefusal::Source(reason)) => {
                assert!(
                    walks[at].is_none(),
                    "{name} at {point:?}: refused ({reason}) where the walk has a value"
                );
                tally.refused_with_the_walk += 1;
                continue;
            }
            Err(other) => panic!("{name} at {point:?}: {other}"),
        };
        let expected = walks[at]
            .as_ref()
            .unwrap_or_else(|| panic!("{name} at {point:?}: recorded where the walk fails"));
        assert_eq!(bits(&returned), bits(expected), "{name} at {point:?}");
        tally.recorded += 1;
        let mut outputs = vec![0.0; program.outputs.len()];
        for (other, inputs) in points.iter().enumerate() {
            if !program.evaluate(inputs, &mut outputs, &mut scratch) {
                assert_ne!(other, at, "{name} at {point:?}: stopped at its own point");
                tally.stopped += 1;
                continue;
            }
            let expected = walks[other].as_ref().unwrap_or_else(|| {
                panic!("{name} recorded at {point:?} ran at {inputs:?}, where the walk fails")
            });
            assert_eq!(
                bits(&outputs),
                bits(expected),
                "{name} recorded at {point:?}, run at {inputs:?}"
            );
            tally.held_elsewhere += usize::from(other != at);
        }
    }
    tally
}

#[test]
fn every_tape_operation_recorded_is_the_walk_to_the_bit() {
    let unary: Vec<(&str, TapeOp)> = vec![
        ("exp", TapeOp::Exp(0)),
        ("log", TapeOp::Log(0)),
        ("sin", TapeOp::Sin(0)),
        ("cos", TapeOp::Cos(0)),
        ("tan", TapeOp::Tan(0)),
        ("asin", TapeOp::Asin(0)),
        ("acos", TapeOp::Acos(0)),
        ("atan", TapeOp::Atan(0)),
        ("sinh", TapeOp::Sinh(0)),
        ("cosh", TapeOp::Cosh(0)),
        ("tanh", TapeOp::Tanh(0)),
        ("asinh", TapeOp::Asinh(0)),
        ("acosh", TapeOp::Acosh(0)),
        ("atanh", TapeOp::Atanh(0)),
        ("logit", TapeOp::Logit(0)),
        ("expit", TapeOp::Expit(0)),
        ("lgamma", TapeOp::Lgamma(0)),
        ("digamma", TapeOp::Digamma(0)),
        ("log1p", TapeOp::Special(0, SpecialUnary::Log1p)),
        ("expm1", TapeOp::Special(0, SpecialUnary::Expm1)),
        ("erf", TapeOp::Special(0, SpecialUnary::Erf)),
        ("log_ndtr", TapeOp::Special(0, SpecialUnary::LogNdtr)),
        ("trigamma", TapeOp::Special(0, SpecialUnary::Trigamma)),
        ("stable tanh", TapeOp::Special(0, SpecialUnary::Tanh)),
        (
            "stable softplus",
            TapeOp::Special(0, SpecialUnary::Softplus),
        ),
        ("stable expit", TapeOp::Special(0, SpecialUnary::Expit)),
        ("sqrt", TapeOp::Sqrt(0)),
        ("abs", TapeOp::Abs(0)),
        ("negate", TapeOp::Negate(0)),
        ("softplus", TapeOp::Softplus(0)),
        ("relu", TapeOp::Relu(0)),
    ];
    let binary: Vec<(&str, TapeOp)> = vec![
        ("add", TapeOp::Add(vec![0, 1])),
        ("subtract", TapeOp::Subtract(0, 1)),
        ("multiply", TapeOp::Multiply(vec![0, 1])),
        ("divide", TapeOp::Divide(0, 1)),
        ("pow", TapeOp::Pow(0, 1)),
        ("min", TapeOp::Min(0, 1)),
        ("max", TapeOp::Max(0, 1)),
        ("box_cox", TapeOp::BoxCox(0, 1)),
    ];
    let mut cases: Vec<(String, GenericOdeTape, usize)> = unary
        .into_iter()
        .map(|(name, op)| (name.to_string(), tape_of(1, op), 1))
        .chain(
            binary
                .into_iter()
                .map(|(name, op)| (name.to_string(), tape_of(2, op), 2)),
        )
        .collect();
    for cmp in [
        SelectComparison::Eq,
        SelectComparison::Gt,
        SelectComparison::Ge,
    ] {
        cases.push((format!("select {cmp:?}"), select_tape(cmp), 3));
    }
    // An operation whose decisions are guards holds at points other than its own. A branch
    // that reads a value (a power at a base that is not positive, a square root or a gamma
    // function outside the binary-unit margin) pins it, and holds where that value recurs.
    for (name, tape, arity) in &cases {
        for (width, tally) in [
            (0, compare::<0>(name, tape, *arity)),
            (3, compare::<3>(name, tape, *arity)),
        ] {
            println!("{name} at width {width}: {tally:?}");
            assert!(tally.recorded > 0, "{name}: nothing recorded");
            assert!(
                tally.held_elsewhere > 0,
                "{name} at width {width}: no program held at another point"
            );
        }
    }
}
