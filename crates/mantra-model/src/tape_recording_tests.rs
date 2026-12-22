//! Every operation a `generic_ode` tape holds, recorded (issue #425) and compared with the walk
//! it was recorded from, on every carrier a solve records (first and second order fixed, third
//! and fourth order dense and graded): at the point recorded, and at every other point of a grid
//! of ordinary and edge values where the program's guards hold. A program that ran where the walk gives
//! other bits, or fails, is the defect this targets; so is a walk that succeeds where the
//! recording was refused for the walk's own error.

use std::collections::BTreeMap;

use crate::lanes::recorded::{RecordingRefusal, ScalarProgram, ScalarScratch};
use crate::{
    execute_tape_ops_in_range, record_tape, record_tape_higher_order, run_every_op,
    with_graded_literals, DualNumber, FirstOrderFixed, GenericOdeTape, GradingPolicy,
    HigherOrderDual, HigherOrderShape, LinearAlgebraFunction, LinearAlgebraShape, SecondOrderFixed,
    SelectComparison, SemanticId, SpecialUnary, TapeLeaves, TapeOp,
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

/// Each `linear_algebra` function over the three state leaves: 2x2 matrices, and a 3x3
/// circulant solve whose pivot rows change across the grid.
fn linear_algebra_ops() -> Vec<(String, TapeOp)> {
    let op = |function,
              n,
              matrix: Vec<usize>,
              vector: Vec<usize>,
              index,
              cell: Option<(usize, usize)>| {
        TapeOp::LinearAlgebra {
            shape: LinearAlgebraShape {
                function,
                n,
                index,
                row: cell.map(|(row, _)| row),
                col: cell.map(|(_, col)| col),
            },
            matrix,
            vector,
        }
    };
    vec![
        (
            "linear_algebra solve".into(),
            op(
                LinearAlgebraFunction::Solve,
                2,
                vec![0, 1, 2, 0],
                vec![1, 2],
                Some(1),
                None,
            ),
        ),
        (
            "linear_algebra det".into(),
            op(
                LinearAlgebraFunction::Det,
                2,
                vec![0, 1, 1, 2],
                vec![],
                None,
                None,
            ),
        ),
        (
            "linear_algebra inverse_entry".into(),
            op(
                LinearAlgebraFunction::InverseEntry,
                2,
                vec![0, 1, 2, 0],
                vec![],
                None,
                Some((0, 1)),
            ),
        ),
        (
            "linear_algebra quad_form".into(),
            op(
                LinearAlgebraFunction::QuadForm,
                2,
                vec![0, 1, 1, 2],
                vec![0, 2],
                None,
                None,
            ),
        ),
        (
            "linear_algebra solve 3x3".into(),
            op(
                LinearAlgebraFunction::Solve,
                3,
                vec![0, 1, 2, 1, 2, 0, 2, 0, 1],
                vec![2, 1, 0],
                Some(2),
                None,
            ),
        ),
    ]
}

/// The tape walked over `state` on a carrier: the output, or `None` for the walk's error.
fn walk_on<T: DualNumber + Clone>(tape: &GenericOdeTape, width: usize, state: &[T]) -> Option<T> {
    let mut scratch = vec![T::constant(0.0, width); tape.ops.len()];
    execute_tape_ops_in_range(
        &tape.ops,
        &tape.select_branch_starts,
        0..tape.ops.len(),
        None,
        width,
        TapeLeaves::Slices {
            fixed: &[],
            random: &[],
            state,
        },
        &mut scratch,
        &mut run_every_op,
    )
    .ok()?;
    Some(scratch[tape.output_slot[0]].clone())
}

/// The walk on the second-order `f64` carrier: the output's entries, or the walk's error.
fn walked_second_order<const N: usize>(tape: &GenericOdeTape, state: &[f64]) -> Option<Vec<f64>> {
    // `as_chunks` needs an expression in a const argument, which is not stable.
    #[allow(clippy::chunks_exact_to_as_chunks)]
    let state: Vec<SecondOrderFixed<N>> = state
        .chunks_exact(1 + N + N * N)
        .map(|leaf| SecondOrderFixed {
            value: leaf[0],
            gradient: std::array::from_fn(|i| leaf[1 + i]),
            hessian: std::array::from_fn(|i| std::array::from_fn(|j| leaf[1 + N + i * N + j])),
        })
        .collect();
    let output = walk_on(tape, N, &state)?;
    Some(
        std::iter::once(output.value)
            .chain(output.gradient)
            .chain(output.hessian.into_iter().flatten())
            .collect(),
    )
}

/// The walk on the first-order `f64` carrier: the output's value and derivatives, or the walk's
/// error.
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
    points_of(arity, |value, salt| {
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
    })
}

/// [`points`] with second derivatives too: a symmetric matrix, row by row.
fn second_order_points(arity: usize, width: usize) -> Vec<Vec<f64>> {
    points_of(arity, |value, salt| {
        let constant = salt % 3 == 2;
        let mut entries = vec![value];
        entries.extend((0..width).map(|coordinate| {
            if constant {
                0.0
            } else {
                ((salt * 7 + coordinate * 3) % 11) as f64 * 0.25 - 1.25
            }
        }));
        for i in 0..width {
            entries.extend((0..width).map(|j| {
                if constant {
                    0.0
                } else {
                    ((salt * 5 + (i + j) * 3 + i * j) % 9) as f64 * 0.25 - 1.0
                }
            }));
        }
        entries
    })
}

/// A third- or fourth-order leaf over two coordinates: one coordinate seeded through `order`
/// along a direction in the other, with chart derivatives of either sign, so every retained
/// slot of every tensor is filled; every third leaf a constant.
fn higher_order_leaf(
    value: f64,
    salt: usize,
    order: u8,
    policy: GradingPolicy,
    theta: usize,
) -> HigherOrderDual {
    if salt % 3 == 2 {
        return HigherOrderDual::constant_through_order_graded(value, 2, order, theta, policy);
    }
    let outer = std::array::from_fn(|k| ((salt * 7 + k * 5) % 11) as f64 * 0.25 - 1.25);
    HigherOrderDual::seeded_coordinate_through_order(
        value,
        2,
        order,
        theta,
        policy,
        salt % 2,
        outer,
        Some(((salt + 1) % 2, 0.5 + (salt % 4) as f64 * 0.25)),
    )
}

/// Which of [`VALUES`] each leaf of each point takes.
fn tuples(arity: usize) -> Vec<Vec<usize>> {
    let count = VALUES.len();
    match arity {
        1 => (0..count).map(|a| vec![a]).collect(),
        2 => (0..count)
            .flat_map(|a| [0, 1, 2, 5, 7, 11].map(|step| vec![a, (a + step) % count]))
            .collect(),
        _ => (0..count)
            .flat_map(|a| {
                [0, 3, 8].map(|step| vec![a, (a + step) % count, (a + 2 * step + 1) % count])
            })
            .collect(),
    }
}

fn points_of(arity: usize, leaf: impl Fn(f64, usize) -> Vec<f64>) -> Vec<Vec<f64>> {
    tuples(arity)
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
    compare_on(
        name,
        &points(arity, N),
        |point| walked::<N>(tape, point),
        |point| record_tape(tape, 1, N, &[], &[], point).map(|(p, r)| (p, Some(r))),
    )
}

fn compare_second_order<const N: usize>(name: &str, tape: &GenericOdeTape, arity: usize) -> Tally {
    compare_on(
        name,
        &second_order_points(arity, N),
        |point| walked_second_order::<N>(tape, point),
        |point| record_tape(tape, 2, N, &[], &[], point).map(|(p, r)| (p, Some(r))),
    )
}

/// The third- or fourth-order carrier over two coordinates, `theta` of them theta-typed under
/// `policy`, with the literals a closure builds its pass under.
fn compare_higher_order(
    name: &str,
    tape: &GenericOdeTape,
    arity: usize,
    order: u8,
    policy: GradingPolicy,
    theta: usize,
) -> Tally {
    let literals: &[(usize, usize)] = if theta == 0 { &[] } else { &[(2, theta)] };
    with_graded_literals(policy, literals, || {
        // Each point as its leaves, and as their entries one after another.
        let mut shapes_of = Vec::new();
        let mut point_leaves = Vec::new();
        let mut point_entries = Vec::new();
        for (at, tuple) in tuples(arity).into_iter().enumerate() {
            let leaves: Vec<HigherOrderDual> = tuple
                .into_iter()
                .enumerate()
                .map(|(position, value)| {
                    higher_order_leaf(VALUES[value], at + position, order, policy, theta)
                })
                .collect();
            let mut entries = Vec::new();
            for leaf in &leaves {
                leaf.push_entries(&mut entries);
            }
            shapes_of.push(
                leaves
                    .iter()
                    .map(HigherOrderDual::shape)
                    .collect::<Vec<_>>(),
            );
            point_leaves.push(leaves);
            point_entries.push(entries);
        }
        let by_entries: std::collections::HashMap<Vec<u64>, usize> = point_entries
            .iter()
            .enumerate()
            .map(|(at, entries)| (bits(entries), at))
            .collect();
        compare_on(
            name,
            &point_entries,
            |point| {
                let at = by_entries[&bits(point)];
                let output = walk_on(tape, 2, &point_leaves[at])?;
                let mut entries = Vec::new();
                output.push_entries(&mut entries);
                Some(entries)
            },
            |point| {
                let at = by_entries[&bits(point)];
                let shapes: &[HigherOrderShape] = &shapes_of[at];
                record_tape_higher_order(tape, shapes, point).map(|(program, _)| (program, None))
            },
        )
    })
}

/// Records at each point and runs each recording at every point, against the walk.
fn compare_on(
    name: &str,
    points: &[Vec<f64>],
    walk: impl Fn(&[f64]) -> Option<Vec<f64>>,
    record: impl Fn(&[f64]) -> Result<(ScalarProgram, Option<Vec<f64>>), RecordingRefusal>,
) -> Tally {
    let walks: Vec<_> = points.iter().map(|point| walk(point)).collect();
    let mut tally = Tally::default();
    let mut scratch = ScalarScratch::default();
    for (at, point) in points.iter().enumerate() {
        let (program, returned) = match record(point) {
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
        if let Some(returned) = returned {
            assert_eq!(bits(&returned), bits(expected), "{name} at {point:?}");
        }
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
        ("log1p_exp", TapeOp::Log1pExp(0)),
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
    // Issue #433: elimination's pivot order and singular test are guards, so a program holds
    // wherever the pivots fall as recorded; the grid's ties and zeros give singular matrices,
    // which the walk refuses and the recording with it.
    for (name, op) in linear_algebra_ops() {
        cases.push((name, tape_of(3, op), 3));
    }
    // An operation whose decisions are guards holds at points other than its own. A branch
    // that reads a value (a power at a base that is not positive, a square root or a gamma
    // function outside the binary-unit margin) pins it, and holds where that value recurs.
    for (name, tape, arity) in &cases {
        for (carrier, tally) in [
            ("first order, width 0", compare::<0>(name, tape, *arity)),
            ("first order, width 3", compare::<3>(name, tape, *arity)),
            (
                "second order, width 0",
                compare_second_order::<0>(name, tape, *arity),
            ),
            (
                "second order, width 3",
                compare_second_order::<3>(name, tape, *arity),
            ),
            (
                "fourth order, dense",
                compare_higher_order(name, tape, *arity, 4, GradingPolicy::Dense, 0),
            ),
            (
                "third order, dense",
                compare_higher_order(name, tape, *arity, 3, GradingPolicy::Dense, 0),
            ),
            (
                "fourth order, graded",
                compare_higher_order(name, tape, *arity, 4, GradingPolicy::Hessian, 1),
            ),
            (
                "third order, graded",
                compare_higher_order(name, tape, *arity, 3, GradingPolicy::Gradient, 1),
            ),
        ] {
            println!("{name} on the {carrier} carrier: {tally:?}");
            assert!(
                tally.recorded > 0,
                "{name} on the {carrier} carrier: nothing recorded"
            );
            assert!(
                tally.held_elsewhere > 0,
                "{name} on the {carrier} carrier: no program held at another point"
            );
        }
    }
}

/// A rectifier, a maximum and a minimum recorded on one side of their kink run on the other and at
/// the kink itself, to the walk's bits (issue #448): the recording holds one guard, on the result
/// being finite. Fails where the arm taken is guarded, or where the tie takes either arm's value.
#[test]
fn a_recorded_extremum_holds_on_both_sides_of_its_kink() {
    for (name, op) in [
        ("relu", TapeOp::Relu(0)),
        ("max", TapeOp::Max(0, 1)),
        ("min", TapeOp::Min(0, 1)),
    ] {
        let tape = tape_of(2, op);
        let point = |x: f64| vec![x, 1.0, 0.25, 0.0, 0.5, -3.0];
        let (program, _) = record_tape(&tape, 1, 2, &[], &[], &point(1.5)).unwrap();
        let (at_kink, _) = record_tape(&tape, 1, 2, &[], &[], &point(0.0)).unwrap();
        assert_eq!(program.ops, at_kink.ops, "{name}");
        let mut outputs = vec![0.0; program.outputs.len()];
        for x in [1.5, -1.5, 0.0, -0.0] {
            assert!(
                program.evaluate(&point(x), &mut outputs, &mut ScalarScratch::default()),
                "{name} at {x}"
            );
            let walk = walked::<2>(&tape, &point(x)).unwrap();
            assert_eq!(bits(&outputs), bits(&walk), "{name} at {x}");
        }
        let above = {
            assert!(program.evaluate(&point(1.5), &mut outputs, &mut ScalarScratch::default()));
            outputs.clone()
        };
        assert!(program.evaluate(&point(-1.5), &mut outputs, &mut ScalarScratch::default()));
        assert_ne!(above, outputs, "{name}: the two sides differ");
    }
}

/// A `select` of arithmetic arms, recorded on one side of its condition, runs on the other and
/// at the tie (issue #448: a rectifier of the time reads its side of a moving switch so). One with
/// a logarithm in an arm is still a guard, and one whose untaken arm divides by zero records the
/// arm it takes.
#[test]
fn a_recorded_select_holds_on_both_sides_where_both_arms_have_a_value() {
    let point = |x: f64| vec![x, 1.0, 0.25, 0.5, 0.0, 1.0, 2.0, -3.0, 0.5];
    let mut outputs = vec![0.0; 3];
    for cmp in [
        SelectComparison::Eq,
        SelectComparison::Gt,
        SelectComparison::Ge,
    ] {
        let tape = select_tape(cmp);
        let (program, _) = record_tape(&tape, 1, 2, &[], &[], &point(1.5)).unwrap();
        for x in [1.5, -1.5, 0.5] {
            assert!(
                program.evaluate(&point(x), &mut outputs, &mut ScalarScratch::default()),
                "{cmp:?} at {x}"
            );
            let walk = walked::<2>(&tape, &point(x)).unwrap();
            assert_eq!(bits(&outputs), bits(&walk), "{cmp:?} at {x}");
        }
    }
    let mut guarded = select_tape(SelectComparison::Gt);
    guarded.ops[3] = TapeOp::Log(0);
    let (program, _) = record_tape(&guarded, 1, 2, &[], &[], &point(1.5)).unwrap();
    assert!(!program.evaluate(&point(-1.5), &mut outputs, &mut ScalarScratch::default()));
    // `select(s0 > s1, s2 / s0, s1 + s2)` with `s0 = 0`: `s2 / 0` is not taken and not an error.
    guarded.ops[3] = TapeOp::Divide(2, 0);
    let (at_zero, returned) = record_tape(&guarded, 1, 2, &[], &[], &point(0.0)).unwrap();
    let walk = walked::<2>(&guarded, &point(0.0)).unwrap();
    assert_eq!(bits(&returned), bits(&walk));
    assert!(at_zero.evaluate(&point(0.0), &mut outputs, &mut ScalarScratch::default()));
    assert_eq!(bits(&outputs), bits(&walk));
    let (beside, _) = record_tape(&guarded, 1, 2, &[], &[], &point(1.5)).unwrap();
    assert!(beside.evaluate(&point(-1.5), &mut outputs, &mut ScalarScratch::default()));
    assert!(!beside.evaluate(&point(0.0), &mut outputs, &mut ScalarScratch::default()));
}
