//! The fixed-order elimination against its own matrix, and the planted errors its checks refuse.
use super::*;
use mantra_model::lanes::recorded::ScalarScratch;

fn rows(rows: &[&[usize]]) -> Rows {
    rows.iter().map(|&row| row.into()).collect()
}

/// Six states: a chain with a feedback from its end to its start, and one state all others read.
/// Its elimination fills.
fn feedback() -> Rows {
    rows(&[
        &[0, 4, 5],
        &[0, 1, 5],
        &[1, 2, 5],
        &[2, 3, 5],
        &[3, 4, 5],
        &[0, 2, 5],
    ])
}

/// Entries of a Jacobian over `rows`, of one size and either sign, the diagonal negative.
fn entries(rows: &Rows) -> Vec<f64> {
    let mut entries = Vec::new();
    for (row, columns) in rows.iter().enumerate() {
        for &column in columns.iter() {
            let size = 1.0 + ((7 * row + 3 * column) % 11) as f64 / 3.0;
            let negative = row == column || (row + column) % 3 == 0;
            entries.push(if negative { -size } else { size });
        }
    }
    entries
}

/// The largest residual of `(shift I - J) x = b` for the elimination's `x`, relative to `b`; or
/// the place whose pivot it refused. The product is over `rows` alone, never the elimination's
/// own lists.
fn residual(of: &Elimination, rows: &Rows, jacobian: &[f64], shift: f64) -> Option<f64> {
    let b: Vec<f64> = (0..rows.len()).map(|i| 1.0 + i as f64).collect();
    let (mut w, mut x) = (Vec::new(), b.clone());
    of.factor(jacobian, shift, &mut w).ok()?;
    of.solve(&w, &mut x, &mut Vec::new());
    let mut entry = jacobian.iter();
    let mut worst = 0.0f64;
    for (row, columns) in rows.iter().enumerate() {
        let mut left = shift * x[row] - b[row];
        for &column in columns.iter() {
            left -= entry.next().unwrap() * x[column];
        }
        worst = worst.max(left.abs());
    }
    Some(worst / b.len() as f64)
}

#[test]
fn an_elimination_solves_its_matrix_and_a_wrong_order_or_a_dropped_fill_does_not() {
    let rows = feedback();
    let jacobian = entries(&rows);
    let of = Elimination::of(&rows);
    assert!(of.slots > jacobian.len(), "the case fills nothing");
    for shift in [1e-3, 1.0, 40.0, 1e6] {
        let left = residual(&of, &rows, &jacobian, shift).unwrap();
        assert!(left < 1e-12, "at {shift}: {left:e}");
    }

    let mut wrong_order = Elimination::of(&rows);
    wrong_order.order.swap(1, 4);
    let left = residual(&wrong_order, &rows, &jacobian, 40.0).unwrap();
    assert!(left > 1e-3, "a wrong order entry passes: {left:e}");

    let order = minimum_degree(&rows);
    let whole = filled(&rows, &order);
    let mut dropped = 0;
    for row in 0..rows.len() {
        for &column in &whole[row] {
            if rows[order[row]].contains(&order[column]) {
                continue;
            }
            let mut without = whole.clone();
            without[row].remove(&column);
            let of = Elimination::over(&rows, order.clone(), &without);
            let left = residual(&of, &rows, &jacobian, 40.0).unwrap();
            assert!(left > 1e-9, "without the fill at {row}, {column}: {left:e}");
            dropped += 1;
        }
    }
    assert!(dropped > 0);
}

/// `J11` cancels the shift to its last bits, and an exchange of rows would have solved the matrix:
/// the test refuses the pivot, and the same elimination without the test is wrong in the third
/// digit or worse.
#[test]
fn the_pivot_test_refuses_a_cancelled_pivot_whose_answer_is_wrong() {
    let rows = rows(&[&[0, 1], &[0, 1]]);
    let tiny = 1.0 / (1u64 << 50) as f64;
    let (shift, jacobian) = (1.0, [1.0 - tiny, -1.0, -1.0, 1.0 / 3.0]);
    let of = Elimination::of(&rows);
    assert_eq!(residual(&of, &rows, &jacobian, shift), None);
    let untested = Elimination {
        pivot_floor: 0.0,
        ..Elimination::of(&rows)
    };
    let left = residual(&untested, &rows, &jacobian, shift).unwrap();
    assert!(
        left > 1e-3,
        "the untested pivot does no harm here: {left:e}"
    );
}

/// The second clause: a diagonal entry that vanishes beside what the elimination takes from it.
#[test]
fn a_diagonal_lost_in_its_update_is_refused() {
    let rows = rows(&[&[0, 1], &[0, 1]]);
    let of = Elimination::of(&rows);
    let coupled = |size: f64| [-1.0, -size, size, -1.0];
    assert!(residual(&of, &rows, &coupled(1e2), 1.0).is_some());
    assert_eq!(residual(&of, &rows, &coupled(1e4), 1.0), None);
    assert_eq!(residual(&of, &rows, &[f64::NAN, 1.0, 1.0, -1.0], 1.0), None);
}

/// A hub every state is coupled to is eliminated when it costs nothing.
#[test]
fn a_star_is_eliminated_with_no_fill() {
    let star = rows(&[&[0, 1, 2, 3], &[0, 1], &[0, 2], &[0, 3]]);
    assert_eq!(minimum_degree(&star), [1, 2, 0, 3]);
    assert_eq!(Elimination::of(&star).slots, 10);
}

/// The recorded programs are the plain form's bits at points they were not recorded at, and stop
/// where the plain form refuses a pivot.
#[test]
fn the_recorded_programs_are_the_plain_forms_bits() {
    let rows = feedback();
    let of = Elimination::of(&rows);
    let jacobian = entries(&rows);
    let [factor, solve] = of.programs(&jacobian, 3.0).unwrap();
    let mut scratch = ScalarScratch::default();
    for (scale, shift) in [(1.0, 3.0), (0.37, 1e4), (55.0, 1e-2)] {
        let jacobian: Vec<f64> = jacobian.iter().map(|entry| entry * scale).collect();
        let mut w = Vec::new();
        of.factor(&jacobian, shift, &mut w).unwrap();
        let mut inputs = jacobian;
        inputs.push(shift);
        let mut from_program = vec![0.0; of.slots];
        assert!(factor.evaluate(&inputs, &mut from_program, &mut scratch));
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&w), bits(&from_program));

        let mut r: Vec<f64> = (0..6).map(|i| 0.3 * f64::from(i) - 1.0).collect();
        let mut inputs = w.clone();
        inputs.extend(&r);
        let mut x = vec![0.0; 6];
        assert!(solve.evaluate(&inputs, &mut x, &mut scratch));
        of.solve(&w, &mut r, &mut Vec::new());
        assert_eq!(bits(&r), bits(&x));
    }
    let mut refused = vec![0.0; jacobian.len()];
    refused.push(0.0);
    assert!(!factor.evaluate(&refused, &mut vec![0.0; of.slots], &mut scratch));
    assert!(of.programs(&refused[..jacobian.len()], 0.0).is_none());
}
