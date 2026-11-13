//! The chart of a covariance with one interior cell held (issue #209): a bijection of the free
//! log-Cholesky coordinates onto the slice `{Omega SPD : Omega_ij = c}`, with exact derivatives.

#![allow(clippy::needless_range_loop)]

use std::sync::Arc;

use mantra_manifolds::{CholeskyPattern, HeldCell, SpdPoint};
use mantra_types::math;

const MATRIX: [[f64; 3]; 3] = [[0.40, 0.12, 0.05], [0.12, 0.25, -0.03], [0.05, -0.03, 0.18]];

fn matrix() -> Vec<Vec<f64>> {
    MATRIX.iter().map(|row| row.to_vec()).collect()
}

fn pattern(cells: &[(usize, usize)], matrix: &[Vec<f64>]) -> Arc<CholeskyPattern> {
    let cells: Vec<HeldCell> = cells
        .iter()
        .map(|&(i, j)| HeldCell::covariance(i, j, matrix[i][j]))
        .collect();
    Arc::new(
        CholeskyPattern::dense(matrix.len())
            .with_held_cells(&cells)
            .unwrap(),
    )
}

fn point(cells: &[(usize, usize)]) -> SpdPoint {
    let m = matrix();
    SpdPoint::new(m.clone())
        .unwrap()
        .with_pattern(pattern(cells, &m))
        .unwrap()
}

#[test]
#[allow(clippy::needless_range_loop)]
fn the_held_coordinate_leaves_the_free_ones_and_the_point_reads_back() {
    let held = point(&[(2, 0)]);
    assert_eq!(held.coordinate_count(), 5);
    let coordinates = held.coordinates().unwrap();
    assert_eq!(coordinates.len(), 5);
    let pattern = held.pattern().unwrap();
    let back = SpdPoint::from_pattern_coordinates(pattern, &coordinates).unwrap();
    assert_eq!(
        back.matrix()[2][0],
        MATRIX[2][0],
        "the held number to the bit"
    );
    assert_eq!(back.matrix()[0][2], MATRIX[2][0]);
    for a in 0..3 {
        for b in 0..3 {
            assert!((back.matrix()[a][b] - MATRIX[a][b]).abs() < 1e-14);
        }
    }
}

#[test]
fn two_by_two_closed_form() {
    let m = vec![vec![0.5, 0.2], vec![0.2, 0.4]];
    let pattern = pattern(&[(1, 0)], &m);
    // Coordinates: ln L00, ln L11. L10 = c / L00.
    let (l00, l11): (f64, f64) = (0.9, 0.7);
    let point =
        SpdPoint::from_pattern_coordinates(&pattern, &[math::ln(l00), math::ln(l11)]).unwrap();
    assert_eq!(point.lower()[1][0], 0.2 / l00);
    assert_eq!(point.matrix()[1][0], 0.2);
    assert!((point.matrix()[0][0] - l00 * l00).abs() < 1e-15);
    let l10 = 0.2 / l00;
    assert!((point.matrix()[1][1] - (l10 * l10 + l11 * l11)).abs() < 1e-15);
}

#[test]
fn every_free_move_stays_on_the_slice_and_positive_definite() {
    let held = point(&[(2, 0)]);
    let pattern = Arc::clone(held.pattern().unwrap());
    let base = held.coordinates().unwrap();
    // A deterministic spread of moves, large ones included.
    for step in 0..200 {
        let moved: Vec<f64> = base
            .iter()
            .enumerate()
            .map(|(c, x)| x + 3.0 * (((step * 7 + c * 13) % 19) as f64 / 9.0 - 1.0))
            .collect();
        let point = SpdPoint::from_pattern_coordinates(&pattern, &moved).unwrap();
        assert_eq!(point.matrix()[2][0], MATRIX[2][0]);
        let product = mantra_model::covariance_from_lower(point.lower());
        assert!(
            (product[2][0] - MATRIX[2][0]).abs() <= 1e-12 * (product[0][0] * product[2][2]).sqrt()
        );
        assert!(mantra_model::cholesky(point.matrix()).is_ok());
    }
}

fn central<F: Fn(&[f64]) -> Vec<f64>>(f: F, x: &[f64], c: usize, h: f64) -> Vec<f64> {
    let (mut up, mut down) = (x.to_vec(), x.to_vec());
    up[c] += h;
    down[c] -= h;
    f(&up)
        .iter()
        .zip(f(&down))
        .map(|(a, b)| (a - b) / (2.0 * h))
        .collect()
}

#[test]
fn the_jacobian_and_hessian_match_finite_differences_of_the_chart() {
    for cells in [
        vec![(2, 0)],
        vec![(1, 0)],
        vec![(2, 1)],
        vec![(2, 0), (2, 1)],
    ] {
        let held = point(&cells);
        let pattern = Arc::clone(held.pattern().unwrap());
        let x = held.coordinates().unwrap();
        let natural = |coordinates: &[f64]| -> Vec<f64> {
            SpdPoint::from_pattern_coordinates(&pattern, coordinates)
                .unwrap()
                .natural_lower_triangle_and_coordinate_jacobian()
                .unwrap()
                .0
        };
        let jacobian_of = |coordinates: &[f64]| -> Vec<Vec<f64>> {
            SpdPoint::from_pattern_coordinates(&pattern, coordinates)
                .unwrap()
                .natural_lower_triangle_and_coordinate_jacobian()
                .unwrap()
                .1
        };
        let (_, jacobian) = held
            .natural_lower_triangle_and_coordinate_jacobian()
            .unwrap();
        let (_, hessians) = held
            .natural_lower_triangle_second_coordinate_derivatives()
            .unwrap();
        assert_eq!(jacobian.len(), 6);
        for c in 0..x.len() {
            let numeric = central(natural, &x, c, 1e-6);
            for (row, value) in numeric.iter().enumerate() {
                assert!(
                    (jacobian[row][c] - value).abs() < 1e-8,
                    "cells {cells:?} d natural[{row}] / d theta_{c}: {} vs {value}",
                    jacobian[row][c]
                );
            }
            // Hessian row of coordinate c: the derivative of the analytic Jacobian's column.
            for row in 0..6 {
                let flat = |coordinates: &[f64]| -> Vec<f64> {
                    jacobian_of(coordinates).iter().map(|r| r[c]).collect()
                };
                for e in 0..x.len() {
                    let numeric = central(flat, &x, e, 1e-6)[row];
                    assert!(
                        (hessians[row][c][e] - numeric).abs() < 1e-7,
                        "cells {cells:?} d2 natural[{row}] / d theta_{c} d theta_{e}"
                    );
                }
            }
        }
        // The held cells' rows are exactly zero.
        let mut row = 0;
        for a in 0..3 {
            for b in 0..=a {
                if cells.contains(&(a, b)) {
                    assert!(jacobian[row].iter().all(|v| *v == 0.0));
                    assert!(hessians[row].iter().flatten().all(|v| *v == 0.0));
                }
                row += 1;
            }
        }
    }
}

#[test]
fn a_cell_is_refused_where_it_is_not_an_interior_one_of_a_group() {
    let cell = HeldCell::covariance;
    let dense = CholeskyPattern::dense(3);
    assert!(dense.clone().with_held_cells(&[cell(1, 1, 0.1)]).is_err());
    assert!(dense.clone().with_held_cells(&[cell(3, 0, 0.1)]).is_err());
    assert!(dense
        .clone()
        .with_held_cells(&[cell(1, 0, f64::NAN)])
        .is_err());
    assert!(dense
        .clone()
        .with_held_cells(&[cell(1, 0, 0.1), cell(0, 1, 0.2)])
        .is_err());
    let split = CholeskyPattern::block_diagonal(3, &[vec![0, 1], vec![2]]).unwrap();
    assert!(split.clone().with_held_cells(&[cell(2, 0, 0.0)]).is_err());
    assert!(split.with_held_cells(&[cell(1, 0, 0.1)]).is_ok());
    // A point off the slice is refused.
    let off = SpdPoint::new(matrix()).unwrap();
    let wrong = Arc::new(dense.with_held_cells(&[cell(2, 0, 0.5)]).unwrap());
    assert!(off.with_pattern(wrong).is_err());
}

#[test]
fn the_slice_does_not_depend_on_which_entry_is_solved() {
    // The same covariance with effects 0 and 2 swapped: a different dependent entry, the same
    // slice, so a point of one is a point of the other.
    let m = matrix();
    let permuted: Vec<Vec<f64>> = [2usize, 1, 0]
        .iter()
        .map(|&a| [2usize, 1, 0].iter().map(|&b| m[a][b]).collect())
        .collect();
    let a = SpdPoint::new(m.clone())
        .unwrap()
        .with_pattern(pattern(&[(2, 0)], &m))
        .unwrap();
    let b = SpdPoint::new(permuted.clone())
        .unwrap()
        .with_pattern(pattern(&[(2, 0)], &permuted))
        .unwrap();
    let moved = |p: &SpdPoint| {
        let mut x = p.coordinates().unwrap();
        x[0] += 0.05;
        SpdPoint::from_pattern_coordinates(p.pattern().unwrap(), &x).unwrap()
    };
    // Both stay on the slice after a move, with the held number untouched.
    assert_eq!(moved(&a).matrix()[2][0], m[2][0]);
    assert_eq!(moved(&b).matrix()[2][0], m[0][2]);
}

/// The factor's values alone are the values of its jets, entry for entry to a few rounding units
/// (the jets carry the held entry's solve in their own order), the held cell's entry solved so that `(L L^T)_ij` is the held number; a coordinate vector of the wrong length is refused.
#[test]
fn factor_values_are_the_jets_values() {
    let pattern = pattern(&[(1, 0), (2, 1)], &matrix());
    let coordinates: Vec<f64> = (0..pattern.coordinate_count())
        .map(|k| 0.3 * k as f64 - 0.4)
        .collect();
    let values = pattern.factor_values(&coordinates).unwrap();
    let jets = pattern.factor_jets(&coordinates, false).unwrap();
    for (row, jet_row) in values.iter().zip(&jets.lower) {
        for (value, jet) in row.iter().zip(jet_row) {
            assert!(
                (value - jet).abs() <= 4.0 * f64::EPSILON * jet.abs(),
                "{value} {jet}"
            );
        }
    }
    let cell = |i: usize, j: usize| (0..=j).map(|k| values[i][k] * values[j][k]).sum::<f64>();
    assert!((cell(1, 0) - MATRIX[1][0]).abs() <= 1e-15, "{}", cell(1, 0));
    assert!((cell(2, 1) - MATRIX[2][1]).abs() <= 1e-15, "{}", cell(2, 1));
    let message = pattern
        .factor_values(&coordinates[1..])
        .unwrap_err()
        .to_string();
    assert!(message.contains("coordinate count mismatch"), "{message}");
}
