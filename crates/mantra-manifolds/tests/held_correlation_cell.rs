//! The chart of a covariance with one correlation held (issue #325): the factor entry of the
//! group's first column solved from the rest of its row, a bijection of the free coordinates
//! onto `{Omega SPD : Corr(i, j) = rho}`, with exact derivatives; and every pair the chart does
//! not cover is refused by name.

#![allow(clippy::needless_range_loop)]

use std::sync::Arc;

use mantra_manifolds::{CholeskyPattern, HeldCell, SpdPoint};

const MATRIX: [[f64; 3]; 3] = [[0.40, 0.12, 0.05], [0.12, 0.25, -0.03], [0.05, -0.03, 0.18]];

fn matrix() -> Vec<Vec<f64>> {
    MATRIX.iter().map(|row| row.to_vec()).collect()
}

fn correlation(m: &[Vec<f64>], i: usize, j: usize) -> f64 {
    m[i][j] / (m[i][i] * m[j][j]).sqrt()
}

fn point(cells: &[(usize, usize)]) -> SpdPoint {
    let m = matrix();
    let cells: Vec<HeldCell> = cells
        .iter()
        .map(|&(i, j)| HeldCell::correlation(i, j, correlation(&m, i, j)))
        .collect();
    let pattern = Arc::new(CholeskyPattern::dense(3).with_held_cells(&cells).unwrap());
    SpdPoint::new(m).unwrap().with_pattern(pattern).unwrap()
}

#[test]
fn the_held_coordinate_leaves_the_free_ones_and_the_point_reads_back() {
    for cells in [vec![(1, 0)], vec![(2, 0)], vec![(1, 0), (2, 0)]] {
        let held = point(&cells);
        assert_eq!(held.coordinate_count(), 6 - cells.len());
        let coordinates = held.coordinates().unwrap();
        let back =
            SpdPoint::from_pattern_coordinates(held.pattern().unwrap(), &coordinates).unwrap();
        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (back.matrix()[a][b] - MATRIX[a][b]).abs() < 1e-14,
                    "cells {cells:?}: ({a}, {b})"
                );
            }
        }
    }
}

#[test]
fn two_by_two_closed_form() {
    // L10 = t sqrt(L11^2) = t L11 with t = rho / sqrt(1 - rho^2): the cosine of the rows.
    let rho = 0.6;
    let pattern = Arc::new(
        CholeskyPattern::dense(2)
            .with_held_cells(&[HeldCell::correlation(1, 0, rho)])
            .unwrap(),
    );
    let (l00, l11): (f64, f64) = (0.9, 0.7);
    let point = SpdPoint::from_pattern_coordinates(
        &pattern,
        &[mantra_types::math::ln(l00), mantra_types::math::ln(l11)],
    )
    .unwrap();
    let t = rho / (1.0f64 - rho * rho).sqrt();
    assert!((point.lower()[1][0] - t * l11).abs() < 1e-15);
    assert!((correlation(point.matrix(), 1, 0) - rho).abs() < 1e-15);
    assert!((point.matrix()[0][0] - l00 * l00).abs() < 1e-15);
}

#[test]
fn every_free_move_keeps_the_correlation_and_stays_positive_definite() {
    // The slice is covered whole: the variances move by orders of magnitude, the correlation is
    // the declared one, and nothing leaves the cone.
    let held = point(&[(1, 0), (2, 0)]);
    let pattern = Arc::clone(held.pattern().unwrap());
    let base = held.coordinates().unwrap();
    let m = matrix();
    for step in 0..200 {
        let moved: Vec<f64> = base
            .iter()
            .enumerate()
            .map(|(c, x)| x + 3.0 * (((step * 7 + c * 13) % 19) as f64 / 9.0 - 1.0))
            .collect();
        let point = SpdPoint::from_pattern_coordinates(&pattern, &moved).unwrap();
        for (i, j) in [(1, 0), (2, 0)] {
            assert!(
                (correlation(point.matrix(), i, j) - correlation(&m, i, j)).abs() < 1e-12,
                "step {step} ({i}, {j})"
            );
        }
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
    for cells in [vec![(1, 0)], vec![(2, 0)], vec![(1, 0), (2, 0)]] {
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
        for c in 0..x.len() {
            let numeric = central(natural, &x, c, 1e-6);
            for (row, value) in numeric.iter().enumerate() {
                assert!(
                    (jacobian[row][c] - value).abs() < 1e-8,
                    "cells {cells:?} d natural[{row}] / d theta_{c}: {} vs {value}",
                    jacobian[row][c]
                );
            }
            for row in 0..6 {
                let flat = |coordinates: &[f64]| -> Vec<f64> {
                    jacobian_of(coordinates).iter().map(|r| r[c]).collect()
                };
                for e in 0..x.len() {
                    let numeric = central(flat, &x, e, 1e-6)[row];
                    assert!(
                        (hessians[row][c][e] - numeric).abs() < 1e-7,
                        "cells {cells:?} d2 natural[{row}] / d theta_{c} d theta_{e}: {} vs {numeric}",
                        hessians[row][c][e]
                    );
                }
            }
        }
        // Unlike a held covariance, the held cell's covariance moves with the variances: its row is
        // not zero.
        assert!(jacobian[1].iter().any(|v| *v != 0.0));
    }
}

#[test]
fn a_correlation_is_refused_where_the_chart_does_not_cover_it() {
    let rho = HeldCell::correlation;
    let dense = CholeskyPattern::dense(3);
    // Not the group's first column: the quadratic with a negative discriminant.
    let message = dense
        .clone()
        .with_held_cells(&[rho(2, 1, 0.3)])
        .unwrap_err()
        .to_string();
    assert!(message.contains("first effect of its group"), "{message}");
    assert!(message.contains("discriminant"), "{message}");
    // A correlation at or beyond one has no positive definite matrix.
    assert!(dense.clone().with_held_cells(&[rho(1, 0, 1.0)]).is_err());
    assert!(dense.clone().with_held_cells(&[rho(1, 0, -1.5)]).is_err());
    assert!(dense
        .clone()
        .with_held_cells(&[rho(1, 0, f64::NAN)])
        .is_err());
    // Beside a held covariance in its own row the entry would read an entry that is solved in turn.
    let message = dense
        .clone()
        .with_held_cells(&[rho(2, 0, 0.3), HeldCell::covariance(2, 1, 0.01)])
        .unwrap_err()
        .to_string();
    assert!(message.contains("one row"), "{message}");
    // In another row each reads only what is set (see `a_correlation_beside_a_covariance_in_another_row`).
    assert!(dense
        .clone()
        .with_held_cells(&[rho(1, 0, 0.3), HeldCell::covariance(2, 1, 0.01)])
        .is_ok());
    // A group of a structure has its own first column: effect 2 is the first of its group.
    let split = CholeskyPattern::block_diagonal(4, &[vec![0, 1], vec![2, 3]]).unwrap();
    assert!(split.clone().with_held_cells(&[rho(3, 2, 0.3)]).is_ok());
    assert!(split.with_held_cells(&[rho(3, 0, 0.3)]).is_err());
    // A point whose correlation is not the held one is refused.
    let off = SpdPoint::new(matrix()).unwrap();
    let wrong = Arc::new(dense.with_held_cells(&[rho(1, 0, 0.9)]).unwrap());
    assert!(off.with_pattern(wrong).is_err());
}

/// A correlation and a covariance cell in different rows are one slice: the chart is a bijection
/// onto it, with exact derivatives, as each alone is.
#[test]
fn a_correlation_beside_a_covariance_in_another_row() {
    let m = matrix();
    for cells in [
        vec![
            HeldCell::correlation(1, 0, correlation(&m, 1, 0)),
            HeldCell::covariance(2, 1, m[2][1]),
        ],
        vec![
            HeldCell::correlation(1, 0, correlation(&m, 1, 0)),
            HeldCell::covariance(2, 0, m[2][0]),
        ],
        vec![
            HeldCell::correlation(2, 0, correlation(&m, 2, 0)),
            HeldCell::covariance(1, 0, m[1][0]),
        ],
    ] {
        let pattern = Arc::new(CholeskyPattern::dense(3).with_held_cells(&cells).unwrap());
        let held = SpdPoint::new(m.clone())
            .unwrap()
            .with_pattern(Arc::clone(&pattern))
            .unwrap();
        assert_eq!(held.coordinate_count(), 4);
        let x = held.coordinates().unwrap();
        // Reads back, and every free move keeps both and stays positive definite.
        let back = SpdPoint::from_pattern_coordinates(&pattern, &x).unwrap();
        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (back.matrix()[a][b] - MATRIX[a][b]).abs() < 1e-14,
                    "{cells:?}"
                );
            }
        }
        for step in 0..100 {
            let moved: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(c, v)| v + 2.0 * (((step * 5 + c * 11) % 17) as f64 / 8.0 - 1.0))
                .collect();
            let point = SpdPoint::from_pattern_coordinates(&pattern, &moved).unwrap();
            for cell in &cells {
                let value = if cell.kind == mantra_manifolds::HeldKind::Correlation {
                    correlation(point.matrix(), cell.i, cell.j)
                } else {
                    // The factor's product, which the matrix carries to the bit.
                    (0..=cell.j)
                        .map(|k| point.lower()[cell.i][k] * point.lower()[cell.j][k])
                        .sum::<f64>()
                };
                assert!((value - cell.value).abs() < 1e-11, "{cells:?} step {step}");
            }
            assert!(mantra_model::cholesky(point.matrix()).is_ok());
        }
        // The exact Jacobian is the chart's own derivative.
        let natural = |coordinates: &[f64]| -> Vec<f64> {
            SpdPoint::from_pattern_coordinates(&pattern, coordinates)
                .unwrap()
                .natural_lower_triangle_and_coordinate_jacobian()
                .unwrap()
                .0
        };
        let (_, jacobian) = held
            .natural_lower_triangle_and_coordinate_jacobian()
            .unwrap();
        for c in 0..x.len() {
            let numeric = central(natural, &x, c, 1e-6);
            for (row, value) in numeric.iter().enumerate() {
                assert!(
                    (jacobian[row][c] - value).abs() < 1e-8,
                    "{cells:?} d[{row}]/d{c}"
                );
            }
        }
    }
}
