//! Omega's M-step where a covariance cell is held (issue #209).
//!
//! With every cell free the complete-data likelihood of Omega is maximized by the average second
//! moment, `Omega = M`, and its factor is `chol(M)` (`m_step.rs`). Holding one interior cell,
//! `Omega_ij = c`, makes it the constrained maximizer
//!
//! ```text
//! argmin  ln|Omega| + tr(Omega^-1 M)   subject to  Omega_ij = c,
//! ```
//!
//! which has no closed form: the stationarity condition `K - K M K = lambda (E_ij + E_ji)`, with
//! `K = Omega^-1`, ties the multiplier to the rest of the matrix. It is solved here on the held
//! chart (`mantra_manifolds::CholeskyPattern::with_held_cells`) by Newton's method with the exact
//! first and second derivatives of the objective through that chart, from the E-step's own Omega
//! (a point of the slice). The objective is the complete-data one, not a surrogate. The solver
//! stops on the gradient, never on a step count, and an iteration that cannot decrease the
//! objective is an error naming it: the update is never a projection of the unconstrained average.

#![allow(clippy::needless_range_loop)]

use std::sync::Arc;

use mantra_manifolds::{CholeskyPattern, SpdPoint};
use mantra_model::cholesky;
use mantra_types::{math, MantraError, Result};

const MAX_ITERATIONS: usize = 500;
/// Convergence of the gradient, relative to the objective's own scale (`n`, the dimension).
const GRADIENT_TOLERANCE: f64 = 1e-12;

fn inverse(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = matrix.len();
    let lower = cholesky(matrix)?;
    let mut out = vec![vec![0.0; n]; n];
    for column in 0..n {
        // Solve L y = e, then L^T x = y.
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut value = if i == column { 1.0 } else { 0.0 };
            for k in 0..i {
                value -= lower[i][k] * y[k];
            }
            y[i] = value / lower[i][i];
        }
        for i in (0..n).rev() {
            let mut value = y[i];
            for k in i + 1..n {
                value -= lower[k][i] * out[k][column];
            }
            out[i][column] = value / lower[i][i];
        }
    }
    Ok(out)
}

fn multiply(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for k in 0..n {
            if a[i][k] != 0.0 {
                for j in 0..n {
                    out[i][j] += a[i][k] * b[k][j];
                }
            }
        }
    }
    out
}

fn trace_of_product(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let n = a.len();
    (0..n)
        .map(|i| (0..n).map(|k| a[i][k] * b[k][i]).sum::<f64>())
        .sum()
}

/// The objective `ln|Omega| + tr(Omega^-1 M)` at a point of the chart, with its gradient and
/// Hessian over the chart's coordinates.
fn objective(point: &SpdPoint, moments: &[Vec<f64>]) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let n = point.matrix().len();
    let omega = point.matrix();
    let inverse_omega = inverse(omega)?;
    let log_determinant: f64 = 2.0 * (0..n).map(|i| math::ln(point.lower()[i][i])).sum::<f64>();
    let value = log_determinant + trace_of_product(&inverse_omega, moments);
    // `G = Omega^-1 - Omega^-1 M Omega^-1` and the maps `Omega^-1 A` used by the second order.
    let inverse_m = multiply(&inverse_omega, moments);
    let inverse_m_inverse = multiply(&inverse_m, &inverse_omega);
    let gradient_matrix: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| inverse_omega[i][j] - inverse_m_inverse[i][j])
                .collect()
        })
        .collect();

    let (_, jacobian) = point.natural_lower_triangle_and_coordinate_jacobian()?;
    let (_, hessians) = point.natural_lower_triangle_second_coordinate_derivatives()?;
    let count = point.coordinate_count();
    let symmetric = |row: &dyn Fn(usize) -> f64| -> Vec<Vec<f64>> {
        let mut matrix = vec![vec![0.0; n]; n];
        let mut at = 0;
        for a in 0..n {
            for b in 0..=a {
                let v = row(at);
                matrix[a][b] = v;
                matrix[b][a] = v;
                at += 1;
            }
        }
        matrix
    };
    let directions: Vec<Vec<Vec<f64>>> = (0..count)
        .map(|c| symmetric(&|row| jacobian[row][c]))
        .collect();
    // `Omega^-1 D_c`, kept for the quadratic form.
    let propagated: Vec<Vec<Vec<f64>>> = directions
        .iter()
        .map(|d| multiply(&inverse_omega, d))
        .collect();

    let mut gradient = vec![0.0; count];
    for c in 0..count {
        gradient[c] = trace_of_product(&gradient_matrix, &directions[c]);
    }
    let mut hessian = vec![vec![0.0; count]; count];
    for c in 0..count {
        for e in c..count {
            let curvature = symmetric(&|row| hessians[row][c][e]);
            let mut entry = trace_of_product(&gradient_matrix, &curvature);
            // `Omega^-1 D_c Omega^-1 D_e`, and with `Omega^-1 M` after it, both orders.
            let pair = multiply(&propagated[c], &propagated[e]);
            entry -= trace_of_product(&pair, &identity(n));
            entry += trace_of_product(&multiply(&pair, &inverse_omega), moments);
            let pair_reversed = multiply(&propagated[e], &propagated[c]);
            entry += trace_of_product(&multiply(&pair_reversed, &inverse_omega), moments);
            hessian[c][e] = entry;
            hessian[e][c] = entry;
        }
    }
    Ok((value, gradient, hessian))
}

fn identity(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect()
}

/// `Omega_ij = c`-constrained maximizer of the complete-data likelihood with second moments
/// `moments`, as the lower factor of its free block: Newton's method on the chart of `pattern`
/// from `start`.
pub fn held_cell_factor(
    pattern: &Arc<CholeskyPattern>,
    start: &SpdPoint,
    moments: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let n = moments.len();
    let mut point = start.clone();
    let (mut value, mut gradient, mut hessian) = objective(&point, moments)?;
    for _ in 0..MAX_ITERATIONS {
        let norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        if norm <= GRADIENT_TOLERANCE * (n as f64) {
            return Ok(point.lower().clone());
        }
        // A step along the Newton direction of the Hessian made positive definite by the
        // smallest shift that factors, and shortened until it decreases the objective.
        let coordinates = point.coordinates()?;
        let mut shift = 0.0;
        let step = loop {
            let shifted: Vec<Vec<f64>> = (0..hessian.len())
                .map(|i| {
                    (0..hessian.len())
                        .map(|j| hessian[i][j] + if i == j { shift } else { 0.0 })
                        .collect()
                })
                .collect();
            if let Ok(solution) = solve_positive_definite(&shifted, &gradient) {
                break solution;
            }
            shift = if shift == 0.0 {
                1e-8 * (1.0 + hessian.iter().map(|r| r[0].abs()).fold(0.0, f64::max))
            } else {
                shift * 10.0
            };
            if shift > 1e12 {
                return Err(MantraError::Numerical(
                    "the held-cell M-step's curvature has no positive definite shift".into(),
                ));
            }
        };
        let predicted: f64 = step.iter().zip(&gradient).map(|(s, g)| s * g).sum();
        let mut length = 1.0;
        let mut accepted = None;
        for _ in 0..60 {
            let trial: Vec<f64> = coordinates
                .iter()
                .zip(&step)
                .map(|(x, s)| x - length * s)
                .collect();
            if let Ok(candidate) = SpdPoint::from_pattern_coordinates(pattern, &trial) {
                if let Ok((trial_value, g, h)) = objective(&candidate, moments) {
                    // Sufficient decrease, with the noise floor of the objective's own value.
                    if trial_value <= value - 1e-4 * length * predicted
                        || (trial_value - value).abs() <= 4.0 * f64::EPSILON * value.abs().max(1.0)
                            && g.iter().map(|x| x * x).sum::<f64>().sqrt() < norm
                    {
                        accepted = Some((candidate, trial_value, g, h));
                        break;
                    }
                }
            }
            length *= 0.5;
        }
        match accepted {
            Some((candidate, trial_value, g, h)) => {
                point = candidate;
                value = trial_value;
                gradient = g;
                hessian = h;
            }
            None => {
                return Err(MantraError::Numerical(format!(
                    "the held-cell M-step stopped at gradient norm {norm:e}: no step decreased \
                     the complete-data objective"
                )))
            }
        }
    }
    Err(MantraError::Numerical(format!(
        "the held-cell M-step did not converge in {MAX_ITERATIONS} iterations"
    )))
}

fn solve_positive_definite(matrix: &[Vec<f64>], rhs: &[f64]) -> Result<Vec<f64>> {
    let n = matrix.len();
    let lower = cholesky(matrix)?;
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut value = rhs[i];
        for k in 0..i {
            value -= lower[i][k] * y[k];
        }
        y[i] = value / lower[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut value = y[i];
        for k in i + 1..n {
            value -= lower[k][i] * x[k];
        }
        x[i] = value / lower[i][i];
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_manifolds::HeldCell;

    fn moments() -> Vec<Vec<f64>> {
        vec![
            vec![0.40, 0.12, 0.05],
            vec![0.12, 0.25, -0.03],
            vec![0.05, -0.03, 0.18],
        ]
    }

    /// The Lagrange stationarity condition of the constrained maximizer, `K - K M K` zero outside
    /// the held cell, which is checked on the answer and not produced by the solver: it holds only
    /// at the constrained optimum, and the unconstrained average (`Omega = M`) fails it by the
    /// held cell's distance.
    #[test]
    fn the_constrained_maximizer_is_stationary_off_the_held_cell_only() {
        let m = moments();
        for (cell, value) in [
            ((2, 0), 0.03),
            ((1, 0), 0.0),
            ((2, 1), -0.08),
            ((1, 0), 0.2),
        ] {
            let pattern = Arc::new(
                CholeskyPattern::dense(3)
                    .with_held_cells(&[HeldCell::covariance(cell.0, cell.1, value)])
                    .unwrap(),
            );
            // A start on the slice: the identity with the cell's value shrunk to fit.
            let mut start = vec![
                vec![0.5, 0.0, 0.0],
                vec![0.0, 0.5, 0.0],
                vec![0.0, 0.0, 0.5],
            ];
            start[cell.0][cell.1] = value;
            start[cell.1][cell.0] = value;
            let start = SpdPoint::new(start)
                .unwrap()
                .with_pattern(Arc::clone(&pattern))
                .unwrap();
            let factor = held_cell_factor(&pattern, &start, &m).unwrap();
            let omega = mantra_model::covariance_from_lower(&factor);
            assert!((omega[cell.0][cell.1] - value).abs() < 1e-12, "{cell:?}");
            let k = inverse(&omega).unwrap();
            let kmk = multiply(&multiply(&k, &m), &k);
            for a in 0..3 {
                for b in 0..3 {
                    let stationarity = k[a][b] - kmk[a][b];
                    if (a, b) != cell && (b, a) != cell {
                        assert!(
                            stationarity.abs() < 1e-9,
                            "{cell:?} at ({a},{b}): {stationarity}"
                        );
                    }
                }
            }
            // Holding the cell at the average's own value changes nothing.
            if value == m[cell.0][cell.1] {
                for a in 0..3 {
                    for b in 0..3 {
                        assert!((omega[a][b] - m[a][b]).abs() < 1e-9);
                    }
                }
            }
        }
    }

    /// A held correlation (issue #325): the constrained maximizer's gradient `G = K - K M K` is
    /// parallel to the constraint's own, `Gamma` with `d rho = tr(Gamma d Omega)`, which has the
    /// off-diagonal pair `1/(2 sqrt(v_i v_j))` and the two variances `-rho / (2 v)`. Written from
    /// the constraint's formula, so a chart that moved off the slice, or a Newton step on a wrong
    /// derivative, fails it; the unconstrained average does not satisfy it.
    #[test]
    fn the_correlation_constrained_maximizer_has_a_gradient_parallel_to_the_constraint() {
        let m = moments();
        for (cell, rho) in [((1, 0), 0.5), ((2, 0), -0.4), ((1, 0), 0.0)] {
            let pattern = Arc::new(
                CholeskyPattern::dense(3)
                    .with_held_cells(&[HeldCell::correlation(cell.0, cell.1, rho)])
                    .unwrap(),
            );
            // A start on the slice: unit variances, the held correlation.
            let mut start = vec![vec![0.0; 3]; 3];
            for (a, row) in start.iter_mut().enumerate() {
                row[a] = 0.5;
            }
            start[cell.0][cell.1] = rho * 0.5;
            start[cell.1][cell.0] = rho * 0.5;
            let start = SpdPoint::new(start)
                .unwrap()
                .with_pattern(Arc::clone(&pattern))
                .unwrap();
            let factor = held_cell_factor(&pattern, &start, &m).unwrap();
            let omega = mantra_model::covariance_from_lower(&factor);
            let (vi, vj) = (omega[cell.0][cell.0], omega[cell.1][cell.1]);
            assert!(
                (omega[cell.0][cell.1] / (vi * vj).sqrt() - rho).abs() < 1e-12,
                "{cell:?}: the correlation moved"
            );
            let k = inverse(&omega).unwrap();
            let kmk = multiply(&multiply(&k, &m), &k);
            let mut gamma = vec![vec![0.0; 3]; 3];
            gamma[cell.0][cell.1] = 0.5 / (vi * vj).sqrt();
            gamma[cell.1][cell.0] = gamma[cell.0][cell.1];
            gamma[cell.0][cell.0] = -0.5 * rho / vi;
            gamma[cell.1][cell.1] = -0.5 * rho / vj;
            let lambda = (k[cell.0][cell.1] - kmk[cell.0][cell.1]) / gamma[cell.0][cell.1];
            for a in 0..3 {
                for b in 0..3 {
                    let gradient = k[a][b] - kmk[a][b];
                    assert!(
                        (gradient - lambda * gamma[a][b]).abs() < 1e-8,
                        "{cell:?} rho {rho} at ({a},{b}): {gradient} against {}",
                        lambda * gamma[a][b]
                    );
                }
            }
        }
    }

    #[test]
    fn holding_the_average_s_own_cell_returns_the_average() {
        let m = moments();
        let pattern = Arc::new(
            CholeskyPattern::dense(3)
                .with_held_cells(&[HeldCell::covariance(2, 0, m[2][0])])
                .unwrap(),
        );
        let start = SpdPoint::new(vec![
            vec![0.3, 0.0, 0.05],
            vec![0.0, 0.3, 0.0],
            vec![0.05, 0.0, 0.3],
        ])
        .unwrap()
        .with_pattern(Arc::clone(&pattern))
        .unwrap();
        let omega =
            mantra_model::covariance_from_lower(&held_cell_factor(&pattern, &start, &m).unwrap());
        for a in 0..3 {
            for b in 0..3 {
                assert!((omega[a][b] - m[a][b]).abs() < 1e-9, "({a},{b})");
            }
        }
    }
}
