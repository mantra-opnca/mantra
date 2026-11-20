//! Dense symmetric algebra on nalgebra matrices through the workspace's owners (issue #348; read by
//! `mantra-design` and `mantra-explore`, which keep nalgebra for products and views): whether
//! a matrix is positive definite, and its factor, by `mantra_model::cholesky` (each pivot against
//! its own diagonal entry, so the verdict does not depend on units); its inverse by
//! [`crate::prior_whitening::inverse_from_cholesky`]; its spectrum by `mantra_model::eigen` (the one
//! production Jacobi eigensolver).

use crate::prior_whitening::inverse_from_cholesky;
use crate::solve_cholesky;
use mantra_model::eigen::{symmetric_eigen, EigenSystem};
use mantra_types::{math, Result};
use nalgebra::DMatrix;

/// The rows of a square matrix.
pub fn rows(matrix: &DMatrix<f64>) -> Vec<Vec<f64>> {
    (0..matrix.nrows())
        .map(|i| (0..matrix.ncols()).map(|j| matrix[(i, j)]).collect())
        .collect()
}

fn from_rows(rows: &[Vec<f64>]) -> DMatrix<f64> {
    let n = rows.len();
    DMatrix::from_fn(n, rows.first().map_or(0, Vec::len), |i, j| rows[i][j])
}

/// The eigensystem of a symmetric matrix (symmetrized first): values descending, `vectors[k]` the
/// unit eigenvector of `values[k]`.
pub fn eigen(matrix: &DMatrix<f64>) -> Result<EigenSystem> {
    symmetric_eigen(&rows(matrix))
}

/// The eigenvalues of a symmetric matrix (symmetrized first), descending.
pub fn eigenvalues(matrix: &DMatrix<f64>) -> Result<Vec<f64>> {
    Ok(eigen(matrix)?.values)
}

/// The lower Cholesky factor of a numerically positive definite matrix (its lower triangle read).
pub struct Factor {
    lower: Vec<Vec<f64>>,
}

impl Factor {
    /// `None` where the matrix is not numerically positive definite.
    pub fn of(matrix: &DMatrix<f64>) -> Option<Self> {
        mantra_model::cholesky(&rows(matrix))
            .ok()
            .map(|lower| Self { lower })
    }

    /// `ln |A|`.
    pub fn log_determinant(&self) -> f64 {
        2.0 * (0..self.lower.len())
            .map(|i| math::ln(self.lower[i][i]))
            .sum::<f64>()
    }

    /// `A^-1`, symmetrized.
    pub fn inverse(&self) -> DMatrix<f64> {
        from_rows(&inverse_from_cholesky(&self.lower).expect("the factor of an accepted matrix"))
    }

    /// `A^-1 B`, column by column.
    pub fn solve(&self, rhs: &DMatrix<f64>) -> DMatrix<f64> {
        let mut out = DMatrix::zeros(rhs.nrows(), rhs.ncols());
        for c in 0..rhs.ncols() {
            let column: Vec<f64> = rhs.column(c).iter().copied().collect();
            let solved =
                solve_cholesky(&self.lower, &column).expect("the factor of an accepted matrix");
            for (r, value) in solved.into_iter().enumerate() {
                out[(r, c)] = value;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_factor_gives_the_log_determinant_inverse_and_solves_and_refuses_a_singular_matrix() {
        let a = DMatrix::from_row_slice(2, 2, &[4.0, 2.0, 2.0, 3.0]);
        let factor = Factor::of(&a).expect("positive definite");
        assert!((factor.log_determinant() - math::ln(8.0)).abs() < 1e-14);
        let inverse = factor.inverse();
        let identity = &a * &inverse;
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((identity[(i, j)] - expected).abs() < 1e-14);
            }
        }
        let rhs = DMatrix::from_row_slice(2, 1, &[2.0, 1.0]);
        let x = factor.solve(&rhs);
        assert!(((&a * &x) - rhs).norm() < 1e-14);
        // Singular to rounding at any scale: refused by the relative pivot, whatever the units.
        let singular = DMatrix::from_row_slice(2, 2, &[1e6, 1e6, 1e6, 1e6]);
        assert!(Factor::of(&singular).is_none());
        let tiny = DMatrix::from_row_slice(2, 2, &[4e-20, 2e-20, 2e-20, 3e-20]);
        assert!(Factor::of(&tiny).is_some());
    }

    #[test]
    fn the_spectrum_is_descending_with_unit_vectors() {
        let a = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
        let system = eigen(&a).unwrap();
        assert!((system.values[0] - 3.0).abs() < 1e-14 && (system.values[1] - 1.0).abs() < 1e-14);
        assert_eq!(eigenvalues(&a).unwrap(), system.values);
        let v = &system.vectors[0];
        assert!((v[0].abs() - 0.5_f64.sqrt()).abs() < 1e-14 && (v[0] - v[1]).abs() < 1e-14);
    }
}
