//! Shared matrix-free linear-operator boundary.
//!
//! Consolidates what were independently grown, structurally identical `apply(v)` operator
//! traits in `mantra-information` (`MatrixFreeOperator`) and `mantra-fit` (`HessianAction`,
//! issue #166) into one definition both crates' CG/tCG solvers consume.

use mantra_types::Result;

/// Trait for linear operators supporting matrix-free vector evaluation.
pub trait MatrixFreeOperator: Send + Sync {
    /// Dimension of the parameter space `p`.
    fn dimension(&self) -> usize;

    /// Evaluates the operator-vector product: `y = A * vector`.
    fn apply(&self, vector: &[f64]) -> Result<Vec<f64>>;

    /// Reconstructs the explicit dense `p x p` matrix by applying standard basis vectors.
    fn to_explicit_matrix(&self) -> Result<Vec<Vec<f64>>> {
        let n = self.dimension();
        let mut matrix = vec![vec![0.0; n]; n];
        for j in 0..n {
            let mut e = vec![0.0; n];
            e[j] = 1.0;
            let col = self.apply(&e)?;
            for i in 0..n {
                matrix[i][j] = col[i];
            }
        }
        Ok(matrix)
    }
}
