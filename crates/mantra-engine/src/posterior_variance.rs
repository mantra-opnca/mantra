//! Posterior-variance diagonal extraction shared by the occasion-aware latent-treatment
//! strategies (issue #52 Stage 3): the substrate the shrinkage/EBE-under-IOV diagnostics need,
//! reusing whatever Cholesky factor of the conditional-mode Hessian a strategy already computed
//! for its Newton step or `logdet`, rather than a separate dense inversion.
//!
//! `diagnostics.rs`'s `invert_symmetric_positive_definite` is the eta-only precedent this mirrors
//! (dense Cholesky, one solve per basis vector); the difference here is that a caller may already
//! hold a Cholesky factor (dense or, for `block_elimination`, the Schur/`D_g` factors) and wants
//! only the diagonal, not the full inverse.

use mantra_types::Result;

/// The diagonal of `L Lᵀ)⁻¹` from an already-factored Cholesky lower triangle, one
/// [`crate::solve_cholesky`] per basis vector. `lower` must be the Cholesky factor of a symmetric
/// positive-definite (or damped-positive-definite) matrix; an empty `lower` returns an empty
/// vector.
///
/// A posterior variance is clamped to `0.0` at this extraction point (matching
/// `diagnostics.rs::compute_population_diagnostics`'s `posterior_cov[k][k].max(0.0)`): a damped
/// Hessian near a flat direction can return a diagonal entry a few ULPs below zero, which is
/// roundoff, not a negative variance.
pub(crate) fn diagonal_of_inverse_from_cholesky(lower: &[Vec<f64>]) -> Result<Vec<f64>> {
    let n = lower.len();
    let mut diagonal = vec![0.0; n];
    for (i, entry) in diagonal.iter_mut().enumerate() {
        let mut basis = vec![0.0; n];
        basis[i] = 1.0;
        let column = crate::solve_cholesky(lower, &basis)?;
        *entry = column[i].max(0.0);
    }
    Ok(diagonal)
}

/// The full-width posterior-variance diagonal of a dense conditional-mode Hessian, via
/// `mantra_model::cholesky_with_damping_floor` — the same damping-floor fallback
/// [`crate::occasion_execution::DenseDampedCholesky`] already uses for the Newton step and
/// `logdet` on this Hessian, so the variance is consistent with whatever curvature the search
/// itself trusted, rather than a fresh (and possibly differently-damped) factorization.
pub(crate) fn dense_posterior_variance_diagonal(hessian: &[Vec<f64>]) -> Result<Vec<f64>> {
    let mut damping = 0.0;
    let lower = mantra_model::cholesky_with_damping_floor(hessian, &mut damping)?;
    diagonal_of_inverse_from_cholesky(&lower)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2x2 matrix with real off-diagonal coupling: `[[4, 1], [1, 3]]⁻¹ = 1/11 * [[3, -1], [-1,
    /// 4]]`, diagonal `(3/11, 4/11)`. This is the fixture every `arrow_posterior_variance` test
    /// reuses to falsify a diagonal-only ("ignore the coupling") shortcut, since a decoupled
    /// matrix would pass either way.
    #[test]
    fn dense_diagonal_matches_the_closed_form_inverse_of_a_coupled_matrix() {
        let hessian = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
        let diagonal = dense_posterior_variance_diagonal(&hessian).unwrap();
        assert!((diagonal[0] - 3.0 / 11.0).abs() < 1e-12, "{diagonal:?}");
        assert!((diagonal[1] - 4.0 / 11.0).abs() < 1e-12, "{diagonal:?}");
    }

    #[test]
    fn empty_matrix_returns_empty_diagonal() {
        assert_eq!(
            diagonal_of_inverse_from_cholesky(&[]).unwrap(),
            Vec::<f64>::new()
        );
    }

    /// Issue #52 Stage 3: the production Cholesky-based diagonal must agree with the fully
    /// independent `mantra_reference::diagnostics` Jacobi-eigendecomposition oracle — a different
    /// algorithm on the same coupled matrix (the same fixture
    /// `block_elimination::tests::arrow_posterior_variance_matches_dense_inversion_under_real_eta_kappa_coupling`
    /// uses), so a bug shared between the two independent implementations is the only way this test
    /// could pass wrongly.
    #[test]
    fn dense_diagonal_matches_the_independent_eigendecomposition_oracle_under_coupling() {
        let hessian = vec![
            vec![5.0, 1.0, 0.5],
            vec![1.0, 4.0, 0.2],
            vec![0.5, 0.2, 3.0],
        ];
        let production = dense_posterior_variance_diagonal(&hessian).unwrap();
        let reference =
            mantra_reference::diagnostics::reference_posterior_variance_diagonal_via_eigendecomposition(
                &hessian,
            )
            .unwrap();
        assert_eq!(production.len(), reference.len());
        for (p, r) in production.iter().zip(&reference) {
            assert!(
                (p - r).abs() < 1e-9,
                "production {production:?} vs reference oracle {reference:?}"
            );
        }
    }
}
