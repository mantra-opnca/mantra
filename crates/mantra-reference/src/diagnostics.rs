//! Independent reference implementation of CWRES, shrinkage, and geometry diagnostics.
//!
//! Uses eigendecomposition-based matrix square roots ($V = Q \Lambda Q^T \implies V^{-1/2} = Q \Lambda^{-1/2} Q^T$)
//! and explicit summation rather than Cholesky forward substitution, guaranteeing independent validation
//! of production algorithms.

/// Independent eigendecomposition for a real symmetric matrix via Jacobi rotations.
#[allow(clippy::needless_range_loop)]
pub fn jacobi_eigenvalues_and_vectors(
    matrix: &[Vec<f64>],
    max_iter: usize,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let n = matrix.len();
    let mut a = matrix.to_vec();
    let mut v = vec![vec![0.0; n]; n];
    for i in 0..n {
        v[i][i] = 1.0;
    }

    for _ in 0..max_iter {
        let mut max_off = 0.0;
        let mut p = 0;
        let mut q = 1;
        for i in 0..n {
            for j in (i + 1)..n {
                if a[i][j].abs() > max_off {
                    max_off = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let theta = (aqq - app) / (2.0 * apq);
        let t = if theta >= 0.0 {
            1.0 / (theta + (theta * theta + 1.0).sqrt())
        } else {
            -1.0 / (-theta + (theta * theta + 1.0).sqrt())
        };
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;

        // Apply Givens rotation to A and V
        let mut new_a = a.clone();
        new_a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        new_a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        new_a[p][q] = 0.0;
        new_a[q][p] = 0.0;

        for i in 0..n {
            if i != p && i != q {
                new_a[i][p] = c * a[i][p] - s * a[i][q];
                new_a[p][i] = new_a[i][p];
                new_a[i][q] = s * a[i][p] + c * a[i][q];
                new_a[q][i] = new_a[i][q];
            }
            let vip = v[i][p];
            let viq = v[i][q];
            v[i][p] = c * vip - s * viq;
            v[i][q] = s * vip + c * viq;
        }
        a = new_a;
    }

    let eigenvalues: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    Ok((eigenvalues, v))
}

/// Independent reference CWRES computation via Jacobi eigendecomposition ($V^{-1/2} r$).
#[allow(clippy::needless_range_loop)]
pub fn reference_cwres_via_eigendecomposition(
    y: &[f64],
    ipred: &[f64],
    sensitivities: &[Vec<f64>],
    eta_hat: &[f64],
    omega: &[Vec<f64>],
    sigma_variances: &[f64],
) -> Result<Vec<f64>, String> {
    let n = y.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let q = eta_hat.len();

    // 1. r = y - ipred + J * eta_hat
    let mut r = vec![0.0; n];
    for i in 0..n {
        let mut j_eta = 0.0;
        for k in 0..q {
            j_eta += sensitivities[i][k] * eta_hat[k];
        }
        r[i] = y[i] - ipred[i] + j_eta;
    }

    // 2. V = J Omega J^T + Sigma
    let mut v = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..q {
                for l in 0..q {
                    sum += sensitivities[i][k] * omega[k][l] * sensitivities[j][l];
                }
            }
            if i == j {
                sum += sigma_variances[i];
            }
            v[i][j] = sum;
        }
    }

    // 3. Eigendecomposition V = Q Lambda Q^T
    let (eigenvalues, q_mat) = jacobi_eigenvalues_and_vectors(&v, 100)?;

    // 4. V^{-1/2} = Q Lambda^{-1/2} Q^T
    // and CWRES = V^{-1/2} r = Q Lambda^{-1/2} (Q^T r)
    let mut q_t_r = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..n {
            sum += q_mat[j][i] * r[j];
        }
        let lambda_inv_sqrt = 1.0 / eigenvalues[i].max(1e-12).sqrt();
        q_t_r[i] = sum * lambda_inv_sqrt;
    }

    let mut cwres = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..n {
            sum += q_mat[i][j] * q_t_r[j];
        }
        cwres[i] = sum;
    }

    Ok(cwres)
}

/// Independent diagonal-of-inverse for a real symmetric matrix (issue #52 Stage 3), via Jacobi
/// eigendecomposition (`H⁻¹ = V diag(1/λ) Vᵀ`) rather than the production Cholesky-based
/// `mantra-engine::posterior_variance` path — the same production/reference independence this
/// module already keeps for CWRES. Used to validate both the dense and the arrow closed-form
/// posterior-variance extraction against a completely different algorithm on the same matrix.
#[allow(clippy::needless_range_loop)]
pub fn reference_posterior_variance_diagonal_via_eigendecomposition(
    hessian: &[Vec<f64>],
) -> Result<Vec<f64>, String> {
    let n = hessian.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let (eigenvalues, v) = jacobi_eigenvalues_and_vectors(hessian, 200)?;
    let mut diagonal = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for k in 0..n {
            let lambda = eigenvalues[k];
            if lambda.abs() < 1e-14 {
                return Err(format!(
                    "reference_posterior_variance_diagonal_via_eigendecomposition: \
near-zero eigenvalue {lambda} (matrix is not positive definite to working precision)"
                ));
            }
            sum += v[i][k] * v[i][k] / lambda;
        }
        diagonal[i] = sum;
    }
    Ok(diagonal)
}

/// Independent calculation of eta-shrinkage and epsilon-shrinkage.
pub fn reference_shrinkage(ebes: &[f64], omega_variance: f64) -> (f64, f64) {
    let n = ebes.len() as f64;
    let mean = ebes.iter().sum::<f64>() / n;
    let var = if n > 1.0 {
        ebes.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let sd = var.sqrt();
    let pop_sd = omega_variance.sqrt();
    let sd_shrinkage = if pop_sd > 0.0 { 1.0 - sd / pop_sd } else { 0.0 };
    let var_shrinkage = if omega_variance > 0.0 {
        1.0 - var / omega_variance
    } else {
        0.0
    };
    (sd_shrinkage, var_shrinkage)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Issue #52 Stage 3: the eigendecomposition oracle must agree with
    /// `mantra_engine`'s Cholesky-based `dense_posterior_variance_diagonal` to machine precision on
    /// a coupled (non-diagonal) matrix — both are exact algorithms on the same matrix, so this is a
    /// tight cross-check, not a loose one. The fixture matches the one
    /// `block_elimination::tests::arrow_posterior_variance_matches_dense_inversion_under_real_eta_kappa_coupling`
    /// uses, so all three independent computations (arrow closed form, dense Cholesky, and this
    /// eigendecomposition oracle) are checked against the same coupled matrix.
    #[test]
    fn eigendecomposition_diagonal_matches_known_closed_form_inverse() {
        let hessian = vec![
            vec![5.0, 1.0, 0.5],
            vec![1.0, 4.0, 0.2],
            vec![0.5, 0.2, 3.0],
        ];
        let diagonal = reference_posterior_variance_diagonal_via_eigendecomposition(&hessian)
            .expect("positive definite fixture");

        // Closed-form inverse of the 3x3 fixture above, computed independently by cofactor
        // expansion (determinant 56.0): diag(H^-1) = (11.96, 14.75, 19) / 56.0.
        let det = 5.0 * (4.0 * 3.0 - 0.2 * 0.2) - 1.0 * (1.0 * 3.0 - 0.2 * 0.5)
            + 0.5 * (1.0 * 0.2 - 4.0 * 0.5);
        let cofactor_00 = 4.0 * 3.0 - 0.2 * 0.2;
        let cofactor_11 = 5.0 * 3.0 - 0.5 * 0.5;
        let cofactor_22 = 5.0 * 4.0 - 1.0 * 1.0;
        let expected = [cofactor_00 / det, cofactor_11 / det, cofactor_22 / det];

        for (value, expected) in diagonal.iter().zip(expected) {
            assert!(
                (value - expected).abs() < 1e-9,
                "eigendecomposition {diagonal:?} vs cofactor-expansion closed form {expected}"
            );
        }
    }

    #[test]
    fn empty_matrix_returns_empty_diagonal() {
        assert_eq!(
            reference_posterior_variance_diagonal_via_eigendecomposition(&[]).unwrap(),
            Vec::<f64>::new()
        );
    }

    #[test]
    fn jacobi_recovers_known_2x2_eigendecomposition() {
        let mat = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let (eigenvalues, v) = jacobi_eigenvalues_and_vectors(&mat, 50).unwrap();
        assert!((eigenvalues[0] - 3.0).abs() < 1e-10 || (eigenvalues[0] - 1.0).abs() < 1e-10);
        assert!((eigenvalues[1] - 3.0).abs() < 1e-10 || (eigenvalues[1] - 1.0).abs() < 1e-10);
        // Orthogonality: V^T V = I
        let dot0 = v[0][0] * v[0][0] + v[1][0] * v[1][0];
        let dot1 = v[0][1] * v[0][1] + v[1][1] * v[1][1];
        let cross = v[0][0] * v[0][1] + v[1][0] * v[1][1];
        assert!((dot0 - 1.0).abs() < 1e-10);
        assert!((dot1 - 1.0).abs() < 1e-10);
        assert!(cross.abs() < 1e-10);
    }
}
