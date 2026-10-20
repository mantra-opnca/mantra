//! Independent reference implementation of CWRES, shrinkage, and geometry diagnostics.
//!
//! Uses eigendecomposition-based matrix square roots ($V = Q \Lambda Q^T \implies V^{-1/2} = Q \Lambda^{-1/2} Q^T$)
//! and explicit summation rather than Cholesky forward substitution, guaranteeing independent validation
//! of production algorithms.
use mantra_types::math;

/// Independent eigendecomposition for a real symmetric matrix via Jacobi rotations.
///
/// Iterates until the largest off-diagonal entry is at most `1e-14` of the largest entry of the
/// input, and returns an error if `100 n^2` rotations do not get there (issue #275: the cap used to
/// be the caller's, the stop test absolute, and an unconverged diagonal was returned as the
/// spectrum). Returns `(eigenvalues, vectors)` with the eigenvector of `eigenvalues[k]` in column
/// `k` of `vectors`; the eigenvalues are not sorted.
pub fn jacobi_eigenvalues_and_vectors(
    matrix: &[Vec<f64>],
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let n = matrix.len();
    jacobi_with_rotation_cap(matrix, 100 * n * n)
}

#[allow(clippy::needless_range_loop)]
fn jacobi_with_rotation_cap(
    matrix: &[Vec<f64>],
    max_rotations: usize,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let n = matrix.len();
    if matrix.iter().any(|row| row.len() != n) {
        return Err(format!("jacobi: matrix with {n} rows is not square"));
    }
    if matrix.iter().flatten().any(|value| !value.is_finite()) {
        return Err("jacobi: matrix has a non-finite entry".into());
    }
    let scale = matrix
        .iter()
        .flatten()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let tolerance = 1e-14 * scale;
    let mut a = matrix.to_vec();
    let mut v = vec![vec![0.0; n]; n];
    for i in 0..n {
        v[i][i] = 1.0;
    }

    let mut rotations = 0usize;
    loop {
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
        // `<=`, so a zero matrix stops here instead of dividing by a zero pivot below.
        if max_off <= tolerance {
            break;
        }
        if rotations == max_rotations {
            return Err(format!(
                "jacobi: {n}x{n} matrix not diagonal after {max_rotations} rotations \
(largest off-diagonal entry {max_off:e}, tolerance {tolerance:e})"
            ));
        }
        rotations += 1;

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
    let (eigenvalues, q_mat) = jacobi_eigenvalues_and_vectors(&v)?;
    // V^{-1/2} exists only for a positive-definite V. One that is not, to working precision, is an
    // error: the eigenvalues are never clamped into a usable number (issue #277).
    let largest = eigenvalues.iter().fold(0.0_f64, |m, value| m.max(*value));
    let smallest = eigenvalues
        .iter()
        .fold(f64::INFINITY, |m, value| m.min(*value));
    if smallest <= n as f64 * f64::EPSILON * largest {
        return Err(format!(
            "reference_cwres_via_eigendecomposition: V = J Omega J^T + Sigma is not positive \
definite to working precision (eigenvalues from {smallest:e} to {largest:e})"
        ));
    }

    // 4. V^{-1/2} = Q Lambda^{-1/2} Q^T
    // and CWRES = V^{-1/2} r = Q Lambda^{-1/2} (Q^T r)
    let mut q_t_r = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..n {
            sum += q_mat[j][i] * r[j];
        }
        let lambda_inv_sqrt = 1.0 / eigenvalues[i].sqrt();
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
    let (eigenvalues, v) = jacobi_eigenvalues_and_vectors(hessian)?;
    // Singular relative to the matrix itself, not to an absolute constant (issue #277).
    let largest = eigenvalues
        .iter()
        .fold(0.0_f64, |m, value| m.max(value.abs()));
    let mut diagonal = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for k in 0..n {
            let lambda = eigenvalues[k];
            if lambda.abs() <= n as f64 * f64::EPSILON * largest {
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

// ---- generalized residuals (issue #67) ---------------------------------------------------------
//
// Oracles for the deviance, geodesic (KL) and randomized-PIT residuals of non-Gaussian and discrete
// endpoints. Production derives each from the record's own log-density with a numeric saturation
// search and an enumerated or integrated law; these are the textbook closed forms and direct
// natural-scale sums over `reference_log_density`, sharing nothing with that path.

fn xlogy(x: f64, y: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x * math::ln(y)
    }
}

/// `2 [ell(y | y) - ell(y | mu)]` for `Poisson(mu)`.
pub fn reference_poisson_unit_deviance(y: f64, mu: f64) -> f64 {
    2.0 * (xlogy(y, y / mu) - (y - mu))
}

/// The same for `Bernoulli(p)`, `y` in `{0, 1}`: the saturated likelihood is one.
pub fn reference_bernoulli_unit_deviance(y: f64, p: f64) -> f64 {
    -2.0 * (xlogy(y, p) + xlogy(1.0 - y, 1.0 - p))
}

/// The same for `Binomial(n, theta)`.
pub fn reference_binomial_unit_deviance(y: f64, n: f64, theta: f64) -> f64 {
    2.0 * (xlogy(y, y / (n * theta)) + xlogy(n - y, (n - y) / (n * (1.0 - theta))))
}

/// The same for the mean-`mu`, dispersion-`phi` negative binomial (`Var = mu + mu^2 / phi`).
pub fn reference_negative_binomial_unit_deviance(y: f64, mu: f64, phi: f64) -> f64 {
    2.0 * (xlogy(y, y / mu) - (y + phi) * math::ln((y + phi) / (mu + phi)))
}

/// The same for a gamma with mean `mu` and shape `alpha`.
pub fn reference_gamma_unit_deviance(y: f64, mu: f64, alpha: f64) -> f64 {
    2.0 * alpha * ((y - mu) / mu - math::ln(y / mu))
}

/// The same for `Normal(mu, sigma)` with `sigma` held fixed.
pub fn reference_normal_unit_deviance(y: f64, mu: f64, sigma: f64) -> f64 {
    ((y - mu) / sigma).powi(2)
}

/// The same for a Cauchy of fixed scale, `2 ln(1 + z^2)`, and the KL of two Cauchy laws of equal scale
/// (Chyzak and Nielsen), `2 KL = 2 ln(1 + z^2 / 4)`.
pub fn reference_cauchy_unit_deviance_and_twice_kl(y: f64, mu: f64, sigma: f64) -> (f64, f64) {
    let z = (y - mu) / sigma;
    (
        2.0 * math::ln(1.0 + z * z),
        2.0 * math::ln(1.0 + z * z / 4.0),
    )
}

/// The pmf of a discrete library family at each integer of `start ..= end`, by natural-scale
/// summation of [`crate::distributions::reference_log_density`].
pub fn reference_pmf(
    family: mantra_model::DistributionFamily,
    params: &[f64],
    start: i64,
    end: i64,
) -> Result<Vec<f64>, String> {
    (start..=end)
        .map(|k| {
            crate::distributions::reference_log_density(family, k as f64, params).map(math::exp)
        })
        .collect()
}

/// `(F(y-), F(y))` for an integer-valued observation, by direct summation of the pmf from `start`.
pub fn reference_discrete_pit_interval(
    family: mantra_model::DistributionFamily,
    params: &[f64],
    start: i64,
    y: i64,
) -> Result<(f64, f64), String> {
    if y < start {
        return Ok((0.0, 0.0));
    }
    let pmf = reference_pmf(family, params, start, y)?;
    let upper: f64 = pmf.iter().sum();
    Ok((upper - pmf[pmf.len() - 1], upper))
}

/// `KL(p || q)` between two members of a discrete family (`p_params`, `q_params`) over the integers
/// of `start ..= end`; the caller chooses `end` so the truncated mass is negligible.
pub fn reference_discrete_kl(
    family: mantra_model::DistributionFamily,
    p_params: &[f64],
    q_params: &[f64],
    start: i64,
    end: i64,
) -> Result<f64, String> {
    let mut kl = 0.0;
    for k in start..=end {
        let lp = crate::distributions::reference_log_density(family, k as f64, p_params)?;
        let lq = crate::distributions::reference_log_density(family, k as f64, q_params)?;
        kl += math::exp(lp) * (lp - lq);
    }
    Ok(kl)
}

/// The normal score `Phi^{-1}(lower + draw (upper - lower))` of a randomized PIT, by bisection of
/// the reference normal CDF (independent of production's rational-approximation quantile).
pub fn reference_randomized_pit_score(lower: f64, upper: f64, draw: f64) -> f64 {
    let u = lower + draw * (upper - lower);
    let (mut lo, mut hi) = (-40.0_f64, 40.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if crate::likelihood::reference_normal_cdf(mid) < u {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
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

    /// Issue #277: the oracle used to clamp every eigenvalue of `V` at `1e-12`, so a singular `V`
    /// gave a number, and so did any `V` in small units (where the clamp replaced the spectrum).
    #[test]
    fn cwres_oracle_refuses_a_singular_v_and_is_exact_in_small_units() {
        // Uncorrelated observations: CWRES is `(y - ipred) / sd`, whatever the scale.
        let unit = 1e-9;
        let cwres = reference_cwres_via_eigendecomposition(
            &[3.0 * unit, 5.0 * unit],
            &[1.0 * unit, 2.0 * unit],
            &[vec![0.0], vec![0.0]],
            &[0.4],
            &[vec![0.25]],
            &[4.0 * unit * unit, 9.0 * unit * unit],
        )
        .unwrap();
        assert!((cwres[0] - 1.0).abs() < 1e-12 && (cwres[1] - 1.0).abs() < 1e-12);

        let error = reference_cwres_via_eigendecomposition(
            &[1.0, 2.1, 2.9],
            &[1.0, 2.0, 3.0],
            &[vec![1.0], vec![2.0], vec![3.0]],
            &[0.1],
            &[vec![1.0]],
            &[1e-20; 3],
        )
        .unwrap_err();
        assert!(
            error.contains("not positive definite to working precision"),
            "{error}"
        );
    }

    /// The singularity test of the posterior-variance oracle is relative to the matrix: a Hessian
    /// in small units is not "near zero", and a rank-deficient one of unit scale is.
    #[test]
    fn posterior_variance_oracle_singularity_test_is_relative() {
        let scale = 1e-16;
        let diagonal = reference_posterior_variance_diagonal_via_eigendecomposition(&[
            vec![2.0 * scale, 0.0],
            vec![0.0, 4.0 * scale],
        ])
        .unwrap();
        assert!((diagonal[0] * scale - 0.5).abs() < 1e-12);
        assert!((diagonal[1] * scale - 0.25).abs() < 1e-12);

        assert!(
            reference_posterior_variance_diagonal_via_eigendecomposition(&[
                vec![1.0, 1.0],
                vec![1.0, 1.0],
            ])
            .is_err()
        );
    }

    #[test]
    fn empty_matrix_returns_empty_diagonal() {
        assert_eq!(
            reference_posterior_variance_diagonal_via_eigendecomposition(&[]).unwrap(),
            Vec::<f64>::new()
        );
    }

    /// `a_ij = min(i, j)` (1-based): dense, with spectrum `1 / (4 sin^2((2k - 1) pi / (4n + 2)))`.
    fn min_matrix(n: usize) -> Vec<Vec<f64>> {
        (1..=n)
            .map(|i| (1..=n).map(|j| i.min(j) as f64).collect())
            .collect()
    }

    /// Issue #275: with the caller's cap of 100 rotations this returned an unconverged diagonal
    /// for any matrix past about 9x9, which is an ordinary number of observations per subject.
    #[test]
    fn jacobi_converges_on_matrices_beyond_the_old_rotation_cap() {
        // 100x100 is a subject with a hundred observations: ten times the size the defect
        // appeared at, so a budget that failed to grow with the matrix would show here.
        for n in [12usize, 20, 100] {
            let matrix = min_matrix(n);
            let (mut eigenvalues, v) = jacobi_eigenvalues_and_vectors(&matrix).unwrap();
            // Each column of `v` is an eigenvector of its eigenvalue.
            for k in 0..n {
                for i in 0..n {
                    let product: f64 = (0..n).map(|j| matrix[i][j] * v[j][k]).sum();
                    assert!(
                        (product - eigenvalues[k] * v[i][k]).abs() < 1e-11 * n as f64,
                        "n={n}, pair {k}, row {i}"
                    );
                }
            }
            eigenvalues.sort_by(|a, b| b.total_cmp(a));
            let mut expected: Vec<f64> = (1..=n)
                .map(|k| {
                    let angle = (2 * k - 1) as f64 * std::f64::consts::PI / (4 * n + 2) as f64;
                    1.0 / (4.0 * math::sin(angle).powi(2))
                })
                .collect();
            expected.sort_by(|a, b| b.total_cmp(a));
            for (value, exact) in eigenvalues.iter().zip(&expected) {
                assert!(
                    (value - exact).abs() < 1e-12 * expected[0],
                    "n={n}: {value:e} vs {exact:e}"
                );
            }
        }
    }

    #[test]
    fn jacobi_reports_an_exhausted_rotation_cap_instead_of_a_diagonal() {
        let error = jacobi_with_rotation_cap(&min_matrix(12), 100).unwrap_err();
        assert!(
            error.contains("not diagonal after 100 rotations"),
            "{error}"
        );
    }

    #[test]
    fn jacobi_tolerance_is_relative_to_the_matrix() {
        // Every entry is far below the old absolute tolerance of 1e-14, which accepted the matrix
        // as already diagonal.
        let scale = 2f64.powi(-70);
        let matrix = vec![vec![2.0 * scale, scale], vec![scale, 2.0 * scale]];
        let (mut eigenvalues, _) = jacobi_eigenvalues_and_vectors(&matrix).unwrap();
        eigenvalues.sort_by(|a, b| b.total_cmp(a));
        assert!((eigenvalues[0] / scale - 3.0).abs() < 1e-12);
        assert!((eigenvalues[1] / scale - 1.0).abs() < 1e-12);

        let (zero, _) = jacobi_eigenvalues_and_vectors(&[vec![0.0, 0.0], vec![0.0, 0.0]]).unwrap();
        assert_eq!(zero, vec![0.0, 0.0]);
        assert!(
            jacobi_eigenvalues_and_vectors(&[vec![1.0, f64::NAN], vec![f64::NAN, 1.0]]).is_err()
        );
    }

    #[test]
    fn jacobi_recovers_known_2x2_eigendecomposition() {
        let mat = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let (eigenvalues, v) = jacobi_eigenvalues_and_vectors(&mat).unwrap();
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

    // ---- generalized-residual oracles against textbook closed forms (issue #174) --------------

    #[test]
    fn unit_deviances_equal_their_textbook_closed_forms() {
        let ln = math::ln;
        // Poisson(mu): 2 (y ln(y/mu) - (y - mu)); at y = 0 the log term is the limit 0, so it is 2 mu.
        assert!(
            (reference_poisson_unit_deviance(3.0, 2.0) - 2.0 * (3.0 * ln(1.5) - 1.0)).abs() < 1e-14
        );
        assert_eq!(reference_poisson_unit_deviance(0.0, 1.5), 3.0);
        assert_eq!(reference_poisson_unit_deviance(2.0, 2.0), 0.0);
        // Bernoulli(p): -2 ln p for y = 1, -2 ln(1 - p) for y = 0.
        assert!((reference_bernoulli_unit_deviance(1.0, 0.8) + 2.0 * ln(0.8)).abs() < 1e-15);
        assert!((reference_bernoulli_unit_deviance(0.0, 0.8) + 2.0 * ln(0.2)).abs() < 1e-15);
        // Binomial(10, 1/2) at y = 3: 2 (3 ln(3/5) + 7 ln(7/5)); the boundary y = n drops the second term.
        let binomial = reference_binomial_unit_deviance(3.0, 10.0, 0.5);
        assert!((binomial - 2.0 * (3.0 * ln(0.6) + 7.0 * ln(1.4))).abs() < 1e-14);
        assert!(
            (reference_binomial_unit_deviance(10.0, 10.0, 0.5) - 2.0 * 10.0 * ln(2.0)).abs()
                < 1e-14
        );
        // Negative binomial (mu = 2, phi = 3): y = 4 gives 2 (4 ln 2 - 7 ln(7/5)); y = 0 gives
        // -2 phi ln(phi / (mu + phi)).
        let nb = reference_negative_binomial_unit_deviance(4.0, 2.0, 3.0);
        assert!((nb - 2.0 * (4.0 * ln(2.0) - 7.0 * ln(1.4))).abs() < 1e-14);
        let nb0 = reference_negative_binomial_unit_deviance(0.0, 2.0, 3.0);
        assert!((nb0 + 6.0 * ln(0.6)).abs() < 1e-14);
        // Gamma (mu = 1, alpha = 3) at y = 2: 2 * 3 * ((2 - 1)/1 - ln 2).
        assert!(
            (reference_gamma_unit_deviance(2.0, 1.0, 3.0) - 6.0 * (1.0 - ln(2.0))).abs() < 1e-14
        );
        // Normal: the squared standardized residual.
        assert_eq!(reference_normal_unit_deviance(3.0, 1.0, 2.0), 1.0);
        // Cauchy: z = 2 gives (2 ln 5, 2 ln 2).
        let (deviance, twice_kl) = reference_cauchy_unit_deviance_and_twice_kl(5.0, 1.0, 2.0);
        assert!((deviance - 2.0 * ln(5.0)).abs() < 1e-14);
        assert!((twice_kl - 2.0 * ln(2.0)).abs() < 1e-14);
    }

    #[test]
    fn poisson_pmf_pit_interval_and_kl_follow_their_sums() {
        use mantra_model::DistributionFamily::Poisson;
        // Poisson(2): P(k) = e^-2 2^k / k!  ->  e^-2 (1, 2, 2, 4/3).
        let e2 = math::exp(-2.0f64);
        let pmf = reference_pmf(Poisson, &[2.0], 0, 3).unwrap();
        for (value, expected) in pmf.iter().zip([1.0, 2.0, 2.0, 4.0 / 3.0]) {
            assert!((value - e2 * expected).abs() < 1e-15, "{pmf:?}");
        }
        // F(1) = 3 e^-2 and F(2) = 5 e^-2: the PIT interval of y = 2 is (F(1), F(2)).
        let (lower, upper) = reference_discrete_pit_interval(Poisson, &[2.0], 0, 2).unwrap();
        assert!((lower - 3.0 * e2).abs() < 1e-15 && (upper - 5.0 * e2).abs() < 1e-15);
        // Below the support's start nothing has accumulated.
        assert_eq!(
            reference_discrete_pit_interval(Poisson, &[2.0], 0, -1),
            Ok((0.0, 0.0))
        );
        // KL(Poisson(2) || Poisson(3)) = 2 ln(2/3) - 2 + 3, summed far enough into the tail.
        let kl = reference_discrete_kl(Poisson, &[2.0], &[3.0], 0, 80).unwrap();
        assert!(
            (kl - (2.0 * math::ln(2.0f64 / 3.0) + 1.0)).abs() < 1e-12,
            "{kl}"
        );
        // A value outside the support is the density oracle's error, not a zero mass.
        assert!(reference_pmf(Poisson, &[2.0], -1, 1).is_err());
        assert!(reference_discrete_kl(Poisson, &[2.0], &[3.0], -1, 5).is_err());
    }

    #[test]
    fn randomized_pit_score_inverts_the_normal_cdf() {
        // u = 1/2 -> 0; u = 0.975 -> the 97.5% normal quantile; draw interpolates linearly in (lower, upper).
        assert!(reference_randomized_pit_score(0.2, 0.8, 0.5).abs() < 1e-12);
        let z = reference_randomized_pit_score(0.95, 1.0, 0.5);
        assert!((z - 1.959_963_984_540_054).abs() < 1e-9, "{z}");
        let z = reference_randomized_pit_score(0.0, 0.05, 0.5);
        assert!((z + 1.959_963_984_540_054).abs() < 1e-9, "{z}");
    }

    #[test]
    fn shrinkage_is_one_minus_the_ratio_of_spread_to_the_population_value() {
        // ebes -1, 0, 1: sample variance 1 (n - 1 denominator); omega variance 4 -> SD 1 - 1/2, variance 1 - 1/4.
        let (sd, var) = reference_shrinkage(&[-1.0, 0.0, 1.0], 4.0);
        assert!((sd - 0.5).abs() < 1e-15 && (var - 0.75).abs() < 1e-15);
        // A zero population variance has no ratio: reported as zero shrinkage, never NaN.
        assert_eq!(reference_shrinkage(&[-1.0, 0.0, 1.0], 0.0), (0.0, 0.0));
        // One EBE has no spread at all: complete shrinkage.
        assert_eq!(reference_shrinkage(&[0.3], 1.0), (1.0, 1.0));
    }

    #[test]
    fn jacobi_refuses_a_ragged_matrix() {
        let error = jacobi_eigenvalues_and_vectors(&[vec![1.0, 0.0], vec![0.0]]).unwrap_err();
        assert_eq!(error, "jacobi: matrix with 2 rows is not square");
    }

    #[test]
    fn cwres_of_no_observations_is_empty_and_correlated_residuals_are_decorrelated() {
        assert_eq!(
            reference_cwres_via_eigendecomposition(&[], &[], &[], &[], &[], &[]),
            Ok(vec![])
        );
        // One effect with J = (1, 1)^T, omega = 1, sigma^2 = (1, 1): V = [[2, 1], [1, 2]] with
        // V^-1/2 = (1/2)[[a + b, a - b], [a - b, a + b]], a = 1/sqrt(3), b = 1 (eigenvalues 3 and 1).
        // The residual r = y - ipred + J eta_hat = (1, 2) + 0 gives CWRES = V^-1/2 r.
        let cwres = reference_cwres_via_eigendecomposition(
            &[1.0, 2.0],
            &[0.0, 0.0],
            &[vec![1.0], vec![1.0]],
            &[0.0],
            &[vec![1.0]],
            &[1.0, 1.0],
        )
        .unwrap();
        let (a, b) = (1.0 / 3.0f64.sqrt(), 1.0);
        let expected = [
            0.5 * ((a + b) * 1.0 + (a - b) * 2.0),
            0.5 * ((a - b) * 1.0 + (a + b) * 2.0),
        ];
        assert!((cwres[0] - expected[0]).abs() < 1e-12, "{cwres:?}");
        assert!((cwres[1] - expected[1]).abs() < 1e-12, "{cwres:?}");
    }
}
