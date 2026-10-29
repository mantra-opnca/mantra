//! Independent oracles for population priors (issue #202, `docs/population-priors.md`).
//!
//! Textbook densities written directly on the covariance matrix and the parameter values, with
//! this crate's own determinant, inverse, normal CDF and `ln Gamma`. They share no algorithm with
//! `mantra-fit`'s `population_prior`, which works through Cholesky factors in the fit's chart.

use crate::likelihood::{
    reference_determinant, reference_ln_gamma, reference_matrix_inverse, reference_normal_cdf,
};
use mantra_types::math;
use std::f64::consts::PI;

/// The covariance `L L^T` from row-major log-Cholesky coordinates (`ln L_ii`, `L_ij`).
pub fn reference_log_cholesky_covariance(q: usize, coordinates: &[f64]) -> Vec<Vec<f64>> {
    let mut lower = vec![vec![0.0; q]; q];
    let mut k = 0;
    for (i, row) in lower.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate().take(i + 1) {
            *entry = if i == j {
                math::exp(coordinates[k])
            } else {
                coordinates[k]
            };
            k += 1;
        }
    }
    (0..q)
        .map(|i| {
            (0..q)
                .map(|j| (0..q).map(|m| lower[i][m] * lower[j][m]).sum())
                .collect()
        })
        .collect()
}

/// `-ln p(Omega)` of the inverse-Wishart with `nu` degrees of freedom and scale `psi`
/// (Stan Functions Reference, *Inverse Wishart distribution*):
/// `p = |Psi|^(nu/2) / (2^(nu q/2) Gamma_q(nu/2)) |Omega|^-(nu+q+1)/2 exp(-tr(Psi Omega^-1)/2)`.
pub fn reference_inverse_wishart_nll(
    omega: &[Vec<f64>],
    nu: f64,
    psi: &[Vec<f64>],
) -> Result<f64, String> {
    let q = omega.len();
    let qf = q as f64;
    let det_omega = reference_determinant(omega)?;
    let det_psi = reference_determinant(psi)?;
    if det_omega <= 0.0 || det_psi <= 0.0 {
        return Err("inverse-Wishart needs positive definite matrices".into());
    }
    let inverse = reference_matrix_inverse(omega)?;
    let trace: f64 = (0..q)
        .map(|i| (0..q).map(|k| psi[i][k] * inverse[k][i]).sum::<f64>())
        .sum();
    let ln_gamma_q = qf * (qf - 1.0) / 4.0 * math::ln(PI)
        + (1..=q)
            .map(|j| reference_ln_gamma(nu / 2.0 + (1.0 - j as f64) / 2.0))
            .sum::<f64>();
    let ln_p = 0.5 * nu * math::ln(det_psi)
        - 0.5 * nu * qf * math::ln(2.0_f64)
        - ln_gamma_q
        - 0.5 * (nu + qf + 1.0) * math::ln(det_omega)
        - 0.5 * trace;
    Ok(-ln_p)
}

/// `-ln p(v)` of a normal truncated to `(lower, upper)`.
pub fn reference_truncated_normal_nll(
    v: f64,
    mean: f64,
    sd: f64,
    lower: Option<f64>,
    upper: Option<f64>,
) -> f64 {
    let z = (v - mean) / sd;
    let mass = upper.map_or(1.0, |u| reference_normal_cdf((u - mean) / sd))
        - lower.map_or(0.0, |l| reference_normal_cdf((l - mean) / sd));
    0.5 * z * z + math::ln(sd) + 0.5 * math::ln(2.0 * PI) + math::ln(mass)
}

/// `-ln p(v)` of a multivariate normal with covariance `covariance`.
pub fn reference_multivariate_normal_nll(
    v: &[f64],
    mean: &[f64],
    covariance: &[Vec<f64>],
) -> Result<f64, String> {
    let k = v.len();
    let inverse = reference_matrix_inverse(covariance)?;
    let r: Vec<f64> = v.iter().zip(mean).map(|(a, b)| a - b).collect();
    let quadratic: f64 = (0..k)
        .map(|i| (0..k).map(|j| r[i] * inverse[i][j] * r[j]).sum::<f64>())
        .sum();
    let det = reference_determinant(covariance)?;
    Ok(0.5 * quadratic + 0.5 * (k as f64 * math::ln(2.0 * PI) + math::ln(det)))
}

/// The Gaussian update: with a quadratic likelihood of precision `h_d` about `x_hat` and a
/// Gaussian prior `N(mu, c)`, the posterior precision `h_d + c^-1` and mean
/// `(h_d + c^-1)^-1 (h_d x_hat + c^-1 mu)`.
pub fn reference_gaussian_update(
    h_d: &[Vec<f64>],
    x_hat: &[f64],
    c: &[Vec<f64>],
    mu: &[f64],
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let k = x_hat.len();
    let c_inverse = reference_matrix_inverse(c)?;
    let precision: Vec<Vec<f64>> = (0..k)
        .map(|i| (0..k).map(|j| h_d[i][j] + c_inverse[i][j]).collect())
        .collect();
    let rhs: Vec<f64> = (0..k)
        .map(|i| {
            (0..k)
                .map(|j| h_d[i][j] * x_hat[j] + c_inverse[i][j] * mu[j])
                .sum()
        })
        .collect();
    let covariance = reference_matrix_inverse(&precision)?;
    let mean = (0..k)
        .map(|i| (0..k).map(|j| covariance[i][j] * rhs[j]).sum())
        .collect();
    Ok((mean, precision))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_one_dimensional_inverse_wishart_is_the_inverse_gamma() {
        // IW_1(nu, psi) on a variance is inverse-gamma(nu/2, psi/2).
        let (nu, psi, x) = (7.0, 0.6, 0.13);
        let iw = reference_inverse_wishart_nll(&[vec![x]], nu, &[vec![psi]]).unwrap();
        let (a, b) = (nu / 2.0, psi / 2.0);
        let ig = -(a * math::ln(b) - reference_ln_gamma(a) - (a + 1.0) * math::ln(x) - b / x);
        assert!((iw - ig).abs() < 1e-12, "{iw} vs {ig}");
    }

    #[test]
    fn the_gaussian_update_of_a_scalar_is_the_precision_weighted_mean() {
        let (mean, precision) =
            reference_gaussian_update(&[vec![4.0]], &[1.0], &[vec![0.5]], &[3.0]).unwrap();
        assert!((precision[0][0] - 6.0).abs() < 1e-14);
        assert!((mean[0] - (4.0 * 1.0 + 2.0 * 3.0) / 6.0).abs() < 1e-14);
    }
}
