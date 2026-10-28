//! An independent reference for `PriorMomentGaussianContinuous` (issue #222, research pilot).
//!
//! It shares no algorithm with production: its rule is this crate's Newton-iterated Hermite rule
//! (`agq::hermite_rule`, physicists' nodes scaled by `sqrt 2`), not production's closed-form
//! nodes; `eta = L z` uses this crate's own Cholesky factor of Omega, not the moving basis; the
//! moments are a plain two-pass sum; and the negative log density is formed by its own Cholesky
//! solve. Derivatives are central differences of this function, taken by the caller.

use crate::agq::{cholesky_lower, hermite_rule};
use mantra_types::math;
use std::f64::consts::PI;

/// Which law the reference evaluates: the declared one, or a plausible wrong one a test shows
/// production is far from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MomentVariant {
    /// `m = E[f(L z)]`, `V = Cov[f(L z)] + R`.
    Correct,
    /// The zero-centred mean `f(0)` in place of the prior mean, with the prior covariance: the
    /// first-order law's mean carried into the moment law.
    UnshiftedMean,
}

/// The prior moments `(m, V)` of `predictions(eta)` under `eta ~ N(0, omega)` by a product rule of
/// `points` per dimension, plus `residual_variance` on the diagonal.
pub fn prior_moments(
    predictions: &dyn Fn(&[f64]) -> Vec<f64>,
    residual_variance: &[f64],
    omega: &[Vec<f64>],
    points: usize,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let q = omega.len();
    let lower = cholesky_lower(omega).ok_or("omega is not positive definite")?;
    let rule: Vec<(f64, f64)> = hermite_rule(points)
        .into_iter()
        .map(|(x, w)| (x * 2.0_f64.sqrt(), w))
        .collect();
    let mut nodes: Vec<(Vec<f64>, f64)> = vec![(Vec::new(), 1.0)];
    for _ in 0..q {
        let mut next = Vec::with_capacity(nodes.len() * rule.len());
        for (z, weight) in &nodes {
            for &(x, w) in &rule {
                let mut point = z.clone();
                point.push(x);
                next.push((point, weight * w));
            }
        }
        nodes = next;
    }
    let values: Vec<(Vec<f64>, f64)> = nodes
        .iter()
        .map(|(z, weight)| {
            let eta: Vec<f64> = (0..q)
                .map(|i| (0..=i).map(|j| lower[i][j] * z[j]).sum())
                .collect();
            (predictions(&eta), *weight)
        })
        .collect();
    let n = residual_variance.len();
    let mut mean = vec![0.0; n];
    for (f, w) in &values {
        for i in 0..n {
            mean[i] += w * f[i];
        }
    }
    let mut covariance = vec![vec![0.0; n]; n];
    for (f, w) in &values {
        for i in 0..n {
            for k in 0..n {
                covariance[i][k] += w * (f[i] - mean[i]) * (f[k] - mean[k]);
            }
        }
    }
    for i in 0..n {
        covariance[i][i] += residual_variance[i];
    }
    Ok((mean, covariance))
}

/// The negative log density of `observations` under the prior-moment Gaussian law (or `variant`).
pub fn prior_moment_gaussian_nll(
    observations: &[f64],
    predictions: &dyn Fn(&[f64]) -> Vec<f64>,
    residual_variance: &[f64],
    omega: &[Vec<f64>],
    points: usize,
    variant: MomentVariant,
) -> Result<f64, String> {
    let (mut mean, covariance) = prior_moments(predictions, residual_variance, omega, points)?;
    if variant == MomentVariant::UnshiftedMean {
        mean = predictions(&vec![0.0; omega.len()]);
    }
    let n = observations.len();
    let lower = cholesky_lower(&covariance).ok_or("V is not positive definite")?;
    let residual: Vec<f64> = (0..n).map(|i| observations[i] - mean[i]).collect();
    let mut y = vec![0.0; n];
    for i in 0..n {
        y[i] = (residual[i] - (0..i).map(|j| lower[i][j] * y[j]).sum::<f64>()) / lower[i][i];
    }
    let quadratic: f64 = y.iter().map(|v| v * v).sum();
    let log_det: f64 = 2.0 * (0..n).map(|i| math::ln(lower[i][i])).sum::<f64>();
    Ok(0.5 * (n as f64 * math::ln(2.0 * PI) + log_det + quadratic))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// For `f(eta) = c e^eta` the exact moments are `c e^(w/2)` and `c^2 (e^(2w) - e^w)`; the rule
    /// approaches them as it grows, and integrates the linear case exactly with three points.
    #[test]
    fn the_rule_converges_to_the_exponential_moments_and_is_exact_on_a_line() {
        let (c, omega) = (2.0, 0.3_f64);
        let f = |eta: &[f64]| vec![c * math::exp(eta[0])];
        let exact_mean = c * math::exp(omega / 2.0);
        let exact_var = c * c * (math::exp(2.0 * omega) - math::exp(omega));
        let mut previous = f64::INFINITY;
        for points in [3, 5, 9, 15] {
            let (m, v) = prior_moments(&f, &[0.0], &[vec![omega]], points).unwrap();
            let error = (m[0] - exact_mean).abs() + (v[0][0] - exact_var).abs();
            assert!(error < previous, "{points}: {error} after {previous}");
            previous = error;
        }
        assert!(previous < 1e-12, "{previous}");
        let line = |eta: &[f64]| vec![1.0 + 3.0 * eta[0] - eta[1], 2.0 * eta[1]];
        let omega2 = vec![vec![0.4, 0.1], vec![0.1, 0.2]];
        let (m, v) = prior_moments(&line, &[0.5, 0.5], &omega2, 3).unwrap();
        assert!((m[0] - 1.0).abs() < 1e-14 && m[1].abs() < 1e-14);
        // J Omega J^T + R, J = [[3, -1], [0, 2]].
        let expected = [
            [9.0 * 0.4 - 6.0 * 0.1 + 0.2 + 0.5, 6.0 * 0.1 - 2.0 * 0.2],
            [6.0 * 0.1 - 2.0 * 0.2, 4.0 * 0.2 + 0.5],
        ];
        for i in 0..2 {
            for k in 0..2 {
                assert!((v[i][k] - expected[i][k]).abs() < 1e-13, "{v:?}");
            }
        }
    }
}
