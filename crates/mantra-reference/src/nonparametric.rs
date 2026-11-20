//! The fixed-grid nonparametric maximum likelihood problem by multiplicative EM (issue #304;
//! Schumitzky 1991), an algorithm independent of the production interior point.
//!
//! Given `ln Psi_ik = ln p(y_i | eta_k)` on a grid, the mixing weights `p` that maximize
//! `sum_i ln sum_k p_k Psi_ik` over the simplex are a fixed point of
//! `p_k <- p_k (1/N) sum_i Psi_ik / (Psi p)_i`, which never decreases the log-likelihood (it is EM
//! with the support label as the latent variable). It converges sublinearly, so it is a reference
//! for the objective, the fitted subject densities and the certificate, not a fast solver. Weights
//! themselves are not compared: where columns of `Psi` are dependent they are not unique.

use mantra_types::math;

/// The oracle's solution.
#[derive(Debug, Clone, PartialEq)]
pub struct NpmlReference {
    pub weights: Vec<f64>,
    pub log_likelihood: f64,
    /// Each subject's `ln sum_k p_k Psi_ik`.
    pub subject_log_densities: Vec<f64>,
    /// `D_k = sum_i Psi_ik / (Psi p)_i - N` at the weights.
    pub directional_derivatives: Vec<f64>,
    pub iterations: usize,
}

fn evaluate(log_psi: &[Vec<f64>], weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
    // Each subject's density, by its own largest term, and the ratios Psi_ik / (Psi p)_i summed.
    let n = log_psi.len();
    let k = weights.len();
    let mut log_densities = Vec::with_capacity(n);
    let mut ratio_sums = vec![0.0; k];
    for row in log_psi {
        let top = row
            .iter()
            .zip(weights)
            .filter(|(_, p)| **p > 0.0)
            .map(|(l, _)| *l)
            .fold(f64::NEG_INFINITY, f64::max);
        let density: f64 = row
            .iter()
            .zip(weights)
            .map(|(l, p)| p * math::exp(l - top))
            .sum();
        for (j, l) in row.iter().enumerate() {
            ratio_sums[j] += math::exp(l - top) / density;
        }
        log_densities.push(top + math::ln(density));
    }
    (log_densities, ratio_sums)
}

/// Multiplicative EM from uniform weights until the largest directional derivative is at most
/// `tolerance` or `max_iterations` is reached.
pub fn multiplicative_em(
    log_psi: &[Vec<f64>],
    tolerance: f64,
    max_iterations: usize,
) -> NpmlReference {
    let n = log_psi.len() as f64;
    let k = log_psi.first().map_or(0, Vec::len);
    let mut weights = vec![1.0 / k as f64; k];
    let mut iterations = 0;
    loop {
        let (log_densities, ratios) = evaluate(log_psi, &weights);
        let derivatives: Vec<f64> = ratios.iter().map(|r| r - n).collect();
        let largest = derivatives
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if largest <= tolerance || iterations == max_iterations {
            return NpmlReference {
                weights,
                log_likelihood: log_densities.iter().sum(),
                subject_log_densities: log_densities,
                directional_derivatives: derivatives,
                iterations,
            };
        }
        for (p, r) in weights.iter_mut().zip(&ratios) {
            *p *= r / n;
        }
        let total: f64 = weights.iter().sum();
        for p in &mut weights {
            *p /= total;
        }
        iterations += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two subjects, each likely only at its own point: the weights are one half each, and the
    /// log-likelihood is `ln(1/2)` twice.
    #[test]
    fn two_separated_subjects_take_half_the_weight_each() {
        let log_psi = vec![vec![0.0, -50.0], vec![-50.0, 0.0]];
        let fit = multiplicative_em(&log_psi, 1e-12, 10_000);
        assert!((fit.weights[0] - 0.5).abs() < 1e-9);
        assert!((fit.log_likelihood - 2.0 * math::ln(0.5)).abs() < 1e-9);
    }
}
