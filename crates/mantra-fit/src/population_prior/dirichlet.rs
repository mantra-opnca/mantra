//! A Dirichlet over a population mixture's fitted class weights (issue #494,
//! `docs/population-priors.md` section 19), on the additive-log-ratio chart `a_j = ln(pi_j /
//! pi_K)` its weights are fitted on:
//!
//! ```text
//! -log p = -sum_k (alpha_k - 1) ln pi_k + sum_k ln Gamma(alpha_k) - ln Gamma(sum_k alpha_k)
//! ```
//!
//! a density on `(pi_1, ..., pi_{K-1})`, evaluated at the chart's point with no Jacobian, as every
//! natural-measure factor is. A sampler adds `-ln|d pi / d a| = -sum_k ln pi_k`
//! ([`Self::jacobian`](DirichletDensity::jacobian)), which makes the density on the chart that of
//! `sum_k alpha_k ln pi_k`. Since `d ln pi_k / d a_j = [k = j] - pi_j`, both are
//! `-sum_k c_k ln pi_k` with gradient `C pi_j - c_j` and Hessian `C (diag(pi) - pi pi')`, `C = sum_k
//! c_k`.

use mantra_model::special::ln_gamma;
use mantra_types::math;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DirichletDensity {
    /// One concentration a class, in the mixture's order; the last is the chart's reference.
    pub(crate) alpha: Vec<f64>,
    /// `sum_k ln Gamma(alpha_k) - ln Gamma(sum_k alpha_k)`.
    constant: f64,
}

/// `ln pi` at the chart point `a`.
pub(crate) fn log_weights(a: &[f64]) -> Vec<f64> {
    let mut terms = a.to_vec();
    terms.push(0.0);
    let total = math::log_sum_exp(&terms);
    terms.iter().map(|term| term - total).collect()
}

/// `-sum_k c_k ln pi_k`, its gradient and its Hessian over the chart.
pub(crate) fn weighted(c: &[f64], a: &[f64]) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let logs = log_weights(a);
    let total: f64 = c.iter().sum();
    let pi: Vec<f64> = logs[..a.len()].iter().map(|&l| math::exp(l)).collect();
    let value = -c.iter().zip(&logs).map(|(c, l)| c * l).sum::<f64>();
    let gradient = pi.iter().zip(c).map(|(pi, c)| total * pi - c).collect();
    let hessian = (0..a.len())
        .map(|i| {
            (0..a.len())
                .map(|j| total * (if i == j { pi[i] } else { 0.0 } - pi[i] * pi[j]))
                .collect()
        })
        .collect();
    (value, gradient, hessian)
}

impl DirichletDensity {
    pub(crate) fn new(alpha: Vec<f64>) -> Self {
        let constant =
            alpha.iter().map(|&a| ln_gamma(a)).sum::<f64>() - ln_gamma(alpha.iter().sum());
        Self { alpha, constant }
    }

    /// `(-log p, gradient, Hessian)` at the chart point `a`.
    pub(crate) fn term(&self, a: &[f64]) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        let excess: Vec<f64> = self.alpha.iter().map(|alpha| alpha - 1.0).collect();
        let (value, gradient, hessian) = weighted(&excess, a);
        (value + self.constant, gradient, hessian)
    }

    /// The Hessian where it is positive semidefinite, and zero where the density has no mode in
    /// the interior (`sum_k alpha_k < K`).
    pub(crate) fn metric(&self, a: &[f64]) -> Vec<Vec<f64>> {
        let excess: Vec<f64> = self.alpha.iter().map(|alpha| alpha - 1.0).collect();
        let (_, _, mut hessian) = weighted(&excess, a);
        if excess.iter().sum::<f64>() < 0.0 {
            hessian.iter_mut().flatten().for_each(|value| *value = 0.0);
        }
        hessian
    }

    /// `-ln|d pi / d a|` at `a`, and its gradient.
    pub(crate) fn jacobian(classes: usize, a: &[f64]) -> (f64, Vec<f64>) {
        let (value, gradient, _) = weighted(&vec![1.0; classes], a);
        (value, gradient)
    }

    /// A draw's chart point, from one gamma draw a class.
    pub(crate) fn draw(&self, mut gamma: impl FnMut(f64) -> f64) -> Vec<f64> {
        let logs: Vec<f64> = self.alpha.iter().map(|&a| math::ln(gamma(a))).collect();
        let reference = logs[logs.len() - 1];
        logs[..logs.len() - 1]
            .iter()
            .map(|log| log - reference)
            .collect()
    }
}
