//! The exact log-sum-exp combination of a finite mixture's component terms: the one owner of the
//! arithmetic both the population mixture (`mixture_information.rs`, issue #175) and the segmented
//! occasion objective (`segmented_mixture_closure.rs`, issue #293) take.
//!
//! For components with log terms `a_k = ln w_k - nll_k`, the mixture's negative log-likelihood is
//! `-ln sum_k exp(a_k)`, the posterior weights `P_k = exp(a_k - LSE)`, and with each component's
//! gradient `g_k` and Hessian `H_k` of `-a_k` over the caller's coordinates,
//!
//! ```text
//! gradient = sum_k P_k g_k
//! hessian  = sum_k P_k (H_k - (g_k - g)(g_k - g)^T)
//! ```
//!
//! The dispersion term belongs to the Hessian: leaving it out is the weighted mean of the
//! components' curvatures, which is not the mixture's.

use mantra_types::math;

use crate::zero_matrix;

/// A mixture's log-sum-exp combination.
pub(crate) struct LogSumExpMixture {
    /// `ln sum_k exp(a_k)`.
    pub log_marginal: f64,
    /// `P_k`, in component order.
    pub posterior: Vec<f64>,
    /// `sum_k P_k g_k`.
    pub gradient: Vec<f64>,
    /// `sum_k P_k (H_k - (g_k - g)(g_k - g)^T)`; empty where no Hessians were given.
    pub hessian: Vec<Vec<f64>>,
    /// Each component's share `P_k (H_k - (g_k - g)(g_k - g)^T)`; empty where no Hessians were
    /// given.
    pub shares: Vec<Vec<Vec<f64>>>,
}

/// Combines components with log terms `ln_terms`, gradients `gradients` (each of `dimension`) and,
/// where given, Hessians `hessians`, in component order.
pub(crate) fn log_sum_exp_mixture(
    ln_terms: &[f64],
    gradients: &[Vec<f64>],
    hessians: Option<&[Vec<Vec<f64>>]>,
    dimension: usize,
) -> LogSumExpMixture {
    let log_marginal = math::log_sum_exp(ln_terms);
    let posterior: Vec<f64> = ln_terms
        .iter()
        .map(|term| math::exp(term - log_marginal))
        .collect();

    let mut g_bar = vec![0.0; dimension];
    for (probability, gradient) in posterior.iter().zip(gradients) {
        for (total, value) in g_bar.iter_mut().zip(gradient) {
            *total += probability * value;
        }
    }

    let with_hessian = hessians.is_some();
    let mut hessian = zero_matrix(if with_hessian { dimension } else { 0 });
    let mut shares: Vec<Vec<Vec<f64>>> = Vec::with_capacity(gradients.len());
    if let Some(hessians) = hessians {
        for ((probability, component_hessian), component_gradient) in
            posterior.iter().zip(hessians).zip(gradients)
        {
            let mut share = zero_matrix(dimension);
            for a in 0..dimension {
                let da = component_gradient[a] - g_bar[a];
                for b in 0..dimension {
                    let db = component_gradient[b] - g_bar[b];
                    share[a][b] = probability * (component_hessian[a][b] - da * db);
                    hessian[a][b] += share[a][b];
                }
            }
            shares.push(share);
        }
    }
    LogSumExpMixture {
        log_marginal,
        posterior,
        gradient: g_bar,
        hessian,
        shares,
    }
}
