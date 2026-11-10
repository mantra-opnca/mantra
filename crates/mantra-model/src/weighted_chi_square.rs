//! The distribution of a nonnegative combination of independent one-degree chi-squares,
//! `Q = sum_j rho_j Z_j^2` with `Z_j` standard normal (issue #195): the local reference of a
//! likelihood-ratio or score statistic whose limit is a quadratic form in a Gaussian vector with
//! covariance other than the information's inverse (Kent 1982), with `rho` the eigenvalues of
//! `H^-1/2 J H^-1/2`.
//!
//! The method is Ruben's (1962) expansion in central chi-square distributions, in Farebrother's
//! (1984) form with the scale `beta = rho_min`: with `c_j = 1 - beta/rho_j` in `[0, 1)`,
//!
//! ```text
//! P(Q <= x) = sum_{k >= 0} a_k P(chi2_{n + 2k} <= x / beta),
//! a_0 = prod_j (beta/rho_j)^(1/2),   sum_k a_k z^k = a_0 prod_j (1 - c_j z)^(-1/2),
//! ```
//!
//! and every `a_k` is nonnegative with `sum a_k = 1`. That gives the truncation a rigorous
//! absolute bound, `1 - sum_{k <= K} a_k`, which holds for the distribution function and the
//! survival function alike ([`WeightedChiSquare::truncation_bound`]): there is no oscillatory
//! integral to bound and no convergence factor to tune. The coefficients come from the order-`m`
//! recurrence of `D(z) F'(z) = N(z) F(z)` with `D = prod_j (1 - c_j z)` (O(m) per term, not the
//! O(k) of the textbook `g_r` recursion), and the central chi-square terms by the upward
//! recursion in the degrees of freedom, a sum of positive increments for the survival function.
//! The series converges at the geometric rate `1 - rho_min/rho_max`; a spread of weights that would
//! need more than [`MAX_TERMS`] terms is refused by name, never truncated quietly.
//!
//! Only the scale-free ratios `rho_j / rho_max` and `x / rho_max` matter: the value of the
//! distribution function does not depend on the units of `rho`. A textbook numerical utility in
//! the sense of [`crate::special_functions`]; the independent references it is tested against
//! (Imhof's integral by high-precision quadrature, a Monte Carlo draw, closed forms) are in
//! `validation/critical_values/`.

use crate::chi_square;
use crate::special_functions::ln_gamma;
use mantra_types::math;
use mantra_types::{MantraError, Result};

/// The series stops where the unused mass of its coefficients is at most this (an absolute
/// probability).
pub const TRUNCATION_TOLERANCE: f64 = 1e-13;

/// The longest series built. At the rate `1 - rho_min/rho_max`, reaching [`TRUNCATION_TOLERANCE`]
/// needs `ln(1e-13) / ln(1 - rho_min/rho_max)` terms: a spread of weights of about `1e5` is the
/// end of what this admits.
pub const MAX_TERMS: usize = 5_000_000;

/// The weights agree to within this relative spread, so the distribution is one scaled chi-square.
const EQUAL_WEIGHTS_RELATIVE_SPREAD: f64 = 1e-14;

/// The distribution of `sum_j rho_j Z_j^2` for the positive weights it was built from.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedChiSquare {
    /// The positive weights, descending.
    weights: Vec<f64>,
    /// Ruben's scale `beta`, the smallest weight.
    beta: f64,
    /// `a_0, a_1, ..., a_K`.
    coefficients: Vec<f64>,
    /// `1 - sum_k a_k`, the absolute bound on every probability this reports.
    truncation: f64,
}

impl WeightedChiSquare {
    /// The distribution of `sum_j weights[j] Z_j^2`. A weight of exactly zero contributes nothing
    /// and is dropped; a negative or non-finite weight, or no positive weight, is refused by name
    /// (a quadratic form that is not positive semidefinite is not this distribution), as is a
    /// spread of weights beyond [`MAX_TERMS`] terms.
    pub fn new(weights: &[f64]) -> Result<Self> {
        if let Some(bad) = weights.iter().find(|w| !w.is_finite() || **w < 0.0) {
            return Err(MantraError::Validation(format!(
                "a weighted chi-square needs finite nonnegative weights, got {bad}"
            )));
        }
        let mut positive: Vec<f64> = weights.iter().copied().filter(|w| *w > 0.0).collect();
        if positive.is_empty() {
            return Err(MantraError::Validation(
                "a weighted chi-square needs at least one positive weight".into(),
            ));
        }
        positive.sort_by(|a, b| b.total_cmp(a));
        let largest = positive[0];
        let beta = positive[positive.len() - 1];
        if (largest - beta) <= EQUAL_WEIGHTS_RELATIVE_SPREAD * largest {
            return Ok(Self {
                weights: positive,
                beta,
                coefficients: vec![1.0],
                truncation: 0.0,
            });
        }
        let shrink: Vec<f64> = positive.iter().map(|w| 1.0 - beta / w).collect();
        let (coefficients, truncation) = ruben_coefficients(&shrink)?;
        Ok(Self {
            weights: positive,
            beta,
            coefficients,
            truncation,
        })
    }

    /// The positive weights, descending.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The number of series terms (`1` for equal weights, which are one scaled chi-square).
    pub fn terms(&self) -> usize {
        self.coefficients.len()
    }

    /// The absolute bound on the error of every probability and quantile level this reports:
    /// the unused mass of the series (`0` for equal weights), plus nothing else, since the
    /// central chi-square terms are evaluated to rounding.
    pub fn truncation_bound(&self) -> f64 {
        self.truncation
    }

    /// `E Q = sum_j rho_j`.
    pub fn mean(&self) -> f64 {
        self.weights.iter().sum()
    }

    /// `Var Q = 2 sum_j rho_j^2`.
    pub fn variance(&self) -> f64 {
        2.0 * self.weights.iter().map(|w| w * w).sum::<f64>()
    }

    /// `P(Q <= x)`; `0` for `x <= 0`.
    pub fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        self.series(x, Tail::Lower).clamp(0.0, 1.0)
    }

    /// `P(Q > x)`, summed from the upper tails of the chi-square terms (never `1 - cdf`), so a
    /// small probability keeps its relative precision down to [`Self::truncation_bound`].
    pub fn sf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 1.0;
        }
        self.series(x, Tail::Upper).clamp(0.0, 1.0)
    }

    /// The smallest `x` with `cdf(x) >= p`, to the bisection's precision. The level is resolved to
    /// [`Self::truncation_bound`]: a `p` closer to `0` or `1` than that is refused by name.
    pub fn quantile(&self, p: f64) -> Result<f64> {
        if !(p > 0.0 && p < 1.0) {
            return Err(MantraError::Validation(format!(
                "a weighted chi-square quantile's probability must lie in (0, 1), got {p}"
            )));
        }
        if p.min(1.0 - p) <= self.truncation {
            return Err(MantraError::Numerical(format!(
                "the level {p} is not resolved by a series truncated at {:e}",
                self.truncation
            )));
        }
        // Chebyshev brackets the upper end; the lower end is zero.
        let tail = 1.0 - p;
        let below = |x: f64| {
            if p <= 0.5 {
                self.cdf(x) < p
            } else {
                self.sf(x) > tail
            }
        };
        let mut upper = (self.mean() + 10.0 * self.variance().sqrt()).max(1.0);
        let mut lower = 0.0_f64;
        let mut guard = 0;
        while below(upper) {
            lower = upper;
            upper *= 2.0;
            guard += 1;
            if guard > 1100 {
                return Err(MantraError::Numerical(
                    "the weighted chi-square quantile could not be bracketed".into(),
                ));
            }
        }
        for _ in 0..200 {
            let middle = 0.5 * (lower + upper);
            if middle <= lower || middle >= upper {
                break;
            }
            if below(middle) {
                lower = middle;
            } else {
                upper = middle;
            }
        }
        Ok(0.5 * (lower + upper))
    }

    /// `sum_k a_k T_k(x / beta)` with `T_k` the lower or upper tail of `chi2_{n + 2k}`, `n` the
    /// number of weights.
    fn series(&self, x: f64, tail: Tail) -> f64 {
        let y = x / self.beta;
        let n = self.weights.len();
        let mut term = match tail {
            Tail::Lower => chi_square::cdf(y, n),
            Tail::Upper => chi_square::sf(y, n),
        };
        // ln of (y/2)^(nu/2) e^(-y/2) / Gamma(nu/2 + 1) for nu = n, the step between the tails of
        // chi2_nu and chi2_{nu+2}.
        let half = 0.5 * y;
        let ln_half = math::ln(half);
        let mut ln_step = 0.5 * n as f64 * ln_half - half - ln_gamma(0.5 * n as f64 + 1.0);
        let mut total = 0.0;
        for (k, a) in self.coefficients.iter().enumerate() {
            total += a * term;
            let increment = math::exp(ln_step);
            match tail {
                Tail::Lower => term = (term - increment).max(0.0),
                Tail::Upper => term += increment,
            }
            // Gamma(nu/2 + 2) = (nu/2 + 1) Gamma(nu/2 + 1), with nu = n + 2k.
            ln_step += ln_half - math::ln(k as f64 + 0.5 * n as f64 + 1.0);
        }
        total
    }
}

#[derive(Clone, Copy)]
enum Tail {
    Lower,
    Upper,
}

/// Ruben's coefficients `a_k` for `c_j = 1 - beta/rho_j` and the mass of the series left unused.
fn ruben_coefficients(shrink: &[f64]) -> Result<(Vec<f64>, f64)> {
    let m = shrink.len();
    // D(z) = prod_j (1 - c_j z), N(z) = (1/2) sum_j c_j prod_{i != j} (1 - c_i z).
    let mut d = vec![1.0];
    for &c in shrink {
        d = multiply_linear(&d, c);
    }
    let mut n = vec![0.0; m];
    for j in 0..m {
        let mut product = vec![1.0];
        for (i, &c) in shrink.iter().enumerate() {
            if i != j {
                product = multiply_linear(&product, c);
            }
        }
        for (slot, value) in n.iter_mut().zip(&product) {
            *slot += 0.5 * shrink[j] * value;
        }
    }
    // a_0 = prod_j sqrt(1 - c_j), computed as a sum of logs.
    let ln_a0: f64 = shrink.iter().map(|c| 0.5 * math::ln_1p(-c)).sum();
    let mut a = vec![math::exp(ln_a0)];
    let mut covered = a[0];
    // (k + 1) a_{k+1} = sum_{i=0}^{m-1} n_i a_{k-i} - sum_{i=1}^{m} d_i (k + 1 - i) a_{k+1-i}.
    while 1.0 - covered > TRUNCATION_TOLERANCE {
        if a.len() >= MAX_TERMS {
            let spread = shrink
                .iter()
                .map(|c| 1.0 / (1.0 - c))
                .fold(f64::NEG_INFINITY, f64::max);
            return Err(MantraError::Numerical(format!(
                "the weights span a ratio of {spread:.3e}, which needs more than {MAX_TERMS} terms \
                 of Ruben's series to resolve the distribution to {TRUNCATION_TOLERANCE:e}"
            )));
        }
        let k = a.len() - 1;
        let mut sum = 0.0;
        for (i, ni) in n.iter().enumerate().take(m) {
            if i > k {
                break;
            }
            sum += ni * a[k - i];
        }
        for (i, di) in d.iter().enumerate().skip(1) {
            if i > k + 1 {
                break;
            }
            sum -= di * ((k + 1 - i) as f64) * a[k + 1 - i];
        }
        let next = (sum / (k as f64 + 1.0)).max(0.0);
        covered += next;
        a.push(next);
    }
    Ok((a, (1.0 - covered).max(0.0)))
}

/// The coefficients of `p(z) (1 - c z)`.
fn multiply_linear(p: &[f64], c: f64) -> Vec<f64> {
    let mut out = vec![0.0; p.len() + 1];
    for (i, v) in p.iter().enumerate() {
        out[i] += v;
        out[i + 1] -= c * v;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_weights_are_a_scaled_chi_square() {
        let q = WeightedChiSquare::new(&[2.5, 2.5, 2.5]).unwrap();
        assert_eq!(q.terms(), 1);
        for x in [0.3, 2.0, 7.5, 21.0] {
            assert!((q.cdf(x) - chi_square::cdf(x / 2.5, 3)).abs() < 1e-14);
            assert!((q.sf(x) - chi_square::sf(x / 2.5, 3)).abs() < 1e-14);
        }
        let level = q.quantile(0.95).unwrap();
        assert!((level - 2.5 * chi_square::quantile(0.95, 3).unwrap()).abs() < 1e-9);
    }

    #[test]
    fn a_zero_weight_contributes_nothing_and_the_scale_is_free() {
        let a = WeightedChiSquare::new(&[3.0, 1.0, 0.0]).unwrap();
        let b = WeightedChiSquare::new(&[3.0, 1.0]).unwrap();
        let scaled = WeightedChiSquare::new(&[3.0e6, 1.0e6]).unwrap();
        assert_eq!(a.weights(), b.weights());
        assert!((a.sf(4.0) - b.sf(4.0)).abs() == 0.0);
        assert!((b.sf(4.0) - scaled.sf(4.0e6)).abs() < 1e-14);
    }

    // The series (Ruben) against Imhof's integral by 30-digit mpmath quadrature
    // (`validation/scripts/critical_values_oracle.py`), a different algorithm and language.
    #[test]
    fn the_survival_function_matches_the_imhof_integral() {
        let cases: [(&[f64], f64, f64); 5] = [
            (&[1.0, 0.5], 1.5, 0.357_767_755_546_631),
            (&[2.0, 1.0, 0.25], 4.0, 0.281_636_845_132_750_1),
            (&[1.0, 1.0, 0.1], 5.0, 0.086_525_185_794_268_4),
            (&[3.0, 0.3], 10.0, 0.072_475_643_484_428_98),
            (&[1.0, 0.8, 0.6, 0.4, 0.2], 6.0, 0.088_061_747_668_222_64),
        ];
        for (weights, x, expected) in cases {
            let q = WeightedChiSquare::new(weights).unwrap();
            assert!(
                (q.sf(x) - expected).abs() < 1e-12,
                "{weights:?} at {x}: {} vs {expected}",
                q.sf(x)
            );
            assert!((q.cdf(x) + q.sf(x) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn the_coefficient_recurrence_agrees_with_the_textbook_recursion() {
        // a_k = (1/k) sum_{r=1}^k g_r a_{k-r}, g_r = (1/2) sum_j c_j^r.
        let weights = [2.0, 1.5, 1.0, 0.7];
        let q = WeightedChiSquare::new(&weights).unwrap();
        let beta = 0.7;
        let c: Vec<f64> = weights.iter().map(|w| 1.0 - beta / w).collect();
        let mut a = vec![c.iter().map(|c| (1.0 - c).sqrt()).product::<f64>()];
        for k in 1..60.min(q.terms()) {
            let mut s = 0.0;
            for r in 1..=k {
                let g: f64 = 0.5 * c.iter().map(|c| c.powi(r as i32)).sum::<f64>();
                s += g * a[k - r];
            }
            a.push(s / k as f64);
        }
        for (k, expected) in a.iter().enumerate() {
            assert!(
                (q.coefficients[k] - expected).abs() < 1e-13,
                "a_{k}: {} vs {expected}",
                q.coefficients[k]
            );
        }
        assert!(q.truncation_bound() <= TRUNCATION_TOLERANCE);
        assert!(q.coefficients.iter().all(|a| *a >= 0.0));
    }

    #[test]
    fn the_quantile_inverts_the_distribution_function_and_the_mean_is_the_sum() {
        let q = WeightedChiSquare::new(&[2.0, 1.0, 0.25]).unwrap();
        for p in [0.01, 0.5, 0.95, 0.999] {
            let x = q.quantile(p).unwrap();
            let back = if p <= 0.5 { q.cdf(x) } else { 1.0 - q.sf(x) };
            assert!((back - p).abs() < 1e-12, "{p}: {back}");
        }
        assert_eq!(q.mean(), 3.25);
        assert!((q.variance() - 2.0 * (4.0 + 1.0 + 0.0625)).abs() < 1e-15);
    }

    #[test]
    fn invalid_weights_and_extreme_spreads_and_levels_are_refused_by_name() {
        assert!(WeightedChiSquare::new(&[]).is_err());
        assert!(WeightedChiSquare::new(&[0.0, 0.0]).is_err());
        assert!(WeightedChiSquare::new(&[1.0, -1e-3]).is_err());
        assert!(WeightedChiSquare::new(&[1.0, f64::NAN]).is_err());
        let error = WeightedChiSquare::new(&[1.0, 1e-9])
            .unwrap_err()
            .to_string();
        assert!(error.contains("terms of Ruben's series"), "{error}");
        let q = WeightedChiSquare::new(&[1.0, 0.5]).unwrap();
        assert!(q.quantile(0.0).is_err() && q.quantile(1.0).is_err());
        assert!(q.quantile(1e-15).is_err());
    }
}
