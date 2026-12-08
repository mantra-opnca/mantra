//! The chi-square distribution: distribution function, survival function and quantile, on the
//! regularized incomplete gamma functions of [`crate::special_functions`]. This is the one copy the
//! workspace uses (the uncertainty reports' dOFV tests, the SIR reference quantiles, the surface
//! explorer's likelihood-ratio thresholds and the score tests of `mantra-information`); a textbook
//! numerical utility in the sense of that module's header, not an algorithm under validation.

use crate::special_functions::{ln_regularized_gamma_q, regularized_gamma_p, regularized_gamma_q};
use mantra_types::math;
use mantra_types::{MantraError, Result};

/// `P(X <= x)` for `X ~ chi-square(df)`; `0` for `x <= 0`.
pub fn cdf(x: f64, df: usize) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    regularized_gamma_p(df as f64 / 2.0, x / 2.0).clamp(0.0, 1.0)
}

/// `P(X > x)`, computed directly from the upper incomplete gamma function so a small tail
/// probability keeps its relative precision (never `1 - cdf`).
pub fn sf(x: f64, df: usize) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    regularized_gamma_q(df as f64 / 2.0, x / 2.0).clamp(0.0, 1.0)
}

/// `ln P(X > x)`, finite where [`sf`] underflows.
pub fn ln_sf(x: f64, df: usize) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    ln_regularized_gamma_q(df as f64 / 2.0, x / 2.0).min(0.0)
}

/// The smallest `x` with `cdf(x, df) >= p`: closed form for `df = 2`, otherwise bisection, against
/// the distribution function below the median and the survival function above it, so an upper
/// quantile keeps its precision.
pub fn quantile(p: f64, df: usize) -> Result<f64> {
    if df == 0 {
        return Err(MantraError::Validation(
            "a chi-square quantile needs df >= 1".into(),
        ));
    }
    if !(p > 0.0 && p < 1.0) {
        return Err(MantraError::Validation(format!(
            "a chi-square quantile's probability must lie in (0, 1), got {p}"
        )));
    }
    if df == 2 {
        return Ok(-2.0 * math::ln_1p(-p));
    }
    let tail = 1.0 - p;
    let below = |x: f64| {
        if p <= 0.5 {
            cdf(x, df) < p
        } else {
            sf(x, df) > tail
        }
    };
    let (mut lower, mut upper) = (0.0_f64, 2.0 * df as f64 + 40.0);
    while below(upper) {
        upper *= 2.0;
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

/// The Poisson weights of a noncentral chi-square's mixture, `(j, ln w_j)` with
/// `w_j = e^(-lambda/2) (lambda/2)^j / j!`, over the `j` that carry all but `1e-16` of the mass.
fn noncentral_terms(noncentrality: f64) -> Vec<(usize, f64)> {
    let half = 0.5 * noncentrality;
    if half <= 0.0 {
        return vec![(0, 0.0)];
    }
    let reach = 12.0 * half.sqrt() + 40.0;
    let first = (half - reach).max(0.0).floor() as usize;
    let last = (half + reach).ceil() as usize;
    (first..=last)
        .map(|j| {
            let ln_weight = -half + j as f64 * math::ln(half)
                - crate::special_functions::ln_gamma(j as f64 + 1.0);
            (j, ln_weight)
        })
        .collect()
}

/// `P(X > x)` for `X` noncentral chi-square with `df` degrees of freedom and noncentrality
/// `noncentrality >= 0`: the Poisson mixture of central survival functions (issue #238).
pub fn noncentral_sf(x: f64, df: usize, noncentrality: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    noncentral_terms(noncentrality)
        .into_iter()
        .map(|(j, ln_weight)| math::exp(ln_weight) * sf(x, df + 2 * j))
        .sum::<f64>()
        .clamp(0.0, 1.0)
}

/// The log density of the same law at `x > 0`.
pub fn noncentral_ln_pdf(x: f64, df: usize, noncentrality: f64) -> f64 {
    let terms: Vec<f64> = noncentral_terms(noncentrality)
        .into_iter()
        .map(|(j, ln_weight)| {
            let half_k = 0.5 * (df + 2 * j) as f64;
            ln_weight + (half_k - 1.0) * math::ln(x)
                - 0.5 * x
                - half_k * std::f64::consts::LN_2
                - crate::special_functions::ln_gamma(half_k)
        })
        .collect();
    math::log_sum_exp(&terms)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference values from scipy.stats.chi2 (scipy 1.13.1); the far log tail from mpmath.
    #[test]
    fn distribution_and_survival_match_scipy_into_the_far_tail() {
        assert!((cdf(3.841_458_820_694_124, 1) - 0.95).abs() < 1e-13);
        assert!((sf(3.841_458_820_694_124, 1) - 0.05).abs() < 1e-14);
        assert!((cdf(4.0, 2) - (1.0 - math::exp(-2.0))).abs() < 1e-15);
        // chi2.sf(100, 1) = 1.5239706048320995e-23, chi2.sf(50, 3) = 7.989179244951495e-11.
        let tail = sf(100.0, 1);
        assert!(
            (tail / 1.523_970_604_832_099_5e-23 - 1.0).abs() < 1e-10,
            "{tail}"
        );
        let tail = sf(50.0, 3);
        assert!(
            (tail / 7.989_179_244_951_495e-11 - 1.0).abs() < 1e-10,
            "{tail}"
        );
        assert!((ln_sf(100.0, 1) - math::ln(1.523_970_604_832_099_5e-23)).abs() < 1e-9);
        // ln Q(2, 1000) = -993.0912452206848 (mpmath): sf underflows, ln_sf keeps its digits.
        assert_eq!(sf(2000.0, 4), 0.0);
        assert!((ln_sf(2000.0, 4) + 993.091_245_220_684_8).abs() < 1e-9);
    }

    // Reference values from scipy.stats.ncx2 (scipy 1.13.1).
    #[test]
    fn the_noncentral_law_matches_scipy_and_reduces_to_the_central_one() {
        for (x, df, lambda, tail, ln_pdf) in [
            (
                3.841_458_820_694_124,
                1,
                2.5,
                0.352_608_082_444_702_5,
                -2.354_734_530_802_808_5,
            ),
            (
                5.991,
                2,
                10.0,
                0.815_447_632_724_628,
                -2.873_267_927_684_644,
            ),
            (
                30.0,
                3,
                60.0,
                0.992_285_652_682_590_5,
                -6.232_851_123_682_817,
            ),
        ] {
            assert!(
                (noncentral_sf(x, df, lambda) - tail).abs() < 1e-12,
                "{x} {df} {lambda}"
            );
            assert!((noncentral_ln_pdf(x, df, lambda) - ln_pdf).abs() < 1e-11);
        }
        assert!((noncentral_sf(3.0, 2, 0.0) - sf(3.0, 2)).abs() < 1e-15);
    }

    #[test]
    fn the_quantile_inverts_the_distribution_function() {
        assert!((quantile(0.95, 1).unwrap() - 3.841_458_820_694_124).abs() < 1e-10);
        assert!((quantile(0.99, 1).unwrap() - 6.634_896_601_021_213).abs() < 1e-10);
        assert!((quantile(0.95, 2).unwrap() - 5.991_464_547_107_979).abs() < 1e-13);
        assert!((quantile(0.95, 5).unwrap() - 11.070_497_693_516_351).abs() < 1e-10);
        for df in [1, 3, 4, 7, 12] {
            for p in [1e-6, 0.05, 0.5, 0.95, 1.0 - 1e-9] {
                let x = quantile(p, df).unwrap();
                let back = if p <= 0.5 {
                    cdf(x, df)
                } else {
                    1.0 - sf(x, df)
                };
                assert!(
                    (back - p).abs() < 1e-12 * p.max(1e-3),
                    "df {df} p {p}: {back}"
                );
            }
        }
        assert!(
            quantile(0.5, 0).is_err() && quantile(1.0, 3).is_err() && quantile(0.0, 3).is_err()
        );
    }
}
