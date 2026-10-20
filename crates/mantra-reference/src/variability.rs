//! Independent clean-room reference oracles for bounded parameter variability,
//! moments, CV% reporting, and SHASH manifold diagnostics.
//!
//! Per MANTRA scientific constraints (AGENTS.md invariant 2), these reference functions
//! do not share any algorithmic code or quadrature strategies with `mantra-engine`:
//! - Uses composite Simpson's rule rather than Gauss-Hermite quadrature.
//! - Uses Box-Muller Monte Carlo sampling with standard error tracking.
//! - Uses alternating 1D golden-section search rather than the production trust-region Newton fit.

use mantra_types::math;
type Result<T> = std::result::Result<T, String>;

/// Clean-room evaluation of standard normal probability density function: $\phi(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2/2}$.
pub fn reference_normal_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398942280401432677939946059934;
    INV_SQRT_2PI * math::exp(-0.5 * z * z)
}

/// Composite Simpson's rule numerical integration of $f(z) \phi(z)$ over $[-A, A]$. A thin
/// symmetric-domain wrapper over [`reference_simpson_normal_expectation_on_interval`].
pub fn reference_simpson_normal_expectation<F: Fn(f64) -> f64>(
    f: F,
    a: f64,
    intervals: usize,
) -> f64 {
    reference_simpson_normal_expectation_on_interval(f, -a, a, intervals)
}

/// Composite Simpson's rule numerical integration of $f(z) \phi(z)$ over an arbitrary `[lo, hi]`
/// (not necessarily centered at zero) — the general-interval primitive
/// [`marginal_likelihood`](crate::marginal_likelihood) needs to window its quadrature around a
/// located conditional mode rather than always spanning the full prior-scale domain.
pub fn reference_simpson_normal_expectation_on_interval<F: Fn(f64) -> f64>(
    f: F,
    lo: f64,
    hi: f64,
    intervals: usize,
) -> f64 {
    let n = if !intervals.is_multiple_of(2) {
        intervals + 1
    } else {
        intervals
    };
    let h = (hi - lo) / (n as f64);

    let mut sum = f(lo) * reference_normal_pdf(lo) + f(hi) * reference_normal_pdf(hi);
    for i in 1..n {
        let z = lo + (i as f64) * h;
        let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * f(z) * reference_normal_pdf(z);
    }
    (h / 3.0) * sum
}

/// Bounded retraction map for clean-room oracle:
/// $p(\theta) = L + (U - L) / (1 + e^{-\theta})$.
pub fn reference_bounded_retraction(theta: f64, lower: f64, upper: f64) -> f64 {
    let range = upper - lower;
    let s = if theta >= 0.0 {
        1.0 / (1.0 + math::exp(-theta))
    } else {
        let e = math::exp(theta);
        e / (1.0 + e)
    };
    lower + range * s
}

/// Logit chart coordinate for clean-room oracle:
/// $\theta(p) = \ln((p - L) / (U - p))$.
pub fn reference_bounded_to_coordinate(value: f64, lower: f64, upper: f64) -> Result<f64> {
    if value <= lower || value >= upper {
        return Err(format!("value {value} outside bounds ({lower}, {upper})"));
    }
    let num = value - lower;
    let den = upper - value;
    Ok(math::ln(num / den))
}

/// Clean-room reference moments and CV% for a bounded parameter via composite Simpson's rule.
pub fn reference_bounded_moments_simpson(
    typical_value: f64,
    omega: f64,
    lower: f64,
    upper: f64,
    n_intervals: usize,
) -> Result<(f64, f64, f64)> {
    let theta_pop = reference_bounded_to_coordinate(typical_value, lower, upper)?;
    let p_of_z = |z: f64| -> f64 {
        let theta = theta_pop + omega * z;
        reference_bounded_retraction(theta, lower, upper)
    };

    let mean = reference_simpson_normal_expectation(p_of_z, 8.0, n_intervals);
    let mean_sq = reference_simpson_normal_expectation(
        |z| {
            let p = p_of_z(z);
            p * p
        },
        8.0,
        n_intervals,
    );

    let variance = (mean_sq - mean * mean).max(0.0);
    let sd = variance.sqrt();
    let cv_pct = if mean > 1e-12 {
        100.0 * (sd / mean)
    } else {
        0.0
    };

    Ok((mean, variance, cv_pct))
}

/// Clean-room Monte Carlo reference sampler ($N$ draws via Box-Muller transform)
/// returning empirical mean, variance, CV%, and standard error of the mean.
pub fn reference_bounded_moments_monte_carlo(
    typical_value: f64,
    omega: f64,
    lower: f64,
    upper: f64,
    n_samples: usize,
    seed: u64,
) -> Result<(f64, f64, f64, f64)> {
    let theta_pop = reference_bounded_to_coordinate(typical_value, lower, upper)?;

    // Linear congruential generator for clean-room self-containment
    let mut rng_state = seed.wrapping_add(1);
    let mut lcg_rand = || -> f64 {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let val = (rng_state >> 11) as f64 / (1u64 << 53) as f64;
        val.clamp(1e-15, 1.0 - 1e-15)
    };

    let mut sum_p = 0.0;
    let mut sum_p_sq = 0.0;

    let n_pairs = n_samples.div_ceil(2);
    let mut count = 0;

    for _ in 0..n_pairs {
        let u1 = lcg_rand();
        let u2 = lcg_rand();
        let r = (-2.0 * math::ln(u1)).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        let z1 = r * math::cos(theta);
        let z2 = r * math::sin(theta);

        for z in [z1, z2] {
            if count >= n_samples {
                break;
            }
            let p = reference_bounded_retraction(theta_pop + omega * z, lower, upper);
            sum_p += p;
            sum_p_sq += p * p;
            count += 1;
        }
    }

    let n_f = count as f64;
    let mean = sum_p / n_f;
    let variance = (sum_p_sq / n_f - mean * mean).max(0.0);
    let sd = variance.sqrt();
    let cv_pct = 100.0 * (sd / mean);
    let se_mean = sd / n_f.sqrt();

    Ok((mean, variance, cv_pct, se_mean))
}

/// Clean-room Rao score oracle for the SHASH deformation block at the Gaussian maximum-
/// likelihood null. The expected information is recomputed by composite Simpson integration;
/// production instead uses independently precomputed constants and exact dual-number derivatives.
/// Returns `(score_epsilon, score_tau, information_epsilon, information_tau, statistic)`.
pub fn reference_shash_rao_score(
    etas: &[f64],
    integration_intervals: usize,
) -> Result<(f64, f64, f64, f64, f64)> {
    if etas.len() < 3 {
        return Err("at least 3 EBEs are required for the SHASH Rao score".into());
    }
    let n = etas.len() as f64;
    let mean = etas.iter().sum::<f64>() / n;
    let mle_sd = (etas.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
    if !mle_sd.is_finite() || mle_sd <= 0.0 {
        return Err("SHASH Rao score requires nonzero finite Gaussian MLE scale".into());
    }

    let epsilon_score = |z: f64| z.powi(3) / (1.0 + z * z).sqrt();
    let tau_score = |z: f64| 1.0 - math::asinh(z) * epsilon_score(z);
    let raw_epsilon_information = reference_simpson_normal_expectation(
        |z| epsilon_score(z).powi(2),
        10.0,
        integration_intervals,
    );
    let location_epsilon_cross =
        reference_simpson_normal_expectation(|z| z * epsilon_score(z), 10.0, integration_intervals);
    let raw_tau_information =
        reference_simpson_normal_expectation(|z| tau_score(z).powi(2), 10.0, integration_intervals);
    let scale_tau_cross = reference_simpson_normal_expectation(
        |z| (z * z - 1.0) * tau_score(z),
        10.0,
        integration_intervals,
    );
    // Schur complements against Gaussian location (information 1) and log-scale
    // (information 2), respectively. Parity makes the deformation cross-term exactly zero.
    let information_epsilon = raw_epsilon_information - location_epsilon_cross.powi(2);
    let information_tau = raw_tau_information - 0.5 * scale_tau_cross.powi(2);

    let mut score_epsilon = 0.0;
    let mut score_tau = 0.0;
    for &eta in etas {
        let z = (eta - mean) / mle_sd;
        score_epsilon += epsilon_score(z);
        score_tau += tau_score(z);
    }
    let statistic = score_epsilon.powi(2) / (n * information_epsilon)
        + score_tau.powi(2) / (n * information_tau);
    Ok((
        score_epsilon,
        score_tau,
        information_epsilon,
        information_tau,
        statistic,
    ))
}

/// Clean-room evaluation of SHASH negative log-likelihood over 4 parameters (mu, sigma, epsilon, delta).
pub fn reference_shash_nll(mu: f64, sigma: f64, epsilon: f64, delta: f64, etas: &[f64]) -> f64 {
    if sigma <= 1e-5 || delta <= 1e-5 {
        return 1e12;
    }
    let mut log_sum = 0.0;
    for &e in etas {
        let r = (e - mu) / sigma;
        let asinh_r = math::asinh(r);
        let z = math::sinh(delta * asinh_r - epsilon);
        let log_c = math::ln((1.0 + z * z).sqrt());
        let log_d = math::ln((1.0 + r * r).sqrt());
        let log_jac = math::ln(delta) + log_c - log_d - math::ln(sigma);
        let log_norm = -0.5 * math::ln(2.0 * std::f64::consts::PI) - 0.5 * z * z;
        log_sum += log_norm + log_jac;
    }
    -log_sum
}

/// Clean-room 4D optimization using alternating golden-section 1D line searches
/// to find SHASH parameters $(\mu, \sigma, \epsilon, \delta)$ minimizing NLL.
pub fn reference_fit_shash_golden_section(etas: &[f64]) -> (f64, f64, f64, f64, f64) {
    let n = etas.len() as f64;
    let mean = etas.iter().sum::<f64>() / n;
    let var = etas.iter().map(|&e| (e - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let sd = var.sqrt().max(1e-4);

    let mut mu = mean;
    let mut sigma = sd;
    let mut eps = 0.0;
    let mut del = 1.0;

    let golden_ratio = 0.618033988749895;

    for _ in 0..25 {
        // 1. Optimize mu in [mu - 1.5*sigma, mu + 1.5*sigma]
        let mut a = mu - 1.5 * sigma;
        let mut b = mu + 1.5 * sigma;
        let mut c = b - golden_ratio * (b - a);
        let mut d = a + golden_ratio * (b - a);
        let mut fc = reference_shash_nll(c, sigma, eps, del, etas);
        let mut fd = reference_shash_nll(d, sigma, eps, del, etas);
        for _ in 0..15 {
            if fc < fd {
                b = d;
                d = c;
                fd = fc;
                c = b - golden_ratio * (b - a);
                fc = reference_shash_nll(c, sigma, eps, del, etas);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + golden_ratio * (b - a);
                fd = reference_shash_nll(d, sigma, eps, del, etas);
            }
        }
        mu = 0.5 * (a + b);

        // 2. Optimize sigma in [0.2*sd, 2.5*sd]
        let mut a = 0.2 * sd;
        let mut b = 2.5 * sd;
        let mut c = b - golden_ratio * (b - a);
        let mut d = a + golden_ratio * (b - a);
        let mut fc = reference_shash_nll(mu, c, eps, del, etas);
        let mut fd = reference_shash_nll(mu, d, eps, del, etas);
        for _ in 0..15 {
            if fc < fd {
                b = d;
                d = c;
                fd = fc;
                c = b - golden_ratio * (b - a);
                fc = reference_shash_nll(mu, c, eps, del, etas);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + golden_ratio * (b - a);
                fd = reference_shash_nll(mu, d, eps, del, etas);
            }
        }
        sigma = 0.5 * (a + b);

        // 3. Optimize eps in [-3.0, 3.0]
        let mut a = -3.0;
        let mut b = 3.0;
        let mut c = b - golden_ratio * (b - a);
        let mut d = a + golden_ratio * (b - a);
        let mut fc = reference_shash_nll(mu, sigma, c, del, etas);
        let mut fd = reference_shash_nll(mu, sigma, d, del, etas);
        for _ in 0..15 {
            if fc < fd {
                b = d;
                d = c;
                fd = fc;
                c = b - golden_ratio * (b - a);
                fc = reference_shash_nll(mu, sigma, c, del, etas);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + golden_ratio * (b - a);
                fd = reference_shash_nll(mu, sigma, d, del, etas);
            }
        }
        eps = 0.5 * (a + b);

        // 4. Optimize del in [0.2, 3.5]
        let mut a = 0.2;
        let mut b = 3.5;
        let mut c = b - golden_ratio * (b - a);
        let mut d = a + golden_ratio * (b - a);
        let mut fc = reference_shash_nll(mu, sigma, eps, c, etas);
        let mut fd = reference_shash_nll(mu, sigma, eps, d, etas);
        for _ in 0..15 {
            if fc < fd {
                b = d;
                d = c;
                fd = fc;
                c = b - golden_ratio * (b - a);
                fc = reference_shash_nll(mu, sigma, eps, c, etas);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + golden_ratio * (b - a);
                fd = reference_shash_nll(mu, sigma, eps, d, etas);
            }
        }
        del = 0.5 * (a + b);
    }

    let min_nll = reference_shash_nll(mu, sigma, eps, del, etas);
    (mu, sigma, eps, del, min_nll)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simpson_vs_analytical_normal_moments() {
        let m0 = reference_simpson_normal_expectation(|_| 1.0, 8.0, 1000);
        assert!((m0 - 1.0).abs() < 1e-10);

        let m2 = reference_simpson_normal_expectation(|z| z * z, 8.0, 1000);
        assert!((m2 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_reference_monte_carlo_agreement() {
        let (simpson_mean, _, simpson_cv) =
            reference_bounded_moments_simpson(0.5, 0.4, 0.0, 1.0, 2000).unwrap();
        let (mc_mean, _, mc_cv, se) =
            reference_bounded_moments_monte_carlo(0.5, 0.4, 0.0, 1.0, 100_000, 42).unwrap();

        assert!(
            (simpson_mean - mc_mean).abs() < 3.0 * se,
            "MC mean should match Simpson within 3 SEs"
        );
        assert!(
            (simpson_cv - mc_cv).abs() < 1.0,
            "MC CV% should match Simpson within 1%"
        );
    }

    #[test]
    fn normal_pdf_matches_its_closed_form_at_known_points() {
        // phi(0) = 1/sqrt(2 pi); phi(1) = exp(-1/2)/sqrt(2 pi); symmetric in z.
        let c = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
        assert!((reference_normal_pdf(0.0) - c).abs() < 1e-16);
        assert!((reference_normal_pdf(1.0) - c * math::exp(-0.5f64)).abs() < 1e-16);
        assert_eq!(reference_normal_pdf(-2.0), reference_normal_pdf(2.0));
    }

    #[test]
    fn simpson_rounds_an_odd_interval_count_up_and_integrates_on_an_offset_interval() {
        // The integral of phi over [0, 8] is 1/2 (erf closed form), and an odd count of 1001
        // intervals is evaluated as 1002: both give the same value to the quadrature's accuracy.
        let half = reference_simpson_normal_expectation_on_interval(|_| 1.0, 0.0, 8.0, 1001);
        assert!((half - 0.5).abs() < 1e-10, "{half}");
        let even = reference_simpson_normal_expectation_on_interval(|_| 1.0, 0.0, 8.0, 1002);
        assert_eq!(half, even);
        // E[Z; Z > 0] = phi(0) = 1/sqrt(2 pi).
        let first = reference_simpson_normal_expectation_on_interval(|z| z, 0.0, 8.0, 2000);
        assert!((first - 0.398_942_280_401_432_7).abs() < 1e-10, "{first}");
    }

    #[test]
    fn bounded_retraction_is_the_logistic_map_on_both_sides_of_zero() {
        // theta = 0 is the midpoint of any interval.
        assert_eq!(reference_bounded_retraction(0.0, 2.0, 6.0), 4.0);
        // theta = ln 3 gives s = 3/4, theta = -ln 3 gives s = 1/4 (the negative-theta branch).
        let up = reference_bounded_retraction(math::ln(3.0f64), 2.0, 6.0);
        let down = reference_bounded_retraction(-(math::ln(3.0f64)), 2.0, 6.0);
        assert!((up - 5.0).abs() < 1e-14, "{up}");
        assert!((down - 3.0).abs() < 1e-14, "{down}");
        // Very negative theta must not overflow: it saturates at the lower bound.
        let far = reference_bounded_retraction(-800.0, 2.0, 6.0);
        assert!((far - 2.0).abs() < 1e-300);
    }

    #[test]
    fn bounded_coordinate_is_the_logit_of_the_relative_position_and_refuses_the_bounds() {
        // (p - L)/(U - p) = 3 at p = 5 on [2, 6].
        let theta = reference_bounded_to_coordinate(5.0, 2.0, 6.0).unwrap();
        assert!((theta - math::ln(3.0f64)).abs() < 1e-14);
        let back = reference_bounded_retraction(theta, 2.0, 6.0);
        assert!((back - 5.0).abs() < 1e-13);
        for value in [2.0, 6.0, 1.0, 7.0] {
            let error = reference_bounded_to_coordinate(value, 2.0, 6.0).unwrap_err();
            assert_eq!(error, format!("value {value} outside bounds (2, 6)"));
        }
    }

    #[test]
    fn simpson_moments_collapse_to_the_typical_value_without_variability() {
        let (mean, variance, cv) =
            reference_bounded_moments_simpson(0.25, 0.0, 0.0, 1.0, 200).unwrap();
        assert!((mean - 0.25).abs() < 1e-12, "{mean}");
        assert!(variance < 1e-12, "{variance}");
        assert!(cv < 1e-4, "{cv}");
        // The error path carries the coordinate error.
        let error = reference_bounded_moments_simpson(1.0, 0.3, 0.0, 1.0, 200).unwrap_err();
        assert!(error.contains("outside bounds"), "{error}");
    }

    #[test]
    fn simpson_moments_follow_the_delta_method_for_small_variability() {
        // p = expit(theta + omega z): Var(p) = (p0 (1 - p0) omega)^2 to first order, and the mean
        // is p0 up to the second-order term p0 (1 - p0)(1 - 2 p0) omega^2 / 2 (zero at p0 = 1/2).
        let omega = 0.02;
        let (mean, variance, cv) =
            reference_bounded_moments_simpson(0.5, omega, 0.0, 1.0, 4000).unwrap();
        assert!((mean - 0.5).abs() < 1e-12, "{mean}");
        let expected_sd = 0.25 * omega;
        assert!(
            (variance.sqrt() / expected_sd - 1.0).abs() < 1e-3,
            "{}",
            variance.sqrt()
        );
        assert!((cv - 100.0 * expected_sd / 0.5).abs() < 0.01, "{cv}");
    }

    #[test]
    fn monte_carlo_moments_are_seeded_and_use_exactly_the_requested_number_of_draws() {
        let a = reference_bounded_moments_monte_carlo(0.5, 0.3, 0.0, 1.0, 1001, 7).unwrap();
        let b = reference_bounded_moments_monte_carlo(0.5, 0.3, 0.0, 1.0, 1001, 7).unwrap();
        let c = reference_bounded_moments_monte_carlo(0.5, 0.3, 0.0, 1.0, 1001, 8).unwrap();
        assert_eq!(a, b, "the same seed must give the same draws");
        assert_ne!(a.0, c.0, "another seed must give other draws");
        // The standard error is sd / sqrt(n) of exactly 1001 draws (the odd pair's second member
        // is dropped, not kept).
        let (_, variance, _, se) = a;
        assert!((se - (variance / 1001.0).sqrt()).abs() < 1e-15);
        let error = reference_bounded_moments_monte_carlo(0.0, 0.3, 0.0, 1.0, 10, 1).unwrap_err();
        assert!(error.contains("outside bounds"), "{error}");
    }

    #[test]
    fn shash_rao_score_refuses_too_few_or_constant_samples() {
        let few = reference_shash_rao_score(&[0.1, 0.2], 100).unwrap_err();
        assert_eq!(few, "at least 3 EBEs are required for the SHASH Rao score");
        let constant = reference_shash_rao_score(&[0.5, 0.5, 0.5], 100).unwrap_err();
        assert_eq!(
            constant,
            "SHASH Rao score requires nonzero finite Gaussian MLE scale"
        );
    }

    #[test]
    fn shash_rao_scores_vanish_for_a_sample_symmetric_about_its_mean() {
        // epsilon_score is odd in z, so a sample symmetric about its mean has zero epsilon score;
        // tau_score is even, so the tau score is the sum of 1 - z asinh(z) z^3/sqrt(1+z^2).
        let sample = [-2.0, -0.5, 0.0, 0.5, 2.0];
        let (score_epsilon, score_tau, _, _, statistic) =
            reference_shash_rao_score(&sample, 4000).unwrap();
        assert!(score_epsilon.abs() < 1e-12, "{score_epsilon}");
        let mle_sd = (sample.iter().map(|x| x * x).sum::<f64>() / 5.0).sqrt();
        let expected_tau: f64 = sample
            .iter()
            .map(|x| {
                let z = x / mle_sd;
                1.0 - math::asinh(z) * z.powi(3) / (1.0 + z * z).sqrt()
            })
            .sum();
        assert!((score_tau - expected_tau).abs() < 1e-12, "{score_tau}");
        assert!(statistic > 0.0);
    }

    #[test]
    fn shash_nll_is_the_gaussian_nll_at_zero_skew_and_unit_tail_weight() {
        // epsilon = 0, delta = 1: z = r, so the SHASH density is the N(mu, sigma^2) density.
        let etas = [0.3, -0.8, 1.4, 0.0];
        let (mu, sigma): (f64, f64) = (0.2, 0.9);
        let gaussian: f64 = etas
            .iter()
            .map(|e| {
                0.5 * math::ln(2.0 * std::f64::consts::PI)
                    + math::ln(sigma)
                    + 0.5 * ((e - mu) / sigma).powi(2)
            })
            .sum();
        let nll = reference_shash_nll(mu, sigma, 0.0, 1.0, &etas);
        assert!((nll - gaussian).abs() < 1e-12, "{nll} vs {gaussian}");
        // A scale or tail weight at or below the floor is the penalty value, not an NLL.
        assert_eq!(reference_shash_nll(mu, 1e-6, 0.0, 1.0, &etas), 1e12);
        assert_eq!(reference_shash_nll(mu, sigma, 0.0, 1e-6, &etas), 1e12);
    }

    #[test]
    fn golden_section_fit_returns_its_own_nll_and_improves_on_the_gaussian_start() {
        // A right-skewed sample: the fit has to move epsilon off zero.
        let etas = [-0.9, -0.7, -0.6, -0.4, -0.3, -0.1, 0.0, 0.2, 0.6, 1.3, 2.4];
        let (mu, sigma, eps, del, min_nll) = reference_fit_shash_golden_section(&etas);
        assert_eq!(min_nll, reference_shash_nll(mu, sigma, eps, del, &etas));
        let n = etas.len() as f64;
        let mean = etas.iter().sum::<f64>() / n;
        let sd = (etas.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let start = reference_shash_nll(mean, sd, 0.0, 1.0, &etas);
        assert!(
            min_nll < start,
            "{min_nll} must beat the Gaussian start {start}"
        );
        assert!(sigma > 0.0 && del > 0.0);
        assert!(eps.abs() > 0.05, "skewed data must move epsilon: {eps}");
    }

    #[test]
    fn shash_rao_information_is_positive_after_nuisance_adjustment() {
        let sample = [-1.2, -0.7, -0.2, 0.1, 0.5, 0.9, 1.6];
        let (_, _, information_epsilon, information_tau, statistic) =
            reference_shash_rao_score(&sample, 20_000).unwrap();
        assert!((information_epsilon - 0.509_566_751_874_279).abs() < 1e-10);
        assert!((information_tau - 0.226_655_521_746_538).abs() < 1e-10);
        assert!(statistic >= 0.0);
    }
}
