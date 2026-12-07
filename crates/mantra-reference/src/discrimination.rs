//! Independent oracles of the model-discrimination analysis (issue #238): the closed-form
//! Neyman-Pearson test of two simple linear-Gaussian hypotheses, the plain-loop statistics and
//! the binomial tail a Clopper-Pearson interval is checked against. Shares no code with
//! `mantra-discrimination`.

use crate::likelihood::reference_normal_cdf;
use mantra_types::math;

/// The standard normal quantile by bisection on [`reference_normal_cdf`].
pub fn normal_quantile(p: f64) -> f64 {
    let (mut low, mut high) = (-40.0, 40.0);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if reference_normal_cdf(middle) < p {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

/// The most powerful level-`level` test of slope `a` against slope `b` in
/// `y_ij = (theta + eta_i) t_j + eps_ij`, `eta ~ N(0, omega^2)`, `eps ~ N(0, sigma^2)`, over
/// `subjects` subjects observed at `times`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeymanPearson {
    /// One subject's squared Mahalanobis distance between the two means.
    pub distance_squared: f64,
    /// The mean of `T = l_B - l_A` under A (its negative under B) and its variance under either.
    pub mean_under_a: f64,
    pub variance: f64,
    /// A is rejected where `T` exceeds this.
    pub threshold: f64,
    pub power: f64,
}

pub fn neyman_pearson_linear_gaussian(
    slope_a: f64,
    slope_b: f64,
    omega: f64,
    sigma: f64,
    times: &[f64],
    subjects: usize,
    level: f64,
) -> NeymanPearson {
    // V = sigma^2 I + omega^2 t t', so t' V^-1 t = t't / (sigma^2 + omega^2 t't).
    let mut tt = 0.0;
    for time in times {
        tt += time * time;
    }
    let distance_squared =
        (slope_b - slope_a) * (slope_b - slope_a) * tt / (sigma * sigma + omega * omega * tt);
    let total = subjects as f64 * distance_squared;
    let threshold = -0.5 * total + normal_quantile(1.0 - level) * total.sqrt();
    NeymanPearson {
        distance_squared,
        mean_under_a: -0.5 * total,
        variance: total,
        threshold,
        power: 1.0 - reference_normal_cdf((threshold - 0.5 * total) / total.sqrt()),
    }
}

/// One subject's exact log density in the same model, by Sherman-Morrison.
pub fn linear_gaussian_log_density(
    slope: f64,
    omega: f64,
    sigma: f64,
    times: &[f64],
    values: &[f64],
) -> f64 {
    let n = times.len() as f64;
    let (mut tt, mut rt, mut rr) = (0.0, 0.0, 0.0);
    for (time, value) in times.iter().zip(values) {
        let residual = value - slope * time;
        tt += time * time;
        rt += residual * time;
        rr += residual * residual;
    }
    let s2 = sigma * sigma;
    let w2 = omega * omega;
    let quadratic = rr / s2 - w2 * rt * rt / (s2 * (s2 + w2 * tt));
    let log_determinant = (n - 1.0) * math::ln(s2) + math::ln(s2 + w2 * tt);
    -0.5 * (n * math::ln(2.0 * std::f64::consts::PI) + log_determinant + quadratic)
}

/// Vuong's standardized statistic of per-unit differences, `sqrt(n) mean / omega` with the
/// variance's divisor `n`, and `n omega^2`.
pub fn vuong(differences: &[f64]) -> (f64, f64) {
    let n = differences.len() as f64;
    let mut sum = 0.0;
    for difference in differences {
        sum += difference;
    }
    let mean = sum / n;
    let mut squares = 0.0;
    for difference in differences {
        squares += (difference - mean) * (difference - mean);
    }
    let variance = squares / n;
    (n.sqrt() * mean / variance.sqrt(), n * variance)
}

/// `P(X <= k)`, `X ~ Binomial(n, p)`, by summing the mass function.
pub fn binomial_cdf(k: usize, n: usize, p: f64) -> f64 {
    let mut total = 0.0;
    for successes in 0..=k.min(n) {
        let mut log_choose = 0.0;
        for index in 0..successes {
            log_choose += math::ln((n - index) as f64) - math::ln((index + 1) as f64);
        }
        total += math::exp(
            log_choose
                + successes as f64 * math::ln(p)
                + (n - successes) as f64 * math::ln(1.0 - p),
        );
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_quantile_inverts_the_cdf_and_the_test_has_its_level() {
        assert!((normal_quantile(0.975) - 1.959963984540054).abs() < 1e-9);
        let test =
            neyman_pearson_linear_gaussian(1.0, 1.25, 0.3, 0.5, &[1.0, 2.0, 3.0, 4.0], 10, 0.05);
        let size =
            1.0 - reference_normal_cdf((test.threshold - test.mean_under_a) / test.variance.sqrt());
        assert!((size - 0.05).abs() < 1e-9);
        assert!((test.distance_squared - 0.6355932203389831).abs() < 1e-12);
    }

    #[test]
    fn the_density_is_the_dense_gaussian_s_for_two_records() {
        // V = [[s2 + w2, 2 w2], [2 w2, s2 + 4 w2]] at times 1 and 2.
        let (w2, s2) = (0.09_f64, 0.25_f64);
        let (a, b, c) = (s2 + w2, 2.0 * w2, s2 + 4.0 * w2);
        let determinant = a * c - b * b;
        let (r1, r2) = (0.4 - 1.0, 2.9 - 2.0);
        let quadratic = (c * r1 * r1 - 2.0 * b * r1 * r2 + a * r2 * r2) / determinant;
        let dense =
            -0.5 * (2.0 * math::ln(2.0 * std::f64::consts::PI) + math::ln(determinant) + quadratic);
        let fast = linear_gaussian_log_density(1.0, 0.3, 0.5, &[1.0, 2.0], &[0.4, 2.9]);
        assert!((dense - fast).abs() < 1e-12);
    }

    #[test]
    fn the_binomial_tail_sums_to_one() {
        assert!((binomial_cdf(10, 10, 0.3) - 1.0).abs() < 1e-12);
        assert!((binomial_cdf(0, 4, 0.5) - 0.0625).abs() < 1e-15);
    }
}
