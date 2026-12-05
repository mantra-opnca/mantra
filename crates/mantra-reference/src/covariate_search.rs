//! Independent oracles for the statistical steps of the sample-based covariate searches (issue
//! #365; production: `mantra-screening`'s `covariate_search::statistics` and `search`). Nothing
//! here shares the production algorithm: least squares is by Householder reflections on the
//! design with its constant column (production solves centred normal equations by Cholesky), the
//! analysis of variance is the textbook between- and within-group sums (production regresses on
//! contrasts), an F tail is the incomplete beta integral by composite Simpson quadrature
//! (production evaluates a continued fraction), and a subset search is plain enumeration.

use crate::effect_discovery::least_squares;
use mantra_types::math;

/// `ln Gamma(x)` for `x > 0`: the argument raised above 12 by the recurrence, then Stirling's
/// series.
fn ln_gamma(x: f64) -> f64 {
    let mut shift = 0.0;
    let mut z = x;
    while z < 12.0 {
        shift -= math::ln(z);
        z += 1.0;
    }
    let inverse = 1.0 / z;
    let square = inverse * inverse;
    let series = inverse
        * (1.0 / 12.0 - square * (1.0 / 360.0 - square * (1.0 / 1260.0 - square * (1.0 / 1680.0))));
    shift + (z - 0.5) * math::ln(z) - z + 0.5 * math::ln(2.0 * std::f64::consts::PI) + series
}

/// `integral_0^x t^(a-1) (1-t)^(b-1) dt / B(a, b)` for `x <= 1/2`, by Simpson's rule in `s` with
/// `t = x s^2` (which removes the endpoint singularity of `a = 1/2`).
fn lower_beta(x: f64, a: f64, b: f64) -> f64 {
    let panels = 20_000;
    let h = 1.0 / panels as f64;
    let integrand = |s: f64| {
        if s == 0.0 {
            return if a == 0.5 { 2.0 * x.sqrt() } else { 0.0 };
        }
        let t = x * s * s;
        2.0 * x * s * math::powf(t, a - 1.0) * math::powf(1.0 - t, b - 1.0)
    };
    let mut sum = integrand(0.0) + integrand(1.0);
    for k in 1..panels {
        sum += integrand(k as f64 * h) * if k % 2 == 1 { 4.0 } else { 2.0 };
    }
    let log_beta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
    sum * h / 3.0 / math::exp(log_beta)
}

/// The regularized incomplete beta function `I_x(a, b)` for `a, b >= 1/2`.
fn regularized_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else if x <= 0.5 {
        lower_beta(x, a, b)
    } else {
        1.0 - lower_beta(1.0 - x, b, a)
    }
}

/// `P(F > f)` for an F variable on `(d1, d2)` degrees of freedom.
pub fn f_upper_tail(f: f64, d1: usize, d2: usize) -> f64 {
    let (d1, d2) = (d1 as f64, d2 as f64);
    regularized_beta(d2 / (d2 + d1 * f), d2 / 2.0, d1 / 2.0)
}

/// The residual sum of squares of `y` on a constant and `columns`; none where the columns are
/// collinear.
pub fn residual_sum_of_squares(y: &[f64], columns: &[&[f64]]) -> Option<f64> {
    least_squares(columns, y, &vec![1.0; y.len()]).map(|(_, _, rss)| rss)
}

/// The two-sided p-value of Pearson's correlation test of `x` and `y`: `t = r sqrt((N - 2) /
/// (1 - r^2))` on `N - 2` degrees of freedom.
pub fn pearson_p_value(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
        syy += (b - my) * (b - my);
    }
    let r = sxy / (sxx * syy).sqrt();
    let t = r * ((n - 2.0) / (1.0 - r * r)).sqrt();
    f_upper_tail(t * t, 1, x.len() - 2)
}

/// The p-value of the one-way analysis of variance of `y` over `labels`' groups.
pub fn one_way_anova_p_value(y: &[f64], labels: &[usize]) -> f64 {
    let groups = labels.iter().max().map_or(0, |g| g + 1);
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let (mut between, mut within) = (0.0, 0.0);
    for g in 0..groups {
        let members: Vec<f64> = y
            .iter()
            .zip(labels)
            .filter(|(_, l)| **l == g)
            .map(|(v, _)| *v)
            .collect();
        let group_mean = members.iter().sum::<f64>() / members.len() as f64;
        between += members.len() as f64 * (group_mean - mean) * (group_mean - mean);
        within += members
            .iter()
            .map(|v| (v - group_mean) * (v - group_mean))
            .sum::<f64>();
    }
    let (d1, d2) = (groups - 1, y.len() - groups);
    f_upper_tail((between / d1 as f64) / (within / d2 as f64), d1, d2)
}

/// The p-value of `added` beside `held` in the regression of `y`: the partial F test on the two
/// residual sums of squares.
pub fn added_columns_p_value(y: &[f64], held: &[&[f64]], added: &[&[f64]]) -> Option<f64> {
    let both: Vec<&[f64]> = held.iter().chain(added).copied().collect();
    let (reduced, full) = (
        residual_sum_of_squares(y, held)?,
        residual_sum_of_squares(y, &both)?,
    );
    let (d1, d2) = (added.len(), y.len() - 1 - both.len());
    Some(f_upper_tail(
        ((reduced - full) / d1 as f64) / (full / d2 as f64),
        d1,
        d2,
    ))
}

/// The subset of `candidates` (each one column) minimizing `N ln(RSS / N) + penalty k` in the
/// regression of `y`, by enumeration in the order of the subsets' bits; the first of equal
/// criteria is kept.
pub fn best_subset(y: &[f64], candidates: &[&[f64]], penalty: f64) -> (Vec<usize>, f64) {
    let n = y.len() as f64;
    let mut best: Option<(Vec<usize>, f64)> = None;
    for mask in 0..(1_usize << candidates.len()) {
        let chosen: Vec<usize> = (0..candidates.len())
            .filter(|k| mask >> k & 1 == 1)
            .collect();
        let columns: Vec<&[f64]> = chosen.iter().map(|&k| candidates[k]).collect();
        let Some(rss) = residual_sum_of_squares(y, &columns) else {
            continue;
        };
        let value = n * math::ln(rss / n) + penalty * chosen.len() as f64;
        if best.as_ref().is_none_or(|(_, b)| value < *b) {
            best = Some((chosen, value));
        }
    }
    best.expect("the empty model has a fit")
}

/// Monolix's replicates per subject (Ayral et al. 2021, Appendix S1): `min(10, max(500 /
/// subjects, 5000 / observations))`, rounded up.
pub fn monolix_replicates(subjects: usize, observations: usize) -> usize {
    let mut count = 1;
    while count < 10 && (count * subjects < 500 || count * observations < 5000) {
        count += 1;
    }
    // The smallest integer at or above both ratios (so above the larger), capped at ten.
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_f_tail_meets_known_quantiles() {
        // The 95% and 99% points of chi-square on one degree of freedom are the limits of
        // F(1, d2); at a finite d2 the t table gives them: t(0.975, 10) = 2.228138852.
        let t = 2.228_138_852_f64;
        assert!((f_upper_tail(t * t, 1, 10) - 0.05).abs() < 1e-8);
        // F(2, 12) at its 95% point 3.885293835.
        assert!((f_upper_tail(3.885_293_835, 2, 12) - 0.05).abs() < 1e-8);
        assert!((f_upper_tail(0.0, 3, 7) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_replicate_rule_takes_the_larger_ratio_up_to_ten() {
        assert_eq!(monolix_replicates(8, 80), 10);
        assert_eq!(monolix_replicates(1000, 20_000), 1);
        assert_eq!(monolix_replicates(100, 5000), 5);
        assert_eq!(monolix_replicates(500, 1000), 5);
        assert_eq!(monolix_replicates(120, 4000), 5);
    }
}
