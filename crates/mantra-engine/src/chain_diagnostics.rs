//! Convergence and Monte Carlo error diagnostics of several Markov chains of one scalar.
//!
//! [`split_r_hat`] and [`batch_means_error`] are the conditional sampler's and the Louis
//! information's (issue #54), moved here unchanged. The rest (issue #304) follows Vehtari, Gelman,
//! Simpson, Carpenter and Bürkner (2021), *Rank-normalization, folding, and localization: an
//! improved R-hat for assessing convergence of MCMC*, as R `posterior` 1.7.0 computes it, and is
//! pinned to that package's values (`validation/scripts/chain_diagnostics_posterior_reference.R`):
//!
//! - **Split chains.** Each chain is cut into halves; the middle draw of an odd chain is dropped.
//! - **Rank normalization.** Pooled average ranks `r` of all `S` draws become
//!   `z = Phi^-1((r - 3/8) / (S + 1/4))`.
//! - **R-hat.** The larger of the basic split R-hat of the rank-normalized draws and of the
//!   rank-normalized `|x - median|`.
//! - **Effective sample size.** Geyer's initial monotone sequence on the multi-chain
//!   autocorrelation (the biased autocovariance), with the improved estimate's last term and
//!   `tau` at least `1 / log10(S)`. Bulk: of the rank-normalized split chains. Tail: the smaller
//!   of the 5% and 95% quantile indicators'. Mean: of the split chains.
//! - **Monte Carlo standard error.** Of the mean, `sd / sqrt(ESS_mean)`; of the standard deviation,
//!   Kenney and Keeping's variance of the variance with the effective sample size of the squared
//!   centred draws, to first order; of a quantile, half the width of the Beta interval of its
//!   indicator's effective sample size, read off the sorted draws.
//!
//! Every function returns `None` where `posterior` returns `NA`: chains of unequal length, a
//! non-finite draw, draws constant to within machine epsilon, and fewer than three draws per split
//! chain for an effective sample size. Every sum is a left fold in a fixed order, so the results
//! do not depend on a thread count.

use mantra_types::quantile::{quantile_sorted, QuantileType};

/// Split R-hat of one scalar over several chains (Gelman et al., *Bayesian Data Analysis*, 3rd
/// ed., section 11.4): each chain is cut in two halves and the halves compared as chains. None
/// where there are fewer than four draws per chain, or no variance at all.
pub fn split_r_hat(chains: &[Vec<f64>]) -> Option<f64> {
    let length = chains.iter().map(Vec::len).min()?;
    let half = length / 2;
    if half < 2 {
        return None;
    }
    let halves: Vec<&[f64]> = chains
        .iter()
        .flat_map(|chain| [&chain[..half], &chain[half..2 * half]])
        .collect();
    let m = halves.len() as f64;
    let n = half as f64;
    let means: Vec<f64> = halves.iter().map(|h| h.iter().sum::<f64>() / n).collect();
    let grand = means.iter().sum::<f64>() / m;
    let between = n / (m - 1.0) * means.iter().map(|v| (v - grand).powi(2)).sum::<f64>();
    let within = halves
        .iter()
        .zip(&means)
        .map(|(h, mean)| h.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0))
        .sum::<f64>()
        / m;
    if within <= 0.0 {
        return None;
    }
    Some((((n - 1.0) / n * within + between / n) / within).sqrt())
}

/// The standard error of the mean of several chains' draws by batch means: each chain is cut into
/// `batches` equal batches, and the batch means across every chain are read as independent draws
/// of the mean. The assumption it rests on is that a batch is long against the chain's
/// autocorrelation time; with batches too short it understates the error.
///
/// Returns the standard error and the effective sample size it implies (`variance / se^2`),
/// or none with fewer than two batches in all or no variance.
pub fn batch_means_error(chains: &[Vec<f64>], batches: usize) -> Option<(f64, f64)> {
    let length = chains.iter().map(Vec::len).min()?;
    let size = length / batches.max(1);
    if size == 0 {
        return None;
    }
    let mut means = Vec::new();
    let mut all = Vec::new();
    for chain in chains {
        for b in 0..batches {
            let batch = &chain[b * size..(b + 1) * size];
            means.push(batch.iter().sum::<f64>() / size as f64);
            all.extend_from_slice(batch);
        }
    }
    let k = means.len() as f64;
    if means.len() < 2 {
        return None;
    }
    let grand = means.iter().sum::<f64>() / k;
    let batch_variance = means.iter().map(|v| (v - grand).powi(2)).sum::<f64>() / (k - 1.0);
    let n = all.len() as f64;
    let variance = all.iter().map(|v| (v - grand).powi(2)).sum::<f64>() / (n - 1.0);
    if variance <= 0.0 {
        return None;
    }
    let standard_error = (batch_variance / k).sqrt();
    let effective = if batch_variance > 0.0 {
        variance / (batch_variance / k)
    } else {
        n
    };
    Some((standard_error, effective))
}

/// Draws as columns (one per chain) of equal length.
type Columns = Vec<Vec<f64>>;

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The sample variance (denominator `n - 1`).
fn variance(values: &[f64]) -> f64 {
    let m = mean(values);
    values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (values.len() as f64 - 1.0)
}

fn pooled(columns: &[Vec<f64>]) -> Vec<f64> {
    columns.iter().flatten().copied().collect()
}

fn sorted(values: &[f64]) -> Vec<f64> {
    let mut out = values.to_vec();
    out.sort_by(f64::total_cmp);
    out
}

/// The chains as columns, or none where they differ in length or there are none.
fn columns(chains: &[Vec<f64>]) -> Option<Columns> {
    let length = chains.first()?.len();
    (length > 0 && chains.iter().all(|chain| chain.len() == length)).then(|| chains.to_vec())
}

/// `posterior`'s `should_return_NA`: a non-finite draw, or every draw within machine epsilon of
/// every other.
fn degenerate(columns: &[Vec<f64>]) -> bool {
    let values = pooled(columns);
    if values.iter().any(|v| !v.is_finite()) {
        return true;
    }
    let (low, high) = values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    (high - low).abs() < f64::EPSILON
}

/// Each chain cut into halves (first halves, then second halves), the middle draw of an odd
/// chain dropped.
fn split(columns: &[Vec<f64>]) -> Columns {
    let n = columns[0].len();
    if n == 1 {
        return columns.to_vec();
    }
    let first = n / 2;
    let second = n - n / 2;
    let mut out: Columns = columns.iter().map(|c| c[..first].to_vec()).collect();
    out.extend(columns.iter().map(|c| c[second..].to_vec()));
    out
}

/// The standard normal quantile to full double precision: Acklam's approximation (the engine's
/// `diagnostics::standard_normal_quantile`) and one Halley step on `Phi`, in the lower tail where
/// `Phi(x) - p` keeps its digits.
fn normal_quantile(p: f64) -> f64 {
    if p > 0.5 {
        return -normal_quantile(1.0 - p);
    }
    let x = crate::diagnostics::standard_normal_quantile(p);
    let phi = mantra_types::math::exp(mantra_model::special::ln_ndtr(x));
    let e = phi - p;
    let u = e * (2.0 * std::f64::consts::PI).sqrt() * mantra_types::math::exp(0.5 * x * x);
    x - u / (1.0 + 0.5 * x * u)
}

/// Pooled average ranks of every draw, normal scores of them, in the same shape.
fn rank_normalize(columns: &[Vec<f64>]) -> Columns {
    let values = pooled(columns);
    let s = values.len();
    let mut order: Vec<usize> = (0..s).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let mut ranks = vec![0.0; s];
    let mut start = 0;
    while start < s {
        let mut end = start + 1;
        while end < s && values[order[end]] == values[order[start]] {
            end += 1;
        }
        // Ranks `start + 1 ..= end`, averaged over the tie.
        let average = (start + 1 + end) as f64 / 2.0;
        for &index in &order[start..end] {
            ranks[index] = average;
        }
        start = end;
    }
    let c = 3.0 / 8.0;
    let denominator = s as f64 - 2.0 * c + 1.0;
    let n = columns[0].len();
    columns
        .iter()
        .enumerate()
        .map(|(j, column)| {
            (0..column.len())
                .map(|i| normal_quantile((ranks[j * n + i] - c) / denominator))
                .collect()
        })
        .collect()
}

/// `posterior`'s `.rhat`: the basic R-hat of columns as they are.
fn basic_r_hat(columns: &[Vec<f64>]) -> Option<f64> {
    if columns.len() < 2 || degenerate(columns) {
        return None;
    }
    let n = columns[0].len() as f64;
    let means: Vec<f64> = columns.iter().map(|c| mean(c)).collect();
    let within = mean(&columns.iter().map(|c| variance(c)).collect::<Vec<_>>());
    let between = n * variance(&means);
    Some(((between / within + n - 1.0) / n).sqrt())
}

/// The biased autocovariance of one chain at `lag` (`posterior`'s `autocovariance`: zero for a
/// constant chain).
fn autocovariance(centred: &[f64], constant: bool, lag: usize) -> f64 {
    if constant {
        return 0.0;
    }
    let n = centred.len();
    centred[..n - lag]
        .iter()
        .zip(&centred[lag..])
        .map(|(a, b)| a * b)
        .sum::<f64>()
        / n as f64
}

/// `posterior`'s `.ess` of columns as they are.
fn effective_sample_size(columns: &[Vec<f64>]) -> Option<f64> {
    let chains = columns.len();
    let n = columns[0].len();
    if n < 3 || degenerate(columns) {
        return None;
    }
    let centred: Vec<Vec<f64>> = columns
        .iter()
        .map(|c| {
            let m = mean(c);
            c.iter().map(|v| v - m).collect()
        })
        .collect();
    let constant: Vec<bool> = columns
        .iter()
        .map(|c| c.iter().all(|v| *v == c[0]))
        .collect();
    let acov_mean = |lag: usize| -> f64 {
        centred
            .iter()
            .zip(&constant)
            .map(|(c, &k)| autocovariance(c, k, lag))
            .sum::<f64>()
            / chains as f64
    };
    let nf = n as f64;
    let mean_var = acov_mean(0) * nf / (nf - 1.0);
    let mut var_plus = mean_var * (nf - 1.0) / nf;
    if chains > 1 {
        var_plus += variance(&columns.iter().map(|c| mean(c)).collect::<Vec<_>>());
    }
    let rho_at = |lag: usize| 1.0 - (mean_var - acov_mean(lag)) / var_plus;
    let mut rho = vec![0.0; n];
    let mut t = 0;
    let mut rho_even = 1.0;
    rho[0] = rho_even;
    let mut rho_odd = rho_at(1);
    rho[1] = rho_odd;
    while t + 5 < n && !(rho_even + rho_odd).is_nan() && rho_even + rho_odd > 0.0 {
        t += 2;
        rho_even = rho_at(t);
        rho_odd = rho_at(t + 1);
        if rho_even + rho_odd >= 0.0 {
            rho[t] = rho_even;
            rho[t + 1] = rho_odd;
        }
    }
    let max_t = t;
    if rho_even > 0.0 {
        rho[max_t] = rho_even;
    }
    // Geyer's initial monotone sequence.
    let mut t = 0;
    while t + 4 <= max_t {
        t += 2;
        if rho[t] + rho[t + 1] > rho[t - 2] + rho[t - 1] {
            rho[t] = (rho[t - 2] + rho[t - 1]) / 2.0;
            rho[t + 1] = rho[t];
        }
    }
    let total = (chains * n) as f64;
    // R's `rho[1:max_t]`: with `max_t = 0`, `1:0` reads the first term alone.
    let leading: f64 = if max_t == 0 {
        rho[0]
    } else {
        rho[..max_t].iter().sum()
    };
    let mut tau = -1.0 + 2.0 * leading + rho[max_t];
    let bound = 1.0 / mantra_types::math::log10(total);
    if tau < bound {
        tau = bound;
    }
    Some(total / tau)
}

/// The draws at or below their pooled `prob` quantile (Hyndman and Fan type 7), as `0`/`1`.
fn quantile_indicator(columns: &[Vec<f64>], prob: f64) -> Option<Columns> {
    let all = sorted(&pooled(columns));
    let prob = if prob == 1.0 {
        let len = all.len() as f64;
        (len - 0.5) / len
    } else {
        prob
    };
    let q = quantile_sorted(&all, prob, QuantileType::Type7)?;
    Some(
        columns
            .iter()
            .map(|c| c.iter().map(|v| f64::from(u8::from(*v <= q))).collect())
            .collect(),
    )
}

/// The rank-normalized split R-hat (the larger of the bulk and the folded tail).
pub fn rank_normalized_r_hat(chains: &[Vec<f64>]) -> Option<f64> {
    let columns = columns(chains)?;
    let bulk = basic_r_hat(&rank_normalize(&split(&columns)))?;
    let all = sorted(&pooled(&columns));
    let median = quantile_sorted(&all, 0.5, QuantileType::Type7)?;
    let folded: Columns = columns
        .iter()
        .map(|c| c.iter().map(|v| (v - median).abs()).collect())
        .collect();
    let tail = basic_r_hat(&rank_normalize(&split(&folded)))?;
    Some(bulk.max(tail))
}

/// The bulk effective sample size: of the rank-normalized split chains.
pub fn ess_bulk(chains: &[Vec<f64>]) -> Option<f64> {
    let columns = columns(chains)?;
    effective_sample_size(&rank_normalize(&split(&columns)))
}

/// The effective sample size of the indicator of the pooled `prob` quantile.
pub fn ess_quantile(chains: &[Vec<f64>], prob: f64) -> Option<f64> {
    let columns = columns(chains)?;
    if degenerate(&columns) || !(0.0..=1.0).contains(&prob) {
        return None;
    }
    effective_sample_size(&split(&quantile_indicator(&columns, prob)?))
}

/// The tail effective sample size: the smaller of the 5% and 95% quantiles'.
pub fn ess_tail(chains: &[Vec<f64>]) -> Option<f64> {
    Some(ess_quantile(chains, 0.05)?.min(ess_quantile(chains, 0.95)?))
}

/// The effective sample size of the mean: of the split chains.
pub fn ess_mean(chains: &[Vec<f64>]) -> Option<f64> {
    let columns = columns(chains)?;
    effective_sample_size(&split(&columns))
}

/// The Monte Carlo standard error of the mean.
pub fn mcse_mean(chains: &[Vec<f64>]) -> Option<f64> {
    let ess = ess_mean(chains)?;
    Some(variance(&pooled(chains)).sqrt() / ess.sqrt())
}

/// The Monte Carlo standard error of the standard deviation.
pub fn mcse_sd(chains: &[Vec<f64>]) -> Option<f64> {
    let columns = columns(chains)?;
    let centre = mean(&pooled(&columns));
    let squared: Columns = columns
        .iter()
        .map(|c| c.iter().map(|v| (v - centre) * (v - centre)).collect())
        .collect();
    let ess = ess_mean(&squared)?;
    let all = pooled(&squared);
    let expected = mean(&all);
    let fourth = mean(&all.iter().map(|v| v * v).collect::<Vec<_>>());
    let variance_of_variance = (fourth - expected * expected) / ess;
    Some((variance_of_variance / expected / 4.0).sqrt())
}

/// The Monte Carlo standard error of the pooled `prob` quantile.
pub fn mcse_quantile(chains: &[Vec<f64>], prob: f64) -> Option<f64> {
    let ess = ess_quantile(chains, prob)?;
    // `posterior`'s literal probabilities of plus and minus one standard deviation.
    let a = [0.1586553, 0.8413447].map(|p| {
        crate::derived_metrics::beta_quantile(p, ess * prob + 1.0, ess * (1.0 - prob) + 1.0)
    });
    let all = sorted(&pooled(chains));
    let s = all.len();
    let first = ((a[0] * s as f64).floor() as usize).max(1);
    let second = ((a[1] * s as f64).ceil() as usize).min(s);
    Some((all[second - 1] - all[first - 1]) / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KeyedRng;

    #[test]
    fn split_r_hat_is_one_for_identical_halves_and_large_for_separated_chains() {
        let wave: Vec<f64> = (0..40).map(|i| f64::from(i % 4)).collect();
        let together = split_r_hat(&[wave.clone(), wave.clone()]).unwrap();
        assert!((together - 1.0).abs() < 0.05, "{together}");
        let shifted: Vec<f64> = wave.iter().map(|v| v + 100.0).collect();
        assert!(split_r_hat(&[wave, shifted]).unwrap() > 10.0);
        assert!(split_r_hat(&[vec![1.0, 2.0, 3.0]]).is_none());
    }

    #[test]
    fn batch_means_recovers_the_error_of_independent_draws() {
        // An independent stream: the batch-means error is the plain standard error to within its
        // own sampling noise, and a constant chain has none.
        let mut rng = KeyedRng::new(54, None, 0, "s", "batch_means_test");
        let chain: Vec<f64> = (0..4000).map(|_| rng.sample_standard_normal()).collect();
        let (se, ess) = batch_means_error(&[chain], 40).unwrap();
        let plain = 1.0 / 4000f64.sqrt();
        assert!((se / plain - 1.0).abs() < 0.4, "{se} against {plain}");
        assert!(ess > 2000.0 && ess < 8000.0, "{ess}");
        assert!(batch_means_error(&[vec![2.0; 100]], 10).is_none());
    }

    /// The Park-Miller stream of `validation/scripts/chain_diagnostics_posterior_reference.R`:
    /// exact in doubles, so R and Rust see the same draws.
    fn park_miller(seed: f64, n: usize) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = (16807.0 * s) % 2_147_483_647.0;
                s / 2_147_483_647.0
            })
            .collect()
    }

    fn case(
        chains: usize,
        iterations: usize,
        phi: f64,
        shift: f64,
        seed: f64,
        ties: bool,
    ) -> Vec<Vec<f64>> {
        (0..chains)
            .map(|c| {
                let u = park_miller(seed + (c + 1) as f64, iterations);
                let mut x = 0.0;
                u.iter()
                    .map(|v| {
                        x = phi * x + (v - 0.5);
                        let draw = x + shift * c as f64;
                        if ties {
                            (draw * 10.0).floor() / 10.0
                        } else {
                            draw
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// R `posterior` 1.7.0's values, from the reference script: R-hat, bulk, tail and mean ESS,
    /// the 5% quantile's ESS, and the MCSE of the mean, the SD and the 5% and 95% quantiles.
    #[allow(clippy::type_complexity)]
    const REFERENCE: [(&str, (usize, usize, f64, f64, f64, bool), [Option<f64>; 9]); 6] = [
        (
            "ordinary",
            (4, 200, 0.8, 0.0, 11.0, false),
            [
                Some(1.0681531747081388),
                Some(57.415537310414656),
                Some(128.56840256267793),
                Some(60.23714229102006),
                Some(141.96757775378322),
                Some(0.06420792918048523),
                Some(0.02495980565314006),
                Some(0.0785323085303028),
                Some(0.07986580390645259),
            ],
        ),
        (
            "odd_shifted",
            (4, 201, 0.6, 0.15, 23.0, false),
            [
                Some(1.1785502679409898),
                Some(16.36041670093427),
                Some(70.81611923432557),
                Some(16.38984088468309),
                Some(70.81611923432557),
                Some(0.10100558756253218),
                Some(0.016288222484776738),
                Some(0.06575573632586679),
                Some(0.02769326172915576),
            ],
        ),
        (
            "antithetic",
            (3, 300, -0.5, 0.0, 37.0, false),
            [
                Some(0.9998926710452727),
                Some(2658.8182584953925),
                Some(715.4306450553839),
                Some(2658.8182584953925),
                Some(715.4306450553839),
                Some(0.006384218984777134),
                Some(0.007941190449765562),
                Some(0.027031656134985038),
                Some(0.014069611275755067),
            ],
        ),
        (
            "ties",
            (4, 150, 0.3, 0.0, 41.0, true),
            [
                Some(0.9983951960494114),
                Some(405.59903741022964),
                Some(371.35234233311473),
                Some(429.7054804455735),
                Some(371.35234233311473),
                Some(0.014367831048163509),
                Some(0.006769253204370233),
                Some(0.04999999999999999),
                Some(0.0),
            ],
        ),
        (
            "short",
            (4, 5, 0.2, 0.0, 53.0, false),
            [
                Some(1.485379968411181),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
        ),
        (
            "no_lags",
            (4, 8, 0.2, 0.0, 67.0, false),
            [
                Some(0.9912760966530408),
                Some(16.0),
                Some(16.0),
                Some(16.0),
                Some(16.0),
                Some(0.0727302951904013),
                Some(0.03359515708932711),
                Some(0.027897461418946),
                Some(0.11420456429349471),
            ],
        ),
    ];

    #[test]
    fn every_diagnostic_is_posterior_s_value() {
        for (name, (chains, iterations, phi, shift, seed, ties), expected) in REFERENCE {
            let draws = case(chains, iterations, phi, shift, seed, ties);
            let got = [
                rank_normalized_r_hat(&draws),
                ess_bulk(&draws),
                ess_tail(&draws),
                ess_mean(&draws),
                ess_quantile(&draws, 0.05),
                mcse_mean(&draws),
                mcse_sd(&draws),
                mcse_quantile(&draws, 0.05),
                mcse_quantile(&draws, 0.95),
            ];
            let names = [
                "rhat",
                "ess_bulk",
                "ess_tail",
                "ess_mean",
                "ess_q05",
                "mcse_mean",
                "mcse_sd",
                "mcse_q05",
                "mcse_q95",
            ];
            for ((got, expected), what) in got.iter().zip(expected).zip(names) {
                match (got, expected) {
                    (Some(a), Some(b)) => assert!(
                        (a - b).abs() <= 1e-10 * b.abs().max(1e-3),
                        "{name} {what}: {a} against posterior's {b}"
                    ),
                    (None, None) => {}
                    _ => panic!("{name} {what}: {got:?} against posterior's {expected:?}"),
                }
            }
        }
    }

    #[test]
    fn a_constant_or_non_finite_or_ragged_draw_set_has_no_diagnostic() {
        let constant = vec![vec![1.5; 50]; 4];
        assert!(rank_normalized_r_hat(&constant).is_none());
        assert!(ess_bulk(&constant).is_none());
        assert!(mcse_quantile(&constant, 0.5).is_none());
        let mut infinite = case(4, 50, 0.5, 0.0, 3.0, false);
        infinite[2][7] = f64::INFINITY;
        assert!(ess_mean(&infinite).is_none());
        let mut ragged = case(4, 50, 0.5, 0.0, 3.0, false);
        ragged[1].pop();
        assert!(ess_tail(&ragged).is_none());
    }

    #[test]
    fn the_normal_quantile_is_refined_to_full_precision() {
        // Phi^-1 at points where the value is known in closed form or to many digits.
        assert_eq!(normal_quantile(0.5), 0.0);
        for (p, x) in [
            (0.975, 1.959_963_984_540_054),
            (0.841_344_746_068_542_9, 1.0),
            (1e-10, -6.361_340_902_404_056),
        ] {
            let got = normal_quantile(p);
            assert!(
                (got - x).abs() <= 4e-15 * x.abs().max(1.0),
                "{p}: {got} against {x}"
            );
        }
    }
}
