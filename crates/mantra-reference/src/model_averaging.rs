//! Independent oracles of model averaging (issue #322), from the definitions: weights as ratios
//! of plain exponentials, a mixture's quantile by asking every value for its cumulative
//! probability, its variance by the second moment. Shares no code with `mantra-averaging`.

use mantra_types::math;

/// Each `exp(-(AIC_m - AIC_min) / 2)` over their sum.
pub fn akaike_weights(aic: &[f64]) -> Vec<f64> {
    let least = aic.iter().copied().fold(f64::INFINITY, f64::min);
    let terms: Vec<f64> = aic.iter().map(|a| math::exp(-0.5 * (a - least))).collect();
    let total: f64 = terms.iter().sum();
    terms.iter().map(|term| term / total).collect()
}

/// The probability the mixture gives values at most `x`.
pub fn mixture_cdf(weights: &[f64], samples: &[Vec<f64>], x: f64) -> f64 {
    weights
        .iter()
        .zip(samples)
        .map(|(w, sample)| {
            w * sample.iter().filter(|v| **v <= x).count() as f64 / sample.len() as f64
        })
        .sum()
}

/// The smallest value of positive probability whose cumulative probability is at least `p`.
pub fn mixture_quantile(weights: &[f64], samples: &[Vec<f64>], p: f64) -> f64 {
    let mut best = f64::INFINITY;
    for (weight, sample) in weights.iter().zip(samples) {
        for value in sample.iter().filter(|_| *weight > 0.0) {
            if mixture_cdf(weights, samples, *value) >= p - 1e-12 {
                best = best.min(*value);
            }
        }
    }
    best
}

/// The mixture's mean and `E[X^2] - E[X]^2`.
pub fn mixture_moments(weights: &[f64], samples: &[Vec<f64>]) -> (f64, f64) {
    let moment = |power: i32| -> f64 {
        weights
            .iter()
            .zip(samples)
            .map(|(w, sample)| {
                w * sample.iter().map(|v| v.powi(power)).sum::<f64>() / sample.len() as f64
            })
            .sum()
    };
    let mean = moment(1);
    (mean, moment(2) - mean * mean)
}

/// The first index of the lowest criterion, fewer coordinates breaking an exact tie.
pub fn selected(criterion: &[Option<f64>], coordinates: &[usize]) -> Option<usize> {
    let least = criterion
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let tied: Vec<usize> = (0..criterion.len())
        .filter(|i| criterion[*i] == Some(least))
        .collect();
    let fewest = tied.iter().map(|i| coordinates[*i]).min()?;
    tied.into_iter().find(|i| coordinates[*i] == fewest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_oracles_agree_with_hand_values() {
        // exp(-1) against 1.
        let w = akaike_weights(&[10.0, 12.0]);
        assert!((w[0] - 0.731_058_578_630_004_9).abs() < 1e-15);
        let samples = vec![vec![0.0, 2.0], vec![10.0]];
        // Masses 0.25, 0.25, 0.5.
        assert_eq!(mixture_quantile(&[0.5, 0.5], &samples, 0.5), 2.0);
        assert_eq!(mixture_quantile(&[0.5, 0.5], &samples, 0.51), 10.0);
        // Mean 5.5; second moment 0.5 * 2 + 0.5 * 100 = 51.
        assert_eq!(mixture_moments(&[0.5, 0.5], &samples), (5.5, 20.75));
        assert_eq!(selected(&[Some(3.0), None, Some(3.0)], &[5, 1, 4]), Some(2));
    }
}
