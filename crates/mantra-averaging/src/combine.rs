//! Weights and weighted distributions (issue #322): AIC weights through a log-sum-exp, and the
//! distribution, moments and probabilities of a finite mixture of empirical distributions.

use mantra_types::math;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// `exp(-(AIC_m - AIC_min) / 2)`, normalized.
pub fn aic_weights(aic: &[f64]) -> Vec<f64> {
    let logs: Vec<f64> = aic.iter().map(|value| -0.5 * value).collect();
    let total = math::log_sum_exp(&logs);
    logs.iter().map(|value| math::exp(value - total)).collect()
}

/// One component of a mixture: its weight and its equally weighted values.
#[derive(Debug, Clone, Copy)]
pub struct Component<'a> {
    pub weight: f64,
    pub values: &'a [f64],
}

/// The combined distribution of one output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Combined {
    pub mean: f64,
    pub lower: f64,
    pub median: f64,
    pub upper: f64,
    /// `sum_m w_m Var_m`: what the models' own distributions carry.
    pub within_model_variance: f64,
    /// `sum_m w_m (mean_m - mean)^2`: what the models disagree by.
    pub between_model_variance: f64,
    /// The Monte Carlo standard error of `mean`, from the draws of each model at held weights.
    /// Absent where a model has one value, which has no spread to read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_monte_carlo_error: Option<f64>,
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The smallest value whose cumulative probability reaches `p`: the inverse of the mixture's own
/// distribution function, never an average of the components' quantiles.
fn quantile(components: &[Component<'_>], p: f64) -> f64 {
    let (mut values, mut weights) = (Vec::new(), Vec::new());
    for component in components.iter().filter(|c| c.weight > 0.0) {
        values.extend_from_slice(component.values);
        let mass = component.weight / component.values.len() as f64;
        weights.resize(values.len(), mass);
    }
    mantra_types::quantile::weighted_inverse_cdf(&values, &weights, p).unwrap_or(f64::NAN)
}

/// The mixture of `components` (weights summing to one, every one with weight holding values).
pub fn combine(components: &[Component<'_>], level: f64) -> Combined {
    let live: Vec<&Component<'_>> = components.iter().filter(|c| c.weight > 0.0).collect();
    let means: Vec<f64> = live.iter().map(|c| mean(c.values)).collect();
    let overall: f64 = live.iter().zip(&means).map(|(c, m)| c.weight * m).sum();
    let (mut within, mut between) = (0.0, 0.0);
    let mut error = Some(0.0);
    for (component, center) in live.iter().zip(&means) {
        let n = component.values.len() as f64;
        let squares: f64 = component.values.iter().map(|v| (v - center).powi(2)).sum();
        within += component.weight * squares / n;
        between += component.weight * (center - overall).powi(2);
        error = error
            .filter(|_| n > 1.0)
            .map(|e| e + component.weight.powi(2) * squares / (n - 1.0) / n);
    }
    let tail = 0.5 * (1.0 - level);
    Combined {
        mean: overall,
        lower: quantile(components, tail),
        median: quantile(components, 0.5),
        upper: quantile(components, 1.0 - tail),
        within_model_variance: within,
        between_model_variance: between,
        mean_monte_carlo_error: error.map(f64::sqrt),
    }
}

/// `sum_m w_m P_m(holds)` and its Monte Carlo standard error at held weights.
pub fn probability(components: &[Component<'_>], holds: impl Fn(f64) -> bool) -> (f64, f64) {
    let (mut total, mut variance) = (0.0, 0.0);
    for component in components.iter().filter(|c| c.weight > 0.0) {
        let n = component.values.len() as f64;
        let p = component.values.iter().filter(|v| holds(**v)).count() as f64 / n;
        total += component.weight * p;
        variance += component.weight.powi(2) * p * (1.0 - p) / n;
    }
    (total, variance.sqrt())
}

/// An approximate interval of the mixture's `p` quantile at `level`: the quantiles at `p` plus or
/// minus the Monte Carlo error of the mixture's distribution function there. `None` on a side the
/// draws do not bound.
pub fn quantile_interval(
    components: &[Component<'_>],
    p: f64,
    level: f64,
) -> (Option<f64>, Option<f64>) {
    let at = quantile(components, p);
    let (_, error) = probability(components, |value| value <= at);
    // A distribution function estimated as 0 or 1 in every component has no visible error; the
    // error of one more draw on either side is the least it can have.
    let least = components
        .iter()
        .filter(|c| c.weight > 0.0)
        .map(|c| (c.weight / c.values.len() as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let z = mantra_engine::diagnostics::refined_standard_normal_quantile(0.5 * (1.0 + level));
    let half = z * error.max(least);
    (
        (p - half > 0.0).then(|| quantile(components, p - half)),
        (p + half < 1.0).then(|| quantile(components, p + half)),
    )
}
