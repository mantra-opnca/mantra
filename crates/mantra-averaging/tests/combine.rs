//! Issue #322: the mixture's arithmetic against `mantra_reference::model_averaging`. The wrong
//! implementations it separates: quantiles averaged across models, a variance without the
//! models' disagreement, unequal draw counts read as unequal weights, weights that underflow.

use mantra_averaging::combine::{aic_weights, combine, probability, Component};
use mantra_reference::model_averaging as oracle;

fn components<'a>(weights: &[f64], samples: &'a [Vec<f64>]) -> Vec<Component<'a>> {
    weights
        .iter()
        .zip(samples)
        .map(|(weight, values)| Component {
            weight: *weight,
            values,
        })
        .collect()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0), "{a} is not {b}");
}

#[test]
fn aic_weights_are_their_definition_and_survive_objectives_of_any_size() {
    let aic = [812.4, 810.1, 829.9];
    for (a, b) in aic_weights(&aic).iter().zip(oracle::akaike_weights(&aic)) {
        close(*a, b);
    }
    // exp(-0.5 AIC) is zero for every one of these; a shift changes no weight.
    let far: Vec<f64> = aic.iter().map(|a| a + 1e6).collect();
    for (a, b) in aic_weights(&far).iter().zip(aic_weights(&aic)) {
        assert!((a - b).abs() < 1e-9);
    }
}

#[test]
fn a_mixture_of_unequal_draw_counts_is_the_weighted_law() {
    let samples: Vec<Vec<f64>> = vec![
        (0..40).map(|i| 1.0 + 0.01 * f64::from(i)).collect(),
        (0..7).map(|i| 3.0 + 0.3 * f64::from(i)).collect(),
        vec![2.0, 2.0, -5.0],
    ];
    let weights = [0.2, 0.7, 0.1];
    let found = combine(&components(&weights, &samples), 0.9);
    let (mean, variance) = oracle::mixture_moments(&weights, &samples);
    close(found.mean, mean);
    close(
        found.within_model_variance + found.between_model_variance,
        variance,
    );
    for (value, p) in [
        (found.lower, 0.05),
        (found.median, 0.5),
        (found.upper, 0.95),
    ] {
        assert_eq!(value, oracle::mixture_quantile(&weights, &samples, p));
    }
    // The average of the models' own medians is another number.
    let averaged: f64 = weights
        .iter()
        .zip(&samples)
        .map(|(w, s)| w * combine(&components(&[1.0], std::slice::from_ref(s)), 0.9).median)
        .sum();
    assert!((averaged - found.median).abs() > 0.1);
    let (p, _) = probability(&components(&weights, &samples), |v| v <= 2.0);
    close(p, oracle::mixture_cdf(&weights, &samples, 2.0));
}

#[test]
fn a_model_without_weight_and_a_single_value_change_nothing() {
    let samples = vec![vec![1.0], vec![f64::NAN], vec![4.0]];
    let found = combine(&components(&[0.25, 0.0, 0.75], &samples), 0.9);
    assert_eq!((found.mean, found.lower, found.upper), (3.25, 1.0, 4.0));
    assert_eq!(found.within_model_variance, 0.0);
    close(found.between_model_variance, 0.25 * 0.75 * 9.0);
    // One value has no spread to read an error from.
    assert_eq!(found.mean_monte_carlo_error, None);
}
