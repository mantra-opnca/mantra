//! The spread of the empirical Bayes estimates and of the weighted residuals.

use mantra_model::ExecutableModelPlan;

use super::{EndpointEpsilonShrinkage, EpsilonShrinkage, EtaShrinkage};

/// The mean of `values` and their sample variance, each `NaN` where there are too few values to
/// have one (issue #512).
///
/// With `weights`, one per value, the mean is the weighted one and the variance the
/// reliability-weighted one, `sum w (v - m)^2 / (V1 - V2 / V1)` with `V1 = sum w` and
/// `V2 = sum w^2`: the sample variance at equal weights, whatever they are. It has none where the
/// weights amount to fewer than two values, `V1^2 / V2 < 2`.
pub(super) fn mean_and_variance(values: &[f64], weights: Option<&[f64]>) -> (f64, f64) {
    if let Some(weights) = weights {
        let total: f64 = weights.iter().sum();
        let squares: f64 = weights.iter().map(|w| w * w).sum();
        if total <= 0.0 {
            return (f64::NAN, f64::NAN);
        }
        let of = |f: &dyn Fn(f64) -> f64| -> f64 {
            values.iter().zip(weights).map(|(&v, w)| w * f(v)).sum()
        };
        let mean = of(&|v| v) / total;
        // Two equal weights amount to exactly two values, but for rounding.
        if total * total / squares < 2.0 - 1e-9 {
            return (mean, f64::NAN);
        }
        let variance = of(&|v| (v - mean).powi(2)) / (total - squares / total);
        return (mean, variance);
    }
    let n = values.len() as f64;
    if values.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mean = values.iter().sum::<f64>() / n;
    let variance = if values.len() > 1 {
        values
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / (n - 1.0)
    } else {
        f64::NAN
    };
    (mean, variance)
}

/// One row per subject-level random effect: the estimates' spread over the evaluated subjects
/// against `model`'s Omega, and the mean of the individual posterior shrinkages. An effect whose
/// variance is zero has no shrinkage. With `weights`, each subject weighs its own. `etas` and
/// `posterior_variances` are one vector per subject, each weighing one or its own of `weights`.
/// An effect of variance zero has no shrinkage.
pub(super) fn eta_shrinkage(
    model: &ExecutableModelPlan,
    etas: &[Vec<f64>],
    posterior_variances: &[Vec<f64>],
    weights: Option<&[f64]>,
    run_shash: bool,
) -> Vec<EtaShrinkage> {
    (0..model.eta_dimension())
        .map(|k| {
            let name = model.eta_ids[k].0.clone();
            let omega_k = model.omega[k][k];
            let population_sd = omega_k.sqrt();
            let ebes: Vec<f64> = etas.iter().map(|eta| eta[k]).collect();
            let (empirical_mean, variance) = mean_and_variance(&ebes, weights);
            let empirical_sd = variance.sqrt();
            // Against a variance of zero there is no fraction to take.
            let of_prior = |ratio: f64| {
                if omega_k > 0.0 {
                    1.0 - ratio
                } else {
                    f64::NAN
                }
            };
            let sd_fraction = of_prior(empirical_sd / population_sd);
            let var_fraction = of_prior(variance / omega_k);
            let posterior: Vec<f64> = posterior_variances.iter().map(|v| v[k]).collect();
            let mean_individual =
                of_prior(mean_and_variance(&posterior, weights).0 / omega_k) * 100.0;
            let (shash, shash_failure) = if run_shash && ebes.len() >= 3 {
                match crate::variability::evaluate_shash_diagnostics(&name, &ebes) {
                    Ok(shash) => (Some(shash), None),
                    Err(error) => (None, Some(error.to_string())),
                }
            } else {
                (None, None)
            };
            let shash = shash.as_ref();
            EtaShrinkage {
                name,
                sd_shrinkage_fraction: sd_fraction,
                sd_shrinkage_percent: sd_fraction * 100.0,
                var_shrinkage_fraction: var_fraction,
                var_shrinkage_percent: var_fraction * 100.0,
                empirical_mean,
                empirical_sd,
                population_sd,
                mean_individual_shrinkage_percent: mean_individual,
                sample_skewness: shash.map(|value| value.sample_skewness),
                sample_excess_kurtosis: shash.map(|value| value.sample_excess_kurtosis),
                shash_epsilon: shash.map(|value| value.shash_epsilon),
                shash_delta: shash.map(|value| value.shash_delta),
                shash_location: shash.and_then(|value| value.shash_location),
                shash_scale: shash.and_then(|value| value.shash_scale),
                shash_deviance: shash.map(|value| value.deviance),
                shash_p_value: shash.map(|value| value.p_value),
                shash_score_statistic: shash.map(|value| value.score_statistic),
                shash_score_p_value: shash.map(|value| value.score_p_value),
                shash_score_rejects_gaussian: shash.map(|value| value.score_rejects_gaussian),
                shash_decision_test: shash.map(|value| value.decision_test),
                shash_optimization_status: shash.map(|value| value.optimization_status),
                shash_optimizer_iterations: shash.map(|value| value.optimizer_iterations),
                shash_optimizer_evaluations: shash.map(|value| value.optimizer_evaluations),
                shash_epsilon_standard_error: shash.and_then(|value| value.epsilon_standard_error),
                shash_delta_standard_error: shash.and_then(|value| value.delta_standard_error),
                shash_classification: shash.map(|value| value.diagnostic_classification.clone()),
                shash_failure,
            }
        })
        .collect()
}

/// The residual shrinkage of the individually weighted residuals, `(endpoint, IWRES)` in report
/// order with a weight each or none, pooled and by the endpoints whose records have one.
pub(super) fn epsilon_shrinkage(
    model: &ExecutableModelPlan,
    iwres: &[(usize, f64)],
    weights: Option<&[f64]>,
    npde: &[f64],
) -> EpsilonShrinkage {
    let spread = |of: &dyn Fn(usize) -> bool| {
        let within = || iwres.iter().enumerate().filter(|(_, (e, _))| of(*e));
        let values: Vec<f64> = within().map(|(_, &(_, value))| value).collect();
        let weights: Option<Vec<f64>> =
            weights.map(|weights| within().map(|(place, _)| weights[place]).collect());
        let sd = mean_and_variance(&values, weights.as_deref()).1.sqrt();
        (sd, 1.0 - sd, values.len())
    };
    let (sd_iwres, fraction, observation_count) = spread(&|_| true);
    let by_endpoint = if model.endpoint_count() > 1 {
        model
            .endpoints
            .iter()
            .enumerate()
            .filter(|(_, endpoint)| !crate::hidden_markov::is_subject_scored(&endpoint.residual))
            .map(|(index, endpoint)| {
                let (sd, fraction, observation_count) = spread(&|of| of == index);
                EndpointEpsilonShrinkage {
                    endpoint: endpoint.id.clone(),
                    sd_shrinkage_percent: fraction * 100.0,
                    sd_iwres: sd,
                    observation_count,
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    EpsilonShrinkage {
        sd_shrinkage_fraction: fraction,
        sd_shrinkage_percent: fraction * 100.0,
        sd_iwres,
        sd_npde: (npde.len() > 1).then(|| mean_and_variance(npde, None).1.sqrt()),
        observation_count,
        by_endpoint,
    }
}
