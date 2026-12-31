//! The spread of the empirical Bayes estimates and of the weighted residuals.

use mantra_model::ExecutableModelPlan;

use super::{EndpointEpsilonShrinkage, EpsilonShrinkage, EtaShrinkage};

/// The mean of `values` and their sample variance, each `NaN` where there are too few values to
/// have one (issue #512).
fn mean_and_variance(values: &[f64]) -> (f64, f64) {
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
/// against `model`'s Omega, and the mean of the individual posterior shrinkages. `etas` and
/// `posterior_variances` are one vector per subject.
pub(super) fn eta_shrinkage(
    model: &ExecutableModelPlan,
    etas: &[Vec<f64>],
    posterior_variances: &[Vec<f64>],
    run_shash: bool,
) -> Vec<EtaShrinkage> {
    let subjects = etas.len() as f64;
    (0..model.eta_dimension())
        .map(|k| {
            let name = model.eta_ids[k].0.clone();
            let omega_k = model.omega[k][k];
            let population_sd = omega_k.sqrt();
            let ebes: Vec<f64> = etas.iter().map(|eta| eta[k]).collect();
            let (empirical_mean, variance) = mean_and_variance(&ebes);
            let empirical_sd = variance.sqrt();
            let sd_fraction = if population_sd > 0.0 {
                1.0 - empirical_sd / population_sd
            } else {
                0.0
            };
            let var_fraction = if omega_k > 0.0 {
                1.0 - variance / omega_k
            } else {
                0.0
            };
            let mean_individual = if omega_k > 0.0 {
                let mean_posterior =
                    posterior_variances.iter().map(|v| v[k]).sum::<f64>() / subjects;
                (1.0 - mean_posterior / omega_k) * 100.0
            } else {
                0.0
            };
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
/// order, pooled and by endpoint.
pub(super) fn epsilon_shrinkage(
    model: &ExecutableModelPlan,
    iwres: &[(usize, f64)],
    npde: &[f64],
) -> EpsilonShrinkage {
    let spread = |values: &[f64]| {
        let sd = mean_and_variance(values).1.sqrt();
        (sd, 1.0 - sd)
    };
    let pooled: Vec<f64> = iwres.iter().map(|&(_, value)| value).collect();
    let (sd_iwres, fraction) = spread(&pooled);
    let by_endpoint = if model.endpoint_count() > 1 {
        model
            .endpoints
            .iter()
            .enumerate()
            .map(|(index, endpoint)| {
                let values: Vec<f64> = iwres
                    .iter()
                    .filter(|&&(e, _)| e == index)
                    .map(|&(_, value)| value)
                    .collect();
                let (sd, fraction) = spread(&values);
                EndpointEpsilonShrinkage {
                    endpoint: endpoint.id.clone(),
                    sd_shrinkage_percent: fraction * 100.0,
                    sd_iwres: sd,
                    observation_count: values.len(),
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
        sd_npde: (npde.len() > 1).then(|| mean_and_variance(npde).1.sqrt()),
        observation_count: pooled.len(),
        by_endpoint,
    }
}
