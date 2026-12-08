//! Information criteria of a fitted objective (issue #176; written for reuse by model averaging,
//! issue #322): `AIC = 2 NLL + 2 k` and `BIC = 2 NLL + k ln n`, where `NLL` is the fit's named
//! marginal objective, `k` the number of coordinates the fit estimated and `n` a declared sample
//! size. Each value is named after the objective it penalizes (`aic(LaplaceContinuous)`), never
//! after a likelihood it is not. A criterion is refused by name for an objective that is not a
//! marginal negative log-likelihood: a posterior mode under a population prior (`map(...)`) or a
//! first-order law's stage result. Two criteria are ranked only where their objectives may be
//! (`comparison::commensurability`).

use mantra_model::held::{resolve_held_parameters, HeldParameterRequest};
use mantra_model::{MixtureWeights, ModelPackage};

/// The coordinates a fit of `package` estimates, by name: every free fixed effect, residual
/// scale, free covariance coordinate (a `same` replica and a held cell contribute none, a
/// relation's auxiliary is one) in `mantra-information`'s theta order, then the class weights of
/// a mixture whose weights are fitted (one fewer than the classes: the simplex's chart).
pub fn estimated_coordinates(
    package: &ModelPackage,
    held: Option<&HeldParameterRequest>,
) -> Result<Vec<String>, String> {
    let mut plan = package.compile().map_err(|e| e.to_string())?;
    if let Some(request) = held {
        let held = resolve_held_parameters(&package.scientific_model, request)
            .map_err(|e| e.to_string())?;
        plan = plan
            .with_held_parameters(&held)
            .map_err(|e| e.to_string())?;
    }
    let mut names = mantra_information::theta_parameter_names(&plan);
    if let Some(mixture) = &package.scientific_model.population_mixture {
        if let MixtureWeights::Fit { .. } = mixture.weights {
            let classes = &mixture.classes;
            for class in classes.iter().take(classes.len().saturating_sub(1)) {
                names.push(format!("mixture_weight_alr[{}]", class.id.0));
            }
        }
    }
    Ok(names)
}

/// `2 NLL + 2 k`.
pub fn aic(negative_log_likelihood: f64, coordinates: usize) -> f64 {
    2.0 * negative_log_likelihood + 2.0 * coordinates as f64
}

/// `2 NLL + k ln n`; refused where `n` is zero.
pub fn bic(
    negative_log_likelihood: f64,
    coordinates: usize,
    sample_size: u64,
) -> Result<f64, String> {
    if sample_size == 0 {
        return Err("BIC needs a sample size of at least one".into());
    }
    Ok(2.0 * negative_log_likelihood
        + coordinates as f64 * mantra_types::math::ln(sample_size as f64))
}

/// Why a fit's objective takes no information criterion, or `None` where it does.
pub fn refusal(result: &mantra_fit::AnyFitResult) -> Option<String> {
    if result.population_prior().is_some() {
        return Some(format!(
            "{} is a posterior mode under a population prior, not a marginal negative \
             log-likelihood: no information criterion is defined for it",
            result.objective_name()
        ));
    }
    if let Some(record) = result.group_lasso() {
        return Some(mantra_fit::group_lasso::penalized_refusal(
            &record.objective,
            "an information criterion",
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_criteria_are_their_formulas_and_bic_needs_a_sample() {
        assert_eq!(aic(10.0, 3), 26.0);
        let value = bic(10.0, 3, 100).unwrap();
        assert!((value - (20.0 + 3.0 * mantra_types::math::ln(100.0))).abs() < 1e-12);
        assert!(bic(10.0, 3, 0).is_err());
    }
}
