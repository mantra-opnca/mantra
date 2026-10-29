//! Population priors and maximum a posteriori fitting (issue #202, `docs/population-priors.md`).
//!
//! A [`PopulationPriorDocument`] is an analysis request. [`ResolvedPopulationPrior`] resolves it
//! against a compiled plan once per fit; [`BoundPopulationPrior`] binds that to one fitter's
//! coordinate vector, in chart or theta order. Every fitter adds the bound prior's value,
//! gradient, Hessian and metric outside its likelihood routines, so no likelihood cache ever holds
//! a prior-inclusive number.

pub(crate) mod bound;
pub mod conversion;
pub mod document;
pub(crate) mod families;
pub mod inverse_wishart;
pub(crate) mod linear;
pub mod record;
pub(crate) mod resolve;
#[cfg(test)]
mod tests;

pub(crate) use bound::{BoundPopulationPrior, VectorOrder};
pub use conversion::{CovarianceUnitConversion, ParameterMapping, PriorConversionRecord};
pub use document::{
    HistoricalSe, HistoricalSeReading, InverseWishartInput, NormalDispersion,
    PopulationPriorDocument, PopulationPriorFactor, PriorInterval, PriorMeasure, PriorSupport,
    ScalarFamily, StudentTDispersion, POPULATION_PRIOR_SCHEMA,
};
pub use inverse_wishart::InverseWishartSummaries;
pub use record::{
    PopulationPriorCheck, PopulationPriorComponents, PopulationPriorFactorCheck,
    PopulationPriorFactorDetails, PopulationPriorFactorValue, PopulationPriorRecord,
    POPULATION_PRIOR_CHECK_SCHEMA,
};
pub(crate) use resolve::ResolvedPopulationPrior;

use mantra_types::{MantraError, Result};

/// What a prior-informed fit's metric description says of the prior's part in it.
pub(crate) const METRIC_NOTE: &str = "; plus the population prior's positive semidefinite \
    curvature (a Gaussian factor's precision pulled back by the chart, a scalar factor's \
    Gauss-Newton term, an inverse-Wishart's affine-invariant metric; docs/population-priors.md \
    section 10)";

/// The fitter entry points that read a population prior. A fitter is added when its value,
/// gradient, Hessian and metric all include the prior; every other refuses a prior by name.
pub(crate) const READERS: &[&str] = &[
    // Line searches through the shared run context (value, acceptance, gradient).
    "fit_euclidean",
    "euclidean_steepest_descent_product_manifold",
    "fit_bfgs",
    "damped_bfgs_product_manifold",
    "fit_lbfgs",
    "damped_lbfgs_product_manifold",
    // Metric line searches: the prior's metric joins each block the metric keeps.
    "fit_natural_gradient",
    "damped_natural_gradient_product_manifold",
    "fit_fisher",
    "damped_natural_gradient_product_manifold_fisher",
    "fit_rbfgs",
    // The trust region over the run context: value, gradient, exact (or matrix-free) Hessian,
    // metric; every marginal approximation; the saddle audit's curvature.
    "fit_rtr",
    "run_trust_region",
];

/// Refuses a population prior on an entry point that does not read one.
pub(crate) fn require_read_by(config: &crate::FitConfig, entry_point: &str) -> Result<()> {
    if config.population_prior.is_some() && !READERS.contains(&entry_point) {
        return Err(MantraError::Validation(format!(
            "{entry_point} does not read a population prior (FitConfig::population_prior; issue \
             #202): its objective, gradient and metric would ignore it"
        )));
    }
    Ok(())
}

/// `-log pi` of `document` at `plan`'s own parameter values: the value a fit of `plan` under
/// this prior adds to the likelihood (issue #202). The document is resolved against `plan`.
pub fn population_prior_value(
    document: &PopulationPriorDocument,
    plan: &mantra_model::ExecutableModelPlan,
) -> Result<f64> {
    std::sync::Arc::new(ResolvedPopulationPrior::resolve(document, plan)?).value_at_plan(plan)
}

/// What `document` means against `plan` (`mantra prior check`): resolved, every refusal applied,
/// with each factor's effective numbers and value at the plan's own point.
pub fn check_population_prior(
    document: &PopulationPriorDocument,
    plan: &mantra_model::ExecutableModelPlan,
) -> Result<PopulationPriorCheck> {
    std::sync::Arc::new(ResolvedPopulationPrior::resolve(document, plan)?).check(plan)
}
