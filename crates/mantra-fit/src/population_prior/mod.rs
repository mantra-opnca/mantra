//! Population priors and maximum a posteriori fitting (issue #202, `docs/population-priors.md`).
//!
//! A [`PopulationPriorDocument`] is an analysis request. [`ResolvedPopulationPrior`] resolves it
//! against a compiled plan once per fit; [`BoundPopulationPrior`] binds that to one fitter's
//! coordinate vector, in chart or theta order. Every fitter adds the bound prior's value,
//! gradient, Hessian and metric outside its likelihood routines, so no likelihood cache ever holds
//! a prior-inclusive number.

pub(crate) mod bound;
pub mod conversion;
pub(crate) mod dirichlet;
pub mod document;
pub(crate) mod families;
pub mod inverse_wishart;
pub(crate) mod linear;
pub(crate) mod ordered_normal;
pub mod policy;
pub mod posterior;
pub mod predictive;
pub mod record;
pub(crate) mod resolve;
pub(crate) mod roughness;
pub(crate) mod sampling;
pub mod shrinkage;
#[cfg(test)]
mod tests;

pub(crate) use bound::{BoundPopulationPrior, VectorOrder};
pub use conversion::{
    prior_from_fit, ConversionSource, CovarianceCenter, CovarianceUnitConversion,
    CovarianceUnitRequest, DataOverlap, ParameterMapping, PriorConversionRecord,
    PriorConversionRequest, PriorTransport,
};
pub use document::{
    HistoricalSe, HistoricalSeReading, InverseWishartInput, NormalDispersion,
    PopulationPriorDocument, PopulationPriorFactor, PriorInterval, PriorMeasure, PriorSupport,
    RoughnessLine, ScalarFamily, StudentTDispersion, POPULATION_PRIOR_SCHEMA,
};
pub use inverse_wishart::InverseWishartSummaries;
pub use policy::{
    apply_prior_policy, structural_redundancies, PriorPolicyOutcome, PriorPolicyRecord,
    PriorPolicyRequest, PriorPolicyStep, StructuralRedundancy, PRIOR_POLICY_SCHEMA,
};
pub use posterior::{
    information_share, population_prior_theta_hessian, InformationShare, PosteriorLocalReport,
    PriorThetaHessian, ShareDirection, SubjectEquivalent,
    LIKELIHOOD_METRIC_AT_POPULATION_PRIOR_MODE,
};
pub use predictive::{
    population_prior_draw, prior_predictive, PriorPredictiveReport, PRIOR_PREDICTIVE_REPORT_SCHEMA,
};
pub use record::{
    PopulationPriorAlone, PopulationPriorCheck, PopulationPriorComponents,
    PopulationPriorFactorCheck, PopulationPriorFactorDetails, PopulationPriorFactorValue,
    PopulationPriorRecord, POPULATION_PRIOR_CHECK_SCHEMA,
};
pub(crate) use resolve::ResolvedPopulationPrior;
pub use shrinkage::{
    CoefficientGroup, HorseshoeSlab, LassoRate, ScaleDistribution, ShrinkageFamily, ShrinkagePrior,
};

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
    // The joint step: merit, theta gradient, stop gradient and the arrow system's theta hub.
    "fit_joint_simultaneous_experimental",
    // Population searches rank candidates by the likelihood plus the prior; a polish is a fit
    // that reads the same prior.
    "fit_gage",
    "fit_cma_es",
    "fit_multistart",
    // The occasion fitter: value, gradient, conditional-term Hessian and metric over
    // `[fixed; Omega; Pi; Rho; residual]`.
    "fit_trust_region_occasion",
    // The group fitters' identity-metric trust region: value, gradient and conditional-term
    // Hessian.
    "fit_trust_region_group",
    "fit_trust_region_group_occasion",
    "fit_trust_region_group_chain",
    // The first-order Gaussian laws: score and Fisher gain the prior's gradient and metric.
    "fit_first_order_gaussian",
    // The iterative two-stage stage: a MAP-EM, the conjugate M-step and the surrogate with the
    // prior, acceptance on LaplaceContinuous plus the prior.
    "fit_iterative_two_stage",
    // The SAEM reference stage: the same MAP M-step on the averaged statistics.
    "fit_saem",
    // The importance-sampling evaluation: the prior's value at the point evaluated, added to the
    // estimate (issue #304); it moves nothing, so it has no gradient or metric to add.
    "evaluate_importance_sampling",
    // Importance-sampling EM (issue #304): the same MAP M-step on the weighted draws, the prior's
    // change in the ascent rule, and the final evaluation's added term.
    "fit_importance_em",
    // The variational stage (issue #55): the prior's value and gradient added once to the bound.
    "fit_variational",
    // The posterior samplers (issue #304): the prior as a density on the chart, each
    // natural-measure factor with its Jacobian (`sampling.rs`); required, never a MAP term.
    "fit_posterior_sampling",
];

/// The name of the objective a fit minimizes under a population prior: `map(<objective>)`, the
/// likelihood's own name inside (issue #202). The one place it is spelled (issue #339).
pub fn map_objective_name(objective: &str) -> String {
    format!("map({objective})")
}

/// The one entry point that reads a factor with sampled hyperparameters of its own (issue #379).
pub(crate) const HIERARCHICAL_READER: &str = "fit_posterior_sampling";

/// Refuses, by name, a prior with a hierarchical factor (a regularized horseshoe, a Bayesian group
/// LASSO) for a reader that reports a point: such a factor is a density of the coefficients and
/// their scales together, its density in the coefficients alone is unbounded at zero (the
/// horseshoe) or is another, penalized objective (the group LASSO), and neither is a maximum a
/// posteriori term.
pub fn refuse_hierarchical(document: &PopulationPriorDocument, reader: &str) -> Result<()> {
    if let Some((index, kind)) = document.hierarchical_factor() {
        return Err(MantraError::Unsupported(format!(
            "{reader}: population prior factor {index} is a {kind}, a density of its coefficients \
             and their sampled scales that has no mode to report (issue #379); it is read by a \
             posterior sampler (`--optimizer nuts` or `metropolis-gibbs`). The penalized estimate \
             is `--optimizer group-lasso`"
        )));
    }
    Ok(())
}

/// Refuses `document` where it was converted from a fit of the very events file whose SHA-256 is
/// `events_sha256` (`docs/population-priors.md` section 9): the data would be counted twice, once
/// through the prior. Hashes detect identical files only, never a partially overlapping cohort.
/// The one check every reader of a prior beside observed events runs (`mantra fit`, `mantra
/// discriminate apply`).
pub fn refuse_reused_events(document: &PopulationPriorDocument, events_sha256: &str) -> Result<()> {
    if let Some(source) = document
        .provenance
        .as_ref()
        .and_then(|p| p.source_events_sha256.as_deref())
    {
        if source == events_sha256 {
            return Err(MantraError::Validation(format!(
                "the population prior was made from a fit of these same events (sha256 \
                 {source}): the data would be counted twice, once through the prior (issue #202)"
            )));
        }
    }
    Ok(())
}

/// Refuses a population prior on an entry point that does not read one.
pub(crate) fn require_read_by(config: &crate::FitConfig, entry_point: &str) -> Result<()> {
    if config.population_prior.is_some() && !READERS.contains(&entry_point) {
        return Err(MantraError::Validation(format!(
            "{entry_point} does not read a population prior (FitConfig::population_prior; issue \
             #202): its objective, gradient and metric would ignore it"
        )));
    }
    if let Some(document) = &config.population_prior {
        if entry_point != HIERARCHICAL_READER {
            refuse_hierarchical(document, entry_point)?;
        }
    }
    Ok(())
}

/// `-log pi` of `document` at `plan`'s own parameter values: the value a fit of `plan` under
/// this prior adds to the likelihood (issue #202). The document is resolved against `plan`.
pub fn population_prior_value(
    document: &PopulationPriorDocument,
    plan: &mantra_model::ExecutableModelPlan,
) -> Result<f64> {
    refuse_hierarchical(document, "a population prior's value at a point")?;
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

/// The fit's prior resolved against `plan` and bound to vectors of `layout` in `order`; `None`
/// without a prior.
pub(crate) fn bound_for(
    config: &crate::FitConfig,
    plan: &mantra_model::ExecutableModelPlan,
    layout: &crate::CoordinateLayout,
    order: VectorOrder,
) -> Result<Option<BoundPopulationPrior>> {
    let Some(document) = &config.population_prior else {
        return Ok(None);
    };
    refuse_hierarchical(document, "a fit that reports a point")?;
    let resolved = std::sync::Arc::new(ResolvedPopulationPrior::resolve(document, plan)?);
    Ok(Some(BoundPopulationPrior::bind(resolved, layout, order)?))
}

/// The prior's value, gradient and exact Hessian at `plan`'s own point over the chart coordinates
/// its factors read (labels in factor order): what an evidence study checks against independent
/// densities and finite differences.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PopulationPriorTermAtPlan {
    pub labels: Vec<String>,
    pub coordinates: Vec<f64>,
    pub value: f64,
    pub factor_values: Vec<f64>,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

pub fn population_prior_term_at_plan(
    document: &PopulationPriorDocument,
    plan: &mantra_model::ExecutableModelPlan,
) -> Result<PopulationPriorTermAtPlan> {
    refuse_hierarchical(document, "a population prior's term at a point")?;
    let resolved = std::sync::Arc::new(ResolvedPopulationPrior::resolve(document, plan)?);
    let point = crate::read_coordinates(plan)?;
    let bound = BoundPopulationPrior::bind(
        std::sync::Arc::clone(&resolved),
        point.layout(),
        VectorOrder::Chart,
    )?;
    let x = point.to_vec();
    let term = bound.term(&x)?;
    let order: Vec<usize> = (0..resolved.factors.len())
        .flat_map(|f| bound.factor_indices(f).to_vec())
        .collect();
    Ok(PopulationPriorTermAtPlan {
        labels: resolved
            .coordinate_labels
            .iter()
            .flatten()
            .cloned()
            .collect(),
        coordinates: order.iter().map(|&i| x[i]).collect(),
        value: term.value,
        factor_values: bound.factor_values(&x)?,
        gradient: order.iter().map(|&i| term.gradient[i]).collect(),
        hessian: order
            .iter()
            .map(|&i| order.iter().map(|&j| term.hessian[i][j]).collect())
            .collect(),
    })
}
