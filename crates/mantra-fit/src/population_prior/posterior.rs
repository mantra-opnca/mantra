//! The local Gaussian approximation of the posterior at a prior-informed fit's mode (issue #202,
//! `docs/population-priors.md` section 12): the inverse of the likelihood's metric plus the
//! population prior's exact Hessian, in the chart, with its own spectrum and ridge under the
//! #106 rules and its delta-method natural pushforward. It is reported beside the likelihood-only
//! covariance, never in its place, and no draw is taken from it.

use super::bound::{BoundPopulationPrior, VectorOrder};
use super::record::PopulationPriorRecord;
use super::resolve::ResolvedPopulationPrior;
use crate::chart_units::ChartUnit;
use crate::uncertainty::{covariance_summary, delta_covariance, inverse_metric, MatrixSummary};
use crate::{CoordinateLayout, MetricRegularizationPolicy, MetricSpectrum};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// What the likelihood-only block of a prior-informed report is (issue #202): the existing
/// provider's covariance, evaluated at the posterior mode, where the likelihood is not
/// stationary. It does not qualify the report.
pub const LIKELIHOOD_METRIC_AT_POPULATION_PRIOR_MODE: &str =
    "likelihood_metric_at_population_prior_mode";

const DESCRIPTION: &str = "local Gaussian approximation of the posterior at its mode: the inverse \
    of the likelihood metric plus the population prior's exact Hessian, in the fit chart; not \
    expected likelihood information, and no draw is taken from it";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorLocalReport {
    pub description: String,
    /// The SHA-256 of the prior it adds, which the fit recorded.
    pub population_prior_digest: String,
    /// What the report's other covariance is under a prior.
    pub likelihood_block: String,
    /// The spectrum of the posterior curvature before any ridge, and the ridge it took.
    pub metric_spectrum: MetricSpectrum,
    pub effective_relative_ridge: f64,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
}

impl PosteriorLocalReport {
    /// Whether it factors with full rank and took no ridge.
    pub fn qualified(&self) -> bool {
        self.metric_spectrum.outcome == crate::MetricOutcome::PositiveDefinite
    }
}

/// What a report hands [`posterior_local`].
pub(crate) struct PosteriorInputs<'a> {
    pub(crate) record: &'a PopulationPriorRecord,
    pub(crate) plan: &'a ExecutableModelPlan,
    /// The layout and order the report's coordinates are in.
    pub(crate) layout: &'a CoordinateLayout,
    pub(crate) order: VectorOrder,
    /// The likelihood metric at the fitted point, before any ridge, with its chart units.
    pub(crate) likelihood: &'a [Vec<f64>],
    pub(crate) units: &'a [ChartUnit],
    pub(crate) coordinates: &'a [f64],
    pub(crate) coordinate_names: Vec<String>,
    pub(crate) natural_names: Vec<String>,
    pub(crate) natural_jacobian: &'a [Vec<f64>],
    pub(crate) regularization: &'a MetricRegularizationPolicy,
    /// Parameters the report holds that the fit estimated (issue #103: a network's weights under
    /// `network_weights: conditional`): the prior is read conditional on them.
    pub(crate) conditional_held: &'a [String],
}

/// The posterior's local covariance at a prior-informed fit's point. The prior is resolved
/// again from the fit's own record, against the fitted plan, and refused if its digest moved.
pub(crate) fn posterior_local(inputs: PosteriorInputs<'_>) -> Result<PosteriorLocalReport> {
    let (declaration, expected) = if inputs.conditional_held.is_empty() {
        (
            inputs.record.declaration.clone(),
            inputs.record.digest.clone(),
        )
    } else {
        let recorded = inputs.record.declaration.digest()?;
        if recorded != inputs.record.digest {
            return Err(MantraError::Validation(format!(
                "the fit's population prior record names sha256 {} but its declaration hashes to \
                 {recorded}",
                inputs.record.digest
            )));
        }
        let conditional = inputs
            .record
            .declaration
            .conditional_on(inputs.conditional_held)?;
        let digest = conditional.digest()?;
        (conditional, digest)
    };
    let mut values = inputs.likelihood.to_vec();
    // Conditional on held parameters, a prior whose every factor is over them is a constant: the
    // posterior's local approximation is the likelihood's.
    if !declaration.factors.is_empty() {
        let resolved = ResolvedPopulationPrior::resolve(&declaration, inputs.plan)?;
        if resolved.digest != expected {
            return Err(MantraError::Validation(format!(
                "the fit's population prior record names sha256 {expected} but its declaration \
                 hashes to {}",
                resolved.digest
            )));
        }
        let bound = BoundPopulationPrior::bind(Arc::new(resolved), inputs.layout, inputs.order)?;
        bound.add_hessian(inputs.coordinates, &mut values)?;
    }
    let regularized = crate::metric_spectrum::regularize(
        "posterior_local (likelihood metric + population prior Hessian)",
        inputs.coordinate_names.clone(),
        values,
        inputs.units,
        None,
        inputs.regularization.initial_relative_ridge,
        inputs.regularization.multiplier,
        inputs.regularization.maximum_attempts,
    )?;
    let coordinate = inverse_metric(&regularized.metric)?;
    let natural = delta_covariance(inputs.natural_jacobian, &coordinate);
    Ok(PosteriorLocalReport {
        description: DESCRIPTION.into(),
        population_prior_digest: inputs.record.digest.clone(),
        likelihood_block: LIKELIHOOD_METRIC_AT_POPULATION_PRIOR_MODE.into(),
        metric_spectrum: regularized.spectrum,
        effective_relative_ridge: regularized.ridge,
        coordinate_matrix_summary: covariance_summary(
            inputs.coordinate_names,
            "inverse of the likelihood metric plus the population prior's exact Hessian, in the \
             declared coordinate chart",
            coordinate,
        ),
        natural_matrix_summary: covariance_summary(
            inputs.natural_names,
            "first-order Jacobian delta-method pushforward of the posterior's local covariance",
            natural,
        ),
    })
}

/// Refuses what a prior-informed fit's uncertainty does not offer: draws and the dOFV check,
/// whose calibration is the likelihood ratio's (issue #202). It reads only whether the fit is under
/// a prior, so a caller can apply it before the fit (issue #323).
pub(crate) fn refuse_frequentist_calibration(
    under_prior: bool,
    draws: bool,
    d_ofv: bool,
    reader: &str,
) -> Result<()> {
    if under_prior && (draws || d_ofv) {
        return Err(MantraError::Validation(format!(
            "{reader}: the fit is a maximum a posteriori fit under a population prior; parameter \
             draws and the dOFV check are calibrated for a likelihood and are not offered for it \
             (issue #202; its local posterior is the report's posterior_local)"
        )));
    }
    Ok(())
}
