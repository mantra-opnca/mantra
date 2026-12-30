//! `mantra.geometric-residual-request/v1alpha1`: the endpoint, the geometry, the effects the
//! curves are drawn at, and the fit, if one is asked for. Nothing has a default that changes what
//! is measured.

use mantra_model::geometric_distance::{GeometricInterval, GeometricScale};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const GEOMETRIC_RESIDUAL_REQUEST_SCHEMA: &str = "mantra.geometric-residual-request/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometricResidualRequest {
    pub schema_version: String,
    /// The continuous endpoint whose records are measured against its predicted curve.
    pub endpoint: SemanticId,
    pub geometry: Geometry,
    pub random_effects: RandomEffects,
    /// Fits the curve by the sum of squared distances before anything is reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_distance_fit: Option<MinimumDistanceFit>,
}

/// What one unit of distance is, and the part of the curve a nearest point is sought on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Geometry {
    /// The scales, interval and dispersion the endpoint's own `geometric_distance` declares.
    Model,
    /// Declared here, for an endpoint with any continuous likelihood.
    Declared {
        time_scale: GeometricScale,
        /// In the endpoint's unit.
        response_scale: GeometricScale,
        interval: GeometricInterval,
        /// The `s` of the normalized law, for the density, the moments and the probability
        /// transform of each record. Absent, only distances are reported.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dispersion: Option<f64>,
    },
}

/// The random effects each subject's curve is drawn at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RandomEffects {
    /// Every random effect at zero: the curve at the population parameters and the subject's own
    /// covariates and doses.
    Zero,
    /// Each subject's conditional mode under the model's own likelihood.
    ConditionalMode,
}

/// The minimum-distance fit of the structural parameters: one deterministic curve per subject, at
/// random effects of zero.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MinimumDistanceFit {
    /// The structural parameters estimated; every other parameter keeps the package's value.
    pub estimate: Vec<SemanticId>,
    pub max_iterations: usize,
    /// Converged where the gradient norm under the loss's own Gauss-Newton metric is below it.
    pub gradient_tolerance: f64,
}

impl GeometricResidualRequest {
    pub fn validate(&self) -> Result<()> {
        let refuse = |why: String| Err(MantraError::Validation(why));
        if self.schema_version != GEOMETRIC_RESIDUAL_REQUEST_SCHEMA {
            return refuse(format!(
                "expected schema_version {GEOMETRIC_RESIDUAL_REQUEST_SCHEMA}, found {}",
                self.schema_version
            ));
        }
        if let Geometry::Declared {
            time_scale,
            response_scale,
            interval,
            dispersion,
        } = &self.geometry
        {
            mantra_model::geometric_distance::compile(time_scale, response_scale, interval)?;
            if let Some(s) = dispersion.filter(|s| !(*s > 0.0 && s.is_finite())) {
                return refuse(format!("geometry: the dispersion {s} is not positive"));
            }
        }
        let Some(fit) = &self.minimum_distance_fit else {
            return Ok(());
        };
        if self.random_effects != RandomEffects::Zero {
            return refuse(
                "minimum_distance_fit: the loss is over deterministic curves, with random_effects \
                 = zero; a sum of squared distances has no scale a random effect's prior could be \
                 weighed against"
                    .into(),
            );
        }
        if fit.estimate.is_empty() {
            return refuse("minimum_distance_fit: no parameter to estimate".into());
        }
        if let Some(repeat) = (1..fit.estimate.len())
            .find(|&i| fit.estimate[..i].contains(&fit.estimate[i]))
            .map(|i| &fit.estimate[i])
        {
            return refuse(format!(
                "minimum_distance_fit: {} is listed twice",
                repeat.0
            ));
        }
        if !(fit.gradient_tolerance > 0.0 && fit.gradient_tolerance.is_finite()) {
            return refuse(format!(
                "minimum_distance_fit: the gradient tolerance {} is not positive",
                fit.gradient_tolerance
            ));
        }
        Ok(())
    }
}
