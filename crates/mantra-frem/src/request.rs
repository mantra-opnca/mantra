//! The FREM construction request (`mantra.frem-construction-request/v1alpha1`).

use mantra_model::frem::FremTransform;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const FREM_CONSTRUCTION_REQUEST_SCHEMA: &str = "mantra.frem-construction-request/v1alpha1";

/// What to model jointly with a base model's random effects. Every transform and reference is
/// declared; nothing is read off the data silently (the record says what the data held).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremConstructionRequest {
    pub schema_version: String,
    pub covariates: Vec<FremCovariateRequest>,
    /// The response effects the covariates are associated with. Omitted, every response effect.
    /// A set that cuts a group of correlated response effects is refused: the joint block's
    /// structural zeros are whole groups (`docs/frem.md`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub targets: Option<Vec<String>>,
    /// Holds the base model's response block where it is: the fit estimates the covariate block
    /// with the response effects' marginal covariance fixed (the PsN FREM's intermediate model).
    #[serde(default)]
    pub hold_response_covariance: bool,
    /// Holds each covariate's mean at its initial value, the sample mean of its coordinate.
    #[serde(default)]
    pub hold_means: bool,
}

/// One modelled covariate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCovariateRequest {
    /// The event document's time-invariant numeric covariate.
    pub covariate: String,
    /// The fixed transform and its reference, `z = c - reference` or `z = ln(c / reference)`.
    pub transform: FremTransform,
    /// The unit `c` and the reference are read in; omitted, the unit the events record it in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// The random-effect id of its coordinate; omitted, `Z_<covariate>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect: Option<String>,
    /// The id of its mean parameter; omitted, `MU_<covariate>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<String>,
}

impl FremConstructionRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != FREM_CONSTRUCTION_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "a FREM construction request is {FREM_CONSTRUCTION_REQUEST_SCHEMA}, not {}",
                self.schema_version
            )));
        }
        if self.covariates.is_empty() {
            return Err(MantraError::Validation(
                "a FREM construction request names at least one covariate".into(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for covariate in &self.covariates {
            if !seen.insert(&covariate.covariate) {
                return Err(MantraError::Validation(format!(
                    "a FREM construction request names covariate {} twice",
                    covariate.covariate
                )));
            }
        }
        if self.targets.as_ref().is_some_and(Vec::is_empty) {
            return Err(MantraError::Validation(
                "a FREM construction request's targets, where given, name at least one effect"
                    .into(),
            ));
        }
        Ok(())
    }
}

impl FremCovariateRequest {
    pub fn effect_id(&self) -> String {
        self.effect
            .clone()
            .unwrap_or_else(|| format!("Z_{}", self.covariate))
    }

    pub fn mean_id(&self) -> String {
        self.mean
            .clone()
            .unwrap_or_else(|| format!("MU_{}", self.covariate))
    }
}
