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
    /// Categorical covariates under the general location model (issue #302): each level has a
    /// cell probability and shifts the means of the joint block.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub categorical: Vec<FremCategoricalRequest>,
    /// Interactions of the categorical covariates' shifts: each a set of two or more of them,
    /// whose combinations of non-reference levels shift the targets every member shifts, beyond
    /// the sum of the main effects. Omitted, the shifts are additive.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interactions: Vec<Vec<String>>,
    /// The fewest subjects with every category observed that each cell of the categorical
    /// covariates must have; a sparser cell is refused, never pooled.
    #[serde(
        default = "default_minimum_cell_subjects",
        skip_serializing_if = "is_default_minimum_cell_subjects"
    )]
    pub minimum_cell_subjects: usize,
}

/// The default of [`FremConstructionRequest::minimum_cell_subjects`].
pub const DEFAULT_MINIMUM_CELL_SUBJECTS: usize = 5;

fn default_minimum_cell_subjects() -> usize {
    DEFAULT_MINIMUM_CELL_SUBJECTS
}

fn is_default_minimum_cell_subjects(value: &usize) -> bool {
    *value == DEFAULT_MINIMUM_CELL_SUBJECTS
}

/// One categorical covariate (issue #302).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FremCategoricalRequest {
    /// The event document's time-invariant categorical covariate; its levels are the
    /// declaration's.
    pub covariate: String,
    /// The level every shift is measured from. Declared, never chosen from the data.
    pub reference: String,
    /// What each level shifts: response effects and continuous covariates (by covariate or
    /// coordinate id). Omitted, the response targets and every continuous covariate. The general
    /// location model only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shifts: Option<Vec<String>>,
    /// `general_location` (the default) or, for an ordinal covariate whose declared levels are in
    /// their order, `threshold`.
    #[serde(
        default,
        skip_serializing_if = "FremCategoricalRequestModel::is_default"
    )]
    pub model: FremCategoricalRequestModel,
}

/// How a requested categorical covariate enters the joint block (issue #302).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FremCategoricalRequestModel {
    #[default]
    GeneralLocation,
    Threshold,
}

impl FremCategoricalRequestModel {
    fn is_default(&self) -> bool {
        *self == Self::GeneralLocation
    }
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
        if self.covariates.is_empty() && self.categorical.is_empty() {
            return Err(MantraError::Validation(
                "a FREM construction request names at least one covariate".into(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for covariate in self
            .covariates
            .iter()
            .map(|c| &c.covariate)
            .chain(self.categorical.iter().map(|c| &c.covariate))
        {
            if !seen.insert(covariate) {
                return Err(MantraError::Validation(format!(
                    "a FREM construction request names covariate {covariate} twice"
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
