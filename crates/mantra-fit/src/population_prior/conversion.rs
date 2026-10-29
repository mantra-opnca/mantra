//! The provenance of a prior made from an earlier fit by `mantra prior from-fit`
//! (`docs/population-priors.md` section 9). The conversion itself is `mantra-project`'s; this is
//! the record it writes into the document, so a fit reading the document carries it.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorConversionRecord {
    /// The source run bundle's manifest SHA-256, when converted from a bundle directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_manifest_sha256: Option<String>,
    /// The source project attempt, when converted from a project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_attempt: Option<String>,
    /// SHA-256 of the source fit's `estimates.json`.
    pub estimates_sha256: String,
    /// SHA-256 of the source's `parameter-uncertainty.json`.
    pub uncertainty_sha256: String,
    /// SHA-256 of the source's events file; a fit whose events hash equals it is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_events_sha256: Option<String>,
    pub source_model_hash: String,
    pub source_engine_version: String,
    pub source_converged: bool,
    pub uncertainty_qualified: bool,
    /// `--allow-unqualified`: an unqualified or ridged source accepted by the caller.
    pub allow_unqualified: bool,
    pub metric_operator: String,
    pub metric_outcome: String,
    pub effective_relative_ridge: f64,
    pub mapping: Vec<ParameterMapping>,
    /// `chart` (`gaussian_in_declared_chart`) or `natural` (`natural_delta_method`, lossy).
    pub transport: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision_multiplier: Option<f64>,
    /// The caller's declaration: `none`, `disjoint_subjects` or `unknown`.
    pub data_overlap: String,
    /// The source was prior-informed and its local posterior was declared the new prior.
    pub source_posterior_as_prior: bool,
    /// Digests of the priors already contained in this one; a fit may not declare them again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ancestral_prior_digests: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariance_units: Vec<CovarianceUnitConversion>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterMapping {
    pub source: String,
    pub target: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovarianceUnitConversion {
    pub source_effects: Vec<String>,
    pub target_effects: Vec<String>,
    /// How the source estimate is read: `nwpri` or `mode`.
    pub center_as: String,
    /// The caller's degrees of freedom.
    pub df: f64,
    /// Karlsson's `2 (omega / SE)^2` per diagonal, for reference only; never applied.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub karlsson_reference_df: Vec<f64>,
}
