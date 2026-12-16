//! `mantra.model-review/v1alpha1` (issue #336), a read-only legacy shape (issue #407): the wire
//! types as they were, kept so a v1alpha1 review still validates against its retained schema
//! (`schemas/model-review-v1alpha1.schema.json`). A review is derived from its model and never
//! migrated: regenerate it with `mantra model review`, which writes v1alpha2.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::status::DraftStatus;

pub const MODEL_REVIEW_SCHEMA: &str = "mantra.model-review/v1alpha1";

/// A section the compiled plan supplies, or why it is absent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum FromPlan<T> {
    Available {
        value: T,
    },
    /// The model does not compile, so the plan-derived section cannot be read.
    Unavailable {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterReview {
    pub id: String,
    pub value: f64,
    pub unit: String,
    pub domain: Value,
    pub role: String,
    /// The individual parameters and endpoints that read it.
    pub read_by: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IndividualReview {
    pub id: String,
    pub unit: String,
    /// The expression as text.
    pub expression: String,
    pub parameters: Vec<String>,
    pub random_effects: Vec<String>,
    pub covariates: Vec<String>,
    /// How the random effect enters, where the expression is exactly one of the named forms
    /// over one parameter and at most one effect (`none`, `exponential`, `additive`,
    /// `proportional`); `other` for every other expression. Read from the expression's
    /// structure, never from an id.
    pub mapping: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EffectReview {
    pub id: String,
    /// The number the package stores: a variance.
    pub variance: Option<f64>,
    /// Its square root, for reading against an intended standard deviation.
    pub sd: Option<f64>,
    /// The individual parameters that read the effect.
    pub read_by: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CorrelationReview {
    pub row: String,
    pub column: String,
    /// The number the package stores: a covariance.
    pub covariance: f64,
    pub correlation: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BlockReview {
    pub id: String,
    /// `subject` unless the block declares another level.
    pub level: Value,
    /// `covariance` or `covariance_cholesky`: which the package declares the block by.
    pub declared_by: String,
    pub effects: Vec<EffectReview>,
    /// Every nonzero off-diagonal cell, once.
    pub correlations: Vec<CorrelationReview>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structure: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SlotReview {
    /// The path of the slot within the component.
    pub slot: String,
    pub individual: String,
    /// The individual parameter's expression, where it is declared.
    pub expression: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RouteReview {
    pub route: String,
    /// Where a dose of this route lands.
    pub lands_in: Vec<String>,
    /// What the compiled route table says of it (the dose shapes it accepts).
    pub details: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoseQuantityReview {
    pub quantity: String,
    /// `model_supplied`, `dose_record`, `depot_release` or `lag_spread`.
    pub source: String,
    pub equation: Option<String>,
    pub routes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RoutesReview {
    pub routes: Vec<RouteReview>,
    pub dose_quantities: Vec<DoseQuantityReview>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComponentReview {
    pub id: String,
    pub kind: String,
    /// Every slot that names an individual parameter.
    pub slots: Vec<SlotReview>,
    /// The words the component sets (`administration`, a dosing `mode`).
    pub settings: BTreeMap<String, String>,
    pub routes: FromPlan<RoutesReview>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResidualReview {
    pub field: String,
    pub parameter: String,
    pub value: Option<f64>,
    pub unit: Option<String>,
    /// The scale the likelihood kind reads the parameter on (`sd`, ...), where the kind fixes it.
    pub scale: Option<String>,
    pub unit_role: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointReview {
    pub id: String,
    pub component: String,
    pub prediction: Value,
    pub unit: Option<String>,
    pub likelihood: String,
    /// What the kind computes, where `explain` holds its definition.
    pub definition: Option<String>,
    pub residual_parameters: Vec<ResidualReview>,
}

/// Whether anything has shown a covariate to be bound.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum Binding {
    /// No events were given: the model reads the covariate, and nothing here says what
    /// supplies it. Never assumed bound, never carried forward.
    RequiresBinding,
    /// The events given declare it.
    Declared { detail: String },
    /// The events given do not supply it as the model reads it.
    Refused { reason: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateReview {
    pub id: String,
    /// The individual parameters, derivatives and likelihoods that read it.
    pub read_by: Vec<String>,
    pub binding: Binding,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelReview {
    pub schema_version: String,
    pub notice: String,
    pub scientific_model: String,
    pub semantic_hash: Option<String>,
    pub status: DraftStatus,
    pub parameters: Vec<ParameterReview>,
    pub individual_parameters: Vec<IndividualReview>,
    pub random_effects: Vec<BlockReview>,
    pub components: Vec<ComponentReview>,
    pub endpoints: Vec<EndpointReview>,
    pub covariates: Vec<CovariateReview>,
    /// The optional sections the model declares beyond those reviewed above, by name: read them
    /// with `mantra model show`.
    pub other_declarations: Vec<String>,
    pub compilation_notices: Vec<String>,
    /// What a front end adds from outside the package: the events it was given, the unit
    /// boundary, a representative evaluation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}
