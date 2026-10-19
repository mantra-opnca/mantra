//! The closed, typed operation vocabulary. An operation transforms a complete model package
//! into a complete package; `json_patch` takes any RFC 6902 patch and is recorded under its own
//! name: an edit MANTRA applied, not a scientific operation it understood.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A parameter an operation adds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NewParameter {
    pub id: String,
    pub value: f64,
    /// The unit symbol (`L/h`, `1` for a dimensionless coefficient); the grammar requires one.
    pub unit: String,
    /// The parameter's domain (`positive`, `real`, `nonnegative`, ...).
    pub domain: String,
}

/// How a covariate scales an individual parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CovariateForm {
    /// `(covariate / reference) ^ coefficient`.
    Power,
    /// `1 + coefficient * (covariate - reference)`.
    Linear,
    /// `exp(coefficient * (covariate - reference))`.
    Exponential,
}

/// One transformation of a model package.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TransformOperation {
    /// Sets a population parameter's declared value.
    SetInitial { parameter: String, value: f64 },
    /// Sets a covariance cell, both triangles, of the block holding both effects.
    SetCovariance {
        row: String,
        column: String,
        value: f64,
    },
    /// Adds a peripheral compartment. A `one_compartment_linear` becomes the
    /// `mammillary_linear` with one peripheral that has the same central disposition and dose
    /// handling; a `mammillary_linear` gains one more peripheral. Each new parameter is read
    /// through an individual parameter `<id>_i` with no random effect.
    AddPeripheral {
        clearance: NewParameter,
        volume: NewParameter,
    },
    /// Replaces an endpoint's residual error with one of the five built-in normal kinds,
    /// adding the residual parameters it names that do not exist; a residual parameter no
    /// likelihood reads afterwards is removed.
    SetResidualError {
        endpoint: String,
        /// The likelihood declaration, `{"kind": "proportional_normal", "sigma_prop": ...}`.
        likelihood: Value,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        new_parameters: Vec<NewParameter>,
    },
    /// Multiplies an individual parameter by a covariate effect with a new coefficient.
    AddCovariateEffect {
        individual_parameter: String,
        covariate: String,
        form: CovariateForm,
        reference: f64,
        coefficient: NewParameter,
    },
    /// Any RFC 6902 patch of the package document, recorded as such.
    JsonPatch { patch: Vec<Value> },
}

impl TransformOperation {
    pub fn word(&self) -> &'static str {
        match self {
            Self::SetInitial { .. } => "set_initial",
            Self::SetCovariance { .. } => "set_covariance",
            Self::AddPeripheral { .. } => "add_peripheral",
            Self::SetResidualError { .. } => "set_residual_error",
            Self::AddCovariateEffect { .. } => "add_covariate_effect",
            Self::JsonPatch { .. } => "json_patch",
        }
    }
}
