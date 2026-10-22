//! The closed, typed operation vocabulary. An operation transforms a complete model package
//! into a complete package; `json_patch` takes any RFC 6902 patch and is recorded under its own
//! name: an edit MANTRA applied, not a scientific operation it understood.

use mantra_model::{
    DoseValueSource, Endpoint, Expression, OccasionRule, ParameterDomain, ParameterRole,
    StructuralComponent,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use crate::rename::IdClass;

/// A slot of `dose_values`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DoseSlot {
    Amount,
    Rate,
    Duration,
    Lag,
    Bioavailability,
}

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
    /// Declares a population parameter; `id` must be new in every class (issue #59).
    AddParameter {
        id: String,
        value: f64,
        /// The unit symbol (`L/h`, `1` for a dimensionless coefficient).
        unit: String,
        domain: ParameterDomain,
        role: ParameterRole,
    },
    /// Changes a population parameter's value, unit or domain; at least one is given.
    SetParameter {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        domain: Option<ParameterDomain>,
    },
    /// Removes a population parameter. A reference left behind is what the compiler reports.
    RemoveParameter { id: String },
    /// Adds a random effect with `variance` to `block`, which grows by a zero row and column
    /// (its Cholesky factor by a `sqrt(variance)` pivot, a block-diagonal structure by a singleton
    /// group), or declares `block` as a subject-level block with that one effect.
    AddRandomEffect {
        effect: String,
        block: String,
        variance: f64,
    },
    /// Removes a random effect and its row and column; an emptied block is removed. An effect
    /// in a `same` group or an `iov_lumped` declaration is refused, and so is one that is not the
    /// last of a block declared by its Cholesky factor.
    RemoveRandomEffect { effect: String },
    /// Declares an individual parameter with the grammar's own `expression`.
    AddIndividual {
        id: String,
        unit: String,
        expression: Expression,
    },
    /// Replaces an individual parameter's expression.
    SetExpression {
        individual: String,
        expression: Expression,
    },
    /// Removes an individual parameter.
    RemoveIndividual { id: String },
    /// Sets the model's single structural component, replacing the one it has.
    SetComponent { component: StructuralComponent },
    /// Adds an endpoint; a residual parameter another endpoint owns is refused.
    AddEndpoint { endpoint: Endpoint },
    /// Removes an endpoint; a residual parameter no likelihood reads afterwards is removed.
    RemoveEndpoint { id: String },
    /// Renames an id of one class everywhere the package reads it; see `rename.rs`.
    Rename {
        class: IdClass,
        from: String,
        to: String,
    },
    /// Sets one slot of `dose_values`; `event` clears it.
    SetDoseValue {
        slot: DoseSlot,
        source: DoseValueSource,
    },
    /// Adds lumped inter-occasion variability (issue #183) to an individual parameter: one eta
    /// per occasion group, `<id>_OCC1` .. `<id>_OCC<max_groups>`, each added to the subject-level
    /// `block` with `variance` and tied to the first by `same`, the parameter multiplied by
    /// `exp` of their sum, and the `iov_lumped` declaration that masks each record to its own
    /// occasion's eta under `rule`.
    AddIovLumped {
        id: String,
        individual_parameter: String,
        block: String,
        rule: OccasionRule,
        max_groups: usize,
        variance: f64,
    },
    /// Adds an occasion-level random effect (issue #52) to an individual parameter: `effect`
    /// with `variance` in the occasion-level block `block` (declared under `rule` if the model has
    /// none; an existing occasion block grows by a zero row and column and keeps its rule, which
    /// `rule` must equal), the parameter multiplied by `exp(effect)`.
    AddOccasionEffect {
        effect: String,
        block: String,
        individual_parameter: String,
        rule: OccasionRule,
        variance: f64,
    },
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
            Self::AddParameter { .. } => "add_parameter",
            Self::SetParameter { .. } => "set_parameter",
            Self::RemoveParameter { .. } => "remove_parameter",
            Self::AddRandomEffect { .. } => "add_random_effect",
            Self::RemoveRandomEffect { .. } => "remove_random_effect",
            Self::AddIndividual { .. } => "add_individual",
            Self::SetExpression { .. } => "set_expression",
            Self::RemoveIndividual { .. } => "remove_individual",
            Self::SetComponent { .. } => "set_component",
            Self::AddEndpoint { .. } => "add_endpoint",
            Self::RemoveEndpoint { .. } => "remove_endpoint",
            Self::Rename { .. } => "rename",
            Self::SetDoseValue { .. } => "set_dose_value",
            Self::AddIovLumped { .. } => "add_iov_lumped",
            Self::AddOccasionEffect { .. } => "add_occasion_effect",
        }
    }
}
