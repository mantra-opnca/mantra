//! Typed scientific-model grammar, migration, and executable-plan contracts.

mod higher_order_dual;

pub use higher_order_dual::HigherOrderDual;

use mantra_types::{MantraError, Result, SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const MODEL_PACKAGE_SCHEMA: &str = "mantra.model-package/v1alpha2";
pub const LEGACY_MODEL_PACKAGE_SCHEMA: &str = "mantra.model-package/v1alpha1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AdministrationRoute {
    IvBolus,
    Infusion,
    OralFirstOrder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParameterDomain {
    Real,
    Nonnegative,
    Positive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParameterRole {
    Structural,
    Residual,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationParameter {
    pub id: SemanticId,
    pub value: f64,
    pub unit: Unit,
    pub domain: ParameterDomain,
    pub role: ParameterRole,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RandomEffectBlock {
    pub id: SemanticId,
    pub effects: Vec<SemanticId>,
    pub covariance: Vec<Vec<f64>>,
}

/// A small estimator-independent expression grammar, never embedded executable text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Expression {
    Constant {
        value: f64,
    },
    Fixed {
        id: SemanticId,
    },
    RandomEffect {
        id: SemanticId,
    },
    Individual {
        id: SemanticId,
    },
    Add {
        args: Vec<Expression>,
    },
    Subtract {
        left: Box<Expression>,
        right: Box<Expression>,
    },
    Multiply {
        args: Vec<Expression>,
    },
    Divide {
        numerator: Box<Expression>,
        denominator: Box<Expression>,
    },
    Exp {
        arg: Box<Expression>,
    },
    Log {
        arg: Box<Expression>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IndividualParameter {
    pub id: SemanticId,
    pub unit: Unit,
    pub expression: Expression,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StructuralComponent {
    OneCompartmentLinear {
        id: SemanticId,
        administration: AdministrationRoute,
        clearance: SemanticId,
        volume: SemanticId,
        absorption_rate: Option<SemanticId>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PredictionSource {
    CentralConcentration,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservationLikelihood {
    AdditiveNormal {
        sigma_add: SemanticId,
    },
    ProportionalNormal {
        sigma_prop: SemanticId,
    },
    CombinedNormal {
        sigma_add: SemanticId,
        sigma_prop: SemanticId,
    },
    LogNormal {
        sigma_log: SemanticId,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Endpoint {
    pub id: SemanticId,
    pub component: SemanticId,
    pub prediction: PredictionSource,
    pub likelihood: ObservationLikelihood,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScientificModel {
    pub id: SemanticId,
    pub parameters: Vec<PopulationParameter>,
    pub random_effects: Vec<RandomEffectBlock>,
    pub individual_parameters: Vec<IndividualParameter>,
    pub components: Vec<StructuralComponent>,
    pub endpoints: Vec<Endpoint>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ResidualError {
    Additive { sigma_add: f64 },
    Proportional { sigma_prop: f64 },
    Combined { sigma_add: f64, sigma_prop: f64 },
    LogNormal { sigma_log: f64 },
}

impl ResidualError {
    pub fn variance(&self, prediction: f64) -> f64 {
        match self {
            Self::Additive { sigma_add } => sigma_add.powi(2),
            Self::Proportional { sigma_prop } => (sigma_prop * prediction).powi(2).max(1e-24),
            Self::Combined {
                sigma_add,
                sigma_prop,
            } => sigma_add.powi(2) + (sigma_prop * prediction).powi(2),
            Self::LogNormal { sigma_log } => sigma_log.powi(2),
        }
    }

    /// Fisher (expected) weight of a single continuous observation at `prediction`: the
    /// curvature a Gauss-Newton/Fisher-scoring step uses in place of the observed second
    /// derivative of the negative log-likelihood. For the heteroscedastic error models
    /// (`Proportional`/`Combined`) this includes the expected second-order term from the
    /// prediction-dependent variance itself, not just the leading `1/variance` term, so it
    /// matches the true expected information rather than a Gauss-Newton approximation that
    /// drops it.
    pub fn fisher_weight(&self, prediction: f64) -> f64 {
        match self {
            Self::LogNormal { sigma_log } => 1.0 / (sigma_log * prediction.max(1e-12)).powi(2),
            Self::Additive { .. } => 1.0 / self.variance(prediction),
            Self::Proportional { sigma_prop } => {
                let variance = self.variance(prediction).max(1e-24);
                let derivative = 2.0 * sigma_prop.powi(2) * prediction;
                1.0 / variance + 0.5 * (derivative / variance).powi(2)
            }
            Self::Combined { sigma_prop, .. } => {
                let variance = self.variance(prediction).max(1e-24);
                let derivative = 2.0 * sigma_prop.powi(2) * prediction;
                1.0 / variance + 0.5 * (derivative / variance).powi(2)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledOneCompartment {
    pub id: SemanticId,
    pub administration: AdministrationRoute,
    pub clearance: SemanticId,
    pub volume: SemanticId,
    pub absorption_rate: Option<SemanticId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IndividualValues {
    pub clearance: f64,
    pub volume: f64,
    pub absorption_rate: Option<f64>,
}

/// One compiled individual parameter together with exact forward derivatives in the
/// executable plan's declared coordinate orders. Fixed-effect derivatives are with respect
/// to `fixed_log_coordinates()`; random-effect derivatives are with respect to `eta_ids`.
#[derive(Debug, Clone, PartialEq)]
pub struct DifferentiatedValue {
    pub value: f64,
    pub fixed_log_derivatives: Vec<f64>,
    pub eta_derivatives: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DifferentiatedIndividualValues {
    pub clearance: DifferentiatedValue,
    pub volume: DifferentiatedValue,
    pub absorption_rate: Option<DifferentiatedValue>,
}

/// One compiled individual parameter together with its exact eta-gradient and eta-Hessian
/// (`eta_ids` order). Unlike `DifferentiatedValue`, fixed effects are treated as constants here
/// (zero gradient/Hessian contribution) — this is scoped to the conditional-mode objective's
/// eta-only second-order closure; see `ExecutableModelPlan::second_order_individual_values`.
#[derive(Debug, Clone, PartialEq)]
pub struct SecondOrderIndividualValue {
    pub value: f64,
    pub eta_gradient: Vec<f64>,
    pub eta_hessian: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SecondOrderIndividualValues {
    pub clearance: SecondOrderIndividualValue,
    pub volume: SecondOrderIndividualValue,
    pub absorption_rate: Option<SecondOrderIndividualValue>,
}

/// One compiled individual parameter together with its exact gradient and Hessian in the *joint*
/// `[fixed_log; eta]` coordinate (`fixed_parameter_ids` order, then `eta_ids` order — the same
/// convention `DifferentiatedValue`'s split uses) — the population-level (issue #25) extension of
/// `SecondOrderIndividualValue`, which treats fixed effects as constants.
#[derive(Debug, Clone, PartialEq)]
pub struct JointSecondOrderIndividualValue {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointSecondOrderIndividualValues {
    pub clearance: JointSecondOrderIndividualValue,
    pub volume: JointSecondOrderIndividualValue,
    pub absorption_rate: Option<JointSecondOrderIndividualValue>,
}

/// One compiled individual parameter's full `HigherOrderDual` (value plus gradient/Hessian/third-
/// /fourth-order tensors) in the same joint `[fixed_log; eta]` coordinate as
/// `JointSecondOrderIndividualValue` — the issue #27 extension of that type to third and fourth
/// order, needed for the Laplace log-determinant term's exact `theta`-sensitivity.
#[derive(Debug, Clone, PartialEq)]
pub struct JointHigherOrderIndividualValues {
    pub clearance: HigherOrderDual,
    pub volume: HigherOrderDual,
    pub absorption_rate: Option<HigherOrderDual>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExecutableModelPlan {
    pub model: ScientificModel,
    pub kernel: CompiledOneCompartment,
    pub eta_ids: Vec<SemanticId>,
    pub omega: Vec<Vec<f64>>,
    pub residual: ResidualError,
    pub fixed_parameter_ids: Vec<SemanticId>,
}

impl ExecutableModelPlan {
    pub fn eta_dimension(&self) -> usize {
        self.eta_ids.len()
    }

    pub fn fixed_log_coordinates(&self) -> Vec<f64> {
        self.fixed_parameter_ids
            .iter()
            .map(|id| self.parameter_value(id).expect("compiled parameter").ln())
            .collect()
    }

    pub fn fixed_parameter_values(&self) -> Vec<(String, f64)> {
        self.fixed_parameter_ids
            .iter()
            .map(|id| {
                (
                    id.0.clone(),
                    self.parameter_value(id).expect("compiled parameter"),
                )
            })
            .collect()
    }

    pub fn with_fixed_log_coordinates(&self, coordinates: &[f64]) -> Result<Self> {
        if coordinates.len() != self.fixed_parameter_ids.len() {
            return Err(MantraError::Validation(
                "fixed-effect coordinate dimension mismatch".into(),
            ));
        }
        let mut model = self.model.clone();
        for (id, coordinate) in self.fixed_parameter_ids.iter().zip(coordinates) {
            let parameter = model
                .parameters
                .iter_mut()
                .find(|parameter| parameter.id == *id)
                .ok_or_else(|| MantraError::Numerical("compiled parameter disappeared".into()))?;
            parameter.value = coordinate.exp();
        }
        model.compile()
    }

    /// The likelihood-referenced residual-error scale parameters, in the fixed field order
    /// `resolve_likelihood` uses to build `ResidualError` (so index `i` here always lines up
    /// with the same physical scale as index `i` of `residual_log_coordinates`).
    pub fn residual_parameter_ids(&self) -> Vec<SemanticId> {
        match &self.model.endpoints[0].likelihood {
            ObservationLikelihood::AdditiveNormal { sigma_add } => vec![sigma_add.clone()],
            ObservationLikelihood::ProportionalNormal { sigma_prop } => vec![sigma_prop.clone()],
            ObservationLikelihood::CombinedNormal {
                sigma_add,
                sigma_prop,
            } => vec![sigma_add.clone(), sigma_prop.clone()],
            ObservationLikelihood::LogNormal { sigma_log } => vec![sigma_log.clone()],
        }
    }

    pub fn residual_log_coordinates(&self) -> Vec<f64> {
        self.residual_parameter_ids()
            .iter()
            .map(|id| {
                self.parameter_value(id)
                    .expect("compiled residual parameter")
                    .ln()
            })
            .collect()
    }

    pub fn residual_parameter_values(&self) -> Vec<(String, f64)> {
        self.residual_parameter_ids()
            .iter()
            .map(|id| {
                (
                    id.0.clone(),
                    self.parameter_value(id)
                        .expect("compiled residual parameter"),
                )
            })
            .collect()
    }

    pub fn with_residual_log_coordinates(&self, coordinates: &[f64]) -> Result<Self> {
        let ids = self.residual_parameter_ids();
        if coordinates.len() != ids.len() {
            return Err(MantraError::Validation(
                "residual-error coordinate dimension mismatch".into(),
            ));
        }
        let mut model = self.model.clone();
        for (id, coordinate) in ids.iter().zip(coordinates) {
            let parameter = model
                .parameters
                .iter_mut()
                .find(|parameter| parameter.id == *id)
                .ok_or_else(|| {
                    MantraError::Numerical("compiled residual parameter disappeared".into())
                })?;
            parameter.value = coordinate.exp();
        }
        model.compile()
    }

    /// Replaces the single random-effect block's covariance with `matrix` and recompiles,
    /// so symmetry/SPD/dimension validation is the same `compile()` path every other mutator
    /// goes through rather than a second bespoke check.
    pub fn with_omega(&self, matrix: &[Vec<f64>]) -> Result<Self> {
        if matrix.len() != self.eta_dimension() {
            return Err(MantraError::Validation(
                "omega dimension does not match the compiled random-effect block".into(),
            ));
        }
        let mut model = self.model.clone();
        model.random_effects[0].covariance = matrix.iter().map(|row| row.to_vec()).collect();
        model.compile()
    }

    pub fn individual_values(&self, eta: &[f64]) -> Result<IndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| (parameter.id.clone(), parameter.value))
            .collect();
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().copied())
            .collect();
        let definitions: BTreeMap<_, _> = self
            .model
            .individual_parameters
            .iter()
            .map(|parameter| (parameter.id.clone(), &parameter.expression))
            .collect();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let clearance = evaluate_individual(
            &self.kernel.clearance,
            &definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let volume = evaluate_individual(
            &self.kernel.volume,
            &definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let absorption_rate = self
            .kernel
            .absorption_rate
            .as_ref()
            .map(|id| {
                evaluate_individual(id, &definitions, &fixed, &random, &mut cache, &mut visiting)
            })
            .transpose()?;
        if !clearance.is_finite() || clearance <= 0.0 || !volume.is_finite() || volume <= 0.0 {
            return Err(MantraError::Numerical(
                "individual clearance and volume must be positive and finite".into(),
            ));
        }
        if absorption_rate.is_some_and(|value| !value.is_finite() || value <= 0.0) {
            return Err(MantraError::Numerical(
                "individual absorption rate must be positive and finite".into(),
            ));
        }
        Ok(IndividualValues {
            clearance,
            volume,
            absorption_rate,
        })
    }

    /// Evaluates the compiled expression graph once with vector forward-mode derivatives.
    /// This keeps sensitivities tied to semantic ids and the compiled plan instead of assuming
    /// that `CL`, `V`, or `Ka` are direct source fields or use lognormal expressions.
    pub fn differentiated_individual_values(
        &self,
        eta: &[f64],
    ) -> Result<DifferentiatedIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let dimension = self.fixed_parameter_ids.len() + self.eta_ids.len();
        let fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut derivatives = vec![0.0; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    // Coordinate is log(parameter), hence d parameter / d log(parameter).
                    derivatives[index] = parameter.value;
                }
                (
                    parameter.id.clone(),
                    ForwardValue {
                        value: parameter.value,
                        derivatives,
                    },
                )
            })
            .collect();
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut derivatives = vec![0.0; dimension];
                derivatives[self.fixed_parameter_ids.len() + index] = 1.0;
                (
                    id,
                    ForwardValue {
                        value: eta[index],
                        derivatives,
                    },
                )
            })
            .collect();
        let definitions: BTreeMap<_, _> = self
            .model
            .individual_parameters
            .iter()
            .map(|p| (p.id.clone(), &p.expression))
            .collect();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let clearance = evaluate_individual_forward(
            &self.kernel.clearance,
            &definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let volume = evaluate_individual_forward(
            &self.kernel.volume,
            &definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let absorption_rate = self
            .kernel
            .absorption_rate
            .as_ref()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    &definitions,
                    &fixed,
                    &random,
                    &mut cache,
                    &mut visiting,
                )
            })
            .transpose()?;
        if !clearance.value.is_finite()
            || clearance.value <= 0.0
            || !volume.value.is_finite()
            || volume.value <= 0.0
        {
            return Err(MantraError::Numerical(
                "individual clearance and volume must be positive and finite".into(),
            ));
        }
        if absorption_rate
            .as_ref()
            .is_some_and(|v| !v.value.is_finite() || v.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "individual absorption rate must be positive and finite".into(),
            ));
        }
        let split = |value: ForwardValue| DifferentiatedValue {
            value: value.value,
            fixed_log_derivatives: value.derivatives[..self.fixed_parameter_ids.len()].to_vec(),
            eta_derivatives: value.derivatives[self.fixed_parameter_ids.len()..].to_vec(),
        };
        Ok(DifferentiatedIndividualValues {
            clearance: split(clearance),
            volume: split(volume),
            absorption_rate: absorption_rate.map(split),
        })
    }

    /// Exact eta-gradient and eta-Hessian of each compiled individual parameter, via the same
    /// generic forward-mode evaluator as `differentiated_individual_values`, instantiated at
    /// `SecondOrderDual` and eta-only dimension. Fixed effects are held as constants (this
    /// push's scope is the conditional-mode objective, not the population-level closure).
    pub fn second_order_individual_values(
        &self,
        eta: &[f64],
    ) -> Result<SecondOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let dimension = self.eta_ids.len();
        let fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    SecondOrderDual::constant(parameter.value, dimension),
                )
            })
            .collect();
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut gradient = vec![0.0; dimension];
                gradient[index] = 1.0;
                (
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                )
            })
            .collect();
        let definitions: BTreeMap<_, _> = self
            .model
            .individual_parameters
            .iter()
            .map(|p| (p.id.clone(), &p.expression))
            .collect();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let clearance = evaluate_individual_forward(
            &self.kernel.clearance,
            &definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let volume = evaluate_individual_forward(
            &self.kernel.volume,
            &definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let absorption_rate = self
            .kernel
            .absorption_rate
            .as_ref()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    &definitions,
                    &fixed,
                    &random,
                    &mut cache,
                    &mut visiting,
                )
            })
            .transpose()?;
        if !clearance.value.is_finite()
            || clearance.value <= 0.0
            || !volume.value.is_finite()
            || volume.value <= 0.0
        {
            return Err(MantraError::Numerical(
                "individual clearance and volume must be positive and finite".into(),
            ));
        }
        if absorption_rate
            .as_ref()
            .is_some_and(|v| !v.value.is_finite() || v.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "individual absorption rate must be positive and finite".into(),
            ));
        }
        let split = |value: SecondOrderDual| SecondOrderIndividualValue {
            value: value.value,
            eta_gradient: value.gradient,
            eta_hessian: value.hessian,
        };
        Ok(SecondOrderIndividualValues {
            clearance: split(clearance),
            volume: split(volume),
            absorption_rate: absorption_rate.map(split),
        })
    }

    /// Exact gradient and Hessian of each compiled individual parameter in the *joint*
    /// `[fixed_log; eta]` coordinate, via the same generic forward-mode evaluator as
    /// `second_order_individual_values`, instantiated at the wider `p + q` dimension. Fixed
    /// effects are seeded with the log-positive chart's exact first- *and* second-order
    /// derivatives (`d(exp(theta))/d(theta) = d²(exp(theta))/d(theta)² = parameter`, since both
    /// orders of the exponential map coincide) at their own coordinate slot — the population-level
    /// (issue #25) extension of `second_order_individual_values`, which holds fixed effects
    /// constant. This is purely a new call site into the unchanged generic evaluator: no change to
    /// `evaluate_expression_forward`, `evaluate_individual_forward`, or `SecondOrderDual` itself.
    pub fn joint_second_order_individual_values(
        &self,
        eta: &[f64],
    ) -> Result<JointSecondOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let p = self.fixed_parameter_ids.len();
        let dimension = p + self.eta_ids.len();
        let fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut gradient = vec![0.0; dimension];
                let mut hessian = vec![vec![0.0; dimension]; dimension];
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    // Coordinate is log(parameter): d/d(theta) = d²/d(theta)² = parameter.
                    gradient[index] = parameter.value;
                    hessian[index][index] = parameter.value;
                }
                (
                    parameter.id.clone(),
                    SecondOrderDual {
                        value: parameter.value,
                        gradient,
                        hessian,
                    },
                )
            })
            .collect();
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut gradient = vec![0.0; dimension];
                gradient[p + index] = 1.0;
                (
                    id,
                    SecondOrderDual {
                        value: eta[index],
                        gradient,
                        hessian: vec![vec![0.0; dimension]; dimension],
                    },
                )
            })
            .collect();
        let definitions: BTreeMap<_, _> = self
            .model
            .individual_parameters
            .iter()
            .map(|p| (p.id.clone(), &p.expression))
            .collect();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let clearance = evaluate_individual_forward(
            &self.kernel.clearance,
            &definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let volume = evaluate_individual_forward(
            &self.kernel.volume,
            &definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let absorption_rate = self
            .kernel
            .absorption_rate
            .as_ref()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    &definitions,
                    &fixed,
                    &random,
                    &mut cache,
                    &mut visiting,
                )
            })
            .transpose()?;
        if !clearance.value.is_finite()
            || clearance.value <= 0.0
            || !volume.value.is_finite()
            || volume.value <= 0.0
        {
            return Err(MantraError::Numerical(
                "individual clearance and volume must be positive and finite".into(),
            ));
        }
        if absorption_rate
            .as_ref()
            .is_some_and(|v| !v.value.is_finite() || v.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "individual absorption rate must be positive and finite".into(),
            ));
        }
        let split = |value: SecondOrderDual| JointSecondOrderIndividualValue {
            value: value.value,
            gradient: value.gradient,
            hessian: value.hessian,
        };
        Ok(JointSecondOrderIndividualValues {
            clearance: split(clearance),
            volume: split(volume),
            absorption_rate: absorption_rate.map(split),
        })
    }

    /// Exact gradient/Hessian/third-order/fourth-order tensors of each compiled individual
    /// parameter in the joint `[fixed_log; eta]` coordinate — the issue #27 extension of
    /// `joint_second_order_individual_values` to `HigherOrderDual`, via the *same* generic
    /// forward-mode evaluator (`evaluate_expression_forward`/`evaluate_individual_forward`
    /// remain unchanged; this is purely a new call site, per that function's own doc comment).
    /// Fixed effects are seeded with the log-positive chart's exact derivative at *every* order
    /// (`d^n(exp(theta))/d(theta)^n = parameter` for all `n`, since the exponential map is its own
    /// fixed point under differentiation — the same identity `joint_second_order_individual_values`
    /// already uses at orders 1-2, extended without new derivation).
    pub fn joint_higher_order_individual_values(
        &self,
        eta: &[f64],
    ) -> Result<JointHigherOrderIndividualValues> {
        if eta.len() != self.eta_ids.len() {
            return Err(MantraError::Validation(format!(
                "eta dimension {} does not match model dimension {}",
                eta.len(),
                self.eta_ids.len()
            )));
        }
        let p = self.fixed_parameter_ids.len();
        let dimension = p + self.eta_ids.len();
        let fixed: BTreeMap<_, _> = self
            .model
            .parameters
            .iter()
            .map(|parameter| {
                let mut dual = HigherOrderDual::constant(parameter.value, dimension);
                if let Some(index) = self
                    .fixed_parameter_ids
                    .iter()
                    .position(|id| *id == parameter.id)
                {
                    dual.d1[index] = parameter.value;
                    dual.d2[index][index] = parameter.value;
                    dual.d3[index][index][index] = parameter.value;
                    dual.d4[index][index][index][index] = parameter.value;
                }
                (parameter.id.clone(), dual)
            })
            .collect();
        let random: BTreeMap<_, _> = self
            .eta_ids
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, id)| {
                let mut dual = HigherOrderDual::constant(eta[index], dimension);
                dual.d1[p + index] = 1.0;
                (id, dual)
            })
            .collect();
        let definitions: BTreeMap<_, _> = self
            .model
            .individual_parameters
            .iter()
            .map(|p| (p.id.clone(), &p.expression))
            .collect();
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let clearance = evaluate_individual_forward(
            &self.kernel.clearance,
            &definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let volume = evaluate_individual_forward(
            &self.kernel.volume,
            &definitions,
            &fixed,
            &random,
            &mut cache,
            &mut visiting,
        )?;
        let absorption_rate = self
            .kernel
            .absorption_rate
            .as_ref()
            .map(|id| {
                evaluate_individual_forward(
                    id,
                    &definitions,
                    &fixed,
                    &random,
                    &mut cache,
                    &mut visiting,
                )
            })
            .transpose()?;
        if !clearance.value.is_finite()
            || clearance.value <= 0.0
            || !volume.value.is_finite()
            || volume.value <= 0.0
        {
            return Err(MantraError::Numerical(
                "individual clearance and volume must be positive and finite".into(),
            ));
        }
        if absorption_rate
            .as_ref()
            .is_some_and(|v| !v.value.is_finite() || v.value <= 0.0)
        {
            return Err(MantraError::Numerical(
                "individual absorption rate must be positive and finite".into(),
            ));
        }
        Ok(JointHigherOrderIndividualValues {
            clearance,
            volume,
            absorption_rate,
        })
    }

    fn parameter_value(&self, id: &SemanticId) -> Option<f64> {
        self.model
            .parameters
            .iter()
            .find(|p| p.id == *id)
            .map(|p| p.value)
    }
}

/// A coordinate-declared component contract: any type that can carry a value plus enough
/// derivative information through the small arithmetic/transcendental primitive set the
/// executable expression grammar (`Expression`) and the analytical event-propagation kernels are
/// built from (`+ - * / scale exp log`). `ForwardValue` (first order) and `SecondOrderDual`
/// (second order) are the two implementors today; a future closed-form multi-compartment kernel
/// could implement this trait the same way. This is *not* the seam a future arbitrary-ODE
/// executor (#4) would use directly — such an executor would almost certainly integrate
/// forward-sensitivity or adjoint equations rather than propagate dual numbers through a solver.
/// What must generalize instead is the *output shape* downstream code consumes (a value, its
/// gradient, and — where second order is needed — its Hessian, in the plan's declared
/// coordinate order): whatever mechanism a future component executor uses internally, it only
/// needs to produce that shape for `mantra-engine`'s objective-assembly code to consume it
/// unchanged.
pub trait DualNumber: Clone {
    fn constant(value: f64, dimension: usize) -> Self;
    fn value(&self) -> f64;
    fn dimension(&self) -> usize;
    fn add(&self, other: &Self) -> Self;
    fn subtract(&self, other: &Self) -> Self;
    fn multiply(&self, other: &Self) -> Self;
    fn divide(&self, other: &Self) -> Self;
    fn scale(&self, factor: f64) -> Self;
    fn exp(&self) -> Self;
    fn log(&self) -> Result<Self>;
    fn is_finite(&self) -> bool;
}

/// First-order forward-mode dual number: `value` plus its exact gradient with respect to a
/// declared coordinate vector (the joint `fixed_log_coordinates() ⊕ eta_ids` order for
/// individual-parameter expressions; the eta-only order for the closed-form kernel's own use).
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardValue {
    pub value: f64,
    pub derivatives: Vec<f64>,
}

impl DualNumber for ForwardValue {
    fn constant(value: f64, dimension: usize) -> Self {
        Self {
            value,
            derivatives: vec![0.0; dimension],
        }
    }

    fn value(&self) -> f64 {
        self.value
    }

    fn dimension(&self) -> usize {
        self.derivatives.len()
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            value: self.value + other.value,
            derivatives: self
                .derivatives
                .iter()
                .zip(&other.derivatives)
                .map(|(left, right)| left + right)
                .collect(),
        }
    }

    fn subtract(&self, other: &Self) -> Self {
        Self {
            value: self.value - other.value,
            derivatives: self
                .derivatives
                .iter()
                .zip(&other.derivatives)
                .map(|(left, right)| left - right)
                .collect(),
        }
    }

    fn multiply(&self, other: &Self) -> Self {
        Self {
            value: self.value * other.value,
            derivatives: self
                .derivatives
                .iter()
                .zip(&other.derivatives)
                .map(|(left, right)| left * other.value + self.value * right)
                .collect(),
        }
    }

    fn divide(&self, other: &Self) -> Self {
        Self {
            value: self.value / other.value,
            derivatives: self
                .derivatives
                .iter()
                .zip(&other.derivatives)
                .map(|(left, right)| {
                    (left * other.value - self.value * right) / other.value.powi(2)
                })
                .collect(),
        }
    }

    fn scale(&self, factor: f64) -> Self {
        Self {
            value: self.value * factor,
            derivatives: self.derivatives.iter().map(|d| d * factor).collect(),
        }
    }

    fn exp(&self) -> Self {
        let value = self.value.exp();
        Self {
            value,
            derivatives: self.derivatives.iter().map(|d| value * d).collect(),
        }
    }

    fn log(&self) -> Result<Self> {
        if self.value <= 0.0 {
            return Err(MantraError::Numerical(
                "log expression received a non-positive value".into(),
            ));
        }
        Ok(Self {
            value: self.value.ln(),
            derivatives: self.derivatives.iter().map(|d| d / self.value).collect(),
        })
    }

    fn is_finite(&self) -> bool {
        self.value.is_finite() && self.derivatives.iter().all(|d| d.is_finite())
    }
}

/// Second-order forward-mode dual number ("hyper-dual number"): `value` plus its exact gradient
/// and Hessian with respect to a declared coordinate vector. Propagation rules are the standard
/// multivariate second-derivative chain/product/quotient rules; see `docs/architecture.md` for
/// the derivations. Scoped to the eta coordinate today (see
/// `ExecutableModelPlan::second_order_individual_values`) — nothing here is dimension-semantics
/// aware, so extending to a joint fixed/eta coordinate later is a call-site change, not a
/// redesign of this type or the generic evaluator below.
#[derive(Debug, Clone, PartialEq)]
pub struct SecondOrderDual {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

// The Hessian propagation rules below index three separate `dimension x dimension` matrices
// (`self.hessian`, `other.hessian`, the output) by the same `(i, j)` pair; `enumerate()` only
// helps when a single container is walked, so the range loop is the clearer form here (same
// precedent as `mantra-information`/`mantra-manifolds`/`mantra-geometry`'s matrix code).
#[allow(clippy::needless_range_loop)]
impl DualNumber for SecondOrderDual {
    fn constant(value: f64, dimension: usize) -> Self {
        Self {
            value,
            gradient: vec![0.0; dimension],
            hessian: vec![vec![0.0; dimension]; dimension],
        }
    }

    fn value(&self) -> f64 {
        self.value
    }

    fn dimension(&self) -> usize {
        self.gradient.len()
    }

    fn add(&self, other: &Self) -> Self {
        let dimension = self.dimension();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = self.hessian[i][j] + other.hessian[i][j];
            }
        }
        Self {
            value: self.value + other.value,
            gradient: self
                .gradient
                .iter()
                .zip(&other.gradient)
                .map(|(left, right)| left + right)
                .collect(),
            hessian,
        }
    }

    fn subtract(&self, other: &Self) -> Self {
        let dimension = self.dimension();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = self.hessian[i][j] - other.hessian[i][j];
            }
        }
        Self {
            value: self.value - other.value,
            gradient: self
                .gradient
                .iter()
                .zip(&other.gradient)
                .map(|(left, right)| left - right)
                .collect(),
            hessian,
        }
    }

    fn multiply(&self, other: &Self) -> Self {
        let dimension = self.dimension();
        let value = self.value * other.value;
        let gradient: Vec<f64> = (0..dimension)
            .map(|i| self.value * other.gradient[i] + other.value * self.gradient[i])
            .collect();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = self.value * other.hessian[i][j]
                    + other.value * self.hessian[i][j]
                    + self.gradient[i] * other.gradient[j]
                    + other.gradient[i] * self.gradient[j];
            }
        }
        Self {
            value,
            gradient,
            hessian,
        }
    }

    fn divide(&self, other: &Self) -> Self {
        let dimension = self.dimension();
        let value = self.value / other.value;
        let gradient: Vec<f64> = (0..dimension)
            .map(|i| (self.gradient[i] - value * other.gradient[i]) / other.value)
            .collect();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = (self.hessian[i][j]
                    - gradient[i] * other.gradient[j]
                    - gradient[j] * other.gradient[i]
                    - value * other.hessian[i][j])
                    / other.value;
            }
        }
        Self {
            value,
            gradient,
            hessian,
        }
    }

    fn scale(&self, factor: f64) -> Self {
        Self {
            value: self.value * factor,
            gradient: self.gradient.iter().map(|g| g * factor).collect(),
            hessian: self
                .hessian
                .iter()
                .map(|row| row.iter().map(|h| h * factor).collect())
                .collect(),
        }
    }

    fn exp(&self) -> Self {
        let value = self.value.exp();
        let dimension = self.dimension();
        let gradient: Vec<f64> = self.gradient.iter().map(|g| value * g).collect();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = value * (self.hessian[i][j] + self.gradient[i] * self.gradient[j]);
            }
        }
        Self {
            value,
            gradient,
            hessian,
        }
    }

    fn log(&self) -> Result<Self> {
        if self.value <= 0.0 {
            return Err(MantraError::Numerical(
                "log expression received a non-positive value".into(),
            ));
        }
        let dimension = self.dimension();
        let gradient: Vec<f64> = self.gradient.iter().map(|g| g / self.value).collect();
        let mut hessian = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                hessian[i][j] = self.hessian[i][j] / self.value
                    - self.gradient[i] * self.gradient[j] / (self.value * self.value);
            }
        }
        Ok(Self {
            value: self.value.ln(),
            gradient,
            hessian,
        })
    }

    fn is_finite(&self) -> bool {
        self.value.is_finite()
            && self.gradient.iter().all(|g| g.is_finite())
            && self
                .hessian
                .iter()
                .all(|row| row.iter().all(|h| h.is_finite()))
    }
}

fn evaluate_individual_forward<T: DualNumber>(
    id: &SemanticId,
    definitions: &BTreeMap<SemanticId, &Expression>,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    cache: &mut BTreeMap<SemanticId, T>,
    visiting: &mut BTreeSet<SemanticId>,
) -> Result<T> {
    if let Some(value) = cache.get(id) {
        return Ok(value.clone());
    }
    if !visiting.insert(id.clone()) {
        return Err(MantraError::Validation(format!(
            "individual-parameter expression cycle at {}",
            id.0
        )));
    }
    let expression = definitions.get(id).ok_or_else(|| {
        MantraError::Validation(format!("unresolved individual parameter {}", id.0))
    })?;
    let value =
        evaluate_expression_forward(expression, definitions, fixed, random, cache, visiting)?;
    visiting.remove(id);
    cache.insert(id.clone(), value.clone());
    Ok(value)
}

fn evaluate_expression_forward<T: DualNumber>(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, &Expression>,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    cache: &mut BTreeMap<SemanticId, T>,
    visiting: &mut BTreeSet<SemanticId>,
) -> Result<T> {
    let dimension = fixed
        .values()
        .next()
        .or_else(|| random.values().next())
        .map_or(0, |value| value.dimension());
    let evaluate = |arg: &Expression,
                    cache: &mut BTreeMap<SemanticId, T>,
                    visiting: &mut BTreeSet<SemanticId>| {
        evaluate_expression_forward(arg, definitions, fixed, random, cache, visiting)
    };
    let result = match expression {
        Expression::Constant { value } => T::constant(*value, dimension),
        Expression::Fixed { id } => fixed.get(id).cloned().ok_or_else(|| {
            MantraError::Validation(format!("unresolved fixed parameter {}", id.0))
        })?,
        Expression::RandomEffect { id } => random
            .get(id)
            .cloned()
            .ok_or_else(|| MantraError::Validation(format!("unresolved random effect {}", id.0)))?,
        Expression::Individual { id } => {
            evaluate_individual_forward(id, definitions, fixed, random, cache, visiting)?
        }
        Expression::Add { args } => {
            let mut total = T::constant(0.0, dimension);
            for arg in args {
                let value = evaluate(arg, cache, visiting)?;
                total = total.add(&value);
            }
            total
        }
        Expression::Subtract { left, right } => {
            let left = evaluate(left, cache, visiting)?;
            let right = evaluate(right, cache, visiting)?;
            left.subtract(&right)
        }
        Expression::Multiply { args } => {
            let mut product = T::constant(1.0, dimension);
            for arg in args {
                let factor = evaluate(arg, cache, visiting)?;
                product = product.multiply(&factor);
            }
            product
        }
        Expression::Divide {
            numerator,
            denominator,
        } => {
            let numerator = evaluate(numerator, cache, visiting)?;
            let denominator = evaluate(denominator, cache, visiting)?;
            numerator.divide(&denominator)
        }
        Expression::Exp { arg } => evaluate(arg, cache, visiting)?.exp(),
        Expression::Log { arg } => evaluate(arg, cache, visiting)?.log()?,
    };
    if result.is_finite() {
        Ok(result)
    } else {
        Err(MantraError::Numerical(
            "individual-parameter expression or derivative produced a non-finite value".into(),
        ))
    }
}

fn evaluate_individual(
    id: &SemanticId,
    definitions: &BTreeMap<SemanticId, &Expression>,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeMap<SemanticId, f64>,
    cache: &mut BTreeMap<SemanticId, f64>,
    visiting: &mut BTreeSet<SemanticId>,
) -> Result<f64> {
    if let Some(value) = cache.get(id) {
        return Ok(*value);
    }
    if !visiting.insert(id.clone()) {
        return Err(MantraError::Validation(format!(
            "individual-parameter expression cycle at {}",
            id.0
        )));
    }
    let expression = definitions.get(id).ok_or_else(|| {
        MantraError::Validation(format!("unresolved individual parameter {}", id.0))
    })?;
    let value = evaluate_expression(expression, definitions, fixed, random, cache, visiting)?;
    visiting.remove(id);
    cache.insert(id.clone(), value);
    Ok(value)
}

fn evaluate_expression(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, &Expression>,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeMap<SemanticId, f64>,
    cache: &mut BTreeMap<SemanticId, f64>,
    visiting: &mut BTreeSet<SemanticId>,
) -> Result<f64> {
    let value = match expression {
        Expression::Constant { value } => *value,
        Expression::Fixed { id } => *fixed.get(id).ok_or_else(|| {
            MantraError::Validation(format!("unresolved fixed parameter {}", id.0))
        })?,
        Expression::RandomEffect { id } => *random
            .get(id)
            .ok_or_else(|| MantraError::Validation(format!("unresolved random effect {}", id.0)))?,
        Expression::Individual { id } => {
            evaluate_individual(id, definitions, fixed, random, cache, visiting)?
        }
        Expression::Add { args } => {
            if args.len() < 2 {
                return Err(MantraError::Validation(
                    "add requires at least two arguments".into(),
                ));
            }
            let mut total = 0.0;
            for arg in args {
                total += evaluate_expression(arg, definitions, fixed, random, cache, visiting)?;
            }
            total
        }
        Expression::Subtract { left, right } => {
            evaluate_expression(left, definitions, fixed, random, cache, visiting)?
                - evaluate_expression(right, definitions, fixed, random, cache, visiting)?
        }
        Expression::Multiply { args } => {
            if args.len() < 2 {
                return Err(MantraError::Validation(
                    "multiply requires at least two arguments".into(),
                ));
            }
            let mut product = 1.0;
            for arg in args {
                product *= evaluate_expression(arg, definitions, fixed, random, cache, visiting)?;
            }
            product
        }
        Expression::Divide {
            numerator,
            denominator,
        } => {
            evaluate_expression(numerator, definitions, fixed, random, cache, visiting)?
                / evaluate_expression(denominator, definitions, fixed, random, cache, visiting)?
        }
        Expression::Exp { arg } => {
            evaluate_expression(arg, definitions, fixed, random, cache, visiting)?.exp()
        }
        Expression::Log { arg } => {
            let argument = evaluate_expression(arg, definitions, fixed, random, cache, visiting)?;
            if argument <= 0.0 {
                return Err(MantraError::Numerical(
                    "log expression received a non-positive value".into(),
                ));
            }
            argument.ln()
        }
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MantraError::Numerical(
            "individual-parameter expression produced a non-finite value".into(),
        ))
    }
}

impl ScientificModel {
    pub fn validate(&self) -> Result<()> {
        self.compile().map(|_| ())
    }

    pub fn compile(&self) -> Result<ExecutableModelPlan> {
        let mut identifiers = BTreeSet::new();
        let mut fixed = BTreeMap::new();
        for parameter in &self.parameters {
            require_unique(&mut identifiers, &parameter.id, "parameter")?;
            if !parameter.value.is_finite()
                || (parameter.domain == ParameterDomain::Positive && parameter.value <= 0.0)
                || (parameter.domain == ParameterDomain::Nonnegative && parameter.value < 0.0)
            {
                return Err(MantraError::Validation(format!(
                    "parameter {} violates its declared domain",
                    parameter.id.0
                )));
            }
            if parameter.unit.symbol.trim().is_empty() {
                return Err(MantraError::Validation(
                    "parameter unit cannot be empty".into(),
                ));
            }
            fixed.insert(parameter.id.clone(), parameter.value);
        }
        if self.random_effects.len() != 1 {
            return Err(MantraError::Unsupported(
                "the initial executable subset requires exactly one random-effect block".into(),
            ));
        }
        let block = &self.random_effects[0];
        require_unique(&mut identifiers, &block.id, "random-effect block")?;
        if block.effects.is_empty() {
            return Err(MantraError::Validation(
                "random-effect block cannot be empty".into(),
            ));
        }
        let mut eta_set = BTreeSet::new();
        for effect in &block.effects {
            require_unique(&mut identifiers, effect, "random effect")?;
            if !eta_set.insert(effect.clone()) {
                return Err(MantraError::Validation("duplicate random effect".into()));
            }
        }
        validate_covariance(&block.covariance, block.effects.len())?;
        let mut definitions = BTreeMap::new();
        for parameter in &self.individual_parameters {
            require_unique(&mut identifiers, &parameter.id, "individual parameter")?;
            definitions.insert(parameter.id.clone(), &parameter.expression);
        }
        validate_expression_references(&definitions, &fixed, &eta_set)?;
        if self.components.len() != 1 {
            return Err(MantraError::Unsupported(
                "multi-component execution is not supported by the initial compiler".into(),
            ));
        }
        let kernel = match &self.components[0] {
            StructuralComponent::OneCompartmentLinear {
                id,
                administration,
                clearance,
                volume,
                absorption_rate,
            } => {
                require_unique(&mut identifiers, id, "component")?;
                for parameter in [Some(clearance), Some(volume), absorption_rate.as_ref()]
                    .into_iter()
                    .flatten()
                {
                    if !definitions.contains_key(parameter) {
                        return Err(MantraError::Validation(format!(
                            "component references unresolved individual parameter {}",
                            parameter.0
                        )));
                    }
                }
                match (administration, absorption_rate) {
                    (AdministrationRoute::OralFirstOrder, None) => {
                        return Err(MantraError::Validation(
                            "oral component requires an absorption-rate expression".into(),
                        ))
                    }
                    (AdministrationRoute::IvBolus | AdministrationRoute::Infusion, Some(_)) => {
                        return Err(MantraError::Validation(
                            "non-oral component cannot declare an absorption rate".into(),
                        ))
                    }
                    _ => {}
                }
                CompiledOneCompartment {
                    id: id.clone(),
                    administration: *administration,
                    clearance: clearance.clone(),
                    volume: volume.clone(),
                    absorption_rate: absorption_rate.clone(),
                }
            }
        };
        if self.endpoints.len() != 1 {
            return Err(MantraError::Unsupported(
                "multi-endpoint execution is not supported by the initial compiler".into(),
            ));
        }
        let endpoint = &self.endpoints[0];
        require_unique(&mut identifiers, &endpoint.id, "endpoint")?;
        if endpoint.component != kernel.id {
            return Err(MantraError::Validation(
                "endpoint references an unresolved component".into(),
            ));
        }
        let residual = resolve_likelihood(&endpoint.likelihood, &fixed)?;
        let fixed_parameter_ids = self
            .parameters
            .iter()
            .filter(|p| p.role == ParameterRole::Structural)
            .map(|p| {
                if p.domain != ParameterDomain::Positive {
                    Err(MantraError::Unsupported(format!(
                        "structural parameter {} does not use the supported positive/log chart",
                        p.id.0
                    )))
                } else {
                    Ok(p.id.clone())
                }
            })
            .collect::<Result<Vec<_>>>()?;
        if fixed_parameter_ids.is_empty() {
            return Err(MantraError::Validation(
                "at least one structural fixed parameter is required".into(),
            ));
        }
        let plan = ExecutableModelPlan {
            model: self.clone(),
            kernel,
            eta_ids: block.effects.clone(),
            omega: block.covariance.clone(),
            residual,
            fixed_parameter_ids,
        };
        plan.individual_values(&vec![0.0; plan.eta_dimension()])?;
        Ok(plan)
    }
}

fn require_unique(ids: &mut BTreeSet<SemanticId>, id: &SemanticId, kind: &str) -> Result<()> {
    if id.0.trim().is_empty() {
        return Err(MantraError::Validation(format!(
            "{kind} id cannot be empty"
        )));
    }
    if !ids.insert(id.clone()) {
        return Err(MantraError::Validation(format!(
            "duplicate semantic id {}",
            id.0
        )));
    }
    Ok(())
}

fn validate_expression_references(
    definitions: &BTreeMap<SemanticId, &Expression>,
    fixed: &BTreeMap<SemanticId, f64>,
    random: &BTreeSet<SemanticId>,
) -> Result<()> {
    fn visit(
        expression: &Expression,
        definitions: &BTreeMap<SemanticId, &Expression>,
        fixed: &BTreeMap<SemanticId, f64>,
        random: &BTreeSet<SemanticId>,
    ) -> Result<()> {
        match expression {
            Expression::Constant { value } if value.is_finite() => Ok(()),
            Expression::Constant { .. } => Err(MantraError::Validation(
                "expression constant must be finite".into(),
            )),
            Expression::Fixed { id } if fixed.contains_key(id) => Ok(()),
            Expression::RandomEffect { id } if random.contains(id) => Ok(()),
            Expression::Individual { id } if definitions.contains_key(id) => Ok(()),
            Expression::Fixed { id }
            | Expression::RandomEffect { id }
            | Expression::Individual { id } => Err(MantraError::Validation(format!(
                "unresolved expression reference {}",
                id.0
            ))),
            Expression::Add { args } | Expression::Multiply { args } => {
                if args.len() < 2 {
                    return Err(MantraError::Validation(
                        "variadic arithmetic requires at least two arguments".into(),
                    ));
                }
                for arg in args {
                    visit(arg, definitions, fixed, random)?;
                }
                Ok(())
            }
            Expression::Subtract { left, right } => {
                visit(left, definitions, fixed, random)?;
                visit(right, definitions, fixed, random)
            }
            Expression::Divide {
                numerator,
                denominator,
            } => {
                visit(numerator, definitions, fixed, random)?;
                visit(denominator, definitions, fixed, random)
            }
            Expression::Exp { arg } | Expression::Log { arg } => {
                visit(arg, definitions, fixed, random)
            }
        }
    }
    for expression in definitions.values() {
        visit(expression, definitions, fixed, random)?;
    }
    let zero_random: BTreeMap<_, _> = random.iter().cloned().map(|id| (id, 0.0)).collect();
    for id in definitions.keys() {
        evaluate_individual(
            id,
            definitions,
            fixed,
            &zero_random,
            &mut BTreeMap::new(),
            &mut BTreeSet::new(),
        )?;
    }
    Ok(())
}

fn resolve_likelihood(
    likelihood: &ObservationLikelihood,
    parameters: &BTreeMap<SemanticId, f64>,
) -> Result<ResidualError> {
    let value = |id: &SemanticId| {
        parameters.get(id).copied().ok_or_else(|| {
            MantraError::Validation(format!(
                "likelihood references unresolved parameter {}",
                id.0
            ))
        })
    };
    let residual = match likelihood {
        ObservationLikelihood::AdditiveNormal { sigma_add } => ResidualError::Additive {
            sigma_add: value(sigma_add)?,
        },
        ObservationLikelihood::ProportionalNormal { sigma_prop } => ResidualError::Proportional {
            sigma_prop: value(sigma_prop)?,
        },
        ObservationLikelihood::CombinedNormal {
            sigma_add,
            sigma_prop,
        } => ResidualError::Combined {
            sigma_add: value(sigma_add)?,
            sigma_prop: value(sigma_prop)?,
        },
        ObservationLikelihood::LogNormal { sigma_log } => ResidualError::LogNormal {
            sigma_log: value(sigma_log)?,
        },
    };
    let scales = match residual {
        ResidualError::Additive { sigma_add } => vec![sigma_add],
        ResidualError::Proportional { sigma_prop } => vec![sigma_prop],
        ResidualError::Combined {
            sigma_add,
            sigma_prop,
        } => vec![sigma_add, sigma_prop],
        ResidualError::LogNormal { sigma_log } => vec![sigma_log],
    };
    if scales.iter().any(|v| !v.is_finite() || *v < 0.0) || scales.iter().all(|v| *v == 0.0) {
        return Err(MantraError::Validation(
            "residual-error scales must be finite and positive in combination".into(),
        ));
    }
    Ok(residual)
}

pub fn cholesky(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|row| row.len() != n) {
        return Err(MantraError::Validation(
            "matrix must be non-empty and square".into(),
        ));
    }
    let mut lower = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let correction: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            if i == j {
                let pivot = matrix[i][i] - correction;
                if !pivot.is_finite() || pivot <= 1e-14 {
                    return Err(MantraError::Numerical(
                        "matrix is not numerically positive definite".into(),
                    ));
                }
                lower[i][j] = pivot.sqrt();
            } else {
                lower[i][j] = (matrix[i][j] - correction) / lower[j][j];
            }
        }
    }
    Ok(lower)
}

fn validate_covariance(matrix: &[Vec<f64>], dimension: usize) -> Result<()> {
    if matrix.len() != dimension || matrix.iter().any(|row| row.len() != dimension) {
        return Err(MantraError::Validation(format!(
            "covariance must be a {dimension}x{dimension} matrix"
        )));
    }
    for (i, row) in matrix.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            if !value.is_finite() || (*value - matrix[j][i]).abs() > 1e-12 {
                return Err(MantraError::Validation(
                    "covariance must be finite and symmetric".into(),
                ));
            }
        }
    }
    cholesky(matrix).map(|_| ())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataBindingProfile {
    pub id: SemanticId,
    pub subject: String,
    pub time: String,
    pub event: String,
    pub amount: String,
    pub observation: String,
    #[serde(default)]
    pub mappings: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnalysisRequest {
    pub task: String,
    pub objective: Option<String>,
    pub information_kind: Option<String>,
}

/// Which curvature the per-subject conditional-mode (EBE) search preconditions its Newton-like
/// step with. `DampedNewton` (the original, still-default behavior) uses the full exact observed
/// Hessian of the subject's own conditional objective (second-order forward-mode AD, no finite
/// differencing). `FisherScoring` uses the expected (Fisher) information instead — a Gauss-Newton
/// Jacobian-outer-product term for the observation model plus the exact `Omega^-1` prior
/// curvature — matching the rigor already applied to the fixed-effect natural-gradient block.
/// Either mode searches for the same conditional mode of the same objective; only the path taken
/// differs, and the post-convergence Laplace log-determinant is always computed from the true
/// exact observed Hessian regardless of mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum EtaOptimizerMode {
    #[default]
    DampedNewton,
    FisherScoring,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuntimePolicy {
    pub deterministic: bool,
    pub eta_tolerance: f64,
    pub eta_max_iterations: usize,
    #[serde(default)]
    pub eta_optimizer: EtaOptimizerMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_threads: Option<usize>,
}

impl Default for RuntimePolicy {
    fn default() -> Self {
        Self {
            deterministic: true,
            eta_tolerance: 1e-5,
            // 50 was too tight for multi-dimensional eta blocks under realistic (non-eta=0)
            // fixed effects and Omega: the damped-Newton conditional-mode search reaches an
            // essentially converged eta well before this in practice, but its terminal
            // gradient-norm creep can take well over 50 iterations to formally clear the
            // 1e-5 tolerance even though the eta and objective have already stopped moving
            // at floating-point precision (observed while validating population fits that
            // jointly estimate Omega and the residual scales, not just the fixed effects).
            eta_max_iterations: 200,
            eta_optimizer: EtaOptimizerMode::DampedNewton,
            num_threads: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelPackage {
    pub schema_version: String,
    pub scientific_model: ScientificModel,
    #[serde(default)]
    pub data_bindings: Vec<DataBindingProfile>,
    #[serde(default)]
    pub capability_requirements: Vec<String>,
    #[serde(default)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

impl ModelPackage {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != MODEL_PACKAGE_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported schema version {}",
                self.schema_version
            )));
        }
        if !self.data_bindings.is_empty() {
            return Err(MantraError::Unsupported(
                "inline model-package data_bindings are deprecated and non-executable; use a standalone mantra.data-binding/v1alpha1 artifact with `mantra bind-data`"
                    .into(),
            ));
        }
        self.scientific_model.validate()
    }
    pub fn compile(&self) -> Result<ExecutableModelPlan> {
        self.validate()?;
        self.scientific_model.compile()
    }
    pub fn semantic_hash(&self) -> Result<String> {
        self.validate()?;
        let bytes = serde_json_canonicalizer::to_vec(&self.scientific_model)
            .map_err(|e| MantraError::Serialization(e.to_string()))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
    pub fn package_hash(&self) -> Result<String> {
        self.validate()?;
        let bytes = serde_json_canonicalizer::to_vec(self)
            .map_err(|e| MantraError::Serialization(e.to_string()))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelMigration {
    pub from_schema: String,
    pub to_schema: String,
    pub records_dropped: usize,
    pub semantic_changes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelLoadResult {
    pub package: ModelPackage,
    pub migration: Option<ModelMigration>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyModelPackage {
    schema_version: String,
    scientific_model: LegacyScientificModel,
    #[serde(default)]
    data_bindings: Vec<DataBindingProfile>,
    #[serde(default)]
    capability_requirements: Vec<String>,
    #[serde(default)]
    extensions: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyScientificModel {
    id: SemanticId,
    route: AdministrationRoute,
    parameters: LegacyPopulationParameters,
    amount_unit: Unit,
    time_unit: Unit,
    concentration_unit: Unit,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyPopulationParameters {
    cl: f64,
    v: f64,
    ka: Option<f64>,
    omega: Vec<Vec<f64>>,
    residual: LegacyResidualError,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum LegacyResidualError {
    Additive { sigma_add: f64 },
    Proportional { sigma_prop: f64 },
    Combined { sigma_add: f64, sigma_prop: f64 },
    LogNormal { sigma_log: f64 },
}

pub fn load_model_package(bytes: &[u8]) -> Result<ModelLoadResult> {
    let value: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| MantraError::Serialization(e.to_string()))?;
    let version = value
        .get("schema_version")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| MantraError::Validation("model package lacks schema_version".into()))?;
    match version {
        MODEL_PACKAGE_SCHEMA => {
            let package: ModelPackage = serde_json::from_value(value)
                .map_err(|e| MantraError::Serialization(e.to_string()))?;
            package.validate()?;
            Ok(ModelLoadResult {
                package,
                migration: None,
            })
        }
        LEGACY_MODEL_PACKAGE_SCHEMA => {
            let legacy: LegacyModelPackage = serde_json::from_value(value)
                .map_err(|e| MantraError::Serialization(e.to_string()))?;
            let package = migrate_legacy(legacy)?;
            Ok(ModelLoadResult {
                package,
                migration: Some(ModelMigration {
                    from_schema: LEGACY_MODEL_PACKAGE_SCHEMA.into(),
                    to_schema: MODEL_PACKAGE_SCHEMA.into(),
                    records_dropped: 0,
                    semantic_changes: Vec::new(),
                }),
            })
        }
        other => Err(MantraError::Validation(format!(
            "unsupported model-package schema {other}"
        ))),
    }
}

fn fixed(id: &str) -> Expression {
    Expression::Fixed {
        id: SemanticId(id.into()),
    }
}
fn random(id: &str) -> Expression {
    Expression::RandomEffect {
        id: SemanticId(id.into()),
    }
}
fn lognormal_individual(fixed_id: &str, eta_id: &str) -> Expression {
    Expression::Multiply {
        args: vec![
            fixed(fixed_id),
            Expression::Exp {
                arg: Box::new(random(eta_id)),
            },
        ],
    }
}

fn migrate_legacy(legacy: LegacyModelPackage) -> Result<ModelPackage> {
    if legacy.schema_version != LEGACY_MODEL_PACKAGE_SCHEMA {
        return Err(MantraError::Validation("legacy schema mismatch".into()));
    }
    let LegacyScientificModel {
        id,
        route,
        parameters,
        amount_unit,
        time_unit,
        concentration_unit,
    } = legacy.scientific_model;
    let volume_symbol = concentration_unit
        .symbol
        .strip_prefix(&format!("{}/", amount_unit.symbol))
        .unwrap_or(concentration_unit.symbol.as_str());
    let volume_unit = Unit::new(volume_symbol)?;
    let clearance_unit = Unit::new(format!("{}/{}", volume_unit.symbol, time_unit.symbol))?;
    let mut population_parameters = vec![
        PopulationParameter {
            id: SemanticId("CL".into()),
            value: parameters.cl,
            unit: clearance_unit.clone(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
        PopulationParameter {
            id: SemanticId("V".into()),
            value: parameters.v,
            unit: volume_unit,
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
    ];
    let mut individuals = vec![
        IndividualParameter {
            id: SemanticId("CL_i".into()),
            unit: clearance_unit,
            expression: lognormal_individual("CL", "ETA_CL"),
        },
        IndividualParameter {
            id: SemanticId("V_i".into()),
            unit: population_parameters[1].unit.clone(),
            expression: lognormal_individual("V", "ETA_V"),
        },
    ];
    let mut eta_ids = vec![SemanticId("ETA_CL".into()), SemanticId("ETA_V".into())];
    let absorption_rate = if let Some(ka) = parameters.ka {
        population_parameters.push(PopulationParameter {
            id: SemanticId("Ka".into()),
            value: ka,
            unit: Unit::new(format!("1/{}", time_unit.symbol))?,
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
        individuals.push(IndividualParameter {
            id: SemanticId("Ka_i".into()),
            unit: population_parameters.last().expect("Ka").unit.clone(),
            expression: lognormal_individual("Ka", "ETA_KA"),
        });
        eta_ids.push(SemanticId("ETA_KA".into()));
        Some(SemanticId("Ka_i".into()))
    } else {
        None
    };
    let likelihood = match parameters.residual {
        LegacyResidualError::Additive { sigma_add } => {
            population_parameters.push(residual_parameter(
                "SIGMA_ADD",
                sigma_add,
                concentration_unit.clone(),
            ));
            ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
            }
        }
        LegacyResidualError::Proportional { sigma_prop } => {
            population_parameters.push(residual_parameter(
                "SIGMA_PROP",
                sigma_prop,
                Unit::new("1")?,
            ));
            ObservationLikelihood::ProportionalNormal {
                sigma_prop: SemanticId("SIGMA_PROP".into()),
            }
        }
        LegacyResidualError::Combined {
            sigma_add,
            sigma_prop,
        } => {
            population_parameters.push(residual_parameter(
                "SIGMA_ADD",
                sigma_add,
                concentration_unit,
            ));
            population_parameters.push(residual_parameter(
                "SIGMA_PROP",
                sigma_prop,
                Unit::new("1")?,
            ));
            ObservationLikelihood::CombinedNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
                sigma_prop: SemanticId("SIGMA_PROP".into()),
            }
        }
        LegacyResidualError::LogNormal { sigma_log } => {
            population_parameters.push(residual_parameter("SIGMA_LOG", sigma_log, Unit::new("1")?));
            ObservationLikelihood::LogNormal {
                sigma_log: SemanticId("SIGMA_LOG".into()),
            }
        }
    };
    let package = ModelPackage {
        schema_version: MODEL_PACKAGE_SCHEMA.into(),
        scientific_model: ScientificModel {
            id,
            parameters: population_parameters,
            random_effects: vec![RandomEffectBlock {
                id: SemanticId("IIV".into()),
                effects: eta_ids,
                covariance: parameters.omega,
            }],
            individual_parameters: individuals,
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: route,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate,
            }],
            endpoints: vec![Endpoint {
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood,
            }],
        },
        data_bindings: legacy.data_bindings,
        capability_requirements: legacy.capability_requirements,
        extensions: legacy.extensions,
    };
    package.validate()?;
    Ok(package)
}

fn residual_parameter(id: &str, value: f64, unit: Unit) -> PopulationParameter {
    PopulationParameter {
        id: SemanticId(id.into()),
        value,
        unit,
        domain: ParameterDomain::Nonnegative,
        role: ParameterRole::Residual,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy_fixture() -> &'static [u8] {
        include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json")
    }

    /// Local central-difference gradient/Hessian oracle, mirroring
    /// `mantra_reference::finite_difference_gradient_hessian`'s stencil exactly — duplicated
    /// (rather than depended on) because `mantra-reference` depends on `mantra-model`, so the
    /// reverse dependency isn't available even as a dev-dependency.
    fn finite_difference_gradient_hessian(
        x: &[f64],
        step: f64,
        f: &dyn Fn(&[f64]) -> f64,
    ) -> (Vec<f64>, Vec<Vec<f64>>) {
        let n = x.len();
        let center = f(x);
        let mut gradient = vec![0.0; n];
        let mut hessian = vec![vec![0.0; n]; n];
        for i in 0..n {
            let h = step * x[i].abs().max(1.0);
            let mut plus = x.to_vec();
            let mut minus = x.to_vec();
            plus[i] += h;
            minus[i] -= h;
            let fp = f(&plus);
            let fm = f(&minus);
            gradient[i] = (fp - fm) / (2.0 * h);
            hessian[i][i] = (fp - 2.0 * center + fm) / (h * h);
            for j in 0..i {
                let hj = step * x[j].abs().max(1.0);
                let mut pp = x.to_vec();
                let mut pm = x.to_vec();
                let mut mp = x.to_vec();
                let mut mm = x.to_vec();
                pp[i] += h;
                pp[j] += hj;
                pm[i] += h;
                pm[j] -= hj;
                mp[i] -= h;
                mp[j] += hj;
                mm[i] -= h;
                mm[j] -= hj;
                let value = (f(&pp) - f(&pm) - f(&mp) + f(&mm)) / (4.0 * h * hj);
                hessian[i][j] = value;
                hessian[j][i] = value;
            }
        }
        (gradient, hessian)
    }

    #[test]
    fn migrates_v1alpha1_without_semantic_loss() {
        let loaded = load_model_package(legacy_fixture()).unwrap();
        let migration = loaded.migration.unwrap();
        assert_eq!(migration.records_dropped, 0);
        assert!(migration.semantic_changes.is_empty());
        let plan = loaded.package.compile().unwrap();
        assert_eq!(
            plan.fixed_parameter_values(),
            vec![("CL".into(), 4.0), ("V".into(), 20.0), ("Ka".into(), 1.2)]
        );
        assert_eq!(plan.eta_dimension(), 3);
    }

    #[test]
    fn migrated_legacy_and_current_packages_have_the_same_semantic_hash() {
        let legacy = load_model_package(legacy_fixture()).unwrap().package;
        let current = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package;
        assert_eq!(legacy.scientific_model, current.scientific_model);
        assert_eq!(
            legacy.semantic_hash().unwrap(),
            current.semantic_hash().unwrap()
        );
    }

    #[test]
    fn detects_individual_expression_cycles() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Individual {
            id: SemanticId("CL_i".into()),
        };
        assert!(package
            .validate()
            .unwrap_err()
            .to_string()
            .contains("cycle"));
    }

    #[test]
    fn transformed_eta_expression_is_executable() {
        let plan = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let values = plan.individual_values(&[0.1, -0.2, 0.3]).unwrap();
        assert!((values.clearance - 4.0 * 0.1_f64.exp()).abs() < 1e-12);
        assert!((values.volume - 20.0 * (-0.2_f64).exp()).abs() < 1e-12);
        assert!((values.absorption_rate.unwrap() - 1.2 * 0.3_f64.exp()).abs() < 1e-12);
    }

    #[test]
    fn compiled_expression_sensitivities_follow_semantic_coordinate_orders() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        package.scientific_model.individual_parameters[1].expression = Expression::Subtract {
            left: Box::new(Expression::Add {
                args: vec![
                    fixed("V"),
                    Expression::Divide {
                        numerator: Box::new(Expression::Individual {
                            id: SemanticId("CL_i".into()),
                        }),
                        denominator: Box::new(Expression::Constant { value: 2.0 }),
                    },
                ],
            }),
            right: Box::new(Expression::Constant { value: 1.0 }),
        };
        let plan = package.compile().unwrap();
        let values = plan
            .differentiated_individual_values(&[0.1, -0.2, 0.3])
            .unwrap();
        let clearance = 4.0 * 0.1_f64.exp();
        assert!((values.clearance.value - clearance).abs() < 1e-12);
        assert_eq!(values.clearance.fixed_log_derivatives.len(), 3);
        assert!((values.clearance.fixed_log_derivatives[0] - clearance).abs() < 1e-12);
        assert_eq!(values.clearance.fixed_log_derivatives[1], 0.0);
        assert!((values.clearance.eta_derivatives[0] - clearance).abs() < 1e-12);

        assert!((values.volume.value - (19.0 + clearance / 2.0)).abs() < 1e-12);
        assert!((values.volume.fixed_log_derivatives[0] - clearance / 2.0).abs() < 1e-12);
        assert!((values.volume.fixed_log_derivatives[1] - 20.0).abs() < 1e-12);
        assert!((values.volume.eta_derivatives[0] - clearance / 2.0).abs() < 1e-12);
        assert_eq!(values.volume.eta_derivatives[1], 0.0);
    }

    #[test]
    fn second_order_individual_sensitivities_match_hand_derived_eta_hessian() {
        // Same fixture as `compiled_expression_sensitivities_follow_semantic_coordinate_orders`:
        // CL_i = CL * exp(eta_CL) (only depends on eta[0]), V_i = V + CL_i/2 - 1.
        // Both are elementary enough to hand-differentiate twice as a closed-form oracle,
        // independent of the generic `SecondOrderDual` evaluator under test.
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        package.scientific_model.individual_parameters[1].expression = Expression::Subtract {
            left: Box::new(Expression::Add {
                args: vec![
                    fixed("V"),
                    Expression::Divide {
                        numerator: Box::new(Expression::Individual {
                            id: SemanticId("CL_i".into()),
                        }),
                        denominator: Box::new(Expression::Constant { value: 2.0 }),
                    },
                ],
            }),
            right: Box::new(Expression::Constant { value: 1.0 }),
        };
        let plan = package.compile().unwrap();
        let eta = [0.1, -0.2, 0.3];
        let values = plan.second_order_individual_values(&eta).unwrap();

        let clearance = 4.0 * eta[0].exp();
        assert!((values.clearance.value - clearance).abs() < 1e-12);
        assert_eq!(values.clearance.eta_gradient.len(), 3);
        assert!((values.clearance.eta_gradient[0] - clearance).abs() < 1e-12);
        assert_eq!(values.clearance.eta_gradient[1], 0.0);
        assert_eq!(values.clearance.eta_gradient[2], 0.0);
        // d^2(CL*exp(eta0))/d(eta0)^2 = CL*exp(eta0) = clearance; every cross/other term is zero.
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == 0 && j == 0 { clearance } else { 0.0 };
                assert!(
                    (values.clearance.eta_hessian[i][j] - expected).abs() < 1e-12,
                    "clearance hessian[{i}][{j}] = {}, expected {expected}",
                    values.clearance.eta_hessian[i][j]
                );
            }
        }

        assert!((values.volume.value - (19.0 + clearance / 2.0)).abs() < 1e-12);
        assert!((values.volume.eta_gradient[0] - clearance / 2.0).abs() < 1e-12);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == 0 && j == 0 {
                    clearance / 2.0
                } else {
                    0.0
                };
                assert!(
                    (values.volume.eta_hessian[i][j] - expected).abs() < 1e-12,
                    "volume hessian[{i}][{j}] = {}, expected {expected}",
                    values.volume.eta_hessian[i][j]
                );
            }
        }
    }

    #[test]
    fn joint_second_order_individual_values_decomposes_into_first_and_eta_only_second_order() {
        // Same escalated fixture as `second_order_individual_sensitivities_match_hand_derived_eta_hessian`:
        // CL_i = CL * exp(eta_CL), V_i = V + CL_i/2 - 1. Rather than re-deriving a closed form for
        // the joint [fixed_log; eta] Hessian by hand, this cross-checks the joint evaluator against
        // the two narrower, already-validated evaluators it must agree with by construction: its
        // value and first-order slices must match `differentiated_individual_values`, and its
        // eta-eta Hessian block must match `second_order_individual_values`'s eta-only Hessian.
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        package.scientific_model.individual_parameters[1].expression = Expression::Subtract {
            left: Box::new(Expression::Add {
                args: vec![
                    fixed("V"),
                    Expression::Divide {
                        numerator: Box::new(Expression::Individual {
                            id: SemanticId("CL_i".into()),
                        }),
                        denominator: Box::new(Expression::Constant { value: 2.0 }),
                    },
                ],
            }),
            right: Box::new(Expression::Constant { value: 1.0 }),
        };
        let plan = package.compile().unwrap();
        let eta = [0.1, -0.2, 0.3];
        let p = plan.fixed_parameter_ids.len();
        let q = eta.len();

        let differentiated = plan.differentiated_individual_values(&eta).unwrap();
        let second_order = plan.second_order_individual_values(&eta).unwrap();
        let joint = plan.joint_second_order_individual_values(&eta).unwrap();

        let check = |joint_value: &JointSecondOrderIndividualValue,
                     differentiated_value: &DifferentiatedValue,
                     second_order_value: &SecondOrderIndividualValue,
                     name: &str| {
            assert!(
                (joint_value.value - differentiated_value.value).abs() < 1e-12,
                "{name}: value mismatch"
            );
            assert_eq!(joint_value.gradient.len(), p + q);
            for i in 0..p {
                assert!(
                    (joint_value.gradient[i] - differentiated_value.fixed_log_derivatives[i]).abs()
                        < 1e-10,
                    "{name}: fixed gradient[{i}] = {}, differentiated = {}",
                    joint_value.gradient[i],
                    differentiated_value.fixed_log_derivatives[i]
                );
            }
            for k in 0..q {
                assert!(
                    (joint_value.gradient[p + k] - differentiated_value.eta_derivatives[k]).abs()
                        < 1e-10,
                    "{name}: eta gradient[{k}] mismatch vs differentiated"
                );
                assert!(
                    (joint_value.gradient[p + k] - second_order_value.eta_gradient[k]).abs()
                        < 1e-10,
                    "{name}: eta gradient[{k}] mismatch vs second_order"
                );
                for l in 0..q {
                    assert!(
                        (joint_value.hessian[p + k][p + l] - second_order_value.eta_hessian[k][l])
                            .abs()
                            < 1e-10,
                        "{name}: eta-eta hessian[{k}][{l}] = {}, second_order = {}",
                        joint_value.hessian[p + k][p + l],
                        second_order_value.eta_hessian[k][l]
                    );
                }
            }
        };
        check(
            &joint.clearance,
            &differentiated.clearance,
            &second_order.clearance,
            "clearance",
        );
        check(
            &joint.volume,
            &differentiated.volume,
            &second_order.volume,
            "volume",
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn joint_second_order_individual_values_matches_finite_differences() {
        // Independent FD oracle over the full joint [fixed_log; eta] coordinate, complementing
        // the structural decomposition check above (which only pins down the fixed-only and
        // eta-only sub-blocks, not the fixed/eta cross Hessian).
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        let plan = package.compile().unwrap();
        let p = plan.fixed_parameter_ids.len();
        let eta = [0.1, -0.2, 0.3];
        let q = eta.len();
        let n = p + q;

        let fixed_log0: Vec<f64> = plan.fixed_log_coordinates();
        let objective = |x: &[f64]| -> f64 {
            let (fixed_log, eta) = x.split_at(p);
            let perturbed = plan.with_fixed_log_coordinates(fixed_log).unwrap();
            perturbed
                .joint_second_order_individual_values(eta)
                .unwrap()
                .clearance
                .value
        };
        let mut x0 = fixed_log0.clone();
        x0.extend_from_slice(&eta);
        let (fd_gradient, fd_hessian) = finite_difference_gradient_hessian(&x0, 1e-4, &objective);

        let joint = plan
            .joint_second_order_individual_values(&eta)
            .unwrap()
            .clearance;
        for i in 0..n {
            assert!(
                (joint.gradient[i] - fd_gradient[i]).abs() < 1e-5 * fd_gradient[i].abs().max(1.0),
                "gradient[{i}] = {}, fd = {}",
                joint.gradient[i],
                fd_gradient[i]
            );
            for j in 0..n {
                assert!(
                    (joint.hessian[i][j] - fd_hessian[i][j]).abs()
                        < 1e-3 * fd_hessian[i][j].abs().max(1.0),
                    "hessian[{i}][{j}] = {}, fd = {}",
                    joint.hessian[i][j],
                    fd_hessian[i][j]
                );
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn joint_higher_order_individual_values_matches_second_order_at_orders_zero_one_two() {
        // Regression/structural check (mirrors `joint_second_order_individual_values_decomposes_into_first_and_eta_only_second_order`):
        // `HigherOrderDual`'s value/gradient/Hessian must agree bit-for-bit with the already-shipped,
        // already-validated `SecondOrderDual` result — the new fourth-order machinery must not
        // silently perturb the orders `#25` already closed.
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        let plan = package.compile().unwrap();
        let eta = [0.1, -0.2, 0.3];
        let p = plan.fixed_parameter_ids.len();
        let q = eta.len();
        let n = p + q;

        let joint2 = plan.joint_second_order_individual_values(&eta).unwrap();
        let higher = plan.joint_higher_order_individual_values(&eta).unwrap();

        let check = |higher_value: &HigherOrderDual,
                     joint2_value: &JointSecondOrderIndividualValue| {
            assert!((higher_value.value - joint2_value.value).abs() < 1e-12);
            for i in 0..n {
                assert!(
                    (higher_value.d1[i] - joint2_value.gradient[i]).abs() < 1e-10,
                    "d1[{i}]={}, second_order gradient={}",
                    higher_value.d1[i],
                    joint2_value.gradient[i]
                );
                for j in 0..n {
                    assert!(
                        (higher_value.d2[i][j] - joint2_value.hessian[i][j]).abs() < 1e-10,
                        "d2[{i}][{j}]={}, second_order hessian={}",
                        higher_value.d2[i][j],
                        joint2_value.hessian[i][j]
                    );
                }
            }
        };
        check(&higher.clearance, &joint2.clearance);
        check(&higher.volume, &joint2.volume);
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn joint_higher_order_individual_values_third_derivative_matches_finite_differences() {
        // Independent FD oracle on the *third*-order tensor, complementing the order-0/1/2
        // regression check above. Uses the same nonlinear (non-quadratic-in-log) expression as
        // `joint_second_order_individual_values_matches_finite_differences` so the third
        // derivative is genuinely nonzero, not a trivial identity.
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Exp {
            arg: Box::new(Expression::Add {
                args: vec![
                    Expression::Log {
                        arg: Box::new(fixed("CL")),
                    },
                    random("ETA_CL"),
                ],
            }),
        };
        let plan = package.compile().unwrap();
        let p = plan.fixed_parameter_ids.len();
        let eta = [0.1, -0.2, 0.3];
        let q = eta.len();
        let n = p + q;

        let fixed_log0: Vec<f64> = plan.fixed_log_coordinates();
        let value_at = |x: &[f64]| -> f64 {
            let (fixed_log, eta) = x.split_at(p);
            let perturbed = plan.with_fixed_log_coordinates(fixed_log).unwrap();
            perturbed
                .joint_higher_order_individual_values(eta)
                .unwrap()
                .clearance
                .value
        };
        let mut x0 = fixed_log0.clone();
        x0.extend_from_slice(&eta);

        let higher = plan
            .joint_higher_order_individual_values(&eta)
            .unwrap()
            .clearance;

        // Third mixed partial via an 8-point central-difference stencil, for a spread of index
        // triples (full n^3 would be redundant given the Clairaut symmetry already validated at
        // the arithmetic-core level in `higher_order_dual`).
        let h = 2e-3;
        let third_fd = |i: usize, j: usize, k: usize| -> f64 {
            let mut total = 0.0;
            for si in [-1.0, 1.0] {
                for sj in [-1.0, 1.0] {
                    for sk in [-1.0, 1.0] {
                        let mut x = x0.clone();
                        x[i] += si * h;
                        x[j] += sj * h;
                        x[k] += sk * h;
                        total += si * sj * sk * value_at(&x);
                    }
                }
            }
            total / (8.0 * h * h * h)
        };
        for &(i, j, k) in &[
            (0, 0, 0),
            (0, p, p),
            (p, p, p),
            (0, p, p + 1),
            (p, p + 1, p + 2),
        ] {
            if i >= n || j >= n || k >= n {
                continue;
            }
            let fd = third_fd(i, j, k);
            assert!(
                (higher.d3[i][j][k] - fd).abs() < 1e-2 * fd.abs().max(1.0),
                "d3[{i}][{j}][{k}]={}, fd={fd}",
                higher.d3[i][j][k]
            );
        }
    }

    #[test]
    fn rejects_unresolved_and_duplicate_ids() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.parameters[1].id =
            package.scientific_model.parameters[0].id.clone();
        assert!(package.validate().is_err());
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = fixed("UNKNOWN");
        assert!(package.validate().is_err());
    }

    #[test]
    fn rejects_bad_expression_arity_covariance_and_log_domain() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Add {
            args: vec![fixed("CL")],
        };
        assert!(package.validate().is_err());

        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.random_effects[0].covariance.pop();
        assert!(package.validate().is_err());

        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package.scientific_model.individual_parameters[0].expression = Expression::Log {
            arg: Box::new(Expression::Constant { value: -1.0 }),
        };
        assert!(package.validate().is_err());
    }

    #[test]
    fn unsupported_composition_and_route_mismatches_fail_explicitly() {
        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        package
            .scientific_model
            .components
            .push(package.scientific_model.components[0].clone());
        assert!(matches!(
            package.validate(),
            Err(MantraError::Unsupported(_))
        ));

        let mut package = load_model_package(legacy_fixture()).unwrap().package;
        let StructuralComponent::OneCompartmentLinear { administration, .. } =
            &mut package.scientific_model.components[0];
        *administration = AdministrationRoute::IvBolus;
        assert!(package.validate().is_err());
    }

    #[test]
    fn loader_rejects_unknown_fields_and_versions() {
        let mut value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        value["scientific_model"]["unexpected"] = serde_json::json!(true);
        assert!(load_model_package(&serde_json::to_vec(&value).unwrap()).is_err());
        value["scientific_model"]
            .as_object_mut()
            .unwrap()
            .remove("unexpected");
        value["schema_version"] = serde_json::json!("mantra.model-package/v99");
        assert!(load_model_package(&serde_json::to_vec(&value).unwrap()).is_err());
    }

    #[test]
    fn rejects_deprecated_inline_data_bindings_without_changing_empty_binding_hashes() {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
        let package = load_model_package(bytes).unwrap().package;
        let empty_hash = package.semantic_hash().unwrap();
        let mut value: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        value["data_bindings"] = serde_json::json!([{
            "id": "legacy-inline",
            "subject": "ID",
            "time": "TIME",
            "event": "EVID",
            "amount": "AMT",
            "observation": "DV"
        }]);
        let error = load_model_package(&serde_json::to_vec(&value).unwrap())
            .unwrap_err()
            .to_string();
        assert!(error.contains("standalone mantra.data-binding/v1alpha1"));
        assert_eq!(empty_hash, package.semantic_hash().unwrap());
    }

    #[test]
    fn residual_parameter_ids_follow_the_endpoint_likelihood_field_order() {
        let plan = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        assert_eq!(
            plan.residual_parameter_ids(),
            vec![
                SemanticId("SIGMA_ADD".into()),
                SemanticId("SIGMA_PROP".into())
            ]
        );
        assert_eq!(
            plan.residual_parameter_values(),
            vec![("SIGMA_ADD".into(), 0.05), ("SIGMA_PROP".into(), 0.1)]
        );
    }

    #[test]
    fn residual_log_coordinates_round_trip_and_reject_dimension_mismatch() {
        let plan = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let coordinates = plan.residual_log_coordinates();
        assert_eq!(coordinates.len(), 2);
        let updated = plan
            .with_residual_log_coordinates(&[0.2_f64.ln(), 0.3_f64.ln()])
            .unwrap();
        assert_eq!(
            updated.residual_parameter_values(),
            vec![("SIGMA_ADD".into(), 0.2), ("SIGMA_PROP".into(), 0.3)]
        );
        assert!(plan.with_residual_log_coordinates(&[0.0]).is_err());
    }

    #[test]
    fn with_omega_replaces_the_random_effect_block_and_revalidates_it() {
        let plan = load_model_package(legacy_fixture())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let updated = plan
            .with_omega(&[
                vec![0.2, 0.0, 0.0],
                vec![0.0, 0.25, 0.0],
                vec![0.0, 0.0, 0.3],
            ])
            .unwrap();
        assert_eq!(updated.omega[1][1], 0.25);
        assert_eq!(updated.model.random_effects[0].covariance[1][1], 0.25);
        // Wrong dimension is rejected before compile() ever sees a malformed block.
        assert!(plan.with_omega(&[vec![0.2, 0.0], vec![0.0, 0.25]]).is_err());
        // Not-SPD (broken symmetry/positive-definiteness) is rejected by the same `compile()`
        // validation every other mutator goes through.
        assert!(plan
            .with_omega(&[
                vec![0.2, 0.0, 0.0],
                vec![0.0, -0.25, 0.0],
                vec![0.0, 0.0, 0.3],
            ])
            .is_err());
    }
}
