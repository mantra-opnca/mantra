//! Typed scientific model and portable package contracts.

use mantra_types::{MantraError, Result, SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const MODEL_PACKAGE_SCHEMA: &str = "mantra.model-package/v1alpha1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AdministrationRoute {
    IvBolus,
    Infusion,
    OralFirstOrder,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResidualError {
    Additive { sigma_add: f64 },
    Proportional { sigma_prop: f64 },
    Combined { sigma_add: f64, sigma_prop: f64 },
    LogNormal { sigma_log: f64 },
}

impl ResidualError {
    pub fn validate(&self) -> Result<()> {
        let valid = match self {
            Self::Additive { sigma_add } => sigma_add.is_finite() && *sigma_add > 0.0,
            Self::Proportional { sigma_prop } => sigma_prop.is_finite() && *sigma_prop > 0.0,
            Self::Combined {
                sigma_add,
                sigma_prop,
            } => {
                sigma_add.is_finite()
                    && sigma_prop.is_finite()
                    && *sigma_add >= 0.0
                    && *sigma_prop >= 0.0
                    && (*sigma_add > 0.0 || *sigma_prop > 0.0)
            }
            Self::LogNormal { sigma_log } => sigma_log.is_finite() && *sigma_log > 0.0,
        };
        if valid {
            Ok(())
        } else {
            Err(MantraError::Validation(
                "residual-error scales must be finite and positive in combination".into(),
            ))
        }
    }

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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationParameters {
    pub cl: f64,
    pub v: f64,
    pub ka: Option<f64>,
    /// Dense covariance in eta order `[eta_cl, eta_v, eta_ka?]`.
    pub omega: Vec<Vec<f64>>,
    pub residual: ResidualError,
}

impl PopulationParameters {
    pub fn eta_dimension(&self) -> usize {
        if self.ka.is_some() {
            3
        } else {
            2
        }
    }

    pub fn validate(&self, route: AdministrationRoute) -> Result<()> {
        for (name, value) in [("CL", self.cl), ("V", self.v)] {
            if !value.is_finite() || value <= 0.0 {
                return Err(MantraError::Validation(format!(
                    "{name} must be positive and finite"
                )));
            }
        }
        match (route, self.ka) {
            (AdministrationRoute::OralFirstOrder, Some(ka)) if ka.is_finite() && ka > 0.0 => {}
            (AdministrationRoute::OralFirstOrder, _) => {
                return Err(MantraError::Validation(
                    "oral models require positive finite Ka".into(),
                ));
            }
            (_, Some(_)) => {
                return Err(MantraError::Validation(
                    "Ka is only valid for oral_first_order models".into(),
                ));
            }
            _ => {}
        }
        let q = self.eta_dimension();
        if self.omega.len() != q || self.omega.iter().any(|row| row.len() != q) {
            return Err(MantraError::Validation(format!(
                "Omega must be a {q}x{q} matrix"
            )));
        }
        for i in 0..q {
            for j in 0..q {
                if !self.omega[i][j].is_finite()
                    || (self.omega[i][j] - self.omega[j][i]).abs() > 1e-12
                {
                    return Err(MantraError::Validation(
                        "Omega must be finite and symmetric".into(),
                    ));
                }
            }
        }
        cholesky(&self.omega)?;
        self.residual.validate()
    }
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScientificModel {
    pub id: SemanticId,
    pub route: AdministrationRoute,
    pub parameters: PopulationParameters,
    pub amount_unit: Unit,
    pub time_unit: Unit,
    pub concentration_unit: Unit,
}

impl ScientificModel {
    pub fn validate(&self) -> Result<()> {
        self.parameters.validate(self.route)
    }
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuntimePolicy {
    pub deterministic: bool,
    pub eta_tolerance: f64,
    pub eta_max_iterations: usize,
    pub finite_difference_step: f64,
}

impl Default for RuntimePolicy {
    fn default() -> Self {
        Self {
            deterministic: true,
            eta_tolerance: 1e-5,
            eta_max_iterations: 50,
            finite_difference_step: 1e-4,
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
        self.scientific_model.validate()
    }

    pub fn semantic_hash(&self) -> Result<String> {
        self.validate()?;
        let bytes = serde_json_canonicalizer::to_vec(&self.scientific_model)
            .map_err(|error| MantraError::Serialization(error.to_string()))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    pub fn package_hash(&self) -> Result<String> {
        self.validate()?;
        let bytes = serde_json_canonicalizer::to_vec(self)
            .map_err(|error| MantraError::Serialization(error.to_string()))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    pub fn oral_package() -> ModelPackage {
        ModelPackage {
            schema_version: MODEL_PACKAGE_SCHEMA.into(),
            scientific_model: ScientificModel {
                id: SemanticId("one-comp-oral".into()),
                route: AdministrationRoute::OralFirstOrder,
                parameters: PopulationParameters {
                    cl: 4.0,
                    v: 20.0,
                    ka: Some(1.2),
                    omega: vec![
                        vec![0.1, 0.01, 0.0],
                        vec![0.01, 0.08, 0.0],
                        vec![0.0, 0.0, 0.2],
                    ],
                    residual: ResidualError::Combined {
                        sigma_add: 0.01,
                        sigma_prop: 0.1,
                    },
                },
                amount_unit: Unit::new("mg").unwrap(),
                time_unit: Unit::new("h").unwrap(),
                concentration_unit: Unit::new("mg/L").unwrap(),
            },
            data_bindings: vec![],
            capability_requirements: vec!["pk.one_compartment".into()],
            extensions: BTreeMap::new(),
        }
    }

    #[test]
    fn scientific_hash_is_stable_across_rebinding() {
        let a = oral_package();
        let mut b = a.clone();
        assert_eq!(a.semantic_hash().unwrap(), b.semantic_hash().unwrap());
        b.data_bindings.push(DataBindingProfile {
            id: SemanticId("default".into()),
            subject: "ID".into(),
            time: "TIME".into(),
            event: "EVID".into(),
            amount: "AMT".into(),
            observation: "DV".into(),
            mappings: BTreeMap::new(),
        });
        assert_eq!(a.semantic_hash().unwrap(), b.semantic_hash().unwrap());
        assert_ne!(a.package_hash().unwrap(), b.package_hash().unwrap());
    }

    #[test]
    fn rejects_non_spd_omega() {
        let mut package = oral_package();
        package.scientific_model.parameters.omega[1][1] = -1.0;
        assert!(package.validate().is_err());
    }

    #[test]
    fn semantic_hash_changes_only_with_scientific_model_content() {
        let original = oral_package();
        let mut transport_changes = original.clone();
        transport_changes
            .capability_requirements
            .push("adapter.extra".into());
        transport_changes.extensions.insert(
            "vendor.example".into(),
            serde_json::json!({"enabled": true}),
        );
        assert_eq!(
            original.semantic_hash().unwrap(),
            transport_changes.semantic_hash().unwrap()
        );

        let mut scientific_change = original.clone();
        scientific_change.scientific_model.parameters.cl = 4.1;
        assert_ne!(
            original.semantic_hash().unwrap(),
            scientific_change.semantic_hash().unwrap()
        );
    }

    #[test]
    fn analysis_request_and_runtime_policy_are_not_semantic_hash_inputs() {
        let package = oral_package();
        let hash = package.semantic_hash().unwrap();
        let mut request = AnalysisRequest {
            task: "geometry".into(),
            objective: Some("LaplaceContinuous".into()),
            information_kind: Some("individual_expected_fim_at_eta_zero".into()),
        };
        let mut policy = RuntimePolicy::default();
        request.task = "fit".into();
        policy.eta_tolerance = 1e-8;
        assert_eq!(hash, package.semantic_hash().unwrap());
        assert_eq!(request.task, "fit");
        assert_eq!(policy.eta_tolerance, 1e-8);
    }

    #[test]
    fn rfc8785_shared_golden_vector() {
        let vector: Value =
            serde_json::from_str(include_str!("../../../fixtures/canonical-json.golden.json"))
                .unwrap();
        let bytes = serde_json_canonicalizer::to_vec(&vector["input"]).unwrap();
        assert_eq!(
            String::from_utf8(bytes.clone()).unwrap(),
            vector["canonical"]
        );
        assert_eq!(format!("{:x}", Sha256::digest(bytes)), vector["sha256"]);
    }

    #[test]
    fn canonical_hash_is_invariant_to_json_key_order_and_formatting() {
        let compact = serde_json::to_string(&oral_package()).unwrap();
        let mut value: Value = serde_json::from_str(&compact).unwrap();
        let object = value.as_object_mut().unwrap();
        let schema_version = object.remove("schema_version").unwrap();
        object.insert("schema_version".into(), schema_version);
        let reordered = serde_json::to_string_pretty(&value).unwrap();
        let left: ModelPackage = serde_json::from_str(&compact).unwrap();
        let right: ModelPackage = serde_json::from_str(&reordered).unwrap();
        assert_eq!(
            left.semantic_hash().unwrap(),
            right.semantic_hash().unwrap()
        );
        assert_eq!(left.package_hash().unwrap(), right.package_hash().unwrap());
    }
}
