//! `mantra.pbpk-analysis-request/v1alpha1`: a calibration of a compiled PBPK package against
//! measurements of a protocol's arms (issue #342, slice 1). The request names its objective from
//! the ones `mantra-qsp` declares (`DeterministicMechanisticLikelihood` or
//! `WeightedResidualCost`); nothing else is accepted, and the fit itself is `mantra_qsp::fit`
//! unchanged, so every marginal-fit reader refuses its result by the objective's name as it does
//! a QSP fit's. The parameters estimated are named; every other population parameter is held at
//! the compiled value.

use crate::compile::Compiled;
use crate::compound::check_id;
use crate::refuse;
use mantra_model::held::{HeldParameterRequest, HeldTarget};
use mantra_qsp::request::{
    Dependence, FailurePolicy, ObjectiveDeclaration, QspCalibrationRequest,
    CALIBRATION_REQUEST_SCHEMA,
};
use mantra_types::{Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const ANALYSIS_REQUEST_SCHEMA: &str = "mantra.pbpk-analysis-request/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PbpkAnalysisRequest {
    pub schema_version: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The declared objective, one of `mantra-qsp`'s.
    pub objective: ObjectiveDeclaration,
    /// The compiled population parameters estimated (`<compound>_CLINT`, `<compound>_KP_liver`,
    /// ...); every other is held at its compiled value.
    pub estimated: Vec<String>,
    /// The local optimizer, by its catalog name.
    pub optimizer: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<usize>,
    /// `WeightedResidualCost` only: the declared stop test of its trust region.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_decrease_tolerance: Option<f64>,
}

impl PbpkAnalysisRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != ANALYSIS_REQUEST_SCHEMA {
            return Err(refuse(format!(
                "analysis request `{}`: schema_version `{}` is not `{ANALYSIS_REQUEST_SCHEMA}`",
                self.id, self.schema_version
            )));
        }
        check_id(&self.id, "analysis request")?;
        if self.estimated.is_empty() {
            return Err(refuse(format!(
                "analysis request `{}`: no parameter is estimated",
                self.id
            )));
        }
        let mut seen = BTreeSet::new();
        for id in &self.estimated {
            if !seen.insert(id) {
                return Err(refuse(format!(
                    "analysis request `{}`: `{id}` is estimated twice",
                    self.id
                )));
            }
        }
        if self.optimizer.trim().is_empty() {
            return Err(refuse(format!(
                "analysis request `{}`: optimizer is blank",
                self.id
            )));
        }
        if matches!(self.max_iterations, Some(0)) {
            return Err(refuse(format!(
                "analysis request `{}`: max_iterations is zero",
                self.id
            )));
        }
        Ok(())
    }

    /// The request as a `mantra.qsp-calibration-request` over `compiled`'s parameters: every
    /// population parameter not estimated is held. An estimated id the package does not declare
    /// is refused by name.
    pub fn to_calibration_request(&self, compiled: &Compiled) -> Result<QspCalibrationRequest> {
        self.validate()?;
        let parameters: Vec<&SemanticId> = compiled
            .package
            .scientific_model
            .parameters
            .iter()
            .map(|p| &p.id)
            .collect();
        for id in &self.estimated {
            if !parameters.iter().any(|p| &p.0 == id) {
                return Err(refuse(format!(
                    "analysis request `{}`: estimated parameter `{id}` is not a population \
                     parameter of the compiled package (it declares: {})",
                    self.id,
                    parameters
                        .iter()
                        .map(|p| p.0.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
        }
        let held: Vec<HeldTarget> = parameters
            .iter()
            .filter(|p| !self.estimated.contains(&p.0))
            .map(|p| HeldTarget::Parameter { id: (*p).clone() })
            .collect();
        Ok(QspCalibrationRequest {
            schema_version: CALIBRATION_REQUEST_SCHEMA.into(),
            digests: None,
            objective: self.objective.clone(),
            held: (!held.is_empty()).then(|| HeldParameterRequest::new(held)),
            dependence: Dependence::IndependentRecords,
            failure_policy: FailurePolicy::RefuseTrial,
            optimizer: self.optimizer.clone(),
            max_iterations: self.max_iterations,
            predicted_decrease_tolerance: self.predicted_decrease_tolerance,
            trust_region_step: Default::default(),
            global_search: None,
        })
    }
}
