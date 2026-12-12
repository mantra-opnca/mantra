//! `mantra.qsp-protocol/v1alpha1`: the experiments a mechanistic model is tested against, apart
//! from the model package (issue #329, `docs/qsp.md`).

use mantra_data::{CanonicalEventUnits, CovariateDeclaration, DoseAdministration, SeriesValue};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const PROTOCOL_SCHEMA: &str = "mantra.qsp-protocol/v1alpha1";

/// A set of experiments: each one experimental system under a named condition, perturbed by
/// declared interventions. Independent of any model package, so one model can be tested against
/// several protocols.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QspProtocol {
    pub schema_version: String,
    /// The protocol's own id.
    pub id: String,
    pub context_of_use: ContextOfUse,
    /// The units every time, dose amount and concentration of the protocol and its
    /// measurements is in. They are checked against the model's own (UCUM, by dimension and
    /// scale), never converted.
    pub units: CanonicalEventUnits,
    /// The covariates a condition sets: each a declared time-invariant value the model reads
    /// through its expressions. A condition is nothing else.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<CovariateDeclaration>,
    pub conditions: Vec<Condition>,
    pub experiments: Vec<Experiment>,
}

/// What the protocol is for. It is provenance: it records a question and the outputs meant to
/// answer it, never an assertion of model credibility or a regulatory qualification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContextOfUse {
    /// The question the protocol serves.
    pub question: String,
    /// The outputs meant to answer it.
    pub intended_outputs: Vec<String>,
    /// The decision the answer informs, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<String>,
}

/// A named condition: a value for every declared covariate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Condition {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The value of each declared covariate under this condition, by covariate id: a number in
    /// the covariate's declared unit, or one of its declared levels.
    pub values: BTreeMap<String, SeriesValue>,
}

/// Which records of an experiment enter an objective.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// Its records enter the calibration objective.
    Calibration,
    /// Its records never enter an objective: it is simulated and reported as held-out protocol
    /// prediction.
    Validation,
}

/// Where an experiment's state begins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum InitialStatePolicy {
    /// The model's declared `initial_state`, evaluated at the experiment's state start under its
    /// condition.
    Declared,
    /// A solved steady state before the experiment starts. Not provided yet (issue #329, slice
    /// 3): refused by name.
    Equilibrated,
}

/// One experiment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Experiment {
    /// Unique among the protocol's experiments; never contains `#`, which joins an experiment
    /// and a replicate into a subject id.
    pub id: String,
    pub condition: String,
    pub split: Split,
    pub initial_state: InitialStatePolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// What is done to the system, in time order or with an explicit `order` at a shared time.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interventions: Vec<Intervention>,
    /// The outputs the protocol intends to report for this experiment: what `mantra qsp simulate`
    /// writes. Measurements may be at other times.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<OutputRequest>,
}

/// One intervention: an action at a time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Intervention {
    pub time: f64,
    /// Required where two state actions share a time: reset-then-dose and dose-then-reset are
    /// different states, and the event compiler refuses an ambiguous pair by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<i32>,
    pub action: Action,
}

/// The state actions an intervention may be: exactly the event document's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    /// A dose, with its route; the model's route table decides whether it accepts it.
    Dose {
        administration: DoseAdministration,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        amount: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rate: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lag: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bioavailability: Option<f64>,
    },
    /// Named compartments (empty: every one) back to their declared initial amounts.
    Reset {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        compartments: Vec<String>,
    },
    /// Where the experiment's state begins. At most one, at or before every other record.
    StateStart,
}

/// The outputs to report for an experiment: an endpoint at declared times.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputRequest {
    pub endpoint: String,
    pub times: Vec<f64>,
}

impl QspProtocol {
    /// Self-checks that need no model: schema, unique ids, references, condition completeness.
    /// Each refusal names what it refuses.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != PROTOCOL_SCHEMA {
            return Err(MantraError::Validation(format!(
                "unsupported QSP protocol schema {} (expected {PROTOCOL_SCHEMA})",
                self.schema_version
            )));
        }
        nonblank(&self.id, "the protocol id")?;
        if self.context_of_use.question.trim().is_empty() {
            return Err(MantraError::Validation(
                "the protocol's context of use states no question".into(),
            ));
        }
        if self.context_of_use.intended_outputs.is_empty() {
            return Err(MantraError::Validation(
                "the protocol's context of use names no intended output".into(),
            ));
        }
        let declared: BTreeSet<&str> = self.covariates.iter().map(|c| c.id.as_str()).collect();
        if declared.len() != self.covariates.len() {
            return Err(MantraError::Validation(
                "the protocol declares a covariate twice".into(),
            ));
        }
        let mut conditions = BTreeSet::new();
        for condition in &self.conditions {
            nonblank(&condition.id, "a condition id")?;
            if !conditions.insert(condition.id.as_str()) {
                return Err(MantraError::Validation(format!(
                    "condition {} is declared twice",
                    condition.id
                )));
            }
            for covariate in &declared {
                if !condition.values.contains_key(*covariate) {
                    return Err(MantraError::Validation(format!(
                        "condition {} sets no value of covariate {covariate}: a condition sets \
                         every declared covariate",
                        condition.id
                    )));
                }
            }
            for covariate in condition.values.keys() {
                if !declared.contains(covariate.as_str()) {
                    return Err(MantraError::Validation(format!(
                        "condition {} sets covariate {covariate}, which the protocol does not \
                         declare",
                        condition.id
                    )));
                }
            }
        }
        if self.experiments.is_empty() {
            return Err(MantraError::Validation(
                "the protocol declares no experiment".into(),
            ));
        }
        let mut experiments = BTreeSet::new();
        for experiment in &self.experiments {
            nonblank(&experiment.id, "an experiment id")?;
            if experiment.id.contains('#') {
                return Err(MantraError::Validation(format!(
                    "experiment id {} contains `#`, which joins an experiment and a replicate \
                     into a subject id",
                    experiment.id
                )));
            }
            if !experiments.insert(experiment.id.as_str()) {
                return Err(MantraError::Validation(format!(
                    "experiment {} is declared twice",
                    experiment.id
                )));
            }
            if !conditions.contains(experiment.condition.as_str()) {
                return Err(MantraError::Validation(format!(
                    "experiment {} names condition {}, which the protocol does not declare",
                    experiment.id, experiment.condition
                )));
            }
            if experiment.initial_state == InitialStatePolicy::Equilibrated {
                return Err(MantraError::Unsupported(format!(
                    "experiment {} asks for an equilibrated initial state, which is not provided \
                     yet (issue #329, slice 3); declare the initial state in the model",
                    experiment.id
                )));
            }
            for intervention in &experiment.interventions {
                if !intervention.time.is_finite() {
                    return Err(MantraError::Validation(format!(
                        "experiment {} has an intervention at a non-finite time",
                        experiment.id
                    )));
                }
            }
            for output in &experiment.outputs {
                if output.times.iter().any(|t| !t.is_finite()) {
                    return Err(MantraError::Validation(format!(
                        "experiment {} requests endpoint {} at a non-finite time",
                        experiment.id, output.endpoint
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn experiment(&self, id: &str) -> Option<&Experiment> {
        self.experiments.iter().find(|e| e.id == id)
    }

    pub fn condition(&self, id: &str) -> Option<&Condition> {
        self.conditions.iter().find(|c| c.id == id)
    }
}

pub(crate) fn nonblank(value: &str, what: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(MantraError::Validation(format!("{what} is empty")));
    }
    Ok(())
}
