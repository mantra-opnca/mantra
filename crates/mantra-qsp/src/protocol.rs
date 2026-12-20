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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum InitialStatePolicy {
    /// The model's declared `initial_state`, evaluated at the experiment's state start under its
    /// condition.
    Declared,
    /// The state the system reaches under the experiment's condition with no intervention, before
    /// the experiment starts (issue #329, slice 3): see [`Equilibration`].
    Equilibrated(Equilibration),
}

/// How an equilibrated state is reached and checked. Every number is declared; none is defaulted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Equilibration {
    pub method: EquilibrationMethod,
    /// `integrate` only: how long the system runs, in the protocol's time unit, from the
    /// model's declared initial state under the experiment's condition before the experiment's
    /// state start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// The scaled residual test: `max_i |dx_i/dt| / (|x_i| + absolute_floor)`, in the inverse
    /// of the protocol's time unit, must not exceed it (at the end of the run, or at the root).
    pub residual_tolerance: f64,
    /// The amount below which a state is read as zero in the scaled residual, in each state's
    /// own unit.
    pub absolute_floor: f64,
    /// `newton` and `auto` only: the most Newton (and continuation) steps taken.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<usize>,
    /// `newton` and `auto` only: a condition the equilibrium is found under in place of the
    /// experiment's own (PEtab's pre-equilibration); the experiment's condition applies from its
    /// state start on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_condition: Option<String>,
    /// `newton` and `auto` only: a state assignment the model declares, applied to the declared
    /// initial state before the root is found and under the same condition (PEtab's
    /// pre-equilibration setting a species); the conserved totals are the ones it leaves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assignment: Option<String>,
}

/// How the equilibrated state is found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EquilibrationMethod {
    /// The model integrated for the declared duration: the experiment's state start is the end
    /// of that run, carrying the run's exact sensitivities, and the residual test is checked
    /// there (`equilibria` in the simulation and fit reports).
    Integrate,
    /// A root of the dynamics from the declared initial state by damped Newton, each conserved
    /// total of the declared reactions held, with its implicit derivatives (`docs/qsp.md`).
    Newton,
    /// Newton, and where it fails, pseudo-transient continuation polished by Newton; both
    /// attempts are reported.
    Auto,
}

impl Equilibration {
    fn validate(&self, experiment: &str) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(message));
        match self.method {
            EquilibrationMethod::Integrate => {
                if !self.duration.is_some_and(|d| d.is_finite() && d > 0.0) {
                    return refuse(format!(
                        "experiment {experiment}'s integrate equilibration needs a finite, \
                         positive duration"
                    ));
                }
                if self.max_iterations.is_some() || self.pre_condition.is_some() {
                    return refuse(format!(
                        "experiment {experiment}'s integrate equilibration takes neither \
                         max_iterations nor pre_condition: a pre-condition is solved by \
                         `newton` or `auto`, since a subject's condition is one set of covariate \
                         values"
                    ));
                }
                if self.assignment.is_some() {
                    return refuse(format!(
                        "experiment {experiment}'s integrate equilibration takes no assignment: \
                         a run that starts from an assigned state is a reset at its start"
                    ));
                }
            }
            EquilibrationMethod::Newton | EquilibrationMethod::Auto => {
                if self.duration.is_some() {
                    return refuse(format!(
                        "experiment {experiment}'s root equilibration takes no duration"
                    ));
                }
                if !self.max_iterations.is_some_and(|n| n > 0) {
                    return refuse(format!(
                        "experiment {experiment}'s root equilibration needs max_iterations of \
                         at least one"
                    ));
                }
            }
        }
        if !(self.residual_tolerance.is_finite() && self.residual_tolerance > 0.0) {
            return refuse(format!(
                "experiment {experiment}'s equilibration residual_tolerance must be finite and \
                 positive"
            ));
        }
        if !(self.absolute_floor.is_finite() && self.absolute_floor > 0.0) {
            return refuse(format!(
                "experiment {experiment}'s equilibration absolute_floor must be finite and \
                 positive"
            ));
        }
        Ok(())
    }

    /// The run's length before the state start: `integrate` only.
    pub fn run_duration(&self) -> Option<f64> {
        match self.method {
            EquilibrationMethod::Integrate => self.duration,
            EquilibrationMethod::Newton | EquilibrationMethod::Auto => None,
        }
    }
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
    /// Named compartments (empty: every one) back to their declared initial amounts; or, with
    /// `assignment`, the states a declared state assignment of the model names to its values
    /// (issue #329, slice 3: a period-start state assignment, such as a medium change).
    Reset {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        compartments: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        assignment: Option<String>,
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
            if let InitialStatePolicy::Equilibrated(equilibration) = &experiment.initial_state {
                equilibration.validate(&experiment.id)?;
                if let Some(pre) = &equilibration.pre_condition {
                    if !conditions.contains(pre.as_str()) {
                        return Err(MantraError::Validation(format!(
                            "experiment {}'s equilibration names pre-condition {pre}, which the \
                             protocol does not declare",
                            experiment.id
                        )));
                    }
                }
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
