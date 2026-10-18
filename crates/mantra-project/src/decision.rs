//! Decisions (issue #290, Stage 2): a recorded selection, or a recorded indeterminacy, over a
//! comparison. A decision freezes its candidate universe (every candidate of the comparison,
//! compared or not), its exclusions with their reasons, its criteria and its rationale; it
//! points at the comparison whose evidence it rests on and deletes nothing. A later decision
//! may supersede an earlier one; the earlier one and its evidence stay.

use crate::comparison::{Comparison, Standing};
use crate::identity::{content_id, IdKind};
use crate::manifests::Agent;
use crate::store::{Store, StoreError};
use crate::Recorder;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const DECISION_SCHEMA: &str = "mantra.decision/v1alpha1";

/// A candidate the decision set aside, with the reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Exclusion {
    pub attempt_id: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionCounts {
    /// The frozen universe: every candidate of the comparison.
    pub candidates: u64,
    /// Compared and not excluded.
    pub eligible: u64,
    pub failed: u64,
    pub indeterminate: u64,
    pub excluded: u64,
}

/// What was decided.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Outcome {
    Selected {
        attempt_id: String,
    },
    /// No candidate was selected; the reason is the rationale.
    Indeterminate,
}

/// `manifests/decisions/<id>.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra decision")]
pub struct Decision {
    /// Always `mantra.decision/v1alpha1`.
    pub schema_version: String,
    /// `dec:<64 hex>`, the content id of this manifest without this field.
    pub decision_id: String,
    /// The comparison the decision rests on.
    pub comparison: String,
    /// The frozen candidate universe: the comparison's candidates, in its order.
    pub candidates: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclusions: Vec<Exclusion>,
    pub counts: DecisionCounts,
    /// The criteria the decision was made on, as the decider stated them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub criteria: Vec<String>,
    pub outcome: Outcome,
    /// Why, in the decider's words. Never empty.
    pub rationale: String,
    /// An earlier decision this one supersedes; that decision and its evidence stay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<String>,
    /// RFC 3339 UTC.
    pub recorded_at: String,
    pub agent: Agent,
}

impl Decision {
    pub fn computed_id(&self) -> Result<String, String> {
        content_id(IdKind::Decision, self)
    }

    pub fn with_id(mut self) -> Result<Self, String> {
        self.decision_id = self.computed_id()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != DECISION_SCHEMA {
            return Err(format!("decision schema `{}`", self.schema_version));
        }
        IdKind::Decision.validate(&self.decision_id)?;
        if self.computed_id()? != self.decision_id {
            return Err(format!(
                "decision id {} is not its content's id",
                self.decision_id
            ));
        }
        IdKind::Comparison.validate(&self.comparison)?;
        if let Some(earlier) = &self.supersedes {
            IdKind::Decision.validate(earlier)?;
            if earlier == &self.decision_id {
                return Err("a decision cannot supersede itself".into());
            }
        }
        if self.rationale.trim().is_empty() {
            return Err("a decision carries a rationale".into());
        }
        if self.candidates.is_empty() {
            return Err("a decision freezes at least one candidate".into());
        }
        let universe: BTreeSet<&str> = self.candidates.iter().map(String::as_str).collect();
        if universe.len() != self.candidates.len() {
            return Err("a candidate is listed twice".into());
        }
        let mut excluded = BTreeSet::new();
        for exclusion in &self.exclusions {
            if !universe.contains(exclusion.attempt_id.as_str()) {
                return Err(format!(
                    "exclusion of {} names no candidate",
                    exclusion.attempt_id
                ));
            }
            if exclusion.reason.trim().is_empty() {
                return Err(format!(
                    "exclusion of {} has no reason",
                    exclusion.attempt_id
                ));
            }
            if !excluded.insert(exclusion.attempt_id.as_str()) {
                return Err(format!("{} is excluded twice", exclusion.attempt_id));
            }
        }
        if let Outcome::Selected { attempt_id } = &self.outcome {
            if !universe.contains(attempt_id.as_str()) {
                return Err(format!("selected {attempt_id} is not a candidate"));
            }
            if excluded.contains(attempt_id.as_str()) {
                return Err(format!("selected {attempt_id} is excluded"));
            }
        }
        if self.counts.candidates != self.candidates.len() as u64
            || self.counts.excluded != self.exclusions.len() as u64
        {
            return Err("the counts are not the candidates and exclusions".into());
        }
        Ok(())
    }
}

/// What a decision is made of, before it is recorded.
#[derive(Debug, Clone)]
pub struct DecisionInput {
    pub comparison: String,
    pub exclusions: Vec<Exclusion>,
    pub criteria: Vec<String>,
    pub outcome: Outcome,
    pub rationale: String,
    pub supersedes: Option<String>,
}

/// Builds a decision over a recorded comparison, refusing by name a selection that is not a
/// compared candidate or is excluded, an exclusion outside the universe, an empty rationale
/// and an unknown superseded decision. The decision is returned unrecorded;
/// `Store::record_decision` writes it and nothing else.
pub fn decide(
    store: &Store,
    input: DecisionInput,
    recorder: &Recorder,
) -> Result<Decision, StoreError> {
    let comparison: Comparison = store.comparison(&input.comparison)?;
    if input.rationale.trim().is_empty() {
        return Err(StoreError::Invalid(
            "a decision carries a rationale; none was given".into(),
        ));
    }
    if let Some(earlier) = &input.supersedes {
        store.decision(earlier)?;
    }
    for exclusion in &input.exclusions {
        if comparison.candidate(&exclusion.attempt_id).is_none() {
            return Err(StoreError::Invalid(format!(
                "exclusion of {} names no candidate of {}",
                exclusion.attempt_id, comparison.comparison_id
            )));
        }
    }
    let excluded: BTreeSet<&str> = input
        .exclusions
        .iter()
        .map(|e| e.attempt_id.as_str())
        .collect();
    if let Outcome::Selected { attempt_id } = &input.outcome {
        match comparison.candidate(attempt_id) {
            None => {
                return Err(StoreError::Invalid(format!(
                    "selected {attempt_id} is not a candidate of {}",
                    comparison.comparison_id
                )));
            }
            Some(candidate) if candidate.standing != Standing::Compared => {
                return Err(StoreError::Invalid(format!(
                    "selected {attempt_id} is {} in {}: {}",
                    candidate.standing.word(),
                    comparison.comparison_id,
                    match &candidate.standing {
                        Standing::Failed { reason } | Standing::Indeterminate { reason } =>
                            reason.as_str(),
                        Standing::Compared => "",
                    }
                )));
            }
            Some(_) if excluded.contains(attempt_id.as_str()) => {
                return Err(StoreError::Invalid(format!(
                    "selected {attempt_id} is excluded by this decision"
                )));
            }
            Some(_) => {}
        }
    }
    let candidates: Vec<String> = comparison
        .candidates
        .iter()
        .map(|c| c.attempt_id.clone())
        .collect();
    let counts = DecisionCounts {
        candidates: candidates.len() as u64,
        eligible: comparison
            .candidates
            .iter()
            .filter(|c| {
                c.standing == Standing::Compared && !excluded.contains(c.attempt_id.as_str())
            })
            .count() as u64,
        failed: comparison.counts.failed,
        indeterminate: comparison.counts.indeterminate,
        excluded: excluded.len() as u64,
    };
    let decision = Decision {
        schema_version: DECISION_SCHEMA.into(),
        decision_id: String::new(),
        comparison: comparison.comparison_id.clone(),
        candidates,
        exclusions: input.exclusions,
        counts,
        criteria: input.criteria,
        outcome: input.outcome,
        rationale: input.rationale,
        supersedes: input.supersedes,
        recorded_at: recorder.recorded_at.clone(),
        agent: recorder.agent.clone(),
    }
    .with_id()
    .map_err(StoreError::Invalid)?;
    decision.validate().map_err(StoreError::Invalid)?;
    Ok(decision)
}
