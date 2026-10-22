//! A screening's declared intended use (issue #50): the summary a downstream decision would read
//! from the screened models, and the practical-equivalence ratio in which two models' values of
//! it are taken as equivalent for that use. It is reported beside the decisions, never read by
//! them: every fitted candidate's value, and each policy's retained set's envelope and spread,
//! so a decision that keeps several models carries their disagreement on the quantity that
//! matters into the analysis that uses them, instead of hiding it behind a nominal winner.

use std::collections::BTreeMap;

use mantra_data::{compile_event_document, CanonicalEventDocument, DoseAdministration};
use mantra_engine::{simulate_subject, PredictionRecordState};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::policy::{DecisionOutcome, PolicyDecision, PolicyIdentity};

/// What the intended-use value of a model is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IntendedUseSummary {
    /// The typical subject's (zero random effect) predicted value of the first endpoint at
    /// `time` after one dose of `dose` by `route`, in the events' units.
    TypicalPrediction,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IntendedUseDeclaration {
    pub summary: IntendedUseSummary,
    /// In the events' time unit, after the dose.
    pub time: f64,
    /// In the events' amount unit.
    pub dose: f64,
    pub route: DoseAdministration,
    /// Two values are practically equivalent for this use when the larger is at most this
    /// multiple of the smaller (at least one). A ratio, in the summary's own units.
    pub practical_equivalence_ratio: f64,
    /// Why this summary and ratio are the ones the intended use reads.
    pub rationale: String,
}

impl IntendedUseDeclaration {
    pub fn validate(&self) -> std::result::Result<(), String> {
        if !(self.time.is_finite() && self.time > 0.0) {
            return Err(format!(
                "intended_use.time must be finite and positive, got {}",
                self.time
            ));
        }
        if !(self.dose.is_finite() && self.dose > 0.0) {
            return Err(format!(
                "intended_use.dose must be finite and positive, got {}",
                self.dose
            ));
        }
        if !(self.practical_equivalence_ratio.is_finite()
            && self.practical_equivalence_ratio >= 1.0)
        {
            return Err(format!(
                "intended_use.practical_equivalence_ratio must be finite and at least 1, got {}",
                self.practical_equivalence_ratio
            ));
        }
        if self.rationale.trim().is_empty() {
            return Err("intended_use.rationale must say why this is the intended use".into());
        }
        Ok(())
    }
}

/// One fitted candidate's value, or why it has none.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IntendedUseValue {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// A policy's retained set on the intended use: the candidates it keeps (preferred members,
/// leader and alternatives, or the indeterminate retained set), their values' envelope, and
/// whether they are practically equivalent for the use.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RetainedEnvelope {
    pub policy: PolicyIdentity,
    pub retained: Vec<String>,
    /// How many retained candidates have a value; the envelope is over those.
    pub with_value: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum: Option<f64>,
    /// `maximum / minimum` where the minimum is positive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spread_ratio: Option<f64>,
    /// Every retained candidate has a value and the spread is within the declared ratio.
    pub practically_equivalent: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IntendedUseReport {
    pub declaration: IntendedUseDeclaration,
    /// By candidate id, for every fitted candidate.
    pub values: BTreeMap<String, IntendedUseValue>,
    /// The main decision first, then each baseline's.
    pub retained: Vec<RetainedEnvelope>,
    pub note: String,
}

/// The candidates a decision keeps.
pub fn retained_by(decision: &PolicyDecision) -> Vec<String> {
    match &decision.outcome {
        DecisionOutcome::Preferred { candidates, .. } => candidates.clone(),
        DecisionOutcome::PlausibleAlternatives {
            leader,
            alternatives,
        } => leader.iter().chain(alternatives).cloned().collect(),
        DecisionOutcome::GeometricallyIndeterminate { retained } => retained.clone(),
    }
}

/// The typical prediction of a fitted plan under the declaration.
pub fn typical_prediction(
    plan: &ExecutableModelPlan,
    events: &CanonicalEventDocument,
    declaration: &IntendedUseDeclaration,
    solver: GenericOdeSolverPolicy,
) -> std::result::Result<f64, String> {
    let route = match declaration.route {
        DoseAdministration::Iv => "iv",
        DoseAdministration::Extravascular => "extravascular",
    };
    let document = serde_json::json!({
        "schema_version": events.schema_version,
        "units": events.units,
        "records": [
            {"subject": "typical", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
             "administration": route, "amount": declaration.dose},
            {"subject": "typical", "time": declaration.time, "order": null, "source_row": 1,
             "kind": "observation", "value": 0.0},
        ],
    });
    let bytes = serde_json::to_vec(&document).map_err(|e| e.to_string())?;
    let document = mantra_data::load_event_document(&bytes)
        .map_err(|e| e.to_string())?
        .document;
    let population = compile_event_document(&document).map_err(|e| e.to_string())?;
    let eta = vec![0.0; plan.eta_ids.len()];
    let predictions =
        simulate_subject(plan, &population.subjects[0], &eta, solver).map_err(|e| e.to_string())?;
    predictions
        .iter()
        .find(|p| p.record_state == PredictionRecordState::Observed)
        .map(|p| p.prediction)
        .ok_or_else(|| "the typical subject has no observed prediction".into())
}

/// The report: each fitted plan's value, then every decision's retained envelope.
pub fn report(
    declaration: &IntendedUseDeclaration,
    fitted_plans: &BTreeMap<String, ExecutableModelPlan>,
    events: &CanonicalEventDocument,
    decisions: &[&PolicyDecision],
    solver: GenericOdeSolverPolicy,
) -> IntendedUseReport {
    let values: BTreeMap<String, IntendedUseValue> = fitted_plans
        .iter()
        .map(|(id, plan)| {
            let value = match typical_prediction(plan, events, declaration, solver) {
                Ok(v) if v.is_finite() => IntendedUseValue {
                    value: Some(v),
                    failure: None,
                },
                Ok(v) => IntendedUseValue {
                    value: None,
                    failure: Some(format!("non-finite prediction {v}")),
                },
                Err(e) => IntendedUseValue {
                    value: None,
                    failure: Some(e),
                },
            };
            (id.clone(), value)
        })
        .collect();
    let retained = decisions
        .iter()
        .map(|decision| {
            let retained = retained_by(decision);
            let found: Vec<f64> = retained
                .iter()
                .filter_map(|id| values.get(id).and_then(|v| v.value))
                .collect();
            let minimum = found.iter().cloned().reduce(f64::min);
            let maximum = found.iter().cloned().reduce(f64::max);
            let spread_ratio = match (minimum, maximum) {
                (Some(lo), Some(hi)) if lo > 0.0 => Some(hi / lo),
                _ => None,
            };
            RetainedEnvelope {
                policy: decision.policy.clone(),
                with_value: found.len() as u64,
                practically_equivalent: !retained.is_empty()
                    && found.len() == retained.len()
                    && spread_ratio.is_some_and(|r| r <= declaration.practical_equivalence_ratio),
                retained,
                minimum,
                maximum,
                spread_ratio,
            }
        })
        .collect();
    IntendedUseReport {
        declaration: declaration.clone(),
        values,
        retained,
        note: "Reported beside the decisions and read by none of them: a retained set that is not \
               practically equivalent on the intended use carries its spread into the analysis \
               that uses it."
            .into(),
    }
}
