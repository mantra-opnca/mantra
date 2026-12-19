//! Composite item scores as derived-metric check visits (issue #422, `docs/composite-scores.md`).
//!
//! A score declared in a derived-metric VPC request is read as one more endpoint: each subject's
//! assessments (its item records at one time, `same_time`) are scored on the observed side from
//! the observed categories and in each replicate from the categories that replicate drew, never
//! from new draws, and become the score's visits. Every derived series, metric and view then
//! reads them as it reads an endpoint's own values: totals, change from baseline, threshold
//! proportions and responders, with lattice ties kept as the score's own values. An assessment
//! that is not evaluable (an item missing, censored or excluded, and no declared proration) is a
//! missing visit on its side and counted as one, never dropped silently. An expected score is not
//! a drawn one, so no expected-score band is drawn here: that is a different check.

use std::collections::BTreeMap;

use mantra_engine::{PredictionRecordState, SimulatedRecord, SimulationReport};
use mantra_model::score_definition::{
    AssessmentStatus, CompiledScore, ItemRecord, ItemState, ItemValue,
};
use mantra_model::ExecutableModelPlan;
use mantra_types::{SemanticId, SubjectId};

use crate::records::CheckRecord;

/// Compiles each declared score against the plan; a score id that is also an endpoint is refused.
pub(crate) fn compile(
    plan: &ExecutableModelPlan,
    scores: &[mantra_model::score_definition::ScoreDefinition],
) -> Result<Vec<CompiledScore>, String> {
    scores
        .iter()
        .map(|definition| {
            if plan.endpoints.iter().any(|e| e.id == definition.id) {
                return Err(format!(
                    "score `{}` has the id of an endpoint of the model: a score is named apart \
                     from the endpoints it reads",
                    definition.id.0
                ));
            }
            definition
                .compile(plan)
                .map_err(|e| format!("score `{}`: {e}", definition.id.0))
        })
        .collect()
}

fn item_value(
    state: PredictionRecordState,
    value: Option<f64>,
    row: usize,
) -> Result<ItemValue, String> {
    Ok(match (state, value) {
        (PredictionRecordState::Observed, Some(v)) => ItemValue::Value(v),
        (PredictionRecordState::Observed, None) => ItemValue::Missing(ItemState::Failed),
        (PredictionRecordState::Censored, _) => ItemValue::Missing(ItemState::Censored),
        (PredictionRecordState::Missing, _) => ItemValue::Missing(ItemState::Missing),
        (PredictionRecordState::Excluded, _) => ItemValue::Missing(ItemState::Excluded),
        (PredictionRecordState::Aggregate, _) => {
            return Err(format!(
                "source row {row} is an aggregate record: a score item is one subject's category"
            ))
        }
    })
}

/// The first item row of an assessment, which its visit is filed under.
fn row_of(assessment: &mantra_model::score_definition::Assessment) -> usize {
    assessment
        .items
        .iter()
        .filter_map(|i| i.source_row)
        .min()
        .expect("an assessment has a record")
}

/// How many assessments of each status a side has.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Counted {
    pub evaluable: usize,
    pub non_evaluable: usize,
}

/// Every observed assessment of every score, as check records of the score's id.
pub(crate) fn observed(
    scores: &[CompiledScore],
    records: &[CheckRecord],
) -> Result<(Vec<CheckRecord>, Vec<Counted>), String> {
    let mut out = Vec::new();
    let mut counts = Vec::with_capacity(scores.len());
    for score in scores {
        let mut by_subject: BTreeMap<&str, Vec<ItemRecord>> = BTreeMap::new();
        for r in records.iter().filter(|r| score.reads(&r.endpoint)) {
            by_subject.entry(&r.subject).or_default().push(ItemRecord {
                endpoint: r.endpoint.clone(),
                time: r.time,
                source_row: r.source_row,
                value: item_value(r.state, r.value, r.source_row)?,
            });
        }
        let mut counted = Counted::default();
        for (subject, items) in by_subject {
            for assessment in score
                .assess(&items)
                .map_err(|e| format!("subject {subject}: {e}"))?
            {
                let evaluable = assessment.status != AssessmentStatus::NonEvaluable;
                if evaluable {
                    counted.evaluable += 1;
                } else {
                    counted.non_evaluable += 1;
                }
                out.push(CheckRecord {
                    subject: subject.to_string(),
                    source_row: row_of(&assessment),
                    endpoint: score.definition.id.0.clone(),
                    time: assessment.time,
                    pred: None,
                    state: if evaluable {
                        PredictionRecordState::Observed
                    } else {
                        PredictionRecordState::Missing
                    },
                    value: assessment.value,
                    lloq: None,
                    uloq: None,
                });
            }
        }
        counts.push(counted);
    }
    Ok((out, counts))
}

/// Every simulated assessment of every score, as simulated records of the score's id, from the
/// categories each replicate drew.
pub(crate) fn simulated(
    scores: &[CompiledScore],
    simulation: &SimulationReport,
    first_endpoint: &str,
) -> Result<(Vec<SimulatedRecord>, Vec<Counted>), String> {
    let mut out = Vec::new();
    let mut counts = Vec::with_capacity(scores.len());
    for score in scores {
        let mut by_subject: BTreeMap<(usize, &str), Vec<ItemRecord>> = BTreeMap::new();
        for r in simulation.records.iter().filter(|r| !r.grid) {
            let endpoint = r.endpoint.as_ref().map_or(first_endpoint, |e| e.0.as_str());
            if score.reads(endpoint) {
                by_subject
                    .entry((r.replicate, &r.subject.0))
                    .or_default()
                    .push(ItemRecord {
                        endpoint: endpoint.to_string(),
                        time: r.time,
                        source_row: r.source_row,
                        value: item_value(r.record_state, r.simulated_observation, r.source_row)?,
                    });
            }
        }
        let mut counted = Counted::default();
        for ((replicate, subject), items) in by_subject {
            for assessment in score
                .assess(&items)
                .map_err(|e| format!("subject {subject} in replicate {replicate}: {e}"))?
            {
                let evaluable = assessment.status != AssessmentStatus::NonEvaluable;
                if evaluable {
                    counted.evaluable += 1;
                } else {
                    counted.non_evaluable += 1;
                }
                out.push(SimulatedRecord {
                    replicate,
                    subject: SubjectId(subject.to_string()),
                    time: assessment.time,
                    source_row: row_of(&assessment),
                    endpoint: Some(SemanticId(score.definition.id.0.clone())),
                    prediction: f64::NAN,
                    simulated_observation: assessment.value,
                    record_state: if evaluable {
                        PredictionRecordState::Observed
                    } else {
                        PredictionRecordState::Missing
                    },
                    lloq: None,
                    uloq: None,
                    hidden_state: None,
                    eta: Vec::new(),
                    mixture_class: None,
                    grid: false,
                });
            }
        }
        counts.push(counted);
    }
    Ok((out, counts))
}
