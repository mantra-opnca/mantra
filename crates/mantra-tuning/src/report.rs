//! The sweep's report: every candidate of the frozen inventory with what its trials gave, the
//! rule's verdict, and the project comparison and decision the selection is recorded as. The
//! comparison is over every full-data attempt the selection read (failed ones keep their
//! standing in it), its reference the first comparable candidate in canonical order; the decision
//! freezes that universe, excludes the ineligible candidates with their reasons and records the
//! selection or the indeterminacy with the rule as its criteria. A report names attempts and
//! records; it copies no payload.

use crate::request::LoadedRequest;
use crate::scoring::{linked_attempts, score, trial_of, CandidateScore};
use crate::selection::{self, Decided, EntryState, LedgerEntry};
use mantra_project::comparison::{commensurability, CheckRule, Gate};
use mantra_project::decision::{DecisionInput, Exclusion, Outcome};
use mantra_project::tuning::{
    AxisClass, CandidateOutcome, CandidateStatus, IndeterminateReason, OutcomeCounts, StopRecord,
    StudyKind, TuningInventory, TuningOutcome, TuningReport, TUNING_REPORT_SCHEMA,
};
use mantra_project::{Recorder, Store};
use serde::Serialize;
use std::collections::BTreeMap;

/// How the driver left a candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Execution {
    /// Its trials ran (their attempts say how they ended).
    Ran,
    NotRunStopped,
    NotRunBudget,
    /// Launched past the stop point.
    PastStopPoint,
}

/// The value of every numerical-accuracy axis of a candidate's first tuple.
pub fn accuracy_values(inventory: &TuningInventory, key: &str) -> BTreeMap<String, String> {
    let Some(candidate) = inventory.candidate(key) else {
        return BTreeMap::new();
    };
    let tuple = &inventory.tuples[candidate.tuples[0] as usize];
    inventory
        .axes
        .iter()
        .zip(&tuple.values)
        .filter(|(axis, _)| axis.class == AxisClass::NumericalAccuracy)
        .map(|(axis, value)| (axis.id.clone(), value.clone()))
        .collect()
}

/// Reads every candidate's evidence into the ledger, in canonical order.
pub fn ledger(
    store: &Store,
    loaded: &LoadedRequest,
    inventory: &TuningInventory,
    executions: &[Execution],
) -> Result<(Vec<LedgerEntry>, Vec<Option<CandidateScore>>), String> {
    let linked = linked_attempts(store, &inventory.inventory_id)?;
    let mut entries = Vec::new();
    let mut scores = Vec::new();
    for (candidate, execution) in inventory.candidates.iter().zip(executions) {
        let attempts = linked.get(&candidate.key).cloned().unwrap_or_default();
        let (state, scored) = match execution {
            Execution::NotRunStopped => (EntryState::NotRunStopped, None),
            Execution::NotRunBudget => (EntryState::NotRunBudget, None),
            Execution::PastStopPoint => (EntryState::PastStopPoint, None),
            Execution::Ran => match score(store, loaded, inventory, candidate, &attempts)? {
                Some(scored) => (scored.state.clone(), Some(scored)),
                None => (
                    EntryState::Failed("no full-data attempt was recorded".into()),
                    None,
                ),
            },
        };
        entries.push(LedgerEntry {
            key: candidate.key.clone(),
            label: candidate.label.clone(),
            state,
            accuracy_values: accuracy_values(inventory, &candidate.key),
        });
        scores.push(scored.or_else(|| {
            (!attempts.is_empty()).then(|| CandidateScore {
                state: EntryState::Failed(String::new()),
                trials: attempts.iter().map(trial_of).collect(),
                full_attempt: None,
                objective_name: None,
                converged: None,
                metric_values: BTreeMap::new(),
                unscored: BTreeMap::new(),
                counted_coordinates: Vec::new(),
                check_values: None,
            })
        }));
    }
    Ok((entries, scores))
}

/// A gate as the digest takes it: its name and whether it held. Its recorded value may name an
/// attempt (why a held-out fold is unscored), which another execution allocates afresh.
#[derive(Serialize)]
struct DigestGate<'a> {
    gate: &'a str,
    holds: bool,
}

#[derive(Serialize)]
struct DigestCandidate<'a> {
    key: &'a str,
    status: &'a str,
    metrics: &'a BTreeMap<String, mantra_project::tuning::MetricValue>,
    eligibility: Vec<DigestGate<'a>>,
}

#[derive(Serialize)]
struct OutcomeDigest<'a> {
    /// The request's hash, not the inventory's id: a fresh freeze of the same request records a
    /// new inventory (its id carries the time) and must agree on the outcome.
    request_hash: &'a str,
    candidates: Vec<DigestCandidate<'a>>,
    stop_condition: mantra_project::tuning::StopCondition,
    considered: u64,
    selected: Option<&'a str>,
    indeterminate: Option<IndeterminateReason>,
}

/// What the report is made of before it is recorded.
pub struct ReportInputs<'a> {
    pub store: &'a Store,
    pub loaded: &'a LoadedRequest,
    pub inventory: &'a TuningInventory,
    /// Per inventory candidate, in canonical order.
    pub executions: &'a [Execution],
    pub stop: StopRecord,
    pub supersedes: Option<String>,
    pub recorder: &'a Recorder,
}

/// Scores the candidates, applies the rule, records the comparison and the decision, and records
/// the report.
pub fn record_report(inputs: ReportInputs<'_>) -> Result<TuningReport, String> {
    let ReportInputs {
        store,
        loaded,
        inventory,
        executions,
        stop,
        supersedes,
        recorder,
    } = inputs;
    if executions.len() != inventory.candidates.len() {
        return Err("one execution per inventory candidate".into());
    }
    let (entries, scores) = ledger(store, loaded, inventory, executions)?;
    let rule = &loaded.request.selection;
    let incompatible = |i: usize, j: usize| -> Vec<String> {
        let (Some(a), Some(b)) = (
            scores[i].as_ref().and_then(|s| s.check_values.as_ref()),
            scores[j].as_ref().and_then(|s| s.check_values.as_ref()),
        ) else {
            return vec!["no comparable fit".into()];
        };
        commensurability(a, b)
            .into_iter()
            .filter(|(rule, _, _)| rule.gates().contains(&Gate::Ranking))
            .map(|(rule, x, y)| format!("{} ({x} / {y})", CheckRule::word(rule)))
            .collect()
    };
    let mut selection = selection::select(&entries, rule, &incompatible);

    // The comparison over every full-data attempt the selection read.
    let universe: Vec<(usize, String)> = entries
        .iter()
        .enumerate()
        .filter(|(i, _)| executions[*i] == Execution::Ran)
        .filter_map(|(i, _)| {
            scores[i]
                .as_ref()
                .and_then(|s| s.full_attempt.clone())
                .map(|a| (i, a))
        })
        .collect();
    // The comparison's reference must be comparable: a full-data fit it can read, whatever the
    // candidate's own scoring left.
    let reference = universe
        .iter()
        .find(|(i, _)| {
            scores[*i]
                .as_ref()
                .is_some_and(|s| s.check_values.is_some())
        })
        .cloned();
    let mut comparison_id = None;
    let mut decision_id = None;
    match reference {
        Some((reference_index, reference)) if universe.len() >= 2 => {
            let others: Vec<String> = universe
                .iter()
                .filter(|(i, _)| *i != reference_index)
                .map(|(_, a)| a.clone())
                .collect();
            let comparison = mantra_project::compare(
                store,
                &reference,
                &others,
                Some(format!(
                    "tuning sweep {}: every full-data attempt the selection read",
                    inventory.inventory_id
                )),
                recorder,
            )
            .map_err(|e| e.to_string())?;
            store
                .record_comparison(&comparison)
                .map_err(|e| e.to_string())?;
            let exclusions: Vec<Exclusion> = universe
                .iter()
                .filter(|(i, _)| selection.statuses[*i].0 == CandidateStatus::Ineligible)
                .map(|(i, attempt)| Exclusion {
                    attempt_id: attempt.clone(),
                    reason: format!(
                        "{}: {}",
                        entries[*i].label,
                        selection.statuses[*i].1.clone().unwrap_or_default()
                    ),
                })
                .collect();
            let outcome = match &selection.decided {
                Decided::Selected(i) => Outcome::Selected {
                    attempt_id: scores[*i]
                        .as_ref()
                        .and_then(|s| s.full_attempt.clone())
                        .expect("a selected candidate has its full-data attempt"),
                },
                Decided::Indeterminate(..) => Outcome::Indeterminate,
            };
            let decision = mantra_project::decide(
                store,
                DecisionInput {
                    comparison: comparison.comparison_id.clone(),
                    exclusions,
                    criteria: selection::criteria(rule),
                    outcome,
                    rationale: selection.rationale.clone(),
                    supersedes: None,
                },
                recorder,
            )
            .map_err(|e| e.to_string())?;
            store
                .record_decision(&decision)
                .map_err(|e| e.to_string())?;
            comparison_id = Some(comparison.comparison_id);
            decision_id = Some(decision.decision_id);
        }
        _ => {
            // A decision rests on a comparison, which needs a comparable reference and another
            // attempt: without both nothing can be selected.
            if let Decided::Selected(i) = selection.decided {
                selection.statuses[i] = (CandidateStatus::EligibleNotSelected, None);
            }
            let detail = format!(
                "{} full-data attempts, {} comparable: a selection rests on a recorded \
                 comparison of at least two",
                universe.len(),
                usize::from(reference.is_some())
            );
            selection.rationale = format!("{} No comparison: {detail}.", selection.rationale);
            selection.decided =
                Decided::Indeterminate(IndeterminateReason::NoComparableAttempt, detail);
        }
    }

    let candidates: Vec<CandidateOutcome> = inventory
        .candidates
        .iter()
        .enumerate()
        .map(|(i, candidate)| {
            let scored = scores[i].as_ref();
            CandidateOutcome {
                key: candidate.key.clone(),
                label: candidate.label.clone(),
                status: selection.statuses[i].0,
                reason: selection.statuses[i].1.clone(),
                attempts: scored.map(|s| s.trials.clone()).unwrap_or_default(),
                objective_name: scored.and_then(|s| s.objective_name.clone()),
                converged: scored.and_then(|s| s.converged),
                metrics: scored.map(|s| s.metric_values.clone()).unwrap_or_default(),
                unscored: scored.map(|s| s.unscored.clone()).unwrap_or_default(),
                counted_coordinates: scored
                    .map(|s| s.counted_coordinates.clone())
                    .unwrap_or_default(),
                eligibility: selection.eligibility[i].clone(),
            }
        })
        .collect();
    let outcome = match &selection.decided {
        Decided::Selected(i) => TuningOutcome::Selected {
            candidate: candidates[*i].key.clone(),
            attempt_id: scores[*i]
                .as_ref()
                .and_then(|s| s.full_attempt.clone())
                .expect("a selected candidate has its full-data attempt"),
        },
        Decided::Indeterminate(reason, _) => TuningOutcome::Indeterminate { reason: *reason },
    };
    let mut by_status: BTreeMap<String, u64> = BTreeMap::new();
    for candidate in &candidates {
        *by_status
            .entry(candidate.status.word().to_string())
            .or_default() += 1;
    }
    let counts = OutcomeCounts {
        candidates: candidates.len() as u64,
        by_status,
        duplicate_tuples: inventory.counts.duplicates,
        infeasible_tuples: inventory.counts.infeasible,
        attempts: candidates.iter().map(|c| c.attempts.len() as u64).sum(),
    };
    let digest = OutcomeDigest {
        request_hash: &inventory.request_hash,
        candidates: candidates
            .iter()
            .map(|c| DigestCandidate {
                key: &c.key,
                status: c.status.outcome_word(),
                metrics: &c.metrics,
                eligibility: c
                    .eligibility
                    .iter()
                    .map(|g| DigestGate {
                        gate: &g.gate,
                        holds: g.holds,
                    })
                    .collect(),
            })
            .collect(),
        stop_condition: stop.condition,
        considered: stop.considered,
        selected: match &outcome {
            TuningOutcome::Selected { candidate, .. } => Some(candidate.as_str()),
            TuningOutcome::Indeterminate { .. } => None,
        },
        indeterminate: match &outcome {
            TuningOutcome::Indeterminate { reason } => Some(*reason),
            TuningOutcome::Selected { .. } => None,
        },
    };
    let scientific_outcome_digest = mantra_project::identity::canonical_sha256(&digest)?;
    let study = if selection.accuracy_study {
        StudyKind::AccuracyCost
    } else {
        StudyKind::Selection
    };
    let report = TuningReport {
        schema_version: TUNING_REPORT_SCHEMA.into(),
        report_id: String::new(),
        inventory: inventory.inventory_id.clone(),
        request_hash: inventory.request_hash.clone(),
        study,
        exploratory: true,
        candidates,
        counts,
        stop,
        comparison: comparison_id,
        decision: decision_id,
        outcome,
        rationale: selection.rationale,
        scientific_outcome_digest,
        supersedes,
        recorded_at: recorder.recorded_at.clone(),
        agent: recorder.agent.clone(),
    }
    .with_id()?;
    store
        .record_tuning_report(&report)
        .map_err(|e| e.to_string())?;
    Ok(report)
}
