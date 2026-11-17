//! Deterministic replication of an event document's subjects to a target count (issue #86).
//!
//! A design template (doses, sampling times, covariates and the other typed declarations of each
//! subject) is replicated round-robin, in canonical subject order, under new subject ids. Every
//! record of a subject is copied with its time, order, endpoint, nominal time and typed value
//! unchanged, so a scenario's event ordering is preserved; only the subject id and the source row
//! are new. Which subject stands behind each replica is returned, never lost.
//!
//! Bootstrap resampling (a project view, issue #288; the causal exposure-response bootstrap, issue
//! #281) draws with [`bootstrap_indices`] and copies with [`resample_subjects`].

use crate::{CanonicalEventDocument, EventRecord};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Which template subject a replica was copied from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ReplicaLineage {
    pub subject: SubjectId,
    pub template_subject: SubjectId,
    /// The pass over the template this replica belongs to, from 1.
    pub pass: usize,
}

/// `document` with its subjects replicated to exactly `target`. Replica `k` (from 0) copies the
/// `k mod t`-th of the `t` template subjects in canonical id order and is named
/// `<template id>#<pass>`; its records' source rows are shifted by `k` times the template's row
/// stride, so every row is unique in the result.
pub fn replicate_subjects(
    document: &CanonicalEventDocument,
    target: usize,
) -> Result<(CanonicalEventDocument, Vec<ReplicaLineage>)> {
    if target == 0 {
        return Err(MantraError::Validation(
            "a replicated cohort has at least one subject".into(),
        ));
    }
    let mut by_subject: BTreeMap<&SubjectId, Vec<&EventRecord>> = BTreeMap::new();
    for record in &document.records {
        by_subject.entry(&record.subject).or_default().push(record);
    }
    if by_subject.is_empty() {
        return Err(MantraError::Validation(
            "the template has no subject to replicate".into(),
        ));
    }
    let templates: Vec<(&SubjectId, &Vec<&EventRecord>)> =
        by_subject.iter().map(|(k, v)| (*k, v)).collect();
    let stride = document
        .records
        .iter()
        .map(|record| record.source_row)
        .max()
        .map_or(1, |row| row + 1);
    let mut records = Vec::new();
    let mut lineage = Vec::with_capacity(target);
    let mut seen = BTreeSet::new();
    for k in 0..target {
        let (template, template_records) = templates[k % templates.len()];
        let pass = k / templates.len() + 1;
        let subject = SubjectId(format!("{}#{pass}", template.0));
        if !seen.insert(subject.clone()) {
            return Err(MantraError::Validation(format!(
                "replicating subject {} would repeat the id {}",
                template.0, subject.0
            )));
        }
        for record in template_records {
            let mut replica = (*record).clone();
            replica.subject = subject.clone();
            replica.source_row = record.source_row + k * stride;
            records.push(replica);
        }
        lineage.push(ReplicaLineage {
            subject,
            template_subject: template.clone(),
            pass,
        });
    }
    let mut replicated = document.clone();
    replicated.records = records;
    Ok((replicated, lineage))
}

/// SplitMix64, the generator bootstrap draws are made with: published constants, no state beyond
/// one word, so the draws a seed gives can be reproduced anywhere.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `count` indices into `0..n` drawn with replacement, each `(x * n) >> 64` of the next SplitMix64
/// output from `seed`: the one bootstrap draw a project view (`mantra project add-view
/// --bootstrap-seed`) and a causal exposure-response bootstrap (issue #281) both make.
pub fn bootstrap_indices(n: usize, seed: u64, count: usize) -> Vec<usize> {
    let mut state = seed;
    let n = n as u128;
    (0..count)
        .map(|_| ((splitmix64(&mut state) as u128 * n) >> 64) as usize)
        .collect()
}

/// `document` with its subjects replaced by the copies `draws` name, in draw order: each draw
/// `(source, subject)` copies every record of `source` under the id `subject`, times, orders,
/// source rows and typed values unchanged. Every other part of the document is kept. A source not
/// in the document, or a synthetic id that is empty or repeated, is refused by name.
pub fn resample_subjects(
    document: &CanonicalEventDocument,
    draws: &[(String, String)],
) -> Result<CanonicalEventDocument> {
    let mut by_subject: BTreeMap<&str, Vec<&EventRecord>> = BTreeMap::new();
    for record in &document.records {
        by_subject
            .entry(record.subject.0.as_str())
            .or_default()
            .push(record);
    }
    let mut ids = BTreeSet::new();
    let mut records = Vec::new();
    for (source, subject) in draws {
        let Some(source_records) = by_subject.get(source.as_str()) else {
            return Err(MantraError::Validation(format!(
                "resample draws subject `{source}`, which is not in the data"
            )));
        };
        if subject.trim().is_empty() || !ids.insert(subject.clone()) {
            return Err(MantraError::Validation(format!(
                "resample gives the synthetic id `{subject}` twice or empty; each draw is its own \
subject"
            )));
        }
        for record in source_records {
            let mut copy = (*record).clone();
            copy.subject = SubjectId(subject.clone());
            records.push(copy);
        }
    }
    let mut resampled = document.clone();
    resampled.records = records;
    Ok(resampled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load_event_document;
    use serde_json::json;

    fn template() -> CanonicalEventDocument {
        let records = json!([
            {"subject": "b", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
             "administration": "extravascular", "amount": 50.0},
            {"subject": "b", "time": 1.0, "order": null, "source_row": 1, "kind": "observation", "value": 2.0},
            {"subject": "a", "time": 0.0, "order": 0, "source_row": 2, "kind": "dose",
             "administration": "extravascular", "amount": 100.0},
            {"subject": "a", "time": 2.0, "order": null, "source_row": 3, "kind": "observation", "value": 1.0},
            {"subject": "a", "time": 4.0, "order": null, "source_row": 4, "kind": "missing_observation"}
        ]);
        load_event_document(&serde_json::to_vec(&records).unwrap())
            .unwrap()
            .document
    }

    #[test]
    fn subjects_are_replicated_round_robin_in_canonical_order_under_unique_ids() {
        let (replicated, lineage) = replicate_subjects(&template(), 5).unwrap();
        let ids: Vec<&str> = lineage.iter().map(|l| l.subject.0.as_str()).collect();
        assert_eq!(ids, ["a#1", "b#1", "a#2", "b#2", "a#3"]);
        let templates: Vec<&str> = lineage
            .iter()
            .map(|l| l.template_subject.0.as_str())
            .collect();
        assert_eq!(templates, ["a", "b", "a", "b", "a"]);
        assert_eq!(
            lineage.iter().map(|l| l.pass).collect::<Vec<_>>(),
            [1, 1, 2, 2, 3]
        );
        // Source rows are unique across the whole document, and a subject's records keep their
        // times, typed values and relative order.
        let rows: BTreeSet<usize> = replicated.records.iter().map(|r| r.source_row).collect();
        assert_eq!(rows.len(), replicated.records.len());
        let a1: Vec<_> = replicated
            .records
            .iter()
            .filter(|r| r.subject.0 == "a#1")
            .collect();
        assert_eq!(a1.len(), 3);
        assert_eq!(
            a1.iter().map(|r| r.time).collect::<Vec<_>>(),
            [0.0, 2.0, 4.0]
        );
        assert!(matches!(a1[2].event, crate::EventKind::MissingObservation));
        // The same call gives the same document.
        assert_eq!(replicate_subjects(&template(), 5).unwrap().0, replicated);
    }

    #[test]
    fn a_fewer_target_takes_the_first_template_subjects_and_zero_is_refused() {
        let (replicated, lineage) = replicate_subjects(&template(), 1).unwrap();
        assert_eq!(lineage.len(), 1);
        assert!(replicated.records.iter().all(|r| r.subject.0 == "a#1"));
        assert!(replicate_subjects(&template(), 0).is_err());
        let mut empty = template();
        empty.records.clear();
        assert!(replicate_subjects(&empty, 3).is_err());
    }

    #[test]
    fn a_template_named_like_a_replica_still_gets_unique_ids() {
        // Templates "a" and "a#1": "a" is replicated as "a#1", and "a#1" as "a#1#1".
        let mut document = template();
        for record in &mut document.records {
            if record.subject.0 == "b" {
                record.subject = SubjectId("a#1".to_string());
            }
        }
        let (_, lineage) = replicate_subjects(&document, 4).unwrap();
        let ids: BTreeSet<&str> = lineage.iter().map(|l| l.subject.0.as_str()).collect();
        assert_eq!(ids.len(), 4, "{ids:?}");
    }
}
