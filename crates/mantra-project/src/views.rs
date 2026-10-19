//! Data views beyond the whole document (issue #274): the one rule that resolves a selection
//! against its source, the seeded draws a bootstrap view is made with, and registration. A
//! filtered view's dataset is never stored: its digest is pinned in the view, and the store
//! derives the bytes from the source when something needs them (`Store::payload_path`).

use crate::identity::Digest;
use crate::layout::DATA_DIR;
use crate::manifests::*;
use crate::store::{Store, StoreError};
use mantra_data::{CanonicalEventDocument, EventKind};
use std::collections::{BTreeMap, BTreeSet};

type Result<T> = std::result::Result<T, StoreError>;

/// A selection resolved: the effective document's bytes and what the view pins of them.
#[derive(Debug, Clone)]
pub struct Resolved {
    pub bytes: Vec<u8>,
    pub effective: EffectiveData,
}

fn subjects_of(document: &CanonicalEventDocument) -> BTreeSet<String> {
    document
        .records
        .iter()
        .map(|r| r.subject.0.clone())
        .collect()
}

fn effective_of(bytes: &[u8], document: &CanonicalEventDocument) -> EffectiveData {
    EffectiveData {
        digest: Digest::of_bytes(bytes),
        record_count: document.records.len() as u64,
        subject_count: subjects_of(document).len() as u64,
    }
}

fn named_subjects(
    document: &CanonicalEventDocument,
    subjects: &[String],
    op: &str,
) -> std::result::Result<BTreeSet<String>, String> {
    if subjects.is_empty() {
        return Err(format!("{op} names no subject"));
    }
    let present = subjects_of(document);
    let mut named = BTreeSet::new();
    for subject in subjects {
        if !present.contains(subject) {
            return Err(format!(
                "{op} names subject `{subject}`, which is not in the data"
            ));
        }
        if !named.insert(subject.clone()) {
            return Err(format!("{op} names subject `{subject}` twice"));
        }
    }
    Ok(named)
}

fn reason_given(reason: &str, op: &str) -> std::result::Result<(), String> {
    if reason.trim().is_empty() {
        Err(format!("{op} gives no reason"))
    } else {
        Ok(())
    }
}

fn apply(
    document: &mut CanonicalEventDocument,
    operation: &SelectionOperation,
) -> std::result::Result<(), String> {
    match operation {
        SelectionOperation::KeepSubjects { subjects } => {
            let keep = named_subjects(document, subjects, "keep_subjects")?;
            if keep.len() == subjects_of(document).len() {
                return Err("keep_subjects keeps every subject: it selects nothing".into());
            }
            document.records.retain(|r| keep.contains(&r.subject.0));
        }
        SelectionOperation::DropSubjects { subjects, reason } => {
            reason_given(reason, "drop_subjects")?;
            let drop = named_subjects(document, subjects, "drop_subjects")?;
            if drop.len() == subjects_of(document).len() {
                return Err("drop_subjects drops every subject: no data would remain".into());
            }
            document.records.retain(|r| !drop.contains(&r.subject.0));
        }
        SelectionOperation::ExcludeRecords { records } => {
            if records.is_empty() {
                return Err("exclude_records names no record".into());
            }
            for target in records {
                reason_given(&target.reason, "exclude_records")?;
                // A source row can hold several records (a series value, a covariate value and
                // the observation bound from it); the target is the row's observation.
                let at_row: Vec<usize> = document
                    .records
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| {
                        r.subject.0 == target.subject && r.source_row as u64 == target.source_row
                    })
                    .map(|(i, _)| i)
                    .collect();
                let observations: Vec<usize> = at_row
                    .iter()
                    .copied()
                    .filter(|&i| document.records[i].event.is_observation())
                    .collect();
                let index = match (observations.as_slice(), at_row.is_empty()) {
                    ([index], _) => *index,
                    ([], true) => {
                        return Err(format!(
                            "exclude_records names subject `{}` row {}, which is not in the data",
                            target.subject, target.source_row
                        ))
                    }
                    ([], false) => {
                        let states: BTreeSet<&str> = at_row
                            .iter()
                            .map(|&i| mantra_data::event_state(&document.records[i].event))
                            .collect();
                        return Err(format!(
                            "exclude_records names subject `{}` row {}, which holds no observation ({}): only an observed value can be excluded",
                            target.subject,
                            target.source_row,
                            states.into_iter().collect::<Vec<_>>().join(", ")
                        ));
                    }
                    (many, _) => {
                        return Err(format!(
                            "exclude_records names subject `{}` row {}, which holds {} observations; the row does not name one",
                            target.subject,
                            target.source_row,
                            many.len()
                        ))
                    }
                };
                let record = &mut document.records[index];
                match &record.event {
                    EventKind::Observation { value } => {
                        record.event = EventKind::ExcludedObservation {
                            value: Some(*value),
                            reason: target.reason.clone(),
                        };
                    }
                    other => {
                        return Err(format!(
                            "exclude_records names subject `{}` row {}, a {} record: only an observed value can be excluded, and every other record state is kept as it is",
                            target.subject,
                            target.source_row,
                            mantra_data::event_state(other)
                        ))
                    }
                }
            }
        }
        SelectionOperation::Resample { draws, .. } => {
            if draws.is_empty() {
                return Err("resample draws nothing".into());
            }
            let present = subjects_of(document);
            let mut by_subject: BTreeMap<&str, Vec<&mantra_data::EventRecord>> = BTreeMap::new();
            for record in &document.records {
                by_subject
                    .entry(record.subject.0.as_str())
                    .or_default()
                    .push(record);
            }
            let mut ids = BTreeSet::new();
            let mut records = Vec::new();
            for draw in draws {
                if !present.contains(&draw.source_subject) {
                    return Err(format!(
                        "resample draws subject `{}`, which is not in the data",
                        draw.source_subject
                    ));
                }
                if draw.subject.trim().is_empty() || !ids.insert(draw.subject.clone()) {
                    return Err(format!(
                        "resample gives the synthetic id `{}` twice or empty; each draw is its own subject",
                        draw.subject
                    ));
                }
                for record in &by_subject[draw.source_subject.as_str()] {
                    let mut copy = (*record).clone();
                    copy.subject = mantra_types::SubjectId(draw.subject.clone());
                    records.push(copy);
                }
            }
            document.records = records;
        }
    }
    Ok(())
}

/// Resolves `selection` against the canonical document `source`: the whole document is its own
/// bytes; a selection applies its operations in order, compiles the result (every subject keeps
/// its declared covariate values and its ordering rules), and writes it as `bind-data` writes a
/// document. Deterministic for a given engine version.
pub fn resolve(source: &[u8], selection: &Selection) -> Result<Resolved> {
    let invalid = |why: String| StoreError::Invalid(format!("selection: {why}"));
    let mut document = mantra_data::load_event_document(source)
        .map_err(|e| invalid(format!("source event document: {e}")))?
        .document;
    match selection {
        Selection::Whole => {
            let effective = effective_of(source, &document);
            Ok(Resolved {
                bytes: source.to_vec(),
                effective,
            })
        }
        Selection::Select { operations } => {
            if operations.is_empty() {
                return Err(invalid(
                    "selects with no operation; use the whole view".into(),
                ));
            }
            for (index, operation) in operations.iter().enumerate() {
                apply(&mut document, operation)
                    .map_err(|why| invalid(format!("operation {}: {why}", index + 1)))?;
            }
            mantra_data::compile_event_document(&document)
                .map_err(|e| invalid(format!("the selected data do not compile: {e}")))?;
            let mut bytes =
                serde_json::to_vec_pretty(&document).map_err(|e| invalid(e.to_string()))?;
            bytes.push(b'\n');
            let effective = effective_of(&bytes, &document);
            Ok(Resolved { bytes, effective })
        }
    }
}

/// The subjects of a resolved document, sorted.
pub fn subjects(bytes: &[u8]) -> Result<Vec<String>> {
    let document = mantra_data::load_event_document(bytes)
        .map_err(|e| StoreError::Invalid(format!("event document: {e}")))?
        .document;
    Ok(subjects_of(&document).into_iter().collect())
}

/// SplitMix64, the generator a bootstrap's draws are made with: published constants, no state
/// beyond one word, so the draws a seed gives can be reproduced anywhere.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `count` draws with replacement from `subjects` (sorted, as `subjects` returns them), each
/// index `(x * n) >> 64` of the next SplitMix64 output, with the synthetic id
/// `boot-<seed>-<k>-<source>` (`k` from 1). The draws are written into the view, so resolving it
/// never runs this again.
pub fn bootstrap_draws(subjects: &[String], seed: u64, count: usize) -> Vec<ResampleDraw> {
    let mut state = seed;
    let n = subjects.len() as u128;
    (1..=count)
        .map(|k| {
            let index = ((splitmix64(&mut state) as u128 * n) >> 64) as usize;
            let source = &subjects[index];
            ResampleDraw {
                source_subject: source.clone(),
                subject: format!("boot-{seed}-{k}-{source}"),
            }
        })
        .collect()
}

/// Where a new view starts: a canonical data artifact, or an existing view whose operations it
/// extends over the same source.
pub enum ViewBase {
    Data(String),
    View(String),
}

/// Resolves and records a view: `base`'s operations followed by `operations`, over the base's
/// data source. The effective digest is pinned by resolving once; the bytes are not stored.
pub fn register_view(
    store: &Store,
    base: &ViewBase,
    operations: Vec<SelectionOperation>,
) -> Result<(DataView, Resolved)> {
    let (source, mut all) = match base {
        ViewBase::Data(id) => (store.data(id)?, Vec::new()),
        ViewBase::View(id) => {
            let view = store.view(id)?;
            let earlier = match view.selection {
                Selection::Whole => Vec::new(),
                Selection::Select { operations } => operations,
            };
            (store.data(&view.source)?, earlier)
        }
    };
    if source.kind != DataKind::CanonicalEvents {
        return Err(StoreError::Invalid(format!(
            "{} is not a canonical events artifact; a view selects from one",
            source.data_id
        )));
    }
    if operations.is_empty() {
        return Err(StoreError::Invalid(
            "a view needs at least one operation; the whole view is `add-data`'s".into(),
        ));
    }
    all.extend(operations);
    let selection = Selection::Select { operations: all };
    let source_bytes = store.read_object(&source.payload)?;
    let resolved = resolve(&source_bytes, &selection)?;
    let view = DataView {
        schema_version: DATA_VIEW_SCHEMA.into(),
        view_id: String::new(),
        source: source.data_id.clone(),
        selection,
        effective: resolved.effective.clone(),
    }
    .with_id()
    .map_err(StoreError::Invalid)?;
    debug_assert!(store.manifest_exists(DATA_DIR, &view.source));
    store.record_view(&view)?;
    Ok((view, resolved))
}
