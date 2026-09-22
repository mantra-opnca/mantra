//! The declared summary statistics an aggregate (MBMA) record reports (issue #206).
//!
//! A summary statistic is *data*: it is read from the subject's own records, never from a
//! prediction or a random effect, so every eta derivative of a record's contribution stays
//! per-record. The rule mirrors [`crate::observed_lag`]'s:
//!
//! - only an [`EventKind::AggregateObservation`] reports statistics; every other record state
//!   reports none, so `has_summary` is 0 for it and reading `summary` on it is an error;
//! - a statistic the record declared *missing* is absent from the attached map rather than
//!   present as some imputed number, so a likelihood must take a `select` branch on
//!   `has_summary` to read it — the same strictness the lag leaves have.
//!
//! Only the ids the plan's likelihoods actually read are attached, so a model that reads none
//! leaves `Prediction::summary` at `None` and every existing report byte-for-byte unchanged.

use std::collections::BTreeMap;

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result, SemanticId};

/// The summary statistics of every aggregate record of `subject`, keyed by source row, restricted
/// to the ids `model`'s likelihoods read.
pub fn summary_statistics(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<BTreeMap<usize, BTreeMap<SemanticId, f64>>> {
    let wanted = model.summary_statistic_ids();
    let mut attached = BTreeMap::new();
    for record in &subject.events {
        let EventKind::AggregateObservation { statistics, .. } = &record.event else {
            continue;
        };
        let mut reported = BTreeMap::new();
        for (id, value) in statistics {
            let id = SemanticId(id.clone());
            if !wanted.contains(&id) {
                continue;
            }
            // A declared-missing statistic is simply absent here; `has_summary` reports 0 for it.
            if let Some(number) = value.number() {
                reported.insert(id, number);
            }
        }
        if attached.insert(record.source_row, reported).is_some() {
            return Err(MantraError::Validation(format!(
                "subject {} has two aggregate records at source row {}; their summary statistics \
would be ambiguous",
                subject.subject.0, record.source_row
            )));
        }
    }
    Ok(attached)
}
