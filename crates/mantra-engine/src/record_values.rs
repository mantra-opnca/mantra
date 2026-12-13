//! The declared record values an observation-class record carries (issue #329).
//!
//! A record value is *data*: the known standard deviation of a measurement, a per-record assay
//! scale, any number the event document declares under `record_values` and the record carries
//! beside its observation. It is read from the subject's own records, never from a prediction or a
//! random effect, so every derivative of a record's contribution stays per-record. The rule is
//! [`crate::summary_statistics`]'s:
//!
//! - a value the record declared *missing* is absent from the attached map, so `has_record_value`
//!   is 0 for it and an unguarded `record_value` read is an error, never zero;
//! - a record the value does not apply to (another endpoint, another record kind) carries none.
//!
//! Records are keyed by `(source_row, endpoint)`, as the observed lag is: one source row may give
//! records of two endpoints. Only the ids the plan's likelihoods read are attached, so a model that
//! reads none leaves `Prediction::record_values` at `None` and every report byte-for-byte unchanged.

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result, SemanticId};

/// The record values of every observation-class record of `subject` that carries any, keyed by
/// source row and resolved endpoint index, restricted to the ids `model`'s likelihoods read.
pub fn record_values(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<BTreeMap<(usize, usize), BTreeMap<SemanticId, f64>>> {
    let wanted = model.record_value_ids();
    let mut attached = BTreeMap::new();
    for record in &subject.events {
        if !record.carries_record_values() || record.record_values.is_empty() {
            continue;
        }
        let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
        let carried = record
            .record_values
            .iter()
            .filter(|(id, _)| wanted.contains(&SemanticId((*id).clone())))
            // A declared-missing value is simply absent; `has_record_value` reports 0 for it.
            .filter_map(|(id, value)| {
                value
                    .number()
                    .map(|number| (SemanticId(id.clone()), number))
            })
            .collect::<BTreeMap<_, _>>();
        if attached
            .insert((record.source_row, endpoint), carried)
            .is_some()
        {
            return Err(MantraError::Validation(format!(
                "subject {} has two records at source row {} on one endpoint; their record values \
would be ambiguous (issue #329)",
                subject.subject.0, record.source_row
            )));
        }
    }
    Ok(attached)
}
