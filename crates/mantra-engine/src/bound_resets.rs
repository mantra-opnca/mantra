//! What a document's bound resets need of the plan (issue #495; decisions 2 and 3 of
//! `docs/reset-steady-state-conventions.md`).
//!
//! A binding that reads another tool's reset rows (`EVID` 3 and 4) writes what they meant into the
//! event document (`resets.to`). The data alone decide most of what such a reset may not fall
//! inside (a running infusion, an unfinished `ADDL`, a lag carried by the record), and the binder
//! refuses those. Two questions need the model: whether its own reset, which restores the declared
//! initial state, is the reset the source meant, and whether a dose given before a reset is still
//! inside a lag the model gives. Both are answered here, once, where every command checks its
//! events against its plan. A document that declares no `resets` is not read.

use mantra_data::{CanonicalEventDocument, EventKind, EventRecord, ResetTarget};
use mantra_model::{
    DoseRoute, DoseValueSource, ExecutableModelPlan, InitialValueSource, StructuralComponent,
};
use mantra_types::{MantraError, Result, SubjectId};
use std::collections::BTreeMap;

/// A lag the model gives every dose of a route, or every dose's share of a depot.
enum ModelLag {
    /// At most this long.
    AtMost(f64),
    /// A parameter's value, known only at an evaluation.
    Parameter(String),
}

pub(crate) fn check(plan: &ExecutableModelPlan, document: &CanonicalEventDocument) -> Result<()> {
    let Some(declared) = document.resets else {
        return Ok(());
    };
    let mut by_subject: BTreeMap<&SubjectId, Vec<&EventRecord>> = BTreeMap::new();
    for record in &document.records {
        by_subject.entry(&record.subject).or_default().push(record);
    }
    let reset_of = |record: &EventRecord| {
        matches!(
            &record.event,
            EventKind::Reset { compartments, assignment }
                if compartments.is_empty() && assignment.is_none()
        )
    };
    if !document.records.iter().any(reset_of) {
        return Ok(());
    }
    if declared.to == ResetTarget::Zero {
        let nonzero: Vec<&str> = plan
            .initial_state
            .iter()
            .filter(|initial| {
                !matches!(initial.source, InitialValueSource::Literal { value } if value == 0.0)
            })
            .map(|initial| initial.compartment.as_str())
            .collect();
        if !nonzero.is_empty() {
            return Err(MantraError::Validation(format!(
                "the events' resets were bound with `resets.to = zero` (every amount to zero, \
NONMEM's EVID 3 and 4), and the model declares an initial state for {}: its reset restores that \
state, so it has no reset to zero. Bind with `resets.to = declared_initial` if that is what the \
source's reset did (issue #495, decision 2)",
                nonzero.join(", ")
            )));
        }
    }
    let lags = model_lags(plan);
    if lags.is_empty() {
        return Ok(());
    }
    for (subject, events) in by_subject {
        for reset in events.iter().copied().filter(|record| reset_of(record)) {
            for dose in &events {
                if !matches!(dose.event, EventKind::Dose { .. }) {
                    continue;
                }
                let before = dose.time < reset.time
                    || (dose.time == reset.time
                        && matches!((dose.order, reset.order), (Some(a), Some(b)) if a < b));
                if !before {
                    continue;
                }
                for (what, lag) in &lags {
                    match lag {
                        ModelLag::AtMost(length) if dose.time + length > reset.time => {
                            return Err(MantraError::Validation(format!(
                                "subject {}: the reset on row {} at time {} falls inside {what} \
of {length} after the dose of row {} at time {}; no source read says what its reset does to a \
dose that has not arrived, so the meaning is written in the data (issue #495, decision 3)",
                                subject.0, reset.source_row, reset.time, dose.source_row, dose.time
                            )));
                        }
                        ModelLag::AtMost(_) => {}
                        ModelLag::Parameter(id) => {
                            return Err(MantraError::Validation(format!(
                                "subject {}: the reset on row {} at time {} follows the dose of \
row {} at time {}, and {what} is the parameter {id}: whether the dose has arrived by the reset \
changes with the parameter, which this binding of resets does not decide. A literal lag is \
checked against the rows (issue #495, decision 3)",
                                subject.0, reset.source_row, reset.time, dose.source_row, dose.time
                            )));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn source(lag: &DoseValueSource) -> Option<ModelLag> {
    match lag {
        // A bound record carries no lag of its own: the binding has no lag column.
        DoseValueSource::Event => None,
        DoseValueSource::Literal { value } if *value == 0.0 => None,
        DoseValueSource::Literal { value } => Some(ModelLag::AtMost(*value)),
        DoseValueSource::Individual { id } => Some(ModelLag::Parameter(id.0.clone())),
    }
}

/// Every lag the model gives a dose: a route's `dose_values.lag`, and a depot release's lag and
/// duration, over which the depot's share is still entering.
fn model_lags(plan: &ExecutableModelPlan) -> Vec<(String, ModelLag)> {
    let mut lags = Vec::new();
    for route in [DoseRoute::Iv, DoseRoute::Extravascular] {
        if let Some(lag) = plan
            .model
            .dose_sources_for(route)
            .lag
            .as_ref()
            .and_then(source)
        {
            lags.push((format!("the model's {} dose lag", route.label()), lag));
        }
    }
    for component in &plan.model.components {
        let StructuralComponent::MammillaryLinear { dosing, .. } = component else {
            continue;
        };
        for (index, depot) in dosing.depots().iter().enumerate() {
            let Some(release) = &depot.release else {
                continue;
            };
            let what = format!("the release of depot_{}", index + 1);
            let parts = [Some(&release.duration), release.lag.as_ref()];
            let mut length = 0.0;
            let mut parameter = None;
            for part in parts.into_iter().flatten() {
                match part {
                    DoseValueSource::Literal { value } => length += value,
                    DoseValueSource::Individual { id } => parameter = Some(id.0.clone()),
                    DoseValueSource::Event => {}
                }
            }
            lags.push(match parameter {
                Some(id) => (what, ModelLag::Parameter(id)),
                None => (what, ModelLag::AtMost(length)),
            });
        }
    }
    lags
}
