//! Attaching per-record *data* to predictions, in one pass, at the end of every execution path.
//!
//! Two kinds of record data are derived from a subject's own records rather than computed by a
//! kernel: the observed lag (issue #82, stage 6) and the declared summary statistics of an
//! aggregate record (issue #206), and since issue #329 the declared record values an
//! observation-class record carries. They are attached here, together, because both are attached at
//! the end of each kernel and derivative pass rather than once at a single entry — a path that
//! attached one and forgot the other would score records against silently absent data with no
//! error. Deriving them through one function makes that impossible: a path either calls it or does
//! not.
//!
//! Each derivation is a no-op unless the plan's likelihoods actually read its leaves, so a model
//! that reads neither leaves every prediction — and every report built from it — byte-for-byte
//! what it was.

use mantra_data::SubjectEvents;
use mantra_model::ExecutableModelPlan;
use mantra_types::Result;

use crate::Prediction;

/// Attaches every per-record datum `model` reads to `predictions`, in a single pass.
pub(crate) fn attach_record_data<'a>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    predictions: impl IntoIterator<Item = &'a mut Prediction>,
) -> Result<()> {
    let uses_lag = model.uses_observed_lag();
    let uses_summary = model.reads_summary_statistics();
    let uses_clocks = model.endpoints_read_clocks();
    let uses_record_values = model.reads_record_values();
    if !uses_lag && !uses_summary && !uses_clocks && !uses_record_values {
        return Ok(());
    }
    // Both derivations walk the subject's records once, before any kernel or adjoint chunk has
    // split them, and are then matched to predictions by `(source_row, endpoint)` / `source_row`.
    let lags = if uses_lag {
        crate::observed_lag::observed_lags(model, subject)?
    } else {
        Default::default()
    };
    let summaries = if uses_summary {
        crate::summary_statistics::summary_statistics(model, subject)?
    } else {
        Default::default()
    };
    // Issue #303: each record's clocks, from the subject's canonical records.
    let clocks = if uses_clocks {
        crate::clocks::SubjectClocks::resolve(model, subject)?
    } else {
        Default::default()
    };
    // Issue #329: each observation-class record's declared record values.
    let record_values = if uses_record_values {
        crate::record_values::record_values(model, subject)?
    } else {
        Default::default()
    };
    for prediction in predictions {
        if uses_record_values {
            prediction.record_values = record_values
                .get(&(prediction.source_row, prediction.endpoint))
                .cloned();
        }
        if uses_clocks {
            prediction.clocks =
                Some(clocks.at(subject, prediction.time, Some(prediction.source_row)));
        }
        if uses_lag {
            prediction.lag = lags
                .get(&(prediction.source_row, prediction.endpoint))
                .copied();
        }
        if uses_summary {
            prediction.summary = summaries.get(&prediction.source_row).cloned();
        }
    }
    Ok(())
}
