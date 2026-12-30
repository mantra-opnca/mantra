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

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
use mantra_model::ExecutableModelPlan;
use mantra_types::{ObservedLag, Result, SemanticId};

use crate::Prediction;

/// The record data of one subject, derived once from all its records and then matched to a
/// prediction by `(source_row, endpoint)`. A pass that solves the subject in pieces (the checkpointed
/// adjoint) resolves it from the whole subject: a piece holds only its own records.
pub(crate) struct SubjectRecordData<'a> {
    subject: &'a SubjectEvents,
    lags: Option<BTreeMap<crate::observed_lag::LagKey, ObservedLag>>,
    summaries: Option<BTreeMap<usize, BTreeMap<SemanticId, f64>>>,
    /// Issue #303: each record's clocks, from the subject's canonical records.
    clocks: Option<crate::clocks::SubjectClocks>,
    /// Issue #329: each observation-class record's declared record values.
    record_values: Option<BTreeMap<(usize, usize), BTreeMap<SemanticId, f64>>>,
}

impl<'a> SubjectRecordData<'a> {
    /// `None` where `model`'s likelihoods read no record data.
    pub(crate) fn resolve(
        model: &ExecutableModelPlan,
        subject: &'a SubjectEvents,
    ) -> Result<Option<Self>> {
        let data = Self {
            subject,
            lags: model
                .uses_observed_lag()
                .then(|| crate::observed_lag::observed_lags(model, subject))
                .transpose()?,
            summaries: model
                .reads_summary_statistics()
                .then(|| crate::summary_statistics::summary_statistics(model, subject))
                .transpose()?,
            clocks: model
                .endpoints_read_clocks()
                .then(|| crate::clocks::SubjectClocks::resolve(model, subject))
                .transpose()?,
            record_values: model
                .reads_record_values()
                .then(|| crate::record_values::record_values(model, subject))
                .transpose()?,
        };
        let any = data.lags.is_some()
            || data.summaries.is_some()
            || data.clocks.is_some()
            || data.record_values.is_some();
        Ok(any.then_some(data))
    }

    /// Attaches the record's data to `prediction`, a record at `time` on the subject's own timeline.
    pub(crate) fn attach(&self, prediction: &mut Prediction, time: f64) {
        let key = (prediction.source_row, prediction.endpoint);
        if let Some(values) = &self.record_values {
            prediction.record_values = values.get(&key).cloned();
        }
        if let Some(clocks) = &self.clocks {
            prediction.clocks = Some(clocks.at(self.subject, time, Some(prediction.source_row)));
        }
        if let Some(lags) = &self.lags {
            prediction.lag = lags.get(&key).copied();
        }
        if let Some(summaries) = &self.summaries {
            prediction.summary = summaries.get(&prediction.source_row).cloned();
        }
    }
}

/// Attaches every per-record datum `model` reads to `predictions`, in a single pass.
pub(crate) fn attach_record_data<'a>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    predictions: impl IntoIterator<Item = &'a mut Prediction>,
) -> Result<()> {
    if let Some(data) = SubjectRecordData::resolve(model, subject)? {
        for prediction in predictions {
            let time = prediction.time;
            data.attach(prediction, time);
        }
    }
    Ok(())
}
