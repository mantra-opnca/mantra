//! The previous observed value of a record's subject and endpoint (issue #82, stage 6).
//!
//! A lagged likelihood conditions a record on the value observed just before it. The lag is *data*:
//! it is derived here from the subject's records alone, never from a prediction or a random effect,
//! so every eta derivative of a record's contribution stays per-record. The rule is strict:
//!
//! - the lag of a record is the immediately preceding record of the same subject and endpoint, and
//!   only when that record is an observation (included, uncensored);
//! - a first record, or one whose predecessor is missing, excluded or censored, has no lag and takes
//!   the likelihood's explicit initial branch, so the chain restarts rather than skipping over a
//!   record whose value is unknown.
//!
//! The chain runs over the whole subject, across occasions and resets. It is derived from the
//! subject's records before any kernel or adjoint chunk splits them, then attached to each
//! [`Prediction`] by `(source_row, endpoint)`.

use std::collections::BTreeMap;

use mantra_data::{execution_order, EventKind, SubjectEvents};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, ObservedLag, Result};

use crate::Prediction;

/// A record's identity within its subject: its source row and resolved endpoint index.
pub type LagKey = (usize, usize);

/// The lag of every observation record of `subject` that has one, keyed by [`LagKey`].
pub fn observed_lags(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<BTreeMap<LagKey, ObservedLag>> {
    let mut records: Vec<_> = subject
        .events
        .iter()
        .filter(|record| record.event.is_observation())
        .collect();
    records.sort_by(|a, b| execution_order(a, b));
    let mut last: Vec<Option<(f64, f64)>> = vec![None; model.endpoints.len()];
    let mut lags = BTreeMap::new();
    for record in records {
        let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
        if let Some((value, time)) = last[endpoint] {
            let key = (record.source_row, endpoint);
            let lag = ObservedLag {
                value,
                dt: record.time - time,
            };
            if lags.insert(key, lag).is_some() {
                return Err(MantraError::Validation(format!(
                    "subject {} has two observation records at source row {} on the same endpoint; \
their lag would be ambiguous",
                    subject.subject.0, record.source_row
                )));
            }
        }
        last[endpoint] = match record.event {
            EventKind::Observation { value } => Some((value, record.time)),
            _ => None,
        };
    }
    Ok(lags)
}

/// Sets `lag` on every prediction of `subject` that has one. A no-op for a plan whose likelihoods
/// do not read a lag leaf.
pub(crate) fn attach_observed_lags<'a>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    predictions: impl IntoIterator<Item = &'a mut Prediction>,
) -> Result<()> {
    if !model.uses_observed_lag() {
        return Ok(());
    }
    let lags = observed_lags(model, subject)?;
    for prediction in predictions {
        prediction.lag = lags
            .get(&(prediction.source_row, prediction.endpoint))
            .copied();
    }
    Ok(())
}
