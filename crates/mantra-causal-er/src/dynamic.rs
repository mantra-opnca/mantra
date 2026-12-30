//! Exposure under a dynamic dose rule (issue #338): the interval's time-weighted average of the
//! popPK endpoint's prediction, at the subject's conditional mode, on the subject's own events
//! with the doses inside the grid replaced by the regime's and the mediator series inside the grid
//! replaced by the drawn values.
//!
//! The doses decided so far are enough for the interval they reach: a later dose starts at a
//! later interval's start, which the window excludes. Carryover from earlier doses is kept because
//! every interval's integral is read from one trajectory over the whole history. The regime's doses
//! take the administration, rate, duration, lag and bioavailability of the subject's first dose
//! inside the grid; a subject with none fails by name and stays in its denominator.

use crate::gcomp::DoseExposure;
use crate::request::IntervalGrid;
use crate::table::SubjectHistory;
use mantra_data::{EventKind, EventRecord, SegmentedPopulation, SeriesValue, SubjectEvents};
use mantra_engine::derived_metrics::endpoint_window_integral;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId};
use std::collections::BTreeMap;

/// Source rows of the records this module writes, past every row a document can hold.
const SYNTHETIC_ROW: usize = 1 << 40;

pub struct DoseRuleExposure<'a> {
    pub plan: &'a ExecutableModelPlan,
    pub policy: &'a RuntimePolicy,
    pub endpoint: SemanticId,
    pub endpoint_index: usize,
    pub modes: &'a BTreeMap<String, (Vec<f64>, bool)>,
    pub population: &'a SegmentedPopulation,
    pub grid: IntervalGrid,
    /// The event-document series of each declared mediator, in declared order.
    pub mediator_series: Vec<String>,
}

impl DoseRuleExposure<'_> {
    fn inside(&self, time: f64) -> bool {
        let n = self.grid.intervals();
        time >= self.grid.start(0) && time < self.grid.end(n - 1)
    }

    /// The subject's events with the grid's doses and mediator series replaced.
    fn modified(
        &self,
        subject: &SubjectHistory,
        doses: &[f64],
        mediators: &[Vec<f64>],
    ) -> Result<SubjectEvents> {
        let events = &self.population.subjects[subject.index];
        let template = events
            .events
            .iter()
            .find(|r| matches!(r.event, EventKind::Dose { .. }) && self.inside(r.time))
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "subject {} has no dose record inside the grid to take the regime's \
administration from",
                    subject.id
                ))
            })?;
        let series_template: Vec<Option<&EventRecord>> = self
            .mediator_series
            .iter()
            .map(|series| {
                events.events.iter().find(
                    |r| matches!(&r.event, EventKind::SeriesEvent { series: s, .. } if s == series),
                )
            })
            .collect();
        mantra_data::refuse_dose_change_at_steady_state(&events.events, "a dosing rule")?;
        let mut kept: Vec<EventRecord> = events
            .events
            .iter()
            .filter(|r| {
                !(self.inside(r.time)
                    && match &r.event {
                        EventKind::Dose { .. } => true,
                        EventKind::SeriesEvent { series, .. } => {
                            self.mediator_series.contains(series)
                        }
                        _ => false,
                    })
            })
            .cloned()
            .collect();
        for (k, amount) in doses.iter().enumerate() {
            let time = self.grid.start(k);
            for (j, values) in mediators[k].iter().enumerate() {
                let Some(template) = series_template[j] else {
                    continue;
                };
                let mut record = template.clone();
                record.time = time;
                record.source_row = SYNTHETIC_ROW + k * 64 + j + 1;
                if let EventKind::SeriesEvent { value, missing, .. } = &mut record.event {
                    *value = Some(SeriesValue::Number(*values));
                    *missing = None;
                }
                kept.push(record);
            }
            if *amount > 0.0 {
                let mut record = template.clone();
                record.time = time;
                record.source_row = SYNTHETIC_ROW + k * 64;
                if let EventKind::Dose {
                    amount: dose_amount,
                    ..
                } = &mut record.event
                {
                    *dose_amount = Some(*amount);
                }
                kept.push(record);
            }
        }
        kept.sort_by(|a, b| {
            a.time
                .total_cmp(&b.time)
                .then(a.order.unwrap_or(0).cmp(&b.order.unwrap_or(0)))
                .then(a.source_row.cmp(&b.source_row))
        });
        Ok(SubjectEvents {
            subject: events.subject.clone(),
            events: kept,
        })
    }
}

impl DoseExposure for DoseRuleExposure<'_> {
    fn interval_exposure(
        &self,
        subject: &SubjectHistory,
        doses: &[f64],
        mediators: &[Vec<f64>],
        interval: usize,
    ) -> Result<f64> {
        let (eta, _) = self.modes.get(&subject.id).ok_or_else(|| {
            MantraError::Validation(format!(
                "the fit holds no conditional mode for subject {}",
                subject.id
            ))
        })?;
        let events = self.modified(subject, doses, mediators)?;
        let (start, end) = (self.grid.start(interval), self.grid.end(interval));
        let metric = endpoint_window_integral(
            self.plan,
            &events,
            eta,
            self.policy,
            &self.endpoint,
            self.endpoint_index,
            start,
            end,
        )?;
        match metric.value {
            Some(v) if v.is_finite() => Ok(v / (end - start)),
            _ => Err(MantraError::Numerical(format!(
                "subject {}: the interval {} exposure integral's status is {:?}",
                subject.id,
                interval + 1,
                metric.status
            ))),
        }
    }
}
