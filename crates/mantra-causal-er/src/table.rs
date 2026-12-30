//! The person-interval table on one grid, read from the event document.
//!
//! Series values come from `mantra_engine::covariates::resolve_subject_series_covariate` and
//! baseline covariates from `resolve_subject_covariates`, the readers every model covariate goes
//! through. Each row keeps its own state: an event, at risk, a missing mediator, a failed exposure;
//! nothing is merged or dropped silently, and a subject left out says why.

use crate::request::{
    CausalErRequest, CompetingEventsDeclaration, IntervalGrid, MediatorRead, WithinIntervalOrder,
    FEATURE_EXPOSURE, FEATURE_EXPOSURE_LAG1, FEATURE_INTERVAL, FEATURE_INTERVAL_LENGTH,
    FEATURE_INTERVAL_START, LAG1_SUFFIX,
};
use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::covariates::{resolve_subject_covariates, resolve_subject_series_covariate};
use std::collections::BTreeMap;

/// What ended an interval: nothing, the primary event, or the declared competing event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntervalEvent {
    None,
    Primary,
    Competing,
}

impl IntervalEvent {
    pub fn is_primary(self) -> bool {
        self == Self::Primary
    }
    pub fn is_competing(self) -> bool {
        self == Self::Competing
    }
}

/// One followed interval of one subject.
#[derive(Debug, Clone, PartialEq)]
pub struct IntervalRow {
    /// 1-based interval index.
    pub interval: usize,
    pub start: f64,
    pub end: f64,
    pub event: IntervalEvent,
    /// The interval exposure, or why it could not be computed (filled by `exposure`).
    pub exposure: Result<f64, String>,
    /// Per declared mediator, its value in this interval (`None`: missing).
    pub mediators: Vec<Option<f64>>,
    /// The row's inverse-probability-of-censoring weight (one without informative censoring).
    pub weight: f64,
}

/// A subject's followed intervals: every interval up to its event, or to the end of its follow-up.
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectHistory {
    pub id: String,
    /// The subject's position in the population (its stream key and cluster).
    pub index: usize,
    pub baseline: BTreeMap<String, f64>,
    pub rows: Vec<IntervalRow>,
    /// The 1-based interval of the primary event.
    pub event_interval: Option<usize>,
    /// The 1-based interval of the competing event (issue #338).
    pub competing_interval: Option<usize>,
    /// Follow-up ended before the horizon without an event.
    pub censored: bool,
}

/// A subject the table could not include, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct Excluded {
    pub subject: String,
    pub stage: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub grid: IntervalGrid,
    pub mediators: Vec<String>,
    pub subjects: Vec<SubjectHistory>,
    pub excluded: Vec<Excluded>,
    /// Whether a competing event is declared.
    pub competing: bool,
}

fn series_points(subject: &SubjectEvents, series: &str) -> Vec<(f64, f64)> {
    resolve_subject_series_covariate(subject, series)
        .map(|points| points.into_iter().map(|p| (p.time, p.value)).collect())
        .unwrap_or_default()
}

fn mediator_value(points: &[(f64, f64)], read: MediatorRead, start: f64) -> Option<f64> {
    match read {
        MediatorRead::ExactAtStart => points.iter().rev().find(|(t, _)| *t == start).map(|p| p.1),
        MediatorRead::LastAtOrBeforeStart => {
            points.iter().rev().find(|(t, _)| *t <= start).map(|p| p.1)
        }
    }
}

/// The table of `population` on `grid`, exposures still to be computed.
pub fn build(
    population: &SegmentedPopulation,
    request: &CausalErRequest,
    grid: &IntervalGrid,
) -> Table {
    let factorization = &request.factorization;
    let outcome = &request.estimand.outcome;
    let competing = match &request.identification.competing_events {
        CompetingEventsDeclaration::NoneDefined => None,
        CompetingEventsDeclaration::CauseSpecific {
            series,
            event_value,
            order,
            ..
        } => Some((series.as_str(), *event_value, *order)),
    };
    let n = grid.intervals();
    let mut subjects = Vec::new();
    let mut excluded = Vec::new();
    for (index, subject) in population.subjects.iter().enumerate() {
        let id = subject.subject.0.clone();
        let covariates = resolve_subject_covariates(subject);
        let mut baseline = BTreeMap::new();
        let mut missing = Vec::new();
        for name in &factorization.baseline {
            match covariates.get(&mantra_types::SemanticId(name.clone())) {
                Some(value) => {
                    baseline.insert(name.clone(), *value);
                }
                None => missing.push(name.clone()),
            }
        }
        if !missing.is_empty() {
            excluded.push(Excluded {
                subject: id,
                stage: "baseline".into(),
                reason: format!(
                    "no declared value for baseline covariate(s) {}",
                    missing.join(", ")
                ),
            });
            continue;
        }
        let outcomes = series_points(subject, &outcome.series);
        let interval_of = |t: f64| (0..n).find(|&k| t >= grid.start(k) && t < grid.end(k));
        let mut followed = None;
        let mut event_interval = None;
        for (t, value) in &outcomes {
            if let Some(k) = interval_of(*t) {
                followed = Some(followed.map_or(k, |f: usize| f.max(k)));
                if *value == outcome.event_value {
                    event_interval = Some(event_interval.map_or(k, |e: usize| e.min(k)));
                }
            }
        }
        let mut competing_interval = None;
        if let Some((series, value, order)) = competing {
            for (t, v) in series_points(subject, series) {
                if let Some(k) = interval_of(t) {
                    if v == value {
                        competing_interval =
                            Some(competing_interval.map_or(k, |e: usize| e.min(k)));
                    }
                }
            }
            // Within one interval the declared order decides which event ended follow-up.
            if let (Some(p), Some(c)) = (event_interval, competing_interval) {
                match order {
                    _ if c < p => event_interval = None,
                    _ if p < c => competing_interval = None,
                    WithinIntervalOrder::CompetingFirst => event_interval = None,
                    WithinIntervalOrder::PrimaryFirst => competing_interval = None,
                }
            }
        }
        let Some(last) = followed else {
            excluded.push(Excluded {
                subject: id,
                stage: "follow_up".into(),
                reason: format!(
                    "no '{}' record inside the grid [{}, {})",
                    outcome.series,
                    grid.start(0),
                    grid.end(n - 1)
                ),
            });
            continue;
        };
        let ended = match (event_interval, competing_interval) {
            (Some(p), _) => Some(p),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };
        let through = ended.unwrap_or(last);
        let mediator_points: Vec<Vec<(f64, f64)>> = factorization
            .mediators
            .iter()
            .map(|m| series_points(subject, &m.series))
            .collect();
        let rows = (0..=through)
            .map(|k| IntervalRow {
                interval: k + 1,
                start: grid.start(k),
                end: grid.end(k),
                event: if event_interval == Some(k) {
                    IntervalEvent::Primary
                } else if competing_interval == Some(k) {
                    IntervalEvent::Competing
                } else {
                    IntervalEvent::None
                },
                exposure: Err("not computed".into()),
                mediators: factorization
                    .mediators
                    .iter()
                    .zip(&mediator_points)
                    .map(|(m, points)| mediator_value(points, m.read, grid.start(k)))
                    .collect(),
                weight: 1.0,
            })
            .collect();
        subjects.push(SubjectHistory {
            id,
            index,
            baseline,
            rows,
            event_interval: event_interval.map(|k| k + 1),
            competing_interval: competing_interval.map(|k| k + 1),
            censored: ended.is_none() && last + 1 < n,
        });
    }
    Table {
        grid: grid.clone(),
        mediators: factorization
            .mediators
            .iter()
            .map(|m| m.id.clone())
            .collect(),
        subjects,
        excluded,
        competing: competing.is_some(),
    }
}

impl Table {
    /// The row features of `subject`'s row `k` (0-based): only those with a value are present.
    pub fn features(&self, subject: &SubjectHistory, k: usize) -> BTreeMap<String, f64> {
        let row = &subject.rows[k];
        let mut out = subject.baseline.clone();
        out.insert(FEATURE_INTERVAL.into(), row.interval as f64);
        out.insert(FEATURE_INTERVAL_START.into(), row.start);
        out.insert(FEATURE_INTERVAL_LENGTH.into(), row.end - row.start);
        if let Ok(e) = row.exposure {
            out.insert(FEATURE_EXPOSURE.into(), e);
        }
        for (m, value) in self.mediators.iter().zip(&row.mediators) {
            if let Some(v) = value {
                out.insert(m.clone(), *v);
            }
        }
        if k > 0 {
            let previous = &subject.rows[k - 1];
            if let Ok(e) = previous.exposure {
                out.insert(FEATURE_EXPOSURE_LAG1.into(), e);
            }
            for (m, value) in self.mediators.iter().zip(&previous.mediators) {
                if let Some(v) = value {
                    out.insert(format!("{m}{LAG1_SUFFIX}"), *v);
                }
            }
        }
        out
    }

    pub fn rows(&self) -> usize {
        self.subjects.iter().map(|s| s.rows.len()).sum()
    }
}
