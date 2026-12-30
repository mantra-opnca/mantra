//! A declared time grid (issue #87): times at which a simulation or a prediction is wanted
//! beyond the design's own records (a dense profile for a figure, an NCA on simulated profiles).
//! Each grid time becomes a *missing* observation record of every subject, with a source row of
//! its own above the design's: a missing record has no observed value, so it never enters a
//! likelihood, a residual or a diagnostics denominator, and predictions are made at it like at
//! any record. A simulation told the grid's rows draws residual noise there on a stream of its
//! own, so the design's records draw exactly what they draw without a grid.

use mantra_data::{EventKind, EventRecord, SegmentedPopulation};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The most grid times a request may make, per subject.
pub const MAXIMUM_GRID_TIMES: usize = 100_000;

/// `start`, `start + step`, ... up to `end` (inclusive within rounding), on the events' time
/// scale, for `endpoint` (required where the model has more than one).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimeGrid {
    pub start: f64,
    pub end: f64,
    pub step: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// The first source row the grid's records take; the grid's rows are this and the rows after
    /// it, one per (subject, time).
    #[serde(default)]
    pub first_row: usize,
}

impl TimeGrid {
    /// Reads `START:END:STEP`.
    pub fn parse(text: &str) -> Result<Self> {
        let parts: Vec<&str> = text.split(':').collect();
        let number = |s: &str| {
            s.trim().parse::<f64>().map_err(|_| {
                MantraError::Validation(format!("`{s}` in the time grid `{text}` is not a number"))
            })
        };
        let [start, end, step] = parts.as_slice() else {
            return Err(MantraError::Validation(format!(
                "the time grid `{text}` is not START:END:STEP"
            )));
        };
        let grid = Self {
            start: number(start)?,
            end: number(end)?,
            step: number(step)?,
            endpoint: None,
            first_row: 0,
        };
        grid.times()?;
        Ok(grid)
    }

    /// The grid's times.
    pub fn times(&self) -> Result<Vec<f64>> {
        if !(self.start.is_finite() && self.end.is_finite() && self.step.is_finite()) {
            return Err(MantraError::Validation(
                "a time grid's start, end and step are finite".into(),
            ));
        }
        if self.step <= 0.0 || self.end < self.start {
            return Err(MantraError::Validation(format!(
                "a time grid runs forward: start {} <= end {}, step {} > 0",
                self.start, self.end, self.step
            )));
        }
        let count = ((self.end - self.start) / self.step + 1e-9).floor() as usize + 1;
        if count > MAXIMUM_GRID_TIMES {
            return Err(MantraError::Validation(format!(
                "the time grid has {count} times; at most {MAXIMUM_GRID_TIMES}"
            )));
        }
        Ok((0..count)
            .map(|i| self.start + i as f64 * self.step)
            .collect())
    }
}

/// `population` with the grid's records added, and the grid with its first row and the set of
/// its rows. A subject whose state begins after a grid time is refused by name; with several
/// endpoints the grid must name one of `endpoints`.
pub fn add_time_grid(
    population: &SegmentedPopulation,
    grid: &TimeGrid,
    endpoints: &[String],
) -> Result<(SegmentedPopulation, TimeGrid, BTreeSet<usize>)> {
    let times = grid.times()?;
    let endpoint = match (&grid.endpoint, endpoints) {
        (Some(e), _) if endpoints.contains(e) => Some(SemanticId(e.clone())),
        (Some(e), _) => {
            return Err(MantraError::Validation(format!(
                "the time grid names endpoint `{e}`; the model has {}",
                endpoints.join(", ")
            )))
        }
        (None, [_]) => None,
        (None, _) => {
            return Err(MantraError::Validation(format!(
                "the model has {} endpoints: the time grid names one ({})",
                endpoints.len(),
                endpoints.join(", ")
            )))
        }
    };
    let first_row = population
        .subjects
        .iter()
        .flat_map(|s| s.events.iter().map(|r| r.source_row))
        .filter(|row| !crate::geometric::is_knot(*row))
        .max()
        .map_or(0, |m| m + 1);
    let mut out = population.clone();
    let mut rows = BTreeSet::new();
    let mut next = first_row;
    for subject in &mut out.subjects {
        let start = subject.state_start();
        if times[0] < start {
            return Err(MantraError::Validation(format!(
                "subject {}'s state begins at {start}, after the grid's first time {}",
                subject.subject.0, times[0]
            )));
        }
        for &t in &times {
            let at = subject.events.partition_point(|r| r.time <= t);
            subject.events.insert(
                at,
                EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    subject: subject.subject.clone(),
                    time: t,
                    order: None,
                    source_row: next,
                    endpoint: endpoint.clone(),
                    event: EventKind::MissingObservation,
                },
            );
            rows.insert(next);
            next += 1;
        }
    }
    out.total_records += rows.len();
    let recorded = TimeGrid {
        first_row,
        endpoint: endpoint.map(|e| e.0),
        ..grid.clone()
    };
    Ok((out, recorded, rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grid_reads_and_refuses_by_name() {
        let grid = TimeGrid::parse("0:2:0.5").unwrap();
        assert_eq!(grid.times().unwrap(), [0.0, 0.5, 1.0, 1.5, 2.0]);
        assert!(TimeGrid::parse("0:2")
            .unwrap_err()
            .to_string()
            .contains("START:END:STEP"));
        assert!(TimeGrid::parse("2:0:1")
            .unwrap_err()
            .to_string()
            .contains("runs forward"));
        assert!(TimeGrid::parse("0:1e9:1")
            .unwrap_err()
            .to_string()
            .contains("at most"));
    }
}
