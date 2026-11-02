//! Plots built from a simulation report (issue #189, Stage 1): simulated observations and the
//! template predictions against time, by subject and replicate, each record state in its own
//! series, failures counted in the notes rather than dropped.

use crate::fit::role_of_state;
use crate::{builder, Figure, Geom, RecordIdentity, Scale, SeriesData, SeriesRole};
use mantra_engine::{PredictionRecordState, SimulationReport};

fn state_word(state: PredictionRecordState) -> &'static str {
    match state {
        PredictionRecordState::Observed => "observed",
        PredictionRecordState::Censored => "censored",
        PredictionRecordState::Aggregate => "aggregate",
        PredictionRecordState::Missing => "missing",
        PredictionRecordState::Excluded => "excluded",
    }
}

/// The subjects of a report, in first-appearance order.
pub fn subjects(report: &SimulationReport) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for record in &report.records {
        if !out.contains(&record.subject.0) {
            out.push(record.subject.0.clone());
        }
    }
    out
}

/// Simulated observations against time for `subject` (or every subject) in `replicate` (or
/// every replicate), by record state, with the template prediction of one subject and
/// replicate as a line. A record without a simulated value (a missing template record, a
/// censored draw reported at its limit) is counted.
pub fn simulated_observations(
    report: &SimulationReport,
    subject: Option<&str>,
    replicate: Option<usize>,
) -> Figure {
    let title = match (subject, replicate) {
        (Some(s), Some(r)) => format!("Simulated observations (subject {s}, replicate {r})"),
        (Some(s), None) => format!("Simulated observations (subject {s}, every replicate)"),
        (None, Some(r)) => format!("Simulated observations (replicate {r})"),
        (None, None) => "Simulated observations".to_string(),
    };
    let mut figure = Figure::new(
        title,
        Scale::continuous("Time"),
        Scale::continuous("Simulated observation"),
    );
    builder::stamp(&mut figure, "simulated_observations");
    figure.provenance.subject = subject.map(str::to_string);
    figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
    figure.provenance.model_id = Some(report.model_id.0.clone());
    let chosen = report.records.iter().filter(|r| {
        subject.is_none_or(|s| r.subject.0 == s) && replicate.is_none_or(|k| r.replicate == k)
    });
    let mut without_value = 0usize;
    for role in [
        SeriesRole::Observed,
        SeriesRole::Censored,
        SeriesRole::Aggregate,
        SeriesRole::Excluded,
        SeriesRole::Missing,
    ] {
        let mut series = SeriesData::new(role.word(), role, Geom::Point);
        for record in chosen
            .clone()
            .filter(|r| role_of_state(state_word(r.record_state)) == role)
        {
            match record.simulated_observation {
                Some(y) => series.push_record(
                    record.time,
                    y,
                    format!(
                        "{} replicate {} row {}",
                        record.subject.0, record.replicate, record.source_row
                    ),
                    RecordIdentity {
                        subject: Some(record.subject.0.clone()),
                        source_row: Some(record.source_row as u64),
                        replicate: Some(record.replicate as u64),
                        endpoint: record.endpoint.as_ref().map(|e| e.0.clone()),
                    },
                ),
                None => without_value += 1,
            }
        }
        if !series.is_empty() {
            figure.push_series(series);
        }
    }
    if let (Some(_), Some(k)) = (subject, replicate) {
        let mut predicted = SeriesData::new("prediction", SeriesRole::Predicted, Geom::Line);
        for record in chosen.clone().filter(|r| r.replicate == k) {
            predicted.push(record.time, record.prediction);
        }
        if !predicted.is_empty() {
            figure.push_series(predicted);
        }
    } else if chosen.clone().next().is_some() {
        figure
            .notes
            .push("select a subject and a replicate to draw the prediction".into());
    }
    if without_value > 0 {
        figure.notes.push(format!(
            "{without_value} records have no simulated value to draw"
        ));
    }
    let failures = report
        .failures
        .iter()
        .filter(|f| {
            subject.is_none_or(|s| f.subject.0 == s) && replicate.is_none_or(|k| f.replicate == k)
        })
        .count();
    if failures > 0 {
        figure.notes.push(format!(
            "{failures} subject-replicate simulations failed and are in the denominator"
        ));
    }
    if let Some(reason) = &report.simulation_failure {
        figure.notes.push(format!("simulation failed: {reason}"));
    }
    figure
}

/// Every subject-replicate's prediction (the template prediction at its sampled random effects)
/// against time as its own line: the simulated trajectories behind a check. `limit` keeps the
/// first trajectories in (replicate, subject) order and the notes say how many were left out.
pub fn trajectories(report: &SimulationReport, subject: Option<&str>, limit: usize) -> Figure {
    let mut figure = Figure::new(
        "Simulated trajectories",
        Scale::continuous("Time"),
        Scale::continuous("Prediction"),
    );
    builder::stamp(&mut figure, "simulated_trajectories");
    figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
    figure.provenance.model_id = Some(report.model_id.0.clone());
    figure.provenance.subject = subject.map(str::to_string);
    let mut keys: Vec<(usize, String)> = Vec::new();
    for r in report
        .records
        .iter()
        .filter(|r| subject.is_none_or(|s| r.subject.0 == s))
    {
        let key = (r.replicate, r.subject.0.clone());
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    let kept: Vec<&(usize, String)> = keys.iter().take(limit).collect();
    let mut lines = SeriesData::new("simulated trajectory", SeriesRole::Simulated, Geom::Line);
    let mut groups = Vec::new();
    for r in report.records.iter() {
        if kept
            .iter()
            .any(|(k, s)| *k == r.replicate && *s == r.subject.0)
        {
            lines.push(r.time, r.prediction);
            groups.push(format!("{} replicate {}", r.subject.0, r.replicate));
        }
    }
    lines.group = Some(groups);
    if !lines.is_empty() {
        figure.push_series(lines);
    }
    if keys.len() > kept.len() {
        figure.notes.push(format!(
            "{} of {} subject-replicate trajectories drawn (the first in replicate order)",
            kept.len(),
            keys.len()
        ));
    }
    let failures = report
        .failures
        .iter()
        .filter(|f| subject.is_none_or(|s| f.subject.0 == s))
        .count();
    if failures > 0 {
        figure.notes.push(format!(
            "{failures} subject-replicate simulations failed and are in the denominator"
        ));
    }
    figure
}

/// At each distinct time, the `levels` quantiles (type 7) of the simulated observations of
/// every subject and replicate, the outer pair a ribbon and the middle a line: a pooled
/// envelope by time point, not a VPC (no binning, no observed statistic). A time with fewer
/// than `minimum` simulated values has no envelope point and is named.
pub fn envelope(report: &SimulationReport, lower: f64, upper: f64, minimum: usize) -> Figure {
    use mantra_types::quantile::{quantile, QuantileType};
    let mut figure = Figure::new(
        "Simulated envelope by time",
        Scale::continuous("Time"),
        Scale::continuous("Simulated observation"),
    );
    builder::stamp(&mut figure, "simulated_envelope");
    figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
    let mut times: Vec<f64> = report.records.iter().map(|r| r.time).collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    times.dedup();
    let (mut t, mut lo, mut mid, mut hi) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut sparse = Vec::new();
    for time in &times {
        let values: Vec<f64> = report
            .records
            .iter()
            .filter(|r| r.time == *time)
            .filter_map(|r| r.simulated_observation)
            .collect();
        if values.len() < minimum {
            sparse.push(format!("{time} ({} values)", values.len()));
            continue;
        }
        t.push(*time);
        lo.push(quantile(&values, lower, QuantileType::Type7).0);
        mid.push(quantile(&values, 0.5, QuantileType::Type7).0);
        hi.push(quantile(&values, upper, QuantileType::Type7).0);
    }
    let stat = crate::StatRecord {
        transform: "quantiles_by_time".into(),
        algorithm: Some("Hyndman-Fan type 7 quantiles of the simulated observations pooled over subjects and replicates at each distinct time".into()),
        parameters: std::collections::BTreeMap::from([
            ("lower".to_string(), serde_json::json!(lower)),
            ("upper".to_string(), serde_json::json!(upper)),
            ("minimum_values".to_string(), serde_json::json!(minimum)),
        ]),
        source_table: None,
    };
    let mut band = SeriesData::new(
        format!(
            "{:.0}%–{:.0}% of the simulations",
            100.0 * lower,
            100.0 * upper
        ),
        SeriesRole::SimulatedStatistic,
        Geom::Ribbon,
    );
    band.x = crate::Positions::finite(t.clone());
    band.y = crate::Positions::Numbers(vec![None; t.len()]);
    band.interval = Some(crate::SeriesInterval {
        definition: crate::IntervalDefinition {
            source: Some("simulation replicates".into()),
            level: Some(upper - lower),
            qualification: crate::Qualification::NotStated,
            ..crate::IntervalDefinition::described(format!(
                "{:.0}th to {:.0}th percentile of the simulated observations at each time",
                100.0 * lower,
                100.0 * upper
            ))
        },
        xmin: None,
        xmax: None,
        ymin: Some(lo),
        ymax: Some(hi),
    });
    band.stat = stat.clone();
    let band_id = figure.push_series(band);
    if let Some(l) = figure.layers.iter_mut().find(|l| l.id == band_id) {
        l.mapping.y = None;
    }
    let mut median = SeriesData::new(
        "median of the simulations",
        SeriesRole::SimulatedStatistic,
        Geom::Line,
    );
    median.x = crate::Positions::finite(t);
    median.y = crate::Positions::Numbers(mid);
    median.stat = stat;
    figure.push_series(median);
    if !sparse.is_empty() {
        figure.notes.push(format!(
            "no envelope where fewer than {minimum} values: {}",
            sparse.join(", ")
        ));
    }
    let failures = report.failures.len();
    if failures > 0 {
        figure.notes.push(format!(
            "{failures} subject-replicate simulations failed and are in the denominator"
        ));
    }
    figure
}

/// Which simulated value a sample takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampledValue {
    /// The simulated observation (with residual noise where the simulation drew it).
    Observations,
    /// The prediction at the subject-replicate's sampled random effects (no residual noise).
    Predictions,
}

/// A simulation's values grouped by time, for a time ridgeline: the records of its time grid
/// (or every record, `grid_only` false), each record's simulated observation or prediction,
/// within `window` (times re-based to the window's start, so a first-dose and a steady-state
/// window line up) and labelled `group`. Returns the samples and what a reader must know (failed
/// simulations, records without a value).
pub fn time_samples(
    report: &SimulationReport,
    group: &str,
    value: SampledValue,
    window: Option<(f64, f64)>,
    grid_only: bool,
) -> (Vec<crate::distribution::TimeSample>, Vec<String>) {
    let mut by_time: std::collections::BTreeMap<u64, (f64, Vec<f64>)> =
        std::collections::BTreeMap::new();
    let mut without = 0usize;
    for r in report.records.iter().filter(|r| !grid_only || r.grid) {
        let time = match window {
            Some((start, end)) if r.time < start || r.time > end => continue,
            Some((start, _)) => r.time - start,
            None => r.time,
        };
        let v = match value {
            SampledValue::Observations => r.simulated_observation,
            SampledValue::Predictions => Some(r.prediction),
        };
        match v {
            Some(v) => by_time
                .entry(time.to_bits())
                .or_insert((time, Vec::new()))
                .1
                .push(v),
            None => without += 1,
        }
    }
    let mut samples: Vec<crate::distribution::TimeSample> = by_time
        .into_values()
        .map(|(time, values)| crate::distribution::TimeSample {
            group: group.to_string(),
            time,
            values,
        })
        .collect();
    samples.sort_by(|a, b| {
        a.time
            .partial_cmp(&b.time)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut notes = Vec::new();
    if without > 0 {
        notes.push(format!(
            "{group}: {without} records have no simulated value"
        ));
    }
    if !report.failures.is_empty() {
        notes.push(format!(
            "{group}: {} subject-replicate simulations failed and are not in its ridges",
            report.failures.len()
        ));
    }
    if grid_only && report.provenance.sample_grid.is_none() {
        notes.push(format!("{group}: the simulation has no time grid"));
    }
    (samples, notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report() -> SimulationReport {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/simulation/reports/oral_simulation_replicates.json"
        ))
        .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[test]
    fn a_report_plots_by_subject_and_replicate_with_the_prediction_only_for_one_of_each() {
        let report = report();
        let names = subjects(&report);
        assert!(!names.is_empty());
        let all = crate::flat(&simulated_observations(&report, None, None));
        let with_value = report
            .records
            .iter()
            .filter(|r| r.simulated_observation.is_some())
            .count();
        assert_eq!(all.point_count(), with_value);
        let without = report.records.len() - with_value;
        assert!(
            without > 0,
            "the fixture holds records with no simulated value"
        );
        assert!(
            all.notes
                .iter()
                .any(|n| n.starts_with(&format!("{without} records have no simulated value"))),
            "{:?}",
            all.notes
        );
        assert!(all.series.iter().all(|s| s.role != SeriesRole::Predicted));
        let one = crate::flat(&simulated_observations(&report, Some(&names[0]), Some(0)));
        let per_replicate: Vec<_> = report
            .records
            .iter()
            .filter(|r| r.subject.0 == names[0] && r.replicate == 0)
            .collect();
        let drawn = per_replicate
            .iter()
            .filter(|r| r.simulated_observation.is_some())
            .count();
        assert_eq!(one.point_count(), drawn + per_replicate.len());
        assert!(one.series.iter().any(|s| s.role == SeriesRole::Predicted));
        assert!(!one.notes.iter().any(|n| n.contains("select a subject")));
        let replicate_only = crate::flat(&simulated_observations(&report, None, Some(1)));
        assert_eq!(
            replicate_only.point_count(),
            report
                .records
                .iter()
                .filter(|r| r.replicate == 1 && r.simulated_observation.is_some())
                .count()
        );
    }

    #[test]
    fn failures_are_counted_in_the_notes() {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/error-handling/reports/simulation_partial_success.json"
        ))
        .unwrap();
        let report: SimulationReport = serde_json::from_slice(&bytes).unwrap();
        assert!(!report.failures.is_empty());
        let spec = crate::flat(&simulated_observations(&report, None, None));
        assert!(
            spec.notes
                .iter()
                .any(|n| n.contains("failed and are in the denominator")),
            "{:?}",
            spec.notes
        );
    }

    #[test]
    fn titles_name_the_selection_every_state_keeps_its_series_and_a_total_failure_is_a_note() {
        let mut report = report();
        let names = subjects(&report);
        assert!(
            crate::flat(&simulated_observations(&report, Some(&names[0]), None))
                .title
                .contains("every replicate")
        );
        assert!(crate::flat(&simulated_observations(&report, None, Some(2)))
            .title
            .ends_with("(replicate 2)"));
        for (i, state) in [
            PredictionRecordState::Aggregate,
            PredictionRecordState::Missing,
            PredictionRecordState::Excluded,
        ]
        .iter()
        .enumerate()
        {
            report.records[i].record_state = *state;
        }
        let spec = crate::flat(&simulated_observations(&report, None, None));
        let roles: Vec<SeriesRole> = spec.series.iter().map(|s| s.role).collect();
        for role in [
            SeriesRole::Aggregate,
            SeriesRole::Missing,
            SeriesRole::Excluded,
        ] {
            assert!(roles.contains(&role), "{roles:?}");
        }
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/error-handling/reports/simulation_total_failure.json"
        ))
        .unwrap();
        let total: SimulationReport = serde_json::from_slice(&bytes).unwrap();
        let spec = crate::flat(&simulated_observations(&total, None, None));
        assert!(
            spec.notes
                .iter()
                .any(|n| n.starts_with("simulation failed:")),
            "{:?}",
            spec.notes
        );
    }
}

#[cfg(test)]
mod grid_tests {
    use super::*;

    #[test]
    fn time_samples_take_the_grid_rebase_a_window_and_count_failures() {
        let mut report: SimulationReport = serde_json::from_slice(
            &std::fs::read(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../validation/simulation/reports/oral_simulation_replicates.json"
            ))
            .unwrap(),
        )
        .unwrap();
        // Mark the 8 h records as a grid's: only they are taken.
        for r in report.records.iter_mut() {
            r.grid = r.time == 8.0;
        }
        let (grid, notes) = time_samples(&report, "g", SampledValue::Predictions, None, true);
        assert_eq!(grid.len(), 1);
        assert_eq!(grid[0].time, 8.0);
        assert_eq!(
            grid[0].values.len(),
            report.records.iter().filter(|r| r.time == 8.0).count()
        );
        assert!(notes.iter().any(|n| n.contains("has no time grid")));
        let (window, _) = time_samples(
            &report,
            "g",
            SampledValue::Predictions,
            Some((4.0, 24.0)),
            false,
        );
        assert_eq!(window[0].time, 0.0, "re-based to the window's start");
        assert!(window.iter().all(|s| s.time <= 20.0));
    }
}
