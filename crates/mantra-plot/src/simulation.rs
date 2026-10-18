//! Plots built from a simulation report (issue #189, Stage 1): simulated observations and the
//! template predictions against time, by subject and replicate, each record state in its own
//! series, failures counted in the notes rather than dropped.

use crate::fit::role_of_state;
use crate::{Axis, Marker, PlotKind, PlotSpec, Point, Series, SeriesRole};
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
) -> PlotSpec {
    let title = match (subject, replicate) {
        (Some(s), Some(r)) => format!("Simulated observations (subject {s}, replicate {r})"),
        (Some(s), None) => format!("Simulated observations (subject {s}, every replicate)"),
        (None, Some(r)) => format!("Simulated observations (replicate {r})"),
        (None, None) => "Simulated observations".to_string(),
    };
    let mut spec = PlotSpec::new(
        title,
        PlotKind::Scatter,
        Axis::new("Time"),
        Axis::new("Simulated observation"),
    );
    spec.provenance.subject = subject.map(str::to_string);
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
        let mut series = Series {
            name: role.word().to_string(),
            role,
            marker: Marker::Point,
            points: Vec::new(),
            labels: Vec::new(),
            uncertainty: None,
        };
        for record in chosen
            .clone()
            .filter(|r| role_of_state(state_word(r.record_state)) == role)
        {
            match record.simulated_observation {
                Some(y) => {
                    series.points.push(Point { x: record.time, y });
                    series.labels.push(format!(
                        "{} replicate {} row {}",
                        record.subject.0, record.replicate, record.source_row
                    ));
                }
                None => without_value += 1,
            }
        }
        if !series.points.is_empty() {
            spec.series.push(series);
        }
    }
    if let (Some(_), Some(k)) = (subject, replicate) {
        let mut predicted = Series {
            name: "prediction".into(),
            role: SeriesRole::Predicted,
            marker: Marker::Line,
            points: Vec::new(),
            labels: Vec::new(),
            uncertainty: None,
        };
        for record in chosen.clone().filter(|r| r.replicate == k) {
            predicted.points.push(Point {
                x: record.time,
                y: record.prediction,
            });
        }
        if !predicted.points.is_empty() {
            spec.series.push(predicted);
        }
    } else if chosen.clone().next().is_some() {
        spec.notes
            .push("select a subject and a replicate to draw the prediction".into());
    }
    if without_value > 0 {
        spec.notes.push(format!(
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
        spec.notes.push(format!(
            "{failures} subject-replicate simulations failed and are in the denominator"
        ));
    }
    if let Some(reason) = &report.simulation_failure {
        spec.notes.push(format!("simulation failed: {reason}"));
    }
    spec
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
        let all = simulated_observations(&report, None, None);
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
        let one = simulated_observations(&report, Some(&names[0]), Some(0));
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
        let replicate_only = simulated_observations(&report, None, Some(1));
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
        let spec = simulated_observations(&report, None, None);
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
        assert!(simulated_observations(&report, Some(&names[0]), None)
            .title
            .contains("every replicate"));
        assert!(simulated_observations(&report, None, Some(2))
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
        let spec = simulated_observations(&report, None, None);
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
        let spec = simulated_observations(&total, None, None);
        assert!(
            spec.notes
                .iter()
                .any(|n| n.starts_with("simulation failed:")),
            "{:?}",
            spec.notes
        );
    }
}
