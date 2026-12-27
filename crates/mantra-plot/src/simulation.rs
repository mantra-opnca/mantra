//! Plots built from a simulation report (issue #189, Stage 1): simulated observations and the
//! template predictions against time, by subject and replicate, each record state in its own
//! series, failures counted in the notes rather than dropped.

use crate::fit::role_of;
use crate::{builder, Figure, Geom, RecordIdentity, Scale, SeriesData, SeriesRole};
use mantra_engine::SimulationReport;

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

fn endpoint_of(record: &mantra_engine::SimulatedRecord) -> Option<String> {
    record.endpoint.as_ref().map(|e| e.0.clone())
}

/// Simulated observations against time for `subject` (or every subject) in `replicate` (or
/// every replicate), by record state, with the template prediction of one subject and
/// replicate as a line. A record without a simulated value (a missing template record, a
/// censored draw reported at its limit) is counted. Under `SampledValue::Predictions` each record
/// is drawn at its prediction, in its own state's layer. Several endpoints are split by `layout`.
pub fn simulated_observations(
    report: &SimulationReport,
    subject: Option<&str>,
    replicate: Option<usize>,
    value: SampledValue,
    layout: crate::GroupLayout,
) -> Result<Figure, String> {
    let what = match value {
        SampledValue::Observations => "Simulated observations",
        SampledValue::Predictions => "Simulated predictions",
    };
    let title = match (subject, replicate) {
        (Some(s), Some(r)) => format!("{what} (subject {s}, replicate {r})"),
        (Some(s), None) => format!("{what} (subject {s}, every replicate)"),
        (None, Some(r)) => format!("{what} (replicate {r})"),
        (None, None) => what.to_string(),
    };
    let mut figure = Figure::new(
        title,
        Scale::continuous("Time"),
        Scale::continuous(value.axis()),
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
        for record in chosen.clone().filter(|r| role_of(r.record_state) == role) {
            match value.of(record) {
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
                        endpoint: endpoint_of(record),
                    },
                ),
                None => without_value += 1,
            }
        }
        if !series.is_empty() {
            figure.push_series(series);
        }
    }
    if value == SampledValue::Predictions {
        // The points are the predictions: a line through them would draw them twice.
    } else if let (Some(_), Some(k)) = (subject, replicate) {
        // One line per endpoint: a prediction is never joined across endpoints.
        let mut predicted = SeriesData::new("prediction", SeriesRole::Predicted, Geom::Line);
        let mut lines = Vec::new();
        for record in chosen.clone().filter(|r| r.replicate == k) {
            predicted.push_record(
                record.time,
                record.prediction,
                format!(
                    "{} replicate {k} row {}",
                    record.subject.0, record.source_row
                ),
                RecordIdentity {
                    subject: Some(record.subject.0.clone()),
                    source_row: Some(record.source_row as u64),
                    replicate: Some(k as u64),
                    endpoint: endpoint_of(record),
                },
            );
            lines.push(endpoint_of(record).unwrap_or_default());
        }
        if lines.iter().any(|e| !e.is_empty()) {
            predicted.group = Some(lines);
        }
        if !predicted.is_empty() {
            figure.push_series(predicted);
        }
    } else if chosen.clone().next().is_some() {
        figure
            .notes
            .push("select a subject and a replicate to draw the prediction".into());
    }
    if without_value > 0 && without_value == chosen.clone().count() {
        figure.notes.push(NO_OBSERVATIONS.into());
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
    crate::split_by_endpoint(&mut figure, layout)?;
    Ok(figure)
}

/// Every subject-replicate's prediction (the template prediction at its sampled random effects)
/// against time as its own line, one per endpoint: the simulated trajectories behind a check.
/// `limit` keeps the first trajectories in (replicate, subject) order and the notes say how many
/// were left out. Several endpoints are split by `layout`.
pub fn trajectories(
    report: &SimulationReport,
    subject: Option<&str>,
    limit: usize,
    layout: crate::GroupLayout,
) -> Result<Figure, String> {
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
            lines.push_record(
                r.time,
                r.prediction,
                format!(
                    "{} replicate {} row {}",
                    r.subject.0, r.replicate, r.source_row
                ),
                RecordIdentity {
                    subject: Some(r.subject.0.clone()),
                    source_row: Some(r.source_row as u64),
                    replicate: Some(r.replicate as u64),
                    endpoint: endpoint_of(r),
                },
            );
            groups.push(match &r.endpoint {
                Some(e) => format!("{} replicate {} {}", r.subject.0, r.replicate, e.0),
                None => format!("{} replicate {}", r.subject.0, r.replicate),
            });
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
    crate::split_by_endpoint(&mut figure, layout)?;
    Ok(figure)
}

/// At each distinct time of each endpoint, the `lower`, median and `upper` quantiles (type 7) of
/// the simulated observations (or, by `value`, the predictions, which carry no residual noise) of
/// every subject and replicate, the outer pair a ribbon and the
/// middle a line: a pooled envelope by time point, not a VPC (no binning, no observed statistic).
/// Endpoints are never pooled together (each keeps its own unit); several are split by `layout`.
/// A time with fewer than `minimum` simulated values has no envelope point and is named.
pub fn envelope(
    report: &SimulationReport,
    lower: f64,
    upper: f64,
    minimum: usize,
    value: SampledValue,
    layout: crate::GroupLayout,
) -> Result<Figure, String> {
    use mantra_types::quantile::{quantile, QuantileType};
    let mut figure = Figure::new(
        match value {
            SampledValue::Observations => "Simulated envelope by time",
            SampledValue::Predictions => "Envelope of the predictions by time",
        },
        Scale::continuous("Time"),
        Scale::continuous(value.axis()),
    );
    builder::stamp(&mut figure, "simulated_envelope");
    figure.provenance.model_semantic_hash = Some(report.model_hash.clone());
    let mut endpoints: Vec<Option<String>> = Vec::new();
    for r in &report.records {
        let e = endpoint_of(r);
        if !endpoints.contains(&e) {
            endpoints.push(e);
        }
    }
    let (mut t, mut lo, mut mid, mut hi, mut of) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut sparse = Vec::new();
    let mut without_value = 0usize;
    for endpoint in &endpoints {
        let records: Vec<_> = report
            .records
            .iter()
            .filter(|r| endpoint_of(r) == *endpoint)
            .collect();
        let mut times: Vec<f64> = records.iter().map(|r| r.time).collect();
        times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        times.dedup();
        for time in &times {
            let at: Vec<_> = records.iter().filter(|r| r.time == *time).collect();
            let values: Vec<f64> = at.iter().filter_map(|r| value.of(r)).collect();
            without_value += at.len() - values.len();
            if values.len() < minimum {
                sparse.push(match endpoint {
                    Some(e) => format!("{e} at {time} ({} values)", values.len()),
                    None => format!("{time} ({} values)", values.len()),
                });
                continue;
            }
            t.push(*time);
            lo.push(quantile(&values, lower, QuantileType::Type7).0);
            mid.push(quantile(&values, 0.5, QuantileType::Type7).0);
            hi.push(quantile(&values, upper, QuantileType::Type7).0);
            of.push(endpoint.clone());
        }
    }
    let identity: Vec<RecordIdentity> = of
        .iter()
        .map(|e| RecordIdentity {
            endpoint: e.clone(),
            ..RecordIdentity::default()
        })
        .collect();
    // Several endpoints are each their own ribbon and line.
    let lines: Option<Vec<String>> =
        (endpoints.len() > 1).then(|| of.iter().map(|e| e.clone().unwrap_or_default()).collect());
    let stat = crate::StatRecord {
        transform: "quantiles_by_time".into(),
        algorithm: Some(format!("Hyndman-Fan type 7 quantiles of the {} pooled over subjects, replicates and record states at each distinct time of each endpoint", value.plural())),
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
                "{:.0}th to {:.0}th percentile of the {} at each time",
                100.0 * lower,
                100.0 * upper,
                value.plural()
            ))
        },
        xmin: None,
        xmax: None,
        ymin: Some(lo),
        ymax: Some(hi),
    });
    band.stat = stat.clone();
    band.identity = identity.clone();
    band.group = lines.clone();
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
    median.identity = identity;
    median.group = lines;
    figure.push_series(median);
    if without_value > 0 && without_value == report.records.len() {
        figure.notes.push(NO_OBSERVATIONS.into());
    }
    if !sparse.is_empty() {
        figure.notes.push(format!(
            "no envelope where fewer than {minimum} values: {}",
            sparse.join(", ")
        ));
    }
    if without_value > 0 {
        figure.notes.push(format!(
            "{without_value} records have no simulated value and are in no quantile"
        ));
    }
    let grid = report.records.iter().filter(|r| r.grid).count();
    if grid > 0 {
        figure.notes.push(format!(
            "{grid} of the records are the simulation's time grid, pooled with the design's"
        ));
    }
    let failures = report.failures.len();
    if failures > 0 {
        figure.notes.push(format!(
            "{failures} subject-replicate simulations failed and are in the denominator"
        ));
    }
    crate::split_by_endpoint(&mut figure, layout)?;
    Ok(figure)
}

/// Which simulated value a sample takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampledValue {
    /// The simulated observation (with residual noise where the simulation drew it).
    Observations,
    /// The prediction at the subject-replicate's sampled random effects (no residual noise).
    Predictions,
}

impl SampledValue {
    fn of(self, record: &mantra_engine::SimulatedRecord) -> Option<f64> {
        match self {
            Self::Observations => record.simulated_observation,
            Self::Predictions => Some(record.prediction),
        }
    }

    /// The value axis, which says when what is drawn carries no residual noise (issue #478).
    fn axis(self) -> &'static str {
        match self {
            Self::Observations => "Simulated observation",
            Self::Predictions => "Prediction (without residual noise)",
        }
    }

    fn plural(self) -> &'static str {
        match self {
            Self::Observations => "simulated observations",
            Self::Predictions => "predictions",
        }
    }
}

/// What a figure with nothing to draw says of a simulation whose records are all scheduled
/// samples without a value (issue #478).
const NO_OBSERVATIONS: &str = "no record has a simulated observation: a sample scheduled without \
     a value is a missing record, which is predicted and never given an observation; the \
     predictions, which carry no residual noise, are drawn under `--values predictions`";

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
        match value.of(r) {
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
    use mantra_engine::PredictionRecordState;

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
        let all = crate::flat(
            &simulated_observations(
                &report,
                None,
                None,
                SampledValue::Observations,
                crate::GroupLayout::Panels,
            )
            .unwrap(),
        );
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
        let one = crate::flat(
            &simulated_observations(
                &report,
                Some(&names[0]),
                Some(0),
                SampledValue::Observations,
                crate::GroupLayout::Panels,
            )
            .unwrap(),
        );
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
        let replicate_only = crate::flat(
            &simulated_observations(
                &report,
                None,
                Some(1),
                SampledValue::Observations,
                crate::GroupLayout::Panels,
            )
            .unwrap(),
        );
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
        let spec = crate::flat(
            &simulated_observations(
                &report,
                None,
                None,
                SampledValue::Observations,
                crate::GroupLayout::Panels,
            )
            .unwrap(),
        );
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
        assert!(crate::flat(
            &simulated_observations(
                &report,
                Some(&names[0]),
                None,
                SampledValue::Observations,
                crate::GroupLayout::Panels
            )
            .unwrap()
        )
        .title
        .contains("every replicate"));
        assert!(crate::flat(
            &simulated_observations(
                &report,
                None,
                Some(2),
                SampledValue::Observations,
                crate::GroupLayout::Panels
            )
            .unwrap()
        )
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
        let spec = crate::flat(
            &simulated_observations(
                &report,
                None,
                None,
                SampledValue::Observations,
                crate::GroupLayout::Panels,
            )
            .unwrap(),
        );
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
        let spec = crate::flat(
            &simulated_observations(
                &total,
                None,
                None,
                SampledValue::Observations,
                crate::GroupLayout::Panels,
            )
            .unwrap(),
        );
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
mod endpoint_tests {
    use super::*;
    use crate::{FacetScales, GroupLayout};

    /// The oral replicates with each record given one of two endpoints by its row's parity.
    fn two_endpoints() -> SimulationReport {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/simulation/reports/oral_simulation_replicates.json"
        ))
        .unwrap();
        let mut value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        for record in value["records"].as_array_mut().unwrap() {
            let row = record["source_row"].as_u64().unwrap();
            record["endpoint"] =
                serde_json::json!(if row % 2 == 0 { "parent" } else { "metabolite" });
        }
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn an_envelope_is_formed_per_endpoint_and_never_pools_two() {
        use mantra_types::quantile::{quantile, QuantileType};
        let report = two_endpoints();
        let figure = envelope(
            &report,
            0.05,
            0.95,
            1,
            SampledValue::Observations,
            GroupLayout::Panels,
        )
        .unwrap();
        assert!(matches!(
            &figure.facet,
            Some(crate::Facet::Wrap { scales: FacetScales::FreeY, variables, .. })
                if variables[0].column == "endpoint" && variables[0].levels.len() == 2
        ));
        let median = figure
            .layers
            .iter()
            .find(|l| l.name == "median of the simulations")
            .unwrap();
        let table = figure.table(median.table.as_deref().unwrap()).unwrap();
        let (x, y, e) = (
            table.column("x").unwrap(),
            table.column("y").unwrap(),
            table.column("endpoint").unwrap(),
        );
        for row in 0..table.rows() {
            let (time, endpoint) = (
                x.values.number_at(row).unwrap(),
                e.values.text_at(row).unwrap(),
            );
            let values: Vec<f64> = report
                .records
                .iter()
                .filter(|r| r.time == time && r.endpoint.as_ref().is_some_and(|x| x.0 == endpoint))
                .filter_map(|r| r.simulated_observation)
                .collect();
            assert_eq!(
                y.values.number_at(row),
                quantile(&values, 0.5, QuantileType::Type7).0,
                "{endpoint} at {time}"
            );
        }
        // Overlaid, the endpoints share one panel in their own colours, each line its own.
        let overlay = envelope(
            &report,
            0.05,
            0.95,
            1,
            SampledValue::Observations,
            GroupLayout::Overlay,
        )
        .unwrap();
        assert!(overlay.facet.is_none() && overlay.fill.is_some());
        assert!(
            overlay.problems(&[]).is_empty(),
            "{:?}",
            overlay.problems(&[])
        );
    }

    #[test]
    fn a_trajectory_or_prediction_line_never_joins_two_endpoints() {
        let report = two_endpoints();
        let figure = trajectories(&report, None, 3, GroupLayout::Panels).unwrap();
        let layer = &figure.layers[0];
        let table = figure.table(layer.table.as_deref().unwrap()).unwrap();
        let group = table
            .column(layer.mapping.group.as_deref().unwrap())
            .unwrap();
        let endpoint = table.column("endpoint").unwrap();
        let mut seen = std::collections::BTreeMap::new();
        for row in 0..table.rows() {
            let e = endpoint.values.text_at(row).unwrap();
            let g = group.values.text_at(row).unwrap().to_string();
            assert_eq!(seen.entry(g).or_insert(e.to_string()), e);
        }
        let subject = subjects(&report)[0].clone();
        let one = simulated_observations(
            &report,
            Some(&subject),
            Some(0),
            SampledValue::Observations,
            GroupLayout::Overlay,
        )
        .unwrap();
        let line = one
            .layers
            .iter()
            .find(|l| l.role == SeriesRole::Predicted)
            .unwrap();
        assert!(line.mapping.group.is_some());
        assert!(one.problems(&[]).is_empty(), "{:?}", one.problems(&[]));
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
