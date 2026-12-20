//! Plots built from a canonical event document: the event timeline and observations against
//! time. Every record state keeps its own series; nothing is merged or dropped silently, and a
//! record that has no value to plot is counted in the spec's notes.

use crate::{builder, Figure, Geom, RecordIdentity, Scale, SeriesData, SeriesRole};
use mantra_data::{CanonicalEventDocument, EventKind, EventRecord};

fn role_of(record: &EventRecord) -> SeriesRole {
    match &record.event {
        EventKind::Dose { .. }
        | EventKind::BolusDose { .. }
        | EventKind::ExtravascularDose { .. }
        | EventKind::InfusionStart { .. }
        | EventKind::InfusionStop { .. } => SeriesRole::Dose,
        EventKind::Observation { .. } => SeriesRole::Observed,
        EventKind::CensoredObservation { .. } => SeriesRole::Censored,
        EventKind::AggregateObservation { .. } => SeriesRole::Aggregate,
        EventKind::MissingObservation => SeriesRole::Missing,
        EventKind::ExcludedObservation { .. } => SeriesRole::Excluded,
        EventKind::Reset { .. } => SeriesRole::Reset,
        EventKind::CovariateMeasurement { .. } => SeriesRole::CovariateMeasurement,
        EventKind::SeriesEvent { .. }
        | EventKind::CovariateValue { .. }
        | EventKind::StateStart { .. }
        | EventKind::CalendarOrigin { .. }
        | EventKind::OccasionSwitch { .. }
        | EventKind::AnalysisProbe { .. } => SeriesRole::Event,
    }
}

/// The value a record contributes to a value-against-time plot, if it has one: an observation's
/// value, a censored record's bounding limit, an excluded record's value where it kept one, an
/// aggregate's reported summary.
fn plotted_value(record: &EventRecord) -> Option<f64> {
    match &record.event {
        EventKind::Observation { value } => Some(*value),
        EventKind::CensoredObservation { lloq, uloq, .. } => lloq.or(*uloq),
        EventKind::ExcludedObservation { value, .. } => *value,
        EventKind::AggregateObservation {
            value, lloq, uloq, ..
        } => value.or(*lloq).or(*uloq),
        // Only the four observation-class states above are plotted against time.
        _ => None,
    }
}

const TIMELINE_ROLES: [SeriesRole; 9] = [
    SeriesRole::Dose,
    SeriesRole::Observed,
    SeriesRole::Censored,
    SeriesRole::Aggregate,
    SeriesRole::Missing,
    SeriesRole::Excluded,
    SeriesRole::Reset,
    SeriesRole::Event,
    SeriesRole::CovariateMeasurement,
];

fn selected<'a>(
    document: &'a CanonicalEventDocument,
    subject: Option<&'a str>,
) -> impl Iterator<Item = &'a EventRecord> + 'a {
    document
        .records
        .iter()
        .filter(move |record| subject.is_none_or(|id| record.subject.0 == id))
}

fn identity(record: &EventRecord) -> RecordIdentity {
    RecordIdentity {
        subject: Some(record.subject.0.clone()),
        source_row: Some(record.source_row as u64),
        replicate: None,
        endpoint: record.endpoint.as_ref().map(|e| e.0.clone()),
    }
}

fn time_scale(document: &CanonicalEventDocument) -> Scale {
    Scale::continuous("Time").with_unit(document.units.as_ref().map(|u| u.time.clone()))
}

/// Every record of `subject` (or of the document) as a marker on the time axis, one series per
/// record state. The y axis is the record state, a discrete scale whose levels are the states
/// present, the dose lane first (on top): two states at one time never share a lane, and the
/// y axis is not a quantity.
pub fn event_timeline(document: &CanonicalEventDocument, subject: Option<&str>) -> Figure {
    let title = match subject {
        Some(id) => format!("Event timeline (subject {id})"),
        None => "Event timeline".to_string(),
    };
    let present: Vec<SeriesRole> = TIMELINE_ROLES
        .into_iter()
        .filter(|role| selected(document, subject).any(|r| role_of(r) == *role))
        .collect();
    let mut figure = Figure::new(
        title,
        time_scale(document),
        Scale::Discrete {
            label: "record state".into(),
            levels: present.iter().map(|r| r.word().to_string()).collect(),
        },
    );
    builder::stamp(&mut figure, "event_timeline");
    figure.provenance.subject = subject.map(str::to_string);
    for role in present {
        let geom = if role == SeriesRole::Dose {
            Geom::Tick
        } else {
            Geom::Point
        };
        let mut series = SeriesData::new(role.word(), role, geom);
        for record in selected(document, subject).filter(|r| role_of(r) == role) {
            series.push_level(record.time, role.word());
            let n = series.len();
            series.labels.resize(n - 1, String::new());
            series
                .labels
                .push(format!("{} row {}", record.subject.0, record.source_row));
            series.identity.push(identity(record));
        }
        figure.push_series(series);
    }
    figure
}

/// Observation-class records of `subject` (or of the document) against time: observed values,
/// censored records at their bounding limit, excluded records at the value they kept, aggregate
/// summaries. Missing records and excluded records with no value are counted in the notes.
pub fn observations_vs_time(document: &CanonicalEventDocument, subject: Option<&str>) -> Figure {
    let title = match subject {
        Some(id) => format!("Observations (subject {id})"),
        None => "Observations".to_string(),
    };
    let mut figure = Figure::new(
        title,
        time_scale(document),
        Scale::continuous("Observation")
            .with_unit(document.units.as_ref().map(|u| u.concentration.clone())),
    );
    builder::stamp(&mut figure, "observations_vs_time");
    figure.provenance.subject = subject.map(str::to_string);
    let mut without_value = 0usize;
    let mut missing = 0usize;
    for role in [
        SeriesRole::Observed,
        SeriesRole::Censored,
        SeriesRole::Aggregate,
        SeriesRole::Excluded,
    ] {
        let mut series = SeriesData::new(role.word(), role, Geom::Point);
        for record in selected(document, subject).filter(|r| role_of(r) == role) {
            match plotted_value(record) {
                Some(value) => series.push_record(
                    record.time,
                    value,
                    format!("{} row {}", record.subject.0, record.source_row),
                    identity(record),
                ),
                None => without_value += 1,
            }
        }
        if !series.is_empty() {
            figure.push_series(series);
        }
    }
    for record in selected(document, subject) {
        if role_of(record) == SeriesRole::Missing {
            missing += 1;
        }
    }
    if missing > 0 {
        figure.notes.push(format!(
            "{missing} missing observation records are not drawn"
        ));
    }
    if without_value > 0 {
        figure.notes.push(format!(
            "{without_value} observation-class records have no value to draw"
        ));
    }
    figure
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::load_event_document;

    fn oral() -> CanonicalEventDocument {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        load_event_document(&bytes).unwrap().document
    }

    #[test]
    fn the_timeline_keeps_each_record_state_in_its_own_series() {
        let document = oral();
        let figure = event_timeline(&document, None);
        assert!(
            figure.problems(&[]).is_empty(),
            "{:?}",
            figure.problems(&[])
        );
        let spec = crate::flat(&figure);
        assert_eq!(spec.kind, crate::v1alpha1::PlotKind::Timeline);
        assert_eq!(spec.point_count(), document.records.len());
        let roles: Vec<SeriesRole> = spec.series.iter().map(|s| s.role).collect();
        assert!(roles.contains(&SeriesRole::Dose));
        assert!(roles.contains(&SeriesRole::Observed));
        let doses = spec
            .series
            .iter()
            .find(|s| s.role == SeriesRole::Dose)
            .unwrap();
        assert_eq!(doses.marker, crate::v1alpha1::Marker::Tick);
        assert_eq!(doses.labels.len(), doses.points.len());
        // Lanes: the i-th of n series present sits at y = n - 1 - i, the dose lane on top.
        let lanes = spec.series.len();
        assert!(lanes >= 2);
        for (i, series) in spec.series.iter().enumerate() {
            let lane = (lanes - 1 - i) as f64;
            assert!(
                series.points.iter().all(|p| p.y == lane),
                "{} is lane {lane}",
                series.name
            );
        }
        assert_eq!(spec.y.label, "record state");
        let json = serde_json::to_string(&figure).unwrap();
        let back: Figure = serde_json::from_str(&json).unwrap();
        assert_eq!(back, figure);
    }

    #[test]
    fn observations_count_what_they_cannot_draw() {
        let mut document = oral();
        let first = document.records[0].subject.clone();
        document.records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            subject: first.clone(),
            time: 99.0,
            order: None,
            source_row: 9_999,
            endpoint: None,
            event: EventKind::MissingObservation,
        });
        document.records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            subject: first.clone(),
            time: 100.0,
            order: None,
            source_row: 10_000,
            endpoint: None,
            event: EventKind::ExcludedObservation {
                value: None,
                reason: "assay failure".into(),
            },
        });
        let spec = crate::flat(&observations_vs_time(&document, Some(&first.0)));
        assert_eq!(spec.notes.len(), 2, "{:?}", spec.notes);
        assert!(spec.notes[0].starts_with("1 missing"));
        assert!(spec.series.iter().all(|s| s.role != SeriesRole::Missing));
        let all = crate::flat(&observations_vs_time(&document, None));
        assert!(all.point_count() > spec.point_count());
    }
}
