//! Every series role has a glyph, an ASCII stand-in and a word; a spec knows its bounds; the
//! timeline builder places every record kind in its role.

use mantra_data::{DoseAdministration, EventKind, EventRecord};
use mantra_plot::timeline::{event_timeline, observations_vs_time};
use mantra_plot::{Axis, PlotKind, PlotSpec, Point, SeriesRole};
use mantra_types::SubjectId;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const ROLES: [SeriesRole; 16] = [
    SeriesRole::Observed,
    SeriesRole::Predicted,
    SeriesRole::PopulationPredicted,
    SeriesRole::Censored,
    SeriesRole::Excluded,
    SeriesRole::Missing,
    SeriesRole::Aggregate,
    SeriesRole::Dose,
    SeriesRole::Reset,
    SeriesRole::Event,
    SeriesRole::Iteration,
    SeriesRole::RejectedIteration,
    SeriesRole::Eigenvalue,
    SeriesRole::Failed,
    SeriesRole::Estimate,
    SeriesRole::Other,
];

#[test]
fn every_role_has_a_glyph_an_ascii_stand_in_and_a_word() {
    let mut words = std::collections::BTreeSet::new();
    for role in ROLES {
        assert!(!role.glyph().is_empty());
        assert!(
            role.ascii().is_ascii() && !role.ascii().is_empty(),
            "{role:?}"
        );
        assert!(!role.word().is_empty());
        words.insert(role.word());
    }
    // The record states are never merged: each has its own word.
    for word in [
        "observed",
        "censored",
        "excluded",
        "missing",
        "aggregate",
        "dose",
    ] {
        assert!(words.contains(word), "{word}");
    }
    assert_ne!(SeriesRole::Censored.glyph(), SeriesRole::Observed.glyph());
    assert_ne!(SeriesRole::Excluded.ascii(), SeriesRole::Observed.ascii());
}

#[test]
fn a_spec_knows_its_bounds_and_point_count_and_skips_non_finite_points() {
    let mut spec = PlotSpec::new("t", PlotKind::Scatter, Axis::new("x"), Axis::new("y"));
    assert!(spec.bounds().is_none());
    assert_eq!(spec.point_count(), 0);
    let mut series = mantra_plot::Series {
        name: "s".into(),
        role: SeriesRole::Other,
        marker: mantra_plot::Marker::Point,
        points: vec![
            Point { x: 1.0, y: 5.0 },
            Point { x: 3.0, y: -2.0 },
            Point {
                x: f64::NAN,
                y: 100.0,
            },
            Point {
                x: 2.0,
                y: f64::INFINITY,
            },
        ],
        labels: vec![],
        uncertainty: None,
    };
    spec.series.push(series.clone());
    assert_eq!(spec.bounds(), Some(((1.0, 3.0), (-2.0, 5.0))));
    assert_eq!(spec.point_count(), 4);
    series.points.clear();
    spec.series.push(series);
    assert_eq!(spec.point_count(), 4);
}

fn record(subject: &str, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        nominal_time: None,
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row: 0,
        endpoint: None,
        event,
    }
}

#[test]
fn the_timeline_places_every_record_kind_in_its_own_role_and_reads_each_plotted_value() {
    let bytes = std::fs::read(root().join("fixtures/one_compartment_oral.events.json")).unwrap();
    let mut document = mantra_data::load_event_document(&bytes).unwrap().document;
    document.records = vec![
        record(
            "a",
            0.0,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: Some(50.0),
                duration: Some(2.0),
                lag: None,
                bioavailability: None,
                tags: BTreeMap::new(),
            },
        ),
        record("a", 0.0, EventKind::BolusDose { amount: 10.0 }),
        record("a", 0.5, EventKind::ExtravascularDose { amount: 20.0 }),
        record(
            "a",
            1.0,
            EventKind::InfusionStart {
                rate: 5.0,
                administration: DoseAdministration::Iv,
            },
        ),
        record(
            "a",
            2.0,
            EventKind::InfusionStop {
                rate: 5.0,
                administration: DoseAdministration::Iv,
            },
        ),
        record("a", 3.0, EventKind::Observation { value: 7.5 }),
        record(
            "a",
            4.0,
            EventKind::CensoredObservation {
                direction: Default::default(),
                lloq: Some(0.1),
                uloq: None,
            },
        ),
        record(
            "a",
            4.5,
            EventKind::CensoredObservation {
                direction: Default::default(),
                lloq: None,
                uloq: Some(90.0),
            },
        ),
        record(
            "a",
            5.0,
            EventKind::ExcludedObservation {
                value: Some(3.0),
                reason: "outlier".into(),
            },
        ),
        record(
            "a",
            5.5,
            EventKind::ExcludedObservation {
                value: None,
                reason: "lost".into(),
            },
        ),
        record("a", 6.0, EventKind::MissingObservation),
        record(
            "a",
            6.5,
            EventKind::AggregateObservation {
                value: Some(2.0),
                direction: Default::default(),
                lloq: None,
                uloq: None,
                statistics: BTreeMap::new(),
            },
        ),
        record(
            "a",
            7.0,
            EventKind::Reset {
                compartments: vec![],
            },
        ),
        record(
            "a",
            8.0,
            EventKind::SeriesEvent {
                series: "period".into(),
                value: None,
                missing: Some("m".into()),
            },
        ),
        record(
            "a",
            8.0,
            EventKind::CovariateValue {
                covariate: "WT".into(),
                value: None,
                missing: Some("m".into()),
            },
        ),
    ];
    let timeline = event_timeline(&document, None);
    let roles: Vec<SeriesRole> = timeline.series.iter().map(|s| s.role).collect();
    for role in [
        SeriesRole::Dose,
        SeriesRole::Observed,
        SeriesRole::Censored,
        SeriesRole::Excluded,
        SeriesRole::Missing,
        SeriesRole::Aggregate,
        SeriesRole::Reset,
        SeriesRole::Event,
    ] {
        assert!(roles.contains(&role), "{role:?} missing from {roles:?}");
    }
    let observations = observations_vs_time(&document, Some("a"));
    assert!(observations.point_count() >= 3);
    let none = observations_vs_time(&document, Some("nobody"));
    assert_eq!(none.point_count(), 0);
}
