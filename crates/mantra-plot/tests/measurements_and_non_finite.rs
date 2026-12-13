//! A covariate measurement (issue #212) is its own record state in the event timeline, with its
//! own glyph and ASCII stand-in, never merged with a covariate value; and a candidate estimate
//! that is not a finite number is not drawn as a difference, its parameter named in the notes.

use mantra_data::{CanonicalEventDocument, EventKind, EventRecord};
use mantra_plot::comparison::{estimate_differences, EstimatePoint, EstimateRow};
use mantra_plot::timeline::event_timeline;
use mantra_plot::SeriesRole;
use mantra_types::SubjectId;

fn record(time: f64, row: usize, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        subject: SubjectId("a".into()),
        time,
        order: None,
        source_row: row,
        endpoint: None,
        event,
    }
}

#[test]
fn a_covariate_measurement_has_its_own_lane_glyph_and_ascii_stand_in() {
    let path = format!(
        "{}/../../fixtures/one_compartment_oral.events.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut document: CanonicalEventDocument =
        mantra_data::load_event_document(&std::fs::read(path).unwrap())
            .unwrap()
            .document;
    document.records = vec![
        record(0.0, 1, EventKind::BolusDose { amount: 100.0 }),
        record(
            1.0,
            2,
            EventKind::CovariateValue {
                covariate: "WT".into(),
                value: None,
                missing: None,
            },
        ),
        record(
            2.0,
            3,
            EventKind::CovariateMeasurement {
                covariate: "WT".into(),
                value: Some(71.0),
                missing: None,
            },
        ),
        record(
            3.0,
            4,
            EventKind::CovariateMeasurement {
                covariate: "WT".into(),
                value: None,
                missing: Some("absent".into()),
            },
        ),
    ];
    let spec = mantra_plot::flat(&event_timeline(&document, None));
    let roles: Vec<SeriesRole> = spec.series.iter().map(|s| s.role).collect();
    assert_eq!(
        roles,
        [
            SeriesRole::Dose,
            SeriesRole::Event,
            SeriesRole::CovariateMeasurement
        ]
    );
    let measured = &spec.series[2];
    assert_eq!(measured.labels, ["a row 3", "a row 4"]);
    // Three lanes: the measurements are the bottom one.
    assert!(measured.points.iter().all(|p| p.y == 0.0));
    assert_eq!(SeriesRole::CovariateMeasurement.glyph(), "◎");
    assert_eq!(SeriesRole::CovariateMeasurement.ascii(), "%");
    assert_ne!(
        SeriesRole::CovariateMeasurement.glyph(),
        SeriesRole::Event.glyph()
    );
}

#[test]
fn a_candidate_estimate_that_is_not_finite_is_not_drawn() {
    let point = |estimate: f64| EstimatePoint {
        estimate,
        standard_deviation: Some(0.5),
        interval: None,
    };
    let rows = [
        EstimateRow {
            parameter: "CL".into(),
            reference: point(2.0),
            candidates: vec![Some(point(f64::NAN))],
        },
        EstimateRow {
            parameter: "V".into(),
            reference: point(10.0),
            candidates: vec![Some(point(11.0))],
        },
    ];
    let spec = mantra_plot::flat(&estimate_differences(
        "a",
        &["b"],
        &rows,
        None,
        Some("observed information"),
    ));
    let candidate = spec.series.iter().find(|s| s.name == "b").unwrap();
    // Only V is drawn, two reference standard deviations to the right.
    assert_eq!(candidate.labels, ["V"]);
    assert_eq!(candidate.points.len(), 1);
    assert!((candidate.points[0].x - 2.0).abs() < 1e-12);
    let reference = spec.series.iter().find(|s| s.name == "a").unwrap();
    assert_eq!(reference.labels, ["CL", "V"]);
    assert!(
        spec.notes
            .iter()
            .any(|n| n.starts_with("not estimated by b: CL: estimate is not finite")),
        "{:?}",
        spec.notes
    );
}

/// A reference estimate that is not finite gives no candidate any difference on that row, and the
/// note names the reference, not the candidate.
#[test]
fn a_reference_estimate_that_is_not_finite_is_named_as_the_reason() {
    let point = |estimate: f64| EstimatePoint {
        estimate,
        standard_deviation: Some(0.5),
        interval: None,
    };
    let rows = [
        EstimateRow {
            parameter: "CL".into(),
            reference: point(f64::INFINITY),
            candidates: vec![Some(point(2.0))],
        },
        EstimateRow {
            parameter: "V".into(),
            reference: point(10.0),
            candidates: vec![Some(point(11.0))],
        },
    ];
    let spec = mantra_plot::flat(&estimate_differences(
        "a",
        &["b"],
        &rows,
        None,
        Some("observed information"),
    ));
    let candidate = spec.series.iter().find(|s| s.name == "b").unwrap();
    assert_eq!(candidate.labels, ["V"]);
    assert!(
        spec.notes
            .iter()
            .any(|n| n.starts_with("not estimated by b: CL: reference estimate is not finite")),
        "{:?}",
        spec.notes
    );
}
