//! Record-level rules a document's JSON cannot reach (a non-finite nominal time, a field the
//! deserializer already forbids), the execution-stream helpers a kernel reads (lowering a dose to
//! its boundary actions, the nominal stream, the per-subject counts) and the legacy dose
//! migration, each checked against what the rule or the hand arithmetic says.

use std::collections::BTreeMap;

use mantra_data::{
    compile_event_document, compile_events, covariate_value_counts, event_state, execution_order,
    is_lowered_where, load_event_document, lower_doses_for_execution, lower_doses_where,
    nominal_events_for_execution, semantic_fingerprint, series_event_counts, AnalysisProbeSide,
    CanonicalEventDocument, CensoringDirection, DoseAdministration, EventKind, EventRecord,
    SeriesValue, SubjectEvents, EVENTS_SCHEMA,
};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

fn record(subject: &str, source_row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row,
        endpoint: None,
        nominal_time: None,
        event,
    }
}

fn dose(amount: Option<f64>, rate: Option<f64>, duration: Option<f64>) -> EventKind {
    EventKind::Dose {
        administration: DoseAdministration::Iv,
        amount,
        rate,
        duration,
        lag: None,
        bioavailability: None,
        tags: BTreeMap::new(),
    }
}

fn document(records: Vec<EventRecord>) -> CanonicalEventDocument {
    CanonicalEventDocument {
        record_values: Default::default(),
        schema_version: EVENTS_SCHEMA.into(),
        units: None,
        series: Vec::new(),
        dose_tags: Vec::new(),
        summary_statistics: Vec::new(),
        covariates: Vec::new(),
        measured_covariates: Vec::new(),
        timeline: None,
        unit_definitions: None,
        resets: None,
        model_infusions: Vec::new(),
        records,
    }
}

#[track_caller]
fn assert_message(error: mantra_types::MantraError, expected: &str) {
    let message = error.to_string();
    assert!(message.contains(expected), "`{message}` lacks `{expected}`");
}

#[test]
fn a_record_is_refused_for_a_nominal_time_or_endpoint_it_cannot_carry() {
    let observation = || record("s1", 3, 1.0, EventKind::Observation { value: 2.0 });
    // The plain record validates, so each refusal below is the edit alone.
    document(vec![observation()]).validate_version().unwrap();

    let mut nan = observation();
    nan.nominal_time = Some(f64::NAN);
    assert_message(
        document(vec![nan]).validate_version().unwrap_err(),
        "subject s1 source row 3: nominal_time must be finite",
    );

    let mut reset = record(
        "s1",
        4,
        1.0,
        EventKind::Reset {
            compartments: Vec::new(),
            assignment: None,
            steady_state: None,
        },
    );
    reset.nominal_time = Some(1.0);
    assert_message(
        document(vec![reset]).validate_version().unwrap_err(),
        "subject s1 source row 4: only an observation or a dose record carries a nominal_time",
    );
    // A dose may carry one.
    let mut scheduled = record("s1", 5, 1.5, dose(Some(10.0), None, None));
    scheduled.nominal_time = Some(1.0);
    document(vec![scheduled]).validate_version().unwrap();

    let mut measured = record(
        "s1",
        6,
        1.0,
        EventKind::CovariateMeasurement {
            covariate: "WT".into(),
            value: Some(70.0),
            missing: None,
        },
    );
    measured.endpoint = Some(SemanticId("WT".into()));
    assert_message(
        document(vec![measured]).validate_version().unwrap_err(),
        "a covariate measurement names its covariate, not an endpoint",
    );
}

#[test]
fn a_covariate_measurement_names_its_covariate() {
    let text = json!({
        "schema_version": EVENTS_SCHEMA,
        "records": [{"subject": "s1", "time": 0.0, "order": null, "source_row": 0,
                     "kind": "covariate_measurement", "covariate": " ", "value": 3.0}]
    });
    let error = load_event_document(&serde_json::to_vec(&text).unwrap()).unwrap_err();
    assert_message(error, "a covariate measurement must name its covariate");
}

#[test]
fn a_timeline_origin_needs_a_name_and_units_read_under_the_declared_definitions() {
    let mut timed = document(vec![
        record("s1", 0, -2.0, EventKind::StateStart { equilibrate: None }),
        record("s1", 1, -1.0, dose(Some(1.0), None, None)),
    ]);
    timed.timeline = serde_json::from_value(json!({"origin": {"name": "first_dose"}})).unwrap();
    assert_eq!(compile_event_document(&timed).unwrap().subjects.len(), 1);
    timed.timeline = serde_json::from_value(json!({"origin": {"name": "  "}})).unwrap();
    assert_message(
        compile_event_document(&timed).unwrap_err(),
        "a timeline origin needs a nonempty name",
    );

    let definitions: Value = serde_json::from_str(include_str!(
        "../../../fixtures/opioids.unit-definitions.json"
    ))
    .unwrap();
    let with_units = |amount: &str| {
        let mut document = document(vec![record("s1", 0, 0.0, dose(Some(1.0), None, None))]);
        document.units =
            serde_json::from_value(json!({"time": "h", "amount": amount, "concentration": "mg/L"}))
                .unwrap();
        document.unit_definitions = serde_json::from_value(definitions.clone()).unwrap();
        document.validate_version()
    };
    with_units("mg{morphine}").unwrap();
    assert_message(
        with_units("furlongs_of_nothing").unwrap_err(),
        "canonical amount unit: ",
    );
}

#[test]
fn compiling_refuses_a_non_finite_time_and_a_second_calendar_origin() {
    assert_message(
        compile_events(&[record("s1", 7, f64::INFINITY, dose(Some(1.0), None, None))]).unwrap_err(),
        "subject s1 has invalid time at source row 7",
    );
    let origin = |row| {
        record(
            "s1",
            row,
            0.0,
            EventKind::CalendarOrigin {
                instant: "2024-11-03T00:00:00Z".into(),
                time_zone: "UTC".into(),
            },
        )
    };
    let mut one = document(vec![origin(0)]);
    let population = compile_event_document(&one).unwrap();
    assert_eq!(
        population.subjects[0].calendar_origin(),
        Some((0.0, "2024-11-03T00:00:00Z", "UTC"))
    );
    one.records.push(origin(1));
    assert_message(
        compile_event_document(&one).unwrap_err(),
        "subject s1 declares more than one calendar_origin (source rows 0 and 1)",
    );
}

#[test]
fn a_dose_lowers_to_its_boundary_actions_or_is_refused_for_what_it_lacks() {
    let lower = |event: EventKind| {
        lower_doses_for_execution(&SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![record("s1", 0, 2.0, event)],
        })
    };
    assert_message(
        lower(dose(None, None, None)).unwrap_err(),
        "instantaneous dose requires amount",
    );
    assert_message(
        lower(dose(None, Some(5.0), None)).unwrap_err(),
        "finite dose requires at least two of amount/rate/duration",
    );
    // 100 at rate 20 with F = 0.5 and a lag of 1: an infusion of rate 10 from t = 3 for 5 h.
    let lowered = lower(EventKind::Dose {
        administration: DoseAdministration::Extravascular,
        amount: Some(100.0),
        rate: Some(20.0),
        duration: None,
        lag: Some(1.0),
        bioavailability: Some(0.5),
        tags: BTreeMap::new(),
    })
    .unwrap();
    let actions: Vec<(f64, EventKind)> = lowered
        .events
        .into_iter()
        .map(|record| (record.time, record.event))
        .collect();
    assert_eq!(
        actions,
        vec![
            (
                3.0,
                EventKind::InfusionStart {
                    rate: 10.0,
                    administration: DoseAdministration::Extravascular
                }
            ),
            (
                8.0,
                EventKind::InfusionStop {
                    rate: 10.0,
                    administration: DoseAdministration::Extravascular
                }
            ),
        ]
    );
    // Amount and duration: rate = 100 / 4 = 25 for 4 h; a bolus scales by F.
    let lowered = lower(dose(Some(100.0), None, Some(4.0))).unwrap();
    assert_eq!(lowered.events[1].time, 6.0);
    assert!(
        matches!(lowered.events[0].event, EventKind::InfusionStart { rate, .. } if rate == 25.0)
    );
    let bolus = lower(EventKind::Dose {
        administration: DoseAdministration::Iv,
        amount: Some(100.0),
        rate: None,
        duration: None,
        lag: None,
        bioavailability: Some(0.25),
        tags: BTreeMap::new(),
    })
    .unwrap();
    assert_eq!(bolus.events[0].event, EventKind::BolusDose { amount: 25.0 });
}

fn mixed_subject() -> SubjectEvents {
    let series = |row, time, level: &str| {
        record(
            "s1",
            row,
            time,
            EventKind::SeriesEvent {
                series: "OCC".into(),
                value: Some(SeriesValue::Level(level.into())),
                missing: None,
            },
        )
    };
    SubjectEvents {
        subject: SubjectId("s1".into()),
        events: vec![
            record("s1", 4, 5.0, EventKind::Observation { value: 1.0 }),
            series(0, 0.0, "1"),
            record(
                "s1",
                1,
                0.0,
                EventKind::CovariateValue {
                    covariate: "WT".into(),
                    value: Some(SeriesValue::Number(70.0)),
                    missing: None,
                },
            ),
            record("s1", 2, 1.0, dose(Some(10.0), Some(5.0), None)),
            series(3, 4.0, "2"),
        ],
    }
}

#[test]
fn the_nominal_stream_keeps_doses_unlowered_and_drops_declared_values() {
    let subject = mixed_subject();
    let nominal = nominal_events_for_execution(&subject).unwrap();
    let rows: Vec<usize> = nominal.events.iter().map(|r| r.source_row).collect();
    // Sorted by time: the dose at 1, the observation at 5; series and covariate values dropped.
    assert_eq!(rows, vec![2, 4]);
    assert!(matches!(nominal.events[0].event, EventKind::Dose { .. }));
    assert_eq!(
        series_event_counts(&subject),
        BTreeMap::from([("OCC".to_owned(), 2)])
    );
    assert_eq!(
        covariate_value_counts(&subject),
        BTreeMap::from([("WT".to_owned(), 1)])
    );
    // A declared value makes the stream not yet lowered; the nominal stream, with its IV dose
    // left alone, is lowered where IV doses are not lowered, and is not where they are.
    assert!(!is_lowered_where(&subject, |_| false));
    assert!(is_lowered_where(&nominal, |_| false));
    assert!(!is_lowered_where(&nominal, |route| route == DoseAdministration::Iv));
    // Lowering only extravascular doses leaves this IV dose a unified record.
    let kept =
        lower_doses_where(&subject, |route| route == DoseAdministration::Extravascular).unwrap();
    assert_eq!(kept.events, nominal.events);
    // Out of execution order, a stream is not lowered even with nothing to drop.
    let mut reversed = nominal.clone();
    reversed.events.reverse();
    assert!(!is_lowered_where(&reversed, |_| false));
}

#[test]
fn simultaneous_infusion_boundaries_order_the_stop_first() {
    let at = |event| record("s1", 0, 1.0, event);
    let start = at(EventKind::InfusionStart {
        rate: 1.0,
        administration: DoseAdministration::Iv,
    });
    let stop = at(EventKind::InfusionStop {
        rate: 1.0,
        administration: DoseAdministration::Iv,
    });
    assert_eq!(execution_order(&stop, &start), std::cmp::Ordering::Less);
    assert_eq!(execution_order(&start, &stop), std::cmp::Ordering::Greater);
    // A state start sorts ahead of everything at its time, whatever its row.
    let mut first = at(EventKind::StateStart { equilibrate: None });
    first.source_row = 9;
    assert_eq!(execution_order(&first, &start), std::cmp::Ordering::Less);
}

#[test]
fn every_event_kind_has_its_own_state_word() {
    let cases = [
        (dose(Some(1.0), None, None), "dose"),
        (EventKind::BolusDose { amount: 1.0 }, "bolus_dose"),
        (
            EventKind::ExtravascularDose { amount: 1.0 },
            "extravascular_dose",
        ),
        (
            EventKind::InfusionStart {
                rate: 1.0,
                administration: DoseAdministration::Iv,
            },
            "infusion_start",
        ),
        (
            EventKind::InfusionStop {
                rate: 1.0,
                administration: DoseAdministration::Iv,
            },
            "infusion_stop",
        ),
        (EventKind::Observation { value: 1.0 }, "observed"),
        (EventKind::left_censored(0.1), "censored"),
        (EventKind::MissingObservation, "missing"),
        (
            EventKind::ExcludedObservation {
                value: None,
                reason: "hemolysed".into(),
            },
            "excluded",
        ),
        (
            EventKind::Reset {
                compartments: Vec::new(),
                assignment: None,
                steady_state: None,
            },
            "reset",
        ),
        (EventKind::StateStart { equilibrate: None }, "state_start"),
        (
            EventKind::CalendarOrigin {
                instant: "2024-01-01T00:00:00Z".into(),
                time_zone: "UTC".into(),
            },
            "calendar_origin",
        ),
        (EventKind::OccasionSwitch { group: 1 }, "occasion_switch"),
        (
            EventKind::AnalysisProbe {
                side: AnalysisProbeSide::After,
            },
            "analysis_probe",
        ),
        (
            EventKind::CovariateMeasurement {
                covariate: "WT".into(),
                value: Some(1.0),
                missing: None,
            },
            "covariate_measured",
        ),
        (
            EventKind::CovariateMeasurement {
                covariate: "WT".into(),
                value: None,
                missing: Some("not_weighed".into()),
            },
            "covariate_measurement_missing",
        ),
    ];
    for (event, word) in cases {
        assert_eq!(event_state(&event), word, "{event:?}");
    }
}

#[test]
fn the_censoring_constructors_carry_exactly_the_limits_their_direction_names() {
    assert_eq!(
        EventKind::left_censored(0.5),
        EventKind::CensoredObservation {
            direction: CensoringDirection::Left,
            lloq: Some(0.5),
            uloq: None
        }
    );
    assert_eq!(
        EventKind::right_censored(9.0),
        EventKind::CensoredObservation {
            direction: CensoringDirection::Right,
            lloq: None,
            uloq: Some(9.0)
        }
    );
    assert_eq!(
        EventKind::interval_censored(1.0, 2.0),
        EventKind::CensoredObservation {
            direction: CensoringDirection::Interval,
            lloq: Some(1.0),
            uloq: Some(2.0)
        }
    );
    // Each is a valid record of a current document.
    let records = vec![
        record("s1", 0, 1.0, EventKind::left_censored(0.5)),
        record("s1", 1, 2.0, EventKind::right_censored(9.0)),
        record("s1", 2, 3.0, EventKind::interval_censored(1.0, 2.0)),
    ];
    assert_eq!(compile_events(&records).unwrap().total_records, 3);
}

#[test]
fn the_semantic_fingerprint_ignores_rows_and_record_order_but_not_values() {
    let records = vec![
        record("s1", 0, 0.0, dose(Some(10.0), None, None)),
        record("s1", 1, 1.0, EventKind::Observation { value: 2.0 }),
    ];
    let base = semantic_fingerprint(&document(records.clone())).unwrap();
    let mut moved = records.clone();
    moved.reverse();
    for (row, record) in moved.iter_mut().enumerate() {
        record.source_row = 10 + row;
    }
    assert_eq!(semantic_fingerprint(&document(moved)).unwrap(), base);
    let mut changed = records;
    changed[1].event = EventKind::Observation { value: 2.5 };
    assert_ne!(semantic_fingerprint(&document(changed)).unwrap(), base);
}

#[test]
fn a_population_filtered_to_some_subjects_recounts_its_records() {
    let population = compile_events(&[
        record("a", 0, 0.0, dose(Some(1.0), None, None)),
        record("a", 1, 1.0, EventKind::Observation { value: 1.0 }),
        record("b", 2, 0.0, dose(Some(1.0), None, None)),
    ])
    .unwrap();
    assert_eq!(population.total_records, 3);
    let only_b = population.filter_subjects(|subject| subject.subject.0 == "b");
    assert_eq!(only_b.subjects.len(), 1);
    assert_eq!(only_b.total_records, 1);
    assert_eq!(only_b.declarations, population.declarations);
}

fn legacy(records: Value) -> mantra_types::Result<mantra_data::EventLoadResult> {
    load_event_document(&serde_json::to_vec(&records).unwrap())
}

fn legacy_record(row: usize, time: f64, kind: &str, payload: Value) -> Value {
    let mut record =
        json!({"subject": "s1", "time": time, "order": null, "source_row": row, "kind": kind});
    for (key, value) in payload.as_object().unwrap() {
        record[key] = value.clone();
    }
    record
}

/// A migrated dose: time, route, amount, rate and duration.
type MigratedDose = (f64, DoseAdministration, f64, Option<f64>, Option<f64>);

#[test]
fn legacy_infusions_migrate_first_in_first_out_and_refuse_an_unmatched_rate() {
    // Two overlapping starts of rate 2 and 3, one stop of 4 at t = 4 and one of 1 at t = 6: the
    // first start is consumed whole (2 x 3 h = 6), the second for 2 of its 3 (2 x 2 h = 4), then
    // its remaining 1 (1 x 4 h = 4).
    let loaded = legacy(json!([
        legacy_record(0, 1.0, "infusion_start", json!({"rate": 2.0})),
        legacy_record(1, 2.0, "infusion_start", json!({"rate": 3.0})),
        legacy_record(2, 4.0, "infusion_stop", json!({"rate": 4.0})),
        legacy_record(3, 6.0, "infusion_stop", json!({"rate": 1.0})),
        legacy_record(4, 7.0, "bolus_dose", json!({"amount": 5.0})),
        legacy_record(5, 8.0, "oral_dose", json!({"amount": 6.0})),
    ]))
    .unwrap();
    assert_eq!(
        loaded.migration.applied_steps,
        vec!["wrap_bare_record_array", "unify_legacy_dose_events"]
    );
    let doses: Vec<MigratedDose> = loaded
        .document
        .records
        .iter()
        .map(|record| match &record.event {
            EventKind::Dose {
                administration,
                amount,
                rate,
                duration,
                ..
            } => (
                record.time,
                *administration,
                amount.unwrap(),
                *rate,
                *duration,
            ),
            other => panic!("not migrated: {other:?}"),
        })
        .collect();
    assert_eq!(
        doses,
        vec![
            (1.0, DoseAdministration::Iv, 6.0, Some(2.0), Some(3.0)),
            (2.0, DoseAdministration::Iv, 4.0, Some(2.0), Some(2.0)),
            (2.0, DoseAdministration::Iv, 4.0, Some(1.0), Some(4.0)),
            (7.0, DoseAdministration::Iv, 5.0, None, None),
            (8.0, DoseAdministration::Extravascular, 6.0, None, None),
        ]
    );

    let refused = |records: Value, expected: &str| {
        let error = legacy(records).unwrap_err().to_string();
        assert!(error.contains(expected), "`{error}` lacks `{expected}`");
    };
    refused(
        json!([legacy_record(0, 1.0, "infusion_stop", json!({"rate": 1.0}))]),
        "legacy infusion stop at source row 0 exceeds the active rate",
    );
    refused(
        json!([
            legacy_record(0, 1.0, "infusion_start", json!({"rate": 1.0})),
            legacy_record(1, 2.0, "infusion_stop", json!({"rate": 3.0})),
        ]),
        "legacy infusion stop at source row 1 exceeds the active rate",
    );
    refused(
        json!([
            legacy_record(0, 2.0, "infusion_start", json!({"rate": 1.0})),
            legacy_record(1, 2.0, "infusion_stop", json!({"rate": 1.0})),
        ]),
        "legacy infusion stop at source row 1 must follow its start",
    );
    refused(
        json!([legacy_record(
            0,
            2.0,
            "infusion_start",
            json!({"rate": 1.0})
        )]),
        "legacy infusion start at source row 0 has no matching stop",
    );
}

#[test]
fn a_document_that_is_neither_an_object_nor_an_array_is_refused() {
    let error = load_event_document(b"42").unwrap_err().to_string();
    assert!(error.contains(
        "event document must be a v1alpha5/v1alpha4/v1alpha3/v1alpha2 object or v1alpha1 array"
    ));
    let error = load_event_document(br#"{"records": []}"#)
        .unwrap_err()
        .to_string();
    assert!(error.contains("event document lacks schema_version"));
    let error = load_event_document(br#"{"schema_version": "mantra.events/v0", "records": []}"#)
        .unwrap_err()
        .to_string();
    assert!(error.contains("unsupported events schema version mantra.events/v0"));
}

#[test]
fn a_measured_covariate_is_declared_once_and_measured_by_one_finite_value_or_state() {
    let declarations: mantra_data::EventDeclarations = serde_json::from_value(json!({
        "measured_covariates": [
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.0},
             "missingness": {"policy": "explicit_states", "states": ["not_weighed"]}}
        ]
    }))
    .unwrap();
    declarations.validate().unwrap();
    declarations
        .validate_measurement_record("WT", Some(3.2), None)
        .unwrap();
    declarations
        .validate_measurement_record("WT", None, Some("not_weighed"))
        .unwrap();
    for (value, missing, expected) in [
        (
            Some(f64::NAN),
            None,
            "measurement of covariate 'WT' must be finite",
        ),
        (
            None,
            None,
            "measurement of covariate 'WT' carries exactly one of a value or a declared missing state",
        ),
        (
            Some(3.2),
            Some("not_weighed"),
            "measurement of covariate 'WT' carries exactly one of a value or a declared missing state",
        ),
    ] {
        assert_message(
            declarations
                .validate_measurement_record("WT", value, missing)
                .unwrap_err(),
            expected,
        );
    }
    let mut twice = declarations.clone();
    twice
        .measured_covariates
        .push(declarations.measured_covariates[0].clone());
    assert_message(
        twice.validate().unwrap_err(),
        "measured covariate id 'WT' must be nonempty and unique",
    );
}

#[test]
fn each_event_kind_is_refused_for_the_value_it_cannot_carry() {
    let mut statistics = BTreeMap::new();
    statistics.insert(" ".to_owned(), serde_json::from_value(json!(10.0)).unwrap());
    for (event, expected) in [
        (
            EventKind::CalendarOrigin {
                instant: "2024-01-01 00:00".into(),
                time_zone: "UTC".into(),
            },
            "is not an RFC 3339 instant with an offset",
        ),
        (
            EventKind::CalendarOrigin {
                instant: "2024-01-01T00:00:00Z".into(),
                time_zone: "Mars/Olympus_Mons".into(),
            },
            "time zone `Mars/Olympus_Mons` is not in the bundled tz database",
        ),
        (
            EventKind::BolusDose { amount: 0.0 },
            "dose amount must be positive and finite",
        ),
        (
            EventKind::ExtravascularDose { amount: f64::NAN },
            "dose amount must be positive and finite",
        ),
        (
            EventKind::InfusionStart {
                rate: -1.0,
                administration: DoseAdministration::Iv,
            },
            "infusion rate must be positive and finite",
        ),
        (
            EventKind::Observation { value: f64::NAN },
            "observation must be finite",
        ),
        (
            EventKind::AggregateObservation {
                value: Some(f64::INFINITY),
                direction: CensoringDirection::Left,
                lloq: None,
                uloq: None,
                statistics: BTreeMap::new(),
            },
            "aggregate observation value must be finite",
        ),
        (
            EventKind::AggregateObservation {
                value: Some(1.0),
                direction: CensoringDirection::Left,
                lloq: None,
                uloq: None,
                statistics,
            },
            "summary statistic keys cannot be empty",
        ),
        (
            EventKind::CovariateMeasurement {
                covariate: "WT".into(),
                value: Some(1.0),
                missing: Some("not_weighed".into()),
            },
            "a measurement of covariate WT carries exactly one of a finite value or a declared missing state",
        ),
        (
            EventKind::CovariateMeasurement {
                covariate: "WT".into(),
                value: None,
                missing: Some(" ".into()),
            },
            "a measurement of covariate WT carries exactly one of a finite value",
        ),
    ] {
        // A legacy dose kind is refused by a current document outright, so it is compiled alone;
        // every other record through its document, as a binding's records are.
        let legacy = matches!(
            event,
            EventKind::BolusDose { .. }
                | EventKind::ExtravascularDose { .. }
                | EventKind::InfusionStart { .. }
        );
        let error = if legacy {
            compile_events(&[record("s1", 0, 1.0, event)]).unwrap_err()
        } else {
            compile_event_document(&document(vec![record("s1", 0, 1.0, event)])).unwrap_err()
        };
        assert_message(error, expected);
    }
    // The same kinds with admissible values compile.
    let population = compile_events(&[
        record("s1", 0, 1.0, EventKind::BolusDose { amount: 1.0 }),
        record(
            "s1",
            1,
            2.0,
            EventKind::CalendarOrigin {
                instant: "2024-01-01T00:00:00Z".into(),
                time_zone: "UTC".into(),
            },
        ),
    ])
    .unwrap();
    assert_eq!(population.total_records, 2);
}

#[test]
fn a_current_document_is_refused_for_its_version_definitions_declarations_or_legacy_doses() {
    let plain = || document(vec![record("s1", 0, 0.0, dose(Some(1.0), None, None))]);
    let mut version = plain();
    version.schema_version = "mantra.events/v1alpha4".into();
    assert_message(
        version.validate_version().unwrap_err(),
        "unsupported events schema version mantra.events/v1alpha4",
    );
    let mut units = plain();
    units.units =
        serde_json::from_value(json!({"time": " ", "amount": "mg", "concentration": "mg/L"}))
            .unwrap();
    assert_message(
        units.validate_version().unwrap_err(),
        "canonical event units cannot be empty",
    );
    let mut definitions = plain();
    definitions.unit_definitions = serde_json::from_value(json!({
        "schema_version": "mantra.unit-definitions/v0", "substances": []
    }))
    .unwrap();
    assert_message(
        definitions.validate_version().unwrap_err(),
        "mantra.unit-definitions/v0",
    );
    let mut declarations = plain();
    declarations.series = serde_json::from_value(json!([
        {"id": "OCC", "value": {"type": "marker"}, "missingness": {"policy": "forbidden"}},
        {"id": "OCC", "value": {"type": "marker"}, "missingness": {"policy": "forbidden"}}
    ]))
    .unwrap();
    assert_message(
        declarations.validate_version().unwrap_err(),
        "series id 'OCC' must be nonempty and unique",
    );
    let legacy = document(vec![record(
        "s1",
        0,
        0.0,
        EventKind::BolusDose { amount: 1.0 },
    )]);
    assert_message(
        legacy.validate_version().unwrap_err(),
        "current event documents must use the unified dose event",
    );
    let mut endpoint = plain();
    endpoint
        .records
        .push(record("s1", 1, 1.0, EventKind::Observation { value: 1.0 }));
    endpoint.records[1].endpoint = Some(SemanticId(" ".into()));
    assert_message(
        endpoint.validate_version().unwrap_err(),
        "subject s1 source row 1: endpoint id cannot be empty",
    );
    endpoint.records[1].endpoint = Some(SemanticId("CP".into()));
    endpoint.validate_version().unwrap();
}

#[test]
fn series_events_at_one_time_need_an_order_and_a_series_of_their_own() {
    let declared = |records: Vec<EventRecord>| {
        let mut document = document(records);
        document.series = serde_json::from_value(json!([
            {"id": "OCC", "value": {"type": "categorical", "levels": ["1", "2"]},
             "missingness": {"policy": "forbidden"}}
        ]))
        .unwrap();
        compile_event_document(&document)
    };
    let occasion = |row, level: &str| {
        record(
            "s1",
            row,
            0.0,
            EventKind::SeriesEvent {
                series: "OCC".into(),
                value: Some(SeriesValue::Level(level.into())),
                missing: None,
            },
        )
    };
    assert_message(
        declared(vec![
            occasion(0, "1"),
            record("s1", 1, 0.0, dose(Some(1.0), None, None)),
        ])
        .unwrap_err(),
        "subject s1 has ambiguous series-event ordering relative to actions or observations at time 0",
    );
    let mut first = occasion(0, "1");
    first.order = Some(0);
    let mut second = occasion(1, "2");
    second.order = Some(1);
    assert_message(
        declared(vec![first.clone(), second]).unwrap_err(),
        "subject s1 has simultaneous events of series 'OCC' at time 0",
    );
    let mut dosed = record("s1", 1, 0.0, dose(Some(1.0), None, None));
    dosed.order = Some(1);
    assert_eq!(
        declared(vec![first, dosed]).unwrap().subjects[0]
            .events
            .len(),
        2
    );
}

#[test]
fn a_measurement_record_is_checked_against_its_declaration() {
    let declarations: mantra_data::EventDeclarations = serde_json::from_value(json!({
        "measured_covariates": [
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.5, "upper": 300.0},
             "missingness": {"policy": "explicit_states", "states": ["not_weighed"]}}
        ]
    }))
    .unwrap();
    for (id, value, missing, expected) in [
        (
            "HT",
            Some(1.0),
            None,
            "covariate measurement references undeclared measured covariate 'HT'",
        ),
        (
            "WT",
            Some(0.25),
            None,
            "measurement of covariate 'WT' 0.25 lies outside its declared bounds",
        ),
        (
            "WT",
            Some(301.0),
            None,
            "measurement of covariate 'WT' 301 lies outside its declared bounds",
        ),
        (
            "WT",
            None,
            Some("lost"),
            "measurement of covariate 'WT' has undeclared missing state 'lost'",
        ),
    ] {
        assert_message(
            declarations
                .validate_measurement_record(id, value, missing)
                .unwrap_err(),
            expected,
        );
    }
    declarations
        .validate_measurement_record("WT", Some(300.0), None)
        .unwrap();
}
