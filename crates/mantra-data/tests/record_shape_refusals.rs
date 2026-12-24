//! An event record that is not a typed object, a reset to a blank state assignment, a binding
//! profile whose units do not parse, and a profile with no censoring column: each is
//! refused by name or read as declared (issues #329, #71). Every record kind names its state.

use mantra_data::{bind_csv, load_event_document, DataBindingProfile, EventKind, EventRecord};
use serde_json::{json, Value};

fn document(records: Vec<Value>) -> Value {
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    })
}

fn load(document: &Value) -> mantra_types::Result<mantra_data::EventLoadResult> {
    load_event_document(&serde_json::to_vec(document).unwrap())
}

#[test]
fn a_record_that_is_not_an_object_with_a_kind_is_refused() {
    let not_an_object = serde_json::from_str::<EventRecord>("[1, 2]")
        .expect_err("an array is not a record")
        .to_string();
    assert!(
        not_an_object.contains("event record must be an object"),
        "{not_an_object}"
    );
    let no_kind = serde_json::from_value::<EventRecord>(
        json!({"subject": "s1", "time": 0.0, "order": null, "source_row": 0, "kind": 3}),
    )
    .expect_err("a numeric kind is not a kind")
    .to_string();
    assert!(
        no_kind.contains("event record requires string kind"),
        "{no_kind}"
    );
}

#[test]
fn a_reset_to_a_blank_assignment_is_refused_and_a_named_one_loads() {
    let reset = |assignment: &str| {
        document(vec![json!({
            "subject": "s1", "time": 1.0, "order": null, "source_row": 0,
            "kind": "reset", "compartments": [], "assignment": assignment
        })])
    };
    let loaded = load(&reset("wash")).unwrap();
    match &loaded.document.records[0].event {
        EventKind::Reset { assignment, .. } => assert_eq!(assignment.as_deref(), Some("wash")),
        other => panic!("{other:?}"),
    }
    let error = load(&reset("  "))
        .expect_err("a blank assignment")
        .to_string();
    assert!(
        error.contains("a reset's assignment id cannot be empty"),
        "{error}"
    );
}

fn profile(edit: impl FnOnce(&mut Value)) -> DataBindingProfile {
    let mut profile: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    edit(&mut profile);
    serde_json::from_value(profile).unwrap()
}

fn failure(profile: &DataBindingProfile, csv: &str) -> String {
    let outcome = bind_csv(profile, csv.as_bytes());
    assert!(outcome.document.is_none());
    outcome.report.diagnostics[0].message.clone()
}

const CSV: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\n\
s1,0,1,100,,1,0,,0\n\
s1,1,0,,2.5,0,0,,0\n";

#[test]
fn a_unit_that_does_not_parse_is_refused_naming_its_role() {
    for role in ["time", "amount", "concentration", "rate"] {
        let broken = profile(|profile| {
            profile["units"][role]["source_unit"] = json!("notaunit");
            profile["units"][role]["canonical_unit"] = json!("notaunit");
        });
        let message = failure(&broken, CSV);
        assert!(
            message.contains(&format!("{role} conversion source unit"))
                && message.contains("notaunit"),
            "{role}: `{message}` does not name the unit"
        );
    }
}

#[test]
fn a_profile_without_a_censoring_column_reads_every_record_as_uncensored() {
    let uncensored = profile(|profile| {
        profile["columns"].as_object_mut().unwrap().remove("cens");
        profile.as_object_mut().unwrap().remove("cens_mapping");
    });
    let outcome = bind_csv(
        &uncensored,
        b"ID,TIME,EVID,AMT,DV,MDV,LLOQ,ORDER\ns1,0,1,100,,1,,0\ns1,1,0,,2.5,0,,0\n",
    );
    let document = outcome
        .document
        .unwrap_or_else(|| panic!("{:?}", outcome.report.diagnostics));
    assert_eq!(document.records.len(), 2);
    match &document.records[1].event {
        EventKind::Observation { value, .. } => assert_eq!(*value, 2.5),
        other => panic!("{other:?}"),
    }
}

#[test]
fn each_runtime_and_missing_record_names_its_own_state() {
    use mantra_data::{event_state, AnalysisProbeSide};
    use mantra_types::DoseAdministration;
    let cases = [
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
        (EventKind::OccasionSwitch { group: 1 }, "occasion_switch"),
        (
            EventKind::AnalysisProbe {
                side: AnalysisProbeSide::Before,
            },
            "analysis_probe",
        ),
        (EventKind::MissingObservation, "missing"),
        (
            EventKind::ExcludedObservation {
                value: None,
                reason: "assay".into(),
            },
            "excluded",
        ),
        (
            EventKind::CovariateMeasurement {
                covariate: "WT".into(),
                value: Some(70.0),
                missing: None,
            },
            "covariate_measured",
        ),
        (
            EventKind::CovariateMeasurement {
                covariate: "WT".into(),
                value: None,
                missing: Some("not_collected".into()),
            },
            "covariate_measurement_missing",
        ),
        (
            EventKind::CalendarOrigin {
                instant: "2024-11-03T00:00:00Z".into(),
                time_zone: "UTC".into(),
            },
            "calendar_origin",
        ),
        (EventKind::StateStart { equilibrate: None }, "state_start"),
    ];
    for (event, state) in cases {
        assert_eq!(event_state(&event), state, "{event:?}");
    }
}

#[test]
fn a_calendar_at_the_end_of_representable_time_is_refused_not_wrapped() {
    use mantra_data::calendar::{
        local_instant, parse_local, time_zone, AmbiguousLocalTime, Calendar, Projection,
    };
    let reading = parse_local("9999-12-31 23:00", "%Y-%m-%d %H:%M").unwrap();
    let utc = time_zone("UTC").unwrap();
    let error = local_instant(reading, &utc, AmbiguousLocalTime::Reject)
        .expect_err("past the last representable instant")
        .to_string();
    assert!(
        error.starts_with("validation error: local time 9999-12-31T23:00:00: "),
        "{error}"
    );
    let inside = parse_local("2024-06-01 12:00", "%Y-%m-%d %H:%M").unwrap();
    let (instant, note) = local_instant(inside, &utc, AmbiguousLocalTime::Reject).unwrap();
    assert_eq!(instant.to_string(), "2024-06-01T12:00:00Z");
    assert!(note.is_none());

    // The last day's midnight (UTC) and the day after the last date (+14) have no instant.
    for zone in ["UTC", "Pacific/Kiritimati"] {
        let calendar = Calendar {
            origin_time: 0.0,
            origin: jiff::Timestamp::MAX,
            zone: time_zone(zone).unwrap(),
            seconds_per_unit: 3600.0,
        };
        assert!(
            matches!(
                calendar.changes(0.0, 48.0, Projection::DayOfWeek, 10),
                Err(mantra_types::MantraError::Validation(_))
            ),
            "{zone}"
        );
    }
}

#[test]
fn a_dose_row_with_no_route_column_and_no_default_route_is_refused() {
    let routeless = profile(|profile| {
        profile.as_object_mut().unwrap().remove("default_route");
    });
    let message = failure(&routeless, CSV);
    assert!(
        message.contains("dose row has no declared route"),
        "{message}"
    );
}

#[test]
fn each_document_record_names_its_own_state() {
    use mantra_data::event_state;
    for (body, state) in [
        (
            json!({"kind": "dose", "administration": "iv", "amount": 1.0}),
            "dose",
        ),
        (json!({"kind": "observation", "value": 1.0}), "observed"),
        (
            json!({"kind": "censored_observation", "lloq": 0.1}),
            "censored",
        ),
        (json!({"kind": "reset", "compartments": []}), "reset"),
        (
            json!({"kind": "aggregate_observation", "value": 1.0, "statistics": {"n": 8.0}}),
            "aggregate",
        ),
    ] {
        let mut record = json!({"subject": "s1", "time": 0.0, "order": null, "source_row": 0});
        for (key, value) in body.as_object().unwrap() {
            record[key] = value.clone();
        }
        let record: EventRecord = serde_json::from_value(record).unwrap();
        assert_eq!(event_state(&record.event), state);
    }
}

#[test]
fn a_value_with_no_canonical_json_has_no_hash() {
    let keyed_by_pairs = std::collections::BTreeMap::from([((1, 2), 3)]);
    let error = mantra_data::canonical_hash(&keyed_by_pairs).unwrap_err();
    assert!(
        matches!(error, mantra_types::MantraError::Serialization(_)),
        "{error}"
    );
}
