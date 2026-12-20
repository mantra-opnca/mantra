//! Issue #303, Stage 2: a signed timeline. Without a declared `timeline` no record is before the
//! origin and every subject's state begins at zero, exactly as before; with one, records may be
//! negative and a subject's `state_start` says where its state begins. No action or observation
//! is before it, a subject declares at most one, and it sorts ahead of every record at its time.

use mantra_data::{
    bind_csv, compile_event_document, execution_order, load_event_document, DataBindingOutcome,
    DataBindingProfile, EventKind,
};
use serde_json::{json, Value};

fn document(timeline: bool, records: Vec<Value>) -> Value {
    let mut document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    });
    if timeline {
        document["timeline"] = json!({"origin": {"name": "first_dose"}});
    }
    document
}

fn record(source_row: usize, time: f64, body: Value) -> Value {
    let mut record = json!({"subject": "s1", "time": time, "source_row": source_row});
    for (key, value) in body.as_object().unwrap() {
        record[key] = value.clone();
    }
    record
}

fn dose() -> Value {
    json!({"kind": "dose", "administration": "iv", "amount": 100.0})
}

fn observation() -> Value {
    json!({"kind": "observation", "value": 1.0})
}

fn state_start() -> Value {
    json!({"kind": "state_start"})
}

fn compile(document: &Value) -> mantra_types::Result<mantra_data::SegmentedPopulation> {
    let loaded = load_event_document(&serde_json::to_vec(document).unwrap())?;
    compile_event_document(&loaded.document)
}

#[track_caller]
fn refused(document: &Value, expected: &str) {
    let message = compile(document).unwrap_err().to_string();
    assert!(message.contains(expected), "`{message}` lacks `{expected}`");
}

#[test]
fn a_negative_time_needs_a_declared_timeline() {
    let records = vec![
        record(0, -5.0, state_start()),
        record(1, -2.0, dose()),
        record(2, 1.0, observation()),
    ];
    refused(&document(false, records.clone()), "a declared `timeline`");
    let population = compile(&document(true, records)).unwrap();
    assert_eq!(population.subjects[0].state_start(), -5.0);
}

#[test]
fn a_subject_without_a_state_start_begins_at_zero() {
    let population = compile(&document(
        false,
        vec![record(0, 0.0, dose()), record(1, 1.0, observation())],
    ))
    .unwrap();
    assert_eq!(population.subjects[0].state_start(), 0.0);
    // So under a timeline a negative record of such a subject is before its state.
    refused(
        &document(true, vec![record(0, -1.0, dose())]),
        "the default state start, event time 0",
    );
}

#[test]
fn no_action_or_observation_is_before_the_state_start() {
    for body in [dose(), observation(), json!({"kind": "reset"})] {
        refused(
            &document(
                true,
                vec![record(0, -3.0, state_start()), record(1, -4.0, body)],
            ),
            "before its state_start at -3",
        );
    }
    // A declared value is in force from its own time on, so it may be earlier.
    let mut with_covariate = document(
        true,
        vec![
            record(
                0,
                -10.0,
                json!({"kind": "covariate_value", "covariate": "wt", "value": 70.0}),
            ),
            record(1, -3.0, state_start()),
            record(2, -3.0, dose()),
        ],
    );
    with_covariate["covariates"] = json!([{
        "id": "wt",
        "value": {"type": "numeric", "unit": "kg"},
        "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}
    }]);
    compile(&with_covariate).unwrap();
}

#[test]
fn a_subject_declares_at_most_one_state_start() {
    refused(
        &document(
            true,
            vec![
                record(0, -3.0, state_start()),
                record(1, -2.0, state_start()),
                record(2, 0.0, dose()),
            ],
        ),
        "more than one state_start",
    );
}

#[test]
fn the_state_start_sorts_ahead_of_every_record_at_its_time() {
    let population = compile(&document(
        true,
        vec![
            record(
                0,
                -3.0,
                json!({"kind": "dose", "administration": "iv", "amount": 100.0, "order": 1}),
            ),
            record(
                1,
                -3.0,
                json!({"kind": "observation", "value": 1.0, "order": 0}),
            ),
            record(2, -3.0, state_start()),
        ],
    ))
    .unwrap_or_else(|error| panic!("{error}"));
    let events = &population.subjects[0].events;
    assert!(matches!(events[0].event, EventKind::StateStart { .. }));
    assert!(execution_order(&events[0], &events[1]).is_lt());
    assert!(execution_order(&events[1], &events[0]).is_gt());
}

#[test]
fn the_timeline_and_the_state_start_round_trip() {
    let document = document(
        true,
        vec![record(0, -3.0, state_start()), record(1, 0.0, dose())],
    );
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    let again = serde_json::to_value(&loaded).unwrap();
    assert_eq!(again["timeline"], json!({"origin": {"name": "first_dose"}}));
    assert_eq!(again["records"][0]["kind"], json!("state_start"));
    assert_eq!(
        load_event_document(&serde_json::to_vec(&again).unwrap())
            .unwrap()
            .document,
        loaded
    );
    // A state start carries nothing but its time.
    let mut extra = document.clone();
    extra["records"][0]["value"] = json!(1.0);
    let message = load_event_document(&serde_json::to_vec(&extra).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("unknown field value in state_start"),
        "{message}"
    );
}

fn profile(timeline: bool) -> DataBindingProfile {
    let mut profile: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    profile["event_codes"]["9"] = json!("state_start");
    if timeline {
        profile["timeline"] = json!({"origin": {"name": "first_dose"}});
    }
    serde_json::from_value(profile).unwrap()
}

const CSV: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER\n\
s1,-24,9,,,1,0,,0\n\
s1,-2,0,,1.5,0,0,,1\n\
s1,0,1,100,,1,0,,0\n\
s1,1,0,,4.0,0,0,,1\n";

#[test]
fn a_binding_reads_negative_times_and_a_state_start_only_under_its_timeline() {
    let outcome: DataBindingOutcome = bind_csv(&profile(true), CSV.as_bytes());
    let document = outcome
        .document
        .unwrap_or_else(|| panic!("{:?}", outcome.report.diagnostics));
    assert_eq!(
        serde_json::to_value(&document.timeline).unwrap(),
        json!({"origin": {"name": "first_dose"}})
    );
    let population = compile_event_document(&document).unwrap();
    assert_eq!(population.subjects[0].state_start(), -24.0);

    let refused = bind_csv(&profile(false), CSV.as_bytes());
    assert!(refused.document.is_none());
    let message = &refused.report.diagnostics[0].message;
    assert!(message.contains("declared timeline"), "{message}");
}
