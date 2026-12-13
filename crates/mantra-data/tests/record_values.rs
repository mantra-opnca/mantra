//! Declared record values (issue #329): a number an observation-class record carries beside its
//! measurement, such as a known measurement SD. Each is declared once in the header, every record
//! of an endpoint it applies to carries it or an explicit declared missing state, and absence is
//! never read as missing. A document without them is the bytes and fingerprint it was.

use mantra_data::{load_event_document, semantic_fingerprint, RecordValue};
use serde_json::{json, Value};

fn declaration(endpoints: &[&str]) -> Value {
    json!({
        "id": "sd",
        "value": {"type": "numeric", "unit": "mg/L", "lower": 0.0, "upper": 50.0},
        "missingness": {"policy": "explicit_states", "states": ["NOT_REPORTED"]},
        "endpoints": endpoints,
    })
}

fn document(declarations: Vec<Value>, records: Vec<Value>) -> Value {
    let mut document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    });
    if !declarations.is_empty() {
        document["record_values"] = Value::Array(declarations);
    }
    document
}

fn record(source_row: usize, body: Value) -> Value {
    let mut record = json!({"subject": "s1", "time": source_row as f64, "order": null,
        "source_row": source_row});
    for (key, value) in body.as_object().unwrap() {
        record[key] = value.clone();
    }
    record
}

fn observed(value: f64, record_values: Value) -> Value {
    json!({"kind": "observation", "value": value, "endpoint": "cp", "record_values": record_values})
}

fn load(document: &Value) -> mantra_types::Result<mantra_data::EventLoadResult> {
    load_event_document(&serde_json::to_vec(document).unwrap())
}

fn refusal(declarations: Vec<Value>, records: Vec<Value>) -> String {
    load(&document(declarations, records))
        .expect_err("the document must be refused")
        .to_string()
}

fn dose() -> Value {
    json!({"kind": "dose", "administration": "extravascular", "amount": 100.0})
}

#[test]
fn each_record_carries_its_own_value_or_a_declared_missing_state() {
    let loaded = load(&document(
        vec![declaration(&[])],
        vec![
            record(0, dose()),
            record(1, observed(2.0, json!({"sd": 0.25}))),
            record(2, observed(1.5, json!({"sd": {"missing": "NOT_REPORTED"}}))),
            record(
                3,
                json!({"kind": "missing_observation", "endpoint": "cp",
                    "record_values": {"sd": 0.5}}),
            ),
            record(
                4,
                json!({"kind": "censored_observation", "endpoint": "cp", "lloq": 0.1,
                    "record_values": {"sd": 0.1}}),
            ),
        ],
    ))
    .unwrap();
    let records = &loaded.document.records;
    assert_eq!(records[1].record_values["sd"], RecordValue::Number(0.25));
    assert_eq!(records[1].record_values["sd"].number(), Some(0.25));
    // A declared missing state stays a state: never a number, never zero.
    assert_eq!(records[2].record_values["sd"].number(), None);
    assert_eq!(records[3].record_values["sd"].number(), Some(0.5));
    assert!(records[0].record_values.is_empty());
    assert_eq!(loaded.document.record_values.len(), 1);
}

#[test]
fn a_document_without_record_values_keeps_its_bytes_and_fingerprint() {
    let plain = document(
        Vec::new(),
        vec![
            record(0, dose()),
            record(
                1,
                json!({"kind": "observation", "value": 2.0, "endpoint": "cp"}),
            ),
        ],
    );
    let loaded = load(&plain).unwrap().document;
    let written = serde_json::to_value(&loaded).unwrap();
    assert!(written.get("record_values").is_none());
    assert!(written["records"]
        .as_array()
        .unwrap()
        .iter()
        .all(|record| record.get("record_values").is_none()));
    // Declaring a record value changes the fingerprint: it is part of the data's meaning.
    let carrying = load(&document(
        vec![declaration(&[])],
        vec![
            record(0, dose()),
            record(1, observed(2.0, json!({"sd": 0.25}))),
        ],
    ))
    .unwrap()
    .document;
    assert_ne!(
        semantic_fingerprint(&loaded).unwrap(),
        semantic_fingerprint(&carrying).unwrap()
    );
}

#[test]
fn a_record_lacking_a_declared_value_is_refused_rather_than_read_as_missing() {
    let error = refusal(
        vec![declaration(&[])],
        vec![record(
            0,
            json!({"kind": "observation", "value": 2.0, "endpoint": "cp"}),
        )],
    );
    assert!(
        error.contains("subject s1 source row 0")
            && error.contains("lacks declared record value 'sd'")
            && error.contains("absence is never read as missing"),
        "{error}"
    );
}

#[test]
fn each_value_is_declared_in_bounds_and_for_the_record_endpoint() {
    let cases = [
        (
            vec![declaration(&[])],
            observed(2.0, json!({"sd": 0.25, "scale": 1.0})),
            "carries undeclared record value 'scale'",
        ),
        (
            vec![declaration(&[])],
            observed(2.0, json!({"sd": {"missing": "LOST"}})),
            "record value 'sd' has undeclared missing state 'LOST'",
        ),
        (
            vec![declaration(&[])],
            observed(2.0, json!({"sd": 80.0})),
            "record value 'sd' value 80 lies outside its declared bounds",
        ),
        (
            vec![declaration(&["effect"])],
            observed(2.0, json!({"sd": 0.25})),
            "record of endpoint cp carries record value 'sd', which is declared for endpoints \
effect only",
        ),
    ];
    for (declarations, body, expected) in cases {
        let error = refusal(declarations, vec![record(0, body)]);
        assert!(error.contains(expected), "`{error}` lacks `{expected}`");
    }
}

#[test]
fn a_value_declared_for_another_endpoint_is_not_required_of_this_one() {
    load(&document(
        vec![declaration(&["effect"])],
        vec![record(
            0,
            json!({"kind": "observation", "value": 2.0, "endpoint": "cp"}),
        )],
    ))
    .unwrap();
}

#[test]
fn only_an_individual_observation_class_record_carries_record_values() {
    let mut dose = dose();
    dose["record_values"] = json!({"sd": 0.25});
    assert_eq!(
        refusal(vec![declaration(&[])], vec![record(0, dose)]),
        "serialization failure: unknown field record_values in dose event record"
    );
    // An aggregate record's further values are its summary statistics.
    let aggregate = json!({"kind": "aggregate_observation", "endpoint": "cp", "value": 2.0,
        "statistics": {}, "record_values": {"sd": 0.25}});
    assert_eq!(
        refusal(vec![declaration(&[])], vec![record(0, aggregate)]),
        "serialization failure: unknown field record_values in aggregate_observation event record"
    );
}

#[test]
fn a_declaration_is_numeric_and_its_id_has_one_meaning() {
    let mut marker = declaration(&[]);
    marker["value"] = json!({"type": "marker"});
    let error = refusal(vec![marker], Vec::new());
    assert!(
        error.contains("record value 'sd' must be numeric"),
        "{error}"
    );

    let twice = refusal(vec![declaration(&[]), declaration(&[])], Vec::new());
    assert!(
        twice.contains("record value id 'sd' must be nonempty and unique"),
        "{twice}"
    );

    let mut clash = document(vec![declaration(&[])], Vec::new());
    clash["covariates"] = json!([{"id": "sd", "value": {"type": "numeric", "unit": "1"},
        "missingness": {"policy": "forbidden"}}]);
    let error = load(&clash).expect_err("one id, two meanings").to_string();
    assert!(error.contains("one id has one meaning"), "{error}");
}
