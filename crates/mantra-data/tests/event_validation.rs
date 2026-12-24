//! What an event document is refused for, by name: one record at a time, in the header and across
//! record kinds. Distinct record states are never merged, so a record that claims two (a value and
//! a missing state, a reported summary with censoring limits) is an error saying which, and a
//! record outside the unified dose event of the current schema is refused rather than migrated.

use mantra_data::{compile_event_document, load_event_document};
use serde_json::{json, Value};

fn document(records: Vec<Value>) -> Value {
    json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    })
}

fn record(source_row: usize, time: f64, body: Value) -> Value {
    let mut record =
        json!({"subject": "s1", "time": time, "order": null, "source_row": source_row});
    for (key, value) in body.as_object().unwrap() {
        record[key] = value.clone();
    }
    record
}

fn dose(extra: Value) -> Value {
    let mut body = json!({"kind": "dose", "administration": "extravascular", "amount": 100.0});
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

fn load(document: &Value) -> mantra_types::Result<mantra_data::EventLoadResult> {
    load_event_document(&serde_json::to_vec(document).unwrap())
}

fn refusal(body: Value) -> String {
    let document = document(vec![record(0, 0.0, body)]);
    load(&document)
        .expect_err("the record must be refused")
        .to_string()
}

fn assert_refused(expected: &str, body: Value) {
    let error = refusal(body);
    assert!(
        error.starts_with("validation error: ") && error.contains(expected),
        "`{error}` lacks `{expected}`"
    );
}

#[test]
fn a_plain_document_loads_so_that_each_refusal_is_the_edit_alone() {
    let loaded = load(&document(vec![
        record(0, 0.0, dose(json!({}))),
        record(1, 1.0, json!({"kind": "observation", "value": 2.0})),
    ]))
    .unwrap();
    assert_eq!(loaded.document.records.len(), 2);
}

#[test]
fn a_dose_is_refused_for_each_field_that_is_not_a_dose() {
    assert_refused(
        "dose tag keys cannot be empty",
        dose(json!({"tags": {"": "A"}})),
    );
    assert_refused(
        "dose amount must be positive and finite",
        dose(json!({"amount": 0.0})),
    );
    assert_refused(
        "dose amount must be positive and finite",
        dose(json!({"amount": -5.0})),
    );
    assert_refused(
        "dose rate must be positive and finite",
        dose(json!({"rate": -1.0, "duration": 2.0})),
    );
    assert_refused(
        "dose duration must be positive and finite",
        dose(json!({"duration": 0.0, "rate": 1.0})),
    );
    assert_refused(
        "dose lag must be non-negative and finite",
        dose(json!({"lag": -0.5})),
    );
    for bioavailability in [0.0, 1.5, -0.1] {
        assert_refused(
            "dose bioavailability must lie in (0, 1]",
            dose(json!({"bioavailability": bioavailability})),
        );
    }
    // A rate or duration alone does not fix an infusion; an amount alone leaves the rest to the model.
    assert_refused(
        "an event-supplied rate or duration requires a second amount/rate/duration field",
        json!({"kind": "dose", "administration": "iv", "rate": 5.0}),
    );
    assert_refused(
        "inconsistent dose amount/rate/duration triple",
        dose(json!({"rate": 10.0, "duration": 2.0})),
    );
    // The same triple, consistent, is admitted: 100 = 50 * 2.
    let consistent = document(vec![record(
        0,
        0.0,
        dose(json!({"rate": 50.0, "duration": 2.0})),
    )]);
    load(&consistent).unwrap();
    // A lag of zero and a bioavailability of one are the boundaries of the admitted ranges.
    let edges = document(vec![record(
        0,
        0.0,
        dose(json!({"lag": 0.0, "bioavailability": 1.0})),
    )]);
    load(&edges).unwrap();
}

#[test]
fn series_and_covariate_records_name_their_declaration_and_carry_one_state() {
    assert_refused(
        "series event requires a nonempty series id",
        json!({"kind": "series_event", "series": " "}),
    );
    assert_refused(
        "series 's' event cannot carry both a value and a missing state",
        json!({"kind": "series_event", "series": "s", "value": 1.0, "missing": "NA"}),
    );
    assert_refused(
        "covariate value requires a nonempty covariate id",
        json!({"kind": "covariate_value", "covariate": "", "value": 1.0}),
    );
    assert_refused(
        "covariate 'WT' value cannot carry both a value and a missing state",
        json!({"kind": "covariate_value", "covariate": "WT", "value": 1.0, "missing": "NA"}),
    );
    // A well-formed record of an undeclared series is refused by the declaration check instead.
    assert_refused(
        "series event references undeclared series 's'",
        json!({"kind": "series_event", "series": "s", "value": 1.0}),
    );
}

#[test]
fn a_reset_names_each_compartment_once() {
    assert_refused(
        "reset compartment names cannot be empty",
        json!({"kind": "reset", "compartments": ["central", " "]}),
    );
    assert_refused(
        "reset names compartment 'central' more than once",
        json!({"kind": "reset", "compartments": ["central", "depot", "central"]}),
    );
    load(&document(vec![record(
        0,
        0.0,
        json!({"kind": "reset", "compartments": ["central", "depot"]}),
    )]))
    .unwrap();
}

#[test]
fn aggregate_and_excluded_observations_keep_their_states_apart() {
    assert_refused(
        "aggregate observation carries neither a reported value nor any summary statistic",
        json!({"kind": "aggregate_observation"}),
    );
    assert_refused(
        "an aggregate observation with a reported value cannot also carry censoring limits",
        json!({"kind": "aggregate_observation", "value": 3.0, "lloq": 0.1}),
    );
    assert_refused(
        "excluded observation requires a nonempty reason",
        json!({"kind": "excluded_observation", "value": 1.0, "reason": "  "}),
    );
    // An excluded observation with a reason and no value is a distinct, admitted state.
    load(&document(vec![record(
        0,
        0.0,
        json!({"kind": "excluded_observation", "value": null, "reason": "hemolysed sample"}),
    )]))
    .unwrap();
    // A censored observation's limits are exactly the ones its direction names, positive, in order.
    for (body, expected) in [
        (
            json!({"kind": "censored_observation", "direction": "interval", "lloq": 5.0, "uloq": 1.0}),
            "interval censoring requires lloq < uloq",
        ),
        (
            json!({"kind": "censored_observation", "direction": "right"}),
            "right censoring requires uloq",
        ),
        (
            json!({"kind": "censored_observation", "direction": "right", "lloq": 1.0}),
            "right censoring must not carry lloq",
        ),
        (
            json!({"kind": "censored_observation", "direction": "left", "lloq": 1.0, "uloq": 2.0}),
            "left censoring must not carry uloq",
        ),
        (
            json!({"kind": "censored_observation", "lloq": -1.0}),
            "LLOQ must be positive and finite",
        ),
    ] {
        assert_refused(expected, body);
    }
}

#[test]
fn the_header_is_checked_before_any_record() {
    let mut wrong_version = document(vec![]);
    wrong_version["schema_version"] = json!("mantra.events/v9");
    assert!(load(&wrong_version).is_err());

    for field in ["time", "amount", "concentration"] {
        let mut empty_unit = document(vec![record(0, 0.0, dose(json!({})))]);
        empty_unit["units"][field] = json!("  ");
        let error = load(&empty_unit).unwrap_err().to_string();
        assert_eq!(
            error, "validation error: canonical event units cannot be empty",
            "{field}"
        );
    }
    // The legacy per-kind dose records belong to the older schemas, not the current one.
    for legacy in [
        json!({"kind": "bolus_dose", "amount": 10.0}),
        json!({"kind": "extravascular_dose", "amount": 10.0}),
        json!({"kind": "infusion_start", "rate": 1.0}),
        json!({"kind": "infusion_stop", "rate": 1.0}),
    ] {
        assert_eq!(
            refusal(legacy),
            "validation error: current event documents must use the unified dose event"
        );
    }
}

#[test]
fn runtime_only_markers_are_not_event_kinds_a_document_may_name() {
    for kind in ["occasion_switch", "analysis_probe", "no_such_kind"] {
        let mut body = json!({"kind": kind});
        if kind == "occasion_switch" {
            body["group"] = json!(0);
        }
        if kind == "analysis_probe" {
            body["side"] = json!("before");
        }
        let error = load(&document(vec![record(0, 0.0, body)]))
            .expect_err("a runtime-only marker is not document input")
            .to_string();
        assert!(error.contains("unknown event kind"), "{kind}: {error}");
    }
}

#[test]
fn a_record_time_must_be_a_real_number_before_the_document_compiles() {
    let doc = document(vec![record(
        0,
        -1.0,
        json!({"kind": "observation", "value": 1.0}),
    )]);
    // The document itself loads: validation is per record, compilation is per subject timeline.
    let loaded = load(&doc);
    let compiled = loaded.and_then(|l| compile_event_document(&l.document));
    let error = compiled.unwrap_err().to_string();
    // Without a declared timeline, a time before the origin has no meaning (issue #303).
    assert!(
        error.contains("subject s1 has negative time -1 at source row 0"),
        "{error}"
    );
}

/// A document cannot write one on another record; a caller building records can, and compiling
/// them refuses it by the record's own row.
#[test]
fn only_an_observation_class_record_carries_record_values() {
    let mut observed = record(1, 1.0, json!({"kind": "observation", "value": 2.0}));
    observed["record_values"] = json!({"sd": 0.1});
    let mut written = document(vec![record(0, 0.0, dose(json!({}))), observed]);
    written["record_values"] = json!([{
        "id": "sd",
        "value": {"type": "numeric", "unit": "mg/L", "lower": 0.0},
        "missingness": {"policy": "forbidden"}
    }]);
    let mut loaded = load(&written).unwrap().document;
    let row = |document: &mantra_data::CanonicalEventDocument, wanted: bool| {
        let is = |r: &&mantra_data::EventRecord| r.event.is_observation() == wanted;
        document.records.iter().position(|r| is(&r)).unwrap()
    };
    let (dose_row, observed_row) = (row(&loaded, false), row(&loaded, true));
    mantra_data::compile_event_document(&loaded).unwrap();
    loaded.records[dose_row].record_values = loaded.records[observed_row].record_values.clone();
    let error = mantra_data::compile_event_document(&loaded)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "source row 0: only an observed, censored, missing or excluded observation carries \
             record values"
        ),
        "{error}"
    );
}

/// A kernel that keeps one route's doses whole still has the other route's lowered to actions
/// (issue #259).
#[test]
fn a_dose_of_a_route_that_is_not_lowered_stays_as_written() {
    let mut oral = dose(json!({}));
    oral["administration"] = json!("extravascular");
    let mut bolus = dose(json!({}));
    bolus["administration"] = json!("iv");
    let loaded = load(&document(vec![record(0, 0.0, oral), record(1, 1.0, bolus)])).unwrap();
    let population = mantra_data::compile_event_document(&loaded.document).unwrap();
    let subject = &population.subjects[0];
    let iv = |route| matches!(route, mantra_data::DoseAdministration::Iv);
    let lowered = mantra_data::lower_doses_where(subject, iv).unwrap();
    assert_eq!(lowered.events[0], subject.events[0]);
    assert!(matches!(
        lowered.events[1].event,
        mantra_data::EventKind::BolusDose { .. }
    ));
    assert!(!mantra_data::is_lowered_where(subject, iv));
    assert!(mantra_data::is_lowered_where(&lowered, iv));
}
