//! The order a binding declares for infusion rows (issue #406) and the record values it reads
//! from a source column (issue #416). An infusion that starts where an observation is taken is
//! ambiguous until the profile orders it, and a v1alpha1 priority in a v1alpha2 profile is
//! refused rather than ignored. A record value sits on the observation record of its row and
//! nowhere else: a blank, an unread number and an endpoint it was not declared for are errors.

use mantra_data::{
    bind_csv, load_event_document, BindingReportStatus, CanonicalEventDocument, DataBindingOutcome,
    DataBindingProfile, EventKind,
};
use serde_json::{json, Value};

fn base() -> Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap()
}

fn profile(value: &Value) -> DataBindingProfile {
    serde_json::from_value(value.clone()).unwrap()
}

fn bind(value: &Value, csv: &str) -> DataBindingOutcome {
    bind_csv(&profile(value), csv.as_bytes())
}

#[track_caller]
fn bound(outcome: DataBindingOutcome) -> CanonicalEventDocument {
    assert_eq!(
        outcome.report.status,
        BindingReportStatus::Success,
        "{:?}",
        outcome.report.diagnostics
    );
    outcome.document.unwrap()
}

#[track_caller]
fn assert_failed(outcome: &DataBindingOutcome, expected: &str) {
    assert_eq!(outcome.report.status, BindingReportStatus::Failed);
    assert!(outcome.document.is_none());
    let message = &outcome.report.diagnostics[0].message;
    assert!(message.contains(expected), "`{message}` lacks `{expected}`");
}

#[track_caller]
fn assert_profile_refused(value: &Value, expected: &str) {
    let message = profile(value).validate().unwrap_err().to_string();
    assert!(message.contains(expected), "`{message}` lacks `{expected}`");
}

// ---- infusion order (#406) ------------------------------------------------------------------

fn infusion_profile(priorities: Value) -> Value {
    let mut value = base();
    value["columns"].as_object_mut().unwrap().remove("order");
    value["columns"]["rate"] = json!("RATE");
    value["columns"]["route"] = json!("ROUTE");
    value["route_mappings"] = json!({"IVI": "infusion"});
    value["event_priorities"] = priorities;
    value
}

/// An observation and an infusion start at time 2: once with a recorded rate, once with the rate
/// left to the model, the two places the binder writes an infusion row's record.
fn tied_infusion(rate: &str) -> String {
    format!(
        "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,RATE,ROUTE\n\
         s1,0,1,100,,1,0,,20,IVI\n\
         s1,2,0,,3.0,0,0,,,\n\
         s1,2,1,100,,1,0,,{rate},IVI\n"
    )
}

#[test]
fn an_infusion_tied_with_an_observation_is_ordered_by_its_own_priority() {
    for rate in ["20", ""] {
        let csv = tied_infusion(rate);
        for (infusion, observation, infusion_first) in [(1, 2, true), (2, 1, false)] {
            let document = bound(bind(
                &infusion_profile(json!({"infusion": infusion, "observation": observation})),
                &csv,
            ));
            let tied: Vec<bool> = document
                .records
                .iter()
                .filter(|record| record.time == 2.0)
                .map(|record| matches!(record.event, EventKind::Dose { .. }))
                .collect();
            assert_eq!(tied, vec![infusion_first, !infusion_first], "rate `{rate}`");
        }
        // `dose` orders bolus and extravascular rows only: it never stands in for `infusion`.
        for priorities in [
            json!({"observation": 2}),
            json!({"dose": 1, "observation": 2}),
        ] {
            assert_failed(&bind(&infusion_profile(priorities), &csv), "ambiguous");
        }
    }
}

#[test]
fn a_previous_schema_priority_is_refused_by_name_in_the_current_schema() {
    for (field, replacement) in [
        ("bolus_dose", "`dose`"),
        ("extravascular_dose", "`dose`"),
        ("infusion_start", "`infusion`"),
        ("infusion_stop", "one dose record"),
    ] {
        let value = infusion_profile(json!({field: 1}));
        assert_profile_refused(&value, &format!("event_priorities.{field} is a"));
        assert_profile_refused(&value, replacement);
    }
    assert_profile_refused(
        &infusion_profile(json!({"oral_dose": 1})),
        "event_priorities.extravascular_dose is a",
    );
    let mut earlier = infusion_profile(json!({"infusion": 1, "observation": 2}));
    earlier["schema_version"] = json!("mantra.data-binding/v1alpha1");
    assert_profile_refused(&earlier, "event_priorities.infusion requires");
}

/// A v1alpha1 profile keeps its priorities, and its hash now tells two of them apart: they order
/// the records differently, and were reported under one hash.
#[test]
fn a_previous_schema_priority_still_orders_and_is_part_of_the_profile_hash() {
    let earlier = |start: i32| {
        let mut value = infusion_profile(json!({"infusion_start": start, "observation": 2}));
        value["schema_version"] = json!("mantra.data-binding/v1alpha1");
        value
    };
    let first = bind(&earlier(1), &tied_infusion("20"));
    let last = bind(&earlier(3), &tied_infusion("20"));
    assert_ne!(first.report.profile_hash, last.report.profile_hash);
    let (first, last) = (bound(first), bound(last));
    assert!(matches!(first.records[1].event, EventKind::Dose { .. }));
    assert!(matches!(last.records[2].event, EventKind::Dose { .. }));
    // Written and read again, the profile is the same one.
    let parsed = profile(&earlier(1));
    let again: DataBindingProfile =
        serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
    assert_eq!(parsed, again);
}

// ---- record values (#416) -------------------------------------------------------------------

const HEADER: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,DVID,SD";

fn sd_column(extra: Value) -> Value {
    let mut column = json!({
        "column": "SD",
        "declaration": {
            "id": "sd",
            "value": {"type": "numeric", "unit": "mg/L", "lower": 0.0},
            "missingness": {"policy": "explicit_states", "states": ["not_reported"]}
        },
        "missing_codes": {"NR": "not_reported"},
        "unit_conversion": {"source_unit": "ug/L", "canonical_unit": "mg/L", "factor": 0.001}
    });
    for (key, value) in extra.as_object().unwrap() {
        column[key] = value.clone();
    }
    column
}

fn with_sd(column: Value) -> Value {
    let mut value = base();
    value["columns"]["endpoint"] = json!("DVID");
    value["endpoint_mappings"] = json!({"1": "CP", "2": "PD"});
    value["record_value_columns"] = json!([column]);
    value
}

fn declared_for(endpoints: Value) -> Value {
    let mut column = sd_column(json!({}));
    column["declaration"]["endpoints"] = endpoints;
    column
}

/// The whole bound document is the one a person would write: observed, censored, missing and
/// excluded records carry the converted value, the dose and the other endpoint's record do not.
#[test]
fn a_record_value_column_binds_the_document_written_by_hand() {
    let mut value = with_sd(declared_for(json!(["CP"])));
    value["columns"]["exclusion_reason"] = json!("EXCL");
    let document = bound(bind(
        &value,
        &format!(
            "{HEADER},EXCL\n\
             s1,0,1,100,,1,0,,0,,,\n\
             s1,1,0,,2.0,0,0,,1,1,250,\n\
             s1,2,0,,,0,1,0.5,1,1,NR,\n\
             s1,3,0,,,1,0,,1,1,100,\n\
             s1,4,0,,9.0,0,0,,1,1,500,hemolysed\n\
             s1,5,0,,7.0,0,0,,1,2,,\n"
        ),
    ));
    let written = load_event_document(
        &serde_json::to_vec(&json!({
            "schema_version": document.schema_version,
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "record_values": [{
                "id": "sd",
                "value": {"type": "numeric", "unit": "mg/L", "lower": 0.0},
                "missingness": {"policy": "explicit_states", "states": ["not_reported"]},
                "endpoints": ["CP"]
            }],
            "records": [
                {"subject": "s1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
                 "administration": "extravascular", "amount": 100.0},
                {"subject": "s1", "time": 1.0, "order": 1, "source_row": 1, "endpoint": "CP",
                 "kind": "observation", "value": 2.0, "record_values": {"sd": 0.25}},
                {"subject": "s1", "time": 2.0, "order": 1, "source_row": 2, "endpoint": "CP",
                 "kind": "censored_observation", "lloq": 0.5,
                 "record_values": {"sd": {"missing": "not_reported"}}},
                {"subject": "s1", "time": 3.0, "order": 1, "source_row": 3, "endpoint": "CP",
                 "kind": "missing_observation", "record_values": {"sd": 0.1}},
                {"subject": "s1", "time": 4.0, "order": 1, "source_row": 4, "endpoint": "CP",
                 "kind": "excluded_observation", "value": 9.0, "reason": "hemolysed",
                 "record_values": {"sd": 0.5}},
                {"subject": "s1", "time": 5.0, "order": 1, "source_row": 5, "endpoint": "PD",
                 "kind": "observation", "value": 7.0}
            ]
        }))
        .unwrap(),
    )
    .unwrap()
    .document;
    assert_eq!(document, written);
}

#[test]
fn a_record_value_cell_is_refused_where_no_record_would_carry_it() {
    let every = with_sd(sd_column(json!({})));
    let response = with_sd(declared_for(json!(["CP"])));
    for (value, row, expected) in [
        (
            &every,
            "s1,1,0,,2.0,0,0,,1,1,",
            "record value column 'SD' is blank on an observation row",
        ),
        (
            &every,
            "s1,1,1,50,,1,0,,1,,250",
            "record value column 'SD' has a value on a row with no observation record",
        ),
        (
            &response,
            "s1,1,0,,2.0,0,0,,1,2,250",
            "has a value on a row of endpoint PD, and is declared for endpoints CP only",
        ),
        (
            &every,
            "s1,1,0,,2.0,0,0,,1,1,wide",
            "malformed record value column 'SD'",
        ),
        (&every, "s1,1,0,,2.0,0,0,,1,1,-250", "bounds"),
    ] {
        assert_failed(
            &bind(value, &format!("{HEADER}\ns1,0,1,100,,1,0,,0,,\n{row}\n")),
            expected,
        );
    }
    // A declared missing code on a row that carries no value says nothing, and a blank may be one.
    let mut blank = every.clone();
    blank["record_value_columns"][0]["missing_codes"] = json!({"": "not_reported"});
    let document = bound(bind(
        &blank,
        &format!("{HEADER}\ns1,0,1,100,,1,0,,0,,\ns1,1,0,,2.0,0,0,,1,1,\n"),
    ));
    assert!(document.records[0].record_values.is_empty());
    assert_eq!(document.records[1].record_values["sd"].number(), None);
}

#[test]
fn a_record_value_column_is_checked_against_its_declaration_and_the_profile() {
    let mut categorical = sd_column(json!({}));
    categorical["declaration"]["value"] = json!({"type": "categorical", "levels": ["a"]});
    assert_profile_refused(&with_sd(categorical), "must be numeric");
    assert_profile_refused(
        &with_sd(sd_column(json!({
            "unit_conversion": {"source_unit": "ug/L", "canonical_unit": "ug/L", "factor": 1.0}
        }))),
        "conversion canonical unit must equal the declared unit 'mg/L'",
    );
    assert_profile_refused(
        &with_sd(sd_column(json!({"missing_codes": {"NR": "lost"}}))),
        "maps code 'NR' to undeclared missing state 'lost'",
    );
    assert_profile_refused(
        &with_sd(declared_for(json!(["CP", "ALB"]))),
        "declared for endpoint 'ALB', which no endpoint_mappings code maps to",
    );
    assert_profile_refused(
        &with_sd(sd_column(json!({"column": "DV"}))),
        "a source column cannot be assigned multiple binding roles",
    );
    let mut earlier = with_sd(sd_column(json!({})));
    earlier["schema_version"] = json!("mantra.data-binding/v1alpha1");
    assert_profile_refused(&earlier, "record-value column bindings");
    let csv = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,DVID\ns1,1,0,,2.0,0,0,,1,1\n";
    assert_failed(
        &bind(&with_sd(sd_column(json!({}))), csv),
        "source is missing configured column 'SD'",
    );
}
