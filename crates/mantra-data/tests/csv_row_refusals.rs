//! What a CSV source is refused for under a valid binding profile, by name: a header the binding
//! cannot read, and a data row whose cells contradict each other or the binding. Each refusal is
//! a failed report naming the row and the rule, never a partial event document.

use mantra_data::{bind_csv, bind_csv_profile_bytes, DataBindingOutcome, DataBindingProfile};
use serde_json::{json, Value};

fn base() -> Value {
    serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap()
}

/// The fixture profile with RATE, DUR, route and compartment columns bound.
fn infusion_profile() -> Value {
    let mut profile = base();
    profile["columns"]["rate"] = json!("RATE");
    profile["columns"]["dur"] = json!("DUR");
    profile["columns"]["route"] = json!("ROUTE");
    profile["columns"]["compartment"] = json!("CMT");
    profile["route_mappings"] = json!({"PO": "extravascular", "IVI": "infusion"});
    profile["compartment_mappings"] = json!({"1": "extravascular", "2": "infusion"});
    profile
}

fn bind(profile: &Value, csv: &str) -> DataBindingOutcome {
    let profile: DataBindingProfile = serde_json::from_value(profile.clone()).unwrap();
    bind_csv(&profile, csv.as_bytes())
}

#[track_caller]
fn assert_failed(outcome: &DataBindingOutcome, expected: &str) {
    assert!(outcome.document.is_none());
    assert_eq!(format!("{:?}", outcome.report.status), "Failed");
    let message = &outcome.report.diagnostics[0].message;
    assert!(message.contains(expected), "`{message}` lacks `{expected}`");
}

const HEADER: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER";
const DOSE: &str = "s1,0,1,100,,1,0,,0";

/// The fixture header with one data row after the first dose: the row is data row 1 (rows count from zero).
fn with_row(row: &str) -> String {
    format!("{HEADER}\n{DOSE}\n{row}\n")
}

#[test]
fn a_header_the_binding_cannot_read_is_refused() {
    let profile = base();
    assert_failed(
        &bind(&profile, &format!("{HEADER},DV\n{DOSE},1\n")),
        "duplicate CSV header 'DV'",
    );
    assert_failed(
        &bind(
            &profile,
            "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ\ns1,0,1,100,,1,0,\n",
        ),
        "source is missing configured column 'ORDER'",
    );
    let outcome = bind_csv(
        &serde_json::from_value(profile).unwrap(),
        b"ID,TIME,\xff\xfe\ns1,0,1\n",
    );
    assert_failed(&outcome, "malformed CSV header");
    let outcome = bind_csv_profile_bytes(b"{\"schema_version\": 3}", HEADER.as_bytes());
    assert_failed(&outcome, "malformed data-binding profile");
}

#[test]
fn a_row_whose_cells_contradict_each_other_is_refused_by_its_rule() {
    let profile = base();
    for (row, expected) in [
        (
            " ,1,0,,2.0,0,0,,",
            "data row 1: validation error: ID cannot be empty",
        ),
        (
            "s1,-1,0,,2.0,0,0,,",
            "data row 1: validation error: TIME cannot be negative",
        ),
        (
            "s1,1,0,,2.0,0,0,,1.5",
            "event order must be a 32-bit integer",
        ),
        (
            "s1,1,0,,2.0,1,0,,",
            "MDV marks a missing observation but DV is present",
        ),
        (
            "s1,1,1,100,,1,1,,",
            "dose row cannot be censored or carry an observation exclusion reason",
        ),
        ("s1,1,1,-5,,1,0,,", "AMT must be positive"),
    ] {
        assert_failed(&bind(&profile, &with_row(row)), expected);
    }
    // The same rows corrected bind: the observation and the second dose.
    let outcome = bind(&profile, &with_row("s1,1,0,,2.0,0,0,,2"));
    let document = outcome.document.expect("a corrected row binds");
    assert_eq!(document.records.len(), 2);
}

#[test]
fn a_dose_rows_rate_duration_and_route_must_agree() {
    let profile = infusion_profile();
    let header = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,RATE,DUR,ROUTE,CMT";
    let dose = |cells: &str| format!("{header}\ns1,0,1,{cells}\n");
    for (cells, expected) in [
        ("100,,1,0,,,-10,,IVI,", "RATE and DUR cannot be negative"),
        ("100,,1,0,,,10,,PO,", "RATE/DUR require an infusion route"),
        (
            ",,1,0,,,10,,IVI,",
            "infusion requires at least two of AMT, RATE, and DUR",
        ),
        (
            "100,,1,0,,,1e-320,,IVI,",
            "derived infusion RATE and DUR must be positive and finite",
        ),
        ("100,,1,0,,,10,,,9", "unsupported compartment code '9'"),
        (
            "100,,1,0,,,10,,IVI,1",
            "route and compartment mappings disagree",
        ),
    ] {
        assert_failed(&bind(&profile, &dose(cells)), expected);
    }
    // A compartment code alone routes the dose; AMT and RATE derive the duration.
    let outcome = bind(&profile, &dose("100,,1,0,,,10,,,2"));
    let document = outcome
        .document
        .expect("a compartment-routed infusion binds");
    let record = serde_json::to_value(&document.records[0]).unwrap();
    assert_eq!(record["rate"], json!(10.0));
    assert_eq!(record["duration"], json!(10.0));
    assert_eq!(record["administration"], json!("iv"));
}
