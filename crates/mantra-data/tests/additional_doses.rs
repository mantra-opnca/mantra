//! Additional doses (`ADDL`/`II`, issue #318): a dose row with `ADDL = n` and `II = d` binds as
//! the row's dose plus `n` further dose records at `t + d, ..., t + n d`, each with a row of its
//! own numbered after the last data row, and the report maps each back to its data row. The
//! expected times below are written out by hand, so an off-by-one count, a dropped dose or a
//! shared row fails them.

use mantra_data::{bind_csv, DataBindingOutcome, DataBindingProfile, EventKind};
use serde_json::{json, Value};

fn profile() -> Value {
    let mut profile: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    profile["columns"]["addl"] = json!("ADDL");
    profile["columns"]["ii"] = json!("II");
    profile
}

fn bind(profile: &Value, csv: &str) -> DataBindingOutcome {
    let profile: DataBindingProfile = serde_json::from_value(profile.clone()).unwrap();
    bind_csv(&profile, csv.as_bytes())
}

#[track_caller]
fn assert_failed(outcome: &DataBindingOutcome, expected: &str) {
    assert!(outcome.document.is_none(), "expected a refusal");
    let message = &outcome.report.diagnostics[0].message;
    assert!(message.contains(expected), "`{message}` lacks `{expected}`");
}

const HEADER: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,ADDL,II";

/// `(subject, time, source_row, amount)` of every dose record, in document order.
fn doses(outcome: &DataBindingOutcome) -> Vec<(String, f64, usize, f64)> {
    outcome
        .document
        .as_ref()
        .expect("bound")
        .records
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::Dose { amount, .. } => Some((
                record.subject.0.clone(),
                record.time,
                record.source_row,
                amount.unwrap(),
            )),
            _ => None,
        })
        .collect()
}

#[test]
fn each_additional_dose_is_its_own_record_with_a_row_of_its_own() {
    // Data rows 0..=4; s1's dose implies three more, s2's one more.
    let csv = format!(
        "{HEADER}\n\
         s1,0,1,100,,1,0,,0,3,24\n\
         s1,80,0,,2.5,0,0,,1,,\n\
         s2,0,1,50,,1,0,,0,1,12\n\
         s2,30,0,,1.5,0,0,,1,,\n\
         s2,40,1,20,,1,0,,0,0,\n"
    );
    let outcome = bind(&profile(), &csv);
    assert_eq!(
        format!("{:?}", outcome.report.status),
        "Success",
        "{:?}",
        outcome.report.diagnostics
    );
    let mut bound = doses(&outcome);
    bound.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    assert_eq!(
        bound,
        vec![
            ("s1".into(), 0.0, 0, 100.0),
            ("s1".into(), 24.0, 5, 100.0),
            ("s1".into(), 48.0, 6, 100.0),
            ("s1".into(), 72.0, 7, 100.0),
            ("s2".into(), 0.0, 2, 50.0),
            ("s2".into(), 12.0, 8, 50.0),
            ("s2".into(), 40.0, 4, 20.0),
        ]
    );
    let table: Vec<(usize, usize, usize, f64)> = outcome
        .report
        .dose_expansion
        .iter()
        .map(|entry| {
            (
                entry.source_row,
                entry.record_row,
                entry.addl_index,
                entry.time,
            )
        })
        .collect();
    assert_eq!(
        table,
        vec![
            (0, 5, 1, 24.0),
            (0, 6, 2, 48.0),
            (0, 7, 3, 72.0),
            (2, 8, 1, 12.0)
        ]
    );
    // Lineage stays per data row: row 0 owns its dose and its three repeats.
    let row0 = &outcome.report.lineage[0];
    assert_eq!(row0.canonical_indices.len(), 4);
    assert!(row0.derivations.iter().any(|d| d.contains("ADDL 3")));
    assert_eq!(outcome.report.lineage.len(), 5, "one entry per data row");
    // Every record keeps a row of its own.
    let document = outcome.document.unwrap();
    let mut rows: Vec<usize> = document.records.iter().map(|r| r.source_row).collect();
    rows.sort_unstable();
    rows.dedup();
    assert_eq!(rows.len(), document.records.len());
}

#[test]
fn additional_infusions_repeat_their_rate_and_duration() {
    let mut profile = profile();
    profile["columns"]["rate"] = json!("RATE");
    profile["columns"]["route"] = json!("ROUTE");
    profile["route_mappings"] = json!({"IVI": "infusion"});
    let csv = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,ADDL,II,RATE,ROUTE\n\
               s1,0,1,100,,1,0,,0,2,12,50,IVI\n\
               s1,30,0,,2.5,0,0,,1,,,,IVI\n";
    let outcome = bind(&profile, csv);
    let document = outcome.document.expect("bound");
    let infusions: Vec<(f64, f64, f64)> = document
        .records
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::Dose {
                rate: Some(rate),
                duration: Some(duration),
                ..
            } => Some((record.time, *rate, *duration)),
            _ => None,
        })
        .collect();
    assert_eq!(
        infusions,
        vec![(0.0, 50.0, 2.0), (12.0, 50.0, 2.0), (24.0, 50.0, 2.0)]
    );
}

#[test]
fn ii_is_read_in_the_source_time_unit() {
    let mut profile = profile();
    // Source TIME in days, canonical hours: II = 1 day is 24 h.
    profile["units"]["time"] = json!({
        "source_unit": "d", "canonical_unit": "h", "factor": 24.0
    });
    let csv = format!("{HEADER}\ns1,0,1,100,,1,0,,0,2,1\ns1,3,0,,2.5,0,0,,1,,\n");
    let outcome = bind(&profile, &csv);
    let times: Vec<f64> = doses(&outcome).iter().map(|d| d.1).collect();
    assert_eq!(times, vec![0.0, 24.0, 48.0]);
}

#[test]
fn additional_doses_are_refused_by_name_where_they_have_no_meaning() {
    let profile = profile();
    for (row, expected) in [
        ("s1,0,1,100,,1,0,,0,2,", "ADDL 2 needs a positive II"),
        ("s1,0,1,100,,1,0,,0,2,0", "ADDL 2 needs a positive II"),
        (
            "s1,0,1,100,,1,0,,0,1.5,24",
            "ADDL must be a nonnegative integer",
        ),
        (
            "s1,0,1,100,,1,0,,0,-1,24",
            "ADDL must be a nonnegative integer",
        ),
        ("s1,0,1,100,,1,0,,0,0,-24", "II cannot be negative"),
        ("s1,4,0,,2.0,0,0,,1,2,24", "on a row that is not a dose"),
    ] {
        assert_failed(&bind(&profile, &format!("{HEADER}\n{row}\n")), expected);
    }
    // Either column without the other is a profile error.
    let mut alone = profile.clone();
    alone["columns"].as_object_mut().unwrap().remove("ii");
    let alone: DataBindingProfile = serde_json::from_value(alone).unwrap();
    let error = alone.validate().unwrap_err().to_string();
    assert!(error.contains("bound together"), "{error}");
    let mut alone = profile;
    alone["columns"].as_object_mut().unwrap().remove("addl");
    let alone: DataBindingProfile = serde_json::from_value(alone).unwrap();
    let error = alone.validate().unwrap_err().to_string();
    assert!(error.contains("is read only beside"), "{error}");
}

#[test]
fn an_unbound_addl_or_steady_state_column_is_still_refused() {
    let base: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    assert_failed(
        &bind(&base, &format!("{HEADER}\ns1,0,1,100,,1,0,,0,0,\n")),
        "unsupported G0 source semantic column 'ADDL'",
    );
    assert_failed(
        &bind(
            &profile(),
            &format!("{HEADER},SS\ns1,0,1,100,,1,0,,0,0,,1\n"),
        ),
        "unsupported G0 source semantic column 'SS'",
    );
}

#[test]
fn a_nominal_time_on_an_addl_row_is_refused_rather_than_synthesized() {
    let mut profile = profile();
    profile["columns"]["nominal_time"] = json!("NOMTIME");
    let csv = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,ADDL,II,NOMTIME\n\
               s1,0,1,100,,1,0,,0,2,24,0\n";
    assert_failed(&bind(&profile, csv), "a nominal time is never synthesized");
}

/// A cell that is not a number is refused with the column it came from, never read as zero or
/// skipped (issue #432): `ADDL` and `II` each name themselves.
#[test]
fn a_malformed_addl_or_ii_cell_is_refused_with_its_column() {
    let addl = format!("{HEADER}\ns1,0,1,100,,1,0,,0,three,24\n");
    assert_failed(&bind(&profile(), &addl), "malformed ADDL value 'three'");
    let ii = format!("{HEADER}\ns1,0,1,100,,1,0,,0,2,daily\n");
    assert_failed(&bind(&profile(), &ii), "malformed II value 'daily'");
    let infinite = format!("{HEADER}\ns1,0,1,100,,1,0,,0,2,inf\n");
    assert_failed(&bind(&profile(), &infinite), "II must be finite");
}
