//! Issue #303, Stage 4: a data binding reads calendar timestamps, scheduled times and anchor
//! times. A local reading is an instant only through its declared zone; one inside a fall-back
//! fold is resolved by the declared rule and one inside a spring-forward gap is refused; TIME is
//! the elapsed time from the subject's declared origin reading, by exact integer arithmetic; each
//! subject gets one `calendar_origin` record. A nominal time is read like TIME and kept apart from
//! it; an anchor column becomes one marker occurrence per subject.

use mantra_data::{bind_csv, compile_event_document, DataBindingProfile, EventKind};
use serde_json::{json, Value};

fn profile(ambiguous: &str) -> DataBindingProfile {
    let mut profile: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    profile["columns"]["nominal_time"] = json!("NOMTIME");
    profile["anchor_columns"] = json!([{"column": "BIRTH", "series": "BIRTH"}]);
    profile["timeline"] = json!({"origin": {"name": "first_dose"}});
    profile["calendar"] = json!({
        "format": "%Y-%m-%d %H:%M",
        "time_zone": "America/New_York",
        "ambiguous": ambiguous,
        "origin_column": "ORIGIN"
    });
    serde_json::from_value(profile).unwrap()
}

/// Subject s1's TIME zero is 20:00 EDT on 2 November 2024 (00:00 UTC on the 3rd); New York falls
/// back from 02:00 EDT to 01:00 EST at 06:00 UTC, so 01:30 occurs twice.
const CSV: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,NOMTIME,BIRTH,ORIGIN\n\
s1,2024-11-02 20:00,1,100,,1,0,,0,2024-11-02 20:00,2024-11-01 08:00,2024-11-02 20:00\n\
s1,2024-11-03 00:30,0,,4.0,0,0,,1,2024-11-03 00:00,2024-11-01 08:00,2024-11-02 20:00\n\
s1,2024-11-03 01:30,0,,3.0,0,0,,1,,,2024-11-02 20:00\n\
s1,2024-11-03 20:00,0,,1.0,0,0,,1,2024-11-03 20:00,2024-11-01 08:00,2024-11-02 20:00\n";

fn times(ambiguous: &str) -> Result<Vec<(String, f64, Option<f64>)>, String> {
    let outcome = bind_csv(&profile(ambiguous), CSV.as_bytes());
    let Some(document) = outcome.document else {
        return Err(outcome.report.diagnostics[0].message.clone());
    };
    let population = compile_event_document(&document).unwrap();
    Ok(population.subjects[0]
        .events
        .iter()
        .map(|record| {
            let kind = match &record.event {
                EventKind::Dose { .. } => "dose".to_owned(),
                EventKind::Observation { .. } => "observation".to_owned(),
                EventKind::SeriesEvent { series, .. } => format!("marker {series}"),
                EventKind::CalendarOrigin { instant, time_zone } => {
                    format!("calendar origin {instant} {time_zone}")
                }
                other => format!("{other:?}"),
            };
            (kind, record.time, record.nominal_time)
        })
        .collect())
}

#[test]
fn a_timestamp_is_an_instant_only_through_its_zone_and_its_fold_rule() {
    // The first occurrence of 01:30 is 05:30 UTC, 5.5 h after the origin; the second is 6.5 h.
    let earlier = times("earlier").unwrap();
    let later = times("later").unwrap();
    let observation = |rows: &[(String, f64, Option<f64>)]| -> Vec<f64> {
        rows.iter()
            .filter(|row| row.0 == "observation")
            .map(|row| row.1)
            .collect()
    };
    assert_eq!(observation(&earlier), vec![4.5, 5.5, 25.0]);
    assert_eq!(observation(&later), vec![4.5, 6.5, 25.0]);
    // 20:00 EST on the 3rd is 01:00 UTC on the 4th: 25 h, not the 24 a naive subtraction gives.
    // The birth at 08:00 EDT on 1 November is 36 h before the origin.
    assert_eq!(
        earlier,
        vec![
            ("marker BIRTH".to_owned(), -36.0, None),
            (
                "calendar origin 2024-11-03T00:00:00Z America/New_York".to_owned(),
                0.0,
                None
            ),
            ("dose".to_owned(), 0.0, Some(0.0)),
            ("observation".to_owned(), 4.5, Some(4.0)),
            ("observation".to_owned(), 5.5, None),
            ("observation".to_owned(), 25.0, Some(25.0)),
        ]
    );
    let refused = times("reject").unwrap_err();
    assert!(refused.contains("occurs twice"), "{refused}");
    assert!(refused.contains("data row 2"), "{refused}");
}

#[test]
fn a_binding_records_how_it_resolved_a_fold() {
    let outcome = bind_csv(&profile("later"), CSV.as_bytes());
    let row = outcome
        .report
        .lineage
        .iter()
        .find(|lineage| lineage.source_row == 2)
        .unwrap();
    assert!(
        row.derivations
            .iter()
            .any(|note| note.contains("read as its second occurrence")),
        "{:?}",
        row.derivations
    );
}

#[test]
fn a_reading_in_a_gap_or_a_subject_with_two_origins_or_births_is_refused() {
    let gap = CSV.replace("2024-11-03 01:30,0", "2024-03-10 02:30,0");
    let outcome = bind_csv(&profile("earlier"), gap.as_bytes());
    let message = &outcome.report.diagnostics[0].message;
    assert!(message.contains("daylight-saving gap"), "{message}");

    let two_origins = CSV.replace(
        "s1,2024-11-03 20:00,0,,1.0,0,0,,1,2024-11-03 20:00,2024-11-01 08:00,2024-11-02 20:00",
        "s1,2024-11-03 20:00,0,,1.0,0,0,,1,2024-11-03 20:00,2024-11-01 08:00,2024-11-02 21:00",
    );
    let outcome = bind_csv(&profile("earlier"), two_origins.as_bytes());
    let message = &outcome.report.diagnostics[0].message;
    assert!(message.contains("differing calendar origins"), "{message}");

    let two_births = CSV.replace(
        "2024-11-03 20:00,2024-11-01 08:00",
        "2024-11-03 20:00,2024-11-01 09:00",
    );
    let outcome = bind_csv(&profile("earlier"), two_births.as_bytes());
    let message = &outcome.report.diagnostics[0].message;
    assert!(
        message.contains("differing values in anchor column 'BIRTH'"),
        "{message}"
    );

    let mut bad_zone = profile("earlier");
    bad_zone.calendar.as_mut().unwrap().time_zone = "Mars/Olympus_Mons".into();
    let outcome = bind_csv(&bad_zone, CSV.as_bytes());
    let message = &outcome.report.diagnostics[0].message;
    assert!(
        message.contains("not in the bundled tz database"),
        "{message}"
    );
}

#[test]
fn numeric_nominal_and_anchor_columns_read_like_time() {
    let mut profile: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    profile["columns"]["nominal_time"] = json!("NOMTIME");
    profile["anchor_columns"] = json!([{"column": "BIRTH", "series": "BIRTH"}]);
    profile["timeline"] = json!({"origin": {"name": "first_dose"}});
    // Source minutes, canonical hours.
    profile["units"]["time"] = json!({"source_unit": "min", "canonical_unit": "h",
                                      "factor": 1.0 / 60.0});
    profile["units"]["rate"] = json!({"source_unit": "mg/h", "canonical_unit": "mg/h",
                                      "factor": 1.0});
    let profile: DataBindingProfile = serde_json::from_value(profile).unwrap();
    let csv = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,NOMTIME,BIRTH\n\
s1,0,1,100,,1,0,,0,0,-600\n\
s1,62,0,,4.0,0,0,,1,60,-600\n\
s1,125,0,,3.0,0,0,,1,,\n";
    let outcome = bind_csv(&profile, csv.as_bytes());
    let document = outcome
        .document
        .unwrap_or_else(|| panic!("{:?}", outcome.report.diagnostics));
    let rows: Vec<(f64, Option<f64>, bool)> = document
        .records
        .iter()
        .map(|record| {
            (
                record.time,
                record.nominal_time,
                matches!(record.event, EventKind::SeriesEvent { .. }),
            )
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            (-10.0, None, true),
            (0.0, Some(0.0), false),
            (62.0 * (1.0 / 60.0), Some(1.0), false),
            (125.0 * (1.0 / 60.0), None, false),
        ]
    );
}
