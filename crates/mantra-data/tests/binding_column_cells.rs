//! How a binding reads the cells of its declared columns, and what it refuses by name: a cell
//! that is not a number or a declared code, a series, dose-tag, covariate or measurement column
//! whose code maps contradict their declaration, a calendar reading that cannot be an instant.
//! Each refusal edits one thing of a profile that binds, and each binding that succeeds is
//! checked for the records it wrote.

use mantra_data::{
    bind_csv, bind_csv_with_definitions, BindingReportStatus, DataBindingOutcome,
    DataBindingProfile, DoseAdministration, EventKind, SeriesValue,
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
fn assert_failed(outcome: &DataBindingOutcome, expected: &str) {
    assert!(outcome.document.is_none());
    assert_eq!(outcome.report.status, BindingReportStatus::Failed);
    let message = &outcome.report.diagnostics[0].message;
    assert!(message.contains(expected), "`{message}` lacks `{expected}`");
}

#[track_caller]
fn assert_profile_refused(value: &Value, expected: &str) {
    let message = profile(value).validate().unwrap_err().to_string();
    assert!(message.contains(expected), "`{message}` lacks `{expected}`");
}

#[track_caller]
fn bound(outcome: DataBindingOutcome) -> mantra_data::CanonicalEventDocument {
    assert_eq!(
        outcome.report.status,
        BindingReportStatus::Success,
        "{:?}",
        outcome.report.diagnostics
    );
    outcome.document.unwrap()
}

const HEADER: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER";
const DOSE: &str = "s1,0,1,100,,1,0,,0";

#[test]
fn a_cell_that_is_not_a_number_or_a_declared_code_is_refused_by_its_column() {
    let profile = base();
    for (row, expected) in [
        (
            "s1,1,0,,2.0,0,0,,abc",
            "data row 1: validation error: malformed event order value 'abc'",
        ),
        ("s1,1,0,,2.0,7,0,,1", "unknown MDV boolean code '7'"),
        ("s1,1,0,,2.0,0,x,,1", "unknown CENS boolean code 'x'"),
        ("s1,1,0,,two,0,0,,1", "malformed DV value 'two'"),
        ("s1,1,0,,inf,0,0,,1", "DV must be finite"),
        ("s1,1,1,1x,,1,0,,1", "malformed AMT value '1x'"),
        ("s1,1,9,,2.0,0,0,,1", "unsupported EVID code '9'"),
        ("s1,1,0,,,0,0,,1", "observation row has no DV"),
    ] {
        assert_failed(
            &bind(&profile, &format!("{HEADER}\n{DOSE}\n{row}\n")),
            expected,
        );
    }
    let document = bound(bind(
        &profile,
        &format!("{HEADER}\n{DOSE}\ns1,1,0,,2.0,0,0,,1\n"),
    ));
    assert_eq!(
        document.records[1].event,
        EventKind::Observation { value: 2.0 }
    );

    let mut infusion = base();
    infusion["columns"]["rate"] = json!("RATE");
    infusion["columns"]["dur"] = json!("DUR");
    infusion["columns"]["route"] = json!("ROUTE");
    infusion["route_mappings"] = json!({"IVI": "infusion"});
    let header = format!("{HEADER},RATE,DUR,ROUTE");
    for (cells, expected) in [
        ("100,,1,0,,0,fast,,IVI", "malformed RATE value 'fast'"),
        ("100,,1,0,,0,,long,IVI", "malformed DUR value 'long'"),
        ("100,,1,0,,0,10,,XX", "unsupported route code 'XX'"),
        (
            "100,,1,0,,0,10,20,IVI",
            "inconsistent AMT/RATE/DUR infusion triple",
        ),
    ] {
        assert_failed(
            &bind(&infusion, &format!("{header}\ns1,0,1,{cells}\n")),
            expected,
        );
    }
    // RATE and DUR alone derive the amount: 10 mg/h for 3 h is 30 mg.
    let document = bound(bind(
        &infusion,
        &format!("{header}\ns1,0,1,,,1,0,,0,10,3,IVI\n"),
    ));
    assert!(matches!(
        document.records[0].event,
        EventKind::Dose { amount: Some(amount), rate: Some(10.0), duration: Some(3.0), .. }
            if amount == 30.0
    ));
}

#[test]
fn a_profile_without_an_mdv_column_reads_every_observation_as_observed() {
    let mut value = base();
    value["columns"].as_object_mut().unwrap().remove("mdv");
    value.as_object_mut().unwrap().remove("mdv_mapping");
    profile(&value).validate().unwrap();
    let document = bound(bind(
        &value,
        "ID,TIME,EVID,AMT,DV,CENS,LLOQ,ORDER\ns1,0,1,100,,0,,0\ns1,1,0,,2.5,0,,1\n",
    ));
    assert_eq!(document.records.len(), 2);
    assert_eq!(
        document.records[1].event,
        EventKind::Observation { value: 2.5 }
    );
}

fn calendar_profile() -> Value {
    let mut value = base();
    value["timeline"] = json!({"origin": {"name": "first_dose"}});
    value["calendar"] = json!({
        "format": "%Y-%m-%d %H:%M",
        "time_zone": "UTC",
        "ambiguous": "reject",
        "origin_column": "ORIGIN"
    });
    value
}

#[test]
fn a_calendar_binding_needs_a_format_and_readable_timestamps() {
    let mut blank_format = calendar_profile();
    blank_format["calendar"]["format"] = json!(" ");
    assert_profile_refused(&blank_format, "a calendar binding needs a timestamp format");
    let mut anchor = calendar_profile();
    anchor["anchor_columns"] = json!([{"column": " ", "series": "BIRTH"}]);
    assert_profile_refused(
        &anchor,
        "an anchor column binding names its column and its series",
    );

    let header = format!("{HEADER},ORIGIN");
    let csv = |time: &str, origin: &str| format!("{header}\ns1,{time},1,100,,1,0,,0,{origin}\n");
    let value = calendar_profile();
    // Ninety minutes after the origin reading is TIME 1.5 h.
    let document = bound(bind(&value, &csv("2024-01-01 09:30", "2024-01-01 08:00")));
    let dose = document
        .records
        .iter()
        .find(|record| matches!(record.event, EventKind::Dose { .. }))
        .unwrap();
    assert_eq!(dose.time, 1.5);
    assert_failed(
        &bind(&value, &csv("", "2024-01-01 08:00")),
        "data row 0: validation error: TIME is required",
    );
    assert_failed(
        &bind(&value, &csv("2024-01-01 09:30", "yesterday")),
        "the calendar origin: `yesterday` is not a local time in format `%Y-%m-%d %H:%M`",
    );
}

fn stage_series(extra: Value) -> Value {
    let mut binding = json!({
        "column": "STAGE",
        "declaration": {"id": "STAGE", "value": {"type": "marker"},
                        "missingness": {"policy": "forbidden"}},
        "occurrence": {"true_values": ["1"], "false_values": ["0"], "blank_is_false": true}
    });
    for (key, value) in extra.as_object().unwrap() {
        binding[key] = value.clone();
    }
    binding
}

fn with_series(binding: Value) -> Value {
    let mut value = base();
    value["series_columns"] = json!([binding]);
    value
}

#[test]
fn a_marker_series_column_emits_one_occurrence_per_marked_row() {
    let value = with_series(stage_series(json!({})));
    let csv = format!(
        "{HEADER},STAGE\n{DOSE},0\ns1,1,0,,2.0,0,0,,1,1\ns1,2,0,,1.5,0,0,,1,\ns1,3,0,,1.2,0,0,,1,1\n"
    );
    let outcome = bind(&value, &csv);
    let entries: Vec<(usize, String)> = outcome
        .report
        .series_lowering
        .iter()
        .map(|entry| (entry.source_row, entry.reason.clone()))
        .collect();
    assert_eq!(
        entries,
        vec![(1, "occurrence".to_owned()), (3, "occurrence".to_owned())]
    );
    let document = bound(outcome);
    let markers: Vec<f64> = document
        .records
        .iter()
        .filter(|record| matches!(record.event, EventKind::SeriesEvent { .. }))
        .map(|record| record.time)
        .collect();
    assert_eq!(markers, vec![1.0, 3.0]);

    assert_failed(
        &bind(&value, &format!("{HEADER},STAGE\n{DOSE},7\n")),
        "unknown series column 'STAGE' boolean code '7'",
    );
    assert_profile_refused(
        &with_series(stage_series(json!({
            "unit_conversion": {"source_unit": "h", "canonical_unit": "h", "factor": 1.0}
        }))),
        "series column 'STAGE' binds a marker series and requires only an occurrence mapping",
    );
    assert_profile_refused(
        &with_series(stage_series(json!({
            "occurrence": {"true_values": [], "false_values": ["0"]}
        }))),
        "series column 'STAGE' boolean mapping requires true_values and false_values",
    );
}

fn occasion_series(extra: Value) -> Value {
    let mut binding = json!({
        "column": "OCC",
        "declaration": {"id": "OCC", "value": {"type": "categorical", "levels": ["1", "2"]},
                        "missingness": {"policy": "explicit_states", "states": ["unknown"]}}
    });
    for (key, value) in extra.as_object().unwrap() {
        binding[key] = value.clone();
    }
    binding
}

#[test]
fn a_categorical_series_column_reads_declared_levels_and_codes_only() {
    let value = with_series(occasion_series(json!({"missing_codes": {"?": "unknown"}})));
    let csv = |cells: [&str; 4]| {
        format!(
            "{HEADER},OCC\n{DOSE},{}\ns1,1,0,,2.0,0,0,,1,{}\ns1,2,0,,1.5,0,0,,1,{}\ns1,3,0,,1.2,0,0,,1,{}\n",
            cells[0], cells[1], cells[2], cells[3]
        )
    };
    let outcome = bind(&value, &csv(["1", "1", "2", "?"]));
    let entries: Vec<(usize, String, usize)> = outcome
        .report
        .series_lowering
        .iter()
        .map(|entry| (entry.source_row, entry.reason.clone(), entry.unchanged_rows))
        .collect();
    assert_eq!(
        entries,
        vec![
            (0, "initial".to_owned(), 1),
            (2, "change".to_owned(), 0),
            (3, "change".to_owned(), 0),
        ]
    );
    let document = bound(outcome);
    let values: Vec<(Option<SeriesValue>, Option<String>)> = document
        .records
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::SeriesEvent { value, missing, .. } => Some((value.clone(), missing.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        values,
        vec![
            (Some(SeriesValue::Level("1".into())), None),
            (Some(SeriesValue::Level("2".into())), None),
            (None, Some("unknown".into())),
        ]
    );
    assert_failed(
        &bind(&value, &csv(["1", "3", "1", "1"])),
        "series column 'OCC' has undeclared code '3'",
    );
    assert_failed(
        &bind(&value, &csv(["1", "", "1", "1"])),
        "series column 'OCC' cell is blank and no missing code declares its meaning",
    );
    let coded = with_series(occasion_series(
        json!({"level_codes": {"A": "1", "B": "2"}}),
    ));
    assert_failed(
        &bind(&coded, &csv(["A", "C", "B", "B"])),
        "series column 'OCC' has unmapped code 'C'",
    );
    bound(bind(&coded, &csv(["A", "A", "B", "B"])));

    for (extra, expected) in [
        (
            json!({"level_codes": {"A": "3"}}),
            "series column 'OCC' maps code 'A' to undeclared level '3'",
        ),
        (
            json!({"missing_codes": {"?": "lost"}}),
            "series column 'OCC' maps code '?' to undeclared missing state 'lost'",
        ),
        (
            json!({"level_codes": {"?": "1"}, "missing_codes": {"?": "unknown"}}),
            "series column 'OCC' maps code '?' to both a level and a missing state",
        ),
        (
            json!({"unit_conversion": {"source_unit": "h", "canonical_unit": "h", "factor": 1.0}}),
            "binds a categorical series and cannot declare an occurrence mapping or unit conversion",
        ),
    ] {
        assert_profile_refused(&with_series(occasion_series(extra)), expected);
    }
}

fn albumin_series(extra: Value) -> Value {
    let mut binding = json!({
        "column": "ALB",
        "declaration": {"id": "ALB", "value": {"type": "numeric", "unit": "g/L"},
                        "missingness": {"policy": "explicit_states", "states": ["not_drawn"]}},
        "unit_conversion": {"source_unit": "g/dL", "canonical_unit": "g/L", "factor": 10.0},
        "missing_codes": {"ND": "not_drawn"}
    });
    for (key, value) in extra.as_object().unwrap() {
        binding[key] = value.clone();
    }
    binding
}

#[test]
fn a_numeric_series_column_converts_its_cells_and_needs_its_conversion() {
    let value = with_series(albumin_series(json!({})));
    let document = bound(bind(
        &value,
        &format!("{HEADER},ALB\n{DOSE},3.5\ns1,1,0,,2.0,0,0,,1,ND\n"),
    ));
    let values: Vec<(Option<SeriesValue>, Option<String>)> = document
        .records
        .iter()
        .filter_map(|record| match &record.event {
            EventKind::SeriesEvent { value, missing, .. } => Some((value.clone(), missing.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        values,
        vec![
            (Some(SeriesValue::Number(35.0)), None),
            (None, Some("not_drawn".into()))
        ]
    );
    assert_failed(
        &bind(&value, &format!("{HEADER},ALB\n{DOSE},low\n")),
        "malformed series column 'ALB' value 'low'",
    );
    let mut without = albumin_series(json!({}));
    without.as_object_mut().unwrap().remove("unit_conversion");
    assert_profile_refused(
        &with_series(without),
        "series column 'ALB' binds a numeric series and requires a unit conversion",
    );
    assert_profile_refused(
        &with_series(albumin_series(json!({
            "unit_conversion": {"source_unit": "g/dL", "canonical_unit": "g/dL", "factor": 1.0}
        }))),
        "series column 'ALB' conversion canonical unit must equal the declared unit 'g/L'",
    );
    assert_profile_refused(
        &with_series(albumin_series(json!({"level_codes": {"H": "high"}}))),
        "binds a numeric series and cannot declare an occurrence mapping or level codes",
    );
    assert_profile_refused(
        &with_series(albumin_series(json!({"missing_codes": {"ND": "spilled"}}))),
        "series column 'ALB' maps code 'ND' to undeclared missing state 'spilled'",
    );
}

#[test]
fn a_dose_tag_column_reads_declared_levels_on_dose_rows() {
    let tagged = |extra: Value| {
        let mut binding = json!({
            "column": "FORM",
            "declaration": {"id": "formulation", "levels": ["tablet", "solution"],
                            "missingness": {"policy": "forbidden"}},
            "level_codes": {"T": "tablet", "S": "solution"}
        });
        for (key, value) in extra.as_object().unwrap() {
            binding[key] = value.clone();
        }
        let mut value = base();
        value["dose_tag_columns"] = json!([binding]);
        value
    };
    let value = tagged(json!({}));
    let document = bound(bind(
        &value,
        &format!("{HEADER},FORM\ns1,0,1,100,,1,0,,0,S\ns1,1,0,,2.0,0,0,,1,\n"),
    ));
    let EventKind::Dose { tags, .. } = &document.records[0].event else {
        panic!("a dose: {:?}", document.records[0]);
    };
    assert_eq!(
        serde_json::to_value(tags).unwrap(),
        json!({"formulation": "solution"})
    );
    assert_failed(
        &bind(&value, &format!("{HEADER},FORM\ns1,0,1,100,,1,0,,0,X\n")),
        "dose tag column 'FORM' has unmapped code 'X'",
    );
    assert_profile_refused(
        &tagged(json!({"level_codes": {"C": "capsule"}})),
        "dose tag column 'FORM' maps code 'C' to undeclared level 'capsule'",
    );

    // A declared missing state beside the levels, and never one of them.
    let missing = |state: &str| {
        tagged(json!({
            "declaration": {"id": "formulation", "levels": ["tablet", "solution"],
                            "missingness": {"policy": "explicit_states", "states": [state]}},
            "missing_codes": {"U": state}
        }))
    };
    let document = bound(bind(
        &missing("not_recorded"),
        &format!("{HEADER},FORM\ns1,0,1,100,,1,0,,0,U\n"),
    ));
    let EventKind::Dose { tags, .. } = &document.records[0].event else {
        panic!("a dose: {:?}", document.records[0]);
    };
    assert_eq!(
        serde_json::to_value(tags).unwrap(),
        json!({"formulation": {"missing": "not_recorded"}})
    );
    assert_failed(
        &bind(&missing("tablet"), &format!("{HEADER},FORM\n{DOSE},U\n")),
        "collides with a declared level",
    );
}

fn with_covariate(binding: Value) -> Value {
    let mut value = base();
    value["columns"].as_object_mut().unwrap().remove("order");
    value["covariate_columns"] = json!([binding]);
    value
}

fn weight_covariate(extra: Value) -> Value {
    let mut binding = json!({
        "column": "WT",
        "declaration": {"id": "wt", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
                        "missingness": {"policy": "explicit_states", "states": ["not_weighed"]}},
        "unit_conversion": {"source_unit": "kg", "canonical_unit": "kg", "factor": 1.0}
    });
    for (key, value) in extra.as_object().unwrap() {
        binding[key] = value.clone();
    }
    binding
}

const COVARIATE_HEADER: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,WT";

#[test]
fn a_covariate_column_is_checked_against_its_declaration() {
    let mut without = weight_covariate(json!({}));
    without.as_object_mut().unwrap().remove("unit_conversion");
    assert_profile_refused(
        &with_covariate(without),
        "covariate column 'WT' binds a numeric covariate and requires a unit conversion",
    );
    assert_profile_refused(
        &with_covariate(weight_covariate(json!({
            "unit_conversion": {"source_unit": "g", "canonical_unit": "g", "factor": 1.0}
        }))),
        "covariate column 'WT' conversion canonical unit must equal the declared unit 'kg'",
    );
    assert_profile_refused(
        &with_covariate(weight_covariate(json!({"level_codes": {"H": "heavy"}}))),
        "covariate column 'WT' binds a numeric covariate and cannot declare level codes",
    );
    assert_profile_refused(
        &with_covariate(weight_covariate(json!({"missing_codes": {"NW": "lost"}}))),
        "covariate column 'WT' maps code 'NW' to undeclared missing state 'lost'",
    );

    let value = with_covariate(weight_covariate(
        json!({"missing_codes": {"NW": "not_weighed"}}),
    ));
    let covariate = |document: &mantra_data::CanonicalEventDocument| {
        document
            .records
            .iter()
            .find_map(|record| match &record.event {
                EventKind::CovariateValue { value, missing, .. } => {
                    Some((value.clone(), missing.clone()))
                }
                _ => None,
            })
            .unwrap()
    };
    let document = bound(bind(
        &value,
        &format!("{COVARIATE_HEADER}\ns1,0,1,100,,1,0,,NW\n"),
    ));
    assert_eq!(covariate(&document), (None, Some("not_weighed".into())));
    // A value outside the declared bounds is refused after the rows are read, naming its row.
    assert_failed(
        &bind(
            &value,
            &format!("{COVARIATE_HEADER}\ns1,0,1,100,,1,0,,500\n"),
        ),
        "data row 0: ",
    );

    let category = |extra: Value| {
        let mut binding = json!({
            "column": "WT",
            "declaration": {"id": "sex", "value": {"type": "categorical", "levels": ["female", "male"]},
                            "missingness": {"policy": "forbidden"}},
            "level_codes": {"F": "female", "M": "male"}
        });
        for (key, value) in extra.as_object().unwrap() {
            binding[key] = value.clone();
        }
        with_covariate(binding)
    };
    let document = bound(bind(
        &category(json!({})),
        &format!("{COVARIATE_HEADER}\ns1,0,1,100,,1,0,,M\n"),
    ));
    assert_eq!(
        covariate(&document),
        (Some(SeriesValue::Level("male".into())), None)
    );
    assert_profile_refused(
        &category(json!({
            "unit_conversion": {"source_unit": "kg", "canonical_unit": "kg", "factor": 1.0}
        })),
        "covariate column 'WT' binds a categorical covariate and cannot declare a unit conversion",
    );
    assert_profile_refused(
        &category(json!({"level_codes": {"X": "other"}})),
        "covariate column 'WT' maps code 'X' to undeclared level 'other'",
    );
}

#[test]
fn a_measurement_column_converts_to_its_declared_unit() {
    let measurement = |conversion: Value| {
        let mut value = base();
        value["columns"].as_object_mut().unwrap().remove("order");
        value["measurement_columns"] = json!([{
            "column": "WT",
            "declaration": {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.0},
                            "missingness": {"policy": "forbidden"}},
            "unit_conversion": conversion
        }]);
        value
    };
    assert_profile_refused(
        &measurement(json!({"source_unit": "g", "canonical_unit": "g", "factor": 1.0})),
        "measurement column 'WT' conversion canonical unit must equal the declared unit 'kg'",
    );
    let document = bound(bind(
        &measurement(json!({"source_unit": "g", "canonical_unit": "kg", "factor": 0.001})),
        &format!("{COVARIATE_HEADER}\ns1,0,1,100,,1,0,,\ns1,1,0,,2.0,0,0,,2500\n"),
    ));
    assert!(document.records.iter().any(|record| matches!(
        record.event,
        EventKind::CovariateMeasurement { value: Some(value), .. } if value == 2.5
    )));
}

#[test]
fn a_profile_or_definitions_that_cannot_be_read_fail_before_any_row() {
    // A profile built in memory with a NaN factor is refused before any row is read.
    let mut nan = profile(&base());
    nan.units.amount.factor = f64::NAN;
    let outcome = bind_csv(&nan, format!("{HEADER}\n{DOSE}\n").as_bytes());
    assert_eq!(outcome.report.status, BindingReportStatus::Failed);
    assert!(outcome.document.is_none());
    assert_eq!(outcome.report.source_record_count, 0);
    assert_eq!(
        outcome.report.diagnostics[0].message,
        "validation error: amount conversion factor must be positive and finite"
    );

    let definitions = serde_json::from_value(json!({
        "schema_version": "mantra.unit-definitions/v0",
        "substances": []
    }))
    .unwrap();
    let outcome = bind_csv_with_definitions(
        &profile(&base()),
        format!("{HEADER}\n{DOSE}\n").as_bytes(),
        Some(&definitions),
    );
    assert_eq!(outcome.report.status, BindingReportStatus::Failed);
    assert!(!outcome.report.profile_hash.is_empty());
    assert!(outcome.report.diagnostics[0]
        .message
        .contains("mantra.unit-definitions/v0"));
}

#[test]
fn a_source_the_binding_cannot_take_whole_is_refused_before_or_after_its_rows() {
    let profile = base();
    assert_failed(
        &bind(&profile, &format!("{HEADER},ADDL\n{DOSE},0\n")),
        "unsupported G0 source semantic column 'ADDL'",
    );
    assert_failed(
        &bind(&profile, &format!("{HEADER}\n{DOSE}\ns1,1,0\n")),
        "malformed CSV at data row 1",
    );
    // Every row reads, but a dose and an observation at one time with no order are ambiguous.
    assert_failed(
        &bind(
            &profile,
            &format!("{HEADER}\ns1,0,1,100,,1,0,,\ns1,0,0,,2.0,0,0,,\n"),
        ),
        "subject s1 has ambiguous action/observation ordering at time 0",
    );
}

#[test]
fn an_endpoint_column_names_each_observation_rows_endpoint() {
    let mut value = base();
    value["columns"]["endpoint"] = json!("CMT");
    value["endpoint_mappings"] = json!({"1": "CP"});
    let csv = |code: &str| format!("{HEADER},CMT\n{DOSE},\ns1,1,0,,2.0,0,0,,1,{code}\n");
    let document = bound(bind(&value, &csv("1")));
    assert_eq!(document.records[0].endpoint, None);
    assert_eq!(
        document.records[1].endpoint.as_ref().map(|e| e.0.as_str()),
        Some("CP")
    );
    assert_failed(
        &bind(&value, &csv("")),
        "data row 1: validation error: observation row has an empty endpoint code",
    );
    assert_failed(&bind(&value, &csv("9")), "unsupported endpoint code '9'");
}

#[test]
fn an_observation_row_is_excluded_censored_or_missing_by_its_own_columns() {
    let mut value = base();
    value["columns"]["exclusion_reason"] = json!("EXCL");
    value["columns"]["cens_direction"] = json!("DIR");
    value["columns"]["uloq"] = json!("ULOQ");
    value["cens_direction_mapping"] = json!({"L": "left", "R": "right", "I": "interval"});
    let header = format!("{HEADER},EXCL,DIR,ULOQ");
    let csv = |rows: &[&str]| {
        let mut text = format!("{header}\ns1,0,1,100,,1,0,,0,,,\n");
        for row in rows {
            text.push_str(row);
            text.push('\n');
        }
        text
    };
    let document = bound(bind(
        &value,
        &csv(&[
            "s1,1,0,,2.0,0,0,,1,hemolysed,,",
            "s1,2,0,,,0,1,0.1,1,,L,",
            "s1,3,0,,,0,1,,1,,R,50",
            "s1,4,0,,,0,1,0.1,1,,I,0.5",
            "s1,5,0,,,1,0,,1,,,",
        ]),
    ));
    let events: Vec<&EventKind> = document.records.iter().map(|r| &r.event).collect();
    assert_eq!(
        events[1..],
        [
            &EventKind::ExcludedObservation {
                value: Some(2.0),
                reason: "hemolysed".into()
            },
            &EventKind::left_censored(0.1),
            &EventKind::right_censored(50.0),
            &EventKind::interval_censored(0.1, 0.5),
            &EventKind::MissingObservation,
        ]
    );
    assert_failed(
        &bind(&value, &csv(&["s1,1,0,,,1,1,0.1,1,,L,"])),
        "contradictory MDV/CENS/exclusion states",
    );
    assert_failed(
        &bind(&value, &csv(&["s1,1,0,,,0,1,0.1,1,,Q,"])),
        "unknown censoring-direction code 'Q'",
    );
    assert_failed(
        &bind(&value, &csv(&["s1,1,0,,,0,1,0.1,1,,R,"])),
        "ULOQ is required",
    );
}

/// A bound dose: route, amount, rate and duration.
type BoundDose = (DoseAdministration, Option<f64>, Option<f64>, Option<f64>);

#[test]
fn each_dose_route_writes_its_own_unified_dose() {
    let mut value = base();
    value["columns"]["rate"] = json!("RATE");
    value["columns"]["dur"] = json!("DUR");
    value["columns"]["route"] = json!("ROUTE");
    value["route_mappings"] = json!({"B": "bolus", "PO": "extravascular", "IVI": "infusion", "ZO": "extravascular_infusion"});
    let header = format!("{HEADER},RATE,DUR,ROUTE");
    let outcome = bind(
        &value,
        &format!(
            "{header}\ns1,0,1,100,,1,0,,0,,,B\ns1,1,1,50,,1,0,,0,,5,ZO\ns1,2,1,80,,1,0,,0,,,IVI\ns1,3,1,60,,1,0,,0,20,3,IVI\n"
        ),
    );
    let derivations: Vec<Vec<String>> = outcome
        .report
        .lineage
        .iter()
        .map(|lineage| lineage.derivations.clone())
        .collect();
    assert_eq!(
        derivations,
        vec![
            vec![],
            vec!["derived RATE = AMT / DUR".to_owned()],
            vec!["missing dose fields are resolved by the scientific model".to_owned()],
            vec!["validated AMT = RATE * DUR".to_owned()],
        ]
    );
    let document = bound(outcome);
    let doses: Vec<BoundDose> = document
        .records
        .iter()
        .map(|record| match &record.event {
            EventKind::Dose {
                administration,
                amount,
                rate,
                duration,
                ..
            } => (*administration, *amount, *rate, *duration),
            other => panic!("a dose: {other:?}"),
        })
        .collect();
    assert_eq!(
        doses,
        vec![
            (DoseAdministration::Iv, Some(100.0), None, None),
            (
                DoseAdministration::Extravascular,
                Some(50.0),
                Some(10.0),
                Some(5.0)
            ),
            (DoseAdministration::Iv, Some(80.0), None, None),
            (DoseAdministration::Iv, Some(60.0), Some(20.0), Some(3.0)),
        ]
    );
}

#[test]
fn a_conversion_that_overflows_is_refused_by_its_quantity() {
    let mut value = base();
    value["columns"]["rate"] = json!("RATE");
    value["columns"]["dur"] = json!("DUR");
    value["columns"]["route"] = json!("ROUTE");
    value["route_mappings"] = json!({"IVI": "infusion"});
    value["units"]["amount"] =
        json!({"source_unit": "g", "canonical_unit": "mg", "factor": 1000.0});
    value["units"]["rate"] =
        json!({"source_unit": "g/h", "canonical_unit": "mg/h", "factor": 1000.0});
    value["units"]["concentration"] =
        json!({"source_unit": "g/L", "canonical_unit": "mg/L", "factor": 1000.0});
    value["units"]["time"] = json!({"source_unit": "d", "canonical_unit": "h", "factor": 24.0});
    let header = format!("{HEADER},RATE,DUR,ROUTE");
    for (row, expected) in [
        (
            "s1,0,1,1e306,,1,0,,0,,,",
            "AMT unit conversion produced a nonfinite value",
        ),
        (
            "s1,0,1,,,1,0,,0,1e306,2,IVI",
            "RATE unit conversion produced a nonfinite value",
        ),
        (
            "s1,0,1,,,1,0,,0,2,1e307,IVI",
            "DUR unit conversion produced a nonfinite value",
        ),
        (
            "s1,0,0,,1e306,0,0,,0,,,",
            "DV unit conversion produced a nonfinite value",
        ),
    ] {
        let mut profile = value.clone();
        profile["default_route"] = json!("extravascular");
        assert_failed(&bind(&profile, &format!("{header}\n{row}\n")), expected);
    }
    // In range, each value is converted: 2 g/h for 1.5 d is 2000 mg/h for 36 h.
    let document = bound(bind(
        &value,
        &format!("{header}\ns1,0,1,,,1,0,,0,2,1.5,IVI\n"),
    ));
    assert!(matches!(
        document.records[0].event,
        EventKind::Dose { amount: Some(amount), rate: Some(2000.0), duration: Some(36.0), .. }
            if amount == 72000.0
    ));
}

#[test]
fn a_nominal_time_and_an_anchor_are_read_like_time() {
    let mut value = base();
    value["columns"]["nominal_time"] = json!("NOM");
    value["anchor_columns"] = json!([{"column": "BIRTH", "series": "BIRTH"}]);
    let header = format!("{HEADER},NOM,BIRTH");
    let document = bound(bind(
        &value,
        &format!("{header}\ns1,0,1,100,,1,0,,0,0,0.5\ns1,1.1,0,,2.0,0,0,,1,1,0.5\n"),
    ));
    let observation = document
        .records
        .iter()
        .find(|record| matches!(record.event, EventKind::Observation { .. }))
        .unwrap();
    assert_eq!(
        (observation.time, observation.nominal_time),
        (1.1, Some(1.0))
    );
    let markers: Vec<f64> = document
        .records
        .iter()
        .filter(|record| matches!(&record.event, EventKind::SeriesEvent { series, .. } if series == "BIRTH"))
        .map(|record| record.time)
        .collect();
    assert_eq!(markers, vec![0.5]);
    assert_failed(
        &bind(&value, &format!("{header}\ns1,0,1,100,,1,0,,0,soon,0.5\n")),
        "malformed NOMINAL_TIME value 'soon'",
    );
    assert_failed(
        &bind(&value, &format!("{header}\ns1,0,1,100,,1,0,,0,0,once\n")),
        "malformed BIRTH value 'once'",
    );
}

fn weight_measurement(extra: Value) -> Value {
    let mut binding = json!({
        "column": "WT",
        "declaration": {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.0},
                        "missingness": {"policy": "explicit_states", "states": ["not_weighed"]}},
        "unit_conversion": {"source_unit": "g", "canonical_unit": "kg", "factor": 0.001}
    });
    for (key, value) in extra.as_object().unwrap() {
        binding[key] = value.clone();
    }
    let mut value = base();
    value["columns"].as_object_mut().unwrap().remove("order");
    value["measurement_columns"] = json!([binding]);
    value
}

#[test]
fn a_measurement_column_is_refused_for_codes_or_schedules_it_cannot_read() {
    for (extra, expected) in [
        (
            json!({"unit_conversion": {"source_unit": "g", "canonical_unit": "kg", "factor": 1.0}}),
            "measurement column 'WT' conversion `g` -> `kg` declares factor 1 but the units imply 0.001",
        ),
        (
            json!({"missing_codes": {"": "not_weighed"}}),
            "measurement column 'WT' declares the blank cell a missing state but no schedule",
        ),
        (
            json!({"scheduled": {"column": "WEIGHED",
                                 "mapping": {"true_values": ["1"], "false_values": ["1"]}}}),
            "measurement schedule boolean mapping has overlapping true and false codes",
        ),
        (
            json!({"missing_codes": {"NW": "scale_broken"}}),
            "measurement column 'WT' maps code 'NW' to undeclared missing state 'scale_broken'",
        ),
    ] {
        assert_profile_refused(&weight_measurement(extra), expected);
    }
    let scheduled = weight_measurement(json!({
        "scheduled": {"column": "WEIGHED",
                      "mapping": {"true_values": ["1"], "false_values": ["0"]}},
        "missing_codes": {"NW": "not_weighed"}
    }));
    let header = format!("{COVARIATE_HEADER},WEIGHED");
    let document = bound(bind(
        &scheduled,
        &format!("{header}\ns1,0,1,100,,1,0,,,0\ns1,1,0,,2.0,0,0,,NW,1\n"),
    ));
    assert!(document.records.iter().any(|record| matches!(
        &record.event,
        EventKind::CovariateMeasurement { value: None, missing: Some(state), .. } if state == "not_weighed"
    )));
    assert_failed(
        &bind(&scheduled, &format!("{header}\ns1,0,1,100,,1,0,,,7\n")),
        "unknown measurement schedule boolean code '7'",
    );
}

#[test]
fn a_covariate_column_collapses_equal_rows_and_reads_its_codes() {
    let value = with_covariate(weight_covariate(
        json!({"missing_codes": {"NW": "not_weighed"}}),
    ));
    let rows = |first: &str, second: &str| {
        format!("{COVARIATE_HEADER}\ns1,0,1,100,,1,0,,{first}\ns1,1,0,,2.0,0,0,,{second}\n")
    };
    let outcome = bind(&value, &rows("70", "70"));
    assert_eq!(outcome.report.covariate_lowering[0].unchanged_rows, 1);
    bound(outcome);
    assert_failed(
        &bind(&value, &rows("70", "NW")),
        "subject s1 has differing values for covariate 'wt' bound as time-invariant (column 'WT')",
    );
    assert_failed(
        &bind(&value, &rows("heavy", "70")),
        "malformed covariate column 'WT' value 'heavy'",
    );

    let mut sex = json!({
        "column": "WT",
        "declaration": {"id": "sex", "value": {"type": "categorical", "levels": ["female", "male"]},
                        "missingness": {"policy": "explicit_states", "states": ["unrecorded"]}},
        "level_codes": {"F": "female", "M": "male"},
        "missing_codes": {"U": "unrecorded"}
    });
    let document = bound(bind(&with_covariate(sex.clone()), &rows("U", "U")));
    assert!(document.records.iter().any(|record| matches!(
        &record.event,
        EventKind::CovariateValue { value: None, missing: Some(state), .. } if state == "unrecorded"
    )));
    sex["level_codes"] = json!({"F": "female", "M": "male", "U": "female"});
    assert_profile_refused(
        &with_covariate(sex),
        "covariate column 'WT' maps code 'U' to both a level and a missing state",
    );
}

#[test]
fn a_numeric_series_conversion_is_checked_and_series_ids_are_unique() {
    assert_profile_refused(
        &with_series(albumin_series(json!({
            "unit_conversion": {"source_unit": "g/dL", "canonical_unit": "g/L", "factor": 0.0}
        }))),
        "series column 'ALB' conversion factor must be positive and finite",
    );
    let mut twice = base();
    let mut again = albumin_series(json!({}));
    again["column"] = json!("ALB2");
    twice["series_columns"] = json!([albumin_series(json!({})), again]);
    assert_profile_refused(&twice, "series id 'ALB' must be nonempty and unique");
}

#[test]
fn a_profile_and_its_unit_definitions_name_each_other_by_digest() {
    let definitions: mantra_types::unit_definitions::UnitDefinitions = serde_json::from_str(
        include_str!("../../../fixtures/opioids.unit-definitions.json"),
    )
    .unwrap();
    let csv = format!("{HEADER}\n{DOSE}\n");
    let with_reference = |digest: &str| {
        let mut value = base();
        value["unit_definitions"] = json!({"digest": digest});
        profile(&value)
    };
    // Supplied but not named: the refusal names the digest the profile should carry.
    let outcome = bind_csv_with_definitions(&profile(&base()), csv.as_bytes(), Some(&definitions));
    assert_failed(&outcome, "were supplied but the profile names none");
    let message = &outcome.report.diagnostics[0].message;
    let digest = message
        .split_whitespace()
        .nth(4)
        .expect("the digest follows `unit definitions`")
        .to_owned();
    assert!(message.contains(&format!("unit definitions {digest} were supplied")));

    let named = with_reference(&digest);
    let outcome = bind_csv(&named, csv.as_bytes());
    assert_failed(
        &outcome,
        &format!("the profile checks its conversions against unit definitions {digest}, which were not supplied"),
    );
    let wrong = with_reference("sha256:0000");
    assert_failed(
        &bind_csv_with_definitions(&wrong, csv.as_bytes(), Some(&definitions)),
        &format!(
            "the profile names unit definitions sha256:0000 but the supplied document is {digest}"
        ),
    );
    let outcome = bind_csv_with_definitions(&named, csv.as_bytes(), Some(&definitions));
    assert_eq!(
        outcome.report.unit_definitions.as_deref(),
        Some(digest.as_str())
    );
    let document = bound(outcome);
    assert_eq!(document.unit_definitions, Some(definitions.clone()));

    // The earlier binding schema predates unit definitions.
    let mut earlier = base();
    earlier["schema_version"] = json!("mantra.data-binding/v1alpha1");
    earlier["unit_definitions"] = json!({"digest": digest});
    let message = profile(&earlier)
        .validate_with(
            &mantra_types::unit_definitions::ResolvedUnitDefinitions::from_optional(Some(
                &definitions,
            ))
            .unwrap(),
        )
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("require mantra.data-binding/v1alpha2"),
        "{message}"
    );
}

#[test]
fn every_one_of_the_four_unit_conversions_is_checked() {
    for quantity in ["time", "amount", "concentration", "rate"] {
        let mut value = base();
        value["units"][quantity]["factor"] = json!(0.0);
        assert_profile_refused(
            &value,
            &format!("{quantity} conversion factor must be positive and finite"),
        );
        let mut value = base();
        value["units"][quantity]["source_unit"] = json!("not_a_unit");
        assert_profile_refused(&value, &format!("{quantity} conversion source unit: "));
    }
    let mut value = base();
    value["units"]["amount"] = json!({"source_unit": "mg", "canonical_unit": "h", "factor": 1.0});
    assert_profile_refused(&value, "amount conversion `mg` -> `h`: ");
}

#[test]
fn a_unit_code_no_row_unit_declares_is_refused_and_a_declared_one_converts() {
    let mut value = base();
    value["columns"]["observation_unit"] = json!("DVU");
    value["observation_units"] =
        json!({"ug/L": {"source_unit": "ug/L", "canonical_unit": "mg/L", "factor": 0.001}});
    let csv = |code: &str| format!("{HEADER},DVU\n{DOSE},\ns1,1,0,,250,0,0,,1,{code}\n");
    let document = bound(bind(&value, &csv("ug/L")));
    assert!(matches!(
        document.records[1].event,
        EventKind::Observation { value, .. } if value == 0.25
    ));
    assert_failed(
        &bind(&value, &csv("ng/dL")),
        "unsupported observation unit code 'ng/dL'",
    );
}

/// The state start is read in TIME's source unit, after every row: a time that does not convert
/// fails the binding, and a subject's earliest record of any class is the one a rule reads.
#[test]
fn a_state_start_rule_reads_the_earliest_record_and_converts_a_fixed_time() {
    let mut value = base();
    value["timeline"] = json!({"origin": {"name": "first_dose"}});
    value["state_start"] = json!({"rule": "earliest_record"});
    let csv = format!("{HEADER}\n{DOSE}\ns1,-2,0,,1.0,0,0,,1\n");
    let starts: Vec<f64> = bound(bind(&value, &csv))
        .records
        .iter()
        .filter(|record| matches!(record.event, EventKind::StateStart { .. }))
        .map(|record| record.time)
        .collect();
    assert_eq!(starts, [-2.0]);
    value["units"]["time"] = json!({"source_unit": "d", "canonical_unit": "h", "factor": 24.0});
    value["units"]["rate"] =
        json!({"source_unit": "mg/h", "canonical_unit": "mg/h", "factor": 1.0});
    value["state_start"] = json!({"rule": "fixed", "time": -1e308});
    assert_failed(&bind(&value, &csv), "state-start time");
    // A profile built in memory can hold a time that is no number.
    let mut endless = profile(&value);
    endless.state_start = Some(mantra_data::StateStartRule::Fixed {
        time: f64::INFINITY,
    });
    assert!(endless
        .validate()
        .unwrap_err()
        .to_string()
        .contains("a fixed state-start time must be finite"));
}

#[test]
fn a_measured_covariate_or_record_value_column_must_be_numeric() {
    let levels = json!({"id": "GRADE",
                        "value": {"type": "categorical", "levels": ["low", "high"]},
                        "missingness": {"policy": "forbidden"}});
    let unit = json!({"source_unit": "kg", "canonical_unit": "kg", "factor": 1.0});
    for role in ["measurement_columns", "record_value_columns"] {
        let mut value = base();
        value[role] = json!([{"column": "GRADE", "declaration": levels, "unit_conversion": unit}]);
        assert_profile_refused(&value, "must be numeric");
    }
}
