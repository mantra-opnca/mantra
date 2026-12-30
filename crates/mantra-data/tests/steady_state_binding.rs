//! Dosing codes of other tools' datasets (issue #495, decisions 6 to 15 of
//! `docs/reset-steady-state-conventions.md`): `SS` with `II`, `RATE = -1` and `-2`, a declared
//! missing token, `EVID = 2` and the named set `nonmem-codes/v1`. The expected records are written
//! out by hand. A binder that dropped the steady state, ordered it after its own dose, applied a
//! set it was not told to use or kept a cancelled repeat fails here.

use mantra_data::dataset_codes::{ModelInfusion, ModelInfusionQuantity, NONMEM_CODES_V1};
use mantra_data::{bind_csv, BindingRowClass, DataBindingOutcome, DataBindingProfile, EventKind};
use mantra_types::steady_state::{SteadyStateHistory, SteadyStateMode};
use serde_json::{json, Value};

const HEADER: &str = "ID,TIME,EVID,AMT,DV,MDV,CENS,LLOQ,ORDER,RATE,ADDL,II,SS,ROUTE";

fn profile() -> Value {
    let mut profile: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.binding.json"
    ))
    .unwrap();
    for (key, column) in [
        ("rate", "RATE"),
        ("addl", "ADDL"),
        ("ii", "II"),
        ("ss", "SS"),
        ("route", "ROUTE"),
    ] {
        profile["columns"][key] = json!(column);
    }
    profile["route_mappings"] = json!({"IV": "bolus", "PO": "extravascular", "INF": "infusion"});
    profile["event_codes"]["2"] = json!("other");
    profile["event_codes"]["3"] = json!("reset");
    profile["event_codes"]["4"] = json!("reset_then_dose");
    profile["resets"] = json!({"to": "zero"});
    profile["steady_state"] =
        json!({"codes": {"0": "none", "1": "replace", "2": "add", "3": "replace_from_current"}});
    // Hours in the source, days in the events: II is converted with TIME.
    profile["units"]["time"] =
        json!({"source_unit": "h", "canonical_unit": "d", "factor": 1.0 / 24.0});
    profile["units"]["rate"] =
        json!({"source_unit": "mg/h", "canonical_unit": "mg/d", "factor": 24.0});
    profile
}

fn parsed(profile: &Value) -> DataBindingProfile {
    serde_json::from_value(profile.clone()).unwrap()
}

fn bind(profile: &Value, rows: &str) -> DataBindingOutcome {
    bind_csv(&parsed(profile), format!("{HEADER}\n{rows}").as_bytes())
}

/// Each record as `(what, time, order, source row)`, a steady state with its mode, amount, rate
/// and interval.
fn shape(outcome: &DataBindingOutcome) -> Vec<(String, f64, Option<i32>, usize)> {
    let document = outcome
        .document
        .as_ref()
        .unwrap_or_else(|| panic!("{:?}", outcome.report.diagnostics));
    document
        .records
        .iter()
        .map(|record| {
            let what = match &record.event {
                EventKind::Reset {
                    steady_state: Some(regimen),
                    ..
                } => format!(
                    "{} {:?}@{:?} every {:?}",
                    match regimen.mode {
                        SteadyStateMode::Replace => "replace",
                        SteadyStateMode::Add => "add",
                    },
                    regimen.amount,
                    regimen.rate,
                    regimen.interval
                ),
                EventKind::Reset { .. } => "reset".into(),
                EventKind::Dose { amount, rate, .. } => format!("dose {amount:?}@{rate:?}"),
                EventKind::Observation { value } => format!("observed {value}"),
                other => format!("{other:?}"),
            };
            (what, record.time, record.order, record.source_row)
        })
        .collect()
}

#[track_caller]
fn refused(profile: &Value, rows: &str, expected: &[&str]) -> String {
    let outcome = bind(profile, rows);
    assert!(outcome.document.is_none(), "expected a refusal of {rows}");
    let message = outcome.report.diagnostics[0].message.clone();
    for part in expected {
        assert!(message.contains(part), "`{message}` lacks `{part}`");
    }
    message
}

fn notes(outcome: &DataBindingOutcome, row: usize) -> String {
    outcome.report.lineage[row].derivations.join(" | ")
}

fn at(
    what: &str,
    time: f64,
    order: impl Into<Option<i32>>,
    row: usize,
) -> (String, f64, Option<i32>, usize) {
    (what.into(), time, order.into(), row)
}

#[test]
fn a_steady_state_row_is_its_reset_and_then_its_own_dose() {
    let outcome = bind(
        &profile(),
        "s1,0,1,100,,1,0,,5,,,12,1,IV\n\
         s1,24,1,50,,1,0,,5,,,12,2,PO\n\
         s1,48,1,60,,1,0,,5,30,,12,3,INF\n\
         s1,72,1,100,,1,0,,5,,,12,0,IV\n",
    );
    assert_eq!(
        shape(&outcome),
        vec![
            at("replace Some(100.0)@None every Some(0.5)", 0.0, 4, 0),
            at("dose Some(100.0)@None", 0.0, 5, 0),
            at("add Some(50.0)@None every Some(0.5)", 1.0, 4, 1),
            at("dose Some(50.0)@None", 1.0, 5, 1),
            at("replace Some(60.0)@Some(720.0) every Some(0.5)", 2.0, 4, 2),
            at("dose Some(60.0)@Some(720.0)", 2.0, 5, 2),
            at("dose Some(100.0)@None", 3.0, 5, 3),
        ]
    );
    assert!(notes(&outcome, 0).contains("SS 1 at II 0.5: a steady-state reset (mode replace)"));
    assert!(
        notes(&outcome, 2).contains("solver started from the state in force"),
        "{}",
        notes(&outcome, 2)
    );
    assert_eq!(outcome.report.lineage[0].canonical_indices, vec![0, 1]);
    // The declared hold travels with every regimen, and is absent unless declared.
    let history =
        |outcome: &DataBindingOutcome| match &outcome.document.as_ref().unwrap().records[0].event {
            EventKind::Reset {
                steady_state: Some(regimen),
                ..
            } => regimen.history,
            other => panic!("{other:?}"),
        };
    assert_eq!(history(&outcome), None);
    let mut held = profile();
    held["steady_state"]["history"] = json!("held_at_record");
    let held = bind(&held, "s1,0,1,100,,1,0,,5,,,12,1,IV\n");
    assert_eq!(history(&held), Some(SteadyStateHistory::HeldAtRecord));
}

#[test]
fn a_constant_infusion_is_its_steady_state_alone_and_a_reset_then_dose_row_three_records() {
    let outcome = bind(
        &profile(),
        "s1,0,1,0,,1,0,,5,25,,0,1,INF\n\
         s1,24,4,100,,1,0,,5,,,12,2,IV\n",
    );
    assert_eq!(
        shape(&outcome),
        vec![
            at("replace None@Some(600.0) every None", 0.0, 5, 0),
            at("reset", 1.0, 5, 1),
            at("add Some(100.0)@None every Some(0.5)", 1.0, 6, 1),
            at("dose Some(100.0)@None", 1.0, 7, 1),
        ]
    );
    assert!(notes(&outcome, 0).contains("ends at the row's time"));
}

/// `ADDL` on a steady-state row is ordinary later doses, and a later `replace` cancels what is
/// still pending at it, that of its own time included; `add` cancels nothing.
#[test]
fn additional_doses_follow_a_steady_state_row_and_a_later_replace_cancels_the_rest() {
    let rows = |code: u8| {
        format!(
            "s1,0,1,100,,1,0,,5,,3,12,1,IV\n\
             s1,24,1,70,,1,0,,8,,1,12,{code},IV\n\
             s2,0,1,100,,1,0,,5,,1,12,1,IV\n"
        )
    };
    let outcome = bind(&profile(), &rows(1));
    let doses = |outcome: &DataBindingOutcome| -> Vec<(String, f64)> {
        shape(outcome)
            .into_iter()
            .filter(|(what, ..)| what.starts_with("dose"))
            .map(|(what, time, ..)| (what[10..].trim_end_matches(")@None").to_owned(), time))
            .collect()
    };
    let dose = |amount: &str, time: f64| (amount.to_owned(), time);
    assert_eq!(
        doses(&outcome),
        vec![
            dose("100.0", 0.0),
            dose("100.0", 0.5),
            dose("70.0", 1.0),
            dose("70.0", 1.5),
            dose("100.0", 0.0),
            dose("100.0", 0.5),
        ]
    );
    let note = notes(&outcome, 0);
    assert!(
        note.contains("2 additional doses at or after the steady-state row 1"),
        "{note}"
    );
    // The table that maps a repeat to its row names the kept ones, on rows after the last.
    let expansion: Vec<_> = outcome
        .report
        .dose_expansion
        .iter()
        .map(|entry| (entry.source_row, entry.record_row, entry.addl_index))
        .collect();
    assert_eq!(expansion, vec![(0, 3, 1), (1, 4, 1), (2, 5, 1)]);
    let rows_of: Vec<_> = shape(&outcome).iter().map(|(.., row)| *row).collect();
    assert_eq!(rows_of, vec![0, 0, 3, 1, 1, 4, 2, 2, 5]);

    let added = bind(&profile(), &rows(2));
    let of_first: Vec<_> = doses(&added)
        .into_iter()
        .filter(|(amount, time)| amount == "100.0" && *time >= 1.0)
        .collect();
    assert_eq!(of_first, vec![dose("100.0", 1.0), dose("100.0", 1.5)]);
}

/// Decision 3 reads the state a reset meets: what a steady-state row cancelled is not running at a
/// later `EVID = 3`, and an infusion it implies may be.
#[test]
fn a_later_reset_is_refused_only_for_what_is_still_running() {
    let profile = profile();
    let outcome = bind(
        &profile,
        "s1,0,1,100,,1,0,,5,2,,,,INF\n\
         s1,24,1,70,,1,0,,5,,,12,1,IV\n\
         s1,30,3,,,1,0,,5,,,,,\n",
    );
    assert_eq!(shape(&outcome).last().unwrap().0, "reset");
    refused(
        &profile,
        "s1,0,1,100,,1,0,,5,2,,,,INF\ns1,24,1,70,,1,0,,5,,,12,2,IV\ns1,30,3,,,1,0,,5,,,,,\n",
        &["while the infusion of row 0"],
    );
    // 100 mg at 5 mg/h every 12 h: the dose before the row's own still has 8 h to run.
    refused(
        &profile,
        "s1,0,1,0,,1,0,,5,5,,,1,INF\ns1,24,1,100,,1,0,,5,5,,12,1,INF\ns1,30,3,,,1,0,,5,,,,,\n",
        &["row 2", "infusion"],
    );
}

#[test]
fn a_steady_state_row_that_is_incomplete_or_undeclared_is_refused_by_name() {
    let base = profile();
    for (row, expected) in [
        ("s1,0,1,100,,1,0,,5,,,,1,IV\n", "SS 1 needs a positive II"),
        ("s1,0,1,100,,1,0,,5,,,0,1,IV\n", "SS 1 needs a positive II"),
        (
            "s1,0,1,100,,1,0,,5,,,12,4,IV\n",
            "unsupported steady-state code '4'",
        ),
        (
            "s1,0,0,,3.1,0,0,,5,,,12,1,\n",
            "steady-state code on a row that is not a dose",
        ),
        (
            "s1,0,1,100,,1,0,,,,,12,1,IV\n",
            "needs an order above the reset's",
        ),
        (
            "s1,0,1,0,,1,0,,5,25,2,,1,INF\n",
            "ADDL 2 needs a positive II",
        ),
        ("s1,0,1,0,,1,0,,5,,,12,1,IV\n", "AMT must be positive"),
    ] {
        refused(&base, row, &[expected]);
    }
    // With an order given to the kinds, the row needs none of its own.
    let mut ordered = base.clone();
    ordered["event_priorities"] = json!({"dose": 2, "observation": 0});
    let outcome = bind(&ordered, "s1,0,1,100,,1,0,,,,,12,1,IV\n");
    let orders: Vec<_> = shape(&outcome)
        .iter()
        .map(|(_, _, order, _)| *order)
        .collect();
    assert_eq!(orders, vec![Some(1), Some(2)]);

    for (edit, expected) in [
        (
            (|p: &mut Value| {
                p["columns"].as_object_mut().unwrap().remove("ii");
                p["columns"].as_object_mut().unwrap().remove("addl");
            }) as fn(&mut Value),
            "a steady-state column (`ss`) needs an interdose-interval column",
        ),
        (
            |p| {
                p.as_object_mut().unwrap().remove("steady_state");
            },
            "needs `steady_state.codes` to say what each of its codes means",
        ),
        (
            |p| {
                p["columns"].as_object_mut().unwrap().remove("ss");
            },
            "no steady-state column (`ss`) is bound",
        ),
        (
            |p| p["steady_state"]["codes"] = json!({}),
            "`steady_state.codes` is empty",
        ),
    ] {
        let mut edited = base.clone();
        edit(&mut edited);
        let error = parsed(&edited).validate().unwrap_err().to_string();
        assert!(error.contains(expected), "`{error}` lacks `{expected}`");
    }
}

#[test]
fn a_rate_code_marks_the_dose_and_every_repeat_as_the_models() {
    let mut coded = profile();
    coded["rate_codes"] = json!({"-1": "model_rate", "-2": "model_duration"});
    let outcome = bind(
        &coded,
        "s1,0,1,100,,1,0,,5,-2,1,12,,INF\ns1,48,1,100,,1,0,,5,-1,,,,INF\n",
    );
    let document = outcome.document.as_ref().unwrap();
    let infusion = |source_row, gives| ModelInfusion { source_row, gives };
    assert_eq!(
        document.model_infusions,
        vec![
            infusion(0, ModelInfusionQuantity::Duration),
            infusion(2, ModelInfusionQuantity::Duration),
            infusion(1, ModelInfusionQuantity::Rate),
        ]
    );
    for (what, ..) in shape(&outcome) {
        assert_eq!(what, "dose Some(100.0)@None");
    }
    refused(
        &coded,
        "s1,0,1,100,,1,0,,5,-2,,,,IV\n",
        &["not an infusion route"],
    );
    refused(
        &coded,
        "s1,0,1,,,1,0,,5,-2,,,,INF\n",
        &["the row states AMT and no DUR"],
    );
    // Undeclared, the code is still refused, and the refusal prints what would accept it.
    refused(
        &profile(),
        "s1,0,1,100,,1,0,,5,-2,,,,INF\n",
        &[
            "RATE and DUR cannot be negative",
            "`\"rate_codes\": {\"-2\": \"model_duration\"}`",
        ],
    );
}

#[test]
fn a_missing_token_is_read_only_where_it_is_declared() {
    let rows = "s1,0,1,100,.,1,0,.,5,.,.,.,.,IV\ns1,6,0,.,4.2,0,0,.,.,.,.,.,.,\n";
    let message = refused(&profile(), rows, &["`\"missing_tokens\": [\".\"]`"]);
    assert!(message.contains("data row 0"), "{message}");
    let mut declared = profile();
    declared["missing_tokens"] = json!(["."]);
    let outcome = bind(&declared, rows);
    let blank = "s1,0,1,100,,1,0,,5,,,,,IV\ns1,6,0,,4.2,0,0,,,,,,,\n";
    assert_eq!(shape(&outcome), shape(&bind(&profile(), blank)));
    let read = &outcome.report.missing_tokens_read;
    assert_eq!(read["RATE"], 2);
    assert_eq!(read["DV"], 1);
    assert_eq!(read["ORDER"], 1);
    // It is no missing covariate, whose column declares codes of its own.
    let mut covariate = weighed();
    covariate["missing_tokens"] = json!(["."]);
    refused(
        &covariate,
        "s1,0,1,100,.,1,0,.,5,.,.,.,.,IV\n",
        &["LLOQ", "covariate"],
    );
}

#[test]
fn an_other_row_binds_no_event_and_may_carry_none() {
    let outcome = bind(
        &profile(),
        "s1,0,1,100,,1,0,,5,,,,,IV\ns1,6,2,0,,1,0,,,,,,,\n",
    );
    assert_eq!(shape(&outcome).len(), 1);
    assert!(notes(&outcome, 1).contains("no event of its own"));
    refused(
        &profile(),
        "s1,6,2,50,,1,0,,,,,,,\n",
        &["an `other` row carries AMT"],
    );
}

/// A set is shorthand: the bound records are those of the declarations it stands for, the report
/// shows them, and nothing is read by it unless it is named.
#[test]
fn a_named_set_is_the_declarations_it_stands_for() {
    let mut written = profile();
    written["rate_codes"] = json!({"-1": "model_rate", "-2": "model_duration"});
    written["missing_tokens"] = json!(["."]);
    let mut named = profile();
    let fields = named.as_object_mut().unwrap();
    fields.insert("event_codes".into(), json!({}));
    fields.remove("resets");
    fields.insert("conventions".into(), json!(NONMEM_CODES_V1));
    let rows = "s1,0,1,100,.,1,0,.,5,-2,1,12,.,INF\n\
                s1,20,2,.,.,1,0,.,.,.,.,.,.,.\n\
                s1,24,4,80,.,1,0,.,5,.,.,12,1,IV\n\
                s1,30,0,.,4.2,0,0,.,.,.,.,.,.,.\n";
    // The infusion the model gives has no length the data know, so a reset after it is refused.
    let after = "s1,24,4,80,.,1,0,.,5,.,.,12,1,IV\ns1,30,0,.,4.2,0,0,.,.,.,.,.,.,.\n";
    refused(&named, rows, &["whose rate and duration the model gives"]);
    let (left, right) = (bind(&named, after), bind(&written, after));
    assert_eq!(left.document, right.document);
    assert!(left.document.is_some(), "{:?}", left.report.diagnostics);
    assert_ne!(left.report.profile_hash, right.report.profile_hash);
    let expansion = left.report.conventions.unwrap();
    assert_eq!(expansion.set, NONMEM_CODES_V1);
    assert_eq!(expansion.event_codes["2"], BindingRowClass::Other);
    assert_eq!(expansion.event_codes["4"], BindingRowClass::ResetThenDose);
    assert_eq!(expansion.missing_tokens, vec![".".to_owned()]);
    assert_eq!(expansion.rate_codes["-2"], ModelInfusionQuantity::Duration);
    assert!(right.report.conventions.is_none());

    for (key, value, expected) in [
        ("event_codes", json!({"3": "dose"}), "EVID code '3'"),
        ("resets", json!({"to": "declared_initial"}), "`resets.to`"),
        (
            "rate_codes",
            json!({"-1": "model_duration"}),
            "RATE code '-1'",
        ),
        ("conventions", json!("nonmem"), "unknown convention set"),
    ] {
        let mut edited = named.clone();
        edited[key] = value;
        let error = parsed(&edited).validate().unwrap_err().to_string();
        assert!(error.contains(expected), "`{error}` lacks `{expected}`");
    }
}

/// What a declaration or a row may not say, each refused by its own words.
#[test]
fn a_declaration_or_a_row_that_contradicts_itself_is_refused_by_name() {
    type Edit = fn(&mut Value);
    let edits: [(Edit, &str); 3] = [
        (
            |p| {
                p["columns"].as_object_mut().unwrap().remove("rate");
                p["rate_codes"] = json!({"-1": "model_rate"});
            },
            "`rate_codes` is declared and no RATE column is bound",
        ),
        (
            |p| p["missing_tokens"] = json!([" . "]),
            "a missing token is a cell's text without surrounding spaces",
        ),
        (
            |p| {
                p["schema_version"] = json!("mantra.data-binding/v1alpha1");
                p.as_object_mut().unwrap().remove("resets");
                let codes = p["event_codes"].as_object_mut().unwrap();
                codes.remove("3");
                codes.remove("4");
            },
            "an `other` EVID class require mantra.data-binding/v1alpha2",
        ),
    ];
    for (edit, expected) in edits {
        let mut edited = profile();
        edit(&mut edited);
        let error = parsed(&edited).validate().unwrap_err().to_string();
        assert!(error.contains(expected), "`{error}` lacks `{expected}`");
    }
    for (row, expected) in [
        // A constant infusion has a rate and nothing else.
        (
            "s1,0,1,0,,1,0,,5,25,,,1,PO\n",
            "RATE/DUR require an infusion route",
        ),
        (
            "s1,6,2,0,,1,1,0.5,,,,,,\n",
            "an `other` row cannot be censored",
        ),
    ] {
        refused(&profile(), row, &[expected]);
    }
    let mut lasting = profile();
    lasting["columns"]["dur"] = json!("LLOQ");
    lasting["columns"].as_object_mut().unwrap().remove("lloq");
    refused(
        &lasting,
        "s1,0,1,0,,1,0,2,5,25,,,1,INF\n",
        &["it has no DUR and no ADDL"],
    );
}

/// The profile with a weight read from the LLOQ column.
fn weighed() -> Value {
    let mut weighed = profile();
    weighed["columns"].as_object_mut().unwrap().remove("lloq");
    weighed["covariate_columns"] = json!([{"column": "LLOQ", "declaration": {"id": "WT",
        "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
        "missingness": {"policy": "forbidden"}},
        "unit_conversion": {"source_unit": "kg", "canonical_unit": "kg", "factor": 1.0}}]);
    weighed
}

/// A cell that looks like another tool's missing code is refused with the declaration that would
/// read it, which names the column it is in: a covariate's codes are its own, and a time has none.
#[test]
fn a_refusal_names_the_declaration_that_would_read_the_cell() {
    let message = refused(&weighed(), "s1,0,1,100,,1,0,-99,5,,,,,IV\n", &[]);
    assert!(
        message.contains("LLOQ holds -99") && message.contains("`missing_codes`"),
        "{message}"
    );
    let message = refused(&profile(), "s1,-99,1,100,,1,0,.,5,,,,,IV\n", &[]);
    assert!(
        message.contains("TIME holds -99") && message.contains("left out of the source"),
        "{message}"
    );
}

/// A steady state is of every compartment: an authored reset that also names some, or an
/// assignment, is refused.
#[test]
fn a_steady_state_reset_names_no_compartment_and_no_assignment() {
    for (field, value) in [
        ("compartments", json!(["central"])),
        ("assignment", json!("washout")),
    ] {
        let mut record = json!({"subject": "s1", "time": 0.0, "order": 0, "source_row": 0,
            "kind": "reset", "steady_state": {"administration": "iv", "amount": 100.0,
                "interval": 12.0, "mode": "replace"}});
        let document = |record: &Value| {
            serde_json::to_vec(&json!({"schema_version": "mantra.events/v1alpha5",
                "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
                "records": [record]}))
            .unwrap()
        };
        let compiled = |record: &Value| {
            mantra_data::load_event_document(&document(record))
                .and_then(|loaded| mantra_data::compile_event_document(&loaded.document))
                .map(drop)
                .map_err(|error| error.to_string())
        };
        compiled(&record).unwrap();
        record[field] = value;
        let error = compiled(&record).unwrap_err();
        assert!(
            error.contains("may name neither compartments nor an assignment"),
            "{error}"
        );
    }
}

/// What a reset row cannot say is refused, not dropped with the row's dose.
#[test]
fn a_reset_row_that_says_more_than_a_reset_is_refused_by_name() {
    let base = profile();
    refused(
        &base,
        "s1,0,3,,,1,1,0.5,5,,,,,\n",
        &["a reset row cannot be censored"],
    );
    let last = format!("s1,0,4,100,,1,0,,{},,,,,IV\n", i32::MAX);
    refused(&base, &last, &["leaves no next order for its dose"]);
    let before = format!("s1,0,4,100,,1,0,,{},,,,,IV\n", i32::MAX - 1);
    assert_eq!(
        shape(&bind(&base, &before)),
        vec![
            at("reset", 0.0, i32::MAX - 1, 0),
            at("dose Some(100.0)@None", 0.0, i32::MAX, 0)
        ]
    );
}
