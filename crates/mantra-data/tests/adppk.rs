//! The ADPPK import (issue #428) against events written by hand, its refusals one edit at a time,
//! and the invariances a layout must not break. The fixtures are the synthetic tables of
//! `validation/adppk_binding`.

use mantra_data::adppk::report::{CheckOutcome, Disposition, Origin, Refusal};
use mantra_data::adppk::rules::AdppkNormalization;
use mantra_data::adppk::state::{
    all_facts, all_policies, resolve, FlagPolicy, MissingFlagFact, QuantificationFact,
    ResolvedState,
};
use mantra_data::adppk::{
    import, import_request_bytes, AdppkEventClass, AdppkImportOutcome, AdppkImportRequest,
    AdppkRule, RULES,
};
use mantra_data::{
    bind_csv_profile_bytes, load_event_document, semantic_fingerprint, BindingReportStatus,
    CanonicalEventDocument, DoseAdministration, EventKind, EventRecord,
};
use mantra_types::unit_definitions::UnitDefinitions;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("../../validation/adppk_binding/fixtures/{name}");
    std::fs::read(&path).unwrap_or_else(|error| panic!("{path}: {error}"))
}

/// A source and its request, to be edited.
#[derive(Clone)]
struct Case {
    header: Vec<String>,
    rows: Vec<Vec<String>>,
    request: Value,
}

impl Case {
    fn load(name: &str) -> Self {
        let source = String::from_utf8(fixture(&format!("{name}.adppk.csv"))).unwrap();
        // The fixtures quote nothing.
        let mut lines = source
            .lines()
            .map(|line| line.split(',').map(str::to_owned).collect::<Vec<_>>());
        Self {
            header: lines.next().unwrap(),
            rows: lines.collect(),
            request: serde_json::from_slice(&fixture(&format!("{name}.request.json"))).unwrap(),
        }
    }

    fn place(&self, column: &str) -> usize {
        self.header.iter().position(|name| name == column).unwrap()
    }

    fn cell(mut self, row: usize, column: &str, value: &str) -> Self {
        let place = self.place(column);
        self.rows[row][place] = value.into();
        self
    }

    fn column(mut self, name: &str, value: &str) -> Self {
        self.header.push(name.into());
        for row in &mut self.rows {
            row.push(value.into());
        }
        self
    }

    /// Sets a member of the request; an array takes the value at its end where it has no such item.
    fn ask(mut self, pointer: &str, value: Value) -> Self {
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        match self.request.pointer_mut(parent).unwrap() {
            Value::Array(items) => match key.parse::<usize>().ok().filter(|at| *at < items.len()) {
                Some(at) => items[at] = value,
                None => items.push(value),
            },
            object => object[key] = value,
        }
        self
    }

    /// Takes a column out of the source.
    fn drop(mut self, column: &str) -> Self {
        let place = self.place(column);
        self.header.remove(place);
        for row in &mut self.rows {
            row.remove(place);
        }
        self
    }

    fn unask(mut self, parent: &str, key: &str) -> Self {
        self.request
            .pointer_mut(parent)
            .and_then(Value::as_object_mut)
            .unwrap()
            .remove(key)
            .unwrap();
        self
    }

    fn source(&self) -> Vec<u8> {
        let mut text = self.header.join(",");
        for row in &self.rows {
            text.push('\n');
            text.push_str(&row.join(","));
        }
        text.into_bytes()
    }

    fn import(&self) -> AdppkImportOutcome {
        import_request_bytes(
            &serde_json::to_vec(&self.request).unwrap(),
            &self.source(),
            None,
        )
    }

    fn bound(&self) -> CanonicalEventDocument {
        let outcome = self.import();
        outcome
            .document
            .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals))
    }
}

fn expected(name: &str) -> CanonicalEventDocument {
    load_event_document(&fixture(&format!("{name}.expected-events.json")))
        .unwrap()
        .document
}

#[test]
fn both_sources_import_to_the_events_written_by_hand() {
    for name in ["single", "pooled"] {
        let document = Case::load(name).bound();
        let by_hand = expected(name);
        for (bound, written) in document.records.iter().zip(&by_hand.records) {
            assert_eq!(bound, written, "{name}");
        }
        assert_eq!(document, by_hand, "{name}");
        assert_eq!(
            semantic_fingerprint(&document).unwrap(),
            semantic_fingerprint(&by_hand).unwrap()
        );
    }
}

/// The resolved profile is an ordinary one: the generic binder alone reproduces the events.
#[test]
fn the_normalized_table_and_resolved_profile_replay_to_the_same_events() {
    for name in ["single", "pooled"] {
        let outcome = Case::load(name).import();
        let profile = serde_json::to_vec(&outcome.resolved_profile.unwrap()).unwrap();
        let replay = bind_csv_profile_bytes(&profile, &outcome.normalized.unwrap());
        assert_eq!(replay.document, outcome.document, "{name}");
    }
}

#[test]
fn every_row_and_record_is_accounted_for_in_the_report() {
    let case = Case::load("pooled");
    let outcome = case.import();
    let (report, document) = (outcome.report, outcome.document.unwrap());
    let counts = &report.reconciliation;
    assert!(counts.complete && report.refusals.is_empty());
    assert_eq!(counts.source_rows, case.rows.len());
    assert_eq!(counts.rows_by_state.values().sum::<usize>(), 25);
    assert_eq!(counts.canonical_records, document.records.len());
    let by = |map: &BTreeMap<String, usize>, key: &str| map.get(key).copied().unwrap_or(0);
    assert_eq!(by(&counts.rows_by_state, "dose"), 5);
    assert_eq!(by(&counts.rows_by_state, "left_censored_observation"), 4);
    assert_eq!(by(&counts.records_by_origin, "row"), 25);
    assert_eq!(by(&counts.records_by_origin, "additional_dose"), 2);
    // Twenty observation rows repeat their dose; none became a dose.
    assert_eq!(by(&counts.normalizations, "dose_annotation_dropped"), 20);
    let doses = |e: &EventKind| matches!(e, EventKind::Dose { .. });
    assert_eq!(
        document.records.iter().filter(|r| doses(&r.event)).count(),
        7
    );

    let mut seen = BTreeSet::new();
    for row in &report.rows {
        for index in &row.canonical_indices {
            assert!(seen.insert(*index), "record {index} claimed twice");
            assert_eq!(report.records[*index].row, row.row);
        }
    }
    assert_eq!(seen.len(), document.records.len());
    assert_eq!(
        report.rows[23].exclusion_reason.as_deref(),
        Some("Tube mislabelled")
    );
    assert_eq!(report.rows[19].imputed, ["WTBL"]);
    assert_eq!(report.rows[0].source_cells["BLQFL"], "Y");
    assert_eq!(report.rows[0].retained["DOSEA"], "100");
}

/// The central requirement: no coding of a flagged row reads as missing, and none is scored.
#[test]
fn a_flagged_row_is_never_missing_nor_observed_under_any_policy() {
    let mut censored_over_missing = 0;
    for policy in all_policies() {
        for facts in all_facts() {
            let state = resolve(facts, policy).state();
            assert_eq!(resolve(facts, policy), resolve(facts, policy));
            match facts.event {
                AdppkEventClass::Dose => {
                    assert!(
                        matches!(state, None | Some(ResolvedState::Dose)),
                        "{facts:?}"
                    )
                }
                AdppkEventClass::Reset => {
                    assert!(
                        matches!(state, None | Some(ResolvedState::Reset)),
                        "{facts:?}"
                    )
                }
                AdppkEventClass::ResetThenDose => {
                    assert!(
                        matches!(state, None | Some(ResolvedState::ResetThenDose)),
                        "{facts:?}"
                    )
                }
                AdppkEventClass::Observation => assert!(
                    !matches!(
                        state,
                        Some(
                            ResolvedState::Dose
                                | ResolvedState::Reset
                                | ResolvedState::ResetThenDose
                        )
                    ),
                    "{facts:?}"
                ),
            }
            if facts.quantification != QuantificationFact::None {
                assert!(
                    !matches!(
                        state,
                        Some(ResolvedState::MissingObservation | ResolvedState::Observation)
                    ),
                    "{facts:?} under {policy:?} became {state:?}"
                );
            }
            if state == Some(ResolvedState::LeftCensoredObservation) {
                assert_eq!(facts.quantification, QuantificationFact::Below);
                assert_ne!(policy.below, FlagPolicy::Refuse);
                if facts.missing_flag == MissingFlagFact::Missing {
                    assert_eq!(policy.below, FlagPolicy::CensorOverMissingFlag);
                    censored_over_missing += 1;
                }
            }
        }
    }
    assert!(censored_over_missing > 0);
}

/// One edit per refusal, held to its rule, its row and a cell it quotes; and every refusal the
/// importer can give is reached by one of them.
#[test]
fn each_contradiction_is_refused_by_its_own_rule_and_row() {
    use AdppkRule::*;
    let single = || Case::load("single");
    let pooled = || Case::load("pooled");
    let calendar = json!({"from": "timestamp", "column": "UDTC", "origin": {"name": "x"}, "calendar": {
        "format": "%Y-%m-%dT%H:%M", "time_zone": "UTC", "ambiguous": "reject", "origin_column": "UDTC"}});
    let cases: Vec<(AdppkRule, Option<usize>, Option<&str>, Case)> = vec![
        (ExcludedDose, Some(1), Some("EXCLF"), single().cell(1, "EXCLF", "1").cell(1, "EXCLFCOM", "vomited")),
        (QuantificationFlagOnDose, Some(2), Some("BLQFL"), pooled().cell(2, "BLQFL", "Y")),
        (ValueOnDose, Some(2), Some("DV"), pooled().cell(2, "DV", "3")),
        (ExclusionWithoutReason, Some(10), Some("EXCLFCOM"), single().cell(10, "EXCLFCOM", "")),
        (ReasonWithoutExclusion, Some(2), Some("EXCLFCOM"), single().cell(2, "EXCLFCOM", "late")),
        (BothQuantificationFlags, Some(0), Some("ALQFL"), pooled().cell(0, "ALQFL", "Y")),
        (ExclusionOverlapsQuantification, Some(0), Some("EXCLF"), pooled().cell(0, "EXCLF", "Y").cell(0, "EXCLFCOM", "late")),
        (NoCensoringRule, Some(0), Some("BLQFL"), single().ask("/observations/below_limit/on_flag", json!({"action": "refuse"}))),
        (LimitAbsent, Some(0), Some("ALLOQ"), single().cell(0, "ALLOQ", ".")),
        (LimitInvalid, Some(0), Some("ALLOQ"), single().cell(0, "ALLOQ", "0")),
        (LimitInvalid, Some(2), Some("ALLOQ"), single().cell(2, "ALLOQ", "n/a")),
        (NumberBesideQuantificationFlag, Some(0), Some("DV"), single().cell(0, "DV", "12").cell(0, "AVAL", "12")),
        (ObservedWithoutValue, Some(5), Some("MDV"), single().cell(5, "MDV", "0")),
        (ObservedWithoutValue, Some(0), Some("MDV"), single().cell(0, "MDV", "0")),
        (MissingFlagBesideQuantificationFlag, Some(0), Some("MDV"), single().ask("/observations/below_limit/on_flag/missing_flag", json!("refuse"))),
        (MissingWithValue, Some(2), Some("MDV"), single().cell(2, "MDV", "1")),
        (UnflaggedOutsideLimits, Some(2), Some("DV"), single().cell(2, "DV", "49").cell(2, "AVAL", "49")),
        (UnflaggedOutsideLimits, Some(2), Some("DV"), single().cell(2, "DV", "2001").cell(2, "AVAL", "2001")),
        (EventCodeUnmapped, Some(1), Some("EVID"), single().cell(1, "EVID", "4")),
        (AnalyteUnmapped, Some(3), Some("DVID"), pooled().cell(3, "DVID", "PARNT").cell(3, "DVIDN", "7")),
        (SeveralAnalytesUndeclared, None, None, single().cell(2, "PARAMCD", "OTHER")),
        (RouteUnmapped, Some(1), Some("ROUTE"), single().cell(1, "ROUTE", "RECTAL")),
        (FlagCodeUnmapped, Some(2), Some("MDV"), single().cell(2, "MDV", "2")),
        (PairedFlagsDisagree, Some(0), Some("BLQFN"), single().cell(0, "BLQFN", "0")),
        (BlankUndeclared, Some(5), Some("DV"), single().ask("/missing_tokens", json!(["."])).cell(5, "DV", "")),
        (TextNotANumber, Some(2), Some("DV"), single().cell(2, "DV", "<50").cell(2, "AVAL", "<50")),
        (TextNotANumber, Some(2), Some("DV"), single().cell(2, "DV", "NaN").cell(2, "AVAL", "NaN")),
        (SentinelUndeclared, Some(5), Some("DV"), single().cell(5, "DV", "-99").cell(5, "AVAL", "-99")),
        (SentinelUndeclared, Some(5), Some("AFRLT"), single().cell(5, "AFRLT", "-99")),
        (SentinelUndeclared, Some(0), Some("WTBL"), single().cell(0, "WTBL", "-99")),
        (ValueCopyDisagrees, Some(2), Some("AVAL"), single().cell(2, "AVAL", "1251")),
        (CodePairNotOneToOne, Some(1), Some("SEXN"), single().cell(1, "SEXN", "1")),
        (CodePairNotOneToOne, Some(1), Some("USUBJIDN"), single().cell(1, "USUBJIDN", "1.0")),
        (SubjectBlank, Some(1), Some("USUBJID"), single().cell(1, "USUBJID", ".").cell(1, "USUBJIDN", ".")),
        (SubjectSpelledTwoWays, Some(1), Some("USUBJID"), pooled().cell(1, "USUBJID", " 1001")),
        (SubjectCollision, Some(13), Some("STUDYID"), pooled().ask("/identity/key", json!({"rule": "subject"}))),
        (SubjectCollision, Some(1), Some("USUBJID"), pooled().ask("/identity/key/separator", json!("-")).cell(0, "STUDYID", "A").cell(0, "USUBJID", "B-C").cell(1, "STUDYID", "A-B").cell(1, "USUBJID", "C")),
        (TimeMissing, Some(3), Some("AFRLT"), single().cell(3, "AFRLT", ".")),
        (PartialDate, Some(5), Some("UDTC"), single().ask("/time", calendar.clone()).ask("/retained_columns", json!([{"column": "PARAMCD"}, {"column": "USTRESC"}, {"column": "AFRLT"}, {"column": "RLTU"}, {"column": "NFRLT"}])).ask("/units/time/stated", json!({"by": "metadata", "reference": "spec"})).cell(5, "UDTC", "2021-03")),
        (PartialDate, Some(5), Some("UDTC"), single().cell(5, "UDTC", "2021-03")),
        (IntervalCollection, Some(2), Some("AENDTM"), single().column("AENDTM", ".").cell(2, "AENDTM", "2021-03-02T09:58").ask("/retained_columns/3", json!({"column": "AENDTM"}))),
        (DoseFieldOnObservation, Some(2), Some("AMT"), single().cell(2, "AMT", "100")),
        (DoseFieldOnObservation, Some(3), Some("AMT"), pooled().cell(3, "AMT", "75")),
        (DoseAmountMissing, Some(1), Some("AMT"), single().cell(1, "AMT", ".")),
        (DoseAmountNotPositive, Some(1), Some("AMT"), single().cell(1, "AMT", "0")),
        (RateCodeUnsupported, Some(8), Some("RATE"), pooled().cell(8, "RATE", "-2")),
        (InfusionWithoutDuration, Some(2), Some("DOSEDUR"), pooled().ask("/dosing/route/codes/INTRAVENOUS", json!("intravenous_infusion"))),
        (DurationWithoutInfusion, Some(8), Some("DOSEDUR"), pooled().ask("/dosing/route/codes/INTRAVENOUS", json!("intravenous_bolus"))),
        (InfusionFieldsDisagree, Some(8), Some("RATE"), pooled().cell(8, "RATE", "61")),
        (InfusionFieldsDisagree, Some(8), Some("RATE"), pooled().cell(8, "RATE", ".")),
        (UnitUnmapped, Some(3), Some("AVALU"), pooled().cell(3, "AVALU", "nmol/L")),
        (UnitUnmapped, Some(0), Some("RLTU"), single().cell(0, "RLTU", "DAYS")),
        (StructuralColumnActive, Some(1), Some("SS"), single().cell(1, "SS", "1")),
        (RecordSequenceInvalid, Some(4), Some("RECSEQ"), pooled().ask("/event_order/ties", json!("record_sequence")).cell(4, "DVID", "PARENT").cell(4, "DVIDN", "1").cell(4, "RECSEQ", "4")),
        (OrderAmbiguous, Some(4), Some("EVID"), pooled().cell(4, "DVID", "PARENT").cell(4, "DVIDN", "1")),
        (OrderAmbiguous, Some(1), Some("EVID"), single().ask("/event_order/sequence", json!(["observation"]))),
        (RequestInvalid, None, None, single().ask("/time/column", json!("APRLT"))),
        (RequestInvalid, None, None, single().ask("/dosing/amount", json!("DOSETDD"))),
        (RequestInvalid, None, None, single().ask("/units/amount/stated/reference", json!("nowhere"))),
        (RequestInvalid, None, None, single().ask("/profile_revision", json!(2))),
        (RequestInvalid, None, None, single().ask("/source_standard/implementation_guide", json!("1.1"))),
        (RequestInvalid, None, None, single().ask("/surprise", json!(1))),
        (SourceChanged, None, None, single().ask("/source/digest", json!("0"))),
        (SourceMalformed, None, None, single().column("DV", "1")),
        (ColumnAbsent, None, None, single().ask("/observations/value", json!("DVX"))),
        (ColumnUndeclared, None, None, single().unask("", "inactive_columns")),
        (ColumnUndeclared, None, None, single().unask("/observations", "copy")),
        (ColumnUndeclared, None, None, single().unask("/observations", "exclusion")),
        // Retaining a column that decides a record is not a reading of it.
        (ColumnUndeclared, None, None, single().unask("/observations", "exclusion").ask("/retained_columns/0", json!({"column": "EXCLF"}))),
        (BindingRefused, Some(3), None, pooled().cell(13, "ADDL", "1.5")),
        (DoseFieldOnReset, Some(5), Some("AMT"), reset_then_dose().ask("/events/codes/3", json!("reset")).cell(5, "EVID", "3")),
    ];
    let mut reached = BTreeSet::new();
    for (rule, row, column, case) in cases {
        let outcome = case.import();
        let refusals = &outcome.report.refusals;
        // The binder names the row it refused, which for this rule is the edited one.
        let row = if rule == BindingRefused {
            Some(13)
        } else {
            row
        };
        let found = refusals.iter().find(|r| r.rule == rule && r.row == row);
        let found = found.unwrap_or_else(|| panic!("{rule:?} at {row:?}: {refusals:#?}"));
        if let Some(column) = column {
            assert!(found.cells.contains_key(column), "{rule:?}: {found:?}");
        }
        assert!(!found.message.is_empty());
        assert_eq!(outcome.report.status, BindingReportStatus::Failed);
        assert_eq!(outcome.binding_report.status, BindingReportStatus::Failed);
        assert!(
            outcome.document.is_none()
                && outcome.normalized.is_none()
                && outcome.resolved_profile.is_none()
                && outcome.report.records.is_empty()
                && outcome.report.digests.events.is_none(),
            "{rule:?} left part of an import"
        );
        reached.insert(rule);
    }
    let unreached: Vec<_> = RULES
        .into_iter()
        .filter(|rule| rule.state().is_none() && !reached.contains(rule))
        .collect();
    assert!(unreached.is_empty(), "no case reaches {unreached:?}");
}

#[test]
fn every_refusal_is_collected_not_only_the_first() {
    let outcome = Case::load("single")
        .cell(2, "MDV", "1")
        .cell(4, "RLTU", "DAYS")
        .cell(10, "EXCLFCOM", "")
        .import();
    let rows: Vec<_> = outcome.report.refusals.iter().map(|r| r.row).collect();
    assert_eq!(rows, [Some(2), Some(4), Some(10)]);
    assert_eq!(
        outcome.report.refusals[2].record_sequence.as_deref(),
        Some("5")
    );
    assert_eq!(outcome.report.reconciliation.rows_by_state["refused"], 3);
    assert!(!outcome.report.reconciliation.complete);
}

#[test]
fn rule_names_are_distinct_and_are_the_wire_names() {
    let ids: BTreeSet<_> = RULES.iter().map(|rule| rule.id()).collect();
    assert_eq!(ids.len(), RULES.len());
    for rule in RULES {
        assert_eq!(serde_json::to_value(rule).unwrap(), rule.id());
        assert!(!rule.describe().is_empty());
    }
}

/// The records with their source rows dropped, sorted, for sources that differ in row order.
fn content(document: &CanonicalEventDocument) -> Vec<String> {
    let mut records: Vec<String> = document
        .records
        .iter()
        .map(|record| {
            let mut value = serde_json::to_value(record).unwrap();
            value.as_object_mut().unwrap().remove("source_row");
            value.to_string()
        })
        .collect();
    records.sort();
    records
}

#[test]
fn column_order_subject_order_and_source_units_do_not_change_the_events() {
    for name in ["single", "pooled"] {
        let base = Case::load(name);
        let expected = base.bound();

        let mut columns = base.clone();
        columns.header.reverse();
        columns.rows.iter_mut().for_each(|row| row.reverse());
        assert_eq!(columns.bound(), expected, "{name}: column order");

        // Whole subjects trade places; within one, rows keep their order.
        let mut subjects = base.clone();
        let key = subjects.place(if name == "single" {
            "USUBJID"
        } else {
            "STUDYID"
        });
        subjects.rows.sort_by(|a, b| b[key].cmp(&a[key]));
        assert_ne!(subjects.rows, base.rows);
        assert_eq!(
            content(&subjects.bound()),
            content(&expected),
            "{name}: subject order"
        );
    }

    // The same doses in grams and the same limits and values in ug/mL.
    let mut units = Case::load("single")
        .ask(
            "/units/amount/conversion",
            json!({"source_unit": "g", "canonical_unit": "mg", "factor": 1000}),
        )
        .ask(
            "/units/observation/conversions",
            json!({"ug/mL": {"source_unit": "ug/mL", "canonical_unit": "mg/L", "factor": 1}}),
        );
    let (amount, unit) = (units.place("AMT"), units.place("AVALU"));
    let scaled: Vec<usize> = ["DV", "AVAL", "ALLOQ", "AULOQ"]
        .map(|c| units.place(c))
        .to_vec();
    for row in &mut units.rows {
        if row[amount] == "100" {
            row[amount] = "0.1".into();
        }
        if row[unit] == "ng/mL" {
            row[unit] = "ug/mL".into();
        }
        for place in &scaled {
            if let Ok(value) = row[*place].parse::<f64>() {
                row[*place] = format!("{}", value * 0.001);
            }
        }
    }
    assert_eq!(units.bound(), Case::load("single").bound());
}

#[test]
fn a_tie_the_record_sequence_orders_keeps_both_records_in_that_order() {
    // Two parent samples at 2 h: the second row written has the lower sequence number.
    let case = Case::load("pooled")
        .ask("/event_order/ties", json!("record_sequence"))
        .cell(4, "DVID", "PARENT")
        .cell(4, "DVIDN", "1")
        .cell(3, "RECSEQ", "5")
        .cell(4, "RECSEQ", "4");
    let document = case.bound();
    let at_two: Vec<_> = document
        .records
        .iter()
        .filter(|r| r.subject.0 == "DEMO-201/1001" && r.time == 2.0)
        .map(|r| (r.source_row, r.order))
        .collect();
    assert_eq!(at_two, [(4, Some(0)), (3, Some(1))]);
}

#[test]
fn one_person_declared_in_two_studies_is_one_subject() {
    let mut case = Case::load("pooled").ask(
        "/identity/key",
        json!({"rule": "subject", "shared_across_studies": ["1001"]}),
    );
    // The second study's rows follow the first's in time; a study covariate cannot vary.
    let time = case.place("AFRLT");
    for row in &mut case.rows[13..19] {
        row[time] = (row[time].parse::<f64>().unwrap() + 200.0).to_string();
    }
    let weight = case.place("WTBL");
    for row in &mut case.rows[13..19] {
        row[weight] = "70".into();
    }
    let kept = case.request["covariates"]["invariant"][0].clone();
    let case = case.ask("/covariates/invariant", json!([kept]));
    let outcome = case.import();
    assert!(outcome.document.is_some(), "{:#?}", outcome.report.refusals);
    let subjects = &outcome.report.subjects;
    assert_eq!(subjects.len(), 3);
    assert_eq!(subjects[0].studies, ["DEMO-201", "DEMO-202"]);
}

#[test]
fn a_timestamp_source_binds_elapsed_time_from_the_first_dose() {
    // The origin column holds the first dose's own reading; elapsed columns are provenance.
    let mut case = Case::load("single")
        .column("TRTSDTM", "")
        .cell(5, "UDTC", "2021-03-03T07:58")
        .ask(
            "/time",
            json!({"from": "timestamp", "column": "UDTC", "origin": {"name": "first_exposure"}, "calendar": {
                "format": "%Y-%m-%dT%H:%M", "time_zone": "UTC", "ambiguous": "reject", "origin_column": "TRTSDTM"}}),
        )
        .ask("/units/time/stated", json!({"by": "metadata", "reference": "spec"}))
        .ask(
            "/retained_columns",
            json!([{"column": "PARAMCD"}, {"column": "USTRESC"}, {"column": "AFRLT"}, {"column": "RLTU"}, {"column": "NFRLT"}]),
        );
    let origin = case.place("TRTSDTM");
    let firsts = ["2021-03-02T07:58", "2021-03-04T07:55", "2021-03-09T08:01"];
    for (index, row) in case.rows.iter_mut().enumerate() {
        row[origin] = firsts[(index / 6).min(2)].into();
    }
    let document = case.bound();
    let elapsed = expected("single");
    let times = |document: &CanonicalEventDocument| {
        document
            .records
            .iter()
            .filter(|r| r.event.is_observation() || matches!(r.event, EventKind::Dose { .. }))
            .map(|r| r.time)
            .collect::<Vec<_>>()
    };
    for (read, written) in times(&document).iter().zip(times(&elapsed)) {
        assert!((read - written).abs() < 1e-9, "{read} against {written}");
    }
}

#[test]
fn the_typed_request_and_its_bytes_import_alike() {
    let case = Case::load("pooled");
    let request: AdppkImportRequest = serde_json::from_value(case.request.clone()).unwrap();
    assert_eq!(request.validate(None), Ok(()));
    assert_eq!(import(&request, &case.source(), None), case.import());
    assert!(serde_json::to_value(&request).unwrap()["retained_columns"].is_array());
}

/// The one refusal of an import that has exactly one.
fn only_refusal(case: &Case) -> Refusal {
    let outcome = case.import();
    assert!(outcome.document.is_none() && outcome.normalized.is_none());
    let [refusal] = outcome.report.refusals.as_slice() else {
        panic!("one refusal: {:#?}", outcome.report.refusals);
    };
    refusal.clone()
}

/// The refusals of one data row, as `(rule, message)`.
fn refusals_at(case: &Case, row: usize) -> Vec<(AdppkRule, String)> {
    case.import()
        .report
        .refusals
        .iter()
        .filter(|refusal| refusal.row == Some(row))
        .map(|refusal| (refusal.rule, refusal.message.clone()))
        .collect()
}

/// The bound record of a data row's own event: its dose or its observation, never a covariate
/// measurement read from the row.
fn record_of(document: &CanonicalEventDocument, row: usize) -> &EventRecord {
    let own = |record: &&EventRecord| {
        record.source_row == row
            && !matches!(record.event, EventKind::CovariateMeasurement { .. })
            && (record.event.is_observation() || matches!(record.event, EventKind::Dose { .. }))
    };
    let mut records = document.records.iter().filter(own);
    let record = records
        .next()
        .unwrap_or_else(|| panic!("no record of row {row}"));
    assert!(records.next().is_none(), "two records of row {row}");
    record
}

fn normalization_count(outcome: &AdppkImportOutcome, name: &str) -> usize {
    let counts = &outcome.report.reconciliation.normalizations;
    counts.get(name).copied().unwrap_or(0)
}

/// Each sentence the request check gives, by the one edit that asks for it. Nothing of the
/// source is read: the refusal is the request's, with no row.
#[test]
fn a_request_is_refused_with_the_sentence_of_its_first_fault() {
    let single = || Case::load("single");
    let pooled = || Case::load("pooled");
    let spec = json!({"id": "spec", "description": "the same document twice"});
    let by_endpoint = json!({"by": "endpoint", "reference": "pool-spec", "conversions": {
        "PARENT": {"source_unit": "ng/mL", "canonical_unit": "mg/L", "factor": 0.001}}});
    let cases: Vec<(Case, &str)> = vec![
        (
            single().ask("/schema_version", json!("mantra.adppk-import/v1alpha2")),
            "schema_version is 'mantra.adppk-import/v1alpha2'; this build reads mantra.adppk-import/v1alpha1",
        ),
        (single().ask("/id", json!("  ")), "id and source.dataset cannot be empty"),
        (single().ask("/source/dataset", json!("")), "id and source.dataset cannot be empty"),
        (single().ask("/source/metadata", json!([])), "source.metadata names no document"),
        (
            single().ask("/source/metadata", json!([spec.clone(), spec])),
            "source.metadata ids must be nonempty and distinct",
        ),
        (single().ask("/missing_tokens", json!([])), "missing_tokens is empty"),
        (
            pooled().ask("/identity/key/separator", json!("")),
            "identity.key joins study and subject and needs a separator",
        ),
        (single().ask("/time/column", json!("NFRLT")), "time.column is 'NFRLT', a planned time"),
        (
            single().ask("/time/nominal/column", json!("nprlt")),
            "time.nominal.column is 'nprlt', a time since the previous dose",
        ),
        (single().ask("/events/codes", json!({})), "events.codes maps no code"),
        (pooled().ask("/analytes/endpoints", json!({})), "analytes.endpoints maps no code"),
        (
            single().ask("/event_order/sequence", json!(["observation", "observation"])),
            "event_order.sequence lists each kind of event once",
        ),
        (single().ask("/event_order/sequence", json!([])), "event_order.sequence lists each kind of event once"),
        (
            single().ask("/event_order/ties", json!("record_sequence")).unask("/identity", "record_sequence"),
            "event_order.ties reads the record sequence and identity.record_sequence names no column",
        ),
        (
            pooled().ask("/analytes/sequence", json!(["PARENT"])),
            "analytes.sequence lists each mapped endpoint once",
        ),
        (
            pooled().ask("/analytes/sequence", json!(["PARENT", "PARENT"])),
            "analytes.sequence lists each mapped endpoint once",
        ),
        (
            single().ask("/observations/below_limit/flags", json!([])),
            "observations.below_limit.flags names no column",
        ),
        (
            single().unask("/observations/above_limit", "limit"),
            "observations.above_limit censors at a limit and names no limit column (AULOQ)",
        ),
        (
            pooled().ask("/observations/below_limit/on_flag/placeholder/tokens", json!([])),
            "observations.below_limit.on_flag.placeholder lists no token",
        ),
        (
            single().ask("/observations/copy/relative_tolerance", json!(1.0)),
            "a relative_tolerance is at least 0 and below 1",
        ),
        (
            pooled().ask("/dosing/infusion/check/relative_tolerance", json!(-0.5)),
            "a relative_tolerance is at least 0 and below 1",
        ),
        (
            single().ask("/dosing/route/codes/ORAL", json!("extravascular_infusion")),
            "dosing.route maps an infusion and dosing.infusion names no duration or rate",
        ),
        (
            single().ask("/dosing/route", json!({"from": "every", "route": "intravenous_infusion"})),
            "dosing.route maps an infusion and dosing.infusion names no duration or rate",
        ),
        (single().ask("/dosing/route/codes", json!({})), "dosing.route maps no code"),
        (
            single().ask("/units/time/stated/codes", json!([])),
            "units.time reads a unit column and lists no code for it",
        ),
        (
            pooled().unask("/units", "rate"),
            "a rate is read and units.rate does not say its unit",
        ),
        (
            pooled().ask("/units/rate/stated/reference", json!("elsewhere")),
            "units.rate says it was read from metadata 'elsewhere', which source.metadata does not name",
        ),
        (
            pooled().ask("/units/observation", by_endpoint),
            "units.observation states a unit for endpoints [PARENT] and the analytes map to [METABOLITE, PARENT]",
        ),
        (
            pooled().ask("/units/observation/conversions/ug~1mL/canonical_unit", json!("ug/mL")),
            "units.observation converts to one canonical unit: a bound document has one",
        ),
        (
            single().ask("/units/observation", json!({"by": "metadata", "reference": "nowhere",
                "conversion": {"source_unit": "ng/mL", "canonical_unit": "mg/L", "factor": 0.001}})),
            "units.observation says it was read from metadata 'nowhere', which source.metadata does not name",
        ),
        (
            single().ask("/covariates/invariant/0/column", json!("MANTRA_WT")),
            "covariates binds column 'MANTRA_WT'; names starting MANTRA_ are the normalized table's own",
        ),
        (
            single().ask("/units/observation/conversions", json!({
                "": {"source_unit": "ng/mL", "canonical_unit": "mg/L", "factor": 0.001}})),
            "the resolved binding profile is not valid: validation error: observation_units cannot contain an empty code",
        ),
    ];
    for (case, sentence) in cases {
        let refusal = only_refusal(&case);
        assert_eq!(refusal.rule, AdppkRule::RequestInvalid, "{sentence}");
        assert_eq!(refusal.row, None, "{sentence}");
        assert!(
            refusal.message.contains(sentence),
            "'{}' does not say '{sentence}'",
            refusal.message
        );
        let report = case.import().report;
        assert_eq!(report.source.rows, 0, "the source was read: {sentence}");
        assert_eq!(report.assessment.supported_profile, CheckOutcome::Failed);
        assert_eq!(report.assessment.semantic_binding, CheckOutcome::NotReached);
    }
}

#[test]
fn unit_definitions_that_do_not_resolve_refuse_the_request() {
    let case = Case::load("single");
    let request: AdppkImportRequest = serde_json::from_value(case.request.clone()).unwrap();
    let definitions: UnitDefinitions = serde_json::from_value(json!({
        "schema_version": "mantra.unit-definitions/v0", "substances": []}))
    .unwrap();
    let refused = request.validate(Some(&definitions)).unwrap_err();
    let outcome = import(&request, &case.source(), Some(&definitions));
    let [refusal] = outcome.report.refusals.as_slice() else {
        panic!("one refusal: {:#?}", outcome.report.refusals);
    };
    assert_eq!(
        (refusal.rule, refusal.row),
        (AdppkRule::RequestInvalid, None)
    );
    assert_eq!(refusal.message, refused);
    assert!(refused.contains("mantra.unit-definitions/v0"), "{refused}");
    assert!(outcome.document.is_none() && outcome.report.resolved.is_none());
}

#[test]
fn a_source_with_no_data_row_or_another_digest_is_refused_and_its_own_digest_accepted() {
    let mut empty = Case::load("single");
    empty.rows.clear();
    let refusal = only_refusal(&empty);
    assert_eq!(
        (refusal.rule, refusal.row),
        (AdppkRule::SourceMalformed, None)
    );
    assert_eq!(refusal.message, "the source has no data row");

    let case = Case::load("single");
    let digest = case.import().report.digests.source;
    let pinned = case.clone().ask("/source/digest", json!(digest));
    assert_eq!(pinned.bound(), case.bound());
    // The same request against a source one cell away.
    let moved = pinned.cell(3, "DV", "1501").cell(3, "AVAL", "1501");
    let refusal = only_refusal(&moved);
    assert_eq!(refusal.rule, AdppkRule::SourceChanged);
    assert!(refusal.message.contains(&digest), "{}", refusal.message);
}

/// One route declared for every dose binds as the route column did, and reads no column.
#[test]
fn one_route_for_every_dose_binds_as_the_mapped_column_did() {
    let column = Case::load("single");
    let every = column
        .clone()
        .ask(
            "/dosing/route",
            json!({"from": "every", "route": "extravascular"}),
        )
        .ask("/retained_columns/3", json!({"column": "ROUTE"}));
    let outcome = every.import();
    assert_eq!(outcome.document, Some(column.bound()));
    let report = &outcome.report;
    let plan = &report.resolved.as_ref().unwrap().normalization;
    let route = plan
        .columns
        .iter()
        .find(|c| c.name == "MANTRA_ROUTE")
        .unwrap();
    assert!(route.from.is_empty(), "{route:?}");
    let disposition = report.columns.iter().find(|c| c.column == "ROUTE").unwrap();
    assert_eq!(disposition.disposition, Disposition::Retained);
    assert_eq!(disposition.roles, ["retained"]);
    // A code the column form would refuse is not read.
    assert_eq!(every.cell(1, "ROUTE", "RECTAL").bound(), column.bound());
}

#[test]
fn without_a_declared_order_records_carry_none_and_a_tie_is_refused() {
    // A series value at a sample's time needs an order of its own, so the series is left out.
    let base = Case::load("single").unask("/covariates", "series");
    let unordered = base.clone().ask("/event_order", json!({"from": "none"}));
    let outcome = unordered.import();
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    assert!(document.records.iter().all(|record| record.order.is_none()));
    let mut ordered = base.bound();
    ordered
        .records
        .iter_mut()
        .for_each(|record| record.order = None);
    assert_eq!(document.records, ordered.records);
    assert_eq!(normalization_count(&outcome, "order_written"), 0);
    let profile = outcome.resolved_profile.unwrap();
    assert_eq!(profile.columns.order, None);

    // The pooled source gives a dose and two samples at time 0.
    let tied = Case::load("pooled")
        .unask("/covariates", "series")
        .ask("/retained_columns/4", json!({"column": "OCC"}))
        .ask("/event_order", json!({"from": "none"}));
    let refusal = only_refusal(&tied);
    assert_eq!(refusal.rule, AdppkRule::BindingRefused);
    assert_eq!(
        refusal.message,
        "validation error: subject DEMO-201/1001 has ambiguous action/observation ordering at time 0"
    );
}

#[test]
fn an_order_column_is_bound_as_written_and_a_missing_cell_gives_no_order() {
    let mut case = Case::load("single")
        .column("SEQ", "")
        .ask("/event_order", json!({"from": "column", "column": "SEQ"}));
    let place = case.place("SEQ");
    for (index, row) in case.rows.iter_mut().enumerate() {
        row[place] = (40 - index).to_string();
    }
    let case = case.cell(3, "SEQ", ".");
    let outcome = case.import();
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    for row in 0..case.rows.len() {
        let expected = (row != 3).then_some(40 - row as i32);
        assert_eq!(record_of(&document, row).order, expected, "row {row}");
    }
    assert_eq!(normalization_count(&outcome, "order_written"), 0);
    let column = outcome
        .report
        .columns
        .iter()
        .find(|c| c.column == "SEQ")
        .unwrap();
    assert_eq!(
        (column.disposition, column.roles.as_slice()),
        (Disposition::Bound, &["event order".to_owned()][..])
    );
    // A column the source lacks is named with its role.
    let refusal = only_refusal(&case.clone().drop("SEQ"));
    assert_eq!(refusal.rule, AdppkRule::ColumnAbsent);
    assert_eq!(
        refusal.message,
        "the request reads 'SEQ' as event order, and the source has no such column"
    );
}

#[test]
fn a_nominal_time_bound_on_observation_rows_is_left_off_every_dose() {
    let all = Case::load("single").cell(3, "NFRLT", ".");
    let observations = all.clone().ask("/time/nominal/rows", json!("observations"));
    let (all, outcome) = (all.bound(), observations.import());
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    let doses = [1, 7, 12];
    for row in 0..16 {
        let (bound, written) = (record_of(&document, row), record_of(&all, row));
        if doses.contains(&row) {
            assert_eq!(written.nominal_time, Some(0.0));
            assert_eq!(bound.nominal_time, None, "dose row {row}");
        } else {
            assert_eq!(bound.nominal_time, written.nominal_time, "row {row}");
        }
    }
    // A missing nominal time is none, on either declaration.
    assert_eq!(record_of(&document, 3).nominal_time, None);
    assert_eq!(record_of(&document, 2).nominal_time, Some(1.0));
    assert_eq!(normalization_count(&outcome, "nominal_time_left_out"), 3);
    let plan = outcome.report.resolved.unwrap().normalization;
    let column = plan
        .columns
        .iter()
        .find(|c| c.name == "MANTRA_NOMINAL_TIME")
        .unwrap();
    assert!(column.how.contains("blank on a dose row"), "{column:?}");
}

/// A unit stated once by a metadata document, or once per endpoint, gives the events the unit
/// column gave.
#[test]
fn observation_units_stated_by_metadata_or_by_endpoint_bind_as_the_unit_column_did() {
    let per_millilitre = json!({"source_unit": "ng/mL", "canonical_unit": "mg/L", "factor": 0.001});
    let single = Case::load("single");
    let stated = single.clone().drop("AVALU").ask(
        "/units/observation",
        json!({"by": "metadata", "reference": "spec", "conversion": per_millilitre.clone()}),
    );
    let outcome = stated.import();
    assert_eq!(outcome.document, Some(single.bound()));
    let profile = outcome.resolved_profile.unwrap();
    assert_eq!(profile.columns.observation_unit, None);
    assert!(profile.observation_units.is_empty());
    assert_eq!(profile.units.concentration.factor, 0.001);

    let pooled = Case::load("pooled");
    let by_endpoint = pooled.clone().drop("AVALU").ask(
        "/units/observation",
        json!({"by": "endpoint", "reference": "pool-spec", "conversions": {
            "PARENT": per_millilitre,
            "METABOLITE": {"source_unit": "ug/mL", "canonical_unit": "mg/L", "factor": 1}}}),
    );
    let outcome = by_endpoint.import();
    assert_eq!(outcome.document, Some(pooled.bound()));
    let profile = outcome.resolved_profile.unwrap();
    assert_eq!(
        profile.columns.observation_unit.as_deref(),
        Some("MANTRA_VALUE_UNIT")
    );
    assert_eq!(profile.observation_units["PARENT"].factor, 0.001);
    assert_eq!(profile.observation_units["METABOLITE"].factor, 1.0);
    // The parent's 1250 ng/mL and the metabolite's 0.35 ug/mL, each by its own endpoint's unit.
    let document = outcome.document.unwrap();
    let value = |row: usize| match &record_of(&document, row).event {
        EventKind::Observation { value } => *value,
        other => panic!("row {row}: {other:?}"),
    };
    assert_eq!((value(3), value(4)), (1.25, 0.35));
}

#[test]
fn an_infusion_read_from_its_rate_or_from_its_duration_alone_binds_the_same_dose() {
    let pooled = Case::load("pooled");
    let by_duration = pooled.bound();
    let infusion = |document: &CanonicalEventDocument| match &record_of(document, 8).event {
        EventKind::Dose {
            amount,
            rate,
            duration,
            ..
        } => (*amount, *rate, *duration),
        other => panic!("{other:?}"),
    };
    assert_eq!(infusion(&by_duration), (Some(120.0), Some(60.0), Some(2.0)));

    let by_rate = pooled.clone().ask(
        "/dosing/infusion",
        json!({"from": "rate", "column": "RATE", "check": {"column": "DOSEDUR", "relative_tolerance": 1e-9}}),
    );
    let outcome = by_rate.import();
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    assert_eq!(document, by_duration);
    let profile = outcome.resolved_profile.unwrap();
    assert_eq!(
        (profile.columns.rate.as_deref(), profile.columns.dur),
        (Some("MANTRA_RATE"), None)
    );
    let role = |column: &str| {
        let found = outcome
            .report
            .columns
            .iter()
            .find(|c| c.column == column)
            .unwrap();
        (found.disposition, found.roles.clone())
    };
    assert_eq!(
        role("RATE"),
        (Disposition::Bound, vec!["infusion rate".to_owned()])
    );
    assert_eq!(
        role("DOSEDUR"),
        (Disposition::Checked, vec!["infusion duration".to_owned()])
    );
    // The duration is now the check: 120 mg at 60 mg/h is not 3 h.
    let refusals = refusals_at(&by_rate.clone().cell(8, "DOSEDUR", "3"), 8);
    assert_eq!(refusals.len(), 1, "{refusals:?}");
    assert_eq!(refusals[0].0, AdppkRule::InfusionFieldsDisagree);
    assert_eq!(
        refusals[0].1,
        "AMT, RATE and DOSEDUR do not agree within 0.000000001"
    );

    // The duration alone, with no rate column and no rate unit.
    let unchecked = pooled
        .clone()
        .drop("RATE")
        .unask("/dosing/infusion", "check")
        .unask("/units", "rate");
    assert_eq!(unchecked.bound(), by_duration);
}

#[test]
fn an_extravascular_infusion_is_bound_with_its_duration_and_ordered_as_an_infusion() {
    let mut case =
        Case::load("pooled").ask("/dosing/route/codes/ORAL", json!("extravascular_infusion"));
    let (duration, rate) = (case.place("DOSEDUR"), case.place("RATE"));
    for row in [13, 19, 22] {
        case.rows[row][duration] = "0.5".into();
        case.rows[row][rate] = "100".into();
    }
    let document = case.bound();
    for row in [13, 19, 22] {
        let EventKind::Dose {
            administration,
            amount,
            duration,
            ..
        } = &record_of(&document, row).event
        else {
            panic!("row {row}");
        };
        assert_eq!(*administration, DoseAdministration::Extravascular);
        assert_eq!((*amount, *duration), (Some(50.0), Some(0.5)));
    }
    // Third in the declared sequence, after the two samples at 24 h.
    assert_eq!(record_of(&document, 22).order, Some(20_000));
    // Without a duration the route has no reading.
    let refusals = refusals_at(
        &case.clone().cell(19, "DOSEDUR", ".").cell(19, "RATE", "."),
        19,
    );
    assert_eq!(
        refusals,
        [(
            AdppkRule::InfusionWithoutDuration,
            "an infusion route with no rate or duration; none is assumed".to_owned()
        )]
    );
}

/// A side, an exclusion and a record sequence the request does not declare are not read: the
/// rows they would have censored or excluded are what their other cells say.
#[test]
fn an_undeclared_side_exclusion_and_sequence_are_not_read() {
    let mut case = Case::load("single");
    for column in ["ALQFL", "ALQFN", "AULOQ", "EXCLF", "EXCLFCOM", "RECSEQ"] {
        case = case.drop(column);
    }
    let case = case
        .unask("/observations", "above_limit")
        .unask("/observations", "exclusion")
        .unask("/identity", "record_sequence");
    let outcome = case.import();
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    let full = Case::load("single").bound();
    // Row 8 was above the limit and row 10 excluded.
    assert_eq!(record_of(&document, 8).event, EventKind::MissingObservation);
    assert_eq!(
        record_of(&document, 10).event,
        EventKind::Observation { value: 0.5 }
    );
    for row in (0..16).filter(|row| ![8, 10].contains(row)) {
        assert_eq!(
            record_of(&document, row),
            record_of(&full, row),
            "row {row}"
        );
    }
    let profile = outcome.resolved_profile.unwrap();
    assert_eq!(profile.columns.uloq, None);
    assert_eq!(profile.columns.cens_direction, None);
    assert_eq!(profile.columns.exclusion_reason, None);
    assert!(profile.cens_direction_mapping.is_empty());
    assert_eq!(profile.columns.lloq.as_deref(), Some("MANTRA_LOWER_LIMIT"));
    let report = &outcome.report;
    assert!(report.rows.iter().all(|row| row.record_sequence.is_none()));
    assert!(report
        .observations
        .iter()
        .all(|o| o.check != "record_sequence_from_one"));
    let with_sequence = Case::load("single").import().report;
    assert!(with_sequence
        .observations
        .iter()
        .any(|o| o.check == "record_sequence_from_one" && o.departures == 0));
}

#[test]
fn the_limit_itself_is_a_declared_placeholder_and_any_other_number_is_refused() {
    let case = Case::load("single").ask(
        "/observations/below_limit/on_flag/placeholder",
        json!({"kind": "limit"}),
    );
    let at_limit = case.clone().cell(0, "DV", "50.0").cell(0, "AVAL", "50.0");
    let outcome = at_limit.import();
    assert_eq!(outcome.document, Some(Case::load("single").bound()));
    assert_eq!(normalization_count(&outcome, "placeholder_dropped"), 1);
    assert_eq!(
        outcome.report.rows[0]
            .normalizations
            .iter()
            .filter(|n| **n == AdppkNormalization::PlaceholderDropped)
            .count(),
        1
    );
    assert_eq!(
        normalization_count(&case.import(), "placeholder_dropped"),
        0
    );

    let beside = case.cell(0, "DV", "49").cell(0, "AVAL", "49");
    let refusals = refusals_at(&beside, 0);
    assert_eq!(refusals.len(), 1, "{refusals:?}");
    assert_eq!(refusals[0].0, AdppkRule::NumberBesideQuantificationFlag);
}

/// A blank where the guide leaves a cell empty is not a value to declare: the value of a dose
/// row and a dose field of an observation row.
#[test]
fn a_blank_value_on_a_dose_row_and_a_blank_dose_field_on_an_observation_row_are_no_value() {
    let case = Case::load("single")
        .ask("/missing_tokens", json!(["."]))
        .cell(1, "DV", "")
        .cell(1, "AVAL", "")
        .cell(2, "AMT", "");
    let outcome = case.import();
    assert_eq!(
        outcome.document,
        Some(Case::load("single").bound()),
        "{:#?}",
        outcome.report.refusals
    );
    // The blank was no token to blank; the '.' of the other dose rows was.
    let blanked = |row: usize| {
        outcome.report.rows[row]
            .normalizations
            .contains(&AdppkNormalization::MissingTokenBlanked)
    };
    assert!(!blanked(1) && blanked(7));
}

/// Refusals the row pass gives where a cell cannot be read, each with its sentence.
#[test]
fn an_unreadable_cell_is_refused_by_its_rule_with_its_column() {
    use AdppkRule::*;
    let single = || Case::load("single");
    let pooled = || Case::load("pooled");
    let timestamp = json!({"from": "timestamp", "column": "UDTC", "origin": {"name": "x"}, "calendar": {
        "format": "%Y-%m-%dT%H:%M", "time_zone": "UTC", "ambiguous": "reject", "origin_column": "UDTC"}});
    let retained = json!([{"column": "PARAMCD"}, {"column": "USTRESC"}, {"column": "AFRLT"}, {"column": "RLTU"}, {"column": "NFRLT"}]);
    let cases: Vec<(AdppkRule, usize, &str, &str, Case)> = vec![
        (
            TextNotANumber,
            3,
            "AFRLT",
            "AFRLT is 'soon', neither a number nor a declared missing token",
            single().cell(3, "AFRLT", "soon"),
        ),
        (
            TextNotANumber,
            1,
            "AMT",
            "AMT is 'lots', neither a number nor a declared missing token",
            single().cell(1, "AMT", "lots"),
        ),
        (
            TextNotANumber,
            8,
            "DOSEDUR",
            "DOSEDUR is 'long', neither a number nor a declared missing token",
            pooled().cell(8, "DOSEDUR", "long"),
        ),
        (
            InfusionFieldsDisagree,
            8,
            "DOSEDUR",
            "DOSEDUR is -2",
            pooled().cell(8, "DOSEDUR", "-2"),
        ),
        (
            FlagCodeUnmapped,
            0,
            "WTBLI",
            "WTBLI is 'X', which the request does not map",
            pooled().cell(0, "WTBLI", "X"),
        ),
        (
            CodePairNotOneToOne,
            1,
            "SEXN",
            "SEX and SEXN: one of the two is blank",
            single().cell(1, "SEXN", "."),
        ),
        (
            TimeMissing,
            5,
            "UDTC",
            "UDTC is missing; no event time is imputed",
            single()
                .ask("/time", timestamp)
                .ask("/retained_columns", retained)
                .ask(
                    "/units/time/stated",
                    json!({"by": "metadata", "reference": "spec"}),
                )
                .cell(5, "UDTC", "."),
        ),
    ];
    for (rule, row, column, sentence, case) in cases {
        let outcome = case.import();
        let found: Vec<&Refusal> = outcome
            .report
            .refusals
            .iter()
            .filter(|r| r.rule == rule && r.row == Some(row))
            .collect();
        assert!(
            !found.is_empty(),
            "{rule:?} at {row}: {:#?}",
            outcome.report.refusals
        );
        let refusal = found[0];
        assert_eq!(refusal.message, sentence);
        assert_eq!(
            refusal.cells.keys().filter(|c| *c == column).count(),
            1,
            "{refusal:?}"
        );
        assert_eq!(refusal.guide.as_deref(), Some(rule.guide()));
        assert!(outcome.document.is_none());
    }
}

/// An amount already refused leaves the rate and duration nothing to disagree with.
#[test]
fn a_refused_amount_is_not_also_an_infusion_disagreement() {
    let refusals = refusals_at(&Case::load("pooled").cell(8, "AMT", "0"), 8);
    assert_eq!(
        refusals,
        [(
            AdppkRule::DoseAmountNotPositive,
            "AMT is 0 on a dose row".to_owned()
        )]
    );
}

#[test]
fn more_than_a_hundred_tied_records_are_refused_at_the_first_past_the_hundredth() {
    // A hundred further samples of subject 1 at 1 h, sequenced after the first.
    let mut case = Case::load("single").ask("/event_order/ties", json!("record_sequence"));
    let sequence = case.place("RECSEQ");
    for copy in 0..100 {
        let mut row = case.rows[2].clone();
        row[sequence] = (100 + copy).to_string();
        case.rows.insert(3 + copy, row);
    }
    let refusal = only_refusal(&case);
    assert_eq!(
        (refusal.rule, refusal.row),
        (AdppkRule::OrderAmbiguous, Some(102))
    );
    assert_eq!(refusal.record_sequence.as_deref(), Some("199"));
    assert_eq!(
        refusal.message,
        "more than 100 records of one kind, or analytes, at one time"
    );
    // A hundred are ordered.
    case.rows.remove(102);
    let document = case.bound();
    assert_eq!(record_of(&document, 2).order, Some(0));
    assert_eq!(record_of(&document, 101).order, Some(99));
}

/// A declared code pair is held to one-to-one within its scope and reported with its mapping.
#[test]
fn a_declared_code_pair_is_held_within_its_scope() {
    // The second study numbers its tablet as the first numbers its solution.
    let mut case = Case::load("pooled");
    let (form, number) = (case.place("FORM"), case.place("FORMN"));
    for row in &mut case.rows {
        if row[form] == "TABLET" {
            row[number] = "1".into();
        }
    }
    let pair = |scope: &str| json!([{"character": "FORM", "numeric": "FORMN", "scope": scope}]);
    let by_study = case.clone().ask("/code_pairs", pair("study"));
    let outcome = by_study.import();
    assert!(outcome.document.is_some(), "{:#?}", outcome.report.refusals);
    let audits: Vec<_> = outcome
        .report
        .code_pairs
        .iter()
        .filter(|audit| audit.character == "FORM")
        .map(|audit| {
            (
                audit.study.clone().unwrap_or_default(),
                audit.mapping.clone(),
            )
        })
        .collect();
    let mapping = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(a, b)| ((*a).to_owned(), (*b).to_owned()))
            .collect()
    };
    assert_eq!(
        audits,
        [
            ("DEMO-201".to_owned(), mapping(&[("SOLUTION", "1")])),
            (
                "DEMO-202".to_owned(),
                mapping(&[("CAPSULE", "3"), ("TABLET", "1")])
            ),
        ]
    );
    let column = outcome
        .report
        .columns
        .iter()
        .find(|c| c.column == "FORMN")
        .unwrap();
    assert_eq!(column.disposition, Disposition::Checked);
    assert!(column.roles.contains(&"code pair".to_owned()), "{column:?}");

    for across in [case.clone().ask("/code_pairs", pair("dataset")), case] {
        let outcome = across.import();
        let found: Vec<_> = outcome
            .report
            .refusals
            .iter()
            .filter(|r| r.rule == AdppkRule::CodePairNotOneToOne)
            .collect();
        assert_eq!(found.len(), 1, "{:#?}", outcome.report.refusals);
        assert_eq!(found[0].row, Some(13));
        assert_eq!(
            found[0].message,
            "FORM and FORMN: '1' is 'SOLUTION' at data row 0 and 'TABLET' here"
        );
        assert_eq!(
            found[0].cells,
            mapping(&[("FORM", "TABLET"), ("FORMN", "1")])
        );
    }
}

/// A record value is the generic binding's own declaration: its cells pass through as written and
/// reach each observation-class record, converted.
#[test]
fn a_record_value_passes_through_to_every_observation_class_record() {
    let mut case = Case::load("single").column("ASSAYSD", "").ask(
        "/covariates/record_values",
        json!([{
            "column": "ASSAYSD",
            "declaration": {"id": "sd", "value": {"type": "numeric", "unit": "mg/L", "lower": 0.0},
                            "missingness": {"policy": "forbidden"}},
            "unit_conversion": {"source_unit": "ng/mL", "canonical_unit": "mg/L", "factor": 0.001}
        }]),
    );
    let (event, sd) = (case.place("EVID"), case.place("ASSAYSD"));
    for (index, row) in case.rows.iter_mut().enumerate() {
        if row[event] == "0" {
            row[sd] = (25 + index).to_string();
        }
    }
    let outcome = case.import();
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    let report = &outcome.report;
    assert!(report.reconciliation.complete);
    let doses = [1, 7, 12];
    for row in 0..16 {
        let record = record_of(&document, row);
        if doses.contains(&row) {
            assert!(record.record_values.is_empty(), "dose row {row}");
        } else {
            let value = serde_json::to_value(record).unwrap();
            let expected = (25 + row) as f64 * 0.001;
            let bound = value["record_values"]["sd"].as_f64().unwrap();
            assert!((bound - expected).abs() < 1e-15, "row {row}: {bound}");
        }
    }
    // Apart from the values, the events are the ones the source gave without the column.
    let mut without = document.clone();
    without
        .records
        .iter_mut()
        .for_each(|r| r.record_values.clear());
    assert_eq!(without.records, Case::load("single").bound().records);

    let column = report
        .columns
        .iter()
        .find(|c| c.column == "ASSAYSD")
        .unwrap();
    assert_eq!(column.disposition, Disposition::Bound);
    assert_eq!(column.roles, ["record value"]);
    let plan = &report.resolved.as_ref().unwrap().normalization;
    let passed = plan.columns.iter().find(|c| c.name == "ASSAYSD").unwrap();
    assert_eq!(
        (passed.from.as_slice(), passed.how.as_str()),
        (&["ASSAYSD".to_owned()][..], "as written")
    );
    // An undeclared -99 is the guide's missing code, never a value.
    let refusals = refusals_at(&case.clone().cell(3, "ASSAYSD", "-99"), 3);
    assert_eq!(
        refusals,
        [(
            AdppkRule::SentinelUndeclared,
            "ASSAYSD is -99, and its missing_codes do not map it".to_owned()
        )]
    );
}

/// A measured covariate's column and its schedule column are bound roles passed through as
/// written. No row here carries a measurement: the declaration alone changes no record.
#[test]
fn a_measured_covariate_declares_its_column_and_schedule_as_bound() {
    let case = Case::load("single")
        .column("WT", "")
        .column("WTDONE", "N")
        .ask("/covariates/measured", json!([{
            "column": "WT",
            "declaration": {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.0},
                            "missingness": {"policy": "forbidden"}},
            "unit_conversion": {"source_unit": "g", "canonical_unit": "kg", "factor": 0.001},
            "scheduled": {"column": "WTDONE", "mapping": {"true_values": ["Y"], "false_values": ["N"]}}
        }]));
    let outcome = case.import();
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    let declared: Vec<&str> = document
        .measured_covariates
        .iter()
        .map(|m| m.id.as_str())
        .collect();
    assert_eq!(declared, ["WT"]);
    assert_eq!(document.records, Case::load("single").bound().records);
    let report = &outcome.report;
    let roles = |column: &str| {
        let found = report.columns.iter().find(|c| c.column == column).unwrap();
        (found.disposition, found.roles.clone())
    };
    assert_eq!(
        roles("WT"),
        (Disposition::Bound, vec!["covariate measurement".to_owned()])
    );
    assert_eq!(
        roles("WTDONE"),
        (Disposition::Bound, vec!["measurement schedule".to_owned()])
    );
    let plan = &report.resolved.as_ref().unwrap().normalization;
    let names: Vec<&str> = plan.columns.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names
            .iter()
            .filter(|n| **n == "WT" || **n == "WTDONE")
            .count(),
        2,
        "{names:?}"
    );
    // The schedule's codes are the generic binding's to read: an unmapped one is its refusal.
    let refusal = only_refusal(&case.cell(4, "WTDONE", "MAYBE"));
    assert_eq!(
        (refusal.rule, refusal.row),
        (AdppkRule::BindingRefused, Some(4))
    );
    assert_eq!(
        refusal.message,
        "data row 4: validation error: unknown measurement schedule boolean code 'MAYBE'"
    );
}

#[test]
fn a_negative_value_declared_measured_is_scored_and_a_minus_99_among_them_counted() {
    let case = Case::load("single")
        .cell(2, "DV", "-99")
        .cell(2, "AVAL", "-99")
        .cell(2, "ALLOQ", ".");
    let refusals = refusals_at(&case, 2);
    assert_eq!(refusals.len(), 1, "{refusals:?}");
    assert_eq!(refusals[0].0, AdppkRule::SentinelUndeclared);
    assert!(case
        .import()
        .report
        .observations
        .iter()
        .all(|o| o.check != "minus_99_scored_as_a_value"));

    let measured = case.ask("/observations/negative_values", json!("measured"));
    let outcome = measured.import();
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    assert_eq!(
        record_of(&document, 2).event,
        EventKind::Observation { value: -0.099 }
    );
    let counted: Vec<_> = outcome
        .report
        .observations
        .iter()
        .filter(|o| o.check == "minus_99_scored_as_a_value")
        .collect();
    assert_eq!(counted.len(), 1);
    assert_eq!(
        (counted[0].departures, counted[0].guide.as_str()),
        (1, "§4")
    );
    // Another negative is a value and no missing code.
    let other = measured
        .cell(2, "DV", "-98")
        .cell(2, "AVAL", "-98")
        .import();
    let counted = other
        .report
        .observations
        .iter()
        .find(|o| o.check == "minus_99_scored_as_a_value")
        .unwrap();
    assert_eq!(counted.departures, 0);
}

/// Every rule that reads the table names the section of the guide it reads; only a rule about
/// the request, the file or the binder names none.
#[test]
fn every_rule_of_the_table_names_its_guide_section() {
    use AdppkRule::*;
    for rule in RULES {
        let unsectioned = matches!(
            rule,
            RequestInvalid | SourceChanged | SourceMalformed | BindingRefused
        );
        assert_eq!(rule.guide().is_empty(), unsectioned, "{rule:?}");
        if rule.state().is_some() {
            assert!(
                rule.guide().starts_with("§3.2 "),
                "{rule:?}: {}",
                rule.guide()
            );
        }
    }
    // The rules that give a record name the variables that decide it.
    let named = |rule: AdppkRule, variables: &[&str]| {
        for variable in variables {
            assert!(
                rule.guide().contains(variable),
                "{rule:?}: {}",
                rule.guide()
            );
        }
    };
    named(DoseRecord, &["EVID", "MDV"]);
    named(ObservedRecord, &["DV", "MDV"]);
    named(MissingRecord, &["MDV"]);
    named(BelowLimitCensored, &["BLQFL", "ALLOQ"]);
    named(
        BelowLimitCensoredOverMissing,
        &["BLQFL", "ALLOQ", "Appendix A"],
    );
    named(AboveLimitCensored, &["ALQFL", "AULOQ"]);
    named(AboveLimitCensoredOverMissing, &["ALQFL", "AULOQ"]);
    named(ExcludedRecord, &["EXCLF", "EXCLFCOM"]);
    named(ExcludedOverQuantification, &["EXCLF", "§3.4"]);
}

/// The `single` source with a weight in grams measured on a dose row, on an observation row and,
/// scheduled and not done, on a third.
fn weighed() -> Case {
    Case::load("single")
        .column("WT", "")
        .column("WTDONE", "N")
        .cell(1, "WT", "71000")
        .cell(1, "WTDONE", "Y")
        .cell(2, "WT", "72500")
        .cell(2, "WTDONE", "Y")
        .cell(4, "WT", "ND")
        .cell(4, "WTDONE", "Y")
        .ask("/covariates/measured", json!([{
            "column": "WT",
            "declaration": {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.0},
                            "missingness": {"policy": "explicit_states", "states": ["not_done"]}},
            "missing_codes": {"ND": "not_done"},
            "unit_conversion": {"source_unit": "g", "canonical_unit": "kg", "factor": 0.001},
            "scheduled": {"column": "WTDONE", "mapping": {"true_values": ["Y"], "false_values": ["N"]}}
        }]))
}

/// A measurement taken on a row is a declared value read from that row, beside the row's own dose
/// or observation: it is bound converted, and it changes no other record.
#[test]
fn a_measurement_on_a_dose_or_an_observation_row_is_bound_beside_the_rows_own_record() {
    let plain = Case::load("single").bound();
    let outcome = weighed().import();
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));

    let measurements: Vec<(usize, &EventRecord)> = document
        .records
        .iter()
        .enumerate()
        .filter(|(_, r)| matches!(r.event, EventKind::CovariateMeasurement { .. }))
        .collect();
    // (row, time, value in kg, missing state)
    let stated = [
        (1, 0.0, Some(71.0), None),
        (2, 1.0, Some(72.5), None),
        (4, 12.0, None, Some("not_done")),
    ];
    assert_eq!(measurements.len(), stated.len());
    for ((index, record), (row, time, kilograms, state)) in measurements.iter().zip(stated) {
        let own = record_of(&document, row);
        assert_eq!(
            (
                record.source_row,
                record.time,
                &record.subject,
                record.order
            ),
            (row, time, &own.subject, own.order),
            "row {row}"
        );
        assert_eq!(record.endpoint, None, "row {row}");
        let EventKind::CovariateMeasurement {
            covariate,
            value,
            missing,
        } = &record.event
        else {
            unreachable!()
        };
        assert_eq!(covariate, "WT");
        assert_eq!(missing.as_deref(), state, "row {row}");
        match (value, kilograms) {
            (Some(bound), Some(kilograms)) => {
                assert!((bound - kilograms).abs() < 1e-12, "row {row}: {bound}")
            }
            (None, None) => {}
            other => panic!("row {row}: {other:?}"),
        }
        // Measured before the row's own event: it is placed ahead of it.
        let place = document
            .records
            .iter()
            .position(|r| std::ptr::eq(r, own))
            .unwrap();
        assert!(*index < place, "row {row}: {index} after {place}");
    }
    // The row of the dose still gives its dose, and that of the observation its observation.
    assert!(matches!(
        record_of(&document, 1).event,
        EventKind::Dose { .. }
    ));
    assert!(matches!(
        record_of(&document, 2).event,
        EventKind::Observation { .. }
    ));
    // Every other record is the one the source gives without the weight.
    let others: Vec<EventRecord> = document
        .records
        .iter()
        .filter(|r| !matches!(r.event, EventKind::CovariateMeasurement { .. }))
        .cloned()
        .collect();
    assert_eq!(others, plain.records);
}

/// The report traces a measurement to its row as a declared value, in its own state, and still
/// holds every row to one record of its own.
#[test]
fn a_measurement_is_reported_as_a_declared_value_and_each_row_keeps_one_record_of_its_own() {
    let plain = Case::load("single").import();
    let outcome = weighed().import();
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    let report = &outcome.report;
    assert_eq!(report.status, BindingReportStatus::Success);
    assert_eq!(report.assessment.semantic_binding, CheckOutcome::Passed);
    assert!(report.reconciliation.complete);
    assert_eq!(report.records.len(), document.records.len());

    let mut traced = Vec::new();
    for (index, record) in document.records.iter().enumerate() {
        let origin = &report.records[index];
        assert_eq!(origin.canonical_index, index);
        if matches!(record.event, EventKind::CovariateMeasurement { .. }) {
            assert_eq!(origin.origin, Origin::DeclaredValue, "record {index}");
            assert_eq!(origin.additional_dose, None);
            traced.push((origin.row, origin.state.as_str()));
            assert!(
                report.rows[origin.row].canonical_indices.contains(&index),
                "row {}",
                origin.row
            );
        }
    }
    assert_eq!(
        traced,
        [
            (1, "covariate_measured"),
            (2, "covariate_measured"),
            (4, "covariate_measurement_missing")
        ]
    );
    // Exactly one record of its own for every row, the three with a measurement included, and
    // it is the row's dose or observation.
    for row in &report.rows {
        let own: Vec<usize> = report
            .records
            .iter()
            .filter(|r| r.row == row.row && r.origin == Origin::Row)
            .map(|r| r.canonical_index)
            .collect();
        assert_eq!(own.len(), 1, "row {}", row.row);
        assert!(
            std::ptr::eq(&document.records[own[0]], record_of(&document, row.row)),
            "row {}",
            row.row
        );
    }
    let (counts, before) = (&report.reconciliation, &plain.report.reconciliation);
    let of = |counts: &BTreeMap<String, usize>, name: &str| counts.get(name).copied().unwrap_or(0);
    assert_eq!(counts.canonical_records, before.canonical_records + 3);
    assert_eq!(
        of(&counts.records_by_origin, "declared_value"),
        of(&before.records_by_origin, "declared_value") + 3
    );
    for origin in ["row", "additional_dose", "subject_frame"] {
        assert_eq!(
            of(&counts.records_by_origin, origin),
            of(&before.records_by_origin, origin),
            "{origin}"
        );
    }
    assert_eq!(of(&counts.records_by_origin, "row"), report.rows.len());
    // A measurement is no state of its row: the rows resolve as they did.
    assert_eq!(counts.rows_by_state, before.rows_by_state);
    assert_eq!(counts.rows_by_rule, before.rows_by_rule);
    assert_eq!(counts.source_rows, before.source_rows);
}

/// An interval whose end is the reading's own start is a point, and is read as one.
#[test]
fn an_interval_that_ends_where_it_starts_is_a_point() {
    let retained = |case: Case| {
        case.ask("/retained_columns/3", json!({"column": "ADTM"}))
            .ask("/retained_columns/4", json!({"column": "AENDTM"}))
    };
    let reading = retained(
        Case::load("single")
            .column("ADTM", ".")
            .column("AENDTM", "."),
    )
    .cell(2, "ADTM", "2021-03-02T08:58")
    .cell(2, "AENDTM", "2021-03-02T08:58");
    assert_eq!(
        reading.bound().records.len(),
        Case::load("single").bound().records.len()
    );
    let interval = reading.cell(2, "AENDTM", "2021-03-02T09:58");
    let refusal = only_refusal(&interval);
    assert_eq!(
        (refusal.rule, refusal.row),
        (AdppkRule::IntervalCollection, Some(2))
    );
}

/// A code declared both true and false is refused before any row, under the flag's own column.
#[test]
fn a_flag_whose_codes_contradict_each_other_refuses_the_request() {
    let both = json!({"true_values": ["1"], "false_values": ["1", "0"]});
    for (case, named) in [
        (
            Case::load("single").ask("/observations/missing_flag/codes", both.clone()),
            "missing_flag 'MDV'",
        ),
        (
            Case::load("single").ask(
                "/imputation_flags",
                json!([{"column": "EXCLF", "applies_to": "AVAL", "codes": both}]),
            ),
            "imputation flag 'EXCLF'",
        ),
    ] {
        let refusal = only_refusal(&case);
        assert_eq!(refusal.rule, AdppkRule::RequestInvalid);
        assert!(refusal.message.contains(named), "{}", refusal.message);
    }
}

#[test]
fn a_source_that_is_not_a_rectangular_text_table_is_malformed() {
    let case = Case::load("single");
    let request = serde_json::to_vec(&case.request).unwrap();
    let mut ragged = case.source();
    ragged.extend_from_slice(b"\nDEMO-101,DEMO-101-001");
    let mut not_text = b"\xff\xfe,".to_vec();
    not_text.extend(case.source());
    for (source, expect) in [
        (
            ragged,
            format!("malformed CSV at data row {}: ", case.rows.len()),
        ),
        (not_text, "malformed CSV header: ".to_string()),
    ] {
        let outcome = import_request_bytes(&request, &source, None);
        assert!(outcome.document.is_none());
        let [refusal] = outcome.report.refusals.as_slice() else {
            panic!("one refusal: {:#?}", outcome.report.refusals);
        };
        assert_eq!(refusal.rule, AdppkRule::SourceMalformed);
        assert!(refusal.message.starts_with(&expect), "{}", refusal.message);
    }
}

/// The single cohort with subject 1's last row (data row 5, 24 h) made a reset-then-dose row, and
/// the request reading `EVID = 4` so (issue #495).
fn reset_then_dose() -> Case {
    let mut case = Case::load("single")
        .ask("/events/codes/4", json!("reset_then_dose"))
        .ask("/resets", json!({"to": "zero"}))
        .ask(
            "/event_order/sequence",
            json!(["observation", "reset", "dose"]),
        );
    // The row carries what the cohort's dose rows do.
    let dose = case.rows[1].clone();
    for column in [
        "EVID", "MDV", "DV", "AVAL", "AVALU", "USTRESC", "ALLOQ", "AULOQ", "BLQFL", "BLQFN",
        "ALQFL", "ALQFN", "PARAMCD", "AMT", "ROUTE",
    ] {
        let place = case.place(column);
        case.rows[5][place] = dose[place].clone();
    }
    case.cell(5, "EVID", "4")
}

#[test]
fn a_reset_then_dose_row_imports_as_a_reset_and_its_dose_and_a_reset_row_as_a_reset() {
    let case = reset_then_dose();
    let outcome = case.import();
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    assert_eq!(
        document.resets,
        Some(mantra_data::ResetDeclaration {
            to: mantra_data::ResetTarget::Zero
        })
    );
    // Two records of data row 5 at 24 h, the reset first: the sequence puts a reset second of
    // three kinds (order 10000), and its dose takes the next order.
    let own: Vec<(&str, f64, Option<i32>)> = document
        .records
        .iter()
        .filter(|record| record.source_row == 5)
        .filter_map(|record| match record.event {
            EventKind::Reset { .. } => Some(("reset", record.time, record.order)),
            EventKind::Dose { .. } => Some(("dose", record.time, record.order)),
            _ => None,
        })
        .collect();
    assert_eq!(
        own,
        [("reset", 24.0, Some(10_000)), ("dose", 24.0, Some(10_001))]
    );
    let audit = &outcome.report.rows[5];
    assert_eq!(audit.rule, Some(AdppkRule::ResetThenDoseRecord));
    assert_eq!(audit.state, Some(ResolvedState::ResetThenDose));
    assert_eq!(audit.canonical_indices.len(), 2);
    // The resolved profile is an ordinary one: it replays to the same events.
    let resolved = outcome.report.resolved.as_ref().unwrap();
    assert_eq!(
        resolved.profile.resets.map(|declared| declared.to),
        Some(mantra_data::ResetTarget::Zero)
    );

    // The same row as a reset alone carries no dose field.
    let reset = case
        .clone()
        .ask("/events/codes/3", json!("reset"))
        .cell(5, "EVID", "3");
    let refused = refusals_at(&reset, 5);
    assert_eq!(refused.len(), 1, "{refused:?}");
    assert_eq!(refused[0].0, AdppkRule::DoseFieldOnReset);
    assert!(refused[0].1.contains("AMT is '100' on a reset row"));
    let reset = reset.cell(5, "AMT", ".").cell(5, "ROUTE", "");
    let outcome = reset.import();
    let document = outcome
        .document
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    let kinds: Vec<bool> = document
        .records
        .iter()
        .filter(|record| record.source_row == 5)
        .map(|record| matches!(record.event, EventKind::Reset { .. }))
        .collect();
    assert_eq!(kinds, [true]);
    assert_eq!(outcome.report.rows[5].rule, Some(AdppkRule::ResetRecord));
}

#[test]
fn a_reset_class_needs_its_meaning_and_what_only_an_observation_carries_is_refused_on_it() {
    let case = reset_then_dose();
    let silent = case.clone().unask("", "resets").import();
    let said = &silent.report.refusals[0];
    assert_eq!(said.rule, AdppkRule::RequestInvalid);
    assert!(said.message.contains("`resets.to`"), "{}", said.message);
    let unused = Case::load("single")
        .ask("/resets", json!({"to": "declared_initial"}))
        .import();
    assert!(
        unused.report.refusals[0]
            .message
            .contains("maps no reset or reset_then_dose class"),
        "{:?}",
        unused.report.refusals
    );
    // An observed value on the row is refused as on a dose row.
    let valued = case.cell(5, "DV", "625").cell(5, "AVAL", "625");
    let refused = refusals_at(&valued, 5);
    assert!(
        refused
            .iter()
            .any(|(rule, _)| *rule == AdppkRule::ValueOnDose),
        "{refused:?}"
    );
}

/// The single cohort whose dose rows are the 12-hourly regimen at steady state (issue #495).
fn at_steady_state() -> Case {
    let mut case = Case::load("single")
        .column("II", ".")
        .unask("", "inactive_columns")
        .ask(
            "/dosing/steady_state",
            json!({
                "column": "SS",
                "interval": "II",
                "codes": {"1": "replace", "2": "add"}
            }),
        );
    let (evid, ss, ii) = (case.place("EVID"), case.place("SS"), case.place("II"));
    for row in case.rows.iter_mut().filter(|row| row[evid] == "1") {
        row[ss] = "1".into();
        row[ii] = "12".into();
    }
    case
}

/// A steady-state dose row imports as the periodic state of its regimen and then its own dose. An
/// import that kept the dose alone, gave the state another interval or counted the row twice
/// fails here.
#[test]
fn a_steady_state_dose_row_imports_as_its_regimens_state_and_its_dose() {
    use mantra_types::steady_state::SteadyStateMode;
    let case = at_steady_state();
    let outcome = case.import();
    let document = outcome
        .document
        .clone()
        .unwrap_or_else(|| panic!("{:#?}", outcome.report.refusals));
    let own: Vec<&EventRecord> = document
        .records
        .iter()
        .filter(|record| record.source_row == 1)
        .collect();
    let [state, dose] = own.as_slice() else {
        panic!("a state and a dose: {own:#?}");
    };
    let EventKind::Reset {
        compartments,
        steady_state: Some(regimen),
        ..
    } = &state.event
    else {
        panic!("{state:?}");
    };
    assert!(compartments.is_empty());
    assert_eq!(regimen.mode, SteadyStateMode::Replace);
    assert_eq!(
        (regimen.amount, regimen.interval),
        (Some(100.0), Some(12.0))
    );
    assert_eq!(regimen.administration, DoseAdministration::Extravascular);
    assert_eq!(regimen.history, None);
    assert!(matches!(
        dose.event,
        EventKind::Dose {
            amount: Some(100.0),
            ..
        }
    ));
    assert_eq!((state.time, dose.time), (0.0, 0.0));
    assert!(state.order < dose.order, "{own:#?}");
    // The row is one dose row with two records, and the profile it resolved to replays them.
    let audit = &outcome.report.rows[1];
    assert_eq!(audit.state, Some(ResolvedState::Dose));
    assert_eq!(audit.canonical_indices.len(), 2);
    let resolved = outcome.report.resolved.as_ref().unwrap();
    assert!(resolved.profile.steady_state.is_some());

    // Everything but the states is what the cohort's own import gives.
    let without = Case::load("single").bound();
    let rest: Vec<EventKind> = document
        .records
        .iter()
        .filter(|record| !matches!(record.event, EventKind::Reset { .. }))
        .map(|record| record.event.clone())
        .collect();
    let expected: Vec<EventKind> = without.records.iter().map(|r| r.event.clone()).collect();
    assert_eq!(rest, expected);
}

/// What the source says of a steady state and the request does not map is refused, on its row.
#[test]
fn a_steady_state_code_the_request_does_not_read_is_refused() {
    let case = at_steady_state();
    // A code outside the map, and a regimen with no interval.
    for (column, value, says) in [
        ("SS", "3", "`steady_state.codes` does not map it"),
        ("II", ".", "needs a positive II"),
    ] {
        let outcome = case.clone().cell(1, column, value).import();
        assert!(outcome.document.is_none(), "{column} = {value}");
        let said = format!("{:?}", outcome.report.refusals);
        assert!(said.contains(says), "{column} = {value}: {said}");
    }
    // On an observation row the code has no dose to belong to.
    let misplaced = case.clone().cell(2, "SS", "1").import();
    assert!(misplaced.document.is_none());
    // One row has one interval, whichever of its two readers names it.
    let two = case
        .column("II2", ".")
        .ask(
            "/dosing/additional",
            json!({"count": "ADDL", "interval": "II2"}),
        )
        .column("ADDL", ".")
        .import();
    let said = &two.report.refusals[0];
    assert_eq!(said.rule, AdppkRule::RequestInvalid);
    assert!(
        said.message.contains("one dosing interval"),
        "{}",
        said.message
    );
}
