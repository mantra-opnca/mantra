//! The ADPPK import (issue #428) against events written by hand, its refusals one edit at a time,
//! and the invariances a layout must not break. The fixtures are the synthetic tables of
//! `validation/adppk_binding`.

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
    CanonicalEventDocument, EventKind,
};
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
                AdppkEventClass::Observation => assert_ne!(state, Some(ResolvedState::Dose)),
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
