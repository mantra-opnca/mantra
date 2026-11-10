//! A declared record selection (issue #87, `docs/vpc.md`, "Selecting records"): its problems by
//! name, the note it prints, and records left out by their reason, a record before every dose
//! among them.

mod support;

use mantra_predictive_check::selection::{
    apply, CovariateCondition, DoseNumber, LeftOut, LeftOutReason, RecordSelection,
    SelectionRecord, TimeWindow,
};
use mantra_predictive_check::vpc::XVariable;
use serde_json::json;
use support::{observed, population_of};

#[test]
fn every_problem_of_a_selection_is_named_under_its_prefix() {
    let selection = RecordSelection {
        time: Some(TimeWindow {
            on: XVariable::Time,
            from: Some(f64::NAN),
            to: Some(f64::INFINITY),
        }),
        doses: Some(DoseNumber::Last),
        covariates: vec![
            CovariateCondition::Range {
                covariate: "WT".into(),
                from: None,
                to: None,
            },
            CovariateCondition::Range {
                covariate: "WT".into(),
                from: Some(80.0),
                to: Some(60.0),
            },
            CovariateCondition::Range {
                covariate: "AGE".into(),
                from: Some(f64::NEG_INFINITY),
                to: None,
            },
            CovariateCondition::Levels {
                covariate: "ARM".into(),
                levels: vec![],
            },
        ],
    };
    assert_eq!(
        selection.problems("s"),
        vec![
            "s.time.from: not a finite time",
            "s.time.to: not a finite time",
            "s.covariates[0]: declare `from`, `to` or both",
            "s.covariates[1]: `WT` is named twice",
            "s.covariates[1]: `from` 80 is not below `to` 60",
            "s.covariates[2]: bounds must be finite",
            "s.covariates[3].levels: one or more",
        ]
    );
    let backwards = RecordSelection {
        time: Some(TimeWindow {
            on: XVariable::TimeAfterDose,
            from: Some(4.0),
            to: Some(2.0),
        }),
        ..Default::default()
    };
    assert_eq!(
        backwards.problems("select"),
        vec!["select.time: `from` 4 is after `to` 2"]
    );
    assert!(backwards.reads_record_times());
    assert!(!RecordSelection::default().reads_record_times());
}

#[test]
fn the_note_names_each_reason_and_its_count() {
    let record = SelectionRecord {
        records: 10,
        kept: 4,
        subjects: 3,
        kept_subjects: 2,
        left_out: vec![
            LeftOut {
                reason: LeftOutReason::DoseNumber,
                records: 2,
                subjects: 0,
            },
            LeftOut {
                reason: LeftOutReason::TimeWindow,
                records: 3,
                subjects: 1,
            },
            LeftOut {
                reason: LeftOutReason::BeforeFirstDose,
                records: 1,
                subjects: 0,
            },
        ],
    };
    assert_eq!(
        record.note(),
        "declared selection: 4 of 10 records (2 of 3 subjects) compared; left out 2 by dose number, \
         3 by time window, 1 by preceding every dose"
    );
    let all = SelectionRecord {
        left_out: vec![],
        kept: 10,
        kept_subjects: 3,
        ..record
    };
    assert_eq!(
        all.note(),
        "declared selection: 10 of 10 records (3 of 3 subjects) compared"
    );
}

/// One subject dosed at 2 and 10, with records at 1 (before every dose), 3, 9 and 11.
fn design() -> (
    mantra_data::SegmentedPopulation,
    Vec<mantra_predictive_check::records::CheckRecord>,
) {
    let mut records = vec![
        json!({"subject": "a", "time": 0.0, "order": null, "source_row": 0,
        "kind": "covariate_value", "covariate": "WT", "value": 70.0}),
    ];
    let mut checks = Vec::new();
    for (row, (time, kind)) in (1..).zip([
        (1.0, "observation"),
        (2.0, "dose"),
        (3.0, "observation"),
        (9.0, "observation"),
        (10.0, "dose"),
        (11.0, "observation"),
    ]) {
        records.push(if kind == "dose" {
            json!({"subject": "a", "time": time, "order": 0, "source_row": row, "kind": "dose",
                "administration": "extravascular", "amount": 10.0})
        } else {
            checks.push(observed("a", row, "DV", time, 1.0));
            json!({"subject": "a", "time": time, "order": null, "source_row": row,
                "kind": "observation", "value": 1.0})
        });
    }
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0,
            "upper": 400.0}, "missingness": {"policy": "forbidden"}}],
        "records": records,
    });
    (population_of(&document), checks)
}

#[test]
fn a_window_on_time_after_dose_leaves_out_a_record_before_every_dose_by_that_reason() {
    let (population, records) = design();
    let selection = RecordSelection {
        time: Some(TimeWindow {
            on: XVariable::TimeAfterDose,
            from: None,
            to: Some(2.0),
        }),
        ..Default::default()
    };
    let (kept, record) = apply(&selection, &population, "DV", records).unwrap();
    // Times after dose: none (before), 1, 7, 1.
    let times: Vec<f64> = kept.iter().map(|r| r.time).collect();
    assert_eq!(times, vec![3.0, 11.0]);
    assert_eq!(
        record.left_out,
        vec![
            LeftOut {
                reason: LeftOutReason::TimeWindow,
                records: 1,
                subjects: 0
            },
            LeftOut {
                reason: LeftOutReason::BeforeFirstDose,
                records: 1,
                subjects: 0
            },
        ]
    );
    // Dose number 0 is the records before the first dose; an open range keeps every later one.
    let (population, records) = design();
    let before = RecordSelection {
        doses: Some(DoseNumber::Range {
            from: 0,
            to: Some(0),
        }),
        ..Default::default()
    };
    let (kept, _) = apply(&before, &population, "DV", records.clone()).unwrap();
    assert_eq!(kept.iter().map(|r| r.time).collect::<Vec<_>>(), vec![1.0]);
    let later = RecordSelection {
        doses: Some(DoseNumber::Range { from: 2, to: None }),
        ..Default::default()
    };
    let (kept, _) = apply(&later, &population, "DV", records).unwrap();
    assert_eq!(kept.iter().map(|r| r.time).collect::<Vec<_>>(), vec![11.0]);
}

#[test]
fn a_range_on_an_undeclared_covariate_is_refused_by_name() {
    let (population, records) = design();
    let selection = RecordSelection {
        covariates: vec![CovariateCondition::Range {
            covariate: "AGE".into(),
            from: Some(18.0),
            to: None,
        }],
        ..Default::default()
    };
    assert_eq!(
        apply(&selection, &population, "DV", records).unwrap_err(),
        "subject a has no baseline value of `AGE`: a selection reads a declared covariate, never an inferred one"
    );
}
