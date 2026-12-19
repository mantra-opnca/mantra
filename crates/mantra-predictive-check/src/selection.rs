//! A declared record selection (issue #87, `docs/vpc.md`, "Selecting records"): which of the
//! design's records a check compares, by a time window, the dose a record follows and baseline
//! covariate levels. The selection reads only the design (record times, dose times, covariates),
//! never an observed value, so it leaves the same records on the observed side and in every
//! replicate: selecting on the observations would compare a subset chosen by its outcome with
//! simulations that were not. Every record left out is counted by its reason.

use crate::records::{dose_times, CheckRecord, RecordKey};
use crate::vpc::XVariable;
use mantra_data::{SegmentedPopulation, SubjectEvents};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The records a check compares; every part is optional and the parts combine (a record is kept
/// where it meets each part declared).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordSelection {
    /// A window of time, or of time after the most recent dose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<TimeWindow>,
    /// The doses whose records are kept, by the number of the most recent dose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doses: Option<DoseNumber>,
    /// Baseline covariate conditions, each met by the subjects kept.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<CovariateCondition>,
}

/// `[from, to]` on the time axis named, both ends included; either end may be left open.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimeWindow {
    /// The axis the window is on: `time`, or `time_after_dose`, on which a record before every
    /// dose is left out.
    pub on: XVariable,
    /// The window's start, included; absent, the window is open below. `from` or `to` is
    /// required.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<f64>,
    /// The window's end, included; absent, the window is open above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<f64>,
}

/// A record's dose number is the number of distinct dose times at or before it (doses at one
/// time are one dose); a record before the first dose has number 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DoseNumber {
    /// Numbers `from` to `to`, both included; `to` left open keeps every later dose.
    Range {
        /// The first dose number kept (0 keeps the records before the first dose).
        from: usize,
        /// The last dose number kept, included; absent, every later dose is kept.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to: Option<usize>,
    },
    /// The records after each subject's last dose.
    Last,
}

/// A subject's baseline value of a covariate: one of the listed levels of a categorical
/// covariate, or `[from, to)` of a numeric one. A subject with no baseline value is refused by
/// name, never left out unannounced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CovariateCondition {
    /// The subjects whose categorical baseline value is one of `levels`.
    Levels {
        /// The categorical baseline covariate read; one condition per covariate.
        covariate: String,
        /// The levels kept, one or more; a level no subject has is refused by name.
        levels: Vec<String>,
    },
    /// The subjects whose numeric baseline value lies in `[from, to)`.
    Range {
        /// The numeric baseline covariate read; one condition per covariate.
        covariate: String,
        /// The lower bound, included; absent, open below. `from` or `to` is required.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        from: Option<f64>,
        /// The upper bound, excluded; absent, open above.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to: Option<f64>,
    },
}

impl CovariateCondition {
    pub(crate) fn covariate(&self) -> &str {
        match self {
            Self::Levels { covariate, .. } | Self::Range { covariate, .. } => covariate,
        }
    }
}

/// Why a record was left out. A record failing several parts is counted under the first in this
/// order: covariate, dose number, time window.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum LeftOutReason {
    Covariate,
    DoseNumber,
    /// Outside the time window.
    TimeWindow,
    /// A window on time after dose, and the record precedes every dose.
    BeforeFirstDose,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LeftOut {
    pub reason: LeftOutReason,
    pub records: usize,
    /// Subjects with no record left.
    pub subjects: usize,
}

/// What a selection kept and left out, recorded on the summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelectionRecord {
    /// The design's records of the endpoint before the selection.
    pub records: usize,
    pub kept: usize,
    pub subjects: usize,
    pub kept_subjects: usize,
    pub left_out: Vec<LeftOut>,
}

impl SelectionRecord {
    /// The note a summary and its figure print.
    pub fn note(&self) -> String {
        let reasons: Vec<String> = self
            .left_out
            .iter()
            .map(|l| {
                format!(
                    "{} by {}",
                    l.records,
                    match l.reason {
                        LeftOutReason::Covariate => "covariate",
                        LeftOutReason::DoseNumber => "dose number",
                        LeftOutReason::TimeWindow => "time window",
                        LeftOutReason::BeforeFirstDose => "preceding every dose",
                    }
                )
            })
            .collect();
        format!(
            "declared selection: {} of {} records ({} of {} subjects) compared{}",
            self.kept,
            self.records,
            self.kept_subjects,
            self.subjects,
            if reasons.is_empty() {
                String::new()
            } else {
                format!("; left out {}", reasons.join(", "))
            }
        )
    }
}

impl RecordSelection {
    pub fn problems(&self, prefix: &str) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(w) = &self.time {
            for (name, v) in [("from", w.from), ("to", w.to)] {
                if v.is_some_and(|v| !v.is_finite()) {
                    out.push(format!("{prefix}.time.{name}: not a finite time"));
                }
            }
            if w.from.is_none() && w.to.is_none() {
                out.push(format!("{prefix}.time: declare `from`, `to` or both"));
            }
            if let (Some(a), Some(b)) = (w.from, w.to) {
                if a > b {
                    out.push(format!("{prefix}.time: `from` {a} is after `to` {b}"));
                }
            }
        }
        if let Some(DoseNumber::Range { from, to: Some(to) }) = self.doses {
            if from > to {
                out.push(format!("{prefix}.doses: `from` {from} is after `to` {to}"));
            }
        }
        let mut seen = BTreeSet::new();
        for (i, c) in self.covariates.iter().enumerate() {
            if !seen.insert(c.covariate()) {
                out.push(format!(
                    "{prefix}.covariates[{i}]: `{}` is named twice",
                    c.covariate()
                ));
            }
            match c {
                CovariateCondition::Levels { levels, .. } if levels.is_empty() => {
                    out.push(format!("{prefix}.covariates[{i}].levels: one or more"))
                }
                CovariateCondition::Range { from, to, .. } => {
                    if from.is_none() && to.is_none() {
                        out.push(format!(
                            "{prefix}.covariates[{i}]: declare `from`, `to` or both"
                        ));
                    }
                    if [from, to].iter().any(|v| v.is_some_and(|v| !v.is_finite())) {
                        out.push(format!("{prefix}.covariates[{i}]: bounds must be finite"));
                    }
                    if let (Some(a), Some(b)) = (from, to) {
                        if a >= b {
                            out.push(format!(
                                "{prefix}.covariates[{i}]: `from` {a} is not below `to` {b}"
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Whether the selection reads record times or doses, which a check of event times refuses:
    /// an event record's time is its outcome.
    pub fn reads_record_times(&self) -> bool {
        self.time.is_some() || self.doses.is_some()
    }
}

fn subject_passes(c: &CovariateCondition, subject: &SubjectEvents) -> Result<bool, String> {
    let categorical = mantra_engine::covariates::resolve_subject_categorical_covariates(subject);
    let level = categorical
        .iter()
        .find(|(k, _)| k.0 == c.covariate())
        .map(|(_, v)| v.to_string());
    match c {
        CovariateCondition::Levels { covariate, levels } => {
            let Some(level) = level else {
                let numeric = mantra_engine::covariates::resolve_subject_covariates(subject);
                return Err(if numeric.iter().any(|(k, _)| k.0 == *covariate) {
                    format!("`{covariate}` is numeric: select it by a range, not by levels")
                } else {
                    format!(
                        "subject {} has no baseline value of `{covariate}`: a selection reads a declared \
                         covariate, never an inferred one",
                        subject.subject.0
                    )
                });
            };
            Ok(levels.contains(&level))
        }
        CovariateCondition::Range {
            covariate,
            from,
            to,
        } => {
            if level.is_some() {
                return Err(format!(
                    "`{covariate}` is a categorical covariate: select it by levels, not by a range"
                ));
            }
            let numeric = mantra_engine::covariates::resolve_subject_covariates(subject);
            let Some(value) = numeric
                .iter()
                .find(|(k, _)| k.0 == *covariate)
                .map(|(_, v)| *v)
            else {
                return Err(format!(
                    "subject {} has no baseline value of `{covariate}`: a selection reads a declared \
                     covariate, never an inferred one",
                    subject.subject.0
                ));
            };
            Ok(from.is_none_or(|a| value >= a) && to.is_none_or(|b| value < b))
        }
    }
}

/// Distinct dose times, ascending.
fn distinct_doses(subject: &SubjectEvents) -> Vec<f64> {
    let mut doses = dose_times(subject);
    doses.dedup();
    doses
}

/// The records of `records` that `selection` keeps (in their order), and the record of it. Only
/// the records of `endpoint` are selected and counted; another endpoint's records pass through,
/// since the check reads none of them. Every covariate level a `levels` condition names must
/// occur in the population: a misspelt level would otherwise leave every record out unremarked.
pub fn apply(
    selection: &RecordSelection,
    population: &SegmentedPopulation,
    endpoint: &str,
    records: Vec<CheckRecord>,
) -> Result<(Vec<CheckRecord>, SelectionRecord), String> {
    apply_to(selection, population, &[endpoint.to_string()], records)
}

/// [`apply`] to the records of several endpoints at once (an event-defined check reads each
/// endpoint its rules name); the records of any other endpoint pass through uncounted.
pub fn apply_to(
    selection: &RecordSelection,
    population: &SegmentedPopulation,
    endpoints: &[String],
    records: Vec<CheckRecord>,
) -> Result<(Vec<CheckRecord>, SelectionRecord), String> {
    let mut seen_levels: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    let mut reason_of: BTreeMap<RecordKey, LeftOutReason> = BTreeMap::new();
    let mut subject_reason: BTreeMap<String, Option<LeftOutReason>> = BTreeMap::new();
    let mut doses_of: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for subject in &population.subjects {
        let mut reason = None;
        for c in &selection.covariates {
            if let CovariateCondition::Levels { covariate, .. } = c {
                let levels =
                    mantra_engine::covariates::resolve_subject_categorical_covariates(subject);
                if let Some((_, v)) = levels.iter().find(|(k, _)| k.0 == *covariate) {
                    seen_levels
                        .entry(covariate.as_str())
                        .or_default()
                        .insert(v.to_string());
                }
            }
            if !subject_passes(c, subject)? && reason.is_none() {
                reason = Some(LeftOutReason::Covariate);
            }
        }
        subject_reason.insert(subject.subject.0.clone(), reason);
        doses_of.insert(subject.subject.0.clone(), distinct_doses(subject));
    }
    for c in &selection.covariates {
        if let CovariateCondition::Levels { covariate, levels } = c {
            let present = seen_levels
                .get(covariate.as_str())
                .cloned()
                .unwrap_or_default();
            let absent: Vec<&String> = levels.iter().filter(|l| !present.contains(*l)).collect();
            if !absent.is_empty() {
                return Err(format!(
                    "no subject has `{covariate}` at {} (the data hold {})",
                    absent
                        .iter()
                        .map(|l| format!("`{l}`"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    present
                        .iter()
                        .map(|l| format!("`{l}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
    }
    let of_endpoint = |r: &CheckRecord| endpoints.contains(&r.endpoint);
    let total = records.iter().filter(|r| of_endpoint(r)).count();
    let subjects: BTreeSet<&str> = records
        .iter()
        .filter(|r| of_endpoint(r))
        .map(|r| r.subject.as_str())
        .collect();
    let subjects = subjects.len();
    let mut kept = Vec::with_capacity(records.len());
    for r in records {
        if !of_endpoint(&r) {
            kept.push(r);
            continue;
        }
        let reason = subject_reason
            .get(&r.subject)
            .copied()
            .flatten()
            .or_else(|| {
                let doses = &doses_of[&r.subject];
                let number = doses.partition_point(|d| *d <= r.time);
                let dose_ok = match selection.doses {
                    None => true,
                    Some(DoseNumber::Range { from, to }) => {
                        number >= from && to.is_none_or(|to| number <= to)
                    }
                    Some(DoseNumber::Last) => number > 0 && number == doses.len(),
                };
                if !dose_ok {
                    return Some(LeftOutReason::DoseNumber);
                }
                let w = selection.time?;
                let x = match w.on {
                    XVariable::Time => r.time,
                    XVariable::TimeAfterDose => match number {
                        0 => return Some(LeftOutReason::BeforeFirstDose),
                        n => r.time - doses[n - 1],
                    },
                };
                (w.from.is_some_and(|a| x < a) || w.to.is_some_and(|b| x > b))
                    .then_some(LeftOutReason::TimeWindow)
            });
        match reason {
            None => kept.push(r),
            Some(reason) => {
                reason_of.insert(r.key(), reason);
            }
        }
    }
    let kept_subjects: BTreeSet<&str> = kept
        .iter()
        .filter(|r| of_endpoint(r))
        .map(|r| r.subject.as_str())
        .collect();
    let mut left_out: BTreeMap<LeftOutReason, (usize, BTreeSet<&str>)> = BTreeMap::new();
    for (key, reason) in &reason_of {
        let entry = left_out.entry(*reason).or_default();
        entry.0 += 1;
        if !kept_subjects.contains(key.0.as_str()) {
            entry.1.insert(key.0.as_str());
        }
    }
    let record = SelectionRecord {
        records: total,
        kept: kept.iter().filter(|r| of_endpoint(r)).count(),
        subjects,
        kept_subjects: kept_subjects.len(),
        left_out: left_out
            .into_iter()
            .map(|(reason, (records, subjects))| LeftOut {
                reason,
                records,
                subjects: subjects.len(),
            })
            .collect(),
    };
    if record.kept == 0 {
        return Err(format!(
            "the declared selection leaves no record of the {total} it was given: {}",
            record.note()
        ));
    }
    Ok((kept, record))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_engine::PredictionRecordState;

    /// Two subjects on study A and B, weights 60 and 80; doses at 0 (twice, one dose) and 24;
    /// samples at 0, 1, 23, 24, 30.
    fn population() -> SegmentedPopulation {
        let mut records = Vec::new();
        let mut row = 0;
        for (subject, study, wt) in [("a", "A", 60.0), ("b", "B", 80.0)] {
            let mut push = |value: serde_json::Value| {
                let mut v = value;
                v["subject"] = subject.into();
                v["source_row"] = row.into();
                v["order"] = row.into();
                records.push(v);
                row += 1;
            };
            push(
                serde_json::json!({"time": 0.0, "order": null, "kind": "covariate_value", "covariate": "STUDY", "value": study}),
            );
            push(
                serde_json::json!({"time": 0.0, "order": null, "kind": "covariate_value", "covariate": "WT", "value": wt}),
            );
            for t in [0.0, 0.0, 24.0] {
                push(
                    serde_json::json!({"time": t, "order": 0, "kind": "dose", "administration": "extravascular", "amount": 10.0}),
                );
            }
            for t in [0.0, 1.0, 23.0, 24.0, 30.0] {
                push(
                    serde_json::json!({"time": t, "order": null, "kind": "observation", "value": 1.0}),
                );
            }
        }
        let doc = serde_json::json!({
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": [
                {"id": "STUDY", "value": {"type": "categorical", "levels": ["A", "B"]}, "missingness": {"policy": "forbidden"}},
                {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0}, "missingness": {"policy": "forbidden"}}
            ],
            "records": records,
        });
        let bytes = serde_json::to_vec(&doc).unwrap();
        mantra_data::compile_event_document(
            &mantra_data::load_event_document(&bytes).unwrap().document,
        )
        .unwrap()
    }

    fn records() -> Vec<CheckRecord> {
        let mut out = Vec::new();
        for (subject, first_row) in [("a", 5), ("b", 15)] {
            for (i, t) in [0.0, 1.0, 23.0, 24.0, 30.0].into_iter().enumerate() {
                for endpoint in ["DV", "OTHER"] {
                    out.push(CheckRecord {
                        subject: subject.into(),
                        source_row: first_row + i,
                        endpoint: endpoint.into(),
                        time: t,
                        pred: Some(1.0),
                        state: PredictionRecordState::Observed,
                        value: Some(1.0),
                        lloq: None,
                        uloq: None,
                    });
                }
            }
        }
        out
    }

    fn kept_times(selection: &RecordSelection) -> (Vec<(String, f64)>, SelectionRecord) {
        let (kept, record) = apply(selection, &population(), "DV", records()).unwrap();
        (
            kept.into_iter()
                .filter(|r| r.endpoint == "DV")
                .map(|r| (r.subject, r.time))
                .collect(),
            record,
        )
    }

    fn left(record: &SelectionRecord) -> Vec<(LeftOutReason, usize)> {
        record
            .left_out
            .iter()
            .map(|l| (l.reason, l.records))
            .collect()
    }

    #[test]
    fn doses_at_one_time_are_one_dose_and_a_record_at_a_dose_time_follows_it() {
        let only_first = RecordSelection {
            doses: Some(DoseNumber::Range {
                from: 1,
                to: Some(1),
            }),
            ..Default::default()
        };
        let (kept, record) = kept_times(&only_first);
        // The record at 0 follows the first dose; 24 and 30 follow the second (the duplicate
        // dose at 0 is not a second dose).
        let times: Vec<f64> = kept
            .iter()
            .filter(|(s, _)| s == "a")
            .map(|(_, t)| *t)
            .collect();
        assert_eq!(times, vec![0.0, 1.0, 23.0]);
        assert_eq!(left(&record), vec![(LeftOutReason::DoseNumber, 4)]);
        let last = RecordSelection {
            doses: Some(DoseNumber::Last),
            ..Default::default()
        };
        let (kept, _) = kept_times(&last);
        let times: Vec<f64> = kept
            .iter()
            .filter(|(s, _)| s == "a")
            .map(|(_, t)| *t)
            .collect();
        assert_eq!(times, vec![24.0, 30.0]);
    }

    #[test]
    fn a_window_on_time_after_dose_reads_the_most_recent_dose() {
        let window = RecordSelection {
            time: Some(TimeWindow {
                on: XVariable::TimeAfterDose,
                from: Some(0.5),
                to: Some(6.0),
            }),
            ..Default::default()
        };
        let (kept, record) = kept_times(&window);
        // Time after dose: 0, 1, 23, 0, 6.
        let times: Vec<f64> = kept
            .iter()
            .filter(|(s, _)| s == "a")
            .map(|(_, t)| *t)
            .collect();
        assert_eq!(times, vec![1.0, 30.0]);
        assert_eq!(left(&record), vec![(LeftOutReason::TimeWindow, 6)]);
        assert_eq!((record.records, record.kept, record.subjects), (10, 4, 2));
    }

    #[test]
    fn covariate_conditions_select_subjects_and_are_counted_first() {
        let selection = RecordSelection {
            doses: Some(DoseNumber::Last),
            covariates: vec![CovariateCondition::Levels {
                covariate: "STUDY".into(),
                levels: vec!["A".into()],
            }],
            ..Default::default()
        };
        let (kept, record) = kept_times(&selection);
        assert!(kept.iter().all(|(s, _)| s == "a"));
        // Subject b's five records count under the covariate, not the dose number.
        assert_eq!(
            left(&record),
            vec![
                (LeftOutReason::Covariate, 5),
                (LeftOutReason::DoseNumber, 3)
            ]
        );
        assert_eq!(record.left_out[0].subjects, 1);
        assert_eq!(record.kept_subjects, 1);
        let heavy = RecordSelection {
            covariates: vec![CovariateCondition::Range {
                covariate: "WT".into(),
                from: Some(70.0),
                to: None,
            }],
            ..Default::default()
        };
        let (kept, _) = kept_times(&heavy);
        assert!(kept.iter().all(|(s, _)| s == "b") && kept.len() == 5);
    }

    #[test]
    fn another_endpoints_records_pass_through_uncounted() {
        let selection = RecordSelection {
            doses: Some(DoseNumber::Last),
            ..Default::default()
        };
        let (kept, record) = apply(&selection, &population(), "DV", records()).unwrap();
        assert_eq!(kept.iter().filter(|r| r.endpoint == "OTHER").count(), 10);
        assert_eq!((record.records, record.kept), (10, 4));
    }

    #[test]
    fn a_misread_covariate_is_refused_by_name() {
        let refused = |c: CovariateCondition| {
            apply(
                &RecordSelection {
                    covariates: vec![c],
                    ..Default::default()
                },
                &population(),
                "DV",
                records(),
            )
            .unwrap_err()
        };
        let absent = refused(CovariateCondition::Levels {
            covariate: "STUDY".into(),
            levels: vec!["C".into()],
        });
        assert!(absent.contains("no subject has `STUDY` at `C`"), "{absent}");
        let numeric = refused(CovariateCondition::Levels {
            covariate: "WT".into(),
            levels: vec!["60".into()],
        });
        assert!(numeric.contains("`WT` is numeric"), "{numeric}");
        let categorical = refused(CovariateCondition::Range {
            covariate: "STUDY".into(),
            from: Some(1.0),
            to: None,
        });
        assert!(
            categorical.contains("is a categorical covariate"),
            "{categorical}"
        );
        let undeclared = refused(CovariateCondition::Levels {
            covariate: "SITE".into(),
            levels: vec!["1".into()],
        });
        assert!(
            undeclared.contains("no baseline value of `SITE`"),
            "{undeclared}"
        );
    }

    #[test]
    fn a_selection_that_leaves_nothing_is_refused() {
        let error = apply(
            &RecordSelection {
                time: Some(TimeWindow {
                    on: XVariable::Time,
                    from: Some(100.0),
                    to: None,
                }),
                ..Default::default()
            },
            &population(),
            "DV",
            records(),
        )
        .unwrap_err();
        assert!(error.contains("leaves no record"), "{error}");
    }

    #[test]
    fn a_selection_on_observed_values_is_not_a_field() {
        let error = serde_json::from_str::<RecordSelection>(r#"{"value": {"from": 1.0}}"#)
            .unwrap_err()
            .to_string();
        assert!(error.contains("unknown field `value`"), "{error}");
    }
}
