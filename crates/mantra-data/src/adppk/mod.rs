//! CDISC ADPPK import (issue #428, `docs/adppk-import.md`).
//!
//! An [`AdppkImportRequest`] declares every reading of a CSV laid out after ADPPK. It expands once
//! into an ordinary [`DataBindingProfile`](crate::DataBindingProfile) and a normalization plan,
//! each row's state is decided by one total table ([`state::resolve`]), and the normalized table
//! is bound by [`bind_csv_with_definitions`] unchanged. There is no second binder: replaying the
//! normalized table with the resolved profile gives the same events.
//!
//! An import is all or nothing. Every refusal is collected with its row, cells and rule, and a
//! refused import returns its report and no events.

mod columns;
mod expand;
pub mod report;
pub mod request;
mod rows;
pub mod rules;
pub mod state;
mod table;

pub use report::AdppkImportReport;
pub use request::{AdppkEventClass, AdppkImportRequest};
pub use rules::{AdppkRule, RULES};

use crate::{
    bind_csv_with_definitions, canonical_hash, event_state, failed_outcome, semantic_fingerprint,
    sha256, BindingReportStatus, CanonicalEventDocument, CensoringDirection, DataBindingProfile,
    DataBindingReport, EventKind,
};
use columns::{obligation, Obligation, KNOWN_PAIRS};
use mantra_types::unit_definitions::{ResolvedUnitDefinitions, UnitDefinitions};
use report::*;
use request::*;
use state::ResolvedState;
use std::collections::{BTreeMap, BTreeSet};
use table::{whole, Table};

pub const ADPPK_IMPORT_SCHEMA: &str = "mantra.adppk-import/v1alpha1";
pub const ADPPK_IMPORT_REPORT_SCHEMA: &str = "mantra.adppk-import-report/v1alpha1";
/// The one revision of MANTRA's reading of the guide.
pub const ADPPK_PROFILE_REVISION: u32 = 1;

/// Everything one import gives. The document, the resolved profile and the normalized table are
/// all present or all absent; the two reports are always written.
#[derive(Debug, Clone, PartialEq)]
pub struct AdppkImportOutcome {
    pub document: Option<CanonicalEventDocument>,
    pub binding_report: DataBindingReport,
    pub report: AdppkImportReport,
    pub resolved_profile: Option<DataBindingProfile>,
    /// The table the binder read, as CSV.
    pub normalized: Option<Vec<u8>>,
}

/// What a column is read as.
struct Roles {
    /// Column to (role, disposition, whether the role answers a structural column's obligation).
    by_column: BTreeMap<String, Vec<(String, Disposition, bool)>>,
}

impl Roles {
    fn of(request: &AdppkImportRequest) -> Self {
        let mut roles = Self {
            by_column: BTreeMap::new(),
        };
        use Disposition::{Bound, Checked, Inactive, Retained};
        let mut add = |column: &str, role: &str, disposition: Disposition, answers: bool| {
            roles.by_column.entry(column.to_owned()).or_default().push((
                role.to_owned(),
                disposition,
                answers,
            ));
        };
        let identity = &request.identity;
        let study = match identity.key {
            SubjectKey::Subject { .. } => Checked,
            SubjectKey::StudyAndSubject { .. } => Bound,
        };
        add(&identity.study, "study", study, true);
        add(&identity.subject, "subject", Bound, true);
        if let Some(column) = &identity.subject_numeric {
            add(column, "numeric subject", Checked, true);
        }
        if let Some(column) = &identity.record_sequence {
            add(column, "record sequence", Retained, true);
        }
        match &request.time {
            TimeDeclaration::Elapsed {
                column, nominal, ..
            } => {
                add(column, "event time", Bound, true);
                if let Some(nominal) = nominal {
                    add(&nominal.column, "nominal time", Bound, true);
                }
            }
            TimeDeclaration::Timestamp {
                column, calendar, ..
            } => {
                add(column, "event time", Bound, true);
                add(&calendar.origin_column, "time origin", Bound, true);
            }
        }
        add(&request.events.column, "event class", Bound, true);
        if let EventOrder::Column { column } = &request.event_order {
            add(column, "event order", Bound, true);
        }
        if let Some(analytes) = &request.analytes {
            add(&analytes.column, "analyte", Bound, true);
        }
        let o = &request.observations;
        add(&o.value, "observed value", Bound, true);
        if let Some(copy) = &o.copy {
            add(&copy.column, "copy of the observed value", Checked, true);
        }
        add(&o.missing_flag.column, "missing flag", Bound, true);
        for (side, rule) in [("below", &o.below_limit), ("above", &o.above_limit)] {
            for rule in rule.iter() {
                for flag in &rule.flags {
                    add(&flag.column, &format!("{side}-limit flag"), Bound, true);
                }
                if let Some(limit) = &rule.limit {
                    add(limit, &format!("{side} limit"), Bound, true);
                }
            }
        }
        if let Some(rule) = &o.exclusion {
            add(&rule.flag.column, "exclusion flag", Bound, true);
            add(&rule.reason, "exclusion reason", Bound, true);
        }
        let d = &request.dosing;
        add(&d.amount, "dose amount", Bound, true);
        match &d.infusion {
            None => {}
            Some(InfusionDeclaration::Duration { column, check }) => {
                add(column, "infusion duration", Bound, true);
                if let Some(check) = check {
                    add(&check.column, "infusion rate", Checked, true);
                }
            }
            Some(InfusionDeclaration::Rate { column, check }) => {
                add(column, "infusion rate", Bound, true);
                if let Some(check) = check {
                    add(&check.column, "infusion duration", Checked, true);
                }
            }
        }
        if let RouteDeclaration::Column { column, .. } = &d.route {
            add(column, "route", Bound, true);
        }
        if let Some(additional) = &d.additional {
            add(&additional.count, "additional doses", Bound, true);
            add(&additional.interval, "dosing interval", Bound, true);
        }
        if let Some(steady) = &d.steady_state {
            add(&steady.column, "steady state", Bound, true);
            if d.additional.is_none() {
                add(&steady.interval, "dosing interval", Bound, true);
            }
        }
        let units = &request.units;
        for (unit, role) in [
            (Some(&units.time), "time unit"),
            (Some(&units.amount), "amount unit"),
            (units.rate.as_ref(), "rate unit"),
        ] {
            if let Some(UnitStatement::Column { column, .. }) = unit.map(|unit| &unit.stated) {
                add(column, role, Checked, true);
            }
        }
        if let ObservationUnits::Column { column, .. } = &units.observation {
            add(column, "observation unit", Bound, true);
        }
        let c = &request.covariates;
        for b in &c.invariant {
            add(&b.column, "covariate", Bound, false);
        }
        for b in &c.series {
            add(&b.column, "series", Bound, false);
        }
        for b in &c.measured {
            add(&b.column, "covariate measurement", Bound, false);
            if let Some(schedule) = &b.scheduled {
                add(&schedule.column, "measurement schedule", Bound, false);
            }
        }
        for b in &c.dose_tags {
            add(&b.column, "dose tag", Bound, false);
        }
        for b in &c.record_values {
            add(&b.column, "record value", Bound, false);
        }
        for pair in &request.code_pairs {
            add(&pair.character, "code pair", Checked, false);
            add(&pair.numeric, "code pair", Checked, false);
        }
        for column in &request.inactive_columns {
            add(&column.column, "declared inactive", Inactive, true);
        }
        for column in &request.retained_columns {
            add(&column.column, "retained", Retained, false);
        }
        for flag in &request.imputation_flags {
            add(
                &flag.column,
                "imputation flag",
                Retained,
                flag.column.eq_ignore_ascii_case("DTYPE"),
            );
        }
        roles
    }

    /// Refuses a named column the source lacks, and a source column that needs a role it was not
    /// given.
    fn check(&self, table: &Table, request: &AdppkImportRequest) -> Vec<Refusal> {
        let mut refusals: Vec<Refusal> = self
            .by_column
            .iter()
            .filter(|(column, _)| !table.has(column))
            .map(|(column, roles)| {
                whole(
                    AdppkRule::ColumnAbsent,
                    format!(
                        "the request reads '{column}' as {}, and the source has no such column",
                        roles[0].0
                    ),
                )
            })
            .collect();
        let calendar = matches!(request.time, TimeDeclaration::Timestamp { .. });
        for header in &table.headers {
            let Some(needs) = obligation(header) else {
                continue;
            };
            // A timestamp gives the event time in place of the elapsed column and its unit.
            let elapsed = ["AFRLT", "RLTU"].contains(&header.to_ascii_uppercase().as_str());
            let needs = if calendar && elapsed {
                Obligation::RoleOrRetained
            } else {
                needs
            };
            let roles = self.by_column.get(header);
            let message = match needs {
                Obligation::Role if !roles.is_some_and(|r| r.iter().any(|(_, _, a)| *a)) => {
                    "it decides what a record is, so it needs a role; retaining it unread is not one"
                }
                Obligation::RoleOrRetained if roles.is_none() => {
                    "give it a role, or list it under retained_columns"
                }
                Obligation::Role | Obligation::RoleOrRetained => continue,
            };
            refusals.push(whole(
                AdppkRule::ColumnUndeclared,
                format!(
                    "the source has '{header}' and the request does not say what it is: {message}"
                ),
            ));
        }
        refusals
    }

    fn dispositions(&self, table: &Table) -> Vec<ColumnDisposition> {
        table
            .headers
            .iter()
            .map(|header| {
                let roles = self.by_column.get(header);
                ColumnDisposition {
                    column: header.clone(),
                    disposition: roles
                        .into_iter()
                        .flatten()
                        .map(|(_, disposition, _)| *disposition)
                        .min()
                        .unwrap_or(Disposition::Unbound),
                    roles: roles
                        .into_iter()
                        .flatten()
                        .map(|(role, _, _)| role.clone())
                        .collect(),
                }
            })
            .collect()
    }
}

/// Holds each code pair to one-to-one, comparing cells as text.
fn check_pairs(
    table: &Table,
    request: &AdppkImportRequest,
    refusals: &mut Vec<Refusal>,
) -> Vec<CodePairAudit> {
    let subject_scope = match request.identity.key {
        SubjectKey::Subject { .. } => PairScope::Dataset,
        SubjectKey::StudyAndSubject { .. } => PairScope::Study,
    };
    let mut pairs = request.code_pairs.clone();
    let mut add = |character: &str, numeric: &str, scope: PairScope| {
        if !pairs
            .iter()
            .any(|p| p.character == character && p.numeric == numeric)
        {
            pairs.push(CodePair {
                character: character.into(),
                numeric: numeric.into(),
                scope,
            });
        }
    };
    if let Some(numeric) = &request.identity.subject_numeric {
        add(&request.identity.subject, numeric, subject_scope);
    }
    for (character, numeric) in KNOWN_PAIRS {
        if let (Some(character), Some(numeric)) = (table.spelled(character), table.spelled(numeric))
        {
            let scope = if character == request.identity.subject {
                subject_scope
            } else {
                PairScope::Dataset
            };
            add(character, numeric, scope);
        }
    }
    let mut audits = Vec::new();
    for pair in pairs {
        let mut forward: BTreeMap<(String, String), (String, usize)> = BTreeMap::new();
        let mut backward: BTreeMap<(String, String), (String, usize)> = BTreeMap::new();
        let mut reported = BTreeSet::new();
        for row in 0..table.rows.len() {
            let text = |column: &str| table.cell(row, column).trim().to_owned();
            let (character, numeric) = (text(&pair.character), text(&pair.numeric));
            let blank =
                |text: &str| text.is_empty() || request.missing_tokens.iter().any(|t| t == text);
            if blank(&character) && blank(&numeric) {
                continue;
            }
            let study = match pair.scope {
                PairScope::Dataset => String::new(),
                PairScope::Study => text(&request.identity.study),
            };
            let mut conflict = None;
            if blank(&character) || blank(&numeric) {
                conflict = Some("one of the two is blank".to_owned());
            } else {
                for (map, from, to) in [
                    (&mut forward, &character, &numeric),
                    (&mut backward, &numeric, &character),
                ] {
                    let (first, at) = map
                        .entry((study.clone(), from.clone()))
                        .or_insert_with(|| (to.clone(), row));
                    if first != to {
                        conflict = Some(format!(
                            "'{from}' is '{first}' at data row {at} and '{to}' here"
                        ));
                    }
                }
            }
            if let Some(conflict) = conflict {
                // One refusal per distinct disagreement, at its first row.
                if reported.insert((study, character.clone(), numeric.clone())) {
                    refusals.push(Refusal {
                        row: Some(row),
                        record_sequence: request.identity.record_sequence.as_deref().map(&text),
                        cells: BTreeMap::from([
                            (
                                pair.character.clone(),
                                table.cell(row, &pair.character).into(),
                            ),
                            (pair.numeric.clone(), table.cell(row, &pair.numeric).into()),
                        ]),
                        ..whole(
                            AdppkRule::CodePairNotOneToOne,
                            format!("{} and {}: {conflict}", pair.character, pair.numeric),
                        )
                    });
                }
            }
        }
        let mut by_study: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
        for ((study, character), (numeric, _)) in forward {
            by_study
                .entry(study)
                .or_default()
                .insert(character, numeric);
        }
        if reported.is_empty() {
            audits.extend(by_study.into_iter().map(|(study, mapping)| CodePairAudit {
                character: pair.character.clone(),
                numeric: pair.numeric.clone(),
                study: Some(study).filter(|study| !study.is_empty()),
                mapping,
            }));
        }
    }
    audits
}

/// The subjects, refusing one spelled two ways or made of two identities.
fn check_subjects(
    table: &Table,
    request: &AdppkImportRequest,
    rows: &[RowAudit],
    refusals: &mut Vec<Refusal>,
) -> Vec<SubjectAudit> {
    let identity = &request.identity;
    let quoted = |row: usize, rule: AdppkRule, message: String| Refusal {
        row: Some(row),
        record_sequence: rows[row].record_sequence.clone(),
        cells: [&identity.study, &identity.subject]
            .into_iter()
            .map(|column| (column.clone(), table.cell(row, column).to_owned()))
            .collect(),
        ..whole(rule, message)
    };
    let mut spellings: BTreeMap<(&str, &str), &str> = BTreeMap::new();
    let mut subjects: BTreeMap<String, SubjectAudit> = BTreeMap::new();
    let mut identities: BTreeMap<String, BTreeSet<(String, String)>> = BTreeMap::new();
    for row in rows.iter().filter(|row| !row.subject.is_empty()) {
        for (column, raw) in [
            (identity.study.as_str(), row.study.as_str()),
            (identity.subject.as_str(), row.source_subject.as_str()),
        ] {
            let first = *spellings.entry((column, raw.trim())).or_insert(raw);
            if first != raw {
                refusals.push(quoted(
                    row.row,
                    AdppkRule::SubjectSpelledTwoWays,
                    format!("{column} is '{raw}' here and '{first}' on an earlier row"),
                ));
            }
        }
        let (study, id) = (
            row.study.trim().to_owned(),
            row.source_subject.trim().to_owned(),
        );
        let seen = identities.entry(row.subject.clone()).or_default();
        let shared = match &identity.key {
            SubjectKey::Subject {
                shared_across_studies,
            } => shared_across_studies.contains(&id),
            SubjectKey::StudyAndSubject { .. } => false,
        };
        let known = seen.len();
        if seen.insert((study.clone(), id.clone())) && known > 0 && !shared {
            let (other_study, other_id) = seen
                .iter()
                .find(|pair| **pair != (study.clone(), id.clone()))
                .cloned()
                .unwrap_or_default();
            refusals.push(quoted(
                row.row,
                AdppkRule::SubjectCollision,
                format!(
                    "subject '{}' is '{id}' of study '{study}' and '{other_id}' of study \
'{other_study}'; key subjects by study, or declare one person under \
identity.key.shared_across_studies",
                    row.subject
                ),
            ));
        }
        let subject = subjects
            .entry(row.subject.clone())
            .or_insert_with(|| SubjectAudit {
                subject: row.subject.clone(),
                studies: Vec::new(),
                source_identifiers: Vec::new(),
                numeric_identifiers: Vec::new(),
                rows: 0,
            });
        subject.rows += 1;
        let numeric = identity
            .subject_numeric
            .as_deref()
            .map(|column| table.cell(row.row, column).trim().to_owned());
        for (list, value) in [
            (&mut subject.studies, Some(study)),
            (&mut subject.source_identifiers, Some(id)),
            (&mut subject.numeric_identifiers, numeric),
        ] {
            if let Some(value) = value.filter(|value| !list.contains(value)) {
                list.push(value);
            }
        }
    }
    subjects.into_values().collect()
}

/// Without an analyte mapping, the analyte columns must name one analyte.
fn check_single_analyte(table: &Table, request: &AdppkImportRequest, refusals: &mut Vec<Refusal>) {
    if request.analytes.is_some() {
        return;
    }
    for name in ["DVID", "DVIDN", "PARAMCD", "PARAMN", "PARAM"] {
        let Some(column) = table.spelled(name) else {
            continue;
        };
        let codes: BTreeSet<&str> = (0..table.rows.len())
            .filter(|row| {
                request
                    .events
                    .codes
                    .get(table.cell(*row, &request.events.column).trim())
                    == Some(&AdppkEventClass::Observation)
            })
            .map(|row| table.cell(row, column).trim())
            .collect();
        if codes.len() > 1 {
            refusals.push(whole(
                AdppkRule::SeveralAnalytesUndeclared,
                format!(
                    "{column} holds {} on observation rows; declare analytes",
                    codes.into_iter().collect::<Vec<_>>().join(", ")
                ),
            ));
            return;
        }
    }
}

/// What the guide says of the columns that no record depends on.
fn guide_observations(
    table: &Table,
    request: &AdppkImportRequest,
    rows: &[RowAudit],
    doses_marked_observed: usize,
    sentinel_values_kept: usize,
) -> Vec<GuideObservation> {
    let mut found = Vec::new();
    let mut note = |check: &str, guide: &str, departures: usize, message: &str| {
        found.push(GuideObservation {
            check: check.into(),
            guide: guide.into(),
            departures,
            message: message.into(),
        });
    };
    note(
        "missing_flag_on_dose_rows",
        "§3.2 MDV",
        doses_marked_observed,
        "dose rows whose missing-value flag is not raised",
    );
    let annotated = rows
        .iter()
        .filter(|row| {
            row.normalizations
                .contains(&rules::AdppkNormalization::DoseAnnotationDropped)
        })
        .count();
    note(
        "dose_fields_on_dose_rows_only",
        "§3.2 AMT",
        annotated,
        "observation rows that repeat a dose field",
    );
    let mut by_subject: BTreeMap<&str, Vec<&RowAudit>> = BTreeMap::new();
    for row in rows.iter().filter(|row| !row.subject.is_empty()) {
        by_subject.entry(&row.subject).or_default().push(row);
    }
    let undosed = by_subject
        .values()
        .filter(|rows| {
            rows.iter().all(|row| {
                !matches!(
                    row.state,
                    Some(ResolvedState::Dose | ResolvedState::ResetThenDose)
                )
            })
        })
        .count();
    note(
        "every_subject_dosed",
        "§2",
        undosed,
        "subjects with no dose record",
    );
    if request.identity.record_sequence.is_some() {
        let unordered = by_subject
            .values()
            .filter(|rows| {
                rows.iter().enumerate().any(|(place, row)| {
                    row.record_sequence.as_deref() != Some((place + 1).to_string().as_str())
                })
            })
            .count();
        note(
            "record_sequence_from_one",
            "§3.2 RECSEQ",
            unordered,
            "subjects whose record sequence does not count 1, 2, ... down the file",
        );
    }
    if let TimeDeclaration::Elapsed { column, .. } = &request.time {
        let late = by_subject
            .values()
            .filter(|rows| {
                rows.iter()
                    .filter(|row| {
                        matches!(
                            row.state,
                            Some(ResolvedState::Dose | ResolvedState::ResetThenDose)
                        )
                    })
                    .filter_map(|row| table.cell(row.row, column).trim().parse::<f64>().ok())
                    .min_by(f64::total_cmp)
                    .is_some_and(|first| first != 0.0)
            })
            .count();
        note(
            "first_dose_at_time_zero",
            "§3.2 AFRLT",
            late,
            "subjects whose first dose is not at elapsed time 0",
        );
    }
    if request.observations.negative_values == NegativeValues::Measured {
        note(
            "minus_99_scored_as_a_value",
            "§4",
            sentinel_values_kept,
            "observed values of exactly -99, scored as measured by declaration",
        );
    }
    found
}

/// Whether a bound record is what the state table said its row is.
fn agrees(state: ResolvedState, event: &EventKind) -> bool {
    match (state, event) {
        (
            ResolvedState::Dose,
            EventKind::Dose { .. }
            | EventKind::Reset {
                steady_state: Some(_),
                ..
            },
        )
        | (ResolvedState::Reset, EventKind::Reset { .. })
        | (ResolvedState::ResetThenDose, EventKind::Reset { .. } | EventKind::Dose { .. })
        | (ResolvedState::Observation, EventKind::Observation { .. })
        | (ResolvedState::MissingObservation, EventKind::MissingObservation)
        | (ResolvedState::ExcludedObservation, EventKind::ExcludedObservation { .. }) => true,
        (
            ResolvedState::LeftCensoredObservation,
            EventKind::CensoredObservation { direction, .. },
        ) => *direction == CensoringDirection::Left,
        (
            ResolvedState::RightCensoredObservation,
            EventKind::CensoredObservation { direction, .. },
        ) => *direction == CensoringDirection::Right,
        _ => false,
    }
}

/// Traces every bound record to its row, and holds each row to exactly one record of its own, in
/// the state the table gave it.
fn reconcile(
    document: &CanonicalEventDocument,
    binding: &DataBindingReport,
    rows: &mut [RowAudit],
) -> Result<Vec<RecordOrigin>, String> {
    let repeats: BTreeMap<usize, (usize, usize)> = binding
        .dose_expansion
        .iter()
        .map(|entry| (entry.record_row, (entry.source_row, entry.addl_index)))
        .collect();
    let mut own = vec![0usize; rows.len()];
    let mut origins = Vec::with_capacity(document.records.len());
    for (canonical_index, record) in document.records.iter().enumerate() {
        let (row, additional_dose) = match repeats.get(&record.source_row) {
            Some((row, index)) => (*row, Some(*index)),
            None => (record.source_row, None),
        };
        // A bound measurement names its covariate in the event and has no endpoint. An observation
        // whose endpoint has a measured covariate's id is no row's own record either, so its row
        // is refused below.
        let measured = matches!(record.event, EventKind::CovariateMeasurement { .. })
            || record.endpoint.as_ref().is_some_and(|endpoint| {
                document
                    .measured_covariates
                    .iter()
                    .any(|declared| declared.id == endpoint.0)
            });
        let origin = if additional_dose.is_some() {
            Origin::AdditionalDose
        } else if record.event.is_state_start() || record.event.is_calendar_origin() {
            Origin::SubjectFrame
        } else if matches!(
            record.event,
            EventKind::Dose { .. } | EventKind::Reset { .. }
        ) || (record.event.is_observation() && !measured)
        {
            Origin::Row
        } else {
            Origin::DeclaredValue
        };
        let audit = rows
            .get_mut(row)
            .ok_or_else(|| format!("bound record {canonical_index} names no source row"))?;
        audit.canonical_indices.push(canonical_index);
        // A steady-state row's reset comes with its dose, which is the record counted.
        let steady = matches!(
            record.event,
            EventKind::Reset {
                steady_state: Some(_),
                ..
            }
        );
        if origin == Origin::Row && !steady {
            own[row] += 1;
        }
        if matches!(origin, Origin::Row | Origin::AdditionalDose)
            && !audit
                .state
                .is_some_and(|state| agrees(state, &record.event))
        {
            return Err(format!(
                "data row {row} resolved to {:?} and was bound as {}",
                audit.state,
                event_state(&record.event)
            ));
        }
        origins.push(RecordOrigin {
            canonical_index,
            row,
            state: event_state(&record.event).into(),
            origin,
            additional_dose,
        });
    }
    // A reset-then-dose row is two records of its own, the reset and the dose (issue #495).
    let expected = |row: usize| match rows[row].state {
        Some(ResolvedState::ResetThenDose) => 2,
        _ => 1,
    };
    match own
        .iter()
        .enumerate()
        .position(|(row, count)| *count != expected(row))
    {
        Some(row) => Err(format!(
            "data row {row} gave {} records of its own",
            own[row]
        )),
        None => Ok(origins),
    }
}

/// The name a serde enum is written under, for a count's key.
fn key<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default()
}

fn count(keys: impl Iterator<Item = String>) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for key in keys {
        *counts.entry(key).or_insert(0) += 1;
    }
    counts
}

/// The data row a binding message names.
fn named_row(message: &str) -> Option<usize> {
    let rest = message.split("data row ").nth(1)?;
    rest.split(|c: char| !c.is_ascii_digit())
        .next()?
        .parse()
        .ok()
}

fn blank_report(request: Option<&AdppkImportRequest>, source: &[u8]) -> AdppkImportReport {
    AdppkImportReport {
        schema_version: ADPPK_IMPORT_REPORT_SCHEMA.into(),
        status: BindingReportStatus::Failed,
        request: request.map(|r| r.id.clone()).unwrap_or_default(),
        profile_revision: ADPPK_PROFILE_REVISION,
        source_standard: request.map(|r| r.source_standard.clone()),
        assessment: Assessment {
            supported_profile: CheckOutcome::Failed,
            semantic_binding: CheckOutcome::NotReached,
            adam_conformance: CheckOutcome::NotEvaluated,
        },
        digests: ImportDigests {
            source: sha256(source),
            ..ImportDigests::default()
        },
        source: SourceSummary {
            dataset: request
                .map(|r| r.source.dataset.clone())
                .unwrap_or_default(),
            metadata: request
                .map(|r| r.source.metadata.clone())
                .unwrap_or_default(),
            ..SourceSummary::default()
        },
        refusals: Vec::new(),
        resolved: None,
        observations: Vec::new(),
        columns: Vec::new(),
        code_pairs: Vec::new(),
        subjects: Vec::new(),
        rows: Vec::new(),
        records: Vec::new(),
        reconciliation: Reconciliation::default(),
    }
}

/// A refused import: its reports, and nothing that could be mistaken for a bound document.
fn refused(
    mut report: AdppkImportReport,
    binding: Option<DataBindingReport>,
    refusals: Vec<Refusal>,
) -> AdppkImportOutcome {
    report.refusals = refusals;
    // Refusals by row, those of the request and the file first.
    report.refusals.sort_by_key(|refusal| refusal.row);
    let refused_rows: BTreeSet<usize> = report.refusals.iter().filter_map(|r| r.row).collect();
    for row in &mut report.rows {
        if refused_rows.contains(&row.row) {
            row.state = None;
        }
        row.canonical_indices.clear();
    }
    summarize(&mut report);
    let binding = binding.unwrap_or_else(|| {
        let first = &report.refusals[0];
        let at = first
            .row
            .map_or(String::new(), |row| format!("data row {row}: "));
        failed_outcome(
            report.digests.resolved_profile.clone().unwrap_or_default(),
            report.digests.source.clone(),
            report.source.rows,
            format!(
                "ADPPK import refused by {} rule(s); first: {at}{} ({})",
                report.refusals.len(),
                first.message,
                first.rule.id()
            ),
        )
        .report
    });
    report.digests.binding_report = canonical_hash(&binding).unwrap_or_default();
    AdppkImportOutcome {
        document: None,
        binding_report: binding,
        report,
        resolved_profile: None,
        normalized: None,
    }
}

fn summarize(report: &mut AdppkImportReport) {
    report.reconciliation = Reconciliation {
        source_rows: report.source.rows,
        rows_by_state: count(
            report
                .rows
                .iter()
                .map(|row| row.state.map_or("refused".into(), |state| key(&state))),
        ),
        rows_by_rule: count(
            report
                .rows
                .iter()
                .filter_map(|row| row.rule.map(|rule| rule.id().to_owned())),
        ),
        canonical_records: report.records.len(),
        records_by_origin: count(report.records.iter().map(|record| key(&record.origin))),
        normalizations: count(
            report
                .rows
                .iter()
                .flat_map(|row| row.normalizations.iter().map(key)),
        ),
        complete: report.status == BindingReportStatus::Success,
    };
}

/// Imports a source under a parsed request.
pub fn import(
    request: &AdppkImportRequest,
    source: &[u8],
    unit_definitions: Option<&UnitDefinitions>,
) -> AdppkImportOutcome {
    let mut report = blank_report(Some(request), source);
    report.digests.request = canonical_hash(request).unwrap_or_default();
    let invalid = |message: String| vec![whole(AdppkRule::RequestInvalid, message)];
    let definitions = match ResolvedUnitDefinitions::from_optional(unit_definitions) {
        Ok(definitions) => definitions,
        Err(error) => return refused(report, None, invalid(error.to_string())),
    };
    report.digests.unit_definitions = definitions.digest().map(str::to_owned);
    let (profile, plan) = match request.expand(&definitions) {
        Ok(expanded) => expanded,
        Err(message) => return refused(report, None, invalid(message)),
    };
    report.digests.resolved_profile = canonical_hash(&profile).ok();
    report.digests.normalization_plan = canonical_hash(&plan).ok();
    report.resolved = Some(ResolvedImport {
        profile: profile.clone(),
        normalization: plan.clone(),
    });
    if let Some(expected) = &request.source.digest {
        if *expected != report.digests.source {
            let message = format!(
                "the request was written for source {expected}, and this one is {}",
                report.digests.source
            );
            return refused(report, None, vec![whole(AdppkRule::SourceChanged, message)]);
        }
    }
    let table = match Table::read(source) {
        Ok(table) => table,
        Err(refusal) => return refused(report, None, vec![refusal]),
    };
    report.source.rows = table.rows.len();
    report.source.columns = table.headers.len();
    let roles = Roles::of(request);
    report.columns = roles.dispositions(&table);
    let mut refusals = roles.check(&table, request);
    if !refusals.is_empty() {
        return refused(report, None, refusals);
    }
    check_single_analyte(&table, request, &mut refusals);
    report.code_pairs = check_pairs(&table, request, &mut refusals);
    let mut pass = rows::read_rows(&table, request, &plan);
    refusals.append(&mut pass.refusals);
    report.subjects = check_subjects(&table, request, &pass.audits, &mut refusals);
    report.rows = pass.audits;
    report.observations = guide_observations(
        &table,
        request,
        &report.rows,
        pass.doses_marked_observed,
        pass.sentinel_values_kept,
    );
    if !refusals.is_empty() {
        return refused(report, None, refusals);
    }

    let normalized = match write_table(&plan, &pass.normalized) {
        Ok(bytes) => bytes,
        Err(message) => {
            return refused(
                report,
                None,
                vec![whole(AdppkRule::BindingRefused, message)],
            )
        }
    };
    report.assessment.supported_profile = CheckOutcome::Passed;
    report.digests.normalized_table = Some(sha256(&normalized));
    let outcome = bind_csv_with_definitions(&profile, &normalized, unit_definitions);
    let binding = outcome.report;
    let checked = match outcome.document {
        None => Err(binding
            .diagnostics
            .first()
            .map(|diagnostic| diagnostic.message.clone())
            .unwrap_or_else(|| "the binding gave no document".into())),
        Some(document) => reconcile(&document, &binding, &mut report.rows).and_then(|origins| {
            let digest = canonical_hash(&document).map_err(|e| e.to_string())?;
            let fingerprint = semantic_fingerprint(&document).map_err(|e| e.to_string())?;
            Ok((document, origins, digest, fingerprint))
        }),
    };
    match checked {
        Err(message) => {
            report.assessment.semantic_binding = CheckOutcome::Failed;
            let refusal = Refusal {
                row: named_row(&message),
                ..whole(AdppkRule::BindingRefused, message)
            };
            // A binding that succeeded and did not reconcile is not reported as one.
            let failed = (binding.status == BindingReportStatus::Failed).then_some(binding);
            refused(report, failed, vec![refusal])
        }
        Ok((document, origins, digest, fingerprint)) => {
            report.assessment.semantic_binding = CheckOutcome::Passed;
            report.status = BindingReportStatus::Success;
            report.records = origins;
            report.digests.events = Some(digest);
            report.digests.semantic_event_fingerprint = Some(fingerprint);
            report.digests.binding_report = canonical_hash(&binding).unwrap_or_default();
            summarize(&mut report);
            AdppkImportOutcome {
                document: Some(document),
                binding_report: binding,
                report,
                resolved_profile: Some(profile),
                normalized: Some(normalized),
            }
        }
    }
}

fn write_table(plan: &NormalizationPlan, rows: &[Vec<String>]) -> Result<Vec<u8>, String> {
    let mut writer = csv::Writer::from_writer(Vec::new());
    writer
        .write_record(plan.columns.iter().map(|column| &column.name))
        .map_err(|e| e.to_string())?;
    for row in rows {
        writer.write_record(row).map_err(|e| e.to_string())?;
    }
    writer.into_inner().map_err(|e| e.to_string())
}

/// Imports a source under a request as written, reporting a request that does not parse as every
/// other refusal is reported.
pub fn import_request_bytes(
    request: &[u8],
    source: &[u8],
    unit_definitions: Option<&UnitDefinitions>,
) -> AdppkImportOutcome {
    match serde_json::from_slice::<AdppkImportRequest>(request) {
        Ok(request) => import(&request, source, unit_definitions),
        Err(error) => {
            let mut report = blank_report(None, source);
            report.digests.request = sha256(request);
            refused(
                report,
                None,
                vec![whole(
                    AdppkRule::RequestInvalid,
                    format!("malformed ADPPK import request: {error}"),
                )],
            )
        }
    }
}
