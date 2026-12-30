//! What a binding profile says of another tool's dosing codes (issue #495, decisions 6 to 15 of
//! `docs/reset-steady-state-conventions.md`): `SS` rows, `RATE = -1` and `-2`, a cell text that
//! means missing, and the named, versioned sets of them.
//!
//! A set is shorthand for declarations a profile could have written itself. [`expanded`] writes
//! them, the binder then reads only those, and the report shows them. A set is never a default,
//! and [`suggestion`] only prints what would accept a cell, never applies it.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use mantra_types::steady_state::{SteadyStateHistory, SteadyStateMode, SteadyStateRegimen};
use mantra_types::{MantraError, Result};

use crate::{
    execution_order, BindingColumns, BindingRowClass, DataBindingProfile, EventKind, EventRecord,
    ResetDeclaration, ResetTarget,
};

/// What a code of the steady-state column says of a dose row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SteadyStateCode {
    /// An ordinary dose row (NONMEM's `SS = 0`, and what a blank cell is).
    None,
    /// The state becomes the regimen's steady state, and what earlier doses left running or
    /// pending is cancelled (`SS = 1`).
    Replace,
    /// The regimen's steady state is added to the state in force (`SS = 2`); linear systems only.
    Add,
    /// `replace`, where the source's tool started its solver from the state in force (`SS = 3`).
    /// The starting guess is not a meaning and is not kept; the binding report says so.
    ReplaceFromCurrent,
}

impl SteadyStateCode {
    pub(crate) fn mode(self) -> Option<SteadyStateMode> {
        match self {
            Self::None => None,
            Self::Replace | Self::ReplaceFromCurrent => Some(SteadyStateMode::Replace),
            Self::Add => Some(SteadyStateMode::Add),
        }
    }
}

/// How `columns.ss` is read (issue #495). A row it marks binds to two records, the steady-state
/// reset and the row's own dose at the next order; a constant infusion (`AMT` blank or zero,
/// `RATE` positive, `II` blank or zero) to the reset alone, because it ends at the row's time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SteadyStateBinding {
    /// Source code to its reading. Nonempty; a code that is not mapped fails the binding.
    pub codes: BTreeMap<String, SteadyStateCode>,
    /// `held_at_record` where every value the implied doses would read (a covariate, a clock, an
    /// occasion effect) held at its value on the row for the whole history before it. Absent, a
    /// model that reads one refuses the events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<SteadyStateHistory>,
}

/// What a code of the `RATE` column says the model gives of an infusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelInfusionQuantity {
    /// The infusion's rate (NONMEM's `RATE = -1`).
    #[serde(rename = "model_rate")]
    Rate,
    /// Its duration (`RATE = -2`).
    #[serde(rename = "model_duration")]
    Duration,
}

/// A dose record whose source says that the model gives its infusion's rate or duration (issue
/// #495). Written by a binding with `rate_codes`, and checked where the events meet a model: one
/// that does not give the quantity would read the record as a bolus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelInfusion {
    /// The dose record's own source row.
    pub source_row: usize,
    pub gives: ModelInfusionQuantity,
}

/// The first published set: NONMEM's event codes, `.` as missing, and `RATE = -1` and `-2`.
pub const NONMEM_CODES_V1: &str = "nonmem-codes/v1";

/// The declarations a named set stands for, as the binding report shows them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConventionExpansion {
    pub set: String,
    pub event_codes: BTreeMap<String, BindingRowClass>,
    pub missing_tokens: Vec<String>,
    pub rate_codes: BTreeMap<String, ModelInfusionQuantity>,
    pub resets: ResetDeclaration,
}

fn convention(set: &str) -> Result<ConventionExpansion> {
    if set != NONMEM_CODES_V1 {
        return Err(MantraError::Validation(format!(
            "unknown convention set `{set}`; the published sets are {NONMEM_CODES_V1} (issue #495)"
        )));
    }
    let code = |code: &str| code.to_owned();
    Ok(ConventionExpansion {
        set: set.into(),
        event_codes: BTreeMap::from([
            (code("0"), BindingRowClass::Observation),
            (code("1"), BindingRowClass::Dose),
            (code("2"), BindingRowClass::Other),
            (code("3"), BindingRowClass::Reset),
            (code("4"), BindingRowClass::ResetThenDose),
        ]),
        missing_tokens: vec![code(".")],
        rate_codes: BTreeMap::from([
            (code("-1"), ModelInfusionQuantity::Rate),
            (code("-2"), ModelInfusionQuantity::Duration),
        ]),
        resets: ResetDeclaration {
            to: ResetTarget::Zero,
        },
    })
}

/// `profile` with its convention set written out as the declarations it stands for, and what they
/// were. A code the profile gives another meaning than the set does is refused, never overridden.
pub fn expanded(
    profile: &DataBindingProfile,
) -> Result<(DataBindingProfile, Option<ConventionExpansion>)> {
    let Some(set) = &profile.conventions else {
        return Ok((profile.clone(), None));
    };
    let expansion = convention(set)?;
    let mut out = profile.clone();
    out.conventions = None;
    let differs = |what: String| {
        Err(MantraError::Validation(format!(
            "the profile gives {what} another meaning than the convention set `{set}` it names; \
             leave the set out and declare each code (issue #495)"
        )))
    };
    for (code, class) in &expansion.event_codes {
        if *out.event_codes.entry(code.clone()).or_insert(*class) != *class {
            return differs(format!("EVID code '{code}'"));
        }
    }
    if out.columns.rate.is_some() {
        for (code, gives) in &expansion.rate_codes {
            if *out.rate_codes.entry(code.clone()).or_insert(*gives) != *gives {
                return differs(format!("RATE code '{code}'"));
            }
        }
    }
    for token in &expansion.missing_tokens {
        if !out.missing_tokens.contains(token) {
            out.missing_tokens.push(token.clone());
        }
    }
    if *out.resets.get_or_insert(expansion.resets) != expansion.resets {
        return differs("a reset (`resets.to`)".into());
    }
    Ok((out, Some(expansion)))
}

/// One record a row binds: the event, its time and order, and the note the report keeps.
type RowEvent = (EventKind, f64, Option<i32>, Option<String>);

impl DataBindingProfile {
    /// The code of a steady-state cell and its reading, or `None` for an ordinary dose.
    pub(crate) fn steady_state_of(&self, cell: &str) -> Result<Option<(String, SteadyStateCode)>> {
        let cell = cell.trim();
        if cell.is_empty() {
            return Ok(None);
        }
        let codes = self.steady_state.as_ref().map(|binding| &binding.codes);
        match codes.and_then(|codes| codes.get(cell)) {
            Some(SteadyStateCode::None) => Ok(None),
            Some(code) => Ok(Some((cell.to_owned(), *code))),
            None => Err(MantraError::Validation(format!(
                "unsupported steady-state code '{cell}': `steady_state.codes` does not map it \
                 (issue #495)"
            ))),
        }
    }

    pub(crate) fn steady_history(&self) -> Option<SteadyStateHistory> {
        self.steady_state
            .as_ref()
            .and_then(|binding| binding.history)
    }

    /// The steady-state reset a row marked `code` gives before its own `dose`. The dose keeps its
    /// order and the reset takes the one before it, or `event_priorities.reset` where the row
    /// states no order of its own.
    pub(crate) fn steady_reset_before(
        &self,
        dose: &RowEvent,
        interval: Option<f64>,
        row_states_order: bool,
        code: &str,
        reading: SteadyStateCode,
    ) -> Result<RowEvent> {
        let (event, time, order, _) = dose;
        let Some(interval) = interval.filter(|value| *value > 0.0) else {
            return Err(MantraError::Validation(format!(
                "SS {code} needs a positive II, or RATE with AMT zero or blank for a constant \
                 infusion (issue #495)"
            )));
        };
        let interval = self.units.time.apply(interval, "II")?;
        let mode = reading.mode().expect("a steady-state code");
        let declared = self.event_priorities.reset.filter(|_| !row_states_order);
        let reset_order = order
            .and_then(|order| declared.or(order.checked_sub(1)).filter(|r| *r < order))
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "SS {code} binds a steady-state reset and then the row's dose, so the dose \
                     needs an order above the reset's: fill the row's order cell or declare \
                     event_priorities for the dose (issue #495)"
                ))
            })?;
        let solver_start = match reading {
            SteadyStateCode::ReplaceFromCurrent => {
                "; the source's solver started from the state in force, which changes no meaning"
            }
            _ => "",
        };
        Ok((
            steady_reset(event, interval, mode, self.steady_history())?,
            *time,
            Some(reset_order),
            Some(format!(
                "SS {code} at II {interval}: a steady-state reset (mode {}), then the row's dose\
                 {solver_start}",
                match mode {
                    SteadyStateMode::Replace => "replace",
                    SteadyStateMode::Add => "add",
                }
            )),
        ))
    }

    /// The rules of the codes this module reads.
    pub(crate) fn validate_dataset_codes(&self) -> Result<()> {
        let invalid = |message: &str| Err(MantraError::Validation(message.into()));
        let columns = &self.columns;
        if columns.addl.is_some() && columns.ii.is_none() {
            return invalid(
                "an additional-doses column (`addl`) and an interdose-interval column (`ii`) are \
                 bound together or not at all (issue #318)",
            );
        }
        if columns.ss.is_some() && columns.ii.is_none() {
            return invalid(
                "a steady-state column (`ss`) needs an interdose-interval column (`ii`) \
                 (issue #495)",
            );
        }
        if columns.ii.is_some() && columns.addl.is_none() && columns.ss.is_none() {
            return invalid(
                "an interdose-interval column (`ii`) is read only beside an additional-doses \
                 (`addl`) or a steady-state (`ss`) column (issues #318, #495)",
            );
        }
        match (&columns.ss, &self.steady_state) {
            (Some(_), None) => {
                return invalid(
                    "a steady-state column (`ss`) needs `steady_state.codes` to say what each of \
                     its codes means, for example {\"0\": \"none\", \"1\": \"replace\", \
                     \"2\": \"add\", \"3\": \"replace_from_current\"} (issue #495)",
                )
            }
            (None, Some(_)) => {
                return invalid(
                    "`steady_state` is declared and no steady-state column (`ss`) is bound \
                     (issue #495)",
                )
            }
            (Some(_), Some(binding)) if binding.codes.is_empty() => {
                return invalid("`steady_state.codes` is empty (issue #495)")
            }
            _ => {}
        }
        if !self.rate_codes.is_empty() && columns.rate.is_none() {
            return invalid("`rate_codes` is declared and no RATE column is bound (issue #495)");
        }
        if self
            .missing_tokens
            .iter()
            .any(|token| token.trim().is_empty() || token.trim() != token)
        {
            return invalid(
                "a missing token is a cell's text without surrounding spaces; a blank cell is \
                 missing already (issue #495)",
            );
        }
        Ok(())
    }
}

/// The columns a missing token is read in: the ones whose blank cell has a meaning. A covariate,
/// series, measurement or record-value column has missing codes of its own.
fn token_columns(columns: &BindingColumns) -> impl Iterator<Item = &str> {
    [
        &columns.amt,
        &columns.rate,
        &columns.dur,
        &columns.dv,
        &columns.mdv,
        &columns.cens,
        &columns.lloq,
        &columns.uloq,
        &columns.exclusion_reason,
        &columns.order,
        &columns.nominal_time,
        &columns.addl,
        &columns.ii,
        &columns.ss,
    ]
    .into_iter()
    .filter_map(|name| name.as_deref())
}

/// `record` with each declared missing token blank in the columns that read one, counted by
/// column in `counts`.
pub(crate) fn without_missing_tokens<'a>(
    profile: &DataBindingProfile,
    record: &'a csv::StringRecord,
    indices: &BTreeMap<String, usize>,
    counts: &mut BTreeMap<String, usize>,
) -> std::borrow::Cow<'a, csv::StringRecord> {
    use std::borrow::Cow;
    if profile.missing_tokens.is_empty() {
        return Cow::Borrowed(record);
    }
    let mut blank = BTreeSet::new();
    for column in token_columns(&profile.columns) {
        let Some(&index) = indices.get(column) else {
            continue;
        };
        let cell = record.get(index).unwrap_or_default().trim();
        if profile.missing_tokens.iter().any(|token| token == cell) && blank.insert(index) {
            *counts.entry(column.to_owned()).or_insert(0) += 1;
        }
    }
    if blank.is_empty() {
        return Cow::Borrowed(record);
    }
    Cow::Owned(
        record
            .iter()
            .enumerate()
            .map(|(index, cell)| if blank.contains(&index) { "" } else { cell })
            .collect(),
    )
}

/// The steady-state reset of a row's own dose: the regimen that had been given every `interval`
/// before it.
pub(crate) fn steady_reset(
    dose: &EventKind,
    interval: f64,
    mode: SteadyStateMode,
    history: Option<SteadyStateHistory>,
) -> Result<EventKind> {
    let EventKind::Dose {
        administration,
        amount,
        rate,
        duration,
        lag,
        bioavailability,
        ..
    } = dose
    else {
        return Err(MantraError::Validation(
            "a steady-state row needs a dose (issue #495)".into(),
        ));
    };
    Ok(reset(SteadyStateRegimen {
        administration: *administration,
        amount: *amount,
        rate: *rate,
        duration: *duration,
        lag: *lag,
        bioavailability: *bioavailability,
        interval: Some(interval),
        mode,
        history,
    }))
}

pub(crate) fn reset(regimen: SteadyStateRegimen) -> EventKind {
    EventKind::Reset {
        compartments: Vec::new(),
        assignment: None,
        steady_state: Some(Box::new(regimen)),
    }
}

fn replaces(record: &EventRecord) -> bool {
    matches!(
        &record.event,
        EventKind::Reset {
            steady_state: Some(regimen),
            ..
        } if regimen.mode == SteadyStateMode::Replace
    )
}

/// Whether a steady-state reset that replaces the state falls between `dose` and `reset`, so that
/// nothing of the dose is left at `reset`.
pub fn replaced_between(events: &[&EventRecord], dose: &EventRecord, reset: &EventRecord) -> bool {
    events.iter().any(|record| {
        replaces(record)
            && execution_order(dose, record).is_lt()
            && execution_order(record, reset).is_lt()
    })
}

/// The additional doses that a later steady-state row cancels: `SS = 1` ends "pending additional
/// doses", so an `ADDL` repeat at or after it, of a row before it, was never given. `expanded` holds
/// `(record index, source row, index, interval)`; returns the record indices to leave out, and for
/// each source row how many and the row that cancels them.
pub(crate) fn cancelled_repeats(
    records: &[EventRecord],
    expanded: &[(usize, usize, usize, f64)],
) -> (BTreeSet<usize>, BTreeMap<usize, (usize, usize)>) {
    let mut left_out = BTreeSet::new();
    let mut by_row = BTreeMap::new();
    if !records.iter().any(replaces) {
        return (left_out, by_row);
    }
    for &(index, source_row, repeat, _) in expanded {
        // The row's own dose is the record its repeats follow.
        let parent = &records[index - repeat];
        let dose = &records[index];
        let cancelling = records
            .iter()
            .filter(|record| {
                record.subject == dose.subject
                    && replaces(record)
                    && execution_order(parent, record).is_lt()
                    && dose.time >= record.time
            })
            .min_by(|left, right| execution_order(left, right));
        if let Some(reset) = cancelling {
            left_out.insert(index);
            by_row.entry(source_row).or_insert((0, reset.source_row)).0 += 1;
        }
    }
    (left_out, by_row)
}

/// The declaration that would accept what a refused row holds, where a cell looks like a code
/// another tool's datasets use (decision 14), as the sentence that follows the refusal; empty where
/// no cell does. It is printed and never applied.
pub(crate) fn suggestion(
    profile: &DataBindingProfile,
    record: &csv::StringRecord,
    indices: &BTreeMap<String, usize>,
) -> String {
    declaration_that_reads(profile, record, indices)
        .map(|hint| format!(". {hint} (issue #495)"))
        .unwrap_or_default()
}

fn declaration_that_reads(
    profile: &DataBindingProfile,
    record: &csv::StringRecord,
    indices: &BTreeMap<String, usize>,
) -> Option<String> {
    let cell = |column: &str| -> &str {
        indices
            .get(column)
            .and_then(|&index| record.get(index))
            .unwrap_or_default()
            .trim()
    };
    let sentinel = |text: &str| matches!(text, "-9" | "-99" | "-999" | "-9999");
    if let Some(column) = &profile.columns.rate {
        let text = cell(column);
        let meaning = match text {
            "-1" => Some("model_rate"),
            "-2" => Some("model_duration"),
            _ => None,
        };
        if let Some(meaning) = meaning.filter(|_| !profile.rate_codes.contains_key(text)) {
            return Some(format!(
                "{column} holds {text}: if the model gives this infusion's {}, declare \
                 `\"rate_codes\": {{\"{text}\": \"{meaning}\"}}`",
                meaning.trim_start_matches("model_")
            ));
        }
    }
    let covariate = profile
        .covariate_columns
        .iter()
        .map(|binding| (&binding.column, &binding.missing_codes))
        .chain(
            profile
                .series_columns
                .iter()
                .map(|binding| (&binding.column, &binding.missing_codes)),
        )
        .find(|(column, codes)| {
            let text = cell(column);
            (text == "." || sentinel(text)) && !codes.contains_key(text)
        });
    if let Some((column, _)) = covariate {
        let text = cell(column);
        return Some(format!(
            "{column} holds {text}: if that means a missing value, add `\"{text}\": \"<reason>\"` \
             to the column's `missing_codes` and the reason to its declaration"
        ));
    }
    if sentinel(cell(&profile.columns.time)) {
        return Some(format!(
            "{} holds {}: if that means a missing time, the row has no place in the subject's \
             history and is left out of the source",
            profile.columns.time,
            cell(&profile.columns.time)
        ));
    }
    let column = token_columns(&profile.columns).find(|column| {
        let text = cell(column);
        (text == "." || sentinel(text)) && !profile.missing_tokens.iter().any(|t| t == text)
    })?;
    let text = cell(column);
    Some(format!(
        "{column} holds {text}: if that means a blank cell, declare \
         `\"missing_tokens\": [\"{text}\"]`"
    ))
}
