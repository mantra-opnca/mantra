//! The row pass: every source row read under the request, decided by the state table and written
//! to the normalized table, with every refusal collected before anything is bound.

use super::columns::{is_date_column, is_partial_date, INTERVAL_ENDS};
use super::expand::{
    names, route_code, DOSE, LEFT, NO, OBSERVATION, RESET, RESET_THEN_DOSE, RIGHT, YES,
};
use super::report::{NormalizationPlan, Refusal, RowAudit};
use super::request::*;
use super::rules::{AdppkNormalization, AdppkRule};
use super::state::*;
use super::table::Table;
use crate::{BindingRoute, DeclaredValueType};
use std::collections::{BTreeMap, BTreeSet};

/// The guide's example missing-value code, a number no undeclared cell may hold.
const MISSING_CODE: f64 = -99.0;

pub(super) struct RowPass {
    pub audits: Vec<RowAudit>,
    pub refusals: Vec<Refusal>,
    /// The normalized table, meaningful only without refusals.
    pub normalized: Vec<Vec<String>>,
    pub doses_marked_observed: usize,
    pub sentinel_values_kept: usize,
}

/// One row under reading: its cells, and where its refusals go.
struct Row<'a> {
    table: &'a Table,
    request: &'a AdppkImportRequest,
    index: usize,
    refusals: Vec<Refusal>,
    normalizations: Vec<AdppkNormalization>,
    out: BTreeMap<&'static str, String>,
}

/// What a numeric cell holds.
#[derive(Clone, Copy, PartialEq)]
enum Cell {
    Missing,
    Number(f64),
    /// Already refused.
    Refused,
}

impl Cell {
    fn number(self) -> Option<f64> {
        match self {
            Cell::Number(value) => Some(value),
            Cell::Missing | Cell::Refused => None,
        }
    }

    /// A stated quantity: a number other than zero, which rate, duration and count columns write
    /// for none.
    fn nonzero(self) -> Option<f64> {
        self.number().filter(|value| *value != 0.0)
    }
}

impl<'a> Row<'a> {
    fn raw(&self, column: &str) -> &'a str {
        self.table.cell(self.index, column)
    }

    fn text(&self, column: &str) -> &'a str {
        self.raw(column).trim()
    }

    fn is_missing_text(&self, text: &str) -> bool {
        self.request.missing_tokens.iter().any(|t| t == text)
    }

    /// Blank, or a declared missing token.
    fn is_blank(&self, column: &str) -> bool {
        let text = self.text(column);
        text.is_empty() || self.is_missing_text(text)
    }

    fn refuse(&mut self, rule: AdppkRule, columns: &[&str], message: impl Into<String>) {
        self.refusals.push(Refusal {
            rule,
            row: Some(self.index),
            record_sequence: self
                .request
                .identity
                .record_sequence
                .as_deref()
                .map(|column| self.text(column).to_owned()),
            cells: columns
                .iter()
                .filter(|column| self.table.has(column))
                .map(|column| ((*column).to_owned(), self.raw(column).to_owned()))
                .collect(),
            message: message.into(),
            guide: Some(rule.guide().to_owned()).filter(|guide| !guide.is_empty()),
        });
    }

    fn numeric(&mut self, column: &str) -> Cell {
        let text = self.text(column);
        if self.is_missing_text(text) {
            return Cell::Missing;
        }
        if text.is_empty() {
            self.refuse(
                AdppkRule::BlankUndeclared,
                &[column],
                format!("{column} is blank and missing_tokens does not list a blank"),
            );
            return Cell::Refused;
        }
        match text.parse::<f64>() {
            Ok(value) if value.is_finite() => Cell::Number(value),
            Ok(_) | Err(_) => {
                self.refuse(
                    AdppkRule::TextNotANumber,
                    &[column],
                    format!("{column} is '{text}', neither a number nor a declared missing token"),
                );
                Cell::Refused
            }
        }
    }

    fn flag(&mut self, flag: &FlagColumn) -> Option<bool> {
        let text = self.text(&flag.column);
        match flag.codes.parse(text, &flag.column) {
            Ok(value) => Some(value),
            Err(_) => {
                self.refuse(
                    AdppkRule::FlagCodeUnmapped,
                    &[&flag.column],
                    format!(
                        "{} is '{text}', which the request does not map",
                        flag.column
                    ),
                );
                None
            }
        }
    }

    /// One side's flag, its columns in agreement.
    fn quantification_flag(&mut self, rule: Option<&QuantificationRule>) -> Option<bool> {
        let Some(rule) = rule else {
            return Some(false);
        };
        let values: Vec<Option<bool>> = rule.flags.iter().map(|flag| self.flag(flag)).collect();
        let values: Vec<bool> = values.into_iter().collect::<Option<_>>()?;
        if values.windows(2).any(|pair| pair[0] != pair[1]) {
            let columns: Vec<&str> = rule.flags.iter().map(|f| f.column.as_str()).collect();
            self.refuse(
                AdppkRule::PairedFlagsDisagree,
                &columns,
                format!("{} say different things", columns.join(" and ")),
            );
            return None;
        }
        values.first().copied()
    }

    fn limit(
        &mut self,
        rule: Option<&QuantificationRule>,
        flagged: bool,
    ) -> (LimitFact, Option<f64>) {
        let Some(column) = rule.and_then(|rule| rule.limit.as_deref()) else {
            return (LimitFact::Absent, None);
        };
        if self.is_blank(column) {
            return (LimitFact::Absent, None);
        }
        match self.text(column).parse::<f64>() {
            Ok(value) if value.is_finite() && value > 0.0 => (LimitFact::Valid, Some(value)),
            Ok(_) | Err(_) => {
                // A flagged row's limit is the state table's to refuse; an unflagged row's would
                // otherwise go unread.
                if !flagged {
                    self.refuse(
                        AdppkRule::LimitInvalid,
                        &[column],
                        format!("{column} is '{}', not a positive number", self.text(column)),
                    );
                }
                (LimitFact::Invalid, None)
            }
        }
    }

    fn unit_code(&mut self, unit: &UnitDeclaration, quantity: &str) {
        if let UnitStatement::Column { column, codes } = &unit.stated {
            let text = self.text(column);
            if !codes.iter().any(|code| code == text) {
                self.refuse(
                    AdppkRule::UnitUnmapped,
                    &[column],
                    format!(
                        "the {quantity} is in '{text}' by {column}; the request declares {}",
                        codes.join(", ")
                    ),
                );
            }
        }
    }

    fn put(&mut self, name: &'static str, value: impl Into<String>) {
        self.out.insert(name, value.into());
    }
}

/// The bound subject of a row, or why it has none.
fn subject_key(row: &mut Row<'_>) -> Option<String> {
    let identity = &row.request.identity;
    let (study, subject) = (&identity.study, &identity.subject);
    if row.is_blank(study) || row.is_blank(subject) {
        row.refuse(
            AdppkRule::SubjectBlank,
            &[study, subject],
            format!("{study} or {subject} is blank"),
        );
        return None;
    }
    let id = row.text(subject);
    Some(match &identity.key {
        SubjectKey::Subject { .. } => id.to_owned(),
        SubjectKey::StudyAndSubject { separator } => {
            row.normalizations
                .push(AdppkNormalization::SubjectKeyJoined);
            format!("{}{separator}{id}", row.text(study))
        }
    })
}

/// The event time as written, and a key equal for equal times.
fn event_time(row: &mut Row<'_>) -> Option<(String, String)> {
    match &row.request.time {
        TimeDeclaration::Elapsed { column, .. } => {
            row.unit_code(&row.request.units.time, "event time");
            match row.numeric(column) {
                Cell::Refused => None,
                Cell::Missing => {
                    row.refuse(
                        AdppkRule::TimeMissing,
                        &[column],
                        format!("{column} is missing; no event time is imputed"),
                    );
                    None
                }
                Cell::Number(value) if value == MISSING_CODE => {
                    row.refuse(
                        AdppkRule::SentinelUndeclared,
                        &[column],
                        format!("{column} is -99, a missing-value code the request does not list"),
                    );
                    None
                }
                // `-0` and `0` are one time.
                Cell::Number(value) => {
                    Some((row.text(column).to_owned(), format!("{:?}", value + 0.0)))
                }
            }
        }
        TimeDeclaration::Timestamp {
            column, calendar, ..
        } => {
            let mut complete = true;
            for name in [column, &calendar.origin_column] {
                let text = row.text(name);
                if row.is_blank(name) {
                    row.refuse(
                        AdppkRule::TimeMissing,
                        &[name],
                        format!("{name} is missing; no event time is imputed"),
                    );
                    complete = false;
                } else if is_partial_date(text) {
                    row.refuse(
                        AdppkRule::PartialDate,
                        &[name],
                        format!("{name} is '{text}', a partial date; it is not completed"),
                    );
                    complete = false;
                }
            }
            complete.then(|| {
                let origin = row.text(&calendar.origin_column).to_owned();
                row.put(names::ORIGIN, origin);
                (row.text(column).to_owned(), row.text(column).to_owned())
            })
        }
    }
}

/// The dose columns, in the order a refusal lists them.
fn dose_columns(request: &AdppkImportRequest) -> Vec<&str> {
    let mut columns = vec![request.dosing.amount.as_str()];
    if let Some(
        InfusionDeclaration::Duration { column, check }
        | InfusionDeclaration::Rate { column, check },
    ) = &request.dosing.infusion
    {
        columns.push(column);
        columns.extend(check.iter().map(|c| c.column.as_str()));
    }
    if let Some(additional) = &request.dosing.additional {
        columns.push(&additional.count);
        columns.push(&additional.interval);
    }
    if let Some(steady) = &request.dosing.steady_state {
        columns.push(&steady.column);
        if request.dosing.additional.is_none() {
            columns.push(&steady.interval);
        }
    }
    columns
}

/// Compares the two copies of the observed value.
fn compare_copy(row: &mut Row<'_>) {
    let request = row.request;
    let Some(copy) = &request.observations.copy else {
        return;
    };
    let value = &request.observations.value;
    let (a, b) = (row.text(value), row.text(&copy.column));
    let blank = |row: &Row<'_>, column: &str| row.is_blank(column);
    let agree = match (a.parse::<f64>(), b.parse::<f64>()) {
        _ if blank(row, value) && blank(row, &copy.column) => true,
        _ if blank(row, value) != blank(row, &copy.column) => false,
        (Ok(a), Ok(b)) => a == b || (a - b).abs() <= copy.relative_tolerance * a.abs().max(b.abs()),
        _ => a == b,
    };
    if !agree {
        row.refuse(
            AdppkRule::ValueCopyDisagrees,
            &[value, &copy.column],
            format!("{value} is '{a}' and {} is '{b}'", copy.column),
        );
    }
}

/// The facts the state table reads, `None` where one was refused.
fn facts(row: &mut Row<'_>, event: AdppkEventClass) -> Option<RowFacts> {
    let observations = &row.request.observations;
    let missing_flag = row.flag(&observations.missing_flag);
    let below = row.quantification_flag(observations.below_limit.as_ref());
    let above = row.quantification_flag(observations.above_limit.as_ref());
    let exclusion = match &observations.exclusion {
        None => Some(ExclusionFact::None),
        Some(rule) => {
            let reason = !row.is_blank(&rule.reason);
            row.flag(&rule.flag).map(|raised| match (raised, reason) {
                (false, false) => ExclusionFact::None,
                (true, true) => ExclusionFact::Flagged,
                (true, false) => ExclusionFact::FlagWithoutReason,
                (false, true) => ExclusionFact::ReasonWithoutFlag,
            })
        }
    };
    let (below, above) = (below?, above?);
    let quantification = match (below, above) {
        (false, false) => QuantificationFact::None,
        (true, false) => QuantificationFact::Below,
        (false, true) => QuantificationFact::Above,
        (true, true) => QuantificationFact::Both,
    };
    // A reset row carries no value either (issue #495): its value cells are read as a dose row's.
    let is_dose = event != AdppkEventClass::Observation;
    let (mut lower, mut upper) = ((LimitFact::Absent, None), (LimitFact::Absent, None));
    if !is_dose {
        lower = row.limit(observations.below_limit.as_ref(), below);
        upper = row.limit(observations.above_limit.as_ref(), above);
    }
    let limit = match quantification {
        QuantificationFact::Below => lower,
        QuantificationFact::Above => upper,
        QuantificationFact::None | QuantificationFact::Both => (LimitFact::Absent, None),
    };
    let text = row.text(&observations.value);
    let placeholder = if is_dose {
        observations.dose_row_placeholders.iter().any(|t| t == text)
    } else {
        let side = match quantification {
            QuantificationFact::Below => observations.below_limit.as_ref(),
            QuantificationFact::Above => observations.above_limit.as_ref(),
            QuantificationFact::None | QuantificationFact::Both => None,
        };
        match side.map(|rule| &rule.on_flag) {
            Some(OnQuantificationFlag::Censor {
                placeholder: Some(ValuePlaceholder::Tokens { tokens }),
                ..
            }) => tokens.iter().any(|token| token == text),
            Some(OnQuantificationFlag::Censor {
                placeholder: Some(ValuePlaceholder::Limit),
                ..
            }) => limit
                .1
                .is_some_and(|limit| text.parse::<f64>() == Ok(limit)),
            Some(
                OnQuantificationFlag::Refuse
                | OnQuantificationFlag::Censor {
                    placeholder: None, ..
                },
            )
            | None => false,
        }
    };
    let value = if placeholder {
        ValueFact::Placeholder
    } else if is_dose && text.is_empty() {
        // The guide leaves an observed value off a dose row; a blank there is no value.
        ValueFact::Missing
    } else {
        match row.numeric(&observations.value) {
            Cell::Refused => return None,
            Cell::Missing => ValueFact::Missing,
            Cell::Number(value)
                if !is_dose
                    && value < 0.0
                    && observations.negative_values == NegativeValues::Refuse =>
            {
                let column = &observations.value;
                row.refuse(
                    AdppkRule::SentinelUndeclared,
                    &[column],
                    format!(
                        "{column} is {value}: a missing-value code to declare in missing_tokens, \
or a measured negative to declare in observations.negative_values"
                    ),
                );
                return None;
            }
            Cell::Number(value)
                if lower.1.is_some_and(|limit| value < limit)
                    || upper.1.is_some_and(|limit| value > limit) =>
            {
                ValueFact::NumberOutsideLimits
            }
            Cell::Number(_) => ValueFact::Number,
        }
    };
    Some(RowFacts {
        event,
        value,
        missing_flag: if missing_flag? {
            MissingFlagFact::Missing
        } else {
            MissingFlagFact::Observed
        },
        quantification,
        limit: limit.0,
        exclusion: exclusion?,
    })
}

/// The columns the state table read, as a refusal quotes them.
fn state_columns(request: &AdppkImportRequest) -> Vec<&str> {
    let o = &request.observations;
    [request.events.column.as_str(), o.value.as_str()]
        .into_iter()
        .chain([o.missing_flag.column.as_str()])
        .chain(request.quantification_rules().flat_map(|r| {
            r.flags
                .iter()
                .map(|f| f.column.as_str())
                .chain(r.limit.as_deref())
        }))
        .chain(
            o.exclusion
                .iter()
                .flat_map(|r| [r.flag.column.as_str(), r.reason.as_str()]),
        )
        .collect()
}

/// Reads a dose row's amount, route, infusion and additional doses.
fn dose_fields(row: &mut Row<'_>) -> Option<OrderedKind> {
    let request = row.request;
    let dosing = &request.dosing;
    row.unit_code(&request.units.amount, "dose amount");
    let amount = match row.numeric(&dosing.amount) {
        Cell::Refused => None,
        Cell::Missing => {
            row.refuse(
                AdppkRule::DoseAmountMissing,
                &[&dosing.amount],
                format!("a dose row with no {}", dosing.amount),
            );
            None
        }
        Cell::Number(value) if value <= 0.0 => {
            row.refuse(
                AdppkRule::DoseAmountNotPositive,
                &[&dosing.amount],
                format!("{} is {value} on a dose row", dosing.amount),
            );
            None
        }
        Cell::Number(value) => Some(value),
    };
    row.put(names::AMOUNT, row.text(&dosing.amount));

    let (main, name, check, reads_rate) = match &dosing.infusion {
        None => (None, "", None, false),
        Some(InfusionDeclaration::Duration { column, check }) => {
            (Some(column), names::DURATION, check.as_ref(), false)
        }
        Some(InfusionDeclaration::Rate { column, check }) => {
            (Some(column), names::RATE, check.as_ref(), true)
        }
    };
    let mut stated = None;
    if let Some(column) = main {
        let mut refused = false;
        let mut read = |row: &mut Row<'_>, column: &str, is_rate: bool| {
            let cell = row.numeric(column);
            if cell == Cell::Refused {
                refused = true;
            }
            let value = cell.nonzero();
            if let Some(number) = value.filter(|value| *value < 0.0) {
                let rule = if is_rate {
                    AdppkRule::RateCodeUnsupported
                } else {
                    AdppkRule::InfusionFieldsDisagree
                };
                row.refuse(rule, &[column], format!("{column} is {number}"));
                refused = true;
            }
            value
        };
        stated = read(row, column, reads_rate);
        let other = check.map(|check| read(row, &check.column, !reads_rate));
        if reads_rate || check.is_some() {
            if let Some(rate) = &request.units.rate {
                if stated.is_some() || other.flatten().is_some() {
                    row.unit_code(rate, "infusion rate");
                }
            }
        }
        if let (false, Some(check), Some(other)) = (refused, check, other) {
            let (rate, duration) = if reads_rate {
                (stated, other)
            } else {
                (other, stated)
            };
            let agrees = match (amount, rate, duration) {
                (_, None, None) => true,
                (Some(amount), Some(rate), Some(duration)) => {
                    let units = &request.units;
                    let amount = amount * units.amount.conversion.factor;
                    let product = rate
                        * units.rate.as_ref().map_or(1.0, |r| r.conversion.factor)
                        * duration
                        * units.time.conversion.factor;
                    (product - amount).abs() <= check.relative_tolerance.max(1e-12) * amount
                }
                // An amount already refused leaves nothing to compare.
                (None, Some(_), Some(_)) => true,
                (_, None, Some(_)) | (_, Some(_), None) => false,
            };
            if !agrees {
                row.refuse(
                    AdppkRule::InfusionFieldsDisagree,
                    &[&dosing.amount, column, &check.column],
                    format!(
                        "{}, {column} and {} do not agree within {}",
                        dosing.amount, check.column, check.relative_tolerance
                    ),
                );
            }
        }
        if stated.is_some() {
            row.put(name, row.text(column));
        }
    }

    let (route, route_column) = match &dosing.route {
        RouteDeclaration::Every { route } => (Some(*route), None),
        RouteDeclaration::Column { column, codes } => {
            let code = row.text(column);
            let route = codes.get(code).copied();
            if route.is_none() {
                row.refuse(
                    AdppkRule::RouteUnmapped,
                    &[column],
                    format!("{column} is '{code}' on a dose row, which the request does not map"),
                );
            }
            (route, Some(column.as_str()))
        }
    };
    let mut quoted: Vec<&str> = route_column.into_iter().collect();
    quoted.extend(dose_columns(request));
    let given = stated.is_some();
    let binding = match route? {
        AdppkRoute::IntravenousBolus => BindingRoute::Bolus,
        AdppkRoute::IntravenousInfusion => BindingRoute::Infusion,
        AdppkRoute::Intravenous => {
            row.normalizations
                .push(AdppkNormalization::IntravenousResolved);
            if given {
                BindingRoute::Infusion
            } else {
                BindingRoute::Bolus
            }
        }
        AdppkRoute::Extravascular => BindingRoute::Extravascular,
        AdppkRoute::ExtravascularInfusion => BindingRoute::ExtravascularInfusion,
    };
    let infused = matches!(
        binding,
        BindingRoute::Infusion | BindingRoute::ExtravascularInfusion
    );
    if infused && !given {
        row.refuse(
            AdppkRule::InfusionWithoutDuration,
            &quoted,
            "an infusion route with no rate or duration; none is assumed",
        );
    } else if !infused && given {
        row.refuse(
            AdppkRule::DurationWithoutInfusion,
            &quoted,
            "a rate or duration on a route given at once",
        );
    }
    row.put(names::ROUTE, route_code(binding));

    if let Some(additional) = &dosing.additional {
        for (name, column) in [
            (names::ADDITIONAL, &additional.count),
            (names::INTERVAL, &additional.interval),
        ] {
            if row.numeric(column).number().is_some() {
                row.put(name, row.text(column));
            }
        }
    }
    if let Some(steady) = &dosing.steady_state {
        if !row.is_blank(&steady.column) {
            row.put(names::STEADY_STATE, row.text(&steady.column));
        }
        if dosing.additional.is_none() && row.numeric(&steady.interval).number().is_some() {
            row.put(names::INTERVAL, row.text(&steady.interval));
        }
    }
    Some(if infused {
        OrderedKind::Infusion
    } else {
        OrderedKind::Dose
    })
}

/// A dose field on an observation row: refused, or an annotation of a dose the subject was given.
fn dose_annotations(row: &mut Row<'_>, given: Option<&BTreeSet<u64>>) {
    let request = row.request;
    let mut annotated = false;
    for column in dose_columns(request) {
        if row.text(column).is_empty() {
            continue;
        }
        let Some(value) = row.numeric(column).nonzero() else {
            continue;
        };
        match request.dosing.on_observation_rows {
            DoseFieldsOnObservationRows::Refuse => row.refuse(
                AdppkRule::DoseFieldOnObservation,
                &[&request.events.column, column],
                format!(
                    "{column} is {value} on an observation row; declare \
dosing.on_observation_rows if it repeats a dose given on its own row"
                ),
            ),
            DoseFieldsOnObservationRows::Annotation => {
                annotated = true;
                if column == request.dosing.amount
                    && !given.is_some_and(|given| given.contains(&value.to_bits()))
                {
                    row.refuse(
                        AdppkRule::DoseFieldOnObservation,
                        &[&request.events.column, column],
                        format!(
                            "{column} is {value} on an observation row, and no dose row of the \
subject gives it: it annotates no dose"
                        ),
                    );
                }
            }
        }
    }
    if annotated {
        row.normalizations
            .push(AdppkNormalization::DoseAnnotationDropped);
    }
}

/// An observation's cells, once its state is known.
fn observation_fields(row: &mut Row<'_>, rule: AdppkRule, facts: RowFacts, endpoint: Option<&str>) {
    let request = row.request;
    let o = &request.observations;
    let Some(state) = rule.state() else { return };
    let has_value = facts.value != ValueFact::Missing && facts.value != ValueFact::Placeholder;
    let mut converts = false;
    let (mut missing, mut censored) = (NO, NO);
    match state {
        ResolvedState::Dose | ResolvedState::Reset | ResolvedState::ResetThenDose => return,
        ResolvedState::Observation => {
            row.put(names::VALUE, row.text(&o.value));
            converts = true;
        }
        ResolvedState::MissingObservation => missing = YES,
        ResolvedState::LeftCensoredObservation | ResolvedState::RightCensoredObservation => {
            let left = state == ResolvedState::LeftCensoredObservation;
            let (rule, name, side) = if left {
                (&o.below_limit, names::LOWER_LIMIT, LEFT)
            } else {
                (&o.above_limit, names::UPPER_LIMIT, RIGHT)
            };
            if let Some(limit) = rule.as_ref().and_then(|rule| rule.limit.as_deref()) {
                row.put(name, row.text(limit));
            }
            row.put(names::CENSORED_SIDE, side);
            censored = YES;
            converts = true;
            if facts.missing_flag == MissingFlagFact::Missing {
                row.normalizations
                    .push(AdppkNormalization::MissingFlagLowered);
            }
        }
        ResolvedState::ExcludedObservation => {
            if let Some(exclusion) = &o.exclusion {
                row.put(names::EXCLUSION, row.text(&exclusion.reason));
            }
            if has_value {
                row.put(names::VALUE, row.text(&o.value));
                converts = true;
            }
        }
    }
    row.put(names::MISSING, missing);
    row.put(names::CENSORED, censored);
    match &request.units.observation {
        ObservationUnits::Metadata { .. } => {}
        ObservationUnits::Endpoint { .. } => {
            row.put(names::VALUE_UNIT, endpoint.unwrap_or_default());
        }
        ObservationUnits::Column {
            column,
            conversions,
        } => {
            let code = row.text(column);
            if conversions.contains_key(code) {
                row.put(names::VALUE_UNIT, code);
            } else if converts || !row.is_blank(column) {
                row.refuse(
                    AdppkRule::UnitUnmapped,
                    &[column],
                    format!(
                        "the observed value{} is in '{code}' by {column}; the request converts {}",
                        endpoint.map_or(String::new(), |e| format!(" of endpoint '{e}'")),
                        conversions.keys().cloned().collect::<Vec<_>>().join(", ")
                    ),
                );
            }
        }
    }
}

/// Rows kept, declared inactive or flagged as imputed.
fn provenance(row: &mut Row<'_>, audit: &mut RowAudit, class: Option<AdppkEventClass>) {
    let request = row.request;
    for inactive in &request.inactive_columns {
        let text = row.text(&inactive.column);
        if !inactive.inactive_codes.iter().any(|code| code == text) {
            row.refuse(
                AdppkRule::StructuralColumnActive,
                &[&inactive.column],
                format!(
                    "{} is '{text}', not a declared inactive code",
                    inactive.column
                ),
            );
        } else if !text.is_empty() {
            row.normalizations
                .push(AdppkNormalization::InactiveCodeDropped);
        }
    }
    for retained in &request.retained_columns {
        let text = row.text(&retained.column);
        audit.retained.insert(
            retained.column.clone(),
            row.raw(&retained.column).to_owned(),
        );
        if is_date_column(&retained.column)
            && is_partial_date(text)
            && retained.partial_dates != Some(PartialDates::Retain)
        {
            row.refuse(
                AdppkRule::PartialDate,
                &[&retained.column],
                format!(
                    "{} is '{text}', a partial date; retained_columns must say to retain it",
                    retained.column
                ),
            );
        }
    }
    for flag in &request.imputation_flags {
        let text = row.text(&flag.column);
        match flag.codes.parse(text, &flag.column) {
            Ok(true) => audit.imputed.push(flag.applies_to.clone()),
            Ok(false) => {}
            Err(_) => row.refuse(
                AdppkRule::FlagCodeUnmapped,
                &[&flag.column],
                format!(
                    "{} is '{text}', which the request does not map",
                    flag.column
                ),
            ),
        }
    }
    if class == Some(AdppkEventClass::Observation) {
        for (end, starts) in INTERVAL_ENDS {
            let Some(end) = row.table.spelled(end) else {
                continue;
            };
            if row.is_blank(end) {
                continue;
            }
            // An end equal to the reading's start is a point.
            let point = starts
                .into_iter()
                .filter_map(|start| row.table.spelled(start))
                .any(|start| row.text(start) == row.text(end));
            if !point {
                row.refuse(
                    AdppkRule::IntervalCollection,
                    &[end],
                    format!("{end} is filled on an observation row: an interval collection"),
                );
            }
        }
    }
    let c = &request.covariates;
    let numeric = |value: &DeclaredValueType| matches!(value, DeclaredValueType::Numeric { .. });
    let bound = c
        .invariant
        .iter()
        .filter(|b| numeric(&b.declaration.value))
        .map(|b| (&b.column, &b.missing_codes))
        .chain(
            c.series
                .iter()
                .filter(|b| numeric(&b.declaration.value))
                .map(|b| (&b.column, &b.missing_codes)),
        )
        .chain(c.measured.iter().map(|b| (&b.column, &b.missing_codes)))
        .chain(
            c.record_values
                .iter()
                .map(|b| (&b.column, &b.missing_codes)),
        );
    for (column, missing_codes) in bound {
        let text = row.text(column);
        if text.parse::<f64>() == Ok(MISSING_CODE) && !missing_codes.contains_key(text) {
            row.refuse(
                AdppkRule::SentinelUndeclared,
                &[column],
                format!("{column} is -99, and its missing_codes do not map it"),
            );
        }
    }
}

/// A place in the declared event sequence.
struct Placed {
    index: usize,
    kind: OrderedKind,
    endpoint: Option<String>,
}

/// Writes the explicit order of every row, or says which rows have none.
fn write_orders(
    table: &Table,
    request: &AdppkImportRequest,
    groups: BTreeMap<(String, String), Vec<Placed>>,
    out: &mut [BTreeMap<&'static str, String>],
    audits: &mut [RowAudit],
    refusals: &mut Vec<Refusal>,
) {
    let EventOrder::Sequence { sequence, ties } = &request.event_order else {
        return;
    };
    let mut refuse = |index: usize, rule: AdppkRule, columns: &[&str], message: String| {
        let mut row = Row {
            table,
            request,
            index,
            refusals: Vec::new(),
            normalizations: Vec::new(),
            out: BTreeMap::new(),
        };
        row.refuse(rule, columns, message);
        refusals.append(&mut row.refusals);
    };
    let sequence_column = request.identity.record_sequence.as_deref();
    for ((subject, _), placed) in groups {
        let mut classes: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for row in &placed {
            let Some(kind) = sequence.iter().position(|kind| *kind == row.kind) else {
                refuse(
                    row.index,
                    AdppkRule::OrderAmbiguous,
                    &[&request.events.column],
                    format!(
                        "event_order.sequence does not list this row's kind ({:?})",
                        row.kind
                    ),
                );
                continue;
            };
            let analyte = row
                .endpoint
                .as_deref()
                .and_then(|endpoint| {
                    let analytes = request.analytes.as_ref()?;
                    analytes.sequence.iter().position(|e| e.0 == endpoint)
                })
                .unwrap_or(0);
            classes.entry((kind, analyte)).or_default().push(row.index);
        }
        for ((kind, analyte), mut rows) in classes {
            if rows.len() > 1 {
                match (ties, sequence_column) {
                    (TieRule::RecordSequence, Some(column)) => {
                        let mut keyed: Vec<(u64, usize)> = Vec::new();
                        for index in &rows {
                            match table.cell(*index, column).trim().parse::<u64>() {
                                Ok(key) if keyed.iter().all(|(other, _)| *other != key) => {
                                    keyed.push((key, *index));
                                }
                                Ok(_) | Err(_) => refuse(
                                    *index,
                                    AdppkRule::RecordSequenceInvalid,
                                    &[column],
                                    format!(
                                        "{column} orders this row among {} of subject {subject} \
at one time and is not a whole number of its own",
                                        rows.len()
                                    ),
                                ),
                            }
                        }
                        keyed.sort_unstable();
                        rows = keyed.into_iter().map(|(_, index)| index).collect();
                    }
                    (TieRule::Refuse | TieRule::RecordSequence, _) => {
                        let listed: Vec<String> = rows.iter().map(usize::to_string).collect();
                        refuse(
                            rows[1],
                            AdppkRule::OrderAmbiguous,
                            &[&request.events.column],
                            format!(
                                "data rows {} are one kind of record of subject {subject} at one \
time; event_order.ties refuses them",
                                listed.join(", ")
                            ),
                        );
                    }
                }
            }
            for (tie, index) in rows.into_iter().enumerate() {
                if tie > 99 || analyte > 99 {
                    refuse(
                        index,
                        AdppkRule::OrderAmbiguous,
                        &[&request.events.column],
                        "more than 100 records of one kind, or analytes, at one time".into(),
                    );
                    continue;
                }
                let order = 10_000 * kind + 100 * analyte + tie;
                out[index].insert(names::ORDER, order.to_string());
                audits[index]
                    .normalizations
                    .push(AdppkNormalization::OrderWritten);
            }
        }
    }
}

/// The amounts on each subject's own dose rows, which an annotation must repeat.
fn given_amounts(
    table: &Table,
    request: &AdppkImportRequest,
) -> BTreeMap<(String, String), BTreeSet<u64>> {
    let mut given: BTreeMap<(String, String), BTreeSet<u64>> = BTreeMap::new();
    for index in 0..table.rows.len() {
        let text = |column: &str| table.cell(index, column).trim();
        if matches!(
            request.events.codes.get(text(&request.events.column)),
            Some(AdppkEventClass::Dose | AdppkEventClass::ResetThenDose)
        ) {
            if let Ok(amount) = text(&request.dosing.amount).parse::<f64>() {
                let key = (
                    text(&request.identity.study).to_owned(),
                    text(&request.identity.subject).to_owned(),
                );
                given.entry(key).or_default().insert(amount.to_bits());
            }
        }
    }
    given
}

pub(super) fn read_rows(
    table: &Table,
    request: &AdppkImportRequest,
    plan: &NormalizationPlan,
) -> RowPass {
    let policy = request.state_policy();
    let given = given_amounts(table, request);
    let quoted = state_columns(request);
    let mut audits = Vec::with_capacity(table.rows.len());
    let mut refusals = Vec::new();
    let mut written: Vec<BTreeMap<&'static str, String>> = Vec::with_capacity(table.rows.len());
    let mut groups: BTreeMap<(String, String), Vec<Placed>> = BTreeMap::new();
    let (mut doses_marked_observed, mut sentinel_values_kept) = (0, 0);
    for index in 0..table.rows.len() {
        let mut row = Row {
            table,
            request,
            index,
            refusals: Vec::new(),
            normalizations: Vec::new(),
            out: BTreeMap::new(),
        };
        let identity = &request.identity;
        let subject = subject_key(&mut row);
        let mut audit = RowAudit {
            row: index,
            record_sequence: identity
                .record_sequence
                .as_deref()
                .map(|column| row.text(column).to_owned()),
            study: row.raw(&identity.study).to_owned(),
            source_subject: row.raw(&identity.subject).to_owned(),
            subject: subject.clone().unwrap_or_default(),
            rule: None,
            state: None,
            analyte: None,
            endpoint: None,
            source_cells: BTreeMap::new(),
            normalizations: Vec::new(),
            exclusion_reason: None,
            imputed: Vec::new(),
            retained: BTreeMap::new(),
            canonical_indices: Vec::new(),
        };
        let event_column = &request.events.column;
        let class = request.events.codes.get(row.text(event_column)).copied();
        if class.is_none() {
            row.refuse(
                AdppkRule::EventCodeUnmapped,
                &[event_column],
                format!(
                    "{event_column} is '{}', which the request does not map",
                    row.text(event_column)
                ),
            );
        }
        let time = event_time(&mut row);
        provenance(&mut row, &mut audit, class);
        compare_copy(&mut row);

        let mut cells = quoted.clone();
        let mut kind = None;
        if let Some(class) = class {
            let facts = facts(&mut row, class);
            let rule = facts.map(|facts| resolve(facts, policy));
            audit.rule = rule;
            if let Some(rule) = rule.filter(|rule| rule.state().is_none()) {
                row.refuse(rule, &quoted, rule.describe());
            }
            match class {
                AdppkEventClass::Dose | AdppkEventClass::ResetThenDose => {
                    cells.extend(dose_columns(request));
                    if let RouteDeclaration::Column { column, .. } = &request.dosing.route {
                        cells.push(column);
                    }
                    kind = dose_fields(&mut row);
                    row.put(names::MISSING, NO);
                    row.put(names::CENSORED, NO);
                    if class == AdppkEventClass::ResetThenDose {
                        // The row's two records are ordered as its reset (issue #495); the dose
                        // takes the next order when the generic binding expands the row.
                        kind = kind.map(|_| OrderedKind::Reset);
                        row.put(names::EVENT, RESET_THEN_DOSE);
                    } else {
                        row.put(names::EVENT, DOSE);
                    }
                    if let Some(facts) = facts {
                        doses_marked_observed +=
                            usize::from(facts.missing_flag == MissingFlagFact::Observed);
                    }
                }
                AdppkEventClass::Reset => {
                    // A reset row carries no dose field (issue #495): one that does is EVID 4.
                    for column in dose_columns(request) {
                        if !row.is_blank(column) {
                            let value = row.text(column).to_owned();
                            row.refuse(
                                AdppkRule::DoseFieldOnReset,
                                &[column],
                                format!("{column} is '{value}' on a reset row"),
                            );
                        }
                    }
                    kind = Some(OrderedKind::Reset);
                    row.put(names::EVENT, RESET);
                    row.put(names::MISSING, NO);
                    row.put(names::CENSORED, NO);
                }
                AdppkEventClass::Observation => {
                    kind = Some(OrderedKind::Observation);
                    row.put(names::EVENT, OBSERVATION);
                    let key = (
                        row.text(&identity.study).to_owned(),
                        row.text(&identity.subject).to_owned(),
                    );
                    dose_annotations(&mut row, given.get(&key));
                    if let Some(analytes) = &request.analytes {
                        let code = row.text(&analytes.column);
                        audit.analyte = Some(code.to_owned());
                        cells.push(&analytes.column);
                        match analytes.endpoints.get(code) {
                            Some(endpoint) => {
                                row.put(names::ENDPOINT, endpoint.0.clone());
                                audit.endpoint = Some(endpoint.clone());
                            }
                            None => row.refuse(
                                AdppkRule::AnalyteUnmapped,
                                &[&analytes.column],
                                format!(
                                    "{} is '{code}' on an observation row, which the request does \
not map",
                                    analytes.column
                                ),
                            ),
                        }
                    }
                    if let ObservationUnits::Column { column, .. } = &request.units.observation {
                        cells.push(column);
                    }
                    if let (Some(rule), Some(facts)) = (rule, facts) {
                        let endpoint = audit.endpoint.as_ref().map(|e| e.0.clone());
                        observation_fields(&mut row, rule, facts, endpoint.as_deref());
                        if rule.state() == Some(ResolvedState::ExcludedObservation) {
                            audit.exclusion_reason = request
                                .observations
                                .exclusion
                                .as_ref()
                                .map(|e| row.text(&e.reason).to_owned());
                        }
                    }
                    let value = row.text(&request.observations.value);
                    sentinel_values_kept += usize::from(
                        rule == Some(AdppkRule::ObservedRecord)
                            && value.parse::<f64>() == Ok(MISSING_CODE),
                    );
                }
            }
            if let Some(facts) = facts {
                if facts.value == ValueFact::Placeholder {
                    row.normalizations
                        .push(AdppkNormalization::PlaceholderDropped);
                } else if facts.value == ValueFact::Missing
                    && !row.text(&request.observations.value).is_empty()
                {
                    row.normalizations
                        .push(AdppkNormalization::MissingTokenBlanked);
                }
            }
        }
        if let TimeDeclaration::Elapsed {
            nominal: Some(nominal),
            ..
        } = &request.time
        {
            let left_out = nominal.rows == NominalTimeRows::Observations
                && matches!(
                    class,
                    Some(AdppkEventClass::Dose | AdppkEventClass::ResetThenDose)
                );
            if row.numeric(&nominal.column).number().is_some() {
                if left_out {
                    row.normalizations
                        .push(AdppkNormalization::NominalTimeLeftOut);
                } else {
                    row.put(names::NOMINAL_TIME, row.text(&nominal.column));
                }
            }
        }
        if let EventOrder::Column { column } = &request.event_order {
            if row.numeric(column).number().is_some() {
                row.put(names::ORDER, row.text(column));
            }
        }
        if let Some((text, key)) = &time {
            row.put(names::TIME, text.clone());
            if let (Some(subject), Some(kind)) = (&subject, kind) {
                groups
                    .entry((subject.clone(), key.clone()))
                    .or_default()
                    .push(Placed {
                        index,
                        kind,
                        endpoint: audit.endpoint.as_ref().map(|e| e.0.clone()),
                    });
            }
        }
        row.put(names::SUBJECT, subject.unwrap_or_default());
        audit.source_cells = cells
            .into_iter()
            .map(|column| (column.to_owned(), row.raw(column).to_owned()))
            .collect();
        if row.refusals.is_empty() {
            audit.state = audit.rule.and_then(AdppkRule::state);
        }
        audit.normalizations = std::mem::take(&mut row.normalizations);
        refusals.append(&mut row.refusals);
        written.push(row.out);
        audits.push(audit);
    }
    write_orders(
        table,
        request,
        groups,
        &mut written,
        &mut audits,
        &mut refusals,
    );
    let normalized = written
        .iter()
        .enumerate()
        .map(|(index, cells)| {
            plan.columns
                .iter()
                .map(|column| {
                    if column.name.starts_with("MANTRA_") {
                        cells.get(column.name.as_str()).cloned().unwrap_or_default()
                    } else {
                        table.cell(index, &column.name).to_owned()
                    }
                })
                .collect()
        })
        .collect();
    RowPass {
        audits,
        refusals,
        normalized,
        doses_marked_observed,
        sentinel_values_kept,
    }
}
