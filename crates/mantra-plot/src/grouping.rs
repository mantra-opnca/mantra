//! Colour and panels by named variables (issue #441, `docs/plotting.md` "Grouping"): one request,
//! read the same way by every record-level builder.
//!
//! A variable is resolved for each row that carries a record's identity (`Figure::push_series`'s
//! subject, source row, replicate and endpoint columns): the subject, endpoint, record state,
//! replicate, occasion (the model's own occasion rule), a dose group, or a declared covariate of the
//! event document read at the record's time. A column the figure already holds (a forest's run, a
//! QSP view's experiment) is read as it is. A variable neither the figure nor its records can be
//! joined to is refused by name, never dropped.
//!
//! [`apply`] encodes a drawn figure's records; [`regroup`] builds a figure whose marks are a
//! statistic of its records (a histogram, a QQ line, an envelope) once per group, so a group's
//! statistic is formed from its own records only, then joins the parts. A builder whose statistic
//! belongs to an analysis request (a VPC's strata, shrinkage) refuses grouping and names where it
//! goes (`refuse`). With nothing requested, nothing changes: a figure keeps its bytes.

use crate::{
    ColorScale, Column, DataTable, EmptyPanels, Facet, FacetScales, FacetVariable, Figure, Geom,
    PaletteKind, PanelKey, PanelNote, RecordIdentity, SeriesRole,
};
use mantra_data::declared_values::{DeclaredValueType, SeriesValue};
use mantra_data::{CanonicalEventDocument, EventKind};
use std::collections::{BTreeMap, BTreeSet};

/// The most colours a discrete colour scale is drawn with unless `--max-levels` says otherwise.
pub const DEFAULT_MAX_COLOURS: usize = 8;
/// The most levels a panel variable is drawn with unless `--max-levels` says otherwise.
pub const DEFAULT_MAX_PANELS: usize = 12;
/// The level of a record with no value of the variable: drawn, named and counted.
pub const NO_VALUE: &str = "(no value)";

/// A variable records are coloured or panelled by.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Variable {
    Subject,
    Endpoint,
    RecordState,
    Replicate,
    /// The occasion a record falls in under the model's own occasion rule.
    Occasion,
    /// The subject's dose amounts, distinct, in record order.
    DoseGroup,
    /// A column of the figure, else a declared covariate or series of the event document.
    Named(String),
}

impl Variable {
    pub fn parse(text: &str) -> Result<Self, String> {
        let text = text.trim();
        if text.is_empty() {
            return Err("a grouping variable needs a name".into());
        }
        Ok(match text {
            "subject" => Self::Subject,
            "endpoint" => Self::Endpoint,
            "record_state" => Self::RecordState,
            "replicate" => Self::Replicate,
            "occasion" => Self::Occasion,
            "dose_group" => Self::DoseGroup,
            other => Self::Named(other.to_string()),
        })
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Subject => "subject",
            Self::Endpoint => "endpoint",
            Self::RecordState => "record_state",
            Self::Replicate => "replicate",
            Self::Occasion => "occasion",
            Self::DoseGroup => "dose_group",
            Self::Named(name) => name,
        }
    }

    /// The column the variable's levels are written to.
    pub fn column(&self) -> String {
        format!("by:{}", self.name())
    }
}

/// What a figure is grouped by (`--color-by`, `--facet-by`, `--max-levels`, `--cuts`,
/// `--continuous-color`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GroupingRequest {
    pub color: Option<Variable>,
    /// One or two panel variables: one wraps, two are rows by columns.
    pub facet: Vec<Variable>,
    /// A declared cap: the first `n - 1` levels kept, the rest drawn as one level named in the
    /// notes. Absent, a variable with more levels than the default is refused.
    pub max_levels: Option<usize>,
    /// Declared cut points of a numeric variable, ascending: its levels are the intervals.
    pub cuts: BTreeMap<String, Vec<f64>>,
    /// The colour variable, numeric, drawn on a continuous colour scale.
    pub continuous: bool,
}

impl GroupingRequest {
    pub fn is_empty(&self) -> bool {
        self.color.is_none() && self.facet.is_empty()
    }

    /// The variables named, colour first.
    pub fn variables(&self) -> Vec<&Variable> {
        self.color.iter().chain(self.facet.iter()).collect()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.facet.len() > 2 {
            return Err(format!(
                "--facet-by names at most two variables (rows by columns), got {}",
                self.facet.len()
            ));
        }
        if self.facet.len() == 2 && self.facet[0] == self.facet[1] {
            return Err(format!("--facet-by names `{}` twice", self.facet[0].name()));
        }
        if let Some(color) = &self.color {
            if self.facet.contains(color) {
                return Err(format!(
                    "`{}` is both the colour and a panel variable: one encoding says it",
                    color.name()
                ));
            }
        }
        if self.max_levels.is_some_and(|n| n < 2) {
            return Err("--max-levels must be at least 2".into());
        }
        let named: BTreeSet<&str> = self.variables().iter().map(|v| v.name()).collect();
        for (name, cuts) in &self.cuts {
            if !named.contains(name.as_str()) {
                return Err(format!(
                    "--cuts names `{name}`, which is neither the colour nor a panel variable"
                ));
            }
            if cuts.is_empty() || cuts.iter().any(|c| !c.is_finite()) {
                return Err(format!("--cuts {name}: finite cut points are required"));
            }
            if cuts.windows(2).any(|w| w[0] >= w[1]) {
                return Err(format!("--cuts {name}: the cut points must increase"));
            }
        }
        if self.continuous {
            let Some(color) = &self.color else {
                return Err("--continuous-color needs --color-by".into());
            };
            if self.cuts.contains_key(color.name()) {
                return Err(format!(
                    "`{}` is declared both binned (--cuts) and continuous (--continuous-color)",
                    color.name()
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Value {
    Text(String),
    Number(f64),
}

/// A declared covariate of an event document: its values by subject (a time-invariant one at
/// `-inf`; a series' changes in compiled order).
#[derive(Debug, Clone)]
struct CovariateValues {
    series: bool,
    unit: Option<String>,
    levels: Option<Vec<String>>,
    by_subject: BTreeMap<String, Vec<(f64, Value)>>,
}

/// One record of the source a figure was built from, for the counts of records it does not draw.
#[derive(Debug, Clone)]
pub struct CountedRecord {
    pub identity: RecordIdentity,
    /// The record's state as the report names it (`observed`, `missing`, ...).
    pub state: String,
}

/// What records are joined to: the event document they came from, and the model's occasion rule.
#[derive(Debug, Clone)]
pub struct RecordContext {
    events: bool,
    times: BTreeMap<(String, u64), f64>,
    covariates: BTreeMap<String, CovariateValues>,
    measured: BTreeSet<String>,
    dose_groups: BTreeMap<String, String>,
    occasions: Result<BTreeMap<(String, u64), String>, String>,
    universe: Vec<CountedRecord>,
}

impl Default for RecordContext {
    fn default() -> Self {
        Self {
            events: false,
            times: BTreeMap::new(),
            covariates: BTreeMap::new(),
            measured: BTreeSet::new(),
            dose_groups: BTreeMap::new(),
            occasions: Err(occasion_without_model()),
            universe: Vec::new(),
        }
    }
}

impl RecordContext {
    /// A context with no event document: only a figure's own columns and the identity columns.
    pub fn without_events() -> Self {
        Self::default()
    }

    /// The event document's records (compiled, so a series is read in record order), and the
    /// model's occasion rule where a plan is given.
    pub fn from_events(
        document: &CanonicalEventDocument,
        plan: Option<&mantra_model::ExecutableModelPlan>,
    ) -> Result<Self, String> {
        let population =
            mantra_data::compile_event_document(document).map_err(|e| e.to_string())?;
        let mut context = Self {
            events: true,
            ..Self::default()
        };
        for record in &document.records {
            context.times.insert(
                (record.subject.0.clone(), record.source_row as u64),
                record.time,
            );
        }
        for declaration in &document.covariates {
            context.covariates.insert(
                declaration.id.clone(),
                CovariateValues {
                    series: false,
                    unit: declared_unit(&declaration.value),
                    levels: declared_levels(&declaration.value),
                    by_subject: BTreeMap::new(),
                },
            );
        }
        for declaration in &document.series {
            if matches!(declaration.value, DeclaredValueType::Marker) {
                continue;
            }
            context.covariates.insert(
                declaration.id.clone(),
                CovariateValues {
                    series: true,
                    unit: declared_unit(&declaration.value),
                    levels: declared_levels(&declaration.value),
                    by_subject: BTreeMap::new(),
                },
            );
        }
        context.measured = document
            .measured_covariates
            .iter()
            .map(|c| c.id.clone())
            .collect();
        let amount_unit = document.units.as_ref().map(|u| u.amount.clone());
        for subject in &population.subjects {
            let id = subject.subject.0.clone();
            let mut amounts: Vec<String> = Vec::new();
            for record in &subject.events {
                match &record.event {
                    EventKind::CovariateValue {
                        covariate,
                        value: Some(value),
                        ..
                    } => {
                        if let Some(c) = context.covariates.get_mut(covariate) {
                            c.by_subject
                                .entry(id.clone())
                                .or_default()
                                .push((f64::NEG_INFINITY, series_value(value)));
                        }
                    }
                    EventKind::SeriesEvent {
                        series,
                        value: Some(value),
                        ..
                    } => {
                        if let Some(c) = context.covariates.get_mut(series) {
                            c.by_subject
                                .entry(id.clone())
                                .or_default()
                                .push((record.time, series_value(value)));
                        }
                    }
                    EventKind::Dose { amount, rate, .. } => {
                        let label = match (amount, rate) {
                            (Some(a), _) => format_number(*a),
                            (None, Some(r)) => format!("rate {}", format_number(*r)),
                            (None, None) => "(no amount)".to_string(),
                        };
                        if !amounts.contains(&label) {
                            amounts.push(label);
                        }
                    }
                    _ => {}
                }
            }
            let label = if amounts.is_empty() {
                "no dose".to_string()
            } else {
                let joined = amounts.join(" / ");
                match &amount_unit {
                    Some(unit) if !unit.is_empty() => format!("{joined} {unit}"),
                    _ => joined,
                }
            };
            context.dose_groups.insert(id, label);
        }
        if let Some(plan) = plan {
            context.occasions = occasions_of(plan, &population);
        }
        Ok(context)
    }

    /// The source's records, so each group also counts the records the figure does not draw.
    pub fn with_universe(mut self, records: Vec<CountedRecord>) -> Self {
        self.universe = records;
        self
    }

    fn value(&self, variable: &Variable, row: &RowIdentity) -> Result<Option<Value>, String> {
        Ok(match variable {
            Variable::Subject => row.subject.clone().map(Value::Text),
            Variable::Endpoint => row.endpoint.clone().map(Value::Text),
            Variable::RecordState => row.state.clone().map(Value::Text),
            Variable::Replicate => row.replicate.map(|r| Value::Number(r as f64)),
            Variable::Occasion => {
                let occasions = self.occasions.as_ref().map_err(Clone::clone)?;
                match (&row.subject, row.source_row) {
                    (Some(s), Some(r)) => occasions.get(&(s.clone(), r)).cloned().map(Value::Text),
                    _ => None,
                }
            }
            Variable::DoseGroup => {
                if !self.events {
                    return Err(
                        "`dose_group` is derived from the event document's doses: give \
                                --grouping-events, or a run bundle"
                            .into(),
                    );
                }
                row.subject
                    .as_ref()
                    .and_then(|s| self.dose_groups.get(s))
                    .cloned()
                    .map(Value::Text)
            }
            Variable::Named(name) => {
                if !self.events {
                    return Err(format!(
                        "the figure has no column `{name}`, and a covariate is read from an event \
                         document: give --grouping-events, or a run bundle"
                    ));
                }
                if self.measured.contains(name) {
                    return Err(format!(
                        "`{name}` is a covariate measured with error: it has no value at a record"
                    ));
                }
                let Some(covariate) = self.covariates.get(name) else {
                    let declared: Vec<&str> = self.covariates.keys().map(String::as_str).collect();
                    return Err(format!(
                        "the figure has no column `{name}` and the events declare no covariate or \
                         series `{name}` (declared: {})",
                        if declared.is_empty() {
                            "none".to_string()
                        } else {
                            declared.join(", ")
                        }
                    ));
                };
                let Some(subject) = &row.subject else {
                    return Ok(None);
                };
                let values = covariate.by_subject.get(subject);
                if !covariate.series {
                    values.and_then(|v| v.first()).map(|(_, v)| v.clone())
                } else {
                    let time = row.time.or_else(|| {
                        row.source_row
                            .and_then(|r| self.times.get(&(subject.clone(), r)).copied())
                    });
                    match (values, time) {
                        (Some(values), Some(time)) => values
                            .iter()
                            .rev()
                            .find(|(t, _)| *t <= time)
                            .map(|(_, v)| v.clone()),
                        _ => None,
                    }
                }
            }
        })
    }

    /// How a named variable is read, for the figure's notes.
    fn definition(&self, variable: &Variable) -> Option<String> {
        match variable {
            Variable::DoseGroup => Some(
                "dose_group: each subject's distinct dose amounts, in record order".to_string(),
            ),
            Variable::Occasion => {
                Some("occasion: each record's occasion under the model's occasion rule".into())
            }
            Variable::Named(name) => self.covariates.get(name).map(|c| {
                let unit = c.unit.as_deref().map(|u| format!(" ({u})")).unwrap_or_default();
                if c.series {
                    format!(
                        "{name}{unit}: the series' value in force at each record, its last value at \
                         or before the record's time; a record before its first value has none"
                    )
                } else {
                    format!("{name}{unit}: each subject's declared time-invariant value")
                }
            }),
            _ => None,
        }
    }

    fn declared_levels(&self, variable: &Variable) -> Option<&[String]> {
        match variable {
            Variable::Named(name) => self.covariates.get(name)?.levels.as_deref(),
            _ => None,
        }
    }

    fn unit(&self, variable: &Variable) -> Option<String> {
        match variable {
            Variable::Named(name) => self.covariates.get(name)?.unit.clone(),
            _ => None,
        }
    }
}

fn occasion_without_model() -> String {
    "`occasion` is read through the model's occasion rule: give --grouping-model, or a run bundle"
        .to_string()
}

fn occasions_of(
    plan: &mantra_model::ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
) -> Result<BTreeMap<(String, u64), String>, String> {
    let Some(block) = plan.occasion_block.as_ref() else {
        return Err("the model declares no occasions".to_string());
    };
    let mantra_model::OccasionBoundaries::Observed(rule) = &block.boundaries else {
        return Err(
            "the model's occasions are inferred (issue #293), not read from the events: no record \
             has an occasion to group by"
                .to_string(),
        );
    };
    let mut out = BTreeMap::new();
    for subject in &population.subjects {
        let schedule = mantra_engine::occasions::build_subject_schedule(rule, subject)
            .map_err(|e| e.to_string())?;
        for (record, occasion) in subject.events.iter().zip(&schedule.record_occasion) {
            let label = schedule
                .occasions
                .get(*occasion)
                .map(|o| o.label.clone())
                .unwrap_or_else(|| (occasion + 1).to_string());
            out.insert((subject.subject.0.clone(), record.source_row as u64), label);
        }
    }
    Ok(out)
}

fn declared_unit(value: &DeclaredValueType) -> Option<String> {
    match value {
        DeclaredValueType::Numeric { unit, .. } => Some(unit.clone()),
        _ => None,
    }
}

fn declared_levels(value: &DeclaredValueType) -> Option<Vec<String>> {
    match value {
        DeclaredValueType::Categorical { levels } => Some(levels.clone()),
        _ => None,
    }
}

fn series_value(value: &SeriesValue) -> Value {
    match value {
        SeriesValue::Number(v) => Value::Number(*v),
        SeriesValue::Level(l) => Value::Text(l.clone()),
    }
}

fn format_number(value: f64) -> String {
    format!("{value}")
}

/// A row's identity as the figure's columns state it, with the record state of the layer that
/// draws it.
#[derive(Debug, Clone, Default)]
pub struct RowIdentity {
    pub subject: Option<String>,
    pub source_row: Option<u64>,
    pub replicate: Option<u64>,
    pub endpoint: Option<String>,
    pub state: Option<String>,
    /// The record's time where the row states it (a simulated grid record has no source row
    /// in the events).
    pub time: Option<f64>,
}

impl RowIdentity {
    pub fn of(identity: &RecordIdentity, state: Option<&str>) -> Self {
        Self {
            subject: identity.subject.clone(),
            source_row: identity.source_row,
            replicate: identity.replicate,
            endpoint: identity.endpoint.clone(),
            state: state.map(str::to_string),
            time: None,
        }
    }
}

/// A record-carrying role's name, as a report names the state.
fn role_name(role: SeriesRole) -> String {
    serde_json::to_value(role)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| "other".into())
}

/// How one variable is drawn: its levels and each value's level, or a number on a colour bar.
#[derive(Debug, Clone)]
enum Encoding {
    Levels {
        levels: Vec<String>,
        notes: Vec<String>,
    },
    Continuous {
        unit: Option<String>,
    },
}

/// The levels of `values` for `variable`, under the request's cuts, cap and continuity.
/// What names a value's level: `None` where the value takes no level.
type LevelOf = Box<dyn Fn(&Option<Value>) -> Option<String>>;

fn encode(
    variable: &Variable,
    values: &[&Option<Value>],
    request: &GroupingRequest,
    context: &RecordContext,
    as_color: bool,
) -> Result<(Encoding, LevelOf), String> {
    let name = variable.name().to_string();
    let numeric = values
        .iter()
        .filter_map(|v| v.as_ref())
        .all(|v| matches!(v, Value::Number(_)));
    let present = values.iter().any(|v| v.is_some());
    let missing = values.iter().filter(|v| v.is_none()).count();
    let mut notes = Vec::new();
    if let Some(cuts) = request.cuts.get(&name) {
        if !numeric || !present {
            return Err(format!(
                "--cuts {name}: `{name}` is not numeric, so it has no cut points"
            ));
        }
        let labels = bin_labels(cuts);
        let cuts = cuts.clone();
        let label_of = {
            let labels = labels.clone();
            move |v: &Option<Value>| -> Option<String> {
                match v {
                    Some(Value::Number(x)) => {
                        let i = cuts.iter().take_while(|c| *x >= **c).count();
                        Some(labels[i].clone())
                    }
                    _ => Some(NO_VALUE.to_string()),
                }
            }
        };
        let mut levels = labels;
        if missing > 0 {
            levels.push(NO_VALUE.into());
        }
        notes.push(format!(
            "{name}: binned at the declared cut points (a value at a cut point is in the bin above it)"
        ));
        return Ok((Encoding::Levels { levels, notes }, Box::new(label_of)));
    }
    if numeric && present && as_color && request.continuous {
        return Ok((
            Encoding::Continuous {
                unit: context.unit(variable),
            },
            Box::new(|_| None),
        ));
    }
    let text_of = |v: &Value| match v {
        Value::Text(t) => t.clone(),
        Value::Number(x) => format_number(*x),
    };
    let mut levels: Vec<String> = Vec::new();
    if numeric {
        let mut numbers: Vec<f64> = values
            .iter()
            .filter_map(|v| match v {
                Some(Value::Number(x)) => Some(*x),
                _ => None,
            })
            .collect();
        numbers.sort_by(f64::total_cmp);
        numbers.dedup();
        levels = numbers.iter().map(|x| format_number(*x)).collect();
    } else {
        let met: Vec<String> = {
            let mut met = Vec::new();
            for v in values.iter().filter_map(|v| v.as_ref()) {
                let t = text_of(v);
                if !met.contains(&t) {
                    met.push(t);
                }
            }
            met
        };
        if let Some(declared) = context.declared_levels(variable) {
            levels.extend(declared.iter().filter(|l| met.contains(l)).cloned());
            levels.extend(met.into_iter().filter(|l| !declared.contains(l)));
        } else {
            levels = met;
        }
    }
    let limit = request.max_levels.unwrap_or(if as_color {
        DEFAULT_MAX_COLOURS
    } else {
        DEFAULT_MAX_PANELS
    });
    let mut kept: Option<BTreeSet<String>> = None;
    if levels.len() > limit {
        if request.max_levels.is_none() {
            let hint = if numeric {
                format!(", bin it with --cuts {name}=A,B,...")
            } else {
                String::new()
            };
            let colour = if as_color && numeric {
                ", or draw it on a continuous scale with --continuous-color"
            } else {
                ""
            };
            return Err(format!(
                "`{name}` has {} levels, more than the {limit} a {} shows: declare --max-levels N to \
                 cap it (the levels past the first N - 1 drawn as one){hint}{colour}",
                levels.len(),
                if as_color { "colour scale" } else { "panel grid" }
            ));
        }
        let rest = levels.len() - (limit - 1);
        let first: Vec<String> = levels[..limit - 1].to_vec();
        let other = format!("other ({rest} levels)");
        notes.push(format!(
            "{name}: capped at --max-levels {limit}; the last {rest} levels drawn as `{other}`"
        ));
        kept = Some(first.iter().cloned().collect());
        levels = first;
        levels.push(other);
    }
    let other = levels.last().cloned().unwrap_or_default();
    if missing > 0 {
        levels.push(NO_VALUE.into());
        notes.push(format!(
            "{missing} {} no {name}, drawn as {NO_VALUE}",
            if missing == 1 { "row has" } else { "rows have" }
        ));
    }
    let label_of = move |v: &Option<Value>| -> Option<String> {
        let text = match v {
            Some(Value::Text(t)) => t.clone(),
            Some(Value::Number(x)) => format_number(*x),
            None => return Some(NO_VALUE.to_string()),
        };
        match &kept {
            Some(kept) if !kept.contains(&text) => Some(other.clone()),
            _ => Some(text),
        }
    };
    Ok((Encoding::Levels { levels, notes }, Box::new(label_of)))
}

fn bin_labels(cuts: &[f64]) -> Vec<String> {
    let mut labels = vec![format!("< {}", format_number(cuts[0]))];
    for w in cuts.windows(2) {
        labels.push(format!(
            "[{}, {})",
            format_number(w[0]),
            format_number(w[1])
        ));
    }
    labels.push(format!(">= {}", format_number(*cuts.last().unwrap())));
    labels
}

/// Whether a layer's marks are records in a state (counted per group), not a prediction or a
/// statistic of them.
fn is_record_role(role: SeriesRole) -> bool {
    matches!(
        role,
        SeriesRole::Observed
            | SeriesRole::Censored
            | SeriesRole::Excluded
            | SeriesRole::Missing
            | SeriesRole::Aggregate
            | SeriesRole::Simulated
            | SeriesRole::Failed
    )
}

/// The tables whose rows are records in a state, with that state: the first record layer's role.
fn record_tables(figure: &Figure) -> BTreeMap<String, String> {
    let mut states = BTreeMap::new();
    for layer in figure.layers.iter().filter(|l| is_record_role(l.role)) {
        if let Some(table) = &layer.table {
            states
                .entry(table.clone())
                .or_insert_with(|| role_name(layer.role));
        }
    }
    states
}

/// The record state of each table: the role of the first record layer that reads it.
fn table_states(figure: &Figure) -> BTreeMap<String, String> {
    let mut states = BTreeMap::new();
    for layer in &figure.layers {
        if let Some(table) = &layer.table {
            states
                .entry(table.clone())
                .or_insert_with(|| role_name(layer.role));
        }
    }
    states
}

fn row_identity(table: &DataTable, row: usize, state: Option<&String>) -> RowIdentity {
    let text = |name: &str| {
        table
            .column(name)
            .and_then(|c| c.values.text_at(row).map(str::to_string))
    };
    let number = |name: &str| table.column(name).and_then(|c| c.values.number_at(row));
    RowIdentity {
        subject: text("subject"),
        source_row: number("source_row").map(|r| r as u64),
        replicate: number("replicate").map(|r| r as u64),
        endpoint: text("endpoint"),
        state: state.cloned(),
        time: None,
    }
}

fn carries_records(table: &DataTable) -> bool {
    table.column("subject").is_some()
}

/// The figure's tables' values of `variable`: a column of that name where a table holds one, else
/// each record row's resolved value. Tables with neither are not grouped (references, shared
/// summaries: drawn in every panel, in their own colour).
fn resolve_tables(
    figure: &Figure,
    variable: &Variable,
    context: &RecordContext,
) -> Result<BTreeMap<String, Vec<Option<Value>>>, String> {
    let states = table_states(figure);
    // A panel variable is also named by its label (the QSP view's `experiment` is its `subject`).
    let alias: Option<String> = figure.facet.as_ref().and_then(|f| {
        f.variables()
            .into_iter()
            .find(|v| v.label == variable.name() && v.column != variable.name())
            .map(|v| v.column.clone())
    });
    let mut out = BTreeMap::new();
    for table in &figure.tables {
        if variable.name().starts_with("by:") {
            continue;
        }
        let named = alias
            .as_deref()
            .and_then(|a| table.column(a))
            .or_else(|| table.column(variable.name()));
        if let Some(column) = named {
            let values = (0..table.rows())
                .map(|r| {
                    column
                        .values
                        .number_at(r)
                        .map(Value::Number)
                        .or_else(|| column.values.text_at(r).map(|t| Value::Text(t.into())))
                })
                .collect();
            out.insert(table.id.clone(), values);
            continue;
        }
        if !carries_records(table) {
            continue;
        }
        let mut values = Vec::with_capacity(table.rows());
        for r in 0..table.rows() {
            let row = row_identity(table, r, states.get(&table.id));
            values.push(context.value(variable, &row)?);
        }
        out.insert(table.id.clone(), values);
    }
    if out.is_empty() {
        let columns: BTreeSet<&str> = figure
            .tables
            .iter()
            .flat_map(|t| t.columns.iter().map(|c| c.name.as_str()))
            .filter(|c| !c.starts_with("by:"))
            .collect();
        return Err(format!(
            "the figure has no column `{}` and no records to join it to (its columns: {})",
            variable.name(),
            columns.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    Ok(out)
}

/// Colours and panels `figure`'s records by the request's variables. Nothing changes when nothing
/// is requested. A figure whose colours already show a variable refuses a colour, never replaces
/// it; a figure already in panels takes at most two panel variables in all.
pub fn apply(
    figure: &mut Figure,
    request: &GroupingRequest,
    context: &RecordContext,
) -> Result<(), String> {
    if request.is_empty() {
        return Ok(());
    }
    request.validate()?;
    refuse_repeated(figure, request)?;
    let mut encodings = Vec::new();
    for variable in request.variables() {
        let as_color = request.color.as_ref() == Some(variable);
        let values = resolve_tables(figure, variable, context)?;
        let all: Vec<&Option<Value>> = values.values().flatten().collect();
        let (encoding, label_of) = encode(variable, &all, request, context, as_color)?;
        for table in &mut figure.tables {
            let Some(values) = values.get(&table.id) else {
                continue;
            };
            let column = match &encoding {
                Encoding::Levels { levels, .. } => {
                    let codes = values
                        .iter()
                        .map(|v| {
                            label_of(v)
                                .and_then(|l| levels.iter().position(|x| *x == l))
                                .map(|i| i as u32)
                        })
                        .collect();
                    Column::category(variable.column(), levels.clone(), codes)
                }
                Encoding::Continuous { .. } => Column::number(
                    variable.column(),
                    values
                        .iter()
                        .map(|v| match v {
                            Some(Value::Number(x)) => Some(*x),
                            _ => None,
                        })
                        .collect(),
                ),
            };
            table.columns.push(column);
        }
        encodings.push((variable.clone(), encoding, as_color));
    }
    encode_figure(figure, request, context, &encodings)
}

/// A variable the figure is already in panels by is not drawn again, as a colour or a panel.
fn refuse_repeated(figure: &Figure, request: &GroupingRequest) -> Result<(), String> {
    let Some(facet) = &figure.facet else {
        return Ok(());
    };
    for variable in request.variables() {
        if let Some(v) = facet
            .variables()
            .into_iter()
            .find(|v| v.label == variable.name() || v.column == variable.name())
        {
            return Err(format!(
                "the figure is already in panels by {}: grouping by `{}` would say it twice",
                v.label,
                variable.name()
            ));
        }
    }
    Ok(())
}

/// Maps the `by:` columns to the fill and the facet, and writes each group's counts.
fn encode_figure(
    figure: &mut Figure,
    request: &GroupingRequest,
    context: &RecordContext,
    encodings: &[(Variable, Encoding, bool)],
) -> Result<(), String> {
    let mut facet_variables: Vec<FacetVariable> = Vec::new();
    let mut scales = FacetScales::Fixed;
    if let Some(existing) = figure.facet.take() {
        scales = existing.scales();
        facet_variables.extend(existing.variables().into_iter().cloned());
    }
    for (variable, encoding, as_color) in encodings {
        for note in match encoding {
            Encoding::Levels { notes, .. } => notes.clone(),
            Encoding::Continuous { .. } => Vec::new(),
        } {
            figure.notes.push(note);
        }
        if let Some(definition) = context.definition(variable) {
            figure.notes.push(definition);
        }
        let column = variable.column();
        if *as_color {
            if let Some(existing) = &figure.fill {
                let label = match existing {
                    ColorScale::Continuous { label, .. } | ColorScale::Discrete { label, .. } => {
                        label.clone()
                    }
                };
                return Err(format!(
                    "the figure's colours already show {label}: colour by `{}` is refused, not \
                     substituted; panel by it with --facet-by",
                    variable.name()
                ));
            }
            figure.fill = Some(match encoding {
                Encoding::Levels { levels, .. } => ColorScale::Discrete {
                    label: variable.name().to_string(),
                    levels: levels.clone(),
                },
                Encoding::Continuous { unit } => {
                    let mut scale =
                        ColorScale::continuous(variable.name(), PaletteKind::Sequential);
                    if let ColorScale::Continuous { unit: u, .. } = &mut scale {
                        *u = unit.clone();
                    }
                    scale
                }
            });
            let carrying: BTreeSet<String> = figure
                .tables
                .iter()
                .filter(|t| t.column(&column).is_some())
                .map(|t| t.id.clone())
                .collect();
            let mut regrouped: BTreeMap<String, String> = BTreeMap::new();
            for layer in &mut figure.layers {
                let Some(table_id) = layer.table.clone() else {
                    continue;
                };
                if !carrying.contains(&table_id) {
                    continue;
                }
                if let Some(fill) = &layer.mapping.fill {
                    return Err(format!(
                        "layer `{}` already colours its marks by `{fill}`: colour by `{}` is refused",
                        layer.name,
                        variable.name()
                    ));
                }
                layer.mapping.fill = Some(column.clone());
                let joined = matches!(
                    layer.geom,
                    Geom::Line | Geom::Step { .. } | Geom::Ribbon | Geom::Area { .. }
                );
                if joined {
                    match layer.mapping.group.clone() {
                        None => layer.mapping.group = Some(column.clone()),
                        Some(group) => {
                            let name = format!("{column}:{group}");
                            regrouped.insert(table_id.clone(), group);
                            layer.mapping.group = Some(name);
                        }
                    }
                }
            }
            // A joined layer already grouped (a line per subject) is grouped by both, so a line
            // breaks where its level changes and each piece takes its level's colour.
            for (table_id, group) in regrouped {
                let Some(table) = figure.tables.iter_mut().find(|t| t.id == table_id) else {
                    continue;
                };
                let name = format!("{column}:{group}");
                if table.column(&name).is_some() {
                    continue;
                }
                let data = (0..table.rows())
                    .map(|r| {
                        let g = table
                            .column(&group)
                            .and_then(|c| c.values.text_at(r).map(str::to_string))
                            .unwrap_or_default();
                        let l = table
                            .column(&column)
                            .and_then(|c| {
                                c.values
                                    .text_at(r)
                                    .map(str::to_string)
                                    .or_else(|| c.values.number_at(r).map(format_number))
                            })
                            .unwrap_or_default();
                        Some(format!("{g} \u{b7} {l}"))
                    })
                    .collect();
                table
                    .columns
                    .push(Column::text(name, crate::ColumnRole::Value, data));
            }
            if let Encoding::Levels { levels, .. } = encoding {
                let counts: BTreeMap<String, String> =
                    level_counts(figure, std::slice::from_ref(&column), context)
                        .into_iter()
                        .filter_map(|(key, text)| Some((key.into_iter().next()?, text)))
                        .collect();
                for level in levels {
                    if let Some(text) = counts.get(level) {
                        figure
                            .notes
                            .push(format!("{} = {level}: {text}", variable.name()));
                    }
                }
            }
        } else {
            let Encoding::Levels { levels, .. } = encoding else {
                unreachable!("a panel variable is always drawn by levels")
            };
            facet_variables.push(FacetVariable {
                column,
                label: variable.name().to_string(),
                levels: levels.clone(),
            });
        }
    }
    if facet_variables.len() > 2 {
        let existing: Vec<&str> = facet_variables[..facet_variables.len() - request.facet.len()]
            .iter()
            .map(|v| v.label.as_str())
            .collect();
        return Err(format!(
            "the figure is already in panels by {}: at most two panel variables in all, so \
             --facet-by may name {} more",
            existing.join(" and "),
            2usize.saturating_sub(existing.len())
        ));
    }
    if !request.facet.is_empty() {
        let columns: Vec<String> = facet_variables.iter().map(|v| v.column.clone()).collect();
        let mut counts = level_counts(figure, &columns, context);
        counts.sort_by_key(|(key, _)| {
            key.iter()
                .zip(&facet_variables)
                .map(|(l, v)| v.levels.iter().position(|x| x == l).unwrap_or(usize::MAX))
                .collect::<Vec<_>>()
        });
        for (key, text) in counts {
            figure.panel_notes.push(PanelNote {
                panel: PanelKey(columns.iter().cloned().zip(key).collect()),
                text,
            });
        }
    }
    figure.facet = match facet_variables.len() {
        0 => None,
        1 => {
            let n = facet_variables[0].levels.len();
            Some(Facet::Wrap {
                variables: facet_variables,
                columns: (n as f64).sqrt().ceil().max(1.0) as u32,
                scales,
                empty: EmptyPanels::Show,
            })
        }
        _ => {
            let cols = facet_variables.pop();
            let rows = facet_variables.pop();
            Some(Facet::Grid {
                rows,
                cols,
                scales,
                empty: EmptyPanels::Show,
            })
        }
    };
    Ok(())
}

/// Each level combination's drawn records by state, and the source's records it does not draw.
fn level_counts(
    figure: &Figure,
    columns: &[String],
    context: &RecordContext,
) -> Vec<(Vec<String>, String)> {
    let states = record_tables(figure);
    let mut drawn: BTreeMap<Vec<String>, BTreeMap<String, usize>> = BTreeMap::new();
    let mut drawn_keys: BTreeSet<(String, u64, Option<String>)> = BTreeSet::new();
    let mut order: Vec<Vec<String>> = Vec::new();
    for table in figure.tables.iter().filter(|t| carries_records(t)) {
        let Some(state) = states.get(&table.id) else {
            continue;
        };
        if !columns.iter().all(|c| table.column(c).is_some()) {
            continue;
        }
        for r in 0..table.rows() {
            let key: Vec<String> = columns
                .iter()
                .map(|c| {
                    table
                        .column(c)
                        .and_then(|col| col.values.text_at(r).map(str::to_string))
                        .unwrap_or_else(|| NO_VALUE.into())
                })
                .collect();
            if !order.contains(&key) {
                order.push(key.clone());
            }
            *drawn
                .entry(key)
                .or_default()
                .entry(state.clone())
                .or_default() += 1;
            let id = row_identity(table, r, None);
            if let (Some(s), Some(row)) = (id.subject, id.source_row) {
                drawn_keys.insert((s, row, id.endpoint));
            }
        }
    }
    // The source's records the figure does not draw, by state and by level: only for a single
    // grouping column whose level each record resolves to (a panel by two variables states its
    // drawn records).
    let mut undrawn: BTreeMap<Vec<String>, BTreeMap<String, usize>> = BTreeMap::new();
    if !context.universe.is_empty() {
        let subjects: BTreeSet<String> = drawn_keys.iter().map(|k| k.0.clone()).collect();
        let endpoints: BTreeSet<Option<String>> = drawn_keys.iter().map(|k| k.2.clone()).collect();
        let level_of: BTreeMap<(String, u64, Option<String>), Vec<String>> = figure
            .tables
            .iter()
            .filter(|t| carries_records(t) && columns.iter().all(|c| t.column(c).is_some()))
            .flat_map(|t| {
                (0..t.rows()).filter_map(move |r| {
                    let id = row_identity(t, r, None);
                    let key: Vec<String> = columns
                        .iter()
                        .map(|c| {
                            t.column(c)
                                .and_then(|col| col.values.text_at(r).map(str::to_string))
                                .unwrap_or_else(|| NO_VALUE.into())
                        })
                        .collect();
                    Some(((id.subject?, id.source_row?, id.endpoint), key))
                })
            })
            .collect();
        // A subject-level key (every record of a subject in one level) reaches records not drawn.
        let subject_level: BTreeMap<String, Vec<String>> = {
            let mut by_subject: BTreeMap<String, BTreeSet<Vec<String>>> = BTreeMap::new();
            for ((s, _, _), key) in &level_of {
                by_subject.entry(s.clone()).or_default().insert(key.clone());
            }
            by_subject
                .into_iter()
                .filter(|(_, keys)| keys.len() == 1)
                .map(|(s, keys)| (s, keys.into_iter().next().unwrap()))
                .collect()
        };
        for record in &context.universe {
            let (Some(s), Some(row)) = (&record.identity.subject, record.identity.source_row)
            else {
                continue;
            };
            let endpoint = record.identity.endpoint.clone();
            if !subjects.contains(s) || !endpoints.contains(&endpoint) {
                continue;
            }
            if drawn_keys.contains(&(s.clone(), row, endpoint)) {
                continue;
            }
            let key = subject_level
                .get(s)
                .cloned()
                .unwrap_or_else(|| vec!["unresolved".into(); columns.len()]);
            *undrawn
                .entry(key)
                .or_default()
                .entry(record.state.clone())
                .or_default() += 1;
        }
    }
    order
        .into_iter()
        .map(|key| {
            let counts = drawn.get(&key).cloned().unwrap_or_default();
            let mut text = counts
                .iter()
                .map(|(state, n)| format!("{n} {state}"))
                .collect::<Vec<_>>()
                .join(", ")
                + " drawn";
            if let Some(not) = undrawn.get(&key) {
                text += &format!(
                    "; {} not drawn",
                    not.iter()
                        .map(|(state, n)| format!("{n} {state}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            (key, text)
        })
        .collect()
}

/// Refuses a grouping a builder cannot draw from its records, naming where it belongs.
pub fn refuse(request: &GroupingRequest, figure: &str, reason: &str) -> Result<(), String> {
    if request.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{figure} cannot be grouped by --color-by or --facet-by: {reason}"
    ))
}

/// A figure whose marks are a statistic of its records, built once per group from that group's
/// records only (issue #441), and its parts joined: each part's tables and layers under ids of
/// their own, with its levels as constant `by:` columns, then coloured and panelled as [`apply`]
/// does. A part `build` cannot draw is named in the notes. `allow_color: false` refuses a colour
/// (bars of several groups overlaid hide each other). `noun` names what an item is in the counts
/// (`record`, `estimate`).
pub fn regroup<T: Clone>(
    items: &[T],
    identity: impl Fn(&T) -> RowIdentity,
    request: &GroupingRequest,
    context: &RecordContext,
    allow_color: bool,
    noun: &str,
    build: impl Fn(&[T]) -> Result<Figure, String>,
) -> Result<Figure, String> {
    if request.is_empty() {
        return build(items);
    }
    request.validate()?;
    if request.color.is_some() && !allow_color {
        return Err(
            "this figure's marks are bars of a statistic: groups overlaid in colour would hide \
             each other; panel them with --facet-by"
                .into(),
        );
    }
    if request.continuous {
        return Err(
            "a statistic is formed per group, so its groups are levels: declare --cuts, not \
             --continuous-color"
                .into(),
        );
    }
    let rows: Vec<RowIdentity> = items.iter().map(&identity).collect();
    let mut encodings = Vec::new();
    let mut labels: Vec<Vec<String>> = vec![Vec::new(); items.len()];
    for variable in request.variables() {
        let as_color = request.color.as_ref() == Some(variable);
        let values: Vec<Option<Value>> = rows
            .iter()
            .map(|r| context.value(variable, r))
            .collect::<Result<_, _>>()?;
        if values.iter().all(Option::is_none) {
            return Err(format!(
                "no record of this figure has a value of `{}`",
                variable.name()
            ));
        }
        let all: Vec<&Option<Value>> = values.iter().collect();
        let (encoding, label_of) = encode(variable, &all, request, context, as_color)?;
        for (i, v) in values.iter().enumerate() {
            labels[i].push(label_of(v).unwrap_or_else(|| NO_VALUE.into()));
        }
        encodings.push((variable.clone(), encoding, as_color));
    }
    let level_order = |e: &Encoding| match e {
        Encoding::Levels { levels, .. } => levels.clone(),
        Encoding::Continuous { .. } => Vec::new(),
    };
    let orders: Vec<Vec<String>> = encodings.iter().map(|(_, e, _)| level_order(e)).collect();
    let mut keys: Vec<Vec<String>> = labels.clone();
    keys.sort_by_key(|k| {
        k.iter()
            .zip(&orders)
            .map(|(l, o)| o.iter().position(|x| x == l).unwrap_or(usize::MAX))
            .collect::<Vec<_>>()
    });
    keys.dedup();
    let mut joined: Option<Figure> = None;
    let mut part_notes: Vec<(String, Vec<String>)> = Vec::new();
    let mut undrawn = Vec::new();
    for (part, key) in keys.iter().enumerate() {
        let subset: Vec<T> = items
            .iter()
            .zip(&labels)
            .filter(|(_, l)| *l == key)
            .map(|(t, _)| t.clone())
            .collect();
        let describe = encodings
            .iter()
            .zip(key)
            .map(|((v, _, _), l)| format!("{} = {l}", v.name()))
            .collect::<Vec<_>>()
            .join(", ");
        let figure = match build(&subset) {
            Ok(figure) => figure,
            Err(reason) => {
                undrawn.push(format!("{describe}: not drawn ({reason})"));
                continue;
            }
        };
        let target = joined.get_or_insert_with(|| {
            let mut base = figure.clone();
            base.tables.clear();
            base.layers.clear();
            base.notes.clear();
            base.panel_notes.clear();
            base
        });
        if figure.fill.is_some() && request.color.is_some() {
            return Err(
                "the figure's colours already show another variable: colour by it is refused; \
                 panel by it with --facet-by"
                    .into(),
            );
        }
        let suffix = format!("g{part}");
        let mut ids: BTreeMap<String, String> = BTreeMap::new();
        for mut table in figure.tables.clone() {
            let rows = table.rows();
            for ((variable, encoding, _), level) in encodings.iter().zip(key) {
                let levels = level_order(encoding);
                let code = levels.iter().position(|l| l == level).map(|i| i as u32);
                table.columns.push(Column::category(
                    variable.column(),
                    levels,
                    vec![code; rows],
                ));
            }
            let id = format!("{}_{suffix}", table.id);
            ids.insert(table.id.clone(), id.clone());
            table.id = id;
            target.tables.push(table);
        }
        let layer_ids: BTreeMap<String, String> = figure
            .layers
            .iter()
            .map(|l| (l.id.clone(), format!("{}_{suffix}", l.id)))
            .collect();
        for mut layer in figure.layers.clone() {
            match &layer.table {
                Some(t) => layer.table = ids.get(t).cloned(),
                // A reference line is drawn once, in every panel.
                None if part > 0 => continue,
                None => {}
            }
            layer.id = layer_ids[&layer.id].clone();
            layer.attached_to = layer
                .attached_to
                .take()
                .and_then(|a| layer_ids.get(&a).cloned());
            if part > 0 && request.color.is_some() {
                // One legend entry per layer; the colour legend names the groups.
                layer.in_legend = false;
            }
            target.layers.push(layer);
        }
        for note in figure.panel_notes {
            let mut panel = note.panel.0.clone();
            for ((variable, _, as_color), level) in encodings.iter().zip(key) {
                if !as_color {
                    panel.push((variable.column(), level.clone()));
                }
            }
            target.panel_notes.push(PanelNote {
                panel: PanelKey(panel),
                text: note.text,
            });
        }
        // Each group states how many of the source's items it holds (its statistic reads those of
        // them it reads: a residual histogram, the observed ones).
        let count = format!(
            "{} {noun}{}",
            subset.len(),
            if subset.len() == 1 { "" } else { "s" }
        );
        let facet_key: Vec<(String, String)> = encodings
            .iter()
            .zip(key)
            .filter(|((_, _, as_color), _)| !as_color)
            .map(|((v, _, _), l)| (v.column(), l.clone()))
            .collect();
        // A panel note names its whole panel; a part already in panels of its own (an effect
        // each) states its count in the notes.
        if facet_key.is_empty() || figure.facet.is_some() {
            target
                .notes
                .push(format!("{describe}: {count} in the group"));
        } else {
            target.panel_notes.push(PanelNote {
                panel: PanelKey(facet_key),
                text: format!("{count} in the group"),
            });
        }
        part_notes.push((describe, figure.notes));
    }
    let Some(mut figure) = joined else {
        return Err(format!("no group could be drawn: {}", undrawn.join("; ")));
    };
    // Notes every part shares are stated once; the rest name their group.
    let shared: Vec<String> = part_notes
        .first()
        .map(|(_, n)| {
            n.iter()
                .filter(|note| part_notes.iter().all(|(_, other)| other.contains(note)))
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    figure.notes.extend(shared.iter().cloned());
    for (describe, notes) in &part_notes {
        for note in notes.iter().filter(|n| !shared.contains(n)) {
            figure.notes.push(format!("{describe}: {note}"));
        }
    }
    figure.notes.extend(undrawn);
    // `encode_figure` keeps the parts' own facet (an effect per panel) and adds the request's.
    encode_figure(&mut figure, request, context, &encodings)?;
    Ok(figure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Scale, SeriesData};

    /// Four subjects, two arms (100 and 200 mg), a weight each, a `DOSELVL` series changing at
    /// 12 h for the last subject, and two observations a subject.
    fn document() -> CanonicalEventDocument {
        let mut records = Vec::new();
        let mut row = 0;
        let mut push = |value: serde_json::Value| {
            let mut value = value;
            value["source_row"] = row.into();
            row += 1;
            records.push(value);
        };
        for (i, (subject, arm, amount, wt)) in [
            ("s1", "A", 100.0, 50.0),
            ("s2", "A", 100.0, 60.0),
            ("s3", "B", 200.0, 70.0),
            ("s4", "B", 200.0, 80.0),
        ]
        .into_iter()
        .enumerate()
        {
            push(
                serde_json::json!({"subject": subject, "time": 0.0, "order": null,
                "kind": "covariate_value", "covariate": "ARM", "value": arm}),
            );
            push(
                serde_json::json!({"subject": subject, "time": 0.0, "order": null,
                "kind": "covariate_value", "covariate": "WT", "value": wt}),
            );
            push(
                serde_json::json!({"subject": subject, "time": 0.0, "order": 1,
                "kind": "series_event", "series": "DOSELVL", "value": "low"}),
            );
            if i == 3 {
                push(
                    serde_json::json!({"subject": subject, "time": 12.0, "order": 1,
                    "kind": "series_event", "series": "DOSELVL", "value": "high"}),
                );
            }
            push(
                serde_json::json!({"subject": subject, "time": 0.0, "order": 0,
                "kind": "dose", "administration": "iv", "amount": amount}),
            );
            for t in [1.0, 24.0] {
                push(
                    serde_json::json!({"subject": subject, "time": t, "order": null,
                    "kind": "observation", "value": 1.0}),
                );
            }
        }
        serde_json::from_value(serde_json::json!({
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": [
                {"id": "ARM", "value": {"type": "categorical", "levels": ["B", "A"]},
                 "missingness": {"policy": "forbidden"}},
                {"id": "WT", "value": {"type": "numeric", "unit": "kg"},
                 "missingness": {"policy": "forbidden"}}
            ],
            "series": [
                {"id": "DOSELVL", "value": {"type": "categorical", "levels": ["low", "high"]},
                 "missingness": {"policy": "forbidden"}}
            ],
            "records": records
        }))
        .unwrap()
    }

    fn observation_rows(document: &CanonicalEventDocument) -> Vec<(String, u64)> {
        document
            .records
            .iter()
            .filter(|r| matches!(r.event, EventKind::Observation { .. }))
            .map(|r| (r.subject.0.clone(), r.source_row as u64))
            .collect()
    }

    /// Every observation as an observed point with its identity, a reference line, and a line per
    /// subject.
    fn figure(document: &CanonicalEventDocument) -> Figure {
        let mut figure = Figure::new("t", Scale::continuous("x"), Scale::continuous("y"));
        let mut points = SeriesData::new("observed", SeriesRole::Observed, Geom::Point);
        let mut lines = SeriesData::new("fitted", SeriesRole::Predicted, Geom::Line);
        let mut groups = Vec::new();
        for (i, (subject, row)) in observation_rows(document).into_iter().enumerate() {
            let identity = RecordIdentity {
                subject: Some(subject.clone()),
                source_row: Some(row),
                replicate: None,
                endpoint: None,
            };
            points.push_record(i as f64, 1.0, format!("{subject} {row}"), identity.clone());
            lines.push_record(i as f64, 2.0, format!("{subject} {row}"), identity);
            groups.push(subject);
        }
        lines.group = Some(groups);
        figure.push_series(points);
        figure.push_series(lines);
        figure.push_reference("zero", crate::ReferenceLine::Horizontal { y: 0.0 });
        figure
    }

    fn request(color: Option<&str>, facet: &[&str]) -> GroupingRequest {
        GroupingRequest {
            color: color.map(|c| Variable::parse(c).unwrap()),
            facet: facet.iter().map(|f| Variable::parse(f).unwrap()).collect(),
            ..GroupingRequest::default()
        }
    }

    fn levels_of(figure: &Figure, table: &str, column: &str) -> Vec<String> {
        let t = figure.table(table).unwrap();
        let c = t.column(column).unwrap();
        (0..t.rows())
            .map(|r| c.values.text_at(r).unwrap_or("-").to_string())
            .collect()
    }

    #[test]
    fn nothing_requested_changes_nothing() {
        let document = document();
        let before = figure(&document);
        let mut after = before.clone();
        apply(
            &mut after,
            &GroupingRequest::default(),
            &RecordContext::without_events(),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_vec(&before).unwrap(),
            serde_json::to_vec(&after).unwrap()
        );
    }

    #[test]
    fn a_covariate_colours_records_in_its_declared_order_and_counts_each_level() {
        let document = document();
        let context = RecordContext::from_events(&document, None).unwrap();
        let mut f = figure(&document);
        apply(&mut f, &request(Some("ARM"), &[]), &context).unwrap();
        // The declared order (B before A), not the order met.
        assert_eq!(
            f.fill,
            Some(ColorScale::Discrete {
                label: "ARM".into(),
                levels: vec!["B".into(), "A".into()]
            })
        );
        assert_eq!(
            levels_of(&f, "t0", "by:ARM"),
            ["A", "A", "A", "A", "B", "B", "B", "B"]
        );
        assert_eq!(f.layers[0].mapping.fill.as_deref(), Some("by:ARM"));
        // The line per subject is grouped by subject and level, so it breaks where the level
        // changes; the reference line is not grouped.
        assert_eq!(f.layers[1].mapping.group.as_deref(), Some("by:ARM:group"));
        assert!(f.layers[2].mapping.fill.is_none());
        assert!(
            f.notes.iter().any(|n| n == "ARM = A: 4 observed drawn"),
            "{:?}",
            f.notes
        );
        assert!(f
            .notes
            .iter()
            .any(|n| n == "ARM: each subject's declared time-invariant value"));
    }

    #[test]
    fn a_series_is_read_at_each_records_time() {
        let document = document();
        let context = RecordContext::from_events(&document, None).unwrap();
        let mut f = figure(&document);
        apply(&mut f, &request(None, &["DOSELVL"]), &context).unwrap();
        // s4's 1 h record is before its change at 12 h, its 24 h record after.
        assert_eq!(
            levels_of(&f, "t0", "by:DOSELVL"),
            ["low", "low", "low", "low", "low", "low", "low", "high"]
        );
        match f.facet.as_ref().unwrap() {
            Facet::Wrap { variables, .. } => assert_eq!(variables[0].levels, ["low", "high"]),
            other => panic!("{other:?}"),
        }
        assert!(f.panel_notes.iter().any(|n| n.text == "1 observed drawn"));
    }

    #[test]
    fn a_numeric_variable_is_levels_bins_or_a_colour_bar_as_declared_and_a_cap_is_named() {
        let document = document();
        let context = RecordContext::from_events(&document, None).unwrap();
        // Four weights fit a colour scale as four levels, in numeric order.
        let mut f = figure(&document);
        apply(&mut f, &request(Some("WT"), &[]), &context).unwrap();
        assert!(
            matches!(&f.fill, Some(ColorScale::Discrete { levels, .. }) if levels == &["50", "60", "70", "80"])
        );
        // Over a cap with no --max-levels: refused, naming the ways out.
        let mut tight = request(Some("WT"), &[]);
        tight.max_levels = None;
        let mut f = figure(&document);
        let mut few = tight.clone();
        few.max_levels = Some(3);
        apply(&mut f, &few, &context).unwrap();
        assert!(
            matches!(&f.fill, Some(ColorScale::Discrete { levels, .. }) if levels == &["50", "60", "other (2 levels)"])
        );
        assert!(f
            .notes
            .iter()
            .any(|n| n.contains("capped at --max-levels 3")));
        // Declared cut points.
        let mut binned = tight.clone();
        binned.cuts.insert("WT".into(), vec![55.0, 75.0]);
        let mut f = figure(&document);
        apply(&mut f, &binned, &context).unwrap();
        assert_eq!(
            levels_of(&f, "t0", "by:WT"),
            ["< 55", "< 55", "[55, 75)", "[55, 75)", "[55, 75)", "[55, 75)", ">= 75", ">= 75"]
        );
        // A continuous colour bar.
        let mut bar = tight.clone();
        bar.continuous = true;
        let mut f = figure(&document);
        apply(&mut f, &bar, &context).unwrap();
        assert!(matches!(&f.fill, Some(ColorScale::Continuous { unit: Some(u), .. }) if u == "kg"));
        // Cut points of a categorical variable are refused.
        let mut wrong = request(Some("ARM"), &[]);
        wrong.cuts.insert("ARM".into(), vec![1.0]);
        let mut f = figure(&document);
        assert!(apply(&mut f, &wrong, &context)
            .unwrap_err()
            .contains("not numeric"));
    }

    #[test]
    fn subjects_past_the_colour_scale_are_refused_without_a_declared_cap() {
        let document = document();
        let context = RecordContext::from_events(&document, None).unwrap();
        let mut f = figure(&document);
        let mut r = request(Some("subject"), &[]);
        r.max_levels = Some(2);
        apply(&mut f, &r, &context).unwrap();
        let mut many = Figure::new("t", Scale::continuous("x"), Scale::continuous("y"));
        let mut points = SeriesData::new("observed", SeriesRole::Observed, Geom::Point);
        for i in 0..9 {
            points.push_record(
                0.0,
                0.0,
                "",
                RecordIdentity {
                    subject: Some(format!("p{i}")),
                    ..RecordIdentity::default()
                },
            );
        }
        many.push_series(points);
        let error = apply(&mut many, &request(Some("subject"), &[]), &context).unwrap_err();
        assert!(
            error.contains("`subject` has 9 levels, more than the 8 a colour scale shows"),
            "{error}"
        );
    }

    #[test]
    fn panels_join_an_existing_facet_up_to_two_variables() {
        let document = document();
        let context = RecordContext::from_events(&document, None).unwrap();
        let mut f = figure(&document);
        crate::split_by(
            &mut f,
            "subject",
            "subject",
            vec!["s1".into(), "s2".into(), "s3".into(), "s4".into()],
            crate::GroupLayout::Panels,
            FacetScales::FreeY,
        )
        .unwrap();
        apply(&mut f, &request(None, &["ARM"]), &context).unwrap();
        match f.facet.as_ref().unwrap() {
            Facet::Grid {
                rows, cols, scales, ..
            } => {
                assert_eq!(rows.as_ref().unwrap().column, "subject");
                assert_eq!(cols.as_ref().unwrap().column, "by:ARM");
                assert_eq!(*scales, FacetScales::FreeY);
            }
            other => panic!("{other:?}"),
        }
        let mut f = figure(&document);
        crate::split_by(
            &mut f,
            "subject",
            "subject",
            vec!["s1".into(), "s2".into(), "s3".into(), "s4".into()],
            crate::GroupLayout::Panels,
            FacetScales::FreeY,
        )
        .unwrap();
        let error = apply(&mut f.clone(), &request(None, &["ARM", "WT"]), &context).unwrap_err();
        assert!(error.contains("already in panels by subject"), "{error}");
        let error = apply(&mut f, &request(Some("subject"), &[]), &context).unwrap_err();
        assert!(error.contains("would say it twice"), "{error}");
    }

    #[test]
    fn every_unresolvable_variable_is_refused_by_name() {
        let document = document();
        let context = RecordContext::from_events(&document, None).unwrap();
        let none = RecordContext::without_events();
        let mut f = figure(&document);
        let error = apply(&mut f, &request(Some("SEX"), &[]), &context).unwrap_err();
        assert!(
            error.contains("declare no covariate or series `SEX` (declared: ARM, DOSELVL, WT)"),
            "{error}"
        );
        let mut f = figure(&document);
        let error = apply(&mut f, &request(Some("ARM"), &[]), &none).unwrap_err();
        assert!(error.contains("give --grouping-events"), "{error}");
        let mut f = figure(&document);
        let error = apply(&mut f, &request(Some("dose_group"), &[]), &none).unwrap_err();
        assert!(
            error.contains("derived from the event document's doses"),
            "{error}"
        );
        let mut f = figure(&document);
        let error = apply(&mut f, &request(Some("occasion"), &[]), &context).unwrap_err();
        assert!(error.contains("give --grouping-model"), "{error}");
        // A figure with no record rows and no such column.
        let mut bare = Figure::new("t", Scale::continuous("x"), Scale::continuous("y"));
        let mut points = SeriesData::new("estimate", SeriesRole::Estimate, Geom::Point);
        points.push(1.0, 1.0);
        bare.push_series(points);
        let error = apply(&mut bare, &request(Some("run"), &[]), &context).unwrap_err();
        assert!(error.contains("no column `run` and no records"), "{error}");
        // The request's own refusals.
        for (r, text) in [
            (
                request(Some("ARM"), &["ARM"]),
                "both the colour and a panel",
            ),
            (request(None, &["ARM", "WT", "subject"]), "at most two"),
            (request(None, &["ARM", "ARM"]), "names `ARM` twice"),
        ] {
            assert!(r.validate().unwrap_err().contains(text));
        }
        let mut continuous = request(None, &["WT"]);
        continuous.continuous = true;
        assert!(continuous
            .validate()
            .unwrap_err()
            .contains("needs --color-by"));
        // A colour on a figure whose colours already show something.
        let mut f = figure(&document);
        f.fill = Some(ColorScale::Discrete {
            label: "endpoint".into(),
            levels: vec!["a".into()],
        });
        let error = apply(&mut f, &request(Some("ARM"), &[]), &context).unwrap_err();
        assert!(error.contains("already show endpoint"), "{error}");
    }

    #[test]
    fn a_dose_group_is_each_subjects_dose_amounts_with_their_unit() {
        let document = document();
        let context = RecordContext::from_events(&document, None).unwrap();
        let mut f = figure(&document);
        apply(&mut f, &request(None, &["dose_group"]), &context).unwrap();
        assert_eq!(
            f.facet.as_ref().unwrap().variables()[0].levels,
            ["100 mg", "200 mg"]
        );
    }

    #[test]
    fn the_records_a_figure_does_not_draw_are_counted_in_their_group() {
        let document = document();
        let mut universe: Vec<CountedRecord> = observation_rows(&document)
            .into_iter()
            .map(|(s, r)| CountedRecord {
                identity: RecordIdentity {
                    subject: Some(s),
                    source_row: Some(r),
                    ..RecordIdentity::default()
                },
                state: "observed".into(),
            })
            .collect();
        universe.push(CountedRecord {
            identity: RecordIdentity {
                subject: Some("s3".into()),
                source_row: Some(999),
                ..RecordIdentity::default()
            },
            state: "missing".into(),
        });
        let context = RecordContext::from_events(&document, None)
            .unwrap()
            .with_universe(universe);
        let mut f = figure(&document);
        apply(&mut f, &request(Some("ARM"), &[]), &context).unwrap();
        assert!(
            f.notes
                .iter()
                .any(|n| n == "ARM = B: 4 observed drawn; 1 missing not drawn"),
            "{:?}",
            f.notes
        );
    }

    #[test]
    fn a_statistic_is_formed_per_group_from_its_own_records() {
        let document = document();
        let context = RecordContext::from_events(&document, None).unwrap();
        let rows: Vec<(String, u64)> = observation_rows(&document);
        let identity = |(s, r): &(String, u64)| RowIdentity {
            subject: Some(s.clone()),
            source_row: Some(*r),
            ..RowIdentity::default()
        };
        // The "statistic" is the part's record count, drawn as one bar.
        let build = |subset: &[(String, u64)]| -> Result<Figure, String> {
            let mut f = Figure::new("count", Scale::continuous("x"), Scale::continuous("n"));
            let mut bar = SeriesData::new("count", SeriesRole::Distribution, Geom::Point);
            bar.push(0.0, subset.len() as f64);
            f.push_series(bar);
            f.notes.push(format!("{} records", subset.len()));
            f.notes.push("shared".into());
            Ok(f)
        };
        let f = regroup(
            &rows,
            identity,
            &request(None, &["ARM"]),
            &context,
            false,
            "record",
            build,
        )
        .unwrap();
        // One part per level, in the declared order, each its own records' count.
        assert_eq!(f.tables.len(), 2);
        for (table, level, n) in [(0, "B", 4.0), (1, "A", 4.0)] {
            let t = &f.tables[table];
            assert_eq!(t.column("by:ARM").unwrap().values.text_at(0), Some(level));
            assert_eq!(t.column("y").unwrap().values.number_at(0), Some(n));
        }
        assert_eq!(f.notes.iter().filter(|n| *n == "shared").count(), 1);
        let by_series = regroup(
            &rows,
            identity,
            &request(None, &["DOSELVL"]),
            &context,
            false,
            "record",
            build,
        )
        .unwrap();
        let counts: Vec<f64> = by_series
            .tables
            .iter()
            .map(|t| t.column("y").unwrap().values.number_at(0).unwrap())
            .collect();
        assert_eq!(counts, [7.0, 1.0]);
        // Bars overlaid in colour are refused; nothing requested builds once, unchanged.
        let error = regroup(
            &rows,
            identity,
            &request(Some("ARM"), &[]),
            &context,
            false,
            "record",
            build,
        )
        .unwrap_err();
        assert!(error.contains("panel them with --facet-by"), "{error}");
        let once = regroup(
            &rows,
            identity,
            &GroupingRequest::default(),
            &context,
            false,
            "record",
            build,
        )
        .unwrap();
        assert_eq!(once, build(&rows).unwrap());
        // A group the builder cannot draw is named, the others drawn.
        let picky = |subset: &[(String, u64)]| {
            if subset.len() < 2 {
                Err("too few records".to_string())
            } else {
                build(subset)
            }
        };
        let f = regroup(
            &rows,
            identity,
            &request(None, &["DOSELVL"]),
            &context,
            false,
            "record",
            picky,
        )
        .unwrap();
        assert!(f
            .notes
            .iter()
            .any(|n| n == "DOSELVL = high: not drawn (too few records)"));
    }
}
