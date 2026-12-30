//! The event table: the canonical records of the selected artifact, each state by its own
//! word and glyph, only the visible rows built.

use super::{clip, fmt_num};
use crate::app::{App, Focus};
use crate::theme::StateKind;
use mantra_api::data::{EventKind, EventRecord};
use mantra_api::plot::SeriesRole;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState};
use ratatui::Frame;

/// The record state as a word, a glyph role, and a state kind for colour.
pub fn record_state(record: &EventRecord) -> (&'static str, SeriesRole, StateKind) {
    match &record.event {
        EventKind::Dose { .. }
        | EventKind::BolusDose { .. }
        | EventKind::ExtravascularDose { .. }
        | EventKind::InfusionStart { .. }
        | EventKind::InfusionStop { .. } => ("dose", SeriesRole::Dose, StateKind::Ok),
        EventKind::Observation { .. } => ("observed", SeriesRole::Observed, StateKind::Neutral),
        EventKind::CensoredObservation { .. } => {
            ("censored", SeriesRole::Censored, StateKind::Warn)
        }
        EventKind::AggregateObservation { .. } => {
            ("aggregate", SeriesRole::Aggregate, StateKind::Neutral)
        }
        EventKind::MissingObservation => ("missing", SeriesRole::Missing, StateKind::Running),
        EventKind::ExcludedObservation { .. } => {
            ("excluded", SeriesRole::Excluded, StateKind::Fail)
        }
        EventKind::Reset { .. } => ("reset", SeriesRole::Reset, StateKind::Neutral),
        EventKind::StateStart { .. } => ("state start", SeriesRole::Event, StateKind::Neutral),
        EventKind::CalendarOrigin { .. } => {
            ("calendar origin", SeriesRole::Event, StateKind::Neutral)
        }
        EventKind::SeriesEvent { .. } => ("series", SeriesRole::Event, StateKind::Neutral),
        EventKind::CovariateValue { .. } => ("covariate", SeriesRole::Event, StateKind::Neutral),
        EventKind::CovariateMeasurement { value: Some(_), .. } => (
            "measured",
            SeriesRole::CovariateMeasurement,
            StateKind::Neutral,
        ),
        EventKind::CovariateMeasurement { value: None, .. } => (
            "measurement missing",
            SeriesRole::CovariateMeasurement,
            StateKind::Running,
        ),
        EventKind::OccasionSwitch { .. } | EventKind::AnalysisProbe { .. } => {
            ("runtime", SeriesRole::Event, StateKind::Neutral)
        }
    }
}

fn value_text(record: &EventRecord) -> String {
    match &record.event {
        EventKind::Dose {
            amount,
            rate,
            duration,
            ..
        } => {
            let mut text = amount.map(fmt_num).unwrap_or_default();
            if let Some(rate) = rate {
                text.push_str(&format!(" rate {}", fmt_num(*rate)));
            }
            if let Some(duration) = duration {
                text.push_str(&format!(" over {}", fmt_num(*duration)));
            }
            text
        }
        EventKind::BolusDose { amount } | EventKind::ExtravascularDose { amount } => {
            fmt_num(*amount)
        }
        EventKind::InfusionStart { rate, .. } | EventKind::InfusionStop { rate, .. } => {
            format!("rate {}", fmt_num(*rate))
        }
        EventKind::Observation { value } => fmt_num(*value),
        EventKind::CensoredObservation { lloq, uloq, .. } => match (lloq, uloq) {
            (Some(l), Some(u)) => format!("in ({}, {})", fmt_num(*l), fmt_num(*u)),
            (Some(l), None) => format!("< {}", fmt_num(*l)),
            (None, Some(u)) => format!("> {}", fmt_num(*u)),
            (None, None) => "censored".into(),
        },
        EventKind::AggregateObservation {
            value, statistics, ..
        } => {
            let mut text = value.map(fmt_num).unwrap_or_else(|| "summary".into());
            if !statistics.is_empty() {
                text.push_str(&format!(" ({} statistics)", statistics.len()));
            }
            text
        }
        EventKind::MissingObservation => String::new(),
        EventKind::CovariateMeasurement {
            covariate,
            value,
            missing,
        } => match (value, missing) {
            (Some(value), _) => format!("{covariate} {}", fmt_num(*value)),
            (None, Some(state)) => format!("{covariate} missing: {state}"),
            (None, None) => covariate.clone(),
        },
        EventKind::ExcludedObservation { value, reason } => {
            format!("{} {reason}", value.map(fmt_num).unwrap_or_default())
                .trim()
                .to_string()
        }
        EventKind::StateStart { .. } => String::new(),
        EventKind::CalendarOrigin { instant, time_zone } => format!("{instant} ({time_zone})"),
        EventKind::Reset {
            steady_state: Some(regimen),
            ..
        } => {
            let part = |name: &str, value: Option<f64>| value.map(|v| format!("{name} {v}"));
            let regimen = [
                part("amount", regimen.amount),
                part("rate", regimen.rate),
                part("duration", regimen.duration),
                part("every", regimen.interval),
            ];
            format!(
                "steady state: {}",
                regimen.into_iter().flatten().collect::<Vec<_>>().join(", ")
            )
        }
        EventKind::Reset {
            assignment: Some(assignment),
            ..
        } => format!("assignment {assignment}"),
        EventKind::Reset {
            compartments,
            assignment: None,
            ..
        } => {
            if compartments.is_empty() {
                "all compartments".into()
            } else {
                compartments.join(",")
            }
        }
        EventKind::SeriesEvent {
            series,
            value,
            missing,
        } => {
            format!(
                "{series} = {}",
                value
                    .as_ref()
                    .map(declared_value)
                    .or_else(|| missing.as_ref().map(|state| format!("missing: {state}")))
                    .unwrap_or_default()
            )
        }
        EventKind::CovariateValue {
            covariate,
            value,
            missing,
        } => {
            format!(
                "{covariate} = {}",
                value
                    .as_ref()
                    .map(declared_value)
                    .or_else(|| missing.as_ref().map(|state| format!("missing: {state}")))
                    .unwrap_or_default()
            )
        }
        EventKind::OccasionSwitch { group } => format!("occasion group {group}"),
        EventKind::AnalysisProbe { .. } => "probe".into(),
    }
}

/// A record's row as text, for a search over the table.
pub fn row_text(record: &EventRecord) -> String {
    format!(
        "{} {} {} {} {} {}",
        record.subject.0,
        fmt_num(record.time),
        record_state(record).0,
        value_text(record),
        record.endpoint.as_ref().map(|e| e.0.as_str()).unwrap_or(""),
        record.source_row
    )
}

pub fn render(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let focused = app.focus == Focus::Events;
    let records = app.filtered_records();
    let place = super::row_of(app.events_cursor, records.len());
    let context = match &app.subject {
        Some(subject) => format!("subject {subject} {} {place}", theme.glyph("·", "-")),
        None => place,
    };
    let block = super::panel_fit("events", Some(context), focused, theme, area.width);
    if records.is_empty() {
        let text = match app.selected_entry() {
            Some(entry) if entry.events().is_none() => {
                "no event document in this artifact".to_string()
            }
            Some(_) => "no records".to_string(),
            None => "nothing opened".to_string(),
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(text, theme.dim()))).block(block),
            area,
        );
        return;
    }
    let inner_rows = area.height.saturating_sub(3) as usize; // borders and header
    let cursor = app.events_cursor.min(records.len() - 1);
    let (start, end) = super::window_of(cursor, records.len(), inner_rows);
    // Columns as wide as what the whole table holds, so they do not move under a scroll: a
    // subject id is shown whole where the panel allows, and a document with no endpoint on
    // any record has no endpoint column.
    let room = area.width.saturating_sub(2) as usize;
    let subject_width = records
        .iter()
        .map(|record| super::display_width(&record.subject.0))
        .max()
        .unwrap_or(0)
        .clamp(7, (room / 3).max(7));
    let endpoint_width = records
        .iter()
        .filter_map(|record| record.endpoint.as_ref())
        .map(|endpoint| super::display_width(&endpoint.0))
        .max()
        .unwrap_or(0)
        .clamp(8, (room / 4).max(8));
    let with_endpoint = room >= 56 && records.iter().any(|record| record.endpoint.is_some());
    let row_width = records
        .iter()
        .map(|record| record.source_row)
        .max()
        .unwrap_or(0)
        .to_string()
        .len()
        .max(3);
    let rows: Vec<Row> = records[start..end]
        .iter()
        .map(|record| {
            let (word, role, kind) = record_state(record);
            let glyph = theme.glyph(role.glyph(), role.ascii());
            let mut cells = vec![
                Cell::from(super::clip_middle(&record.subject.0, subject_width, theme)),
                Cell::from(Line::from(fmt_num(record.time)).right_aligned()),
                Cell::from(Span::styled(format!("{glyph} {word}"), theme.state(kind))),
                Cell::from(clip(&value_text(record), 40)),
            ];
            if with_endpoint {
                cells.push(Cell::from(
                    record
                        .endpoint
                        .as_ref()
                        .map(|e| e.0.clone())
                        .unwrap_or_default(),
                ));
            }
            cells.push(Cell::from(
                Line::from(Span::styled(record.source_row.to_string(), theme.dim()))
                    .right_aligned(),
            ));
            Row::new(cells)
        })
        .collect();
    let mut header = vec![
        Cell::from("subject"),
        Cell::from(Line::from("time").right_aligned()),
        Cell::from("state"),
        Cell::from("value"),
    ];
    let mut widths = vec![
        Constraint::Length(subject_width as u16),
        Constraint::Length(9),
        Constraint::Length(12),
        Constraint::Min(8),
    ];
    if with_endpoint {
        header.push(Cell::from("endpoint"));
        widths.push(Constraint::Length(endpoint_width as u16));
    }
    header.push(Cell::from(Line::from("row").right_aligned()));
    widths.push(Constraint::Length(row_width as u16));
    let header = Row::new(header).style(theme.dim()).bottom_margin(0);
    let table = Table::new(rows, widths)
        .header(header)
        .block(block)
        .column_spacing(1)
        .row_highlight_style(if focused {
            theme.accent().add_modifier(Modifier::REVERSED)
        } else {
            theme.accent()
        });
    app.regions.strip_rows.set(crate::app::RowSpan {
        y: area.y + 2,
        first: start,
        count: end - start,
    });
    let mut state = TableState::default().with_selected(Some(cursor - start));
    frame.render_stateful_widget(table, area, &mut state);
}

/// A declared series or covariate value as it is written: the number, or the level's name.
fn declared_value(value: &mantra_api::data::SeriesValue) -> String {
    match value {
        mantra_api::data::SeriesValue::Number(number) => number.to_string(),
        mantra_api::data::SeriesValue::Level(level) => level.clone(),
    }
}
