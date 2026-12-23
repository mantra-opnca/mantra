//! The strip under a simulation or diagnostics plot: the report's own records, each state by
//! its word and glyph, only the visible rows built. The same cursor and subject selection as
//! the event table, so Enter on a row selects its subject everywhere.

use super::{clip, fmt_num};
use crate::app::{App, Focus};
use crate::theme::StateKind;
use mantra_api::engine::PredictionRecordState;
use mantra_api::plot::SeriesRole;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, TableState};
use ratatui::Frame;

/// A record state's word, glyph role and colour.
pub fn state_of(state: PredictionRecordState) -> (&'static str, SeriesRole, StateKind) {
    match state {
        PredictionRecordState::Observed => ("observed", SeriesRole::Observed, StateKind::Neutral),
        PredictionRecordState::Censored => ("censored", SeriesRole::Censored, StateKind::Warn),
        PredictionRecordState::Aggregate => {
            ("aggregate", SeriesRole::Aggregate, StateKind::Neutral)
        }
        PredictionRecordState::Missing => ("missing", SeriesRole::Missing, StateKind::Running),
        PredictionRecordState::Excluded => ("excluded", SeriesRole::Excluded, StateKind::Fail),
    }
}

/// One row of the strip: the subject it belongs to and its cells.
pub struct StripRow {
    pub subject: String,
    pub source_row: usize,
    pub cells: Vec<Cell<'static>>,
}

fn opt(value: Option<f64>) -> String {
    value.map(fmt_num).unwrap_or_else(|| "—".into())
}

/// The subject and source row of every record the strip lists, in its order: what the cursor
/// and the selection need, with no cell built.
pub fn keys(app: &App) -> Vec<(&str, usize)> {
    let Some(entry) = app.selected_entry() else {
        return Vec::new();
    };
    if let Some(report) = entry.simulation() {
        return report
            .records
            .iter()
            .filter(|r| {
                app.subject.as_ref().is_none_or(|s| &r.subject.0 == s)
                    && app.replicate.is_none_or(|k| r.replicate == k)
            })
            .map(|r| (r.subject.0.as_str(), r.source_row))
            .collect();
    }
    if let Some(report) = entry.diagnostics() {
        return report
            .residuals
            .iter()
            .filter(|r| app.subject.as_ref().is_none_or(|s| &r.subject.0 == s))
            .map(|r| (r.subject.0.as_str(), r.source_row))
            .collect();
    }
    Vec::new()
}

/// Every listed record as lower-cased text, for a search over the strip.
pub fn texts(app: &App) -> Vec<String> {
    let Some(entry) = app.selected_entry() else {
        return Vec::new();
    };
    if let Some(report) = entry.simulation() {
        return report
            .records
            .iter()
            .filter(|r| {
                app.subject.as_ref().is_none_or(|s| &r.subject.0 == s)
                    && app.replicate.is_none_or(|k| r.replicate == k)
            })
            .map(|r| {
                format!(
                    "{} {} {} {} {} {} {}",
                    r.replicate,
                    r.subject.0,
                    fmt_num(r.time),
                    state_of(r.record_state).0,
                    fmt_num(r.prediction),
                    opt(r.simulated_observation),
                    r.source_row
                )
                .to_lowercase()
            })
            .collect();
    }
    if let Some(report) = entry.diagnostics() {
        return report
            .residuals
            .iter()
            .filter(|r| app.subject.as_ref().is_none_or(|s| &r.subject.0 == s))
            .map(|r| {
                format!(
                    "{} {} {} {} {} {} {}",
                    r.subject.0,
                    fmt_num(r.time),
                    state_of(r.record_state).0,
                    opt(r.observation),
                    opt(r.pred),
                    opt(r.ipred),
                    r.source_row
                )
                .to_lowercase()
            })
            .collect();
    }
    Vec::new()
}

/// The rows of the selected artifact's records after the subject and replicate filters.
pub fn rows(app: &App) -> (Vec<&'static str>, Vec<Constraint>, Vec<StripRow>) {
    rows_in(app, 0..usize::MAX)
}

/// The rows of `range` among the listed records, built: a frame builds the ones it shows.
pub fn rows_in(
    app: &App,
    range: std::ops::Range<usize>,
) -> (Vec<&'static str>, Vec<Constraint>, Vec<StripRow>) {
    let take = range.end.saturating_sub(range.start);
    let theme = &app.theme;
    let Some(entry) = app.selected_entry() else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    if let Some(report) = entry.simulation() {
        let rows = report
            .records
            .iter()
            .filter(|r| {
                app.subject.as_ref().is_none_or(|s| &r.subject.0 == s)
                    && app.replicate.is_none_or(|k| r.replicate == k)
            })
            .skip(range.start)
            .take(take)
            .map(|r| {
                let (word, role, kind) = state_of(r.record_state);
                let glyph = theme.glyph(role.glyph(), role.ascii());
                StripRow {
                    subject: r.subject.0.clone(),
                    source_row: r.source_row,
                    cells: vec![
                        Cell::from(r.replicate.to_string()),
                        Cell::from(clip(&r.subject.0, 12)),
                        Cell::from(fmt_num(r.time)),
                        Cell::from(Span::styled(format!("{glyph} {word}"), theme.state(kind))),
                        Cell::from(fmt_num(r.prediction)),
                        Cell::from(opt(r.simulated_observation)),
                        Cell::from(Span::styled(r.source_row.to_string(), theme.dim())),
                    ],
                }
            })
            .collect();
        return (
            vec![
                "rep",
                "subject",
                "time",
                "state",
                "prediction",
                "simulated",
                "row",
            ],
            vec![
                Constraint::Length(4),
                Constraint::Length(12),
                Constraint::Length(9),
                Constraint::Length(12),
                Constraint::Length(11),
                Constraint::Min(10),
                Constraint::Length(6),
            ],
            rows,
        );
    }
    if let Some(report) = entry.diagnostics() {
        let kind = app.residual;
        let rows = report
            .residuals
            .iter()
            .filter(|r| app.subject.as_ref().is_none_or(|s| &r.subject.0 == s))
            .skip(range.start)
            .take(take)
            .map(|r| {
                let (word, role, state) = state_of(r.record_state);
                let glyph = theme.glyph(role.glyph(), role.ascii());
                StripRow {
                    subject: r.subject.0.clone(),
                    source_row: r.source_row,
                    cells: vec![
                        Cell::from(clip(&r.subject.0, 12)),
                        Cell::from(fmt_num(r.time)),
                        Cell::from(Span::styled(format!("{glyph} {word}"), theme.state(state))),
                        Cell::from(opt(r.observation)),
                        Cell::from(opt(r.pred)),
                        Cell::from(opt(r.ipred)),
                        Cell::from(opt(kind.of(r))),
                        Cell::from(Span::styled(r.source_row.to_string(), theme.dim())),
                    ],
                }
            })
            .collect();
        return (
            vec![
                "subject",
                "time",
                "state",
                "obs",
                "pred",
                "ipred",
                kind.name(),
                "row",
            ],
            vec![
                Constraint::Length(12),
                Constraint::Length(9),
                Constraint::Length(12),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Min(8),
                Constraint::Length(6),
            ],
            rows,
        );
    }
    (Vec::new(), Vec::new(), Vec::new())
}

pub fn render(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let focused = app.focus == Focus::Events;
    let count = keys(app).len();
    let title = if app.selected_entry().and_then(|e| e.simulation()).is_some() {
        "simulated records"
    } else {
        "residual records"
    };
    let place = super::row_of(app.events_cursor, count);
    let mut context = match &app.subject {
        Some(subject) => format!("subject {subject} {} {place}", theme.glyph("·", "-")),
        None => place,
    };
    if let Some(k) = app.replicate {
        context = format!("replicate {k} {} {context}", theme.glyph("·", "-"));
    }
    let block = super::panel_fit(title, Some(context), focused, theme, area.width);
    if count == 0 {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled("no records", theme.dim()))).block(block),
            area,
        );
        return;
    }
    let inner_rows = area.height.saturating_sub(3) as usize;
    let cursor = app.events_cursor.min(count - 1);
    let (start, end) = super::window_of(cursor, count, inner_rows);
    let (header, widths, rows) = rows_in(app, start..end);
    let table_rows: Vec<Row> = rows.into_iter().map(|r| Row::new(r.cells)).collect();
    let table = Table::new(table_rows, widths)
        .header(Row::new(header).style(theme.dim()))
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
