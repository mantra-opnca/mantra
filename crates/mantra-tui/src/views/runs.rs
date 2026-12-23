//! The run list: every opened artifact, its execution state beside its name, invalid ones
//! with their reason.

use super::{clip, panel};
use crate::app::{App, Focus};
use crate::theme::kind_of_status;
use ratatui::layout::Rect;
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::{List, ListItem, ListState};
use ratatui::Frame;

pub fn render(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let focused = app.focus == Focus::Runs;
    let visible = app.visible_runs();
    let context = if app.runs_filter.is_empty() {
        // The list is in the order things were opened, never sorted by time.
        format!(
            "{} of {} {} as opened",
            visible.len(),
            app.opened.len(),
            theme.glyph("·", "-")
        )
    } else {
        format!(
            "/{} {} {} of {}",
            app.runs_filter,
            theme.glyph("·", "-"),
            visible.len(),
            app.opened.len()
        )
    };
    let block = panel("runs", Some(context), focused, theme);
    let inner_width = area.width.saturating_sub(4) as usize;
    let mut heights: Vec<u16> = Vec::with_capacity(visible.len());
    let items: Vec<ListItem> = visible
        .iter()
        .map(|&index| {
            let entry = &app.opened[index];
            let status = entry.status_word();
            let kind = kind_of_status(&status);
            let mut first = vec![
                Span::styled(format!("{:03} ", index + 1), theme.dim()),
                theme.state_span(kind, &status),
            ];
            if let Some(letter) = app.mark_letter(index) {
                // The mark with its role: the reference, the candidate the comparison shows,
                // or another candidate.
                first.push(Span::styled(
                    format!("  {letter} {}", app.mark_role(index)),
                    theme.accent(),
                ));
            }
            let counts = match (entry.warnings_count(), entry.failures_count()) {
                (0, 0) => String::new(),
                (w, 0) => format!("  {w} warn"),
                (0, f) => format!("  {f} failed"),
                (w, f) => format!("  {w} warn {f} failed"),
            };
            if app.entry_changed_on_disk(index) {
                first.push(Span::styled(
                    // The header says it in full; the list has room for the word.
                    "  changed",
                    theme.state(crate::theme::StateKind::Warn),
                ));
            }
            if !counts.is_empty() {
                first.push(Span::styled(
                    counts,
                    theme.state(crate::theme::StateKind::Warn),
                ));
            }
            let second = match entry {
                crate::open::Opened::Invalid { reason, .. } => Line::from(vec![
                    Span::raw("    "),
                    Span::styled(
                        clip(reason, inner_width.saturating_sub(4)),
                        theme.state(crate::theme::StateKind::Fail),
                    ),
                ]),
                _ => {
                    let kind = entry.kind_word();
                    Line::from(vec![
                        Span::raw("    "),
                        Span::raw(clip(
                            &entry.name(),
                            inner_width.saturating_sub(6 + kind.chars().count()),
                        )),
                        Span::styled(format!("  {kind}"), theme.dim()),
                    ])
                }
            };
            let mut lines = vec![Line::from(first), second];
            // A bundle says what made it and when, so runs can be told apart without opening
            // each: its command and its creation time.
            if let crate::open::Opened::Bundle(b) = entry {
                let created = b
                    .manifest
                    .created_at
                    .replacen('T', " ", 1)
                    .chars()
                    .take(16)
                    .collect::<String>();
                lines.push(Line::from(vec![
                    Span::raw("    "),
                    Span::styled(
                        clip(
                            &format!("{} {} {created}", b.manifest.command, theme.glyph("·", "-")),
                            inner_width.saturating_sub(4),
                        ),
                        theme.dim(),
                    ),
                ]));
            }
            heights.push(lines.len() as u16);
            ListItem::new(lines)
        })
        .collect();
    let selected_position = visible.iter().position(|&i| i == app.selected);
    let list = List::new(items)
        .block(block)
        .highlight_style(theme.accent().add_modifier(Modifier::REVERSED))
        .highlight_symbol(theme.glyph("▸ ", "> "));
    let mut state = ListState::default().with_selected(selected_position);
    frame.render_stateful_widget(list, area, &mut state);
    // Where each listed run was drawn, from the offset the list settled on.
    let mut rows = app.regions.run_rows.borrow_mut();
    let bottom = area.bottom().saturating_sub(1);
    let mut y = area.y + 1;
    for (&index, &height) in visible.iter().zip(&heights).skip(state.offset()) {
        if y >= bottom {
            break;
        }
        rows.push((y, (y + height).min(bottom), index));
        y += height;
    }
}
