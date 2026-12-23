//! The run list: every opened artifact, its execution state beside its name, invalid ones
//! with their reason.

use super::{clip_middle, clip_themed};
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
    // A list too narrow for where the order comes from still says how many it shows.
    let context = if context.chars().count() + 13 > area.width as usize {
        format!("{} of {}", visible.len(), app.opened.len())
    } else {
        context
    };
    let block = super::panel_fit("runs", Some(context), focused, theme, area.width);
    // Inside the borders, past the selection mark.
    let inner_width = area.width.saturating_sub(4) as usize;
    let dot = theme.glyph("·", "-");
    let mut heights: Vec<u16> = Vec::with_capacity(visible.len());
    let items: Vec<ListItem> = visible
        .iter()
        .map(|&index| {
            let entry = &app.opened[index];
            let status = entry.status_word();
            let kind = kind_of_status(&status);
            // The first line is the run: its number and its name, the middle of a long name
            // giving way so the end that tells runs apart stays.
            let name_room = inner_width.saturating_sub(4);
            let first = vec![
                Span::styled(format!("{:03} ", index + 1), theme.dim()),
                Span::raw(clip_middle(&entry.name(), name_room.max(6), theme)),
            ];
            // The mark with its role (the reference, the candidate the comparison shows, or
            // another candidate) opens the second line, under the run's number.
            let mark = app
                .mark_letter(index)
                .map(|letter| format!("{letter} {} ", app.mark_role(index)));
            // The second is what it is: the state's glyph and word, what the list counts
            // against it, its kind, and for a bundle what made it and when.
            let mut third: Option<Line> = None;
            let second = match entry {
                crate::open::Opened::Invalid { reason, .. } => Line::from(vec![
                    Span::raw("    "),
                    Span::styled(
                        clip_themed(reason, inner_width.saturating_sub(4), theme),
                        theme.state(crate::theme::StateKind::Fail),
                    ),
                ]),
                _ => {
                    let lead = match &mark {
                        Some(mark) => Span::styled(format!("  {mark}"), theme.accent()),
                        None => Span::raw("    "),
                    };
                    let mut used = lead.content.chars().count() + 2 + status.chars().count();
                    let mut spans = vec![lead, theme.state_span(kind, &status)];
                    let counts = match (entry.warnings_count(), entry.failures_count()) {
                        (0, 0) => String::new(),
                        (w, 0) => format!("  {w} warn"),
                        (0, f) => format!("  {f} failed"),
                        (w, f) => format!("  {w} warn {f} failed"),
                    };
                    let changed = if app.entry_changed_on_disk(index) {
                        // The header says it in full; the list has room for the word.
                        "  changed"
                    } else {
                        ""
                    };
                    let flags = format!("{counts}{changed}");
                    if !flags.is_empty() {
                        used += flags.chars().count();
                        spans.push(Span::styled(
                            flags,
                            theme.state(crate::theme::StateKind::Warn),
                        ));
                    }
                    let rest = format!(" {dot} {}", entry.kind_word());
                    spans.push(Span::styled(
                        clip_themed(&rest, inner_width.saturating_sub(used), theme),
                        theme.dim(),
                    ));
                    // What made a bundle and when follows on the line where it fits, and
                    // has a line of its own where it does not.
                    if let crate::open::Opened::Bundle(b) = entry {
                        let created = b
                            .manifest
                            .created_at
                            .replacen('T', " ", 1)
                            .chars()
                            .take(16)
                            .collect::<String>();
                        let made = format!("{} {dot} {created}", b.manifest.command);
                        if used + rest.chars().count() + 3 + made.chars().count() <= inner_width {
                            spans.push(Span::styled(format!(" {dot} {made}"), theme.dim()));
                        } else {
                            third = Some(Line::from(vec![
                                Span::raw("    "),
                                Span::styled(
                                    clip_themed(&made, inner_width.saturating_sub(4), theme),
                                    theme.dim(),
                                ),
                            ]));
                        }
                    }
                    Line::from(spans)
                }
            };
            let mut lines = vec![Line::from(first), second];
            lines.extend(third);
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
