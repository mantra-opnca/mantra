//! The request page (issue #189): an analysis request as `mantra job submit --dry-run` resolves
//! it, before anything is submitted.

use super::panel;
use crate::app::{App, Focus};
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

pub fn render(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let (status, kind) = match app.request.as_ref().map(|r| &r.preview) {
        Some(Ok(p)) if p.status == mantra_api::jobs::PreviewStatus::Ready => {
            ("ready", crate::theme::StateKind::Ok)
        }
        Some(Ok(_)) => ("refused", crate::theme::StateKind::Fail),
        Some(Err(_)) => ("no preview", crate::theme::StateKind::Fail),
        None => ("none", crate::theme::StateKind::Neutral),
    };
    let block = panel(
        "request",
        Some(status.to_string()),
        app.focus == Focus::Plot,
        theme,
    );
    let width = area.width.saturating_sub(2) as usize;
    let lines: Vec<Line> = match &app.request {
        Some(request) => request
            .text(theme.glyphs)
            .lines()
            .flat_map(|line| super::wrap_at_separators(line, width))
            .map(|line| {
                let line = line.as_str();
                if line == "REFUSED" || line.starts_with("status       refused") {
                    Line::from(Span::styled(line.to_string(), theme.state(kind)))
                } else if line.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                    && line == line.to_uppercase()
                {
                    Line::from(Span::styled(line.to_string(), theme.accent()))
                } else {
                    Line::from(line.to_string())
                }
            })
            .collect(),
        None => vec![Line::from(Span::styled(
            "no request: `fit` (or simulate, diagnostics, evaluate-population) on a model and its events",
            theme.dim(),
        ))],
    };
    let visible = area.height.saturating_sub(2) as usize;
    let max_scroll = lines.len().saturating_sub(visible) as u16;
    let scroll = (app.model_scroll.0.min(max_scroll), app.model_scroll.1);
    frame.render_widget(
        Paragraph::new(lines).block(block).scroll((scroll.0, 0)),
        area,
    );
}
