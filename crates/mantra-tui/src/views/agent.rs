//! The agent's answer under review (issue #189, Stage 6).

use super::panel;
use crate::app::{App, Focus};
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use ratatui::Frame;

pub fn render(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let context = match (&app.agent_waiting, &app.exchange) {
        (Some(waiting), _) => format!("asked {} s ago", waiting.started.elapsed().as_secs()),
        (None, Some(exchange)) => format!("{} proposals", exchange.proposals.len()),
        _ => "none".into(),
    };
    let block = panel("agent", Some(context), app.focus == Focus::Plot, theme);
    let lines: Vec<Line> = match (&app.agent_waiting, &app.exchange) {
        (Some(waiting), _) => vec![
            Line::from(format!("asked {}: {}", waiting.agent, waiting.question)),
            Line::from(Span::styled(
                "waiting for its answer; Esc stops it, and nothing it would have said is read",
                theme.dim(),
            )),
        ],
        (None, Some(exchange)) => {
            let availability = |id: &str| app.availability(id);
            exchange
                .text(&availability)
                .lines()
                .map(|line| {
                    if line.starts_with("     it ") {
                        Line::from(Span::styled(
                            line.to_string(),
                            theme.state(crate::theme::StateKind::Warn),
                        ))
                    } else if line.starts_with("PROPOSALS") || line.starts_with("AGENT") {
                        Line::from(Span::styled(line.to_string(), theme.accent()))
                    } else {
                        Line::from(line.to_string())
                    }
                })
                .collect()
        }
        _ => vec![Line::from(Span::styled(
            match &app.agent {
                Some(_) => "no question asked: `@TEXT` in the palette asks the agent",
                None => "no agent: start the workspace with --agent CMD (or MANTRA_UI_AGENT); none is configured by default",
            },
            theme.dim(),
        ))],
    };
    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false })
            .scroll((app.model_scroll.0, 0)),
        area,
    );
}
