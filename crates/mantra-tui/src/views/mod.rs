//! The panels. Each draws from `&App` and the theme; input is handled by the app.

pub mod agent;
pub mod compare;
pub mod details;
pub mod events;
pub mod model;
pub mod monitor;
pub mod plot;
pub mod records;
pub mod request;
pub mod runs;

use crate::theme::Theme;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::Block;

/// A panel's frame: single-line border, uppercase title at the top left, context at the top
/// right, the accent on the focused one.
pub fn panel<'a>(
    title: &'a str,
    context: Option<String>,
    focused: bool,
    theme: &Theme,
) -> Block<'a> {
    let mut block = Block::bordered()
        .border_style(theme.border(focused))
        .title(Line::from(Span::styled(
            format!(" {} ", title.to_uppercase()),
            theme.title(),
        )));
    if let Some(context) = context {
        block = block.title_top(
            Line::from(Span::styled(format!(" {context} "), theme.accent())).right_aligned(),
        );
    }
    block
}

/// `key: value` with the key dimmed and padded to `width`.
pub fn kv<'a>(key: &str, value: impl Into<String>, width: usize, theme: &Theme) -> Line<'a> {
    Line::from(vec![
        Span::styled(format!("{key:<width$} "), theme.dim()),
        Span::raw(value.into()),
    ])
}

pub fn kv_styled<'a>(key: &str, value: Span<'a>, width: usize, theme: &Theme) -> Line<'a> {
    Line::from(vec![
        Span::styled(format!("{key:<width$} "), theme.dim()),
        value,
    ])
}

/// A section heading inside the details pane.
pub fn heading<'a>(text: &str, theme: &Theme) -> Line<'a> {
    Line::from(Span::styled(
        format!("── {} ", text.to_uppercase()),
        theme.accent(),
    ))
}

pub fn fmt_num(value: f64) -> String {
    if !value.is_finite() {
        return "n/a".into();
    }
    let magnitude = value.abs();
    if magnitude == 0.0 {
        "0".into()
    } else if !(1e-3..1e6).contains(&magnitude) {
        format!("{value:.3e}")
    } else if magnitude >= 100.0 {
        format!("{value:.1}")
    } else {
        format!("{value:.4}")
    }
}

pub fn short_hash(hash: &str) -> String {
    hash.chars().take(12).collect()
}

/// Fits `text` in `width` columns, cutting with an ellipsis.
pub fn clip(text: &str, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= width {
        text.to_string()
    } else if width <= 1 {
        "…".into()
    } else {
        let mut out: String = text.chars().take(width - 1).collect();
        out.push('…');
        out
    }
}

pub fn empty_style() -> Style {
    Style::default()
}

pub fn blank_area(area: Rect) -> bool {
    area.width < 3 || area.height < 3
}
