//! The frame: header, palette, body, footer; three columns wide, one column narrow.

use ratatui::layout::{Constraint, Layout, Rect};

/// Below this width the body is one column showing the focused panel.
pub const NARROW_BELOW: u16 = 100;

pub struct Frame {
    pub header: Rect,
    pub palette: Rect,
    pub body: Rect,
    pub footer: Rect,
}

/// `palette_rows` is 1 for the input line alone, more while suggestions drop below it;
/// `footer_rows` is 1, more while a long status is shown whole.
pub fn frame(area: Rect, palette_rows: u16, footer_rows: u16) -> Frame {
    let [header, palette, body, footer] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(palette_rows.max(1) + 2),
        Constraint::Min(3),
        Constraint::Length(footer_rows.max(1)),
    ])
    .areas(area);
    Frame {
        header,
        palette,
        body,
        footer,
    }
}

pub struct Body {
    pub navigator: Option<Rect>,
    pub main: Option<Rect>,
    pub inspector: Option<Rect>,
}

/// Three columns, or one column holding `column` (0 navigator, 1 main, 2 inspector).
pub fn body(area: Rect, column: usize) -> Body {
    if area.width >= NARROW_BELOW {
        let [navigator, main, inspector] = Layout::horizontal([
            Constraint::Percentage(20),
            Constraint::Percentage(52),
            Constraint::Percentage(28),
        ])
        .areas(area);
        Body {
            navigator: Some(navigator),
            main: Some(main),
            inspector: Some(inspector),
        }
    } else {
        Body {
            navigator: (column == 0).then_some(area),
            main: (column == 1).then_some(area),
            inspector: (column == 2).then_some(area),
        }
    }
}

/// The main column: a plot over a strip (the event table or the progress records).
pub fn main_split(area: Rect) -> (Rect, Rect) {
    let strip = (area.height / 3).clamp(6, 14);
    let [plot, strip] =
        Layout::vertical([Constraint::Min(5), Constraint::Length(strip)]).areas(area);
    (plot, strip)
}
