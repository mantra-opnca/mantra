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

/// The widest the run list is drawn, and the narrowest.
pub const NAVIGATOR_WIDTHS: (u16, u16) = (24, 36);

/// Three columns, or one column holding `column` (0 navigator, 1 main, 2 inspector). The run
/// list is as wide as its names need (`navigator`, held to `NAVIGATOR_WIDTHS` and a quarter of
/// the screen), the inspector about three tenths, and the main column has the rest.
pub fn body(area: Rect, column: usize, navigator: u16) -> Body {
    if area.width >= NARROW_BELOW {
        let navigator = navigator
            .clamp(NAVIGATOR_WIDTHS.0, NAVIGATOR_WIDTHS.1)
            .min((area.width / 4).max(NAVIGATOR_WIDTHS.0));
        let inspector = (area.width * 28 / 100).clamp(30, 48);
        let [navigator, main, inspector] = Layout::horizontal([
            Constraint::Length(navigator),
            Constraint::Min(30),
            Constraint::Length(inspector),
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
