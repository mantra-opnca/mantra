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
pub mod stage;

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

/// `panel` for a panel `width` columns wide: the title is shown whole first, and the context
/// beside it keeps both its ends in what room is left, or is left out.
pub fn panel_fit<'a>(
    title: &'a str,
    context: Option<String>,
    focused: bool,
    theme: &Theme,
    width: u16,
) -> Block<'a> {
    let inside = (width as usize).saturating_sub(2);
    let title_shown = clip_themed(&format!(" {} ", title.to_uppercase()), inside, theme);
    let room = inside.saturating_sub(display_width(&title_shown) + 3);
    let mut block = Block::bordered()
        .border_style(theme.border(focused))
        .title(Line::from(Span::styled(title_shown, theme.title())));
    if let Some(context) = context.filter(|_| room >= 6) {
        block = block.title_top(
            Line::from(Span::styled(
                format!(" {} ", clip_middle(&context, room, theme)),
                theme.accent(),
            ))
            .right_aligned(),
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
        format!("{} {} ", theme.glyph("──", "--"), text.to_uppercase()),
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

/// The terminal columns `text` takes: a wide character two, a combining mark none.
pub fn display_width(text: &str) -> usize {
    Span::raw(text).width()
}

fn char_width(c: char) -> usize {
    if c.is_ascii() {
        1
    } else {
        let mut buffer = [0u8; 4];
        display_width(c.encode_utf8(&mut buffer))
    }
}

/// The longest prefix of `text` that fits in `width` columns.
fn prefix_within(text: &str, width: usize) -> &str {
    let mut used = 0;
    for (at, c) in text.char_indices() {
        used += char_width(c);
        if used > width {
            return &text[..at];
        }
    }
    text
}

/// Fits `text` in `width` columns, cutting with an ellipsis (`...` where glyphs are off:
/// `clip_plain`). Width is counted in terminal columns, so a wide character keeps the table's
/// columns.
pub fn clip(text: &str, width: usize) -> String {
    clip_with(text, width, "…")
}

/// `clip` in the theme's charset.
pub fn clip_themed(text: &str, width: usize, theme: &Theme) -> String {
    clip_with(text, width, theme.glyph("…", "~"))
}

fn clip_with(text: &str, width: usize, mark: &str) -> String {
    if width == 0 {
        return String::new();
    }
    if display_width(text) <= width {
        text.to_string()
    } else if width <= 1 {
        mark.into()
    } else {
        format!("{}{mark}", prefix_within(text, width - 1))
    }
}

/// Fits `text` in `width` columns keeping both ends: a run id's distinguishing tail stays.
pub fn clip_middle(text: &str, width: usize, theme: &Theme) -> String {
    if display_width(text) <= width {
        return text.to_string();
    }
    if width < 5 {
        return clip_themed(text, width, theme);
    }
    let mark = theme.glyph("…", "~");
    let tail_room = (width - 1) / 2;
    let head = prefix_within(text, width - 1 - tail_room);
    let mut tail_start = text.len();
    let mut used = 0;
    for (at, c) in text.char_indices().rev() {
        used += char_width(c);
        if used > tail_room {
            break;
        }
        tail_start = at;
    }
    format!("{head}{mark}{}", &text[tail_start..])
}

/// Styled lines wrapped to `width` columns, broken at a space where there is one in the
/// last two thirds of the row and inside the word otherwise. The result is one line per
/// row, so a pane that scrolls knows exactly how far.
pub fn wrap_lines(lines: Vec<Line<'static>>, width: usize) -> Vec<Line<'static>> {
    let width = width.max(1);
    let mut out = Vec::with_capacity(lines.len());
    for line in lines {
        if line.width() <= width {
            out.push(line);
            continue;
        }
        let cells: Vec<(char, Style)> = line
            .spans
            .iter()
            .flat_map(|span| span.content.chars().map(move |c| (c, span.style)))
            .collect();
        // A row after the first is set in by two columns where the line starts at the margin,
        // so a wrapped value reads as part of the row above it and not as a new row.
        let indent = if width >= 24 && cells.first().is_some_and(|(c, _)| *c != ' ') {
            2
        } else {
            0
        };
        let mut start = 0;
        while start < cells.len() {
            let room = if start == 0 { width } else { width - indent };
            let mut used = 0;
            let mut end = start;
            while end < cells.len() {
                let w = char_width(cells[end].0);
                if used + w > room {
                    break;
                }
                used += w;
                end += 1;
            }
            if end == start {
                end = start + 1;
            }
            let mut next = end;
            if end < cells.len() {
                let floor = start + (end - start) / 3;
                if cells[end].0 == ' ' {
                    next = end + 1;
                } else if let Some(space) = (floor..end).rev().find(|&i| cells[i].0 == ' ') {
                    end = space;
                    next = space + 1;
                } else if let Some(separator) = (floor..end)
                    .rev()
                    .find(|&i| matches!(cells[i].0, '/' | '_' | '-' | '.' | ':' | ',' | '='))
                {
                    // A path or an identifier longer than the row breaks after a separator,
                    // never inside a name.
                    end = separator + 1;
                    next = separator + 1;
                }
            }
            let mut spans: Vec<Span<'static>> = Vec::new();
            if start > 0 && indent > 0 {
                spans.push(Span::raw(" ".repeat(indent)));
            }
            // The indent is a span of its own: no styled text is appended to it.
            let mut merged = false;
            for &(c, style) in &cells[start..end] {
                match spans.last_mut() {
                    Some(last) if last.style == style && merged => last.content.to_mut().push(c),
                    _ => spans.push(Span::styled(c.to_string(), style)),
                }
                merged = true;
            }
            let mut wrapped = Line::from(spans);
            wrapped.style = line.style;
            wrapped.alignment = line.alignment;
            out.push(wrapped);
            start = next;
        }
    }
    out
}

/// `text` in lines of at most `width` columns, broken after a `/` or at a space where it can be,
/// so a path is never cut inside a name; a continuation keeps the line's indent plus two.
pub fn wrap_at_separators(text: &str, width: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if width < 8 || chars.len() <= width {
        return vec![text.to_string()];
    }
    let indent = chars
        .iter()
        .take_while(|c| **c == ' ')
        .count()
        .min(width / 2)
        + 2;
    let mut out = Vec::new();
    let mut start = 0;
    let mut first = true;
    while start < chars.len() {
        let room = if first { width } else { width - indent };
        let rest = &chars[start..];
        if rest.len() <= room {
            out.push(rest.iter().collect::<String>());
            break;
        }
        // The last separator inside the room; none, and the line is cut at the room.
        let cut = (1..=room)
            .rev()
            .find(|&i| matches!(rest[i - 1], '/' | ' ') && i > room / 3)
            .unwrap_or(room);
        let piece: String = rest[..cut].iter().collect();
        out.push(piece.trim_end().to_string());
        start += cut;
        while start < chars.len() && chars[start] == ' ' {
            start += 1;
        }
        first = false;
    }
    let pad = " ".repeat(indent);
    out.iter()
        .enumerate()
        .map(|(i, line)| {
            if i == 0 {
                line.clone()
            } else {
                format!("{pad}{line}")
            }
        })
        .collect()
}

/// Draws a page of text that wraps and scrolls by rows in the main column, and records how
/// far it can scroll.
pub fn render_page(
    frame: &mut ratatui::Frame,
    area: Rect,
    block: Block,
    lines: Vec<Line<'static>>,
    app: &crate::app::App,
) {
    let mut lines = wrap_lines(lines, area.width.saturating_sub(2) as usize);
    let visible = area.height.saturating_sub(2) as usize;
    let max_scroll = lines.len().saturating_sub(visible) as u16;
    app.scroll_max.page_rows.set(max_scroll);
    app.scroll_max.page_columns.set(0);
    *app.regions.page_text.borrow_mut() = text_of(&lines);
    mark_matches(
        &mut lines,
        app.search_mark(crate::app::SearchTarget::Page),
        &app.theme,
    );
    let scroll = app.model_scroll.0.min(max_scroll);
    frame.render_widget(
        ratatui::widgets::Paragraph::new(lines)
            .block(block)
            .scroll((scroll, 0)),
        area,
    );
    scrollbar(
        frame,
        area,
        max_scroll as usize,
        scroll as usize,
        &app.theme,
    );
}

/// The rows `start..end` a table of `visible` rows shows of `count`, the cursor kept near the
/// middle: the one windowing rule of every strip.
pub fn window_of(cursor: usize, count: usize, visible: usize) -> (usize, usize) {
    let start = if visible == 0 {
        cursor
    } else {
        cursor
            .saturating_sub(visible / 2)
            .min(count.saturating_sub(visible))
    };
    (start, (start + visible.max(1)).min(count))
}

pub fn empty_style() -> Style {
    Style::default()
}

pub fn blank_area(area: Rect) -> bool {
    area.width < 3 || area.height < 3
}

/// Where a table's cursor is among its rows, for the panel's corner.
pub fn row_of(cursor: usize, count: usize) -> String {
    if count == 0 {
        "0 records".to_string()
    } else {
        format!("row {} of {count}", cursor.min(count - 1) + 1)
    }
}

/// Marks the lines a search matches: the one it is on reversed, the others in the accent.
pub fn mark_matches(
    lines: &mut [Line<'static>],
    mark: Option<(String, Option<usize>)>,
    theme: &Theme,
) {
    let Some((query, current)) = mark else {
        return;
    };
    for (index, line) in lines.iter_mut().enumerate() {
        if !line.to_string().to_lowercase().contains(&query) {
            continue;
        }
        let style = if current == Some(index) {
            theme
                .accent()
                .add_modifier(ratatui::style::Modifier::REVERSED)
        } else {
            theme.accent()
        };
        for span in &mut line.spans {
            span.style = style;
        }
    }
}

/// The plain text of each line, as a search reads a page.
pub fn text_of(lines: &[Line<'static>]) -> Vec<String> {
    lines.iter().map(Line::to_string).collect()
}

/// A scrollbar on the right border of `area`, drawn only where the content overflows.
pub fn scrollbar(
    frame: &mut ratatui::Frame,
    area: Rect,
    max_scroll: usize,
    scroll: usize,
    theme: &Theme,
) {
    if max_scroll == 0 || area.height < 4 {
        return;
    }
    let bar =
        ratatui::widgets::Scrollbar::new(ratatui::widgets::ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .track_symbol(Some(theme.glyph("│", "|")))
            .thumb_symbol(theme.glyph("█", "#"))
            .style(theme.dim());
    let mut state = ratatui::widgets::ScrollbarState::new(max_scroll + 1).position(scroll);
    frame.render_stateful_widget(
        bar,
        area.inner(ratatui::layout::Margin {
            vertical: 1,
            horizontal: 0,
        }),
        &mut state,
    );
}

/// Writes the ASCII theme's stand-in over every glyph a frame drew that the theme does not
/// allow: text from a report, a builder's title or an ellipsis reaches the screen through many
/// hands, and this is the one place all of it passes. Box-drawing borders stay, and so does a
/// sign with no one-column stand-in that means the same (`±`, `≤`, `σ`).
pub fn sweep_ascii(buffer: &mut ratatui::buffer::Buffer) {
    for cell in &mut buffer.content {
        let stand_in = match cell.symbol() {
            "…" => "~",
            "·" | "•" | "∙" => ".",
            "—" | "–" | "−" => "-",
            "→" => ">",
            "←" => "<",
            "↑" => "^",
            "↓" => "v",
            "×" => "x",
            "‹" => "<",
            "›" => ">",
            _ => continue,
        };
        cell.set_symbol(stand_in);
    }
}
