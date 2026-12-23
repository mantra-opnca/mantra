//! The model view (issues #189 and #223): the selected artifact's model package as `mantra model
//! show` prints it, or as its map, the N2 matrix of the compiled plan with its relation ledger.
//! Both are `mantra-authoring`'s own renderings, so the workspace draws no model of its own.

use crate::app::{App, Focus, ModelView};
use mantra_api::authoring::{model_map, render};
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

/// The text of the model view at `width` columns, or why there is none.
pub fn text(app: &App, view: ModelView, width: usize) -> Result<String, String> {
    // A map is the compiled plan's projection: built once and kept while nothing moved.
    let key = format!(
        "{:?}",
        (app.epoch(), app.selected, view, width, app.theme.glyphs)
    );
    if let Some((held, text)) = app.page_cache.borrow().as_ref() {
        if *held == key {
            return text.clone();
        }
    }
    let text = build_text(app, view, width);
    *app.page_cache.borrow_mut() = Some((key, text.clone()));
    text
}

fn build_text(app: &App, view: ModelView, width: usize) -> Result<String, String> {
    if view == ModelView::Draft {
        return Ok(app.draft_text());
    }
    if view == ModelView::Output {
        return Ok(app.model_output.clone());
    }
    let Some(model) = app.shown_model() else {
        return Err(match app.selected_entry() {
            Some(entry) => format!(
                "{} ({}) carries no model package; open the model file itself",
                entry.name(),
                entry.kind_word()
            ),
            None => "nothing opened".into(),
        });
    };
    match view {
        ModelView::Listing => Ok(render::render(model)),
        ModelView::Map => {
            let map = model_map::project(model)?;
            let charset = if app.theme.glyphs {
                model_map::Charset::Unicode
            } else {
                model_map::Charset::Ascii
            };
            Ok(model_map::render(&map, charset, width))
        }
        ModelView::Draft | ModelView::Output => unreachable!("handled above"),
    }
}

pub fn render(frame: &mut Frame, area: Rect, app: &App, view: ModelView) {
    let theme = &app.theme;
    let width = area.width.saturating_sub(2) as usize;
    let dot = theme.glyph("·", "-");
    let title = match view {
        ModelView::Listing => "model",
        ModelView::Map => "model map",
        ModelView::Draft => "model draft",
        ModelView::Output => "model output",
    };
    let mut context = match view {
        ModelView::Map => "M listing".to_string(),
        ModelView::Listing => "M map".to_string(),
        ModelView::Draft | ModelView::Output => "M listing".to_string(),
    };
    if let Some(word) = app.draft_word() {
        context = format!("{word} {dot} {context}");
    }
    let block = super::panel_fit(
        title,
        Some(context),
        app.focus == Focus::Plot,
        theme,
        area.width,
    );
    let lines: Vec<Line> = match text(app, view, width) {
        Ok(text) => text
            .lines()
            .map(|line| Line::from(line.to_string()))
            .collect(),
        // A model that does not compile has no map: the refusal is the compiler's, by name.
        Err(reason) => vec![
            Line::from(Span::styled(
                reason,
                theme.state(crate::theme::StateKind::Fail),
            )),
            Line::from(""),
            Line::from(Span::styled(
                "`model listing` shows the package as it is written",
                theme.dim(),
            )),
        ],
    };
    let visible = area.height.saturating_sub(2) as usize;
    let wraps = matches!(view, ModelView::Draft | ModelView::Output);
    let mut lines = if wraps {
        super::wrap_lines(lines, width)
    } else {
        lines
    };
    *app.regions.page_text.borrow_mut() = super::text_of(&lines);
    super::mark_matches(
        &mut lines,
        app.search_mark(crate::app::SearchTarget::Page),
        theme,
    );
    let max_scroll = lines.len().saturating_sub(visible) as u16;
    let widest = lines.iter().map(Line::width).max().unwrap_or(0);
    let max_columns = widest.saturating_sub(width) as u16;
    app.scroll_max.page_rows.set(max_scroll);
    app.scroll_max.page_columns.set(max_columns);
    let scroll = (
        app.model_scroll.0.min(max_scroll),
        app.model_scroll.1.min(max_columns),
    );
    // A page of prose wraps; a listing or a map keeps its columns and scrolls sideways.
    let paragraph = Paragraph::new(lines).block(block);
    let paragraph = if wraps {
        paragraph.scroll((scroll.0, 0))
    } else {
        paragraph.scroll(scroll)
    };
    frame.render_widget(paragraph, area);
    super::scrollbar(frame, area, max_scroll as usize, scroll.0 as usize, theme);
}
