//! The model view (issues #189 and #223): the selected artifact's model package as `mantra model
//! show` prints it, or as its map, the N2 matrix of the compiled plan with its relation ledger.
//! Both are `mantra-authoring`'s own renderings, so the workspace draws no model of its own.

use super::panel;
use crate::app::{App, Focus, ModelView};
use mantra_api::authoring::{model_map, render};
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use ratatui::Frame;

/// The text of the model view at `width` columns, or why there is none.
pub fn text(app: &App, view: ModelView, width: usize) -> Result<String, String> {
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
    let block = panel(title, Some(context), app.focus == Focus::Plot, theme);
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
    let max_scroll = lines.len().saturating_sub(visible) as u16;
    let scroll = (app.model_scroll.0.min(max_scroll), app.model_scroll.1);
    // A page of prose wraps; a listing or a map keeps its columns and scrolls sideways.
    let paragraph = Paragraph::new(lines).block(block);
    let paragraph = if matches!(view, ModelView::Draft | ModelView::Output) {
        paragraph.wrap(Wrap { trim: false }).scroll((scroll.0, 0))
    } else {
        paragraph.scroll(scroll)
    };
    frame.render_widget(paragraph, area);
}
