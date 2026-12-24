//! A figure with a 3-D scene as one self-contained HTML file (issue #361, `docs/plotting.md`,
//! "Surfaces"): MANTRA's own viewer, with no dependency and no request to anything outside the
//! file.
//!
//! Everything of the scene that does not depend on the camera is computed here, by the renderer's
//! own scene model: the display map, each triangle cut to the box and coloured, each axis's ticks
//! and titles, the notes, the colour bar. The viewer script only turns the camera, projects, and
//! paints in the height-field painter's order, the same rules the SVG is drawn by. Without a
//! script the page still holds the poster frame's SVG (the same bytes `plot render` writes), the
//! top-down view, a summary by frame and the data as a table and a CSV.
//!
//! The viewer never starts playing by itself; it starts on the poster frame.

use crate::fill::Fills;
use crate::{layout, render_svg_with, surface, RenderError, RenderSettings, Rendered, View};
use mantra_plot_spec::theme::ResolvedTheme;
use mantra_plot_spec::{bytes_digest, ColumnValues, DataTable, Figure, Geom, Projection};
use serde_json::{json, Value};

/// The viewer's name in a rendering record.
/// The ids of the top-down view and of each frame's colour scale start with these: each stands
/// inline beside the poster, whose ids are the SVG's own.
const TOP_DOWN_IDS: &str = "top-down-";
const LEGEND_IDS: &str = "legend-";

pub const VIEWER_NAME: &str = "mantra-surface-viewer";
/// The schema of the JSON a page carries in `<script id="mantra-figure">`.
pub const VIEWER_PAYLOAD_SCHEMA: &str = "mantra.surface-viewer/v1alpha1";

const VIEWER_JS: &str = include_str!("../viewer/viewer.js");
const VIEWER_CSS: &str = include_str!("../viewer/viewer.css");

/// The digest of the viewer's script and style, as a page carries them.
pub fn viewer_digest() -> String {
    bytes_digest(format!("{VIEWER_JS}{VIEWER_CSS}").as_bytes())
}

/// A figure drawn as an HTML page.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderedHtml {
    pub html: String,
    /// The poster frame's SVG rendering, which the page holds as it is.
    pub poster: Rendered,
    pub viewer_digest: String,
}

/// Text in HTML content or a double-quoted attribute.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

/// JSON inside a `<script>` element: nothing in it can close the element or open a comment.
fn script_json(value: &Value) -> String {
    let text = serde_json::to_string(value).expect("JSON values serialize");
    text.replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('&', "\\u0026")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// A `data:` URI of `bytes` as `mime`, in base64 (RFC 2397, RFC 4648).
fn data_uri(mime: &str, bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = format!("data:{mime};base64,");
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |n, (k, b)| n | (u32::from(*b) << (16 - 8 * k)));
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A cell of a table as text: the shortest form of a number that reads back to it.
fn cell(values: &ColumnValues, row: usize) -> String {
    match values {
        ColumnValues::Number { data } => data
            .get(row)
            .copied()
            .flatten()
            .map(|v| v.to_string())
            .unwrap_or_default(),
        _ => values.text_at(row).unwrap_or_default().to_string(),
    }
}

/// A CSV field (RFC 4180).
fn csv_field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

/// The surface layers' tables of a figure, each once, in layer order.
fn surface_tables(figure: &Figure) -> Vec<&DataTable> {
    let mut out: Vec<&DataTable> = Vec::new();
    for layer in figure.layers.iter().filter(|l| l.geom == Geom::Surface) {
        if let Some(table) = layer.table.as_ref().and_then(|t| figure.table(t)) {
            if !out.iter().any(|t| t.id == table.id) {
                out.push(table);
            }
        }
    }
    out
}

/// One frame's scene, as the viewer paints it.
fn frame_payload(
    figure: &Figure,
    id: Option<&str>,
    rescaled: Option<&str>,
    theme: &ResolvedTheme,
    settings: &RenderSettings,
) -> Result<Value, RenderError> {
    let scene = figure.scene.as_ref().expect("a scene is checked first");
    let fills = Fills::new(figure, &theme.theme);
    let fallback = layout::surface_fallback_colour(&theme.theme);
    let model = surface::model(figure, scene, &fills, &fallback, &theme.theme)
        .map_err(|m| RenderError::Invalid(vec![m]))?;
    let view = surface::View::of(scene);
    // The ticker and a per-frame rescale are the page's own lines, not notes.
    let mut notes: Vec<String> = figure.notes.clone();
    if id.is_some() {
        notes.remove(0);
    }
    if let Some(rescaled) = rescaled {
        notes.retain(|n| n != rescaled);
    }
    let mut surfaces = Vec::new();
    let mut outcomes = Vec::new();
    for s in &model.surfaces {
        notes.extend(s.notes());
        let mut cells = Vec::new();
        for column in &s.cells {
            for c in column.iter().flatten() {
                // [top colour, underside colour, normal (3), the piece's points (3 each)].
                let triangle = |t: &Option<surface::Triangle>| match t {
                    None => Value::Null,
                    Some(t) => {
                        let mut v = vec![json!(t.colour), json!(t.underside)];
                        v.extend(t.normal.iter().map(|x| json!(x)));
                        v.extend(t.piece.iter().flatten().map(|x| json!(x)));
                        Value::Array(v)
                    }
                };
                cells.push(json!([
                    c.i,
                    c.j,
                    u8::from(c.cut),
                    c.quad.iter().flatten().collect::<Vec<_>>(),
                    triangle(&c.lower),
                    triangle(&c.upper),
                ]));
            }
        }
        surfaces.push(json!({
            "layer": s.layer.id,
            "name": s.layer.name,
            "xb": s.xb,
            "yb": s.yb,
            "cells": cells,
        }));
        // At the declared camera, as the poster draws it.
        let mut outcome = s.outcome.clone();
        outcome.triangles_underside = s
            .cells
            .iter()
            .flatten()
            .flatten()
            .flat_map(|c| [&c.lower, &c.upper])
            .flatten()
            .filter(|t| !t.top_seen(&view))
            .count();
        outcomes.push(serde_json::to_value(&outcome).expect("outcomes serialize"));
    }
    // The rows lifted onto the surfaces, decomposed as the SVG's are, a length in pixels taken
    // at the scale the viewer opens on (the declared camera on the whole canvas).
    let t = &theme.theme;
    let margin = 4.0 * t.typography.tick + 2.0 * t.typography.axis_title;
    let page = surface::fit(
        &view,
        model.half,
        (0.0, 0.0, settings.width, settings.height),
        margin,
    );
    let styles = layout::layer_styles(figure, t);
    let mut glyphs = Vec::new();
    for g in crate::lift::decompose(figure, &model, 1.0 / page.scale) {
        let style = layout::glyph_style(figure, t, &styles, g.layer);
        let shape = match &g.shape {
            Ok(crate::lift::Shape::Arrow {
                pieces,
                tip,
                tip_inside,
                headed,
                head_px,
                ..
            }) => json!({
                "kind": "arrow",
                // [column, row, triangle (0 lower, 1 upper, -1 none), side (1 above, -1 below,
                // 0 on), a (3), b (3)].
                "pieces": pieces.iter().map(|p| {
                    let mut v = vec![
                        json!(p.slot.column),
                        json!(p.slot.row),
                        json!(match p.slot.tri {
                            Some(crate::lift::Tri::Lower) => 0,
                            Some(crate::lift::Tri::Upper) => 1,
                            None => -1,
                        }),
                        json!(match p.slot.side {
                            crate::lift::Side::Above => 1,
                            crate::lift::Side::Below => -1,
                            crate::lift::Side::On => 0,
                        }),
                    ];
                    v.extend(p.a.iter().chain(p.b.iter()).map(|x| json!(x)));
                    Value::Array(v)
                }).collect::<Vec<_>>(),
                "tip": tip,
                "tip_inside": tip_inside,
                "headed": headed,
                "head_px": head_px,
            }),
            Ok(crate::lift::Shape::Mark { at, vertex }) => {
                let (d, filled) = layout::marker(style.shape, 0.0, 0.0, style.size);
                json!({
                    "kind": "mark",
                    "at": at,
                    "vertex": vertex,
                    "d": d,
                    "filled": filled,
                })
            }
            // Nothing of it is drawn: its outcome is the poster's.
            Err(_) => continue,
        };
        glyphs.push(json!({
            "layer": g.layer.id,
            "id": g.id,
            "row": g.row,
            "surface": g.surface,
            "shape": shape,
            "style": {
                "color": style.color,
                "inked": style.inked,
                "width": style.width,
                "dash": style.dash,
                "opacity": style.opacity,
            },
        }));
    }
    let ticks: Vec<Vec<Value>> = (0..3)
        .map(|k| {
            model.ticks[k]
                .iter()
                .map(|(t, label)| json!([model.maps[k].of_transformed(*t), label]))
                .collect()
        })
        .collect();
    let mut payload = json!({
        "id": id,
        "ticker": id.and_then(|_| figure.notes.first()),
        "notes": notes,
        "legend": layout::fill_legend_svg(figure, &theme.theme, LEGEND_IDS),
        "half": model.half,
        "ticks": ticks,
        "titles": model.titles,
        "surfaces": surfaces,
        "outcomes": outcomes,
    });
    // Written only where there are some, so a page without them keeps its bytes.
    if !glyphs.is_empty() {
        payload["glyphs"] = Value::Array(glyphs);
    }
    Ok(payload)
}

/// A frame's facts for a reader without the scene: per surface layer, the ranges of x and y,
/// the lowest and highest finite height with its row's id, and the rows by state.
fn summary_rows(figure: &Figure, frame: &str) -> String {
    let mut out = String::new();
    for layer in figure.layers.iter().filter(|l| l.geom == Geom::Surface) {
        let Some(table) = layer.table.as_ref().and_then(|t| figure.table(t)) else {
            continue;
        };
        let m = &layer.mapping;
        let column = |name: &Option<String>| name.as_ref().and_then(|n| table.column(n));
        let range = |name: &Option<String>| {
            let values: Vec<f64> = column(name)
                .map(|c| {
                    (0..table.rows())
                        .filter_map(|r| c.values.number_at(r))
                        .collect()
                })
                .unwrap_or_default();
            let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if lo <= hi {
                format!("{lo} to {hi}")
            } else {
                "none".into()
            }
        };
        let id = |r: usize| {
            column(&m.id)
                .map(|c| cell(&c.values, r))
                .unwrap_or_else(|| format!("row {}", r + 1))
        };
        let heights: Vec<(usize, f64)> = column(&m.z)
            .map(|c| {
                (0..table.rows())
                    .filter_map(|r| {
                        c.values
                            .number_at(r)
                            .filter(|v| v.is_finite())
                            .map(|v| (r, v))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let extreme = |pick: fn(f64, f64) -> bool| {
            heights
                .iter()
                .copied()
                .reduce(|a, b| if pick(b.1, a.1) { b } else { a })
                .map(|(r, v)| format!("{v} at {}", id(r)))
                .unwrap_or_else(|| "none".into())
        };
        let states = match table.column("state").map(|c| &c.values) {
            Some(ColumnValues::Category { levels, codes }) => levels
                .iter()
                .enumerate()
                .filter_map(|(k, level)| {
                    let n = codes.iter().filter(|c| **c == Some(k as u32)).count();
                    (n > 0).then(|| format!("{n} {}", level.replace('_', " ")))
                })
                .collect::<Vec<_>>()
                .join(", "),
            _ => format!(
                "{} with a height, {} without",
                heights.len(),
                table.rows() - heights.len()
            ),
        };
        out.push_str(&format!(
            "<tr><th scope=\"row\">{}</th><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>\n",
            escape(frame),
            escape(&layer.name),
            table.rows(),
            escape(&range(&m.x)),
            escape(&range(&m.y)),
            escape(&extreme(|a, b| a < b)),
            escape(&extreme(|a, b| a > b)),
            escape(&states),
        ));
    }
    out
}

/// Draws `figure`, which has a 3-D scene, as one self-contained HTML page. The settings' size is
/// the scene's on the page, `frame` the frame it opens on (absent: the poster) and `figure_id`
/// a project figure's id, written as `<meta name="mantra:figure">`.
pub fn render_html(
    figure: &Figure,
    theme: &ResolvedTheme,
    settings: &RenderSettings,
) -> Result<RenderedHtml, RenderError> {
    let Some(scene) = &figure.scene else {
        return Err(RenderError::Settings(
            "an HTML rendering is a 3-D scene to turn and step through; this figure has no scene: draw it as SVG or PNG".into(),
        ));
    };
    if settings.view != View::Scene {
        return Err(RenderError::Settings(
            "an HTML rendering carries its own top-down view; draw it with the scene view".into(),
        ));
    }
    // The poster: the SVG `plot render` draws (which checks the figure first).
    let poster = render_svg_with(figure, theme, settings, &[])?;
    let top = render_svg_with(
        figure,
        theme,
        &RenderSettings {
            view: View::TopDown,
            id_prefix: format!("{}{TOP_DOWN_IDS}", settings.id_prefix),
            ..settings.clone()
        },
        &[],
    )?;
    let axis = figure.frame.as_ref();
    let warning = axis.and_then(|a| a.rescaled());
    let ids: Vec<Option<String>> = match figure.frame_ids() {
        ids if ids.is_empty() => vec![None],
        ids => ids.into_iter().map(|s| Some(s.to_string())).collect(),
    };
    let mut frames = Vec::new();
    let mut summary = String::new();
    for id in &ids {
        let selected = match id {
            Some(id) => figure.select_frame(id).map_err(RenderError::Settings)?,
            None => figure.clone(),
        };
        frames.push(frame_payload(
            &selected,
            id.as_deref(),
            warning.as_deref(),
            theme,
            settings,
        )?);
        summary.push_str(&summary_rows(
            &selected,
            &id.as_ref()
                .and_then(|_| selected.notes.first().cloned())
                .unwrap_or_else(|| "the surface".into()),
        ));
    }
    let poster_index = ids
        .iter()
        .position(|id| id.is_some() && *id == poster.frame)
        .unwrap_or(0);
    let t = &theme.theme;
    let camera = &scene.camera;
    let (projection, distance) = match camera.projection {
        Projection::Orthographic => ("orthographic", None),
        Projection::Perspective { distance } => ("perspective", Some(distance)),
    };
    let payload = json!({
        "schema": VIEWER_PAYLOAD_SCHEMA,
        "title": figure.title,
        "width": settings.width,
        "height": settings.height,
        "camera": {
            "azimuth_deg": camera.azimuth_deg,
            "elevation_deg": camera.elevation_deg,
            "roll_deg": camera.roll_deg,
            "projection": projection,
            "distance": distance,
        },
        "mesh_lines": scene.mesh_lines,
        "two_sided": scene.shading == mantra_plot_spec::Shading::TwoSidedV1,
        "margin": 4.0 * t.typography.tick + 2.0 * t.typography.axis_title,
        "style": {
            "family": t.typography.family,
            "background": t.colors.background,
            "panel": t.colors.panel,
            "grid": t.colors.grid,
            "axis": t.colors.axis,
            "text": t.colors.text,
            "grid_width": t.lines.grid,
            "axis_width": t.lines.axis,
            "major_grid": t.major_grid,
            "tick": t.typography.tick,
            "axis_title": t.typography.axis_title,
            "ascent": crate::text::ascent(1.0),
        },
        "frame_axis": axis.map(|a| json!({
            "label": a.label,
            "unit": a.unit,
            "interval_ms": a.playback.interval_ms,
            "repeat": a.playback.repeat,
            "rescaled": warning,
        })),
        "poster": poster_index,
        "frames": frames,
    });

    // The data, every frame's rows, as a table and a CSV.
    let mut table_html = String::new();
    let mut csv = String::new();
    let mut rows = 0;
    for table in surface_tables(figure) {
        rows += table.rows();
        let names: Vec<&str> = table.columns.iter().map(|c| c.name.as_str()).collect();
        csv.push_str(
            &names
                .iter()
                .map(|n| csv_field(n))
                .collect::<Vec<_>>()
                .join(","),
        );
        csv.push_str("\r\n");
        table_html.push_str(&format!(
            "<table class=\"data\"><caption>{}</caption>\n<thead><tr>{}</tr></thead>\n<tbody>\n",
            escape(&table.id),
            names
                .iter()
                .map(|n| format!("<th scope=\"col\">{}</th>", escape(n)))
                .collect::<String>()
        ));
        for r in 0..table.rows() {
            let values: Vec<String> = table.columns.iter().map(|c| cell(&c.values, r)).collect();
            csv.push_str(
                &values
                    .iter()
                    .map(|v| csv_field(v))
                    .collect::<Vec<_>>()
                    .join(","),
            );
            csv.push_str("\r\n");
            table_html.push_str("<tr>");
            for v in &values {
                table_html.push_str(&format!("<td>{}</td>", escape(v)));
            }
            table_html.push_str("</tr>\n");
        }
        table_html.push_str("</tbody></table>\n");
    }

    let title = escape(&figure.title);
    let frame_word = match (&poster.frame, axis) {
        (Some(_), Some(a)) => format!(
            "frame {} of {} of {}",
            poster_index + 1,
            ids.len(),
            escape(&a.label)
        ),
        _ => "the scene".into(),
    };
    // The top-down view is drawn once, at the poster frame: it says which, since the viewer's
    // frame moves and it does not ("View from above" turns the viewer's own camera).
    let top_frame = match &poster.frame {
        Some(id) => figure
            .select_frame(id)
            .ok()
            .and_then(|f| f.notes.first().cloned())
            .map(|ticker| format!(" of {}", escape(&ticker)))
            .unwrap_or_default(),
        None => String::new(),
    };
    let svg_body = |svg: &str| {
        svg.strip_prefix("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
            .unwrap_or(svg)
            .to_string()
    };
    let mut html = String::new();
    html.push_str("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    html.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    html.push_str(&format!(
        "<meta name=\"generator\" content=\"mantra-plot-render {}\">\n",
        crate::VERSION
    ));
    html.push_str(&format!(
        "<meta name=\"mantra:figure-digest\" content=\"{}\">\n<meta name=\"mantra:viewer\" content=\"{VIEWER_NAME} {}\">\n",
        poster.figure_digest,
        viewer_digest()
    ));
    if let Some(id) = &settings.figure_id {
        html.push_str(&format!(
            "<meta name=\"mantra:figure\" content=\"{}\">\n",
            escape(id)
        ));
    }
    // A theme that leaves the title off the canvas leaves it off the page too; the document's
    // title and the viewer's description still name the figure.
    let heading = if t.titles.figure {
        format!("<h1>{title}</h1>\n")
    } else {
        String::new()
    };
    html.push_str(&format!(
        "<title>{title}</title>\n<style>\n{VIEWER_CSS}</style>\n</head>\n<body>\n<main class=\"mantra-figure\">\n{heading}"
    ));
    // The viewer, shown by its script.
    html.push_str(
        "<section id=\"mantra-viewer\" class=\"viewer\" hidden aria-label=\"Interactive scene\">\n",
    );
    html.push_str(&format!(
        "<div class=\"stage\"><canvas id=\"mantra-canvas\" width=\"{w}\" height=\"{h}\" tabindex=\"0\" role=\"img\" aria-label=\"{title}: the arrow keys turn the camera, R resets it\"></canvas><div id=\"mantra-legend\" class=\"legend\"></div></div>\n",
        w = settings.width,
        h = settings.height
    ));
    if let Some(a) = axis {
        let n = ids.len();
        html.push_str(&format!(
            "<div class=\"controls\" role=\"group\" aria-label=\"Frames of {label}\">\n\
<button id=\"mantra-play\" type=\"button\" aria-pressed=\"false\">Play</button>\n\
<button id=\"mantra-prev\" type=\"button\" aria-label=\"Previous frame\">&#9664;</button>\n\
<input id=\"mantra-scrub\" type=\"range\" min=\"0\" max=\"{max}\" step=\"1\" value=\"{poster_index}\" aria-label=\"Frame of {label}\">\n\
<button id=\"mantra-next\" type=\"button\" aria-label=\"Next frame\">&#9654;</button>\n\
<label>Speed <select id=\"mantra-speed\"><option value=\"0.5\">0.5x</option><option value=\"1\" selected>1x</option><option value=\"2\">2x</option></select></label>\n\
<label><input id=\"mantra-loop\" type=\"checkbox\"{checked}> Loop</label>\n\
</div>\n",
            label = escape(&a.label),
            max = n.saturating_sub(1),
            checked = if a.playback.repeat { " checked" } else { "" },
        ));
        html.push_str("<p id=\"mantra-ticker\" class=\"ticker\" aria-live=\"polite\"></p>\n");
        if let Some(w) = &warning {
            html.push_str(&format!(
                "<p id=\"mantra-rescaled\" class=\"warning\" role=\"note\">{}</p>\n",
                escape(w)
            ));
        }
    }
    html.push_str(
        "<div class=\"camera\" role=\"group\" aria-label=\"Camera\">\n\
<label>Azimuth <input id=\"mantra-azimuth\" type=\"range\" min=\"-180\" max=\"180\" step=\"1\"></label>\n\
<label>Elevation <input id=\"mantra-elevation\" type=\"range\" min=\"-90\" max=\"90\" step=\"1\"></label>\n\
<button id=\"mantra-above\" type=\"button\">View from above</button>\n\
<button id=\"mantra-reset\" type=\"button\">Reset camera</button>\n\
</div>\n<p id=\"mantra-underside\" class=\"notes\" hidden></p>\n<ul id=\"mantra-notes\" class=\"notes\"></ul>\n</section>\n",
    );
    // What a reader without the script has: the poster, the view from above, a summary, the data.
    html.push_str(&format!(
        "<figure id=\"mantra-poster\" class=\"poster\">\n{}<figcaption>The static rendering of {frame_word}.</figcaption>\n</figure>\n",
        svg_body(&poster.svg)
    ));
    html.push_str(&format!(
        "<details id=\"mantra-top-down\"><summary>Top-down view{}</summary>\n{}</details>\n",
        top_frame,
        svg_body(&top.svg)
    ));
    // Collapsed, as the data is: a row per frame and surface grows with the frames.
    let summary_title = match axis {
        Some(_) => format!("Summary ({} frames)", ids.len()),
        None => "Summary".to_string(),
    };
    html.push_str(&format!(
        "<details id=\"mantra-summary\" class=\"summary\"><summary>{summary_title}</summary>\n<table>\n<thead><tr><th scope=\"col\">Frame</th><th scope=\"col\">Surface</th><th scope=\"col\">Rows</th><th scope=\"col\">x</th><th scope=\"col\">y</th><th scope=\"col\">Lowest height</th><th scope=\"col\">Highest height</th><th scope=\"col\">Rows by state</th></tr></thead>\n<tbody>\n"
    ));
    html.push_str(&summary);
    html.push_str("</tbody></table>\n</details>\n");
    html.push_str(&format!(
        "<details id=\"mantra-data\"><summary>Data ({rows} rows)</summary>\n<p><a download=\"figure.csv\" href=\"{}\">The data as CSV</a></p>\n{table_html}</details>\n",
        data_uri("text/csv;charset=utf-8", csv.as_bytes())
    ));
    html.push_str("</main>\n");
    html.push_str(&format!(
        "<script type=\"application/json\" id=\"mantra-figure\">{}</script>\n",
        script_json(&payload)
    ));
    html.push_str(&format!(
        "<script>\n{VIEWER_JS}</script>\n</body>\n</html>\n"
    ));
    Ok(RenderedHtml {
        html,
        poster,
        viewer_digest: viewer_digest(),
    })
}
