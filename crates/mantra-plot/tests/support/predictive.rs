//! Frozen predictive-check summaries (`tests/fixtures/predictive/`, trimmed copies of summaries
//! the VPC and NCA studies once wrote; nothing rewrites them) and the checks every figure drawn
//! from one is held to.

#![allow(dead_code)]

use mantra_plot::{Figure, Geom};
use mantra_plot_render::{render_svg, RenderSettings};
use mantra_plot_spec::theme::resolve;
use mantra_plot_spec::Theme;
use serde_json::Value;
use std::path::Path;

fn path(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/predictive")
        .join(name)
}

/// A fixture as JSON, to be edited before it is read as a summary.
pub fn json(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(path(name)).unwrap()).unwrap()
}

/// A fixture (or an edited copy) read as its summary type; the reader denies unknown fields.
pub fn typed<T: serde::de::DeserializeOwned>(value: Value) -> T {
    serde_json::from_value(value).unwrap()
}

pub fn load<T: serde::de::DeserializeOwned>(name: &str) -> T {
    typed(json(name))
}

/// The numbers of column `column` of table `table`.
pub fn numbers(figure: &Figure, table: &str, column: &str) -> Vec<Option<f64>> {
    let c = figure
        .table(table)
        .unwrap_or_else(|| panic!("no table {table}"))
        .column(column)
        .unwrap_or_else(|| panic!("no column {column} in {table}"));
    (0..c.values.len()).map(|r| c.values.number_at(r)).collect()
}

/// The text (or category level) of each row of column `column` of table `table`.
pub fn texts(figure: &Figure, table: &str, column: &str) -> Vec<Option<String>> {
    let c = figure
        .table(table)
        .unwrap_or_else(|| panic!("no table {table}"))
        .column(column)
        .unwrap_or_else(|| panic!("no column {column} in {table}"));
    (0..c.values.len())
        .map(|r| c.values.text_at(r).map(str::to_string))
        .collect()
}

pub fn layer_ids(figure: &Figure) -> Vec<&str> {
    figure.layers.iter().map(|l| l.id.as_str()).collect()
}

pub fn geoms(figure: &Figure) -> Vec<&'static str> {
    figure.layers.iter().map(|l| l.geom.name()).collect()
}

pub fn has_note(figure: &Figure, needle: &str) -> bool {
    figure.notes.iter().any(|n| n.contains(needle))
}

/// The figure is well formed, renders, and every note it carries is on the SVG; every layer
/// reading a table has its group in the SVG. Returns the SVG.
pub fn renders(figure: &Figure) -> String {
    assert!(
        figure.problems(&[]).is_empty(),
        "{}: {:?}",
        figure.title,
        figure.problems(&[])
    );
    let theme = resolve(&Theme::light(), &[]).unwrap();
    let rendered = render_svg(
        figure,
        &theme,
        &RenderSettings {
            width: 900.0,
            height: 640.0,
            ..RenderSettings::default()
        },
    )
    .unwrap_or_else(|e| panic!("{}: {e}", figure.title));
    let svg = rendered.svg;
    let printed = printed_notes(&svg);
    for note in &figure.notes {
        let escaped = mantra_plot_render::scene::escape(note);
        assert!(
            printed.contains(&escaped),
            "{}: `{note}` is not on the SVG ({printed})",
            figure.title
        );
    }
    // The terminal's flat view of every panel carries every note and a series per drawn layer.
    for panel in figure.panels() {
        let flat = figure.flatten(&panel);
        for note in &figure.notes {
            assert!(
                flat.notes.contains(note),
                "{}: flat view lacks `{note}`",
                figure.title
            );
        }
        assert!(
            !flat.series.is_empty(),
            "{}: panel {} has no series",
            figure.title,
            panel.describe()
        );
    }
    for layer in &figure.layers {
        if layer.table.is_some() && !matches!(layer.geom, Geom::Reference { .. }) {
            assert!(
                svg.contains(&format!("id=\"layer-{}-", layer.id)),
                "{}: layer {} is not drawn",
                figure.title,
                layer.id
            );
        }
    }
    svg
}

/// The SVG's printed notes, their wrapped lines joined by a space again.
pub fn printed_notes(svg: &str) -> String {
    let Some(start) = svg.find("id=\"notes\"") else {
        return String::new();
    };
    let group = &svg[start..];
    let group = &group[..group.find("</g>").unwrap_or(group.len())];
    let mut lines = Vec::new();
    let mut rest = group;
    while let Some(open) = rest.find("<text") {
        let body = &rest[open..];
        let from = body.find('>').unwrap() + 1;
        let to = body.find("</text>").unwrap();
        lines.push(body[from..to].to_string());
        rest = &body[to..];
    }
    lines.join(" ")
}
