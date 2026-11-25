//! The model map figure (issue #334): its cells, read back from the figure's own table and from
//! the SVG the renderer draws (each cell's text placed against the axis labels), are the map's;
//! tiles cover the columns in order; the PNG is the same bytes twice.

use std::collections::BTreeMap;

use mantra_authoring::model_map::{project, ModelMap};
use mantra_authoring::{package_document, Gate};
use mantra_model::ModelPackage;
use mantra_plot::model_map::{figure, tiles};
use mantra_plot::theme::{resolve, Theme};
use mantra_plot::{ColumnValues, Figure};
use mantra_plot_render::{render_png, render_svg, RenderError, RenderSettings};

const FIXTURES: [&str; 4] = [
    "fixtures/one_compartment_oral.model.json",
    "fixtures/parent_metabolite_enterohepatic.model.json",
    "validation/global_start/fixtures/full_tmdd.model.json",
    "validation/model_events/fixtures/platelet.model.json",
];

fn map_of(path: &str) -> ModelMap {
    let bytes = std::fs::read(format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let document = package_document(&bytes, Gate::Load).unwrap();
    let package: ModelPackage = serde_json::from_value(document).unwrap();
    project(&package).unwrap()
}

type Cells = BTreeMap<(usize, usize), String>;

/// The map's off-diagonal cells as their display ids, joined.
fn expected(map: &ModelMap) -> Cells {
    map.cells()
        .into_iter()
        .map(|(k, ids)| (k, ids.join(",")))
        .collect()
}

/// A level's node index: the number it starts with.
fn index_of_level(level: &str) -> usize {
    level
        .split_whitespace()
        .next()
        .unwrap()
        .parse::<usize>()
        .unwrap()
        - 1
}

/// The cells of the figure's `labels` table.
fn table_cells(figure: &Figure) -> Cells {
    let table = figure.tables.iter().find(|t| t.id == "labels").unwrap();
    let column = |name: &str| table.column(name).unwrap();
    let level = |name: &str, row: usize| -> String {
        match &column(name).values {
            ColumnValues::Category { levels, codes } => {
                levels[codes[row].unwrap() as usize].clone()
            }
            _ => panic!("{name} is a category"),
        }
    };
    let rows = match &column("label").values {
        ColumnValues::Text { data } => data.len(),
        _ => panic!(),
    };
    let mut out = Cells::new();
    for r in 0..rows {
        let (i, j) = (
            index_of_level(&level("row", r)),
            index_of_level(&level("column", r)),
        );
        if i != j {
            out.insert(
                (i, j),
                column("label").values.text_at(r).unwrap().to_string(),
            );
        }
    }
    out
}

struct SvgText {
    x: f64,
    y: f64,
    rotated: bool,
    anchor: String,
    text: String,
}

fn attribute(tag: &str, name: &str) -> Option<String> {
    let start = tag.find(&format!(" {name}=\""))? + name.len() + 3;
    let end = tag[start..].find('"')? + start;
    Some(tag[start..end].to_string())
}

fn texts(svg: &str) -> Vec<(bool, SvgText)> {
    let cells_start = svg.find("data-table=\"labels\"").unwrap();
    let cells_end = cells_start + svg[cells_start..].find("</g>").unwrap();
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(offset) = svg[at..].find("<text ") {
        let start = at + offset;
        let close = start + svg[start..].find('>').unwrap();
        let end = close + svg[close..].find("</text>").unwrap();
        let tag = &svg[start..close];
        out.push((
            start > cells_start && start < cells_end,
            SvgText {
                x: attribute(tag, "x").unwrap().parse().unwrap(),
                y: attribute(tag, "y").unwrap().parse().unwrap(),
                rotated: tag.contains("transform=\"rotate("),
                anchor: attribute(tag, "text-anchor").unwrap_or_default(),
                text: svg[close + 1..end].replace("&amp;", "&"),
            },
        ));
        at = end;
    }
    out
}

/// The cells the SVG draws: every cell text placed at the nearest column label (by x) and row
/// label (by y), the axis labels being the texts that spell a level.
fn svg_cells(svg: &str, figure: &Figure) -> Cells {
    let levels = |scale: &mantra_plot::Scale| match scale {
        mantra_plot::Scale::Discrete { levels, .. } => levels.clone(),
        _ => panic!("the map's scales are discrete"),
    };
    let (columns, rows) = (levels(&figure.x), levels(&figure.y));
    let all = texts(svg);
    let x_labels: Vec<&SvgText> = all
        .iter()
        .filter(|(cell, t)| {
            !cell && columns.contains(&t.text) && (t.rotated || t.anchor == "middle")
        })
        .map(|(_, t)| t)
        .collect();
    let y_labels: Vec<&SvgText> = all
        .iter()
        .filter(|(cell, t)| !cell && rows.contains(&t.text) && !t.rotated && t.anchor == "end")
        .map(|(_, t)| t)
        .collect();
    assert_eq!(x_labels.len(), columns.len());
    assert_eq!(y_labels.len(), rows.len());
    let nearest = |labels: &[&SvgText], at: f64, horizontal: bool| -> usize {
        let label = labels
            .iter()
            .min_by(|a, b| {
                let d = |t: &SvgText| (if horizontal { t.x } else { t.y } - at).abs();
                d(a).partial_cmp(&d(b)).unwrap()
            })
            .unwrap();
        index_of_level(&label.text)
    };
    let mut out = Cells::new();
    for (_, t) in all.iter().filter(|(cell, _)| *cell) {
        let (i, j) = (
            nearest(&y_labels, t.y, false),
            nearest(&x_labels, t.x, true),
        );
        if i != j {
            out.insert((i, j), t.text.clone());
        } else {
            assert!(t.text.starts_with('['), "a diagonal holds a role letter");
        }
    }
    out
}

/// Renders at the first height the ledger fits.
fn settings_for(figure: &Figure) -> RenderSettings {
    let theme = resolve(&Theme::light(), &[]).unwrap();
    let width = (300.0 + 70.0 * levels_len(&figure.x)).max(760.0);
    let mut height = 400.0;
    loop {
        let settings = RenderSettings {
            width,
            height,
            ..RenderSettings::default()
        };
        match render_svg(figure, &theme, &settings) {
            Ok(_) => return settings,
            Err(RenderError::TooSmall(_)) => height += 200.0,
            Err(e) => panic!("{e}"),
        }
    }
}

fn levels_len(scale: &mantra_plot::Scale) -> f64 {
    match scale {
        mantra_plot::Scale::Discrete { levels, .. } => levels.len() as f64,
        _ => 0.0,
    }
}

#[test]
fn the_figure_and_its_svg_hold_the_map_s_cells() {
    let theme = resolve(&Theme::light(), &[]).unwrap();
    for path in FIXTURES {
        let map = map_of(path);
        let fig = figure(&map, None).unwrap();
        assert!(
            fig.problems(mantra_plot_render::SUPPORTED_CAPABILITIES)
                .is_empty(),
            "{path}"
        );
        assert_eq!(table_cells(&fig), expected(&map), "{path}: the table");
        let settings = settings_for(&fig);
        let svg = render_svg(&fig, &theme, &settings).unwrap().svg;
        assert_eq!(svg_cells(&svg, &fig), expected(&map), "{path}: the SVG");
        assert!(
            svg.contains(map.semantic_hash.as_deref().unwrap()),
            "{path}"
        );
        // Every relation's ledger line is a note.
        for relation in &map.relations {
            assert!(
                fig.notes.iter().any(|n| n.starts_with(&format!(
                    "{} {}: ",
                    relation.display_id,
                    relation.kind.name()
                ))),
                "{path}: {}",
                relation.id
            );
        }
    }
}

#[test]
fn tiles_cover_the_columns_in_order_and_name_their_neighbours() {
    let theme = resolve(&Theme::light(), &[]).unwrap();
    let map = map_of("validation/model_events/fixtures/platelet.model.json");
    let bands = tiles(&map, 5);
    assert_eq!(bands, [0..5, 5..10, 10..14]);
    let mut union = Cells::new();
    for t in 0..bands.len() {
        let fig = figure(&map, Some((t, &bands))).unwrap();
        let settings = settings_for(&fig);
        let svg = render_svg(&fig, &theme, &settings).unwrap().svg;
        let cells = svg_cells(&svg, &fig);
        assert_eq!(cells, table_cells(&fig));
        for (_, j) in cells.keys() {
            assert!(bands[t].contains(j), "a tile draws only its own columns");
        }
        union.extend(cells);
        let tile_note = fig.notes.iter().find(|n| n.starts_with("tile ")).unwrap();
        assert_eq!(t > 0, tile_note.contains("previous: tile"));
        assert_eq!(t + 1 < bands.len(), tile_note.contains("next: tile"));
    }
    assert_eq!(union, expected(&map));
    assert!(figure(&map, Some((3, &bands))).is_err());
}

#[test]
fn the_png_is_the_same_bytes_twice() {
    let theme = resolve(&Theme::light(), &[]).unwrap();
    let map = map_of("fixtures/one_compartment_oral.model.json");
    let fig = figure(&map, None).unwrap();
    let settings = settings_for(&fig);
    let (first, _) = render_png(&fig, &theme, &settings).unwrap();
    let (second, _) = render_png(&fig, &theme, &settings).unwrap();
    assert_eq!(first, second);
}
