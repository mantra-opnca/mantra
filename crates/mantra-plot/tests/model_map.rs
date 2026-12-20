//! The model map figure (issue #334): its cells, read back from the figure's own table and from
//! the SVG the renderer draws (each cell's text placed against the axis labels), are the map's;
//! tiles cover the columns in order; the PNG is the same bytes twice.

use std::collections::BTreeMap;

use mantra_authoring::model_map::{project, read, ModelMap, RelationKind};
use mantra_authoring::{package_document, Gate};
use mantra_model::ModelPackage;
use mantra_plot::model_map::{figure, tiles};
use mantra_plot::theme::{resolve, Theme};
use mantra_plot::{ColumnValues, Figure};
use mantra_plot_render::{render_png, render_svg, RenderError, RenderSettings};

const FIXTURES: [&str; 5] = [
    "fixtures/one_compartment_oral.model.json",
    "fixtures/parent_metabolite_enterohepatic.model.json",
    "validation/global_start/fixtures/full_tmdd.model.json",
    "validation/model_events/fixtures/platelet.model.json",
    "fixtures/reactions/ligand_receptor_signal.model.json",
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
    assert_eq!(bands, [0..5, 5..10, 10..15, 15..19]);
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
    assert!(figure(&map, Some((4, &bands))).is_err());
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

/// The fill level of every relation cell of the figure's `relations` table, by its relation ids.
fn cell_levels(figure: &Figure) -> BTreeMap<String, String> {
    let table = figure.tables.iter().find(|t| t.id == "labels").unwrap();
    let ids = table.column("id").unwrap();
    let ColumnValues::Category { levels, codes } = &table.column("kind").unwrap().values else {
        panic!("the kind is a category");
    };
    let rows = match &ids.values {
        ColumnValues::Text { data } => data.len(),
        _ => panic!(),
    };
    (0..rows)
        .filter_map(|r| {
            codes[r].map(|code| {
                (
                    ids.values.text_at(r).unwrap().to_string(),
                    levels[code as usize].clone(),
                )
            })
        })
        .collect()
}

#[test]
fn a_kind_has_one_colour_slot_in_every_map_and_the_legend_names_each() {
    let closed = mantra_plot::model_map::colour_slots("one_compartment_linear");
    let generic = mantra_plot::model_map::colour_slots("generic_ode");
    // Five slots each, the palette's five colours after the ink; a kind is in the same slot in
    // both families wherever it is in both.
    assert_eq!(closed.len(), 5);
    assert_eq!(generic.len(), 5);
    for kind in RelationKind::ALL {
        let slot = |slots: &[(Vec<RelationKind>, String)]| {
            slots.iter().position(|(kinds, _)| kinds.contains(&kind))
        };
        if let (Some(a), Some(b)) = (slot(&closed), slot(&generic)) {
            assert_eq!(a, b, "{}", kind.name());
        }
        assert!(
            slot(&closed).is_some() || slot(&generic).is_some(),
            "{} has no colour",
            kind.name()
        );
    }
    // In a closed-form map a dose modifier's cell shares the removal's slot, and the legend
    // names both; in a generic_ode map it is the slot's only kind.
    let map = map_of("fixtures/one_compartment_oral.model.json");
    let fig = figure(&map, None).unwrap();
    let levels = cell_levels(&fig);
    assert_eq!(levels["modify:lag->extravascular"], "removal or modify");
    assert_eq!(levels["removal:central->outside"], "removal or modify");
    assert_eq!(levels["input:extravascular->depot"], "input");
    let Some(mantra_plot::ColorScale::Discrete { levels: legend, .. }) = &fig.fill else {
        panic!("the figure fills by kind");
    };
    assert_eq!(
        legend,
        &[
            "input",
            "transfer",
            "derive",
            "observe",
            "removal or modify"
        ]
    );
    let map = map_of("validation/global_start/fixtures/full_tmdd.model.json");
    let levels = cell_levels(&figure(&map, None).unwrap());
    assert!(levels.keys().any(|id| id.starts_with("modify:")));
    assert!(levels
        .iter()
        .filter(|(id, _)| id.starts_with("modify:"))
        .all(|(_, level)| level == "modify"));
    // A generic_ode map with declared reactions (#329) pairs the families' slots: a transfer
    // where a closed-form map puts it, beside the state dependencies, and a removal with modify.
    let map = map_of("fixtures/reactions/ligand_receptor_signal.model.json");
    let fig = figure(&map, None).unwrap();
    let levels = cell_levels(&fig);
    let level_of = |prefix: &str| {
        let found: Vec<&String> = levels
            .iter()
            .filter(|(id, _)| id.starts_with(prefix))
            .map(|(_, level)| level)
            .collect();
        assert!(!found.is_empty(), "{prefix}");
        found
    };
    assert!(level_of("transfer:")
        .iter()
        .all(|l| *l == "transfer or state_dependency"));
    assert!(level_of("removal:")
        .iter()
        .all(|l| *l == "removal or modify"));
    let reaction_slots = mantra_plot::model_map::map_colour_slots(&map);
    for kind in RelationKind::ALL {
        let slot = |slots: &[(Vec<RelationKind>, String)]| {
            slots.iter().position(|(kinds, _)| kinds.contains(&kind))
        };
        let here = slot(&reaction_slots).unwrap_or_else(|| panic!("{} has no colour", kind.name()));
        for family in [&closed, &generic] {
            if let Some(there) = slot(family) {
                assert_eq!(here, there, "{}", kind.name());
            }
        }
    }
    // A generic_ode map with no reaction keeps its family's slots.
    let map = map_of("validation/model_events/fixtures/platelet.model.json");
    assert_eq!(mantra_plot::model_map::map_colour_slots(&map), generic);
    // A dose modifier's equation is its note.
    let map = map_of("validation/model_composition/fixtures/pk_oral_lagged.model.json");
    let fig = figure(&map, None).unwrap();
    let lag = map
        .nodes
        .iter()
        .position(|n| n.id == "dose_modifier:lag")
        .unwrap();
    assert!(fig.notes.contains(&format!(
        "{} [M] dose_modifier:lag: lag = ALAG_i = ALAG * exp(ETA_ALAG)",
        lag + 1
    )));
}

#[test]
fn a_v1alpha1_map_is_drawn_as_the_model_s_v1alpha2_map() {
    let root = format!(
        "{}/../../validation/model_map/fixtures/v1alpha1",
        env!("CARGO_MANIFEST_DIR")
    );
    let old = std::fs::read(format!("{root}/platelet.map.json")).unwrap();
    let migrated = read(&old).unwrap();
    let map = map_of("validation/model_events/fixtures/platelet.model.json");
    assert_eq!(migrated, map);
    let bands = tiles(&map, 7);
    for t in 0..bands.len() {
        assert_eq!(
            figure(&migrated, Some((t, &bands))).unwrap(),
            figure(&map, Some((t, &bands))).unwrap()
        );
    }
}
