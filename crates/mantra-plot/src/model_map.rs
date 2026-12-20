//! A model map as a figure (issue #334, `docs/model-map.md`): the structural matrix drawn with the
//! specification's own geometries on two discrete scales, and its ledger as the figure's notes,
//! so the SVG and PNG renderer draws it as it draws every other figure. Read from the one
//! `ModelMap`; nothing is laid out that the map does not hold, and a cell's text is its relations'
//! display ids exactly as the text renderings print them.
//!
//! Rows are sources and columns targets, both in the map's order. A cell is a square of the two
//! bands: the empty ones outlined, the diagonal shaded and lettered by role, and a cell holding
//! relations filled by their kind's fixed colour slot ([`colour_slots`]). A matrix wider than one
//! figure is drawn as tiles of whole
//! columns in the map's order, each naming its neighbours; a tile leaves out the rows with nothing
//! in its columns and says how many.

use std::collections::BTreeMap;
use std::ops::Range;

use mantra_authoring::model_map::{ModelMap, RelationKind, SCHEMA_VERSION};

use crate::{
    builder, ColorScale, Column, ColumnRole, DataTable, Figure, Geom, Layer, Mapping, Scale,
    SeriesRole, StatRecord,
};

/// The figure's analysis name.
pub const ANALYSIS: &str = "model_map";

/// Column bands of `per_tile` whole columns each, in the map's order.
pub fn tiles(map: &ModelMap, per_tile: usize) -> Vec<Range<usize>> {
    let n = map.nodes.len();
    let per_tile = per_tile.max(1);
    (0..n.div_ceil(per_tile))
        .map(|t| t * per_tile..((t + 1) * per_tile).min(n))
        .collect()
}

/// The text a cell shows: its relations' display ids, or the diagonal's role letter.
fn cell_text(
    map: &ModelMap,
    cells: &BTreeMap<(usize, usize), Vec<String>>,
    r: usize,
    c: usize,
) -> String {
    if r == c {
        format!("[{}]", map.nodes[r].role.letter())
    } else {
        cells
            .get(&(r, c))
            .map(|ids| ids.join(","))
            .unwrap_or_default()
    }
}

/// The fill levels of a component family's map: every kind the family can have, present or not,
/// in fixed slots that give a kind one colour in every map and every tile, each slot with the
/// legend level that names its kinds. The palette has five colours after the ink, so two pairs of
/// kinds share a slot. A `generic_ode` has state dependencies and, unless it declares reactions
/// ([`map_colour_slots`]), never a transfer or a removal, a closed-form kernel the reverse: a
/// transfer and a state dependency share the second slot. A `modify` relation takes the fifth in every family; in a closed-form
/// map it shares it with `removal`, which a reader tells apart by place and letter (a `modify` cell
/// is in a dose modifier's row, `[M]` on its diagonal, a removal in the sink's column), and the
/// legend names both.
pub fn colour_slots(component_kind: &str) -> Vec<(Vec<RelationKind>, String)> {
    let one = |kind: RelationKind| (vec![kind], kind.name().to_string());
    if component_kind == "generic_ode" {
        vec![
            one(RelationKind::Input),
            one(RelationKind::StateDependency),
            one(RelationKind::Derive),
            one(RelationKind::Observe),
            one(RelationKind::Modify),
        ]
    } else {
        vec![
            one(RelationKind::Input),
            one(RelationKind::Transfer),
            one(RelationKind::Derive),
            one(RelationKind::Observe),
            (
                vec![RelationKind::Removal, RelationKind::Modify],
                format!(
                    "{} or {}",
                    RelationKind::Removal.name(),
                    RelationKind::Modify.name()
                ),
            ),
        ]
    }
}

/// The fill levels of one map. A `generic_ode` map with declared reactions (issue #329) has
/// transfers and removals as well as state dependencies, so its slots pair the families' slots:
/// `transfer or state_dependency` second, where each family puts its own, and `removal or modify`
/// fifth, as in a closed-form map. A kind keeps its slot in every map; the cell's text (its
/// relations' display ids) tells the pair apart. Every other map's slots are its family's.
pub fn map_colour_slots(map: &ModelMap) -> Vec<(Vec<RelationKind>, String)> {
    let reactions = map.component_kind == "generic_ode"
        && map
            .relations
            .iter()
            .any(|r| matches!(r.kind, RelationKind::Transfer | RelationKind::Removal));
    if !reactions {
        return colour_slots(&map.component_kind);
    }
    let one = |kind: RelationKind| (vec![kind], kind.name().to_string());
    let pair =
        |a: RelationKind, b: RelationKind| (vec![a, b], format!("{} or {}", a.name(), b.name()));
    vec![
        one(RelationKind::Input),
        pair(RelationKind::Transfer, RelationKind::StateDependency),
        one(RelationKind::Derive),
        one(RelationKind::Observe),
        pair(RelationKind::Removal, RelationKind::Modify),
    ]
}

/// The four corners of a cell as offsets in band widths.
const CORNERS: [(f64, f64); 4] = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)];

#[derive(Default)]
struct Squares {
    rows: Vec<u32>,
    columns: Vec<u32>,
    dx: Vec<f64>,
    dy: Vec<f64>,
    cell: Vec<Option<String>>,
    kind: Vec<Option<u32>>,
}

impl Squares {
    fn push(&mut self, row: u32, column: u32, kind: Option<u32>) {
        for (dx, dy) in CORNERS {
            self.rows.push(row);
            self.columns.push(column);
            self.dx.push(dx);
            self.dy.push(dy);
            self.cell.push(Some(format!("{row},{column}")));
            self.kind.push(kind);
        }
    }

    fn table(
        self,
        id: &str,
        row_levels: &[String],
        column_levels: &[String],
        kind_levels: &[String],
    ) -> DataTable {
        let mut table = DataTable::new(id)
            .with(Column::category(
                "row",
                row_levels.to_vec(),
                self.rows.into_iter().map(Some).collect(),
            ))
            .with(Column::category(
                "column",
                column_levels.to_vec(),
                self.columns.into_iter().map(Some).collect(),
            ))
            .with(Column::finite("dx", self.dx))
            .with(Column::finite("dy", self.dy))
            .with(Column::text("cell", ColumnRole::Label, self.cell));
        if !kind_levels.is_empty() {
            table = table.with(Column::category("kind", kind_levels.to_vec(), self.kind));
        }
        table
    }
}

fn square_mapping(fill: bool) -> Mapping {
    Mapping {
        x: Some("column".into()),
        y: Some("row".into()),
        x_offset: Some("dx".into()),
        y_offset: Some("dy".into()),
        group: Some("cell".into()),
        fill: fill.then(|| "kind".into()),
        ..Mapping::default()
    }
}

/// The map's matrix and ledger as a figure; with `columns`, one tile of it (whole columns in the
/// map's order) whose title and notes name its neighbours among `tiles`.
pub fn figure(map: &ModelMap, columns: Option<(usize, &[Range<usize>])>) -> Result<Figure, String> {
    let n = map.nodes.len();
    let (band, tile_note) = match columns {
        None => (0..n, None),
        Some((index, bands)) => {
            let band = bands.get(index).cloned().ok_or_else(|| {
                format!("tile {} is not one of the {} tiles", index + 1, bands.len())
            })?;
            let span = |b: &Range<usize>| format!("columns {}-{}", b.start + 1, b.end);
            let mut neighbours = Vec::new();
            if index > 0 {
                neighbours.push(format!(
                    "previous: tile {}, {}",
                    index,
                    span(&bands[index - 1])
                ));
            }
            if index + 1 < bands.len() {
                neighbours.push(format!(
                    "next: tile {}, {}",
                    index + 2,
                    span(&bands[index + 1])
                ));
            }
            let note = format!(
                "tile {} of {}: {} ({})",
                index + 1,
                bands.len(),
                span(&band),
                neighbours.join("; ")
            );
            (band, Some(note))
        }
    };
    let cells = map.cells();
    let keep: Vec<usize> = (0..n)
        .filter(|&r| {
            band.clone()
                .any(|c| !cell_text(map, &cells, r, c).is_empty())
        })
        .collect();
    let label = |i: usize| format!("{} {}", i + 1, map.nodes[i].label);
    let row_levels: Vec<String> = keep.iter().map(|&r| label(r)).collect();
    let column_levels: Vec<String> = band.clone().map(label).collect();
    let slots = map_colour_slots(map);
    if let Some(relation) = map
        .relations
        .iter()
        .find(|r| !slots.iter().any(|(kinds, _)| kinds.contains(&r.kind)))
    {
        return Err(format!(
            "a {} relation in a {} map has no colour of its own: {}",
            relation.kind.name(),
            map.component_kind,
            relation.id
        ));
    }
    let kind_levels: Vec<String> = slots.iter().map(|(_, level)| level.clone()).collect();
    let kind_of = |r: usize, c: usize| -> Option<u32> {
        map.relations
            .iter()
            .find(|rel| {
                map.index_of(&rel.source) == Some(r) && map.index_of(&rel.target) == Some(c)
            })
            .and_then(|rel| {
                slots
                    .iter()
                    .position(|(kinds, _)| kinds.contains(&rel.kind))
            })
            .map(|i| i as u32)
    };

    let mut title = format!("Model map: {}", map.scientific_model);
    if columns.is_some() {
        let _ = std::fmt::Write::write_fmt(
            &mut title,
            format_args!(", columns {}-{}", band.start + 1, band.end),
        );
    }
    let mut figure = Figure::new(
        title,
        Scale::Discrete {
            label: "target (column)".into(),
            levels: column_levels.clone(),
        },
        Scale::Discrete {
            label: "source (row)".into(),
            levels: row_levels.clone(),
        },
    );
    builder::stamp(&mut figure, ANALYSIS);
    figure.provenance.model_id = Some(map.scientific_model.clone());
    figure.provenance.model_semantic_hash = map.semantic_hash.clone();

    let (mut grid, mut diagonal, mut relations) =
        (Squares::default(), Squares::default(), Squares::default());
    let (mut label_rows, mut label_columns, mut label_text, mut label_kind, mut label_ids) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (ri, &r) in keep.iter().enumerate() {
        for (ci, c) in band.clone().enumerate() {
            let (ri, ci) = (ri as u32, ci as u32);
            grid.push(ri, ci, None);
            let text = cell_text(map, &cells, r, c);
            if text.is_empty() {
                continue;
            }
            let kind = if r == c {
                diagonal.push(ri, ci, None);
                None
            } else {
                let kind = kind_of(r, c);
                relations.push(ri, ci, kind);
                kind
            };
            label_rows.push(Some(ri));
            label_columns.push(Some(ci));
            label_text.push(Some(text));
            label_kind.push(kind);
            label_ids.push(Some(if r == c {
                map.nodes[r].id.clone()
            } else {
                map.relations
                    .iter()
                    .filter(|rel| {
                        map.index_of(&rel.source) == Some(r) && map.index_of(&rel.target) == Some(c)
                    })
                    .map(|rel| rel.id.clone())
                    .collect::<Vec<_>>()
                    .join(",")
            }));
        }
    }
    figure
        .tables
        .push(grid.table("grid", &row_levels, &column_levels, &[]));
    figure
        .tables
        .push(diagonal.table("nodes", &row_levels, &column_levels, &[]));
    figure
        .tables
        .push(relations.table("relations", &row_levels, &column_levels, &kind_levels));
    figure.tables.push(
        DataTable::new("labels")
            .with(Column::category("row", row_levels.clone(), label_rows))
            .with(Column::category(
                "column",
                column_levels.clone(),
                label_columns,
            ))
            .with(Column::text("label", ColumnRole::Label, label_text))
            .with(Column::category("kind", kind_levels.clone(), label_kind))
            .with(Column::text("id", ColumnRole::Label, label_ids)),
    );

    let stat = StatRecord {
        transform: "model_map".into(),
        algorithm: Some(
            "the cells of the model map's matrix, row source -> column target, in the map's order"
                .into(),
        ),
        parameters: BTreeMap::from([
            ("map_schema".to_string(), serde_json::json!(SCHEMA_VERSION)),
            ("profile".to_string(), serde_json::json!(map.profile)),
            ("direction".to_string(), serde_json::json!(map.direction)),
            ("component".to_string(), serde_json::json!(map.component)),
            (
                "component_kind".to_string(),
                serde_json::json!(map.component_kind),
            ),
        ]),
        source_table: None,
    };
    let mut outline = Layer::new("l0", "cell", SeriesRole::Reference, Geom::Polygon);
    outline.table = Some("grid".into());
    outline.mapping = square_mapping(false);
    outline.occlude = true;
    outline.in_legend = false;
    outline.stat = stat.clone();
    let mut nodes = Layer::new("l1", "node", SeriesRole::Reference, Geom::Polygon);
    nodes.table = Some("nodes".into());
    nodes.mapping = square_mapping(false);
    nodes.opacity = Some(0.25);
    nodes.outline_opacity = Some(0.0);
    nodes.in_legend = false;
    nodes.stat = stat.clone();
    let mut filled = Layer::new("l2", "relation", SeriesRole::Other, Geom::Polygon);
    filled.table = Some("relations".into());
    filled.mapping = square_mapping(true);
    filled.opacity = Some(0.55);
    filled.outline_opacity = Some(0.0);
    filled.in_legend = false;
    filled.stat = stat.clone();
    let mut text = Layer::new("l3", "display id", SeriesRole::Other, Geom::Text);
    text.table = Some("labels".into());
    text.mapping = Mapping {
        x: Some("column".into()),
        y: Some("row".into()),
        label: Some("label".into()),
        fill: Some("kind".into()),
        ..Mapping::default()
    };
    text.in_legend = false;
    text.stat = stat;
    figure.layers.extend([outline, nodes, filled, text]);
    if !kind_levels.is_empty() {
        figure.fill = Some(ColorScale::Discrete {
            label: "relation kind".into(),
            levels: kind_levels,
        });
    }

    figure.notes.push(
        "row -> column: the row's node is the source, the column's node the target; a cell holds \
the display ids of its relations, the diagonal its node's role letter"
            .into(),
    );
    if let Some(note) = tile_note {
        figure.notes.push(note);
        let left_out = n - keep.len();
        if left_out > 0 {
            figure.notes.push(format!(
                "{left_out} rows have nothing in these columns and are left out"
            ));
        }
    }
    let shown = |i: usize| keep.contains(&i) || band.contains(&i);
    for (i, node) in map.nodes.iter().enumerate().filter(|(i, _)| shown(*i)) {
        let mut line = format!("{} [{}] {}", i + 1, node.role.letter(), node.id);
        if let Some(unit) = &node.unit {
            line.push_str(&format!(" [{unit}]"));
        }
        let extra: Vec<String> = node
            .equation
            .iter()
            .chain(&node.details)
            .cloned()
            .chain(
                node.annotations
                    .iter()
                    .map(|a| format!("{}: {}", a.code, a.text)),
            )
            .collect();
        if !extra.is_empty() {
            line.push_str(&format!(": {}", extra.join("; ")));
        }
        figure.notes.push(line);
    }
    for relation in &map.relations {
        let (Some(r), Some(c)) = (
            map.index_of(&relation.source),
            map.index_of(&relation.target),
        ) else {
            continue;
        };
        if !band.contains(&c) {
            continue;
        }
        let mut line = format!(
            "{} {}: {} {} -> {} {}",
            relation.display_id,
            relation.kind.name(),
            r + 1,
            map.nodes[r].label,
            c + 1,
            map.nodes[c].label
        );
        let extra: Vec<String> = relation
            .equation
            .iter()
            .cloned()
            .chain(
                relation
                    .annotations
                    .iter()
                    .map(|a| format!("{}: {}", a.code, a.text)),
            )
            .collect();
        if !extra.is_empty() {
            line.push_str(&format!(": {}", extra.join("; ")));
        }
        figure.notes.push(line);
    }
    for omission in &map.omissions {
        figure
            .notes
            .push(format!("not drawn: {}: {}", omission.code, omission.reason));
    }
    Ok(figure)
}
