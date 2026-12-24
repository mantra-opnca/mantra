//! The distribution catalog (issue #87, slice 2): histograms, densities, empirical CDFs, normal
//! QQ, box, violin and ridgeline plots, strips with jitter or a beeswarm, tiles, stacked bars,
//! tornado and paired-difference plots. Every one is composed from the general geometries
//! (rectangles, polygons, lines, points) and the transforms of [`crate::stat`], each statistic
//! recorded on its layer and every position adjustment on its layer's `position`. None adds a
//! field to the specification.

use crate::stat::{self, BoxRequest, DensityRequest, HistogramRequest, StatError};
use crate::GroupLayout;
use crate::{
    builder, ColorScale, Column, ColumnRole, DataTable, EmptyPanels, Facet, FacetScales,
    FacetVariable, Figure, Geom, Layer, Mapping, PaletteKind, PositionRecord, ReferenceLine, Scale,
    SeriesRole, StatRecord, StepDirection,
};
use serde_json::json;
use std::collections::BTreeMap;

/// A named sample: one box, violin, ridge, strip or histogram panel.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub name: String,
    pub values: Vec<f64>,
}

impl Group {
    pub fn new(name: impl Into<String>, values: Vec<f64>) -> Self {
        Self {
            name: name.into(),
            values,
        }
    }
}

fn names(groups: &[Group]) -> Vec<String> {
    groups.iter().map(|g| g.name.clone()).collect()
}

pub(crate) fn texts(values: impl IntoIterator<Item = String>) -> Vec<Option<String>> {
    values.into_iter().map(Some).collect()
}

pub(crate) fn layer(
    id: &str,
    name: &str,
    role: SeriesRole,
    geom: Geom,
    table: &str,
    mapping: Mapping,
) -> Layer {
    let mut l = Layer::new(id, name, role, geom);
    l.table = Some(table.to_string());
    l.mapping = mapping;
    l
}

fn with_stat(mut stat: StatRecord, table: &str) -> StatRecord {
    stat.source_table = Some(table.to_string());
    stat
}

/// The groups' sample sizes and non-finite counts, as notes.
fn count_notes(figure: &mut Figure, groups: &[Group]) {
    for g in groups {
        let dropped = g.values.iter().filter(|v| !v.is_finite()).count();
        if dropped > 0 {
            figure.notes.push(format!(
                "{}: {dropped} non-finite values are not drawn",
                g.name
            ));
        }
    }
}

/// The raw values as a table: `group`, `value`, `row` (the value's index in its group).
fn values_table(id: &str, groups: &[Group]) -> DataTable {
    let mut group = Vec::new();
    let mut value = Vec::new();
    let mut index = Vec::new();
    for g in groups {
        for (i, v) in g.values.iter().enumerate() {
            group.push(g.name.clone());
            value.push(*v);
            index.push(i as f64);
        }
    }
    let levels = names(groups);
    DataTable::new(id)
        .with(Column::category(
            "group",
            levels.clone(),
            group
                .iter()
                .map(|g| levels.iter().position(|l| l == g).map(|i| i as u32))
                .collect(),
        ))
        .with(Column::finite("value", value))
        .with(Column::finite("row", index).with_role(ColumnRole::SourceRow))
}

/// Several groups in a panel each, or overlaid in their own colours.
fn split_groups(
    figure: &mut Figure,
    groups: &[Group],
    layout: GroupLayout,
) -> Result<(), StatError> {
    crate::split_by(
        figure,
        "group",
        "group",
        names(groups),
        layout,
        FacetScales::Fixed,
    )
    .map_err(StatError)
}

fn group_column(name: &str, rows: usize, groups: &[Group]) -> Column {
    let levels = names(groups);
    let code = levels.iter().position(|l| l == name).map(|i| i as u32);
    Column::category("group", levels, vec![code; rows])
}

/// A histogram per group: a panel each where there are several, or overlaid in their own
/// colours.
pub fn histogram(
    title: &str,
    value: Scale,
    groups: &[Group],
    request: &HistogramRequest,
    layout: GroupLayout,
) -> Result<Figure, StatError> {
    let mut figure = Figure::new(
        title,
        value,
        Scale::continuous(request.normalization.name()),
    );
    builder::stamp(&mut figure, "histogram");
    for (i, g) in groups.iter().enumerate() {
        let h = stat::histogram(&g.values, request)?;
        let id = format!("hist{i}");
        let table = h
            .table(&id)
            .with(group_column(&g.name, h.counts.len(), groups));
        figure.tables.push(table);
        let mut l = layer(
            &format!("l{i}"),
            "histogram",
            SeriesRole::Distribution,
            Geom::Rect,
            &id,
            Mapping {
                xmin: Some("xmin".into()),
                xmax: Some("xmax".into()),
                ymin: Some("ymin".into()),
                ymax: Some("ymax".into()),
                ..Mapping::default()
            },
        );
        l.stat = h.stat(request);
        figure.layers.push(l);
        if h.outside > 0 {
            figure.notes.push(format!(
                "{}: {} values outside the declared edges",
                g.name, h.outside
            ));
        }
    }
    split_groups(&mut figure, groups, layout)?;
    count_notes(&mut figure, groups);
    Ok(figure)
}

/// A kernel density per group, as a filled area: a panel each, or overlaid in their own colours.
pub fn density(
    title: &str,
    value: Scale,
    groups: &[Group],
    request: &DensityRequest,
    layout: GroupLayout,
) -> Result<Figure, StatError> {
    let mut figure = Figure::new(
        title,
        value,
        Scale::continuous(request.normalization.name()),
    );
    builder::stamp(&mut figure, "density");
    for (i, g) in groups.iter().enumerate() {
        let d = stat::density(&g.values, request)?;
        let id = format!("density{i}");
        figure
            .tables
            .push(d.table(&id).with(group_column(&g.name, d.x.len(), groups)));
        let mut l = layer(
            &format!("l{i}"),
            "density",
            SeriesRole::Distribution,
            Geom::Area { baseline: 0.0 },
            &id,
            Mapping::xy("x", "y"),
        );
        l.stat = d.stat(request);
        figure.layers.push(l);
    }
    split_groups(&mut figure, groups, layout)?;
    count_notes(&mut figure, groups);
    Ok(figure)
}

/// The empirical CDF of each group, as steps, groups in panels or overlaid in their own colours.
pub fn ecdf(
    title: &str,
    value: Scale,
    groups: &[Group],
    layout: GroupLayout,
) -> Result<Figure, StatError> {
    let mut figure = Figure::new(title, value, Scale::continuous("cumulative proportion"));
    builder::stamp(&mut figure, "ecdf");
    for (i, g) in groups.iter().enumerate() {
        let (mut table, stat) = stat::ecdf(&g.values)?;
        table.id = format!("ecdf{i}");
        let rows = table.rows();
        let id = table.id.clone();
        figure
            .tables
            .push(table.with(group_column(&g.name, rows, groups)));
        let mut l = layer(
            &format!("l{i}"),
            "empirical CDF",
            SeriesRole::Distribution,
            Geom::Step {
                direction: StepDirection::Hv,
            },
            &id,
            Mapping::xy("x", "y"),
        );
        l.stat = stat;
        figure.layers.push(l);
    }
    split_groups(&mut figure, groups, layout)?;
    count_notes(&mut figure, groups);
    Ok(figure)
}

/// The sample against standard-normal quantiles, with the line through its quartiles.
pub fn normal_qq(title: &str, value_label: &str, values: &[f64]) -> Result<Figure, StatError> {
    let (mut table, stat) = stat::normal_qq(values)?;
    table.id = "qq".into();
    let mut figure = Figure::new(
        title,
        Scale::continuous("standard normal quantile"),
        Scale::continuous(value_label),
    );
    builder::stamp(&mut figure, "normal_qq");
    let mut points = layer(
        "l0",
        "sample",
        SeriesRole::Observed,
        Geom::Point,
        "qq",
        Mapping::xy("theoretical", "sample"),
    );
    points.stat = stat;
    figure.tables.push(table);
    figure.layers.push(points);
    // The reference line through the first and third quartiles (R's `qqline`, type-7 quartiles).
    let (sample_q1, _) =
        mantra_types::quantile::quantile(values, 0.25, mantra_types::quantile::QuantileType::Type7);
    let (sample_q3, _) =
        mantra_types::quantile::quantile(values, 0.75, mantra_types::quantile::QuantileType::Type7);
    if let (Some(a), Some(b)) = (sample_q1, sample_q3) {
        let z = mantra_engine::diagnostics::standard_normal_quantile(0.75);
        let slope = (b - a) / (2.0 * z);
        let intercept = 0.5 * (a + b);
        let id = figure.push_reference("quartile line", ReferenceLine::Line { intercept, slope });
        if let Some(l) = figure.layers.iter_mut().find(|l| l.id == id) {
            let mut p = BTreeMap::new();
            p.insert("quantile_type".into(), json!(7));
            p.insert("slope".into(), json!(slope));
            p.insert("intercept".into(), json!(intercept));
            l.stat = StatRecord {
                transform: "qq_line".into(),
                algorithm: Some(
                    "the line through the sample's and the normal's first and third quartiles"
                        .into(),
                ),
                parameters: p,
                source_table: Some("qq".into()),
            };
        }
    }
    let dropped = values.iter().filter(|v| !v.is_finite()).count();
    if dropped > 0 {
        figure
            .notes
            .push(format!("{dropped} non-finite values are not drawn"));
    }
    Ok(figure)
}

/// Box plots, one per group on a discrete x scale: the box (Q1 to Q3) a polygon, the median and
/// whiskers lines, the values beyond the whiskers points.
pub fn boxes(
    title: &str,
    value: Scale,
    groups: &[Group],
    request: &BoxRequest,
) -> Result<Figure, StatError> {
    let mut figure = Figure::new(
        title,
        Scale::Discrete {
            label: "group".into(),
            levels: names(groups),
        },
        value,
    );
    builder::stamp(&mut figure, "box");
    let (mut bx, mut by, mut bo, mut bg) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut lx, mut ly, mut lo, mut lg) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut ox, mut oy) = (Vec::new(), Vec::new());
    let half = 0.3;
    for g in groups {
        let b = stat::box_stats(&g.values, request)?;
        let key = |part: &str| format!("{} {part}", g.name);
        for (dx, y) in [(-half, b.q1), (half, b.q1), (half, b.q3), (-half, b.q3)] {
            bx.push(g.name.clone());
            by.push(y);
            bo.push(dx);
            bg.push(key("box"));
        }
        for (part, points) in [
            ("median", [(-half, b.median), (half, b.median)]),
            ("lower whisker", [(0.0, b.lower_whisker), (0.0, b.q1)]),
            ("upper whisker", [(0.0, b.q3), (0.0, b.upper_whisker)]),
        ] {
            for (dx, y) in points {
                lx.push(g.name.clone());
                ly.push(y);
                lo.push(dx);
                lg.push(key(part));
            }
        }
        for v in b.outliers {
            ox.push(g.name.clone());
            oy.push(v);
        }
        figure.notes.push(format!("{}: n = {}", g.name, b.n));
    }
    let levels = names(groups);
    let cat = |values: &[String]| {
        Column::category(
            "group",
            levels.clone(),
            values
                .iter()
                .map(|v| levels.iter().position(|l| l == v).map(|i| i as u32))
                .collect(),
        )
    };
    figure.tables.push(
        DataTable::new("boxes")
            .with(cat(&bx))
            .with(Column::finite("value", by))
            .with(Column::finite("offset", bo))
            .with(Column::text("part", ColumnRole::Value, texts(bg))),
    );
    figure.tables.push(
        DataTable::new("lines")
            .with(cat(&lx))
            .with(Column::finite("value", ly))
            .with(Column::finite("offset", lo))
            .with(Column::text("part", ColumnRole::Value, texts(lg))),
    );
    figure.tables.push(
        DataTable::new("outliers")
            .with(cat(&ox))
            .with(Column::finite("value", oy)),
    );
    let mapping = |group: bool| Mapping {
        x: Some("group".into()),
        y: Some("value".into()),
        x_offset: Some("offset".into()),
        group: group.then(|| "part".into()),
        ..Mapping::default()
    };
    let mut body = layer(
        "l0",
        "box (quartiles)",
        SeriesRole::Distribution,
        Geom::Polygon,
        "boxes",
        mapping(true),
    );
    body.stat = with_stat(request.stat(), "boxes");
    // The box's own name and role: its median and whiskers are drawn in its style.
    let mut lines = layer(
        "l1",
        "box (quartiles)",
        SeriesRole::Distribution,
        Geom::Line,
        "lines",
        mapping(true),
    );
    lines.stat = with_stat(request.stat(), "lines");
    lines.in_legend = false;
    let mut outliers = layer(
        "l2",
        "beyond the whiskers",
        SeriesRole::Observed,
        Geom::Point,
        "outliers",
        Mapping::xy("group", "value"),
    );
    outliers.stat = with_stat(request.stat(), "outliers");
    figure.layers.extend([body, lines, outliers]);
    count_notes(&mut figure, groups);
    Ok(figure)
}

/// The density of each group mirrored about its level on a discrete x scale (a violin): a
/// polygon whose half-width at a value is the density there over the largest density of any
/// group, times 0.4 of a band.
pub fn violins(
    title: &str,
    value: Scale,
    groups: &[Group],
    request: &DensityRequest,
) -> Result<Figure, StatError> {
    let mut figure = Figure::new(
        title,
        Scale::Discrete {
            label: "group".into(),
            levels: names(groups),
        },
        value,
    );
    builder::stamp(&mut figure, "violin");
    let densities: Vec<stat::Density> = groups
        .iter()
        .map(|g| stat::density(&g.values, request))
        .collect::<Result<_, _>>()?;
    let peak = densities
        .iter()
        .flat_map(|d| d.y.iter().copied())
        .fold(0.0, f64::max);
    let (mut gx, mut vy, mut off, mut part) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (g, d) in groups.iter().zip(&densities) {
        let scaled = |y: f64| 0.4 * y / peak;
        for (x, y) in d.x.iter().zip(&d.y) {
            gx.push(g.name.clone());
            vy.push(*x);
            off.push(scaled(*y));
            part.push(g.name.clone());
        }
        for (x, y) in d.x.iter().zip(&d.y).rev() {
            gx.push(g.name.clone());
            vy.push(*x);
            off.push(-scaled(*y));
            part.push(g.name.clone());
        }
    }
    let levels = names(groups);
    figure.tables.push(
        DataTable::new("violins")
            .with(Column::category(
                "group",
                levels.clone(),
                gx.iter()
                    .map(|v| levels.iter().position(|l| l == v).map(|i| i as u32))
                    .collect(),
            ))
            .with(Column::finite("value", vy))
            .with(Column::finite("half_width", off))
            .with(Column::text("outline", ColumnRole::Value, texts(part))),
    );
    let mut l = layer(
        "l0",
        "density (violin)",
        SeriesRole::Distribution,
        Geom::Polygon,
        "violins",
        Mapping {
            x: Some("group".into()),
            y: Some("value".into()),
            x_offset: Some("half_width".into()),
            group: Some("outline".into()),
            ..Mapping::default()
        },
    );
    let mut stat = densities[0].stat(request);
    stat.parameters.insert(
        "width_scale".into(),
        json!("0.4 band at the largest density of any group"),
    );
    stat.parameters.insert(
        "bandwidths".into(),
        json!(densities.iter().map(|d| d.bandwidth).collect::<Vec<_>>()),
    );
    l.stat = stat;
    figure.layers.push(l);
    count_notes(&mut figure, groups);
    Ok(figure)
}

/// A density per group on its own row of a discrete y scale (a ridgeline): each ridge rises
/// from its level by its density over the largest of any group, times 0.9 of a band.
pub fn ridgeline(
    title: &str,
    value: Scale,
    groups: &[Group],
    request: &DensityRequest,
) -> Result<Figure, StatError> {
    let mut figure = Figure::new(
        title,
        value,
        Scale::Discrete {
            label: "group".into(),
            levels: names(groups),
        },
    );
    builder::stamp(&mut figure, "ridgeline");
    let densities: Vec<stat::Density> = groups
        .iter()
        .map(|g| stat::density(&g.values, request))
        .collect::<Result<_, _>>()?;
    let peak = densities
        .iter()
        .flat_map(|d| d.y.iter().copied())
        .fold(0.0, f64::max);
    let (mut gy, mut vx, mut off, mut part) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (g, d) in groups.iter().zip(&densities) {
        for (x, y) in d.x.iter().zip(&d.y) {
            gy.push(g.name.clone());
            vx.push(*x);
            off.push(0.9 * y / peak);
            part.push(g.name.clone());
        }
        // Close the ridge along its baseline.
        for x in [d.x[d.x.len() - 1], d.x[0]] {
            gy.push(g.name.clone());
            vx.push(x);
            off.push(0.0);
            part.push(g.name.clone());
        }
    }
    let levels = names(groups);
    figure.tables.push(
        DataTable::new("ridges")
            .with(Column::category(
                "group",
                levels.clone(),
                gy.iter()
                    .map(|v| levels.iter().position(|l| l == v).map(|i| i as u32))
                    .collect(),
            ))
            .with(Column::finite("value", vx))
            .with(Column::finite("height", off))
            .with(Column::text("outline", ColumnRole::Value, texts(part))),
    );
    let mut l = layer(
        "l0",
        "density (ridge)",
        SeriesRole::Distribution,
        Geom::Polygon,
        "ridges",
        Mapping {
            x: Some("value".into()),
            y: Some("group".into()),
            y_offset: Some("height".into()),
            group: Some("outline".into()),
            ..Mapping::default()
        },
    );
    l.stat = densities[0].stat(request);
    figure.layers.push(l);
    count_notes(&mut figure, groups);
    Ok(figure)
}

/// How a strip spreads its points across the band.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Spread {
    /// No spread: every point on its level.
    None,
    /// Uniform offsets on `[-width, width]` from a stream keyed by `seed`.
    Jitter { width: f64, seed: u64 },
    /// A deterministic beeswarm: values within `bin` of each other are placed side by side,
    /// `step` of a band apart, alternating sides.
    Beeswarm { bin: f64, step: f64 },
}

/// Every value of every group as a point on its level (a strip), spread across the band.
pub fn strip(title: &str, value: Scale, groups: &[Group], spread: Spread) -> Figure {
    let mut figure = Figure::new(
        title,
        Scale::Discrete {
            label: "group".into(),
            levels: names(groups),
        },
        value,
    );
    builder::stamp(&mut figure, "strip");
    let mut table = values_table("values", groups);
    let rows = table.rows();
    let offsets: Vec<f64> = match spread {
        Spread::None => vec![0.0; rows],
        Spread::Jitter { width, seed } => stat::jitter(rows, width, seed),
        Spread::Beeswarm { bin, step } => {
            let mut out = vec![0.0; rows];
            let mut start = 0;
            for g in groups {
                let mut order: Vec<usize> = (0..g.values.len())
                    .filter(|&i| g.values[i].is_finite())
                    .collect();
                order.sort_by(|&a, &b| g.values[a].partial_cmp(&g.values[b]).expect("finite"));
                let mut anchor = f64::NEG_INFINITY;
                let mut k = 0usize;
                for i in order {
                    let v = g.values[i];
                    if v - anchor > bin {
                        anchor = v;
                        k = 0;
                    }
                    let side = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                    out[start + i] = side * step * k.div_ceil(2) as f64;
                    k += 1;
                }
                start += g.values.len();
            }
            out
        }
    };
    table.columns.push(Column::finite("offset", offsets));
    figure.tables.push(table);
    let mut l = layer(
        "l0",
        "values",
        SeriesRole::Observed,
        Geom::Point,
        "values",
        Mapping {
            x: Some("group".into()),
            y: Some("value".into()),
            x_offset: Some("offset".into()),
            ..Mapping::default()
        },
    );
    l.position = match spread {
        Spread::None => None,
        Spread::Jitter { width, seed } => Some(PositionRecord {
            kind: "jitter".into(),
            parameters: BTreeMap::from([
                ("width".to_string(), json!(width)),
                ("seed".to_string(), json!(seed)),
                ("stream".to_string(), json!("ChaCha8 seeded from the seed")),
            ]),
        }),
        Spread::Beeswarm { bin, step } => Some(PositionRecord {
            kind: "beeswarm".into(),
            parameters: BTreeMap::from([
                ("bin".to_string(), json!(bin)),
                ("step".to_string(), json!(step)),
                (
                    "order".to_string(),
                    json!("ascending value, alternating sides"),
                ),
            ]),
        }),
    };
    figure.layers.push(l);
    count_notes(&mut figure, groups);
    figure
}

/// A tile per (row, column) on two discrete scales, its colour its value on a continuous fill
/// scale, its value printed: a correlation or contingency matrix. A cell with no value is
/// drawn empty and labelled `—`.
pub fn tiles(
    title: &str,
    columns: Scale,
    rows: Scale,
    fill: ColorScale,
    cells: &[(String, String, Option<f64>)],
    digits: usize,
) -> Figure {
    let mut figure = Figure::new(title, columns.clone(), rows.clone());
    builder::stamp(&mut figure, "tiles");
    let (column_levels, row_levels) = match (&columns, &rows) {
        (Scale::Discrete { levels: c, .. }, Scale::Discrete { levels: r, .. }) => {
            (c.clone(), r.clone())
        }
        _ => panic!("tiles are drawn on two discrete scales"),
    };
    let (mut cx, mut cy, mut ox, mut oy, mut value, mut cell) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let (mut tx, mut tyv, mut label, mut label_value) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut empty = 0usize;
    for (c, r, v) in cells {
        for (dx, dy) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            cx.push(c.clone());
            cy.push(r.clone());
            ox.push(dx);
            oy.push(dy);
            value.push(*v);
            cell.push(format!("{c} / {r}"));
        }
        tx.push(c.clone());
        tyv.push(r.clone());
        label_value.push(*v);
        label.push(match v {
            Some(v) => format!("{v:.digits$}"),
            None => {
                empty += 1;
                "—".to_string()
            }
        });
    }
    let code = |levels: &[String], values: &[String]| -> Vec<Option<u32>> {
        values
            .iter()
            .map(|v| levels.iter().position(|l| l == v).map(|i| i as u32))
            .collect()
    };
    figure.tables.push(
        DataTable::new("cells")
            .with(Column::category(
                "column",
                column_levels.clone(),
                code(&column_levels, &cx),
            ))
            .with(Column::category(
                "row",
                row_levels.clone(),
                code(&row_levels, &cy),
            ))
            .with(Column::finite("dx", ox))
            .with(Column::finite("dy", oy))
            .with(Column::number("value", value))
            .with(Column::text("cell", ColumnRole::Value, texts(cell))),
    );
    figure.tables.push(
        DataTable::new("labels")
            .with(Column::category(
                "column",
                column_levels.clone(),
                code(&column_levels, &tx),
            ))
            .with(Column::category(
                "row",
                row_levels.clone(),
                code(&row_levels, &tyv),
            ))
            .with(Column::text("label", ColumnRole::Label, texts(label)))
            .with(Column::number("value", label_value)),
    );
    let mut body = layer(
        "l0",
        "cells",
        SeriesRole::Distribution,
        Geom::Polygon,
        "cells",
        Mapping {
            x: Some("column".into()),
            y: Some("row".into()),
            x_offset: Some("dx".into()),
            y_offset: Some("dy".into()),
            group: Some("cell".into()),
            fill: Some("value".into()),
            ..Mapping::default()
        },
    );
    body.in_legend = false;
    let mut text = layer(
        "l1",
        "values",
        SeriesRole::Other,
        Geom::Text,
        "labels",
        Mapping {
            x: Some("column".into()),
            y: Some("row".into()),
            label: Some("label".into()),
            fill: Some("value".into()),
            ..Mapping::default()
        },
    );
    text.in_legend = false;
    figure.layers.extend([body, text]);
    figure.fill = Some(fill);
    if empty > 0 {
        figure
            .notes
            .push(format!("{empty} cells have no value (—)"));
    }
    figure
}

/// Stacked bars on a discrete x scale: each category's share of each bar, the categories on a
/// discrete fill scale, stacked in the categories' order from the baseline.
pub fn stacked_bars(
    title: &str,
    bars: Scale,
    value_label: &str,
    categories: &[String],
    values: &[(String, Vec<f64>)],
) -> Figure {
    let mut figure = Figure::new(title, bars.clone(), Scale::continuous(value_label));
    builder::stamp(&mut figure, "stacked_bars");
    let levels = match &bars {
        Scale::Discrete { levels, .. } => levels.clone(),
        _ => panic!("stacked bars stand on a discrete scale"),
    };
    let (mut bx, mut by, mut bo, mut fill, mut part) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // A share below zero (or not a number) has no segment to stack; it is named, never drawn.
    let mut undrawn = Vec::new();
    for (bar, shares) in values {
        let mut bottom = 0.0;
        for (category, v) in categories.iter().zip(shares) {
            if !(v.is_finite() && *v >= 0.0) {
                undrawn.push(format!("{bar} / {category} ({v})"));
                continue;
            }
            let top = bottom + v;
            for (dx, y) in [(-0.4, bottom), (0.4, bottom), (0.4, top), (-0.4, top)] {
                bx.push(bar.clone());
                by.push(y);
                bo.push(dx);
                fill.push(category.clone());
                part.push(format!("{bar} / {category}"));
            }
            bottom = top;
        }
    }
    if !undrawn.is_empty() {
        figure.notes.push(format!(
            "shares that are negative or not a number are not stacked: {}",
            undrawn.join(", ")
        ));
    }
    figure.tables.push(
        DataTable::new("segments")
            .with(Column::category(
                "bar",
                levels.clone(),
                bx.iter()
                    .map(|v| levels.iter().position(|l| l == v).map(|i| i as u32))
                    .collect(),
            ))
            .with(Column::finite("value", by))
            .with(Column::finite("offset", bo))
            .with(Column::category(
                "category",
                categories.to_vec(),
                fill.iter()
                    .map(|v| categories.iter().position(|l| l == v).map(|i| i as u32))
                    .collect(),
            ))
            .with(Column::text("segment", ColumnRole::Value, texts(part))),
    );
    let mut l = layer(
        "l0",
        "segments",
        SeriesRole::Distribution,
        Geom::Polygon,
        "segments",
        Mapping {
            x: Some("bar".into()),
            y: Some("value".into()),
            x_offset: Some("offset".into()),
            group: Some("segment".into()),
            fill: Some("category".into()),
            ..Mapping::default()
        },
    );
    l.in_legend = false;
    l.position = Some(PositionRecord {
        kind: "stack".into(),
        parameters: BTreeMap::from([("order".to_string(), json!(categories))]),
    });
    figure.layers.push(l);
    figure.fill = Some(ColorScale::Discrete {
        label: "category".into(),
        levels: categories.to_vec(),
    });
    figure
}

/// A tornado: per item, the bar from `low` to `high` around a reference, items sorted by the
/// bar's length, the definition of a bar on the figure. Only a declared one-at-a-time
/// sensitivity or ranked contrast is a tornado: `definition` says which.
pub fn tornado(
    title: &str,
    value_label: &str,
    reference: f64,
    definition: &str,
    items: &[(String, f64, f64)],
) -> Figure {
    let mut sorted: Vec<&(String, f64, f64)> = items.iter().collect();
    sorted.sort_by(|a, b| {
        let width = |i: &(String, f64, f64)| (i.2 - i.1).abs();
        width(b)
            .partial_cmp(&width(a))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let levels: Vec<String> = sorted.iter().map(|i| i.0.clone()).collect();
    let mut figure = Figure::new(
        title,
        Scale::continuous(value_label),
        Scale::Discrete {
            label: "".into(),
            levels: levels.clone(),
        },
    );
    builder::stamp(&mut figure, "tornado");
    let (mut gy, mut vx, mut oy, mut part, mut side) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (name, low, high) in &sorted {
        for (which, end) in [("low", *low), ("high", *high)] {
            for (x, dy) in [
                (reference, -0.35),
                (end, -0.35),
                (end, 0.35),
                (reference, 0.35),
            ] {
                gy.push(name.clone());
                vx.push(x);
                oy.push(dy);
                part.push(format!("{name} {which}"));
                side.push(which.to_string());
            }
        }
    }
    let sides = vec!["low".to_string(), "high".to_string()];
    figure.tables.push(
        DataTable::new("bars")
            .with(Column::category(
                "item",
                levels.clone(),
                gy.iter()
                    .map(|v| levels.iter().position(|l| l == v).map(|i| i as u32))
                    .collect(),
            ))
            .with(Column::finite("value", vx))
            .with(Column::finite("offset", oy))
            .with(Column::text("bar", ColumnRole::Value, texts(part)))
            .with(Column::category(
                "side",
                sides.clone(),
                side.iter()
                    .map(|v| sides.iter().position(|l| l == v).map(|i| i as u32))
                    .collect(),
            )),
    );
    let mut l = layer(
        "l0",
        "bars",
        SeriesRole::Distribution,
        Geom::Polygon,
        "bars",
        Mapping {
            x: Some("value".into()),
            y: Some("item".into()),
            y_offset: Some("offset".into()),
            group: Some("bar".into()),
            fill: Some("side".into()),
            ..Mapping::default()
        },
    );
    l.in_legend = false;
    l.stat = StatRecord {
        transform: "tornado".into(),
        algorithm: Some(definition.into()),
        parameters: BTreeMap::from([
            ("reference".to_string(), json!(reference)),
            ("order".to_string(), json!("descending bar length")),
        ]),
        source_table: None,
    };
    figure.layers.push(l);
    figure.push_reference("reference", ReferenceLine::Vertical { x: reference });
    figure.fill = Some(ColorScale::Discrete {
        label: "end".into(),
        levels: sides,
    });
    figure.notes.push(format!("bars: {definition}"));
    figure
}

/// Paired values: each pair a line from its first to its second condition on a discrete x
/// scale, the conditions' names the levels.
pub fn paired(
    title: &str,
    value: Scale,
    first: &str,
    second: &str,
    pairs: &[(String, f64, f64)],
) -> Figure {
    let levels = vec![first.to_string(), second.to_string()];
    let mut figure = Figure::new(
        title,
        Scale::Discrete {
            label: "condition".into(),
            levels: levels.clone(),
        },
        value,
    );
    builder::stamp(&mut figure, "paired");
    let (mut cx, mut vy, mut id) = (Vec::new(), Vec::new(), Vec::new());
    for (name, a, b) in pairs {
        for (c, v) in [(0u32, *a), (1u32, *b)] {
            cx.push(Some(c));
            vy.push(v);
            id.push(name.clone());
        }
    }
    figure.tables.push(
        DataTable::new("pairs")
            .with(Column::category("condition", levels, cx))
            .with(Column::finite("value", vy))
            .with(Column::text("subject", ColumnRole::Subject, texts(id))),
    );
    let mapping = Mapping {
        x: Some("condition".into()),
        y: Some("value".into()),
        group: Some("subject".into()),
        ..Mapping::default()
    };
    figure.layers.push(layer(
        "l0",
        "pair",
        SeriesRole::Other,
        Geom::Line,
        "pairs",
        mapping.clone(),
    ));
    let mut points = layer(
        "l1",
        "value",
        SeriesRole::Observed,
        Geom::Point,
        "pairs",
        mapping,
    );
    points.in_legend = false;
    figure.layers.push(points);
    figure
}

/// A diverging fill on [-1, 1] centred on 0: a correlation.
pub fn correlation_scale(label: &str) -> ColorScale {
    ColorScale::Continuous {
        label: label.into(),
        unit: None,
        palette: PaletteKind::Diverging,
        limits: Some([-1.0, 1.0]),
        midpoint: Some(0.0),
        transform: crate::Transform::Linear,
        breaks: None,
        steps: None,
        out_of_range: None,
        numbers: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stat::{Bins, Closed, Normalization};

    fn groups() -> Vec<Group> {
        vec![
            Group::new(
                "a",
                (0..40)
                    .map(|i| mantra_types::math::sin(i as f64 * 0.37) * 2.0 + 5.0)
                    .collect(),
            ),
            Group::new(
                "b",
                (0..40)
                    .map(|i| mantra_types::math::cos(i as f64 * 0.21) + 3.0)
                    .chain([12.0, f64::NAN])
                    .collect(),
            ),
        ]
    }

    #[test]
    fn groups_are_panels_or_one_panel_coloured_by_group_and_never_both() {
        let g = groups();
        let value = Scale::continuous("value");
        let panels = ecdf("e", value.clone(), &g, GroupLayout::Panels).unwrap();
        assert!(panels.facet.is_some() && panels.fill.is_none());
        let overlay = ecdf("e", value, &g, GroupLayout::Overlay).unwrap();
        assert!(overlay.facet.is_none());
        assert!(
            matches!(&overlay.fill, Some(ColorScale::Discrete { levels, .. }) if levels.len() == g.len())
        );
        // Each step reads the group column for its colour and is drawn one line per group.
        assert!(overlay
            .layers
            .iter()
            .all(|l| l.mapping.fill.as_deref() == Some("group")
                && l.mapping.group.as_deref() == Some("group")));
        assert!(
            overlay.problems(&[]).is_empty(),
            "{:?}",
            overlay.problems(&[])
        );
        // A figure whose colours already show something is not overlaid over them.
        let mut coloured = panels.clone();
        coloured.facet = None;
        coloured.fill = Some(ColorScale::Discrete {
            label: "dose".into(),
            levels: vec!["a".into()],
        });
        let error = crate::split_by(
            &mut coloured,
            "group",
            "group",
            vec!["a".into(), "b".into()],
            GroupLayout::Overlay,
            FacetScales::Fixed,
        )
        .unwrap_err();
        assert!(error.contains("already show"), "{error}");
    }

    #[test]
    fn every_catalog_figure_is_valid_and_records_its_statistic() {
        let g = groups();
        let value = Scale::continuous("value");
        let request = HistogramRequest {
            bins: Bins::Sturges,
            closed: Closed::Left,
            normalization: Normalization::Count,
        };
        let figures = vec![
            histogram("h", value.clone(), &g, &request, GroupLayout::Panels).unwrap(),
            density(
                "d",
                value.clone(),
                &g,
                &DensityRequest::default(),
                GroupLayout::Panels,
            )
            .unwrap(),
            ecdf("e", value.clone(), &g, GroupLayout::Panels).unwrap(),
            normal_qq("q", "value", &g[0].values).unwrap(),
            boxes("b", value.clone(), &g, &BoxRequest::default()).unwrap(),
            violins("v", value.clone(), &g, &DensityRequest::default()).unwrap(),
            ridgeline("r", value.clone(), &g, &DensityRequest::default()).unwrap(),
            strip(
                "s",
                value.clone(),
                &g,
                Spread::Jitter {
                    width: 0.2,
                    seed: 7,
                },
            ),
            strip(
                "w",
                value.clone(),
                &g,
                Spread::Beeswarm {
                    bin: 0.2,
                    step: 0.05,
                },
            ),
            tiles(
                "t",
                Scale::Discrete {
                    label: "c".into(),
                    levels: vec!["x".into(), "y".into()],
                },
                Scale::Discrete {
                    label: "r".into(),
                    levels: vec!["x".into(), "y".into()],
                },
                correlation_scale("correlation"),
                &[
                    ("x".into(), "x".into(), Some(1.0)),
                    ("x".into(), "y".into(), Some(-0.4)),
                    ("y".into(), "x".into(), Some(-0.4)),
                    ("y".into(), "y".into(), None),
                ],
                2,
            ),
            stacked_bars(
                "sb",
                Scale::Discrete {
                    label: "arm".into(),
                    levels: vec!["A".into(), "B".into()],
                },
                "subjects",
                &["responder".into(), "non-responder".into()],
                &[("A".into(), vec![5.0, 3.0]), ("B".into(), vec![2.0, 6.0])],
            ),
            tornado(
                "to",
                "AUC",
                10.0,
                "one-at-a-time: each parameter at its 5th and 95th percentile",
                &[("CL".into(), 7.0, 14.0), ("V".into(), 9.5, 10.4)],
            ),
            paired(
                "p",
                value.clone(),
                "day 1",
                "day 8",
                &[("s1".into(), 1.0, 2.0), ("s2".into(), 3.0, 2.5)],
            ),
            histogram("ho", value.clone(), &g, &request, GroupLayout::Overlay).unwrap(),
            density(
                "do",
                value.clone(),
                &g,
                &DensityRequest::default(),
                GroupLayout::Overlay,
            )
            .unwrap(),
            ecdf("eo", value.clone(), &g, GroupLayout::Overlay).unwrap(),
        ];
        for f in &figures {
            assert!(
                f.problems(&[]).is_empty(),
                "{}: {:?}",
                f.title,
                f.problems(&[])
            );
        }
        assert_eq!(figures[0].layers[0].stat.transform, "histogram");
        assert_eq!(figures[0].panels().len(), 2);
        assert!(figures[1].layers[0]
            .stat
            .parameters
            .contains_key("bandwidth"));
        assert!(figures[4].notes.iter().any(|n| n == "b: n = 41"));
        assert!(figures[4]
            .notes
            .iter()
            .any(|n| n == "b: 1 non-finite values are not drawn"));
        // The beyond-the-whiskers value 12 is a point of its own.
        let outliers = figures[4].table("outliers").unwrap();
        assert_eq!(
            outliers.column("value").unwrap().values.number_at(0),
            Some(12.0)
        );
        assert_eq!(
            figures[7].layers[0].position.as_ref().unwrap().kind,
            "jitter"
        );
        assert!(figures[9]
            .notes
            .iter()
            .any(|n| n.starts_with("1 cells have no value")));
        // A tornado says what a bar is and puts the widest first.
        assert!(figures[11].notes[0].starts_with("bars: one-at-a-time"));
        assert!(matches!(&figures[11].y, Scale::Discrete { levels, .. } if levels[0] == "CL"));
    }

    #[test]
    fn a_strip_without_spread_and_a_beeswarm_never_change_a_value() {
        let g = groups();
        for spread in [
            Spread::None,
            Spread::Jitter {
                width: 0.3,
                seed: 1,
            },
            Spread::Beeswarm {
                bin: 0.5,
                step: 0.1,
            },
        ] {
            let f = strip("s", Scale::continuous("v"), &g, spread);
            let values = f.table("values").unwrap().column("value").unwrap();
            let expected: Vec<Option<f64>> = g
                .iter()
                .flat_map(|g| g.values.iter().map(|v| v.is_finite().then_some(*v)))
                .collect();
            assert_eq!(
                values.values,
                crate::ColumnValues::Number { data: expected }
            );
        }
    }
}

/// The values of one group at one time: one ridge.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeSample {
    pub group: String,
    pub time: f64,
    pub values: Vec<f64>,
}

/// How ridge heights compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RidgeHeights {
    /// Each ridge scaled to its own peak: every time's shape is seen, heights do not compare.
    PerRidge,
    /// Every ridge on one density scale: heights compare, and a narrow ridge (a near-degenerate
    /// distribution) flattens the others.
    Shared,
}

/// How a ridge's region is filled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RidgeFill {
    /// The panel's colour, outlined in the group's: nearer ridges hide farther ones.
    Occlude,
    /// The group's colour, translucent: overlaid groups show through each other.
    Translucent,
    /// No fill, the outline in the group's colour: overlaid groups' outlines stay distinct.
    Transparent,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TimeRidgeRequest {
    pub density: DensityRequest,
    pub heights: RidgeHeights,
    /// `None`: occluding for one group or a panel each, transparent for overlaid groups.
    pub fill: Option<RidgeFill>,
    /// The tallest ridge's height in multiples of the time step: above 1 ridges run into the
    /// ones before them, nearer ones hiding farther.
    pub overlap: f64,
    pub layout: GroupLayout,
}

/// The distribution of a quantity at each time as a ridge (a density) rising from its time, time
/// running down the page: a dense, overlapping ridgeline. Every ridge is on one height scale, so
/// ridges compare; later times are drawn after earlier ones and hide what they overlap. On a log
/// value scale the densities are formed on log10 of the positive values, and the values that are
/// not are counted. Groups (a first dose and a steady state, covariate strata, scenarios) share
/// a panel told apart by fill, or take a panel each.
pub fn time_ridgeline(
    title: &str,
    value: Scale,
    time: Scale,
    samples: &[TimeSample],
    request: &TimeRidgeRequest,
) -> Result<Figure, StatError> {
    if !(request.overlap.is_finite() && request.overlap > 0.0) {
        return Err(StatError(format!(
            "overlap {} is not positive",
            request.overlap
        )));
    }
    let log = value.transform() == crate::Transform::Log10;
    let mut groups: Vec<String> = Vec::new();
    let mut times: Vec<f64> = Vec::new();
    for s in samples {
        if !groups.contains(&s.group) {
            groups.push(s.group.clone());
        }
        times.push(s.time);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    times.dedup();
    if times.len() < 2 {
        return Err(StatError(format!(
            "a time ridgeline needs at least two times ({} given)",
            times.len()
        )));
    }
    let steps: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
    let (step, _) =
        mantra_types::quantile::quantile(&steps, 0.5, mantra_types::quantile::QuantileType::Type7);
    let step = step.expect("two or more times");
    // Each ridge's density, in time then group order (the drawing order).
    let mut ridges: Vec<(&TimeSample, stat::Density)> = Vec::new();
    let mut skipped = Vec::new();
    let mut off_scale = 0usize;
    let mut ordered: Vec<&TimeSample> = samples.iter().collect();
    ordered.sort_by(|a, b| {
        a.time
            .partial_cmp(&b.time)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                groups
                    .iter()
                    .position(|g| *g == a.group)
                    .cmp(&groups.iter().position(|g| *g == b.group))
            })
    });
    for s in ordered {
        let values: Vec<f64> = if log {
            off_scale += s
                .values
                .iter()
                .filter(|v| v.is_finite() && **v <= 0.0)
                .count();
            s.values
                .iter()
                .filter(|v| v.is_finite() && **v > 0.0)
                .map(|v| mantra_types::math::log10(*v))
                .collect()
        } else {
            s.values.clone()
        };
        match stat::density(&values, &request.density) {
            Ok(d) => ridges.push((s, d)),
            Err(e) => skipped.push(format!("{} at {} ({e})", s.group, s.time)),
        }
    }
    if ridges.is_empty() {
        return Err(StatError("no time had a density to draw".into()));
    }
    let shared_peak = ridges
        .iter()
        .flat_map(|(_, d)| d.y.iter().copied())
        .fold(0.0, f64::max);
    let (mut vx, mut vt, mut vh, mut ridge, mut group) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut sizes = Vec::new();
    for (s, d) in &ridges {
        let id = format!("{} @ {}", s.group, s.time);
        let x = |g: f64| {
            if log {
                mantra_types::math::powf(10.0, g)
            } else {
                g
            }
        };
        let peak = match request.heights {
            RidgeHeights::PerRidge => d.y.iter().copied().fold(0.0, f64::max),
            RidgeHeights::Shared => shared_peak,
        };
        let scale = request.overlap * step / peak;
        for (g, y) in d.x.iter().zip(&d.y) {
            vx.push(x(*g));
            vt.push(s.time);
            // Up the page: towards earlier times on the reversed scale.
            vh.push(-scale * y);
            ridge.push(id.clone());
            group.push(s.group.clone());
        }
        for g in [d.x[d.x.len() - 1], d.x[0]] {
            vx.push(x(g));
            vt.push(s.time);
            vh.push(0.0);
            ridge.push(id.clone());
            group.push(s.group.clone());
        }
        sizes.push(d.n);
    }
    let mut figure = Figure::new(title, value, time.with_reverse(true));
    builder::stamp(&mut figure, "time_ridgeline");
    let code = |v: &String| groups.iter().position(|g| g == v).map(|i| i as u32);
    let mut table = DataTable::new("ridges")
        .with(Column::finite("value", vx))
        .with(Column::finite("time", vt))
        .with(Column::finite("height", vh))
        .with(Column::text("ridge", ColumnRole::Value, texts(ridge)))
        .with(Column::category(
            "group",
            groups.clone(),
            group.iter().map(code).collect(),
        ));
    if request.layout == GroupLayout::Panels {
        let codes = group.iter().map(code).collect();
        table = table.with(Column::category("panel", groups.clone(), codes));
    }
    figure.tables.push(table);
    let mut layer = layer(
        "l0",
        "density",
        SeriesRole::Distribution,
        Geom::Polygon,
        "ridges",
        Mapping {
            x: Some("value".into()),
            y: Some("time".into()),
            y_offset: Some("height".into()),
            group: Some("ridge".into()),
            fill: Some("group".into()),
            ..Mapping::default()
        },
    );
    layer.in_legend = false;
    // One group per panel: occluding outlines, nearer ridges hiding farther. Overlaid groups:
    // outlines alone by default, so both show at a time.
    let overlaid = request.layout == GroupLayout::Overlay && groups.len() > 1;
    let fill = request.fill.unwrap_or(if overlaid {
        RidgeFill::Transparent
    } else {
        RidgeFill::Occlude
    });
    match fill {
        RidgeFill::Occlude => layer.occlude = true,
        RidgeFill::Translucent => layer.opacity = Some(0.35),
        RidgeFill::Transparent => layer.opacity = Some(0.0),
    }
    let mut record = ridges[0].1.stat(&request.density);
    record.transform = "time_ridgeline".into();
    record.algorithm = Some(format!(
        "a kernel density per time and group{}; {}, the tallest point {} time steps",
        if log {
            " of log10 of the positive values"
        } else {
            ""
        },
        match request.heights {
            RidgeHeights::PerRidge => "each ridge scaled to its own peak",
            RidgeHeights::Shared => "every ridge on one density scale",
        },
        request.overlap
    ));
    record
        .parameters
        .insert("overlap".into(), json!(request.overlap));
    record.parameters.insert("time_step".into(), json!(step));
    record
        .parameters
        .insert("ridges".into(), json!(ridges.len()));
    record.parameters.insert(
        "values_per_ridge".into(),
        json!([sizes.iter().min(), sizes.iter().max()]),
    );
    record.parameters.remove("bandwidth");
    record.parameters.insert(
        "bandwidths".into(),
        json!([
            ridges
                .iter()
                .map(|(_, d)| d.bandwidth)
                .fold(f64::INFINITY, f64::min),
            ridges.iter().map(|(_, d)| d.bandwidth).fold(0.0, f64::max)
        ]),
    );
    layer.stat = record;
    figure.layers.push(layer);
    figure.fill = Some(ColorScale::Discrete {
        label: "".into(),
        levels: groups.clone(),
    });
    if request.layout == GroupLayout::Panels && groups.len() > 1 {
        figure.facet = Some(Facet::Wrap {
            variables: vec![FacetVariable {
                column: "panel".into(),
                label: "group".into(),
                levels: groups,
            }],
            columns: 2,
            scales: FacetScales::Fixed,
            empty: EmptyPanels::Show,
        });
    }
    figure.notes.push(format!(
        "{} ridges, {} to {} values each; {}",
        ridges.len(),
        sizes.iter().min().unwrap_or(&0),
        sizes.iter().max().unwrap_or(&0),
        match request.heights {
            RidgeHeights::PerRidge =>
                "each ridge scaled to its own peak (shapes compare, heights do not)",
            RidgeHeights::Shared => "every ridge on one density scale",
        }
    ));
    if off_scale > 0 {
        figure.notes.push(format!(
            "{off_scale} values at or below zero are not on the log scale"
        ));
    }
    if !skipped.is_empty() {
        figure.notes.push(format!(
            "{} ridges not drawn: {}",
            skipped.len(),
            skipped.join("; ")
        ));
    }
    Ok(figure)
}

#[cfg(test)]
mod ridge_tests {
    use super::*;

    fn samples(group: &str, shift: f64) -> Vec<TimeSample> {
        (0..6)
            .map(|k| TimeSample {
                group: group.into(),
                time: k as f64 * 0.5,
                values: (0..40)
                    .map(|i| {
                        shift
                            + k as f64
                            + mantra_types::math::sin(i as f64) * (1.0 + 0.2 * k as f64)
                    })
                    .collect(),
            })
            .collect()
    }

    fn request(heights: RidgeHeights, layout: GroupLayout) -> TimeRidgeRequest {
        TimeRidgeRequest {
            density: DensityRequest {
                cut: 1.0,
                ..DensityRequest::default()
            },
            heights,
            fill: None,
            overlap: 3.0,
            layout,
        }
    }

    fn heights(figure: &Figure) -> Vec<(String, f64)> {
        let t = figure.table("ridges").unwrap();
        let (ridge, height) = (t.column("ridge").unwrap(), t.column("height").unwrap());
        let mut out: Vec<(String, f64)> = Vec::new();
        for r in 0..t.rows() {
            let id = ridge.values.text_at(r).unwrap().to_string();
            let h = height.values.number_at(r).unwrap();
            match out.iter_mut().find(|(k, _)| *k == id) {
                Some((_, m)) => *m = m.min(h),
                None => out.push((id, h)),
            }
        }
        out
    }

    #[test]
    fn each_ridge_reaches_the_declared_overlap_or_all_share_one_scale() {
        let value = Scale::continuous("conc");
        let time = Scale::continuous("Time");
        let per = time_ridgeline(
            "r",
            value.clone(),
            time.clone(),
            &samples("a", 5.0),
            &request(RidgeHeights::PerRidge, GroupLayout::Overlay),
        )
        .unwrap();
        assert!(per.problems(&[]).is_empty(), "{:?}", per.problems(&[]));
        assert!(per.y.reversed(), "time runs down the page");
        // Step 0.5, overlap 3: every ridge's tallest point is 1.5 time units above its time.
        for (_, h) in heights(&per) {
            assert!((h + 1.5).abs() < 1e-12, "{h}");
        }
        assert!(per.layers[0].occlude, "a single group occludes");
        let shared = time_ridgeline(
            "r",
            value,
            time,
            &samples("a", 5.0),
            &request(RidgeHeights::Shared, GroupLayout::Overlay),
        )
        .unwrap();
        let h = heights(&shared);
        assert!((h.iter().map(|(_, v)| *v).fold(0.0, f64::min) + 1.5).abs() < 1e-12);
        // The spreading distribution's ridges flatten on one scale.
        assert!(h.last().unwrap().1 > h[0].1, "{h:?}");
    }

    #[test]
    fn overlaid_groups_show_through_and_panels_split_them() {
        let mut both = samples("first dose", 5.0);
        both.extend(samples("steady state", 8.0));
        let overlay = time_ridgeline(
            "r",
            Scale::continuous("c"),
            Scale::continuous("t"),
            &both,
            &request(RidgeHeights::PerRidge, GroupLayout::Overlay),
        )
        .unwrap();
        assert_eq!(
            overlay.layers[0].opacity,
            Some(0.0),
            "overlaid groups: outlines alone"
        );
        assert!(!overlay.layers[0].occlude);
        assert!(overlay.facet.is_none());
        let panels = time_ridgeline(
            "r",
            Scale::continuous("c"),
            Scale::continuous("t"),
            &both,
            &request(RidgeHeights::PerRidge, GroupLayout::Panels),
        )
        .unwrap();
        assert!(
            panels.problems(&[]).is_empty(),
            "{:?}",
            panels.problems(&[])
        );
        assert_eq!(panels.panels().len(), 2);
        assert!(panels.layers[0].occlude);
    }

    #[test]
    fn a_log_scale_counts_what_it_cannot_place_and_a_thin_ridge_is_named() {
        let mut s = samples("a", 5.0);
        s[0].values.extend([0.0, -1.0]);
        s[1].values = vec![3.0];
        let log = time_ridgeline(
            "r",
            Scale::continuous("c").with_transform(crate::Transform::Log10),
            Scale::continuous("t"),
            &s,
            &request(RidgeHeights::PerRidge, GroupLayout::Overlay),
        )
        .unwrap();
        assert!(
            log.notes
                .iter()
                .any(|n| n.starts_with("2 values at or below zero")),
            "{:?}",
            log.notes
        );
        assert!(
            log.notes
                .iter()
                .any(|n| n.starts_with("1 ridges not drawn: a at 0.5")),
            "{:?}",
            log.notes
        );
        assert!(time_ridgeline(
            "r",
            Scale::continuous("c"),
            Scale::continuous("t"),
            &s[..1],
            &request(RidgeHeights::PerRidge, GroupLayout::Overlay)
        )
        .is_err());
    }
}
