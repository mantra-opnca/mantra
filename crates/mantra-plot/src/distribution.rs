//! The distribution catalog (issue #87, slice 2): histograms, densities, empirical CDFs, normal
//! QQ, box, violin and ridgeline plots, strips with jitter or a beeswarm, tiles, stacked bars,
//! tornado and paired-difference plots. Every one is composed from the general geometries
//! (rectangles, polygons, lines, points) and the transforms of [`crate::stat`], each statistic
//! recorded on its layer and every position adjustment on its layer's `position`. None adds a
//! field to the specification.

use crate::stat::{self, BoxRequest, DensityRequest, HistogramRequest, StatError};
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

fn texts(values: impl IntoIterator<Item = String>) -> Vec<Option<String>> {
    values.into_iter().map(Some).collect()
}

fn layer(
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

fn wrap_by_group(groups: &[Group], label: &str, scales: FacetScales) -> Option<Facet> {
    (groups.len() > 1).then(|| Facet::Wrap {
        variables: vec![FacetVariable {
            column: "group".into(),
            label: label.into(),
            levels: names(groups),
        }],
        columns: (groups.len() as f64).sqrt().ceil() as u32,
        scales,
        empty: EmptyPanels::Show,
    })
}

fn group_column(name: &str, rows: usize, groups: &[Group]) -> Column {
    let levels = names(groups);
    let code = levels.iter().position(|l| l == name).map(|i| i as u32);
    Column::category("group", levels, vec![code; rows])
}

/// A histogram per group (a panel each where there are several).
pub fn histogram(
    title: &str,
    value: Scale,
    groups: &[Group],
    request: &HistogramRequest,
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
    figure.facet = wrap_by_group(groups, "group", FacetScales::Fixed);
    count_notes(&mut figure, groups);
    Ok(figure)
}

/// A kernel density per group, as a filled area.
pub fn density(
    title: &str,
    value: Scale,
    groups: &[Group],
    request: &DensityRequest,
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
    figure.facet = wrap_by_group(groups, "group", FacetScales::Fixed);
    count_notes(&mut figure, groups);
    Ok(figure)
}

/// The empirical CDF of each group, as steps, groups told apart by panel.
pub fn ecdf(title: &str, value: Scale, groups: &[Group]) -> Result<Figure, StatError> {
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
    figure.facet = wrap_by_group(groups, "group", FacetScales::Fixed);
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
    for (bar, shares) in values {
        let mut bottom = 0.0;
        for (category, v) in categories.iter().zip(shares) {
            let top = bottom + v.max(0.0);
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
    fn every_catalog_figure_is_valid_and_records_its_statistic() {
        let g = groups();
        let value = Scale::continuous("value");
        let request = HistogramRequest {
            bins: Bins::Sturges,
            closed: Closed::Left,
            normalization: Normalization::Count,
        };
        let figures = vec![
            histogram("h", value.clone(), &g, &request).unwrap(),
            density("d", value.clone(), &g, &DensityRequest::default()).unwrap(),
            ecdf("e", value.clone(), &g).unwrap(),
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
                value,
                "day 1",
                "day 8",
                &[("s1".into(), 1.0, 2.0), ("s2".into(), 3.0, 2.5)],
            ),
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
