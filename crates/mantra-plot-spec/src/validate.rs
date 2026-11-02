//! What a figure must satisfy before anything draws it. Every problem names the field it is in.

use crate::{ColumnValues, Figure, Geom, Scale, PLOT_SPEC_SCHEMA};
use std::collections::BTreeSet;

/// One way a figure is not well formed, with the path of the field it is in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FigureProblem {
    pub path: String,
    pub message: String,
}

impl std::fmt::Display for FigureProblem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

fn problem(path: impl Into<String>, message: impl Into<String>) -> FigureProblem {
    FigureProblem {
        path: path.into(),
        message: message.into(),
    }
}

/// The columns each geometry reads, and the ones that must be numbers.
fn required(geom: &Geom) -> &'static [&'static str] {
    match geom {
        Geom::Point | Geom::Line | Geom::Step { .. } | Geom::Bar { .. } | Geom::Area { .. } => {
            &["x", "y"]
        }
        Geom::Tick => &["x", "y"],
        Geom::Ribbon => &["x", "ymin", "ymax"],
        Geom::ErrorBar => &[],
        Geom::Rect => &["xmin", "xmax", "ymin", "ymax"],
        Geom::Segment => &["x", "y", "xend", "yend"],
        Geom::Text => &["x", "y", "label"],
        Geom::Reference { .. } => &[],
        Geom::Polygon => &["x", "y"],
    }
}

impl Figure {
    /// Every problem with the figure; empty when it is well formed. `supported` lists the
    /// extension capabilities the reader knows.
    pub fn problems(&self, supported: &[&str]) -> Vec<FigureProblem> {
        let mut out = Vec::new();
        if self.schema_version != PLOT_SPEC_SCHEMA {
            out.push(problem(
                "schema_version",
                format!("expected {PLOT_SPEC_SCHEMA}, found {}", self.schema_version),
            ));
        }
        let mut tables = BTreeSet::new();
        for (t, table) in self.tables.iter().enumerate() {
            let path = format!("tables[{t}]");
            if !tables.insert(table.id.as_str()) {
                out.push(problem(&path, format!("duplicate table id `{}`", table.id)));
            }
            let rows = table.rows();
            let mut names = BTreeSet::new();
            for (c, column) in table.columns.iter().enumerate() {
                let cpath = format!("{path}.columns[{c}]");
                if !names.insert(column.name.as_str()) {
                    out.push(problem(
                        &cpath,
                        format!("duplicate column `{}`", column.name),
                    ));
                }
                if column.values.len() != rows {
                    out.push(problem(
                        &cpath,
                        format!(
                            "column `{}` has {} rows where the table has {rows}",
                            column.name,
                            column.values.len()
                        ),
                    ));
                }
                if let ColumnValues::Category { levels, codes } = &column.values {
                    if let Some(code) = codes
                        .iter()
                        .flatten()
                        .find(|&&c| c as usize >= levels.len())
                    {
                        out.push(problem(
                            &cpath,
                            format!("code {code} has no level (there are {})", levels.len()),
                        ));
                    }
                }
            }
        }
        let mut layers = BTreeSet::new();
        for (l, layer) in self.layers.iter().enumerate() {
            let path = format!("layers[{l}]");
            if !layers.insert(layer.id.as_str()) {
                out.push(problem(&path, format!("duplicate layer id `{}`", layer.id)));
            }
            if let Geom::Reference { line } = &layer.geom {
                if layer.table.is_some() {
                    out.push(problem(&path, "a reference line reads no table"));
                }
                if let crate::ReferenceLine::VerticalBand { from, to } = line {
                    if from.partial_cmp(to) != Some(std::cmp::Ordering::Less) {
                        out.push(problem(&path, format!("the band [{from}, {to}] is empty")));
                    }
                }
                continue;
            }
            let Some(table_id) = &layer.table else {
                out.push(problem(
                    &path,
                    format!("a {} layer needs a table", layer.geom.name()),
                ));
                continue;
            };
            let Some(table) = self.table(table_id) else {
                out.push(problem(&path, format!("no table `{table_id}`")));
                continue;
            };
            let mapped = layer.mapping.columns();
            for need in required(&layer.geom) {
                if !mapped.iter().any(|(k, _)| k == need) {
                    out.push(problem(
                        format!("{path}.mapping.{need}"),
                        format!("a {} layer maps `{need}`", layer.geom.name()),
                    ));
                }
            }
            for (aesthetic, column) in mapped {
                let Some(c) = table.column(column) else {
                    out.push(problem(
                        format!("{path}.mapping.{aesthetic}"),
                        format!("table `{table_id}` has no column `{column}`"),
                    ));
                    continue;
                };
                if matches!(aesthetic, "x_offset" | "y_offset")
                    && !matches!(c.values, ColumnValues::Number { .. })
                {
                    out.push(problem(
                        format!("{path}.mapping.{aesthetic}"),
                        format!(
                            "`{column}` is a {} column; an offset is a number",
                            c.values.kind_name()
                        ),
                    ));
                }
                if aesthetic == "fill" {
                    match (&self.fill, &c.values) {
                        (None, _) => out.push(problem(
                            format!("{path}.mapping.fill"),
                            "a fill is mapped, so the figure declares its fill scale",
                        )),
                        (
                            Some(crate::ColorScale::Continuous { .. }),
                            ColumnValues::Number { .. },
                        ) => {}
                        (Some(crate::ColorScale::Discrete { levels, .. }), values)
                            if !matches!(values, ColumnValues::Number { .. }) =>
                        {
                            if let Some(row) = (0..values.len()).find(|&r| {
                                values
                                    .text_at(r)
                                    .is_some_and(|v| !levels.iter().any(|l| l == v))
                            }) {
                                out.push(problem(
                                    format!("{path}.mapping.fill"),
                                    format!(
                                        "`{}` (row {row}) is not a level of the fill scale",
                                        values.text_at(row).unwrap_or_default()
                                    ),
                                ));
                            }
                        }
                        (Some(_), values) => out.push(problem(
                            format!("{path}.mapping.fill"),
                            format!(
                                "`{column}` is a {} column on the wrong kind of fill scale",
                                values.kind_name()
                            ),
                        )),
                    }
                }
                let scale = match aesthetic {
                    "x" | "xmin" | "xmax" | "xend" => Some(&self.x),
                    "y" | "ymin" | "ymax" | "yend" => Some(&self.y),
                    _ => None,
                };
                match (scale, &c.values) {
                    (Some(Scale::Continuous { .. }), ColumnValues::Number { .. }) => {}
                    (Some(Scale::Continuous { .. }), other) => out.push(problem(
                        format!("{path}.mapping.{aesthetic}"),
                        format!(
                            "`{column}` is a {} column on a continuous scale",
                            other.kind_name()
                        ),
                    )),
                    (Some(Scale::Discrete { levels, .. }), values) => {
                        if matches!(values, ColumnValues::Number { .. }) {
                            out.push(problem(
                                format!("{path}.mapping.{aesthetic}"),
                                format!("`{column}` is a number column on a discrete scale"),
                            ));
                        } else if let Some(row) = (0..values.len()).find(|&r| {
                            values
                                .text_at(r)
                                .is_some_and(|v| !levels.iter().any(|l| l == v))
                        }) {
                            out.push(problem(
                                format!("{path}.mapping.{aesthetic}"),
                                format!(
                                    "`{}` (row {row}) is not a level of the scale",
                                    values.text_at(row).unwrap_or_default()
                                ),
                            ));
                        }
                    }
                    (None, _) => {}
                }
            }
            let ranged =
                layer.mapping.has_interval() && !matches!(layer.geom, Geom::Rect | Geom::Segment);
            if layer.geom == Geom::ErrorBar
                && !(layer.mapping.xmin.is_some() && layer.mapping.xmax.is_some()
                    || layer.mapping.ymin.is_some() && layer.mapping.ymax.is_some())
            {
                out.push(problem(
                    format!("{path}.mapping"),
                    "an error bar maps `xmin` and `xmax`, or `ymin` and `ymax`",
                ));
            }
            if let Some(parent) = &layer.attached_to {
                if self.layer(parent).is_none() {
                    out.push(problem(
                        format!("{path}.attached_to"),
                        format!("no layer `{parent}`"),
                    ));
                }
            }
            if (ranged || matches!(layer.geom, Geom::Ribbon | Geom::ErrorBar))
                && layer.interval.is_none()
            {
                out.push(problem(
                    format!("{path}.interval"),
                    "an interval is drawn, so the layer says what it is",
                ));
            }
            for (field, value) in [
                ("opacity", layer.opacity),
                ("outline_opacity", layer.outline_opacity),
            ] {
                if let Some(o) = value {
                    if !(0.0..=1.0).contains(&o) {
                        out.push(problem(
                            format!("{path}.{field}"),
                            format!("{o} is not in [0, 1]"),
                        ));
                    }
                }
            }
            if layer.opacity == Some(0.0) && layer.outline_opacity == Some(0.0) {
                out.push(problem(
                    &path,
                    "a fill and an outline both fully transparent draw nothing",
                ));
            }
            if layer.opacity == Some(0.0) && !layer.geom.is_region() {
                out.push(problem(
                    format!("{path}.opacity"),
                    "a mark that is not a filled region has nothing but its stroke: fully transparent, it draws nothing",
                ));
            }
            if layer.occlude && layer.opacity == Some(0.0) {
                out.push(problem(
                    &path,
                    "an occluding layer paints its fill: it takes no transparent one",
                ));
            }
            if let Some(level) = layer.interval.as_ref().and_then(|i| i.level) {
                if !(level > 0.0 && level < 1.0) {
                    out.push(problem(
                        format!("{path}.interval.level"),
                        format!("{level} is not in (0, 1)"),
                    ));
                }
            }
        }
        if let Some(facet) = &self.facet {
            for variable in facet.variables() {
                let carried = self
                    .tables
                    .iter()
                    .filter_map(|t| t.column(&variable.column))
                    .collect::<Vec<_>>();
                if carried.is_empty() {
                    out.push(problem(
                        "facet",
                        format!("no table carries the facet column `{}`", variable.column),
                    ));
                }
                for column in carried {
                    if matches!(column.values, ColumnValues::Number { .. }) {
                        out.push(problem(
                            "facet",
                            format!("the facet column `{}` is a number column", variable.column),
                        ));
                    }
                    for r in 0..column.values.len() {
                        if let Some(v) = column.values.text_at(r) {
                            if !variable.levels.iter().any(|l| l == v) {
                                out.push(problem(
                                    "facet",
                                    format!(
                                        "`{v}` of `{}` is not one of the facet's levels",
                                        variable.column
                                    ),
                                ));
                                break;
                            }
                        }
                    }
                }
            }
            if let crate::Facet::Wrap { columns, .. } = facet {
                if *columns == 0 {
                    out.push(problem("facet.columns", "a wrap needs at least one column"));
                }
            }
        }
        for capability in self.unsupported_extensions(supported) {
            out.push(problem(
                "extensions",
                format!("the required capability `{capability}` is not supported by this reader"),
            ));
        }
        out
    }
}
