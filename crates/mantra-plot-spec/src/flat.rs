//! The flat view of one panel: role-tagged series of points in the `v1alpha1` shape, which is
//! what a renderer without layers draws (the terminal). It is data selection only, never a
//! statistic; a geometry the flat shape cannot hold is named in the view's notes, never drawn
//! as something else.

use crate::v1alpha1::{self, AxisScale, Band, Marker, PlotKind, PlotProvenance, PlotSpec, Point};
use crate::{
    ColumnValues, DataTable, Figure, Geom, Layer, PanelKey, ReferenceLine, Scale, Transform,
};

fn axis_of(scale: &Scale) -> v1alpha1::Axis {
    v1alpha1::Axis {
        label: scale.label().to_string(),
        unit: scale.unit().map(str::to_string),
        scale: match scale.transform() {
            Transform::Log10 => AxisScale::Log10,
            _ => AxisScale::Linear,
        },
    }
}

/// A row's position on a scale: the number on a continuous scale; on a discrete one the level's
/// index from the origin (left to right on x, top to bottom on y).
fn position(scale: &Scale, values: &ColumnValues, row: usize, vertical: bool) -> f64 {
    match scale {
        Scale::Continuous { .. } => values.number_at(row).unwrap_or(f64::NAN),
        Scale::Discrete { levels, .. } => values
            .text_at(row)
            .and_then(|v| levels.iter().position(|l| l == v))
            .map(|i| {
                if vertical {
                    (levels.len() - 1 - i) as f64
                } else {
                    i as f64
                }
            })
            .unwrap_or(f64::NAN),
    }
}

struct Reader<'a> {
    figure: &'a Figure,
    table: &'a DataTable,
    layer: &'a Layer,
    rows: Vec<usize>,
}

impl<'a> Reader<'a> {
    fn column(&self, name: Option<&String>) -> Option<&'a ColumnValues> {
        name.and_then(|n| self.table.column(n)).map(|c| &c.values)
    }

    /// The row's position adjustment (an offset column), zero without one.
    fn offset(&self, row: usize, vertical: bool) -> f64 {
        let name = if vertical {
            self.layer.mapping.y_offset.as_ref()
        } else {
            self.layer.mapping.x_offset.as_ref()
        };
        self.column(name)
            .and_then(|v| v.number_at(row))
            .unwrap_or(0.0)
    }

    fn x(&self, row: usize, column: Option<&String>) -> f64 {
        self.column(column)
            .map(|v| position(&self.figure.x, v, row, false) + self.offset(row, false))
            .unwrap_or(f64::NAN)
    }

    fn y(&self, row: usize, column: Option<&String>) -> f64 {
        self.column(column)
            .map(|v| position(&self.figure.y, v, row, true) + self.offset(row, true))
            .unwrap_or(f64::NAN)
    }

    fn point(&self, row: usize) -> Point {
        let m = &self.layer.mapping;
        Point {
            x: self.x(row, m.x.as_ref()),
            y: self.y(row, m.y.as_ref()),
        }
    }

    /// The record of each row, from the table's identity columns; empty where it has none.
    fn records(&self) -> Vec<v1alpha1::PointRecord> {
        let by_role = |role: crate::ColumnRole| {
            self.table
                .columns
                .iter()
                .find(|c| c.role == role)
                .map(|c| &c.values)
        };
        let (subject, row, replicate, endpoint) = (
            by_role(crate::ColumnRole::Subject),
            by_role(crate::ColumnRole::SourceRow),
            by_role(crate::ColumnRole::Replicate),
            by_role(crate::ColumnRole::Endpoint),
        );
        if subject.is_none() && row.is_none() && replicate.is_none() && endpoint.is_none() {
            return Vec::new();
        }
        self.rows
            .iter()
            .map(|&r| v1alpha1::PointRecord {
                subject: subject.and_then(|v| v.text_at(r)).map(str::to_string),
                source_row: row.and_then(|v| v.number_at(r)).map(|n| n as u64),
                replicate: replicate.and_then(|v| v.number_at(r)).map(|n| n as u64),
                endpoint: endpoint.and_then(|v| v.text_at(r)).map(str::to_string),
            })
            .collect()
    }

    fn labels(&self) -> Vec<String> {
        match self.column(self.layer.mapping.label.as_ref()) {
            None => Vec::new(),
            Some(values) => self
                .rows
                .iter()
                .map(|&r| values.text_at(r).unwrap_or_default().to_string())
                .collect(),
        }
    }

    /// The whiskers of every row that has one: `(xmin or x, ymin or y)` to `(xmax or x, ymax or
    /// y)`.
    fn band(&self) -> Option<Band> {
        let m = &self.layer.mapping;
        let definition = self.layer.interval.as_ref()?.description.clone();
        if !m.has_interval() {
            return None;
        }
        let mut lower = Vec::new();
        let mut upper = Vec::new();
        for &r in &self.rows {
            let bound = |c: &Option<String>| self.column(c.as_ref()).and_then(|v| v.number_at(r));
            if [&m.xmin, &m.xmax, &m.ymin, &m.ymax]
                .iter()
                .all(|c| c.is_none() || bound(c).is_none())
            {
                continue;
            }
            let xmin = if m.xmin.is_some() {
                self.x(r, m.xmin.as_ref())
            } else {
                self.x(r, m.x.as_ref())
            };
            let xmax = if m.xmax.is_some() {
                self.x(r, m.xmax.as_ref())
            } else {
                self.x(r, m.x.as_ref())
            };
            let ymin = if m.ymin.is_some() {
                self.y(r, m.ymin.as_ref())
            } else {
                self.y(r, m.y.as_ref())
            };
            let ymax = if m.ymax.is_some() {
                self.y(r, m.ymax.as_ref())
            } else {
                self.y(r, m.y.as_ref())
            };
            lower.push(Point { x: xmin, y: ymin });
            upper.push(Point { x: xmax, y: ymax });
        }
        Some(Band {
            definition,
            lower,
            upper,
        })
    }

    /// The rows split by the layer's group column, in first-appearance order.
    fn groups(&self) -> Vec<(Option<String>, Vec<usize>)> {
        let Some(values) = self.column(self.layer.mapping.group.as_ref()) else {
            return vec![(None, self.rows.clone())];
        };
        let mut out: Vec<(Option<String>, Vec<usize>)> = Vec::new();
        for &r in &self.rows {
            let key = values.text_at(r).map(str::to_string);
            match out.iter_mut().find(|(k, _)| *k == key) {
                Some((_, rows)) => rows.push(r),
                None => out.push((key, vec![r])),
            }
        }
        out
    }
}

fn reference_points(line: &ReferenceLine, bounds: ((f64, f64), (f64, f64))) -> Vec<Point> {
    let ((x0, x1), (y0, y1)) = bounds;
    match *line {
        ReferenceLine::Horizontal { y } => vec![Point { x: x0, y }, Point { x: x1, y }],
        ReferenceLine::Vertical { x } => vec![Point { x, y: y0 }, Point { x, y: y1 }],
        ReferenceLine::Identity => {
            let (lo, hi) = (x0.max(y0), x1.min(y1));
            vec![Point { x: lo, y: lo }, Point { x: hi, y: hi }]
        }
        // The band's outline: the terminal draws no fills.
        ReferenceLine::VerticalBand { from, to } => vec![
            Point { x: from, y: y0 },
            Point { x: from, y: y1 },
            Point { x: to, y: y1 },
            Point { x: to, y: y0 },
            Point { x: from, y: y0 },
        ],
        ReferenceLine::Line { intercept, slope } => vec![
            Point {
                x: x0,
                y: intercept + slope * x0,
            },
            Point {
                x: x1,
                y: intercept + slope * x1,
            },
        ],
    }
}

impl Figure {
    /// The flat view of `panel` (see the module documentation).
    pub fn flatten(&self, panel: &PanelKey) -> PlotSpec {
        let kind = if matches!(self.y, Scale::Discrete { .. })
            && self
                .layers
                .iter()
                .all(|l| matches!(l.geom, Geom::Point | Geom::Tick | Geom::Reference { .. }))
        {
            PlotKind::Timeline
        } else if self
            .layers
            .iter()
            .any(|l| matches!(l.geom, Geom::Bar { .. }))
        {
            PlotKind::Bar
        } else if self
            .layers
            .iter()
            .filter(|l| !matches!(l.geom, Geom::Reference { .. }))
            .all(|l| l.geom.is_connected())
            && !self.layers.is_empty()
        {
            PlotKind::Line
        } else {
            PlotKind::Scatter
        };
        let mut spec = PlotSpec::new(self.title.clone(), kind, axis_of(&self.x), axis_of(&self.y));
        if !panel.0.is_empty() {
            spec.title = format!("{} ({})", self.title, panel.describe());
        }
        spec.notes = self.notes.clone();
        spec.notes.extend(
            self.panel_notes
                .iter()
                .filter(|n| n.panel == *panel)
                .map(|n| n.text.clone()),
        );
        spec.provenance = PlotProvenance {
            model_semantic_hash: self.provenance.model_semantic_hash.clone(),
            events_fingerprint: self.provenance.events_fingerprint.clone(),
            bundle_id: self.provenance.bundle_id.clone(),
            run_id: self
                .provenance
                .run_id
                .clone()
                .or_else(|| self.provenance.attempt_id.clone()),
            subject: self.provenance.subject.clone(),
        };
        // A contour view's levels, band topology and colour field have no flat form: the terminal
        // refuses it by name rather than drawing its lines or tiles as if they were the view.
        if let Some(layer) = self
            .layers
            .iter()
            .find(|l| crate::CONTOUR_STATISTICS.contains(&l.stat.transform.as_str()))
        {
            spec.notes.insert(
                0,
                format!(
                    "this view is not drawn here: `{}` is a contour view (its `{}` layer), whose levels, band topology and colour scale the terminal cannot show; render it as SVG or PNG",
                    self.analysis.as_deref().unwrap_or("figure"),
                    layer.stat.transform
                ),
            );
            return spec;
        }
        // A 3-D scene has no flat form: refused by name, never drawn as its grid's points.
        if self.scene.is_some() {
            spec.notes.insert(
                0,
                format!(
                    "this view is not drawn here: `{}` is a 3-D surface, whose heights, camera and hidden parts the terminal cannot show; render it as SVG, PNG or an HTML page, or its top-down view",
                    self.analysis.as_deref().unwrap_or("figure")
                ),
            );
            return spec;
        }
        // A character grid cannot hold a declared aspect: said, never implied.
        if let Some(aspect) = self.aspect {
            spec.notes.push(format!(
                "the `{}` aspect is not kept in this view; render it as SVG or PNG",
                aspect.name()
            ));
        }
        let mut references = Vec::new();
        for layer in &self.layers {
            if layer.attached_to.is_some() {
                continue;
            }
            if let Geom::Reference { line } = &layer.geom {
                references.push((layer, line));
                continue;
            }
            let Some(table) = layer.table.as_ref().and_then(|t| self.table(t)) else {
                continue;
            };
            let rows = (0..table.rows())
                .filter(|&r| self.row_in_panel(table, r, panel))
                .collect();
            let reader = Reader {
                figure: self,
                table,
                layer,
                rows,
            };
            let attached = self
                .layers
                .iter()
                .find(|l| l.attached_to.as_deref() == Some(&layer.id));
            let marker = match layer.geom {
                Geom::Point => Some(Marker::Point),
                Geom::Line | Geom::Step { .. } | Geom::Area { .. } => Some(Marker::Line),
                Geom::Tick => Some(Marker::Tick),
                Geom::Bar { .. } => Some(Marker::Bar),
                _ => None,
            };
            match (&layer.geom, marker) {
                (_, Some(marker)) => {
                    for (group, rows) in reader.groups() {
                        let sub = Reader {
                            figure: self,
                            table,
                            layer,
                            rows,
                        };
                        let mut band = sub.band();
                        if let Some(child) = attached {
                            if let Some(t) = child.table.as_ref().and_then(|t| self.table(t)) {
                                let child_reader = Reader {
                                    figure: self,
                                    table: t,
                                    layer: child,
                                    rows: (0..t.rows())
                                        .filter(|&r| self.row_in_panel(t, r, panel))
                                        .collect(),
                                };
                                band = child_reader.band();
                            }
                        }
                        // A line's segments (issue #327) are drawn apart and named as one.
                        let segments = layer.mapping.group.as_deref() == Some(crate::SEGMENT_GROUP);
                        spec.series.push(v1alpha1::Series {
                            name: match &group {
                                Some(g) if !segments => format!("{} {g}", layer.name),
                                _ => layer.name.clone(),
                            },
                            role: layer.role,
                            marker,
                            points: sub.rows.iter().map(|&r| sub.point(r)).collect(),
                            labels: sub.labels(),
                            records: sub.records(),
                            uncertainty: band,
                        });
                    }
                }
                (Geom::Ribbon, None) => {
                    for (group, rows) in reader.groups() {
                        let sub = Reader {
                            figure: self,
                            table,
                            layer,
                            rows,
                        };
                        let m = &layer.mapping;
                        for (edge, column) in [("lower", &m.ymin), ("upper", &m.ymax)] {
                            let name = match &group {
                                Some(g) => format!("{} {g} ({edge})", layer.name),
                                None => format!("{} ({edge})", layer.name),
                            };
                            spec.series.push(v1alpha1::Series {
                                name,
                                role: layer.role,
                                marker: Marker::Line,
                                points: sub
                                    .rows
                                    .iter()
                                    .map(|&r| Point {
                                        x: sub.x(r, m.x.as_ref()),
                                        y: sub.y(r, column.as_ref()),
                                    })
                                    .collect(),
                                labels: Vec::new(),
                                records: Vec::new(),
                                uncertainty: None,
                            });
                        }
                    }
                }
                (Geom::ErrorBar, None) => spec.series.push(v1alpha1::Series {
                    name: layer.name.clone(),
                    role: layer.role,
                    marker: Marker::Point,
                    points: Vec::new(),
                    labels: Vec::new(),
                    records: Vec::new(),
                    uncertainty: reader.band(),
                }),
                (Geom::Rect, None) => {
                    let m = &layer.mapping;
                    spec.series.push(v1alpha1::Series {
                        name: layer.name.clone(),
                        role: layer.role,
                        marker: Marker::Bar,
                        points: reader
                            .rows
                            .iter()
                            .map(|&r| Point {
                                x: 0.5
                                    * (reader.x(r, m.xmin.as_ref()) + reader.x(r, m.xmax.as_ref())),
                                y: reader.y(r, m.ymax.as_ref()),
                            })
                            .collect(),
                        labels: reader.labels(),
                        records: reader.records(),
                        uncertainty: None,
                    });
                    spec.notes.push(format!(
                        "{}: rectangles drawn as bars at their centres in this view",
                        layer.name
                    ));
                }
                (geom, None) => spec.notes.push(format!(
                    "{}: a {} layer is not drawn in this view",
                    layer.name,
                    geom.name()
                )),
            }
        }
        if !references.is_empty() {
            if let Some(bounds) = spec.bounds() {
                for (layer, line) in references {
                    spec.series.push(v1alpha1::Series {
                        name: layer.name.clone(),
                        role: layer.role,
                        marker: Marker::Line,
                        points: reference_points(line, bounds),
                        labels: Vec::new(),
                        records: Vec::new(),
                        uncertainty: None,
                    });
                }
            }
        }
        spec
    }
}
