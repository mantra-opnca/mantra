//! A figure and a resolved theme laid out as a [`Scene`]: panels (one, or a facet grid or wrap),
//! axes with ticks and units, layers drawn in the figure's order, the legend, the notes (the
//! figure's own, every interval's definition, and what this rendering did not draw), the footer
//! caption and the watermark.

use crate::fill::Fills;
use crate::scene::{num, polygon, polyline, Anchor, Clip, Element, Fill, Scene, Stroke};
use crate::{text, ticks, RenderError, RenderSettings};
use mantra_plot_spec::theme::{
    Dash, FooterField, LegendPosition, MarkerShape, NotesDisplay, ResolvedTheme, Theme,
};
use mantra_plot_spec::{
    Aspect, ColorScale, ColumnValues, DataTable, Facet, FacetScales, Figure, Geom, GlyphDisplay,
    GlyphOutcome, Layer, NumberFormat, PanelKey, Qualification, ReferenceLine, Scale, SeriesRole,
    StepDirection, Transform, VectorHead, VectorKind, VectorLength,
};
use std::collections::BTreeMap;

/// The extension capabilities this renderer draws itself; a caller adds its own with an
/// [`ExtensionDrawer`].
pub const SUPPORTED_CAPABILITIES: &[&str] = &[];

/// The least share of the page's height a 3-D scene's panel keeps (issue #373). A scene fits its
/// box into its panel, and its glyphs' lengths and biases are declared in pixels, so a panel the
/// notes squeeze shrinks the box under arrows of a fixed length. The note lines past the space
/// this leaves are counted in a last line and kept whole in the figure's metadata, as a 2-D
/// figure's overflow is.
pub const MIN_SCENE_HEIGHT_SHARE: f64 = 0.6;

/// A panel's place on the canvas and its scales, for an extension drawer.
#[derive(Debug, Clone)]
pub struct PanelGeometry {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    /// The plotted (transformed) domains.
    pub x_domain: (f64, f64),
    pub y_domain: (f64, f64),
    pub x_scale: Scale,
    pub y_scale: Scale,
    pub key: PanelKey,
}

impl PanelGeometry {
    /// The pixel x of a data value, where the scale can place it.
    pub fn px(&self, value: f64) -> Option<f64> {
        let t = self.x_scale.transform().apply(value)?;
        let f = (t - self.x_domain.0) / (self.x_domain.1 - self.x_domain.0);
        Some(self.x + if self.x_scale.reversed() { 1.0 - f } else { f } * self.w)
    }

    pub fn py(&self, value: f64) -> Option<f64> {
        let t = self.y_scale.transform().apply(value)?;
        let f = (t - self.y_domain.0) / (self.y_domain.1 - self.y_domain.0);
        Some(self.y + if self.y_scale.reversed() { f } else { 1.0 - f } * self.h)
    }
}

/// Draws one versioned extension capability (issue #87): a downstream crate's own layer, drawn
/// through the renderer's layout, panels, clipping, theme and provenance. A figure that requires
/// the capability is refused by name where no drawer for it is given.
pub trait ExtensionDrawer {
    /// `<name>/v<N>`.
    fn capability(&self) -> &str;
    /// The elements for one panel, beneath the figure's layers.
    fn draw(
        &self,
        payload: &serde_json::Value,
        panel: &PanelGeometry,
        theme: &Theme,
    ) -> Result<Vec<Element>, String>;
}

const TICK: f64 = 4.0;

/// A scale's domain in transformed coordinates, padded.
#[derive(Debug, Clone, Copy)]
struct Domain {
    lo: f64,
    hi: f64,
}

impl Domain {
    fn span(&self) -> f64 {
        self.hi - self.lo
    }
}

/// One position channel's reading of a row: a transformed coordinate, or `None`.
fn coordinate(scale: &Scale, values: &ColumnValues, row: usize, vertical: bool) -> Option<f64> {
    match scale {
        Scale::Continuous { transform, .. } => {
            values.number_at(row).and_then(|v| transform.apply(v))
        }
        Scale::Discrete { levels, .. } => values
            .text_at(row)
            .and_then(|v| levels.iter().position(|l| l == v))
            .map(|i| {
                if vertical {
                    (levels.len() - 1 - i) as f64
                } else {
                    i as f64
                }
            }),
    }
}

struct Panel {
    key: PanelKey,
    /// Pixel rectangle of the data area.
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    xd: Domain,
    yd: Domain,
    show_x_labels: bool,
    show_y_labels: bool,
    strip: Vec<String>,
    row_strip: Option<String>,
    x_reverse: bool,
    y_reverse: bool,
}

impl Panel {
    fn px(&self, t: f64) -> f64 {
        let f = (t - self.xd.lo) / self.xd.span();
        self.x + if self.x_reverse { 1.0 - f } else { f } * self.w
    }

    fn py(&self, t: f64) -> f64 {
        // Up the page by default; a reversed scale runs down it.
        let f = (t - self.yd.lo) / self.yd.span();
        self.y + if self.y_reverse { f } else { 1.0 - f } * self.h
    }
}

/// How a layer is drawn: its role's style with the layer's own colour and shape where several
/// layers share a role.
#[derive(Debug, Clone)]
pub(crate) struct LayerStyle {
    color: String,
    shape: MarkerShape,
    dash: Dash,
    opacity: f64,
}

pub(crate) fn layer_styles(figure: &Figure, theme: &Theme) -> BTreeMap<String, LayerStyle> {
    // Counted apart for marks and for connected geometries (issue #327): a role's points and its
    // line are told apart by their geometry already, so each keeps the role's own colour (a
    // curve and the predictions at its records in one hue), and only a second layer of the
    // same role and kind moves to the next colour.
    let mut seen: BTreeMap<(SeriesRole, bool), usize> = BTreeMap::new();
    let mut named: BTreeMap<(SeriesRole, String), usize> = BTreeMap::new();
    let mut out = BTreeMap::new();
    let palette = &theme.palette.qualitative;
    for layer in &figure.layers {
        let source = layer
            .attached_to
            .as_ref()
            .and_then(|p| figure.layer(p))
            .unwrap_or(layer);
        if layer.attached_to.is_some() {
            continue;
        }
        let style = theme.role(source.role);
        // Layers with one name and role are one series (a facet's panels, a group's runs):
        // they share a style, as they share a legend entry.
        let k = match named.get(&(source.role, source.name.clone())) {
            Some(k) => *k,
            None => {
                let kind = (source.role, source.geom.is_connected());
                let k = *seen.entry(kind).or_default();
                seen.insert(kind, k + 1);
                named.insert((source.role, source.name.clone()), k);
                k
            }
        };
        let shape = if k == 0 {
            style.shape
        } else {
            const RING: [MarkerShape; 4] = [
                MarkerShape::FilledTriangle,
                MarkerShape::FilledSquare,
                MarkerShape::Disc,
                MarkerShape::FilledDiamond,
            ];
            match style.shape {
                MarkerShape::None => MarkerShape::None,
                _ => RING[(k - 1) % RING.len()],
            }
        };
        out.insert(
            layer.id.clone(),
            LayerStyle {
                color: palette[(style.color + k) % palette.len()].clone(),
                shape,
                dash: style.dash,
                // A region's `opacity` is its fill's; a mark's is its own.
                opacity: match source.opacity {
                    Some(o) if !source.geom.is_region() => o,
                    _ => style.opacity,
                },
            },
        );
    }
    for layer in &figure.layers {
        if let Some(parent) = &layer.attached_to {
            if let Some(style) = out.get(parent).cloned() {
                out.insert(layer.id.clone(), style);
            }
        }
    }
    out
}

/// The style of a group of a line or ribbon whose layer maps its fill: the group's level colour
/// on the layer's own dash and opacity. `None` without a mapped fill or a value for the group.
fn group_style(
    fills: &Fills,
    table: &DataTable,
    layer: &Layer,
    group: &[usize],
    style: &LayerStyle,
) -> Option<LayerStyle> {
    layer.mapping.fill.as_ref()?;
    let color = fills.color(table, layer, *group.first()?)?;
    Some(LayerStyle {
        color,
        ..style.clone()
    })
}

/// A row's position adjustment on x or y, in the scale's plotted coordinate (data units on a
/// linear scale, decades on a log scale, band widths on a discrete one); zero without one.
fn offset(table: &DataTable, layer: &Layer, row: usize, vertical: bool) -> f64 {
    let name = if vertical {
        &layer.mapping.y_offset
    } else {
        &layer.mapping.x_offset
    };
    name.as_ref()
        .and_then(|n| table.column(n))
        .and_then(|c| c.values.number_at(row))
        .unwrap_or(0.0)
}

/// The columns a layer reads for x and for y.
fn position_columns(layer: &Layer) -> (Vec<&String>, Vec<&String>) {
    let m = &layer.mapping;
    let xs = [&m.x, &m.xmin, &m.xmax, &m.xend]
        .into_iter()
        .flatten()
        .collect();
    let ys = [&m.y, &m.ymin, &m.ymax, &m.yend]
        .into_iter()
        .flatten()
        .collect();
    (xs, ys)
}

fn rows_in(figure: &Figure, table: &DataTable, panel: &PanelKey) -> Vec<usize> {
    (0..table.rows())
        .filter(|&r| figure.row_in_panel(table, r, panel))
        .collect()
}

/// The transformed range of everything mapped to one axis in `panels`, with the count of
/// values the transform cannot place, per layer.
fn data_range(
    figure: &Figure,
    panels: &[&PanelKey],
    vertical: bool,
    dropped: &mut BTreeMap<(String, String), usize>,
) -> Option<(f64, f64)> {
    let scale = if vertical { &figure.y } else { &figure.x };
    let mut range: Option<(f64, f64)> = None;
    let mut include = |v: f64| {
        range = Some(match range {
            None => (v, v),
            Some((a, b)) => (a.min(v), b.max(v)),
        });
    };
    for layer in &figure.layers {
        let Some(table) = layer.table.as_ref().and_then(|t| figure.table(t)) else {
            continue;
        };
        let (xs, ys) = position_columns(layer);
        let columns = if vertical { ys } else { xs };
        for panel in panels {
            for row in rows_in(figure, table, panel) {
                for name in &columns {
                    let Some(column) = table.column(name) else {
                        continue;
                    };
                    match coordinate(scale, &column.values, row, vertical) {
                        Some(t) => include(t + offset(table, layer, row, vertical)),
                        None => {
                            if column.values.number_at(row).is_some() {
                                *dropped
                                    .entry((layer.name.clone(), panel.describe()))
                                    .or_default() += 1;
                            }
                        }
                    }
                }
            }
        }
        // A tangent drawn at a declared factor of its components reaches its other end: the
        // tangent's own, through the transform's derivative at its base, never a mapped endpoint.
        if let Some((factor, back)) = signed_raw_reach(layer) {
            let m = &layer.mapping;
            let (at, along) = if vertical { (&m.y, &m.v) } else { (&m.x, &m.u) };
            let columns = (
                at.as_ref().and_then(|n| table.column(n)),
                along.as_ref().and_then(|n| table.column(n)),
            );
            if let (Some(at), Some(along)) = columns {
                for panel in panels {
                    for row in rows_in(figure, table, panel) {
                        let reach = (|| {
                            let value = at.values.number_at(row)?;
                            let t = scale.transform().apply(value)?;
                            let d = scale.transform().derivative(value)?;
                            let step = factor * d * along.values.number_at(row)?;
                            step.is_finite()
                                .then_some((t - back * step, t + (1.0 - back) * step))
                        })();
                        if let Some((a, b)) = reach {
                            include(a + offset(table, layer, row, vertical));
                            include(b + offset(table, layer, row, vertical));
                        }
                    }
                }
            }
        }
        // A bar or area reaches its baseline.
        if vertical {
            if let Geom::Bar { baseline, .. } | Geom::Area { baseline } = layer.geom {
                if let Some(t) = scale.transform().apply(baseline) {
                    include(t);
                }
            }
        }
    }
    range
}

/// The factor of a tangent layer drawn at `signed_raw` length, and the share of the arrow behind
/// its anchor; `None` for any other layer.
fn signed_raw_reach(layer: &Layer) -> Option<(f64, f64)> {
    let vector = layer.vector.as_ref()?;
    match (&vector.display.length, vector.kind) {
        (_, VectorKind::Displacement) => None,
        (VectorLength::SignedRaw { scale }, _) => Some((
            *scale,
            match vector.display.anchor {
                mantra_plot_spec::VectorAnchor::Tail => 0.0,
                mantra_plot_spec::VectorAnchor::Middle => 0.5,
                mantra_plot_spec::VectorAnchor::Tip => 1.0,
            },
        )),
        _ => None,
    }
}

fn domain(scale: &Scale, range: Option<(f64, f64)>) -> Domain {
    match scale {
        // The bands, widened to whatever offsets reach past them (a ridge's height).
        Scale::Discrete { levels, .. } => {
            let (lo, hi): (f64, f64) = (-0.6, levels.len().max(1) as f64 - 0.4);
            match range {
                Some((a, b)) => Domain {
                    lo: lo.min(a - 0.05),
                    hi: hi.max(b + 0.05),
                },
                None => Domain { lo, hi },
            }
        }
        Scale::Continuous {
            transform, limits, ..
        } => {
            let declared =
                limits.and_then(|[a, b]| Some((transform.apply(a)?, transform.apply(b)?)));
            let (lo, hi) = declared.or(range).unwrap_or((0.0, 1.0));
            if declared.is_some() {
                return Domain { lo, hi };
            }
            if hi - lo <= f64::EPSILON * lo.abs().max(1.0) {
                let pad = if lo == 0.0 { 1.0 } else { lo.abs() * 0.1 };
                return Domain {
                    lo: lo - pad,
                    hi: hi + pad,
                };
            }
            let pad = 0.05 * (hi - lo);
            Domain {
                lo: lo - pad,
                hi: hi + pad,
            }
        }
    }
}

/// Ticks for an axis `extent` pixels long: as many as fit, never fewer than two, so labels on a
/// narrow panel do not run into each other.
fn fitted_ticks(
    scale: &Scale,
    d: Domain,
    vertical: bool,
    extent: f64,
    size: f64,
    numbers: &NumberFormat,
) -> Vec<(f64, String)> {
    let mut target = if vertical {
        (extent / 40.0).clamp(2.0, 8.0) as usize
    } else {
        (extent / 70.0).clamp(2.0, 10.0) as usize
    };
    loop {
        let ticks = axis_ticks(scale, d, vertical, target, numbers);
        if matches!(scale, Scale::Discrete { .. }) || target <= 2 {
            return ticks;
        }
        let needed: f64 = if vertical {
            ticks.len() as f64 * size * 1.6
        } else {
            ticks
                .iter()
                .map(|(_, l)| text::width(l, size, false) + 10.0)
                .sum()
        };
        if needed <= extent {
            return ticks;
        }
        target -= 1;
    }
}

/// The ticks of a domain: (pixel-free transformed position, label).
fn axis_ticks(
    scale: &Scale,
    d: Domain,
    vertical: bool,
    target: usize,
    numbers: &NumberFormat,
) -> Vec<(f64, String)> {
    match scale {
        Scale::Discrete { levels, .. } => levels
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let t = if vertical {
                    (levels.len() - 1 - i) as f64
                } else {
                    i as f64
                };
                (t, l.clone())
            })
            .collect(),
        Scale::Continuous {
            transform, breaks, ..
        } => {
            let (lo, hi) = (transform.invert(d.lo), transform.invert(d.hi));
            let values = match breaks {
                Some(b) => b.clone(),
                None => ticks::ticks(*transform, lo.min(hi), lo.max(hi), target),
            };
            let step = match transform {
                Transform::Linear | Transform::Sqrt => {
                    (values.len() > 1).then(|| (values[1] - values[0]).abs())
                }
                Transform::Log10 => None,
            };
            let (places, shown): (Vec<f64>, Vec<f64>) = values
                .into_iter()
                .filter_map(|v| {
                    let t = transform.apply(v)?;
                    (t >= d.lo - 1e-9 * d.span() && t <= d.hi + 1e-9 * d.span()).then_some((t, v))
                })
                .unzip();
            let labels = ticks::labels(&shown, step, scale.numbers().unwrap_or(numbers));
            places.into_iter().zip(labels).collect()
        }
    }
}

fn axis_title(scale: &Scale) -> String {
    match scale.unit() {
        Some(unit) if !unit.is_empty() => format!("{} ({unit})", scale.label()),
        _ => scale.label().to_string(),
    }
}

fn dash_pixels(dash: Dash, width: f64) -> Vec<f64> {
    dash.pattern()
        .map(|p| p.iter().map(|d| d * width.max(1.0)).collect())
        .unwrap_or_default()
}

/// The path of a marker of `shape` centred at (x, y), and whether it is filled.
pub(crate) fn marker(shape: MarkerShape, x: f64, y: f64, size: f64) -> (String, bool) {
    let r = size / 2.0;
    let circle = |r: f64| {
        format!(
            "M {} {} a {r} {r} 0 1 0 {d} 0 a {r} {r} 0 1 0 -{d} 0 Z",
            num(x - r),
            num(y),
            r = num(r),
            d = num(2.0 * r)
        )
    };
    match shape {
        MarkerShape::Circle => (circle(r), false),
        MarkerShape::Disc | MarkerShape::None => (circle(r), true),
        MarkerShape::Ring => (format!("{} {}", circle(r), circle(r * 0.45)), false),
        MarkerShape::Triangle | MarkerShape::FilledTriangle => (
            polygon(&[(x, y - r * 1.1), (x + r, y + r * 0.8), (x - r, y + r * 0.8)]),
            shape == MarkerShape::FilledTriangle,
        ),
        MarkerShape::Square | MarkerShape::FilledSquare => {
            let s = r * 0.85;
            (
                polygon(&[
                    (x - s, y - s),
                    (x + s, y - s),
                    (x + s, y + s),
                    (x - s, y + s),
                ]),
                shape == MarkerShape::FilledSquare,
            )
        }
        MarkerShape::Diamond | MarkerShape::FilledDiamond => (
            polygon(&[(x, y - r * 1.15), (x + r, y), (x, y + r * 1.15), (x - r, y)]),
            shape == MarkerShape::FilledDiamond,
        ),
        MarkerShape::Cross => {
            let s = r * 0.8;
            (
                format!(
                    "{} {}",
                    polyline(&[(x - s, y - s), (x + s, y + s)]),
                    polyline(&[(x - s, y + s), (x + s, y - s)])
                ),
                false,
            )
        }
        MarkerShape::Plus => (
            format!(
                "{} {}",
                polyline(&[(x - r, y), (x + r, y)]),
                polyline(&[(x, y - r), (x, y + r)])
            ),
            false,
        ),
        MarkerShape::Arrow => (
            format!(
                "{} {}",
                polyline(&[(x, y + r * 1.3), (x, y - r * 1.3)]),
                polyline(&[
                    (x - r * 0.6, y - r * 0.6),
                    (x, y - r * 1.3),
                    (x + r * 0.6, y - r * 0.6)
                ])
            ),
            false,
        ),
    }
}

fn mark_element(
    style: &LayerStyle,
    shape: MarkerShape,
    x: f64,
    y: f64,
    size: f64,
    width: f64,
    row: Option<usize>,
) -> Element {
    let (d, filled) = marker(shape, x, y, size);
    Element::Path {
        d,
        fill: filled.then(|| Fill {
            color: style.color.clone(),
            opacity: style.opacity,
        }),
        stroke: (!filled).then(|| Stroke {
            color: style.color.clone(),
            width,
            dash: Vec::new(),
            opacity: style.opacity,
        }),
        data: row
            .map(|r| vec![("row".to_string(), r.to_string())])
            .unwrap_or_default(),
    }
}

/// A whisker from `a` to `b` with short caps across it.
/// The ink edge of a stroke or mark coloured by a value (issue #360), the one rule for every such
/// stroke: a continuous palette's end, and a diverging palette's middle, are near the panel's
/// colour, so a line or step coloured on a continuous scale is drawn over an ink casing in the
/// theme's axis colour, which every built-in theme holds at 3:1 or more against its panel. Regions
/// coloured by value are fills (a pale cell is a low value, and the colour bar is outlined) and
/// text over a fill takes the contrasting ink; the qualitative palette, held at 3:1 against the
/// background, needs no casing.
fn value_casing(theme: &Theme, points: &[(f64, f64)], data_width: f64) -> Element {
    Element::Path {
        d: polyline(points),
        fill: None,
        stroke: Some(Stroke {
            opacity: 0.55,
            ..Stroke::solid(&theme.colors.axis, data_width + 0.8)
        }),
        data: vec![("casing".into(), "true".into())],
    }
}

/// The ink outline of a mark coloured by a value, on any fill scale (see [`value_casing`]): drawn
/// over the mark as a ring of its size, so a pale mark keeps its edge.
fn value_outline(theme: &Theme, x: f64, y: f64, size: f64) -> Element {
    let (d, _) = marker(MarkerShape::Circle, x, y, size);
    Element::Path {
        d,
        fill: None,
        stroke: Some(Stroke::solid(&theme.colors.axis, 0.8)),
        data: Vec::new(),
    }
}

/// Whether a vector layer is drawn in the theme's text ink with a halo in the panel's colour
/// (issue #363): an arrow coloured by its role, drawn over a view coloured by a continuous value
/// scale (a field, tiles or isolines). A role's hue can be the palette's own (the estimate blue on
/// a sequential palette of blues), and no hue stands on every colour of every palette; the darkest
/// ink edged in the panel's colour does. An arrow coloured by a value keeps its ink casing
/// ([`value_casing`]).
fn vector_ink(figure: &Figure, layer: &Layer) -> bool {
    layer.geom == Geom::Vector
        && layer.mapping.fill.is_none()
        && matches!(figure.fill, Some(ColorScale::Continuous { .. }))
}

/// How a layer lifted onto a surface is drawn in its scene, by the rules its 2-D layer is: its
/// role's colour and mark, dashed where its rows are not qualified, an arrow inked with a halo
/// over a surface coloured by value ([`vector_ink`]).
pub(crate) fn glyph_style(
    figure: &Figure,
    theme: &Theme,
    styles: &BTreeMap<String, LayerStyle>,
    layer: &Layer,
) -> crate::surface::GlyphStyle {
    let style = styles.get(&layer.id).cloned().unwrap_or(LayerStyle {
        color: theme.colors.text.clone(),
        shape: MarkerShape::Disc,
        dash: Dash::Solid,
        opacity: 1.0,
    });
    let vector = layer.geom == Geom::Vector;
    let inked = vector_ink(figure, layer);
    let width = if vector {
        theme.lines.data
    } else {
        theme.lines.interval
    };
    let dash = match layer.vector.as_ref().map(|v| &v.qualification) {
        Some(Qualification::Qualified) | None => style.dash,
        Some(_) => Dash::Dashed,
    };
    crate::surface::GlyphStyle {
        color: if inked {
            theme.colors.text.clone()
        } else {
            style.color.clone()
        },
        inked,
        width,
        dash: if vector {
            dash_pixels(dash, width)
        } else {
            Vec::new()
        },
        opacity: style.opacity,
        shape: if style.shape == MarkerShape::None {
            MarkerShape::Disc
        } else {
            style.shape
        },
        size: theme.spacing.marker_size,
    }
}

/// The halo under an inked arrow's shaft (see [`vector_ink`]).
fn vector_halo(theme: &Theme, points: &[(f64, f64)], data_width: f64) -> Element {
    Element::Path {
        d: polyline(points),
        fill: None,
        stroke: Some(Stroke {
            opacity: 0.85,
            ..Stroke::solid(&theme.colors.panel, data_width + 2.4)
        }),
        data: vec![("halo".into(), "true".into())],
    }
}

fn whisker(a: (f64, f64), b: (f64, f64), cap: f64) -> String {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let length = (dx * dx + dy * dy).sqrt();
    let mut d = polyline(&[a, b]);
    if length > 0.0 {
        let (nx, ny) = (-dy / length * cap, dx / length * cap);
        d.push(' ');
        d.push_str(&polyline(&[(a.0 - nx, a.1 - ny), (a.0 + nx, a.1 + ny)]));
        d.push(' ');
        d.push_str(&polyline(&[(b.0 - nx, b.1 - ny), (b.0 + nx, b.1 + ny)]));
    }
    d
}

struct LayerReader<'a> {
    figure: &'a Figure,
    table: &'a DataTable,
    layer: &'a Layer,
    rows: Vec<usize>,
}

impl LayerReader<'_> {
    fn get(&self, name: &Option<String>, row: usize, vertical: bool) -> Option<f64> {
        let column = self.table.column(name.as_ref()?)?;
        let scale = if vertical {
            &self.figure.y
        } else {
            &self.figure.x
        };
        coordinate(scale, &column.values, row, vertical)
            .map(|t| t + offset(self.table, self.layer, row, vertical))
    }

    fn groups(&self) -> Vec<Vec<usize>> {
        let Some(column) = self
            .layer
            .mapping
            .group
            .as_ref()
            .and_then(|g| self.table.column(g))
        else {
            return vec![self.rows.clone()];
        };
        // In first-appearance order; indexed, since a tiled layer has a group per piece.
        let mut out: Vec<Vec<usize>> = Vec::new();
        let mut index: std::collections::HashMap<Option<&str>, usize> =
            std::collections::HashMap::new();
        for &r in &self.rows {
            let key = column.values.text_at(r);
            match index.get(&key) {
                Some(&g) => out[g].push(r),
                None => {
                    index.insert(key, out.len());
                    out.push(vec![r]);
                }
            }
        }
        out
    }
}

/// Consecutive runs of rows that all have a position: a missing value breaks a line, never
/// joins across it.
fn runs<T>(rows: &[usize], mut at: impl FnMut(usize) -> Option<T>) -> Vec<Vec<T>> {
    let mut out = Vec::new();
    let mut run = Vec::new();
    for &r in rows {
        match at(r) {
            Some(p) => run.push(p),
            None => {
                if !run.is_empty() {
                    out.push(std::mem::take(&mut run));
                }
            }
        }
    }
    if !run.is_empty() {
        out.push(run);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn draw_layer(
    figure: &Figure,
    theme: &Theme,
    panel: &Panel,
    layer: &Layer,
    style: &LayerStyle,
    fills: &Fills,
    notes: &mut Vec<String>,
    glyphs: &mut Vec<GlyphOutcome>,
) -> Option<Element> {
    let size = theme.spacing.marker_size;
    let data_width = theme.lines.data;
    let mut children = Vec::new();
    let stroke = |width: f64, dash: Dash| Stroke {
        color: style.color.clone(),
        width,
        dash: dash_pixels(dash, width),
        opacity: style.opacity,
    };
    if let Geom::Reference {
        line: ReferenceLine::VerticalBand { from, to },
    } = &layer.geom
    {
        let xs = &figure.x;
        let ends = match (xs.transform().apply(*from), xs.transform().apply(*to)) {
            (Some(a), Some(b)) if matches!(xs, Scale::Continuous { .. }) => Some((
                panel.px(a).clamp(panel.x, panel.x + panel.w),
                panel.px(b).clamp(panel.x, panel.x + panel.w),
            )),
            _ => None,
        };
        let Some((a, b)) = ends.filter(|(a, b)| (a - b).abs() > 0.0) else {
            notes.push(format!("{}: the band is outside the scale", layer.name));
            return None;
        };
        return Some(Element::Rect {
            x: a.min(b),
            y: panel.y,
            w: (a - b).abs(),
            h: panel.h,
            fill: Some(Fill {
                color: style.color.clone(),
                opacity: layer.opacity.unwrap_or(0.12),
            }),
            stroke: None,
            data: vec![("band".into(), format!("{from}-{to}"))],
        });
    }
    if let Geom::Reference { line } = &layer.geom {
        let (xs, ys) = (&figure.x, &figure.y);
        let points: Vec<(f64, f64)> = match line {
            ReferenceLine::Horizontal { y } => match ys.transform().apply(*y) {
                Some(t) if matches!(ys, Scale::Continuous { .. }) => {
                    vec![(panel.x, panel.py(t)), (panel.x + panel.w, panel.py(t))]
                }
                _ => Vec::new(),
            },
            ReferenceLine::Vertical { x } => match xs.transform().apply(*x) {
                Some(t) if matches!(xs, Scale::Continuous { .. }) => {
                    vec![(panel.px(t), panel.y), (panel.px(t), panel.y + panel.h)]
                }
                _ => Vec::new(),
            },
            ReferenceLine::VerticalBand { .. } => unreachable!("drawn above"),
            ReferenceLine::Identity | ReferenceLine::Line { .. } => {
                let (intercept, slope) = match line {
                    ReferenceLine::Line { intercept, slope } => (*intercept, *slope),
                    _ => (0.0, 1.0),
                };
                let (a, b) = (
                    xs.transform().invert(panel.xd.lo),
                    xs.transform().invert(panel.xd.hi),
                );
                (0..=64)
                    .filter_map(|i| {
                        let x = a + (b - a) * i as f64 / 64.0;
                        let tx = xs.transform().apply(x)?;
                        let ty = ys.transform().apply(intercept + slope * x)?;
                        Some((panel.px(tx), panel.py(ty)))
                    })
                    .collect()
            }
        };
        if points.len() < 2 {
            notes.push(format!(
                "{}: the reference line is outside the scale",
                layer.name
            ));
            return None;
        }
        return Some(Element::Path {
            d: polyline(&points),
            fill: None,
            stroke: Some(stroke(theme.lines.reference, style.dash)),
            data: Vec::new(),
        });
    }
    let table = figure.table(layer.table.as_ref()?)?;
    let reader = LayerReader {
        figure,
        table,
        layer,
        rows: rows_in(figure, table, &panel.key),
    };
    let m = &layer.mapping;
    let xy = |r: usize| -> Option<(f64, f64)> {
        Some((
            panel.px(reader.get(&m.x, r, false)?),
            panel.py(reader.get(&m.y, r, true)?),
        ))
    };
    let interval_ends = |r: usize| -> Option<((f64, f64), (f64, f64))> {
        if !m.has_interval() {
            return None;
        }
        let any = [
            (&m.xmin, false),
            (&m.xmax, false),
            (&m.ymin, true),
            (&m.ymax, true),
        ]
        .iter()
        .any(|(c, vertical)| c.is_some() && reader.get(c, r, *vertical).is_some());
        if !any {
            return None;
        }
        let x0 = if m.xmin.is_some() {
            reader.get(&m.xmin, r, false)
        } else {
            reader.get(&m.x, r, false)
        }?;
        let x1 = if m.xmax.is_some() {
            reader.get(&m.xmax, r, false)
        } else {
            reader.get(&m.x, r, false)
        }?;
        let y0 = if m.ymin.is_some() {
            reader.get(&m.ymin, r, true)
        } else {
            reader.get(&m.y, r, true)
        }?;
        let y1 = if m.ymax.is_some() {
            reader.get(&m.ymax, r, true)
        } else {
            reader.get(&m.y, r, true)
        }?;
        Some(((panel.px(x0), panel.py(y0)), (panel.px(x1), panel.py(y1))))
    };
    // A whisker the source did not qualify is dashed on the mark itself, not only in the notes.
    let whisker_dash = match layer.interval.as_ref().map(|i| &i.qualification) {
        Some(Qualification::Qualified) | None => Dash::Solid,
        Some(_) => Dash::Dashed,
    };
    let shape = if style.shape == MarkerShape::None {
        MarkerShape::Disc
    } else {
        style.shape
    };
    match &layer.geom {
        Geom::Point => {
            for &r in &reader.rows {
                if let Some((a, b)) = interval_ends(r) {
                    children.push(Element::Path {
                        d: whisker(a, b, size * 0.45),
                        fill: None,
                        stroke: Some(stroke(theme.lines.interval, whisker_dash)),
                        data: vec![
                            ("row".into(), r.to_string()),
                            ("part".into(), "interval".into()),
                        ],
                    });
                }
                if let Some((x, y)) = xy(r) {
                    let filled = fills.color(table, layer, r).map(|color| LayerStyle {
                        color,
                        ..style.clone()
                    });
                    children.push(mark_element(
                        filled.as_ref().unwrap_or(style),
                        shape,
                        x,
                        y,
                        size,
                        theme.lines.interval,
                        Some(r),
                    ));
                    if filled.is_some() {
                        children.push(value_outline(theme, x, y, size));
                    }
                }
            }
        }
        Geom::ErrorBar => {
            for &r in &reader.rows {
                if let Some((a, b)) = interval_ends(r) {
                    children.push(Element::Path {
                        d: whisker(a, b, size * 0.45),
                        fill: None,
                        stroke: Some(stroke(theme.lines.interval, whisker_dash)),
                        data: vec![
                            ("row".into(), r.to_string()),
                            ("part".into(), "interval".into()),
                        ],
                    });
                }
            }
        }
        Geom::Line | Geom::Step { .. } => {
            for group in reader.groups() {
                // A group with a mapped fill is drawn in its level's colour (overlaid strata).
                let grouped = group_style(fills, table, layer, &group, style);
                let style = grouped.as_ref().unwrap_or(style);
                let stroke = |width: f64, dash: Dash| Stroke {
                    color: style.color.clone(),
                    width,
                    dash: dash_pixels(dash, width),
                    opacity: style.opacity,
                };
                for run in runs(&group, xy) {
                    let points = match &layer.geom {
                        Geom::Step { direction } => {
                            let mut stepped = Vec::new();
                            for (i, p) in run.iter().enumerate() {
                                if i > 0 {
                                    let q = run[i - 1];
                                    stepped.push(match direction {
                                        StepDirection::Hv => (p.0, q.1),
                                        StepDirection::Vh => (q.0, p.1),
                                    });
                                }
                                stepped.push(*p);
                            }
                            stepped
                        }
                        _ => run,
                    };
                    let cased = grouped.is_some()
                        && matches!(
                            fills.scale(),
                            Some(mantra_plot_spec::ColorScale::Continuous { .. })
                        );
                    if points.len() == 1 {
                        // A run of one point is a dot in the line's colour, outlined as a mark
                        // coloured by value is.
                        children.push(mark_element(
                            style,
                            MarkerShape::Disc,
                            points[0].0,
                            points[0].1,
                            size * 0.5,
                            data_width,
                            None,
                        ));
                        if cased {
                            children.push(value_outline(
                                theme,
                                points[0].0,
                                points[0].1,
                                size * 0.5,
                            ));
                        }
                    } else {
                        if cased {
                            children.push(value_casing(theme, &points, data_width));
                        }
                        children.push(Element::Path {
                            d: polyline(&points),
                            fill: None,
                            stroke: Some(stroke(data_width, style.dash)),
                            data: Vec::new(),
                        });
                    }
                }
            }
        }
        Geom::Area { baseline } => {
            let base = figure
                .y
                .transform()
                .apply(*baseline)
                .map(|t| panel.py(t))
                .unwrap_or(panel.y + panel.h);
            for group in reader.groups() {
                for run in runs(&group, xy) {
                    let mut points = run.clone();
                    points.push((run[run.len() - 1].0, base));
                    points.push((run[0].0, base));
                    children.push(Element::Path {
                        d: polygon(&points),
                        fill: Some(Fill {
                            color: style.color.clone(),
                            opacity: layer.opacity.unwrap_or(theme.interval_opacity),
                        }),
                        stroke: None,
                        data: Vec::new(),
                    });
                    children.push(Element::Path {
                        d: polyline(&run),
                        fill: None,
                        stroke: Some(stroke(data_width, style.dash)),
                        data: Vec::new(),
                    });
                }
            }
        }
        Geom::Ribbon => {
            for group in reader.groups() {
                let grouped = group_style(fills, table, layer, &group, style);
                let style = grouped.as_ref().unwrap_or(style);
                let edges = |r: usize| {
                    let x = panel.px(reader.get(&m.x, r, false)?);
                    Some((
                        x,
                        panel.py(reader.get(&m.ymin, r, true)?),
                        panel.py(reader.get(&m.ymax, r, true)?),
                    ))
                };
                for run in runs(&group, edges) {
                    let mut points: Vec<(f64, f64)> = run.iter().map(|p| (p.0, p.1)).collect();
                    points.extend(run.iter().rev().map(|p| (p.0, p.2)));
                    children.push(Element::Path {
                        d: polygon(&points),
                        fill: Some(Fill {
                            color: style.color.clone(),
                            opacity: layer.opacity.unwrap_or(theme.interval_opacity),
                        }),
                        stroke: None,
                        data: Vec::new(),
                    });
                }
            }
        }
        Geom::Bar { baseline, width } => {
            let base = figure
                .y
                .transform()
                .apply(*baseline)
                .map(|t| panel.py(t))
                .unwrap_or(panel.y + panel.h);
            let mut xs: Vec<f64> = reader
                .rows
                .iter()
                .filter_map(|&r| xy(r).map(|p| p.0))
                .collect();
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            xs.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
            let spacing = xs
                .windows(2)
                .map(|w| w[1] - w[0])
                .fold(f64::INFINITY, f64::min);
            let pixel_width = match (width, &figure.x) {
                (
                    Some(w),
                    Scale::Continuous {
                        transform: Transform::Linear,
                        ..
                    },
                ) => w / panel.xd.span() * panel.w,
                _ if matches!(figure.x, Scale::Discrete { .. }) => 0.7 * panel.w / panel.xd.span(),
                _ if spacing.is_finite() => 0.8 * spacing,
                _ => (panel.w * 0.1).min(24.0),
            };
            for &r in &reader.rows {
                if let Some((x, y)) = xy(r) {
                    children.push(Element::Rect {
                        x: x - pixel_width / 2.0,
                        y: y.min(base),
                        w: pixel_width,
                        h: (y - base).abs(),
                        fill: Some(Fill {
                            color: fills
                                .color(table, layer, r)
                                .unwrap_or_else(|| style.color.clone()),
                            opacity: layer.opacity.unwrap_or(0.75 * style.opacity),
                        }),
                        stroke: Some(stroke(theme.lines.axis * 0.8, Dash::Solid)),
                        data: vec![("row".into(), r.to_string())],
                    });
                }
            }
        }
        Geom::Tick => {
            for &r in &reader.rows {
                if let Some((x, y)) = xy(r) {
                    let (d, _) = if style.shape == MarkerShape::Arrow {
                        marker(MarkerShape::Arrow, x, y, size * 1.4)
                    } else {
                        (polyline(&[(x, y - size), (x, y + size)]), false)
                    };
                    children.push(Element::Path {
                        d,
                        fill: None,
                        stroke: Some(stroke(theme.lines.data, Dash::Solid)),
                        data: vec![("row".into(), r.to_string())],
                    });
                }
            }
        }
        Geom::Rect => {
            for &r in &reader.rows {
                // A value outside the limits under a `clip` rule is left unfilled.
                if fills.row_clipped(table, layer, r) {
                    continue;
                }
                let corners = (|| {
                    Some((
                        panel.px(reader.get(&m.xmin, r, false)?),
                        panel.px(reader.get(&m.xmax, r, false)?),
                        panel.py(reader.get(&m.ymin, r, true)?),
                        panel.py(reader.get(&m.ymax, r, true)?),
                    ))
                })();
                if let Some((x0, x1, y0, y1)) = corners {
                    children.push(Element::Rect {
                        x: x0.min(x1),
                        y: y0.min(y1),
                        w: (x1 - x0).abs(),
                        h: (y1 - y0).abs(),
                        fill: Some(match fills.color(table, layer, r) {
                            // A tile's colour is its value: drawn opaque, without an outline.
                            Some(color) => Fill {
                                color,
                                opacity: 1.0,
                            },
                            None => Fill {
                                color: style.color.clone(),
                                opacity: layer.opacity.unwrap_or(0.6 * style.opacity),
                            },
                        }),
                        stroke: layer
                            .mapping
                            .fill
                            .is_none()
                            .then(|| stroke(theme.lines.axis * 0.8, Dash::Solid)),
                        data: vec![("row".into(), r.to_string())],
                    });
                }
            }
        }
        Geom::Segment => {
            for &r in &reader.rows {
                let ends = (|| {
                    Some((
                        xy(r)?,
                        (
                            panel.px(reader.get(&m.xend, r, false)?),
                            panel.py(reader.get(&m.yend, r, true)?),
                        ),
                    ))
                })();
                if let Some((a, b)) = ends {
                    children.push(Element::Path {
                        d: polyline(&[a, b]),
                        fill: None,
                        stroke: Some(stroke(data_width, style.dash)),
                        data: vec![("row".into(), r.to_string())],
                    });
                }
            }
        }
        Geom::Text => {
            let labels = m.label.as_ref().and_then(|l| table.column(l));
            for &r in &reader.rows {
                if let (Some((x, y)), Some(label)) =
                    (xy(r), labels.and_then(|c| c.values.text_at(r)))
                {
                    // Text over a fill (a tile's value) takes whichever of black and white
                    // contrasts more with the fill; other text is the theme's text colour.
                    let color = match fills.color(table, layer, r) {
                        Some(fill) => contrasting_ink(&fill),
                        None => theme.colors.text.clone(),
                    };
                    children.push(Element::Text {
                        x,
                        y: y + text::ascent(theme.typography.note) * 0.35,
                        text: label.to_string(),
                        size: theme.typography.note,
                        // Text moved beside its point by an offset reads away from it.
                        anchor: match offset(table, layer, r, false) {
                            o if o > 0.0 => Anchor::Start,
                            o if o < 0.0 => Anchor::End,
                            _ => Anchor::Middle,
                        },
                        bold: false,
                        color,
                        opacity: style.opacity,
                        rotate: 0.0,
                    });
                }
            }
        }
        Geom::Polygon if layer.tiled => {
            // The pieces of one fill are drawn as one path: their shared edges, traversed in
            // opposite directions, leave no seam.
            let mut paths: Vec<(String, String, usize)> = Vec::new();
            for group in reader.groups() {
                let Some(&first) = group.first() else {
                    continue;
                };
                let Some(color) = fills.color(table, layer, first) else {
                    continue;
                };
                for run in runs(&group, xy) {
                    if run.len() < 3 {
                        continue;
                    }
                    let d = polygon(&run);
                    match paths.iter_mut().find(|(c, _, _)| *c == color) {
                        Some((_, path, count)) => {
                            path.push(' ');
                            path.push_str(&d);
                            *count += 1;
                        }
                        None => paths.push((color.clone(), d, 1)),
                    }
                }
            }
            for (color, d, count) in paths {
                children.push(Element::Path {
                    d,
                    fill: Some(Fill {
                        color: color.clone(),
                        opacity: layer.opacity.unwrap_or(1.0),
                    }),
                    stroke: None,
                    data: vec![("fill".into(), color), ("pieces".into(), count.to_string())],
                });
            }
        }
        Geom::Field { strip_height, .. } => {
            children.extend(draw_field(
                figure,
                panel,
                layer,
                table,
                &reader.rows,
                *strip_height,
                fills,
                notes,
            ));
        }
        Geom::Polygon => {
            for group in reader.groups() {
                if group
                    .first()
                    .is_some_and(|&r| fills.row_clipped(table, layer, r))
                {
                    continue;
                }
                // A mapped fill with no value for the region leaves it unfilled: no colour stands
                // for a value that is not there.
                let fill = match (&layer.mapping.fill, group.first()) {
                    (Some(_), Some(&r)) => fills.color(table, layer, r).map(|color| Fill {
                        color,
                        opacity: layer.opacity.unwrap_or(0.85),
                    }),
                    _ => Some(Fill {
                        color: style.color.clone(),
                        opacity: layer.opacity.unwrap_or(theme.interval_opacity.max(0.3)),
                    }),
                };
                for run in runs(&group, xy) {
                    if run.len() < 3 {
                        continue;
                    }
                    // An occluding region is painted with the panel's colour and outlined in
                    // its own: later regions hide earlier ones, every outline stays readable.
                    let (region_fill, region_stroke) = if layer.occlude {
                        let outline = fill
                            .as_ref()
                            .map(|f| f.color.clone())
                            .unwrap_or_else(|| style.color.clone());
                        (
                            Some(Fill::solid(&theme.colors.panel)),
                            Some(Stroke::solid(&outline, theme.lines.data * 0.8)),
                        )
                    } else {
                        (fill.clone(), Some(stroke(theme.lines.axis, Dash::Solid)))
                    };
                    children.push(Element::Path {
                        d: polygon(&run),
                        fill: region_fill,
                        stroke: region_stroke,
                        data: Vec::new(),
                    });
                }
            }
        }
        Geom::Vector => {
            // Validation holds the declaration to the geometry.
            let vector = layer.vector.as_ref()?;
            // A unit of each plotted coordinate in pixels: the panel's maps are affine.
            let unit = (panel.px(1.0) - panel.px(0.0), panel.py(1.0) - panel.py(0.0));
            let number = |name: &Option<String>, r: usize| {
                table
                    .column(name.as_ref()?)
                    .and_then(|c| c.values.number_at(r))
            };
            let ids = m.id.as_ref().and_then(|c| table.column(c));
            let headed = vector.display.head == VectorHead::Arrow;
            // An arrow coloured by a value keeps an ink edge (issue #360); one coloured by its
            // role over a view coloured by a value is drawn in ink with a halo (issue #363).
            let inked = vector_ink(figure, layer);
            let cased = matches!(figure.fill, Some(ColorScale::Continuous { .. })) && !inked;
            let dash = match vector.qualification {
                Qualification::Qualified => style.dash,
                _ => Dash::Dashed,
            };
            let mut counts: BTreeMap<GlyphDisplay, usize> = BTreeMap::new();
            for &r in &reader.rows {
                // The pixel vector: a displacement's by its two ends, a tangent's by the
                // derivative of each axis's transform at its base.
                let placed = (|| {
                    let base = xy(r)?;
                    let p = if vector.kind == VectorKind::Displacement {
                        let end = (
                            panel.px(reader.get(&m.xend, r, false)?),
                            panel.py(reader.get(&m.yend, r, true)?),
                        );
                        (end.0 - base.0, end.1 - base.1)
                    } else {
                        let (u, v) = (number(&m.u, r)?, number(&m.v, r)?);
                        if u == 0.0 && v == 0.0 {
                            return Some((base, None));
                        }
                        (
                            unit.0 * figure.x.transform().derivative(number(&m.x, r)?)? * u,
                            unit.1 * figure.y.transform().derivative(number(&m.y, r)?)? * v,
                        )
                    };
                    (p.0.is_finite() && p.1.is_finite()).then_some((base, Some(p)))
                })();
                let mut outcome = GlyphDisplay::NotPlaced;
                if let Some((base, p)) = placed {
                    outcome = GlyphDisplay::ZeroVector;
                    if let Some(p) = p.filter(|p| *p != (0.0, 0.0)) {
                        let length = (p.0 * p.0 + p.1 * p.1).sqrt();
                        let p = match vector.display.length {
                            VectorLength::SignedRaw { scale } => (scale * p.0, scale * p.1),
                            VectorLength::DirectionOnly { length_px }
                            | VectorLength::FixedLength { length_px } => {
                                (length_px * p.0 / length, length_px * p.1 / length)
                            }
                        };
                        let [tail, tip] = crate::arrow::ends(base, p, vector.display.anchor);
                        let drawn = (p.0 * p.0 + p.1 * p.1).sqrt();
                        outcome = if !(drawn.is_finite() && drawn >= crate::arrow::SHORTEST_DRAWN) {
                            GlyphDisplay::ZeroPixels
                        } else {
                            crate::arrow::view(tail, tip, (panel.x, panel.y, panel.w, panel.h))
                        };
                        if matches!(outcome, GlyphDisplay::Drawn | GlyphDisplay::Clipped) {
                            let arrow =
                                crate::arrow::arrow_v1(tail, tip, vector.display.head_px, headed);
                            let color = fills.color(table, layer, r).unwrap_or_else(|| {
                                if inked {
                                    theme.colors.text.clone()
                                } else {
                                    style.color.clone()
                                }
                            });
                            let mut parts = Vec::new();
                            if cased {
                                parts.push(value_casing(theme, &[tail, tip], data_width));
                            }
                            if inked {
                                parts.push(vector_halo(theme, &[tail, tip], data_width));
                            }
                            if let Some(shaft) = arrow.shaft {
                                parts.push(Element::Path {
                                    d: polyline(&shaft),
                                    fill: None,
                                    stroke: Some(Stroke {
                                        color: color.clone(),
                                        ..stroke(data_width, dash)
                                    }),
                                    data: vec![("part".into(), "shaft".into())],
                                });
                            }
                            if let Some(head) = arrow.head {
                                parts.push(Element::Path {
                                    d: polygon(&head),
                                    fill: Some(Fill {
                                        color,
                                        opacity: style.opacity,
                                    }),
                                    stroke: if cased {
                                        Some(Stroke::solid(&theme.colors.axis, 0.8))
                                    } else if inked {
                                        Some(Stroke {
                                            opacity: 0.85,
                                            ..Stroke::solid(&theme.colors.panel, 1.2)
                                        })
                                    } else {
                                        None
                                    },
                                    data: vec![("part".into(), "head".into())],
                                });
                            }
                            let mut data = vec![("row".into(), r.to_string())];
                            if let Some(id) = ids.and_then(|c| c.values.text_at(r)) {
                                data.push(("id".into(), id.to_string()));
                            }
                            data.push(("outcome".into(), outcome.name().to_string()));
                            children.push(Element::Group {
                                id: None,
                                class: Some("vector".into()),
                                title: None,
                                clip: None,
                                data,
                                children: parts,
                            });
                        }
                    }
                }
                *counts.entry(outcome).or_default() += 1;
                glyphs.push(GlyphOutcome {
                    layer: layer.id.clone(),
                    panel: (!panel.key.0.is_empty()).then(|| panel.key.describe()),
                    row: r,
                    id: ids
                        .and_then(|c| c.values.text_at(r))
                        .map(ToString::to_string),
                    outcome,
                });
            }
            let total = reader.rows.len();
            for (outcome, words) in [
                (GlyphDisplay::Clipped, "cut by the panel's edge"),
                (GlyphDisplay::OutsideView, "outside the panel"),
                (GlyphDisplay::ZeroPixels, "too short to draw"),
                (
                    GlyphDisplay::ZeroVector,
                    "exactly zero, with no direction to draw",
                ),
                (GlyphDisplay::NotPlaced, "not placed by the scales"),
            ] {
                if let Some(n) = counts.get(&outcome) {
                    notes.push(format!("{}: {n} of {total} vectors {words}", layer.name));
                }
            }
        }
        // A surface is drawn by its scene (`crate::surface`), never as a 2-D layer.
        Geom::Surface => return None,
        Geom::Reference { .. } => unreachable!("drawn above"),
    }
    if layer.geom.is_region() {
        set_region_opacity(&mut children, layer);
    }
    Some(Element::Group {
        id: Some(format!("layer-{}-{}", layer.id, panel_slug(&panel.key))),
        class: Some(format!("layer role-{}", role_slug(layer.role))),
        title: Some(layer.name.clone()),
        clip: None,
        data: vec![
            ("layer".into(), layer.id.clone()),
            ("table".into(), table.id.clone()),
        ],
        children,
    })
}

/// A field (`Geom::Field`, `bilinear_v1`) drawn in horizontal strips `strip_height` pixels high
/// from the top of the grid down: each strip is evaluated on its centre line, where the bilinear
/// interpolant is linear in x within each cell, and filled by a gradient with a stop at every
/// cell edge and wherever the colour's piecewise-linear course bends (a palette stop, the
/// midpoint, a limit), so it is exact along the line. A strip overlaps the next by half a pixel,
/// which the next covers, so no seam shows; a cell with a vertex without a value breaks the
/// strip, and nothing is drawn outside the grid.
#[allow(clippy::too_many_arguments)]
fn draw_field(
    figure: &Figure,
    panel: &Panel,
    layer: &Layer,
    table: &DataTable,
    rows: &[usize],
    strip_height: f64,
    fills: &Fills,
    notes: &mut Vec<String>,
) -> Vec<Element> {
    let m = &layer.mapping;
    let column = |name: &Option<String>| name.as_ref().and_then(|n| table.column(n));
    let (Some(xc), Some(yc), Some(fc)) = (column(&m.x), column(&m.y), column(&m.fill)) else {
        return Vec::new();
    };
    let mut xs: Vec<f64> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    let mut vertices = Vec::new();
    for &r in rows {
        let (Some(x), Some(y)) = (xc.values.number_at(r), yc.values.number_at(r)) else {
            continue;
        };
        xs.push(x);
        ys.push(y);
        vertices.push((x, y, fc.values.number_at(r)));
    }
    let distinct = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.dedup();
        v
    };
    let (xs, ys) = (distinct(xs), distinct(ys));
    let (nx, ny) = (xs.len(), ys.len());
    if nx < 2 || ny < 2 || vertices.len() != nx * ny {
        notes.push(format!(
            "{}: not a complete rectilinear grid in this panel: not drawn",
            layer.name
        ));
        return Vec::new();
    }
    let mut w: Vec<Option<f64>> = vec![None; nx * ny];
    for (x, y, value) in &vertices {
        let i = xs.partition_point(|a| a < x);
        let j = ys.partition_point(|a| a < y);
        w[j * nx + i] = value.and_then(|v| fills.transform().apply(v));
    }
    let place = |scale: &Scale, v: f64, vertical: bool| -> Option<f64> {
        let t = scale.transform().apply(v)?;
        Some(if vertical { panel.py(t) } else { panel.px(t) })
    };
    let (Some(pxs), Some(pys)) = (
        xs.iter()
            .map(|x| place(&figure.x, *x, false))
            .collect::<Option<Vec<f64>>>(),
        ys.iter()
            .map(|y| place(&figure.y, *y, true))
            .collect::<Option<Vec<f64>>>(),
    ) else {
        notes.push(format!(
            "{}: a grid coordinate is not on the scale: not drawn",
            layer.name
        ));
        return Vec::new();
    };
    let at = |i: usize, j: usize| w[j * nx + i];
    let (tlo, tmid, thi) = fills.transformed_range();
    let clip = fills.out_of_range() == Some(mantra_plot_spec::OutOfRange::Clip);
    // Where the colour's course bends, on the transformed scale.
    let mut bends: Vec<f64> = fills
        .stop_positions()
        .into_iter()
        .map(|p| fills.transformed_at(p))
        .collect();
    bends.extend(tmid);
    bends.extend([tlo, thi]);
    bends.retain(|b| b.is_finite());
    bends.sort_by(f64::total_cmp);
    bends.dedup();
    let outside = |v: f64| !(v >= tlo && v <= thi);
    let round = |v: f64| (v * 100.0).round() / 100.0;
    let top = pys.iter().copied().fold(f64::INFINITY, f64::min);
    let bottom = pys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let strips = ((bottom - top) / strip_height).ceil().max(1.0) as usize;
    let slug = panel_slug(&panel.key);
    let mut out = Vec::new();
    for k in 0..strips {
        let y0 = top + k as f64 * strip_height;
        let y1 = (y0 + strip_height).min(bottom);
        if y1 <= y0 {
            continue;
        }
        let yc = 0.5 * (y0 + y1);
        // The grid row the centre line crosses, and its place in it.
        let Some(j) = (0..ny - 1).find(|&j| {
            let (a, b) = (pys[j].min(pys[j + 1]), pys[j].max(pys[j + 1]));
            yc >= a && yc <= b
        }) else {
            continue;
        };
        let s = (yc - pys[j]) / (pys[j + 1] - pys[j]);
        let line = |i: usize| -> Option<f64> { Some((1.0 - s) * at(i, j)? + s * at(i, j + 1)?) };
        let drawable = |c: usize| line(c).is_some() && line(c + 1).is_some();
        let mut c = 0;
        let mut run = 0usize;
        while c < nx - 1 {
            if !drawable(c) {
                c += 1;
                continue;
            }
            let start = c;
            while c < nx - 1 && drawable(c) {
                c += 1;
            }
            let (x1, x2) = (round(pxs[start]), round(pxs[c]));
            if x1 == x2 {
                continue;
            }
            let mut stops: Vec<(f64, String, f64)> = Vec::new();
            let mut push = |x: f64, v: f64, inside_first: Option<bool>| {
                let offset = (x - x1) / (x2 - x1);
                let color = fills.transformed_color(v);
                match inside_first {
                    // A limit crossed under `clip`: a sharp edge, two stops at one place.
                    Some(inside_first) if clip => {
                        let (a, b) = if inside_first { (1.0, 0.0) } else { (0.0, 1.0) };
                        stops.push((offset, color.clone(), a));
                        stops.push((offset, color, b));
                    }
                    _ => {
                        let opacity = if clip && outside(v) { 0.0 } else { 1.0 };
                        stops.push((offset, color, opacity));
                    }
                }
            };
            for cell in start..c {
                let (xl, xr) = (pxs[cell], pxs[cell + 1]);
                let (wl, wr) = (
                    line(cell).expect("drawable"),
                    line(cell + 1).expect("drawable"),
                );
                push(xl, wl, None);
                let mut inner: Vec<f64> = bends
                    .iter()
                    .copied()
                    .filter(|b| *b > wl.min(wr) && *b < wl.max(wr))
                    .collect();
                if wr < wl {
                    inner.reverse();
                }
                for b in inner {
                    let x = xl + (b - wl) / (wr - wl) * (xr - xl);
                    let limit = b == tlo || b == thi;
                    push(x, b, limit.then(|| !outside(wl)));
                }
            }
            let last = line(c).expect("drawable");
            push(pxs[c], last, None);
            let id = format!("field-{}-{slug}-{k}-{run}", layer.id);
            run += 1;
            out.push(Element::LinearGradient {
                id: id.clone(),
                x1,
                x2,
                stops,
            });
            out.push(Element::Rect {
                x: x1.min(x2),
                y: y0,
                w: (x2 - x1).abs(),
                h: if k + 1 < strips {
                    y1 - y0 + 0.5
                } else {
                    y1 - y0
                },
                fill: Some(Fill {
                    color: format!("url(#{id})"),
                    opacity: 1.0,
                }),
                stroke: None,
                data: Vec::new(),
            });
        }
    }
    out
}

/// A layer's declared fill and outline opacities on its regions: either may be fully
/// transparent. A region whose fill is dropped keeps the fill's colour on its outline, so a
/// group told apart by fill stays told apart.
fn set_region_opacity(children: &mut [Element], layer: &Layer) {
    let clear_fill = layer.opacity == Some(0.0);
    for child in children.iter_mut() {
        let (fill, stroke) = match child {
            Element::Path { fill, stroke, .. } | Element::Rect { fill, stroke, .. } => {
                (fill, stroke)
            }
            _ => continue,
        };
        if clear_fill {
            if let (Some(f), Some(s)) = (fill.as_ref(), stroke.as_mut()) {
                s.color = f.color.clone();
            }
            *fill = None;
        }
        match layer.outline_opacity {
            Some(0.0) => *stroke = None,
            Some(o) => {
                if let Some(s) = stroke.as_mut() {
                    s.opacity = o;
                }
            }
            None => {}
        }
    }
}

fn role_slug(role: SeriesRole) -> String {
    role.word().replace(' ', "-")
}

fn panel_slug(key: &PanelKey) -> String {
    if key.0.is_empty() {
        return "all".into();
    }
    key.0
        .iter()
        .map(|(_, l)| {
            l.chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("-")
}

/// WCAG relative luminance of `#rrggbb`.
fn luminance(color: &str) -> f64 {
    let Some(rgb) = mantra_plot_spec::theme::parse_hex(color) else {
        return 0.0;
    };
    let linear = |c: u8| {
        let c = c as f64 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            libm::pow((c + 0.055) / 1.055, 2.4)
        }
    };
    0.2126 * linear(rgb[0]) + 0.7152 * linear(rgb[1]) + 0.0722 * linear(rgb[2])
}

/// Black or white, whichever contrasts more with `background`.
fn contrasting_ink(background: &str) -> String {
    let l = luminance(background);
    if (l + 0.05) / 0.05 >= 1.05 / (l + 0.05) {
        "#000000".into()
    } else {
        "#FFFFFF".into()
    }
}

/// A panel's strip text: the lines on top, and a grid's row level on the side.
type Strip = (Vec<String>, Option<String>);

/// A colour bar's level ticks, steps and out-of-range rule.
type BarExtras<'a> = (
    Option<&'a Vec<f64>>,
    Option<&'a Vec<f64>>,
    Option<mantra_plot_spec::OutOfRange>,
);

/// What a continuous scale declares for its colour bar beyond its limits (issue #351): level
/// ticks, steps, an out-of-range rule or a transform. `None` for a scale that declares none, whose
/// bar is drawn as it always was.
fn bar_extras(scale: &mantra_plot_spec::ColorScale) -> Option<BarExtras<'_>> {
    match scale {
        mantra_plot_spec::ColorScale::Continuous {
            breaks,
            steps,
            out_of_range,
            transform,
            ..
        } if breaks.is_some()
            || steps.is_some()
            || out_of_range.is_some()
            || *transform != Transform::Linear =>
        {
            Some((breaks.as_ref(), steps.as_ref(), *out_of_range))
        }
        _ => None,
    }
}

/// The colour bar's body as (from, to, colour) in palette positions (0 the low end): a step per
/// pair of consecutive step values in the colour of its midpoint on the transformed scale, or 48
/// slices of the continuous palette.
fn bar_cells(fills: &Fills, steps: Option<&Vec<f64>>) -> Vec<(f64, f64, String)> {
    match steps {
        Some(steps) => steps
            .windows(2)
            .map(|w| {
                let t = fills.transform();
                let mid = match (t.apply(w[0]), t.apply(w[1])) {
                    (Some(a), Some(b)) => 0.5 * (a + b),
                    _ => f64::NAN,
                };
                (
                    fills.position(w[0]).clamp(0.0, 1.0),
                    fills.position(w[1]).clamp(0.0, 1.0),
                    fills.transformed_color(mid),
                )
            })
            .collect(),
        None => (0..48)
            .map(|k| {
                let (a, b) = (k as f64 / 48.0, (k + 1) as f64 / 48.0);
                (a, b, fills.at(0.5 * (a + b)))
            })
            .collect(),
    }
}

/// One label of a colour bar, in palette positions (0 the low end): its tick's place (`None` for
/// a limit or the midpoint, which have none), the place its text is drawn at, and the text.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BarLabel {
    pub tick: Option<f64>,
    pub at: f64,
    pub text: String,
}

/// A colour bar's labels (issue #360): every declared level where the bar can hold them, moved
/// apart along it where they would overlap; the levels it could not hold even then.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct BarLabels {
    pub labels: Vec<BarLabel>,
    /// Whether any level's label was moved off its tick (each then joined to it by a leader).
    pub displaced: bool,
    /// The declared levels left without a label: named in a rendered note, their ticks drawn.
    pub unlabelled: Vec<String>,
}

/// The nondecreasing sequence nearest `y` in least squares (pool adjacent violators).
fn isotonic(y: &[f64]) -> Vec<f64> {
    let mut blocks: Vec<(f64, usize)> = Vec::with_capacity(y.len());
    for &v in y {
        blocks.push((v, 1));
        while blocks.len() >= 2 {
            let (s2, c2) = blocks[blocks.len() - 1];
            let (s1, c1) = blocks[blocks.len() - 2];
            if s1 / c1 as f64 > s2 / c2 as f64 {
                blocks.truncate(blocks.len() - 2);
                blocks.push((s1 + s2, c1 + c2));
            } else {
                break;
            }
        }
    }
    blocks
        .into_iter()
        .flat_map(|(sum, count)| std::iter::repeat_n(sum / count as f64, count))
        .collect()
}

/// Labels at pixel places `s` (increasing) moved as little as possible, in least squares, so
/// consecutive ones are at least `gaps` apart and all lie in `[lo, hi]`; `None` where the gaps do
/// not fit, and `s` itself where nothing overlaps. With `c` the cumulative gaps, `z - c` is the
/// nondecreasing sequence nearest `s - c`, clipped to `[lo, hi - c_last]`: the gaps make every
/// bound but the first label's lower and the last's upper redundant, and clipping an isotonic
/// fit to a common box is the box-constrained fit.
pub(crate) fn spread_labels(s: &[f64], gaps: &[f64], lo: f64, hi: f64) -> Option<Vec<f64>> {
    if s.windows(2).zip(gaps).all(|(w, g)| w[1] - w[0] >= *g) {
        return Some(s.to_vec());
    }
    let mut c = Vec::with_capacity(s.len());
    let mut total = 0.0;
    for i in 0..s.len() {
        if i > 0 {
            total += gaps[i - 1];
        }
        c.push(total);
    }
    if total > hi - lo {
        return None;
    }
    let shifted: Vec<f64> = s.iter().zip(&c).map(|(v, c)| v - c).collect();
    Some(
        isotonic(&shifted)
            .into_iter()
            .zip(&c)
            .map(|(u, c)| u.clamp(lo, hi - total) + c)
            .collect(),
    )
}

/// The labels of a colour bar `length` pixels long with `ext` pixels of extension mark beyond
/// each end. Every break is labelled where the labels fit when moved apart (`spread_labels`,
/// within the bar and its marks); where they do not, every k-th for the smallest k at which they
/// do, the rest named as unlabelled. Then each limit and the midpoint where it overlaps none
/// already placed. `gap(a, b)` is the least distance in pixels between the places of two labels.
pub(crate) fn bar_labels(
    fills: &Fills,
    breaks: Option<&Vec<f64>>,
    length: f64,
    ext: f64,
    gap: impl Fn(&str, &str) -> f64,
) -> BarLabels {
    let Some((lo, mid, hi)) = fills.range() else {
        return BarLabels::default();
    };
    let mut extra = vec![(0.0, lo), (1.0, hi)];
    if let Some(m) = mid {
        extra.push((fills.position(m), m));
    }
    // The limits and the midpoint are written with the levels, so no two of them read alike.
    let placed: Vec<(f64, f64)> = breaks
        .into_iter()
        .flatten()
        .map(|v| (fills.position(*v), *v))
        .filter(|(p, _)| (0.0..=1.0).contains(p))
        .chain(extra.iter().copied())
        .collect();
    let values: Vec<f64> = placed.iter().map(|(_, v)| *v).collect();
    let mut texts = ticks::labels(&values, None, fills.numbers());
    let extra_texts = texts.split_off(placed.len() - extra.len());
    let candidates: Vec<(f64, String)> = placed.iter().map(|(p, _)| *p).zip(texts).collect();
    let mut out = BarLabels::default();
    for stride in 1..=candidates.len().max(1) {
        let chosen: Vec<usize> = (0..candidates.len()).step_by(stride).collect();
        let places: Vec<f64> = chosen.iter().map(|&i| candidates[i].0 * length).collect();
        let gaps: Vec<f64> = chosen
            .windows(2)
            .map(|w| gap(&candidates[w[0]].1, &candidates[w[1]].1))
            .collect();
        let Some(at) = spread_labels(&places, &gaps, -ext, length + ext) else {
            continue;
        };
        out.displaced = at != places;
        out.labels = chosen
            .iter()
            .zip(at)
            .map(|(&i, z)| BarLabel {
                tick: Some(candidates[i].0),
                at: if out.displaced {
                    z / length
                } else {
                    candidates[i].0
                },
                text: candidates[i].1.clone(),
            })
            .collect();
        out.unlabelled = (0..candidates.len())
            .filter(|i| !chosen.contains(i))
            .map(|i| candidates[i].1.clone())
            .collect();
        break;
    }
    for ((p, _), text) in extra.into_iter().zip(extra_texts) {
        if out.labels.iter().any(|l| l.text == text) {
            continue;
        }
        if out
            .labels
            .iter()
            .all(|l| (p - l.at).abs() * length >= gap(&text, &l.text))
        {
            out.labels.push(BarLabel {
                tick: None,
                at: p,
                text,
            });
        }
    }
    out.labels.sort_by(|a, b| a.at.total_cmp(&b.at));
    out
}

/// The rendered note naming the declared levels a colour bar could not label, if any.
fn unlabelled_note(levels: &[String]) -> Option<String> {
    if levels.is_empty() {
        return None;
    }
    let (noun, verb, pronoun) = if levels.len() == 1 {
        ("level", "is", "its tick is")
    } else {
        ("levels", "are", "their ticks are")
    };
    Some(format!(
        "colour bar: the {noun} {} {verb} not labelled, too close to fit; {pronoun} drawn",
        levels.join(", ")
    ))
}

/// A colour bar with level ticks, steps or extension marks (issue #351), vertical at (x, body):
/// high at the top, an extension triangle at each end under `extend`, outlined so a pale end
/// stays visible, a tick at each break and the labels [`bar_labels`] keeps.
fn vertical_bar(
    fills: &Fills,
    theme: &Theme,
    x: f64,
    body: f64,
    extras: BarExtras,
) -> (Vec<Element>, Vec<String>) {
    let ty = &theme.typography;
    let (breaks, steps, out_of_range) = extras;
    let (bar_w, height) = (14.0, 120.0);
    let ext = if out_of_range == Some(mantra_plot_spec::OutOfRange::Extend) {
        9.0
    } else {
        0.0
    };
    let bar_top = body + ext;
    let y_of = |p: f64| bar_top + height * (1.0 - p);
    let mut out = Vec::new();
    for (a, b, color) in bar_cells(fills, steps) {
        out.push(Element::Rect {
            x,
            y: y_of(b),
            w: bar_w,
            h: (y_of(a) - y_of(b)) + 0.3,
            fill: Some(Fill::solid(&color)),
            stroke: None,
            data: Vec::new(),
        });
    }
    let mut outline = vec![(x, bar_top), (x, bar_top + height)];
    if ext > 0.0 {
        for (tip, base, color) in [
            (bar_top - ext, bar_top, fills.at(1.0)),
            (bar_top + height + ext, bar_top + height, fills.at(0.0)),
        ] {
            out.push(Element::Path {
                d: polygon(&[(x, base), (x + bar_w, base), (x + bar_w / 2.0, tip)]),
                fill: Some(Fill::solid(&color)),
                stroke: None,
                data: vec![("extension".into(), "true".into())],
            });
        }
        outline = vec![
            (x, bar_top),
            (x + bar_w / 2.0, bar_top - ext),
            (x + bar_w, bar_top),
            (x + bar_w, bar_top + height),
            (x + bar_w / 2.0, bar_top + height + ext),
            (x, bar_top + height),
        ];
    } else {
        outline.extend([(x + bar_w, bar_top + height), (x + bar_w, bar_top)]);
    }
    out.push(Element::Path {
        d: polygon(&outline),
        fill: None,
        stroke: Some(Stroke::solid(&theme.colors.axis, 0.6)),
        data: Vec::new(),
    });
    for b in breaks.into_iter().flatten() {
        let p = fills.position(*b);
        if !(0.0..=1.0).contains(&p) {
            continue;
        }
        out.push(Element::Path {
            d: polyline(&[(x + bar_w, y_of(p)), (x + bar_w + 4.0, y_of(p))]),
            fill: None,
            stroke: Some(Stroke::solid(&theme.colors.text, 0.8)),
            data: vec![("break".into(), format!("{b}"))],
        });
    }
    let plan = bar_labels(fills, breaks, height, ext, |_, _| ty.tick * 1.1);
    // Labels moved apart sit a little further out, each joined to its tick by a leader.
    let text_x = x + bar_w + if plan.displaced { 12.0 } else { 6.0 };
    for label in &plan.labels {
        if let (true, Some(tick)) = (plan.displaced, label.tick) {
            out.push(leader(
                theme,
                &label.text,
                (x + bar_w + 4.0, y_of(tick)),
                (x + bar_w + 10.0, y_of(label.at)),
            ));
        }
        out.push(text_el(
            text_x,
            y_of(label.at) + text::ascent(ty.tick) * 0.35,
            &label.text,
            ty.tick,
            Anchor::Start,
            &theme.colors.text,
        ));
    }
    (out, plan.unlabelled)
}

/// A thin line from a colour bar's tick to its label moved apart from it.
fn leader(theme: &Theme, text: &str, from: (f64, f64), to: (f64, f64)) -> Element {
    Element::Path {
        d: polyline(&[from, to]),
        fill: None,
        stroke: Some(Stroke::solid(&theme.colors.muted, 0.6)),
        data: vec![("leader".into(), text.into())],
    }
}

/// [`vertical_bar`] laid horizontally under the panels at (bar_x, bar_y), `bar_w` long and
/// `bar_h` high, low on the left; its labels beneath it.
#[allow(clippy::too_many_arguments)]
fn horizontal_bar(
    fills: &Fills,
    theme: &Theme,
    bar_x: f64,
    bar_y: f64,
    bar_w: f64,
    bar_h: f64,
    extras: BarExtras,
) -> (Vec<Element>, f64, Vec<String>) {
    let ty = &theme.typography;
    let (breaks, steps, out_of_range) = extras;
    let ext = if out_of_range == Some(mantra_plot_spec::OutOfRange::Extend) {
        bar_h * 0.9
    } else {
        0.0
    };
    let (left, right) = (bar_x + ext, bar_x + bar_w - ext);
    let x_of = |p: f64| left + (right - left) * p;
    let mut out = Vec::new();
    for (a, b, color) in bar_cells(fills, steps) {
        out.push(Element::Rect {
            x: x_of(a),
            y: bar_y,
            w: (x_of(b) - x_of(a)) + 0.3,
            h: bar_h,
            fill: Some(Fill::solid(&color)),
            stroke: None,
            data: Vec::new(),
        });
    }
    let mut outline = vec![(left, bar_y + bar_h), (left, bar_y)];
    if ext > 0.0 {
        for (tip, base, color) in [
            (bar_x, left, fills.at(0.0)),
            (bar_x + bar_w, right, fills.at(1.0)),
        ] {
            out.push(Element::Path {
                d: polygon(&[
                    (base, bar_y),
                    (base, bar_y + bar_h),
                    (tip, bar_y + bar_h / 2.0),
                ]),
                fill: Some(Fill::solid(&color)),
                stroke: None,
                data: vec![("extension".into(), "true".into())],
            });
        }
        outline = vec![
            (left, bar_y),
            (right, bar_y),
            (bar_x + bar_w, bar_y + bar_h / 2.0),
            (right, bar_y + bar_h),
            (left, bar_y + bar_h),
            (bar_x, bar_y + bar_h / 2.0),
        ];
    } else {
        outline.extend([(right, bar_y), (right, bar_y + bar_h)]);
    }
    out.push(Element::Path {
        d: polygon(&outline),
        fill: None,
        stroke: Some(Stroke::solid(&theme.colors.axis, 0.6)),
        data: Vec::new(),
    });
    for b in breaks.into_iter().flatten() {
        let p = fills.position(*b);
        if !(0.0..=1.0).contains(&p) {
            continue;
        }
        out.push(Element::Path {
            d: polyline(&[(x_of(p), bar_y + bar_h), (x_of(p), bar_y + bar_h + 3.0)]),
            fill: None,
            stroke: Some(Stroke::solid(&theme.colors.text, 0.8)),
            data: vec![("break".into(), format!("{b}"))],
        });
    }
    let gap = |a: &str, b: &str| {
        0.5 * (text::width(a, ty.tick, false) + text::width(b, ty.tick, false)) + 6.0
    };
    let plan = bar_labels(fills, breaks, right - left, ext, gap);
    // Labels moved apart sit a little lower, each joined to its tick by a leader.
    let drop = if plan.displaced { 5.0 } else { 0.0 };
    for label in &plan.labels {
        if let (true, Some(tick)) = (plan.displaced, label.tick) {
            out.push(leader(
                theme,
                &label.text,
                (x_of(tick), bar_y + bar_h + 3.0),
                (x_of(label.at), bar_y + bar_h + 3.0 + drop),
            ));
        }
        let anchor = match (label.tick.is_none(), label.at) {
            (true, p) if p <= 0.0 => Anchor::Start,
            (true, p) if p >= 1.0 => Anchor::End,
            _ => Anchor::Middle,
        };
        out.push(text_el(
            x_of(label.at),
            bar_y + bar_h + 3.0 + drop + text::ascent(ty.tick) + 2.0,
            &label.text,
            ty.tick,
            anchor,
            &theme.colors.text,
        ));
    }
    (out, drop, plan.unlabelled)
}

/// The fill scale's legend at (x, top): its title, then a swatch per level or a colour bar with
/// its low, middle and high values.
/// Also returns the declared levels its colour bar left unlabelled.
fn fill_legend(fills: &Fills, theme: &Theme, x: f64, top: f64) -> (Vec<Element>, Vec<String>) {
    let ty = &theme.typography;
    let colors = &theme.colors;
    let Some(scale) = fills.scale() else {
        return (Vec::new(), Vec::new());
    };
    let mut out = Vec::new();
    let (label, unit) = match scale {
        mantra_plot_spec::ColorScale::Continuous { label, unit, .. } => {
            (label.clone(), unit.clone())
        }
        mantra_plot_spec::ColorScale::Discrete { label, .. } => (label.clone(), None),
    };
    let title = match unit {
        Some(u) => format!("{label} ({u})"),
        None => label,
    };
    out.push(text_el(
        x,
        top + text::ascent(ty.legend),
        &title,
        ty.legend,
        Anchor::Start,
        &colors.text,
    ));
    let body = top + ty.legend * 1.6;
    match scale {
        mantra_plot_spec::ColorScale::Discrete { levels, .. } => {
            for (i, level) in levels.iter().enumerate() {
                let y = body + i as f64 * ty.legend * 1.6;
                out.push(Element::Rect {
                    x,
                    y,
                    w: 14.0,
                    h: ty.legend,
                    fill: Some(Fill::solid(&fills.level_color(i))),
                    stroke: None,
                    data: Vec::new(),
                });
                out.push(text_el(
                    x + 20.0,
                    y + text::ascent(ty.legend) * 0.85,
                    level,
                    ty.legend,
                    Anchor::Start,
                    &colors.text,
                ));
            }
        }
        mantra_plot_spec::ColorScale::Continuous { .. } => {
            if let Some(extras) = bar_extras(scale) {
                let mut unlabelled = Vec::new();
                if fills.range().is_some() {
                    let (bar, left) = vertical_bar(fills, theme, x, body, extras);
                    out.extend(bar);
                    unlabelled = left;
                }
                return (out, unlabelled);
            }
            let Some((lo, mid, hi)) = fills.range() else {
                return (out, Vec::new());
            };
            let (steps, height) = (48usize, 120.0);
            for k in 0..steps {
                // Top is high.
                let t = 1.0 - (k as f64 + 0.5) / steps as f64;
                out.push(Element::Rect {
                    x,
                    y: body + k as f64 * height / steps as f64,
                    w: 14.0,
                    h: height / steps as f64 + 0.3,
                    fill: Some(Fill::solid(&fills.at(t))),
                    stroke: None,
                    data: Vec::new(),
                });
            }
            let mut marks = vec![(hi, 0.0), (lo, height)];
            if let Some(m) = mid {
                marks.push((m, height * (1.0 - fills.position(m))));
            }
            let values: Vec<f64> = marks.iter().map(|m| m.0).collect();
            let labels = ticks::labels(&values, None, fills.numbers());
            for ((_, dy), label) in marks.into_iter().zip(&labels) {
                out.push(text_el(
                    x + 20.0,
                    body + dy + text::ascent(ty.tick) * 0.35,
                    label,
                    ty.tick,
                    Anchor::Start,
                    &colors.text,
                ));
            }
        }
    }
    (out, Vec::new())
}

/// The colour a surface without a fill mapping is drawn in: its role's qualitative colour.
pub(crate) fn surface_fallback_colour(theme: &Theme) -> String {
    theme.palette.qualitative
        [theme.role(SeriesRole::Distribution).color % theme.palette.qualitative.len()]
    .clone()
}

/// The fill scale's key alone, as a small SVG: the colour bar a figure draws on its right (the
/// HTML viewer's legend, issue #361). `None` without a fill scale.
/// `ids` starts every id it declares, so it can stand inline beside another rendering.
pub(crate) fn fill_legend_svg(figure: &Figure, theme: &Theme, ids: &str) -> Option<String> {
    let fills = Fills::new(figure, theme);
    fills.scale()?;
    let pad = 4.0;
    let (elements, _) = fill_legend(&fills, theme, pad, pad);
    let (mut right, mut bottom) = (0.0f64, 0.0f64);
    for element in &elements {
        match element {
            Element::Rect { x, y, w, h, .. } => {
                right = right.max(x + w);
                bottom = bottom.max(y + h);
            }
            Element::Text {
                x,
                y,
                text,
                size,
                bold,
                ..
            } => {
                right = right.max(x + text::width(text, *size, *bold));
                bottom = bottom.max(y + 0.3 * size);
            }
            _ => {}
        }
    }
    let scene = Scene {
        width: (right + pad).ceil(),
        height: (bottom + pad).ceil(),
        title: "Colour scale".into(),
        description: "The colour scale of the surface's fill.".into(),
        metadata: serde_json::Value::Null,
        font_family: text::FAMILY.into(),
        clips: Vec::new(),
        elements,
    };
    Some(scene.to_svg_with_ids(ids))
}

/// The fill scale's key laid out under the panels, and the height it takes: the scale's title,
/// then its levels in a row (wrapped to `width`), or a horizontal colour bar, low on the left,
/// with its end and middle values beneath.
fn fill_legend_bottom(
    fills: &Fills,
    theme: &Theme,
    x: f64,
    top: f64,
    width: f64,
) -> (Vec<Element>, f64, Vec<String>) {
    let ty = &theme.typography;
    let colors = &theme.colors;
    let Some(scale) = fills.scale() else {
        return (Vec::new(), 0.0, Vec::new());
    };
    let (label, unit) = match scale {
        mantra_plot_spec::ColorScale::Continuous { label, unit, .. } => {
            (label.clone(), unit.clone())
        }
        mantra_plot_spec::ColorScale::Discrete { label, .. } => (label.clone(), None),
    };
    let title = match unit {
        Some(u) => format!("{label} ({u})"),
        None => label,
    };
    let row_h = ty.legend * 1.6;
    let title_w = text::width(&title, ty.legend, false) + 12.0;
    let mut out = vec![text_el(
        x,
        top + text::ascent(ty.legend),
        &title,
        ty.legend,
        Anchor::Start,
        &colors.text,
    )];
    match scale {
        mantra_plot_spec::ColorScale::Discrete { levels, .. } => {
            let start = x + title_w;
            let (mut cursor, mut row) = (start, 0usize);
            for (i, level) in levels.iter().enumerate() {
                let w = 20.0 + text::width(level, ty.legend, false) + 14.0;
                if cursor + w > x + width && cursor > start {
                    row += 1;
                    cursor = start;
                }
                let y = top + row as f64 * row_h;
                out.push(Element::Rect {
                    x: cursor,
                    y: y + text::ascent(ty.legend) * 0.85 - ty.legend * 0.8,
                    w: 14.0,
                    h: ty.legend,
                    fill: Some(Fill::solid(&fills.level_color(i))),
                    stroke: None,
                    data: Vec::new(),
                });
                out.push(text_el(
                    cursor + 20.0,
                    y + text::ascent(ty.legend),
                    level,
                    ty.legend,
                    Anchor::Start,
                    &colors.text,
                ));
                cursor += w;
            }
            (out, (row + 1) as f64 * row_h, Vec::new())
        }
        mantra_plot_spec::ColorScale::Continuous { .. } => {
            let Some((lo, mid, hi)) = fills.range() else {
                return (out, row_h, Vec::new());
            };
            let bar_x = x + title_w;
            let bar_w = (width - title_w).clamp(40.0, 200.0);
            let (steps, bar_h) = (48usize, ty.legend * 0.9);
            let bar_y = top + text::ascent(ty.legend) - bar_h;
            if let Some(extras) = bar_extras(scale) {
                let (bar, drop, unlabelled) =
                    horizontal_bar(fills, theme, bar_x, bar_y, bar_w, bar_h, extras);
                out.extend(bar);
                return (
                    out,
                    text::ascent(ty.legend) + 5.0 + drop + ty.tick * 1.4,
                    unlabelled,
                );
            }
            for k in 0..steps {
                let t = (k as f64 + 0.5) / steps as f64;
                out.push(Element::Rect {
                    x: bar_x + k as f64 * bar_w / steps as f64,
                    y: bar_y,
                    w: bar_w / steps as f64 + 0.3,
                    h: bar_h,
                    fill: Some(Fill::solid(&fills.at(t))),
                    stroke: None,
                    data: Vec::new(),
                });
            }
            let mut marks = vec![(lo, 0.0, Anchor::Start), (hi, bar_w, Anchor::End)];
            if let Some(m) = mid {
                marks.push((m, bar_w * fills.position(m), Anchor::Middle));
            }
            let values: Vec<f64> = marks.iter().map(|m| m.0).collect();
            let labels = ticks::labels(&values, None, fills.numbers());
            for ((_, dx, anchor), label) in marks.into_iter().zip(&labels) {
                out.push(text_el(
                    bar_x + dx,
                    bar_y + bar_h + text::ascent(ty.tick) + 2.0,
                    label,
                    ty.tick,
                    anchor,
                    &colors.text,
                ));
            }
            (
                out,
                text::ascent(ty.legend) + 2.0 + ty.tick * 1.4,
                Vec::new(),
            )
        }
    }
}

/// The lines of notes printed under the panels, as the theme asks.
fn printed_notes(display: NotesDisplay, notes: &[String], size: f64, width: f64) -> Vec<String> {
    match display {
        NotesDisplay::Full => notes
            .iter()
            .flat_map(|n| text::wrap(n, size, width))
            .collect(),
        NotesDisplay::Count if !notes.is_empty() => vec![format!(
            "{} note{} in the figure's metadata",
            notes.len(),
            if notes.len() == 1 { "" } else { "s" }
        )],
        NotesDisplay::Count | NotesDisplay::Hidden => Vec::new(),
    }
}

/// The figure's notes as the reader sees them: its own, each interval's definition with its
/// qualification, and what this rendering could not draw.
fn figure_notes(figure: &Figure, rendered: &[String]) -> Vec<String> {
    let mut notes: Vec<String> = Vec::new();
    // The strips name levels only; what the panels are by is said once.
    if let Some(facet) = &figure.facet {
        let by: Vec<String> = match facet {
            Facet::Grid { rows, cols, .. } => cols
                .iter()
                .map(|c| format!("{} (columns)", c.label))
                .chain(rows.iter().map(|r| format!("{} (rows)", r.label)))
                .collect(),
            Facet::Wrap { variables, .. } => variables.iter().map(|v| v.label.clone()).collect(),
        };
        notes.push(format!("panels by {}", by.join(" and ")));
    }
    notes.extend(figure.notes.iter().cloned());
    notes.extend(
        figure
            .panel_notes
            .iter()
            .filter(|n| n.panel.0.is_empty())
            .map(|n| n.text.clone()),
    );
    for layer in &figure.layers {
        if let Some(interval) = &layer.interval {
            let qualification = match &interval.qualification {
                Qualification::Qualified => "qualified".to_string(),
                Qualification::Unqualified { reason } => format!("unqualified: {reason}"),
                Qualification::NotStated => "qualification not stated".to_string(),
            };
            let note = format!("{}: {} ({qualification})", layer.name, interval.description);
            if !notes.contains(&note) {
                notes.push(note);
            }
        }
    }
    notes.extend(rendered.iter().cloned());
    notes
}

fn short_hash(hash: &str) -> String {
    hash.trim_start_matches("sha256:")
        .chars()
        .take(12)
        .collect()
}

/// The footer caption's fields, in the theme's order; a field with no value is left out.
pub fn footer_text(figure: &Figure, theme: &Theme, settings: &RenderSettings) -> String {
    let p = &figure.provenance;
    let alias = |id: &str| {
        settings
            .aliases
            .get(id)
            .cloned()
            .unwrap_or_else(|| id.to_string())
    };
    let mut parts = Vec::new();
    for field in &theme.footer.fields {
        let value = match field {
            FooterField::Title => Some(match &figure.analysis {
                Some(a) => format!("{} [{a}]", figure.title),
                None => figure.title.clone(),
            }),
            FooterField::Model => match (&p.model_id, &p.model_semantic_hash) {
                (Some(id), Some(h)) => Some(format!("model {} {}", alias(id), short_hash(h))),
                (None, Some(h)) => Some(format!("model {}", short_hash(h))),
                (Some(id), None) => Some(format!("model {}", alias(id))),
                (None, None) => None,
            },
            FooterField::Run => p
                .run_id
                .as_ref()
                .or(p.attempt_id.as_ref())
                .or(p.bundle_id.as_ref())
                .map(|id| format!("run {}", alias(id))),
            FooterField::Revision => p
                .project_revision
                .as_ref()
                .map(|r| format!("revision {}", alias(r))),
            FooterField::Endpoint => match (&p.endpoint, &p.subject) {
                (Some(e), Some(s)) => Some(format!("endpoint {e}, subject {}", alias(s))),
                (Some(e), None) => Some(format!("endpoint {e}")),
                (None, Some(s)) => Some(format!("subject {}", alias(s))),
                (None, None) => None,
            },
            FooterField::Objective => p.objective.clone(),
            FooterField::Status => settings.status.clone(),
            FooterField::FigureId => settings
                .figure_id
                .as_ref()
                .map(|f| format!("figure {}", mantra_plot_spec::short_figure_id(f))),
            FooterField::Software => Some(settings.software.clone()),
        };
        if let Some(v) = value {
            parts.push(v);
        }
    }
    parts.join(&theme.footer.separator)
}

struct Grid {
    rows: usize,
    cols: usize,
    /// (row, column) of each panel of `figure.panels()`.
    cells: Vec<(usize, usize)>,
}

fn grid(figure: &Figure, panels: &[PanelKey]) -> Grid {
    match &figure.facet {
        None => Grid {
            rows: 1,
            cols: 1,
            cells: vec![(0, 0)],
        },
        Some(Facet::Grid { rows, cols, .. }) => {
            let nr = rows.as_ref().map_or(1, |v| v.levels.len().max(1));
            let nc = cols.as_ref().map_or(1, |v| v.levels.len().max(1));
            let index = |v: &Option<mantra_plot_spec::FacetVariable>, key: &PanelKey| {
                v.as_ref()
                    .and_then(|v| {
                        key.level_of(&v.column)
                            .and_then(|l| v.levels.iter().position(|x| x == l))
                    })
                    .unwrap_or(0)
            };
            Grid {
                rows: nr,
                cols: nc,
                cells: panels
                    .iter()
                    .map(|k| (index(rows, k), index(cols, k)))
                    .collect(),
            }
        }
        Some(Facet::Wrap { columns, .. }) => {
            let cols = (*columns as usize).clamp(1, panels.len().max(1));
            let rows = panels.len().div_ceil(cols).max(1);
            Grid {
                rows,
                cols,
                cells: (0..panels.len()).map(|i| (i / cols, i % cols)).collect(),
            }
        }
    }
}

struct LegendEntry {
    name: String,
    layer: String,
    geom: Geom,
    /// A vector layer drawn with its head.
    headed: bool,
    /// A vector layer drawn in ink over a value-coloured view (see [`vector_ink`]).
    inked: bool,
}

fn legend_entries(figure: &Figure) -> Vec<LegendEntry> {
    let mut out: Vec<LegendEntry> = Vec::new();
    for layer in &figure.layers {
        // A surface's colours are its colour bar's; it has no swatch of its own.
        if !layer.in_legend || layer.attached_to.is_some() || layer.geom == Geom::Surface {
            continue;
        }
        if out.iter().any(|e| e.name == layer.name) {
            continue;
        }
        out.push(LegendEntry {
            // How a vector's length is to be read is said where its name is.
            name: match &layer.vector {
                Some(vector) => format!("{} ({})", layer.name, vector.length_words()),
                None => layer.name.clone(),
            },
            layer: layer.id.clone(),
            geom: layer.geom.clone(),
            headed: layer
                .vector
                .as_ref()
                .is_some_and(|v| v.display.head == VectorHead::Arrow),
            inked: vector_ink(figure, layer),
        });
    }
    out
}

fn text_el(x: f64, y: f64, text: &str, size: f64, anchor: Anchor, color: &str) -> Element {
    Element::Text {
        x,
        y,
        text: text.to_string(),
        size,
        anchor,
        bold: false,
        color: color.to_string(),
        opacity: 1.0,
        rotate: 0.0,
    }
}

/// What a layout made: the scene, the facts it printed about the drawing, and the display
/// labels it wrote.
pub type Laid = (
    Scene,
    Vec<String>,
    Vec<mantra_plot_spec::AppliedLabel>,
    Vec<GlyphOutcome>,
    Vec<mantra_plot_spec::SceneOutcome>,
);

/// The capabilities a layout knows: its own and the drawers'.
pub(crate) fn supported_with<'a>(drawers: &'a [&'a dyn ExtensionDrawer]) -> Vec<&'a str> {
    let mut supported: Vec<&str> = SUPPORTED_CAPABILITIES.to_vec();
    supported.extend(drawers.iter().map(|d| d.capability()));
    supported
}

pub fn layout(
    exact: &Figure,
    resolved: &ResolvedTheme,
    settings: &RenderSettings,
    drawers: &[&dyn ExtensionDrawer],
) -> Result<Laid, RenderError> {
    let supported = supported_with(drawers);
    let problems = exact.problems(&supported);
    if !problems.is_empty() {
        return Err(RenderError::Invalid(
            problems.iter().map(ToString::to_string).collect(),
        ));
    }
    // The figure is drawn as its display labels show it; its metadata keeps it exact.
    let (shown, applied) = if resolved.theme.labels.is_default() {
        (None, Vec::new())
    } else {
        let labeller = resolved
            .theme
            .labels
            .labeller()
            .map_err(RenderError::Invalid)?;
        let (shown, applied) = labeller.display(exact);
        (Some(shown), applied)
    };
    let figure = shown.as_ref().unwrap_or(exact);
    let theme = &resolved.theme;
    let ty = &theme.typography;
    let colors = &theme.colors;
    let (width, height) = (settings.width, settings.height);
    let margin = theme.spacing.margin;
    let mut rendered: Vec<String> = Vec::new();
    let mut glyphs: Vec<GlyphOutcome> = Vec::new();

    let panels = figure.panels();
    let grid = grid(figure, &panels);
    let scales = figure
        .facet
        .as_ref()
        .map(Facet::scales)
        .unwrap_or(FacetScales::Fixed);
    let free_x = matches!(scales, FacetScales::FreeX | FacetScales::Free);
    let free_y = matches!(scales, FacetScales::FreeY | FacetScales::Free);

    // Domains, fixed across panels or each panel's own.
    let mut dropped_x = BTreeMap::new();
    let mut dropped_y = BTreeMap::new();
    let all: Vec<&PanelKey> = panels.iter().collect();
    let shared_x = domain(&figure.x, data_range(figure, &all, false, &mut dropped_x));
    let shared_y = domain(&figure.y, data_range(figure, &all, true, &mut dropped_y));
    let mut domains = Vec::new();
    for key in &panels {
        let mut scratch = BTreeMap::new();
        let xd = if free_x {
            domain(&figure.x, data_range(figure, &[key], false, &mut scratch))
        } else {
            shared_x
        };
        let yd = if free_y {
            domain(&figure.y, data_range(figure, &[key], true, &mut scratch))
        } else {
            shared_y
        };
        domains.push((xd, yd));
    }
    for ((layer, panel), count) in &dropped_x {
        let place = if panel.is_empty() {
            String::new()
        } else {
            format!(" in panel {panel}")
        };
        rendered.push(format!(
            "{layer}: {count} values not on the {} x scale{place}",
            transform_word(figure.x.transform())
        ));
    }
    for ((layer, panel), count) in &dropped_y {
        let place = if panel.is_empty() {
            String::new()
        } else {
            format!(" in panel {panel}")
        };
        rendered.push(format!(
            "{layer}: {count} values not on the {} y scale{place}",
            transform_word(figure.y.transform())
        ));
    }

    // Vertical budget: title, footer, notes.
    let inner_w = width - 2.0 * margin;
    // A theme may leave the title off the canvas; it keeps no room then.
    let title_lines = if theme.titles.figure {
        text::wrap(&figure.title, ty.title, inner_w)
    } else {
        Vec::new()
    };
    let title_h = if title_lines.is_empty() {
        0.0
    } else {
        title_lines.len() as f64 * ty.title * 1.3 + ty.title * 0.5
    };
    let footer = footer_text(figure, theme, settings);
    let footer_lines = if theme.footer.visible && !footer.is_empty() {
        text::wrap(&footer, ty.footer, inner_w)
    } else {
        Vec::new()
    };
    let footer_h = footer_lines.len() as f64 * ty.footer * 1.35
        + if footer_lines.is_empty() {
            0.0
        } else {
            ty.footer * 0.6
        };

    // Legend.
    let entries = legend_entries(figure);
    let fills = Fills::new(figure, theme);
    let swatch = 26.0;
    // The fill scale's title and level names sit in the same column.
    let fill_text_w = match &figure.fill {
        Some(mantra_plot_spec::ColorScale::Continuous { label, unit, .. }) => {
            let title = match unit {
                Some(u) => format!("{label} ({u})"),
                None => label.clone(),
            };
            // A declared format can write wider numbers than the room kept for the default's.
            let widest = match fills.range() {
                Some((lo, mid, hi)) if !fills.numbers().is_default() => {
                    let mut values = bar_extras(fills.scale().expect("a fill scale"))
                        .and_then(|e| e.0.cloned())
                        .unwrap_or_default();
                    values.extend([lo, hi]);
                    values.extend(mid);
                    ticks::labels(&values, None, fills.numbers())
                        .iter()
                        .map(|l| text::width(l, ty.tick, false))
                        .fold(0.0, f64::max)
                }
                _ => 0.0,
            };
            text::width(&title, ty.legend, false)
                .max(20.0 + 8.0 * ty.tick)
                .max(26.0 + widest)
        }
        Some(mantra_plot_spec::ColorScale::Discrete { label, levels }) => levels
            .iter()
            .map(|l| 20.0 + text::width(l, ty.legend, false))
            .fold(text::width(label, ty.legend, false), f64::max),
        None => 0.0,
    };
    let legend_w = if theme.legend == LegendPosition::Right
        && (!entries.is_empty() || figure.fill.is_some())
    {
        (entries
            .iter()
            .map(|e| text::width(&e.name, ty.legend, false) + swatch)
            .fold(0.0, f64::max)
            .max(fill_text_w))
        .min(inner_w * 0.3)
            + 8.0
    } else {
        0.0
    };
    let legend_rows_bottom: Vec<Vec<usize>> = if theme.legend == LegendPosition::Bottom {
        let mut rows = vec![Vec::new()];
        let mut used = 0.0;
        for (i, e) in entries.iter().enumerate() {
            let w = text::width(&e.name, ty.legend, false) + swatch + 18.0;
            if used + w > inner_w && !rows.last().unwrap().is_empty() {
                rows.push(Vec::new());
                used = 0.0;
            }
            rows.last_mut().unwrap().push(i);
            used += w;
        }
        rows.retain(|r| !r.is_empty());
        rows
    } else {
        Vec::new()
    };
    // Under the panels the fill scale's key is a row of its own beneath the entries.
    let fill_bottom_h = if theme.legend == LegendPosition::Bottom {
        let (_, h, _) = fill_legend_bottom(&fills, theme, 0.0, 0.0, inner_w);
        if h > 0.0 {
            h + ty.legend * 0.4
        } else {
            0.0
        }
    } else {
        0.0
    };
    let legend_bottom_h = legend_rows_bottom.len() as f64 * ty.legend * 1.7 + fill_bottom_h;

    // Tick labels and axis titles: the y labels' width before the panels' sizes are known, over
    // every tick count `fitted_ticks` can choose (a shorter panel takes fewer, wider labels:
    // 7.5 where 8 was).
    let y_ticks: Vec<Vec<(f64, String)>> = domains
        .iter()
        .flat_map(|(_, yd)| {
            (2..=8).map(|target| axis_ticks(&figure.y, *yd, true, target, &theme.numbers))
        })
        .collect();
    let y_label_w = y_ticks
        .iter()
        .flatten()
        .map(|(_, l)| text::width(l, ty.tick, false))
        .fold(0.0, f64::max);
    // A scene draws its own axes inside its panel: no 2-D tick labels or titles are laid out.
    let in_scene = figure.scene.is_some();
    let y_label_w = if in_scene { 0.0 } else { y_label_w };
    let x_label_h = if in_scene { 0.0 } else { ty.tick * 1.3 };
    let (y_title, x_title) = if in_scene || !theme.titles.axes {
        (String::new(), String::new())
    } else {
        (axis_title(&figure.y), axis_title(&figure.x))
    };
    let y_title_w = if y_title.is_empty() {
        0.0
    } else {
        ty.axis_title * 1.5
    };
    let x_title_h = if x_title.is_empty() {
        0.0
    } else {
        ty.axis_title * 1.6
    };

    // Strips: a column strip on top of each panel; a grid's row strip on the right.
    let strip_lines = |key: &PanelKey| -> (Vec<String>, Option<String>) {
        let mut top = Vec::new();
        let mut side = None;
        match &figure.facet {
            None => {}
            Some(Facet::Grid { rows, cols, .. }) => {
                // A strip names the level; the variable is named once, in the figure's
                // description and the facet itself.
                if let Some(c) = cols {
                    top.push(key.level_of(&c.column).unwrap_or("").to_string());
                }
                if let Some(r) = rows {
                    side = Some(key.level_of(&r.column).unwrap_or("").to_string());
                }
            }
            Some(Facet::Wrap { variables, .. }) => {
                top.push(
                    variables
                        .iter()
                        .map(|v| key.level_of(&v.column).unwrap_or("").to_string())
                        .collect::<Vec<_>>()
                        .join(" · "),
                );
            }
        }
        for note in figure
            .panel_notes
            .iter()
            .filter(|n| n.panel == *key && !key.0.is_empty())
        {
            top.push(note.text.clone());
        }
        (top, side)
    };
    let strips: Vec<(Vec<String>, Option<String>)> = panels.iter().map(strip_lines).collect();
    let side_strip_w = if strips.iter().any(|s| s.1.is_some()) {
        ty.strip * 1.8
    } else {
        0.0
    };

    // The notes, wrapped; their height is known before the panels are placed.
    for extension in &figure.extensions {
        if !supported.contains(&extension.capability.as_str()) {
            rendered.push(format!(
                "the optional extension `{}` is not drawn by this renderer",
                extension.capability
            ));
        }
    }
    // A colour bar that cannot hold every declared level's label says which it left out
    // (issue #360). Its labels depend only on the scale, the theme and the figure's width.
    let unlabelled = match theme.legend {
        LegendPosition::Right => fill_legend(&fills, theme, 0.0, 0.0).1,
        LegendPosition::Bottom => fill_legend_bottom(&fills, theme, 0.0, 0.0, inner_w).2,
        LegendPosition::Hidden => Vec::new(),
    };
    rendered.extend(unlabelled_note(&unlabelled));
    // A scene's facts (holes, cells cut by the box) depend on its data and box, never on where it
    // is placed: found before the notes' space is reserved, so each is printed.
    // Its lifted glyphs' outcomes depend on the panel's scale: counted here to reserve their
    // lines, and replaced by the panel's own when the scene is drawn.
    let mut glyph_notes = 0..0;
    if let Some(scene) = &figure.scene {
        let styles = layer_styles(figure, theme);
        let drawn = crate::surface::draw(
            figure,
            scene,
            theme,
            &fills,
            (0.0, 0.0, width, height),
            "#000000",
            &|layer| glyph_style(figure, theme, &styles, layer),
        )
        .map_err(|m| RenderError::Invalid(vec![m]))?;
        rendered.extend(drawn.notes);
        glyph_notes = rendered.len()..rendered.len() + drawn.glyph_notes.len();
        rendered.extend(drawn.glyph_notes);
    }
    let notes_preview = figure_notes(figure, &rendered);
    let mut note_lines = printed_notes(theme.notes, &notes_preview, ty.note, inner_w);
    if figure.scene.is_some() {
        // Issue #373: the notes take what the scene's minimum leaves, the last line counting the
        // rest; at least that line is printed.
        let room = height
            - 2.0 * margin
            - title_h
            - footer_h
            - legend_bottom_h
            - MIN_SCENE_HEIGHT_SHARE * height;
        let fit = ((room - ty.note * 0.6) / (ty.note * 1.35)).floor().max(1.0) as usize;
        if note_lines.len() > fit {
            let keep = fit - 1;
            let extra = note_lines.len() - keep;
            note_lines.truncate(keep);
            note_lines.push(format!("{extra} more note lines in the figure's metadata"));
        }
    }
    let notes_h = if note_lines.is_empty() {
        0.0
    } else {
        note_lines.len() as f64 * ty.note * 1.35 + ty.note * 0.6
    };

    let plot_top = margin + title_h;
    let plot_bottom = height - margin - footer_h - notes_h - legend_bottom_h;
    let plot_left = margin + y_title_w + y_label_w + TICK + 4.0;
    let plot_right = width
        - margin
        - if legend_w > 0.0 {
            legend_w + theme.spacing.legend_gap
        } else {
            0.0
        }
        - side_strip_w;
    let gap = theme.spacing.panel_gap;
    let gap_x = gap + if free_y { y_label_w + TICK + 4.0 } else { 0.0 };
    let block_w = plot_right - plot_left;
    let mut panel_w = (block_w - gap_x * (grid.cols as f64 - 1.0)) / grid.cols as f64;
    // A strip's text wraps to its panel's width rather than being cut.
    let wrap_strips = |panel_w: f64| -> (Vec<Strip>, f64) {
        let wrapped: Vec<Strip> = strips
            .iter()
            .map(|(top, side)| {
                // Each line wraps to two at most, the second shortened where it still does not
                // fit.
                let limit = (panel_w - 8.0).max(20.0);
                let wrapped = top
                    .iter()
                    .flat_map(|line| {
                        let mut lines = text::wrap(line, ty.strip, limit);
                        if lines.len() > 2 {
                            let rest = lines[1..].concat();
                            lines.truncate(1);
                            lines.push(clip_text(&rest, ty.strip, limit));
                        }
                        lines
                    })
                    .collect();
                (wrapped, side.clone())
            })
            .collect();
        let strip_rows = wrapped.iter().map(|s| s.0.len()).max().unwrap_or(0);
        let strip_h = if strip_rows > 0 {
            strip_rows as f64 * ty.strip * 1.35 + ty.strip * 0.5
        } else {
            0.0
        };
        (wrapped, strip_h)
    };
    let (mut strips, mut strip_h) = wrap_strips(panel_w);
    // Discrete x labels wider than their band are angled at 40 degrees rather than run together;
    // the height they take is reserved below the panels.
    const ANGLE_SIN: f64 = 0.642_787_609_686_539_3;
    let angled_x = match &figure.x {
        Scale::Discrete { levels, .. } if !levels.is_empty() => {
            let band = panel_w / (levels.len() as f64 + 0.2);
            levels
                .iter()
                .any(|l| text::width(l, ty.tick, false) > band * 0.95)
        }
        _ => false,
    };
    let x_label_h = if angled_x {
        let widest = match &figure.x {
            Scale::Discrete { levels, .. } => levels
                .iter()
                .map(|l| text::width(l, ty.tick, false))
                .fold(0.0, f64::max),
            _ => 0.0,
        };
        widest * ANGLE_SIN + ty.tick * 1.3
    } else {
        x_label_h
    };
    let gap_y_of = |strip_h: f64| gap + strip_h + if free_x { x_label_h + TICK } else { 0.0 };
    let mut gap_y = gap_y_of(strip_h);
    let block_h = plot_bottom - plot_top - x_label_h - TICK - x_title_h;
    let panel_h_of = |strip_h: f64, gap_y: f64| {
        (block_h - strip_h - gap_y * (grid.rows as f64 - 1.0)) / grid.rows as f64
    };
    let mut panel_h = panel_h_of(strip_h, gap_y);
    if panel_w < 40.0 || panel_h < 30.0 {
        return Err(RenderError::TooSmall(format!(
            "{width}x{height} leaves {}x{} pixels for each of {} panels ({}x{}); give a larger size",
            panel_w.max(0.0).round(),
            panel_h.max(0.0).round(),
            panels.len(),
            grid.rows,
            grid.cols
        )));
    }
    // A declared equal aspect (issue #360) shrinks each panel along one side until a unit of x is
    // as long as a unit of y; the domains are the figure's, never widened. Strips wrapped to a
    // narrower panel may take another line, which shortens the panels; a second pass takes that.
    let mut block_offset = (0.0, 0.0);
    let mut pixels_per_unit = None;
    if figure.aspect == Some(Aspect::Equal) {
        let (sx, sy) = (shared_x.hi - shared_x.lo, shared_y.hi - shared_y.lo);
        let available_w = panel_w;
        let mut k = 0.0;
        for _ in 0..2 {
            k = (available_w / sx).min(panel_h / sy);
            let (rewrapped, h) = wrap_strips(k * sx);
            if h > strip_h {
                strips = rewrapped;
                strip_h = h;
                gap_y = gap_y_of(strip_h);
                panel_h = panel_h_of(strip_h, gap_y);
            } else {
                strips = rewrapped;
                break;
            }
        }
        k = k.min(panel_h / sy);
        panel_w = k * sx;
        panel_h = k * sy;
        pixels_per_unit = Some(k);
        let cols = grid.cols as f64;
        let rows = grid.rows as f64;
        block_offset = (
            0.5 * (block_w - (cols * panel_w + gap_x * (cols - 1.0))),
            0.5 * (block_h - (strip_h + rows * panel_h + gap_y * (rows - 1.0))),
        );
    }
    // Ticks as many as each panel's size holds.
    let y_ticks: Vec<Vec<(f64, String)>> = domains
        .iter()
        .map(|(_, yd)| fitted_ticks(&figure.y, *yd, true, panel_h, ty.tick, &theme.numbers))
        .collect();
    let x_ticks: Vec<Vec<(f64, String)>> = domains
        .iter()
        .map(|(xd, _)| fitted_ticks(&figure.x, *xd, false, panel_w, ty.tick, &theme.numbers))
        .collect();
    let last_row_of_col = |c: usize| {
        grid.cells
            .iter()
            .filter(|(_, cc)| *cc == c)
            .map(|(r, _)| *r)
            .max()
            .unwrap_or(0)
    };
    let mut placed = Vec::new();
    for (i, key) in panels.iter().enumerate() {
        let (r, c) = grid.cells[i];
        let (xd, yd) = domains[i];
        placed.push(Panel {
            x_reverse: figure.x.reversed(),
            y_reverse: figure.y.reversed(),
            key: key.clone(),
            x: plot_left + block_offset.0 + c as f64 * (panel_w + gap_x),
            y: plot_top + block_offset.1 + strip_h + r as f64 * (panel_h + gap_y),
            w: panel_w,
            h: panel_h,
            xd,
            yd,
            show_x_labels: free_x || r == last_row_of_col(c),
            show_y_labels: free_y || c == 0,
            strip: strips[i].0.clone(),
            row_strip: if c == grid.cols - 1 {
                strips[i].1.clone()
            } else {
                None
            },
        });
    }

    let styles = layer_styles(figure, theme);
    let mut elements = vec![Element::Rect {
        x: 0.0,
        y: 0.0,
        w: width,
        h: height,
        fill: Some(Fill::solid(&colors.background)),
        stroke: None,
        data: Vec::new(),
    }];
    for (i, line) in title_lines.iter().enumerate() {
        elements.push(Element::Text {
            x: margin,
            y: margin + text::ascent(ty.title) + i as f64 * ty.title * 1.3,
            text: line.clone(),
            size: ty.title,
            anchor: Anchor::Start,
            bold: true,
            color: colors.text.clone(),
            opacity: 1.0,
            rotate: 0.0,
        });
    }
    let mut clips = Vec::new();
    let mut scenes = Vec::new();
    for (i, panel) in placed.iter().enumerate() {
        // A 3-D scene fills its panel with its own box, axes and surfaces.
        if let Some(scene) = &figure.scene {
            let fallback = surface_fallback_colour(theme);
            let drawn = crate::surface::draw(
                figure,
                scene,
                theme,
                &fills,
                (panel.x, panel.y, panel.w, panel.h),
                &fallback,
                &|layer| glyph_style(figure, theme, &styles, layer),
            )
            .map_err(|m| RenderError::Invalid(vec![m]))?;
            scenes.extend(drawn.outcomes);
            rendered.splice(glyph_notes.clone(), drawn.glyph_notes);
            glyphs.extend(drawn.glyphs);
            elements.push(Element::Group {
                id: Some(format!("panel-{}", panel_slug(&panel.key))),
                class: Some("panel scene".into()),
                title: None,
                clip: None,
                data: vec![
                    ("projection".into(), scene.camera.projection.name().into()),
                    ("azimuth".into(), num(scene.camera.azimuth_deg)),
                    ("elevation".into(), num(scene.camera.elevation_deg)),
                ],
                children: drawn.elements,
            });
            continue;
        }
        let mut panel_children = vec![Element::Rect {
            x: panel.x,
            y: panel.y,
            w: panel.w,
            h: panel.h,
            fill: Some(Fill::solid(&colors.panel)),
            stroke: None,
            data: Vec::new(),
        }];
        let xt = &x_ticks[i];
        let yt = &y_ticks[i];
        if theme.major_grid {
            let mut d = String::new();
            for (t, _) in xt {
                let x = panel.px(*t);
                d.push_str(&polyline(&[(x, panel.y), (x, panel.y + panel.h)]));
                d.push(' ');
            }
            for (t, _) in yt {
                let y = panel.py(*t);
                d.push_str(&polyline(&[(panel.x, y), (panel.x + panel.w, y)]));
                d.push(' ');
            }
            if !d.is_empty() {
                panel_children.push(Element::Path {
                    d: d.trim_end().to_string(),
                    fill: None,
                    stroke: Some(Stroke::solid(&colors.grid, theme.lines.grid)),
                    data: Vec::new(),
                });
            }
        }
        let clip_id = format!("clip-{}", i);
        clips.push(Clip {
            id: clip_id.clone(),
            x: panel.x,
            y: panel.y,
            w: panel.w,
            h: panel.h,
        });
        let mut data_children = Vec::new();
        // Extensions a registered drawer knows, beneath the layers.
        let geometry = PanelGeometry {
            x: panel.x,
            y: panel.y,
            w: panel.w,
            h: panel.h,
            x_domain: (panel.xd.lo, panel.xd.hi),
            y_domain: (panel.yd.lo, panel.yd.hi),
            x_scale: figure.x.clone(),
            y_scale: figure.y.clone(),
            key: panel.key.clone(),
        };
        for extension in &figure.extensions {
            if let Some(drawer) = drawers
                .iter()
                .find(|d| d.capability() == extension.capability)
            {
                let elements = drawer
                    .draw(&extension.payload, &geometry, theme)
                    .map_err(|m| RenderError::Extension(extension.capability.clone(), m))?;
                data_children.push(Element::Group {
                    id: Some(format!(
                        "extension-{}-{}",
                        extension.capability.replace('/', "-"),
                        panel_slug(&panel.key)
                    )),
                    class: Some("extension".into()),
                    title: Some(extension.capability.clone()),
                    clip: None,
                    data: Vec::new(),
                    children: elements,
                });
            }
        }
        for layer in &figure.layers {
            let Some(style) = styles.get(&layer.id) else {
                continue;
            };
            if let Some(element) = draw_layer(
                figure,
                theme,
                panel,
                layer,
                style,
                &fills,
                &mut rendered,
                &mut glyphs,
            ) {
                data_children.push(element);
            }
        }
        for annotation in &figure.annotations {
            if annotation.panel.as_ref().is_some_and(|p| *p != panel.key) {
                continue;
            }
            let (Some(tx), Some(ty_)) = (
                figure.x.transform().apply(annotation.x),
                figure.y.transform().apply(annotation.y),
            ) else {
                continue;
            };
            data_children.push(text_el(
                panel.px(tx),
                panel.py(ty_),
                &annotation.text,
                ty.note,
                Anchor::Start,
                &colors.text,
            ));
        }
        if panel_row_empty(figure, &panel.key) {
            data_children.push(text_el(
                panel.x + panel.w / 2.0,
                panel.y + panel.h / 2.0,
                "no data in this panel",
                ty.note,
                Anchor::Middle,
                &colors.muted,
            ));
        }
        panel_children.push(Element::Group {
            id: Some(format!("data-{}", panel_slug(&panel.key))),
            class: Some("data".into()),
            title: None,
            clip: Some(clip_id),
            data: Vec::new(),
            children: data_children,
        });
        // Axes: a frame on the left and bottom, ticks and labels where the panel shows them.
        let axis = Stroke::solid(&colors.axis, theme.lines.axis);
        panel_children.push(Element::Path {
            d: polyline(&[
                (panel.x, panel.y),
                (panel.x, panel.y + panel.h),
                (panel.x + panel.w, panel.y + panel.h),
            ]),
            fill: None,
            stroke: Some(axis.clone()),
            data: Vec::new(),
        });
        let mut tick_d = String::new();
        for (t, label) in xt {
            let x = panel.px(*t);
            tick_d.push_str(&polyline(&[
                (x, panel.y + panel.h),
                (x, panel.y + panel.h + TICK),
            ]));
            tick_d.push(' ');
            if panel.show_x_labels && angled_x {
                panel_children.push(Element::Text {
                    x: x + text::ascent(ty.tick) * 0.3,
                    y: panel.y + panel.h + TICK + text::ascent(ty.tick) * 0.6,
                    text: label.clone(),
                    size: ty.tick,
                    anchor: Anchor::End,
                    bold: false,
                    color: colors.text.clone(),
                    opacity: 1.0,
                    rotate: -40.0,
                });
            } else if panel.show_x_labels {
                panel_children.push(text_el(
                    x,
                    panel.y + panel.h + TICK + text::ascent(ty.tick) + 1.0,
                    label,
                    ty.tick,
                    Anchor::Middle,
                    &colors.text,
                ));
            }
        }
        for (t, label) in yt {
            let y = panel.py(*t);
            tick_d.push_str(&polyline(&[(panel.x - TICK, y), (panel.x, y)]));
            tick_d.push(' ');
            if panel.show_y_labels {
                panel_children.push(text_el(
                    panel.x - TICK - 3.0,
                    y + text::ascent(ty.tick) * 0.35,
                    label,
                    ty.tick,
                    Anchor::End,
                    &colors.text,
                ));
            }
        }
        if !tick_d.is_empty() {
            panel_children.push(Element::Path {
                d: tick_d.trim_end().to_string(),
                fill: None,
                stroke: Some(axis),
                data: Vec::new(),
            });
        }
        if !panel.strip.is_empty() {
            panel_children.push(Element::Rect {
                x: panel.x,
                y: panel.y - strip_h,
                w: panel.w,
                h: strip_h - 2.0,
                fill: Some(Fill::solid(&colors.strip_background)),
                stroke: None,
                data: Vec::new(),
            });
            for (k, line) in panel.strip.iter().enumerate() {
                let clipped = clip_text(line, ty.strip, panel.w - 6.0);
                panel_children.push(Element::Text {
                    x: panel.x + panel.w / 2.0,
                    y: panel.y - strip_h
                        + ty.strip * 0.25
                        + text::ascent(ty.strip)
                        + k as f64 * ty.strip * 1.35,
                    text: clipped,
                    size: ty.strip,
                    anchor: Anchor::Middle,
                    bold: k == 0,
                    color: colors.strip_text.clone(),
                    opacity: 1.0,
                    rotate: 0.0,
                });
            }
        }
        if let Some(side) = &panel.row_strip {
            panel_children.push(Element::Rect {
                x: panel.x + panel.w + 2.0,
                y: panel.y,
                w: side_strip_w - 2.0,
                h: panel.h,
                fill: Some(Fill::solid(&colors.strip_background)),
                stroke: None,
                data: Vec::new(),
            });
            let cx = panel.x + panel.w + 2.0 + (side_strip_w - 2.0) / 2.0;
            let cy = panel.y + panel.h / 2.0;
            panel_children.push(Element::Text {
                x: cx,
                y: cy,
                text: clip_text(side, ty.strip, panel.h - 6.0),
                size: ty.strip,
                anchor: Anchor::Middle,
                bold: true,
                color: colors.strip_text.clone(),
                opacity: 1.0,
                rotate: 90.0,
            });
        }
        elements.push(Element::Group {
            id: Some(format!("panel-{}", panel_slug(&panel.key))),
            class: Some("panel".into()),
            title: (!panel.key.0.is_empty()).then(|| panel.key.describe()),
            clip: None,
            data: match pixels_per_unit {
                Some(k) => vec![
                    ("aspect".into(), Aspect::Equal.name().into()),
                    ("pixels-per-unit".into(), num(k)),
                ],
                None => Vec::new(),
            },
            children: panel_children,
        });
    }
    // Axis titles, centred on the panel block.
    let block_left = plot_left + block_offset.0;
    let block_right = placed.iter().map(|p| p.x + p.w).fold(block_left, f64::max);
    let block_top = placed.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
    let block_bottom = placed.iter().map(|p| p.y + p.h).fold(0.0, f64::max);
    if !x_title.is_empty() {
        elements.push(text_el(
            (block_left + block_right) / 2.0,
            block_bottom + TICK + x_label_h + text::ascent(ty.axis_title) + 4.0,
            &clip_text(&x_title, ty.axis_title, block_right - block_left),
            ty.axis_title,
            Anchor::Middle,
            &colors.text,
        ));
    }
    if !y_title.is_empty() {
        // The title stays beside the block where an aspect moved it.
        let x = margin + text::ascent(ty.axis_title) + block_offset.0;
        let y = (block_top + block_bottom) / 2.0;
        elements.push(Element::Text {
            x,
            y,
            text: clip_text(&y_title, ty.axis_title, block_bottom - block_top),
            size: ty.axis_title,
            anchor: Anchor::Middle,
            bold: false,
            color: colors.text.clone(),
            opacity: 1.0,
            rotate: -90.0,
        });
    }
    // Legend.
    if (!entries.is_empty() || figure.fill.is_some()) && theme.legend != LegendPosition::Hidden {
        let mut legend = Vec::new();
        let row_h = ty.legend * 1.7;
        let place = |x: f64, y: f64, entry: &LegendEntry, legend: &mut Vec<Element>| {
            let Some(style) = styles.get(&entry.layer) else {
                return;
            };
            let cy = y - text::ascent(ty.legend) * 0.35;
            match &entry.geom {
                Geom::Ribbon
                | Geom::Area { .. }
                | Geom::Rect
                | Geom::Bar { .. }
                | Geom::Reference {
                    line: ReferenceLine::VerticalBand { .. },
                } => legend.push(Element::Rect {
                    x,
                    y: cy - ty.legend * 0.45,
                    w: swatch - 6.0,
                    h: ty.legend * 0.9,
                    fill: Some(Fill {
                        color: style.color.clone(),
                        opacity: if matches!(
                            entry.geom,
                            Geom::Ribbon | Geom::Area { .. } | Geom::Reference { .. }
                        ) {
                            theme.interval_opacity.max(0.3)
                        } else {
                            0.75
                        },
                    }),
                    stroke: None,
                    data: Vec::new(),
                }),
                Geom::Vector => {
                    let arrow = crate::arrow::arrow_v1(
                        (x, cy),
                        (x + swatch - 6.0, cy),
                        ty.legend * 0.6,
                        entry.headed,
                    );
                    let color = if entry.inked {
                        &theme.colors.text
                    } else {
                        &style.color
                    };
                    if let Some(shaft) = arrow.shaft {
                        legend.push(Element::Path {
                            d: polyline(&shaft),
                            fill: None,
                            stroke: Some(Stroke {
                                opacity: style.opacity,
                                ..Stroke::solid(color, theme.lines.data)
                            }),
                            data: Vec::new(),
                        });
                    }
                    if let Some(head) = arrow.head {
                        legend.push(Element::Path {
                            d: polygon(&head),
                            fill: Some(Fill {
                                color: color.clone(),
                                opacity: style.opacity,
                            }),
                            stroke: None,
                            data: Vec::new(),
                        });
                    }
                }
                Geom::Line | Geom::Step { .. } | Geom::Segment | Geom::Reference { .. } => legend
                    .push(Element::Path {
                        d: polyline(&[(x, cy), (x + swatch - 6.0, cy)]),
                        fill: None,
                        stroke: Some(Stroke {
                            color: style.color.clone(),
                            width: theme.lines.data,
                            dash: dash_pixels(style.dash, theme.lines.data),
                            opacity: style.opacity,
                        }),
                        data: Vec::new(),
                    }),
                // Whiskers alone are drawn as a whisker, never as the disc a point would be.
                Geom::ErrorBar => {
                    let half = theme.spacing.marker_size;
                    let mid = x + (swatch - 6.0) / 2.0;
                    legend.push(Element::Path {
                        d: whisker((mid, cy - half), (mid, cy + half), half * 0.45),
                        fill: None,
                        stroke: Some(Stroke {
                            color: style.color.clone(),
                            width: theme.lines.interval,
                            dash: dash_pixels(style.dash, theme.lines.interval),
                            opacity: style.opacity,
                        }),
                        data: Vec::new(),
                    });
                }
                _ => {
                    let shape = if style.shape == MarkerShape::None {
                        MarkerShape::Disc
                    } else {
                        style.shape
                    };
                    legend.push(mark_element(
                        style,
                        shape,
                        x + (swatch - 6.0) / 2.0,
                        cy,
                        theme.spacing.marker_size,
                        theme.lines.interval,
                        None,
                    ));
                }
            }
            legend.push(text_el(
                x + swatch,
                y,
                &clip_text(&entry.name, ty.legend, legend_w.max(inner_w) - swatch),
                ty.legend,
                Anchor::Start,
                &colors.text,
            ));
        };
        match theme.legend {
            LegendPosition::Right => {
                let x = width - margin - legend_w;
                for (i, entry) in entries.iter().enumerate() {
                    place(
                        x,
                        plot_top + strip_h + text::ascent(ty.legend) + i as f64 * row_h,
                        entry,
                        &mut legend,
                    );
                }
            }
            LegendPosition::Bottom => {
                let top = plot_bottom + 2.0;
                for (r, row) in legend_rows_bottom.iter().enumerate() {
                    let mut x = margin;
                    for &i in row {
                        let y = top + text::ascent(ty.legend) + r as f64 * row_h;
                        place(x, y, &entries[i], &mut legend);
                        x += text::width(&entries[i].name, ty.legend, false) + swatch + 18.0;
                    }
                }
                let below = top + legend_rows_bottom.len() as f64 * row_h + ty.legend * 0.4;
                legend.extend(fill_legend_bottom(&fills, theme, margin, below, inner_w).0);
            }
            LegendPosition::Hidden => {}
        }
        if theme.legend == LegendPosition::Right {
            let top = plot_top + strip_h + entries.len() as f64 * row_h + ty.legend;
            legend.extend(fill_legend(&fills, theme, width - margin - legend_w, top).0);
        }
        elements.push(Element::Group {
            id: Some("legend".into()),
            class: Some("legend".into()),
            title: Some("legend".into()),
            clip: None,
            data: Vec::new(),
            children: legend,
        });
    }
    // Notes: recomputed now that drawing may have added rendered-view facts.
    let notes = figure_notes(figure, &rendered);
    let mut lines = printed_notes(theme.notes, &notes, ty.note, inner_w);
    if lines.len() > note_lines.len() {
        // A fact found while drawing (a reference outside the scale) is still printed: it
        // takes the space the notes were given, and the figure says so.
        let keep = note_lines.len().saturating_sub(1);
        let extra = lines.len() - keep;
        lines.truncate(keep);
        lines.push(format!("{extra} more note lines in the figure's metadata"));
    }
    let notes_top = height - margin - footer_h - notes_h + ty.note * 0.6;
    let mut note_elements = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        note_elements.push(text_el(
            margin,
            notes_top + text::ascent(ty.note) + i as f64 * ty.note * 1.35,
            line,
            ty.note,
            Anchor::Start,
            &colors.muted,
        ));
    }
    if !note_elements.is_empty() {
        elements.push(Element::Group {
            id: Some("notes".into()),
            class: Some("notes".into()),
            title: Some("notes".into()),
            clip: None,
            data: Vec::new(),
            children: note_elements,
        });
    }
    // Footer caption, inside the canvas so a crop of the margins keeps it.
    if !footer_lines.is_empty() {
        let top = height - margin - footer_lines.len() as f64 * ty.footer * 1.35;
        let children = footer_lines
            .iter()
            .enumerate()
            .map(|(i, line)| {
                text_el(
                    margin,
                    top + text::ascent(ty.footer) + i as f64 * ty.footer * 1.35,
                    line,
                    ty.footer,
                    Anchor::Start,
                    &colors.footer,
                )
            })
            .collect();
        elements.push(Element::Group {
            id: Some("footer".into()),
            class: Some("footer".into()),
            title: Some("figure provenance".into()),
            clip: None,
            data: Vec::new(),
            children,
        });
    }
    // Watermark: a presentation status, drawn over the panels.
    let watermark = settings
        .watermark
        .clone()
        .or_else(|| theme.watermark.text.clone())
        .or_else(|| {
            settings
                .status
                .as_deref()
                .and_then(|status| theme.watermark.lifecycle.of(status))
                .map(str::to_string)
        });
    if let (true, Some(mark)) = (theme.watermark.visible, watermark) {
        elements.push(Element::Group {
            id: Some("watermark".into()),
            class: Some("watermark".into()),
            title: Some(format!("watermark: {mark}")),
            clip: None,
            data: Vec::new(),
            children: vec![Element::Text {
                x: width / 2.0,
                y: height / 2.0 + text::ascent(theme.watermark.size) * 0.35,
                text: mark,
                size: theme.watermark.size,
                anchor: Anchor::Middle,
                bold: true,
                color: colors.watermark.clone(),
                opacity: theme.watermark.opacity,
                rotate: -theme.watermark.angle,
            }],
        });
    }
    let description = describe(figure, &notes);
    let mut metadata = serde_json::json!({
        "schema": crate::RENDERED_METADATA_SCHEMA,
        "renderer": {"name": "mantra-plot-render", "version": crate::VERSION},
        "figure_digest": exact.digest(),
        "theme": {"name": theme.name, "digest": resolved.digest, "base": resolved.base, "patches": resolved.patch_digests},
        "settings": {"width": width, "height": height, "dpi": settings.dpi, "font": text::FAMILY},
        "provenance": exact.provenance,
        "figure_id": settings.figure_id,
        "status": settings.status,
        "footer": footer,
        "notes": if shown.is_some() { figure_notes(exact, &rendered) } else { notes },
        "rendered_notes": rendered,
    });
    if !applied.is_empty() {
        metadata["display_labels"] = serde_json::json!(applied);
    }
    let mut family = vec![theme.typography.family.clone()];
    family.extend(theme.typography.fallback.iter().cloned());
    Ok((
        Scene {
            width,
            height,
            title: figure.title.clone(),
            description,
            metadata,
            font_family: family.join(", "),
            clips,
            elements,
        },
        rendered,
        applied,
        glyphs,
        scenes,
    ))
}

fn panel_row_empty(figure: &Figure, key: &PanelKey) -> bool {
    !key.0.is_empty() && figure.panel_row_count(key) == 0
}

fn transform_word(t: Transform) -> &'static str {
    match t {
        Transform::Linear => "linear",
        Transform::Log10 => "log10",
        Transform::Sqrt => "square-root",
    }
}

/// `text` shortened with an ellipsis to fit `limit`; never silently cut.
fn clip_text(text: &str, size: f64, limit: f64) -> String {
    if text::width(text, size, false) <= limit {
        return text.to_string();
    }
    let mut out: String = text.to_string();
    while !out.is_empty() && text::width(&format!("{out}…"), size, false) > limit {
        out.pop();
    }
    format!("{out}…")
}

fn describe(figure: &Figure, notes: &[String]) -> String {
    let mut parts = vec![figure.title.clone()];
    if let Some(analysis) = &figure.analysis {
        parts.push(format!("analysis {analysis}"));
    }
    parts.push(format!(
        "x: {}; y: {}",
        axis_title(&figure.x),
        axis_title(&figure.y)
    ));
    let layers: Vec<String> = figure
        .layers
        .iter()
        .map(|l| {
            let rows = l
                .table
                .as_ref()
                .and_then(|t| figure.table(t))
                .map_or(0, |t| t.rows());
            format!(
                "{} ({}, {}, {rows} rows)",
                l.name,
                l.role.word(),
                l.geom.name()
            )
        })
        .collect();
    parts.push(format!("layers: {}", layers.join("; ")));
    if !notes.is_empty() {
        parts.push(format!("notes: {}", notes.join("; ")));
    }
    parts.join(". ")
}

#[cfg(test)]
mod tests {
    use super::{isotonic, spread_labels};

    /// The least total squared displacement over every placement on a fine grid that keeps the
    /// gaps and bounds: a brute-force reference for `spread_labels`.
    fn brute_force(s: &[f64], gaps: &[f64], lo: f64, hi: f64) -> f64 {
        let step = 0.05;
        let mut best = f64::INFINITY;
        let n = ((hi - lo) / step).round() as usize;
        let grid = |i: usize| lo + i as f64 * step;
        for a in 0..=n {
            for b in 0..=n {
                for c in 0..=n {
                    let z = [grid(a), grid(b), grid(c)];
                    if z[1] - z[0] >= gaps[0] - 1e-9 && z[2] - z[1] >= gaps[1] - 1e-9 {
                        let cost: f64 = z.iter().zip(s).map(|(z, s)| (z - s).powi(2)).sum();
                        best = best.min(cost);
                    }
                }
            }
        }
        best
    }

    #[test]
    fn isotonic_pools_violators_and_keeps_an_ordered_sequence() {
        assert_eq!(isotonic(&[1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
        assert_eq!(isotonic(&[3.0, 1.0, 2.0]), [2.0, 2.0, 2.0]);
        assert_eq!(isotonic(&[1.0, 4.0, 2.0, 5.0]), [1.0, 3.0, 3.0, 5.0]);
        assert!(isotonic(&[]).is_empty());
    }

    #[test]
    fn labels_move_least_keep_their_order_gaps_and_bounds_or_say_they_cannot() {
        // Nothing overlaps: the places themselves, to the bit.
        let s = [0.0, 20.0, 40.0];
        assert_eq!(spread_labels(&s, &[10.0, 10.0], 0.0, 40.0).unwrap(), s);
        // More gap than room.
        assert_eq!(spread_labels(&s, &[25.0, 25.0], 0.0, 40.0), None);
        for (s, gaps, lo, hi) in [
            ([5.0, 6.0, 7.0], [3.0, 3.0], 0.0, 12.0),
            ([0.0, 0.5, 9.0], [3.0, 3.0], 0.0, 12.0),
            ([10.0, 11.0, 12.0], [2.5, 4.0], 0.0, 12.0),
            ([0.0, 0.0, 0.0], [2.0, 2.0], -1.0, 12.0),
        ] {
            let z = spread_labels(&s, &gaps, lo, hi).unwrap();
            assert!(z[0] >= lo - 1e-12 && z[2] <= hi + 1e-12, "{z:?}");
            assert!(z[1] - z[0] >= gaps[0] - 1e-12 && z[2] - z[1] >= gaps[1] - 1e-12);
            let cost: f64 = z.iter().zip(&s).map(|(z, s)| (z - s).powi(2)).sum();
            let reference = brute_force(&s, &gaps, lo, hi);
            assert!(
                cost <= reference + 1e-9,
                "{s:?}: {cost} > {reference} ({z:?})"
            );
        }
    }
}
