//! A surface in a declared box through a declared camera (issue #361, `docs/plotting.md`,
//! "Surfaces"): the display map from data to box coordinates, the projection, clipping to the
//! box's declared limits, the height-field painter's order and the box's back faces, axes and
//! labels. Everything a page shows is placed here; nothing is evaluated, interpolated or filled.

use crate::fill::Fills;
use crate::lift::{Lifted, Shape, Side, Tri};
use crate::scene::{polygon, polyline, Anchor, Element, Fill, Stroke};
use crate::text;
use mantra_plot_spec::theme::{MarkerShape, Theme};
use mantra_plot_spec::{
    DataTable, Figure, Geom, GlyphDisplay, GlyphOutcome, Layer, NumberFormat, OutOfRange,
    Projection, Scale, Scene3d, SceneOutcome, Shading, Transform, UNDERSIDE_SHADE,
};
use std::collections::BTreeMap;

pub(crate) type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn radians(degrees: f64) -> f64 {
    degrees * std::f64::consts::PI / 180.0
}

/// One axis's map from a data value to a box coordinate: the scale's transform, its plotted
/// domain onto `[-a/2, a/2]`, reversed where the scale is.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AxisMap {
    pub transform: Transform,
    pub lo: f64,
    pub hi: f64,
    pub extent: f64,
    pub reverse: bool,
}

impl AxisMap {
    /// The box coordinate of a transformed value.
    pub fn of_transformed(&self, t: f64) -> f64 {
        let f = (t - self.lo) / (self.hi - self.lo);
        let f = if self.reverse { 1.0 - f } else { f };
        (f - 0.5) * self.extent
    }

    pub fn of(&self, value: f64) -> Option<f64> {
        self.transform.apply(value).map(|t| self.of_transformed(t))
    }
}

/// A scale's plotted domain: its declared limits, or the values' range (unpadded: the box is the
/// data's), widened about a single value.
pub(crate) fn axis_domain(scale: &Scale, values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    let transform = scale.transform();
    if let Scale::Continuous {
        limits: Some([a, b]),
        ..
    } = scale
    {
        return Some((transform.apply(*a)?, transform.apply(*b)?));
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for t in values.filter_map(|v| transform.apply(v)) {
        lo = lo.min(t);
        hi = hi.max(t);
    }
    if lo > hi {
        return None;
    }
    if hi - lo <= f64::EPSILON * lo.abs().max(1.0) {
        let pad = if lo == 0.0 { 1.0 } else { lo.abs() * 0.1 };
        return Some((lo - pad, hi + pad));
    }
    Some((lo, hi))
}

/// The camera's frame: the page's right and up in the box, the direction toward the eye, and the
/// eye's distance under perspective.
#[derive(Debug, Clone, Copy)]
pub(crate) struct View {
    pub right: V3,
    pub up: V3,
    pub toward_eye: V3,
    pub distance: Option<f64>,
}

impl View {
    pub fn of(scene: &Scene3d) -> Self {
        let (a, e, r) = (
            radians(scene.camera.azimuth_deg),
            radians(scene.camera.elevation_deg),
            radians(scene.camera.roll_deg),
        );
        let (ca, sa, ce, se) = (libm::cos(a), libm::sin(a), libm::cos(e), libm::sin(e));
        let toward_eye = [ce * ca, ce * sa, se];
        let right0 = [-sa, ca, 0.0];
        let up0 = [-se * ca, -se * sa, ce];
        let (cr, sr) = (libm::cos(r), libm::sin(r));
        let mix = |p: V3, q: V3, a: f64, b: f64| {
            [
                a * p[0] + b * q[0],
                a * p[1] + b * q[1],
                a * p[2] + b * q[2],
            ]
        };
        Self {
            right: mix(right0, up0, cr, sr),
            up: mix(up0, right0, cr, -sr),
            toward_eye,
            distance: match scene.camera.projection {
                Projection::Orthographic => None,
                Projection::Perspective { distance } => Some(distance),
            },
        }
    }

    /// The eye's position, where it has one.
    pub fn eye(&self) -> Option<V3> {
        self.distance.map(|d| {
            [
                d * self.toward_eye[0],
                d * self.toward_eye[1],
                d * self.toward_eye[2],
            ]
        })
    }

    /// A box point on the camera's plane (up positive) and its nearness to the eye.
    pub fn project(&self, p: V3) -> (f64, f64, f64) {
        match self.distance {
            None => (dot(p, self.right), dot(p, self.up), dot(p, self.toward_eye)),
            Some(d) => {
                let w = d - dot(p, self.toward_eye);
                let k = d / w;
                (k * dot(p, self.right), k * dot(p, self.up), -w)
            }
        }
    }

    /// Whether the eye sees the side of a plane through `point` that `normal` points to.
    pub fn sees_side(&self, normal: V3, point: V3) -> bool {
        match self.eye() {
            None => dot(normal, self.toward_eye) >= 0.0,
            Some(e) => dot(normal, [e[0] - point[0], e[1] - point[1], e[2] - point[2]]) >= 0.0,
        }
    }

    /// Whether a box face with outward normal `normal` through `centre` faces away from the eye.
    pub fn back_facing(&self, normal: V3, centre: V3) -> bool {
        match self.eye() {
            None => dot(normal, self.toward_eye) < 0.0,
            Some(e) => {
                dot(
                    normal,
                    [e[0] - centre[0], e[1] - centre[1], e[2] - centre[2]],
                ) < 0.0
            }
        }
    }
}

/// The order cells along one axis are painted in, from their box-coordinate bounds: far to near
/// along the eye's direction (orthographic), or toward the eye's coordinate from each side, the
/// cell holding it last (perspective).
pub(crate) fn axis_order(bounds: &[(f64, f64)], toward: f64, eye: Option<f64>) -> Vec<usize> {
    let centre = |k: usize| 0.5 * (bounds[k].0 + bounds[k].1);
    let mut cells: Vec<usize> = (0..bounds.len()).collect();
    match eye {
        Some(e) => {
            let mut left: Vec<usize> = cells
                .iter()
                .copied()
                .filter(|&k| bounds[k].1 <= e)
                .collect();
            let mut right: Vec<usize> = cells
                .iter()
                .copied()
                .filter(|&k| bounds[k].0 >= e)
                .collect();
            let middle: Vec<usize> = cells
                .iter()
                .copied()
                .filter(|&k| bounds[k].0 < e && bounds[k].1 > e)
                .collect();
            left.sort_by(|a, b| centre(*a).total_cmp(&centre(*b)));
            right.sort_by(|a, b| centre(*b).total_cmp(&centre(*a)));
            left.extend(right);
            left.extend(middle);
            left
        }
        None => {
            cells.sort_by(|a, b| {
                if toward < 0.0 {
                    centre(*b).total_cmp(&centre(*a))
                } else {
                    centre(*a).total_cmp(&centre(*b))
                }
            });
            cells
        }
    }
}

/// Sutherland-Hodgman: the part of a convex polygon with `p[axis] <= bound` (`upper`) or
/// `p[axis] >= bound`.
fn clip_plane(points: &[V3], axis: usize, bound: f64, upper: bool) -> Vec<V3> {
    let inside = |p: &V3| {
        if upper {
            p[axis] <= bound
        } else {
            p[axis] >= bound
        }
    };
    let mut out = Vec::new();
    for k in 0..points.len() {
        let (a, b) = (points[k], points[(k + 1) % points.len()]);
        let (ia, ib) = (inside(&a), inside(&b));
        if ia {
            out.push(a);
        }
        if ia != ib {
            let t = (bound - a[axis]) / (b[axis] - a[axis]);
            out.push([
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                a[2] + t * (b[2] - a[2]),
            ]);
        }
    }
    out
}

/// A triangle cut to the box `[-half, half]`: the piece (fewer than three points when nothing is
/// left) and whether it was cut.
pub(crate) fn clip_to_box(triangle: [V3; 3], half: V3) -> (Vec<V3>, bool) {
    let within = |p: &V3| (0..3).all(|k| p[k].abs() <= half[k] * (1.0 + 1e-12));
    if triangle.iter().all(within) {
        return (triangle.to_vec(), false);
    }
    let mut polygon = triangle.to_vec();
    for (axis, h) in half.iter().enumerate() {
        for (bound, upper) in [(*h, true), (-*h, false)] {
            if polygon.len() >= 3 {
                polygon = clip_plane(&polygon, axis, bound, upper);
            }
        }
    }
    (polygon, true)
}

/// One surface layer read off its table: the sorted distinct x and y values and each vertex's
/// height and fill value (`None` where the row has none).
pub(crate) struct Grid {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    /// `z[j][i]` at (`xs[i]`, `ys[j]`).
    pub z: Vec<Vec<Option<f64>>>,
    pub fill: Vec<Vec<Option<f64>>>,
}

pub(crate) fn grid_of(table: &DataTable, layer: &Layer) -> Option<Grid> {
    let m = &layer.mapping;
    let column = |name: &Option<String>| name.as_ref().and_then(|n| table.column(n));
    let (xc, yc, zc) = (column(&m.x)?, column(&m.y)?, column(&m.z)?);
    let fc = column(&m.fill);
    let distinct = |c: &mantra_plot_spec::Column| {
        let mut v: Vec<f64> = (0..table.rows())
            .filter_map(|r| c.values.number_at(r))
            .collect();
        v.sort_by(f64::total_cmp);
        v.dedup();
        v
    };
    let (xs, ys) = (distinct(xc), distinct(yc));
    let mut z = vec![vec![None; xs.len()]; ys.len()];
    let mut fill = vec![vec![None; xs.len()]; ys.len()];
    for r in 0..table.rows() {
        let (x, y) = (xc.values.number_at(r)?, yc.values.number_at(r)?);
        let i = xs.binary_search_by(|v| v.total_cmp(&x)).ok()?;
        let j = ys.binary_search_by(|v| v.total_cmp(&y)).ok()?;
        z[j][i] = zc.values.number_at(r).filter(|v| v.is_finite());
        fill[j][i] = fc
            .and_then(|c| c.values.number_at(r))
            .filter(|v| v.is_finite());
    }
    Some(Grid { xs, ys, z, fill })
}

/// The page placement: the scene's plane scaled and centred in a rectangle.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Page {
    pub cx: f64,
    pub cy: f64,
    pub scale: f64,
}

impl Page {
    pub fn at(&self, (sx, sy): (f64, f64)) -> (f64, f64) {
        (self.cx + self.scale * sx, self.cy - self.scale * sy)
    }
}

/// The box's eight corners.
fn corners(half: V3) -> Vec<V3> {
    let mut out = Vec::new();
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                out.push([sx * half[0], sy * half[1], sz * half[2]]);
            }
        }
    }
    out
}

/// The scale that fits the projected box into `rect`, leaving `margin` pixels for labels.
pub(crate) fn fit(view: &View, half: V3, rect: (f64, f64, f64, f64), margin: f64) -> Page {
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for c in corners(half) {
        let (x, y, _) = view.project(c);
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
    }
    let (w, h) = (
        (rect.2 - 2.0 * margin).max(1.0),
        (rect.3 - 2.0 * margin).max(1.0),
    );
    let scale = (w / (x1 - x0)).min(h / (y1 - y0));
    Page {
        cx: rect.0 + 0.5 * rect.2 - scale * 0.5 * (x0 + x1),
        cy: rect.1 + 0.5 * rect.3 + scale * 0.5 * (y0 + y1),
        scale,
    }
}

/// An axis's ticks on its plotted domain: (transformed value, label).
fn axis_ticks(
    scale: &Scale,
    lo: f64,
    hi: f64,
    target: usize,
    numbers: &NumberFormat,
) -> Vec<(f64, String)> {
    let transform = scale.transform();
    let (a, b) = (transform.invert(lo), transform.invert(hi));
    let values = match scale {
        Scale::Continuous {
            breaks: Some(b), ..
        } => b.clone(),
        _ => crate::ticks::ticks(transform, a.min(b), a.max(b), target),
    };
    let step = match transform {
        Transform::Log10 => None,
        _ => (values.len() > 1).then(|| (values[1] - values[0]).abs()),
    };
    let span = hi - lo;
    let (places, shown): (Vec<f64>, Vec<f64>) = values
        .into_iter()
        .filter_map(|v| {
            let t = transform.apply(v)?;
            (t >= lo - 1e-9 * span && t <= hi + 1e-9 * span).then_some((t, v))
        })
        .unzip();
    let labels = crate::ticks::labels(&shown, step, scale.numbers().unwrap_or(numbers));
    places.into_iter().zip(labels).collect()
}

fn axis_title(scale: &Scale) -> String {
    match scale.unit() {
        Some(unit) if !unit.is_empty() => format!("{} ({unit})", scale.label()),
        _ => scale.label().to_string(),
    }
}

fn text_at(x: f64, y: f64, text: &str, size: f64, anchor: Anchor, color: &str) -> Element {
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

fn unit_vector(from: (f64, f64), to: (f64, f64)) -> (f64, f64) {
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let n = (dx * dx + dy * dy).sqrt();
    if n > 0.0 {
        (dx / n, dy / n)
    } else {
        (0.0, 1.0)
    }
}

/// What a scene's drawing made.
pub(crate) struct Drawn {
    pub elements: Vec<Element>,
    pub outcomes: Vec<SceneOutcome>,
    pub notes: Vec<String>,
    /// Every row of every layer lifted onto a surface, with what the page shows of it.
    pub glyphs: Vec<GlyphOutcome>,
    /// Those outcomes' counts in words, per layer: they depend on the page's scale.
    pub glyph_notes: Vec<String>,
}

/// How a lifted layer is drawn, from the layout's styles: its colour, whether it is inked with a
/// halo (an arrow over a surface coloured by value, issue #363), its stroke, and its mark.
pub(crate) struct GlyphStyle {
    pub color: String,
    pub inked: bool,
    pub width: f64,
    pub dash: Vec<f64>,
    pub opacity: f64,
    pub shape: MarkerShape,
    pub size: f64,
}

/// A thing painted in a scene, in order, as its page shows it: what a lifted glyph's coverage is
/// read from.
enum Painted {
    Triangle(Vec<(f64, f64)>),
    Piece {
        glyph: usize,
        a: (f64, f64),
        b: (f64, f64),
    },
    Mark {
        glyph: usize,
        at: (f64, f64),
    },
}

/// Whether `p` is strictly inside a convex polygon (either orientation).
fn strictly_inside(p: (f64, f64), polygon: &[(f64, f64)]) -> bool {
    let n = polygon.len();
    if n < 3 {
        return false;
    }
    let mut sign = 0.0_f64;
    for k in 0..n {
        let (a, b) = (polygon[k], polygon[(k + 1) % n]);
        let length = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
        let c =
            ((b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0)) / length.max(f64::MIN_POSITIVE);
        if c.abs() <= crate::lift::COVER_MARGIN_PX || (sign != 0.0 && c.signum() != sign) {
            return false;
        }
        sign = c.signum();
    }
    true
}

fn bbox(points: &[(f64, f64)]) -> (f64, f64, f64, f64) {
    points.iter().fold(
        (
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ),
        |(x0, y0, x1, y1), p| (x0.min(p.0), y0.min(p.1), x1.max(p.0), y1.max(p.1)),
    )
}

/// One triangle of a cell, as it is coloured and cut to the box (both independent of the camera).
pub(crate) struct Triangle {
    /// Box coordinates: three points, or more where the box cut it.
    pub piece: Vec<V3>,
    /// The colour of its top (the side facing up the box's z axis) and of its underside.
    pub colour: String,
    pub underside: String,
    /// Its normal on the top's side.
    pub normal: V3,
}

impl Triangle {
    /// Whether `view` sees its top.
    pub fn top_seen(&self, view: &View) -> bool {
        view.sees_side(self.normal, self.piece[0])
    }
}

/// One cell of the grid with every vertex height: its corners `p00, p10, p11, p01` and what of
/// its two triangles is drawn (`lower` = `p00 p10 p11`, `upper` = `p00 p01 p11`).
pub(crate) struct Cell {
    pub i: usize,
    pub j: usize,
    pub quad: [V3; 4],
    pub lower: Option<Triangle>,
    pub upper: Option<Triangle>,
    /// Whether the box cut either triangle (a cut cell draws no mesh outline).
    pub cut: bool,
}

impl Cell {
    /// The cell's triangles in the order they are painted from `view`: the one on the eye's far
    /// side of the diagonal `(i, j)`-`(i+1, j+1)` first.
    pub fn painted(&self, view: &View) -> [(&'static str, Option<&Triangle>); 2] {
        let [p00, p10, p11, _] = self.quad;
        let (ax, ay) = (p11[0] - p00[0], p11[1] - p00[1]);
        let side = |q: [f64; 2]| ax * q[1] - ay * q[0];
        let toward = match view.eye() {
            None => side([view.toward_eye[0], view.toward_eye[1]]),
            Some(e) => side([e[0] - p00[0], e[1] - p00[1]]),
        };
        let lower_side = side([p10[0] - p00[0], p10[1] - p00[1]]);
        let lower = ("lower", self.lower.as_ref());
        let upper = ("upper", self.upper.as_ref());
        if toward != 0.0 && lower_side * toward > 0.0 {
            [upper, lower]
        } else {
            [lower, upper]
        }
    }
}

/// One surface layer in box coordinates: its grid's positions on the box, its drawable cells
/// (indexed `[i][j]`, `None` for a hole) and its counts.
pub(crate) struct SurfaceModel<'a> {
    pub layer: &'a Layer,
    /// The box's half-diagonal: the unit a distance from a triangle's plane is judged in.
    pub reach: f64,
    pub xb: Vec<f64>,
    pub yb: Vec<f64>,
    pub cells: Vec<Vec<Option<Cell>>>,
    pub outcome: SceneOutcome,
}

impl SurfaceModel<'_> {
    /// What the drawing left out, as the figure says it: holes, and triangles outside, cut by or
    /// left unfilled by the box and the colour scale.
    pub fn notes(&self) -> Vec<String> {
        let (layer, outcome) = (self.layer, &self.outcome);
        let mut notes = Vec::new();
        if outcome.hole_cells > 0 {
            notes.push(format!(
                "{}: {} of {} cells have a vertex without a height (or off the z scale) and are left undrawn",
                layer.name, outcome.hole_cells, outcome.cells
            ));
        }
        for (count, words) in [
            (
                outcome.triangles_outside,
                "outside the box's declared limits",
            ),
            (
                outcome.triangles_clipped,
                "cut by the box's declared limits",
            ),
            (
                outcome.triangles_unfilled,
                "left unfilled by the colour scale",
            ),
        ] {
            if count > 0 {
                notes.push(format!("{}: {count} triangles {words}", layer.name));
            }
        }
        notes
    }
}

/// Everything of a scene that does not depend on its camera: the display map, the box, each
/// axis's ticks and title, and every surface's cells, coloured and cut to the box.
pub(crate) struct Model<'a> {
    pub maps: Vec<AxisMap>,
    pub half: V3,
    /// Per axis: (transformed value, label).
    pub ticks: Vec<Vec<(f64, String)>>,
    pub titles: [String; 3],
    pub surfaces: Vec<SurfaceModel<'a>>,
}

/// The scene's model: every surface layer's triangles coloured at the mean of their transformed
/// vertex values and cut to the box's declared limits, counted.
pub(crate) fn model<'a>(
    figure: &'a Figure,
    scene: &Scene3d,
    fills: &Fills,
    fallback_color: &str,
    theme: &Theme,
) -> Result<Model<'a>, String> {
    let z_scale = figure
        .z
        .as_ref()
        .ok_or("a scene draws its surfaces on the figure's z scale")?;
    let layers: Vec<(&Layer, Grid)> = figure
        .layers
        .iter()
        .filter(|l| l.geom == Geom::Surface)
        .filter_map(|l| {
            let table = figure.table(l.table.as_ref()?)?;
            Some((l, grid_of(table, l)?))
        })
        .collect();
    let scales = [&figure.x, &figure.y, z_scale];
    let mut maps = Vec::new();
    for (k, scale) in scales.iter().enumerate() {
        let values: Vec<f64> = layers
            .iter()
            .flat_map(|(_, g)| match k {
                0 => g.xs.clone(),
                1 => g.ys.clone(),
                _ => g.z.iter().flatten().flatten().copied().collect(),
            })
            .collect();
        let (lo, hi) = axis_domain(scale, values.into_iter()).ok_or_else(|| {
            format!(
                "the surface has no value the {} scale can place",
                ["x", "y", "z"][k]
            )
        })?;
        maps.push(AxisMap {
            transform: scale.transform(),
            lo,
            hi,
            extent: scene.box_aspect[k],
            reverse: scale.reversed(),
        });
    }
    let half = [
        0.5 * scene.box_aspect[0],
        0.5 * scene.box_aspect[1],
        0.5 * scene.box_aspect[2],
    ];
    let ticks: Vec<Vec<(f64, String)>> = (0..3)
        .map(|k| axis_ticks(scales[k], maps[k].lo, maps[k].hi, 5, &theme.numbers))
        .collect();
    let mut surfaces = Vec::new();
    for (layer, grid) in layers {
        let xb: Vec<f64> = grid
            .xs
            .iter()
            .map(|v| maps[0].of(*v).unwrap_or(f64::NAN))
            .collect();
        let yb: Vec<f64> = grid
            .ys
            .iter()
            .map(|v| maps[1].of(*v).unwrap_or(f64::NAN))
            .collect();
        let (nx, ny) = (xb.len().saturating_sub(1), yb.len().saturating_sub(1));
        let mut outcome = SceneOutcome {
            layer: layer.id.clone(),
            grid: [grid.xs.len(), grid.ys.len()],
            cells: nx * ny,
            ..SceneOutcome::default()
        };
        let mut cells: Vec<Vec<Option<Cell>>> = Vec::with_capacity(nx);
        for i in 0..nx {
            let mut column = Vec::with_capacity(ny);
            for j in 0..ny {
                let height =
                    |di: usize, dj: usize| grid.z[j + dj][i + di].and_then(|v| maps[2].of(v));
                let (Some(z00), Some(z10), Some(z01), Some(z11)) =
                    (height(0, 0), height(1, 0), height(0, 1), height(1, 1))
                else {
                    outcome.hole_cells += 1;
                    column.push(None);
                    continue;
                };
                let p00 = [xb[i], yb[j], z00];
                let p10 = [xb[i + 1], yb[j], z10];
                let p01 = [xb[i], yb[j + 1], z01];
                let p11 = [xb[i + 1], yb[j + 1], z11];
                let mut cut = false;
                let mut triangle =
                    |corners: [V3; 3], vertices: [(usize, usize); 3]| -> Option<Triangle> {
                        let colour = if layer.mapping.fill.is_some() {
                            let values: Vec<f64> = vertices
                                .iter()
                                .filter_map(|(di, dj)| grid.fill[j + dj][i + di])
                                .filter_map(|v| fills.transform().apply(v))
                                .collect();
                            if values.len() < 3 {
                                outcome.triangles_unfilled += 1;
                                return None;
                            }
                            let mean = values.iter().sum::<f64>() / 3.0;
                            let (lo, _, hi) = fills.transformed_range();
                            if fills.out_of_range() == Some(OutOfRange::Clip)
                                && !(mean >= lo.min(hi) && mean <= lo.max(hi))
                            {
                                outcome.triangles_unfilled += 1;
                                return None;
                            }
                            fills.transformed_color(mean)
                        } else {
                            fallback_color.to_string()
                        };
                        let (piece, clipped) = clip_to_box(corners, half);
                        if piece.len() < 3 {
                            outcome.triangles_outside += 1;
                            return None;
                        }
                        if clipped {
                            outcome.triangles_clipped += 1;
                            cut = true;
                        }
                        outcome.triangles_drawn += 1;
                        let [a, b, c] = corners;
                        let (u, v) = (
                            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                            [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
                        );
                        let n = [
                            u[1] * v[2] - u[2] * v[1],
                            u[2] * v[0] - u[0] * v[2],
                            u[0] * v[1] - u[1] * v[0],
                        ];
                        // A height field's triangle has a footprint: its normal is never level.
                        let up = if n[2] < 0.0 { -1.0 } else { 1.0 };
                        let underside = match scene.shading {
                            Shading::FlatV1 => colour.clone(),
                            Shading::TwoSidedV1 => {
                                crate::fill::shade(&colour, &theme.colors.text, UNDERSIDE_SHADE)
                            }
                        };
                        Some(Triangle {
                            piece,
                            colour,
                            underside,
                            normal: [up * n[0], up * n[1], up * n[2]],
                        })
                    };
                let lower = triangle([p00, p10, p11], [(0, 0), (1, 0), (1, 1)]);
                let upper = triangle([p00, p01, p11], [(0, 0), (0, 1), (1, 1)]);
                column.push(Some(Cell {
                    i,
                    j,
                    quad: [p00, p10, p11, p01],
                    lower,
                    upper,
                    cut,
                }));
            }
            cells.push(column);
        }
        surfaces.push(SurfaceModel {
            layer,
            reach: (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt(),
            xb,
            yb,
            cells,
            outcome,
        });
    }
    Ok(Model {
        maps,
        half,
        ticks,
        titles: [
            axis_title(&figure.x),
            axis_title(&figure.y),
            axis_title(z_scale),
        ],
        surfaces,
    })
}

/// What a drawing says where the eye sees a surface's underside.
pub(crate) fn underside_note(layer: &str, underside: usize, drawn: usize) -> String {
    format!(
        "{layer}: {underside} of {drawn} triangles show the surface's underside, drawn darker than the colour scale"
    )
}

/// Draws the figure's surface layers in `rect` (CSS pixels), with the box's back faces, grid,
/// axes and labels.
pub(crate) fn draw(
    figure: &Figure,
    scene: &Scene3d,
    theme: &Theme,
    fills: &Fills,
    rect: (f64, f64, f64, f64),
    fallback_color: &str,
    style_of: &dyn Fn(&Layer) -> GlyphStyle,
) -> Result<Drawn, String> {
    let colors = &theme.colors;
    let ty = &theme.typography;
    let model = model(figure, scene, fills, fallback_color, theme)?;
    let (maps, half, ticks) = (&model.maps, model.half, &model.ticks);
    let view = View::of(scene);
    let margin = 4.0 * ty.tick + 2.0 * ty.axis_title;
    let page = fit(&view, half, rect, margin);
    let to_page = |p: V3| {
        let (x, y, _) = view.project(p);
        page.at((x, y))
    };
    let mut elements = Vec::new();
    let mut notes = Vec::new();

    // The back faces, each with the grid of the two axes in its plane.
    let mut faces = Vec::new();
    for k in 0..3 {
        for sign in [-1.0, 1.0] {
            let mut normal = [0.0; 3];
            normal[k] = sign;
            let mut centre = [0.0; 3];
            centre[k] = sign * half[k];
            if !view.back_facing(normal, centre) {
                continue;
            }
            let (a, b) = ((k + 1) % 3, (k + 2) % 3);
            let corner = |sa: f64, sb: f64| {
                let mut p = centre;
                p[a] = sa * half[a];
                p[b] = sb * half[b];
                to_page(p)
            };
            let outline = [
                corner(-1.0, -1.0),
                corner(1.0, -1.0),
                corner(1.0, 1.0),
                corner(-1.0, 1.0),
            ];
            let mut children = vec![Element::Path {
                d: polygon(&outline),
                fill: Some(Fill::solid(&colors.panel)),
                stroke: Some(Stroke::solid(&colors.grid, theme.lines.grid)),
                data: Vec::new(),
            }];
            if theme.major_grid {
                let mut d = String::new();
                for (along, across) in [(a, b), (b, a)] {
                    for (t, _) in &ticks[along] {
                        let mut p = centre;
                        p[along] = maps[along].of_transformed(*t);
                        p[across] = -half[across];
                        let mut q = p;
                        q[across] = half[across];
                        d.push_str(&polyline(&[to_page(p), to_page(q)]));
                        d.push(' ');
                    }
                }
                if !d.is_empty() {
                    children.push(Element::Path {
                        d: d.trim_end().to_string(),
                        fill: None,
                        stroke: Some(Stroke::solid(&colors.grid, theme.lines.grid)),
                        data: Vec::new(),
                    });
                }
            }
            faces.push(Element::Group {
                id: None,
                class: Some("pane".into()),
                title: None,
                clip: None,
                data: vec![(
                    "face".into(),
                    format!(
                        "{}{}",
                        if sign < 0.0 { "-" } else { "+" },
                        ["x", "y", "z"][k]
                    ),
                )],
                children,
            });
        }
    }
    elements.push(Element::Group {
        id: Some("scene-panes".into()),
        class: Some("panes".into()),
        title: None,
        clip: None,
        data: Vec::new(),
        children: faces,
    });

    // The rows lifted onto the surfaces, decomposed where the camera does not matter; a length
    // in pixels is the page's at the declared camera.
    let lifted = crate::lift::decompose(figure, &model, 1.0 / page.scale);
    let styles: Vec<GlyphStyle> = lifted.iter().map(|g| style_of(g.layer)).collect();
    // Each arrow's shaft and head on the page: the shaft runs from where the box lets it start to
    // the head's base, which `arrow_v1` places along the projected line.
    let shafts: Vec<Option<ShaftOnPage>> =
        lifted.iter().map(|g| shaft_on_page(g, &to_page)).collect();
    let mut sequence: Vec<Painted> = Vec::new();

    // The surfaces, in the height-field painter's order, each lifted piece next to its triangle.
    let mut outcomes = Vec::new();
    for (s_index, surface) in model.surfaces.iter().enumerate() {
        let layer = surface.layer;
        let mut outcome = surface.outcome.clone();
        let (nx, ny) = (
            surface.xb.len().saturating_sub(1),
            surface.yb.len().saturating_sub(1),
        );
        let (xbounds, ybounds) = surface.extended_bounds(half);
        let eye = view.eye();
        let columns = axis_order(&xbounds, view.toward_eye[0], eye.map(|e| e[0]));
        let rows = axis_order(&ybounds, view.toward_eye[1], eye.map(|e| e[1]));
        // Where each lifted piece and mark of this surface is painted.
        let mut pieces_at: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        let mut marks_at: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        let rank = |order: &[usize]| {
            let mut r = vec![0; order.len()];
            for (k, &c) in order.iter().enumerate() {
                r[c] = k;
            }
            r
        };
        let (rank_c, rank_r) = (rank(&columns), rank(&rows));
        for (g, glyph) in lifted.iter().enumerate() {
            if glyph.surface != s_index || shafts[g].as_ref().is_some_and(|s| s.too_short) {
                continue;
            }
            match &glyph.shape {
                Ok(Shape::Arrow { pieces, .. }) => {
                    for (k, piece) in pieces.iter().enumerate() {
                        pieces_at
                            .entry((piece.slot.column, piece.slot.row))
                            .or_default()
                            .push((g, k));
                    }
                }
                Ok(Shape::Mark { vertex, .. }) => {
                    // After the last of the vertex's cells the order paints.
                    let mut last: Option<(usize, usize)> = None;
                    for i in vertex[0].saturating_sub(1)..=vertex[0].min(nx.saturating_sub(1)) {
                        for j in vertex[1].saturating_sub(1)..=vertex[1].min(ny.saturating_sub(1)) {
                            let key = (i + 1, j + 1);
                            if last.is_none_or(|l| {
                                (rank_c[key.0], rank_r[key.1]) > (rank_c[l.0], rank_r[l.1])
                            }) {
                                last = Some(key);
                            }
                        }
                    }
                    if let Some(key) = last {
                        marks_at.entry(key).or_default().push(g);
                    }
                }
                Err(_) => {}
            }
        }
        let mut children = Vec::new();
        let emit_pieces = |children: &mut Vec<Element>,
                           sequence: &mut Vec<Painted>,
                           key: (usize, usize),
                           keep: &dyn Fn(Option<Tri>, Side) -> bool| {
            let Some(list) = pieces_at.get(&key) else {
                return;
            };
            for &(g, k) in list {
                let Ok(Shape::Arrow { pieces, .. }) = &lifted[g].shape else {
                    continue;
                };
                let piece = &pieces[k];
                if !keep(piece.slot.tri, piece.slot.side) {
                    continue;
                }
                let (a, b) = (to_page(piece.a), to_page(piece.b));
                sequence.push(Painted::Piece { glyph: g, a, b });
                let (shaft, style) = (
                    shafts[g].as_ref().expect("an arrow has a shaft"),
                    &styles[g],
                );
                if let Some((p, q)) = shaft.trim(a, b) {
                    let data = glyph_data(&lifted[g], "shaft", Some(k));
                    if style.inked {
                        children.push(Element::Path {
                            d: polyline(&[p, q]),
                            fill: None,
                            stroke: Some(Stroke {
                                opacity: 0.85,
                                ..Stroke::solid(&colors.panel, style.width + 2.4)
                            }),
                            data: vec![("halo".into(), "true".into())],
                        });
                    }
                    children.push(Element::Path {
                        d: polyline(&[p, q]),
                        fill: None,
                        stroke: Some(Stroke {
                            dash: style.dash.clone(),
                            opacity: style.opacity,
                            ..Stroke::solid(&style.color, style.width)
                        }),
                        data,
                    });
                }
                if k + 1 == pieces.len() {
                    if let Some(head) = &shaft.head {
                        children.push(Element::Path {
                            d: polygon(head),
                            fill: Some(Fill {
                                color: style.color.clone(),
                                opacity: style.opacity,
                            }),
                            stroke: style.inked.then(|| Stroke {
                                opacity: 0.85,
                                ..Stroke::solid(&colors.panel, 1.2)
                            }),
                            data: glyph_data(&lifted[g], "head", None),
                        });
                    }
                }
            }
        };
        for &c in &columns {
            for &r in &rows {
                let real = (1..=nx).contains(&c) && (1..=ny).contains(&r);
                let cell = if real {
                    surface.cells[c - 1][r - 1].as_ref()
                } else {
                    None
                };
                let Some(cell) = cell else {
                    // A hole, or the box beyond the grid: its pieces, in their place.
                    emit_pieces(&mut children, &mut sequence, (c, r), &|_, _| true);
                    continue;
                };
                let (i, j) = (cell.i, cell.j);
                for (name, triangle) in cell.painted(&view) {
                    let tri = if name == "lower" {
                        Tri::Lower
                    } else {
                        Tri::Upper
                    };
                    let Some(triangle) = triangle else {
                        emit_pieces(&mut children, &mut sequence, (c, r), &|t, _| t == Some(tri));
                        continue;
                    };
                    let top = triangle.top_seen(&view);
                    // A piece on the side of the plane the eye does not see goes under it.
                    let hidden_side = if top { Side::Below } else { Side::Above };
                    emit_pieces(&mut children, &mut sequence, (c, r), &|t, side| {
                        t == Some(tri) && side == hidden_side
                    });
                    let points: Vec<(f64, f64)> =
                        triangle.piece.iter().map(|p| to_page(*p)).collect();
                    let colour = if top {
                        &triangle.colour
                    } else {
                        outcome.triangles_underside += 1;
                        &triangle.underside
                    };
                    let mut data = vec![
                        ("cell".into(), format!("{i},{j}")),
                        ("tri".into(), name.into()),
                    ];
                    if !top {
                        data.push(("side".into(), "under".into()));
                    }
                    children.push(Element::Path {
                        d: polygon(&points),
                        fill: Some(Fill::solid(colour)),
                        stroke: Some(Stroke::solid(colour, 0.5)),
                        data,
                    });
                    sequence.push(Painted::Triangle(points));
                    emit_pieces(&mut children, &mut sequence, (c, r), &|t, side| {
                        t == Some(tri) && side != hidden_side
                    });
                }
                // Pieces over the cell's footprint with no triangle of their own.
                emit_pieces(&mut children, &mut sequence, (c, r), &|t, _| t.is_none());
                if scene.mesh_lines && !cell.cut {
                    let [p00, p10, p11, p01] = cell.quad;
                    children.push(Element::Path {
                        d: polygon(&[to_page(p00), to_page(p10), to_page(p11), to_page(p01)]),
                        fill: None,
                        stroke: Some(Stroke {
                            opacity: 0.5,
                            ..Stroke::solid(&colors.axis, 0.4)
                        }),
                        data: vec![("mesh".into(), format!("{i},{j}"))],
                    });
                }
                for &g in marks_at.get(&(c, r)).into_iter().flatten() {
                    let Ok(Shape::Mark { at, .. }) = &lifted[g].shape else {
                        continue;
                    };
                    let p = to_page(*at);
                    sequence.push(Painted::Mark { glyph: g, at: p });
                    let style = &styles[g];
                    let (d, filled) = crate::layout::marker(style.shape, p.0, p.1, style.size);
                    children.push(Element::Path {
                        d,
                        fill: filled.then(|| Fill {
                            color: style.color.clone(),
                            opacity: style.opacity,
                        }),
                        stroke: (!filled).then(|| Stroke {
                            opacity: style.opacity,
                            ..Stroke::solid(&style.color, style.width)
                        }),
                        data: glyph_data(&lifted[g], "mark", None),
                    });
                }
            }
        }
        notes.extend(surface.notes());
        if scene.shading == Shading::TwoSidedV1 && outcome.triangles_underside > 0 {
            notes.push(underside_note(
                &layer.name,
                outcome.triangles_underside,
                outcome.triangles_drawn,
            ));
        }
        elements.push(Element::Group {
            id: Some(format!("surface-{}", layer.id)),
            class: Some("surface".into()),
            title: Some(layer.name.clone()),
            clip: None,
            data: vec![
                ("layer".into(), layer.id.clone()),
                ("tessellation".into(), scene.tessellation.name().into()),
                ("depth".into(), scene.depth.name().into()),
                ("projection".into(), scene.camera.projection.name().into()),
                ("shading".into(), scene.shading.name().into()),
            ],
            children,
        });
        outcomes.push(outcome);
    }
    let (glyphs, glyph_notes) = glyph_outcomes(&lifted, &shafts, &sequence);

    // The axes, each on an edge of the box's outline on the page (an edge between a face toward
    // the eye and a face away from it), so no axis line or label crosses the surface: x and y on
    // their lowest such edge, z on its leftmost, every label pushed outward from the box's centre.
    let axis = Stroke::solid(&colors.axis, theme.lines.axis);
    let mut labels = Vec::new();
    let tick_size = ty.tick;
    let back = |k: usize, sign: f64| {
        let mut normal = [0.0; 3];
        normal[k] = sign;
        let mut centre = [0.0; 3];
        centre[k] = sign * half[k];
        view.back_facing(normal, centre)
    };
    let centre_page = to_page([0.0, 0.0, 0.0]);
    for k in 0..3 {
        // The edge runs along axis k; the two other axes fix it at a corner (a, b).
        let (a, b) = match k {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let edge = |sa: f64, sb: f64, t: f64| {
            let mut p = [0.0; 3];
            p[k] = t;
            p[a] = sa * half[a];
            p[b] = sb * half[b];
            p
        };
        let corners = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)];
        let outline: Vec<(f64, f64)> = corners
            .iter()
            .copied()
            .filter(|(sa, sb)| back(a, *sa) != back(b, *sb))
            .collect();
        let candidates = if outline.is_empty() {
            corners.to_vec()
        } else {
            outline
        };
        let score = |(sa, sb): (f64, f64)| {
            let mid = to_page(edge(sa, sb, 0.0));
            // x and y: lowest on the page; z: furthest left.
            if k == 2 {
                -mid.0
            } else {
                mid.1
            }
        };
        let (sa, sb) = candidates
            .into_iter()
            .max_by(|p, q| score(*p).total_cmp(&score(*q)))
            .expect("a box has edges along every axis");
        let point = |t: f64| edge(sa, sb, t);
        labels.push(Element::Path {
            d: polyline(&[to_page(point(-half[k])), to_page(point(half[k]))]),
            fill: None,
            stroke: Some(axis.clone()),
            data: vec![("axis".into(), ["x", "y", "z"][k].into())],
        });
        let dir = unit_vector(centre_page, to_page(point(0.0)));
        let anchor = if dir.0 > 0.35 {
            Anchor::Start
        } else if dir.0 < -0.35 {
            Anchor::End
        } else {
            Anchor::Middle
        };
        let lift = |size: f64| text::ascent(size) * 0.5 * (1.0 + dir.1);
        let mut tick_d = String::new();
        for (t, label) in &ticks[k] {
            let at = to_page(point(maps[k].of_transformed(*t)));
            tick_d.push_str(&polyline(&[at, (at.0 + 4.0 * dir.0, at.1 + 4.0 * dir.1)]));
            tick_d.push(' ');
            labels.push(text_at(
                at.0 + 9.0 * dir.0,
                at.1 + 9.0 * dir.1 + lift(tick_size),
                label,
                tick_size,
                anchor,
                &colors.text,
            ));
        }
        if !tick_d.is_empty() {
            labels.push(Element::Path {
                d: tick_d.trim_end().to_string(),
                fill: None,
                stroke: Some(axis.clone()),
                data: Vec::new(),
            });
        }
        // x and y name their axis beside its labels; z's title sits above the box (below).
        if k < 2 {
            let mid = to_page(point(0.0));
            let reach = 2.2 * tick_size + 12.0;
            labels.push(text_at(
                mid.0 + reach * dir.0,
                mid.1 + reach * dir.1 + lift(ty.axis_title),
                &model.titles[k],
                ty.axis_title,
                anchor,
                &colors.text,
            ));
        }
    }
    // The height's title sits above the box, level: a long name never crosses the floor's titles.
    let highest = corners(half)
        .into_iter()
        .map(|c| to_page(c).1)
        .fold(f64::INFINITY, f64::min);
    let z_left = corners(half)
        .into_iter()
        .map(|c| to_page(c).0)
        .fold(f64::INFINITY, f64::min);
    let title = model.titles[2].clone();
    let half_width = 0.5 * text::width(&title, ty.axis_title, false);
    let (left, right) = (rect.0 + half_width, rect.0 + rect.2 - half_width);
    labels.push(text_at(
        if left <= right {
            (z_left + half_width).clamp(left, right)
        } else {
            rect.0 + 0.5 * rect.2
        },
        highest - 0.8 * ty.axis_title,
        &title,
        ty.axis_title,
        Anchor::Middle,
        &colors.text,
    ));
    elements.push(Element::Group {
        id: Some("scene-axes".into()),
        class: Some("axes".into()),
        title: None,
        clip: None,
        data: Vec::new(),
        children: labels,
    });
    Ok(Drawn {
        elements,
        outcomes,
        notes,
        glyphs,
        glyph_notes,
    })
}

/// An arrow on the page: where its shaft may be stroked along the projected line (from its
/// first piece's start to the head's base), its head, and whether it is too short to draw.
pub(crate) struct ShaftOnPage {
    start: (f64, f64),
    direction: (f64, f64),
    /// The shaft's extent along `direction` from `start`, in pixels; absent with no shaft.
    reach: Option<f64>,
    head: Option<[(f64, f64); 3]>,
    too_short: bool,
}

impl ShaftOnPage {
    /// The part of a piece's page segment the shaft strokes.
    fn trim(&self, a: (f64, f64), b: (f64, f64)) -> Option<((f64, f64), (f64, f64))> {
        let reach = self.reach?;
        let along = |p: (f64, f64)| {
            (p.0 - self.start.0) * self.direction.0 + (p.1 - self.start.1) * self.direction.1
        };
        let (sa, sb) = (along(a), along(b));
        if sb <= sa {
            return None;
        }
        let hi = sb.min(reach);
        if hi <= sa {
            return None;
        }
        let t = (hi - sa) / (sb - sa);
        Some((a, (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))))
    }
}

fn shaft_on_page(glyph: &Lifted, to_page: &dyn Fn(V3) -> (f64, f64)) -> Option<ShaftOnPage> {
    let Ok(Shape::Arrow {
        pieces,
        tip,
        tip_inside,
        headed,
        head_px,
        ..
    }) = &glyph.shape
    else {
        return None;
    };
    let start = to_page(pieces.first()?.a);
    let end = to_page(if *tip_inside { *tip } else { pieces.last()?.b });
    let (dx, dy) = (end.0 - start.0, end.1 - start.1);
    let length = (dx * dx + dy * dy).sqrt();
    if !(length.is_finite() && length >= crate::arrow::SHORTEST_DRAWN) {
        return Some(ShaftOnPage {
            start,
            direction: (0.0, 0.0),
            reach: None,
            head: None,
            too_short: true,
        });
    }
    let arrow = crate::arrow::arrow_v1(start, end, *head_px, *headed && *tip_inside);
    Some(ShaftOnPage {
        start,
        direction: (dx / length, dy / length),
        reach: arrow
            .shaft
            .map(|[_, b]| ((b.0 - start.0).powi(2) + (b.1 - start.1).powi(2)).sqrt()),
        head: arrow.head,
        too_short: false,
    })
}

fn glyph_data(glyph: &Lifted, part: &str, piece: Option<usize>) -> Vec<(String, String)> {
    let mut data = vec![
        ("glyph".into(), glyph.layer.id.clone()),
        ("row".into(), glyph.row.to_string()),
    ];
    if let Some(id) = &glyph.id {
        data.push(("id".into(), id.clone()));
    }
    data.push(("part".into(), part.into()));
    if let Some(k) = piece {
        data.push(("piece".into(), k.to_string()));
    }
    data
}

/// What the page shows of each lifted row: its shaft's (or mark's) coverage by the triangles
/// painted after it, and the counts per layer in words.
fn glyph_outcomes(
    lifted: &[Lifted],
    shafts: &[Option<ShaftOnPage>],
    sequence: &[Painted],
) -> (Vec<GlyphOutcome>, Vec<String>) {
    // Each piece's covered length and full length, and each mark's cover, by glyph.
    let mut length = vec![0.0; lifted.len()];
    let mut hidden = vec![0.0; lifted.len()];
    let mut mark_hidden = vec![false; lifted.len()];
    /// A painted triangle: its place in the sequence, its page points and their bounding box.
    struct Later<'p> {
        at: usize,
        points: &'p [(f64, f64)],
        bounds: (f64, f64, f64, f64),
    }
    let triangles: Vec<Later> = sequence
        .iter()
        .enumerate()
        .filter_map(|(k, p)| match p {
            Painted::Triangle(points) => Some(Later {
                at: k,
                points,
                bounds: bbox(points),
            }),
            _ => None,
        })
        .collect();
    let later = |k: usize| {
        let from = triangles.partition_point(|t| t.at <= k);
        &triangles[from..]
    };
    for (k, painted) in sequence.iter().enumerate() {
        match painted {
            Painted::Piece { glyph, a, b } => {
                let l = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
                length[*glyph] += l;
                let (x0, y0, x1, y1) = bbox(&[*a, *b]);
                let ranges: Vec<(f64, f64)> = later(k)
                    .iter()
                    .filter(|t| {
                        let bb = t.bounds;
                        !(bb.2 < x0 || bb.0 > x1 || bb.3 < y0 || bb.1 > y1)
                    })
                    .filter_map(|t| crate::lift::inside_convex(*a, *b, t.points))
                    .collect();
                hidden[*glyph] += l * crate::lift::covered(ranges);
            }
            Painted::Mark { glyph, at } => {
                mark_hidden[*glyph] = later(k).iter().any(|t| {
                    let bb = t.bounds;
                    at.0 >= bb.0
                        && at.0 <= bb.2
                        && at.1 >= bb.1
                        && at.1 <= bb.3
                        && strictly_inside(*at, t.points)
                });
            }
            Painted::Triangle(_) => {}
        }
    }
    let mut out = Vec::new();
    let mut counts: BTreeMap<(&str, GlyphDisplay), usize> = BTreeMap::new();
    let mut totals: BTreeMap<&str, (String, usize, bool)> = BTreeMap::new();
    for (g, glyph) in lifted.iter().enumerate() {
        let outcome = match &glyph.shape {
            Err(outcome) => *outcome,
            Ok(Shape::Mark { .. }) => {
                if mark_hidden[g] {
                    GlyphDisplay::Hidden
                } else {
                    GlyphDisplay::Drawn
                }
            }
            Ok(Shape::Arrow { clipped, .. }) => {
                if shafts[g].as_ref().is_some_and(|s| s.too_short) {
                    GlyphDisplay::ZeroPixels
                } else if length[g] - hidden[g] < crate::lift::HIDDEN_PX {
                    GlyphDisplay::Hidden
                } else if hidden[g] > crate::lift::HIDDEN_PX {
                    GlyphDisplay::PartlyHidden
                } else if *clipped {
                    GlyphDisplay::Clipped
                } else {
                    GlyphDisplay::Drawn
                }
            }
        };
        let layer = glyph.layer.id.as_str();
        *counts.entry((layer, outcome)).or_default() += 1;
        let entry = totals.entry(layer).or_insert((
            glyph.layer.name.clone(),
            0,
            glyph.layer.geom == Geom::Point,
        ));
        entry.1 += 1;
        out.push(GlyphOutcome {
            layer: glyph.layer.id.clone(),
            panel: None,
            row: glyph.row,
            id: glyph.id.clone(),
            outcome,
        });
    }
    let mut notes = Vec::new();
    // A declared bias is said once, with every layer it lifts: their glyphs are off the graph by
    // that much.
    let mut biased: Vec<(String, Vec<&str>)> = Vec::new();
    for glyph in lifted {
        if let Some(bias) = glyph.layer.graph_lift.as_ref().and_then(|l| l.bias_px) {
            let bias = crate::scene::num(bias);
            let name = glyph.layer.name.as_str();
            match biased.iter_mut().find(|(b, _)| *b == bias) {
                Some((_, names)) if !names.contains(&name) => names.push(name),
                Some(_) => {}
                None => biased.push((bias, vec![name])),
            }
        }
    }
    for (bias, names) in &biased {
        notes.push(format!(
            "{}: drawn {bias} px above the surface along its height axis, as declared: off the graph by that much",
            names.join(", ")
        ));
    }
    for (layer, (name, total, marks)) in &totals {
        let what = if *marks { "marks" } else { "vectors" };
        for (outcome, words) in [
            (GlyphDisplay::Hidden, "hidden behind the surface"),
            (
                GlyphDisplay::PartlyHidden,
                "partly hidden behind the surface",
            ),
            (GlyphDisplay::Clipped, "cut by the box"),
            (GlyphDisplay::OutsideView, "outside the box"),
            (GlyphDisplay::ZeroPixels, "too short to draw"),
            (
                GlyphDisplay::ZeroVector,
                "exactly zero, with no direction to draw",
            ),
            (GlyphDisplay::NotPlaced, "not placed by the scales"),
        ] {
            if let Some(n) = counts.get(&(*layer, outcome)) {
                notes.push(format!("{name}: {n} of {total} {what} {words}"));
            }
        }
    }
    (out, notes)
}
