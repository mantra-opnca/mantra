//! Contour and field views of a surface (issue #351; `docs/plotting.md`, "Contour and field
//! views"): isolines, filled bands and a bilinear colour field over a declared complete
//! rectilinear grid, read from a report that evaluated every vertex. Nothing here evaluates the
//! surface, fills an absent evaluation, smooths or extrapolates: a grid that is not complete and
//! rectilinear is refused by name, and a vertex without a value is refused unless the request
//! declares that its cells are masked (then they are counted).
//!
//! The statistic is `marching_squares_v1`:
//!
//! - **Grid.** Vertex values on the tensor product of the distinct x and y coordinates, sorted
//!   ascending whatever order the source listed them in (a descending axis is reordered; a scale
//!   drawn reversed is the renderer's). Interpolation is in the plotted coordinates: each axis's
//!   transform applied to its coordinates, the value scale's transform to the values.
//! - **Cells** are visited row by row from the lowest y, left to right; a cell's corners are
//!   taken counterclockwise from its lower-left one, its edges in the same order.
//! - **Crossings.** A vertex is above a level when its value is greater than or equal to it
//!   (`stable_half_open`): a vertex exactly on a level is above it, so an edge is crossed only
//!   between a vertex below and one above, at the linear interpolation computed from the edge's
//!   lower-indexed end (so the two cells sharing an edge compute the same point to the bit). A
//!   crossing at an end of the edge is that vertex exactly.
//! - **Saddles.** A cell whose diagonal corners are above and the others below is resolved by the
//!   asymptotic decider: the bilinear interpolant's value at its saddle point,
//!   `(w00 w11 - w10 w01) / (w00 + w11 - w10 - w01)`, is classed as a vertex would be. Above, the
//!   above corners are joined through the cell and the chords cut off the below corners;
//!   otherwise the chords cut off the above corners.
//! - **Isolines** are oriented with the higher values on their left and stitched across cells by
//!   the grid edge each segment ends on (a topological join, so no distance tolerance is used).
//!   A component is open where it reaches the grid's boundary or a masked cell and closed
//!   otherwise; components are ordered by their first segment in cell order. A segment of zero
//!   length (a crossing at a vertex) keeps the line joined and adds no point; a component with
//!   fewer than two distinct points is dropped and counted as degenerate.
//! - **Bands** `[lower, upper)` are cut along the grid cells (`per_cell_v1` tessellation): in each
//!   cell, the counterclockwise walk of the cell's boundary inside the band, closed by the chords
//!   of the band's two levels, gives one simple counterclockwise piece per region; pieces of zero
//!   area are dropped and counted. The pieces of a band never overlap and tile it. Its boundary
//!   rings (the piece edges no other piece shares, stitched turning left at a pinch) are counted:
//!   counterclockwise rings are the band's components, clockwise ones its holes.

use crate::stat::StatError;
use crate::{
    Column, ColumnRole, DataTable, FieldInterpolation, Figure, Geom, Layer, Mapping, OutOfRange,
    PaletteKind, SeriesRole, StatRecord, Transform,
};
use mantra_types::quantile::{quantile, QuantileType};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};

pub const MARCHING_SQUARES: &str = "marching_squares_v1";
pub const SADDLE_POLICY: &str = "asymptotic_decider";
pub const EXACT_LEVEL_POLICY: &str = "stable_half_open";
pub const TESSELLATION: &str = "per_cell_v1";
/// The CSS pixel height of a field's strips unless a request declares another.
pub const DEFAULT_STRIP_HEIGHT: f64 = 1.0;

fn err(message: impl Into<String>) -> StatError {
    StatError(message.into())
}

fn transform_name(t: Transform) -> &'static str {
    match t {
        Transform::Linear => "linear",
        Transform::Log10 => "log10",
        Transform::Sqrt => "sqrt",
    }
}

/// What a vertex without a finite value does to the view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MissingPolicy {
    /// The view is refused, naming the vertex.
    #[default]
    Refuse,
    /// Every cell with such a vertex is masked: no line enters it, no band or field covers it,
    /// and the cells are counted.
    Mask,
}

impl MissingPolicy {
    pub fn name(self) -> &'static str {
        match self {
            Self::Refuse => "refuse",
            Self::Mask => "mask",
        }
    }
}

/// The contour levels: declared, or generated deterministically from the grid's values.
#[derive(Debug, Clone, PartialEq)]
pub enum LevelRule {
    Explicit(Vec<f64>),
    /// `n` levels splitting the values' range on the transformed scale into `n + 1` equal steps.
    Equal(usize),
    /// Multiples of a 1, 2 or 5 times a power of ten step near the range over `n`, on the
    /// transformed scale, strictly inside the range.
    Pretty(usize),
    /// The values' Type 7 quantiles at `k / (n + 1)`, `k = 1..n`, repeated ones kept once.
    Quantile(usize),
}

impl LevelRule {
    /// `0.1,0.5,0.9`, `equal:N`, `pretty:N` or `quantile:N`.
    pub fn parse(text: &str) -> Result<Self, StatError> {
        let text = text.trim();
        let count = |rest: &str, rule: &str| -> Result<usize, StatError> {
            match rest.trim().parse::<usize>() {
                Ok(n) if (1..=64).contains(&n) => Ok(n),
                _ => Err(err(format!(
                    "`{rule}:{rest}` needs a level count from 1 to 64"
                ))),
            }
        };
        if let Some(rest) = text.strip_prefix("equal:") {
            return Ok(Self::Equal(count(rest, "equal")?));
        }
        if let Some(rest) = text.strip_prefix("pretty:") {
            return Ok(Self::Pretty(count(rest, "pretty")?));
        }
        if let Some(rest) = text.strip_prefix("quantile:") {
            return Ok(Self::Quantile(count(rest, "quantile")?));
        }
        let mut levels = Vec::new();
        for part in text.split(',') {
            let value: f64 = part.trim().parse().map_err(|_| {
                err(format!(
                    "`{text}` is neither a list of levels nor `equal:N`, `pretty:N` or `quantile:N`"
                ))
            })?;
            levels.push(value);
        }
        Ok(Self::Explicit(levels))
    }

    fn record(&self) -> serde_json::Value {
        match self {
            Self::Explicit(_) => json!({"rule": "explicit"}),
            Self::Equal(n) => json!({"rule": "equal", "count": n, "scale": "transformed"}),
            Self::Pretty(n) => json!({"rule": "pretty", "count": n, "scale": "transformed"}),
            Self::Quantile(n) => json!({"rule": "quantile", "count": n, "type": 7}),
        }
    }
}

/// How a two-coordinate surface is drawn. `Tiles` is the tile view of issue #87; the others are
/// the contour views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceView {
    #[default]
    Tiles,
    /// Isolines coloured by their level.
    Contours,
    /// Filled bands between consecutive levels.
    FilledContours,
    /// The tiles, unchanged, with isolines over them.
    TilesContours,
    /// A bilinear colour field with isolines over it.
    GradientContours,
}

impl SurfaceView {
    pub fn name(self) -> &'static str {
        match self {
            Self::Tiles => "tiles",
            Self::Contours => "contours",
            Self::FilledContours => "filled_contours",
            Self::TilesContours => "tiles_contours",
            Self::GradientContours => "gradient_contours",
        }
    }
}

/// What a contour view declares: its levels, value scale, colours, out-of-range and missing
/// rules, and the field's strip height.
#[derive(Debug, Clone, PartialEq)]
pub struct ContourRequest {
    pub levels: LevelRule,
    /// The value scale's transform: levels are generated, values interpolated and colours read on
    /// it.
    pub value_transform: Transform,
    pub palette: PaletteKind,
    /// The colour scale's limits; absent is the values' range widened to every level.
    pub limits: Option<[f64; 2]>,
    /// A diverging palette's middle value, required with one.
    pub midpoint: Option<f64>,
    pub out_of_range: OutOfRange,
    pub missing: MissingPolicy,
    pub strip_height: f64,
}

impl Default for ContourRequest {
    fn default() -> Self {
        Self {
            levels: LevelRule::Pretty(8),
            value_transform: Transform::Linear,
            palette: PaletteKind::Sequential,
            limits: None,
            midpoint: None,
            out_of_range: OutOfRange::Extend,
            missing: MissingPolicy::Refuse,
            strip_height: DEFAULT_STRIP_HEIGHT,
        }
    }
}

// ------------------------------------------------------------------------------------------
// The grid
// ------------------------------------------------------------------------------------------

/// A point on the grid's plane: `u`, `v` in plotted coordinates (where the statistic computes),
/// `x`, `y` in data units (what a figure serializes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridPoint {
    pub u: f64,
    pub v: f64,
    pub x: f64,
    pub y: f64,
}

impl GridPoint {
    fn key(&self) -> (u64, u64) {
        (self.u.to_bits(), self.v.to_bits())
    }
}

/// A complete rectilinear grid of vertex values.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    /// Distinct x coordinates, ascending.
    pub xs: Vec<f64>,
    /// Distinct y coordinates, ascending.
    pub ys: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    /// Row-major from the lowest y: `values[j * xs.len() + i]` at `(xs[i], ys[j])`.
    pub values: Vec<Option<f64>>,
    w: Vec<Option<f64>>,
    pub x_transform: Transform,
    pub y_transform: Transform,
    pub value_transform: Transform,
    pub missing_policy: MissingPolicy,
}

fn zero_normalized(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn distinct(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut v: Vec<f64> = values.collect();
    v.sort_by(f64::total_cmp);
    v.dedup();
    v
}

impl Grid {
    /// The grid of `vertices` (x, y, value): every pair of the distinct coordinates exactly once,
    /// in any order. Irregular or scattered points, a repeated vertex, a non-finite coordinate or
    /// one an axis transform cannot place are refused by name; a vertex without a finite value is
    /// refused unless `missing` masks it.
    pub fn from_vertices(
        vertices: &[(f64, f64, Option<f64>)],
        x_transform: Transform,
        y_transform: Transform,
        value_transform: Transform,
        missing: MissingPolicy,
    ) -> Result<Self, StatError> {
        for (r, (x, y, _)) in vertices.iter().enumerate() {
            if !(x.is_finite() && y.is_finite()) {
                return Err(err(format!(
                    "vertex {r}: the position ({x}, {y}) is not finite"
                )));
            }
        }
        let xs = distinct(vertices.iter().map(|p| zero_normalized(p.0)));
        let ys = distinct(vertices.iter().map(|p| zero_normalized(p.1)));
        if xs.len() < 2 || ys.len() < 2 {
            return Err(err(format!(
                "a contour needs at least two distinct coordinates on each axis; the grid has {} x and {} y",
                xs.len(),
                ys.len()
            )));
        }
        let (nx, ny) = (xs.len(), ys.len());
        let xi: HashMap<u64, usize> = xs
            .iter()
            .enumerate()
            .map(|(i, x)| (x.to_bits(), i))
            .collect();
        let yi: HashMap<u64, usize> = ys
            .iter()
            .enumerate()
            .map(|(j, y)| (y.to_bits(), j))
            .collect();
        let mut slot: Vec<Option<Option<f64>>> = vec![None; nx * ny];
        for (x, y, value) in vertices {
            let i = xi[&zero_normalized(*x).to_bits()];
            let j = yi[&zero_normalized(*y).to_bits()];
            if slot[j * nx + i].is_some() {
                return Err(err(format!(
                    "the vertex ({x}, {y}) appears twice: a grid holds one value per vertex"
                )));
            }
            slot[j * nx + i] = Some(*value);
        }
        let absent = slot.iter().filter(|s| s.is_none()).count();
        if absent > 0 {
            return Err(err(format!(
                "irregular or scattered points: {} points on {nx} x and {ny} y coordinates leave {absent} grid vertices absent; contours are drawn only from a complete rectilinear grid (no triangulation, smoothing or extrapolation)",
                vertices.len()
            )));
        }
        let place = |t: Transform, values: &[f64], axis: &str| -> Result<Vec<f64>, StatError> {
            values
                .iter()
                .map(|c| {
                    t.apply(*c).ok_or_else(|| {
                        err(format!(
                            "{axis} = {c} is outside the {axis} axis's {} transform",
                            transform_name(t)
                        ))
                    })
                })
                .collect()
        };
        let u = place(x_transform, &xs, "x")?;
        let v = place(y_transform, &ys, "y")?;
        let mut values = Vec::with_capacity(nx * ny);
        let mut w = Vec::with_capacity(nx * ny);
        let mut first_missing = None;
        for (k, s) in slot.into_iter().enumerate() {
            let value = s.flatten().filter(|v| v.is_finite());
            if value.is_none() && first_missing.is_none() {
                first_missing = Some(k);
            }
            let transformed = match value {
                Some(val) => Some(value_transform.apply(val).ok_or_else(|| {
                    err(format!(
                        "the value {val} at ({}, {}) is outside the value scale's {} transform",
                        xs[k % nx],
                        ys[k / nx],
                        transform_name(value_transform)
                    ))
                })?),
                None => None,
            };
            values.push(value);
            w.push(transformed);
        }
        if let (Some(k), MissingPolicy::Refuse) = (first_missing, missing) {
            let count = values.iter().filter(|v| v.is_none()).count();
            return Err(err(format!(
                "{count} grid vertices have no finite value (the first at ({}, {})); a contour view refuses them unless its request masks their cells (`--contour-missing mask`)",
                xs[k % nx],
                ys[k / nx]
            )));
        }
        Ok(Self {
            xs,
            ys,
            u,
            v,
            values,
            w,
            x_transform,
            y_transform,
            value_transform,
            missing_policy: missing,
        })
    }

    pub fn nx(&self) -> usize {
        self.xs.len()
    }

    pub fn ny(&self) -> usize {
        self.ys.len()
    }

    fn w_at(&self, i: usize, j: usize) -> Option<f64> {
        self.w[j * self.nx() + i]
    }

    fn point(&self, i: usize, j: usize) -> GridPoint {
        GridPoint {
            u: self.u[i],
            v: self.v[j],
            x: self.xs[i],
            y: self.ys[j],
        }
    }

    /// Whether the cell from `(i, j)` to `(i + 1, j + 1)` has a vertex without a value.
    pub fn cell_masked(&self, i: usize, j: usize) -> bool {
        [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            .iter()
            .any(|&(a, b)| self.w_at(a, b).is_none())
    }

    pub fn masked_cells(&self) -> usize {
        (0..self.ny() - 1)
            .flat_map(|j| (0..self.nx() - 1).map(move |i| (i, j)))
            .filter(|&(i, j)| self.cell_masked(i, j))
            .count()
    }

    pub fn missing_vertices(&self) -> usize {
        self.values.iter().filter(|v| v.is_none()).count()
    }

    /// The finite values' range.
    pub fn value_range(&self) -> Option<(f64, f64)> {
        let finite: Vec<f64> = self.values.iter().flatten().copied().collect();
        let lo = finite.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
    }

    /// The level `level` on the transformed value scale.
    fn level_w(&self, level: f64) -> Result<f64, StatError> {
        self.value_transform.apply(level).ok_or_else(|| {
            err(format!(
                "the level {level} is outside the value scale's {} transform",
                transform_name(self.value_transform)
            ))
        })
    }

    /// The point where `edge` crosses the transformed level `c`, if its ends are on either side of
    /// it.
    fn crossing(&self, edge: Edge, c: f64) -> Option<GridPoint> {
        let (i, j) = (edge.i, edge.j);
        let (bi, bj) = if edge.vertical {
            (i, j + 1)
        } else {
            (i + 1, j)
        };
        let (wa, wb) = (self.w_at(i, j)?, self.w_at(bi, bj)?);
        if (wa >= c) == (wb >= c) {
            return None;
        }
        let t = (c - wa) / (wb - wa);
        let (a, b) = (self.point(i, j), self.point(bi, bj));
        if t <= 0.0 {
            return Some(a);
        }
        if t >= 1.0 {
            return Some(b);
        }
        Some(if edge.vertical {
            let v = a.v + t * (b.v - a.v);
            GridPoint {
                u: a.u,
                v,
                x: a.x,
                y: self.y_transform.invert(v),
            }
        } else {
            let u = a.u + t * (b.u - a.u);
            GridPoint {
                u,
                v: a.v,
                x: self.x_transform.invert(u),
                y: a.y,
            }
        })
    }

    /// The cell's corners counterclockwise from its lower left, and its edges in the same order.
    fn corners(&self, i: usize, j: usize) -> [(usize, usize); 4] {
        [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
    }

    fn edges(&self, i: usize, j: usize) -> [Edge; 4] {
        [
            Edge {
                vertical: false,
                i,
                j,
            },
            Edge {
                vertical: true,
                i: i + 1,
                j,
            },
            Edge {
                vertical: false,
                i,
                j: j + 1,
            },
            Edge {
                vertical: true,
                i,
                j,
            },
        ]
    }

    /// The asymptotic decider: whether the bilinear saddle point of a saddle cell is above `c`.
    fn saddle_above(&self, w: [f64; 4], c: f64) -> bool {
        let d = w[0] + w[2] - w[1] - w[3];
        ((w[0] * w[2] - w[1] * w[3]) / d) >= c
    }

    /// The pairs of crossed edges (by counterclockwise edge index) one level's chords join in a
    /// cell, the pair holding edge 0 first. `above` classes the corners.
    fn pairs(
        &self,
        crossed: [bool; 4],
        above: [bool; 4],
        w: [f64; 4],
        c: f64,
    ) -> Vec<(usize, usize)> {
        let edges: Vec<usize> = (0..4).filter(|k| crossed[*k]).collect();
        match edges.len() {
            2 => vec![(edges[0], edges[1])],
            4 => {
                // Corners 0 and 2 on one side, 1 and 3 on the other. The chords cut off the
                // corners the saddle point is not with.
                let joined_above = self.saddle_above(w, c);
                let cut_even = above[0] != joined_above;
                if cut_even {
                    // Corners 0 and 2: chords (3, 0) and (1, 2).
                    vec![(3, 0), (1, 2)]
                } else {
                    vec![(0, 1), (2, 3)]
                }
            }
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Edge {
    vertical: bool,
    i: usize,
    j: usize,
}

fn shoelace(points: &[GridPoint]) -> f64 {
    let n = points.len();
    let mut twice = 0.0;
    for k in 0..n {
        let (a, b) = (points[k], points[(k + 1) % n]);
        twice += a.u * b.v - b.u * a.v;
    }
    0.5 * twice
}

/// The points with consecutive repeats (and a closing repeat) removed.
fn deduplicated(points: Vec<GridPoint>, closed: bool) -> Vec<GridPoint> {
    let mut out: Vec<GridPoint> = Vec::with_capacity(points.len());
    for p in points {
        if out.last().map(|q| q.key()) != Some(p.key()) {
            out.push(p);
        }
    }
    if closed {
        while out.len() > 1 && out[0].key() == out[out.len() - 1].key() {
            out.pop();
        }
    }
    out
}

// ------------------------------------------------------------------------------------------
// Isolines
// ------------------------------------------------------------------------------------------

/// One connected isoline: its points in order (a closed one ends where it starts).
#[derive(Debug, Clone, PartialEq)]
pub struct Isoline {
    pub points: Vec<GridPoint>,
    pub closed: bool,
}

/// The isolines of one level.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelLines {
    pub level: f64,
    pub components: Vec<Isoline>,
    /// Cell segments, zero-length ones included.
    pub segments: usize,
    /// Components dropped for having fewer than two distinct points.
    pub degenerate: usize,
}

struct Segment {
    from: Edge,
    to: Edge,
    a: GridPoint,
    b: GridPoint,
}

/// The isolines of `level`.
pub fn isolines(grid: &Grid, level: f64) -> Result<LevelLines, StatError> {
    let c = grid.level_w(level)?;
    let mut segments: Vec<Segment> = Vec::new();
    for j in 0..grid.ny() - 1 {
        for i in 0..grid.nx() - 1 {
            if grid.cell_masked(i, j) {
                continue;
            }
            let corners = grid.corners(i, j);
            let edges = grid.edges(i, j);
            let w = corners.map(|(a, b)| grid.w_at(a, b).unwrap_or(f64::NAN));
            let above = w.map(|x| x >= c);
            let points = edges.map(|e| grid.crossing(e, c));
            let crossed = points.map(|p| p.is_some());
            for (p, q) in grid.pairs(crossed, above, w, c) {
                // The corners the counterclockwise arc from p to q passes are on one side; with
                // them above, the chord runs q to p so the higher values are on its left.
                let first_corner = (p + 1) % 4;
                let (from, to) = if above[first_corner] { (q, p) } else { (p, q) };
                segments.push(Segment {
                    from: edges[from],
                    to: edges[to],
                    a: points[from].expect("crossed"),
                    b: points[to].expect("crossed"),
                });
            }
        }
    }
    let n = segments.len();
    let starts: HashMap<Edge, usize> = segments
        .iter()
        .enumerate()
        .map(|(k, s)| (s.from, k))
        .collect();
    let ends: HashMap<Edge, usize> = segments
        .iter()
        .enumerate()
        .map(|(k, s)| (s.to, k))
        .collect();
    let mut used = vec![false; n];
    let mut found: Vec<(usize, Isoline)> = Vec::new();
    let follow = |start: usize, used: &mut Vec<bool>| -> Vec<GridPoint> {
        let mut points = vec![segments[start].a, segments[start].b];
        used[start] = true;
        let mut at = start;
        while let Some(&next) = starts.get(&segments[at].to) {
            if used[next] {
                break;
            }
            used[next] = true;
            points.push(segments[next].b);
            at = next;
        }
        points
    };
    for s in 0..n {
        if !used[s] && !ends.contains_key(&segments[s].from) {
            let points = follow(s, &mut used);
            found.push((
                s,
                Isoline {
                    points,
                    closed: false,
                },
            ));
        }
    }
    for s in 0..n {
        if !used[s] {
            let mut points = follow(s, &mut used);
            // A closed ring returns to its first edge; its last point is its first.
            points.dedup_by_key(|p| p.key());
            if points.first().map(|p| p.key()) != points.last().map(|p| p.key()) {
                points.push(points[0]);
            }
            found.push((
                s,
                Isoline {
                    points,
                    closed: true,
                },
            ));
        }
    }
    found.sort_by_key(|(anchor, _)| *anchor);
    let mut components = Vec::new();
    let mut degenerate = 0usize;
    for (_, line) in found {
        let distinct_points = deduplicated(line.points.clone(), line.closed);
        if distinct_points.len() < 2 {
            degenerate += 1;
            continue;
        }
        let mut points = deduplicated(line.points, false);
        if line.closed && points.first().map(|p| p.key()) != points.last().map(|p| p.key()) {
            points.push(points[0]);
        }
        components.push(Isoline {
            points,
            closed: line.closed,
        });
    }
    Ok(LevelLines {
        level,
        components,
        segments: n,
        degenerate,
    })
}

// ------------------------------------------------------------------------------------------
// Bands
// ------------------------------------------------------------------------------------------

/// One simple counterclockwise piece of a band inside one cell (not closed: the last point
/// joins the first).
#[derive(Debug, Clone, PartialEq)]
pub struct BandPiece {
    pub cell: (usize, usize),
    pub points: Vec<GridPoint>,
    pub area: f64,
}

/// The region of the grid whose values are in `[lower, upper)` (an absent end is unbounded).
#[derive(Debug, Clone, PartialEq)]
pub struct Band {
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub pieces: Vec<BandPiece>,
    /// Pieces of zero area dropped.
    pub degenerate_pieces: usize,
    /// In plotted units.
    pub area: f64,
    /// Counterclockwise boundary rings: the band's connected components.
    pub components: usize,
    /// Clockwise boundary rings.
    pub holes: usize,
    /// Boundary rings of zero area.
    pub degenerate_rings: usize,
}

#[derive(Debug, Clone, Copy)]
enum Node {
    Corner {
        class: u8,
        p: GridPoint,
    },
    /// A crossing of the band's lower (`upper == false`) or upper level on edge `edge`.
    Crossing {
        upper: bool,
        edge: usize,
        p: GridPoint,
    },
}

impl Node {
    fn point(&self) -> GridPoint {
        match self {
            Self::Corner { p, .. } | Self::Crossing { p, .. } => *p,
        }
    }
}

fn band_pieces_in_cell(
    grid: &Grid,
    i: usize,
    j: usize,
    lo: Option<f64>,
    hi: Option<f64>,
) -> Result<Vec<Vec<GridPoint>>, StatError> {
    let corners = grid.corners(i, j);
    let edges = grid.edges(i, j);
    let w = corners.map(|(a, b)| grid.w_at(a, b).unwrap_or(f64::NAN));
    let class = |x: f64| -> u8 {
        if lo.is_some_and(|l| x < l) {
            0
        } else if hi.is_some_and(|h| x >= h) {
            2
        } else {
            1
        }
    };
    let classes = w.map(class);
    // The chords of each level: crossed edge -> its partner edge.
    let mut partner: BTreeMap<(bool, usize), usize> = BTreeMap::new();
    let mut crossing: BTreeMap<(bool, usize), GridPoint> = BTreeMap::new();
    for (upper, level) in [(false, lo), (true, hi)] {
        let Some(c) = level else { continue };
        let above = w.map(|x| x >= c);
        let points = edges.map(|e| grid.crossing(e, c));
        for (k, p) in points.iter().enumerate() {
            if let Some(p) = p {
                crossing.insert((upper, k), *p);
            }
        }
        for (p, q) in grid.pairs(points.map(|p| p.is_some()), above, w, c) {
            partner.insert((upper, p), q);
            partner.insert((upper, q), p);
        }
    }
    // The boundary counterclockwise: each corner, then the crossings on the edge it starts, in
    // the order the edge is walked (values change monotonically along an edge).
    let mut nodes: Vec<Node> = Vec::new();
    for k in 0..4 {
        nodes.push(Node::Corner {
            class: classes[k],
            p: grid.point(corners[k].0, corners[k].1),
        });
        let rising = w[(k + 1) % 4] > w[k];
        let order = if rising { [false, true] } else { [true, false] };
        for upper in order {
            if let Some(p) = crossing.get(&(upper, k)) {
                nodes.push(Node::Crossing {
                    upper,
                    edge: k,
                    p: *p,
                });
            }
        }
    }
    let m = nodes.len();
    // The class of the boundary just after each node.
    let mut after = vec![0u8; m];
    let mut current = classes[0];
    for (n, node) in nodes.iter().enumerate() {
        current = match node {
            Node::Corner { class, .. } => *class,
            Node::Crossing { upper: false, .. } => {
                if current == 0 {
                    1
                } else {
                    0
                }
            }
            Node::Crossing { upper: true, .. } => {
                if current == 1 {
                    2
                } else {
                    1
                }
            }
        };
        after[n] = current;
    }
    let index_of = |upper: bool, edge: usize| -> Option<usize> {
        nodes.iter().position(|node| {
            matches!(node, Node::Crossing { upper: u, edge: e, .. } if *u == upper && *e == edge)
        })
    };
    let mut visited = vec![false; m];
    let mut pieces = Vec::new();
    for start in 0..m {
        if after[start] != 1 || visited[start] {
            continue;
        }
        let mut ring = Vec::new();
        let mut at = start;
        let mut steps = 0usize;
        loop {
            steps += 1;
            if steps > 4 * m + 4 {
                return Err(err(format!(
                    "internal: the band walk of cell ({i}, {j}) does not close"
                )));
            }
            ring.push(nodes[at].point());
            if after[at] == 1 {
                visited[at] = true;
                at = (at + 1) % m;
            } else {
                let Node::Crossing { upper, edge, .. } = nodes[at] else {
                    return Err(err(format!(
                        "internal: the band walk of cell ({i}, {j}) leaves the band at a corner"
                    )));
                };
                let to = partner.get(&(upper, edge)).copied().ok_or_else(|| {
                    err(format!("internal: an unpaired crossing in cell ({i}, {j})"))
                })?;
                at = index_of(upper, to).ok_or_else(|| {
                    err(format!("internal: a missing crossing in cell ({i}, {j})"))
                })?;
                if after[at] != 1 {
                    return Err(err(format!(
                        "internal: a chord of cell ({i}, {j}) does not return to the band"
                    )));
                }
            }
            if at == start {
                break;
            }
        }
        pieces.push(ring);
    }
    Ok(pieces)
}

/// The band `[lower, upper)` (an absent end unbounded), cut along the grid cells.
pub fn isoband(grid: &Grid, lower: Option<f64>, upper: Option<f64>) -> Result<Band, StatError> {
    let lo = lower.map(|l| grid.level_w(l)).transpose()?;
    let hi = upper.map(|u| grid.level_w(u)).transpose()?;
    if let (Some(a), Some(b)) = (lo, hi) {
        if a.partial_cmp(&b) != Some(std::cmp::Ordering::Less) {
            return Err(err(format!(
                "the band [{lower:?}, {upper:?}) is empty: its lower level is not below its upper"
            )));
        }
    }
    let mut pieces = Vec::new();
    let mut degenerate_pieces = 0usize;
    for j in 0..grid.ny() - 1 {
        for i in 0..grid.nx() - 1 {
            if grid.cell_masked(i, j) {
                continue;
            }
            for ring in band_pieces_in_cell(grid, i, j, lo, hi)? {
                let points = deduplicated(ring, true);
                let area = if points.len() >= 3 {
                    shoelace(&points)
                } else {
                    0.0
                };
                if area > 0.0 {
                    pieces.push(BandPiece {
                        cell: (i, j),
                        points,
                        area,
                    });
                } else {
                    degenerate_pieces += 1;
                }
            }
        }
    }
    let area = pieces.iter().map(|p| p.area).sum();
    let (components, holes, degenerate_rings) = boundary_rings(&pieces);
    Ok(Band {
        lower,
        upper,
        pieces,
        degenerate_pieces,
        area,
        components,
        holes,
        degenerate_rings,
    })
}

type Key = (u64, u64);

/// The band's boundary rings from its pieces: every piece edge whose reverse another piece holds
/// is interior and cancels; the rest are stitched into rings, turning left where a point has
/// several ways on. Returns the counterclockwise, clockwise and zero-area rings' counts.
fn boundary_rings(pieces: &[BandPiece]) -> (usize, usize, usize) {
    let mut edges: BTreeMap<(Key, Key), (i64, GridPoint, GridPoint)> = BTreeMap::new();
    for piece in pieces {
        let n = piece.points.len();
        for k in 0..n {
            let (a, b) = (piece.points[k], piece.points[(k + 1) % n]);
            let reverse = (b.key(), a.key());
            match edges.get_mut(&reverse) {
                Some(entry) if entry.0 > 0 => entry.0 -= 1,
                _ => edges.entry((a.key(), b.key())).or_insert((0, a, b)).0 += 1,
            }
        }
    }
    let boundary: Vec<(GridPoint, GridPoint)> = edges
        .values()
        .flat_map(|(count, a, b)| (0..*count).map(move |_| (*a, *b)))
        .collect();
    let mut outgoing: BTreeMap<Key, Vec<usize>> = BTreeMap::new();
    for (k, (a, _)) in boundary.iter().enumerate() {
        outgoing.entry(a.key()).or_default().push(k);
    }
    let mut used = vec![false; boundary.len()];
    let (mut outer, mut holes, mut degenerate) = (0usize, 0usize, 0usize);
    for start in 0..boundary.len() {
        if used[start] {
            continue;
        }
        let mut ring = Vec::new();
        let mut at = start;
        loop {
            used[at] = true;
            let (a, b) = boundary[at];
            ring.push(a);
            if b.key() == boundary[start].0.key() {
                break;
            }
            let (du, dv) = (b.u - a.u, b.v - a.v);
            let next = outgoing
                .get(&b.key())
                .into_iter()
                .flatten()
                .copied()
                .filter(|&e| !used[e])
                .max_by(|&e, &f| {
                    let turn = |e: usize| {
                        let (c, d) = boundary[e];
                        let (eu, ev) = (d.u - c.u, d.v - c.v);
                        mantra_types::math::atan2(du * ev - dv * eu, du * eu + dv * ev)
                    };
                    turn(e).total_cmp(&turn(f)).then(f.cmp(&e))
                });
            match next {
                Some(e) => at = e,
                None => break,
            }
        }
        let area = shoelace(&ring);
        if area > 0.0 {
            outer += 1;
        } else if area < 0.0 {
            holes += 1;
        } else {
            degenerate += 1;
        }
    }
    (outer, holes, degenerate)
}

// ------------------------------------------------------------------------------------------
// Levels and the colour scale
// ------------------------------------------------------------------------------------------

fn nice_step(raw: f64) -> f64 {
    let exponent = mantra_types::math::log10(raw).floor();
    let base = mantra_types::math::powf(10.0, exponent);
    let f = raw / base;
    let nice = if f < 1.5 {
        1.0
    } else if f < 3.0 {
        2.0
    } else if f < 7.0 {
        5.0
    } else {
        10.0
    };
    nice * base
}

/// The levels `rule` gives on `grid`, strictly increasing, each inside the value scale's
/// transform.
pub fn resolve_levels(grid: &Grid, rule: &LevelRule) -> Result<Vec<f64>, StatError> {
    resolve_levels_within(grid, rule, None)
}

/// [`resolve_levels`] under the colour scale's declared `limits`: a generated rule places its
/// levels over the grid's range clipped to the limits (`quantile:N` over the values inside them),
/// so every generated level has a colour. Declared levels are not moved; the limits check refuses
/// one outside them. Limits that are not increasing finite values of the transform are left to
/// that check too.
pub fn resolve_levels_within(
    grid: &Grid,
    rule: &LevelRule,
    limits: Option<[f64; 2]>,
) -> Result<Vec<f64>, StatError> {
    let t = grid.value_transform;
    let (data_lo, data_hi) = grid
        .value_range()
        .ok_or_else(|| err("the grid has no finite value to place a level by"))?;
    let window = limits.filter(|&[a, b]| {
        a.is_finite() && b.is_finite() && a < b && t.apply(a).is_some() && t.apply(b).is_some()
    });
    let (lo, hi) = match window {
        Some([a, b]) => (data_lo.max(a), data_hi.min(b)),
        None => (data_lo, data_hi),
    };
    if let (Some([a, b]), false, false) = (window, matches!(rule, LevelRule::Explicit(_)), lo < hi)
    {
        return Err(err(format!(
            "the limits [{a}, {b}] hold no range of the grid's values [{data_lo}, {data_hi}]: \
             a level generator needs one; declare the levels"
        )));
    }
    let (tlo, thi) = (
        t.apply(lo).expect("placed on the grid"),
        t.apply(hi).expect("placed on the grid"),
    );
    let generated_span = || -> Result<(), StatError> {
        if thi > tlo {
            Ok(())
        } else {
            Err(err(format!(
                "every value of the grid is {lo}: a level generator needs a range; declare the levels"
            )))
        }
    };
    let levels: Vec<f64> = match rule {
        LevelRule::Explicit(levels) => {
            if levels.is_empty() {
                return Err(err("no level is declared"));
            }
            for l in levels {
                if !l.is_finite() || t.apply(*l).is_none() {
                    return Err(err(format!(
                        "the level {l} is not a finite value of the value scale's {} transform",
                        transform_name(t)
                    )));
                }
            }
            if levels
                .windows(2)
                .any(|w| w[0].partial_cmp(&w[1]) != Some(std::cmp::Ordering::Less))
            {
                return Err(err("the declared levels are not strictly increasing"));
            }
            levels.clone()
        }
        LevelRule::Equal(n) => {
            generated_span()?;
            (1..=*n)
                .map(|k| t.invert(tlo + (thi - tlo) * k as f64 / (*n as f64 + 1.0)))
                .collect()
        }
        LevelRule::Pretty(n) => {
            generated_span()?;
            let step = nice_step((thi - tlo) / *n as f64);
            let first = (tlo / step).floor() as i64 + 1;
            let last = (thi / step).ceil() as i64 - 1;
            // A multiple written with the step's decimals, so `0.3` is not `0.30000000000000004`.
            let decimals = (-mantra_types::math::log10(step).floor()).max(0.0) as usize;
            (first..=last)
                .map(|k| {
                    let v = k as f64 * step;
                    format!("{v:.decimals$}").parse::<f64>().unwrap_or(v)
                })
                .filter(|l| *l > tlo && *l < thi)
                .map(|l| t.invert(l))
                .collect()
        }
        LevelRule::Quantile(n) => {
            generated_span()?;
            let finite: Vec<f64> = grid
                .values
                .iter()
                .flatten()
                .copied()
                .filter(|v| *v >= lo && *v <= hi)
                .collect();
            let mut out: Vec<f64> = Vec::new();
            for k in 1..=*n {
                let (q, _) = quantile(&finite, k as f64 / (*n as f64 + 1.0), QuantileType::Type7);
                if let Some(q) = q {
                    if out.last().is_none_or(|last| q > *last) {
                        out.push(q);
                    }
                }
            }
            out
        }
    };
    if levels.is_empty() {
        return Err(err(
            "the level rule placed no level inside the grid's range",
        ));
    }
    Ok(levels)
}

/// The colour scale's limits under `request`, checked against the levels and the palette.
fn resolve_limits(
    grid: &Grid,
    levels: &[f64],
    request: &ContourRequest,
) -> Result<[f64; 2], StatError> {
    let t = request.value_transform;
    let (lo, hi) = grid
        .value_range()
        .ok_or_else(|| err("the grid has no finite value"))?;
    let limits = match request.limits {
        Some([a, b]) => {
            if !(a.is_finite() && b.is_finite() && a < b) {
                return Err(err(format!(
                    "the limits [{a}, {b}] are not increasing finite values"
                )));
            }
            if t.apply(a).is_none() || t.apply(b).is_none() {
                return Err(err(format!(
                    "the limits [{a}, {b}] are outside the value scale's {} transform",
                    transform_name(t)
                )));
            }
            if let Some(l) = levels.iter().find(|l| **l < a || **l > b) {
                return Err(err(format!(
                    "the level {l} is outside the limits [{a}, {b}]: it would have no colour"
                )));
            }
            [a, b]
        }
        None => [lo.min(levels[0]), hi.max(levels[levels.len() - 1])],
    };
    if limits[0] >= limits[1] {
        return Err(err(format!(
            "the colour scale's limits [{}, {}] are empty: declare limits",
            limits[0], limits[1]
        )));
    }
    match (request.palette, request.midpoint) {
        (PaletteKind::Diverging, None) => {
            return Err(err(
                "a diverging palette needs its midpoint declared (`--midpoint`)",
            ))
        }
        (_, Some(m)) if !(m > limits[0] && m < limits[1]) => {
            return Err(err(format!(
                "the midpoint {m} is not inside the limits [{}, {}]",
                limits[0], limits[1]
            )))
        }
        _ => {}
    }
    Ok(limits)
}

// ------------------------------------------------------------------------------------------
// The views
// ------------------------------------------------------------------------------------------

fn layer(id: &str, name: &str, role: SeriesRole, geom: Geom, table: &str, m: Mapping) -> Layer {
    let mut l = Layer::new(id, name, role, geom);
    l.table = Some(table.into());
    l.mapping = m;
    l
}

fn number_list(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn grid_record(grid: &Grid) -> serde_json::Value {
    json!({
        "convention": "vertex_values",
        "nx": grid.nx(),
        "ny": grid.ny(),
        "order": "x and y ascending, rows from the lowest y",
        "x_transform": transform_name(grid.x_transform),
        "y_transform": transform_name(grid.y_transform),
        "interpolation_space": "plotted coordinates",
        "missing_vertices": grid.missing_vertices(),
        "masked_cells": grid.masked_cells(),
    })
}

/// The table of the grid's vertices (x, y, value; `null` where a vertex has none): the source
/// every contour layer of a view records.
pub fn vertex_table(grid: &Grid) -> DataTable {
    let (mut x, mut y, mut value) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..grid.ny() {
        for i in 0..grid.nx() {
            x.push(grid.xs[i]);
            y.push(grid.ys[j]);
            value.push(grid.values[j * grid.nx() + i]);
        }
    }
    DataTable::new("vertices")
        .with(Column::finite("x", x))
        .with(Column::finite("y", y))
        .with(Column::number("value", value))
}

/// Adds the contour view `view` of `grid` to `figure` (whose axes are set): the vertex table, the
/// view's layers in drawing order and its colour scale, with each statistic recorded. `label` and
/// `unit` name the values. The tile view is not a contour view; with `TilesContours` the caller
/// has drawn the tiles and its fill scale is replaced by this one, which colours them the same way
/// under the same limits and palette.
pub fn add_contour_view(
    figure: &mut Figure,
    grid: &Grid,
    view: SurfaceView,
    request: &ContourRequest,
    label: &str,
    unit: Option<&str>,
) -> Result<(), StatError> {
    if view == SurfaceView::Tiles {
        return Err(err("the tile view is not a contour view"));
    }
    if grid.value_transform != request.value_transform {
        return Err(err(
            "the grid and the request name different value transforms",
        ));
    }
    if !(request.strip_height.is_finite() && request.strip_height > 0.0) {
        return Err(err(format!(
            "a field's strip height of {} CSS pixels is not positive",
            request.strip_height
        )));
    }
    let levels = resolve_levels_within(grid, &request.levels, request.limits)?;
    let limits = resolve_limits(grid, &levels, request)?;
    let (dmin, dmax) = grid.value_range().expect("checked");
    let t = request.value_transform;
    let tw = |v: f64| t.apply(v).expect("inside the transform");
    let mid = |a: f64, b: f64| t.invert(0.5 * (tw(a) + tw(b)));

    let mut common = BTreeMap::new();
    common.insert("grid".to_string(), grid_record(grid));
    common.insert("value_transform".into(), json!(transform_name(t)));
    common.insert("levels".into(), json!(levels));
    common.insert("level_rule".into(), request.levels.record());
    common.insert("saddle_policy".into(), json!(SADDLE_POLICY));
    common.insert("exact_level_policy".into(), json!(EXACT_LEVEL_POLICY));
    common.insert("missing_policy".into(), json!(request.missing.name()));
    common.insert("view".into(), json!(view.name()));
    common.insert("limits".into(), json!(limits));
    common.insert("midpoint".into(), json!(request.midpoint));
    common.insert(
        "palette".into(),
        json!(match request.palette {
            PaletteKind::Sequential => "sequential",
            PaletteKind::Diverging => "diverging",
        }),
    );
    common.insert(
        "out_of_range".into(),
        json!(match request.out_of_range {
            OutOfRange::Extend => "extend",
            OutOfRange::Clip => "clip",
        }),
    );

    figure.tables.push(vertex_table(grid));
    let mut steps = vec![limits[0]];
    steps.extend(
        levels
            .iter()
            .copied()
            .filter(|l| *l > limits[0] && *l < limits[1]),
    );
    steps.push(limits[1]);
    let fill = crate::ColorScale::Continuous {
        label: label.to_string(),
        unit: unit.map(str::to_string),
        palette: request.palette,
        limits: Some(limits),
        midpoint: request.midpoint,
        transform: t,
        breaks: Some(levels.clone()),
        steps: (view == SurfaceView::FilledContours).then(|| steps.clone()),
        // The rule is on the scale (and its marks on the colour bar) only where a value is beyond
        // a limit; the statistics record it always.
        out_of_range: (dmin < limits[0] || dmax > limits[1]).then_some(request.out_of_range),
        numbers: None,
    };
    let oob = match request.out_of_range {
        OutOfRange::Extend => "extend",
        OutOfRange::Clip => "clip",
    };
    let mut order: Vec<String> = Vec::new();

    if view == SurfaceView::GradientContours {
        let mut parameters = common.clone();
        parameters.insert("limits".into(), json!(limits));
        parameters.insert("midpoint".into(), json!(request.midpoint));
        parameters.insert("out_of_range".into(), json!(oob));
        parameters.insert(
            "sampling".into(),
            json!({
                "kind": "horizontal_strips",
                "strip_height_css_px": request.strip_height,
                "along_strip": "exact: a gradient stop at every cell edge and palette stop",
                "across_strip": "the strip's centre line",
            }),
        );
        parameters.insert(
            "clipping".into(),
            json!("the grid's domain: never extrapolated; masked cells not drawn"),
        );
        let mut field = layer(
            "field",
            label,
            SeriesRole::Distribution,
            Geom::Field {
                interpolation: FieldInterpolation::BilinearV1,
                strip_height: request.strip_height,
            },
            "vertices",
            Mapping {
                x: Some("x".into()),
                y: Some("y".into()),
                fill: Some("value".into()),
                ..Mapping::default()
            },
        );
        field.stat = StatRecord {
            transform: "bilinear_field".into(),
            algorithm: Some(FieldInterpolation::BilinearV1.name().into()),
            parameters,
            source_table: Some("vertices".into()),
        };
        field.in_legend = false;
        figure.layers.push(field);
        order.push("field".into());
    }

    if view == SurfaceView::FilledContours {
        // Band edges: the levels and each declared limit inside the values' range.
        let mut edges: Vec<f64> = levels.clone();
        if limits[0] > dmin {
            edges.push(limits[0]);
        }
        if limits[1] < dmax {
            edges.push(limits[1]);
        }
        edges.sort_by(f64::total_cmp);
        edges.dedup();
        let mut bounds: Vec<(Option<f64>, Option<f64>)> = vec![(None, Some(edges[0]))];
        for w in edges.windows(2) {
            bounds.push((Some(w[0]), Some(w[1])));
        }
        bounds.push((Some(edges[edges.len() - 1]), None));
        let (mut x, mut y, mut piece_id, mut band_index, mut value) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut records = Vec::new();
        let mut total = 0.0;
        let mut piece_count = 0usize;
        for (b, (lower, upper)) in bounds.iter().enumerate() {
            let band = isoband(grid, *lower, *upper)?;
            total += band.area;
            let below = upper.is_some_and(|u| u <= limits[0]);
            let above = lower.is_some_and(|l| l >= limits[1]);
            let range = if below {
                "under"
            } else if above {
                "over"
            } else {
                "in"
            };
            let drawn = range == "in" || request.out_of_range == OutOfRange::Extend;
            let colour_value = match range {
                "under" => limits[0],
                "over" => limits[1],
                _ => mid(
                    lower.map_or(limits[0], |l| l.max(limits[0])),
                    upper.map_or(limits[1], |u| u.min(limits[1])),
                ),
            };
            records.push(json!({
                "band": b,
                "lower": lower,
                "upper": upper,
                "range": range,
                "drawn": drawn,
                "fill_value": colour_value,
                "pieces": band.pieces.len(),
                "degenerate_pieces": band.degenerate_pieces,
                "components": band.components,
                "holes": band.holes,
                "degenerate_rings": band.degenerate_rings,
                "area": band.area,
            }));
            if !drawn {
                continue;
            }
            for piece in &band.pieces {
                let id = format!("b{b}p{piece_count}");
                piece_count += 1;
                for p in &piece.points {
                    x.push(p.x);
                    y.push(p.y);
                    piece_id.push(Some(id.clone()));
                    band_index.push(b as f64);
                    value.push(colour_value);
                }
            }
        }
        figure.tables.push(
            DataTable::new("bands")
                .with(Column::finite("x", x))
                .with(Column::finite("y", y))
                .with(Column::text("piece", ColumnRole::Value, piece_id))
                .with(Column::finite("band", band_index))
                .with(Column::finite("value", value)),
        );
        let mut parameters = common.clone();
        parameters.insert("limits".into(), json!(limits));
        parameters.insert("midpoint".into(), json!(request.midpoint));
        parameters.insert("out_of_range".into(), json!(oob));
        parameters.insert("tessellation".into(), json!(TESSELLATION));
        parameters.insert(
            "piece_order".into(),
            json!("band, then cell (rows from the lowest y, left to right), then the counterclockwise boundary walk"),
        );
        parameters.insert(
            "band_colour".into(),
            json!("the colour of the band's midpoint on the transformed scale between its edges clipped to the limits; an out-of-range band's nearer limit"),
        );
        parameters.insert("bands".into(), json!(records));
        parameters.insert("total_area".into(), json!(total));
        let mut bands = layer(
            "bands",
            label,
            SeriesRole::Distribution,
            Geom::Polygon,
            "bands",
            Mapping {
                x: Some("x".into()),
                y: Some("y".into()),
                group: Some("piece".into()),
                fill: Some("value".into()),
                ..Mapping::default()
            },
        );
        bands.stat = StatRecord {
            transform: "isobands".into(),
            algorithm: Some(MARCHING_SQUARES.into()),
            parameters,
            source_table: Some("vertices".into()),
        };
        bands.tiled = true;
        bands.opacity = Some(1.0);
        bands.outline_opacity = Some(0.0);
        bands.in_legend = false;
        figure.layers.push(bands);
        order.push("bands".into());
    }

    if view != SurfaceView::FilledContours {
        let (mut x, mut y, mut component, mut level_col) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut per_level = Vec::new();
        for (l, level) in levels.iter().enumerate() {
            let lines = isolines(grid, *level)?;
            let closed = lines.components.iter().filter(|c| c.closed).count();
            per_level.push(json!({
                "level": level,
                "components": lines.components.len(),
                "closed": closed,
                "open": lines.components.len() - closed,
                "segments": lines.segments,
                "degenerate": lines.degenerate,
                "points": lines.components.iter().map(|c| c.points.len()).sum::<usize>(),
            }));
            for (k, c) in lines.components.iter().enumerate() {
                let id = format!("l{l}c{k}");
                for p in &c.points {
                    x.push(p.x);
                    y.push(p.y);
                    component.push(Some(id.clone()));
                    level_col.push(*level);
                }
            }
        }
        figure.tables.push(
            DataTable::new("isolines")
                .with(Column::finite("x", x))
                .with(Column::finite("y", y))
                .with(Column::text("component", ColumnRole::Value, component))
                .with(Column::finite("level", level_col)),
        );
        let coloured = view == SurfaceView::Contours;
        let mut parameters = common.clone();
        parameters.insert(
            "orientation".into(),
            json!("higher values on the left: closed lines counterclockwise around a maximum"),
        );
        parameters.insert(
            "stitching".into(),
            json!("topological: segments joined by the grid edge and level they share; no distance tolerance"),
        );
        parameters.insert(
            "component_order".into(),
            json!("by the first segment's cell (rows from the lowest y, left to right) and place in it"),
        );
        parameters.insert(
            "clipping".into(),
            json!("open at the grid's boundary and at masked cells"),
        );
        parameters.insert(
            "stroke".into(),
            json!(if coloured {
                "the level's colour on the fill scale"
            } else {
                "fixed ink"
            }),
        );
        parameters.insert("labels".into(), json!({"kind": "none"}));
        parameters.insert("levels_shown_by".into(), json!("the colour bar's ticks"));
        parameters.insert("per_level".into(), json!(per_level));
        let mut lines = layer(
            "isolines",
            if coloured { label } else { "contour lines" },
            if coloured {
                SeriesRole::Predicted
            } else {
                SeriesRole::Observed
            },
            Geom::Line,
            "isolines",
            Mapping {
                x: Some("x".into()),
                y: Some("y".into()),
                group: Some("component".into()),
                fill: coloured.then(|| "level".to_string()),
                ..Mapping::default()
            },
        );
        lines.stat = StatRecord {
            transform: "isolines".into(),
            algorithm: Some(MARCHING_SQUARES.into()),
            parameters,
            source_table: Some("vertices".into()),
        };
        lines.in_legend = !coloured;
        if !coloured {
            lines.opacity = Some(0.85);
        }
        figure.layers.push(lines);
        order.push("isolines".into());
    }
    // The layer order, below to above, recorded on the field and band statistics.
    for l in figure.layers.iter_mut() {
        if matches!(l.stat.transform.as_str(), "bilinear_field" | "isobands") {
            l.stat.parameters.insert("layer_order".into(), json!(order));
        }
    }
    figure.fill = Some(fill);
    if view == SurfaceView::Contours {
        // Lines alone do not reach the grid's sides: the axes show the grid's domain.
        let (xs, ys) = (&grid.xs, &grid.ys);
        for (scale, lo, hi) in [
            (&mut figure.x, xs[0], xs[xs.len() - 1]),
            (&mut figure.y, ys[0], ys[ys.len() - 1]),
        ] {
            if let crate::Scale::Continuous {
                limits: l @ None, ..
            } = scale
            {
                *l = Some([lo, hi]);
            }
        }
    }
    figure.notes.push(format!(
        "{} view ({MARCHING_SQUARES}): levels {} ({}); bilinear edge interpolation in plotted coordinates, saddle cells by the asymptotic decider, a vertex on a level counted above it",
        view.name().replace('_', " "),
        number_list(&levels),
        match &request.levels {
            LevelRule::Explicit(_) => "declared".to_string(),
            LevelRule::Equal(n) => format!("{n} equal steps"),
            LevelRule::Pretty(n) => format!("pretty, about {n}"),
            LevelRule::Quantile(n) => format!("{n} quantiles"),
        }
    ));
    let masked = grid.masked_cells();
    if masked > 0 {
        figure.notes.push(format!(
            "{masked} cells with a vertex without a value ({} vertices) masked: not drawn",
            grid.missing_vertices()
        ));
    }
    if (dmin < limits[0] || dmax > limits[1]) && view != SurfaceView::Contours {
        figure.notes.push(format!(
            "values outside the limits [{}, {}] {}",
            limits[0],
            limits[1],
            match request.out_of_range {
                OutOfRange::Extend =>
                    "drawn in the nearer end colour (extension marks on the colour bar)",
                OutOfRange::Clip => "not filled",
            }
        ));
    }
    if view == SurfaceView::GradientContours {
        figure.notes.push(
            "the colour field is a bilinear display interpolation between the grid's vertices, not an evaluation between them".into(),
        );
    }
    Ok(())
}

/// A figure of `view` of the grid of `vertices`: the contour views' builder for any declared
/// complete rectilinear grid (the tile view draws each vertex's cell centred on it).
#[allow(clippy::too_many_arguments)]
pub fn grid_figure(
    title: &str,
    x: crate::Scale,
    y: crate::Scale,
    label: &str,
    unit: Option<&str>,
    vertices: &[(f64, f64, Option<f64>)],
    view: SurfaceView,
    request: &ContourRequest,
) -> Result<Figure, StatError> {
    let grid = Grid::from_vertices(
        vertices,
        x.transform(),
        y.transform(),
        request.value_transform,
        request.missing,
    )?;
    let mut figure = Figure::new(title, x, y);
    crate::builder::stamp(&mut figure, &format!("grid_{}", view.name()));
    if view == SurfaceView::Tiles || view == SurfaceView::TilesContours {
        tiles(&mut figure, &grid, label);
    }
    if view != SurfaceView::Tiles {
        add_contour_view(&mut figure, &grid, view, request, label, unit)?;
    }
    Ok(figure)
}

/// The tile view's cells of `grid`: a rectangle per vertex, centred on it and reaching halfway
/// to its neighbours, coloured by its value (a vertex without one is not drawn).
pub fn tiles(figure: &mut Figure, grid: &Grid, label: &str) {
    let half = |values: &[f64], i: usize| -> (f64, f64) {
        let l = if i > 0 {
            (values[i] - values[i - 1]) / 2.0
        } else {
            (values[i + 1] - values[i]) / 2.0
        };
        let r = if i + 1 < values.len() {
            (values[i + 1] - values[i]) / 2.0
        } else {
            l
        };
        (values[i] - l, values[i] + r)
    };
    let (mut x0, mut x1, mut y0, mut y1, mut v) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for j in 0..grid.ny() {
        for i in 0..grid.nx() {
            let Some(value) = grid.values[j * grid.nx() + i] else {
                continue;
            };
            let (l, r) = half(&grid.xs, i);
            let (d, u) = half(&grid.ys, j);
            x0.push(l);
            x1.push(r);
            y0.push(d);
            y1.push(u);
            v.push(value);
        }
    }
    figure.tables.push(
        DataTable::new("cells")
            .with(Column::finite("xmin", x0))
            .with(Column::finite("xmax", x1))
            .with(Column::finite("ymin", y0))
            .with(Column::finite("ymax", y1))
            .with(Column::finite("value", v)),
    );
    let mut cells = layer(
        "cells",
        label,
        SeriesRole::Distribution,
        Geom::Rect,
        "cells",
        Mapping {
            xmin: Some("xmin".into()),
            xmax: Some("xmax".into()),
            ymin: Some("ymin".into()),
            ymax: Some("ymax".into()),
            fill: Some("value".into()),
            ..Mapping::default()
        },
    );
    cells.in_legend = false;
    figure.layers.push(cells);
    figure.fill = Some(crate::ColorScale::continuous(
        label,
        PaletteKind::Sequential,
    ));
}
