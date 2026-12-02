//! Glyphs lifted onto a surface's graph in a 3-D scene (issue #361, `docs/plotting.md`, "On the
//! surface"): what of a vector or point layer with a [`GraphLift`] is drawn, and where in the
//! surface's painter's order.
//!
//! A row sits at a vertex of its surface (validation holds it there, by id, to the bit). An
//! arrow's direction in the box is the display map's derivative applied to the row's own
//! `(u, v, w)`, `w` the producer's change in height along `(u, v)`: the graph's tangent, never the
//! mesh's. The segment is cut by the box, then at every grid line, cell diagonal and triangle
//! plane it crosses, so each piece lies in one triangle's vertical prism on one side of its
//! plane. None of that depends on the camera; it is what an HTML page's viewer is handed.
//!
//! The height-field painter's order paints cells in an order that vertical planes between them
//! make exact, and inside a cell the triangle on the eye's far side of the diagonal first. Those
//! planes separate whatever lies in the cells' prisms, so a piece painted next to its triangle is
//! in order with every other triangle: before it where the piece is on the side of the plane the
//! eye does not see, after it where it is on the side it does (`surface::draw`). Pieces beyond
//! the grid (inside a box with declared limits) take one of the extra columns or rows the order
//! adds on each side; pieces over a hole are painted in the hole's place.

use crate::surface::{Model, SurfaceModel, V3};
use mantra_plot_spec::{
    DataTable, Figure, Geom, GlyphDisplay, Layer, VectorHead, VectorKind, VectorLength,
};

/// A shaft with less than this many pixels uncovered is hidden; one with more than this many
/// covered is partly hidden. Display outcomes are about what a page shows.
pub(crate) const HIDDEN_PX: f64 = 0.5;

/// A point within this share of the box's half-diagonal of a triangle's plane is on it.
pub(crate) const ON_PLANE: f64 = 1e-9;

/// One of a cell's two triangles (`surface::Cell`): `lower` is `p00 p10 p11`, `upper` `p00 p01 p11`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Tri {
    Lower,
    Upper,
}

/// The side of a triangle's plane a piece lies on, by the triangle's top normal (the one facing
/// up the box's z axis). `On` where it lies in the plane, or there is no triangle to have one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    Above,
    Below,
    On,
}

/// Where a piece is painted: its column and row of the extended grid (0 and `n + 1` are the box
/// beyond the grid on each side, `k + 1` the grid's cell `k`), its triangle where it lies over a
/// cell, and the side of that triangle's plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Slot {
    pub column: usize,
    pub row: usize,
    pub tri: Option<Tri>,
    pub side: Side,
}

/// A piece of a shaft, from `a` to `b` in box coordinates, at parameters `ta..tb` of its arrow.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Piece {
    pub a: V3,
    pub b: V3,
    pub ta: f64,
    pub tb: f64,
    pub slot: Slot,
}

/// What a lifted row is in the box.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Shape {
    /// From `tail` to `tip`, in pieces; `clipped` where the box cut it, `tip_inside` where the tip
    /// is in the box (only then is a head drawn).
    Arrow {
        pieces: Vec<Piece>,
        tail: V3,
        tip: V3,
        clipped: bool,
        tip_inside: bool,
        headed: bool,
        head_px: f64,
    },
    /// A mark at a vertex of the grid (`i`, `j`), painted after the last of its cells.
    Mark { at: V3, vertex: [usize; 2] },
}

/// One row of a lifted layer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Lifted<'a> {
    pub layer: &'a Layer,
    /// The surface it is lifted onto, by its index in the model.
    pub surface: usize,
    pub row: usize,
    pub id: Option<String>,
    /// What is drawn, or why nothing is.
    pub shape: Result<Shape, GlyphDisplay>,
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scaled(a: V3, k: f64) -> V3 {
    [k * a[0], k * a[1], k * a[2]]
}

fn at(a: V3, b: V3, t: f64) -> V3 {
    add(a, scaled([b[0] - a[0], b[1] - a[1], b[2] - a[2]], t))
}

fn norm(a: V3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// The parameter range of `p(t) = a + t (b - a)`, `t` in `[0, 1]`, inside `[-half, half]`
/// (Liang-Barsky), or `None` where none of it is.
fn clip_segment(a: V3, b: V3, half: V3) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for k in 0..3 {
        let d = b[k] - a[k];
        for (p, q) in [(-d, a[k] + half[k]), (d, half[k] - a[k])] {
            if p == 0.0 {
                if q < 0.0 {
                    return None;
                }
            } else {
                let r = q / p;
                if p < 0.0 {
                    t0 = t0.max(r);
                } else {
                    t1 = t1.min(r);
                }
            }
        }
    }
    (t0 < t1).then_some((t0, t1))
}

/// Where a coordinate falls among a grid's box coordinates: 0 below the grid, `k + 1` in cell
/// `k`, `n + 1` above it (`n` cells).
fn locate(bounds: &[f64], value: f64) -> usize {
    let n = bounds.len().saturating_sub(1);
    let lo = bounds.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = bounds.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if n == 0 || value < lo {
        return 0;
    }
    if value > hi {
        return n + 1;
    }
    (0..n)
        .find(|&k| value >= bounds[k].min(bounds[k + 1]) && value <= bounds[k].max(bounds[k + 1]))
        .map_or(0, |k| k + 1)
}

/// Intervals along one axis of the box.
pub(crate) type Bounds = Vec<(f64, f64)>;

impl SurfaceModel<'_> {
    /// The extended grid's bounds along x and y: the box below the grid, the cells, the box above.
    pub fn extended_bounds(&self, half: V3) -> (Bounds, Bounds) {
        let extend = |b: &[f64], h: f64| {
            let lo = b.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = b.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut out = vec![(-h, lo.max(-h))];
            out.extend(b.windows(2).map(|w| (w[0].min(w[1]), w[0].max(w[1]))));
            out.push((hi.min(h), h));
            out
        };
        (extend(&self.xb, half[0]), extend(&self.yb, half[1]))
    }

    /// The pieces of the segment from `tail` to `tip` between parameters `t0` and `t1`.
    pub fn pieces(&self, tail: V3, tip: V3, t0: f64, t1: f64) -> Vec<Piece> {
        let d = [tip[0] - tail[0], tip[1] - tail[1], tip[2] - tail[2]];
        // Grid lines first.
        let mut ts = vec![t0, t1];
        for (k, lines) in [(0, &self.xb), (1, &self.yb)] {
            if d[k] != 0.0 {
                for v in lines.iter() {
                    let t = (v - tail[k]) / d[k];
                    if t > t0 && t < t1 {
                        ts.push(t);
                    }
                }
            }
        }
        ts.sort_by(f64::total_cmp);
        ts.dedup();
        let (nx, ny) = (
            self.xb.len().saturating_sub(1),
            self.yb.len().saturating_sub(1),
        );
        let mut out = Vec::new();
        for w in ts.windows(2) {
            let (ta, tb) = (w[0], w[1]);
            let mid = at(tail, tip, 0.5 * (ta + tb));
            let (column, row) = (locate(&self.xb, mid[0]), locate(&self.yb, mid[1]));
            let real = (1..=nx).contains(&column) && (1..=ny).contains(&row);
            if !real {
                out.push(self.piece(tail, tip, ta, tb, column, row, None, None));
                continue;
            }
            let (i, j) = (column - 1, row - 1);
            // The cell's diagonal from (i, j) to (i+1, j+1), and the side of it the lower
            // triangle (through (i+1, j)) is on.
            let p00 = [self.xb[i], self.yb[j]];
            let (ax, ay) = (self.xb[i + 1] - p00[0], self.yb[j + 1] - p00[1]);
            let side = |t: f64| {
                let q = at(tail, tip, t);
                ax * (q[1] - p00[1]) - ay * (q[0] - p00[0])
            };
            let lower_side = ax * (self.yb[j] - p00[1]) - ay * (self.xb[i + 1] - p00[0]);
            let (sa, sb) = (side(ta), side(tb));
            let mut parts = vec![(ta, tb)];
            if sa * sb < 0.0 {
                let t = ta + (tb - ta) * sa / (sa - sb);
                if t > ta && t < tb {
                    parts = vec![(ta, t), (t, tb)];
                }
            }
            for (pa, pb) in parts {
                let s = side(0.5 * (pa + pb));
                let tri = if s * lower_side > 0.0 {
                    Tri::Lower
                } else {
                    Tri::Upper
                };
                let triangle = self.cells[i][j].as_ref().and_then(|c| match tri {
                    Tri::Lower => c.lower.as_ref(),
                    Tri::Upper => c.upper.as_ref(),
                });
                let Some(triangle) = triangle else {
                    out.push(self.piece(tail, tip, pa, pb, column, row, Some(tri), None));
                    continue;
                };
                // The plane's crossing.
                let (n, a) = (triangle.normal, triangle.piece[0]);
                let f = |t: f64| {
                    let q = at(tail, tip, t);
                    n[0] * (q[0] - a[0]) + n[1] * (q[1] - a[1]) + n[2] * (q[2] - a[2])
                };
                let (fa, fb) = (f(pa), f(pb));
                let mut cuts = vec![(pa, pb)];
                let tolerance = ON_PLANE * norm(n) * self.reach;
                if fa * fb < 0.0 && fa.abs() > tolerance && fb.abs() > tolerance {
                    let t = pa + (pb - pa) * fa / (fa - fb);
                    if t > pa && t < pb {
                        cuts = vec![(pa, t), (t, pb)];
                    }
                }
                // A piece within rounding of the plane (a tangent of a plane lies in it) is on
                // it, and painted after it: never decided by the last bit.
                let tolerance = ON_PLANE * norm(n) * self.reach;
                for (qa, qb) in cuts {
                    let value = f(0.5 * (qa + qb));
                    let side = if value > tolerance {
                        Side::Above
                    } else if value < -tolerance {
                        Side::Below
                    } else {
                        Side::On
                    };
                    out.push(self.piece(tail, tip, qa, qb, column, row, Some(tri), Some(side)));
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn piece(
        &self,
        tail: V3,
        tip: V3,
        ta: f64,
        tb: f64,
        column: usize,
        row: usize,
        tri: Option<Tri>,
        side: Option<Side>,
    ) -> Piece {
        Piece {
            a: at(tail, tip, ta),
            b: at(tail, tip, tb),
            ta,
            tb,
            slot: Slot {
                column,
                row,
                tri,
                side: side.unwrap_or(Side::On),
            },
        }
    }
}

/// Every lifted layer's rows, decomposed. `box_per_px` turns a direction-only or fixed length in
/// pixels into the box's units: the page's scale where the declared camera draws the box.
pub(crate) fn decompose<'a>(figure: &'a Figure, model: &Model, box_per_px: f64) -> Vec<Lifted<'a>> {
    let mut out = Vec::new();
    for layer in &figure.layers {
        let (Some(lift), Some(table)) = (
            &layer.graph_lift,
            layer.table.as_ref().and_then(|t| figure.table(t)),
        ) else {
            continue;
        };
        let Some(surface) = model
            .surfaces
            .iter()
            .position(|s| s.layer.id == lift.surface)
        else {
            continue;
        };
        for r in 0..table.rows() {
            out.push(Lifted {
                layer,
                surface,
                row: r,
                id: layer
                    .mapping
                    .id
                    .as_ref()
                    .and_then(|c| table.column(c))
                    .and_then(|c| c.values.text_at(r))
                    .map(ToString::to_string),
                shape: shape_of(layer, table, r, model, &model.surfaces[surface], box_per_px),
            });
        }
    }
    out
}

fn shape_of(
    layer: &Layer,
    table: &DataTable,
    r: usize,
    model: &Model,
    surface: &SurfaceModel,
    box_per_px: f64,
) -> Result<Shape, GlyphDisplay> {
    let m = &layer.mapping;
    let number = |name: &Option<String>| {
        name.as_ref()
            .and_then(|c| table.column(c))
            .and_then(|c| c.values.number_at(r))
            .filter(|v| v.is_finite())
    };
    let data = [number(&m.x), number(&m.y), number(&m.z)];
    let mut base = [0.0; 3];
    for k in 0..3 {
        base[k] = data[k]
            .and_then(|v| model.maps[k].of(v))
            .filter(|v| v.is_finite())
            .ok_or(GlyphDisplay::NotPlaced)?;
    }
    // A declared bias lifts the glyph off the graph along the box's z axis.
    if let Some(bias) = layer.graph_lift.as_ref().and_then(|l| l.bias_px) {
        base[2] += bias * box_per_px;
    }
    let half = model.half;
    if layer.geom == Geom::Point {
        if (0..3).any(|k| base[k].abs() > half[k] * (1.0 + 1e-12)) {
            return Err(GlyphDisplay::OutsideView);
        }
        let find = |b: &[f64], v: f64| b.iter().position(|x| x.to_bits() == v.to_bits());
        let vertex = [
            find(&surface.xb, base[0]).ok_or(GlyphDisplay::NotPlaced)?,
            find(&surface.yb, base[1]).ok_or(GlyphDisplay::NotPlaced)?,
        ];
        return Ok(Shape::Mark { at: base, vertex });
    }
    let Some(vector) = &layer.vector else {
        return Err(GlyphDisplay::NotPlaced);
    };
    debug_assert!(vector.kind != VectorKind::Displacement);
    let (u, v, w) = (
        number(&m.u).ok_or(GlyphDisplay::NotPlaced)?,
        number(&m.v).ok_or(GlyphDisplay::NotPlaced)?,
        number(&m.w).ok_or(GlyphDisplay::NotPlaced)?,
    );
    if u == 0.0 && v == 0.0 {
        return Err(GlyphDisplay::ZeroVector);
    }
    // The display map's derivative at the base, axis by axis: the box's extent over the plotted
    // domain, times the transform's derivative, its sign flipped where the axis is reversed.
    let mut tangent = [0.0; 3];
    for (k, c) in [u, v, w].into_iter().enumerate() {
        let map = &model.maps[k];
        let slope = map.extent / (map.hi - map.lo)
            * map
                .transform
                .derivative(data[k].unwrap_or(f64::NAN))
                .ok_or(GlyphDisplay::NotPlaced)?
            * if map.reverse { -1.0 } else { 1.0 };
        tangent[k] = slope * c;
    }
    let length = norm(tangent);
    if !length.is_finite() {
        return Err(GlyphDisplay::NotPlaced);
    }
    if length == 0.0 {
        return Err(GlyphDisplay::ZeroVector);
    }
    let drawn = match vector.display.length {
        VectorLength::SignedRaw { scale } => scaled(tangent, scale),
        VectorLength::DirectionOnly { length_px } | VectorLength::FixedLength { length_px } => {
            scaled(tangent, length_px * box_per_px / length)
        }
    };
    let back = match vector.display.anchor {
        mantra_plot_spec::VectorAnchor::Tail => 0.0,
        mantra_plot_spec::VectorAnchor::Middle => 0.5,
        mantra_plot_spec::VectorAnchor::Tip => 1.0,
    };
    let tail = add(base, scaled(drawn, -back));
    let tip = add(tail, drawn);
    let (t0, t1) = clip_segment(tail, tip, half).ok_or(GlyphDisplay::OutsideView)?;
    Ok(Shape::Arrow {
        pieces: surface.pieces(tail, tip, t0, t1),
        tail,
        tip,
        clipped: t0 > 0.0 || t1 < 1.0,
        tip_inside: t1 >= 1.0,
        headed: vector.display.head == VectorHead::Arrow,
        head_px: vector.display.head_px,
    })
}

/// A page point covers a glyph only this far inside a triangle's edges, in pixels: a shaft along
/// a shared edge of the mesh (a tangent along a grid line of a plane) is not covered by rounding,
/// which is near 1e-12 px. No wider: a shaft that leaves its vertex nearly along an edge of the
/// triangle that hides it would stay inside a wider margin for pixels.
pub(crate) const COVER_MARGIN_PX: f64 = 1e-6;

/// The part of the screen segment from `a` to `b` inside a convex polygon (Cyrus-Beck), at least
/// [`COVER_MARGIN_PX`] inside every edge, as a parameter range of the segment.
pub(crate) fn inside_convex(
    a: (f64, f64),
    b: (f64, f64),
    polygon: &[(f64, f64)],
) -> Option<(f64, f64)> {
    let n = polygon.len();
    if n < 3 {
        return None;
    }
    // The polygon's orientation, so "inside" is the same side of every edge.
    let area: f64 = (0..n)
        .map(|k| {
            let (p, q) = (polygon[k], polygon[(k + 1) % n]);
            p.0 * q.1 - q.0 * p.1
        })
        .sum();
    if area == 0.0 {
        return None;
    }
    let sign = area.signum();
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    let d = (b.0 - a.0, b.1 - a.1);
    for k in 0..n {
        let (p, q) = (polygon[k], polygon[(k + 1) % n]);
        let e = (q.0 - p.0, q.1 - p.1);
        let length = (e.0 * e.0 + e.1 * e.1).sqrt();
        if length == 0.0 {
            continue;
        }
        // Inside: the signed distance from the edge, sign * cross(e, x - p) / |e|, at least the
        // margin.
        let at_a = sign * (e.0 * (a.1 - p.1) - e.1 * (a.0 - p.0)) / length - COVER_MARGIN_PX;
        let along = sign * (e.0 * d.1 - e.1 * d.0) / length;
        if along == 0.0 {
            if at_a < 0.0 {
                return None;
            }
            continue;
        }
        let t = -at_a / along;
        if along > 0.0 {
            t0 = t0.max(t);
        } else {
            t1 = t1.min(t);
        }
        if t0 >= t1 {
            return None;
        }
    }
    Some((t0, t1))
}

/// The covered share of `[0, 1]` by the union of `ranges`.
pub(crate) fn covered(mut ranges: Vec<(f64, f64)>) -> f64 {
    ranges.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut total, mut end) = (0.0, 0.0_f64);
    for (a, b) in ranges {
        let a = a.max(end);
        if b > a {
            total += b - a;
            end = b;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_segment_is_clipped_to_the_box_and_a_range_covered_once() {
        let half = [1.0, 1.0, 1.0];
        assert_eq!(
            clip_segment([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], half),
            Some((0.25, 0.75))
        );
        assert_eq!(clip_segment([2.0, 2.0, 0.0], [3.0, 2.0, 0.0], half), None);
        assert_eq!(clip_segment([2.0, 0.0, 0.0], [2.0, 0.5, 0.0], half), None);
        assert!((covered(vec![(0.0, 0.5), (0.25, 0.75), (0.9, 1.0)]) - 0.85).abs() < 1e-15);
        assert_eq!(covered(Vec::new()), 0.0);
        let square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        let (t0, t1) = inside_convex((-1.0, 0.5), (3.0, 0.5), &square).unwrap();
        assert!((t0 - 0.25).abs() < 1e-6 && (t1 - 0.5).abs() < 1e-6);
        // Either orientation; a segment along an edge's outside misses.
        let reversed: Vec<_> = square.iter().rev().copied().collect();
        assert_eq!(
            inside_convex((-1.0, 0.5), (3.0, 0.5), &reversed),
            Some((t0, t1))
        );
        assert_eq!(inside_convex((-1.0, 2.0), (3.0, 2.0), &square), None);
        assert_eq!(inside_convex((0.0, 0.0), (1.0, 1.0), &square[..2]), None);
        assert_eq!(locate(&[0.0, 1.0, 2.0], -0.5), 0);
        assert_eq!(locate(&[0.0, 1.0, 2.0], 1.5), 2);
        assert_eq!(locate(&[2.0, 1.0, 0.0], 1.5), 1);
        assert_eq!(locate(&[0.0, 1.0, 2.0], 2.5), 3);
    }
}
