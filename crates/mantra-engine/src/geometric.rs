//! The shortest-distance observation law of a record against a curve (issue #501,
//! `docs/geometric-residuals.md`).
//!
//! For a curve `f` on a declared interval `I`, a time scale `T` and a response scale `S`,
//! `q(u; t, y) = (t - u)^2 / T^2 + (y - f(u))^2 / S^2`, `d^2 = min over I of q`, and the law of the
//! response at the recorded time `t` is `exp(-d^2 / (2 s^2)) / Z(t)` with `Z(t)` the integral of the
//! kernel over the real line, a new nearest point at every ordinate.
//!
//! The curve is the piecewise polynomial through its values at the interval's knots
//! ([`knot_times`]), so it is linear in values any derivative carrier holds. Everything that is a
//! decision is made on values: the global nearest point, by branch and bound on the polynomials'
//! Bernstein ranges, and the panels of the quadrature, split where the nearest point jumps or
//! reaches an end of the interval. The law is then evaluated on the carrier over those panels: each
//! nearest point moves by chord steps, and so does each edge between two branches, so every
//! derivative of `log Z` has its boundary terms and none is written by hand.
//!
//! Two facts of the geometry carry the search. Nearest points at one time satisfy
//! `(v2 - v1) (f(u2) - f(u1)) >= 0`, so the foot's ordinate never decreases along the response and a
//! jump is found by bisection. And the responses within a given distance are one interval about
//! `f(t)`, so the kernel's tails are cut at a distance and not at a guess.

mod measure;
mod records;

pub(crate) use measure::declared_geometry;
pub use measure::{
    FootPoint, GeometricFailure, GeometricRecord, MeasuredGeometry, MeasuredRecords,
    ProjectionStatus, RecordCounts, RecordLaw,
};
pub use records::{is_knot, with_curve_knots, with_knots_on, KnotInterval};
pub(crate) use records::{mode_tolerance, visit, visit_nll, Sampler};

use std::sync::OnceLock;

use mantra_model::DualNumber;
use mantra_types::{math, MantraError, Result};

/// Panels of the curve, halving toward the interval's start, where a response to a dose bends.
const PANELS: usize = 8;
/// Pieces a search starts from: a quarter of a panel each.
const PIECES: usize = 4 * PANELS;
/// The degree of the polynomial of one panel.
const DEGREE: usize = 12;
/// Knots of a curve: the panels' Chebyshev points, shared at their ends.
pub(crate) const KNOTS: usize = PANELS * DEGREE + 1;
/// The largest interpolation error accepted, in standard deviations `s S` of a flat curve's law.
const CURVE_TOLERANCE: f64 = 1e-5;
/// The distance, in units of `s`, past which the kernel is cut: `exp(-81 / 2) = 2.6e-18`.
const REACH: f64 = 9.0;
/// The relative quadrature error of `Z` a panel is refined to.
const QUADRATURE_TOLERANCE: f64 = 1e-12;
/// Halvings of a panel before the law is refused.
const DEPTH: usize = 40;
/// How closely a jump of the nearest point is bracketed, in the response's scale. The two branches
/// are equally near there, so the bracket's own width reaches the normalizer squared.
const SWITCH_WIDTH: f64 = 1e-9;
/// Two local minima whose distances agree this closely are a tie.
const TIE_TOLERANCE: f64 = 1e-11;
/// `T^2` times half the curvature of `q` at a foot, below which it is degenerate and moves without
/// a derivative.
const DEGENERATE: f64 = 1e-8;

/// The declared scales, in the units of the events' time and of the prediction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeometricScales {
    pub time: f64,
    pub response: f64,
}

/// The times a curve on `[start, end]` is evaluated at, ascending.
pub fn knot_times(start: f64, end: f64) -> Vec<f64> {
    let mut times = Vec::with_capacity(KNOTS);
    for panel in 0..PANELS {
        let (a, b) = panel_ends(start, end, panel);
        for k in 0..DEGREE {
            times.push(if k == 0 { a } else { chebyshev_point(a, b, k) });
        }
    }
    times.push(end);
    times
}

fn panel_ends(start: f64, end: f64, panel: usize) -> (f64, f64) {
    let edge = |k: usize| match k {
        0 => start,
        PANELS => end,
        _ => start + (end - start) * 0.5f64.powi((PANELS - k) as i32),
    };
    (edge(panel), edge(panel + 1))
}

/// The `k`-th of a panel's Chebyshev points of the second kind, ascending.
fn chebyshev_point(a: f64, b: f64, k: usize) -> f64 {
    let x = -math::cos(std::f64::consts::PI * k as f64 / DEGREE as f64);
    0.5 * (a + b) + 0.5 * (b - a) * x
}

/// `[k][j]`: what the value at point `j` adds to the Chebyshev coefficient `k`.
fn coefficient_matrix() -> &'static [[f64; DEGREE + 1]; DEGREE + 1] {
    static MATRIX: OnceLock<[[f64; DEGREE + 1]; DEGREE + 1]> = OnceLock::new();
    MATRIX.get_or_init(|| {
        let n = DEGREE as f64;
        let half = |i: usize| if i == 0 || i == DEGREE { 0.5 } else { 1.0 };
        std::array::from_fn(|k| {
            std::array::from_fn(|j| {
                // The points ascend, so point `j` is `cos(pi (n - j) / n)`.
                let angle = std::f64::consts::PI * (k * (DEGREE - j)) as f64 / n;
                2.0 / n * half(k) * half(j) * math::cos(angle)
            })
        })
    })
}

/// The number of Taylor coefficients of the curve about a foot: a fourth-order carrier reads no
/// higher power of a nilpotent displacement.
const TAYLOR: usize = 5;
/// The same for the curve's first and second derivatives, which what is moved along the curve reads.
const TAYLOR_ALONG: usize = TAYLOR + 2;

/// `[m][k]`: the `m`-th derivative of the Chebyshev polynomial `T_k` at `x`, over `m!`.
fn chebyshev_taylor<const M: usize>(x: f64) -> [[f64; DEGREE + 1]; M] {
    // `T_k = 2 x T_{k-1} - T_{k-2}`, differentiated `m` times and divided by `m!`:
    // `t_{k,m} = 2 x t_{k-1,m} + 2 t_{k-1,m-1} - t_{k-2,m}`.
    let mut t = [[0.0; DEGREE + 1]; M];
    t[0][0] = 1.0;
    t[0][1] = x;
    if M > 1 {
        t[1][1] = 1.0;
    }
    for k in 2..=DEGREE {
        for m in 0..M {
            let lower = if m == 0 { 0.0 } else { t[m - 1][k - 1] };
            t[m][k] = 2.0 * x * t[m][k - 1] + 2.0 * lower - t[m][k - 2];
        }
    }
    t
}

/// `[m][j]`: what the value at point `j` of a panel of half-width `half` adds to the `m`-th Taylor
/// coefficient of the curve about the local position `x`.
fn taylor_weights<const M: usize>(x: f64, half: f64) -> [[f64; DEGREE + 1]; M] {
    let matrix = coefficient_matrix();
    let t = chebyshev_taylor::<M>(x);
    let mut scale = 1.0;
    std::array::from_fn(|m| {
        let row = std::array::from_fn(|j| {
            scale * (0..=DEGREE).map(|k| t[m][k] * matrix[k][j]).sum::<f64>()
        });
        scale /= half;
        row
    })
}

/// A polynomial on `[a, b]` by its Bernstein coefficients, whose extremes bound it.
#[derive(Debug, Clone)]
struct Piece {
    panel: usize,
    a: f64,
    b: f64,
    bernstein: [f64; DEGREE + 1],
    /// Bounds of `f`, `f'` and `f''` on the piece.
    value: (f64, f64),
    slope: (f64, f64),
    bend: (f64, f64),
}

fn range(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
    })
}

impl Piece {
    fn new(panel: usize, a: f64, b: f64, bernstein: [f64; DEGREE + 1]) -> Self {
        let n = DEGREE as f64;
        let width = b - a;
        let first = |k: usize| n * (bernstein[k + 1] - bernstein[k]) / width;
        let second = |k: usize| (n - 1.0) * (first(k + 1) - first(k)) / width;
        Self {
            panel,
            a,
            b,
            value: range(bernstein.iter().copied()),
            slope: range((0..DEGREE).map(first)),
            bend: range((0..DEGREE - 1).map(second)),
            bernstein,
        }
    }

    fn halves(&self) -> (Self, Self) {
        let mut work = self.bernstein;
        let mut left = [0.0; DEGREE + 1];
        let mut right = [0.0; DEGREE + 1];
        for level in 0..=DEGREE {
            left[level] = work[0];
            right[DEGREE - level] = work[DEGREE - level];
            for k in 0..DEGREE - level {
                work[k] = 0.5 * (work[k] + work[k + 1]);
            }
        }
        let middle = 0.5 * (self.a + self.b);
        (
            Self::new(self.panel, self.a, middle, left),
            Self::new(self.panel, middle, self.b, right),
        )
    }
}

/// `[i][k]`: the Bernstein coefficient `i` of the Chebyshev polynomial `T_k` on `[0, 1]`.
fn bernstein_matrix() -> &'static [[f64; DEGREE + 1]; DEGREE + 1] {
    static MATRIX: OnceLock<[[f64; DEGREE + 1]; DEGREE + 1]> = OnceLock::new();
    MATRIX.get_or_init(|| {
        // `T_k` on `[0, 1]` has Bernstein coefficients of its own degree
        // `(-1)^(k-i) C(2k, 2i) / C(k, i)`, raised to degree `DEGREE` one at a time.
        let choose = |n: usize, r: usize| -> f64 {
            (0..r).fold(1.0, |c, i| c * (n - i) as f64 / (i + 1) as f64)
        };
        let mut matrix = [[0.0; DEGREE + 1]; DEGREE + 1];
        for k in 0..=DEGREE {
            let mut coefficients: Vec<f64> = (0..=k)
                .map(|i| {
                    let sign = if (k - i) % 2 == 0 { 1.0 } else { -1.0 };
                    sign * choose(2 * k, 2 * i) / choose(k, i)
                })
                .collect();
            for degree in k..DEGREE {
                let next = (degree + 1) as f64;
                coefficients = (0..=degree + 1)
                    .map(|i| {
                        let share = i as f64 / next;
                        let below = if i == 0 { 0.0 } else { coefficients[i - 1] };
                        let here = coefficients.get(i).copied().unwrap_or(0.0);
                        share * below + (1.0 - share) * here
                    })
                    .collect();
            }
            for (row, value) in matrix.iter_mut().zip(coefficients) {
                row[k] = value;
            }
        }
        matrix
    })
}

/// Where a point projects onto the curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Foot {
    /// The foot's time and the curve there.
    pub time: f64,
    pub ordinate: f64,
    /// `q` at the foot, the squared scaled distance.
    pub squared_distance: f64,
    /// Whether the foot is an end of the interval, where the distance need not be stationary.
    pub at_end: bool,
    /// Half the second derivative of `q` in the foot's time, times `T^2`; `None` at an end.
    pub curvature: Option<f64>,
    panel: usize,
}

/// The nearest points of one observation.
#[derive(Debug, Clone, PartialEq)]
pub struct Projection {
    /// Every foot at the least distance, in time order: more than one is a tie.
    pub feet: Vec<Foot>,
    /// How far below the reported squared distance the true one can lie.
    pub gap: f64,
}

impl Projection {
    /// The first foot at the least distance.
    pub fn foot(&self) -> Foot {
        self.feet[0]
    }

    pub fn is_tie(&self) -> bool {
        self.feet.len() > 1
    }

    /// Refuses by name a search whose least distance has no value: the observation `y` at `time`
    /// is so far from the curve, in its scale, that the squared distance overflows.
    pub fn require_distance(&self, time: f64, y: f64) -> Result<()> {
        if self.foot().squared_distance.is_finite() {
            return Ok(());
        }
        Err(MantraError::Numerical(format!(
            "the observation {y} at time {time} is so far from the curve that its squared distance \
             has no finite value"
        )))
    }
}

/// A curve at its values, ready to be searched.
#[derive(Debug, Clone)]
pub struct Curve {
    start: f64,
    end: f64,
    panels: Vec<PanelPolynomial>,
    pieces: Vec<Piece>,
    interpolation_error: f64,
}

/// One panel's polynomial: its middle, half-width and Chebyshev coefficients.
#[derive(Debug, Clone)]
struct PanelPolynomial {
    middle: f64,
    half: f64,
    chebyshev: [f64; DEGREE + 1],
}

impl PanelPolynomial {
    /// The first three Taylor coefficients about `u`: what every search on values reads. It is
    /// [`taylor_weights`] applied to the panel's values, without the weights.
    fn expansion(&self, u: f64) -> [f64; 3] {
        let x = (u - self.middle) / self.half;
        let c = &self.chebyshev;
        let (mut before, mut here) = ([1.0, 0.0, 0.0], [x, 1.0, 0.0]);
        let mut sum = [c[0] + c[1] * x, c[1], 0.0];
        for coefficient in &c[2..] {
            let next = [
                2.0 * x * here[0] - before[0],
                2.0 * (x * here[1] + here[0]) - before[1],
                2.0 * (x * here[2] + here[1]) - before[2],
            ];
            for (total, term) in sum.iter_mut().zip(next) {
                *total += coefficient * term;
            }
            (before, here) = (here, next);
        }
        [sum[0], sum[1] / self.half, sum[2] / (self.half * self.half)]
    }
}

impl Curve {
    /// The curve on `[start, end]` with `values` at [`knot_times`].
    pub fn new(start: f64, end: f64, values: Vec<f64>) -> Result<Self> {
        if !(start.is_finite() && end.is_finite() && start < end) {
            return Err(MantraError::Validation(format!(
                "a distance curve runs over an interval start < end, got [{start}, {end}]"
            )));
        }
        if values.len() != KNOTS {
            return Err(MantraError::Validation(format!(
                "a distance curve has {KNOTS} knots, got {}",
                values.len()
            )));
        }
        if let Some(k) = values.iter().position(|v| !v.is_finite()) {
            return Err(MantraError::Numerical(format!(
                "the predicted curve is {} at time {}",
                values[k],
                knot_times(start, end)[k]
            )));
        }
        let mut pieces = Vec::with_capacity(PIECES);
        let mut panels = Vec::with_capacity(PANELS);
        let mut interpolation_error = 0.0f64;
        for panel in 0..PANELS {
            let (a, b) = panel_ends(start, end, panel);
            let nodes = &values[panel * DEGREE..=(panel + 1) * DEGREE];
            let chebyshev: [f64; DEGREE + 1] = std::array::from_fn(|k| {
                (0..=DEGREE)
                    .map(|j| coefficient_matrix()[k][j] * nodes[j])
                    .sum()
            });
            // The last coefficients of a resolved curve are at the size of what was left out.
            interpolation_error =
                interpolation_error.max(chebyshev[DEGREE - 1].abs() + chebyshev[DEGREE].abs());
            panels.push(PanelPolynomial {
                middle: 0.5 * (a + b),
                half: 0.5 * (b - a),
                chebyshev,
            });
            let bernstein = std::array::from_fn(|i| {
                (0..=DEGREE)
                    .map(|k| bernstein_matrix()[i][k] * chebyshev[k])
                    .sum()
            });
            let whole = Piece::new(panel, a, b, bernstein);
            let (left, right) = whole.halves();
            for half in [left, right] {
                let (first, second) = half.halves();
                pieces.push(first);
                pieces.push(second);
            }
        }
        Ok(Self {
            start,
            end,
            panels,
            pieces,
            interpolation_error,
        })
    }

    /// The size of the highest Chebyshev coefficients over the panels, which bounds what the
    /// polynomial leaves out of a resolved curve.
    pub fn interpolation_error(&self) -> f64 {
        self.interpolation_error
    }

    fn panel_of(&self, u: f64) -> usize {
        (0..PANELS)
            .find(|&panel| u <= panel_ends(self.start, self.end, panel).1)
            .unwrap_or(PANELS - 1)
    }

    /// The curve, its slope and half its second derivative at `u`.
    fn taylor(&self, panel: usize, u: f64) -> [f64; 3] {
        self.panels[panel].expansion(u)
    }

    /// The curve and its slope at `u`.
    pub fn at(&self, u: f64) -> (f64, f64) {
        let t = self.taylor(self.panel_of(u), u);
        (t[0], t[1])
    }

    /// The knots the curve at `u` is a combination of, and each one's weight: the curve is linear in
    /// its knots, so any derivative of `f(u)` at a held `u` is this combination of the knots'.
    pub fn weights_at(&self, u: f64) -> Vec<(usize, f64)> {
        let panel = self.panel_of(u);
        let (a, b) = panel_ends(self.start, self.end, panel);
        let half = 0.5 * (b - a);
        taylor_weights::<1>((u - 0.5 * (a + b)) / half, half)[0]
            .iter()
            .enumerate()
            .map(|(j, w)| (panel * DEGREE + j, *w))
            .collect()
    }

    /// The nearest points of `(t, v)` over the whole interval: branch and bound on the pieces'
    /// ranges, a piece `q` is convex on finished by a safeguarded Newton search.
    pub fn project(&self, scales: GeometricScales, t: f64, v: f64) -> Projection {
        let search = Search {
            curve: self,
            scales,
            t,
            v,
        };
        let mut found: Vec<Foot> = Vec::new();
        let seed = search.at_time(self.panel_of(t), t);
        let mut best = seed.squared_distance;
        // No bound rules a piece out against a distance that is not a number: every piece would be
        // halved to the last level.
        if !best.is_finite() {
            return Projection {
                feet: vec![seed],
                gap: f64::INFINITY,
            };
        }
        // An end the distance falls towards is a foot no stationary point leads to: halving a piece
        // only comes near it, and stays above it.
        let ends =
            [(0, self.start, 1.0), (PANELS - 1, self.end, -1.0)].map(|(panel, end, outward)| {
                (search.slope(panel, end).0 * outward >= 0.0).then(|| search.at_time(panel, end))
            });
        for end in ends.iter().flatten() {
            best = best.min(end.squared_distance);
            found.push(*end);
        }
        let mut gap = 0.0f64;
        let bounds: [f64; PIECES] = std::array::from_fn(|k| search.lower_bound(&self.pieces[k]));
        // The likeliest piece first; what it finds rules most of the others out.
        let first = (0..PIECES)
            .min_by(|&a, &b| bounds[a].total_cmp(&bounds[b]))
            .unwrap_or(0);
        for index in std::iter::once(first).chain((0..PIECES).filter(|&k| k != first)) {
            search.descend(
                &self.pieces[index],
                bounds[index],
                &mut best,
                &mut found,
                &mut gap,
                0,
            );
        }
        let limit = best + TIE_TOLERANCE * (1.0 + best);
        found.retain(|foot| foot.squared_distance <= limit);
        // Each piece is settled to the tolerance, so all of them can end just above the curve's own
        // point at `t`, which is then as near as any.
        if found.is_empty() {
            found.push(seed);
        }
        // A point a hair inside such an end is as near to rounding, and is the end.
        for end in ends.iter().flatten() {
            for foot in &mut found {
                if (foot.time - end.time).abs() <= 1e-6 * scales.time {
                    *foot = *end;
                }
            }
        }
        found.sort_by(|a, b| a.time.total_cmp(&b.time));
        // Neighbouring pieces meet at one time and find one foot twice.
        let mut feet: Vec<Foot> = Vec::with_capacity(found.len());
        for foot in found {
            // So is a minimum as flat as the tolerance, whose points are one foot and no tie.
            let one = |last: &Foot| {
                let apart = (foot.time - last.time) / scales.time;
                let middle = 0.5 * (foot.time + last.time);
                apart <= 1e-6
                    || apart <= 1e-2
                        && search
                            .at_time(self.panel_of(middle), middle)
                            .squared_distance
                            <= limit
            };
            match feet.last_mut() {
                Some(last) if one(last) => {
                    if foot.squared_distance < last.squared_distance {
                        *last = foot;
                    }
                }
                _ => feet.push(foot),
            }
        }
        Projection { feet, gap }
    }
}

struct Search<'a> {
    curve: &'a Curve,
    scales: GeometricScales,
    t: f64,
    v: f64,
}

impl Search<'_> {
    fn at_time(&self, panel: usize, u: f64) -> Foot {
        let c = self.curve.taylor(panel, u);
        let (time2, response2) = (self.scales.time.powi(2), self.scales.response.powi(2));
        let at_end = u <= self.curve.start || u >= self.curve.end;
        let curvature = 1.0 + time2 / response2 * (c[1] * c[1] + (c[0] - self.v) * 2.0 * c[2]);
        Foot {
            time: u,
            ordinate: c[0],
            squared_distance: (self.t - u).powi(2) / time2 + (self.v - c[0]).powi(2) / response2,
            at_end,
            curvature: (!at_end).then_some(curvature),
            panel,
        }
    }

    /// Half the slope of `q`, and half its curvature.
    fn slope(&self, panel: usize, u: f64) -> (f64, f64) {
        let c = self.curve.taylor(panel, u);
        let (time2, response2) = (self.scales.time.powi(2), self.scales.response.powi(2));
        (
            (u - self.t) / time2 + (c[0] - self.v) * c[1] / response2,
            1.0 / time2 + (c[1] * c[1] + (c[0] - self.v) * 2.0 * c[2]) / response2,
        )
    }

    fn lower_bound(&self, piece: &Piece) -> f64 {
        let outside = |x: f64, (lo, hi): (f64, f64)| (lo - x).max(x - hi).max(0.0);
        (outside(self.t, (piece.a, piece.b)) / self.scales.time).powi(2)
            + (outside(self.v, piece.value) / self.scales.response).powi(2)
    }

    /// The least half curvature of `q` on the piece, from the ranges of `f`, `f'` and `f''`: `q` is
    /// convex there where it is positive.
    fn least_curvature(&self, piece: &Piece) -> f64 {
        let slope2 = if piece.slope.0 <= 0.0 && piece.slope.1 >= 0.0 {
            0.0
        } else {
            piece.slope.0.powi(2).min(piece.slope.1.powi(2))
        };
        let distance = (piece.value.0 - self.v, piece.value.1 - self.v);
        let products = [
            distance.0 * piece.bend.0,
            distance.0 * piece.bend.1,
            distance.1 * piece.bend.0,
            distance.1 * piece.bend.1,
        ];
        let bend = products.into_iter().fold(f64::INFINITY, f64::min);
        1.0 / self.scales.time.powi(2) + (slope2 + bend) / self.scales.response.powi(2)
    }

    /// `q` at the middle of a piece it may not be convex on, and a lower bound of it on the piece
    /// from its expansion there: a concave parabola, least at an end. Its error falls as the cube
    /// of the piece's width, where that of the ranges alone falls as the width and about a flat
    /// minimum leaves a number of pieces that doubles with every halving.
    fn expanded(&self, piece: &Piece, least_curvature: f64) -> (Foot, f64) {
        let middle = 0.5 * (piece.a + piece.b);
        let half = 0.5 * (piece.b - piece.a);
        let foot = self.at_time(piece.panel, middle);
        let slope = self.slope(piece.panel, middle).0;
        let bound = foot.squared_distance - 2.0 * slope.abs() * half
            + least_curvature.min(0.0) * half * half;
        (foot, bound)
    }

    fn descend(
        &self,
        piece: &Piece,
        bound: f64,
        best: &mut f64,
        found: &mut Vec<Foot>,
        gap: &mut f64,
        depth: usize,
    ) {
        if bound > *best + TIE_TOLERANCE * (1.0 + *best) {
            return;
        }
        let least_curvature = self.least_curvature(piece);
        if least_curvature > 0.0 {
            let foot = self.minimum(piece);
            *best = best.min(foot.squared_distance);
            // A minimum on an inner side of a piece is the neighbour's, or its side's own kink.
            found.push(foot);
            return;
        }
        let (foot, expanded) = self.expanded(piece, least_curvature);
        *best = best.min(foot.squared_distance);
        let bound = bound.max(expanded);
        let tolerance = TIE_TOLERANCE * (1.0 + *best);
        if bound > *best + tolerance {
            return;
        }
        if foot.squared_distance - bound <= tolerance || depth == DEPTH {
            *gap = gap.max(foot.squared_distance - bound);
            found.push(foot);
            return;
        }
        let (left, right) = piece.halves();
        let mut sides = [
            (self.lower_bound(&left), left),
            (self.lower_bound(&right), right),
        ];
        if sides[1].0 < sides[0].0 {
            sides.swap(0, 1);
        }
        for (bound, side) in &sides {
            self.descend(side, *bound, best, found, gap, depth + 1);
        }
    }

    /// The minimum of `q` on a piece it is convex on.
    fn minimum(&self, piece: &Piece) -> Foot {
        let (mut lo, mut hi) = (piece.a, piece.b);
        let below = self.slope(piece.panel, lo).0;
        if below >= 0.0 {
            return self.at_time(piece.panel, lo);
        }
        let above = self.slope(piece.panel, hi).0;
        if above <= 0.0 {
            return self.at_time(piece.panel, hi);
        }
        let mut u = lo - below * (hi - lo) / (above - below);
        for _ in 0..100 {
            let (slope, curvature) = self.slope(piece.panel, u);
            if slope > 0.0 {
                hi = u;
            } else {
                lo = u;
            }
            let newton = u - slope / curvature;
            let next = if curvature > 0.0 && newton > lo && newton < hi {
                newton
            } else {
                0.5 * (lo + hi)
            };
            // Newton's error is squared by the step that follows it.
            let done = (next - u).abs() <= 1e-10 * self.scales.time && next == newton
                || (next - u).abs() <= 2.0 * f64::EPSILON * u.abs().max(self.scales.time);
            u = next;
            if done {
                break;
            }
        }
        self.at_time(piece.panel, u)
    }
}

/// Where a panel of the quadrature ends, and the nearest point there.
#[derive(Debug, Clone, Copy)]
enum Edge {
    /// A response that does not move.
    Held { at: f64, foot: Foot },
    /// A point of the curve that does not move, and the response it is the nearest point of.
    Turn { at: f64, foot: Foot },
    /// Where the nearest point jumps from one foot to another: both are at one distance.
    Switch { at: f64, from: Foot, to: Foot },
    /// Where the nearest point reaches the end of the interval `foot` is.
    End { at: f64, foot: Foot },
}

impl Edge {
    fn at(&self) -> f64 {
        match self {
            Self::Held { at, .. }
            | Self::Turn { at, .. }
            | Self::Switch { at, .. }
            | Self::End { at, .. } => *at,
        }
    }

    /// The nearest point just below the edge.
    fn below(&self) -> &Foot {
        match self {
            Self::Held { foot, .. } | Self::Turn { foot, .. } | Self::End { foot, .. } => foot,
            Self::Switch { from, .. } => from,
        }
    }

    /// The nearest point just above it.
    fn above(&self) -> &Foot {
        match self {
            Self::Switch { to, .. } => to,
            other => other.below(),
        }
    }
}

/// What a panel is integrated over. The two are one integral: `v` is a function of the foot's time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Over {
    /// The response, the nearest point found at each.
    Response,
    /// The nearest point's time. Where the foot runs fast along the curve the kernel's derivatives
    /// in the response grow without bound, and in the foot's time everything is smooth.
    Foot,
    /// The response, at one foot: the two edges are one joint of the curve, apart by its own error.
    Joint,
}

#[derive(Debug, Clone, Copy)]
struct Node {
    /// Its position between the panel's ends, in what the panel is integrated over.
    position: f64,
    weight: f64,
    foot: Foot,
    /// The response, and what the node adds to an integral over the response.
    v: f64,
    measure: f64,
}

/// One panel: between two edges, its Gauss-Legendre points on values.
#[derive(Debug, Clone)]
struct Panel {
    lower: Edge,
    upper: Edge,
    over: Over,
    nodes: Vec<Node>,
}

/// The quadrature of one record's law at the values it was built at.
#[derive(Debug, Clone)]
pub struct LawPanels {
    panels: Vec<Panel>,
    /// `Z` on values, and what the last refinement moved it by.
    pub normalizer: f64,
    pub quadrature_error: f64,
    /// The nearest-point searches it took, the ones a refinement threw away included.
    pub searches: usize,
}

const NODES: usize = 12;

/// The twelve-point Gauss-Legendre rule on `[0, 1]`.
fn legendre() -> &'static [(f64, f64); NODES] {
    static RULE: OnceLock<[(f64, f64); NODES]> = OnceLock::new();
    RULE.get_or_init(|| {
        std::array::from_fn(|i| {
            let mut x = -math::cos(std::f64::consts::PI * (i as f64 + 0.75) / (NODES as f64 + 0.5));
            let mut slope = 0.0;
            for _ in 0..100 {
                let (mut below, mut here) = (1.0, x);
                for k in 2..=NODES {
                    let k = k as f64;
                    (below, here) = (here, ((2.0 * k - 1.0) * x * here - (k - 1.0) * below) / k);
                }
                slope = NODES as f64 * (x * here - below) / (x * x - 1.0);
                let step = here / slope;
                x -= step;
                if step.abs() <= 1e-16 {
                    break;
                }
            }
            (0.5 * (x + 1.0), 1.0 / ((1.0 - x * x) * slope * slope))
        })
    })
}

/// The law of the response at one recorded time, on values.
pub struct Law<'a> {
    pub curve: &'a Curve,
    pub scales: GeometricScales,
    pub time: f64,
    pub dispersion: f64,
}

impl Law<'_> {
    fn foot(&self, v: f64) -> Foot {
        self.curve.project(self.scales, self.time, v).foot()
    }

    fn kernel(&self, foot: &Foot) -> f64 {
        math::exp(-0.5 * foot.squared_distance / self.dispersion.powi(2))
    }

    /// The responses within [`REACH`] of the curve: one interval about `f(t)`.
    fn support(&self, searches: &mut usize) -> (f64, f64) {
        let reach = REACH * self.dispersion;
        let window = reach * self.scales.time;
        let (lo, hi) = range(
            self.curve
                .pieces
                .iter()
                .filter(|p| p.b >= self.time - window && p.a <= self.time + window)
                .flat_map(|p| [p.value.0, p.value.1]),
        );
        let centre = self.curve.at(self.time).0;
        let mut side = |mut far: f64| {
            let mut near = centre;
            for _ in 0..8 {
                *searches += 1;
                let middle = 0.5 * (near + far);
                if self.foot(middle).squared_distance < reach * reach {
                    near = middle;
                } else {
                    far = middle;
                }
            }
            far
        };
        (
            side(lo - reach * self.scales.response),
            side(hi + reach * self.scales.response),
        )
    }

    /// The response the curve's point at `u` is a stationary point of, `dv/du` along that branch,
    /// and the curve there.
    ///
    /// The slope of `q` vanishes at `v(u) = f + (S / T)^2 (u - t) / f'`, and `dv/du` has the sign of
    /// `f'` times that of the curvature of `q`: a branch is smooth where `v(u)` is monotone.
    fn along(&self, panel: usize, u: f64) -> (f64, f64, [f64; 3]) {
        let c = self.curve.taylor(panel, u);
        let ratio = (self.scales.response / self.scales.time).powi(2);
        let lead = ratio * (u - self.time) / c[1];
        let rate = c[1] + (ratio - lead * 2.0 * c[2]) / c[1];
        (c[0] + lead, rate, c)
    }

    /// The curve's point at `u` as the foot of its own response.
    fn turn(&self, u: f64) -> (f64, Foot) {
        self.turn_on(self.curve.panel_of(u), u)
    }

    fn turn_on(&self, panel: usize, u: f64) -> (f64, Foot) {
        let (v, _, _) = self.along(panel, u);
        let search = Search {
            curve: self.curve,
            scales: self.scales,
            t: self.time,
            v,
        };
        (v, search.at_time(panel, u))
    }

    /// Whether every point of the curve between two feet is the foot of a response between theirs:
    /// then the two are one branch, and otherwise the nearest point jumps on the way.
    fn joined(&self, low: &Foot, high: &Foot) -> bool {
        let moved = high.time - low.time;
        if moved.abs() <= 1e-7 * self.scales.time {
            return true;
        }
        let sign = self.curve.taylor(low.panel, low.time)[1].signum();
        // The curvature of `q`, less what it is on a line, over the square of the curve's slope.
        let rising = |x: f64| {
            let u = low.time + moved * x;
            let (_, rate, c) = self.along(self.curve.panel_of(u), u);
            if c[1] * sign > 0.0 && rate.is_finite() {
                rate * sign
            } else {
                f64::NEG_INFINITY
            }
        };
        const SAMPLES: usize = 24;
        let mut least = (0, f64::INFINITY);
        for k in 0..=SAMPLES {
            let value = rising(k as f64 / SAMPLES as f64);
            if value < least.1 {
                least = (k, value);
            }
        }
        if least.1 <= 0.0 {
            return false;
        }
        // Between two samples it can dip below zero: its least value is sought there.
        let step = 1.0 / SAMPLES as f64;
        let (mut lo, mut hi) = (
            (least.0 as f64 - 1.0).max(0.0) * step,
            ((least.0 + 1) as f64 * step).min(1.0),
        );
        for _ in 0..30 {
            let (a, b) = (lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo));
            let (at_a, at_b) = (rising(a), rising(b));
            if at_a.min(at_b) <= 0.0 {
                return false;
            }
            if at_a < at_b {
                hi = b;
            } else {
                lo = a;
            }
        }
        true
    }

    /// The edges between `low` and `high` at which the nearest point is not smooth, ascending.
    fn split(
        &self,
        low: (f64, Foot),
        high: (f64, Foot),
        edges: &mut Vec<Edge>,
        searches: &mut usize,
    ) {
        let width = high.0 - low.0;
        let one_end = low.1.at_end && high.1.at_end && low.1.time == high.1.time;
        // Where one foot is an end of the interval, the other's branch runs to it.
        let end = match (low.1.at_end, high.1.at_end) {
            (true, false) => Some(low.1),
            (false, true) => Some(high.1),
            _ => None,
        }
        .map(|foot| Edge::End {
            at: self.along(foot.panel, foot.time).0,
            foot,
        });
        let reached = end.is_none_or(|end| end.at() >= low.0 && end.at() <= high.0);
        if one_end || (reached && !(low.1.at_end && high.1.at_end) && self.joined(&low.1, &high.1))
        {
            edges.extend(end);
            return;
        }
        let narrow = (SWITCH_WIDTH * self.scales.response)
            .max(4.0 * f64::EPSILON * low.0.abs().max(high.0.abs()));
        if width <= narrow {
            let at = self
                .crossing((low.0, &low.1), (high.0, &high.1))
                .unwrap_or(0.5 * (low.0 + high.0));
            edges.push(Edge::Switch {
                at,
                from: self.follow(&low.1, at).unwrap_or(low.1),
                to: self.follow(&high.1, at).unwrap_or(high.1),
            });
            return;
        }
        // Follow the two branches to where they are equally near, then ask the search on either
        // side: where the guess is right, what is left between is one switch and no more.
        let guess = self
            .followed(low, high)
            .filter(|at| at - 0.25 * narrow > low.0 && at + 0.25 * narrow < high.0);
        let cuts = match guess {
            Some(at) => vec![at - 0.25 * narrow, at + 0.25 * narrow],
            None => vec![0.5 * (low.0 + high.0)],
        };
        let mut below = low;
        for at in cuts {
            let here = (at, self.foot(at));
            *searches += 1;
            self.split(below, here, edges, searches);
            below = here;
        }
        self.split(below, high, edges, searches);
    }

    /// Where the squared distances of two feet, each moving at its own rate, are equal.
    fn crossing(&self, low: (f64, &Foot), high: (f64, &Foot)) -> Option<f64> {
        // Along a branch `dq/dv = 2 (v - f) / S^2`: `q` is stationary in the foot's time.
        let rate =
            |(v, foot): (f64, &Foot)| 2.0 * (v - foot.ordinate) / self.scales.response.powi(2);
        let closing = rate(low) - rate(high);
        let apart = high.1.squared_distance - low.1.squared_distance - rate(high) * high.0
            + rate(low) * low.0;
        let at = apart / closing;
        (at >= low.0 && at <= high.0).then_some(at)
    }

    /// The response at which the branches of two feet are equally near, by following each with a
    /// local search; `None` where either is lost on the way.
    fn followed(&self, low: (f64, Foot), high: (f64, Foot)) -> Option<f64> {
        let (mut from, mut to) = (low, high);
        for _ in 0..20 {
            let at = self
                .crossing((from.0, &from.1), (to.0, &to.1))
                .or_else(|| {
                    // Once both sit at one response the crossing may fall just beside it.
                    let closing =
                        2.0 * (to.1.ordinate - from.1.ordinate) / self.scales.response.powi(2);
                    let at = from.0 - (from.1.squared_distance - to.1.squared_distance) / closing;
                    (from.0 == to.0 && at > low.0 && at < high.0).then_some(at)
                })?;
            let done =
                from.0 == to.0 && (at - from.0).abs() <= 1e-2 * SWITCH_WIDTH * self.scales.response;
            if done {
                return Some(at);
            }
            from = (at, self.follow(&from.1, at)?);
            to = (at, self.follow(&to.1, at)?);
        }
        None
    }

    /// The foot of the response `v` on the branch of `foot`, by Newton's method from it.
    fn follow(&self, foot: &Foot, v: f64) -> Option<Foot> {
        let search = Search {
            curve: self.curve,
            scales: self.scales,
            t: self.time,
            v,
        };
        if foot.at_end {
            return Some(search.at_time(foot.panel, foot.time));
        }
        let (mut u, mut panel) = (foot.time, foot.panel);
        for _ in 0..30 {
            let (slope, curvature) = search.slope(panel, u);
            if curvature <= 0.0 {
                return None;
            }
            let step = -slope / curvature;
            u += step;
            if u <= self.curve.start || u >= self.curve.end {
                return None;
            }
            panel = self.curve.panel_of(u);
            if step.abs() <= 1e-12 * self.scales.time {
                return Some(search.at_time(panel, u));
            }
        }
        None
    }

    /// A smooth branch integrated over its foot's time: cut where the curve passes from one of its
    /// polynomials to the next. Their slopes differ there by the curve's own error, and so do the
    /// two responses the joint is the foot of; what lies between them is a panel of its own.
    fn over_foot(&self, lower: Edge, upper: Edge, out: &mut Vec<(Edge, Edge, Over)>) {
        let (from, to) = (lower.above().time, upper.below().time);
        let forward = to > from;
        let mut joints: Vec<(usize, f64)> = (0..PANELS - 1)
            .map(|p| (p, panel_ends(self.curve.start, self.curve.end, p).1))
            .filter(|(_, u)| (u - from.min(to)).min(from.max(to) - u) > 1e-9 * self.scales.time)
            .collect();
        if !forward {
            joints.reverse();
        }
        let mut below = lower;
        for (p, u) in joints {
            let (near, far) = if forward { (p, p + 1) } else { (p + 1, p) };
            let turn = |panel| {
                let (at, foot) = self.turn_on(panel, u);
                Edge::Turn { at, foot }
            };
            let (left, right) = (turn(near), turn(far));
            out.push((below, left, Over::Foot));
            out.push((left, right, Over::Joint));
            below = right;
        }
        out.push((below, upper, Over::Foot));
    }

    /// A smooth branch cut into panels, each over what it is smooth in.
    fn branch(&self, lower: Edge, upper: Edge, out: &mut Vec<(Edge, Edge, Over)>, depth: usize) {
        let (from, to) = (lower.above(), upper.below());
        let moved = to.time - from.time;
        if moved.abs() <= 1e-7 * self.scales.time || depth == DEPTH {
            out.push((lower, upper, Over::Response));
            return;
        }
        const SAMPLES: usize = 16;
        // How fast the foot runs along the curve, both in their own scales.
        let speed: [f64; SAMPLES + 1] = std::array::from_fn(|k| {
            let u = from.time + moved * k as f64 / SAMPLES as f64;
            let (_, rate, _) = self.along(self.curve.panel_of(u), u);
            self.scales.response / (self.scales.time * rate.abs())
        });
        let (least, most) = range(speed.iter().copied());
        if most <= 0.5 {
            out.push((lower, upper, Over::Response));
        } else if least >= 0.02 {
            self.over_foot(lower, upper, out);
        } else {
            // Cut where the speed first passes between the two rules' ground.
            let slow = |v: f64| v < 0.1;
            let k = (1..=SAMPLES)
                .find(|&k| slow(speed[k]) != slow(speed[0]))
                .unwrap_or(SAMPLES / 2)
                .clamp(1, SAMPLES - 1);
            let (at, foot) = self.turn(from.time + moved * k as f64 / SAMPLES as f64);
            if !(at > lower.at() && at < upper.at()) {
                self.over_foot(lower, upper, out);
                return;
            }
            let cut = Edge::Turn { at, foot };
            self.branch(lower, cut, out, depth + 1);
            self.branch(cut, upper, out, depth + 1);
        }
    }

    fn panel(&self, lower: Edge, upper: Edge, over: Over, searches: &mut usize) -> (Panel, f64) {
        let mut sum = 0.0;
        let mut nodes = Vec::with_capacity(NODES);
        match over {
            Over::Joint => nodes.push(Node {
                position: 0.5,
                weight: 1.0,
                foot: *lower.above(),
                v: 0.5 * (lower.at() + upper.at()),
                measure: upper.at() - lower.at(),
            }),
            Over::Response => {
                *searches += NODES;
                let (a, width) = (lower.at(), upper.at() - lower.at());
                for &(x, w) in legendre() {
                    let v = a + width * x;
                    let foot = self.foot(v);
                    nodes.push(Node {
                        position: x,
                        weight: w,
                        foot,
                        v,
                        measure: w * width,
                    });
                }
            }
            Over::Foot => {
                let (a, width) = (lower.above().time, upper.below().time - lower.above().time);
                for &(x, w) in legendre() {
                    let u = a + width * x;
                    let (v, foot) = self.turn(u);
                    let rate = self.along(foot.panel, u).1;
                    nodes.push(Node {
                        position: x,
                        weight: w,
                        foot,
                        v,
                        measure: w * width * rate,
                    });
                }
            }
        }
        for node in &nodes {
            sum += node.measure * self.kernel(&node.foot);
        }
        (
            Panel {
                lower,
                upper,
                over,
                nodes,
            },
            sum,
        )
    }

    /// Where a panel is halved.
    fn middle(&self, panel: &Panel, searches: &mut usize) -> Edge {
        match panel.over {
            Over::Response | Over::Joint => {
                let at = 0.5 * (panel.lower.at() + panel.upper.at());
                *searches += 1;
                Edge::Held {
                    at,
                    foot: self.foot(at),
                }
            }
            Over::Foot => {
                let u = 0.5 * (panel.lower.above().time + panel.upper.below().time);
                let (at, foot) = self.turn(u);
                Edge::Turn { at, foot }
            }
        }
    }

    /// The panels the normalizer is integrated over, refined until halving a panel moves it by
    /// less than [`QUADRATURE_TOLERANCE`] of the whole.
    pub fn panels(&self) -> Result<LawPanels> {
        let mut searches = 1;
        let (lo, hi) = self.support(&mut searches);
        let centre = self.curve.at(self.time).0;
        let held = |at: f64| Edge::Held {
            at,
            foot: self.foot(at),
        };
        let mut edges = vec![held(lo)];
        // Cut at the curve and at its law's own width before anything is asked of a branch.
        let sd = self.dispersion * self.scales.response;
        let mut cuts: Vec<f64> = [-3.0, 0.0, 3.0].iter().map(|k| centre + k * sd).collect();
        cuts.push(hi);
        let mut low = (lo, *edges[0].above());
        for cut in cuts {
            if cut <= low.0 || cut > hi {
                continue;
            }
            let edge = held(cut);
            searches += 1;
            let high = (cut, *edge.below());
            self.split(low, high, &mut edges, &mut searches);
            edges.push(edge);
            low = high;
        }
        // A cut that falls on an edge that moves is that edge: held where it is, it would leave behind
        // what the edge sweeps. A record at an end of the interval always has one.
        let near = 1e-9 * self.scales.response;
        let last = edges.len() - 1;
        let moves = |edge: &Edge| matches!(edge, Edge::Switch { .. } | Edge::End { .. });
        let kept: Vec<Edge> = (0..edges.len())
            .filter(|&k| {
                let beside =
                    |j: usize| moves(&edges[j]) && (edges[j].at() - edges[k].at()).abs() <= near;
                moves(&edges[k]) || k == 0 || k == last || !(beside(k - 1) || beside(k + 1))
            })
            .map(|k| edges[k])
            .collect();
        let edges = kept;
        let mut branches = Vec::new();
        for pair in edges.windows(2).filter(|pair| pair[1].at() > pair[0].at()) {
            self.branch(pair[0], pair[1], &mut branches, 0);
        }
        let mut pending: Vec<(Panel, f64, usize)> = branches
            .into_iter()
            .map(|(lower, upper, over)| {
                let (panel, value) = self.panel(lower, upper, over, &mut searches);
                (panel, value, 0)
            })
            .collect();
        let whole: f64 = pending.iter().map(|(_, value, _)| value).sum();
        pending.reverse();
        let (mut panels, mut normalizer, mut error) = (Vec::new(), 0.0, 0.0);
        while let Some((panel, value, depth)) = pending.pop() {
            if panel.over == Over::Joint {
                panels.push(panel);
                normalizer += value;
                continue;
            }
            let middle = self.middle(&panel, &mut searches);
            let (left, left_value) = self.panel(panel.lower, middle, panel.over, &mut searches);
            let (right, right_value) = self.panel(middle, panel.upper, panel.over, &mut searches);
            let moved = (left_value + right_value - value).abs();
            if moved <= QUADRATURE_TOLERANCE * whole {
                panels.push(panel);
                normalizer += value;
                error += moved;
            } else if depth == DEPTH {
                return Err(MantraError::Numerical(format!(
                    "the distance law at time {} was not normalized to {QUADRATURE_TOLERANCE:e}: \
a panel at response {} still moves by {:.1e} of it after {DEPTH} halvings",
                    self.time,
                    middle.at(),
                    moved / whole
                )));
            } else {
                pending.push((right, right_value, depth + 1));
                pending.push((left, left_value, depth + 1));
            }
        }
        Ok(LawPanels {
            panels,
            normalizer,
            quadrature_error: error / whole,
            searches,
        })
    }

    /// The integral of `g(v)` times the kernel up to `upper` (over everything for `None`), over
    /// the normalizer.
    pub fn expectation(
        &self,
        panels: &LawPanels,
        upper: Option<f64>,
        g: impl Fn(f64) -> f64,
    ) -> f64 {
        let sum = |panel: &Panel| -> f64 {
            let term = |n: &Node| n.measure * g(n.v) * self.kernel(&n.foot);
            panel.nodes.iter().map(term).sum()
        };
        let mut total = 0.0;
        for panel in &panels.panels {
            match upper {
                Some(at) if at <= panel.lower.at() => break,
                Some(at) if at < panel.upper.at() => {
                    let foot = self.foot(at);
                    let cut = Edge::Held { at, foot };
                    total += sum(&self.panel(panel.lower, cut, panel.over, &mut 0).0);
                    break;
                }
                _ => total += sum(panel),
            }
        }
        total / panels.normalizer
    }

    /// `-ln` of the density at `y`: the energy and the normalizer.
    pub fn nll(&self, panels: &LawPanels, y: f64) -> f64 {
        0.5 * self.foot(y).squared_distance / self.dispersion.powi(2) + math::ln(panels.normalizer)
    }

    /// The conditional mean and variance of the response.
    pub fn moments(&self, panels: &LawPanels) -> (f64, f64) {
        let mean = self.expectation(panels, None, |v| v);
        let variance = self.expectation(panels, None, |v| (v - mean) * (v - mean));
        (mean, variance)
    }

    /// The probability of a response at or below `y`.
    pub fn cdf(&self, panels: &LawPanels, y: f64) -> f64 {
        self.expectation(panels, Some(y), |_| 1.0).clamp(0.0, 1.0)
    }

    /// The response whose cumulative probability is `p`.
    pub fn quantile(&self, panels: &LawPanels, p: f64) -> Result<f64> {
        if !(p > 0.0 && p < 1.0) {
            return Err(MantraError::Validation(format!(
                "a quantile's probability lies strictly between 0 and 1, got {p}"
            )));
        }
        let (mut lo, mut hi) = (
            panels.panels[0].lower.at(),
            panels.panels[panels.panels.len() - 1].upper.at(),
        );
        let mut v = self.curve.at(self.time).0;
        for _ in 0..200 {
            let excess = self.cdf(panels, v) - p;
            if excess > 0.0 {
                hi = v;
            } else {
                lo = v;
            }
            let newton = v - excess * panels.normalizer / self.kernel(&self.foot(v));
            let next = if newton > lo && newton < hi {
                newton
            } else {
                0.5 * (lo + hi)
            };
            let done = (next - v).abs() <= 1e-13 * v.abs().max(self.scales.response);
            v = next;
            if done {
                break;
            }
        }
        Ok(v)
    }
}

/// The curve on a derivative carrier: its knots' values, and the same curve on values.
pub(crate) struct CarriedCurve<'a, D> {
    pub curve: &'a Curve,
    pub knots: &'a [D],
    pub dimension: usize,
}

impl<D: DualNumber> CarriedCurve<'_, D> {
    /// The curve's Taylor coefficients about `foot`.
    fn taylor<const M: usize>(&self, foot: &Foot) -> [D; M] {
        let (a, b) = panel_ends(self.curve.start, self.curve.end, foot.panel);
        let half = 0.5 * (b - a);
        let weights = taylor_weights::<M>((foot.time - 0.5 * (a + b)) / half, half);
        let nodes = &self.knots[foot.panel * DEGREE..=(foot.panel + 1) * DEGREE];
        std::array::from_fn(|m| {
            let mut sum = nodes[0].scale(weights[m][0]);
            for (node, w) in nodes.iter().zip(weights[m]).skip(1) {
                sum = sum.add_owned(&node.scale(w));
            }
            sum
        })
    }

    /// Whether the curve carries any derivative.
    fn moves(&self) -> bool {
        self.knots.iter().any(DualNumber::has_derivatives)
    }

    /// The `m`-th derivative over `m!` of the polynomial `c` about a foot, `step` away from it.
    fn expanded(c: &[D], m: usize, step: &D) -> D {
        let choose = |k: usize| (0..m).fold(1.0, |b, i| b * (k - i) as f64 / (i + 1) as f64);
        let last = c.len() - 1;
        let mut value = c[last].scale(choose(last));
        for k in (m..last).rev() {
            value = value.multiply_owned(step).add_owned(&c[k].scale(choose(k)));
        }
        value
    }

    /// The time of the foot of the response `v` on the branch of `foot`. Each chord step is exact
    /// to one more order, and the last is past every order a carrier holds.
    fn foot_time(&self, scales: GeometricScales, t: f64, v: &D, foot: &Foot) -> D {
        let here = D::constant(foot.time, self.dimension);
        let Some(curvature) = foot
            .curvature
            .filter(|_| v.has_derivatives() || self.moves())
        else {
            return here;
        };
        let c = self.taylor::<TAYLOR_ALONG>(foot);
        let ratio = (scales.time / scales.response).powi(2);
        let mut step = D::constant(0.0, self.dimension);
        for _ in 0..5 {
            let residual = Self::expanded(&c, 0, &step)
                .subtract_owned(v)
                .multiply_owned(&Self::expanded(&c, 1, &step))
                .scale_owned(ratio)
                .add_owned(&step)
                .add_owned(&D::constant(foot.time - t, self.dimension));
            step = step.subtract_owned(&residual.scale_owned(1.0 / curvature));
        }
        here.add_owned(&step)
    }

    /// The kernel times `dv/du` at the curve's point `u`, about `foot`.
    fn along(&self, scales: GeometricScales, t: f64, u: &D, foot: &Foot, half_precision: &D) -> D {
        let c = self.taylor::<TAYLOR_ALONG>(foot);
        let step = u.subtract(&D::constant(foot.time, self.dimension));
        let slope = Self::expanded(&c, 1, &step);
        let bend = Self::expanded(&c, 2, &step).scale_owned(2.0);
        let ratio = (scales.response / scales.time).powi(2);
        let off = u.subtract(&D::constant(t, self.dimension));
        let one = D::constant(1.0, self.dimension);
        let inverse = one.divide(&slope);
        // `v - f`, and `dv/du = f' + ((S / T)^2 - (v - f) f'') / f'`.
        let lead = off.multiply(&inverse).scale_owned(ratio);
        let rate = D::constant(ratio, self.dimension)
            .subtract_owned(&lead.multiply(&bend))
            .multiply_owned(&inverse)
            .add_owned(&slope);
        lead.multiply(&lead)
            .scale_owned(1.0 / scales.response.powi(2))
            .add_owned(&off.multiply(&off).scale_owned(1.0 / scales.time.powi(2)))
            .multiply_owned(half_precision)
            .exp_owned()
            .multiply_owned(&rate)
    }

    /// `q` at the response `v`, following `foot` as the curve and the response move.
    ///
    /// The displacement of the foot is found by two chord steps, which are exact to second order;
    /// `q` is stationary there, so its own error is of the sixth and no carrier holds it.
    fn squared_distance(&self, scales: GeometricScales, t: f64, v: &D, foot: &Foot) -> D {
        let c = self.taylor::<TAYLOR>(foot);
        let (time2, response2) = (scales.time.powi(2), scales.response.powi(2));
        let constant = |value: f64| D::constant(value, self.dimension);
        let Some(curvature) = foot.curvature else {
            let miss = v.subtract(&c[0]);
            return miss
                .multiply(&miss)
                .scale(1.0 / response2)
                .add_owned(&constant((t - foot.time).powi(2) / time2));
        };
        let ordinate = |step: &D| {
            let mut value = c[TAYLOR - 1].clone();
            for coefficient in c[..TAYLOR - 1].iter().rev() {
                value = value.multiply_owned(step).add_owned(coefficient);
            }
            value
        };
        let slope = |step: &D| {
            let mut value = c[TAYLOR - 1].scale((TAYLOR - 1) as f64);
            for m in (1..TAYLOR - 1).rev() {
                value = value.multiply_owned(step).add_owned(&c[m].scale(m as f64));
            }
            value
        };
        let along = |step: &D| step.add(&constant(foot.time - t));
        // `T^2 / 2` times the slope of `q`, over `T^2 / 2` times its curvature.
        let ratio = time2 / response2;
        let mut step = c[0]
            .subtract(v)
            .multiply_owned(&c[1])
            .scale_owned(ratio)
            .add_owned(&constant(foot.time - t))
            .scale_owned(-1.0 / curvature);
        let residual = ordinate(&step)
            .subtract_owned(v)
            .multiply_owned(&slope(&step))
            .scale_owned(ratio)
            .add_owned(&along(&step));
        step = step.subtract_owned(&residual.scale_owned(1.0 / curvature));
        let across = v.subtract(&ordinate(&step));
        let along = along(&step);
        across
            .multiply(&across)
            .scale_owned(1.0 / response2)
            .add_owned(&along.multiply(&along).scale_owned(1.0 / time2))
    }

    /// An edge on the carrier: where two branches are at one distance, or where the slope of `q`
    /// at an end of the interval vanishes.
    fn edge(&self, scales: GeometricScales, t: f64, edge: &Edge) -> Result<D> {
        match edge {
            Edge::Held { at, .. } => Ok(D::constant(*at, self.dimension)),
            Edge::Turn { foot, .. } | Edge::End { foot, .. } => {
                let c = self.taylor::<2>(foot);
                let lead = (scales.response / scales.time).powi(2) * (foot.time - t);
                Ok(D::constant(lead, self.dimension)
                    .divide(&c[1])
                    .add_owned(&c[0]))
            }
            Edge::Switch { at, from, to } => {
                let mut v = D::constant(*at, self.dimension);
                if !self.moves() {
                    return Ok(v);
                }
                let rate = 2.0 * (to.ordinate - from.ordinate) / scales.response.powi(2);
                // About a symmetric bend the two stay equally near over a range of responses.
                if (to.ordinate - from.ordinate).abs() <= 1e-12 * scales.response {
                    return Err(MantraError::Numerical(format!(
                        "two nearest points of the curve at response {at} and time {t} have one \
ordinate, and the boundary between them has no derivative"
                    )));
                }
                for _ in 0..2 {
                    let difference = self
                        .squared_distance(scales, t, &v, from)
                        .subtract_owned(&self.squared_distance(scales, t, &v, to));
                    v = v.subtract_owned(&difference.scale_owned(1.0 / rate));
                }
                Ok(v)
            }
        }
    }

    /// `log Z` over the panels found on values.
    pub(crate) fn log_normalizer(&self, law: &Law<'_>, panels: &LawPanels, s: &D) -> Result<D> {
        let half_precision = D::constant(-0.5, self.dimension).divide(&s.multiply(s));
        let mut total = D::constant(0.0, self.dimension);
        let mut lower: Option<D> = None;
        for panel in &panels.panels {
            let a = match lower.take() {
                Some(edge) => edge,
                None => self.edge(law.scales, law.time, &panel.lower)?,
            };
            let b = self.edge(law.scales, law.time, &panel.upper)?;
            let mut sum = D::constant(0.0, self.dimension);
            let width = match panel.over {
                Over::Response | Over::Joint => {
                    let width = b.subtract(&a);
                    for node in &panel.nodes {
                        let v = width.scale(node.position).add_owned(&a);
                        let kernel = self
                            .squared_distance(law.scales, law.time, &v, &node.foot)
                            .multiply_owned(&half_precision)
                            .exp_owned();
                        sum = sum.add_owned(&kernel.scale_owned(node.weight));
                    }
                    width
                }
                Over::Foot => {
                    let end = |v: &D, edge: &Edge, foot: &Foot| match edge {
                        Edge::Turn { .. } | Edge::End { .. } => {
                            D::constant(foot.time, self.dimension)
                        }
                        Edge::Held { .. } | Edge::Switch { .. } => {
                            self.foot_time(law.scales, law.time, v, foot)
                        }
                    };
                    let from = end(&a, &panel.lower, panel.lower.above());
                    let width = end(&b, &panel.upper, panel.upper.below()).subtract_owned(&from);
                    for node in &panel.nodes {
                        let u = width.scale(node.position).add_owned(&from);
                        let kernel =
                            self.along(law.scales, law.time, &u, &node.foot, &half_precision);
                        sum = sum.add_owned(&kernel.scale_owned(node.weight));
                    }
                    width
                }
            };
            total = total.add_owned(&sum.multiply_owned(&width));
            lower = Some(b);
        }
        total.log_owned()
    }

    /// `-ln p(y | t)`: half the squared distance over `s^2`, and `log Z`.
    pub(crate) fn record_nll(&self, law: &Law<'_>, y: f64, s: &D) -> Result<D> {
        let projection = self.curve.project(law.scales, law.time, y);
        projection.require_distance(law.time, y)?;
        let foot = projection.foot();
        if s.has_derivatives() {
            if projection.is_tie() {
                return Err(MantraError::Numerical(format!(
                    "the observation {y} at time {} is equally near the curve at times {} and {}: \
its density has a value there and no derivative",
                    law.time, foot.time, projection.feet[1].time
                )));
            }
            if foot.curvature.is_some_and(|c| c < DEGENERATE) {
                return Err(degenerate(law.time));
            }
        }
        let half_precision = D::constant(0.5, self.dimension).divide(&s.multiply(s));
        let energy = self
            .squared_distance(law.scales, law.time, &D::constant(y, self.dimension), &foot)
            .multiply_owned(&half_precision);
        let panels = law.panels()?;
        Ok(energy.add_owned(&self.log_normalizer(law, &panels, s)?))
    }
}

fn degenerate(time: f64) -> MantraError {
    MantraError::Numerical(format!(
        "a nearest point of the curve at time {time} is degenerate (the distance has no curvature \
there): the density has a value and no derivative"
    ))
}

/// Refuses a curve its polynomial does not hold to [`CURVE_TOLERANCE`] of the law's width.
pub fn refuse_unresolved(curve: &Curve, scales: GeometricScales, s: f64) -> Result<()> {
    // The law squares distances of its own width, and their products.
    let width = (REACH * s * scales.response.max(1.0)).powi(4);
    if !(s > 0.0 && width.is_finite()) {
        return Err(MantraError::Numerical(format!(
            "the distance law's dispersion {s:e} is outside what it can be computed for"
        )));
    }
    let limit = CURVE_TOLERANCE * s * scales.response;
    // Values near the largest a double holds overflow in the coefficients.
    if curve.interpolation_error().is_nan() || curve.interpolation_error() > limit {
        return Err(MantraError::Numerical(format!(
            "the predicted curve on [{}, {}] is not resolved by its {KNOTS} knots: they leave out \
about {:.1e}, against {limit:.1e} allowed ({CURVE_TOLERANCE:e} of the law's width); declare a \
shorter interval",
            curve.start,
            curve.end,
            curve.interpolation_error()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
