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

mod records;

pub use records::{is_knot, with_curve_knots, with_knots_on, KnotInterval};
pub(crate) use records::{visit, visit_nll, Sampler};

use std::sync::OnceLock;

use mantra_model::DualNumber;
use mantra_types::{math, MantraError, Result};

/// Panels of the curve, halving toward the interval's start, where a response to a dose bends.
const PANELS: usize = 8;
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

/// `[m][k]`: the `m`-th derivative of the Chebyshev polynomial `T_k` at `x`, over `m!`.
fn chebyshev_taylor(x: f64) -> [[f64; DEGREE + 1]; TAYLOR] {
    // `T_k = 2 x T_{k-1} - T_{k-2}`, differentiated `m` times and divided by `m!`:
    // `t_{k,m} = 2 x t_{k-1,m} + 2 t_{k-1,m-1} - t_{k-2,m}`.
    let mut t = [[0.0; DEGREE + 1]; TAYLOR];
    t[0][0] = 1.0;
    t[0][1] = x;
    t[1][1] = 1.0;
    for k in 2..=DEGREE {
        for m in 0..TAYLOR {
            let lower = if m == 0 { 0.0 } else { t[m - 1][k - 1] };
            t[m][k] = 2.0 * x * t[m][k - 1] + 2.0 * lower - t[m][k - 2];
        }
    }
    t
}

/// `[m][j]`: what the value at point `j` of a panel of half-width `half` adds to the `m`-th Taylor
/// coefficient of the curve about the local position `x`.
fn taylor_weights(x: f64, half: f64) -> [[f64; DEGREE + 1]; TAYLOR] {
    let matrix = coefficient_matrix();
    let t = chebyshev_taylor(x);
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
            for (i, value) in coefficients.into_iter().enumerate() {
                matrix[i][k] = value;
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
}

/// A curve at its values, ready to be searched.
#[derive(Debug, Clone)]
pub struct Curve {
    start: f64,
    end: f64,
    values: Vec<f64>,
    pieces: Vec<Piece>,
    interpolation_error: f64,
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
        let mut pieces = Vec::with_capacity(4 * PANELS);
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
            values,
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

    fn taylor(&self, panel: usize, u: f64) -> [f64; TAYLOR] {
        let (a, b) = panel_ends(self.start, self.end, panel);
        let half = 0.5 * (b - a);
        let weights = taylor_weights((u - 0.5 * (a + b)) / half, half);
        let nodes = &self.values[panel * DEGREE..=(panel + 1) * DEGREE];
        std::array::from_fn(|m| weights[m].iter().zip(nodes).map(|(w, v)| w * v).sum())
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
        taylor_weights((u - 0.5 * (a + b)) / half, half)[0]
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
        let mut best = search.at_time(self.panel_of(t), t).squared_distance;
        let mut gap = 0.0f64;
        let mut order: Vec<(f64, usize)> = self
            .pieces
            .iter()
            .enumerate()
            .map(|(index, piece)| (search.lower_bound(piece), index))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (bound, index) in order {
            if bound > best + TIE_TOLERANCE * (1.0 + best) {
                break;
            }
            search.descend(
                &self.pieces[index],
                bound,
                &mut best,
                &mut found,
                &mut gap,
                0,
            );
        }
        let limit = best + TIE_TOLERANCE * (1.0 + best);
        found.retain(|foot| foot.squared_distance <= limit);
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
        if self.slope(piece.panel, lo).0 >= 0.0 {
            return self.at_time(piece.panel, lo);
        }
        if self.slope(piece.panel, hi).0 <= 0.0 {
            return self.at_time(piece.panel, hi);
        }
        let mut u = self.t.clamp(lo, hi);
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
            let done = (next - u).abs() <= 2.0 * f64::EPSILON * u.abs().max(self.scales.time);
            u = next;
            if done {
                break;
            }
        }
        self.at_time(piece.panel, u)
    }
}

/// Which nearest point a panel of the quadrature follows.
#[derive(Debug, Clone, Copy)]
enum Edge {
    /// A response that does not move.
    Held(f64),
    /// Where the nearest point jumps from one foot to another: both are at one distance.
    Switch { at: f64, from: Foot, to: Foot },
    /// Where the nearest point reaches the end of the interval `foot` is.
    End { at: f64, foot: Foot },
}

impl Edge {
    fn at(&self) -> f64 {
        match self {
            Self::Held(at) | Self::Switch { at, .. } | Self::End { at, .. } => *at,
        }
    }
}

/// One panel: between two edges, at its Gauss-Legendre points the feet found on values.
#[derive(Debug, Clone)]
struct Panel {
    lower: Edge,
    upper: Edge,
    /// `(position in [0, 1], weight, foot)`.
    nodes: Vec<(f64, f64, Foot)>,
}

/// The quadrature of one record's law at the values it was built at.
#[derive(Debug, Clone)]
pub struct LawPanels {
    panels: Vec<Panel>,
    /// `Z` on values, and what the last refinement moved it by.
    pub normalizer: f64,
    pub quadrature_error: f64,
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
    fn support(&self) -> (f64, f64) {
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
        let side = |mut far: f64| {
            let mut near = centre;
            for _ in 0..8 {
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

    /// Whether two nearest points are one branch: the foot moved no further than its own rate
    /// allows over the responses between them.
    fn joined(&self, low: (f64, &Foot), high: (f64, &Foot)) -> bool {
        if low.1.at_end && high.1.at_end {
            return low.1.time == high.1.time;
        }
        let moved = (high.1.time - low.1.time).abs();
        let rate = |foot: &Foot| {
            // `du/dv = f'(u) / (S^2 h)`, `h` half the curvature of `q`.
            foot.curvature.map_or(0.0, |curvature| {
                let slope = self.curve.taylor(foot.panel, foot.time)[1];
                (slope / curvature.max(DEGENERATE)).abs()
                    * (self.scales.time / self.scales.response).powi(2)
            })
        };
        moved <= 2.0 * rate(low.1).max(rate(high.1)) * (high.0 - low.0) + 1e-6 * self.scales.time
    }

    /// The edges between `low` and `high` at which the nearest point is not smooth, ascending.
    fn split(&self, low: (f64, Foot), high: (f64, Foot), edges: &mut Vec<Edge>) {
        let width = high.0 - low.0;
        if self.joined((low.0, &low.1), (high.0, &high.1)) {
            if low.1.at_end != high.1.at_end {
                let foot = if low.1.at_end { low.1 } else { high.1 };
                let (value, slope) = {
                    let c = self.curve.taylor(foot.panel, foot.time);
                    (c[0], c[1])
                };
                let at = value
                    + (self.scales.response / self.scales.time).powi(2) * (foot.time - self.time)
                        / slope;
                if at > low.0 && at < high.0 {
                    edges.push(Edge::End { at, foot });
                }
            }
            return;
        }
        if width <= 4.0 * f64::EPSILON * low.0.abs().max(high.0.abs()).max(self.scales.response) {
            edges.push(Edge::Switch {
                at: 0.5 * (low.0 + high.0),
                from: low.1,
                to: high.1,
            });
            return;
        }
        let at = 0.5 * (low.0 + high.0);
        let middle = (at, self.foot(at));
        self.split(low, middle, edges);
        self.split(middle, high, edges);
    }

    fn panel(&self, lower: Edge, upper: Edge) -> (Panel, f64) {
        let (a, b) = (lower.at(), upper.at());
        let mut sum = 0.0;
        let nodes = legendre()
            .iter()
            .map(|&(x, w)| {
                let foot = self.foot(a + (b - a) * x);
                sum += w * self.kernel(&foot);
                (x, w, foot)
            })
            .collect();
        (
            Panel {
                lower,
                upper,
                nodes,
            },
            sum * (b - a),
        )
    }

    /// The panels the normalizer is integrated over, refined until halving a panel moves it by
    /// less than [`QUADRATURE_TOLERANCE`] of the whole.
    pub fn panels(&self) -> Result<LawPanels> {
        let (lo, hi) = self.support();
        let centre = self.curve.at(self.time).0;
        let mut edges = vec![Edge::Held(lo)];
        let mut low = (lo, self.foot(lo));
        // Cut at the curve and at its law's own width before anything is asked of a branch.
        let sd = self.dispersion * self.scales.response;
        let mut cuts: Vec<f64> = [-3.0, 0.0, 3.0].iter().map(|k| centre + k * sd).collect();
        cuts.push(hi);
        for cut in cuts {
            if cut <= low.0 || cut > hi {
                continue;
            }
            let high = (cut, self.foot(cut));
            self.split(low, high, &mut edges);
            edges.push(Edge::Held(cut));
            low = high;
        }
        let mut pending: Vec<(Panel, f64, usize)> = edges
            .windows(2)
            .filter(|pair| pair[1].at() > pair[0].at())
            .map(|pair| {
                let (panel, value) = self.panel(pair[0], pair[1]);
                (panel, value, 0)
            })
            .collect();
        let whole: f64 = pending.iter().map(|(_, value, _)| value).sum();
        pending.reverse();
        let (mut panels, mut normalizer, mut error) = (Vec::new(), 0.0, 0.0);
        while let Some((panel, value, depth)) = pending.pop() {
            let middle = Edge::Held(0.5 * (panel.lower.at() + panel.upper.at()));
            let (left, left_value) = self.panel(panel.lower, middle);
            let (right, right_value) = self.panel(middle, panel.upper);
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
        let mut total = 0.0;
        for panel in &panels.panels {
            let (a, b) = (panel.lower.at(), panel.upper.at());
            let cut = upper.map_or(b, |upper| upper.min(b));
            if cut <= a {
                break;
            }
            let mut sum = 0.0;
            for &(x, w, foot) in &panel.nodes {
                let v = a + (cut - a) * x;
                let foot = if cut < b { self.foot(v) } else { foot };
                sum += w * g(v) * self.kernel(&foot);
            }
            total += sum * (cut - a);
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
    fn taylor(&self, foot: &Foot) -> [D; TAYLOR] {
        let (a, b) = panel_ends(self.curve.start, self.curve.end, foot.panel);
        let half = 0.5 * (b - a);
        let weights = taylor_weights((foot.time - 0.5 * (a + b)) / half, half);
        let nodes = &self.knots[foot.panel * DEGREE..=(foot.panel + 1) * DEGREE];
        std::array::from_fn(|m| {
            let mut sum = nodes[0].scale(weights[m][0]);
            for (node, w) in nodes.iter().zip(weights[m]).skip(1) {
                sum = sum.add_owned(&node.scale(w));
            }
            sum
        })
    }

    /// `q` at the response `v`, following `foot` as the curve and the response move.
    ///
    /// The displacement of the foot is found by two chord steps, which are exact to second order;
    /// `q` is stationary there, so its own error is of the sixth and no carrier holds it.
    fn squared_distance(&self, scales: GeometricScales, t: f64, v: &D, foot: &Foot) -> D {
        let c = self.taylor(foot);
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
            Edge::Held(at) => Ok(D::constant(*at, self.dimension)),
            Edge::End { foot, .. } => {
                let c = self.taylor(foot);
                let lead = (scales.response / scales.time).powi(2) * (foot.time - t);
                Ok(D::constant(lead, self.dimension)
                    .divide(&c[1])
                    .add_owned(&c[0]))
            }
            Edge::Switch { at, from, to } => {
                let response2 = scales.response.powi(2);
                let rate = 2.0 * (to.ordinate - from.ordinate) / response2;
                if rate == 0.0 {
                    return Err(MantraError::Numerical(format!(
                        "two nearest points of the curve at response {at} and time {t} have one \
ordinate, and the boundary between them has no derivative"
                    )));
                }
                let mut v = D::constant(*at, self.dimension);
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
            let width = b.subtract(&a);
            let mut sum = D::constant(0.0, self.dimension);
            for (x, w, foot) in &panel.nodes {
                if foot.curvature.is_some_and(|c| c < DEGENERATE) {
                    // A cusp of the nearest point: its weight decides whether it matters.
                    if law.kernel(foot) > QUADRATURE_TOLERANCE {
                        return Err(degenerate(law.time));
                    }
                    continue;
                }
                let v = width.scale(*x).add_owned(&a);
                let kernel = self
                    .squared_distance(law.scales, law.time, &v, foot)
                    .multiply_owned(&half_precision)
                    .exp_owned();
                sum = sum.add_owned(&kernel.scale_owned(*w));
            }
            total = total.add_owned(&sum.multiply_owned(&width));
            lower = Some(b);
        }
        total.log_owned()
    }

    /// `-ln p(y | t)`: half the squared distance over `s^2`, and `log Z`.
    pub(crate) fn record_nll(&self, law: &Law<'_>, y: f64, s: &D) -> Result<D> {
        let projection = self.curve.project(law.scales, law.time, y);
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
    let limit = CURVE_TOLERANCE * s * scales.response;
    if curve.interpolation_error() > limit {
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
