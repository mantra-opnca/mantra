//! Independent references for the derived-event algebra of issue #255: where a condition on a
//! function holds, its crossings, burden integrals and trailing averages, and the visit-based
//! event time of a sampled schedule.
//!
//! Shares no algorithm with `mantra_engine::derived_metrics`: level sets come from a dense uniform
//! scan refined by plain bisection (the engine refines a 33-node grid with golden-section extrema
//! and Illinois regula falsi), and integrals from composite five-point Gauss–Legendre on a fixed
//! panel count (the engine uses adaptive Simpson). Pieces are given explicitly, so a function with
//! jumps is a list of continuous pieces on adjacent intervals.

/// A continuous piece of a function on `[start, end]`.
pub struct Piece<'a> {
    pub start: f64,
    pub end: f64,
    pub f: &'a dyn Fn(f64) -> f64,
}

/// `y > c`, `y >= c`, `y < c` or `y <= c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Comparison {
    Gt,
    Ge,
    Lt,
    Le,
}

impl Comparison {
    fn holds(self, y: f64, c: f64) -> bool {
        match self {
            Self::Gt => y > c,
            Self::Ge => y >= c,
            Self::Lt => y < c,
            Self::Le => y <= c,
        }
    }
}

fn bisect(f: &dyn Fn(f64) -> f64, comparison: Comparison, c: f64, mut lo: f64, mut hi: f64) -> f64 {
    // `lo` and `hi` disagree on the condition; return the boundary between them.
    let at_lo = comparison.holds(f(lo), c);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if comparison.holds(f(mid), c) == at_lo {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The intervals on which `comparison` holds, merged across pieces, from a dense scan with
/// `samples` points per piece. Intervals shorter than `1e-9` of the span are dropped (contact).
pub fn level_set(
    pieces: &[Piece<'_>],
    comparison: Comparison,
    c: f64,
    samples: usize,
) -> Vec<(f64, f64)> {
    let mut raw: Vec<(f64, f64)> = Vec::new();
    for piece in pieces {
        let h = (piece.end - piece.start) / samples as f64;
        let mut open: Option<f64> = None;
        let mut previous = (piece.start, comparison.holds((piece.f)(piece.start), c));
        if previous.1 {
            open = Some(piece.start);
        }
        for k in 1..=samples {
            let t = if k == samples {
                piece.end
            } else {
                piece.start + k as f64 * h
            };
            let state = comparison.holds((piece.f)(t), c);
            if state != previous.1 {
                let boundary = bisect(piece.f, comparison, c, previous.0, t);
                if state {
                    open = Some(boundary);
                } else if let Some(start) = open.take() {
                    raw.push((start, boundary));
                }
            }
            previous = (t, state);
        }
        if let Some(start) = open {
            raw.push((start, piece.end));
        }
    }
    let span = pieces.last().map_or(0.0, |p| p.end) - pieces.first().map_or(0.0, |p| p.start);
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for interval in raw {
        match merged.last_mut() {
            Some(last) if interval.0 <= last.1 + 1e-12 * span.max(1.0) => {
                last.1 = last.1.max(interval.1)
            }
            _ => merged.push(interval),
        }
    }
    merged
        .into_iter()
        .filter(|(a, b)| b - a > 1e-9 * span.max(1.0))
        .collect()
}

/// Every crossing of `c` (a transition between `y < c` and `y > c`, a jump between pieces
/// included), with `true` for a rising one.
pub fn crossings(pieces: &[Piece<'_>], c: f64, samples: usize) -> Vec<(f64, bool)> {
    let above = level_set(pieces, Comparison::Gt, c, samples);
    let below = level_set(pieces, Comparison::Lt, c, samples);
    let mut out = Vec::new();
    for (start, _) in &above {
        if below.iter().any(|(_, end)| (end - start).abs() < 1e-7) {
            out.push((*start, true));
        }
    }
    for (start, _) in &below {
        if above.iter().any(|(_, end)| (end - start).abs() < 1e-7) {
            out.push((*start, false));
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

const GL_NODES: [f64; 5] = [
    -0.906_179_845_938_664,
    -0.538_469_310_105_683,
    0.0,
    0.538_469_310_105_683,
    0.906_179_845_938_664,
];
const GL_WEIGHTS: [f64; 5] = [
    0.236_926_885_056_189,
    0.478_628_670_499_366,
    0.568_888_888_888_889,
    0.478_628_670_499_366,
    0.236_926_885_056_189,
];

/// `integral_a^b f` by composite five-point Gauss–Legendre on `panels` equal panels.
pub fn gauss_legendre(f: &dyn Fn(f64) -> f64, a: f64, b: f64, panels: usize) -> f64 {
    if b <= a {
        return 0.0;
    }
    let h = (b - a) / panels as f64;
    let mut total = 0.0;
    for k in 0..panels {
        let (lo, hi) = (a + k as f64 * h, a + (k + 1) as f64 * h);
        let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
        for (x, w) in GL_NODES.iter().zip(GL_WEIGHTS) {
            total += w * half * f(mid + half * x);
        }
    }
    total
}

/// `integral max(sign (f - c), 0)` over the pieces, split at every crossing.
pub fn burden(pieces: &[Piece<'_>], c: f64, sign: f64, panels: usize) -> f64 {
    let comparison = if sign > 0.0 {
        Comparison::Gt
    } else {
        Comparison::Lt
    };
    let mut total = 0.0;
    for piece in pieces {
        let inside = level_set(
            &[Piece {
                start: piece.start,
                end: piece.end,
                f: piece.f,
            }],
            comparison,
            c,
            4000,
        );
        for (a, b) in inside {
            total += gauss_legendre(&|t| sign * ((piece.f)(t) - c), a, b, panels);
        }
    }
    total
}

/// `integral_{a}^{b} f / (b - a)` over the pieces.
pub fn window_average(pieces: &[Piece<'_>], a: f64, b: f64, panels: usize) -> f64 {
    let mut total = 0.0;
    for piece in pieces {
        let (lo, hi) = (piece.start.max(a), piece.end.min(b));
        if hi > lo {
            total += gauss_legendre(piece.f, lo, hi, panels);
        }
    }
    total / (b - a)
}

/// The visit-based first event of a fully known schedule: `(origin index state, event visit)`.
/// Returns `None` for no event, `Some(0)` when the origin visit qualifies, else the first
/// qualifying visit index.
pub fn first_qualifying_visit(values: &[f64], comparison: Comparison, c: f64) -> Option<usize> {
    values.iter().position(|&y| comparison.holds(y, c))
}

/// Raw episodes of a fully known visit schedule with hysteresis: `(entry visit, exit visit or
/// None when ongoing at the last visit)`.
pub fn visit_episodes(
    values: &[f64],
    comparison: Comparison,
    c: f64,
    exit: f64,
) -> Vec<(usize, Option<usize>)> {
    let mut out = Vec::new();
    let mut k = 0;
    while k < values.len() {
        if !comparison.holds(values[k], c) {
            k += 1;
            continue;
        }
        let mut m = k + 1;
        while m < values.len() && comparison.holds(values[m], exit) {
            m += 1;
        }
        out.push((k, (m < values.len()).then_some(m)));
        k = m;
    }
    out
}
