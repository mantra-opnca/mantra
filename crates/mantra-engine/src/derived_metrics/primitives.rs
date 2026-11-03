//! The eight v1 metric reducers (issue #64), written against an abstract [`Sampler`] so they are
//! testable on analytic functions with no kernel involved and are shared verbatim by every kernel.
//!
//! # Continuous trajectories
//!
//! A continuous trajectory is a list of [`Segment`]s, one per span between discontinuities (dose,
//! infusion start/stop, reset, covariate change). Every refinement below stays inside one segment,
//! so no root finder or bracketing search ever straddles a jump. Segment ends carry the side
//! (`Before`/`After`) at which the state is read.
//!
//! * **Integral** — level-synchronous adaptive Simpson (Richardson estimate `|S2 - S1| / 15`) on top
//!   of a uniform starting grid. Exceeding `maximum_refinements` bisections reports `NotConverged`.
//! * **Extrema** — every local extremum bracket of the starting grid is refined by golden-section
//!   search and the best (with `first | last` tie policy) is reported. Several samples that agree
//!   to tolerance around the optimum are a plateau, reported as `FlatPlateau` with no time.
//! * **Crossings/durations** — the grid plus every refined interior extremum split a segment into
//!   monotone pieces; a strict sign change of `y - threshold` over a piece is located by a
//!   safeguarded Illinois regula falsi. A same-sign touch is tangential contact, not a crossing.
//!   A jump across a boundary is itself a crossing at the boundary time.
//!
//! Features narrower than the starting grid spacing and invisible to it (for example a spike
//! between two flat samples) are outside the guarantee; the grid size is [`GRID_NODES`].
//!
//! # Sampled trajectories
//!
//! [`sampled`] reduces an explicit list of `(time, value)` samples with linear interpolation
//! between them, and is never labelled as the continuous-trajectory metric.
use mantra_types::math;

use crate::derived_metrics::probe::AnalysisProbeSide;
use crate::derived_metrics::report::MetricStatus;
use crate::derived_metrics::request::{
    BoundaryConvention, CrossingDirection, NumericsPolicy, SampleInterpolation, TiePolicy,
};
use mantra_types::Result;

/// Uniform starting grid nodes per segment (including both ends).
pub(crate) const GRID_NODES: usize = 33;
const GOLDEN_MAX_ITERATIONS: usize = 200;
const ROOT_MAX_ITERATIONS: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Segment {
    pub start: f64,
    pub end: f64,
    pub left: AnalysisProbeSide,
    pub right: AnalysisProbeSide,
}

impl Segment {
    pub(crate) fn length(&self) -> f64 {
        self.end - self.start
    }
}

/// Evaluates the trajectory at explicit `(time, side)` points, in one batched call.
pub(crate) trait Sampler {
    fn segments(&self) -> &[Segment];
    fn eval(&mut self, points: &[(f64, AnalysisProbeSide)]) -> Result<Vec<f64>>;
    fn evaluations(&self) -> usize;
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Effort {
    pub evaluations: usize,
    pub refinements: usize,
    pub estimated_error: Option<f64>,
    pub reason: &'static str,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Outcome {
    pub status: MetricStatus,
    pub value: Option<f64>,
    pub time: Option<f64>,
    pub effort: Effort,
    /// Where the reducer landed, for the decision-sensitivity certificate (issue #66 stage 3).
    pub detail: Option<Detail>,
}

/// The location facts a differentiability certificate needs; never part of a metric's value.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Detail {
    Extremum {
        time: f64,
        side: AnalysisProbeSide,
        /// Distinct locations within the tie tolerance of the best score.
        tied_locations: usize,
        plateau: bool,
        /// `best - runner_up` of the score, `INFINITY` when there is only one candidate.
        runner_up_gap: f64,
    },
    Crossing {
        /// The crossing is a jump of the trajectory across a discontinuity, not a root.
        at_jump: bool,
        /// The crossing begins at a run of samples sitting on the threshold.
        from_flat: bool,
        /// The bracket the root was located in (`None` for a jump or a flat run).
        bracket: Option<(f64, f64)>,
    },
}

impl Outcome {
    pub(crate) fn new(
        status: MetricStatus,
        value: Option<f64>,
        time: Option<f64>,
        effort: Effort,
    ) -> Self {
        Self {
            status,
            value,
            time,
            effort,
            detail: None,
        }
    }

    pub(crate) fn with_detail(mut self, detail: Detail) -> Self {
        self.detail = Some(detail);
        self
    }
}

pub(crate) fn tolerance(numerics: &NumericsPolicy, scale: f64) -> f64 {
    numerics
        .absolute_tolerance
        .max(numerics.relative_tolerance * scale.abs())
}

pub(crate) fn total_length(sampler: &dyn Sampler) -> f64 {
    sampler.segments().iter().map(Segment::length).sum()
}

/// `nodes` uniform grid times of `segment` (at least [`GRID_NODES`] by construction of callers).
fn grid_times_n(segment: &Segment, nodes: usize) -> Vec<(f64, AnalysisProbeSide)> {
    if segment.length() <= 0.0 {
        // A point segment: one read of the state at `start` on side `left` (issue #64).
        return vec![(segment.start, segment.left)];
    }
    (0..nodes)
        .map(|index| {
            let side = if index == 0 {
                segment.left
            } else if index == nodes - 1 {
                segment.right
            } else {
                AnalysisProbeSide::After
            };
            let fraction = index as f64 / (nodes - 1) as f64;
            let time = if index == nodes - 1 {
                segment.end
            } else {
                segment.start + fraction * segment.length()
            };
            (time, side)
        })
        .collect()
}

/// The grid size of `segment` whose spacing is at most `spacing` (never fewer than
/// [`GRID_NODES`]).
pub(crate) fn nodes_for(segment: &Segment, spacing: Option<f64>) -> usize {
    match spacing {
        Some(spacing) if spacing > 0.0 && segment.length() > 0.0 => {
            let intervals = (segment.length() / spacing).ceil();
            if intervals.is_finite() {
                (intervals as usize + 1).max(GRID_NODES)
            } else {
                GRID_NODES
            }
        }
        _ => GRID_NODES,
    }
}

/// The largest grid spacing over `segments` at `spacing` (issue #255 detection certificate).
pub(crate) fn resolution(segments: &[Segment], spacing: Option<f64>) -> f64 {
    segments
        .iter()
        .filter(|segment| segment.length() > 0.0)
        .map(|segment| segment.length() / (nodes_for(segment, spacing) - 1) as f64)
        .fold(0.0, f64::max)
}

fn eval_grid(sampler: &mut dyn Sampler, segment: &Segment) -> Result<Vec<(f64, f64)>> {
    eval_grid_n(sampler, segment, GRID_NODES)
}

fn eval_grid_n(
    sampler: &mut dyn Sampler,
    segment: &Segment,
    nodes: usize,
) -> Result<Vec<(f64, f64)>> {
    let points = grid_times_n(segment, nodes);
    let values = sampler.eval(&points)?;
    Ok(points
        .iter()
        .zip(values)
        .map(|((time, _), value)| (*time, value))
        .collect())
}

fn all_finite(values: impl IntoIterator<Item = f64>) -> bool {
    values.into_iter().all(f64::is_finite)
}

fn empty_window(effort: Effort) -> Outcome {
    Outcome::new(MetricStatus::EmptyWindow, None, None, effort)
}

/// The typed `empty_window` outcome for a caller that never sampled the trajectory.
pub(crate) fn empty_window_outcome(reason: &'static str) -> Outcome {
    empty_window(Effort {
        evaluations: 0,
        refinements: 0,
        estimated_error: None,
        reason,
    })
}

pub(crate) fn effort_since(sampler: &dyn Sampler, start: usize, reason: &'static str) -> Effort {
    Effort {
        evaluations: sampler.evaluations() - start,
        refinements: 0,
        estimated_error: None,
        reason,
    }
}

pub(crate) fn non_finite(sampler: &dyn Sampler, start: usize) -> Outcome {
    Outcome::new(
        MetricStatus::NonFinite,
        None,
        None,
        effort_since(sampler, start, "non_finite_trajectory"),
    )
}

// ---------------------------------------------------------------------------------------------
// Integral
// ---------------------------------------------------------------------------------------------

struct Panel {
    segment: usize,
    left: f64,
    right: f64,
    f_left: f64,
    f_mid: f64,
    f_right: f64,
    whole: f64,
    depth: usize,
}

fn simpson(left: f64, right: f64, f_left: f64, f_mid: f64, f_right: f64) -> f64 {
    (right - left) / 6.0 * (f_left + 4.0 * f_mid + f_right)
}

pub(crate) fn integral(sampler: &mut dyn Sampler, numerics: &NumericsPolicy) -> Result<Outcome> {
    Ok(integral_parts(sampler, numerics)?.0)
}

/// [`integral`] with the accepted value and error estimate of each of the sampler's segments
/// (issue #255: a moving or cumulative average is read off prefix sums of one adaptive integral
/// over a partition at every window edge). The total is bitwise [`integral`]'s: the parts are
/// accumulated beside it, never instead of it.
pub(crate) fn integral_parts(
    sampler: &mut dyn Sampler,
    numerics: &NumericsPolicy,
) -> Result<(Outcome, Vec<(f64, f64)>)> {
    let start = sampler.evaluations();
    let length = total_length(sampler);
    let segments: Vec<Segment> = sampler.segments().to_vec();
    let mut parts = vec![(0.0, 0.0); segments.len()];
    if length <= 0.0 {
        return Ok((
            empty_window(effort_since(sampler, start, "empty_window")),
            parts,
        ));
    }
    let mut panels = Vec::new();
    for (segment_index, segment) in segments.iter().enumerate() {
        if segment.length() <= 0.0 {
            continue;
        }
        let nodes = eval_grid(sampler, segment)?;
        if !all_finite(nodes.iter().map(|node| node.1)) {
            return Ok((non_finite(sampler, start), parts));
        }
        for pair in nodes.windows(3).step_by(2) {
            panels.push(Panel {
                segment: segment_index,
                left: pair[0].0,
                right: pair[2].0,
                f_left: pair[0].1,
                f_mid: pair[1].1,
                f_right: pair[2].1,
                whole: simpson(pair[0].0, pair[2].0, pair[0].1, pair[1].1, pair[2].1),
                depth: 0,
            });
        }
    }
    let coarse: f64 = panels.iter().map(|panel| panel.whole).sum();
    let tolerance_total = tolerance(numerics, coarse);
    let mut accepted = 0.0;
    let mut error = 0.0;
    let mut refinements = 0;
    let mut converged = true;
    while !panels.is_empty() {
        refinements += 1;
        let mut points = Vec::with_capacity(panels.len() * 2);
        for panel in &panels {
            let mid = 0.5 * (panel.left + panel.right);
            points.push((0.5 * (panel.left + mid), AnalysisProbeSide::After));
            points.push((0.5 * (mid + panel.right), AnalysisProbeSide::After));
        }
        let values = sampler.eval(&points)?;
        if !all_finite(values.iter().copied()) {
            return Ok((non_finite(sampler, start), parts));
        }
        let mut next = Vec::new();
        for (index, panel) in panels.iter().enumerate() {
            let mid = 0.5 * (panel.left + panel.right);
            let (f_lm, f_rm) = (values[2 * index], values[2 * index + 1]);
            let left = simpson(panel.left, mid, panel.f_left, f_lm, panel.f_mid);
            let right = simpson(mid, panel.right, panel.f_mid, f_rm, panel.f_right);
            let delta = left + right - panel.whole;
            let panel_tolerance = tolerance_total * (panel.right - panel.left) / length;
            if delta.abs() <= 15.0 * panel_tolerance
                || panel.depth + 1 >= numerics.maximum_refinements
            {
                if delta.abs() > 15.0 * panel_tolerance {
                    converged = false;
                }
                accepted += left + right + delta / 15.0;
                error += delta.abs() / 15.0;
                parts[panel.segment].0 += left + right + delta / 15.0;
                parts[panel.segment].1 += delta.abs() / 15.0;
            } else {
                next.push(Panel {
                    segment: panel.segment,
                    left: panel.left,
                    right: mid,
                    f_left: panel.f_left,
                    f_mid: f_lm,
                    f_right: panel.f_mid,
                    whole: left,
                    depth: panel.depth + 1,
                });
                next.push(Panel {
                    segment: panel.segment,
                    left: mid,
                    right: panel.right,
                    f_left: panel.f_mid,
                    f_mid: f_rm,
                    f_right: panel.f_right,
                    whole: right,
                    depth: panel.depth + 1,
                });
            }
        }
        panels = next;
    }
    let status = if converged {
        MetricStatus::Ok
    } else {
        MetricStatus::NotConverged
    };
    Ok((
        Outcome::new(
            status,
            Some(accepted),
            None,
            Effort {
                evaluations: sampler.evaluations() - start,
                refinements,
                estimated_error: Some(error),
                reason: if converged {
                    "converged"
                } else {
                    "maximum_refinements_reached"
                },
            },
        ),
        parts,
    ))
}

pub(crate) fn time_weighted_average(
    sampler: &mut dyn Sampler,
    numerics: &NumericsPolicy,
) -> Result<Outcome> {
    let length = total_length(sampler);
    let mut outcome = integral(sampler, numerics)?;
    if let Some(value) = outcome.value {
        outcome.value = Some(value / length);
        outcome.effort.estimated_error = outcome.effort.estimated_error.map(|e| e / length);
    }
    Ok(outcome)
}

// ---------------------------------------------------------------------------------------------
// Extrema
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Extremum {
    Maximum,
    Minimum,
}

impl Extremum {
    fn sign(self) -> f64 {
        match self {
            Self::Maximum => 1.0,
            Self::Minimum => -1.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    time: f64,
    side: AnalysisProbeSide,
    /// The value with the extremum's sign folded in, so a larger `score` is always better.
    score: f64,
    plateau: bool,
}

/// Golden-section search of `sign * f` on `[lo, hi]`, one batched evaluation per probe.
fn golden(
    sampler: &mut dyn Sampler,
    sign: f64,
    lo: f64,
    hi: f64,
    tolerance_x: f64,
) -> Result<(f64, f64, bool)> {
    let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
    let (mut a, mut b) = (lo, hi);
    let mut x1 = b - ratio * (b - a);
    let mut x2 = a + ratio * (b - a);
    let value = |sampler: &mut dyn Sampler, x: f64| -> Result<f64> {
        Ok(sign * sampler.eval(&[(x, AnalysisProbeSide::After)])?[0])
    };
    let mut f1 = value(sampler, x1)?;
    let mut f2 = value(sampler, x2)?;
    let mut iterations = 0;
    while b - a > tolerance_x && iterations < GOLDEN_MAX_ITERATIONS {
        iterations += 1;
        if f1 < f2 {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = a + ratio * (b - a);
            f2 = value(sampler, x2)?;
        } else {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = b - ratio * (b - a);
            f1 = value(sampler, x1)?;
        }
    }
    let converged = b - a <= tolerance_x;
    Ok(if f1 >= f2 {
        (x1, f1, converged)
    } else {
        (x2, f2, converged)
    })
}

/// The side a grid node of `segment` is read on (see [`grid_times`]).
fn node_side(segment: &Segment, nodes: usize, index: usize) -> AnalysisProbeSide {
    if index == 0 {
        segment.left
    } else if index + 1 == nodes {
        segment.right
    } else {
        AnalysisProbeSide::After
    }
}

/// Every local-extremum candidate of one segment's grid for `kind`, refined.
fn segment_candidates(
    sampler: &mut dyn Sampler,
    segment: &Segment,
    nodes: &[(f64, f64)],
    kind: Extremum,
    numerics: &NumericsPolicy,
    converged: &mut bool,
) -> Result<Vec<Candidate>> {
    let sign = kind.sign();
    let scale = nodes.iter().fold(0.0_f64, |m, n| m.max(n.1.abs()));
    let atol = tolerance(numerics, scale);
    let tolerance_x = 1e-3 * numerics.absolute_tolerance.sqrt() * segment.length();
    let score: Vec<f64> = nodes.iter().map(|n| sign * n.1).collect();
    let mut candidates = Vec::new();
    let mut index = 0;
    while index < nodes.len() {
        // A run of samples equal to tolerance is one plateau candidate.
        let mut run_end = index;
        while run_end + 1 < nodes.len() && (score[run_end + 1] - score[index]).abs() <= atol {
            run_end += 1;
        }
        let before = if index == 0 {
            None
        } else {
            Some(score[index - 1])
        };
        let after = score.get(run_end + 1).copied();
        let higher_than_before = before.is_none_or(|b| score[index] > b + atol);
        let higher_than_after = after.is_none_or(|a| score[index] > a + atol);
        if higher_than_before && higher_than_after {
            if run_end > index {
                let best = (index..=run_end).map(|i| score[i]).fold(f64::MIN, f64::max);
                candidates.push(Candidate {
                    time: 0.5 * (nodes[index].0 + nodes[run_end].0),
                    side: AnalysisProbeSide::After,
                    score: best,
                    plateau: run_end - index >= 2,
                });
            } else if index == 0 || index == nodes.len() - 1 {
                candidates.push(Candidate {
                    time: nodes[index].0,
                    side: node_side(segment, nodes.len(), index),
                    score: score[index],
                    plateau: false,
                });
            } else {
                let (time, best, ok) = golden(
                    sampler,
                    sign,
                    nodes[index - 1].0,
                    nodes[index + 1].0,
                    tolerance_x,
                )?;
                *converged &= ok;
                let best = best.max(score[index]);
                candidates.push(Candidate {
                    time,
                    side: AnalysisProbeSide::After,
                    score: best,
                    plateau: false,
                });
            }
        }
        index = run_end + 1;
    }
    if candidates.is_empty() {
        // Strictly monotone within tolerance everywhere: the extremum is an end sample.
        let best = (0..nodes.len())
            .max_by(|a, b| score[*a].total_cmp(&score[*b]))
            .expect("nonempty grid");
        candidates.push(Candidate {
            time: nodes[best].0,
            side: node_side(segment, nodes.len(), best),
            score: score[best],
            plateau: false,
        });
    }
    Ok(candidates)
}

pub(crate) fn extremum(
    sampler: &mut dyn Sampler,
    kind: Extremum,
    tie: Option<TiePolicy>,
    numerics: &NumericsPolicy,
) -> Result<Outcome> {
    let start = sampler.evaluations();
    if total_length(sampler) <= 0.0 {
        return Ok(empty_window(effort_since(sampler, start, "empty_window")));
    }
    let segments: Vec<Segment> = sampler.segments().to_vec();
    let mut candidates = Vec::new();
    let mut converged = true;
    for segment in &segments {
        let nodes = eval_grid(sampler, segment)?;
        if !all_finite(nodes.iter().map(|node| node.1)) {
            return Ok(non_finite(sampler, start));
        }
        candidates.extend(segment_candidates(
            sampler,
            segment,
            &nodes,
            kind,
            numerics,
            &mut converged,
        )?);
    }
    let best = candidates
        .iter()
        .map(|candidate| candidate.score)
        .fold(f64::MIN, f64::max);
    let tie_tolerance = tolerance(numerics, best);
    let tied: Vec<&Candidate> = candidates
        .iter()
        .filter(|candidate| (candidate.score - best).abs() <= tie_tolerance)
        .collect();
    let value = kind.sign() * best;
    let detail = {
        let same_place = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()));
        let mut locations: Vec<f64> = Vec::new();
        for candidate in &tied {
            if !locations.iter().any(|&t| same_place(t, candidate.time)) {
                locations.push(candidate.time);
            }
        }
        let lead = tied
            .iter()
            .min_by(|a, b| a.time.total_cmp(&b.time))
            .expect("at least one candidate attains the best score");
        let runner_up = candidates
            .iter()
            .filter(|candidate| (candidate.score - best).abs() > tie_tolerance)
            .map(|candidate| candidate.score)
            .fold(f64::NEG_INFINITY, f64::max);
        Detail::Extremum {
            time: lead.time,
            side: lead.side,
            tied_locations: locations.len(),
            plateau: tied.iter().any(|candidate| candidate.plateau),
            runner_up_gap: best - runner_up,
        }
    };
    let effort = Effort {
        evaluations: sampler.evaluations() - start,
        refinements: 0,
        estimated_error: None,
        reason: if converged {
            "converged"
        } else {
            "maximum_refinements_reached"
        },
    };
    let status = |ok: MetricStatus| {
        if converged {
            ok
        } else {
            MetricStatus::NotConverged
        }
    };
    let Some(tie) = tie else {
        return Ok(
            Outcome::new(status(MetricStatus::Ok), Some(value), None, effort).with_detail(detail),
        );
    };
    if tied.iter().any(|candidate| candidate.plateau) {
        let mut effort = effort;
        effort.reason = "flat_within_tolerance";
        return Ok(
            Outcome::new(status(MetricStatus::FlatPlateau), Some(value), None, effort)
                .with_detail(detail),
        );
    }
    let chosen = match tie {
        TiePolicy::First => tied.iter().map(|c| c.time).fold(f64::INFINITY, f64::min),
        TiePolicy::Last => tied
            .iter()
            .map(|c| c.time)
            .fold(f64::NEG_INFINITY, f64::max),
    };
    Ok(
        Outcome::new(status(MetricStatus::Ok), Some(value), Some(chosen), effort)
            .with_detail(detail),
    )
}

// ---------------------------------------------------------------------------------------------
// Crossings and durations
// ---------------------------------------------------------------------------------------------

/// The ordered trajectory points of a whole window: every refined node, with `jump[i]` true when
/// `points[i] -> points[i + 1]` crosses a segment boundary (a discontinuity), false when the
/// trajectory is continuous between them.
pub(crate) struct Path {
    pub points: Vec<(f64, f64)>,
    pub jump: Vec<bool>,
}

fn build_path(
    sampler: &mut dyn Sampler,
    numerics: &NumericsPolicy,
    converged: &mut bool,
) -> Result<Option<Path>> {
    build_path_spaced(sampler, numerics, converged, None)
}

/// [`build_path`] on a grid whose spacing is at most `spacing` (issue #255: a declared dwell or
/// sustain duration is certified to be seen).
pub(crate) fn build_path_spaced(
    sampler: &mut dyn Sampler,
    numerics: &NumericsPolicy,
    converged: &mut bool,
    spacing: Option<f64>,
) -> Result<Option<Path>> {
    let segments: Vec<Segment> = sampler.segments().to_vec();
    let mut points = Vec::new();
    let mut jump = Vec::new();
    for segment in &segments {
        let nodes = eval_grid_n(sampler, segment, nodes_for(segment, spacing))?;
        if !all_finite(nodes.iter().map(|node| node.1)) {
            return Ok(None);
        }
        // Refine every interior local extremum so each resulting piece is monotone.
        let scale = nodes.iter().fold(0.0_f64, |m, n| m.max(n.1.abs()));
        let atol = tolerance(numerics, scale);
        let tolerance_x = 1e-3 * numerics.absolute_tolerance.sqrt() * segment.length();
        let mut refined: Vec<(f64, f64)> = Vec::new();
        for index in 0..nodes.len() {
            refined.push(nodes[index]);
            if index == 0 || index + 1 >= nodes.len() {
                continue;
            }
            let (previous, current, next) =
                (nodes[index - 1].1, nodes[index].1, nodes[index + 1].1);
            let peak = current > previous + atol && current > next + atol;
            let trough = current < previous - atol && current < next - atol;
            if peak || trough {
                let sign = if peak { 1.0 } else { -1.0 };
                let (time, score, ok) = golden(
                    sampler,
                    sign,
                    nodes[index - 1].0,
                    nodes[index + 1].0,
                    tolerance_x,
                )?;
                *converged &= ok;
                let value = sign * score;
                let dominated = (sign * value) < (sign * current);
                let (time, value) = if dominated {
                    (nodes[index].0, current)
                } else {
                    (time, value)
                };
                let last = refined.pop().expect("just pushed");
                if time < last.0 {
                    refined.push((time, value));
                    refined.push(last);
                } else if time > last.0 {
                    refined.push(last);
                    refined.push((time, value));
                } else {
                    refined.push((time, value));
                }
            }
        }
        // Keep node order after inserting refined extrema between neighbours.
        refined.sort_by(|a, b| a.0.total_cmp(&b.0));
        if !points.is_empty() {
            jump.push(true);
        }
        for (index, point) in refined.into_iter().enumerate() {
            if index > 0 {
                jump.push(false);
            }
            points.push(point);
        }
    }
    Ok(Some(Path { points, jump }))
}

pub(crate) fn sign_of(value: f64, snap: f64) -> i8 {
    if value.abs() <= snap {
        0
    } else if value > 0.0 {
        1
    } else {
        -1
    }
}

/// Illinois-safeguarded regula falsi on `g(t) = y(t) - threshold`, bracketed by `(t0, g0)` and
/// `(t1, g1)` of opposite sign; a bisection step is forced whenever the interpolant stalls.
fn locate_crossing(
    sampler: &mut dyn Sampler,
    threshold: f64,
    (mut t0, mut g0): (f64, f64),
    (mut t1, mut g1): (f64, f64),
    numerics: &NumericsPolicy,
) -> Result<f64> {
    let tolerance_t = 1e-12 * (1.0 + t0.abs().max(t1.abs()));
    let mut side = 0;
    for _ in 0..ROOT_MAX_ITERATIONS {
        if (t1 - t0).abs() <= tolerance_t {
            break;
        }
        let interpolated = (t0 * g1 - t1 * g0) / (g1 - g0);
        let lo = t0.min(t1);
        let hi = t0.max(t1);
        let x = if interpolated.is_finite() && interpolated > lo && interpolated < hi {
            interpolated
        } else {
            0.5 * (t0 + t1)
        };
        let g = sampler.eval(&[(x, AnalysisProbeSide::After)])?[0] - threshold;
        if g == 0.0 || g.abs() <= numerics.absolute_tolerance * 1e-4 {
            return Ok(x);
        }
        if (g < 0.0) == (g0 < 0.0) {
            t0 = x;
            g0 = g;
            if side == -1 {
                g1 *= 0.5;
            }
            side = -1;
        } else {
            t1 = x;
            g1 = g;
            if side == 1 {
                g0 *= 0.5;
            }
            side = 1;
        }
    }
    Ok(0.5 * (t0 + t1))
}

/// Locates events inside one continuous piece of a [`Path`].
pub(crate) trait PieceSolver {
    /// The time where `y - threshold` changes sign between two points of opposite sign.
    fn crossing(&mut self, a: (f64, f64), b: (f64, f64)) -> Result<f64>;
    /// Between a point off the threshold (`off`) and a point on it (`on`, `|y - threshold|` within
    /// the snap tolerance), the boundary of the flat stretch at the threshold: a value can reach
    /// the threshold at a kink and stay there (a depleted zero-order compartment), so time
    /// between the kink and the node is *at* the threshold, not off it.
    fn flat_boundary(&mut self, off: (f64, f64), on: (f64, f64)) -> Result<f64>;
}

pub(crate) struct SamplerPieces<'a> {
    pub sampler: &'a mut dyn Sampler,
    pub threshold: f64,
    pub numerics: &'a NumericsPolicy,
}

impl PieceSolver for SamplerPieces<'_> {
    fn crossing(&mut self, a: (f64, f64), b: (f64, f64)) -> Result<f64> {
        locate_crossing(self.sampler, self.threshold, a, b, self.numerics)
    }
    fn flat_boundary(&mut self, off: (f64, f64), on: (f64, f64)) -> Result<f64> {
        let (mut lo, mut hi) = (off.0, on.0);
        for _ in 0..ROOT_MAX_ITERATIONS {
            if (hi - lo).abs() <= 1e-12 * (1.0 + hi.abs().max(lo.abs())) {
                break;
            }
            let mid = 0.5 * (lo + hi);
            let value = self.sampler.eval(&[(mid, AnalysisProbeSide::After)])?[0];
            // Far tighter than the node snap: the node snap decides *that* the value reached the
            // threshold, this decides *where*, and a loose test would shift the kink by
            // `snap / slope`.
            if (value - self.threshold).abs() <= self.numerics.absolute_tolerance * 1e-4 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Ok(hi)
    }
}

/// Linear interpolation between samples: a piece reaches the threshold only at its end node.
pub(crate) struct LinearPieces;

impl PieceSolver for LinearPieces {
    fn crossing(&mut self, (t0, g0): (f64, f64), (t1, g1): (f64, f64)) -> Result<f64> {
        Ok(t0 + (t1 - t0) * (-g0) / (g1 - g0))
    }
    fn flat_boundary(&mut self, _off: (f64, f64), on: (f64, f64)) -> Result<f64> {
        Ok(on.0)
    }
}

/// A sign-change crossing found on a path or sample list.
#[derive(Debug, Clone)]
pub(crate) struct Crossing {
    pub time: f64,
    pub rising: bool,
    pub at_jump: bool,
    pub from_flat: bool,
    pub bracket: Option<(f64, f64)>,
}

/// Every crossing of `threshold` on the sampler's path, in time order, with the facts a
/// differentiability certificate needs (issue #66): the same path and root location the value of a
/// threshold duration is built from. `None` when the path has a non-finite value.
pub(crate) fn crossings_of(
    sampler: &mut dyn Sampler,
    threshold: f64,
    numerics: &NumericsPolicy,
) -> Result<Option<Vec<Crossing>>> {
    let mut converged = true;
    let Some(path) = build_path(sampler, numerics, &mut converged)? else {
        return Ok(None);
    };
    let scale = path.points.iter().fold(0.0_f64, |m, p| m.max(p.1.abs()));
    let snap = tolerance(numerics, scale);
    crossings(
        &path,
        threshold,
        snap,
        &mut SamplerPieces {
            sampler,
            threshold,
            numerics,
        },
    )
    .map(Some)
}

/// Walks `path` for the crossings of `threshold`; `root` locates a crossing inside a continuous
/// piece. Same-sign touches (including zero runs that return to the same side) are tangential
/// contact and not reported.
pub(crate) fn crossings(
    path: &Path,
    threshold: f64,
    snap: f64,
    solver: &mut dyn PieceSolver,
) -> Result<Vec<Crossing>> {
    let mut found = Vec::new();
    let mut last_nonzero: Option<usize> = None;
    for (index, &(time, value)) in path.points.iter().enumerate() {
        let sign = sign_of(value - threshold, snap);
        if sign == 0 {
            continue;
        }
        if let Some(previous) = last_nonzero {
            let previous_sign = sign_of(path.points[previous].1 - threshold, snap);
            if previous_sign != sign {
                let rising = sign > 0;
                let mut at_jump = false;
                let mut from_flat = false;
                let mut bracket = None;
                let crossing_time = if index == previous + 1 {
                    if path.jump[previous] {
                        at_jump = true;
                        time
                    } else {
                        bracket = Some((path.points[previous].0, time));
                        solver.crossing(
                            (path.points[previous].0, path.points[previous].1 - threshold),
                            (time, value - threshold),
                        )?
                    }
                } else {
                    // A run of exact-threshold samples: the crossing begins at its first sample.
                    from_flat = true;
                    path.points[previous + 1].0
                };
                found.push(Crossing {
                    time: crossing_time,
                    rising,
                    at_jump,
                    from_flat,
                    bracket,
                });
            }
        }
        last_nonzero = Some(index);
    }
    Ok(found)
}

pub(crate) fn first_crossing(
    sampler: &mut dyn Sampler,
    threshold: f64,
    direction: CrossingDirection,
    numerics: &NumericsPolicy,
) -> Result<Outcome> {
    let start = sampler.evaluations();
    if total_length(sampler) <= 0.0 {
        return Ok(empty_window(effort_since(sampler, start, "empty_window")));
    }
    let mut converged = true;
    let Some(path) = build_path(sampler, numerics, &mut converged)? else {
        return Ok(non_finite(sampler, start));
    };
    let scale = path.points.iter().fold(0.0_f64, |m, p| m.max(p.1.abs()));
    let snap = tolerance(numerics, scale);
    let raw = crossings(
        &path,
        threshold,
        snap,
        &mut SamplerPieces {
            sampler,
            threshold,
            numerics,
        },
    )?;
    let wanted = raw.into_iter().find(|crossing| match direction {
        CrossingDirection::Rising => crossing.rising,
        CrossingDirection::Falling => !crossing.rising,
        CrossingDirection::Either => true,
    });
    let effort = effort_since(
        sampler,
        start,
        if wanted.is_some() {
            "converged"
        } else {
            "no_bracket_found"
        },
    );
    Ok(match wanted {
        Some(crossing) => Outcome::new(
            if converged {
                MetricStatus::Ok
            } else {
                MetricStatus::NotConverged
            },
            None,
            Some(crossing.time),
            effort,
        )
        .with_detail(Detail::Crossing {
            at_jump: crossing.at_jump,
            from_flat: crossing.from_flat,
            bracket: crossing.bracket,
        }),
        None => Outcome::new(MetricStatus::NoCrossing, None, None, effort),
    })
}

/// Time spent strictly above (`above = true`) or below `threshold`, with `boundary` deciding
/// whether exact-threshold time counts.
pub(crate) fn duration(
    sampler: &mut dyn Sampler,
    threshold: f64,
    above: bool,
    boundary: BoundaryConvention,
    numerics: &NumericsPolicy,
) -> Result<Outcome> {
    let start = sampler.evaluations();
    if total_length(sampler) <= 0.0 {
        return Ok(empty_window(effort_since(sampler, start, "empty_window")));
    }
    let mut converged = true;
    let Some(path) = build_path(sampler, numerics, &mut converged)? else {
        return Ok(non_finite(sampler, start));
    };
    let scale = path.points.iter().fold(0.0_f64, |m, p| m.max(p.1.abs()));
    let snap = tolerance(numerics, scale);
    let flip = if above { 1.0 } else { -1.0 };
    let total = piecewise_duration(
        &path,
        threshold,
        flip,
        snap,
        boundary,
        &mut SamplerPieces {
            sampler,
            threshold,
            numerics,
        },
    )?;
    let effort = effort_since(sampler, start, "converged");
    Ok(Outcome::new(
        if converged {
            MetricStatus::Ok
        } else {
            MetricStatus::NotConverged
        },
        Some(total),
        None,
        effort,
    ))
}

/// The measure of `{ t : flip * (y(t) - threshold) > 0 }` (or `>= 0` for `NonStrict`) along a
/// path. `root` locates the crossing inside a continuous piece.
fn piecewise_duration(
    path: &Path,
    threshold: f64,
    flip: f64,
    snap: f64,
    boundary: BoundaryConvention,
    solver: &mut dyn PieceSolver,
) -> Result<f64> {
    let counts_flat = boundary == BoundaryConvention::NonStrict;
    let mut total = 0.0;
    for index in 0..path.points.len().saturating_sub(1) {
        if path.jump[index] {
            continue;
        }
        let (t0, y0) = path.points[index];
        let (t1, y1) = path.points[index + 1];
        let s0 = sign_of(flip * (y0 - threshold), snap);
        let s1 = sign_of(flip * (y1 - threshold), snap);
        total += match (s0, s1) {
            (1, 1) => t1 - t0,
            (-1, -1) => 0.0,
            (0, 0) => {
                if counts_flat {
                    t1 - t0
                } else {
                    0.0
                }
            }
            // The value reaches the threshold at `c` and stays there until the node.
            (nonzero, 0) => {
                let c = solver.flat_boundary((t0, y0), (t1, y1))?;
                let off = if nonzero == 1 { c - t0 } else { 0.0 };
                off + if counts_flat { t1 - c } else { 0.0 }
            }
            // The value sits at the threshold from the node until `c`, then leaves it.
            (0, nonzero) => {
                let c = solver.flat_boundary((t1, y1), (t0, y0))?;
                let off = if nonzero == 1 { t1 - c } else { 0.0 };
                off + if counts_flat { c - t0 } else { 0.0 }
            }
            (-1, 1) => {
                let c = solver.crossing((t0, y0 - threshold), (t1, y1 - threshold))?;
                t1 - c
            }
            (1, -1) => {
                let c = solver.crossing((t0, y0 - threshold), (t1, y1 - threshold))?;
                c - t0
            }
            _ => unreachable!("sign_of returns -1, 0 or 1"),
        };
    }
    Ok(total)
}

// ---------------------------------------------------------------------------------------------
// Sampled trajectories
// ---------------------------------------------------------------------------------------------

/// Reducers over an explicit sample schedule with linear interpolation between samples. Never
/// labelled as the continuous-trajectory metric: extrema are *sample* extrema, and an integral is
/// the trapezoid rule on exactly these points.
pub(crate) mod sampled {
    use super::*;

    fn effort(reason: &'static str) -> Effort {
        Effort {
            evaluations: 0,
            refinements: 0,
            estimated_error: None,
            reason,
        }
    }

    fn checked(samples: &[(f64, f64)]) -> Option<Outcome> {
        if samples.len() < 2 {
            return Some(empty_window(effort("empty_window")));
        }
        if !all_finite(samples.iter().map(|s| s.1)) {
            return Some(Outcome::new(
                MetricStatus::NonFinite,
                None,
                None,
                effort("non_finite_trajectory"),
            ));
        }
        None
    }

    #[cfg(test)]
    pub(crate) fn integral(samples: &[(f64, f64)]) -> Outcome {
        integral_with(samples, SampleInterpolation::LinearTrapezoid)
    }

    /// Trapezoid integral under the declared rule. `LinearUpLogDown` integrates a falling segment
    /// `y1 > y2` as `(y1 - y2) dt / ln(y1 / y2)`; that needs both endpoints positive, so a falling
    /// segment with a non-positive endpoint makes the whole metric `non_finite` (typed, never a
    /// substituted linear segment).
    pub(crate) fn integral_with(
        samples: &[(f64, f64)],
        interpolation: SampleInterpolation,
    ) -> Outcome {
        integral_rule(samples, interpolation, false)
    }

    /// [`integral_with`], and where `linear_where_not_positive` a falling segment with a
    /// non-positive endpoint is integrated linearly (the NCA convention, issue #87) instead of
    /// making the metric `non_finite`.
    pub(crate) fn integral_rule(
        samples: &[(f64, f64)],
        interpolation: SampleInterpolation,
        linear_where_not_positive: bool,
    ) -> Outcome {
        if let Some(outcome) = checked(samples) {
            return outcome;
        }
        let mut value = 0.0;
        for pair in samples.windows(2) {
            let (dt, y1, y2) = (pair[1].0 - pair[0].0, pair[0].1, pair[1].1);
            let log_down = interpolation == SampleInterpolation::LinearUpLogDown
                && y1 > y2
                && !(linear_where_not_positive && y2 <= 0.0);
            value += if log_down {
                if y2 <= 0.0 {
                    return Outcome::new(
                        MetricStatus::NonFinite,
                        None,
                        None,
                        effort("non_positive_in_log_down"),
                    );
                }
                (y1 - y2) * dt / math::ln(y1 / y2)
            } else {
                0.5 * (y1 + y2) * dt
            };
        }
        let reason = if interpolation == SampleInterpolation::LinearUpLogDown {
            "linear_up_log_down_rule"
        } else {
            "trapezoid_rule"
        };
        Outcome::new(MetricStatus::Ok, Some(value), None, effort(reason))
    }

    pub(crate) fn time_weighted_average_with(
        samples: &[(f64, f64)],
        interpolation: SampleInterpolation,
    ) -> Outcome {
        let mut outcome = integral_with(samples, interpolation);
        if let Some(value) = outcome.value {
            outcome.value = Some(value / (samples[samples.len() - 1].0 - samples[0].0));
        }
        outcome
    }

    pub(crate) fn extremum(
        samples: &[(f64, f64)],
        kind: Extremum,
        tie: Option<TiePolicy>,
        numerics: &NumericsPolicy,
    ) -> Outcome {
        if let Some(outcome) = checked(samples) {
            return outcome;
        }
        let sign = kind.sign();
        let best = samples.iter().map(|s| sign * s.1).fold(f64::MIN, f64::max);
        let tie_tolerance = tolerance(numerics, best);
        let tied: Vec<f64> = samples
            .iter()
            .filter(|s| (sign * s.1 - best).abs() <= tie_tolerance)
            .map(|s| s.0)
            .collect();
        let time = tie.map(|tie| match tie {
            TiePolicy::First => tied.iter().copied().fold(f64::INFINITY, f64::min),
            TiePolicy::Last => tied.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        });
        Outcome::new(
            MetricStatus::Ok,
            Some(sign * best),
            time,
            effort("sample_extremum"),
        )
    }

    fn path(samples: &[(f64, f64)]) -> Path {
        Path {
            points: samples.to_vec(),
            jump: vec![false; samples.len() - 1],
        }
    }

    pub(crate) fn first_crossing(
        samples: &[(f64, f64)],
        threshold: f64,
        direction: CrossingDirection,
        numerics: &NumericsPolicy,
    ) -> Outcome {
        if let Some(outcome) = checked(samples) {
            return outcome;
        }
        let path = path(samples);
        let scale = samples.iter().fold(0.0_f64, |m, s| m.max(s.1.abs()));
        let snap = tolerance(numerics, scale);
        let found = crossings(&path, threshold, snap, &mut LinearPieces)
            .expect("linear interpolation cannot fail")
            .into_iter()
            .find(|crossing| match direction {
                CrossingDirection::Rising => crossing.rising,
                CrossingDirection::Falling => !crossing.rising,
                CrossingDirection::Either => true,
            });
        match found {
            Some(crossing) => Outcome::new(
                MetricStatus::Ok,
                None,
                Some(crossing.time),
                effort("linear_interpolation"),
            ),
            None => Outcome::new(
                MetricStatus::NoCrossing,
                None,
                None,
                effort("no_bracket_found"),
            ),
        }
    }

    pub(crate) fn duration(
        samples: &[(f64, f64)],
        threshold: f64,
        above: bool,
        boundary: BoundaryConvention,
        numerics: &NumericsPolicy,
    ) -> Outcome {
        if let Some(outcome) = checked(samples) {
            return outcome;
        }
        let path = path(samples);
        let scale = samples.iter().fold(0.0_f64, |m, s| m.max(s.1.abs()));
        let snap = tolerance(numerics, scale);
        let flip = if above { 1.0 } else { -1.0 };
        let total = piecewise_duration(&path, threshold, flip, snap, boundary, &mut LinearPieces)
            .expect("linear interpolation cannot fail");
        Outcome::new(
            MetricStatus::Ok,
            Some(total),
            None,
            effort("linear_interpolation"),
        )
    }
}

#[cfg(test)]
mod tests;
