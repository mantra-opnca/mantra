//! The condition and event algebra of issue #255: where a condition on a series holds, when it is
//! first attained (as a censoring-aware event time), how many times a level is crossed, which
//! episodes a condition has under a declared event definition, and the burden and slope
//! reducers that share the same substrate.
//!
//! # Continuous trajectories
//!
//! The truth set `{t : y(t) <comparison> c}` is read off the path the crossing and duration
//! reducers already build (the grid of every segment plus refined interior extrema, so each piece
//! is monotone): a transversal sign change is located by the same safeguarded root finder, a jump
//! across a segment boundary is an edge at the boundary, and a stretch at the threshold counts for
//! a non-strict comparison only. A tangential touch, and any truth of measure zero, is contact,
//! never an attainment, crossing or episode; it is counted in the detection certificate. No
//! search straddles a segment boundary.
//!
//! # Sampled schedules
//!
//! On a sampled or observed schedule only the visits are data. A visit's state is three-valued: a
//! sample removed at a reporting limit is known to lie beyond it, which settles a condition when
//! the limit is on the right side of the threshold and leaves it unknown otherwise. Events are
//! visit-to-visit transitions under the declared detection rule; nothing is invented between
//! visits unless `linear_interpolation` is declared, and then it is labelled `interpolated`.

use crate::derived_metrics::primitives::{
    self, crossings, sign_of, tolerance, Crossing, LinearPieces, Path, PieceSolver, Sampler,
    SamplerPieces, Segment,
};
use crate::derived_metrics::probe::AnalysisProbeSide;
use crate::derived_metrics::report::{Episode, EventTimeObservation, IndicatorState, MetricStatus};
use crate::derived_metrics::request::{
    Comparison, CrossingDirection, Detection, EventDefinition, NumericsPolicy, PrevalentConvention,
    RefractoryAnchor,
};
use crate::derived_metrics::series::Bounded;
use mantra_types::{MantraError, Result};

/// An edge of a truth interval: what makes the condition start or stop holding there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Edge {
    /// A transversal root located inside this bracket.
    Root {
        bracket: (f64, f64),
    },
    /// A jump of the series across a segment boundary.
    Jump,
    /// The end of a stretch at the threshold.
    Flat,
    DomainStart,
    DomainEnd,
    /// Internal to [`path_truth`]: the interval continues into the neighbouring piece. None is
    /// left after merging.
    Continues,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TruthInterval {
    pub start: f64,
    pub end: f64,
    pub start_edge: Edge,
    pub end_edge: Edge,
}

impl TruthInterval {
    pub(crate) fn length(&self) -> f64 {
        self.end - self.start
    }
}

/// Where a condition holds along a continuous series.
#[derive(Debug, Clone)]
pub(crate) struct Truth {
    pub intervals: Vec<TruthInterval>,
    pub tangential: usize,
    pub resolution: f64,
    pub converged: bool,
}

/// The path of `sampler` on a grid of spacing at most `spacing`, `None` when it is not finite.
pub(crate) fn path(
    sampler: &mut dyn Sampler,
    numerics: &NumericsPolicy,
    spacing: Option<f64>,
    converged: &mut bool,
) -> Result<Option<Path>> {
    primitives::build_path_spaced(sampler, numerics, converged, spacing)
}

fn snap_of(path: &Path, numerics: &NumericsPolicy) -> f64 {
    let scale = path.points.iter().fold(0.0_f64, |m, p| m.max(p.1.abs()));
    tolerance(numerics, scale)
}

/// Touches of `threshold` that return to the side they came from.
fn tangential_contacts(path: &Path, threshold: f64, snap: f64) -> usize {
    let mut contacts = 0;
    let mut last_sign = 0;
    let mut in_zero_run = false;
    for &(_, value) in &path.points {
        let sign = sign_of(value - threshold, snap);
        if sign == 0 {
            in_zero_run = true;
            continue;
        }
        if in_zero_run && last_sign == sign {
            contacts += 1;
        }
        in_zero_run = false;
        last_sign = sign;
    }
    contacts
}

/// The truth intervals of `y <comparison> threshold` along `path`.
pub(crate) fn path_truth(
    path: &Path,
    comparison: Comparison,
    threshold: f64,
    snap: f64,
    solver: &mut dyn PieceSolver,
) -> Result<(Vec<TruthInterval>, usize)> {
    let flip = if comparison.is_above() { 1.0 } else { -1.0 };
    let counts_flat = comparison.admits_equality();
    let interior = Edge::Continues;
    let mut raw: Vec<TruthInterval> = Vec::new();
    let mut push = |start: f64, end: f64, start_edge: Edge, end_edge: Edge| {
        raw.push(TruthInterval {
            start,
            end,
            start_edge,
            end_edge,
        });
    };
    let n = path.points.len();
    let mut signs: Vec<i8> = path
        .points
        .iter()
        .map(|&(_, y)| sign_of(flip * (y - threshold), snap))
        .collect();
    // A single node on the threshold between two continuous neighbours on the same side is a
    // tangential touch, not a stretch at the threshold: it takes their side. A plateau at the
    // threshold spans at least two nodes.
    for index in 1..n.saturating_sub(1) {
        if signs[index] == 0
            && !path.jump[index - 1]
            && !path.jump[index]
            && signs[index - 1] != 0
            && signs[index - 1] == signs[index + 1]
        {
            signs[index] = signs[index - 1];
        }
    }
    for index in 0..n.saturating_sub(1) {
        if path.jump[index] {
            continue;
        }
        let (t0, y0) = path.points[index];
        let (t1, y1) = path.points[index + 1];
        let (s0, s1) = (signs[index], signs[index + 1]);
        match (s0, s1) {
            (1, 1) => push(t0, t1, interior, interior),
            (-1, -1) => {}
            (0, 0) => {
                if counts_flat {
                    push(t0, t1, interior, interior)
                }
            }
            (nonzero, 0) => {
                let c = solver.flat_boundary((t0, y0), (t1, y1))?;
                if nonzero == 1 {
                    push(t0, c, interior, Edge::Flat);
                }
                if counts_flat {
                    push(c, t1, Edge::Flat, interior);
                }
            }
            (0, nonzero) => {
                let c = solver.flat_boundary((t1, y1), (t0, y0))?;
                if counts_flat {
                    push(t0, c, interior, Edge::Flat);
                }
                if nonzero == 1 {
                    push(c, t1, Edge::Flat, interior);
                }
            }
            (-1, 1) => {
                let c = solver.crossing((t0, y0 - threshold), (t1, y1 - threshold))?;
                push(c, t1, Edge::Root { bracket: (t0, t1) }, interior);
            }
            (1, -1) => {
                let c = solver.crossing((t0, y0 - threshold), (t1, y1 - threshold))?;
                push(t0, c, interior, Edge::Root { bracket: (t0, t1) });
            }
            _ => unreachable!("sign_of returns -1, 0 or 1"),
        }
    }
    // A single-point path holds or not; it has no positive-length truth either way.
    let mut merged: Vec<TruthInterval> = Vec::new();
    for interval in raw {
        match merged.last_mut() {
            Some(last) if interval.start <= last.end => {
                if interval.end >= last.end {
                    last.end = interval.end;
                    last.end_edge = interval.end_edge;
                }
            }
            _ => merged.push(interval),
        }
    }
    let (first, last) = match (path.points.first(), path.points.last()) {
        (Some(first), Some(last)) => (first.0, last.0),
        _ => return Ok((Vec::new(), 0)),
    };
    let mut measure_zero = 0;
    let mut intervals = Vec::new();
    for mut interval in merged {
        if interval.length() <= 0.0 {
            measure_zero += 1;
            continue;
        }
        if interval.start_edge == interior {
            interval.start_edge = if interval.start == first {
                Edge::DomainStart
            } else {
                Edge::Jump
            };
        }
        if interval.end_edge == interior {
            interval.end_edge = if interval.end == last {
                Edge::DomainEnd
            } else {
                Edge::Jump
            };
        }
        intervals.push(interval);
    }
    Ok((
        intervals,
        tangential_contacts(path, threshold, snap) + measure_zero,
    ))
}

/// Where `y <comparison> threshold` holds on `sampler`'s partition, on a grid of spacing at most
/// `spacing`; `None` when the series is not finite there.
pub(crate) fn truth(
    sampler: &mut dyn Sampler,
    comparison: Comparison,
    threshold: f64,
    numerics: &NumericsPolicy,
    spacing: Option<f64>,
) -> Result<Option<Truth>> {
    let mut converged = true;
    let resolution = primitives::resolution(sampler.segments(), spacing);
    let Some(path) = path(sampler, numerics, spacing, &mut converged)? else {
        return Ok(None);
    };
    let snap = snap_of(&path, numerics);
    let (intervals, tangential) = path_truth(
        &path,
        comparison,
        threshold,
        snap,
        &mut SamplerPieces {
            sampler,
            threshold,
            numerics,
        },
    )?;
    Ok(Some(Truth {
        intervals,
        tangential,
        resolution,
        converged,
    }))
}

/// Every crossing of `threshold` in `direction` on `sampler`'s partition, with the path's
/// tangential contacts and resolution; `None` when the series is not finite.
/// The crossings of a threshold in one direction, with what the search saw.
pub(crate) struct DirectedCrossings {
    pub crossings: Vec<Crossing>,
    pub tangential: usize,
    pub resolution: f64,
    pub converged: bool,
}

pub(crate) fn directed_crossings(
    sampler: &mut dyn Sampler,
    threshold: f64,
    direction: CrossingDirection,
    numerics: &NumericsPolicy,
) -> Result<Option<DirectedCrossings>> {
    let mut converged = true;
    let resolution = primitives::resolution(sampler.segments(), None);
    let Some(path) = path(sampler, numerics, None, &mut converged)? else {
        return Ok(None);
    };
    let snap = snap_of(&path, numerics);
    let contacts = tangential_contacts(&path, threshold, snap);
    let found = crossings(
        &path,
        threshold,
        snap,
        &mut SamplerPieces {
            sampler,
            threshold,
            numerics,
        },
    )?;
    Ok(Some(DirectedCrossings {
        crossings: found
            .into_iter()
            .filter(|crossing| matches_direction(crossing.rising, direction))
            .collect(),
        tangential: contacts,
        resolution,
        converged,
    }))
}

pub(crate) fn matches_direction(rising: bool, direction: CrossingDirection) -> bool {
    match direction {
        CrossingDirection::Rising => rising,
        CrossingDirection::Falling => !rising,
        CrossingDirection::Either => true,
    }
}

// ---------------------------------------------------------------------------------------------
// Event times
// ---------------------------------------------------------------------------------------------

/// The first event of `truth` (whose domain is `[origin, horizon]`) as an observation in time
/// since `origin`, and the interval it starts (for a differentiability certificate).
pub(crate) fn first_event(
    truth: &Truth,
    origin: f64,
    horizon: f64,
    sustained_for: Option<f64>,
    prevalent: PrevalentConvention,
) -> (EventTimeObservation, Option<TruthInterval>) {
    let long_enough = |interval: &TruthInterval| {
        sustained_for.is_none_or(|duration| interval.length() >= duration)
    };
    for interval in &truth.intervals {
        if !long_enough(interval) {
            continue;
        }
        if interval.start_edge == Edge::DomainStart {
            return match prevalent {
                PrevalentConvention::AlreadyMet => {
                    (EventTimeObservation::AlreadyMetAtStart, Some(*interval))
                }
                PrevalentConvention::CountAsIncident => (
                    EventTimeObservation::ExactEvent { time: 0.0 },
                    Some(*interval),
                ),
            };
        }
        return (
            EventTimeObservation::ExactEvent {
                time: interval.start - origin,
            },
            Some(*interval),
        );
    }
    // No event: a sustained one starting after `horizon - sustained_for` could not be confirmed.
    let censored_at = (horizon - sustained_for.unwrap_or(0.0)).max(origin);
    (
        EventTimeObservation::RightCensored {
            time: censored_at - origin,
        },
        None,
    )
}

/// `min(T, censoring time)` of an observation, `None` when it is not determined.
pub(crate) fn restricted(observation: &EventTimeObservation) -> Option<f64> {
    match observation {
        EventTimeObservation::ExactEvent { time }
        | EventTimeObservation::DetectedAtVisit { time }
        | EventTimeObservation::Interpolated { time }
        | EventTimeObservation::RightCensored { time } => Some(*time),
        EventTimeObservation::AlreadyMetAtStart => Some(0.0),
        EventTimeObservation::IntervalCensored { .. }
        | EventTimeObservation::LeftCensored { .. } => None,
    }
}

/// The key a population summary counts an observation by.
pub(crate) fn observation_key(observation: &EventTimeObservation) -> &'static str {
    match observation {
        EventTimeObservation::ExactEvent { .. } => "exact_event",
        EventTimeObservation::DetectedAtVisit { .. } => "detected_at_visit",
        EventTimeObservation::Interpolated { .. } => "interpolated",
        EventTimeObservation::IntervalCensored { .. } => "interval_censored",
        EventTimeObservation::RightCensored { .. } => "right_censored",
        EventTimeObservation::AlreadyMetAtStart => "already_met_at_start",
        EventTimeObservation::LeftCensored { .. } => "left_censored",
    }
}

// ---------------------------------------------------------------------------------------------
// Episodes
// ---------------------------------------------------------------------------------------------

/// A raw episode before the dwell and refractory rules.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawEpisode {
    pub start: f64,
    pub end: f64,
    pub time_in_condition: f64,
    pub prevalent: bool,
    pub ongoing_at_end: bool,
}

/// Raw episodes: each persistence interval that contains an entry, from its first entry to its
/// end (an entry interval always lies inside a persistence interval, since the exit threshold is
/// on the condition's false side).
pub(crate) fn raw_episodes(
    entry: &[TruthInterval],
    persistence: &[TruthInterval],
) -> Vec<RawEpisode> {
    let mut out = Vec::new();
    for keep in persistence {
        let first = entry
            .iter()
            .find(|interval| interval.start >= keep.start && interval.start <= keep.end);
        if let Some(first) = first {
            out.push(RawEpisode {
                start: first.start,
                end: keep.end,
                time_in_condition: keep.end - first.start,
                prevalent: first.start_edge == Edge::DomainStart,
                ongoing_at_end: keep.end_edge == Edge::DomainEnd,
            });
        }
    }
    out
}

/// Applies `minimum_dwell` then `refractory` to raw episodes.
pub(crate) fn delimit(
    raw: Vec<RawEpisode>,
    events: Option<&EventDefinition>,
    prevalent: PrevalentConvention,
) -> Vec<Episode> {
    let dwell = events.and_then(|e| e.minimum_dwell);
    let refractory = events.and_then(|e| e.refractory.as_ref());
    let mut out: Vec<Episode> = Vec::new();
    for episode in raw {
        let span = episode.end - episode.start;
        let short = dwell.is_some_and(|d| span < d);
        if short && !episode.ongoing_at_end {
            continue;
        }
        let unconfirmed = short && episode.ongoing_at_end;
        if let (Some(rule), Some(last)) = (
            refractory,
            out.iter_mut().rev().find(|e| e.counted || e.prevalent),
        ) {
            let since = match rule.from {
                RefractoryAnchor::Entry => episode.start - last.start,
                RefractoryAnchor::Exit => episode.start - last.end,
            };
            if since < rule.duration {
                last.end = episode.end;
                last.span = last.end - last.start;
                last.time_in_condition += episode.time_in_condition;
                last.ongoing_at_end = episode.ongoing_at_end;
                last.merged += 1;
                continue;
            }
        }
        let counted =
            !unconfirmed && !(episode.prevalent && prevalent == PrevalentConvention::AlreadyMet);
        out.push(Episode {
            start: episode.start,
            end: episode.end,
            span,
            time_in_condition: episode.time_in_condition,
            prevalent: episode.prevalent,
            ongoing_at_end: episode.ongoing_at_end,
            counted,
            merged: 0,
        });
    }
    out
}

/// The validated exit threshold of an event definition.
pub(crate) fn exit_threshold(
    comparison: Comparison,
    threshold: f64,
    events: Option<&EventDefinition>,
    id: &str,
) -> Result<f64> {
    let exit = events.and_then(|e| e.exit_threshold).unwrap_or(threshold);
    let valid = if comparison.is_above() {
        exit <= threshold
    } else {
        exit >= threshold
    };
    if !exit.is_finite() || !valid {
        return Err(MantraError::Validation(format!(
            "metric {id}: exit_threshold {exit} must lie on the condition's false side of the \
             threshold {threshold} (hysteresis keeps an episode going, it cannot end it early)"
        )));
    }
    Ok(exit)
}

// ---------------------------------------------------------------------------------------------
// Slopes
// ---------------------------------------------------------------------------------------------

const RICHARDSON_LEVELS: usize = 10;

/// The one-sided derivative of `sampler` at `(time, side)` inside `segment`, by a Richardson
/// table over halving one-sided differences: `(estimate, error estimate)`.
pub(crate) fn one_sided_slope(
    sampler: &mut dyn Sampler,
    segment: &Segment,
    time: f64,
    side: AnalysisProbeSide,
) -> Result<(f64, f64)> {
    let (room, sign) = match side {
        AnalysisProbeSide::After => (segment.end - time, 1.0),
        AnalysisProbeSide::Before => (time - segment.start, -1.0),
    };
    if room <= 0.0 {
        return Err(MantraError::Validation(format!(
            "no positive-length segment on the requested side of t={time}"
        )));
    }
    let h0 = 0.25 * room;
    let mut points = vec![(time, side)];
    for level in 0..=RICHARDSON_LEVELS {
        let h = h0 / f64::from(1u32 << level);
        points.push((time + sign * h, AnalysisProbeSide::After));
    }
    let values = sampler.eval(&points)?;
    let y0 = values[0];
    let mut table: Vec<Vec<f64>> = Vec::new();
    let mut best = (f64::NAN, f64::INFINITY);
    for level in 0..=RICHARDSON_LEVELS {
        let h = h0 / f64::from(1u32 << level);
        let mut row = vec![(values[level + 1] - y0) / (sign * h)];
        for j in 1..=level {
            let factor = f64::from(1u32 << j) - 1.0;
            let extrapolated = row[j - 1] + (row[j - 1] - table[level - 1][j - 1]) / factor;
            row.push(extrapolated);
        }
        if level > 0 {
            let error = (row[level] - table[level - 1][level - 1]).abs();
            if error < best.1 {
                best = (row[level], error);
            }
        }
        table.push(row);
    }
    Ok(best)
}

/// The one-sided time derivative of an inner sampler as a sampler: the right derivative inside
/// a segment and the left one at its right end.
pub(crate) struct Derivative<'a> {
    pub inner: &'a mut dyn Sampler,
    pub segments: Vec<Segment>,
    pub errors: Vec<f64>,
}

impl Sampler for Derivative<'_> {
    fn segments(&self) -> &[Segment] {
        &self.segments
    }
    fn eval(&mut self, points: &[(f64, AnalysisProbeSide)]) -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(points.len());
        for &(time, side) in points {
            let segment = self
                .segments
                .iter()
                .filter(|segment| segment.length() > 0.0)
                .find(|segment| time >= segment.start && time <= segment.end)
                .copied()
                .ok_or_else(|| {
                    MantraError::Numerical(format!("t={time} is outside every segment"))
                })?;
            let side = if time >= segment.end {
                AnalysisProbeSide::Before
            } else if time <= segment.start {
                AnalysisProbeSide::After
            } else {
                side
            };
            let (slope, error) = one_sided_slope(self.inner, &segment, time, side)?;
            self.errors.push(error);
            out.push(slope);
        }
        Ok(out)
    }
    fn evaluations(&self) -> usize {
        self.inner.evaluations()
    }
}

// ---------------------------------------------------------------------------------------------
// Sampled schedules
// ---------------------------------------------------------------------------------------------

/// A visit's condition state.
pub(crate) fn visit_state(value: &Bounded, comparison: Comparison, c: f64) -> IndicatorState {
    let all = match comparison {
        Comparison::GreaterThan => value.lo > c || (value.lo == c && value.lo_open),
        Comparison::GreaterThanOrEqual => value.lo >= c,
        Comparison::LessThan => value.hi < c || (value.hi == c && value.hi_open),
        Comparison::LessThanOrEqual => value.hi <= c,
    };
    let none = match comparison {
        Comparison::GreaterThan => value.hi <= c,
        Comparison::GreaterThanOrEqual => value.hi < c || (value.hi == c && value.hi_open),
        Comparison::LessThan => value.lo >= c,
        Comparison::LessThanOrEqual => value.lo > c || (value.lo == c && value.lo_open),
    };
    if all {
        IndicatorState::True
    } else if none {
        IndicatorState::False
    } else {
        IndicatorState::Unknown
    }
}

/// The linear interpolant's crossing time of `c` between two known visits.
fn interpolated_crossing(t0: f64, y0: f64, t1: f64, y1: f64, c: f64) -> f64 {
    if y1 == y0 {
        t1
    } else {
        t0 + (t1 - t0) * (c - y0) / (y1 - y0)
    }
}

/// The sampled time-to-condition: `visits` are `(time, value)` from the origin visit to the
/// horizon visit inclusive.
pub(crate) fn sampled_first_event(
    visits: &[(f64, Bounded)],
    comparison: Comparison,
    c: f64,
    sustained_for: Option<f64>,
    prevalent: PrevalentConvention,
    detection: Detection,
) -> std::result::Result<EventTimeObservation, MetricStatus> {
    let origin = visits[0].0;
    let states: Vec<IndicatorState> = visits
        .iter()
        .map(|(_, value)| visit_state(value, comparison, c))
        .collect();
    // Whether the condition holds from visit `j` for `sustained_for`: every visit up to the first
    // one at least that far away holds (unknown makes it undecidable).
    let sustained_from = |j: usize| -> Option<std::result::Result<bool, MetricStatus>> {
        let Some(duration) = sustained_for else {
            return Some(Ok(true));
        };
        let target = visits[j].0 + duration;
        let mut k = j;
        loop {
            match states[k] {
                IndicatorState::False => return Some(Ok(false)),
                IndicatorState::Unknown => return Some(Err(MetricStatus::Indeterminate)),
                IndicatorState::True => {}
            }
            if visits[k].0 >= target {
                return Some(Ok(true));
            }
            k += 1;
            if k >= visits.len() {
                // Not confirmable within follow-up.
                return None;
            }
        }
    };
    let last_known_false = |upto: usize| -> Option<usize> {
        (0..upto)
            .rev()
            .find(|&k| states[k] == IndicatorState::False)
    };
    for j in 0..visits.len() {
        if states[j] != IndicatorState::True {
            continue;
        }
        match sustained_from(j) {
            None => break,
            Some(Err(status)) => return Err(status),
            Some(Ok(false)) => continue,
            Some(Ok(true)) => {}
        }
        if j == 0 {
            return Ok(match prevalent {
                PrevalentConvention::AlreadyMet => EventTimeObservation::AlreadyMetAtStart,
                PrevalentConvention::CountAsIncident => {
                    EventTimeObservation::DetectedAtVisit { time: 0.0 }
                }
            });
        }
        let Some(previous_false) = last_known_false(j) else {
            // Every earlier visit, the origin included, is unknown.
            return Ok(EventTimeObservation::LeftCensored {
                upper: visits[j].0 - origin,
            });
        };
        let gap_unknown = previous_false + 1 < j;
        return Ok(match detection {
            Detection::Interval => EventTimeObservation::IntervalCensored {
                lower: visits[previous_false].0 - origin,
                upper: visits[j].0 - origin,
            },
            _ if gap_unknown => EventTimeObservation::IntervalCensored {
                lower: visits[previous_false].0 - origin,
                upper: visits[j].0 - origin,
            },
            Detection::VisitTime | Detection::Exact => EventTimeObservation::DetectedAtVisit {
                time: visits[j].0 - origin,
            },
            Detection::LinearInterpolation => {
                match (visits[j - 1].1.value(), visits[j].1.value()) {
                    (Some(y0), Some(y1)) => EventTimeObservation::Interpolated {
                        time: interpolated_crossing(visits[j - 1].0, y0, visits[j].0, y1, c)
                            - origin,
                    },
                    _ => EventTimeObservation::IntervalCensored {
                        lower: visits[previous_false].0 - origin,
                        upper: visits[j].0 - origin,
                    },
                }
            }
        });
    }
    if states[0] == IndicatorState::Unknown && !states.contains(&IndicatorState::True) {
        // Whether the condition already held at the origin is unknown.
        return Err(MetricStatus::Indeterminate);
    }
    // No event: follow-up ends at the last visit known not to qualify (a sustained start must
    // still be confirmable by the last visit).
    let last_false = last_known_false(visits.len()).unwrap_or(0);
    let horizon = visits[visits.len() - 1].0;
    let censored_at = match sustained_for {
        Some(duration) => visits[last_false].0.min(horizon - duration).max(origin),
        None => visits[last_false].0,
    };
    Ok(EventTimeObservation::RightCensored {
        time: censored_at - origin,
    })
}

/// Raw sampled episodes: an entry is a visit at which the condition holds after one at which it
/// did not (or the first visit); the episode lasts while the persistence condition holds at the
/// following visits and ends at the first visit at which it does not (or the last visit). Times
/// are visit times, or the interpolant's crossings under `linear_interpolation`.
pub(crate) fn sampled_raw_episodes(
    visits: &[(f64, Bounded)],
    comparison: Comparison,
    c: f64,
    exit: f64,
    detection: Detection,
) -> std::result::Result<Vec<RawEpisode>, MetricStatus> {
    let entry: Vec<IndicatorState> = visits
        .iter()
        .map(|(_, v)| visit_state(v, comparison, c))
        .collect();
    let keep: Vec<IndicatorState> = visits
        .iter()
        .map(|(_, v)| visit_state(v, comparison, exit))
        .collect();
    if entry.contains(&IndicatorState::Unknown) || keep.contains(&IndicatorState::Unknown) {
        return Err(MetricStatus::Indeterminate);
    }
    let interpolate = detection == Detection::LinearInterpolation;
    let crossing = |k: usize, level: f64| -> f64 {
        match (visits[k - 1].1.value(), visits[k].1.value()) {
            (Some(y0), Some(y1)) if interpolate => {
                interpolated_crossing(visits[k - 1].0, y0, visits[k].0, y1, level)
            }
            _ => visits[k].0,
        }
    };
    let last = visits.len() - 1;
    let mut out = Vec::new();
    let mut k = 0;
    while k <= last {
        if entry[k] != IndicatorState::True {
            k += 1;
            continue;
        }
        let start = if k == 0 { visits[0].0 } else { crossing(k, c) };
        let mut m = k + 1;
        while m <= last && keep[m] == IndicatorState::True {
            m += 1;
        }
        let (end, ongoing) = if m > last {
            (visits[last].0, true)
        } else {
            (crossing(m, exit), false)
        };
        out.push(RawEpisode {
            start,
            end,
            time_in_condition: end - start,
            prevalent: k == 0,
            ongoing_at_end: ongoing,
        });
        k = m;
    }
    Ok(out)
}

/// Visit-to-visit crossings of `threshold` (linear-interpolant times).
pub(crate) fn sampled_crossings(
    samples: &[(f64, f64)],
    threshold: f64,
    direction: CrossingDirection,
    numerics: &NumericsPolicy,
) -> Vec<Crossing> {
    let path = Path {
        points: samples.to_vec(),
        jump: vec![false; samples.len().saturating_sub(1)],
    };
    let scale = samples.iter().fold(0.0_f64, |m, s| m.max(s.1.abs()));
    let snap = tolerance(numerics, scale);
    crossings(&path, threshold, snap, &mut LinearPieces)
        .expect("linear interpolation cannot fail")
        .into_iter()
        .filter(|crossing| matches_direction(crossing.rising, direction))
        .collect()
}

/// The truth intervals of the linear interpolant through known samples.
pub(crate) fn sampled_truth(
    samples: &[(f64, f64)],
    comparison: Comparison,
    threshold: f64,
    numerics: &NumericsPolicy,
) -> Vec<TruthInterval> {
    let path = Path {
        points: samples.to_vec(),
        jump: vec![false; samples.len().saturating_sub(1)],
    };
    let scale = samples.iter().fold(0.0_f64, |m, s| m.max(s.1.abs()));
    let snap = tolerance(numerics, scale);
    path_truth(&path, comparison, threshold, snap, &mut LinearPieces)
        .expect("linear interpolation cannot fail")
        .0
}

/// `integral max(sign (y - c), 0)` of the linear interpolant through known samples.
pub(crate) fn sampled_burden(samples: &[(f64, f64)], threshold: f64, sign: f64) -> f64 {
    let mut total = 0.0;
    for pair in samples.windows(2) {
        let (t0, y0) = (pair[0].0, sign * (pair[0].1 - threshold));
        let (t1, y1) = (pair[1].0, sign * (pair[1].1 - threshold));
        let dt = t1 - t0;
        total += if y0 >= 0.0 && y1 >= 0.0 {
            0.5 * (y0 + y1) * dt
        } else if y0 <= 0.0 && y1 <= 0.0 {
            0.0
        } else {
            // One end is positive: the triangle on the positive side of the root.
            let positive = y0.max(y1);
            let fraction = positive / (y0 - y1).abs();
            0.5 * positive * fraction * dt
        };
    }
    total
}

#[cfg(test)]
mod tests;
