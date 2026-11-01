//! Declared derived series (issue #255): closed transforms of the endpoint trajectory — a change
//! from an explicit reference, a cumulative or trailing moving time average — evaluated per
//! realisation and reduced by the same primitives as the trajectory itself.
//!
//! # One evaluation per realisation
//!
//! A realisation's series live in one [`SeriesBank`]: slot 0 is the endpoint trajectory itself
//! and slot `k + 1` the request's `series[k]`, whose source is an earlier slot. Every slot
//! memoises its values by `(time, side)`, so several metrics reading the same series share one
//! evaluation, and a baseline and its follow-up are read from the same trajectory execution.
//!
//! # Averages
//!
//! A moving or cumulative average at a batch of times is read off the prefix sums of *one*
//! adaptive integral ([`primitives::integral_parts`]) of the source over the partition at every
//! window edge and every source kink — the integral `time_weighted_average` uses, never a second
//! quadrature definition. Its value agrees with integrating each window on its own to the
//! integral's tolerance (a parity test holds the two together).
//!
//! # Domains and kinks
//!
//! A series is defined on a domain inside the trajectory window: the window for a change, from
//! the origin for a cumulative average, and from `window.start + width` for a moving average under
//! `non_evaluable`. Its partition adds its own kinks to its source's: a step reference's change
//! times (jumps of the series), and `kink + width` for a moving average (where a jump leaves the
//! trailing window).

use std::collections::HashMap;

use crate::derived_metrics::primitives::{self, Sampler, Segment};
use crate::derived_metrics::probe::AnalysisProbeSide;
use crate::derived_metrics::report::MetricStatus;
use crate::derived_metrics::request::{
    ChangeDirection, EventSide, IncompleteWindowPolicy, NumericsPolicy, ReferenceSpec,
    SampleInterpolation, SeriesSpec, SeriesTransform,
};
use mantra_data::{EventKind, SeriesValue, SubjectEvents};
use mantra_types::{MantraError, Result};

pub(crate) fn side_of(side: Option<EventSide>) -> Option<AnalysisProbeSide> {
    side.map(|side| match side {
        EventSide::Before => AnalysisProbeSide::Before,
        EventSide::After => AnalysisProbeSide::After,
    })
}

fn side_rank(side: AnalysisProbeSide) -> u8 {
    match side {
        AnalysisProbeSide::Before => 0,
        AnalysisProbeSide::After => 1,
    }
}

// ---------------------------------------------------------------------------------------------
// References
// ---------------------------------------------------------------------------------------------

/// A resolved per-realisation reference.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Reference {
    /// A value read once (a trajectory value, an observed sample, a declared covariate) or the
    /// status that says why there is none.
    Constant(std::result::Result<f64, MetricStatus>),
    /// A declared event series: `(record time, value)` in time order, `None` for a declared
    /// missing state.
    Step(Vec<(f64, Option<f64>)>),
}

impl Reference {
    /// The reference governing `(time, side)`: the latest record strictly before `time`, or at it
    /// when reading `after`.
    pub(crate) fn at(
        &self,
        time: f64,
        side: AnalysisProbeSide,
    ) -> std::result::Result<f64, MetricStatus> {
        match self {
            Self::Constant(value) => *value,
            Self::Step(records) => {
                let governing = records
                    .iter()
                    .rev()
                    .find(|(at, _)| match side {
                        AnalysisProbeSide::Before => *at < time,
                        AnalysisProbeSide::After => *at <= time,
                    })
                    .map(|record| record.1);
                match governing {
                    Some(Some(value)) if value.is_finite() => Ok(value),
                    Some(Some(_)) => Err(MetricStatus::ReferenceNonFinite),
                    _ => Err(MetricStatus::ReferenceMissing),
                }
            }
        }
    }

    /// The times at which the reference changes (the series' own jumps).
    fn change_times(&self) -> Vec<f64> {
        match self {
            Self::Constant(_) => Vec::new(),
            Self::Step(records) => records.iter().map(|record| record.0).collect(),
        }
    }

    /// The first status a reading on `[start, end]` would meet, if any.
    fn status_over(&self, start: f64, end: f64, ratio: bool) -> Option<MetricStatus> {
        let check = |value: std::result::Result<f64, MetricStatus>| match value {
            Err(status) => Some(status),
            Ok(value) if !value.is_finite() => Some(MetricStatus::ReferenceNonFinite),
            Ok(value) if ratio && value == 0.0 => Some(MetricStatus::ReferenceZero),
            Ok(_) => None,
        };
        match self {
            Self::Constant(value) => check(*value),
            Self::Step(records) => {
                let mut status = check(self.at(start, AnalysisProbeSide::After));
                for &(at, _) in records {
                    if status.is_some() {
                        break;
                    }
                    if at > start && at <= end {
                        status = check(self.at(at, AnalysisProbeSide::After));
                    }
                }
                status
            }
        }
    }
}

/// A declared numeric covariate's value for this subject, or the status saying it has none.
pub(crate) fn declared_covariate(
    scenario: &SubjectEvents,
    id: &str,
) -> Result<std::result::Result<f64, MetricStatus>> {
    for record in &scenario.events {
        if let EventKind::CovariateValue {
            covariate, value, ..
        } = &record.event
        {
            if covariate == id {
                return match value {
                    Some(SeriesValue::Number(value)) => Ok(if value.is_finite() {
                        Ok(*value)
                    } else {
                        Err(MetricStatus::ReferenceNonFinite)
                    }),
                    Some(SeriesValue::Level(_)) => Err(MantraError::Validation(format!(
                        "declared covariate `{id}` is categorical; a reference must be numeric"
                    ))),
                    None => Ok(Err(MetricStatus::ReferenceMissing)),
                };
            }
        }
    }
    Ok(Err(MetricStatus::ReferenceMissing))
}

/// A declared numeric event series as a step function.
pub(crate) fn declared_series(scenario: &SubjectEvents, id: &str) -> Result<Reference> {
    let mut records = Vec::new();
    for record in &scenario.events {
        if let EventKind::SeriesEvent { series, value, .. } = &record.event {
            if series == id {
                let value = match value {
                    Some(SeriesValue::Number(value)) => Some(*value),
                    Some(SeriesValue::Level(_)) => {
                        return Err(MantraError::Validation(format!(
                            "declared series `{id}` is categorical; a reference must be numeric"
                        )))
                    }
                    None => None,
                };
                records.push((record.time, value));
            }
        }
    }
    Ok(Reference::Step(records))
}

/// `f(y, r)` for a change transform.
pub(crate) fn change(transform: &SeriesTransform, y: f64, r: f64) -> f64 {
    let signed = |direction: ChangeDirection| match direction {
        ChangeDirection::Increase => y - r,
        ChangeDirection::Decrease => r - y,
    };
    match transform {
        SeriesTransform::AbsoluteChangeFromReference { direction, .. } => signed(*direction),
        SeriesTransform::RelativeChangeFromReference { direction, .. } => signed(*direction) / r,
        SeriesTransform::PercentChangeFromReference { direction, .. } => {
            100.0 * signed(*direction) / r
        }
        _ => unreachable!("change() is only called for change transforms"),
    }
}

/// Whether a change transform divides by its reference.
pub(crate) fn is_ratio(transform: &SeriesTransform) -> bool {
    matches!(
        transform,
        SeriesTransform::RelativeChangeFromReference { .. }
            | SeriesTransform::PercentChangeFromReference { .. }
    )
}

/// Whether `f(y, r)` increases with `y` (a decrease from a positive reference does not).
pub(crate) fn increasing_in_value(transform: &SeriesTransform, r: f64) -> bool {
    let direction = match transform {
        SeriesTransform::AbsoluteChangeFromReference { direction, .. }
        | SeriesTransform::RelativeChangeFromReference { direction, .. }
        | SeriesTransform::PercentChangeFromReference { direction, .. } => *direction,
        _ => return true,
    };
    let up = direction == ChangeDirection::Increase;
    if is_ratio(transform) && r < 0.0 {
        !up
    } else {
        up
    }
}

// ---------------------------------------------------------------------------------------------
// Segment partitions
// ---------------------------------------------------------------------------------------------

/// `segments` split at every point of `extra` strictly inside a positive-length segment; the new
/// interior edges read `before` on the left piece and `after` on the right one.
pub(crate) fn split_segments(segments: &[Segment], extra: &[f64]) -> Vec<Segment> {
    let mut out = Vec::new();
    for segment in segments {
        if segment.length() <= 0.0 {
            out.push(*segment);
            continue;
        }
        let mut cuts: Vec<f64> = extra
            .iter()
            .copied()
            .filter(|&t| t > segment.start && t < segment.end)
            .collect();
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        let mut left = (segment.start, segment.left);
        for cut in cuts {
            out.push(Segment {
                start: left.0,
                end: cut,
                left: left.1,
                right: AnalysisProbeSide::Before,
            });
            left = (cut, AnalysisProbeSide::After);
        }
        out.push(Segment {
            start: left.0,
            end: segment.end,
            left: left.1,
            right: segment.right,
        });
    }
    out
}

/// `segments` restricted to `[start, end]`; a segment cut short reads `after` at a new start and
/// `before` at a new end.
pub(crate) fn clip_segments(segments: &[Segment], start: f64, end: f64) -> Vec<Segment> {
    let mut out = Vec::new();
    if start > end {
        return out;
    }
    for segment in segments {
        if segment.length() <= 0.0 {
            if segment.start >= start && segment.start <= end {
                out.push(*segment);
            }
            continue;
        }
        let lo = segment.start.max(start);
        let hi = segment.end.min(end);
        // A segment that only touches the domain at one point is covered by its neighbour (a
        // single-point domain has no positive-length reduction and stays empty).
        if hi <= lo {
            continue;
        }
        out.push(Segment {
            start: lo,
            end: hi,
            left: if lo == segment.start {
                segment.left
            } else {
                AnalysisProbeSide::After
            },
            right: if hi == segment.end {
                segment.right
            } else {
                AnalysisProbeSide::Before
            },
        });
    }
    out
}

fn sorted_unique(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values.dedup();
    values
}

// ---------------------------------------------------------------------------------------------
// Continuous series
// ---------------------------------------------------------------------------------------------

/// One slot of a realisation's [`SeriesBank`].
pub(crate) struct ContinuousSeries {
    pub id: String,
    /// The source slot (`None` for slot 0, the endpoint trajectory).
    pub source: Option<usize>,
    /// `None` for slot 0.
    pub transform: Option<SeriesTransform>,
    pub reference: Option<Reference>,
    /// The part of the window the series is defined on.
    pub domain: (f64, f64),
    pub segments: Vec<Segment>,
    /// Times at which the series may jump (a reading there needs an event side).
    pub jumps: Vec<f64>,
    /// Every partition point of the series inside its domain (jumps and kinks).
    pub kinks: Vec<f64>,
    /// Where the source becomes available (the start of a moving window may not precede it).
    pub available_from: f64,
    memo: HashMap<(u64, u8), f64>,
    errors: HashMap<(u64, u8), f64>,
}

impl ContinuousSeries {
    /// Whether a moving average at `time` is read over a shortened window.
    pub(crate) fn shortened_at(&self, time: f64) -> bool {
        matches!(
            self.transform,
            Some(SeriesTransform::MovingTimeAverage {
                width,
                incomplete_window: IncompleteWindowPolicy::ShortenAndReport,
                ..
            }) if time - width < self.available_from
        )
    }

    /// The error estimate of an average at `(time, side)`, when it was evaluated.
    pub(crate) fn error_at(&self, time: f64, side: AnalysisProbeSide) -> Option<f64> {
        self.errors.get(&(time.to_bits(), side_rank(side))).copied()
    }
}

/// The derived series of one realisation, slot 0 being the endpoint trajectory.
pub(crate) struct SeriesBank {
    pub slots: Vec<ContinuousSeries>,
    /// Every discontinuity of the base trajectory (all times, not only the window's).
    pub base_cuts: Vec<f64>,
}

impl SeriesBank {
    /// Builds the bank for one realisation, resolving every reference (a trajectory-value
    /// reference is read from its source here, once).
    pub(crate) fn build(
        specs: &[SeriesSpec],
        base: &mut dyn Sampler,
        window: (f64, f64),
        base_cuts: &[f64],
        scenario: &SubjectEvents,
        numerics: &NumericsPolicy,
    ) -> Result<Self> {
        let inside: Vec<f64> = base_cuts
            .iter()
            .copied()
            .filter(|&t| t >= window.0 && t <= window.1)
            .collect();
        let mut bank = Self {
            slots: vec![ContinuousSeries {
                id: String::new(),
                source: None,
                transform: None,
                reference: None,
                domain: window,
                segments: base.segments().to_vec(),
                jumps: inside.clone(),
                kinks: inside,
                available_from: window.0,
                memo: HashMap::new(),
                errors: HashMap::new(),
            }],
            base_cuts: base_cuts.to_vec(),
        };
        for spec in specs {
            let source = match &spec.source {
                None => 0,
                Some(id) => bank.slot_of(Some(id))?,
            };
            let slot = bank.derive(spec, source, base, scenario, numerics)?;
            bank.slots.push(slot);
        }
        Ok(bank)
    }

    /// The slot of a declared series id (`None` is the endpoint trajectory).
    pub(crate) fn slot_of(&self, id: Option<&String>) -> Result<usize> {
        match id {
            None => Ok(0),
            Some(id) => self
                .slots
                .iter()
                .position(|slot| slot.source.is_some() && &slot.id == id)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "series `{id}` is not declared before it is used"
                    ))
                }),
        }
    }

    fn derive(
        &mut self,
        spec: &SeriesSpec,
        source: usize,
        base: &mut dyn Sampler,
        scenario: &SubjectEvents,
        numerics: &NumericsPolicy,
    ) -> Result<ContinuousSeries> {
        let src = &self.slots[source];
        let (src_domain, src_segments, src_jumps, src_kinks) = (
            src.domain,
            src.segments.clone(),
            src.jumps.clone(),
            src.kinks.clone(),
        );
        let mut reference = None;
        let (domain, segments, jumps, kinks, available_from) = match &spec.transform {
            SeriesTransform::AbsoluteChangeFromReference { reference: r, .. }
            | SeriesTransform::RelativeChangeFromReference { reference: r, .. }
            | SeriesTransform::PercentChangeFromReference { reference: r, .. } => {
                let resolved =
                    self.resolve_reference(&spec.id, source, r, base, scenario, numerics)?;
                let changes: Vec<f64> = resolved
                    .change_times()
                    .into_iter()
                    .filter(|&t| t > src_domain.0 && t < src_domain.1)
                    .collect();
                reference = Some(resolved);
                let mut jumps = src_jumps.clone();
                jumps.extend(changes.iter().copied());
                let mut kinks = src_kinks.clone();
                kinks.extend(changes.iter().copied());
                (
                    src_domain,
                    split_segments(&src_segments, &changes),
                    sorted_unique(jumps),
                    sorted_unique(kinks),
                    src_domain.0,
                )
            }
            SeriesTransform::CumulativeTimeAverage { origin } => {
                if !origin.is_finite() || *origin < src_domain.0 || *origin > src_domain.1 {
                    return Err(MantraError::Validation(format!(
                        "series `{}`: the cumulative-average origin t={origin} is outside its \
                         source's domain [{}, {}]",
                        spec.id, src_domain.0, src_domain.1
                    )));
                }
                let domain = (*origin, src_domain.1);
                let kinks: Vec<f64> = src_kinks
                    .iter()
                    .copied()
                    .filter(|&t| t >= domain.0 && t <= domain.1)
                    .collect();
                (
                    domain,
                    clip_segments(&src_segments, domain.0, domain.1),
                    Vec::new(),
                    kinks,
                    *origin,
                )
            }
            SeriesTransform::MovingTimeAverage {
                width,
                incomplete_window,
                ..
            } => {
                if !(width.is_finite() && *width > 0.0) {
                    return Err(MantraError::Validation(format!(
                        "series `{}`: a moving-average width must be positive and finite",
                        spec.id
                    )));
                }
                let available = src_domain.0;
                let domain = match incomplete_window {
                    IncompleteWindowPolicy::NonEvaluable => (available + width, src_domain.1),
                    IncompleteWindowPolicy::ShortenAndReport => src_domain,
                };
                let mut kinks: Vec<f64> = src_kinks.clone();
                kinks.extend(src_kinks.iter().map(|t| t + width));
                kinks.push(available + width);
                let kinks: Vec<f64> = sorted_unique(kinks)
                    .into_iter()
                    .filter(|&t| t >= domain.0 && t <= domain.1)
                    .collect();
                let segments = if domain.0 > domain.1 {
                    Vec::new()
                } else {
                    // The moving average is continuous: every source jump is a kink, read on
                    // either side alike.
                    let plain: Vec<Segment> = src_segments
                        .iter()
                        .filter(|segment| segment.length() > 0.0)
                        .copied()
                        .collect();
                    clip_segments(&split_segments(&plain, &kinks), domain.0, domain.1)
                };
                (domain, segments, Vec::new(), kinks, available)
            }
        };
        Ok(ContinuousSeries {
            id: spec.id.clone(),
            source: Some(source),
            transform: Some(spec.transform.clone()),
            reference,
            domain,
            segments,
            jumps,
            kinks,
            available_from,
            memo: HashMap::new(),
            errors: HashMap::new(),
        })
    }

    /// Resolves a reference for slot `source`'s values (a trajectory value is read once, here).
    pub(crate) fn resolve_reference(
        &mut self,
        label: &str,
        source: usize,
        reference: &ReferenceSpec,
        base: &mut dyn Sampler,
        scenario: &SubjectEvents,
        numerics: &NumericsPolicy,
    ) -> Result<Reference> {
        let src_domain = self.slots[source].domain;
        Ok(match reference {
            ReferenceSpec::TrajectoryValue { time, event_side } => {
                let on_jump = if source == 0 {
                    self.base_cuts.contains(time)
                } else {
                    self.slots[source].jumps.contains(time)
                };
                if on_jump && event_side.is_none() {
                    return Err(MantraError::Validation(format!(
                        "{label}: the reference time t={time} coincides with a discontinuity of \
                         its source; declare `event_side`"
                    )));
                }
                if !time.is_finite()
                    || (source != 0 && (*time < src_domain.0 || *time > src_domain.1))
                {
                    return Err(MantraError::Validation(format!(
                        "{label}: the reference time t={time} is outside its source series' \
                         domain [{}, {}]",
                        src_domain.0, src_domain.1
                    )));
                }
                let side = side_of(*event_side).unwrap_or(AnalysisProbeSide::After);
                let value = self.eval(source, base, numerics, &[(*time, side)])?[0];
                Reference::Constant(if value.is_finite() {
                    Ok(value)
                } else {
                    Err(MetricStatus::ReferenceNonFinite)
                })
            }
            ReferenceSpec::ObservedScheduleValue { .. } => {
                return Err(MantraError::Validation(format!(
                    "{label}: an observed_schedule_value reference needs an observed_outcome \
                     trajectory"
                )))
            }
            ReferenceSpec::DeclaredCovariate { id } => {
                Reference::Constant(declared_covariate(scenario, id)?)
            }
            ReferenceSpec::DeclaredSeries { id } => declared_series(scenario, id)?,
        })
    }

    /// Why no reading of slot `index` (or of a slot it is derived from) on `[start, end]` can be
    /// made, if a reference makes that so.
    pub(crate) fn status_over(&self, index: usize, start: f64, end: f64) -> Option<MetricStatus> {
        let slot = &self.slots[index];
        if let (Some(reference), Some(transform)) = (&slot.reference, &slot.transform) {
            if let Some(status) = reference.status_over(start, end, is_ratio(transform)) {
                return Some(status);
            }
        }
        match slot.source {
            None => None,
            Some(source) => {
                let (lo, hi) = match &slot.transform {
                    Some(SeriesTransform::MovingTimeAverage { width, .. }) => {
                        ((start - width).max(slot.available_from), end)
                    }
                    Some(SeriesTransform::CumulativeTimeAverage { origin }) => (*origin, end),
                    _ => (start, end),
                };
                self.status_over(source, lo, hi)
            }
        }
    }

    /// Slot `index`'s values at `points`.
    pub(crate) fn eval(
        &mut self,
        index: usize,
        base: &mut dyn Sampler,
        numerics: &NumericsPolicy,
        points: &[(f64, AnalysisProbeSide)],
    ) -> Result<Vec<f64>> {
        eval_in(&mut self.slots[..=index], index, base, numerics, points)
    }

    /// A [`Sampler`] over slot `index` on its own partition.
    pub(crate) fn view<'a>(
        &'a mut self,
        index: usize,
        base: &'a mut dyn Sampler,
        numerics: &'a NumericsPolicy,
    ) -> SeriesView<'a> {
        let segments = self.slots[index].segments.clone();
        SeriesView {
            slots: &mut self.slots[..=index],
            index,
            base,
            numerics,
            segments,
        }
    }
}

fn key(point: &(f64, AnalysisProbeSide)) -> (u64, u8) {
    (point.0.to_bits(), side_rank(point.1))
}

fn eval_in(
    slots: &mut [ContinuousSeries],
    index: usize,
    base: &mut dyn Sampler,
    numerics: &NumericsPolicy,
    points: &[(f64, AnalysisProbeSide)],
) -> Result<Vec<f64>> {
    let (earlier, rest) = slots.split_at_mut(index);
    let me = &mut rest[0];
    let mut missing: Vec<(f64, AnalysisProbeSide)> = Vec::new();
    for point in points {
        if !me.memo.contains_key(&key(point)) && !missing.iter().any(|m| key(m) == key(point)) {
            missing.push(*point);
        }
    }
    if !missing.is_empty() {
        let values: Vec<(f64, Option<f64>)> = match (&me.transform, me.source) {
            (None, _) | (_, None) => base
                .eval(&missing)?
                .into_iter()
                .map(|value| (value, None))
                .collect(),
            (Some(transform), Some(source)) => match transform {
                SeriesTransform::AbsoluteChangeFromReference { .. }
                | SeriesTransform::RelativeChangeFromReference { .. }
                | SeriesTransform::PercentChangeFromReference { .. } => {
                    let ys = eval_in(&mut earlier[..=source], source, base, numerics, &missing)?;
                    let reference = me.reference.as_ref().expect("a change has a reference");
                    missing
                        .iter()
                        .zip(ys)
                        .map(|(point, y)| match reference.at(point.0, point.1) {
                            Ok(r) => (change(transform, y, r), None),
                            Err(_) => (f64::NAN, None),
                        })
                        .collect()
                }
                SeriesTransform::CumulativeTimeAverage { origin } => {
                    let windows: Vec<(f64, f64, AnalysisProbeSide)> = missing
                        .iter()
                        .map(|&(t, side)| (*origin, t, side))
                        .collect();
                    averages(&mut earlier[..=source], source, base, numerics, &windows)?
                }
                SeriesTransform::MovingTimeAverage { width, .. } => {
                    let windows: Vec<(f64, f64, AnalysisProbeSide)> = missing
                        .iter()
                        .map(|&(t, side)| ((t - width).max(me.available_from), t, side))
                        .collect();
                    averages(&mut earlier[..=source], source, base, numerics, &windows)?
                }
            },
        };
        for (point, (value, error)) in missing.iter().zip(values) {
            me.memo.insert(key(point), value);
            if let Some(error) = error {
                me.errors.insert(key(point), error);
            }
        }
    }
    Ok(points.iter().map(|point| me.memo[&key(point)]).collect())
}

/// `integral_a^t y / (t - a)` of slot `source` for every `(a, t, side)`, with its error
/// estimate; a zero-length window is the source's own value at `(t, side)` (the limit).
fn averages(
    slots: &mut [ContinuousSeries],
    source: usize,
    base: &mut dyn Sampler,
    numerics: &NumericsPolicy,
    windows: &[(f64, f64, AnalysisProbeSide)],
) -> Result<Vec<(f64, Option<f64>)>> {
    let mut out = vec![(f64::NAN, None); windows.len()];
    let point_reads: Vec<(usize, (f64, AnalysisProbeSide))> = windows
        .iter()
        .enumerate()
        .filter(|(_, w)| w.1 - w.0 <= 0.0)
        .map(|(i, w)| (i, (w.1, AnalysisProbeSide::After)))
        .collect();
    if !point_reads.is_empty() {
        let points: Vec<(f64, AnalysisProbeSide)> = point_reads.iter().map(|p| p.1).collect();
        let values = eval_in(slots, source, base, numerics, &points)?;
        for ((index, _), value) in point_reads.iter().zip(values) {
            out[*index] = (value, Some(0.0));
        }
    }
    let spans: Vec<(usize, f64, f64)> = windows
        .iter()
        .enumerate()
        .filter(|(_, w)| w.1 - w.0 > 0.0)
        .map(|(i, w)| (i, w.0, w.1))
        .collect();
    if spans.is_empty() {
        return Ok(out);
    }
    let lo = spans.iter().map(|s| s.1).fold(f64::INFINITY, f64::min);
    let hi = spans.iter().map(|s| s.2).fold(f64::NEG_INFINITY, f64::max);
    let mut edges: Vec<f64> = spans.iter().flat_map(|s| [s.1, s.2]).collect();
    edges.extend(
        slots[source]
            .kinks
            .iter()
            .copied()
            .filter(|&t| t > lo && t < hi),
    );
    let edges = sorted_unique(edges);
    let segments: Vec<Segment> = edges
        .windows(2)
        .map(|pair| Segment {
            start: pair[0],
            end: pair[1],
            left: AnalysisProbeSide::After,
            right: AnalysisProbeSide::Before,
        })
        .collect();
    let mut view = SliceView {
        slots,
        index: source,
        base,
        numerics,
        segments,
    };
    let (outcome, parts) = primitives::integral_parts(&mut view, numerics)?;
    if outcome.status != MetricStatus::Ok && outcome.status != MetricStatus::NotConverged {
        return Ok(out);
    }
    // Prefix sums of value and error at every edge.
    let mut prefix = vec![(0.0, 0.0); edges.len()];
    for (k, part) in parts.iter().enumerate() {
        prefix[k + 1] = (prefix[k].0 + part.0, prefix[k].1 + part.1);
    }
    let at = |time: f64| {
        let index = edges
            .binary_search_by(|edge| edge.total_cmp(&time))
            .expect("every window edge is a partition edge");
        prefix[index]
    };
    for (index, a, t) in spans {
        let (pa, pt) = (at(a), at(t));
        out[index] = ((pt.0 - pa.0) / (t - a), Some((pt.1 - pa.1) / (t - a)));
    }
    Ok(out)
}

/// A [`Sampler`] over one slot of a borrowed slice of slots, on a caller's partition.
struct SliceView<'a> {
    slots: &'a mut [ContinuousSeries],
    index: usize,
    base: &'a mut dyn Sampler,
    numerics: &'a NumericsPolicy,
    segments: Vec<Segment>,
}

impl Sampler for SliceView<'_> {
    fn segments(&self) -> &[Segment] {
        &self.segments
    }
    fn eval(&mut self, points: &[(f64, AnalysisProbeSide)]) -> Result<Vec<f64>> {
        eval_in(self.slots, self.index, self.base, self.numerics, points)
    }
    fn evaluations(&self) -> usize {
        self.base.evaluations()
    }
}

/// A [`Sampler`] over one slot of a [`SeriesBank`], on the slot's partition or a caller's.
pub(crate) struct SeriesView<'a> {
    slots: &'a mut [ContinuousSeries],
    index: usize,
    base: &'a mut dyn Sampler,
    numerics: &'a NumericsPolicy,
    pub segments: Vec<Segment>,
}

impl Sampler for SeriesView<'_> {
    fn segments(&self) -> &[Segment] {
        &self.segments
    }
    fn eval(&mut self, points: &[(f64, AnalysisProbeSide)]) -> Result<Vec<f64>> {
        eval_in(self.slots, self.index, self.base, self.numerics, points)
    }
    fn evaluations(&self) -> usize {
        self.base.evaluations()
    }
}

/// `max(sign * (y - threshold), 0)` of any sampler, on a caller's partition (an excess or
/// deficit burden, whose kinks at the crossings are partition edges).
pub(crate) struct Clipped<'a> {
    pub inner: &'a mut dyn Sampler,
    pub segments: Vec<Segment>,
    pub threshold: f64,
    pub sign: f64,
}

impl Sampler for Clipped<'_> {
    fn segments(&self) -> &[Segment] {
        &self.segments
    }
    fn eval(&mut self, points: &[(f64, AnalysisProbeSide)]) -> Result<Vec<f64>> {
        Ok(self
            .inner
            .eval(points)?
            .into_iter()
            .map(|y| (self.sign * (y - self.threshold)).max(0.0))
            .collect())
    }
    fn evaluations(&self) -> usize {
        self.inner.evaluations()
    }
}

// ---------------------------------------------------------------------------------------------
// Sampled series
// ---------------------------------------------------------------------------------------------

/// A sample's value as an interval: `lo == hi` when known, an open half line for a sample
/// outside a reporting limit that was removed (`drop_flagged`: below `lloq` is `(-inf, lloq)`),
/// and the whole line when nothing is known.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bounded {
    pub lo: f64,
    pub hi: f64,
    pub lo_open: bool,
    pub hi_open: bool,
}

impl Bounded {
    pub(crate) fn known(value: f64) -> Self {
        Self {
            lo: value,
            hi: value,
            lo_open: false,
            hi_open: false,
        }
    }
    pub(crate) fn unknown() -> Self {
        Self {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            lo_open: true,
            hi_open: true,
        }
    }
    pub(crate) fn below(limit: f64) -> Self {
        Self {
            lo: f64::NEG_INFINITY,
            hi: limit,
            lo_open: true,
            hi_open: true,
        }
    }
    pub(crate) fn above(limit: f64) -> Self {
        Self {
            lo: limit,
            hi: f64::INFINITY,
            lo_open: true,
            hi_open: true,
        }
    }
    pub(crate) fn value(&self) -> Option<f64> {
        (self.lo == self.hi && !self.lo_open).then_some(self.lo)
    }
    /// The image under a strictly monotone map.
    fn map(self, f: impl Fn(f64) -> f64, increasing: bool) -> Self {
        if let Some(value) = self.value() {
            return Self::known(f(value));
        }
        let (a, b) = (f(self.lo), f(self.hi));
        let fix = |v: f64, fallback: f64| if v.is_nan() { fallback } else { v };
        if increasing {
            Self {
                lo: fix(a, f64::NEG_INFINITY),
                hi: fix(b, f64::INFINITY),
                lo_open: self.lo_open,
                hi_open: self.hi_open,
            }
        } else {
            Self {
                lo: fix(b, f64::NEG_INFINITY),
                hi: fix(a, f64::INFINITY),
                lo_open: self.hi_open,
                hi_open: self.lo_open,
            }
        }
    }
}

/// One sampled series: a value interval at every schedule time, or the status that makes it
/// unavailable there.
#[derive(Debug, Clone)]
pub(crate) struct SampledSeries {
    pub times: Vec<f64>,
    pub values: Vec<std::result::Result<Bounded, MetricStatus>>,
    pub shortened: Vec<bool>,
}

/// What a sampled schedule's reference values are read from.
pub(crate) struct SampledContext<'a> {
    pub scenario: &'a SubjectEvents,
    /// The residual-free predictions at the schedule (equal to the samples for
    /// `sampled_prediction`).
    pub predictions: &'a [(f64, f64)],
    /// `true` for `observed_outcome`.
    pub observed: bool,
    pub interpolation: SampleInterpolation,
}

/// Every declared series on a sampled schedule; slot 0 is the samples themselves.
pub(crate) fn sampled_series(
    specs: &[SeriesSpec],
    samples: SampledSeries,
    context: &SampledContext<'_>,
) -> Result<Vec<SampledSeries>> {
    let mut slots = vec![samples];
    let mut ids: Vec<&str> = vec![""];
    for spec in specs {
        let source = match &spec.source {
            None => 0,
            Some(id) => ids
                .iter()
                .skip(1)
                .position(|known| known == id)
                .map(|p| p + 1)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "series `{id}` is not declared before it is used"
                    ))
                })?,
        };
        let derived = derive_sampled(spec, source, &slots[source], context)?;
        slots.push(derived);
        ids.push(&spec.id);
    }
    Ok(slots)
}

pub(crate) fn schedule_index(times: &[f64], time: f64, what: &str) -> Result<usize> {
    times.iter().position(|t| *t == time).ok_or_else(|| {
        MantraError::Validation(format!(
            "{what} t={time} is not one of the scheduled times; a sampled trajectory has no value \
             between its samples"
        ))
    })
}

/// Resolves a reference for a sampled source slot.
pub(crate) fn sampled_reference(
    label: &str,
    source: usize,
    src: &SampledSeries,
    reference: &ReferenceSpec,
    context: &SampledContext<'_>,
) -> Result<Reference> {
    let times = &src.times;
    Ok(match reference {
        ReferenceSpec::TrajectoryValue { time, .. } => {
            if context.observed && source != 0 {
                return Err(MantraError::Unsupported(format!(
                    "{label}: on an observed_outcome, a trajectory_value reference reads the \
                     residual-free prediction and its source must be the endpoint, not a derived \
                     series"
                )));
            }
            let index = schedule_index(times, *time, "the reference time")?;
            if context.observed {
                Reference::Constant(Ok(context.predictions[index].1))
            } else {
                Reference::Constant(match src.values[index] {
                    Ok(value) => value.value().ok_or(MetricStatus::ReferenceCensored),
                    Err(status) => Err(status),
                })
            }
        }
        ReferenceSpec::ObservedScheduleValue { time } => {
            if !context.observed {
                return Err(MantraError::Validation(format!(
                    "{label}: an observed_schedule_value reference needs an observed_outcome \
                     trajectory"
                )));
            }
            let index = schedule_index(times, *time, "the reference time")?;
            Reference::Constant(match src.values[index] {
                Ok(value) => value.value().ok_or(MetricStatus::ReferenceCensored),
                Err(status) => Err(status),
            })
        }
        ReferenceSpec::DeclaredCovariate { id } => {
            Reference::Constant(declared_covariate(context.scenario, id)?)
        }
        ReferenceSpec::DeclaredSeries { id } => declared_series(context.scenario, id)?,
    })
}

fn derive_sampled(
    spec: &SeriesSpec,
    source: usize,
    src: &SampledSeries,
    context: &SampledContext<'_>,
) -> Result<SampledSeries> {
    let times = src.times.clone();
    match &spec.transform {
        SeriesTransform::AbsoluteChangeFromReference { reference, .. }
        | SeriesTransform::RelativeChangeFromReference { reference, .. }
        | SeriesTransform::PercentChangeFromReference { reference, .. } => {
            let resolved = sampled_reference(&spec.id, source, src, reference, context)?;
            let ratio = is_ratio(&spec.transform);
            let values = times
                .iter()
                .zip(&src.values)
                .map(|(&time, value)| {
                    let value = (*value)?;
                    let r = resolved.at(time, AnalysisProbeSide::After)?;
                    if ratio && r == 0.0 {
                        return Err(MetricStatus::ReferenceZero);
                    }
                    let increasing = increasing_in_value(&spec.transform, r);
                    Ok(value.map(|y| change(&spec.transform, y, r), increasing))
                })
                .collect();
            Ok(SampledSeries {
                times,
                values,
                shortened: vec![false; src.times.len()],
            })
        }
        SeriesTransform::CumulativeTimeAverage { origin } => {
            let start = schedule_index(&times, *origin, "the cumulative-average origin")?;
            let mut values = Vec::with_capacity(times.len());
            for (index, &time) in times.iter().enumerate() {
                values.push(if index < start {
                    Err(MetricStatus::IncompleteWindow)
                } else if index == start {
                    src.values[index]
                } else {
                    window_average(src, *origin, time, context.interpolation)
                });
            }
            Ok(SampledSeries {
                times,
                values,
                shortened: vec![false; src.times.len()],
            })
        }
        SeriesTransform::MovingTimeAverage {
            width,
            incomplete_window,
            ..
        } => {
            if !(width.is_finite() && *width > 0.0) {
                return Err(MantraError::Validation(format!(
                    "series `{}`: a moving-average width must be positive and finite",
                    spec.id
                )));
            }
            let available = times[0];
            let mut values = Vec::with_capacity(times.len());
            let mut shortened = Vec::with_capacity(times.len());
            for &time in &times {
                let complete = time - width >= available;
                shortened.push(!complete);
                values.push(match (complete, incomplete_window) {
                    (true, _) => window_average(src, time - width, time, context.interpolation),
                    (false, IncompleteWindowPolicy::NonEvaluable) => {
                        Err(MetricStatus::IncompleteWindow)
                    }
                    (false, IncompleteWindowPolicy::ShortenAndReport) => {
                        if time == available {
                            src.values[0]
                        } else {
                            window_average(src, available, time, context.interpolation)
                        }
                    }
                });
            }
            if *incomplete_window == IncompleteWindowPolicy::NonEvaluable {
                shortened.iter_mut().for_each(|s| *s = false);
            }
            Ok(SampledSeries {
                times,
                values,
                shortened,
            })
        }
    }
}

/// The integral of the declared interpolant of `src` over `[a, b]` divided by `b - a`; any
/// sample in the span that is not known makes the average unknown.
fn window_average(
    src: &SampledSeries,
    a: f64,
    b: f64,
    interpolation: SampleInterpolation,
) -> std::result::Result<Bounded, MetricStatus> {
    let mut total = 0.0;
    for k in 0..src.times.len().saturating_sub(1) {
        let (t0, t1) = (src.times[k], src.times[k + 1]);
        let (lo, hi) = (t0.max(a), t1.min(b));
        if hi <= lo {
            continue;
        }
        let y0 = src.values[k]?;
        let y1 = src.values[k + 1]?;
        let (Some(y0), Some(y1)) = (y0.value(), y1.value()) else {
            return Ok(Bounded::unknown());
        };
        total += interpolant_integral(t0, y0, t1, y1, lo, hi, interpolation)
            .ok_or(MetricStatus::NonFinite)?;
    }
    Ok(Bounded::known(total / (b - a)))
}

/// `integral_lo^hi` of the interpolant through `(t0, y0)` and `(t1, y1)` under `interpolation`
/// (log-trapezoid on a falling piece with positive ends); `None` where the log rule has no value.
pub(crate) fn interpolant_integral(
    t0: f64,
    y0: f64,
    t1: f64,
    y1: f64,
    lo: f64,
    hi: f64,
    interpolation: SampleInterpolation,
) -> Option<f64> {
    let dt = t1 - t0;
    let log_down = interpolation == SampleInterpolation::LinearUpLogDown && y0 > y1;
    if log_down {
        if y1 <= 0.0 {
            return None;
        }
        // y(t) = y0 exp(-k (t - t0)), k = ln(y0 / y1) / dt.
        let k = mantra_types::math::ln(y0 / y1) / dt;
        let at = |t: f64| y0 * mantra_types::math::exp(-k * (t - t0));
        Some((at(lo) - at(hi)) / k)
    } else {
        let at = |t: f64| y0 + (y1 - y0) * (t - t0) / dt;
        Some(0.5 * (at(lo) + at(hi)) * (hi - lo))
    }
}
