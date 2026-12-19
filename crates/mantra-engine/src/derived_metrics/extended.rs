//! Evaluation of every metric that reads a declared series or is one of issue #255's kinds, on a
//! continuous trajectory ([`continuous_metric`]) or a sampled schedule ([`sampled_metric`]). A
//! `v1alpha1` metric on the endpoint itself never reaches this module: it keeps the issue #64
//! path, bit for bit.

use crate::derived_metrics::events::{
    self, directed_crossings, first_event, raw_episodes, restricted, truth, visit_state,
    Derivative, Truth,
};
use crate::derived_metrics::primitives::{self, Extremum, Outcome, Sampler, Segment};
use crate::derived_metrics::probability::{
    condition_probability, ProbabilityContext, TailSource, EXACT_BASIS,
};
use crate::derived_metrics::probe::AnalysisProbeSide;
use crate::derived_metrics::report::{
    AssessmentCounts, DetectionCertificate, Episode, IndicatorState, MetricCertificate,
    MetricOutput, MetricResult, MetricStatus, SeriesPoint,
};
use crate::derived_metrics::request::{
    ChangeDirection, ConditionSpec, Detection, EventSide, MetricKind, MetricSpec, NumericsPolicy,
    PrevalentConvention, SampleInterpolation, SeriesTransform,
};
use crate::derived_metrics::series::{
    self, clip_segments, side_of, Bounded, Clipped, SampledContext, SampledSeries, SeriesBank,
};
use mantra_data::SubjectEvents;
use mantra_types::{MantraError, Result};

/// Whether `spec` is evaluated here rather than on the issue #64 path.
pub(crate) fn is_extended(spec: &MetricSpec) -> bool {
    // An integral to infinity (issue #237) is a v1alpha2 kind of the endpoint trajectory, reduced
    // beside `integral` by the shared reducer.
    spec.series.is_some()
        || !(spec.kind.is_v1alpha1() || matches!(spec.kind, MetricKind::IntegralToInfinity))
}

/// The pieces of a result before its certificate is assembled.
struct Built {
    status: MetricStatus,
    output: Option<MetricOutput>,
    reason: &'static str,
    refinements: usize,
    estimated_error: Option<f64>,
    detection: Option<DetectionCertificate>,
}

impl Built {
    fn status(status: MetricStatus, reason: &'static str) -> Self {
        Self {
            status,
            output: None,
            reason,
            refinements: 0,
            estimated_error: None,
            detection: None,
        }
    }

    fn ok(output: MetricOutput, reason: &'static str) -> Self {
        Self {
            status: MetricStatus::Ok,
            output: Some(output),
            reason,
            refinements: 0,
            estimated_error: None,
            detection: None,
        }
    }

    fn converged(mut self, converged: bool) -> Self {
        if !converged && self.status == MetricStatus::Ok {
            self.status = MetricStatus::NotConverged;
            self.reason = "maximum_refinements_reached";
        }
        self
    }

    fn with_detection(mut self, detection: DetectionCertificate) -> Self {
        self.detection = Some(detection);
        self
    }

    /// From a primitive's outcome, for a kind of output `kind`.
    fn from_outcome(outcome: Outcome, kind: &MetricKind) -> Self {
        let output = output_of(&outcome, kind);
        Self {
            status: outcome.status,
            output,
            reason: outcome.effort.reason,
            refinements: outcome.effort.refinements,
            estimated_error: outcome.effort.estimated_error,
            detection: None,
        }
    }
}

/// The typed output of an issue #64 primitive's outcome.
pub(crate) fn output_of(outcome: &Outcome, kind: &MetricKind) -> Option<MetricOutput> {
    match kind.output_kind() {
        crate::derived_metrics::request::OutputKind::Time => {
            outcome.time.map(|time| MetricOutput::Time {
                time,
                value: outcome.value,
            })
        }
        _ => outcome.value.map(|value| MetricOutput::Scalar {
            value,
            basis: None,
            estimated_error: None,
        }),
    }
}

fn finish(
    spec: &MetricSpec,
    built: Built,
    evaluations: usize,
    numerics: &NumericsPolicy,
    kinks: &[f64],
    domain: Option<(f64, f64)>,
) -> MetricResult {
    let (value, time) = match &built.output {
        Some(MetricOutput::Scalar { value, .. }) | Some(MetricOutput::Fraction { value, .. }) => {
            (Some(*value), None)
        }
        Some(MetricOutput::Time { time, value }) => (*value, Some(*time)),
        _ => (None, None),
    };
    MetricResult {
        id: spec.id.clone(),
        status: built.status,
        output: built.output,
        value,
        time,
        certificate: MetricCertificate {
            evaluations,
            refinements: built.refinements,
            estimated_error: built.estimated_error,
            tolerance: numerics.absolute_tolerance,
            termination_reason: built.reason.into(),
            discontinuities_considered: kinks.to_vec(),
            censored_samples: None,
            non_positive_samples: None,
            detection: built.detection,
            series_domain: domain,
            tail: None,
        },
        sensitivity: None,
    }
}

fn exact_detection(truth: &Truth, certified: Option<f64>) -> DetectionCertificate {
    DetectionCertificate {
        method: "exact".into(),
        resolution: Some(truth.resolution),
        certified_minimum_duration: certified,
        tangential_contacts: truth.tangential,
    }
}

fn indicator(state: IndicatorState, margin: Option<f64>) -> MetricOutput {
    MetricOutput::Indicator {
        state,
        margin,
        assessments: None,
    }
}

fn state_of(condition: &ConditionSpec, value: f64) -> IndicatorState {
    if condition.comparison.holds(value, condition.threshold) {
        IndicatorState::True
    } else {
        IndicatorState::False
    }
}

/// Three-valued `any`/`all` over assessment states.
fn combine(states: &[IndicatorState], all: bool) -> IndicatorState {
    let decisive = if all {
        IndicatorState::False
    } else {
        IndicatorState::True
    };
    if states.contains(&decisive) {
        decisive
    } else if states.contains(&IndicatorState::Unknown) {
        IndicatorState::Unknown
    } else if all {
        IndicatorState::True
    } else {
        IndicatorState::False
    }
}

fn counts_of(states: &[IndicatorState]) -> AssessmentCounts {
    AssessmentCounts {
        held: states
            .iter()
            .filter(|s| **s == IndicatorState::True)
            .count(),
        failed: states
            .iter()
            .filter(|s| **s == IndicatorState::False)
            .count(),
        unknown: states
            .iter()
            .filter(|s| **s == IndicatorState::Unknown)
            .count(),
    }
}

fn episodes_output(episodes: Vec<Episode>, as_count: bool) -> MetricOutput {
    let count = episodes.iter().filter(|e| e.counted).count();
    if as_count {
        return MetricOutput::Count {
            count,
            unconfirmed_at_end: episodes
                .iter()
                .filter(|e| !e.counted && e.ongoing_at_end && !e.prevalent)
                .count(),
            prevalent_not_counted: episodes
                .iter()
                .filter(|e| !e.counted && e.prevalent)
                .count(),
        };
    }
    let total = episodes
        .iter()
        .filter(|e| e.counted)
        .map(|e| e.time_in_condition)
        .sum();
    let longest = episodes
        .iter()
        .filter(|e| e.counted)
        .map(|e| e.span)
        .fold(None, |m: Option<f64>, s| Some(m.map_or(s, |m| m.max(s))));
    MetricOutput::Episodes {
        episodes,
        count,
        total_time_in_condition: total,
        longest_span: longest,
    }
}

fn change_transform(
    direction: ChangeDirection,
    percent: bool,
    reference: &crate::derived_metrics::request::ReferenceSpec,
) -> SeriesTransform {
    if percent {
        SeriesTransform::PercentChangeFromReference {
            reference: reference.clone(),
            direction,
        }
    } else {
        SeriesTransform::AbsoluteChangeFromReference {
            reference: reference.clone(),
            direction,
        }
    }
}

/// Settles `origin`/`horizon` of an event-time kind on a continuous slot domain.
struct EventWindow {
    origin: f64,
    origin_side: Option<EventSide>,
    horizon: f64,
    horizon_side: Option<EventSide>,
    sustained_for: Option<f64>,
    prevalent: PrevalentConvention,
    /// The slot's own partition (first attainment) rather than a clipped one.
    whole_domain: bool,
}

fn event_window(kind: &MetricKind, domain: (f64, f64)) -> Option<(&ConditionSpec, EventWindow)> {
    match kind {
        MetricKind::FirstAttainment {
            condition,
            prevalent,
            ..
        } => Some((
            condition,
            EventWindow {
                origin: domain.0,
                origin_side: None,
                horizon: domain.1,
                horizon_side: None,
                sustained_for: None,
                prevalent: prevalent.unwrap_or_default(),
                whole_domain: true,
            },
        )),
        MetricKind::FirstSustainedAttainment {
            condition,
            sustained_for,
            prevalent,
            ..
        } => Some((
            condition,
            EventWindow {
                origin: domain.0,
                origin_side: None,
                horizon: domain.1,
                horizon_side: None,
                sustained_for: Some(*sustained_for),
                prevalent: prevalent.unwrap_or_default(),
                whole_domain: true,
            },
        )),
        MetricKind::TimeToCondition {
            condition,
            origin,
            origin_event_side,
            horizon,
            horizon_event_side,
            sustained_for,
            prevalent,
            ..
        }
        | MetricKind::RestrictedEventFreeTime {
            condition,
            origin,
            origin_event_side,
            horizon,
            horizon_event_side,
            sustained_for,
            prevalent,
            ..
        } => Some((
            condition,
            EventWindow {
                origin: *origin,
                origin_side: *origin_event_side,
                horizon: *horizon,
                horizon_side: *horizon_event_side,
                sustained_for: *sustained_for,
                prevalent: prevalent.unwrap_or_default(),
                whole_domain: false,
            },
        )),
        _ => None,
    }
}

/// The partition of `[start, end]` inside a slot, reading `start_side` and `end_side` at a jump.
fn subdomain(
    segments: &[Segment],
    jumps: &[f64],
    domain: (f64, f64),
    (start, start_side): (f64, Option<EventSide>),
    (end, end_side): (f64, Option<EventSide>),
    label: &str,
) -> Result<Vec<Segment>> {
    if !(start.is_finite() && end.is_finite()) || start > end || start < domain.0 || end > domain.1
    {
        return Err(MantraError::Validation(format!(
            "{label}: [{start}, {end}] must be an ordered span inside the series' domain [{}, {}]",
            domain.0, domain.1
        )));
    }
    for (edge, side, name) in [(start, start_side, "origin"), (end, end_side, "horizon")] {
        if jumps.contains(&edge) && side.is_none() {
            return Err(MantraError::Validation(format!(
                "{label}: the {name} t={edge} coincides with a discontinuity of the series; declare \
                 its event side"
            )));
        }
    }
    let plain: Vec<Segment> = segments
        .iter()
        .filter(|segment| segment.length() > 0.0)
        .copied()
        .collect();
    let mut out = clip_segments(&plain, start, end);
    if jumps.contains(&start) && start_side == Some(EventSide::Before) {
        out.insert(
            0,
            Segment {
                start,
                end: start,
                left: AnalysisProbeSide::Before,
                right: AnalysisProbeSide::Before,
            },
        );
    }
    if jumps.contains(&end) && end_side == Some(EventSide::After) {
        out.push(Segment {
            start: end,
            end,
            left: AnalysisProbeSide::After,
            right: AnalysisProbeSide::After,
        });
    }
    Ok(out)
}

/// A single reading of slot `slot` at `(time, side)`, or the status that leaves it unread.
fn point_read(
    bank: &mut SeriesBank,
    slot: usize,
    base: &mut dyn Sampler,
    numerics: &NumericsPolicy,
    window: (f64, f64),
    (time, event_side): (f64, Option<EventSide>),
    label: &str,
) -> Result<std::result::Result<(f64, AnalysisProbeSide), MetricStatus>> {
    if !time.is_finite() || time < window.0 || time > window.1 {
        return Err(MantraError::Validation(format!(
            "{label}: t={time} lies outside the trajectory window [{}, {}]",
            window.0, window.1
        )));
    }
    let series = &bank.slots[slot];
    if series.jumps.contains(&time) && event_side.is_none() {
        return Err(MantraError::Validation(format!(
            "{label}: t={time} coincides with a dose, infusion, reset, covariate or reference \
             change; declare `event_side` (`before` or `after`) explicitly"
        )));
    }
    if time < series.domain.0 || time > series.domain.1 {
        return Ok(Err(MetricStatus::IncompleteWindow));
    }
    if let Some(status) = bank.status_over(slot, time, time) {
        return Ok(Err(status));
    }
    let side = side_of(event_side).unwrap_or(AnalysisProbeSide::After);
    let value = bank.eval(slot, base, numerics, &[(time, side)])?[0];
    Ok(if value.is_finite() {
        Ok((value, side))
    } else {
        Err(MetricStatus::NonFinite)
    })
}

/// The segment a one-sided derivative on `side` of `time` lives in.
fn segment_on_side(segments: &[Segment], time: f64, side: AnalysisProbeSide) -> Option<Segment> {
    segments
        .iter()
        .filter(|segment| segment.length() > 0.0)
        .find(|segment| match side {
            AnalysisProbeSide::After => segment.start <= time && time < segment.end,
            AnalysisProbeSide::Before => segment.start < time && time <= segment.end,
        })
        .copied()
}

/// Every metric of issue #255 (and every metric on a declared series) on a continuous
/// trajectory.
#[allow(clippy::too_many_arguments)]
pub(crate) fn continuous_metric(
    bank: &mut SeriesBank,
    base: &mut dyn Sampler,
    spec: &MetricSpec,
    numerics: &NumericsPolicy,
    window: (f64, f64),
    scenario: &SubjectEvents,
    probability: Option<&ProbabilityContext>,
) -> Result<MetricResult> {
    let start_evaluations = base.evaluations();
    let label = format!("metric {}", spec.id);
    let series_id = spec
        .kind
        .condition()
        .map_or(spec.series.as_ref(), |condition| condition.series.as_ref());
    let slot = bank.slot_of(series_id)?;
    let domain = bank.slots[slot].domain;
    let kinks = bank.slots[slot].kinks.clone();
    let jumps = bank.slots[slot].jumps.clone();
    let reported_domain = (domain != window).then_some(domain);
    let done = |built: Built, base: &dyn Sampler| {
        finish(
            spec,
            built,
            base.evaluations() - start_evaluations,
            numerics,
            &kinks,
            reported_domain,
        )
    };
    // Point readings settle their own status; a reduction over the domain is unavailable as a
    // whole when a reference is.
    let point_kind = matches!(
        spec.kind,
        MetricKind::ValueAtTime { .. }
            | MetricKind::ConditionAtTime { .. }
            | MetricKind::AnyCondition { .. }
            | MetricKind::AllCondition { .. }
            | MetricKind::ConditionFraction { .. }
            | MetricKind::SeriesValues { .. }
            | MetricKind::ChangeFromReferenceAtTime { .. }
            | MetricKind::PercentChangeFromReferenceAtTime { .. }
            | MetricKind::SlopeAtTime { .. }
            | MetricKind::ProbabilityOfCondition { .. }
    );
    if !point_kind {
        if let Some(status) = bank.status_over(slot, domain.0, domain.1) {
            return Ok(done(Built::status(status, "reference_unavailable"), base));
        }
        if domain.0 > domain.1 || bank.slots[slot].segments.is_empty() {
            return Ok(done(
                Built::status(MetricStatus::EmptyWindow, "empty_series_domain"),
                base,
            ));
        }
    }
    let built = match &spec.kind {
        MetricKind::IntegralToInfinity => {
            return Err(MantraError::Unsupported(
                "an integral to infinity is of the endpoint trajectory; a declared series has no \
                 linear generator to certify a tail from (issue #237)"
                    .into(),
            ))
        }
        // ---- issue #64 primitives on a declared series --------------------------------
        MetricKind::Integral => {
            let mut view = bank.view(slot, base, numerics);
            Built::from_outcome(primitives::integral(&mut view, numerics)?, &spec.kind)
        }
        MetricKind::TimeWeightedAverage => {
            let mut view = bank.view(slot, base, numerics);
            Built::from_outcome(
                primitives::time_weighted_average(&mut view, numerics)?,
                &spec.kind,
            )
        }
        MetricKind::Maximum | MetricKind::Minimum => {
            let kind = if matches!(spec.kind, MetricKind::Maximum) {
                Extremum::Maximum
            } else {
                Extremum::Minimum
            };
            let mut view = bank.view(slot, base, numerics);
            Built::from_outcome(
                primitives::extremum(&mut view, kind, None, numerics)?,
                &spec.kind,
            )
        }
        MetricKind::TimeOfMaximum { tie } | MetricKind::TimeOfMinimum { tie } => {
            let kind = if matches!(spec.kind, MetricKind::TimeOfMaximum { .. }) {
                Extremum::Maximum
            } else {
                Extremum::Minimum
            };
            let mut view = bank.view(slot, base, numerics);
            Built::from_outcome(
                primitives::extremum(&mut view, kind, Some(*tie), numerics)?,
                &spec.kind,
            )
        }
        MetricKind::ValueAtTime { time, event_side } => {
            match point_read(
                bank,
                slot,
                base,
                numerics,
                window,
                (*time, *event_side),
                &label,
            )? {
                Ok((value, _)) => Built::ok(
                    MetricOutput::Scalar {
                        value,
                        basis: None,
                        estimated_error: None,
                    },
                    "single_evaluation",
                ),
                Err(status) => Built::status(status, "single_evaluation"),
            }
        }
        MetricKind::FirstCrossing {
            threshold,
            direction,
        } => {
            let mut view = bank.view(slot, base, numerics);
            Built::from_outcome(
                primitives::first_crossing(&mut view, *threshold, *direction, numerics)?,
                &spec.kind,
            )
        }
        MetricKind::DurationAbove {
            threshold,
            boundary,
        }
        | MetricKind::DurationBelow {
            threshold,
            boundary,
        } => {
            let above = matches!(spec.kind, MetricKind::DurationAbove { .. });
            let mut view = bank.view(slot, base, numerics);
            Built::from_outcome(
                primitives::duration(&mut view, *threshold, above, *boundary, numerics)?,
                &spec.kind,
            )
        }

        // ---- conditions at assessments -------------------------------------------------
        MetricKind::ConditionAtTime {
            condition,
            time,
            event_side,
        } => match point_read(
            bank,
            slot,
            base,
            numerics,
            window,
            (*time, *event_side),
            &label,
        )? {
            Ok((value, _)) => Built::ok(
                indicator(
                    state_of(condition, value),
                    Some(value - condition.threshold),
                ),
                "single_evaluation",
            ),
            Err(status) => Built::status(status, "single_evaluation"),
        },
        MetricKind::AnyCondition {
            condition,
            times,
            event_side,
        }
        | MetricKind::AllCondition {
            condition,
            times,
            event_side,
        }
        | MetricKind::ConditionFraction {
            condition,
            times,
            event_side,
        } => {
            let mut states = Vec::with_capacity(times.len());
            let mut status = None;
            for &time in times {
                match point_read(
                    bank,
                    slot,
                    base,
                    numerics,
                    window,
                    (time, *event_side),
                    &label,
                )? {
                    Ok((value, _)) => states.push(state_of(condition, value)),
                    Err(s) => {
                        status = Some(s);
                        break;
                    }
                }
            }
            match status {
                Some(status) => Built::status(status, "assessment_unavailable"),
                None => assessments(&spec.kind, &states),
            }
        }

        // ---- conditions over the window -----------------------------------------------
        MetricKind::ConditionDurationFraction { condition } => {
            let length: f64 = bank.slots[slot].segments.iter().map(Segment::length).sum();
            let mut view = bank.view(slot, base, numerics);
            match truth(
                &mut view,
                condition.comparison,
                condition.threshold,
                numerics,
                None,
            )? {
                None => Built::status(MetricStatus::NonFinite, "non_finite_trajectory"),
                Some(truth) if length > 0.0 => {
                    let held: f64 = truth.intervals.iter().map(|i| i.length()).sum();
                    Built::ok(
                        MetricOutput::Fraction {
                            numerator: held,
                            denominator: length,
                            value: held / length,
                            basis: "duration".into(),
                        },
                        "converged",
                    )
                    .converged(truth.converged)
                    .with_detection(exact_detection(&truth, None))
                }
                Some(_) => Built::status(MetricStatus::EmptyWindow, "empty_window"),
            }
        }
        MetricKind::FirstAttainment { condition, .. }
        | MetricKind::FirstSustainedAttainment { condition, .. }
        | MetricKind::TimeToCondition { condition, .. }
        | MetricKind::RestrictedEventFreeTime { condition, .. } => {
            let (_, window_spec) = event_window(&spec.kind, domain).expect("an event-time kind");
            let segments = if window_spec.whole_domain {
                bank.slots[slot].segments.clone()
            } else {
                subdomain(
                    &bank.slots[slot].segments,
                    &jumps,
                    domain,
                    (window_spec.origin, window_spec.origin_side),
                    (window_spec.horizon, window_spec.horizon_side),
                    &label,
                )?
            };
            if let Some(status) = bank.status_over(slot, window_spec.origin, window_spec.horizon) {
                Built::status(status, "reference_unavailable")
            } else {
                let mut view = bank.view(slot, base, numerics);
                view.segments = segments;
                match truth(
                    &mut view,
                    condition.comparison,
                    condition.threshold,
                    numerics,
                    window_spec.sustained_for,
                )? {
                    None => Built::status(MetricStatus::NonFinite, "non_finite_trajectory"),
                    Some(truth) => {
                        let (observation, _) = first_event(
                            &truth,
                            window_spec.origin,
                            window_spec.horizon,
                            window_spec.sustained_for,
                            window_spec.prevalent,
                        );
                        let output =
                            if matches!(spec.kind, MetricKind::RestrictedEventFreeTime { .. }) {
                                MetricOutput::Scalar {
                                    value: restricted(&observation).expect(
                                        "a continuous event time is never interval-censored",
                                    ),
                                    basis: None,
                                    estimated_error: None,
                                }
                            } else {
                                MetricOutput::EventTime {
                                    observation,
                                    origin: window_spec.origin,
                                    horizon: window_spec.horizon - window_spec.origin,
                                }
                            };
                        Built::ok(output, "converged")
                            .converged(truth.converged)
                            .with_detection(exact_detection(&truth, window_spec.sustained_for))
                    }
                }
            }
        }

        // ---- recurrent crossings and episodes ------------------------------------------
        MetricKind::CrossingCount {
            threshold,
            direction,
        }
        | MetricKind::TimeOfNthCrossing {
            threshold,
            direction,
            ..
        }
        | MetricKind::LastCrossing {
            threshold,
            direction,
        } => {
            let mut view = bank.view(slot, base, numerics);
            match directed_crossings(&mut view, *threshold, *direction, numerics)? {
                None => Built::status(MetricStatus::NonFinite, "non_finite_trajectory"),
                Some(events::DirectedCrossings {
                    crossings: found,
                    tangential: contacts,
                    resolution,
                    converged,
                }) => {
                    let detection = DetectionCertificate {
                        method: "exact".into(),
                        resolution: Some(resolution),
                        certified_minimum_duration: None,
                        tangential_contacts: contacts,
                    };
                    let picked = match &spec.kind {
                        MetricKind::TimeOfNthCrossing { n, .. } => {
                            Some(n.checked_sub(1).and_then(|k| found.get(k)))
                        }
                        MetricKind::LastCrossing { .. } => Some(found.last()),
                        _ => None,
                    };
                    match picked {
                        None => Built::ok(
                            MetricOutput::Count {
                                count: found.len(),
                                unconfirmed_at_end: 0,
                                prevalent_not_counted: 0,
                            },
                            "converged",
                        ),
                        Some(Some(crossing)) => Built::ok(
                            MetricOutput::Time {
                                time: crossing.time,
                                value: None,
                            },
                            "converged",
                        ),
                        Some(None) => Built::status(MetricStatus::NoCrossing, "no_bracket_found"),
                    }
                    .converged(converged)
                    .with_detection(detection)
                }
            }
        }
        MetricKind::EpisodeCount {
            condition,
            events,
            prevalent,
            ..
        }
        | MetricKind::Episodes {
            condition,
            events,
            prevalent,
            ..
        } => {
            let exit = events::exit_threshold(
                condition.comparison,
                condition.threshold,
                events.as_ref(),
                &spec.id,
            )?;
            let dwell = events.as_ref().and_then(|e| e.minimum_dwell);
            let mut view = bank.view(slot, base, numerics);
            let entry = truth(
                &mut view,
                condition.comparison,
                condition.threshold,
                numerics,
                dwell,
            )?;
            let persistence = if exit == condition.threshold {
                entry.clone()
            } else {
                truth(&mut view, condition.comparison, exit, numerics, dwell)?
            };
            match (entry, persistence) {
                (Some(entry), Some(persistence)) => {
                    let raw = raw_episodes(&entry.intervals, &persistence.intervals);
                    let episodes =
                        events::delimit(raw, events.as_ref(), prevalent.unwrap_or_default());
                    Built::ok(
                        episodes_output(
                            episodes,
                            matches!(spec.kind, MetricKind::EpisodeCount { .. }),
                        ),
                        "converged",
                    )
                    .converged(entry.converged && persistence.converged)
                    .with_detection(exact_detection(&entry, dwell))
                }
                _ => Built::status(MetricStatus::NonFinite, "non_finite_trajectory"),
            }
        }

        // ---- burden ---------------------------------------------------------------------
        MetricKind::ExcessIntegral { threshold } | MetricKind::DeficitIntegral { threshold } => {
            let sign = if matches!(spec.kind, MetricKind::ExcessIntegral { .. }) {
                1.0
            } else {
                -1.0
            };
            let mut view = bank.view(slot, base, numerics);
            match primitives::crossings_of(&mut view, *threshold, numerics)? {
                None => Built::status(MetricStatus::NonFinite, "non_finite_trajectory"),
                Some(found) => {
                    let cuts: Vec<f64> = found.iter().map(|c| c.time).collect();
                    let segments = series::split_segments(&view.segments.clone(), &cuts);
                    let mut clipped = Clipped {
                        inner: &mut view,
                        segments,
                        threshold: *threshold,
                        sign,
                    };
                    let outcome = primitives::integral(&mut clipped, numerics)?;
                    let mut built = Built::from_outcome(outcome, &spec.kind);
                    built.detection = Some(DetectionCertificate {
                        method: "exact".into(),
                        resolution: Some(primitives::resolution(&clipped.segments, None)),
                        certified_minimum_duration: None,
                        tangential_contacts: 0,
                    });
                    built
                }
            }
        }

        // ---- change, slope and values ----------------------------------------------------
        MetricKind::ChangeFromReferenceAtTime {
            reference,
            direction,
            time,
            event_side,
        }
        | MetricKind::PercentChangeFromReferenceAtTime {
            reference,
            direction,
            time,
            event_side,
        } => {
            let percent = matches!(
                spec.kind,
                MetricKind::PercentChangeFromReferenceAtTime { .. }
            );
            let transform = change_transform(*direction, percent, reference);
            let resolved =
                bank.resolve_reference(&label, slot, reference, base, scenario, numerics)?;
            match point_read(
                bank,
                slot,
                base,
                numerics,
                window,
                (*time, *event_side),
                &label,
            )? {
                Err(status) => Built::status(status, "single_evaluation"),
                Ok((y, side)) => match resolved.at(*time, side) {
                    Err(status) => Built::status(status, "reference_unavailable"),
                    Ok(r) if percent && r == 0.0 => {
                        Built::status(MetricStatus::ReferenceZero, "reference_unavailable")
                    }
                    Ok(r) => Built::ok(
                        MetricOutput::Scalar {
                            value: series::change(&transform, y, r),
                            basis: None,
                            estimated_error: None,
                        },
                        "single_evaluation",
                    ),
                },
            }
        }
        MetricKind::SlopeAtTime { time, side } => {
            match point_read(
                bank,
                slot,
                base,
                numerics,
                window,
                (*time, Some(*side)),
                &label,
            )? {
                Err(status) => Built::status(status, "single_evaluation"),
                Ok((_, side)) => {
                    let segment = segment_on_side(&bank.slots[slot].segments, *time, side)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "{label}: t={time} has no positive-length segment of the series \
                                 on its {} side",
                                if side == AnalysisProbeSide::Before {
                                    "before"
                                } else {
                                    "after"
                                }
                            ))
                        })?;
                    let mut view = bank.view(slot, base, numerics);
                    let (slope, error) = events::one_sided_slope(&mut view, &segment, *time, side)?;
                    let mut built = Built::ok(
                        MetricOutput::Scalar {
                            value: slope,
                            basis: Some("one_sided_richardson".into()),
                            estimated_error: Some(error),
                        },
                        "one_sided_richardson",
                    );
                    built.estimated_error = Some(error);
                    built
                }
            }
        }
        MetricKind::MaximumRateOfChange | MetricKind::MinimumRateOfChange => {
            let kind = if matches!(spec.kind, MetricKind::MaximumRateOfChange) {
                Extremum::Maximum
            } else {
                Extremum::Minimum
            };
            let segments: Vec<Segment> = bank.slots[slot]
                .segments
                .iter()
                .filter(|segment| segment.length() > 0.0)
                .copied()
                .collect();
            let mut view = bank.view(slot, base, numerics);
            let mut derivative = Derivative {
                inner: &mut view,
                segments,
                errors: Vec::new(),
            };
            let outcome = primitives::extremum(&mut derivative, kind, None, numerics)?;
            let error = derivative.errors.iter().copied().fold(0.0, f64::max);
            let mut built = Built::from_outcome(outcome, &spec.kind);
            if let Some(MetricOutput::Scalar {
                basis,
                estimated_error,
                ..
            }) = &mut built.output
            {
                *basis = Some("one_sided_richardson".into());
                *estimated_error = Some(error);
            }
            built.estimated_error = Some(error);
            built
        }
        MetricKind::SeriesValues { times, event_side } => {
            let mut points = Vec::with_capacity(times.len());
            for &time in times {
                let read = point_read(
                    bank,
                    slot,
                    base,
                    numerics,
                    window,
                    (time, *event_side),
                    &label,
                )?;
                let shortened = bank.slots[slot].shortened_at(time);
                points.push(match read {
                    Ok((value, side)) => SeriesPoint {
                        time,
                        status: MetricStatus::Ok,
                        value: Some(value),
                        estimated_error: bank.slots[slot].error_at(time, side),
                        shortened,
                    },
                    Err(status) => SeriesPoint {
                        time,
                        status,
                        value: None,
                        estimated_error: None,
                        shortened: false,
                    },
                });
            }
            Built::ok(MetricOutput::TimeSeries { points }, "pointwise")
        }
        MetricKind::ProbabilityOfCondition {
            condition,
            time,
            event_side,
        } => match point_read(
            bank,
            slot,
            base,
            numerics,
            window,
            (*time, *event_side),
            &label,
        )? {
            Err(status) => Built::status(status, "single_evaluation"),
            Ok((prediction, _)) => Built::ok(
                MetricOutput::Scalar {
                    value: condition_probability(
                        probability.expect("built for every probability metric"),
                        prediction,
                        condition.comparison,
                        condition.threshold,
                    )?,
                    basis: Some(EXACT_BASIS.into()),
                    estimated_error: None,
                },
                EXACT_BASIS,
            ),
        },
    };
    Ok(done(built, base))
}

fn assessments(kind: &MetricKind, states: &[IndicatorState]) -> Built {
    let counts = counts_of(states);
    match kind {
        MetricKind::ConditionFraction { .. } => {
            if counts.unknown > 0 {
                Built::status(MetricStatus::Indeterminate, "unknown_assessment")
            } else {
                Built::ok(
                    MetricOutput::Fraction {
                        numerator: counts.held as f64,
                        denominator: states.len() as f64,
                        value: counts.held as f64 / states.len() as f64,
                        basis: "assessments".into(),
                    },
                    "assessments",
                )
            }
        }
        _ => Built::ok(
            MetricOutput::Indicator {
                state: combine(states, matches!(kind, MetricKind::AllCondition { .. })),
                margin: None,
                assessments: Some(counts),
            },
            "assessments",
        ),
    }
}

// ---------------------------------------------------------------------------------------------
// Sampled schedules
// ---------------------------------------------------------------------------------------------

/// What a sampled metric reads.
pub(crate) struct SampledInputs<'a> {
    pub slots: Vec<SampledSeries>,
    pub ids: Vec<String>,
    pub context: SampledContext<'a>,
    pub numerics: &'a NumericsPolicy,
    /// For `probability_of_condition` on a `sampled_prediction`.
    pub probability: Option<TailSource>,
}

impl SampledInputs<'_> {
    fn slot_of(&self, id: Option<&String>) -> Result<usize> {
        match id {
            None => Ok(0),
            Some(id) => self
                .ids
                .iter()
                .position(|known| known == id)
                .map(|p| p + 1)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "series `{id}` is not declared before it is used"
                    ))
                }),
        }
    }
}

/// A reducer of known samples.
type SampleReducer<'a> = &'a dyn Fn(&[(f64, f64)]) -> Outcome;

/// The known `(time, value)` samples of a slot, or the status the first unavailable or unknown
/// one carries.
fn known_samples(slot: &SampledSeries) -> std::result::Result<Vec<(f64, f64)>, MetricStatus> {
    slot.times
        .iter()
        .zip(&slot.values)
        .map(|(&time, value)| {
            let value = (*value)?;
            value
                .value()
                .map(|v| (time, v))
                .ok_or(MetricStatus::Indeterminate)
        })
        .collect()
}

fn require_linear(interpolation: SampleInterpolation, label: &str) -> Result<()> {
    if interpolation == SampleInterpolation::LinearUpLogDown {
        return Err(MantraError::Validation(format!(
            "{label} is defined on the linear interpolant; linear_up_log_down applies to integral, \
             time_weighted_average and the averages only"
        )));
    }
    Ok(())
}

fn sampled_detection(detection: Option<Detection>, label: &str) -> Result<Detection> {
    match detection {
        Some(Detection::Exact) => Err(MantraError::Validation(format!(
            "{label}: `exact` detection needs a continuous trajectory; a sampled schedule declares \
             visit_time, interval or linear_interpolation"
        ))),
        Some(detection) => Ok(detection),
        None => Err(MantraError::Validation(format!(
            "{label}: an event on a sampled schedule needs an explicit `detection` (visit_time, \
             interval or linear_interpolation): nothing is known between visits"
        ))),
    }
}

fn detection_kind(kind: &MetricKind) -> Option<Detection> {
    match kind {
        MetricKind::FirstAttainment { detection, .. }
        | MetricKind::FirstSustainedAttainment { detection, .. }
        | MetricKind::TimeToCondition { detection, .. }
        | MetricKind::RestrictedEventFreeTime { detection, .. }
        | MetricKind::EpisodeCount { detection, .. }
        | MetricKind::Episodes { detection, .. } => *detection,
        _ => None,
    }
}

fn visit_detection(method: Detection) -> DetectionCertificate {
    DetectionCertificate {
        method: match method {
            Detection::Exact => "exact",
            Detection::VisitTime => "visit_time",
            Detection::Interval => "interval",
            Detection::LinearInterpolation => "linear_interpolation",
        }
        .into(),
        resolution: None,
        certified_minimum_duration: None,
        tangential_contacts: 0,
    }
}

fn value_at(
    slot: &SampledSeries,
    time: f64,
    label: &str,
) -> Result<std::result::Result<Bounded, MetricStatus>> {
    let index = series::schedule_index(&slot.times, time, label)?;
    Ok(slot.values[index])
}

/// Every metric of issue #255 (and every metric on a declared series) on a sampled or observed
/// schedule.
pub(crate) fn sampled_metric(
    inputs: &SampledInputs<'_>,
    spec: &MetricSpec,
    evaluations: usize,
    kinks: &[f64],
) -> Result<MetricResult> {
    let label = format!("metric {}", spec.id);
    let numerics = inputs.numerics;
    let interpolation = inputs.context.interpolation;
    let series_id = spec
        .kind
        .condition()
        .map_or(spec.series.as_ref(), |condition| condition.series.as_ref());
    let index = inputs.slot_of(series_id)?;
    let slot = &inputs.slots[index];
    let reduce_known = |f: SampleReducer<'_>| -> Built {
        match known_samples(slot) {
            Ok(samples) => Built::from_outcome(f(&samples), &spec.kind),
            Err(status) => Built::status(status, "sample_unavailable"),
        }
    };
    let built = match &spec.kind {
        MetricKind::IntegralToInfinity => {
            return Err(MantraError::Unsupported(
                "an integral to infinity reads the continuous trajectory; a sampled schedule has \
                 no tail but an extrapolation, which is not given (issue #237)"
                    .into(),
            ))
        }
        MetricKind::Integral => {
            reduce_known(&|s| primitives::sampled::integral_with(s, interpolation))
        }
        MetricKind::TimeWeightedAverage => {
            reduce_known(&|s| primitives::sampled::time_weighted_average_with(s, interpolation))
        }
        MetricKind::Maximum => {
            reduce_known(&|s| primitives::sampled::extremum(s, Extremum::Maximum, None, numerics))
        }
        MetricKind::Minimum => {
            reduce_known(&|s| primitives::sampled::extremum(s, Extremum::Minimum, None, numerics))
        }
        MetricKind::TimeOfMaximum { tie } => reduce_known(&|s| {
            primitives::sampled::extremum(s, Extremum::Maximum, Some(*tie), numerics)
        }),
        MetricKind::TimeOfMinimum { tie } => reduce_known(&|s| {
            primitives::sampled::extremum(s, Extremum::Minimum, Some(*tie), numerics)
        }),
        MetricKind::FirstCrossing {
            threshold,
            direction,
        } => {
            require_linear(interpolation, &label)?;
            reduce_known(&|s| {
                primitives::sampled::first_crossing(s, *threshold, *direction, numerics)
            })
        }
        MetricKind::DurationAbove {
            threshold,
            boundary,
        }
        | MetricKind::DurationBelow {
            threshold,
            boundary,
        } => {
            require_linear(interpolation, &label)?;
            let above = matches!(spec.kind, MetricKind::DurationAbove { .. });
            reduce_known(&|s| {
                primitives::sampled::duration(s, *threshold, above, *boundary, numerics)
            })
        }
        MetricKind::ValueAtTime { time, .. } => match value_at(slot, *time, "value_at_time")? {
            Ok(value) => match value.value() {
                Some(value) => Built::ok(
                    MetricOutput::Scalar {
                        value,
                        basis: None,
                        estimated_error: None,
                    },
                    "sample_value",
                ),
                None => Built::status(MetricStatus::Indeterminate, "sample_censored"),
            },
            Err(status) => Built::status(status, "sample_value"),
        },
        MetricKind::ConditionAtTime {
            condition, time, ..
        } => match value_at(slot, *time, "condition_at_time")? {
            Ok(value) => Built::ok(
                indicator(
                    visit_state(&value, condition.comparison, condition.threshold),
                    value.value().map(|v| v - condition.threshold),
                ),
                "sample_value",
            ),
            Err(status) => Built::status(status, "sample_value"),
        },
        MetricKind::AnyCondition {
            condition, times, ..
        }
        | MetricKind::AllCondition {
            condition, times, ..
        }
        | MetricKind::ConditionFraction {
            condition, times, ..
        } => {
            let mut states = Vec::with_capacity(times.len());
            let mut status = None;
            for &time in times {
                match value_at(slot, time, "an assessment time")? {
                    Ok(value) => states.push(visit_state(
                        &value,
                        condition.comparison,
                        condition.threshold,
                    )),
                    Err(s) => {
                        status = Some(s);
                        break;
                    }
                }
            }
            match status {
                Some(status) => Built::status(status, "assessment_unavailable"),
                None => assessments(&spec.kind, &states),
            }
        }
        MetricKind::ConditionDurationFraction { condition } => {
            require_linear(interpolation, &label)?;
            match known_samples(slot) {
                Err(status) => Built::status(status, "sample_unavailable"),
                Ok(samples) => {
                    let length = samples[samples.len() - 1].0 - samples[0].0;
                    let held: f64 = events::sampled_truth(
                        &samples,
                        condition.comparison,
                        condition.threshold,
                        numerics,
                    )
                    .iter()
                    .map(|i| i.length())
                    .sum();
                    Built::ok(
                        MetricOutput::Fraction {
                            numerator: held,
                            denominator: length,
                            value: held / length,
                            basis: "duration".into(),
                        },
                        "linear_interpolation",
                    )
                }
            }
        }
        MetricKind::FirstAttainment { condition, .. }
        | MetricKind::FirstSustainedAttainment { condition, .. }
        | MetricKind::TimeToCondition { condition, .. }
        | MetricKind::RestrictedEventFreeTime { condition, .. } => {
            let detection = sampled_detection(detection_kind(&spec.kind), &label)?;
            let first = slot.times[0];
            let last = slot.times[slot.times.len() - 1];
            let (_, window) = event_window(&spec.kind, (first, last)).expect("an event-time kind");
            let from = series::schedule_index(&slot.times, window.origin, "the origin")?;
            let to = series::schedule_index(&slot.times, window.horizon, "the horizon")?;
            if to < from {
                return Err(MantraError::Validation(format!(
                    "{label}: the horizon precedes the origin"
                )));
            }
            let restricted_kind = matches!(spec.kind, MetricKind::RestrictedEventFreeTime { .. });
            if restricted_kind && detection == Detection::Interval {
                return Err(MantraError::Validation(format!(
                    "{label}: a restricted event-free time is not determined by interval \
                     detection; declare visit_time or linear_interpolation"
                )));
            }
            let mut visits = Vec::with_capacity(to - from + 1);
            let mut status = None;
            for k in from..=to {
                match slot.values[k] {
                    Ok(value) => visits.push((slot.times[k], value)),
                    Err(s) => {
                        status = Some(s);
                        break;
                    }
                }
            }
            let observation = match status {
                Some(status) => Err(status),
                None => events::sampled_first_event(
                    &visits,
                    condition.comparison,
                    condition.threshold,
                    window.sustained_for,
                    window.prevalent,
                    detection,
                ),
            };
            match observation {
                Err(status) => Built::status(status, "visit_unavailable"),
                Ok(observation) => {
                    let output = if restricted_kind {
                        match restricted(&observation) {
                            Some(value) => MetricOutput::Scalar {
                                value,
                                basis: None,
                                estimated_error: None,
                            },
                            None => {
                                return Ok(finish(
                                    spec,
                                    Built::status(MetricStatus::Indeterminate, "not_determined"),
                                    evaluations,
                                    numerics,
                                    kinks,
                                    None,
                                ))
                            }
                        }
                    } else {
                        MetricOutput::EventTime {
                            observation,
                            origin: window.origin,
                            horizon: window.horizon - window.origin,
                        }
                    };
                    Built::ok(output, "visits").with_detection(visit_detection(detection))
                }
            }
        }
        MetricKind::CrossingCount {
            threshold,
            direction,
        }
        | MetricKind::TimeOfNthCrossing {
            threshold,
            direction,
            ..
        }
        | MetricKind::LastCrossing {
            threshold,
            direction,
        } => {
            require_linear(interpolation, &label)?;
            match known_samples(slot) {
                Err(status) => Built::status(status, "sample_unavailable"),
                Ok(samples) => {
                    let found =
                        events::sampled_crossings(&samples, *threshold, *direction, numerics);
                    let picked = match &spec.kind {
                        MetricKind::TimeOfNthCrossing { n, .. } => {
                            Some(n.checked_sub(1).and_then(|k| found.get(k)))
                        }
                        MetricKind::LastCrossing { .. } => Some(found.last()),
                        _ => None,
                    };
                    match picked {
                        None => Built::ok(
                            MetricOutput::Count {
                                count: found.len(),
                                unconfirmed_at_end: 0,
                                prevalent_not_counted: 0,
                            },
                            "visit_transitions",
                        ),
                        Some(Some(crossing)) => Built::ok(
                            MetricOutput::Time {
                                time: crossing.time,
                                value: None,
                            },
                            "linear_interpolation",
                        ),
                        Some(None) => Built::status(MetricStatus::NoCrossing, "no_bracket_found"),
                    }
                    .with_detection(visit_detection(Detection::VisitTime))
                }
            }
        }
        MetricKind::EpisodeCount {
            condition,
            events: definition,
            prevalent,
            ..
        }
        | MetricKind::Episodes {
            condition,
            events: definition,
            prevalent,
            ..
        } => {
            let detection = sampled_detection(detection_kind(&spec.kind), &label)?;
            if detection == Detection::Interval {
                return Err(MantraError::Validation(format!(
                    "{label}: episodes on a sampled schedule are delimited at visits \
                     (visit_time) or by the interpolant (linear_interpolation); interval \
                     detection leaves their spans undetermined"
                )));
            }
            let exit = events::exit_threshold(
                condition.comparison,
                condition.threshold,
                definition.as_ref(),
                &spec.id,
            )?;
            let mut visits = Vec::with_capacity(slot.times.len());
            let mut status = None;
            for (k, &time) in slot.times.iter().enumerate() {
                match slot.values[k] {
                    Ok(value) => visits.push((time, value)),
                    Err(s) => {
                        status = Some(s);
                        break;
                    }
                }
            }
            let raw = match status {
                Some(status) => Err(status),
                None => events::sampled_raw_episodes(
                    &visits,
                    condition.comparison,
                    condition.threshold,
                    exit,
                    detection,
                ),
            };
            match raw {
                Err(status) => Built::status(status, "visit_unavailable"),
                Ok(raw) => {
                    let episodes =
                        events::delimit(raw, definition.as_ref(), prevalent.unwrap_or_default());
                    Built::ok(
                        episodes_output(
                            episodes,
                            matches!(spec.kind, MetricKind::EpisodeCount { .. }),
                        ),
                        "visits",
                    )
                    .with_detection(visit_detection(detection))
                }
            }
        }
        MetricKind::ExcessIntegral { threshold } | MetricKind::DeficitIntegral { threshold } => {
            require_linear(interpolation, &label)?;
            let sign = if matches!(spec.kind, MetricKind::ExcessIntegral { .. }) {
                1.0
            } else {
                -1.0
            };
            match known_samples(slot) {
                Err(status) => Built::status(status, "sample_unavailable"),
                Ok(samples) => Built::ok(
                    MetricOutput::Scalar {
                        value: events::sampled_burden(&samples, *threshold, sign),
                        basis: None,
                        estimated_error: None,
                    },
                    "linear_interpolation",
                ),
            }
        }
        MetricKind::ChangeFromReferenceAtTime {
            reference,
            direction,
            time,
            ..
        }
        | MetricKind::PercentChangeFromReferenceAtTime {
            reference,
            direction,
            time,
            ..
        } => {
            let percent = matches!(
                spec.kind,
                MetricKind::PercentChangeFromReferenceAtTime { .. }
            );
            let transform = change_transform(*direction, percent, reference);
            let resolved =
                series::sampled_reference(&label, index, slot, reference, &inputs.context)?;
            match value_at(slot, *time, "the assessment time")? {
                Err(status) => Built::status(status, "sample_value"),
                Ok(value) => match (value.value(), resolved.at(*time, AnalysisProbeSide::After)) {
                    (_, Err(status)) => Built::status(status, "reference_unavailable"),
                    (None, _) => Built::status(MetricStatus::Indeterminate, "sample_censored"),
                    (Some(_), Ok(r)) if percent && r == 0.0 => {
                        Built::status(MetricStatus::ReferenceZero, "reference_unavailable")
                    }
                    (Some(y), Ok(r)) => Built::ok(
                        MetricOutput::Scalar {
                            value: series::change(&transform, y, r),
                            basis: None,
                            estimated_error: None,
                        },
                        "sample_value",
                    ),
                },
            }
        }
        MetricKind::SlopeAtTime { .. }
        | MetricKind::MaximumRateOfChange
        | MetricKind::MinimumRateOfChange => {
            return Err(MantraError::Unsupported(format!(
            "{label}: a sampled schedule has no time derivative between its samples; slopes and \
                 rates of change need a continuous_prediction trajectory"
        )))
        }
        MetricKind::SeriesValues { times, .. } => {
            let mut points = Vec::with_capacity(times.len());
            for &time in times {
                let position = series::schedule_index(&slot.times, time, "a series_values time")?;
                let shortened = slot.shortened[position];
                points.push(match slot.values[position] {
                    Ok(value) => match value.value() {
                        Some(value) => SeriesPoint {
                            time,
                            status: MetricStatus::Ok,
                            value: Some(value),
                            estimated_error: None,
                            shortened,
                        },
                        None => SeriesPoint {
                            time,
                            status: MetricStatus::Indeterminate,
                            value: None,
                            estimated_error: None,
                            shortened,
                        },
                    },
                    Err(status) => SeriesPoint {
                        time,
                        status,
                        value: None,
                        estimated_error: None,
                        shortened: false,
                    },
                });
            }
            Built::ok(MetricOutput::TimeSeries { points }, "pointwise")
        }
        MetricKind::ProbabilityOfCondition {
            condition, time, ..
        } => match value_at(slot, *time, "probability_of_condition")? {
            Err(status) => Built::status(status, "sample_value"),
            Ok(value) => match (
                value.value(),
                inputs
                    .probability
                    .as_ref()
                    .expect("built for every probability metric"),
            ) {
                (None, _) => Built::status(MetricStatus::Indeterminate, "sample_censored"),
                (Some(_), TailSource::Composite(tails)) => {
                    let (value, basis) = tails.probability(
                        *time,
                        condition.series.as_deref(),
                        condition.comparison,
                        condition.threshold,
                    )?;
                    Built::ok(
                        MetricOutput::Scalar {
                            value,
                            basis: Some(basis.into()),
                            estimated_error: None,
                        },
                        basis,
                    )
                }
                (Some(prediction), TailSource::Law(context)) => Built::ok(
                    MetricOutput::Scalar {
                        value: condition_probability(
                            context,
                            prediction,
                            condition.comparison,
                            condition.threshold,
                        )?,
                        basis: Some(EXACT_BASIS.into()),
                        estimated_error: None,
                    },
                    EXACT_BASIS,
                ),
            },
        },
    };
    Ok(finish(spec, built, evaluations, numerics, kinks, None))
}
