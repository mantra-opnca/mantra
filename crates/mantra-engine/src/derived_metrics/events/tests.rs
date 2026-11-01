//! The issue #255 event algebra on analytic functions, against closed forms and against the
//! independent references in `mantra_reference::derived_events` (dense scan with bisection and
//! Gauss–Legendre: no algorithm shared with the engine). Each test names the wrong
//! implementation it would catch.

use super::*;
use crate::derived_metrics::primitives::{integral, Segment};
use crate::derived_metrics::request::{
    ChangeDirection, IncompleteWindowPolicy, ReferenceSpec, Refractory, SeriesSpec,
    SeriesTransform, WindowAlignment,
};
use crate::derived_metrics::series::{Bounded, SeriesBank};
use mantra_data::SubjectEvents;
use mantra_reference::derived_events as reference;
use mantra_types::{math, SubjectId};
use std::f64::consts::PI;

struct Analytic<F: Fn(f64) -> f64> {
    segments: Vec<Segment>,
    f: F,
    calls: usize,
}

impl<F: Fn(f64) -> f64> Sampler for Analytic<F> {
    fn segments(&self) -> &[Segment] {
        &self.segments
    }
    fn eval(&mut self, points: &[(f64, AnalysisProbeSide)]) -> Result<Vec<f64>> {
        self.calls += points.len();
        Ok(points
            .iter()
            .map(|&(t, side)| match side {
                AnalysisProbeSide::Before => (self.f)(t.next_down()),
                AnalysisProbeSide::After => (self.f)(t),
            })
            .collect())
    }
    fn evaluations(&self) -> usize {
        self.calls
    }
}

fn spans<F: Fn(f64) -> f64>(spans: &[(f64, f64)], f: F) -> Analytic<F> {
    Analytic {
        segments: spans
            .iter()
            .map(|&(start, end)| Segment {
                start,
                end,
                left: AnalysisProbeSide::After,
                right: AnalysisProbeSide::Before,
            })
            .collect(),
        f,
        calls: 0,
    }
}

fn numerics() -> NumericsPolicy {
    NumericsPolicy::default()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn empty_subject() -> SubjectEvents {
    SubjectEvents {
        subject: SubjectId("s".into()),
        events: Vec::new(),
    }
}

#[test]
fn a_sinusoid_has_the_known_crossings_in_order_and_direction() {
    // sin t through 0.5 on [0, 4 pi]: rising at pi/6 + 2k pi, falling at 5 pi/6 + 2k pi. A reducer
    // that kept only the first crossing, or lost direction, fails here.
    let mut s = spans(&[(0.0, 4.0 * PI)], math::sin);
    let DirectedCrossings {
        crossings: all,
        tangential: contacts,
        converged,
        ..
    } = directed_crossings(&mut s, 0.5, CrossingDirection::Either, &numerics())
        .unwrap()
        .unwrap();
    assert!(converged);
    assert_eq!(contacts, 0);
    let expected = [
        (PI / 6.0, true),
        (5.0 * PI / 6.0, false),
        (13.0 * PI / 6.0, true),
        (17.0 * PI / 6.0, false),
    ];
    assert_eq!(all.len(), 4);
    for (crossing, (time, rising)) in all.iter().zip(expected) {
        assert!(
            close(crossing.time, time, 1e-9),
            "{} vs {time}",
            crossing.time
        );
        assert_eq!(crossing.rising, rising);
    }
    let f = math::sin;
    let independent = reference::crossings(
        &[reference::Piece {
            start: 0.0,
            end: 4.0 * PI,
            f: &f,
        }],
        0.5,
        4000,
    );
    assert_eq!(independent.len(), all.len());
    for (a, b) in all.iter().zip(&independent) {
        assert!(close(a.time, b.0, 1e-8) && a.rising == b.1);
    }
    let mut s = spans(&[(0.0, 4.0 * PI)], math::sin);
    let rising = directed_crossings(&mut s, 0.5, CrossingDirection::Rising, &numerics())
        .unwrap()
        .unwrap()
        .crossings;
    assert_eq!(rising.len(), 2);
}

#[test]
fn a_jump_across_the_threshold_is_an_edge_at_the_boundary_not_a_root() {
    // 0 before t = 1 and 2 after (a bolus-like jump): the condition y > 1 starts at the jump,
    // with a `Jump` edge. A root finder run across the boundary would place it inside (0, 1).
    let f = |t: f64| if t < 1.0 { 0.0 } else { 2.0 };
    let mut s = spans(&[(0.0, 1.0), (1.0, 2.0)], f);
    let truth = truth(&mut s, Comparison::GreaterThan, 1.0, &numerics(), None)
        .unwrap()
        .unwrap();
    assert_eq!(truth.intervals.len(), 1);
    let interval = truth.intervals[0];
    assert_eq!(interval.start, 1.0);
    assert_eq!(interval.start_edge, Edge::Jump);
    assert_eq!(interval.end_edge, Edge::DomainEnd);
}

#[test]
fn a_tangential_touch_is_contact_never_an_attainment() {
    // (t - 1)^2 + 0.5 touches 0.5 at t = 1 from above and leaves. `y <= 0.5` holds at one
    // instant only: no episode, no event, one contact. Counting the touch would invent a
    // responder.
    let f = |t: f64| (t - 1.0) * (t - 1.0) + 0.5;
    let mut s = spans(&[(0.0, 2.0)], f);
    let truth = truth(&mut s, Comparison::LessThanOrEqual, 0.5, &numerics(), None)
        .unwrap()
        .unwrap();
    assert!(truth.intervals.is_empty(), "{:?}", truth.intervals);
    assert!(truth.tangential >= 1);
    let (event, _) = first_event(&truth, 0.0, 2.0, None, PrevalentConvention::AlreadyMet);
    assert_eq!(event, EventTimeObservation::RightCensored { time: 2.0 });
}

#[test]
fn a_plateau_on_the_threshold_counts_for_a_non_strict_comparison_only() {
    // 1 + t on [0, 1], then flat at 2 on [1, 3], then falling: `>= 2` holds on [1, 3], `> 2` on
    // nothing. Conflating the two equality conventions fails one of the assertions.
    let f = |t: f64| {
        if t < 1.0 {
            1.0 + t
        } else if t <= 3.0 {
            2.0
        } else {
            2.0 - (t - 3.0)
        }
    };
    let mut s = spans(&[(0.0, 4.0)], f);
    let ge = truth(
        &mut s,
        Comparison::GreaterThanOrEqual,
        2.0,
        &numerics(),
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(ge.intervals.len(), 1);
    assert!(close(ge.intervals[0].start, 1.0, 1e-6) && close(ge.intervals[0].end, 3.0, 1e-6));
    let mut s = spans(&[(0.0, 4.0)], f);
    let gt = truth(&mut s, Comparison::GreaterThan, 2.0, &numerics(), None)
        .unwrap()
        .unwrap();
    assert!(gt.intervals.is_empty());
}

#[test]
fn a_narrow_excursion_is_missed_by_the_default_grid_and_seen_under_a_declared_dwell() {
    // A spike of half-width 0.01 at t = 5.15 sits between grid nodes (spacing 10/32, nodes at
    // 5.0 and 5.3125) and is invisible at both: the default grid sees nothing above 0.5, which the
    // certificate's resolution states. Declaring a dwell of 0.005 refines the grid until the
    // excursion (about 0.017 long above 0.5) contains a node.
    let f = |t: f64| math::exp(-((t - 5.15) / 0.01).powi(2));
    let mut s = spans(&[(0.0, 10.0)], f);
    let coarse = truth(&mut s, Comparison::GreaterThan, 0.5, &numerics(), None)
        .unwrap()
        .unwrap();
    assert!(coarse.intervals.is_empty());
    assert!(close(coarse.resolution, 10.0 / 32.0, 1e-12));
    let mut s = spans(&[(0.0, 10.0)], f);
    let fine = truth(
        &mut s,
        Comparison::GreaterThan,
        0.5,
        &numerics(),
        Some(0.005),
    )
    .unwrap()
    .unwrap();
    assert_eq!(fine.intervals.len(), 1);
    assert!(fine.resolution <= 0.005);
    let half = 0.01 * math::ln(2.0).sqrt();
    assert!(close(fine.intervals[0].start, 5.15 - half, 1e-8));
    assert!(close(fine.intervals[0].end, 5.15 + half, 1e-8));
}

#[test]
fn time_to_condition_censors_at_the_horizon_and_respects_prevalence() {
    // y = t on [0, 10]: `y >= 4` first holds at 4. From origin 0 it is an exact event at 4; with
    // threshold 20 it never holds and is right-censored at the horizon (not a failure, not
    // dropped); from origin 5 the condition already holds.
    let mut s = spans(&[(0.0, 10.0)], |t| t);
    let t = truth(
        &mut s,
        Comparison::GreaterThanOrEqual,
        4.0,
        &numerics(),
        None,
    )
    .unwrap()
    .unwrap();
    let (event, _) = first_event(&t, 0.0, 10.0, None, PrevalentConvention::AlreadyMet);
    match event {
        EventTimeObservation::ExactEvent { time } => assert!(close(time, 4.0, 1e-9)),
        other => panic!("{other:?}"),
    }
    let mut s = spans(&[(0.0, 10.0)], |t| t);
    let never = truth(
        &mut s,
        Comparison::GreaterThanOrEqual,
        20.0,
        &numerics(),
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        first_event(&never, 0.0, 10.0, None, PrevalentConvention::AlreadyMet).0,
        EventTimeObservation::RightCensored { time: 10.0 }
    );
    assert_eq!(
        restricted(&EventTimeObservation::RightCensored { time: 10.0 }),
        Some(10.0)
    );
    let mut s = spans(&[(5.0, 10.0)], |t| t);
    let prevalent = truth(
        &mut s,
        Comparison::GreaterThanOrEqual,
        4.0,
        &numerics(),
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        first_event(&prevalent, 5.0, 10.0, None, PrevalentConvention::AlreadyMet).0,
        EventTimeObservation::AlreadyMetAtStart
    );
    assert_eq!(
        first_event(
            &prevalent,
            5.0,
            10.0,
            None,
            PrevalentConvention::CountAsIncident
        )
        .0,
        EventTimeObservation::ExactEvent { time: 0.0 }
    );
}

#[test]
fn a_sustained_attainment_skips_short_stretches_and_censors_at_horizon_minus_duration() {
    // sin t > 0.5 holds on stretches of length 2 pi / 3 ~ 2.09. Sustained for 1 the first stretch
    // qualifies; sustained for 3 none does, and no start after 4 pi - 3 could be confirmed.
    let mut s = spans(&[(0.0, 4.0 * PI)], math::sin);
    let t = truth(&mut s, Comparison::GreaterThan, 0.5, &numerics(), Some(1.0))
        .unwrap()
        .unwrap();
    match first_event(
        &t,
        0.0,
        4.0 * PI,
        Some(1.0),
        PrevalentConvention::AlreadyMet,
    )
    .0
    {
        EventTimeObservation::ExactEvent { time } => assert!(close(time, PI / 6.0, 1e-9)),
        other => panic!("{other:?}"),
    }
    assert_eq!(
        first_event(
            &t,
            0.0,
            4.0 * PI,
            Some(3.0),
            PrevalentConvention::AlreadyMet
        )
        .0,
        EventTimeObservation::RightCensored {
            time: 4.0 * PI - 3.0
        }
    );
}

#[test]
fn hysteresis_dwell_and_refractory_change_the_count_as_declared() {
    // sin t + 0.2 sin 12t around 0.5 on [0, 4 pi]: the fast ripple (slope up to 2.4 against the
    // slow 0.87) re-crosses 0.5 near each slow crossing. Without hysteresis the raw episodes
    // include those flickers; an exit threshold of 0.0 holds an episode through them, leaving one
    // per slow cycle (2). A refractory of 7 from entry then merges the second into the first (1).
    // The grid is refined to 0.02 so the ripple itself is resolved: this tests the event
    // definition, not the grid.
    let f = |t: f64| math::sin(t) + 0.2 * math::sin(12.0 * t);
    let episodes_with = |events: Option<EventDefinition>| -> Vec<Episode> {
        let exit = exit_threshold(Comparison::GreaterThan, 0.5, events.as_ref(), "test").unwrap();
        let spacing = Some(
            events
                .as_ref()
                .and_then(|e| e.minimum_dwell)
                .unwrap_or(0.02)
                .min(0.02),
        );
        let mut s = spans(&[(0.0, 4.0 * PI)], f);
        let entry = truth(&mut s, Comparison::GreaterThan, 0.5, &numerics(), spacing)
            .unwrap()
            .unwrap();
        let mut s = spans(&[(0.0, 4.0 * PI)], f);
        let keep = truth(&mut s, Comparison::GreaterThan, exit, &numerics(), spacing)
            .unwrap()
            .unwrap();
        delimit(
            raw_episodes(&entry.intervals, &keep.intervals),
            events.as_ref(),
            PrevalentConvention::AlreadyMet,
        )
    };
    let raw = episodes_with(None);
    assert!(raw.iter().filter(|e| e.counted).count() > 2, "{raw:?}");
    let reference_raw = reference::level_set(
        &[reference::Piece {
            start: 0.0,
            end: 4.0 * PI,
            f: &f,
        }],
        reference::Comparison::Gt,
        0.5,
        20000,
    );
    assert_eq!(raw.len(), reference_raw.len());
    for (ours, theirs) in raw.iter().zip(&reference_raw) {
        assert!(close(ours.start, theirs.0, 1e-7) && close(ours.end, theirs.1, 1e-7));
    }
    let held = episodes_with(Some(EventDefinition {
        exit_threshold: Some(0.0),
        minimum_dwell: None,
        refractory: None,
    }));
    assert_eq!(held.iter().filter(|e| e.counted).count(), 2, "{held:?}");
    let merged = episodes_with(Some(EventDefinition {
        exit_threshold: Some(0.0),
        minimum_dwell: None,
        refractory: Some(Refractory {
            duration: 7.0,
            from: RefractoryAnchor::Entry,
        }),
    }));
    assert_eq!(merged.iter().filter(|e| e.counted).count(), 1);
    assert_eq!(merged[0].merged, 1);
    assert!(merged[0].time_in_condition < merged[0].span);
    // A dwell longer than every flicker but shorter than a slow stretch keeps only the slow
    // stretches (at least one per slow cycle), each at least as long as the dwell.
    let dwelt = episodes_with(Some(EventDefinition {
        exit_threshold: None,
        minimum_dwell: Some(0.6),
        refractory: None,
    }));
    assert!(dwelt.len() < raw.len());
    assert!(dwelt.iter().all(|e| e.span >= 0.6));
}

#[test]
fn an_exit_threshold_on_the_true_side_is_refused() {
    let events = EventDefinition {
        exit_threshold: Some(0.7),
        minimum_dwell: None,
        refractory: None,
    };
    assert!(exit_threshold(Comparison::GreaterThan, 0.5, Some(&events), "m").is_err());
    assert!(exit_threshold(Comparison::LessThan, 0.8, Some(&events), "m").is_err());
}

#[test]
fn the_excess_burden_matches_an_independent_quadrature() {
    // integral max(sin t - 0.5, 0) over [0, 2 pi] = 2 cos(pi/6) - (2 pi / 3) 0.5 exactly. The
    // engine integrates on a partition split at its own crossings.
    let exact = 2.0 * math::cos(PI / 6.0) - (2.0 * PI / 3.0) * 0.5;
    let mut s = spans(&[(0.0, 2.0 * PI)], math::sin);
    let found = primitives::crossings_of(&mut s, 0.5, &numerics())
        .unwrap()
        .unwrap();
    let cuts: Vec<f64> = found.iter().map(|c| c.time).collect();
    let segments = crate::derived_metrics::series::split_segments(&s.segments.clone(), &cuts);
    let mut clipped = crate::derived_metrics::series::Clipped {
        inner: &mut s,
        segments,
        threshold: 0.5,
        sign: 1.0,
    };
    let value = integral(&mut clipped, &numerics()).unwrap().value.unwrap();
    assert!(close(value, exact, 1e-7), "{value} vs {exact}");
    let f = math::sin;
    let independent = reference::burden(
        &[reference::Piece {
            start: 0.0,
            end: 2.0 * PI,
            f: &f,
        }],
        0.5,
        1.0,
        64,
    );
    assert!(close(independent, exact, 1e-9));
}

#[test]
fn one_sided_slopes_differ_across_a_kink() {
    // |t - 1| has slope -1 on the left of 1 and +1 on the right; exp(-t) has slope -e^-1 at 1.
    let segments = [
        Segment {
            start: 0.0,
            end: 1.0,
            left: AnalysisProbeSide::After,
            right: AnalysisProbeSide::Before,
        },
        Segment {
            start: 1.0,
            end: 2.0,
            left: AnalysisProbeSide::After,
            right: AnalysisProbeSide::Before,
        },
    ];
    let mut s = spans(&[(0.0, 1.0), (1.0, 2.0)], |t| (t - 1.0).abs());
    let (left, _) = one_sided_slope(&mut s, &segments[0], 1.0, AnalysisProbeSide::Before).unwrap();
    let (right, _) = one_sided_slope(&mut s, &segments[1], 1.0, AnalysisProbeSide::After).unwrap();
    assert!(close(left, -1.0, 1e-9) && close(right, 1.0, 1e-9));
    let mut s = spans(&[(0.0, 2.0)], |t| math::exp(-t));
    let (slope, error) =
        one_sided_slope(&mut s, &segments[1], 1.0, AnalysisProbeSide::After).unwrap();
    assert!(close(slope, -math::exp(-1.0), 1e-9), "{slope}");
    assert!(error < 1e-8);
}

#[test]
fn moving_and_cumulative_averages_match_independent_quadrature() {
    // y = exp(-t/4) with a jump of +1 at t = 3 (a second dose): the trailing 2-hour average and
    // the cumulative average from 0, read at several times, against Gauss–Legendre on the pieces.
    let f = |t: f64| math::exp(-t / 4.0) + if t >= 3.0 { 1.0 } else { 0.0 };
    let mut base = spans(&[(0.0, 3.0), (3.0, 10.0)], f);
    let specs = vec![
        SeriesSpec {
            id: "avg2".into(),
            source: None,
            transform: SeriesTransform::MovingTimeAverage {
                width: 2.0,
                alignment: WindowAlignment::Trailing,
                incomplete_window: IncompleteWindowPolicy::NonEvaluable,
            },
        },
        SeriesSpec {
            id: "cum".into(),
            source: None,
            transform: SeriesTransform::CumulativeTimeAverage { origin: 0.0 },
        },
    ];
    let subject = empty_subject();
    let mut bank = SeriesBank::build(
        &specs,
        &mut base,
        (0.0, 10.0),
        &[3.0],
        &subject,
        &numerics(),
    )
    .unwrap();
    assert_eq!(bank.slots[1].domain, (2.0, 10.0));
    assert!(
        bank.slots[1].kinks.contains(&5.0),
        "a jump leaves the window at 3 + 2"
    );
    let low = |t: f64| math::exp(-t / 4.0);
    let high = |t: f64| math::exp(-t / 4.0) + 1.0;
    let pieces = [
        reference::Piece {
            start: 0.0,
            end: 3.0,
            f: &low,
        },
        reference::Piece {
            start: 3.0,
            end: 10.0,
            f: &high,
        },
    ];
    let times = [2.0, 3.0, 4.0, 5.0, 7.5, 10.0];
    let points: Vec<(f64, AnalysisProbeSide)> = times
        .iter()
        .map(|&t| (t, AnalysisProbeSide::After))
        .collect();
    let moving = bank.eval(1, &mut base, &numerics(), &points).unwrap();
    let cumulative = bank.eval(2, &mut base, &numerics(), &points).unwrap();
    for (k, &t) in times.iter().enumerate() {
        let want = reference::window_average(&pieces, t - 2.0, t, 32);
        assert!(
            close(moving[k], want, 1e-8),
            "moving at {t}: {} vs {want}",
            moving[k]
        );
        let want = reference::window_average(&pieces, 0.0, t, 32);
        assert!(close(cumulative[k], want, 1e-8), "cumulative at {t}");
    }
    // Parity: the batched prefix-integral reading equals integrating each window on its own.
    for &t in &times {
        let window: Vec<(f64, f64)> = if t - 2.0 < 3.0 && 3.0 < t {
            vec![(t - 2.0, 3.0), (3.0, t)]
        } else {
            vec![(t - 2.0, t)]
        };
        let mut direct = spans(&window, f);
        let alone = integral(&mut direct, &numerics()).unwrap().value.unwrap() / 2.0;
        let batched = bank
            .eval(1, &mut base, &numerics(), &[(t, AnalysisProbeSide::After)])
            .unwrap()[0];
        assert!(close(alone, batched, 1e-8), "parity at {t}");
    }
}

#[test]
fn a_percent_change_from_a_trajectory_reference_and_its_zero_reference() {
    // y = 10 exp(-t / 5): percent decrease from y(0) is 100 (1 - exp(-t / 5)); >= 50 first at
    // 5 ln 2. A reference of exactly zero is a typed status, never infinity.
    let mut base = spans(&[(0.0, 20.0)], |t| 10.0 * math::exp(-t / 5.0));
    let specs = vec![SeriesSpec {
        id: "pct".into(),
        source: None,
        transform: SeriesTransform::PercentChangeFromReference {
            reference: ReferenceSpec::TrajectoryValue {
                time: 0.0,
                event_side: None,
            },
            direction: ChangeDirection::Decrease,
        },
    }];
    let subject = empty_subject();
    let mut bank =
        SeriesBank::build(&specs, &mut base, (0.0, 20.0), &[], &subject, &numerics()).unwrap();
    let policy = numerics();
    let mut view = bank.view(1, &mut base, &policy);
    let t = truth(
        &mut view,
        Comparison::GreaterThanOrEqual,
        50.0,
        &policy,
        None,
    )
    .unwrap()
    .unwrap();
    assert!(close(t.intervals[0].start, 5.0 * math::ln(2.0), 1e-8));
    let mut zero = spans(&[(0.0, 20.0)], |t| t);
    let bank =
        SeriesBank::build(&specs, &mut zero, (0.0, 20.0), &[], &subject, &numerics()).unwrap();
    assert_eq!(
        bank.status_over(1, 0.0, 20.0),
        Some(MetricStatus::ReferenceZero)
    );
}

// ---- sampled schedules --------------------------------------------------------------------

fn visits(values: &[f64]) -> Vec<(f64, Bounded)> {
    values
        .iter()
        .enumerate()
        .map(|(k, &v)| (k as f64 * 7.0, Bounded::known(v)))
        .collect()
}

#[test]
fn visit_detection_reports_the_visit_the_interval_or_an_interpolated_time() {
    // Weekly visits 0, 7, 14, 21 with values 10, 20, 60, 80 and `>= 50`: first seen at day 14,
    // in (7, 14] as an interval, and at 7 + 7 (30/40) = 12.25 interpolated.
    let v = visits(&[10.0, 20.0, 60.0, 80.0]);
    let at = |d| {
        sampled_first_event(
            &v,
            Comparison::GreaterThanOrEqual,
            50.0,
            None,
            PrevalentConvention::AlreadyMet,
            d,
        )
        .unwrap()
    };
    assert_eq!(
        at(Detection::VisitTime),
        EventTimeObservation::DetectedAtVisit { time: 14.0 }
    );
    assert_eq!(
        at(Detection::Interval),
        EventTimeObservation::IntervalCensored {
            lower: 7.0,
            upper: 14.0
        }
    );
    match at(Detection::LinearInterpolation) {
        EventTimeObservation::Interpolated { time } => assert!(close(time, 12.25, 1e-12)),
        other => panic!("{other:?}"),
    }
    assert_eq!(
        reference::first_qualifying_visit(
            &[10.0, 20.0, 60.0, 80.0],
            reference::Comparison::Ge,
            50.0
        ),
        Some(2)
    );
}

#[test]
fn a_censored_visit_is_settled_by_its_limit_or_left_unknown() {
    // A sample removed below an LLOQ of 5 is known to satisfy `y < 10` (the limit is below the
    // threshold) and to fail `y > 10`; against `y < 2` it is unknown. Treating it as a value at
    // the limit, or as missing, gets one of these wrong.
    let below = Bounded::below(5.0);
    assert_eq!(
        visit_state(&below, Comparison::LessThan, 10.0),
        IndicatorState::True
    );
    assert_eq!(
        visit_state(&below, Comparison::LessThan, 5.0),
        IndicatorState::True
    );
    assert_eq!(
        visit_state(&below, Comparison::GreaterThan, 10.0),
        IndicatorState::False
    );
    assert_eq!(
        visit_state(&below, Comparison::LessThan, 2.0),
        IndicatorState::Unknown
    );
    // An unknown visit between a known non-qualifying and a qualifying one widens the interval
    // even under visit-time detection.
    let schedule = vec![
        (0.0, Bounded::known(1.0)),
        (7.0, Bounded::unknown()),
        (14.0, Bounded::known(9.0)),
    ];
    assert_eq!(
        sampled_first_event(
            &schedule,
            Comparison::GreaterThan,
            5.0,
            None,
            PrevalentConvention::AlreadyMet,
            Detection::VisitTime
        )
        .unwrap(),
        EventTimeObservation::IntervalCensored {
            lower: 0.0,
            upper: 14.0
        }
    );
}

#[test]
fn no_qualifying_visit_is_right_censored_at_the_last_known_visit() {
    let v = visits(&[10.0, 20.0, 30.0]);
    assert_eq!(
        sampled_first_event(
            &v,
            Comparison::GreaterThanOrEqual,
            50.0,
            None,
            PrevalentConvention::AlreadyMet,
            Detection::Interval
        )
        .unwrap(),
        EventTimeObservation::RightCensored { time: 14.0 }
    );
    let prevalent = visits(&[60.0, 20.0]);
    assert_eq!(
        sampled_first_event(
            &prevalent,
            Comparison::GreaterThanOrEqual,
            50.0,
            None,
            PrevalentConvention::AlreadyMet,
            Detection::Interval
        )
        .unwrap(),
        EventTimeObservation::AlreadyMetAtStart
    );
}

#[test]
fn sampled_episodes_with_hysteresis_match_an_independent_count() {
    // A noisy visit sequence around 50: entry at >= 50, held while >= 40. Raw (exit 50) and held
    // episodes against the reference's visit episodes.
    let values = [30.0, 55.0, 45.0, 52.0, 35.0, 60.0, 41.0, 58.0, 20.0];
    let v = visits(&values);
    for exit in [50.0, 40.0] {
        let raw = sampled_raw_episodes(
            &v,
            Comparison::GreaterThanOrEqual,
            50.0,
            exit,
            Detection::VisitTime,
        )
        .unwrap();
        let independent = reference::visit_episodes(&values, reference::Comparison::Ge, 50.0, exit);
        assert_eq!(raw.len(), independent.len(), "exit {exit}");
        for (ours, theirs) in raw.iter().zip(&independent) {
            assert_eq!(ours.start, v[theirs.0].0);
            assert_eq!(ours.end, theirs.1.map_or(v[v.len() - 1].0, |m| v[m].0));
        }
    }
    let held = sampled_raw_episodes(
        &v,
        Comparison::GreaterThanOrEqual,
        50.0,
        40.0,
        Detection::VisitTime,
    )
    .unwrap();
    assert_eq!(held.len(), 2);
}

#[test]
fn linear_burden_of_samples_is_the_clipped_trapezoid() {
    // (0, 0), (1, 2), (2, 0) against 1: two triangles of height 1 and base 0.5 each -> 0.5.
    let samples = [(0.0, 0.0), (1.0, 2.0), (2.0, 0.0)];
    assert!(close(sampled_burden(&samples, 1.0, 1.0), 0.5, 1e-15));
    assert!(close(sampled_burden(&samples, 1.0, -1.0), 0.5, 1e-15));
}
