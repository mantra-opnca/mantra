//! Metric reducers on analytic functions with known answers. No kernel is involved: each test
//! states the true value it must reproduce, including the adversarial shapes issue #64 names.

use super::*;
use mantra_types::math;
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
                // A `Before` read is the left limit at a discontinuity.
                AnalysisProbeSide::Before => (self.f)(t.next_down()),
                AnalysisProbeSide::After => (self.f)(t),
            })
            .collect())
    }
    fn evaluations(&self) -> usize {
        self.calls
    }
}

fn one<F: Fn(f64) -> f64>(start: f64, end: f64, f: F) -> Analytic<F> {
    many(&[(start, end)], f)
}

fn many<F: Fn(f64) -> f64>(spans: &[(f64, f64)], f: F) -> Analytic<F> {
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

#[test]
fn integral_of_sine_over_half_period_is_two() {
    let out = integral(&mut one(0.0, PI, math::sin), &numerics()).unwrap();
    assert_eq!(out.status, MetricStatus::Ok);
    assert!((out.value.unwrap() - 2.0).abs() < 1e-7, "{:?}", out.value);
    assert!(out.effort.evaluations > 0);
}

#[test]
fn integral_adds_segments_across_a_jump() {
    // exp(-t) restarted at 1 after t=2 (a bolus-like jump): exact area is
    // (1 - e^-2) + (1 - e^-2) over the two spans.
    let f = |t: f64| {
        if t < 2.0 {
            math::exp(-t)
        } else {
            math::exp(-(t - 2.0))
        }
    };
    let out = integral(&mut many(&[(0.0, 2.0), (2.0, 4.0)], f), &numerics()).unwrap();
    let exact = 2.0 * (1.0 - math::exp(-2.0_f64));
    assert!((out.value.unwrap() - exact).abs() < 1e-7);
}

#[test]
fn integral_refines_a_narrow_feature_the_grid_undersamples() {
    let f = |t: f64| math::exp(-(t - 5.1).powi(2) / 0.001);
    let out = integral(&mut one(0.0, 10.0, f), &numerics()).unwrap();
    let exact = (PI * 0.001_f64).sqrt();
    assert!((out.value.unwrap() - exact).abs() < 1e-6, "{:?}", out.value);
    assert!(out.effort.refinements > 1);
}

#[test]
fn integral_reports_not_converged_when_refinement_is_capped() {
    let strict = NumericsPolicy {
        absolute_tolerance: 1e-14,
        relative_tolerance: 0.0,
        maximum_refinements: 1,
        ..NumericsPolicy::default()
    };
    let f = |t: f64| math::exp(-(t - 5.1).powi(2) / 0.001);
    let out = integral(&mut one(0.0, 10.0, f), &strict).unwrap();
    assert_eq!(out.status, MetricStatus::NotConverged);
    assert!(out.value.is_some());
}

#[test]
fn time_weighted_average_is_integral_over_window_length() {
    let out = time_weighted_average(&mut one(0.0, PI, math::sin), &numerics()).unwrap();
    assert!((out.value.unwrap() - 2.0 / PI).abs() < 1e-7);
}

#[test]
fn empty_window_is_a_typed_status_not_a_number() {
    let out = integral(&mut one(3.0, 3.0, |_| 1.0), &numerics()).unwrap();
    assert_eq!(out.status, MetricStatus::EmptyWindow);
    assert_eq!(out.value, None);
}

#[test]
fn non_finite_trajectory_is_a_typed_status() {
    let out = extremum(
        &mut one(0.0, 1.0, |t| if t > 0.5 { f64::NAN } else { t }),
        Extremum::Maximum,
        None,
        &numerics(),
    )
    .unwrap();
    assert_eq!(out.status, MetricStatus::NonFinite);
}

#[test]
fn maximum_and_its_time_are_refined_between_grid_nodes() {
    let f = |t: f64| math::sin(t);
    let out = extremum(
        &mut one(0.0, PI, f),
        Extremum::Maximum,
        Some(TiePolicy::First),
        &numerics(),
    )
    .unwrap();
    assert!((out.value.unwrap() - 1.0).abs() < 1e-12);
    assert!(
        (out.time.unwrap() - PI / 2.0).abs() < 1e-6,
        "{:?}",
        out.time
    );
}

#[test]
fn minimum_uses_the_same_search_with_the_opposite_sign() {
    let out = extremum(
        &mut one(0.0, 2.0 * PI, math::cos),
        Extremum::Minimum,
        Some(TiePolicy::First),
        &numerics(),
    )
    .unwrap();
    assert!((out.value.unwrap() + 1.0).abs() < 1e-12);
    assert!((out.time.unwrap() - PI).abs() < 1e-6);
}

#[test]
fn two_equal_maxima_obey_the_tie_policy() {
    let f = |t: f64| math::sin(4.0 * t);
    let first = extremum(
        &mut one(0.0, PI, f),
        Extremum::Maximum,
        Some(TiePolicy::First),
        &numerics(),
    )
    .unwrap();
    let last = extremum(
        &mut one(0.0, PI, f),
        Extremum::Maximum,
        Some(TiePolicy::Last),
        &numerics(),
    )
    .unwrap();
    assert!((first.time.unwrap() - PI / 8.0).abs() < 1e-6);
    assert!((last.time.unwrap() - 5.0 * PI / 8.0).abs() < 1e-6);
    assert!((first.value.unwrap() - last.value.unwrap()).abs() < 1e-12);
}

#[test]
fn equal_maxima_at_the_two_window_ends_are_both_candidates() {
    let f = |t: f64| math::cos(2.0 * t);
    let first = extremum(
        &mut one(0.0, PI, f),
        Extremum::Maximum,
        Some(TiePolicy::First),
        &numerics(),
    )
    .unwrap();
    let last = extremum(
        &mut one(0.0, PI, f),
        Extremum::Maximum,
        Some(TiePolicy::Last),
        &numerics(),
    )
    .unwrap();
    assert_eq!(first.time, Some(0.0));
    assert_eq!(last.time, Some(PI));
}

#[test]
fn a_plateau_maximum_has_a_value_but_no_time_and_a_typed_status() {
    let f = |t: f64| t.min(1.0);
    let value_only = extremum(&mut one(0.0, 3.0, f), Extremum::Maximum, None, &numerics()).unwrap();
    assert_eq!(value_only.status, MetricStatus::Ok);
    assert!((value_only.value.unwrap() - 1.0).abs() < 1e-12);
    let timed = extremum(
        &mut one(0.0, 3.0, f),
        Extremum::Maximum,
        Some(TiePolicy::First),
        &numerics(),
    )
    .unwrap();
    assert_eq!(timed.status, MetricStatus::FlatPlateau);
    assert_eq!(timed.time, None);
    assert!((timed.value.unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn a_peak_at_a_discontinuity_is_read_on_the_requested_side() {
    // Two segments; the value jumps up at t=1, so the peak is the After side of the boundary.
    let f = |t: f64| if t < 1.0 { t } else { 5.0 - (t - 1.0) };
    let out = extremum(
        &mut many(&[(0.0, 1.0), (1.0, 3.0)], f),
        Extremum::Maximum,
        Some(TiePolicy::First),
        &numerics(),
    )
    .unwrap();
    assert!((out.value.unwrap() - 5.0).abs() < 1e-12);
    assert!((out.time.unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn first_crossing_finds_rising_and_falling_roots() {
    let f = math::sin;
    let rising = first_crossing(
        &mut one(0.0, 4.0 * PI, f),
        0.5,
        CrossingDirection::Rising,
        &numerics(),
    )
    .unwrap();
    let falling = first_crossing(
        &mut one(0.0, 4.0 * PI, f),
        0.5,
        CrossingDirection::Falling,
        &numerics(),
    )
    .unwrap();
    assert!((rising.time.unwrap() - PI / 6.0).abs() < 1e-9);
    assert!((falling.time.unwrap() - 5.0 * PI / 6.0).abs() < 1e-9);
}

#[test]
fn with_multiple_crossings_first_is_the_earliest_matching_direction() {
    let either = first_crossing(
        &mut one(0.0, 4.0 * PI, math::sin),
        0.0,
        CrossingDirection::Either,
        &numerics(),
    )
    .unwrap();
    // sin starts exactly at the threshold and rises away: the first sign change is at pi.
    assert!(
        (either.time.unwrap() - PI).abs() < 1e-9,
        "{:?}",
        either.time
    );
}

#[test]
fn no_crossing_is_a_typed_status() {
    let out = first_crossing(
        &mut one(0.0, 10.0, |t| 1.0 + 0.1 * t),
        50.0,
        CrossingDirection::Either,
        &numerics(),
    )
    .unwrap();
    assert_eq!(out.status, MetricStatus::NoCrossing);
    assert_eq!(out.time, None);
}

#[test]
fn tangential_contact_is_not_a_crossing() {
    let f = |t: f64| 1.0 - (t - 1.0).powi(2);
    let out = first_crossing(
        &mut one(0.0, 2.0, f),
        1.0,
        CrossingDirection::Either,
        &numerics(),
    )
    .unwrap();
    assert_eq!(out.status, MetricStatus::NoCrossing);
}

#[test]
fn a_jump_across_the_threshold_crosses_at_the_boundary_time() {
    let f = |t: f64| if t < 2.0 { 1.0 } else { 9.0 };
    let out = first_crossing(
        &mut many(&[(0.0, 2.0), (2.0, 4.0)], f),
        5.0,
        CrossingDirection::Rising,
        &numerics(),
    )
    .unwrap();
    assert_eq!(out.time, Some(2.0));
}

#[test]
fn duration_above_a_threshold_sums_every_excursion() {
    let out = duration(
        &mut one(0.0, 2.0 * PI, math::sin),
        0.5,
        true,
        BoundaryConvention::Strict,
        &numerics(),
    )
    .unwrap();
    assert!((out.value.unwrap() - 2.0 * PI / 3.0).abs() < 1e-8);
}

#[test]
fn duration_below_is_the_complement() {
    let above = duration(
        &mut one(0.0, 2.0 * PI, math::sin),
        0.5,
        true,
        BoundaryConvention::Strict,
        &numerics(),
    )
    .unwrap();
    let below = duration(
        &mut one(0.0, 2.0 * PI, math::sin),
        0.5,
        false,
        BoundaryConvention::Strict,
        &numerics(),
    )
    .unwrap();
    assert!((above.value.unwrap() + below.value.unwrap() - 2.0 * PI).abs() < 1e-8);
}

#[test]
fn a_narrow_double_crossing_inside_one_grid_cell_is_measured() {
    let f = |t: f64| math::exp(-(t - 5.1).powi(2) / 0.001);
    let out = duration(
        &mut one(0.0, 10.0, f),
        0.5,
        true,
        BoundaryConvention::Strict,
        &numerics(),
    )
    .unwrap();
    let exact = 2.0 * (0.001_f64 * math::ln(2.0_f64)).sqrt();
    assert!((out.value.unwrap() - exact).abs() < 1e-6, "{:?}", out.value);
}

#[test]
fn the_boundary_convention_decides_whether_a_plateau_at_the_threshold_counts() {
    let f = |t: f64| {
        if t < 1.0 {
            0.0
        } else if t < 3.0 {
            2.0
        } else {
            0.0
        }
    };
    let strict = duration(
        &mut one(0.0, 4.0, f),
        2.0,
        true,
        BoundaryConvention::Strict,
        &numerics(),
    )
    .unwrap();
    let non_strict = duration(
        &mut one(0.0, 4.0, f),
        2.0,
        true,
        BoundaryConvention::NonStrict,
        &numerics(),
    )
    .unwrap();
    assert_eq!(strict.value.unwrap(), 0.0);
    assert!(
        (non_strict.value.unwrap() - 2.0).abs() < 0.25,
        "{:?}",
        non_strict.value
    );
}

#[test]
fn a_jump_across_a_boundary_contributes_no_time_only_a_crossing() {
    let f = |t: f64| if t < 2.0 { 1.0 } else { 9.0 };
    let out = duration(
        &mut many(&[(0.0, 2.0), (2.0, 5.0)], f),
        5.0,
        true,
        BoundaryConvention::Strict,
        &numerics(),
    )
    .unwrap();
    assert!((out.value.unwrap() - 3.0).abs() < 1e-12);
}

#[test]
fn sampled_extrema_are_sample_extrema_not_the_continuous_ones() {
    let samples = [(0.0, 0.0), (1.0, 0.5), (3.0, 0.2)];
    let out = sampled::extremum(
        &samples,
        Extremum::Maximum,
        Some(TiePolicy::First),
        &numerics(),
    );
    assert_eq!(out.value, Some(0.5));
    assert_eq!(out.time, Some(1.0));
    assert_eq!(out.effort.reason, "sample_extremum");
}

#[test]
fn sampled_integral_is_the_trapezoid_rule() {
    let samples = [(0.0, 0.0), (2.0, 4.0), (3.0, 4.0)];
    let out = sampled::integral(&samples);
    assert_eq!(out.value, Some(4.0 + 4.0));
}

#[test]
fn sampled_crossing_and_duration_use_linear_interpolation() {
    let samples = [(0.0, 0.0), (2.0, 4.0), (4.0, 0.0)];
    let crossing = sampled::first_crossing(&samples, 2.0, CrossingDirection::Rising, &numerics());
    assert_eq!(crossing.time, Some(1.0));
    let above = sampled::duration(&samples, 2.0, true, BoundaryConvention::Strict, &numerics());
    assert!((above.value.unwrap() - 2.0).abs() < 1e-12);
}

#[test]
fn a_value_that_reaches_the_threshold_at_a_kink_and_stays_counts_from_the_kink() {
    // y = max(2.05 - t, 0): above 0 until the kink at 2.05, then exactly 0 (a depleted
    // compartment). The kink is not a grid node, so the flat stretch begins strictly inside a piece.
    let f = |t: f64| (2.05 - t).max(0.0);
    let at_or_below = duration(
        &mut one(0.0, 4.0, f),
        0.0,
        false,
        BoundaryConvention::NonStrict,
        &numerics(),
    )
    .unwrap();
    let strictly_below = duration(
        &mut one(0.0, 4.0, f),
        0.0,
        false,
        BoundaryConvention::Strict,
        &numerics(),
    )
    .unwrap();
    let strictly_above = duration(
        &mut one(0.0, 4.0, f),
        0.0,
        true,
        BoundaryConvention::Strict,
        &numerics(),
    )
    .unwrap();
    assert!(
        (at_or_below.value.unwrap() - (4.0 - 2.05)).abs() < 1e-9,
        "{:?}",
        at_or_below.value
    );
    assert_eq!(strictly_below.value.unwrap(), 0.0);
    assert!(
        (strictly_above.value.unwrap() - 2.05).abs() < 1e-9,
        "{:?}",
        strictly_above.value
    );
}

#[test]
fn a_flat_stretch_before_the_value_leaves_the_threshold_is_counted_symmetrically() {
    // y = max(t - 1.95, 0): exactly 0 until the kink at 1.95, then rising.
    let f = |t: f64| (t - 1.95).max(0.0);
    let at_or_above = duration(
        &mut one(0.0, 4.0, f),
        0.0,
        true,
        BoundaryConvention::NonStrict,
        &numerics(),
    )
    .unwrap();
    let strictly_above = duration(
        &mut one(0.0, 4.0, f),
        0.0,
        true,
        BoundaryConvention::Strict,
        &numerics(),
    )
    .unwrap();
    assert!(
        (at_or_above.value.unwrap() - 4.0).abs() < 1e-9,
        "{:?}",
        at_or_above.value
    );
    assert!(
        (strictly_above.value.unwrap() - 2.05).abs() < 1e-9,
        "{:?}",
        strictly_above.value
    );
}

#[test]
fn linear_up_log_down_integrates_falling_segments_logarithmically() {
    let rule = SampleInterpolation::LinearUpLogDown;
    // Rising 0->4 over 1 h is linear (2); falling 4->2 over 1 h is (4-2)*1/ln 2.
    let out = sampled::integral_with(&[(0.0, 0.0), (1.0, 4.0), (2.0, 2.0)], rule);
    assert_eq!(out.status, MetricStatus::Ok);
    assert!((out.value.unwrap() - (2.0 + 2.0 / std::f64::consts::LN_2)).abs() < 1e-12);
    // The linear rule differs on the same samples.
    let linear = sampled::integral(&[(0.0, 0.0), (1.0, 4.0), (2.0, 2.0)]);
    assert!((linear.value.unwrap() - 5.0).abs() < 1e-12);
    let average = sampled::time_weighted_average_with(&[(0.0, 4.0), (1.0, 2.0)], rule);
    assert!((average.value.unwrap() - 2.0 / std::f64::consts::LN_2).abs() < 1e-12);
}

#[test]
fn linear_up_log_down_with_a_non_positive_falling_endpoint_is_typed_not_substituted() {
    let rule = SampleInterpolation::LinearUpLogDown;
    for samples in [[(0.0, 1.0), (1.0, 0.0)], [(0.0, 1.0), (1.0, -0.5)]] {
        let out = sampled::integral_with(&samples, rule);
        assert_eq!(out.status, MetricStatus::NonFinite);
        assert_eq!(out.value, None);
        assert_eq!(out.effort.reason, "non_positive_in_log_down");
    }
    // A rising segment out of a non-positive value never takes a logarithm.
    let rising = sampled::integral_with(&[(0.0, -1.0), (1.0, 1.0)], rule);
    assert_eq!(rising.status, MetricStatus::Ok);
    assert!(rising.value.unwrap().abs() < 1e-12);
}
