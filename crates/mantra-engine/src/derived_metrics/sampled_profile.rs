//! The sampled reducers of derived metrics (`primitives::sampled`), public for a sampled profile
//! (issue #87, the NCA check, `docs/nca-check.md`): the same functions the derived-metric reports
//! use on samples, not a second implementation, with the conventions of noncompartmental analysis
//! where they differ.
//!
//! * The maximum and minimum are a sample's own value at its own time; ties are exact and the
//!   first time is reported.
//! * The last positive sample is `Clast` and `Tlast` (the last measurable concentration, PKNCA's
//!   reading: a trailing zero is not measurable).
//! * The area is the trapezoid rule, or linear-up/log-down, from the first sample to the last
//!   one given. Under linear-up/log-down a falling segment to a non-positive value is integrated
//!   linearly, as in NCA software, where the derived-metric reports call the metric `non_finite`.
//!
//! Fewer than two samples, or a non-finite value, leave every reducer without a value, by status.
//!
//! Any derived metric on one subject's recorded visits ([`metrics_on_visits`]) is the
//! derived-metric reports' sampled reduction, public for a derived-metric predictive check (issue
//! #87, `docs/vpc.md`, "Derived-metric checks"): each visit's value is known or censored at a limit,
//! and the declared series and metrics are reduced exactly as an `observed_outcome` schedule's.

use super::compute::{resolve_metric, validate_declarations};
use super::primitives::{sampled, Extremum, Outcome};
pub use super::report::{
    Episode, EventTimeObservation, IndicatorState, MetricOutput, MetricResult, MetricStatus,
    SeriesPoint,
};
pub use super::request::{
    Comparison, Detection, MetricKind, MetricSpec, NumericsPolicy, PrevalentConvention,
    SampleInterpolation, SeriesSpec,
};
use super::request::{TiePolicy, TrajectorySpec};
use super::series::Bounded;
use mantra_data::SubjectEvents;
use mantra_types::Result;

/// A reduced value: its status, the value and the time it is read at where it has them, and the
/// reducer's reason.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampledValue {
    pub status: MetricStatus,
    pub value: Option<f64>,
    pub time: Option<f64>,
    pub reason: &'static str,
}

impl From<Outcome> for SampledValue {
    fn from(outcome: Outcome) -> Self {
        Self {
            status: outcome.status,
            value: outcome.value,
            time: outcome.time,
            reason: outcome.effort.reason,
        }
    }
}

fn exact() -> NumericsPolicy {
    NumericsPolicy {
        absolute_tolerance: 0.0,
        relative_tolerance: 0.0,
        ..NumericsPolicy::default()
    }
}

/// The largest sample and the first time it is reached.
pub fn maximum(samples: &[(f64, f64)]) -> SampledValue {
    sampled::extremum(samples, Extremum::Maximum, Some(TiePolicy::First), &exact()).into()
}

/// The smallest sample and the first time it is reached.
pub fn minimum(samples: &[(f64, f64)]) -> SampledValue {
    sampled::extremum(samples, Extremum::Minimum, Some(TiePolicy::First), &exact()).into()
}

/// The last positive sample and its time; `no_positive_sample` where there is none.
pub fn last_positive(samples: &[(f64, f64)]) -> SampledValue {
    let checked: SampledValue =
        sampled::extremum(samples, Extremum::Maximum, None, &exact()).into();
    if checked.status != MetricStatus::Ok {
        return checked;
    }
    match samples.iter().rev().find(|s| s.1 > 0.0) {
        Some(&(time, value)) => SampledValue {
            status: MetricStatus::Ok,
            value: Some(value),
            time: Some(time),
            reason: "last_positive_sample",
        },
        None => SampledValue {
            status: MetricStatus::EmptyWindow,
            value: None,
            time: None,
            reason: "no_positive_sample",
        },
    }
}

/// The area under the samples from the first to the last, by `interpolation`.
pub fn area(samples: &[(f64, f64)], interpolation: SampleInterpolation) -> SampledValue {
    sampled::integral_rule(samples, interpolation, true).into()
}

/// A visit's value: known, or censored below or above a reporting limit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VisitValue {
    Known(f64),
    /// Below `lloq`: in `(-inf, lloq)`.
    Below(f64),
    /// Above `uloq`: in `(uloq, inf)`.
    Above(f64),
}

impl VisitValue {
    fn bounded(self) -> Bounded {
        match self {
            Self::Known(v) => Bounded::known(v),
            Self::Below(limit) => Bounded::below(limit),
            Self::Above(limit) => Bounded::above(limit),
        }
    }

    /// Whether `value <comparison> threshold` holds, does not, or is unknown (a censored value
    /// whose limit lies on the wrong side of the threshold).
    pub fn state(self, comparison: Comparison, threshold: f64) -> IndicatorState {
        super::events::visit_state(&self.bounded(), comparison, threshold)
    }
}

/// Checks series and metric declarations for [`metrics_on_visits`] (the derived-metric
/// request's own rules for an observed schedule), and returns the metrics with every convention a
/// default fills written out.
pub fn resolve_on_visits(series: &[SeriesSpec], metrics: &[MetricSpec]) -> Result<Vec<MetricSpec>> {
    let trajectory = TrajectorySpec::ObservedOutcome {
        times: Vec::new(),
        interpolation: SampleInterpolation::LinearTrapezoid,
        event_side: None,
        noise_draws: 1,
        censoring: None,
        seed: None,
    };
    validate_declarations(series, metrics, &trajectory, false, false)?;
    super::trajectory::refuse_unrecorded(series, metrics)?;
    Ok(metrics.iter().map(|m| resolve_metric(m, false)).collect())
}

/// Every metric of `metrics` on one subject's recorded visits (ascending times), with the declared
/// series: the derived-metric reports' sampled reduction (`scenario` is the subject's event
/// document, which declared covariates and series references read; `discontinuities` its dose,
/// infusion and reset times). A visit beyond a reporting limit is known to lie there, as a
/// `drop_flagged` sample is. A recorded visit has no residual-free trajectory behind it: a
/// `trajectory_value` reference or `probability_of_condition` is refused by name.
pub fn metrics_on_visits(
    scenario: &SubjectEvents,
    visits: &[(f64, VisitValue)],
    series: &[SeriesSpec],
    metrics: &[MetricSpec],
    interpolation: SampleInterpolation,
    numerics: &NumericsPolicy,
    discontinuities: &[f64],
) -> Result<Vec<MetricResult>> {
    let visits: Vec<(f64, Bounded)> = visits.iter().map(|(t, v)| (*t, v.bounded())).collect();
    super::trajectory::evaluate_visits(
        scenario,
        metrics,
        series,
        &visits,
        interpolation,
        numerics,
        discontinuities,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_profile_reducers_follow_the_nca_conventions() {
        let s = [
            (0.0, 0.0),
            (1.0, 4.0),
            (2.0, 4.0),
            (4.0, 2.0),
            (8.0, 1.0),
            (12.0, 0.0),
        ];
        let max = maximum(&s);
        assert_eq!((max.value, max.time), (Some(4.0), Some(1.0)));
        let last = last_positive(&s);
        assert_eq!((last.value, last.time), (Some(1.0), Some(8.0)));
        // Linear up, log down, and linear on the fall to zero.
        let auc = area(&s, SampleInterpolation::LinearUpLogDown)
            .value
            .unwrap();
        let log_down = |y1: f64, y2: f64, dt: f64| (y1 - y2) * dt / mantra_types::math::ln(y1 / y2);
        let expected = 2.0 + 4.0 + log_down(4.0, 2.0, 2.0) + log_down(2.0, 1.0, 4.0) + 0.5 * 4.0;
        assert!((auc - expected).abs() < 1e-12, "{auc} {expected}");
        let linear = area(&s, SampleInterpolation::LinearTrapezoid)
            .value
            .unwrap();
        assert!((linear - (2.0 + 4.0 + 6.0 + 6.0 + 2.0)).abs() < 1e-12);
        assert_eq!(
            last_positive(&[(0.0, 0.0), (1.0, 0.0)]).reason,
            "no_positive_sample"
        );
        assert_eq!(maximum(&[(0.0, 1.0)]).status, MetricStatus::EmptyWindow);
    }

    #[test]
    fn derived_metrics_run_on_recorded_visits_with_censored_values() {
        use VisitValue::{Below, Known};
        let scenario = SubjectEvents {
            subject: mantra_types::SubjectId("s1".into()),
            events: Vec::new(),
        };
        let series: Vec<SeriesSpec> = serde_json::from_value(serde_json::json!([{
            "id": "cfb",
            "transform": {"kind": "absolute_change_from_reference", "direction": "increase",
                          "reference": {"kind": "observed_schedule_value", "time": 0.0}}
        }]))
        .unwrap();
        let metrics: Vec<MetricSpec> = serde_json::from_value(serde_json::json!([
            {"id": "cfb_values", "series": "cfb", "kind": "series_values", "times": [0.0, 1.0, 2.0, 3.0]},
            {"id": "first", "kind": "first_sustained_attainment", "sustained_for": 1.0,
             "condition": {"series": "cfb", "comparison": "greater_than_or_equal", "threshold": 2.0},
             "detection": "visit_time"},
            {"id": "episodes", "kind": "episodes", "detection": "visit_time",
             "condition": {"comparison": "greater_than_or_equal", "threshold": 3.0},
             "events": {"exit_threshold": 2.5}}
        ]))
        .unwrap();
        let metrics = resolve_on_visits(&series, &metrics).unwrap();
        let visits = [
            (0.0, Known(1.0)),
            (1.0, Known(3.5)),
            (2.0, Known(2.8)),
            (3.0, Known(4.0)),
        ];
        let out = metrics_on_visits(
            &scenario,
            &visits,
            &series,
            &metrics,
            SampleInterpolation::LinearTrapezoid,
            &NumericsPolicy::default(),
            &[],
        )
        .unwrap();
        let Some(MetricOutput::TimeSeries { points }) = &out[0].output else {
            panic!("{:?}", out[0]);
        };
        let cfb: Vec<Option<f64>> = points.iter().map(|p| p.value).collect();
        assert_eq!(cfb, vec![Some(0.0), Some(2.5), Some(2.8 - 1.0), Some(3.0)]);
        // The change reaches 2 at 1 h and falls to 1.8 at 2 h; it is held from 3 h only to the end.
        assert_eq!(
            out[1].output,
            Some(MetricOutput::EventTime {
                observation: EventTimeObservation::RightCensored { time: 2.0 },
                origin: 0.0,
                horizon: 3.0
            })
        );
        // Hysteresis keeps the episode entered at 1 h going through 2.8.
        let Some(MetricOutput::Episodes { episodes, .. }) = &out[2].output else {
            panic!("{:?}", out[2]);
        };
        assert_eq!((episodes.len(), episodes[0].start), (1, 1.0));
        // A value below the limit is known to lie below it: still no episode there.
        let censored = [(0.0, Below(0.5)), (1.0, Known(3.5))];
        let out = metrics_on_visits(
            &scenario,
            &censored,
            &[],
            &metrics[2..],
            SampleInterpolation::LinearTrapezoid,
            &NumericsPolicy::default(),
            &[],
        )
        .unwrap();
        let Some(MetricOutput::Episodes { episodes, .. }) = &out[0].output else {
            panic!("{:?}", out[0]);
        };
        assert_eq!(
            (episodes.len(), episodes[0].start, episodes[0].prevalent),
            (1, 1.0, false)
        );
        // A residual-free reference is refused by name.
        let trajectory: Vec<SeriesSpec> = serde_json::from_value(serde_json::json!([{
            "id": "cfb", "transform": {"kind": "absolute_change_from_reference", "direction": "increase",
                                       "reference": {"kind": "trajectory_value", "time": 0.0}}
        }]))
        .unwrap();
        let refused = metrics_on_visits(
            &scenario,
            &visits,
            &trajectory,
            &metrics[..1],
            SampleInterpolation::LinearTrapezoid,
            &NumericsPolicy::default(),
            &[],
        )
        .unwrap_err();
        assert!(
            refused.to_string().contains("observed_schedule_value"),
            "{refused}"
        );
    }
}
