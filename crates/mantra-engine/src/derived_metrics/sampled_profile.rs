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

use super::primitives::{sampled, Extremum, Outcome};
pub use super::report::MetricStatus;
pub use super::request::SampleInterpolation;
use super::request::{NumericsPolicy, TiePolicy};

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
}
