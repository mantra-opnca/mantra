//! Type-specific population summaries of issue #255: an indicator's counts, rate, Monte Carlo
//! error and declared interval; a count's histogram; a censoring-aware event-time summary; a
//! series' pointwise distribution. Every summary is over one subject's realisations, and every
//! denominator keeps its failed, non-ok and unknown members visible.

use std::collections::BTreeMap;

use crate::derived_metrics::events::observation_key;
use crate::derived_metrics::report::{
    Bounds, CountSummary, EventProbability, EventTimeObservation, EventTimeSummary, IndicatorState,
    IndicatorSummary, MetricOutput, MetricResult, MetricStatus, RateInterval, SeriesPointSummary,
};
use crate::derived_metrics::request::{IntervalMethod, IntervalSpec};

/// Type-7 (linear interpolation) quantile of an already sorted sample.
pub(crate) fn quantile(sorted: &[f64], probability: f64) -> f64 {
    mantra_types::quantile::quantile_sorted(
        sorted,
        probability,
        mantra_types::quantile::QuantileType::Type7,
    )
    .expect("a non-empty sample and a probability in [0, 1]")
}

/// `(mean, sample standard deviation)` of a sample, `None` when it is empty.
pub(crate) fn moments(sample: &[f64]) -> (Option<f64>, Option<f64>) {
    if sample.is_empty() {
        return (None, None);
    }
    let n = sample.len() as f64;
    let mean = sample.iter().sum::<f64>() / n;
    let variance = if sample.len() > 1 {
        sample.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    (Some(mean), Some(variance.sqrt()))
}

/// The Wilson score interval or the Clopper–Pearson interval of `successes` out of `trials`. The
/// one owner of a binomial rate interval (issue #237's evidence and operating characteristics call
/// it too).
pub fn rate_interval(successes: usize, trials: usize, spec: IntervalSpec) -> Option<RateInterval> {
    if trials == 0 {
        return None;
    }
    let alpha = 1.0 - spec.level;
    let (n, x) = (trials as f64, successes as f64);
    let (lower, upper) = match spec.method {
        IntervalMethod::Wilson => {
            let z = crate::diagnostics::standard_normal_quantile(1.0 - alpha / 2.0);
            let p = x / n;
            let denominator = 1.0 + z * z / n;
            let centre = (p + z * z / (2.0 * n)) / denominator;
            let half = z / denominator * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt();
            ((centre - half).max(0.0), (centre + half).min(1.0))
        }
        IntervalMethod::ClopperPearson => {
            let lower = if successes == 0 {
                0.0
            } else {
                beta_quantile(alpha / 2.0, x, n - x + 1.0)
            };
            let upper = if successes == trials {
                1.0
            } else {
                beta_quantile(1.0 - alpha / 2.0, x + 1.0, n - x)
            };
            (lower, upper)
        }
    };
    Some(RateInterval {
        method: spec.method,
        level: spec.level,
        lower,
        upper,
    })
}

/// `P(Bin(n, p) <= k)`; zero below zero, one from `n` on.
pub fn binomial_cdf(k: i64, n: usize, p: f64) -> f64 {
    if k < 0 {
        return 0.0;
    }
    let k = k as usize;
    if k >= n {
        return 1.0;
    }
    mantra_model::special::regularized_incomplete_beta(1.0 - p, (n - k) as f64, (k + 1) as f64)
}

/// The central binomial prediction region of the rate `p` over `n` trials at `level`, as rates.
pub fn binomial_region(n: usize, p: f64, level: f64) -> [f64; 2] {
    let tail = (1.0 - level) / 2.0;
    let low = (0..=n)
        .find(|&k| binomial_cdf(k as i64, n, p) >= tail)
        .unwrap_or(0);
    let high = (0..=n)
        .find(|&k| binomial_cdf(k as i64, n, p) >= 1.0 - tail)
        .unwrap_or(n);
    [low as f64 / n as f64, high as f64 / n as f64]
}

/// The distribution-free interval of the `p` quantile of `sorted` (`n` draws) at `level`: the
/// order statistics `[X_(l), X_(u)]`, `l` the largest rank with `P(Bin(n, p) <= l - 1) <= tail`
/// and `u` the smallest with `1 - P(Bin(n, p) <= u - 1) <= tail`. A side no rank covers is `None`.
pub fn order_statistic_bounds(sorted: &[f64], p: f64, level: f64) -> (Option<f64>, Option<f64>) {
    let n = sorted.len();
    let tail = (1.0 - level) / 2.0;
    let lower = (1..=n)
        .rev()
        .find(|&l| binomial_cdf(l as i64 - 1, n, p) <= tail)
        .map(|l| sorted[l - 1]);
    let upper = (1..=n)
        .find(|&u| 1.0 - binomial_cdf(u as i64 - 1, n, p) <= tail)
        .map(|u| sorted[u - 1]);
    (lower, upper)
}

/// The `p` quantile of a Beta(a, b) distribution, by bisection on the regularised incomplete
/// beta function (monotone in `x`).
pub fn beta_quantile(p: f64, a: f64, b: f64) -> f64 {
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mantra_model::special::regularized_incomplete_beta(mid, a, b) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub(crate) fn indicator_summary(
    metrics: &[&MetricResult],
    failed: usize,
    requested: usize,
    interval: Option<IntervalSpec>,
) -> IndicatorSummary {
    let (mut t, mut f, mut u, mut not_ok) = (0, 0, 0, 0);
    for metric in metrics {
        match (&metric.status, &metric.output) {
            (MetricStatus::Ok, Some(MetricOutput::Indicator { state, .. })) => match state {
                IndicatorState::True => t += 1,
                IndicatorState::False => f += 1,
                IndicatorState::Unknown => u += 1,
            },
            _ => not_ok += 1,
        }
    }
    let known = t + f;
    let rate = (known > 0).then(|| t as f64 / known as f64);
    let requested_f = requested.max(1) as f64;
    IndicatorSummary {
        true_count: t,
        false_count: f,
        unknown_count: u,
        not_ok_count: not_ok,
        failed_count: failed,
        requested,
        rate,
        monte_carlo_standard_error: rate.map(|p| (p * (1.0 - p) / known as f64).sqrt()),
        bounds_over_requested: (
            t as f64 / requested_f,
            (t + u + not_ok + failed) as f64 / requested_f,
        ),
        interval: interval.and_then(|spec| rate_interval(t, known, spec)),
    }
}

/// The counts of `ok` count or episode outputs.
pub(crate) fn counts(metrics: &[&MetricResult]) -> Vec<usize> {
    metrics
        .iter()
        .filter(|m| m.status == MetricStatus::Ok)
        .filter_map(|m| match &m.output {
            Some(MetricOutput::Count { count, .. })
            | Some(MetricOutput::Episodes { count, .. }) => Some(*count),
            _ => None,
        })
        .collect()
}

pub(crate) fn count_summary(sample: &[usize]) -> CountSummary {
    let mut histogram: BTreeMap<usize, usize> = BTreeMap::new();
    for &count in sample {
        *histogram.entry(count).or_insert(0) += 1;
    }
    let values: Vec<f64> = sample.iter().map(|&c| c as f64).collect();
    let (_, sd) = moments(&values);
    CountSummary {
        histogram: histogram.into_iter().collect(),
        variance: sd.map(|s| s * s),
        zero_fraction: (!sample.is_empty())
            .then(|| sample.iter().filter(|&&c| c == 0).count() as f64 / sample.len() as f64),
    }
}

/// `[lower, upper]` bounds on `T` for an observation (`upper` infinite when right-censored); the
/// flags say whether `lower` is excluded.
fn time_bounds(observation: &EventTimeObservation) -> (f64, f64, bool) {
    match *observation {
        EventTimeObservation::ExactEvent { time }
        | EventTimeObservation::DetectedAtVisit { time }
        | EventTimeObservation::Interpolated { time } => (time, time, false),
        EventTimeObservation::AlreadyMetAtStart => (0.0, 0.0, false),
        EventTimeObservation::IntervalCensored { lower, upper } => (lower, upper, true),
        EventTimeObservation::RightCensored { time } => (time, f64::INFINITY, true),
        EventTimeObservation::LeftCensored { upper } => (0.0, upper, false),
    }
}

pub(crate) fn event_time_summary(
    metrics: &[&MetricResult],
    points: &[f64],
) -> Option<EventTimeSummary> {
    let observations: Vec<(EventTimeObservation, f64)> = metrics
        .iter()
        .filter(|m| m.status == MetricStatus::Ok)
        .filter_map(|m| match &m.output {
            Some(MetricOutput::EventTime {
                observation,
                horizon,
                ..
            }) => Some((*observation, *horizon)),
            _ => None,
        })
        .collect();
    let horizon = observations.first()?.1;
    let mut state_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (observation, _) in &observations {
        *state_counts
            .entry(observation_key(observation).into())
            .or_insert(0) += 1;
    }
    let n = observations.len() as f64;
    let mut times: Vec<f64> = points.iter().copied().filter(|&t| t <= horizon).collect();
    times.push(horizon);
    times.sort_by(f64::total_cmp);
    times.dedup();
    let event_probability = times
        .iter()
        .map(|&tau| {
            let (mut definitely, mut possibly) = (0usize, 0usize);
            for (observation, _) in &observations {
                let (lo, hi, lo_open) = time_bounds(observation);
                if hi <= tau {
                    definitely += 1;
                }
                if lo < tau || (!lo_open && lo <= tau) {
                    possibly += 1;
                }
            }
            EventProbability {
                time: tau,
                lower: definitely as f64 / n,
                upper: possibly as f64 / n,
            }
        })
        .collect();
    let (mut low, mut high) = (0.0, 0.0);
    for (observation, _) in &observations {
        let (lo, hi, _) = time_bounds(observation);
        low += lo.min(horizon);
        high += hi.min(horizon);
    }
    Some(EventTimeSummary {
        state_counts,
        event_probability,
        restricted_mean: Some(Bounds {
            lower: low / n,
            upper: high / n,
        }),
        horizon,
    })
}

pub(crate) fn series_summary(
    metrics: &[&MetricResult],
    probabilities: &[f64],
) -> Vec<SeriesPointSummary> {
    let mut by_time: Vec<(f64, Vec<f64>)> = Vec::new();
    for metric in metrics.iter().filter(|m| m.status == MetricStatus::Ok) {
        if let Some(MetricOutput::TimeSeries { points }) = &metric.output {
            for (index, point) in points.iter().enumerate() {
                if by_time.len() <= index {
                    by_time.push((point.time, Vec::new()));
                }
                if point.status == MetricStatus::Ok {
                    by_time[index].1.extend(point.value);
                }
            }
        }
    }
    by_time
        .into_iter()
        .map(|(time, mut values)| {
            values.sort_by(f64::total_cmp);
            let (mean, standard_deviation) = moments(&values);
            SeriesPointSummary {
                time,
                summarised: values.len(),
                quantiles: if values.is_empty() {
                    Vec::new()
                } else {
                    probabilities
                        .iter()
                        .map(|&p| (p, quantile(&values, p)))
                        .collect()
                },
                mean,
                standard_deviation,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::derived_metrics::report::{MetricCertificate, MetricResult};

    fn result(output: MetricOutput) -> MetricResult {
        MetricResult {
            id: "m".into(),
            status: MetricStatus::Ok,
            output: Some(output),
            value: None,
            time: None,
            certificate: MetricCertificate {
                evaluations: 0,
                refinements: 0,
                estimated_error: None,
                tolerance: 0.0,
                termination_reason: String::new(),
                discontinuities_considered: Vec::new(),
                censored_samples: None,
                non_positive_samples: None,
                detection: None,
                series_domain: None,
                tail: None,
            },
            sensitivity: None,
        }
    }

    #[test]
    fn interval_methods_reproduce_published_values() {
        // 7 of 10 at 95%: Clopper–Pearson [0.3475, 0.9333], Wilson [0.3968, 0.8922].
        let cp = rate_interval(
            7,
            10,
            IntervalSpec {
                method: IntervalMethod::ClopperPearson,
                level: 0.95,
            },
        )
        .unwrap();
        assert!((cp.lower - 0.34754).abs() < 1e-4 && (cp.upper - 0.93326).abs() < 1e-4);
        let wilson = rate_interval(
            7,
            10,
            IntervalSpec {
                method: IntervalMethod::Wilson,
                level: 0.95,
            },
        )
        .unwrap();
        assert!((wilson.lower - 0.39677).abs() < 1e-4 && (wilson.upper - 0.89220).abs() < 1e-4);
        let none = rate_interval(
            0,
            10,
            IntervalSpec {
                method: IntervalMethod::ClopperPearson,
                level: 0.95,
            },
        )
        .unwrap();
        assert_eq!(none.lower, 0.0);
        assert!((none.upper - 0.30850).abs() < 1e-4);
    }

    #[test]
    fn an_indicator_keeps_failures_unknowns_and_non_ok_in_its_bounds() {
        // 3 true, 1 false, 1 unknown among 5 evaluated, plus 1 failed of 6 requested: the rate is
        // over the known ones, the bounds over every requested one.
        let mut metrics: Vec<MetricResult> = [
            IndicatorState::True,
            IndicatorState::True,
            IndicatorState::True,
            IndicatorState::False,
            IndicatorState::Unknown,
        ]
        .into_iter()
        .map(|state| {
            result(MetricOutput::Indicator {
                state,
                margin: None,
                assessments: None,
            })
        })
        .collect();
        metrics[4].status = MetricStatus::Ok;
        let refs: Vec<&MetricResult> = metrics.iter().collect();
        let summary = indicator_summary(&refs, 1, 6, None);
        assert_eq!(summary.rate, Some(0.75));
        assert_eq!(summary.bounds_over_requested, (0.5, 5.0 / 6.0));
        assert_eq!(summary.unknown_count, 1);
        assert_eq!(summary.failed_count, 1);
    }

    #[test]
    fn an_event_time_summary_never_drops_non_events() {
        // Events at 2 and 5, one right-censored at 10 (the horizon), one interval-censored in
        // (3, 6]: P[T <= 4] is 1/4 to 2/4; P[T <= 10] is 3/4 exactly (the censored one never met it
        // by the horizon). The restricted mean counts the non-event as 10. A mean of the event times
        // alone (3.5) would be the classic wrong answer.
        let event = |observation| {
            result(MetricOutput::EventTime {
                observation,
                origin: 0.0,
                horizon: 10.0,
            })
        };
        let metrics = [
            event(EventTimeObservation::ExactEvent { time: 2.0 }),
            event(EventTimeObservation::ExactEvent { time: 5.0 }),
            event(EventTimeObservation::RightCensored { time: 10.0 }),
            event(EventTimeObservation::IntervalCensored {
                lower: 3.0,
                upper: 6.0,
            }),
        ];
        let refs: Vec<&MetricResult> = metrics.iter().collect();
        let summary = event_time_summary(&refs, &[4.0]).unwrap();
        assert_eq!(summary.event_probability[0].time, 4.0);
        assert_eq!(summary.event_probability[0].lower, 0.25);
        assert_eq!(summary.event_probability[0].upper, 0.5);
        assert_eq!(summary.event_probability[1].time, 10.0);
        assert_eq!(summary.event_probability[1].lower, 0.75);
        assert_eq!(summary.event_probability[1].upper, 0.75);
        let mean = summary.restricted_mean.unwrap();
        assert_eq!(mean.lower, (2.0 + 5.0 + 10.0 + 3.0) / 4.0);
        assert_eq!(mean.upper, (2.0 + 5.0 + 10.0 + 6.0) / 4.0);
        assert_eq!(summary.state_counts["right_censored"], 1);
    }
}
