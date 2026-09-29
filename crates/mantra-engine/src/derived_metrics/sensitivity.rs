//! Decision sensitivities of derived metrics (issue #66 stage 3).
//!
//! A decision-seeded plan (`ExecutableModelPlan::with_decision_seeds`) makes every kernel carry the
//! exact gradient of its trajectory with respect to the decision coordinates through the same
//! event-boundary machinery model-sourced doses use (issue #99). This module turns those
//! trajectory gradients into metric gradients and *certifies* them:
//!
//! * `integral`/`time_weighted_average`: the linear functional is applied to each gradient
//!   component by the same adaptive rule the value uses ([`Tracked`] is a [`Sampler`] over one
//!   component), so the gradient carries the same quadrature control as the value.
//! * `value_at_time`: the trajectory gradient at the time.
//! * `maximum`/`minimum`: the envelope theorem, `d y* / d delta = dy/d delta (t*)`, valid for a
//!   unique, non-plateau optimum that does not sit on a decision-moved event.
//! * `first_crossing`: the implicit-function rule `dt_c / d delta = -(dy/d delta) / (dy/dt)` at a
//!   transversal root; `dy/dt` is the derivative of the local degree-4 interpolant of the
//!   trajectory (an *estimate of a time slope*, not of the decision map).
//!
//! Ties, plateaus, tangential crossings, an extremum or crossing on a moved event, extrema of time,
//! and threshold durations are `NonDifferentiable` with a typed reason: a gradient is never a chosen
//! branch of a tie and never a smoothed surrogate.

use crate::derived_metrics::primitives::{self, Detail, Extremum, Outcome, Sampler, Segment};
use crate::derived_metrics::probe::AnalysisProbeSide;
use crate::derived_metrics::report::{MetricSensitivity, MetricStatus, SensitivityStatus};
use crate::derived_metrics::request::{EventSide, MetricKind, NumericsPolicy, SampleInterpolation};
use crate::derived_metrics::trajectory::KernelSampler;
use mantra_data::EventKind;
use mantra_model::{DoseSeedField, DualNumber, ForwardValue};
use mantra_types::Result;

/// A [`Sampler`] over one component of the decision gradient of a tracked [`KernelSampler`].
pub(crate) struct Tracked<'a, 'b> {
    pub inner: &'b mut KernelSampler<'a>,
    pub component: usize,
}

impl Sampler for Tracked<'_, '_> {
    fn segments(&self) -> &[Segment] {
        &self.inner.segments
    }
    fn eval(&mut self, points: &[(f64, AnalysisProbeSide)]) -> Result<Vec<f64>> {
        let component = self.component;
        Ok(self
            .inner
            .read_tracked(points)?
            .into_iter()
            .map(|(_, gradient)| gradient[component])
            .collect())
    }
    fn evaluations(&self) -> usize {
        self.inner.evaluations
    }
}

fn nondifferentiable(quantity: &str, reason: impl Into<String>) -> MetricSensitivity {
    MetricSensitivity {
        quantity: quantity.into(),
        status: SensitivityStatus::NonDifferentiable,
        gradient: Vec::new(),
        reason: Some(reason.into()),
        margin: None,
        margin_kind: None,
    }
}

fn differentiable(
    quantity: &str,
    gradient: Vec<f64>,
    margin: Option<(f64, &str)>,
) -> MetricSensitivity {
    MetricSensitivity {
        quantity: quantity.into(),
        status: SensitivityStatus::Differentiable,
        gradient,
        reason: None,
        margin: margin.map(|m| m.0),
        margin_kind: margin.map(|m| m.1.into()),
    }
}

fn quantity_of(kind: &MetricKind) -> &'static str {
    match kind {
        MetricKind::TimeOfMaximum { .. }
        | MetricKind::TimeOfMinimum { .. }
        | MetricKind::FirstCrossing { .. } => "time",
        _ => "value",
    }
}

/// Whether the layout moves any event in time (a lag or a nominal time is seeded), which makes a
/// reading at an event boundary depend on the decision through the boundary's own position.
fn events_move(sampler: &KernelSampler<'_>) -> bool {
    sampler.model.decision_seeds.as_ref().is_some_and(|layout| {
        layout
            .fields
            .keys()
            .any(|(_, field)| matches!(field, DoseSeedField::Time | DoseSeedField::Lag))
    })
}

fn on_cut(time: f64, cuts: &[f64]) -> bool {
    cuts.iter()
        .any(|&cut| (cut - time).abs() <= 1e-9 * (1.0 + cut.abs().max(time.abs())))
}

fn side_of(side: Option<EventSide>) -> AnalysisProbeSide {
    match side {
        Some(EventSide::Before) => AnalysisProbeSide::Before,
        _ => AnalysisProbeSide::After,
    }
}

fn dimension(sampler: &KernelSampler<'_>) -> usize {
    sampler
        .model
        .decision_seeds
        .as_ref()
        .map_or(0, |layout| layout.dimension)
}

/// The time of every dose start and infusion stop a decision moves, with its gradient: `start =
/// time + lag`, `stop = start + duration` where the duration is recorded or derived from
/// `amount / rate`. Read from the scenario's unified dose records through the same
/// [`event_supplied`](crate::dose_events::event_supplied) seeding the kernels use.
fn moving_event_times(sampler: &KernelSampler<'_>) -> Result<Vec<(f64, Vec<f64>)>> {
    let Some(layout) = sampler.model.decision_seeds.as_ref() else {
        return Ok(Vec::new());
    };
    let nd = layout.dimension;
    let mut events = Vec::new();
    for record in &sampler.scenario.events {
        let EventKind::Dose {
            amount,
            rate,
            duration,
            lag,
            ..
        } = &record.event
        else {
            continue;
        };
        let seed = |name: &str, recorded: Option<f64>| -> Result<Option<ForwardValue>> {
            crate::dose_events::event_supplied::<ForwardValue>(
                sampler.model,
                record,
                name,
                recorded,
                nd,
            )
        };
        let time = layout
            .fields
            .get(&(record.source_row, DoseSeedField::Time))
            .cloned()
            .unwrap_or_else(|| vec![0.0; nd]);
        let mut start = ForwardValue {
            value: record.time,
            derivatives: time,
        };
        if let Some(lag) = seed("lag", *lag)? {
            start = start.add(&lag);
        }
        let amount = seed("amount", *amount)?;
        let rate = seed("rate", *rate)?;
        let duration = seed("duration", *duration)?;
        let length = match (duration, amount, rate) {
            (Some(duration), _, _) => Some(duration),
            (None, Some(amount), Some(rate)) => Some(amount.divide(&rate)),
            _ => None,
        };
        if let Some(length) = length {
            let stop = start.add(&length);
            events.push((stop.value, stop.derivatives));
        }
        events.push((start.value, start.derivatives));
    }
    Ok(events)
}

/// `-sum_j (y(t_j+) - y(t_j-)) * grad t_j` over the moving events inside the window: the Dirac
/// mass the decision-derivative of a trajectory with a moving jump carries, which a pointwise
/// quadrature of the derivative cannot see. `None` when a moving jump sits on a window edge (the
/// window then sees the jump enter or leave, a one-sided derivative).
fn moving_jump_terms(
    sampler: &mut KernelSampler<'_>,
    window: (f64, f64),
) -> Result<std::result::Result<Vec<f64>, String>> {
    let nd = dimension(sampler);
    let mut terms = vec![0.0; nd];
    for (time, gradient) in moving_event_times(sampler)? {
        if gradient.iter().all(|g| *g == 0.0) || time < window.0 || time > window.1 {
            continue;
        }
        let read = sampler.read_tracked(&[
            (time, AnalysisProbeSide::Before),
            (time, AnalysisProbeSide::After),
        ])?;
        let jump = read[1].0 - read[0].0;
        if jump.abs() <= 1e-12 * (1.0 + read[0].0.abs()) {
            continue;
        }
        if time == window.0 || time == window.1 {
            return Ok(Err(
                "a moving jump sits on the window edge: the derivative is one-sided".into(),
            ));
        }
        for (term, g) in terms.iter_mut().zip(&gradient) {
            *term -= jump * g;
        }
    }
    Ok(Ok(terms))
}

/// The gradient of one continuous-trajectory metric with its certificate.
pub(crate) fn continuous(
    sampler: &mut KernelSampler<'_>,
    kind: &MetricKind,
    outcome: &Outcome,
    numerics: &NumericsPolicy,
    cuts: &[f64],
    window: (f64, f64),
) -> Result<MetricSensitivity> {
    let quantity = quantity_of(kind);
    if outcome.status != MetricStatus::Ok {
        return Ok(nondifferentiable(
            quantity,
            format!("the metric's own status is {:?}", outcome.status),
        ));
    }
    let nd = dimension(sampler);
    let moving = events_move(sampler);
    match kind {
        MetricKind::Integral | MetricKind::TimeWeightedAverage => {
            let length: f64 = sampler.segments.iter().map(Segment::length).sum();
            let jumps = match moving_jump_terms(sampler, window)? {
                Ok(terms) => terms,
                Err(reason) => return Ok(nondifferentiable(quantity, reason)),
            };
            let mut gradient = Vec::with_capacity(nd);
            #[allow(clippy::needless_range_loop)]
            for component in 0..nd {
                let integral = primitives::integral(
                    &mut Tracked {
                        inner: sampler,
                        component,
                    },
                    numerics,
                )?;
                match (integral.status, integral.value) {
                    (MetricStatus::Ok, Some(value)) => {
                        let total = value + jumps[component];
                        gradient.push(if matches!(kind, MetricKind::TimeWeightedAverage) {
                            total / length
                        } else {
                            total
                        })
                    }
                    (status, _) => {
                        return Ok(nondifferentiable(
                            quantity,
                            format!(
                                "the gradient quadrature ended {status:?} ({}; estimated error \
                                 {:?} after {} refinements)",
                                integral.effort.reason,
                                integral.effort.estimated_error,
                                integral.effort.refinements
                            ),
                        ))
                    }
                }
            }
            Ok(differentiable(quantity, gradient, None))
        }
        MetricKind::ValueAtTime { time, event_side } => {
            if moving && on_cut(*time, cuts) {
                return Ok(nondifferentiable(
                    quantity,
                    "the read sits on an event whose time is a decision",
                ));
            }
            let read = sampler.read_tracked(&[(*time, side_of(*event_side))])?;
            Ok(differentiable(quantity, read[0].1.clone(), None))
        }
        MetricKind::Maximum | MetricKind::Minimum => {
            let Some(Detail::Extremum {
                time,
                side,
                tied_locations,
                plateau,
                runner_up_gap,
            }) = &outcome.detail
            else {
                return Ok(nondifferentiable(quantity, "no extremum location recorded"));
            };
            if *plateau {
                return Ok(nondifferentiable(
                    quantity,
                    "flat within tolerance (plateau)",
                ));
            }
            if *tied_locations > 1 {
                return Ok(nondifferentiable(
                    quantity,
                    format!("{tied_locations} distinct locations tie for the extremum"),
                ));
            }
            if moving && on_cut(*time, cuts) {
                return Ok(nondifferentiable(
                    quantity,
                    "the extremum sits on an event whose time is a decision",
                ));
            }
            let read = sampler.read_tracked(&[(*time, *side)])?;
            let margin = runner_up_gap
                .is_finite()
                .then_some((*runner_up_gap, "runner_up_gap"));
            Ok(differentiable(quantity, read[0].1.clone(), margin))
        }
        MetricKind::TimeOfMaximum { .. } | MetricKind::TimeOfMinimum { .. } => {
            Ok(nondifferentiable(
                quantity,
                "the time of an extremum needs the trajectory's second derivative, which is not \
                 implemented",
            ))
        }
        MetricKind::FirstCrossing { threshold, .. } => {
            let Some(Detail::Crossing {
                at_jump,
                from_flat,
                bracket,
            }) = &outcome.detail
            else {
                return Ok(nondifferentiable(quantity, "no crossing location recorded"));
            };
            if *at_jump {
                return Ok(nondifferentiable(
                    quantity,
                    "the crossing is a jump across an event, not a root of the trajectory",
                ));
            }
            if *from_flat {
                return Ok(nondifferentiable(
                    quantity,
                    "the trajectory sits on the threshold over a run of samples",
                ));
            }
            let (Some((lo, hi)), Some(t_c)) = (bracket, outcome.time) else {
                return Ok(nondifferentiable(quantity, "no bracket recorded"));
            };
            crossing(sampler, *threshold, t_c, (*lo, *hi))
        }
        MetricKind::DurationAbove { .. } | MetricKind::DurationBelow { .. } => {
            Ok(nondifferentiable(
                quantity,
                "the gradient of a threshold duration is not implemented",
            ))
        }
    }
}

/// `dt_c/d delta = -(dy/d delta)/(dy/dt)` at the located root `t_c` inside `bracket`.
fn crossing(
    sampler: &mut KernelSampler<'_>,
    threshold: f64,
    t_c: f64,
    (lo, hi): (f64, f64),
) -> Result<MetricSensitivity> {
    let width = hi - lo;
    if width.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Ok(nondifferentiable("time", "degenerate crossing bracket"));
    }
    // Degree-4 Lagrange derivative of five equally spaced reads inside the bracket.
    let h = width / 16.0;
    let center = t_c.clamp(lo + 2.0 * h, hi - 2.0 * h);
    let nodes: Vec<f64> = (-2..=2).map(|j| center + f64::from(j) * h).collect();
    let points: Vec<(f64, AnalysisProbeSide)> = nodes
        .iter()
        .map(|&t| (t, AnalysisProbeSide::After))
        .collect();
    let read = sampler.read_tracked(&points)?;
    let values: Vec<f64> = read.iter().map(|(v, _)| *v).collect();
    let mut slope = 0.0;
    for (i, value) in values.iter().enumerate() {
        // d/dt of the Lagrange basis polynomial L_i at t_c.
        let mut derivative = 0.0;
        for m in 0..nodes.len() {
            if m == i {
                continue;
            }
            let mut term = 1.0 / (nodes[i] - nodes[m]);
            for n in 0..nodes.len() {
                if n != i && n != m {
                    term *= (t_c - nodes[n]) / (nodes[i] - nodes[n]);
                }
            }
            derivative += term;
        }
        slope += value * derivative;
    }
    let scale = values
        .iter()
        .fold(threshold.abs(), |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    if !slope.is_finite() || slope.abs() * width <= 1e-6 * scale {
        return Ok(nondifferentiable(
            "time",
            format!("tangential crossing: |dy/dt| = {:.3e}", slope.abs()),
        ));
    }
    let at_root = sampler.read_tracked(&[(t_c, AnalysisProbeSide::After)])?;
    let gradient = at_root[0].1.iter().map(|g| -g / slope).collect();
    Ok(differentiable(
        "time",
        gradient,
        Some((slope.abs(), "crossing_slope")),
    ))
}

/// The gradient of one sampled-schedule metric (`samples[i] = (t_i, y_i)`, `gradients[i]` its
/// decision gradient), under the declared interpolation.
pub(crate) fn sampled(
    kind: &MetricKind,
    samples: &[(f64, f64)],
    gradients: &[Vec<f64>],
    outcome: &Outcome,
    interpolation: SampleInterpolation,
    numerics: &NumericsPolicy,
) -> MetricSensitivity {
    let quantity = quantity_of(kind);
    if outcome.status != MetricStatus::Ok || samples.len() != gradients.len() {
        return nondifferentiable(quantity, "the sampled metric did not evaluate");
    }
    let nd = gradients.first().map_or(0, Vec::len);
    match kind {
        MetricKind::Integral | MetricKind::TimeWeightedAverage => {
            if interpolation != SampleInterpolation::LinearTrapezoid {
                return nondifferentiable(
                    quantity,
                    "the log-down interpolation's gradient is not implemented",
                );
            }
            let span = samples[samples.len() - 1].0 - samples[0].0;
            let gradient = (0..nd)
                .map(|k| {
                    let integral: f64 = samples
                        .windows(2)
                        .zip(gradients.windows(2))
                        .map(|(s, g)| 0.5 * (g[0][k] + g[1][k]) * (s[1].0 - s[0].0))
                        .sum();
                    if matches!(kind, MetricKind::TimeWeightedAverage) {
                        integral / span
                    } else {
                        integral
                    }
                })
                .collect();
            differentiable(quantity, gradient, None)
        }
        MetricKind::ValueAtTime { time, .. } => match samples.iter().position(|s| s.0 == *time) {
            Some(index) => differentiable(quantity, gradients[index].clone(), None),
            None => nondifferentiable(quantity, "not a sampled time"),
        },
        MetricKind::Maximum | MetricKind::Minimum => {
            let kind = if matches!(kind, MetricKind::Maximum) {
                Extremum::Maximum
            } else {
                Extremum::Minimum
            };
            let sign = match kind {
                Extremum::Maximum => 1.0,
                Extremum::Minimum => -1.0,
            };
            let best = samples.iter().map(|s| sign * s.1).fold(f64::MIN, f64::max);
            let tolerance = numerics
                .absolute_tolerance
                .max(numerics.relative_tolerance * best.abs());
            let tied: Vec<usize> = (0..samples.len())
                .filter(|&i| (sign * samples[i].1 - best).abs() <= tolerance)
                .collect();
            if tied.len() > 1 {
                return nondifferentiable(
                    quantity,
                    format!("{} samples tie for the extremum", tied.len()),
                );
            }
            let runner_up = (0..samples.len())
                .filter(|i| *i != tied[0])
                .map(|i| sign * samples[i].1)
                .fold(f64::NEG_INFINITY, f64::max);
            differentiable(
                quantity,
                gradients[tied[0]].clone(),
                runner_up
                    .is_finite()
                    .then_some((best - runner_up, "runner_up_gap")),
            )
        }
        MetricKind::FirstCrossing { threshold, .. } => {
            let Some(t_c) = outcome.time else {
                return nondifferentiable(quantity, "no crossing");
            };
            let Some(index) = samples
                .windows(2)
                .position(|w| w[0].0 < t_c && t_c < w[1].0)
            else {
                return nondifferentiable(
                    quantity,
                    "the crossing is at a sample, not inside an interpolated interval",
                );
            };
            let ((t0, y0), (t1, y1)) = (samples[index], samples[index + 1]);
            let (g0, g1) = (&gradients[index], &gradients[index + 1]);
            let dy = y1 - y0;
            if dy == 0.0 {
                return nondifferentiable(quantity, "flat interpolation interval");
            }
            let gradient = (0..nd)
                .map(|k| (t1 - t0) * (-g0[k] * dy - (threshold - y0) * (g1[k] - g0[k])) / (dy * dy))
                .collect();
            differentiable(quantity, gradient, Some((dy.abs(), "interval_rise")))
        }
        MetricKind::TimeOfMaximum { .. } | MetricKind::TimeOfMinimum { .. } => nondifferentiable(
            quantity,
            "the time of a sample extremum is piecewise constant in the decision",
        ),
        MetricKind::DurationAbove { .. } | MetricKind::DurationBelow { .. } => nondifferentiable(
            quantity,
            "the gradient of a threshold duration is not implemented",
        ),
    }
}
