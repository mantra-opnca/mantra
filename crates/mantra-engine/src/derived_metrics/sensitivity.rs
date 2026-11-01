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
//! * `duration_above`/`duration_below`: each crossing of the threshold moves the region boundary,
//!   `-dt_c` when it enters the region and `+dt_c` when it leaves it, with `dt_c` the crossing's own
//!   implicit-function gradient (a jump across a moving event moves with that event).
//! * `time_of_maximum`/`time_of_minimum`: the implicit-function rule on `dy/dt = 0` at an interior
//!   stationary extremum, `dt*/d delta = -(d(dy/dt)/d delta)/(d2y/dt2)`.
//!
//! Ties, plateaus, tangential crossings, an extremum or crossing on a moved event, an extremum time
//! that sits on an event or window edge, and a sampled extremum time are `NonDifferentiable` with a
//! typed reason: a gradient is never a chosen branch of a tie and never a smoothed surrogate.
use mantra_types::math;

use crate::derived_metrics::events::{self, Edge};
use crate::derived_metrics::primitives::{self, Detail, Extremum, Outcome, Sampler, Segment};
use crate::derived_metrics::probability::ProbabilityContext;
use crate::derived_metrics::probe::AnalysisProbeSide;
use crate::derived_metrics::report::{EventTimeObservation, MetricOutput, MetricResult};
use crate::derived_metrics::report::{MetricSensitivity, MetricStatus, SensitivityStatus};
use crate::derived_metrics::request::{
    ChangeDirection, EventSide, MetricKind, MetricSpec, NumericsPolicy, OutputKind,
    PrevalentConvention, ReferenceSpec, SampleInterpolation, SeriesSpec, SeriesTransform,
};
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
    kind.output_kind().quantity()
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

/// The reason a sampled schedule has no decision gradient because a sample sits on an event a
/// decision moves (issue #66), or `None`. Such a sample reads the state before or after the event
/// depending on which side of the sample the moved event lands, so the sampled value is not
/// continuous in the decision there and no derivative exists; it is refused, not reported one-sided.
pub(crate) fn sample_on_moved_event(
    sampler: &KernelSampler<'_>,
    times: &[f64],
) -> Result<Option<String>> {
    let moving = moving_event_times(sampler)?;
    for &time in times {
        if let Some((at, _)) = moving
            .iter()
            .find(|(at, gradient)| on_cut(*at, &[time]) && gradient.iter().any(|g| *g != 0.0))
        {
            return Ok(Some(format!(
                "the sample at t = {time} sits on an event (t = {at}) whose time is a decision: the \
sampled value is not continuous in the decision there"
            )));
        }
    }
    Ok(None)
}

/// Whether a decision moves an event that sits at `time`: a read there depends on the decision
/// through the event's own position. An event no decision moves (a fixed dose while another dose's
/// lag is decided) does not.
fn moved_event_at(sampler: &KernelSampler<'_>, time: f64) -> Result<bool> {
    Ok(moving_event_times(sampler)?
        .iter()
        .any(|(at, gradient)| on_cut(*at, &[time]) && gradient.iter().any(|g| *g != 0.0)))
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
            if moving && on_cut(*time, cuts) && moved_event_at(sampler, *time)? {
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
            if moving && on_cut(*time, cuts) && moved_event_at(sampler, *time)? {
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
            extremum_time(sampler, outcome, cuts, window)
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
        MetricKind::DurationAbove { threshold, .. } => {
            duration(sampler, *threshold, true, numerics, window)
        }
        MetricKind::DurationBelow { threshold, .. } => {
            duration(sampler, *threshold, false, numerics, window)
        }
        // Issue #255 kinds take their certificate from `extended`.
        _ => Ok(nondifferentiable(quantity, "not an issue #64 primitive")),
    }
}

/// The gradient of the time spent above/below `threshold`: each crossing moves the boundary of the
/// region by its own time-gradient, `d(duration) = -sum_enter dt_c + sum_leave dt_c`. A root inside
/// a continuous piece has `dt_c` from [`crossing`]; a crossing that is a jump across an event moves
/// with that event's time (zero when no decision moves it). Anything the local rule cannot vouch
/// for — a run on the threshold, a tangential root, coincident moving events — is refused.
fn duration(
    sampler: &mut KernelSampler<'_>,
    threshold: f64,
    above: bool,
    numerics: &NumericsPolicy,
    window: (f64, f64),
) -> Result<MetricSensitivity> {
    let quantity = "value";
    let nd = dimension(sampler);
    let Some(found) = primitives::crossings_of(sampler, threshold, numerics)? else {
        return Ok(nondifferentiable(quantity, "the trajectory is not finite"));
    };
    let moving_events = moving_event_times(sampler)?;
    let mut gradient = vec![0.0; nd];
    for crossing_found in &found {
        if crossing_found.from_flat {
            return Ok(nondifferentiable(
                quantity,
                "the trajectory sits on the threshold over a run of samples",
            ));
        }
        if crossing_found.time <= window.0 || crossing_found.time >= window.1 {
            return Ok(nondifferentiable(
                quantity,
                "a crossing sits on the window edge: the derivative is one-sided",
            ));
        }
        // Entering the region adds the time after the crossing, leaving adds the time before it.
        let sign = if crossing_found.rising == above {
            -1.0
        } else {
            1.0
        };
        let moved = if crossing_found.at_jump {
            let here: Vec<&Vec<f64>> = moving_events
                .iter()
                .filter(|(time, g)| {
                    on_cut(crossing_found.time, &[*time]) && g.iter().any(|x| *x != 0.0)
                })
                .map(|(_, g)| g)
                .collect();
            match here.as_slice() {
                [] => vec![0.0; nd],
                [one] => (*one).clone(),
                _ => {
                    return Ok(nondifferentiable(
                        quantity,
                        "several moving events coincide at a jump crossing the threshold",
                    ))
                }
            }
        } else {
            let Some(bracket) = crossing_found.bracket else {
                return Ok(nondifferentiable(quantity, "no bracket recorded"));
            };
            let root = crossing(sampler, threshold, crossing_found.time, bracket)?;
            if root.status != SensitivityStatus::Differentiable {
                return Ok(nondifferentiable(
                    quantity,
                    root.reason
                        .unwrap_or_else(|| "a crossing is not differentiable".into()),
                ));
            }
            root.gradient
        };
        for (total, g) in gradient.iter_mut().zip(&moved) {
            *total += sign * g;
        }
    }
    Ok(differentiable(quantity, gradient, None))
}

/// `dt*/d delta = -(d(dy/dt)/d delta)/(d2y/dt2)` at an interior stationary extremum `t*`: the
/// implicit-function rule on `dy/dt = 0`. Both time derivatives are those of a degree-4
/// interpolant of five reads inside one smooth segment (estimates of time slopes, as in
/// [`crossing`]); `t*` is first polished by one Newton step on that interpolant, and the rule is
/// refused unless the step is small (the located extremum really is stationary). An extremum on an
/// event or window edge is a boundary value, not a stationary point, and is refused.
fn extremum_time(
    sampler: &mut KernelSampler<'_>,
    outcome: &Outcome,
    cuts: &[f64],
    window: (f64, f64),
) -> Result<MetricSensitivity> {
    let quantity = "time";
    let Some(Detail::Extremum {
        time,
        tied_locations,
        plateau,
        ..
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
    let t = *time;
    if on_cut(t, cuts) || on_cut(t, &[window.0, window.1]) {
        return Ok(nondifferentiable(
            quantity,
            "the extremum sits on an event or window edge: its time is a boundary, not a \
             stationary point",
        ));
    }
    let Some(segment) = sampler
        .segments
        .iter()
        .find(|s| s.start < t && t < s.end)
        .copied()
    else {
        return Ok(nondifferentiable(
            quantity,
            "the extremum is not inside a smooth segment",
        ));
    };
    let nd = dimension(sampler);
    // Lagrange derivatives of order `order` (1 or 2) at `at` of the interpolant through `values`.
    let derivative = |nodes: &[f64], values: &[f64], at: f64, order: usize| -> f64 {
        let n = nodes.len();
        let mut total = 0.0;
        for i in 0..n {
            // (L, L', L'') of the i-th Lagrange basis at `at`, built factor by factor.
            let (mut l, mut d1, mut d2) = (1.0, 0.0, 0.0);
            for m in 0..n {
                if m == i {
                    continue;
                }
                let factor = 1.0 / (nodes[i] - nodes[m]);
                let lin = (at - nodes[m]) * factor;
                d2 = d2 * lin + 2.0 * d1 * factor;
                d1 = d1 * lin + l * factor;
                l *= lin;
            }
            total += values[i] * if order == 1 { d1 } else { d2 };
        }
        total
    };
    // One stencil of half-width-spacing `h`: the polished location, curvature and time-gradient.
    let mut estimate = |h: f64| -> Result<Option<(f64, f64, Vec<f64>)>> {
        let center = t.clamp(segment.start + 2.0 * h, segment.end - 2.0 * h);
        let nodes: Vec<f64> = (-2..=2).map(|j| center + f64::from(j) * h).collect();
        let points: Vec<(f64, AnalysisProbeSide)> = nodes
            .iter()
            .map(|&node| (node, AnalysisProbeSide::After))
            .collect();
        let read = sampler.read_tracked(&points)?;
        let y: Vec<f64> = read.iter().map(|(v, _)| *v).collect();
        let scale = y
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()))
            .max(f64::MIN_POSITIVE);
        let slope = derivative(&nodes, &y, t, 1);
        let curvature = derivative(&nodes, &y, t, 2);
        if !curvature.is_finite() || curvature.abs() * h * h <= 1e-6 * scale {
            return Ok(None);
        }
        let polished = t - slope / curvature;
        if (polished - t).abs() > h {
            return Ok(None);
        }
        let curvature = derivative(&nodes, &y, polished, 2);
        let gradient: Vec<f64> = (0..nd)
            .map(|k| {
                let g: Vec<f64> = read.iter().map(|(_, grad)| grad[k]).collect();
                -derivative(&nodes, &g, polished, 1) / curvature
            })
            .collect();
        Ok(Some((polished, curvature, gradient)))
    };
    // A five-point interpolant is only as good as its spacing against the trajectory's own scale,
    // so the spacing is halved until two successive estimates agree.
    let mut previous: Option<(f64, Vec<f64>)> = None;
    let mut h = segment.length() / 16.0;
    for _ in 0..12 {
        let Some((_, curvature, gradient)) = estimate(h)? else {
            previous = None;
            h *= 0.5;
            continue;
        };
        if let Some((_, before)) = &previous {
            let change = gradient
                .iter()
                .zip(before)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let size = gradient.iter().fold(1.0_f64, |m, g| m.max(g.abs()));
            if change <= 1e-6 * size {
                return Ok(differentiable(
                    quantity,
                    gradient,
                    Some((curvature.abs(), "extremum_curvature")),
                ));
            }
        }
        previous = Some((curvature, gradient));
        h *= 0.5;
    }
    Ok(nondifferentiable(
        quantity,
        "the time-derivative estimates of the extremum did not converge as the stencil shrank",
    ))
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
            let span = samples[samples.len() - 1].0 - samples[0].0;
            let log_down = interpolation == SampleInterpolation::LinearUpLogDown;
            let gradient = (0..nd)
                .map(|k| {
                    let integral: f64 = samples
                        .windows(2)
                        .zip(gradients.windows(2))
                        .map(|(s, g)| {
                            let (dt, y1, y2) = (s[1].0 - s[0].0, s[0].1, s[1].1);
                            let (g1, g2) = (g[0][k], g[1][k]);
                            // A falling segment under the log-down rule is the log mean
                            // `(y1 - y2) dt / ln(y1 / y2)`; its partials are the exact ones of that
                            // expression. Where the endpoints agree to 1e-4 the expression cancels
                            // catastrophically, and the log mean equals the arithmetic mean to
                            // `O(delta^2)`, so the trapezoid partials (each `dt / 2`) apply.
                            if log_down && y1 > y2 && y1 - y2 >= 1e-4 * y1 {
                                let l = math::ln(y1 / y2);
                                let d1 = dt * (l - (y1 - y2) / y1) / (l * l);
                                let d2 = dt * ((y1 - y2) / y2 - l) / (l * l);
                                d1 * g1 + d2 * g2
                            } else {
                                0.5 * (g1 + g2) * dt
                            }
                        })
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
        MetricKind::DurationAbove { threshold, .. } => {
            sampled_duration(samples, gradients, *threshold, true, numerics)
        }
        MetricKind::DurationBelow { threshold, .. } => {
            sampled_duration(samples, gradients, *threshold, false, numerics)
        }
        _ => nondifferentiable(quantity, "not an issue #64 primitive"),
    }
}

/// A sampled metric's typed refusal (issue #66) for a reason that applies to the whole schedule.
pub(crate) fn refused_sampled(kind: &MetricKind, reason: &str) -> MetricSensitivity {
    nondifferentiable(quantity_of(kind), reason)
}

/// The gradient of a linearly interpolated threshold duration: an interval inside the region adds
/// its fixed length, and an interval that crosses the threshold at `c` adds `t1 - c` (entering) or
/// `c - t0` (leaving), whose decision-derivative is `-dc` or `+dc` with the same interpolated-root
/// rule as a sampled first crossing. A sample on the threshold is refused: the interpolated
/// duration is not differentiable where a sample sits exactly at the crossing.
fn sampled_duration(
    samples: &[(f64, f64)],
    gradients: &[Vec<f64>],
    threshold: f64,
    above: bool,
    numerics: &NumericsPolicy,
) -> MetricSensitivity {
    let quantity = "value";
    let nd = gradients.first().map_or(0, Vec::len);
    let scale = samples.iter().fold(0.0_f64, |m, s| m.max(s.1.abs()));
    let snap = numerics
        .absolute_tolerance
        .max(numerics.relative_tolerance * scale);
    if samples.iter().any(|s| (s.1 - threshold).abs() <= snap) {
        return nondifferentiable(
            quantity,
            "a sample sits on the threshold: the interpolated duration has a kink there",
        );
    }
    let mut gradient = vec![0.0; nd];
    for (pair, grads) in samples.windows(2).zip(gradients.windows(2)) {
        let ((t0, y0), (t1, y1)) = (pair[0], pair[1]);
        let (below0, below1) = (y0 < threshold, y1 < threshold);
        if below0 == below1 {
            continue;
        }
        // Entering the region: the first sample is outside it.
        let entering = below0 == above;
        let sign = if entering { -1.0 } else { 1.0 };
        let dy = y1 - y0;
        for (k, total) in gradient.iter_mut().enumerate() {
            let dc = (t1 - t0)
                * (-grads[0][k] * dy - (threshold - y0) * (grads[1][k] - grads[0][k]))
                / (dy * dy);
            *total += sign * dc;
        }
    }
    differentiable(quantity, gradient, None)
}

// ---------------------------------------------------------------------------------------------
// Issue #255
// ---------------------------------------------------------------------------------------------

fn not_derived_reason(kind: &MetricKind) -> &'static str {
    match kind.output_kind() {
        OutputKind::Indicator | OutputKind::Fraction
            if !matches!(kind, MetricKind::ConditionDurationFraction { .. }) =>
        {
            "a per-realisation indicator is piecewise constant in the decision: it has no \
             derivative (search it by enumeration or scan; its population rate is a separate \
             reduction)"
        }
        OutputKind::Count | OutputKind::Episodes => {
            "a count of crossings or episodes is integer-valued and changes only by jumps"
        }
        OutputKind::TimeSeries => {
            "a series output is many quantities; read one by value_at_time to differentiate it"
        }
        _ => "no decision gradient is derived for this metric on this trajectory",
    }
}

/// The gradient of `integral` of every gradient component over `segments`.
fn tracked_integral(
    sampler: &mut KernelSampler<'_>,
    segments: Vec<Segment>,
    numerics: &NumericsPolicy,
) -> Result<std::result::Result<Vec<f64>, String>> {
    let nd = dimension(sampler);
    let saved = std::mem::replace(&mut sampler.segments, segments);
    let mut gradient = Vec::with_capacity(nd);
    let mut failure = None;
    for component in 0..nd {
        let integral = primitives::integral(
            &mut Tracked {
                inner: sampler,
                component,
            },
            numerics,
        );
        match integral {
            Ok(outcome) if outcome.status == MetricStatus::Ok => {
                gradient.push(outcome.value.unwrap_or(0.0))
            }
            Ok(outcome) => {
                failure = Some(format!(
                    "the gradient quadrature ended {:?} ({})",
                    outcome.status, outcome.effort.reason
                ));
                break;
            }
            Err(error) => {
                sampler.segments = saved;
                return Err(error);
            }
        }
    }
    sampler.segments = saved;
    Ok(match failure {
        Some(reason) => Err(reason),
        None => Ok(gradient),
    })
}

/// The gradient of the time of an event at a jump across a segment boundary: the moving event's
/// own time-gradient, zero when no decision moves an event there.
fn jump_time_gradient(
    sampler: &KernelSampler<'_>,
    time: f64,
) -> Result<std::result::Result<Vec<f64>, &'static str>> {
    let nd = dimension(sampler);
    let here: Vec<Vec<f64>> = moving_event_times(sampler)?
        .into_iter()
        .filter(|(at, g)| on_cut(time, &[*at]) && g.iter().any(|x| *x != 0.0))
        .map(|(_, g)| g)
        .collect();
    Ok(match here.as_slice() {
        [] => Ok(vec![0.0; nd]),
        [one] => Ok(one.clone()),
        _ => Err("several moving events coincide at the jump"),
    })
}

/// The time-gradient of an event that starts a truth interval at `edge`, at `time`.
fn edge_time_gradient(
    sampler: &mut KernelSampler<'_>,
    threshold: f64,
    time: f64,
    edge: Edge,
) -> Result<MetricSensitivity> {
    match edge {
        Edge::Root { bracket } => crossing(sampler, threshold, time, bracket),
        Edge::Jump => Ok(match jump_time_gradient(sampler, time)? {
            Ok(gradient) => differentiable("time", gradient, None),
            Err(reason) => nondifferentiable("time", reason),
        }),
        Edge::Flat => Ok(nondifferentiable(
            "time",
            "the condition starts at a stretch on the threshold, which is not a transversal root",
        )),
        Edge::DomainStart | Edge::DomainEnd | Edge::Continues => Ok(nondifferentiable(
            "time",
            "the event sits on the edge of its window",
        )),
    }
}

/// The smallest `|y - threshold|` the path of `sampler` reaches, the margin by which a decision
/// change leaves a right-censored event censored.
fn distance_to_threshold(
    sampler: &mut KernelSampler<'_>,
    threshold: f64,
    numerics: &NumericsPolicy,
) -> Result<Option<f64>> {
    let mut converged = true;
    let Some(path) = primitives::build_path_spaced(sampler, numerics, &mut converged, None)? else {
        return Ok(None);
    };
    Ok(Some(
        path.points
            .iter()
            .map(|p| (p.1 - threshold).abs())
            .fold(f64::INFINITY, f64::min),
    ))
}

/// The gradient of an issue #255 metric on a continuous trajectory, with its certificate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extended_continuous(
    sampler: &mut KernelSampler<'_>,
    spec: &MetricSpec,
    metric: &MetricResult,
    series_specs: &[SeriesSpec],
    numerics: &NumericsPolicy,
    cuts: &[f64],
    window: (f64, f64),
    probability: Option<&ProbabilityContext>,
) -> Result<MetricSensitivity> {
    let quantity = spec.kind.output_kind().quantity();
    if metric.status != MetricStatus::Ok {
        return Ok(nondifferentiable(
            quantity,
            format!("the metric's own status is {:?}", metric.status),
        ));
    }
    let nd = dimension(sampler);
    let moving = events_move(sampler);
    let series_id = spec
        .kind
        .condition()
        .map_or(spec.series.as_ref(), |condition| condition.series.as_ref());
    if let Some(id) = series_id {
        return series_metric(sampler, spec, id, series_specs, numerics, cuts, window);
    }
    match &spec.kind {
        MetricKind::ExcessIntegral { threshold } | MetricKind::DeficitIntegral { threshold } => {
            let sign = if matches!(spec.kind, MetricKind::ExcessIntegral { .. }) {
                1.0
            } else {
                -1.0
            };
            let Some(found) = primitives::crossings_of(sampler, *threshold, numerics)? else {
                return Ok(nondifferentiable(quantity, "the trajectory is not finite"));
            };
            if found.iter().any(|c| c.from_flat) {
                return Ok(nondifferentiable(
                    quantity,
                    "the trajectory sits on the threshold over a stretch",
                ));
            }
            for c in found.iter().filter(|c| !c.at_jump) {
                let bracket = c.bracket.expect("a root crossing carries its bracket");
                let root = crossing(sampler, *threshold, c.time, bracket)?;
                if root.status != SensitivityStatus::Differentiable {
                    return Ok(nondifferentiable(
                        quantity,
                        root.reason
                            .unwrap_or_else(|| "a tangential crossing".into()),
                    ));
                }
            }
            // The integrand vanishes at every crossing, so moving the region's edges adds nothing
            // (Leibniz): the gradient is the integral of the clipped trajectory's gradient over the
            // region, plus the Dirac mass of a moved jump inside it.
            let cut_times: Vec<f64> = found.iter().map(|c| c.time).collect();
            let pieces =
                crate::derived_metrics::series::split_segments(&sampler.segments, &cut_times);
            let mut region = Vec::new();
            for piece in pieces.iter().filter(|p| p.length() > 0.0) {
                let mid = 0.5 * (piece.start + piece.end);
                let y = sampler.read(&[(mid, AnalysisProbeSide::After)])?[0];
                if sign * (y - threshold) > 0.0 {
                    region.push(*piece);
                }
            }
            let mut gradient = match tracked_integral(sampler, region, numerics)? {
                Ok(gradient) => gradient.into_iter().map(|g| sign * g).collect::<Vec<_>>(),
                Err(reason) => return Ok(nondifferentiable(quantity, reason)),
            };
            if moving {
                for (time, g) in moving_event_times(sampler)? {
                    if g.iter().all(|x| *x == 0.0) || time < window.0 || time > window.1 {
                        continue;
                    }
                    if time == window.0 || time == window.1 {
                        return Ok(nondifferentiable(
                            quantity,
                            "a moving jump sits on the window edge: the derivative is one-sided",
                        ));
                    }
                    let read = sampler.read(&[
                        (time, AnalysisProbeSide::Before),
                        (time, AnalysisProbeSide::After),
                    ])?;
                    let clip = |y: f64| (sign * (y - threshold)).max(0.0);
                    let jump = clip(read[1]) - clip(read[0]);
                    for (total, gk) in gradient.iter_mut().zip(&g) {
                        *total -= jump * gk;
                    }
                }
            }
            Ok(differentiable(quantity, gradient, None))
        }
        MetricKind::ConditionDurationFraction { condition } => {
            let length: f64 = sampler.segments.iter().map(Segment::length).sum();
            let d = duration(
                sampler,
                condition.threshold,
                condition.comparison.is_above(),
                numerics,
                window,
            )?;
            Ok(if d.status == SensitivityStatus::Differentiable {
                differentiable(
                    quantity,
                    d.gradient.iter().map(|g| g / length).collect(),
                    None,
                )
            } else {
                d
            })
        }
        MetricKind::FirstAttainment { condition, .. }
        | MetricKind::FirstSustainedAttainment { condition, .. }
        | MetricKind::TimeToCondition { condition, .. }
        | MetricKind::RestrictedEventFreeTime { condition, .. } => {
            let restricted_kind = matches!(spec.kind, MetricKind::RestrictedEventFreeTime { .. });
            let quantity = if restricted_kind { "value" } else { "time" };
            let (origin, horizon, sustained, segments) = match &spec.kind {
                MetricKind::TimeToCondition {
                    origin,
                    origin_event_side,
                    horizon,
                    horizon_event_side,
                    sustained_for,
                    ..
                }
                | MetricKind::RestrictedEventFreeTime {
                    origin,
                    origin_event_side,
                    horizon,
                    horizon_event_side,
                    sustained_for,
                    ..
                } => {
                    let plain: Vec<Segment> = sampler
                        .segments
                        .iter()
                        .filter(|s| s.length() > 0.0)
                        .copied()
                        .collect();
                    let mut segments =
                        crate::derived_metrics::series::clip_segments(&plain, *origin, *horizon);
                    if cuts.contains(origin) && *origin_event_side == Some(EventSide::Before) {
                        segments.insert(
                            0,
                            Segment {
                                start: *origin,
                                end: *origin,
                                left: AnalysisProbeSide::Before,
                                right: AnalysisProbeSide::Before,
                            },
                        );
                    }
                    if cuts.contains(horizon) && *horizon_event_side == Some(EventSide::After) {
                        segments.push(Segment {
                            start: *horizon,
                            end: *horizon,
                            left: AnalysisProbeSide::After,
                            right: AnalysisProbeSide::After,
                        });
                    }
                    (*origin, *horizon, *sustained_for, segments)
                }
                MetricKind::FirstSustainedAttainment { sustained_for, .. } => (
                    window.0,
                    window.1,
                    Some(*sustained_for),
                    sampler.segments.clone(),
                ),
                _ => (window.0, window.1, None, sampler.segments.clone()),
            };
            let observation = match &metric.output {
                Some(MetricOutput::EventTime { observation, .. }) => *observation,
                Some(MetricOutput::Scalar { .. }) => {
                    // The restricted time: recover its observation from the same truth set.
                    EventTimeObservation::RightCensored { time: f64::NAN }
                }
                _ => return Ok(nondifferentiable(quantity, "no event-time output recorded")),
            };
            let saved = std::mem::replace(&mut sampler.segments, segments);
            let truth = events::truth(
                sampler,
                condition.comparison,
                condition.threshold,
                numerics,
                sustained,
            );
            let truth = match truth {
                Ok(Some(truth)) => truth,
                Ok(None) => {
                    sampler.segments = saved;
                    return Ok(nondifferentiable(quantity, "the trajectory is not finite"));
                }
                Err(error) => {
                    sampler.segments = saved;
                    return Err(error);
                }
            };
            let (observation, interval) = if restricted_kind {
                events::first_event(
                    &truth,
                    origin,
                    horizon,
                    sustained,
                    PrevalentConvention::AlreadyMet,
                )
            } else {
                let (_, interval) = events::first_event(
                    &truth,
                    origin,
                    horizon,
                    sustained,
                    PrevalentConvention::AlreadyMet,
                );
                (observation, interval)
            };
            let result = match (observation, interval) {
                (EventTimeObservation::ExactEvent { .. }, Some(interval))
                    if interval.start_edge != Edge::DomainStart =>
                {
                    if let Some(duration) = sustained {
                        let spare = interval.length() - duration;
                        if spare <= 1e-9 * (1.0 + duration) && interval.end_edge != Edge::DomainEnd
                        {
                            sampler.segments = saved;
                            return Ok(nondifferentiable(
                                quantity,
                                "the attaining stretch lasts exactly the sustain duration",
                            ));
                        }
                    }
                    let g = edge_time_gradient(
                        sampler,
                        condition.threshold,
                        interval.start,
                        interval.start_edge,
                    )?;
                    MetricSensitivity {
                        quantity: quantity.into(),
                        ..g
                    }
                }
                (EventTimeObservation::RightCensored { .. }, _) if restricted_kind => {
                    match distance_to_threshold(sampler, condition.threshold, numerics)? {
                        Some(margin)
                            if margin > primitives::tolerance(numerics, condition.threshold) =>
                        {
                            differentiable(
                                quantity,
                                vec![0.0; nd],
                                Some((margin, "distance_to_threshold")),
                            )
                        }
                        _ => nondifferentiable(
                            quantity,
                            "the trajectory reaches the threshold within tolerance: an event can \
                             appear under a small decision change",
                        ),
                    }
                }
                (EventTimeObservation::RightCensored { .. }, _) => nondifferentiable(
                    quantity,
                    "a right-censored observation has no event time to differentiate (its \
                     restricted time does)",
                ),
                _ => nondifferentiable(
                    quantity,
                    "the condition already holds at the origin: the event time is the origin \
                     itself",
                ),
            };
            sampler.segments = saved;
            Ok(result)
        }
        MetricKind::TimeOfNthCrossing {
            threshold,
            direction,
            ..
        }
        | MetricKind::LastCrossing {
            threshold,
            direction,
        } => {
            let Some(events::DirectedCrossings {
                crossings: found, ..
            }) = events::directed_crossings(sampler, *threshold, *direction, numerics)?
            else {
                return Ok(nondifferentiable(quantity, "the trajectory is not finite"));
            };
            let picked = match &spec.kind {
                MetricKind::TimeOfNthCrossing { n, .. } => found.get(n - 1),
                _ => found.last(),
            };
            let Some(c) = picked else {
                return Ok(nondifferentiable(quantity, "no such crossing"));
            };
            if c.from_flat {
                return Ok(nondifferentiable(
                    quantity,
                    "the crossing starts at a stretch on the threshold",
                ));
            }
            if c.at_jump {
                return Ok(match jump_time_gradient(sampler, c.time)? {
                    Ok(gradient) => differentiable(quantity, gradient, None),
                    Err(reason) => nondifferentiable(quantity, reason),
                });
            }
            crossing(
                sampler,
                *threshold,
                c.time,
                c.bracket.expect("a root crossing carries its bracket"),
            )
        }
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
            if moving && on_cut(*time, cuts) && moved_event_at(sampler, *time)? {
                return Ok(nondifferentiable(
                    quantity,
                    "the read sits on an event whose time is a decision",
                ));
            }
            let at = sampler.read_tracked(&[(*time, side_of(*event_side))])?[0].clone();
            let (r, dr) = match reference {
                ReferenceSpec::TrajectoryValue {
                    time: rt,
                    event_side: rs,
                } => {
                    if moving && on_cut(*rt, cuts) && moved_event_at(sampler, *rt)? {
                        return Ok(nondifferentiable(
                            quantity,
                            "the reference sits on an event whose time is a decision",
                        ));
                    }
                    sampler.read_tracked(&[(*rt, side_of(*rs))])?[0].clone()
                }
                // A declared value is data: it does not move with the decision.
                ReferenceSpec::DeclaredCovariate { id } => {
                    match crate::derived_metrics::series::declared_covariate(sampler.scenario, id)?
                    {
                        Ok(r) => (r, vec![0.0; nd]),
                        Err(status) => {
                            return Ok(nondifferentiable(
                                quantity,
                                format!("the reference is {status:?}"),
                            ))
                        }
                    }
                }
                _ => {
                    return Ok(nondifferentiable(
                        quantity,
                        "this reference has no decision gradient on a continuous trajectory",
                    ))
                }
            };
            let up = if *direction == ChangeDirection::Increase {
                1.0
            } else {
                -1.0
            };
            let gradient: Vec<f64> = if percent {
                at.1.iter()
                    .zip(&dr)
                    .map(|(dy, dr)| 100.0 * up * (dy * r - at.0 * dr) / (r * r))
                    .collect()
            } else {
                at.1.iter()
                    .zip(&dr)
                    .map(|(dy, dr)| up * (dy - dr))
                    .collect()
            };
            Ok(differentiable(quantity, gradient, None))
        }
        MetricKind::ProbabilityOfCondition {
            condition,
            time,
            event_side,
        } => {
            let Some(context) = probability else {
                return Ok(nondifferentiable(quantity, "no observation law"));
            };
            if moving && on_cut(*time, cuts) && moved_event_at(sampler, *time)? {
                return Ok(nondifferentiable(
                    quantity,
                    "the read sits on an event whose time is a decision",
                ));
            }
            let (prediction, dprediction) =
                sampler.read_tracked(&[(*time, side_of(*event_side))])?[0].clone();
            Ok(match crate::derived_metrics::probability::condition_probability_slope(
                context,
                prediction,
                condition.comparison,
                condition.threshold,
            ) {
                Some(slope) => differentiable(
                    quantity,
                    dprediction.iter().map(|g| slope * g).collect(),
                    None,
                ),
                None => nondifferentiable(
                    quantity,
                    "this observation law's tail has no closed-form derivative in its prediction \
                     (a discrete or numerically integrated law)",
                ),
            })
        }
        kind => Ok(nondifferentiable(quantity, not_derived_reason(kind))),
    }
}

/// The gradient of an issue #64 value read of an average series of the endpoint at a declared
/// time: `(1 / (t - a)) integral_a^t dy/d delta` plus a moved jump's Dirac mass, the linear
/// functional the value itself is.
fn series_metric(
    sampler: &mut KernelSampler<'_>,
    spec: &MetricSpec,
    id: &str,
    series_specs: &[SeriesSpec],
    numerics: &NumericsPolicy,
    cuts: &[f64],
    window: (f64, f64),
) -> Result<MetricSensitivity> {
    let quantity = spec.kind.output_kind().quantity();
    let Some(series) = series_specs.iter().find(|s| s.id == id) else {
        return Ok(nondifferentiable(quantity, "unknown series"));
    };
    let MetricKind::ValueAtTime { time, .. } = &spec.kind else {
        return Ok(nondifferentiable(
            quantity,
            "a decision gradient through a derived series is derived for value_at_time of a \
             cumulative or moving average of the endpoint only",
        ));
    };
    if series.source.is_some() {
        return Ok(nondifferentiable(
            quantity,
            "the series is derived from another series",
        ));
    }
    let start = match &series.transform {
        SeriesTransform::CumulativeTimeAverage { origin } => *origin,
        SeriesTransform::MovingTimeAverage { width, .. } => (time - width).max(window.0),
        _ => {
            return Ok(nondifferentiable(
                quantity,
                "a change from a reference is differentiated by change_from_reference_at_time",
            ))
        }
    };
    if *time <= start {
        return Ok(nondifferentiable(
            quantity,
            "a zero-length averaging window",
        ));
    }
    let segments = crate::derived_metrics::trajectory::build_segments(
        start,
        *time,
        cuts,
        Some(EventSide::After),
        Some(EventSide::Before),
    )?;
    let jumps = match moving_jump_terms(sampler, (start, *time))? {
        Ok(terms) => terms,
        Err(reason) => return Ok(nondifferentiable(quantity, reason)),
    };
    match tracked_integral(sampler, segments, numerics)? {
        Ok(gradient) => Ok(differentiable(
            quantity,
            gradient
                .iter()
                .zip(&jumps)
                .map(|(g, j)| (g + j) / (time - start))
                .collect(),
            None,
        )),
        Err(reason) => Ok(nondifferentiable(quantity, reason)),
    }
}

/// The gradient of an issue #255 metric on a sampled or observed schedule (`samples[i] = (t_i,
/// y_i)` the scaled samples, `gradients[i]` their decision gradients).
pub(crate) fn extended_sampled(
    spec: &MetricSpec,
    metric: &MetricResult,
    samples: &[(f64, f64)],
    gradients: &[Vec<f64>],
    probability: Option<&ProbabilityContext>,
) -> MetricSensitivity {
    let quantity = spec.kind.output_kind().quantity();
    if metric.status != MetricStatus::Ok {
        return nondifferentiable(
            quantity,
            format!("the metric's own status is {:?}", metric.status),
        );
    }
    let series_id = spec
        .kind
        .condition()
        .map_or(spec.series.as_ref(), |condition| condition.series.as_ref());
    if series_id.is_some() || samples.len() != gradients.len() {
        return nondifferentiable(
            quantity,
            "a sampled decision gradient through a derived series is not derived",
        );
    }
    let nd = gradients.first().map_or(0, Vec::len);
    let at = |time: f64| samples.iter().position(|s| s.0 == time);
    match &spec.kind {
        MetricKind::ExcessIntegral { threshold } | MetricKind::DeficitIntegral { threshold } => {
            let sign = if matches!(spec.kind, MetricKind::ExcessIntegral { .. }) {
                1.0
            } else {
                -1.0
            };
            let mut gradient = vec![0.0; nd];
            for (pair, grads) in samples.windows(2).zip(gradients.windows(2)) {
                let dt = pair[1].0 - pair[0].0;
                let (u0, u1) = (
                    sign * (pair[0].1 - threshold),
                    sign * (pair[1].1 - threshold),
                );
                if u0 == 0.0 || u1 == 0.0 {
                    return nondifferentiable(
                        quantity,
                        "a sample sits on the threshold: the clipped interpolant has a kink there",
                    );
                }
                for k in 0..nd {
                    let (d0, d1) = (sign * grads[0][k], sign * grads[1][k]);
                    gradient[k] += if u0 > 0.0 && u1 > 0.0 {
                        0.5 * dt * (d0 + d1)
                    } else if u0 < 0.0 && u1 < 0.0 {
                        0.0
                    } else {
                        // Positive part 0.5 dt p^2 / (p + q), p = the positive end, q = -negative.
                        let (p, q, dp, dq) = if u0 > 0.0 {
                            (u0, -u1, d0, -d1)
                        } else {
                            (u1, -u0, d1, -d0)
                        };
                        let s = p + q;
                        0.5 * dt * (p * (p + 2.0 * q) / (s * s) * dp - p * p / (s * s) * dq)
                    };
                }
            }
            differentiable(quantity, gradient, None)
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
            let Some(i) = at(*time) else {
                return nondifferentiable(quantity, "not a sample time");
            };
            let (r, dr) = match reference {
                ReferenceSpec::TrajectoryValue { time: rt, .. }
                | ReferenceSpec::ObservedScheduleValue { time: rt } => match at(*rt) {
                    Some(j) => (samples[j].1, gradients[j].clone()),
                    None => return nondifferentiable(quantity, "the reference is not a sample"),
                },
                _ => {
                    return nondifferentiable(
                        quantity,
                        "a declared reference is data; its change is differentiated on a \
                         continuous trajectory",
                    )
                }
            };
            let up = if *direction == ChangeDirection::Increase {
                1.0
            } else {
                -1.0
            };
            let y = samples[i].1;
            let gradient = gradients[i]
                .iter()
                .zip(&dr)
                .map(|(dy, dr)| {
                    if percent {
                        100.0 * up * (dy * r - y * dr) / (r * r)
                    } else {
                        up * (dy - dr)
                    }
                })
                .collect();
            differentiable(quantity, gradient, None)
        }
        MetricKind::ProbabilityOfCondition {
            condition, time, ..
        } => {
            let (Some(context), Some(i)) = (probability, at(*time)) else {
                return nondifferentiable(quantity, "no observation law at a sample");
            };
            match crate::derived_metrics::probability::condition_probability_slope(
                context,
                samples[i].1,
                condition.comparison,
                condition.threshold,
            ) {
                Some(slope) => differentiable(
                    quantity,
                    gradients[i].iter().map(|g| slope * g).collect(),
                    None,
                ),
                None => nondifferentiable(
                    quantity,
                    "this observation law's tail has no closed-form derivative in its prediction",
                ),
            }
        }
        MetricKind::FirstAttainment { .. }
        | MetricKind::FirstSustainedAttainment { .. }
        | MetricKind::TimeToCondition { .. }
        | MetricKind::RestrictedEventFreeTime { .. } => nondifferentiable(
            quantity,
            "a visit-detected event time is piecewise constant in the decision (an interpolated \
             one is an imputation, not differentiated)",
        ),
        kind => nondifferentiable(quantity, not_derived_reason(kind)),
    }
}
