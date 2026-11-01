//! Processed values per subject (issue #317, `mantra_model::processed_values`).
//!
//! A processed value is evaluated inside the subject's own solve, at every derivative order the
//! solve carries:
//!
//! - **The window** is resolved once per subject from its canonical records (a literal window, a
//!   selected anchor and offsets, the interval to the next matching anchor, or a cycle of a
//!   declared regimen series), with the anchor resolver the clocks use. The solve stops at its
//!   start and its end.
//! - **While it is open** the event loop hands this tracker the solve's state at every instant
//!   the trajectory can change: each stop and each record that acts on the state. Between two
//!   such instants the dynamics are one smooth system, so the trajectory there is a branch solve
//!   from the earlier one, never a re-simulation of the subject.
//! - **At its close** the metric is reduced by the same algorithm a `mantra metrics` report uses
//!   (`derived_metrics::trajectory::reduce_metric`) over a sampler that reads those branches, or,
//!   for an integral-family metric, read off the hidden quadrature compartment the plan
//!   integrates over the window. The value is written into its slot and the value becomes
//!   available; before that its slot holds a fallback that no guarded read takes and that an
//!   unguarded read never reaches (such a read is refused at compilation or per subject).
//!
//! A metric that has no value (no crossing, a plateau's time, a non-finite read) is refused by
//! name for the subject, never given zero or NaN.

use std::collections::BTreeMap;

use mantra_data::{AnalysisProbeSide, EventKind, SeriesValue, SubjectEvents};
use mantra_model::clocks::{AnchorSelect, AnchorSelectName};
use mantra_model::metric_contract::{EventSide, MetricKind, MetricSpec, ReferenceSpec};
use mantra_model::processed_values::{
    self as pv, Availability, CompiledProcessedValue, MetricClass, ProcessedWindow,
};
use mantra_model::{DualNumber, ExecutableModelPlan, ForwardValue, SemanticId};
use mantra_types::{MantraError, Result};

use crate::covariates::SeriesCovariateBreakpoint;
use crate::derived_metrics::primitives::{Outcome, Sampler, Segment};
use crate::derived_metrics::report::{MetricOutput, MetricStatus};
use crate::derived_metrics::request::NumericsPolicy;
use crate::derived_metrics::trajectory::{build_segments, reduce_metric, ReduceSampler};

const STOP: &str = "__processed_stop::";

/// One subject's resolved window, in event time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Window {
    pub start: f64,
    pub end: f64,
    pub start_side: EventSide,
    pub end_side: EventSide,
}

/// The state of a solve at one instant, from which a branch restarts.
#[derive(Debug, Clone)]
pub(crate) struct Snapshot<T> {
    pub time: f64,
    pub compartments: Vec<T>,
    pub infusion_rates: Vec<f64>,
    pub transit_history: Vec<(f64, f64)>,
    pub fixed: BTreeMap<SemanticId, T>,
}

impl<T: DualNumber> Snapshot<T> {
    /// The same state with every derivative dropped.
    pub fn values(&self) -> Snapshot<ForwardValue> {
        let value = |v: &T| ForwardValue::constant(v.value(), 0);
        Snapshot {
            time: self.time,
            compartments: self.compartments.iter().map(value).collect(),
            infusion_rates: self.infusion_rates.clone(),
            transit_history: self.transit_history.clone(),
            fixed: self
                .fixed
                .iter()
                .map(|(id, v)| (id.clone(), value(v)))
                .collect(),
        }
    }
}

/// A value-only branch: the compartments at each of `targets` (ascending, none before the
/// snapshot's time) of the solve restarted from a snapshot.
pub(crate) type ValueBranch<'a> =
    dyn FnMut(&Snapshot<ForwardValue>, &[f64]) -> Result<Vec<Vec<f64>>> + 'a;

#[derive(Debug, Clone)]
struct Tracked<T> {
    index: usize,
    window: Window,
    /// The state at the start before any record there acted on it.
    before_start: Option<Snapshot<T>>,
    /// The state just after every instant inside the window where the trajectory can change,
    /// the window's start first.
    boundaries: Vec<Snapshot<T>>,
    /// A record acts on the state at the window's end, so a window that closes on its `after`
    /// side closes after the records there.
    acts_at_end: bool,
    /// The complete state before each cycle start a steady-state check reads.
    cycle_states: Vec<(f64, Vec<f64>)>,
    cycle_starts: Vec<f64>,
    open: bool,
    closed: bool,
}

/// One subject's processed values as its solve evaluates them.
#[derive(Debug, Clone)]
pub(crate) struct SubjectProcessed<T> {
    tracked: Vec<Tracked<T>>,
    subject: String,
    dimension: usize,
    /// Whether the solve carries derivatives a value must carry too (false on a value-only
    /// solve, whose carriers are seeded but never read).
    carriers: bool,
}

/// The selected instant of `instants` (in canonical order): `first` or `{index: n}`.
fn selected(instants: &[f64], select: AnchorSelect) -> Option<(usize, f64)> {
    let index = match select {
        AnchorSelect::Named(AnchorSelectName::First) => 0,
        AnchorSelect::Index { index } => index as usize - 1,
        AnchorSelect::Named(_) => return None,
    };
    instants.get(index).map(|&t| (index, t))
}

/// The cycle starts and periods of a declared regimen series, in time order: each occurrence's
/// value is its period (as a `regimen_cycle_time` clock reads it), repeated until the next
/// occurrence or the subject's last record.
fn regimen_cycles(subject: &SubjectEvents, series: &str, last: f64) -> Result<Vec<(f64, f64)>> {
    let mut occurrences: Vec<(f64, f64)> = Vec::new();
    for record in &subject.events {
        let EventKind::SeriesEvent {
            series: id, value, ..
        } = &record.event
        else {
            continue;
        };
        if id != series {
            continue;
        }
        match value {
            Some(SeriesValue::Number(period)) if period.is_finite() && *period > 0.0 => {
                occurrences.push((record.time, *period))
            }
            _ => {
                return Err(MantraError::Validation(format!(
                    "subject {}: regimen series {series}'s occurrence at source row {} carries no \
                     positive numeric period; a regimen's occurrence states its cycle period as \
                     its value (issue #317)",
                    subject.subject.0, record.source_row
                )))
            }
        }
    }
    occurrences.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut cycles = Vec::new();
    for (k, &(start, period)) in occurrences.iter().enumerate() {
        let until = occurrences.get(k + 1).map_or(last, |next| next.0);
        let mut n = 0.0;
        while start + n * period < until && cycles.len() < 1_000_000 {
            cycles.push((start + n * period, period));
            n += 1.0;
        }
    }
    Ok(cycles)
}

/// The window of processed value `value` for `subject`.
pub(crate) fn resolve_window(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    value: &CompiledProcessedValue,
) -> Result<(Window, Vec<f64>)> {
    let label = value.label();
    let reader = crate::clocks::AnchorReader {
        op: "processed".into(),
        describe: format!("the window of {label}"),
    };
    let no_anchor = |what: &str| {
        MantraError::Validation(format!(
            "subject {}: {label} has no window: {what} (issue #317)",
            subject.subject.0
        ))
    };
    let last = subject.events.last().map_or(f64::NEG_INFINITY, |r| r.time);
    let mut cycle_starts = Vec::new();
    let window = match &value.declaration.window {
        ProcessedWindow::Literal {
            start,
            end,
            start_side,
            end_side,
        } => Window {
            start: *start,
            end: *end,
            start_side: *start_side,
            end_side: *end_side,
        },
        ProcessedWindow::Anchored {
            anchor,
            select,
            start_offset,
            end_offset,
            start_side,
            end_side,
        } => {
            let instants =
                crate::clocks::anchor_instants(model, subject, anchor, *select, &reader)?;
            let (_, at) = selected(&instants, *select).ok_or_else(|| {
                no_anchor(&format!(
                    "it has {} `{}` anchor(s) and none is the selected one",
                    instants.len(),
                    anchor.kind()
                ))
            })?;
            Window {
                start: at + start_offset,
                end: at + end_offset,
                start_side: *start_side,
                end_side: *end_side,
            }
        }
        ProcessedWindow::AnchorInterval {
            anchor,
            select,
            start_side,
            end_side,
        } => {
            let instants =
                crate::clocks::anchor_instants(model, subject, anchor, *select, &reader)?;
            let (index, at) = selected(&instants, *select).ok_or_else(|| {
                no_anchor(&format!(
                    "it has {} `{}` anchor(s) and none is the selected one",
                    instants.len(),
                    anchor.kind()
                ))
            })?;
            let next = instants.get(index + 1).copied().ok_or_else(|| {
                no_anchor(&format!(
                    "the selected `{}` anchor at {at} has no following one to close the interval",
                    anchor.kind()
                ))
            })?;
            if next <= at {
                return Err(no_anchor(&format!(
                    "the anchor following the one at {at} is at {next}, not after it (two \
                     anchors at one instant are ambiguous)"
                )));
            }
            Window {
                start: at,
                end: next,
                start_side: *start_side,
                end_side: *end_side,
            }
        }
        ProcessedWindow::RegimenCycle {
            series,
            cycle,
            steady_state,
            start_side,
            end_side,
        } => {
            let cycles = regimen_cycles(subject, series, last)?;
            let index = *cycle as usize - 1;
            let (start, period) = cycles.get(index).copied().ok_or_else(|| {
                no_anchor(&format!(
                    "regimen {series} has {} cycle(s) before its last record, not {cycle}",
                    cycles.len()
                ))
            })?;
            if let Some(check) = steady_state {
                cycle_starts = cycles[index - check.consecutive_cycles..=index]
                    .iter()
                    .map(|c| c.0)
                    .collect();
            }
            Window {
                start,
                end: start + period,
                start_side: *start_side,
                end_side: *end_side,
            }
        }
    };
    if !(window.start.is_finite() && window.end.is_finite() && window.end > window.start) {
        return Err(no_anchor(&format!(
            "[{}, {}] is empty or reversed",
            window.start, window.end
        )));
    }
    if window.start < subject.state_start() {
        return Err(no_anchor(&format!(
            "it starts at {}, before the subject's state start {}",
            window.start,
            subject.state_start()
        )));
    }
    Ok((window, cycle_starts))
}

impl<T: DualNumber> SubjectProcessed<T> {
    /// This subject's processed values: each window resolved, its slots at their fallbacks, a
    /// stop at each window edge (and at each cycle start a steady-state check reads), and every
    /// record that would read a value before it is available refused by name.
    pub(crate) fn resolve(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        fixed: &mut BTreeMap<SemanticId, T>,
        breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
        dimension: usize,
        carriers: bool,
    ) -> Result<Self> {
        let mut tracked = Vec::new();
        for (index, value) in model.processed.iter().enumerate() {
            let id = value.id();
            if let Availability::Reference { .. } = value.declaration.availability {
                return Err(MantraError::Unsupported(format!(
                    "{}: a reference value is not evaluated yet (issue #317)",
                    value.label()
                )));
            }
            let (window, cycle_starts) = resolve_window(model, subject, value)?;
            fixed.insert(pv::value_slot(id), T::constant(0.0, dimension));
            fixed.insert(pv::available_slot(id), T::constant(0.0, dimension));
            if value.quadrature.is_some() {
                fixed.insert(pv::window_slot(id), T::constant(0.0, dimension));
                for (time, on) in [(window.start, 1.0), (window.end, 0.0)] {
                    breakpoints.push(SeriesCovariateBreakpoint {
                        time,
                        order: None,
                        source_row: usize::MAX,
                        id: pv::window_slot(id),
                        value: on,
                        stop_only: false,
                    });
                }
            }
            for time in [window.start, window.end]
                .into_iter()
                .chain(cycle_starts.iter().copied())
            {
                breakpoints.push(SeriesCovariateBreakpoint {
                    time,
                    order: None,
                    source_row: usize::MAX,
                    id: SemanticId(format!("{STOP}{index}")),
                    value: index as f64,
                    stop_only: true,
                });
            }
            for endpoint in &value.unguarded_endpoints {
                let endpoint_id = &model.endpoints[*endpoint].id;
                let early = subject.events.iter().find(|record| {
                    record.endpoint.as_ref() == Some(endpoint_id)
                        && (record.time < window.end
                            || (record.time == window.end && window.end_side == EventSide::After))
                });
                if let Some(record) = early {
                    return Err(MantraError::Validation(format!(
                        "subject {}: the record at source row {} (time {}) reads {} through \
                         endpoint {}, but the value is available only once its window [{}, {}] \
                         closes; read it inside the branch of a `select` on its own \
                         `has_processed` (issue #317)",
                        subject.subject.0,
                        record.source_row,
                        record.time,
                        value.label(),
                        endpoint_id.0,
                        window.start,
                        window.end
                    )));
                }
            }
            let acts_at_end = subject.events.iter().any(|record| {
                record.time == window.end && !crate::ode::is_observation_like(&record.event)
            });
            tracked.push(Tracked {
                index,
                window,
                before_start: None,
                boundaries: Vec::new(),
                acts_at_end,
                cycle_states: Vec::new(),
                cycle_starts,
                open: false,
                closed: false,
            });
        }
        crate::covariates::sort_breakpoints(breakpoints);
        Ok(Self {
            tracked,
            subject: subject.subject.0.clone(),
            dimension,
            carriers,
        })
    }

    /// Whether any value reads the solve at `time`: the loops snapshot only then.
    pub(crate) fn wants(&self, time: f64) -> bool {
        self.tracked.iter().any(|t| {
            !t.closed
                && ((t.window.start <= time && time <= t.window.end)
                    || t.cycle_starts.contains(&time))
        })
    }

    /// A stop at `time`, with the state `before` the breakpoints there applied and `after`.
    pub(crate) fn on_stop(
        &mut self,
        time: f64,
        before: &Snapshot<T>,
        after: &Snapshot<T>,
    ) -> Result<()> {
        for tracked in &mut self.tracked {
            if tracked.closed {
                continue;
            }
            if tracked.cycle_starts.contains(&time) {
                tracked.cycle_states.push((
                    time,
                    before.compartments.iter().map(DualNumber::value).collect(),
                ));
            }
            if !tracked.open && time == tracked.window.start {
                tracked.open = true;
                tracked.before_start = Some(before.clone());
                tracked.boundaries.push(after.clone());
            } else if tracked.open && time > tracked.window.start && time <= tracked.window.end {
                if tracked.boundaries.last().map(|b| b.time) == Some(time) {
                    *tracked.boundaries.last_mut().expect("checked") = after.clone();
                } else {
                    tracked.boundaries.push(after.clone());
                }
            }
        }
        Ok(())
    }

    /// A record at `time` acted on the state, which is now `after`.
    pub(crate) fn on_action(&mut self, time: f64, after: &Snapshot<T>) {
        for tracked in &mut self.tracked {
            if tracked.closed || !tracked.open {
                continue;
            }
            if time < tracked.window.start || time > tracked.window.end {
                continue;
            }
            if time == tracked.window.end && tracked.window.end_side == EventSide::Before {
                continue;
            }
            if tracked.boundaries.last().map(|b| b.time) == Some(time) {
                *tracked.boundaries.last_mut().expect("checked") = after.clone();
            } else {
                tracked.boundaries.push(after.clone());
            }
        }
    }

    /// The windows that close now: at `time` the solve has applied every stop and, where
    /// `records_done`, every record at `time`. A window closes at its end, before the records
    /// there on its `before` side and after them on its `after` side.
    pub(crate) fn due(&self, time: f64, records_done: bool) -> Vec<usize> {
        self.tracked
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                t.open
                    && !t.closed
                    && t.window.end == time
                    && (t.window.end_side == EventSide::Before || !t.acts_at_end || records_done)
            })
            .map(|(k, _)| k)
            .collect()
    }

    /// Closes tracked value `k`: reduces its metric, writes its value and makes it available.
    /// `quadrature` is the hidden compartment's carrier where the metric has one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn close(
        &mut self,
        k: usize,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        state: &[T],
        random: &BTreeMap<SemanticId, ForwardValue>,
        branch: &mut ValueBranch<'_>,
        fixed: &mut BTreeMap<SemanticId, T>,
    ) -> Result<()> {
        let tracked = &mut self.tracked[k];
        tracked.closed = true;
        let value = &model.processed[tracked.index];
        let window = tracked.window;
        let label = format!("subject {}: {}", self.subject, value.label());
        if let ProcessedWindow::RegimenCycle {
            steady_state: Some(check),
            ..
        } = &value.declaration.window
        {
            certify(&label, check, &tracked.cycle_states)?;
        }
        let length = window.end - window.start;
        let carrier = match (value.class, value.quadrature) {
            (MetricClass::Integral, Some(q)) => state[q].clone(),
            (MetricClass::TimeWeightedAverage, Some(q)) => state[q].scale(1.0 / length),
            _ => {
                let reduced = reduce(
                    &label,
                    model,
                    tracked.index,
                    subject,
                    window,
                    tracked.before_start.as_ref().map(Snapshot::values),
                    tracked.boundaries.iter().map(Snapshot::values).collect(),
                    random,
                    branch,
                )?;
                if self.carriers {
                    return Err(MantraError::Unsupported(format!(
                        "{label}: the derivatives of metric `{}` as a processed value are not \
                         carried yet (issue #317)",
                        pv::metric_name(&value.declaration.metric)
                    )));
                }
                T::constant(reduced, self.dimension)
            }
        };
        if !carrier.value().is_finite() {
            return Err(MantraError::Numerical(format!(
                "{label}: the metric over [{}, {}] is {}, not a finite value",
                window.start,
                window.end,
                carrier.value()
            )));
        }
        fixed.insert(pv::value_slot(value.id()), carrier);
        fixed.insert(
            pv::available_slot(value.id()),
            T::constant(1.0, self.dimension),
        );
        Ok(())
    }
}

/// The issue #64 complete-state test over the cycle starts a realized steady-state window reads.
fn certify(label: &str, check: &pv::SteadyStateCheck, states: &[(f64, Vec<f64>)]) -> Result<()> {
    for pair in states.windows(2) {
        let (previous, current) = (&pair[0].1, &pair[1].1);
        let residual = current
            .iter()
            .zip(previous)
            .map(|(s, p)| {
                (s - p).abs() / (check.absolute_tolerance + check.relative_tolerance * s.abs())
            })
            .fold(0.0_f64, f64::max);
        if residual > 1.0 {
            return Err(MantraError::Numerical(format!(
                "{label}: the complete state at the cycle start {} differs from the one before \
                 by a scaled residual of {residual:.3e} (> 1): steady state is not reached \
                 (steady_state_not_reached)",
                pair[1].0
            )));
        }
    }
    Ok(())
}

/// A metric's times are relative to its window's start; the reducer reads event time.
fn absolute(kind: &MetricKind, start: f64) -> MetricKind {
    let mut kind = kind.clone();
    match &mut kind {
        MetricKind::ValueAtTime { time, .. } | MetricKind::SlopeAtTime { time, .. } => {
            *time += start
        }
        MetricKind::ConditionFraction { times, .. } => times.iter_mut().for_each(|t| *t += start),
        MetricKind::RestrictedEventFreeTime {
            origin, horizon, ..
        } => {
            *origin += start;
            *horizon += start;
        }
        MetricKind::ChangeFromReferenceAtTime {
            time, reference, ..
        }
        | MetricKind::PercentChangeFromReferenceAtTime {
            time, reference, ..
        } => {
            *time += start;
            if let ReferenceSpec::TrajectoryValue { time, .. } = reference {
                *time += start;
            }
        }
        _ => {}
    }
    kind
}

/// The metric of value `index` over `window` by the shared reducer, through branch solves.
#[allow(clippy::too_many_arguments)]
fn reduce(
    label: &str,
    model: &ExecutableModelPlan,
    index: usize,
    subject: &SubjectEvents,
    window: Window,
    before_start: Option<Snapshot<ForwardValue>>,
    boundaries: Vec<Snapshot<ForwardValue>>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    branch: &mut ValueBranch<'_>,
) -> Result<f64> {
    let value = &model.processed[index];
    let cuts: Vec<f64> = boundaries
        .iter()
        .map(|b| b.time)
        .filter(|&t| t > window.start && t < window.end)
        .chain([window.start, window.end])
        .collect();
    let segments = build_segments(
        window.start,
        window.end,
        &cuts,
        Some(window.start_side),
        Some(window.end_side),
    )?;
    let mut sampler = BranchSampler {
        model,
        index,
        before_start,
        boundaries,
        random,
        branch,
        segments,
        evaluations: 0,
    };
    let spec = MetricSpec::new(
        value.id().0.clone(),
        absolute(&value.declaration.metric, window.start),
    );
    let inside: Vec<f64> = cuts.clone();
    let (result, _) = reduce_metric(
        &mut sampler,
        &spec,
        &[],
        &mut None,
        (window.start, window.end),
        &NumericsPolicy::default(),
        &cuts,
        &inside,
        subject,
        None,
        false,
    )?;
    if result.status != MetricStatus::Ok {
        return Err(MantraError::Numerical(format!(
            "{label}: metric `{}` over [{}, {}] has no value ({:?}): a processed value is never \
             given one (issue #317)",
            pv::metric_name(&value.declaration.metric),
            window.start,
            window.end,
            result.status
        )));
    }
    match result.output {
        Some(MetricOutput::Scalar { value, .. }) => Ok(value),
        Some(MetricOutput::Time { time, .. }) => Ok(time - window.start),
        Some(MetricOutput::Fraction { value, .. }) => Ok(value),
        Some(MetricOutput::Count { count, .. }) => Ok(count as f64),
        other => Err(MantraError::Unsupported(format!(
            "{label}: metric `{}` reported {other:?}, which no model input reads",
            pv::metric_name(&value.declaration.metric)
        ))),
    }
}

/// Reads the source over a window through branch solves from the snapshots the solve handed
/// over: a boundary's own state where a point sits on it, a branch from the boundary before it
/// otherwise.
struct BranchSampler<'a, 'b> {
    model: &'a ExecutableModelPlan,
    index: usize,
    before_start: Option<Snapshot<ForwardValue>>,
    boundaries: Vec<Snapshot<ForwardValue>>,
    random: &'a BTreeMap<SemanticId, ForwardValue>,
    branch: &'a mut ValueBranch<'b>,
    segments: Vec<Segment>,
    evaluations: usize,
}

impl BranchSampler<'_, '_> {
    fn source(
        &self,
        snapshot: &Snapshot<ForwardValue>,
        compartments: &[f64],
        time: f64,
    ) -> Result<f64> {
        let ode = crate::ode::generic_ode_kernel(self.model)?;
        let state: BTreeMap<SemanticId, ForwardValue> = ode
            .compartments
            .iter()
            .zip(compartments)
            .map(|(id, v)| (id.clone(), ForwardValue::constant(*v, 0)))
            .collect();
        let mut fixed = snapshot.fixed.clone();
        if self.model.reads_time {
            fixed.insert(
                mantra_model::time_leaf_synthetic_id(),
                ForwardValue::constant(time, 0),
            );
        }
        Ok(self
            .model
            .evaluate_processed_source(self.index, &fixed, self.random, &state)?
            .value())
    }
}

impl Sampler for BranchSampler<'_, '_> {
    fn segments(&self) -> &[Segment] {
        &self.segments
    }

    fn eval(&mut self, points: &[(f64, AnalysisProbeSide)]) -> Result<Vec<f64>> {
        self.evaluations += points.len();
        let mut values = vec![f64::NAN; points.len()];
        // Points read off a snapshot, and the rest grouped by the boundary they branch from.
        let mut branches: BTreeMap<usize, Vec<(f64, usize)>> = BTreeMap::new();
        for (k, &(time, side)) in points.iter().enumerate() {
            if side == AnalysisProbeSide::Before {
                if let Some(before) = self.before_start.as_ref().filter(|b| b.time == time) {
                    values[k] = self.source(
                        before,
                        &before
                            .compartments
                            .iter()
                            .map(DualNumber::value)
                            .collect::<Vec<_>>(),
                        time,
                    )?;
                    continue;
                }
            }
            if side == AnalysisProbeSide::After {
                if let Some(boundary) = self.boundaries.iter().find(|b| b.time == time) {
                    let compartments: Vec<f64> = boundary
                        .compartments
                        .iter()
                        .map(DualNumber::value)
                        .collect();
                    values[k] = self.source(boundary, &compartments, time)?;
                    continue;
                }
            }
            let from = self
                .boundaries
                .iter()
                .rposition(|b| b.time < time)
                .ok_or_else(|| {
                    MantraError::Numerical(format!(
                        "a processed value's window was read at {time}, before its first state"
                    ))
                })?;
            branches.entry(from).or_default().push((time, k));
        }
        for (from, mut targets) in branches {
            targets.sort_by(|a, b| a.0.total_cmp(&b.0));
            let times: Vec<f64> = targets.iter().map(|t| t.0).collect();
            let snapshot = self.boundaries[from].clone();
            let states = (self.branch)(&snapshot, &times)?;
            for ((time, k), compartments) in targets.into_iter().zip(states) {
                values[k] = self.source(&snapshot, &compartments, time)?;
            }
        }
        Ok(values)
    }

    fn evaluations(&self) -> usize {
        self.evaluations
    }
}

impl ReduceSampler for BranchSampler<'_, '_> {
    fn as_sampler(&mut self) -> &mut dyn Sampler {
        self
    }

    fn output_integral(&mut self, _numerics: &NumericsPolicy) -> Result<Outcome> {
        Err(MantraError::Unsupported(
            "a processed value's integral is its quadrature compartment, never an output \
             integral"
                .into(),
        ))
    }
}
