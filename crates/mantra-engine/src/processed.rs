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
use mantra_model::metric_contract::{
    Comparison, CrossingDirection, EventSide, MetricKind, MetricSpec, ReferenceSpec,
};
use mantra_model::processed_values::{
    self as pv, Availability, CompiledProcessedValue, MetricClass, ProcessedWindow,
};
use mantra_model::tangent::Tangent;
use mantra_model::{DualNumber, ExecutableModelPlan, ForwardValue, SemanticId};
use mantra_types::{MantraError, Result};

use crate::covariates::SeriesCovariateBreakpoint;
use crate::derived_metrics::primitives::{self, Detail, Outcome, Sampler, Segment};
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

/// A reference value's solve at the loop's own derivative order: the predictions' carriers of
/// a reference model on a synthetic subject, with the subject's own parameter and covariate
/// slots.
pub(crate) type ReferenceSolve<'a, T> = dyn FnMut(&ExecutableModelPlan, &SubjectEvents, &BTreeMap<SemanticId, T>) -> Result<Vec<T>>
    + 'a;

/// A value-only branch: the compartments at each of `targets` (ascending, none before the
/// snapshot's time) of the solve restarted from a snapshot.
pub(crate) type ValueBranch<'a> =
    dyn FnMut(&Snapshot<ForwardValue>, &[f64]) -> Result<Vec<Vec<f64>>> + 'a;

#[derive(Debug, Clone)]
struct Tracked<T> {
    index: usize,
    /// The model's own compartments, before the hidden quadratures.
    declared: usize,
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
) -> Result<Vec<(Window, Vec<f64>)>> {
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
    let finish = |windows: Vec<Window>| -> Result<Vec<(Window, Vec<f64>)>> {
        for window in &windows {
            if !(window.start.is_finite() && window.end.is_finite() && window.end > window.start) {
                return Err(no_anchor(&format!(
                    "[{}, {}] is empty or reversed (two anchors at one instant are ambiguous)",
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
        }
        Ok(windows.into_iter().map(|w| (w, Vec::new())).collect())
    };
    // A window cut at the administration instant of a dose whose lag the model supplies moves
    // with the parameters: its edge would need a moving switch of the window. Refused by name.
    if let ProcessedWindow::Anchored { anchor, .. }
    | ProcessedWindow::AnchorInterval { anchor, .. } = &value.declaration.window
    {
        let administration = matches!(
            anchor,
            mantra_model::clocks::TimeAnchor::Dose {
                basis: mantra_model::clocks::DoseAnchorBasis::Administration,
                ..
            } | mantra_model::clocks::TimeAnchor::InfusionStart { .. }
                | mantra_model::clocks::TimeAnchor::InfusionEnd { .. }
        );
        let moving = ["lag", "rate", "duration"]
            .iter()
            .any(|field| mantra_model::clocks::model_sources_dose_field(&model.model, field));
        if administration && moving {
            return Err(MantraError::Unsupported(format!(
                "{label}: its window is cut at a dose's administration instant, and the model \
                 supplies the dose's lag, rate or duration, so the window's edge moves with the \
                 parameters; a window with a moving edge is not supported (issue #317): anchor it \
                 on the dose record (`basis: record`) or supply the lag as data"
            )));
        }
    }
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
            select: AnchorSelect::Named(AnchorSelectName::Last),
            start_offset,
            end_offset,
            start_side,
            end_side,
        } => {
            // The most recent window: one per matching anchor, each held until the next closes.
            let instants = crate::clocks::anchor_instants(
                model,
                subject,
                anchor,
                AnchorSelect::Named(AnchorSelectName::Last),
                &reader,
            )?;
            if instants.is_empty() {
                return Err(no_anchor(&format!("it has no `{}` anchor", anchor.kind())));
            }
            return finish(
                instants
                    .iter()
                    .map(|at| Window {
                        start: at + start_offset,
                        end: at + end_offset,
                        start_side: *start_side,
                        end_side: *end_side,
                    })
                    .collect(),
            );
        }
        ProcessedWindow::AnchorInterval {
            anchor,
            select: AnchorSelect::Named(AnchorSelectName::Last),
            start_side,
            end_side,
        } => {
            // The most recent interval: one per consecutive pair of matching anchors.
            let instants = crate::clocks::anchor_instants(
                model,
                subject,
                anchor,
                AnchorSelect::Named(AnchorSelectName::Last),
                &reader,
            )?;
            if instants.len() < 2 {
                return Err(no_anchor(&format!(
                    "it has {} `{}` anchor(s), and an interval needs two",
                    instants.len(),
                    anchor.kind()
                )));
            }
            return finish(
                instants
                    .windows(2)
                    .map(|pair| Window {
                        start: pair[0],
                        end: pair[1],
                        start_side: *start_side,
                        end_side: *end_side,
                    })
                    .collect(),
            );
        }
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
    finish(vec![window]).map(|mut windows| {
        windows[0].1 = cycle_starts;
        windows
    })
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
        reference: &mut ReferenceSolve<'_, T>,
    ) -> Result<Self> {
        let mut tracked = Vec::new();
        let declared = model.kernel.compartment_names().len();
        for (index, value) in model.processed.iter().enumerate() {
            let id = value.id();
            if let (Availability::Reference { regimen }, Some(plan)) =
                (&value.declaration.availability, &value.reference)
            {
                let events = reference_events(model, subject, value, regimen, plan.cycles)?;
                let mut slots = fixed.clone();
                slots.insert(
                    SemanticId("__reference_sigma".into()),
                    T::constant(1.0, dimension),
                );
                let carriers = reference(&plan.plan, &events, &slots).map_err(|e| {
                    MantraError::Numerical(format!(
                        "subject {}: {} (a model-based reference predictor): {e}",
                        subject.subject.0,
                        value.label()
                    ))
                })?;
                let carrier = carriers.into_iter().next().ok_or_else(|| {
                    MantraError::Numerical(format!(
                        "subject {}: {} has no reference value",
                        subject.subject.0,
                        value.label()
                    ))
                })?;
                fixed.insert(pv::value_slot(id), carrier);
                fixed.insert(pv::available_slot(id), T::constant(1.0, dimension));
                continue;
            }
            let instances = resolve_window(model, subject, value)?;
            fixed.insert(pv::value_slot(id), T::constant(0.0, dimension));
            fixed.insert(pv::available_slot(id), T::constant(0.0, dimension));
            if value.quadrature.is_some() {
                fixed.insert(pv::window_slot(id), T::constant(0.0, dimension));
                // The quadrature runs over the union of the instances; each reads its change.
                let mut spans: Vec<(f64, f64)> =
                    instances.iter().map(|(w, _)| (w.start, w.end)).collect();
                spans.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut union: Vec<(f64, f64)> = Vec::new();
                for (a, b) in spans {
                    match union.last_mut() {
                        Some(last) if a <= last.1 => last.1 = last.1.max(b),
                        _ => union.push((a, b)),
                    }
                }
                for (a, b) in union {
                    for (time, on) in [(a, 1.0), (b, 0.0)] {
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
            }
            let first_end = instances
                .iter()
                .map(|(w, _)| (w.end, w.end_side))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .expect("a value has a window");
            for endpoint in &value.unguarded_endpoints {
                let endpoint_id = &model.endpoints[*endpoint].id;
                let early = subject.events.iter().find(|record| {
                    record.endpoint.as_ref() == Some(endpoint_id)
                        && (record.time < first_end.0
                            || (record.time == first_end.0 && first_end.1 == EventSide::After))
                });
                if let Some(record) = early {
                    return Err(MantraError::Validation(format!(
                        "subject {}: the record at source row {} (time {}) reads {} through \
                         endpoint {}, but the value is available only once its window closes \
                         (at {}); read it inside the branch of a `select` on its own \
                         `has_processed` (issue #317)",
                        subject.subject.0,
                        record.source_row,
                        record.time,
                        value.label(),
                        endpoint_id.0,
                        first_end.0
                    )));
                }
            }
            for (window, cycle_starts) in instances {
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
                let acts_at_end = subject.events.iter().any(|record| {
                    record.time == window.end && !crate::ode::is_observation_like(&record.event)
                });
                tracked.push(Tracked {
                    index,
                    declared,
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
                    before.compartments[..tracked.declared]
                        .iter()
                        .map(DualNumber::value)
                        .collect(),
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
        carrier_random: &BTreeMap<SemanticId, T>,
        branch: &mut ValueBranch<'_>,
        carrier_branch: &mut CarrierBranch<'_, T>,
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
        // The quadrature runs over every instance of a rolling window: an instance reads its change.
        let change = |q: usize| match tracked.boundaries.first() {
            Some(start) => state[q].subtract(&start.compartments[q]),
            None => state[q].clone(),
        };
        let carrier = match (value.class, value.quadrature) {
            (MetricClass::Integral, Some(q)) => change(q),
            (MetricClass::TimeWeightedAverage, Some(q)) => change(q).scale(1.0 / length),
            _ => {
                let before_start = tracked.before_start.clone();
                let boundaries = tracked.boundaries.clone();
                let (reduced, outcome) = reduce(
                    &label,
                    model,
                    tracked.index,
                    subject,
                    window,
                    before_start.as_ref().map(Snapshot::values),
                    boundaries.iter().map(Snapshot::values).collect(),
                    random,
                    branch,
                )?;
                if self.carriers {
                    let mut points = Points {
                        model,
                        index: tracked.index,
                        window,
                        before_start: before_start.as_ref(),
                        boundaries: &boundaries,
                        random: carrier_random,
                        random_values: random,
                        carriers: carrier_branch,
                        values: branch,
                        label: &label,
                    };
                    points.carrier(value, outcome.as_ref(), reduced, state)?
                } else {
                    // The same construction on values alone: a located instant is refined to
                    // the solver's own precision, so the value is as smooth in the parameters as
                    // its derivatives say. Where the construction has no derivative (a count, a
                    // tangential crossing) the reducer's value stands: a simulation reads it.
                    let before: Option<Snapshot<ForwardValue>> =
                        before_start.as_ref().map(Snapshot::values);
                    let values: Vec<Snapshot<ForwardValue>> =
                        boundaries.iter().map(Snapshot::values).collect();
                    let plain: Vec<ForwardValue> = state
                        .iter()
                        .map(|v| ForwardValue::constant(v.value(), 0))
                        .collect();
                    // The two reads never nest, so they share the one value branch.
                    let shared = std::cell::RefCell::new(branch);
                    let mut value_branch_ref = |snapshot: &Snapshot<ForwardValue>, time: f64| {
                        Ok((shared.borrow_mut())(snapshot, &[time])?
                            .remove(0)
                            .into_iter()
                            .map(|v| ForwardValue::constant(v, 0))
                            .collect())
                    };
                    let mut second = |snapshot: &Snapshot<ForwardValue>, targets: &[f64]| {
                        (shared.borrow_mut())(snapshot, targets)
                    };
                    let mut points = Points {
                        model,
                        index: tracked.index,
                        window,
                        before_start: before.as_ref(),
                        boundaries: &values,
                        random,
                        random_values: random,
                        carriers: &mut value_branch_ref,
                        values: &mut second,
                        label: &label,
                    };
                    match points.carrier(value, outcome.as_ref(), reduced, &plain) {
                        Ok(located) => T::constant(located.value(), self.dimension),
                        Err(MantraError::Unsupported(_)) => T::constant(reduced, self.dimension),
                        Err(other) => return Err(other),
                    }
                }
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
) -> Result<(f64, Option<Outcome>)> {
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
    let (result, outcome) = reduce_metric(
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
    let reduced = match result.output {
        Some(MetricOutput::Scalar { value, .. }) => value,
        Some(MetricOutput::Time { time, .. }) => time - window.start,
        Some(MetricOutput::Fraction { value, .. }) => value,
        Some(MetricOutput::Count { count, .. }) => count as f64,
        other => {
            return Err(MantraError::Unsupported(format!(
                "{label}: metric `{}` reported {other:?}, which no model input reads",
                pv::metric_name(&value.declaration.metric)
            )))
        }
    };
    Ok((reduced, outcome))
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

/// A branch of the solve at the loop's own derivative order: the compartments' carriers at a
/// time, restarted from a snapshot.
pub(crate) type CarrierBranch<'a, T> = dyn FnMut(&Snapshot<T>, f64) -> Result<Vec<T>> + 'a;

/// The right-hand side of the dynamics at `state` and `time`, with a snapshot's data slots and
/// infusion rates (the piece's own dynamics), in any carrier.
fn rhs<U: DualNumber>(
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, U>,
    random: &BTreeMap<SemanticId, U>,
    infusion_rates: &[f64],
    state: &[U],
    time: &U,
) -> Result<Vec<U>> {
    let ode = crate::ode::generic_ode_kernel(model)?;
    let dimension = time.dimension();
    let mut at = fixed.clone();
    at.insert(mantra_model::time_leaf_synthetic_id(), time.clone());
    let named: BTreeMap<SemanticId, U> = ode
        .compartments
        .iter()
        .cloned()
        .zip(state.iter().cloned())
        .collect();
    let mut scratch = Vec::new();
    model.ode_tape_forward(&at, random, &named, &mut scratch)?;
    let mut values = (0..state.len())
        .map(|index| model.ode_tape_compartment(&scratch, index).cloned())
        .collect::<Result<Vec<_>>>()?;
    for (value, rate) in values.iter_mut().zip(infusion_rates) {
        if *rate != 0.0 {
            *value = value.add(&U::constant(*rate, dimension));
        }
    }
    Ok(values)
}

/// The source of processed value `index` at `state` and `time`, in any carrier.
fn source<U: DualNumber>(
    model: &ExecutableModelPlan,
    index: usize,
    fixed: &BTreeMap<SemanticId, U>,
    random: &BTreeMap<SemanticId, U>,
    state: &[U],
    time: &U,
) -> Result<U> {
    let ode = crate::ode::generic_ode_kernel(model)?;
    let named: BTreeMap<SemanticId, U> = ode
        .compartments
        .iter()
        .cloned()
        .zip(state.iter().cloned())
        .collect();
    let mut at = fixed.clone();
    at.insert(mantra_model::time_leaf_synthetic_id(), time.clone());
    model.evaluate_processed_source(index, &at, random, &named)
}

fn lift<U: DualNumber>(map: &BTreeMap<SemanticId, U>) -> BTreeMap<SemanticId, Tangent<U>> {
    map.iter()
        .map(|(id, v)| (id.clone(), Tangent::fixed(v.clone())))
        .collect()
}

/// The source and its time derivative along the flow at `state`: `(y, dy/dt)`, carriers both.
fn source_and_rate<U: DualNumber>(
    model: &ExecutableModelPlan,
    index: usize,
    fixed: &BTreeMap<SemanticId, U>,
    random: &BTreeMap<SemanticId, U>,
    infusion_rates: &[f64],
    state: &[U],
    time: &U,
) -> Result<(U, U)> {
    let rates = rhs(model, fixed, random, infusion_rates, state, time)?;
    let lifted: Vec<Tangent<U>> = state
        .iter()
        .cloned()
        .zip(rates)
        .map(|(x, f)| Tangent::new(x, f))
        .collect();
    let clock = Tangent::new(time.clone(), U::constant(1.0, time.dimension()));
    let y = source(model, index, &lift(fixed), &lift(random), &lifted, &clock)?;
    Ok((y.value, y.tangent))
}

/// `(dy/dt, d2y/dt2)` along the flow at a value state: the location of an extremum or a
/// crossing refines on them, and the derivative parts' Newton step divides by the second.
fn rate_and_curvature(
    model: &ExecutableModelPlan,
    index: usize,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    infusion_rates: &[f64],
    state: &[f64],
    time: f64,
) -> Result<(f64, f64)> {
    type V = ForwardValue;
    let x: Vec<V> = state.iter().map(|v| V::constant(*v, 0)).collect();
    let t = V::constant(time, 0);
    // The state with its rate, `x + f eps`, and that rate's own rate `J f`.
    let f = rhs(model, fixed, random, infusion_rates, &x, &t)?;
    let lifted: Vec<Tangent<V>> = x
        .iter()
        .cloned()
        .zip(f.iter().cloned())
        .map(|(x, f)| Tangent::new(x, f))
        .collect();
    let clock = Tangent::new(t.clone(), V::constant(1.0, 0));
    let jf = rhs(
        model,
        &lift(fixed),
        &lift(random),
        infusion_rates,
        &lifted,
        &clock,
    )?;
    let twice: Vec<Tangent<Tangent<V>>> = lifted
        .into_iter()
        .zip(jf)
        .map(|(x, f)| Tangent::new(x, f))
        .collect();
    let clock2 = Tangent::new(
        clock,
        Tangent::new(V::constant(1.0, 0), V::constant(0.0, 0)),
    );
    let y = source(
        model,
        index,
        &lift(&lift(fixed)),
        &lift(&lift(random)),
        &twice,
        &clock2,
    )?;
    Ok((y.value.tangent.value(), y.tangent.tangent.value()))
}

/// One edge of a stretch: its instant (a carrier) and the state there.
type Edge<T> = (T, Vec<T>);

/// A stretch of a window on one side of a threshold: its entry and its exit.
type Stretch<T> = [Edge<T>; 2];

/// What a located instant is the root of.
#[derive(Debug, Clone, Copy)]
enum Root {
    /// An interior extremum: the source's rate.
    Extremum,
    /// A crossing of a threshold by the source.
    Crossing(f64),
}

/// The closing window of one value, read at the loop's derivative order: every carrier a
/// processed value is built from.
struct Points<'a, 'b, T> {
    model: &'a ExecutableModelPlan,
    index: usize,
    window: Window,
    before_start: Option<&'a Snapshot<T>>,
    boundaries: &'a [Snapshot<T>],
    random: &'a BTreeMap<SemanticId, T>,
    random_values: &'a BTreeMap<SemanticId, ForwardValue>,
    carriers: &'a mut CarrierBranch<'b, T>,
    values: &'a mut ValueBranch<'b>,
    label: &'a str,
}

impl<T: DualNumber> Points<'_, '_, T> {
    fn refuse(&self, why: impl std::fmt::Display) -> MantraError {
        MantraError::Unsupported(format!(
            "{}: {why}; its derivative is not defined there, and a processed value is never \
             given a chosen branch or a smoothed one (issue #317)",
            self.label
        ))
    }

    /// The snapshot whose dynamics hold at `(time, side)`, and whether the point sits on it.
    fn piece(&self, time: f64, side: AnalysisProbeSide) -> Result<(Snapshot<T>, bool)> {
        if side == AnalysisProbeSide::Before {
            if let Some(before) = self.before_start.filter(|b| b.time == time) {
                return Ok((before.clone(), true));
            }
        }
        if side == AnalysisProbeSide::After {
            if let Some(boundary) = self.boundaries.iter().find(|b| b.time == time) {
                return Ok((boundary.clone(), true));
            }
        }
        self.boundaries
            .iter()
            .rev()
            .find(|b| b.time < time)
            .cloned()
            .map(|b| (b, false))
            .ok_or_else(|| {
                MantraError::Numerical(format!(
                    "{}: the window was read at {time}, before its first state",
                    self.label
                ))
            })
    }

    /// The compartments' carriers at `(time, side)`, with the snapshot whose dynamics hold.
    fn state(&mut self, time: f64, side: AnalysisProbeSide) -> Result<(Snapshot<T>, Vec<T>)> {
        let (snapshot, on) = self.piece(time, side)?;
        if on {
            let state = snapshot.compartments.clone();
            return Ok((snapshot, state));
        }
        let state = (self.carriers)(&snapshot, time)?;
        Ok((snapshot, state))
    }

    /// The compartments' values at an interior `time`, with the snapshot's values.
    fn value_state(&mut self, time: f64) -> Result<(Snapshot<ForwardValue>, Vec<f64>)> {
        let (snapshot, _) = self.piece(time, AnalysisProbeSide::After)?;
        let snapshot = snapshot.values();
        let state = (self.values)(&snapshot, &[time])?.remove(0);
        Ok((snapshot, state))
    }

    fn clock(&self, time: f64, dimension: usize) -> T {
        T::constant(time, dimension)
    }

    /// The source's carrier at `(time, side)`.
    fn source_at(&mut self, time: f64, side: AnalysisProbeSide) -> Result<T> {
        let (snapshot, state) = self.state(time, side)?;
        let dimension = state[0].dimension();
        source(
            self.model,
            self.index,
            &snapshot.fixed,
            self.random,
            &state,
            &self.clock(time, dimension),
        )
    }

    /// The source's rate at `(time, side)`, a carrier.
    fn rate_at(&mut self, time: f64, side: AnalysisProbeSide) -> Result<(T, T)> {
        let (snapshot, state) = self.state(time, side)?;
        let dimension = state[0].dimension();
        source_and_rate(
            self.model,
            self.index,
            &snapshot.fixed,
            self.random,
            &snapshot.infusion_rates,
            &state,
            &self.clock(time, dimension),
        )
    }

    /// A time the value reduction located as a root, refined on values by Newton steps and then
    /// carried exactly: `t + delta` with `delta` of value zero and every derivative of the
    /// moving instant, from a Newton solve in the carrier algebra along the flow (each step
    /// fixes one more order), the state at `t + delta` with it.
    fn located(&mut self, time: f64, root: Root) -> Result<(f64, T, Vec<T>, Snapshot<T>)> {
        let mut t = time;
        let mut slope = 0.0;
        let length = self.window.end - self.window.start;
        for _ in 0..6 {
            let (snapshot, state) = self.value_state(t)?;
            let (rate, curvature) = rate_and_curvature(
                self.model,
                self.index,
                &snapshot.fixed,
                self.random_values,
                &snapshot.infusion_rates,
                &state,
                t,
            )?;
            let (residual, derivative) = match root {
                Root::Extremum => (rate, curvature),
                Root::Crossing(threshold) => {
                    let x: Vec<ForwardValue> = state
                        .iter()
                        .map(|v| ForwardValue::constant(*v, 0))
                        .collect();
                    let y = source(
                        self.model,
                        self.index,
                        &snapshot.fixed,
                        self.random_values,
                        &x,
                        &ForwardValue::constant(t, 0),
                    )?
                    .value();
                    (y - threshold, rate)
                }
            };
            if !(derivative.is_finite() && derivative != 0.0) {
                return Err(self.refuse(match root {
                    Root::Extremum => format!("the extremum at {t} has no curvature"),
                    Root::Crossing(c) => format!("the crossing of {c} at {t} is tangential"),
                }));
            }
            slope = derivative;
            let step = residual / derivative;
            t -= step;
            if step.abs() <= 1e-14 * (1.0 + t.abs()) {
                break;
            }
        }
        let tolerance = 1e-9 * length;
        let (piece, _) = self.piece(t, AnalysisProbeSide::After)?;
        let next = self
            .boundaries
            .iter()
            .find(|b| b.time > piece.time)
            .map_or(self.window.end, |b| b.time);
        if t - piece.time <= tolerance || next - t <= tolerance {
            return Err(self.refuse(format!(
                "the located instant {t} sits on a discontinuity or the window's edge"
            )));
        }
        // How flat a crossing may be before its time is tangential: a rate small against the
        // source's scale over the window.
        if let Root::Crossing(_) = root {
            let scale = self
                .source_at(t, AnalysisProbeSide::After)?
                .value()
                .abs()
                .max(1e-300);
            if slope.abs() * length <= 1e-6 * scale {
                return Err(self.refuse(format!("the crossing at {t} is tangential")));
            }
        }
        let (snapshot, x0) = self.state(t, AnalysisProbeSide::After)?;
        let dimension = x0[0].dimension();
        let order = x0[0].derivative_order();
        let start = self.clock(t, dimension);
        let mut delta = T::constant(0.0, dimension);
        let model = self.model;
        let random = self.random;
        let mut rhs_of = |y: &[T], at: &T| {
            rhs(
                model,
                &snapshot.fixed,
                random,
                &snapshot.infusion_rates,
                y,
                at,
            )
        };
        for _ in 0..=order.max(1) {
            let shifted = crate::switch_jumps::flow(&x0, &start, &delta, order, &mut rhs_of)?;
            let at = start.add(&delta);
            let residual = match root {
                Root::Extremum => {
                    source_and_rate(
                        model,
                        self.index,
                        &snapshot.fixed,
                        random,
                        &snapshot.infusion_rates,
                        &shifted,
                        &at,
                    )?
                    .1
                }
                Root::Crossing(threshold) => {
                    source(model, self.index, &snapshot.fixed, random, &shifted, &at)?
                        .add(&T::constant(-threshold, dimension))
                }
            };
            delta = delta.subtract(&residual.scale(1.0 / slope));
            delta = delta.add(&T::constant(-delta.value(), dimension));
        }
        let shifted = crate::switch_jumps::flow(&x0, &start, &delta, order, &mut rhs_of)?;
        Ok((t, delta, shifted, snapshot))
    }

    /// Every crossing of `threshold` on the window, by the reducer that measured the value.
    fn crossings(&mut self, threshold: f64) -> Result<Vec<primitives::Crossing>> {
        let before = self.before_start.map(Snapshot::values);
        let boundaries: Vec<Snapshot<ForwardValue>> =
            self.boundaries.iter().map(Snapshot::values).collect();
        let cuts: Vec<f64> = boundaries
            .iter()
            .map(|b| b.time)
            .filter(|&t| t > self.window.start && t < self.window.end)
            .chain([self.window.start, self.window.end])
            .collect();
        let segments = build_segments(
            self.window.start,
            self.window.end,
            &cuts,
            Some(self.window.start_side),
            Some(self.window.end_side),
        )?;
        let mut sampler = BranchSampler {
            model: self.model,
            index: self.index,
            before_start: before,
            boundaries,
            random: self.random_values,
            branch: self.values,
            segments,
            evaluations: 0,
        };
        primitives::crossings_of(&mut sampler, threshold, &NumericsPolicy::default())?.ok_or_else(
            || {
                MantraError::Numerical(format!(
                    "{}: the source is not finite over the window",
                    self.label
                ))
            },
        )
    }

    /// The carrier of one crossing's time: its own where it is a root, a data time where the
    /// trajectory jumps across the threshold at a discontinuity.
    fn crossing_time(&mut self, crossing: &primitives::Crossing, threshold: f64) -> Result<T> {
        let dimension = self.boundaries[0].compartments[0].dimension();
        if crossing.from_flat {
            return Err(self.refuse(format!(
                "the source sits on the threshold {threshold} before crossing it at {}",
                crossing.time
            )));
        }
        if crossing.at_jump {
            return Ok(T::constant(crossing.time, dimension));
        }
        let (t, delta, _, _) = self.located(crossing.time, Root::Crossing(threshold))?;
        Ok(T::constant(t, dimension).add(&delta))
    }

    /// The carrier of `value`'s metric (issue #317): its value is replaced by the reducer's by
    /// the caller, so only its derivatives matter here.
    fn carrier(
        &mut self,
        value: &CompiledProcessedValue,
        outcome: Option<&Outcome>,
        reduced: f64,
        state: &[T],
    ) -> Result<T> {
        let dimension = state[0].dimension();
        let start = self.window.start;
        let length = self.window.end - start;
        let edges = |t: f64, boundaries: &[Snapshot<T>]| {
            t == self.window.start || t == self.window.end || boundaries.iter().any(|b| b.time == t)
        };
        let metric = absolute(&value.declaration.metric, start);
        let class = value.class;
        match (&metric, class) {
            (_, MetricClass::Extremum { time, .. }) => {
                let Some(Detail::Extremum {
                    time: at,
                    side,
                    tied_locations,
                    plateau,
                    ..
                }) = outcome.and_then(|o| o.detail.clone())
                else {
                    return Err(self.refuse("the extremum has no location"));
                };
                if plateau || tied_locations > 1 {
                    return Err(self.refuse(format!(
                        "the extremum is a plateau or is attained at {tied_locations} places"
                    )));
                }
                if edges(at, self.boundaries) {
                    let (y, rate) = self.rate_at(at, side)?;
                    if rate.value().abs() * length <= 1e-6 * y.value().abs().max(1e-300) {
                        return Err(self.refuse(format!(
                            "the extremum at {at} is stationary on a discontinuity or the \
                             window's edge"
                        )));
                    }
                    return Ok(if time {
                        T::constant(at - start, dimension)
                    } else {
                        y
                    });
                }
                let (t, delta, shifted, snapshot) = self.located(at, Root::Extremum)?;
                let clock = T::constant(t, dimension).add(&delta);
                if time {
                    Ok(clock.add(&T::constant(-start, dimension)))
                } else {
                    source(
                        self.model,
                        self.index,
                        &snapshot.fixed,
                        self.random,
                        &shifted,
                        &clock,
                    )
                }
            }
            (MetricKind::ValueAtTime { time, event_side }, _) => {
                let side = match event_side {
                    Some(EventSide::Before) => AnalysisProbeSide::Before,
                    _ => AnalysisProbeSide::After,
                };
                self.source_at(*time, side)
            }
            (MetricKind::SlopeAtTime { time, side }, _) => {
                let side = match side {
                    EventSide::Before => AnalysisProbeSide::Before,
                    EventSide::After => AnalysisProbeSide::After,
                };
                Ok(self.rate_at(*time, side)?.1)
            }
            (
                MetricKind::FirstCrossing {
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
                },
                _,
            ) => {
                let matching: Vec<primitives::Crossing> = self
                    .crossings(*threshold)?
                    .into_iter()
                    .filter(|c| match direction {
                        CrossingDirection::Rising => c.rising,
                        CrossingDirection::Falling => !c.rising,
                        CrossingDirection::Either => true,
                    })
                    .collect();
                let chosen = match &metric {
                    MetricKind::FirstCrossing { .. } => matching.first(),
                    MetricKind::LastCrossing { .. } => matching.last(),
                    MetricKind::TimeOfNthCrossing { n, .. } => matching.get(n - 1),
                    _ => unreachable!(),
                }
                .cloned()
                .ok_or_else(|| self.refuse("the crossing the value reduced is not found again"))?;
                Ok(self
                    .crossing_time(&chosen, *threshold)?
                    .add(&T::constant(-start, dimension)))
            }
            (
                MetricKind::DurationAbove { threshold, .. }
                | MetricKind::DurationBelow { threshold, .. },
                _,
            ) => {
                let above = matches!(metric, MetricKind::DurationAbove { .. });
                self.duration(*threshold, above, state)
            }
            (MetricKind::ConditionDurationFraction { condition }, _) => {
                let above = matches!(
                    condition.comparison,
                    Comparison::GreaterThan | Comparison::GreaterThanOrEqual
                );
                Ok(self
                    .duration(condition.threshold, above, state)?
                    .scale(1.0 / length))
            }
            (
                MetricKind::ExcessIntegral { threshold }
                | MetricKind::DeficitIntegral { threshold },
                _,
            ) => {
                let excess = matches!(metric, MetricKind::ExcessIntegral { .. });
                self.clipped_integral(value, *threshold, excess, state)
            }
            (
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
                },
                _,
            ) => {
                let side = |s: &Option<EventSide>| match s {
                    Some(EventSide::Before) => AnalysisProbeSide::Before,
                    _ => AnalysisProbeSide::After,
                };
                let y = self.source_at(*time, side(event_side))?;
                let percent = matches!(metric, MetricKind::PercentChangeFromReferenceAtTime { .. });
                let r = match reference {
                    ReferenceSpec::TrajectoryValue { time, event_side } => {
                        self.source_at(*time, side(event_side))?
                    }
                    // A declared covariate or series is data: it carries no derivative. Its
                    // value is what makes the reducer's value, so solve it from that value.
                    _ => {
                        let sign = match direction {
                            mantra_model::metric_contract::ChangeDirection::Increase => 1.0,
                            mantra_model::metric_contract::ChangeDirection::Decrease => -1.0,
                        };
                        let r = if percent {
                            y.value() / (1.0 + sign * reduced / 100.0)
                        } else {
                            y.value() - sign * reduced
                        };
                        T::constant(r, dimension)
                    }
                };
                let change = match direction {
                    mantra_model::metric_contract::ChangeDirection::Increase => y.subtract(&r),
                    mantra_model::metric_contract::ChangeDirection::Decrease => r.subtract(&y),
                };
                Ok(if percent {
                    change.divide(&r).scale(100.0)
                } else {
                    change
                })
            }
            _ => Err(MantraError::Unsupported(format!(
                "{}: metric `{}` has a value as a processed value but no derivative a fit could \
                 use ({}); it can drive a simulation, not an estimation (issue #317)",
                self.label,
                pv::metric_name(&value.declaration.metric),
                class
                    .non_differentiable()
                    .unwrap_or("its event time depends on a sustained or detected condition")
            ))),
        }
    }

    /// The stretches of the window on one side of `threshold` (above for `above`), each as its
    /// entry and exit: an instant (a carrier, a data time at the window's edges and at a jump)
    /// with the state there.
    fn stretches(&mut self, threshold: f64, above: bool, state: &[T]) -> Result<Vec<Stretch<T>>> {
        let dimension = state[0].dimension();
        let (start, end) = (self.window.start, self.window.end);
        let start_side = match self.window.start_side {
            EventSide::Before => AnalysisProbeSide::Before,
            EventSide::After => AnalysisProbeSide::After,
        };
        let (_, at_start) = self.state(start, start_side)?;
        let y = self.source_at(start, start_side)?.value();
        let mut edges: Vec<(T, Vec<T>)> = Vec::new();
        if (above && y > threshold) || (!above && y < threshold) {
            edges.push((T::constant(start, dimension), at_start));
        }
        for crossing in self.crossings(threshold)? {
            if crossing.from_flat {
                return Err(self.refuse(format!(
                    "the source sits on the threshold {threshold} before crossing it at {}",
                    crossing.time
                )));
            }
            if crossing.at_jump {
                let (_, at) = self.state(crossing.time, AnalysisProbeSide::After)?;
                edges.push((T::constant(crossing.time, dimension), at));
                continue;
            }
            let (t, delta, shifted, _) = self.located(crossing.time, Root::Crossing(threshold))?;
            edges.push((T::constant(t, dimension).add(&delta), shifted));
        }
        if edges.len() % 2 == 1 {
            edges.push((T::constant(end, dimension), state.to_vec()));
        }
        Ok(edges
            .chunks(2)
            .map(|pair| [pair[0].clone(), pair[1].clone()])
            .collect())
    }

    /// The time the source spends above (or below) `threshold`: the stretches' lengths, each
    /// bounded by crossing times that carry their own derivatives.
    fn duration(&mut self, threshold: f64, above: bool, state: &[T]) -> Result<T> {
        let dimension = state[0].dimension();
        let mut total = T::constant(0.0, dimension);
        for [(t_in, _), (t_out, _)] in self.stretches(threshold, above, state)? {
            total = total.add(&t_out.subtract(&t_in));
        }
        Ok(total)
    }

    /// `integral max(y - c, 0)` (or `max(c - y, 0)`) over the window: on each stretch where the
    /// source is on that side, the running quadrature's change minus the threshold times the
    /// stretch's length, with the quadrature read at each crossing's carried instant.
    fn clipped_integral(
        &mut self,
        value: &CompiledProcessedValue,
        threshold: f64,
        excess: bool,
        state: &[T],
    ) -> Result<T> {
        let q = value
            .quadrature
            .ok_or_else(|| self.refuse("the clipped integral has no quadrature"))?;
        let dimension = state[0].dimension();
        let mut total = T::constant(0.0, dimension);
        for [(t_in, x_in), (t_out, x_out)] in self.stretches(threshold, excess, state)? {
            let area = x_out[q].subtract(&x_in[q]);
            let band = t_out.subtract(&t_in).scale(threshold);
            total = total.add(&if excess {
                area.subtract(&band)
            } else {
                band.subtract(&area)
            });
        }
        Ok(total)
    }
}

/// The synthetic subject a reference value is solved on: `cycles` cycles of its regimen from
/// time zero, each starting with an occurrence of the reference cycle series (valued with the
/// period), its doses at their offsets (a `from_dose` dose the subject's selected dose record,
/// with its amount, route, rate or duration, bioavailability and data lag, untagged), and one
/// observation of the reference endpoint after the last cycle.
fn reference_events(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    value: &CompiledProcessedValue,
    regimen: &pv::ReferenceRegimen,
    cycles: usize,
) -> Result<SubjectEvents> {
    use serde_json::json;
    let label = value.label();
    let reader = crate::clocks::AnchorReader {
        op: "processed".into(),
        describe: format!("the reference regimen of {label}"),
    };
    let mut doses = Vec::new();
    for dose in &regimen.cycle {
        let record = match dose {
            pv::ReferenceDose::Declared {
                offset,
                administration,
                amount,
                rate,
                duration,
                lag,
                bioavailability,
            } => {
                let mut record = json!({"kind": "dose", "administration": administration,
                                        "amount": amount});
                for (key, field) in [
                    ("rate", rate),
                    ("duration", duration),
                    ("lag", lag),
                    ("bioavailability", bioavailability),
                ] {
                    if let Some(v) = field {
                        record[key] = json!(v);
                    }
                }
                (*offset, record)
            }
            pv::ReferenceDose::FromDose {
                offset,
                anchor,
                select,
            } => {
                // The same selection a window's anchor makes, over the subject's dose records.
                let instants =
                    crate::clocks::anchor_instants(model, subject, anchor, *select, &reader)?;
                let (_, at) = selected(&instants, *select).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "subject {}: {label}'s reference dose is taken from a dose record the \
                         subject does not have (it has {} matching) (issue #317)",
                        subject.subject.0,
                        instants.len()
                    ))
                })?;
                let record = subject
                    .events
                    .iter()
                    .find(|r| r.time == at && matches!(r.event, EventKind::Dose { .. }))
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "subject {}: {label}'s reference dose at {at} is not a dose record",
                            subject.subject.0
                        ))
                    })?;
                let mut event = serde_json::to_value(&record.event)
                    .map_err(|e| MantraError::Serialization(e.to_string()))?;
                if let Some(map) = event.as_object_mut() {
                    map.remove("tags");
                }
                (*offset, event)
            }
        };
        doses.push(record);
    }
    let mut records = Vec::new();
    for cycle in 0..cycles {
        let start = cycle as f64 * regimen.period;
        records.push(json!({"time": start, "order": 0, "kind": "series_event",
                            "series": pv::REFERENCE_CYCLE_SERIES, "value": regimen.period}));
        for (offset, dose) in &doses {
            let mut dose = dose.clone();
            dose["time"] = json!(start + offset);
            dose["order"] = json!(1);
            records.push(dose);
        }
    }
    records.push(
        json!({"time": (cycles as f64 + 0.5) * regimen.period, "kind": "observation",
                        "value": 0.0, "endpoint": pv::REFERENCE_ENDPOINT}),
    );
    records.sort_by(|a, b| {
        a["time"]
            .as_f64()
            .unwrap_or(0.0)
            .total_cmp(&b["time"].as_f64().unwrap_or(0.0))
    });
    let records: Vec<serde_json::Value> = records
        .into_iter()
        .enumerate()
        .map(|(row, mut record)| {
            record["subject"] = json!(subject.subject.0);
            record["source_row"] = json!(row);
            record
        })
        .collect();
    let document: mantra_data::CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "series": [{"id": pv::REFERENCE_CYCLE_SERIES,
                    "value": {"type": "numeric", "unit": "1", "lower": 0.0},
                    "missingness": {"policy": "forbidden"}}],
        "records": records
    }))
    .map_err(|e| MantraError::Validation(format!("{label}: the reference regimen: {e}")))?;
    mantra_data::compile_event_document(&document)?
        .subjects
        .into_iter()
        .next()
        .ok_or_else(|| MantraError::Validation(format!("{label}: the reference regimen is empty")))
}
