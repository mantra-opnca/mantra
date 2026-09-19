//! Execution-time dose resolution for models that declare `dose_values` (issue #99).
//!
//! Static lowering (`mantra_data::lower_doses_for_execution`) turns a dose into bolus/infusion
//! boundary actions before any state exists, which is impossible when a dose quantity is an
//! *event-scoped* individual parameter — one whose expression reads the pre-dose compartment
//! amounts. This module instead keeps each unified `Dose` record at its nominal time and lets the
//! kernel's own event loop resolve it: the kernel propagates to the nominal time, hands the
//! current amounts to [`EventScheduler::resolve`], and receives the dose's action at
//! `nominal + lag`. A dose whose lag is positive is queued and re-enters the ordinary event
//! order at its shifted time; an infusion queues its stop at `start + duration`.
//!
//! Event times are [`EventTime`] values that carry their own derivative when a lag or duration is
//! a model parameter, so the sensitivities of every later state flow through the timing exactly.
//! A model with no non-`event` dose source never enters this module: its kernels keep the static
//! lowering, and the scheduler then only orders already-lowered records.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};

use mantra_data::{DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_model::{DoseValueSource, DualNumber, ExecutableModelPlan, SemanticId};
use mantra_types::{MantraError, Result};

/// An event time: its value plus, when the time depends on a model parameter, its derivative
/// carrier. `dual: None` is an exactly-known data time, so propagation over an interval between
/// two such times takes the same arithmetic as before this module existed.
#[derive(Debug, Clone)]
pub(crate) struct EventTime<T: DualNumber> {
    pub value: f64,
    pub dual: Option<T>,
}

impl<T: DualNumber> EventTime<T> {
    pub fn fixed(value: f64) -> Self {
        Self { value, dual: None }
    }

    fn from_dual(dual: T) -> Self {
        Self {
            value: dual.value(),
            dual: Some(dual),
        }
    }

    fn as_dual(&self, dimension: usize) -> T {
        self.dual
            .clone()
            .unwrap_or_else(|| T::constant(self.value, dimension))
    }

    /// `self + shift` where `shift` is `None` for a shift that is exactly known to be data.
    fn shifted(&self, shift: &Shift<T>, dimension: usize) -> Self {
        match shift {
            Shift::Fixed(0.0) => self.clone(),
            Shift::Fixed(amount) if self.dual.is_none() => Self::fixed(self.value + amount),
            Shift::Fixed(amount) => {
                Self::from_dual(self.as_dual(dimension).add_scalar_owned(*amount))
            }
            Shift::Dual(amount) => Self::from_dual(self.as_dual(dimension).add(amount)),
        }
    }

    /// The elapsed time from `self` to `target`.
    pub fn until(&self, target: &Self) -> Result<Elapsed<T>> {
        let value = target.value - self.value;
        if value < 0.0 {
            return Err(MantraError::Validation(
                "events are not time ordered".into(),
            ));
        }
        Ok(match (&self.dual, &target.dual) {
            (None, None) => Elapsed::Fixed(value),
            (from, to) => {
                let dimension = from.as_ref().or(to.as_ref()).map_or(0, T::dimension);
                let to = to
                    .clone()
                    .unwrap_or_else(|| T::constant(target.value, dimension));
                let from = from
                    .clone()
                    .unwrap_or_else(|| T::constant(self.value, dimension));
                Elapsed::Dual(to.subtract(&from))
            }
        })
    }
}

#[derive(Debug, Clone)]
enum Shift<T: DualNumber> {
    Fixed(f64),
    Dual(T),
}

/// An elapsed time between consecutive events. `Fixed` is a plain data interval; `Dual` carries
/// the derivative of an interval whose end points depend on model parameters.
#[derive(Debug, Clone)]
pub(crate) enum Elapsed<T: DualNumber> {
    Fixed(f64),
    Dual(T),
}

impl<T: DualNumber> Elapsed<T> {
    /// True only when the interval is an exactly-known zero; a zero-valued `Dual` still carries a
    /// derivative and must not be skipped.
    pub fn is_exactly_zero(&self) -> bool {
        matches!(self, Self::Fixed(value) if *value == 0.0)
    }

    /// `rate * elapsed`.
    pub fn times(&self, rate: &T) -> T {
        match self {
            Self::Fixed(value) => rate.scale(*value),
            Self::Dual(dual) => rate.multiply(dual),
        }
    }

    /// `rate * elapsed`, reusing `rate`'s storage.
    pub fn times_owned(&self, rate: T) -> T {
        match self {
            Self::Fixed(value) => rate.scale_owned(*value),
            Self::Dual(dual) => rate.multiply_owned(dual),
        }
    }

    /// `exp(rate * elapsed)`.
    pub fn grow(&self, rate: &T) -> T {
        match self {
            Self::Fixed(value) => rate.scale(*value).exp(),
            Self::Dual(dual) => rate.multiply(dual).exp_owned(),
        }
    }

    /// `exp(-rate * elapsed)`.
    pub fn decay(&self, rate: &T) -> T {
        match self {
            Self::Fixed(value) => rate.scale(-*value).exp_owned(),
            Self::Dual(dual) => rate.multiply(dual).scale_owned(-1.0).exp_owned(),
        }
    }
}

/// A resolved dose action, carrying its amount or rate as a derivative-carrying value.
#[derive(Debug, Clone)]
pub(crate) enum Action<T: DualNumber> {
    Bolus {
        amount: T,
    },
    Extravascular {
        amount: T,
        /// Event-scoped values requested via [`EventScheduler::request_extras`], fixed at the
        /// nominal dose time and shared by an infusion's start and stop.
        extras: BTreeMap<SemanticId, T>,
    },
    InfusionStart {
        rate: T,
        administration: DoseAdministration,
        extras: BTreeMap<SemanticId, T>,
    },
    InfusionStop {
        rate: T,
        administration: DoseAdministration,
        extras: BTreeMap<SemanticId, T>,
    },
}

/// What the kernel's event loop receives for one step.
pub(crate) enum Slot<'a, T: DualNumber> {
    /// A statically known record: an observation, reset, or (for models without `dose_values`)
    /// an already-lowered bolus/infusion boundary.
    Record(&'a EventRecord),
    /// A nominal `Dose` record whose quantities are resolved from the current state.
    Deferred(&'a EventRecord),
    /// A previously resolved, time-shifted dose action.
    Action(Action<T>),
}

pub(crate) struct Step<'a, T: DualNumber> {
    pub time: EventTime<T>,
    pub slot: Slot<'a, T>,
}

/// The value of every event-scoped parameter at one non-dose event (an observation-like record or
/// a reset), evaluated from the state after all earlier events (issue #99). Value-level: the
/// derivative carriers are dropped, since no scientific consumer differentiates these yet.
#[derive(Debug, Clone, PartialEq)]
pub struct EventScopedValues {
    pub source_row: usize,
    pub time: f64,
    pub values: BTreeMap<String, f64>,
}

thread_local! {
    static TRACE: std::cell::RefCell<Option<Vec<EventScopedValues>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `run` while collecting [`EventScopedValues`] rows from every kernel event loop that
/// settles its records through [`EventScheduler::settle`] on this thread.
pub(crate) fn with_event_scoped_trace<R>(run: impl FnOnce() -> R) -> (R, Vec<EventScopedValues>) {
    TRACE.with(|trace| *trace.borrow_mut() = Some(Vec::new()));
    let result = run();
    let rows = TRACE.with(|trace| trace.borrow_mut().take().unwrap_or_default());
    (result, rows)
}

fn tracing() -> bool {
    TRACE.with(|trace| trace.borrow().is_some())
}

/// The evaluation context an [`EventScheduler`] needs to resolve a dose: the plan and the seeded
/// fixed and random effects in the same derivative type as the kernel's state.
pub(crate) struct DoseContext<T: DualNumber> {
    fixed: BTreeMap<SemanticId, T>,
    random: BTreeMap<SemanticId, T>,
    dimension: usize,
}

impl<T: DualNumber> DoseContext<T> {
    pub fn new(
        fixed: BTreeMap<SemanticId, T>,
        random: BTreeMap<SemanticId, T>,
        dimension: usize,
    ) -> Self {
        Self {
            fixed,
            random,
            dimension,
        }
    }

    /// Evaluates an individual parameter with `state` in scope. Used for both event-scoped
    /// parameters (real amounts) and ordinary ones (an empty map is enough for them).
    pub fn evaluate(
        &self,
        model: &ExecutableModelPlan,
        id: &SemanticId,
        state: &BTreeMap<SemanticId, T>,
    ) -> Result<T> {
        model.evaluate_individual_with_state(id, &self.fixed, &self.random, state)
    }
}

/// Whether `model` needs execution-time dose resolution at all.
pub(crate) fn resolves_doses_at_execution(model: &ExecutableModelPlan) -> bool {
    model.resolves_doses_at_execution()
}

/// The subject's execution stream: nominal records (doses kept whole) when the model resolves
/// doses at execution time, statically lowered boundary actions otherwise.
pub(crate) fn events_for_execution(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<SubjectEvents> {
    if resolves_doses_at_execution(model) {
        Ok(mantra_data::nominal_events_for_execution(subject))
    } else {
        mantra_data::lower_doses_for_execution(subject)
    }
}

struct Entry<'a, T: DualNumber> {
    time: EventTime<T>,
    order: i64,
    source_row: usize,
    rank: u8,
    sequence: usize,
    slot: Slot<'a, T>,
}

impl<T: DualNumber> Entry<'_, T> {
    fn key(&self) -> (f64, i64, usize, u8, usize) {
        (
            self.time.value,
            self.order,
            self.source_row,
            self.rank,
            self.sequence,
        )
    }
}

impl<T: DualNumber> PartialEq for Entry<'_, T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl<T: DualNumber> Eq for Entry<'_, T> {}
impl<T: DualNumber> PartialOrd for Entry<'_, T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<T: DualNumber> Ord for Entry<'_, T> {
    fn cmp(&self, other: &Self) -> Ordering {
        let (lt, lo, lr, lk, ls) = self.key();
        let (rt, ro, rr, rk, rs) = other.key();
        lt.total_cmp(&rt)
            .then(lo.cmp(&ro))
            .then(lr.cmp(&rr))
            .then(lk.cmp(&rk))
            .then(ls.cmp(&rs))
    }
}

/// Orders the events of one subject and resolves model-sourced doses when the kernel reaches
/// them.
pub(crate) struct EventScheduler<'a, T: DualNumber> {
    model: &'a ExecutableModelPlan,
    context: Option<&'a DoseContext<T>>,
    heap: BinaryHeap<Reverse<Entry<'a, T>>>,
    next_sequence: usize,
    /// Values of non-event-scoped individual sources, evaluated once per subject.
    static_values: BTreeMap<SemanticId, T>,
    /// Event-scoped individual parameters to evaluate alongside each dose (depot dose fractions).
    extra_ids: Vec<SemanticId>,
}

impl<'a, T: DualNumber> EventScheduler<'a, T> {
    /// `events` is the subject's execution stream: fully lowered records for a model without
    /// `dose_values`, or `mantra_data::nominal_events_for_execution` output (unified `Dose`
    /// records retained) for one with them, in which case `context` is required.
    pub fn new(
        model: &'a ExecutableModelPlan,
        events: &'a SubjectEvents,
        context: Option<&'a DoseContext<T>>,
    ) -> Result<Self> {
        if resolves_doses_at_execution(model) && context.is_none() {
            return Err(MantraError::Unsupported(
                "this execution path does not resolve model dose_values (issue #99)".into(),
            ));
        }
        let defer = resolves_doses_at_execution(model);
        let mut heap = BinaryHeap::with_capacity(events.events.len());
        for (sequence, record) in events.events.iter().enumerate() {
            let slot = if defer && matches!(record.event, EventKind::Dose { .. }) {
                Slot::Deferred(record)
            } else {
                Slot::Record(record)
            };
            heap.push(Reverse(Entry {
                time: EventTime::fixed(record.time),
                order: i64::from(record.order.unwrap_or(0)),
                source_row: record.source_row,
                rank: rank_of(&record.event),
                sequence,
                slot,
            }));
        }
        Ok(Self {
            model,
            context,
            heap,
            next_sequence: events.events.len(),
            static_values: BTreeMap::new(),
            extra_ids: Vec::new(),
        })
    }

    /// Asks `resolve` to also evaluate these event-scoped parameters at each nominal dose time and
    /// attach them to the dose's actions.
    pub fn request_extras(&mut self, ids: impl IntoIterator<Item = SemanticId>) {
        self.extra_ids = ids.into_iter().collect();
    }

    pub fn pop(&mut self) -> Option<Step<'a, T>> {
        self.heap.pop().map(|Reverse(entry)| Step {
            time: entry.time,
            slot: entry.slot,
        })
    }

    /// Turns a popped slot into something the kernel can apply: a deferred dose is resolved
    /// against `state` (called only if a source needs it) and becomes an action, or `None` when
    /// it was queued for its shifted time.
    pub fn settle(
        &mut self,
        slot: Slot<'a, T>,
        time: &EventTime<T>,
        state: &mut dyn FnMut() -> BTreeMap<SemanticId, T>,
    ) -> Result<Option<Slot<'a, T>>> {
        match slot {
            Slot::Deferred(dose) => Ok(self.resolve(dose, time, state)?.map(Slot::Action)),
            Slot::Record(record) => {
                self.trace_event_scoped(record, state)?;
                Ok(Some(Slot::Record(record)))
            }
            other => Ok(Some(other)),
        }
    }

    /// Records every event-scoped parameter's value at a non-dose event while a trace is active.
    fn trace_event_scoped(
        &self,
        record: &EventRecord,
        state: &mut dyn FnMut() -> BTreeMap<SemanticId, T>,
    ) -> Result<()> {
        let Some(context) = self.context else {
            return Ok(());
        };
        if self.model.event_scoped_parameters.is_empty() || !tracing() {
            return Ok(());
        }
        if !matches!(
            record.event,
            EventKind::Observation { .. }
                | EventKind::CensoredObservation { .. }
                | EventKind::MissingObservation
                | EventKind::ExcludedObservation { .. }
                | EventKind::Reset { .. }
        ) {
            return Ok(());
        }
        let amounts = state();
        let mut values = BTreeMap::new();
        for id in &self.model.event_scoped_parameters {
            values.insert(
                id.0.clone(),
                context.evaluate(self.model, id, &amounts)?.value(),
            );
        }
        TRACE.with(|trace| {
            if let Some(rows) = trace.borrow_mut().as_mut() {
                rows.push(EventScopedValues {
                    source_row: record.source_row,
                    time: record.time,
                    values,
                });
            }
        });
        Ok(())
    }

    fn push_action(&mut self, time: EventTime<T>, record: &EventRecord, action: Action<T>) {
        let (rank, order) = match action {
            Action::InfusionStop { .. } => (0, 0),
            _ => (1, i64::from(record.order.unwrap_or(0))),
        };
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        self.heap.push(Reverse(Entry {
            time,
            order,
            source_row: record.source_row,
            rank,
            sequence,
            slot: Slot::Action(action),
        }));
    }

    /// Resolves the `Dose` record `record`, reached at nominal time `time`, against the current
    /// compartment amounts. Returns the action to apply now, or `None` when the dose starts
    /// later (positive lag) and has been queued.
    pub fn resolve(
        &mut self,
        record: &'a EventRecord,
        time: &EventTime<T>,
        state: &mut dyn FnMut() -> BTreeMap<SemanticId, T>,
    ) -> Result<Option<Action<T>>> {
        let context = self.context.ok_or_else(|| {
            MantraError::Unsupported("dose resolution requires a dose context".into())
        })?;
        let EventKind::Dose {
            administration,
            amount,
            rate,
            duration,
            lag,
            bioavailability,
            ..
        } = &record.event
        else {
            return Err(MantraError::Validation(
                "resolve was called on a record that is not a dose".into(),
            ));
        };
        let sources = self.model.model.dose_values.clone().unwrap_or_default();
        let dimension = context.dimension;
        let mut current_state: Option<BTreeMap<SemanticId, T>> = None;
        let mut slot = |name: &'static str,
                        source: &Option<DoseValueSource>,
                        recorded: Option<f64>|
         -> Result<Option<T>> {
            let value = match source {
                None | Some(DoseValueSource::Event) => {
                    return Ok(recorded.map(|value| T::constant(value, dimension)))
                }
                Some(DoseValueSource::Literal { value }) => {
                    reject_recorded(name, recorded, record)?;
                    T::constant(*value, dimension)
                }
                Some(DoseValueSource::Individual { id }) => {
                    reject_recorded(name, recorded, record)?;
                    if self.model.event_scoped_parameters.contains(id) {
                        let state = current_state.get_or_insert_with(&mut *state);
                        context.evaluate(self.model, id, state)?
                    } else if let Some(cached) = self.static_values.get(id) {
                        cached.clone()
                    } else {
                        let value = context.evaluate(self.model, id, &BTreeMap::new())?;
                        self.static_values.insert(id.clone(), value.clone());
                        value
                    }
                }
            };
            check_slot(name, &value)?;
            Ok(Some(value))
        };
        let amount = slot("amount", &sources.amount, *amount)?;
        let rate = slot("rate", &sources.rate, *rate)?;
        let duration = slot("duration", &sources.duration, *duration)?;
        let lag = slot("lag", &sources.lag, *lag)?;
        let bioavailability = slot(
            "bioavailability",
            &sources.bioavailability,
            *bioavailability,
        )?;

        let mut extras = BTreeMap::new();
        for id in &self.extra_ids {
            let state = current_state.get_or_insert_with(&mut *state);
            extras.insert(id.clone(), context.evaluate(self.model, id, state)?);
        }

        let shift = match (&sources.lag, lag) {
            (Some(DoseValueSource::Individual { .. }), Some(lag)) => Shift::Dual(lag),
            (_, Some(lag)) => Shift::Fixed(lag.value()),
            (_, None) => Shift::Fixed(0.0),
        };
        let start = time.shifted(&shift, dimension);
        let factor = bioavailability;
        let scaled = |value: T| match &factor {
            Some(f) => value.multiply(f),
            None => value,
        };

        let finite = rate.is_some() || duration.is_some();
        let (first, stop) = if !finite {
            let amount = amount.ok_or_else(|| {
                MantraError::Validation("instantaneous dose requires amount".into())
            })?;
            let amount = scaled(amount);
            let action = match administration {
                DoseAdministration::Iv => Action::Bolus { amount },
                DoseAdministration::Extravascular => Action::Extravascular {
                    amount,
                    extras: extras.clone(),
                },
            };
            (action, None)
        } else {
            let (rate, duration) = match (amount, rate, duration) {
                (_, Some(rate), Some(duration)) => (rate, duration),
                (Some(amount), Some(rate), None) => {
                    let duration = amount.divide(&rate);
                    (rate, duration)
                }
                (Some(amount), None, Some(duration)) => {
                    let rate = amount.divide(&duration);
                    (rate, duration)
                }
                _ => {
                    return Err(MantraError::Validation(
                        "finite dose requires at least two of amount/rate/duration".into(),
                    ))
                }
            };
            if duration.value().partial_cmp(&0.0) != Some(Ordering::Greater) {
                return Err(MantraError::Numerical(
                    "infusion duration must be positive".into(),
                ));
            }
            let rate = scaled(rate);
            let stop_time = start.shifted(&Shift::Dual(duration), dimension);
            (
                Action::InfusionStart {
                    rate: rate.clone(),
                    administration: *administration,
                    extras: extras.clone(),
                },
                Some((
                    stop_time,
                    Action::InfusionStop {
                        rate,
                        administration: *administration,
                        extras,
                    },
                )),
            )
        };
        if let Some((stop_time, stop_action)) = stop {
            self.push_action(stop_time, record, stop_action);
        }
        if start.value == time.value && start.dual.is_none() {
            Ok(Some(first))
        } else {
            self.push_action(start, record, first);
            Ok(None)
        }
    }
}

fn rank_of(event: &EventKind) -> u8 {
    match event {
        EventKind::InfusionStop { .. } => 0,
        _ => 1,
    }
}

fn reject_recorded(name: &str, recorded: Option<f64>, record: &EventRecord) -> Result<()> {
    if recorded.is_some() {
        return Err(MantraError::Validation(format!(
            "dose at source row {} carries a recorded {name}, but the model declares dose_values.{name}; \
a quantity has exactly one source and there is no override precedence",
            record.source_row
        )));
    }
    Ok(())
}

fn check_slot<T: DualNumber>(name: &str, value: &T) -> Result<()> {
    let admissible = match name {
        "lag" | "bioavailability" => value.value().is_finite() && value.value() >= 0.0,
        _ => value.value().is_finite() && value.value() > 0.0,
    };
    if !admissible {
        return Err(MantraError::Numerical(format!(
            "resolved dose {name} {} is outside its admissible range",
            value.value()
        )));
    }
    Ok(())
}

/// Context builders, one per derivative style, mirroring `initial_state`'s: each seeds the
/// fixed and random effects exactly as that style seeds the kernel's own individual parameters,
/// so a resolved dose quantity carries sensitivities in the same coordinate as the state.
/// `None` when the model declares no `dose_values`.
pub(crate) mod styles {
    use super::*;
    use crate::ode;
    use mantra_model::{ForwardValue, GradingPolicy, HigherOrderDual, SecondOrderDual};

    /// A context over already-seeded maps, for kernels whose caller seeds `fixed`/`random`
    /// itself (`generic_ode`-style seeding).
    pub fn seeded<T: DualNumber>(
        model: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
    ) -> Option<DoseContext<T>> {
        if !resolves_doses_at_execution(model) {
            return None;
        }
        let dimension = fixed
            .values()
            .chain(random.values())
            .next()
            .map_or(0, DualNumber::dimension);
        Some(DoseContext::new(fixed.clone(), random.clone(), dimension))
    }

    pub fn value_style(
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Option<DoseContext<ForwardValue>> {
        if !resolves_doses_at_execution(model) {
            return None;
        }
        let fixed = model
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    ForwardValue::constant(parameter.value, 0),
                )
            })
            .collect();
        let random = model
            .eta_ids
            .iter()
            .cloned()
            .zip(eta.iter().map(|value| ForwardValue::constant(*value, 0)))
            .collect();
        Some(DoseContext::new(fixed, random, 0))
    }

    pub fn first_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Option<DoseContext<ForwardValue>> {
        if !resolves_doses_at_execution(model) {
            return None;
        }
        let (fixed, random) = ode::seed_fixed_and_random(model, eta);
        Some(DoseContext::new(
            fixed,
            random,
            model.fixed_parameter_ids.len() + model.eta_ids.len(),
        ))
    }

    pub fn second_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Option<DoseContext<SecondOrderDual>> {
        if !resolves_doses_at_execution(model) {
            return None;
        }
        let (fixed, random) = ode::seed_eta_second_order(model, eta);
        Some(DoseContext::new(fixed, random, model.eta_ids.len()))
    }

    pub fn joint_second_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Option<DoseContext<SecondOrderDual>> {
        if !resolves_doses_at_execution(model) {
            return None;
        }
        let (fixed, random) = ode::seed_joint_second_order(model, eta);
        Some(DoseContext::new(
            fixed,
            random,
            model.fixed_parameter_ids.len() + model.eta_ids.len(),
        ))
    }

    pub fn joint_higher_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
    ) -> Option<DoseContext<HigherOrderDual>> {
        if !resolves_doses_at_execution(model) {
            return None;
        }
        let (mut fixed, mut random) = ode::seed_joint_higher_order_through_directed(
            model,
            eta,
            max_order,
            policy,
            fixed_direction,
        );
        if max_order == 3 {
            for value in fixed.values_mut().chain(random.values_mut()) {
                *value = value.clone().truncate_to_third_order();
            }
        }
        let dimension = model.fixed_parameter_ids.len()
            + model.eta_ids.len()
            + usize::from(fixed_direction.is_some());
        Some(DoseContext::new(fixed, random, dimension))
    }
}

/// Guard for execution paths that cannot resolve model-sourced doses (the checkpointed adjoint,
/// the directional/JVP path, occasion-aware passes): an explicit, path-named error rather than
/// silently lowering the doses with their data values.
pub(crate) fn reject_resolving_doses(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    if resolves_doses_at_execution(model) {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support model dose_values (issue #99): its dose jumps are \
assumed state-independent"
        )));
    }
    Ok(())
}

/// The compartment-name to amount map an event-scoped parameter reads, for a kernel whose state
/// is one derivative-carrying value per declared compartment.
pub(crate) fn amounts_by_name<T: DualNumber>(
    names: &[SemanticId],
    amounts: &[T],
) -> BTreeMap<SemanticId, T> {
    names.iter().cloned().zip(amounts.iter().cloned()).collect()
}

/// Resolves one nominal `Dose` record of a bolus-only kernel that applies it at its own time (no
/// lag, no infusion): returns the bolus amount to add, evaluated against the pre-dose `amounts`.
pub(crate) fn resolve_immediate_bolus<'a, T: DualNumber>(
    scheduler: &mut EventScheduler<'a, T>,
    record: &'a EventRecord,
    amounts: &mut dyn FnMut() -> BTreeMap<SemanticId, T>,
    kernel: &str,
) -> Result<T> {
    let time = EventTime::fixed(record.time);
    match scheduler.resolve(record, &time, amounts)? {
        Some(Action::Bolus { amount }) => Ok(amount),
        Some(Action::Extravascular { .. }) => Err(MantraError::Validation(format!(
            "extravascular dose used with a {kernel} model; declare a depot compartment and dose \
it with bolus/infusion instead"
        ))),
        _ => Err(MantraError::Unsupported(format!(
            "model dose_values on a {kernel} model support instantaneous bolus doses without a \
lag or infusion only (issue #99)"
        ))),
    }
}
