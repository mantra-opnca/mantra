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

pub(crate) use crate::kernel_steps::Elapsed;
use crate::prepared::{self, ExecutionStream, StreamKind};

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
    /// A reset a model event rule generates (issue #332): each compartment it names, by its index
    /// in `CompiledComponent::compartment_names`, and the starting amount it returns to.
    Reset {
        to: Vec<(usize, T)>,
    },
}

/// The refusal of a generated reset by a loop no plan with model event rules reaches.
pub(crate) fn generated_reset_refused(kernel: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "a reset generated by a model event rule is not applied by the {kernel} event loop \
         (issue #332)"
    ))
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
    /// The source row of the record this step came from: for a queued (lagged or infusion-stop)
    /// action, the nominal dose record's row, which is how an occasion loop finds the occasion the
    /// dose belongs to.
    pub source_row: usize,
    pub slot: Slot<'a, T>,
}

impl<T: DualNumber> Step<'_, T> {
    /// As [`EventScheduler::changes_due_by`], of this step.
    pub fn changes_due_by(&self) -> f64 {
        match &self.slot {
            Slot::Record(record) => crate::covariates::changes_due_by(record),
            _ => self.time.value,
        }
    }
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
    /// A plan whose individual-parameter definitions differ from the scheduler's own: the
    /// transform-masked plan of an `iov_lumped` occasion group (issue #110), whose inactive
    /// groups' transformed etas are hard-zeroed. `None` evaluates against the scheduler's plan.
    plan: Option<ExecutableModelPlan>,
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
            plan: None,
        }
    }

    /// Evaluate against `plan` (an owned, transform-masked copy) instead of the scheduler's plan.
    /// A borrowed `Cow` means the masking changed nothing, so nothing is stored.
    pub fn with_plan(mut self, plan: std::borrow::Cow<'_, ExecutableModelPlan>) -> Self {
        if let std::borrow::Cow::Owned(plan) = plan {
            self.plan = Some(plan);
        }
        self
    }

    /// Re-expresses every seeded value at a wider coordinate (`embed` maps one value from the
    /// local coordinate the seeds were built in to the subject's global one). An occasion loop
    /// seeds each group's parameters locally and embeds them, so its dose context must take the
    /// same route to carry sensitivities in the same coordinate as the state it reads.
    pub fn embedded(mut self, dimension: usize, embed: impl Fn(T) -> T) -> Self {
        for value in self.fixed.values_mut().chain(self.random.values_mut()) {
            *value = embed(value.clone());
        }
        self.dimension = dimension;
        self
    }

    /// The same context with every seed converted by `lower` into another derivative type that
    /// holds the same entries (issue #17: the carrier a kernel's pass runs over).
    pub fn lowered<U: DualNumber>(self, lower: impl Fn(T) -> U) -> DoseContext<U> {
        let convert = |map: BTreeMap<SemanticId, T>| -> BTreeMap<SemanticId, U> {
            map.into_iter()
                .map(|(id, value)| (id, lower(value)))
                .collect()
        };
        DoseContext {
            fixed: convert(self.fixed),
            random: convert(self.random),
            dimension: self.dimension,
            plan: self.plan,
        }
    }

    /// Evaluates an individual parameter with `state` in scope, at the dose record's own event
    /// `time` (issue #303: a dose value that reads `time` reads its dose's nominal record time).
    /// Used for both event-scoped parameters (real amounts) and ordinary ones (an empty map is
    /// enough for them).
    ///
    /// `clocks` holds the anchored clocks' slots at the dose record (issue #303), empty where the
    /// plan's dose values read none.
    pub fn evaluate(
        &self,
        model: &ExecutableModelPlan,
        id: &SemanticId,
        state: &BTreeMap<SemanticId, T>,
        time: f64,
        clocks: &BTreeMap<SemanticId, f64>,
    ) -> Result<T> {
        let plan = self.plan.as_ref().unwrap_or(model);
        if plan.reads_time || !clocks.is_empty() {
            let mut fixed = self.fixed.clone();
            fixed.insert(
                mantra_model::time_leaf_synthetic_id(),
                T::constant(time, self.dimension),
            );
            for (slot, value) in clocks {
                fixed.insert(slot.clone(), T::constant(*value, self.dimension));
            }
            plan.evaluate_individual_with_state(id, &fixed, &self.random, state)
        } else {
            plan.evaluate_individual_with_state(id, &self.fixed, &self.random, state)
        }
    }

    /// The refusal of a dose evaluator that has no record's clocks to give (issue #303), nor the
    /// series covariates in force at the dose (issue #237).
    pub(crate) fn refuse_clocks(model: &ExecutableModelPlan, evaluator: &str) -> Result<()> {
        if model.dose_values_read_clocks() {
            return Err(MantraError::Unsupported(format!(
                "a dose value reads a clock other than the literal `time`, which {evaluator} does \
not resolve at the dose record (issue #303)"
            )));
        }
        if model.dose_values_read_series_covariates() {
            return Err(MantraError::Unsupported(format!(
                "a dose value reads a series-backed covariate, which {evaluator} does not resolve \
at the dose's time (issue #237)"
            )));
        }
        Ok(())
    }
}

/// A spatial field (issue #22, PDE slice 1) declares no place a dose lands (a boundary or a
/// region), so a subject with a dose is refused by name rather than dosed into a cell.
pub(crate) fn refuse_doses_into_a_field(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<()> {
    let Some(field) = model.spatial_fields.first() else {
        return Ok(());
    };
    let dose = subject.events.iter().find(|record| {
        matches!(
            record.event,
            mantra_data::EventKind::Dose { .. }
                | mantra_data::EventKind::BolusDose { .. }
                | mantra_data::EventKind::ExtravascularDose { .. }
                | mantra_data::EventKind::InfusionStart { .. }
                | mantra_data::EventKind::InfusionStop { .. }
        )
    });
    match dose {
        Some(record) => Err(mantra_types::MantraError::Unsupported(format!(
            "subject {} has a dose at time {} (source row {}), and spatial field `{}` declares no \
place a dose lands; a dose into a field is not lowered (issue #22, slice 1)",
            subject.subject.0, record.time, record.source_row, field.id.0
        ))),
        None => Ok(()),
    }
}

/// Whether a closed-form kernel runs `model`'s model event rules itself (issue #332): compilation
/// writes every other model with rules as a `generic_ode`, whose loops carry them apart from the
/// scheduler.
pub(crate) fn runs_rules_natively(model: &ExecutableModelPlan) -> bool {
    !model.model_events.is_empty()
        && !matches!(model.kernel, mantra_model::CompiledComponent::GenericOde(_))
}

/// Whether a loop over `model` needs the seeded effects a [`DoseContext`] holds: to resolve a
/// dose, or to resolve the events its rules generate.
fn needs_context(model: &ExecutableModelPlan) -> bool {
    resolves_doses_at_execution(model) || runs_rules_natively(model)
}

/// Whether `model` needs execution-time dose resolution at all.
pub(crate) fn resolves_doses_at_execution(model: &ExecutableModelPlan) -> bool {
    model.resolves_doses_at_execution()
}

// Every kernel builds the stream it executes through one of the three functions below, so the
// construction of a subject's execution stream has one home (issue #17): what a prepared or
// batched stream replaces is these functions, not the kernels' own lowering.

/// The subject's execution stream: nominal records (doses kept whole) when the model resolves
/// doses at execution time, statically lowered boundary actions otherwise.
pub(crate) fn events_for_execution<'a>(
    model: &ExecutableModelPlan,
    subject: &'a SubjectEvents,
) -> Result<ExecutionStream<'a>> {
    refuse_doses_into_a_field(model, subject)?;
    if resolves_doses_at_execution(model) {
        prepared::stream(subject, StreamKind::Nominal, || {
            crate::telemetry::record_event_stream_lowering();
            // Lowering no dose is the nominal stream.
            if mantra_data::is_lowered_where(subject, |_| false) {
                return Ok(None);
            }
            mantra_data::nominal_events_for_execution(subject).map(Some)
        })
    } else {
        lowered_events(subject)
    }
}

/// The subject's statically lowered stream, whatever the model declares: every unified dose
/// becomes its boundary actions. For the paths that reject or never meet execution-resolved
/// doses, and for readers that only need where the stream's boundaries are.
pub(crate) fn lowered_events(subject: &SubjectEvents) -> Result<ExecutionStream<'_>> {
    prepared::stream(subject, StreamKind::Lowered, || {
        crate::telemetry::record_event_stream_lowering();
        if mantra_data::is_lowered_where(subject, |_| true) {
            return Ok(None);
        }
        mantra_data::lower_doses_for_execution(subject).map(Some)
    })
}

/// The stream of a kernel that consumes doses as an absorption history: the unified dose records
/// stay whole, in the subject's own record order, and only declared-value records are dropped
/// (occasion rules consume series events, exactly as in lowered execution). With `lower_iv`, the
/// intravenous doses of a route set (issue #259) are lowered to state actions on the central
/// compartment instead of entering the history, unless the plan resolves doses at execution, in
/// which case the scheduler resolves them against their own route's sources.
pub(crate) fn absorption_history_events<'a>(
    model: &ExecutableModelPlan,
    subject: &'a SubjectEvents,
    lower_iv: bool,
) -> Result<ExecutionStream<'a>> {
    let lower_iv = lower_iv && !resolves_doses_at_execution(model);
    let kind = if lower_iv {
        StreamKind::AbsorptionHistoryIvLowered
    } else {
        StreamKind::AbsorptionHistory
    };
    prepared::stream(subject, kind, || {
        crate::telemetry::record_event_stream_lowering();
        let kept = |record: &&EventRecord| {
            !matches!(
                record.event,
                EventKind::SeriesEvent { .. } | EventKind::CovariateValue { .. }
            )
        };
        let iv = |administration| administration == mantra_data::DoseAdministration::Iv;
        // With nothing dropped the history is the subject's records in their own order, and with
        // no intravenous dose to lower beside that, already in execution order, so is the other.
        let as_it_stands = if lower_iv {
            mantra_data::is_lowered_where(subject, iv)
        } else {
            subject.events.iter().all(|record| kept(&record))
        };
        if as_it_stands {
            return Ok(None);
        }
        let nominal = SubjectEvents {
            subject: subject.subject.clone(),
            events: subject.events.iter().filter(kept).cloned().collect(),
        };
        if lower_iv {
            mantra_data::lower_doses_where(&nominal, iv).map(Some)
        } else {
            Ok(Some(nominal))
        }
    })
}

struct Entry<'a, T: DualNumber> {
    time: EventTime<T>,
    order: i64,
    source_row: usize,
    rank: u8,
    sequence: usize,
    slot: Slot<'a, T>,
}

/// What orders two entries: time, the record's declared order, its source row, stops before
/// everything else at a tie, and the sequence in which the entries were made (unique, so the
/// order is total).
#[derive(Debug, Clone, Copy, PartialEq)]
struct EntryKey(f64, i64, usize, u8, usize);

impl EntryKey {
    fn of<T: DualNumber>(entry: &Entry<'_, T>) -> Self {
        Self(
            entry.time.value,
            entry.order,
            entry.source_row,
            entry.rank,
            entry.sequence,
        )
    }

    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .total_cmp(&other.0)
            .then(self.1.cmp(&other.1))
            .then(self.2.cmp(&other.2))
            .then(self.3.cmp(&other.3))
            .then(self.4.cmp(&other.4))
    }
}

impl PartialOrd for EntryKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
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
        EntryKey::of(self).cmp(&EntryKey::of(other))
    }
}

/// The ordering key of record `index` of a stream: [`EntryKey::of`] the entry it becomes.
fn record_key(events: &SubjectEvents, index: usize) -> EntryKey {
    let record = &events.events[index];
    EntryKey(
        // A decision-seeded dose time carries a gradient at the recorded value.
        record.time,
        i64::from(record.order.unwrap_or(0)),
        record.source_row,
        rank_of(&record.event),
        index,
    )
}

/// The indices of a stream's records in the order a scheduler steps through them.
pub(crate) fn record_step_order(events: &SubjectEvents) -> Vec<u32> {
    let mut order: Vec<u32> = (0..events.events.len() as u32).collect();
    order.sort_by(|left, right| {
        record_key(events, *left as usize).cmp(&record_key(events, *right as usize))
    });
    order
}

/// The scheduler as it was before issue #17, with every record pushed through the heap. Tests
/// switch it in to hold the sorted list to the heap's order.
#[cfg(test)]
pub(crate) mod reference_schedule {
    use std::cell::Cell;

    thread_local! {
        static IN_FORCE: Cell<bool> = const { Cell::new(false) };
    }

    pub(crate) fn in_force() -> bool {
        IN_FORCE.with(Cell::get)
    }

    /// Runs `body` with every scheduler built on this thread taking the reference's path.
    pub(crate) fn with<R>(body: impl FnOnce() -> R) -> R {
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                IN_FORCE.with(|flag| flag.set(false));
            }
        }
        IN_FORCE.with(|flag| flag.set(true));
        let _restore = Restore;
        body()
    }
}

/// The source row of a step a model event rule generated: it has no record (issue #332).
pub(crate) const GENERATED_SOURCE_ROW: usize = usize::MAX;

/// The events the rules of a closed-form `model` generate for the canonical records `source`, and
/// the fixed slots they were resolved at. `context_at` as
/// [`EventScheduler::queue_generated_events`] takes it.
pub(crate) fn generated_schedule<'c, T: DualNumber + 'c>(
    model: &ExecutableModelPlan,
    source: &SubjectEvents,
    context_at: &dyn Fn(crate::model_events::ChainRoot) -> &'c DoseContext<T>,
) -> Result<(
    crate::model_events::GeneratedSchedule<T>,
    BTreeMap<SemanticId, T>,
)> {
    // The fixed slots are the subject's: no context differs in them.
    let context = context_at(crate::model_events::ChainRoot::Start);
    let mut fixed = context.fixed.clone();
    // A rule reads a series covariate at its value where the state starts, as the generic_ode
    // loops give it.
    let series = DoseSeries {
        breakpoints: crate::covariates::merged_series_breakpoints(model, source)?,
        scoped: Default::default(),
    };
    for (id, value) in series.values_at(source.state_start()) {
        fixed.insert(id, T::constant(value, context.dimension));
    }
    let schedule = crate::model_events::resolve_schedule_by_root(
        model,
        source,
        &fixed,
        &|root| context_at(root).plan.as_ref().unwrap_or(model),
        &|root| context_at(root).random.clone(),
        // Read by the decision solves alone, which no such rule needs.
        mantra_model::GenericOdeSolverPolicy::default(),
    )?;
    Ok((schedule, fixed))
}

/// The model event register slots in force at each supplied dose record, by source row (issue
/// #326).
pub(crate) type RegisterRows = std::rc::Rc<BTreeMap<usize, Vec<(SemanticId, f64)>>>;

/// Orders the events of one subject and resolves model-sourced doses when the kernel reaches
/// them.
///
/// The subject's records all have data times, so their order is known before the loop starts: it
/// is a sorted list of indices with a cursor (issue #17). Only what a loop queues while it runs
/// (a dose shifted by a lag, the stop of a resolved infusion) goes through a heap. A step is the
/// smaller of the next record and the heap's top under the one ordering [`Entry`] defines, which
/// is the sequence a heap holding every record popped, without moving every record's entry (as
/// wide as the pass's carrier) through that heap on every pass.
pub(crate) struct EventScheduler<'a, T: DualNumber> {
    model: &'a ExecutableModelPlan,
    context: Option<&'a DoseContext<T>>,
    events: &'a SubjectEvents,
    /// The subject's canonical records, which a clock is resolved against (issue #303).
    source: &'a SubjectEvents,
    /// Whether a `Dose` record is resolved when the loop reaches it.
    defer: bool,
    /// Indices into `events` in step order (the stream's own, formed once for the stream), and
    /// how many of them have been taken.
    record_order: &'a [u32],
    taken: usize,
    /// Actions queued while the loop runs.
    heap: BinaryHeap<Reverse<Entry<'a, T>>>,
    next_sequence: usize,
    /// Values of non-event-scoped individual sources, evaluated once per subject and occasion
    /// group (a group's own kappa and masked etas can change them).
    static_values: BTreeMap<(usize, SemanticId), T>,
    /// Event-scoped individual parameters to evaluate alongside each dose (depot dose fractions).
    extra_ids: Vec<SemanticId>,
    /// The subject's clocks, resolved at the first dose whose value reads one (issue #303).
    dose_clocks: Option<crate::clocks::SubjectClocks>,
    /// The model event registers in force at each dose record, by source row (issue #326).
    registers: Option<RegisterRows>,
    /// The subject's series-covariate breakpoints and the individual parameters that read them,
    /// resolved at the first dose (issue #237); `Some(None)` where no dose value reads one.
    dose_series: Option<Option<Box<DoseSeries>>>,
}

/// What a dose value reading a series-backed covariate needs (issue #237): the subject's
/// breakpoint queue, from which the values in force at a dose's time are read, and the individual
/// parameters that move with them (never cached).
struct DoseSeries {
    breakpoints: Vec<crate::covariates::SeriesCovariateBreakpoint>,
    scoped: std::collections::BTreeSet<SemanticId>,
}

impl DoseSeries {
    /// The value of every series covariate entered at or before `time`, the same rule the
    /// kernels apply before an event at `time` (`covariates::apply_due_series_breakpoints`), so a
    /// dose reads the value its structural parameters read at the same instant.
    fn values_at(&self, time: f64) -> BTreeMap<SemanticId, f64> {
        let mut values = BTreeMap::new();
        for breakpoint in self
            .breakpoints
            .iter()
            .take_while(|breakpoint| breakpoint.time <= time)
        {
            if !breakpoint.stop_only {
                values.insert(breakpoint.id.clone(), breakpoint.value);
            }
        }
        values
    }
}

impl<'a, T: DualNumber> EventScheduler<'a, T> {
    /// `events` is the subject's execution stream: fully lowered records for a model without
    /// `dose_values`, or `mantra_data::nominal_events_for_execution` output (unified `Dose`
    /// records retained) for one with them, in which case `context` is required.
    pub fn new(
        model: &'a ExecutableModelPlan,
        events: &'a ExecutionStream<'_>,
        context: Option<&'a DoseContext<T>>,
    ) -> Result<Self> {
        if resolves_doses_at_execution(model) && context.is_none() {
            return Err(MantraError::Unsupported(
                "this execution path does not resolve model dose_values (issue #99)".into(),
            ));
        }
        let mut scheduler = Self::build(model, events, context);
        if runs_rules_natively(model) {
            let context = context.ok_or_else(|| {
                MantraError::Unsupported(
                    "this execution path does not carry the events a model's rules generate \
                     (issue #332)"
                        .into(),
                )
            })?;
            scheduler.queue_generated_events(&|_| context)?;
        }
        Ok(scheduler)
    }

    /// Queues what the model's rules generate for the subject (issue #332). Their schedule is a
    /// function of the parameters and the records alone (compilation lowers every rule that reads
    /// the trajectory), so it is whole before the loop starts; it refuses a tie with a supplied
    /// record, so the only ties here are between generated events, which keep its total order.
    ///
    /// `context_at` gives the seeded effects in force where a chain is rooted, and, for the
    /// baseline a reset returns to, at the instant of the reset: one context for a subject with
    /// one set of parameters, its occasion group's for an `iov_lumped` one.
    pub(crate) fn queue_generated_events<'c>(
        &mut self,
        context_at: &dyn Fn(crate::model_events::ChainRoot) -> &'c DoseContext<T>,
    ) -> Result<()>
    where
        T: 'c,
    {
        if self.model.decision_seeds.is_some() {
            return Err(MantraError::Unsupported(
                "decision sensitivities do not carry the events a model's rules generate \
                 (issue #332)"
                    .into(),
            ));
        }
        let (schedule, fixed) = generated_schedule(self.model, self.source, context_at)?;
        let clocks = crate::clocks::SubjectClocks::for_initial_state(self.model, self.source)?;
        for event in schedule.events {
            use crate::model_events::{GeneratedEffect, GeneratedStatus};
            match event.status {
                GeneratedStatus::Applied => {}
                GeneratedStatus::BeyondHorizon | GeneratedStatus::Cancelled => continue,
            }
            if event.lazy.is_some() {
                return Err(MantraError::Unsupported(
                    "a closed-form kernel does not locate a threshold crossing (issue #332)".into(),
                ));
            }
            let action =
                match event.effect {
                    GeneratedEffect::Dose {
                        administration,
                        amount,
                        index: _,
                        bioavailability: _,
                    } => match administration {
                        DoseAdministration::Iv => Action::Bolus { amount },
                        DoseAdministration::Extravascular => Action::Extravascular {
                            amount,
                            extras: BTreeMap::new(),
                        },
                    },
                    GeneratedEffect::Reset { indices } => {
                        // As a supplied reset, it returns to the baseline of the effects in
                        // force where it acts, whichever effects timed it.
                        let context =
                            context_at(crate::model_events::ChainRoot::Time(event.time.value()));
                        let plan = context.plan.as_ref().unwrap_or(self.model);
                        let declared = plan.initial_state_forward(
                            &fixed,
                            &context.random,
                            context.dimension,
                            clocks.instant(event.time.value()),
                        )?;
                        Action::Reset {
                            to: indices
                                .into_iter()
                                .map(|index| {
                                    (
                                        index,
                                        crate::initial_state::amount_or_zero(
                                            &declared,
                                            index,
                                            context.dimension,
                                        ),
                                    )
                                })
                                .collect(),
                        }
                    }
                    // Neither changes the state: a closed form needs no stop where its coefficients
                    // do not change, and a register is read through `register_rows`.
                    GeneratedEffect::Breakpoint | GeneratedEffect::Set { .. } => continue,
                    GeneratedEffect::StateDose { .. } => return Err(MantraError::Unsupported(
                        "a closed-form kernel does not give a generated dose that reads the state \
                         (issue #332)"
                            .into(),
                    )),
                };
            let time = if event.time.has_derivatives() {
                EventTime::from_dual(event.time)
            } else {
                EventTime::fixed(event.time.value())
            };
            let sequence = self.next_sequence;
            self.next_sequence += 1;
            self.heap.push(Reverse(Entry {
                time,
                // After every record at its time but the probe that reads the side after it.
                order: i64::from(i32::MAX) - 1,
                source_row: GENERATED_SOURCE_ROW,
                rank: 1,
                sequence,
                slot: Slot::Action(action),
            }));
        }
        self.set_registers(std::rc::Rc::new(schedule.register_rows));
        Ok(())
    }

    /// A scheduler for a loop that supplies the dose context per call ([`Self::settle_in`])
    /// because the parameters change with the occasion and period (occasion-aware and
    /// `iov_lumped` loops). Its queued instants carry their derivatives as a plain loop's do
    /// (issue #197).
    pub fn for_groups(model: &'a ExecutableModelPlan, events: &'a ExecutionStream<'_>) -> Self {
        Self::build(model, events, None)
    }

    fn build(
        model: &'a ExecutableModelPlan,
        events: &'a ExecutionStream<'_>,
        context: Option<&'a DoseContext<T>>,
    ) -> Self {
        let mut scheduler = Self {
            model,
            context,
            events,
            source: events.source(),
            defer: resolves_doses_at_execution(model),
            record_order: &[],
            taken: 0,
            heap: BinaryHeap::new(),
            next_sequence: events.events.len(),
            static_values: BTreeMap::new(),
            registers: None,
            extra_ids: Vec::new(),
            dose_clocks: None,
            dose_series: None,
        };
        #[cfg(test)]
        if reference_schedule::in_force() {
            // As before issue #17: every record through the heap.
            scheduler.heap.reserve(events.events.len());
            for index in 0..events.events.len() {
                let entry = scheduler.record_entry(index);
                scheduler.heap.push(Reverse(entry));
            }
            return scheduler;
        }
        scheduler.record_order = events.order();
        scheduler
    }

    /// The entry of record `index`.
    fn record_entry(&self, index: usize) -> Entry<'a, T> {
        let record = &self.events.events[index];
        let slot = if self.defer && matches!(record.event, EventKind::Dose { .. }) {
            Slot::Deferred(record)
        } else {
            Slot::Record(record)
        };
        let time = match (&slot, self.model.decision_seeds.as_ref()) {
            (Slot::Deferred(_), Some(layout)) => decision_time(layout, record),
            _ => EventTime::fixed(record.time),
        };
        Entry {
            time,
            order: i64::from(record.order.unwrap_or(0)),
            source_row: record.source_row,
            rank: rank_of(&record.event),
            sequence: index,
            slot,
        }
    }

    /// The next record's index, when it comes before everything queued.
    fn next_is_record(&self) -> Option<usize> {
        let index = *self.record_order.get(self.taken)? as usize;
        match self.heap.peek() {
            Some(Reverse(queued)) if EntryKey::of(queued) < record_key(self.events, index) => None,
            _ => Some(index),
        }
    }

    /// Asks `resolve` to also evaluate these event-scoped parameters at each nominal dose time and
    /// attach them to the dose's actions.
    pub fn request_extras(&mut self, ids: impl IntoIterator<Item = SemanticId>) {
        self.extra_ids = ids.into_iter().collect();
    }

    /// Ends what earlier doses left queued where record `index` is a steady-state reset that
    /// replaces the state (issue #495, decision 8): an infusion under way stops there, just before
    /// the reset, and a dose still on its way never arrives. What the event states itself was
    /// ended when the stream was formed (`mantra_data::cancelling_reset`); this is the dose whose
    /// lag, rate or duration is the model's.
    fn end_what_is_queued_at(&mut self, index: usize) {
        use mantra_types::steady_state::SteadyStateMode;
        let events = self.events;
        let record = &events.events[index];
        if !crate::steady_state::regimen_of(record)
            .is_some_and(|regimen| regimen.mode == SteadyStateMode::Replace)
        {
            return;
        }
        let queued = std::mem::take(&mut self.heap).into_vec();
        let is_stop =
            |entry: &Entry<'_, T>| matches!(entry.slot, Slot::Action(Action::InfusionStop { .. }));
        // `resolve_in` queues a dose's stop, then its start where that is later than the record.
        let to_start: std::collections::BTreeSet<usize> = queued
            .iter()
            .filter(|Reverse(entry)| !is_stop(entry))
            .map(|Reverse(entry)| entry.sequence)
            .collect();
        for Reverse(entry) in queued {
            if is_stop(&entry) && !to_start.contains(&(entry.sequence + 1)) {
                self.heap.push(Reverse(Entry {
                    time: EventTime::fixed(record.time),
                    order: i64::MIN,
                    ..entry
                }));
            }
        }
    }

    pub fn pop(&mut self) -> Option<Step<'a, T>> {
        if !self.heap.is_empty() {
            if let Some(index) = self.next_is_record() {
                self.end_what_is_queued_at(index);
            }
        }
        let entry = match self.next_is_record() {
            Some(index) => {
                self.taken += 1;
                self.record_entry(index)
            }
            None => self.heap.pop()?.0,
        };
        Some(Step {
            time: entry.time,
            source_row: entry.source_row,
            slot: entry.slot,
        })
    }

    /// The source row of the step [`Self::pop`] would return next.
    pub fn peek_source_row(&self) -> Option<usize> {
        match self.next_is_record() {
            Some(index) => Some(self.events.events[index].source_row),
            None => self.heap.peek().map(|Reverse(entry)| entry.source_row),
        }
    }

    /// The data time of the step [`Self::pop`] would return next, without consuming it (issue #60,
    /// Stage 2): lets a closed-form kernel's event loop compare a pending series-covariate
    /// breakpoint against the next scheduled record's time and decide which to advance to first,
    /// without popping and having to push a record back.
    pub fn peek_time(&self) -> Option<f64> {
        match self.next_is_record() {
            Some(index) => Some(self.events.events[index].time),
            None => self.heap.peek().map(|Reverse(entry)| entry.time.value),
        }
    }

    /// The latest instant a covariate may change at and act before the step [`Self::pop`] would
    /// return next ([`crate::covariates::changes_due_by`]).
    pub fn changes_due_by(&self) -> Option<f64> {
        match self.next_is_record() {
            Some(index) => Some(crate::covariates::changes_due_by(
                &self.events.events[index],
            )),
            None => self.peek_time(),
        }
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
        let context = self.context;
        self.settle_in(0, context, slot, time, state)
    }

    /// [`Self::settle`] with the dose context of occasion group `group` supplied by the caller.
    pub fn settle_in(
        &mut self,
        group: usize,
        context: Option<&DoseContext<T>>,
        slot: Slot<'a, T>,
        time: &EventTime<T>,
        state: &mut dyn FnMut() -> BTreeMap<SemanticId, T>,
    ) -> Result<Option<Slot<'a, T>>> {
        match slot {
            Slot::Deferred(dose) => Ok(self
                .resolve_in(group, context, dose, time, state)?
                .map(Slot::Action)),
            Slot::Record(record) => {
                self.trace_event_scoped(context, record, state)?;
                Ok(Some(Slot::Record(record)))
            }
            other => Ok(Some(other)),
        }
    }

    /// Records every event-scoped parameter's value at a non-dose event while a trace is active.
    fn trace_event_scoped(
        &mut self,
        context: Option<&DoseContext<T>>,
        record: &EventRecord,
        state: &mut dyn FnMut() -> BTreeMap<SemanticId, T>,
    ) -> Result<()> {
        let Some(context) = context else {
            return Ok(());
        };
        if self.model.event_scoped_parameters.is_empty() || !tracing() {
            return Ok(());
        }
        if !matches!(
            record.event,
            EventKind::Observation { .. }
                | EventKind::CensoredObservation { .. }
                | EventKind::AggregateObservation { .. }
                | EventKind::MissingObservation
                | EventKind::ExcludedObservation { .. }
                | EventKind::Reset { .. }
        ) {
            return Ok(());
        }
        let amounts = state();
        let clocks = self.dose_record_clocks(record)?;
        let mut values = BTreeMap::new();
        for id in &self.model.event_scoped_parameters {
            values.insert(
                id.0.clone(),
                context
                    .evaluate(self.model, id, &amounts, record.time, &clocks)?
                    .value(),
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

    /// The anchored clocks' slots at `record` (issue #303), against the subject's own records:
    /// empty unless a dose value reads a clock other than the literal `time`.
    fn dose_record_clocks(&mut self, record: &EventRecord) -> Result<BTreeMap<SemanticId, f64>> {
        let mut slots = self.register_slots(record);
        if let Some(series) = self.dose_series()? {
            slots.extend(series.values_at(record.time));
        }
        if !self.model.dose_values_read_clocks() {
            return Ok(slots);
        }
        if self.dose_clocks.is_none() {
            self.dose_clocks = Some(crate::clocks::SubjectClocks::resolve(
                self.model,
                self.source,
            )?);
        }
        slots.extend(self.dose_clocks.as_ref().expect("resolved above").at(
            self.source,
            record.time,
            Some(record.source_row),
        ));
        Ok(slots)
    }

    /// The subject's series covariates, where a dose value reads one (issue #237).
    fn dose_series(&mut self) -> Result<Option<&DoseSeries>> {
        if self.dose_series.is_none() {
            let scoped = self.model.series_scoped_individual_parameters();
            let reads = !scoped.is_empty()
                && self
                    .model
                    .model
                    .dose_value_blocks()
                    .iter()
                    .any(|(_, values)| {
                        values.declared().into_iter().any(|(_, source)| {
                        matches!(source, DoseValueSource::Individual { id } if scoped.contains(id))
                    })
                    });
            self.dose_series = Some(if reads {
                Some(Box::new(DoseSeries {
                    breakpoints: crate::covariates::merged_series_breakpoints(
                        self.model,
                        self.source,
                    )?,
                    scoped,
                }))
            } else {
                None
            });
        }
        Ok(self.dose_series.as_ref().and_then(Option::as_deref))
    }

    /// The model event registers a dose's value reads where the solve's generated schedule put
    /// them in force at `record` (issue #326).
    pub(crate) fn set_registers(&mut self, registers: RegisterRows) {
        if !registers.is_empty() {
            self.registers = Some(registers);
        }
    }

    fn register_slots(&self, record: &EventRecord) -> BTreeMap<SemanticId, f64> {
        self.registers
            .as_ref()
            .and_then(|rows| rows.get(&record.source_row))
            .map(|slots| slots.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Resolves the `Dose` record `record`, reached at nominal time `time`, against the current
    /// compartment amounts and the dose context of occasion group `group` (`0` and the
    /// scheduler's own context for a loop with one set of parameters). Returns the action to
    /// apply now, or `None` when the dose starts later (positive lag) and has been queued. A dose
    /// belongs to the group of its *nominal* record, so the caller passes that group's context
    /// however late the dose is applied.
    pub fn resolve_in(
        &mut self,
        group: usize,
        context: Option<&DoseContext<T>>,
        record: &'a EventRecord,
        time: &EventTime<T>,
        state: &mut dyn FnMut() -> BTreeMap<SemanticId, T>,
    ) -> Result<Option<Action<T>>> {
        let context = context.ok_or_else(|| {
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
        let sources = self.model.model.dose_sources_for(match administration {
            DoseAdministration::Iv => mantra_model::DoseRoute::Iv,
            DoseAdministration::Extravascular => mantra_model::DoseRoute::Extravascular,
        });
        let dimension = context.dimension;
        let clocks = self.dose_record_clocks(record)?;
        let mut current_state: Option<BTreeMap<SemanticId, T>> = None;
        let mut slot = |name: &'static str,
                        source: &Option<DoseValueSource>,
                        recorded: Option<f64>|
         -> Result<Option<T>> {
            let value = match source {
                None | Some(DoseValueSource::Event) => {
                    return event_supplied(self.model, record, name, recorded, dimension)
                }
                Some(DoseValueSource::Literal { value }) => {
                    reject_recorded(name, recorded, record)?;
                    T::constant(*value, dimension)
                }
                Some(DoseValueSource::Individual { id }) => {
                    reject_recorded(name, recorded, record)?;
                    if self.model.event_scoped_parameters.contains(id) {
                        let state = current_state.get_or_insert_with(&mut *state);
                        context.evaluate(self.model, id, state, record.time, &clocks)?
                    } else if self.model.time_scoped_parameters.contains(id)
                        || self.model.model_events.register_readers.contains(id)
                        || self
                            .dose_series
                            .as_ref()
                            .and_then(Option::as_deref)
                            .is_some_and(|series| series.scoped.contains(id))
                    {
                        // Its value moves with the dose's time (issue #303), the registers in
                        // force (issue #326) or a series covariate (issue #237): never cached.
                        context.evaluate(self.model, id, &BTreeMap::new(), record.time, &clocks)?
                    } else if let Some(cached) = self.static_values.get(&(group, id.clone())) {
                        cached.clone()
                    } else {
                        let value = context.evaluate(
                            self.model,
                            id,
                            &BTreeMap::new(),
                            record.time,
                            &clocks,
                        )?;
                        self.static_values
                            .insert((group, id.clone()), value.clone());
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
            extras.insert(
                id.clone(),
                context.evaluate(self.model, id, state, record.time, &clocks)?,
            );
        }

        let lag_seeded = self.model.decision_seeds.as_ref().is_some_and(|layout| {
            layout
                .fields
                .contains_key(&(record.source_row, mantra_model::DoseSeedField::Lag))
        });
        let shift = match (&sources.lag, lag) {
            (Some(DoseValueSource::Individual { .. }), Some(lag)) => Shift::Dual(lag),
            (_, Some(lag)) if lag_seeded => Shift::Dual(lag),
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

/// The nominal time of a dose record, carrying its decision gradient when a decision moves it
/// (issue #66 stage 3).
fn decision_time<T: DualNumber>(
    layout: &mantra_model::DecisionSeedLayout,
    record: &EventRecord,
) -> EventTime<T> {
    match layout
        .fields
        .get(&(record.source_row, mantra_model::DoseSeedField::Time))
        .and_then(|gradient| T::with_gradient(record.time, gradient))
    {
        Some(dual) => EventTime::from_dual(dual),
        None => EventTime::fixed(record.time),
    }
}

/// An event-supplied dose quantity (issue #66 stage 3): the recorded value, carrying the decision
/// gradient when a decision seeds this `(source row, field)`. A seeded field the record does not
/// carry is an error, never a silently invented value.
pub(crate) fn event_supplied<T: DualNumber>(
    model: &ExecutableModelPlan,
    record: &EventRecord,
    name: &str,
    recorded: Option<f64>,
    dimension: usize,
) -> Result<Option<T>> {
    let field = match name {
        "amount" => mantra_model::DoseSeedField::Amount,
        "rate" => mantra_model::DoseSeedField::Rate,
        "duration" => mantra_model::DoseSeedField::Duration,
        "lag" => mantra_model::DoseSeedField::Lag,
        _ => return Ok(recorded.map(|value| T::constant(value, dimension))),
    };
    let seeded = model
        .decision_seeds
        .as_ref()
        .and_then(|layout| layout.fields.get(&(record.source_row, field)));
    match (recorded, seeded) {
        (Some(value), Some(gradient)) => {
            T::with_gradient(value, gradient).map(Some).ok_or_else(|| {
                MantraError::Unsupported(
                    "decision sensitivities require a first-order dual carrier".into(),
                )
            })
        }
        (None, Some(_)) => Err(MantraError::Validation(format!(
            "a decision seeds dose {name} at source row {}, which records none",
            record.source_row
        ))),
        (recorded, None) => Ok(recorded.map(|value| T::constant(value, dimension))),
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

pub(crate) fn check_slot<T: DualNumber>(name: &str, value: &T) -> Result<()> {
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
/// `None` when the model declares no `dose_values` and its kernel runs no model event rules.
pub(crate) mod styles {
    use super::*;
    use crate::ode;
    use mantra_model::{
        ForwardValue, GradingPolicy, HigherOrderDual, JointJetSeeding, SecondOrderDual,
    };

    /// A context over already-seeded maps, for kernels whose caller seeds `fixed`/`random`
    /// itself (`generic_ode`-style seeding).
    pub fn seeded<T: DualNumber>(
        model: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
    ) -> Option<DoseContext<T>> {
        if !needs_context(model) {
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
        if !needs_context(model) {
            return None;
        }
        let dimension = model
            .decision_seeds
            .as_ref()
            .map_or(0, |layout| layout.dimension);
        let mut fixed = model
            .model
            .parameters
            .iter()
            .map(|parameter| {
                (
                    parameter.id.clone(),
                    ForwardValue::constant(parameter.value, dimension),
                )
            })
            .collect();
        // The subject's constant covariates, as every other style's seeds carry them.
        model.extend_fixed_with_covariates(&mut fixed);
        let random = model
            .eta_ids
            .iter()
            .cloned()
            .zip(
                eta.iter()
                    .map(|value| ForwardValue::constant(*value, dimension)),
            )
            .collect();
        Some(DoseContext::new(fixed, random, dimension))
    }

    pub fn first_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Option<DoseContext<ForwardValue>> {
        if !needs_context(model) {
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
        if !needs_context(model) {
            return None;
        }
        let (fixed, random) = ode::seed_eta_second_order(model, eta);
        Some(DoseContext::new(fixed, random, model.eta_ids.len()))
    }

    pub fn joint_second_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
    ) -> Option<DoseContext<SecondOrderDual>> {
        if !needs_context(model) {
            return None;
        }
        let (fixed, random) = ode::seed_joint_second_order(model, eta);
        Some(DoseContext::new(
            fixed,
            random,
            model.fixed_parameter_ids.len() + model.eta_ids.len(),
        ))
    }

    /// Second-order style over the fixed effects at `moved` alone (issue #480).
    pub fn moved_second_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
        moved: &[usize],
    ) -> Option<DoseContext<SecondOrderDual>> {
        if !needs_context(model) {
            return None;
        }
        let (fixed, random) = model.seed_moved_second_order(eta, moved);
        Some(DoseContext::new(fixed, random, moved.len()))
    }

    /// Group-aware sibling of `joint_second_order` (issue #81 axis 1 phase 4b-ii-A), joint
    /// `[fixed_log; eta; group]` coordinate.
    pub fn joint_second_order_with_group(
        model: &ExecutableModelPlan,
        eta: &[f64],
        group: &[f64],
    ) -> Option<DoseContext<SecondOrderDual>> {
        if !needs_context(model) {
            return None;
        }
        let (fixed, random) = ode::seed_joint_second_order_with_group(model, eta, group);
        Some(DoseContext::new(
            fixed,
            random,
            model.fixed_parameter_ids.len() + model.eta_ids.len() + group.len(),
        ))
    }

    pub fn joint_higher_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
        max_order: u8,
        policy: GradingPolicy,
        fixed_direction: Option<&[f64]>,
    ) -> Option<DoseContext<HigherOrderDual>> {
        if !needs_context(model) {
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

    fn dimension_of<T: DualNumber>(
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
    ) -> usize {
        fixed
            .values()
            .chain(random.values())
            .next()
            .map_or(0, DualNumber::dimension)
    }

    // Occasion-aware contexts (issue #99). Each is seeded by the same `ExecutableModelPlan`
    // seed builder as that loop's baseline (`initial_state_*_with_kappa_*`), in the loop's *local*
    // coordinate, and then `embed`-ded into the subject's global one exactly like the loop's own
    // individual parameters, so a resolved dose quantity carries its sensitivities to the group's
    // own kappa slots and to earlier groups' carried state alike. `None` when the model declares
    // no `dose_values`.

    /// Group-aware sibling of `value_style` (issue #81 axis 1, phase 4b-i), for a model that both
    /// declares a group-level block and needs execution-time dose resolution.
    pub fn group_value(
        model: &ExecutableModelPlan,
        eta: &[f64],
        group: &[f64],
    ) -> Result<Option<DoseContext<ForwardValue>>> {
        if !needs_context(model) {
            return Ok(None);
        }
        let (fixed, random) = model.seeds_with_group_value(eta, group)?;
        Ok(Some(DoseContext::new(fixed, random, 0)))
    }

    pub fn occasion_higher_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
        kappa: &[f64],
        seeding: &JointJetSeeding<'_>,
        latent_direction: Option<&[f64]>,
        width: usize,
        embed: impl Fn(HigherOrderDual) -> HigherOrderDual,
    ) -> Result<Option<DoseContext<HigherOrderDual>>> {
        if !needs_context(model) {
            return Ok(None);
        }
        let (fixed, random) =
            model.joint_higher_order_seeds_with_kappa(eta, kappa, seeding, latent_direction)?;
        let local = dimension_of(&fixed, &random);
        Ok(Some(
            DoseContext::new(fixed, random, local).embedded(width, embed),
        ))
    }

    // `iov_lumped` contexts: an inactive occasion group's etas are hard-zero constants and the
    // individual-parameter definitions are the transform-masked ones (issues #110, #183).

    pub fn masked_value(
        model: &ExecutableModelPlan,
        eta: &[f64],
        masked: &[usize],
    ) -> Result<Option<DoseContext<ForwardValue>>> {
        if !needs_context(model) {
            return Ok(None);
        }
        let (fixed, random) = model.seeds_masked_value(eta, masked)?;
        Ok(Some(DoseContext::new(fixed, random, 0).with_plan(
            model.with_transform_masked_definitions(masked),
        )))
    }

    pub fn masked_second_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
        masked: &[usize],
        joint: bool,
    ) -> Result<Option<DoseContext<SecondOrderDual>>> {
        if !needs_context(model) {
            return Ok(None);
        }
        let (fixed, random) = if joint {
            model.joint_seeds_masked_second_order(eta, masked)?
        } else {
            model.seeds_masked_second_order(eta, masked)?
        };
        let dimension = dimension_of(&fixed, &random);
        Ok(Some(DoseContext::new(fixed, random, dimension).with_plan(
            model.with_transform_masked_definitions(masked),
        )))
    }

    /// The joint `[fixed_log; eta]` first-order context (`ForwardValue`) of an `iov_lumped` group.
    pub fn masked_first_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
        masked: &[usize],
    ) -> Result<Option<DoseContext<ForwardValue>>> {
        if !needs_context(model) {
            return Ok(None);
        }
        let (fixed, random) = model.joint_seeds_masked_first_order(eta, masked)?;
        let dimension = dimension_of(&fixed, &random);
        Ok(Some(DoseContext::new(fixed, random, dimension).with_plan(
            model.with_transform_masked_definitions(masked),
        )))
    }

    pub fn masked_higher_order(
        model: &ExecutableModelPlan,
        eta: &[f64],
        masked: &[usize],
        seeding: &JointJetSeeding<'_>,
    ) -> Result<Option<DoseContext<HigherOrderDual>>> {
        if !needs_context(model) {
            return Ok(None);
        }
        let (mut fixed, mut random) =
            model.joint_higher_order_seeds_masked(eta, seeding, masked)?;
        if seeding.max_order == 3 {
            for value in fixed.values_mut().chain(random.values_mut()) {
                *value = value.clone().truncate_to_third_order();
            }
        }
        let dimension = dimension_of(&fixed, &random);
        Ok(Some(DoseContext::new(fixed, random, dimension).with_plan(
            model.with_transform_masked_definitions(masked),
        )))
    }
}

/// Whether `time` moves with the coordinates its dual carries: a lagged start or an infusion stop
/// the model places (issue #197). A recorded instant, or one whose dual has no derivative, does
/// not.
pub(crate) fn moves<T: DualNumber>(time: &EventTime<T>) -> bool {
    time.dual
        .as_ref()
        .is_some_and(|dual| dual.gradient_vector().iter().any(|g| *g != 0.0))
}

/// The refusal of a truncated derivative scope (block elimination, washout, lookahead) at an
/// instant that moves (issue #197): the scope drops and shifts carried derivative blocks at fixed
/// switches, and a moving instant's saltation would be formed in a window that is no longer the
/// one in force. Full-scope passes carry it exactly.
pub(crate) fn refuse_moving_instant_in_truncated_scope<T: DualNumber>(
    time: &EventTime<T>,
    source_row: usize,
) -> Result<()> {
    if moves(time) {
        return Err(MantraError::Unsupported(format!(
            "the dose of source row {source_row} is applied at an instant the model moves (a \
model-sourced lag, rate or duration), which a truncated occasion derivative scope (block \
elimination, washout, lookahead) does not carry; use the full derivative scope (issue #197)"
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

/// Where a dose is resolved: the scheduler, and the occasion group and its dose context when the
/// loop's parameters change with the group (issue #99).
pub(crate) struct DoseSite<'s, 'a, T: DualNumber> {
    pub scheduler: &'s mut EventScheduler<'a, T>,
    pub group: usize,
    pub context: Option<&'s DoseContext<T>>,
}

impl<'s, 'a, T: DualNumber> DoseSite<'s, 'a, T> {
    /// The subject-wide site of a loop with one set of parameters: the scheduler's own context.
    pub fn subject(scheduler: &'s mut EventScheduler<'a, T>) -> Self {
        let context = scheduler.context;
        Self {
            scheduler,
            group: 0,
            context,
        }
    }
}

/// A resolved instantaneous dose of a kernel that applies a lagged dose at its shifted time
/// itself (a `generic_ode`, issue #303 Stage 5): now, or at `time`, which carries the lag's
/// derivatives when the lag is a model parameter.
pub(crate) enum Resolved<T: DualNumber> {
    Now(Action<T>),
    Later {
        time: EventTime<T>,
        action: Action<T>,
    },
    /// An infusion whose duration or rate the model supplies (issue #326): `start` (the
    /// `InfusionStart` action, its rate carrying its derivatives) from `time` to `stop`, each an
    /// instant that may move with the parameters.
    Infusion {
        time: EventTime<T>,
        stop: EventTime<T>,
        start: Action<T>,
    },
}

/// [`resolve_immediate_in`] that also resolves a lagged instantaneous dose, returning it with its
/// shifted time instead of queueing it: the caller stops at that time and applies it there. An
/// infusion is still refused by name.
pub(crate) fn resolve_now_or_later_in<'a, T: DualNumber>(
    site: DoseSite<'_, 'a, T>,
    record: &'a EventRecord,
    amounts: &mut dyn FnMut() -> BTreeMap<SemanticId, T>,
    table: &mantra_model::RouteTable,
) -> Result<Resolved<T>> {
    let kernel = table.kernel;
    let refuse = || {
        MantraError::Unsupported(format!(
            "model dose_values on a {kernel} model support instantaneous doses, with or without a \
lag, and infusions (issues #99, #326, #197), but this dose resolved to neither"
        ))
    };
    let time = EventTime::fixed(record.time);
    let queued_before = site.scheduler.heap.len();
    let first_sequence = site.scheduler.next_sequence;
    let resolved = site
        .scheduler
        .resolve_in(site.group, site.context, record, &time, amounts)?;
    // An infusion under model dose values enters as a dose input: one whose duration or rate
    // they supply (issue #326), or a recorded one whose amount or bioavailability they do, at a
    // rate that depends on the parameters (issue #197). Its start and stop are taken back from
    // the queue.
    if site.scheduler.model.model.has_dose_input_levels()
        && matches!(&resolved, Some(Action::InfusionStart { .. }) | None)
    {
        let mut queued: Vec<Entry<'a, T>> = Vec::new();
        let mut kept = Vec::new();
        for Reverse(entry) in std::mem::take(&mut site.scheduler.heap).into_vec() {
            if entry.sequence >= first_sequence {
                queued.push(entry);
            } else {
                kept.push(Reverse(entry));
            }
        }
        site.scheduler.heap = kept.into();
        let mut stop = None;
        let mut start = resolved.map(|action| (time.clone(), action));
        for entry in queued {
            match entry.slot {
                Slot::Action(Action::InfusionStop { .. }) => stop = Some(entry.time),
                Slot::Action(action @ Action::InfusionStart { .. }) => {
                    start = Some((entry.time, action))
                }
                Slot::Action(action @ (Action::Bolus { .. } | Action::Extravascular { .. })) => {
                    return Ok(Resolved::Later {
                        time: entry.time,
                        action,
                    })
                }
                _ => return Err(refuse()),
            }
        }
        if let (Some((time, start)), Some(stop)) = (start, stop) {
            return Ok(Resolved::Infusion { time, stop, start });
        }
        return Err(refuse());
    }
    match resolved {
        // A spread dose is spread whatever its lag: with none, its window starts before its
        // record, which the spread's own check refuses by name.
        Some(action @ (Action::Bolus { .. } | Action::Extravascular { .. }))
            if crate::switch_jumps::lag_spread(site.scheduler.model, record).is_some() =>
        {
            Ok(Resolved::Later { time, action })
        }
        Some(action @ (Action::Bolus { .. } | Action::Extravascular { .. })) => {
            Ok(Resolved::Now(action))
        }
        None if site.scheduler.heap.len() == queued_before + 1 => {
            let Some(Reverse(entry)) = site.scheduler.heap.pop() else {
                unreachable!("one action was just queued")
            };
            match entry.slot {
                Slot::Action(action @ (Action::Bolus { .. } | Action::Extravascular { .. })) => {
                    Ok(Resolved::Later {
                        time: entry.time,
                        action,
                    })
                }
                _ => Err(refuse()),
            }
        }
        _ => Err(refuse()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, DoseAdministration};
    use mantra_model::{load_model_package, ForwardValue};
    use mantra_types::SubjectId;

    fn record(row: usize, time: f64, order: Option<i32>, event: EventKind) -> EventRecord {
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order,
            source_row: row,
            event,
        }
    }

    /// The steps a scheduler over `events` takes, each as what a loop can tell apart, with what
    /// the two peeks said before it.
    fn steps(model: &ExecutableModelPlan, events: &SubjectEvents) -> Vec<(u64, usize, String)> {
        let stream = ExecutionStream::of(events);
        let mut scheduler = EventScheduler::<ForwardValue>::for_groups(model, &stream);
        let mut out = Vec::new();
        loop {
            let peeked = (scheduler.peek_time(), scheduler.peek_source_row());
            let Some(step) = scheduler.pop() else {
                assert_eq!(peeked, (None, None));
                break;
            };
            assert_eq!(peeked, (Some(step.time.value), Some(step.source_row)));
            let kind = match step.slot {
                Slot::Record(record) | Slot::Deferred(record) => format!("{:?}", record.event),
                Slot::Action(_) => "queued action".to_string(),
            };
            out.push((step.time.value.to_bits(), step.source_row, kind));
        }
        out
    }

    /// Issue #17: the scheduler steps through a sorted list of the subject's records where it
    /// used to pop every record off a heap. The steps are the heap's, in the heap's order, on
    /// streams made of ties: records at one time told apart by their declared order, then by
    /// their source row, then by an infusion stop coming before anything else; given out of
    /// order, with a negative order and with a time of negative zero beside zero.
    #[test]
    fn the_sorted_records_step_in_the_heaps_order() {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let observe = || EventKind::Observation { value: 1.0 };
        let bolus = || EventKind::BolusDose { amount: 10.0 };
        let stop = || EventKind::InfusionStop {
            rate: 2.0,
            administration: DoseAdministration::Iv,
        };
        let start = || EventKind::InfusionStart {
            rate: 2.0,
            administration: DoseAdministration::Iv,
        };
        let streams: Vec<Vec<EventRecord>> = vec![
            // Given in reverse time order.
            vec![
                record(0, 5.0, None, observe()),
                record(1, 3.0, None, observe()),
                record(2, 0.0, None, bolus()),
            ],
            // One time, told apart by the declared order (a negative one first).
            vec![
                record(0, 2.0, Some(3), observe()),
                record(1, 2.0, Some(-1), bolus()),
                record(2, 2.0, None, observe()),
                record(3, 2.0, Some(1), observe()),
            ],
            // One time and order, told apart by the source row, given out of row order.
            vec![
                record(7, 2.0, Some(1), observe()),
                record(2, 2.0, Some(1), bolus()),
                record(5, 2.0, Some(1), observe()),
            ],
            // One time, order and source row: an infusion stop comes before the rest.
            vec![
                record(4, 1.0, None, start()),
                record(4, 1.0, None, observe()),
                record(4, 1.0, None, stop()),
                record(4, 1.0, None, bolus()),
            ],
            // Negative zero is before zero in the total order of the times.
            vec![
                record(0, 0.0, None, observe()),
                record(1, -0.0, None, bolus()),
                record(2, 0.0, Some(-5), observe()),
            ],
        ];
        for (index, records) in streams.into_iter().enumerate() {
            let events = SubjectEvents {
                subject: SubjectId("s1".into()),
                events: records,
            };
            let production = steps(&model, &events);
            let reference = reference_schedule::with(|| steps(&model, &events));
            assert_eq!(production, reference, "stream {index}");
            assert_eq!(production.len(), events.events.len(), "stream {index}");
            // Control: the stream was not given in step order, so stepping through it as given
            // would not have agreed.
            let as_given: Vec<(u64, usize, String)> = events
                .events
                .iter()
                .map(|record| {
                    (
                        record.time.to_bits(),
                        record.source_row,
                        format!("{:?}", record.event),
                    )
                })
                .collect();
            assert_ne!(production, as_given, "stream {index}");
        }
    }

    /// Issue #17: what a loop queues while it runs still meets the records in the heap's order. A
    /// dose whose lag the model supplies is queued for its shifted time, and here that time is
    /// exactly an observation's. Which of the two comes first is decided by the same ordering as
    /// before: by the observation's declared order, with the dose first at a tie on it.
    #[test]
    fn a_queued_dose_meets_a_record_at_its_time_in_the_heaps_order() {
        use crate::step_test_support::pass_bits;
        // Lag `LAG0 + LAGC * central / V`: exactly 0.5 h for a first dose into an empty system.
        let model = load_model_package(include_bytes!(
            "../../../validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let dose = EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        };
        let eta = vec![0.05; model.eta_dimension()];
        let mut first_predictions = Vec::new();
        for observation_order in [Some(-1), None] {
            let subject = compile_events(&[
                record(0, 0.0, None, dose.clone()),
                record(
                    1,
                    0.5,
                    observation_order,
                    EventKind::Observation { value: 1.0 },
                ),
                record(2, 2.0, None, EventKind::Observation { value: 1.0 }),
                record(3, 6.0, None, dose.clone()),
                record(4, 7.0, None, EventKind::Observation { value: 1.0 }),
            ])
            .unwrap()
            .subjects[0]
                .clone();
            let production = pass_bits(&model, &subject, &eta);
            let reference = reference_schedule::with(|| pass_bits(&model, &subject, &eta));
            assert_eq!(
                production, reference,
                "observation order {observation_order:?}"
            );
            first_predictions.push(f64::from_bits(production[0].1[0]));
        }
        // Control: the tie is consequential. Ordered before the dose the observation reads an
        // empty system; at a tie the dose is applied first and it reads the dose.
        assert_eq!(first_predictions[0], 0.0);
        assert!(first_predictions[1] > 1.0, "{first_predictions:?}");
    }
}
