//! Model-triggered events at execution (issue #194): the generated schedule of one subject.
//!
//! A plan's `model_events` rules (`mantra_model::model_events`) are resolved here, for one subject
//! and one set of parameters, into a [`GeneratedSchedule`]: every event a rule emits, at a time
//! that carries the parameters' derivatives, in one total order. The schedule is a pure function of
//! the plan, the subject's canonical events and the parameters, so it is materialised before the
//! solve and the same function drives execution, the trace and the tests.
//!
//! # Order
//!
//! Events are ordered by the key `(time, priority, rule position, ordinal, firing)`:
//!
//! - an earlier time first;
//! - at one time a smaller `priority` first; two *different* rules at one time and one priority are
//!   refused by name for the subject (an order nobody declared is an accident);
//! - within a rule, events of one firing apply in declared order (`ordinal`), and the firings of a
//!   rule that is triggered more than once apply in the order of their triggers;
//! - equal-time identical doses are kept, never deduplicated: two doses are two doses.
//!
//! A generated event that falls at the time of any supplied record (an observation, a dose, a
//! reset, a marker, a computed infusion end or a dose's data-lagged administration) is refused by
//! name: whether the record sees the state before or after the event is not something the data or
//! the model has said. A generated event after the subject's last record is traced as
//! `beyond_horizon` and applied to nothing. A generated entry never carries a `source_row` of its
//! own; its provenance names the trigger's record, when the trigger is one.

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
use mantra_model::clocks::{AnchorSelect, AnchorSelectName, DoseAnchorBasis, TimeAnchor};
use mantra_model::model_events::{
    CompiledModelEvent, CompiledRule, CompiledTrigger, DecisionLog, DelaySource, EventValueSource,
    FiringKey, ModelEventAction, RecordSelect, RecordSelectName, RuleLifecycle, StateRead,
};
use mantra_model::{DoseValueSource, DualNumber, ExecutableModelPlan, SemanticId};
use mantra_types::{DoseAdministration, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::clocks::{anchor_matches, AnchorReader};

/// What a generated event does to the state, resolved to the component's own addressing.
#[derive(Debug, Clone)]
pub(crate) enum GeneratedEffect<T> {
    /// An instantaneous dose of `amount` (already scaled by its bioavailability) into the
    /// compartment `index`.
    Dose {
        administration: DoseAdministration,
        index: usize,
        amount: T,
        bioavailability: Option<f64>,
    },
    /// An instantaneous dose into compartment `index` whose amount reads the compartment state
    /// (issue #326): evaluated in the carrier where the solve applies it, from the state `read`
    /// names.
    StateDose {
        administration: DoseAdministration,
        index: usize,
        value: StateValue<T>,
    },
    /// Returns the compartments `indices` to their declared starting amounts.
    Reset { indices: Vec<usize> },
    /// A stop of the solver, with no change to the state.
    Breakpoint,
    /// Sets register `register` (its position in the declarations) to `value` (issue #326): no
    /// stop and no change of the state.
    Set { register: usize, value: f64 },
}

/// A generated dose's amount that reads the compartment state (issue #326): its sources, the
/// parameters and registers it is evaluated with, and which state it reads.
#[derive(Debug, Clone)]
pub(crate) struct StateValue<T> {
    pub amount: EventValueSource,
    pub bioavailability: Option<EventValueSource>,
    /// The fixed slots, with the registers in force at the event.
    pub fixed: BTreeMap<SemanticId, T>,
    pub random: BTreeMap<SemanticId, T>,
    pub read: StateRead,
    /// Where the state an `at_trigger` value reads is captured.
    pub trigger: TriggerState,
}

/// The trigger whose state an `at_trigger` value reads (issue #326).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TriggerState {
    /// The state start: the declared initial state.
    Start,
    /// The supplied record of this source row, as its action leaves the state.
    Row(usize),
    /// Generated event `(rule, ordinal, firing)`, as its jump leaves the state.
    Generated(usize, u32, u32),
    /// The `firing`th located crossing of threshold rule `rule`.
    Root(usize, usize),
}

impl<T: DualNumber> StateValue<T> {
    /// The amount (scaled by its bioavailability) read from `state`.
    pub(crate) fn evaluate(&self, plan: &ExecutableModelPlan, state: &[T]) -> Result<T> {
        let mantra_model::CompiledComponent::GenericOde(ode) = &plan.kernel else {
            unreachable!("model events run on a generic_ode")
        };
        let named: BTreeMap<SemanticId, T> = ode
            .compartments
            .iter()
            .cloned()
            .zip(state.iter().cloned())
            .collect();
        let read = |source: &EventValueSource| -> Result<T> {
            match source {
                EventValueSource::Literal { value } => {
                    Ok(T::constant(*value, state[0].dimension()))
                }
                EventValueSource::Individual { id } => {
                    plan.evaluate_individual_with_state(id, &self.fixed, &self.random, &named)
                }
                EventValueSource::Expression { expression } => plan.evaluate_expression_with_state(
                    expression,
                    &self.fixed,
                    &self.random,
                    &named,
                ),
            }
        };
        let mut amount = read(&self.amount)?;
        if let Some(bioavailability) = &self.bioavailability {
            let factor = read(bioavailability)?;
            if !(factor.value().is_finite() && factor.value() >= 0.0) {
                return Err(MantraError::Validation(format!(
                    "a generated dose's bioavailability read from the state is {} (issue #326)",
                    factor.value()
                )));
            }
            amount = amount.multiply(&factor);
        }
        if !(amount.value().is_finite() && amount.value() >= 0.0) {
            return Err(MantraError::Validation(format!(
                "a generated dose read from the state is {} (issue #326)",
                amount.value()
            )));
        }
        Ok(amount)
    }
}

/// Where a generated event came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TriggerIdentity {
    /// `state_start`, `record` or `event`.
    pub kind: String,
    /// The triggering record's source row, when the trigger is a record.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_row: Option<usize>,
    /// The instant the rule was triggered at.
    pub time: f64,
    /// The generated event that triggered it, when the trigger is one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<ParentEvent>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ParentEvent {
    pub rule: String,
    pub ordinal: u32,
    pub firing: u32,
}

/// Whether a generated event reaches the solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GeneratedStatus {
    /// Applied at its time.
    Applied,
    /// After the subject's last record, and the last time an analysis reads: traced, applied to
    /// nothing.
    BeyondHorizon,
    /// Its rule's condition turned false before it was due, and the rule is not `persistent`
    /// (issue #479): traced, applied to nothing.
    Cancelled,
}

/// Where a chain of generated events is rooted, and so which random effects its events read
/// (issues #194, #326): the state start, a supplied record, or an instant (a located crossing, or
/// a decision round's marker of one), whose occasion and period are those in force there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ChainRoot {
    Start,
    Row(usize),
    Time(f64),
}

#[derive(Debug, Clone)]
pub(crate) struct GeneratedEvent<T> {
    pub rule: usize,
    pub rule_id: String,
    pub ordinal: u32,
    pub firing: u32,
    pub priority: i32,
    /// The instant, carrying the parameters' derivatives at every order of the solve.
    pub time: T,
    pub effect: GeneratedEffect<T>,
    pub trigger: TriggerIdentity,
    /// The root of this event's trigger chain: whose occasion and period the event's parameters
    /// are read in.
    pub root: ChainRoot,
    /// For an event whose time depends on a located threshold crossing: what its time is measured
    /// from. Its `time` carries the located value only; the exact derivatives are found when the
    /// solve reaches the crossing (stage 4).
    pub lazy: Option<LazySpec<T>>,
    pub status: GeneratedStatus,
    /// Where the event sits among the records at its instant (issue #326): the canonical position
    /// of the record at the root of its chain where the event is at that record's instant (a
    /// `set` or a breakpoint at its trigger's own instant), `-1` at the state start, and
    /// `i64::MAX` elsewhere.
    pub anchor: i64,
    /// Whether the event is at its trigger's own instant with no effect on the state (issue #326):
    /// it ties with no record and is no stop of the solve.
    pub immediate: bool,
}

/// A guarded firing the decision pass has still to decide (issue #326), with the registers in
/// force where its guard is read.
#[derive(Debug, Clone)]
pub(crate) struct PendingGuard {
    pub key: FiringKey,
    pub time: f64,
    pub anchor: i64,
    pub priority: i32,
    pub kind: PendingKind,
    pub registers: Vec<f64>,
}

impl PendingGuard {
    /// Its place in the total order: just before the rule's first event at the firing.
    pub(crate) fn order(&self) -> (f64, i64, i32, usize, i64) {
        (self.time, self.anchor, self.priority, self.key.rule, -1)
    }
}

/// What a pending guard's firing was triggered by: which state its assessment reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PendingKind {
    /// The state start: the declared initial state.
    Start,
    /// A threshold crossing: the state on the flow at the crossing, before anything there.
    Crossing,
    /// The supplied record of this source row, as its action (and those before it at its
    /// instant) leaves the state.
    Record(usize),
    /// A generated event (or a dose the model lags past its record), as its jump leaves the state.
    Generated,
}

/// Whether a record's action changes the state or the inputs.
pub(crate) fn acts(record: &mantra_data::EventRecord) -> bool {
    use mantra_data::EventKind;
    matches!(
        record.event,
        EventKind::Dose { .. }
            | EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. }
            | EventKind::Reset { .. }
    )
}

/// How the state as the record of source row `row` leaves it is read at its instant (issue #326):
/// on the flow there, where no record at that instant before it (nor it) acts; as the last action
/// there leaves it, where none after it does. A record between two actions at one instant is
/// refused by name.
pub(crate) fn record_read(subject: &SubjectEvents, row: usize, rule: &str) -> Result<RecordRead> {
    let mut records: Vec<&mantra_data::EventRecord> = subject.events.iter().collect();
    records.sort_by(|a, b| mantra_data::execution_order(a, b));
    let Some(position) = records.iter().position(|record| record.source_row == row) else {
        return Err(MantraError::Validation(format!(
            "subject {}: no record at source row {row}",
            subject.subject.0
        )));
    };
    let time = records[position].time;
    let at: Vec<(usize, bool)> = records
        .iter()
        .enumerate()
        .filter(|(_, record)| record.time == time)
        .map(|(index, record)| (index, acts(record)))
        .collect();
    let before = at.iter().any(|(index, acts)| *index <= position && *acts);
    let after = at.iter().any(|(index, acts)| *index > position && *acts);
    match (before, after) {
        (false, _) => Ok(RecordRead::Flow),
        (true, false) => Ok(RecordRead::Acted),
        (true, true) => Err(refuse_subject(
            subject,
            rule,
            format!(
                "reads the state as the record at source row {row} leaves it, at {time}, between \
                 two actions of records at that instant; that state is not read (move a record) \
                 (issue #326)"
            ),
        )),
    }
}

/// See [`record_read`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecordRead {
    /// The state on the flow at the instant, before any action there.
    Flow,
    /// The state as the actions at the instant (the record's own the last) leave it.
    Acted,
}

/// A guard's decision as the trace states it (issue #326).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GuardRecord {
    pub rule: String,
    pub time: f64,
    pub trigger: TriggerIdentity,
    /// Whether the firing emitted its events.
    pub outcome: bool,
    /// The smallest margin, relative to its sides, of a comparison that moves with the
    /// parameters and alone decides the outcome (flipping it would change it); absent where none
    /// does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    /// `decided`, or `beyond_horizon` for a firing after the subject's last record (not read).
    pub status: String,
}

/// What a located event's time is measured from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum LazyBase {
    /// The `firing`th located crossing of threshold rule `rule`.
    Root { rule: usize, firing: usize },
    /// Another generated event, by `(rule, ordinal, firing)`.
    Event {
        rule: usize,
        ordinal: u32,
        firing: u32,
    },
}

/// A located event's time: `base` plus `delay`.
#[derive(Debug, Clone)]
pub(crate) struct LazySpec<T> {
    pub base: LazyBase,
    pub delay: T,
}

/// A located crossing of a threshold rule.
#[derive(Debug, Clone)]
pub(crate) struct LocatedRoot {
    pub rule: usize,
    pub time: f64,
    pub status: GeneratedStatus,
    /// The crossing's transversality, where the decision pass located it (issue #326).
    pub transversality: Option<f64>,
}

/// A located threshold crossing as the trace states it (issue #326).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CrossingRecord {
    pub rule: String,
    pub time: f64,
    /// Its rate times the subject's span over the threshold's scale: a crossing at or below
    /// `1e-6` is tangential and refused.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transversality: Option<f64>,
    pub status: GeneratedStatus,
}

/// One subject's generated events, in the total order.
#[derive(Debug, Clone)]
pub(crate) struct GeneratedSchedule<T> {
    pub subject: String,
    pub events: Vec<GeneratedEvent<T>>,
    /// The located threshold crossings, in rule order.
    pub roots: Vec<LocatedRoot>,
    /// Every guarded firing's decision, in rule order (issue #326).
    pub guards: Vec<GuardRecord>,
    /// The guarded firings still to decide, inside the decision pass only.
    pub pending: Vec<PendingGuard>,
    /// The register slots in force at each supplied dose record (by source row), where the model
    /// declares registers.
    pub register_rows: BTreeMap<usize, Vec<(SemanticId, f64)>>,
    /// The declared registers' ids, for the trace.
    pub register_ids: Vec<String>,
}

/// The firing of a rule: the instant it was triggered at and where that came from.
struct Firing<T> {
    time: T,
    identity: TriggerIdentity,
    root: ChainRoot,
    /// Set where the firing's time is a located crossing, or follows one.
    lazy: Option<LazyBase>,
    /// Whether the firing is a threshold's crossing (or, in a nested solve, its marker): an event
    /// of such a rule may be at the crossing itself.
    at_crossing: bool,
    /// See [`GeneratedEvent::anchor`].
    anchor: i64,
}

fn refuse_subject(subject: &SubjectEvents, rule: &str, why: impl std::fmt::Display) -> MantraError {
    MantraError::Validation(format!(
        "subject {}: model event rule {rule}: {why} (issue #194)",
        subject.subject.0
    ))
}

/// Resolves the plan's model events for `subject` at the parameters `fixed` and `random`.
pub(crate) fn resolve_schedule<T: DualNumber>(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<GeneratedSchedule<T>> {
    resolve_schedule_in(plan, subject, fixed, &|_| random.clone(), solver)
}

/// [`resolve_schedule`] where the random effects a firing reads depend on where its trigger sits:
/// `random_at(ChainRoot::Row(row))` is the map in force at the record of source row `row` (its
/// occasion and period under an occasion-level plan), `ChainRoot::Time(t)` the one in force at
/// `t` (a located crossing), `ChainRoot::Start` the one at the state start. A firing
/// triggered by an earlier generated event reads the map of the firing at the root of its chain, so
/// a chain is evaluated under one occasion's parameters (issue #194, stage 3).
pub(crate) fn resolve_schedule_in<T: DualNumber>(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random_at: &dyn Fn(ChainRoot) -> BTreeMap<SemanticId, T>,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<GeneratedSchedule<T>> {
    resolve_schedule_with(plan, subject, fixed, None, random_at, None, solver)
}

/// [`resolve_schedule_in`] where the individual-parameter definitions too depend on where a
/// firing's trigger sits: `plan_at(root)` is the transform-masked plan of the root's `iov_lumped`
/// group (issues #110, #332), which differs from `plan` in those definitions alone.
pub(crate) fn resolve_schedule_by_root<'p, T: DualNumber>(
    plan: &'p ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    plan_at: &dyn Fn(ChainRoot) -> &'p ExecutableModelPlan,
    random_at: &dyn Fn(ChainRoot) -> BTreeMap<SemanticId, T>,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<GeneratedSchedule<T>> {
    resolve_schedule_with(plan, subject, fixed, Some(plan_at), random_at, None, solver)
}

/// [`resolve_schedule_in`] for an occasion-level subject (issue #326): its decisions are made on
/// the occasion-aware loop at the latent values `occasion` holds.
pub(crate) fn resolve_occasion_schedule<T: DualNumber>(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    occasion: &crate::model_events_detect::OccasionSolve,
    random_at: &dyn Fn(ChainRoot) -> BTreeMap<SemanticId, T>,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<GeneratedSchedule<T>> {
    resolve_schedule_with(
        plan,
        subject,
        fixed,
        None,
        random_at,
        Some(occasion),
        solver,
    )
}

fn resolve_schedule_with<'p, T: DualNumber>(
    plan: &'p ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    plan_at: Option<&dyn Fn(ChainRoot) -> &'p ExecutableModelPlan>,
    random_at: &dyn Fn(ChainRoot) -> BTreeMap<SemanticId, T>,
    occasion: Option<&crate::model_events_detect::OccasionSolve>,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<GeneratedSchedule<T>> {
    let rules = &plan.model_events.rules;
    if let Some(rule) = plan.model_events.conditions.first() {
        // Its events follow the trajectory: they have no schedule, and no path may take an empty
        // one for theirs.
        return Err(MantraError::Unsupported(format!(
            "model event rule {}: a rule triggered by a condition runs in the subject-level \
             generic_ode solves alone (issue #479)",
            rule.id.0
        )));
    }
    if !rules.is_empty() {
        crate::initial_state::refuse_equilibrated_start(
            subject,
            "a model-triggered event's schedule",
        )?;
    }
    // The definitions a chain's delays and values are evaluated with.
    let definitions = |root: ChainRoot| plan_at.map_or(plan, |at| at(root));
    let initial_random = random_at(ChainRoot::Start);
    let dimension = fixed
        .values()
        .chain(initial_random.values())
        .next()
        .map_or(0, DualNumber::dimension);
    // Rules run to the last record or read of the subject (issue #512). A probe reads the state and
    // is no record, so it ties with no event; a threshold's marker is neither.
    let last = subject
        .events
        .iter()
        .filter(|record| {
            !is_runtime_record(record)
                || matches!(record.event, mantra_data::EventKind::AnalysisProbe { .. })
        })
        .map(|record| record.time)
        .fold(f64::NEG_INFINITY, f64::max);
    let start = subject.state_start();
    let no_state = BTreeMap::new();
    // What the decision pass decided (issues #194, #326): the crossings of every threshold rule,
    // located on the subject's flow (values only; the derivatives of each are found when the solve
    // reaches it), and every guarded firing's outcome. Inside the pass the plan carries what has
    // been decided so far, and a firing not in it is pending.
    let (located, decisions): (Vec<Vec<f64>>, std::borrow::Cow<'_, DecisionLog>) =
        match &plan.model_events.decisions {
            Some(log) => (Vec::new(), std::borrow::Cow::Borrowed(log)),
            None if plan.model_events.needs_decisions() => {
                let constants = |map: &BTreeMap<SemanticId, T>| {
                    map.iter()
                        .map(|(id, value)| {
                            (
                                id.clone(),
                                mantra_model::ForwardValue::constant(value.value(), 0),
                            )
                        })
                        .collect::<BTreeMap<_, _>>()
                };
                let (located, log, _) = crate::model_events_detect::decide_subject_in(
                    plan,
                    subject,
                    &constants(fixed),
                    &|root| constants(&random_at(root)),
                    occasion,
                    solver,
                )?;
                (located, std::borrow::Cow::Owned(log))
            }
            None => (Vec::new(), std::borrow::Cow::Owned(DecisionLog::default())),
        };
    // Each supplied record's canonical position: where an event at a record's own instant sits.
    let positions: BTreeMap<usize, i64> = {
        let mut records: Vec<&mantra_data::EventRecord> = subject
            .events
            .iter()
            .filter(|record| !is_runtime_record(record))
            .collect();
        records.sort_by(|a, b| mantra_data::execution_order(a, b));
        records
            .iter()
            .enumerate()
            .map(|(position, record)| (record.source_row, position as i64))
            .collect()
    };
    let mut roots: Vec<LocatedRoot> = Vec::new();
    let mut generated: Vec<GeneratedEvent<T>> = Vec::new();
    let mut guards: Vec<GuardRecord> = Vec::new();
    let mut pending: Vec<PendingGuard> = Vec::new();
    // The firings each rule's events cause, by rule position, for a rule triggered by an event.
    let mut emitted: Vec<Vec<GeneratedEvent<T>>> = Vec::new();
    for rule in rules {
        let mut firings = firings_of(
            plan, subject, rule, &emitted, &located, fixed, random_at, dimension, start, &positions,
        )?;
        for firing in firings.iter() {
            if matches!(firing.lazy, Some(LazyBase::Root { .. })) {
                let firing_index = roots.iter().filter(|r| r.rule == rule.position).count();
                roots.push(LocatedRoot {
                    rule: rule.position,
                    time: firing.time.value(),
                    status: if firing.time.value() > last {
                        GeneratedStatus::BeyondHorizon
                    } else {
                        GeneratedStatus::Applied
                    },
                    transversality: decisions
                        .transversality
                        .get(rule.position)
                        .and_then(|rates| rates.get(firing_index))
                        .copied(),
                });
            }
        }
        // A guarded rule emits at the firings whose guard holds (issue #326).
        if let Some(_guard) = &rule.guard {
            let mut occurrences: BTreeMap<u64, u32> = BTreeMap::new();
            let mut kept = Vec::new();
            for firing in firings {
                if rule.lifecycle == RuleLifecycle::Once && !kept.is_empty() {
                    break;
                }
                let time = firing.time.value();
                let occurrence = occurrences.entry(time.to_bits()).or_insert(0);
                let key = FiringKey::new(rule.position, time, *occurrence);
                *occurrence += 1;
                if time > last {
                    guards.push(GuardRecord {
                        rule: rule.id.0.clone(),
                        time,
                        trigger: firing.identity.clone(),
                        outcome: false,
                        margin: None,
                        status: "beyond_horizon".into(),
                    });
                    continue;
                }
                match decisions.guards.get(&key) {
                    Some(decision) => {
                        guards.push(GuardRecord {
                            rule: rule.id.0.clone(),
                            time,
                            trigger: firing.identity.clone(),
                            outcome: decision.outcome,
                            margin: decision.margin,
                            status: "decided".into(),
                        });
                        if decision.outcome {
                            kept.push(firing);
                        }
                    }
                    None if decisions.partial => pending.push(PendingGuard {
                        key,
                        time,
                        anchor: firing.anchor,
                        priority: rule.priority,
                        kind: match firing.identity.kind.as_str() {
                            "state_start" => PendingKind::Start,
                            _ if firing.at_crossing => PendingKind::Crossing,
                            "record" if firing.anchor != i64::MAX => PendingKind::Record(
                                firing.identity.source_row.expect("a record names its row"),
                            ),
                            _ => PendingKind::Generated,
                        },
                        registers: Vec::new(),
                    }),
                    None => {
                        return Err(MantraError::Numerical(format!(
                            "subject {}: the guard of model event rule {} at {time} was not \
                             decided (issue #326)",
                            subject.subject.0, rule.id.0
                        )))
                    }
                }
            }
            firings = kept;
        }
        let mut mine: Vec<GeneratedEvent<T>> = Vec::new();
        for (firing_index, firing) in firings.iter().enumerate() {
            let random = random_at(firing.root);
            let own = definitions(firing.root);
            let value_of = |id: &SemanticId| -> Result<T> {
                own.evaluate_individual_with_state(id, fixed, &random, &no_state)
            };
            for spec in &rule.events {
                let delay = delay_of(rule, spec, &value_of, dimension, subject)?;
                let time = firing.time.add(&delay);
                let at_trigger = time.value() == firing.time.value();
                let at_crossing = firing.at_crossing && at_trigger;
                let immediate = at_trigger && spec.action.may_be_immediate();
                if !time.value().is_finite()
                    || (time.value() <= firing.time.value() && !at_crossing && !immediate)
                {
                    return Err(refuse_subject(
                        subject,
                        &rule.id.0,
                        format!(
                            "event {} evaluates to a delay of {} after its trigger at {}: a \
                             generated event is strictly after its trigger (a `set` or a \
                             breakpoint may be at it)",
                            spec.ordinal,
                            time.value() - firing.time.value(),
                            firing.time.value()
                        ),
                    ));
                }
                let status = if time.value() > last {
                    GeneratedStatus::BeyondHorizon
                } else {
                    GeneratedStatus::Applied
                };
                mine.push(GeneratedEvent {
                    rule: rule.position,
                    rule_id: rule.id.0.clone(),
                    ordinal: spec.ordinal,
                    firing: firing_index as u32,
                    priority: rule.priority,
                    time,
                    // Resolved below, in the total order, with the registers in force.
                    effect: GeneratedEffect::Breakpoint,
                    trigger: firing.identity.clone(),
                    root: firing.root,
                    lazy: firing.lazy.clone().map(|base| LazySpec {
                        base,
                        delay: delay.clone(),
                    }),
                    status,
                    anchor: if at_trigger { firing.anchor } else { i64::MAX },
                    immediate,
                });
            }
        }
        generated.extend(mine.iter().cloned());
        emitted.push(mine);
    }
    let supplied = supplied_instants(plan, subject)?;
    // Total order.
    let order = |event: &GeneratedEvent<T>| {
        (
            event.time.value(),
            event.anchor,
            event.priority,
            event.rule,
            i64::from(event.ordinal),
            event.firing,
        )
    };
    generated.sort_by(|a, b| {
        let (a, b) = (order(a), order(b));
        a.0.total_cmp(&b.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
            .then(a.4.cmp(&b.4))
            .then(a.5.cmp(&b.5))
    });
    for event in &generated {
        let at = event.time.value();
        if event.time.value() < start {
            return Err(refuse_subject(
                subject,
                &event.rule_id,
                format!(
                    "event {} falls at {at}, before the state start {start}",
                    event.ordinal
                ),
            ));
        }
        if event.immediate {
            // It changes no state, and sits right after its trigger (issue #326).
            continue;
        }
        if let Some(what) = supplied.iter().find(|(time, _)| *time == at) {
            return Err(refuse_subject(
                subject,
                &event.rule_id,
                format!(
                    "event {} falls at {at}, together with {}; whether that record sees the state \
                     before or after a generated event is not declared, so the tie is refused \
                     (move the event or the record)",
                    event.ordinal, what.1
                ),
            ));
        }
    }
    for pair in generated.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        if a.time.value() == b.time.value()
            && a.anchor == b.anchor
            && a.rule != b.rule
            && a.priority == b.priority
        {
            return Err(refuse_subject(
                subject,
                &b.rule_id,
                format!(
                    "event {} falls at {}, the instant of event {} of rule {}, and the two rules \
                     share priority {}: the order of two rules at one time and priority is \
                     refused rather than left to declaration order; give them different \
                     priorities",
                    b.ordinal,
                    b.time.value(),
                    a.ordinal,
                    a.rule_id,
                    a.priority
                ),
            ));
        }
        // Two generated instants that coincide while moving differently: one is not the other's
        // image under a parameter change, so the derivative there is one-sided.
        if a.time.value() == b.time.value()
            && a.time.subtract(&b.time).has_derivatives()
            && (a.time.has_derivatives() || b.time.has_derivatives())
            && !(a.immediate || b.immediate)
        {
            return Err(refuse_subject(
                subject,
                &b.rule_id,
                format!(
                    "events of rules {} and {} coincide at {} while moving differently with the \
                     parameters; the derivative there is one-sided",
                    a.rule_id,
                    b.rule_id,
                    a.time.value()
                ),
            ));
        }
    }
    // The effects, in the total order, each with the registers in force just before it; between
    // them, the registers each supplied dose and each pending guard reads (issue #326).
    let declared = &plan.model_events.registers;
    let mut registers: Vec<f64> = declared.iter().map(|register| register.initial).collect();
    let slots: Vec<SemanticId> = declared
        .iter()
        .map(|register| mantra_model::model_events::register_slot(&register.id))
        .collect();
    let mut doses: Vec<(f64, i64, usize)> = if declared.is_empty() {
        Vec::new()
    } else {
        subject
            .events
            .iter()
            .filter(|record| matches!(record.event, mantra_data::EventKind::Dose { .. }))
            .filter_map(|record| {
                positions
                    .get(&record.source_row)
                    .map(|position| (record.time, *position, record.source_row))
            })
            .collect()
    };
    doses.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    pending.sort_by(|a, b| {
        let (a, b) = (a.order(), b.order());
        a.0.total_cmp(&b.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });
    let mut register_rows: BTreeMap<usize, Vec<(SemanticId, f64)>> = BTreeMap::new();
    let snapshot = |registers: &[f64]| -> Vec<(SemanticId, f64)> {
        slots
            .iter()
            .cloned()
            .zip(registers.iter().copied())
            .collect()
    };
    // Whether `(time, anchor, rest)` comes before event `e` in the total order.
    let before = |time: f64, anchor: i64, rest: (i32, usize, i64), e: &GeneratedEvent<T>| {
        let (t, a, p, r, o, _) = order(e);
        (time, anchor, rest.0, rest.1, rest.2) < (t, a, p, r, o)
    };
    let (mut next_dose, mut next_guard) = (0usize, 0usize);
    for event in generated.iter_mut() {
        while let Some(&(time, position, row)) = doses.get(next_dose) {
            if !before(time, position, (i32::MIN, 0, i64::MIN), &*event) {
                break;
            }
            register_rows.insert(row, snapshot(&registers));
            next_dose += 1;
        }
        while let Some(guard) = pending.get_mut(next_guard) {
            let (time, anchor, priority, rule, ordinal) = guard.order();
            if !before(time, anchor, (priority, rule, ordinal), &*event) {
                break;
            }
            guard.registers = registers.clone();
            next_guard += 1;
        }
        let current = &*event;
        let rule = &rules[current.rule];
        let spec = &rule.events[current.ordinal as usize];
        let random = random_at(current.root);
        let own = definitions(current.root);
        let mut at = fixed.clone();
        for (slot, value) in slots.iter().zip(&registers) {
            at.insert(slot.clone(), T::constant(*value, dimension));
        }
        let value_of = |id: &SemanticId| -> Result<T> {
            own.evaluate_individual_with_state(id, &at, &random, &no_state)
        };
        let effect = effect_of(
            own, rule, spec, &value_of, &at, &random, dimension, subject, current,
        )?;
        if let GeneratedEffect::Set { register, value } = &effect {
            if current.status == GeneratedStatus::Applied {
                registers[*register] = *value;
            }
        }
        event.effect = effect;
    }
    for &(_, _, row) in &doses[next_dose..] {
        register_rows.insert(row, snapshot(&registers));
    }
    for guard in &mut pending[next_guard..] {
        guard.registers = registers.clone();
    }
    let schedule = GeneratedSchedule {
        subject: subject.subject.0.clone(),
        events: generated,
        roots,
        guards,
        pending,
        register_rows,
        register_ids: declared
            .iter()
            .map(|register| register.id.0.clone())
            .collect(),
    };
    // A simulation that records its subjects' decisions keeps the final schedule (issue #326).
    if plan.model_events.decisions.is_none() {
        CAPTURED.with(|cell| {
            if let Some(slot) = cell.borrow_mut().as_mut() {
                *slot = Some((schedule.report(), schedule.guards.clone()));
            }
        });
    }
    Ok(schedule)
}

/// One subject's generated events and guard decisions as a simulation records them (issue #326).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimulatedModelEvents {
    pub replicate: usize,
    pub subject: String,
    pub events: Vec<GeneratedEventRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub guards: Vec<GuardRecord>,
}

type Captured = Option<(Vec<GeneratedEventRecord>, Vec<GuardRecord>)>;

thread_local! {
    static CAPTURED: std::cell::RefCell<Option<Captured>> = const { std::cell::RefCell::new(None) };
}

/// Runs `body` keeping the last final schedule it resolves on this thread: what one subject's
/// solve generated and decided.
pub(crate) fn capturing<R>(body: impl FnOnce() -> R) -> (R, Captured) {
    let previous = CAPTURED.with(|cell| cell.replace(Some(None)));
    let result = body();
    let captured = CAPTURED.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), previous));
    (result, captured.flatten())
}

/// Keeps `events` for the simulation that is recording this thread's subject, if one is (issue
/// #479: what a subject's conditions were decided to do).
pub(crate) fn keep_captured(events: impl FnOnce() -> Vec<GeneratedEventRecord>) {
    CAPTURED.with(|cell| {
        if let Some(slot) = cell.borrow_mut().as_mut() {
            *slot = Some((events(), Vec::new()));
        }
    });
}

/// A record a nested solve adds to read or mark the trajectory (a probe, a threshold's marker): no
/// record of the subject, so no generated event ties with it.
fn is_runtime_record(record: &mantra_data::EventRecord) -> bool {
    match &record.event {
        mantra_data::EventKind::AnalysisProbe { .. } => true,
        mantra_data::EventKind::SeriesEvent { series, .. } => {
            series.starts_with(crate::model_events_detect::MARKER_PREFIX)
        }
        _ => false,
    }
}

/// The source the model gives the lag of `record`'s dose, where it gives one (issue #326): such a
/// dose is administered at an instant the solve resolves.
fn model_lag(
    plan: &ExecutableModelPlan,
    record: &mantra_data::EventRecord,
) -> Option<DoseValueSource> {
    let mantra_data::EventKind::Dose { administration, .. } = &record.event else {
        return None;
    };
    let route = match administration {
        DoseAdministration::Iv => mantra_model::DoseRoute::Iv,
        DoseAdministration::Extravascular => mantra_model::DoseRoute::Extravascular,
    };
    plan.model
        .dose_sources_for(route)
        .lag
        .filter(|source| !matches!(source, DoseValueSource::Event))
}

/// The instants of the supplied records that a generated event may not share, each with what it
/// is. A dose's administration or infusion end that the model's own `dose_values` place is left
/// out: it is checked against the generated events when the solve resolves it
/// (`switch_jumps::Jumps::defer_dose`, issue #326).
fn supplied_instants(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> Result<Vec<(f64, String)>> {
    let mut instants: Vec<(f64, String)> = subject
        .events
        .iter()
        .filter(|record| !is_runtime_record(record))
        .map(|record| {
            (
                record.time,
                format!("the record at source row {}", record.source_row),
            )
        })
        .collect();
    for record in &subject.events {
        let mantra_data::EventKind::Dose {
            amount,
            rate,
            duration,
            lag,
            ..
        } = &record.event
        else {
            continue;
        };
        let row = record.source_row;
        let begin = match lag {
            Some(lag) => record.time + lag,
            None if model_lag(plan, record).is_some() => continue,
            None => record.time,
        };
        if begin != record.time {
            instants.push((
                begin,
                format!("the data-lagged administration of the dose at source row {row}"),
            ));
        }
        let span = match (duration, rate, amount) {
            (Some(duration), _, _) => Some(*duration),
            (None, Some(rate), Some(amount)) if *rate > 0.0 => Some(amount / rate),
            _ => None,
        };
        // A span the model supplies is an infusion, which a generic_ode with model dose values
        // refuses when it resolves the dose (issue #99).
        if let Some(span) = span {
            instants.push((
                begin + span,
                format!("the end of the infusion of the dose at source row {row}"),
            ));
        }
    }
    Ok(instants)
}

/// An anchor occurrence: its instant, and the source row of the record that makes it.
type AnchorMatch<T> = (T, Option<usize>);

/// The administration instants of the doses a `dose` anchor on the administration basis matches,
/// where the model supplies a lag (issue #326): each record's time plus the lag the model gives
/// it, evaluated under the occasion of the record and carrying its derivatives, exactly as the
/// solve applies the dose (`dose_events::EventScheduler::resolve_in`). `None` where the model
/// supplies no lag, so the anchor reads the records' own data.
#[allow(clippy::too_many_arguments)]
fn model_lagged_matches<T: DualNumber>(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    rule: &CompiledRule,
    anchor: &TimeAnchor,
    positional: bool,
    fixed: &BTreeMap<SemanticId, T>,
    random_at: &dyn Fn(ChainRoot) -> BTreeMap<SemanticId, T>,
    dimension: usize,
) -> Result<Option<Vec<AnchorMatch<T>>>> {
    if !matches!(
        anchor,
        TimeAnchor::Dose {
            basis: DoseAnchorBasis::Administration,
            ..
        }
    ) {
        return Ok(None);
    }
    let records = crate::clocks::dose_anchor_records(subject, anchor);
    if !records
        .iter()
        .any(|record| model_lag(plan, record).is_some())
    {
        return Ok(None);
    }
    let no_state = BTreeMap::new();
    let mut matches = Vec::with_capacity(records.len());
    for record in records {
        let mantra_data::EventKind::Dose { lag, .. } = &record.event else {
            unreachable!("a dose anchor matches doses")
        };
        let lag = match (model_lag(plan, record), lag) {
            (Some(DoseValueSource::Literal { value }), _) => T::constant(value, dimension),
            (Some(DoseValueSource::Individual { id }), _) => {
                if plan.event_scoped_parameters.contains(&id)
                    || plan.time_scoped_parameters.contains(&id)
                {
                    return Err(refuse_subject(
                        subject,
                        &rule.id.0,
                        format!(
                            "is triggered at the administration of the dose at source row {}, \
                             whose lag individual parameter {} reads the state or the event time; \
                             a trigger instant is a function of the parameters only",
                            record.source_row, id.0
                        ),
                    ));
                }
                plan.evaluate_individual_with_state(
                    &id,
                    fixed,
                    &random_at(ChainRoot::Row(record.source_row)),
                    &no_state,
                )?
            }
            (Some(DoseValueSource::Event), _) => unreachable!("filtered by model_lag"),
            (None, Some(lag)) => T::constant(*lag, dimension),
            (None, None) => T::constant(0.0, dimension),
        };
        if !(lag.value().is_finite() && lag.value() >= 0.0) {
            return Err(refuse_subject(
                subject,
                &rule.id.0,
                format!(
                    "the lag of the dose at source row {} that triggers it is {}",
                    record.source_row,
                    lag.value()
                ),
            ));
        }
        matches.push((
            T::constant(record.time, dimension).add(&lag),
            Some(record.source_row),
        ));
    }
    if !positional {
        matches.sort_by(|a, b| a.0.value().total_cmp(&b.0.value()));
    }
    Ok(Some(matches))
}

/// The firings of `rule`: one per matching occurrence of its trigger.
#[allow(clippy::too_many_arguments)]
fn firings_of<T: DualNumber>(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    rule: &CompiledRule,
    emitted: &[Vec<GeneratedEvent<T>>],
    located: &[Vec<f64>],
    fixed: &BTreeMap<SemanticId, T>,
    random_at: &dyn Fn(ChainRoot) -> BTreeMap<SemanticId, T>,
    dimension: usize,
    start: f64,
    positions: &BTreeMap<usize, i64>,
) -> Result<Vec<Firing<T>>> {
    // A guarded rule that fires once fires at the first firing whose guard holds (issue #326).
    let once = rule.lifecycle == RuleLifecycle::Once && rule.guard.is_none();
    match &rule.trigger {
        CompiledTrigger::StateStart => Ok(vec![Firing {
            time: T::constant(start, dimension),
            identity: TriggerIdentity {
                kind: "state_start".into(),
                source_row: None,
                time: start,
                parent: None,
            },
            root: ChainRoot::Start,
            lazy: None,
            at_crossing: false,
            anchor: -1,
        }]),
        CompiledTrigger::Threshold { .. } => {
            let mut times = located.get(rule.position).cloned().unwrap_or_default();
            if once {
                times.truncate(1);
            }
            Ok(times
                .into_iter()
                .enumerate()
                .map(|(k, time)| Firing {
                    time: T::constant(time, dimension),
                    identity: TriggerIdentity {
                        kind: "threshold".into(),
                        source_row: None,
                        time,
                        parent: None,
                    },
                    root: ChainRoot::Time(time),
                    lazy: Some(LazyBase::Root {
                        rule: rule.position,
                        firing: k,
                    }),
                    at_crossing: true,
                    anchor: i64::MAX,
                })
                .collect())
        }
        CompiledTrigger::Record { anchor, select } => {
            let positional = !matches!(select, RecordSelect::Named(RecordSelectName::Each));
            let selection = if positional {
                select
                    .as_anchor_select()
                    .expect("a positional selection has an anchor selector")
            } else {
                AnchorSelect::Named(AnchorSelectName::Last)
            };
            let mut matches = match model_lagged_matches(
                plan, subject, rule, anchor, positional, fixed, random_at, dimension,
            )? {
                Some(matches) => matches,
                None => {
                    let reader = AnchorReader::for_model_events(&format!("rule {}", rule.id.0));
                    anchor_matches(plan, subject, anchor, selection, &reader)?
                        .into_iter()
                        .map(|(time, row)| (T::constant(time, dimension), row))
                        .collect()
                }
            };
            matches = match select {
                RecordSelect::Named(RecordSelectName::Each) => matches,
                RecordSelect::Named(RecordSelectName::First) => {
                    matches.into_iter().take(1).collect()
                }
                RecordSelect::Index { index } => matches
                    .into_iter()
                    .skip((*index as usize).saturating_sub(1))
                    .take(1)
                    .collect(),
            };
            if once {
                matches.truncate(1);
            }
            Ok(matches
                .into_iter()
                .map(|(time, row)| {
                    // At a record's own instant the firing sits right after the record; a dose
                    // administered later than its record (a model lag) is no record's instant.
                    let place = row
                        .filter(|row| {
                            subject
                                .events
                                .iter()
                                .find(|r| r.source_row == *row)
                                .is_some_and(|record| record.time == time.value())
                        })
                        .and_then(|row| positions.get(&row))
                        .copied()
                        .unwrap_or(i64::MAX);
                    // A threshold's marker in a nested solve stands for the crossing itself,
                    // and reads the random effects in force at its instant.
                    let marker = matches!(
                        anchor,
                        TimeAnchor::Marker { series }
                            if series.starts_with(crate::model_events_detect::MARKER_PREFIX)
                    );
                    Firing {
                        identity: TriggerIdentity {
                            kind: "record".into(),
                            source_row: row,
                            time: time.value(),
                            parent: None,
                        },
                        root: match row {
                            Some(row) if !marker => ChainRoot::Row(row),
                            _ => ChainRoot::Time(time.value()),
                        },
                        time,
                        lazy: None,
                        at_crossing: marker,
                        anchor: place,
                    }
                })
                .collect())
        }
        CompiledTrigger::Event {
            rule: parent,
            ordinal,
        } => {
            let mut firings: Vec<Firing<T>> = emitted[*parent]
                .iter()
                .filter(|event| event.ordinal == *ordinal)
                .map(|event| Firing {
                    time: event.time.clone(),
                    identity: TriggerIdentity {
                        kind: "event".into(),
                        source_row: None,
                        time: event.time.value(),
                        parent: Some(ParentEvent {
                            rule: event.rule_id.clone(),
                            ordinal: event.ordinal,
                            firing: event.firing,
                        }),
                    },
                    root: event.root,
                    lazy: event.lazy.as_ref().map(|_| LazyBase::Event {
                        rule: event.rule,
                        ordinal: event.ordinal,
                        firing: event.firing,
                    }),
                    at_crossing: false,
                    anchor: event.anchor,
                })
                .collect();
            if once {
                firings.truncate(1);
            }
            Ok(firings)
        }
    }
}

/// The delay of `spec` after its trigger: the sum of its terms, each a literal or an individual
/// parameter carrying its derivatives.
fn delay_of<T: DualNumber>(
    rule: &CompiledRule,
    spec: &CompiledModelEvent,
    value_of: &dyn Fn(&SemanticId) -> Result<T>,
    dimension: usize,
    subject: &SubjectEvents,
) -> Result<T> {
    let mut total = T::constant(0.0, dimension);
    for term in &spec.delay {
        let value = match &term.source {
            DelaySource::Literal { value } => T::constant(*value, dimension),
            DelaySource::Expression { .. } => {
                unreachable!("a delay read at a condition's firing is refused here (compile)")
            }
            DelaySource::Individual { id } => {
                let value = value_of(id)?;
                if !value.value().is_finite() {
                    return Err(refuse_subject(
                        subject,
                        &rule.id.0,
                        format!("delay parameter {} is {}", id.0, value.value()),
                    ));
                }
                value
            }
        };
        total = total.add(&value.scale(term.coefficient));
    }
    Ok(total)
}

fn value_source<T: DualNumber>(
    plan: &ExecutableModelPlan,
    source: &EventValueSource,
    value_of: &dyn Fn(&SemanticId) -> Result<T>,
    at: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    dimension: usize,
) -> Result<T> {
    match source {
        EventValueSource::Literal { value } => Ok(T::constant(*value, dimension)),
        EventValueSource::Individual { id } => value_of(id),
        EventValueSource::Expression { expression } => {
            plan.evaluate_expression_with_state(expression, at, random, &BTreeMap::new())
        }
    }
}

/// What the event does, in the component's own addressing: the landing compartment of a dose, the
/// compartments a reset returns to their starting amounts, the register a `set` changes. `at` is
/// the fixed slots with the registers in force just before the event (issue #326).
#[allow(clippy::too_many_arguments)]
fn effect_of<T: DualNumber>(
    plan: &ExecutableModelPlan,
    rule: &CompiledRule,
    spec: &CompiledModelEvent,
    value_of: &dyn Fn(&SemanticId) -> Result<T>,
    at: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    dimension: usize,
    subject: &SubjectEvents,
    event: &GeneratedEvent<T>,
) -> Result<GeneratedEffect<T>> {
    match &spec.action {
        ModelEventAction::Breakpoint => Ok(GeneratedEffect::Breakpoint),
        ModelEventAction::Assign { .. } => {
            unreachable!("only a condition's event gives amounts (compile)")
        }
        ModelEventAction::Set { register, value } => {
            let position = plan
                .model_events
                .registers
                .iter()
                .position(|declared| declared.id == *register)
                .expect("a set names a declared register (compile)");
            let value = plan
                .evaluate_expression_with_state(value, at, random, &BTreeMap::new())?
                .value();
            if !value.is_finite() {
                return Err(refuse_subject(
                    subject,
                    &rule.id.0,
                    format!("sets register {} to {value}", register.0),
                ));
            }
            Ok(GeneratedEffect::Set {
                register: position,
                value,
            })
        }
        ModelEventAction::Reset { compartments } => {
            let named: Vec<String> = match compartments {
                mantra_model::clocks::ResetCompartments::Every(_) => Vec::new(),
                mantra_model::clocks::ResetCompartments::Named(names) => {
                    names.iter().map(|id| id.0.clone()).collect()
                }
            };
            // A hidden quadrature is no compartment of the model.
            let compartments_of_model = match &plan.kernel {
                mantra_model::CompiledComponent::GenericOde(ode) => {
                    ode.compartments.len() - ode.quadratures
                }
                kernel => kernel.compartment_names().len(),
            };
            let indices = crate::initial_state::reset_indices(plan, &named, None)?
                .into_iter()
                .filter(|index| *index < compartments_of_model)
                .collect();
            Ok(GeneratedEffect::Reset { indices })
        }
        ModelEventAction::Dose {
            administration,
            amount,
            bioavailability,
        } => {
            let shape = match administration {
                DoseAdministration::Iv => mantra_model::DoseShape::IvBolus,
                DoseAdministration::Extravascular => {
                    mantra_model::DoseShape::ExtravascularInstantaneous
                }
            };
            let index = landing(plan, shape)?;
            if let Some(read) = spec.state_read {
                return Ok(GeneratedEffect::StateDose {
                    administration: *administration,
                    index,
                    value: StateValue {
                        amount: amount.clone(),
                        bioavailability: bioavailability.clone(),
                        fixed: at.clone(),
                        random: random.clone(),
                        read,
                        trigger: trigger_state(plan, subject, rule, event, read)?,
                    },
                });
            }
            let mut value = value_source(plan, amount, value_of, at, random, dimension)?;
            let mut fraction = None;
            if let Some(bioavailability) = bioavailability {
                let factor = value_source(plan, bioavailability, value_of, at, random, dimension)?;
                if !(factor.value().is_finite() && factor.value() >= 0.0) {
                    return Err(refuse_subject(
                        subject,
                        &rule.id.0,
                        format!("bioavailability is {}", factor.value()),
                    ));
                }
                fraction = Some(factor.value());
                value = value.multiply(&factor);
            }
            if !(value.value().is_finite() && value.value() >= 0.0) {
                return Err(refuse_subject(
                    subject,
                    &rule.id.0,
                    format!("a generated dose of {}", value.value()),
                ));
            }
            Ok(GeneratedEffect::Dose {
                administration: *administration,
                index,
                amount: value,
                bioavailability: fraction,
            })
        }
    }
}

/// The compartment a generated instantaneous dose of `shape` lands in, by the component's own
/// route table.
fn landing(plan: &ExecutableModelPlan, shape: mantra_model::DoseShape) -> Result<usize> {
    use mantra_model::{CompiledComponent, DoseShape};
    match &plan.kernel {
        CompiledComponent::GenericOde(ode) => {
            match crate::ode::instantaneous_effect(ode, shape, ())? {
                crate::ode::OdeDoseEffect::Jump { index, .. } => Ok(index),
                _ => Err(MantraError::Unsupported(
                    "a generated dose into a transit input is not supported (issue #194)".into(),
                )),
            }
        }
        CompiledComponent::MatrixExponential(_) => {
            plan.kernel.route_table().admit(shape)?;
            crate::matrix_exponential::instantaneous_landing(plan, shape)
        }
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::MammillaryLinear(_) => {
            plan.kernel.route_table().admit(shape)?;
            if let (CompiledComponent::MammillaryLinear(kernel), true) =
                (&plan.kernel, shape == DoseShape::ExtravascularInstantaneous)
            {
                // The history of an absorption submodel follows the compartments (issue #332).
                if matches!(
                    kernel.dosing,
                    mantra_model::MammillaryDosing::Absorption { .. }
                ) {
                    return Ok(plan.kernel.compartment_names().len());
                }
            }
            match shape {
                DoseShape::IvBolus => Ok(0),
                // The first depot follows the disposition's compartments.
                DoseShape::ExtravascularInstantaneous => plan
                    .kernel
                    .compartment_names()
                    .iter()
                    .position(|name| name.starts_with("depot"))
                    .ok_or_else(|| crate::dose_route::rejection(&plan.kernel.route_table(), shape)),
                DoseShape::IvInfusion | DoseShape::ExtravascularFinite => Err(
                    crate::dose_route::rejection(&plan.kernel.route_table(), shape),
                ),
            }
        }
        CompiledComponent::TransitAbsorptionLinear(_) => {
            let table = plan.kernel.route_table();
            table.admit(shape)?;
            // The first absorption stage follows the disposition's compartments. A declared
            // intravenous route lands in central, a legacy declaration's bolus in the first
            // stage (issue #259).
            let first_stage = plan.kernel.compartment_names().len();
            match shape {
                DoseShape::IvBolus if table.origin == mantra_model::RouteOrigin::Declared => Ok(0),
                DoseShape::IvBolus | DoseShape::ExtravascularInstantaneous => Ok(first_stage),
                DoseShape::IvInfusion | DoseShape::ExtravascularFinite => {
                    Err(crate::dose_route::rejection(&table, shape))
                }
            }
        }
    }
}

/// Where the state an `at_trigger` value of `event` reads is captured (issue #326).
fn trigger_state<T: DualNumber>(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    rule: &CompiledRule,
    event: &GeneratedEvent<T>,
    read: StateRead,
) -> Result<TriggerState> {
    if read == StateRead::BeforeApplication {
        // Read where the event is applied; the trigger is not captured.
        return Ok(TriggerState::Start);
    }
    let refuse = |why: String| refuse_subject(subject, &rule.id.0, why);
    match event.trigger.kind.as_str() {
        "state_start" => Ok(TriggerState::Start),
        "record" => {
            let row = event
                .trigger
                .source_row
                .expect("a record trigger names its row");
            let record_time = subject
                .events
                .iter()
                .find(|record| record.source_row == row)
                .map_or(f64::NAN, |record| record.time);
            if record_time != event.trigger.time {
                return Err(refuse(format!(
                    "event {} reads the state at its trigger, the administration of the dose at \
                     source row {row}, which the model lags past its record; read it \
                     `before_application` (issue #326)",
                    event.ordinal
                )));
            }
            // The capture holds the state before every action at the record's instant, and after
            // the record's own where it acts.
            let own = subject
                .events
                .iter()
                .find(|record| record.source_row == row)
                .is_some_and(acts);
            if !own && record_read(subject, row, &rule.id.0)? == RecordRead::Acted {
                return Err(refuse(format!(
                    "event {} reads the state as the record at source row {row} leaves it, after \
                     another record's action at its instant; read it `before_application` \
                     (issue #326)",
                    event.ordinal
                )));
            }
            Ok(TriggerState::Row(row))
        }
        "event" => {
            let parent = event
                .trigger
                .parent
                .as_ref()
                .expect("an event trigger names its parent");
            let position = plan
                .model_events
                .rule(&SemanticId(parent.rule.clone()))
                .expect("a parent rule is declared")
                .position;
            let action = &plan.model_events.rules[position].events[parent.ordinal as usize].action;
            if action.may_be_immediate() {
                return Err(refuse(format!(
                    "event {} reads the state at its trigger, a {} event of rule {}, where the \
                     solve need not stop; read it `before_application` (issue #326)",
                    event.ordinal,
                    action.kind(),
                    parent.rule
                )));
            }
            Ok(TriggerState::Generated(
                position,
                parent.ordinal,
                parent.firing,
            ))
        }
        "threshold" => match &event.lazy {
            Some(LazySpec {
                base: LazyBase::Root { rule, firing },
                ..
            }) => Ok(TriggerState::Root(*rule, *firing)),
            _ => unreachable!("a threshold firing's events follow its crossing"),
        },
        other => unreachable!("trigger kind {other}"),
    }
}

// ---------------------------------------------------------------------------------------------
// The trace
// ---------------------------------------------------------------------------------------------

/// One generated event as the trace states it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GeneratedEventRecord {
    pub subject: String,
    pub time: f64,
    pub kind: String,
    pub rule: String,
    pub ordinal: u32,
    pub firing: u32,
    /// The position in the subject's total order of generated events.
    pub rank: usize,
    pub priority: i32,
    pub trigger: TriggerIdentity,
    pub status: GeneratedStatus,
    /// The partial derivatives of the event time with respect to the evaluation's parameter
    /// coordinates (first order), empty for a time that moves with none (written then as no
    /// field, and read back so; issue #399).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub time_gradient: Vec<f64>,
    /// True where the event follows a located threshold crossing: its time is the located value,
    /// and its derivatives are found inside a solve (they are not listed here).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub time_located: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub administration: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub amount: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bioavailability: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compartment: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compartments: Option<Vec<usize>>,
    /// The register a `set` changes and the value it sets (issue #326).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub register: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Which state a dose whose amount reads the state reads (`at_trigger` or
    /// `before_application`, issue #326); its amount is found in the solve and not listed here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_read: Option<String>,
    /// The amounts an `assign` gave its compartments, by name (issue #479).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assigned: Option<std::collections::BTreeMap<String, f64>>,
}

impl<T: DualNumber> GeneratedSchedule<T> {
    /// The trace of this schedule: one record per generated event in the total order.
    pub(crate) fn report(&self) -> Vec<GeneratedEventRecord> {
        self.events
            .iter()
            .enumerate()
            .map(|(rank, event)| {
                let mut record = GeneratedEventRecord {
                    subject: self.subject.clone(),
                    time: event.time.value(),
                    kind: "breakpoint".into(),
                    rule: event.rule_id.clone(),
                    ordinal: event.ordinal,
                    firing: event.firing,
                    rank,
                    priority: event.priority,
                    trigger: event.trigger.clone(),
                    status: event.status,
                    time_gradient: if event.lazy.is_none() && event.time.has_derivatives() {
                        event.time.gradient_vector()
                    } else {
                        Vec::new()
                    },
                    time_located: event.lazy.is_some(),
                    administration: None,
                    amount: None,
                    bioavailability: None,
                    compartment: None,
                    compartments: None,
                    register: None,
                    value: None,
                    state_read: None,
                    assigned: None,
                };
                match &event.effect {
                    GeneratedEffect::Dose {
                        administration,
                        index,
                        amount,
                        bioavailability,
                    } => {
                        record.kind = "dose".into();
                        record.administration = Some(
                            match administration {
                                DoseAdministration::Iv => "iv",
                                DoseAdministration::Extravascular => "extravascular",
                            }
                            .into(),
                        );
                        record.amount = Some(amount.value());
                        record.bioavailability = *bioavailability;
                        record.compartment = Some(*index);
                    }
                    GeneratedEffect::Reset { indices } => {
                        record.kind = "reset".into();
                        record.compartments = Some(indices.clone());
                    }
                    GeneratedEffect::StateDose {
                        administration,
                        index,
                        value,
                    } => {
                        record.kind = "dose".into();
                        record.administration = Some(
                            match administration {
                                DoseAdministration::Iv => "iv",
                                DoseAdministration::Extravascular => "extravascular",
                            }
                            .into(),
                        );
                        record.compartment = Some(*index);
                        record.state_read = Some(
                            match value.read {
                                StateRead::AtTrigger => "at_trigger",
                                StateRead::BeforeApplication => "before_application",
                            }
                            .into(),
                        );
                    }
                    GeneratedEffect::Set { register, value } => {
                        record.kind = "set".into();
                        record.register = Some(self.register_ids[*register].clone());
                        record.value = Some(*value);
                    }
                    GeneratedEffect::Breakpoint => {}
                }
                record
            })
            .collect()
    }
}

/// The schema tag of [`ModelEventTrace`].
pub const MODEL_EVENT_TRACE_SCHEMA: &str = "mantra.model-event-trace/v1alpha1";

/// What one subject's generated schedule was.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SubjectModelEvents {
    pub subject: String,
    /// The class of a population mixture this schedule is the subject's in (issue #512).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_class: Option<String>,
    /// `resolved`, or `refused` with the reason in `refusal`: a refused subject stays in every
    /// denominator.
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
    /// The random effects the schedule was resolved at.
    pub random_effects: Vec<f64>,
    pub emitted: usize,
    pub applied: usize,
    pub beyond_horizon: usize,
    /// The events a condition cancelled before they were due (issue #479).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cancelled: usize,
    pub events: Vec<GeneratedEventRecord>,
    /// Every guarded firing's decision (issue #326), in rule order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub guards: Vec<GuardRecord>,
    /// Every located threshold crossing (issue #326), in rule order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub crossings: Vec<CrossingRecord>,
    /// The smallest transversality of a crossing and the smallest decisive margin of a guard:
    /// how far the subject's decisions are from the refusal bands (issue #326).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_transversality: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_guard_margin: Option<f64>,
}

/// What the trace reads of one subject's rules, whichever kind they are.
struct Traced {
    events: Vec<GeneratedEventRecord>,
    roots: Vec<LocatedRoot>,
    guards: Vec<GuardRecord>,
}

impl Traced {
    fn of<T: DualNumber>(schedule: GeneratedSchedule<T>) -> Self {
        Self {
            events: schedule.report(),
            roots: schedule.roots,
            guards: schedule.guards,
        }
    }
}

/// The declared rules, in order, as the trace names them.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TracedRule {
    pub id: String,
    pub position: usize,
    pub priority: i32,
    pub trigger: String,
    pub events: usize,
}

/// Counts over the population, failed subjects included; a subject of a population mixture counts
/// once for each class it can be in.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelEventCounts {
    pub subjects: usize,
    pub resolved: usize,
    pub refused: usize,
    pub emitted: usize,
    pub applied: usize,
    pub beyond_horizon: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cancelled: usize,
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

/// The generated schedule of every subject of a population (issue #194): which events the model
/// rules emitted, at what times, in which total order, from which triggers.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ModelEventTrace {
    pub schema: String,
    /// The coordinates `time_gradient` is a derivative with respect to, in order.
    pub coordinates: Vec<String>,
    pub rules: Vec<TracedRule>,
    pub subjects: Vec<SubjectModelEvents>,
    pub counts: ModelEventCounts,
    /// The fit whose estimates the schedule was resolved at (its digest, bundle and objective's
    /// name), when it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<serde_json::Value>,
}

/// A subject whose model-event decisions differ between two traces of the same population
/// (issue #326, decision gate 6): which rules' crossings, guard outcomes or applied events differ.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DecisionDifference {
    pub subject: String,
    /// The class of a population mixture the decisions were made in (issue #512).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture_class: Option<String>,
    /// The rules whose decisions differ, by id.
    pub rules: Vec<String>,
    pub crossings: [usize; 2],
    pub applied: [usize; 2],
}

/// The events the rules generated in the run a result is of (issue #194): a [`ModelEventTrace`]'s
/// counts, without its events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelEventSummary {
    /// Whose fixed effects the events were resolved at.
    pub evaluated_at: String,
    /// The random effects they were resolved at.
    pub random_effects: String,
    #[serde(default)]
    pub objective_name: Option<String>,
    pub counts: ModelEventCounts,
    /// The smallest crossing transversality and decisive guard margin over the subjects: how far
    /// the decisions at this point are from the refusal bands (issue #326).
    #[serde(default)]
    pub min_transversality: Option<f64>,
    #[serde(default)]
    pub min_guard_margin: Option<f64>,
    pub subjects: Vec<SubjectModelEventSummary>,
    /// At which random effects a law that linearizes made its decisions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decisions: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_differences: Option<Vec<DecisionDifference>>,
}

/// One subject of a [`ModelEventSummary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectModelEventSummary {
    pub subject: String,
    /// `resolved`, or `refused` with the reason in `refusal`.
    pub status: String,
    #[serde(default)]
    pub refusal: Option<String>,
    pub emitted: usize,
    pub applied: usize,
    pub beyond_horizon: usize,
    #[serde(default)]
    pub min_transversality: Option<f64>,
    #[serde(default)]
    pub min_guard_margin: Option<f64>,
}

impl ModelEventTrace {
    /// The trace's counts, resolved at `evaluated_at` and `random_effects`.
    pub fn summary(
        &self,
        evaluated_at: &str,
        random_effects: &str,
        objective_name: Option<String>,
    ) -> ModelEventSummary {
        let least = |of: fn(&SubjectModelEvents) -> Option<f64>| {
            self.subjects.iter().filter_map(of).reduce(f64::min)
        };
        ModelEventSummary {
            evaluated_at: evaluated_at.into(),
            random_effects: random_effects.into(),
            objective_name,
            counts: self.counts.clone(),
            min_transversality: least(|subject| subject.min_transversality),
            min_guard_margin: least(|subject| subject.min_guard_margin),
            subjects: self
                .subjects
                .iter()
                .map(|subject| SubjectModelEventSummary {
                    subject: subject.subject.clone(),
                    status: subject.status.clone(),
                    refusal: subject.refusal.clone(),
                    emitted: subject.emitted,
                    applied: subject.applied,
                    beyond_horizon: subject.beyond_horizon,
                    min_transversality: subject.min_transversality,
                    min_guard_margin: subject.min_guard_margin,
                })
                .collect(),
            decisions: None,
            decision_differences: None,
        }
    }
}

/// The subjects whose decisions differ between `first` and `second` (traces of one population):
/// a different number of crossings of a rule, a different guard outcome at a firing, or a
/// different set of applied events. A subject refused in either trace is not compared.
pub fn decision_differences(
    first: &ModelEventTrace,
    second: &ModelEventTrace,
) -> Vec<DecisionDifference> {
    let crossings = |subject: &SubjectModelEvents| -> BTreeMap<String, usize> {
        let mut out = BTreeMap::new();
        for crossing in &subject.crossings {
            *out.entry(crossing.rule.clone()).or_insert(0) += 1;
        }
        out
    };
    let guards = |subject: &SubjectModelEvents| -> BTreeMap<String, Vec<String>> {
        let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for guard in &subject.guards {
            out.entry(guard.rule.clone())
                .or_default()
                .push(format!("{}", guard.outcome));
        }
        out
    };
    let applied = |subject: &SubjectModelEvents| -> BTreeMap<String, Vec<(u32, u32)>> {
        let mut out: BTreeMap<String, Vec<(u32, u32)>> = BTreeMap::new();
        for event in &subject.events {
            if event.status == GeneratedStatus::Applied {
                out.entry(event.rule.clone())
                    .or_default()
                    .push((event.ordinal, event.firing));
            }
        }
        out
    };
    let mut out = Vec::new();
    for (a, b) in first.subjects.iter().zip(&second.subjects) {
        if a.subject != b.subject
            || a.mixture_class != b.mixture_class
            || a.refusal.is_some()
            || b.refusal.is_some()
        {
            continue;
        }
        let (ca, cb) = (crossings(a), crossings(b));
        let (ga, gb) = (guards(a), guards(b));
        let (aa, ab) = (applied(a), applied(b));
        let mut rules: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for key in ca.keys().chain(cb.keys()) {
            if ca.get(key) != cb.get(key) {
                rules.insert(key.clone());
            }
        }
        for key in ga.keys().chain(gb.keys()) {
            if ga.get(key) != gb.get(key) {
                rules.insert(key.clone());
            }
        }
        for key in aa.keys().chain(ab.keys()) {
            if aa.get(key) != ab.get(key) {
                rules.insert(key.clone());
            }
        }
        if !rules.is_empty() {
            out.push(DecisionDifference {
                subject: a.subject.clone(),
                mixture_class: a.mixture_class.clone(),
                rules: rules.into_iter().collect(),
                crossings: [a.crossings.len(), b.crossings.len()],
                applied: [a.applied, b.applied],
            });
        }
    }
    out
}

/// Resolves every subject's generated schedule at the plan's parameter values and the random
/// effects `random_effects` names by subject (zero where absent). A subject whose schedule is
/// refused is kept, with the refusal.
///
/// A subject of a population mixture has a schedule in each class it can be in, and is listed once
/// for each (a FREM model's recorded cell alone); [`trace_population_by_class`] takes its effects
/// class by class.
pub fn trace_population(
    plan: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    random_effects: &BTreeMap<String, Vec<f64>>,
) -> Result<ModelEventTrace> {
    trace_population_by_class(plan, population, &|subject, _| {
        random_effects.get(subject).cloned()
    })
}

/// A subject's random effects in a class of a population mixture, by their ids; `None` where there
/// are none to give, which is every effect at zero.
pub type EffectsByClass<'a> = dyn Fn(&str, Option<&str>) -> Option<Vec<f64>> + 'a;

/// [`trace_population`] at the effects `random_effects` gives a subject in a class of a population
/// mixture, by the class's id (`None` for a model without one): a subject's conditional mode is a
/// different one in each class.
pub fn trace_population_by_class(
    plan: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    random_effects: &EffectsByClass<'_>,
) -> Result<ModelEventTrace> {
    let mut coordinates: Vec<(usize, String)> = plan
        .coordinate_index()
        .into_iter()
        .map(|(id, index)| (index, id.0))
        .collect();
    coordinates.sort();
    let rules = plan
        .model_events
        .rules
        .iter()
        .map(|rule| TracedRule {
            id: rule.id.0.clone(),
            position: rule.position,
            priority: rule.priority,
            trigger: match &rule.trigger {
                CompiledTrigger::StateStart => "state_start".into(),
                CompiledTrigger::Record { .. } => "record".into(),
                CompiledTrigger::Event { .. } => "event".into(),
                CompiledTrigger::Threshold { .. } => "threshold".into(),
            },
            events: rule.events.len(),
        })
        .chain(plan.model_events.conditions.iter().map(|rule| TracedRule {
            id: rule.id.0.clone(),
            position: rule.position,
            priority: 0,
            trigger: "condition".into(),
            events: 1,
        }))
        .collect();
    let mut counts = ModelEventCounts::default();
    let mut subjects = Vec::new();
    // One plan for each class, each subject with every class it can be in.
    let classes: Vec<(&str, ExecutableModelPlan)> = match &plan.population_mixture {
        Some(mixture) => mixture
            .classes
            .iter()
            .map(|class| Ok((class.id.0.as_str(), crate::bind_mixture_class(plan, class)?)))
            .collect::<Result<_>>()?,
        None => Vec::new(),
    };
    let mut entries: Vec<(&SubjectEvents, Option<&str>, &ExecutableModelPlan)> = Vec::new();
    for subject in &population.subjects {
        if classes.is_empty() {
            entries.push((subject, None, plan));
        }
        for class in crate::frem::admissible_classes(plan, subject)? {
            let (id, bound) = &classes[class];
            entries.push((subject, Some(id), bound));
        }
    }
    for (subject, class, plan) in entries {
        let eta = random_effects(&subject.subject.0, class)
            .unwrap_or_else(|| vec![0.0; plan.eta_dimension()]);
        counts.subjects += 1;
        let class = class.map(str::to_string);
        let resolved =
            crate::covariates::bind_subject_covariates(plan, subject).and_then(|bound| {
                let bound_plan = bound.as_ref().unwrap_or(plan);
                // An `iov_lumped` effect acts in its own occasion group alone (issue #332).
                if !bound_plan.iov_lumped.is_empty() {
                    return crate::iov_lumped::generated_schedule(bound_plan, subject, &eta)
                        .map(Traced::of);
                }
                let (fixed, mut random) = crate::ode::seed_fixed_and_random(bound_plan, &eta);
                // An occasion-, period- or group-level effect is at zero (issue #326): the trace
                // lists the subject-level effects it was given and no other.
                let width = random
                    .values()
                    .chain(fixed.values())
                    .next()
                    .map_or(0, DualNumber::dimension);
                for block in &bound_plan.model.random_effects {
                    for effect in &block.effects {
                        random
                            .entry(effect.clone())
                            .or_insert_with(|| mantra_model::ForwardValue::constant(0.0, width));
                    }
                }
                let solver = mantra_model::GenericOdeSolverPolicy::default();
                if !bound_plan.model_events.conditions.is_empty() {
                    // What a condition does is found on the trajectory (issue #479).
                    let decided = crate::condition_events::resolve(
                        bound_plan, subject, &fixed, &random, solver,
                    )?;
                    return Ok(Traced {
                        events: crate::condition_events::report(bound_plan, subject, &decided),
                        roots: Vec::new(),
                        guards: Vec::new(),
                    });
                }
                resolve_schedule(bound_plan, subject, &fixed, &random, solver).map(Traced::of)
            });
        match resolved {
            Ok(schedule) => {
                let events = schedule.events;
                let count = |status| events.iter().filter(|e| e.status == status).count();
                let applied = count(GeneratedStatus::Applied);
                let cancelled = count(GeneratedStatus::Cancelled);
                let beyond_horizon = count(GeneratedStatus::BeyondHorizon);
                counts.resolved += 1;
                counts.emitted += events.len();
                counts.applied += applied;
                counts.beyond_horizon += beyond_horizon;
                counts.cancelled += cancelled;
                subjects.push(SubjectModelEvents {
                    subject: subject.subject.0.clone(),
                    mixture_class: class,
                    status: "resolved".into(),
                    refusal: None,
                    random_effects: eta,
                    emitted: events.len(),
                    applied,
                    beyond_horizon,
                    cancelled,
                    events,
                    min_transversality: schedule
                        .roots
                        .iter()
                        .filter_map(|root| root.transversality)
                        .reduce(f64::min),
                    min_guard_margin: schedule
                        .guards
                        .iter()
                        .filter_map(|guard| guard.margin)
                        .reduce(f64::min),
                    crossings: schedule
                        .roots
                        .iter()
                        .map(|root| CrossingRecord {
                            rule: plan.model_events.rules[root.rule].id.0.clone(),
                            time: root.time,
                            transversality: root.transversality,
                            status: root.status,
                        })
                        .collect(),
                    guards: schedule.guards,
                });
            }
            Err(error) => {
                counts.refused += 1;
                subjects.push(SubjectModelEvents {
                    subject: subject.subject.0.clone(),
                    mixture_class: class,
                    status: "refused".into(),
                    refusal: Some(error.to_string()),
                    random_effects: eta,
                    emitted: 0,
                    applied: 0,
                    beyond_horizon: 0,
                    cancelled: 0,
                    events: Vec::new(),
                    guards: Vec::new(),
                    crossings: Vec::new(),
                    min_transversality: None,
                    min_guard_margin: None,
                });
            }
        }
    }
    Ok(ModelEventTrace {
        schema: MODEL_EVENT_TRACE_SCHEMA.into(),
        coordinates: coordinates.into_iter().map(|(_, id)| id).collect(),
        rules,
        subjects,
        counts,
        fit: None,
    })
}
