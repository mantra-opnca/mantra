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
    CompiledModelEvent, CompiledRule, CompiledTrigger, DelaySource, EventValueSource,
    ModelEventAction, RecordSelect, RecordSelectName, RuleLifecycle,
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
    /// Returns the compartments `indices` to their declared starting amounts.
    Reset { indices: Vec<usize> },
    /// A stop of the solver, with no change to the state.
    Breakpoint,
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
    /// After the subject's last record: traced, applied to nothing.
    BeyondHorizon,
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
    /// The source row of the record at the root of this event's trigger chain (`None` for the
    /// state start): whose occasion and period the event's parameters are read in.
    pub root_row: Option<usize>,
    /// For an event whose time depends on a located threshold crossing: what its time is measured
    /// from. Its `time` carries the located value only; the exact derivatives are found when the
    /// solve reaches the crossing (stage 4).
    pub lazy: Option<LazySpec<T>>,
    pub status: GeneratedStatus,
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
}

/// One subject's generated events, in the total order.
#[derive(Debug, Clone)]
pub(crate) struct GeneratedSchedule<T> {
    pub subject: String,
    pub events: Vec<GeneratedEvent<T>>,
    /// The located threshold crossings, in rule order.
    pub roots: Vec<LocatedRoot>,
}

/// The firing of a rule: the instant it was triggered at and where that came from.
struct Firing<T> {
    time: T,
    identity: TriggerIdentity,
    root_row: Option<usize>,
    /// Set where the firing's time is a located crossing, or follows one.
    lazy: Option<LazyBase>,
    /// Whether the firing is a threshold's crossing (or, in a nested solve, its marker): an event
    /// of such a rule may be at the crossing itself.
    at_crossing: bool,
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
/// `random_at(Some(row))` is the map in force at the record of source row `row` (its occasion and
/// period under an occasion-level plan), `random_at(None)` the one at the state start. A firing
/// triggered by an earlier generated event reads the map of the firing at the root of its chain, so
/// a chain is evaluated under one occasion's parameters (issue #194, stage 3).
pub(crate) fn resolve_schedule_in<T: DualNumber>(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random_at: &dyn Fn(Option<usize>) -> BTreeMap<SemanticId, T>,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<GeneratedSchedule<T>> {
    let rules = &plan.model_events.rules;
    let initial_random = random_at(None);
    let dimension = fixed
        .values()
        .chain(initial_random.values())
        .next()
        .map_or(0, DualNumber::dimension);
    // A runtime probe reads the state and is no record of the subject: it neither bounds the
    // horizon nor ties with an event.
    let last = subject
        .events
        .iter()
        .filter(|record| !is_runtime_record(record))
        .map(|record| record.time)
        .fold(f64::NEG_INFINITY, f64::max);
    let start = subject.state_start();
    let mantra_model::CompiledComponent::GenericOde(ode) = &plan.kernel else {
        return Err(MantraError::Unsupported(
            "model events execute on a generic_ode component only (issue #194)".into(),
        ));
    };
    let no_state = BTreeMap::new();
    // The crossings of every threshold rule, located on the subject's flow (stage 4): values only;
    // the derivatives of each are found when the solve reaches it.
    let located: Vec<Vec<f64>> = if rules
        .iter()
        .any(|rule| matches!(rule.trigger, CompiledTrigger::Threshold { .. }))
    {
        let constants =
            |map: &BTreeMap<SemanticId, T>| -> BTreeMap<SemanticId, mantra_model::ForwardValue> {
                map.iter()
                    .map(|(id, value)| {
                        (
                            id.clone(),
                            mantra_model::ForwardValue::constant(value.value(), 0),
                        )
                    })
                    .collect()
            };
        crate::model_events_detect::locate_thresholds(
            plan,
            subject,
            &constants(fixed),
            &constants(&initial_random),
            solver,
        )?
        .0
    } else {
        Vec::new()
    };
    let mut roots: Vec<LocatedRoot> = Vec::new();
    let mut generated: Vec<GeneratedEvent<T>> = Vec::new();
    // The firings each rule's events cause, by rule position, for a rule triggered by an event.
    let mut emitted: Vec<Vec<GeneratedEvent<T>>> = Vec::new();
    for rule in rules {
        let firings = firings_of(
            plan, subject, rule, &emitted, &located, fixed, random_at, dimension, start,
        )?;
        for firing in firings.iter() {
            if matches!(firing.lazy, Some(LazyBase::Root { .. })) {
                roots.push(LocatedRoot {
                    rule: rule.position,
                    time: firing.time.value(),
                    status: if firing.time.value() > last {
                        GeneratedStatus::BeyondHorizon
                    } else {
                        GeneratedStatus::Applied
                    },
                });
            }
        }
        let mut mine: Vec<GeneratedEvent<T>> = Vec::new();
        for (firing_index, firing) in firings.iter().enumerate() {
            let random = random_at(firing.root_row);
            let value_of = |id: &SemanticId| -> Result<T> {
                plan.evaluate_individual_with_state(id, fixed, &random, &no_state)
            };
            for spec in &rule.events {
                let delay = delay_of(rule, spec, &value_of, dimension, subject)?;
                let time = firing.time.add(&delay);
                let at_crossing = firing.at_crossing && time.value() == firing.time.value();
                if !time.value().is_finite()
                    || (time.value() <= firing.time.value() && !at_crossing)
                {
                    return Err(refuse_subject(
                        subject,
                        &rule.id.0,
                        format!(
                            "event {} evaluates to a delay of {} after its trigger at {}: a \
                             generated event is strictly after its trigger",
                            spec.ordinal,
                            time.value() - firing.time.value(),
                            firing.time.value()
                        ),
                    ));
                }
                let effect = effect_of(plan, ode, rule, spec, &value_of, dimension, subject)?;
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
                    effect,
                    trigger: firing.identity.clone(),
                    root_row: firing.root_row,
                    lazy: firing.lazy.clone().map(|base| LazySpec {
                        base,
                        delay: delay.clone(),
                    }),
                    status,
                });
            }
        }
        generated.extend(mine.iter().cloned());
        emitted.push(mine);
    }
    let supplied = supplied_instants(plan, subject)?;
    // Total order.
    generated.sort_by(|a, b| {
        a.time
            .value()
            .total_cmp(&b.time.value())
            .then(a.priority.cmp(&b.priority))
            .then(a.rule.cmp(&b.rule))
            .then(a.ordinal.cmp(&b.ordinal))
            .then(a.firing.cmp(&b.firing))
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
        if a.time.value() == b.time.value() && a.rule != b.rule && a.priority == b.priority {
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
    Ok(GeneratedSchedule {
        subject: subject.subject.0.clone(),
        events: generated,
        roots,
    })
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
    random_at: &dyn Fn(Option<usize>) -> BTreeMap<SemanticId, T>,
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
                    &random_at(Some(record.source_row)),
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
    random_at: &dyn Fn(Option<usize>) -> BTreeMap<SemanticId, T>,
    dimension: usize,
    start: f64,
) -> Result<Vec<Firing<T>>> {
    match &rule.trigger {
        CompiledTrigger::StateStart => Ok(vec![Firing {
            time: T::constant(start, dimension),
            identity: TriggerIdentity {
                kind: "state_start".into(),
                source_row: None,
                time: start,
                parent: None,
            },
            root_row: None,
            lazy: None,
            at_crossing: false,
        }]),
        CompiledTrigger::Threshold { .. } => {
            let mut times = located.get(rule.position).cloned().unwrap_or_default();
            if rule.lifecycle == RuleLifecycle::Once {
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
                    root_row: None,
                    lazy: Some(LazyBase::Root {
                        rule: rule.position,
                        firing: k,
                    }),
                    at_crossing: true,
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
            if rule.lifecycle == RuleLifecycle::Once {
                matches.truncate(1);
            }
            Ok(matches
                .into_iter()
                .map(|(time, row)| Firing {
                    identity: TriggerIdentity {
                        kind: "record".into(),
                        source_row: row,
                        time: time.value(),
                        parent: None,
                    },
                    time,
                    root_row: row,
                    lazy: None,
                    // A threshold's marker in a nested solve stands for the crossing itself.
                    at_crossing: matches!(
                        anchor,
                        TimeAnchor::Marker { series }
                            if series.starts_with(crate::model_events_detect::MARKER_PREFIX)
                    ),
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
                    root_row: event.root_row,
                    lazy: event.lazy.as_ref().map(|_| LazyBase::Event {
                        rule: event.rule,
                        ordinal: event.ordinal,
                        firing: event.firing,
                    }),
                    at_crossing: false,
                })
                .collect();
            if rule.lifecycle == RuleLifecycle::Once {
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
    source: &EventValueSource,
    value_of: &dyn Fn(&SemanticId) -> Result<T>,
    dimension: usize,
) -> Result<T> {
    match source {
        EventValueSource::Literal { value } => Ok(T::constant(*value, dimension)),
        EventValueSource::Individual { id } => value_of(id),
    }
}

/// What the event does, in the component's own addressing: the landing compartment of a dose, the
/// compartments a reset returns to their starting amounts.
fn effect_of<T: DualNumber>(
    plan: &ExecutableModelPlan,
    ode: &mantra_model::CompiledOdeComponent,
    rule: &CompiledRule,
    spec: &CompiledModelEvent,
    value_of: &dyn Fn(&SemanticId) -> Result<T>,
    dimension: usize,
    subject: &SubjectEvents,
) -> Result<GeneratedEffect<T>> {
    match &spec.action {
        ModelEventAction::Breakpoint => Ok(GeneratedEffect::Breakpoint),
        ModelEventAction::Reset { compartments } => {
            let named: Vec<String> = match compartments {
                mantra_model::clocks::ResetCompartments::Every(_) => Vec::new(),
                mantra_model::clocks::ResetCompartments::Named(names) => {
                    names.iter().map(|id| id.0.clone()).collect()
                }
            };
            let indices = crate::initial_state::reset_indices(plan, &named)?
                .into_iter()
                .filter(|index| *index < ode.compartments.len() - ode.quadratures)
                .collect();
            Ok(GeneratedEffect::Reset { indices })
        }
        ModelEventAction::Dose {
            administration,
            amount,
            bioavailability,
        } => {
            let mut value = value_source(amount, value_of, dimension)?;
            let mut fraction = None;
            if let Some(bioavailability) = bioavailability {
                let factor = value_source(bioavailability, value_of, dimension)?;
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
            let shape = match administration {
                DoseAdministration::Iv => mantra_model::DoseShape::IvBolus,
                DoseAdministration::Extravascular => {
                    mantra_model::DoseShape::ExtravascularInstantaneous
                }
            };
            match crate::ode::instantaneous_effect(ode, shape, value)? {
                crate::ode::OdeDoseEffect::Jump { index, amount } => Ok(GeneratedEffect::Dose {
                    administration: *administration,
                    index,
                    amount,
                    bioavailability: fraction,
                }),
                _ => Err(MantraError::Unsupported(
                    "a generated dose into a transit input is not supported (issue #194)".into(),
                )),
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The trace
// ---------------------------------------------------------------------------------------------

/// One generated event as the trace states it.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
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
    /// coordinates (first order), empty for a time that moves with none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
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
    pub events: Vec<GeneratedEventRecord>,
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

/// Counts over the population, failed subjects included.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ModelEventCounts {
    pub subjects: usize,
    pub resolved: usize,
    pub refused: usize,
    pub emitted: usize,
    pub applied: usize,
    pub beyond_horizon: usize,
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

/// Resolves every subject's generated schedule at the plan's parameter values and the random
/// effects `random_effects` names by subject (zero where absent). A subject whose schedule is
/// refused is kept, with the refusal.
pub fn trace_population(
    plan: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    random_effects: &BTreeMap<String, Vec<f64>>,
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
        .collect();
    let mut counts = ModelEventCounts::default();
    let mut subjects = Vec::new();
    for subject in &population.subjects {
        let eta = random_effects
            .get(&subject.subject.0)
            .cloned()
            .unwrap_or_else(|| vec![0.0; plan.eta_dimension()]);
        counts.subjects += 1;
        let resolved =
            crate::covariates::bind_subject_covariates(plan, subject).and_then(|bound| {
                let bound_plan = bound.as_ref().unwrap_or(plan);
                let (fixed, random) = crate::ode::seed_fixed_and_random(bound_plan, &eta);
                resolve_schedule(
                    bound_plan,
                    subject,
                    &fixed,
                    &random,
                    mantra_model::GenericOdeSolverPolicy::default(),
                )
            });
        match resolved {
            Ok(schedule) => {
                let events = schedule.report();
                let applied = events
                    .iter()
                    .filter(|e| e.status == GeneratedStatus::Applied)
                    .count();
                counts.resolved += 1;
                counts.emitted += events.len();
                counts.applied += applied;
                counts.beyond_horizon += events.len() - applied;
                subjects.push(SubjectModelEvents {
                    subject: subject.subject.0.clone(),
                    status: "resolved".into(),
                    refusal: None,
                    random_effects: eta,
                    emitted: events.len(),
                    applied,
                    beyond_horizon: events.len() - applied,
                    events,
                });
            }
            Err(error) => {
                counts.refused += 1;
                subjects.push(SubjectModelEvents {
                    subject: subject.subject.0.clone(),
                    status: "refused".into(),
                    refusal: Some(error.to_string()),
                    random_effects: eta,
                    emitted: 0,
                    applied: 0,
                    beyond_horizon: 0,
                    events: Vec::new(),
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
