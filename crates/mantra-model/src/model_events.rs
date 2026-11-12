//! Model-triggered events (issue #194): rules the model declares that emit breakpoints, finite
//! batches of future doses and named state resets at times the model computes.
//!
//! A rule is part of the model, never of the data. It names a trigger, and a finite ordered list of
//! events each at a delay after that trigger:
//!
//! - **`state_start`**: the subject's state start;
//! - **`record`**: an occurrence of a supplied record (a dose, marker, reset, infusion boundary),
//!   selected exactly as a #303 anchored clock selects one (`first`, the `index`th, or `each`);
//! - **`event`**: a previous generated event of another rule (`rule`, `ordinal`), under a declared
//!   causal order and finite termination (a rule may only name an earlier rule).
//!
//! A generated event is a separate origin from a supplied record: it is never given a source row,
//! and the supplied event document is never changed. Its place among every other event is the total
//! order `(time, priority, rule position, ordinal)`; a tie with a supplied record, or between two
//! rules at one priority, is refused by name rather than ordered by accident (`docs/model-events.md`).

use mantra_types::{SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::clocks::{AnchorSelect, ResetCompartments, TimeAnchor};

/// One declared rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelEventRule {
    pub id: SemanticId,
    pub trigger: ModelEventTrigger,
    /// The events one firing emits, in declared order (a ordinal is the position in this list).
    pub events: Vec<ModelEventSpec>,
    /// Breaks a tie between rules at one time: the smaller applies first. Two rules at one time and
    /// one priority are refused for the subject.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i32>,
    /// When the rule fires. Omitted means once per matching trigger occurrence (`per_anchor`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lifecycle: Option<RuleLifecycle>,
}

/// How often a rule fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RuleLifecycle {
    /// At the first matching occurrence only.
    Once,
    /// At every matching occurrence of the trigger (the default): each record `select: each`
    /// matches, and each firing of the parent event.
    PerAnchor,
}

/// What starts a rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelEventTrigger {
    StateStart,
    Record {
        anchor: TimeAnchor,
        select: RecordSelect,
    },
    /// Event `ordinal` of an earlier rule.
    Event {
        rule: SemanticId,
        ordinal: u32,
    },
    /// The crossings of `threshold` by a function of the compartment amounts (issue #194, stage 4):
    /// each time `expression` reaches it in `direction`, located on the flow by root finding, never
    /// sampled at a solver step. After a firing the rule is disarmed until `expression` has moved
    /// back past the threshold by `hysteresis`. A tangential crossing (the function touching the
    /// threshold, or crossing with a vanishing rate) is refused by name.
    Threshold {
        expression: Box<crate::Expression>,
        threshold: EventValueSource,
        direction: CrossingDirection,
        /// How far back past the threshold the function must move before the rule rearms
        /// (default 0: it rearms as soon as it is back on the near side).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hysteresis: Option<f64>,
    },
}

/// Which way a threshold is crossed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CrossingDirection {
    /// From below to above.
    Rising,
    /// From above to below.
    Falling,
}

/// Which occurrences of a record anchor trigger a rule: the first, the `index`th (from 1), or each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum RecordSelect {
    Named(RecordSelectName),
    Index { index: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RecordSelectName {
    First,
    Each,
}

impl RecordSelect {
    /// The #303 selector that finds a fixed occurrence, or `None` for `each`.
    pub fn as_anchor_select(self) -> Option<AnchorSelect> {
        match self {
            Self::Named(RecordSelectName::First) => {
                Some(AnchorSelect::Named(crate::clocks::AnchorSelectName::First))
            }
            Self::Named(RecordSelectName::Each) => None,
            Self::Index { index } => Some(AnchorSelect::Index { index }),
        }
    }
}

/// One emitted event: a delay after the trigger and what happens there.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelEventSpec {
    pub delay: DelaySource,
    pub unit: Unit,
    pub action: ModelEventAction,
    /// How many copies at `delay`, `2 * delay` ... when the batch is a regular series
    /// (`repeat` times, the spacing `interval` after the first). Expanded at compile time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat: Option<RepeatSpec>,
}

/// A regular series: `count` events, the `k`th at `delay + k * interval` (`k` from 0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RepeatSpec {
    pub count: u32,
    pub interval: DelaySource,
}

/// A delay: a literal in the spec's unit, or an individual parameter in that unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum DelaySource {
    Literal { value: f64 },
    Individual { id: SemanticId },
}

/// A value an emitted dose or reset reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventValueSource {
    Literal { value: f64 },
    Individual { id: SemanticId },
}

/// What an emitted event does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelEventAction {
    /// An instantaneous dose into the model's declared dose compartment.
    Dose {
        administration: mantra_types::DoseAdministration,
        amount: EventValueSource,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bioavailability: Option<EventValueSource>,
    },
    /// Returns compartments to their declared starting amounts.
    Reset { compartments: ResetCompartments },
    /// A stop of the solver where the model's piecewise dynamics are reevaluated, with no dose, no
    /// reset and no likelihood row.
    Breakpoint,
}

impl ModelEventAction {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Dose { .. } => "dose",
            Self::Reset { .. } => "reset",
            Self::Breakpoint => "breakpoint",
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Compilation
// ---------------------------------------------------------------------------------------------

use std::collections::BTreeMap;

use mantra_types::unit_definitions::ResolvedUnitDefinitions;
use mantra_types::{DoseAdministration, MantraError, Result};

use crate::routes::DoseShape;
use crate::{CompiledComponent, ExecutableModelPlan};

/// The most events one rule may emit after its `repeat` series are expanded: a finite batch is a
/// bounded one, so a typo in a count cannot allocate without limit.
pub const MAX_EVENTS_PER_RULE: usize = 10_000;

/// One term of a delay: `coefficient * source`, summed. A plain delay is one term of coefficient
/// one; the `k`th member of a `repeat` series is `delay + k * interval`.
#[derive(Debug, Clone, PartialEq)]
pub struct DelayTerm {
    pub coefficient: f64,
    pub source: DelaySource,
}

/// One emitted event after expansion.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledModelEvent {
    /// The position among the rule's expanded events: what `trigger: {kind: event}` names.
    pub ordinal: u32,
    pub delay: Vec<DelayTerm>,
    pub action: ModelEventAction,
}

/// A rule's trigger with an `event` parent resolved to the parent rule's position.
#[derive(Debug, Clone, PartialEq)]
pub enum CompiledTrigger {
    StateStart,
    Record {
        anchor: TimeAnchor,
        select: RecordSelect,
    },
    Event {
        rule: usize,
        ordinal: u32,
    },
    Threshold {
        expression: crate::Expression,
        threshold: EventValueSource,
        direction: CrossingDirection,
        hysteresis: f64,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledRule {
    pub id: SemanticId,
    /// The rule's position in declaration order: the third key of the total order.
    pub position: usize,
    pub trigger: CompiledTrigger,
    pub priority: i32,
    pub lifecycle: RuleLifecycle,
    pub events: Vec<CompiledModelEvent>,
}

/// The compiled model events of a plan (issue #194). Empty for every model that declares none.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CompiledModelEvents {
    pub rules: Vec<CompiledRule>,
    /// The distinct units the delays are declared in, each to be checked equal to the events' time
    /// unit in scale wherever the plan meets an event document.
    pub units: Vec<Unit>,
}

impl CompiledModelEvents {
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    pub fn rule(&self, id: &SemanticId) -> Option<&CompiledRule> {
        self.rules.iter().find(|rule| rule.id == *id)
    }
}

fn refuse(rule: &SemanticId, why: impl std::fmt::Display) -> MantraError {
    MantraError::Validation(format!("model event rule {}: {why} (issue #194)", rule.0))
}

/// Every kernel that executes model-triggered events. Everything else refuses a declared rule by
/// name (the generated schedule is fed to the generic ODE event loops only in this increment).
pub fn model_events_supported(kernel: &CompiledComponent) -> bool {
    matches!(kernel, CompiledComponent::GenericOde(_))
}

fn kernel_name(kernel: &CompiledComponent) -> &'static str {
    match kernel {
        CompiledComponent::OneCompartmentLinear(_) => "one_compartment_linear",
        CompiledComponent::MammillaryLinear(_) => "mammillary_linear",
        CompiledComponent::OneCompartmentMichaelisMenten(_) => "one_compartment_michaelis_menten",
        CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
            "one_compartment_zero_order_elimination"
        }
        CompiledComponent::TransitAbsorptionLinear(_) => "transit_absorption_linear",
        CompiledComponent::MatrixExponential(_) => "matrix_exponential",
        CompiledComponent::GenericOde(_) => "generic_ode",
    }
}

/// Compiles and validates the plan's `model_events`. Called once the plan's kernel and structure
/// are known; every refusal names the rule and says what is supported instead.
pub fn compile(plan: &ExecutableModelPlan) -> Result<CompiledModelEvents> {
    let rules = &plan.model.model_events;
    if rules.is_empty() {
        return Ok(CompiledModelEvents::default());
    }
    let first = &rules[0].id;
    if !model_events_supported(&plan.kernel) {
        return Err(refuse(
            first,
            format!(
                "the component is a {}, but model-triggered events run on a generic_ode component \
                 only; every other kernel is refused rather than ignoring the rules",
                kernel_name(&plan.kernel)
            ),
        ));
    }
    let CompiledComponent::GenericOde(ode) = &plan.kernel else {
        unreachable!("checked by model_events_supported")
    };
    let unsupported = |what: &str| -> Result<CompiledModelEvents> {
        Err(refuse(
            first,
            format!(
                "not supported together with {what}; model-triggered events run on a generic_ode \
                 component with group-, occasion- or period-level random effects, and refuse this \
                 combination by name"
            ),
        ))
    };
    if !plan.model.iov_lumped.is_empty() {
        return unsupported("lumped interoccasion variability (`iov_lumped`)");
    }
    if plan.model.population_mixture.is_some() {
        return unsupported("a population mixture");
    }
    if matches!(ode.dosing, crate::CompiledGenericOdeDosing::Transit { .. }) {
        return unsupported("transit dosing");
    }

    let definitions = ResolvedUnitDefinitions::from_optional(plan.model.unit_definitions.as_ref())?;
    let seconds = definitions
        .signature("s")
        .map_err(|e| refuse(first, format!("time unit: {e}")))?;
    let mut positions: BTreeMap<&SemanticId, usize> = BTreeMap::new();
    let mut compiled: Vec<CompiledRule> = Vec::new();
    let mut units: Vec<Unit> = Vec::new();
    for (position, rule) in rules.iter().enumerate() {
        if rule.id.0.is_empty() || rule.id.0.contains("::") {
            return Err(refuse(&rule.id, "an id is non-empty and has no `::`"));
        }
        if positions.insert(&rule.id, position).is_some() {
            return Err(refuse(&rule.id, "declared more than once"));
        }
        if rule.events.is_empty() {
            return Err(refuse(&rule.id, "emits no event (`events` is empty)"));
        }
        let trigger = match &rule.trigger {
            ModelEventTrigger::StateStart => CompiledTrigger::StateStart,
            ModelEventTrigger::Record { anchor, select } => {
                match anchor {
                    TimeAnchor::Dose { .. }
                    | TimeAnchor::InfusionStart { .. }
                    | TimeAnchor::InfusionEnd { .. }
                    | TimeAnchor::Reset { .. }
                    | TimeAnchor::Marker { .. } => {}
                    TimeAnchor::StateStart => {
                        return Err(refuse(
                            &rule.id,
                            "a record trigger on `state_start`: use the `state_start` trigger",
                        ))
                    }
                    other => {
                        return Err(refuse(
                            &rule.id,
                            format!(
                                "a record trigger on anchor `{}`: a rule is triggered by a dose, \
                                 marker, reset, infusion boundary or the state start only",
                                clock_anchor_name(other)
                            ),
                        ))
                    }
                }
                if let RecordSelect::Index { index: 0 } = select {
                    return Err(refuse(
                        &rule.id,
                        "`select: {index: 0}`; occurrences are counted from 1",
                    ));
                }
                CompiledTrigger::Record {
                    anchor: anchor.clone(),
                    select: *select,
                }
            }
            ModelEventTrigger::Event { rule: parent, .. } if *parent == rule.id => {
                return Err(refuse(&rule.id, "triggered by its own events (a cycle)"));
            }
            ModelEventTrigger::Event {
                rule: parent,
                ordinal,
            } => {
                let Some(&parent_position) = positions.get(parent) else {
                    return Err(refuse(
                        &rule.id,
                        format!(
                            "triggered by rule {}, which is not declared before it; a rule may \
                             only name an earlier rule, which is what makes the causal order \
                             total and the chain finite",
                            parent.0
                        ),
                    ));
                };
                let available = compiled[parent_position].events.len();
                if (*ordinal as usize) >= available {
                    return Err(refuse(
                        &rule.id,
                        format!(
                            "triggered by event {ordinal} of rule {}, which emits {available}",
                            parent.0
                        ),
                    ));
                }
                CompiledTrigger::Event {
                    rule: parent_position,
                    ordinal: *ordinal,
                }
            }
            ModelEventTrigger::Threshold {
                expression,
                threshold,
                direction,
                hysteresis,
            } => {
                if plan.occasion_block.is_some()
                    || plan.period_block.is_some()
                    || !plan.group_chain.is_empty()
                {
                    return Err(refuse(
                        &rule.id,
                        "a threshold trigger is not supported together with group-, occasion- or \
                         period-level random effects: its crossing is located on a subject's one \
                         flow",
                    ));
                }
                let value = serde_json::to_value(expression.as_ref())
                    .map_err(|error| MantraError::Serialization(error.to_string()))?;
                let ExpressionReads {
                    states,
                    clocks,
                    processed,
                    ..
                } = ExpressionReads::of(&value, plan)?;
                if let Some(id) = processed.first() {
                    return Err(refuse(
                        &rule.id,
                        format!(
                            "a threshold expression reads processed value {id}; a crossing is \
                             located on the subject's flow, where a processed value read inside \
                             the solve is not yet available"
                        ),
                    ));
                }
                if clocks {
                    return Err(refuse(
                        &rule.id,
                        "a threshold expression reads the event time; it is a function of the \
                         state and the parameters",
                    ));
                }
                if states.is_empty() {
                    return Err(refuse(
                        &rule.id,
                        "a threshold expression reads no compartment amount (`state`), so it \
                         never crosses anything",
                    ));
                }
                let model_compartments =
                    &ode.compartments[..ode.compartments.len() - ode.quadratures];
                if let Some(unknown) = states.iter().find(|id| !model_compartments.contains(id)) {
                    return Err(refuse(
                        &rule.id,
                        format!("a threshold expression reads compartment {}, which the component does not declare", unknown.0),
                    ));
                }
                check_value(&rule.id, threshold, "threshold", plan)?;
                let hysteresis = hysteresis.unwrap_or(0.0);
                if !(hysteresis.is_finite() && hysteresis >= 0.0) {
                    return Err(refuse(
                        &rule.id,
                        format!("hysteresis {hysteresis} is not a finite non-negative number"),
                    ));
                }
                CompiledTrigger::Threshold {
                    expression: expression.as_ref().clone(),
                    threshold: threshold.clone(),
                    direction: *direction,
                    hysteresis,
                }
            }
        };
        let lifecycle = rule.lifecycle.unwrap_or(RuleLifecycle::PerAnchor);
        let mut events = Vec::new();
        for spec in &rule.events {
            let signature = definitions
                .signature(&spec.unit.symbol)
                .map_err(|e| refuse(&rule.id, format!("unit `{}`: {e}", spec.unit.symbol)))?;
            if !signature.is_commensurable(&seconds) {
                return Err(refuse(
                    &rule.id,
                    format!("delay unit `{}` is not a unit of time", spec.unit.symbol),
                ));
            }
            if !units.contains(&spec.unit) {
                units.push(spec.unit.clone());
            }
            check_source_delay(
                &rule.id,
                &spec.delay,
                "delay",
                plan,
                // A threshold's event may be at the crossing itself; every other trigger's is
                // strictly after it.
                matches!(trigger, CompiledTrigger::Threshold { .. }),
            )?;
            check_action(&rule.id, &spec.action, plan, ode)?;
            let (count, series) = match &spec.repeat {
                None => (1usize, None),
                Some(repeat) => {
                    if repeat.count == 0 {
                        return Err(refuse(
                            &rule.id,
                            "`repeat.count` is 0; a series emits at least one event",
                        ));
                    }
                    check_source_delay(&rule.id, &repeat.interval, "repeat interval", plan, false)?;
                    if let DelaySource::Literal { value } = repeat.interval {
                        if value <= 0.0 {
                            return Err(refuse(
                                &rule.id,
                                format!("`repeat.interval` {value} is not positive"),
                            ));
                        }
                    }
                    (repeat.count as usize, Some(&repeat.interval))
                }
            };
            for k in 0..count {
                if events.len() >= MAX_EVENTS_PER_RULE {
                    return Err(refuse(
                        &rule.id,
                        format!("emits more than {MAX_EVENTS_PER_RULE} events after `repeat` is expanded"),
                    ));
                }
                let mut delay = vec![DelayTerm {
                    coefficient: 1.0,
                    source: spec.delay.clone(),
                }];
                if let (Some(interval), true) = (series, k > 0) {
                    delay.push(DelayTerm {
                        coefficient: k as f64,
                        source: interval.clone(),
                    });
                }
                events.push(CompiledModelEvent {
                    ordinal: events.len() as u32,
                    delay,
                    action: spec.action.clone(),
                });
            }
        }
        compiled.push(CompiledRule {
            id: rule.id.clone(),
            position,
            trigger,
            priority: rule.priority.unwrap_or(0),
            lifecycle,
            events,
        });
    }
    Ok(CompiledModelEvents {
        rules: compiled,
        units,
    })
}

/// The compartments an expression reads, and whether it reads the event time or a clock.
/// What a threshold expression reads, through the individual parameters it names as well.
#[derive(Default)]
struct ExpressionReads {
    states: Vec<SemanticId>,
    clocks: bool,
    /// The processed values it reads (issue #326: a crossing is located on the flow, before a
    /// value read inside the solve is available).
    processed: Vec<String>,
    visited: Vec<String>,
}

impl ExpressionReads {
    fn of(value: &Value, plan: &ExecutableModelPlan) -> Result<Self> {
        let mut reads = Self::default();
        reads.walk(value, plan)?;
        Ok(reads)
    }

    fn walk(&mut self, value: &Value, plan: &ExecutableModelPlan) -> Result<()> {
        match value {
            Value::Object(map) => {
                let id = map.get("id").and_then(Value::as_str);
                match map.get("op").and_then(Value::as_str) {
                    Some("state") => {
                        if let Some(id) = id {
                            self.states.push(SemanticId(id.to_owned()));
                        }
                    }
                    Some(
                        "time" | "time_since" | "time_until" | "nominal_time"
                        | "regimen_cycle_time" | "phase" | "calendar" | "has_time_anchor",
                    ) => self.clocks = true,
                    Some("processed" | "has_processed") => {
                        if let Some(id) = id {
                            self.processed.push(id.to_owned());
                        }
                    }
                    Some("individual") => {
                        if let Some(id) = id.filter(|id| !self.visited.iter().any(|v| v == id)) {
                            self.visited.push(id.to_owned());
                            if let Some(parameter) = plan
                                .model
                                .individual_parameters
                                .iter()
                                .find(|parameter| parameter.id.0 == id)
                            {
                                let expression = serde_json::to_value(&parameter.expression)
                                    .map_err(|error| {
                                        MantraError::Serialization(error.to_string())
                                    })?;
                                self.walk(&expression, plan)?;
                            }
                        }
                    }
                    _ => {}
                }
                for child in map.values() {
                    self.walk(child, plan)?;
                }
            }
            Value::Array(items) => {
                for child in items {
                    self.walk(child, plan)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn clock_anchor_name(anchor: &TimeAnchor) -> &'static str {
    match anchor {
        TimeAnchor::Dose { .. } => "dose",
        TimeAnchor::InfusionStart { .. } => "infusion_start",
        TimeAnchor::InfusionEnd { .. } => "infusion_end",
        TimeAnchor::Reset { .. } => "reset",
        TimeAnchor::Marker { .. } => "marker",
        TimeAnchor::StateStart => "state_start",
        TimeAnchor::OccasionStart => "occasion_start",
        TimeAnchor::PeriodStart => "period_start",
        TimeAnchor::PreviousRecord => "previous_record",
        TimeAnchor::PreviousObservation { .. } => "previous_observation",
    }
}

fn check_source_delay(
    rule: &SemanticId,
    source: &DelaySource,
    what: &str,
    plan: &ExecutableModelPlan,
    allow_zero: bool,
) -> Result<()> {
    match source {
        DelaySource::Literal { value } => {
            if !value.is_finite() {
                return Err(refuse(rule, format!("{what} {value} is not finite")));
            }
            if what == "delay" && (*value < 0.0 || (*value == 0.0 && !allow_zero)) {
                return Err(refuse(
                    rule,
                    format!(
                        "{what} {value} is not positive: an event at its trigger's own instant \
                         would tie with it, and an earlier one is in the past"
                    ),
                ));
            }
            Ok(())
        }
        DelaySource::Individual { id } => check_individual(rule, id, what, plan),
    }
}

fn check_individual(
    rule: &SemanticId,
    id: &SemanticId,
    what: &str,
    plan: &ExecutableModelPlan,
) -> Result<()> {
    if !plan.individual_parameter_definitions.contains_key(id) {
        return Err(refuse(
            rule,
            format!(
                "{what} reads individual parameter {}, which is not declared",
                id.0
            ),
        ));
    }
    if !plan.model.processed_values.is_empty() {
        let read = serde_json::json!({"op": "individual", "id": id.0});
        if let Some(value) = ExpressionReads::of(&read, plan)?.processed.first() {
            return Err(refuse(
                rule,
                format!(
                    "{what} reads individual parameter {}, which reads processed value {value}; \
                     the generated schedule is resolved before the solve that makes a processed \
                     value available",
                    id.0
                ),
            ));
        }
    }
    if plan.event_scoped_parameters.contains(id) {
        return Err(refuse(
            rule,
            format!(
                "{what} reads individual parameter {}, which reads the compartment state; a \
                 value read from the state is not supported until the state-read context lands \
                 (stage 4)",
                id.0
            ),
        ));
    }
    if plan.time_scoped_parameters.contains(id) {
        return Err(refuse(
            rule,
            format!(
                "{what} reads individual parameter {}, which reads the event time; an event \
                 time is a function of parameters only",
                id.0
            ),
        ));
    }
    Ok(())
}

fn check_value(
    rule: &SemanticId,
    source: &EventValueSource,
    what: &str,
    plan: &ExecutableModelPlan,
) -> Result<()> {
    match source {
        EventValueSource::Literal { value } if !value.is_finite() => {
            Err(refuse(rule, format!("{what} {value} is not finite")))
        }
        EventValueSource::Literal { .. } => Ok(()),
        EventValueSource::Individual { id } => check_individual(rule, id, what, plan),
    }
}

fn check_action(
    rule: &SemanticId,
    action: &ModelEventAction,
    plan: &ExecutableModelPlan,
    ode: &crate::CompiledOdeComponent,
) -> Result<()> {
    match action {
        ModelEventAction::Dose {
            administration,
            amount,
            bioavailability,
        } => {
            let shape = match administration {
                DoseAdministration::Iv => DoseShape::IvBolus,
                DoseAdministration::Extravascular => DoseShape::ExtravascularInstantaneous,
            };
            ode.routes.admit(shape).map_err(|e| {
                refuse(
                    rule,
                    format!("a generated dose the component does not accept: {e}"),
                )
            })?;
            check_value(rule, amount, "dose amount", plan)?;
            if let EventValueSource::Literal { value } = amount {
                if *value < 0.0 {
                    return Err(refuse(rule, format!("dose amount {value} is negative")));
                }
            }
            if let Some(bioavailability) = bioavailability {
                check_value(rule, bioavailability, "dose bioavailability", plan)?;
            }
            Ok(())
        }
        ModelEventAction::Reset { compartments } => {
            if let ResetCompartments::Named(names) = compartments {
                let model_compartments =
                    &ode.compartments[..ode.compartments.len() - ode.quadratures];
                for name in names {
                    if !model_compartments.contains(name) {
                        return Err(refuse(
                            rule,
                            format!(
                                "resets compartment {}, which the component does not declare",
                                name.0
                            ),
                        ));
                    }
                }
            }
            Ok(())
        }
        ModelEventAction::Breakpoint => Ok(()),
    }
}

// ---------------------------------------------------------------------------------------------
// The `model_event_reached` leaf
// ---------------------------------------------------------------------------------------------

use serde_json::{json, Value};

const REACHED: &str = "model_event_reached";

/// Whether any expression of `model` reads `model_event_reached`.
pub(crate) fn has_reached(model: &crate::ScientificModel) -> Result<bool> {
    let value = serde_json::to_value(model)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    fn contains(value: &Value) -> bool {
        match value {
            Value::Object(map) => {
                map.get("op").and_then(Value::as_str) == Some(REACHED) || map.values().any(contains)
            }
            Value::Array(items) => items.iter().any(contains),
            _ => false,
        }
    }
    Ok(contains(&value))
}

/// `model` with every `model_event_reached` leaf replaced by the anchored switch it stands for:
/// 1 where the clock since the rule's trigger has reached the event's cumulative delay, 0 before
/// it and where the trigger has not yet occurred. The rules themselves are left as declared.
pub(crate) fn lower_reached(model: &crate::ScientificModel) -> Result<crate::ScientificModel> {
    let mut value = serde_json::to_value(model)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    // The rules' declarations are not rewritten, only the expressions that read them.
    let rules = model.model_events.clone();
    for key in [
        "components",
        "individual_parameters",
        "endpoints",
        "interface",
    ] {
        if let Some(part) = value.get_mut(key) {
            lower_node(part, &rules)?;
        }
    }
    serde_json::from_value(value).map_err(|error| MantraError::Serialization(error.to_string()))
}

fn lower_node(value: &mut Value, rules: &[ModelEventRule]) -> Result<()> {
    match value {
        Value::Object(map) if map.get("op").and_then(Value::as_str) == Some(REACHED) => {
            let rule = map
                .get("rule")
                .and_then(Value::as_str)
                .ok_or_else(|| MantraError::Validation("model_event_reached has no `rule`".into()))?
                .to_owned();
            let ordinal = map.get("ordinal").and_then(Value::as_u64).ok_or_else(|| {
                MantraError::Validation("model_event_reached has no `ordinal`".into())
            })? as usize;
            *value = reached_switch(rules, &rule, ordinal)?;
            Ok(())
        }
        Value::Object(map) => map.values_mut().try_for_each(|v| lower_node(v, rules)),
        Value::Array(items) => items.iter_mut().try_for_each(|v| lower_node(v, rules)),
        _ => Ok(()),
    }
}

fn leaf_error(rule: &str, why: impl std::fmt::Display) -> MantraError {
    MantraError::Validation(format!(
        "model_event_reached for rule {rule}: {why} (issue #194)"
    ))
}

/// The delay terms of expanded event `ordinal` of `rule`: `(coefficient, source)` pairs and the
/// unit they are in.
fn event_terms(rule: &ModelEventRule, ordinal: usize) -> Result<(Vec<(f64, DelaySource)>, Unit)> {
    let mut at = 0usize;
    for spec in &rule.events {
        let count = spec
            .repeat
            .as_ref()
            .map_or(1, |repeat| repeat.count as usize);
        if ordinal < at + count {
            let k = ordinal - at;
            let mut terms = vec![(1.0, spec.delay.clone())];
            if let (Some(repeat), true) = (&spec.repeat, k > 0) {
                terms.push((k as f64, repeat.interval.clone()));
            }
            return Ok((terms, spec.unit.clone()));
        }
        at += count;
    }
    Err(leaf_error(
        &rule.id.0,
        format!("the rule emits {at} events, so there is no event {ordinal}"),
    ))
}

fn reached_switch(rules: &[ModelEventRule], rule_id: &str, ordinal: usize) -> Result<Value> {
    let mut position = rules
        .iter()
        .position(|rule| rule.id.0 == rule_id)
        .ok_or_else(|| leaf_error(rule_id, "no such rule is declared"))?;
    let mut ordinal = ordinal;
    let mut terms: Vec<(f64, DelaySource)> = Vec::new();
    let mut unit: Option<Unit> = None;
    let mut any_once = false;
    // Walk up to the root trigger, collecting every event's delay on the way.
    let mut guard = 0;
    let root = loop {
        guard += 1;
        if guard > rules.len() + 1 {
            return Err(leaf_error(rule_id, "the trigger chain does not end"));
        }
        let rule = &rules[position];
        if rule.lifecycle == Some(RuleLifecycle::Once) {
            any_once = true;
        }
        let (mine, mine_unit) = event_terms(rule, ordinal)?;
        match &unit {
            None => unit = Some(mine_unit),
            Some(known) if *known != mine_unit => {
                return Err(leaf_error(
                    rule_id,
                    format!(
                        "the chain mixes delay units `{}` and `{}`; give every delay in the chain \
                         one unit",
                        known.symbol, mine_unit.symbol
                    ),
                ));
            }
            _ => {}
        }
        terms.extend(mine);
        match &rule.trigger {
            ModelEventTrigger::Event {
                rule: parent,
                ordinal: parent_ordinal,
            } => {
                position = rules
                    .iter()
                    .position(|candidate| candidate.id == *parent)
                    .ok_or_else(|| {
                        leaf_error(rule_id, format!("parent {} is not declared", parent.0))
                    })?;
                ordinal = *parent_ordinal as usize;
            }
            other => break other.clone(),
        }
    };
    let unit = unit.expect("a rule has at least one event");
    let unit_json = json!({"symbol": unit.symbol});
    let (anchor, select) = match &root {
        ModelEventTrigger::StateStart => (json!({"kind": "state_start"}), json!("first")),
        ModelEventTrigger::Record { anchor, select } => {
            let select = match select {
                RecordSelect::Named(RecordSelectName::First) => json!("first"),
                RecordSelect::Index { index } => json!({"index": index}),
                RecordSelect::Named(RecordSelectName::Each) if any_once => json!("first"),
                RecordSelect::Named(RecordSelectName::Each) => json!("last"),
            };
            (
                serde_json::to_value(anchor)
                    .map_err(|error| MantraError::Serialization(error.to_string()))?,
                select,
            )
        }
        ModelEventTrigger::Event { .. } => unreachable!("the walk ends at a non-event trigger"),
        ModelEventTrigger::Threshold { .. } => {
            return Err(leaf_error(
                rule_id,
                "the chain starts at a threshold trigger, whose instant is located by root \
                 finding and is not an anchored clock",
            ));
        }
    };
    let clock = |op: &str| json!({"op": op, "anchor": anchor, "select": select, "side": "after", "unit": unit_json});
    let term_json = |coefficient: f64, source: &DelaySource| -> Value {
        match source {
            DelaySource::Literal { value } => {
                json!({"op": "constant", "value": value * coefficient})
            }
            DelaySource::Individual { id } => {
                let read = json!({"op": "individual", "id": id.0});
                if coefficient == 1.0 {
                    read
                } else {
                    json!({"op": "multiply",
                           "args": [{"op": "constant", "value": coefficient}, read]})
                }
            }
        }
    };
    let delay = if terms.len() == 1 {
        term_json(terms[0].0, &terms[0].1)
    } else {
        json!({"op": "add", "args": terms.iter().map(|(c, s)| term_json(*c, s)).collect::<Vec<_>>()})
    };
    let one = json!({"op": "constant", "value": 1.0});
    let zero = json!({"op": "constant", "value": 0.0});
    Ok(json!({
        "op": "select", "cmp": "ge",
        "lhs": {"op": "has_time_anchor", "clock": clock("time_since")},
        "rhs": one,
        "then": {
            "op": "select", "cmp": "ge",
            "lhs": clock("time_since"),
            "rhs": delay,
            "then": one,
            "otherwise": zero
        },
        "otherwise": zero
    }))
}
