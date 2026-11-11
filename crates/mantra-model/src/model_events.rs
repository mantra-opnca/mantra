//! Model-triggered events (issue #194): rules the model declares that emit breakpoints, finite
//! batches of future doses and named state resets at times the model computes.
//!
//! A rule is part of the model, never of the data. It names a trigger, and a finite ordered list of
//! events each at a delay after that trigger:
//!
//! - **`state_start`**: the subject's state start;
//! - **`record`**: an occurrence of a supplied record (a dose, marker, reset, infusion boundary),
//!   selected and sided exactly as a #303 anchored clock selects one;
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

use crate::clocks::{AnchorSelect, AnchorSide, ResetCompartments, TimeAnchor};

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
    /// When the rule fires. Omitted means once per matching trigger occurrence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lifecycle: Option<RuleLifecycle>,
}

/// How often a rule fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RuleLifecycle {
    /// At the first matching occurrence only.
    Once,
    /// At every matching occurrence of a `record` trigger (the default for `select: each`).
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
        side: AnchorSide,
    },
    /// Event `ordinal` of an earlier rule.
    Event {
        rule: SemanticId,
        ordinal: u32,
    },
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
        side: AnchorSide,
    },
    Event {
        rule: usize,
        ordinal: u32,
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
                "not supported together with {what}; model-triggered events are single-level \
                 deterministic in this increment"
            ),
        ))
    };
    if plan.occasion_block.is_some() {
        return unsupported("an occasion-level random-effect block");
    }
    if plan.period_block.is_some() {
        return unsupported("a period-level random-effect block");
    }
    if !plan.group_chain.is_empty() {
        return unsupported("group-level random effects");
    }
    if !plan.model.iov_lumped.is_empty() {
        return unsupported("lumped interoccasion variability (`iov_lumped`)");
    }
    if plan.model.population_mixture.is_some() {
        return unsupported("a population mixture");
    }
    if !plan.model.processed_values.is_empty() {
        return unsupported("processed values");
    }
    if plan.model.dose_values.is_some() {
        return unsupported("model-level `dose_values`");
    }
    if plan.model.has_lag_spread() {
        return unsupported("a spread (`lag_spread`) dose");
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
            ModelEventTrigger::Record {
                anchor,
                select,
                side,
            } => {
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
                    side: *side,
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
        };
        let lifecycle = rule.lifecycle.unwrap_or(match trigger {
            CompiledTrigger::Record { .. } => RuleLifecycle::PerAnchor,
            _ => RuleLifecycle::Once,
        });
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
            check_source_delay(&rule.id, &spec.delay, "delay", plan)?;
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
                    check_source_delay(&rule.id, &repeat.interval, "repeat interval", plan)?;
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
) -> Result<()> {
    match source {
        DelaySource::Literal { value } => {
            if !value.is_finite() {
                return Err(refuse(rule, format!("{what} {value} is not finite")));
            }
            if what == "delay" && *value <= 0.0 {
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
