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
    /// Whether a firing emits its events (issue #326): evaluated at each firing, from the state as
    /// the trigger leaves it and the registers in force there, just before the rule's first event.
    /// Omitted means every firing emits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard: Option<RuleGuard>,
}

/// A number the rules remember (issue #326): piecewise constant in time, `initial` at the state
/// start, changed only by a rule's `set` event and read by the rules alone (a guard, a generated
/// event's value, a `set` value, a dose value). It carries no derivative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelEventRegister {
    pub id: SemanticId,
    pub initial: f64,
}

/// A rule's guard in disjunctive normal form (issue #326): it holds where any clause does, a
/// clause where all of its comparisons do.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuleGuard {
    pub any: Vec<GuardClause>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GuardClause {
    pub all: Vec<GuardComparison>,
}

/// `lhs cmp rhs`, read at the firing: each side may read literals, parameters, registers and what
/// an endpoint assesses (`assessed`). A comparison whose sides move with the parameters is
/// decided by its margin `lhs - rhs`; a margin within rounding of zero that would change the
/// guard's outcome is refused by name, never decided by rounding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GuardComparison {
    pub cmp: crate::SelectComparison,
    pub lhs: Box<crate::Expression>,
    pub rhs: Box<crate::Expression>,
}

impl GuardComparison {
    pub fn holds(&self, lhs: f64, rhs: f64) -> bool {
        self.cmp.holds(lhs, rhs)
    }
}

impl RuleGuard {
    /// The guard's outcome from each comparison's outcome, in declaration order.
    pub fn outcome(&self, holds: &[Vec<bool>]) -> bool {
        holds.iter().any(|clause| clause.iter().all(|h| *h))
    }
}

/// Which state a generated event's value reads where it reads the compartment amounts (issue
/// #326): the state as the event's trigger leaves it, or the state just before the event is
/// applied (at its own, possibly moving, instant).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StateRead {
    AtTrigger,
    BeforeApplication,
}

/// The slot a register is read from (issue #326).
pub fn register_slot(id: &SemanticId) -> SemanticId {
    SemanticId(format!("__register::{}", id.0))
}

/// The slot what an endpoint assesses is read from (issue #326).
pub fn assessed_slot(endpoint: &SemanticId) -> SemanticId {
    SemanticId(format!("__assessed::{}", endpoint.0))
}

/// A `register` or `assessed` leaf read where no rule put it in scope.
pub fn not_in_scope(expression: &crate::Expression) -> MantraError {
    let what = match expression {
        crate::Expression::Register { id } => format!("register {}", id.0),
        crate::Expression::Assessed { endpoint } => {
            format!("what endpoint {} assesses", endpoint.0)
        }
        _ => "a model event value".to_string(),
    };
    MantraError::Validation(format!(
        "{what} is read where no model event rule puts it in scope; a register is read by a \
         rule's guard, value or set, or a dose value, and an assessment by a guard only (issue #326)"
    ))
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
    /// Each time `when` turns from false to true (issue #479), whatever turns it: the flow, an
    /// amount another rule assigns, or time. A model whose rules have this trigger has no rule
    /// with another, and each such rule emits one `assign` event (`condition_events.rs`).
    Condition {
        /// Comparisons of the compartment amounts, the parameters and the event time.
        when: RuleGuard,
        /// What `when` counts as before the state start: false fires a rule whose condition holds
        /// there, true does not.
        initial_value: bool,
        /// Whether a firing whose event is still to come is carried out although `when` has turned
        /// false again.
        persistent: bool,
        /// Which of several events due at one instant is carried out first: the one whose
        /// `precedence` is larger, read as each is chosen. Where the choice is open and changes
        /// what follows, the subject is refused by name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        precedence: Option<Box<crate::Expression>>,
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
    /// Which state a value of this event that reads the compartment amounts reads (issue #326):
    /// required exactly where one does, refused where none does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_read: Option<StateRead>,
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
    Literal {
        value: f64,
    },
    Individual {
        id: SemanticId,
    },
    /// An expression of the compartment amounts, the parameters and the event time, read where a
    /// `condition` trigger fires (issue #479); refused after any other trigger.
    Expression {
        expression: Box<crate::Expression>,
    },
}

/// A value an emitted dose or reset reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventValueSource {
    Literal {
        value: f64,
    },
    Individual {
        id: SemanticId,
    },
    /// An expression of literals, parameters, registers and (with the event's `state_read`) the
    /// compartment amounts (issue #326).
    Expression {
        expression: Box<crate::Expression>,
    },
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
    /// Sets register `register` to `value`, an expression of literals and registers (issue #326):
    /// no stop of the solver and no change of the state. May be at its trigger's own instant
    /// (`delay` 0), immediately after it in the total order.
    Set {
        register: SemanticId,
        value: Box<crate::Expression>,
    },
    /// Gives compartments new amounts, all at once (issue #479): every value is read before any is
    /// given. After a `condition` trigger only.
    Assign { targets: Vec<AssignedAmount> },
}

/// One compartment an `assign` event gives an amount, and that amount.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AssignedAmount {
    pub compartment: SemanticId,
    /// An expression of the compartment amounts, the parameters and the event time. Where it reads
    /// an amount or the time, the event's `state_read` says at which instant.
    pub value: Box<crate::Expression>,
}

impl ModelEventAction {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Dose { .. } => "dose",
            Self::Reset { .. } => "reset",
            Self::Breakpoint => "breakpoint",
            Self::Set { .. } => "set",
            Self::Assign { .. } => "assign",
        }
    }

    /// Whether the event changes neither the state nor the solve, so it may be at its trigger's
    /// own instant.
    pub fn may_be_immediate(&self) -> bool {
        matches!(self, Self::Breakpoint | Self::Set { .. })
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
    /// Which state a value that reads the state reads (issue #326).
    pub state_read: Option<StateRead>,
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
    pub guard: Option<RuleGuard>,
}

/// One firing of a rule, as a decision names it (issue #326): the rule, its trigger instant and
/// which of the rule's firings at that instant it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FiringKey {
    pub rule: usize,
    pub time_bits: u64,
    pub occurrence: u32,
}

impl FiringKey {
    pub fn new(rule: usize, time: f64, occurrence: u32) -> Self {
        Self {
            rule,
            time_bits: time.to_bits(),
            occurrence,
        }
    }
}

/// A guard's decision: its outcome and the smallest margin of a comparison that moves with the
/// parameters, relative to its sides (`None` where none does).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuardDecision {
    pub outcome: bool,
    pub margin: Option<f64>,
}

/// What the decision pass has decided for one subject (issue #326): every guarded firing's
/// outcome. A plan carries one only inside that pass, where `partial` says that a firing not in
/// it is undecided (and emits nothing yet).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DecisionLog {
    pub guards: BTreeMap<FiringKey, GuardDecision>,
    pub partial: bool,
    /// Each located crossing's transversality, by threshold rule position and firing: its rate
    /// times the subject's span over the threshold's scale, which the tangency test compares with
    /// `1e-6` (issue #326).
    pub transversality: Vec<Vec<f64>>,
}

/// The compiled model events of a plan (issue #194). Empty for every model that declares none.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CompiledModelEvents {
    /// The rules with a trigger other than a condition.
    pub rules: Vec<CompiledRule>,
    /// The rules triggered by a condition (issue #479). A model has these or the others.
    pub conditions: Vec<crate::condition_events::CompiledCondition>,
    /// The distinct units the delays are declared in, each to be checked equal to the events' time
    /// unit in scale wherever the plan meets an event document.
    pub units: Vec<Unit>,
    /// The declared registers (issue #326), in declaration order.
    pub registers: Vec<ModelEventRegister>,
    /// The individual parameters that read a register, directly or through another: never cached
    /// by a dose's evaluator, whose value moves with the registers in force.
    pub register_readers: std::collections::BTreeSet<SemanticId>,
    /// The guard decisions a nested solve of the decision pass runs under (issue #326); `None` in
    /// every plan `compile()` produces.
    pub decisions: Option<DecisionLog>,
    /// What the subject's conditions do, in a solve the decision pass runs or has decided (issue
    /// #479); `None` in every plan `compile()` produces.
    pub condition_decisions: Option<crate::condition_events::ConditionDecisions>,
}

impl CompiledModelEvents {
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty() && self.conditions.is_empty()
    }

    pub fn rule(&self, id: &SemanticId) -> Option<&CompiledRule> {
        self.rules.iter().find(|rule| rule.id == *id)
    }

    /// Whether a solve must decide anything before it can resolve the schedule: a threshold or a
    /// guard. Such a rule is decided on the integrator's trajectory ([`lowering_reason`]).
    pub fn needs_decisions(&self) -> bool {
        self.rules.iter().any(|rule| {
            rule.guard.is_some() || matches!(rule.trigger, CompiledTrigger::Threshold { .. })
        })
    }

    /// Whether some event happens, or when it happens, depends on the parameters. The density of a
    /// subject's records then jumps in the parameters and random effects where an event crosses a
    /// record.
    pub fn schedule_moves(&self) -> bool {
        self.needs_decisions()
            || !self.conditions.is_empty()
            || self
                .rules
                .iter()
                .flat_map(|rule| &rule.events)
                .any(|event| {
                    event
                        .delay
                        .iter()
                        .any(|term| !matches!(term.source, DelaySource::Literal { .. }))
                })
    }
}

/// Operations whose value moves with the solve (the state, the event time, a processed value, a
/// switch), wherever a model reads them.
const SOLVE_LEAVES: &[&str] = &[
    "state",
    "delayed",
    "time",
    "time_since",
    "time_until",
    "has_time_anchor",
    "nominal_time",
    "regimen_cycle_time",
    "calendar",
    "phase",
    "model_event_reached",
    "processed",
    "has_processed",
    "assessed",
    "has_covariate_occurred",
];

/// Why a closed-form component in a model that declares rules runs as the `generic_ode` it solves,
/// or `None` where its own kernel runs them (issue #332). Read from the authored model alone, so
/// the choice is made once, at compile, and never by a numerical failure.
///
/// A closed-form kernel runs the rules whose schedule is known before the solve starts: triggers
/// at the state start, at a record or at an earlier rule's event, and values that read parameters
/// and registers. Each remaining case is a feature only the integrator's event loop has.
pub(crate) fn lowering_reason(model: &crate::ScientificModel) -> Option<String> {
    use crate::StructuralComponent;
    // Named in full, so a field added to a model is placed here before this compiles.
    let crate::ScientificModel {
        id: _,
        parameters: _,
        random_effects,
        individual_parameters: _,
        components,
        endpoints: _,
        covariates,
        // A lumped occasion effect is a subject-level one masked by group, which every closed-form
        // kernel's loop switches with its generated events queued beside the records.
        iov_lumped: _,
        random_effect_transforms: _,
        dose_values: _,
        population_mixture,
        gauss_hermite_cohort,
        residual_effects: _,
        bounded_variability: _,
        interface: _,
        frem,
        processed_values,
        unit_definitions: _,
        parameter_relations: _,
        model_events,
        hidden_markov_chains,
        model_event_registers: _,
        networks,
        spatial_fields,
    } = model;
    let because = |why: &str| Some(why.to_owned());
    for rule in model_events {
        if matches!(rule.trigger, ModelEventTrigger::Condition { .. }) {
            return Some(format!(
                "rule {} is triggered by a condition, which is decided on the integrator's \
                 trajectory",
                rule.id.0
            ));
        }
        if matches!(rule.trigger, ModelEventTrigger::Threshold { .. }) {
            return Some(format!(
                "rule {} is triggered by a threshold, which is located on the integrator's \
                 trajectory",
                rule.id.0
            ));
        }
        if rule.guard.is_some() {
            return Some(format!(
                "rule {} has a guard, which is decided on the integrator's trajectory",
                rule.id.0
            ));
        }
        if rule.events.iter().any(|event| event.state_read.is_some()) {
            return Some(format!(
                "rule {} gives a dose whose amount reads the state",
                rule.id.0
            ));
        }
    }
    match components.as_slice() {
        // The zero-order kernel's clamp is exact at every order through `DualNumber::max`
        // (`zero_order_elimination.rs`), so a generated dose or reset lands on it as a supplied
        // one does; its lowering has no smooth right-hand side, so a rule it cannot run is
        // refused by the lowering's own words.
        [StructuralComponent::OneCompartmentLinear { .. }
        | StructuralComponent::OneCompartmentMichaelisMenten { .. }
        | StructuralComponent::OneCompartmentZeroOrderElimination { .. }
        | StructuralComponent::MatrixExponential { .. }] => {}
        // A generated dose is split by the depots' fractions and enters a release window as a
        // supplied one does (`mammillary::deliver_extravascular`; a fraction that reads the state
        // is event-scoped, and `state` is a solve leaf below). An absorption submodel keeps a
        // dose as a history entry whose lag carries the instant's derivatives, and a reset of
        // every compartment empties the history (`compile` refuses any other).
        [StructuralComponent::MammillaryLinear { .. }] => {}
        // An integer stage count is a finite absorption state, the stage amounts, on which a
        // generated dose or reset is a state operation (the engine's `staged_absorption`); a
        // fitted continuous shape is a density with no stage state, and a dose into it is kept
        // as a history. The lowering of either is a transit-dosed `generic_ode`, which rules
        // refuse by name, so the shape decides between the kernel and that refusal.
        [StructuralComponent::TransitAbsorptionLinear { absorption, .. }] => {
            let crate::AbsorptionModel::Transit { n, .. } = absorption else {
                return because("a dose is kept as an absorption history");
            };
            match n {
                crate::TransitShape::Fixed(stages)
                    if stages.fract() == 0.0
                        && *stages >= 1.0
                        && *stages <= crate::MAX_TRANSIT_STAGES_UNDER_OCCASIONS as f64 => {}
                _ => return because("a dose is kept as an absorption history"),
            }
        }
        _ => return because("its kernel has no event loop for generated events"),
    }
    if random_effects
        .iter()
        .any(|block| block.level != crate::RandomEffectLevel::Subject)
    {
        return because("the model has random effects above or below the subject level");
    }
    if model
        .dose_value_blocks()
        .iter()
        .any(|(_, values)| !values.is_empty())
    {
        return because("the model supplies dose values (`dose_values`)");
    }
    if !covariates.is_empty() {
        return because("the model declares how a covariate series is imputed");
    }
    if population_mixture.is_some() || gauss_hermite_cohort.is_some() {
        return because("the model declares a population mixture");
    }
    if frem.is_some() {
        return because("the model declares a `frem` section");
    }
    if !processed_values.is_empty() {
        return because("the model declares processed values");
    }
    if !hidden_markov_chains.is_empty() {
        return because("the model declares a hidden Markov chain");
    }
    if !networks.is_empty() {
        return because("the model declares a network");
    }
    if !spatial_fields.is_empty() {
        return because("the model declares a spatial field");
    }
    let mut operations = std::collections::BTreeSet::new();
    match serde_json::to_value(model) {
        Ok(value) => collect_operations(&value, &mut operations),
        Err(_) => return because("the model does not serialize"),
    }
    SOLVE_LEAVES
        .iter()
        .find(|op| operations.contains(**op))
        .map(|op| format!("the model reads `{op}`, whose value moves during the solve"))
}

/// Every operation of the expressions in `value`.
fn collect_operations(value: &Value, out: &mut std::collections::BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            if let Some(op) = map.get("op").and_then(Value::as_str) {
                out.insert(op.to_owned());
            }
            map.values()
                .for_each(|child| collect_operations(child, out));
        }
        Value::Array(items) => items
            .iter()
            .for_each(|child| collect_operations(child, out)),
        _ => {}
    }
}

pub(crate) fn refuse(rule: &SemanticId, why: impl std::fmt::Display) -> MantraError {
    MantraError::Validation(format!("model event rule {}: {why} (issue #194)", rule.0))
}

/// Whether the absorption submodel `model` can take the extravascular doses `rule` gives (issue
/// #332): such a dose has an amount and a bioavailability, and no other quantity of a record.
fn check_submodel_dose(rule: &ModelEventRule, model: &crate::AbsorptionModel) -> Result<()> {
    use crate::{AbsorptionModel, DoseValueSource, ParallelAbsorptionPathway};
    // The amount, the bioavailability and the slots a record alone could fill.
    let (amount, bioavailability, others): (_, _, Vec<(&str, &DoseValueSource)>) = match model {
        AbsorptionModel::Transit {
            bioavailability, ..
        } => {
            return check_submodel_sources(rule, true, bioavailability.is_some(), &[]);
        }
        AbsorptionModel::FirstOrder {
            amount,
            rate,
            lag,
            bioavailability,
        } => (amount, bioavailability, vec![("rate", rate), ("lag", lag)]),
        AbsorptionModel::ZeroOrder {
            amount,
            rate,
            duration,
            lag,
            bioavailability,
        } => {
            let mut others = vec![("lag", lag)];
            others.extend(rate.as_ref().map(|source| ("rate", source)));
            others.extend(duration.as_ref().map(|source| ("duration", source)));
            (amount, bioavailability, others)
        }
        AbsorptionModel::Parallel {
            amount,
            pathways,
            bioavailability,
        } => {
            let others = pathways
                .iter()
                .flat_map(|pathway| match pathway {
                    ParallelAbsorptionPathway::FirstOrder { rate, lag, .. } => {
                        [("rate", rate), ("lag", lag)]
                    }
                    ParallelAbsorptionPathway::ZeroOrder { duration, lag, .. } => {
                        [("duration", duration), ("lag", lag)]
                    }
                })
                .collect();
            (amount, bioavailability, others)
        }
        AbsorptionModel::SequentialZeroThenFirstOrder {
            amount,
            zero_order_fraction: _,
            duration,
            rate,
            lag,
            bioavailability,
        } => (
            amount,
            bioavailability,
            vec![("duration", duration), ("rate", rate), ("lag", lag)],
        ),
        AbsorptionModel::SequentialLinkedZeroThenFirstOrder {
            amount,
            zero_order_fraction: _,
            duration,
            lag,
            bioavailability,
        } => (
            amount,
            bioavailability,
            vec![("duration", duration), ("lag", lag)],
        ),
    };
    let from_record: Vec<&str> = others
        .iter()
        .filter(|(_, source)| matches!(source, DoseValueSource::Event))
        .map(|(name, _)| *name)
        .collect();
    check_submodel_sources(
        rule,
        matches!(amount, DoseValueSource::Event),
        !matches!(bioavailability, DoseValueSource::Event),
        &from_record,
    )
}

fn check_submodel_sources(
    rule: &ModelEventRule,
    takes_amount: bool,
    owns_bioavailability: bool,
    from_record: &[&str],
) -> Result<()> {
    for event in &rule.events {
        let ModelEventAction::Dose {
            administration: mantra_types::DoseAdministration::Extravascular,
            bioavailability,
            ..
        } = &event.action
        else {
            continue;
        };
        let why = if !takes_amount {
            "gives a dose with an amount, but the absorption submodel declares its own".to_owned()
        } else if owns_bioavailability && bioavailability.is_some() {
            "gives a dose with a bioavailability, but the absorption submodel declares its own"
                .to_owned()
        } else if let Some(name) = from_record.first() {
            format!(
                "gives a dose to an absorption submodel that reads each dose's {name} from its \
                 record, and a generated dose has no record"
            )
        } else {
            continue;
        };
        return Err(refuse(&rule.id, format!("{why} (issue #332)")));
    }
    Ok(())
}

/// Compiles and validates the plan's `model_events`. Called once the plan's kernel and structure
/// are known; every refusal names the rule and says what is supported instead.
pub fn compile(plan: &ExecutableModelPlan) -> Result<CompiledModelEvents> {
    let rules = &plan.model.model_events;
    let registers = &plan.model.model_event_registers;
    if rules.is_empty() {
        if let Some(register) = registers.first() {
            return Err(MantraError::Validation(format!(
                "model event register {} is declared, but the model declares no model event rule to \
                 set or read it (issue #326)",
                register.id.0
            )));
        }
        check_rule_leaves(plan)?;
        return Ok(CompiledModelEvents::default());
    }
    let first = &rules[0].id;
    // The compartments a rule may name, whichever kernel runs it: a closed form's own, or those of
    // the generic_ode `ScientificModel::compile` wrote it as (issues #326, #332).
    let compartments: Vec<SemanticId> = plan
        .kernel
        .compartment_names()
        .into_iter()
        .map(SemanticId)
        .collect();
    let unsupported = |what: &str| -> Result<CompiledModelEvents> {
        Err(refuse(
            first,
            format!(
                "not supported together with {what}: model-triggered events refuse this \
                 combination by name (native support is issue #332)"
            ),
        ))
    };
    // A closed form's lumped loop carries its own rules; a rule that needs the integrator meets a
    // `generic_ode`, which has no lumped loop (issue #183).
    if !plan.model.iov_lumped.is_empty() && matches!(plan.kernel, CompiledComponent::GenericOde(_))
    {
        return unsupported("lumped interoccasion variability (`iov_lumped`)");
    }
    if plan.model.population_mixture.is_some() {
        return unsupported("a population mixture");
    }
    if let CompiledComponent::GenericOde(ode) = &plan.kernel {
        if matches!(ode.dosing, crate::CompiledGenericOdeDosing::Transit { .. }) {
            return unsupported("transit dosing");
        }
    }
    // The stage chain's absorption state is reset whole or not at all, as a supplied reset of
    // the kernel is (issue #105), so a rule that names compartments is refused here by name; so is
    // one of a history, which stays in flight through a reset of compartments beside it.
    let absorbing = match &plan.kernel {
        CompiledComponent::TransitAbsorptionLinear(_) => {
            Some(("transit_absorption_linear", "absorption-stage state"))
        }
        CompiledComponent::MammillaryLinear(kernel) => kernel.dosing.absorption_model().map(|_| {
            (
                "a mammillary_linear absorption submodel",
                "absorption history",
            )
        }),
        _ => None,
    };
    if let CompiledComponent::MammillaryLinear(kernel) = &plan.kernel {
        if let crate::MammillaryDosing::Absorption { model } = &kernel.dosing {
            for rule in rules {
                check_submodel_dose(rule, model)?;
            }
        }
    }
    if let Some((kernel, history)) = absorbing {
        for rule in rules {
            for event in &rule.events {
                if let ModelEventAction::Reset {
                    compartments: ResetCompartments::Named(names),
                } = &event.action
                {
                    return Err(refuse(
                        &rule.id,
                        format!(
                            "resets {} alone: {kernel} supports only a reset of every \
                             compartment (`\"all\"`), because its {history} cannot be partially \
                             reset (issues #105, #332)",
                            names
                                .iter()
                                .map(|name| name.0.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    ));
                }
            }
        }
    }

    let mut declared: Vec<&SemanticId> = Vec::new();
    for register in registers {
        if register.id.0.is_empty() || register.id.0.contains("::") {
            return Err(MantraError::Validation(format!(
                "model event register `{}`: an id is non-empty and has no `::` (issue #326)",
                register.id.0
            )));
        }
        if declared.contains(&&register.id) {
            return Err(MantraError::Validation(format!(
                "model event register {} is declared more than once (issue #326)",
                register.id.0
            )));
        }
        if !register.initial.is_finite() {
            return Err(MantraError::Validation(format!(
                "model event register {}: initial value {} is not finite (issue #326)",
                register.id.0, register.initial
            )));
        }
        declared.push(&register.id);
    }
    let register_readers = check_rule_leaves(plan)?;

    let definitions = ResolvedUnitDefinitions::from_optional(plan.model.unit_definitions.as_ref())?;
    let seconds = definitions
        .signature("s")
        .map_err(|e| refuse(first, format!("time unit: {e}")))?;
    if let Some(conditions) =
        crate::condition_events::compile(plan, &compartments, &definitions, &seconds)?
    {
        return Ok(conditions);
    }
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
                let value = serde_json::to_value(expression.as_ref())
                    .map_err(|error| MantraError::Serialization(error.to_string()))?;
                let ExpressionReads {
                    states,
                    clocks,
                    processed,
                    leaves,
                    assessed,
                    ..
                } = ExpressionReads::of(&value, plan)?;
                let threshold_reads_register = match threshold {
                    EventValueSource::Individual { id } => register_readers.contains(id),
                    _ => false,
                };
                if leaves.contains("register") || assessed || threshold_reads_register {
                    return Err(refuse(
                        &rule.id,
                        "a threshold trigger reads a register or an assessment; its crossing is \
                         located on the flow of the amounts and the parameters alone (issue #326)",
                    ));
                }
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
                if let Some(unknown) = states.iter().find(|id| !compartments.contains(id)) {
                    return Err(refuse(
                        &rule.id,
                        format!("a threshold expression reads compartment {}, which the component does not declare", unknown.0),
                    ));
                }
                if matches!(threshold, EventValueSource::Expression { .. }) {
                    return Err(refuse(
                        &rule.id,
                        "a threshold is a literal or an individual parameter; it is read once, \
                         where the crossing is located",
                    ));
                }
                if rule.guard.is_some() && rule.lifecycle == Some(RuleLifecycle::Once) {
                    return Err(refuse(
                        &rule.id,
                        "a guarded threshold rule fires once (`lifecycle: once`): its first \
                         crossing is all that is located; keep the rule per anchor and set a \
                         register to remember that it acted (issue #326)",
                    ));
                }
                check_value(&rule.id, threshold, "threshold", plan, false)?;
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
            ModelEventTrigger::Condition { .. } => {
                unreachable!("a model with a condition is compiled by `condition_events`")
            }
        };
        let lifecycle = rule.lifecycle.unwrap_or(RuleLifecycle::PerAnchor);
        if let Some(guard) = &rule.guard {
            check_guard(&rule.id, guard, plan)?;
        }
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
                // A threshold's event may be at the crossing itself, and a `set` or a breakpoint
                // at its trigger's own instant (issue #326); every other event is strictly after
                // its trigger.
                matches!(trigger, CompiledTrigger::Threshold { .. })
                    || spec.action.may_be_immediate(),
            )?;
            for source in std::iter::once(&spec.delay)
                .chain(spec.repeat.as_ref().map(|repeat| &repeat.interval))
            {
                if let DelaySource::Individual { id } = source {
                    if register_readers.contains(id) {
                        return Err(refuse(
                            &rule.id,
                            format!(
                                "a delay reads individual parameter {}, which reads a register; \
                                 an event's time is a function of the parameters only (issue #326)",
                                id.0
                            ),
                        ));
                    }
                }
            }
            check_action(&rule.id, &spec.action, plan, &compartments, spec.state_read)?;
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
                    state_read: spec.state_read,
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
            guard: rule.guard.clone(),
        });
    }
    Ok(CompiledModelEvents {
        rules: compiled,
        conditions: Vec::new(),
        units,
        registers: registers.clone(),
        register_readers,
        decisions: None,
        condition_decisions: None,
    })
}

/// The leaves a rule's values read that are not literals or registers (issue #326).
const PARAMETER_LEAVES: &[&str] = &[
    "fixed",
    "random_effect",
    "individual",
    "omega",
    "sigma",
    "covariate",
    "has_covariate_occurred",
    "categorical_covariate_equals",
    "mixture_class_equals",
];

/// Leaves a rule never reads: the record-scoped data of a likelihood, and the processed values a
/// solve fills.
pub(crate) const RECORD_LEAVES: &[&str] = &[
    "prediction",
    "observation",
    "lloq",
    "uloq",
    "lag",
    "has_lag",
    "dt",
    "summary",
    "has_summary",
    "record_value",
    "has_record_value",
];

/// Refuses a `register` or `assessed` leaf where no rule reads it, an undeclared register or
/// endpoint, and an individual parameter that reads either and is reached from the dynamics, an
/// output, an endpoint, an initial state or a processed value; returns the individual parameters
/// that read a register (issue #326).
fn check_rule_leaves(plan: &ExecutableModelPlan) -> Result<std::collections::BTreeSet<SemanticId>> {
    use std::collections::BTreeSet;
    let model = serde_json::to_value(&plan.model)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    let mut leaves: Vec<(String, String, String)> = Vec::new();
    collect_leaves(&model, "", &mut leaves);
    if leaves
        .iter()
        .all(|(op, _, _)| op != "register" && op != "assessed")
    {
        return Ok(BTreeSet::new());
    }
    let registers: BTreeSet<&str> = plan
        .model
        .model_event_registers
        .iter()
        .map(|register| register.id.0.as_str())
        .collect();
    let endpoints: BTreeSet<&str> = plan
        .model
        .endpoints
        .iter()
        .map(|endpoint| endpoint.id.0.as_str())
        .collect();
    let refuse_leaf = |why: String| MantraError::Validation(format!("{why} (issue #326)"));
    for (op, name, path) in &leaves {
        match op.as_str() {
            "register" if !registers.contains(name.as_str()) => {
                return Err(refuse_leaf(format!(
                    "{path} reads register {name}, which `model_event_registers` does not declare"
                )))
            }
            "assessed" if !endpoints.contains(name.as_str()) => {
                return Err(refuse_leaf(format!(
                    "{path} reads what endpoint {name} assesses, but the model declares no such \
                     endpoint"
                )))
            }
            _ => {}
        }
    }
    // Where a leaf may sit: a rule's guard, value or set (`model_events`), or an individual
    // parameter's definition, which is checked by what reaches it.
    let in_rules = |path: &str| path.starts_with("/model_events");
    let in_definitions = |path: &str| path.starts_with("/individual_parameters");
    if let Some((op, name, path)) = leaves.iter().find(|(op, _, path)| {
        (op == "register" || op == "assessed") && !in_rules(path) && !in_definitions(path)
    }) {
        return Err(refuse_leaf(format!(
            "{path} reads `{op}` {name}; a register or an assessment is read by a model event rule \
             alone, never by the dynamics, an output, an endpoint, an initial state or a processed \
             value"
        )));
    }
    if let Some((_, name, path)) = leaves
        .iter()
        .find(|(op, _, path)| op == "assessed" && !path.contains("/guard/"))
    {
        return Err(refuse_leaf(format!(
            "{path} reads what endpoint {name} assesses outside a rule's guard; an assessment is \
             read by a guard only"
        )));
    }
    // The individual parameters each definition names, and which read a register.
    let definitions: BTreeMap<&str, &crate::Expression> = plan
        .model
        .individual_parameters
        .iter()
        .map(|parameter| (parameter.id.0.as_str(), &parameter.expression))
        .collect();
    let mut readers: BTreeSet<SemanticId> = BTreeSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (id, expression) in &definitions {
            if readers.contains(&SemanticId((*id).to_owned())) {
                continue;
            }
            let reads = !crate::expression_leaf_ids(expression, "register").is_empty()
                || crate::expression_leaf_ids(expression, "individual")
                    .iter()
                    .any(|other| readers.contains(other));
            if reads {
                readers.insert(SemanticId((*id).to_owned()));
                changed = true;
            }
        }
    }
    // Every individual parameter read outside a rule, a dose value or another definition is a
    // root of a continuous context.
    for (op, name, path) in &leaves {
        if op != "individual" || in_rules(path) || in_definitions(path) {
            continue;
        }
        let mut stack = vec![SemanticId(name.clone())];
        let mut seen = BTreeSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id.clone()) {
                continue;
            }
            if readers.contains(&id) {
                return Err(refuse_leaf(format!(
                    "individual parameter {} reads a register and is reached from {path}; a \
                     register is read by a model event rule or a dose value alone",
                    id.0
                )));
            }
            if let Some(expression) = definitions.get(id.0.as_str()) {
                stack.extend(crate::expression_leaf_ids(expression, "individual"));
            }
        }
    }
    Ok(readers)
}

/// Every leaf of `value` that names something, as `(op, name, JSON path)`: an expression's
/// `register`, `assessed` and `individual` leaves.
fn collect_leaves(value: &Value, path: &str, out: &mut Vec<(String, String, String)>) {
    match value {
        Value::Object(map) => {
            match map.get("op").and_then(Value::as_str) {
                Some(op @ ("register" | "individual")) => {
                    if let Some(id) = map.get("id").and_then(Value::as_str) {
                        out.push((op.to_owned(), id.to_owned(), path.to_owned()));
                    }
                }
                Some("assessed") => {
                    if let Some(endpoint) = map.get("endpoint").and_then(Value::as_str) {
                        out.push(("assessed".into(), endpoint.to_owned(), path.to_owned()));
                    }
                }
                _ => {}
            }
            for (key, child) in map {
                collect_leaves(child, &format!("{path}/{key}"), out);
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                collect_leaves(child, &format!("{path}/{index}"), out);
            }
        }
        _ => {}
    }
}

/// What a guard may compare (issue #326): literals, parameters, registers and assessments; never
/// the state directly (an endpoint's assessment reads it), the event time, a processed value or a
/// record's data. An equality compares literals and registers only: a value that moves with the
/// parameters is never equal to another but by rounding.
fn check_guard(rule: &SemanticId, guard: &RuleGuard, plan: &ExecutableModelPlan) -> Result<()> {
    if guard.any.is_empty() || guard.any.iter().any(|clause| clause.all.is_empty()) {
        return Err(refuse(
            rule,
            "a guard has at least one clause (`any`), and each clause at least one comparison \
             (`all`) (issue #326)",
        ));
    }
    for comparison in guard.any.iter().flat_map(|clause| &clause.all) {
        let mut moves = false;
        for side in [&comparison.lhs, &comparison.rhs] {
            let value = serde_json::to_value(side.as_ref())
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            let reads = ExpressionReads::of(&value, plan)?;
            if !reads.states.is_empty() {
                return Err(refuse(
                    rule,
                    "a guard reads a compartment amount (`state`) directly; it reads what an \
                     endpoint assesses (`assessed`) (issue #326)",
                ));
            }
            if reads.clocks || !reads.processed.is_empty() {
                return Err(refuse(
                    rule,
                    "a guard reads the event time or a processed value; it compares literals, \
                     parameters, registers and assessments (issue #326)",
                ));
            }
            if let Some(op) = reads
                .leaves
                .iter()
                .find(|op| RECORD_LEAVES.contains(&op.as_str()))
            {
                return Err(refuse(
                    rule,
                    format!("a guard reads `{op}`, a record's data (issue #326)"),
                ));
            }
            for id in &reads.visited {
                check_individual(rule, &SemanticId(id.clone()), "a guard", plan, false)?;
            }
            moves |= reads.assessed
                || reads
                    .leaves
                    .iter()
                    .any(|op| PARAMETER_LEAVES.contains(&op.as_str()));
        }
        if moves && comparison.cmp == crate::SelectComparison::Eq {
            return Err(refuse(
                rule,
                "a guard's `eq` compares literals and registers only; a value that moves with the \
                 parameters equals another by rounding alone (use `gt` or `ge`) (issue #326)",
            ));
        }
    }
    Ok(())
}

/// The compartments an expression reads, and whether it reads the event time or a clock.
/// What a threshold expression reads, through the individual parameters it names as well.
#[derive(Default)]
pub(crate) struct ExpressionReads {
    pub(crate) states: Vec<SemanticId>,
    pub(crate) clocks: bool,
    /// The processed values it reads (issue #326: a crossing is located on the flow, before a
    /// value read inside the solve is available).
    pub(crate) processed: Vec<String>,
    pub(crate) visited: Vec<String>,
    /// Whether it reads what an endpoint assesses.
    pub(crate) assessed: bool,
    /// Every operation it applies, through the individual parameters it reads.
    pub(crate) leaves: std::collections::BTreeSet<String>,
}

impl ExpressionReads {
    pub(crate) fn of(value: &Value, plan: &ExecutableModelPlan) -> Result<Self> {
        let mut reads = Self::default();
        reads.walk(value, plan)?;
        Ok(reads)
    }

    fn walk(&mut self, value: &Value, plan: &ExecutableModelPlan) -> Result<()> {
        match value {
            Value::Object(map) => {
                let id = map.get("id").and_then(Value::as_str);
                if let Some(op) = map.get("op").and_then(Value::as_str) {
                    self.leaves.insert(op.to_owned());
                }
                match map.get("op").and_then(Value::as_str) {
                    Some("assessed") => self.assessed = true,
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
        TimeAnchor::Event { .. } => "event",
        TimeAnchor::AtRisk { .. } => "at_risk",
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
        DelaySource::Individual { id } => check_individual(rule, id, what, plan, false),
        DelaySource::Expression { .. } => Err(refuse(
            rule,
            format!(
                "{what} is an expression, which only an event after a `condition` trigger takes; \
                 name an individual parameter (issue #479)"
            ),
        )),
    }
}

pub(crate) fn check_individual(
    rule: &SemanticId,
    id: &SemanticId,
    what: &str,
    plan: &ExecutableModelPlan,
    state_read: bool,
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
    if plan.event_scoped_parameters.contains(id) && !state_read {
        return Err(refuse(
            rule,
            format!(
                "{what} reads individual parameter {}, which reads the compartment state; only a \
                 generated event's value reads the state, and it declares which (`state_read`: \
                 `at_trigger` or `before_application`, issue #326)",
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

/// Checks a generated event's value; returns whether it reads the compartment state.
fn check_value(
    rule: &SemanticId,
    source: &EventValueSource,
    what: &str,
    plan: &ExecutableModelPlan,
    state_read: bool,
) -> Result<bool> {
    match source {
        EventValueSource::Literal { value } if !value.is_finite() => {
            Err(refuse(rule, format!("{what} {value} is not finite")))
        }
        EventValueSource::Literal { .. } => Ok(false),
        EventValueSource::Individual { id } => {
            check_individual(rule, id, what, plan, state_read)?;
            Ok(plan.event_scoped_parameters.contains(id))
        }
        EventValueSource::Expression { expression } => {
            let value = serde_json::to_value(expression.as_ref())
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            let reads = ExpressionReads::of(&value, plan)?;
            if reads.clocks || !reads.processed.is_empty() || reads.assessed {
                return Err(refuse(
                    rule,
                    format!(
                        "{what} reads the event time, a processed value or an assessment; a \
                         generated event's value reads literals, parameters, registers and (with \
                         `state_read`) the compartment amounts (issue #326)"
                    ),
                ));
            }
            if let Some(op) = reads
                .leaves
                .iter()
                .find(|op| RECORD_LEAVES.contains(&op.as_str()))
            {
                return Err(refuse(
                    rule,
                    format!("{what} reads `{op}`, a record's data (issue #326)"),
                ));
            }
            let mut reads_state = !reads.states.is_empty();
            for id in &reads.visited {
                let id = SemanticId(id.clone());
                check_individual(rule, &id, what, plan, state_read)?;
                reads_state |= plan.event_scoped_parameters.contains(&id);
            }
            if !reads.states.is_empty() && !state_read {
                return Err(refuse(
                    rule,
                    format!(
                        "{what} reads the compartment amounts; it declares which state it reads \
                         (`state_read`: `at_trigger` or `before_application`, issue #326)"
                    ),
                ));
            }
            if let crate::CompiledComponent::GenericOde(ode) = &plan.kernel {
                let model = &ode.compartments[..ode.compartments.len() - ode.quadratures];
                if let Some(unknown) = reads.states.iter().find(|id| !model.contains(id)) {
                    return Err(refuse(
                        rule,
                        format!(
                            "{what} reads compartment {}, which the component does not declare",
                            unknown.0
                        ),
                    ));
                }
            }
            Ok(reads_state)
        }
    }
}

fn check_action(
    rule: &SemanticId,
    action: &ModelEventAction,
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    state_read: Option<StateRead>,
) -> Result<()> {
    let declared = state_read.is_some();
    let unused = || {
        Err(refuse(
            rule,
            format!(
                "a {} event declares `state_read`, but none of its values reads the compartment \
                 amounts (issue #326)",
                action.kind()
            ),
        ))
    };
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
            plan.kernel.route_table().admit(shape).map_err(|e| {
                refuse(
                    rule,
                    format!("a generated dose the component does not accept: {e}"),
                )
            })?;
            let mut reads_state = check_value(rule, amount, "dose amount", plan, declared)?;
            if let EventValueSource::Literal { value } = amount {
                if *value < 0.0 {
                    return Err(refuse(rule, format!("dose amount {value} is negative")));
                }
            }
            if let Some(bioavailability) = bioavailability {
                reads_state |= check_value(
                    rule,
                    bioavailability,
                    "dose bioavailability",
                    plan,
                    declared,
                )?;
            }
            if declared && !reads_state {
                return unused();
            }
            Ok(())
        }
        ModelEventAction::Reset {
            compartments: reset,
        } => {
            if let ResetCompartments::Named(names) = reset {
                for name in names {
                    if !compartments.contains(name) {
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
            if declared {
                return unused();
            }
            Ok(())
        }
        ModelEventAction::Breakpoint if declared => unused(),
        ModelEventAction::Breakpoint => Ok(()),
        ModelEventAction::Set { register, value } => {
            if declared {
                return unused();
            }
            if !plan
                .model
                .model_event_registers
                .iter()
                .any(|declared| declared.id == *register)
            {
                return Err(refuse(
                    rule,
                    format!(
                        "sets register {}, which `model_event_registers` does not declare (issue \
                         #326)",
                        register.0
                    ),
                ));
            }
            let json = serde_json::to_value(value.as_ref())
                .map_err(|error| MantraError::Serialization(error.to_string()))?;
            let reads = ExpressionReads::of(&json, plan)?;
            if let Some(op) = reads.leaves.iter().find(|op| {
                PARAMETER_LEAVES.contains(&op.as_str())
                    || RECORD_LEAVES.contains(&op.as_str())
                    || matches!(
                        op.as_str(),
                        "state" | "assessed" | "processed" | "has_processed"
                    )
            }) {
                return Err(refuse(
                    rule,
                    format!(
                        "sets register {} to a value that reads `{op}`; a register's value is an \
                         expression of literals and registers, so it carries no derivative (issue \
                         #326)",
                        register.0
                    ),
                ));
            }
            if reads.clocks {
                return Err(refuse(
                    rule,
                    format!(
                        "sets register {} to a value that reads the event time (issue #326)",
                        register.0
                    ),
                ));
            }
            Ok(())
        }
        ModelEventAction::Assign { .. } => Err(refuse(
            rule,
            "gives compartments new amounts (`assign`), which follows a `condition` trigger only; \
             use a `reset`, or a dose (issue #479)",
        )),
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
        ModelEventTrigger::Condition { .. } => {
            return Err(leaf_error(
                rule_id,
                "the rule is triggered by a condition, whose instants are found on the solve and \
                 are not an anchored clock; give a compartment whose rate is zero a new amount in \
                 the event, and read that (issue #479)",
            ));
        }
    };
    let clock = |op: &str| json!({"op": op, "anchor": anchor, "select": select, "side": "after", "unit": unit_json});
    let term_json = |coefficient: f64, source: &DelaySource| -> Value {
        match source {
            DelaySource::Expression { expression } => {
                let read = json!(expression);
                json!({"op": "multiply",
                       "args": [{"op": "constant", "value": coefficient}, read]})
            }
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
