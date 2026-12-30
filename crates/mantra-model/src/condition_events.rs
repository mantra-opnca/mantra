//! Rules triggered by a condition (issue #479): each time a declared condition turns from false to
//! true, one event gives compartments new amounts, at once or after a delay.
//!
//! These are the events of the systems biology formats (SBML Level 3 Version 2, section 4.11), and
//! differ from the other rules of [`crate::model_events`] in what may turn them: the flow, time, or
//! the amounts another rule of the same instant has just given. So they are carried out one at a
//! time, each followed by a new reading of every condition, and no order fixed in advance holds
//! them. A model has rules of this kind or of the others, never both, and every other rule's
//! schedule is what it was.
//!
//! What may be read: a condition, a `precedence`, a delay and a value read the compartment amounts,
//! the parameters and the event time. No register, assessment, processed value, record's data or
//! anchored clock.

use std::collections::BTreeSet;

use mantra_types::unit_definitions::ResolvedUnitDefinitions;
use mantra_types::units::UnitSignature;
use mantra_types::{MantraError, Result, SemanticId, Unit};

use crate::model_events::{
    refuse, CompiledModelEvents, DelaySource, ExpressionReads, ModelEventAction, ModelEventRule,
    ModelEventTrigger, RuleGuard, StateRead, RECORD_LEAVES,
};
use crate::{CompiledComponent, ExecutableModelPlan, Expression};

/// One rule triggered by a condition.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledCondition {
    pub id: SemanticId,
    /// The rule's position in declaration order.
    pub position: usize,
    pub when: RuleGuard,
    /// What `when` counts as before the state start.
    pub initial_value: bool,
    pub persistent: bool,
    pub precedence: Option<Expression>,
    pub delay: DelaySource,
    /// The amounts the event gives, by position among the component's compartments.
    pub targets: Vec<(usize, Expression)>,
    /// At which instant the values are read: where the rule fires, or where the event is applied.
    pub read: StateRead,
    /// The covariates its expressions read, themselves or through an individual parameter.
    pub covariates: BTreeSet<SemanticId>,
}

/// What a subject's conditions were found to do on its trajectory, as a solve carries it out. The
/// decision pass of `mantra-engine` fills it; no plan `compile()` produces holds one.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConditionDecisions {
    /// In the order they come. Two may share a time: the second's condition turned true at once.
    pub instants: Vec<DecidedInstant>,
    pub firings: Vec<DecidedFiring>,
}

/// One instant at which a rule fires or an event is applied.
#[derive(Debug, Clone, PartialEq)]
pub struct DecidedInstant {
    pub time: f64,
    /// Where the instant comes from. Several are one instant only where they move together.
    pub sources: Vec<InstantSource>,
    /// In the order they are carried out.
    pub operations: Vec<InstantOperation>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstantSource {
    /// The state start.
    Start,
    /// Comparison `comparison` of clause `clause` of rule `rule` changes its answer on the flow.
    Turn {
        rule: usize,
        clause: usize,
        comparison: usize,
    },
    /// The delay of a firing at an earlier instant has passed.
    Delay { firing: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstantOperation {
    /// The firing's rule fires: its delay, and values read `at_trigger`, are evaluated.
    Fire { firing: usize },
    /// The firing's event gives its compartments their new amounts, all at once.
    Apply { firing: usize },
}

/// One firing of a rule.
#[derive(Debug, Clone, PartialEq)]
pub struct DecidedFiring {
    pub rule: usize,
    pub fired_at: f64,
    /// When its event is due: `fired_at` and the delay.
    pub due: f64,
    /// Whether its condition turned false before the event was due, where it is not `persistent`.
    pub cancelled: bool,
    /// The amounts it gave, where it was applied.
    pub given: Option<Vec<f64>>,
}

/// Clocks other than the event time: each is anchored to a record of the subject.
const ANCHORED_CLOCKS: &[&str] = &[
    "time_since",
    "time_until",
    "nominal_time",
    "regimen_cycle_time",
    "phase",
    "calendar",
    "has_time_anchor",
];

/// Leaves no condition rule reads, whatever part of it holds them.
const REFUSED_LEAVES: &[(&str, &str)] = &[
    ("register", "a register"),
    (
        "model_event_reached",
        "whether another rule's event has come",
    ),
    ("delayed", "a delayed state"),
];

/// Compiles the plan's rules where they are triggered by conditions; `None` where none is.
pub(crate) fn compile(
    plan: &ExecutableModelPlan,
    compartments: &[SemanticId],
    definitions: &ResolvedUnitDefinitions,
    seconds: &UnitSignature,
) -> Result<Option<CompiledModelEvents>> {
    let rules = &plan.model.model_events;
    let conditional =
        |rule: &&ModelEventRule| matches!(rule.trigger, ModelEventTrigger::Condition { .. });
    let Some(first) = rules.iter().find(conditional) else {
        return Ok(None);
    };
    if let Some(other) = rules.iter().find(|rule| !conditional(rule)) {
        return Err(refuse(
            &other.id,
            format!(
                "stands beside rule {}, which a condition triggers; a model's rules are all \
                 triggered by conditions or none is, because a condition's events are ordered as \
                 they come and the others' by a schedule (issue #479)",
                first.id.0
            ),
        ));
    }
    refuse_surroundings(plan, &first.id)?;
    let mut units: Vec<Unit> = Vec::new();
    let mut conditions: Vec<CompiledCondition> = Vec::new();
    for (position, rule) in rules.iter().enumerate() {
        if rule.id.0.is_empty() || rule.id.0.contains("::") {
            return Err(refuse(&rule.id, "an id is non-empty and has no `::`"));
        }
        if conditions.iter().any(|other| other.id == rule.id) {
            return Err(refuse(&rule.id, "declared more than once"));
        }
        for (declared, field, instead) in [
            (
                rule.priority.is_some(),
                "priority",
                "the trigger's `precedence` orders its events",
            ),
            (
                rule.lifecycle.is_some(),
                "lifecycle",
                "it fires each time its condition turns true",
            ),
            (
                rule.guard.is_some(),
                "guard",
                "the condition says when it fires",
            ),
        ] {
            if declared {
                return Err(refuse(
                    &rule.id,
                    format!(
                        "declares `{field}`, which a rule triggered by a condition does not take: \
                         {instead} (issue #479)"
                    ),
                ));
            }
        }
        let ModelEventTrigger::Condition {
            when,
            initial_value,
            persistent,
            precedence,
        } = &rule.trigger
        else {
            unreachable!("every rule has a condition (above)")
        };
        if when.any.is_empty() || when.any.iter().any(|clause| clause.all.is_empty()) {
            return Err(refuse(
                &rule.id,
                "a condition has at least one clause (`any`), and each clause at least one \
                 comparison (`all`) (issue #479)",
            ));
        }
        let reads = Readable {
            plan,
            rule: &rule.id,
            compartments,
            covariates: Default::default(),
        };
        for comparison in when.any.iter().flat_map(|clause| &clause.all) {
            reads.moves(&comparison.lhs, "its condition")?;
            reads.moves(&comparison.rhs, "its condition")?;
        }
        if let Some(precedence) = precedence {
            reads.moves(precedence, "its precedence")?;
        }
        let [event] = rule.events.as_slice() else {
            return Err(refuse(
                &rule.id,
                format!(
                    "emits {} events; a rule triggered by a condition emits one (issue #479)",
                    rule.events.len()
                ),
            ));
        };
        if event.repeat.is_some() {
            return Err(refuse(
                &rule.id,
                "repeats its event; a rule triggered by a condition emits one (issue #479)",
            ));
        }
        let signature = definitions
            .signature(&event.unit.symbol)
            .map_err(|e| refuse(&rule.id, format!("unit `{}`: {e}", event.unit.symbol)))?;
        if !signature.is_commensurable(seconds) {
            return Err(refuse(
                &rule.id,
                format!("delay unit `{}` is not a unit of time", event.unit.symbol),
            ));
        }
        if !units.contains(&event.unit) {
            units.push(event.unit.clone());
        }
        match &event.delay {
            DelaySource::Literal { value } if !(value.is_finite() && *value >= 0.0) => {
                return Err(refuse(
                    &rule.id,
                    format!("delay {value} is not a finite number of zero or more"),
                ));
            }
            DelaySource::Literal { .. } => {}
            DelaySource::Individual { id } => {
                reads.moves(&Expression::Individual { id: id.clone() }, "its delay")?;
            }
            DelaySource::Expression { expression } => {
                reads.moves(expression, "its delay")?;
            }
        }
        let ModelEventAction::Assign { targets } = &event.action else {
            return Err(refuse(
                &rule.id,
                format!(
                    "emits a `{}` event; a rule triggered by a condition gives compartments new \
                     amounts (`assign`) (issue #479)",
                    event.action.kind()
                ),
            ));
        };
        let mut given: Vec<(usize, Expression)> = Vec::new();
        let mut values_move = false;
        for target in targets {
            let Some(index) = compartments
                .iter()
                .position(|compartment| *compartment == target.compartment)
            else {
                return Err(refuse(
                    &rule.id,
                    format!(
                        "gives compartment {} an amount, which the component does not declare",
                        target.compartment.0
                    ),
                ));
            };
            if given.iter().any(|(other, _)| *other == index) {
                return Err(refuse(
                    &rule.id,
                    format!("gives compartment {} two amounts", target.compartment.0),
                ));
            }
            values_move |= reads.moves(&target.value, "an amount it gives")?;
            given.push((index, target.value.as_ref().clone()));
        }
        let read = match (event.state_read, values_move) {
            (Some(read), true) => read,
            (None, false) => StateRead::BeforeApplication,
            (None, true) => {
                return Err(refuse(
                    &rule.id,
                    "gives an amount that reads the compartment amounts or the event time, and \
                     does not declare at which instant (`state_read`: `at_trigger` or \
                     `before_application`) (issue #479)",
                ));
            }
            (Some(_), false) => {
                return Err(refuse(
                    &rule.id,
                    "declares `state_read`, but no amount it gives reads the compartment amounts \
                     or the event time (issue #479)",
                ));
            }
        };
        conditions.push(CompiledCondition {
            id: rule.id.clone(),
            position,
            when: when.clone(),
            initial_value: *initial_value,
            persistent: *persistent,
            precedence: precedence.as_deref().cloned(),
            delay: event.delay.clone(),
            targets: given,
            read,
            covariates: reads.covariates.into_inner(),
        });
    }
    Ok(Some(CompiledModelEvents {
        conditions,
        units,
        ..CompiledModelEvents::default()
    }))
}

/// Refuses, by name, the parts of a model a condition's events are not carried beside.
fn refuse_surroundings(plan: &ExecutableModelPlan, rule: &SemanticId) -> Result<()> {
    let beside = |what: &str| {
        Err(refuse(
            rule,
            format!("is triggered by a condition, which is not carried beside {what} (issue #479)"),
        ))
    };
    if !matches!(plan.kernel, CompiledComponent::GenericOde(_)) {
        return beside("a component other than a `generic_ode`");
    }
    if plan
        .model
        .random_effects
        .iter()
        .any(|block| block.level != crate::RandomEffectLevel::Subject)
    {
        return beside("random effects above or below the subject level");
    }
    if !plan.model.model_event_registers.is_empty() {
        return beside(
            "model event registers; a compartment whose rate is zero remembers a number",
        );
    }
    if !plan.model.processed_values.is_empty() {
        return beside("processed values");
    }
    if plan
        .model
        .dose_value_blocks()
        .iter()
        .any(|(_, values)| !values.is_empty())
    {
        return beside("dose values the model supplies (`dose_values`)");
    }
    Ok(())
}

/// Checks what the expressions of one rule read.
struct Readable<'a> {
    plan: &'a ExecutableModelPlan,
    rule: &'a SemanticId,
    compartments: &'a [SemanticId],
    covariates: std::cell::RefCell<BTreeSet<SemanticId>>,
}

impl Readable<'_> {
    /// Refuses a leaf `expression` may not read; says whether it moves along the solve (it reads a
    /// compartment amount or the event time, itself or through an individual parameter).
    fn moves(&self, expression: &Expression, what: &str) -> Result<bool> {
        let value = serde_json::to_value(expression)
            .map_err(|error| MantraError::Serialization(error.to_string()))?;
        let reads = ExpressionReads::of(&value, self.plan)?;
        let refused = |leaf: &str| {
            Err(refuse(
                self.rule,
                format!(
                    "{what} reads {leaf}; a rule triggered by a condition reads the compartment \
                     amounts, the parameters and the event time (`time`) (issue #479)"
                ),
            ))
        };
        if let Some(id) = reads.visited.iter().find(|id| {
            !self
                .plan
                .individual_parameter_definitions
                .contains_key(&SemanticId((*id).clone()))
        }) {
            return refused(&format!("individual parameter {id}, which is not declared"));
        }
        if let Some(id) = reads
            .states
            .iter()
            .find(|id| !self.compartments.contains(id))
        {
            return refused(&format!(
                "compartment {}, which the component does not declare",
                id.0
            ));
        }
        if reads.assessed {
            return refused("what an endpoint assesses (`assessed`)");
        }
        if let Some(id) = reads.processed.first() {
            return refused(&format!("processed value {id}"));
        }
        for op in &reads.leaves {
            if op.contains("categorical_covariate") || op == "categorical_select" {
                return refused(&format!("a categorical covariate itself (`{op}`)"));
            }
            if ANCHORED_CLOCKS.contains(&op.as_str()) {
                return refused(&format!("an anchored clock (`{op}`)"));
            }
            if RECORD_LEAVES.contains(&op.as_str()) {
                return refused(&format!("a record's data (`{op}`)"));
            }
            if let Some((_, name)) = REFUSED_LEAVES.iter().find(|(leaf, _)| leaf == op) {
                return refused(name);
            }
        }
        let definitions = reads.visited.iter().filter_map(|id| {
            self.plan
                .individual_parameter_definitions
                .get(&SemanticId(id.clone()))
        });
        for read in std::iter::once(expression).chain(definitions) {
            self.covariates
                .borrow_mut()
                .extend(crate::expression_leaf_ids(read, "covariate"));
        }
        Ok(!reads.states.is_empty() || reads.leaves.contains("time"))
    }
}
