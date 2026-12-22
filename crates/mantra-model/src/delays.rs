//! Delay differential equations with constant lags (issue #22, DDE slice 1;
//! `docs/differential-dde.md`).
//!
//! A `generic_ode` derivative may read a state at an earlier time, `x_j(t - tau)`, through the
//! `delayed` leaf. `tau` is a positive constant: a literal, or a fixed parameter (an estimated lag,
//! whose derivative the engine carries). Each state a delayed leaf reads declares its `history`,
//! the values it held before the subject's state start; nothing is assumed for it. The engine
//! solves the system by the method of steps (`mantra-engine`'s `ode/delay_driver.rs`).
//!
//! The leaf lowers in the right-hand-side tape to a synthetic `fixed` slot named by [`slot`], which
//! the method-of-steps driver fills at every evaluation with the interpolated past value and its
//! first-order derivative. Every other evaluator finds the slot unset and refuses the plan by name.
//!
//! Refused by name at compilation: a delayed leaf outside a `generic_ode` component's derivatives
//! (an individual parameter, an output, a likelihood, an initial value, a dose value, a processed
//! value, a model event), a non-positive or non-finite literal lag, a lag parameter whose domain
//! admits zero or a negative value, a lag read through anything but a literal or a fixed
//! parameter (a state-dependent, time-dependent or individual lag), a delayed state without a
//! declared history, a history for a state no delayed leaf reads, and the features the slice does
//! not carry: transit dosing, processed values, model-triggered events, model-sourced dose values
//! and nonsmooth clock switches in the dynamics.

use crate::{
    DualNumber, ExecutableModelPlan, Expression, InitialValueSource, ParameterDomain,
    PopulationParameter, ScientificModel, SemanticId, Unit,
};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The prefix of every synthetic slot a delayed read lowers to.
pub const DELAYED_SLOT_PREFIX: &str = "__delayed::";

/// One delayed state read, `x_state(t - lag)`, as authored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DelayedState {
    /// The compartment of the same `generic_ode` component whose past value is read.
    pub state: SemanticId,
    /// The constant lag.
    pub lag: DelayLag,
    /// UCUM, a time; must equal the events' declared time unit in scale (checked at binding, as
    /// a `time` leaf's is), so a lag is never read in the wrong unit.
    pub unit: Unit,
}

/// A constant lag: a literal, or a fixed parameter (estimated or held).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum DelayLag {
    Literal { value: f64 },
    Fixed { id: SemanticId },
}

/// The values a state held before the subject's state start, read by a delayed leaf whose time
/// lies before it. Declared per state; never assumed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StateHistory {
    /// A literal, or an individual parameter evaluated at the past instant: its `time` leaf reads
    /// that instant, so the history may be a function of time and of the parameters. It may not
    /// read a state, a delayed state or any clock but `time`.
    Value { value: InitialValueSource },
    /// Declared values at offsets from the state start (each at most zero, strictly increasing,
    /// the last exactly zero), in `unit`, interpolated as declared. The offsets are relative to
    /// each subject's state start, so the declaration is part of the model and holds no dataset
    /// time.
    Series {
        unit: Unit,
        offsets: Vec<f64>,
        values: Vec<f64>,
        interpolation: HistoryInterpolation,
    },
}

/// How a history series is read between its offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HistoryInterpolation {
    /// The value at an offset holds until the next one (right-continuous).
    Step,
    /// Linear between consecutive offsets.
    Linear,
}

/// A compiled lag.
#[derive(Debug, Clone, PartialEq)]
pub enum CompiledLag {
    Literal(f64),
    Fixed(SemanticId),
}

impl CompiledLag {
    /// The lag over the carrier of `fixed`: a literal has no derivative; a parameter lag is the
    /// seeded parameter itself, so its derivative is `d tau / d p`.
    pub fn forward<T: DualNumber>(
        &self,
        fixed: &BTreeMap<SemanticId, T>,
        dimension: usize,
    ) -> Result<T> {
        match self {
            CompiledLag::Literal(value) => Ok(T::constant(*value, dimension)),
            CompiledLag::Fixed(id) => fixed.get(id).cloned().ok_or_else(|| {
                MantraError::Validation(format!("unresolved delay lag parameter {}", id.0))
            }),
        }
    }

    /// Whether the lag can move with a parameter.
    pub fn is_parameter(&self) -> bool {
        matches!(self, CompiledLag::Fixed(_))
    }
}

/// One distinct `(state, lag)` read the dynamics make.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledDelayedRead {
    /// The compartment index of the state read.
    pub state: usize,
    /// The index into [`CompiledDelays::lags`].
    pub lag: usize,
    /// The synthetic `fixed` slot the tape reads the delayed value from.
    pub slot: SemanticId,
}

/// The delays a `generic_ode` component declares.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledDelays {
    /// The distinct lags, in first-read order.
    pub lags: Vec<CompiledLag>,
    /// The distinct delayed reads, in first-read order.
    pub reads: Vec<CompiledDelayedRead>,
    /// Each compartment's declared history, `Some` exactly for the states a delayed leaf reads.
    pub histories: Vec<Option<StateHistory>>,
}

impl CompiledDelays {
    /// What `inspect-model` reports: each delayed read with its lag, each declared history's kind,
    /// and the driver and orders that run it.
    pub fn summary(&self, compartments: &[SemanticId]) -> serde_json::Value {
        let lag = |k: usize| match &self.lags[k] {
            CompiledLag::Literal(value) => serde_json::json!({"literal": value}),
            CompiledLag::Fixed(id) => serde_json::json!({"parameter": id.0}),
        };
        let reads: Vec<serde_json::Value> = self
            .reads
            .iter()
            .map(|read| {
                serde_json::json!({
                    "state": compartments[read.state].0,
                    "lag": lag(read.lag),
                })
            })
            .collect();
        let histories: serde_json::Map<String, serde_json::Value> = self
            .histories
            .iter()
            .enumerate()
            .filter_map(|(i, history)| {
                history.as_ref().map(|history| {
                    let kind = match history {
                        StateHistory::Value { .. } => "value",
                        StateHistory::Series { .. } => "series",
                    };
                    (compartments[i].0.clone(), serde_json::json!(kind))
                })
            })
            .collect();
        serde_json::json!({
            "reads": reads,
            "histories": histories,
            "solved_by": "the method of steps on bdf or tsit45 (issue #22, DDE slice 1)",
            "derivative_orders": ["value", "first", "second", "higher"],
        })
    }
}

/// The synthetic `fixed` slot a delayed read lowers to.
pub fn slot(read: &DelayedState) -> SemanticId {
    SemanticId(format!(
        "{DELAYED_SLOT_PREFIX}{}::{}",
        read.state.0,
        lag_key(&read.lag)
    ))
}

/// Whether `id` is a delayed read's synthetic slot.
pub fn is_delayed_slot(id: &SemanticId) -> bool {
    id.0.starts_with(DELAYED_SLOT_PREFIX)
}

/// The error a delayed slot met outside the method-of-steps driver gives: the plan was handed to
/// an evaluator that does not carry delays.
pub fn not_carried(id: &SemanticId) -> MantraError {
    MantraError::Unsupported(format!(
        "the dynamics read a delayed state ({}), which only the method-of-steps driver evaluates \
(issue #22): the per-subject value, first-, second- and higher-order solves on bdf or tsit45; \
this evaluator does not carry delays",
        id.0.trim_start_matches(DELAYED_SLOT_PREFIX)
    ))
}

fn lag_key(lag: &DelayLag) -> String {
    match lag {
        DelayLag::Literal { value } => format!("literal:{value:?}"),
        DelayLag::Fixed { id } => format!("fixed:{}", id.0),
    }
}

fn refuse(message: impl std::fmt::Display) -> MantraError {
    MantraError::Validation(format!(
        "delay differential equation (issue #22): {message}"
    ))
}

/// Every delayed read in `expression`, in pre-order.
pub fn delayed_reads(expression: &Expression) -> Vec<DelayedState> {
    let mut out = Vec::new();
    if let Ok(value) = serde_json::to_value(expression) {
        collect(&value, &mut out);
    }
    out
}

fn collect(value: &serde_json::Value, out: &mut Vec<DelayedState>) {
    match value {
        serde_json::Value::Object(map) => {
            if map.get("op").and_then(serde_json::Value::as_str) == Some("delayed") {
                let mut fields = map.clone();
                fields.remove("op");
                if let Ok(read) = serde_json::from_value(serde_json::Value::Object(fields)) {
                    out.push(read);
                }
                return;
            }
            map.values().for_each(|child| collect(child, out));
        }
        serde_json::Value::Array(items) => items.iter().for_each(|child| collect(child, out)),
        _ => {}
    }
}

fn contains_delayed(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Object(map) => {
            map.get("op").and_then(serde_json::Value::as_str) == Some("delayed")
                || map.values().any(contains_delayed)
        }
        serde_json::Value::Array(items) => items.iter().any(contains_delayed),
        _ => false,
    }
}

/// Whether `model` declares a delayed read or a state history anywhere.
pub fn declares_delays(model: &ScientificModel) -> bool {
    model.components.iter().any(|component| {
        matches!(component, crate::StructuralComponent::GenericOde { history, .. } if !history.is_empty())
    }) || serde_json::to_value(model)
        .map(|value| contains_delayed(&value))
        .unwrap_or(false)
}

/// The units a model's delays declare (each lag's and each history series'), for the binding's
/// clock-unit rule.
pub(crate) fn declared_units(model: &ScientificModel) -> Vec<Unit> {
    let mut out: Vec<Unit> = Vec::new();
    for component in &model.components {
        if let crate::StructuralComponent::GenericOde { history, .. } = component {
            for declared in history.values() {
                if let StateHistory::Series { unit, .. } = declared {
                    if !out.contains(unit) {
                        out.push(unit.clone());
                    }
                }
            }
        }
    }
    out
}

/// Compiles a `generic_ode` component's delays: `None` where it declares none.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile(
    model: &ScientificModel,
    component: &SemanticId,
    compartments: &[SemanticId],
    derivatives: &[Expression],
    history: &BTreeMap<SemanticId, StateHistory>,
    definitions: &BTreeMap<SemanticId, Expression>,
    transit: bool,
    clock_switches: bool,
) -> Result<Option<CompiledDelays>> {
    refuse_misplaced(model)?;
    let reads: Vec<DelayedState> = derivatives.iter().flat_map(delayed_reads).collect();
    compile_reads(
        model,
        component,
        compartments,
        reads,
        history,
        definitions,
        transit,
        clock_switches,
    )
}

/// Refuses a delayed leaf anywhere but directly inside a `generic_ode` component's derivatives.
/// Run first in compilation, before any other evaluator meets the leaf and names it less clearly.
pub(crate) fn refuse_misplaced(model: &ScientificModel) -> Result<()> {
    if let Ok(mut value) = serde_json::to_value(model) {
        if let Some(components) = value
            .get_mut("components")
            .and_then(serde_json::Value::as_array_mut)
        {
            for entry in components {
                if let Some(map) = entry.as_object_mut() {
                    map.remove("derivatives");
                    map.remove("history");
                }
            }
        }
        if contains_delayed(&value) {
            return Err(refuse(
                "a `delayed` state read is legal only inside a generic_ode component's \
derivatives, read directly there; an individual parameter, an output, a likelihood, an initial \
value, a dose value, a processed value and a model event may not read one",
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compile_reads(
    model: &ScientificModel,
    component: &SemanticId,
    compartments: &[SemanticId],
    reads: Vec<DelayedState>,
    history: &BTreeMap<SemanticId, StateHistory>,
    definitions: &BTreeMap<SemanticId, Expression>,
    transit: bool,
    clock_switches: bool,
) -> Result<Option<CompiledDelays>> {
    if reads.is_empty() {
        if let Some(state) = history.keys().next() {
            return Err(refuse(format!(
                "component {} declares a history for {} but no derivative reads a delayed state",
                component.0, state.0
            )));
        }
        return Ok(None);
    }
    if transit {
        return Err(refuse(format!(
            "component {} reads a delayed state and declares transit dosing, whose input the \
method-of-steps driver does not carry",
            component.0
        )));
    }
    if !model.processed_values.is_empty() {
        return Err(refuse(
            "a model with delayed state reads may not declare processed values in this slice",
        ));
    }
    if !model.model_events.is_empty() {
        return Err(refuse(
            "a model with delayed state reads may not declare model-triggered events in this slice",
        ));
    }
    if model
        .dose_value_blocks()
        .into_iter()
        .any(|(_, values)| !values.is_empty())
    {
        return Err(refuse(
            "a model with delayed state reads may not declare model-sourced dose values in this \
slice: a dose time, amount or rate that moves with the parameters would move every propagated \
discontinuity with it",
        ));
    }
    if model.gauss_hermite_cohort.is_some() {
        return Err(refuse(
            "a model with delayed state reads may not declare a gauss_hermite_cohort in this \
slice: its desugaring substitutes fixed parameters, which a lag parameter would not follow",
        ));
    }
    if clock_switches {
        return Err(refuse(
            "a model with delayed state reads may not switch its dynamics on a clock in this \
slice",
        ));
    }
    let parameters: BTreeMap<&SemanticId, &PopulationParameter> = model
        .parameters
        .iter()
        .map(|parameter| (&parameter.id, parameter))
        .collect();
    let index_of = |state: &SemanticId| compartments.iter().position(|c| c == state);
    let mut lags: Vec<CompiledLag> = Vec::new();
    let mut compiled_reads: Vec<CompiledDelayedRead> = Vec::new();
    for read in &reads {
        let Some(state) = index_of(&read.state) else {
            return Err(refuse(format!(
                "a delayed read names {}, which is not a compartment of component {}",
                read.state.0, component.0
            )));
        };
        if read.unit.symbol.trim().is_empty() {
            return Err(refuse(format!(
                "the delayed read of {} declares an empty unit; a lag's unit is mandatory",
                read.state.0
            )));
        }
        let lag = match &read.lag {
            DelayLag::Literal { value } => {
                if !value.is_finite() || *value <= 0.0 {
                    return Err(refuse(format!(
                        "the delayed read of {} has lag {value}; a lag must be finite and \
positive (a vanishing or negative lag is not a delay)",
                        read.state.0
                    )));
                }
                CompiledLag::Literal(*value)
            }
            DelayLag::Fixed { id } => {
                let Some(parameter) = parameters.get(id) else {
                    return Err(refuse(format!(
                        "the delayed read of {} names lag parameter {}, which the model does not \
declare",
                        read.state.0, id.0
                    )));
                };
                let positive = match parameter.domain {
                    ParameterDomain::Positive => true,
                    ParameterDomain::GreaterThan { lower } => lower >= 0.0,
                    ParameterDomain::Bounded { lower, .. } => lower >= 0.0,
                    ParameterDomain::Real
                    | ParameterDomain::Nonnegative
                    | ParameterDomain::LessThan { .. } => false,
                };
                if !positive {
                    return Err(refuse(format!(
                        "lag parameter {} has a domain that admits zero or a negative value; a \
lag's domain must be positive, greater_than a non-negative bound, or bounded above a non-negative \
lower bound (a vanishing lag is not carried)",
                        id.0
                    )));
                }
                let declared = parameter.unit.symbol.trim();
                if !declared.is_empty() && declared != "1" && declared != read.unit.symbol.trim() {
                    return Err(refuse(format!(
                        "lag parameter {} is declared in `{declared}` but the delayed read of {} \
names `{}`; declare them alike",
                        id.0, read.state.0, read.unit.symbol
                    )));
                }
                CompiledLag::Fixed(id.clone())
            }
        };
        let lag_index = match lags.iter().position(|known| *known == lag) {
            Some(index) => index,
            None => {
                lags.push(lag);
                lags.len() - 1
            }
        };
        let slot = slot(read);
        if !compiled_reads.iter().any(|known| known.slot == slot) {
            compiled_reads.push(CompiledDelayedRead {
                state,
                lag: lag_index,
                slot,
            });
        }
    }
    let delayed_states: BTreeSet<usize> = compiled_reads.iter().map(|read| read.state).collect();
    let mut histories: Vec<Option<StateHistory>> = vec![None; compartments.len()];
    for (state, declared) in history {
        let Some(index) = index_of(state) else {
            return Err(refuse(format!(
                "component {} declares a history for {}, which is not one of its compartments",
                component.0, state.0
            )));
        };
        if !delayed_states.contains(&index) {
            return Err(refuse(format!(
                "component {} declares a history for {}, which no delayed leaf reads",
                component.0, state.0
            )));
        }
        validate_history(state, declared, definitions)?;
        histories[index] = Some(declared.clone());
    }
    if let Some(missing) = delayed_states
        .iter()
        .find(|index| histories[**index].is_none())
    {
        return Err(refuse(format!(
            "the dynamics read {} delayed, and component {} declares no history for it: what a \
state held before the state start is part of the model and is never assumed (declare \
`history.{}`)",
            compartments[*missing].0, component.0, compartments[*missing].0
        )));
    }
    Ok(Some(CompiledDelays {
        lags,
        reads: compiled_reads,
        histories,
    }))
}

fn validate_history(
    state: &SemanticId,
    history: &StateHistory,
    definitions: &BTreeMap<SemanticId, Expression>,
) -> Result<()> {
    match history {
        StateHistory::Value {
            value: InitialValueSource::Literal { value },
        } => {
            if !value.is_finite() {
                return Err(refuse(format!(
                    "the history of {} is {value}; it must be finite",
                    state.0
                )));
            }
        }
        StateHistory::Value {
            value: InitialValueSource::Individual { id },
        } => {
            if !definitions.contains_key(id) {
                return Err(refuse(format!(
                    "the history of {} names individual parameter {}, which the model does not \
declare",
                    state.0, id.0
                )));
            }
            // What the history reads, through the definitions it names.
            let mut stack = vec![id.clone()];
            let mut seen = BTreeSet::new();
            while let Some(current) = stack.pop() {
                if !seen.insert(current.clone()) {
                    continue;
                }
                let Some(expression) = definitions.get(&current) else {
                    continue;
                };
                let value = serde_json::to_value(expression).unwrap_or_default();
                for op in [
                    "state",
                    "delayed",
                    "time_since",
                    "time_until",
                    "nominal_time",
                    "regimen_cycle_time",
                    "calendar",
                    "phase",
                    "has_time_anchor",
                    "processed",
                    "has_processed",
                    "register",
                    "assessed",
                ] {
                    if crate::json_has_op(&value, op) {
                        return Err(refuse(format!(
                            "the history of {} reads `{op}` through individual parameter {}; a \
history is a function of `time` and the parameters only",
                            state.0, current.0
                        )));
                    }
                }
                stack.extend(crate::expression_leaf_ids(expression, "individual"));
            }
        }
        StateHistory::Series {
            unit,
            offsets,
            values,
            ..
        } => {
            if unit.symbol.trim().is_empty() {
                return Err(refuse(format!(
                    "the history series of {} declares an empty unit",
                    state.0
                )));
            }
            if offsets.is_empty() || offsets.len() != values.len() {
                return Err(refuse(format!(
                    "the history series of {} needs one value per offset and at least one",
                    state.0
                )));
            }
            if offsets.iter().chain(values).any(|v| !v.is_finite())
                || offsets.windows(2).any(|pair| pair[1] <= pair[0])
                || offsets.last() != Some(&0.0)
            {
                return Err(refuse(format!(
                    "the history series of {} must have finite values and strictly increasing \
finite offsets that end at exactly 0 (the state start)",
                    state.0
                )));
            }
        }
    }
    Ok(())
}

/// A state's history at one instant before the state start: its value over the carrier and its
/// time derivative (a value; the slope of a history never carries a parameter derivative the
/// driver reads, since it multiplies `d tau / d p`).
#[derive(Debug, Clone)]
pub struct HistoryPoint<T> {
    pub value: T,
    pub slope: f64,
}

impl ExecutableModelPlan {
    /// The compiled delays of the plan's `generic_ode` component, where it reads any.
    pub fn delays(&self) -> Option<&CompiledDelays> {
        match &self.kernel {
            crate::CompiledComponent::GenericOde(ode) => ode.delays.as_deref(),
            crate::CompiledComponent::OneCompartmentLinear(_)
            | crate::CompiledComponent::MammillaryLinear(_)
            | crate::CompiledComponent::OneCompartmentMichaelisMenten(_)
            | crate::CompiledComponent::OneCompartmentZeroOrderElimination(_)
            | crate::CompiledComponent::TransitAbsorptionLinear(_)
            | crate::CompiledComponent::MatrixExponential(_) => None,
        }
    }

    /// Whether the plan's dynamics read a delayed state.
    pub fn has_delays(&self) -> bool {
        self.delays().is_some()
    }

    /// The plan refused by name where its dynamics read a delayed state: `what` is the evaluator
    /// that does not carry delays.
    pub fn refuse_delays(&self, what: &str) -> Result<()> {
        if self.has_delays() {
            return Err(MantraError::Unsupported(format!(
                "{what} does not carry delayed state reads (issue #22, DDE): a model with delays \
is evaluated only by the method-of-steps driver on bdf or tsit45, in the per-subject value, first-, \
second- and higher-order solves of a single-level plan"
            )));
        }
        Ok(())
    }

    /// Compartment `state`'s declared history at `at`, an instant at or before the state start
    /// `start`, over the carrier of `fixed` (`dimension` derivative slots), with its time slope.
    pub fn delay_history<T: DualNumber>(
        &self,
        state: usize,
        at: f64,
        start: f64,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        dimension: usize,
    ) -> Result<HistoryPoint<T>> {
        let delays = self
            .delays()
            .ok_or_else(|| refuse("the plan reads no delayed state"))?;
        let Some(history) = delays.histories.get(state).and_then(Option::as_ref) else {
            return Err(refuse(format!(
                "compartment {state} has no declared history"
            )));
        };
        match history {
            StateHistory::Value {
                value: InitialValueSource::Literal { value },
            } => Ok(HistoryPoint {
                value: T::constant(*value, dimension),
                slope: 0.0,
            }),
            StateHistory::Value {
                value: InitialValueSource::Individual { id },
            } => {
                let reads_time = self.time_scoped_parameters.contains(id);
                let mut timed;
                let fixed = if reads_time {
                    timed = fixed.clone();
                    timed.insert(crate::time_leaf_synthetic_id(), T::constant(at, dimension));
                    &timed
                } else {
                    fixed
                };
                let value = crate::evaluate_individual_forward(
                    id,
                    &self.individual_parameter_definitions,
                    fixed,
                    random,
                    &BTreeMap::new(),
                    &mut BTreeMap::new(),
                    &mut BTreeSet::new(),
                )?;
                let slope = if reads_time {
                    // The time derivative, by one tangent seeded on the time slot alone.
                    let constants = |map: &BTreeMap<SemanticId, T>| {
                        map.iter()
                            .map(|(id, v)| {
                                (id.clone(), crate::ForwardValue::constant(v.value(), 1))
                            })
                            .collect::<BTreeMap<_, _>>()
                    };
                    let mut fixed_time = constants(fixed);
                    fixed_time.insert(
                        crate::time_leaf_synthetic_id(),
                        crate::ForwardValue {
                            value: at,
                            derivatives: vec![1.0],
                        },
                    );
                    let random_time = constants(random);
                    crate::evaluate_individual_forward(
                        id,
                        &self.individual_parameter_definitions,
                        &fixed_time,
                        &random_time,
                        &BTreeMap::new(),
                        &mut BTreeMap::new(),
                        &mut BTreeSet::new(),
                    )?
                    .derivatives[0]
                } else {
                    0.0
                };
                if !value.value().is_finite() {
                    return Err(MantraError::Numerical(format!(
                        "the history of compartment {state} is not finite at t = {at}"
                    )));
                }
                Ok(HistoryPoint { value, slope })
            }
            StateHistory::Series {
                offsets,
                values,
                interpolation,
                ..
            } => {
                let offset = at - start;
                if offset < offsets[0] {
                    return Err(refuse(format!(
                        "a delayed read reaches {} before the state start, past the first \
offset of the history series ({}); declare the history back to the longest lag",
                        -offset, offsets[0]
                    )));
                }
                // The piece holding `offset`: right-continuous at a knot.
                let k = offsets
                    .partition_point(|knot| *knot <= offset)
                    .saturating_sub(1);
                let (value, slope) = match interpolation {
                    HistoryInterpolation::Step => (values[k], 0.0),
                    HistoryInterpolation::Linear if k + 1 < offsets.len() => {
                        let slope = (values[k + 1] - values[k]) / (offsets[k + 1] - offsets[k]);
                        (values[k] + slope * (offset - offsets[k]), slope)
                    }
                    HistoryInterpolation::Linear => (values[k], 0.0),
                };
                Ok(HistoryPoint {
                    value: T::constant(value, dimension),
                    slope,
                })
            }
        }
    }

    /// Compartment `state`'s declared history read at the moving instant `at + shift`, where
    /// `shift` is a carrier of value zero (how the read's instant moves with the parameters: a
    /// lag's `-(tau - tau_0)`, and inside a breakpoint's flow the elapsed time as well). Exact at
    /// every derivative order the carrier holds: a time-reading individual parameter is evaluated
    /// with its `time` leaf set to the carrier instant, a linear series piece is linear in it, and
    /// a step series or a value that does not read time does not move. The piece of a series is
    /// chosen by `at` (right-continuous at a knot), as [`Self::delay_history`] chooses it.
    #[allow(clippy::too_many_arguments)]
    pub fn delay_history_shifted<T: DualNumber>(
        &self,
        state: usize,
        at: f64,
        shift: &T,
        start: f64,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        dimension: usize,
    ) -> Result<T> {
        let delays = self
            .delays()
            .ok_or_else(|| refuse("the plan reads no delayed state"))?;
        let Some(history) = delays.histories.get(state).and_then(Option::as_ref) else {
            return Err(refuse(format!(
                "compartment {state} has no declared history"
            )));
        };
        match history {
            StateHistory::Value {
                value: InitialValueSource::Literal { value },
            } => Ok(T::constant(*value, dimension)),
            StateHistory::Value {
                value: InitialValueSource::Individual { id },
            } => {
                let mut timed;
                let fixed = if self.time_scoped_parameters.contains(id) {
                    timed = fixed.clone();
                    timed.insert(
                        crate::time_leaf_synthetic_id(),
                        T::constant(at, dimension).add(shift),
                    );
                    &timed
                } else {
                    fixed
                };
                let value = crate::evaluate_individual_forward(
                    id,
                    &self.individual_parameter_definitions,
                    fixed,
                    random,
                    &BTreeMap::new(),
                    &mut BTreeMap::new(),
                    &mut BTreeSet::new(),
                )?;
                if !value.value().is_finite() {
                    return Err(MantraError::Numerical(format!(
                        "the history of compartment {state} is not finite at t = {at}"
                    )));
                }
                Ok(value)
            }
            StateHistory::Series { .. } => {
                let point = self.delay_history(state, at, start, fixed, random, dimension)?;
                if point.slope == 0.0 {
                    return Ok(point.value);
                }
                Ok(point.value.add(&shift.scale(point.slope)))
            }
        }
    }

    /// Whether compartment `state`'s history changes with the instant it is read at: a series, or
    /// an individual parameter that reads `time`. Any other history is one value for the whole
    /// past, which a driver may evaluate once.
    pub fn delay_history_varies(&self, state: usize) -> bool {
        match self
            .delays()
            .and_then(|delays| delays.histories.get(state))
            .and_then(Option::as_ref)
        {
            Some(StateHistory::Series { .. }) => true,
            Some(StateHistory::Value {
                value: InitialValueSource::Individual { id },
            }) => self.time_scoped_parameters.contains(id),
            Some(StateHistory::Value {
                value: InitialValueSource::Literal { .. },
            })
            | None => false,
        }
    }

    /// The instants before or at the state start `start` where a state's history is not smooth,
    /// with the order of the discontinuity (`0`: the value jumps; `1`: the slope jumps): a step
    /// series' knots and a linear series' interior knots. A `value` history is taken as smooth.
    pub fn delay_history_knots(&self, state: usize, start: f64) -> Vec<(f64, usize)> {
        let Some(StateHistory::Series {
            offsets,
            values,
            interpolation,
            ..
        }) = self
            .delays()
            .and_then(|delays| delays.histories.get(state))
            .and_then(Option::as_ref)
        else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for k in 1..offsets.len() {
            match interpolation {
                HistoryInterpolation::Step if values[k] != values[k - 1] => {
                    out.push((start + offsets[k], 0));
                }
                HistoryInterpolation::Linear if k + 1 < offsets.len() => {
                    let left = (values[k] - values[k - 1]) / (offsets[k] - offsets[k - 1]);
                    let right = (values[k + 1] - values[k]) / (offsets[k + 1] - offsets[k]);
                    if left != right {
                        out.push((start + offsets[k], 1));
                    }
                }
                HistoryInterpolation::Step | HistoryInterpolation::Linear => {}
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use crate::{load_model_package, DualNumber as _, ExecutableModelPlan};

    /// `Y' = -K Y + A Y(t - lag)` with the given lag, history and extra parameters.
    fn compile(
        lag: Value,
        history: Value,
        tau_domain: &str,
        edit: impl FnOnce(&mut Value),
    ) -> crate::Result<ExecutableModelPlan> {
        let mut document = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "dde",
                "parameters": [
                    {"id": "K", "value": 0.3, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                    {"id": "A", "value": 0.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                    {"id": "TAU", "value": 2.0, "unit": {"symbol": "h"}, "domain": tau_domain, "role": "structural"},
                    {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "mg"}, "domain": "positive", "role": "residual"}
                ],
                "random_effects": [],
                "individual_parameters": [],
                "components": [{
                    "kind": "generic_ode",
                    "id": "PK",
                    "compartments": ["Y"],
                    "derivatives": [{"op": "add", "args": [
                        {"op": "negate", "arg": {"op": "multiply", "args": [{"op": "fixed", "id": "K"}, {"op": "state", "id": "Y"}]}},
                        {"op": "multiply", "args": [{"op": "fixed", "id": "A"},
                            {"op": "delayed", "state": "Y", "lag": lag, "unit": {"symbol": "h"}}]}
                    ]}],
                    "history": history,
                    "dosing": {"mode": "direct", "dose_compartment": "Y"}
                }],
                "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Y"}},
                    "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
            },
            "capability_requirements": [],
            "extensions": {}
        });
        edit(&mut document);
        load_model_package(document.to_string().as_bytes())?
            .package
            .compile()
    }

    fn zero_history() -> Value {
        json!({"Y": {"kind": "value", "value": {"source": "literal", "value": 0.0}}})
    }

    fn fixed_lag() -> Value {
        json!({"source": "fixed", "id": "TAU"})
    }

    fn refused(result: crate::Result<ExecutableModelPlan>, needle: &str) {
        let error = result.expect_err("refused").to_string();
        assert!(error.contains(needle), "expected `{needle}` in: {error}");
    }

    #[test]
    fn a_declared_delay_compiles_with_its_reads_lags_and_history() {
        let plan = compile(fixed_lag(), zero_history(), "positive", |_| {}).unwrap();
        let delays = plan.delays().expect("compiled delays");
        assert_eq!(
            delays.lags,
            vec![super::CompiledLag::Fixed(crate::SemanticId("TAU".into()))]
        );
        assert_eq!(delays.reads.len(), 1);
        assert!(delays.histories[0].is_some());
        // The affine proof does not take a delayed read for a linear one.
        assert!(plan.refuse_delays("a probe").is_err());
        let summary = delays.summary(&[crate::SemanticId("Y".into())]);
        assert_eq!(summary["reads"][0]["lag"]["parameter"], "TAU");
        assert_eq!(summary["histories"]["Y"], "value");
        // A tape walk outside the driver names the delayed slot.
        let error = plan
            .ode_tape_forward::<crate::ForwardValue>(
                &[
                    (
                        crate::SemanticId("K".into()),
                        crate::ForwardValue::constant(0.3, 0),
                    ),
                    (
                        crate::SemanticId("A".into()),
                        crate::ForwardValue::constant(0.2, 0),
                    ),
                ]
                .into_iter()
                .collect(),
                &Default::default(),
                &[(
                    crate::SemanticId("Y".into()),
                    crate::ForwardValue::constant(1.0, 0),
                )]
                .into_iter()
                .collect(),
                &mut Vec::new(),
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("method-of-steps"), "{error}");
    }

    #[test]
    fn what_slice_one_does_not_carry_is_refused_by_name() {
        // No history: what a state held before the start is never assumed.
        refused(
            compile(fixed_lag(), json!({}), "positive", |_| {}),
            "declares no history",
        );
        // A vanishing or negative lag.
        refused(
            compile(
                json!({"source": "literal", "value": 0.0}),
                zero_history(),
                "positive",
                |_| {},
            ),
            "finite and positive",
        );
        // A lag parameter whose domain admits zero.
        refused(
            compile(fixed_lag(), zero_history(), "nonnegative", |_| {}),
            "domain",
        );
        // An undeclared lag parameter.
        refused(
            compile(
                json!({"source": "fixed", "id": "NOPE"}),
                zero_history(),
                "positive",
                |_| {},
            ),
            "does not declare",
        );
        // A delayed read outside the derivatives.
        refused(
            compile(fixed_lag(), zero_history(), "positive", |d| {
                d["scientific_model"]["individual_parameters"] = json!([{
                    "id": "D_i", "unit": {"symbol": "mg"},
                    "expression": {"op": "delayed", "state": "Y", "lag": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"}}
                }]);
            }),
            "legal only inside",
        );
        // A history for a state no delayed leaf reads.
        refused(
            compile(fixed_lag(), zero_history(), "positive", |d| {
                d["scientific_model"]["components"][0]["derivatives"][0] =
                    json!({"op": "negate", "arg": {"op": "state", "id": "Y"}});
            }),
            "no derivative reads a delayed state",
        );
        // A history series that does not end at the state start.
        refused(
            compile(
                fixed_lag(),
                json!({"Y": {"kind": "series", "unit": {"symbol": "h"}, "offsets": [-2.0, -1.0], "values": [0.0, 1.0], "interpolation": "step"}}),
                "positive",
                |_| {},
            ),
            "end at exactly 0",
        );
        // A state-dependent lag is not expressible: a lag is a literal or a fixed parameter.
        refused(
            compile(
                json!({"source": "state", "id": "Y"}),
                zero_history(),
                "positive",
                |_| {},
            ),
            "unknown variant",
        );
        // A delay differential-algebraic system (slice 2 still carries none).
        refused(
            compile(fixed_lag(), zero_history(), "positive", |d| {
                d["scientific_model"]["components"][0]["algebraic"] = json!([{
                    "id": "Z",
                    "constraint": {"op": "subtract", "left": {"op": "state", "id": "Z"},
                                   "right": {"op": "state", "id": "Y"}}
                }]);
            }),
            "delay differential-algebraic system is not supported",
        );
    }

    fn values(pairs: &[(&str, f64)]) -> BTreeMap<crate::SemanticId, crate::ForwardValue> {
        pairs
            .iter()
            .map(|(id, value)| {
                (
                    crate::SemanticId((*id).into()),
                    crate::ForwardValue::constant(*value, 1),
                )
            })
            .collect()
    }

    use std::collections::BTreeMap;

    /// The history `H(t) = B + C t` as an individual parameter that reads `time`.
    fn time_reading_history(d: &mut Value) {
        let model = &mut d["scientific_model"];
        model["parameters"]
            .as_array_mut()
            .unwrap()
            .extend([
                json!({"id": "B", "value": 2.0, "unit": {"symbol": "mg"}, "domain": "real", "role": "structural"}),
                json!({"id": "C", "value": 0.5, "unit": {"symbol": "mg/h"}, "domain": "real", "role": "structural"}),
            ]);
        model["individual_parameters"] = json!([{
            "id": "H", "unit": {"symbol": "mg"},
            "expression": {"op": "add", "args": [
                {"op": "fixed", "id": "B"},
                {"op": "multiply", "args": [{"op": "fixed", "id": "C"}, {"op": "time", "unit": {"symbol": "h"}}]}
            ]}
        }]);
        model["components"][0]["history"] =
            json!({"Y": {"kind": "value", "value": {"source": "individual", "id": "H"}}});
    }

    #[test]
    fn a_history_that_reads_time_carries_its_value_and_slope() {
        let plan = compile(
            fixed_lag(),
            zero_history(),
            "positive",
            time_reading_history,
        )
        .unwrap();
        assert!(plan.delay_history_varies(0));
        assert!(plan.delay_history_knots(0, 0.0).is_empty());
        let fixed = values(&[("K", 0.3), ("A", 0.2), ("TAU", 2.0), ("B", 2.0), ("C", 0.5)]);
        let random = BTreeMap::new();
        // H(-1.5) = 2 - 0.75, with dH/dt = C.
        let point = plan
            .delay_history(0, -1.5, 0.0, &fixed, &random, 1)
            .unwrap();
        assert_eq!(point.value.value, 1.25);
        assert_eq!(point.slope, 0.5);
        // Read at a moving instant -1.5 + s, s carrying a unit tangent: the value moves by C.
        let shift = crate::ForwardValue {
            value: 0.0,
            derivatives: vec![1.0],
        };
        let moved = plan
            .delay_history_shifted(0, -1.5, &shift, 0.0, &fixed, &random, 1)
            .unwrap();
        assert_eq!(moved.value, 1.25);
        assert_eq!(moved.derivatives, vec![0.5]);
        // A non-finite history is a numerical failure, never a value.
        let infinite = values(&[
            ("K", 0.3),
            ("A", 0.2),
            ("TAU", 2.0),
            ("B", f64::INFINITY),
            ("C", 0.5),
        ]);
        for error in [
            plan.delay_history(0, -1.5, 0.0, &infinite, &random, 1)
                .unwrap_err()
                .to_string(),
            plan.delay_history_shifted(0, -1.5, &shift, 0.0, &infinite, &random, 1)
                .unwrap_err()
                .to_string(),
        ] {
            assert!(error.contains("finite"), "{error}");
        }
        // A compartment with no history is named.
        let error = plan
            .delay_history(1, -1.0, 0.0, &fixed, &random, 1)
            .unwrap_err()
            .to_string();
        assert!(error.contains("no declared history"), "{error}");
        let error = plan
            .delay_history_shifted(1, -1.0, &shift, 0.0, &fixed, &random, 1)
            .unwrap_err()
            .to_string();
        assert!(error.contains("no declared history"), "{error}");
    }

    #[test]
    fn a_literal_history_is_constant_over_the_past_at_every_read() {
        let plan = compile(
            json!({"source": "literal", "value": 1.5}),
            json!({"Y": {"kind": "value", "value": {"source": "literal", "value": 3.0}}}),
            "positive",
            |_| {},
        )
        .unwrap();
        assert!(!plan.delay_history_varies(0));
        let delays = plan.delays().unwrap();
        assert!(!delays.lags[0].is_parameter());
        assert_eq!(
            delays.lags[0]
                .forward::<crate::ForwardValue>(&BTreeMap::new(), 1)
                .unwrap()
                .value,
            1.5
        );
        let summary = delays.summary(&[crate::SemanticId("Y".into())]);
        assert_eq!(summary["reads"][0]["lag"]["literal"], 1.5);
        let fixed = values(&[("K", 0.3), ("A", 0.2)]);
        let shift = crate::ForwardValue {
            value: 0.0,
            derivatives: vec![1.0],
        };
        let moved = plan
            .delay_history_shifted(0, -1.0, &shift, 0.0, &fixed, &BTreeMap::new(), 1)
            .unwrap();
        assert_eq!((moved.value, moved.derivatives), (3.0, vec![0.0]));
    }

    #[test]
    fn a_parameter_lag_is_resolved_from_the_fixed_values_or_named() {
        let plan = compile(fixed_lag(), zero_history(), "positive", |_| {}).unwrap();
        let lag = &plan.delays().unwrap().lags[0];
        assert!(lag.is_parameter());
        assert_eq!(lag.forward(&values(&[("TAU", 2.0)]), 1).unwrap().value, 2.0);
        let error = lag
            .forward::<crate::ForwardValue>(&BTreeMap::new(), 1)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("unresolved delay lag parameter TAU"),
            "{error}"
        );
    }

    fn series(interpolation: &str, offsets: Value, values: Value) -> Value {
        json!({"Y": {"kind": "series", "unit": {"symbol": "h"}, "offsets": offsets,
                     "values": values, "interpolation": interpolation}})
    }

    #[test]
    fn a_history_series_interpolates_and_names_its_knots() {
        let fixed = values(&[("K", 0.3), ("A", 0.2), ("TAU", 2.0)]);
        let random = BTreeMap::new();
        // Linear through (-3, 0), (-2, 2), (-1, 3), (0, 4): slopes 2, then 1, then 1.
        let plan = compile(
            fixed_lag(),
            series(
                "linear",
                json!([-3.0, -2.0, -1.0, 0.0]),
                json!([0.0, 2.0, 3.0, 4.0]),
            ),
            "positive",
            |_| {},
        )
        .unwrap();
        assert!(plan.delay_history_varies(0));
        let point = plan
            .delay_history(0, 7.5, 10.0, &fixed, &random, 1)
            .unwrap();
        assert_eq!((point.value.value, point.slope), (1.0, 2.0));
        // At the last knot the series holds its last value with no slope.
        let point = plan
            .delay_history(0, 10.0, 10.0, &fixed, &random, 1)
            .unwrap();
        assert_eq!((point.value.value, point.slope), (4.0, 0.0));
        // The slope changes at -2 only: a first-order kink there, none at -1.
        assert_eq!(plan.delay_history_knots(0, 10.0), vec![(8.0, 1)]);
        // A moving read on a linear piece moves by the piece's slope.
        let shift = crate::ForwardValue {
            value: 0.0,
            derivatives: vec![1.0],
        };
        let moved = plan
            .delay_history_shifted(0, 7.5, &shift, 10.0, &fixed, &random, 1)
            .unwrap();
        assert_eq!((moved.value, moved.derivatives), (1.0, vec![2.0]));
        // Reaching before the first offset is refused, never extrapolated.
        let error = plan
            .delay_history(0, 6.0, 10.0, &fixed, &random, 1)
            .unwrap_err()
            .to_string();
        assert!(error.contains("past the first offset"), "{error}");

        // A step series jumps at each knot where its value changes, right-continuous.
        let plan = compile(
            fixed_lag(),
            series("step", json!([-2.0, -1.0, 0.0]), json!([1.0, 1.0, 5.0])),
            "positive",
            |_| {},
        )
        .unwrap();
        assert_eq!(plan.delay_history_knots(0, 0.0), vec![(0.0, 0)]);
        let point = plan
            .delay_history(0, -0.5, 0.0, &fixed, &random, 1)
            .unwrap();
        assert_eq!((point.value.value, point.slope), (1.0, 0.0));
        let moved = plan
            .delay_history_shifted(0, -0.5, &shift, 0.0, &fixed, &random, 1)
            .unwrap();
        assert_eq!((moved.value, moved.derivatives), (1.0, vec![0.0]));
    }

    #[test]
    fn a_history_that_cannot_hold_is_refused_by_name() {
        refused(
            compile(
                fixed_lag(),
                series("step", json!([-1.0, 0.0]), json!([1.0])),
                "positive",
                |_| {},
            ),
            "one value per offset",
        );
        refused(
            compile(
                fixed_lag(),
                json!({"Y": {"kind": "series", "unit": {"symbol": " "}, "offsets": [0.0],
                             "values": [1.0], "interpolation": "step"}}),
                "positive",
                |_| {},
            ),
            "declares an empty unit",
        );
        refused(
            compile(
                fixed_lag(),
                json!({"Y": {"kind": "value", "value": {"source": "individual", "id": "NOPE"}}}),
                "positive",
                |_| {},
            ),
            "names individual parameter NOPE",
        );
        // A history that reads the state through the definitions it names.
        refused(
            compile(fixed_lag(), zero_history(), "positive", |d| {
                time_reading_history(d);
                d["scientific_model"]["individual_parameters"] = json!([
                    {"id": "H", "unit": {"symbol": "mg"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "C"}, {"op": "individual", "id": "G"}]}},
                    {"id": "G", "unit": {"symbol": "h"}, "expression": {"op": "time_since",
                        "anchor": {"kind": "marker", "series": "BIRTH"}, "select": "first",
                        "side": "after", "unit": {"symbol": "h"}}}
                ]);
            }),
            "through individual parameter G",
        );
        // A history for a state outside the component, and one beside a state no leaf reads.
        refused(
            compile(fixed_lag(), zero_history(), "positive", |d| {
                d["scientific_model"]["components"][0]["history"]["Q"] =
                    json!({"kind": "value", "value": {"source": "literal", "value": 0.0}});
            }),
            "not one of its compartments",
        );
        refused(
            compile(fixed_lag(), zero_history(), "positive", |d| {
                let component = &mut d["scientific_model"]["components"][0];
                component["compartments"] = json!(["Y", "W"]);
                component["derivatives"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"op": "negate", "arg": {"op": "state", "id": "W"}}));
                component["history"]["W"] =
                    json!({"kind": "value", "value": {"source": "literal", "value": 0.0}});
            }),
            "which no delayed leaf reads",
        );
        // A lag parameter in another unit than the read's.
        refused(
            compile(fixed_lag(), zero_history(), "positive", |d| {
                d["scientific_model"]["parameters"][2]["unit"] = json!({"symbol": "min"});
            }),
            "declare them alike",
        );
        // An empty unit on the read itself.
        refused(
            compile(fixed_lag(), zero_history(), "positive", |d| {
                d["scientific_model"]["components"][0]["derivatives"][0]["args"][1]["args"][1]
                    ["unit"] = json!({"symbol": ""});
            }),
            "a lag's unit is mandatory",
        );
    }
}
