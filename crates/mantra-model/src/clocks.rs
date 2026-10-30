//! Anchored clocks (issue #303, Stage 3): `time_since` and `time_until` a typed anchor, and
//! `has_time_anchor`, which says whether such a clock has a value.
//!
//! A clock is named in full where it is read: the anchor (which records start or end it), which
//! of the matching anchors it selects, which side of an anchor at the evaluation's own instant the
//! evaluation sits on, and its unit. Nothing infers a clock and no evaluator substitutes one clock
//! for another. Each clock resolves through two synthetic `fixed` slots, keyed by a digest of its
//! canonical definition: the selected anchor's event time and whether one is selected. Its value
//! is then `time - anchor` (since) or `anchor - time` (until), so it is exactly as smooth as the
//! event time between two anchor instants and every derivative path that reads `time` reads it.
//!
//! A clock with no selected anchor has no value. Where it is read outside the branch of a
//! `select` on its own `has_time_anchor`, every subject is checked before execution and one that
//! would read it without an anchor is refused by name (subject, clock, first such time); inside
//! such a branch the slot is never read. Which reads are guarded, and in which context
//! (dynamics, a record, a dose, an initial value), is decided here at compilation.

use std::collections::{BTreeMap, BTreeSet};

use mantra_types::{MantraError, Result, SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Expression, SelectComparison};

/// One anchored clock as authored: the anchor, the selection, the side and the unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnchoredClock {
    pub anchor: TimeAnchor,
    pub select: AnchorSelect,
    pub side: AnchorSide,
    /// UCUM, a time; must equal the events' declared time unit in scale (checked at binding).
    pub unit: Unit,
}

/// Which records start (`time_since`) or end (`time_until`) a clock. Every anchor is a record the
/// event document carries, or an instant computed from one record's own data; none is inferred.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TimeAnchor {
    /// A `dose` record, optionally of one route. `basis: record` is the record's own time;
    /// `administration` adds the dose's lag from its own data (a model-sourced lag moves with the
    /// parameters and is refused until parameter-dependent switches are supported).
    Dose {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        administration: Option<AnchorAdministration>,
        basis: DoseAnchorBasis,
    },
    /// The start of a dose given over a duration (`rate` or `duration` in its own data), at its
    /// administration instant (record time plus the dose's own data lag).
    InfusionStart {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        administration: Option<AnchorAdministration>,
    },
    /// The end of such a dose: its start plus its duration, both from its own data.
    InfusionEnd {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        administration: Option<AnchorAdministration>,
    },
    /// A `reset` record. `all` matches a reset of every compartment only (a partial reset never
    /// restarts this clock); a list matches a reset whose compartments include every one named.
    Reset { compartments: ResetCompartments },
    /// An occurrence of a declared marker series.
    Marker { series: String },
    /// The subject's `state_start` (event time 0 for a subject that declares none).
    StateStart,
    /// The record before the evaluated record, in canonical order. Records only: it has no value
    /// between records, so a dynamics read is refused.
    PreviousRecord,
    /// The observation before the evaluated record, in canonical order, optionally on one
    /// endpoint. Records only, as `previous_record`.
    PreviousObservation {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        endpoint: Option<SemanticId>,
    },
}

impl TimeAnchor {
    /// True for an anchor that has a value only at a record.
    pub fn records_only(&self) -> bool {
        matches!(
            self,
            Self::PreviousRecord | Self::PreviousObservation { .. }
        )
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::Dose { .. } => "dose",
            Self::InfusionStart { .. } => "infusion_start",
            Self::InfusionEnd { .. } => "infusion_end",
            Self::Reset { .. } => "reset",
            Self::Marker { .. } => "marker",
            Self::StateStart => "state_start",
            Self::PreviousRecord => "previous_record",
            Self::PreviousObservation { .. } => "previous_observation",
        }
    }
}

/// A dose's route, as an anchor filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AnchorAdministration {
    Iv,
    Extravascular,
}

/// Which instant of a dose is its anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DoseAnchorBasis {
    /// The dose record's own time.
    Record,
    /// The record's time plus the dose's lag from its own data.
    Administration,
}

/// The compartments a `reset` anchor matches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ResetCompartments {
    Every(EveryCompartment),
    Named(Vec<SemanticId>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EveryCompartment {
    All,
}

/// Which matching anchor a clock selects. `last` (since) is the most recent anchor at or before
/// the evaluation and `next` (until) the soonest at or after it; `first` and `{index: n}` (from
/// 1, in canonical order) are fixed anchors of the subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum AnchorSelect {
    Named(AnchorSelectName),
    Index { index: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AnchorSelectName {
    First,
    Last,
    Next,
}

/// Which side of an anchor at the evaluation's own instant the evaluation sits on: `after` counts
/// that anchor as passed (a dose's own clock reads 0 at it), `before` as still to come. Between
/// anchor instants (every dynamics evaluation) the side changes nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AnchorSide {
    Before,
    After,
}

/// `time_since` or `time_until`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ClockDirection {
    Since,
    Until,
}

impl ClockDirection {
    pub fn op(self) -> &'static str {
        match self {
            Self::Since => "time_since",
            Self::Until => "time_until",
        }
    }
}

/// Where an expression is evaluated, which decides at which instants a clock it reads needs a
/// value.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ClockContext {
    /// Inside `generic_ode` derivatives: every instant from the state start to the last record.
    Dynamics,
    /// An output or a likelihood at an observation record.
    Record,
    /// A dose value at its dose record.
    Dose,
    /// An initial value at the state start and at each reset.
    InitialState,
}

/// One distinct clock a plan reads, with its slots and the contexts in which some read of it is
/// not guarded by its own `has_time_anchor`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledAnchoredClock {
    pub direction: ClockDirection,
    pub clock: AnchoredClock,
    /// The `fixed` slot holding the selected anchor's event time.
    pub anchor_id: SemanticId,
    /// The `fixed` slot holding 1 where an anchor is selected and 0 where none is.
    pub defined_id: SemanticId,
    /// The contexts with a read of this clock outside a branch its `has_time_anchor` guards.
    pub unguarded: BTreeSet<ClockContext>,
}

impl CompiledAnchoredClock {
    /// The clock as authored, for messages.
    pub fn describe(&self) -> String {
        let spec = serde_json::to_string(&self.clock).unwrap_or_default();
        format!("{} {spec}", self.direction.op())
    }
}

fn digest(direction: ClockDirection, clock: &AnchoredClock) -> String {
    // The unit does not change the anchor: every clock unit equals the events' time unit.
    let key = serde_json::json!({
        "direction": direction,
        "anchor": clock.anchor,
        "select": clock.select,
        "side": clock.side,
    });
    let bytes = serde_json::to_vec(&key).expect("a clock serializes");
    let hash = Sha256::digest(&bytes);
    hash.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

/// The `fixed` slot a clock's selected anchor time is read from.
pub fn clock_anchor_synthetic_id(direction: ClockDirection, clock: &AnchoredClock) -> SemanticId {
    SemanticId(format!(
        "__clock::{}::{}::anchor",
        direction.op(),
        digest(direction, clock)
    ))
}

/// The `fixed` slot a clock's definedness (1 or 0) is read from.
pub fn clock_defined_synthetic_id(direction: ClockDirection, clock: &AnchoredClock) -> SemanticId {
    SemanticId(format!(
        "__clock::{}::{}::defined",
        direction.op(),
        digest(direction, clock)
    ))
}

/// The direction and clock of a `time_since`/`time_until` expression.
pub fn as_anchored_clock(expression: &Expression) -> Option<(ClockDirection, &AnchoredClock)> {
    match expression {
        Expression::TimeSince(clock) => Some((ClockDirection::Since, clock)),
        Expression::TimeUntil(clock) => Some((ClockDirection::Until, clock)),
        _ => None,
    }
}

/// Checks one clock as authored: its selection fits its direction and anchor, and its unit is
/// named.
pub(crate) fn validate_anchored_clock(
    direction: ClockDirection,
    clock: &AnchoredClock,
) -> Result<()> {
    let refuse = |why: String| {
        Err(MantraError::Validation(format!(
            "`{}` with anchor `{}` {why} (issue #303)",
            direction.op(),
            clock.anchor.kind()
        )))
    };
    if clock.unit.symbol.trim().is_empty() {
        return refuse("declares an empty unit; a clock's unit is mandatory".into());
    }
    match (direction, clock.select) {
        (_, AnchorSelect::Index { index: 0 }) => {
            return refuse("selects index 0; anchors are counted from 1".into())
        }
        (ClockDirection::Since, AnchorSelect::Named(AnchorSelectName::Next)) => {
            return refuse(
                "selects `next`, which is a later anchor: time since it would be negative; use \
`time_until` with `next`"
                    .into(),
            )
        }
        (ClockDirection::Until, AnchorSelect::Named(AnchorSelectName::Last)) => {
            return refuse(
                "selects `last`, which is an earlier anchor: time until it would be negative; use \
`time_since` with `last`"
                    .into(),
            )
        }
        _ => {}
    }
    if clock.anchor.records_only() {
        if direction == ClockDirection::Until {
            return refuse("reads a previous record, which is never after the evaluation".into());
        }
        if clock.select != AnchorSelect::Named(AnchorSelectName::Last) {
            return refuse(
                "selects other than `last`; a previous record is the one just before".into(),
            );
        }
    }
    if let TimeAnchor::Reset {
        compartments: ResetCompartments::Named(names),
    } = &clock.anchor
    {
        if names.is_empty() {
            return refuse("names no compartment; use `all` for a reset of every one".into());
        }
    }
    if let TimeAnchor::Marker { series } = &clock.anchor {
        if series.trim().is_empty() {
            return refuse("names no marker series".into());
        }
    }
    Ok(())
}

/// Every expression root of a compiled model, with the context it is evaluated in. Individual
/// parameters are not roots: a read is in the context of whatever reaches it.
pub(crate) fn clock_roots(model: &serde_json::Value) -> Vec<(ClockContext, Expression)> {
    let mut roots = Vec::new();
    let mut push = |context: ClockContext, value: &serde_json::Value| {
        collect_roots(value, context, &mut roots);
    };
    if let Some(components) = model.get("components").and_then(|v| v.as_array()) {
        for component in components {
            let Some(map) = component.as_object() else {
                continue;
            };
            for (key, value) in map {
                let context = match key.as_str() {
                    "derivatives" => ClockContext::Dynamics,
                    "initial_state" => ClockContext::InitialState,
                    "dosing" | "dose_values" | "routes" => ClockContext::Dose,
                    _ => ClockContext::Dynamics,
                };
                push(context, value);
            }
        }
    }
    if let Some(endpoints) = model.get("endpoints") {
        push(ClockContext::Record, endpoints);
    }
    if let Some(dose_values) = model.get("dose_values") {
        push(ClockContext::Dose, dose_values);
    }
    if let Some(frem) = model.get("frem") {
        push(ClockContext::Record, frem);
    }
    roots
}

fn collect_roots(
    value: &serde_json::Value,
    context: ClockContext,
    out: &mut Vec<(ClockContext, Expression)>,
) {
    match value {
        serde_json::Value::Object(map) if map.contains_key("op") => {
            if let Ok(expression) = serde_json::from_value::<Expression>(value.clone()) {
                out.push((context, expression));
                return;
            }
            map.values().for_each(|v| collect_roots(v, context, out));
        }
        // A dose value or an initial value names its individual parameter by id.
        serde_json::Value::Object(map)
            if map.get("source").and_then(serde_json::Value::as_str) == Some("individual") =>
        {
            if let Some(id) = map.get("id").and_then(serde_json::Value::as_str) {
                out.push((
                    context,
                    Expression::Individual {
                        id: SemanticId(id.to_owned()),
                    },
                ));
            }
        }
        serde_json::Value::Object(map) => map.values().for_each(|v| collect_roots(v, context, out)),
        serde_json::Value::Array(items) => {
            items.iter().for_each(|v| collect_roots(v, context, out))
        }
        _ => {}
    }
}

/// Every distinct clock `roots` read, with the contexts in which a read is unguarded.
pub(crate) fn compile_anchored_clocks(
    roots: &[(ClockContext, Expression)],
    definitions: &BTreeMap<SemanticId, Expression>,
) -> Result<Vec<CompiledAnchoredClock>> {
    let mut clocks: Vec<CompiledAnchoredClock> = Vec::new();
    // Every clock any expression names, including individual parameters no root reaches.
    let mut all = Vec::new();
    for (_, root) in roots {
        collect_clocks(root, &mut all);
    }
    for definition in definitions.values() {
        collect_clocks(definition, &mut all);
    }
    for (direction, clock) in all {
        validate_anchored_clock(direction, &clock)?;
        if !clocks
            .iter()
            .any(|c| c.direction == direction && c.clock == clock)
        {
            clocks.push(CompiledAnchoredClock {
                anchor_id: clock_anchor_synthetic_id(direction, &clock),
                defined_id: clock_defined_synthetic_id(direction, &clock),
                direction,
                clock,
                unguarded: BTreeSet::new(),
            });
        }
    }
    let mut walker = GuardWalk {
        definitions,
        visited: BTreeSet::new(),
        unguarded: BTreeSet::new(),
    };
    for (context, root) in roots {
        walker.walk(root, *context, &BTreeSet::new())?;
    }
    for (context, id) in walker.unguarded {
        if let Some(clock) = clocks.iter_mut().find(|c| c.anchor_id == id) {
            clock.unguarded.insert(context);
        }
    }
    Ok(clocks)
}

fn collect_clocks(expression: &Expression, out: &mut Vec<(ClockDirection, AnchoredClock)>) {
    if let Some((direction, clock)) = as_anchored_clock(expression) {
        out.push((direction, clock.clone()));
        return;
    }
    for child in crate::clock_switches::direct_children(expression) {
        collect_clocks(&child, out);
    }
}

struct GuardWalk<'a> {
    definitions: &'a BTreeMap<SemanticId, Expression>,
    /// `(context, parameter, guards)` already walked.
    visited: BTreeSet<(ClockContext, SemanticId, Vec<SemanticId>)>,
    /// `(context, anchor slot)` of every unguarded read.
    unguarded: BTreeSet<(ClockContext, SemanticId)>,
}

impl GuardWalk<'_> {
    fn walk(
        &mut self,
        expression: &Expression,
        context: ClockContext,
        guards: &BTreeSet<SemanticId>,
    ) -> Result<()> {
        if let Some((direction, clock)) = as_anchored_clock(expression) {
            if context == ClockContext::Dynamics && clock.anchor.records_only() {
                return Err(MantraError::Unsupported(format!(
                    "`{}` with anchor `{}` is read inside generic_ode dynamics, where it has no \
value: a previous record is defined only at a record (issue #303)",
                    direction.op(),
                    clock.anchor.kind()
                )));
            }
            if context == ClockContext::Dose {
                return Err(MantraError::Unsupported(format!(
                    "`{}` with anchor `{}` is read in a dose value; an anchored clock in a dose \
value is not yet supported (issue #303), though the literal `time` is",
                    direction.op(),
                    clock.anchor.kind()
                )));
            }
            let id = clock_anchor_synthetic_id(direction, clock);
            if !guards.contains(&id) {
                self.unguarded.insert((context, id));
            }
            return Ok(());
        }
        match expression {
            Expression::HasTimeAnchor { clock } => {
                if as_anchored_clock(clock).is_none() {
                    return Err(MantraError::Validation(
                        "`has_time_anchor` takes a `time_since` or `time_until` clock (issue #303)"
                            .into(),
                    ));
                }
                Ok(())
            }
            Expression::Individual { id } => {
                let key = (context, id.clone(), guards.iter().cloned().collect());
                if self.visited.insert(key) {
                    if let Some(definition) = self.definitions.get(id) {
                        self.walk(definition, context, guards)?;
                    }
                }
                Ok(())
            }
            Expression::Select {
                cmp,
                lhs,
                rhs,
                then,
                otherwise,
            } => {
                self.walk(lhs, context, guards)?;
                self.walk(rhs, context, guards)?;
                let (then_guards, otherwise_guards) = match guard_of(*cmp, lhs, rhs) {
                    Some((id, true)) => (with(guards, id), guards.clone()),
                    Some((id, false)) => (guards.clone(), with(guards, id)),
                    None => (guards.clone(), guards.clone()),
                };
                self.walk(then, context, &then_guards)?;
                self.walk(otherwise, context, &otherwise_guards)
            }
            _ => {
                for child in crate::clock_switches::direct_children(expression) {
                    self.walk(&child, context, guards)?;
                }
                Ok(())
            }
        }
    }
}

fn with(guards: &BTreeSet<SemanticId>, id: SemanticId) -> BTreeSet<SemanticId> {
    let mut out = guards.clone();
    out.insert(id);
    out
}

/// The clock a `select` condition guards and in which branch: `(slot, true)` when the condition
/// holds exactly where the clock has an anchor (the `then` branch is guarded), `(slot, false)`
/// when it holds exactly where it has none (the `otherwise` branch is).
fn guard_of(
    cmp: SelectComparison,
    lhs: &Expression,
    rhs: &Expression,
) -> Option<(SemanticId, bool)> {
    let (flag, constant, flag_on_left) = match (lhs, rhs) {
        (Expression::HasTimeAnchor { clock }, Expression::Constant { value }) => {
            (clock, *value, true)
        }
        (Expression::Constant { value }, Expression::HasTimeAnchor { clock }) => {
            (clock, *value, false)
        }
        _ => return None,
    };
    let (direction, clock) = as_anchored_clock(flag)?;
    let holds = |defined: f64| {
        let (a, b) = if flag_on_left {
            (defined, constant)
        } else {
            (constant, defined)
        };
        cmp.holds(a, b)
    };
    let id = clock_anchor_synthetic_id(direction, clock);
    match (holds(1.0), holds(0.0)) {
        (true, false) => Some((id, true)),
        (false, true) => Some((id, false)),
        _ => None,
    }
}

/// `expression` with every anchored clock written as what it reads (issue #303): `time_since` as
/// `time - anchor`, `time_until` as `anchor - time` and `has_time_anchor` as its definedness, each
/// slot as a `covariate` leaf (data, constant between anchor instants). The switch analysis then
/// sees a clock as the event time plus a per-subject constant.
pub(crate) fn clocks_as_data(expression: &Expression) -> Expression {
    if let Some((direction, clock)) = as_anchored_clock(expression) {
        let time = Box::new(Expression::Time {
            unit: clock.unit.clone(),
        });
        let anchor = Box::new(Expression::Covariate {
            id: clock_anchor_synthetic_id(direction, clock),
        });
        return match direction {
            ClockDirection::Since => Expression::Subtract {
                left: time,
                right: anchor,
            },
            ClockDirection::Until => Expression::Subtract {
                left: anchor,
                right: time,
            },
        };
    }
    if let Expression::HasTimeAnchor { clock } = expression {
        if let Some((direction, clock)) = as_anchored_clock(clock) {
            return Expression::Covariate {
                id: clock_defined_synthetic_id(direction, clock),
            };
        }
    }
    let mut value = serde_json::to_value(expression).expect("expressions serialize");
    rewrite_children(&mut value);
    serde_json::from_value(value).expect("a rewritten expression deserializes")
}

fn rewrite_children(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                if key == "op" {
                    continue;
                }
                rewrite_value(child);
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(rewrite_value),
        _ => {}
    }
}

fn rewrite_value(value: &mut serde_json::Value) {
    let is_expression = value.as_object().is_some_and(|map| map.contains_key("op"));
    if is_expression {
        if let Ok(expression) = serde_json::from_value::<Expression>(value.clone()) {
            *value =
                serde_json::to_value(clocks_as_data(&expression)).expect("expressions serialize");
            return;
        }
    }
    rewrite_children(value);
}

/// True when a slot id is an anchored clock's (issue #303).
pub fn is_clock_slot(id: &SemanticId) -> bool {
    id.0.starts_with("__clock::time_since::") || id.0.starts_with("__clock::time_until::")
}

/// One span of a subject between two consecutive anchor instants of its clocks, with each clock's
/// slots (anchor time and definedness) in force inside it (issue #303). A clock's selected anchor
/// is a different number in each span, so a switch on a clock has one instant per span.
#[derive(Debug, Clone, PartialEq)]
pub struct ClockPiece {
    pub start: f64,
    pub end: f64,
    pub slots: BTreeMap<SemanticId, f64>,
}

/// An instant at which a pointwise expression is evaluated (issue #303): its event time and the
/// slot values of every anchored clock there. A bare time is an instant with no clock slots, for
/// a model that reads none.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClockInstant {
    pub time: f64,
    pub slots: BTreeMap<SemanticId, f64>,
}

impl From<f64> for ClockInstant {
    fn from(time: f64) -> Self {
        Self {
            time,
            slots: BTreeMap::new(),
        }
    }
}

/// Whether any `dose_values` block of `model` declares `field` (`lag`, `duration`, ...): a dose
/// anchor whose instant reads that field would move with the parameters (issue #303).
pub fn model_sources_dose_field(model: &crate::ScientificModel, field: &str) -> bool {
    fn walk(value: &serde_json::Value, field: &str, inside: bool) -> bool {
        match value {
            serde_json::Value::Object(map) => {
                // A slot sourced `event` is the record's own value, not the model's.
                (inside
                    && map.get(field).is_some_and(|slot| {
                        slot.get("source").and_then(serde_json::Value::as_str) != Some("event")
                    }))
                    || map
                        .iter()
                        .any(|(key, child)| walk(child, field, inside || key == "dose_values"))
            }
            serde_json::Value::Array(items) => items.iter().any(|item| walk(item, field, inside)),
            _ => false,
        }
    }
    serde_json::to_value(model).is_ok_and(|value| walk(&value, field, false))
}
