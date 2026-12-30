//! Clocks (issue #303, Stages 3-4): `time_since` and `time_until` a typed anchor, the record's
//! declared `nominal_time`, a declared regimen's `regimen_cycle_time`, the `phase` of any of
//! those (or of the literal `time`), and `has_time_anchor`, which says whether such a clock has a
//! value.
//!
//! A clock is named in full where it is read: what anchors it (which records start or end it),
//! which of the matching anchors it selects, which side of an anchor at the evaluation's own
//! instant the evaluation sits on, and its unit. Nothing infers a clock and no evaluator
//! substitutes one clock for another. Every clock leaf is affine in the event time between the
//! instants where it changes (an anchor, a regimen cycle's start, a phase's wrap): its value is
//! `scale * (a * time + b * offset)` with `a`, `b` and `scale` fixed by its kind and `offset` a
//! synthetic `fixed` slot the engine fills per subject, constant between those instants (where
//! every solve stops). A second slot says whether the clock has a value. Both are keyed by a
//! digest of the clock's canonical definition, so every derivative path that reads `time` reads a
//! clock too.
//!
//! A clock with no value is never given one. Where it is read outside the branch of a `select` on
//! its own `has_time_anchor`, every subject is checked before execution and one that would read it
//! where it has no value is refused by name (subject, clock, first such time); inside such a
//! branch the slot is never read. Which reads are guarded, and in which context (dynamics, a
//! record, a dose, an initial value), is decided here at compilation.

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
/// event document carries, or an instant computed from one record's own data or from a rule the
/// model declares; none is inferred. A subject or domain origin (birth, enrollment, diagnosis,
/// randomization, a gestational origin) is an occurrence of a declared marker series, read through
/// `marker`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TimeAnchor {
    /// A `dose` record, optionally of one route and with one declared tag at one level.
    /// `basis: record` is the record's own time; `administration` adds the dose's lag from its
    /// own data (a model-sourced lag moves with the parameters and is refused until
    /// parameter-dependent switches are supported).
    Dose {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        administration: Option<AnchorAdministration>,
        basis: DoseAnchorBasis,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tag: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        level: Option<String>,
    },
    /// The start of a dose given over a duration (`rate` or `duration` in its own data), at its
    /// administration instant (record time plus the dose's own data lag).
    InfusionStart {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        administration: Option<AnchorAdministration>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tag: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        level: Option<String>,
    },
    /// The end of such a dose: its start plus its duration, both from its own data.
    InfusionEnd {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        administration: Option<AnchorAdministration>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tag: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        level: Option<String>,
    },
    /// A `reset` record. `all` matches a reset of every compartment only (a partial reset never
    /// restarts this clock); a list matches a reset whose compartments include every one named.
    Reset { compartments: ResetCompartments },
    /// An occurrence of a declared marker series.
    Marker { series: String },
    /// The subject's `state_start` (event time 0 for a subject that declares none).
    StateStart,
    /// The boundary of an occasion of the model's occasion-level block: the time of the record
    /// that triggers it under the block's own rule. Records before the first boundary (however
    /// the rule's `before_first_boundary` places them) have no occasion start before them.
    OccasionStart,
    /// The boundary of a period of the model's period-level block, nested in occasions as that
    /// block's rule resolves them; never an occasion's boundary.
    PeriodStart,
    /// The record before the evaluated record, in canonical order. Records only: it has no value
    /// between records, so a dynamics read is refused.
    PreviousRecord,
    /// The observation before the evaluated record, in canonical order, optionally on one
    /// endpoint. Records only, as `previous_record`.
    PreviousObservation {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        endpoint: Option<SemanticId>,
    },
    /// The observed events of a recurrent `time_to_event` endpoint (issue #401), read only by
    /// that endpoint's own hazard and only from the left (`side: before`). Under `last` the
    /// process's origin counts as an anchor too (the state start, or the declared event before a
    /// delayed entry), so the clock is the current gap; `first` and `{index: n}` count events
    /// alone, so `has_time_anchor` of the `n`-th says whether `n` events have happened.
    Event { endpoint: SemanticId },
    /// While a `time_to_event` endpoint's subject is in one of its risk windows (issue #401):
    /// compilation's own, refused in an authored model.
    #[schemars(skip)]
    AtRisk {
        endpoint: SemanticId,
        window: RiskWindow,
    },
}

/// Which of an endpoint's risk windows an `at_risk` anchor marks (issue #401).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RiskWindow {
    /// At risk and known to be event-free: up to the record, or to the last event-free
    /// assessment of a left- or interval-censored event.
    Survived,
    /// At risk between the two assessments an event fell between.
    Assessed,
}

impl TimeAnchor {
    /// True for an anchor compilation writes and no author does.
    pub fn is_internal(&self) -> bool {
        matches!(self, Self::AtRisk { .. })
    }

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
            Self::OccasionStart => "occasion_start",
            Self::PeriodStart => "period_start",
            Self::PreviousRecord => "previous_record",
            Self::PreviousObservation { .. } => "previous_observation",
            Self::Event { .. } => "event",
            Self::AtRisk { .. } => "at_risk",
        }
    }

    /// The `(tag, level)` a dose anchor filters on, if any.
    pub fn tag_filter(&self) -> Option<(&str, &str)> {
        match self {
            Self::Dose { tag, level, .. }
            | Self::InfusionStart { tag, level, .. }
            | Self::InfusionEnd { tag, level, .. } => tag.as_deref().zip(level.as_deref()),
            _ => None,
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

/// The range of a `phase`: `unit` is `[0, 1)`, `radians` is `[0, 2 pi)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PhaseRange {
    Unit,
    Radians,
}

impl PhaseRange {
    /// The length of one turn.
    pub fn turn(self) -> f64 {
        match self {
            Self::Unit => 1.0,
            Self::Radians => std::f64::consts::TAU,
        }
    }
}

/// What a calendar clock projects the subject's declared calendar origin to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CalendarProjection {
    /// Civil time elapsed since local midnight, in the clock's unit: it restarts at each local
    /// midnight and steps at each daylight-saving transition.
    TimeOfDay,
    /// ISO weekday, Monday 1 to Sunday 7.
    DayOfWeek,
    /// Day of the civil year, 1 to 366.
    DayOfYear,
    /// The civil date as days since 1970-01-01.
    DateOrdinal,
}

/// One clock leaf as the plan reads it (issue #303): its value is
/// `scale * (a * time + b * offset)` between the instants where its `offset` slot changes.
#[derive(Debug, Clone, PartialEq)]
pub enum ClockLeaf {
    /// The literal event time, only as the clock a `phase` reads.
    Time { unit: Unit },
    /// `time_since` or `time_until` a typed anchor: `a = 1, b = -1` or `a = -1, b = 1`, the
    /// offset the selected anchor's time.
    Anchored {
        direction: ClockDirection,
        clock: AnchoredClock,
    },
    /// The record's declared `nominal_time`: `a = 0, b = 1`. Records only.
    Nominal { unit: Unit },
    /// Time within the current cycle of a declared regimen (a numeric event series whose value at
    /// each occurrence is its cycle period): `a = 1, b = -1`, the offset the current cycle's start.
    RegimenCycle { series: String, unit: Unit },
    /// A projection of the subject's declared calendar origin in its declared zone: the time of
    /// day is `a = 1, b = -1` (the offset the event time of its last local midnight, moved by any
    /// transition since), the day counts `a = 0, b = 1`.
    Calendar {
        projection: CalendarProjection,
        unit: Unit,
    },
    /// The phase of another clock against a declared period and origin, in `[0, turn)`: the
    /// inner clock's `a`, `b = -1`, `scale = turn / period`; the offset changes at the inner
    /// clock's own instants and at every wrap.
    Phase {
        inner: Box<ClockLeaf>,
        period: f64,
        origin: f64,
        range: PhaseRange,
    },
}

impl ClockLeaf {
    /// The clock an expression is, or `None`: the literal `time` is not a clock leaf on its own
    /// (it needs no slot), only as a `phase`'s clock.
    pub fn of(expression: &Expression) -> Option<Self> {
        match expression {
            Expression::TimeSince(clock) => Some(Self::Anchored {
                direction: ClockDirection::Since,
                clock: (**clock).clone(),
            }),
            Expression::TimeUntil(clock) => Some(Self::Anchored {
                direction: ClockDirection::Until,
                clock: (**clock).clone(),
            }),
            Expression::NominalTime { unit } => Some(Self::Nominal { unit: unit.clone() }),
            Expression::RegimenCycleTime { series, unit } => Some(Self::RegimenCycle {
                series: series.clone(),
                unit: unit.clone(),
            }),
            Expression::Calendar { projection, unit } => Some(Self::Calendar {
                projection: *projection,
                unit: unit.clone(),
            }),
            Expression::Phase {
                clock,
                period,
                origin,
                range,
            } => {
                let inner = match clock.as_ref() {
                    Expression::Time { unit } => Self::Time { unit: unit.clone() },
                    other => Self::of(other)?,
                };
                Some(Self::Phase {
                    inner: Box::new(inner),
                    period: *period,
                    origin: *origin,
                    range: *range,
                })
            }
            _ => None,
        }
    }

    /// The operation's name.
    pub fn op(&self) -> &'static str {
        match self {
            Self::Time { .. } => "time",
            Self::Anchored { direction, .. } => direction.op(),
            Self::Nominal { .. } => "nominal_time",
            Self::RegimenCycle { .. } => "regimen_cycle_time",
            Self::Calendar { .. } => "calendar",
            Self::Phase { .. } => "phase",
        }
    }

    /// The clock as authored, unit included, for `inspect-model`'s `reads.clocks` (issue #303).
    pub fn report(&self) -> serde_json::Value {
        let unit = |unit: &Unit| serde_json::to_value(unit).expect("a unit serializes");
        match self {
            Self::Time { unit: u } => serde_json::json!({"op": "time", "unit": unit(u)}),
            Self::Anchored { direction, clock } => {
                let mut value = serde_json::to_value(clock).expect("a clock serializes");
                if let Some(map) = value.as_object_mut() {
                    map.insert("op".into(), direction.op().into());
                }
                value
            }
            Self::Nominal { unit: u } => serde_json::json!({"op": "nominal_time", "unit": unit(u)}),
            Self::RegimenCycle { series, unit: u } => serde_json::json!({
                "op": "regimen_cycle_time", "series": series, "unit": unit(u)}),
            Self::Calendar {
                projection,
                unit: u,
            } => serde_json::json!({"op": "calendar", "projection": projection, "unit": unit(u)}),
            Self::Phase {
                inner,
                period,
                origin,
                range,
            } => serde_json::json!({
                "op": "phase", "clock": inner.report(), "period": period, "origin": origin,
                "range": range}),
        }
    }

    /// The canonical definition the slots are keyed by. A unit changes no slot: every clock unit
    /// equals the events' time unit in scale.
    fn key(&self) -> serde_json::Value {
        match self {
            Self::Time { .. } => serde_json::json!({"op": "time"}),
            // Stage 3's key, unchanged.
            Self::Anchored { direction, clock } => serde_json::json!({
                "direction": direction,
                "anchor": clock.anchor,
                "select": clock.select,
                "side": clock.side,
            }),
            Self::Nominal { .. } => serde_json::json!({"op": "nominal_time"}),
            Self::RegimenCycle { series, .. } => {
                serde_json::json!({"op": "regimen_cycle_time", "series": series})
            }
            Self::Calendar { projection, .. } => {
                serde_json::json!({"op": "calendar", "projection": projection})
            }
            Self::Phase {
                inner,
                period,
                origin,
                range,
            } => serde_json::json!({
                "op": "phase",
                "clock": inner.key(),
                "period": period,
                "origin": origin,
                "range": range,
            }),
        }
    }

    fn digest(&self) -> String {
        let bytes = serde_json::to_vec(&self.key()).expect("a clock serializes");
        let hash = Sha256::digest(&bytes);
        hash.iter().take(8).map(|b| format!("{b:02x}")).collect()
    }

    /// The `fixed` slot holding the clock's offset (an anchored clock's selected anchor time).
    pub fn offset_id(&self) -> SemanticId {
        let suffix = if matches!(self, Self::Anchored { .. }) {
            "anchor"
        } else {
            "offset"
        };
        SemanticId(format!(
            "__clock::{}::{}::{suffix}",
            self.op(),
            self.digest()
        ))
    }

    /// The `fixed` slot holding 1 where the clock has a value and 0 where it has none. A phase
    /// has a value exactly where its clock does, and shares its slot.
    pub fn defined_id(&self) -> SemanticId {
        match self {
            Self::Phase { inner, .. } if !matches!(**inner, Self::Time { .. }) => {
                inner.defined_id()
            }
            _ => SemanticId(format!(
                "__clock::{}::{}::defined",
                self.op(),
                self.digest()
            )),
        }
    }

    /// `(a, b, scale)` of `scale * (a * time + b * offset)`.
    pub fn formula(&self) -> (f64, f64, f64) {
        match self {
            Self::Time { .. } => (1.0, 0.0, 1.0),
            Self::Anchored {
                direction: ClockDirection::Since,
                ..
            } => (1.0, -1.0, 1.0),
            Self::Anchored {
                direction: ClockDirection::Until,
                ..
            } => (-1.0, 1.0, 1.0),
            Self::Nominal { .. } => (0.0, 1.0, 1.0),
            Self::RegimenCycle { .. } => (1.0, -1.0, 1.0),
            Self::Calendar {
                projection: CalendarProjection::TimeOfDay,
                ..
            } => (1.0, -1.0, 1.0),
            Self::Calendar { .. } => (0.0, 1.0, 1.0),
            Self::Phase {
                inner,
                period,
                range,
                ..
            } => (inner.formula().0, -1.0, range.turn() / period),
        }
    }

    /// True for a clock that has a value only at a record.
    pub fn records_only(&self) -> bool {
        match self {
            Self::Time { .. } | Self::RegimenCycle { .. } | Self::Calendar { .. } => false,
            Self::Anchored { clock, .. } => clock.anchor.records_only(),
            Self::Nominal { .. } => true,
            Self::Phase { inner, .. } => inner.records_only(),
        }
    }

    /// False for a clock that has a value wherever time is in scope (a phase of the literal
    /// `time`); such a clock needs no guard.
    pub fn may_be_undefined(&self) -> bool {
        match self {
            Self::Time { .. } => false,
            Self::Phase { inner, .. } => inner.may_be_undefined(),
            _ => true,
        }
    }

    /// The time unit the clock reads the event axis in.
    pub fn time_unit(&self) -> &Unit {
        match self {
            Self::Time { unit }
            | Self::Nominal { unit }
            | Self::RegimenCycle { unit, .. }
            | Self::Calendar { unit, .. } => unit,
            Self::Anchored { clock, .. } => &clock.unit,
            Self::Phase { inner, .. } => inner.time_unit(),
        }
    }

    /// Whether `guards` hold a risk window of the endpoint whose events this clock reads (issue
    /// #401): a gap's origin is at or before entry, so inside the window the clock has a value.
    fn has_value_at_risk(&self, guards: &BTreeSet<SemanticId>) -> bool {
        let Self::Anchored { clock, .. } = self else {
            return false;
        };
        let TimeAnchor::Event { endpoint } = &clock.anchor else {
            return false;
        };
        clock.select == AnchorSelect::Named(AnchorSelectName::Last)
            && [RiskWindow::Survived, RiskWindow::Assessed]
                .into_iter()
                .any(|window| {
                    let gate = crate::time_to_event::at_risk_clock(endpoint, window);
                    ClockLeaf::of(&gate).is_some_and(|leaf| guards.contains(&leaf.defined_id()))
                })
    }

    /// True for a clock compilation writes and no author does (issue #401).
    pub fn is_internal(&self) -> bool {
        matches!(self, Self::Anchored { clock, .. } if clock.anchor.is_internal())
    }

    /// The clock as authored, for messages.
    pub fn describe(&self) -> String {
        match self {
            Self::Anchored { clock, .. } if clock.anchor.is_internal() => {
                "a time_to_event endpoint's risk window".into()
            }
            Self::Anchored { direction, clock } => {
                let spec = serde_json::to_string(clock).unwrap_or_default();
                format!("{} {spec}", direction.op())
            }
            _ => {
                let mut key = self.key();
                if let Some(map) = key.as_object_mut() {
                    map.remove("op");
                    if map.is_empty() {
                        return self.op().to_owned();
                    }
                }
                format!("{} {key}", self.op())
            }
        }
    }

    /// Checks one clock as authored.
    pub(crate) fn validate(&self) -> Result<()> {
        let refuse = |why: &str| {
            Err(MantraError::Validation(format!(
                "`{}` {why} (issue #303)",
                self.op()
            )))
        };
        if self.time_unit().symbol.trim().is_empty() {
            return refuse("declares an empty unit; a clock's unit is mandatory");
        }
        match self {
            Self::Time { .. } | Self::Nominal { .. } | Self::Calendar { .. } => Ok(()),
            Self::Anchored { direction, clock } => validate_anchored_clock(*direction, clock),
            Self::RegimenCycle { series, .. } => {
                if series.trim().is_empty() {
                    refuse("names no regimen series")
                } else {
                    Ok(())
                }
            }
            Self::Phase {
                inner,
                period,
                origin,
                ..
            } => {
                if matches!(**inner, Self::Phase { .. }) {
                    return refuse("reads a phase; a phase is of a clock, not of another phase");
                }
                if !(period.is_finite() && *period > 0.0) {
                    return refuse("declares a period that is not a positive number");
                }
                if !origin.is_finite() {
                    return refuse("declares an origin that is not a finite number");
                }
                inner.validate()
            }
        }
    }
}

/// One distinct clock a plan reads, with its slots and the contexts in which some read of it is
/// not guarded by its own `has_time_anchor`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledClock {
    pub leaf: ClockLeaf,
    /// The `fixed` slot holding the clock's offset.
    pub offset_id: SemanticId,
    /// The `fixed` slot holding 1 where the clock has a value and 0 where it has none.
    pub defined_id: SemanticId,
    /// The contexts with a read of this clock outside a branch its `has_time_anchor` guards.
    pub unguarded: BTreeSet<ClockContext>,
    /// Every context with a read of this clock, guarded or not.
    pub contexts: BTreeSet<ClockContext>,
}

impl CompiledClock {
    /// The clock as authored, for messages.
    pub fn describe(&self) -> String {
        self.leaf.describe()
    }

    /// The clock as authored, with every context a read of it is evaluated in and the contexts
    /// where a read is not guarded by its own `has_time_anchor` (issue #303, `inspect-model`).
    pub fn report(&self) -> serde_json::Value {
        let mut value = self.leaf.report();
        if let Some(map) = value.as_object_mut() {
            map.insert("contexts".into(), serde_json::json!(self.contexts));
            map.insert("unguarded".into(), serde_json::json!(self.unguarded));
        }
        value
    }
}

/// Checks one anchored clock as authored: its selection fits its direction and anchor, and its
/// unit is named.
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
    match &clock.anchor {
        TimeAnchor::Reset {
            compartments: ResetCompartments::Named(names),
        } if names.is_empty() => {
            return refuse("names no compartment; use `all` for a reset of every one".into())
        }
        TimeAnchor::Marker { series } if series.trim().is_empty() => {
            return refuse("names no marker series".into())
        }
        TimeAnchor::Dose { tag, level, .. }
        | TimeAnchor::InfusionStart { tag, level, .. }
        | TimeAnchor::InfusionEnd { tag, level, .. } => match (tag, level) {
            (Some(_), None) | (None, Some(_)) => {
                return refuse(
                    "names a dose tag without a level or a level without a tag; a tag filter \
names both"
                        .into(),
                )
            }
            (Some(tag), Some(level)) if tag.trim().is_empty() || level.trim().is_empty() => {
                return refuse("names an empty dose tag or level".into())
            }
            _ => {}
        },
        _ => {}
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
                    "initial_state" | "assignments" => ClockContext::InitialState,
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
    // A declared output is evaluated at a record, like an endpoint that reads it.
    if let Some(interface) = model.get("interface") {
        push(ClockContext::Record, interface);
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
pub(crate) fn compile_clocks(
    roots: &[(ClockContext, Expression)],
    definitions: &BTreeMap<SemanticId, Expression>,
) -> Result<Vec<CompiledClock>> {
    let mut clocks: Vec<CompiledClock> = Vec::new();
    // Every clock any expression names, including individual parameters no root reaches.
    let mut all = Vec::new();
    for (_, root) in roots {
        collect_clocks(root, &mut all)?;
    }
    for definition in definitions.values() {
        collect_clocks(definition, &mut all)?;
    }
    for leaf in all {
        leaf.validate()?;
        if !clocks.iter().any(|c| c.leaf == leaf) {
            clocks.push(CompiledClock {
                offset_id: leaf.offset_id(),
                defined_id: leaf.defined_id(),
                leaf,
                unguarded: BTreeSet::new(),
                contexts: BTreeSet::new(),
            });
        }
    }
    let mut walker = GuardWalk {
        definitions,
        visited: BTreeSet::new(),
        unguarded: BTreeSet::new(),
        read: BTreeSet::new(),
    };
    for (context, root) in roots {
        walker.walk(root, *context, &BTreeSet::new())?;
    }
    for (context, id) in walker.unguarded {
        for clock in clocks.iter_mut().filter(|c| c.defined_id == id) {
            clock.unguarded.insert(context);
        }
    }
    for (context, id) in walker.read {
        for clock in clocks.iter_mut().filter(|c| c.offset_id == id) {
            clock.contexts.insert(context);
        }
    }
    Ok(clocks)
}

fn not_a_clock(op: &str) -> MantraError {
    MantraError::Validation(format!(
        "`{op}` takes a clock: `time_since`, `time_until`, `nominal_time`, `regimen_cycle_time`, \
`calendar`{} (issue #303)",
        if op == "phase" {
            " or the literal `time`"
        } else {
            " or a `phase` of one"
        }
    ))
}

fn collect_clocks(expression: &Expression, out: &mut Vec<ClockLeaf>) -> Result<()> {
    if let Expression::Phase { .. } = expression {
        let leaf = ClockLeaf::of(expression).ok_or_else(|| not_a_clock("phase"))?;
        out.push(leaf);
        return Ok(());
    }
    if let Some(leaf) = ClockLeaf::of(expression) {
        out.push(leaf);
        return Ok(());
    }
    for child in crate::clock_switches::direct_children(expression) {
        collect_clocks(&child, out)?;
    }
    Ok(())
}

struct GuardWalk<'a> {
    definitions: &'a BTreeMap<SemanticId, Expression>,
    /// `(context, parameter, guards)` already walked.
    visited: BTreeSet<(ClockContext, SemanticId, Vec<SemanticId>)>,
    /// `(context, definedness slot)` of every unguarded read.
    unguarded: BTreeSet<(ClockContext, SemanticId)>,
    /// `(context, offset slot)` of every read.
    read: BTreeSet<(ClockContext, SemanticId)>,
}

impl GuardWalk<'_> {
    fn walk(
        &mut self,
        expression: &Expression,
        context: ClockContext,
        guards: &BTreeSet<SemanticId>,
    ) -> Result<()> {
        if let Some(leaf) = ClockLeaf::of(expression) {
            if context == ClockContext::Dynamics && leaf.records_only() {
                return Err(MantraError::Unsupported(format!(
                    "`{}` is read inside generic_ode dynamics, where it has no value: it is \
defined only at a record (issue #303)",
                    leaf.describe()
                )));
            }
            let id = leaf.defined_id();
            self.read.insert((context, leaf.offset_id()));
            if leaf.may_be_undefined() && !guards.contains(&id) && !leaf.has_value_at_risk(guards) {
                self.unguarded.insert((context, id));
            }
            return Ok(());
        }
        match expression {
            Expression::Phase { .. } => Err(not_a_clock("phase")),
            Expression::HasTimeAnchor { clock } => match ClockLeaf::of(clock) {
                // Its definedness is a read too (issue #401): dynamics that read nothing else of the
                // clock still stop where it changes.
                Some(leaf) if leaf.may_be_undefined() => {
                    self.read.insert((context, leaf.offset_id()));
                    Ok(())
                }
                Some(_) => Err(MantraError::Validation(
                    "`has_time_anchor` of a phase of the literal `time` is always 1; read the \
phase directly (issue #303)"
                        .into(),
                )),
                None => Err(not_a_clock("has_time_anchor")),
            },
            Expression::Individual { id } => {
                let key = (context, id.clone(), guards.iter().cloned().collect());
                if self.visited.insert(key) {
                    if let Some(definition) = self.definitions.get(id) {
                        self.walk(definition, context, guards)?;
                    }
                }
                Ok(())
            }
            // A smoothed `select` is continuous: no value jumps in the parameters.
            Expression::Select {
                lhs,
                rhs,
                then,
                otherwise,
                smoothing: Some(smoothing),
                ..
            } => self.walk(
                &crate::smoothed_select(lhs, rhs, then, otherwise, smoothing),
                context,
                guards,
            ),
            Expression::Select {
                cmp,
                lhs,
                rhs,
                then,
                otherwise,
                smoothing: None,
            } => {
                if context != ClockContext::Dynamics
                    && crate::clock_switches::is_moving_time_comparison(lhs, rhs, self.definitions)
                {
                    return Err(MantraError::Unsupported(format!(
                        "a `select` in {} compares the event time with a parameter: the value \
would jump in the parameters where the instant crosses it; a switch at an instant that moves with \
the parameters is supported inside generic_ode dynamics only (issue #303)",
                        match context {
                            ClockContext::Record => "an output or likelihood",
                            ClockContext::Dose => "a dose value",
                            ClockContext::InitialState => "an initial state",
                            ClockContext::Dynamics => unreachable!(),
                        }
                    )));
                }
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
/// holds exactly where the clock has a value (the `then` branch is guarded), `(slot, false)` when
/// it holds exactly where it has none (the `otherwise` branch is).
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
    let leaf = ClockLeaf::of(flag)?;
    let holds = |defined: f64| {
        let (a, b) = if flag_on_left {
            (defined, constant)
        } else {
            (constant, defined)
        };
        cmp.holds(a, b)
    };
    let id = leaf.defined_id();
    match (holds(1.0), holds(0.0)) {
        (true, false) => Some((id, true)),
        (false, true) => Some((id, false)),
        _ => None,
    }
}

/// `expression` with every clock written as what it reads (issue #303): `scale * (a * time + b *
/// offset)` and `has_time_anchor` as its definedness, each slot as a `covariate` leaf (data,
/// constant between the clock's instants). The switch analysis then sees a clock as the event
/// time plus a per-subject constant.
pub(crate) fn clocks_as_data(expression: &Expression) -> Expression {
    if let Some(leaf) = ClockLeaf::of(expression) {
        let (a, b, scale) = leaf.formula();
        let constant = |value: f64| Expression::Constant { value };
        let mut terms = Vec::new();
        if a != 0.0 {
            terms.push(Expression::Multiply {
                args: vec![
                    constant(a),
                    Expression::Time {
                        unit: leaf.time_unit().clone(),
                    },
                ],
            });
        }
        terms.push(Expression::Multiply {
            args: vec![
                constant(b),
                Expression::Covariate {
                    id: leaf.offset_id(),
                },
            ],
        });
        return Expression::Multiply {
            args: vec![constant(scale), Expression::Add { args: terms }],
        };
    }
    if let Expression::HasTimeAnchor { clock } = expression {
        if let Some(leaf) = ClockLeaf::of(clock) {
            return Expression::Covariate {
                id: leaf.defined_id(),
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

/// True when a slot id is a clock's (issue #303), not the literal time's.
pub fn is_clock_slot(id: &SemanticId) -> bool {
    id.0.starts_with("__clock::") && id.0 != crate::TIME_LEAF_SYNTHETIC_ID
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
    /// The declared state assignment a reset at this instant applies (issue #329, slice 3), or
    /// `None` for the initial state.
    pub assignment: Option<SemanticId>,
    /// The declared equilibration of the state start this instant is (issue #329, slice 3): the
    /// baseline is then the dynamics' equilibrium from the declared initial state.
    pub equilibrate: Option<mantra_types::equilibration::StartEquilibration>,
    /// The regimen whose periodic state a reset at this instant sets (issue #495). The state is
    /// the engine's to compute (`mantra-engine`'s `steady_state.rs`);
    /// [`crate::ExecutableModelPlan::initial_state_forward`] refuses an instant that carries one.
    pub steady_state: Option<Box<mantra_types::steady_state::SteadyStateRegimen>>,
}

impl From<f64> for ClockInstant {
    fn from(time: f64) -> Self {
        Self {
            time,
            slots: BTreeMap::new(),
            assignment: None,
            steady_state: None,
            equilibrate: None,
        }
    }
}

impl ClockInstant {
    /// The same instant as an equilibrated state start, when `equilibrate` is declared.
    pub fn with_equilibration(
        mut self,
        equilibrate: Option<&mantra_types::equilibration::StartEquilibration>,
    ) -> Self {
        self.equilibrate = equilibrate.cloned();
        self
    }

    /// The same instant as a reset to the periodic state of `regimen`, when one is declared.
    pub fn with_steady_state(
        mut self,
        regimen: Option<&mantra_types::steady_state::SteadyStateRegimen>,
    ) -> Self {
        self.steady_state = regimen.cloned().map(Box::new);
        self
    }

    /// The same instant, evaluating the declared state assignment `assignment` in place of the
    /// initial state.
    pub fn with_assignment(mut self, assignment: Option<&str>) -> Self {
        self.assignment = assignment.map(|id| SemanticId(id.to_string()));
        self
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
