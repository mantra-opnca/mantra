//! The per-subject clock resolver (issue #303, Stages 3-4).
//!
//! Built once per subject from its canonical source records (never from a kernel's lowered stream,
//! a solver segment or an adjoint chunk), it gives each clock the plan reads
//! (`ExecutableModelPlan::clocks`) its offset slot and its definedness:
//!
//! - inside `generic_ode` dynamics, piece by piece between consecutive instants where some clock
//!   changes (an anchor, a regimen cycle's start, a phase's wrap), as breakpoints the solve stops
//!   at and enters into `fixed` (a clock is then affine in the event time between stops, as smooth
//!   as the event time);
//! - at a record (an output, a likelihood, an initial value), where an anchor at the record's own
//!   instant counts as passed for `side: after` and as still to come for `side: before`.
//!
//! A read that compilation found unguarded by the clock's own `has_time_anchor` is checked here,
//! per subject and context, before anything executes: one that would read the clock where it has
//! no value is refused by name, never given 0 or NaN.

use std::collections::BTreeMap;

use mantra_data::calendar::{Calendar, Projection};
use mantra_data::{
    AnalysisProbeSide, DoseTagValue, EventKind, EventRecord, SeriesValue, SubjectEvents,
};
use mantra_model::clocks::{
    AnchorAdministration, AnchorSelect, AnchorSelectName, AnchorSide, CalendarProjection,
    ClockContext, ClockDirection, ClockInstant, ClockLeaf, ClockPiece, CompiledClock,
    DoseAnchorBasis, ResetCompartments, TimeAnchor,
};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result, SemanticId};

use crate::covariates::SeriesCovariateBreakpoint;

/// The most solver stops one clock may add to one subject (a regimen's cycles, a phase's wraps).
const MAX_CLOCK_STOPS: usize = 1_000_000;

/// One subject's clocks.
#[derive(Debug, Clone, Default)]
pub struct SubjectClocks {
    clocks: Vec<ResolvedClock>,
    start: f64,
    end: f64,
}

#[derive(Debug, Clone)]
struct ResolvedClock {
    compiled: CompiledClock,
    source: Source,
}

/// Where one clock's offset comes from.
#[derive(Debug, Clone)]
enum Source {
    /// The literal event time (a phase's clock): no offset.
    Literal,
    /// A non-records-only anchor's matching instants (in canonical order for a positional
    /// selection, time order otherwise).
    Anchors {
        direction: ClockDirection,
        select: AnchorSelect,
        side: AnchorSide,
        instants: Vec<f64>,
    },
    PreviousRecord,
    PreviousObservation {
        endpoint: Option<SemanticId>,
    },
    Nominal,
    /// A regimen's occurrences, `(start, period)` in time order.
    Regimen(Vec<(f64, f64)>),
    /// The spans `[start, end)` a time_to_event endpoint's subject is in one of its risk windows
    /// (issue #401): defined inside them and nowhere else.
    Windows(Vec<(f64, f64)>),
    /// The subject's declared calendar, if it declares one.
    Calendar {
        calendar: Option<Calendar>,
        projection: Projection,
    },
    /// A phase of `inner`, whose formula is `a * time + b * offset`.
    Phase {
        inner: Box<Source>,
        a: f64,
        b: f64,
        period: f64,
        origin: f64,
    },
}

/// Where an offset is evaluated.
#[derive(Clone, Copy)]
enum At<'a> {
    /// Strictly inside a dynamics piece (or at a zero-width one): every anchor at or before it
    /// has passed.
    Piece(f64),
    /// An instant outside any record (the state start, a reset): the clock's own side decides.
    Instant(f64),
    /// The `index`-th record of `subject`.
    Record(&'a SubjectEvents, usize),
}

impl At<'_> {
    fn time(&self) -> f64 {
        match self {
            Self::Piece(time) | Self::Instant(time) => *time,
            Self::Record(subject, index) => subject.events[*index].time,
        }
    }
}

impl Source {
    /// The clock's offset at `at`, or `None` where it has no value.
    fn offset(&self, at: At<'_>) -> Option<f64> {
        match self {
            Self::Literal => Some(0.0),
            Self::Anchors {
                direction,
                select: selection,
                side,
                instants,
            } => {
                let time = at.time();
                match at {
                    At::Piece(_) => select(instants, *direction, *selection, |a| a <= time),
                    _ => select(instants, *direction, *selection, |a| passed(a, time, *side)),
                }
            }
            Self::PreviousRecord => match at {
                At::Record(subject, index) => previous(subject, index, is_counted_record),
                _ => None,
            },
            Self::PreviousObservation { endpoint } => match at {
                At::Record(subject, index) => previous(subject, index, |r| {
                    r.event.is_observation()
                        && endpoint
                            .as_ref()
                            .is_none_or(|id| r.endpoint.as_ref() == Some(id))
                }),
                _ => None,
            },
            Self::Nominal => match at {
                At::Record(subject, index) => subject.events[index].nominal_time,
                _ => None,
            },
            Self::Regimen(cycles) => {
                let time = at.time();
                // A cycle's start is its own first instant: it has passed at that instant.
                let &(start, period) = cycles.iter().rev().find(|(start, _)| *start <= time)?;
                Some(start + ((time - start) / period).floor() * period)
            }
            Self::Windows(spans) => {
                let time = at.time();
                spans
                    .iter()
                    .find(|(start, end)| *start <= time && time < *end)
                    .map(|(start, _)| *start)
            }
            Self::Calendar {
                calendar,
                projection,
            } => {
                let calendar = calendar.as_ref()?;
                let time = at.time();
                let value = calendar.project(time, *projection);
                Some(if *projection == Projection::TimeOfDay {
                    time - value
                } else {
                    value
                })
            }
            Self::Phase {
                inner,
                a,
                b,
                period,
                origin,
            } => {
                let inner_offset = inner.offset(at)?;
                let value = a * at.time() + b * inner_offset;
                let turns = ((value - origin) / period).floor();
                Some(origin + turns * period - b * inner_offset)
            }
        }
    }

    /// The instants inside `(start, end)` where the offset changes.
    fn cuts(&self, start: f64, end: f64) -> Result<Vec<f64>> {
        let inside = |time: f64| start < time && time < end;
        let mut cuts = match self {
            Self::Literal
            | Self::PreviousRecord
            | Self::PreviousObservation { .. }
            | Self::Nominal => Vec::new(),
            Self::Anchors { instants, .. } => {
                instants.iter().copied().filter(|&t| inside(t)).collect()
            }
            Self::Windows(spans) => spans
                .iter()
                .flat_map(|&(start, end)| [start, end])
                .filter(|&t| inside(t))
                .collect(),
            Self::Calendar {
                calendar,
                projection,
            } => match calendar {
                Some(calendar) => calendar.changes(start, end, *projection, MAX_CLOCK_STOPS)?,
                None => Vec::new(),
            },
            Self::Regimen(cycles) => {
                let mut cuts = Vec::new();
                for (index, &(begin, period)) in cycles.iter().enumerate() {
                    let stop = cycles.get(index + 1).map_or(end, |next| next.0.min(end));
                    let mut k = 0u64;
                    loop {
                        let time = begin + k as f64 * period;
                        if time >= stop {
                            break;
                        }
                        if inside(time) {
                            cuts.push(time);
                        }
                        k += 1;
                        if cuts.len() > MAX_CLOCK_STOPS {
                            return Err(too_many_stops("regimen_cycle_time", period));
                        }
                    }
                }
                cuts
            }
            Self::Phase {
                inner,
                a,
                b,
                period,
                origin,
            } => {
                let mut cuts = inner.cuts(start, end)?;
                let mut bounds = vec![start];
                bounds.extend(cuts.iter().copied());
                bounds.push(end.max(start));
                for pair in bounds.windows(2) {
                    let (from, to) = (pair[0], pair[1]);
                    if *a == 0.0 || to <= from {
                        continue;
                    }
                    let Some(inner_offset) = inner.offset(At::Piece(0.5 * (from + to))) else {
                        continue;
                    };
                    let value = |t: f64| a * t + b * inner_offset;
                    let (low, high) = {
                        let (u, v) = (value(from), value(to));
                        (u.min(v), u.max(v))
                    };
                    let first = ((low - origin) / period).ceil() as i64;
                    let last = ((high - origin) / period).floor() as i64;
                    if (last - first) as usize > MAX_CLOCK_STOPS {
                        return Err(too_many_stops("phase", *period));
                    }
                    for turn in first..=last {
                        let time = (origin + turn as f64 * period - b * inner_offset) / a;
                        if from < time && time < to {
                            cuts.push(time);
                        }
                    }
                }
                cuts
            }
        };
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        Ok(cuts)
    }
}

fn too_many_stops(op: &str, period: f64) -> MantraError {
    MantraError::Unsupported(format!(
        "`{op}` with period {period} would stop one subject's solve more than {MAX_CLOCK_STOPS} \
times over its records; a period that short against this window is refused (issue #303)"
    ))
}

impl SubjectClocks {
    /// Resolves every clock `plan` reads for `subject`, and checks every unguarded read.
    pub fn resolve(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Result<Self> {
        let start = subject.state_start();
        let end = subject
            .events
            .iter()
            .map(|record| record.time)
            .fold(start, f64::max);
        let mut clocks = Vec::new();
        for compiled in &plan.clocks {
            let source = source(plan, subject, &compiled.leaf, compiled)?;
            if !compiled.leaf.records_only() {
                // Refuses a clock whose stops would be too many, before any solve.
                source.cuts(start, end)?;
            }
            clocks.push(ResolvedClock {
                compiled: compiled.clone(),
                source,
            });
        }
        let resolved = Self { clocks, start, end };
        resolved.check_definedness(plan, subject)?;
        Ok(resolved)
    }

    /// The clocks an initial value reads (issue #303): resolved only when the model declares an
    /// initial state and reads a clock, empty otherwise.
    pub(crate) fn for_initial_state(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
    ) -> Result<Self> {
        if plan.clocks.is_empty() || !crate::initial_state::needs_baseline(plan, subject) {
            Ok(Self::default())
        } else {
            Self::resolve(plan, subject)
        }
    }

    /// True when the plan reads no clock other than the literal `time`.
    pub fn is_empty(&self) -> bool {
        self.clocks.is_empty()
    }

    /// The subject's spans between consecutive instants where some clock changes inside
    /// `(start, end)`, each with its clocks' slots: what the dynamics read between two stops.
    pub fn pieces(&self) -> Vec<ClockPiece> {
        self.pieces_of(|clock| !clock.compiled.leaf.records_only())
    }

    /// The pieces of the clocks the dynamics read, and only their slots: a clock read only at
    /// records (an output, a likelihood, a dose value) never stops the solve.
    fn dynamics_pieces(&self) -> Vec<ClockPiece> {
        self.pieces_of(|clock| {
            !clock.compiled.leaf.records_only()
                && clock.compiled.contexts.contains(&ClockContext::Dynamics)
        })
    }

    fn pieces_of(&self, keep: impl Fn(&ResolvedClock) -> bool) -> Vec<ClockPiece> {
        if !self.clocks.iter().any(&keep) {
            return Vec::new();
        }
        let mut cuts: Vec<f64> = self
            .clocks
            .iter()
            .filter(|clock| keep(clock))
            .flat_map(|clock| {
                // Resolution checked every clock's cuts already.
                clock.source.cuts(self.start, self.end).unwrap_or_default()
            })
            .collect();
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        let mut bounds = vec![self.start];
        bounds.extend(cuts);
        bounds.push(self.end.max(self.start));
        bounds
            .windows(2)
            .map(|pair| {
                let (from, to) = (pair[0], pair[1]);
                ClockPiece {
                    start: from,
                    end: to,
                    slots: self.slots_of(At::Piece(0.5 * (from + to)), from, &keep),
                }
            })
            .collect()
    }

    /// The dynamics' clock slots as breakpoints: the first piece's at the state start, every
    /// later piece's at its own start. The solve stops at each and enters its values.
    pub fn dynamics_breakpoints(&self) -> Vec<SeriesCovariateBreakpoint> {
        let mut out = Vec::new();
        for piece in self.dynamics_pieces() {
            for (id, value) in piece.slots {
                out.push(SeriesCovariateBreakpoint {
                    time: piece.start,
                    order: None,
                    source_row: 0,
                    id,
                    value,
                    stop_only: false,
                });
            }
        }
        out
    }

    /// The clock slots at `record`, the `index`-th record of `subject`.
    pub fn at_record(&self, subject: &SubjectEvents, index: usize) -> BTreeMap<SemanticId, f64> {
        self.slots(
            At::Record(subject, index),
            subject.events[index].time,
            false,
        )
    }

    /// The clock slots of the record of `subject` at `time` with `source_row`, or of an instant
    /// with no record (the state start, a reset) when none matches.
    pub fn at(
        &self,
        subject: &SubjectEvents,
        time: f64,
        source_row: Option<usize>,
    ) -> BTreeMap<SemanticId, f64> {
        if self.clocks.is_empty() {
            return BTreeMap::new();
        }
        if let Some(index) = source_row.and_then(|row| {
            subject
                .events
                .iter()
                .position(|record| record.source_row == row && record.time == time)
        }) {
            if let EventKind::AnalysisProbe { side } = &subject.events[index].event {
                return self.at_probe(time, *side);
            }
            return self.at_record(subject, index);
        }
        self.at_instant(time)
    }

    /// The clock slots a trajectory read sees at `time` (issue #64's analysis probe): a limit of
    /// the trajectory, not a record, so the probe's own side decides, never the clock's. `After`
    /// is the piece starting at `time` (every anchor at `time` has passed, a wrap has happened);
    /// `Before` is the piece ending at `time`, read at its interior.
    pub(crate) fn at_probe(&self, time: f64, side: AnalysisProbeSide) -> BTreeMap<SemanticId, f64> {
        let inside = match side {
            AnalysisProbeSide::After => time,
            AnalysisProbeSide::Before => {
                let left = self
                    .clocks
                    .iter()
                    .filter(|clock| !clock.compiled.leaf.records_only())
                    .flat_map(|clock| clock.source.cuts(self.start, self.end).unwrap_or_default())
                    .filter(|&cut| cut < time)
                    .fold(self.start, f64::max);
                if left < time {
                    0.5 * (left + time)
                } else {
                    time
                }
            }
        };
        self.slots(At::Piece(inside), time, false)
    }

    /// The clock slots at `time` outside any record: an initial value at the state start or a
    /// reset. A clock defined only at a record has no value here.
    pub fn at_instant(&self, time: f64) -> BTreeMap<SemanticId, f64> {
        self.slots(At::Instant(time), time, false)
    }

    /// [`Self::at_instant`] as an instant for an initial value.
    pub fn instant(&self, time: f64) -> ClockInstant {
        ClockInstant {
            time,
            slots: self.at_instant(time),
            assignment: None,
            steady_state: None,
            equilibrate: None,
        }
    }

    /// Every clock's slots at `at`; an undefined clock's offset slot holds `fallback` (never
    /// read: a guarded branch is not taken there, and an unguarded read is refused before
    /// execution). `dynamics` leaves out the clocks defined only at a record.
    fn slots(&self, at: At<'_>, fallback: f64, dynamics: bool) -> BTreeMap<SemanticId, f64> {
        self.slots_of(at, fallback, |clock| {
            !(dynamics && clock.compiled.leaf.records_only())
        })
    }

    fn slots_of(
        &self,
        at: At<'_>,
        fallback: f64,
        keep: impl Fn(&ResolvedClock) -> bool,
    ) -> BTreeMap<SemanticId, f64> {
        let mut slots = BTreeMap::new();
        for clock in &self.clocks {
            if !keep(clock) {
                continue;
            }
            let (offset, defined) = clock
                .source
                .offset(at)
                .map_or((fallback, 0.0), |offset| (offset, 1.0));
            slots.insert(clock.compiled.offset_id.clone(), offset);
            // A phase shares its clock's definedness slot, with the same value.
            slots.insert(clock.compiled.defined_id.clone(), defined);
        }
        slots
    }

    fn check_definedness(&self, plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Result<()> {
        for clock in &self.clocks {
            for context in &clock.compiled.unguarded {
                let defined_id = &clock.compiled.defined_id;
                let missing = match context {
                    ClockContext::Dynamics => {
                        if !matches!(plan.kernel, mantra_model::CompiledComponent::GenericOde(_)) {
                            None
                        } else {
                            self.pieces()
                                .into_iter()
                                .filter(|piece| piece.end > piece.start)
                                .find(|piece| piece.slots.get(defined_id) == Some(&0.0))
                                .map(|piece| piece.start)
                        }
                    }
                    ClockContext::Record | ClockContext::Dose => subject
                        .events
                        .iter()
                        .enumerate()
                        .filter(|(_, record)| match context {
                            ClockContext::Record => record.event.is_observation(),
                            _ => matches!(record.event, EventKind::Dose { .. }),
                        })
                        .find(|(index, _)| {
                            self.at_record(subject, *index).get(defined_id) == Some(&0.0)
                        })
                        .map(|(_, record)| record.time),
                    ClockContext::InitialState => std::iter::once(self.start)
                        .chain(
                            subject
                                .events
                                .iter()
                                .filter(|record| matches!(record.event, EventKind::Reset { .. }))
                                .map(|record| record.time),
                        )
                        .find(|&time| self.at_instant(time).get(defined_id) == Some(&0.0)),
                };
                if let Some(time) = missing {
                    let remedy = match clock.compiled.leaf {
                        ClockLeaf::Nominal { .. } => "or declare the record's nominal_time",
                        ClockLeaf::Calendar { .. } => "or declare the subject's calendar_origin",
                        _ => "or supply the anchor",
                    };
                    return Err(MantraError::Validation(format!(
                        "subject {} reads `{}` without a value at event time {time} ({}); read \
it inside a `select` on its `has_time_anchor`, {remedy} (issue #303)",
                        subject.subject.0,
                        clock.compiled.describe(),
                        context_name(*context),
                    )));
                }
            }
        }
        Ok(())
    }
}

fn context_name(context: ClockContext) -> &'static str {
    match context {
        ClockContext::Dynamics => "inside generic_ode dynamics",
        ClockContext::Record => "at an observation record",
        ClockContext::Dose => "in a dose value",
        ClockContext::InitialState => "in an initial value",
    }
}

/// True when an anchor at `anchor` is behind an evaluation at `time` on `side`.
fn passed(anchor: f64, time: f64, side: AnchorSide) -> bool {
    anchor < time || (anchor == time && side == AnchorSide::After)
}

/// The selected anchor's instant, or `None` where the clock has none.
fn select(
    anchors: &[f64],
    direction: ClockDirection,
    selection: AnchorSelect,
    passed: impl Fn(f64) -> bool,
) -> Option<f64> {
    let fixed = |index: usize| anchors.get(index).copied();
    match direction {
        ClockDirection::Since => match selection {
            AnchorSelect::Named(AnchorSelectName::Last) => {
                anchors.iter().rev().copied().find(|&a| passed(a))
            }
            AnchorSelect::Named(AnchorSelectName::First) => fixed(0).filter(|&a| passed(a)),
            AnchorSelect::Index { index } => fixed(index as usize - 1).filter(|&a| passed(a)),
            AnchorSelect::Named(AnchorSelectName::Next) => None,
        },
        ClockDirection::Until => match selection {
            AnchorSelect::Named(AnchorSelectName::Next) => {
                anchors.iter().copied().find(|&a| !passed(a))
            }
            AnchorSelect::Named(AnchorSelectName::First) => fixed(0).filter(|&a| !passed(a)),
            AnchorSelect::Index { index } => fixed(index as usize - 1).filter(|&a| !passed(a)),
            AnchorSelect::Named(AnchorSelectName::Last) => None,
        },
    }
}

/// A record a `previous_record` anchor counts: an action or an observation, not a declared value
/// or the state start.
fn is_counted_record(record: &EventRecord) -> bool {
    !matches!(
        record.event,
        EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::StateStart { .. }
    )
}

/// The time of the last record before `index` in canonical order that `matches`.
fn previous(
    subject: &SubjectEvents,
    index: usize,
    matches: impl Fn(&EventRecord) -> bool,
) -> Option<f64> {
    subject.events[..index]
        .iter()
        .rev()
        .find(|record| matches(record))
        .map(|record| record.time)
}

/// Where `leaf`'s offset comes from for `subject`.
fn source(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    leaf: &ClockLeaf,
    compiled: &CompiledClock,
) -> Result<Source> {
    Ok(match leaf {
        ClockLeaf::Time { .. } => Source::Literal,
        ClockLeaf::Anchored { direction, clock } => match &clock.anchor {
            TimeAnchor::PreviousRecord => Source::PreviousRecord,
            TimeAnchor::PreviousObservation { endpoint } => Source::PreviousObservation {
                endpoint: endpoint.clone(),
            },
            TimeAnchor::AtRisk { endpoint, window } => Source::Windows(
                crate::time_to_event::risk_windows(plan, subject, endpoint, *window)?,
            ),
            anchor => Source::Anchors {
                direction: *direction,
                select: clock.select,
                side: clock.side,
                instants: anchor_instants(
                    plan,
                    subject,
                    anchor,
                    clock.select,
                    &AnchorReader::of(compiled),
                )?,
            },
        },
        ClockLeaf::Nominal { .. } => Source::Nominal,
        ClockLeaf::Calendar { projection, unit } => {
            let calendar = match subject.calendar_origin() {
                None => None,
                Some((origin_time, instant, zone)) => {
                    let seconds_per_unit = unit
                        .signature()
                        .map_err(|error| {
                            MantraError::Validation(format!("`calendar` unit: {error}"))
                        })?
                        .scale();
                    Some(Calendar {
                        origin_time,
                        origin: mantra_data::calendar::parse_instant(instant)?,
                        zone: mantra_data::calendar::time_zone(zone)?,
                        seconds_per_unit,
                    })
                }
            };
            Source::Calendar {
                calendar,
                projection: match projection {
                    CalendarProjection::TimeOfDay => Projection::TimeOfDay,
                    CalendarProjection::DayOfWeek => Projection::DayOfWeek,
                    CalendarProjection::DayOfYear => Projection::DayOfYear,
                    CalendarProjection::DateOrdinal => Projection::DateOrdinal,
                },
            }
        }
        ClockLeaf::RegimenCycle { series, .. } => {
            let mut cycles = Vec::new();
            for record in &subject.events {
                let EventKind::SeriesEvent {
                    series: id, value, ..
                } = &record.event
                else {
                    continue;
                };
                if id != series {
                    continue;
                }
                match value {
                    Some(SeriesValue::Number(period)) if period.is_finite() && *period > 0.0 => {
                        cycles.push((record.time, *period))
                    }
                    _ => {
                        return Err(MantraError::Validation(format!(
                            "subject {} reads `regimen_cycle_time` of series {series}, whose \
occurrence at source row {} carries no positive numeric period; a regimen's occurrence states its \
cycle period as its value, in the events' time unit (issue #303)",
                            subject.subject.0, record.source_row
                        )))
                    }
                }
            }
            cycles.sort_by(|x, y| x.0.total_cmp(&y.0));
            Source::Regimen(cycles)
        }
        ClockLeaf::Phase {
            inner,
            period,
            origin,
            ..
        } => {
            let (a, b, _) = inner.formula();
            Source::Phase {
                inner: Box::new(source(plan, subject, inner, compiled)?),
                a,
                b,
                period: *period,
                origin: *origin,
            }
        }
    })
}

/// What reads an anchor, as its refusals name it: a clock (issue #303) or a processed value's
/// window (issue #317).
pub(crate) struct AnchorReader {
    /// The reader's operation (`time_since`).
    pub op: String,
    /// The reader in full, for messages.
    pub describe: String,
}

impl AnchorReader {
    /// A reader that is a model event rule (issue #194).
    pub(crate) fn for_model_events(describe: &str) -> Self {
        Self {
            op: "model_events".into(),
            describe: describe.into(),
        }
    }

    fn of(compiled: &CompiledClock) -> Self {
        Self {
            op: compiled.leaf.op().to_string(),
            describe: compiled.describe(),
        }
    }
}

/// The instants of every record of `subject` that `anchor` matches.
pub(crate) fn anchor_instants(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    anchor: &TimeAnchor,
    selection: AnchorSelect,
    compiled: &AnchorReader,
) -> Result<Vec<f64>> {
    Ok(anchor_matches(plan, subject, anchor, selection, compiled)?
        .into_iter()
        .map(|(instant, _)| instant)
        .collect())
}

/// The instants of every record of `subject` that `anchor` matches, each with the source row of
/// the record that makes it (`None` for the state start, which no record carries), in the order
/// `selection` counts them (issue #194 reads the row as a generated event's provenance).
pub(crate) fn anchor_matches(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    anchor: &TimeAnchor,
    selection: AnchorSelect,
    compiled: &AnchorReader,
) -> Result<Vec<(f64, Option<usize>)>> {
    let mut instants: Vec<(f64, Option<usize>)> = Vec::new();
    match anchor {
        TimeAnchor::StateStart => instants.push((subject.state_start(), None)),
        TimeAnchor::Marker { series } => {
            for record in &subject.events {
                if let EventKind::SeriesEvent { series: id, .. } = &record.event {
                    if id == series {
                        instants.push((record.time, Some(record.source_row)));
                    }
                }
            }
        }
        TimeAnchor::OccasionStart => {
            let block = plan.occasion_block.as_ref().ok_or_else(|| {
                no_rule(
                    compiled,
                    "an occasion",
                    "occasion-level random-effect block",
                )
            })?;
            let schedule = crate::occasions::build_subject_schedule(
                block.observed_rule("an occasion-start clock anchor")?,
                subject,
            )?;
            instants.extend(
                schedule
                    .occasions
                    .iter()
                    .filter(|occasion| occasion.trigger_source_row.is_some())
                    .map(|occasion| (occasion.start_time, occasion.trigger_source_row)),
            );
        }
        TimeAnchor::PeriodStart => {
            if plan.period_block.is_none() {
                return Err(no_rule(
                    compiled,
                    "a period",
                    "period-level random-effect block",
                ));
            }
            let (_, periods) =
                crate::occasions::build_subject_schedules_with_period(plan, subject)?;
            for schedule in periods.iter().flat_map(|periods| &periods.by_occasion) {
                instants.extend(
                    schedule
                        .occasions
                        .iter()
                        .filter(|period| period.trigger_source_row.is_some())
                        .map(|period| (period.start_time, period.trigger_source_row)),
                );
            }
        }
        TimeAnchor::Reset { compartments } => {
            let names = plan.kernel.compartment_names();
            if let ResetCompartments::Named(named) = compartments {
                if let Some(unknown) = named.iter().find(|id| !names.contains(&id.0)) {
                    return Err(MantraError::Validation(format!(
                        "`{}` anchors on a reset of compartment {}, which the model does not \
declare (issue #303)",
                        compiled.op, unknown.0
                    )));
                }
            }
            for record in &subject.events {
                let EventKind::Reset {
                    compartments: reset,
                    assignment,
                    ..
                } = &record.event
                else {
                    continue;
                };
                // A reset to a declared state assignment (issue #329) resets the states the
                // assignment names, so it is a full reset only where it names every state.
                let assigned: Vec<String>;
                let reset = match assignment {
                    Some(id) => {
                        assigned = plan
                            .assignment(id)?
                            .values
                            .iter()
                            .map(|value| value.compartment.clone())
                            .collect();
                        &assigned
                    }
                    None => reset,
                };
                let full = (reset.is_empty() && assignment.is_none())
                    || names.iter().all(|name| reset.iter().any(|r| r == name));
                let matches = match compartments {
                    ResetCompartments::Every(_) => full,
                    ResetCompartments::Named(named) => {
                        full || named.iter().all(|id| reset.contains(&id.0))
                    }
                };
                if matches {
                    instants.push((record.time, Some(record.source_row)));
                }
            }
        }
        TimeAnchor::Dose {
            administration,
            basis,
            ..
        } => {
            for record in &subject.events {
                let EventKind::Dose {
                    administration: route,
                    lag,
                    tags,
                    ..
                } = &record.event
                else {
                    continue;
                };
                if !route_matches(*administration, *route) || !tag_matches(anchor, tags) {
                    continue;
                }
                instants.push((
                    match basis {
                        DoseAnchorBasis::Record => record.time,
                        DoseAnchorBasis::Administration => {
                            record.time + data_lag(plan, record, *lag, compiled)?
                        }
                    },
                    Some(record.source_row),
                ));
            }
        }
        TimeAnchor::InfusionStart { administration, .. }
        | TimeAnchor::InfusionEnd { administration, .. } => {
            let end = matches!(anchor, TimeAnchor::InfusionEnd { .. });
            for record in &subject.events {
                let EventKind::Dose {
                    administration: route,
                    amount,
                    rate,
                    duration,
                    lag,
                    tags,
                    ..
                } = &record.event
                else {
                    continue;
                };
                if !route_matches(*administration, *route) || !tag_matches(anchor, tags) {
                    continue;
                }
                let span = match (duration, rate, amount) {
                    (Some(duration), _, _) => Some(*duration),
                    (None, Some(rate), Some(amount)) if *rate > 0.0 => Some(amount / rate),
                    (None, Some(_), None) => {
                        return Err(model_sourced(compiled, "amount", "an infusion's duration"))
                    }
                    _ if model_sources_dose_field(plan, "duration")
                        || model_sources_dose_field(plan, "rate") =>
                    {
                        return Err(model_sourced(
                            compiled,
                            "duration or rate",
                            "whether a dose is an infusion",
                        ))
                    }
                    _ => None,
                };
                let Some(span) = span else {
                    continue;
                };
                let begin = record.time + data_lag(plan, record, *lag, compiled)?;
                instants.push((
                    if end { begin + span } else { begin },
                    Some(record.source_row),
                ));
            }
        }
        TimeAnchor::Event { endpoint } => instants.extend(crate::time_to_event::event_instants(
            plan, subject, endpoint, selection,
        )?),
        TimeAnchor::PreviousRecord
        | TimeAnchor::PreviousObservation { .. }
        | TimeAnchor::AtRisk { .. } => {}
    }
    // A selection by position counts anchors in canonical order; an infusion's end can fall
    // after a later record, so the instants are sorted only for the time-ordered selections.
    let positional = matches!(
        selection,
        AnchorSelect::Index { .. } | AnchorSelect::Named(AnchorSelectName::First)
    );
    if !positional {
        instants.sort_by(|a, b| f64::total_cmp(&a.0, &b.0));
    }
    Ok(instants)
}

/// The dose records a `dose` anchor matches, in canonical order (issue #317: a processed window
/// cut at the administration of a dose whose lag the model supplies resolves its edge from each).
pub(crate) fn dose_anchor_records<'a>(
    subject: &'a SubjectEvents,
    anchor: &TimeAnchor,
) -> Vec<&'a EventRecord> {
    let TimeAnchor::Dose { administration, .. } = anchor else {
        return Vec::new();
    };
    subject
        .events
        .iter()
        .filter(|record| match &record.event {
            EventKind::Dose {
                administration: route,
                tags,
                ..
            } => route_matches(*administration, *route) && tag_matches(anchor, tags),
            _ => false,
        })
        .collect()
}

fn no_rule(compiled: &AnchorReader, what: &str, block: &str) -> MantraError {
    MantraError::Validation(format!(
        "`{}` anchors on the start of {what}, but the model declares no {block}, whose rule is what \
defines it (issue #303)",
        compiled.describe
    ))
}

fn route_matches(
    filter: Option<AnchorAdministration>,
    route: mantra_data::DoseAdministration,
) -> bool {
    match filter {
        None => true,
        Some(AnchorAdministration::Iv) => route == mantra_data::DoseAdministration::Iv,
        Some(AnchorAdministration::Extravascular) => {
            route == mantra_data::DoseAdministration::Extravascular
        }
    }
}

/// Whether a dose's declared tags pass the anchor's tag filter: the named tag at the named level
/// (a dose without the tag, or with it in a declared missing state, does not).
fn tag_matches(anchor: &TimeAnchor, tags: &BTreeMap<String, DoseTagValue>) -> bool {
    match anchor.tag_filter() {
        None => true,
        Some((tag, level)) => {
            matches!(tags.get(tag), Some(DoseTagValue::Level(value)) if value == level)
        }
    }
}

/// A dose's lag from its own data; refused where the model may supply it instead.
fn data_lag(
    plan: &ExecutableModelPlan,
    record: &EventRecord,
    lag: Option<f64>,
    compiled: &AnchorReader,
) -> Result<f64> {
    match lag {
        Some(lag) => Ok(lag),
        None if model_sources_dose_field(plan, "lag") => Err(model_sourced(
            compiled,
            "lag",
            &format!(
                "the administration instant of the dose at source row {}",
                record.source_row
            ),
        )),
        None => Ok(0.0),
    }
}

fn model_sourced(compiled: &AnchorReader, field: &str, what: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "`{}` needs {what}, which the model's dose `{field}` may supply: an anchor that moves with \
the parameters is not supported (an estimated anchor is outside issue #303); read the dose's \
record-basis clock and compare it with the model's own `{field}` instead, a switch whose instant \
moves with the parameters",
        compiled.describe
    ))
}

/// Whether any `dose_values` block of the model declares `field`.
fn model_sources_dose_field(plan: &ExecutableModelPlan, field: &str) -> bool {
    mantra_model::clocks::model_sources_dose_field(&plan.model, field)
}
