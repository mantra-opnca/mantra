//! The per-subject clock resolver (issue #303, Stage 3).
//!
//! Built once per subject from its canonical source records (never from a kernel's lowered stream,
//! a solver segment or an adjoint chunk), it gives each anchored clock the plan reads
//! (`ExecutableModelPlan::anchored_clocks`) its selected anchor's event time and its definedness:
//!
//! - inside `generic_ode` dynamics, piece by piece between consecutive anchor instants, as
//!   breakpoints the solve stops at and enters into `fixed` (a clock is then `time - anchor`
//!   between stops, as smooth as the event time);
//! - at a record (an output, a likelihood, a dose value, an initial value), where an anchor at the
//!   record's own instant counts as passed for `side: after` and as still to come for `side:
//!   before`.
//!
//! A read that compilation found unguarded by the clock's own `has_time_anchor` is checked here,
//! per subject and context, before anything executes: one that would read the clock where it has
//! no anchor is refused by name, never given 0 or NaN.

use std::collections::BTreeMap;

use mantra_data::{EventKind, EventRecord, SubjectEvents};
use mantra_model::clocks::{
    AnchorAdministration, AnchorSelect, AnchorSelectName, AnchorSide, ClockContext, ClockDirection,
    ClockInstant, ClockPiece, CompiledAnchoredClock, DoseAnchorBasis, ResetCompartments,
    TimeAnchor,
};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result, SemanticId};

use crate::covariates::SeriesCovariateBreakpoint;

/// One subject's anchored clocks.
#[derive(Debug, Clone, Default)]
pub struct SubjectClocks {
    clocks: Vec<ResolvedClock>,
    start: f64,
    end: f64,
}

#[derive(Debug, Clone)]
struct ResolvedClock {
    compiled: CompiledAnchoredClock,
    /// The matching anchors' instants in canonical order (empty for a records-only anchor, which
    /// is found relative to the evaluated record).
    anchors: Vec<f64>,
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
        for compiled in &plan.anchored_clocks {
            let anchors = if compiled.clock.anchor.records_only() {
                Vec::new()
            } else {
                anchor_instants(plan, subject, &compiled.clock.anchor, compiled)?
            };
            clocks.push(ResolvedClock {
                compiled: compiled.clone(),
                anchors,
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
        if plan.anchored_clocks.is_empty() || plan.initial_state.is_empty() {
            Ok(Self::default())
        } else {
            Self::resolve(plan, subject)
        }
    }

    /// True when the plan reads no anchored clock.
    pub fn is_empty(&self) -> bool {
        self.clocks.is_empty()
    }

    /// The subject's spans between consecutive anchor instants inside `(start, end)`, each with
    /// its clocks' slots: what the dynamics read between two stops.
    pub fn pieces(&self) -> Vec<ClockPiece> {
        if self.clocks.is_empty() {
            return Vec::new();
        }
        let mut cuts: Vec<f64> = self
            .clocks
            .iter()
            .flat_map(|clock| clock.anchors.iter().copied())
            .filter(|&time| self.start < time && time < self.end)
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
                    // Inside the span every anchor at or before its start has passed.
                    slots: self.slots_where(|anchor| anchor <= from, from),
                }
            })
            .collect()
    }

    /// The dynamics' clock slots as breakpoints: the first piece's at the state start, every
    /// later piece's at its own start. The solve stops at each and enters its values.
    pub fn dynamics_breakpoints(&self) -> Vec<SeriesCovariateBreakpoint> {
        let mut out = Vec::new();
        for piece in self.pieces() {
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
        let record = &subject.events[index];
        let mut slots = BTreeMap::new();
        for clock in &self.clocks {
            let selected = match &clock.compiled.clock.anchor {
                TimeAnchor::PreviousRecord => previous(subject, index, is_counted_record),
                TimeAnchor::PreviousObservation { endpoint } => previous(subject, index, |r| {
                    r.event.is_observation()
                        && endpoint
                            .as_ref()
                            .is_none_or(|id| r.endpoint.as_ref() == Some(id))
                }),
                _ => {
                    let side = clock.compiled.clock.side;
                    let time = record.time;
                    select(
                        &clock.anchors,
                        clock.compiled.direction,
                        clock.compiled.clock.select,
                        |anchor| passed(anchor, time, side),
                    )
                }
            };
            let (anchor, defined) = selected.map_or((record.time, 0.0), |anchor| (anchor, 1.0));
            slots.insert(clock.compiled.anchor_id.clone(), anchor);
            slots.insert(clock.compiled.defined_id.clone(), defined);
        }
        slots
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
            return self.at_record(subject, index);
        }
        self.at_instant(time)
    }

    /// The clock slots at `time` outside any record: an initial value at the state start or a
    /// reset. A previous record has no value here.
    pub fn at_instant(&self, time: f64) -> BTreeMap<SemanticId, f64> {
        let mut slots = BTreeMap::new();
        for clock in &self.clocks {
            let selected = if clock.compiled.clock.anchor.records_only() {
                None
            } else {
                let side = clock.compiled.clock.side;
                select(
                    &clock.anchors,
                    clock.compiled.direction,
                    clock.compiled.clock.select,
                    |anchor| passed(anchor, time, side),
                )
            };
            let (anchor, defined) = selected.map_or((time, 0.0), |anchor| (anchor, 1.0));
            slots.insert(clock.compiled.anchor_id.clone(), anchor);
            slots.insert(clock.compiled.defined_id.clone(), defined);
        }
        slots
    }

    /// [`Self::at_instant`] as an instant for an initial value.
    pub fn instant(&self, time: f64) -> ClockInstant {
        ClockInstant {
            time,
            slots: self.at_instant(time),
        }
    }

    /// Slots where `passed` decides which anchors are behind the evaluation; an undefined
    /// clock's anchor slot holds `fallback` (never read: a guarded branch is not taken there,
    /// and an unguarded read is refused before execution).
    fn slots_where(
        &self,
        passed: impl Fn(f64) -> bool,
        fallback: f64,
    ) -> BTreeMap<SemanticId, f64> {
        let mut slots = BTreeMap::new();
        for clock in &self.clocks {
            if clock.compiled.clock.anchor.records_only() {
                continue;
            }
            let selected = select(
                &clock.anchors,
                clock.compiled.direction,
                clock.compiled.clock.select,
                &passed,
            );
            let (anchor, defined) = selected.map_or((fallback, 0.0), |anchor| (anchor, 1.0));
            slots.insert(clock.compiled.anchor_id.clone(), anchor);
            slots.insert(clock.compiled.defined_id.clone(), defined);
        }
        slots
    }

    fn check_definedness(&self, plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Result<()> {
        for clock in &self.clocks {
            for context in &clock.compiled.unguarded {
                let missing = match context {
                    ClockContext::Dynamics => {
                        if !matches!(plan.kernel, mantra_model::CompiledComponent::GenericOde(_)) {
                            None
                        } else {
                            self.pieces()
                                .into_iter()
                                .filter(|piece| piece.end > piece.start)
                                .find(|piece| {
                                    piece.slots.get(&clock.compiled.defined_id) == Some(&0.0)
                                })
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
                            self.at_record(subject, *index)
                                .get(&clock.compiled.defined_id)
                                == Some(&0.0)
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
                        .find(|&time| {
                            self.at_instant(time).get(&clock.compiled.defined_id) == Some(&0.0)
                        }),
                };
                if let Some(time) = missing {
                    return Err(MantraError::Validation(format!(
                        "subject {} reads `{}` {} without a selected anchor at event time {time} \
({}); read it inside a `select` on its `has_time_anchor`, or supply the anchor (issue #303)",
                        subject.subject.0,
                        clock.compiled.direction.op(),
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
        EventKind::SeriesEvent { .. } | EventKind::CovariateValue { .. } | EventKind::StateStart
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

/// The instants of every record of `subject` that `anchor` matches, in canonical order.
fn anchor_instants(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    anchor: &TimeAnchor,
    compiled: &CompiledAnchoredClock,
) -> Result<Vec<f64>> {
    let mut instants = Vec::new();
    match anchor {
        TimeAnchor::StateStart => instants.push(subject.state_start()),
        TimeAnchor::Marker { series } => {
            for record in &subject.events {
                if let EventKind::SeriesEvent { series: id, .. } = &record.event {
                    if id == series {
                        instants.push(record.time);
                    }
                }
            }
        }
        TimeAnchor::Reset { compartments } => {
            let names = plan.kernel.compartment_names();
            if let ResetCompartments::Named(named) = compartments {
                if let Some(unknown) = named.iter().find(|id| !names.contains(&id.0)) {
                    return Err(MantraError::Validation(format!(
                        "`{}` anchors on a reset of compartment {}, which the model does not \
declare (issue #303)",
                        compiled.direction.op(),
                        unknown.0
                    )));
                }
            }
            for record in &subject.events {
                let EventKind::Reset {
                    compartments: reset,
                } = &record.event
                else {
                    continue;
                };
                let full =
                    reset.is_empty() || names.iter().all(|name| reset.iter().any(|r| r == name));
                let matches = match compartments {
                    ResetCompartments::Every(_) => full,
                    ResetCompartments::Named(named) => {
                        full || named.iter().all(|id| reset.contains(&id.0))
                    }
                };
                if matches {
                    instants.push(record.time);
                }
            }
        }
        TimeAnchor::Dose {
            administration,
            basis,
        } => {
            for record in &subject.events {
                let EventKind::Dose {
                    administration: route,
                    lag,
                    ..
                } = &record.event
                else {
                    continue;
                };
                if !route_matches(*administration, *route) {
                    continue;
                }
                instants.push(match basis {
                    DoseAnchorBasis::Record => record.time,
                    DoseAnchorBasis::Administration => {
                        record.time + data_lag(plan, record, *lag, compiled)?
                    }
                });
            }
        }
        TimeAnchor::InfusionStart { administration }
        | TimeAnchor::InfusionEnd { administration } => {
            let end = matches!(anchor, TimeAnchor::InfusionEnd { .. });
            for record in &subject.events {
                let EventKind::Dose {
                    administration: route,
                    amount,
                    rate,
                    duration,
                    lag,
                    ..
                } = &record.event
                else {
                    continue;
                };
                if !route_matches(*administration, *route) {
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
                instants.push(if end { begin + span } else { begin });
            }
        }
        TimeAnchor::PreviousRecord | TimeAnchor::PreviousObservation { .. } => {}
    }
    // A selection by position counts anchors in canonical order; an infusion's end can fall
    // after a later record, so the instants are sorted only for the time-ordered selections.
    let positional = matches!(
        compiled.clock.select,
        AnchorSelect::Index { .. } | AnchorSelect::Named(AnchorSelectName::First)
    );
    if !positional {
        instants.sort_by(f64::total_cmp);
    }
    Ok(instants)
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

/// A dose's lag from its own data; refused where the model may supply it instead.
fn data_lag(
    plan: &ExecutableModelPlan,
    record: &EventRecord,
    lag: Option<f64>,
    compiled: &CompiledAnchoredClock,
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

fn model_sourced(compiled: &CompiledAnchoredClock, field: &str, what: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "`{}` needs {what}, which the model's dose `{field}` may supply: an anchor that moves with \
the parameters is not yet supported (issue #303)",
        compiled.describe()
    ))
}

/// Whether any `dose_values` block of the model declares `field`.
fn model_sources_dose_field(plan: &ExecutableModelPlan, field: &str) -> bool {
    mantra_model::clocks::model_sources_dose_field(&plan.model, field)
}
