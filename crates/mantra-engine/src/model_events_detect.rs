//! Locating the crossings of a model event rule's threshold inside the solve (issues #194, #326).
//!
//! A threshold trigger fires when a function of the compartment amounts crosses a number, in a
//! direction. The instant is a root of that function along the subject's flow. It is found from the
//! integrator's own steps: the subject's value-only solve is run with a [`DenseStep`] watcher that
//! is shown every accepted step together with the stepper's dense output inside it. On each step
//! the watcher samples the signed function at both ends and at [`INTERIOR_SAMPLES`] interior
//! points, refines every turning point that faces a level (an interior extremum of the function on
//! the dense output, found by golden section), and refines every sign change by an Illinois
//! iteration on the dense output. So a pair of crossings inside one step, which no pair of
//! samples sees, is found as the two roots on either side of the turning point between them, and a
//! function that touches the threshold without crossing it is refused by name. The limit is the
//! integrator's own: what its dense output resolves at the decision tolerance is seen.
//!
//! What a firing causes (the rule's events, and every rule they trigger) changes the trajectory
//! after it, so crossings are found in time order: each round is one solve that carries every
//! firing found so far as a runtime marker record (a stop of the solve), and the first new firing
//! on it ends the round. The threshold rules are rewritten, in the plan the rounds run, to rules
//! triggered by their markers, so the nested solves are ordinary solves of a plan with no threshold
//! left in it and nothing here recurses. A subject with `c` crossings costs `c + 1` solves.

use std::collections::BTreeMap;

use mantra_data::{execution_order, EventKind, EventRecord, SubjectEvents};
use mantra_model::clocks::TimeAnchor;
use mantra_model::model_events::{
    CompiledTrigger, CrossingDirection, DecisionLog, EventValueSource, GuardDecision, RecordSelect,
    RecordSelectName, RuleLifecycle,
};

use crate::model_events::{ChainRoot, GeneratedEffect, PendingGuard, PendingKind};
use mantra_model::{
    DualNumber, ExecutableModelPlan, ForwardValue, GenericOdeSolverPolicy, SemanticId,
};
use mantra_types::{MantraError, Result};

/// The most firings one threshold rule may have in a subject.
const MAX_FIRINGS: usize = 1_000;
/// Interior points of each accepted step the signed function is sampled at.
pub(crate) const INTERIOR_SAMPLES: usize = 8;
/// A turning point within this fraction of the function's scale of a level is a touch, refused by
/// name: whether it crosses the level there is not decided by the solve, whose tightened tolerances
/// (`rtol` 1e-10) leave a global error of about 1e-9 of the state's scale (issue #326, measured on
/// the two-compartment course of `tests/model_events_execution.rs`).
pub(crate) const TOUCH: f64 = 1e-8;
/// A crossing whose rate times the subject's span is within this fraction of the threshold's scale
/// is tangential, refused by name.
pub(crate) const TANGENTIAL: f64 = 1e-6;

/// The marker series a threshold rule's firings are recorded under in a nested solve.
pub(crate) const MARKER_PREFIX: &str = "__threshold::";

pub(crate) fn marker_series(position: usize) -> String {
    format!("{MARKER_PREFIX}{position}")
}

/// What a value-only solve shows a watcher: where each solve segment begins (after any jump of the
/// state there) and every accepted step, with the stepper's dense output inside it.
pub(crate) trait DenseStep {
    /// A segment begins at `time` from `state`.
    fn begin(&mut self, time: f64, state: &[f64]);
    /// An accepted step over `[start, end]` (absolute times); `at(t)` is the state on the
    /// stepper's dense output for `t` in that interval.
    fn step(
        &mut self,
        start: f64,
        end: f64,
        at: &mut dyn FnMut(f64) -> Result<Vec<f64>>,
    ) -> Result<()>;
}

/// `watch` again, for one more call: an optional watcher passed down a solve.
pub(crate) fn again<'s>(
    watch: &'s mut Option<&mut dyn DenseStep>,
) -> Option<&'s mut dyn DenseStep> {
    match watch {
        Some(watch) => Some(&mut **watch),
        None => None,
    }
}

/// The decision pass of one subject (issues #194, #326): the located firings of every threshold
/// rule of `plan`, by rule position (empty for a rule that is not triggered by a threshold), every
/// guarded firing's decision, and the number of solves it took.
///
/// Decisions are made in time order. Each round is one value-only solve of the plan as decided so
/// far (threshold rules triggered by markers at their known crossings, guarded firings by what is
/// decided, an undecided one emitting nothing): its first new crossing is located, or, where the
/// earliest undecided guard comes first, every guard at that instant is decided from the state the
/// round captured there, in the total order, each with the registers in force where it is read.
#[cfg(test)]
pub(crate) fn decide_subject(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    solver: GenericOdeSolverPolicy,
) -> Result<(Vec<Vec<f64>>, DecisionLog, usize)> {
    decide_subject_in(plan, subject, fixed, &|_| random.clone(), None, solver)
}

/// What an occasion-level subject's decision rounds solve on (issue #326): the occasion-aware
/// value loop at the subject's latent values `[eta; kappa; period]` and its group vector.
pub(crate) struct OccasionSolve {
    pub latent: Vec<f64>,
    pub group: Vec<f64>,
}

/// [`decide_subject`] where the random effects depend on where they are read (issue #326):
/// `random_at` as `resolve_schedule_in` takes it, and, for an occasion-level subject, the
/// occasion-aware loop its rounds solve on. A threshold is read in the phase in force along each
/// step, and a guard under the map of the record or instant it is decided at.
pub(crate) fn decide_subject_in(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random_at: &dyn Fn(ChainRoot) -> BTreeMap<SemanticId, ForwardValue>,
    occasion: Option<&OccasionSolve>,
    solver: GenericOdeSolverPolicy,
) -> Result<(Vec<Vec<f64>>, DecisionLog, usize)> {
    let random = random_at(ChainRoot::Start);
    let phases = match occasion {
        Some(_) => Phases::of_records(subject, random_at),
        None => Phases::constant(&random),
    };
    let map_for = |pending: &PendingGuard| match pending.kind {
        PendingKind::Start => random_at(ChainRoot::Start),
        PendingKind::Record(row) => random_at(ChainRoot::Row(row)),
        PendingKind::Crossing | PendingKind::Generated => random_at(ChainRoot::Time(pending.time)),
    };
    // The located instants are stops of the solve that carries them: they are found to a tolerance
    // well inside the caller's (a crossing found to the solver's own tolerance would put the
    // events that follow it that far from where the state is at the threshold).
    let solver = {
        let mut tight = solver;
        tight.tolerances.rtol = tight.tolerances.rtol.min(1e-10);
        tight.tolerances.atol = tight.tolerances.atol.min(1e-13);
        tight
    };
    let rules = &plan.model_events.rules;
    let mut found: Vec<Vec<f64>> = vec![Vec::new(); rules.len()];
    let mut log = DecisionLog {
        guards: BTreeMap::new(),
        partial: true,
        transversality: vec![Vec::new(); rules.len()],
    };
    let thresholds: Vec<usize> = rules
        .iter()
        .enumerate()
        .filter(|(_, rule)| matches!(rule.trigger, CompiledTrigger::Threshold { .. }))
        .map(|(index, _)| index)
        .collect();
    let start = subject.state_start();
    let last = subject
        .events
        .iter()
        .filter(|record| !matches!(record.event, EventKind::AnalysisProbe { .. }))
        .map(|record| record.time)
        .fold(f64::NEG_INFINITY, f64::max);
    if last.partial_cmp(&start) != Some(std::cmp::Ordering::Greater) {
        log.partial = false;
        return Ok((found, log, 0));
    }
    // The plan the nested solves run: every threshold rule triggered by its own marker, and the
    // guards as decided so far.
    let mut nested = plan.clone();
    for &position in &thresholds {
        nested.model_events.rules[position].trigger = CompiledTrigger::Record {
            anchor: TimeAnchor::Marker {
                series: marker_series(position),
            },
            select: RecordSelect::Named(RecordSelectName::Each),
        };
    }
    let readers: Vec<Reader<'_>> = thresholds
        .iter()
        .map(|&position| Reader::new(plan, position, fixed, &phases))
        .collect::<Result<_>>()?;
    let span = last - start;
    // The rounds read the trajectory, which no observation changes: they solve without the
    // observations but the last record (issue #326), unless a clock or a processed value reads
    // them, or the records cut the subject into occasions.
    let lean = if occasion.is_some() {
        subject.clone()
    } else {
        lean_subject(plan, subject)
    };
    let mut rounds = 0usize;
    let mut total = 0usize;
    loop {
        nested.model_events.decisions = Some(log.clone());
        let solved = nested_subject(&lean, &found);
        let schedule =
            crate::model_events::resolve_schedule_in(&nested, &solved, fixed, random_at, solver)?;
        let next = schedule.pending.first().cloned();
        if readers.is_empty() && next.is_none() {
            break;
        }
        rounds += 1;
        let horizon = next.as_ref().map_or(f64::INFINITY, |guard| guard.time);
        let mut watch = RoundWatch {
            crossings: CrossingWatch::new(&readers),
            capture: next.as_ref().map(|guard| Capture::new(guard.time)),
            early: Early {
                found: &found,
                span,
                subject,
                plan,
                horizon,
                stopped: false,
            },
        };
        // A round decides nothing past its earliest pending guard: its solve stops at the first
        // record after it.
        let solving = match &next {
            Some(guard) if occasion.is_none() => until(&solved, guard.time, subject),
            _ => solved.clone(),
        };
        // A round ends at the first new crossing it finds (the trajectory after it is not yet the
        // subject's): its watcher stops the solve there.
        let solved_round = match occasion {
            None => crate::ode::simulate_subject_ode_forward_integrating_watched(
                &nested, &solving, fixed, &random, solver, &mut watch,
            )
            .map(|_| ()),
            Some(occasion) => crate::ode::simulate_subject_ode_occasion_aware_watched(
                &nested,
                &solving,
                &occasion.latent,
                &occasion.group,
                solver,
                &mut watch,
            ),
        };
        match solved_round {
            Ok(()) => {}
            Err(_) if watch.early.stopped => {}
            Err(error) => return Err(error),
        }
        let marks = watch.crossings.finish()?;
        let crossing = if readers.is_empty() {
            None
        } else {
            decide(&readers, &marks, &found, span, subject, plan, horizon)?
        };
        if let Some((time, reader, transversality)) = crossing {
            let position = readers[reader].position;
            found[position].push(time);
            log.transversality[position].push(transversality);
            total += 1;
            if found[position].len() > MAX_FIRINGS || total > 10 * MAX_FIRINGS {
                return Err(MantraError::Unsupported(format!(
                    "subject {}: model event rule {} fired more than {MAX_FIRINGS} times (issue \
                     #194)",
                    subject.subject.0, plan.model_events.rules[position].id.0
                )));
            }
            continue;
        }
        let Some(guard) = next else {
            break;
        };
        // Every guard at this instant, in the total order, from the state this round reached:
        // what a guard decides there changes no state (an event at its trigger's instant is a
        // `set` or a breakpoint), so the next one reads the same state; a firing that emits a
        // dose or reset at this instant ends the batch.
        let capture = watch
            .capture
            .take()
            .expect("a capture for the pending guard");
        let mut pending = guard;
        let mut schedule = schedule;
        loop {
            let at = map_for(&pending);
            let state = assessed_state(plan, subject, fixed, &at, &pending, &capture, &schedule)?;
            let decision = decide_guard(plan, subject, fixed, &at, &pending, &state, solver)?;
            log.guards.insert(pending.key, decision);
            total += 1;
            if total > 100 * MAX_FIRINGS {
                return Err(MantraError::Unsupported(format!(
                    "subject {}: the model event rules decided more than {} guards (issue #326)",
                    subject.subject.0,
                    100 * MAX_FIRINGS
                )));
            }
            nested.model_events.decisions = Some(log.clone());
            let next_schedule = crate::model_events::resolve_schedule_in(
                &nested, &solved, fixed, random_at, solver,
            )?;
            let same_instant = next_schedule
                .pending
                .first()
                .is_some_and(|next| next.time == pending.time && next.kind == pending.kind);
            let jumps_at = |schedule: &crate::model_events::GeneratedSchedule<ForwardValue>| {
                schedule
                    .events
                    .iter()
                    .filter(|event| event.time.value() == pending.time && !event.immediate)
                    .count()
            };
            if !same_instant || jumps_at(&next_schedule) != jumps_at(&schedule) {
                break;
            }
            pending = next_schedule.pending[0].clone();
            schedule = next_schedule;
        }
    }
    log.partial = false;
    Ok((found, log, rounds))
}

/// One round's watchers: the threshold crossings, and the state at the earliest pending guard.
struct RoundWatch<'r, 'a> {
    crossings: CrossingWatch<'r, 'a>,
    capture: Option<Capture>,
    early: Early<'r>,
}

/// What a round needs to tell, as it steps, that it has found its new crossing.
struct Early<'r> {
    found: &'r [Vec<f64>],
    span: f64,
    subject: &'r SubjectEvents,
    plan: &'r ExecutableModelPlan,
    horizon: f64,
    /// Set where the round stopped its solve at its new crossing.
    stopped: bool,
}

impl DenseStep for RoundWatch<'_, '_> {
    fn begin(&mut self, time: f64, state: &[f64]) {
        self.crossings.begin(time, state);
        if let Some(capture) = &mut self.capture {
            capture.begin(time, state);
        }
    }

    fn step(
        &mut self,
        start: f64,
        end: f64,
        at: &mut dyn FnMut(f64) -> Result<Vec<f64>>,
    ) -> Result<()> {
        let before = self.crossings.marks.len();
        self.crossings.step(start, end, at)?;
        if let Some(capture) = &mut self.capture {
            capture.step(start, end, at)?;
        }
        let fired = self.crossings.marks[before.min(self.crossings.marks.len())..]
            .iter()
            .any(|mark| {
                matches!(
                    mark.kind,
                    MarkKind::Cross {
                        level: Level::Fire,
                        ..
                    }
                )
            });
        if fired && self.crossings.error.is_none() {
            let early = &self.early;
            if let Ok(Some(_)) = decide(
                self.crossings.readers,
                &self.crossings.marks,
                early.found,
                early.span,
                early.subject,
                early.plan,
                early.horizon,
            ) {
                self.early.stopped = true;
                return Err(MantraError::Numerical(
                    "the round found its crossing (issue #326)".into(),
                ));
            }
        }
        Ok(())
    }
}

/// The state of a solve at one instant (issue #326): on the flow there (the dense output of the
/// step that reaches it), and as the last jump there leaves it (the segment that begins there).
struct Capture {
    time: f64,
    flow: Option<Vec<f64>>,
    after: Option<Vec<f64>>,
}

impl Capture {
    fn new(time: f64) -> Self {
        Self {
            time,
            flow: None,
            after: None,
        }
    }

    fn begin(&mut self, time: f64, state: &[f64]) {
        if time == self.time {
            self.after = Some(state.to_vec());
        } else if time < self.time {
            // A restart before the instant steps it again.
            self.after = None;
        }
    }

    fn step(
        &mut self,
        start: f64,
        end: f64,
        at: &mut dyn FnMut(f64) -> Result<Vec<f64>>,
    ) -> Result<()> {
        if start < self.time && self.time <= end {
            self.flow = Some(at(self.time)?);
        }
        Ok(())
    }
}

/// The state a pending guard's assessment reads (issue #326): the declared initial state at the
/// state start, the flow at a crossing, and the state as its trigger leaves it elsewhere. A jump
/// at the same instant on the wrong side of the guard in the total order is refused by name.
fn assessed_state(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    pending: &PendingGuard,
    capture: &Capture,
    schedule: &crate::model_events::GeneratedSchedule<ForwardValue>,
) -> Result<Vec<f64>> {
    let rule = &plan.model_events.rules[pending.key.rule].id.0;
    let missing = || {
        MantraError::Numerical(format!(
            "subject {}: model event rule {rule}: the solve did not reach its guard's instant {} \
             (issue #326)",
            subject.subject.0, pending.time
        ))
    };
    // Generated jumps at the guard's instant, before and after it in the total order.
    let (mut before, mut after) = (false, false);
    for event in &schedule.events {
        if event.time.value() != pending.time
            || event.immediate
            || event.status != crate::model_events::GeneratedStatus::Applied
            || matches!(
                event.effect,
                GeneratedEffect::Breakpoint | GeneratedEffect::Set { .. }
            )
        {
            continue;
        }
        let order = (
            event.anchor,
            event.priority,
            event.rule,
            i64::from(event.ordinal),
        );
        let guard = (pending.anchor, pending.priority, pending.key.rule, -1);
        if order < guard {
            before = true;
        } else {
            after = true;
        }
    }
    let refuse = |why: &str| {
        MantraError::Unsupported(format!(
            "subject {}: model event rule {rule}: its guard at {} {why} (issue #326)",
            subject.subject.0, pending.time
        ))
    };
    match pending.kind {
        PendingKind::Start => {
            let initial = plan.initial_state_forward(fixed, random, 0, pending.time)?;
            let count = plan.kernel.compartment_names().len();
            Ok((0..count)
                .map(|index| crate::initial_state::amount_or_zero(&initial, index, 0).value())
                .collect())
        }
        PendingKind::Crossing => {
            if before {
                return Err(refuse(
                    "reads the flow at a crossing where another rule's dose or reset comes first",
                ));
            }
            capture
                .flow
                .clone()
                .or_else(|| capture.after.clone())
                .ok_or_else(missing)
        }
        PendingKind::Record(row) => match crate::model_events::record_read(subject, row, rule)? {
            crate::model_events::RecordRead::Flow => {
                capture.flow.clone().or_else(|| capture.after.clone())
            }
            crate::model_events::RecordRead::Acted => capture.after.clone(),
        }
        .ok_or_else(missing),
        PendingKind::Generated => {
            if after {
                return Err(refuse(
                    "reads the state as its trigger leaves it, where another rule's dose or reset \
                     at the same instant follows it",
                ));
            }
            capture.after.clone().ok_or_else(missing)
        }
    }
}

/// Decides a pending guard from `state` and the registers in force (issue #326).
fn decide_guard(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    pending: &PendingGuard,
    state: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<GuardDecision> {
    let rule = &plan.model_events.rules[pending.key.rule];
    let guard = rule.guard.as_ref().expect("a pending firing is guarded");
    let mut at = fixed.clone();
    at.insert(
        mantra_model::time_leaf_synthetic_id(),
        ForwardValue::constant(pending.time, 0),
    );
    for (register, value) in plan.model_events.registers.iter().zip(&pending.registers) {
        at.insert(
            mantra_model::model_events::register_slot(&register.id),
            ForwardValue::constant(*value, 0),
        );
    }
    let carriers: Vec<ForwardValue> = state
        .iter()
        .map(|value| ForwardValue::constant(*value, 0))
        .collect();
    for endpoint in guard_endpoints(guard) {
        let index = plan
            .model
            .endpoints
            .iter()
            .position(|declared| declared.id == endpoint)
            .expect("an assessed endpoint is declared (compile)");
        let mut value = crate::ode::endpoint_prediction(plan, index, &carriers, &at, random)?;
        // A measured simulation reads the prediction with its residual draw (issue #326).
        if let Some(measured) = crate::simulation_draws::measured() {
            value = ForwardValue::constant(
                measured.assess(
                    plan,
                    subject,
                    &rule.id.0,
                    pending.time,
                    pending.key.occurrence,
                    index,
                    value.value(),
                )?,
                0,
            );
        }
        at.insert(mantra_model::model_events::assessed_slot(&endpoint), value);
    }
    let mut holds: Vec<Vec<bool>> = Vec::new();
    let mut margins: Vec<(usize, usize, f64)> = Vec::new();
    for (c, clause) in guard.any.iter().enumerate() {
        let mut row = Vec::new();
        for (k, comparison) in clause.all.iter().enumerate() {
            let side = |expression: &mantra_model::Expression| -> Result<f64> {
                Ok(plan
                    .evaluate_expression_with_state(expression, &at, random, &BTreeMap::new())?
                    .value())
            };
            let (lhs, rhs) = (side(&comparison.lhs)?, side(&comparison.rhs)?);
            if !(lhs.is_finite() && rhs.is_finite()) {
                return Err(MantraError::Numerical(format!(
                    "subject {}: model event rule {}: its guard at {} compares {lhs} with {rhs} \
                     (issue #326)",
                    subject.subject.0, rule.id.0, pending.time
                )));
            }
            row.push(comparison.holds(lhs, rhs));
            if moves(&comparison.lhs) || moves(&comparison.rhs) {
                let margin = (lhs - rhs) / lhs.abs().max(rhs.abs()).max(1.0);
                margins.push((c, k, margin));
            }
        }
        holds.push(row);
    }
    let outcome = guard.outcome(&holds);
    // A comparison is decisive where flipping it alone changes the guard's outcome: its margin is
    // how far the decision is from going the other way.
    let mut decisive: Option<f64> = None;
    for &(c, k, margin) in &margins {
        let mut flipped = holds.clone();
        flipped[c][k] = !flipped[c][k];
        if guard.outcome(&flipped) == outcome {
            continue;
        }
        // Within the runtime policy's margin (issue #326, decision gate 1) the comparison is
        // rounding.
        if margin.abs() <= solver.guard_margin {
            return Err(MantraError::Unsupported(format!(
                "subject {}: model event rule {}: its guard at {} is decided by a comparison \
                 whose margin is {margin:e} of its sides, within the runtime policy's guard \
                 margin {} of zero, where the guard's outcome changes; such a decision does not \
                 move smoothly with the parameters and is refused (issue #326)",
                subject.subject.0, rule.id.0, pending.time, solver.guard_margin
            )));
        }
        decisive = Some(decisive.map_or(margin.abs(), |least| least.min(margin.abs())));
    }
    Ok(GuardDecision {
        outcome,
        margin: decisive,
    })
}

/// The endpoints a guard assesses.
fn guard_endpoints(guard: &mantra_model::model_events::RuleGuard) -> Vec<SemanticId> {
    let mut out: Vec<SemanticId> = Vec::new();
    for comparison in guard.any.iter().flat_map(|clause| &clause.all) {
        for side in [&comparison.lhs, &comparison.rhs] {
            let value = serde_json::to_value(side.as_ref()).unwrap_or_default();
            collect_assessed(&value, &mut out);
        }
    }
    out
}

fn collect_assessed(value: &serde_json::Value, out: &mut Vec<SemanticId>) {
    match value {
        serde_json::Value::Object(map) => {
            if map.get("op").and_then(serde_json::Value::as_str) == Some("assessed") {
                if let Some(endpoint) = map.get("endpoint").and_then(serde_json::Value::as_str) {
                    let endpoint = SemanticId(endpoint.to_owned());
                    if !out.contains(&endpoint) {
                        out.push(endpoint);
                    }
                }
            }
            map.values().for_each(|child| collect_assessed(child, out));
        }
        serde_json::Value::Array(items) => {
            items.iter().for_each(|child| collect_assessed(child, out))
        }
        _ => {}
    }
}

/// Whether a guard's side moves with the parameters (it reads one, or an assessment).
fn moves(expression: &mantra_model::Expression) -> bool {
    fn walk(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Object(map) => {
                matches!(
                    map.get("op").and_then(serde_json::Value::as_str),
                    Some(
                        "fixed"
                            | "random_effect"
                            | "individual"
                            | "omega"
                            | "sigma"
                            | "covariate"
                            | "assessed"
                            | "has_covariate_occurred"
                            | "categorical_covariate_equals"
                            | "mixture_class_equals"
                    )
                ) || map.values().any(walk)
            }
            serde_json::Value::Array(items) => items.iter().any(walk),
            _ => false,
        }
    }
    serde_json::to_value(expression).is_ok_and(|value| walk(&value))
}

/// The random effects in force from each instant on (issue #326): one phase for a plan whose
/// effects are constant along a subject's flow, one more at each occasion or period switch.
pub(crate) struct Phases {
    starts: Vec<f64>,
    maps: Vec<BTreeMap<SemanticId, ForwardValue>>,
}

impl Phases {
    pub(crate) fn constant(random: &BTreeMap<SemanticId, ForwardValue>) -> Self {
        Self {
            starts: vec![f64::NEG_INFINITY],
            maps: vec![random.clone()],
        }
    }

    /// The phases a subject's records open: the map at the state start, then the map in force at
    /// each record where it changes.
    fn of_records(
        subject: &SubjectEvents,
        random_at: &dyn Fn(ChainRoot) -> BTreeMap<SemanticId, ForwardValue>,
    ) -> Self {
        let values = |map: &BTreeMap<SemanticId, ForwardValue>| -> Vec<(SemanticId, f64)> {
            map.iter()
                .map(|(id, value)| (id.clone(), value.value()))
                .collect()
        };
        let mut phases = Self::constant(&random_at(ChainRoot::Start));
        let mut records: Vec<&EventRecord> = subject
            .events
            .iter()
            .filter(|record| !matches!(record.event, EventKind::AnalysisProbe { .. }))
            .collect();
        records.sort_by(|a, b| execution_order(a, b));
        for record in records {
            let map = random_at(ChainRoot::Row(record.source_row));
            if values(&map) != values(phases.maps.last().expect("a phase")) {
                phases.starts.push(record.time);
                phases.maps.push(map);
            }
        }
        phases
    }

    fn index_at(&self, time: f64) -> usize {
        self.starts
            .partition_point(|start| *start <= time)
            .saturating_sub(1)
    }
}

/// What a threshold rule reads of a state: its signed distance from the threshold, positive past
/// it in the rule's direction, under the random effects in force where it is read.
pub(crate) struct Reader<'a> {
    plan: &'a ExecutableModelPlan,
    position: usize,
    fixed: &'a BTreeMap<SemanticId, ForwardValue>,
    phases: &'a Phases,
    expression: &'a mantra_model::Expression,
    /// The threshold in each phase.
    thresholds: Vec<f64>,
    /// `+1` for a rising rule, `-1` for a falling one.
    sign: f64,
    hysteresis: f64,
    lifecycle: RuleLifecycle,
    /// The kernel's state names, in state order, read once.
    names: Vec<SemanticId>,
    /// The state the expression is, where it is a bare state: read without evaluating.
    bare_state: Option<usize>,
}

impl<'a> Reader<'a> {
    fn new(
        plan: &'a ExecutableModelPlan,
        position: usize,
        fixed: &'a BTreeMap<SemanticId, ForwardValue>,
        phases: &'a Phases,
    ) -> Result<Self> {
        let rule = &plan.model_events.rules[position];
        let CompiledTrigger::Threshold {
            expression,
            threshold,
            direction,
            hysteresis,
        } = &rule.trigger
        else {
            unreachable!("a threshold rule")
        };
        let thresholds = phases
            .maps
            .iter()
            .map(|random| match threshold {
                EventValueSource::Literal { value } => Ok(*value),
                EventValueSource::Individual { id } => Ok(plan
                    .evaluate_individual_with_state(id, fixed, random, &BTreeMap::new())?
                    .value()),
                EventValueSource::Expression { .. } => {
                    unreachable!("a threshold is a literal or an individual parameter (compile)")
                }
            })
            .collect::<Result<Vec<f64>>>()?;
        let names: Vec<SemanticId> = plan
            .kernel
            .compartment_names()
            .into_iter()
            .map(SemanticId)
            .collect();
        let bare_state = match expression {
            mantra_model::Expression::State { id } => names.iter().position(|name| name == id),
            _ => None,
        };
        Ok(Self {
            plan,
            position,
            fixed,
            phases,
            expression,
            names,
            bare_state,
            thresholds,
            sign: match direction {
                CrossingDirection::Rising => 1.0,
                CrossingDirection::Falling => -1.0,
            },
            hysteresis: *hysteresis,
            lifecycle: rule.lifecycle,
        })
    }

    /// A magnitude to judge "small" against, in the phase in force at `time`.
    fn threshold_scale(&self, time: f64) -> f64 {
        self.thresholds[self.phases.index_at(time)].abs().max(1e-12)
    }

    /// `sign * (expression(state) - threshold)` under the phase in force at `phase_time`:
    /// negative before a firing, non-negative past it.
    fn signed(&self, state: &[f64], phase_time: f64) -> Result<f64> {
        let phase = self.phases.index_at(phase_time);
        let threshold = self.thresholds[phase];
        if let Some(index) = self.bare_state {
            return Ok(self.sign * (state[index] - threshold));
        }
        let named: BTreeMap<SemanticId, ForwardValue> = self
            .names
            .iter()
            .cloned()
            .zip(state.iter().map(|v| ForwardValue::constant(*v, 0)))
            .collect();
        let value = self
            .plan
            .evaluate_expression_with_state(
                self.expression,
                self.fixed,
                &self.phases.maps[phase],
                &named,
            )?
            .value();
        Ok(self.sign * (value - threshold))
    }

    fn rule(&self) -> &str {
        &self.plan.model_events.rules[self.position].id.0
    }
}

/// Which level a mark is about: the threshold itself, or the rearm level `hysteresis` back from it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Level {
    Fire,
    Rearm,
}

#[derive(Clone, Debug)]
enum MarkKind {
    /// The first segment begins, with each reader's signed value.
    Start(Vec<f64>),
    /// A later segment begins: each reader's signed value before and after what happened there.
    Begin { before: Vec<f64>, after: Vec<f64> },
    /// The signed value crosses a level along the flow (`upward`: from below to at-or-above).
    Cross {
        reader: usize,
        level: Level,
        upward: bool,
        rate: f64,
    },
    /// A turning point within rounding of a level that does not cross it.
    Touch { reader: usize, level: Level },
}

#[derive(Clone, Debug)]
struct Mark {
    time: f64,
    kind: MarkKind,
}

/// The [`DenseStep`] watcher of one round: it records, in time order, where each segment begins and
/// every crossing and touch of every reader's levels on the stepper's dense output.
struct CrossingWatch<'r, 'a> {
    readers: &'r [Reader<'a>],
    marks: Vec<Mark>,
    /// Each reader's signed values at the end of the latest step, and its time.
    last: Option<(f64, Vec<f64>)>,
    error: Option<MantraError>,
}

impl<'r, 'a> CrossingWatch<'r, 'a> {
    fn new(readers: &'r [Reader<'a>]) -> Self {
        Self {
            readers,
            marks: Vec::new(),
            last: None,
            error: None,
        }
    }

    fn finish(self) -> Result<Vec<Mark>> {
        match self.error {
            Some(error) => Err(error),
            None => Ok(self.marks),
        }
    }

    fn signed_all(&self, state: &[f64], phase_time: f64) -> Result<Vec<f64>> {
        self.readers
            .iter()
            .map(|reader| reader.signed(state, phase_time))
            .collect()
    }

    /// Forgets what was recorded after `time`: a solver that restarts from an earlier point (a
    /// rejected domain step, or an automatic method's second attempt) steps that span again.
    fn rewind(&mut self, time: f64) {
        while self.marks.last().is_some_and(|mark| mark.time > time) {
            self.marks.pop();
        }
    }

    fn levels(&self, reader: usize) -> Vec<(Level, f64)> {
        let hysteresis = self.readers[reader].hysteresis;
        if hysteresis > 0.0 {
            vec![(Level::Fire, 0.0), (Level::Rearm, -hysteresis)]
        } else {
            vec![(Level::Fire, 0.0)]
        }
    }

    fn try_step(
        &mut self,
        start: f64,
        end: f64,
        at: &mut dyn FnMut(f64) -> Result<Vec<f64>>,
    ) -> Result<()> {
        // A step of no length (or a NaN end) shows nothing.
        if end.partial_cmp(&start) != Some(std::cmp::Ordering::Greater) {
            return Ok(());
        }
        self.rewind(start);
        let width = end - start;
        let times: Vec<f64> = (0..=INTERIOR_SAMPLES + 1)
            .map(|j| {
                if j == INTERIOR_SAMPLES + 1 {
                    end
                } else {
                    start + width * (j as f64) / ((INTERIOR_SAMPLES + 1) as f64)
                }
            })
            .collect();
        let mut samples: Vec<Vec<f64>> = Vec::with_capacity(times.len());
        for &time in &times {
            // A step lies in one phase, the one in force where it starts.
            samples.push(self.signed_all(&at(time)?, start)?);
        }
        let mut found: Vec<Mark> = Vec::new();
        for reader in 0..self.readers.len() {
            let scale = samples
                .iter()
                .map(|s| s[reader].abs())
                .fold(self.readers[reader].threshold_scale(start), f64::max);
            for (level, offset) in self.levels(reader) {
                let values: Vec<f64> = samples.iter().map(|s| s[reader] - offset).collect();
                let readers = self.readers;
                let mut f = |time: f64| -> Result<f64> {
                    Ok(readers[reader].signed(&at(time)?, start)? - offset)
                };
                for event in scan_level(&times, &values, &mut f, TOUCH * scale, width)? {
                    found.push(Mark {
                        time: event.time,
                        kind: match event.kind {
                            LevelEventKind::Cross { upward, rate } => MarkKind::Cross {
                                reader,
                                level,
                                upward,
                                rate,
                            },
                            LevelEventKind::Touch => MarkKind::Touch { reader, level },
                        },
                    });
                }
            }
        }
        found.sort_by(|a, b| a.time.total_cmp(&b.time));
        self.marks.extend(found);
        self.last = Some((end, samples.pop().expect("an end sample")));
        Ok(())
    }
}

impl DenseStep for CrossingWatch<'_, '_> {
    fn begin(&mut self, time: f64, state: &[f64]) {
        if self.error.is_some() {
            return;
        }
        let after = match self.signed_all(state, time) {
            Ok(after) => after,
            Err(error) => {
                self.error = Some(error);
                return;
            }
        };
        self.rewind(time);
        // A second beginning at the same time is the same segment started again (an automatic
        // method's second attempt): it replaces the first, keeping what came before it.
        let mut before = None;
        if let Some(mark) = self.marks.last() {
            if mark.time == time {
                match &mark.kind {
                    MarkKind::Begin { before: b, .. } => {
                        before = Some(b.clone());
                        self.marks.pop();
                    }
                    MarkKind::Start(_) => {
                        self.marks.pop();
                        self.marks.push(Mark {
                            time,
                            kind: MarkKind::Start(after.clone()),
                        });
                        self.last = Some((time, after));
                        return;
                    }
                    _ => {}
                }
            }
        }
        let before = before.or_else(|| {
            self.last
                .as_ref()
                .filter(|(t, _)| *t == time)
                .map(|(_, values)| values.clone())
        });
        let kind = match before {
            None if self.marks.is_empty() => MarkKind::Start(after.clone()),
            None => MarkKind::Begin {
                before: after.clone(),
                after: after.clone(),
            },
            Some(before) => MarkKind::Begin {
                before,
                after: after.clone(),
            },
        };
        self.marks.push(Mark { time, kind });
        self.last = Some((time, after));
    }

    fn step(
        &mut self,
        start: f64,
        end: f64,
        at: &mut dyn FnMut(f64) -> Result<Vec<f64>>,
    ) -> Result<()> {
        if self.error.is_some() {
            return Ok(());
        }
        if let Err(error) = self.try_step(start, end, at) {
            self.error = Some(error);
        }
        Ok(())
    }
}

pub(crate) enum LevelEventKind {
    Cross { upward: bool, rate: f64 },
    Touch,
}

pub(crate) struct LevelEvent {
    pub(crate) time: f64,
    pub(crate) kind: LevelEventKind,
}

/// Every crossing of zero by `f` over the step sampled at `times` (`values = f(times)`), and every
/// turning point within `touch` of zero that does not cross it. Each interior extremum the
/// samples show, and an extremum against either end the end samples show, is refined by golden
/// section on `f`, so a pair of crossings between two samples is found on either side of it.
pub(crate) fn scan_level(
    times: &[f64],
    values: &[f64],
    f: &mut dyn FnMut(f64) -> Result<f64>,
    touch: f64,
    width: f64,
) -> Result<Vec<LevelEvent>> {
    let n = times.len();
    let mut points: Vec<(f64, f64)> = times.iter().copied().zip(values.iter().copied()).collect();
    // Turning points: (time, value, whether a maximum).
    let mut extrema: Vec<(f64, f64, bool)> = Vec::new();
    // Windows that hold a turning point on the near side of zero: an interior sample above both
    // neighbours below zero (a maximum that may reach it) or below both above zero (a minimum).
    let mut windows: Vec<(usize, usize, bool)> = Vec::new();
    for j in 1..n - 1 {
        let (a, b, c) = (values[j - 1], values[j], values[j + 1]);
        if b < 0.0 && b >= a && b >= c && (b > a || b > c) {
            windows.push((j - 1, j + 1, true));
        } else if b > 0.0 && b <= a && b <= c && (b < a || b < c) {
            windows.push((j - 1, j + 1, false));
        }
    }
    // Against the ends: rising into the end below zero, or falling from the start below zero (and
    // the mirror images above zero).
    if values[n - 1] < 0.0 && values[n - 1] > values[n - 2] {
        windows.push((n - 2, n - 1, true));
    }
    if values[n - 1] > 0.0 && values[n - 1] < values[n - 2] {
        windows.push((n - 2, n - 1, false));
    }
    if values[0] < 0.0 && values[0] > values[1] {
        windows.push((0, 1, true));
    }
    if values[0] > 0.0 && values[0] < values[1] {
        windows.push((0, 1, false));
    }
    for (lo, hi, maximum) in windows {
        let (a, b) = (times[lo], times[hi]);
        let (time, value) = golden(f, a, b, maximum)?;
        // Only a turning point inside the window: a function still rising (or falling) into a
        // window's end has its extremum there, at a sample, and none inside.
        let margin = (1e-6 * (b - a)).max(64.0 * f64::EPSILON * (1.0 + time.abs()));
        if time - a > margin && b - time > margin {
            extrema.push((time, value, maximum));
            points.push((time, value));
        }
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    points.dedup_by(|a, b| a.0 == b.0);
    // A turning point within rounding of zero, on either side: whether the function crosses
    // there is not resolved above rounding, so the pair of crossings around it is not taken.
    let grazing = |time: f64| {
        extrema
            .iter()
            .any(|(at, value, _)| *at == time && value.abs() <= touch)
    };
    let mut events = Vec::new();
    for window in points.windows(2) {
        let ((ta, a), (tb, b)) = (window[0], window[1]);
        let upward = a < 0.0 && b >= 0.0;
        let downward = a > 0.0 && b <= 0.0;
        if !(upward || downward) || grazing(ta) || grazing(tb) {
            continue;
        }
        let time = if b == 0.0 {
            tb
        } else {
            illinois(f, ta, a, tb, b)?
        };
        let delta = 1e-6 * width;
        let (lo, hi) = (
            (time - delta).max(times[0]),
            (time + delta).min(times[n - 1]),
        );
        let rate = if hi > lo {
            (f(hi)? - f(lo)?) / (hi - lo)
        } else {
            0.0
        };
        events.push(LevelEvent {
            time,
            kind: LevelEventKind::Cross { upward, rate },
        });
    }
    for (time, value, _) in extrema {
        // A turning point within rounding of zero, crossing it or not.
        if value.abs() <= touch {
            events.push(LevelEvent {
                time,
                kind: LevelEventKind::Touch,
            });
        }
    }
    events.sort_by(|a, b| a.time.total_cmp(&b.time));
    Ok(events)
}

/// The extremum of `f` on `[lo, hi]` by golden-section search: its maximum if `maximum`, else its
/// minimum, with the end values considered.
fn golden(
    f: &mut dyn FnMut(f64) -> Result<f64>,
    lo: f64,
    hi: f64,
    maximum: bool,
) -> Result<(f64, f64)> {
    let sense = if maximum { 1.0 } else { -1.0 };
    let ratio = (5f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (lo, hi);
    let mut c = b - ratio * (b - a);
    let mut d = a + ratio * (b - a);
    let mut fc = sense * f(c)?;
    let mut fd = sense * f(d)?;
    // To well inside the window (a turning point is taken only some way from either end), or to
    // rounding.
    let resolution = (1e-9 * (hi - lo)).max(8.0 * f64::EPSILON * (1.0 + hi.abs()));
    for _ in 0..200 {
        if (b - a) <= resolution {
            break;
        }
        if fc > fd {
            b = d;
            d = c;
            fd = fc;
            c = b - ratio * (b - a);
            fc = sense * f(c)?;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + ratio * (b - a);
            fd = sense * f(d)?;
        }
    }
    let (time, value) = if fc > fd { (c, fc) } else { (d, fd) };
    Ok((time, sense * value))
}

/// The root of `f` between `a` (value `fa`) and `b` (value `fb`), of opposite signs, by the
/// Illinois variant of regula falsi. Also locates a simulated event time (issue #387).
pub(crate) fn illinois(
    f: &mut dyn FnMut(f64) -> Result<f64>,
    mut a: f64,
    mut fa: f64,
    mut b: f64,
    mut fb: f64,
) -> Result<f64> {
    let mut side = 0i8;
    for _ in 0..200 {
        if (b - a).abs() <= 1e-13 * (1.0 + b.abs()) {
            break;
        }
        let c = (a * fb - b * fa) / (fb - fa);
        let c = if c > a.min(b) && c < a.max(b) {
            c
        } else {
            0.5 * (a + b)
        };
        let fc = f(c)?;
        if fc == 0.0 {
            return Ok(c);
        }
        if (fc > 0.0) == (fb > 0.0) {
            b = c;
            fb = fc;
            if side == -1 {
                fa /= 2.0;
            }
            side = -1;
        } else {
            a = c;
            fa = fc;
            if side == 1 {
                fb /= 2.0;
            }
            side = 1;
        }
    }
    Ok(if fa.abs() < fb.abs() { a } else { b })
}

/// The first new firing a round's marks show, or `None` when every firing on the trajectory was
/// already found. Known firings are matched in order, rule by rule; refusals are raised in time
/// order, so a refusal after the first new firing (on a trajectory the firing changes) is never
/// raised.
fn decide(
    readers: &[Reader<'_>],
    marks: &[Mark],
    found: &[Vec<f64>],
    span: f64,
    subject: &SubjectEvents,
    plan: &ExecutableModelPlan,
    horizon: f64,
) -> Result<Option<(f64, usize, f64)>> {
    let mut armed = vec![false; readers.len()];
    let mut done = vec![false; readers.len()];
    let mut fired = vec![0usize; readers.len()];
    let refuse = |reader: &Reader<'_>, why: String| {
        MantraError::Unsupported(format!(
            "subject {}: model event rule {}: {why} (issue #194)",
            subject.subject.0,
            reader.rule()
        ))
    };
    // Past the earliest undecided guard the trajectory is not yet the subject's (issue #326).
    for mark in marks.iter().filter(|mark| mark.time <= horizon) {
        match &mark.kind {
            MarkKind::Start(values) => {
                for (reader, value) in values.iter().enumerate() {
                    armed[reader] = *value < 0.0;
                }
            }
            MarkKind::Begin { before, after } => {
                for (index, reader) in readers.iter().enumerate() {
                    if done[index] {
                        continue;
                    }
                    // A segment that begins at the next crossing found in an earlier round is that
                    // crossing: the solve stops there, and its value at the stop is the threshold
                    // to the solve's accuracy, on either side of it.
                    let known = &found[reader.position];
                    if armed[index]
                        && fired[index] < known.len()
                        && known[fired[index]] == mark.time
                    {
                        fired[index] += 1;
                        armed[index] = false;
                        if reader.lifecycle == RuleLifecycle::Once {
                            done[index] = true;
                        }
                        continue;
                    }
                    // Below the threshold by the hysteresis just before this instant, the function
                    // has moved back past it since its last firing, wherever the segments the
                    // subject's records cut fall (issue #326).
                    if !armed[index] && before[index] <= -reader.hysteresis && before[index] < 0.0 {
                        armed[index] = true;
                    }
                    if armed[index] && before[index] < 0.0 && after[index] >= 0.0 {
                        // A function that jumps across the threshold is discontinuous there.
                        let row = subject
                            .events
                            .iter()
                            .find(|record| {
                                !matches!(
                                    record.event,
                                    EventKind::AnalysisProbe { .. } | EventKind::SeriesEvent { .. }
                                ) && record.time == mark.time
                            })
                            .map_or_else(
                                || "a generated event".to_string(),
                                |record| format!("the record at source row {}", record.source_row),
                            );
                        return Err(refuse(
                            reader,
                            format!(
                                "the function jumps across the threshold at {} ({row}): a jump is \
                                 a discontinuity and not a crossing",
                                mark.time
                            ),
                        ));
                    }
                    if !armed[index] && after[index] <= -reader.hysteresis && after[index] < 0.0 {
                        armed[index] = true;
                    }
                }
            }
            MarkKind::Cross {
                reader: index,
                level,
                upward,
                rate,
            } => {
                let index = *index;
                if done[index] {
                    continue;
                }
                let reader = &readers[index];
                match (level, upward) {
                    (Level::Fire, true) if armed[index] => {
                        let known = &found[reader.position];
                        if fired[index] < known.len() {
                            fired[index] += 1;
                        } else {
                            if rate.is_nan()
                                || rate.abs() * span
                                    <= TANGENTIAL * reader.threshold_scale(mark.time)
                            {
                                return Err(refuse(
                                    reader,
                                    format!(
                                        "the crossing at {} is tangential (its rate {rate:e} is \
                                         small against the function's scale); a tangential \
                                         crossing's time does not move smoothly with the \
                                         parameters, so it is refused",
                                        mark.time
                                    ),
                                ));
                            }
                            // A crossing where the function is within a touch of the threshold at a
                            // supplied record ties with it: which comes first, and so what the
                            // record reads, is not decided by the solve (issue #326; a crossing a
                            // rounding after an observation left a second-order solve a segment of
                            // no length).
                            let reach = rate.abs() / reader.threshold_scale(mark.time);
                            if let Some(record) = subject.events.iter().find(|record| {
                                !matches!(record.event, EventKind::AnalysisProbe { .. })
                                    && (record.time - mark.time).abs() * reach <= TOUCH
                            }) {
                                return Err(refuse(
                                    reader,
                                    format!(
                                        "the crossing at {} is within the decision solve's \
                                         accuracy of the record at source row {} ({}): which \
                                         comes first is not decided, so it ties with the record \
                                         and is refused",
                                        mark.time, record.source_row, record.time
                                    ),
                                ));
                            }
                            let transversality =
                                rate.abs() * span / reader.threshold_scale(mark.time);
                            return Ok(Some((mark.time, index, transversality)));
                        }
                        armed[index] = false;
                        if reader.lifecycle == RuleLifecycle::Once {
                            done[index] = true;
                        }
                    }
                    (Level::Rearm, false) if !armed[index] => armed[index] = true,
                    (Level::Fire, false) if !armed[index] && reader.hysteresis <= 0.0 => {
                        armed[index] = true
                    }
                    _ => {}
                }
            }
            MarkKind::Touch {
                reader: index,
                level: Level::Fire,
            } if armed[*index] && !done[*index] => {
                return Err(refuse(
                    &readers[*index],
                    format!(
                        "the function touches the threshold at about {} without crossing it; a \
                         tangential crossing is refused",
                        mark.time
                    ),
                ));
            }
            MarkKind::Touch { .. } => {}
        }
    }
    for (index, reader) in readers.iter().enumerate() {
        if fired[index] < found[reader.position].len() {
            return Err(MantraError::Numerical(format!(
                "subject {}: model event rule {}: a crossing located in an earlier round was not \
                 found again on the trajectory that carries it (issue #326)",
                subject.subject.0, plan.model_events.rules[reader.position].id.0
            )));
        }
    }
    Ok(None)
}

/// `subject` without its observation-like records but the last record, where nothing reads an
/// observation's place: a clock anchored on a previous record or observation, or a processed value.
pub(crate) fn lean_subject(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> SubjectEvents {
    let reads_records = !plan.processed.is_empty()
        // A declared event process: its risk windows and its own clock read its records (#401).
        || plan.endpoints.iter().any(|endpoint| {
            endpoint.time_to_event.as_ref().is_some_and(|process| process.reads_records())
        })
        || serde_json::to_string(&plan.model).is_ok_and(|text| {
            text.contains("\"previous_observation\"") || text.contains("\"previous_record\"")
        });
    if reads_records || subject.events.is_empty() {
        return subject.clone();
    }
    let last = subject.events.len() - 1;
    SubjectEvents {
        events: subject
            .events
            .iter()
            .enumerate()
            .filter(|(index, record)| {
                *index == last || !crate::ode::is_observation_like(&record.event)
            })
            .map(|(_, record)| record.clone())
            .collect(),
        ..subject.clone()
    }
}

/// `subject`'s records up to `time` and the first after it that the solve runs to, so that a
/// segment begins at `time` and the state the records there leave is seen (issue #326). A marker
/// or a covariate value is not in the execution stream; where `subject` (the lean one) has no
/// record after `time` the solve runs to, the first such record of `full` (an observation the lean
/// subject left out) is the end.
fn until(subject: &SubjectEvents, time: f64, full: &SubjectEvents) -> SubjectEvents {
    let executed = |record: &EventRecord| {
        record.time > time
            && !matches!(
                record.event,
                EventKind::SeriesEvent { .. } | EventKind::CovariateValue { .. }
            )
    };
    let mut events: Vec<EventRecord> = match subject.events.iter().position(executed) {
        Some(index) => subject.events[..=index].to_vec(),
        None => {
            let mut kept = subject.events.clone();
            kept.extend(full.events.iter().find(|record| executed(record)).cloned());
            kept
        }
    };
    events.sort_by(execution_order);
    SubjectEvents {
        events,
        ..subject.clone()
    }
}

/// The nested subject: `subject` and a marker at each found firing of every threshold rule.
fn nested_subject(subject: &SubjectEvents, found: &[Vec<f64>]) -> SubjectEvents {
    let mut events = subject.events.clone();
    let mut row = events
        .iter()
        .map(|record| record.source_row)
        .max()
        .map_or(0, |max| max + 1);
    for (position, firings) in found.iter().enumerate() {
        for time in firings {
            events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.subject.clone(),
                time: *time,
                order: Some(i32::MIN + 1),
                source_row: row,
                event: EventKind::SeriesEvent {
                    series: marker_series(position),
                    value: None,
                    missing: None,
                },
            });
            row += 1;
        }
    }
    events.sort_by(execution_order);
    SubjectEvents {
        subject: subject.subject.clone(),
        events,
    }
}

#[cfg(test)]
mod tests {
    use super::{golden, illinois, scan_level, LevelEventKind, INTERIOR_SAMPLES};
    use mantra_types::Result;

    fn sampled(f: &dyn Fn(f64) -> f64, start: f64, end: f64) -> (Vec<f64>, Vec<f64>) {
        let times: Vec<f64> = (0..=INTERIOR_SAMPLES + 1)
            .map(|j| start + (end - start) * j as f64 / (INTERIOR_SAMPLES + 1) as f64)
            .collect();
        let values = times.iter().map(|t| f(*t)).collect();
        (times, values)
    }

    fn scan(f: &dyn Fn(f64) -> f64, start: f64, end: f64) -> Vec<(f64, Option<bool>)> {
        let (times, values) = sampled(f, start, end);
        let mut g = |t: f64| -> Result<f64> { Ok(f(t)) };
        scan_level(&times, &values, &mut g, 1e-9, end - start)
            .unwrap()
            .into_iter()
            .map(|event| {
                (
                    event.time,
                    match event.kind {
                        LevelEventKind::Cross { upward, .. } => Some(upward),
                        LevelEventKind::Touch => None,
                    },
                )
            })
            .collect()
    }

    /// A peak that reaches above zero between two samples is two crossings, found on either side
    /// of the turning point, though every sample is below zero.
    #[test]
    fn a_pair_of_crossings_between_two_samples_is_found() {
        let peak = |t: f64| 1e-4 - (t - 0.53) * (t - 0.53);
        let (_, values) = sampled(&peak, 0.0, 1.0);
        assert!(values.iter().all(|v| *v < 0.0));
        let events = scan(&peak, 0.0, 1.0);
        assert_eq!(events.len(), 2, "{events:?}");
        assert!((events[0].0 - 0.52).abs() < 1e-12 && events[0].1 == Some(true));
        assert!((events[1].0 - 0.54).abs() < 1e-12 && events[1].1 == Some(false));
    }

    #[test]
    fn a_peak_that_stays_below_zero_is_nothing_and_one_at_rounding_is_a_touch() {
        assert!(scan(&|t: f64| -1e-3 - (t - 0.53) * (t - 0.53), 0.0, 1.0).is_empty());
        let touch = scan(&|t: f64| -1e-12 - (t - 0.53) * (t - 0.53), 0.0, 1.0);
        assert_eq!(touch.len(), 1);
        assert!((touch[0].0 - 0.53).abs() < 1e-6 && touch[0].1.is_none());
    }

    #[test]
    fn a_turning_point_against_a_step_end_is_found() {
        // The maximum sits between the last interior sample and the end.
        let near_end = |t: f64| 1e-5 - (t - 0.97) * (t - 0.97);
        let events = scan(&near_end, 0.0, 1.0);
        assert_eq!(events.len(), 2, "{events:?}");
    }

    #[test]
    fn illinois_and_golden_find_what_they_are_asked() {
        let mut f = |t: f64| -> Result<f64> { Ok(t * t - 2.0) };
        let root = illinois(&mut f, 0.0, -2.0, 2.0, 2.0).unwrap();
        assert!((root - 2f64.sqrt()).abs() < 1e-13);
        let mut g = |t: f64| -> Result<f64> { Ok(-(t - 0.3).powi(2)) };
        let (at, value) = golden(&mut g, 0.0, 1.0, true).unwrap();
        assert!((at - 0.3).abs() < 1e-7 && value.abs() < 1e-13);
    }

    #[test]
    fn a_peak_that_crosses_by_rounding_is_a_touch_and_not_a_pair() {
        let events = scan(&|t: f64| 1e-12 - (t - 0.53) * (t - 0.53), 0.0, 1.0);
        assert_eq!(events.len(), 1, "{events:?}");
        assert!(events[0].1.is_none());
    }

    /// A subject with `c` crossings costs `c + 1` solves (#194's scan cost 40 to 60 per crossing).
    #[test]
    fn each_crossing_costs_one_solve() {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../validation/model_events/fixtures/threshold.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        // 100 into the compartment at 0: the amount falls through 20 and each rescue lifts it.
        let mut document: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../validation/model_events/fixtures/rescue.events.json"
        ))
        .unwrap();
        document["records"][0]["amount"] = serde_json::json!(100.0);
        let document: mantra_data::CanonicalEventDocument =
            serde_json::from_value(document).unwrap();
        let subject = mantra_data::compile_event_document(&document)
            .unwrap()
            .subjects
            .remove(0);
        let eta = vec![0.0; plan.eta_dimension()];
        let (fixed, random) = crate::ode::seed_fixed_and_random(&plan, &eta);
        let (found, _, rounds) = super::decide_subject(
            &plan,
            &subject,
            &fixed,
            &random,
            mantra_model::GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let crossings: usize = found.iter().map(Vec::len).sum();
        assert!(crossings >= 2, "{found:?}");
        assert_eq!(rounds, crossings + 1);
    }
}
