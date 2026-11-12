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
    CompiledTrigger, CrossingDirection, EventValueSource, RecordSelect, RecordSelectName,
    RuleLifecycle,
};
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
const TOUCH: f64 = 1e-8;
/// A crossing whose rate times the subject's span is within this fraction of the threshold's scale
/// is tangential, refused by name.
const TANGENTIAL: f64 = 1e-6;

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

/// The located firings of every threshold rule of `plan`, by rule position (empty for a rule that
/// is not triggered by a threshold), and the number of solves it took.
pub(crate) fn locate_thresholds(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, ForwardValue>,
    random: &BTreeMap<SemanticId, ForwardValue>,
    solver: GenericOdeSolverPolicy,
) -> Result<(Vec<Vec<f64>>, usize)> {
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
    let thresholds: Vec<usize> = rules
        .iter()
        .enumerate()
        .filter(|(_, rule)| matches!(rule.trigger, CompiledTrigger::Threshold { .. }))
        .map(|(index, _)| index)
        .collect();
    if thresholds.is_empty() {
        return Ok((found, 0));
    }
    let start = subject.state_start();
    let last = subject
        .events
        .iter()
        .filter(|record| !matches!(record.event, EventKind::AnalysisProbe { .. }))
        .map(|record| record.time)
        .fold(f64::NEG_INFINITY, f64::max);
    if last <= start || last.is_nan() {
        return Ok((found, 0));
    }
    // The plan the nested solves run: every threshold rule triggered by its own marker.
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
        .map(|&position| Reader::new(plan, position, fixed, random))
        .collect::<Result<_>>()?;
    let span = last - start;
    let mut rounds = 0usize;
    let mut total = 0usize;
    loop {
        rounds += 1;
        let mut watch = CrossingWatch::new(&readers);
        let solved = nested_subject(subject, &found);
        crate::ode::simulate_subject_ode_forward_integrating_watched(
            &nested, &solved, fixed, random, solver, &mut watch,
        )?;
        let marks = watch.finish()?;
        let Some((time, reader)) = decide(&readers, &marks, &found, span, subject, plan)? else {
            return Ok((found, rounds));
        };
        let position = readers[reader].position;
        found[position].push(time);
        total += 1;
        if found[position].len() > MAX_FIRINGS || total > 10 * MAX_FIRINGS {
            return Err(MantraError::Unsupported(format!(
                "subject {}: model event rule {} fired more than {MAX_FIRINGS} times (issue #194)",
                subject.subject.0, plan.model_events.rules[position].id.0
            )));
        }
    }
}

/// What a threshold rule reads of a state: its signed distance from the threshold, positive past
/// it in the rule's direction.
pub(crate) struct Reader<'a> {
    plan: &'a ExecutableModelPlan,
    position: usize,
    fixed: &'a BTreeMap<SemanticId, ForwardValue>,
    random: &'a BTreeMap<SemanticId, ForwardValue>,
    expression: &'a mantra_model::Expression,
    threshold: f64,
    /// A magnitude to judge "small" against.
    threshold_scale: f64,
    /// `+1` for a rising rule, `-1` for a falling one.
    sign: f64,
    hysteresis: f64,
    lifecycle: RuleLifecycle,
}

impl<'a> Reader<'a> {
    fn new(
        plan: &'a ExecutableModelPlan,
        position: usize,
        fixed: &'a BTreeMap<SemanticId, ForwardValue>,
        random: &'a BTreeMap<SemanticId, ForwardValue>,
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
        let threshold_value = match threshold {
            EventValueSource::Literal { value } => *value,
            EventValueSource::Individual { id } => plan
                .evaluate_individual_with_state(id, fixed, random, &BTreeMap::new())?
                .value(),
        };
        Ok(Self {
            plan,
            position,
            fixed,
            random,
            expression,
            threshold: threshold_value,
            threshold_scale: threshold_value.abs().max(1e-12),
            sign: match direction {
                CrossingDirection::Rising => 1.0,
                CrossingDirection::Falling => -1.0,
            },
            hysteresis: *hysteresis,
            lifecycle: rule.lifecycle,
        })
    }

    /// `sign * (expression(state) - threshold)`: negative before a firing, non-negative past it.
    fn signed(&self, state: &[f64]) -> Result<f64> {
        let named: BTreeMap<SemanticId, ForwardValue> = self
            .plan
            .kernel
            .compartment_names()
            .into_iter()
            .map(SemanticId)
            .zip(state.iter().map(|v| ForwardValue::constant(*v, 0)))
            .collect();
        let value = self
            .plan
            .evaluate_expression_with_state(self.expression, self.fixed, self.random, &named)?
            .value();
        Ok(self.sign * (value - self.threshold))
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

    fn signed_all(&self, state: &[f64]) -> Result<Vec<f64>> {
        self.readers
            .iter()
            .map(|reader| reader.signed(state))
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
            samples.push(self.signed_all(&at(time)?)?);
        }
        let mut found: Vec<Mark> = Vec::new();
        for reader in 0..self.readers.len() {
            let scale = samples
                .iter()
                .map(|s| s[reader].abs())
                .fold(self.readers[reader].threshold_scale, f64::max);
            for (level, offset) in self.levels(reader) {
                let values: Vec<f64> = samples.iter().map(|s| s[reader] - offset).collect();
                let readers = self.readers;
                let mut f =
                    |time: f64| -> Result<f64> { Ok(readers[reader].signed(&at(time)?)? - offset) };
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
        let after = match self.signed_all(state) {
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

enum LevelEventKind {
    Cross { upward: bool, rate: f64 },
    Touch,
}

struct LevelEvent {
    time: f64,
    kind: LevelEventKind,
}

/// Every crossing of zero by `f` over the step sampled at `times` (`values = f(times)`), and every
/// turning point within `touch` of zero that does not cross it. Each interior extremum the
/// samples show, and an extremum against either end the end samples show, is refined by golden
/// section on `f`, so a pair of crossings between two samples is found on either side of it.
fn scan_level(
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
/// Illinois variant of regula falsi.
fn illinois(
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
) -> Result<Option<(f64, usize)>> {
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
    for mark in marks {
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
                                || rate.abs() * span <= TANGENTIAL * reader.threshold_scale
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
                            return Ok(Some((mark.time, index)));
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
        let (found, rounds) = super::locate_thresholds(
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
