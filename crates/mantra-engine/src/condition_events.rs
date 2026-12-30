//! What a subject's condition-triggered rules do on its trajectory (issue #479).
//!
//! A condition turns true where the flow, the event time, or another rule's event takes it. So its
//! events have no schedule that can be written down before the solve, and are decided in time
//! order: each round is one value-only solve that carries the instants found so far, watched on
//! its own dense output ([`DenseStep`]) for the next one. At an instant the rules are carried out
//! as SBML Level 3 Version 2 (section 4.11.6) orders them: rules whose condition has turned true
//! fire, one event that is due is applied, every condition is read again, and so on until none is
//! due. A solve at any derivative order then carries out the same operations at the same instants
//! ([`ConditionStops`]), with each instant's own derivatives.
//!
//! What a comparison answers is followed, not read again at each step. On the flow it changes
//! where `lhs - rhs` changes sign. At the instant it changes, `lhs - rhs` is rounding, so the
//! comparison keeps the answer it has just after the instant until the difference has left
//! rounding; where it leaves to the other side, the answer changed at that same instant. That is
//! how `time > 0` turns true at time zero.
//!
//! Refused by name, never decided by rounding or by the order rules are written in: events due
//! together whose order the model leaves open and that give another result in another order, a
//! condition a dose or a reset turns, an event at a dose or a reset, a touch or a tangential
//! crossing, and an equality of two sides that cross.

use std::cell::RefCell;
use std::collections::BTreeMap;

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::condition_events::{
    CompiledCondition, ConditionDecisions, DecidedFiring, DecidedInstant, InstantOperation,
    InstantSource,
};
use mantra_model::model_events::{DelaySource, GuardComparison, StateRead};
use mantra_model::{
    DualNumber, ExecutableModelPlan, Expression, ForwardValue, GenericOdeSolverPolicy,
    SelectComparison, SemanticId,
};
use mantra_types::{MantraError, Result};

use crate::model_events::{GeneratedEventRecord, GeneratedStatus, TriggerIdentity};
use crate::model_events_detect::{
    lean_subject, scan_level, DenseStep, LevelEventKind, INTERIOR_SAMPLES, TANGENTIAL, TOUCH,
};

/// The most instants a subject may have.
const MAX_INSTANTS: usize = 1_000;
/// The most states looked at to show that the order of events due together does not matter.
const MAX_ORDERS: usize = 4_096;

type Values = BTreeMap<SemanticId, ForwardValue>;

/// What `subject`'s conditions do at the parameters `fixed` and `random`.
pub(crate) fn resolve<T: DualNumber>(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    solver: GenericOdeSolverPolicy,
) -> Result<ConditionDecisions> {
    if let Some(decided) = &plan.model_events.condition_decisions {
        return Ok(decided.clone());
    }
    let constants = |map: &BTreeMap<SemanticId, T>| -> Values {
        map.iter()
            .map(|(id, value)| (id.clone(), ForwardValue::constant(value.value(), 0)))
            .collect()
    };
    let decided = decide(plan, subject, constants(fixed), constants(random), solver)?;
    crate::model_events::keep_captured(|| report(plan, subject, &decided));
    Ok(decided)
}

fn refuse(subject: &SubjectEvents, rule: &SemanticId, why: impl std::fmt::Display) -> MantraError {
    MantraError::Unsupported(format!(
        "subject {}: model event rule {}: {why} (issue #479)",
        subject.subject.0, rule.0
    ))
}

/// One comparison of one rule's condition.
struct Atom<'a> {
    rule: usize,
    clause: usize,
    position: usize,
    comparison: &'a GuardComparison,
}

impl Atom<'_> {
    /// The answer where `lhs - rhs` is `margin` and not zero.
    fn beside_zero(&self, margin: f64) -> bool {
        match self.comparison.cmp {
            SelectComparison::Eq => false,
            SelectComparison::Gt | SelectComparison::Ge => margin > 0.0,
        }
    }
}

/// `lhs - rhs` and the larger of its sides.
#[derive(Clone, Copy)]
struct Margin {
    lhs: f64,
    rhs: f64,
}

impl Margin {
    fn value(self) -> f64 {
        self.lhs - self.rhs
    }

    fn size(self) -> f64 {
        self.lhs.abs().max(self.rhs.abs())
    }
}

/// A comparison that was within rounding of zero when an instant had been carried out.
#[derive(Clone)]
struct Unsettled {
    since: f64,
    state: Vec<f64>,
}

/// A firing with the values it read when it fired.
#[derive(Clone)]
struct Firing {
    decided: DecidedFiring,
    values: Option<Vec<f64>>,
}

/// What holds between two instants, and what an instant makes of it.
#[derive(Clone)]
struct World {
    state: Vec<f64>,
    /// Each comparison's answer.
    answers: Vec<bool>,
    /// Whether each rule's condition holds.
    holds: Vec<bool>,
    /// The firings whose events are still to come.
    pending: Vec<usize>,
    firings: Vec<Firing>,
    operations: Vec<InstantOperation>,
    unsettled: Vec<Option<Unsettled>>,
    /// The largest side each comparison has had.
    sizes: Vec<f64>,
}

/// Reads the rules' expressions on values.
struct Reader<'a> {
    plan: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    rules: &'a [CompiledCondition],
    atoms: Vec<Atom<'a>>,
    names: &'a [SemanticId],
    fixed: RefCell<Values>,
    random: Values,
    /// The relative and the absolute part of what the solve leaves undecided near zero.
    noise: (f64, f64),
    /// The subject's span, and the times at which its records act on the state.
    span: f64,
    acts: Vec<(f64, usize)>,
}

impl<'a> Reader<'a> {
    fn named(&self, state: &[f64]) -> Values {
        self.names
            .iter()
            .cloned()
            .zip(state.iter().map(|v| ForwardValue::constant(*v, 0)))
            .collect()
    }

    fn read(&self, expression: &Expression, named: &Values, time: f64) -> Result<f64> {
        let mut fixed = self.fixed.borrow_mut();
        fixed.insert(
            mantra_model::time_leaf_synthetic_id(),
            ForwardValue::constant(time, 0),
        );
        Ok(self
            .plan
            .evaluate_expression_with_state(expression, &fixed, &self.random, named)?
            .value)
    }

    fn finite(&self, value: f64, rule: usize, what: &str, time: f64) -> Result<f64> {
        if value.is_finite() {
            return Ok(value);
        }
        Err(MantraError::Numerical(format!(
            "subject {}: model event rule {}: {what} at {time} is {value} (issue #479)",
            self.subject.subject.0, self.rules[rule].id.0
        )))
    }

    fn margin(&self, atom: usize, named: &Values, time: f64) -> Result<Margin> {
        let atom = &self.atoms[atom];
        let side = |expression: &Expression| {
            self.finite(
                self.read(expression, named, time)?,
                atom.rule,
                "a side of its condition",
                time,
            )
        };
        Ok(Margin {
            lhs: side(&atom.comparison.lhs)?,
            rhs: side(&atom.comparison.rhs)?,
        })
    }

    fn margins(&self, state: &[f64], time: f64) -> Result<Vec<Margin>> {
        let named = self.named(state);
        (0..self.atoms.len())
            .map(|atom| self.margin(atom, &named, time))
            .collect()
    }

    /// The largest `lhs - rhs` that may be zero but for the solve's error.
    fn floor(&self, margin: Margin) -> f64 {
        self.noise.0 * margin.size() + self.noise.1
    }

    /// Two instants within this of each other are one.
    fn together(&self, time: f64) -> f64 {
        1e-10 * self.span + 1e-12 * time.abs()
    }

    /// Whether each rule's condition holds, from its comparisons' answers.
    fn holds(&self, answers: &[bool]) -> Vec<bool> {
        let mut at = 0;
        self.rules
            .iter()
            .map(|rule| {
                let rows: Vec<Vec<bool>> = rule
                    .when
                    .any
                    .iter()
                    .map(|clause| {
                        let row = answers[at..at + clause.all.len()].to_vec();
                        at += clause.all.len();
                        row
                    })
                    .collect();
                rule.when.outcome(&rows)
            })
            .collect()
    }

    /// Whether the other answer to `atom` alone would change its rule's condition.
    fn decisive(&self, answers: &[bool], atom: usize) -> bool {
        let mut other = answers.to_vec();
        other[atom] = !other[atom];
        let rule = self.atoms[atom].rule;
        self.holds(&other)[rule] != self.holds(answers)[rule]
    }

    fn values(&self, rule: usize, state: &[f64], time: f64) -> Result<Vec<f64>> {
        let named = self.named(state);
        self.rules[rule]
            .targets
            .iter()
            .map(|(_, expression)| {
                self.finite(
                    self.read(expression, &named, time)?,
                    rule,
                    "an amount it gives",
                    time,
                )
            })
            .collect()
    }

    fn fire(&self, world: &mut World, rule: usize, time: f64) -> Result<()> {
        let condition = &self.rules[rule];
        let named = self.named(&world.state);
        let delay = match &condition.delay {
            DelaySource::Literal { value } => *value,
            DelaySource::Individual { id } => {
                self.read(&Expression::Individual { id: id.clone() }, &named, time)?
            }
            DelaySource::Expression { expression } => self.read(expression, &named, time)?,
        };
        let delay = self.finite(delay, rule, "its delay", time)?;
        if delay < 0.0 {
            return Err(refuse(
                self.subject,
                &condition.id,
                format!("its delay at {time} is {delay}, and an event cannot come before its rule fires"),
            ));
        }
        let values = match condition.read {
            StateRead::AtTrigger => Some(self.values(rule, &world.state, time)?),
            StateRead::BeforeApplication => None,
        };
        let firing = world.firings.len();
        world.firings.push(Firing {
            decided: DecidedFiring {
                rule,
                fired_at: time,
                due: time + delay,
                cancelled: false,
                given: None,
            },
            values,
        });
        world.pending.push(firing);
        world.operations.push(InstantOperation::Fire { firing });
        Ok(())
    }

    /// The firings that may be applied next of those `due`: the ones of the highest precedence,
    /// and any that declares none, whose place among the others the model leaves open.
    fn next_of(&self, world: &World, due: &[usize], time: f64) -> Result<Vec<usize>> {
        let named = self.named(&world.state);
        let precedences = due
            .iter()
            .map(|&firing| {
                let rule = world.firings[firing].decided.rule;
                self.rules[rule]
                    .precedence
                    .as_ref()
                    .map(|expression| {
                        self.finite(
                            self.read(expression, &named, time)?,
                            rule,
                            "its precedence",
                            time,
                        )
                    })
                    .transpose()
            })
            .collect::<Result<Vec<Option<f64>>>>()?;
        let highest = precedences
            .iter()
            .flatten()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        Ok(due
            .iter()
            .zip(&precedences)
            .filter(|(_, precedence)| precedence.is_none_or(|p| p == highest))
            .map(|(&firing, _)| firing)
            .collect())
    }

    /// Gives `firing`'s compartments their amounts, and reads again every comparison they move.
    fn apply(&self, world: &mut World, firing: usize, time: f64) -> Result<()> {
        let rule = world.firings[firing].decided.rule;
        let values = match &world.firings[firing].values {
            Some(values) => values.clone(),
            None => self.values(rule, &world.state, time)?,
        };
        let before = self.margins(&world.state, time)?;
        for ((index, _), value) in self.rules[rule].targets.iter().zip(&values) {
            world.state[*index] = *value;
        }
        let after = self.margins(&world.state, time)?;
        let mut undecided = Vec::new();
        for (atom, (old, new)) in before.iter().zip(&after).enumerate() {
            if old.lhs.to_bits() == new.lhs.to_bits() && old.rhs.to_bits() == new.rhs.to_bits() {
                continue;
            }
            world.answers[atom] = self.atoms[atom].comparison.holds(new.lhs, new.rhs);
            if new.value() != 0.0 && new.value().abs() <= self.floor(*new) {
                undecided.push((atom, *new));
            }
        }
        for (atom, margin) in undecided {
            if self.decisive(&world.answers, atom) {
                return Err(refuse(
                    self.subject,
                    &self.rules[self.atoms[atom].rule].id,
                    format!(
                        "at {time} rule {} gives an amount after which its condition compares {} \
                         with {}, which the solve does not tell apart",
                        self.rules[rule].id.0, margin.lhs, margin.rhs
                    ),
                ));
            }
        }
        world.firings[firing].decided.given = Some(values);
        world.pending.retain(|other| *other != firing);
        world.operations.push(InstantOperation::Apply { firing });
        Ok(())
    }

    /// Fires what has turned true and drops what has turned false; the firings due at `time`.
    fn turn(&self, world: &mut World, time: f64) -> Result<Vec<usize>> {
        let now = self.holds(&world.answers);
        for (rule, &holds) in now.iter().enumerate() {
            if holds && !world.holds[rule] {
                self.fire(world, rule, time)?;
            }
        }
        world.holds = now;
        self.cancel(world);
        let until = time + self.together(time);
        Ok(world
            .pending
            .iter()
            .copied()
            .filter(|&firing| world.firings[firing].decided.due <= until)
            .collect())
    }

    /// Drops the events still to come whose condition no longer holds and need it to.
    fn cancel(&self, world: &mut World) {
        let World {
            pending,
            firings,
            holds,
            ..
        } = world;
        pending.retain(|&firing| {
            let decided = &mut firings[firing].decided;
            let kept = self.rules[decided.rule].persistent || holds[decided.rule];
            decided.cancelled |= !kept;
            kept
        });
    }

    /// Carries out everything due at `time`, one event at a time.
    fn settle(&self, world: &mut World, time: f64) -> Result<()> {
        let mut seen: BTreeMap<Vec<u64>, Outcome> = BTreeMap::new();
        let mut steps = 0;
        loop {
            let due = self.turn(world, time)?;
            if due.is_empty() {
                return Ok(());
            }
            steps += 1;
            if steps > MAX_INSTANTS {
                let rule = world.firings[due[0]].decided.rule;
                return Err(refuse(
                    self.subject,
                    &self.rules[rule].id,
                    format!(
                        "the rules set each other off more than {MAX_INSTANTS} times at {time}"
                    ),
                ));
            }
            let next = self.next_of(world, &due, time)?;
            if next.len() > 1 {
                self.order_is_free(world, &next, time, &mut seen)?;
            }
            self.apply(world, next[0], time)?;
        }
    }

    /// Refuses events due together whose order the model leaves open and that do not give the
    /// same result in every order: here, and as functions of the amounts and the parameters.
    fn order_is_free(
        &self,
        world: &World,
        next: &[usize],
        time: f64,
        seen: &mut BTreeMap<Vec<u64>, Outcome>,
    ) -> Result<()> {
        let open = |a: usize, b: usize| {
            let id = |firing: usize| &self.rules[world.firings[firing].decided.rule].id;
            refuse(
                self.subject,
                id(a),
                format!(
                    "its event and one of rule {} are due together at {time}, no `precedence` \
                     orders them, and the result depends on which comes first",
                    id(b).0
                ),
            )
        };
        for (k, &a) in next.iter().enumerate() {
            for &b in &next[k + 1..] {
                if !self.always_commute(world, a, b, time)? {
                    return Err(open(a, b));
                }
            }
        }
        let mut first: Option<Outcome> = None;
        for &firing in next {
            let mut one = world.clone();
            self.apply(&mut one, firing, time)?;
            let outcome = self.outcome(one, time, seen)?;
            match &first {
                None => first = Some(outcome),
                Some(known) if known.same(&outcome) => {}
                Some(_) => return Err(open(next[0], firing)),
            }
        }
        Ok(())
    }

    /// Where `world` ends once nothing more is due at `time`, refused where that depends on an
    /// order the model leaves open.
    fn outcome(
        &self,
        mut world: World,
        time: f64,
        seen: &mut BTreeMap<Vec<u64>, Outcome>,
    ) -> Result<Outcome> {
        let due = self.turn(&mut world, time)?;
        if due.is_empty() {
            return Ok(Outcome::of(&world));
        }
        let key = Outcome::of(&world).key();
        if let Some(known) = seen.get(&key) {
            return Ok(known.clone());
        }
        if seen.len() >= MAX_ORDERS {
            let rule = world.firings[due[0]].decided.rule;
            return Err(refuse(
                self.subject,
                &self.rules[rule].id,
                format!(
                    "too many events are due together at {time} in no declared order to show that \
                     the order does not matter; declare a `precedence`"
                ),
            ));
        }
        let next = self.next_of(&world, &due, time)?;
        let result = if next.len() > 1 {
            self.order_is_free(&world, &next, time, seen)?;
            self.apply(&mut world, next[0], time)?;
            self.outcome(world, time, seen)?
        } else {
            self.apply(&mut world, next[0], time)?;
            self.outcome(world, time, seen)?
        };
        seen.insert(key, result.clone());
        Ok(result)
    }

    /// Whether two events give the same amounts in either order at amounts and parameters near
    /// these ones too: equal here alone, they would differ in their derivatives.
    fn always_commute(&self, world: &World, a: usize, b: usize, time: f64) -> Result<bool> {
        let nudge = |k: usize| 1e-3 * (1.0 + 0.618_033_988_749_895 * k as f64).fract() + 1e-3;
        let state: Vec<f64> = world
            .state
            .iter()
            .enumerate()
            .map(|(k, v)| v + nudge(k) * (1.0 + v.abs()))
            .collect();
        let kept = self.fixed.borrow().clone();
        for (k, value) in self.fixed.borrow_mut().values_mut().enumerate() {
            value.value *= 1.0 + nudge(k);
        }
        let run = |order: [usize; 2]| -> Result<Vec<f64>> {
            let mut state = state.clone();
            for firing in order {
                let firing = &world.firings[firing];
                let rule = firing.decided.rule;
                let values = match &firing.values {
                    // Read when the rule fired: two of them move alike only where they are the
                    // same expression read at the same instant.
                    Some(values) => values
                        .iter()
                        .zip(&self.rules[rule].targets)
                        .map(|(value, (_, expression))| {
                            let text = serde_json::to_string(expression).unwrap_or_default();
                            let mark = text
                                .bytes()
                                .fold(firing.decided.fired_at.to_bits(), |h, b| {
                                    h.wrapping_mul(1_099_511_628_211) ^ u64::from(b)
                                });
                            value + nudge((mark % 9_973) as usize) * (1.0 + value.abs())
                        })
                        .collect(),
                    None => self.values(rule, &state, time)?,
                };
                for ((index, _), value) in self.rules[rule].targets.iter().zip(values) {
                    state[*index] = value;
                }
            }
            Ok(state)
        };
        let both = run([a, b]).and_then(|one| Ok((one, run([b, a])?)));
        *self.fixed.borrow_mut() = kept;
        let (one, other) = both?;
        Ok(one.iter().zip(&other).all(|(x, y)| close(*x, *y)))
    }

    /// Marks the comparisons that are within rounding of zero as `time` leaves them: those of
    /// `turned`, which are zero there, and any other whose sides are equal but for rounding.
    fn unsettle(&self, world: &mut World, time: f64, turned: &[usize]) -> Result<()> {
        let margins = self.margins(&world.state, time)?;
        for (atom, margin) in margins.iter().enumerate() {
            let near = margin.value().abs() <= self.floor(*margin);
            world.unsettled[atom] = (near || turned.contains(&atom)).then(|| Unsettled {
                since: time,
                state: world.state.clone(),
            });
            // A comparison an event has just moved off zero is as it was read there.
            if turned.contains(&atom) && !near {
                world.unsettled[atom] = None;
            }
            world.sizes[atom] = world.sizes[atom].max(margin.size());
        }
        Ok(())
    }

    /// The record that acts on the state at `time`, if one does.
    fn act_at(&self, time: f64, within: f64) -> Option<usize> {
        self.acts
            .iter()
            .find(|(at, _)| (at - time).abs() <= within)
            .map(|(_, row)| *row)
    }
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
}

/// What an instant comes to, whatever the order it was reached in.
#[derive(Clone)]
struct Outcome {
    state: Vec<f64>,
    answers: Vec<bool>,
    holds: Vec<bool>,
    /// The events still to come, by rule, due time and values.
    pending: Vec<(usize, f64, Vec<f64>)>,
    fired: usize,
}

impl Outcome {
    fn of(world: &World) -> Self {
        let mut pending: Vec<(usize, f64, Vec<f64>)> = world
            .pending
            .iter()
            .map(|&firing| {
                let firing = &world.firings[firing];
                (
                    firing.decided.rule,
                    firing.decided.due,
                    firing.values.clone().unwrap_or_default(),
                )
            })
            .collect();
        pending.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        Self {
            state: world.state.clone(),
            answers: world.answers.clone(),
            holds: world.holds.clone(),
            pending,
            fired: world.firings.len(),
        }
    }

    fn same(&self, other: &Self) -> bool {
        let alike = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| close(*x, *y))
        };
        alike(&self.state, &other.state)
            && self.answers == other.answers
            && self.holds == other.holds
            && self.fired == other.fired
            && self.pending.len() == other.pending.len()
            && self
                .pending
                .iter()
                .zip(&other.pending)
                .all(|(a, b)| a.0 == b.0 && close(a.1, b.1) && alike(&a.2, &b.2))
    }

    fn key(&self) -> Vec<u64> {
        let mut key: Vec<u64> = self.state.iter().map(|v| v.to_bits()).collect();
        key.extend(
            self.answers
                .iter()
                .chain(&self.holds)
                .map(|b| u64::from(*b)),
        );
        key.push(self.fired as u64);
        for (rule, due, values) in &self.pending {
            key.push(*rule as u64);
            key.push(due.to_bits());
            key.extend(values.iter().map(|v| v.to_bits()));
        }
        key
    }
}

/// The next instant a round found, with the world it leaves.
struct Found {
    instant: DecidedInstant,
    world: World,
}

/// Follows the conditions along one round's solve, from the last instant known.
struct Watch<'r, 'a> {
    reader: &'r Reader<'a>,
    /// The last instant known, and the world it left.
    from: f64,
    start: &'r World,
    /// The world at each point the solve has passed: a solver that steps back steps again from it.
    passed: Vec<(f64, World)>,
    found: Option<Found>,
    error: Option<MantraError>,
}

/// What a step shows of one comparison.
enum Turn {
    /// It changes its answer; `state` where it is known from before the step.
    To {
        answer: bool,
        rate: Option<f64>,
        state: Option<Vec<f64>>,
    },
    Touch,
}

impl Watch<'_, '_> {
    fn world_at(&mut self, time: f64) -> World {
        while self.passed.last().is_some_and(|(at, _)| *at > time) {
            self.passed.pop();
        }
        self.passed
            .last()
            .map_or_else(|| self.start.clone(), |(_, world)| world.clone())
    }

    fn try_begin(&mut self, time: f64, state: &[f64]) -> Result<()> {
        let mut world = self.world_at(time);
        if let Some(row) = self.reader.act_at(time, 0.0) {
            let margins = self.reader.margins(state, time)?;
            for (atom, margin) in margins.iter().enumerate() {
                let near = margin.value().abs() <= self.reader.floor(*margin);
                if near && margin.value() != 0.0 {
                    continue;
                }
                world.answers[atom] = self.reader.atoms[atom]
                    .comparison
                    .holds(margin.lhs, margin.rhs);
                world.unsettled[atom] = near.then(|| Unsettled {
                    since: time,
                    state: state.to_vec(),
                });
            }
            let now = self.reader.holds(&world.answers);
            if let Some(rule) = (0..now.len()).find(|&rule| now[rule] != world.holds[rule]) {
                return Err(refuse(
                    self.reader.subject,
                    &self.reader.rules[rule].id,
                    format!(
                        "the dose or reset at source row {row} (time {time}) turns its condition: \
                         a condition is turned by the flow, the time or another rule's event"
                    ),
                ));
            }
        }
        self.passed.push((time, world));
        Ok(())
    }

    /// What `atom` does over the samples of a step.
    #[allow(clippy::too_many_arguments)]
    fn turns(
        &self,
        world: &mut World,
        atom: usize,
        times: &[f64],
        margins: &[Vec<Margin>],
        at: &mut dyn FnMut(f64) -> Result<Vec<f64>>,
        turns: &mut Vec<(f64, usize, Turn)>,
    ) -> Result<()> {
        let reader = self.reader;
        let mut first = 0;
        if let Some(unsettled) = world.unsettled[atom].clone() {
            let left = (0..times.len()).find(|&j| {
                let margin = margins[j][atom];
                margin.value().abs() > reader.floor(margin)
            });
            let Some(j) = left else {
                return Ok(());
            };
            world.unsettled[atom] = None;
            let answer = reader.atoms[atom].beside_zero(margins[j][atom].value());
            if answer != world.answers[atom] {
                turns.push((
                    unsettled.since,
                    atom,
                    Turn::To {
                        answer,
                        rate: None,
                        state: Some(unsettled.state),
                    },
                ));
            }
            first = j;
        }
        if times.len() - first < 2 {
            return Ok(());
        }
        let values: Vec<f64> = margins[first..].iter().map(|m| m[atom].value()).collect();
        let largest = values
            .iter()
            .map(|v| v.abs())
            .fold(world.sizes[atom], f64::max);
        let mut along = |time: f64| -> Result<f64> {
            let state = at(time)?;
            Ok(reader.margin(atom, &reader.named(&state), time)?.value())
        };
        let width = times[times.len() - 1] - times[first];
        for event in scan_level(&times[first..], &values, &mut along, TOUCH * largest, width)? {
            let turn = match event.kind {
                LevelEventKind::Cross { upward, rate } => {
                    let answer = reader.atoms[atom].beside_zero(if upward { 1.0 } else { -1.0 });
                    Turn::To {
                        answer,
                        rate: Some(rate),
                        state: None,
                    }
                }
                LevelEventKind::Touch => Turn::Touch,
            };
            turns.push((event.time, atom, turn));
        }
        Ok(())
    }

    fn try_step(
        &mut self,
        start: f64,
        end: f64,
        at: &mut dyn FnMut(f64) -> Result<Vec<f64>>,
    ) -> Result<()> {
        if end.partial_cmp(&start) != Some(std::cmp::Ordering::Greater) {
            return Ok(());
        }
        let reader = self.reader;
        let mut world = self.world_at(start);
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
        let mut margins = Vec::with_capacity(times.len());
        for &time in &times {
            margins.push(reader.margins(&at(time)?, time)?);
        }
        let mut turns: Vec<(f64, usize, Turn)> = Vec::new();
        for atom in 0..reader.atoms.len() {
            self.turns(&mut world, atom, &times, &margins, at, &mut turns)?;
            world.sizes[atom] = margins
                .iter()
                .map(|m| m[atom].size())
                .fold(world.sizes[atom], f64::max);
        }
        turns.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut turns = turns.into_iter().peekable();
        loop {
            // The next thing to happen: a comparison turns, or an event is due.
            let due = world
                .pending
                .iter()
                .map(|&firing| world.firings[firing].decided.due)
                .fold(f64::INFINITY, f64::min);
            let turn = turns.peek().map_or(f64::INFINITY, |turn| turn.0);
            let next = due.min(turn);
            if next > end {
                break;
            }
            let until = next + reader.together(next);
            let mut turned: Vec<usize> = Vec::new();
            let mut state: Option<Vec<f64>> = None;
            let mut slow: Option<usize> = None;
            let answers = world.answers.clone();
            while let Some((_, atom, turn)) = turns.next_if(|turn| turn.0 <= until) {
                match turn {
                    Turn::Touch => {
                        if reader.decisive(&world.answers, atom) {
                            return Err(refuse(
                                reader.subject,
                                &reader.rules[reader.atoms[atom].rule].id,
                                format!(
                                    "a comparison of its condition reaches equality at about \
                                     {next} and turns back: whether it turns the condition is not \
                                     decided by the solve"
                                ),
                            ));
                        }
                    }
                    Turn::To {
                        answer,
                        rate,
                        state: known,
                    } => {
                        let equality = reader.atoms[atom].comparison.cmp == SelectComparison::Eq;
                        if equality && rate.is_some() {
                            if reader.decisive(&world.answers, atom) {
                                return Err(refuse(
                                    reader.subject,
                                    &reader.rules[reader.atoms[atom].rule].id,
                                    format!(
                                        "its condition tests the equality of two sides that cross \
                                         at {next}, which holds for no length of time"
                                    ),
                                ));
                            }
                            continue;
                        }
                        if rate.is_some_and(|rate| {
                            rate.is_nan()
                                || rate.abs() * reader.span <= TANGENTIAL * world.sizes[atom]
                        }) {
                            slow = Some(atom);
                        }
                        state = known.or(state);
                        world.answers[atom] = answer;
                        turned.push(atom);
                    }
                }
            }
            let now = reader.holds(&world.answers);
            let fires = |rule: usize| now[rule] && !world.holds[rule];
            if let Some(atom) = slow {
                let rule = reader.atoms[atom].rule;
                if now[rule] != world.holds[rule] {
                    return Err(refuse(
                        reader.subject,
                        &reader.rules[rule].id,
                        format!(
                            "a comparison of its condition turns at {next} at almost no rate: that \
                             instant does not move smoothly with the parameters"
                        ),
                    ));
                }
            }
            let coming: Vec<usize> = world
                .pending
                .iter()
                .copied()
                .filter(|&firing| {
                    let decided = &world.firings[firing].decided;
                    decided.due <= until
                        && (reader.rules[decided.rule].persistent || now[decided.rule])
                })
                .collect();
            if coming.is_empty() && !(0..now.len()).any(fires) {
                world.holds = now;
                reader.cancel(&mut world);
                continue;
            }
            // An instant. It takes the time of the event that is due or of a record it falls on.
            let sources: Vec<InstantSource> = turned
                .iter()
                .filter(|&&atom| {
                    answers[atom] != world.answers[atom] && fires(reader.atoms[atom].rule)
                })
                .map(|&atom| InstantSource::Turn {
                    rule: reader.atoms[atom].rule,
                    clause: reader.atoms[atom].clause,
                    comparison: reader.atoms[atom].position,
                })
                .chain(coming.iter().map(|&firing| InstantSource::Delay { firing }))
                .collect();
            let exact = coming
                .first()
                .map(|&firing| world.firings[firing].decided.due)
                .unwrap_or(next);
            let time = reader
                .subject
                .events
                .iter()
                .map(|record| record.time)
                .find(|time| (time - exact).abs() <= reader.together(exact))
                .unwrap_or(exact)
                .max(self.from);
            if let Some(row) = reader.act_at(time, reader.together(time)) {
                let rule = match sources.first() {
                    Some(InstantSource::Turn { rule, .. }) => *rule,
                    Some(InstantSource::Delay { firing }) => world.firings[*firing].decided.rule,
                    _ => 0,
                };
                return Err(refuse(
                    reader.subject,
                    &reader.rules[rule].id,
                    format!(
                        "it acts at {time}, where the dose or reset at source row {row} does: \
                         which comes first is not declared"
                    ),
                ));
            }
            world.state = match state {
                Some(state) => state,
                None => at(time.clamp(start, end))?,
            };
            world.operations.clear();
            reader.settle(&mut world, time)?;
            let operations = std::mem::take(&mut world.operations);
            reader.unsettle(&mut world, time, &turned)?;
            self.found = Some(Found {
                instant: DecidedInstant {
                    time,
                    sources,
                    operations,
                },
                world,
            });
            return Ok(());
        }
        // Every comparison was followed: what it answers is what the step's end shows.
        for (atom, margin) in margins[margins.len() - 1].iter().enumerate() {
            if world.unsettled[atom].is_none()
                && margin.value().abs() > reader.floor(*margin)
                && reader.atoms[atom].beside_zero(margin.value()) != world.answers[atom]
            {
                return Err(MantraError::Numerical(format!(
                    "subject {}: model event rule {}: a comparison of its condition turned between \
                     {start} and {end} and the solve did not show where (issue #479)",
                    reader.subject.subject.0, reader.rules[reader.atoms[atom].rule].id.0
                )));
            }
        }
        self.passed.push((end, world));
        Ok(())
    }

    fn over(&self) -> bool {
        self.found.is_some() || self.error.is_some()
    }
}

impl DenseStep for Watch<'_, '_> {
    fn begin(&mut self, time: f64, state: &[f64]) {
        if time < self.from || self.over() {
            return;
        }
        if let Err(error) = self.try_begin(time, state) {
            self.error = Some(error);
        }
    }

    fn step(
        &mut self,
        start: f64,
        end: f64,
        at: &mut dyn FnMut(f64) -> Result<Vec<f64>>,
    ) -> Result<()> {
        if start < self.from {
            return Ok(());
        }
        if !self.over() {
            if let Err(error) = self.try_step(start, end, at) {
                self.error = Some(error);
            }
        }
        if self.over() {
            return Err(MantraError::Numerical(
                "the round found its instant (issue #479)".into(),
            ));
        }
        Ok(())
    }
}

/// The decision pass of one subject.
fn decide(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: Values,
    random: Values,
    solver: GenericOdeSolverPolicy,
) -> Result<ConditionDecisions> {
    let rules = &plan.model_events.conditions;
    crate::initial_state::refuse_equilibrated_start(subject, "a rule triggered by a condition")?;
    for rule in rules {
        if let Some(id) = rule
            .covariates
            .iter()
            .find(|id| plan.series_backed_covariates.contains_key(*id))
        {
            return Err(refuse(
                subject,
                &rule.id,
                format!(
                    "it reads covariate {}, which changes within the subject",
                    id.0
                ),
            ));
        }
    }
    let mantra_model::CompiledComponent::GenericOde(ode) = &plan.kernel else {
        unreachable!("a condition's events run on a generic_ode (compile)")
    };
    // The instants are stops of the solve that carries them, so they are found to a tolerance
    // well inside the caller's.
    let solver = {
        let mut tight = solver;
        tight.tolerances.rtol = tight.tolerances.rtol.min(1e-10);
        tight.tolerances.atol = tight.tolerances.atol.min(1e-13);
        tight
    };
    let start = subject.state_start();
    let last = subject
        .events
        .iter()
        .filter(|record| !matches!(record.event, EventKind::AnalysisProbe { .. }))
        .map(|record| record.time)
        .fold(f64::NEG_INFINITY, f64::max);
    if last.is_nan() || last < start {
        return Ok(ConditionDecisions::default());
    }
    let atoms: Vec<Atom<'_>> = rules
        .iter()
        .enumerate()
        .flat_map(|(rule, condition)| {
            condition
                .when
                .any
                .iter()
                .enumerate()
                .flat_map(move |(clause, group)| {
                    group
                        .all
                        .iter()
                        .enumerate()
                        .map(move |(position, comparison)| Atom {
                            rule,
                            clause,
                            position,
                            comparison,
                        })
                })
        })
        .collect();
    let reader = Reader {
        plan,
        subject,
        rules,
        names: &ode.compartments,
        noise: (
            (100.0 * solver.tolerances.rtol).max(1e-9),
            100.0 * solver.tolerances.atol,
        ),
        span: last - start,
        acts: subject
            .events
            .iter()
            .filter(|record| acts(&record.event))
            .map(|record| (record.time, record.source_row))
            .collect(),
        fixed: RefCell::new(fixed.clone()),
        random: random.clone(),
        atoms,
    };
    // The state start: the declared amounts, and each condition against its `initial_value`.
    let initial = plan.initial_state_forward(&fixed, &random, 0, start)?;
    let state: Vec<f64> = (0..ode.compartments.len())
        .map(|index| crate::initial_state::amount_or_zero(&initial, index, 0).value)
        .collect();
    let margins = reader.margins(&state, start)?;
    let mut world = World {
        answers: reader
            .atoms
            .iter()
            .zip(&margins)
            .map(|(atom, margin)| atom.comparison.holds(margin.lhs, margin.rhs))
            .collect(),
        holds: rules.iter().map(|rule| rule.initial_value).collect(),
        pending: Vec::new(),
        firings: Vec::new(),
        operations: Vec::new(),
        unsettled: vec![None; reader.atoms.len()],
        sizes: vec![0.0; reader.atoms.len()],
        state,
    };
    let mut instants: Vec<DecidedInstant> = Vec::new();
    reader.settle(&mut world, start)?;
    let operations = std::mem::take(&mut world.operations);
    if !operations.is_empty() {
        if let Some(row) = reader.act_at(start, 0.0) {
            return Err(refuse(
                subject,
                &rules[world.firings[0].decided.rule].id,
                format!(
                    "it fires at the state start, where the dose or reset at source row {row} \
                     acts: which comes first is not declared"
                ),
            ));
        }
        instants.push(DecidedInstant {
            time: start,
            sources: vec![InstantSource::Start],
            operations,
        });
    }
    reader.unsettle(&mut world, start, &[])?;
    let lean = lean_subject(plan, subject);
    let mut nested = plan.clone();
    let mut from = start;
    loop {
        if reader.span <= 0.0 {
            break;
        }
        if instants.len() > MAX_INSTANTS {
            return Err(MantraError::Unsupported(format!(
                "subject {}: the rules triggered by conditions act at more than {MAX_INSTANTS} \
                 instants, the last at {from} (issue #479)",
                subject.subject.0
            )));
        }
        nested.model_events.condition_decisions = Some(ConditionDecisions {
            instants: instants.clone(),
            firings: world.firings.iter().map(|f| f.decided.clone()).collect(),
        });
        let mut watch = Watch {
            reader: &reader,
            from,
            start: &world,
            passed: Vec::new(),
            found: None,
            error: None,
        };
        let solved = crate::ode::simulate_subject_ode_forward_integrating_watched(
            &nested, &lean, &fixed, &random, solver, &mut watch,
        );
        if let Some(error) = watch.error {
            return Err(error);
        }
        let Some(found) = watch.found else {
            solved?;
            if let Some((_, end)) = watch.passed.pop() {
                refuse_unresolved(&reader, &end, last)?;
                world = end;
            }
            break;
        };
        from = found.instant.time;
        instants.push(found.instant);
        world = found.world;
    }
    Ok(ConditionDecisions {
        instants,
        firings: world.firings.into_iter().map(|f| f.decided).collect(),
    })
}

/// Refuses a comparison whose two sides stayed within the solver's absolute tolerance of each
/// other although they are not that small a number to the model: what it answers was never seen.
fn refuse_unresolved(reader: &Reader<'_>, end: &World, last: f64) -> Result<()> {
    for (atom, unsettled) in end.unsettled.iter().enumerate() {
        let size = end.sizes[atom];
        if unsettled.is_none() || size == 0.0 || size * 1e-3 > reader.noise.1 {
            continue;
        }
        return Err(refuse(
            reader.subject,
            &reader.rules[reader.atoms[atom].rule].id,
            format!(
                "its condition compares numbers no larger than {size} up to {last}, which the \
                 solver's absolute tolerance does not resolve; tighten it (`--generic-ode-atol`)"
            ),
        ));
    }
    Ok(())
}

/// Whether a record changes the state by itself.
fn acts(event: &EventKind) -> bool {
    matches!(
        event,
        EventKind::Dose { .. }
            | EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. }
            | EventKind::Reset { .. }
    )
}

/// The trace of what was decided: the events in the order they were applied, then those cancelled
/// and those due after the last record.
pub(crate) fn report(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    decided: &ConditionDecisions,
) -> Vec<GeneratedEventRecord> {
    let mut order: Vec<(usize, f64)> = decided
        .instants
        .iter()
        .flat_map(|instant| {
            instant
                .operations
                .iter()
                .filter_map(|operation| match operation {
                    InstantOperation::Apply { firing } => Some((*firing, instant.time)),
                    InstantOperation::Fire { .. } => None,
                })
        })
        .collect();
    order.extend(
        decided
            .firings
            .iter()
            .enumerate()
            .filter(|(_, firing)| firing.given.is_none())
            .map(|(index, firing)| (index, firing.due)),
    );
    let names = plan.kernel.compartment_names();
    order
        .into_iter()
        .enumerate()
        .map(|(rank, (index, time))| {
            let firing = &decided.firings[index];
            let rule = &plan.model_events.conditions[firing.rule];
            let earlier = decided.firings[..index]
                .iter()
                .filter(|other| other.rule == firing.rule)
                .count();
            GeneratedEventRecord {
                subject: subject.subject.0.clone(),
                time,
                kind: "assign".into(),
                rule: rule.id.0.clone(),
                ordinal: 1,
                firing: earlier as u32 + 1,
                rank,
                priority: 0,
                trigger: TriggerIdentity {
                    kind: "condition".into(),
                    source_row: None,
                    time: firing.fired_at,
                    parent: None,
                },
                status: match (&firing.given, firing.cancelled) {
                    (Some(_), _) => GeneratedStatus::Applied,
                    (None, true) => GeneratedStatus::Cancelled,
                    (None, false) => GeneratedStatus::BeyondHorizon,
                },
                time_gradient: Vec::new(),
                time_located: true,
                administration: None,
                amount: None,
                bioavailability: None,
                compartment: None,
                compartments: None,
                register: None,
                value: None,
                state_read: None,
                assigned: firing.given.as_ref().map(|values| {
                    rule.targets
                        .iter()
                        .zip(values)
                        .map(|((target, _), value)| (names[*target].clone(), *value))
                        .collect()
                }),
            }
        })
        .collect()
}

/// A firing as a solve at some derivative order carried it out.
#[derive(Debug, Clone)]
struct Fired<T> {
    due: T,
    values: Option<Vec<T>>,
}

/// The decided instants as stops of a solve of any derivative order.
#[derive(Debug, Clone)]
pub(crate) struct ConditionStops<T> {
    pub(crate) decided: ConditionDecisions,
    fired: Vec<RefCell<Option<Fired<T>>>>,
    /// The records that read the state, by time and source row.
    observed: Vec<(f64, usize)>,
}

impl<T: DualNumber> ConditionStops<T> {
    pub(crate) fn new(decided: ConditionDecisions, subject: &SubjectEvents) -> Self {
        Self {
            fired: decided.firings.iter().map(|_| RefCell::new(None)).collect(),
            observed: subject
                .events
                .iter()
                .filter(|record| crate::ode::is_observation_like(&record.event))
                .map(|record| (record.time, record.source_row))
                .collect(),
            decided,
        }
    }

    /// The record that reads the state at `time`, if one does.
    pub(crate) fn observed_at(&self, time: f64) -> Option<usize> {
        self.observed
            .iter()
            .find(|(at, _)| *at == time)
            .map(|(_, row)| *row)
    }

    /// The instants whose state a later instant depends on: where a rule fires whose event comes
    /// after a delay.
    pub(crate) fn read_later(&self) -> Vec<f64> {
        self.decided
            .instants
            .iter()
            .filter(|instant| {
                instant.operations.iter().any(|operation| match operation {
                    InstantOperation::Fire { firing } => {
                        let firing = &self.decided.firings[*firing];
                        firing.given.is_some() && firing.due > instant.time
                    }
                    InstantOperation::Apply { .. } => false,
                })
            })
            .map(|instant| instant.time)
            .collect()
    }

    /// When `firing`'s event is due, with its derivatives.
    pub(crate) fn due(&self, firing: usize) -> Result<T> {
        self.fired[firing]
            .borrow()
            .as_ref()
            .map(|fired| fired.due.clone())
            .ok_or_else(|| {
                MantraError::Numerical(
                    "an event follows a rule the solve had not reached (issue #479)".into(),
                )
            })
    }

    /// The state instant `index` leaves of `state`, at `time` with its derivatives.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn carry_out(
        &self,
        plan: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        names: &[SemanticId],
        index: usize,
        time: &T,
        state: &[T],
    ) -> Result<Vec<T>> {
        let mut state = state.to_vec();
        let mut fixed = fixed.clone();
        fixed.insert(mantra_model::time_leaf_synthetic_id(), time.clone());
        let read = |expression: &Expression, state: &[T]| {
            let named = names.iter().cloned().zip(state.iter().cloned()).collect();
            plan.evaluate_expression_with_state(expression, &fixed, random, &named)
        };
        for operation in &self.decided.instants[index].operations {
            match *operation {
                InstantOperation::Fire { firing } => {
                    let rule = &plan.model_events.conditions[self.decided.firings[firing].rule];
                    let delay = match &rule.delay {
                        DelaySource::Literal { value } => T::constant(*value, time.dimension()),
                        DelaySource::Individual { id } => {
                            read(&Expression::Individual { id: id.clone() }, &state)?
                        }
                        DelaySource::Expression { expression } => read(expression, &state)?,
                    };
                    let values = match rule.read {
                        StateRead::AtTrigger => Some(
                            rule.targets
                                .iter()
                                .map(|(_, expression)| read(expression, &state))
                                .collect::<Result<Vec<T>>>()?,
                        ),
                        StateRead::BeforeApplication => None,
                    };
                    *self.fired[firing].borrow_mut() = Some(Fired {
                        due: time.add(&delay),
                        values,
                    });
                }
                InstantOperation::Apply { firing } => {
                    let rule = &plan.model_events.conditions[self.decided.firings[firing].rule];
                    let kept = self.fired[firing]
                        .borrow()
                        .as_ref()
                        .and_then(|fired| fired.values.clone());
                    let values = match kept {
                        Some(values) => values,
                        None => rule
                            .targets
                            .iter()
                            .map(|(_, expression)| read(expression, &state))
                            .collect::<Result<Vec<T>>>()?,
                    };
                    for ((target, _), value) in rule.targets.iter().zip(values) {
                        state[*target] = value;
                    }
                }
            }
        }
        Ok(state)
    }
}
