//! Independent reference for model-triggered events (issue #194): the schedule a rule list
//! generates, and the state and timing derivatives of a first-order decay under it, in closed form.
//!
//! It shares only the declaration types (`mantra_model::model_events::ModelEventRule` and the
//! values it carries) with the engine. The expansion of triggers and delays, the total order, the
//! tie rules and the solution are written here from the contract in `docs/model-events.md`: the
//! engine's schedule resolver, its breakpoint queue and its flow composition are never called.
//!
//! The solved model is `dA/dt = -k A` with one compartment, an optional starting amount, dose
//! actions that add to `A` and reset actions that return it to the starting amount. Its solution
//! after a sorted list of actions is a sum of decaying terms, so the derivative of the state with
//! respect to a parameter that moves an event time `tau` is `k a exp(-k (t - tau)) tau'` for each
//! surviving dose `a`, and the second is `k^2 a exp(-k (t - tau)) tau'^2 + k a exp(-k (t - tau))
//! tau''`.

use std::collections::BTreeMap;

use mantra_model::clocks::TimeAnchor;
use mantra_model::model_events::{
    DelaySource, EventValueSource, ModelEventAction, ModelEventRule, ModelEventTrigger,
    RecordSelect, RecordSelectName, RuleLifecycle,
};

/// A time with its first two derivatives with respect to one parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Jet {
    pub value: f64,
    pub d1: f64,
    pub d2: f64,
}

impl Jet {
    pub fn constant(value: f64) -> Self {
        Self {
            value,
            d1: 0.0,
            d2: 0.0,
        }
    }

    fn plus(self, other: Self) -> Self {
        Self {
            value: self.value + other.value,
            d1: self.d1 + other.d1,
            d2: self.d2 + other.d2,
        }
    }

    fn times(self, factor: f64) -> Self {
        Self {
            value: self.value * factor,
            d1: self.d1 * factor,
            d2: self.d2 * factor,
        }
    }
}

/// What the caller supplies besides the rules: the instants each record anchor matches, the
/// individual parameters' values as jets, and the subject's supplied record times.
pub struct Inputs<'a> {
    pub state_start: f64,
    /// For each anchor a rule names (by index into `anchors`), the matching instants in the order
    /// a positional selection counts them.
    pub anchors: &'a dyn Fn(&TimeAnchor) -> Vec<f64>,
    pub individual: &'a dyn Fn(&str) -> Jet,
    /// Every supplied record's time (observations, doses, resets, markers) and a computed
    /// administration or infusion end: nothing generated may fall on one.
    pub supplied: &'a [f64],
    pub last_record: f64,
}

/// One generated event.
#[derive(Debug, Clone, PartialEq)]
pub struct Generated {
    pub rule: String,
    pub position: usize,
    pub ordinal: usize,
    pub firing: usize,
    pub priority: i32,
    pub time: Jet,
    pub action: ModelEventAction,
    pub beyond_horizon: bool,
}

fn delay_jet(source: &DelaySource, inputs: &Inputs<'_>) -> Jet {
    match source {
        DelaySource::Literal { value } => Jet::constant(*value),
        DelaySource::Individual { id } => (inputs.individual)(&id.0),
        DelaySource::Expression { .. } => {
            panic!("a delay read at a condition's firing is no part of a schedule (issue #479)")
        }
    }
}

/// Expands the rules into the sorted schedule, or the reason it is refused.
pub fn schedule(rules: &[ModelEventRule], inputs: &Inputs<'_>) -> Result<Vec<Generated>, String> {
    // `emitted[r]` holds rule r's events in emission order.
    let mut emitted: Vec<Vec<Generated>> = Vec::new();
    for (position, rule) in rules.iter().enumerate() {
        if rule.guard.is_some() {
            return Err(format!(
                "rule {}: a guard is decided on the trajectory by `guarded_decay`, not expanded as \
                 a schedule",
                rule.id.0
            ));
        }
        // The firings: (time, whether it is the rule's first).
        let firings: Vec<Jet> = match &rule.trigger {
            ModelEventTrigger::StateStart => vec![Jet::constant(inputs.state_start)],
            ModelEventTrigger::Record { anchor, select } => {
                let mut instants = (inputs.anchors)(anchor);
                let positional = !matches!(select, RecordSelect::Named(RecordSelectName::Each));
                if !positional {
                    instants.sort_by(f64::total_cmp);
                }
                let chosen: Vec<f64> = match select {
                    RecordSelect::Named(RecordSelectName::Each) => instants,
                    RecordSelect::Named(RecordSelectName::First) => {
                        instants.into_iter().take(1).collect()
                    }
                    RecordSelect::Index { index } => instants
                        .into_iter()
                        .skip((*index as usize).saturating_sub(1))
                        .take(1)
                        .collect(),
                };
                let mut chosen: Vec<Jet> = chosen.into_iter().map(Jet::constant).collect();
                if rule.lifecycle == Some(RuleLifecycle::Once) {
                    chosen.truncate(1);
                }
                chosen
            }
            ModelEventTrigger::Condition { .. } => {
                return Err(format!(
                    "rule {}: a condition is decided on the trajectory, not expanded as a schedule",
                    rule.id.0
                ))
            }
            ModelEventTrigger::Threshold { .. } => {
                return Err(format!(
                    "rule {}: a threshold trigger is located by `threshold_decay_firings`, not \
                     expanded as a schedule",
                    rule.id.0
                ))
            }
            ModelEventTrigger::Event {
                rule: parent,
                ordinal,
            } => {
                let parent_position = rules
                    .iter()
                    .position(|candidate| candidate.id == *parent)
                    .ok_or_else(|| format!("unknown parent {}", parent.0))?;
                let mut times: Vec<Jet> = emitted[parent_position]
                    .iter()
                    .filter(|event| event.ordinal == *ordinal as usize)
                    .map(|event| event.time)
                    .collect();
                if rule.lifecycle == Some(RuleLifecycle::Once) {
                    times.truncate(1);
                }
                times
            }
        };
        let mut mine = Vec::new();
        for (firing, trigger) in firings.iter().enumerate() {
            let mut ordinal = 0usize;
            for spec in &rule.events {
                let count = spec
                    .repeat
                    .as_ref()
                    .map_or(1, |repeat| repeat.count as usize);
                for k in 0..count {
                    let mut delay = delay_jet(&spec.delay, inputs);
                    if let Some(repeat) = &spec.repeat {
                        delay = delay.plus(delay_jet(&repeat.interval, inputs).times(k as f64));
                    }
                    if !(delay.value > 0.0 && delay.value.is_finite()) {
                        return Err(format!(
                            "rule {}: event {ordinal} has a delay of {}",
                            rule.id.0, delay.value
                        ));
                    }
                    let time = trigger.plus(delay);
                    mine.push(Generated {
                        rule: rule.id.0.clone(),
                        position,
                        ordinal,
                        firing,
                        priority: rule.priority.unwrap_or(0),
                        time,
                        action: spec.action.clone(),
                        beyond_horizon: time.value > inputs.last_record,
                    });
                    ordinal += 1;
                }
            }
        }
        emitted.push(mine);
    }
    let mut all: Vec<Generated> = emitted.into_iter().flatten().collect();
    all.sort_by(|a, b| {
        a.time
            .value
            .total_cmp(&b.time.value)
            .then(a.priority.cmp(&b.priority))
            .then(a.position.cmp(&b.position))
            .then(a.ordinal.cmp(&b.ordinal))
            .then(a.firing.cmp(&b.firing))
    });
    for event in &all {
        if inputs.supplied.contains(&event.time.value) {
            return Err(format!(
                "rule {}: event {} ties with a supplied record at {}",
                event.rule, event.ordinal, event.time.value
            ));
        }
    }
    for pair in all.windows(2) {
        if pair[0].time.value == pair[1].time.value
            && pair[0].position != pair[1].position
            && pair[0].priority == pair[1].priority
        {
            return Err(format!(
                "rules {} and {} tie at {} with one priority",
                pair[0].rule, pair[1].rule, pair[0].time.value
            ));
        }
    }
    Ok(all)
}

/// A supplied dose or reset of the solved model.
#[derive(Debug, Clone, Copy)]
pub enum Supplied {
    Dose { time: f64, amount: f64 },
    Reset { time: f64 },
}

/// The amount at `t` and its first and second derivatives with respect to the parameter the
/// schedule's jets move with, for `dA/dt = -k A` starting from `start_amount` at `state_start`.
pub fn decay(
    k: f64,
    start_amount: f64,
    state_start: f64,
    supplied: &[Supplied],
    generated: &[Generated],
    values: &BTreeMap<String, f64>,
    t: f64,
) -> Jet {
    // Every action as (time jet, kind), sorted by time; a supplied action at the same time as a
    // generated one is refused by `schedule`, so ties are only among generated events, already
    // ordered, and the stable sort keeps that order.
    enum Act {
        Dose(f64),
        Reset,
    }
    let mut acts: Vec<(Jet, Act, usize)> = Vec::new();
    for (index, item) in supplied.iter().enumerate() {
        match *item {
            Supplied::Dose { time, amount } => {
                acts.push((Jet::constant(time), Act::Dose(amount), index))
            }
            Supplied::Reset { time } => acts.push((Jet::constant(time), Act::Reset, index)),
        }
    }
    let base = supplied.len();
    for (index, event) in generated.iter().enumerate() {
        if event.beyond_horizon {
            continue;
        }
        match &event.action {
            ModelEventAction::Dose {
                amount,
                bioavailability,
                ..
            } => {
                let read = |source: &EventValueSource| match source {
                    EventValueSource::Literal { value } => *value,
                    EventValueSource::Individual { id } => values[&id.0],
                    EventValueSource::Expression { .. } => {
                        panic!("this reference reads literal and individual values only")
                    }
                };
                let factor = bioavailability.as_ref().map_or(1.0, read);
                acts.push((event.time, Act::Dose(read(amount) * factor), base + index));
            }
            ModelEventAction::Reset { .. } => acts.push((event.time, Act::Reset, base + index)),
            // A `set` changes a register, never the state (issue #326).
            ModelEventAction::Breakpoint | ModelEventAction::Set { .. } => {}
            ModelEventAction::Assign { .. } => {
                unreachable!("a rule that gives amounts has no schedule (above)")
            }
        }
    }
    acts.sort_by(|a, b| a.0.value.total_cmp(&b.0.value).then(a.2.cmp(&b.2)));
    // Terms: (amount, time jet it started at); a reset keeps only the starting amount's term.
    let mut terms: Vec<(f64, Jet)> = vec![(start_amount, Jet::constant(state_start))];
    for (time, act, _) in &acts {
        if time.value > t {
            break;
        }
        match act {
            Act::Dose(amount) => terms.push((*amount, *time)),
            Act::Reset => {
                terms = vec![(start_amount, *time)];
            }
        }
    }
    let mut out = Jet::constant(0.0);
    for (amount, from) in terms {
        let decayed = amount * mantra_types::math::exp(-k * (t - from.value));
        out = out.plus(Jet {
            value: decayed,
            d1: k * decayed * from.d1,
            d2: k * k * decayed * from.d1 * from.d1 + k * decayed * from.d2,
        });
    }
    out
}

/// The crossings of a falling threshold `level` by the amount of `dA/dt = -k A` that a dose of
/// `rescue` a `delay` after each crossing answers, in closed form. After the last dose (or the last
/// firing) the amount is `S exp(-k (t - t_last))`, so the next crossing is `t_last + ln(S / level) /
/// k`; the amount at the rescue is `level exp(-k delay) + rescue`. A rule that has fired rearms only
/// once the amount is back at `level + hysteresis` or more, which on a decay is at the rescue dose or
/// never. `start` is the (time, amount just after) of the supplied dose the course begins from. The
/// firings up to `horizon`.
pub fn threshold_decay_firings(
    k: f64,
    start: (f64, f64),
    level: f64,
    rescue: f64,
    delay: f64,
    hysteresis: f64,
    horizon: f64,
) -> Vec<f64> {
    let mut firings = Vec::new();
    let (mut at, mut amount) = start;
    while amount > level {
        let next = at + mantra_types::math::ln(amount / level) / k;
        if next > horizon {
            break;
        }
        firings.push(next);
        let rescued = level * mantra_types::math::exp(-k * delay) + rescue;
        if rescued < level + hysteresis {
            // Disarmed for good: the amount never gets back to `level + hysteresis`.
            break;
        }
        at = next + delay;
        amount = rescued;
    }
    firings
}

/// The central amount of a first-order absorption course, `dose ka / (ka - ke) (exp(-ke t) -
/// exp(-ka t))` (`ka != ke`), at `t >= 0` (issue #326).
pub fn bateman_central(ka: f64, ke: f64, dose: f64, t: f64) -> f64 {
    dose * ka / (ka - ke) * (mantra_types::math::exp(-ke * t) - mantra_types::math::exp(-ka * t))
}

/// The rising and falling crossings of `level` by [`bateman_central`] (issue #326), or `None`
/// where the course never reaches it: each root bracketed on its own side of the peak `tmax =
/// ln(ka / ke) / (ka - ke)` and bisected to rounding. No solver is involved.
pub fn bateman_crossings(ka: f64, ke: f64, dose: f64, level: f64) -> Option<(f64, f64)> {
    let central = |t: f64| bateman_central(ka, ke, dose, t);
    let peak = mantra_types::math::ln(ka / ke) / (ka - ke);
    if central(peak) <= level {
        return None;
    }
    let bisect = |mut below: f64, mut above: f64| {
        // `central(below) < level <= central(above)`, in either order of time.
        for _ in 0..400 {
            let middle = 0.5 * (below + above);
            if middle == below || middle == above {
                break;
            }
            if central(middle) < level {
                below = middle;
            } else {
                above = middle;
            }
        }
        0.5 * (below + above)
    };
    let rising = bisect(0.0, peak);
    let mut late = 2.0 * peak;
    while central(late) >= level {
        late *= 2.0;
    }
    let falling = bisect(late, peak);
    Some((rising, falling))
}

/// One visit of [`held_decay`]: its time, the amount there, and the registers after it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldVisit {
    pub time: f64,
    pub amount: f64,
    pub hold: f64,
    pub count: f64,
}

/// Issue #326: a first-order decay `dA/dt = -k A` (`k = k0 exp(eta)`) dosed `dose * (1 - hold) *
/// (1 - step * count)` at each of `doses`, with two registers `hold` and `count` (both 0 at the
/// start) decided at each of `visits` from the amount there, as a monitoring protocol states it:
/// first a hold from the previous visit is lifted and the dose level stepped down (`hold = 0`,
/// `count + 1`); then, if no hold is in force and the amount is above `limit`, the next doses are
/// held (`hold = 1`). A visit at a dose's time is read before the dose. Returns the amount at
/// each of `times` as a jet in `eta`, and the visits with the registers after each.
///
/// Written from the protocol, with no MANTRA code: the amount is the closed-form sum of the doses
/// given so far, each `a exp(-k (t - t_i))`, whose derivatives in `eta` are `-a s k exp(-k s)` and
/// `a exp(-k s) (s^2 k^2 - s k)` with `s = t - t_i`.
#[allow(clippy::too_many_arguments)]
pub fn held_decay(
    k0: f64,
    eta: f64,
    dose: f64,
    step: f64,
    limit: f64,
    doses: &[f64],
    visits: &[f64],
    times: &[f64],
) -> (Vec<Jet>, Vec<HeldVisit>) {
    held_decay_measured(k0, eta, dose, step, limit, doses, visits, times, &[])
}

/// [`held_decay`] where each visit reads the amount measured, `A (1 + e_v)` with `e_v` the
/// visit's entry of `errors` (issue #326: a proportional residual draw); a missing entry reads
/// the amount itself. Each visit's `amount` is what it read.
#[allow(clippy::too_many_arguments)]
pub fn held_decay_measured(
    k0: f64,
    eta: f64,
    dose: f64,
    step: f64,
    limit: f64,
    doses: &[f64],
    visits: &[f64],
    times: &[f64],
    errors: &[f64],
) -> (Vec<Jet>, Vec<HeldVisit>) {
    let k = k0 * mantra_types::math::exp(eta);
    let mut given: Vec<(f64, f64)> = Vec::new();
    let (mut hold, mut count) = (0.0_f64, 0.0_f64);
    let mut timeline = Vec::new();
    // Visits before doses at one time.
    let mut instants: Vec<(f64, bool)> = visits
        .iter()
        .map(|t| (*t, true))
        .chain(doses.iter().map(|t| (*t, false)))
        .collect();
    instants.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
    let amount_at = |given: &[(f64, f64)], t: f64| -> f64 {
        given
            .iter()
            .filter(|(at, _)| *at <= t)
            .map(|(at, a)| a * mantra_types::math::exp(-k * (t - at)))
            .sum()
    };
    let mut visit_index = 0usize;
    for (t, visit) in instants {
        if visit {
            let error = errors.get(visit_index).copied().unwrap_or(0.0);
            visit_index += 1;
            let amount = amount_at(&given, t) * (1.0 + error);
            if hold == 1.0 {
                hold = 0.0;
                count += 1.0;
            }
            if hold == 0.0 && amount > limit {
                hold = 1.0;
            }
            timeline.push(HeldVisit {
                time: t,
                amount,
                hold,
                count,
            });
        } else {
            given.push((t, dose * (1.0 - hold) * (1.0 - step * count)));
        }
    }
    let jets = times
        .iter()
        .map(|&t| {
            let mut out = Jet::constant(0.0);
            for &(at, a) in given.iter().filter(|(at, _)| *at <= t) {
                let s = t - at;
                let e = a * mantra_types::math::exp(-k * s);
                out = out.plus(Jet {
                    value: e,
                    d1: -e * s * k,
                    d2: e * (s * s * k * k - s * k),
                });
            }
            out
        })
        .collect();
    (jets, timeline)
}
