//! Carrying a `generic_ode` state's derivatives across a switch whose instant moves with the
//! parameters (issue #303, Stage 5).
//!
//! Between stops a solve integrates the state as a function of the parameters at fixed time, so
//! its derivatives are partials at fixed time. At a switch of the dynamics at `tau(p)` the
//! right-hand side changes from `f-` to `f+`; the solve stops at `tau`'s value `tau0`, and the
//! state just after, as a function of the parameters at the fixed time `tau0`, is
//!
//! ```text
//! x+(tau0) = Phi+_{-delta}( Phi-_{delta}( x-(tau0) ) ),     delta = tau(p) - tau0,
//! ```
//!
//! with `Phi-_s` the flow of `f-` for a time `s` from `tau0`, and `Phi+_s` the flow of `f+` from
//! `tau`: whichever side of `tau0` the instant lies on, the state at `tau` is the pre-switch flow
//! from `tau0`, and the state at `tau0` the post-switch flow back from `tau`. `delta` has value
//! zero and carries `tau`'s derivatives, so in the truncated algebra of a derivative carrier of
//! order `K`, `delta^(K+1) = 0` and each flow is a polynomial of degree `K` in its time. This
//! module computes each flow exactly in that algebra by Picard iteration on `K + 1` equispaced
//! nodes of the flow's time, integrating the interpolant of the right-hand side at the nodes in
//! closed form: every iteration fixes one more order, so `K` iterations are exact. To first order
//! the result is `x+ = x- + (f-(x-) - f+(x-)) delta`, the familiar sensitivity jump.
//!
//! The compiled dynamics decide each moving switch's node by a data slot holding its side
//! (`mantra_model::switch_side_id`), never by comparing values at the switch, where the comparison
//! is rounding: [`Jumps::resolve`] sets the slot at the state start and queues a change at every
//! instant and at every start of an anchored clock's piece, and each flow here holds its side by
//! setting the slot.

use std::collections::BTreeMap;

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::clock_switches::MovingSwitchInstant;
use mantra_model::{DualNumber, ExecutableModelPlan, SemanticId};
use mantra_types::{MantraError, Result};

use crate::covariates::SeriesCovariateBreakpoint;

const SWITCH_STOP: &str = "__switch::";
const DOSE_STOP: &str = "__dose::";
const SPREAD_STOP: &str = "__spread::";
/// A corner of an infusion that enters as a dose input (issue #326).
const INFUSION_STOP: &str = "__infusion::";
const GENERATED_STOP: &str = "__generated::";
const THRESHOLD_STOP: &str = "__threshold::";
/// An instant at which a rule triggered by a condition fires or acts (issue #479).
const CONDITION_STOP: &str = "__condition::";
/// A stop at a record whose state a generated event's `at_trigger` value reads (issue #326).
const CAPTURE_STOP: &str = "__capture::";
/// Generated stops sort after every other stop at one time, in the schedule's own order, by an
/// explicit row rather than by the stability of a sort (issue #194).
const GENERATED_ROW_BASE: usize = usize::MAX / 2;

/// A generated event's effect on the state (issue #194).
#[derive(Debug, Clone)]
enum GeneratedJump<T> {
    Dose {
        index: usize,
        amount: T,
    },
    /// A dose whose amount reads the state (issue #326).
    StateDose {
        index: usize,
        value: Box<crate::model_events::StateValue<T>>,
    },
    Reset {
        to: Vec<(usize, T)>,
    },
    Breakpoint,
}

/// A located crossing of a threshold rule (issue #194, stage 4): the solve stops at its value, and
/// there finds the crossing's derivatives exactly by Newton's method in the derivative carrier's
/// algebra along the flow.
#[derive(Debug, Clone)]
struct RootStop<T> {
    rule: usize,
    value: f64,
    time: std::cell::OnceCell<T>,
    /// The state at the crossing, where an `at_trigger` value reads it (issue #326).
    state: std::cell::OnceCell<Vec<T>>,
}

#[derive(Debug, Clone)]
struct GeneratedStop<T> {
    /// The event's instant: set at once for an event of a record or the state start, and when the
    /// solve reaches the crossing it follows for one of a threshold.
    time: std::cell::OnceCell<T>,
    value: f64,
    /// Where a located event's instant comes from; `None` for an eager one.
    lazy: Option<(crate::model_events::LazyBase, T)>,
    /// This event's index in the schedule's order, by `(rule, ordinal, firing)`.
    key: (usize, u32, u32),
    jump: GeneratedJump<T>,
    /// The moving switch whose instant this event shares exactly (a `model_event_reached` leaf's
    /// switch is the event's own instant): the two cross together, the jump between the switch's
    /// sides.
    attached_switch: Option<usize>,
    /// The state as this event's jump leaves it, where an `at_trigger` value of an event it
    /// triggers reads it (issue #326).
    after: std::cell::OnceCell<Vec<T>>,
    /// Whether the event is a stop of the solve: a `set`, or an event at its trigger's own
    /// instant, changes no state and is not (issue #326).
    stops: bool,
    /// The root of the event's chain: whose occasion its derivatives were formed in.
    root: crate::model_events::ChainRoot,
}

/// How a truncated derivative scope moves a generated event's derivatives from the frame they were
/// formed in (the root occasion's effects in the window's last block) to the window in force where
/// the solve applies the event (issue #326). `None` at the full scope, where nothing moves.
#[derive(Clone, Default)]
pub(crate) struct Frame<T>(Option<FrameFn<T>>);

/// A truncated scope's move of one value, formed in its chain root's frame, into the window.
pub(crate) type FrameFn<T> = std::rc::Rc<dyn Fn(crate::model_events::ChainRoot, &T) -> Result<T>>;

impl<T> std::fmt::Debug for Frame<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "Frame(windowed)"
        } else {
            "Frame(full)"
        })
    }
}

impl<T: DualNumber> GeneratedJump<T> {
    fn apply(&self, x: &[T]) -> Vec<T> {
        let mut out = x.to_vec();
        match self {
            Self::Breakpoint => {}
            Self::StateDose { .. } => unreachable!("a state-read dose is applied by cross_due"),
            Self::Dose { index, amount } => out[*index] = out[*index].add(amount),
            Self::Reset { to } => {
                for (index, value) in to {
                    out[*index] = value.clone();
                }
            }
        }
        out
    }
}

/// A dose whose arrival is spread around its shifted time (`lag_spread`): `amount` into
/// compartment `index` as a triangular input of total `width` centred on `center`, with corners at
/// `center - width/2`, `center` and `center + width/2`.
#[derive(Debug, Clone)]
struct SpreadDose<T> {
    index: usize,
    amount: T,
    center: T,
    width: f64,
}

impl<T: DualNumber> SpreadDose<T> {
    /// The corner `j` (0, 1, 2) with its derivatives.
    fn corner(&self, j: usize) -> T {
        self.center.add(&T::constant(
            (j as f64 - 1.0) * self.width / 2.0,
            self.center.dimension(),
        ))
    }

    /// Its input as `(level, slope)` just before (`after == false`) or just after `t`.
    fn input(&self, t: f64, after: bool) -> Option<(T, T)> {
        let reached = |corner: usize| {
            let at = self.corner(corner).value();
            if after {
                t >= at
            } else {
                t > at
            }
        };
        let height = self.amount.scale(4.0 / (self.width * self.width));
        if reached(2) || !reached(0) {
            None
        } else if reached(1) {
            // Falling: height (b - t).
            Some((height.multiply(&self.corner(2)), height.scale(-1.0)))
        } else {
            // Rising: height (t - a).
            Some((height.multiply(&self.corner(0)).scale(-1.0), height))
        }
    }
}

/// An infusion whose duration or rate the model supplies (issue #326): `rate` into compartment
/// `index` from `start` to `end`, each with its derivatives, entering through the dose input slots.
#[derive(Debug, Clone)]
struct InfusionInput<T> {
    index: usize,
    rate: T,
    start: T,
    end: T,
    /// The (occasion, period) pair of the dose's nominal record on an occasion-aware loop (issue
    /// #197), whose parameters hold after each end.
    pair: Option<(usize, usize)>,
}

impl<T: DualNumber> InfusionInput<T> {
    fn corner(&self, j: usize) -> &T {
        if j == 0 {
            &self.start
        } else {
            &self.end
        }
    }

    /// Its input as `(level, slope)` just before (`after == false`) or just after `t`.
    fn input(&self, t: f64, after: bool) -> Option<(T, T)> {
        let reached = |corner: &T| {
            if after {
                t >= corner.value()
            } else {
                t > corner.value()
            }
        };
        (reached(&self.start) && !reached(&self.end))
            .then(|| (self.rate.clone(), T::constant(0.0, self.rate.dimension())))
    }
}

/// A dose applied at its shifted time (nominal plus lag), which carries the lag's derivatives
/// when the lag is a model parameter: `amount` into compartment `index`.
#[derive(Debug, Clone)]
struct DelayedDose<T> {
    time: T,
    index: usize,
    amount: T,
    /// The (occasion, period) pair of the dose's nominal record on an occasion-aware loop (issue
    /// #197), whose parameters hold after the dose arrives.
    pair: Option<(usize, usize)>,
}

/// The instants of one subject's solve at which the state jumps or its dynamics switch at a time
/// that may move with the parameters: the dynamics' moving switches, and the doses applied at a
/// shifted time. Each has a stop in the solve's breakpoint queue; [`Self::cross_due`] carries the
/// state across it.
#[derive(Debug, Clone)]
pub(crate) struct Jumps<T> {
    switches: Vec<MovingSwitchInstant<T>>,
    doses: Vec<DelayedDose<T>>,
    spreads: Vec<SpreadDose<T>>,
    /// The infusions that enter as dose inputs (issue #326).
    infusions: Vec<InfusionInput<T>>,
    /// The subject's generated events (issue #194) that reach the solve, in the schedule's order.
    generated: Vec<GeneratedStop<T>>,
    /// The located threshold crossings that reach the solve (stage 4).
    roots: Vec<RootStop<T>>,
    /// The instants of the rules triggered by conditions (issue #479), where the model has any.
    conditions: Option<crate::condition_events::ConditionStops<T>>,
    /// Every deferred dose's administration instant, by its record's source row, including one
    /// that falls after the last record (issue #317: a processed window's edge may be cut there).
    administered: Vec<(usize, T)>,
    /// The number of compartments, when the model spreads doses (its input slots), else zero.
    inputs: usize,
    /// The subject's last record time: nothing later is observed.
    last: f64,
    /// Dose and reset record times, where a moving instant would have a one-sided derivative.
    fixed_jumps: Vec<(f64, usize)>,
    subject: String,
    /// The register slots in force at each supplied dose record, by source row (issue #326).
    register_rows: crate::dose_events::RegisterRows,
    /// The records whose state an `at_trigger` value reads, and that state where the solve has
    /// reached it: before the record's action at its stop, then as the action leaves it.
    captures: std::cell::RefCell<BTreeMap<usize, Vec<T>>>,
    capture_rows: std::collections::BTreeSet<usize>,
    /// The declared initial state, where an `at_trigger` value reads the state start.
    start_state: Option<Vec<T>>,
    /// Whether an `at_trigger` value reads the state at a crossing.
    capture_roots: bool,
    /// Where a truncated scope's window has moved since the generated events were formed.
    frame: Frame<T>,
    /// The (occasion, period) pair of the dose an occasion-aware loop is deferring (issue #197).
    pending_pair: Option<(usize, usize)>,
    /// Whether the solve keeps the state's values alone ([`Self::keep_values`]).
    values_only: bool,
    /// An occasion-aware loop: a generated reset returns to the baseline of the (occasion, period)
    /// pair in force where the solve applies it, as a supplied one does (issue #105), and not to
    /// that of the pair the subject starts in.
    resets_in_force: bool,
}

impl<T: DualNumber> Jumps<T> {
    /// These jumps in a solve that reads no derivative of the state (`value_only`): the state's
    /// values cross each instant as they do at any order, without the flows that carry its
    /// derivatives there (issue #448: a network of rectifiers over time switches once per unit).
    pub(crate) fn keep_values(&mut self, value_only: bool) {
        self.values_only = value_only;
    }

    /// This subject's moving switch instants inside its span (after its state start, before its
    /// last record), from the seeded maps, each added as a stop to `breakpoints`. A moving
    /// instant at a dose or reset time, or two at one time, is refused by name: the derivative
    /// there is one-sided.
    pub(crate) fn resolve(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        fixed: &mut BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
        solver: mantra_model::GenericOdeSolverPolicy,
    ) -> Result<Self> {
        let last = subject.events.last().map_or(f64::NEG_INFINITY, |r| r.time);
        let fixed_jumps = subject
            .events
            .iter()
            .filter(|record| {
                matches!(
                    record.event,
                    EventKind::Dose { .. }
                        | EventKind::BolusDose { .. }
                        | EventKind::ExtravascularDose { .. }
                        | EventKind::InfusionStart { .. }
                        | EventKind::InfusionStop { .. }
                        | EventKind::Reset { .. }
                )
            })
            .map(|record| (record.time, record.source_row))
            .collect();
        let inputs = match &model.kernel {
            mantra_model::CompiledComponent::GenericOde(ode)
                if model.model.has_dose_input_levels() =>
            {
                ode.compartments.len()
            }
            _ => 0,
        };
        let mut jumps = Self {
            switches: Vec::new(),
            doses: Vec::new(),
            spreads: Vec::new(),
            infusions: Vec::new(),
            generated: Vec::new(),
            roots: Vec::new(),
            conditions: None,
            administered: Vec::new(),
            inputs,
            last,
            fixed_jumps,
            subject: subject.subject.0.clone(),
            register_rows: Default::default(),
            captures: Default::default(),
            capture_rows: Default::default(),
            start_state: None,
            capture_roots: false,
            frame: Frame(None),
            pending_pair: None,
            values_only: false,
            resets_in_force: false,
        };
        let dimension = fixed
            .values()
            .chain(random.values())
            .next()
            .map_or(0, DualNumber::dimension);
        // No dose is spreading at the state start.
        for index in 0..inputs {
            fixed.insert(
                mantra_model::input_level_id(index),
                T::constant(0.0, dimension),
            );
            fixed.insert(
                mantra_model::input_slope_id(index),
                T::constant(0.0, dimension),
            );
        }
        if model.has_moving_switches() {
            let clocks = crate::clocks::SubjectClocks::resolve(model, subject)?;
            let start = subject.state_start();
            let side = |positive: bool| if positive { 1.0 } else { 0.0 };
            for change in model.moving_switch_schedule(fixed, random, &clocks.pieces())? {
                let id = mantra_model::switch_side_id(change.switch);
                if change.time <= start {
                    // In force at the state start.
                    fixed.insert(id, T::constant(side(change.positive), dimension));
                    continue;
                }
                if change.time >= last {
                    continue;
                }
                breakpoints.push(SeriesCovariateBreakpoint {
                    time: change.time,
                    order: None,
                    source_row: usize::MAX,
                    id,
                    value: side(change.positive),
                    stop_only: false,
                });
                if let Some(instant) = change.instant {
                    let at = instant.time.value();
                    jumps.check_alone(at, "a switch")?;
                    if jumps.switches.iter().any(|other| other.time.value() == at) {
                        return Err(jumps.one_sided(at, "a switch", "another switch"));
                    }
                    push_stop(breakpoints, at, SWITCH_STOP, jumps.switches.len());
                    jumps.switches.push(instant);
                }
            }
        }
        if !model.model_events.conditions.is_empty() {
            jumps.admit_conditions(model, subject, fixed, random, breakpoints, solver)?;
        } else if !model.model_events.is_empty() {
            let schedule =
                crate::model_events::resolve_schedule(model, subject, fixed, random, solver)?;
            jumps.admit_generated(model, subject, schedule, fixed, random, breakpoints)?;
        }
        crate::covariates::sort_breakpoints(breakpoints);
        Ok(jumps)
    }

    /// Adds a stop for each instant at which a rule triggered by a condition fires or acts (issue
    /// #479), in the order they come. No other rule, model-placed dose or processed value is ever
    /// beside such a rule (the compiler refuses them), so nothing but a moving switch can tie.
    fn admit_conditions(
        &mut self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
        solver: mantra_model::GenericOdeSolverPolicy,
    ) -> Result<()> {
        let decided = crate::condition_events::resolve(model, subject, fixed, random, solver)?;
        for (number, instant) in decided.instants.iter().enumerate() {
            breakpoints.push(SeriesCovariateBreakpoint {
                time: instant.time,
                order: None,
                source_row: GENERATED_ROW_BASE + number,
                id: SemanticId(format!("{CONDITION_STOP}{number}")),
                value: number as f64,
                stop_only: true,
            });
        }
        self.conditions = Some(crate::condition_events::ConditionStops::new(
            decided, subject,
        ));
        Ok(())
    }

    /// Carries `compartments` across instant `index` of the rules triggered by conditions.
    fn cross_condition(
        &self,
        sides: &Sides<'_, T>,
        index: usize,
        compartments: &[T],
    ) -> Result<Vec<T>> {
        use mantra_model::condition_events::InstantSource;
        let conditions = self
            .conditions
            .as_ref()
            .expect("a condition's stop belongs to a plan with conditions");
        let instant = &conditions.decided.instants[index];
        let dimension = compartments.first().map_or(0, DualNumber::dimension);
        let mut time: Option<T> = None;
        for source in &instant.sources {
            let found = match *source {
                InstantSource::Start => T::constant(instant.time, dimension),
                _ if self.values_only => T::constant(instant.time, dimension),
                InstantSource::Turn {
                    rule,
                    clause,
                    comparison,
                } => {
                    let atom =
                        &sides.model.model_events.conditions[rule].when.any[clause].all[comparison];
                    let span = (self.last - instant.time).abs().max(instant.time.abs());
                    sides.locate_root(
                        instant.time,
                        compartments,
                        1e-6 * span.max(f64::MIN_POSITIVE),
                        &|state, time| {
                            Ok(sides
                                .read(&atom.lhs, state, time)?
                                .subtract(&sides.read(&atom.rhs, state, time)?))
                        },
                    )?
                }
                InstantSource::Delay { firing } => {
                    // The value is the stop's: a record or another event may share the instant.
                    let due = conditions.due(firing)?;
                    due.add(&T::constant(instant.time - due.value(), dimension))
                }
            };
            match &time {
                Some(known) if known.subtract(&found).has_derivatives() => {
                    return Err(self.condition_one_sided(
                        instant.time,
                        "another that moves differently with the parameters",
                    ));
                }
                Some(_) => {}
                None => time = Some(found),
            }
        }
        let time = time.unwrap_or_else(|| T::constant(instant.time, dimension));
        if time.has_derivatives() {
            if let Some(row) = conditions.observed_at(instant.time) {
                return Err(self.condition_one_sided(
                    instant.time,
                    &format!("the record at source row {row}, which reads the state there"),
                ));
            }
        }
        if let Some(switch) = self
            .switches
            .iter()
            .find(|switch| switch.time.value() == instant.time)
        {
            if switch.time.subtract(&time).has_derivatives() {
                return Err(self.condition_one_sided(
                    instant.time,
                    "a switch of the dynamics that does not move with it",
                ));
            }
        }
        let failure: std::cell::RefCell<Option<MantraError>> = std::cell::RefCell::new(None);
        let crossed = sides.cross(&time, compartments, [Side::AS_IS, Side::AS_IS], |x| {
            conditions
                .carry_out(
                    sides.model,
                    sides.fixed,
                    sides.random,
                    sides.compartment_ids,
                    index,
                    &time,
                    x,
                )
                .unwrap_or_else(|error| {
                    failure.borrow_mut().get_or_insert(error);
                    x.to_vec()
                })
        })?;
        match failure.into_inner() {
            Some(error) => Err(error),
            None => Ok(crossed),
        }
    }

    fn condition_one_sided(&self, at: f64, other: &str) -> MantraError {
        MantraError::Unsupported(format!(
            "subject {}: an event triggered by a condition falls at {at}, an instant that moves \
             with the parameters, together with {other}; its derivative there is one-sided (issue \
             #479)",
            self.subject
        ))
    }

    /// The jumps of an execution path that carries generated events only (issue #194): the
    /// occasion-aware loops, which carry no moving switch, lagged dose or spread dose. Each event
    /// that reaches the solve is a stop in `breakpoints` and a jump `cross_due` carries the state
    /// across.
    pub(crate) fn from_generated(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: crate::model_events::GeneratedSchedule<T>,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
    ) -> Result<Self> {
        Self::for_occasions(model, subject, Some(schedule), fixed, random, breakpoints)
    }

    /// The jumps of an occasion-aware loop (issues #194, #197): its generated events, if the model
    /// declares any, and the doses it defers (a model lag, a spread, a model-timed infusion), each
    /// applied at its instant under its own record's (occasion, period) pair. The occasion loops
    /// carry no moving switch.
    pub(crate) fn for_occasions(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: Option<crate::model_events::GeneratedSchedule<T>>,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
    ) -> Result<Self> {
        let last = subject.events.last().map_or(f64::NEG_INFINITY, |r| r.time);
        let fixed_jumps = subject
            .events
            .iter()
            .filter(|record| {
                matches!(
                    record.event,
                    EventKind::Dose { .. }
                        | EventKind::BolusDose { .. }
                        | EventKind::ExtravascularDose { .. }
                        | EventKind::InfusionStart { .. }
                        | EventKind::InfusionStop { .. }
                        | EventKind::Reset { .. }
                )
            })
            .map(|record| (record.time, record.source_row))
            .collect();
        let inputs = match &model.kernel {
            mantra_model::CompiledComponent::GenericOde(ode)
                if model.model.has_dose_input_levels() =>
            {
                ode.compartments.len()
            }
            _ => 0,
        };
        let mut jumps = Self {
            switches: Vec::new(),
            doses: Vec::new(),
            spreads: Vec::new(),
            infusions: Vec::new(),
            generated: Vec::new(),
            roots: Vec::new(),
            conditions: None,
            administered: Vec::new(),
            inputs,
            last,
            fixed_jumps,
            subject: subject.subject.0.clone(),
            register_rows: Default::default(),
            captures: Default::default(),
            capture_rows: Default::default(),
            start_state: None,
            capture_roots: false,
            frame: Frame(None),
            pending_pair: None,
            values_only: false,
            resets_in_force: true,
        };
        if let Some(schedule) = schedule {
            jumps.admit_generated(model, subject, schedule, fixed, random, breakpoints)?;
        }
        crate::covariates::sort_breakpoints(breakpoints);
        Ok(jumps)
    }

    /// Adds the stops of the generated events (issue #194) that fall inside the subject's span:
    /// each is a stop in `breakpoints` and a jump `cross_due` carries the state across, exactly
    /// at every derivative order. A generated instant at a moving switch's instant is refused by
    /// name; ties with supplied records were refused when the schedule was resolved.
    fn admit_generated(
        &mut self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: crate::model_events::GeneratedSchedule<T>,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
    ) -> Result<()> {
        use crate::model_events::{GeneratedEffect, GeneratedStatus};
        let dimension = fixed
            .values()
            .chain(random.values())
            .next()
            .map_or(0, DualNumber::dimension);
        let mut index_of: std::collections::BTreeMap<(usize, u32, u32), usize> =
            std::collections::BTreeMap::new();
        for root in &schedule.roots {
            if root.status == GeneratedStatus::BeyondHorizon {
                continue;
            }
            let number = self.roots.len();
            breakpoints.push(SeriesCovariateBreakpoint {
                time: root.time,
                order: None,
                source_row: GENERATED_ROW_BASE - 1 - number,
                id: SemanticId(format!("{THRESHOLD_STOP}{number}")),
                value: number as f64,
                stop_only: true,
            });
            self.roots.push(RootStop {
                rule: root.rule,
                value: root.time,
                time: std::cell::OnceCell::new(),
                state: std::cell::OnceCell::new(),
            });
        }
        self.register_rows = std::rc::Rc::new(schedule.register_rows);
        self.capture_roots = schedule.events.iter().any(|event| {
            matches!(&event.effect, GeneratedEffect::StateDose { value, .. }
                if matches!(value.trigger, crate::model_events::TriggerState::Root(..))
                    && value.read == mantra_model::model_events::StateRead::AtTrigger)
        });
        // The records an `at_trigger` value reads the state of: a stop at each (issue #326).
        for event in &schedule.events {
            if let GeneratedEffect::StateDose { value, .. } = &event.effect {
                match value.trigger {
                    crate::model_events::TriggerState::Row(row)
                        if value.read == mantra_model::model_events::StateRead::AtTrigger =>
                    {
                        if self.capture_rows.insert(row) {
                            if let Some(record) = subject
                                .events
                                .iter()
                                .find(|record| record.source_row == row)
                            {
                                breakpoints.push(SeriesCovariateBreakpoint {
                                    time: record.time,
                                    order: None,
                                    source_row: usize::MAX,
                                    id: SemanticId(format!("{CAPTURE_STOP}{row}")),
                                    value: row as f64,
                                    stop_only: true,
                                });
                            }
                        }
                    }
                    crate::model_events::TriggerState::Start
                        if value.read == mantra_model::model_events::StateRead::AtTrigger
                            && self.start_state.is_none() =>
                    {
                        let start = subject.state_start();
                        let initial =
                            model.initial_state_forward(fixed, random, dimension, start)?;
                        let count = model.kernel.compartment_names().len();
                        self.start_state = Some(
                            (0..count)
                                .map(|index| {
                                    crate::initial_state::amount_or_zero(&initial, index, dimension)
                                })
                                .collect(),
                        );
                    }
                    _ => {}
                }
            }
        }
        for event in schedule.events {
            if event.status == GeneratedStatus::BeyondHorizon {
                continue;
            }
            let at = event.time.value();
            let mut attached_switch = None;
            if let Some((index, switch)) = self
                .switches
                .iter()
                .enumerate()
                .find(|(_, other)| other.time.value() == at)
            {
                // A switch at the event's own instant, with the same derivatives, is the same
                // instant by construction (`model_event_reached`); any other coincidence moves
                // differently with the parameters, and its derivative is one-sided.
                if event.lazy.is_some() || switch.time.subtract(&event.time).has_derivatives() {
                    return Err(self.one_sided(
                        at,
                        "a generated event",
                        "a moving switch that does not move with it",
                    ));
                }
                attached_switch = Some(index);
            }
            // A `set` and an event at its trigger's own instant change no state: no stop (issue
            // #326). Each is kept, so an event it triggers finds its instant.
            let stops = !event.immediate && !matches!(event.effect, GeneratedEffect::Set { .. });
            let jump = match event.effect {
                GeneratedEffect::Dose { index, amount, .. } => {
                    GeneratedJump::Dose { index, amount }
                }
                GeneratedEffect::Reset { indices } => {
                    let initial = model.initial_state_forward(fixed, random, dimension, at)?;
                    GeneratedJump::Reset {
                        to: indices
                            .into_iter()
                            .map(|index| {
                                (
                                    index,
                                    crate::initial_state::amount_or_zero(
                                        &initial, index, dimension,
                                    ),
                                )
                            })
                            .collect(),
                    }
                }
                GeneratedEffect::Breakpoint | GeneratedEffect::Set { .. } => {
                    GeneratedJump::Breakpoint
                }
                GeneratedEffect::StateDose { index, value, .. } => {
                    if attached_switch.is_some() {
                        return Err(self.one_sided(
                            at,
                            "a generated dose whose amount reads the state",
                            "the moving switch of its own `model_event_reached` leaf (issue #326)",
                        ));
                    }
                    GeneratedJump::StateDose {
                        index,
                        value: Box::new(value),
                    }
                }
            };
            let number = self.generated.len();
            if stops {
                breakpoints.push(SeriesCovariateBreakpoint {
                    time: at,
                    order: None,
                    source_row: GENERATED_ROW_BASE + number,
                    id: SemanticId(format!("{GENERATED_STOP}{number}")),
                    value: number as f64,
                    stop_only: true,
                });
            }
            let key = (event.rule, event.ordinal, event.firing);
            index_of.insert(key, number);
            let time = std::cell::OnceCell::new();
            let lazy = event.lazy.map(|spec| (spec.base, spec.delay));
            if lazy.is_none() {
                let _ = time.set(event.time.clone());
            }
            self.generated.push(GeneratedStop {
                time,
                value: at,
                lazy,
                key,
                jump,
                attached_switch,
                after: std::cell::OnceCell::new(),
                stops,
                root: event.root,
            });
        }
        Ok(())
    }

    /// A truncated scope's window (issue #326): `frame` moves each generated event's derivatives
    /// to the window in force when the solve applies it. A model-placed dose, a spread, an
    /// infusion input, a moving switch, or a value read from the state is not moved and is
    /// refused under it by name.
    pub(crate) fn set_frame(&mut self, frame: FrameFn<T>) -> Result<()> {
        let unmoved = !self.switches.is_empty()
            || !self.doses.is_empty()
            || !self.spreads.is_empty()
            || !self.infusions.is_empty()
            || self.generated.iter().any(|event| {
                event.attached_switch.is_some()
                    || matches!(event.jump, GeneratedJump::StateDose { .. })
            });
        if unmoved {
            return Err(MantraError::Unsupported(format!(
                "subject {}: a truncated derivative scope (block elimination, washout, lookahead) \
                 carries generated events but not a model-placed dose, a spread or infusion \
                 input, a moving switch or a value read from the state (issue #326); use the \
                 full scope",
                self.subject
            )));
        }
        self.frame = Frame(Some(frame));
        Ok(())
    }

    /// `value`, formed in the frame of `root`'s occasion, in the window in force.
    fn framed(&self, root: crate::model_events::ChainRoot, value: &T) -> Result<T> {
        match &self.frame.0 {
            Some(frame) => frame(root, value),
            None => Ok(value.clone()),
        }
    }

    /// The jump of a generated event in the window in force, `fixed` and `random` being the
    /// effects the loop holds there.
    fn framed_jump(
        &self,
        event: &GeneratedStop<T>,
        model: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        dimension: usize,
    ) -> Result<GeneratedJump<T>> {
        if let (true, GeneratedJump::Reset { to }) = (self.resets_in_force, &event.jump) {
            // Those effects are in the window already: nothing to move.
            let initial = model.initial_state_forward(fixed, random, dimension, event.value)?;
            return Ok(GeneratedJump::Reset {
                to: to
                    .iter()
                    .map(|(index, _)| {
                        let amount =
                            crate::initial_state::amount_or_zero(&initial, *index, dimension);
                        (*index, amount)
                    })
                    .collect(),
            });
        }
        if self.frame.0.is_none() {
            return Ok(event.jump.clone());
        }
        Ok(match &event.jump {
            GeneratedJump::Dose { index, amount } => GeneratedJump::Dose {
                index: *index,
                amount: self.framed(event.root, amount)?,
            },
            GeneratedJump::Reset { to } => GeneratedJump::Reset {
                to: to
                    .iter()
                    .map(|(index, value)| Ok((*index, self.framed(event.root, value)?)))
                    .collect::<Result<_>>()?,
            },
            other => other.clone(),
        })
    }

    /// The register slots in force at each supplied dose record, by source row (issue #326).
    pub(crate) fn register_rows(&self) -> crate::dose_events::RegisterRows {
        self.register_rows.clone()
    }

    /// The solve has applied the action of the record of source row `row`, which leaves the state
    /// `compartments`: an `at_trigger` value of an event it triggers reads it (issue #326).
    pub(crate) fn after_record(&self, row: usize, compartments: &[T]) {
        if self.capture_rows.contains(&row) {
            self.captures
                .borrow_mut()
                .insert(row, compartments.to_vec());
        }
    }

    /// The instants whose state the checkpointed adjoint must keep apart (issue #451): a crossing
    /// that a located event follows at another instant, and a crossing or a generated event whose
    /// state an `at_trigger` value reads at another instant. The jump at a later instant depends on
    /// the state at such an instant as well as on its own, so that state carries tangents of its
    /// own. An `at_trigger` value that reads a supplied record's state is refused by name: the
    /// adjoint does not stop at the records whose state it captures.
    pub(crate) fn adjoint_read_instants(&self) -> Result<Vec<f64>> {
        use crate::model_events::{LazyBase, TriggerState};
        if !self.capture_rows.is_empty() {
            return Err(MantraError::Unsupported(format!(
                "subject {}: the checkpointed adjoint does not carry a generated dose whose \
`at_trigger` value reads the state a supplied record leaves (issue #451); the forward \
sensitivities do",
                self.subject
            )));
        }
        if !(self.doses.is_empty() && self.spreads.is_empty() && self.infusions.is_empty()) {
            return Err(MantraError::Unsupported(format!(
                "subject {}: the checkpointed adjoint does not carry a dose the model defers \
together with model events or a moving switch (issue #451)",
                self.subject
            )));
        }
        let root_value = |rule: usize, firing: usize| {
            self.roots
                .iter()
                .filter(|root| root.rule == rule)
                .nth(firing)
                .map(|root| root.value)
        };
        let event_value = |key: (usize, u32, u32)| {
            self.generated
                .iter()
                .find(|event| event.key == key)
                .map(|event| event.value)
        };
        // The crossing a located event's instant comes from, following its chain of events.
        let crossing_of = |event: &GeneratedStop<T>| -> Option<f64> {
            let mut base = event.lazy.as_ref().map(|(base, _)| base.clone());
            while let Some(current) = base {
                match current {
                    LazyBase::Root { rule, firing } => return root_value(rule, firing),
                    LazyBase::Event {
                        rule,
                        ordinal,
                        firing,
                    } => {
                        base = self
                            .generated
                            .iter()
                            .find(|parent| parent.key == (rule, ordinal, firing))
                            .and_then(|parent| parent.lazy.as_ref().map(|(base, _)| base.clone()));
                    }
                }
            }
            None
        };
        let mut instants = self
            .conditions
            .as_ref()
            .map_or_else(Vec::new, |conditions| conditions.read_later());
        for event in &self.generated {
            if let Some(crossing) = crossing_of(event) {
                if crossing != event.value {
                    instants.push(crossing);
                }
            }
            if let GeneratedJump::StateDose { value, .. } = &event.jump {
                if value.read == mantra_model::model_events::StateRead::AtTrigger {
                    let read = match value.trigger {
                        TriggerState::Start | TriggerState::Row(_) => None,
                        TriggerState::Generated(rule, ordinal, firing) => {
                            event_value((rule, ordinal, firing))
                        }
                        TriggerState::Root(rule, firing) => root_value(rule, firing),
                    };
                    if let Some(read) = read.filter(|&read| read != event.value) {
                        instants.push(read);
                    }
                }
            }
        }
        instants.sort_by(f64::total_cmp);
        instants.dedup();
        Ok(instants)
    }

    /// The state an `at_trigger` value reads (issue #326).
    fn trigger_state(&self, trigger: crate::model_events::TriggerState) -> Result<Vec<T>> {
        use crate::model_events::TriggerState;
        let missing = |what: &str| {
            MantraError::Numerical(format!(
                "subject {}: a generated dose reads the state at its trigger, {what}, which the \
                 solve has not reached (issue #326)",
                self.subject
            ))
        };
        match trigger {
            TriggerState::Start => self
                .start_state
                .clone()
                .ok_or_else(|| missing("the state start")),
            TriggerState::Row(row) => self
                .captures
                .borrow()
                .get(&row)
                .cloned()
                .ok_or_else(|| missing(&format!("the record at source row {row}"))),
            TriggerState::Generated(rule, ordinal, firing) => self
                .generated
                .iter()
                .find(|event| event.key == (rule, ordinal, firing))
                .and_then(|event| event.after.get().cloned())
                .ok_or_else(|| missing("a generated event")),
            TriggerState::Root(rule, firing) => self
                .roots
                .iter()
                .filter(|root| root.rule == rule)
                .nth(firing)
                .and_then(|root| root.state.get().cloned())
                .ok_or_else(|| missing("a threshold crossing")),
        }
    }

    /// The instant of generated event `index` with its derivatives: its own where it is eager, a
    /// located crossing's plus a delay where it follows one. A crossing is located when the solve
    /// reaches it, which is before any event that follows it.
    fn event_time(&self, index: usize) -> Result<T> {
        let event = &self.generated[index];
        if let Some(time) = event.time.get() {
            return Ok(time.clone());
        }
        let Some((base, delay)) = &event.lazy else {
            unreachable!("an eager event's time is set when it is admitted")
        };
        let from = match base {
            crate::model_events::LazyBase::Root { rule, firing } => {
                let root = self
                    .roots
                    .iter()
                    .filter(|root| root.rule == *rule)
                    .nth(*firing)
                    .and_then(|root| root.time.get())
                    .ok_or_else(|| {
                        MantraError::Unsupported(format!(
                            "subject {}: a generated event follows a threshold crossing that the \
                             solve had not reached (issue #194)",
                            self.subject
                        ))
                    })?;
                root.clone()
            }
            crate::model_events::LazyBase::Event {
                rule,
                ordinal,
                firing,
            } => {
                let parent = self
                    .generated
                    .iter()
                    .position(|candidate| candidate.key == (*rule, *ordinal, *firing))
                    .ok_or_else(|| {
                        MantraError::Unsupported(format!(
                            "subject {}: a generated event follows an event that never reached \
                             the solve (issue #194)",
                            self.subject
                        ))
                    })?;
                self.event_time(parent)?
            }
        };
        let time = from.add(delay);
        let _ = event.time.set(time.clone());
        Ok(time)
    }

    /// The (occasion, period) pair of the dose the caller defers next (issue #197): an
    /// occasion-aware loop names it, and the parameters of that pair hold after its arrival or an
    /// end of its infusion, as they do after a recorded lag's.
    pub(crate) fn set_pending_pair(&mut self, pair: Option<(usize, usize)>) {
        self.pending_pair = pair;
    }

    /// The (occasion, period) pair a deferred dose's arrival or an end of its infusion among the
    /// stops of `breakpoints` due at `at_time` switches the solve to (issue #197): the last one's,
    /// in the order they are crossed. `None` where none is due or none names a pair.
    pub(crate) fn landing_pair(
        &self,
        breakpoints: &[SeriesCovariateBreakpoint],
        at_time: f64,
    ) -> Option<(usize, usize)> {
        breakpoints
            .iter()
            .take_while(|bp| bp.time <= at_time)
            .filter_map(|bp| {
                let index = bp.value as usize;
                if bp.id.0.starts_with(DOSE_STOP) {
                    self.doses[index].pair
                } else if bp.id.0.starts_with(INFUSION_STOP) {
                    self.infusions[index / 2].pair
                } else {
                    None
                }
            })
            .last()
    }

    /// Queues a dose resolved at its nominal record (at source row `row`) to be applied at its
    /// shifted `time`: a stop in `breakpoints` there, unless it falls after the subject's last
    /// record.
    pub(crate) fn defer_dose(
        &mut self,
        breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
        row: usize,
        time: &crate::dose_events::EventTime<T>,
        index: usize,
        amount: T,
    ) -> Result<()> {
        let dimension = amount.dimension();
        let shifted = time
            .dual
            .clone()
            .unwrap_or_else(|| T::constant(time.value, dimension));
        self.administered.push((row, shifted.clone()));
        if time.value > self.last {
            return Ok(());
        }
        let time = shifted;
        if let Some(other) = self.generated_at(time.value()) {
            return Err(self.one_sided(time.value(), "a dose at its shifted time", other));
        }
        if time.has_derivatives() {
            self.check_alone(time.value(), "a dose whose lag is a model parameter")?;
            if self.switches.iter().any(|s| s.time.value() == time.value())
                || self
                    .doses
                    .iter()
                    .any(|d| d.time.has_derivatives() && d.time.value() == time.value())
            {
                return Err(self.one_sided(
                    time.value(),
                    "a dose whose lag is a model parameter",
                    "another moving instant",
                ));
            }
        }
        push_stop(breakpoints, time.value(), DOSE_STOP, self.doses.len());
        self.doses.push(DelayedDose {
            time,
            index,
            amount,
            pair: self.pending_pair,
        });
        Ok(())
    }

    /// Refuses a steady-state reset at `time` that would have to cancel a dose the solve holds as
    /// a moving instant (issue #495).
    pub(crate) fn refuse_pending_at(
        &self,
        regimen: Option<&mantra_types::steady_state::SteadyStateRegimen>,
        time: f64,
    ) -> Result<()> {
        use mantra_types::steady_state::SteadyStateMode;
        if !regimen.is_some_and(|regimen| regimen.mode == SteadyStateMode::Replace) {
            return Ok(());
        }
        let pending = self.doses.iter().any(|dose| dose.time.value() > time)
            || self
                .spreads
                .iter()
                .any(|spread| spread.corner(2).value() > time)
            || self
                .infusions
                .iter()
                .any(|infusion| infusion.end.value() > time);
        if pending {
            return Err(MantraError::Unsupported(format!(
                "subject {}: the steady-state reset at {time} would cancel an earlier dose whose \
lag, rate or duration the model supplies and which is still running or on its way there; a \
generic_ode integrated numerically does not cancel one (issue #495)",
                self.subject
            )));
        }
        Ok(())
    }

    /// The administration instant of the deferred dose of source row `row`, with its
    /// derivatives: `None` where that dose was applied at its record.
    pub(crate) fn administered(&self, row: usize) -> Option<&T> {
        self.administered
            .iter()
            .find(|(r, _)| *r == row)
            .map(|(_, time)| time)
    }

    /// What a stop of `breakpoints` is to the jumps: `Some(Some(instant))` for a deferred dose's
    /// (its administration instant, with its derivatives), `Some(None)` for a moving switch's or a
    /// spread dose's corner's, `None` for any other stop.
    pub(crate) fn stop_instant(&self, id: &SemanticId) -> Option<Option<&T>> {
        if let Some(index) = id.0.strip_prefix(DOSE_STOP) {
            return Some(index.parse::<usize>().ok().map(|k| &self.doses[k].time));
        }
        // A generated event is a jump like a deferred dose (issue #326); one that follows a
        // crossing the solve has not reached has no instant yet.
        if let Some(index) = id.0.strip_prefix(GENERATED_STOP) {
            return Some(
                index
                    .parse::<usize>()
                    .ok()
                    .and_then(|k| self.generated[k].time.get()),
            );
        }
        (id.0.starts_with(SWITCH_STOP)
            || id.0.starts_with(SPREAD_STOP)
            || id.0.starts_with(INFUSION_STOP)
            || id.0.starts_with(THRESHOLD_STOP)
            || id.0.starts_with(CONDITION_STOP))
        .then_some(None)
    }

    /// Queues a dose resolved at its nominal record (at `record_time`) whose arrival is spread
    /// over `width` around its shifted `time`: a stop at each corner of its triangle. A window
    /// that would start before the record is refused by name.
    pub(crate) fn defer_spread_dose(
        &mut self,
        breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
        record_time: f64,
        time: &crate::dose_events::EventTime<T>,
        index: usize,
        amount: T,
        width: f64,
    ) -> Result<()> {
        let dimension = amount.dimension();
        let center = time
            .dual
            .clone()
            .unwrap_or_else(|| T::constant(time.value, dimension));
        let spread = SpreadDose {
            index,
            amount,
            center,
            width,
        };
        let start = spread.corner(0).value();
        if start < record_time {
            return Err(MantraError::Unsupported(format!(
                "subject {}: the dose at {record_time} spreads its arrival over {width} around \
{}, so the spread would start at {start}, before the dose's record; a lag_spread needs the lag at \
least half its width (issue #303)",
                self.subject, time.value
            )));
        }
        let number = self.spreads.len();
        for corner in 0..3 {
            let at = spread.corner(corner).value();
            if at > self.last {
                continue;
            }
            // The generated stops are admitted before any dose is resolved, so this check sees
            // every one (issue #326).
            if let Some(other) = self.generated_at(at) {
                return Err(self.one_sided(at, "a corner of a spread dose", other));
            }
            if spread.center.has_derivatives() {
                self.check_alone(at, "a corner of a spread dose")?;
                let taken = self.switches.iter().any(|s| s.time.value() == at)
                    || self
                        .spreads
                        .iter()
                        .any(|other| (0..3).any(|j| other.corner(j).value() == at));
                if taken {
                    return Err(self.one_sided(
                        at,
                        "a corner of a spread dose",
                        "another moving instant",
                    ));
                }
            }
            push_stop(breakpoints, at, SPREAD_STOP, 3 * number + corner);
        }
        self.spreads.push(spread);
        Ok(())
    }

    /// Every spread dose's and dose-input infusion's input to each compartment, `(level, slope)`,
    /// just before or just after `t`.
    fn spread_inputs(&self, t: f64, after: bool, dimension: usize) -> Vec<(T, T)> {
        let mut inputs =
            vec![(T::constant(0.0, dimension), T::constant(0.0, dimension)); self.inputs];
        let spreads = self
            .spreads
            .iter()
            .filter_map(|spread| spread.input(t, after).map(|input| (spread.index, input)));
        let infusions = self.infusions.iter().filter_map(|infusion| {
            infusion
                .input(t, after)
                .map(|input| (infusion.index, input))
        });
        for (index, (level, slope)) in spreads.chain(infusions) {
            let entry = &mut inputs[index];
            entry.0 = entry.0.add(&level);
            entry.1 = entry.1.add(&slope);
        }
        inputs
    }

    /// Queues an infusion resolved at its record (at `record_time`) whose duration or rate the
    /// model supplies (issue #326): `rate` into compartment `index` from `start` to `stop`, a stop
    /// at each end, where the dose inputs change. An end that moves with the parameters is refused
    /// by name where it falls on a record's action, a moving switch, another moving corner or a
    /// generated event, as a lagged dose's instant is.
    pub(crate) fn defer_infusion(
        &mut self,
        breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
        index: usize,
        rate: T,
        start: &crate::dose_events::EventTime<T>,
        stop: &crate::dose_events::EventTime<T>,
    ) -> Result<()> {
        let dimension = rate.dimension();
        let instant = |time: &crate::dose_events::EventTime<T>| {
            time.dual
                .clone()
                .unwrap_or_else(|| T::constant(time.value, dimension))
        };
        let infusion = InfusionInput {
            index,
            rate,
            start: instant(start),
            end: instant(stop),
            pair: self.pending_pair,
        };
        let number = self.infusions.len();
        for corner in 0..2 {
            let at = infusion.corner(corner);
            let value = at.value();
            if value > self.last {
                continue;
            }
            if let Some(other) = self.generated_at(value) {
                return Err(self.one_sided(value, "an end of an infusion", other));
            }
            if at.has_derivatives() {
                self.check_alone(value, "an end of an infusion")?;
                let taken = self.switches.iter().any(|s| s.time.value() == value)
                    || self
                        .spreads
                        .iter()
                        .any(|other| (0..3).any(|j| other.corner(j).value() == value))
                    || self
                        .infusions
                        .iter()
                        .any(|other| (0..2).any(|j| other.corner(j).value() == value));
                if taken {
                    return Err(self.one_sided(
                        value,
                        "an end of an infusion",
                        "another moving instant",
                    ));
                }
            }
            push_stop(breakpoints, value, INFUSION_STOP, 2 * number + corner);
        }
        self.infusions.push(infusion);
        Ok(())
    }

    /// What generated stop, if any, falls at `at`: a generated event or a located threshold
    /// crossing (issue #326). A dose the model places, or a spread dose's corner, is never at one,
    /// whether or not either moves: which one the state sees first is not declared.
    fn generated_at(&self, at: f64) -> Option<&'static str> {
        if self
            .generated
            .iter()
            .any(|event| event.stops && event.value == at)
        {
            Some("a generated event (issues #194, #326)")
        } else if self.roots.iter().any(|root| root.value == at) {
            Some("a located threshold crossing (issues #194, #326)")
        } else {
            None
        }
    }

    /// The instant, with its derivatives, of the jump the solve crossed at `time` where that
    /// instant moves with the parameters: a deferred dose's, a generated event's or a moving
    /// switch's (one instant per time; any other coincidence is refused). Read by a processed
    /// value whose window holds that jump (issue #326), before the due stops are drained.
    pub(crate) fn moving_instant(
        &self,
        breakpoints: &[SeriesCovariateBreakpoint],
        time: f64,
    ) -> Option<T> {
        breakpoints
            .iter()
            .take_while(|bp| bp.time <= time)
            .filter(|bp| bp.time == time)
            .find_map(|bp| {
                let index = bp.value as usize;
                let instant = if bp.id.0.starts_with(DOSE_STOP) {
                    Some(&self.doses[index].time)
                } else if bp.id.0.starts_with(GENERATED_STOP) {
                    self.generated[index].time.get()
                } else if bp.id.0.starts_with(SWITCH_STOP) {
                    Some(&self.switches[index].time)
                } else {
                    None
                };
                instant.filter(|t| t.has_derivatives()).cloned()
            })
    }

    fn check_alone(&self, at: f64, what: &str) -> Result<()> {
        match self.fixed_jumps.iter().find(|(time, _)| *time == at) {
            Some((_, row)) => {
                Err(self.one_sided(at, what, &format!("the dose or reset at source row {row}")))
            }
            None => Ok(()),
        }
    }

    fn one_sided(&self, at: f64, what: &str, other: &str) -> MantraError {
        MantraError::Unsupported(format!(
            "subject {}: {what} of a generic_ode at a time that moves with the parameters falls \
at {at}, together with {other}; its derivative there is one-sided (issue #303)",
            self.subject
        ))
    }

    /// Carries `compartments` across every jump whose stop in `breakpoints` is due at `at_time`
    /// (the time the solve has just reached), and sets the spread doses' input slots in `fixed`
    /// for the segment ahead. Called before the due breakpoints are drained.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cross_due(
        &self,
        model: &ExecutableModelPlan,
        compartment_ids: &[SemanticId],
        breakpoints: &[SeriesCovariateBreakpoint],
        at_time: f64,
        compartments: &mut Vec<T>,
        infusion_rates: &[f64],
        fixed: &mut BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
    ) -> Result<()> {
        self.cross_due_into(
            model,
            compartment_ids,
            breakpoints,
            at_time,
            compartments,
            infusion_rates,
            fixed,
            random,
            None,
        )
    }

    /// [`Self::cross_due`] on an occasion-aware loop (issue #197): where a deferred dose arrives,
    /// or an end of its infusion falls, of the (occasion, period) pair `after.0`, the dynamics
    /// after that instant are those of the pair's own effects `after.1`, and the instant's
    /// derivative carries the switch of parameters there exactly.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cross_due_into(
        &self,
        model: &ExecutableModelPlan,
        compartment_ids: &[SemanticId],
        breakpoints: &[SeriesCovariateBreakpoint],
        at_time: f64,
        compartments: &mut Vec<T>,
        infusion_rates: &[f64],
        fixed: &mut BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        after_pair: Option<LandingPair<'_, T>>,
    ) -> Result<()> {
        let after_random = |pair: Option<(usize, usize)>| match (pair, after_pair) {
            (Some(pair), Some((landing, map))) if pair == landing => Some(map),
            _ => None,
        };
        if self.switches.is_empty()
            && self.doses.is_empty()
            && self.spreads.is_empty()
            && self.infusions.is_empty()
            && self.generated.is_empty()
            && self.roots.is_empty()
            && self.conditions.is_none()
        {
            return Ok(());
        }
        let failure: std::cell::RefCell<Option<MantraError>> = std::cell::RefCell::new(None);
        let dimension = compartments.first().map_or(0, DualNumber::dimension);
        let mut spread_due = false;
        {
            let sides = Sides {
                model,
                compartment_ids,
                infusion_rates,
                fixed,
                random,
                values_only: self.values_only,
            };
            for breakpoint in breakpoints.iter().take_while(|bp| bp.time <= at_time) {
                let index = breakpoint.value as usize;
                if breakpoint.id.0.starts_with(SWITCH_STOP) {
                    let instant = &self.switches[index];
                    let together: Vec<&GeneratedStop<T>> = self
                        .generated
                        .iter()
                        .filter(|event| event.attached_switch == Some(index))
                        .collect();
                    *compartments = sides.cross(
                        &instant.time,
                        compartments,
                        [
                            Side::switch(instant.switch, instant.before_positive),
                            Side::switch(instant.switch, !instant.before_positive),
                        ],
                        |x| {
                            together
                                .iter()
                                .fold(x.to_vec(), |state, event| event.jump.apply(&state))
                        },
                    )?;
                } else if breakpoint.id.0.starts_with(DOSE_STOP) {
                    let dose = &self.doses[index];
                    let after = Side {
                        random: after_random(dose.pair),
                        ..Side::AS_IS
                    };
                    *compartments =
                        sides.cross(&dose.time, compartments, [Side::AS_IS, after], |x| {
                            let mut out = x.to_vec();
                            out[dose.index] = out[dose.index].add(&dose.amount);
                            out
                        })?;
                } else if breakpoint.id.0.starts_with(CONDITION_STOP) {
                    *compartments = self.cross_condition(&sides, index, compartments)?;
                } else if breakpoint.id.0.starts_with(THRESHOLD_STOP) {
                    // A threshold crossing: no state action, but the crossing's own derivatives
                    // are found here, from the state the solve has reached.
                    let root = &self.roots[index];
                    if root.time.get().is_none() {
                        let time = sides.locate(root.rule, root.value, compartments)?;
                        if self.capture_roots {
                            let _ = root.state.set(sides.reach(&time, compartments)?);
                        }
                        let _ = root.time.set(time);
                    }
                } else if breakpoint.id.0.starts_with(GENERATED_STOP) {
                    let event = &self.generated[index];
                    // The event's time, found before the state moves: a located event follows a
                    // crossing already reached. A truncated scope moves it, and its jump, into
                    // the window in force.
                    let time = self.framed(event.root, &self.event_time(index)?)?;
                    let jump = self.framed_jump(event, model, sides.fixed, random, dimension)?;
                    // An event at a moving switch's instant crossed with that switch.
                    let after = std::cell::RefCell::new(None);
                    if let GeneratedJump::StateDose { index, value } = &event.jump {
                        // Its amount, from the state it reads (issue #326): at its trigger, or
                        // just before it at its own instant.
                        let at_trigger = match value.read {
                            mantra_model::model_events::StateRead::AtTrigger => {
                                Some(value.evaluate(model, &self.trigger_state(value.trigger)?)?)
                            }
                            mantra_model::model_events::StateRead::BeforeApplication => None,
                        };
                        *compartments =
                            sides.cross(&time, compartments, [Side::AS_IS, Side::AS_IS], |x| {
                                let mut out = x.to_vec();
                                let amount = match &at_trigger {
                                    Some(amount) => Some(amount.clone()),
                                    None => match value.evaluate(model, x) {
                                        Ok(amount) => Some(amount),
                                        Err(error) => {
                                            failure.borrow_mut().get_or_insert(error);
                                            None
                                        }
                                    },
                                };
                                if let Some(amount) = amount {
                                    out[*index] = out[*index].add(&amount);
                                }
                                *after.borrow_mut() = Some(out.clone());
                                out
                            })?;
                        if let Some(error) = failure.borrow_mut().take() {
                            return Err(error);
                        }
                    } else if event.attached_switch.is_none()
                        && !matches!(event.jump, GeneratedJump::Breakpoint)
                    {
                        *compartments =
                            sides.cross(&time, compartments, [Side::AS_IS, Side::AS_IS], |x| {
                                let out = jump.apply(x);
                                *after.borrow_mut() = Some(out.clone());
                                out
                            })?;
                    } else if event.attached_switch.is_none() {
                        // A breakpoint leaves the state as the flow reaches it, at its instant.
                        *after.borrow_mut() = Some(sides.reach(&time, compartments)?);
                    }
                    if let Some(state) = after.into_inner() {
                        let _ = event.after.set(state);
                    }
                } else if breakpoint.id.0.starts_with(CAPTURE_STOP) {
                    // The state at a record before its action (issue #326); `after_record`
                    // replaces it with the state the action leaves.
                    self.captures
                        .borrow_mut()
                        .insert(index, compartments.clone());
                } else if breakpoint.id.0.starts_with(INFUSION_STOP) {
                    spread_due = true;
                    let infusion = &self.infusions[index / 2];
                    let corner = infusion.corner(index % 2).clone();
                    let before = self.spread_inputs(at_time, false, dimension);
                    let after = self.spread_inputs(at_time, true, dimension);
                    let after_side = Side {
                        random: after_random(infusion.pair),
                        ..Side::inputs(&after)
                    };
                    *compartments = sides.cross(
                        &corner,
                        compartments,
                        [Side::inputs(&before), after_side],
                        |x| x.to_vec(),
                    )?;
                } else if breakpoint.id.0.starts_with(SPREAD_STOP) {
                    spread_due = true;
                    let corner = self.spreads[index / 3].corner(index % 3);
                    let before = self.spread_inputs(at_time, false, dimension);
                    let after = self.spread_inputs(at_time, true, dimension);
                    *compartments = sides.cross(
                        &corner,
                        compartments,
                        [Side::inputs(&before), Side::inputs(&after)],
                        |x| x.to_vec(),
                    )?;
                }
            }
        }
        if spread_due {
            for (index, (level, slope)) in self
                .spread_inputs(at_time, true, dimension)
                .into_iter()
                .enumerate()
            {
                fixed.insert(mantra_model::input_level_id(index), level);
                fixed.insert(mantra_model::input_slope_id(index), slope);
            }
        }
        Ok(())
    }
}

/// The (occasion, period) pair a deferred dose lands in on an occasion-aware loop, with that
/// pair's random effects (issue #197).
pub(crate) type LandingPair<'a, T> = ((usize, usize), &'a BTreeMap<SemanticId, T>);

/// What holds on one side of a jump: a moving switch's side, a spread dose's inputs, or the
/// dynamics as they are.
struct Side<'a, T> {
    switch: Option<(usize, bool)>,
    inputs: Option<&'a [(T, T)]>,
    /// The random effects in force on this side where they are not the loop's (issue #197: the
    /// pair a deferred dose of an occasion-aware loop switches to).
    random: Option<&'a BTreeMap<SemanticId, T>>,
}

impl<T> Clone for Side<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Side<'_, T> {}

impl<'a, T> Side<'a, T> {
    const AS_IS: Self = Self {
        switch: None,
        inputs: None,
        random: None,
    };

    fn switch(index: usize, positive: bool) -> Self {
        Self {
            switch: Some((index, positive)),
            inputs: None,
            random: None,
        }
    }

    fn inputs(inputs: &'a [(T, T)]) -> Self {
        Self {
            switch: None,
            inputs: Some(inputs),
            random: None,
        }
    }
}

/// Whether `breakpoint` is a stop at which [`Jumps::cross_due`] carries the state across a jump
/// or a switch (rather than a covariate's or a clock's change of value).
pub(crate) fn is_jump_stop(breakpoint: &SeriesCovariateBreakpoint) -> bool {
    [
        SWITCH_STOP,
        DOSE_STOP,
        SPREAD_STOP,
        INFUSION_STOP,
        GENERATED_STOP,
        THRESHOLD_STOP,
        CONDITION_STOP,
        CAPTURE_STOP,
    ]
    .iter()
    .any(|prefix| breakpoint.id.0.starts_with(prefix))
}

fn push_stop(
    breakpoints: &mut Vec<SeriesCovariateBreakpoint>,
    time: f64,
    prefix: &str,
    index: usize,
) {
    breakpoints.push(SeriesCovariateBreakpoint {
        time,
        order: None,
        source_row: usize::MAX,
        id: SemanticId(format!("{prefix}{index}")),
        value: index as f64,
        stop_only: true,
    });
    crate::covariates::sort_breakpoints(breakpoints);
}

/// The `lag_spread` width the model declares for `record`'s dose route, if any.
pub(crate) fn lag_spread(
    model: &ExecutableModelPlan,
    record: &mantra_data::EventRecord,
) -> Option<f64> {
    let EventKind::Dose { administration, .. } = &record.event else {
        return None;
    };
    let route = match administration {
        mantra_data::DoseAdministration::Iv => mantra_model::DoseRoute::Iv,
        mantra_data::DoseAdministration::Extravascular => mantra_model::DoseRoute::Extravascular,
    };
    model
        .model
        .dose_sources_for(route)
        .lag_spread
        .map(|spread| spread.width)
}

/// Refuses a plan with a moving switch at an execution path that does not carry one (the
/// occasion-aware loops, where an occasion's random effects would move the instant per occasion).
pub(crate) fn reject(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    if let Some(value) = model.processed.first() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not evaluate {} (issue #317), which only the subject-level \
generic_ode solves carry",
            value.label()
        )));
    }
    if model.has_moving_switches() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not carry a generic_ode switch whose instant moves with the \
parameters (issue #303)"
        )));
    }
    Ok(())
}

/// What the right-hand side reads at a jump.
struct Sides<'a, T> {
    model: &'a ExecutableModelPlan,
    compartment_ids: &'a [SemanticId],
    infusion_rates: &'a [f64],
    fixed: &'a BTreeMap<SemanticId, T>,
    random: &'a BTreeMap<SemanticId, T>,
    values_only: bool,
}

impl<T: DualNumber> Sides<'_, T> {
    /// The right-hand side at `state` and `time`: with moving switch `switch.0` held on side
    /// `switch.1` (positive where its `slope * time + offset` is), or the dynamics as compiled.
    fn rhs(&self, state: &[T], time: &T, side: Side<'_, T>) -> Result<Vec<T>> {
        let dimension = time.dimension();
        let mut at = self.fixed.clone();
        at.insert(mantra_model::time_leaf_synthetic_id(), time.clone());
        if let Some((index, positive)) = side.switch {
            at.insert(
                mantra_model::switch_side_id(index),
                T::constant(if positive { 1.0 } else { 0.0 }, dimension),
            );
        }
        for (index, (level, slope)) in side.inputs.into_iter().flatten().enumerate() {
            at.insert(mantra_model::input_level_id(index), level.clone());
            at.insert(mantra_model::input_slope_id(index), slope.clone());
        }
        let named: BTreeMap<SemanticId, T> = self
            .compartment_ids
            .iter()
            .cloned()
            .zip(state.iter().cloned())
            .collect();
        let mut scratch = Vec::new();
        self.model.ode_tape_forward(
            &at,
            side.random.unwrap_or(self.random),
            &named,
            &mut scratch,
        )?;
        let mut values = (0..state.len())
            .map(|index| self.model.ode_tape_compartment(&scratch, index).cloned())
            .collect::<Result<Vec<_>>>()?;
        for (value, rate) in values.iter_mut().zip(self.infusion_rates) {
            if *rate != 0.0 {
                *value = value.add(&T::constant(*rate, dimension));
            }
        }
        Ok(values)
    }

    /// `expression` at `state` and `time`.
    fn read(&self, expression: &mantra_model::Expression, state: &[T], time: &T) -> Result<T> {
        let mut at = self.fixed.clone();
        at.insert(mantra_model::time_leaf_synthetic_id(), time.clone());
        let named = self
            .compartment_ids
            .iter()
            .cloned()
            .zip(state.iter().cloned())
            .collect();
        self.model
            .evaluate_expression_with_state(expression, &at, self.random, &named)
    }

    /// The state at the moving instant `tau` from `x` at its value, on the dynamics as they are
    /// (issue #326: what an `at_trigger` value reads at a crossing or a breakpoint).
    fn reach(&self, tau: &T, x: &[T]) -> Result<Vec<T>> {
        if !tau.has_derivatives() {
            return Ok(x.to_vec());
        }
        let order = tau.derivative_order();
        let tau0 = T::constant(tau.value(), tau.dimension());
        let delta = tau.subtract(&tau0);
        flow(x, &tau0, &delta, order, &mut |y: &[T], t: &T| {
            self.rhs(y, t, Side::AS_IS)
        })
    }

    /// The instant of the crossing of threshold rule `rule` that the solve has reached at `value`,
    /// with its derivatives ([`Self::locate_root`]).
    fn locate(&self, rule: usize, value: f64, x: &[T]) -> Result<T> {
        let dimension = x.first().map_or(0, DualNumber::dimension);
        if self.values_only && !x.iter().any(DualNumber::has_derivatives) {
            return Ok(T::constant(value, dimension));
        }
        let mantra_model::model_events::CompiledTrigger::Threshold {
            expression,
            threshold,
            ..
        } = &self.model.model_events.rules[rule].trigger
        else {
            unreachable!("a root stop belongs to a threshold rule")
        };
        let named = |state: &[T]| -> BTreeMap<SemanticId, T> {
            self.compartment_ids
                .iter()
                .cloned()
                .zip(state.iter().cloned())
                .collect()
        };
        let g = |state: &[T]| {
            self.model.evaluate_expression_with_state(
                expression,
                self.fixed,
                self.random,
                &named(state),
            )
        };
        let c = match threshold {
            mantra_model::model_events::EventValueSource::Literal { value } => {
                T::constant(*value, dimension)
            }
            mantra_model::model_events::EventValueSource::Individual { id } => self
                .model
                .evaluate_individual_with_state(id, self.fixed, self.random, &BTreeMap::new())?,
            mantra_model::model_events::EventValueSource::Expression { .. } => {
                unreachable!("a threshold is a literal or an individual parameter (compile)")
            }
        };
        self.locate_root(value, x, f64::INFINITY, &|state, _| {
            Ok(g(state)?.subtract(&c))
        })
    }

    /// The root of `g(x(t), t)` along the flow that the solve has reached at `value`, with its
    /// derivatives. The stop fixes its value; they are found in the algebra of the derivative
    /// carrier by the chord iteration `delta <- delta - g(flow(x, delta)) / g'`, each pass fixing
    /// one more order (the same iteration that locates a processed value's extremum or crossing).
    /// Where neither the state nor `g` carries a derivative the instant is the value. The rate `g'`
    /// is measured over a time of at most `longest`.
    fn locate_root(
        &self,
        value: f64,
        x: &[T],
        longest: f64,
        g: &dyn Fn(&[T], &T) -> Result<T>,
    ) -> Result<T> {
        let dimension = x.first().map_or(0, DualNumber::dimension);
        let tau0 = T::constant(value, dimension);
        if !x.iter().any(DualNumber::has_derivatives) && !g(x, &tau0)?.has_derivatives() {
            return Ok(tau0);
        }
        // The rate of `g` along the flow, by a central difference of its value (the chord's
        // slope: its error only slows the iteration, never biases it).
        let velocity = self.rhs(x, &tau0, Side::AS_IS)?;
        let reach = x.iter().map(|v| v.value().abs()).fold(1.0, f64::max);
        let speed = velocity
            .iter()
            .map(|v| v.value().abs())
            .fold(f64::MIN_POSITIVE, f64::max);
        let h = (1e-6 * reach / speed).min(longest);
        let moved = |sign: f64| -> Vec<T> {
            x.iter()
                .zip(&velocity)
                .map(|(a, f)| T::constant(a.value() + sign * h * f.value(), dimension))
                .collect()
        };
        let beside = |sign: f64| -> Result<f64> {
            Ok(g(&moved(sign), &T::constant(value + sign * h, dimension))?.value())
        };
        let slope = (beside(1.0)? - beside(-1.0)?) / (2.0 * h);
        if !(slope.is_finite() && slope != 0.0) {
            return Err(MantraError::Unsupported(format!(
                "the crossing at {value} has no rate along the flow: it is tangential and is \
                 refused (issue #194)"
            )));
        }
        let order = x
            .iter()
            .map(DualNumber::derivative_order)
            .max()
            .unwrap_or(1);
        let mut delta = T::constant(0.0, dimension);
        for _ in 0..=order.max(1) {
            let shifted = flow(x, &tau0, &delta, order, &mut |y: &[T], t: &T| {
                self.rhs(y, t, Side::AS_IS)
            })?;
            let residual = g(&shifted, &tau0.add(&delta))?;
            delta = delta.subtract(&residual.scale(1.0 / slope));
            // The stop fixes the value; only the derivatives of the instant move.
            delta = delta.add(&T::constant(-delta.value(), dimension));
        }
        Ok(tau0.add(&delta))
    }

    /// `Phi+_{-delta}(J(Phi-_{delta}(x)))` at the instant `tau` (module docs), with `sides` what
    /// holds before and after it and `jump` the state's jump `J` there.
    fn cross(
        &self,
        tau: &T,
        x: &[T],
        sides: [Side<'_, T>; 2],
        jump: impl Fn(&[T]) -> Vec<T>,
    ) -> Result<Vec<T>> {
        // A flow for a time of value zero moves derivatives alone (`x + 0 * integral`, the bits of
        // `x` but for a negative zero): a value-only solve reads none of them.
        let negative_zero = |v: &T| v.value() == 0.0 && v.value().is_sign_negative();
        if !tau.has_derivatives() || (self.values_only && !x.iter().any(negative_zero)) {
            return Ok(jump(x));
        }
        let order = tau.derivative_order();
        let tau0 = T::constant(tau.value(), tau.dimension());
        let delta = tau.subtract(&tau0);
        let [before, after] = sides;
        let reached = flow(x, &tau0, &delta, order, &mut |y: &[T], t: &T| {
            self.rhs(y, t, before)
        })?;
        flow(
            &jump(&reached),
            tau,
            &delta.scale(-1.0),
            order,
            &mut |y: &[T], t: &T| self.rhs(y, t, after),
        )
    }
}

/// A right-hand side `rhs(state, time)`.
pub(crate) type Rhs<'a, T> = dyn FnMut(&[T], &T) -> Result<Vec<T>> + 'a;

/// The flow of `y' = rhs(y, t)` from `x` at time `start` for the time `duration`, exact in the
/// algebra of a carrier of order `order` when `duration` has value zero (module docs).
pub(crate) fn flow<T: DualNumber>(
    x: &[T],
    start: &T,
    duration: &T,
    order: usize,
    rhs: &mut Rhs<'_, T>,
) -> Result<Vec<T>> {
    let k = order.max(1);
    let nodes: Vec<f64> = (0..=k).map(|j| j as f64 / k as f64).collect();
    let weights = integration_weights(&nodes);
    let times: Vec<T> = nodes
        .iter()
        .map(|node| start.add(&duration.scale(*node)))
        .collect();
    let mut points: Vec<Vec<T>> = vec![x.to_vec(); k + 1];
    for _ in 0..k {
        let slopes = points
            .iter()
            .zip(&times)
            .map(|(point, time)| rhs(point, time))
            .collect::<Result<Vec<_>>>()?;
        points = weights
            .iter()
            .map(|row| {
                (0..x.len())
                    .map(|c| {
                        let mut integral = slopes[0][c].scale(row[0]);
                        for (slope, weight) in slopes.iter().zip(row).skip(1) {
                            integral = integral.add(&slope[c].scale(*weight));
                        }
                        x[c].add(&duration.multiply(&integral))
                    })
                    .collect()
            })
            .collect();
    }
    Ok(points.pop().expect("at least two nodes"))
}

/// `W[j][i] = integral from 0 to nodes[j] of the i-th Lagrange basis polynomial on `nodes``,
/// by three-point Gauss-Legendre quadrature, exact for the basis's degree (at most five).
fn integration_weights(nodes: &[f64]) -> Vec<Vec<f64>> {
    assert!(
        nodes.len() <= 6,
        "a derivative carrier of order at most five"
    );
    let half_width = 15f64.sqrt() / 10.0;
    let rule = [
        (0.5 - half_width, 5.0 / 18.0),
        (0.5, 8.0 / 18.0),
        (0.5 + half_width, 5.0 / 18.0),
    ];
    let basis = |i: usize, r: f64| -> f64 {
        nodes
            .iter()
            .enumerate()
            .filter(|(m, _)| *m != i)
            .map(|(_, node)| (r - node) / (nodes[i] - node))
            .product()
    };
    nodes
        .iter()
        .map(|upper| {
            (0..nodes.len())
                .map(|i| {
                    upper
                        * rule
                            .iter()
                            .map(|(point, weight)| weight * basis(i, upper * point))
                            .sum::<f64>()
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::{ForwardValue, SecondOrderDual};

    #[test]
    fn the_integration_weights_integrate_each_basis_polynomial_exactly() {
        let nodes = [0.0, 0.25, 0.5, 0.75, 1.0];
        let weights = integration_weights(&nodes);
        // Row j integrates every polynomial of degree at most four exactly: r^3 from 0 to node_j.
        for (j, row) in weights.iter().enumerate() {
            let quadrature: f64 = row
                .iter()
                .zip(&nodes)
                .map(|(weight, node)| weight * node.powi(3))
                .sum();
            assert!((quadrature - nodes[j].powi(4) / 4.0).abs() < 1e-15);
        }
    }

    /// `y' = a y` from `y0` for a time `delta` with value zero: the exact flow is
    /// `y0 exp(a delta)`, whose derivatives in `delta`'s coordinate are `a^n y0` per order.
    #[test]
    fn the_flow_is_exact_to_the_carriers_order() {
        let a = -0.7;
        let y0 = 3.0;
        let first = flow(
            &[ForwardValue::constant(y0, 1)],
            &ForwardValue::constant(2.0, 1),
            &ForwardValue {
                value: 0.0,
                derivatives: vec![1.0],
            },
            1,
            &mut |y: &[ForwardValue], _t: &ForwardValue| Ok(vec![y[0].scale(a)]),
        )
        .unwrap();
        assert_eq!(first[0].value, y0);
        assert!((first[0].derivatives[0] - a * y0).abs() < 1e-15);

        let mut delta = SecondOrderDual::constant(0.0, 1);
        delta.gradient[0] = 1.0;
        let second = flow(
            &[SecondOrderDual::constant(y0, 1)],
            &SecondOrderDual::constant(2.0, 1),
            &delta,
            2,
            &mut |y: &[SecondOrderDual], _t: &SecondOrderDual| Ok(vec![y[0].scale(a)]),
        )
        .unwrap();
        assert!((second[0].gradient[0] - a * y0).abs() < 1e-14);
        assert!((second[0].hessian[0][0] - a * a * y0).abs() < 1e-14);
    }

    /// A non-autonomous right-hand side `y' = t` from time 2: the flow is `y0 + 2 delta +
    /// delta^2 / 2`, so its second derivative in `delta` is one.
    #[test]
    fn the_flow_reads_the_time_along_it() {
        let mut delta = SecondOrderDual::constant(0.0, 1);
        delta.gradient[0] = 1.0;
        let out = flow(
            &[SecondOrderDual::constant(1.0, 1)],
            &SecondOrderDual::constant(2.0, 1),
            &delta,
            2,
            &mut |_y: &[SecondOrderDual], t: &SecondOrderDual| Ok(vec![t.clone()]),
        )
        .unwrap();
        assert!((out[0].gradient[0] - 2.0).abs() < 1e-14);
        assert!((out[0].hessian[0][0] - 1.0).abs() < 1e-14);
    }
}
