//! Explicit `generic_ode` solves of many (subject, latent vector) items handed to a back end
//! together (issues #425, #88).
//!
//! An item is one [`crate::observation_nll_at_eta`]. Its cost is its solves: a run of the
//! subject's schedule from its first record to its last, with the doses between. The back end
//! returns the state at every time a solve ends or reports, and the item is then evaluated by the
//! engine's own value pass, which takes its solves' states from there and does everything else
//! itself: covariates, doses, read-outs, scoring and every refusal.
//!
//! The leaves and the start of an item are those the engine's pass gives its first solve (the
//! pass is run to there and stopped). A state is taken only by a solve whose tolerances, leaves,
//! inflows, start and targets are, bit for bit, those the back end solved from; any other solve
//! is the engine's own. The contract on a back end is so the drive's bits alone
//! ([`crate::explicit_flat`]'s, per lane), and an item it does not finish is solved by the
//! engine, which says why where it fails too.
//!
//! A plan or a subject is refused by name ([`OdeBatchRefusal`]) where its solves depend on more
//! than the item's leaves, its start and a schedule every item of the subject shares.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::lanes::recorded::{ScalarProgram, ScalarScratch};
use mantra_model::{
    CompiledComponent, CompiledGenericOdeDosing, ExecutableModelPlan, ForwardValue,
    GenericOdeSolverMethod, GenericOdeSolverPolicy, TapeIdentity,
};
use mantra_types::{MantraError, Result, SemanticId};

pub use crate::explicit_flat::ExplicitTableau;

/// Why a plan or a subject has no batched solve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OdeBatchRefusal {
    /// The plan or the solver policy.
    Plan(String),
    /// This subject's records.
    Subject(String),
}

impl std::fmt::Display for OdeBatchRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Plan(why) | Self::Subject(why) => write!(formatter, "{why}"),
        }
    }
}

/// The equations every lane of a batch solves.
#[derive(Debug, Clone)]
pub struct OdeBatchProblem {
    /// The right-hand side, by what it computes: a solve of a plan with another tape is not this
    /// problem's.
    pub tape: TapeIdentity,
    /// Recorded right-hand sides, one per path met: an arm whose guards hold gives the walk's
    /// bits, and a lane none of them holds for is not this back end's.
    pub arms: Vec<ScalarProgram>,
    /// An arm's inputs before its state: the tape's fixed and random leaves, `entries` each.
    pub leaves: usize,
    /// The compartment of each state leaf an arm reads after them.
    pub state_compartments: Vec<usize>,
    pub compartments: usize,
    /// Numbers held per compartment: its amount, then its derivatives.
    pub entries: usize,
    pub method: GenericOdeSolverMethod,
    pub pair: ExplicitTableau,
    pub relative_tolerance: f64,
    pub absolute_tolerances: Vec<f64>,
    pub step_budget: usize,
}

/// One operation of a subject's schedule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OdeOperation {
    /// Solves from the lane's time to `times[first..first + count]`, the state reported at each.
    Solve { first: usize, count: usize },
    /// Adds a constant amount to a compartment.
    Jump { compartment: usize, amount: f64 },
    /// Sets the constant inflow into a compartment.
    Rate { compartment: usize, rate: f64 },
    /// Sets one of the lane's leaves: a covariate's step.
    Leaf { leaf: usize, value: f64 },
}

/// What every lane of one subject does.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OdeSchedule {
    pub start: f64,
    pub operations: Vec<OdeOperation>,
    /// The solves' targets in order.
    pub times: Vec<f64>,
}

/// The lanes of a batch.
#[derive(Debug, Clone, Default)]
pub struct OdeLanes {
    pub schedules: Vec<OdeSchedule>,
    /// Per lane, its schedule.
    pub schedule: Vec<usize>,
    /// Per lane in turn, its leaves and its start state.
    pub leaves: Vec<f64>,
    pub starts: Vec<f64>,
}

/// How a lane ended at the back end.
#[derive(Debug, Clone, PartialEq)]
pub enum LaneEnd {
    /// Every target's state is returned.
    Done,
    /// No arm held at this state, in this operation of the schedule: recording one there may
    /// answer it.
    NoArm { state: Vec<f64>, operation: usize },
    /// Anything else. The engine solves the item.
    Unfinished(&'static str),
}

/// A lane's end and its states, target by target (`compartments * entries` numbers each).
#[derive(Debug, Clone, PartialEq)]
pub struct LaneStates {
    pub end: LaneEnd,
    pub states: Vec<f64>,
}

/// A back end that solves lanes together with the engine's bits.
pub trait OdeBatchBackend: Send + Sync {
    fn name(&self) -> String;
    /// The seconds spent so far on what a second run of the same work would not repeat: starting
    /// the device and compiling.
    fn start_seconds(&self) -> f64 {
        0.0
    }
    /// One result per lane, in order. `Err` where the back end itself failed or has no form of
    /// the problem: the whole batch is then the engine's.
    fn solve(
        &self,
        problem: &OdeBatchProblem,
        lanes: &OdeLanes,
    ) -> std::result::Result<Vec<LaneStates>, String>;
}

/// What a pass's solves meet on this thread.
enum Active {
    /// The first solve's inputs are kept and the pass is stopped there.
    Capture(Arc<OdeBatchProblem>, Option<Captured>),
    Replay(Replay),
}

struct Captured {
    leaves: Vec<f64>,
    start: Vec<f64>,
    time: f64,
}

/// A lane's states and where the pass is in them.
struct Replay {
    problem: Arc<OdeBatchProblem>,
    schedule: Arc<OdeSchedule>,
    leaves: Vec<f64>,
    states: Vec<f64>,
    /// What the back end solves the next operation from.
    time: f64,
    state: Vec<f64>,
    rates: Vec<f64>,
    operation: usize,
    /// What a solve did not share with the schedule's. From there on the pass solves for itself.
    differs: Option<&'static str>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Active>> = const { RefCell::new(None) };
}

/// Runs `work` with `active` in force on this thread and returns what is left of it.
fn under<R>(active: Active, work: impl FnOnce() -> R) -> (R, Option<Active>) {
    struct Restore(Option<Active>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.with(|held| *held.borrow_mut() = self.0.take());
        }
    }
    let restore = Restore(ACTIVE.with(|held| held.borrow_mut().replace(active)));
    let result = work();
    let left = ACTIVE.with(|held| held.borrow_mut().take());
    drop(restore);
    (result, left)
}

/// A value-only solve as [`crate::ode`] is about to run it.
pub(crate) struct Solve<'a> {
    pub(crate) method: GenericOdeSolverMethod,
    pub(crate) relative_tolerance: f64,
    pub(crate) absolute_tolerances: &'a [f64],
    pub(crate) step_budget: usize,
    pub(crate) plan: &'a ExecutableModelPlan,
    pub(crate) fixed: &'a BTreeMap<SemanticId, ForwardValue>,
    pub(crate) random: &'a BTreeMap<SemanticId, ForwardValue>,
    pub(crate) start: &'a [ForwardValue],
    pub(crate) rates: &'a [f64],
    pub(crate) time: f64,
    pub(crate) targets: &'a [f64],
}

fn same(a: impl Iterator<Item = f64>, b: &[f64]) -> bool {
    a.map(f64::to_bits)
        .eq(b.iter().map(|value| value.to_bits()))
}

impl Solve<'_> {
    fn is_of(&self, problem: &OdeBatchProblem) -> bool {
        self.plan.ode_tape_identity() == Some(problem.tape)
            && self.method == problem.method
            && self.relative_tolerance.to_bits() == problem.relative_tolerance.to_bits()
            && self.step_budget == problem.step_budget
            && same(
                self.absolute_tolerances.iter().copied(),
                &problem.absolute_tolerances,
            )
    }

    /// The tape's leaves in its own order; `None` where one is not given.
    fn leaves(&self) -> Option<Vec<f64>> {
        let (fixed, random, _) = self.plan.ode_tape_leaf_ids()?;
        let value = |map: &BTreeMap<SemanticId, ForwardValue>, id: &SemanticId| match map.get(id) {
            Some(value) => Some(value.value),
            // An unset dose-input slot is no input (issue #197).
            None => mantra_model::is_dose_input_slot(id).then_some(0.0),
        };
        fixed
            .iter()
            .map(|id| value(self.fixed, id))
            .chain(random.iter().map(|id| value(self.random, id)))
            .collect()
    }
}

/// The states of `solve` at its targets where a back end holds them. `Err` stops a pass whose
/// first solve is all that is asked of it; its result is never read.
pub(crate) fn solved(solve: &Solve<'_>) -> Option<Result<Vec<Vec<f64>>>> {
    ACTIVE.with(|active| {
        let mut active = active.borrow_mut();
        match active.as_mut()? {
            Active::Capture(problem, captured) => {
                if !solve.is_of(problem) {
                    return None;
                }
                *captured = Some(Captured {
                    leaves: solve.leaves()?,
                    start: solve.start.iter().map(|value| value.value).collect(),
                    time: solve.time,
                });
                Some(Err(MantraError::Numerical(
                    "the pass was stopped at its first solve".into(),
                )))
            }
            Active::Replay(replay) if replay.differs.is_some() => None,
            Active::Replay(replay) => replay.take(solve).map(Ok),
        }
    })
}

impl Replay {
    fn take(&mut self, solve: &Solve<'_>) -> Option<Vec<Vec<f64>>> {
        let (first, count) = loop {
            let operation = *self.schedule.operations.get(self.operation)?;
            self.operation += 1;
            match operation {
                OdeOperation::Jump {
                    compartment,
                    amount,
                } => self.state[compartment] += amount,
                OdeOperation::Rate { compartment, rate } => self.rates[compartment] = rate,
                OdeOperation::Leaf { leaf, value } => self.leaves[leaf] = value,
                OdeOperation::Solve { first, count } => break (first, count),
            }
        };
        let times = &self.schedule.times[first..first + count];
        let differs = if !solve.is_of(&self.problem) {
            Some("tolerances")
        } else if solve.time.to_bits() != self.time.to_bits()
            || !same(solve.targets.iter().copied(), times)
        {
            Some("times")
        } else if !same(solve.rates.iter().copied(), &self.rates) {
            Some("inflows")
        } else if !same(solve.start.iter().map(|value| value.value), &self.state) {
            Some("start")
        } else if !solve
            .leaves()
            .is_some_and(|leaves| same(leaves.into_iter(), &self.leaves))
        {
            Some("leaves")
        } else {
            None
        };
        if differs.is_some() {
            self.differs = differs;
            return None;
        }
        let width = self.problem.compartments;
        let out: Vec<Vec<f64>> = (first..first + count)
            .map(|at| self.states[at * width..(at + 1) * width].to_vec())
            .collect();
        self.time = times[count - 1];
        self.state.clone_from(&out[count - 1]);
        Some(out)
    }

    fn finished(&self) -> bool {
        self.schedule.operations[self.operation..]
            .iter()
            .all(|operation| !matches!(operation, OdeOperation::Solve { .. }))
    }
}

/// The schedule of `subject` under `plan`, the same for every latent vector.
fn schedule(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> std::result::Result<OdeSchedule, OdeBatchRefusal> {
    let refused = |why: &str| OdeBatchRefusal::Subject(why.into());
    let failed = |error: mantra_types::MantraError| OdeBatchRefusal::Subject(error.to_string());
    let CompiledComponent::GenericOde(ode) = &plan.kernel else {
        return Err(OdeBatchRefusal::Plan(
            "the plan has no generic_ode component".into(),
        ));
    };
    if !crate::covariates::resolve_subject_smooth_covariates(plan, subject)
        .map_err(failed)?
        .is_empty()
    {
        return Err(refused("a covariate varies smoothly within the subject"));
    }
    // The steps the pass enters after its start, each at a stop of its own; those at the start are
    // in the leaves of its first solve.
    let mut steps = crate::covariates::generic_ode_breakpoints(plan, subject).map_err(failed)?;
    if steps.iter().any(|step| step.stop_only) {
        return Err(refused("the dynamics switch in time"));
    }
    steps.retain(|step| step.time > subject.state_start());
    let mut steps = steps.into_iter().peekable();
    let Some((leaves, _, _)) = plan.ode_tape_leaf_ids() else {
        return Err(OdeBatchRefusal::Plan(
            "the plan has no right-hand-side tape".into(),
        ));
    };
    let lowered = crate::dose_events::events_for_execution(plan, subject).map_err(failed)?;
    let mut out = OdeSchedule {
        start: subject.state_start(),
        ..Default::default()
    };
    let mut time = out.start;
    let mut rates = vec![0.0; ode.compartments.len()];
    let events = &lowered.events;
    let mut i = 0;
    while i < events.len() {
        let first = i;
        let due = steps.peek().map(|step| step.time);
        while i < events.len()
            && crate::ode::is_observation_like(&events[i].event)
            && due.is_none_or(|due| due > events[i].time)
        {
            i += 1;
        }
        if let Some(due) = due.filter(|&due| i == first && due <= events[i].time) {
            if due > time {
                out.operations.push(OdeOperation::Solve {
                    first: out.times.len(),
                    count: 1,
                });
                out.times.push(due);
                time = due;
            }
            while let Some(step) = steps.next_if(|step| step.time <= due) {
                // A covariate the right-hand side does not read stops the solve all the same.
                if let Some(leaf) = leaves.iter().position(|id| *id == step.id) {
                    out.operations.push(OdeOperation::Leaf {
                        leaf,
                        value: step.value,
                    });
                }
            }
            continue;
        }
        // The targets of one solve: a run of observations less those at its start, or the time
        // of the record that acts.
        let record = &events[if i > first { i - 1 } else { i }];
        if events[first].time < time {
            return Err(refused("the events are not time ordered"));
        }
        let run = if i > first { first..i } else { i..i + 1 };
        let from = out.times.len();
        out.times.extend(
            events[run]
                .iter()
                .map(|r| r.time)
                .skip_while(|&t| t == time),
        );
        if out.times.len() > from {
            out.operations.push(OdeOperation::Solve {
                first: from,
                count: out.times.len() - from,
            });
        }
        time = record.time;
        if i > first {
            continue;
        }
        match &record.event {
            EventKind::StateStart { .. } => {}
            EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. } => {
                use crate::ode::OdeDoseEffect as Effect;
                match crate::ode::static_dose_effect(ode, &record.event).map_err(failed)? {
                    Some(Effect::Jump { index, amount }) => {
                        out.operations.push(OdeOperation::Jump {
                            compartment: index,
                            amount,
                        });
                    }
                    Some(Effect::InflowStart { index, rate }) => {
                        crate::ode::start_inflow(&mut rates, index, rate);
                        out.operations.push(OdeOperation::Rate {
                            compartment: index,
                            rate: rates[index],
                        });
                    }
                    Some(Effect::InflowStop { index, rate }) => {
                        crate::ode::stop_inflow(&mut rates, index, rate).map_err(failed)?;
                        out.operations.push(OdeOperation::Rate {
                            compartment: index,
                            rate: rates[index],
                        });
                    }
                    _ => return Err(refused("a dose has no constant effect")),
                }
            }
            _ => return Err(refused("a record's action depends on the item")),
        }
        i += 1;
    }
    // A lane starts where its first solve does: a dose before it is in the start already.
    let solve = |operation: &OdeOperation| matches!(operation, OdeOperation::Solve { .. });
    let first = out.operations.iter().position(solve).unwrap_or(0);
    let mut at = 0;
    out.operations.retain(|operation| {
        at += 1;
        at > first || !matches!(operation, OdeOperation::Jump { .. })
    });
    Ok(out)
}

/// Each subject's schedule. Subjects whose schedules are the same bits share one.
fn schedules(
    subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
) -> Vec<std::result::Result<Arc<OdeSchedule>, OdeBatchRefusal>> {
    let found = mantra_exec::map(mantra_exec::Axis::Subject, subjects, |(plan, subject)| {
        schedule(plan, subject).map(|schedule| (schedule.bits(), schedule))
    });
    let mut known = HashMap::new();
    found
        .into_iter()
        .map(|found| {
            found.map(|(bits, schedule)| {
                Arc::clone(known.entry(bits).or_insert_with(|| Arc::new(schedule)))
            })
        })
        .collect()
}

impl OdeSchedule {
    /// Everything it holds, told apart as a solve tells it apart: by its bits.
    fn bits(&self) -> Vec<u64> {
        // Named one by one, so that a new field cannot be left out.
        let Self {
            start,
            operations,
            times,
        } = self;
        let of_operations = operations.iter().flat_map(|operation| {
            let (kind, at, rest) = match *operation {
                OdeOperation::Solve { first, count } => (0, first, count as u64),
                OdeOperation::Jump {
                    compartment,
                    amount,
                } => (1, compartment, amount.to_bits()),
                OdeOperation::Rate { compartment, rate } => (2, compartment, rate.to_bits()),
                OdeOperation::Leaf { leaf, value } => (3, leaf, value.to_bits()),
            };
            [kind, at as u64, rest]
        });
        [start.to_bits(), operations.len() as u64]
            .into_iter()
            .chain(of_operations)
            .chain(times.iter().map(|time| time.to_bits()))
            .collect()
    }
}

/// What a back end is asked once per plan: the policy's pair and tolerances, no arm recorded yet.
fn problem(
    plan: &ExecutableModelPlan,
    solver: &GenericOdeSolverPolicy,
) -> std::result::Result<OdeBatchProblem, OdeBatchRefusal> {
    let refused = |why: &str| Err(OdeBatchRefusal::Plan(why.into()));
    let CompiledComponent::GenericOde(ode) = &plan.kernel else {
        return refused("the plan has no generic_ode component");
    };
    let Some(pair) = crate::tsit45_jet::ExplicitPair::of(solver.value_only) else {
        return refused(
            "the value-only ODE method is not an explicit pair a batch steps (tsit45_jet, vern7_jet)",
        );
    };
    if plan.has_delays()
        || ode.algebraic.is_some()
        || !matches!(ode.dosing, CompiledGenericOdeDosing::Direct { .. })
        || !plan.model_events.is_empty()
        || !plan.processed.is_empty()
    {
        return refused("the plan's solves depend on more than their start and a fixed schedule");
    }
    let failed = |error: mantra_types::MantraError| OdeBatchRefusal::Plan(error.to_string());
    let integration = crate::ode::Integration::of(solver).map_err(failed)?;
    if integration.affine_split {
        return refused("the affine split is not batched");
    }
    let Some((fixed, random, states)) = plan.ode_tape_leaf_ids() else {
        return refused("the plan has no right-hand-side tape");
    };
    let state_compartments = states
        .iter()
        .map(|id| ode.compartments.iter().position(|other| other == id))
        .collect::<Option<Vec<_>>>();
    let Some(state_compartments) = state_compartments else {
        return refused("the tape reads a state that is no compartment");
    };
    let Some(tape) = plan.ode_tape_identity() else {
        return refused("the plan has no right-hand-side tape");
    };
    Ok(OdeBatchProblem {
        tape,
        arms: Vec::new(),
        leaves: fixed.len() + random.len(),
        state_compartments,
        compartments: ode.compartments.len(),
        entries: 1,
        method: solver.value_only,
        pair: pair.tableau().clone(),
        relative_tolerance: integration.rtol,
        absolute_tolerances: integration
            .atol_for_states(&ode.compartments)
            .map_err(failed)?,
        step_budget: integration.step_budget,
    })
}

/// The most paths of a right-hand side a batch records. A lane on another is the engine's.
const MAX_ARMS: usize = 16;

/// What became of a batch's items. Every item is in exactly one count.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OdeBatchReport {
    /// Items every solve of which was the back end's.
    pub solved: usize,
    /// Items the engine solved, by reason.
    pub engine: BTreeMap<String, usize>,
    /// Wall seconds of the items' passes up to their first solve, of the back end, and of their
    /// passes over its answers.
    pub seconds: [f64; 3],
}

impl OdeBatchReport {
    pub fn add(&mut self, other: &Self) {
        self.solved += other.solved;
        for (sum, seconds) in self.seconds.iter_mut().zip(other.seconds) {
            *sum += seconds;
        }
        for (reason, count) in &other.engine {
            *self.engine.entry(reason.clone()).or_default() += count;
        }
    }
}

/// A plan's batched solves at one back end. The arms recorded for one batch serve the next.
pub struct OdeBatch {
    backend: Arc<dyn OdeBatchBackend>,
    problem: Mutex<Arc<OdeBatchProblem>>,
}

enum Item<R> {
    Lane(Captured),
    Done(R, String),
}

impl OdeBatch {
    pub fn new(
        backend: Arc<dyn OdeBatchBackend>,
        plan: &ExecutableModelPlan,
        solver: &GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, OdeBatchRefusal> {
        Ok(Self {
            backend,
            problem: Mutex::new(Arc::new(problem(plan, solver)?)),
        })
    }

    /// `work` of every item, in order: `items` names each one's subject among `subjects`, each
    /// beside the plan its items are evaluated under, and `work` runs that subject's value pass (one [`crate::observation_nll_at_eta`], or one
    /// simulation) under the plan and the solver policy this batch was made for, on the calling
    /// thread. The results are `work`'s own whatever the back end does. A subject with no batched
    /// solve is the engine's, with the refusal as its reason.
    pub fn evaluate<R: Send>(
        &self,
        subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
        items: &[usize],
        work: impl Fn(usize) -> R + Sync + Send,
    ) -> (Vec<R>, OdeBatchReport) {
        let mut clock = std::time::Instant::now();
        let mut lap = || std::mem::replace(&mut clock, std::time::Instant::now()).elapsed();
        let mut problem = self.problem.lock().expect("the batch's problem").clone();
        let mut split = mantra_exec::split::Lap::start();
        let schedules = schedules(subjects);
        split.end("batch: schedules");
        let indices: Vec<usize> = (0..items.len()).collect();
        let captured = mantra_exec::map(mantra_exec::Axis::Point, &indices, |&item| {
            let start = match &schedules[items[item]] {
                Ok(schedule) => schedule.start,
                Err(refusal) => return Item::Done(work(item), refusal.to_string()),
            };
            let (result, left) = under(Active::Capture(problem.clone(), None), || work(item));
            match left {
                Some(Active::Capture(_, Some(found)))
                    if found.time.to_bits() == start.to_bits() =>
                {
                    Item::Lane(found)
                }
                // Stopped at a solve that is not the schedule's: nothing of that pass is kept.
                Some(Active::Capture(_, Some(_))) => {
                    Item::Done(work(item), "the first solve is not the schedule's".into())
                }
                _ => Item::Done(result, "the item has no solve of this kind".into()),
            }
        });
        let captured_in = lap();
        split.end("batch: passes to the first solve");
        let lanes: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&item| matches!(captured[item], Item::Lane(_)))
            .collect();
        let lane = |item: usize| match &captured[item] {
            Item::Lane(found) => found,
            Item::Done(..) => unreachable!("a lane's item"),
        };
        let mut outcomes: Vec<Option<std::result::Result<Vec<f64>, String>>> =
            items.iter().map(|_| None).collect();
        let mut pending = lanes;
        if let (Some(&first), true) = (pending.first(), problem.arms.is_empty()) {
            self.record_arm(
                subjects[items[first]].0,
                &mut problem,
                &lane(first).leaves,
                &lane(first).start,
            );
        }
        while !pending.is_empty() {
            let mut request = OdeLanes::default();
            // Lanes of one schedule share it, whichever subjects or plans they are of.
            let mut place = BTreeMap::new();
            for &item in &pending {
                let schedule = schedules[items[item]].as_ref().expect("a lane's schedule");
                let at = *place.entry(Arc::as_ptr(schedule)).or_insert_with(|| {
                    request.schedules.push((**schedule).clone());
                    request.schedules.len() - 1
                });
                request.schedule.push(at);
                request.leaves.extend_from_slice(&lane(item).leaves);
                request.starts.extend_from_slice(&lane(item).start);
            }
            split.end("batch: request");
            let answer = self.backend.solve(&problem, &request);
            split.end("batch: back end");
            let solved = match answer {
                Ok(solved) if solved.len() == pending.len() => solved,
                Ok(_) => {
                    let why = format!("{} did not answer every lane", self.backend.name());
                    pending
                        .iter()
                        .for_each(|&item| outcomes[item] = Some(Err(why.clone())));
                    break;
                }
                Err(why) => {
                    pending
                        .iter()
                        .for_each(|&item| outcomes[item] = Some(Err(why.clone())));
                    break;
                }
            };
            let known = problem.arms.len();
            let mut again = Vec::new();
            for (&item, solved) in pending.iter().zip(solved) {
                match solved.end {
                    LaneEnd::Done => outcomes[item] = Some(Ok(solved.states)),
                    LaneEnd::Unfinished(why) => outcomes[item] = Some(Err(why.into())),
                    LaneEnd::NoArm { state, operation } => {
                        let schedule = schedules[items[item]].as_ref().expect("a lane's schedule");
                        let leaves = leaves_in(schedule, operation, &lane(item).leaves);
                        if self.answered(&problem, known, &leaves, &state)
                            || self.record_arm(
                                subjects[items[item]].0,
                                &mut problem,
                                &leaves,
                                &state,
                            )
                        {
                            again.push(item);
                        } else {
                            outcomes[item] =
                                Some(Err("no recorded path of the right-hand side".into()));
                        }
                    }
                }
            }
            pending = again;
            split.end("batch: answers");
        }
        *self.problem.lock().expect("the batch's problem") = problem.clone();
        let solved_in = lap();
        let passes: Vec<_> = captured
            .into_iter()
            .zip(outcomes)
            .map(|pass| Mutex::new(Some(pass)))
            .collect();
        let finished = mantra_exec::map(mantra_exec::Axis::Point, &indices, |&item| {
            let pass = passes[item].lock().expect("one pass an item").take();
            match pass.expect("one pass an item") {
                (Item::Done(result, why), _) => (result, Some(why)),
                (Item::Lane(found), Some(Ok(states))) => {
                    let schedule = schedules[items[item]].as_ref().expect("a lane's schedule");
                    let replay = Replay {
                        problem: problem.clone(),
                        schedule: schedule.clone(),
                        states,
                        time: found.time,
                        state: found.start,
                        rates: vec![0.0; problem.compartments],
                        leaves: found.leaves,
                        operation: 0,
                        differs: None,
                    };
                    let (result, left) = under(Active::Replay(replay), || work(item));
                    let why = match left {
                        Some(Active::Replay(replay)) => match replay.differs {
                            Some(what) => Some(format!("a solve's {what} are not the schedule's")),
                            None if replay.finished() => None,
                            None => Some("the pass has fewer solves than the schedule".into()),
                        },
                        _ => unreachable!("the replay in force"),
                    };
                    (result, why)
                }
                (Item::Lane(_), outcome) => {
                    let why = match outcome {
                        Some(Err(why)) => why,
                        _ => "the back end was not asked".into(),
                    };
                    (work(item), Some(why))
                }
            }
        });
        split.end("batch: passes over the answers");
        let mut report = OdeBatchReport::default();
        let results = finished
            .into_iter()
            .map(|(result, why)| {
                match why {
                    None => report.solved += 1,
                    Some(why) => *report.engine.entry(why).or_default() += 1,
                }
                result
            })
            .collect();
        report.seconds = [captured_in, solved_in, lap()].map(|time| time.as_secs_f64());
        split.end("batch: results");
        (results, report)
    }

    /// Whether an arm recorded since the back end was asked answers at `state`.
    fn answered(
        &self,
        problem: &OdeBatchProblem,
        known: usize,
        leaves: &[f64],
        state: &[f64],
    ) -> bool {
        let inputs = arm_inputs(problem, leaves, state);
        problem.arms[known..]
            .iter()
            .any(|arm| answers(arm, &inputs))
    }

    fn record_arm(
        &self,
        plan: &ExecutableModelPlan,
        problem: &mut Arc<OdeBatchProblem>,
        leaves: &[f64],
        state: &[f64],
    ) -> bool {
        let Some((fixed, _, _)) = plan.ode_tape_leaf_ids() else {
            return false;
        };
        let inputs = arm_inputs(problem, leaves, state);
        let (fixed, rest) = inputs.split_at(fixed.len());
        let (random, state) = rest.split_at(problem.leaves - fixed.len());
        let recorded = plan.ode_tape_record(0, fixed, random, state);
        match recorded {
            // A recording that does not answer where it was made would be asked for forever.
            Ok((arm, _)) if problem.arms.len() < MAX_ARMS && answers(&arm, &inputs) => {
                Arc::make_mut(problem).arms.push(arm);
                true
            }
            _ => false,
        }
    }
}

fn answers(arm: &ScalarProgram, inputs: &[f64]) -> bool {
    let mut outputs = vec![0.0; arm.outputs.len()];
    arm.evaluate(inputs, &mut outputs, &mut ScalarScratch::default())
}

/// An arm's inputs: the leaves, then the states in the tape's order.
fn arm_inputs(problem: &OdeBatchProblem, leaves: &[f64], state: &[f64]) -> Vec<f64> {
    let states = problem.state_compartments.iter().map(|&at| state[at]);
    leaves.iter().copied().chain(states).collect()
}

/// A lane's leaves in `operation` of its schedule, from those of its first solve.
fn leaves_in(schedule: &OdeSchedule, operation: usize, first: &[f64]) -> Vec<f64> {
    let mut leaves = first.to_vec();
    for operation in &schedule.operations[..operation] {
        if let OdeOperation::Leaf { leaf, value } = *operation {
            leaves[leaf] = value;
        }
    }
    leaves
}

/// A back end installed for the work of a run, with what it was asked and did. Reached as task
/// context, so the work's own code names no device.
pub struct Installed {
    backend: Arc<dyn OdeBatchBackend>,
    /// One batch per right-hand side and solver options: their arms are kept across calls.
    batches: Mutex<Vec<(TapeIdentity, GenericOdeSolverPolicy, Arc<OdeBatch>)>>,
    report: Mutex<OdeBatchReport>,
}

impl Installed {
    pub fn new(backend: Arc<dyn OdeBatchBackend>) -> Arc<Self> {
        Arc::new(Self {
            backend,
            batches: Mutex::default(),
            report: Mutex::default(),
        })
    }

    /// Runs `work` with its batches at this back end. No result depends on it.
    pub fn run<R>(self: &Arc<Self>, work: impl FnOnce() -> R) -> R {
        mantra_exec::with_context(Arc::clone(self), work)
    }

    pub fn name(&self) -> String {
        self.backend.name()
    }

    /// [`OdeBatchBackend::start_seconds`].
    pub fn start_seconds(&self) -> f64 {
        self.backend.start_seconds()
    }

    pub fn report(&self) -> OdeBatchReport {
        self.report.lock().expect("the report").clone()
    }

    /// [`Self::batch`], its refusal named.
    fn taken(
        &self,
        plan: &ExecutableModelPlan,
        solver: &GenericOdeSolverPolicy,
    ) -> Result<Arc<OdeBatch>> {
        self.batch(plan, solver).map_err(|refusal| {
            MantraError::Unsupported(format!(
                "{} does not run this model: {refusal}",
                self.name()
            ))
        })
    }

    fn batch(
        &self,
        plan: &ExecutableModelPlan,
        solver: &GenericOdeSolverPolicy,
    ) -> std::result::Result<Arc<OdeBatch>, OdeBatchRefusal> {
        let tape = plan.ode_tape_identity();
        let mut batches = self.batches.lock().expect("the batches");
        let known = batches
            .iter()
            .find(|(identity, policy, _)| Some(*identity) == tape && policy == solver);
        if let Some((_, _, batch)) = known {
            return Ok(Arc::clone(batch));
        }
        let batch = Arc::new(OdeBatch::new(Arc::clone(&self.backend), plan, solver)?);
        if let Some(tape) = tape {
            batches.push((tape, *solver, Arc::clone(&batch)));
        }
        Ok(batch)
    }
}

/// `work` of every item in order (see [`OdeBatch::evaluate`]), at the back end of the run where
/// one is installed and otherwise on the threads of the current region. A plan the installed
/// back end has no form of is refused by name, never run elsewhere in silence.
pub fn batched<R: Send>(
    axis: impl Into<mantra_exec::Axes>,
    solver: &GenericOdeSolverPolicy,
    subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
    items: &[usize],
    work: impl Fn(usize) -> R + Sync + Send,
) -> Result<Vec<R>> {
    let installed = mantra_exec::context::<Installed>();
    let (Some(installed), Some((plan, _))) = (installed, subjects.first()) else {
        let indices: Vec<usize> = (0..items.len()).collect();
        return Ok(mantra_exec::map(axis, &indices, |&item| work(item)));
    };
    let batch = installed.taken(plan, solver)?;
    let (results, report) = batch.evaluate(subjects, items, work);
    installed.report.lock().expect("the report").add(&report);
    Ok(results)
}

/// Refuses by name a plan or solver the installed back end has no form of, before any work: what
/// [`batched`] would say at its first batch. Nothing is refused where none is installed.
pub fn check(plan: &ExecutableModelPlan, solver: &GenericOdeSolverPolicy) -> Result<()> {
    match mantra_exec::context::<Installed>() {
        Some(installed) => installed.taken(plan, solver).map(|_| ()),
        None => Ok(()),
    }
}

/// Whether a back end is installed for the running work.
pub fn is_installed() -> bool {
    mantra_exec::context::<Installed>().is_some()
}
