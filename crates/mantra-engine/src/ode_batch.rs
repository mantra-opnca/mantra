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
//! A batch's solves are of one order ([`OdeBatchOrder`]): the values alone, or the values with their
//! gradient and Hessian, which is one second-order pass of the engine ([`batched_of_order`]). Either
//! way a lane's steps are chosen by its values, as the engine's drive chooses them.
//!
//! An item that is one observation term is scored where it was solved ([`records`]): its number
//! comes back and no state does.
//!
//! A plan or a subject is refused by name ([`OdeBatchRefusal`]) where its solves depend on more
//! than the item's leaves, its start and a schedule every item of the subject shares.

pub mod records;
mod terms;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::lanes::recorded::{ScalarProgram, ScalarScratch};
use mantra_model::{
    CompiledComponent, CompiledGenericOdeDosing, ExecutableModelPlan, ForwardValue,
    GenericOdeSolverMethod, GenericOdeSolverPolicy, SecondOrderDual, TapeIdentity,
};
use mantra_types::{MantraError, Result, SemanticId};

use crate::contracted_adjoint::batch::effects::{EffectsLanes, EffectsScore, EffectsSwept};
use crate::contracted_adjoint::batch::{LaneSweep, RecordCotangents, SweepLanes, SweepProblem};
pub use crate::explicit_flat::ExplicitTableau;
use crate::explicit_flat::FlatJet;

use crate::value_batch::{
    ValueAnswer, ValueBatch, ValueBatchBackend, ValueItems, ValueProblem, ValueTables,
};
use records::{Call, Key, Known, LaneScore, OdeRecords, OdeScoring, ReadPlace, Table};
use terms::TermBatch;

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

/// What a batch's solves carry with each amount.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OdeBatchOrder {
    Value,
    /// The gradient and the full Hessian over `width` coordinates.
    Second {
        width: usize,
    },
}

impl OdeBatchOrder {
    /// The second-order pass over the random effects: a mode search's.
    pub fn over_eta(plan: &ExecutableModelPlan) -> Self {
        Self::Second {
            width: plan.eta_ids.len(),
        }
    }

    /// The second-order pass over the fixed parameters and the random effects:
    /// [`crate::observation_nll_joint_gradient_hessian`]'s.
    pub fn joint(plan: &ExecutableModelPlan) -> Self {
        Self::Second {
            width: plan.fixed_parameter_ids.len() + plan.eta_ids.len(),
        }
    }

    /// The second-order pass of [`crate::moved_pass::observation_nll_over`] at `coordinates`.
    pub fn over(
        plan: &ExecutableModelPlan,
        solver: &GenericOdeSolverPolicy,
        coordinates: &[usize],
    ) -> Self {
        match crate::moved_pass::moved_fixed(plan, *solver, coordinates) {
            Some(moved) => Self::Second { width: moved.len() },
            None => Self::joint(plan),
        }
    }

    /// The numbers of one amount, laid out as [`FlatJet`] lays out the engine's own.
    pub fn entries(self) -> usize {
        match self {
            Self::Value => 1,
            Self::Second { width } => 1 + width + width * width,
        }
    }

    fn method(self, solver: &GenericOdeSolverPolicy) -> GenericOdeSolverMethod {
        match self {
            Self::Value => solver.value_only,
            Self::Second { .. } => solver.second_order,
        }
    }
}

/// The equations every lane of a batch solves.
#[derive(Debug, Clone, PartialEq)]
pub struct OdeBatchProblem {
    /// The right-hand side, by what it computes: a solve of a plan with another tape is not this
    /// problem's.
    pub tape: TapeIdentity,
    /// Recorded right-hand sides, one per path met: an arm whose guards hold gives the walk's
    /// bits, and a lane none of them holds for is not this back end's.
    pub arms: Vec<ScalarProgram>,
    /// An arm's inputs before its state: the numbers of the tape's fixed and random leaves,
    /// `entries` each.
    pub leaves: usize,
    /// The compartment of each state leaf an arm reads after them.
    pub state_compartments: Vec<usize>,
    pub compartments: usize,
    pub order: OdeBatchOrder,
    /// `order`'s numbers per compartment: its amount, then its derivatives.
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
    /// Sets the value of one of the lane's leaves, a constant: a covariate's step.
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
    /// The compiler of the back end's kernels with its version, where it has one: what a later run
    /// pays to start depends on it.
    fn compiler(&self) -> Option<String> {
        None
    }
    /// The seconds spent so far on starting the device and compiling. A later run pays less only
    /// where the kernels were stored.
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
    /// The sum of each lane's records, scored where they are read; `Err` as for [`Self::solve`],
    /// whose route the lanes then take.
    fn score(
        &self,
        _problem: &OdeBatchProblem,
        _scoring: &OdeScoring,
        _lanes: &OdeLanes,
        _records: &OdeRecords,
    ) -> std::result::Result<Vec<LaneScore>, String> {
        Err(format!("{} does not score records", self.name()))
    }
    /// The gradients of a batch by the checkpointed adjoint (issue #484), one result per lane, in
    /// order; `Err` as for [`Self::solve`].
    fn sweep(
        &self,
        _problem: &SweepProblem,
        _lanes: &SweepLanes,
        _records: &RecordCotangents<'_>,
    ) -> std::result::Result<Vec<LaneSweep>, String> {
        Err(format!("{} has no backward pass", self.name()))
    }
    /// The contracted adjoint over the random effects (issue #480): each lane's forward solve on
    /// their second-order jets and, after `score` has read its predictions, its contracted sweep
    /// back. One result per lane, in order; `Err` as for [`Self::solve`].
    fn sweep_effects(
        &self,
        _problem: &SweepProblem,
        _lanes: &EffectsLanes,
        _score: &EffectsScore<'_>,
    ) -> std::result::Result<Vec<std::result::Result<EffectsSwept, String>>, String> {
        Err(format!(
            "{} has no pass over the random effects",
            self.name()
        ))
    }
}

/// What a pass's solves meet on this thread.
enum Active {
    /// The first solve's inputs are kept and the pass is stopped there.
    Capture(Capture),
    Replay(Replay),
    /// The pass's observation term is this number.
    Scored(Scored),
    /// The engine's own pass, its observation term noted.
    Noted(Option<f64>),
    /// The pass is stopped at its observation term, whose random effects are kept.
    Term(TermCapture),
    /// The pass is stopped where it asks for its subject's predictions, whose random effects are
    /// kept.
    Predict(TermCapture),
    /// The predictions the pass asks for are these numbers.
    Predicted(Predicted),
    /// The engine's own pass, the predictions it asked for noted.
    NotedPredictions(Option<Vec<f64>>),
}

/// A pass's predictions in hand.
struct Predicted {
    effects: Vec<f64>,
    numbers: Vec<f64>,
    taken: bool,
    /// Whether the pass asked for anything more.
    more: bool,
}

/// What a pass run to its observation term is asked for there ([`terms`]).
struct TermCapture {
    /// The addresses of the plan and the subject the item is of.
    plan: usize,
    subject: usize,
    /// The random effects of the pass's first term, where it is the item's.
    effects: Option<Vec<f64>>,
    /// How many terms the pass asked for.
    calls: usize,
}

struct Capture {
    problem: Arc<OdeBatchProblem>,
    scoring: Option<Arc<OdeScoring>>,
    /// The observation term the pass is in, and how many it has asked for.
    call: Option<Call>,
    calls: usize,
    found: Option<Captured>,
}

struct Captured {
    leaves: Vec<f64>,
    start: Vec<f64>,
    time: f64,
    /// Where the solve is one of an observation term's.
    term: Option<Term>,
}

/// What a lane is scored from beside its solve.
struct Term {
    call: Call,
    /// The leaves of the plan's outputs; `None` where one is not given.
    leaves: Option<Vec<f64>>,
}

struct Scored {
    effects: Vec<f64>,
    value: f64,
    taken: bool,
    /// Whether the pass solved or scored anything more.
    more: bool,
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

/// A carrier [`crate::ode`] solves in: the order it is batched at and its numbers there.
pub(crate) trait BatchedJet: Sized {
    /// The order of a solve in this carrier, whose jets all have the shape of `one`.
    fn order(one: &Self) -> OdeBatchOrder;
    /// Appends the jet's numbers at `order`; `false` where it has not that order's shape.
    fn push(&self, order: OdeBatchOrder, out: &mut Vec<f64>) -> bool;
}

/// A value-only solve's carrier, whatever derivatives it was handed: the solve reads none.
impl BatchedJet for ForwardValue {
    fn order(_: &Self) -> OdeBatchOrder {
        OdeBatchOrder::Value
    }

    fn push(&self, _: OdeBatchOrder, out: &mut Vec<f64>) -> bool {
        out.push(self.value);
        true
    }
}

impl BatchedJet for SecondOrderDual {
    fn order(one: &Self) -> OdeBatchOrder {
        OdeBatchOrder::Second {
            width: one.gradient.len(),
        }
    }

    fn push(&self, order: OdeBatchOrder, out: &mut Vec<f64>) -> bool {
        let from = out.len();
        out.resize(from + Self::shape_entries(&self.flat_shape()), 0.0);
        self.write_entries(&mut out[from..], &mut Vec::new());
        Self::order(self) == order
    }
}

/// A solve as [`crate::ode`] is about to run it.
pub(crate) struct Solve<'a, T> {
    pub(crate) method: GenericOdeSolverMethod,
    pub(crate) relative_tolerance: f64,
    pub(crate) absolute_tolerances: &'a [f64],
    pub(crate) step_budget: usize,
    pub(crate) plan: &'a ExecutableModelPlan,
    pub(crate) fixed: &'a BTreeMap<SemanticId, T>,
    pub(crate) random: &'a BTreeMap<SemanticId, T>,
    pub(crate) start: &'a [T],
    pub(crate) rates: &'a [f64],
    pub(crate) time: f64,
    pub(crate) targets: &'a [f64],
}

fn same(a: impl Iterator<Item = f64>, b: &[f64]) -> bool {
    a.map(f64::to_bits)
        .eq(b.iter().map(|value| value.to_bits()))
}

impl<T: BatchedJet> Solve<'_, T> {
    /// Whether this is a solve of the problem's order: another order's is no part of the batch.
    fn is_ordered_as(&self, problem: &OdeBatchProblem) -> bool {
        self.start
            .first()
            .is_some_and(|one| T::order(one) == problem.order)
    }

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

    fn start(&self, order: OdeBatchOrder) -> Option<Vec<f64>> {
        let mut out = Vec::with_capacity(self.start.len() * order.entries());
        let shaped = self.start.iter().all(|one| one.push(order, &mut out));
        shaped.then_some(out)
    }

    /// The numbers of the tape's leaves in its own order; `None` where one is not given or has
    /// another shape.
    fn leaves(&self, order: OdeBatchOrder) -> Option<Vec<f64>> {
        let (fixed, random, _) = self.plan.ode_tape_leaf_ids()?;
        let mut out = Vec::with_capacity((fixed.len() + random.len()) * order.entries());
        for (ids, map) in [(fixed, self.fixed), (random, self.random)] {
            for id in ids {
                match map.get(id) {
                    Some(one) if one.push(order, &mut out) => {}
                    // An unset dose-input slot is no input (issue #197).
                    None if mantra_model::is_dose_input_slot(id) => {
                        out.resize(out.len() + order.entries(), 0.0);
                    }
                    _ => return None,
                }
            }
        }
        Some(out)
    }

    /// The leaves of `scoring`'s outputs, as a lane holds them.
    fn read_leaves(&self, scoring: &OdeScoring) -> Option<Vec<f64>> {
        let mut out = Vec::with_capacity(scoring.leaves);
        for (fixed, random) in scoring.leaf_ids() {
            for (ids, map) in [(fixed, self.fixed), (random, self.random)] {
                for id in ids {
                    if !map.get(id)?.push(OdeBatchOrder::Value, &mut out) {
                        return None;
                    }
                }
            }
        }
        Some(out)
    }
}

/// The observation term of `subject` under `plan` at `effects` where the batch in force has it
/// already. A pass to its first solve learns here that it is one, and a pass run to its term is
/// stopped here by an error whose result is never read.
pub(crate) fn score(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    effects: &[f64],
) -> Option<Result<f64>> {
    ACTIVE.with(|active| match active.borrow_mut().as_mut()? {
        // A pass of another order is no term, whatever terms it reads on its way.
        Active::Capture(capture) if capture.problem.order != OdeBatchOrder::Value => None,
        Active::Capture(capture) => {
            capture.calls += 1;
            capture.call = Some(Call {
                effects: effects.to_vec(),
                scales: records::scales(plan),
                start: Vec::new(),
            });
            None
        }
        Active::Term(capture) => {
            capture.calls += 1;
            let is_the_item_s = capture.plan == std::ptr::from_ref(plan) as usize
                && capture.subject == std::ptr::from_ref(subject) as usize;
            if capture.calls > 1 || !is_the_item_s {
                return None;
            }
            capture.effects = Some(effects.to_vec());
            Some(Err(MantraError::Numerical(
                "the pass was stopped at its observation term".into(),
            )))
        }
        Active::Scored(scored) => {
            if scored.taken || !same(effects.iter().copied(), &scored.effects) {
                scored.more = true;
                return None;
            }
            scored.taken = true;
            Some(Ok(scored.value))
        }
        Active::Predicted(predicted) => {
            predicted.more = true;
            None
        }
        Active::Replay(_) | Active::Noted(_) | Active::Predict(_) | Active::NotedPredictions(_) => {
            None
        }
    })
}

/// The predictions of `subject` under `plan` at `effects`, one per record that has one in their
/// order, where the batch in force has them already (issue #480). A pass run to them is stopped
/// here by an error whose result is never read.
pub(crate) fn predictions(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    effects: &[f64],
) -> Option<Result<Vec<f64>>> {
    ACTIVE.with(|active| match active.borrow_mut().as_mut()? {
        Active::Predict(capture) => {
            capture.calls += 1;
            let is_the_item_s = capture.plan == std::ptr::from_ref(plan) as usize
                && capture.subject == std::ptr::from_ref(subject) as usize;
            if capture.calls > 1 || !is_the_item_s {
                return None;
            }
            capture.effects = Some(effects.to_vec());
            Some(Err(MantraError::Numerical(
                "the pass was stopped at its predictions".into(),
            )))
        }
        Active::Predicted(predicted) => {
            if predicted.taken || !same(effects.iter().copied(), &predicted.effects) {
                predicted.more = true;
                return None;
            }
            predicted.taken = true;
            Some(Ok(predicted.numbers.clone()))
        }
        _ => None,
    })
}

/// Tells the batch in force the predictions the engine found itself where [`predictions`] had
/// none.
pub(crate) fn note_predictions(found: impl Iterator<Item = f64>) {
    ACTIVE.with(|active| {
        if let Some(Active::NotedPredictions(noted @ None)) = active.borrow_mut().as_mut() {
            *noted = Some(found.collect());
        }
    });
}

/// Tells the batch in force the observation term the engine found itself.
pub(crate) fn note_term(term: &Result<f64>) {
    ACTIVE.with(|active| {
        if let (Some(Active::Noted(noted)), Ok(term)) = (active.borrow_mut().as_mut(), term) {
            *noted = Some(*term);
        }
    });
}

/// Tells the batch in force a prediction read before the pass's first solve.
pub(crate) fn note_prediction(prediction: f64) {
    ACTIVE.with(|active| {
        if let Some(Active::Capture(Capture {
            call: Some(call), ..
        })) = active.borrow_mut().as_mut()
        {
            call.start.push(prediction);
        }
    });
}

/// The states of `solve` at its targets where a back end holds them. `Err` stops a pass whose
/// first solve is all that is asked of it; its result is never read. A state is its
/// compartments' numbers in turn, at the solve's own order.
pub(crate) fn solved<T: BatchedJet>(solve: &Solve<'_, T>) -> Option<Result<Vec<Vec<f64>>>> {
    ACTIVE.with(|active| {
        let mut active = active.borrow_mut();
        match active.as_mut()? {
            Active::Capture(capture) => {
                let problem = &capture.problem;
                if !solve.is_ordered_as(problem) || !solve.is_of(problem) {
                    return None;
                }
                let call = capture.call.take().filter(|_| capture.calls == 1);
                capture.found = Some(Captured {
                    leaves: solve.leaves(problem.order)?,
                    start: solve.start(problem.order)?,
                    time: solve.time,
                    term: call.map(|call| Term {
                        call,
                        leaves: capture.scoring.as_ref().and_then(|s| solve.read_leaves(s)),
                    }),
                });
                Some(Err(MantraError::Numerical(
                    "the pass was stopped at its first solve".into(),
                )))
            }
            Active::Replay(replay)
                if replay.differs.is_some() || !solve.is_ordered_as(&replay.problem) =>
            {
                None
            }
            Active::Replay(replay) => replay.take(solve).map(Ok),
            Active::Scored(scored) => {
                scored.more = true;
                None
            }
            Active::Predicted(predicted) => {
                predicted.more = true;
                None
            }
            Active::Noted(_)
            | Active::Term(_)
            | Active::Predict(_)
            | Active::NotedPredictions(_) => None,
        }
    })
}

impl Replay {
    fn take<T: BatchedJet>(&mut self, solve: &Solve<'_, T>) -> Option<Vec<Vec<f64>>> {
        let (order, entries) = (self.problem.order, self.problem.entries);
        let (first, count) = loop {
            let operation = *self.schedule.operations.get(self.operation)?;
            self.operation += 1;
            match operation {
                OdeOperation::Jump {
                    compartment,
                    amount,
                } => {
                    // A constant's derivatives are zeros, and are added as the engine adds them.
                    let of = &mut self.state[compartment * entries..(compartment + 1) * entries];
                    of[0] += amount;
                    of[1..].iter_mut().for_each(|one| *one += 0.0);
                }
                OdeOperation::Rate { compartment, rate } => self.rates[compartment] = rate,
                OdeOperation::Leaf { leaf, value } => self.leaves[leaf * entries] = value,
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
        } else if !solve
            .start(order)
            .is_some_and(|start| same(start.into_iter(), &self.state))
        {
            Some("start")
        } else if !solve
            .leaves(order)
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
        let width = self.problem.compartments * entries;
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

/// Where a subject's rows are in its schedule.
#[derive(Default)]
struct Placed {
    /// The observation-like events of the execution stream, in order.
    rows: Vec<(usize, ReadPlace)>,
    /// The covariates that step within the schedule, read by the right-hand side or not.
    steps: Vec<SemanticId>,
}

/// The schedule of `subject` under `plan`, the same for every latent vector, and its rows'
/// places in it.
fn schedule(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
) -> std::result::Result<(OdeSchedule, Placed), OdeBatchRefusal> {
    let refused = |why: &str| OdeBatchRefusal::Subject(why.into());
    let failed = |error: mantra_types::MantraError| OdeBatchRefusal::Subject(error.to_string());
    let CompiledComponent::GenericOde(ode) = &plan.kernel else {
        return Err(OdeBatchRefusal::Plan(NO_ODE.into()));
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
    let mut placed = Placed {
        rows: Vec::new(),
        steps: steps.iter().map(|step| step.id.clone()).collect(),
    };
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
        let at_start = events[run.clone()].iter().take_while(|r| r.time == time);
        let at_start = at_start.count();
        for (row, event) in (first..i).enumerate() {
            let place = match row.checked_sub(at_start) {
                None => ReadPlace::Before(out.operations.len()),
                Some(target) => ReadPlace::Target(from + target),
            };
            placed.rows.push((event, place));
        }
        out.times
            .extend(events[run].iter().map(|r| r.time).skip(at_start));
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
    let count = out.operations.len();
    out.operations.retain(|operation| {
        at += 1;
        at > first || !matches!(operation, OdeOperation::Jump { .. })
    });
    let removed = count - out.operations.len();
    for (_, place) in &mut placed.rows {
        if let ReadPlace::Before(at) = *place {
            *place = if at <= first {
                ReadPlace::Start
            } else {
                ReadPlace::Before(at - removed)
            };
        }
    }
    Ok((out, placed))
}

/// Each subject's schedule, and beside it where its rows are. Subjects whose schedules are the
/// same bits share one.
#[allow(clippy::type_complexity)]
fn schedules(
    subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
) -> (
    Vec<std::result::Result<Arc<OdeSchedule>, OdeBatchRefusal>>,
    Vec<Placed>,
) {
    let found = mantra_exec::map(mantra_exec::Axis::Subject, subjects, |(plan, subject)| {
        schedule(plan, subject).map(|(schedule, placed)| (schedule.bits(), schedule, placed))
    });
    let mut known = HashMap::new();
    found
        .into_iter()
        .map(|found| match found {
            Ok((bits, schedule, placed)) => {
                let shared = known.entry(bits).or_insert_with(|| Arc::new(schedule));
                (Ok(Arc::clone(shared)), placed)
            }
            Err(refusal) => (Err(refusal), Placed::default()),
        })
        .unzip()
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
pub(crate) fn problem(
    plan: &ExecutableModelPlan,
    solver: &GenericOdeSolverPolicy,
    order: OdeBatchOrder,
) -> std::result::Result<OdeBatchProblem, OdeBatchRefusal> {
    let refused = |why: &str| Err(OdeBatchRefusal::Plan(why.into()));
    let CompiledComponent::GenericOde(ode) = &plan.kernel else {
        return refused(NO_ODE);
    };
    let method = order.method(solver);
    let Some(pair) = crate::tsit45_jet::ExplicitPair::of(method) else {
        return refused(match order {
            OdeBatchOrder::Value => {
                "the value-only ODE method is not an explicit pair a batch steps (tsit45_jet, vern7_jet)"
            }
            OdeBatchOrder::Second { .. } => {
                "the second-order ODE method is not an explicit pair a batch steps (tsit45_jet, vern7_jet)"
            }
        });
    };
    if let OdeBatchOrder::Second { width } = order {
        use crate::kernel_program::tape_program::MAX_WIDTH;
        if !(1..=MAX_WIDTH).contains(&width) {
            return Err(OdeBatchRefusal::Plan(format!(
                "a second-order solve over {width} coordinates is not batched (1 to {MAX_WIDTH})"
            )));
        }
    }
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
        leaves: (fixed.len() + random.len()) * order.entries(),
        state_compartments,
        compartments: ode.compartments.len(),
        order,
        entries: order.entries(),
        method,
        pair: pair.tableau().clone(),
        relative_tolerance: integration.rtol,
        absolute_tolerances: integration
            .atol_for_states(&ode.compartments)
            .map_err(failed)?,
        step_budget: integration.step_budget,
    })
}

/// The most paths of a right-hand side a batch records. A lane on another is the engine's.
pub(crate) const MAX_ARMS: usize = 16;

/// The numbers of lanes' states one turn of a second-order batch holds (1 GiB).
const NUMBERS_HELD: usize = 1 << 27;

/// What became of a batch's items. Every item is in exactly one count.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OdeBatchReport {
    /// Items every solve of which was the back end's.
    pub solved: usize,
    /// Those of `solved` whose observation term was the back end's as well.
    pub scored: usize,
    /// Those of `solved` whose observation term the engine formed from the returned states, by
    /// reason. An item whose work is another thing is in neither.
    pub unscored: BTreeMap<String, usize>,
    /// Distinct sets of records whose first number was held against the engine's. The engine's
    /// evaluations that do so are in no count: how many there are depends on what ran at once.
    pub checked: usize,
    /// Items the engine solved, by reason.
    pub engine: BTreeMap<String, usize>,
    /// Wall seconds of the items' passes up to their first solve, of the back end, and of their
    /// passes over its answers. Of batches that ran at once these are sums; [`Installed::report`]
    /// counts the back end's by the clock.
    pub seconds: [f64; 3],
}

impl OdeBatchReport {
    pub fn add(&mut self, other: &Self) {
        self.solved += other.solved;
        self.scored += other.scored;
        self.checked += other.checked;
        for (reason, count) in &other.unscored {
            *self.unscored.entry(reason.clone()).or_default() += count;
        }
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
    scorings: Mutex<Vec<Known>>,
}

/// What a lane came to in one round at the back end.
enum Ended<T> {
    Done(T),
    NoArm {
        state: Vec<f64>,
        operation: usize,
    },
    /// What it lacked is recorded: it is asked for once more.
    Again,
    Unfinished(&'static str),
}

/// What an item's solves came to.
enum Outcome {
    States(Vec<f64>),
    Score(f64),
}

enum Item<R> {
    Lane(Captured),
    Done(R, String),
}

/// A subject's records in a batch.
struct BatchTable {
    table: Table,
    bits: Vec<u64>,
    /// Whether an item of it has been held against the engine.
    is_held: bool,
}

const NO_ODE: &str = "the plan has no generic_ode component";

const NOT_HELD: &str = "the score of the subject's first item was not the engine's";

/// The first scored item of each table not yet held against the engine, and its score.
fn first_of_tables(
    items: &[usize],
    tables: &[std::result::Result<BatchTable, String>],
    outcomes: &[Option<std::result::Result<Outcome, String>>],
) -> Vec<(usize, f64)> {
    let mut met = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (item, outcome) in outcomes.iter().enumerate() {
        if let Some(Ok(Outcome::Score(value))) = outcome {
            if let Ok(table) = &tables[items[item]] {
                if !table.is_held && met.insert(&table.bits) {
                    out.push((item, *value));
                }
            }
        }
    }
    out
}

/// The items of one [`OdeBatch::evaluate`] as its rounds at the back end read them.
struct Round<'a, R> {
    batch: &'a OdeBatch,
    subjects: &'a [(&'a ExecutableModelPlan, &'a SubjectEvents)],
    items: &'a [usize],
    schedules: &'a [std::result::Result<Arc<OdeSchedule>, OdeBatchRefusal>],
    captured: &'a [Item<R>],
}

/// One call of the back end: the lanes' ends in order, or why it has none.
type Ask<'a, T> = &'a mut dyn FnMut(
    &OdeBatchProblem,
    &OdeLanes,
    &[usize],
) -> std::result::Result<Vec<Ended<T>>, String>;

impl<R> Round<'_, R> {
    fn lane(&self, item: usize) -> &Captured {
        match &self.captured[item] {
            Item::Lane(found) => found,
            Item::Done(..) => unreachable!("a lane's item"),
        }
    }

    fn schedule(&self, item: usize) -> &Arc<OdeSchedule> {
        let schedule = self.schedules[self.items[item]].as_ref();
        schedule.expect("a lane's schedule")
    }

    /// Asks for `pending` until each has ended, the paths of the right-hand side they lack
    /// recorded in between. Where the back end has no answer at all, the items left and why.
    fn run<T>(
        &self,
        problem: &mut Arc<OdeBatchProblem>,
        mut pending: Vec<usize>,
        split: &mut mantra_exec::split::Lap,
        ask: Ask<'_, T>,
        end: &mut dyn FnMut(usize, std::result::Result<T, String>),
    ) -> std::result::Result<(), (Vec<usize>, String)> {
        while !pending.is_empty() {
            let mut request = OdeLanes::default();
            // Lanes of one schedule share it, whichever subjects or plans they are of.
            let mut place = BTreeMap::new();
            for &item in &pending {
                let schedule = self.schedule(item);
                let at = *place.entry(Arc::as_ptr(schedule)).or_insert_with(|| {
                    request.schedules.push((**schedule).clone());
                    request.schedules.len() - 1
                });
                request.schedule.push(at);
                request.leaves.extend_from_slice(&self.lane(item).leaves);
                request.starts.extend_from_slice(&self.lane(item).start);
            }
            split.end("batch: request");
            let answer = ask(problem, &request, &pending);
            split.end("batch: back end");
            let ended = match answer {
                Ok(ended) if ended.len() == pending.len() => ended,
                Ok(_) => {
                    let name = self.batch.backend.name();
                    return Err((pending, format!("{name} did not answer every lane")));
                }
                Err(why) => return Err((pending, why)),
            };
            let known = problem.arms.len();
            let mut again = Vec::new();
            for (&item, ended) in pending.iter().zip(ended) {
                match ended {
                    Ended::Done(found) => end(item, Ok(found)),
                    Ended::Again => again.push(item),
                    Ended::Unfinished(why) => end(item, Err(why.into())),
                    Ended::NoArm { state, operation } => {
                        let leaves = leaves_in(
                            self.schedule(item),
                            operation,
                            &self.lane(item).leaves,
                            problem.entries,
                        );
                        let plan = self.subjects[self.items[item]].0;
                        if self.batch.answered(problem, known, &leaves, &state)
                            || self.batch.record_arm(plan, problem, &leaves, &state)
                        {
                            again.push(item);
                        } else {
                            end(item, Err("no recorded path of the right-hand side".into()));
                        }
                    }
                }
            }
            pending = again;
            split.end("batch: answers");
        }
        Ok(())
    }

    /// Scores `terms` where they are solved. Returns those that take the states' route, each with
    /// why.
    fn score(
        &self,
        problem: &mut Arc<OdeBatchProblem>,
        scoring: std::result::Result<(Key, Arc<OdeScoring>), String>,
        tables: &[std::result::Result<BatchTable, String>],
        terms: Vec<usize>,
        outcomes: &mut [Option<std::result::Result<Outcome, String>>],
        split: &mut mantra_exec::split::Lap,
    ) -> Vec<(usize, String)> {
        let (key, mut scoring) = match scoring {
            Ok(scoring) => scoring,
            Err(why) => return terms.into_iter().map(|item| (item, why.clone())).collect(),
        };
        let term = |item: usize| self.lane(item).term.as_ref().expect("a term's item");
        let mut left = Vec::new();
        let mut asked = Vec::new();
        // Per item, the sum of its records before the first solve.
        let mut sums = vec![0.0; self.items.len()];
        for item in terms {
            let sum = tables[self.items[item]]
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|table| {
                    let of = term(item);
                    let scales = of.call.scales.as_ref();
                    let sum =
                        of.leaves.as_ref().and(scales).and_then(|scales| {
                            table.table.start_sum(&scoring, &of.call.start, scales)
                        });
                    sum.ok_or_else(|| "a record before the first solve has no term".into())
                });
            match sum {
                Ok(sum) => {
                    sums[item] = sum;
                    asked.push(item);
                }
                Err(why) => left.push((item, why)),
            }
        }
        let leaves = |item: usize| term(item).leaves.as_ref().expect("an asked item's leaves");
        if let Some(&first) = asked.first() {
            let known = scoring.known();
            for endpoint in 0..known.len() {
                if known[endpoint] == 0 {
                    // Where the start has no path, the first read that lacks one records it.
                    let start = &self.lane(first).start;
                    Arc::make_mut(&mut scoring).record_path(endpoint, &known, leaves(first), start);
                }
            }
        }
        let refused = self.run(
            problem,
            asked,
            split,
            &mut |problem, request, pending| {
                let mut records = OdeRecords::default();
                // Subjects with one set of records share its table, as many chains of one do.
                let (mut place, mut known_bits) = (HashMap::new(), HashMap::new());
                for &item in pending {
                    let subject = self.items[item];
                    let table = tables[subject].as_ref().expect("an asked item's table");
                    let at = *place.entry(subject).or_insert_with(|| {
                        *known_bits.entry(&table.bits).or_insert_with(|| {
                            records.tables.push(Arc::clone(table.table.reads()));
                            records.tables.len() - 1
                        })
                    });
                    records.table.push(at);
                    records.leaves.extend_from_slice(leaves(item));
                    let scales = term(item).call.scales.as_ref();
                    records
                        .scales
                        .extend_from_slice(scales.expect("an asked item's scales"));
                    records.sums.push(sums[item]);
                }
                let backend = &self.batch.backend;
                let answer = backend.score(problem, &scoring, request, &records)?;
                let known = scoring.known();
                let ended = answer
                    .into_iter()
                    .zip(pending)
                    .map(|(score, &item)| match score {
                        LaneScore::Sum(sum) if sum.is_finite() => Ended::Done(sum),
                        LaneScore::Sum(_) => Ended::Unfinished("a term is not a finite number"),
                        LaneScore::NoArm { state, operation } => Ended::NoArm { state, operation },
                        LaneScore::NoRead { state, endpoint } => {
                            let scoring = Arc::make_mut(&mut scoring);
                            if scoring.record_path(endpoint, &known, leaves(item), &state) {
                                Ended::Again
                            } else {
                                Ended::Unfinished("no recorded path of an output")
                            }
                        }
                        LaneScore::Unfinished(why) => Ended::Unfinished(why),
                    });
                Ok(ended.collect())
            },
            &mut |item, end| outcomes[item] = Some(end.map(Outcome::Score)),
        );
        if let Err((items, why)) = refused {
            left.extend(items.into_iter().map(|item| (item, why.clone())));
        }
        let mut scorings = self.batch.scorings.lock().expect("the scorings");
        if let Some(known) = scorings.iter_mut().find(|known| known.key == key) {
            known.scoring = scoring;
        }
        left
    }
}

impl OdeBatch {
    pub fn new(
        backend: Arc<dyn OdeBatchBackend>,
        plan: &ExecutableModelPlan,
        solver: &GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, OdeBatchRefusal> {
        Self::of_order(backend, plan, solver, OdeBatchOrder::Value)
    }

    /// The batched solves of a pass at `order`.
    pub fn of_order(
        backend: Arc<dyn OdeBatchBackend>,
        plan: &ExecutableModelPlan,
        solver: &GenericOdeSolverPolicy,
        order: OdeBatchOrder,
    ) -> std::result::Result<Self, OdeBatchRefusal> {
        Ok(Self {
            backend,
            problem: Mutex::new(Arc::new(problem(plan, solver, order)?)),
            scorings: Mutex::default(),
        })
    }

    /// `work` of every item, in order: `items` names each one's subject among `subjects`, each
    /// beside the plan its items are evaluated under, and `work` runs one pass of that subject at
    /// the batch's order (one [`crate::observation_nll_at_eta`], one simulation, or one
    /// second-order pass) under the plan and the solver policy this batch was made for, on the calling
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
        let (schedules, placed) = schedules(subjects);
        let scoring = self.scoring(subjects);
        split.end("batch: schedules");
        let indices: Vec<usize> = (0..items.len()).collect();
        let captured = mantra_exec::map(mantra_exec::Axis::Point, &indices, |&item| {
            let start = match &schedules[items[item]] {
                Ok(schedule) => schedule.start,
                Err(refusal) => return Item::Done(work(item), refusal.to_string()),
            };
            let capture = Capture {
                problem: problem.clone(),
                scoring: scoring.as_ref().ok().map(|(_, scoring)| scoring.clone()),
                call: None,
                calls: 0,
                found: None,
            };
            let (result, left) = under(Active::Capture(capture), || work(item));
            let found = match left {
                Some(Active::Capture(capture)) => capture.found,
                _ => unreachable!("the capture in force"),
            };
            match found {
                Some(found) if found.time.to_bits() == start.to_bits() => Item::Lane(found),
                // Stopped at a solve that is not the schedule's: nothing of that pass is kept.
                Some(_) => Item::Done(work(item), "the first solve is not the schedule's".into()),
                None => Item::Done(result, "the item has no solve of this kind".into()),
            }
        });
        let captured_in = lap();
        split.end("batch: passes to the first solve");
        let round = Round {
            batch: self,
            subjects,
            items,
            schedules: &schedules,
            captured: &captured,
        };
        let lanes: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&item| matches!(captured[item], Item::Lane(_)))
            .collect();
        if let (Some(&first), true) = (lanes.first(), problem.arms.is_empty()) {
            let lane = round.lane(first);
            let plan = subjects[items[first]].0;
            self.record_arm(plan, &mut problem, &lane.leaves, &lane.start);
        }
        let mut outcomes: Vec<Option<std::result::Result<Outcome, String>>> =
            items.iter().map(|_| None).collect();
        // Why an item that is one observation term is not scored where it is solved.
        let mut unscored: Vec<Option<String>> = items.iter().map(|_| None).collect();
        let (terms, mut others): (Vec<usize>, Vec<usize>) = lanes
            .into_iter()
            .partition(|&item| round.lane(item).term.is_some());
        let key = scoring.as_ref().ok().map(|(key, _)| key.clone());
        let mut tables = Vec::new();
        if !terms.is_empty() {
            tables = self.tables(subjects, &schedules, &placed, scoring.as_ref());
            let left = round.score(
                &mut problem,
                scoring,
                &tables,
                terms,
                &mut outcomes,
                &mut split,
            );
            for (item, why) in left {
                unscored[item] = Some(why);
                others.push(item);
            }
            others.sort_unstable();
        }
        let left = round.run(
            &mut problem,
            others,
            &mut split,
            &mut |problem, request, _| {
                let answer = self.backend.solve(problem, request)?;
                let ended = answer.into_iter().map(|solved| match solved.end {
                    LaneEnd::Done => Ended::Done(solved.states),
                    LaneEnd::NoArm { state, operation } => Ended::NoArm { state, operation },
                    LaneEnd::Unfinished(why) => Ended::Unfinished(why),
                });
                Ok(ended.collect())
            },
            &mut |item, end| outcomes[item] = Some(end.map(Outcome::States)),
        );
        if let Err((left, why)) = left {
            for item in left {
                outcomes[item] = Some(Err(why.clone()));
            }
        }
        *self.problem.lock().expect("the batch's problem") = problem.clone();
        // The first item of each table not yet held against the engine is evaluated by it too.
        let mut checked = 0;
        if let Some(key) = &key {
            let first = first_of_tables(items, &tables, &outcomes);
            let found = mantra_exec::map(mantra_exec::Axis::Point, &first, |&(item, value)| {
                let (_, left) = under(Active::Noted(None), || work(item));
                matches!(left, Some(Active::Noted(Some(noted)))
                    if noted.to_bits() == value.to_bits())
            });
            let mut scorings = self.scorings.lock().expect("the scorings");
            let known = scorings.iter_mut().find(|known| known.key == *key);
            let known = known.expect("a scoring given is known");
            for (&(item, _), is_same) in first.iter().zip(found) {
                if let Ok(table) = &tables[items[item]] {
                    // Another batch may have held the same records meanwhile.
                    let held = known.held.entry(table.bits.clone()).or_insert_with(|| {
                        checked += 1;
                        true
                    });
                    *held &= is_same;
                }
            }
            for (&subject, outcome) in items.iter().zip(&mut outcomes) {
                // A batch with no observation term has no tables.
                if !matches!(outcome, Some(Ok(Outcome::Score(_)))) {
                    continue;
                }
                let table = tables[subject].as_ref().expect("a scored item's table");
                if known.held.get(&table.bits) == Some(&false) {
                    *outcome = Some(Err(NOT_HELD.into()));
                }
            }
        }
        split.end("batch: scores held against the engine");
        let solved_in = lap();
        let passes: Vec<_> = captured
            .into_iter()
            .zip(outcomes)
            .map(|pass| Mutex::new(Some(pass)))
            .collect();
        let finished = mantra_exec::map(mantra_exec::Axis::Point, &indices, |&item| {
            let pass = passes[item].lock().expect("one pass an item").take();
            let (captured, outcome) = pass.expect("one pass an item");
            let found = match captured {
                Item::Done(result, why) => return (result, Some(why), false),
                Item::Lane(found) => found,
            };
            match outcome {
                Some(Ok(Outcome::Score(value))) => {
                    let scored = Scored {
                        effects: found.term.expect("a scored item's term").call.effects,
                        value,
                        taken: false,
                        more: false,
                    };
                    let (result, left) = under(Active::Scored(scored), || work(item));
                    let whole = matches!(left, Some(Active::Scored(scored))
                        if scored.taken && !scored.more);
                    let why = "the item is more than its first observation term";
                    (result, (!whole).then(|| why.into()), whole)
                }
                Some(Ok(Outcome::States(states))) => {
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
                    (result, why, false)
                }
                Some(Err(why)) => (work(item), Some(why), false),
                None => (work(item), Some("the back end was not asked".into()), false),
            }
        });
        split.end("batch: passes over the answers");
        let mut report = OdeBatchReport {
            checked,
            ..OdeBatchReport::default()
        };
        let results = finished
            .into_iter()
            .zip(unscored)
            .map(|((result, why, scored), unscored)| {
                match why {
                    None => {
                        report.solved += 1;
                        report.scored += usize::from(scored);
                        if let Some(why) = unscored {
                            *report.unscored.entry(why).or_default() += 1;
                        }
                    }
                    Some(why) => *report.engine.entry(why).or_default() += 1,
                }
                result
            })
            .collect();
        report.seconds = [captured_in, solved_in, lap()].map(|time| time.as_secs_f64());
        split.end("batch: results");
        (results, report)
    }

    /// The scoring every one of `subjects`' plans has, or why their records are the engine's.
    fn scoring(
        &self,
        subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
    ) -> std::result::Result<(Key, Arc<OdeScoring>), String> {
        let (first, _) = subjects.first().ok_or("there is no subject")?;
        if self.problem.lock().expect("the batch's problem").order != OdeBatchOrder::Value {
            return Err("only a value pass is scored".into());
        }
        let key = records::key(first)?;
        let same = mantra_exec::map(mantra_exec::Axis::Subject, subjects, |(plan, _)| {
            std::ptr::eq(*plan, *first) || records::key(plan).as_ref() == Ok(&key)
        });
        if same.contains(&false) {
            return Err("the subjects' plans have different read-outs or laws".into());
        }
        let mut scorings = self.scorings.lock().expect("the scorings");
        if let Some(known) = scorings.iter().find(|known| known.key == key) {
            return Ok((key, Arc::clone(&known.scoring)));
        }
        let scoring = Arc::new(records::scoring(first)?);
        scorings.push(Known {
            key: key.clone(),
            scoring: Arc::clone(&scoring),
            held: HashMap::new(),
        });
        Ok((key, scoring))
    }

    /// Each subject's table under `scoring`, or why its records are the engine's to score.
    fn tables(
        &self,
        subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
        schedules: &[std::result::Result<Arc<OdeSchedule>, OdeBatchRefusal>],
        placed: &[Placed],
        scoring: std::result::Result<&(Key, Arc<OdeScoring>), &String>,
    ) -> Vec<std::result::Result<BatchTable, String>> {
        let (key, scoring) = match scoring {
            Ok(scoring) => scoring,
            Err(why) => return subjects.iter().map(|_| Err(why.clone())).collect(),
        };
        let indices: Vec<usize> = (0..subjects.len()).collect();
        let found = mantra_exec::map(mantra_exec::Axis::Subject, &indices, |&at| {
            let schedule = schedules[at].as_ref().map_err(ToString::to_string)?;
            let ((plan, subject), placed) = (subjects[at], &placed[at]);
            let table = records::table(plan, subject, scoring, &placed.rows, &placed.steps)?;
            let bits = table.bits(schedule);
            Ok(BatchTable {
                table,
                bits,
                is_held: false,
            })
        });
        let scorings = self.scorings.lock().expect("the scorings");
        let known = scorings.iter().find(|known| known.key == *key);
        let known = known.expect("a scoring given is known");
        let marked = found
            .into_iter()
            .map(|found: std::result::Result<_, String>| {
                let mut table = found?;
                match known.held.get(&table.bits) {
                    Some(false) => return Err(NOT_HELD.into()),
                    Some(true) => table.is_held = true,
                    None => {}
                }
                Ok(table)
            });
        marked.collect()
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
        let (fixed, rest) = inputs.split_at(fixed.len() * problem.entries);
        let (random, state) = rest.split_at(problem.leaves - fixed.len());
        let recorded = match problem.order {
            OdeBatchOrder::Value => plan.ode_tape_record(0, fixed, random, state),
            OdeBatchOrder::Second { width } => {
                plan.ode_tape_record_second_order(width, fixed, random, state)
            }
        };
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

pub(crate) fn answers(arm: &ScalarProgram, inputs: &[f64]) -> bool {
    let mut outputs = vec![0.0; arm.outputs.len()];
    arm.evaluate(inputs, &mut outputs, &mut ScalarScratch::default())
}

/// An arm's inputs: the leaves, then the states in the tape's order.
fn arm_inputs(problem: &OdeBatchProblem, leaves: &[f64], state: &[f64]) -> Vec<f64> {
    let entries = problem.entries;
    let states = problem.state_compartments.iter();
    let states = states.flat_map(|&at| &state[at * entries..(at + 1) * entries]);
    leaves.iter().chain(states).copied().collect()
}

/// A lane's leaves in `operation` of its schedule, from those of its first solve.
fn leaves_in(schedule: &OdeSchedule, operation: usize, first: &[f64], entries: usize) -> Vec<f64> {
    let mut leaves = first.to_vec();
    for operation in &schedule.operations[..operation] {
        if let OdeOperation::Leaf { leaf, value } = *operation {
            leaves[leaf * entries] = value;
        }
    }
    leaves
}

type BatchKey = (TapeIdentity, GenericOdeSolverPolicy, OdeBatchOrder);

/// The time in which at least one caller was inside, each moment once however many were.
#[derive(Default)]
struct BusyClock(Mutex<Busy>);

#[derive(Default)]
struct Busy {
    inside: usize,
    since: Option<Instant>,
    before: Duration,
}

impl BusyClock {
    fn during<R>(&self, work: impl FnOnce() -> R) -> R {
        /// Leaves on a panic as well.
        struct Inside<'a>(&'a BusyClock);
        impl Drop for Inside<'_> {
            fn drop(&mut self) {
                let mut busy = self.0 .0.lock().expect("the busy clock");
                busy.inside -= 1;
                if busy.inside == 0 {
                    let since = busy.since.take().expect("the first caller's start");
                    busy.before += since.elapsed();
                }
            }
        }
        {
            let mut busy = self.0.lock().expect("the busy clock");
            busy.inside += 1;
            busy.since.get_or_insert_with(Instant::now);
        }
        let _inside = Inside(self);
        work()
    }

    fn seconds(&self) -> f64 {
        let busy = self.0.lock().expect("the busy clock");
        let now = busy.since.map_or(Duration::ZERO, |since| since.elapsed());
        (busy.before + now).as_secs_f64()
    }
}

/// A back end whose calls run on a clock. Its callers can be many at once (a sampler's chains), and
/// the seconds each of them waits add up to more than passed.
struct Clocked {
    backend: Arc<dyn OdeBatchBackend>,
    clock: BusyClock,
}

impl OdeBatchBackend for Clocked {
    fn name(&self) -> String {
        self.backend.name()
    }

    fn compiler(&self) -> Option<String> {
        self.backend.compiler()
    }

    fn start_seconds(&self) -> f64 {
        self.backend.start_seconds()
    }

    fn solve(
        &self,
        problem: &OdeBatchProblem,
        lanes: &OdeLanes,
    ) -> std::result::Result<Vec<LaneStates>, String> {
        self.clock.during(|| self.backend.solve(problem, lanes))
    }

    fn score(
        &self,
        problem: &OdeBatchProblem,
        scoring: &OdeScoring,
        lanes: &OdeLanes,
        records: &OdeRecords,
    ) -> std::result::Result<Vec<LaneScore>, String> {
        let score = || self.backend.score(problem, scoring, lanes, records);
        self.clock.during(score)
    }

    fn sweep(
        &self,
        problem: &SweepProblem,
        lanes: &SweepLanes,
        records: &RecordCotangents<'_>,
    ) -> std::result::Result<Vec<LaneSweep>, String> {
        let sweep = || self.backend.sweep(problem, lanes, records);
        self.clock.during(sweep)
    }

    fn sweep_effects(
        &self,
        problem: &SweepProblem,
        lanes: &EffectsLanes,
        score: &EffectsScore<'_>,
    ) -> std::result::Result<Vec<std::result::Result<EffectsSwept, String>>, String> {
        let sweep = || self.backend.sweep_effects(problem, lanes, score);
        self.clock.during(sweep)
    }
}

/// A back end of whole terms on the clock of the run's back end.
struct ClockedValues {
    values: Arc<dyn ValueBatchBackend>,
    clock: Arc<Clocked>,
}

impl ValueBatchBackend for ClockedValues {
    fn name(&self) -> String {
        self.values.name()
    }

    fn evaluate(
        &self,
        problem: &ValueProblem,
        tables: &Arc<ValueTables>,
        items: &ValueItems<'_>,
    ) -> std::result::Result<ValueAnswer, String> {
        let evaluate = || self.values.evaluate(problem, tables, items);
        self.clock.clock.during(evaluate)
    }
}

/// A back end installed for the work of a run, with what it was asked and did. Reached as task
/// context, so the work's own code names no device.
pub struct Installed {
    backend: Arc<Clocked>,
    /// The back end of whole observation terms, where there is one ([`Self::with_values`]).
    values: Option<Arc<dyn ValueBatchBackend>>,
    /// One batch of whole terms per closed form and solver options: its tables are kept.
    terms: Mutex<Vec<(GenericOdeSolverPolicy, Arc<TermBatch>)>>,
    /// The same of predictions.
    predictions: Mutex<Vec<(GenericOdeSolverPolicy, Arc<TermBatch>)>>,
    /// One batch per right-hand side, solver options and order: their arms are kept across calls.
    batches: Mutex<Vec<(BatchKey, Arc<OdeBatch>)>>,
    /// Each gradient problem asked (issue #484), before it had arms and with those met so far.
    pub(crate) sweeps: Mutex<Vec<(SweepProblem, Arc<SweepProblem>)>>,
    report: Mutex<OdeBatchReport>,
}

impl Installed {
    pub fn new(backend: Arc<dyn OdeBatchBackend>) -> Arc<Self> {
        Self::with(backend, None)
    }

    /// [`Self::new`] with a back end of whole observation terms as well: a closed form's items
    /// that are each one term go to it ([`batched_terms`]).
    pub fn with_values(
        backend: Arc<dyn OdeBatchBackend>,
        values: Arc<dyn ValueBatchBackend>,
    ) -> Arc<Self> {
        Self::with(backend, Some(values))
    }

    fn with(
        backend: Arc<dyn OdeBatchBackend>,
        values: Option<Arc<dyn ValueBatchBackend>>,
    ) -> Arc<Self> {
        let backend = Arc::new(Clocked {
            backend,
            clock: BusyClock::default(),
        });
        let values = values.map(|values| {
            Arc::new(ClockedValues {
                values,
                clock: Arc::clone(&backend),
            }) as Arc<dyn ValueBatchBackend>
        });
        Arc::new(Self {
            backend,
            values,
            terms: Mutex::default(),
            predictions: Mutex::default(),
            batches: Mutex::default(),
            sweeps: Mutex::default(),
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

    /// [`OdeBatchBackend::compiler`].
    pub fn compiler(&self) -> Option<String> {
        self.backend.compiler()
    }

    /// [`OdeBatchBackend::start_seconds`].
    pub fn start_seconds(&self) -> f64 {
        self.backend.start_seconds()
    }

    /// What the batches so far came to. The seconds before and after the back end's calls are summed
    /// over the batches that ran at once; those in its calls count each moment once.
    pub fn report(&self) -> OdeBatchReport {
        let mut report = self.report.lock().expect("the report").clone();
        report.seconds[1] = self.backend.clock.seconds();
        report
    }

    pub(crate) fn backend(&self) -> Arc<dyn OdeBatchBackend> {
        Arc::clone(&self.backend) as _
    }

    pub(crate) fn count(&self, report: &OdeBatchReport) {
        self.report.lock().expect("the report").add(report);
    }

    /// [`Self::batch`], its refusal named.
    fn taken(
        &self,
        plan: &ExecutableModelPlan,
        solver: &GenericOdeSolverPolicy,
        order: OdeBatchOrder,
    ) -> Result<Arc<OdeBatch>> {
        self.batch(plan, solver, order).map_err(|refusal| {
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
        order: OdeBatchOrder,
    ) -> std::result::Result<Arc<OdeBatch>, OdeBatchRefusal> {
        let key = plan.ode_tape_identity().map(|tape| (tape, *solver, order));
        let mut batches = self.batches.lock().expect("the batches");
        let known = batches
            .iter()
            .find(|(known, _)| Some(known) == key.as_ref());
        if let Some((_, batch)) = known {
            return Ok(Arc::clone(batch));
        }
        let backend = self.backend();
        let batch = Arc::new(OdeBatch::of_order(backend, plan, solver, order)?);
        if let Some(key) = key {
            batches.push((key, Arc::clone(&batch)));
        }
        Ok(batch)
    }
}

impl Installed {
    /// The batch of whole observation terms `plan`'s items go to, or why it has none.
    fn terms(
        &self,
        plan: &ExecutableModelPlan,
        solver: &GenericOdeSolverPolicy,
    ) -> Result<Arc<TermBatch>> {
        self.whole(plan, solver, false)
    }

    /// [`Self::terms`], or with `predictions` the batch of a subject's predictions.
    fn whole(
        &self,
        plan: &ExecutableModelPlan,
        solver: &GenericOdeSolverPolicy,
        predictions: bool,
    ) -> Result<Arc<TermBatch>> {
        let refused = |why: String| {
            MantraError::Unsupported(format!("{} does not run this model: {why}", self.name()))
        };
        let Some(values) = &self.values else {
            return Err(refused(OdeBatchRefusal::Plan(NO_ODE.into()).to_string()));
        };
        let kept = if predictions {
            &self.predictions
        } else {
            &self.terms
        };
        let mut terms = kept.lock().expect("the batches of terms");
        let known = terms
            .iter()
            .find(|(of, batch)| of == solver && batch.is_of(plan));
        if let Some((_, batch)) = known {
            return Ok(Arc::clone(batch));
        }
        let batch = if predictions {
            ValueBatch::of_predictions(Arc::clone(values), plan, *solver)
        } else {
            ValueBatch::new(Arc::clone(values), plan, *solver)
        };
        let batch = batch.map_err(|why| refused(why.to_string()))?;
        let batch = Arc::new(TermBatch::new(batch, predictions));
        terms.push((*solver, Arc::clone(&batch)));
        Ok(batch)
    }
}

/// [`batched`] of items that are each one observation term of their subject, the random effects
/// alone differing between a subject's items: a sampler's proposals, an importance sample's
/// draws, a support's points. A plan with a `generic_ode` component goes as [`batched`] sends it.
/// A closed form's items are evaluated whole by the installed back end where it has a form of the
/// plan ([`crate::value_batch`], issue #480), bit for bit the engine's; a closed form it has no
/// form of is refused by name.
pub fn batched_terms<R: Send>(
    axis: impl Into<mantra_exec::Axes>,
    solver: &GenericOdeSolverPolicy,
    subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
    items: &[usize],
    work: impl Fn(usize) -> R + Sync + Send,
) -> Result<Vec<R>> {
    let installed = mantra_exec::context::<Installed>();
    match (installed, subjects.first()) {
        (Some(installed), Some((plan, _))) if !has_ode(plan) => {
            let batch = installed.terms(plan, solver)?;
            let (found, report) = batch.evaluate(subjects, items, work);
            installed.count(&report);
            Ok(found)
        }
        _ => batched(axis, solver, subjects, items, work),
    }
}

/// [`batched`] of a simulation's items, each a subject's predictions at the random effects it
/// drew. A plan with a `generic_ode` component goes as [`batched`] sends it. A closed form's
/// predictions are the installed back end's where it has a form of the plan
/// ([`crate::value_batch`], issue #480), bit for bit the engine's; a closed form it has no form
/// of is refused by name.
pub fn batched_predictions<R: Send>(
    axis: impl Into<mantra_exec::Axes>,
    solver: &GenericOdeSolverPolicy,
    subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
    items: &[usize],
    work: impl Fn(usize) -> R + Sync + Send,
) -> Result<Vec<R>> {
    let installed = mantra_exec::context::<Installed>();
    match (installed, subjects.first()) {
        (Some(installed), Some((plan, _))) if !has_ode(plan) => {
            let batch = installed.whole(plan, solver, true)?;
            let (found, report) = batch.evaluate(subjects, items, work);
            installed.count(&report);
            Ok(found)
        }
        _ => batched(axis, solver, subjects, items, work),
    }
}

/// [`check`] for work whose items go through [`batched_terms`]: what it would say at its first
/// batch.
pub fn check_terms(plan: &ExecutableModelPlan, solver: &GenericOdeSolverPolicy) -> Result<()> {
    match mantra_exec::context::<Installed>() {
        Some(installed) if !has_ode(plan) => installed.terms(plan, solver).map(|_| ()),
        _ => check(plan, solver),
    }
}

/// Whether the installed back end evaluates `plan`'s observation terms whole and has no solve of
/// it: a closed form's derivative passes are then the engine's, on the run's threads.
pub fn takes_terms_alone(plan: &ExecutableModelPlan, solver: &GenericOdeSolverPolicy) -> bool {
    !has_ode(plan) && is_installed() && check_terms(plan, solver).is_ok()
}

/// What the engine's derivative passes of a closed form are counted under.
const PASSES_BESIDE_TERMS: &str = "a closed form's derivative passes have no batched form";

/// [`batched_of_order`] for the derivative passes of work whose terms go through
/// [`batched_terms`]. Where the installed back end takes the plan's terms alone
/// ([`takes_terms_alone`]) the passes are the engine's, on the run's threads, and are counted as
/// its own.
pub fn batched_passes_beside_terms<R: Send>(
    axis: impl Into<mantra_exec::Axes>,
    solver: &GenericOdeSolverPolicy,
    order: OdeBatchOrder,
    subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
    items: &[usize],
    work: impl Fn(usize) -> R + Sync + Send,
) -> Result<Vec<R>> {
    let installed = mantra_exec::context::<Installed>();
    match (installed, subjects.first()) {
        (Some(installed), Some((plan, _))) if takes_terms_alone(plan, solver) => {
            let indices: Vec<usize> = (0..items.len()).collect();
            let found = mantra_exec::map(axis, &indices, |&item| work(item));
            let mut report = OdeBatchReport::default();
            report
                .engine
                .insert(PASSES_BESIDE_TERMS.into(), items.len());
            installed.count(&report);
            Ok(found)
        }
        _ => batched_of_order(axis, solver, order, subjects, items, work),
    }
}

/// [`check_of_order`] for such passes: what [`batched_passes_beside_terms`] would say.
pub fn check_passes_beside_terms(
    plan: &ExecutableModelPlan,
    solver: &GenericOdeSolverPolicy,
    order: OdeBatchOrder,
) -> Result<()> {
    if takes_terms_alone(plan, solver) {
        return Ok(());
    }
    check_of_order(plan, solver, order)
}

fn has_ode(plan: &ExecutableModelPlan) -> bool {
    matches!(plan.kernel, CompiledComponent::GenericOde(_))
}

/// `work` of every item, a value pass each, in order (see [`OdeBatch::evaluate`]), at the back end of the run where
/// one is installed and otherwise on the threads of the current region. A plan the installed
/// back end has no form of is refused by name, never run elsewhere in silence.
pub fn batched<R: Send>(
    axis: impl Into<mantra_exec::Axes>,
    solver: &GenericOdeSolverPolicy,
    subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
    items: &[usize],
    work: impl Fn(usize) -> R + Sync + Send,
) -> Result<Vec<R>> {
    batched_of_order(axis, solver, OdeBatchOrder::Value, subjects, items, work)
}

/// [`batched`] of passes at `order`.
pub fn batched_of_order<R: Send>(
    axis: impl Into<mantra_exec::Axes>,
    solver: &GenericOdeSolverPolicy,
    order: OdeBatchOrder,
    subjects: &[(&ExecutableModelPlan, &SubjectEvents)],
    items: &[usize],
    work: impl Fn(usize) -> R + Sync + Send,
) -> Result<Vec<R>> {
    let installed = mantra_exec::context::<Installed>();
    let (Some(installed), Some((plan, _))) = (installed, subjects.first()) else {
        let indices: Vec<usize> = (0..items.len()).collect();
        return Ok(mantra_exec::map(axis, &indices, |&item| work(item)));
    };
    let batch = installed.taken(plan, solver, order)?;
    // A second-order lane's states are many numbers, and every lane's are held until its item is
    // evaluated: the items go in turns that hold a bounded count. A value batch goes whole.
    let turn = match order {
        OdeBatchOrder::Value => items.len(),
        OdeBatchOrder::Second { .. } => {
            let problem = batch.problem.lock().expect("the batch's problem").clone();
            let times = subjects.iter().map(|(_, subject)| subject.events.len());
            let longest = times.max().unwrap_or(0) + 1;
            NUMBERS_HELD / (longest * problem.compartments * problem.entries)
        }
    };
    let mut results = Vec::with_capacity(items.len());
    for (at, turn_items) in items.chunks(turn.max(1)).enumerate() {
        let from = at * turn.max(1);
        let (found, report) = batch.evaluate(subjects, turn_items, |item| work(from + item));
        installed.count(&report);
        results.extend(found);
    }
    Ok(results)
}

/// Refuses by name a plan or solver the installed back end has no form of, before any work: what
/// [`batched`] would say at its first batch. Nothing is refused where none is installed.
pub fn check(plan: &ExecutableModelPlan, solver: &GenericOdeSolverPolicy) -> Result<()> {
    check_of_order(plan, solver, OdeBatchOrder::Value)
}

/// [`check`] of passes at `order`: what [`batched_of_order`] would say.
pub fn check_of_order(
    plan: &ExecutableModelPlan,
    solver: &GenericOdeSolverPolicy,
    order: OdeBatchOrder,
) -> Result<()> {
    match mantra_exec::context::<Installed>() {
        Some(installed) => installed.taken(plan, solver, order).map(|_| ()),
        None => Ok(()),
    }
}

/// Whether a back end is installed for the running work and has a form of `plan`'s passes at
/// `order`: for a step that is batched where it can be, in a run whose batches are others.
pub fn takes(
    plan: &ExecutableModelPlan,
    solver: &GenericOdeSolverPolicy,
    order: OdeBatchOrder,
) -> bool {
    is_installed() && check_of_order(plan, solver, order).is_ok()
}

/// Refuses by name a workload that has no batched form at all, where a back end is installed: a
/// run that asked for a device and put nothing on it would otherwise end as if it had used one
/// (issue #480). Nothing is refused where none is installed.
pub fn refuse_unbatched(why: &str) -> Result<()> {
    match mantra_exec::context::<Installed>() {
        Some(installed) => Err(MantraError::Unsupported(format!(
            "{} does not run this model: {why}",
            installed.name()
        ))),
        None => Ok(()),
    }
}

/// Whether a back end is installed for the running work.
pub fn is_installed() -> bool {
    mantra_exec::context::<Installed>().is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    const CALL: Duration = Duration::from_millis(200);

    /// Holds each call for `CALL`, the first two until both are inside.
    struct Slow(Barrier, Mutex<usize>);

    impl OdeBatchBackend for Slow {
        fn name(&self) -> String {
            "slow".into()
        }

        fn solve(
            &self,
            _: &OdeBatchProblem,
            _: &OdeLanes,
        ) -> std::result::Result<Vec<LaneStates>, String> {
            let call = {
                let mut calls = self.1.lock().unwrap();
                *calls += 1;
                *calls
            };
            if call <= 2 {
                self.0.wait();
            }
            std::thread::sleep(CALL);
            Ok(Vec::new())
        }
    }

    /// Two chains that wait for the device together pass one stretch of time, not two, and the time
    /// between calls is nobody's.
    #[test]
    fn callers_at_once_do_not_make_the_device_s_seconds_exceed_the_elapsed_ones() {
        let model = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/models/friberg-myelosuppression/model.json"
        );
        let package = mantra_model::load_model_package(&std::fs::read(model).unwrap()).unwrap();
        let plan = package.package.compile().unwrap();
        let solver = GenericOdeSolverPolicy {
            value_only: GenericOdeSolverMethod::Tsit45Jet,
            ..GenericOdeSolverPolicy::default()
        };
        let problem = problem(&plan, &solver, OdeBatchOrder::Value).unwrap();
        let installed = Installed::new(Arc::new(Slow(Barrier::new(2), Mutex::new(0))));
        let ask = || {
            let answer = installed.backend().solve(&problem, &OdeLanes::default());
            assert_eq!(answer, Ok(Vec::new()));
        };
        let elapsed = Instant::now();
        std::thread::scope(|threads| {
            threads.spawn(ask);
            threads.spawn(ask);
        });
        let together = installed.report().seconds[1];
        let passed = elapsed.elapsed().as_secs_f64();
        assert!(together <= passed, "{together} s of {passed} s");
        assert!(together >= CALL.as_secs_f64(), "{together} s");
        std::thread::sleep(CALL);
        ask();
        let after = installed.report().seconds[1];
        let passed = elapsed.elapsed().as_secs_f64();
        assert!(after >= together + CALL.as_secs_f64(), "{after} s");
        assert!(
            after <= passed - CALL.as_secs_f64(),
            "{after} s of {passed} s"
        );
    }
}
