//! The observation term of many (subject, parameter set, latent vector) items at a back end that
//! runs an item whole (issue #480): random effects in, one number out.
//!
//! [`crate::ode_batch`] hands a back end the solves of an item and does the rest itself, which
//! suits work that needs the states. Here the back end does all of [`crate::observation_nll_at_eta`]:
//! the individual parameters, the steps, the doses, the read-outs and the residual law. What it
//! runs is recorded from the engine's own source ([`ValueProblem`]), never written a second time,
//! and what does not change between items, a subject's records, is one table ([`ValueTables`]) a
//! back end keeps for as long as the caller does. Parameter values, covariates and residual
//! scales are inputs ([`ValueLane`]), so another parameter set needs no new program.
//!
//! The contract is the engine's bits or no answer. A plan is refused by name
//! ([`ValueRefusal::Plan`]); a subject the tables cannot hold is the engine's, with the reason;
//! and an item that leaves what was recorded, or whose term is not a finite number, is the
//! engine's too, which gives its value or its error. Every item is counted once.
//!
//! Implemented: every stepped closed-form kernel (`kernel_program::stepped`: one-compartment,
//! mammillary by its spectral modes, Michaelis-Menten and zero-order elimination, and linear
//! systems by the matrix exponential, whose step is recorded a path at a time), with
//! additive, proportional, combined and lognormal residual laws. A back end runs the kernel's
//! own step, dose and read-out as recorded programs over the kernel's **carriers**: everything
//! it holds between two records. Where the individual parameters lower to a program and the
//! kernel's seed is recorded too (the one-compartment kernel), a back end forms an item's
//! carriers itself from the lane's fixed leaves and the item's random effects
//! ([`ValueSeed::Recorded`]); elsewhere the engine seeds each item as its value pass does and
//! hands the carriers over ([`ValueSeed::Given`]). A subject's table is a list of steps; an
//! action that changes the lane's leaves (a covariate's step) can join [`ValueAction`] without
//! another format.

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use mantra_data::SubjectEvents;
use mantra_model::lanes::recorded::{ScalarProgram, ScalarScratch};
use mantra_model::residual_law::GaussianLaw;
use mantra_model::{CompiledComponent, ExecutableModelPlan, GenericOdeSolverPolicy, TapeIdentity};
use mantra_types::Result;

use crate::kernel_program::staging::{stage, StagedProgram};
use crate::kernel_program::stepped::{OneCompartment, Recording, Stepped};
use crate::kernel_program::ValueProgram;
use crate::kernel_steps::is_observation_class;
use crate::ode_batch::records::{record_terms, LawTerms};
use crate::ode_batch::OdeBatchReport;
use crate::prepared::RecordKind;
use crate::PredictionRecordState;

/// Why a plan or a subject has no batched value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValueRefusal {
    Plan(String),
    Subject(String),
}

impl std::fmt::Display for ValueRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Plan(why) | Self::Subject(why) => formatter.write_str(why),
        }
    }
}

/// The individual parameters and a seed's carriers as programs: what a back end forms an item's
/// carriers from.
#[derive(Debug, Clone)]
pub struct RecordedSeed {
    /// What the individual parameters compute: a plan of another tape is not this problem's.
    pub tape: TapeIdentity,
    /// The individual parameters from the lane's fixed leaves and then `random`'s effects: one
    /// program per path met, each the engine's bits where its guards hold. An item whose values
    /// are not all positive and finite has no value here.
    pub individual: Vec<ScalarProgram>,
    /// The fixed leaves of a lane.
    pub fixed: usize,
    /// The random effect each random leaf is.
    pub random: Vec<usize>,
    /// The individual parameters' count.
    pub parameters: usize,
    /// The carriers of a seed with no amount, from the individual parameters.
    pub carriers: ScalarProgram,
}

/// How an item's carriers are formed.
#[derive(Debug, Clone)]
pub enum ValueSeed {
    /// By the back end, from the lane's fixed leaves and the item's random effects.
    Recorded(RecordedSeed),
    /// By the engine: an item's numbers are its carriers.
    Given,
}

/// A stepped kernel as a back end runs it. A program reads the carriers and then, for a step,
/// the interval and, for a dose, its number.
#[derive(Debug, Clone, Default)]
pub struct ValueKernel {
    /// The numbers the kernel holds between two records.
    pub carriers: usize,
    /// The carriers a step or a dose writes, ascending: what those programs return, followed by
    /// one number that is not zero where the engine reports an error.
    pub state: Vec<u32>,
    /// The carrier that holds a step's constant inflow, and the one that holds its
    /// extravascular one.
    pub inflow: Option<u32>,
    pub depot_inflow: Option<u32>,
    /// The step over a positive interval, an arm at a time: each holds the engine's bits where
    /// its guards do. An arm's early part reads the interval and the carriers nothing writes,
    /// the inflows among them.
    pub steps: Vec<StagedProgram>,
    /// Whether an arm is one path of the step: an item that meets none ends
    /// [`ValueEnd::NoStep`], and the engine records the arm it takes there.
    pub one_path: bool,
    /// Per [`ValueAction`] that is a dose, what it does to the carriers.
    pub doses: Vec<(i32, ScalarProgram)>,
    /// Per endpoint, the prediction a record of it reads.
    pub read_outs: Vec<ScalarProgram>,
}

impl ValueKernel {
    /// The numbers every arm's early part hands on, end to end.
    pub fn carried(&self) -> usize {
        self.steps.iter().map(StagedProgram::carried).sum()
    }

    /// The programs of `template`'s kernel over `endpoints` endpoints.
    fn of(template: &dyn Stepped, endpoints: usize) -> std::result::Result<Self, String> {
        let at = template.carriers();
        let count = at.len();
        let with = |extra: f64| at.iter().copied().chain([extra]).collect::<Vec<f64>>();
        let refused = |what: &str| {
            let what = what.to_owned();
            move |why: mantra_model::lanes::recorded::RecordingRefusal| {
                format!("the kernel's {what} does not record: {why}")
            }
        };
        let one_path = template.one_path();
        let (mut step, _) = template
            .record(Recording::Step, &with(0.75), !one_path)
            .map_err(refused("step"))?;
        let mut doses = Vec::new();
        for (action, kind) in [
            (ValueAction::Central, RecordKind::BolusDose),
            (ValueAction::Depot, RecordKind::ExtravascularDose),
        ] {
            // A kind the kernel has no place for is left out: an item that meets it is the
            // engine's.
            if let Ok((program, out)) = template.record(Recording::Dose(kind), &with(3.0), true) {
                if out[count] == 0.0 {
                    doses.push((action as i32, program));
                }
            }
        }
        // Inputs are a recording's first operations, in order.
        let writes =
            |program: &ScalarProgram, carrier: usize| program.outputs[carrier] != carrier as u32;
        let state: Vec<u32> = (0..count)
            .filter(|&carrier| {
                writes(&step, carrier) || doses.iter().any(|(_, dose)| writes(dose, carrier))
            })
            .map(|carrier| carrier as u32)
            .collect();
        let inflows = [template.inflow(), template.depot_inflow()];
        let returned = |program: &mut ScalarProgram| returned(&state, count, program);
        returned(&mut step);
        doses.iter_mut().for_each(|(_, dose)| returned(dose));
        let read_outs = (0..endpoints)
            .map(|endpoint| {
                template
                    .record(Recording::ReadOut(endpoint as u32), &at, true)
                    .map(|(program, _)| program)
                    .map_err(refused("read-out"))
            })
            .collect::<std::result::Result<_, _>>()?;
        Ok(Self {
            carriers: count,
            inflow: inflows[0].map(|inflow| inflow as u32),
            depot_inflow: inflows[1].map(|inflow| inflow as u32),
            steps: vec![stage(&step, |input| !state.contains(&(input as u32)))],
            one_path,
            doses,
            read_outs,
            state,
        })
    }

    /// The arm of the step `template`'s kernel takes at `at`, the carriers and then the
    /// interval; `None` where it does not record.
    fn arm(&self, template: &dyn Stepped, at: &[f64]) -> Option<StagedProgram> {
        let (mut step, _) = template.record(Recording::Step, at, false).ok()?;
        returned(&self.state, self.carriers, &mut step);
        Some(stage(&step, |input| !self.state.contains(&(input as u32))))
    }

    /// What `arm` makes of `at`, the carriers and then the interval: the state and then the
    /// error's number, or `None` where its guards do not hold.
    fn stepped(arm: &StagedProgram, at: &[f64]) -> Option<Vec<f64>> {
        let early = run(&arm.early, at)?;
        run(&arm.late, &[at, &early].concat())
    }
}

/// A program's outputs cut to the carriers `state` lists and then the error's number, which
/// follows the `count` carriers.
fn returned(state: &[u32], count: usize, program: &mut ScalarProgram) {
    program.outputs = state
        .iter()
        .map(|&carrier| carrier as usize)
        .chain([count])
        .map(|output| program.outputs[output])
        .collect();
}

fn run(program: &ScalarProgram, inputs: &[f64]) -> Option<Vec<f64>> {
    let mut out = vec![0.0; program.outputs.len()];
    program
        .evaluate(inputs, &mut out, &mut ScalarScratch::default())
        .then_some(out)
}

/// What a back end runs for every item of a batch, as recorded programs.
#[derive(Debug, Clone)]
pub struct ValueProblem {
    /// Unlike any other problem's of this process: a back end may keep what it made of it.
    pub identity: u64,
    pub seed: ValueSeed,
    /// The random effects of an item.
    pub effects: usize,
    /// The kernel's programs. Under [`ValueSeed::Given`] they are recorded from the first item
    /// that has a seed, and a problem is handed to a back end only once they are.
    pub kernel: ValueKernel,
    /// Each endpoint's law and its terms; none where the items' predictions are asked for.
    pub terms: Vec<(GaussianLaw, LawTerms)>,
    /// The plan's endpoints.
    pub endpoints: usize,
    /// Whether an item's answer is the prediction at each of its reads, in their order, in
    /// place of its observation term: a simulation's items.
    pub predictions: bool,
}

/// A number no other call of this process gets.
fn identity() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl ValueProblem {
    /// The fixed leaves of a lane.
    pub fn fixed(&self) -> usize {
        match &self.seed {
            ValueSeed::Recorded(seed) => seed.fixed,
            ValueSeed::Given => 0,
        }
    }

    /// The numbers of a lane: its fixed leaves, then each endpoint's two scales.
    pub fn lane_width(&self) -> usize {
        self.fixed() + 2 * self.terms.len()
    }

    /// The numbers of an item: its random effects, or its carriers.
    pub fn item_width(&self) -> usize {
        match &self.seed {
            ValueSeed::Recorded(_) => self.effects,
            ValueSeed::Given => self.kernel.carriers,
        }
    }
}

/// What a step does once the amounts are advanced over its interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ValueAction {
    /// The inflow changes: the next step's says to what.
    Nothing = 0,
    /// Adds the step's number to the central amount.
    Central = 1,
    /// Adds the step's number to the depot amount.
    Depot = 2,
    /// Scores the step's number, an observation, at the prediction.
    Read = 3,
    /// Scores an observation below the step's number at the prediction.
    ReadBelow = 4,
}

/// One record of a subject, in the engine's step order.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct ValueStep {
    /// The time since the step before it. Zero leaves the amounts as they are.
    pub interval: f64,
    /// The constant inflow over the interval.
    pub inflow: f64,
    /// The constant inflow of extravascular doses over the interval, where the kernel holds it
    /// apart.
    pub depot_inflow: f64,
    pub number: f64,
    pub action: i32,
    /// The endpoint a read is of.
    pub endpoint: i32,
}

/// The records of a population as a back end reads them, the same for every item: uploaded once
/// and known by [`Self::identity`] from then on.
#[derive(Debug)]
pub struct ValueTables {
    identity: u64,
    pub steps: Vec<ValueStep>,
    /// Per subject, its steps' range, or why it has none.
    pub subjects: Vec<std::result::Result<(u32, u32), ValueRefusal>>,
}

impl ValueTables {
    /// Unlike any other tables' of this process.
    pub fn identity(&self) -> u64 {
        self.identity
    }

    /// The tables of subjects' steps end to end, each subject's or why it has none.
    pub(crate) fn of(found: Vec<std::result::Result<Vec<ValueStep>, ValueRefusal>>) -> Arc<Self> {
        let mut all = Vec::new();
        let subjects = found
            .into_iter()
            .map(|found| {
                let steps = found?;
                let first = all.len();
                all.extend(steps);
                let place = |at: usize| {
                    u32::try_from(at)
                        .map_err(|_| ValueRefusal::Subject("the records are too many".into()))
                };
                Ok((place(first)?, place(all.len())?))
            })
            .collect();
        Arc::new(Self {
            identity: identity(),
            steps: all,
            subjects,
        })
    }
}

/// A parameter set of one subject: what an item reads beside its random effects.
pub struct ValueLane<'a> {
    /// The plan under the parameter set, bound to the subject's covariates.
    pub plan: &'a ExecutableModelPlan,
    pub subject: &'a SubjectEvents,
    /// The subject's place in the tables.
    pub table: usize,
}

/// Lanes read once for as many batches as their parameter values hold (see
/// [`ValueBatch::lanes`]).
pub struct ValueLanes<'a> {
    lanes: Vec<ValueLane<'a>>,
    tables: Arc<ValueTables>,
    /// Per lane, its place among those a back end can take, or why it is the engine's.
    places: Vec<std::result::Result<u32, String>>,
    ranges: Vec<(u32, u32)>,
    inputs: Vec<f64>,
}

/// The items a back end is asked for.
#[derive(Debug, Clone, Copy)]
pub struct ValueItems<'a> {
    /// Per lane, its steps' range.
    pub ranges: &'a [(u32, u32)],
    /// Per lane in turn, its fixed leaves, then each endpoint's two scales.
    pub inputs: &'a [f64],
    /// Per item, its lane.
    pub lane: &'a [u32],
    /// Per item in turn, its numbers ([`ValueProblem::item_width`] of them): its random effects,
    /// or its carriers.
    pub per_item: &'a [f64],
    /// Per item, where its answer starts among the batch's numbers: one number an item, or under
    /// [`ValueProblem::predictions`] one a read of its lane.
    pub first: &'a [u32],
    /// The batch's numbers.
    pub numbers: usize,
}

/// What a back end made of a batch.
#[derive(Debug, Clone, PartialEq)]
pub struct ValueAnswer {
    /// One end per item, in order.
    pub ends: Vec<ValueEnd>,
    /// The batch's numbers ([`ValueItems::numbers`] of them): each item's from its
    /// [`ValueItems::first`] on, where it ended [`ValueEnd::Value`].
    pub numbers: Vec<f64>,
}

/// How an item ended at the back end.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ValueEnd {
    /// The item's numbers are its answer.
    Value,
    /// No recorded path of the individual parameters held: recording one there may answer it.
    NoArm,
    /// No recorded arm of the kernel's step held at one of the item's steps, likewise.
    NoStep,
    /// The engine evaluates the item.
    Unfinished,
}

/// A back end that evaluates items whole with the engine's bits.
pub trait ValueBatchBackend: Send + Sync {
    fn name(&self) -> String;
    /// `Err` where the back end itself failed or has no form of the problem: every item is then
    /// the engine's.
    fn evaluate(
        &self,
        problem: &ValueProblem,
        tables: &Arc<ValueTables>,
        items: &ValueItems<'_>,
    ) -> std::result::Result<ValueAnswer, String>;
}

pub(crate) fn problem(
    plan: &ExecutableModelPlan,
    solver: GenericOdeSolverPolicy,
    predictions: bool,
) -> std::result::Result<ValueProblem, ValueRefusal> {
    let refused = |why: String| ValueRefusal::Plan(why);
    let no_form = || {
        refused(format!(
            "`{}` has no batched closed form",
            plan.kernel.kind_name()
        ))
    };
    if matches!(plan.kernel, CompiledComponent::GenericOde(_)) {
        return Err(no_form());
    }
    ValueProgram::new(plan, solver).map_err(|why| match why {
        crate::kernel_program::ProgramRefusal::Kernel(_) => no_form(),
        why => refused(why.to_string()),
    })?;
    if !crate::kernel_program::has_stepped_seed(plan) {
        return Err(no_form());
    }
    if !predictions && !plan.residual_effect_bindings.is_empty() {
        return Err(refused("a residual scale has a random effect".into()));
    }
    if plan.declares_state_values() {
        return Err(refused("the model declares initial amounts".into()));
    }
    // A prediction is read before any residual law.
    let scored = if predictions { 0 } else { plan.endpoints.len() };
    let endpoints = plan.endpoints.len();
    let terms: Vec<(GaussianLaw, LawTerms)> = plan.endpoints[..scored]
        .iter()
        .map(|endpoint| {
            let Some((law, _)) = GaussianLaw::of(&endpoint.residual) else {
                return Err(refused(format!(
                    "endpoint `{}`'s likelihood is not additive, proportional, combined or \
                     lognormal",
                    endpoint.id.0
                )));
            };
            Ok((law, record_terms(law).map_err(refused)?))
        })
        .collect::<std::result::Result<_, _>>()?;
    let effects = plan.eta_ids.len();
    // The one-compartment kernel's seed is its rates, which record; its individual parameters
    // are a back end's to form where they lower to a program.
    let recorded = match (&plan.kernel, plan.individual_value_leaves()) {
        (CompiledComponent::OneCompartmentLinear(kernel), Some(leaves)) => {
            Some((kernel.absorption_rate.is_some(), leaves))
        }
        _ => None,
    };
    let Some((depot, (tape, fixed, random))) = recorded else {
        return Ok(ValueProblem {
            identity: identity(),
            seed: ValueSeed::Given,
            effects,
            kernel: ValueKernel::default(),
            terms,
            endpoints,
            predictions,
        });
    };
    let parameters = [2.0, 10.0, 1.5];
    let parameters = &parameters[..if depot { 3 } else { 2 }];
    let (carriers, mut at) =
        OneCompartment::record_seed(depot, parameters).map_err(|why| refused(why.to_string()))?;
    let amounts = at.len() - 3;
    at[amounts..].copy_from_slice(&[12.0, 40.0, 3.0]);
    let kernel = ValueKernel::of(&OneCompartment { depot, at }, endpoints).map_err(refused)?;
    Ok(ValueProblem {
        identity: identity(),
        seed: ValueSeed::Recorded(RecordedSeed {
            tape,
            individual: Vec::new(),
            fixed,
            random,
            parameters: parameters.len(),
            carriers,
        }),
        effects,
        kernel,
        terms,
        endpoints,
        predictions,
    })
}

/// The steps of `subject` under its bound `plan`: its records as scored, or with `predictions`
/// every record that has a prediction as a read of it.
fn steps(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
    predictions: bool,
) -> std::result::Result<Vec<ValueStep>, ValueRefusal> {
    let refused = |why: &str| ValueRefusal::Subject(why.into());
    if !plan.series_backed_covariates.is_empty()
        || !plan.series_backed_categorical_covariates.is_empty()
        || !plan.has_covariate_occurred_series.is_empty()
    {
        return Err(refused(
            "a covariate that varies in time changes the closed form's parameters",
        ));
    }
    if subject.start_equilibration().is_some() {
        return Err(refused("the subject starts at an equilibrium"));
    }
    if subject.has_steady_state_reset() {
        return Err(refused("the subject has a steady-state reset"));
    }
    let program = ValueProgram::new(plan, solver)
        .and_then(|program| program.subject_of_bound_plan(subject))
        .map_err(|why| ValueRefusal::Subject(why.to_string()))?;
    let mut rows = program.rows().iter();
    let columns = program.columns();
    // A constant rate is the records' numbers alone, kept here as each kernel's own dosing
    // keeps it: into the central compartment, and where the kernel takes an extravascular one as
    // its number (the matrix exponential's), into that route's compartment, which may be the
    // same one. That kernel floors a stop at zero and reports nothing.
    let rest = crate::kernel_program::stepped::Value {
        value: 0.0,
        derivatives: [],
    };
    let mut inflows = [rest, rest];
    let by_number = matches!(plan.kernel, CompiledComponent::MatrixExponential(_));
    let apart = usize::from(
        crate::matrix_exponential::dose_targets(plan).is_ok_and(|(first, second)| first != second),
    );
    let mut time = 0.0;
    let mut out = Vec::with_capacity(columns.step_order.len());
    // Doses the scalar loop reports an error for are its to report.
    let faulted = || refused("the records are ones the engine reports an error for");
    for &record in &columns.step_order {
        let record = record as usize;
        let interval = columns.time[record] - time;
        if interval != 0.0 {
            time = columns.time[record];
        }
        // Not `< 0.0`: a time that is not a number is no interval either.
        if !(interval >= 0.0 && interval.is_finite()) {
            return Err(faulted());
        }
        let mut step = ValueStep {
            interval,
            inflow: inflows[0].value,
            depot_inflow: inflows[1].value,
            number: columns.value[record],
            action: ValueAction::Nothing as i32,
            endpoint: 0,
        };
        let kind = columns.kind[record];
        match kind {
            RecordKind::BolusDose => step.action = ValueAction::Central as i32,
            RecordKind::ExtravascularDose => step.action = ValueAction::Depot as i32,
            RecordKind::InfusionStart | RecordKind::InfusionStop => {
                let over = crate::kernel_steps::constant_rate(kind, &mut inflows[0], step.number);
                if over && !by_number {
                    return Err(faulted());
                }
            }
            RecordKind::ExtravascularInfusionStart | RecordKind::ExtravascularInfusionStop
                if by_number =>
            {
                let kind = if kind == RecordKind::ExtravascularInfusionStart {
                    RecordKind::InfusionStart
                } else {
                    RecordKind::InfusionStop
                };
                crate::kernel_steps::constant_rate(kind, &mut inflows[apart], step.number);
            }
            _ if is_observation_class(kind) => {
                let row = rows.next().ok_or_else(faulted)?;
                match (row.record_state, row.observation) {
                    (PredictionRecordState::Aggregate, _) => {
                        return Err(refused("an aggregate record"))
                    }
                    (
                        PredictionRecordState::Observed
                        | PredictionRecordState::Censored
                        | PredictionRecordState::Missing
                        | PredictionRecordState::Excluded,
                        _,
                    ) if predictions => {
                        step.action = ValueAction::Read as i32;
                        step.number = 0.0;
                        step.endpoint = row.endpoint as i32;
                    }
                    (PredictionRecordState::Observed, Some(observation)) => {
                        step.action = ValueAction::Read as i32;
                        step.number = observation;
                        step.endpoint = row.endpoint as i32;
                    }
                    (PredictionRecordState::Missing | PredictionRecordState::Excluded, _) => {}
                    (PredictionRecordState::Censored, _) => {
                        let Ok(Some(limit)) = crate::gaussian_censoring_limit(row) else {
                            return Err(refused("a record censored other than from the left"));
                        };
                        step.action = ValueAction::ReadBelow as i32;
                        step.number = limit;
                        step.endpoint = row.endpoint as i32;
                    }
                    (PredictionRecordState::Observed, None) => return Err(faulted()),
                }
            }
            // A constant rate into a depot is a share of the dose, which is a parameter's.
            RecordKind::ExtravascularInfusionStart | RecordKind::ExtravascularInfusionStop => {
                return Err(refused("a constant-rate extravascular dose"));
            }
            _ => return Err(faulted()),
        }
        if step.interval != 0.0 || step.action != ValueAction::Nothing as i32 {
            out.push(step);
        }
    }
    Ok(out)
}

/// Per item its answer's numbers or why it is the engine's, and the seconds before the back end
/// was asked and those it took.
pub(crate) type Answers<'a> = (
    Vec<std::result::Result<Vec<f64>, Cow<'a, str>>>,
    [std::time::Duration; 2],
);

/// The most paths of the individual parameters a batch records, and the most arms of a step. An
/// item on another is the engine's.
const MAX_ARMS: usize = 16;

/// Runs an item of a given seed through `steps` by the kernel's programs as a back end does,
/// from `carriers`, and records the arm the step takes wherever none of the problem's holds.
/// `false` where the item cannot be run to its end so: no arm records, or there are
/// [`MAX_ARMS`], or the item is one the engine reports an error for.
fn walk(
    problem: &mut Arc<ValueProblem>,
    template: &dyn Stepped,
    steps: &[ValueStep],
    carriers: &[f64],
) -> bool {
    let count = problem.kernel.carriers;
    let mut at = carriers.to_vec();
    at.push(0.0);
    let write = |kernel: &ValueKernel, at: &mut [f64], returned: &[f64]| {
        for (&carrier, &value) in kernel.state.iter().zip(returned) {
            at[carrier as usize] = value;
        }
        returned[kernel.state.len()] == 0.0
    };
    for step in steps {
        if step.interval != 0.0 {
            at[count] = step.interval;
            let kernel = &problem.kernel;
            for (carrier, inflow) in [
                (kernel.inflow, step.inflow),
                (kernel.depot_inflow, step.depot_inflow),
            ] {
                match carrier {
                    Some(carrier) => at[carrier as usize] = inflow,
                    None if inflow != 0.0 => return false,
                    None => {}
                }
            }
            let held = kernel
                .steps
                .iter()
                .find_map(|arm| ValueKernel::stepped(arm, &at));
            let stepped = match held {
                Some(stepped) => stepped,
                None => {
                    if kernel.steps.len() >= MAX_ARMS {
                        return false;
                    }
                    let Some(arm) = kernel.arm(template, &at) else {
                        return false;
                    };
                    // A recording that does not answer where it was made would be asked for
                    // forever.
                    let Some(stepped) = ValueKernel::stepped(&arm, &at) else {
                        return false;
                    };
                    let problem = Arc::make_mut(problem);
                    problem.kernel.steps.push(arm);
                    problem.identity = identity();
                    stepped
                }
            };
            if !write(&problem.kernel, &mut at, &stepped) {
                return false;
            }
        }
        let dose = [ValueAction::Central as i32, ValueAction::Depot as i32].contains(&step.action);
        if dose {
            let kernel = &problem.kernel;
            let dosed = kernel
                .doses
                .iter()
                .find(|(action, _)| *action == step.action)
                .and_then(|(_, dose)| {
                    let mut inputs = at[..count].to_vec();
                    inputs.push(step.number);
                    run(dose, &inputs)
                });
            match dosed {
                Some(dosed) if write(kernel, &mut at, &dosed) => {}
                _ => return false,
            }
        }
    }
    true
}

/// A plan's batched values at one back end.
pub struct ValueBatch {
    backend: Arc<dyn ValueBatchBackend>,
    solver: GenericOdeSolverPolicy,
    /// The plan's kernel: a plan of another is not this batch's.
    kernel: CompiledComponent,
    predictions: bool,
    problem: Mutex<Arc<ValueProblem>>,
}

impl ValueBatch {
    pub fn new(
        backend: Arc<dyn ValueBatchBackend>,
        plan: &ExecutableModelPlan,
        solver: GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, ValueRefusal> {
        Self::of(backend, plan, solver, false)
    }

    /// A plan's batched predictions: an item's answer is [`crate::simulate_subject_predictions`]'
    /// numbers ([`Self::answers`]).
    pub fn of_predictions(
        backend: Arc<dyn ValueBatchBackend>,
        plan: &ExecutableModelPlan,
        solver: GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, ValueRefusal> {
        Self::of(backend, plan, solver, true)
    }

    fn of(
        backend: Arc<dyn ValueBatchBackend>,
        plan: &ExecutableModelPlan,
        solver: GenericOdeSolverPolicy,
        predictions: bool,
    ) -> std::result::Result<Self, ValueRefusal> {
        Ok(Self {
            backend,
            solver,
            kernel: plan.kernel.clone(),
            predictions,
            problem: Mutex::new(Arc::new(problem(plan, solver, predictions)?)),
        })
    }

    /// The tables of `subjects`, each beside a plan bound to its covariates. They hold no
    /// parameter's value, so they serve every parameter set of the plan.
    pub fn tables(&self, subjects: &[(&ExecutableModelPlan, &SubjectEvents)]) -> Arc<ValueTables> {
        let found = mantra_exec::map(mantra_exec::Axis::Subject, subjects, |(plan, subject)| {
            self.steps(plan, subject)
        });
        ValueTables::of(found)
    }

    /// The steps of `subject` under `plan`, bound to its covariates, or why it has none.
    pub(crate) fn steps(
        &self,
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
    ) -> std::result::Result<Vec<ValueStep>, ValueRefusal> {
        steps(plan, subject, self.solver, self.predictions)
    }

    /// Whether `plan` is one of this batch's: its lanes are then read by [`Self::lanes`].
    pub(crate) fn is_of(&self, plan: &ExecutableModelPlan) -> bool {
        let problem = self.problem.lock().expect("the batch's problem").clone();
        plan.kernel == self.kernel
            && plan.eta_ids.len() == problem.effects
            && lane_inputs(&problem, plan).is_some()
    }

    /// The random effects of an item.
    pub(crate) fn effects(&self) -> usize {
        self.problem.lock().expect("the batch's problem").effects
    }

    /// `lanes` over `tables`: their parameter values are read here, once.
    pub fn lanes<'a>(
        &self,
        tables: &Arc<ValueTables>,
        lanes: Vec<ValueLane<'a>>,
    ) -> ValueLanes<'a> {
        let problem = self.problem.lock().expect("the batch's problem").clone();
        let read = mantra_exec::map(mantra_exec::Axis::Subject, &lanes, |lane| {
            let range = tables.subjects[lane.table]
                .as_ref()
                .map_err(|why| why.to_string())?;
            let inputs =
                lane_inputs(&problem, lane.plan).ok_or("the lane's plan is not the batch's")?;
            Ok::<_, String>((*range, inputs))
        });
        let (mut ranges, mut inputs) = (Vec::new(), Vec::new());
        let places = read
            .into_iter()
            .map(|read| {
                let (range, of_lane) = read?;
                ranges.push(range);
                inputs.extend(of_lane);
                Ok((ranges.len() - 1) as u32)
            })
            .collect();
        ValueLanes {
            lanes,
            tables: Arc::clone(tables),
            places,
            ranges,
            inputs,
        }
    }

    /// What the back end came to for every item, in order, or why the item is the engine's:
    /// [`Self::evaluate`] before the engine is asked for anything. With them, the seconds before
    /// the back end was asked and those it took.
    pub(crate) fn ends<'a>(
        &self,
        lanes: &'a ValueLanes<'_>,
        items: &[u32],
        effects: &[f64],
    ) -> (
        Vec<std::result::Result<f64, Cow<'a, str>>>,
        [std::time::Duration; 2],
    ) {
        let (ends, times) = self.answers(lanes, items, effects);
        let first = |numbers: Vec<f64>| numbers[0];
        (ends.into_iter().map(|end| end.map(first)).collect(), times)
    }

    /// [`Self::ends`] with every number of an item's answer: its term, or under
    /// [`Self::of_predictions`] the prediction of each record that has one, in their order.
    pub(crate) fn answers<'a>(
        &self,
        lanes: &'a ValueLanes<'_>,
        items: &[u32],
        effects: &[f64],
    ) -> Answers<'a> {
        let mut clock = std::time::Instant::now();
        let mut lap = || std::mem::replace(&mut clock, std::time::Instant::now()).elapsed();
        let mut problem = self.problem.lock().expect("the batch's problem").clone();
        let width = problem.effects;
        assert_eq!(effects.len(), items.len() * width, "the items' effects");
        let of_item = |item: usize| &effects[item * width..(item + 1) * width];
        let ValueLanes {
            lanes,
            tables,
            places,
            ranges,
            inputs,
        } = lanes;
        // What each item came to; `None` is the engine's, for the reason beside it.
        let mut ends: Vec<std::result::Result<Vec<f64>, Cow<'_, str>>> = items
            .iter()
            .map(|&lane| match &places[lane as usize] {
                Ok(_) => Err("the back end was not asked".into()),
                Err(why) => Err(Cow::Borrowed(why.as_str())),
            })
            .collect();
        let mut pending: Vec<usize> = (0..items.len())
            .filter(|&item| places[items[item] as usize].is_ok())
            .collect();
        let place = |item: usize| {
            *places[items[item] as usize]
                .as_ref()
                .expect("a placed lane")
        };
        let stride = problem.lane_width();
        // The leaves a recorded seed's individual parameters read at `item`.
        let leaves = |seed: &RecordedSeed, item: usize| -> Vec<f64> {
            let at = place(item) as usize * stride;
            let random = seed.random.iter().map(|&effect| of_item(item)[effect]);
            inputs[at..at + seed.fixed]
                .iter()
                .copied()
                .chain(random)
                .collect()
        };
        let plan_of = |item: usize| lanes[items[item] as usize].plan;
        // Under a given seed, each pending item's carriers as the engine's value pass seeds it.
        let mut given: std::collections::HashMap<usize, Vec<f64>> = Default::default();
        let seed_of = |item: usize| {
            let lane = &lanes[items[item] as usize];
            crate::kernel_program::stepped_seed(lane.plan, lane.subject, of_item(item))
        };
        let steps_of = |item: usize| {
            let (first, last) = ranges[place(item) as usize];
            &tables.steps[first as usize..last as usize]
        };
        match &problem.seed {
            ValueSeed::Recorded(seed) => {
                if let (Some(&item), true) = (pending.first(), seed.individual.is_empty()) {
                    let at = leaves(seed, item);
                    record_path(plan_of(item), &mut problem, &at);
                }
            }
            ValueSeed::Given => {
                let seed = seed_of;
                let seeded = mantra_exec::map(mantra_exec::Axis::Point, &pending, |&item| {
                    seed(item).map(|seed| seed.carriers())
                });
                if problem.kernel.steps.is_empty() {
                    let first = pending.iter().zip(&seeded).find(|(_, seed)| seed.is_some());
                    if let Some(template) = first.and_then(|(&item, _)| seed(item)) {
                        match ValueKernel::of(template.as_ref(), problem.endpoints) {
                            Ok(kernel) => {
                                let problem = Arc::make_mut(&mut problem);
                                problem.kernel = kernel;
                                problem.identity = identity();
                            }
                            Err(why) => {
                                for &item in &pending {
                                    ends[item] = Err(why.clone().into());
                                }
                                pending.clear();
                            }
                        }
                    }
                }
                let carriers = problem.kernel.carriers;
                let mut kept = Vec::new();
                for (&item, seed) in pending.iter().zip(seeded) {
                    match seed {
                        Some(seed)
                            if !problem.kernel.steps.is_empty() && seed.len() == carriers =>
                        {
                            kept.push(item);
                            given.insert(item, seed);
                        }
                        Some(_) => ends[item] = Err("the kernel is of another shape there".into()),
                        None => ends[item] = Err("the kernel has no seed there".into()),
                    }
                }
                pending = kept;
                // A step of one path has no arm of this population's until an item is run.
                if let (true, Some(&item)) = (problem.kernel.one_path, pending.first()) {
                    if let Some(template) = seed(item) {
                        walk(
                            &mut problem,
                            template.as_ref(),
                            steps_of(item),
                            &given[&item],
                        );
                    }
                }
            }
        }
        let prepared = lap();
        while !pending.is_empty() {
            let lane: Vec<u32> = pending.iter().map(|&item| place(item)).collect();
            // An item's numbers: its term, or a prediction a read.
            let predictions = problem.predictions;
            let reads = move |item: usize| match predictions {
                false => 1,
                true => steps_of(item)
                    .iter()
                    .filter(|step| step.action == ValueAction::Read as i32)
                    .count(),
            };
            let mut numbers = 0;
            let first: Vec<u32> = pending
                .iter()
                .map(|&item| {
                    let first = numbers;
                    numbers += reads(item);
                    first as u32
                })
                .collect();
            if u32::try_from(numbers).is_err() {
                for &item in &pending {
                    ends[item] = Err("the batch's numbers are too many".into());
                }
                break;
            }
            let kept: Vec<f64>;
            let request = ValueItems {
                ranges,
                inputs,
                lane: &lane,
                per_item: if matches!(problem.seed, ValueSeed::Given) {
                    kept = pending
                        .iter()
                        .flat_map(|item| &given[item])
                        .copied()
                        .collect();
                    &kept
                } else if pending.len() == items.len() {
                    effects
                } else {
                    kept = pending.iter().flat_map(|&i| of_item(i)).copied().collect();
                    &kept
                },
                first: &first,
                numbers,
            };
            let found = self.backend.evaluate(&problem, tables, &request);
            let found = found.and_then(|found| {
                if found.ends.len() == pending.len() && found.numbers.len() == numbers {
                    Ok(found)
                } else {
                    Err(format!("{} did not answer every item", self.backend.name()))
                }
            });
            let found = match found {
                Ok(found) => found,
                Err(why) => {
                    for &item in &pending {
                        ends[item] = Err(why.clone().into());
                    }
                    break;
                }
            };
            let known = match &problem.seed {
                ValueSeed::Recorded(seed) => seed.individual.len(),
                ValueSeed::Given => 0,
            };
            let arms = problem.kernel.steps.len();
            let mut again = Vec::new();
            let ValueAnswer {
                ends: found,
                numbers: found_numbers,
            } = found;
            for (at, (&item, end)) in pending.iter().zip(found).enumerate() {
                let answer = &found_numbers[first[at] as usize..][..reads(item)];
                ends[item] = match end {
                    ValueEnd::Value if answer.iter().all(|number| number.is_finite()) => {
                        Ok(answer.to_vec())
                    }
                    ValueEnd::Value | ValueEnd::Unfinished => {
                        Err("the term is not a finite number there".into())
                    }
                    ValueEnd::NoArm => {
                        if let ValueSeed::Recorded(seed) = &problem.seed {
                            let at = leaves(seed, item);
                            if seed.individual[known..]
                                .iter()
                                .any(|path| answers(path, &at))
                                || record_path(plan_of(item), &mut problem, &at)
                            {
                                again.push(item);
                            }
                        }
                        Err("no recorded path of the individual parameters".into())
                    }
                    ValueEnd::NoStep => {
                        // Asked again only where an arm was recorded since: an item the
                        // programs answer here and the back end does not is the engine's.
                        let template = given.get(&item).zip(seed_of(item));
                        let ran = template.is_some_and(|(carriers, template)| {
                            walk(&mut problem, template.as_ref(), steps_of(item), carriers)
                        });
                        if ran && problem.kernel.steps.len() > arms {
                            again.push(item);
                        }
                        Err("no recorded arm of the kernel's step".into())
                    }
                };
            }
            pending = again;
        }
        *self.problem.lock().expect("the batch's problem") = problem;
        (ends, [prepared, lap()])
    }

    /// [`crate::observation_nll_at_eta`] of every item, in order, bit for bit: `items` names each
    /// one's lane, and `effects` holds their random effects end to end.
    pub fn evaluate(
        &self,
        lanes: &ValueLanes<'_>,
        items: &[u32],
        effects: &[f64],
    ) -> (Vec<Result<f64>>, OdeBatchReport) {
        let (ends, [prepared, asked]) = self.ends(lanes, items, effects);
        let mut clock = std::time::Instant::now();
        let mut lap = || std::mem::replace(&mut clock, std::time::Instant::now()).elapsed();
        let width = self.effects();
        let of_item = |item: usize| &effects[item * width..(item + 1) * width];
        let lanes = &lanes.lanes;
        let indices: Vec<usize> = (0..items.len()).collect();
        let on_engine: Vec<usize> = indices.into_iter().filter(|&i| ends[i].is_err()).collect();
        let redone = mantra_exec::map(mantra_exec::Axis::Point, &on_engine, |&item| {
            let lane = &lanes[items[item] as usize];
            crate::observation_nll_at_eta(lane.plan, lane.subject, of_item(item), self.solver)
        });
        let mut redone = redone.into_iter();
        let mut report = OdeBatchReport::default();
        let results = ends
            .into_iter()
            .map(|end| match end {
                Ok(value) => {
                    report.solved += 1;
                    crate::telemetry::record_conditional_nll_call(
                        crate::telemetry::ConditionalOrder::Value,
                    );
                    Ok(value)
                }
                Err(why) => {
                    *report.engine.entry(why.into_owned()).or_default() += 1;
                    redone.next().expect("one result an item of the engine's")
                }
            })
            .collect();
        report.seconds = [prepared, asked, lap()].map(|time| time.as_secs_f64());
        (results, report)
    }
}

/// A lane's fixed leaves and each endpoint's scales; `None` for a plan of another program.
fn lane_inputs(problem: &ValueProblem, plan: &ExecutableModelPlan) -> Option<Vec<f64>> {
    if plan.endpoints.len() != problem.endpoints {
        return None;
    }
    let mut out = match &problem.seed {
        ValueSeed::Recorded(seed) => {
            if plan.individual_value_leaves()?.0 != seed.tape {
                return None;
            }
            plan.individual_value_fixed_leaves()?
        }
        ValueSeed::Given => Vec::new(),
    };
    for (endpoint, (law, _)) in plan.endpoints.iter().zip(&problem.terms) {
        let (found, scales) = GaussianLaw::of(&endpoint.residual)?;
        if found != *law {
            return None;
        }
        out.extend(scales);
    }
    Some(out)
}

fn answers(path: &ScalarProgram, inputs: &[f64]) -> bool {
    run(path, inputs).is_some()
}

/// Adds the path the individual parameters take at `inputs`, their fixed leaves and then their
/// random ones; `false` where there is none to add.
fn record_path(
    plan: &ExecutableModelPlan,
    problem: &mut Arc<ValueProblem>,
    inputs: &[f64],
) -> bool {
    let ValueSeed::Recorded(seed) = &problem.seed else {
        return false;
    };
    let (fixed, random) = inputs.split_at(seed.fixed);
    match plan.record_individual_values(fixed, random) {
        // A recording that does not answer where it was made would be asked for forever.
        Ok((path, _)) if seed.individual.len() < MAX_ARMS && answers(&path, inputs) => {
            let problem = Arc::make_mut(problem);
            if let ValueSeed::Recorded(seed) = &mut problem.seed {
                seed.individual.push(path);
            }
            problem.identity = identity();
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests;
