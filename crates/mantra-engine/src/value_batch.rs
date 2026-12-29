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
//! Implemented: the one-compartment closed form, with additive, proportional, combined and
//! lognormal residual laws. A subject's table is a list of steps; an action that changes the
//! lane's leaves (a covariate's step) can join [`ValueAction`] without another format.

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use mantra_data::SubjectEvents;
use mantra_model::lanes::recorded::{ScalarProgram, ScalarScratch};
use mantra_model::lanes::JetAlgebra;
use mantra_model::residual_law::GaussianLaw;
use mantra_model::{
    CompiledComponent, ExecutableModelPlan, FirstOrderFixed, GenericOdeSolverPolicy, TapeIdentity,
};
use mantra_types::Result;

use crate::kernel_program::staging::{stage, StagedProgram};
use crate::kernel_program::step_program::{OneCompartmentStep, StepOrder};
use crate::kernel_program::ValueProgram;
use crate::kernel_steps::one_compartment::{Amounts, OneCompartmentLanes, OneCompartmentRates};
use crate::kernel_steps::{is_observation_class, LaneKernel};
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

/// What a back end runs for every item of a batch, as recorded programs.
#[derive(Debug, Clone)]
pub struct ValueProblem {
    /// Unlike any other problem's of this process: a back end may keep what it made of it.
    pub identity: u64,
    /// What the individual parameters compute: a plan of another tape is not this problem's.
    pub tape: TapeIdentity,
    /// The clearance, the volume and, with a depot, the absorption rate from the lane's fixed
    /// leaves and then `random`'s effects: one program per path met, each the engine's bits where
    /// its guards hold. An item whose values are not all positive and finite has no value here.
    pub individual: Vec<ScalarProgram>,
    /// The fixed leaves of a lane.
    pub fixed: usize,
    /// The random effect each random leaf is.
    pub random: Vec<usize>,
    /// The random effects of an item.
    pub effects: usize,
    pub depot: bool,
    /// The step's rates from the individual parameters.
    pub rates: ScalarProgram,
    /// The step over a positive interval, from the rates, the interval, the central and depot
    /// amounts and the inflow, to the two amounts; its early part reads the rates and the
    /// interval alone.
    pub step: StagedProgram,
    /// The prediction, from the step's inputs.
    pub read_out: ScalarProgram,
    /// Each endpoint's law and its terms.
    pub terms: Vec<(GaussianLaw, LawTerms)>,
}

/// A number no other call of this process gets.
fn identity() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl ValueProblem {
    /// The rates' count.
    pub fn rate_count(&self) -> usize {
        self.rates.outputs.len()
    }

    /// The individual parameters' count.
    pub fn parameter_count(&self) -> usize {
        if self.depot {
            3
        } else {
            2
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
    /// Per item in turn, its random effects.
    pub effects: &'a [f64],
}

/// How an item ended at the back end.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ValueEnd {
    Value(f64),
    /// No recorded path of the individual parameters held: recording one there may answer it.
    NoArm,
    /// The engine evaluates the item.
    Unfinished,
}

/// A back end that evaluates items whole with the engine's bits.
pub trait ValueBatchBackend: Send + Sync {
    fn name(&self) -> String;
    /// One end per item, in order. `Err` where the back end itself failed or has no form of the
    /// problem: every item is then the engine's.
    fn evaluate(
        &self,
        problem: &ValueProblem,
        tables: &Arc<ValueTables>,
        items: &ValueItems<'_>,
    ) -> std::result::Result<Vec<ValueEnd>, String>;
}

pub(crate) fn problem(
    plan: &ExecutableModelPlan,
    solver: GenericOdeSolverPolicy,
) -> std::result::Result<ValueProblem, ValueRefusal> {
    let refused = |why: String| ValueRefusal::Plan(why);
    let CompiledComponent::OneCompartmentLinear(kernel) = &plan.kernel else {
        return Err(refused(format!(
            "`{}` has no batched closed form",
            plan.kernel.kind_name()
        )));
    };
    ValueProgram::new(plan, solver).map_err(|why| refused(why.to_string()))?;
    if !plan.residual_effect_bindings.is_empty() {
        return Err(refused("a residual scale has a random effect".into()));
    }
    if plan.declares_state_values() {
        return Err(refused("the model declares initial amounts".into()));
    }
    let terms = plan
        .endpoints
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
    let Some((tape, fixed, random)) = plan.individual_value_leaves() else {
        return Err(refused(
            "the individual parameters do not lower to a program".into(),
        ));
    };
    let depot = kernel.absorption_rate.is_some();
    let step = OneCompartmentStep::new(StepOrder::First(0), depot).expect("the value carrier");
    let recorded = |found: std::result::Result<(ScalarProgram, Vec<f64>), _>| {
        found.map(|(program, _)| program).map_err(
            |why: mantra_model::lanes::recorded::RecordingRefusal| refused(why.to_string()),
        )
    };
    let parameters = [2.0, 10.0, 1.5];
    let parameters = &parameters[..if depot { 3 } else { 2 }];
    let mut at = step.rates(parameters);
    at.extend([0.75, 12.0, 40.0, 3.0]);
    let whole = recorded(step.record_all_arms(&at))?;
    Ok(ValueProblem {
        identity: identity(),
        tape,
        individual: Vec::new(),
        fixed,
        random,
        effects: plan.eta_ids.len(),
        depot,
        rates: recorded(step.record_rates(parameters))?,
        step: stage(&whole, |input| input < step.interval_inputs()),
        read_out: recorded(step.record_read_out(&at))?,
        terms,
    })
}

/// The steps of `subject` under its bound `plan`.
fn steps(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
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
    let program = ValueProgram::new(plan, solver)
        .and_then(|program| program.subject_of_bound_plan(subject))
        .map_err(|why| ValueRefusal::Subject(why.to_string()))?;
    let mut rows = program.rows().iter();
    let columns = program.columns();
    // The kernel's own dosing keeps the inflow: it is the records' numbers alone.
    type Value = FirstOrderFixed<0>;
    let constant = |value: f64| <Value as JetAlgebra>::constant(value, 0);
    let rates = OneCompartmentRates::new((constant(1.0), constant(1.0), None));
    let mut doses = OneCompartmentLanes {
        rates: &rates,
        amounts: Amounts {
            central: constant(0.0),
            gut: constant(0.0),
            infusion_rate: constant(0.0),
        },
    };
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
            inflow: doses.amounts.infusion_rate.value,
            number: columns.value[record],
            action: ValueAction::Nothing as i32,
            endpoint: 0,
        };
        let kind = columns.kind[record];
        match kind {
            RecordKind::BolusDose => step.action = ValueAction::Central as i32,
            RecordKind::ExtravascularDose => step.action = ValueAction::Depot as i32,
            RecordKind::InfusionStart | RecordKind::InfusionStop => {
                if doses.dose(kind, true, step.number) {
                    return Err(faulted());
                }
            }
            _ if is_observation_class(kind) => {
                let row = rows.next().ok_or_else(faulted)?;
                match (row.record_state, row.observation) {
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
                    (PredictionRecordState::Aggregate, _) => {
                        return Err(refused("an aggregate record"))
                    }
                    (PredictionRecordState::Observed, None) => return Err(faulted()),
                }
            }
            _ => return Err(faulted()),
        }
        if step.interval != 0.0 || step.action != ValueAction::Nothing as i32 {
            out.push(step);
        }
    }
    Ok(out)
}

/// The most paths of the individual parameters a batch records. An item on another is the
/// engine's.
const MAX_ARMS: usize = 16;

/// A plan's batched values at one back end.
pub struct ValueBatch {
    backend: Arc<dyn ValueBatchBackend>,
    solver: GenericOdeSolverPolicy,
    problem: Mutex<Arc<ValueProblem>>,
}

impl ValueBatch {
    pub fn new(
        backend: Arc<dyn ValueBatchBackend>,
        plan: &ExecutableModelPlan,
        solver: GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, ValueRefusal> {
        Ok(Self {
            backend,
            solver,
            problem: Mutex::new(Arc::new(problem(plan, solver)?)),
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
        steps(plan, subject, self.solver)
    }

    /// Whether `plan` is one of this batch's: its lanes are then read by [`Self::lanes`].
    pub(crate) fn is_of(&self, plan: &ExecutableModelPlan) -> bool {
        let problem = self.problem.lock().expect("the batch's problem").clone();
        let depot = matches!(&plan.kernel,
            CompiledComponent::OneCompartmentLinear(kernel) if kernel.absorption_rate.is_some() == problem.depot);
        depot && plan.eta_ids.len() == problem.effects && lane_inputs(&problem, plan).is_some()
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
        let mut ends: Vec<std::result::Result<f64, Cow<'_, str>>> = items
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
        let stride = problem.fixed + 2 * problem.terms.len();
        let leaves = |problem: &ValueProblem, item: usize| -> Vec<f64> {
            let at = place(item) as usize * stride;
            let random = problem.random.iter().map(|&effect| of_item(item)[effect]);
            inputs[at..at + problem.fixed]
                .iter()
                .copied()
                .chain(random)
                .collect()
        };
        if let (Some(&item), true) = (pending.first(), problem.individual.is_empty()) {
            let at = leaves(&problem, item);
            record_path(lanes[items[item] as usize].plan, &mut problem, &at);
        }
        let prepared = lap();
        while !pending.is_empty() {
            let lane: Vec<u32> = pending.iter().map(|&item| place(item)).collect();
            let kept: Vec<f64>;
            let request = ValueItems {
                ranges,
                inputs,
                lane: &lane,
                effects: if pending.len() == items.len() {
                    effects
                } else {
                    kept = pending.iter().flat_map(|&i| of_item(i)).copied().collect();
                    &kept
                },
            };
            let found = self.backend.evaluate(&problem, tables, &request);
            let found = found.and_then(|found| {
                if found.len() == pending.len() {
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
            let known = problem.individual.len();
            let mut again = Vec::new();
            for (&item, end) in pending.iter().zip(found) {
                ends[item] = match end {
                    ValueEnd::Value(value) if value.is_finite() => Ok(value),
                    ValueEnd::Value(_) | ValueEnd::Unfinished => {
                        Err("the term is not a finite number there".into())
                    }
                    ValueEnd::NoArm => {
                        let at = leaves(&problem, item);
                        if problem.individual[known..]
                            .iter()
                            .any(|path| answers(path, &at))
                            || record_path(lanes[items[item] as usize].plan, &mut problem, &at)
                        {
                            again.push(item);
                        }
                        Err("no recorded path of the individual parameters".into())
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
    if plan.individual_value_leaves()?.0 != problem.tape
        || plan.endpoints.len() != problem.terms.len()
    {
        return None;
    }
    let mut out = plan.individual_value_fixed_leaves()?;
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
    let mut outputs = vec![0.0; path.outputs.len()];
    path.evaluate(inputs, &mut outputs, &mut ScalarScratch::default())
}

/// Adds the path the individual parameters take at `inputs`, their fixed leaves and then their
/// random ones; `false` where there is none to add.
fn record_path(
    plan: &ExecutableModelPlan,
    problem: &mut Arc<ValueProblem>,
    inputs: &[f64],
) -> bool {
    let (fixed, random) = inputs.split_at(problem.fixed);
    match plan.record_individual_values(fixed, random) {
        // A recording that does not answer where it was made would be asked for forever.
        Ok((path, _)) if problem.individual.len() < MAX_ARMS && answers(&path, inputs) => {
            let problem = Arc::make_mut(problem);
            problem.individual.push(path);
            problem.identity = identity();
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests;
