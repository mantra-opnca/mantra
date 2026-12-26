//! Gradients of many (subject, latent vector) items by the checkpointed adjoint, their solves and
//! sweeps handed to a back end together (issue #484).
//!
//! An item is one [`ExplicitAdjoint::observation_gradient`]. The back end does what that pass does
//! between its timeline and its leaves' cotangents: the value solves that choose the accepted steps,
//! the steps walked again on the sweep's own right-hand side, the read-outs, and the transpose of
//! all of it. The records' likelihoods come from the caller ([`RecordCotangents`]), so that a back
//! end with a law of its own need not return to the host in the middle. The contract is the pass's
//! bits, or an item the back end does not finish, which the engine evaluates and names.

use super::*;
use std::sync::{Arc, Mutex};

use crate::ode_batch::{
    Installed, LaneEnd, OdeBatchBackend, OdeBatchOrder, OdeBatchProblem, OdeBatchReport,
};
use crate::PredictionRecordState;
use mantra_model::lanes::recorded::ScalarProgram;
use mantra_model::residual_law::GaussianLaw;
use mantra_model::{SweepOp, SweepProgram};

/// What an endpoint's records read.
#[derive(Debug, Clone, PartialEq)]
pub enum SweepReadout {
    Compartment(usize),
    /// A walk with one output, and the compartment of each state leaf it reads.
    Walk {
        program: SweepProgram,
        order: Vec<usize>,
    },
}

/// The equations and read-outs every lane of a batch sweeps. The walks' leaves stand by their
/// places among a lane's: `fixed` fixed effects and covariates, then `random` random effects.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepProblem {
    /// The value solve that chooses the steps. An arm's leaves are the right-hand side's own.
    pub solve: OdeBatchProblem,
    /// Where each of the arms' leaves stands among a lane's, and how many of them, the first, are
    /// fixed effects and covariates.
    pub solve_leaves: Vec<usize>,
    pub solve_fixed: usize,
    pub dynamics: SweepProgram,
    pub order: Vec<usize>,
    pub readouts: Vec<SweepReadout>,
    /// Per endpoint, its records' law where a back end can score with it.
    pub laws: Vec<Option<RecordLaw>>,
    /// The residual parameters.
    pub residual: usize,
    pub fixed: usize,
    pub random: usize,
}

impl SweepProblem {
    /// Where an arm's leaf stands in a lane's.
    pub fn leaf(&self, of_arm: usize) -> usize {
        self.solve_leaves[of_arm]
    }
}

/// One operation of a subject's schedule. The targets of a `Read` and of the `Solve` after it are
/// one run's: the first lie at the solve's start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SweepOperation {
    Solve {
        first: usize,
        count: usize,
        at_start: usize,
    },
    /// Targets where the lane stands; `solved` where a `Solve` of the same run follows.
    Read {
        first: usize,
        count: usize,
        solved: bool,
    },
    Jump {
        compartment: usize,
        amount: f64,
    },
    Rate {
        compartment: usize,
        rate: f64,
        before: f64,
    },
    Leaf {
        leaf: usize,
        value: f64,
    },
    /// The compartment returns to the lane's next amount.
    Reset {
        compartment: usize,
    },
}

/// What every lane of one subject does.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SweepSchedule {
    pub start: f64,
    pub operations: Vec<SweepOperation>,
    pub times: Vec<f64>,
    /// Per target, the endpoint of the record read there.
    pub reads: Vec<Option<usize>>,
}

/// The lanes of a batch.
#[derive(Debug, Clone, Default)]
pub struct SweepLanes {
    pub schedules: Vec<SweepSchedule>,
    pub schedule: Vec<usize>,
    /// Per lane, its leaves at its start.
    pub leaves: Vec<Vec<f64>>,
    /// Per lane, the compartments' amounts at its start, then one for each `Reset`.
    pub amounts: Vec<Vec<f64>>,
}

/// A lane's records: per target, the derivative of its likelihood in its prediction, or `None`
/// where it is not scored.
pub type Given = Vec<Option<f64>>;

/// An endpoint's residual law as a back end runs it.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordLaw {
    /// From the observation, the prediction and two scales: the likelihood, its derivatives in the
    /// prediction and in each scale, and a one where it does not exist.
    pub term: ScalarProgram,
    /// The residual parameter each scale is.
    pub parameters: Vec<usize>,
}

impl RecordLaw {
    /// The term [`crate::record_nll_dual`] gives the sweep, recorded on that pass's own carrier.
    fn new(law: GaussianLaw, parameters: Vec<usize>) -> std::result::Result<Self, String> {
        use mantra_model::lanes::recorded::{record_all_arms, Recorded};
        use mantra_model::lanes::{JetAlgebra, LaneMask, LaneScalar};
        type Carrier = HigherOrderDual<Recorded>;
        let number = Recorded::splat;
        let width = 1 + law.scales();
        let term = record_all_arms(&[1.5, 1.25, 0.5, 0.25], |numbers| {
            let seed = |index: usize| {
                let mut dual = <Carrier as JetAlgebra>::from_value(numbers[1 + index], width);
                dual.d1[index] = number(1.0);
                dual
            };
            let scales: Vec<Carrier> = (1..width).map(seed).collect();
            let (term, undefined) = law.term_by_factors(numbers[0], &seed(0), &scales);
            // The gate of every scoring path tests the variance as the value passes form it.
            let undefined =
                undefined.or(law.variance(&seed(0), &scales).value.at_most(number(0.0)));
            let slope = |at: usize| term.d1.get(at).copied().unwrap_or(number(0.0));
            let flag = Recorded::select(undefined, number(1.0), number(0.0));
            vec![term.value, slope(0), slope(1), slope(2), flag]
        });
        Ok(Self {
            term: term.map_err(|why| why.to_string())?.0,
            parameters,
        })
    }
}

/// What a back end scores a batch's records with where every endpoint read has a law.
#[derive(Debug, Clone, Default)]
pub struct LaneRecords {
    /// Per table, the observation at each target of its schedule; `None` where no record there is
    /// scored.
    pub tables: Vec<Vec<Option<f64>>>,
    /// Per lane, its table.
    pub table: Vec<usize>,
    /// Per lane, two scales for each endpoint in turn.
    pub scales: Vec<Vec<f64>>,
}

/// Where the records' cotangents come from, once the forward half gave a lane's predictions.
pub enum RecordCotangents<'a> {
    /// The host scores: `(lane, predictions by target)` to the lane's cotangents, or `None` where
    /// the lane is not to be swept back.
    Host(&'a (dyn Fn(usize, &[f64]) -> Option<Given> + Sync)),
    /// The back end scores with the problem's laws, and returns each lane's [`RecordSums`].
    Laws(&'a LaneRecords),
}

/// A lane's records summed by a back end that scored them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RecordSums {
    pub observation_nll: f64,
    /// The derivative in each residual parameter.
    pub residual: Vec<f64>,
}

/// What a finished lane returns: the cotangent of each of its leaves, and of each of its amounts.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneSweep {
    pub end: LaneEnd,
    pub leaves: Vec<f64>,
    pub amounts: Vec<f64>,
    pub records: Option<RecordSums>,
}

/// One item between its timeline and its gradient.
pub struct SweepItem<'a> {
    solve: Solve<'a, f64>,
    timeline: Timeline,
    initial: crate::initial_state::InitialState<ForwardValue>,
    compartments: usize,
    pub schedule: SweepSchedule,
    /// Per target, its record.
    records: Vec<Option<usize>>,
    pub leaves: Vec<f64>,
    pub amounts: Vec<f64>,
    fixed_leaves: &'a [SemanticId],
    random_leaves: &'a [SemanticId],
}

/// A lane's score: the item's likelihood, its records' cotangents and its residual parameters'.
pub struct Scored {
    pub observation_nll: f64,
    pub given: Given,
    residual: Vec<f64>,
}

/// The adjoint of a plan as a batch sweeps it.
#[derive(Debug, Clone)]
pub struct BatchedAdjoint {
    tapes: Tapes,
    pub problem: SweepProblem,
    fixed_leaves: Vec<SemanticId>,
    random_leaves: Vec<SemanticId>,
}

/// Where `item` stands among the `known`, which take one they do not have. A subject's items come
/// one after another, so the last is asked first.
fn place<T: PartialEq + Clone>(known: &mut Vec<T>, item: &T) -> usize {
    let found = known.iter().rposition(|other| other == item);
    found.unwrap_or_else(|| {
        known.push(item.clone());
        known.len() - 1
    })
}

/// Where each of `ids` stands `among` the leaves, which take those they do not have yet.
fn places(ids: &[SemanticId], among: &mut Vec<SemanticId>) -> Vec<usize> {
    let place = |id: &SemanticId| {
        let known = among.iter().position(|other| other == id);
        known.unwrap_or_else(|| {
            among.push(id.clone());
            among.len() - 1
        })
    };
    ids.iter().map(place).collect()
}

/// The program of `tape` with its leaves at their places among `fixed` and `random`, which take those they do
/// not have yet.
fn placed(
    tape: &ContractedTape,
    fixed: &mut Vec<SemanticId>,
    random: &mut Vec<SemanticId>,
) -> std::result::Result<SweepProgram, String> {
    let of_fixed = places(tape.fixed_leaves(), fixed);
    let of_random = places(tape.random_leaves(), random);
    let mut program = tape.program()?;
    let mut seen = std::collections::BTreeSet::new();
    for op in &mut program.operations {
        let (kind, at, of) = match op {
            SweepOp::Fixed(at) => (0, at, &of_fixed),
            SweepOp::Random(at) => (1, at, &of_random),
            _ => continue,
        };
        // The engine sums a walk's own cotangents of a leaf before it adds them to the leaf's.
        if !seen.insert((kind, *at)) {
            return Err("the walk reads a leaf twice".into());
        }
        *at = of[*at as usize] as u32;
    }
    Ok(program)
}

impl BatchedAdjoint {
    /// `model`'s adjoint under `solver`, or why it has no batched form.
    pub fn new(
        model: &ExecutableModelPlan,
        solver: GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, String> {
        if let Some(reason) = ExplicitAdjoint::refusal(model, solver) {
            return Err(reason);
        }
        // The steps are chosen by the first-order method's values.
        let values = GenericOdeSolverPolicy {
            value_only: Sweep::Gradient.method(solver),
            ..solver
        };
        let solve = crate::ode_batch::problem(model, &values, OdeBatchOrder::Value)
            .map_err(|why| why.to_string())?;
        let tableau = &solve.pair;
        let last = tableau.stages - 1;
        if tableau.first_same_as_last && tableau.a[last][..last] != tableau.b[..last] {
            return Err("the pair's last stage is not at its new state".into());
        }
        let tapes = Tapes::of(model)?;
        let failed = |error: MantraError| error.to_string();
        let compartments = &ode::generic_ode_kernel(model).map_err(failed)?.compartments;
        let (mut fixed_leaves, mut random_leaves) = (Vec::new(), Vec::new());
        let (of_fixed, of_random, _) = model
            .ode_tape_leaf_ids()
            .ok_or("the right-hand side has no tape")?;
        let mut solve_leaves = places(of_fixed, &mut fixed_leaves);
        let solve_random = places(of_random, &mut random_leaves);
        let solve_fixed = solve_leaves.len();
        let dynamics = placed(&tapes.dynamics, &mut fixed_leaves, &mut random_leaves)?;
        let order = state_order(&tapes.dynamics, compartments).map_err(failed)?;
        let mut readouts = Vec::new();
        for (endpoint, tape) in tapes.readouts.iter().enumerate() {
            readouts.push(match tape {
                None => SweepReadout::Compartment(
                    observed_compartment(model, endpoint).map_err(failed)?,
                ),
                Some(tape) => SweepReadout::Walk {
                    program: placed(tape, &mut fixed_leaves, &mut random_leaves)?,
                    order: state_order(tape, compartments).map_err(failed)?,
                },
            });
        }
        let laws = model.endpoints.iter().map(|endpoint| {
            let (law, _) = GaussianLaw::of(&endpoint.residual)?;
            let parameters: Vec<usize> = endpoint.residual_range.clone().collect();
            // A law that cannot be recorded leaves its records to the host.
            (parameters.len() == law.scales())
                .then(|| RecordLaw::new(law, parameters).ok())
                .flatten()
        });
        let laws = laws.collect();
        solve_leaves.extend(solve_random.iter().map(|at| fixed_leaves.len() + at));
        Ok(Self {
            problem: SweepProblem {
                solve,
                solve_leaves,
                solve_fixed,
                dynamics,
                order,
                readouts,
                laws,
                residual: model.residual_parameter_values().len(),
                fixed: fixed_leaves.len(),
                random: random_leaves.len(),
            },
            tapes,
            fixed_leaves,
            random_leaves,
        })
    }

    /// One item up to its first solve. `model` has the subject's covariates bound.
    pub fn item<'a>(
        &'a self,
        model: &'a ExecutableModelPlan,
        subject: &'a SubjectEvents,
        eta: &[f64],
        solver: GenericOdeSolverPolicy,
    ) -> Result<SweepItem<'a>> {
        let solve = Solve::new(
            &self.tapes,
            model,
            subject,
            eta.to_vec(),
            &[],
            solver,
            Sweep::Gradient,
        )?;
        let ode = ode::generic_ode_kernel(model)?;
        let timeline = solve.timeline(ode)?;
        let initial = crate::initial_state::first_order(model, subject, &solve.eta_values)?;
        let mut item = SweepItem {
            solve,
            timeline,
            initial,
            compartments: ode.compartments.len(),
            schedule: SweepSchedule {
                start: subject.state_start(),
                ..SweepSchedule::default()
            },
            records: Vec::new(),
            leaves: Vec::new(),
            amounts: Vec::new(),
            fixed_leaves: &self.fixed_leaves,
            random_leaves: &self.random_leaves,
        };
        item.lay_out()?;
        Ok(item)
    }
}

fn amount_of(amounts: &[Option<ForwardValue>], index: usize) -> f64 {
    let declared = amounts.get(index).and_then(Option::as_ref);
    declared.map_or(0.0, |amount| amount.value)
}

impl SweepItem<'_> {
    /// The timeline's spans as operations, the changes of leaves and inflows between its runs
    /// written as such.
    fn lay_out(&mut self) -> Result<()> {
        let compartments = self.compartments;
        let of = |version: usize| -> Result<Vec<f64>> {
            let values = &self.timeline.leaves[version];
            let fixed = self.fixed_leaves.iter().map(|id| {
                values.get(id).map(|value| value.value).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "the leaf `{}` has no value in this solve",
                        id.0
                    ))
                })
            });
            fixed.collect()
        };
        let first = self.timeline.spans.iter().find_map(|span| match span {
            Span::Run { leaves, .. } => Some(*leaves),
            _ => None,
        });
        let mut leaves = of(first.unwrap_or(0))?;
        self.leaves = leaves.clone();
        for id in self.random_leaves {
            let at = self.solve.model.eta_ids.iter().position(|eta| eta == id);
            let at = at.ok_or_else(|| {
                MantraError::Validation(format!("the leaf `{}` has no value in this solve", id.0))
            })?;
            self.leaves.push(self.solve.eta_values[at]);
        }
        self.amounts = (0..compartments)
            .map(|index| amount_of(self.initial.at_start(), index))
            .collect();
        let mut inflows = vec![0.0_f64; compartments];
        let mut version = first;
        let schedule = &mut self.schedule;
        for span in &self.timeline.spans {
            match span {
                Span::Bolus { index, amount } => schedule.operations.push(SweepOperation::Jump {
                    compartment: *index,
                    amount: *amount,
                }),
                Span::Reset {
                    indices,
                    time,
                    assignment,
                } => {
                    let restored = self.initial.at_reset(*time, assignment.as_deref());
                    // The sweep closes them in this order, and it goes backwards.
                    for &index in indices.iter().rev() {
                        self.amounts.push(amount_of(restored, index));
                        schedule
                            .operations
                            .push(SweepOperation::Reset { compartment: index });
                    }
                }
                Span::Run {
                    base,
                    targets,
                    reads,
                    leaves: next,
                    rates,
                } => {
                    if version != Some(*next) {
                        let now = of(*next)?;
                        for (leaf, (held, now)) in leaves.iter_mut().zip(now).enumerate() {
                            if held.to_bits() != now.to_bits() {
                                *held = now;
                                let value = now;
                                schedule
                                    .operations
                                    .push(SweepOperation::Leaf { leaf, value });
                            }
                        }
                        version = Some(*next);
                    }
                    for (compartment, (before, &rate)) in inflows.iter_mut().zip(rates).enumerate()
                    {
                        if before.to_bits() != rate.to_bits() {
                            schedule.operations.push(SweepOperation::Rate {
                                compartment,
                                rate,
                                before: std::mem::replace(before, rate),
                            });
                        }
                    }
                    let at_start = targets.iter().take_while(|&&t| t == *base).count();
                    let from = schedule.times.len();
                    let solved = at_start < targets.len();
                    // A run that solves nothing and reads nothing leaves the state as it is.
                    if !solved && reads.iter().all(Option::is_none) {
                        continue;
                    }
                    schedule.times.extend(targets);
                    for read in reads {
                        self.records.push(*read);
                        let endpoint = read.map(|read| self.timeline.records[read].endpoint);
                        schedule.reads.push(endpoint);
                    }
                    if at_start > 0 {
                        schedule.operations.push(SweepOperation::Read {
                            first: from,
                            count: at_start,
                            solved,
                        });
                    }
                    if solved {
                        schedule.operations.push(SweepOperation::Solve {
                            first: from + at_start,
                            count: targets.len() - at_start,
                            at_start,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// The observation at each target, and two scales for each endpoint, where the laws of
    /// `problem` score every record as [`Self::score`] would.
    fn law_records(&self, problem: &SweepProblem) -> Option<(Vec<Option<f64>>, Vec<f64>)> {
        let number = |record: &Option<usize>| {
            let Some(record) = record else {
                return Some(None);
            };
            let record = &self.timeline.records[*record];
            match record.record_state {
                PredictionRecordState::Missing | PredictionRecordState::Excluded => Some(None),
                PredictionRecordState::Observed => {
                    problem.laws[record.endpoint].as_ref()?;
                    Some(Some(record.observation?))
                }
                PredictionRecordState::Censored | PredictionRecordState::Aggregate => None,
            }
        };
        let numbers = self.records.iter().map(number).collect::<Option<_>>()?;
        let sigma = self.solve.model.residual_parameter_values();
        let mut scales = vec![0.0; 2 * problem.laws.len()];
        for (law, scales) in problem.laws.iter().zip(scales.as_chunks_mut::<2>().0) {
            for (parameter, scale) in law.iter().flat_map(|law| &law.parameters).zip(scales) {
                *scale = sigma.get(*parameter)?.1;
            }
        }
        Some((numbers, scales))
    }

    /// The item's records at the back end's predictions, by target.
    pub fn score(&mut self, predictions: &[f64]) -> Result<Scored> {
        let sigma: Vec<f64> = self
            .solve
            .model
            .residual_parameter_values()
            .into_iter()
            .map(|(_, value)| value)
            .collect();
        let mut observation_nll = 0.0;
        let mut scored: Vec<Option<ScoredRecord<0, 1, f64>>> = Vec::new();
        for (record, &prediction) in self.records.iter().zip(predictions) {
            let of = match record {
                None => None,
                Some(record) => {
                    let record = &mut self.timeline.records[*record];
                    let prediction = EtaJet::constant(prediction);
                    self.solve
                        .score(record, prediction, Vec::new(), 0, &sigma)?
                }
            };
            if let Some((nll, _)) = &of {
                observation_nll += nll;
            }
            scored.push(of.map(|(_, record)| record));
        }
        if !observation_nll.is_finite() {
            return Err(self
                .solve
                .failure("met a non-finite conditional objective or Hessian"));
        }
        // The sweep takes the runs from the last, each run's records from its first.
        let mut residual = vec![0.0; sigma.len()];
        let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
        for operation in &self.schedule.operations {
            match *operation {
                SweepOperation::Read {
                    first,
                    count,
                    solved: false,
                } => runs.push(first..first + count),
                SweepOperation::Solve {
                    first,
                    count,
                    at_start,
                } => runs.push(first - at_start..first + count),
                _ => {}
            }
        }
        for run in runs.into_iter().rev() {
            for record in scored[run].iter().flatten() {
                for (parameter, f) in &record.residual {
                    residual[*parameter] += f[0];
                }
            }
        }
        Ok(Scored {
            observation_nll,
            given: scored
                .iter()
                .map(|record| record.as_ref().map(|record| record.f1))
                .collect(),
            residual,
        })
    }

    /// The value and the gradient over `[fixed; residual; eta]`, from what the back end returned.
    pub fn finish(&self, scored: &Scored, swept: &LaneSweep) -> Result<(f64, Vec<f64>)> {
        let model = self.solve.model;
        let jets = |values: &[f64]| -> Vec<ContractedJet<1>> {
            values.iter().map(|value| ContractedJet([*value])).collect()
        };
        let (fixed, random) = swept.leaves.split_at(self.fixed_leaves.len());
        let by_id = |ids: &[SemanticId], values: &[f64]| {
            ids.iter()
                .cloned()
                .zip(jets(values))
                .collect::<BTreeMap<_, _>>()
        };
        let leaf = LeafCotangents::<1, f64> {
            fixed: by_id(self.fixed_leaves, fixed),
            random: by_id(self.random_leaves, random),
        };
        let slopes = chart_slopes(model)?;
        let mut gradient = self
            .solve
            .gather(
                scored.observation_nll,
                &leaf,
                &jets(&scored.residual),
                &slopes,
                ContractedWork::default(),
            )?
            .stop;
        // What the declared amounts add, from the last one restored to those at the start.
        let fixed_count = model.fixed_parameter_ids.len();
        let mut added = vec![0.0; fixed_count + model.eta_ids.len()];
        let mut close = |bar: f64, amounts: &[Option<ForwardValue>], index: usize| {
            if let Some(amount) = amounts.get(index).and_then(Option::as_ref) {
                for (sum, slope) in added.iter_mut().zip(&amount.derivatives) {
                    *sum += bar * *slope;
                }
            }
        };
        let mut place = swept.amounts.len();
        for span in self.timeline.spans.iter().rev() {
            if let Span::Reset {
                indices,
                time,
                assignment,
            } = span
            {
                let restored = self.initial.at_reset(*time, assignment.as_deref());
                for &index in indices {
                    place -= 1;
                    close(swept.amounts[place], restored, index);
                }
            }
        }
        for index in 0..self.compartments {
            close(swept.amounts[index], self.initial.at_start(), index);
        }
        let eta_at = gradient.len() - model.eta_ids.len();
        for (index, own) in added.into_iter().enumerate() {
            let at = match index.checked_sub(fixed_count) {
                None => index,
                Some(eta) => eta_at + eta,
            };
            gradient[at] += own;
        }
        if gradient.iter().any(|entry| !entry.is_finite()) {
            return Err(self.solve.failure("gave a non-finite derivative"));
        }
        Ok((scored.observation_nll, gradient))
    }
}

/// A plan's batched gradients at one back end. The arms recorded for one batch serve the next.
pub struct GradientBatch {
    backend: Arc<dyn OdeBatchBackend>,
    adjoint: BatchedAdjoint,
    engine: ExplicitAdjoint,
    solver: GenericOdeSolverPolicy,
    /// The adjoint's problem with the arms met so far.
    problem: Mutex<Arc<SweepProblem>>,
}

/// An item's value and gradient, as [`ExplicitAdjoint::observation_gradient`] gives them.
pub type Gradient = Result<(f64, Vec<f64>)>;

impl GradientBatch {
    pub fn new(
        backend: Arc<dyn OdeBatchBackend>,
        plan: &ExecutableModelPlan,
        solver: GenericOdeSolverPolicy,
    ) -> std::result::Result<Self, String> {
        let adjoint = BatchedAdjoint::new(plan, solver)?;
        Ok(Self {
            backend,
            problem: Mutex::new(Arc::new(adjoint.problem.clone())),
            adjoint,
            engine: ExplicitAdjoint::new(plan, solver).map_err(|error| error.to_string())?,
            solver,
        })
    }

    /// The gradient of every `(plan, subject, latent vector)` in order, each plan the batch's own
    /// at the subject's covariates. An item the back end does not finish is the engine's, counted
    /// with its reason.
    pub fn evaluate(
        &self,
        items: &[(&ExecutableModelPlan, &SubjectEvents, &[f64])],
    ) -> (Vec<Gradient>, OdeBatchReport) {
        let mut clock = std::time::Instant::now();
        let mut lap = || std::mem::replace(&mut clock, std::time::Instant::now()).elapsed();
        let mut problem = self.problem.lock().expect("the batch's problem").clone();
        let laid_out = mantra_exec::map(mantra_exec::Axis::Point, items, |(plan, subject, eta)| {
            let item = self.adjoint.item(plan, subject, eta, self.solver);
            item.map(|item| Mutex::new((item, None::<Scored>)))
                .map_err(|error| error.to_string())
        });
        let prepared = lap();
        let mut outcomes: Vec<std::result::Result<LaneSweep, String>> = laid_out
            .iter()
            .map(|item| match item {
                Ok(_) => Err("the back end was not asked".into()),
                Err(why) => Err(why.clone()),
            })
            .collect();
        let mut pending: Vec<usize> = (0..items.len())
            .filter(|&at| laid_out[at].is_ok())
            .collect();
        let lane = |at: usize| {
            let item = laid_out[at].as_ref().expect("a laid out item");
            item.lock().expect("one lane an item")
        };
        if let (Some(&first), true) = (pending.first(), problem.solve.arms.is_empty()) {
            let (leaves, start) = {
                let held = lane(first);
                let compartments = problem.solve.compartments;
                (
                    held.0.leaves.clone(),
                    held.0.amounts[..compartments].to_vec(),
                )
            };
            record_arm(items[first].0, &mut problem, &leaves, &start);
        }
        while !pending.is_empty() {
            // The lanes whose records the back end can score, then those the host has to.
            let mut records = LaneRecords::default();
            let (mut scored_there, mut scored_here) = (Vec::new(), Vec::new());
            for &at in &pending {
                match lane(at).0.law_records(&problem) {
                    None => scored_here.push(at),
                    Some((numbers, scales)) => {
                        records.table.push(place(&mut records.tables, &numbers));
                        records.scales.push(scales);
                        scored_there.push(at);
                    }
                }
            }
            let known = problem.solve.arms.len();
            let mut again = Vec::new();
            for (group, laws) in [(scored_there, true), (scored_here, false)] {
                if group.is_empty() {
                    continue;
                }
                let mut request = SweepLanes::default();
                for &at in &group {
                    let held = lane(at);
                    request
                        .schedule
                        .push(place(&mut request.schedules, &held.0.schedule));
                    request.leaves.push(held.0.leaves.clone());
                    request.amounts.push(held.0.amounts.clone());
                }
                let score = |of: usize, predictions: &[f64]| -> Option<Given> {
                    let mut held = lane(group[of]);
                    let scored = held.0.score(predictions).ok()?;
                    let given = scored.given.clone();
                    held.1 = Some(scored);
                    Some(given)
                };
                let cotangents = match laws {
                    true => RecordCotangents::Laws(&records),
                    false => RecordCotangents::Host(&score),
                };
                let swept = self
                    .backend
                    .sweep(&problem, &request, &cotangents)
                    .and_then(|swept| match swept.len() == group.len() {
                        true => Ok(swept),
                        false => Err(format!("{} did not answer every lane", self.backend.name())),
                    });
                let swept = match swept {
                    Ok(swept) => swept,
                    Err(why) => {
                        for &at in &group {
                            outcomes[at] = Err(why.clone());
                        }
                        continue;
                    }
                };
                for ((&at, swept), schedule) in group.iter().zip(swept).zip(&request.schedule) {
                    match &swept.end {
                        LaneEnd::Done => {
                            if let Some(sums) = &swept.records {
                                lane(at).1 = Some(Scored {
                                    observation_nll: sums.observation_nll,
                                    given: Vec::new(),
                                    residual: sums.residual.clone(),
                                });
                            }
                            outcomes[at] = Ok(swept);
                        }
                        LaneEnd::Unfinished(why) => outcomes[at] = Err((*why).into()),
                        LaneEnd::NoArm { state, operation } => {
                            let mut leaves = lane(at).0.leaves.clone();
                            for operation in &request.schedules[*schedule].operations[..*operation]
                            {
                                if let SweepOperation::Leaf { leaf, value } = *operation {
                                    leaves[leaf] = value;
                                }
                            }
                            let inputs = arm_inputs(&problem, &leaves, state);
                            let met = problem.solve.arms[known..]
                                .iter()
                                .any(|arm| crate::ode_batch::answers(arm, &inputs));
                            if met || record_arm(items[at].0, &mut problem, &leaves, state) {
                                again.push(at);
                            } else {
                                outcomes[at] =
                                    Err("no recorded path of the right-hand side".into());
                            }
                        }
                    }
                }
            }
            pending = again;
        }
        *self.problem.lock().expect("the batch's problem") = problem;
        let solved = lap();
        let indices: Vec<usize> = (0..items.len()).collect();
        let finished = mantra_exec::map(mantra_exec::Axis::Point, &indices, |&at| {
            let why = match &outcomes[at] {
                Ok(swept) => {
                    let held = lane(at);
                    let scored = held.1.as_ref().expect("a finished lane was scored");
                    return (held.0.finish(scored, swept), None);
                }
                Err(why) => why.clone(),
            };
            let (plan, subject, eta) = items[at];
            let engine = self
                .engine
                .observation_gradient(plan, subject, eta, self.solver);
            (engine, Some(why))
        });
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
        report.seconds = [prepared, solved, lap()].map(|time| time.as_secs_f64());
        (results, report)
    }
}

/// The items one turn of [`gradients`] lays out and holds.
const ITEMS_AT_ONCE: usize = 1 << 13;

fn installed_batch(
    installed: &Installed,
    plan: &ExecutableModelPlan,
    solver: GenericOdeSolverPolicy,
) -> Result<GradientBatch> {
    GradientBatch::new(installed.backend(), plan, solver).map_err(|why| {
        MantraError::Unsupported(format!(
            "{} does not run this model's checkpointed adjoint: {why}",
            installed.name()
        ))
    })
}

/// [`ExplicitAdjoint::observation_gradient`] of every item (see [`GradientBatch::evaluate`]) at the
/// back end installed for the running work, or `None` where none is. `plan` is the items' own
/// before their covariates are bound; one the back end has no form of is refused by name.
pub fn gradients(
    plan: &ExecutableModelPlan,
    solver: GenericOdeSolverPolicy,
    items: &[(&ExecutableModelPlan, &SubjectEvents, &[f64])],
) -> Option<Result<Vec<Gradient>>> {
    let installed = mantra_exec::context::<Installed>()?;
    let batch = match installed_batch(&installed, plan, solver) {
        Ok(batch) => batch,
        Err(refusal) => return Some(Err(refusal)),
    };
    // The plan is another at every point of a fit, and its equations are the same.
    let bare = &batch.adjoint.problem;
    let known = |sweeps: &[(SweepProblem, Arc<SweepProblem>)]| {
        sweeps.iter().position(|(problem, _)| problem == bare)
    };
    {
        let sweeps = installed.sweeps.lock().expect("the sweeps");
        if let Some(at) = known(&sweeps) {
            *batch.problem.lock().expect("the batch's problem") = Arc::clone(&sweeps[at].1);
        }
    }
    let mut results = Vec::with_capacity(items.len());
    for turn in items.chunks(ITEMS_AT_ONCE) {
        let (found, report) = batch.evaluate(turn);
        installed.count(&report);
        results.extend(found);
    }
    let met = batch.problem.lock().expect("the batch's problem").clone();
    let mut sweeps = installed.sweeps.lock().expect("the sweeps");
    match known(&sweeps) {
        Some(at) => sweeps[at].1 = met,
        None => sweeps.push((bare.clone(), met)),
    }
    Some(Ok(results))
}

/// Refuses by name, before any work, a plan or solver the installed back end has no backward pass
/// for. Nothing is refused where none is installed.
pub fn check(plan: &ExecutableModelPlan, solver: GenericOdeSolverPolicy) -> Result<()> {
    match mantra_exec::context::<Installed>() {
        Some(installed) => installed_batch(&installed, plan, solver).map(|_| ()),
        None => Ok(()),
    }
}

/// An arm's inputs from a lane's leaves and state.
fn arm_inputs(problem: &SweepProblem, leaves: &[f64], state: &[f64]) -> Vec<f64> {
    let own = (0..problem.solve.leaves).map(|leaf| leaves[problem.leaf(leaf)]);
    let states = problem.solve.state_compartments.iter().map(|&at| state[at]);
    own.chain(states).collect()
}

fn record_arm(
    plan: &ExecutableModelPlan,
    problem: &mut Arc<SweepProblem>,
    leaves: &[f64],
    state: &[f64],
) -> bool {
    let inputs = arm_inputs(problem, leaves, state);
    let (fixed, rest) = inputs.split_at(problem.solve_fixed);
    let (random, state) = rest.split_at(problem.solve.leaves - problem.solve_fixed);
    match plan.ode_tape_record(0, fixed, random, state) {
        Ok((arm, _))
            if problem.solve.arms.len() < crate::ode_batch::MAX_ARMS
                && crate::ode_batch::answers(&arm, &inputs) =>
        {
            Arc::make_mut(problem).solve.arms.push(arm);
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::lanes::recorded::ScalarScratch;

    /// A back end's term against the pass's own ([`crate::record_nll_dual`]) to the bit: value and
    /// slopes where the pass scores the record, and marked undefined where it refuses.
    #[test]
    fn a_law_gives_the_sweep_s_term_and_slopes_to_the_bit() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // A mantissa of random bits at a scale between 2^-20 and 2^20, now and then an odd one.
        let odd = [0.0, -1.0, 1e-170, 1e160, 5e-324, f64::INFINITY, f64::NAN];
        let mut number = |odds: u64| {
            if next() % odds == 0 {
                return odd[(next() % odd.len() as u64) as usize];
            }
            let mantissa = 1.0 + (next() >> 12) as f64 / (1u64 << 52) as f64;
            mantissa * 2f64.powi((next() % 41) as i32 - 20)
        };
        let (mut scored, mut refused) = (0, 0);
        for at in 0..40_000 {
            let [observation, prediction] = [number(12), number(12)];
            let scales = [number(12).abs(), number(12).abs()];
            let residual = match at % 4 {
                0 => ResidualError::Additive {
                    sigma_add: scales[0],
                },
                1 => ResidualError::Proportional {
                    sigma_prop: scales[0],
                },
                2 => ResidualError::Combined {
                    sigma_add: scales[0],
                    sigma_prop: scales[1],
                },
                _ => ResidualError::LogNormal {
                    sigma_log: scales[0],
                },
            };
            let (law, _) = GaussianLaw::of(&residual).unwrap();
            let width = 1 + law.scales();
            let seed = |value: f64, index: usize| {
                HigherOrderDual::seeded_coordinate_through_order(
                    value,
                    width,
                    3,
                    0,
                    GradingPolicy::Dense,
                    index,
                    [1.0, 0.0, 0.0, 0.0],
                    None,
                )
            };
            let sigma: Vec<_> = (1..width).map(|at| seed(scales[at - 1], at)).collect();
            let record = Prediction {
                prediction,
                observation: Some(observation),
                ..record()
            };
            let expected = crate::record_nll_dual(&record, &residual, &seed(prediction, 0), &sigma);
            let of = RecordLaw::new(law, (0..law.scales()).collect()).unwrap();
            let mut found = [0.0; 5];
            let inputs = [observation, prediction, scales[0], scales[1]];
            let ran = of
                .term
                .evaluate(&inputs, &mut found, &mut ScalarScratch::default());
            let undefined = !ran || found[4] != 0.0;
            let Ok(expected) = expected else {
                assert!(undefined || !found[0].is_finite(), "{law:?} {inputs:?}");
                refused += 1;
                continue;
            };
            let expected = expected.expect("an observed record");
            // A back end may leave a record to the engine, which it may not do to an ordinary one.
            if !expected.value.is_finite() || undefined {
                assert!(
                    inputs.iter().any(|x| !(1e-100..1e100).contains(x)),
                    "{law:?} {inputs:?}"
                );
                continue;
            }
            let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
            assert!(same(expected.value, found[0]), "{law:?} {inputs:?}");
            for slope in 0..width {
                assert!(
                    same(expected.d1[slope], found[1 + slope]),
                    "{law:?} {inputs:?} {slope}"
                );
            }
            scored += 1;
        }
        assert!(scored > 20_000 && refused > 1_000, "{scored} {refused}");
    }

    fn record() -> Prediction {
        Prediction {
            subject: mantra_types::SubjectId("one".into()),
            time: 1.0,
            source_row: 0,
            endpoint: 0,
            prediction: 0.0,
            record_state: PredictionRecordState::Observed,
            observation: None,
            lloq: None,
            uloq: None,
            exclusion_reason: None,
            lag: None,
            summary: None,
            clocks: None,
            record_values: None,
            state: None,
        }
    }
}
