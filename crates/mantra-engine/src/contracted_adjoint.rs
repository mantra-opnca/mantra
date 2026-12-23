//! One subject's contracted adjoint pass (issue #455): the derivatives of the observation term
//! `g` that the implicit-adjoint `LaplaceContinuous` gradient reads, by one forward solve that
//! carries the first and second derivatives in the random effects alone and one backward sweep.
//!
//! The forward solve gives `g`'s Hessian `G` over the random effects at the conditional mode. The
//! caller turns it into the directions `D = B V`, with `eta = B w` and `V V'` the inverse of the
//! latent Hessian `B' G B + I`. The backward sweep is then the transpose of
//! `g + 1/2 sum_j d^2 g[D_j, D_j]` with `D` held, over every coordinate at once: the cost does not
//! grow with a coordinate's own sensitivities, only with the operations of the right-hand side.
//! Its three cotangents are the direct term, the direct and log-determinant terms together, and
//! the mixed derivatives along `D` that the mode's correction contracts
//! ([`mantra_model::ContractedTape`]).
//!
//! The sweep is the exact transpose of the steps the declared jet stepper accepted. Those
//! decisions read the state's values alone, so the value-only solve finds the same steps at every
//! derivative order; the pass repeats them on the jets and differentiates that repetition.
//!
//! What the pass does not cover is refused by name ([`refusal`]), never passed to another route.

use std::collections::BTreeMap;

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{
    CompiledOdeComponent, ContractedJet, ContractedTape, DualNumber, EtaJet, ExecutableModelPlan,
    ForwardValue, GenericOdeBackendChoice, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GradingPolicy, HigherOrderDual, LikelihoodFamily, ResidualError, SmoothJet,
    CONTRACTED_DIRECTIONS, CONTRACTED_SECOND,
};
use mantra_types::{MantraError, Result, SemanticId};

use crate::explicit_flat::ExplicitTableau;
use crate::ode::{self, OdeDoseEffect};
use crate::tsit45_jet::ExplicitPair;
use crate::{ConditionalJoint, Prediction};

/// The most random effects the pass is compiled for.
pub const MAX_RANDOM_EFFECTS: usize = 6;

/// Why the pass does not cover `model` under `solver`, or `None` where it does. A subject's own
/// records can still be refused, by name, when it is solved.
pub fn refusal(model: &ExecutableModelPlan, solver: GenericOdeSolverPolicy) -> Option<String> {
    let q = model.eta_ids.len();
    if q == 0 {
        return Some("the plan has no random effect".into());
    }
    if q > MAX_RANDOM_EFFECTS {
        return Some(format!(
            "the plan has {q} random effects and the pass is compiled for at most \
             {MAX_RANDOM_EFFECTS}"
        ));
    }
    sweep_refusal(model, solver, Sweep::Contracted)
}

/// Which derivatives the backward sweep carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sweep {
    /// The gradient and its contracted higher terms, on the steps of the higher-order method.
    Contracted,
    /// The gradient alone, on the steps of the first-order method: [`ExplicitAdjoint`].
    Gradient,
}

impl Sweep {
    fn method(self, solver: GenericOdeSolverPolicy) -> GenericOdeSolverMethod {
        match self {
            Self::Contracted => solver.higher_order,
            Self::Gradient => solver.first_order,
        }
    }

    fn refused(self, reason: &str) -> MantraError {
        match self {
            Self::Contracted => refused(reason),
            Self::Gradient => MantraError::Unsupported(format!(
                "the checkpointed adjoint (`--ode-gradient checkpointed_adjoint`) does not cover \
                 this plan on an explicit first-order stepper: {reason}; it does on `bdf`, or \
                 the forward sensitivities (`--ode-gradient forward`) do"
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Contracted => "contracted adjoint",
            Self::Gradient => "checkpointed adjoint",
        }
    }
}

fn sweep_refusal(
    model: &ExecutableModelPlan,
    solver: GenericOdeSolverPolicy,
    sweep: Sweep,
) -> Option<String> {
    let Ok(ode) = ode::generic_ode_kernel(model) else {
        return Some("the structural component is not a generic_ode".into());
    };
    if solver.backend == GenericOdeBackendChoice::AffineSplit {
        return Some("the affine_split backend solves part of the state in closed form".into());
    }
    if !model.is_numerically_integrated(solver.backend) {
        return Some("the generic_ode is executed by the matrix exponential".into());
    }
    let method = sweep.method(solver);
    if ExplicitPair::of(method).is_none() {
        let (order, flag) = match sweep {
            Sweep::Contracted => ("higher", "higher"),
            Sweep::Gradient => ("first", "first"),
        };
        return Some(format!(
            "the {order}-order method is {method:?}; the pass transposes the steps of \
             `tsit45_jet` or `vern7_jet` (`--generic-ode-solver-{flag}-order`)"
        ));
    }
    let reason = if model.occasion_block.is_some()
        || model.period_block.is_some()
        || !model.group_chain.is_empty()
        || !model.iov_lumped.is_empty()
    {
        "the plan has occasion, period or group effects"
    } else if model.population_mixture.is_some() {
        "the plan is a population mixture"
    } else if model.frem().is_some() || !model.frem_trajectories().is_empty() {
        "the plan carries a FREM block"
    } else if !model.residual_effect_bindings.is_empty() {
        "a random effect scales a residual parameter"
    } else if !model.residual_relation_auxiliaries().is_empty()
        || !model.parameter_relations.is_empty()
    {
        "the plan declares parameter relations"
    } else if !ConditionalJoint::runs_on_the_model(model) || !model.omega_leaf_values.is_empty() {
        "the structural model reads a covariance cell or a residual parameter"
    } else if !model.model_events.is_empty() {
        "the plan has model-triggered events"
    } else if !model.clocks.is_empty() || model.reads_time {
        "the dynamics or an output read the time or a clock"
    } else if model.resolves_doses_at_execution() || model.model.has_dose_inputs() {
        "a dose's amount, rate, duration or lag is the model's own"
    } else if matches!(
        ode.dosing,
        mantra_model::CompiledGenericOdeDosing::Transit { .. }
    ) {
        "the component has a transit input"
    } else if !model.processed.is_empty() {
        "the plan has processed values"
    } else if crate::covariates::has_smooth_series_covariate(model) {
        "a covariate is interpolated smoothly in time"
    } else if sweep == Sweep::Contracted && model.declares_state_values() {
        "the plan declares initial states or state assignments"
    } else if model.algebraic().is_some() {
        "the component has algebraic variables"
    } else if model.has_delays() {
        "the component has delayed states"
    } else if model.process_noise().is_some() {
        "the plan has process noise"
    } else if !model.spatial_fields.is_empty() {
        "the plan has spatial fields"
    } else {
        for endpoint in &model.endpoints {
            if !endpoint.state_reads.is_empty() || endpoint.time_to_event.is_some() {
                return Some(format!(
                    "the likelihood of endpoint `{}` reads the state",
                    endpoint.id.0
                ));
            }
            if let ResidualError::Custom(custom) = &endpoint.residual {
                match custom.family {
                    LikelihoodFamily::Poisson
                    | LikelihoodFamily::NegativeBinomial
                    | LikelihoodFamily::BernoulliLogit
                    | LikelihoodFamily::ExponentialTte
                    | LikelihoodFamily::Distribution(_)
                    | LikelihoodFamily::MixedLikelihood
                    | LikelihoodFamily::UserDefined => {}
                    LikelihoodFamily::ObservedLagLikelihood
                    | LikelihoodFamily::HiddenMarkovLikelihood
                    | LikelihoodFamily::HiddenMarkovMember
                    | LikelihoodFamily::TimeToEvent
                    | LikelihoodFamily::KalmanInnovation => {
                        return Some(format!(
                            "endpoint `{}` is a {}, which is not scored record by record from \
                             the prediction",
                            endpoint.id.0,
                            custom.family.name()
                        ));
                    }
                }
            }
        }
        return Tapes::of(model).err();
    };
    Some(reason.into())
}

/// The refusal of a plan as an error, naming the pass and the reason.
pub fn refused(reason: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "the contracted adjoint (`--ode-gradient contracted_adjoint`, issue #455) does not cover \
         this plan: {reason}; the forward sensitivities (`--ode-gradient forward`) do"
    ))
}

#[derive(Debug, Clone)]
struct Tapes {
    dynamics: ContractedTape,
    /// By endpoint; `None` observes a compartment.
    readouts: Vec<Option<ContractedTape>>,
}

impl Tapes {
    fn of(model: &ExecutableModelPlan) -> std::result::Result<Self, String> {
        Ok(Self {
            dynamics: model.contracted_dynamics()?,
            readouts: (0..model.endpoints.len())
                .map(|endpoint| model.contracted_readout(endpoint))
                .collect::<std::result::Result<_, _>>()?,
        })
    }
}

/// A plan the pass covers, with its expressions laid out for the sweep: built once for a
/// population.
#[derive(Debug, Clone)]
pub struct ContractedAdjoint {
    tapes: Tapes,
}

/// What the pass did, counted: state equations are scalar differential equations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContractedWork {
    pub accepted_steps: u64,
    /// Right-hand sides walked with the random effects' second-order jets, and walked and swept
    /// with the contracted ones.
    pub forward_walks: u64,
    pub backward_walks: u64,
    pub forward_state_equations: u64,
    pub backward_state_equations: u64,
}

impl ContractedWork {
    pub fn add(&mut self, other: &Self) {
        self.accepted_steps += other.accepted_steps;
        self.forward_walks += other.forward_walks;
        self.backward_walks += other.backward_walks;
        self.forward_state_equations += other.forward_state_equations;
        self.backward_state_equations += other.backward_state_equations;
    }
}

/// The pass's result over `[fixed; residual; eta]`, the fixed and residual coordinates on their
/// charts.
#[derive(Debug, Clone, PartialEq)]
pub struct ContractedAdjointPass {
    /// `g`.
    pub observation_nll: f64,
    /// `dg/dx`.
    pub direct: Vec<f64>,
    /// `d (g + 1/2 sum_j d^2 g[D_j, D_j]) / dx` with the directions held.
    pub stop: Vec<f64>,
    /// `D_j (dg/dx)`, by coordinate and direction.
    pub mixed: Vec<Vec<f64>>,
    pub work: ContractedWork,
}

/// The directions of the contraction from the random effects' Hessian of `g`: one column per
/// latent direction, by random effect and direction.
pub type Directions<'a> = dyn FnMut(&[Vec<f64>]) -> Result<Vec<Vec<f64>>> + 'a;

impl ContractedAdjoint {
    pub fn new(model: &ExecutableModelPlan, solver: GenericOdeSolverPolicy) -> Result<Self> {
        if let Some(reason) = refusal(model, solver) {
            return Err(refused(&reason));
        }
        let tapes = Tapes::of(model).map_err(|reason| refused(&reason))?;
        Ok(Self { tapes })
    }

    /// The pass of `subject` at `eta`. `model` is the plan [`Self::new`] took, with the subject's
    /// covariates bound.
    pub fn pass(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        solver: GenericOdeSolverPolicy,
        directions: &mut Directions<'_>,
    ) -> Result<ContractedAdjointPass> {
        let solve = Solve {
            tapes: &self.tapes,
            model,
            subject,
            eta,
            solver,
            sweep: Sweep::Contracted,
        };
        match eta.len() {
            1 => solve.run::<1, 3, 3>(directions),
            2 => solve.run::<2, 6, 4>(directions),
            3 => solve.run::<3, 10, 5>(directions),
            4 => solve.run::<4, 15, 6>(directions),
            5 => solve.run::<5, 21, 7>(directions),
            6 => solve.run::<6, 28, 8>(directions),
            q => Err(refused(&format!("{q} random effects"))),
        }
    }
}

/// The checkpointed adjoint on the explicit steppers: `g`'s gradient by one value-only solve and
/// one backward sweep of its accepted steps, over every coordinate at once. The contracted pass
/// with no direction, so its sweep carries the gradient alone, for any number of random effects,
/// none included.
#[derive(Debug, Clone)]
pub struct ExplicitAdjoint {
    tapes: Tapes,
}

impl ExplicitAdjoint {
    /// Whether the checkpointed adjoint under `solver` is this one: its first-order method is an
    /// explicit jet stepper. On every other method it is the backward `bdf` solve.
    pub fn is_declared(solver: GenericOdeSolverPolicy) -> bool {
        ExplicitPair::of(solver.first_order).is_some()
    }

    /// [`refusal`] for the gradient alone.
    pub fn refusal(model: &ExecutableModelPlan, solver: GenericOdeSolverPolicy) -> Option<String> {
        sweep_refusal(model, solver, Sweep::Gradient)
    }

    pub fn new(model: &ExecutableModelPlan, solver: GenericOdeSolverPolicy) -> Result<Self> {
        if let Some(reason) = Self::refusal(model, solver) {
            return Err(Sweep::Gradient.refused(&reason));
        }
        let tapes = Tapes::of(model).map_err(|reason| Sweep::Gradient.refused(&reason))?;
        Ok(Self { tapes })
    }

    /// `g` and its gradient over `[fixed; residual; eta]` at `eta`, with no prior term. `model` is
    /// the plan [`Self::new`] took, with the subject's covariates bound.
    pub fn observation_gradient(
        &self,
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        eta: &[f64],
        solver: GenericOdeSolverPolicy,
    ) -> Result<(f64, Vec<f64>)> {
        let solve = Solve {
            tapes: &self.tapes,
            model,
            subject,
            eta,
            solver,
            sweep: Sweep::Gradient,
        };
        let pass = solve.run::<0, 1, 2>(&mut |_| Ok(Vec::new()))?;
        Ok((pass.observation_nll, pass.stop))
    }
}

/// What happens to the state, in order. The times are all known before the solve.
enum Span {
    /// One solve from `base` through `targets` under one set of leaves and infusion rates, with
    /// the records read at each target.
    Run {
        base: f64,
        targets: Vec<f64>,
        reads: Vec<Option<usize>>,
        leaves: usize,
        rates: Vec<f64>,
    },
    Bolus {
        index: usize,
        amount: f64,
    },
    /// The compartments return to their declared values, or to zero.
    Reset {
        indices: Vec<usize>,
        time: f64,
        assignment: Option<String>,
    },
}

struct Timeline {
    spans: Vec<Span>,
    /// The fixed-effect and covariate leaves' values, one set per change.
    leaves: Vec<BTreeMap<SemanticId, ForwardValue>>,
    records: Vec<Prediction>,
}

/// One accepted step on the jets: the state it starts from and its stage derivatives, by stage
/// and compartment.
struct Step<const Q: usize, const S: usize> {
    start: f64,
    end: f64,
    length: f64,
    state: Vec<EtaJet<Q, S>>,
    stages: Vec<EtaJet<Q, S>>,
}

/// One record's likelihood through third order in the prediction, and mixed with each of its
/// endpoint's residual parameters.
struct ScoredRecord<const Q: usize, const S: usize> {
    state: Vec<EtaJet<Q, S>>,
    prediction: EtaJet<Q, S>,
    leaves: usize,
    f1: f64,
    f2: f64,
    f3: f64,
    /// The residual parameter's index, `F_s`, `F_ps` and `F_pps`.
    residual: Vec<(usize, [f64; 3])>,
}

struct Solve<'a> {
    tapes: &'a Tapes,
    model: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    eta: &'a [f64],
    solver: GenericOdeSolverPolicy,
    sweep: Sweep,
}

fn weights_at(beta: &[Vec<f64>], theta: f64) -> Vec<f64> {
    beta.iter()
        .map(|row| {
            row.iter()
                .rev()
                .fold(0.0, |sum, coefficient| (sum + coefficient) * theta)
        })
        .collect()
}

/// `y + h sum_i w_i k_i`, `k` by stage and compartment.
fn combine<J: SmoothJet>(y: &[J], stages: &[J], weights: &[f64], h: f64) -> Vec<J> {
    let n = y.len();
    let mut out = y.to_vec();
    for (weight, stage) in weights.iter().zip(stages.chunks_exact(n)) {
        if *weight != 0.0 {
            for (out, k) in out.iter_mut().zip(stage) {
                out.add_scaled(h * weight, k);
            }
        }
    }
    out
}

/// The transpose of [`combine`]: the result's cotangent into `y`'s and the stages'.
fn pull_combine<const C: usize>(
    out: &[ContractedJet<C>],
    y: &mut [ContractedJet<C>],
    stages: &mut [ContractedJet<C>],
    weights: &[f64],
    h: f64,
) {
    let n = y.len();
    for (y, out) in y.iter_mut().zip(out) {
        y.add_scaled(1.0, out);
    }
    for (weight, stage) in weights.iter().zip(stages.chunks_exact_mut(n)) {
        if *weight != 0.0 {
            for (k, out) in stage.iter_mut().zip(out) {
                k.add_scaled(h * weight, out);
            }
        }
    }
}

fn is_zero<const C: usize>(cotangents: &[ContractedJet<C>]) -> bool {
    cotangents
        .iter()
        .all(|jet| jet.0.iter().all(|entry| *entry == 0.0))
}

/// The directions' contraction of a second-order jet.
struct Contraction<const Q: usize, const C: usize> {
    /// `d[a][j]`, and `sum_j d[a][j] d[b][j]`.
    d: [[f64; Q]; Q],
    square: [[f64; Q]; Q],
}

impl<const Q: usize, const C: usize> Contraction<Q, C> {
    /// Fewer directions than random effects (a replicated covariance block) leave the rest zero.
    fn of(directions: &[Vec<f64>]) -> Result<Self> {
        if directions.len() != Q || directions.iter().any(|row| row.len() > Q) {
            return Err(MantraError::Validation(
                "the contracted adjoint's directions do not match its random effects".into(),
            ));
        }
        let mut d = [[0.0; Q]; Q];
        for (row, given) in d.iter_mut().zip(directions) {
            row[..given.len()].copy_from_slice(given);
        }
        let square = std::array::from_fn(|a| {
            std::array::from_fn(|b| (0..Q).map(|j| d[a][j] * d[b][j]).sum())
        });
        Ok(Self { d, square })
    }

    fn of_jet<const S: usize>(&self, jet: &EtaJet<Q, S>) -> ContractedJet<C> {
        let mut out = ContractedJet::constant(jet.value());
        for (gradient, d) in jet.gradient().iter().zip(&self.d) {
            for (j, d) in d.iter().enumerate() {
                out.0[CONTRACTED_DIRECTIONS + j] += gradient * d;
            }
        }
        jet.for_each_second(|a, b, entry| {
            let times = if a == b { 1.0 } else { 2.0 };
            out.0[CONTRACTED_SECOND] += times * self.square[a][b] * entry;
        });
        out
    }

    fn of_jets<const S: usize>(&self, jets: &[EtaJet<Q, S>]) -> Vec<ContractedJet<C>> {
        jets.iter().map(|jet| self.of_jet(jet)).collect()
    }
}

/// The cotangents of the plan's leaves, by id.
struct LeafCotangents<const C: usize> {
    fixed: BTreeMap<SemanticId, ContractedJet<C>>,
    random: BTreeMap<SemanticId, ContractedJet<C>>,
}

impl<const C: usize> LeafCotangents<C> {
    fn end(
        &mut self,
        tape: &ContractedTape,
        slots: &[ContractedJet<C>],
        back: &mut [ContractedJet<C>],
    ) -> Result<()> {
        let mut fixed = vec![ContractedJet::ZERO; tape.fixed_leaves().len()];
        let mut random = vec![ContractedJet::ZERO; tape.random_leaves().len()];
        tape.end_pull(slots, back, &mut fixed, &mut random)?;
        for (ids, given, into) in [
            (tape.fixed_leaves(), &fixed, &mut self.fixed),
            (tape.random_leaves(), &random, &mut self.random),
        ] {
            for (id, given) in ids.iter().zip(given) {
                match into.get_mut(id) {
                    Some(held) => held.add_scaled(1.0, given),
                    None => {
                        into.insert(id.clone(), *given);
                    }
                }
            }
        }
        Ok(())
    }
}

impl Solve<'_> {
    fn failure(&self, message: &str) -> MantraError {
        MantraError::Numerical(format!(
            "subject {}: the {} {message}",
            self.subject.subject.0,
            self.sweep.name()
        ))
    }

    fn pair(&self) -> Result<ExplicitPair> {
        ExplicitPair::of(self.sweep.method(self.solver)).ok_or_else(|| {
            self.sweep
                .refused("the stepper is not an explicit jet stepper")
        })
    }

    /// The order of the state's changes: the loop of
    /// `ode::simulate_subject_ode_forward_higher_order_driven` for what the pass covers, with the
    /// solves left to be done.
    fn timeline(&self, ode: &CompiledOdeComponent) -> Result<Timeline> {
        let (model, subject) = (self.model, self.subject);
        crate::initial_state::refuse_equilibrated_start(
            subject,
            match self.sweep {
                Sweep::Contracted => "the contracted adjoint (`--ode-gradient contracted_adjoint`)",
                Sweep::Gradient => {
                    "the checkpointed adjoint on an explicit stepper (`--ode-gradient \
                     checkpointed_adjoint`)"
                }
            },
        )?;
        let mut fixed: BTreeMap<SemanticId, ForwardValue> = model
            .seed_fixed_and_random(self.eta)
            .0
            .into_iter()
            .map(|(id, value)| (id, ForwardValue::constant(value.value, 0)))
            .collect();
        ode::require_bound_covariates(model, &fixed)?;
        ode::check_endpoint_readouts(model)?;
        let mut breakpoints = crate::covariates::generic_ode_breakpoints(model, subject)?;
        let mut leaves = Vec::new();
        let mut apply_due = |at: f64, fixed: &mut BTreeMap<SemanticId, ForwardValue>| {
            let due = breakpoints.iter().take_while(|bp| bp.time <= at).count();
            for bp in breakpoints.drain(..due) {
                if !bp.stop_only {
                    fixed.insert(bp.id, ForwardValue::constant(bp.value, 0));
                }
            }
            leaves.push(fixed.clone());
            (leaves.len() - 1, breakpoints.first().map(|bp| bp.time))
        };
        let mut time = subject.state_start();
        let (mut version, mut next_break) = apply_due(time, &mut fixed);
        let mut rates = vec![0.0; ode.compartments.len()];
        let mut spans = Vec::new();
        let mut records = Vec::new();
        let lowered = crate::dose_events::events_for_execution(model, subject)?;
        let events = &lowered.events;
        let mut i = 0usize;
        while i < events.len() {
            let mut run =
                |targets: Vec<f64>, reads: Vec<Option<usize>>, leaves: usize, rates: &[f64]| {
                    let base = time;
                    if targets.iter().any(|&target| target < base) {
                        return Err(MantraError::Validation(
                            "events are not time ordered".into(),
                        ));
                    }
                    time = *targets.last().expect("a run has a target");
                    spans.push(Span::Run {
                        base,
                        targets,
                        reads,
                        leaves,
                        rates: rates.to_vec(),
                    });
                    Ok(())
                };
            let start = i;
            while i < events.len()
                && ode::is_observation_like(&events[i].event)
                && next_break.is_none_or(|at| at > events[i].time)
            {
                i += 1;
            }
            if i > start {
                let targets = events[start..i].iter().map(|record| record.time).collect();
                let mut reads = Vec::with_capacity(i - start);
                for record in &events[start..i] {
                    let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
                    reads.push(Some(records.len()));
                    records.push(ode::record_prediction(subject, record, endpoint, f64::NAN));
                }
                run(targets, reads, version, &rates)?;
                continue;
            }
            let record = &events[i];
            if let Some(at) = next_break.filter(|&at| at <= record.time) {
                run(vec![at], vec![None], version, &rates)?;
                (version, next_break) = apply_due(at, &mut fixed);
                continue;
            }
            run(vec![record.time], vec![None], version, &rates)?;
            match &record.event {
                EventKind::StateStart { .. } => {}
                EventKind::Reset {
                    compartments,
                    assignment,
                } => spans.push(Span::Reset {
                    indices: crate::initial_state::reset_indices(
                        model,
                        compartments,
                        assignment.as_deref(),
                    )?,
                    time: record.time,
                    assignment: assignment.clone(),
                }),
                EventKind::BolusDose { .. }
                | EventKind::ExtravascularDose { .. }
                | EventKind::InfusionStart { .. }
                | EventKind::InfusionStop { .. } => {
                    match ode::static_dose_effect(ode, &record.event)?
                        .expect("a dose record has an effect")
                    {
                        OdeDoseEffect::Jump { index, amount } => {
                            spans.push(Span::Bolus { index, amount })
                        }
                        OdeDoseEffect::InflowStart { index, rate } => {
                            ode::start_inflow(&mut rates, index, rate)
                        }
                        OdeDoseEffect::InflowStop { index, rate } => {
                            ode::stop_inflow(&mut rates, index, rate)?
                        }
                        OdeDoseEffect::Transit { .. } => {
                            return Err(self.sweep.refused("a dose enters a transit input"))
                        }
                    }
                }
                EventKind::Dose { .. }
                | EventKind::SeriesEvent { .. }
                | EventKind::CovariateValue { .. }
                | EventKind::CalendarOrigin { .. }
                | EventKind::CovariateMeasurement { .. }
                | EventKind::OccasionSwitch { .. } => {
                    unreachable!("doses and series records are lowered before execution")
                }
                EventKind::Observation { .. }
                | EventKind::CensoredObservation { .. }
                | EventKind::AggregateObservation { .. }
                | EventKind::MissingObservation
                | EventKind::ExcludedObservation { .. }
                | EventKind::AnalysisProbe { .. } => {
                    unreachable!("a record with no action is in a run once no breakpoint is due")
                }
            }
            i += 1;
        }
        crate::record_data::attach_record_data(model, subject, &mut records)?;
        Ok(Timeline {
            spans,
            leaves,
            records,
        })
    }

    /// The times the declared stepper's accepted steps end at.
    #[allow(clippy::too_many_arguments)]
    fn step_ends(
        &self,
        ode: &CompiledOdeComponent,
        leaves: &BTreeMap<SemanticId, ForwardValue>,
        random: &BTreeMap<SemanticId, ForwardValue>,
        state: Vec<f64>,
        rates: &[f64],
        base: f64,
        targets: &[f64],
    ) -> Result<Vec<f64>> {
        let pair = self.pair()?;
        let tolerances = ode::Integration::of(&self.solver)?;
        let (solved, watch) = crate::step_trace::watched_states(ode.compartments.len(), || {
            crate::tsit45_jet::drive_values(
                pair,
                false,
                self.model,
                &ode.compartments,
                leaves,
                random,
                &BTreeMap::new(),
                rates,
                state
                    .into_iter()
                    .map(|value| ForwardValue::constant(value, 0))
                    .collect(),
                base,
                targets,
                tolerances.rtol,
                &tolerances.atol_for_states(&ode.compartments)?,
                tolerances.step_budget,
                None,
            )
        });
        solved?;
        Ok(watch.accepted.into_iter().map(|step| step.time).collect())
    }

    fn walk_dynamics<J: SmoothJet>(
        &self,
        state: &[J],
        order: &[usize],
        rates: &[f64],
        slots: &mut [J],
        out: &mut [J],
    ) -> Result<()> {
        let leaves: Vec<J> = order.iter().map(|&index| state[index]).collect();
        self.tapes.dynamics.stage(&leaves, slots)?;
        for (index, (out, rate)) in out.iter_mut().zip(rates).enumerate() {
            *out = self.tapes.dynamics.output(index, slots);
            out.add_scaled(1.0, &J::constant(*rate));
        }
        Ok(())
    }

    /// What `endpoint` observes of `state`, with the walk it was read from.
    fn read<J: SmoothJet>(
        &self,
        tape: &ContractedTape,
        compartments: &[SemanticId],
        leaves: &BTreeMap<SemanticId, ForwardValue>,
        random: &BTreeMap<SemanticId, J>,
        state: &[J],
        slots: &mut Vec<J>,
    ) -> Result<J> {
        self.begin(tape, leaves, random, slots)?;
        let order = state_order(tape, compartments)?;
        let state: Vec<J> = order.iter().map(|&index| state[index]).collect();
        tape.stage(&state, slots)?;
        Ok(tape.output(0, slots))
    }

    fn begin<J: SmoothJet>(
        &self,
        tape: &ContractedTape,
        leaves: &BTreeMap<SemanticId, ForwardValue>,
        random: &BTreeMap<SemanticId, J>,
        slots: &mut Vec<J>,
    ) -> Result<()> {
        let unbound = |id: &SemanticId| {
            MantraError::Validation(format!("the leaf `{}` has no value in this solve", id.0))
        };
        let fixed: Vec<f64> = tape
            .fixed_leaves()
            .iter()
            .map(|id| {
                leaves
                    .get(id)
                    .map(|value| value.value)
                    .ok_or_else(|| unbound(id))
            })
            .collect::<Result<_>>()?;
        let random: Vec<J> = tape
            .random_leaves()
            .iter()
            .map(|id| random.get(id).copied().ok_or_else(|| unbound(id)))
            .collect::<Result<_>>()?;
        tape.begin(&fixed, &random, slots)
    }

    /// One record's likelihood at its prediction, or `None` where it is not scored.
    fn score<const Q: usize, const S: usize>(
        &self,
        record: &mut Prediction,
        prediction: EtaJet<Q, S>,
        state: Vec<EtaJet<Q, S>>,
        leaves: usize,
        sigma: &[f64],
    ) -> Result<Option<(f64, ScoredRecord<Q, S>)>> {
        record.prediction = prediction.value();
        let endpoint = &self.model.endpoints[record.endpoint];
        let range = endpoint.residual_range.clone();
        let width = 1 + range.len();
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
        let sigma_duals: Vec<HigherOrderDual> = range
            .clone()
            .enumerate()
            .map(|(i, parameter)| seed(sigma[parameter], 1 + i))
            .collect();
        let Some(f) = crate::record_nll_dual(
            record,
            &endpoint.residual,
            &seed(prediction.value(), 0),
            &sigma_duals,
        )?
        else {
            return Ok(None);
        };
        Ok(Some((
            f.value,
            ScoredRecord {
                state,
                prediction,
                leaves,
                f1: f.d1[0],
                f2: f.d2.get(0, 0),
                f3: f.d3[[0, 0, 0]],
                residual: range
                    .enumerate()
                    .map(|(i, parameter)| {
                        let s = 1 + i;
                        (parameter, [f.d1[s], f.d2.get(0, s), f.d3[[0, 0, s]]])
                    })
                    .collect(),
            },
        )))
    }

    #[allow(clippy::too_many_lines)]
    fn run<const Q: usize, const S: usize, const C: usize>(
        &self,
        directions: &mut Directions<'_>,
    ) -> Result<ContractedAdjointPass> {
        const { assert!(C == Q + CONTRACTED_DIRECTIONS) };
        let model = self.model;
        let ode = ode::generic_ode_kernel(model)?;
        let compartments = &ode.compartments;
        let n = compartments.len();
        let tableau = self.pair()?.tableau();
        let mut timeline = self.timeline(ode)?;
        let dynamics = &self.tapes.dynamics;
        let order = state_order(dynamics, compartments)?;
        let sigma: Vec<f64> = model
            .residual_parameter_values()
            .into_iter()
            .map(|(_, value)| value)
            .collect();
        let values: BTreeMap<SemanticId, ForwardValue> = model
            .eta_ids
            .iter()
            .zip(self.eta)
            .map(|(id, &eta)| (id.clone(), ForwardValue::constant(eta, 0)))
            .collect();
        let random: BTreeMap<SemanticId, EtaJet<Q, S>> = model
            .eta_ids
            .iter()
            .zip(self.eta)
            .enumerate()
            .map(|(index, (id, &eta))| {
                // The gradient's sweep carries no direction.
                let jet = if Q == 0 {
                    EtaJet::constant(eta)
                } else {
                    EtaJet::coordinate(eta, index)
                };
                (id.clone(), jet)
            })
            .collect();
        let mut work = ContractedWork::default();

        // Forward: the declared stepper's steps on the random effects' second-order jets.
        let mut observation_nll = 0.0;
        let mut hessian = vec![vec![0.0; Q]; Q];
        // The declared initial and reset amounts with their first derivatives, which the gradient's
        // sweep closes on; the contracted sweep refused a plan that declares any.
        let initial = crate::initial_state::first_order(model, self.subject, self.eta)?;
        let amount = |amounts: &[Option<ForwardValue>], index: usize| {
            let declared = amounts.get(index).and_then(Option::as_ref);
            EtaJet::<Q, S>::constant(declared.map_or(0.0, |amount| amount.value))
        };
        let mut state: Vec<EtaJet<Q, S>> = (0..n)
            .map(|index| amount(initial.at_start(), index))
            .collect();
        let mut steps: Vec<Vec<Step<Q, S>>> = Vec::with_capacity(timeline.spans.len());
        let mut scored: Vec<Option<ScoredRecord<Q, S>>> =
            timeline.records.iter().map(|_| None).collect();
        let mut slots = Vec::new();
        let mut read_slots = Vec::new();
        for span in &timeline.spans {
            let mut taken = Vec::new();
            match span {
                Span::Bolus { index, amount } => {
                    state[*index].add_scaled(1.0, &EtaJet::constant(*amount))
                }
                Span::Reset {
                    indices,
                    time,
                    assignment,
                } => {
                    let restored = initial.at_reset(*time, assignment.as_deref());
                    for &index in indices {
                        state[index] = amount(restored, index);
                    }
                }
                Span::Run {
                    base,
                    targets,
                    reads,
                    leaves,
                    rates,
                } => {
                    let at_start = targets.iter().take_while(|&&t| t == *base).count();
                    let mut reached = vec![state.clone(); at_start];
                    let later = &targets[at_start..];
                    if !later.is_empty() {
                        let ends = self.step_ends(
                            ode,
                            &timeline.leaves[*leaves],
                            &values,
                            state.iter().map(SmoothJet::value).collect(),
                            rates,
                            *base,
                            later,
                        )?;
                        self.begin(dynamics, &timeline.leaves[*leaves], &random, &mut slots)?;
                        let mut start = *base;
                        for end in ends {
                            let step = self.forward_step(
                                tableau,
                                start,
                                end,
                                state,
                                taken.last(),
                                &order,
                                rates,
                                &mut slots,
                                &mut work,
                            )?;
                            let arrived =
                                combine(&step.state, &step.stages, &tableau.b, step.length);
                            while let Some(&target) =
                                targets.get(reached.len()).filter(|&&target| target <= end)
                            {
                                reached.push(match &tableau.beta {
                                    Some(beta) if target != end => combine(
                                        &step.state,
                                        &step.stages,
                                        &weights_at(beta, (target - start) / step.length),
                                        step.length,
                                    ),
                                    _ => arrived.clone(),
                                });
                            }
                            taken.push(step);
                            state = arrived;
                            start = end;
                        }
                        if reached.len() != targets.len() {
                            return Err(self.failure("did not reach the end of a solve"));
                        }
                    }
                    for (read, reached) in reads.iter().zip(reached) {
                        let Some(read) = *read else { continue };
                        let record = &mut timeline.records[read];
                        let endpoint = record.endpoint;
                        let prediction = match &self.tapes.readouts[endpoint] {
                            None => reached[observed_compartment(model, endpoint)?],
                            Some(tape) => self.read(
                                tape,
                                compartments,
                                &timeline.leaves[*leaves],
                                &random,
                                &reached,
                                &mut read_slots,
                            )?,
                        };
                        let Some((nll, record)) =
                            self.score(record, prediction, reached, *leaves, &sigma)?
                        else {
                            continue;
                        };
                        observation_nll += nll;
                        let x = record.prediction.gradient();
                        record.prediction.for_each_second(|a, b, second| {
                            hessian[a][b] += record.f2 * x[a] * x[b] + record.f1 * second;
                        });
                        scored[read] = Some(record);
                    }
                }
            }
            work.accepted_steps += taken.len() as u64;
            steps.push(taken);
        }
        for a in 1..Q {
            let (above, row) = hessian.split_at_mut(a);
            for (b, other) in above.iter().enumerate() {
                row[0][b] = other[a];
            }
        }
        if !observation_nll.is_finite() || hessian.iter().flatten().any(|h| !h.is_finite()) {
            return Err(self.failure("met a non-finite conditional objective or Hessian"));
        }

        // Backward: the transpose of those steps on the contracted jets.
        let contraction = Contraction::<Q, C>::of(&directions(&hessian)?)?;
        let random: BTreeMap<SemanticId, ContractedJet<C>> = random
            .iter()
            .map(|(id, jet)| (id.clone(), contraction.of_jet(jet)))
            .collect();
        let mut leaf = LeafCotangents::<C> {
            fixed: BTreeMap::new(),
            random: BTreeMap::new(),
        };
        let mut residual = vec![ContractedJet::<C>::ZERO; sigma.len()];
        let mut bar = vec![ContractedJet::<C>::ZERO; n];
        // What the declared amounts add over `[fixed; eta]`.
        let mut from_amounts = vec![0.0; model.fixed_parameter_ids.len() + model.eta_ids.len()];
        let mut close =
            |bar: &[ContractedJet<C>], amounts: &[Option<ForwardValue>], index: usize| {
                if let Some(amount) = amounts.get(index).and_then(Option::as_ref) {
                    for (sum, slope) in from_amounts.iter_mut().zip(&amount.derivatives) {
                        *sum += bar[index].value() * slope;
                    }
                }
            };
        let mut slots = Vec::new();
        let mut back = Vec::new();
        for (span, taken) in timeline.spans.iter().zip(&steps).rev() {
            let (base, targets, reads, leaves, rates) = match span {
                Span::Bolus { .. } => continue,
                Span::Reset {
                    indices,
                    time,
                    assignment,
                } => {
                    let restored = initial.at_reset(*time, assignment.as_deref());
                    for &index in indices {
                        close(&bar, restored, index);
                        bar[index] = ContractedJet::ZERO;
                    }
                    continue;
                }
                Span::Run {
                    base,
                    targets,
                    reads,
                    leaves,
                    rates,
                } => (*base, targets, reads, *leaves, rates),
            };
            // Each target's cotangent, from the record read there.
            let mut arriving: Vec<Option<Vec<ContractedJet<C>>>> = Vec::with_capacity(reads.len());
            for read in reads {
                let record = read.and_then(|read| Some((read, scored[read].as_ref()?)));
                arriving.push(match record {
                    None => None,
                    Some((read, record)) => Some(self.pull_record(
                        timeline.records[read].endpoint,
                        record,
                        &contraction,
                        &random,
                        &timeline.leaves[record.leaves],
                        compartments,
                        &mut leaf,
                        &mut residual,
                    )?),
                });
            }
            if !taken.is_empty() {
                self.begin(dynamics, &timeline.leaves[leaves], &random, &mut slots)?;
                dynamics.begin_pull(&mut back);
                // What the next step hands back: its first stage is this one's last.
                let mut handed: Option<Vec<ContractedJet<C>>> = None;
                let mut target = targets.len();
                for (index, step) in taken.iter().enumerate().rev() {
                    let mut start_bar = vec![ContractedJet::ZERO; n];
                    let mut stage_bar = vec![ContractedJet::ZERO; n * tableau.stages];
                    if let Some(handed) = handed.take() {
                        let last = n * (tableau.stages - 1);
                        stage_bar[last..].copy_from_slice(&handed);
                    }
                    while target > 0 && targets[target - 1] > step.start {
                        target -= 1;
                        let Some(given) = &arriving[target] else {
                            continue;
                        };
                        let at = targets[target];
                        match &tableau.beta {
                            Some(beta) if at != step.end => pull_combine(
                                given,
                                &mut start_bar,
                                &mut stage_bar,
                                &weights_at(beta, (at - step.start) / step.length),
                                step.length,
                            ),
                            _ => {
                                for (bar, given) in bar.iter_mut().zip(given) {
                                    bar.add_scaled(1.0, given);
                                }
                            }
                        }
                    }
                    pull_combine(
                        &bar,
                        &mut start_bar,
                        &mut stage_bar,
                        &tableau.b,
                        step.length,
                    );
                    let state = contraction.of_jets(&step.state);
                    let stages = contraction.of_jets(&step.stages);
                    for stage in (0..tableau.stages).rev() {
                        let (earlier, own) = stage_bar.split_at_mut(n * stage);
                        let own = &own[..n];
                        if stage == 0 && tableau.first_same_as_last && index > 0 {
                            handed = Some(own.to_vec());
                            continue;
                        }
                        if is_zero(own) {
                            continue;
                        }
                        let point = combine(&state, &stages, &tableau.a[stage], step.length);
                        let mut out = vec![ContractedJet::ZERO; n];
                        self.walk_dynamics(&point, &order, rates, &mut slots, &mut out)?;
                        let mut leaves_bar = vec![ContractedJet::ZERO; order.len()];
                        dynamics.pull_stage(&slots, own, &mut back, &mut leaves_bar)?;
                        work.backward_walks += 1;
                        work.backward_state_equations += (2 * n * C) as u64;
                        let mut point_bar = vec![ContractedJet::ZERO; n];
                        for (&index, given) in order.iter().zip(&leaves_bar) {
                            point_bar[index].add_scaled(1.0, given);
                        }
                        pull_combine(
                            &point_bar,
                            &mut start_bar,
                            earlier,
                            &tableau.a[stage],
                            step.length,
                        );
                    }
                    bar = start_bar;
                }
                leaf.end(dynamics, &slots, &mut back)?;
            }
            for (at, given) in targets.iter().zip(&arriving) {
                if let Some(given) = given.as_ref().filter(|_| *at == base) {
                    for (bar, given) in bar.iter_mut().zip(given) {
                        bar.add_scaled(1.0, given);
                    }
                }
            }
        }
        for index in 0..n {
            close(&bar, initial.at_start(), index);
        }
        let mut pass = self.gather(observation_nll, &leaf, &residual, work)?;
        let (fixed, eta) = from_amounts.split_at(model.fixed_parameter_ids.len());
        let eta_at = pass.stop.len() - eta.len();
        let (on_fixed, on_eta) = pass.stop.split_at_mut(eta_at);
        for (sum, own) in on_fixed
            .iter_mut()
            .zip(fixed)
            .chain(on_eta.iter_mut().zip(eta))
        {
            *sum += own;
        }
        if pass.stop.iter().any(|entry| !entry.is_finite()) {
            return Err(self.failure("gave a non-finite derivative"));
        }
        Ok(pass)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step<const Q: usize, const S: usize>(
        &self,
        tableau: &ExplicitTableau,
        start: f64,
        end: f64,
        state: Vec<EtaJet<Q, S>>,
        previous: Option<&Step<Q, S>>,
        order: &[usize],
        rates: &[f64],
        slots: &mut [EtaJet<Q, S>],
        work: &mut ContractedWork,
    ) -> Result<Step<Q, S>> {
        let n = state.len();
        let length = end - start;
        let mut stages = Vec::with_capacity(n * tableau.stages);
        if let Some(previous) = previous.filter(|_| tableau.first_same_as_last) {
            stages.extend_from_slice(&previous.stages[n * (tableau.stages - 1)..]);
        }
        let mut out = vec![EtaJet::ZERO; n];
        for stage in stages.len() / n..tableau.stages {
            let point = combine(&state, &stages, &tableau.a[stage], length);
            self.walk_dynamics(&point, order, rates, slots, &mut out)?;
            work.forward_walks += 1;
            work.forward_state_equations += (n * S) as u64;
            stages.extend_from_slice(&out);
        }
        Ok(Step {
            start,
            end,
            length,
            state,
            stages,
        })
    }

    /// Sweeps one record back from its share of `g + 1/2 sum_j d^2 g[D_j, D_j]`: the state's
    /// cotangent at the record, with the leaves and residual parameters it reads directly added.
    #[allow(clippy::too_many_arguments)]
    fn pull_record<const Q: usize, const S: usize, const C: usize>(
        &self,
        endpoint: usize,
        record: &ScoredRecord<Q, S>,
        contraction: &Contraction<Q, C>,
        random: &BTreeMap<SemanticId, ContractedJet<C>>,
        leaves: &BTreeMap<SemanticId, ForwardValue>,
        compartments: &[SemanticId],
        leaf: &mut LeafCotangents<C>,
        residual: &mut [ContractedJet<C>],
    ) -> Result<Vec<ContractedJet<C>>> {
        let x = contraction.of_jet(&record.prediction).0;
        let along = &x[CONTRACTED_DIRECTIONS..];
        let square: f64 = along.iter().map(|d| d * d).sum();
        // The cotangent of an argument `u` of the likelihood `F(p, s)`: `F_u` and its
        // derivatives along the prediction `p`.
        let cotangent = |f: [f64; 3]| {
            let mut out = [0.0; C];
            out[0] = f[0] + 0.5 * (f[1] * x[CONTRACTED_SECOND] + f[2] * square);
            out[CONTRACTED_SECOND] = 0.5 * f[0];
            for (out, d) in out[CONTRACTED_DIRECTIONS..].iter_mut().zip(along) {
                *out = f[1] * d;
            }
            ContractedJet(out)
        };
        for (parameter, f) in &record.residual {
            residual[*parameter].add_scaled(1.0, &cotangent(*f));
        }
        let given = cotangent([record.f1, record.f2, record.f3]);
        let mut state_bar = vec![ContractedJet::ZERO; record.state.len()];
        match &self.tapes.readouts[endpoint] {
            None => state_bar[observed_compartment(self.model, endpoint)?] = given,
            Some(tape) => {
                let state = contraction.of_jets(&record.state);
                let (mut slots, mut back) = (Vec::new(), Vec::new());
                self.read(tape, compartments, leaves, random, &state, &mut slots)?;
                tape.begin_pull(&mut back);
                let order = state_order(tape, compartments)?;
                let mut bar = vec![ContractedJet::ZERO; order.len()];
                tape.pull_stage(&slots, &[given], &mut back, &mut bar)?;
                leaf.end(tape, &slots, &mut back)?;
                for (index, bar) in order.into_iter().zip(&bar) {
                    state_bar[index].add_scaled(1.0, bar);
                }
            }
        }
        Ok(state_bar)
    }

    /// The leaves' cotangents as derivatives in the plan's coordinates.
    fn gather<const C: usize>(
        &self,
        observation_nll: f64,
        leaf: &LeafCotangents<C>,
        residual: &[ContractedJet<C>],
        work: ContractedWork,
    ) -> Result<ContractedAdjointPass> {
        let model = self.model;
        let scale = |position: usize| model.chart_scale.as_ref().map_or(1.0, |s| s[position]);
        let p = model.fixed_parameter_ids.len();
        let mut coordinates: Vec<ContractedJet<C>> = Vec::new();
        let parameters: BTreeMap<&SemanticId, _> = model
            .model
            .parameters
            .iter()
            .map(|parameter| (&parameter.id, parameter))
            .collect();
        let mut push = |given: Option<&ContractedJet<C>>, slope: f64| {
            let mut out = ContractedJet::ZERO;
            if let Some(given) = given {
                out.add_scaled(slope, given);
            }
            coordinates.push(out);
        };
        for (index, id) in model.fixed_parameter_ids.iter().enumerate() {
            let parameter = parameters.get(id).ok_or_else(|| {
                MantraError::Validation(format!("the plan has no parameter `{}`", id.0))
            })?;
            let (slope, ..) = parameter.domain.coordinate_derivatives(parameter.value);
            push(leaf.fixed.get(id), scale(index) * slope);
        }
        let chart = model.residual_chart_derivatives();
        for (index, (given, chart)) in residual.iter().zip(&chart).enumerate() {
            push(Some(given), scale(p + index) * chart.0);
        }
        for id in &model.eta_ids {
            push(leaf.random.get(id), 1.0);
        }
        if coordinates
            .iter()
            .any(|jet| jet.0.iter().any(|entry| !entry.is_finite()))
        {
            return Err(self.failure("gave a non-finite derivative"));
        }
        Ok(ContractedAdjointPass {
            observation_nll,
            direct: coordinates
                .iter()
                .map(|jet| 2.0 * jet.0[CONTRACTED_SECOND])
                .collect(),
            stop: coordinates.iter().map(|jet| jet.0[0]).collect(),
            mixed: coordinates
                .iter()
                .map(|jet| jet.0[CONTRACTED_DIRECTIONS..].to_vec())
                .collect(),
            work,
        })
    }
}

/// The compartment each of the tape's state leaves is.
fn state_order(tape: &ContractedTape, compartments: &[SemanticId]) -> Result<Vec<usize>> {
    tape.state_leaves()
        .iter()
        .map(|id| {
            compartments
                .iter()
                .position(|compartment| compartment == id)
                .ok_or_else(|| {
                    MantraError::Validation(format!("the state `{}` is not a compartment", id.0))
                })
        })
        .collect()
}

fn observed_compartment(model: &ExecutableModelPlan, endpoint: usize) -> Result<usize> {
    model.endpoints[endpoint]
        .compartment_index
        .ok_or_else(|| MantraError::Validation("the endpoint observes no compartment".into()))
}
