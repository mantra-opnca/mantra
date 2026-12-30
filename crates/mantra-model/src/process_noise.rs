//! Process noise on a `generic_ode` component (issue #22, the SDE slice): `dX = f(X) dt + G dW`.
//!
//! A component may declare `process_noise`: named independent standard Wiener drivers and a
//! diffusion matrix `G` of expressions, one entry per (state, driver) pair it declares, read under
//! a declared stochastic `interpretation` (`ito`, the default, or `stratonovich`). The drift is
//! the component's own `derivatives`; nothing about the deterministic model changes.
//!
//! What compilation decides here, each by name:
//!
//! - **The interpretation.** Stratonovich and Ito are the same process where the diffusion reads
//!   no state (the correction `1/2 sum_k G_k . dG_k` is zero), so a `stratonovich` declaration is
//!   accepted exactly where the compiler proves `G` free of the state, directly or through a
//!   definition that reads it; a state-dependent one is refused.
//! - **Exact scoring.** A plan is scored by the exact continuous-discrete Kalman innovation law
//!   (`LikelihoodFamily::KalmanInnovation`, a subject-level law like the hidden-Markov forward
//!   marginal) only where the drift is proved affine in the state (`affine_state.rs`), `G` reads
//!   neither the state nor the time, every endpoint observes a read-out proved linear in the state
//!   with an `additive_normal` residual, and nothing the filter has no form for is declared (model
//!   events, hidden chains, processed values, dose inputs between events, residual effects on a
//!   scored scale). Otherwise the plan compiles, its simulation by Euler-Maruyama is available,
//!   and every scoring path refuses it with the reasons recorded here
//!   ([`KalmanScoring::Refused`]).
//! - **Records are never scored one by one.** Every endpoint of a plan with process noise
//!   compiles to the `kalman_innovation` sentinel: a path that scores records independently fails
//!   loudly, never scoring the deterministic law in the stochastic one's place. The measurement
//!   residual each endpoint declared is kept ([`CompiledProcessNoise::measurement`]) for the
//!   simulator's observation draw and for the Kalman law's `r = sigma_add^2`. The sentinel
//!   declares `ExpectedInformationSupport::ExactSubjectLaw` where the law exists (its expected
//!   information is the law's own, computed with no simulation) and `Unsupported` where scoring
//!   is refused.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::affine_state::{linear_readout, AffineStateAnalysis, LinearReadout};
use crate::{
    build_generic_ode_tape, execute_tape_ops_in_range, expression_leaf_ids, run_every_op,
    CompiledCustomLikelihood, CompiledEndpoint, CompiledOutput, DualNumber,
    ExpectedInformationSupport, Expression, GenericOdeTape, LikelihoodFamily, MantraError,
    ObservationLikelihood, PredictionSource, ResidualError, Result, ScientificModel, SemanticId,
    TapeLeaves,
};

/// A `generic_ode` component's declared process noise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProcessNoise {
    /// The independent standard Wiener processes that drive the state, by name. Each must drive
    /// at least one state.
    pub drivers: Vec<SemanticId>,
    /// The diffusion matrix `G`, keyed by state (a compartment of this component) and then by
    /// driver: `dX_i = f_i dt + sum_k G[i][k] dW_k`. An entry not declared is an exact zero.
    pub diffusion: BTreeMap<SemanticId, BTreeMap<SemanticId, Expression>>,
    /// How the stochastic integral is read. `ito` unless declared.
    #[serde(default, skip_serializing_if = "StochasticInterpretation::is_ito")]
    pub interpretation: StochasticInterpretation,
}

/// Bridge levels of a virtual Brownian tree whose midpoints come from the cell's own stream; the
/// deepest refinement an [`SdeGrid`] may declare.
pub const SDE_GRID_MAX_REFINEMENT: u32 = 12;

/// The runtime policy's grid for simulating a plan with process noise (issue #22): the base step
/// `h` (the cells of each driver's Brownian tree) and the refinement `L`, so Euler-Maruyama steps
/// `h / 2^L`. Runtime policy, never part of a package: declared by the caller, never chosen from a
/// failure, and recorded with every run. Refining `L` under the same `h` reuses the same Brownian
/// paths, so a convergence study compares one path at several steps.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SdeGrid {
    pub step: f64,
    #[serde(default)]
    pub refinement: u32,
}

impl SdeGrid {
    pub fn new(step: f64, refinement: u32) -> Result<Self> {
        if !(step.is_finite() && step > 0.0) {
            return Err(MantraError::Validation(format!(
                "the process-noise grid's step must be positive and finite, got {step}"
            )));
        }
        if refinement > SDE_GRID_MAX_REFINEMENT {
            return Err(MantraError::Validation(format!(
                "the process-noise grid's refinement is at most {SDE_GRID_MAX_REFINEMENT} (the \
Brownian tree's cell prefix), got {refinement}"
            )));
        }
        Ok(Self { step, refinement })
    }

    /// The scheme's step, `h / 2^L`.
    pub fn solver_step(&self) -> f64 {
        self.step / (1u64 << self.refinement) as f64
    }
}

/// How the expected information of the Kalman innovation law is computed (issue #22). Both are
/// exact and compute the same matrix, the Fisher information of one Gaussian law of the records,
/// so the choice is runtime policy, like a gradient backend; tests hold the two to each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum KalmanInformationRoute {
    /// The sensitivity filter: the innovations' derivatives carried as random states beside the
    /// filter, their mean and covariance propagated exactly; `O(records)` per subject. Default.
    #[default]
    SensitivityFilter,
    /// The joint covariance of the records and its derivatives, `J' S^-1 J + 1/2 tr(S^-1 dS S^-1
    /// dS)`; `O(records^3)` per subject. Declared.
    JointCovariance,
}

impl KalmanInformationRoute {
    pub fn is_default(&self) -> bool {
        *self == Self::SensitivityFilter
    }
}

/// How a stochastic differential equation's integral is read.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema, PartialOrd, Ord,
)]
#[serde(rename_all = "snake_case")]
pub enum StochasticInterpretation {
    #[default]
    Ito,
    /// Accepted only where the diffusion is proved free of the state, where it is the Ito process.
    Stratonovich,
}

impl StochasticInterpretation {
    pub fn is_ito(&self) -> bool {
        *self == Self::Ito
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Ito => "ito",
            Self::Stratonovich => "stratonovich",
        }
    }
}

/// One declared entry of the diffusion matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffusionEntry {
    /// The state, as a position in the component's declared compartments.
    pub state: usize,
    /// The driver, as a position in [`CompiledProcessNoise::drivers`].
    pub driver: usize,
    pub expression: Expression,
}

/// Why a plan with process noise has no exact likelihood, as a code and a sentence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KalmanRefusal {
    pub code: String,
    pub message: String,
}

impl KalmanRefusal {
    fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.to_string(),
            message: message.into(),
        }
    }
}

/// What each endpoint of a Kalman-scored plan observes: `y = h' X + c + e`, `e ~ N(0, r)`.
#[derive(Debug, Clone, PartialEq)]
pub struct KalmanObservation {
    /// The endpoint, as a position in the plan's endpoints.
    pub endpoint: usize,
    /// The read-out proved linear in the state.
    pub readout: LinearReadout,
}

/// The exact law's compiled form.
#[derive(Debug, Clone, PartialEq)]
pub struct KalmanForm {
    pub observations: Vec<KalmanObservation>,
    /// Every observation coefficient lowered into one tape, in `(endpoint, state)` order.
    tape: GenericOdeTape,
    /// `(endpoint position in observations, state, tape output)` for each nonzero coefficient.
    coefficient_outputs: Vec<(usize, usize, usize)>,
}

/// Whether a plan with process noise is scored exactly, or every reason it is not.
#[derive(Debug, Clone, PartialEq)]
pub enum KalmanScoring {
    Exact(Box<KalmanForm>),
    Refused(Vec<KalmanRefusal>),
}

impl KalmanScoring {
    pub fn form(&self) -> Option<&KalmanForm> {
        match self {
            Self::Exact(form) => Some(form),
            Self::Refused(_) => None,
        }
    }

    pub fn refusals(&self) -> &[KalmanRefusal] {
        match self {
            Self::Exact(_) => &[],
            Self::Refused(reasons) => reasons,
        }
    }
}

/// A component's process noise as compilation resolved it.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledProcessNoise {
    pub drivers: Vec<SemanticId>,
    pub interpretation: StochasticInterpretation,
    /// The declared entries, in (state, driver) order.
    pub entries: Vec<DiffusionEntry>,
    /// The states the diffusion reads, directly or through a definition that does; empty for a
    /// constant diffusion (in the state).
    pub state_reads: Vec<SemanticId>,
    /// Whether the diffusion reads the event time, directly or through a definition.
    pub reads_time: bool,
    /// The number of the component's declared compartments (hidden quadratures excluded).
    pub states: usize,
    pub scoring: KalmanScoring,
    /// Each endpoint's declared measurement residual as compilation resolved it, by endpoint
    /// position, with its residual parameter ids in their layout order. The plan's endpoints
    /// carry the `kalman_innovation` sentinel instead.
    pub measurement: Vec<(ResidualError, Vec<SemanticId>)>,
    /// The diffusion entries lowered into one tape, one output per entry.
    tape: GenericOdeTape,
}

impl CompiledProcessNoise {
    /// What `inspect-model` shows (issue #22): the drivers, the interpretation, each declared
    /// diffusion entry by state and driver, what the diffusion reads, and whether the plan is
    /// scored by the exact Kalman law or every code refusing it.
    pub fn summary(&self, compartments: &[SemanticId]) -> serde_json::Value {
        serde_json::json!({
            "drivers": self.drivers.iter().map(|id| id.0.as_str()).collect::<Vec<_>>(),
            "interpretation": self.interpretation.name(),
            "entries": self
                .entries
                .iter()
                .map(|entry| serde_json::json!({
                    "state": compartments.get(entry.state).map(|id| id.0.as_str()),
                    "driver": self.drivers.get(entry.driver).map(|id| id.0.as_str()),
                }))
                .collect::<Vec<_>>(),
            "constant_in_state": self.constant_in_state(),
            "state_reads": self.state_reads.iter().map(|id| id.0.as_str()).collect::<Vec<_>>(),
            "reads_time": self.reads_time,
            "scoring": match &self.scoring {
                KalmanScoring::Exact(_) => serde_json::json!({"law": "kalman_innovation"}),
                KalmanScoring::Refused(reasons) => serde_json::json!({"refused": reasons}),
            },
        })
    }

    /// Whether the diffusion is constant in the state (its value may still depend on parameters).
    pub fn constant_in_state(&self) -> bool {
        self.state_reads.is_empty()
    }

    /// `G` (states by drivers) at `fixed`, `random` and `state`, on the carrier `T`; an entry not
    /// declared is an exact zero. `state` may be empty for a diffusion that reads none.
    pub fn diffusion_forward<T: DualNumber>(
        &self,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        state: &BTreeMap<SemanticId, T>,
        scratch: &mut Vec<T>,
    ) -> Result<Vec<Vec<T>>> {
        let (values, dimension) = tape_outputs(&self.tape, fixed, random, state, scratch)?;
        let mut matrix = vec![vec![T::constant(0.0, dimension); self.drivers.len()]; self.states];
        for (entry, value) in self.entries.iter().zip(values) {
            matrix[entry.state][entry.driver] = value;
        }
        Ok(matrix)
    }

    /// The observation coefficients `h` of every Kalman-scored endpoint (by position in
    /// [`KalmanForm::observations`]), states wide, at `fixed` and `random`. An error for a plan
    /// whose scoring is refused.
    pub fn observation_forward<T: DualNumber>(
        &self,
        fixed: &BTreeMap<SemanticId, T>,
        random: &BTreeMap<SemanticId, T>,
        scratch: &mut Vec<T>,
    ) -> Result<Vec<Vec<T>>> {
        let form = self.require_exact("the Kalman observation coefficients")?;
        let no_state = BTreeMap::new();
        let (values, dimension) = tape_outputs(&form.tape, fixed, random, &no_state, scratch)?;
        let mut rows =
            vec![vec![T::constant(0.0, dimension); self.states]; form.observations.len()];
        for &(row, state, output) in &form.coefficient_outputs {
            rows[row][state] = values[output].clone();
        }
        Ok(rows)
    }

    /// The exact form, or the plan's refusal naming `consumer` and every reason.
    pub fn require_exact(&self, consumer: &str) -> Result<&KalmanForm> {
        match &self.scoring {
            KalmanScoring::Exact(form) => Ok(form),
            KalmanScoring::Refused(reasons) => Err(MantraError::Unsupported(format!(
                "{consumer} needs the exact Kalman innovation law (issue #22), and this plan's \
process noise has none: {}. Its trajectories can still be simulated by Euler-Maruyama",
                reasons
                    .iter()
                    .map(|reason| format!("{} ({})", reason.message, reason.code))
                    .collect::<Vec<_>>()
                    .join("; ")
            ))),
        }
    }

    /// Endpoint `endpoint`'s measurement residual with its parameters at `value`.
    pub fn measurement_residual(
        &self,
        endpoint: usize,
        value: impl Fn(&SemanticId) -> Option<f64>,
    ) -> Result<ResidualError> {
        let (template, ids) = self.measurement.get(endpoint).ok_or_else(|| {
            MantraError::Validation(format!(
                "endpoint {endpoint} has no measurement residual in the process noise"
            ))
        })?;
        let values: Vec<f64> = ids
            .iter()
            .map(|id| {
                value(id).ok_or_else(|| {
                    MantraError::Validation(format!("unknown residual parameter {}", id.0))
                })
            })
            .collect::<Result<_>>()?;
        Ok(match (template, values.as_slice()) {
            (ResidualError::Additive { .. }, [a]) => ResidualError::Additive { sigma_add: *a },
            (ResidualError::Proportional { .. }, [p]) => {
                ResidualError::Proportional { sigma_prop: *p }
            }
            (ResidualError::Combined { .. }, [a, p]) => ResidualError::Combined {
                sigma_add: *a,
                sigma_prop: *p,
            },
            (ResidualError::Power { .. }, [p, power]) => ResidualError::Power {
                sigma_prop: *p,
                power: *power,
            },
            (ResidualError::CombinedSd { .. }, [a, p]) => ResidualError::CombinedSd {
                sigma_add: *a,
                sigma_prop: *p,
            },
            (ResidualError::LogNormal { .. }, [s]) => ResidualError::LogNormal { sigma_log: *s },
            (ResidualError::Custom(custom), _) => {
                let mut custom = custom.clone();
                custom.parameter_values = values;
                ResidualError::Custom(custom)
            }
            (other, _) => {
                return Err(MantraError::Validation(format!(
                    "measurement residual {other:?} does not take {} parameters",
                    values.len()
                )))
            }
        })
    }
}

/// The values of `tape`'s outputs at the leaves, and the carrier's dimension.
fn tape_outputs<T: DualNumber>(
    tape: &GenericOdeTape,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    state: &BTreeMap<SemanticId, T>,
    scratch: &mut Vec<T>,
) -> Result<(Vec<T>, usize)> {
    let dimension = fixed
        .values()
        .next()
        .or_else(|| random.values().next())
        .or_else(|| state.values().next())
        .map_or(0, |value| value.dimension());
    let op_count = tape.ops.len();
    if scratch.len() != op_count {
        *scratch = vec![T::constant(0.0, dimension); op_count];
    }
    execute_tape_ops_in_range(
        &tape.ops,
        &tape.select_branch_starts,
        0..op_count,
        None,
        dimension,
        TapeLeaves::Maps {
            fixed,
            random,
            state,
        },
        scratch,
        &mut run_every_op,
    )?;
    Ok((
        tape.output_slot
            .iter()
            .map(|&slot| scratch[slot].clone())
            .collect(),
        dimension,
    ))
}

/// What the component around the process noise is, as `compile` reads it.
pub(crate) struct Context<'a> {
    pub model: &'a ScientificModel,
    pub component: &'a SemanticId,
    /// The declared compartments (hidden quadratures excluded).
    pub compartments: &'a [SemanticId],
    pub definitions: &'a BTreeMap<SemanticId, &'a Expression>,
    pub event_scoped: &'a BTreeSet<SemanticId>,
    pub affine_state: &'a AffineStateAnalysis,
    pub outputs: &'a [CompiledOutput],
    /// Why the component is kept on the integrator although affine, where it is.
    pub kept_on_integrator: Option<&'a str>,
    pub transit_dosed: bool,
    pub clock_switches: bool,
}

/// Resolves a component's declared process noise: the drivers, the diffusion entries and their
/// tape, the state- and time-dependence, the interpretation, and whether the plan is scored
/// exactly. A malformed declaration is an error; a plan the exact law does not reach is not
/// (its reasons are kept in [`KalmanScoring::Refused`]).
pub(crate) fn compile(
    declared: &ProcessNoise,
    context: &Context<'_>,
) -> Result<CompiledProcessNoise> {
    let component = &context.component.0;
    if context.model.components.len() != 1 {
        return Err(MantraError::Unsupported(
            "process noise is declared on the plan's one structural component".into(),
        ));
    }
    // A processed value's window and its reference regimen are solved deterministically; beside
    // process noise they would read another process than the records'.
    if !context.model.processed_values.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "generic_ode `{component}` declares process_noise beside processed values, which are \
solved on the deterministic flow (issue #22, slice 1)"
        )));
    }
    if declared.drivers.is_empty() {
        return Err(MantraError::Validation(format!(
            "generic_ode `{component}` declares process_noise with no driver; omit process_noise \
for a deterministic model"
        )));
    }
    let mut drivers = BTreeSet::new();
    for driver in &declared.drivers {
        if !drivers.insert(driver) {
            return Err(MantraError::Validation(format!(
                "process_noise of `{component}` declares the driver `{}` twice",
                driver.0
            )));
        }
    }
    let mut entries = Vec::new();
    let mut used = BTreeSet::new();
    for (state, row) in &declared.diffusion {
        let state_index = context
            .compartments
            .iter()
            .position(|id| id == state)
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "process_noise of `{component}` declares diffusion on `{}`, which is not one of \
its compartments",
                    state.0
                ))
            })?;
        for (driver, expression) in row {
            let driver_index = declared
                .drivers
                .iter()
                .position(|id| id == driver)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "process_noise of `{component}` reads the driver `{}` on `{}`, which its \
`drivers` do not declare",
                        driver.0, state.0
                    ))
                })?;
            for op in ["omega", "sigma"] {
                if json_has_op(expression, op) {
                    return Err(MantraError::Unsupported(format!(
                        "the diffusion of `{}` by `{}` reads an `{op}` leaf, which a diffusion \
entry does not support (issue #22, slice 1)",
                        state.0, driver.0
                    )));
                }
            }
            used.insert(driver_index);
            entries.push(DiffusionEntry {
                state: state_index,
                driver: driver_index,
                expression: expression.clone(),
            });
        }
    }
    if entries.is_empty() {
        return Err(MantraError::Validation(format!(
            "process_noise of `{component}` declares no diffusion entry; omit process_noise for a \
deterministic model"
        )));
    }
    if let Some(unused) = (0..declared.drivers.len()).find(|index| !used.contains(index)) {
        return Err(MantraError::Validation(format!(
            "process_noise of `{component}` declares the driver `{}`, which drives no state",
            declared.drivers[unused].0
        )));
    }

    // State and time dependence, directly or through the definitions an entry reads.
    let dynamics_scoped = crate::dynamics_scoped_parameter_ids(context.definitions);
    let time_scoped = crate::time_scoped_parameter_ids(context.definitions);
    let mut state_reads = BTreeSet::new();
    let mut reads_time = false;
    for entry in &entries {
        for id in expression_leaf_ids(&entry.expression, "state") {
            state_reads.insert(id);
        }
        for parameter in expression_leaf_ids(&entry.expression, "individual") {
            if time_scoped.contains(&parameter) {
                reads_time = true;
            }
            if dynamics_scoped.contains(&parameter) || context.event_scoped.contains(&parameter) {
                state_reads.insert(parameter);
            }
        }
        reads_time |= crate::expression_reads_time(&entry.expression);
    }
    if declared.interpretation == StochasticInterpretation::Stratonovich && !state_reads.is_empty()
    {
        return Err(MantraError::Unsupported(format!(
            "process_noise of `{component}` is declared `stratonovich` with a diffusion that \
reads the state ({}): only a diffusion proved free of the state, where the Stratonovich and Ito \
processes are the same, is accepted (issue #22); declare it `ito` or make the diffusion constant \
in the state",
            state_reads
                .iter()
                .map(|id| format!("`{}`", id.0))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    let expressions: Vec<Expression> = entries.iter().map(|e| e.expression.clone()).collect();
    let tape = build_generic_ode_tape(&expressions, context.definitions)?;

    let scoring = scoring(context, &state_reads, reads_time)?;
    Ok(CompiledProcessNoise {
        drivers: declared.drivers.clone(),
        interpretation: declared.interpretation,
        entries,
        state_reads: state_reads.into_iter().collect(),
        reads_time,
        states: context.compartments.len(),
        scoring,
        measurement: Vec::new(),
        tape,
    })
}

/// Whether `expression` holds an `op` node anywhere.
fn json_has_op(expression: &Expression, op: &str) -> bool {
    serde_json::to_value(expression)
        .map(|value| crate::json_has_op(&value, op))
        .unwrap_or(false)
}

/// Decides whether the exact Kalman law reaches the plan.
fn scoring(
    context: &Context<'_>,
    state_reads: &BTreeSet<SemanticId>,
    reads_time: bool,
) -> Result<KalmanScoring> {
    let model = context.model;
    let mut refusals = Vec::new();
    match context.affine_state {
        AffineStateAnalysis::Affine(_) => {}
        AffineStateAnalysis::NotAffine(reasons) => refusals.push(KalmanRefusal::new(
            "drift_not_affine",
            format!(
                "the drift is not proved affine in the state ({})",
                reasons
                    .iter()
                    .map(|reason| reason.message())
                    .collect::<Vec<_>>()
                    .join("; ")
            ),
        )),
    }
    if !state_reads.is_empty() {
        refusals.push(KalmanRefusal::new(
            "state_dependent_diffusion",
            format!(
                "the diffusion reads the state ({}), so the transition law is not Gaussian",
                state_reads
                    .iter()
                    .map(|id| format!("`{}`", id.0))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    }
    if reads_time {
        refusals.push(KalmanRefusal::new(
            "time_dependent_diffusion",
            "the diffusion reads the event time, so the process covariance is not constant \
between events",
        ));
    }
    if let Some(reason) = context.kept_on_integrator {
        refusals.push(KalmanRefusal::new(
            "kept_on_integrator",
            format!("the component is integrated, not propagated in closed form: {reason}"),
        ));
    }
    if context.transit_dosed {
        refusals.push(KalmanRefusal::new(
            "transit_input",
            "a transit input forces the state continuously between events",
        ));
    }
    if context.clock_switches {
        refusals.push(KalmanRefusal::new(
            "clock_switch",
            "the dynamics switch at a clock instant",
        ));
    }
    if !model.model_events.is_empty() {
        refusals.push(KalmanRefusal::new(
            "model_events",
            "the model declares model-triggered events, which the filter has no form for",
        ));
    }
    if !model.hidden_markov_chains.is_empty() {
        refusals.push(KalmanRefusal::new(
            "hidden_chain",
            "the model declares a shared hidden chain",
        ));
    }
    if model.population_mixture.is_some() {
        refusals.push(KalmanRefusal::new(
            "population_mixture",
            "the model declares a population mixture",
        ));
    }
    let scaled: BTreeSet<&SemanticId> = model.residual_effects.iter().map(|b| &b.scale).collect();
    let mut observations = Vec::new();
    for (position, endpoint) in model.endpoints.iter().enumerate() {
        let readout = match &endpoint.prediction {
            PredictionSource::Compartment { id } => {
                let index = context.compartments.iter().position(|c| c == id);
                match index {
                    Some(index) => {
                        let mut coefficients = vec![None; context.compartments.len()];
                        coefficients[index] = Some(Expression::Constant { value: 1.0 });
                        Ok(LinearReadout {
                            coefficients,
                            constant: None,
                        })
                    }
                    None => Err(format!("it observes `{}`, which is not a state", id.0)),
                }
            }
            PredictionSource::Output { id } => match context.outputs.iter().find(|o| o.id == *id) {
                Some(output) => linear_readout(
                    context.compartments,
                    &output.expression,
                    context.definitions,
                    context.event_scoped,
                )
                .map_err(|reason| {
                    format!(
                        "its output `{}` is not proved linear in the state ({})",
                        id.0,
                        crate::NotAffine {
                            compartment: None,
                            reason
                        }
                        .message()
                    )
                }),
                None => Err(format!("it observes the undeclared output `{}`", id.0)),
            },
            PredictionSource::CentralConcentration => {
                Err("it observes a closed-form kernel's concentration".to_string())
            }
        };
        match readout {
            Ok(readout) => observations.push(KalmanObservation {
                endpoint: position,
                readout,
            }),
            Err(reason) => refusals.push(KalmanRefusal::new(
                "endpoint_readout",
                format!("endpoint `{}`: {reason}", endpoint.id.0),
            )),
        }
        match &endpoint.likelihood {
            ObservationLikelihood::AdditiveNormal { sigma_add } => {
                if scaled.contains(sigma_add) {
                    refusals.push(KalmanRefusal::new(
                        "residual_effect",
                        format!(
                            "endpoint `{}`'s measurement SD `{}` carries a residual effect",
                            endpoint.id.0, sigma_add.0
                        ),
                    ));
                }
            }
            other => refusals.push(KalmanRefusal::new(
                "endpoint_likelihood",
                format!(
                    "endpoint `{}` declares a `{}` likelihood; the exact law needs \
`additive_normal` measurement error",
                    endpoint.id.0,
                    crate::likelihood_kind_name(other)
                ),
            )),
        }
    }
    if !refusals.is_empty() {
        return Ok(KalmanScoring::Refused(refusals));
    }
    let mut lowered = Vec::new();
    let mut coefficient_outputs = Vec::new();
    for (row, observation) in observations.iter().enumerate() {
        for (state, coefficient) in observation.readout.coefficients.iter().enumerate() {
            if let Some(coefficient) = coefficient {
                lowered.push(coefficient.clone());
                coefficient_outputs.push((row, state, lowered.len() - 1));
            }
        }
    }
    let tape = build_generic_ode_tape(&lowered, context.definitions)?;
    Ok(KalmanScoring::Exact(Box::new(KalmanForm {
        observations,
        tape,
        coefficient_outputs,
    })))
}

/// Replaces every endpoint's residual of a plan with process noise by the `kalman_innovation`
/// sentinel, keeping its residual parameter layout, and records the measurement residual it
/// declared. A no-op for a plan without process noise.
pub(crate) fn rewrite_endpoints(
    process_noise: Option<&mut CompiledProcessNoise>,
    model: &ScientificModel,
    endpoints: &mut [CompiledEndpoint],
) {
    let Some(process_noise) = process_noise else {
        return;
    };
    // The law's expected information is exact where the law exists (`ExactSubjectLaw`); a plan
    // whose scoring is refused has neither.
    let expected_information = match process_noise.scoring {
        KalmanScoring::Exact(_) => ExpectedInformationSupport::ExactSubjectLaw,
        KalmanScoring::Refused(_) => ExpectedInformationSupport::Unsupported(
            "its process noise has no exact Kalman innovation law (issue #22), so its records \
have no scoring law and no expected information",
        ),
    };
    process_noise.measurement = endpoints
        .iter_mut()
        .zip(&model.endpoints)
        .map(|(compiled, authored)| {
            let ids = crate::likelihood_residual_parameter_ids(&authored.likelihood);
            let values: Vec<f64> = match &compiled.residual {
                ResidualError::Custom(custom) => custom.parameter_values.clone(),
                other => (0..ids.len()).map(|i| other.scale_value(i)).collect(),
            };
            let template = std::mem::replace(
                &mut compiled.residual,
                ResidualError::Custom(Box::new(sentinel(
                    ids.clone(),
                    values,
                    expected_information,
                ))),
            );
            (template, ids)
        })
        .collect();
}

/// The `kalman_innovation` sentinel: a record of a plan with process noise is scored only by the
/// subject-level law, so its own density is an expression that cannot be evaluated.
fn sentinel(
    parameter_ids: Vec<SemanticId>,
    parameter_values: Vec<f64>,
    expected_information: ExpectedInformationSupport,
) -> CompiledCustomLikelihood {
    CompiledCustomLikelihood {
        declared_support: Default::default(),
        family: LikelihoodFamily::KalmanInnovation,
        expected_information,
        parameter_ids,
        parameter_values,
        observed_nll: Expression::Log {
            arg: Box::new(Expression::Constant { value: -1.0 }),
        },
        censored_nll: None,
        right_censored_nll: None,
        interval_censored_nll: None,
        fisher_weight: None,
        expected_observation: None,
        bindings: None,
        mixed: None,
        observed_lag: None,
        hidden_markov: None,
        aggregate: None,
        geometric: None,
    }
}
