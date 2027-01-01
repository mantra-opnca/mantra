//! Euler-Maruyama simulation of a plan with process noise (issue #22, the SDE slice).
//!
//! `dX = (f(X) + u(t)) dt + G(X) dW`: `f` is the `generic_ode` right-hand side, `u` the inflow of
//! the subject's running infusions, `G` the declared diffusion and `W` the declared Wiener
//! drivers. Every driver is a virtual Brownian tree keyed `(seed, run, replicate, subject,
//! driver, cell)`: cell `k` of the declared base step `h` draws its increment and the midpoints of
//! its first twelve bridge levels from its own stream, deeper levels and off-node times from
//! streams keyed by the node or the time's bits. `W(t)` is a function of `t` alone, so the path
//! does not depend on which records the subject has:
//!
//! - the path's nodes are the grid `k h + j h / 2^L` (the declared refinement `L`) and the
//!   subject's dose actions, never a record's time;
//! - a record off a node is read by a branch step from the last node at or before it, which
//!   nothing after it reads.
//!
//! Inserting an observation-only record therefore leaves every other record's value unchanged to
//! the bit, and a subject's draws do not depend on the thread that runs it.
//!
//! A record's measurement value is drawn from the endpoint's declared residual (the package's
//! `likelihood`, kept by the compiler beside the Kalman sentinel) on a stream keyed by the
//! endpoint, the record's time and its occurrence there, so it too is independent of other
//! records.
//!
//! A subject whose diffusion is constant and zero at its parameters is not stepped: its records
//! are the deterministic prediction (the plan's own kernel, the exact law at zero noise), and the
//! subject is named in the provenance (`zero_diffusion`). Euler-Maruyama is never substituted for
//! the solver where there is no noise.
//!
//! The scheme has strong order 1 for constant (additive) diffusion and 1/2 otherwise; its bias is
//! the grid's, which the provenance records and a caller refines (`refinement`).

use std::collections::BTreeMap;

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_model::{
    DualNumber, ExecutableModelPlan, FirstOrderFixed, ResidualError, RuntimePolicy, SemanticId,
};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rng::KeyedRng;
use crate::simulate::{
    sample_eta, sample_observation_noise_at, SimulatedRecord, SimulationConfig, SimulationFailure,
    SimulationProvenance, SimulationReport, SIMULATION_REPORT_SCHEMA,
};
use crate::{Prediction, PredictionRecordState};

pub use mantra_model::process_noise::SdeGrid;

/// Bridge levels whose midpoints come from the cell's own stream, in breadth-first order. The
/// deepest refinement a grid may declare.
pub const PREFIX_DEPTH: u32 = mantra_model::process_noise::SDE_GRID_MAX_REFINEMENT;
/// Deepest tree level; below it a time gets one bridge draw of its own.
const TREE_DEPTH: u32 = 40;
/// The stream family's version: a change to the tree's draws is a new version.
pub const BROWNIAN_TREE: &str = "virtual_brownian_tree/v0";

/// The time of `grid`'s node `s` from the state start: `k h + h (j / 2^L)` with `s = k 2^L + j`,
/// the expression the tree's bisection reaches the node by, so the two agree to the bit.
fn grid_node(grid: &SdeGrid, s: u64) -> f64 {
    let per = 1u64 << grid.refinement;
    let (k, j) = (s / per, s % per);
    let t_k = k as f64 * grid.step;
    if j == 0 {
        return t_k;
    }
    // The reduced dyadic fraction j / 2^L = (2i + 1) / 2^l, exact in f64.
    let level = grid.refinement - j.trailing_zeros();
    let odd = j >> j.trailing_zeros();
    t_k + grid.step * (odd as f64 / (1u64 << level) as f64)
}

/// What a simulation with process noise recorded about its scheme.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SdeSimulationProvenance {
    /// `euler_maruyama`.
    pub scheme: String,
    /// The Wiener streams' family ([`BROWNIAN_TREE`]).
    pub brownian: String,
    pub grid: SdeGrid,
    /// `h / 2^L`.
    pub solver_step: f64,
    /// The package's declared interpretation (`ito`, or `stratonovich` at a diffusion constant in
    /// the state, where the two are the same process).
    pub interpretation: String,
    pub drivers: Vec<SemanticId>,
    /// The `(replicate, subject)` pairs whose diffusion was zero at their parameters: their
    /// records are the deterministic prediction, never an Euler-Maruyama path.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zero_diffusion: Vec<(usize, String)>,
}

/// One driver's virtual Brownian tree.
struct Driver<'a> {
    seed: u64,
    run_id: Option<&'a str>,
    replicate: usize,
    subject: &'a str,
    name: &'a str,
    h: f64,
    cells: Vec<(KeyedRng, Vec<f64>)>,
    /// `W(k h)`.
    base: Vec<f64>,
}

fn bridge_mid(wa: f64, wb: f64, width: f64, z: f64) -> f64 {
    0.5 * (wa + wb) + (0.25 * width).sqrt() * z
}

impl<'a> Driver<'a> {
    fn purpose(&self, cell: usize) -> String {
        format!("sde-wiener/v0/driver={}/cell={cell}", self.name)
    }

    fn stream(&self, purpose: &str) -> KeyedRng {
        KeyedRng::new(
            self.seed,
            self.run_id,
            self.replicate,
            self.subject,
            purpose,
        )
    }

    /// The cell's `j`-th standard normal (0: the increment; `2^(l-1) + i`: the midpoint of
    /// interval `i` of level `l - 1`).
    fn normal(&mut self, cell: usize, j: usize) -> f64 {
        let (stream, draws) = &mut self.cells[cell];
        while draws.len() <= j {
            draws.push(stream.sample_standard_normal());
        }
        draws[j]
    }

    fn ensure(&mut self, cell: usize) {
        while self.cells.len() <= cell {
            let k = self.cells.len();
            let stream = self.stream(&self.purpose(k));
            self.cells.push((stream, Vec::new()));
            let z = self.normal(k, 0);
            let next = self.base[k] + self.h.sqrt() * z;
            self.base.push(next);
        }
    }

    /// `W(tau)` for any `tau >= 0`, a function of `tau` alone.
    fn at(&mut self, tau: f64) -> f64 {
        let h = self.h;
        let k = (tau / h).floor() as usize;
        self.ensure(k);
        let t_k = k as f64 * h;
        if tau == t_k {
            return self.base[k];
        }
        let purpose = self.purpose(k);
        let (mut a_t, mut b_t) = (t_k, (k + 1) as f64 * h);
        let (mut wa, mut wb) = (self.base[k], self.base[k + 1]);
        let mut index: u64 = 0;
        for l in 1..=TREE_DEPTH {
            let parents = 1u64 << (l - 1);
            let width = h / parents as f64;
            let mid_t = t_k + h * ((2 * index + 1) as f64 / (1u64 << l) as f64);
            let z = if l <= PREFIX_DEPTH {
                self.normal(k, (parents + index) as usize)
            } else {
                self.stream(&format!("{purpose}/node={l}:{index}"))
                    .sample_standard_normal()
            };
            let wm = bridge_mid(wa, wb, width, z);
            if tau == mid_t {
                return wm;
            }
            if tau < mid_t {
                b_t = mid_t;
                wb = wm;
                index *= 2;
            } else {
                a_t = mid_t;
                wa = wm;
                index = 2 * index + 1;
            }
        }
        let z = self
            .stream(&format!("{purpose}/time={:016x}", tau.to_bits()))
            .sample_standard_normal();
        let span = b_t - a_t;
        wa + (tau - a_t) / span * (wb - wa) + ((tau - a_t) * (b_t - tau) / span).sqrt() * z
    }
}

type Value = FirstOrderFixed<0>;

/// Refuses, by name, a plan the simulator has no form for.
fn refuse_plan(model: &ExecutableModelPlan) -> Result<()> {
    let refuse = |what: &str| {
        Err(MantraError::Unsupported(format!(
            "the process-noise simulator (issue #22, slice 1) has no form for {what}"
        )))
    };
    crate::reject_occasion_level_random_effects(model, "the process-noise simulator")?;
    crate::reject_group_level_random_effects(model, "the process-noise simulator")?;
    crate::reject_frem_covariate_density(model, "the process-noise simulator")?;
    if model.population_mixture.is_some() {
        return refuse("a population mixture");
    }
    if !model.model_events.is_empty() {
        return refuse("model-triggered events (issue #194)");
    }
    if model.resolves_doses_at_execution() {
        return refuse("doses whose values the model resolves at execution (dose_values)");
    }
    if model.reads_time || !model.clocks.is_empty() {
        return refuse("an endpoint or clock that reads time");
    }
    if model.uses_observed_lag() {
        return refuse("an observed-lag measurement");
    }
    if !model.residual_effect_bindings.is_empty() {
        return refuse("a residual effect binding");
    }
    if !model.iov_lumped.is_empty() {
        return refuse("a lumped occasion effect");
    }
    let ode = crate::ode::generic_ode_kernel(model)?;
    if matches!(
        ode.dosing,
        mantra_model::CompiledGenericOdeDosing::Transit { .. }
    ) {
        return refuse("a transit-dosed generic_ode");
    }
    if let Some((fixed, random, _)) = model.ode_tape_leaf_ids() {
        let time = mantra_model::time_leaf_synthetic_id();
        if fixed.contains(&time) || random.contains(&time) {
            return refuse("dynamics that read time");
        }
    }
    let process_noise = model.process_noise().expect("checked by the caller");
    if process_noise.reads_time {
        return refuse("a diffusion that reads time");
    }
    Ok(())
}

/// Refuses, by name, a subject the simulator has no form for.
fn refuse_subject(model: &ExecutableModelPlan, subject: &SubjectEvents) -> Result<()> {
    let start = subject.state_start();
    if subject.start_equilibration().is_some() {
        return Err(MantraError::Unsupported(format!(
            "subject {}: the process-noise simulator has no form for an equilibrated state start \
(issue #22, slice 1)",
            subject.subject.0
        )));
    }
    for record in &subject.events {
        if matches!(record.event, EventKind::Reset { .. }) {
            return Err(MantraError::Unsupported(format!(
                "subject {} has a reset at time {}: the process-noise simulator has no form for \
a reset (issue #22, slice 1)",
                subject.subject.0, record.time
            )));
        }
        if record.time < start {
            return Err(MantraError::Validation(format!(
                "subject {} has a record at time {} before its state start {start}",
                subject.subject.0, record.time
            )));
        }
    }
    if !crate::covariates::generic_ode_breakpoints(model, subject)?.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "subject {}: the process-noise simulator has no form for a series covariate the \
dynamics read (issue #22, slice 1)",
            subject.subject.0
        )));
    }
    Ok(())
}

/// The state at every record's source row along one Euler-Maruyama path.
struct Path<'a> {
    model: &'a ExecutableModelPlan,
    fixed: &'a BTreeMap<SemanticId, Value>,
    random: &'a BTreeMap<SemanticId, Value>,
    compartments: &'a [SemanticId],
    grid: SdeGrid,
    drivers: Vec<Driver<'a>>,
    /// `G`, when constant in the state.
    constant_diffusion: Option<Vec<Vec<f64>>>,
    x: Vec<f64>,
    tau: f64,
    w: Vec<f64>,
    inflow: Vec<f64>,
    /// The next grid node strictly after `tau`.
    next_node: u64,
    scratch: Vec<Value>,
    diffusion_scratch: Vec<Value>,
}

impl Path<'_> {
    fn state_map(&self, x: &[f64]) -> BTreeMap<SemanticId, Value> {
        self.compartments
            .iter()
            .zip(x)
            .map(|(id, value)| (id.clone(), Value::constant(*value, 0)))
            .collect()
    }

    /// `f(x) + u` and `G(x)` (states by drivers).
    fn coefficients(&mut self, x: &[f64]) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let state = self.state_map(x);
        self.model
            .ode_tape_forward(self.fixed, self.random, &state, &mut self.scratch)?;
        let mut drift = Vec::with_capacity(x.len());
        for (index, inflow) in self.inflow.iter().enumerate() {
            drift.push(
                self.model
                    .ode_tape_compartment(&self.scratch, index)?
                    .value()
                    + inflow,
            );
        }
        let diffusion = match &self.constant_diffusion {
            Some(g) => g.clone(),
            None => self
                .model
                .process_noise()
                .expect("checked by the caller")
                .diffusion_forward(self.fixed, self.random, &state, &mut self.diffusion_scratch)?
                .into_iter()
                .map(|row| row.iter().map(DualNumber::value).collect())
                .collect(),
        };
        Ok((drift, diffusion))
    }

    /// One Euler-Maruyama step from the path's point to `tau` (not a node of the path unless
    /// `commit`): `x + (tau - t) f + G (W(tau) - W(t))`.
    fn step(&mut self, tau: f64) -> Result<(Vec<f64>, Vec<f64>)> {
        let dt = tau - self.tau;
        let x = self.x.clone();
        let (drift, diffusion) = self.coefficients(&x)?;
        let w: Vec<f64> = self
            .drivers
            .iter_mut()
            .map(|driver| driver.at(tau))
            .collect();
        let next: Vec<f64> = x
            .iter()
            .zip(&drift)
            .zip(&diffusion)
            .map(|((x, f), g)| {
                let noise: f64 = g
                    .iter()
                    .zip(w.iter().zip(&self.w))
                    .map(|(g, (w, w0))| g * (w - w0))
                    .sum();
                x + dt * f + noise
            })
            .collect();
        if next.iter().any(|value| !value.is_finite()) {
            return Err(MantraError::Numerical(format!(
                "the Euler-Maruyama path left the finite numbers at time {tau} from the state \
start (step {}); refine the grid",
                self.grid.solver_step()
            )));
        }
        Ok((next, w))
    }

    /// Moves the path through every grid node at or before `tau`.
    fn advance_grid(&mut self, tau: f64) -> Result<()> {
        while grid_node(&self.grid, self.next_node) <= tau {
            let node = grid_node(&self.grid, self.next_node);
            if node > self.tau {
                let (x, w) = self.step(node)?;
                self.x = x;
                self.w = w;
                self.tau = node;
            }
            self.next_node += 1;
        }
        Ok(())
    }

    /// Makes `tau` a node of the path (a dose action's time).
    fn advance_to(&mut self, tau: f64) -> Result<()> {
        self.advance_grid(tau)?;
        if tau > self.tau {
            let (x, w) = self.step(tau)?;
            self.x = x;
            self.w = w;
            self.tau = tau;
        }
        Ok(())
    }

    /// The state at `tau`, a branch step from the path's last node that the path never reads.
    fn read(&mut self, tau: f64) -> Result<Vec<f64>> {
        self.advance_grid(tau)?;
        if tau == self.tau {
            return Ok(self.x.clone());
        }
        Ok(self.step(tau)?.0)
    }
}

/// The subject's states at each record (by source row) along one path.
#[allow(clippy::too_many_arguments)]
fn path_states(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    fixed: &BTreeMap<SemanticId, Value>,
    random: &BTreeMap<SemanticId, Value>,
    constant_diffusion: Option<Vec<Vec<f64>>>,
    grid: SdeGrid,
    config: &SimulationConfig,
    replicate: usize,
) -> Result<BTreeMap<usize, Vec<f64>>> {
    let ode = crate::ode::generic_ode_kernel(model)?;
    let process_noise = model.process_noise().expect("checked by the caller");
    let start = subject.state_start();
    let n = ode.compartments.len();
    let initial = model.initial_state_forward(fixed, random, 0, start)?;
    let mut x = vec![0.0; n];
    for (slot, value) in x.iter_mut().zip(initial) {
        if let Some(value) = value {
            *slot = value.value();
        }
    }
    let drivers = process_noise
        .drivers
        .iter()
        .map(|name| Driver {
            seed: config.seed,
            run_id: config.run_id.as_deref(),
            replicate,
            subject: &subject.subject.0,
            name: &name.0,
            h: grid.step,
            cells: Vec::new(),
            base: vec![0.0],
        })
        .collect::<Vec<_>>();
    let mut path = Path {
        model,
        fixed,
        random,
        compartments: &ode.compartments,
        grid,
        w: vec![0.0; drivers.len()],
        drivers,
        constant_diffusion,
        x,
        tau: 0.0,
        inflow: vec![0.0; n],
        next_node: 1,
        scratch: Vec::new(),
        diffusion_scratch: Vec::new(),
    };
    let lowered = mantra_data::lower_doses_for_execution(subject)?;
    let mut states = BTreeMap::new();
    for record in &lowered.events {
        let tau = record.time - start;
        match &record.event {
            EventKind::BolusDose { .. }
            | EventKind::ExtravascularDose { .. }
            | EventKind::InfusionStart { .. }
            | EventKind::InfusionStop { .. } => {
                path.advance_to(tau)?;
                match crate::ode::static_dose_effect(ode, &record.event)? {
                    Some(crate::ode::OdeDoseEffect::Jump { index, amount }) => {
                        path.x[index] += amount;
                    }
                    Some(crate::ode::OdeDoseEffect::InflowStart { index, rate }) => {
                        path.inflow[index] += rate;
                    }
                    Some(crate::ode::OdeDoseEffect::InflowStop { index, rate }) => {
                        crate::ode::stop_inflow(&mut path.inflow, index, rate)?;
                    }
                    Some(crate::ode::OdeDoseEffect::Transit { .. }) | None => {
                        return Err(MantraError::Unsupported(
                            "the process-noise simulator has no form for a transit dose".into(),
                        ))
                    }
                }
            }
            EventKind::StateStart { .. } | EventKind::CalendarOrigin { .. } => {}
            _ => {
                let state = path.read(tau)?;
                states.insert(record.source_row, state);
            }
        }
    }
    Ok(states)
}

/// One subject's records in one replicate.
fn simulate_subject(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
    grid: SdeGrid,
) -> Result<(Vec<SimulatedRecord>, bool)> {
    let bound;
    let model = match crate::covariates::bind_subject_covariates(model, subject)? {
        Some(plan) => {
            bound = plan;
            &bound
        }
        None => model,
    };
    refuse_subject(model, subject)?;
    let process_noise = model.process_noise().expect("checked by the caller");
    let eta = if config.with_random_effects && model.eta_dimension() > 0 {
        let mut stream = KeyedRng::new(
            config.seed,
            config.run_id.as_deref(),
            replicate,
            &subject.subject.0,
            "random_effects",
        );
        sample_eta(model.omega_lower()?, &mut stream)
    } else {
        vec![0.0; model.eta_dimension()]
    };
    // The deterministic records: their order, states and the prediction at zero noise.
    let template =
        crate::simulate_subject_predictions(model, subject, &eta, config.generic_ode_solver)?;
    let (fixed, random) = model.seed_value(&eta, None, None, None, &[]);
    let lower = |map: BTreeMap<SemanticId, mantra_model::ForwardValue>| {
        map.into_iter()
            .map(|(id, value)| (id, Value::constant(value.value, 0)))
            .collect::<BTreeMap<_, _>>()
    };
    let (fixed, random) = (lower(fixed), lower(random));
    let constant_diffusion = if process_noise.constant_in_state() {
        let g =
            process_noise.diffusion_forward(&fixed, &random, &BTreeMap::new(), &mut Vec::new())?;
        Some(
            g.into_iter()
                .map(|row| row.iter().map(DualNumber::value).collect::<Vec<f64>>())
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };
    let zero_diffusion = constant_diffusion
        .as_ref()
        .is_some_and(|g| g.iter().flatten().all(|entry| *entry == 0.0));
    let predictions: Vec<Prediction> = if zero_diffusion {
        template
    } else {
        let states = path_states(
            model,
            subject,
            &fixed,
            &random,
            constant_diffusion,
            grid,
            config,
            replicate,
        )?;
        template
            .into_iter()
            .map(|mut prediction| {
                let state = states.get(&prediction.source_row).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "subject {}: record row {} has no state on the path",
                        subject.subject.0, prediction.source_row
                    ))
                })?;
                let amounts: Vec<Value> = state
                    .iter()
                    .map(|value| Value::constant(*value, 0))
                    .collect();
                prediction.prediction = crate::ode::endpoint_prediction(
                    model,
                    prediction.endpoint,
                    &amounts,
                    &fixed,
                    &random,
                )?
                .value();
                Ok(prediction)
            })
            .collect::<Result<_>>()?
    };
    let records = measure(model, subject, replicate, config, predictions, &eta)?;
    Ok((records, zero_diffusion))
}

/// Draws each record's measurement from its endpoint's declared residual, on a stream keyed by
/// the endpoint, the record's time and its occurrence at that time.
fn measure(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
    predictions: Vec<Prediction>,
    eta: &[f64],
) -> Result<Vec<SimulatedRecord>> {
    let process_noise = model.process_noise().expect("checked by the caller");
    let values: BTreeMap<String, f64> = model.residual_parameter_values().into_iter().collect();
    let residuals: Vec<ResidualError> = (0..model.endpoints.len())
        .map(|endpoint| {
            process_noise.measurement_residual(endpoint, |id| values.get(&id.0).copied())
        })
        .collect::<Result<_>>()?;
    let mut occurrences: BTreeMap<(usize, u64), usize> = BTreeMap::new();
    let mut records = Vec::with_capacity(predictions.len());
    for prediction in predictions {
        let (simulated_observation, record_state) =
            match prediction.record_state {
                PredictionRecordState::Observed | PredictionRecordState::Censored => {
                    if config.with_residual_noise {
                        let occurrence = occurrences
                            .entry((prediction.endpoint, prediction.time.to_bits()))
                            .or_insert(0);
                        let mut stream = KeyedRng::new(
                            config.seed,
                            config.run_id.as_deref(),
                            replicate,
                            &subject.subject.0,
                            &format!(
                            "sde-measurement/v0/endpoint={}/time={:016x}/occurrence={occurrence}",
                            model.endpoints[prediction.endpoint].id.0,
                            prediction.time.to_bits()
                        ),
                        );
                        *occurrence += 1;
                        let value = sample_observation_noise_at(
                            &residuals[prediction.endpoint],
                            prediction.prediction,
                            &prediction.likelihood_record(),
                            &mut stream,
                        )?;
                        if crate::simulate::is_censored(prediction.censoring(), value) {
                            (Some(value), PredictionRecordState::Censored)
                        } else {
                            (Some(value), PredictionRecordState::Observed)
                        }
                    } else {
                        (Some(prediction.prediction), prediction.record_state)
                    }
                }
                PredictionRecordState::Aggregate => return Err(MantraError::Unsupported(
                    "the process-noise simulator has no form for an aggregate record (issue #22, \
slice 1)"
                        .into(),
                )),
                PredictionRecordState::Missing => (None, PredictionRecordState::Missing),
                PredictionRecordState::Excluded => (None, PredictionRecordState::Excluded),
            };
        records.push(SimulatedRecord {
            replicate,
            subject: subject.subject.clone(),
            time: prediction.time,
            source_row: prediction.source_row,
            endpoint: (model.endpoint_count() > 1)
                .then(|| model.model.endpoints[prediction.endpoint].id.clone()),
            prediction: prediction.prediction,
            simulated_observation,
            record_state,
            lloq: prediction.lloq,
            uloq: prediction.uloq,
            hidden_state: None,
            cause: None,
            eta: eta.to_vec(),
            mixture_class: None,
            grid: false,
        });
    }
    Ok(records)
}

/// Simulates every subject of every replicate of a plan with process noise by Euler-Maruyama on
/// the runtime policy's declared grid (`RuntimePolicy::sde_grid`, issue #22); a policy that
/// declares none is refused by name, never given a default step. The random effects are drawn on
/// the stochastic simulator's own `random_effects` stream, so a subject has the same random
/// effects here as there.
pub fn simulate_population(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<SimulationReport> {
    let process_noise = model.process_noise().ok_or_else(|| {
        MantraError::Validation(
            "the process-noise simulator needs a plan whose generic_ode declares process_noise"
                .into(),
        )
    })?;
    refuse_plan(model)?;
    if !config.grid_rows.is_empty() {
        return Err(MantraError::Unsupported(
            "a declared time grid on the process-noise simulator (issue #22, slice 1)".into(),
        ));
    }
    let grid = policy.sde_grid.ok_or_else(|| {
        MantraError::Validation(
            "simulating a plan with process noise needs a declared Euler-Maruyama grid \
(`RuntimePolicy::sde_grid`, `mantra simulate --sde-step`); none is chosen for it (issue #22)"
                .into(),
        )
    })?;
    let grid = SdeGrid::new(grid.step, grid.refinement)?;
    let mut ordered: Vec<&SubjectEvents> = population.subjects.iter().collect();
    ordered.sort_by(|left, right| left.subject.cmp(&right.subject));
    let replicates = config.replicates.max(1);
    let tasks: Vec<(usize, usize, &SubjectEvents)> = (0..replicates)
        .flat_map(|replicate| {
            ordered
                .iter()
                .enumerate()
                .map(move |(index, subject)| (replicate, index, *subject))
        })
        .collect();
    type Outcome = std::result::Result<(Vec<SimulatedRecord>, bool), SimulationFailure>;
    let run = || -> Vec<Outcome> {
        mantra_exec::map(
            crate::simulate::REPLICATE_SUBJECT,
            &tasks,
            |(replicate, _, subject)| {
                simulate_subject(model, subject, *replicate, config, grid).map_err(|error| {
                    SimulationFailure {
                        replicate: *replicate,
                        subject: subject.subject.clone(),
                        error_kind: crate::simulate::classify_simulation_error(&error),
                        message: error.to_string(),
                        eta: None,
                    }
                })
            },
        )
    };
    let outcomes = crate::prepared::region(&population.subjects, policy.num_threads, run)?;
    let capture = policy.capture_subject_failures || config.capture_failures;
    let mut records = Vec::new();
    let mut failures = Vec::new();
    let mut zero_diffusion = Vec::new();
    for ((replicate, _, subject), outcome) in tasks.iter().zip(outcomes) {
        match outcome {
            Ok((subject_records, zero)) => {
                if zero {
                    zero_diffusion.push((*replicate, subject.subject.0.clone()));
                }
                records.extend(subject_records);
            }
            Err(failure) if capture => failures.push(failure),
            Err(failure) => {
                return Err(MantraError::Numerical(format!(
                    "replicate {} subject {} failed simulation: {} (hint: pass \
--capture-failures to record it in the report)",
                    failure.replicate, failure.subject.0, failure.message
                )))
            }
        }
    }
    let simulation_failure = (records.is_empty() && !failures.is_empty())
        .then(|| format!("all {} simulation tasks failed", tasks.len()));
    let threads = policy
        .num_threads
        .unwrap_or_else(mantra_exec::current_threads);
    Ok(SimulationReport {
        frem: None,
        schema_version: SIMULATION_REPORT_SCHEMA.into(),
        model_id: model.model.id.clone(),
        model_hash: model_hash.into(),
        provenance: SimulationProvenance {
            sample_grid: None,
            fitted_estimates: None,
            event_processes: None,
            rng_algorithm: "ChaCha8".into(),
            seed: config.seed,
            replicates,
            with_random_effects: config.with_random_effects,
            with_residual_noise: config.with_residual_noise,
            execution: policy.execution.provenance(),
            threads,
            process_noise: Some(SdeSimulationProvenance {
                scheme: "euler_maruyama".into(),
                brownian: BROWNIAN_TREE.into(),
                grid,
                solver_step: grid.solver_step(),
                interpretation: process_noise.interpretation.name().into(),
                drivers: process_noise.drivers.clone(),
                zero_diffusion,
            }),
        },
        records,
        failures,
        simulation_failure,
        model_events: Vec::new(),
        segmentations: Vec::new(),
    })
}
