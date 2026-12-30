//! The periodic state a steady-state reset sets (issue #495,
//! `docs/reset-steady-state-conventions.md`, decisions 6 to 12).
//!
//! A reset with a `steady_state` regimen puts the subject in the state it would be in just before
//! the reset had one dose of the regimen been given at every `interval` for ever before it: the
//! fixed point `x* = P(x*)` of the map `P` that carries the state across one interval, with what
//! the implied doses put in during it. A regimen without an interval is a constant infusion, and
//! its state the root of the dynamics under that inflow.
//!
//! - **A linear system** (`one_compartment_linear`, `mammillary_linear` dosed into central or into
//!   first-order depots, `matrix_exponential`, a `generic_ode` compilation proved affine):
//!   `x* = (I - Phi)^-1 b`, `Phi` the interval's exponential and `b` the interval crossed from
//!   zero. Every operation is the carrier's, so every derivative order follows, a lag or a
//!   bioavailability the model supplies included.
//! - **A nonlinear `generic_ode`:** Newton's method on `x - P(x) = 0` in values, certified by its
//!   residual and by the spectral radius of `P_x` (at or above one, the implied doses do not
//!   settle there), then chord steps on the carrier. Those give the implicit derivatives,
//!   `(I - P_x) dx* = P_theta`, and never the derivative of Newton's iterations.
//!
//! What has no periodic state, and what a path cannot compute, is refused by name. Everything the
//! implied doses would read is evaluated once, at the reset: a covariate, clock or occasion effect
//! that varies in the subject needs the event's own `history: held_at_record`.

use std::collections::BTreeMap;

use mantra_data::{DoseAdministration, EventRecord, SubjectEvents};
use mantra_model::clocks::ClockInstant;
use mantra_model::{
    CompiledComponent, DoseRoute, DoseShape, DoseValueSource, DualNumber, ExecutableModelPlan,
    ForwardValue, SemanticId,
};
use mantra_types::equilibration::{RootMethod, StartEquilibration};
use mantra_types::steady_state::{
    running, SteadyStateHistory, SteadyStateMode, SteadyStateRegimen,
};
use mantra_types::{MantraError, Result};
use nalgebra::{DMatrix, DVector};

use crate::initial_state::InitialAmounts;
use crate::kernel_steps::matrix_exponential::{advance, expm_over, solve_system};
use crate::kernel_steps::Elapsed;
use crate::rodas4_jet::StageLinearSolve;

/// The relative tolerance one interval of a nonlinear system is crossed under, on every carrier.
const CROSSING_RTOL: f64 = 1e-10;

/// The part of the amount one implied dose delivers below which a state reads as zero: the
/// crossing's absolute tolerance is a hundredth of [`CROSSING_RTOL`] of it.
const AMOUNT_FLOOR: f64 = 1e-6;

/// The largest `|P(x) - x| / (|x| + floor)` a certified periodic state may have.
const RESIDUAL_TOLERANCE: f64 = 1e-8;

/// Intervals crossed from the declared initial state before Newton's method takes over.
const WARM_INTERVALS: usize = 3;

const NEWTON_STEPS: usize = 50;

/// Steps one interval's crossing may take.
const STEP_BUDGET: usize = 100_000;

/// Whether `record` is a steady-state reset, and its regimen.
pub(crate) fn regimen_of(record: &EventRecord) -> Option<&SteadyStateRegimen> {
    match &record.event {
        mantra_data::EventKind::Reset {
            steady_state: Some(regimen),
            ..
        } => Some(regimen),
        _ => None,
    }
}

/// Refuses a subject with a steady-state reset on a path that does not compute one.
pub(crate) fn refuse(subject: &SubjectEvents, path: &str) -> Result<()> {
    match subject
        .events
        .iter()
        .find(|record| regimen_of(record).is_some())
    {
        None => Ok(()),
        Some(record) => Err(MantraError::Unsupported(format!(
            "subject {}: {path} does not compute the periodic state of the steady-state reset on \
row {} at time {} (issue #495)",
            subject.subject.0, record.source_row, record.time
        ))),
    }
}

/// `instant` as the steady-state reset `record`, holding every series covariate's value there, or
/// `instant` itself where the record is no steady-state reset. Refuses a subject in which
/// something the implied doses would read varies, unless the record declares the hold.
pub(crate) fn at_record(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    record: &EventRecord,
    mut instant: ClockInstant,
) -> Result<ClockInstant> {
    let Some(regimen) = regimen_of(record) else {
        return Ok(instant);
    };
    let place = || {
        format!(
            "subject {}: the steady-state reset on row {} at time {}",
            subject.subject.0, record.source_row, record.time
        )
    };
    if model.dynamics_read_time() {
        return Err(MantraError::Unsupported(format!(
            "{} is refused where the dynamics read the event time: they have no periodic state \
(issue #495)",
            place()
        )));
    }
    if !model.model_events.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{} is refused beside model-triggered events: whether it cancels what they have \
pending is not declared (issue #495)",
            place()
        )));
    }
    if !model.model.processed_values.is_empty() {
        return Err(MantraError::Unsupported(format!(
            "{} is refused beside a processed value, whose windows would hold implied doses \
(issue #495)",
            place()
        )));
    }
    if !model.series_backed_categorical_covariates.is_empty()
        || !model.has_covariate_occurred_series.is_empty()
    {
        return Err(MantraError::Unsupported(format!(
            "{} is refused beside a categorical covariate read from a series (issue #495)",
            place()
        )));
    }
    let varies = [
        (
            !model.series_backed_covariates.is_empty(),
            "a covariate read from a series",
        ),
        (!model.clocks.is_empty(), "a clock"),
        (
            model.occasion_block.is_some()
                || model.period_block.is_some()
                || !model.iov_lumped.is_empty(),
            "an occasion effect",
        ),
    ]
    .into_iter()
    .find_map(|(present, what)| present.then_some(what));
    if let (Some(what), None) = (varies, regimen.history) {
        return Err(MantraError::Validation(format!(
            "{}: the model reads {what}, and the implied doses have no value of their own for it. \
Declare `\"history\": \"held_at_record\"` on the reset if the value at the reset held for all of \
them (issue #495, decision 12)",
            place()
        )));
    }
    if let Some(SteadyStateHistory::HeldAtRecord) = regimen.history {
        for breakpoint in
            crate::covariates::merged_series_breakpoints_with_smooth_resampling(model, subject)?
                .into_iter()
                .take_while(|breakpoint| breakpoint.time <= record.time)
        {
            if !breakpoint.stop_only {
                instant.slots.insert(breakpoint.id, breakpoint.value);
            }
        }
    }
    Ok(instant.with_steady_state(Some(regimen)))
}

/// The amount a compartment holds after a reset that evaluates to `amount` where it held
/// `current`: `amount` itself, or their sum for a steady-state reset in its `add` mode.
pub(crate) fn after_reset<T: DualNumber>(
    regimen: Option<&SteadyStateRegimen>,
    current: &T,
    amount: T,
) -> T {
    match regimen.map(|regimen| regimen.mode) {
        Some(SteadyStateMode::Add) => current.add(&amount),
        Some(SteadyStateMode::Replace) | None => amount,
    }
}

/// [`ExecutableModelPlan::initial_state_forward`], and the periodic state of an instant that is a
/// steady-state reset, on a loop that runs linear systems alone.
pub(crate) fn linear_baseline<T: DualNumber>(
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    dimension: usize,
    at: impl Into<ClockInstant>,
) -> Result<InitialAmounts<T>> {
    let mut at = at.into();
    let Some(regimen) = at.steady_state.take() else {
        return model.initial_state_forward(fixed, random, dimension, at);
    };
    let case = Case::new(model, fixed, random, dimension, at, &regimen)?;
    let Some(system) = case.linear_system()? else {
        return Err(MantraError::Unsupported(
            "a steady-state reset of a nonlinear system reached a loop that runs linear ones \
             (issue #495)"
                .into(),
        ));
    };
    Ok(case.linear(&system)?.into_iter().map(Some).collect())
}

/// [`linear_baseline`] at `seeds`, for a caller whose `ordinary` baseline makes its own.
pub(crate) fn with_seeds<T: DualNumber>(
    plan: &ExecutableModelPlan,
    at: ClockInstant,
    dimension: usize,
    seeds: impl FnOnce() -> Result<Seeds<T>>,
    ordinary: impl FnOnce(ClockInstant) -> Result<InitialAmounts<T>>,
) -> Result<InitialAmounts<T>> {
    if at.steady_state.is_none() {
        return ordinary(at);
    }
    let (fixed, random) = seeds()?;
    linear_baseline(plan, &fixed, &random, dimension, at)
}

/// The fixed-effect and random-effect maps a baseline is evaluated at.
type Seeds<T> = (BTreeMap<SemanticId, T>, BTreeMap<SemanticId, T>);

/// [`linear_baseline`] for every kernel: a nonlinear `generic_ode` is solved by Newton's method.
pub(crate) fn baseline<T: DualNumber + StageLinearSolve>(
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    dimension: usize,
    at: impl Into<ClockInstant>,
) -> Result<InitialAmounts<T>> {
    let mut at = at.into();
    let Some(regimen) = at.steady_state.take() else {
        return model.initial_state_forward(fixed, random, dimension, at);
    };
    let case = Case::new(model, fixed, random, dimension, at, &regimen)?;
    let state = match case.linear_system()? {
        Some(system) => case.linear(&system)?,
        None => case.nonlinear()?,
    };
    Ok(state.into_iter().map(Some).collect())
}

/// One implied dose, its quantities resolved.
struct ImpliedDose<T> {
    /// What it delivers at once, or its rate and duration.
    input: Input<T>,
    /// `None` for a dose with no lag; `moves` where the lag is the model's own.
    lag: Option<T>,
    lag_moves: bool,
}

enum Input<T> {
    Instantaneous(T),
    /// A rate held for a duration; `moves` where either is the model's own.
    Finite {
        rate: T,
        duration: T,
        moves: bool,
    },
    /// A rate that never stopped before the reset.
    Constant(T),
}

struct Linear<T> {
    /// Indexed `[to][from]`.
    rates: Vec<Vec<T>>,
    constant: Option<Vec<T>>,
}

/// One periodic state to find.
struct Case<'a, T> {
    model: &'a ExecutableModelPlan,
    fixed: BTreeMap<SemanticId, T>,
    random: &'a BTreeMap<SemanticId, T>,
    dimension: usize,
    regimen: &'a SteadyStateRegimen,
    dose: ImpliedDose<T>,
    /// The declared initial state, what a state the dynamics never change keeps.
    declared: Vec<T>,
}

impl<'a, T: DualNumber> Case<'a, T> {
    fn new(
        model: &'a ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, T>,
        random: &'a BTreeMap<SemanticId, T>,
        dimension: usize,
        at: ClockInstant,
        regimen: &'a SteadyStateRegimen,
    ) -> Result<Self> {
        let mut fixed = fixed.clone();
        model.extend_fixed_with_covariates(&mut fixed);
        for (id, value) in &at.slots {
            fixed.insert(id.clone(), T::constant(*value, dimension));
        }
        if model.reads_time {
            fixed.insert(
                mantra_model::time_leaf_synthetic_id(),
                T::constant(at.time, dimension),
            );
        }
        let dose = implied_dose(model, &fixed, random, dimension, regimen)?;
        let amounts = model.initial_state_forward(&fixed, random, dimension, at)?;
        let declared = (0..model.kernel.compartment_names().len())
            .map(|index| crate::initial_state::amount_or_zero(&amounts, index, dimension))
            .collect();
        Ok(Self {
            model,
            fixed,
            random,
            dimension,
            regimen,
            dose,
            declared,
        })
    }

    fn zero(&self) -> T {
        T::constant(0.0, self.dimension)
    }

    fn shape(&self) -> DoseShape {
        match (self.regimen.administration, &self.dose.input) {
            (DoseAdministration::Iv, Input::Instantaneous(_)) => DoseShape::IvBolus,
            (DoseAdministration::Iv, _) => DoseShape::IvInfusion,
            (DoseAdministration::Extravascular, Input::Instantaneous(_)) => {
                DoseShape::ExtravascularInstantaneous
            }
            (DoseAdministration::Extravascular, _) => DoseShape::ExtravascularFinite,
        }
    }

    /// The generator of the plan's component, `None` for a `generic_ode` not proved affine.
    fn linear_system(&self) -> Result<Option<Linear<T>>> {
        self.model.kernel.route_table().admit(self.shape())?;
        let unsupported = |kernel: &str| {
            Err(MantraError::Unsupported(format!(
                "a steady-state reset is not computed for {kernel} (issue #495): write the model \
as a generic_ode"
            )))
        };
        let zero = self.zero();
        match &self.model.kernel {
            CompiledComponent::OneCompartmentLinear(_) => {
                let values = self
                    .model
                    .individual_values_forward(&self.fixed, self.random)?;
                let k = values.clearance.divide(&values.volume);
                Ok(Some(Linear {
                    rates: match values.absorption_rate {
                        None => vec![vec![k.scale(-1.0)]],
                        Some(ka) => {
                            vec![vec![k.scale(-1.0), ka.clone()], vec![zero, ka.scale(-1.0)]]
                        }
                    },
                    constant: None,
                }))
            }
            CompiledComponent::MammillaryLinear(kernel) => {
                if kernel.dosing.absorption_model().is_some() {
                    return unsupported("a mammillary_linear with an absorption submodel");
                }
                let values = self
                    .model
                    .mammillary_values_forward(&self.fixed, self.random)?;
                let (clearance, volume, peripherals, depots, _) =
                    crate::mammillary::unpack(values, kernel);
                let disposition =
                    crate::mammillary::mammillary_rate_matrix(&clearance, &volume, &peripherals);
                let size = disposition.len();
                let n = size + depots.len();
                let mut rates = vec![vec![zero; n]; n];
                for (row, entries) in rates.iter_mut().zip(disposition) {
                    for (slot, entry) in row.iter_mut().zip(entries) {
                        *slot = entry;
                    }
                }
                for (depot, ka) in crate::mammillary::depot_rate_constants(&depots)?
                    .into_iter()
                    .enumerate()
                {
                    rates[size + depot][size + depot] = ka.scale(-1.0);
                    rates[0][size + depot] = ka;
                }
                Ok(Some(Linear {
                    rates,
                    constant: None,
                }))
            }
            CompiledComponent::MatrixExponential(_) => Ok(Some(Linear {
                rates: crate::matrix_exponential::rate_matrix(
                    self.model,
                    &self.fixed,
                    self.random,
                )?,
                constant: None,
            })),
            CompiledComponent::GenericOde(ode) => {
                if ode.affine_state.form().is_none() {
                    return Ok(None);
                }
                let (rates, constant) = self.model.generic_ode_affine_forward(
                    &self.fixed,
                    self.random,
                    &mut Vec::new(),
                )?;
                Ok(Some(Linear {
                    rates,
                    constant: Some(constant),
                }))
            }
            CompiledComponent::OneCompartmentMichaelisMenten(_) => {
                unsupported("the closed-form Michaelis-Menten kernel")
            }
            CompiledComponent::OneCompartmentZeroOrderElimination(_) => {
                unsupported("the closed-form zero-order elimination kernel")
            }
            CompiledComponent::TransitAbsorptionLinear(_) => {
                unsupported("a transit absorption kernel, whose doses are a history")
            }
        }
    }

    /// Where a unit of the implied dose goes: the share each compartment receives.
    fn landing(&self) -> Result<Vec<T>> {
        let shape = self.shape();
        let mut share = vec![self.zero(); self.declared.len()];
        let one = T::constant(1.0, self.dimension);
        match &self.model.kernel {
            CompiledComponent::OneCompartmentLinear(_) => {
                share[usize::from(is_extravascular(shape))] = one;
            }
            CompiledComponent::MammillaryLinear(kernel) => {
                if is_extravascular(shape) {
                    let values = self
                        .model
                        .mammillary_values_forward(&self.fixed, self.random)?;
                    let (_, _, peripherals, depots, _) = crate::mammillary::unpack(values, kernel);
                    let first = peripherals.len() + 1;
                    for (depot, fraction) in crate::mammillary::depot_shares(
                        &depots,
                        matches!(shape, DoseShape::ExtravascularFinite),
                        self.dimension,
                    )? {
                        share[first + depot] = fraction;
                    }
                } else {
                    share[0] = one;
                }
            }
            CompiledComponent::MatrixExponential(_) => {
                let (intravenous, extravascular) =
                    crate::matrix_exponential::dose_targets(self.model)?;
                share[if is_extravascular(shape) {
                    extravascular
                } else {
                    intravenous
                }] = one;
            }
            CompiledComponent::GenericOde(ode) => {
                let index = match shape {
                    DoseShape::IvInfusion | DoseShape::ExtravascularFinite => {
                        crate::ode::finite_dose_index(ode, self.regimen.administration)?
                    }
                    DoseShape::IvBolus | DoseShape::ExtravascularInstantaneous => {
                        crate::ode::instantaneous_index(ode, shape)?
                    }
                };
                share[index] = one;
            }
            CompiledComponent::OneCompartmentMichaelisMenten(_)
            | CompiledComponent::OneCompartmentZeroOrderElimination(_)
            | CompiledComponent::TransitAbsorptionLinear(_) => {
                unreachable!("refused where the generator is formed")
            }
        }
        Ok(share)
    }

    fn no_periodic_state(&self, why: &str) -> MantraError {
        MantraError::Numerical(format!(
            "the regimen of a steady-state reset has no periodic state here: {why} (issue #495, \
decision 10)"
        ))
    }

    /// `x* = (I - Phi)^-1 b`, or for a constant infusion the root of `K x + inflow = 0`.
    fn linear(&self, system: &Linear<T>) -> Result<Vec<T>> {
        let n = self.declared.len();
        if self
            .declared
            .first()
            .is_some_and(DualNumber::holds_an_unbounded_exponent)
        {
            return Err(MantraError::Unsupported(
                "a steady-state reset is not computed on the log-space carrier (issue #495)".into(),
            ));
        }
        let landing = self.landing()?;
        // A constant term belongs to the state in force, so an added periodic state leaves it out.
        let constant = system
            .constant
            .as_ref()
            .filter(|_| self.regimen.mode == SteadyStateMode::Replace);
        // A state whose rate is exactly zero and that nothing enters keeps its declared amount.
        let exactly_zero = |value: &T| value.is_exact_zero();
        let held: Vec<bool> = (0..n)
            .map(|i| {
                system.rates[i].iter().all(exactly_zero)
                    && system.constant.as_ref().is_none_or(|c| exactly_zero(&c[i]))
                    && exactly_zero(&landing[i])
            })
            .collect();
        let start: Vec<T> = (0..n)
            .map(|i| {
                if held[i] && self.regimen.mode == SteadyStateMode::Replace {
                    self.declared[i].clone()
                } else {
                    self.zero()
                }
            })
            .collect();
        let free: Vec<usize> = (0..n).filter(|i| !held[*i]).collect();
        let inflow = |rate: Option<T>| -> Vec<T> {
            (0..n)
                .map(|i| {
                    let base = constant.map_or_else(|| self.zero(), |c| c[i].clone());
                    match &rate {
                        Some(rate) => base.add(&landing[i].multiply(rate)),
                        None => base,
                    }
                })
                .collect()
        };
        let (matrix, right): (Vec<Vec<T>>, Vec<T>) = match (&self.dose.input, self.regimen.interval)
        {
            (Input::Constant(rate), _) => {
                let inflow = inflow(Some(rate.clone()));
                // `-K_ff x_f = inflow_f + K_fh x_h`.
                let matrix = free
                    .iter()
                    .map(|&i| {
                        free.iter()
                            .map(|&j| system.rates[i][j].scale(-1.0))
                            .collect()
                    })
                    .collect::<Vec<Vec<T>>>();
                let right = free
                    .iter()
                    .map(|&i| {
                        (0..n)
                            .filter(|j| held[*j])
                            .fold(inflow[i].clone(), |total, j| {
                                total.add(&system.rates[i][j].multiply(&start[j]))
                            })
                    })
                    .collect();
                (matrix, right)
            }
            (_, Some(interval)) => {
                let mut crossed = start.clone();
                for piece in self.pieces(interval)? {
                    if let Some(amount) = &piece.arrives {
                        for (slot, share) in crossed.iter_mut().zip(&landing) {
                            *slot = slot.add(&share.multiply(amount));
                        }
                    }
                    advance(
                        &system.rates,
                        &inflow(piece.rate),
                        &mut crossed,
                        &piece.elapsed,
                    )
                    .into_result()?;
                }
                let (transition, refused) = expm_over(&system.rates, &Elapsed::Fixed(interval));
                refused.into_result()?;
                let one = T::constant(1.0, self.dimension);
                let matrix = free
                    .iter()
                    .map(|&i| {
                        free.iter()
                            .map(|&j| {
                                let entry = &transition[i][j];
                                if i == j {
                                    one.subtract(entry)
                                } else {
                                    entry.scale(-1.0)
                                }
                            })
                            .collect()
                    })
                    .collect::<Vec<Vec<T>>>();
                let right = free.iter().map(|&i| crossed[i].clone()).collect();
                (matrix, right)
            }
            (_, None) => unreachable!("a regimen without an interval is a constant infusion"),
        };
        let singular = || {
            self.no_periodic_state(
                "an amount that enters is never eliminated, so it grows with every implied dose",
            )
        };
        self.check_eliminates(&matrix, &free)?;
        let solved = solve_system(&matrix, &right).ok_or_else(singular)?;
        let mut state = start;
        for (&i, value) in free.iter().zip(solved) {
            if !value.value().is_finite() {
                return Err(singular());
            }
            state[i] = value;
        }
        Ok(state)
    }

    /// Refuses a system some of whose amount is never eliminated, by its smallest singular value
    /// against its largest: the elimination that follows would divide by the rounding of a zero.
    fn check_eliminates(&self, matrix: &[Vec<T>], free: &[usize]) -> Result<()> {
        let values = DMatrix::from_fn(free.len(), free.len(), |i, j| matrix[i][j].value());
        let singular = values.singular_values();
        let largest = singular.iter().copied().fold(0.0_f64, f64::max);
        let smallest = singular.iter().copied().fold(f64::INFINITY, f64::min);
        if free.is_empty() || smallest > 1e-13 * largest {
            return Ok(());
        }
        Err(self.no_periodic_state(
            "an amount that enters is never eliminated, so it grows with every implied dose",
        ))
    }

    /// One interval, from one reset time to the next, in pieces of one constant input each. A dose
    /// arrives its lag into the interval, and an infusion still running from earlier doses stops
    /// where its duration, less whole intervals, ends.
    fn pieces(&self, interval: f64) -> Result<Vec<Piece<T>>> {
        let whole = T::constant(interval, self.dimension);
        let zero = self.zero();
        let lag = self.dose.lag.clone().unwrap_or_else(|| zero.clone());
        if lag.value() >= interval {
            return Err(MantraError::Numerical(format!(
                "the lag {} of a steady-state reset's implied doses is not shorter than their \
interval {interval} (issue #495, decision 7)",
                lag.value()
            )));
        }
        let mut edges: Vec<T> = vec![zero];
        if self.dose.lag.is_some() {
            edges.push(lag.clone());
        }
        let mut moves = self.dose.lag_moves;
        if let Input::Finite {
            duration, moves: m, ..
        } = &self.dose.input
        {
            moves |= m;
            // The one end of an infusion that falls inside the interval.
            let end = lag.add(duration);
            let earlier = (end.value() / interval).floor();
            let inside = end.add_scalar_owned(-earlier * interval);
            if inside.value() > 0.0 {
                edges.push(inside);
            }
        }
        edges.push(whole);
        edges.sort_by(|a, b| a.value().total_cmp(&b.value()));
        let mut pieces = Vec::new();
        let mut delivered = false;
        for (index, pair) in edges.windows(2).enumerate() {
            let (from, to) = (pair[0].value(), pair[1].value());
            // A lag of zero is still an edge: what comes before it has no dose, and its length
            // may carry a derivative.
            let before_lag = index == 0 && self.dose.lag.is_some();
            let arrives = match &self.dose.input {
                Input::Instantaneous(amount)
                    if !delivered && !before_lag && from >= lag.value() =>
                {
                    delivered = true;
                    Some(amount.clone())
                }
                _ => None,
            };
            let rate = match &self.dose.input {
                Input::Finite { rate, duration, .. } => {
                    let middle = 0.5 * (from + to);
                    let running = (i32::from(before_lag)..)
                        .map(|back| lag.value() - f64::from(back) * interval)
                        .skip_while(|given| *given > middle)
                        .take_while(|given| given + duration.value() > middle)
                        .count();
                    (running > 0).then(|| rate.scale(running as f64))
                }
                Input::Instantaneous(_) | Input::Constant(_) => None,
            };
            pieces.push(Piece {
                arrives,
                rate,
                elapsed: if moves {
                    Elapsed::Dual(pair[1].subtract(&pair[0]))
                } else {
                    Elapsed::Fixed(to - from)
                },
            });
        }
        Ok(pieces)
    }
}

fn is_extravascular(shape: DoseShape) -> bool {
    match shape {
        DoseShape::ExtravascularInstantaneous | DoseShape::ExtravascularFinite => true,
        DoseShape::IvBolus | DoseShape::IvInfusion => false,
    }
}

/// A part of the interval over which the input is constant.
struct Piece<T: DualNumber> {
    /// What arrives where it begins.
    arrives: Option<T>,
    rate: Option<T>,
    elapsed: Elapsed<T>,
}

/// Resolves the regimen's quantities, each from the event or from the model's `dose_values`, by
/// the rules a dose record's are resolved by.
fn implied_dose<T: DualNumber>(
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    dimension: usize,
    regimen: &SteadyStateRegimen,
) -> Result<ImpliedDose<T>> {
    let sources = model.model.dose_sources_for(match regimen.administration {
        DoseAdministration::Iv => DoseRoute::Iv,
        DoseAdministration::Extravascular => DoseRoute::Extravascular,
    });
    // The value, and whether it is a parameter's.
    let slot = |name: &str,
                source: &Option<DoseValueSource>,
                recorded: Option<f64>|
     -> Result<Option<(T, bool)>> {
        let (value, moves) = match source {
            None | Some(DoseValueSource::Event) => {
                return Ok(recorded.map(|value| (T::constant(value, dimension), false)))
            }
            Some(_) if recorded.is_some() => {
                return Err(MantraError::Validation(format!(
                    "a steady-state reset states a {name}, but the model declares \
dose_values.{name}; a quantity has exactly one source"
                )))
            }
            Some(DoseValueSource::Literal { value }) => (T::constant(*value, dimension), false),
            Some(DoseValueSource::Individual { id }) => {
                if model.event_scoped_parameters.contains(id)
                    || model.model_events.register_readers.contains(id)
                {
                    return Err(MantraError::Unsupported(format!(
                        "a steady-state reset is refused where the model's dose_values.{name} \
reads the state or a register at each dose: the implied doses would each have their own (issue \
#495)"
                    )));
                }
                let value =
                    model.evaluate_individual_with_state(id, fixed, random, &BTreeMap::new())?;
                (value, true)
            }
        };
        crate::dose_events::check_slot(name, &value)?;
        Ok(Some((value, moves)))
    };
    let amount = slot("amount", &sources.amount, regimen.amount)?;
    let rate = slot("rate", &sources.rate, regimen.rate)?;
    let duration = slot("duration", &sources.duration, regimen.duration)?;
    let lag = slot("lag", &sources.lag, regimen.lag)?;
    let bioavailability = slot(
        "bioavailability",
        &sources.bioavailability,
        regimen.bioavailability,
    )?;
    let modelled_share = bioavailability.as_ref().is_some_and(|(_, moves)| *moves);
    let scaled = |value: T| match &bioavailability {
        Some((share, _)) => value.multiply(share),
        None => value,
    };
    let Some(interval) = regimen.interval else {
        let Some((rate, _)) = rate else {
            return Err(MantraError::Validation(
                "a steady-state reset without an interval is a constant infusion and needs a rate \
                 (issue #495)"
                    .into(),
            ));
        };
        return Ok(ImpliedDose {
            input: Input::Constant(scaled(rate)),
            lag: None,
            lag_moves: false,
        });
    };
    let lag_moves = lag.as_ref().is_some_and(|(_, moves)| *moves);
    let lag = lag.map(|(value, _)| value);
    let input = match (amount, rate, duration) {
        (Some((amount, _)), None, None) => Input::Instantaneous(scaled(amount)),
        (_, Some((rate, a)), Some((duration, b))) => Input::Finite {
            rate: scaled(rate),
            duration,
            moves: a || b,
        },
        (Some((amount, a)), Some((rate, b)), None) => Input::Finite {
            duration: amount.divide(&rate),
            rate: scaled(rate),
            moves: a || b,
        },
        (Some((amount, a)), None, Some((duration, b))) => Input::Finite {
            rate: scaled(amount.divide(&duration)),
            duration,
            moves: a || b,
        },
        _ => {
            return Err(MantraError::Validation(
                "a steady-state reset's regimen needs an amount, or two of amount, rate and \
                 duration (issue #495)"
                    .into(),
            ))
        }
    };
    // The implied infusions that continue after the reset are records the data's lowering wrote
    // from the event's own numbers.
    if let Input::Finite {
        duration, moves, ..
    } = &input
    {
        let modelled = *moves || lag_moves || modelled_share || {
            let from_model = |source: &Option<DoseValueSource>| {
                !matches!(source, None | Some(DoseValueSource::Event))
            };
            from_model(&sources.amount)
                || from_model(&sources.rate)
                || from_model(&sources.duration)
                || from_model(&sources.lag)
                || from_model(&sources.bioavailability)
        };
        let lag = lag.as_ref().map_or(0.0, DualNumber::value);
        if modelled && !running(duration.value(), interval, lag)?.is_empty() {
            return Err(MantraError::Unsupported(format!(
                "a steady-state reset's implied infusion of {} still runs at the reset (interval \
{interval}, lag {lag}), and the model supplies one of its quantities: what continues after the \
reset is not carried then (issue #495)",
                duration.value()
            )));
        }
    }
    Ok(ImpliedDose {
        input,
        lag,
        lag_moves,
    })
}

impl<T: DualNumber + StageLinearSolve> Case<'_, T> {
    /// The periodic state of a nonlinear `generic_ode`.
    fn nonlinear(&self) -> Result<Vec<T>> {
        let CompiledComponent::GenericOde(ode) = &self.model.kernel else {
            unreachable!("every other kernel has a generator or was refused")
        };
        let refused = |what: &str| {
            Err(MantraError::Unsupported(format!(
                "a steady-state reset of a nonlinear generic_ode is refused {what} (issue #495)"
            )))
        };
        if self.regimen.mode == SteadyStateMode::Add {
            return Err(MantraError::Unsupported(
                "a steady-state reset that adds to the state in force (`SS = 2`) is \
                 superposition, defined for a linear system alone, and this generic_ode is not \
                 proved linear (issue #495, decision 8)"
                    .into(),
            ));
        }
        if ode.quadratures > 0 {
            return refused("beside an integral-family processed value");
        }
        if self.model.algebraic().is_some() {
            return refused("beside algebraic variables");
        }
        let landing: Vec<f64> = self.landing()?.iter().map(DualNumber::value).collect();
        if let Input::Constant(rate) = &self.dose.input {
            let inflow: Vec<T> = landing.iter().map(|share| rate.scale(*share)).collect();
            return self.model.equilibrium_under_inflow(
                &self.fixed,
                self.random,
                self.dimension,
                &self.declared,
                &inflow,
                &StartEquilibration {
                    method: RootMethod::Auto,
                    residual_tolerance: RESIDUAL_TOLERANCE,
                    absolute_floor: AMOUNT_FLOOR * rate.value(),
                    max_iterations: 200,
                    covariates: BTreeMap::new(),
                    assignment: None,
                },
            );
        }
        if self.dose.lag_moves {
            return refused("where the model supplies the dose's lag");
        }
        if let Input::Finite {
            rate,
            duration,
            moves,
        } = &self.dose.input
        {
            if *moves || rate.has_derivatives() || duration.has_derivatives() {
                return refused("where the model supplies a quantity of an implied infusion");
            }
        }
        let interval = self.regimen.interval.expect("a constant infusion returned");
        let pieces = self.pieces(interval)?;
        let delivered = match &self.dose.input {
            Input::Instantaneous(amount) => amount.value(),
            Input::Finite { rate, duration, .. } => rate.value() * duration.value(),
            Input::Constant(_) => unreachable!("returned above"),
        };
        let floor = AMOUNT_FLOOR * delivered;
        let n = self.declared.len();

        // Newton on values: the crossing and its Jacobian in the state it starts from.
        let value = |map: &BTreeMap<SemanticId, T>| -> BTreeMap<SemanticId, ForwardValue> {
            map.iter()
                .map(|(id, v)| (id.clone(), ForwardValue::constant(v.value(), n)))
                .collect()
        };
        let (fixed, random) = (value(&self.fixed), value(self.random));
        let cross = |x: &[f64]| -> Result<(DVector<f64>, DMatrix<f64>)> {
            let start = x
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let mut derivatives = vec![0.0; n];
                    derivatives[i] = 1.0;
                    ForwardValue {
                        value: *v,
                        derivatives,
                    }
                })
                .collect();
            let end = crossing(
                self.model,
                &fixed,
                &random,
                &landing,
                &pieces,
                start,
                floor,
                |amount| ForwardValue::constant(amount.value(), n),
            )?;
            Ok((
                DVector::from_iterator(n, end.iter().map(|v| v.value)),
                DMatrix::from_fn(n, n, |i, j| {
                    end[i].derivatives.get(j).copied().unwrap_or(0.0)
                }),
            ))
        };
        let residual = |x: &[f64], end: &DVector<f64>| {
            x.iter()
                .zip(end.iter())
                .map(|(x, end)| (end - x).abs() / (x.abs() + floor))
                .fold(0.0_f64, f64::max)
        };
        // A state nothing changes keeps its amount: its row of `I - P_x` is zero.
        let held: Vec<bool> = ode
            .derivatives
            .iter()
            .take(n)
            .zip(&landing)
            .map(|(rate, share)| {
                matches!(rate, mantra_model::Expression::Constant { value } if *value == 0.0)
                    && *share == 0.0
            })
            .collect();
        let system = |jacobian: &DMatrix<f64>| {
            DMatrix::from_fn(n, n, |i, j| {
                let one = f64::from(i == j);
                if held[i] {
                    one
                } else {
                    one - jacobian[(i, j)]
                }
            })
        };
        let mut x: Vec<f64> = self.declared.iter().map(DualNumber::value).collect();
        for _ in 0..WARM_INTERVALS {
            x = cross(&x)?.0.iter().copied().collect();
        }
        let (mut end, mut jacobian) = cross(&x)?;
        let mut size = residual(&x, &end);
        let mut polished = false;
        for _ in 0..NEWTON_STEPS {
            if size <= RESIDUAL_TOLERANCE && polished {
                break;
            }
            polished = size <= RESIDUAL_TOLERANCE;
            let step = DVector::from_fn(n, |i, _| end[i] - x[i]);
            let Some(step) = system(&jacobian).lu().solve(&step) else {
                return Err(self.no_periodic_state("a state grows with every implied dose"));
            };
            let mut length = 1.0;
            let accepted = loop {
                let trial: Vec<f64> = x
                    .iter()
                    .zip(step.iter())
                    .map(|(x, step)| x + length * step)
                    .collect();
                if trial.iter().all(|v| *v >= -floor) {
                    if let Ok((next, slope)) = cross(&trial) {
                        let after = residual(&trial, &next);
                        if after < size {
                            break Some((trial, next, slope, after));
                        }
                    }
                }
                length *= 0.5;
                if polished || length < 1e-4 {
                    break None;
                }
            };
            match accepted {
                Some((trial, next, slope, after)) => {
                    (x, end, jacobian, size) = (trial, next, slope, after);
                }
                None => break,
            }
        }
        if size > RESIDUAL_TOLERANCE {
            return Err(self.no_periodic_state(&format!(
                "Newton's method stopped at a relative change of {size:e} across one interval"
            )));
        }
        // The multipliers of the directions that change.
        let free: Vec<usize> = (0..n).filter(|i| !held[*i]).collect();
        let multipliers =
            DMatrix::from_fn(free.len(), free.len(), |i, j| jacobian[(free[i], free[j])]);
        let radius = if free.is_empty() {
            0.0
        } else {
            multipliers
                .complex_eigenvalues()
                .iter()
                .map(|z| mantra_types::math::hypot(z.re, z.im))
                .fold(0.0_f64, f64::max)
        };
        if radius >= 1.0 - 1e-10 {
            return Err(self.no_periodic_state(&format!(
                "the state found repeats, but a departure from it grows by {radius} an interval, \
so implied doses do not settle to it"
            )));
        }
        let Some(inverse) = system(&jacobian).try_inverse() else {
            return Err(self.no_periodic_state("a state grows with every implied dose"));
        };
        // The implicit derivatives: chord steps on the carrier from the root.
        let mut state: Vec<T> = x
            .iter()
            .zip(&held)
            .zip(&self.declared)
            .map(|((x, held), declared)| {
                if *held {
                    declared.clone()
                } else {
                    T::constant(*x, self.dimension)
                }
            })
            .collect();
        for _ in 0..mantra_model::equilibrium::CHORD_STEPS {
            let end = crossing(
                self.model,
                &self.fixed,
                self.random,
                &landing,
                &pieces,
                state.clone(),
                floor,
                T::clone,
            )?;
            let change: Vec<T> = end
                .iter()
                .zip(&state)
                .map(|(end, state)| end.subtract(state))
                .collect();
            for (i, slot) in state.iter_mut().enumerate() {
                if held[i] {
                    continue;
                }
                for (k, change) in change.iter().enumerate() {
                    let weight = inverse[(i, k)];
                    if weight != 0.0 && !held[k] {
                        *slot = slot.add(&change.scale(weight));
                    }
                }
            }
        }
        Ok(state)
    }
}

/// `P(start)`: one interval of a nonlinear system. `lift` takes an amount to the carrier crossed
/// on.
#[allow(clippy::too_many_arguments)]
fn crossing<T: DualNumber, U: DualNumber + StageLinearSolve>(
    model: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, U>,
    random: &BTreeMap<SemanticId, U>,
    landing: &[f64],
    pieces: &[Piece<T>],
    start: Vec<U>,
    floor: f64,
    lift: impl Fn(&T) -> U,
) -> Result<Vec<U>> {
    let CompiledComponent::GenericOde(ode) = &model.kernel else {
        unreachable!("only a nonlinear generic_ode is crossed")
    };
    let names = &ode.compartments;
    let mut state = start;
    for piece in pieces {
        if let Some(amount) = &piece.arrives {
            let amount = lift(amount);
            for (slot, share) in state.iter_mut().zip(landing) {
                if *share != 0.0 {
                    *slot = slot.add(&amount.scale(*share));
                }
            }
        }
        let Elapsed::Fixed(length) = piece.elapsed else {
            unreachable!("a moving edge of a nonlinear regimen was refused")
        };
        if length == 0.0 {
            continue;
        }
        let rate = piece.rate.as_ref().map_or(0.0, DualNumber::value);
        let inflow: Vec<f64> = landing.iter().map(|share| share * rate).collect();
        state = crate::rodas4_jet::drive_rodas4_jet_run(
            model,
            names,
            fixed,
            random,
            &BTreeMap::new(),
            &inflow,
            state,
            0.0,
            &[length],
            CROSSING_RTOL,
            &vec![0.01 * CROSSING_RTOL * floor / AMOUNT_FLOOR; names.len()],
            crate::telemetry::SolveOrder::First,
            STEP_BUDGET,
        )?
        .pop()
        .expect("one target gives one state");
    }
    Ok(state)
}
