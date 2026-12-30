//! Occasion-aware execution of `transit_absorption_linear` by an explicit stage chain (issue #100).
//!
//! # Why a second representation
//!
//! The ordinary transit kernel ([`crate::transit_absorption`]) keeps no absorption state: it sums
//! closed-form convolutions over the dose history under **one** parameter set. That is exact for
//! one parameter set and has no meaning across a parameter switch, because a dose that is
//! half-absorbed when an occasion ends has no state to hand to the next occasion.
//!
//! An Erlang transit with an integer number of stages `N` *is* a chain of `N` first-order
//! compartments,
//!
//! ```text
//! dS_1/dt = -ktr S_1,   dS_j/dt = ktr (S_{j-1} - S_j),   d(central)/dt = ktr S_N - k_el central + ...
//! ```
//!
//! so the absorption history is a finite state: the stage amounts `S_1..S_N`. Written out, the
//! whole component is one linear system over `[central, peripherals, S_1..S_N]`, and a parameter
//! switch at an occasion boundary is just a change of the system matrix with the state carried
//! across it — the same carry-over every other closed-form kernel has. A dose adds `F * amount` to
//! `S_1`.
//!
//! # Semantics of an in-flight dose
//!
//! Amounts already in the chain follow the parameters of the occasion in force: `ktr` is a rate
//! constant of the chain's compartments, exactly as a depot's rate constant is, so after a switch
//! the stage amounts decay and pass on under the incoming occasion's `ktr`. (The alternative,
//! freezing each dose's `ktr` at its own dose time, is a different model; it is not this one.) The
//! `generic_ode` model of the same chain, with occasion effects on `ktr`, is the independent
//! oracle.
//!
//! # Scope
//!
//! Only an integer, fixed `N` has a finite state: a fitted continuous shape (Savic) is a Gamma
//! density with no stage realization and is rejected by name, as is an `N` above
//! [`mantra_model::MAX_TRANSIT_STAGES_UNDER_OCCASIONS`] (the matrix exponential is dense in the
//! number of stages). A finite-duration dose into the transit input, a partial `reset` and
//! model-sourced lags are rejected exactly as in the ordinary kernel and the occasion dose rules; an
//! intravenous infusion of a declared route set (issue #259) is a constant inflow into central.
//!
//! One loop serves every derivative order (`T: DualNumber`), like the other kernels' occasion
//! loops; the matrix exponential is [`crate::matrix_exponential::expm_generic`].
//!
//! # Model-triggered events (issue #332)
//!
//! The same chain runs a model whose rules generate events under one parameter set
//! ([`StagedDrive::Single`]): a generated dose at an instant that moves with the parameters
//! scales the generator by the dual elapsed time, exactly as an occasion boundary does, and a
//! generated reset of every compartment returns the disposition to its declared baseline and
//! empties the stages, as a supplied full reset does. The ordinary kernel's dose history has no
//! state a reset acts on, which is why the chain, not the history, runs the rules. The model with
//! the generated events given as supplied records, on the ordinary kernel, is the oracle
//! (`tests/model_events_native.rs`).

use std::collections::BTreeMap;

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{
    CompiledAbsorptionModel, CompiledComponent, CompiledTransitShape, DualNumber,
    ExecutableModelPlan, SemanticId,
};
use mantra_types::{MantraError, Result};

use crate::matrix_exponential::expm_generic;
use crate::{Prediction, PredictionRecordState};

/// One seeding of the staged system: the `n x n` rate matrix over `[central, peripherals,
/// stages]`, the central volume (the readout divisor) and the factor a dose's amount is scaled by
/// on its way into the first stage (the model's bioavailability).
#[derive(Debug, Clone)]
pub(crate) struct StagedParams<T> {
    pub rates: Vec<Vec<T>>,
    pub volume: T,
    pub dose_factor: T,
}

/// The integer stage count of a transit kernel, or why it has none.
pub(crate) fn stage_count(model: &ExecutableModelPlan) -> Result<usize> {
    let CompiledComponent::TransitAbsorptionLinear(kernel) = &model.kernel else {
        return Err(MantraError::Unsupported(
            "staged absorption requires a transit_absorption_linear component".into(),
        ));
    };
    let CompiledAbsorptionModel::Transit { n, .. } = &kernel.absorption;
    match n {
        CompiledTransitShape::Fixed(value)
            if value.fract() == 0.0
                && *value >= 1.0
                && *value <= mantra_model::MAX_TRANSIT_STAGES_UNDER_OCCASIONS as f64 =>
        {
            Ok(*value as usize)
        }
        CompiledTransitShape::Fixed(value) => Err(MantraError::Unsupported(format!(
            "occasion-aware execution of transit_absorption_linear needs an integer number of \
transit stages between 1 and {} (the absorption state is one amount per stage); this model \
declares n = {value}",
            mantra_model::MAX_TRANSIT_STAGES_UNDER_OCCASIONS
        ))),
        CompiledTransitShape::Parameter(id) => Err(MantraError::Unsupported(format!(
            "occasion-aware execution of transit_absorption_linear needs a fixed integer number of \
transit stages; `{}` is a fitted continuous shape, a Gamma density with no finite stage state \
(issue #100)",
            id.0
        ))),
    }
}

/// The staged system of one seeding, from the kernel's evaluated individual values.
pub(crate) fn staged_params<T: DualNumber>(
    plan: &ExecutableModelPlan,
    fixed: &BTreeMap<SemanticId, T>,
    random: &BTreeMap<SemanticId, T>,
    stages: usize,
) -> Result<StagedParams<T>> {
    Ok(StagedParams::from_values(
        &plan.transit_absorption_values_forward(fixed, random)?,
        stages,
    ))
}

impl<T: DualNumber> StagedParams<T> {
    /// The staged system of the kernel's individual values (the shape is the stage count).
    pub(crate) fn from_values(
        values: &mantra_model::TransitAbsorptionValues<T>,
        stages: usize,
    ) -> Self {
        let disposition = 1 + values.peripherals.len();
        let n = disposition + stages;
        let dimension = values.central_clearance.dimension();
        let zero = T::constant(0.0, dimension);
        let mut rates = vec![vec![zero; n]; n];
        let k = crate::mammillary::mammillary_rate_matrix(
            &values.central_clearance,
            &values.central_volume,
            &values.peripherals,
        );
        for i in 0..disposition {
            for j in 0..disposition {
                rates[i][j] = k[i][j].clone();
            }
        }
        // Stage j leaves at `ktr` into stage j + 1, the last stage into central.
        let ktr = &values.transit_rate;
        for s in 0..stages {
            let here = disposition + s;
            let target = if s + 1 < stages { here + 1 } else { 0 };
            rates[here][here] = ktr.scale(-1.0);
            rates[target][here] = rates[target][here].add(ktr);
        }
        StagedParams {
            rates,
            volume: values.central_volume.clone(),
            dose_factor: values
                .bioavailability
                .clone()
                .unwrap_or_else(|| T::constant(1.0, dimension)),
        }
    }
}

/// What seeds the stage chain: the occasion/period drive, one parameter set per pair, or the one
/// parameter set of a model whose rules generate events (issue #332).
pub(crate) enum StagedDrive<'a, 's, T: DualNumber> {
    Occasion(&'a mut crate::occasions::OccasionDrive<'s, T, StagedParams<T>>),
    Single {
        params: StagedParams<T>,
        initial: &'a crate::initial_state::InitialState<T>,
    },
}

fn readable_amounts<T: DualNumber>(
    model: &ExecutableModelPlan,
    amounts: &[T],
    stages: usize,
) -> BTreeMap<SemanticId, T> {
    let disposition = amounts.len() - stages;
    let mut named = BTreeMap::new();
    for (name, amount) in model
        .kernel
        .compartment_names()
        .iter()
        .zip(&amounts[..disposition])
    {
        named.insert(SemanticId(name.clone()), amount.clone());
    }
    let mut unabsorbed = T::constant(0.0, amounts[0].dimension());
    for (j, amount) in amounts[disposition..].iter().enumerate() {
        named.insert(SemanticId(format!("transit_{}", j + 1)), amount.clone());
        unabsorbed = unabsorbed.add(amount);
    }
    named.insert(SemanticId("unabsorbed".into()), unabsorbed);
    named
}

/// The staged forward loop under an occasion/period drive, or under one parameter set for a model
/// whose rules generate events (one parameter set and no rules is the ordinary kernel's job).
pub(crate) fn simulate_subject_staged_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    dose_context: Option<&crate::dose_events::DoseContext<T>>,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    mut drive: StagedDrive<'_, '_, T>,
) -> Result<Vec<(Prediction, T)>> {
    let table = model.kernel.route_table();
    let stages = stage_count(model)?;
    let events = crate::dose_events::events_for_execution(model, subject)?;
    let mut source = crate::occasions::KernelEvents::new(
        model,
        &events,
        subject,
        dose_context,
        match &drive {
            StagedDrive::Occasion(occasion) => Some(&**occasion),
            StagedDrive::Single { .. } => None,
        },
    )?;
    let mut active = source.first_keys()?;
    let (mut params, mut initial) = match &mut drive {
        StagedDrive::Occasion(occasion) => (
            (occasion.params)(active.0, active.1, &Default::default())?,
            std::borrow::Cow::Owned(crate::initial_state::InitialState::evaluate(
                model,
                subject,
                |time| (occasion.baseline)(active.0, active.1, time),
            )?),
        ),
        StagedDrive::Single { params, initial } => {
            (params.clone(), std::borrow::Cow::Borrowed(*initial))
        }
    };
    let n = params.rates.len();
    let disposition = n - stages;
    let dimension = params.volume.dimension();
    let baseline = |initial: &[Option<T>]| -> Vec<T> {
        (0..n)
            .map(|index| {
                if index < disposition {
                    crate::initial_state::amount_or_zero(initial, index, dimension)
                } else {
                    T::constant(0.0, dimension)
                }
            })
            .collect()
    };
    let mut amounts = baseline(initial.at_start());
    // The constant inflow into central of the intravenous infusions in force (issue #259); zero
    // for a legacy declaration and whenever no infusion is running.
    let mut inflow = T::constant(0.0, dimension);
    let mut current_time = crate::dose_events::EventTime::<T>::fixed(subject.state_start());
    let mut predictions = Vec::new();
    let endpoint_of =
        |record: &mantra_data::EventRecord| model.endpoint_index(record.endpoint.as_ref());

    while let Some((step, group, period)) = source.pop()? {
        let elapsed = current_time.until(&step.time)?;
        if !elapsed.is_exactly_zero() {
            // With an infusion running, the generator is augmented by the constant inflow column
            // (`exp([[K, u], [0, 0]] dt)` carries `x` and `1` together), exactly as the
            // `matrix_exponential` kernel does; without one it is the plain system matrix.
            let augmented = inflow.value() != 0.0;
            let generator: Vec<Vec<T>> = if augmented {
                let mut aug = vec![vec![T::constant(0.0, dimension); n + 1]; n + 1];
                for (row, rates) in aug.iter_mut().zip(&params.rates) {
                    row[..n].clone_from_slice(rates);
                }
                aug[0][n] = inflow.clone();
                aug
            } else {
                params.rates.clone()
            };
            let phi = match &elapsed {
                crate::dose_events::Elapsed::Fixed(dt) => expm_generic(&generator, *dt)?,
                // A parameter-dependent elapsed time scales the generator itself.
                crate::dose_events::Elapsed::Dual(_) => {
                    let scaled: Vec<Vec<T>> = generator
                        .iter()
                        .map(|row| row.iter().map(|entry| elapsed.times(entry)).collect())
                        .collect();
                    expm_generic(&scaled, 1.0)?
                }
            };
            let mut next = vec![T::constant(0.0, dimension); n];
            for i in 0..n {
                let mut sum = T::constant(0.0, dimension);
                for j in 0..n {
                    sum = sum.add(&phi[i][j].multiply(&amounts[j]));
                }
                if augmented {
                    // The augmented state's last component is the constant one.
                    sum = sum.add(&phi[i][n]);
                }
                next[i] = sum;
            }
            amounts = next;
            current_time = step.time.clone();
        }
        if (group, period) != active {
            // The interval ending at the boundary was integrated under the outgoing pair; the
            // stage amounts carry across it and follow the incoming pair's rates from here on.
            // The plain scheduler keeps every step in `(0, 0)`, so only the drive reaches here.
            let StagedDrive::Occasion(occasion) = &mut drive else {
                unreachable!("a pair changes under the occasion drive alone")
            };
            active = (group, period);
            params = (occasion.params)(group, period, &Default::default())?;
            initial = std::borrow::Cow::Owned(crate::initial_state::InitialState::evaluate(
                model,
                subject,
                |time| (occasion.baseline)(group, period, time),
            )?);
        }
        let Some(slot) = source.settle(
            (group, period),
            match &drive {
                StagedDrive::Occasion(occasion) => Some(&occasion.contexts),
                StagedDrive::Single { .. } => None,
            },
            step.slot,
            &step.time,
            &mut || readable_amounts(model, &amounts, stages),
        )?
        else {
            continue;
        };
        let record = match slot {
            crate::dose_events::Slot::Action(action) => {
                crate::dose_route::admit_action(&table, &action)?;
                match action {
                    // A declared intravenous route lands in central; a legacy declaration keeps
                    // its intravenous bolus in the first stage (issue #259).
                    crate::dose_events::Action::Bolus { amount }
                        if table.origin == mantra_model::RouteOrigin::Declared =>
                    {
                        amounts[0] = amounts[0].add(&amount);
                    }
                    crate::dose_events::Action::Bolus { amount }
                    | crate::dose_events::Action::Extravascular { amount, .. } => {
                        amounts[disposition] =
                            amounts[disposition].add(&amount.multiply(&params.dose_factor));
                    }
                    crate::dose_events::Action::InfusionStart { rate, .. } => {
                        inflow = inflow.add(&rate);
                    }
                    crate::dose_events::Action::InfusionStop { rate, .. } => {
                        inflow = inflow.subtract(&rate);
                    }
                    // Compilation admits a generated reset of every compartment alone
                    // (`model_events::compile`), so `to` is the declared baseline of the whole
                    // disposition at this instant; the stages empty, as under a supplied full
                    // reset (issue #332).
                    crate::dose_events::Action::Reset { to } => {
                        if to.len() != disposition {
                            return Err(crate::dose_events::generated_reset_refused(
                                "transit stage chain's partial",
                            ));
                        }
                        amounts = vec![T::constant(0.0, dimension); n];
                        for (index, amount) in to {
                            amounts[index] = amount;
                        }
                    }
                }
                continue;
            }
            crate::dose_events::Slot::Record(record) => record,
            crate::dose_events::Slot::Deferred(_) => {
                unreachable!("deferred doses are settled before the record match")
            }
        };
        let concentration = |amounts: &[T]| amounts[0].divide(&params.volume);
        let mut push = |state: PredictionRecordState,
                        observation: Option<f64>,
                        lloq: Option<f64>,
                        uloq: Option<f64>,
                        exclusion_reason: Option<String>|
         -> Result<()> {
            let dual = concentration(&amounts);
            predictions.push((
                Prediction {
                    record_values: Default::default(),
                    state: None,
                    clocks: None,
                    subject: subject.subject.clone(),
                    time: record.time,
                    source_row: record.source_row,
                    endpoint: endpoint_of(record)?,
                    prediction: dual.value(),
                    record_state: state,
                    observation,
                    lloq,
                    uloq,
                    exclusion_reason,
                    lag: None,
                    summary: None,
                },
                dual,
            ));
            Ok(())
        };
        match &record.event {
            // A state start (issue #303) carries no action: the state already begins at its time.
            EventKind::StateStart { .. } => {}
            EventKind::Dose { .. }
            | EventKind::SeriesEvent { .. }
            | EventKind::CovariateValue { .. }
            | EventKind::CalendarOrigin { .. }
            | EventKind::CovariateMeasurement { .. }
            | EventKind::OccasionSwitch { .. } => {
                unreachable!("unified doses, series events, and occasion switches are lowered before execution")
            }
            EventKind::AnalysisProbe { side } => {
                let dual = concentration(&amounts);
                if let Some(sink) = probes.as_mut() {
                    let named = readable_amounts(model, &amounts, stages);
                    sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                        time: record.time,
                        amounts: Some(
                            named
                                .into_iter()
                                .map(|(id, amount)| (id.0, amount.value()))
                                .collect(),
                        ),
                        endpoint: endpoint_of(record)?,
                        value: dual.value(),
                        gradient: dual.gradient_vector(),
                        side: *side,
                        // The stage amounts are the absorption state, but a periodic-convergence
                        // comparison of states is defined only for the kernels whose state is the
                        // compartment vector.
                        state: None,
                        generator: None,
                    });
                }
            }
            EventKind::Reset {
                compartments,
                assignment,
                steady_state: _,
            } => {
                if assignment.is_some() {
                    return Err(crate::initial_state::assignment_refused(
                        "transit_absorption_linear",
                    ));
                }
                if !compartments.is_empty() {
                    return Err(MantraError::Unsupported(
                        "transit_absorption_linear supports only a reset of every compartment (no \
compartment names): absorption-stage state cannot be partially reset (issue #105)"
                            .into(),
                    ));
                }
                amounts = baseline(initial.at_record(record));
            }
            EventKind::BolusDose { amount }
                if table.origin == mantra_model::RouteOrigin::Declared =>
            {
                crate::dose_route::admit_event(&table, &record.event)?;
                amounts[0] = amounts[0].add(&T::constant(*amount, dimension));
            }
            EventKind::ExtravascularDose { amount } | EventKind::BolusDose { amount } => {
                crate::dose_route::admit_event(&table, &record.event)?;
                let dose = T::constant(*amount, dimension).multiply(&params.dose_factor);
                amounts[disposition] = amounts[disposition].add(&dose);
            }
            EventKind::InfusionStart { rate, .. } => {
                crate::dose_route::admit_event(&table, &record.event)?;
                inflow = inflow.add(&T::constant(*rate, dimension));
            }
            EventKind::InfusionStop { rate, .. } => {
                if inflow.value() + 1e-12 < *rate {
                    return Err(MantraError::Validation(
                        "infusion stop exceeds active rate".into(),
                    ));
                }
                inflow = T::constant((inflow.value() - rate).max(0.0), dimension);
            }
            EventKind::Observation { value } => {
                push(
                    PredictionRecordState::Observed,
                    Some(*value),
                    None,
                    None,
                    None,
                )?;
            }
            EventKind::CensoredObservation { lloq, uloq, .. } => {
                push(PredictionRecordState::Censored, None, *lloq, *uloq, None)?;
            }
            EventKind::AggregateObservation {
                value, lloq, uloq, ..
            } => {
                push(PredictionRecordState::Aggregate, *value, *lloq, *uloq, None)?;
            }
            EventKind::MissingObservation => {
                push(PredictionRecordState::Missing, None, None, None, None)?;
            }
            EventKind::ExcludedObservation { value, reason } => {
                push(
                    PredictionRecordState::Excluded,
                    *value,
                    None,
                    None,
                    Some(reason.clone()),
                )?;
            }
        }
    }
    crate::record_data::attach_record_data(
        model,
        subject,
        predictions.iter_mut().map(|(prediction, _)| prediction),
    )?;
    Ok(predictions)
}
