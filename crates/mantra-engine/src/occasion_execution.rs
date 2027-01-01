//! Occasion-aware kernel execution (issue #52 Stage 2 phase 3): evaluation over a subject's own
//! occasion schedule for the two Stage 2-supported kernels (one-compartment analytical,
//! `generic_ode`). Every other kernel kind is rejected explicitly here too — defense in depth
//! against a plan constructed by chaining `with_pi`/`with_omega` calls, since
//! `ExecutableModelPlan::compile()` already refuses to populate `occasion_block` for them.
//!
//! The latent vector a caller passes is `[eta; kappa_group_0; ...; kappa_group_{K-1}]`
//! (`schedule.group_count()` kappa blocks of `model.kappa_dimension()` each), length
//! `model.eta_dimension() + model.kappa_dimension() * schedule.group_count()` — the same shape
//! `LatentPrior` (phase 2) already assumes. A model with no occasion block (`K = 0`) has a
//! latent vector that is exactly `eta`, and every kernel here degenerates to its ordinary
//! non-occasion-aware evaluation in that case (checked by
//! `k_zero_reproduces_the_plain_one_compartment_simulation_bit_for_bit` below).
use mantra_types::math;

use mantra_data::{EventKind, SubjectEvents};
use mantra_model::{
    CompiledComponent, CompiledResidualEffectBinding, DualNumber, ExecutableModelPlan,
    ForwardValue, Grading, GradingPolicy, HigherOrderDual, JointJetSeeding, ResidualEffectLevel,
    SecondOrderDual,
};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::carrier::{
    lower_dose_context, lower_initial, run_second_order_raised, CarrierChoice, SecondOrderCarrier,
    SecondOrderPass,
};
use crate::dose_events;
use crate::initial_state;
use crate::iov_lumped::OccasionPlans;
use crate::latent_prior::LatentPrior;
use crate::occasions::{
    kappa_slot_map, period_slot_map_with_group, DoseContexts, OccasionFeed,
    SubjectOccasionSchedule, SubjectPeriodSchedule,
};
use crate::ode::{
    shift_kappa_blocks, CarryOverTracker, DerivativeScope, LiveSegments, OccasionSecondOrderPass,
    OccasionSecondOrderRecord,
};
use crate::prior_whitening::PriorWhitening;
use crate::{
    propagate, propagate_to, record_nll_derivatives, record_nll_dual,
    seed_residual_log_positive_through_directed, widen_structural, Prediction,
    PredictionJointHigherOrderSensitivity, PredictionRecordState, PredictionSecondOrderSensitivity,
    State, SubjectModeCarrier,
};

/// A subject's series-covariate breakpoint queues and the covariate values in force, for the
/// one-compartment occasion loops (issue #245). A breakpoint ends the current segment exactly like
/// an occasion boundary does: the loop integrates to it on the outgoing coefficients, drains it,
/// and reseeds the (occasion, period) pair already in force under the new values. State and its
/// derivatives are continuous across it.
pub(crate) struct CovariateTrack {
    breakpoints: Vec<crate::covariates::SeriesCovariateBreakpoint>,
    categorical_breakpoints: Vec<crate::covariates::CategoricalCovariateBreakpoint>,
    active: crate::ActiveCovariates,
    series_backed: bool,
}

impl CovariateTrack {
    pub(crate) fn new(model: &ExecutableModelPlan, subject: &SubjectEvents) -> Result<Self> {
        let (breakpoints, categorical_breakpoints, active) =
            crate::initial_series_covariate_state(model, subject)?;
        Ok(Self {
            breakpoints,
            categorical_breakpoints,
            active,
            series_backed: !model.series_backed_covariates.is_empty()
                || !model.series_backed_categorical_covariates.is_empty()
                || !model.has_covariate_occurred_series.is_empty(),
        })
    }

    /// The time of a breakpoint at or before the next record (`None` when the record comes first
    /// or no breakpoint is pending).
    pub(crate) fn due(&self, next_record: Option<f64>) -> Option<f64> {
        crate::next_breakpoint_time(&self.breakpoints, &self.categorical_breakpoints)
            .filter(|at| next_record.is_none_or(|next| *at <= next))
    }

    pub(crate) fn advance(&mut self, at: f64) {
        crate::apply_due_series_breakpoints_map(
            &mut self.breakpoints,
            &mut self.categorical_breakpoints,
            &mut self.active,
            at,
        );
    }

    /// `model` with the covariate values in force bound; `model` itself when it reads no series.
    pub(crate) fn plan<'m>(
        &self,
        model: &'m ExecutableModelPlan,
    ) -> Result<std::borrow::Cow<'m, ExecutableModelPlan>> {
        if !self.series_backed {
            return Ok(std::borrow::Cow::Borrowed(model));
        }
        Ok(std::borrow::Cow::Owned(
            model
                .with_covariates(&self.active.numeric)?
                .with_categorical_covariates(&self.active.categorical)?,
        ))
    }
}

fn require_supported_kernel(model: &ExecutableModelPlan) -> Result<()> {
    match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) | CompiledComponent::GenericOde(_) => Ok(()),
        _ => Err(MantraError::Unsupported(
            "this occasion-aware pass is only implemented for the one-compartment analytical and \
generic_ode kernels (issue #52 Stage 2); the second-order pass (Laplace, joint Jacobian, fit) and \
value execution also cover Michaelis-Menten, zero-order elimination, mammillary and \
matrix-exponential kernels and integer-stage transit absorption (issue #100)"
                .into(),
        )),
    }
}

/// The kernels whose occasion-aware value execution exists (issue #100). The second-order pass
/// covers the same set on the full derivative scope; the other passes keep
/// [`require_supported_kernel`]'s narrower set.
pub(crate) fn require_value_kernel(model: &ExecutableModelPlan) -> Result<()> {
    match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_)
        | CompiledComponent::GenericOde(_)
        | CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::MatrixExponential(_)
        | CompiledComponent::MammillaryLinear(_) => Ok(()),
        // The absorption history is carried as explicit stage amounts, which needs a fixed
        // integer stage count.
        CompiledComponent::TransitAbsorptionLinear(_) => {
            crate::staged_absorption::stage_count(model).map(|_| ())
        }
    }
}

/// Checks the latent vector's shape against `model`/`schedule`/`period_schedule` and splits it
/// into `(eta, kappa_by_group, period_by_group)`, where `kappa_by_group[g]` is occasion group `g`'s
/// own kappa slice and `period_by_group[m]` is *global* period group `m`'s own kappa slice (issue
/// #81 Stage 2a phase 3b) — appended after the *entire* kappa block, one uniform-`s`-wide slot per
/// period group, so every existing occasion-only kappa slot index is unaffected.
///
/// `period_schedule` must be `Some` whenever `model.period_dimension() > 0` — a caller that hasn't
/// itself been extended to build one yet (e.g. a Truncated-scope or `LatentPrior`-dependent path
/// not yet generalized past phases 3b/4/5) passes `None` and gets an explicit error here rather
/// than a model's period-level random effect being silently dropped.
#[allow(clippy::type_complexity)]
fn split_latent<'a>(
    model: &ExecutableModelPlan,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &'a [f64],
) -> Result<(&'a [f64], Vec<&'a [f64]>, Vec<&'a [f64]>)> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let k = schedule.group_count();
    let s = model.period_dimension();
    if s > 0 && period_schedule.is_none() {
        return Err(MantraError::Validation(
            "model declares a period-level random-effect block but no period schedule was \
supplied to split_latent"
                .into(),
        ));
    }
    let m = period_schedule.map_or(0, SubjectPeriodSchedule::group_count);
    let expected = q + r * k + s * m;
    if latent.len() != expected {
        return Err(MantraError::Validation(format!(
            "latent dimension {} does not match [eta; kappa; period] dimension {expected} (q={q}, r={r}, K={k}, s={s}, M={m})",
            latent.len(),
        )));
    }
    let eta = &latent[..q];
    let kappa_by_group = (0..k)
        .map(|g| &latent[q + g * r..q + (g + 1) * r])
        .collect();
    let period_base = q + r * k;
    let period_by_group = (0..m)
        .map(|g| &latent[period_base + g * s..period_base + (g + 1) * s])
        .collect();
    Ok((eta, kappa_by_group, period_by_group))
}

/// Occasion-aware value-only simulation (issue #52 Stage 2 phase 3b): the one-compartment
/// analytical kernel and `generic_ode` (`generic_ode_solver` only affects the latter — the
/// analytical kernel has no solver policy at all). Thin wrapper over
/// [`simulate_subject_occasion_aware_with_period`] with no period schedule — every existing caller
/// is unaffected by a model gaining a period-level block until it opts in.
pub fn simulate_subject_occasion_aware(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<Prediction>> {
    simulate_subject_occasion_aware_with_period(
        model,
        subject,
        schedule,
        None,
        latent,
        generic_ode_solver,
    )
}

/// [`simulate_subject_occasion_aware`], threading a period schedule (issue #81 Stage 2a phase
/// 3b): both the one-compartment analytical kernel and `generic_ode` are genuinely period-aware.
///
/// **Known interim gap, not a silent one:** a model that both resolves doses at execution time
/// (`dose_values`, issue #99) and declares a period-level block is rejected explicitly here —
/// [`group_dose_contexts`] keys one dose context per *occasion* group, not per `(occasion, period)`
/// pair, so a period boundary firing mid-occasion-instance would otherwise see a dose resolved
/// against the wrong period group. Extending dose-context keying to the period tier is unscoped
/// work, not part of phase 3b.
pub fn simulate_subject_occasion_aware_with_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<Prediction>> {
    simulate_subject_occasion_aware_with_period_and_group(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        &[],
        generic_ode_solver,
    )
}

/// [`simulate_subject_occasion_aware_with_period`], with the subject's resolved group vector in
/// scope alongside eta/kappa/period (issue #81 axis 1 item C: group + occasion/period
/// combination) — constant across the whole subject, mirroring
/// `crate::ode::simulate_subject_ode_occasion_aware_forward_and_group`'s own contract for the
/// `generic_ode` kernel. `group.is_empty()` is bit-for-bit the pre-item-C behavior, which is how
/// every existing call site stays unchanged.
pub fn simulate_subject_occasion_aware_with_period_and_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<Prediction>> {
    simulate_subject_occasion_aware_probing(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        group,
        generic_ode_solver,
        None,
    )
}

/// [`simulate_subject_occasion_aware_with_period_and_group`] that also answers runtime-only
/// `EventKind::AnalysisProbe` records (issue #100): each pushes a [`TrajectoryPoint`] read under
/// the (occasion, period) pair in force at the probe, exactly as an observation of that endpoint
/// would be, and never a `Prediction`. `schedule`/`period_schedule` must be built from the same
/// probe-bearing `subject`, so every probe is assigned to its own occasion and period group.
#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_subject_occasion_aware_probing(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<Prediction>> {
    // This subject's own covariates: the occasion drives bind them themselves, so every caller
    // (occasion-only and group + occasion, simulation, objective, derivatives, information)
    // scores each subject at its own value (issue #262).
    let bound = crate::covariates::bind_subject_covariates(model, subject)?;
    let model = bound.as_ref().unwrap_or(model);
    require_value_kernel(model)?;
    let group_dim = model.group_dimension();
    if group.len() != group_dim {
        return Err(MantraError::Validation(format!(
            "group dimension {} does not match the compiled group chain's dimension {group_dim}",
            group.len()
        )));
    }
    let (eta, kappa_by_group, period_by_group) =
        split_latent(model, schedule, period_schedule, latent)?;
    match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) => {
            let table = model.kernel.route_table();
            // A model with `dose_values` keeps each dose at its nominal time and resolves it from
            // the pre-dose amounts (issue #99); every other model is statically lowered.
            let stream = dose_events::events_for_execution(model, subject)?;
            if stream.events.is_empty() {
                // A subject with no records at all (issue #52 Stage 2, `structural_marginalization`
                // can truncate a subject down to this) has nothing to seed or propagate — the
                // eager `seed(active_group)` below would otherwise call
                // `individual_values_with_kappa` with an empty kappa slice even though the model
                // itself declares a nonzero `kappa_dimension()`, which is a spurious dimension
                // mismatch, not a real error: there is no group to seed because there is nothing to
                // simulate.
                return Ok(Vec::new());
            }
            let empty_kappa: [f64; 0] = [];
            let group_kappa = |group: usize| -> &[f64] {
                kappa_by_group.get(group).copied().unwrap_or(&empty_kappa)
            };
            let empty_period: [f64; 0] = [];
            let group_period_kappa = |period_group: usize| -> &[f64] {
                period_by_group
                    .get(period_group)
                    .copied()
                    .unwrap_or(&empty_period)
            };
            // Renamed to avoid shadowing `seed`'s own `group: usize` (occasion-group index)
            // parameter below.
            let group_vector = group;
            let plans = OccasionPlans::new(model, subject, schedule)?;
            let mut feed = OccasionFeed::<ForwardValue>::new(model, &stream, subject, schedule)?;
            if let Some(period_schedule) = period_schedule {
                feed = feed.with_period_schedule(subject, period_schedule)?;
            }
            // Each (occasion, period) pair's dose context is seeded as that pair's own individual
            // parameters are (issue #197: a period's and a group's effects included).
            let contexts = DoseContexts::build(schedule, period_schedule, |group, period| {
                if !model.resolves_doses_at_execution() {
                    return Ok(None);
                }
                let (fixed, random) = plans.of(group).seeds_with_latents_value(
                    eta,
                    group_kappa(group),
                    group_period_kappa(period),
                    group_vector,
                )?;
                Ok(Some(plans.dose_context(
                    group,
                    dose_events::DoseContext::new(fixed, random, 0),
                )))
            })?;
            let mut active_group = feed.first_group()?;
            let mut active_period_group = feed.first_period_group()?;
            let mut covariates = CovariateTrack::new(model, subject)?;
            let seed = |group: usize,
                        period_group: usize,
                        covariates: &CovariateTrack|
             -> Result<(ForwardValue, ForwardValue, Option<ForwardValue>)> {
                let individual = covariates
                    .plan(plans.of(group))?
                    .individual_values_with_kappa_and_period_and_group(
                        eta,
                        group_kappa(group),
                        group_period_kappa(period_group),
                        group_vector,
                    )?;
                Ok((
                    individual.clearance,
                    individual.volume,
                    individual.absorption_rate,
                ))
            };
            let mut rates = crate::OneCompartmentRates::new(seed(
                active_group,
                active_period_group,
                &covariates,
            )?);
            // A baseline is (re)evaluated with the *active* group's kappa: here for the first
            // record's group, and again at every reset below (issue #105).
            let initial = plans
                .of(active_group)
                .initial_state_with_kappa_and_period_and_group_value(
                    eta,
                    group_kappa(active_group),
                    group_period_kappa(active_period_group),
                    group_vector,
                    subject.state_start(),
                )?;
            let mut state = State {
                gut: initial_state::amount_or_zero(&initial, 1, 0),
                central: initial_state::amount_or_zero(&initial, 0, 0),
                infusion_rate: ForwardValue::constant(0.0, 0),
                time: subject.state_start(),
                dual_time: None,
            };
            let mut predictions = Vec::new();
            loop {
                if let Some(at) = covariates.due(feed.changes_due_by()) {
                    propagate(&mut state, at, &rates)?;
                    covariates.advance(at);
                    rates = crate::OneCompartmentRates::new(seed(
                        active_group,
                        active_period_group,
                        &covariates,
                    )?);
                    continue;
                }
                let Some((step, group)) = feed.pop()? else {
                    break;
                };
                let period_group = feed.period_group_of(step.source_row)?;
                if group != active_group || period_group != active_period_group {
                    // The interval ending at the switch belongs to the *outgoing* (occasion,
                    // period) pair: integrate it under that pair's parameters before reseeding
                    // (issue #81 Stage 2a phase 3b's combined reseed rule — see
                    // `OccasionFeed::pop`'s own doc comment).
                    propagate_to(&mut state, &step.time, &rates)?;
                    active_group = group;
                    active_period_group = period_group;
                    rates = crate::OneCompartmentRates::new(seed(
                        active_group,
                        active_period_group,
                        &covariates,
                    )?);
                }
                propagate_to(&mut state, &step.time, &rates)?;
                let has_depot = rates.ka.is_some();
                let Some(slot) = feed.settle(
                    (group, period_group),
                    &contexts,
                    step.slot,
                    &step.time,
                    &mut || crate::one_compartment_amounts(&state, has_depot),
                )?
                else {
                    continue;
                };
                let record = match slot {
                    dose_events::Slot::Action(action) => {
                        crate::apply_one_compartment_action(&mut state, &table, action)?;
                        continue;
                    }
                    dose_events::Slot::Record(record) => record,
                    dose_events::Slot::Deferred(_) => {
                        unreachable!("deferred doses are resolved before the record match")
                    }
                };
                match &record.event {
                    // A state start (issue #303) carries no action: the state already begins at its time.
                    EventKind::StateStart { .. } => {}
                    EventKind::OccasionSwitch { .. } => {}
                    EventKind::Dose { .. }
                    | EventKind::SeriesEvent { .. }
                    | EventKind::CovariateValue { .. }
                    | EventKind::CalendarOrigin { .. }
                    | EventKind::CovariateMeasurement { .. } => {
                        unreachable!("lowered before this point")
                    }
                    EventKind::AnalysisProbe { side } => {
                        if let Some(sink) = probes.as_mut() {
                            let ratio = state.central.divide(&rates.v);
                            sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                                time: record.time,
                                amounts: None,
                                endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                                value: ratio.value(),
                                gradient: ratio.gradient_vector(),
                                side: *side,
                                state: Some(if table.extravascular.is_some() {
                                    vec![state.central.value(), state.gut.value()]
                                } else {
                                    vec![state.central.value()]
                                }),
                                generator: Some(
                                    crate::derived_metrics::probe::LinearGenerator::one_compartment(
                                        rates.k.value(),
                                        rates.ka.as_ref().map(|ka| ka.value()),
                                        rates.v.value(),
                                        state.infusion_rate.value(),
                                    ),
                                ),
                            });
                        }
                    }
                    EventKind::Reset {
                        compartments,
                        assignment,
                        steady_state,
                    } => {
                        let (kappa, period) = (
                            group_kappa(active_group),
                            group_period_kappa(active_period_group),
                        );
                        let baseline = crate::steady_state::with_seeds(
                            plans.of(active_group),
                            crate::steady_state::at_record(
                                model,
                                subject,
                                record,
                                record.time.into(),
                            )?,
                            0,
                            || {
                                plans
                                    .of(active_group)
                                    .seeds_with_kappa_and_period_and_group_value(
                                        eta,
                                        kappa,
                                        period,
                                        group_vector,
                                    )
                            },
                            |time| {
                                plans
                                    .of(active_group)
                                    .initial_state_with_kappa_and_period_and_group_value(
                                        eta,
                                        kappa,
                                        period,
                                        group_vector,
                                        time,
                                    )
                            },
                        )?;
                        for index in initial_state::reset_indices(
                            model,
                            compartments,
                            assignment.as_deref(),
                        )? {
                            let amount = initial_state::amount_or_zero(&baseline, index, 0);
                            let held = match index {
                                0 => &mut state.central,
                                _ => &mut state.gut,
                            };
                            *held = crate::steady_state::after_reset(
                                steady_state.as_deref(),
                                held,
                                amount,
                            );
                        }
                    }
                    EventKind::BolusDose { .. }
                    | EventKind::ExtravascularDose { .. }
                    | EventKind::InfusionStart { .. }
                    | EventKind::InfusionStop { .. } => {
                        crate::apply_one_compartment_static_dose(
                            &mut state,
                            &table,
                            &record.event,
                            |value| ForwardValue::constant(value, 0),
                        )?;
                    }
                    EventKind::Observation { value } => {
                        predictions.push(Prediction {
                            record_values: Default::default(),
                            state: None,
                            clocks: None,
                            subject: subject.subject.clone(),
                            time: record.time,
                            source_row: record.source_row,
                            endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                            prediction: state.central.divide(&rates.v).value(),
                            record_state: PredictionRecordState::Observed,
                            observation: Some(*value),
                            lloq: None,
                            uloq: None,
                            exclusion_reason: None,
                            lag: None,
                            summary: None,
                        });
                    }
                    EventKind::CensoredObservation { lloq, uloq, .. } => {
                        predictions.push(Prediction {
                            record_values: Default::default(),
                            state: None,
                            clocks: None,
                            subject: subject.subject.clone(),
                            time: record.time,
                            source_row: record.source_row,
                            endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                            prediction: state.central.divide(&rates.v).value(),
                            record_state: PredictionRecordState::Censored,
                            observation: None,
                            lloq: *lloq,
                            uloq: *uloq,
                            exclusion_reason: None,
                            lag: None,
                            summary: None,
                        });
                    }
                    EventKind::AggregateObservation {
                        value, lloq, uloq, ..
                    } => {
                        predictions.push(Prediction {
                            record_values: Default::default(),
                            state: None,
                            clocks: None,
                            subject: subject.subject.clone(),
                            time: record.time,
                            source_row: record.source_row,
                            endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                            prediction: state.central.divide(&rates.v).value(),
                            record_state: PredictionRecordState::Aggregate,
                            observation: *value,
                            lloq: *lloq,
                            uloq: *uloq,
                            exclusion_reason: None,
                            lag: None,
                            summary: None,
                        });
                    }
                    EventKind::MissingObservation => {
                        predictions.push(Prediction {
                            record_values: Default::default(),
                            state: None,
                            clocks: None,
                            subject: subject.subject.clone(),
                            time: record.time,
                            source_row: record.source_row,
                            endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                            prediction: state.central.divide(&rates.v).value(),
                            record_state: PredictionRecordState::Missing,
                            observation: None,
                            lloq: None,
                            uloq: None,
                            exclusion_reason: None,
                            lag: None,
                            summary: None,
                        });
                    }
                    EventKind::ExcludedObservation { value, reason } => {
                        predictions.push(Prediction {
                            record_values: Default::default(),
                            state: None,
                            clocks: None,
                            subject: subject.subject.clone(),
                            time: record.time,
                            source_row: record.source_row,
                            endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                            prediction: state.central.divide(&rates.v).value(),
                            record_state: PredictionRecordState::Excluded,
                            observation: *value,
                            lloq: None,
                            uloq: None,
                            exclusion_reason: Some(reason.clone()),
                            lag: None,
                            summary: None,
                        });
                    }
                }
            }
            crate::record_data::attach_record_data(model, subject, predictions.iter_mut())?;
            Ok(predictions)
        }
        // A `generic_ode` on the matrix-exponential backend (issue #139) runs the closed-form
        // kernels' occasion loop below.
        CompiledComponent::GenericOde(_)
            if !crate::generic_ode_exponential::selected(model, generic_ode_solver) =>
        {
            crate::ode::simulate_subject_ode_occasion_aware_forward_and_group(
                model,
                subject,
                schedule,
                period_schedule,
                latent,
                group,
                generic_ode_solver,
                probes,
                None,
            )
        }
        CompiledComponent::OneCompartmentMichaelisMenten(_)
        | CompiledComponent::OneCompartmentZeroOrderElimination(_)
        | CompiledComponent::MatrixExponential(_)
        | CompiledComponent::MammillaryLinear(_)
        | CompiledComponent::TransitAbsorptionLinear(_)
        | CompiledComponent::GenericOde(_) => {
            // One loop per kernel, shared with the second-order pass; only the seeding differs.
            let seeder = crate::occasion_kernel_loops::ValueSeeder {
                plans: OccasionPlans::new(model, subject, schedule)?,
                latents: crate::occasion_kernel_loops::Latents {
                    eta,
                    kappa_by_group: &kappa_by_group,
                    period_by_group: &period_by_group,
                    group,
                },
            };
            let rows = crate::occasion_kernel_loops::run_closed_form_kernel(
                model,
                subject,
                schedule,
                period_schedule,
                &seeder,
                probes,
            )?;
            let mut predictions: Vec<Prediction> = rows.into_iter().map(|(p, _)| p).collect();
            crate::record_data::attach_record_data(model, subject, predictions.iter_mut())?;
            Ok(predictions)
        }
    }
}

/// One value-only occasion-aware pass over a probe-bearing `subject` (issue #100): the runtime
/// trajectory reads and the ordinary predictions of the same execution. `schedule` and
/// `period_schedule` must be built from this very `subject`, so each probe is read under the
/// occasion and period draw in force at its own position in the total event order.
pub(crate) fn evaluate_probes_occasion_aware(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(
    Vec<crate::derived_metrics::probe::TrajectoryPoint>,
    Vec<Prediction>,
)> {
    let mut probes = Vec::new();
    let predictions = simulate_subject_occasion_aware_probing(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        group,
        generic_ode_solver,
        Some(&mut probes),
    )?;
    Ok((probes, predictions))
}

/// Trajectory probes with their exact first-order gradient (issue #65): the first-order sibling of
/// [`evaluate_probes_occasion_aware`]. Each [`TrajectoryPoint`]'s `gradient` is over
/// `[fixed_log; eta; kappa per occasion group; period per period group; group]`, the layout of
/// [`occasion_aware_second_order_pass_with_fixed_and_group`], through that very pass (carried-over
/// state keeps its sensitivity to an earlier occasion's kappa). `schedule` and `period_schedule`
/// must be built from the probe-bearing `subject`.
pub(crate) fn evaluate_probes_occasion_aware_with_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<crate::derived_metrics::probe::TrajectoryPoint>> {
    require_value_kernel(model)?;
    let mut probes = Vec::new();
    occasion_aware_second_order_pass_with_fixed_and_group_probing(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        group,
        generic_ode_solver,
        DerivativeScope::Full,
        model.fixed_parameter_ids.len(),
        Some(&mut probes),
    )?;
    Ok(probes)
}

/// Occasion-aware exact second-order sensitivity (issue #52 Stage 2 phase 3b, second order):
/// each prediction's gradient/Hessian is with respect to the subject's *global* latent vector
/// `[eta; kappa_group_0; ...]`, dimension `latent.len()`, for the one-compartment analytical
/// kernel and `generic_ode`.
///
/// A segment's own cl/v/ka are evaluated once at *local* width `q + r`
/// (`ExecutableModelPlan::second_order_individual_values_with_kappa`, that group's own kappa
/// alongside eta) and immediately `.embed()`-ed (issue #52 Stage 2 phase 1) into the shared
/// global width via that group's `kappa_slot_map`, so `propagate`'s state (also seeded at global
/// width from the start) and every arithmetic operation inside it run at one consistent
/// dimension for the whole subject — carried-over state's derivative with respect to an earlier
/// occasion's kappa is exactly preserved across a later switch, rather than being reset to a
/// fresh local width each segment.
pub fn simulate_subject_occasion_aware_with_second_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<PredictionSecondOrderSensitivity>> {
    simulate_subject_occasion_aware_with_second_order_sensitivities_and_period(
        model,
        subject,
        schedule,
        None,
        latent,
        generic_ode_solver,
    )
}

/// [`simulate_subject_occasion_aware_with_second_order_sensitivities`], threading a period
/// schedule (issue #81 Stage 2a phase 3b).
pub fn simulate_subject_occasion_aware_with_second_order_sensitivities_and_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<PredictionSecondOrderSensitivity>> {
    Ok(occasion_aware_second_order_pass(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
        DerivativeScope::Full,
    )?
    .records
    .into_iter()
    .map(|record| PredictionSecondOrderSensitivity {
        prediction: record.prediction,
        eta_gradient: record.dual.gradient,
        eta_hessian: record.dual.hessian.to_rows(),
    })
    .collect())
}

/// One prediction's joint first-order sensitivity over `[fixed_log; eta; kappa_group_0; ...]`
/// (issue #52 Stage 4 Gate B): the occasion-aware, fixed-effect-inclusive analogue of
/// `simulate_subject_with_sensitivities`'s per-record Jacobian.
#[derive(Debug, Clone)]
pub struct JointOccasionSensitivity {
    pub prediction: Prediction,
    /// `d(prediction)/d(fixed_log)`, length `p`.
    pub fixed_log_gradient: Vec<f64>,
    /// `d(prediction)/d(latent)`, `[eta; kappa_group_0; ...]` order, length `q + r*K`.
    pub latent_gradient: Vec<f64>,
}

/// [`simulate_subject_occasion_aware_with_second_order_sensitivities`]'s sibling with a leading
/// `[fixed_log]` block instead of a bare latent-only pass (issue #52 Stage 4 Gate B): needed
/// because `simulate_subject_with_sensitivities` (the eta-only path's own Jacobian primitive)
/// consumes each subject's raw, unlowered event stream directly and cannot process an
/// occasion-tagged record set at all — an occasion model's fixed/Omega/residual/Pi
/// expected-information blocks all need this occasion-aware Jacobian instead, evaluated either at
/// each subject's own conditional mode (Omega, residual, Pi) or at `latent = 0` (the fixed block,
/// mirroring `expected_fim_eta_zero`'s eta-zero evaluation point). Reuses
/// `occasion_aware_second_order_pass_with_fixed` and discards its curvature — the linearized
/// (Gauss-Newton/REML-style) expected-information blocks this feeds only need the Jacobian, never
/// the Hessian.
pub fn simulate_subject_occasion_aware_with_joint_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<JointOccasionSensitivity>> {
    simulate_subject_occasion_aware_with_joint_sensitivities_and_period(
        model,
        subject,
        schedule,
        None,
        latent,
        generic_ode_solver,
    )
}

/// [`simulate_subject_occasion_aware_with_joint_sensitivities`], threading a period schedule
/// (issue #81 Stage 2a phase 3b).
pub fn simulate_subject_occasion_aware_with_joint_sensitivities_and_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<JointOccasionSensitivity>> {
    let p = model.fixed_parameter_ids.len();
    Ok(occasion_aware_second_order_pass_with_fixed(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
        DerivativeScope::Full,
        p,
    )?
    .records
    .into_iter()
    .map(|record| {
        let g = record.dual.gradient;
        JointOccasionSensitivity {
            prediction: record.prediction,
            fixed_log_gradient: g[..p].to_vec(),
            latent_gradient: g[p..].to_vec(),
        }
    })
    .collect())
}

/// Exact gradient and Hessian of every prediction in the joint `[fixed_log; eta; kappa per
/// occasion group; period kappa per period group]` coordinate at `latent` (issue #315): the
/// occasion-aware analogue of [`crate::simulate_subject_with_joint_second_order_sensitivities`],
/// in the same fixed-effect coordinates (every declared fixed effect through its domain chart),
/// which the first-order Gaussian law of an occasion-level plan reads at `latent = 0`. The same
/// full pass [`simulate_subject_occasion_aware_with_joint_sensitivities_and_period`] reads the
/// gradient of, with its curvature kept.
pub fn simulate_subject_occasion_aware_with_joint_second_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<crate::PredictionJointSecondOrderSensitivity>> {
    let p = model.fixed_parameter_ids.len();
    Ok(occasion_aware_second_order_pass_with_fixed(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
        DerivativeScope::Full,
        p,
    )?
    .records
    .into_iter()
    .map(|record| {
        let width = record.dual.gradient.len();
        crate::PredictionJointSecondOrderSensitivity {
            prediction: record.prediction,
            hessian: (0..width)
                .map(|i| (0..width).map(|j| record.dual.hessian[i][j]).collect())
                .collect(),
            gradient: record.dual.gradient,
            binary_units: None,
        }
    })
    .collect())
}

/// [`JointOccasionSensitivity`], with an additional trailing group-dimensional gradient block
/// (issue #81 axis 1 item C: group + occasion/period combination) — the occasion-aware analogue
/// of `simulate_subject_with_joint_second_order_sensitivities_with_group`'s eta-only
/// `[fixed_log; eta; kappa_group]` Jacobian. `group_information.rs`'s group-hub linearization has
/// no occasion-aware source for its per-record Jacobian rows without this; a
/// `group_occasion_information.rs` sibling needs exactly this shape. Reuses
/// `occasion_aware_second_order_pass_with_fixed_and_group` and discards its curvature, exactly as
/// [`JointOccasionSensitivity`] discards `occasion_aware_second_order_pass_with_fixed`'s.
#[derive(Debug, Clone)]
pub struct JointOccasionGroupSensitivity {
    pub prediction: Prediction,
    /// `d(prediction)/d(fixed_log)`, length `p`.
    pub fixed_log_gradient: Vec<f64>,
    /// `d(prediction)/d(latent)`, `[eta; kappa_group_0; ...; period]` order, length `q + r*K + s*M`.
    pub latent_gradient: Vec<f64>,
    /// `d(prediction)/d(group)`, length `group_dim`.
    pub group_gradient: Vec<f64>,
}

/// [`simulate_subject_occasion_aware_with_joint_sensitivities_and_period`]'s group-aware sibling
/// (issue #81 axis 1 item C phase C-ix): see [`JointOccasionGroupSensitivity`].
pub fn simulate_subject_occasion_aware_with_joint_sensitivities_and_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<JointOccasionGroupSensitivity>> {
    let p = model.fixed_parameter_ids.len();
    let n = latent.len();
    Ok(occasion_aware_second_order_pass_with_fixed_and_group(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        group,
        generic_ode_solver,
        DerivativeScope::Full,
        p,
    )?
    .records
    .into_iter()
    .map(|record| {
        let g = record.dual.gradient;
        JointOccasionGroupSensitivity {
            prediction: record.prediction,
            fixed_log_gradient: g[..p].to_vec(),
            latent_gradient: g[p..p + n].to_vec(),
            group_gradient: g[p + n..].to_vec(),
        }
    })
    .collect())
}

/// Both kernels' second-order occasion-aware pass: the full global-width pass
/// (`DerivativeScope::Full`, what [`simulate_subject_occasion_aware_with_second_order_sensitivities`]
/// returns), or a truncated pass (`DerivativeScope::Truncated { lookahead }`, issue #52 Stage 2;
/// `lookahead = 0` is `block_elimination`'s washout truncation). The truncated pass runs every dual
/// at local width `q + (lookahead + 1)·r + s` (`[eta; kappa of the last lookahead + 1 occasion
/// segments; the single active period's own period-kappa]`, the active occasion's kappa last —
/// issue #81 Stage 2a phase 5 generalizes this one tier, with the period tail *not* windowed by
/// `lookahead`: `s = 0` degenerates exactly to the pre-phase-5 `q + (lookahead + 1)·r`). At an
/// occasion switch the carried state's derivatives are dropped in the oldest kappa block, the
/// rest shift one block older, the entering group takes the last one, and the period tail also
/// resets (an occasion switch always starts a fresh period sub-schedule too); at a period-only
/// switch (occasion unchanged) only the period tail resets, since periods nest *inside* an
/// occasion and do not carry their own lookahead here — see
/// `crate::ode::simulate_subject_ode_occasion_aware_second_order_pass` for the matching
/// `generic_ode` treatment and the meaning of `dropped_carry_over_sensitivity`. `period_schedule`
/// (issue #81 Stage 2a phase 3b) is `None` for every occasion-only caller, including every
/// `Truncated`-scope caller before phase 5, and `Some` for a period-block model under any scope
/// from phase 5 on.
pub(crate) fn occasion_aware_second_order_pass(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    scope: DerivativeScope,
) -> Result<OccasionSecondOrderPass> {
    occasion_aware_second_order_pass_with_fixed(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
        scope,
        0,
    )
}

/// [`occasion_aware_second_order_pass`] with an optional leading block of `fixed_dim` fixed-effect
/// coordinates (issue #52 Stage 4): every dual then runs at width `fixed_dim + q + r·K` in the
/// order `[fixed_log; eta; kappa_group_0; ...]`, with each estimated fixed effect seeded through
/// its domain chart exactly as the eta-only joint carrier seeds it
/// (`ExecutableModelPlan::joint_second_order_individual_values`). `fixed_dim = 0` is the plain
/// latent-only pass, bit for bit. Only `DerivativeScope::Full` supports a fixed prefix: the
/// truncated passes are latent-treatment approximations whose dropped-block bookkeeping is
/// indexed from the eta block, and a population closure has no use for them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn occasion_aware_second_order_pass_with_fixed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    scope: DerivativeScope,
    fixed_dim: usize,
) -> Result<OccasionSecondOrderPass> {
    occasion_aware_second_order_pass_with_fixed_and_group(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        &[],
        generic_ode_solver,
        scope,
        fixed_dim,
    )
}

/// [`occasion_aware_second_order_pass_with_fixed`], with an additional trailing `group`-dimensional
/// block appended after the entire `[eta; kappa; period]` latent window (issue #81 axis 1 item C:
/// group + occasion/period combination) — the subject's own resolved group vector, constant
/// across the whole subject (never switches, unlike kappa/period), mirroring
/// `crate::ode::simulate_subject_ode_occasion_aware_second_order_pass_with_fixed_and_group`'s own
/// contract for the `generic_ode` kernel. `group.is_empty()` is bit-for-bit the pre-item-C
/// behavior (the only difference from the un-suffixed function is this possibly-empty trailing
/// block), which is how every existing call site stays unchanged. `group` non-empty requires
/// `DerivativeScope::Full` (mirroring `fixed_dim`'s own restriction): this pass has no
/// truncated/washout treatment of a combined group+occasion/period latent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn occasion_aware_second_order_pass_with_fixed_and_group(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    scope: DerivativeScope,
    fixed_dim: usize,
) -> Result<OccasionSecondOrderPass> {
    occasion_aware_second_order_pass_with_fixed_and_group_probing(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        group,
        generic_ode_solver,
        scope,
        fixed_dim,
        None,
    )
}

/// [`occasion_aware_second_order_pass_with_fixed_and_group`] that also answers runtime-only
/// `EventKind::AnalysisProbe` records (issue #65): each pushes a `TrajectoryPoint` whose
/// `gradient` is the endpoint read-out's gradient at this pass's global width,
/// `[fixed_log; eta; kappa per group; period per period group; group]`, never a `Prediction`.
/// `probes` requires `DerivativeScope::Full` (a truncated window has no global slot to report).
#[allow(clippy::too_many_arguments)]
pub(crate) fn occasion_aware_second_order_pass_with_fixed_and_group_probing(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    scope: DerivativeScope,
    fixed_dim: usize,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<OccasionSecondOrderPass> {
    occasion_aware_second_order_pass_over(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        group,
        generic_ode_solver,
        scope,
        fixed_dim,
        probes,
        CarrierChoice::ByWidth,
    )
}

/// [`occasion_aware_second_order_pass_with_fixed_and_group_probing`] over the carrier `carrier`
/// selects for the pass's width (issue #17). Production passes `CarrierChoice::ByWidth`; the
/// dynamic choice is the reference the fixed-width carrier is held to. A `generic_ode` pass runs
/// its own augmented solve whatever the choice.
#[allow(clippy::too_many_arguments)]
pub(crate) fn occasion_aware_second_order_pass_over(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    scope: DerivativeScope,
    fixed_dim: usize,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    carrier: CarrierChoice,
) -> Result<OccasionSecondOrderPass> {
    // This subject's own covariates: the occasion drives bind them themselves, so every caller
    // (occasion-only and group + occasion, simulation, objective, derivatives, information)
    // scores each subject at its own value (issue #262).
    let bound = crate::covariates::bind_subject_covariates(model, subject)?;
    let model = bound.as_ref().unwrap_or(model);
    if probes.is_some() && !matches!(scope, DerivativeScope::Full) {
        return Err(MantraError::Unsupported(
            "probe gradients need the full global-width derivative scope".into(),
        ));
    }
    debug_assert!(group.is_empty() || matches!(scope, DerivativeScope::Full));
    if crate::occasion_kernel_loops::covers(model)
        || crate::generic_ode_exponential::selected(model, generic_ode_solver)
    {
        // Issue #100: the closed-form kernels run their own forward loop at the global width
        // (exact carry-over); a truncated scope would need per-kernel dropped-block bookkeeping.
        if !matches!(scope, DerivativeScope::Full) {
            return Err(MantraError::Unsupported(
                "the truncated occasion derivative scopes (block elimination, washout, lookahead) \
are implemented for the one-compartment analytical and generic_ode kernels only; this kernel runs \
the full global-width pass (issue #100)"
                    .into(),
            ));
        }
        let (eta, kappa_by_group, period_by_group) =
            split_latent(model, schedule, period_schedule, latent)?;
        if group.len() != model.group_dimension() {
            return Err(MantraError::Validation(format!(
                "group dimension {} does not match the compiled group chain's dimension {}",
                group.len(),
                model.group_dimension()
            )));
        }
        return crate::occasion_kernel_loops::second_order_pass(
            model,
            subject,
            schedule,
            period_schedule,
            crate::occasion_kernel_loops::Latents {
                eta,
                kappa_by_group: &kappa_by_group,
                period_by_group: &period_by_group,
                group,
            },
            latent.len(),
            fixed_dim,
            probes,
            carrier,
        );
    }
    require_supported_kernel(model)?;
    if fixed_dim > 0 && !matches!(scope, DerivativeScope::Full) {
        return Err(MantraError::Unsupported(
            "a fixed-effect prefix on the occasion-aware second-order pass requires the full \
derivative scope; truncated passes are latent-only"
                .into(),
        ));
    }
    let (eta, kappa_by_group, period_by_group) =
        split_latent(model, schedule, period_schedule, latent)?;
    let n = latent.len();
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let s = model.period_dimension();
    let group_dim = model.group_dimension();
    if group.len() != group_dim {
        return Err(MantraError::Validation(format!(
            "group dimension {} does not match the compiled group chain's dimension {group_dim}",
            group.len()
        )));
    }
    let width = fixed_dim + scope.width(q, r, s, n) + group_dim;
    // Renamed to avoid shadowing the closures below, which reuse `group: usize` for an occasion
    // group index (mirroring `simulate_subject_ode_occasion_aware_second_order_pass_with_fixed_
    // and_group`'s own reasoning for the identical rename).
    let group_vector = group;
    match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) => {
            let stream = dose_events::events_for_execution(model, subject)?;
            if stream.events.is_empty() {
                // See the matching guard in `simulate_subject_occasion_aware`: nothing to seed or
                // propagate when a subject (post-`structural_marginalization` truncation) has no
                // records at all.
                return Ok(OccasionSecondOrderPass {
                    records: Vec::new(),
                    dropped_carry_over_sensitivity: Vec::new(),
                    normalized_dropped_carry_over_sensitivity: Vec::new(),
                });
            }
            let mut truncation = TruncationRecord::default();
            let rows = run_second_order_raised(
                OneCompartmentOccasionPass {
                    model,
                    subject,
                    schedule,
                    period_schedule,
                    stream: &stream,
                    eta,
                    kappa_by_group: &kappa_by_group,
                    period_by_group: &period_by_group,
                    group_vector,
                    scope,
                    fixed_dim,
                    width,
                    probes,
                    truncation: &mut truncation,
                },
                carrier,
            )?;
            debug_assert_eq!(rows.len(), truncation.live.len());
            let mut records: Vec<OccasionSecondOrderRecord> = rows
                .into_iter()
                .zip(truncation.live)
                .map(
                    |((prediction, dual, binary_units), (live_groups, live_period_groups))| {
                        OccasionSecondOrderRecord {
                            prediction,
                            dual,
                            live_groups,
                            live_period_groups,
                            binary_units,
                        }
                    },
                )
                .collect();
            crate::record_data::attach_record_data(
                model,
                subject,
                records.iter_mut().map(|record| &mut record.prediction),
            )?;
            Ok(OccasionSecondOrderPass {
                records,
                dropped_carry_over_sensitivity: truncation.dropped_carry_over_sensitivity,
                normalized_dropped_carry_over_sensitivity: truncation
                    .normalized_dropped_carry_over_sensitivity,
            })
        }
        CompiledComponent::GenericOde(_) => {
            crate::ode::simulate_subject_ode_occasion_aware_second_order_pass_with_fixed_and_group(
                model,
                subject,
                schedule,
                period_schedule,
                latent,
                group_vector,
                generic_ode_solver,
                crate::telemetry::SolveOrder::Second,
                scope,
                fixed_dim,
                probes,
            )
        }
        _ => unreachable!("require_supported_kernel already rejected every other kernel"),
    }
}

type LiveAtRecord = (Vec<Option<usize>>, Vec<Option<usize>>);

/// What a truncated pass records beside its predictions: the live groups at each record and the
/// carry-over sensitivity each switch dropped. All empty for the full scope.
#[derive(Default)]
struct TruncationRecord {
    /// Per record, `(live_groups, live_period_groups)` of [`OccasionSecondOrderRecord`].
    live: Vec<LiveAtRecord>,
    dropped_carry_over_sensitivity: Vec<f64>,
    normalized_dropped_carry_over_sensitivity: Vec<f64>,
}

/// The one-compartment occasion-aware second-order pass over one subject, seeded per (occasion
/// group, period group) and ready to run over any carrier (issue #17). The seeds are built over
/// the dynamic carrier, embedded into the pass's width, and copied into the carrier the loop
/// runs over; the truncated scopes' block moves go through the carrier's entry accessors.
struct OneCompartmentOccasionPass<'a> {
    model: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    schedule: &'a SubjectOccasionSchedule,
    period_schedule: Option<&'a SubjectPeriodSchedule>,
    stream: &'a crate::prepared::ExecutionStream<'a>,
    eta: &'a [f64],
    kappa_by_group: &'a [&'a [f64]],
    period_by_group: &'a [&'a [f64]],
    group_vector: &'a [f64],
    scope: DerivativeScope,
    fixed_dim: usize,
    width: usize,
    probes: Option<&'a mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    truncation: &'a mut TruncationRecord,
}

impl SecondOrderPass for OneCompartmentOccasionPass<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
        let Self {
            model,
            subject,
            schedule,
            period_schedule,
            stream,
            eta,
            kappa_by_group,
            period_by_group,
            group_vector,
            scope,
            fixed_dim,
            width,
            mut probes,
            truncation,
        } = self;
        let table = model.kernel.route_table();
        let plans = OccasionPlans::new(model, subject, schedule)?;
        let q = model.eta_dimension();
        let r = model.kappa_dimension();
        let k = schedule.group_count();
        let s = model.period_dimension();
        let group_dim = model.group_dimension();
        let m = period_schedule.map_or(0, SubjectPeriodSchedule::group_count);
        let empty_kappa: [f64; 0] = [];
        let group_kappa =
            |group: usize| -> &[f64] { kappa_by_group.get(group).copied().unwrap_or(&empty_kappa) };
        let empty_period: [f64; 0] = [];
        let group_period_kappa = |period_group: usize| -> &[f64] {
            period_by_group
                .get(period_group)
                .copied()
                .unwrap_or(&empty_period)
        };
        let embed_local = |local: SecondOrderDual, slot_map: &[usize]| match scope {
            DerivativeScope::Full => local.embed(slot_map, width),
            DerivativeScope::Truncated { .. } if local.gradient.len() == width => local,
            DerivativeScope::Truncated {
                lookahead,
                period_lookahead,
            } => {
                // `local`'s own width tells us what it carries: `q + r` for a kappa-only local
                // (e.g. a dose context, deliberately period-blind — issue #99's dose-context
                // keying stays occasion-group-only) or `q + r + s` for a period-aware
                // individual-parameter/baseline seed (`period_slot_map`'s local layout,
                // kappa then period). Kappa always lands at the *newest* kappa-window
                // position; a period tail, if present, always lands at the *last* block of the
                // (possibly windowed) period window, right after the whole kappa window
                // (issue #81 Stage 2a phase 7; `period_lookahead = 0` degenerates exactly to
                // the pre-phase-7 single fixed tail position).
                let local_width = local.gradient.len();
                let mut active: Vec<usize> = (0..q)
                    .chain(q + lookahead * r..q + (lookahead + 1) * r)
                    .collect();
                if local_width > q + r {
                    let period_tail = q + (lookahead + 1) * r + period_lookahead * s;
                    active.extend(period_tail..period_tail + (local_width - q - r));
                }
                local.embed(&active, width)
            }
        };
        let embed_value = |value: SecondOrderDual, slot_map: &[usize]| embed_local(value, slot_map);
        // The baseline (issue #105) for `(group, period_group)`, embedded exactly like that
        // pair's own individual parameters so its kappa/period sensitivity lands in the right
        // slots. `period_slot_map` degenerates to `kappa_slot_map`'s own output when the model
        // has no period block (`s == 0`), and the period-aware evaluators degenerate to their
        // kappa-only siblings when called with an empty period slice — issue #81 Stage 2a
        // phase 3b never needs a separate period-blind code path here.
        let baseline_seed = |group: usize,
                             period_group: usize,
                             time: mantra_model::clocks::ClockInstant|
         -> Result<Vec<Option<SecondOrderDual>>> {
            if fixed_dim > 0 {
                let local = crate::steady_state::with_seeds(
                    plans.of(group),
                    time,
                    fixed_dim + q + r + s + group_dim,
                    || {
                        plans
                            .of(group)
                            .joint_seeds_with_kappa_and_period_and_group_second_order(
                                eta,
                                group_kappa(group),
                                group_period_kappa(period_group),
                                group_vector,
                            )
                    },
                    |time| {
                        plans
                            .of(group)
                            .joint_initial_state_with_kappa_and_period_and_group_second_order(
                                eta,
                                group_kappa(group),
                                group_period_kappa(period_group),
                                group_vector,
                                time,
                            )
                    },
                )?;
                let slot_map = period_slot_map_with_group(
                    group,
                    period_group,
                    fixed_dim,
                    q,
                    r,
                    k,
                    s,
                    m,
                    group_dim,
                );
                return Ok(local
                    .into_iter()
                    .map(|amount| amount.map(|dual| dual.embed(&slot_map, width)))
                    .collect());
            }
            let local = crate::steady_state::with_seeds(
                plans.of(group),
                time,
                q + r + s + group_dim,
                || {
                    plans
                        .of(group)
                        .seeds_with_kappa_and_period_and_group_second_order(
                            eta,
                            group_kappa(group),
                            group_period_kappa(period_group),
                            group_vector,
                        )
                },
                |time| {
                    plans
                        .of(group)
                        .initial_state_with_kappa_and_period_and_group_second_order(
                            eta,
                            group_kappa(group),
                            group_period_kappa(period_group),
                            group_vector,
                            time,
                        )
                },
            )?;
            let slot_map =
                period_slot_map_with_group(group, period_group, 0, q, r, k, s, m, group_dim);
            Ok(local
                .into_iter()
                .map(|amount| amount.map(|dual| embed_local(dual, &slot_map)))
                .collect())
        };
        let baseline = |group: usize,
                        period_group: usize,
                        time: mantra_model::clocks::ClockInstant|
         -> Result<Vec<Option<C>>> {
            Ok(lower_initial(baseline_seed(group, period_group, time)?))
        };
        let mut covariates = CovariateTrack::new(model, subject)?;
        let seed_values =
            |group: usize,
             period_group: usize,
             covariates: &CovariateTrack|
             -> Result<(SecondOrderDual, SecondOrderDual, Option<SecondOrderDual>)> {
                // A series-backed covariate changes the values at a breakpoint, never the slots
                // they are embedded into (issue #245).
                let plan = covariates.plan(plans.of(group))?;
                if fixed_dim > 0 {
                    // Joint carrier: fixed effects are live coordinates, seeded through their
                    // domain charts at local width `p + q + r + s + group_dim` and embedded
                    // exactly like the latent-only case, with the fixed and group blocks mapping
                    // identically in every occasion group (issue #81 axis 1 item C: a group draw
                    // never switches mid-subject, so it needs no per-instance embedding either).
                    let local = plan
                        .joint_second_order_individual_values_with_kappa_and_period_and_group(
                            eta,
                            group_kappa(group),
                            group_period_kappa(period_group),
                            group_vector,
                        )?;
                    let slot_map = period_slot_map_with_group(
                        group,
                        period_group,
                        fixed_dim,
                        q,
                        r,
                        k,
                        s,
                        m,
                        group_dim,
                    );
                    let embed_joint = |value: SecondOrderDual| value.embed(&slot_map, width);
                    return Ok((
                        embed_joint(local.clearance),
                        embed_joint(local.volume),
                        local.absorption_rate.map(embed_joint),
                    ));
                }
                let local = plan.second_order_individual_values_with_kappa_and_period_and_group(
                    eta,
                    group_kappa(group),
                    group_period_kappa(period_group),
                    group_vector,
                )?;
                let slot_map =
                    period_slot_map_with_group(group, period_group, 0, q, r, k, s, m, group_dim);
                Ok((
                    embed_value(local.clearance, &slot_map),
                    embed_value(local.volume, &slot_map),
                    local
                        .absorption_rate
                        .map(|value| embed_value(value, &slot_map)),
                ))
            };
        let seed = |group: usize,
                    period_group: usize,
                    covariates: &CovariateTrack|
         -> Result<(C, C, Option<C>)> {
            let (clearance, volume, absorption_rate) =
                seed_values(group, period_group, covariates)?;
            Ok((
                C::lower(clearance),
                C::lower(volume),
                absorption_rate.map(C::lower),
            ))
        };
        // Each (occasion, period) pair's dose context is seeded like that pair's own individual
        // parameters and embedded through the same slot map (issues #99, #197), so a resolved
        // dose quantity carries its sensitivities to the pair's own kappa and period effects and
        // to earlier groups' carried state.
        let contexts = DoseContexts::build(schedule, period_schedule, |group, period_group| {
            if !model.resolves_doses_at_execution() {
                return Ok(None);
            }
            let slot_map = period_slot_map_with_group(
                group,
                period_group,
                fixed_dim,
                q,
                r,
                k,
                s,
                m,
                group_dim,
            );
            let (mut fixed, mut random) = if fixed_dim > 0 {
                plans
                    .of(group)
                    .joint_seeds_with_kappa_and_period_and_group_second_order(
                        eta,
                        group_kappa(group),
                        group_period_kappa(period_group),
                        group_vector,
                    )?
            } else {
                plans
                    .of(group)
                    .seeds_with_kappa_and_period_and_group_second_order(
                        eta,
                        group_kappa(group),
                        group_period_kappa(period_group),
                        group_vector,
                    )?
            };
            for value in fixed.values_mut().chain(random.values_mut()) {
                *value = if fixed_dim > 0 {
                    value.embed(&slot_map, width)
                } else {
                    embed_local(value.clone(), &slot_map)
                };
            }
            Ok(Some(lower_dose_context(plans.dose_context(
                group,
                dose_events::DoseContext::new(fixed, random, width),
            ))))
        })?;
        let mut feed = OccasionFeed::<C>::new(model, stream, subject, schedule)?;
        if let Some(period_schedule) = period_schedule {
            feed = feed.with_period_schedule(subject, period_schedule)?;
        }
        let mut active_group = feed.first_group()?;
        let mut active_period_group = feed.first_period_group()?;
        let mut rates =
            crate::OneCompartmentRates::new(seed(active_group, active_period_group, &covariates)?);
        let initial = baseline(
            active_group,
            active_period_group,
            subject.state_start().into(),
        )?;
        let mut state = State {
            gut: initial_state::amount_or_zero(&initial, 1, width),
            central: initial_state::amount_or_zero(&initial, 0, width),
            infusion_rate: C::constant(0.0, width),
            time: subject.state_start(),
            dual_time: None,
        };
        let mut sensitivities: Vec<(Prediction, C)> = Vec::new();
        let mut live_at_record = Vec::new();
        let mut dropped_carry_over_sensitivity = Vec::new();
        let mut carry_over = CarryOverTracker::default();
        let (lookahead, period_lookahead) = match scope {
            DerivativeScope::Full => (0, 0),
            DerivativeScope::Truncated {
                lookahead,
                period_lookahead,
            } => (lookahead, period_lookahead),
        };
        let kappa_window_width = (lookahead + 1) * r;
        let period_window_width = (period_lookahead + 1) * s;
        let mut live = match scope {
            DerivativeScope::Full => None,
            DerivativeScope::Truncated { .. } => Some(LiveSegments::new(
                lookahead,
                period_lookahead,
                active_group,
                active_period_group,
            )),
        };
        let mut push = |sensitivities: &mut Vec<(Prediction, C)>,
                        live: &Option<LiveSegments>,
                        subject: &SubjectEvents,
                        record: &mantra_data::EventRecord,
                        record_state: PredictionRecordState,
                        observation: Option<f64>,
                        lloq: Option<f64>,
                        uloq: Option<f64>,
                        exclusion_reason: Option<String>,
                        ratio: &C|
         -> Result<()> {
            sensitivities.push((
                Prediction {
                    record_values: Default::default(),
                    state: None,
                    clocks: None,
                    subject: subject.subject.clone(),
                    time: record.time,
                    source_row: record.source_row,
                    endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                    prediction: ratio.value(),
                    record_state,
                    observation,
                    lloq,
                    uloq,
                    exclusion_reason,
                    lag: None,
                    summary: None,
                },
                ratio.clone(),
            ));
            live_at_record.push((
                live.as_ref()
                    .map(|live| live.groups.clone())
                    .unwrap_or_default(),
                live.as_ref()
                    .map(|live| live.period_groups.clone())
                    .unwrap_or_default(),
            ));
            Ok(())
        };
        loop {
            if let Some(at) = covariates.due(feed.changes_due_by()) {
                propagate(&mut state, at, &rates)?;
                covariates.advance(at);
                rates = crate::OneCompartmentRates::new(seed(
                    active_group,
                    active_period_group,
                    &covariates,
                )?);
                continue;
            }
            let Some((step, group)) = feed.pop()? else {
                break;
            };
            if !matches!(scope, DerivativeScope::Full) {
                dose_events::refuse_moving_instant_in_truncated_scope(&step.time, step.source_row)?;
            }
            let period_group = feed.period_group_of(step.source_row)?;
            if group != active_group || period_group != active_period_group {
                // The interval ending at the switch belongs to the *outgoing* (occasion,
                // period) pair: integrate it under that pair's parameters before reseeding
                // (issue #81 Stage 2a phase 3b's combined reseed rule — see
                // `OccasionFeed::pop`'s own doc comment). The carry-over/live-segment
                // bookkeeping below is Truncated-scope-only: the kappa window shifts, and is
                // dropped from, only on a genuine occasion switch (issue #81 Stage 2a phase 5)
                // — a period-only switch (occasion unchanged) leaves it untouched. The period
                // window shifts on a period-only switch exactly like the kappa window's own
                // mechanism, but resets to a single fresh block on an occasion switch, since a
                // period group never spans two occasions (issue #81 Stage 2a phase 7).
                propagate_to(&mut state, &step.time, &rates)?;
                carry_over.observe([&state.gut, &state.central]);
                let occasion_changed = group != active_group;
                if let Some(live) = &mut live {
                    if occasion_changed {
                        let mut dropped = carry_over.drop_at_switch(
                            [&mut state.gut, &mut state.central],
                            q,
                            r,
                            kappa_window_width,
                        );
                        shift_kappa_blocks(&mut state.infusion_rate, q, r, kappa_window_width);
                        if s > 0 {
                            let period_dropped = carry_over.merge_period_reset(
                                [&mut state.gut, &mut state.central],
                                q + kappa_window_width,
                                period_window_width,
                            );
                            dropped = dropped.max(period_dropped);
                            shift_kappa_blocks(
                                &mut state.infusion_rate,
                                q + kappa_window_width,
                                period_window_width,
                                period_window_width,
                            );
                        }
                        dropped_carry_over_sensitivity.push(dropped);
                        live.enter(group, period_group);
                    } else if s > 0 {
                        let dropped = carry_over.drop_period_at_switch(
                            [&mut state.gut, &mut state.central],
                            q + kappa_window_width,
                            s,
                            period_window_width,
                        );
                        dropped_carry_over_sensitivity.push(dropped);
                        shift_kappa_blocks(
                            &mut state.infusion_rate,
                            q + kappa_window_width,
                            s,
                            period_window_width,
                        );
                        live.enter_period_only(period_group);
                    }
                }
                active_group = group;
                active_period_group = period_group;
                rates = crate::OneCompartmentRates::new(seed(
                    active_group,
                    active_period_group,
                    &covariates,
                )?);
            }
            propagate_to(&mut state, &step.time, &rates)?;
            let has_depot = rates.ka.is_some();
            let Some(slot) = feed.settle(
                (group, period_group),
                &contexts,
                step.slot,
                &step.time,
                &mut || crate::one_compartment_amounts(&state, has_depot),
            )?
            else {
                continue;
            };
            let record = match slot {
                dose_events::Slot::Action(action) => {
                    crate::apply_one_compartment_action(&mut state, &table, action)?;
                    continue;
                }
                dose_events::Slot::Record(record) => record,
                dose_events::Slot::Deferred(_) => {
                    unreachable!("deferred doses are resolved before the record match")
                }
            };
            match &record.event {
                // A state start (issue #303) carries no action: the state already begins at its time.
                EventKind::StateStart { .. } => {}
                EventKind::OccasionSwitch { .. } => {}
                EventKind::Dose { .. }
                | EventKind::SeriesEvent { .. }
                | EventKind::CovariateValue { .. }
                | EventKind::CalendarOrigin { .. }
                | EventKind::CovariateMeasurement { .. } => {
                    unreachable!("lowered before this point")
                }
                EventKind::AnalysisProbe { side } => {
                    if let Some(sink) = probes.as_mut() {
                        let ratio = state.central.divide(&rates.v);
                        sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                            time: record.time,
                            amounts: None,
                            endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                            value: ratio.value(),
                            gradient: ratio.gradient_entries().to_vec(),
                            side: *side,
                            state: Some(if table.extravascular.is_some() {
                                vec![state.central.value(), state.gut.value()]
                            } else {
                                vec![state.central.value()]
                            }),
                            generator: Some(
                                crate::derived_metrics::probe::LinearGenerator::one_compartment(
                                    rates.k.value(),
                                    rates.ka.as_ref().map(|ka| ka.value()),
                                    rates.v.value(),
                                    state.infusion_rate.value(),
                                ),
                            ),
                        });
                    }
                }
                EventKind::Reset {
                    compartments,
                    assignment,
                    steady_state,
                } => {
                    let instant =
                        crate::steady_state::at_record(model, subject, record, record.time.into())?;
                    let reset_baseline = baseline(active_group, active_period_group, instant)?;
                    for index in
                        initial_state::reset_indices(model, compartments, assignment.as_deref())?
                    {
                        let amount = initial_state::amount_or_zero(&reset_baseline, index, width);
                        let held = match index {
                            0 => &mut state.central,
                            _ => &mut state.gut,
                        };
                        *held =
                            crate::steady_state::after_reset(steady_state.as_deref(), held, amount);
                    }
                }
                EventKind::BolusDose { .. }
                | EventKind::ExtravascularDose { .. }
                | EventKind::InfusionStart { .. }
                | EventKind::InfusionStop { .. } => {
                    crate::apply_one_compartment_static_dose(
                        &mut state,
                        &table,
                        &record.event,
                        |value| C::constant(value, width),
                    )?;
                }
                EventKind::Observation { value } => {
                    let ratio = state.central.divide(&rates.v);
                    push(
                        &mut sensitivities,
                        &live,
                        subject,
                        record,
                        PredictionRecordState::Observed,
                        Some(*value),
                        None,
                        None,
                        None,
                        &ratio,
                    )?;
                }
                EventKind::CensoredObservation { lloq, uloq, .. } => {
                    let ratio = state.central.divide(&rates.v);
                    push(
                        &mut sensitivities,
                        &live,
                        subject,
                        record,
                        PredictionRecordState::Censored,
                        None,
                        *lloq,
                        *uloq,
                        None,
                        &ratio,
                    )?;
                }
                EventKind::AggregateObservation {
                    value, lloq, uloq, ..
                } => {
                    let ratio = state.central.divide(&rates.v);
                    push(
                        &mut sensitivities,
                        &live,
                        subject,
                        record,
                        PredictionRecordState::Aggregate,
                        *value,
                        *lloq,
                        *uloq,
                        None,
                        &ratio,
                    )?;
                }
                EventKind::MissingObservation => {
                    let ratio = state.central.divide(&rates.v);
                    push(
                        &mut sensitivities,
                        &live,
                        subject,
                        record,
                        PredictionRecordState::Missing,
                        None,
                        None,
                        None,
                        None,
                        &ratio,
                    )?;
                }
                EventKind::ExcludedObservation { value, reason } => {
                    let ratio = state.central.divide(&rates.v);
                    push(
                        &mut sensitivities,
                        &live,
                        subject,
                        record,
                        PredictionRecordState::Excluded,
                        *value,
                        None,
                        None,
                        Some(reason.clone()),
                        &ratio,
                    )?;
                }
            }
            carry_over.observe([&state.gut, &state.central]);
        }

        truncation.live = live_at_record;
        truncation.dropped_carry_over_sensitivity = dropped_carry_over_sensitivity;
        truncation.normalized_dropped_carry_over_sensitivity = carry_over.normalized();
        Ok(sensitivities)
    }
}

/// Occasion-aware exact gradient and Hessian of the per-subject conditional-mode objective with
/// respect to the subject's global latent vector `[eta; kappa_group_0; ...]` (issue #52 Stage 2
/// phase 4, `joint_laplace`'s core): the same chain-rule assembly as
/// `conditional_nll_gradient_hessian_internal`, but built from
/// `simulate_subject_occasion_aware_with_second_order_sensitivities` and `LatentPrior` (phase 2)
/// in place of the eta-only sensitivity pass and the plain `Omega`-only prior.
///
/// Thin wrapper over [`conditional_nll_occasion_aware_gradient_hessian_and_period`] passing
/// `period_schedule: None` — every other production call site of this function is period-blind and
/// stays that way, so this signature (and its callers) is left untouched (issue #81 Stage 2a
/// phase 4).
#[cfg(test)]
pub(crate) fn conditional_nll_occasion_aware_gradient_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    conditional_nll_occasion_aware_gradient_hessian_and_period(
        model,
        subject,
        schedule,
        None,
        latent,
        generic_ode_solver,
    )
}

/// [`conditional_nll_occasion_aware_gradient_hessian`], threading a period schedule and a
/// period-aware [`LatentPrior`] (issue #81 Stage 2a phase 4).
///
/// The conditional objective in the latent basis, prior included through its inverse. No search
/// evaluates it any more (issue #280: each takes
/// [`occasion_aware_observation_gradient_hessian_and_period`] and adds the prior where it is the
/// identity); the tests keep it as the latent-basis statement those searches are set against.
#[cfg(test)]
pub(crate) fn conditional_nll_occasion_aware_gradient_hessian_and_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    let mut carrier = occasion_aware_observation_gradient_hessian_and_period(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
    )?;
    LatentPrior::new(
        model,
        schedule.group_count(),
        period_schedule.map_or(0, SubjectPeriodSchedule::group_count),
    )?
    .add_to_carrier(latent, &mut carrier)?;
    Ok(carrier)
}

/// The observation term of [`conditional_nll_occasion_aware_gradient_hessian_and_period`]: its
/// value, gradient and Hessian over the latent vector, with no prior (`conditional_nll` holds the
/// observation NLL alone). The prior is added by the caller in whichever basis it works in
/// (issue #280, [`crate::prior_whitening`]).
#[allow(clippy::needless_range_loop)]
pub(crate) fn occasion_aware_observation_gradient_hessian_and_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    let over = |carrier| {
        occasion_aware_observation_gradient_hessian_over(
            model,
            subject,
            schedule,
            period_schedule,
            latent,
            generic_ode_solver,
            carrier,
        )
    };
    // Issue #357: a prediction below `f64`'s range, read by a logarithm, is taken again over the
    // log-space carrier.
    over(CarrierChoice::ByWidth).or_else(|error| {
        crate::log_space::structured_rerun(
            model,
            generic_ode_solver,
            || {
                simulate_subject_occasion_aware_with_period(
                    model,
                    subject,
                    schedule,
                    period_schedule,
                    latent,
                    generic_ode_solver,
                )
            },
            error,
            || over(CarrierChoice::Scaled),
        )
    })
}

/// [`occasion_aware_observation_gradient_hessian_and_period`] over `carrier`.
fn occasion_aware_observation_gradient_hessian_over(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    carrier: CarrierChoice,
) -> Result<SubjectModeCarrier> {
    let n = latent.len();
    let records = occasion_aware_second_order_pass_over(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        &[],
        generic_ode_solver,
        DerivativeScope::Full,
        0,
        None,
        carrier,
    )?
    .records;
    let units: Vec<Option<(i64, f64)>> = records.iter().map(|record| record.binary_units).collect();
    let sensitivities: Vec<PredictionSecondOrderSensitivity> = records
        .into_iter()
        .map(|record| PredictionSecondOrderSensitivity {
            prediction: record.prediction,
            eta_gradient: record.dual.gradient,
            eta_hessian: record.dual.hessian.to_rows(),
        })
        .collect();
    let mut observation_nll_val = 0.0;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    let mut predictions = Vec::with_capacity(sensitivities.len());
    let mut endpoints = crate::objective_decomposition::EndpointTerms::new(model.endpoints.len());
    // Issue #81 axis 3 phase 8: the "latent-only" sibling of the joint carrier above — no residual
    // coordinate is differentiated here, so this mirrors `conditional_nll_gradient_hessian_internal`'s
    // simpler direct-effect-only pattern (lib.rs) rather than the joint carrier's residual-block
    // cross terms.
    let q = model.eta_dimension();
    let kappa_dim = model.kappa_dimension();
    let period_dim = model.period_dimension();
    let kappa_block_width = kappa_dim * schedule.group_count();
    let eta = &latent[..q];
    // `record_group`/`record_period_group` are indexed by a record's *position* in
    // `subject.events`, not by its own `source_row` field value (which is an opaque, caller-
    // assigned provenance identifier — not guaranteed sequential from 0, as
    // `structural_marginalization`'s own tests deliberately exercise). Map `source_row` values
    // (guaranteed unique within one subject) back to position once, rather than per record.
    let position_of_source_row: std::collections::HashMap<usize, usize> = subject
        .events
        .iter()
        .enumerate()
        .map(|(position, event)| (event.source_row, position))
        .collect();
    for (sensitivity, &binary_units) in sensitivities.iter().zip(&units) {
        let endpoint_idx = sensitivity.prediction.endpoint;
        let position = position_of_source_row[&sensitivity.prediction.source_row];
        let og = schedule.record_group[position];
        let pg = period_schedule.map(|ps| ps.record_period_group[position]);
        predictions.push(sensitivity.prediction.clone());
        let bindings: Vec<&CompiledResidualEffectBinding> = model
            .residual_effect_bindings
            .iter()
            .filter(|b| b.endpoint == endpoint_idx)
            .collect();
        // A hidden chain's logit state is read by the forward recursion (issue #385).
        if crate::state_likelihood::reads_state(&sensitivity.prediction)
            && !crate::hidden_markov::is_subject_scored(model.endpoint_residual(endpoint_idx))
        {
            // The likelihood reads the state too (issue #197): the record's NLL as a dual in the
            // latent coordinates, through the prediction and the state the pass carried.
            if !bindings.is_empty() {
                return Err(crate::state_and_binding_refusal());
            }
            let residual = model.endpoint_residual(endpoint_idx);
            let pred = mantra_model::SecondOrderDual {
                value: sensitivity.prediction.prediction,
                gradient: sensitivity.eta_gradient.clone(),
                hessian: mantra_model::FlatSquare::from_rows(&sensitivity.eta_hessian),
            };
            let Some(nll) = crate::state_likelihood::record_nll_mixed_second_order(
                model,
                &sensitivity.prediction,
                residual,
                &pred,
                None,
            )?
            else {
                continue;
            };
            observation_nll_val += nll.value;
            endpoints.record(endpoint_idx, nll.value);
            for (i, row) in hessian.iter_mut().enumerate() {
                gradient[i] += nll.gradient[i];
                for (j, cell) in row.iter_mut().enumerate() {
                    *cell += nll.hessian[i][j];
                }
            }
            continue;
        }
        if bindings.is_empty() {
            let residual = model.endpoint_residual(endpoint_idx);
            if crate::hidden_markov::is_subject_scored(residual) {
                continue;
            }
            let Some((record_nll, d1, d2, scale)) =
                crate::record_nll_derivatives_in(&sensitivity.prediction, residual, binary_units)?
            else {
                continue;
            };
            observation_nll_val += record_nll;
            endpoints.record(endpoint_idx, record_nll);
            // The sensitivities in the units the record's derivatives are held in (issue #356).
            let eta_gradient = crate::in_record_units(&sensitivity.eta_gradient, scale);
            let eta_hessian = crate::rows_in_record_units(&sensitivity.eta_hessian, scale);
            for i in 0..n {
                gradient[i] += d1 * eta_gradient[i];
                for j in 0..n {
                    hessian[i][j] +=
                        d2 * (eta_gradient[i] * eta_gradient[j]) + d1 * eta_hessian[i][j];
                }
            }
            continue;
        }
        for binding in &bindings {
            if binding.level == ResidualEffectLevel::Period && pg.is_none() {
                return Err(MantraError::Validation(
                    "a Period-level residual-effect binding needs a period schedule".into(),
                ));
            }
            if matches!(binding.level, ResidualEffectLevel::Group(_)) {
                return Err(MantraError::Unsupported(
                    "conditional_nll_occasion_aware_gradient_hessian_and_period does not support \
a Group-level residual-effect binding yet (issue #81 axis 3 phase 9)"
                        .into(),
                ));
            }
        }
        let residual = model.resolved_endpoint_residual_occasion_aware(
            endpoint_idx,
            eta,
            &[],
            &latent[q..q + kappa_block_width],
            og,
            &latent[q + kappa_block_width..],
            pg,
        )?;
        if crate::hidden_markov::is_subject_scored(&residual) {
            continue;
        }
        let Some((record_nll, joint_gradient, joint_hessian, scale)) =
            crate::record_nll_joint_derivatives_in(
                &sensitivity.prediction,
                &residual,
                binary_units,
            )?
        else {
            continue;
        };
        observation_nll_val += record_nll;
        endpoints.record(endpoint_idx, record_nll);
        // The sensitivities in the units the record's derivatives are held in (issue #356).
        let eta_gradient = crate::in_record_units(&sensitivity.eta_gradient, scale);
        let eta_hessian = crate::rows_in_record_units(&sensitivity.eta_hessian, scale);
        let effects: Vec<(usize, f64)> = bindings
            .iter()
            .map(|b| (b.scale_index, residual.scale_value(b.scale_index)))
            .collect();
        let (g, h) = crate::likelihood_derivatives::reduce_joint_derivatives_to_effects(
            &joint_gradient,
            &joint_hessian,
            &effects,
        );
        for i in 0..n {
            gradient[i] += g[0] * eta_gradient[i];
            for j in 0..n {
                hessian[i][j] +=
                    h[0][0] * (eta_gradient[i] * eta_gradient[j]) + g[0] * eta_hessian[i][j];
            }
        }
        let latent_index_for = |level: ResidualEffectLevel, effect_index: usize| -> usize {
            match level {
                ResidualEffectLevel::Subject => effect_index,
                ResidualEffectLevel::Occasion => q + og * kappa_dim + effect_index,
                ResidualEffectLevel::Period => {
                    q + kappa_block_width + pg.unwrap() * period_dim + effect_index
                }
                ResidualEffectLevel::Group(_) => unreachable!("rejected above"),
            }
        };
        for (t, binding) in bindings.iter().enumerate() {
            let k = latent_index_for(binding.level.clone(), binding.effect_index);
            gradient[k] += g[1 + t];
            for i in 0..n {
                let cross = h[0][1 + t] * eta_gradient[i];
                hessian[i][k] += cross;
                hessian[k][i] += cross;
            }
            for (u, other) in bindings.iter().enumerate() {
                let other_k = latent_index_for(other.level.clone(), other.effect_index);
                hessian[k][other_k] += h[1 + t][1 + u];
            }
        }
    }
    let (chain_nll, chain_gradient, chain_hessian) =
        crate::hidden_markov::eta_second_order(model, &sensitivities, n, &mut endpoints)?;
    observation_nll_val += chain_nll;
    for i in 0..n {
        gradient[i] += chain_gradient[i];
        for j in 0..n {
            hessian[i][j] += chain_hessian[i][j];
        }
    }
    Ok(SubjectModeCarrier {
        conditional_nll: observation_nll_val,
        gradient,
        hessian,
        predictions,
        endpoints,
    })
}

/// Occasion-aware exact gradient and Hessian of the per-subject conditional-mode objective with
/// respect to the joint `[fixed_log; residual_log; eta; kappa_group_0; ...]` coordinate (issue
/// #52 Stage 4): the occasion-aware sibling of `conditional_nll_joint_gradient_hessian`, and the
/// per-subject carrier a population closure over `(theta, Omega, Pi, sigma)` differentiates
/// through the implicit function theorem. Reuses, rather than re-derives:
/// - [`occasion_aware_second_order_pass_with_fixed`]'s exact structural sensitivities over
///   `[fixed_log; eta; kappa]` (fixed effects seeded through their charts, carry-over across
///   occasion switches preserved at full width),
/// - `likelihood_derivatives`' closed-form joint `(pred, sigma)` NLL derivatives for the residual
///   blocks, with the log-positive chart multipliers applied post hoc exactly as the eta-only
///   joint carrier applies them,
/// - `LatentPrior` for the `Ω ⊕ (I_K ⊗ Π)` prior over the latent block (Omega and Pi themselves are
///   not coordinates here; their cross-derivatives are the population closure's job).
///
/// The latent block of the result is algebraically identical to
/// [`conditional_nll_occasion_aware_gradient_hessian`]'s carrier (same formula, same inputs) —
/// pinned by `joint_carrier_latent_block_matches_the_latent_only_carrier`.
///
/// Thin wrapper over [`conditional_nll_occasion_aware_joint_gradient_hessian_and_period`] passing
/// `period_schedule: None` (issue #81 Stage 2a phase 4).
#[allow(clippy::needless_range_loop)]
pub fn conditional_nll_occasion_aware_joint_gradient_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    conditional_nll_occasion_aware_joint_gradient_hessian_and_period(
        model,
        subject,
        schedule,
        None,
        latent,
        generic_ode_solver,
    )
}

/// [`conditional_nll_occasion_aware_joint_gradient_hessian`], threading a period schedule and a
/// period-aware [`LatentPrior`] (`Ω ⊕ (I_K ⊗ Π) ⊕ (I_M ⊗ Ρ)`, issue #81 Stage 2a phase 4). Still
/// `DerivativeScope::Full` only, exactly as the non-period sibling always was —
/// `occasion_aware_second_order_pass_with_fixed` itself rejects a period block outside `Full` scope
/// (phase 3b-iii), so this function can never reach that guard with anything else.
pub fn conditional_nll_occasion_aware_joint_gradient_hessian_and_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    add_latent_prior_to_joint(
        model,
        schedule,
        period_schedule,
        latent,
        occasion_aware_joint_observation_term_and_period(
            model,
            subject,
            schedule,
            period_schedule,
            latent,
            generic_ode_solver,
        )?,
    )
}

/// Adds the subject's `Ω ⊕ (I_K ⊗ Π) ⊕ (I_M ⊗ Ρ)` prior, in the latent basis, to the latent block
/// (starting at `[fixed_log; residual_log]`'s end) of a joint observation term.
fn add_latent_prior_to_joint(
    model: &ExecutableModelPlan,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    (observation_nll, mut gradient, mut hessian): (f64, Vec<f64>, Vec<Vec<f64>>),
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let offset = model.fixed_parameter_ids.len() + model.residual_parameter_count();
    let n_latent = latent.len();
    let prior = LatentPrior::new(
        model,
        schedule.group_count(),
        period_schedule.map_or(0, SubjectPeriodSchedule::group_count),
    )?;
    let prior_nll = prior.nll(latent)?;
    for (k, value) in prior.gradient(latent)?.into_iter().enumerate() {
        gradient[offset + k] += value;
    }
    let mut prior_hessian = vec![vec![0.0; n_latent]; n_latent];
    prior.hessian_add_into(&mut prior_hessian)?;
    for k in 0..n_latent {
        for l in 0..n_latent {
            hessian[offset + k][offset + l] += prior_hessian[k][l];
        }
    }
    Ok((observation_nll + prior_nll, gradient, hessian))
}

/// The observation term of [`conditional_nll_occasion_aware_joint_gradient_hessian_and_period`]:
/// the same value, gradient and Hessian over `[fixed_log; residual_log; latent]` without the
/// latent prior, which the caller adds in the basis it works in (issue #280,
/// [`crate::prior_whitening`]).
#[allow(clippy::needless_range_loop)]
pub fn occasion_aware_joint_observation_term_and_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    crate::reject_leaf_reads_without_derivative_support(
        model,
        "conditional_nll_occasion_aware_joint_gradient_hessian_and_period",
    )?;
    let over = |carrier| {
        occasion_aware_joint_observation_term_over(
            model,
            subject,
            schedule,
            period_schedule,
            latent,
            generic_ode_solver,
            carrier,
        )
    };
    // Issue #357: a prediction below `f64`'s range, read by a logarithm, is taken again over the
    // log-space carrier.
    over(CarrierChoice::ByWidth).or_else(|error| {
        crate::log_space::structured_rerun(
            model,
            generic_ode_solver,
            || {
                simulate_subject_occasion_aware_with_period(
                    model,
                    subject,
                    schedule,
                    period_schedule,
                    latent,
                    generic_ode_solver,
                )
            },
            error,
            || over(CarrierChoice::Scaled),
        )
    })
}

/// [`occasion_aware_joint_observation_term_and_period`] over `carrier`.
#[allow(clippy::needless_range_loop)]
fn occasion_aware_joint_observation_term_over(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    carrier: CarrierChoice,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_count();
    let n_latent = latent.len();
    let n = p + s + n_latent;
    let chart = model.residual_chart_derivatives();
    let pass = occasion_aware_second_order_pass_over(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        &[],
        generic_ode_solver,
        DerivativeScope::Full,
        p,
        None,
        carrier,
    )?;
    let mut observation_nll_val = 0.0;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    // Pass duals are `[fixed_log; latent]` (width `p + n_latent`); the residual block sits
    // between them in the joint coordinate.
    let struct_index = |k: usize| if k < p { k } else { p + s + (k - p) };
    // Issue #81 axis 3 phase 8: Occasion/Period (and Subject, never previously reachable here
    // either) residual-effect binding support, the occasion-aware sibling of
    // `conditional_nll_joint_gradient_hessian`'s Subject-only chain rule. `og`/`pg` are a record's
    // own active occasion group / (if any) global period group — the exact same values
    // `LatentPrior`/`split_latent` already resolve records against — so a bound coordinate's dual
    // is read from *that* record's own segment of `latent`, not segment 0 regardless of which
    // group is active.
    let q = model.eta_dimension();
    let kappa_dim = model.kappa_dimension();
    let period_dim = model.period_dimension();
    let kappa_block_width = kappa_dim * schedule.group_count();
    let period_offset = q + kappa_block_width;
    let eta = &latent[..q];
    let kappa_all = &latent[q..period_offset];
    let rho_all = &latent[period_offset..];
    // See the identical comment in `conditional_nll_occasion_aware_gradient_hessian_and_period`:
    // `record_group`/`record_period_group` are indexed by position in `subject.events`, not by a
    // record's own (opaque, non-sequential) `source_row` field value.
    let position_of_source_row: std::collections::HashMap<usize, usize> = subject
        .events
        .iter()
        .enumerate()
        .map(|(position, event)| (event.source_row, position))
        .collect();
    for record in &pass.records {
        let position = position_of_source_row[&record.prediction.source_row];
        let og = schedule.record_group[position];
        let pg = period_schedule.map(|ps| ps.record_period_group[position]);
        let effect_value = |level: ResidualEffectLevel, effect_index: usize| -> Result<f64> {
            match level {
                ResidualEffectLevel::Subject => Ok(eta[effect_index]),
                ResidualEffectLevel::Occasion => Ok(kappa_all[og * kappa_dim + effect_index]),
                ResidualEffectLevel::Period => {
                    let pg = pg.ok_or_else(|| {
                        MantraError::Validation(
                            "a Period-level residual-effect binding needs a period schedule".into(),
                        )
                    })?;
                    Ok(rho_all[pg * period_dim + effect_index])
                }
                ResidualEffectLevel::Group(_) => Err(MantraError::Unsupported(
                    "conditional_nll_occasion_aware_joint_gradient_hessian_and_period does not \
support a Group-level residual-effect binding yet (issue #81 axis 3 phase 9)"
                        .into(),
                )),
            }
        };
        // The binding's own coordinate, in the *outer* joint `[fixed; residual; latent]` array —
        // `struct_index` applied to that coordinate's position in the `[fixed; latent]` structural
        // space `pass.records[..].dual` is already indexed over (`p + latent_index`).
        let target_for = |level: ResidualEffectLevel, effect_index: usize| -> Result<usize> {
            let latent_index = match level {
                ResidualEffectLevel::Subject => effect_index,
                ResidualEffectLevel::Occasion => q + og * kappa_dim + effect_index,
                ResidualEffectLevel::Period => {
                    let pg = pg.ok_or_else(|| {
                        MantraError::Validation(
                            "a Period-level residual-effect binding needs a period schedule".into(),
                        )
                    })?;
                    q + kappa_block_width + pg * period_dim + effect_index
                }
                ResidualEffectLevel::Group(_) => {
                    return Err(MantraError::Unsupported(
                        "conditional_nll_occasion_aware_joint_gradient_hessian_and_period does \
not support a Group-level residual-effect binding yet (issue #81 axis 3 phase 9)"
                            .into(),
                    ))
                }
            };
            Ok(struct_index(p + latent_index))
        };
        let endpoint_idx = record.prediction.endpoint;
        let endpoint = &model.endpoints[endpoint_idx];
        if crate::hidden_markov::is_subject_scored(&endpoint.residual) {
            continue;
        }
        let bindings: Vec<&CompiledResidualEffectBinding> = model
            .residual_effect_bindings
            .iter()
            .filter(|b| b.endpoint == endpoint_idx)
            .collect();
        let residual = if bindings.is_empty() {
            std::borrow::Cow::Borrowed(&endpoint.residual)
        } else {
            model.resolved_endpoint_residual_occasion_aware(
                endpoint_idx,
                eta,
                &[],
                kappa_all,
                og,
                rho_all,
                pg,
            )?
        };
        if crate::state_likelihood::reads_state(&record.prediction) {
            // The likelihood reads the state too (issue #197).
            if !bindings.is_empty() {
                return Err(crate::state_and_binding_refusal());
            }
            let coords: Vec<usize> = (0..p + n_latent).map(struct_index).collect();
            let placement = crate::state_likelihood::JointPlacement {
                coords: &coords,
                p,
                residual_start: endpoint.residual_range.start,
                r_local: endpoint.residual_range.len(),
                charts: &chart,
            };
            if let Some(record_nll) = placement.add_second_order(
                model,
                &record.prediction,
                &residual,
                &record.dual.gradient,
                &record.dual.hessian.to_rows(),
                &mut gradient,
                &mut hessian,
            )? {
                observation_nll_val += record_nll;
            }
            continue;
        }
        let Some((record_nll, local_gradient, local_hessian, scale)) =
            crate::record_nll_joint_derivatives_in(
                &record.prediction,
                &residual,
                record.binary_units,
            )?
        else {
            continue;
        };
        observation_nll_val += record_nll;
        // The sensitivities in the units the record's derivatives are held in (issue #356).
        let g = &*crate::in_record_units(&record.dual.gradient, scale);
        let h = &*crate::square_in_record_units(&record.dual.hessian, scale);
        for i in 0..(p + n_latent) {
            gradient[struct_index(i)] += local_gradient[0] * g[i];
            for j in 0..(p + n_latent) {
                hessian[struct_index(i)][struct_index(j)] +=
                    local_hessian[0][0] * (g[i] * g[j]) + local_gradient[0] * h[i][j];
            }
        }
        // `local_*` index this endpoint's own residual parameters; `a`/`b` are the plan-wide
        // residual coordinates (endpoints own disjoint, ordered slices of them). `mult[la]` chains
        // a bound scale's own resolved value back to its *base* coordinate:
        // `d(sigma_eff)/d(sigma_base) = exp(effect)` at fixed `effect`, mirroring
        // `conditional_nll_joint_gradient_hessian`'s identical `mult` exactly.
        let residual_start = endpoint.residual_range.start;
        let r_local = endpoint.residual_range.len();
        let mut mult = vec![1.0; r_local];
        for binding in &bindings {
            mult[binding.scale_index] =
                math::exp(effect_value(binding.level.clone(), binding.effect_index)?);
        }
        for la in 0..r_local {
            let a = residual_start + la;
            gradient[p + a] += local_gradient[1 + la] * mult[la] * chart[a].0;
            for i in 0..(p + n_latent) {
                let cross = local_hessian[0][1 + la] * mult[la] * chart[a].0 * g[i];
                hessian[struct_index(i)][p + a] += cross;
                hessian[p + a][struct_index(i)] += cross;
            }
            for lb in 0..r_local {
                let b = residual_start + lb;
                let value = if la == lb {
                    local_hessian[1 + la][1 + la] * mult[la] * mult[la] * chart[a].0 * chart[a].0
                        + local_gradient[1 + la] * mult[la] * chart[a].1
                } else {
                    local_hessian[1 + la][1 + lb] * mult[la] * mult[lb] * chart[a].0 * chart[b].0
                };
                hessian[p + a][p + b] += value;
            }
        }
        // Issue #81 axis 3 phase 8: each binding's own bound coordinate is a further, direct
        // argument of `sigma_eff = sigma_base * exp(effect)`, independent of the `pred`/`sigma_base`
        // chain above — mirrors `conditional_nll_joint_gradient_hessian`'s identical block.
        for binding in &bindings {
            let la0 = binding.scale_index;
            let sv = residual.scale_value(la0);
            let target = target_for(binding.level.clone(), binding.effect_index)?;
            gradient[target] += local_gradient[1 + la0] * sv;
            hessian[target][target] +=
                local_hessian[1 + la0][1 + la0] * sv * sv + local_gradient[1 + la0] * sv;
            for i in 0..(p + n_latent) {
                let cross = local_hessian[0][1 + la0] * sv * g[i];
                hessian[struct_index(i)][target] += cross;
                hessian[target][struct_index(i)] += cross;
            }
            for la in 0..r_local {
                let a = residual_start + la;
                let mut cross = local_hessian[1 + la][1 + la0] * chart[a].0 * mult[la] * sv;
                if la == la0 {
                    cross += local_gradient[1 + la0] * chart[a].0 * mult[la0];
                }
                hessian[p + a][target] += cross;
                hessian[target][p + a] += cross;
            }
        }
        for (ta, binding_a) in bindings.iter().enumerate() {
            for binding_b in bindings.iter().skip(ta + 1) {
                let (la_a, la_b) = (binding_a.scale_index, binding_b.scale_index);
                let (s_a, s_b) = (residual.scale_value(la_a), residual.scale_value(la_b));
                let cross = local_hessian[1 + la_a][1 + la_b] * s_a * s_b;
                let target_a = target_for(binding_a.level.clone(), binding_a.effect_index)?;
                let target_b = target_for(binding_b.level.clone(), binding_b.effect_index)?;
                hessian[target_a][target_b] += cross;
                hessian[target_b][target_a] += cross;
            }
        }
    }
    let rows: Vec<crate::hidden_markov::JointRow<'_>> = pass
        .records
        .iter()
        .map(|record| crate::hidden_markov::JointRow {
            prediction: &record.prediction,
            gradient: &record.dual.gradient,
            hessian: std::borrow::Cow::Borrowed(&record.dual.hessian),
        })
        .collect();
    let (chain_nll, chain_gradient, chain_hessian) =
        crate::hidden_markov::joint_second_order(model, &rows, p, s, n_latent)?;
    observation_nll_val += chain_nll;
    for i in 0..n {
        gradient[i] += chain_gradient[i];
        for j in 0..n {
            hessian[i][j] += chain_hessian[i][j];
        }
    }
    // A residual relation's dependent slot (issue #98) folds onto its source and auxiliary.
    model
        .residual_fold()
        .fold_gradient_hessian(&mut gradient, &mut hessian, p);
    Ok((observation_nll_val, gradient, hessian))
}

/// [`conditional_nll_occasion_aware_joint_gradient_hessian_and_period`], with an additional
/// trailing `group`-dimensional block appended after the entire `[fixed_log; eta; kappa; period]`
/// joint coordinate (issue #81 axis 1 item C: group + occasion/period combination): exact
/// gradient and Hessian in `[fixed_log; residual_log; eta; kappa; period; group]`, the occasion/
/// period-aware sibling of `conditional_nll_with_group_joint_gradient_hessian`'s own `[fixed_log;
/// residual_log; eta; group]`. Includes the per-subject `Ω ⊕ (I_K ⊗ Π) ⊕ (I_M ⊗ Ρ)` latent prior
/// (unchanged from the occasion/period-only sibling — it is still a subject-private prior);
/// deliberately excludes the group-level `Sigma_group` prior, shared across every member of a
/// group and added exactly once by the group-hub assembly that calls this per-subject function
/// (mirroring `conditional_nll_with_group_joint_gradient_hessian`'s own documented reasoning).
/// Rejects a `hidden_markov_likelihood` endpoint combined with a group block by name, exactly like
/// the group-only sibling — its chain-rule contribution is not group-aware yet, so this function
/// never builds the chain-handling `rows`/`joint_second_order` machinery
/// `conditional_nll_occasion_aware_joint_gradient_hessian_and_period` has, rather than silently
/// running it against a group-extended pass it was never verified against. Issue #81 axis 3 phase
/// 10: resolves a `Subject`/`Occasion`/`Period`/`Group`-level residual-effect binding at each
/// record's own active latent draw, combining phase 8's occasion/period chain rule with phase 9a's
/// `Group` arm — `Group`'s own bound coordinate is `group` itself (a plain argument here, not part
/// of `latent`), so its pass-dual index is `p + n_latent + effect_index`, right after the entire
/// latent block.
pub fn conditional_nll_occasion_aware_with_group_joint_gradient_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    add_latent_prior_to_joint(
        model,
        schedule,
        period_schedule,
        latent,
        occasion_aware_with_group_joint_observation_term(
            model,
            subject,
            schedule,
            period_schedule,
            latent,
            group,
            generic_ode_solver,
        )?,
    )
}

/// The observation term of [`conditional_nll_occasion_aware_with_group_joint_gradient_hessian`],
/// without the subject's latent prior (issue #280).
pub fn occasion_aware_with_group_joint_observation_term(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    occasion_aware_with_group_joint_observation_terms(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        group,
        generic_ode_solver,
    )
    .map(|(nll, gradient, hessian, _)| (nll, gradient, hessian))
}

/// [`occasion_aware_with_group_joint_observation_term`] with the observation term's records by
/// endpoint (issue #225).
#[allow(clippy::needless_range_loop, clippy::type_complexity)]
pub(crate) fn occasion_aware_with_group_joint_observation_terms(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(
    f64,
    Vec<f64>,
    Vec<Vec<f64>>,
    crate::objective_decomposition::EndpointTerms,
)> {
    let over = |carrier| {
        occasion_aware_with_group_joint_observation_terms_over(
            model,
            subject,
            schedule,
            period_schedule,
            latent,
            group,
            generic_ode_solver,
            carrier,
        )
    };
    // Issue #357: a prediction below `f64`'s range, read by a logarithm, is taken again over the
    // log-space carrier.
    over(CarrierChoice::ByWidth).or_else(|error| {
        crate::log_space::structured_rerun(
            model,
            generic_ode_solver,
            || {
                simulate_subject_occasion_aware_with_period_and_group(
                    model,
                    subject,
                    schedule,
                    period_schedule,
                    latent,
                    group,
                    generic_ode_solver,
                )
            },
            error,
            || over(CarrierChoice::Scaled),
        )
    })
}

/// [`occasion_aware_with_group_joint_observation_terms`] over `carrier`.
#[allow(
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::too_many_arguments
)]
fn occasion_aware_with_group_joint_observation_terms_over(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    group: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    carrier: CarrierChoice,
) -> Result<(
    f64,
    Vec<f64>,
    Vec<Vec<f64>>,
    crate::objective_decomposition::EndpointTerms,
)> {
    crate::reject_leaf_reads_without_derivative_support(
        model,
        "conditional_nll_occasion_aware_with_group_joint_gradient_hessian",
    )?;
    crate::group_membership::require_connected_group_tree(
        model,
        "conditional_nll_occasion_aware_with_group_joint_gradient_hessian",
    )?;
    // Where each tier's effects start in `group`, which holds every tier's in the plan's order.
    let tier_start = |tier: usize| -> usize {
        model.group_chain[..tier]
            .iter()
            .map(|above| above.group_effect_ids.len())
            .sum()
    };
    if let Some(kind) = crate::hidden_markov::subject_scored(model) {
        return Err(MantraError::Unsupported(format!(
            "conditional_nll_occasion_aware_with_group_joint_gradient_hessian does not support a \
{kind} together with a group-level random-effect block (issue #81 axis 1 item C): its chain-rule \
contribution is not group-aware yet"
        )));
    }
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_count();
    let n_latent = latent.len();
    let group_dim = model.group_dimension();
    let n = p + s + n_latent + group_dim;
    let chart = model.residual_chart_derivatives();
    let pass = occasion_aware_second_order_pass_over(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        group,
        generic_ode_solver,
        DerivativeScope::Full,
        p,
        None,
        carrier,
    )?;
    let mut observation_nll_val = 0.0;
    let mut endpoints = crate::objective_decomposition::EndpointTerms::new(model.endpoints.len());
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    // Pass duals are `[fixed_log; latent; group]` (width `p + n_latent + group_dim`); the residual
    // block sits between the fixed and latent/group blocks in the joint coordinate — the same
    // `struct_index` shift the occasion/period-only sibling uses, since group simply widens what
    // it means by "latent" here without changing where the residual block itself sits.
    let struct_index = |k: usize| if k < p { k } else { p + s + (k - p) };
    let pq = p + n_latent + group_dim;
    // Issue #81 axis 3 phase 10: Subject/Occasion/Period/Group residual-effect binding support,
    // the group+occasion-aware sibling of `conditional_nll_occasion_aware_joint_gradient_hessian_
    // and_period`'s phase 8 chain rule, itself extended with `conditional_nll_with_group_joint_
    // gradient_hessian`'s phase 9a `Group` arm — `og`/`pg` are a record's own active occasion/
    // period group exactly as phase 8 resolves them; `group` is this subject's shared group-hub
    // draw, already a plain argument of this function (unlike `Subject`/`Occasion`/`Period`, it is
    // not part of `latent` at all, so its own pass-dual index is `p + n_latent + effect_index`,
    // right after the entire latent block).
    let q = model.eta_dimension();
    let kappa_dim = model.kappa_dimension();
    let period_dim = model.period_dimension();
    let kappa_block_width = kappa_dim * schedule.group_count();
    let period_offset = q + kappa_block_width;
    let eta = &latent[..q];
    let kappa_all = &latent[q..period_offset];
    let rho_all = &latent[period_offset..];
    // See the identical comment in `conditional_nll_occasion_aware_joint_gradient_hessian_and_
    // period`: `record_group`/`record_period_group` are indexed by position in `subject.events`,
    // not by a record's own (opaque, non-sequential) `source_row` field value.
    let position_of_source_row: std::collections::HashMap<usize, usize> = subject
        .events
        .iter()
        .enumerate()
        .map(|(position, event)| (event.source_row, position))
        .collect();
    for record in &pass.records {
        let position = position_of_source_row[&record.prediction.source_row];
        let og = schedule.record_group[position];
        let pg = period_schedule.map(|ps| ps.record_period_group[position]);
        let effect_value = |level: ResidualEffectLevel, effect_index: usize| -> Result<f64> {
            match level {
                ResidualEffectLevel::Subject => Ok(eta[effect_index]),
                ResidualEffectLevel::Occasion => Ok(kappa_all[og * kappa_dim + effect_index]),
                ResidualEffectLevel::Period => {
                    let pg = pg.ok_or_else(|| {
                        MantraError::Validation(
                            "a Period-level residual-effect binding needs a period schedule".into(),
                        )
                    })?;
                    Ok(rho_all[pg * period_dim + effect_index])
                }
                ResidualEffectLevel::Group(tier) => Ok(group[tier_start(tier) + effect_index]),
            }
        };
        let target_for = |level: ResidualEffectLevel, effect_index: usize| -> Result<usize> {
            let index = match level {
                ResidualEffectLevel::Subject => p + effect_index,
                ResidualEffectLevel::Occasion => p + q + og * kappa_dim + effect_index,
                ResidualEffectLevel::Period => {
                    let pg = pg.ok_or_else(|| {
                        MantraError::Validation(
                            "a Period-level residual-effect binding needs a period schedule".into(),
                        )
                    })?;
                    p + period_offset + pg * period_dim + effect_index
                }
                ResidualEffectLevel::Group(tier) => p + n_latent + tier_start(tier) + effect_index,
            };
            Ok(struct_index(index))
        };
        let endpoint_idx = record.prediction.endpoint;
        let endpoint = &model.endpoints[endpoint_idx];
        if crate::hidden_markov::is_subject_scored(&endpoint.residual) {
            continue;
        }
        let bindings: Vec<&CompiledResidualEffectBinding> = model
            .residual_effect_bindings
            .iter()
            .filter(|b| b.endpoint == endpoint_idx)
            .collect();
        let residual = if bindings.is_empty() {
            std::borrow::Cow::Borrowed(&endpoint.residual)
        } else {
            model.resolved_endpoint_residual_occasion_aware(
                endpoint_idx,
                eta,
                group,
                kappa_all,
                og,
                rho_all,
                pg,
            )?
        };
        if crate::state_likelihood::reads_state(&record.prediction) {
            // The likelihood reads the state too (issue #197).
            if !bindings.is_empty() {
                return Err(crate::state_and_binding_refusal());
            }
            let coords: Vec<usize> = (0..pq).map(struct_index).collect();
            let placement = crate::state_likelihood::JointPlacement {
                coords: &coords,
                p,
                residual_start: endpoint.residual_range.start,
                r_local: endpoint.residual_range.len(),
                charts: &chart,
            };
            if let Some(record_nll) = placement.add_second_order(
                model,
                &record.prediction,
                &residual,
                &record.dual.gradient,
                &record.dual.hessian.to_rows(),
                &mut gradient,
                &mut hessian,
            )? {
                observation_nll_val += record_nll;
                endpoints.record(endpoint_idx, record_nll);
            }
            continue;
        }
        let Some((record_nll, local_gradient, local_hessian, scale)) =
            crate::record_nll_joint_derivatives_in(
                &record.prediction,
                &residual,
                record.binary_units,
            )?
        else {
            continue;
        };
        observation_nll_val += record_nll;
        endpoints.record(endpoint_idx, record_nll);
        // The sensitivities in the units the record's derivatives are held in (issue #356).
        let g = &*crate::in_record_units(&record.dual.gradient, scale);
        let h = &*crate::square_in_record_units(&record.dual.hessian, scale);
        for i in 0..pq {
            gradient[struct_index(i)] += local_gradient[0] * g[i];
            for j in 0..pq {
                hessian[struct_index(i)][struct_index(j)] +=
                    local_hessian[0][0] * (g[i] * g[j]) + local_gradient[0] * h[i][j];
            }
        }
        // `local_*` index this endpoint's own residual parameters; `a`/`b` are the plan-wide
        // residual coordinates. `mult[la]` chains a bound scale's own resolved value back to its
        // *base* coordinate, mirroring `conditional_nll_occasion_aware_joint_gradient_hessian_and_
        // period`'s identical `mult` exactly.
        let residual_start = endpoint.residual_range.start;
        let r_local = endpoint.residual_range.len();
        let mut mult = vec![1.0; r_local];
        for binding in &bindings {
            mult[binding.scale_index] =
                math::exp(effect_value(binding.level.clone(), binding.effect_index)?);
        }
        for la in 0..r_local {
            let a = residual_start + la;
            gradient[p + a] += local_gradient[1 + la] * mult[la] * chart[a].0;
            for i in 0..pq {
                let cross = local_hessian[0][1 + la] * mult[la] * chart[a].0 * g[i];
                hessian[struct_index(i)][p + a] += cross;
                hessian[p + a][struct_index(i)] += cross;
            }
            for lb in 0..r_local {
                let b = residual_start + lb;
                let value = if la == lb {
                    local_hessian[1 + la][1 + la] * mult[la] * mult[la] * chart[a].0 * chart[a].0
                        + local_gradient[1 + la] * mult[la] * chart[a].1
                } else {
                    local_hessian[1 + la][1 + lb] * mult[la] * mult[lb] * chart[a].0 * chart[b].0
                };
                hessian[p + a][p + b] += value;
            }
        }
        // Issue #81 axis 3 phase 10: each binding's own bound coordinate is a further, direct
        // argument of `sigma_eff = sigma_base * exp(effect)`, independent of the `pred`/`sigma_base`
        // chain above — mirrors `conditional_nll_occasion_aware_joint_gradient_hessian_and_period`'s
        // identical block, generalized with the `Group` arm.
        for binding in &bindings {
            let la0 = binding.scale_index;
            let sv = residual.scale_value(la0);
            let target = target_for(binding.level.clone(), binding.effect_index)?;
            gradient[target] += local_gradient[1 + la0] * sv;
            hessian[target][target] +=
                local_hessian[1 + la0][1 + la0] * sv * sv + local_gradient[1 + la0] * sv;
            for i in 0..pq {
                let cross = local_hessian[0][1 + la0] * sv * g[i];
                hessian[struct_index(i)][target] += cross;
                hessian[target][struct_index(i)] += cross;
            }
            for la in 0..r_local {
                let a = residual_start + la;
                let mut cross = local_hessian[1 + la][1 + la0] * chart[a].0 * mult[la] * sv;
                if la == la0 {
                    cross += local_gradient[1 + la0] * chart[a].0 * mult[la0];
                }
                hessian[p + a][target] += cross;
                hessian[target][p + a] += cross;
            }
        }
        for (ta, binding_a) in bindings.iter().enumerate() {
            for binding_b in bindings.iter().skip(ta + 1) {
                let (la_a, la_b) = (binding_a.scale_index, binding_b.scale_index);
                let (s_a, s_b) = (residual.scale_value(la_a), residual.scale_value(la_b));
                let cross = local_hessian[1 + la_a][1 + la_b] * s_a * s_b;
                let target_a = target_for(binding_a.level.clone(), binding_a.effect_index)?;
                let target_b = target_for(binding_b.level.clone(), binding_b.effect_index)?;
                hessian[target_a][target_b] += cross;
                hessian[target_b][target_a] += cross;
            }
        }
    }
    // A residual relation's dependent slot (issue #98) folds onto its source and auxiliary.
    model
        .residual_fold()
        .fold_gradient_hessian(&mut gradient, &mut hessian, p);
    Ok((observation_nll_val, gradient, hessian, endpoints))
}

/// Directed third-order occasion-aware sensitivity pass (issue #52 Stage 4 Gate A spike): one
/// occasion group's own local `[fixed_log; eta; kappa_local; w]` `HigherOrderDual`, embedded into
/// the subject's shared global `[fixed_log; eta; kappa_group_0; ...; w]` width
/// (`p + n_latent + 1`) — analytical kernel only, Full derivative scope only (every switch's
/// carried state keeps its exact derivative, as
/// [`occasion_aware_second_order_pass_with_fixed`]'s `Full` scope does; there is no truncation
/// machinery here at all, since this pass never runs truncated).
///
/// `w` is one caller-chosen combined direction: `fixed_residual_direction` (length `p`, `None`
/// when the direction has no fixed-effect component) through each estimated fixed effect's own
/// chart, exactly as `JointJetSeeding::fixed_direction` does for the eta-only joint carrier, plus
/// `latent_direction` (length `n_latent`, `[eta; kappa_group_0; ...]` order) added directly to
/// each eta/kappa coordinate's own first-order tangent — eta and kappa have trivial (identity)
/// charts, so this needs no `seeded_coordinate_through_order` machinery (see
/// [`mantra_model::ExecutableModelPlan::joint_higher_order_seeds_with_kappa`]'s own doc comment).
///
/// `local_policy`/`global_policy` (issue #52 Stage 4 Gate A round 2) let a caller substitute an
/// occasion-block-aware grading for the plain `HessianVector` grading round 1 hardcoded here:
/// `local_policy` seeds each occasion group's own local `[fixed_log; eta; kappa_local; w]` dual
/// (a singleton "block" locally, so an occasion-block grading and a plain gradient grading admit
/// exactly the same slots there), and `global_policy` is what the embed widens into (`block_count
/// = K` instead of the local pass's implicit 1). Round 1's own caller passes `HessianVector` for
/// both, which makes `embed_graded` below reduce exactly to what plain `embed` already computed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn occasion_aware_directed_third_order_pass(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    fixed_residual_direction: Option<&[f64]>,
    latent_direction: Option<&[f64]>,
    max_order: u8,
    local_policy: GradingPolicy,
    global_policy: GradingPolicy,
) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
    // This subject's own covariates: the occasion drives bind them themselves, so every caller
    // (occasion-only and group + occasion, simulation, objective, derivatives, information)
    // scores each subject at its own value (issue #262).
    let bound = crate::covariates::bind_subject_covariates(model, subject)?;
    let model = bound.as_ref().unwrap_or(model);
    let p = model.fixed_parameter_ids.len();
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let k = schedule.group_count();
    let n_latent = q + r * k;
    if latent.len() != n_latent {
        return Err(MantraError::Validation(format!(
            "latent dimension {} does not match [eta; kappa] dimension {n_latent} (q={q}, r={r}, \
             K={k})",
            latent.len()
        )));
    }
    if let Some(latent_direction) = latent_direction {
        if latent_direction.len() != n_latent {
            return Err(MantraError::Validation(format!(
                "latent direction has length {} but the subject's own latent width is {n_latent}",
                latent_direction.len()
            )));
        }
    }
    // Issue #293: with no direction (neither a fixed-effect nor a latent one) the pass is the
    // plain joint `[fixed_log; eta; kappa_group_0; ...]` carrier, with no trailing column.
    let has_direction = fixed_residual_direction.is_some() || latent_direction.is_some();
    match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) => {
            let table = model.kernel.route_table();
            let plans = OccasionPlans::new(model, subject, schedule)?;
            let stream = dose_events::events_for_execution(model, subject)?;
            if stream.events.is_empty() {
                // See the matching guard in `simulate_subject_occasion_aware`.
                return Ok(Vec::new());
            }
            let eta = &latent[..q];
            let dimension = p + n_latent + usize::from(has_direction);
            let w_global = p + n_latent;
            // `state` (and every event-amount constant added into it) lives at the *global*
            // width from the start and is arithmetically combined with `cl`/`v`/`ka` after those
            // have already been embedded into that same global width — so it must carry
            // `global_policy`'s grading, not `local_policy`'s (issue #52 Stage 4 Gate A round 2:
            // these differ once `local_policy`'s `block_count` is 1 and `global_policy`'s is `K`,
            // where round 1's identical local/global `HessianVector` policy made the distinction
            // moot).
            let zero = || {
                HigherOrderDual::constant_through_order_graded(
                    0.0,
                    dimension,
                    max_order,
                    p,
                    global_policy,
                )
            };
            let constant = |value: f64| {
                HigherOrderDual::constant_through_order_graded(
                    value,
                    dimension,
                    max_order,
                    p,
                    global_policy,
                )
            };
            let empty_kappa: [f64; 0] = [];
            let group_kappa = |group: usize| -> &[f64] {
                if r == 0 {
                    &empty_kappa
                } else {
                    &latent[q + group * r..q + (group + 1) * r]
                }
            };
            let group_latent_direction = |group: usize| -> Option<Vec<f64>> {
                let latent_direction = latent_direction?;
                let mut v = latent_direction[..q].to_vec();
                if r > 0 {
                    v.extend_from_slice(&latent_direction[q + group * r..q + (group + 1) * r]);
                }
                Some(v)
            };
            // The local `[fixed_log; eta; kappa_local(; w)]` coordinates' global slots.
            let group_slots = |group: usize| -> Vec<usize> {
                let mut slot_map = kappa_slot_map(group, p, q, r);
                if has_direction {
                    slot_map.push(w_global);
                }
                slot_map
            };
            let mut covariates = CovariateTrack::new(model, subject)?;
            let seed = |group: usize, covariates: &CovariateTrack| -> Result<(HigherOrderDual, HigherOrderDual, Option<HigherOrderDual>)> {
                let seeding = JointJetSeeding {
                    policy: local_policy,
                    fixed_direction: fixed_residual_direction,
                    max_order,
                };
                let group_direction = group_latent_direction(group);
                let individual = covariates.plan(plans.of(group))?.joint_higher_order_individual_values_with_kappa_seeded(
                    eta,
                    group_kappa(group),
                    &seeding,
                    group_direction.as_deref(),
                )?;
                let slot_map = group_slots(group);
                let embed = |value: HigherOrderDual| {
                    value.embed_graded(
                        &slot_map,
                        dimension,
                        global_policy.tensor3_grading(p),
                        global_policy.tensor4_grading(p),
                    )
                };
                Ok((
                    embed(individual.clearance),
                    embed(individual.volume),
                    individual.absorption_rate.map(embed),
                ))
            };
            // The baseline (issue #105) for `group`, seeded with the same local jet as that
            // group's individual parameters and embedded through the same slot map. Adding it to
            // a `zero()` at the global grading normalizes a literal's dense constant to the
            // subject's own grading and order.
            let baseline = |group: usize,
                            time: mantra_model::clocks::ClockInstant|
             -> Result<Vec<Option<HigherOrderDual>>> {
                if model.initial_state.is_empty() && time.steady_state.is_none() {
                    return Ok(Vec::new());
                }
                let seeding = JointJetSeeding {
                    policy: local_policy,
                    fixed_direction: fixed_residual_direction,
                    max_order,
                };
                let group_direction = group_latent_direction(group);
                let (fixed, random) = plans.of(group).joint_higher_order_seeds_with_kappa(
                    eta,
                    group_kappa(group),
                    &seeding,
                    group_direction.as_deref(),
                )?;
                let local = crate::steady_state::linear_baseline(
                    plans.of(group),
                    &fixed,
                    &random,
                    p + q + r + usize::from(has_direction),
                    time,
                )?;
                let slot_map = group_slots(group);
                Ok(local
                    .into_iter()
                    .map(|amount| {
                        amount.map(|dual| {
                            zero().add(&dual.embed_graded(
                                &slot_map,
                                dimension,
                                global_policy.tensor3_grading(p),
                                global_policy.tensor4_grading(p),
                            ))
                        })
                    })
                    .collect())
            };
            // Each group's dose context is the group's local jet, embedded through the same slot
            // map and grading as its individual parameters and baseline (issue #99).
            let contexts = DoseContexts::build(schedule, None, |group, _| {
                let seeding = JointJetSeeding {
                    policy: local_policy,
                    fixed_direction: fixed_residual_direction,
                    max_order,
                };
                let group_direction = group_latent_direction(group);
                let slot_map = group_slots(group);
                dose_events::styles::occasion_higher_order(
                    plans.of(group),
                    eta,
                    group_kappa(group),
                    &seeding,
                    group_direction.as_deref(),
                    dimension,
                    |dual| {
                        zero().add(&dual.embed_graded(
                            &slot_map,
                            dimension,
                            global_policy.tensor3_grading(p),
                            global_policy.tensor4_grading(p),
                        ))
                    },
                )
                .map(|context| context.map(|context| plans.dose_context(group, context)))
            })?;
            let mut feed = OccasionFeed::<HigherOrderDual>::new(model, &stream, subject, schedule)?;
            let mut active_group = feed.first_group()?;
            let mut rates = crate::OneCompartmentRates::new(seed(active_group, &covariates)?);
            let initial = baseline(active_group, subject.state_start().into())?;
            let amount_at = |initial: &[Option<HigherOrderDual>], index: usize| {
                initial
                    .get(index)
                    .and_then(Option::as_ref)
                    .cloned()
                    .unwrap_or_else(zero)
            };
            let mut state = State {
                gut: amount_at(&initial, 1),
                central: amount_at(&initial, 0),
                infusion_rate: zero(),
                time: subject.state_start(),
                dual_time: None,
            };
            let mut sensitivities = Vec::new();
            loop {
                if let Some(at) = covariates.due(feed.changes_due_by()) {
                    propagate(&mut state, at, &rates)?;
                    covariates.advance(at);
                    rates = crate::OneCompartmentRates::new(seed(active_group, &covariates)?);
                    continue;
                }
                let Some((step, group)) = feed.pop()? else {
                    break;
                };
                if group != active_group {
                    propagate_to(&mut state, &step.time, &rates)?;
                    active_group = group;
                    rates = crate::OneCompartmentRates::new(seed(active_group, &covariates)?);
                }
                propagate_to(&mut state, &step.time, &rates)?;
                let has_depot = rates.ka.is_some();
                let Some(slot) =
                    feed.settle((group, 0), &contexts, step.slot, &step.time, &mut || {
                        crate::one_compartment_amounts(&state, has_depot)
                    })?
                else {
                    continue;
                };
                let record = match slot {
                    dose_events::Slot::Action(action) => {
                        crate::apply_one_compartment_action(&mut state, &table, action)?;
                        continue;
                    }
                    dose_events::Slot::Record(record) => record,
                    dose_events::Slot::Deferred(_) => {
                        unreachable!("deferred doses are resolved before the record match")
                    }
                };
                match &record.event {
                    // A state start (issue #303) carries no action: the state already begins at its time.
                    EventKind::StateStart { .. } => {}
                    EventKind::OccasionSwitch { .. } => {}
                    EventKind::Dose { .. }
                    | EventKind::SeriesEvent { .. }
                    | EventKind::CovariateValue { .. }
                    | EventKind::CalendarOrigin { .. }
                    | EventKind::CovariateMeasurement { .. } => {
                        unreachable!("lowered before this point")
                    }
                    // TODO(issue #64 stage 1): wire a batched probe readout here; unreachable
                    // until `derived_metrics::probe::lower_probes_for_execution` starts injecting
                    // these.
                    EventKind::AnalysisProbe { .. } => {
                        unreachable!(
                            "analysis probes are not yet lowered into occasion-aware execution"
                        )
                    }
                    EventKind::Reset {
                        compartments,
                        assignment,
                        steady_state,
                    } => {
                        let instant = crate::steady_state::at_record(
                            model,
                            subject,
                            record,
                            record.time.into(),
                        )?;
                        let reset_baseline = baseline(active_group, instant)?;
                        for index in initial_state::reset_indices(
                            model,
                            compartments,
                            assignment.as_deref(),
                        )? {
                            let amount = amount_at(&reset_baseline, index);
                            let held = match index {
                                0 => &mut state.central,
                                _ => &mut state.gut,
                            };
                            *held = crate::steady_state::after_reset(
                                steady_state.as_deref(),
                                held,
                                amount,
                            );
                        }
                    }
                    EventKind::BolusDose { .. }
                    | EventKind::ExtravascularDose { .. }
                    | EventKind::InfusionStart { .. }
                    | EventKind::InfusionStop { .. } => {
                        crate::apply_one_compartment_static_dose(
                            &mut state,
                            &table,
                            &record.event,
                            constant,
                        )?;
                    }
                    EventKind::Observation { value } => {
                        let ratio = state.central.divide(&rates.v);
                        sensitivities.push(PredictionJointHigherOrderSensitivity {
                            prediction: Prediction {
                                record_values: Default::default(),
                                state: None,
                                clocks: None,
                                subject: subject.subject.clone(),
                                time: record.time,
                                source_row: record.source_row,
                                endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                                prediction: ratio.value,
                                record_state: PredictionRecordState::Observed,
                                observation: Some(*value),
                                lloq: None,
                                uloq: None,
                                exclusion_reason: None,
                                lag: None,
                                summary: None,
                            },
                            dual: ratio,
                        });
                    }
                    EventKind::CensoredObservation { lloq, uloq, .. } => {
                        let ratio = state.central.divide(&rates.v);
                        sensitivities.push(PredictionJointHigherOrderSensitivity {
                            prediction: Prediction {
                                record_values: Default::default(),
                                state: None,
                                clocks: None,
                                subject: subject.subject.clone(),
                                time: record.time,
                                source_row: record.source_row,
                                endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                                prediction: ratio.value,
                                record_state: PredictionRecordState::Censored,
                                observation: None,
                                lloq: *lloq,
                                uloq: *uloq,
                                exclusion_reason: None,
                                lag: None,
                                summary: None,
                            },
                            dual: ratio,
                        });
                    }
                    EventKind::AggregateObservation {
                        value, lloq, uloq, ..
                    } => {
                        let ratio = state.central.divide(&rates.v);
                        sensitivities.push(PredictionJointHigherOrderSensitivity {
                            prediction: Prediction {
                                record_values: Default::default(),
                                state: None,
                                clocks: None,
                                subject: subject.subject.clone(),
                                time: record.time,
                                source_row: record.source_row,
                                endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                                prediction: ratio.value,
                                record_state: PredictionRecordState::Aggregate,
                                observation: *value,
                                lloq: *lloq,
                                uloq: *uloq,
                                exclusion_reason: None,
                                lag: None,
                                summary: None,
                            },
                            dual: ratio,
                        });
                    }
                    EventKind::MissingObservation => {
                        let ratio = state.central.divide(&rates.v);
                        sensitivities.push(PredictionJointHigherOrderSensitivity {
                            prediction: Prediction {
                                record_values: Default::default(),
                                state: None,
                                clocks: None,
                                subject: subject.subject.clone(),
                                time: record.time,
                                source_row: record.source_row,
                                endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                                prediction: ratio.value,
                                record_state: PredictionRecordState::Missing,
                                observation: None,
                                lloq: None,
                                uloq: None,
                                exclusion_reason: None,
                                lag: None,
                                summary: None,
                            },
                            dual: ratio,
                        });
                    }
                    EventKind::ExcludedObservation { value, reason } => {
                        let ratio = state.central.divide(&rates.v);
                        sensitivities.push(PredictionJointHigherOrderSensitivity {
                            prediction: Prediction {
                                record_values: Default::default(),
                                state: None,
                                clocks: None,
                                subject: subject.subject.clone(),
                                time: record.time,
                                source_row: record.source_row,
                                endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                                prediction: ratio.value,
                                record_state: PredictionRecordState::Excluded,
                                observation: *value,
                                lloq: None,
                                uloq: None,
                                exclusion_reason: Some(reason.clone()),
                                lag: None,
                                summary: None,
                            },
                            dual: ratio,
                        });
                    }
                }
            }
            crate::record_data::attach_record_data(
                model,
                subject,
                sensitivities
                    .iter_mut()
                    .map(|record| &mut record.prediction),
            )?;
            Ok(sensitivities)
        }
        CompiledComponent::GenericOde(_) => Err(MantraError::Unsupported(
            "the occasion-aware directional third-order contraction (issue #52 Stage 4 Gate A) is \
only implemented for the one-compartment analytical kernel; extending it to generic_ode needs \
directional differentiation machinery that does not exist for the occasion carrier today (tracked \
in issue #193)"
                .into(),
        )),
        _ => Err(MantraError::Unsupported(
            "the occasion-aware directional third-order contraction (issue #52 Stage 4 Gate A) is \
only implemented for the one-compartment analytical kernel (issue #193)"
                .into(),
        )),
    }
}

/// Directional third-order contraction of the occasion-aware **data-term** Hessian
/// `H_xx = d^2 Q_i/dx^2` (`x = [eta; kappa_group_0; ...]`) along a caller-supplied combined
/// direction: `w_theta` over `[fixed_log; residual_log]` (length `p + s`) and `w_x` over `x`
/// (length `n_latent`, the caller's own already-computed `d(x_hat)/d(theta_c)` column, from the
/// population closure's implicit-function-theorem step — no new Newton work). Returns
/// `D_w[H_xx]`, an `n_latent x n_latent` matrix, in one seeded pass, exact to oracle precision
/// (`validation/occasion_logdet_backend_spike/README.md`'s correctness check: 9.6e-8 relative
/// against an independent finite-difference oracle).
///
/// **Issue #52 Stage 4 Gate A spike, Research Question A: measured negative, not adopted.** The
/// intent was to generalize issue #153's `apply_joint` pattern (which keeps its *eta*-typed
/// indices dense but collapses a `[fixed_log; residual_log]` direction into one trailing AD
/// column) to also collapse `w_x` the same way, hoping for `O(n_latent^2)` cost instead of
/// `apply_joint`'s own `O(n_latent^3)` (dense-in-eta) or the FD candidate's `O(n_latent)` warm
/// re-solves. **It does not deliver that.** `GradingPolicy::HessianVector`'s "at most 1
/// theta-typed index" grading treats the trailing direction column as *eta-typed*, exactly like
/// every other latent coordinate — so it retains every degree-0-in-theta slot `(i, j, k)` with
/// all three indices ranging densely over the *entire* eta-typed block (`n_latent + 1` columns,
/// including the direction column), not just the slots that touch the direction column. There is
/// no existing `Grading` concept for "must include this one distinguished column, dense in the
/// rest" — only "at most `K` theta-typed indices, otherwise dense" — so this primitive computes a
/// dense third-order tensor internally regardless of the collapsed seeding, and the per-operation
/// constant factor of full `HigherOrderDual` arithmetic makes it *slower* than the FD candidate at
/// every measured `K`, with the gap widening: 3.3x slower at `K=2`, 12.8x at `K=6`, 36.5x at
/// `K=24`, 55.1x at `K=60` (`occasion_logdet_backend_spike` example). **Do not wire this into
/// [`crate`]`::occasion_population`'s log-determinant candidate or any other production path** —
/// it is kept, correct and validated, as a documented negative result and a template for whatever
/// primitive Research Question A's next attempt builds (which needs a genuinely new grading
/// concept, not a reuse of `HessianVector`). See the README for the full analysis.
///
/// **Data term only**: the closed-form prior contribution (`Ω⁻¹ ⊕ (I_K⊗Π⁻¹)`) is exactly zero
/// along any `w_x`-only direction (it does not depend on `x` at all) and would be the caller's job
/// to add for an omega/pi-typed `theta_c` — mirrors how
/// [`conditional_nll_occasion_aware_joint_gradient_hessian`] keeps the prior separate from the
/// data term too. (Moot while this primitive is unadopted, kept for whoever picks up the next
/// attempt.)
///
/// Analytical kernel only; `generic_ode` is rejected explicitly by
/// [`occasion_aware_directed_third_order_pass`] rather than silently approximated.
pub fn conditional_nll_occasion_aware_directional_third_order_contraction(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    fixed_residual_direction: &[f64],
    latent_direction: &[f64],
) -> Result<Vec<Vec<f64>>> {
    crate::reject_leaf_reads_without_derivative_support(
        model,
        "conditional_nll_occasion_aware_directional_third_order_contraction",
    )?;
    // An unadopted research primitive (see above): a residual relation (issue #98) is refused
    // here by name rather than taught to it.
    if !model.residual_fold().is_empty() {
        return Err(MantraError::Unsupported(
            "conditional_nll_occasion_aware_directional_third_order_contraction does not fold a relation between residual parameters (issue #98)".into(),
        ));
    }
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_count();
    if fixed_residual_direction.len() != p + s {
        return Err(MantraError::Validation(format!(
            "fixed/residual direction has length {} but the model has {p} fixed effects and {s} \
residual parameters (p + s = {})",
            fixed_residual_direction.len(),
            p + s
        )));
    }
    let n_latent = latent.len();
    let sigma: Vec<f64> = model
        .residual_parameter_values()
        .into_iter()
        .map(|(_, value)| value)
        .collect();
    let chart = model.residual_chart_derivatives();
    let sensitivities = occasion_aware_directed_third_order_pass(
        model,
        subject,
        schedule,
        latent,
        Some(&fixed_residual_direction[..p]),
        Some(latent_direction),
        3,
        GradingPolicy::HessianVector,
        GradingPolicy::HessianVector,
    )?;
    let n = p + s + n_latent + 1;
    let w = n - 1;
    let mut total = match sensitivities.first() {
        Some(first) => HigherOrderDual::dimension_zeros_graded(
            n,
            first.dual.max_order,
            first.dual.d3.grading().with_theta_count(p + s),
            first.dual.d4.grading().with_theta_count(p + s),
        ),
        None => HigherOrderDual::dimension_zeros_graded(
            n,
            3,
            Grading::gradient(p + s),
            Grading::gradient(p + s),
        ),
    };
    let sigma_duals: Vec<HigherOrderDual> = sigma
        .iter()
        .zip(&chart)
        .enumerate()
        .map(|(a, (&value, &chart))| {
            let scale = model.chart_scale.as_ref().map_or(1.0, |cs| cs[p + a]);
            seed_residual_log_positive_through_directed(
                n,
                p + a,
                chart,
                value,
                3,
                total.d3.grading(),
                total.d4.grading(),
                scale,
                Some((w, fixed_residual_direction[p + a])),
            )
        })
        .collect();
    for sensitivity in &sensitivities {
        let endpoint = &model.endpoints[sensitivity.prediction.endpoint];
        if crate::hidden_markov::is_subject_scored(&endpoint.residual) {
            continue;
        }
        // Local structural width is `n_latent + 1` (latent + the trailing `w` column);
        // `widen_structural` is generic in what "structural" means, so it applies unchanged.
        let pred = widen_structural(&sensitivity.dual, p, s, n_latent + 1);
        let Some(local) = record_nll_dual(
            &sensitivity.prediction,
            &endpoint.residual,
            &pred,
            &sigma_duals[endpoint.residual_range.clone()],
        )?
        else {
            continue;
        };
        total = total.add_owned(&local);
    }
    total = crate::add_hidden_markov_dual(
        model,
        &sensitivities,
        p,
        s,
        n_latent + 1,
        n,
        &sigma_duals,
        total,
    )?;
    // D_w[H_xx][k][l] = d3[[latent_k, latent_l, w]]; latent coordinate `k` sits at full-coordinate
    // index `p + s + k` after `widen_structural`'s insertion of the residual gap.
    let result = (0..n_latent)
        .map(|k| {
            (0..n_latent)
                .map(|l| total.d3[[p + s + k, p + s + l, w]])
                .collect()
        })
        .collect();
    Ok(result)
}

/// Issue #52 Stage 4 Gate A round 2: as
/// [`conditional_nll_occasion_aware_directional_third_order_contraction`], but seeds
/// [`occasion_aware_directed_third_order_pass`] with `GradingPolicy::OccasionBlockGradient`
/// instead of `HessianVector`, so the third-order tensor stays near-linear in the occasion count
/// `K` (one block per occasion, each `O(r^3)`, plus a shared `O(q^3)` eta block) instead of dense
/// over the full `O((q + K*r)^3)` latent width — `DerivativeScope::Full` is kept (not
/// `Truncated`), so the `[fixed_log; residual_log]` prefix a population closure needs is still
/// supported.
///
/// **This is an approximation, not a re-derivation of an exact sparsity**: it drops third-order
/// carry-over sensitivity across an occasion switch whenever the earlier occasion hasn't fully
/// washed out — see [`mantra_model::Grading::occasion_block_gradient`]'s doc comment (re-exported
/// as [`GradingPolicy::OccasionBlockGradient`]) and [`DerivativeScope::Truncated`]'s doc for the
/// already-accepted second-order precedent this generalizes. Callers must validate the resulting
/// error against their own tolerance before relying on it — see
/// `validation/occasion_logdet_backend_spike/README.md`'s round 2 for the measured cost/error
/// trade-off this candidate was built to check.
///
/// Analytical kernel only; `generic_ode` is rejected explicitly by
/// [`occasion_aware_directed_third_order_pass`] rather than silently approximated (issue #193).
pub fn conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    fixed_residual_direction: &[f64],
    latent_direction: &[f64],
) -> Result<Vec<Vec<f64>>> {
    crate::reject_leaf_reads_without_derivative_support(
        model,
        "conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse",
    )?;
    // An unadopted research primitive (see above): a residual relation (issue #98) is refused
    // here by name rather than taught to it.
    if !model.residual_fold().is_empty() {
        return Err(MantraError::Unsupported(
            "conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse does not fold a relation between residual parameters (issue #98)".into(),
        ));
    }
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_count();
    if fixed_residual_direction.len() != p + s {
        return Err(MantraError::Validation(format!(
            "fixed/residual direction has length {} but the model has {p} fixed effects and {s} \
residual parameters (p + s = {})",
            fixed_residual_direction.len(),
            p + s
        )));
    }
    // This directional third-order pass has no period-tier awareness at all (built on
    // `occasion_aware_directed_third_order_pass`, structurally separate from the second-order
    // pass phase 3b/4 threaded a period schedule through) — an explicit error, not a silent
    // occasion-kappa-only approximation of a period-block model's third-order contraction. Issue
    // #81 Stage 2a phase 4 scoped this candidate (`LogdetGradientCandidate::
    // OccasionBlockDirectionalContraction`, non-default and not validated as a production
    // replacement) out; only the two finite-difference candidates support a period
    // block.
    if model.period_dimension() > 0 {
        return Err(MantraError::Unsupported(
            "the occasion-block directional third-order contraction does not yet support a \
period-level random-effect block (issue #81 Stage 2a phase 4)"
                .into(),
        ));
    }
    let n_latent = latent.len();
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let group_count = schedule.group_count();
    let sigma: Vec<f64> = model
        .residual_parameter_values()
        .into_iter()
        .map(|(_, value)| value)
        .collect();
    let chart = model.residual_chart_derivatives();
    let local_policy = GradingPolicy::OccasionBlockGradient {
        shared_eta: q,
        block_width: r,
        block_count: 1,
        direction_columns: 1,
    };
    let global_policy = GradingPolicy::OccasionBlockGradient {
        shared_eta: q,
        block_width: r,
        block_count: group_count,
        direction_columns: 1,
    };
    let sensitivities = occasion_aware_directed_third_order_pass(
        model,
        subject,
        schedule,
        latent,
        Some(&fixed_residual_direction[..p]),
        Some(latent_direction),
        3,
        local_policy,
        global_policy,
    )?;
    let n = p + s + n_latent + 1;
    let w = n - 1;
    let mut total = match sensitivities.first() {
        Some(first) => HigherOrderDual::dimension_zeros_graded(
            n,
            first.dual.max_order,
            first.dual.d3.grading().with_theta_count(p + s),
            first.dual.d4.grading().with_theta_count(p + s),
        ),
        None => HigherOrderDual::dimension_zeros_graded(
            n,
            3,
            global_policy.tensor3_grading(p + s),
            global_policy.tensor4_grading(p + s),
        ),
    };
    let sigma_duals: Vec<HigherOrderDual> = sigma
        .iter()
        .zip(&chart)
        .enumerate()
        .map(|(a, (&value, &chart))| {
            let scale = model.chart_scale.as_ref().map_or(1.0, |cs| cs[p + a]);
            seed_residual_log_positive_through_directed(
                n,
                p + a,
                chart,
                value,
                3,
                total.d3.grading(),
                total.d4.grading(),
                scale,
                Some((w, fixed_residual_direction[p + a])),
            )
        })
        .collect();
    for sensitivity in &sensitivities {
        let endpoint = &model.endpoints[sensitivity.prediction.endpoint];
        if crate::hidden_markov::is_subject_scored(&endpoint.residual) {
            continue;
        }
        let pred = widen_structural(&sensitivity.dual, p, s, n_latent + 1);
        let Some(local) = record_nll_dual(
            &sensitivity.prediction,
            &endpoint.residual,
            &pred,
            &sigma_duals[endpoint.residual_range.clone()],
        )?
        else {
            continue;
        };
        total = total.add_owned(&local);
    }
    total = crate::add_hidden_markov_dual(
        model,
        &sensitivities,
        p,
        s,
        n_latent + 1,
        n,
        &sigma_duals,
        total,
    )?;
    // Unlike the exact contraction this mirrors, a `(k, l)` pair spanning two different occasion
    // blocks is a slot `GradingPolicy::OccasionBlockGradient` drops by design (its own doc
    // comment): substituting 0.0 here *is* the approximation (dropped third-order carry-over
    // sensitivity), not a missing value, so this must check `retains` before indexing rather than
    // read every pair unconditionally the way the exact contraction safely does.
    let result = (0..n_latent)
        .map(|k| {
            (0..n_latent)
                .map(|l| {
                    let idx = [p + s + k, p + s + l, w];
                    if total.d3.retains(idx) {
                        total.d3[idx]
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    Ok(result)
}

/// A kappa coordinate's relationship to the Newton search that produced a latent-treatment
/// result (issue #52 Stage 3): whether it was actually searched, pinned to its conditional prior
/// mean by screening (`crate::shrink_to_prior_mean`, or composed screening), or never entered the
/// latent vector at all because `crate::structural_marginalization` trimmed its whole group away.
///
/// This is the one classification every Stage 3 shrinkage/EBE candidate must consult before
/// touching a kappa coordinate's mode or posterior variance: a pinned coordinate's value is
/// deterministic given the identified coordinates and the prior (not an independent draw about
/// `π`), and a marginalized group has no realized value or posterior variance at all — conflating
/// either with a freely estimated coordinate is exactly the wrong-implementation failure mode
/// `validation/iov/SHRINKAGE.md` documents for the pooled/per-index/stratified candidates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum KappaCoordinateProvenance {
    /// Freely searched by the Newton mode search.
    Estimated,
    /// Pinned to its conditional prior mean by screening; `conditional_prior_variance` is
    /// `Π_UU - Π_UA Π_AA⁻¹ Π_AU` for this coordinate, the conditional variance under the prior
    /// alone given the identified coordinates (`crate::shrink_to_prior_mean`'s own conditional-mean
    /// algebra, `κ_U = Π_UA Π_AA⁻¹ κ_A`, extended to its matching variance term).
    Pinned { conditional_prior_variance: f64 },
    /// Trimmed away by structural marginalization: never entered the latent vector.
    Marginalized,
}

/// The `joint_laplace` strategy's outcome for one subject (issue #52 Stage 2 phase 4's thin
/// vertical slice): the joint conditional mode over `[eta; kappa]`, its conditional NLL, and the
/// resulting Laplace approximation of the marginal NLL.
#[derive(Debug, Clone)]
pub struct OccasionAwareLaplaceResult {
    pub mode: Vec<f64>,
    /// Diagonal of the posterior covariance at `mode` (issue #52 Stage 3), same order as `mode`.
    /// `joint_laplace` never screens or marginalizes, so every coordinate here is
    /// [`KappaCoordinateProvenance::Estimated`] — no provenance field is needed on this result.
    pub posterior_variance: Vec<f64>,
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    /// `logdet(H)` of the full-width Hessian at `mode`: the term inside `laplace_nll`.
    pub hessian_log_determinant: f64,
    pub iterations: usize,
    pub converged: bool,
    pub gradient_norm: f64,
    /// `laplace_nll` decomposed into the endpoint terms at the mode, the prior by level and the
    /// Laplace correction (issue #225).
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::SubjectObjectiveDecomposition>>,
}

/// Finds the joint conditional mode over the subject's full latent vector `[eta;
/// kappa_group_0; ...]` by plain Newton iteration with a backtracking line search, a step being
/// taken from a damped factor where the Hessian has none (`mantra_model::
/// cholesky_with_damping_floor`, the same tool the #77 identifiability/subspace-projection code
/// already relies on) — deliberately *not* the full production damped-Newton/trust-region search
/// (`damped_newton_eta_search`), which stays scoped to the eta-only pipeline until `joint_laplace`
/// graduates past Stage 2's research decision gate. Then evaluates the Laplace approximation of
/// the marginal NLL exactly as the eta-only pipeline does: `laplace_nll = conditional_nll(mode) +
/// 0.5*logdet(H) - 0.5*n*ln(2*pi)`.
///
/// `joint_laplace` **is** this function: it makes no reduction of the latent vector at all. The
/// other four Stage 2 latent treatments (`crate::structural_marginalization`,
/// `crate::shrink_to_prior_mean`, `crate::block_elimination`, `crate::linearized_kappa`) share its
/// Newton loop through [`newton_mode_search`]; `validation/iov/STRATEGIES.md` describes all five.
pub fn evaluate_subject_occasion_aware_laplace(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<OccasionAwareLaplaceResult> {
    Ok(evaluate_subject_occasion_aware_laplace_detailed(
        model,
        subject,
        schedule,
        tolerance,
        max_iterations,
        generic_ode_solver,
        None,
    )?
    .result)
}

/// [`evaluate_subject_occasion_aware_laplace`], threading a period schedule (issue #81 Stage 2a
/// phase 4). Thin wrapper over
/// [`evaluate_subject_occasion_aware_laplace_detailed_and_period`].
pub fn evaluate_subject_occasion_aware_laplace_and_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<OccasionAwareLaplaceResult> {
    Ok(evaluate_subject_occasion_aware_laplace_detailed_and_period(
        model,
        subject,
        schedule,
        period_schedule,
        tolerance,
        max_iterations,
        generic_ode_solver,
        None,
    )?
    .result)
}

/// [`evaluate_subject_occasion_aware_laplace`]'s outcome together with everything the search
/// computed at the mode and would otherwise drop (issue #52 Stage 4): the conditional objective's
/// gradient and Hessian, the one Cholesky factor the log-determinant and posterior
/// variance were both read from, and why the search stopped. A population closure over
/// `(theta, Omega, Pi, sigma)` factors the latent Hessian exactly once per subject, so it consumes
/// this rather than re-deriving the mode's curvature.
///
/// The search runs in the basis `latent = L z` in which the prior is the identity (issue #280,
/// [`crate::prior_whitening`]), and the gradient, Hessian and factor here are in that basis:
/// `result.mode` is `L z` for `whitened_mode = z`.
#[derive(Debug, Clone)]
pub struct OccasionAwareLaplaceDetailed {
    pub result: OccasionAwareLaplaceResult,
    /// The prior's block-diagonal Cholesky factor `L` at this population point.
    pub whitening: PriorWhitening,
    /// `z`, with `result.mode = L z`.
    pub whitened_mode: Vec<f64>,
    /// `d(conditional_nll)/dz` at the mode, `L^T g + z` for the observation term's latent
    /// gradient `g`: the search's own final gradient (zero to `tolerance` when
    /// `result.converged`, and the authoritative non-zero residual otherwise).
    pub whitened_gradient: Vec<f64>,
    /// `d²(conditional_nll)/dz²` at the mode, `I + L^T A L` for the observation term's latent
    /// Hessian `A`, undamped. The latent-basis Hessian is `L^-T (.) L^-1` of it.
    pub whitened_hessian: Vec<Vec<f64>>,
    /// Cholesky lower triangle of `whitened_hessian`, the factor both `result.laplace_nll`'s
    /// log-determinant and `result.posterior_variance` were computed from. It is the matrix's
    /// own: an evaluation whose Hessian has no factor where its search ended has no Laplace term
    /// and is an error ([`no_laplace_term`]), never a term read from a shifted matrix.
    pub whitened_hessian_lower: Vec<Vec<f64>>,
    /// `ln|W|` of `whitened_hessian`: `result.hessian_log_determinant` plus
    /// the prior's `ln|Sigma|`. The Laplace value is `obs + 0.5 z'z + 0.5 ln|W|`; a closure that
    /// differentiates the log-determinant term by finite differences differences this, which
    /// does not carry `ln|Sigma|` of a re-factored covariance.
    pub whitened_hessian_log_determinant: f64,
    pub termination: SearchTermination,
}

/// [`evaluate_subject_occasion_aware_laplace`], retaining the mode's carrier and factorization
/// (see [`OccasionAwareLaplaceDetailed`]) and warm-starting the search from `seed` when one is
/// given (issue #52 Stage 4's `(eta, kappa)` mode cache). `seed` must have the subject's own
/// latent width `q + r·K`; the schedule, and so `K`, is a deterministic function of the subject's
/// records and the block's rule, so a mismatch is a caller error, not a stale cache to fall back
/// from silently. `None` is the cold zero start every Stage 2 evaluation used.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_subject_occasion_aware_laplace_detailed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    seed: Option<&[f64]>,
) -> Result<OccasionAwareLaplaceDetailed> {
    evaluate_subject_occasion_aware_laplace_detailed_and_period(
        model,
        subject,
        schedule,
        None,
        tolerance,
        max_iterations,
        generic_ode_solver,
        seed,
    )
}

/// [`evaluate_subject_occasion_aware_laplace_detailed`], threading a period schedule and the
/// period-aware carrier [`conditional_nll_occasion_aware_gradient_hessian_and_period`] (issue #81
/// Stage 2a phase 4). `seed`, when given, must have the subject's own *period-extended* latent
/// width `q + r·K + s·M` — the same "deterministic function of the subject's own records and the
/// block's rule(s), not a stale cache to fall back from silently" contract the non-period sibling
/// already states, one tier deeper.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_subject_occasion_aware_laplace_detailed_and_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    seed: Option<&[f64]>,
) -> Result<OccasionAwareLaplaceDetailed> {
    let m = period_schedule.map_or(0, SubjectPeriodSchedule::group_count);
    let n = model.eta_dimension()
        + model.kappa_dimension() * schedule.group_count()
        + model.period_dimension() * m;
    let whitening = occasion_prior_whitening(model, schedule, period_schedule)?;
    // The search's own coordinates; what is reported in the whitened basis is rescaled from them.
    let search = whitening.for_search();
    let start = match seed {
        Some(seed) if seed.len() == n => search.warm_start(seed)?,
        Some(seed) => {
            return Err(MantraError::Validation(format!(
                "occasion-aware mode seed has dimension {} but subject {} has latent width {n}",
                seed.len(),
                subject.subject.0
            )))
        }
        None => search.cold_start(),
    };
    let outcome = newton_mode_search(
        |u| {
            Ok(search.conditional_carrier(
                u,
                occasion_aware_observation_gradient_hessian_and_period(
                    model,
                    subject,
                    schedule,
                    period_schedule,
                    &search.latent_from(&start, u),
                    generic_ode_solver,
                )?,
            ))
        },
        start.coordinates().to_vec(),
        tolerance,
        max_iterations,
        &DenseDampedCholesky,
        MODE_SEARCH_MERIT,
        None,
        &|gradient| search.latent_gradient_norm(gradient),
    )?;
    // One factorization serves both the log-determinant and the posterior variance.
    let search_lower = mantra_model::cholesky(&outcome.carrier.hessian)
        .map_err(|_| no_laplace_term(outcome.termination, outcome.iterations))?;
    // `ln|H|` of the latent-basis Hessian, from the factor in the search's coordinates.
    let search_log_determinant = crate::logdet_from_cholesky(&search_lower);
    let logdet = search.latent_log_determinant(search_log_determinant);
    let posterior_variance = search.latent_inverse_diagonal(&search_lower)?;
    let SubjectModeCarrier {
        conditional_nll,
        gradient,
        hessian,
        endpoints,
        ..
    } = outcome.carrier;
    let laplace_nll = laplace_nll_from(conditional_nll, logdet, n);
    let objective_decomposition = crate::objective_decomposition::latent_decomposition(
        model,
        subject,
        &endpoints,
        &crate::objective_decomposition::leveled(
            &search.block_prior_nll(&outcome.point),
            model.eta_dimension(),
            model.kappa_dimension() * schedule.group_count(),
            crate::objective_decomposition::PriorParts::Both,
        ),
        logdet,
        n,
        None,
        conditional_nll,
        laplace_nll,
    )?;
    Ok(OccasionAwareLaplaceDetailed {
        result: OccasionAwareLaplaceResult {
            objective_decomposition: Some(Box::new(objective_decomposition)),
            laplace_nll,
            hessian_log_determinant: logdet,
            mode: search.latent_from(&start, &outcome.point),
            posterior_variance,
            conditional_nll,
            iterations: outcome.iterations,
            converged: outcome.converged,
            gradient_norm: outcome.gradient_norm,
        },
        whitened_mode: search.whitened(&outcome.point),
        whitened_gradient: search.whitened_covector(&gradient),
        whitened_hessian: search.whitened_matrix(&hessian),
        whitened_hessian_lower: search.whitened_lower(&search_lower),
        whitened_hessian_log_determinant: search.whitened_log_determinant(search_log_determinant),
        whitening,
        termination: outcome.termination,
    })
}

/// The whitening of a subject's occasion-aware latent prior `Omega ⊕ (I_K ⊗ Pi) ⊕ (I_M ⊗ Rho)`
/// at the plan's current covariances (issue #280).
pub fn occasion_prior_whitening(
    model: &ExecutableModelPlan,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
) -> Result<PriorWhitening> {
    let prior = LatentPrior::new(
        model,
        schedule.group_count(),
        period_schedule.map_or(0, SubjectPeriodSchedule::group_count),
    )?;
    PriorWhitening::new(prior.whitening_blocks(0), prior.latent_dimension())
}

/// `ln|W|` of the occasion-aware latent Hessian in the basis where the prior is the identity,
/// `W = I + L^T A L`, at a *given* latent point, with no mode search (issue #257). The population
/// closure evaluates it off the mode, along the implicit-function-theorem path, to differentiate
/// the Laplace log-determinant without the mode-solve noise a re-solved finite difference
/// carries. A `W` with no Cholesky factor at that point has no log-determinant and is an error,
/// as at a mode ([`no_laplace_term`]).
///
/// At a converged mode it is
/// [`evaluate_subject_occasion_aware_laplace_detailed_and_period`]'s
/// `whitened_hessian_log_determinant`: bit for bit where no prior standard deviation exceeds
/// one, and to rounding otherwise, that evaluation factoring the same Hessian in its search's
/// coordinates ([`PriorWhitening::for_search`]) and this one in the whitened basis itself.
///
/// `ln|H| = ln|W| - ln|Sigma|` for the latent-basis Hessian `H`. The difference is taken of
/// `ln|W|`: the covariance of a perturbed plan is a matrix that is factored again, and once it is
/// nearly singular its recovered `ln|Sigma|` is good to `eps |Sigma| / lambda_min` only, which a
/// finite difference then divides by its step (issue #280). `ln|Sigma|`'s own derivative is
/// known in closed form.
pub fn occasion_aware_whitened_hessian_logdet(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<f64> {
    let whitening = occasion_prior_whitening(model, schedule, period_schedule)?;
    let observation = occasion_aware_observation_gradient_hessian_and_period(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
    )?;
    let mut whitened = whitening.curvature(&observation.hessian);
    for (i, row) in whitened.iter_mut().enumerate() {
        row[i] += 1.0;
    }
    let lower = mantra_model::cholesky(&whitened).map_err(|_| {
        MantraError::Numerical(
            "the block's conditional Hessian is not positive definite at the latent point its \
             log-determinant is differenced at, so it has no log-determinant there"
                .into(),
        )
    })?;
    Ok(crate::logdet_from_cholesky(&lower))
}

/// The failure of a block whose conditional Hessian has no Cholesky factor at the point its mode
/// search ended (issue #276). A Laplace term is half the log-determinant of that Hessian. Where
/// the Hessian is not positive definite there is no such term, and a shifted matrix's is the
/// shift's: under the Gershgorin floor it can be twenty nats below anything the block's data
/// support, or far above, by how tight the bound happens to be. So no carrier returns one: the
/// evaluation fails for that block, by name, and stays in its caller's denominator, as the
/// single-level evaluation's does (`SubjectErrorKind::NonPositiveDefiniteHessian`). A mode
/// search's *steps* may be taken from a damped factor; that is the search's device and reaches
/// no result.
///
/// The message names no block: the caller that knows which group, unit or subject it was adds
/// that with [`in_block`].
pub(crate) fn no_laplace_term(termination: SearchTermination, iterations: usize) -> MantraError {
    MantraError::Numerical(format!(
        "the block's conditional Hessian is not positive definite where its mode search ended \
         ({termination:?} after {iterations} iterations), so the block has no Laplace term"
    ))
}

/// `error` with the block it came from put first: `group `B`: ...`. A population evaluation that
/// stops on its first failing block says which one it was, so a refused trial or a failed fit
/// names it (issue #276). The error's kind is kept.
pub fn in_block(kind: &str, label: &str, error: MantraError) -> MantraError {
    let named = |message: String| format!("{kind} `{label}`: {message}");
    match error {
        MantraError::Validation(message) => MantraError::Validation(named(message)),
        MantraError::Unsupported(message) => MantraError::Unsupported(named(message)),
        MantraError::Numerical(message) => MantraError::Numerical(named(message)),
        MantraError::OdeSolverFailure { kind, message } => MantraError::OdeSolverFailure {
            kind,
            message: named(message),
        },
        MantraError::Serialization(message) => MantraError::Serialization(named(message)),
        MantraError::Io(message) => MantraError::Io(named(message)),
    }
}

/// `conditional_nll + 0.5*logdet(H) - 0.5*n*ln(2*pi)`: the Laplace approximation of the marginal
/// NLL over an `n`-dimensional latent vector, shared by every Stage 2 latent-treatment strategy.
pub(crate) fn laplace_nll_from(conditional_nll: f64, logdet: f64, n: usize) -> f64 {
    conditional_nll + 0.5 * logdet - 0.5 * n as f64 * math::ln(2.0 * std::f64::consts::PI)
}

/// What a Laplace term reads from one factorization of its curvature matrix.
pub(crate) struct CurvatureTerms {
    /// `ln|H|`.
    pub log_determinant: f64,
    /// `v' H^-1 v` for each vector asked for, in order.
    pub inverse_quadratic_forms: Vec<f64>,
}

/// The linear algebra a Newton mode search needs from its curvature matrix (issue #52 Stage 2):
/// the Newton step `H⁻¹g`, and the terms of the Laplace approximation at the point the search
/// ends. `DenseDampedCholesky` is `joint_laplace`'s own dense treatment; `block_elimination`
/// supplies an arrow-structured Schur-complement one.
pub(crate) trait ModeLinearAlgebra {
    /// A step of the search. Where the matrix has no Cholesky factor the step is taken from
    /// `H + d I` on `mantra_model::factor_with_damping_floor`'s schedule: a search device, which
    /// reaches no result.
    fn newton_step(&self, hessian: &[Vec<f64>], gradient: &[f64]) -> Result<Vec<f64>>;
    /// `ln|H|` and `v' H^-1 v` for each of `vectors` (what a posterior variance in another basis
    /// is made of, [`PriorWhitening::latent_variances`]), from one factorization of `hessian`
    /// itself, never of a shifted matrix: `None` where `hessian` has no Cholesky factor, which
    /// the caller reports as a block with no Laplace term ([`no_laplace_term`]).
    fn curvature_terms(
        &self,
        hessian: &[Vec<f64>],
        vectors: &[Vec<f64>],
    ) -> Result<Option<CurvatureTerms>>;
    /// Whether `hessian` is a curvature with no Cholesky factor, whose Newton step is therefore
    /// the damped one an unbounded search bounds ([`newton_mode_search`], issue #293). A matrix
    /// that is not a curvature (an estimating equation's Jacobian) never is.
    fn is_indefinite_curvature(&self, hessian: &[Vec<f64>]) -> Result<bool> {
        Ok(self.curvature_terms(hessian, &[])?.is_none())
    }
}

/// Dense Cholesky. A Newton step falls back to `mantra_model::cholesky_with_damping_floor` for a
/// matrix that is not positive definite, starting from zero damping on every call; the curvature
/// terms do not.
pub(crate) struct DenseDampedCholesky;

impl ModeLinearAlgebra for DenseDampedCholesky {
    fn newton_step(&self, hessian: &[Vec<f64>], gradient: &[f64]) -> Result<Vec<f64>> {
        let mut damping = 0.0;
        let lower = mantra_model::cholesky_with_damping_floor(hessian, &mut damping)?;
        crate::solve_cholesky(&lower, gradient)
    }

    fn curvature_terms(
        &self,
        hessian: &[Vec<f64>],
        vectors: &[Vec<f64>],
    ) -> Result<Option<CurvatureTerms>> {
        let Ok(lower) = mantra_model::cholesky(hessian) else {
            return Ok(None);
        };
        let inverse_quadratic_forms = vectors
            .iter()
            .map(|vector| {
                let solved = crate::solve_cholesky(&lower, vector)?;
                Ok(vector.iter().zip(&solved).map(|(a, b)| a * b).sum())
            })
            .collect::<Result<_>>()?;
        Ok(Some(CurvatureTerms {
            log_determinant: crate::logdet_from_cholesky(&lower),
            inverse_quadratic_forms,
        }))
    }
}

/// A converged (or iteration-capped) Newton mode search: the final point, the carrier evaluated
/// there, and the search's own bookkeeping.
pub(crate) struct NewtonModeOutcome {
    pub point: Vec<f64>,
    pub carrier: SubjectModeCarrier,
    pub iterations: usize,
    pub converged: bool,
    pub gradient_norm: f64,
    pub termination: SearchTermination,
}

/// Why a Newton mode search stopped (issue #52 Stage 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SearchTermination {
    /// The gradient norm reached the tolerance.
    Converged,
    /// The iteration budget ran out first.
    IterationLimit,
    /// A gradient-norm or either-or search found no step along its direction that its merit accepts
    /// ([`LineSearchMerit::GradientNorm`] and [`LineSearchMerit::GradientNormOrObjectiveValue`]
    /// only): further iterations would repeat the direction from the same point.
    LineSearchExhausted,
    /// No scaling of the step could be evaluated at all — the kernel or the individual-parameter
    /// expressions failed at every backtrack, right down to the floor (issue #52 Stage 2). The last
    /// evaluable point is reported. It happens where a projected search's step is astronomically
    /// large, so even a `1e-8` fraction of it overflows an `exp`; propagating the error instead
    /// would drop the subject from an objective that is otherwise perfectly well defined.
    StepNotEvaluable,
}

/// How far a trust-region-bounded search may move in one step, as a multiple of each coordinate's
/// own prior standard deviation (issue #52 Stage 2). The block search's estimating equation has
/// several roots on sparse data at large `π`: from the zero start an unbounded Newton step can land
/// in a basin 3–4 prior standard deviations away, whose root is 8–45 nats worse than
/// `joint_laplace` and which *both* nats checks accept, because their estimate is local to whatever
/// root was reached (`validation/iov/README.md` §5). Bounding each step to one prior standard
/// deviation keeps the search on the branch continuously connected to the prior mean; a legitimate
/// mode reached that way is unchanged, only the path to it is.
///
/// The bound is on the *first* step only in effect: it doubles after every step the search takes in
/// full, so a mode genuinely far from the prior mean (off-profile data, where the conditional mode
/// sits tens of standard deviations out — `validation/iov/README.md` §5) is still reached in a
/// handful of iterations, by walking there rather than jumping.
pub(crate) const PRIOR_TRUST_REGION_STANDARD_DEVIATIONS: f64 = 1.0;

/// How the trust region grows after a step the line search accepted in full.
const TRUST_REGION_GROWTH: f64 = 2.0;

/// Maps a projected search's step to the full latent step it produces.
pub(crate) type StepLift<'a> = &'a dyn Fn(&[f64]) -> Vec<f64>;

/// Per-coordinate step bounds over the *full* latent vector, and the lift a projected search needs
/// to express its own step in those coordinates.
pub(crate) struct TrustRegion<'a> {
    /// `PRIOR_TRUST_REGION_STANDARD_DEVIATIONS * sd` for every full latent coordinate.
    pub(crate) caps: Vec<f64>,
    /// Maps a searched step to the full latent step it produces; `None` when the search is already
    /// in full coordinates.
    pub(crate) lift: Option<StepLift<'a>>,
}

impl TrustRegion<'_> {
    /// The prior standard deviation of every coordinate of `[eta; kappa_0; ...; kappa_{K-1};
    /// period_kappa_0; ...; period_kappa_{M-1}]` (issue #81 Stage 2a phase 5b extends this one
    /// tier; `period_group_count = 0` degenerates exactly to the pre-phase-5b caps).
    pub(crate) fn from_prior(
        model: &ExecutableModelPlan,
        group_count: usize,
        period_group_count: usize,
    ) -> Self {
        let mut caps: Vec<f64> = (0..model.eta_dimension())
            .map(|i| PRIOR_TRUST_REGION_STANDARD_DEVIATIONS * model.omega[i][i].max(0.0).sqrt())
            .collect();
        if let Some(block) = model.occasion_block.as_ref() {
            for _ in 0..group_count {
                caps.extend((0..model.kappa_dimension()).map(|i| {
                    PRIOR_TRUST_REGION_STANDARD_DEVIATIONS * block.pi[i][i].max(0.0).sqrt()
                }));
            }
        }
        if let Some(block) = model.period_block.as_ref() {
            for _ in 0..period_group_count {
                caps.extend((0..model.period_dimension()).map(|i| {
                    PRIOR_TRUST_REGION_STANDARD_DEVIATIONS * block.rho[i][i].max(0.0).sqrt()
                }));
            }
        }
        Self { caps, lift: None }
    }

    /// The largest `s <= 1` for which every full coordinate of `s * step` stays within `radius`
    /// times its cap.
    fn scale(&self, step: &[f64], radius: f64) -> f64 {
        let full = match self.lift {
            Some(lift) => lift(step),
            None => step.to_vec(),
        };
        let mut scale = 1.0_f64;
        for (value, cap) in full.iter().zip(&self.caps) {
            if !value.is_finite() {
                return 0.0;
            }
            let cap = cap * radius;
            if cap > 0.0 && value.abs() > cap {
                scale = scale.min(cap / value.abs());
            }
        }
        scale
    }
}

/// Smallest backtracking factor a [`LineSearchMerit::GradientNorm`] or
/// [`LineSearchMerit::GradientNormOrObjectiveValue`] search tries before it stops
/// with [`SearchTermination::LineSearchExhausted`] (`2⁻²⁰`).
const GRADIENT_NORM_BACKTRACK_FLOOR: f64 = 1.0 / 1_048_576.0;

/// What a backtracking step must not increase to be accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LineSearchMerit {
    /// The conditional NLL: right whenever `evaluate`'s gradient is the objective's own gradient.
    ObjectiveValue,
    /// The gradient norm: for a search whose "gradient" is an estimating equation with no scalar
    /// potential (`block_elimination`'s washout-truncated gradient), where the NLL is not a
    /// valid merit function for its direction.
    GradientNorm,
    /// The conditional NLL, but also accepting a step that raises it by no more than rounding
    /// noise (`crate::conditional_objective_roundoff_slack`, `1e-12 · max(1, |NLL|)`) while
    /// lowering the gradient norm: for tight inner solves
    /// (`linearized_kappa`'s kappa mode) and screened full-width searches (`shrink_to_prior_mean`, the
    /// composed fallback) whose tolerance sits where an exact decrease is no longer representable in
    /// the objective. With the plain merit a K = 181 screened search spent ~60 full-width evaluations
    /// backtracking such steps.
    ObjectiveValueWithRoundoffSlack,
    /// Either the gradient norm or the NLL: for an estimating-equation search whose gradient is
    /// close to the objective's own far from its root, so a step towards lower NLL is progress even
    /// when it does not yet lower the gradient norm. Neither criterion is monotone along such a
    /// search, so a step is also refused when it returns to a point already accepted (both values
    /// within [`REVISIT_RELATIVE_TOLERANCE`]): an every-dose Ka subject at K = 181 otherwise accepted
    /// an exact three-step cycle (NLL 99 → 2710 → 3832 → 99, each step lowering one of the two)
    /// until its iteration budget ran out. A stronger guard (a Fletcher–Leyffer filter, or requiring
    /// a record-low NLL) was tried and rejected: the off-profile searches this merit exists for
    /// (`block_elimination::tests`, observations × 0.2) need to pass back above earlier values.
    GradientNormOrObjectiveValue,
}

/// The Euclidean norm: [`newton_mode_search`]'s gradient norm for a search in the latent
/// coordinates themselves. Every production search runs in a whitened basis; the tests of the
/// search itself do not.
#[cfg(test)]
pub(crate) fn euclidean_norm(vector: &[f64]) -> f64 {
    vector.iter().map(|g| g * g).sum::<f64>().sqrt()
}

/// The merit of a search for the mode of an exact conditional objective (`joint_laplace` and the
/// group searches), cold or warm started.
///
/// Near the mode the decrease a Newton step still has to make is below the objective's rounding
/// resolution, and the plain [`LineSearchMerit::ObjectiveValue`] then accepts or refuses the step
/// by rounding luck: a refused step is backtracked to its floor, and the search runs to its
/// iteration budget one `1e-8` fraction of a step at a time. A warm start begins in that regime.
/// A cold start reaches it whenever its tolerance is tighter than the gradient at which the
/// decrease stops being resolvable (issue #280: at `1e-9`, subjects of a three-subject fixture
/// used all 200 iterations at points whose next step met the tolerance).
pub(crate) const MODE_SEARCH_MERIT: LineSearchMerit =
    LineSearchMerit::ObjectiveValueWithRoundoffSlack;

/// How close, relative to magnitude, both the gradient norm and the NLL of a candidate must be to an
/// accepted point's for [`LineSearchMerit::GradientNormOrObjectiveValue`] to treat it as a revisit.
const REVISIT_RELATIVE_TOLERANCE: f64 = 1e-6;

/// Plain Newton iteration with a backtracking line search over whatever coordinates `evaluate`
/// is parameterized by (issue #52 Stage 2): `joint_laplace` searches the full `[eta; kappa]`
/// vector, `shrink_to_prior_mean` only its identified coordinates, and `linearized_kappa` only
/// eta. `evaluate` returns the objective, gradient, and curvature *in those same coordinates*.
///
/// `gradient_norm` is the norm the search stops on, the gradient-norm merits compare and the
/// outcome reports. A search in the basis where the prior is the identity (issue #280) passes the
/// norm of its gradient mapped back to the latent vector
/// ([`PriorWhitening::latent_gradient_norm`]), so that the tolerance means what it meant before
/// the search moved basis; a search in the latent coordinates themselves passes
/// [`euclidean_norm`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn newton_mode_search<F>(
    evaluate: F,
    start: Vec<f64>,
    tolerance: f64,
    max_iterations: usize,
    linear_algebra: &dyn ModeLinearAlgebra,
    merit: LineSearchMerit,
    trust_region: Option<&TrustRegion<'_>>,
    gradient_norm_of: &dyn Fn(&[f64]) -> f64,
) -> Result<NewtonModeOutcome>
where
    F: Fn(&[f64]) -> Result<SubjectModeCarrier>,
{
    let mut point = start;
    let mut carrier = evaluate(&point)?;
    let mut iterations = 0;
    let mut termination = SearchTermination::IterationLimit;
    let mut gradient_norm = 0.0;
    let norm_of = |carrier: &SubjectModeCarrier| gradient_norm_of(&carrier.gradient);
    // Every accepted (gradient norm, NLL) pair, so the either-or merit can refuse a revisit.
    let mut accepted = vec![(norm_of(&carrier), carrier.conditional_nll)];
    // The trust region starts at one prior standard deviation and doubles after every step taken in
    // full, so only the first steps out of the prior mean are bounded.
    let mut trust_region_radius = 1.0_f64;
    'iterations: for iteration in 0..max_iterations {
        iterations = iteration + 1;
        gradient_norm = norm_of(&carrier);
        if gradient_norm <= tolerance {
            termination = SearchTermination::Converged;
            break;
        }
        let mut step = linear_algebra.newton_step(&carrier.hessian, &carrier.gradient)?;
        let scale = match trust_region {
            Some(trust_region) => trust_region.scale(&step, trust_region_radius),
            // Unbounded, except where the Hessian has no Cholesky factor (issue #293): the step
            // is then the damped one, `-(H + d I)^-1 g` with `d` just past the most negative
            // eigenvalue, which is as long as the inverse of that margin (7.6e9 search units
            // from an indefinite cold start of a one-compartment occasion subject). Backtracking
            // never brought it back to the scale of the prior (the line search gives up at
            // `1e-8` of a step and keeps the trial), and the search cycled between the prior
            // mean and a point 57 units out until its budget ran out. Such a step is bounded to
            // the radius the search already keeps, in its own coordinates (each at most one
            // prior standard deviation); a positive definite Hessian's step never is.
            None if linear_algebra.is_indefinite_curvature(&carrier.hessian)? => {
                step.iter().fold(1.0_f64, |scale, value| {
                    if !value.is_finite() {
                        0.0
                    } else if value.abs() > trust_region_radius {
                        scale.min(trust_region_radius / value.abs())
                    } else {
                        scale
                    }
                })
            }
            None => 1.0,
        };
        if scale < 1.0 {
            for value in &mut step {
                *value *= scale;
            }
        }
        let accept = |candidate: &SubjectModeCarrier, start: &SubjectModeCarrier| match merit {
            LineSearchMerit::ObjectiveValue => candidate.conditional_nll <= start.conditional_nll,
            LineSearchMerit::GradientNorm => norm_of(candidate) <= norm_of(start),
            LineSearchMerit::GradientNormOrObjectiveValue => {
                let norm = norm_of(candidate);
                let nll = candidate.conditional_nll;
                // The norm is compared purely relatively (it shrinks by orders near the root, where
                // an absolute floor would call every converging step a revisit); the NLL relative to
                // at least 1.
                let revisits = |&(n, l): &(f64, f64)| {
                    (norm - n).abs() <= REVISIT_RELATIVE_TOLERANCE * norm.max(n)
                        && (nll - l).abs()
                            <= REVISIT_RELATIVE_TOLERANCE * nll.abs().max(l.abs()).max(1.0)
                };
                (norm <= norm_of(start) || nll <= start.conditional_nll)
                    && !accepted.iter().any(revisits)
            }
            LineSearchMerit::ObjectiveValueWithRoundoffSlack => {
                candidate.conditional_nll <= start.conditional_nll
                    || (candidate.conditional_nll
                        <= start.conditional_nll
                            + crate::conditional_objective_roundoff_slack(start.conditional_nll)
                        && norm_of(candidate) < norm_of(start))
            }
        };
        let mut alpha = 1.0_f64;
        loop {
            let candidate: Vec<f64> = point
                .iter()
                .zip(&step)
                .map(|(p, s)| p - alpha * s)
                .collect();
            // A full (or nearly-full) Newton step can overshoot into a region the analytic
            // one-compartment kernel would happily evaluate (it is closed-form for any finite
            // eta/kappa) but that drives `generic_ode`'s BDF solver unstable — a solver failure at
            // a candidate is treated the same as "this step made the objective worse": shrink
            // alpha and try again, rather than propagating the error immediately. Only once alpha
            // has already shrunk below the floor and the solve *still* fails is the error genuine
            // rather than a transient overshoot, so it propagates then.
            //
            // A gradient-norm search instead stops at its own floor without moving: its merit is
            // the only thing that keeps an estimating-equation search honest, and force-accepting a
            // step that raises it just repeats the same failing direction from nearly the same
            // point until the iteration budget runs out.
            let exhausted = matches!(
                merit,
                LineSearchMerit::GradientNorm | LineSearchMerit::GradientNormOrObjectiveValue
            ) && alpha < GRADIENT_NORM_BACKTRACK_FLOOR;
            if exhausted {
                termination = SearchTermination::LineSearchExhausted;
                break 'iterations;
            }
            match evaluate(&candidate) {
                Ok(candidate_carrier) => {
                    if accept(&candidate_carrier, &carrier) || alpha < 1e-8 {
                        accepted.push((
                            norm_of(&candidate_carrier),
                            candidate_carrier.conditional_nll,
                        ));
                        point = candidate;
                        carrier = candidate_carrier;
                        if alpha == 1.0 {
                            trust_region_radius *= TRUST_REGION_GROWTH;
                        }
                        break;
                    }
                }
                Err(_) => {
                    // Not even a `1e-8` fraction of this step can be evaluated: the step itself is
                    // astronomically large (a projected search whose curvature is nearly flat in a
                    // searched coordinate), not a transient overshoot. Stop at the last evaluable
                    // point and record why, rather than dropping a subject whose objective is
                    // perfectly well defined everywhere the search has actually been.
                    if alpha < 1e-8 {
                        termination = SearchTermination::StepNotEvaluable;
                        break 'iterations;
                    }
                }
            }
            alpha *= 0.5;
        }
    }
    Ok(NewtonModeOutcome {
        point,
        carrier,
        iterations,
        converged: termination == SearchTermination::Converged,
        gradient_norm,
        termination,
    })
}

/// Occasion-aware *data-only* Fisher information with respect to the subject's global latent
/// vector `[eta; kappa_group_0; ...]` (issue #52 Stage 2): the width-`n` analogue of
/// `crate::subject_data_fisher_information`, summing `fisher_weight(prediction) * g gᵀ` over every
/// included (observed or censored) record, where `g` is that prediction's exact latent gradient.
/// Missing and excluded records contribute nothing. No prior term — this measures only what the
/// data can say about each coordinate, which is what identifiability screening needs.
pub(crate) fn subject_occasion_aware_data_fisher_information(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<Vec<f64>>> {
    subject_occasion_aware_data_fisher_information_with_period(
        model,
        subject,
        schedule,
        None,
        latent,
        generic_ode_solver,
    )
}

/// [`subject_occasion_aware_data_fisher_information`], threading a period schedule (issue #81
/// Stage 2a phase 3b) — carries no prior term, so it's naturally, exactly correct once the
/// sensitivity pass underneath is period-aware, with no separate declared-Rho-block math needed
/// (unlike the *expected*-information functions in `mantra-information::occasion_information`).
pub(crate) fn subject_occasion_aware_data_fisher_information_with_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<Vec<Vec<f64>>> {
    model.require_expected_information("occasion-aware data Fisher information")?;
    let n = latent.len();
    let sensitivities = simulate_subject_occasion_aware_with_second_order_sensitivities_and_period(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
    )?;
    let mut information = vec![vec![0.0; n]; n];
    for sensitivity in &sensitivities {
        let prediction = &sensitivity.prediction;
        if matches!(
            prediction.record_state,
            PredictionRecordState::Missing | PredictionRecordState::Excluded
        ) {
            continue;
        }
        let weight = prediction.fisher_weight(model.endpoint_residual(prediction.endpoint))?;
        for (row, left) in information.iter_mut().zip(&sensitivity.eta_gradient) {
            for (cell, right) in row.iter_mut().zip(&sensitivity.eta_gradient) {
                *cell += weight * left * right;
            }
        }
    }
    Ok(information)
}

/// The two inputs occasion-level (and, issue #81 Stage 2a phase 5d, period-level) screening needs
/// at `latent`, from a single second-order pass (issue #52 Stage 2): the diagonal of the data-only
/// Fisher information, and the exact data gradient of the conditional NLL. Both sum over included
/// records only, on the same convention as [`subject_occasion_aware_data_fisher_information`];
/// neither carries a prior term, so at `latent = 0` the gradient is also the *total* gradient of
/// the conditional-mode objective (a mean-zero Gaussian prior contributes exactly zero there) —
/// see [`subject_occasion_aware_data_fisher_information_with_period`]'s own doc comment for why no
/// separate prior-tier math is needed here either. `period_schedule = None` degenerates exactly to
/// the pre-phase-3b occasion-only case.
pub(crate) fn subject_occasion_aware_screening_inputs_with_period(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    latent: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(Vec<f64>, Vec<f64>)> {
    model.require_expected_information("occasion-aware screening")?;
    let n = latent.len();
    let sensitivities = simulate_subject_occasion_aware_with_second_order_sensitivities_and_period(
        model,
        subject,
        schedule,
        period_schedule,
        latent,
        generic_ode_solver,
    )?;
    let mut information_diagonal = vec![0.0; n];
    let mut gradient = vec![0.0; n];
    for sensitivity in &sensitivities {
        let prediction = &sensitivity.prediction;
        if matches!(
            prediction.record_state,
            PredictionRecordState::Missing | PredictionRecordState::Excluded
        ) {
            continue;
        }
        let weight = prediction.fisher_weight(model.endpoint_residual(prediction.endpoint))?;
        for (cell, g) in information_diagonal
            .iter_mut()
            .zip(&sensitivity.eta_gradient)
        {
            *cell += weight * g * g;
        }
        let Some((_, d1, _, scale)) =
            record_nll_derivatives(prediction, model.endpoint_residual(prediction.endpoint))?
        else {
            continue;
        };
        for (cell, g) in gradient
            .iter_mut()
            .zip(crate::in_record_units(&sensitivity.eta_gradient, scale).iter())
        {
            *cell += d1 * g;
        }
    }
    Ok((information_diagonal, gradient))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::occasions::{build_subject_period_schedule, build_subject_schedule};
    use crate::simulate_subject;
    use mantra_data::{
        compile_event_document, load_event_document, DoseAdministration, DoseTagValue,
    };
    use mantra_model::{
        load_model_package, OccasionKey, OccasionRule, OccasionSharing, OccasionTrigger,
        PreBoundaryPolicy,
    };
    use mantra_types::SubjectId;
    use std::collections::BTreeMap;

    /// Issue #326: a truncated window moves a generated event's derivatives, formed with its root
    /// occasion's effects in the window's last block, to where that occasion's block sits when the
    /// solve applies the event. A rescue `30 exp(ETA_T + KAPPA)` after the dose at 0 lands in the
    /// occasion the dose at 24 opens: with a lookahead of one nothing leaves the window, and every
    /// slot equals the full pass's; with none, the rescue's root has left it while the rescue
    /// moves with that occasion's effect, and the pass is refused by name.
    #[test]
    fn a_truncated_window_carries_a_generated_event_rooted_in_an_earlier_occasion() {
        for reset in [false, true] {
            a_truncated_window_carries_an_event(reset);
        }
    }

    /// The generated event is a dose, or a reset to a starting amount that reads the occasion
    /// effect: the second occasion's, where it falls (issues #105, #332).
    fn a_truncated_window_carries_an_event(reset: bool) {
        let mut model: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../validation/model_events/fixtures/rescue.model.json"
        ))
        .unwrap();
        let science = &mut model["scientific_model"];
        science["parameters"][1]["value"] = serde_json::json!(30.0);
        science["random_effects"].as_array_mut().unwrap().push(
            serde_json::json!({"id": "IOV", "effects": ["KAPPA"], "covariance": [[0.04]],
                "level": {"occasion": {"trigger": {"kind": "dose"},
                                       "sharing": {"mode": "independent"},
                                       "before_first_boundary": "own_occasion"}}}),
        );
        science["individual_parameters"][1]["expression"] = serde_json::json!(
            {"op": "multiply", "args": [{"op": "fixed", "id": "TRES"},
             {"op": "exp", "arg": {"op": "add", "args": [
                 {"op": "random_effect", "id": "ETA_T"},
                 {"op": "random_effect", "id": "KAPPA"}]}}]});
        science["model_events"] = serde_json::json!([{
            "id": "rescue",
            "trigger": {"kind": "record", "anchor": {"kind": "dose", "basis": "record"},
                        "select": "each"},
            "events": [{"delay": {"source": "individual", "id": "TRES_i"},
                        "unit": {"symbol": "h"},
                        "action": {"kind": "dose", "administration": "iv",
                                   "amount": {"source": "literal", "value": 5.0}}}]}]);
        if reset {
            science["individual_parameters"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({"id": "A0_i", "unit": {"symbol": "mg"},
                    "expression": {"op": "multiply", "args": [
                        {"op": "constant", "value": 5.0},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA"}}]}}));
            science["components"][0]["initial_state"] =
                serde_json::json!({"A": {"source": "individual", "id": "A0_i"}});
            science["model_events"][0]["events"][0]["action"] =
                serde_json::json!({"kind": "reset", "compartments": "all"});
        }
        let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let mut records = vec![
            serde_json::json!({"subject": "1", "time": 0.0, "order": 0, "source_row": 0,
                               "kind": "dose", "administration": "iv", "amount": 10.0}),
            serde_json::json!({"subject": "1", "time": 24.0, "order": 0, "source_row": 1,
                               "kind": "dose", "administration": "iv", "amount": 10.0}),
        ];
        for (row, time) in [1.0, 3.0, 5.0, 8.0, 26.0, 28.0, 32.0, 36.0, 40.0]
            .iter()
            .enumerate()
        {
            records.push(serde_json::json!({"subject": "1", "time": time, "order": 1,
                "source_row": row + 2, "kind": "observation", "value": 1.0}));
        }
        let document = serde_json::json!({"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records});
        let subject = compile_event_document(
            &load_event_document(&serde_json::to_vec(&document).unwrap())
                .unwrap()
                .document,
        )
        .unwrap()
        .subjects
        .remove(0);
        let schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        assert_eq!(schedule.group_count(), 2);
        // The rescue after the dose at 0 lands at 30 exp(0.15) = 34.9 h, in the second occasion.
        let latent = [0.1, 0.05, 0.1, -0.1];
        let (q, r, k) = (2, 1, 2);
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let pass = |scope| {
            occasion_aware_second_order_pass_with_fixed(
                &plan, &subject, &schedule, None, &latent, solver, scope, 0,
            )
        };
        let full = pass(DerivativeScope::Full).unwrap();
        let windowed = pass(DerivativeScope::Truncated {
            lookahead: 1,
            period_lookahead: 0,
        })
        .unwrap();
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0);
        if reset {
            // `5 exp(kappa_2)` at `30 exp(eta_T + kappa_1)`, then the decay.
            use mantra_types::math::exp;
            let (rate, at) = (0.3 * exp(latent[0]), 30.0 * exp(latent[1] + latent[2]));
            for record in &full.records {
                let time = record.prediction.time;
                if time > at {
                    let want = 5.0 * exp(latent[3]) * exp(-rate * (time - at));
                    assert!(close(record.dual.value, want), "{time}");
                }
            }
        }
        let mut moved = false;
        for (full_record, record) in full.records.iter().zip(&windowed.records) {
            let slots = record.global_slots(q, r, 0, k);
            for (local, global) in slots.iter().enumerate() {
                let Some(global) = global else { continue };
                let (got, want) = (
                    record.dual.gradient[local],
                    full_record.dual.gradient[*global],
                );
                assert!(
                    close(got, want),
                    "row {}: slot {local} (global {global}) {got} against {want}",
                    record.prediction.source_row
                );
                for (other, other_global) in slots.iter().enumerate() {
                    let Some(other_global) = other_global else {
                        continue;
                    };
                    let (got, want) = (
                        record.dual.hessian[local][other],
                        full_record.dual.hessian[*global][*other_global],
                    );
                    assert!(
                        close(got, want),
                        "row {}: hessian",
                        record.prediction.source_row
                    );
                }
            }
            // After the rescue, the first occasion's effect moves the second occasion's records.
            if record.prediction.time > 35.0 && full_record.dual.gradient[q] != 0.0 {
                moved = true;
            }
        }
        assert!(
            moved,
            "no record after the rescue moves with the first occasion's effect"
        );
        let Err(error) = pass(DerivativeScope::Truncated {
            lookahead: 0,
            period_lookahead: 0,
        }) else {
            panic!("a rescue whose root left the window was carried");
        };
        let error = error.to_string();
        assert!(
            error.contains("left a truncated derivative scope's window"),
            "{error}"
        );
    }

    /// A carrier over a scalar coordinate with the given value, gradient and curvature.
    fn scalar_carrier(nll: f64, gradient: f64, curvature: f64) -> SubjectModeCarrier {
        SubjectModeCarrier {
            conditional_nll: nll,
            gradient: vec![gradient],
            hessian: vec![vec![curvature]],
            predictions: Vec::new(),
            endpoints: crate::objective_decomposition::EndpointTerms::unrecorded(),
        }
    }

    /// Issue #52 Stage 2: a step no scaling can evaluate stops the search at its last evaluable
    /// point with `StepNotEvaluable`, instead of propagating the error and dropping a subject whose
    /// objective is well defined everywhere the search has been. `F(x) = x - 2` has its root at 2,
    /// but with curvature `1e-12` the Newton step is `1e12`, and the model here refuses to evaluate
    /// anything beyond `|x| = 10` — as an `exp` overflow does.
    #[test]
    fn a_step_that_cannot_be_evaluated_at_any_scale_stops_the_search() {
        let evaluate = |x: &[f64]| -> Result<SubjectModeCarrier> {
            if x[0].abs() > 10.0 {
                return Err(MantraError::Numerical(
                    "individual-parameter expression or derivative produced a non-finite value"
                        .into(),
                ));
            }
            Ok(scalar_carrier(x[0], x[0] - 2.0, 1e-12))
        };
        let outcome = newton_mode_search(
            evaluate,
            vec![0.0],
            1e-8,
            20,
            &DenseDampedCholesky,
            LineSearchMerit::ObjectiveValue,
            None,
            &euclidean_norm,
        )
        .expect("the search must not propagate the error");
        assert_eq!(outcome.termination, SearchTermination::StepNotEvaluable);
        assert!(!outcome.converged);
        assert_eq!(outcome.point, vec![0.0], "the last evaluable point is kept");
    }

    /// The caps are the prior standard deviations of `[eta; kappa_0; ...]`, in latent order.
    #[test]
    fn prior_trust_region_caps_are_the_prior_standard_deviations() {
        let plan = crate::iov_test_support::oral_ka_iov_plan(0.4);
        let region = TrustRegion::from_prior(&plan, 3, 0);
        let expected: Vec<f64> = vec![
            0.09_f64.sqrt(),
            0.04_f64.sqrt(),
            0.04_f64.sqrt(),
            0.4,
            0.4,
            0.4,
        ];
        assert_eq!(region.caps.len(), expected.len());
        for (value, expected) in region.caps.iter().zip(&expected) {
            assert!((value - expected).abs() < 1e-12, "{value} vs {expected}");
        }
        // A step within the caps is untouched; one beyond them is scaled to touch the tightest cap.
        assert_eq!(region.scale(&[0.1, 0.1, 0.1, 0.2, 0.2, 0.2], 1.0), 1.0);
        let scale = region.scale(&[0.0, 0.0, 0.0, 0.0, 0.0, 4.0], 1.0);
        assert!((scale - 0.1).abs() < 1e-12, "{scale}");
        // A grown radius admits a proportionally larger step.
        let scale = region.scale(&[0.0, 0.0, 0.0, 0.0, 0.0, 4.0], 4.0);
        assert!((scale - 0.4).abs() < 1e-12, "{scale}");
    }

    fn oral_plan() -> ExecutableModelPlan {
        load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap()
    }

    fn oral_events(subject_id: &str) -> SubjectEvents {
        let document = load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap()
        .document;
        let population = compile_event_document(&document).unwrap();
        population
            .subjects
            .into_iter()
            .find(|s| s.subject == SubjectId(subject_id.into()))
            .unwrap()
    }

    #[test]
    fn k_zero_reproduces_the_plain_one_compartment_simulation_bit_for_bit() {
        let plan = oral_plan();
        let subject = oral_events("subject-1");
        // No occasion block: the schedule collapses to one group covering the whole subject
        // (every_dose is arbitrary here — the point is K == 1, i.e. no switch is ever inserted).
        let rule = OccasionRule {
            trigger: OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: None,
            },
            sharing: OccasionSharing::Independent,
            before_first_boundary: PreBoundaryPolicy::OwnOccasion,
            missing_value: None,
        };
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert_eq!(
            schedule.group_count(),
            1,
            "own_occasion collapses to one group here"
        );
        let eta = [0.1, -0.05, 0.02];
        let occasion_aware =
            simulate_subject_occasion_aware(&plan, &subject, &schedule, &eta, Default::default())
                .unwrap();
        let plain = simulate_subject(
            &plan,
            &subject,
            &eta,
            mantra_model::GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(occasion_aware.len(), plain.len());
        for (a, b) in occasion_aware.iter().zip(&plain) {
            assert_eq!(a.time, b.time);
            assert_eq!(a.prediction, b.prediction, "must match bit-for-bit at K=1");
        }
    }

    fn iov_plan() -> ExecutableModelPlan {
        load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap()
    }

    fn tagged_dose(time: f64, formulation: &str) -> mantra_data::EventRecord {
        let mut tags = BTreeMap::new();
        tags.insert(
            "formulation".to_owned(),
            DoseTagValue::Level(formulation.into()),
        );
        mantra_data::EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row: (time as usize) * 10,
            event: EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags,
            },
        }
    }

    fn observation(time: f64, source_row: usize, value: f64) -> mantra_data::EventRecord {
        mantra_data::EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row,
            event: EventKind::Observation { value },
        }
    }

    /// The iov_formulation fixture's occasion rule (tag_change, pooled_by_key on formulation).
    fn formulation_rule() -> OccasionRule {
        OccasionRule {
            trigger: OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: Some("formulation".into()),
            },
            sharing: OccasionSharing::PooledByKey {
                key: OccasionKey::DoseTag {
                    tag: "formulation".into(),
                },
            },
            before_first_boundary: PreBoundaryPolicy::Reject,
            missing_value: None,
        }
    }

    #[test]
    fn a_switch_between_two_occasions_changes_clearance_but_state_carries_over() {
        let plan = iov_plan();
        // Long washout between occasions so the second occasion's prediction is dominated by its
        // own dose, but the state (a leftover trace of drug) still technically carries over —
        // this test only checks that occasion 2's clearance differs from occasion 1's, not the
        // carry-over magnitude (that is a Stage 2 later-phase oracle test).
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                tagged_dose(0.0, "tablet"),
                observation(1.0, 1, 0.0),
                tagged_dose(500.0, "solution"),
                observation(501.0, 3, 0.0),
            ],
        };
        let schedule = build_subject_schedule(&formulation_rule(), &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        // eta = [0,0,0]; kappa_0 = 0.3 (tablet), kappa_1 = -0.3 (solution): CL differs by
        // exp(0.6) between them.
        let latent = [0.0, 0.0, 0.0, 0.3, -0.3];
        let predictions = simulate_subject_occasion_aware(
            &plan,
            &subject,
            &schedule,
            &latent,
            Default::default(),
        )
        .unwrap();
        assert_eq!(predictions.len(), 2);
        // Both predictions come right after their own occasion's dose, so a larger kappa_0
        // (faster clearance) gives a *lower* concentration at t=1 than kappa_1's slower
        // clearance gives at t=501 (which is otherwise the same dose/time-since-dose shape).
        assert!(predictions[0].prediction < predictions[1].prediction);

        // Independent cross-check: simulate each occasion alone (state starts at zero, since the
        // washout is long enough that occasion 1's leftover drug is negligible at t=501) using
        // the ordinary, non-occasion-aware simulate_subject with each occasion's own fixed kappa
        // folded into a plain (no-occasion) plan via with_pi/individual expression substitution
        // is not available directly, so instead recompute analytically: C(t) =
        // amount*F*ka/(V*(ka-k)) * (exp(-k*t) - exp(-ka*t)), one-compartment first-order oral.
        let cl0 = 4.0 * math::exp(0.3_f64);
        let v = 20.0;
        let ka = 1.2;
        let k0 = cl0 / v;
        let oral = |amount: f64, k: f64, ka: f64, v: f64, t: f64| -> f64 {
            amount * ka / (v * (ka - k)) * (math::exp(-k * t) - math::exp(-ka * t))
        };
        let expected0 = oral(100.0, k0, ka, v, 1.0);
        assert!(
            (predictions[0].prediction - expected0).abs() < 1e-9,
            "{} vs {expected0}",
            predictions[0].prediction
        );
        let cl1 = 4.0 * math::exp(-0.3_f64);
        let k1 = cl1 / v;
        let expected1 = oral(100.0, k1, ka, v, 1.0);
        assert!(
            (predictions[1].prediction - expected1).abs() < 1e-9,
            "{} vs {expected1}",
            predictions[1].prediction
        );
    }

    /// With a single occasion group, `block_count = 1` in both the local and global
    /// `OccasionBlockGradient` layouts, so there is no second block to ever disagree with —
    /// `conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse` must
    /// reproduce the exact contraction bit-for-bit here, exactly as
    /// `occasion_block_gradient_with_zero_blocks_matches_plain_gradient`
    /// (`mantra_model::tensor`) shows the underlying grading degenerates identically.
    #[test]
    fn block_sparse_contraction_matches_the_exact_contraction_when_there_is_only_one_occasion() {
        let plan = iov_plan();
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                tagged_dose(0.0, "tablet"),
                observation(1.0, 1, 0.0),
                observation(6.0, 2, 0.0),
            ],
        };
        let schedule = build_subject_schedule(&formulation_rule(), &subject).unwrap();
        assert_eq!(schedule.group_count(), 1);
        let latent = [0.05, -0.1, 0.03, 0.2];
        let p = plan.fixed_parameter_ids.len();
        let s = plan.residual_parameter_count();
        let mut fixed_residual_direction = vec![0.0; p + s];
        fixed_residual_direction[0] = 1.0;
        let latent_direction: Vec<f64> = (0..latent.len()).map(|i| 0.3 + 0.1 * i as f64).collect();

        let exact = conditional_nll_occasion_aware_directional_third_order_contraction(
            &plan,
            &subject,
            &schedule,
            &latent,
            &fixed_residual_direction,
            &latent_direction,
        )
        .unwrap();
        let block_sparse =
            conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse(
                &plan,
                &subject,
                &schedule,
                &latent,
                &fixed_residual_direction,
                &latent_direction,
            )
            .unwrap();
        for (row_a, row_b) in exact.iter().zip(&block_sparse) {
            for (a, b) in row_a.iter().zip(row_b) {
                assert!((a - b).abs() < 1e-9, "{a} vs {b}");
            }
        }
    }

    /// Across a real occasion switch (the same short-washout fixture
    /// `a_switch_between_two_occasions_changes_clearance_but_state_carries_over` uses), the
    /// block-sparse candidate drops genuine cross-occasion carry-over sensitivity — it is an
    /// approximation, not a re-derivation of an exact sparsity (`GradingPolicy::
    /// OccasionBlockGradient`'s doc comment). This checks the gap stays small against the exact
    /// contraction (issue #52's round-1 primitive, itself validated to oracle precision), without
    /// asserting it is exactly zero.
    #[test]
    fn block_sparse_contraction_stays_close_to_the_exact_contraction_across_a_switch() {
        let plan = iov_plan();
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                tagged_dose(0.0, "tablet"),
                observation(1.0, 1, 0.0),
                observation(6.0, 2, 0.0),
                tagged_dose(48.0, "solution"),
                observation(49.0, 4, 0.0),
                observation(54.0, 5, 0.0),
            ],
        };
        let schedule = build_subject_schedule(&formulation_rule(), &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        let latent = [0.05, -0.1, 0.03, 0.2, -0.15];
        let p = plan.fixed_parameter_ids.len();
        let s = plan.residual_parameter_count();
        let mut fixed_residual_direction = vec![0.0; p + s];
        fixed_residual_direction[0] = 1.0;
        let latent_direction: Vec<f64> = (0..latent.len()).map(|i| 0.3 + 0.1 * i as f64).collect();

        let exact = conditional_nll_occasion_aware_directional_third_order_contraction(
            &plan,
            &subject,
            &schedule,
            &latent,
            &fixed_residual_direction,
            &latent_direction,
        )
        .unwrap();
        let block_sparse =
            conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse(
                &plan,
                &subject,
                &schedule,
                &latent,
                &fixed_residual_direction,
                &latent_direction,
            )
            .unwrap();
        let max_abs =
            |m: &[Vec<f64>]| -> f64 { m.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max) };
        let max_diff: f64 = exact
            .iter()
            .zip(&block_sparse)
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let scale = max_abs(&exact).max(1.0);
        // Measured relative gap on this fixture is ~6e-6 (`validation/occasion_logdet_backend_spike/README.md`,
        // round 2); this bound is loose enough to tolerate model/fixture drift while still
        // catching a regression back to the pre-fix aliasing bug (issue #52 Stage 4 Gate A round
        // 2), which produced an O(1) relative gap on this same fixture.
        assert!(
            max_diff / scale < 1e-3,
            "block-sparse vs exact relative gap {} too large (max_diff={max_diff}, scale={scale})",
            max_diff / scale
        );
    }

    #[test]
    fn rejects_a_latent_vector_of_the_wrong_length() {
        let plan = iov_plan();
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![tagged_dose(0.0, "tablet"), observation(1.0, 1, 0.0)],
        };
        let schedule = build_subject_schedule(&formulation_rule(), &subject).unwrap();
        assert!(simulate_subject_occasion_aware(
            &plan,
            &subject,
            &schedule,
            &[0.0, 0.0, 0.0],
            Default::default()
        )
        .unwrap_err()
        .to_string()
        .contains("latent dimension"));
    }

    #[test]
    fn second_order_sensitivities_match_finite_differences_of_the_value_only_simulation() {
        let plan = iov_plan();
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                tagged_dose(0.0, "tablet"),
                observation(1.0, 1, 0.0),
                observation(6.0, 2, 0.0),
                tagged_dose(48.0, "solution"),
                observation(49.0, 4, 0.0),
                observation(54.0, 5, 0.0),
            ],
        };
        let schedule = build_subject_schedule(&formulation_rule(), &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        let latent = [0.05, -0.1, 0.03, 0.2, -0.15];
        let n = latent.len();
        let sensitivities = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &plan,
            &subject,
            &schedule,
            &latent,
            Default::default(),
        )
        .unwrap();
        let value_at = |latent: &[f64]| -> Vec<f64> {
            simulate_subject_occasion_aware(&plan, &subject, &schedule, latent, Default::default())
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect()
        };
        let step = 1e-6;
        for i in 0..n {
            let mut plus = latent;
            let mut minus = latent;
            plus[i] += step;
            minus[i] -= step;
            let values_plus = value_at(&plus);
            let values_minus = value_at(&minus);
            for (record_index, sensitivity) in sensitivities.iter().enumerate() {
                let fd = (values_plus[record_index] - values_minus[record_index]) / (2.0 * step);
                assert!(
                    (sensitivity.eta_gradient[i] - fd).abs() < 1e-5,
                    "record {record_index}, coordinate {i}: {} vs fd {fd}",
                    sensitivity.eta_gradient[i]
                );
            }
        }
        // The Hessian is checked via a second finite difference of the gradient itself.
        for i in 0..n {
            let mut plus = latent;
            let mut minus = latent;
            plus[i] += step;
            minus[i] -= step;
            let plus_sensitivities =
                simulate_subject_occasion_aware_with_second_order_sensitivities(
                    &plan,
                    &subject,
                    &schedule,
                    &plus,
                    Default::default(),
                )
                .unwrap();
            let minus_sensitivities =
                simulate_subject_occasion_aware_with_second_order_sensitivities(
                    &plan,
                    &subject,
                    &schedule,
                    &minus,
                    Default::default(),
                )
                .unwrap();
            for record_index in 0..sensitivities.len() {
                for j in 0..n {
                    let fd = (plus_sensitivities[record_index].eta_gradient[j]
                        - minus_sensitivities[record_index].eta_gradient[j])
                        / (2.0 * step);
                    assert!(
                        (sensitivities[record_index].eta_hessian[i][j] - fd).abs() < 1e-3,
                        "record {record_index}, ({i},{j}): {} vs fd {fd}",
                        sensitivities[record_index].eta_hessian[i][j]
                    );
                }
            }
        }
        // Occasion 1's predictions (indices 0-1) are *exactly* independent of kappa_1 (global
        // slot 4): kappa_1's own group does not exist yet at t=1/6, so its dual never carries a
        // nonzero derivative before the switch that introduces it, by construction of `embed`.
        for record_index in [0, 1] {
            assert_eq!(sensitivities[record_index].eta_gradient[4], 0.0);
        }
        // Occasion 2's predictions (indices 2-3) are only *nearly* independent of kappa_0 (slot
        // 3): a genuine one-compartment carry-over from occasion 1's leftover drug persists (this
        // is real pharmacokinetics, not a bug — exact zero here would actually indicate the state
        // was wrongly reset at the switch instead of carried over), just small after ~14
        // elimination half-lives of washout.
        for record_index in [2, 3] {
            assert!(
                sensitivities[record_index].eta_gradient[3].abs() < 1e-2,
                "carry-over sensitivity should be small, not exactly zero: {}",
                sensitivities[record_index].eta_gradient[3]
            );
        }
    }

    #[test]
    fn conditional_nll_gradient_hessian_matches_finite_differences_of_the_nll_itself() {
        let plan = iov_plan();
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                tagged_dose(0.0, "tablet"),
                observation(1.0, 1, 2.4),
                tagged_dose(48.0, "solution"),
                observation(49.0, 3, 2.6),
            ],
        };
        let schedule = build_subject_schedule(&formulation_rule(), &subject).unwrap();
        let latent = [0.05, -0.1, 0.03, 0.2, -0.15];
        let n = latent.len();
        let nll_at = |latent: &[f64]| -> f64 {
            conditional_nll_occasion_aware_gradient_hessian(
                &plan,
                &subject,
                &schedule,
                latent,
                Default::default(),
            )
            .unwrap()
            .conditional_nll
        };
        let carrier = conditional_nll_occasion_aware_gradient_hessian(
            &plan,
            &subject,
            &schedule,
            &latent,
            Default::default(),
        )
        .unwrap();
        let step = 1e-6;
        for i in 0..n {
            let mut plus = latent;
            let mut minus = latent;
            plus[i] += step;
            minus[i] -= step;
            let fd = (nll_at(&plus) - nll_at(&minus)) / (2.0 * step);
            assert!(
                (carrier.gradient[i] - fd).abs() < 1e-4,
                "coordinate {i}: {} vs fd {fd}",
                carrier.gradient[i]
            );
        }
        // Cross-group Hessian blocks are only *nearly* zero here (the t=49 record's carry-over
        // sensitivity to kappa_0 is small but real, per the same reasoning as
        // `second_order_sensitivities_...`'s carry-over check above); LatentPrior's own
        // contribution is exactly block-diagonal (covered directly by latent_prior's own tests),
        // so this residual is entirely the data term's genuine carry-over.
        assert!(carrier.hessian[3][4].abs() < 1e-2);
        assert!(carrier.hessian[4][3].abs() < 1e-2);
        assert_eq!(
            carrier.hessian[3][4], carrier.hessian[4][3],
            "Hessian must stay symmetric"
        );
    }

    /// A minimal one-eta, one-kappa, single-occasion IV bolus model — built inline rather than as
    /// a checked-in fixture, since this is the exact 2-random-effect shape
    /// `reference_marginal_loglik_2d` is designed for (issue #52 Stage 2's RQ1 thin vertical
    /// slice: `joint_laplace` end to end against an independent nested-quadrature oracle).
    fn single_eta_single_kappa_iv_plan(omega: f64, pi: f64) -> ExecutableModelPlan {
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "iv-one-eta-one-kappa",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega * omega]]},
                    {
                        "id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi * pi]],
                        "level": {"occasion": {
                            "trigger": {"kind": "dose"},
                            "sharing": {"mode": "independent"},
                            "before_first_boundary": "own_occasion"
                        }}
                    }
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}
                        ]}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration", "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// The `generic_ode` sibling of `single_eta_single_kappa_iv_plan` (issue #52 Stage 2,
    /// broadening the thin slice to the other Stage 2-supported kernel): identical parameters,
    /// random effects, and individual-parameter expressions, but the one-compartment IV dynamics
    /// are written out as a `generic_ode` component (`dA/dt = -(CL_i/V_i)*A`, `A` in amount
    /// units, not concentration — the endpoint reads the raw compartment state with no implicit
    /// division by volume) instead of using the closed-form kernel at all. Central holding raw
    /// amount (not concentration) means the same `dose*exp(-k*t)` closed form used elsewhere in
    /// this module cross-checks it directly, with no volume-scaling to account for.
    fn single_eta_single_kappa_generic_ode_plan(omega: f64, pi: f64) -> ExecutableModelPlan {
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "generic-ode-one-eta-one-kappa",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega * omega]]},
                    {
                        "id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi * pi]],
                        "level": {"occasion": {
                            "trigger": {"kind": "dose"},
                            "sharing": {"mode": "independent"},
                            "before_first_boundary": "own_occasion"
                        }}
                    }
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}
                        ]}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                     "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                         {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V_i"}},
                         {"op": "state", "id": "Central"}
                     ]}}],
                     "dosing": {"mode": "direct", "dose_compartment": "Central"}}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}}, "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// Single dose (one occasion, K=1) followed by `observations` evenly spaced samples on the
    /// single-eta/single-kappa IV model — the RQ1 "sampling density" axis (issue #52 Stage 2).
    fn single_occasion_iv_subject(observations: usize) -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events: std::iter::once(mantra_data::EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: BTreeMap::new(),
                },
            })
            .chain((1..=observations).map(|i| {
                let time = i as f64 * 9.0 / observations as f64;
                mantra_data::EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time,
                    order: None,
                    source_row: i,
                    // Deterministic, plausible-looking concentrations; the exact values do not
                    // matter for an accuracy comparison between two methods evaluating the *same*
                    // likelihood, only that the design spans a fixed 9h window regardless of how
                    // many samples fall in it (density varies, span does not).
                    event: EventKind::Observation {
                        value: 5.0 * math::exp(-0.2 * time),
                    },
                }
            }))
            .collect(),
        }
    }

    fn single_occasion_rule() -> OccasionRule {
        OccasionRule {
            trigger: OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: None,
            },
            sharing: OccasionSharing::Independent,
            before_first_boundary: PreBoundaryPolicy::OwnOccasion,
            missing_value: None,
        }
    }

    /// `joint_laplace`'s Laplace NLL against `reference_marginal_loglik_2d`'s independent nested-
    /// quadrature marginal NLL, for a one-eta/one-kappa/one-occasion subject (issue #52 Stage 2).
    fn laplace_vs_quadrature(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
        omega: f64,
        pi: f64,
    ) -> (OccasionAwareLaplaceResult, f64) {
        let laplace = evaluate_subject_occasion_aware_laplace(
            plan,
            subject,
            schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(laplace.converged, "{:?}", laplace);
        // reference_marginal_loglik_2d nests two 1D Simpson quadratures over standard-normal
        // (z1, z2), treating (eta, kappa) as the two coordinates of a diagonal (block-
        // independent) 2x2 covariance — omega and pi are separate blocks, so their joint
        // Cholesky is exactly diag(omega, pi).
        let data_nll = |eta: f64, kappa: f64| -> f64 {
            let latent = [eta, kappa];
            let predictions = simulate_subject_occasion_aware(
                plan,
                subject,
                schedule,
                &latent,
                Default::default(),
            )
            .unwrap();
            predictions
                .iter()
                .filter_map(|prediction| {
                    record_nll_derivatives(prediction, plan.endpoint_residual(prediction.endpoint))
                        .unwrap()
                        .map(|(nll, ..)| nll)
                })
                .sum()
        };
        let omega_chol = [[omega, 0.0], [0.0, pi]];
        // reference_marginal_loglik_2d returns the marginal *log-likelihood* log p(y)
        // (log(E[exp(-g)])), not an NLL — negate it to compare against laplace_nll's NLL
        // convention (matching evaluate_subject_detailed_inner's own laplace_nll sign).
        let reference_log_likelihood =
            mantra_reference::marginal_likelihood::reference_marginal_loglik_2d(
                data_nll, omega_chol, 8.0, 200,
            );
        (laplace, -reference_log_likelihood)
    }

    #[test]
    fn joint_laplace_agrees_closely_with_an_independent_nested_quadrature_oracle_on_rich_data() {
        let (omega, pi) = (0.2, 0.15);
        let plan = single_eta_single_kappa_iv_plan(omega, pi);
        let subject = single_occasion_iv_subject(11);
        let schedule = build_subject_schedule(&single_occasion_rule(), &subject).unwrap();
        assert_eq!(schedule.group_count(), 1);
        let (laplace, reference_nll) = laplace_vs_quadrature(&plan, &subject, &schedule, omega, pi);

        // RQ1 evidence: joint_laplace's accuracy against an independent oracle on rich data. The
        // PK prediction is nonlinear in (eta, kappa) (the ODE's exponential elimination), so
        // agreement is close but not machine-precision — that exactness is reserved for Phase 8's
        // purpose-built linear "integrator" oracle, where Laplace is exact by construction.
        let relative_error = (laplace.laplace_nll - reference_nll).abs() / reference_nll.abs();
        assert!(
            relative_error < 0.01,
            "laplace_nll={}, reference_nll={reference_nll}, relative_error={relative_error}",
            laplace.laplace_nll
        );
    }

    #[test]
    fn joint_laplace_accuracy_against_the_oracle_as_sampling_density_thins_rq1() {
        // RQ1 evidence (issue #52 Stage 2): sweep observations-per-occasion from sparse to rich
        // over the *same* 9h window, holding omega/pi/design span fixed, and record
        // joint_laplace's relative error against the independent quadrature oracle at each
        // density. This is the concrete form of the identifiability question the issue opened
        // with — does the Laplace approximation itself degrade as an occasion's own data thins,
        // even before touching estimability of kappa at all.
        let (omega, pi) = (0.2, 0.15);
        let plan = single_eta_single_kappa_iv_plan(omega, pi);
        let mut errors = Vec::new();
        for observations in [1usize, 2, 4, 11] {
            let subject = single_occasion_iv_subject(observations);
            let schedule = build_subject_schedule(&single_occasion_rule(), &subject).unwrap();
            let (laplace, reference_nll) =
                laplace_vs_quadrature(&plan, &subject, &schedule, omega, pi);
            let relative_error = (laplace.laplace_nll - reference_nll).abs() / reference_nll.abs();
            errors.push((observations, relative_error));
        }
        for &(observations, relative_error) in &errors {
            assert!(
                relative_error.is_finite() && relative_error < 0.5,
                "observations={observations}: relative_error={relative_error} (errors={errors:?})"
            );
        }
        // The richest design in the sweep must be at least as accurate as the sparsest — a
        // plausible wrong implementation (e.g. an under-converged or wrongly-damped Newton search
        // that happens to work by luck on tiny problems) could easily invert this ordering.
        let (_, sparsest_error) = errors[0];
        let (_, richest_error) = errors[errors.len() - 1];
        assert!(
            richest_error <= sparsest_error,
            "richest design should not be less accurate than the sparsest: {errors:?}"
        );
    }

    #[test]
    fn joint_laplace_recovers_known_kappa_across_four_occasions() {
        // RQ1/RQ2-adjacent evidence (issue #52 Stage 2): with K=4 occasions, no exact oracle
        // exists yet at this dimension (that is Phase 8/9 scope), so this checks the weaker but
        // still meaningful property a plausible wrong implementation could violate: simulating at
        // a *known* kappa per occasion and refitting via joint_laplace recovers each occasion's
        // own kappa reasonably closely on rich per-occasion data, and does not confuse one
        // occasion's kappa for another's (a wrong group-index/slot-map bug would show up here as
        // one kappa's recovered value systematically resembling a different group's true value).
        let (omega, pi) = (0.15, 0.2);
        let plan = single_eta_single_kappa_iv_plan(omega, pi);
        let true_eta: f64 = 0.05;
        let true_kappa = [0.3, -0.25, 0.15, -0.1];
        let mut events = Vec::new();
        let mut row = 0;
        for (occasion, &kappa) in true_kappa.iter().enumerate() {
            let base_time = occasion as f64 * 48.0;
            events.push(mantra_data::EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time: base_time,
                order: None,
                source_row: row,
                event: EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: BTreeMap::new(),
                },
            });
            row += 1;
            let cl = 4.0 * math::exp(true_eta + kappa);
            let (v, dose) = (20.0, 100.0);
            let k = cl / v;
            for i in 1..8 {
                let t = i as f64 * 0.5;
                events.push(mantra_data::EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: base_time + t,
                    order: None,
                    source_row: row,
                    event: EventKind::Observation {
                        value: dose / v * math::exp(-k * t),
                    },
                });
                row += 1;
            }
        }
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events,
        };
        let schedule = build_subject_schedule(&single_occasion_rule(), &subject).unwrap();
        assert_eq!(schedule.group_count(), 4);
        let laplace = evaluate_subject_occasion_aware_laplace(
            &plan,
            &subject,
            &schedule,
            1e-8,
            100,
            Default::default(),
        )
        .unwrap();
        assert!(laplace.converged, "{:?}", laplace);
        // A MAP mode is expected to shrink somewhat toward the occasion-level prior mean with
        // only 7 observations per occasion (precise bias characterization is RQ2's later
        // simulation-estimation sweep, not this sanity check) — the tolerance here is loose
        // enough to accommodate reasonable shrinkage while still catching a group-index/slot-map
        // bug, which would show up as a much larger error or as one occasion's kappa resembling a
        // *different* occasion's true value.
        assert!(
            (laplace.mode[0] - true_eta).abs() < 0.05,
            "eta: {:?}",
            laplace.mode
        );
        for (occasion, &kappa) in true_kappa.iter().enumerate() {
            let recovered = laplace.mode[1 + occasion];
            assert!(
                (recovered - kappa).abs() < 0.1,
                "occasion {occasion}: recovered {recovered} vs true {kappa}, full mode {:?}",
                laplace.mode
            );
            // Not confused with a neighboring occasion's true kappa.
            for (other_occasion, &other_kappa) in true_kappa.iter().enumerate() {
                if other_occasion != occasion {
                    assert!(
                        (recovered - kappa).abs() < (recovered - other_kappa).abs() + 1e-6,
                        "occasion {occasion}: recovered {recovered} is closer to occasion {other_occasion}'s true value {other_kappa} than its own {kappa}"
                    );
                }
            }
        }
    }

    /// The occasion-free sibling of `single_eta_single_kappa_generic_ode_plan` (no occasion
    /// block at all — `kappa_dimension() == 0`), used only to check that occasion-aware
    /// generic_ode execution degenerates exactly to the existing, unmodified value-only path when
    /// there is no occasion block to speak of.
    fn single_eta_generic_ode_plan_no_occasion(omega: f64) -> ExecutableModelPlan {
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "generic-ode-no-occasion",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega * omega]]}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                     "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                         {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V_i"}},
                         {"op": "state", "id": "Central"}
                     ]}}],
                     "dosing": {"mode": "direct", "dose_compartment": "Central"}}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}}, "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    #[test]
    fn generic_ode_k_zero_reproduces_the_plain_generic_ode_simulation_bit_for_bit() {
        let plan = single_eta_generic_ode_plan_no_occasion(0.2);
        let subject = single_occasion_iv_subject(6);
        let rule = OccasionRule {
            trigger: OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: None,
            },
            sharing: OccasionSharing::Independent,
            before_first_boundary: PreBoundaryPolicy::OwnOccasion,
            missing_value: None,
        };
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert_eq!(
            plan.kappa_dimension(),
            0,
            "this fixture has no occasion block"
        );
        let eta = [0.1];
        let occasion_aware = simulate_subject_occasion_aware(
            &plan,
            &subject,
            &schedule,
            &eta,
            mantra_model::GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let plain = crate::simulate_subject(
            &plan,
            &subject,
            &eta,
            mantra_model::GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(occasion_aware.len(), plain.len());
        for (a, b) in occasion_aware.iter().zip(&plain) {
            assert_eq!(a.time, b.time);
            assert_eq!(a.prediction, b.prediction, "must match bit-for-bit at K=1");
        }
    }

    #[test]
    fn generic_ode_two_occasions_match_an_independent_closed_form_and_the_analytical_kernel() {
        // Independent in two senses: the closed form is derived by hand (not read from any
        // engine code), and it is cross-checked a second time against the *analytical* kernel's
        // own occasion-aware predictions on the identical scientific model — a completely
        // different numerical pathway (diffsol BDF integration vs. closed-form propagate)
        // computing the same dynamics.
        let (omega, pi) = (0.2, 0.15);
        let ode_plan = single_eta_single_kappa_generic_ode_plan(omega, pi);
        let analytic_plan = single_eta_single_kappa_iv_plan(omega, pi);
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                mantra_data::EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 0.0,
                    order: None,
                    source_row: 0,
                    event: EventKind::Dose {
                        administration: DoseAdministration::Iv,
                        amount: Some(100.0),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: BTreeMap::new(),
                    },
                },
                mantra_data::EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 1.0,
                    order: None,
                    source_row: 1,
                    event: EventKind::Observation { value: 0.0 },
                },
                mantra_data::EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 48.0,
                    order: None,
                    source_row: 2,
                    event: EventKind::Dose {
                        administration: DoseAdministration::Iv,
                        amount: Some(100.0),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: BTreeMap::new(),
                    },
                },
                mantra_data::EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 49.0,
                    order: None,
                    source_row: 3,
                    event: EventKind::Observation { value: 0.0 },
                },
            ],
        };
        let rule = OccasionRule {
            trigger: OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: None,
            },
            sharing: OccasionSharing::Independent,
            before_first_boundary: PreBoundaryPolicy::Reject,
            missing_value: None,
        };
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        let latent = [0.05, 0.3, -0.2];

        let ode_predictions = simulate_subject_occasion_aware(
            &ode_plan,
            &subject,
            &schedule,
            &latent,
            mantra_model::GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let analytic_predictions = simulate_subject_occasion_aware(
            &analytic_plan,
            &subject,
            &schedule,
            &latent,
            mantra_model::GenericOdeSolverPolicy::default(),
        )
        .unwrap();

        let v = 20.0;
        let closed_form = |occasion_kappa: f64, t: f64| -> f64 {
            let cl = 4.0 * math::exp(0.05_f64 + occasion_kappa);
            let k = cl / v;
            // Central holds raw amount for the generic_ode model, concentration for the
            // analytical kernel — multiply the analytical closed form by V to compare amounts.
            100.0 * math::exp(-k * t)
        };
        let expected = [closed_form(0.3, 1.0), closed_form(-0.2, 1.0)];
        // BDF integration tolerance, not exact arithmetic like the analytical kernel's own
        // closed form — a relative comparison, matching this codebase's other BDF-vs-closed-form
        // oracle checks, rather than the 1e-6 *absolute* tolerance the one-compartment kernel's
        // tests use (which is appropriate there only because propagate is itself closed-form).
        for (index, prediction) in ode_predictions.iter().enumerate() {
            let relative_error = (prediction.prediction - expected[index]).abs() / expected[index];
            assert!(
                relative_error < 1e-3,
                "record {index}: {} vs closed form {} (relative error {relative_error})",
                prediction.prediction,
                expected[index]
            );
            let analytic_amount = analytic_predictions[index].prediction * v;
            let cross_check_error =
                (prediction.prediction - analytic_amount).abs() / analytic_amount;
            assert!(
                cross_check_error < 1e-3,
                "record {index}: generic_ode {} vs analytical (scaled by V) {analytic_amount} (relative error {cross_check_error})",
                prediction.prediction
            );
        }
    }

    #[test]
    fn an_unsampled_occasion_kappa_reaches_later_records_through_carry_over_for_both_kernels() {
        // Regression test: the interval ending at an occasion switch must be integrated under the
        // *outgoing* group's parameters. Dose 100 at t=0 (occasion 0, never sampled), dose 100 at
        // T=8 (occasion 1), samples after T. Independent closed form: amount at T is
        // 100·exp(-k0·T) + 100, then decays at k1. Reseeding before integrating to T would use k1
        // on [0, T] and make kappa_0 drop out of every prediction entirely.
        let (omega, pi) = (0.2, 0.3);
        let analytic_plan = single_eta_single_kappa_iv_plan(omega, pi);
        let ode_plan = single_eta_single_kappa_generic_ode_plan(omega, pi);
        let dose = |time: f64, source_row: usize| mantra_data::EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: BTreeMap::new(),
            },
        };
        let switch_time = 8.0;
        let sample_times = [9.0, 12.0, 16.0];
        let mut events = vec![dose(0.0, 0), dose(switch_time, 1)];
        for (index, &time) in sample_times.iter().enumerate() {
            events.push(observation(time, 2 + index, 1.0));
        }
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events,
        };
        let schedule = build_subject_schedule(&single_occasion_rule(), &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        let (eta, kappa_0, kappa_1) = (0.05, 0.4, -0.25);
        let latent = [eta, kappa_0, kappa_1];
        let v = 20.0;
        let k = |kappa: f64| 4.0 * math::exp(eta + kappa) / v;
        let expected_amount = |t: f64| {
            (100.0 * math::exp(-k(kappa_0) * switch_time) + 100.0)
                * math::exp(-k(kappa_1) * (t - switch_time))
        };
        let analytic = simulate_subject_occasion_aware(
            &analytic_plan,
            &subject,
            &schedule,
            &latent,
            Default::default(),
        )
        .unwrap();
        let ode = simulate_subject_occasion_aware(
            &ode_plan,
            &subject,
            &schedule,
            &latent,
            Default::default(),
        )
        .unwrap();
        for ((time, a), o) in sample_times.iter().zip(&analytic).zip(&ode) {
            let expected = expected_amount(*time);
            assert!(
                (a.prediction * v - expected).abs() < 1e-9 * expected,
                "t={time}: analytical amount {} vs closed form {expected}",
                a.prediction * v
            );
            assert!(
                (o.prediction - expected).abs() < 1e-3 * expected,
                "t={time}: generic_ode amount {} vs closed form {expected}",
                o.prediction
            );
        }
        // Second-order sensitivities must carry the same dependence: d(pred)/d(kappa_0) nonzero
        // and equal to the closed form's own derivative.
        let dk0 = |t: f64| {
            -k(kappa_0)
                * switch_time
                * 100.0
                * math::exp(-k(kappa_0) * switch_time)
                * math::exp(-k(kappa_1) * (t - switch_time))
        };
        for plan in [&analytic_plan, &ode_plan] {
            let scale = if std::ptr::eq(plan, &analytic_plan) {
                1.0 / v
            } else {
                1.0
            };
            let sensitivities = simulate_subject_occasion_aware_with_second_order_sensitivities(
                plan,
                &subject,
                &schedule,
                &latent,
                Default::default(),
            )
            .unwrap();
            for (time, sensitivity) in sample_times.iter().zip(&sensitivities) {
                let expected = dk0(*time) * scale;
                assert!(
                    (sensitivity.eta_gradient[1] - expected).abs() < 1e-3 * expected.abs(),
                    "t={time}: d/dkappa_0 {} vs closed form {expected}",
                    sensitivity.eta_gradient[1]
                );
            }
        }
    }

    fn generic_ode_two_occasion_iv_subject() -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                mantra_data::EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 0.0,
                    order: None,
                    source_row: 0,
                    event: EventKind::Dose {
                        administration: DoseAdministration::Iv,
                        amount: Some(100.0),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: BTreeMap::new(),
                    },
                },
                mantra_data::EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 1.0,
                    order: None,
                    source_row: 1,
                    event: EventKind::Observation { value: 0.0 },
                },
                mantra_data::EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 48.0,
                    order: None,
                    source_row: 2,
                    event: EventKind::Dose {
                        administration: DoseAdministration::Iv,
                        amount: Some(100.0),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: BTreeMap::new(),
                    },
                },
                mantra_data::EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId("s1".into()),
                    time: 49.0,
                    order: None,
                    source_row: 3,
                    event: EventKind::Observation { value: 0.0 },
                },
            ],
        }
    }

    fn generic_ode_two_occasion_rule() -> OccasionRule {
        OccasionRule {
            trigger: OccasionTrigger::Dose {
                every_nth: None,
                administration_change: false,
                tag_change: None,
            },
            sharing: OccasionSharing::Independent,
            before_first_boundary: PreBoundaryPolicy::Reject,
            missing_value: None,
        }
    }

    #[test]
    fn generic_ode_second_order_sensitivities_match_finite_differences_of_the_value_only_simulation(
    ) {
        let (omega, pi) = (0.2, 0.15);
        let plan = single_eta_single_kappa_generic_ode_plan(omega, pi);
        let subject = generic_ode_two_occasion_iv_subject();
        let schedule = build_subject_schedule(&generic_ode_two_occasion_rule(), &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        let latent = [0.05, 0.3, -0.2];
        let n = latent.len();

        let sensitivities = simulate_subject_occasion_aware_with_second_order_sensitivities(
            &plan,
            &subject,
            &schedule,
            &latent,
            Default::default(),
        )
        .unwrap();
        let value_at = |latent: &[f64]| -> Vec<f64> {
            simulate_subject_occasion_aware(&plan, &subject, &schedule, latent, Default::default())
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect()
        };
        // A perturbed re-simulation through the whole diffsol path, matching this file's other
        // generic_ode gradient cross-checks (`generic_ode_bolus_matches_closed_form_and_finite_
        // difference_sensitivities`'s own `h=1e-4`/`1e-3` relative convention) rather than the
        // one-compartment kernel's tighter closed-form tolerance, since diffsol's own BDF solver
        // tolerance — not exact arithmetic — is the limiting factor here.
        let h = 1e-4;
        for i in 0..n {
            let mut plus = latent;
            let mut minus = latent;
            plus[i] += h;
            minus[i] -= h;
            let values_plus = value_at(&plus);
            let values_minus = value_at(&minus);
            for (record_index, sensitivity) in sensitivities.iter().enumerate() {
                let fd = (values_plus[record_index] - values_minus[record_index]) / (2.0 * h);
                let exact = sensitivity.eta_gradient[i];
                let scale = exact.abs().max(1.0);
                assert!(
                    (exact - fd).abs() / scale < 1e-3,
                    "record {record_index}, coordinate {i}: {exact} vs fd {fd}"
                );
            }
        }
        // The Hessian is checked via a second finite difference of the gradient itself — looser
        // tolerance than the value-gradient check above, since compounding two finite differences
        // also compounds diffsol's own BDF solver tolerance twice over.
        let h2 = 1e-3;
        for i in 0..n {
            let mut plus = latent;
            let mut minus = latent;
            plus[i] += h2;
            minus[i] -= h2;
            let plus_sensitivities =
                simulate_subject_occasion_aware_with_second_order_sensitivities(
                    &plan,
                    &subject,
                    &schedule,
                    &plus,
                    Default::default(),
                )
                .unwrap();
            let minus_sensitivities =
                simulate_subject_occasion_aware_with_second_order_sensitivities(
                    &plan,
                    &subject,
                    &schedule,
                    &minus,
                    Default::default(),
                )
                .unwrap();
            for record_index in 0..sensitivities.len() {
                for j in 0..n {
                    let fd = (plus_sensitivities[record_index].eta_gradient[j]
                        - minus_sensitivities[record_index].eta_gradient[j])
                        / (2.0 * h2);
                    let exact = sensitivities[record_index].eta_hessian[i][j];
                    let scale = exact.abs().max(1.0);
                    assert!(
                        (exact - fd).abs() / scale < 1e-2,
                        "record {record_index}, ({i},{j}): {exact} vs fd {fd}"
                    );
                }
            }
        }
        // Occasion 1's prediction (index 0, t=1) is exactly independent of kappa_1 (global slot
        // 2): kappa_1's own group does not exist yet at t=1, so its dual never carries a nonzero
        // derivative before the switch that introduces it — here by direct construction of the
        // global-width `random` map (rebuilt only at the switch), rather than `embed()`'s zero-
        // fill as in the one-compartment kernel's analogous check, but the same exact-zero claim.
        assert_eq!(sensitivities[0].eta_gradient[2], 0.0);
        assert_eq!(sensitivities[0].eta_hessian[2][2], 0.0);
    }

    /// `single_occasion_iv_subject`, rescaled from concentration to raw compartment amount by a
    /// factor of `V=20.0` — the scale `single_eta_single_kappa_generic_ode_plan`'s endpoint
    /// predicts in (it reads the compartment's raw amount, unlike the analytical kernel's
    /// `central/V` endpoint). The `proportional_normal` likelihood both plans share is scale-
    /// invariant under a common positive rescaling of `(observation, prediction)` together, so
    /// this produces a statistically equivalent fit problem to `single_occasion_iv_subject` at the
    /// same design — needed because reusing `single_occasion_iv_subject` unmodified against the
    /// `generic_ode` plan (as first tried) silently produces a ~20x-scale residual and a wildly
    /// wrong joint mode, not a wiring bug in the occasion-aware sensitivities themselves.
    fn single_occasion_ode_subject(observations: usize) -> SubjectEvents {
        let concentration_subject = single_occasion_iv_subject(observations);
        SubjectEvents {
            subject: concentration_subject.subject,
            events: concentration_subject
                .events
                .into_iter()
                .map(|mut record| {
                    if let EventKind::Observation { value } = &mut record.event {
                        *value *= 20.0;
                    }
                    record
                })
                .collect(),
        }
    }

    #[test]
    fn generic_ode_joint_laplace_matches_the_analytical_kernel_and_the_quadrature_oracle() {
        // RQ1 evidence, generic_ode (issue #52 Stage 2, wiring `joint_laplace` for the second
        // Stage 2-supported kernel): joint_laplace's mode/NLL for the ODE-integrated kernel should
        // closely track the analytical kernel's own joint_laplace result on the *same* scientific
        // model (dA/dt = -(CL_i/V_i)*A is exactly the one-compartment IV kernel's own dynamics) —
        // a cross-check between two independent numerical pathways (diffsol BDF vs. closed-form
        // propagate), not against ground truth. It should then also, transitively, agree with the
        // independent nested-quadrature oracle the analytical kernel's own oracle test uses.
        let (omega, pi) = (0.2, 0.15);
        let ode_plan = single_eta_single_kappa_generic_ode_plan(omega, pi);
        let analytic_plan = single_eta_single_kappa_iv_plan(omega, pi);
        let ode_subject = single_occasion_ode_subject(11);
        let analytic_subject = single_occasion_iv_subject(11);
        let ode_schedule = build_subject_schedule(&single_occasion_rule(), &ode_subject).unwrap();
        let analytic_schedule =
            build_subject_schedule(&single_occasion_rule(), &analytic_subject).unwrap();
        assert_eq!(ode_schedule.group_count(), 1);
        assert_eq!(analytic_schedule.group_count(), 1);

        let ode_laplace = evaluate_subject_occasion_aware_laplace(
            &ode_plan,
            &ode_subject,
            &ode_schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(ode_laplace.converged, "{:?}", ode_laplace);
        let analytic_laplace = evaluate_subject_occasion_aware_laplace(
            &analytic_plan,
            &analytic_subject,
            &analytic_schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(analytic_laplace.converged, "{:?}", analytic_laplace);

        // The joint *mode* is the meaningful cross-kernel comparison: `proportional_normal`'s
        // residual ratio `(obs-pred)/(sigma_prop*pred)` is invariant under rescaling
        // `(obs, pred)` by the same positive constant `V`, so the mode that best fits amount-scale
        // data must match the mode that best fits the same design's concentration-scale data.
        // `laplace_nll` itself is deliberately *not* compared directly here: the likelihood's
        // `log(sigma_prop*pred)` normalizing term picks up an additive `log(V)` shift per
        // observation under that same rescaling (only the residual ratio is invariant, not the
        // normalizing constant), so an absolute-NLL comparison across the two unit conventions
        // would be comparing two different, only offset-related quantities.
        for (i, (a, b)) in ode_laplace
            .mode
            .iter()
            .zip(&analytic_laplace.mode)
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-2,
                "mode[{i}]: generic_ode {a} vs analytical {b}"
            );
        }

        let (laplace, reference_nll) =
            laplace_vs_quadrature(&ode_plan, &ode_subject, &ode_schedule, omega, pi);
        let oracle_relative_error =
            (laplace.laplace_nll - reference_nll).abs() / reference_nll.abs();
        assert!(
            oracle_relative_error < 0.02,
            "laplace_nll={}, reference_nll={reference_nll}, relative_error={oracle_relative_error}",
            laplace.laplace_nll
        );
    }

    /// Three points the Newton step visits in turn, `0 → 1 → 2 → 0`, with (‖F‖, NLL) values from an
    /// every-dose Ka subject at K = 181 whose Jacobian block search cycled until its budget ran out:
    /// each step lowers one of the two against the point it leaves, so "lowers either" accepts every
    /// step forever. The revisit guard refuses the return to `(443, 99)`, and the search stops on
    /// its exhausted line search within the first cycle. Off the
    /// three points every candidate is far worse in both.
    #[test]
    fn the_either_or_merit_refuses_to_revisit_a_cycle_that_lowers_one_criterion_at_a_time() {
        let evaluations = std::cell::Cell::new(0usize);
        let run = |merit| {
            evaluations.set(0);
            newton_mode_search(
                |x| {
                    evaluations.set(evaluations.get() + 1);
                    // (gradient, curvature, NLL): the step `g/h` sends 0 → 1 → 2 → 0.
                    let near = |target: f64| (x[0] - target).abs() < 1e-9;
                    let (gradient, hessian, nll) = if near(0.0) {
                        (-443.0, 443.0, 99.0)
                    } else if near(1.0) {
                        (-246.0, 246.0, 2710.0)
                    } else if near(2.0) {
                        (226.0, 113.0, 3832.0)
                    } else {
                        (1e6, 1.0, 1e6)
                    };
                    Ok(SubjectModeCarrier {
                        conditional_nll: nll,
                        gradient: vec![gradient],
                        hessian: vec![vec![hessian]],
                        predictions: Vec::new(),
                        endpoints: crate::objective_decomposition::EndpointTerms::unrecorded(),
                    })
                },
                vec![0.0],
                1e-6,
                100,
                &DenseDampedCholesky,
                merit,
                None,
                &euclidean_norm,
            )
            .unwrap()
        };
        let record = run(LineSearchMerit::GradientNormOrObjectiveValue);
        assert_eq!(record.termination, SearchTermination::LineSearchExhausted);
        assert_eq!(record.iterations, 3);
        assert!((record.point[0] - 2.0).abs() < 1e-9);
        assert!(evaluations.get() < 30, "{}", evaluations.get());
        // The premise: every step of the cycle lowers ‖F‖ or the NLL against the point it leaves,
        // so a merit comparing only with the current point would accept all three forever.
        let cycle = [
            (443.0, 99.0),
            (246.0, 2710.0),
            (226.0, 3832.0),
            (443.0, 99.0),
        ];
        for pair in cycle.windows(2) {
            assert!(pair[1].0 <= pair[0].0 || pair[1].1 <= pair[0].1);
        }
    }

    /// A stiff 1D quadratic whose NLL is recomputed with rounding noise: near the mode the value comes
    /// out up to `2e-14` high, while the exact decrease left to gain
    /// (`g²/2H ≈ 1e-16`) is below the representable resolution of `60`. That is the end of a screened
    /// full-width search on a K = 181 subject (issue #52 Stage 2). The plain objective merit rejects the
    /// exact Newton step, halves `alpha` down to its `1e-8` floor, force-accepts a negligible step, and
    /// does it again every iteration; the roundoff-slack merit accepts the step that zeroes the gradient.
    #[test]
    fn roundoff_slack_merit_accepts_a_converging_step_that_plain_objective_merit_backtracks_away() {
        let curvature = 1e4;
        let start = 1.5e-10;
        let run = |merit| {
            let evaluations = std::cell::Cell::new(0usize);
            let outcome = newton_mode_search(
                |x| {
                    evaluations.set(evaluations.get() + 1);
                    let noise = 2e-14 * (1.0 - x[0].abs() / start).max(0.0);
                    Ok(SubjectModeCarrier {
                        conditional_nll: 60.0 + 0.5 * curvature * x[0] * x[0] + noise,
                        gradient: vec![curvature * x[0]],
                        hessian: vec![vec![curvature]],
                        predictions: Vec::new(),
                        endpoints: crate::objective_decomposition::EndpointTerms::unrecorded(),
                    })
                },
                vec![start],
                1e-6,
                10,
                &DenseDampedCholesky,
                merit,
                None,
                &euclidean_norm,
            )
            .unwrap();
            (outcome, evaluations.get())
        };
        let (slack, slack_evaluations) = run(LineSearchMerit::ObjectiveValueWithRoundoffSlack);
        assert!(slack.converged, "{:?}", slack.termination);
        assert_eq!(slack.iterations, 2);
        assert_eq!(slack_evaluations, 2);
        let (plain, plain_evaluations) = run(LineSearchMerit::ObjectiveValue);
        assert!(!plain.converged);
        assert!(plain_evaluations > 50, "{plain_evaluations}");
    }

    // ----- issue #52 Stage 4: the joint `[fixed_log; residual_log; eta; kappa]` carrier -----

    fn stage4_iv_subject() -> SubjectEvents {
        crate::iov_test_support::subject_from(
            &[
                (0.0, Some(100.0)),
                (1.0, None),
                (4.0, None),
                (24.0, Some(100.0)),
                (25.0, None),
                (30.0, None),
            ],
            1.0,
        )
    }

    fn stage4_iv_plan(kernel: crate::iov_test_support::Kernel) -> ExecutableModelPlan {
        crate::iov_test_support::iv_iov_plan(
            kernel,
            0.3,
            &[vec![0.04, 0.005], vec![0.005, 0.03]],
            crate::iov_test_support::Residual::Combined(0.2, 0.1),
        )
    }

    fn stage4_latent(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| 0.07 * (i as f64 + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect()
    }

    /// The latent block of the joint carrier must be the latent-only carrier — same formula, same
    /// inputs — so any divergence is a bug in the joint assembly, not truncation error. Bit for bit
    /// on the analytical kernel: the record derivatives both read are one closed form at either
    /// width (`likelihood_derivatives`' `GaussianPartials`; while each carrier's routine had its own,
    /// the first kappa's Hessian row came out 1-2 ulp apart at the predictions `libm` gives, issue
    /// #296). To solver tolerance on `generic_ode`, whose adaptive steps see the wider augmented
    /// state.
    #[test]
    fn joint_carrier_latent_block_matches_the_latent_only_carrier() {
        let subject = stage4_iv_subject();
        let schedule =
            build_subject_schedule(&crate::iov_test_support::every_dose_rule(), &subject).unwrap();
        assert_eq!(schedule.group_count(), 2);
        for (kernel, exact) in [
            (crate::iov_test_support::Kernel::Analytical, true),
            (crate::iov_test_support::Kernel::GenericOde, false),
        ] {
            let plan = stage4_iv_plan(kernel);
            let p = plan.fixed_parameter_ids.len();
            let s = plan.residual_parameter_count();
            let n_latent = plan.eta_dimension() + plan.kappa_dimension() * schedule.group_count();
            assert_eq!((p, s, n_latent), (2, 2, 5));
            let latent = stage4_latent(n_latent);
            let solver = mantra_model::GenericOdeSolverPolicy::default();
            let (nll, gradient, hessian) = conditional_nll_occasion_aware_joint_gradient_hessian(
                &plan, &subject, &schedule, &latent, solver,
            )
            .unwrap();
            let expected = conditional_nll_occasion_aware_gradient_hessian(
                &plan, &subject, &schedule, &latent, solver,
            )
            .unwrap();
            assert_eq!(gradient.len(), p + s + n_latent);
            let close = |a: f64, b: f64| {
                if exact {
                    a.to_bits() == b.to_bits()
                } else {
                    (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
                }
            };
            assert!(
                close(nll, expected.conditional_nll),
                "{kernel:?}: {nll} vs {}",
                expected.conditional_nll
            );
            for k in 0..n_latent {
                assert!(
                    close(gradient[p + s + k], expected.gradient[k]),
                    "{kernel:?}: latent gradient[{k}] {} vs {}",
                    gradient[p + s + k],
                    expected.gradient[k]
                );
                for l in 0..n_latent {
                    // Each record's curvature is `d2 * (g_i * g_j) + d1 * h_ij`: symmetric by
                    // construction, where `(d2 * g_i) * g_j` rounds apart from its mirror.
                    assert_eq!(
                        expected.hessian[k][l].to_bits(),
                        expected.hessian[l][k].to_bits(),
                        "{kernel:?}: latent-only hessian[{k}][{l}] is not its mirror"
                    );
                    assert_eq!(
                        hessian[p + s + k][p + s + l].to_bits(),
                        hessian[p + s + l][p + s + k].to_bits(),
                        "{kernel:?}: joint hessian[{k}][{l}] is not its mirror"
                    );
                    assert!(
                        close(hessian[p + s + k][p + s + l], expected.hessian[k][l]),
                        "{kernel:?}: latent hessian[{k}][{l}] {} vs {}",
                        hessian[p + s + k][p + s + l],
                        expected.hessian[k][l]
                    );
                }
            }
            // Fixed effects and residual parameters are genuinely live: the joint carrier must
            // carry non-zero curvature there, or the population closure would see nothing.
            assert!(
                gradient[..p + s].iter().any(|g| g.abs() > 1e-6),
                "{kernel:?}: {gradient:?}"
            );
        }
    }

    /// Independent finite-difference oracle over the whole joint coordinate, rebuilding the plan
    /// at every perturbed fixed/residual point through the same chart mutators a fit uses.
    #[test]
    fn joint_carrier_matches_finite_difference_oracle() {
        let subject = stage4_iv_subject();
        let schedule =
            build_subject_schedule(&crate::iov_test_support::every_dose_rule(), &subject).unwrap();
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let cases: Vec<(ExecutableModelPlan, f64, f64)> = vec![
            (
                stage4_iv_plan(crate::iov_test_support::Kernel::Analytical),
                1e-4,
                3e-2,
            ),
            (
                crate::iov_test_support::linear_ramp_plan(0.3, 0.2, 0.5),
                1e-3,
                5e-2,
            ),
        ];
        for (plan, gradient_tolerance, hessian_tolerance) in cases {
            let p = plan.fixed_parameter_ids.len();
            let s = plan.residual_parameter_count();
            let n_latent = plan.eta_dimension() + plan.kappa_dimension() * schedule.group_count();
            let latent = stage4_latent(n_latent);
            let mut x0 = plan.fixed_log_coordinates();
            x0.extend(plan.residual_log_coordinates());
            x0.extend(latent.iter().copied());
            let (_, gradient, hessian) = conditional_nll_occasion_aware_joint_gradient_hessian(
                &plan, &subject, &schedule, &latent, solver,
            )
            .unwrap();
            let objective = |x: &[f64]| -> std::result::Result<f64, String> {
                let perturbed = plan
                    .with_fixed_log_coordinates(&x[..p])
                    .and_then(|m| m.with_residual_log_coordinates(&x[p..p + s]))
                    .map_err(|e| e.to_string())?;
                conditional_nll_occasion_aware_gradient_hessian(
                    &perturbed,
                    &subject,
                    &schedule,
                    &x[p + s..],
                    solver,
                )
                .map(|carrier| carrier.conditional_nll)
                .map_err(|e| e.to_string())
            };
            let (fd_gradient, fd_hessian) =
                mantra_reference::finite_difference_gradient_hessian(&x0, 1e-4, &objective)
                    .unwrap();
            for (i, (a, b)) in gradient.iter().zip(&fd_gradient).enumerate() {
                assert!(
                    (a - b).abs() < gradient_tolerance * a.abs().max(1.0),
                    "{:?}: gradient[{i}] {a} vs fd {b}",
                    plan.model.id
                );
            }
            for i in 0..x0.len() {
                for j in 0..x0.len() {
                    assert!(
                        (hessian[i][j] - fd_hessian[i][j]).abs()
                            < hessian_tolerance * hessian[i][j].abs().max(1.0),
                        "{:?}: hessian[{i}][{j}] {} vs fd {}",
                        plan.model.id,
                        hessian[i][j],
                        fd_hessian[i][j]
                    );
                }
            }
        }
    }

    /// Issue #81 Stage 2a phase 4: the period-aware joint carrier's gradient/Hessian over the full
    /// `[fixed_log; residual_log; eta; kappa_group_0; kappa_group_1; period_group_0..3]` coordinate
    /// matches an independent finite-difference oracle that rebuilds the plan at every perturbed
    /// fixed/residual point through the same chart mutators a fit uses — the joint-carrier analogue
    /// of `joint_carrier_matches_finite_difference_oracle`, extended one tier deeper. This is the
    /// check `occasion_population_closure.rs`'s own population-objective FD test (phase 4-iv)
    /// builds on.
    #[test]
    fn joint_carrier_and_period_matches_finite_difference_oracle() {
        let subject = period_iov_subject();
        let plan = period_iov_plan(4.0, crate::iov_test_support::Kernel::Analytical);
        let (occasion_schedule, period_schedule) = period_iov_schedules(&plan, &subject);
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let p = plan.fixed_parameter_ids.len();
        let s = plan.residual_parameter_count();
        let latent = period_iov_latent();
        let mut x0 = plan.fixed_log_coordinates();
        x0.extend(plan.residual_log_coordinates());
        x0.extend(latent.iter().copied());
        let (_, gradient, hessian) =
            conditional_nll_occasion_aware_joint_gradient_hessian_and_period(
                &plan,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &latent,
                solver,
            )
            .unwrap();
        let objective = |x: &[f64]| -> std::result::Result<f64, String> {
            let perturbed = plan
                .with_fixed_log_coordinates(&x[..p])
                .and_then(|m| m.with_residual_log_coordinates(&x[p..p + s]))
                .map_err(|e| e.to_string())?;
            conditional_nll_occasion_aware_gradient_hessian_and_period(
                &perturbed,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &x[p + s..],
                solver,
            )
            .map(|carrier| carrier.conditional_nll)
            .map_err(|e| e.to_string())
        };
        let (fd_gradient, fd_hessian) =
            mantra_reference::finite_difference_gradient_hessian(&x0, 1e-4, &objective).unwrap();
        for (i, (a, b)) in gradient.iter().zip(&fd_gradient).enumerate() {
            assert!(
                (a - b).abs() < 1e-4 * a.abs().max(1.0),
                "gradient[{i}] {a} vs fd {b}"
            );
        }
        for i in 0..x0.len() {
            for j in 0..x0.len() {
                assert!(
                    (hessian[i][j] - fd_hessian[i][j]).abs() < 3e-2 * hessian[i][j].abs().max(1.0),
                    "hessian[{i}][{j}] {} vs fd {}",
                    hessian[i][j],
                    fd_hessian[i][j]
                );
            }
        }
    }

    /// [`period_iov_plan`] with `SIGMA_PROP` bound to `effect` (issue #81 axis 3 phase 8): the
    /// binding's declared level is resolved from `effect`'s own declared random-effect level, so
    /// binding to `"KAPPA_CL"` gives an `Occasion`-level binding and `"KAPPA_PERIOD"` a
    /// `Period`-level one, on the same otherwise-unchanged fixture.
    fn period_iov_plan_with_residual_binding(
        cl_value: f64,
        kernel: crate::iov_test_support::Kernel,
        effect: &str,
    ) -> ExecutableModelPlan {
        let mut package: serde_json::Value =
            serde_json::to_value(&period_iov_plan(cl_value, kernel).model).unwrap();
        package["residual_effects"] = serde_json::json!([{
            "id": "ROG_SIGMA_PROP", "scale": "SIGMA_PROP", "effect": effect
        }]);
        let model: mantra_model::ScientificModel = serde_json::from_value(package).unwrap();
        model.compile().unwrap()
    }

    /// Issue #81 axis 3 phase 8: an `Occasion`-level residual-effect binding (`SIGMA_PROP` bound
    /// to `KAPPA_CL`) through the joint carrier — both the joint-vs-latent-only consistency check
    /// (`joint_carrier_latent_block_matches_the_latent_only_carrier`'s own claim, now also
    /// covering a binding) and an independent finite-difference oracle of the exact per-subject
    /// objective, the same two-tier verification phase 4a/4b used for the Subject-level case.
    #[test]
    fn joint_carrier_with_an_occasion_level_residual_effect_binding_matches_the_latent_only_carrier_and_finite_differences(
    ) {
        let subject = period_iov_subject();
        let plan = period_iov_plan_with_residual_binding(
            4.0,
            crate::iov_test_support::Kernel::Analytical,
            "KAPPA_CL",
        );
        assert_eq!(
            plan.residual_effect_bindings[0].level,
            ResidualEffectLevel::Occasion
        );
        let (occasion_schedule, period_schedule) = period_iov_schedules(&plan, &subject);
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let p = plan.fixed_parameter_ids.len();
        let s = plan.residual_parameter_count();
        let latent = period_iov_latent();

        let (nll, gradient, hessian) =
            conditional_nll_occasion_aware_joint_gradient_hessian_and_period(
                &plan,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &latent,
                solver,
            )
            .unwrap();
        let expected = conditional_nll_occasion_aware_gradient_hessian_and_period(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            solver,
        )
        .unwrap();
        assert!(
            (nll - expected.conditional_nll).abs() < 1e-9,
            "{nll} vs {}",
            expected.conditional_nll
        );
        for k in 0..latent.len() {
            assert!(
                (gradient[p + s + k] - expected.gradient[k]).abs() < 1e-9,
                "latent gradient[{k}]: {} vs {}",
                gradient[p + s + k],
                expected.gradient[k]
            );
            for l in 0..latent.len() {
                assert!(
                    (hessian[p + s + k][p + s + l] - expected.hessian[k][l]).abs() < 1e-9,
                    "latent hessian[{k}][{l}]: {} vs {}",
                    hessian[p + s + k][p + s + l],
                    expected.hessian[k][l]
                );
            }
        }
        // The bound coordinate (`KAPPA_CL` group 1's own slot, latent index 2 in `[eta; kappa_g0;
        // kappa_g1; period...]`) must carry a real, nonzero direct-effect gradient — the specific
        // claim this phase adds, not just "the latent block still matches."
        assert!(
            gradient[p + s + 2].abs() > 1e-6,
            "expected a nonzero direct-effect gradient on the bound KAPPA_CL coordinate: {}",
            gradient[p + s + 2]
        );

        let mut x0 = plan.fixed_log_coordinates();
        x0.extend(plan.residual_log_coordinates());
        x0.extend(latent.iter().copied());
        let objective = |x: &[f64]| -> std::result::Result<f64, String> {
            let perturbed = plan
                .with_fixed_log_coordinates(&x[..p])
                .and_then(|m| m.with_residual_log_coordinates(&x[p..p + s]))
                .map_err(|e| e.to_string())?;
            conditional_nll_occasion_aware_gradient_hessian_and_period(
                &perturbed,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &x[p + s..],
                solver,
            )
            .map(|carrier| carrier.conditional_nll)
            .map_err(|e| e.to_string())
        };
        let (fd_gradient, fd_hessian) =
            mantra_reference::finite_difference_gradient_hessian(&x0, 1e-4, &objective).unwrap();
        for (i, (a, b)) in gradient.iter().zip(&fd_gradient).enumerate() {
            assert!(
                (a - b).abs() < 1e-4 * a.abs().max(1.0),
                "gradient[{i}] {a} vs fd {b}"
            );
        }
        for i in 0..x0.len() {
            for j in 0..x0.len() {
                assert!(
                    (hessian[i][j] - fd_hessian[i][j]).abs() < 3e-2 * hessian[i][j].abs().max(1.0),
                    "hessian[{i}][{j}] {} vs fd {}",
                    hessian[i][j],
                    fd_hessian[i][j]
                );
            }
        }
    }

    /// Issue #81 axis 3 phase 8: the `Period`-level sibling of the test above (`SIGMA_PROP` bound
    /// to `KAPPA_PERIOD`) — genuinely distinct code path (`pg` instead of `og`, a different offset
    /// past the whole kappa block), so verified independently rather than assumed to follow from
    /// the occasion case.
    #[test]
    fn joint_carrier_with_a_period_level_residual_effect_binding_matches_the_latent_only_carrier_and_finite_differences(
    ) {
        let subject = period_iov_subject();
        let plan = period_iov_plan_with_residual_binding(
            4.0,
            crate::iov_test_support::Kernel::Analytical,
            "KAPPA_PERIOD",
        );
        assert_eq!(
            plan.residual_effect_bindings[0].level,
            ResidualEffectLevel::Period
        );
        let (occasion_schedule, period_schedule) = period_iov_schedules(&plan, &subject);
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let p = plan.fixed_parameter_ids.len();
        let s = plan.residual_parameter_count();
        let latent = period_iov_latent();

        let (nll, gradient, hessian) =
            conditional_nll_occasion_aware_joint_gradient_hessian_and_period(
                &plan,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &latent,
                solver,
            )
            .unwrap();
        let expected = conditional_nll_occasion_aware_gradient_hessian_and_period(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            solver,
        )
        .unwrap();
        assert!(
            (nll - expected.conditional_nll).abs() < 1e-9,
            "{nll} vs {}",
            expected.conditional_nll
        );
        for k in 0..latent.len() {
            assert!(
                (gradient[p + s + k] - expected.gradient[k]).abs() < 1e-9,
                "latent gradient[{k}]: {} vs {}",
                gradient[p + s + k],
                expected.gradient[k]
            );
        }

        let mut x0 = plan.fixed_log_coordinates();
        x0.extend(plan.residual_log_coordinates());
        x0.extend(latent.iter().copied());
        let objective = |x: &[f64]| -> std::result::Result<f64, String> {
            let perturbed = plan
                .with_fixed_log_coordinates(&x[..p])
                .and_then(|m| m.with_residual_log_coordinates(&x[p..p + s]))
                .map_err(|e| e.to_string())?;
            conditional_nll_occasion_aware_gradient_hessian_and_period(
                &perturbed,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &x[p + s..],
                solver,
            )
            .map(|carrier| carrier.conditional_nll)
            .map_err(|e| e.to_string())
        };
        let (fd_gradient, fd_hessian) =
            mantra_reference::finite_difference_gradient_hessian(&x0, 1e-4, &objective).unwrap();
        for (i, (a, b)) in gradient.iter().zip(&fd_gradient).enumerate() {
            assert!(
                (a - b).abs() < 1e-4 * a.abs().max(1.0),
                "gradient[{i}] {a} vs fd {b}"
            );
        }
        for i in 0..x0.len() {
            for j in 0..x0.len() {
                assert!(
                    (hessian[i][j] - fd_hessian[i][j]).abs() < 3e-2 * hessian[i][j].abs().max(1.0),
                    "hessian[{i}][{j}] {} vs fd {}",
                    hessian[i][j],
                    fd_hessian[i][j]
                );
            }
        }
    }

    /// Issue #191: a SHASH declared on the kappa (`T(0) = sinh(eps/delta) != 0`) must carry exact
    /// derivatives through the joint carrier — latent block, and the shape parameters as fixed
    /// coordinates — on both the analytical and the `generic_ode` occasion paths. Finite
    /// differences of the value-only NLL are the oracle; a wrong desugaring (transform dropped,
    /// applied to the wrong leaf, or with the shape held constant) misses the shape-parameter rows.
    #[test]
    fn joint_carrier_with_a_shash_on_the_kappa_matches_finite_difference_oracle() {
        let subject = stage4_iv_subject();
        let schedule =
            build_subject_schedule(&crate::iov_test_support::every_dose_rule(), &subject).unwrap();
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        for kernel in [
            crate::iov_test_support::Kernel::Analytical,
            crate::iov_test_support::Kernel::GenericOde,
        ] {
            let plan = crate::iov_test_support::with_shash_on(
                &stage4_iv_plan(kernel),
                "KAPPA_CL",
                0.35,
                1.4,
            );
            let p = plan.fixed_parameter_ids.len();
            let s = plan.residual_parameter_count();
            let n_latent = plan.eta_dimension() + plan.kappa_dimension() * schedule.group_count();
            let latent = stage4_latent(n_latent);
            let mut x0 = plan.fixed_log_coordinates();
            x0.extend(plan.residual_log_coordinates());
            x0.extend(latent.iter().copied());
            let (_, gradient, hessian) = conditional_nll_occasion_aware_joint_gradient_hessian(
                &plan, &subject, &schedule, &latent, solver,
            )
            .unwrap();
            let perturbed_plan = |x: &[f64]| -> std::result::Result<_, String> {
                plan.with_fixed_log_coordinates(&x[..p])
                    .and_then(|m| m.with_residual_log_coordinates(&x[p..p + s]))
                    .map_err(|e| e.to_string())
            };
            let objective = |x: &[f64]| -> std::result::Result<f64, String> {
                conditional_nll_occasion_aware_gradient_hessian(
                    &perturbed_plan(x)?,
                    &subject,
                    &schedule,
                    &x[p + s..],
                    solver,
                )
                .map(|carrier| carrier.conditional_nll)
                .map_err(|e| e.to_string())
            };
            let step = 1e-5;
            for i in 0..x0.len() {
                let mut plus = x0.clone();
                let mut minus = x0.clone();
                plus[i] += step;
                minus[i] -= step;
                let fd = (objective(&plus).unwrap() - objective(&minus).unwrap()) / (2.0 * step);
                assert!(
                    (gradient[i] - fd).abs() < 1e-4 * gradient[i].abs().max(1.0),
                    "{kernel:?}: gradient[{i}] {} vs fd {fd}",
                    gradient[i]
                );
            }
            // Hessian: central differences of the analytic joint gradient. Differencing the
            // value-only NLL twice would amplify the `generic_ode` solver's tolerance noise by
            // 1/h^2 and could not certify a second derivative.
            let gradient_at = |x: &[f64]| -> Vec<f64> {
                conditional_nll_occasion_aware_joint_gradient_hessian(
                    &perturbed_plan(x).unwrap(),
                    &subject,
                    &schedule,
                    &x[p + s..],
                    solver,
                )
                .unwrap()
                .1
            };
            let step = 1e-4;
            for j in 0..x0.len() {
                let mut plus = x0.clone();
                let mut minus = x0.clone();
                plus[j] += step;
                minus[j] -= step;
                let (g_plus, g_minus) = (gradient_at(&plus), gradient_at(&minus));
                for i in 0..x0.len() {
                    let fd = (g_plus[i] - g_minus[i]) / (2.0 * step);
                    assert!(
                        (hessian[i][j] - fd).abs() < 1e-3 * hessian[i][j].abs().max(1.0),
                        "{kernel:?}: hessian[{i}][{j}] {} vs fd-of-gradient {fd}",
                        hessian[i][j]
                    );
                }
            }
            // The shape parameters are live coordinates: the transform is not inert.
            let shape_rows: Vec<usize> = plan
                .fixed_parameter_ids
                .iter()
                .enumerate()
                .filter(|(_, id)| id.0.starts_with("KAPPA_CL_"))
                .map(|(index, _)| index)
                .collect();
            assert_eq!(shape_rows.len(), 2, "{kernel:?}");
            for row in shape_rows {
                assert!(gradient[row].abs() > 1e-6, "{kernel:?}: row {row} inert");
            }
        }
    }

    /// The detailed evaluation reads the log-determinant and the posterior variance from one
    /// factorization, of the Hessian in the basis where the prior is the identity (issue #280).
    /// Both must be those of the latent-basis Hessian at the reported mode, and the retained
    /// gradient and Hessian that carrier's, mapped with the prior's factor.
    #[test]
    fn detailed_evaluation_reads_logdet_and_posterior_variance_from_one_factorization() {
        let subject = stage4_iv_subject();
        let schedule =
            build_subject_schedule(&crate::iov_test_support::every_dose_rule(), &subject).unwrap();
        let plan = stage4_iv_plan(crate::iov_test_support::Kernel::Analytical);
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let detailed = evaluate_subject_occasion_aware_laplace_detailed(
            &plan, &subject, &schedule, 1e-8, 100, solver, None,
        )
        .unwrap();
        assert!(detailed.result.converged);
        assert_eq!(detailed.termination, SearchTermination::Converged);
        let n = detailed.result.mode.len();
        let whitened_logdet = DenseDampedCholesky
            .curvature_terms(&detailed.whitened_hessian, &[])
            .unwrap()
            .expect("positive definite at a converged mode")
            .log_determinant;
        let logdet = whitened_logdet - detailed.whitening.prior_log_determinant();
        assert_eq!(
            detailed.result.laplace_nll.to_bits(),
            laplace_nll_from(detailed.result.conditional_nll, logdet, n).to_bits()
        );
        // The reported log-determinant is the one inside `laplace_nll`, and equals an independent
        // textbook Cholesky of the latent-basis Hessian at the mode (issue #243).
        assert_eq!(
            detailed.result.hessian_log_determinant.to_bits(),
            logdet.to_bits()
        );
        let at_mode = conditional_nll_occasion_aware_gradient_hessian(
            &plan,
            &subject,
            &schedule,
            &detailed.result.mode,
            solver,
        )
        .unwrap();
        let mut lower = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let dot: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
                lower[i][j] = if i == j {
                    (at_mode.hessian[i][i] - dot).sqrt()
                } else {
                    (at_mode.hessian[i][j] - dot) / lower[j][j]
                };
            }
        }
        let by_hand: f64 = 2.0 * (0..n).map(|i| math::ln(lower[i][i])).sum::<f64>();
        assert!((detailed.result.hessian_log_determinant - by_hand).abs() < 1e-10);
        let variance =
            crate::posterior_variance::dense_posterior_variance_diagonal(&at_mode.hessian).unwrap();
        for (got, want) in detailed.result.posterior_variance.iter().zip(&variance) {
            assert!(
                (got - want).abs() < 1e-12 * want.abs().max(1.0),
                "{got} vs {want}"
            );
        }
        // The retained gradient is the search's final gradient, at the mode.
        let whitened_gradient = detailed.whitening.covector(&at_mode.gradient);
        for (got, want) in detailed.whitened_gradient.iter().zip(&whitened_gradient) {
            assert!((got - want).abs() < 1e-10, "{got} vs {want}");
        }
        let whitened_hessian = detailed.whitening.curvature(&at_mode.hessian);
        for (got_row, want_row) in detailed.whitened_hessian.iter().zip(&whitened_hessian) {
            for (got, want) in got_row.iter().zip(want_row) {
                assert!(
                    (got - want).abs() < 1e-9 * want.abs().max(1.0),
                    "{got} vs {want}"
                );
            }
        }
        assert!(detailed.whitened_gradient.iter().all(|g| g.abs() <= 1e-8));
        assert_eq!(
            detailed.whitening.latent(&detailed.whitened_mode),
            detailed.result.mode
        );
        // The plain entry point is the detailed one's `result`, bit for bit.
        let plain =
            evaluate_subject_occasion_aware_laplace(&plan, &subject, &schedule, 1e-8, 100, solver)
                .unwrap();
        assert_eq!(
            plain.laplace_nll.to_bits(),
            detailed.result.laplace_nll.to_bits()
        );
        assert_eq!(plain.mode, detailed.result.mode);
        assert_eq!(plain.posterior_variance, detailed.result.posterior_variance);
    }

    /// Analytical IV bolus with an amount baseline `A0 * exp(ETA_CL + KAPPA_A)` (issue #105): the
    /// baseline depends on the subject-level eta and on the active occasion's own kappa, while
    /// clearance depends on `ETA_CL + KAPPA_CL`.
    fn baseline_iov_plan() -> ExecutableModelPlan {
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "iv-baseline-iov",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "A0", "value": 60.0, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL", "KAPPA_A"],
                     "covariance": [[0.04, 0.0], [0.0, 0.05]],
                     "level": {"occasion": {
                         "trigger": {"kind": "dose"},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
                    {"id": "A0_i", "unit": {"symbol": "mg"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "A0"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_A"}]}}]}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i",
                     "initial_state": {"central": {"source": "individual", "id": "A0_i"}}}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// Doses at 0, 24, 48 open occasions 0, 1, 2; resets at 30 (occasion 1) and 50 (occasion 2).
    fn baseline_iov_subject() -> SubjectEvents {
        let event = |row: usize, time: f64, event: EventKind| mantra_data::EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row: row,
            event,
        };
        let dose = |row, time| {
            event(
                row,
                time,
                EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: BTreeMap::new(),
                },
            )
        };
        let observe = |row, time| event(row, time, EventKind::Observation { value: 0.0 });
        let reset = |row, time| {
            event(
                row,
                time,
                EventKind::Reset {
                    compartments: Vec::new(),
                    assignment: None,
                    steady_state: None,
                },
            )
        };
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                dose(0, 0.0),
                observe(1, 1.0),
                dose(2, 24.0),
                observe(3, 25.0),
                reset(4, 30.0),
                observe(5, 31.0),
                observe(6, 40.0),
                dose(7, 48.0),
                reset(8, 50.0),
                observe(9, 51.0),
                observe(10, 60.0),
            ],
        }
    }

    fn baseline_iov_latent() -> Vec<f64> {
        vec![0.15, 0.30, -0.25, -0.20, 0.40, 0.10, -0.35]
    }

    /// Issue #81 Stage 2a phase 3b: a period-level block (`KAPPA_PERIOD`) nested inside the
    /// occasion-level block (`KAPPA_CL`), both reaching `CL_i`, so kernel execution's period
    /// threading has a genuine, observable cross-derivative to get wrong. `cl_value` lets a caller
    /// perturb the fixed effect's own log-chart coordinate for a finite-difference check; `kernel`
    /// picks the analytical kernel or an equivalent `generic_ode` (issue #81 Stage 2a phase 3b-iv).
    fn period_iov_plan(
        cl_value: f64,
        kernel: crate::iov_test_support::Kernel,
    ) -> ExecutableModelPlan {
        let (component, prediction) = match kernel {
            crate::iov_test_support::Kernel::Analytical => (
                serde_json::json!({"kind": "one_compartment_linear", "id": "PK",
                    "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}),
                serde_json::json!("central_concentration"),
            ),
            crate::iov_test_support::Kernel::GenericOde => (
                serde_json::json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                    "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                        {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V_i"}},
                        {"op": "state", "id": "Central"}
                    ]}}],
                    "dosing": {"mode": "direct", "dose_compartment": "Central"}}),
                serde_json::json!({"compartment": {"id": "Central"}}),
            ),
        };
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "period-iov",
                "parameters": [
                    {"id": "CL", "value": cl_value, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                     "level": {"occasion": {
                         "trigger": {"kind": "dose", "every_nth": 2},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}},
                    {"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[0.05]],
                     "level": {"period": {
                         "trigger": {"kind": "dose"},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "random_effect", "id": "ETA_CL"},
                                {"op": "random_effect", "id": "KAPPA_CL"}]},
                            {"op": "random_effect", "id": "KAPPA_PERIOD"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [component],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": prediction,
                     "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// 4 doses at 0, 12, 24, 36; `every_nth: 2` occasion boundaries on doses 1 and 3 (rows 0, 6),
    /// so each occasion instance spans exactly 2 doses; the period block's plain "every dose"
    /// trigger then opens a *second*, mid-occasion period group inside each instance (rows 2 and
    /// 8) — a period switch with no occasion switch, the case a naive implementation would get
    /// wrong. A reset at row 4 sits inside occasion 0's *second* period group (rows 2-5), so it
    /// exercises the period-aware Reset baseline without also crossing a period boundary itself.
    fn period_iov_subject() -> SubjectEvents {
        let event = |row: usize, time: f64, event: EventKind| mantra_data::EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row: row,
            event,
        };
        let dose = |row, time| {
            event(
                row,
                time,
                EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: BTreeMap::new(),
                },
            )
        };
        let observe = |row, time| event(row, time, EventKind::Observation { value: 0.0 });
        let reset = |row, time| {
            event(
                row,
                time,
                EventKind::Reset {
                    compartments: Vec::new(),
                    assignment: None,
                    steady_state: None,
                },
            )
        };
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                dose(0, 0.0),
                observe(1, 1.0),
                dose(2, 12.0),
                observe(3, 13.0),
                reset(4, 18.0),
                // After the reset and before the next dose the prediction is exactly zero, and a
                // proportional error then has no density (issue #312): the sample is recorded
                // missing, so the reset is still crossed and nothing is scored there.
                event(5, 19.0, EventKind::MissingObservation),
                dose(6, 24.0),
                observe(7, 25.0),
                dose(8, 36.0),
                observe(9, 37.0),
            ],
        }
    }

    /// `[eta; kappa_group_0; kappa_group_1; period_group_0..3]`, width `1 + 2 + 4 = 7`.
    fn period_iov_latent() -> Vec<f64> {
        vec![0.10, 0.15, -0.10, 0.05, -0.08, 0.12, -0.06]
    }

    fn period_iov_schedules(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
    ) -> (
        SubjectOccasionSchedule,
        crate::occasions::SubjectPeriodSchedule,
    ) {
        let occasion_schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            subject,
        )
        .unwrap();
        assert_eq!(occasion_schedule.group_count(), 2);
        let period_schedule = build_subject_period_schedule(
            &occasion_schedule,
            &plan.period_block.as_ref().unwrap().rule,
            subject,
        )
        .unwrap();
        assert_eq!(period_schedule.group_count(), 4);
        (occasion_schedule, period_schedule)
    }

    /// Issue #81 Stage 2a phase 3b: the occasion-aware second-order pass's exact latent gradient
    /// — for every prediction, including ones after both an occasion switch and a mid-occasion
    /// period switch, and one after the reset — matches a finite difference of the value-only
    /// pass across every coordinate (eta, both occasion kappas, all four period kappas). This is
    /// the end-to-end carry-over/boundary-switching check the mantra-model-level FD tests
    /// (kappa/period cross-Hessian) cannot exercise on their own, since they never run the
    /// event-propagation loop.
    #[test]
    fn occasion_aware_second_order_pass_with_period_matches_finite_differences_of_the_value_only_pass(
    ) {
        // `step`/`tol` are looser for `generic_ode`: diffsol's own BDF solver tolerance, not exact
        // arithmetic, is the limiting factor there (matches this file's other generic_ode/
        // analytical FD-tolerance pairing convention).
        for (kernel, step, tol) in [
            (
                crate::iov_test_support::Kernel::Analytical,
                1e-6_f64,
                1e-4_f64,
            ),
            (
                crate::iov_test_support::Kernel::GenericOde,
                1e-4_f64,
                1e-3_f64,
            ),
        ] {
            let plan = period_iov_plan(4.0, kernel);
            let subject = period_iov_subject();
            let (occasion_schedule, period_schedule) = period_iov_schedules(&plan, &subject);
            let latent = period_iov_latent();
            let solver = mantra_model::GenericOdeSolverPolicy::default();
            // `generic_ode`'s value-only and second-order passes each run their own independent
            // diffsol BDF solve (`solver.value_only` vs `solver.second_order`), so even a
            // conceptually identical quantity picks up a tiny, nonzero solver-tolerance difference
            // between the two paths — the analytical kernel's closed form has no such gap.
            let close = |a: f64, b: f64| {
                if matches!(kernel, crate::iov_test_support::Kernel::Analytical) {
                    a == b
                } else {
                    (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
                }
            };

            let predict = |latent: &[f64]| -> Vec<f64> {
                simulate_subject_occasion_aware_with_period(
                    &plan,
                    &subject,
                    &occasion_schedule,
                    Some(&period_schedule),
                    latent,
                    solver,
                )
                .unwrap()
                .into_iter()
                .map(|prediction| prediction.prediction)
                .collect()
            };
            let baseline_predictions = predict(&latent);
            assert_eq!(baseline_predictions.len(), 5, "{kernel:?}"); // 5 observation records.

            let sensitivities =
                simulate_subject_occasion_aware_with_second_order_sensitivities_and_period(
                    &plan,
                    &subject,
                    &occasion_schedule,
                    Some(&period_schedule),
                    &latent,
                    solver,
                )
                .unwrap();
            assert_eq!(sensitivities.len(), 5, "{kernel:?}");
            for (row, sensitivity) in sensitivities.iter().enumerate() {
                assert_eq!(sensitivity.eta_gradient.len(), latent.len(), "{kernel:?}");
                assert!(
                    close(baseline_predictions[row], sensitivity.prediction.prediction),
                    "{kernel:?}: {} vs {}",
                    baseline_predictions[row],
                    sensitivity.prediction.prediction
                );
            }

            for coordinate in 0..latent.len() {
                let mut plus = latent.clone();
                let mut minus = latent.clone();
                plus[coordinate] += step;
                minus[coordinate] -= step;
                let predictions_plus = predict(&plus);
                let predictions_minus = predict(&minus);
                for row in 0..sensitivities.len() {
                    let fd = (predictions_plus[row] - predictions_minus[row]) / (2.0 * step);
                    let analytic = sensitivities[row].eta_gradient[coordinate];
                    assert!(
                        (analytic - fd).abs() < tol * fd.abs().max(1.0),
                        "{kernel:?}: row {row}, coordinate {coordinate}: analytic {analytic} vs fd {fd}"
                    );
                }
            }
        }
    }

    /// [`period_iov_plan`], with a further, single unparented group-level random-effect block on a
    /// declared `SITE` covariate (issue #81 axis 1 item C: group + occasion/period combination) —
    /// `CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_PERIOD + KAPPA_GROUP)`. No `SITE` covariate
    /// declaration or event is needed here: this fixture only ever drives the per-subject
    /// evaluators directly with a caller-supplied `group: &[f64]`, never
    /// `group_membership::resolve_group_membership` (which is the only thing that reads a
    /// population's own covariate declarations).
    fn group_period_iov_plan(
        cl_value: f64,
        kernel: crate::iov_test_support::Kernel,
    ) -> ExecutableModelPlan {
        let (component, prediction) = match kernel {
            crate::iov_test_support::Kernel::Analytical => (
                serde_json::json!({"kind": "one_compartment_linear", "id": "PK",
                    "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}),
                serde_json::json!("central_concentration"),
            ),
            crate::iov_test_support::Kernel::GenericOde => (
                serde_json::json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                    "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                        {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V_i"}},
                        {"op": "state", "id": "Central"}
                    ]}}],
                    "dosing": {"mode": "direct", "dose_compartment": "Central"}}),
                serde_json::json!({"compartment": {"id": "Central"}}),
            ),
        };
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "group-period-iov",
                "parameters": [
                    {"id": "CL", "value": cl_value, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                     "level": {"occasion": {
                         "trigger": {"kind": "dose", "every_nth": 2},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}},
                    {"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[0.05]],
                     "level": {"period": {
                         "trigger": {"kind": "dose"},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}},
                    {"id": "IOG", "effects": ["KAPPA_GROUP"], "covariance": [[0.06]],
                     "level": {"group": {"covariate": "SITE"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "add", "args": [
                                    {"op": "random_effect", "id": "ETA_CL"},
                                    {"op": "random_effect", "id": "KAPPA_CL"}]},
                                {"op": "random_effect", "id": "KAPPA_PERIOD"}]},
                            {"op": "random_effect", "id": "KAPPA_GROUP"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [component],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": prediction,
                     "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// One `KAPPA_GROUP` scalar (issue #81 axis 1 item C's own group tier is one-dimensional here).
    fn group_period_iov_group() -> Vec<f64> {
        vec![0.07]
    }

    /// Issue #81 axis 1 item C: the occasion-aware second-order pass's exact latent-*and-group*
    /// gradient/Hessian matches a finite difference of the value-only pass across every
    /// coordinate (eta, both occasion kappas, all four period kappas, and the trailing group
    /// scalar), for a subject that switches occasion and period exactly as
    /// `period_iov_subject`'s own fixture does — the group+occasion/period end-to-end analogue of
    /// `occasion_aware_second_order_pass_with_period_matches_finite_differences_of_the_value_only_pass`.
    #[test]
    fn occasion_aware_second_order_pass_with_fixed_and_group_matches_finite_differences_of_the_value_only_pass(
    ) {
        for (kernel, step, tol) in [
            (
                crate::iov_test_support::Kernel::Analytical,
                1e-6_f64,
                1e-4_f64,
            ),
            (
                crate::iov_test_support::Kernel::GenericOde,
                1e-4_f64,
                1e-3_f64,
            ),
        ] {
            let plan = group_period_iov_plan(4.0, kernel);
            let subject = period_iov_subject();
            let (occasion_schedule, period_schedule) = period_iov_schedules(&plan, &subject);
            let latent = period_iov_latent();
            let group = group_period_iov_group();
            let solver = mantra_model::GenericOdeSolverPolicy::default();
            let close = |a: f64, b: f64| {
                if matches!(kernel, crate::iov_test_support::Kernel::Analytical) {
                    a == b
                } else {
                    (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
                }
            };

            let predict = |latent: &[f64], group: &[f64]| -> Vec<f64> {
                simulate_subject_occasion_aware_with_period_and_group(
                    &plan,
                    &subject,
                    &occasion_schedule,
                    Some(&period_schedule),
                    latent,
                    group,
                    solver,
                )
                .unwrap()
                .into_iter()
                .map(|prediction| prediction.prediction)
                .collect()
            };
            let baseline_predictions = predict(&latent, &group);
            assert_eq!(baseline_predictions.len(), 5, "{kernel:?}"); // 5 observation records.

            let pass = occasion_aware_second_order_pass_with_fixed_and_group(
                &plan,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &latent,
                &group,
                solver,
                DerivativeScope::Full,
                0,
            )
            .unwrap();
            assert_eq!(pass.records.len(), 5, "{kernel:?}");
            let n = latent.len() + group.len();
            for (row, record) in pass.records.iter().enumerate() {
                assert_eq!(record.dual.gradient.len(), n, "{kernel:?}");
                assert!(
                    close(baseline_predictions[row], record.dual.value),
                    "{kernel:?}: {} vs {}",
                    baseline_predictions[row],
                    record.dual.value
                );
            }

            for coordinate in 0..n {
                let perturb = |base_latent: &[f64], base_group: &[f64], delta: f64| -> Vec<f64> {
                    if coordinate < base_latent.len() {
                        let mut perturbed = base_latent.to_vec();
                        perturbed[coordinate] += delta;
                        predict(&perturbed, base_group)
                    } else {
                        let mut perturbed = base_group.to_vec();
                        perturbed[coordinate - base_latent.len()] += delta;
                        predict(base_latent, &perturbed)
                    }
                };
                let predictions_plus = perturb(&latent, &group, step);
                let predictions_minus = perturb(&latent, &group, -step);
                for row in 0..pass.records.len() {
                    let fd = (predictions_plus[row] - predictions_minus[row]) / (2.0 * step);
                    let analytic = pass.records[row].dual.gradient[coordinate];
                    assert!(
                        (analytic - fd).abs() < tol * fd.abs().max(1.0),
                        "{kernel:?}: row {row}, coordinate {coordinate}: analytic {analytic} vs fd {fd}"
                    );
                }
            }

            // The Hessian's own group-row/-column: finite difference of the gradient itself at a
            // representative record (the last one, past both an occasion and a period switch and
            // the reset), a check the gradient-only sweep above cannot exercise.
            let gradient_at = |base_latent: &[f64], base_group: &[f64]| -> Vec<f64> {
                occasion_aware_second_order_pass_with_fixed_and_group(
                    &plan,
                    &subject,
                    &occasion_schedule,
                    Some(&period_schedule),
                    base_latent,
                    base_group,
                    solver,
                    DerivativeScope::Full,
                    0,
                )
                .unwrap()
                .records
                .last()
                .unwrap()
                .dual
                .gradient
                .clone()
            };
            let last = pass.records.last().unwrap();
            for coordinate in 0..n {
                let (plus, minus) = if coordinate < latent.len() {
                    let mut plus = latent.clone();
                    let mut minus = latent.clone();
                    plus[coordinate] += step;
                    minus[coordinate] -= step;
                    (gradient_at(&plus, &group), gradient_at(&minus, &group))
                } else {
                    let mut plus = group.clone();
                    let mut minus = group.clone();
                    plus[coordinate - latent.len()] += step;
                    minus[coordinate - latent.len()] -= step;
                    (gradient_at(&latent, &plus), gradient_at(&latent, &minus))
                };
                for other in 0..n {
                    let fd = (plus[other] - minus[other]) / (2.0 * step);
                    let analytic = last.dual.hessian[coordinate][other];
                    assert!(
                        (analytic - fd).abs() < tol * fd.abs().max(1.0),
                        "{kernel:?}: hessian[{coordinate}][{other}]: analytic {analytic} vs fd {fd}"
                    );
                }
            }
        }
    }

    /// Issue #81 axis 1 item C phase C-ix: the group-aware joint pass's `latent_gradient`/
    /// `group_gradient` blocks match the plain (fixed-effect-free) group-aware second-order
    /// pass's gradient bit for bit — the group-hub analogue of
    /// `simulate_subject_occasion_aware_with_joint_sensitivities_and_period_matches_the_plain_pass_and_finite_differences`'s
    /// own latent-block invariant — and `fixed_log_gradient` matches a finite difference over a
    /// fixed effect's own log-chart coordinate.
    #[test]
    fn simulate_subject_occasion_aware_with_joint_sensitivities_and_group_matches_the_plain_pass_and_finite_differences(
    ) {
        for (kernel, step, tol) in [
            (
                crate::iov_test_support::Kernel::Analytical,
                1e-6_f64,
                1e-4_f64,
            ),
            (
                crate::iov_test_support::Kernel::GenericOde,
                1e-4_f64,
                1e-3_f64,
            ),
        ] {
            let close = |a: f64, b: f64| {
                if matches!(kernel, crate::iov_test_support::Kernel::Analytical) {
                    a == b
                } else {
                    (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
                }
            };
            let cl = 4.0;
            let plan = group_period_iov_plan(cl, kernel);
            let subject = period_iov_subject();
            let (occasion_schedule, period_schedule) = period_iov_schedules(&plan, &subject);
            let latent = period_iov_latent();
            let group = group_period_iov_group();
            let solver = mantra_model::GenericOdeSolverPolicy::default();

            let plain = occasion_aware_second_order_pass_with_fixed_and_group(
                &plan,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &latent,
                &group,
                solver,
                DerivativeScope::Full,
                0,
            )
            .unwrap();
            let joint = simulate_subject_occasion_aware_with_joint_sensitivities_and_group(
                &plan,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &latent,
                &group,
                solver,
            )
            .unwrap();
            assert_eq!(plain.records.len(), joint.len(), "{kernel:?}");
            let p = plan.fixed_parameter_ids.len();
            let n = latent.len();
            for (plain_record, joint_record) in plain.records.iter().zip(&joint) {
                assert_eq!(joint_record.latent_gradient.len(), n, "{kernel:?}");
                assert_eq!(joint_record.group_gradient.len(), group.len(), "{kernel:?}");
                assert_eq!(joint_record.fixed_log_gradient.len(), p, "{kernel:?}");
                for (a, b) in plain_record
                    .dual
                    .gradient
                    .iter()
                    .take(n)
                    .zip(&joint_record.latent_gradient)
                {
                    assert!(close(*a, *b), "{kernel:?}: {a} vs {b}");
                }
                for (a, b) in plain_record
                    .dual
                    .gradient
                    .iter()
                    .skip(n)
                    .zip(&joint_record.group_gradient)
                {
                    assert!(close(*a, *b), "{kernel:?}: {a} vs {b}");
                }
            }

            // Finite-difference `fixed_log_gradient` at the last prediction over CL's own
            // log-chart coordinate: CL(+-eps) = CL * exp(+-eps).
            let cl_index = plan
                .fixed_parameter_ids
                .iter()
                .position(|id| id.0 == "CL")
                .unwrap();
            let predict_last = |cl_value: f64| -> f64 {
                let plan = group_period_iov_plan(cl_value, kernel);
                simulate_subject_occasion_aware_with_period_and_group(
                    &plan,
                    &subject,
                    &occasion_schedule,
                    Some(&period_schedule),
                    &latent,
                    &group,
                    solver,
                )
                .unwrap()
                .last()
                .unwrap()
                .prediction
            };
            let plus = predict_last(cl * math::exp(step));
            let minus = predict_last(cl * math::exp(-step));
            let fd = (plus - minus) / (2.0 * step);
            let analytic = joint.last().unwrap().fixed_log_gradient[cl_index];
            assert!(
                (analytic - fd).abs() < tol * fd.abs().max(1.0),
                "{kernel:?}: analytic {analytic} vs fd {fd}"
            );
        }
    }

    /// Issue #81 Stage 2a phase 5a: a period-block model no longer rejects
    /// `DerivativeScope::Truncated` outright, and — for every record, regardless of how many
    /// occasion/period switches came before it — the truncated pass's gradient, once mapped to
    /// global indices through the widened `global_slots`, agrees exactly with the full pass's own
    /// gradient at the record's own eta, own occasion kappa, and own period rho coordinates (the
    /// *active* segment's own derivative is never truncated, only carry-over into *earlier*
    /// segments is), and is exactly zero at every other kappa/period coordinate (`lookahead = 0`
    /// keeps no carry-over at all). This exercises the trickiest case the fixture's own doc
    /// comment calls out: a period switch with no occasion switch (rows 2 and 8).
    #[test]
    fn truncated_scope_with_period_matches_the_full_pass_on_every_records_own_active_block() {
        for kernel in [
            crate::iov_test_support::Kernel::Analytical,
            crate::iov_test_support::Kernel::GenericOde,
        ] {
            let plan = period_iov_plan(4.0, kernel);
            let subject = period_iov_subject();
            let (occasion_schedule, period_schedule) = period_iov_schedules(&plan, &subject);
            let latent = period_iov_latent();
            let solver = mantra_model::GenericOdeSolverPolicy::default();
            let q = plan.eta_dimension();
            let r = plan.kappa_dimension();
            let s = plan.period_dimension();
            let k = occasion_schedule.group_count();
            // `generic_ode`'s full and truncated passes each run their own independent diffsol
            // BDF solve (see the matching `close` note on the sibling FD test above), so even a
            // genuinely-exact-in-theory match picks up a tiny, nonzero solver-tolerance gap.
            let close = |a: f64, b: f64| {
                if matches!(kernel, crate::iov_test_support::Kernel::Analytical) {
                    a == b
                } else {
                    (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
                }
            };

            let full = occasion_aware_second_order_pass_with_fixed(
                &plan,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &latent,
                solver,
                DerivativeScope::Full,
                0,
            )
            .unwrap();
            let truncated = occasion_aware_second_order_pass_with_fixed(
                &plan,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &latent,
                solver,
                DerivativeScope::Truncated {
                    lookahead: 0,
                    period_lookahead: 0,
                },
                0,
            )
            .unwrap();
            assert_eq!(truncated.records.len(), full.records.len(), "{kernel:?}");

            for (full_record, truncated_record) in full.records.iter().zip(&truncated.records) {
                let source_row = full_record.prediction.source_row;
                let active_group = occasion_schedule.record_group[source_row];
                let active_period_group = period_schedule.record_period_group[source_row];
                let truncated_slots = truncated_record.global_slots(q, r, s, k);
                assert_eq!(truncated_slots.len(), truncated_record.dual.gradient.len());
                for (local, global) in truncated_slots.into_iter().enumerate() {
                    let Some(global) = global else {
                        assert_eq!(
                            truncated_record.dual.gradient[local], 0.0,
                            "{kernel:?} row {source_row}: unresolved local slot {local} carries a \
nonzero derivative"
                        );
                        continue;
                    };
                    let is_own_kappa =
                        global >= q + active_group * r && global < q + (active_group + 1) * r;
                    let period_base = q + r * k;
                    let is_own_period = s > 0
                        && global >= period_base + active_period_group * s
                        && global < period_base + (active_period_group + 1) * s;
                    let is_eta = global < q;
                    if is_eta || is_own_kappa || is_own_period {
                        assert!(
                            close(
                                truncated_record.dual.gradient[local],
                                full_record.dual.gradient[global]
                            ),
                            "{kernel:?} row {source_row}: local slot {local} (global {global}) \
should match the full pass's own-segment derivative exactly: {} vs {}",
                            truncated_record.dual.gradient[local],
                            full_record.dual.gradient[global]
                        );
                    } else {
                        assert_eq!(
                            truncated_record.dual.gradient[local], 0.0,
                            "{kernel:?} row {source_row}: local slot {local} (global {global}) is \
outside the active segment and lookahead 0 keeps no carry-over, so it must be exactly zero"
                        );
                    }
                }
            }
        }
    }

    /// Issue #81 Stage 2a phase 3b, Gate B: the fixed-effect-prefixed joint pass's `latent_gradient`
    /// block matches the plain (latent-only) second-order pass's gradient bit for bit — the same
    /// invariant `joint_carrier_latent_block_matches_the_latent_only_carrier` already pins for the
    /// occasion-only case, extended to a period-block model — and `fixed_log_gradient` matches a
    /// finite difference over the fixed effect's own log-chart coordinate, at a prediction that
    /// follows both an occasion switch and a period switch (so the fixed effect's carried-over
    /// sensitivity through state is exercised, not just a same-segment derivative).
    #[test]
    fn simulate_subject_occasion_aware_with_joint_sensitivities_and_period_matches_the_plain_pass_and_finite_differences(
    ) {
        for (kernel, step, tol) in [
            (
                crate::iov_test_support::Kernel::Analytical,
                1e-6_f64,
                1e-4_f64,
            ),
            (
                crate::iov_test_support::Kernel::GenericOde,
                1e-4_f64,
                1e-3_f64,
            ),
        ] {
            // See the matching `close` note in the sibling FD test above: `generic_ode`'s plain
            // and joint passes each run their own independent diffsol solve.
            let close = |a: f64, b: f64| {
                if matches!(kernel, crate::iov_test_support::Kernel::Analytical) {
                    a == b
                } else {
                    (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
                }
            };
            let cl = 4.0;
            let plan = period_iov_plan(cl, kernel);
            let subject = period_iov_subject();
            let (occasion_schedule, period_schedule) = period_iov_schedules(&plan, &subject);
            let latent = period_iov_latent();
            let solver = mantra_model::GenericOdeSolverPolicy::default();

            let plain = simulate_subject_occasion_aware_with_second_order_sensitivities_and_period(
                &plan,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &latent,
                solver,
            )
            .unwrap();
            let joint = simulate_subject_occasion_aware_with_joint_sensitivities_and_period(
                &plan,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                &latent,
                solver,
            )
            .unwrap();
            assert_eq!(plain.len(), joint.len(), "{kernel:?}");
            let p = plan.fixed_parameter_ids.len();
            for (plain_record, joint_record) in plain.iter().zip(&joint) {
                assert_eq!(
                    joint_record.latent_gradient.len(),
                    latent.len(),
                    "{kernel:?}"
                );
                assert_eq!(joint_record.fixed_log_gradient.len(), p, "{kernel:?}");
                for (a, b) in plain_record
                    .eta_gradient
                    .iter()
                    .zip(&joint_record.latent_gradient)
                {
                    assert!(close(*a, *b), "{kernel:?}: {a} vs {b}");
                }
            }

            // Finite-difference `fixed_log_gradient` at the last prediction (row 9, after both
            // the occasion switch at row 6 and the period switch at row 8) over CL's own
            // log-chart coordinate: CL(+-eps) = CL * exp(+-eps).
            let cl_index = plan
                .fixed_parameter_ids
                .iter()
                .position(|id| id.0 == "CL")
                .unwrap();
            let predict_last = |cl_value: f64| -> f64 {
                let plan = period_iov_plan(cl_value, kernel);
                simulate_subject_occasion_aware_with_period(
                    &plan,
                    &subject,
                    &occasion_schedule,
                    Some(&period_schedule),
                    &latent,
                    solver,
                )
                .unwrap()
                .last()
                .unwrap()
                .prediction
            };
            let plus = predict_last(cl * math::exp(step));
            let minus = predict_last(cl * math::exp(-step));
            let fd = (plus - minus) / (2.0 * step);
            let analytic = joint.last().unwrap().fixed_log_gradient[cl_index];
            assert!(
                (analytic - fd).abs() < tol * fd.abs().max(1.0),
                "{kernel:?}: analytic {analytic} vs fd {fd}"
            );
        }
    }

    /// Issue #81 Stage 2a phase 3b: a period-blind model (no `Period` block at all) run through
    /// the period-aware entry points with `period_schedule: None` produces bit-for-bit identical
    /// predictions to the plain, pre-3b entry points — the "degenerates cleanly" regression the
    /// widened `split_latent`/`OccasionFeed`/`seed`/`baseline` machinery all rely on.
    #[test]
    fn period_blind_model_is_unaffected_by_the_period_aware_entry_points() {
        let plan = baseline_iov_plan();
        let subject = baseline_iov_subject();
        let schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let latent = baseline_iov_latent();
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let plain =
            simulate_subject_occasion_aware(&plan, &subject, &schedule, &latent, solver).unwrap();
        let with_period = simulate_subject_occasion_aware_with_period(
            &plan, &subject, &schedule, None, &latent, solver,
        )
        .unwrap();
        assert_eq!(plain, with_period);
    }

    /// Issue #81 Stage 2a phase 4: the per-subject conditional-mode carrier's full latent gradient
    /// and Hessian — including both the sensitivity chain-rule assembly *and* the period-aware
    /// `LatentPrior`'s Rho-tier contribution — match finite differences of the carrier's own
    /// `conditional_nll`, at a subject that crosses both an occasion switch and a mid-occasion
    /// period switch, and a reset. This is the end-to-end check phase 3b's own FD tests (kernel
    /// sensitivities only) could not exercise, since `LatentPrior` didn't have a Rho tier yet.
    #[test]
    fn conditional_nll_occasion_aware_gradient_hessian_and_period_matches_finite_differences() {
        let plan = period_iov_plan(4.0, crate::iov_test_support::Kernel::Analytical);
        let subject = period_iov_subject();
        let (occasion_schedule, period_schedule) = period_iov_schedules(&plan, &subject);
        let latent = period_iov_latent();
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let carrier_at = |x: &[f64]| {
            conditional_nll_occasion_aware_gradient_hessian_and_period(
                &plan,
                &subject,
                &occasion_schedule,
                Some(&period_schedule),
                x,
                solver,
            )
            .unwrap()
        };
        let carrier = carrier_at(&latent);
        let n = latent.len();
        let step = 1e-6;
        for i in 0..n {
            let mut plus = latent.clone();
            plus[i] += step;
            let mut minus = latent.clone();
            minus[i] -= step;
            let fd = (carrier_at(&plus).conditional_nll - carrier_at(&minus).conditional_nll)
                / (2.0 * step);
            assert!(
                (carrier.gradient[i] - fd).abs() < 1e-4 * fd.abs().max(1.0),
                "gradient[{i}] = {}, fd = {fd}",
                carrier.gradient[i]
            );
        }
        for i in 0..n {
            let mut plus = latent.clone();
            plus[i] += step;
            let mut minus = latent.clone();
            minus[i] -= step;
            let gradient_plus = carrier_at(&plus).gradient;
            let gradient_minus = carrier_at(&minus).gradient;
            for j in 0..n {
                let fd = (gradient_plus[j] - gradient_minus[j]) / (2.0 * step);
                assert!(
                    (carrier.hessian[j][i] - fd).abs() < 1e-3 * fd.abs().max(1.0),
                    "hessian[{j}][{i}] = {}, fd = {fd}",
                    carrier.hessian[j][i]
                );
            }
        }
    }

    /// Issue #81 Stage 2a phase 4: the mode search built on the period-aware carrier converges to
    /// a stationary point (gradient ~0) over the full `[eta; kappa_group_0; kappa_group_1;
    /// period_group_0..3]` latent vector, width 7.
    #[test]
    fn evaluate_subject_occasion_aware_laplace_detailed_and_period_converges_with_a_period_block() {
        let plan = period_iov_plan(4.0, crate::iov_test_support::Kernel::Analytical);
        let subject = period_iov_subject();
        let (occasion_schedule, period_schedule) = period_iov_schedules(&plan, &subject);
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let detailed = evaluate_subject_occasion_aware_laplace_detailed_and_period(
            &plan,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            1e-8,
            50,
            solver,
            None,
        )
        .unwrap();
        assert!(detailed.result.converged, "{:?}", detailed.termination);
        assert_eq!(detailed.result.mode.len(), 7);
        for g in &detailed.whitened_gradient {
            assert!(g.abs() < 1e-6, "{g}");
        }
    }

    /// Issue #105: the directed third-order pass evaluates a per-occasion baseline through the
    /// same local jet and slot map as that occasion's individual parameters. Its value, gradient
    /// and Hessian must agree with the second-order pass, its direction column with the
    /// Hessian-vector contraction, and its third-order slot with a finite difference of the
    /// second-order pass's Hessian along the same direction.
    #[test]
    fn directed_third_order_pass_carries_the_per_occasion_baseline() {
        let plan = baseline_iov_plan();
        let subject = baseline_iov_subject();
        let schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let latent = baseline_iov_latent();
        let n = latent.len();
        let p = plan.fixed_parameter_ids.len();
        let direction: Vec<f64> = (0..n).map(|i| 0.3 + 0.1 * i as f64).collect();
        let second = |x: &[f64]| {
            simulate_subject_occasion_aware_with_second_order_sensitivities(
                &plan,
                &subject,
                &schedule,
                x,
                mantra_model::GenericOdeSolverPolicy::default(),
            )
            .unwrap()
        };
        let base = second(&latent);
        let third = occasion_aware_directed_third_order_pass(
            &plan,
            &subject,
            &schedule,
            &latent,
            Some(&vec![0.0; p]),
            Some(&direction),
            3,
            GradingPolicy::HessianVector,
            GradingPolicy::HessianVector,
        )
        .unwrap();
        assert_eq!(third.len(), base.len());
        let w = p + n;
        let shifted = |sign: f64| -> Vec<f64> {
            let h = 1e-5;
            latent
                .iter()
                .zip(&direction)
                .map(|(x, d)| x + sign * h * d)
                .collect()
        };
        let (up, down) = (second(&shifted(1.0)), second(&shifted(-1.0)));
        for (record, (dual, reference)) in third.iter().zip(&base).enumerate() {
            let dual = &dual.dual;
            assert!((dual.value - reference.prediction.prediction).abs() < 1e-12);
            for i in 0..n {
                assert!(
                    (dual.d1[p + i] - reference.eta_gradient[i]).abs()
                        < 1e-9 * (1.0 + reference.eta_gradient[i].abs()),
                    "d1[{record}][{i}]"
                );
                let hv: f64 = (0..n)
                    .map(|j| direction[j] * reference.eta_hessian[i][j])
                    .sum();
                assert!(
                    (dual.d2[p + i][w] - hv).abs() < 1e-9 * (1.0 + hv.abs()),
                    "d2[{record}][{i}][w]: {} vs {hv}",
                    dual.d2[p + i][w]
                );
                for j in 0..n {
                    let fd = (up[record].eta_hessian[i][j] - down[record].eta_hessian[i][j])
                        / (2.0 * 1e-5);
                    let analytic = dual.d3[[p + i, p + j, w]];
                    assert!(
                        (analytic - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                        "d3[{record}][{i}][{j}][w]: analytic {analytic}, fd {fd}"
                    );
                }
            }
        }
    }

    /// Issue #105: under a truncated second-order scope the baseline is embedded into the *last*
    /// kappa block, like the active group's own parameters. A reset wipes carried-over state, so
    /// at a post-reset record the truncated (`lookahead = 0`) gradient over `[eta; kappa_active]`
    /// is exact and must equal the full pass's gradient in those same coordinates.
    #[test]
    fn truncated_scope_places_the_baseline_in_the_active_kappa_block() {
        let plan = baseline_iov_plan();
        let subject = baseline_iov_subject();
        let schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let latent = baseline_iov_latent();
        let (q, r) = (plan.eta_dimension(), plan.kappa_dimension());
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let full = occasion_aware_second_order_pass(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            solver,
            DerivativeScope::Full,
        )
        .unwrap();
        let truncated = occasion_aware_second_order_pass(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            solver,
            DerivativeScope::Truncated {
                lookahead: 0,
                period_lookahead: 0,
            },
        )
        .unwrap();
        // Observation records: t = 1, 25, 31, 40, 51, 60 -> groups 0, 1, 1, 1, 2, 2. The records
        // after a reset are the 3rd, 4th (occasion 1) and 5th, 6th (occasion 2).
        let group_of = [0usize, 1, 1, 1, 2, 2];
        for record in [2usize, 3, 4, 5] {
            let group = group_of[record];
            let local = &truncated.records[record].dual;
            let global = &full.records[record].dual;
            assert!((local.value - global.value).abs() < 1e-12);
            let map: Vec<usize> = (0..q).chain(q + group * r..q + (group + 1) * r).collect();
            for (a, &ga) in map.iter().enumerate() {
                assert!(
                    (local.gradient[a] - global.gradient[ga]).abs()
                        < 1e-9 * (1.0 + global.gradient[ga].abs()),
                    "gradient[{record}][{a}]"
                );
                for (b, &gb) in map.iter().enumerate() {
                    assert!(
                        (local.hessian[a][b] - global.hessian[ga][gb]).abs()
                            < 1e-9 * (1.0 + global.hessian[ga][gb].abs()),
                        "hessian[{record}][{a}][{b}]"
                    );
                }
            }
            // The baseline's kappa is genuinely live here (not silently zero).
            assert!(
                local.gradient[q + 1].abs() > 1e-3,
                "d/d kappa_A at {record}"
            );
        }
    }

    /// Issue #99: a model-sourced dose is resolved under the active group's parameters in a
    /// truncated pass too, with the group's kappas embedded in the *last* kappa block. A reset
    /// wipes the carried-over state, so at records after a post-reset dose the truncated
    /// (`lookahead = 0`) gradient over `[eta; kappa_active]` is exact: it must equal the full
    /// pass's gradient in those coordinates, and the dose's own kappas (bioavailability from the
    /// pre-dose amount, amount from an occasion parameter) must be live in it.
    #[test]
    fn truncated_scope_places_a_resolved_doses_kappas_in_the_active_block() {
        use serde_json::json;
        let fixed = |id: &str| json!({"op": "fixed", "id": id});
        let random = |id: &str| json!({"op": "random_effect", "id": id});
        let exp_of = |base: &str, effects: &[&str]| {
            let exponent = if effects.len() == 1 {
                random(effects[0])
            } else {
                json!({"op": "add", "args": effects.iter().map(|e| random(e)).collect::<Vec<_>>()})
            };
            json!({"op": "multiply", "args": [fixed(base), {"op": "exp", "arg": exponent}]})
        };
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "truncated-dose-values",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "F0", "value": 0.9, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                    {"id": "D50", "value": 30.0, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                    {"id": "AMT", "value": 100.0, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL", "KAPPA_F", "KAPPA_A"],
                     "covariance": [[0.04, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.02]],
                     "level": {"occasion": {
                         "trigger": {"kind": "dose"},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": exp_of("CL", &["ETA_CL", "KAPPA_CL"])},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": fixed("V")},
                    {"id": "F_i", "unit": {"symbol": "1"}, "expression": {"op": "divide",
                        "numerator": exp_of("F0", &["KAPPA_F"]),
                        "denominator": {"op": "add", "args": [
                            {"op": "constant", "value": 1.0},
                            {"op": "divide", "numerator": {"op": "state", "id": "central"},
                             "denominator": fixed("D50")}]}}},
                    {"id": "AMT_i", "unit": {"symbol": "mg"}, "expression": exp_of("AMT", &["KAPPA_A"])}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "dose_values": {
                    "bioavailability": {"source": "individual", "id": "F_i"},
                    "amount": {"source": "individual", "id": "AMT_i"}},
                "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                               "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        let plan = mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let event = |row: usize, time: f64, event: EventKind| mantra_data::EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row: row,
            event,
        };
        let dose = |row, time| {
            event(
                row,
                time,
                EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: None,
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: BTreeMap::new(),
                },
            )
        };
        let observe = |row, time| event(row, time, EventKind::Observation { value: 1.0 });
        let subject = SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                dose(0, 0.0),
                observe(1, 1.0),
                event(
                    2,
                    3.0,
                    EventKind::Reset {
                        compartments: Vec::new(),
                        assignment: None,
                        steady_state: None,
                    },
                ),
                dose(3, 8.0),
                observe(4, 9.0),
                observe(5, 12.0),
            ],
        };
        let schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        let (q, r) = (plan.eta_dimension(), plan.kappa_dimension());
        let latent = vec![0.12, 0.30, -0.35, 0.20, -0.25, 0.40, -0.30];
        assert_eq!(latent.len(), q + r * schedule.group_count());
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let full = occasion_aware_second_order_pass(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            solver,
            DerivativeScope::Full,
        )
        .unwrap();
        let truncated = occasion_aware_second_order_pass(
            &plan,
            &subject,
            &schedule,
            None,
            &latent,
            solver,
            DerivativeScope::Truncated {
                lookahead: 0,
                period_lookahead: 0,
            },
        )
        .unwrap();
        // Observations at t = 1 (occasion 0), 9 and 12 (occasion 1, after the reset and the dose).
        let group = 1;
        let map: Vec<usize> = (0..q).chain(q + group * r..q + (group + 1) * r).collect();
        for record in [1usize, 2] {
            let local = &truncated.records[record].dual;
            let global = &full.records[record].dual;
            assert!((local.value - global.value).abs() < 1e-12);
            for (a, &ga) in map.iter().enumerate() {
                assert!(
                    (local.gradient[a] - global.gradient[ga]).abs()
                        < 1e-9 * (1.0 + global.gradient[ga].abs()),
                    "gradient[{record}][{a}]: {} vs {}",
                    local.gradient[a],
                    global.gradient[ga]
                );
                for (b, &gb) in map.iter().enumerate() {
                    assert!(
                        (local.hessian[a][b] - global.hessian[ga][gb]).abs()
                            < 1e-9 * (1.0 + global.hessian[ga][gb].abs()),
                        "hessian[{record}][{a}][{b}]"
                    );
                }
            }
            // kappa_F and kappa_A of the dose's occasion are genuinely live, not silently zero.
            assert!(
                local.gradient[q + 1].abs() > 1e-3,
                "d/d kappa_F at {record}"
            );
            assert!(
                local.gradient[q + 2].abs() > 1e-3,
                "d/d kappa_A at {record}"
            );
        }
    }

    /// Issue #17: the occasion-aware second-order pass runs over the fixed-width carrier where
    /// its width has one, and gives the dynamic carrier's bits. Held for the one-compartment loop
    /// in the full scope (latent-only and with the fixed-effect prefix, under a period block, a
    /// group vector, a per-occasion baseline with resets) and in the truncated scopes, whose
    /// switches move and drop derivative blocks inside the carrier, and for the five other
    /// closed-form kernels' loops. A carrier whose block move wrote a wrong entry, or whose
    /// lowered seed landed in another slot, differs in some gradient, Hessian or dropped norm.
    #[test]
    fn occasion_second_order_passes_agree_across_carriers() {
        use crate::carrier::{CarrierChoice, SECOND_ORDER_FIXED_MAX};
        use crate::derived_metrics::probe::{lower_probes_for_execution, AnalysisProbeSide};

        type RecordBits = (
            u64,
            Vec<u64>,
            Vec<u64>,
            Vec<Option<usize>>,
            Vec<Option<usize>>,
        );
        fn bits(pass: &OccasionSecondOrderPass) -> (Vec<RecordBits>, Vec<u64>, Vec<u64>) {
            let of = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            (
                pass.records
                    .iter()
                    .map(|record| {
                        (
                            record.dual.value.to_bits(),
                            of(&record.dual.gradient),
                            record
                                .dual
                                .hessian
                                .iter()
                                .flat_map(|row| row.iter().map(|h| h.to_bits()))
                                .collect(),
                            record.live_groups.clone(),
                            record.live_period_groups.clone(),
                        )
                    })
                    .collect(),
                of(&pass.dropped_carry_over_sensitivity),
                of(&pass.normalized_dropped_carry_over_sensitivity),
            )
        }
        let truncated = |lookahead, period_lookahead| DerivativeScope::Truncated {
            lookahead,
            period_lookahead,
        };
        struct Case {
            name: &'static str,
            plan: ExecutableModelPlan,
            subject: SubjectEvents,
            latent: Vec<f64>,
            group: Vec<f64>,
            truncated_scopes: Vec<DerivativeScope>,
        }
        let analytical = crate::iov_test_support::Kernel::Analytical;
        let mut cases = vec![
            Case {
                name: "one-compartment, per-occasion baseline and resets",
                plan: baseline_iov_plan(),
                subject: baseline_iov_subject(),
                latent: baseline_iov_latent(),
                group: Vec::new(),
                truncated_scopes: vec![truncated(0, 0), truncated(1, 0)],
            },
            Case {
                name: "one-compartment, period block",
                plan: period_iov_plan(4.0, analytical),
                subject: period_iov_subject(),
                latent: period_iov_latent(),
                group: Vec::new(),
                truncated_scopes: vec![truncated(0, 0), truncated(1, 1)],
            },
            Case {
                name: "one-compartment, period block and group vector",
                plan: group_period_iov_plan(4.0, analytical),
                subject: period_iov_subject(),
                latent: period_iov_latent(),
                group: group_period_iov_group(),
                truncated_scopes: Vec::new(),
            },
        ];
        for (name, model, events) in [
            (
                "mammillary_linear",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/mammillary_occasion.model.json"
                )
                .as_slice(),
                include_bytes!("../../../validation/output_traces/fixtures/kernels.events.json")
                    .as_slice(),
            ),
            (
                "matrix_exponential",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/matrix_exponential_occasion.model.json"
                ),
                include_bytes!("../../../validation/output_traces/fixtures/kernels.events.json"),
            ),
            (
                "Michaelis-Menten",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/michaelis_menten_occasion.model.json"
                ),
                include_bytes!("../../../validation/output_traces/fixtures/kernels.events.json"),
            ),
            (
                "zero-order elimination",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/zero_order_occasion.model.json"
                ),
                include_bytes!("../../../validation/output_traces/fixtures/kernels.events.json"),
            ),
            (
                "transit absorption",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/transit_occasion.model.json"
                ),
                include_bytes!("../../../validation/output_traces/fixtures/transit.events.json"),
            ),
        ] {
            let plan = mantra_model::load_model_package(model)
                .unwrap()
                .package
                .compile()
                .unwrap();
            let population = mantra_data::compile_event_document(
                &mantra_data::load_event_document(events).unwrap().document,
            )
            .unwrap();
            let subject = population.subjects[0].clone();
            let groups =
                build_subject_schedule(plan.occasion_block.as_ref().unwrap().observed_rule("test").unwrap(), &subject)
                    .unwrap()
                    .group_count();
            let latent = (0..plan.eta_dimension() + plan.kappa_dimension() * groups)
                .map(|i| 0.09 * (i as f64 + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            cases.push(Case {
                name,
                plan,
                subject,
                latent,
                group: Vec::new(),
                truncated_scopes: Vec::new(),
            });
        }

        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let mut kernels = std::collections::HashSet::new();
        let mut fixed_widths = std::collections::BTreeSet::new();
        let mut too_wide = Vec::new();
        let mut largest_dropped = 0.0_f64;
        let mut probes_answered = 0usize;
        for case in &cases {
            kernels.insert(std::mem::discriminant(&case.plan.kernel));
            // A probe after the second dose: its gradient is read out of the carrier too.
            let probe_time = case
                .subject
                .events
                .iter()
                .filter(|record| matches!(record.event, EventKind::Dose { .. }))
                .nth(1)
                .map(|record| record.time + 0.5)
                .unwrap();
            let probed = lower_probes_for_execution(
                &case.subject,
                &case.plan.endpoints[0].id,
                &[(probe_time, AnalysisProbeSide::After)],
            );
            let p = case.plan.fixed_parameter_ids.len();
            let full = [(DerivativeScope::Full, 0), (DerivativeScope::Full, p)];
            let scopes = full
                .into_iter()
                .chain(case.truncated_scopes.iter().map(|scope| (*scope, 0)));
            for (scope, fixed_dim) in scopes {
                let probing = matches!(scope, DerivativeScope::Full);
                let subject = if probing { &probed } else { &case.subject };
                let schedule = build_subject_schedule(
                    case.plan
                        .occasion_block
                        .as_ref()
                        .unwrap()
                        .observed_rule("test")
                        .unwrap(),
                    subject,
                )
                .unwrap();
                let period_schedule = case.plan.period_block.as_ref().map(|block| {
                    build_subject_period_schedule(&schedule, &block.rule, subject).unwrap()
                });
                let run = |carrier| {
                    let mut probes = Vec::new();
                    let pass = occasion_aware_second_order_pass_over(
                        &case.plan,
                        subject,
                        &schedule,
                        period_schedule.as_ref(),
                        &case.latent,
                        &case.group,
                        solver,
                        scope,
                        fixed_dim,
                        probing.then_some(&mut probes),
                        carrier,
                    )
                    .unwrap_or_else(|error| panic!("{}, {scope:?}: {error}", case.name));
                    (pass, probes)
                };
                let (fixed, fixed_probes) = run(CarrierChoice::ByWidth);
                let (dynamic, dynamic_probes) = run(CarrierChoice::Dynamic);
                let width = dynamic.records[0].dual.gradient.len();
                if width > SECOND_ORDER_FIXED_MAX {
                    // Both runs were the dynamic carrier: nothing was compared.
                    too_wide.push((case.name, fixed_dim > 0, width));
                    continue;
                }
                assert!(
                    dynamic.records.iter().any(|record| record
                        .dual
                        .hessian
                        .iter()
                        .flatten()
                        .any(|h| *h != 0.0)),
                    "{}, {scope:?}: a pass with no curvature holds no carrier to anything",
                    case.name
                );
                assert_eq!(bits(&fixed), bits(&dynamic), "{}, {scope:?}", case.name);
                assert_eq!(fixed_probes, dynamic_probes, "{}, {scope:?}", case.name);
                probes_answered += dynamic_probes.len();
                fixed_widths.insert(width);
                largest_dropped = dynamic
                    .dropped_carry_over_sensitivity
                    .iter()
                    .fold(largest_dropped, |a, b| a.max(*b));
            }
        }
        // The one-compartment kernel and the five whose loops `occasion_kernel_loops` drives.
        assert_eq!(kernels.len(), 6);
        // The truncated passes dropped a carried sensitivity that was not zero, so their block
        // moves moved something; and the full passes answered their probes.
        assert!(largest_dropped > 1e-6, "largest dropped {largest_dropped}");
        assert!(probes_answered >= cases.len(), "{probes_answered} probes");
        // Which passes the fixed-width carrier ran, and which were too wide for it (both choices
        // ran the dynamic carrier there, so they are named rather than counted as compared).
        assert_eq!(
            fixed_widths.into_iter().collect::<Vec<_>>(),
            [3, 4, 5, 6, 7, 8, 9]
        );
        assert_eq!(
            too_wide,
            [
                (
                    "one-compartment, per-occasion baseline and resets",
                    true,
                    10
                ),
                ("one-compartment, period block and group vector", true, 10),
            ]
        );
    }

    /// Issue #17: the three one-compartment occasion loops (value, second order, directed third
    /// order) take the same step as the plain loop, so they are held to the same reference: the
    /// step that computed every term (`crate::reference_step`), from the states these loops
    /// reach: amounts reseeded at a switch, seeds embedded at the subject's width, and
    /// derivative blocks moved or dropped by a truncated scope. That a rate set is rebuilt at
    /// every switch is not what this compares (both steps read the rates the loop holds); the
    /// finite-difference tests of these passes and the gate against the earlier build hold that.
    #[test]
    fn occasion_passes_give_the_bits_of_the_step_that_computed_every_term() {
        use crate::carrier::CarrierChoice;
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let analytical = crate::iov_test_support::Kernel::Analytical;
        let of = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let cases = [
            (
                "per-occasion baseline and resets",
                baseline_iov_plan(),
                baseline_iov_subject(),
                baseline_iov_latent(),
                Vec::new(),
            ),
            (
                "period block",
                period_iov_plan(4.0, analytical),
                period_iov_subject(),
                period_iov_latent(),
                Vec::new(),
            ),
            (
                "period block and group vector",
                group_period_iov_plan(4.0, analytical),
                period_iov_subject(),
                period_iov_latent(),
                group_period_iov_group(),
            ),
        ];
        let mut compared = 0usize;
        for (name, plan, subject, latent, group) in &cases {
            let schedule = build_subject_schedule(
                plan.occasion_block
                    .as_ref()
                    .unwrap()
                    .observed_rule("test")
                    .unwrap(),
                subject,
            )
            .unwrap();
            let period_schedule = plan.period_block.as_ref().map(|block| {
                build_subject_period_schedule(&schedule, &block.rule, subject).unwrap()
            });
            let p = plan.fixed_parameter_ids.len();
            let mut scopes = vec![(DerivativeScope::Full, 0), (DerivativeScope::Full, p)];
            if group.is_empty() {
                for lookahead in [0, 1] {
                    scopes.push((
                        DerivativeScope::Truncated {
                            lookahead,
                            period_lookahead: 0,
                        },
                        0,
                    ));
                }
            }
            let passes = || -> Vec<Vec<u64>> {
                let mut out = Vec::new();
                let values: Vec<f64> = simulate_subject_occasion_aware_with_period_and_group(
                    plan,
                    subject,
                    &schedule,
                    period_schedule.as_ref(),
                    latent,
                    group,
                    solver,
                )
                .unwrap()
                .iter()
                .map(|prediction| prediction.prediction)
                .collect();
                out.push(of(&values));
                for (scope, fixed_dim) in &scopes {
                    let pass = occasion_aware_second_order_pass_over(
                        plan,
                        subject,
                        &schedule,
                        period_schedule.as_ref(),
                        latent,
                        group,
                        solver,
                        *scope,
                        *fixed_dim,
                        None,
                        CarrierChoice::ByWidth,
                    )
                    .unwrap();
                    for record in &pass.records {
                        out.push(of(&[record.dual.value]));
                        out.push(of(&record.dual.gradient));
                        out.push(of(record.dual.hessian.as_flat()));
                    }
                    out.push(of(&pass.dropped_carry_over_sensitivity));
                }
                if period_schedule.is_none() && group.is_empty() {
                    let direction: Vec<f64> =
                        (0..latent.len()).map(|i| 0.2 - 0.1 * i as f64).collect();
                    for sensitivity in occasion_aware_directed_third_order_pass(
                        plan,
                        subject,
                        &schedule,
                        latent,
                        Some(&vec![0.3; p]),
                        Some(&direction),
                        3,
                        GradingPolicy::HessianVector,
                        GradingPolicy::HessianVector,
                    )
                    .unwrap()
                    {
                        let dual = sensitivity.dual;
                        out.push(of(&[dual.value]));
                        out.push(of(&dual.d1));
                        out.push(of(dual.d2.as_flat_slice()));
                        out.push(of(dual.d3.as_packed_slice()));
                    }
                }
                out
            };
            let production = passes();
            let reference = crate::reference_step::with(passes);
            assert_eq!(production, reference, "{name}");
            assert!(
                production
                    .iter()
                    .any(|row| row.len() > 1 && row.iter().any(|bits| *bits != 0)),
                "{name}"
            );
            compared += production.len();
        }
        assert!(compared > 150, "only {compared} rows compared");
    }
}
