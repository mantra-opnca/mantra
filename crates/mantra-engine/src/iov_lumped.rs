//! Lumped-eta IOV execution (issue #183): reuses the occasion-boundary detection machinery in
//! [`crate::occasions`] purely to determine which of a `CompiledIovLumped` declaration's
//! `max_groups` etas is active for a given record, masking every other declared group's eta to
//! zero and re-evaluating the individual-parameter expression once per occasion segment. The loops
//! here run a model whose only occasion effects are lumped. One that also has an occasion-level block
//! (issue #512) runs on the occasion-aware loops of [`crate::occasion_execution`], which take each
//! occasion's masked plan from [`OccasionPlans`].
//!
//! Scope (issue #183): the one-compartment analytical kernel only (`generic_ode` support remains
//! deferred). Round 1 landed plain forward simulation (`simulate_subject_with_iov_lumped`); round
//! 2 added masked-eta second-order, joint second-order, and joint higher/third-order
//! sensitivities, reusing the same [`iov_lumped_forward`] generic per-segment core throughout,
//! wired into every entry point `mantra-fit`/`mantra-information`/`mantra-geometry` need except
//! the three genuinely first-order-only functions kept permanently guarded (parity with the
//! kappa/Pi occasion path's own limits). Round 3 closed the resulting `rtr`-optimizer gap with
//! `simulate_subject_with_iov_lumped_sensitivities` — a pure repack of the joint second-order
//! gradient, not new masking logic — so `mantra-information`'s `expected_fim_eta_zero` (and
//! therefore `mantra fit`'s default optimizer and the `ExpectedBlockProductInformation`
//! uncertainty metric) reach an `iov_lumped` model too. See `validation/iov_lumped_eta/README.md`
//! for the full round-by-round history and open items.

use mantra_data::SubjectEvents;
use mantra_model::{
    CompiledComponent, CompiledIovLumped, DualNumber, ExecutableModelPlan, GradingPolicy,
    HigherOrderDual, JointJetSeeding,
};
use mantra_types::{MantraError, Result};

use crate::dose_events::{self, DoseContext};
use crate::initial_state;
use crate::occasions::{
    build_subject_schedule, group_dose_contexts, OccasionFeed, SubjectOccasionSchedule,
};
use crate::{
    propagate, Prediction, PredictionJointHigherOrderSensitivity,
    PredictionJointSecondOrderSensitivity, PredictionRecordState, PredictionSecondOrderSensitivity,
    State,
};

/// Resolves `decl`'s occasion schedule for `subject`, purely for boundary detection (reusing
/// `crate::occasions::build_subject_schedule`, issue #52's own boundary-detection machinery).
/// Hard errors, rather than silently truncating or pooling, when the subject's realized occasion
/// count exceeds the model's declared `max_groups` (issue #183's fixed-max-K design assumption).
pub fn resolve_iov_lumped_schedule(
    decl: &CompiledIovLumped,
    subject: &SubjectEvents,
) -> Result<SubjectOccasionSchedule> {
    let schedule = build_subject_schedule(&decl.rule, subject)?;
    require_enough_group_effects(decl, subject, &schedule)?;
    Ok(schedule)
}

fn require_enough_group_effects(
    decl: &CompiledIovLumped,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
) -> Result<()> {
    if schedule.group_count() > decl.max_groups {
        return Err(MantraError::Validation(format!(
            "subject {}: iov_lumped declaration {} observed {} occasion groups, exceeding its \
declared max_groups={} — raise max_groups or exclude this subject rather than silently \
truncating or pooling its later occasions",
            subject.subject.0,
            decl.id.0,
            schedule.group_count(),
            decl.max_groups
        )));
    }
    Ok(())
}

/// The plan each occasion of a schedule reads (issue #512), for the occasion-aware loops. A model
/// with lumped effects beside an occasion block seeds another set of subject effects in every
/// occasion ([`ExecutableModelPlan::for_occasion`]); any other model reads itself in all of them,
/// and nothing is copied.
pub(crate) struct OccasionPlans<'a> {
    model: &'a ExecutableModelPlan,
    /// One plan per occasion group; empty where the model reads the same in every occasion.
    by_group: Vec<ExecutableModelPlan>,
}

impl<'a> OccasionPlans<'a> {
    /// Refuses a subject with more occasions than a lumped declaration has effects, as
    /// [`resolve_iov_lumped_schedule`] does: a later occasion would have no effect of its own.
    pub(crate) fn new(
        model: &'a ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
    ) -> Result<Self> {
        if !model.has_lumped_effects_beside_occasions() {
            return Ok(Self {
                model,
                by_group: Vec::new(),
            });
        }
        for decl in &model.iov_lumped {
            require_enough_group_effects(decl, subject, schedule)?;
        }
        Ok(Self {
            model,
            by_group: (0..schedule.group_count().max(1))
                .map(|group| model.for_occasion(group).into_owned())
                .collect(),
        })
    }

    /// The model itself, for what no occasion changes.
    pub(crate) fn model(&self) -> &'a ExecutableModelPlan {
        self.model
    }

    /// The plan occasion group `group` reads.
    pub(crate) fn of(&self, group: usize) -> &ExecutableModelPlan {
        self.by_group.get(group).unwrap_or(self.model)
    }

    /// The plan of `group` where it is not the model itself.
    pub(crate) fn masked(&self, group: usize) -> Option<&ExecutableModelPlan> {
        self.by_group.get(group)
    }

    /// A dose context evaluated against the plan of `group`, as that occasion's own parameters are.
    pub(crate) fn dose_context<T: DualNumber>(
        &self,
        group: usize,
        context: DoseContext<T>,
    ) -> DoseContext<T> {
        match self.by_group.get(group) {
            Some(plan) => context.with_plan(std::borrow::Cow::Owned(plan.clone())),
            None => context,
        }
    }
}

/// Copies `eta`, replacing every other occasion group's eta (`decl.eta_indices[g]` for `g !=
/// active_group`) with `0.0`; every other position — including etas belonging to a different
/// `iov_lumped` declaration and plain IIV etas — is left untouched. `active_group` may exceed
/// `decl.eta_indices.len() - 1`'s own group count only in the sense that every declared group is
/// masked out (i.e. no group is "active"); callers that resolved `active_group` from this
/// declaration's own schedule never produce that case.
pub fn masked_eta_for_segment(
    eta: &[f64],
    decl: &CompiledIovLumped,
    active_group: usize,
) -> Vec<f64> {
    let mut masked = eta.to_vec();
    for (group, &index) in decl.eta_indices.iter().enumerate() {
        if group != active_group {
            masked[index] = 0.0;
        }
    }
    masked
}

/// Every declared group's eta index other than `active_group`'s own, across every `iov_lumped`
/// declaration on `model` — the flat masked-index list `second_order_individual_values_masked`
/// and its higher-order siblings need, since they mask by eta index directly rather than by
/// rebuilding a full masked eta vector the way the plain forward path's own seed closure does.
pub(crate) fn masked_eta_indices_for_group(
    declarations: &[CompiledIovLumped],
    active_group: usize,
) -> Vec<usize> {
    declarations
        .iter()
        .flat_map(|decl| {
            decl.eta_indices
                .iter()
                .enumerate()
                .filter(move |&(group, _)| group != active_group)
                .map(|(_, &index)| index)
        })
        .collect()
}

/// Generic per-segment forward pass shared by every `iov_lumped` derivative order (issue #183
/// round 2): walks the occasion-lowered record stream exactly as round 1's
/// `simulate_subject_with_iov_lumped` did, but generic over `T: DualNumber` and parameterized by
/// a `seed(active_group)` closure the caller builds — mirroring `crate::simulate_subject_forward`'s
/// own "one seed, one generic propagation loop" split. Requires the one-compartment analytical
/// kernel (the only kernel this feature targets). Every declaration on `model` must share one
/// identical `rule` (`mantra_model`'s own `compile()`-time restriction), so they resolve to the
/// same occasion schedule and this needs only one `lower_for_execution` pass;
/// `model.iov_lumped[0]`'s schedule is used for boundary detection and every other declaration's
/// masking is the caller's own responsibility inside `seed`. `baseline(active_group)` is the same
/// masking applied to the declared initial amounts (issue #105): it is called for the first
/// record's group and again at every reset, so a baseline that references an occasion eta is
/// re-drawn from whichever group is active then rather than carried from the first occasion.
fn iov_lumped_forward<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    seed: impl FnMut(usize, &ExecutableModelPlan) -> Result<(T, T, Option<T>)>,
    baseline: impl FnMut(usize, mantra_model::clocks::ClockInstant) -> Result<Vec<Option<T>>>,
    dose_context: impl FnMut(usize) -> Result<Option<DoseContext<T>>>,
) -> Result<Vec<(Prediction, T)>> {
    iov_lumped_forward_probing(model, subject, seed, baseline, dose_context, None)
}

/// [`iov_lumped_forward`] that also answers runtime-only `EventKind::AnalysisProbe` records
/// (issue #100): each pushes a `TrajectoryPoint` read under the occasion group in force at the
/// probe, never a `Prediction`.
fn iov_lumped_forward_probing<T: DualNumber>(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    mut seed: impl FnMut(usize, &ExecutableModelPlan) -> Result<(T, T, Option<T>)>,
    mut baseline: impl FnMut(usize, mantra_model::clocks::ClockInstant) -> Result<Vec<Option<T>>>,
    dose_context: impl FnMut(usize) -> Result<Option<DoseContext<T>>>,
    mut probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, T)>> {
    if model.iov_lumped.is_empty() {
        return Err(MantraError::Validation(
            "iov_lumped_forward requires at least one iov_lumped declaration; use \
crate::simulate_subject_forward for a model without one"
                .into(),
        ));
    }
    let table = match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) => model.kernel.route_table(),
        _ => {
            return Err(MantraError::Unsupported(
                "iov_lumped models are only implemented for the one_compartment_linear kernel \
(issue #183 research spike)"
                    .into(),
            ))
        }
    };
    let schedule = resolve_iov_lumped_schedule(&model.iov_lumped[0], subject)?;
    // A model with `dose_values` keeps each dose at its nominal time and resolves it from the
    // pre-dose amounts under its own occasion group's masked parameters (issue #99).
    let stream = dose_events::events_for_execution(model, subject)?;
    if stream.events.is_empty() {
        return Ok(Vec::new());
    }
    let contexts = crate::occasions::DoseContexts::by_group(group_dose_contexts(
        schedule.group_count(),
        dose_context,
    )?);
    let mut feed = OccasionFeed::<T>::for_lumped(model, &stream, subject, &schedule, &contexts)?;
    let mut active_group = feed.first_group()?;
    // Series-backed covariates (issue #245): `seed` receives `model` with the values in force
    // bound, and a breakpoint reseeds the group in force.
    let mut covariates = crate::occasion_execution::CovariateTrack::new(model, subject)?;
    let mut rates = crate::OneCompartmentRates::new(seed(active_group, &*covariates.plan(model)?)?);
    let dimension = rates.v.dimension();
    let initial_clocks = crate::clocks::SubjectClocks::for_initial_state(model, subject)?;
    let initial = baseline(active_group, initial_clocks.instant(subject.state_start()))?;
    let mut state = State {
        gut: initial_state::amount_or_zero(&initial, 1, dimension),
        central: initial_state::amount_or_zero(&initial, 0, dimension),
        infusion_rate: T::constant(0.0, dimension),
        time: subject.state_start(),
        dual_time: None,
    };
    let mut predictions = Vec::new();
    loop {
        if let Some(at) = covariates.due(feed.changes_due_by()) {
            propagate(&mut state, at, &rates)?;
            covariates.advance(at);
            rates = crate::OneCompartmentRates::new(seed(active_group, &*covariates.plan(model)?)?);
            continue;
        }
        let Some((step, group)) = feed.pop()? else {
            break;
        };
        if group != active_group {
            // The interval ending at the switch belongs to the *outgoing* group: integrate it
            // under that group's parameters before reseeding, so a group's masked eta acts on
            // the whole of its own occasion (including the stretch after its last record) and
            // reaches later records only through carried-over state — mirroring
            // `occasion_execution::simulate_subject_occasion_aware`'s own group-switch handling.
            crate::propagate_to(&mut state, &step.time, &rates)?;
            active_group = group;
            rates = crate::OneCompartmentRates::new(seed(active_group, &*covariates.plan(model)?)?);
        }
        crate::propagate_to(&mut state, &step.time, &rates)?;
        let has_depot = rates.ka.is_some();
        let Some(slot) = feed.settle((group, 0), &contexts, step.slot, &step.time, &mut || {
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
            mantra_data::EventKind::StateStart { .. } => {}
            mantra_data::EventKind::OccasionSwitch { .. } => {}
            mantra_data::EventKind::Dose { .. }
            | mantra_data::EventKind::SeriesEvent { .. }
            | mantra_data::EventKind::CovariateValue { .. }
            | mantra_data::EventKind::CalendarOrigin { .. }
            | mantra_data::EventKind::CovariateMeasurement { .. } => {
                unreachable!("unified doses and series events are lowered before this point")
            }
            mantra_data::EventKind::AnalysisProbe { side } => {
                if let Some(sink) = probes.as_mut() {
                    let ratio = state.central.divide(&rates.v);
                    sink.push(crate::derived_metrics::probe::TrajectoryPoint {
                        time: record.time,
                        amounts: None,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        value: ratio.value(),
                        gradient: ratio.gradient_vector(),
                        side: *side,
                        state: Some(if has_depot {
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
            mantra_data::EventKind::Reset {
                compartments,
                assignment,
                steady_state,
            } => {
                let instant = initial_clocks.instant(record.time);
                let instant = crate::steady_state::at_record(model, subject, record, instant)?;
                let reset_baseline = baseline(active_group, instant)?;
                for index in
                    initial_state::reset_indices(model, compartments, assignment.as_deref())?
                {
                    let amount = initial_state::amount_or_zero(&reset_baseline, index, dimension);
                    let held = match index {
                        0 => &mut state.central,
                        _ => &mut state.gut,
                    };
                    *held = crate::steady_state::after_reset(steady_state.as_deref(), held, amount);
                }
            }
            mantra_data::EventKind::BolusDose { .. }
            | mantra_data::EventKind::ExtravascularDose { .. }
            | mantra_data::EventKind::InfusionStart { .. }
            | mantra_data::EventKind::InfusionStop { .. } => {
                crate::apply_one_compartment_static_dose(
                    &mut state,
                    &table,
                    &record.event,
                    |value| T::constant(value, dimension),
                )?;
            }
            mantra_data::EventKind::Observation { value } => {
                let ratio = state.central.divide(&rates.v);
                predictions.push((
                    Prediction {
                        record_values: Default::default(),
                        state: None,
                        clocks: None,
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Observed,
                        observation: Some(*value),
                        lloq: None,
                        uloq: None,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    ratio,
                ));
            }
            mantra_data::EventKind::CensoredObservation { lloq, uloq, .. } => {
                let ratio = state.central.divide(&rates.v);
                predictions.push((
                    Prediction {
                        record_values: Default::default(),
                        state: None,
                        clocks: None,
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Censored,
                        observation: None,
                        lloq: *lloq,
                        uloq: *uloq,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    ratio,
                ));
            }
            mantra_data::EventKind::AggregateObservation {
                value, lloq, uloq, ..
            } => {
                let ratio = state.central.divide(&rates.v);
                predictions.push((
                    Prediction {
                        record_values: Default::default(),
                        state: None,
                        clocks: None,
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Aggregate,
                        observation: *value,
                        lloq: *lloq,
                        uloq: *uloq,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    ratio,
                ));
            }
            mantra_data::EventKind::MissingObservation => {
                let ratio = state.central.divide(&rates.v);
                predictions.push((
                    Prediction {
                        record_values: Default::default(),
                        state: None,
                        clocks: None,
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Missing,
                        observation: None,
                        lloq: None,
                        uloq: None,
                        exclusion_reason: None,
                        lag: None,
                        summary: None,
                    },
                    ratio,
                ));
            }
            mantra_data::EventKind::ExcludedObservation { value, reason } => {
                let ratio = state.central.divide(&rates.v);
                predictions.push((
                    Prediction {
                        record_values: Default::default(),
                        state: None,
                        clocks: None,
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        endpoint: model.endpoint_index(record.endpoint.as_ref())?,
                        prediction: ratio.value(),
                        record_state: PredictionRecordState::Excluded,
                        observation: *value,
                        lloq: None,
                        uloq: None,
                        exclusion_reason: Some(reason.clone()),
                        lag: None,
                        summary: None,
                    },
                    ratio,
                ));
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

/// What the rules of an `iov_lumped` plan generate for `subject` at `eta` (issue #332), in the
/// joint `[fixed_log; eta]` first-order coordinate: the schedule the kernels' loops queue.
pub(crate) fn generated_schedule(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<crate::model_events::GeneratedSchedule<mantra_model::ForwardValue>> {
    let schedule = resolve_iov_lumped_schedule(&model.iov_lumped[0], subject)?;
    let stream = dose_events::events_for_execution(model, subject)?;
    let contexts = crate::occasions::DoseContexts::by_group(group_dose_contexts(
        schedule.group_count(),
        |group| {
            let masked = masked_eta_indices_for_group(&model.iov_lumped, group);
            dose_events::styles::masked_first_order(model, eta, &masked)
        },
    )?);
    let lumped = crate::occasions::LumpedContexts::new(&stream, subject, &schedule, &contexts)?;
    dose_events::generated_schedule(model, subject, &|root| lumped.at(root))
        .map(|(schedule, _)| schedule)
}

/// Plain forward simulation for a model with one or more `iov_lumped` declarations (issue #183).
/// Thin wrapper over [`iov_lumped_forward`], seeded at `ForwardValue`'s zero-derivative-width
/// (issue #183 round 1 scope: plain values only).
pub fn simulate_subject_with_iov_lumped(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<Prediction>> {
    simulate_subject_with_iov_lumped_probing(model, subject, eta, None)
}

/// [`simulate_subject_with_iov_lumped`] that also answers runtime-only `AnalysisProbe` records
/// (issue #100) under the occasion group in force at each probe.
pub(crate) fn simulate_subject_with_iov_lumped_probing(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<Prediction>> {
    if eta.len() != model.eta_dimension() {
        return Err(MantraError::Validation(format!(
            "eta dimension {} does not match model dimension {}",
            eta.len(),
            model.eta_dimension()
        )));
    }
    if kernel_loops::covers(model) {
        return Ok(closed_form_value(model, subject, eta, probes)?
            .into_iter()
            .map(|(prediction, _)| prediction)
            .collect());
    }
    Ok(iov_lumped_forward_probing(
        model,
        subject,
        |group, model| {
            let mut masked = eta.to_vec();
            for decl in &model.iov_lumped {
                masked = masked_eta_for_segment(&masked, decl, group);
            }
            // Transform-masked-to-zero (issue #110): a declared transform's own output, not merely
            // its raw input, must be hard-zeroed for an inactive occasion group — see
            // `ExecutableModelPlan::with_transform_masked_definitions`'s doc comment.
            let masked_indices = masked_eta_indices_for_group(&model.iov_lumped, group);
            let plan = model.with_transform_masked_definitions(&masked_indices);
            let individual = plan.individual_values(&masked)?;
            Ok((
                individual.clearance,
                individual.volume,
                individual.absorption_rate,
            ))
        },
        |group, time| {
            let mut masked = eta.to_vec();
            for decl in &model.iov_lumped {
                masked = masked_eta_for_segment(&masked, decl, group);
            }
            let masked_indices = masked_eta_indices_for_group(&model.iov_lumped, group);
            crate::steady_state::with_seeds(
                &model.with_transform_masked_definitions(&masked_indices),
                time,
                0,
                || model.seeds_masked_value(&masked, &masked_indices),
                |time| model.initial_state_masked_value(&masked, &masked_indices, time),
            )
        },
        |group| {
            let masked_indices = masked_eta_indices_for_group(&model.iov_lumped, group);
            dose_events::styles::masked_value(model, eta, &masked_indices)
        },
        probes,
    )?
    .into_iter()
    .map(|(prediction, _)| prediction)
    .collect())
}

/// One value-only pass over a probe-bearing `subject` (issue #100): the runtime trajectory reads
/// and the ordinary predictions of the same execution, each read under the occasion group in force
/// at its own position in the total event order.
pub(crate) fn evaluate_probes_iov_lumped_with_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<crate::derived_metrics::probe::TrajectoryPoint>> {
    let mut probes = Vec::new();
    simulate_subject_with_iov_lumped_joint_second_order_sensitivities_probing(
        model,
        subject,
        eta,
        Some(&mut probes),
    )?;
    Ok(probes)
}

pub(crate) fn evaluate_probes_iov_lumped(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<(
    Vec<crate::derived_metrics::probe::TrajectoryPoint>,
    Vec<Prediction>,
)> {
    let mut probes = Vec::new();
    let predictions =
        simulate_subject_with_iov_lumped_probing(model, subject, eta, Some(&mut probes))?;
    Ok((probes, predictions))
}

/// Exact eta-gradient/eta-Hessian sensitivities for a model with one or more `iov_lumped`
/// declarations (issue #183 round 2): the masked-eta analogue of
/// `crate::simulate_subject_with_second_order_sensitivities`, sharing [`iov_lumped_forward`]'s
/// generic per-segment core with [`simulate_subject_with_iov_lumped`]. At each segment, every
/// *inactive* group's eta is seeded as a `SecondOrderDual` *constant* — never given a coordinate
/// tangent — via `ExecutableModelPlan::second_order_individual_values_masked`, so it contributes
/// exactly zero to that segment's own gradient/Hessian, while a *previously* active group's
/// carried-over state sensitivity is preserved unchanged across the switch (the derivative-level
/// analogue of the plain path's own value carry-over).
pub fn simulate_subject_with_iov_lumped_second_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<PredictionSecondOrderSensitivity>> {
    Ok(
        second_order(model, subject, eta, false, None, CarrierChoice::ByWidth)?
            .into_iter()
            .map(|pass| PredictionSecondOrderSensitivity {
                prediction: pass.prediction,
                eta_gradient: pass.gradient,
                eta_hessian: pass.hessian,
            })
            .collect(),
    )
}

/// Exact gradient/Hessian in the *joint* `[fixed_log; eta]` coordinate for a model with one or
/// more `iov_lumped` declarations (issue #183 round 2): the masked-eta analogue of
/// `crate::simulate_subject_with_joint_second_order_sensitivities`, sharing
/// [`iov_lumped_forward`]'s generic per-segment core. Fixed-effect seeding is unaffected by
/// masking (see `ExecutableModelPlan::joint_second_order_individual_values_masked`'s doc); only
/// the eta block of each segment's dual is masked, exactly as
/// [`simulate_subject_with_iov_lumped_second_order_sensitivities`] does.
pub fn simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<PredictionJointSecondOrderSensitivity>> {
    simulate_subject_with_iov_lumped_joint_second_order_sensitivities_probing(
        model, subject, eta, None,
    )
}

/// [`simulate_subject_with_iov_lumped_joint_second_order_sensitivities`] that also answers
/// runtime-only `AnalysisProbe` records (issue #65): each probe carries the joint
/// `[fixed_log; eta]` gradient of the endpoint prediction under the occasion group in force.
pub(crate) fn simulate_subject_with_iov_lumped_joint_second_order_sensitivities_probing(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<PredictionJointSecondOrderSensitivity>> {
    Ok(
        second_order(model, subject, eta, true, probes, CarrierChoice::ByWidth)?
            .into_iter()
            .map(Into::into)
            .collect(),
    )
}

/// The second-order lumped pass of any kernel, in the eta coordinate or (`joint`) in
/// `[fixed_log; eta]`, run over the carrier `carrier` selects for its width (issue #17). The two
/// coordinates differ in which masked seeding they call and in nothing the loop does with the
/// seeds.
fn second_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    joint: bool,
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
    carrier: CarrierChoice,
) -> Result<Vec<SecondOrderPrediction>> {
    if eta.len() != model.eta_dimension() {
        return Err(MantraError::Validation(format!(
            "eta dimension {} does not match model dimension {}",
            eta.len(),
            model.eta_dimension()
        )));
    }
    let width = usize::from(joint) * model.fixed_parameter_ids.len() + model.eta_ids.len();
    if kernel_loops::covers(model) {
        return run_second_order(
            kernel_loops::LumpedPass {
                model,
                subject,
                seeder_for: |groups| closed_form_second_order_seeder(model, eta, joint, groups),
                width,
                probes,
            },
            carrier,
        );
    }
    run_second_order(
        OneCompartmentLumpedPass {
            model,
            subject,
            eta,
            joint,
            width,
            probes,
        },
        carrier,
    )
}

/// One second-order pass of the one-compartment lumped loop, seeded per group and ready to run
/// over any carrier. At each segment every *inactive* group's eta is a constant, never a
/// coordinate, while a previously active group's carried-over state sensitivity is preserved.
struct OneCompartmentLumpedPass<'a> {
    model: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    eta: &'a [f64],
    joint: bool,
    width: usize,
    probes: Option<&'a mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
}

impl SecondOrderPass for OneCompartmentLumpedPass<'_> {
    fn width(&self) -> usize {
        self.width
    }

    fn run<C: SecondOrderCarrier>(self) -> Result<Vec<(Prediction, C)>> {
        let (model, eta, joint) = (self.model, self.eta, self.joint);
        iov_lumped_forward_probing(
            model,
            self.subject,
            |group, model| {
                let masked = masked_eta_indices_for_group(&model.iov_lumped, group);
                let individual = if joint {
                    model.joint_second_order_individual_values_masked(eta, &masked)?
                } else {
                    model.second_order_individual_values_masked(eta, &masked)?
                };
                Ok((
                    C::lower(individual.clearance),
                    C::lower(individual.volume),
                    individual.absorption_rate.map(C::lower),
                ))
            },
            |group, time| {
                let masked = masked_eta_indices_for_group(&model.iov_lumped, group);
                Ok(lower_initial(if joint {
                    crate::steady_state::with_seeds(
                        &model.with_transform_masked_definitions(&masked),
                        time,
                        model.fixed_parameter_ids.len() + model.eta_ids.len(),
                        || model.joint_seeds_masked_second_order(eta, &masked),
                        |time| model.joint_initial_state_masked_second_order(eta, &masked, time),
                    )?
                } else {
                    crate::steady_state::with_seeds(
                        &model.with_transform_masked_definitions(&masked),
                        time,
                        model.eta_ids.len(),
                        || model.seeds_masked_second_order(eta, &masked),
                        |time| model.initial_state_masked_second_order(eta, &masked, time),
                    )?
                }))
            },
            |group| {
                let masked = masked_eta_indices_for_group(&model.iov_lumped, group);
                Ok(
                    dose_events::styles::masked_second_order(model, eta, &masked, joint)?
                        .map(lower_dose_context),
                )
            },
            self.probes,
        )
    }
}

/// Joint `[fixed_log; eta]` first-order sensitivities of every prediction for a model with
/// `iov_lumped` declarations: the masked analogue of
/// `crate::simulate_subject_with_sensitivities`, built from [`iov_lumped_forward`]'s generic
/// per-segment core at `ForwardValue` with the same masking contract as the second-order passes
/// (an inactive group's eta is a constant, a previously active group's carried-over state
/// sensitivity is preserved). Unlike [`simulate_subject_with_iov_lumped_sensitivities`], which
/// repacks the second-order pass, this differentiates once.
pub fn simulate_subject_with_iov_lumped_joint_first_order_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<crate::PredictionSensitivity>> {
    if eta.len() != model.eta_dimension() {
        return Err(MantraError::Validation(format!(
            "eta dimension {} does not match model dimension {}",
            eta.len(),
            model.eta_dimension()
        )));
    }
    let p = model.fixed_parameter_ids.len();
    let width = p + model.eta_ids.len();
    let rows = if kernel_loops::covers(model) {
        kernel_loops::run_lumped(
            model,
            subject,
            |groups| {
                let (indices, plans) = group_masks(model, groups);
                let (a, b, c) = (indices.clone(), indices.clone(), indices);
                Ok(LumpedSeeder {
                    plans,
                    maps: Box::new(move |g| model.joint_seeds_masked_first_order(eta, &a[g])),
                    baseline: Box::new(move |g, time| {
                        crate::steady_state::with_seeds(
                            &model.with_transform_masked_definitions(&b[g]),
                            time,
                            width,
                            || model.joint_seeds_masked_first_order(eta, &b[g]),
                            |time| model.joint_initial_state_masked_first_order(eta, &b[g], time),
                        )
                    }),
                    context: Box::new(move |g| {
                        dose_events::styles::masked_first_order(model, eta, &c[g])
                    }),
                    zero: mantra_model::ForwardValue::constant(0.0, width),
                })
            },
            None,
        )?
    } else {
        iov_lumped_forward(
            model,
            subject,
            |group, model| {
                let masked = masked_eta_indices_for_group(&model.iov_lumped, group);
                let individual = model.joint_individual_values_masked(eta, &masked)?;
                Ok((
                    individual.clearance,
                    individual.volume,
                    individual.absorption_rate,
                ))
            },
            |group, time| {
                let masked = masked_eta_indices_for_group(&model.iov_lumped, group);
                crate::steady_state::with_seeds(
                    &model.with_transform_masked_definitions(&masked),
                    time,
                    width,
                    || model.joint_seeds_masked_first_order(eta, &masked),
                    |time| model.joint_initial_state_masked_first_order(eta, &masked, time),
                )
            },
            |group| {
                let masked = masked_eta_indices_for_group(&model.iov_lumped, group);
                dose_events::styles::masked_first_order(model, eta, &masked)
            },
        )?
    };
    Ok(rows
        .into_iter()
        .map(|(prediction, value)| crate::PredictionSensitivity {
            prediction,
            fixed_log_derivatives: value.derivatives[..p].to_vec(),
            eta_derivatives: value.derivatives[p..].to_vec(),
        })
        .collect())
}

/// First-order-only `fixed_log`/eta sensitivities for a model with one or more `iov_lumped`
/// declarations (issue #183 round 3): the masked-eta analogue of
/// `crate::simulate_subject_with_sensitivities`, needed so `mantra-information`'s
/// `expected_fim_eta_zero` (and therefore `mantra fit`'s default `rtr` optimizer and the
/// `ExpectedBlockProductInformation` uncertainty metric) can reach an `iov_lumped` model.
/// `crate::simulate_subject_with_sensitivities` itself stays permanently guarded — matching the
/// kappa/Pi occasion path's own first-order-only limits — so this is a repack of
/// [`simulate_subject_with_iov_lumped_joint_second_order_sensitivities`]'s already-masked,
/// already-oracle-tested `[fixed_log; eta]`-ordered gradient rather than new derivative-contract
/// code: no additional masking logic, just splitting the joint gradient at `p` and discarding the
/// Hessian.
pub fn simulate_subject_with_iov_lumped_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<crate::PredictionSensitivity>> {
    let p = model.fixed_parameter_ids.len();
    Ok(
        simulate_subject_with_iov_lumped_joint_second_order_sensitivities(model, subject, eta)?
            .into_iter()
            .map(|sensitivity| crate::PredictionSensitivity {
                prediction: sensitivity.prediction,
                fixed_log_derivatives: sensitivity.gradient[..p].to_vec(),
                eta_derivatives: sensitivity.gradient[p..].to_vec(),
            })
            .collect(),
    )
}

/// Exact `HigherOrderDual` (through `max_order`, honoring `policy`'s slot grading and an optional
/// trailing `fixed_direction` column) of every prediction for a model with one or more
/// `iov_lumped` declarations (issue #183 round 2): the masked-eta analogue of
/// `crate::simulate_subject_with_joint_derivatives_through_order_directed`, sharing
/// [`iov_lumped_forward`]'s generic per-segment core. `fixed_direction` passes through unchanged
/// (masking only ever touches the eta block), so this one function transparently covers the
/// Hessian-vector-product case too — mirroring exactly how the plain (non-`iov_lumped`) path's
/// `conditional_nll_joint_hessian_vector_jet` reuses its own `_directed` sibling.
pub fn simulate_subject_with_iov_lumped_joint_derivatives_through_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    max_order: u8,
    policy: GradingPolicy,
    fixed_direction: Option<&[f64]>,
) -> Result<Vec<PredictionJointHigherOrderSensitivity>> {
    if eta.len() != model.eta_dimension() {
        return Err(MantraError::Validation(format!(
            "eta dimension {} does not match model dimension {}",
            eta.len(),
            model.eta_dimension()
        )));
    }
    let seeding = JointJetSeeding {
        policy,
        fixed_direction,
        max_order,
    };
    if kernel_loops::covers(model) {
        return Ok(closed_form_higher_order(model, subject, eta, &seeding)?
            .into_iter()
            .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity { prediction, dual })
            .collect());
    }
    let truncate = |dual: HigherOrderDual| {
        if max_order == 3 {
            dual.truncate_to_third_order()
        } else {
            dual
        }
    };
    Ok(iov_lumped_forward(
        model,
        subject,
        |group, model| {
            let masked = masked_eta_indices_for_group(&model.iov_lumped, group);
            let individual =
                model.joint_higher_order_individual_values_seeded_masked(eta, &seeding, &masked)?;
            Ok((
                truncate(individual.clearance),
                truncate(individual.volume),
                individual.absorption_rate.map(truncate),
            ))
        },
        |group, time| {
            if model.initial_state.is_empty() && time.steady_state.is_none() {
                return Ok(Vec::new());
            }
            let masked = masked_eta_indices_for_group(&model.iov_lumped, group);
            let (fixed, random) = model.joint_higher_order_seeds_masked(eta, &seeding, &masked)?;
            let dimension = model.fixed_parameter_ids.len()
                + model.eta_ids.len()
                + usize::from(fixed_direction.is_some());
            let amounts = crate::steady_state::linear_baseline(
                &model.with_transform_masked_definitions(&masked),
                &fixed,
                &random,
                dimension,
                time,
            )?;
            Ok(amounts
                .into_iter()
                .map(|amount| amount.map(&truncate))
                .collect())
        },
        |group| {
            let masked = masked_eta_indices_for_group(&model.iov_lumped, group);
            dose_events::styles::masked_higher_order(model, eta, &masked, &seeding)
        },
    )?
    .into_iter()
    .map(|(prediction, dual)| PredictionJointHigherOrderSensitivity { prediction, dual })
    .collect())
}

// ---------------------------------------------------------------------------------------------
// Closed-form kernels beyond the one-compartment analytical one (issue #100): Michaelis-Menten,
// zero-order elimination, `mammillary_linear` (direct and depot dosing) and `matrix_exponential`
// run their own forward loop under the lumped schedule, reseeding at every group boundary with
// the masked seeds of the incoming group. One loop serves every derivative order; only the seeds
// differ (`crate::occasion_kernel_loops`).
// ---------------------------------------------------------------------------------------------

use crate::carrier::{
    lower_dose_context, lower_initial, run_second_order, CarrierChoice, SecondOrderCarrier,
    SecondOrderPass, SecondOrderPrediction,
};
use crate::occasion_kernel_loops::{self as kernel_loops, LumpedSeeder};
use mantra_model::SecondOrderDual;
use std::rc::Rc;

/// `eta` with every other declaration's group masked to zero for `group`.
fn masked_eta_for_group(model: &ExecutableModelPlan, eta: &[f64], group: usize) -> Vec<f64> {
    let mut masked = eta.to_vec();
    for decl in &model.iov_lumped {
        masked = masked_eta_for_segment(&masked, decl, group);
    }
    masked
}

/// The masked-index sets and transform-masked plans of each of `groups` groups.
#[allow(clippy::type_complexity)]
fn group_masks(
    model: &ExecutableModelPlan,
    groups: usize,
) -> (Rc<Vec<Vec<usize>>>, Vec<ExecutableModelPlan>) {
    let indices: Vec<Vec<usize>> = (0..groups)
        .map(|g| masked_eta_indices_for_group(&model.iov_lumped, g))
        .collect();
    let plans = indices
        .iter()
        .map(|masked| model.with_transform_masked_definitions(masked).into_owned())
        .collect();
    (Rc::new(indices), plans)
}

fn closed_form_value(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    probes: Option<&mut Vec<crate::derived_metrics::probe::TrajectoryPoint>>,
) -> Result<Vec<(Prediction, mantra_model::ForwardValue)>> {
    kernel_loops::run_lumped(
        model,
        subject,
        |groups| {
            let (indices, plans) = group_masks(model, groups);
            let (a, b, c) = (indices.clone(), indices.clone(), indices);
            Ok(LumpedSeeder {
                plans,
                maps: Box::new(move |g| model.seeds_masked_value(eta, &a[g])),
                baseline: Box::new(move |g, time| {
                    crate::steady_state::with_seeds(
                        &model.with_transform_masked_definitions(&b[g]),
                        time,
                        0,
                        || model.seeds_masked_value(&masked_eta_for_group(model, eta, g), &b[g]),
                        |time| {
                            model.initial_state_masked_value(
                                &masked_eta_for_group(model, eta, g),
                                &b[g],
                                time,
                            )
                        },
                    )
                }),
                context: Box::new(move |g| dose_events::styles::masked_value(model, eta, &c[g])),
                zero: mantra_model::ForwardValue::constant(0.0, 0),
            })
        },
        probes,
    )
}

/// The masked second-order seeder of a closed-form kernel's lumped pass; `joint` selects the
/// `[fixed_log; eta]` coordinate over the eta-only one.
fn closed_form_second_order_seeder<'a>(
    model: &'a ExecutableModelPlan,
    eta: &'a [f64],
    joint: bool,
    groups: usize,
) -> Result<LumpedSeeder<'a, SecondOrderDual>> {
    let width = usize::from(joint) * model.fixed_parameter_ids.len() + model.eta_ids.len();
    let (indices, plans) = group_masks(model, groups);
    let (a, b, c) = (indices.clone(), indices.clone(), indices);
    Ok(LumpedSeeder {
        plans,
        maps: Box::new(move |g| {
            if joint {
                model.joint_seeds_masked_second_order(eta, &a[g])
            } else {
                model.seeds_masked_second_order(eta, &a[g])
            }
        }),
        baseline: Box::new(move |g, time| {
            if joint {
                crate::steady_state::with_seeds(
                    &model.with_transform_masked_definitions(&b[g]),
                    time,
                    width,
                    || model.joint_seeds_masked_second_order(eta, &b[g]),
                    |time| model.joint_initial_state_masked_second_order(eta, &b[g], time),
                )
            } else {
                crate::steady_state::with_seeds(
                    &model.with_transform_masked_definitions(&b[g]),
                    time,
                    width,
                    || model.seeds_masked_second_order(eta, &b[g]),
                    |time| model.initial_state_masked_second_order(eta, &b[g], time),
                )
            }
        }),
        context: Box::new(move |g| {
            dose_events::styles::masked_second_order(model, eta, &c[g], joint)
        }),
        zero: SecondOrderDual::constant(0.0, width),
    })
}

fn closed_form_higher_order(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    seeding: &JointJetSeeding<'_>,
) -> Result<Vec<(Prediction, HigherOrderDual)>> {
    let p = model.fixed_parameter_ids.len();
    let dimension = p + model.eta_ids.len() + usize::from(seeding.fixed_direction.is_some());
    let max_order = seeding.max_order;
    let truncate = move |dual: HigherOrderDual| {
        if max_order == 3 {
            dual.truncate_to_third_order()
        } else {
            dual
        }
    };
    kernel_loops::run_lumped(
        model,
        subject,
        |groups| {
            let (indices, plans) = group_masks(model, groups);
            let (a, b, c) = (indices.clone(), indices.clone(), indices);
            Ok(LumpedSeeder {
                plans,
                maps: Box::new(move |g| {
                    let (mut fixed, mut random) =
                        model.joint_higher_order_seeds_masked(eta, seeding, &a[g])?;
                    for value in fixed.values_mut().chain(random.values_mut()) {
                        *value = truncate(value.clone());
                    }
                    model.extend_fixed_with_covariates(&mut fixed);
                    Ok((fixed, random))
                }),
                baseline: Box::new(move |g, time| {
                    if model.initial_state.is_empty() && time.steady_state.is_none() {
                        return Ok(Vec::new());
                    }
                    let (fixed, random) =
                        model.joint_higher_order_seeds_masked(eta, seeding, &b[g])?;
                    let amounts = crate::steady_state::linear_baseline(
                        &model.with_transform_masked_definitions(&b[g]),
                        &fixed,
                        &random,
                        dimension,
                        time,
                    )?;
                    Ok(amounts
                        .into_iter()
                        .map(|amount| amount.map(truncate))
                        .collect())
                }),
                context: Box::new(move |g| {
                    dose_events::styles::masked_higher_order(model, eta, &c[g], seeding)
                }),
                zero: HigherOrderDual::constant_through_order_graded(
                    0.0,
                    dimension,
                    max_order,
                    p,
                    seeding.policy,
                ),
            })
        },
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::DoseAdministration;
    use mantra_model::{
        AdministrationRoute, Endpoint, Expression, IndividualParameter, IovLumpedDeclaration,
        ObservationLikelihood, OccasionSharing, OccasionTrigger, ParameterDomain, ParameterRole,
        PopulationParameter, PreBoundaryPolicy, PredictionSource, RandomEffectBlock,
        RandomEffectTransform, RandomEffectTransformDeclaration, ScientificModel, SemanticId,
        StructuralComponent,
    };
    use mantra_types::math;
    use mantra_types::{SubjectId, Unit};

    fn every_dose_rule() -> mantra_model::OccasionRule {
        mantra_model::OccasionRule {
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

    fn fixed(id: &str) -> Expression {
        Expression::Fixed {
            id: SemanticId(id.into()),
        }
    }

    fn random(id: &str) -> Expression {
        Expression::RandomEffect {
            id: SemanticId(id.into()),
        }
    }

    /// Three occasion-group etas summed in the individual-parameter JSON (the same known-unsound
    /// shape `fixtures/one_compartment_oral_iov_same.model.json` illustrates) — correctness here
    /// comes entirely from `simulate_subject_with_iov_lumped`'s masking, not the expression text.
    fn test_model() -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            iov_lumped: vec![IovLumpedDeclaration {
                id: SemanticId("CL_IOV".into()),
                parameter: SemanticId("CL_i".into()),
                rule: every_dose_rule(),
                max_groups: 3,
                group_etas: vec![
                    SemanticId("ETA_CL_OCC1".into()),
                    SemanticId("ETA_CL_OCC2".into()),
                    SemanticId("ETA_CL_OCC3".into()),
                ],
            }],
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("iov_lumped_test".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 5.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 50.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("sigma_add".into()),
                    value: 0.5,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: SemanticId("OMEGA".into()),
                effects: vec![
                    SemanticId("ETA_V".into()),
                    SemanticId("ETA_CL_OCC1".into()),
                    SemanticId("ETA_CL_OCC2".into()),
                    SemanticId("ETA_CL_OCC3".into()),
                ],
                covariance: vec![
                    vec![0.04, 0.00, 0.00, 0.00],
                    vec![0.00, 0.02, 0.00, 0.00],
                    vec![0.00, 0.00, 0.02, 0.00],
                    vec![0.00, 0.00, 0.00, 0.02],
                ],
                level: Default::default(),
                same: Vec::new(),
                covariance_cholesky: None,
                structure: Some(mantra_model::CovarianceStructure::BlockDiagonal {
                    blocks: ["ETA_V", "ETA_CL_OCC1", "ETA_CL_OCC2", "ETA_CL_OCC3"]
                        .map(|id| vec![SemanticId(id.into())])
                        .to_vec(),
                }),
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            fixed("CL"),
                            Expression::Exp {
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        random("ETA_CL_OCC1"),
                                        random("ETA_CL_OCC2"),
                                        random("ETA_CL_OCC3"),
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            fixed("V"),
                            Expression::Exp {
                                arg: Box::new(random("ETA_V")),
                            },
                        ],
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("sigma_add".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    fn dose(time: f64, source_row: usize) -> mantra_data::EventRecord {
        mantra_data::EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row,
            event: mantra_data::EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        }
    }

    fn observation(time: f64, source_row: usize) -> mantra_data::EventRecord {
        mantra_data::EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row,
            event: mantra_data::EventKind::Observation { value: 0.0 },
        }
    }

    /// Three IV bolus doses ten hours apart, each triggering its own occasion under
    /// `every_dose_rule()`'s "every dose is a new occasion" trigger, with one observation well
    /// inside each occasion's own window.
    fn subject_three_occasions() -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                dose(0.0, 0),
                observation(5.0, 1),
                dose(10.0, 2),
                observation(15.0, 3),
                dose(20.0, 4),
                observation(25.0, 5),
            ],
        }
    }

    /// As `test_model`, but `ETA_CL_OCC1` carries a declared SHASH transform with a nonzero
    /// `epsilon` (issue #110): `sinh(epsilon/delta) = sinh(0.3/1.2) != 0`, so this model is only a
    /// meaningful test of "transform-masked-to-zero" if predictions for occasion segments where
    /// OCC1 is *inactive* come out bit-identical to `test_model`'s own — any leak of that nonzero
    /// constant into another segment would show up as a discrepancy.
    fn test_model_with_shash_on_occ1() -> ExecutableModelPlan {
        let mut model = test_model().model.clone();
        model.parameters.push(PopulationParameter {
            id: SemanticId("ETA_CL_OCC1_EPSILON".into()),
            value: 0.3,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        });
        model.parameters.push(PopulationParameter {
            id: SemanticId("ETA_CL_OCC1_DELTA".into()),
            value: 1.2,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
        model.random_effect_transforms = vec![RandomEffectTransformDeclaration {
            id: SemanticId("ETA_CL_OCC1_SHASH".into()),
            effect: SemanticId("ETA_CL_OCC1".into()),
            transform: RandomEffectTransform::Shash {
                epsilon: SemanticId("ETA_CL_OCC1_EPSILON".into()),
                delta: SemanticId("ETA_CL_OCC1_DELTA".into()),
                mu: None,
                sigma: None,
            },
        }];
        model.compile().unwrap()
    }

    /// SHASH (`epsilon`, `delta`) shape parameters shared by every transform declared below.
    fn add_shared_shash_shape(model: &mut ScientificModel, epsilon: f64, delta: f64) {
        model.parameters.push(PopulationParameter {
            id: SemanticId("SHARED_EPSILON".into()),
            value: epsilon,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        });
        model.parameters.push(PopulationParameter {
            id: SemanticId("SHARED_DELTA".into()),
            value: delta,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
    }

    fn shared_shash(id: &str, effect: &str) -> RandomEffectTransformDeclaration {
        RandomEffectTransformDeclaration {
            id: SemanticId(id.into()),
            effect: SemanticId(effect.into()),
            transform: RandomEffectTransform::Shash {
                epsilon: SemanticId("SHARED_EPSILON".into()),
                delta: SemanticId("SHARED_DELTA".into()),
                mu: None,
                sigma: None,
            },
        }
    }

    /// Issue #191: the same scientific model written as `iov_lumped` (one subject-level eta per
    /// occasion group, `CL_i = CL exp(sum of masked group etas)`) and as an occasion-level kappa
    /// block, each with the same SHASH (nonzero `epsilon`, so `T(0) != 0`) on the occasion effect.
    /// At matching raw latents the two representations must predict identically: a kappa
    /// transform that were dropped, applied to the wrong leaf, or left unmasked/unshared across
    /// occasions would break the match, and so would the lumped path's transform-masked-to-zero.
    #[test]
    fn a_transformed_kappa_predicts_like_the_same_transform_on_iov_lumped_group_etas() {
        use crate::occasion_execution::simulate_subject_occasion_aware;
        use crate::occasions::build_subject_schedule;
        use mantra_model::{RandomEffectBlock, RandomEffectLevel};

        let (epsilon, delta) = (0.45, 1.3);
        let mut lumped = test_model().model.clone();
        add_shared_shash_shape(&mut lumped, epsilon, delta);
        lumped.random_effect_transforms = vec![
            shared_shash("T1", "ETA_CL_OCC1"),
            shared_shash("T2", "ETA_CL_OCC2"),
            shared_shash("T3", "ETA_CL_OCC3"),
        ];
        let lumped = lumped.compile().unwrap();

        let mut occasion = test_model().model.clone();
        add_shared_shash_shape(&mut occasion, epsilon, delta);
        occasion.iov_lumped = Vec::new();
        occasion.random_effects = vec![
            RandomEffectBlock {
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_V".into())],
                covariance: vec![vec![0.04]],
                level: Default::default(),
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
            RandomEffectBlock {
                id: SemanticId("PI".into()),
                effects: vec![SemanticId("KAPPA_CL".into())],
                covariance: vec![vec![0.02]],
                level: RandomEffectLevel::Occasion(every_dose_rule()),
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
        ];
        occasion.individual_parameters[0].expression = Expression::Multiply {
            args: vec![
                fixed("CL"),
                Expression::Exp {
                    arg: Box::new(random("KAPPA_CL")),
                },
            ],
        };
        occasion.random_effect_transforms = vec![shared_shash("T", "KAPPA_CL")];
        let occasion = occasion.compile().unwrap();

        let subject = subject_three_occasions();
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        assert_eq!(schedule.group_count(), 3);
        // Raw latent [ETA_V, z_occ1, z_occ2, z_occ3] means the same thing in both layouts.
        let latent = [0.10, 0.30, -0.40, 0.15];
        let from_lumped = simulate_subject_with_iov_lumped(&lumped, &subject, &latent).unwrap();
        let from_occasion = simulate_subject_occasion_aware(
            &occasion,
            &subject,
            &schedule,
            &latent,
            Default::default(),
        )
        .unwrap();
        assert_eq!(from_lumped.len(), from_occasion.len());
        for (a, b) in from_lumped.iter().zip(&from_occasion) {
            assert!(
                (a.prediction - b.prediction).abs() <= 1e-12 * a.prediction.abs().max(1.0),
                "t={}: lumped {} vs occasion {}",
                a.time,
                a.prediction,
                b.prediction
            );
        }
        // The transform is not inert: without it the same latent predicts differently.
        let mut untransformed = occasion.model.clone();
        untransformed.random_effect_transforms = Vec::new();
        let untransformed = untransformed.compile().unwrap();
        let plain = simulate_subject_occasion_aware(
            &untransformed,
            &subject,
            &schedule,
            &latent,
            Default::default(),
        )
        .unwrap();
        assert!(from_occasion
            .iter()
            .zip(&plain)
            .any(|(a, b)| (a.prediction - b.prediction).abs() > 1e-3 * a.prediction.abs()));
    }

    /// Issue #110: `simulate_subject_with_iov_lumped`'s own per-segment closure computes
    /// `masked_eta_indices_for_group` and feeds it to `with_transform_masked_definitions` before
    /// evaluating `individual_values` — this exercises that exact wiring directly (not full
    /// multi-occasion trajectory predictions, which are a poor comparison here: occasion 1's own
    /// clearance genuinely differs between `test_model` and `test_model_with_shash_on_occ1`
    /// because OCC1 *is* active there, so the drug amount carried into later occasions'
    /// compartment state legitimately differs too — a full-trajectory prediction diff would
    /// reflect that correct occasion-1 difference, not a masking bug, and couldn't distinguish
    /// the two). Isolating the masked `CL_i` computation for occasion 2 (OCC1 inactive) sidesteps
    /// that confound entirely: with a nonzero `epsilon=0.3` (`sinh(0.3/1.2) != 0`), a masking bug
    /// that merely zeroes the raw leaf and lets it flow through the transform would show up
    /// directly as `CL_i` differing from the plain (untransformed) model's, even though both
    /// models share the identical *active* eta for OCC2.
    #[test]
    fn simulate_subject_with_iov_lumped_masks_a_nonzero_at_origin_transform_to_exactly_zero() {
        let plain = test_model();
        let transformed = test_model_with_shash_on_occ1();
        let eta = [0.0, 0.3, -0.4, 0.1];
        let active_group = 1; // OCC2 active, OCC1/OCC3 masked.
        let masked_eta = {
            let mut masked = eta.to_vec();
            for decl in &transformed.iov_lumped {
                masked = masked_eta_for_segment(&masked, decl, active_group);
            }
            masked
        };
        let masked_indices = masked_eta_indices_for_group(&transformed.iov_lumped, active_group);
        let plain_clearance = plain.individual_values(&masked_eta).unwrap().clearance;
        let transformed_clearance = transformed
            .with_transform_masked_definitions(&masked_indices)
            .individual_values(&masked_eta)
            .unwrap()
            .clearance;
        assert_eq!(
            plain_clearance, transformed_clearance,
            "OCC1's declared transform (nonzero epsilon) must contribute exactly zero to CL_i \
when OCC1 is the masked/inactive group, not sinh(epsilon/delta)"
        );
    }

    #[test]
    fn masked_eta_for_segment_zeroes_every_inactive_group_and_leaves_everything_else() {
        let decl = CompiledIovLumped {
            id: SemanticId("CL_IOV".into()),
            parameter: SemanticId("CL_i".into()),
            rule: every_dose_rule(),
            max_groups: 3,
            eta_indices: vec![1, 2, 3],
        };
        let eta = [9.0, 0.1, 0.2, 0.3];
        assert_eq!(
            masked_eta_for_segment(&eta, &decl, 0),
            vec![9.0, 0.1, 0.0, 0.0]
        );
        assert_eq!(
            masked_eta_for_segment(&eta, &decl, 1),
            vec![9.0, 0.0, 0.2, 0.0]
        );
        assert_eq!(
            masked_eta_for_segment(&eta, &decl, 2),
            vec![9.0, 0.0, 0.0, 0.3]
        );
    }

    /// Issue #183 round 2, Phase 1: `crate::simulate_subject` now dispatches `iov_lumped` models
    /// to `simulate_subject_with_iov_lumped` (round 1 had it reject instead, since it was never
    /// wired into any production entry point) — this is what unblocks plain `conditional_nll`'s
    /// own value-only line-search evaluation, which the Newton conditional-mode search behind
    /// `mantra fit`/`evaluate_subject`/`evaluate_population` calls directly. Bit-identical to
    /// `simulate_subject_with_iov_lumped`'s own output, since it's the exact same masking logic.
    #[test]
    fn plain_simulate_subject_dispatches_an_iov_lumped_model_via_masked_evaluation() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.0, 0.3, -0.4, 0.1];
        let direct = simulate_subject_with_iov_lumped(&plan, &subject, &eta).unwrap();
        let via_simulate_subject = crate::simulate_subject(
            &plan,
            &subject,
            &eta,
            mantra_model::GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        assert_eq!(direct, via_simulate_subject);
    }

    #[test]
    fn resolve_iov_lumped_schedule_rejects_more_occasions_than_declared_max_groups() {
        let plan = test_model();
        let mut subject = subject_three_occasions();
        subject.events.push(dose(30.0, 6));
        subject.events.push(observation(35.0, 7));
        let error = resolve_iov_lumped_schedule(&plan.iov_lumped[0], &subject).unwrap_err();
        assert!(matches!(error, mantra_types::MantraError::Validation(_)));
    }

    #[test]
    fn resolve_iov_lumped_schedule_accepts_exactly_max_groups() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let schedule = resolve_iov_lumped_schedule(&plan.iov_lumped[0], &subject).unwrap();
        assert_eq!(schedule.group_count(), 3);
    }

    fn subject_one_occasion() -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("het1".into()),
            events: vec![dose(0.0, 0), observation(5.0, 1)],
        }
    }

    fn subject_two_occasions() -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("het2".into()),
            events: vec![
                dose(0.0, 0),
                observation(5.0, 1),
                dose(10.0, 2),
                observation(15.0, 3),
            ],
        }
    }

    /// RQ-b (issue #183 round 3): the fixed-`max_groups` overflow guard exercised against a
    /// *heterogeneous* population — subjects with fewer occasions than `max_groups`, exactly
    /// `max_groups`, and more than `max_groups` — rather than only the single hand-built subject
    /// `resolve_iov_lumped_schedule_rejects_more_occasions_than_declared_max_groups` uses in
    /// isolation. Each subject is evaluated independently (mirroring how every production entry
    /// point processes a `SegmentedPopulation` subject-by-subject), so this also confirms one
    /// subject's overflow doesn't corrupt or short-circuit another subject's own, unrelated,
    /// perfectly valid result.
    #[test]
    fn heterogeneous_occasion_counts_across_a_population_each_resolve_independently() {
        let plan = test_model();
        let eta = [0.0, 0.3, -0.4, 0.1];

        let one = subject_one_occasion();
        let two = subject_two_occasions();
        let exactly_max = subject_three_occasions();
        let mut over_max = subject_three_occasions();
        over_max.subject = SubjectId("het_over".into());
        over_max.events.push(dose(30.0, 6));
        over_max.events.push(observation(35.0, 7));

        assert_eq!(
            resolve_iov_lumped_schedule(&plan.iov_lumped[0], &one)
                .unwrap()
                .group_count(),
            1
        );
        assert_eq!(
            resolve_iov_lumped_schedule(&plan.iov_lumped[0], &two)
                .unwrap()
                .group_count(),
            2
        );
        assert_eq!(
            resolve_iov_lumped_schedule(&plan.iov_lumped[0], &exactly_max)
                .unwrap()
                .group_count(),
            3
        );
        let error = resolve_iov_lumped_schedule(&plan.iov_lumped[0], &over_max).unwrap_err();
        assert!(matches!(error, mantra_types::MantraError::Validation(_)));

        // Every subject at or under `max_groups` also simulates successfully, and the one over
        // it fails the same way through the full forward-simulation entry point, not just the
        // lower-level schedule resolution — confirming the overflow guard is reached however the
        // population path is driven.
        assert!(simulate_subject_with_iov_lumped(&plan, &one, &eta).is_ok());
        assert!(simulate_subject_with_iov_lumped(&plan, &two, &eta).is_ok());
        assert!(simulate_subject_with_iov_lumped(&plan, &exactly_max, &eta).is_ok());
        assert!(matches!(
            simulate_subject_with_iov_lumped(&plan, &over_max, &eta).unwrap_err(),
            mantra_types::MantraError::Validation(_)
        ));
    }

    #[test]
    fn simulate_subject_with_iov_lumped_isolates_each_occasion_group_to_its_own_window() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let baseline = [0.0, 0.0, 0.0, 0.0];
        let mut perturbed = baseline;
        perturbed[2] = 0.8; // ETA_CL_OCC2 only

        let baseline_predictions =
            simulate_subject_with_iov_lumped(&plan, &subject, &baseline).unwrap();
        let perturbed_predictions =
            simulate_subject_with_iov_lumped(&plan, &subject, &perturbed).unwrap();
        assert_eq!(baseline_predictions.len(), 3);
        assert_eq!(perturbed_predictions.len(), 3);

        // Causal invariance: occasion 1's observation (t=5) is strictly before occasion 2's dose
        // (t=10), so changing occasion 2's eta must not move it at all — masking, not the known-
        // unsound "sum everything" pattern, is what's driving the result.
        assert_eq!(
            baseline_predictions[0].prediction, perturbed_predictions[0].prediction,
            "occasion 1's prediction must be invariant to occasion 2's eta"
        );
        // Occasion 2's own observation (t=15) must move, since ETA_CL_OCC2 is now active there.
        assert_ne!(
            baseline_predictions[1].prediction, perturbed_predictions[1].prediction,
            "occasion 2's prediction must reflect occasion 2's own eta"
        );
    }

    #[test]
    fn simulate_subject_with_iov_lumped_matches_a_closed_form_multi_occasion_superposition_oracle()
    {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.0, 0.3, -0.4, 0.1];
        let predictions = simulate_subject_with_iov_lumped(&plan, &subject, &eta).unwrap();
        assert_eq!(predictions.len(), 3);

        // Independent closed-form oracle: a piecewise-constant-elimination-rate one-compartment
        // IV bolus superposition, hand-derived from the fixture's own dose/observation schedule
        // (doses of 100 at t=0/10/20, observations at t=5/15/25, elimination rate switching to
        // the newly-dosed occasion's own clearance at each dose) rather than reusing any of
        // `simulate_subject_with_iov_lumped`'s own machinery.
        let v = 50.0_f64 * math::exp(eta[0]);
        let k = [
            5.0 * math::exp(eta[1]) / v,
            5.0 * math::exp(eta[2]) / v,
            5.0 * math::exp(eta[3]) / v,
        ];
        let mut central = 100.0_f64; // t=0 dose, occasion 0 active
        let expected_t5 = central * math::exp(-k[0] * 5.0) / v;
        central *= math::exp(-k[0] * 10.0); // decay 0 -> 10 (t=5 is a read, not a state mutation)
        central += 100.0; // t=10 dose, occasion 1 now active
        let expected_t15 = central * math::exp(-k[1] * 5.0) / v;
        central *= math::exp(-k[1] * 10.0); // decay 10 -> 20
        central += 100.0; // t=20 dose, occasion 2 now active
        let expected_t25 = central * math::exp(-k[2] * 5.0) / v;

        for (prediction, expected) in
            predictions
                .iter()
                .zip([expected_t5, expected_t15, expected_t25])
        {
            assert!(
                (prediction.prediction - expected).abs() < 1e-9,
                "prediction {} does not match closed-form oracle {}",
                prediction.prediction,
                expected
            );
        }
    }

    /// Issue #183 round 2, Phase 1, correctness check 1: the sensitivity function's own values
    /// must exactly match `simulate_subject_with_iov_lumped`'s already-oracle-validated plain
    /// output — catches "forgot to seed the derivative path" bugs that a gradient/Hessian check
    /// alone would not.
    #[test]
    fn iov_lumped_second_order_sensitivities_value_matches_plain_forward_simulation() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.0, 0.3, -0.4, 0.1];
        let plain = simulate_subject_with_iov_lumped(&plan, &subject, &eta).unwrap();
        let sensitivities =
            simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &subject, &eta)
                .unwrap();
        assert_eq!(plain.len(), sensitivities.len());
        for (p, s) in plain.iter().zip(&sensitivities) {
            assert_eq!(p.prediction, s.prediction.prediction);
        }
    }

    /// Issue #183 round 2, Phase 1, correctness check 2: at every record, every occasion group
    /// that has **never yet been active** (a strictly future group relative to the record's own
    /// occasion) must have exactly zero gradient and zero Hessian row/column. This is narrower
    /// than "every currently-masked index is zero": a *past* active group's eta legitimately
    /// keeps a nonzero derivative at a later record through carried-over state (exactly the
    /// causal carry-over `iov_lumped_second_order_sensitivities_causal_invariance` checks), so
    /// only a group that has contributed nothing so far can be asserted exactly zero — the direct
    /// guard against the plausible wrong implementation (masking the *value* fed in but not the
    /// *derivative*, which a summed expression like `CL*exp(eta1+eta2+eta3)` would still show as
    /// nonzero even when evaluated at eta=0).
    #[test]
    fn iov_lumped_second_order_sensitivities_zero_future_group_gradient_and_hessian() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.05, 0.3, -0.4, 0.1];
        let sensitivities =
            simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &subject, &eta)
                .unwrap();
        // Occasion groups active at record 0/1/2 are 0/1/2 (ETA_CL_OCC1/2/3 at indices 1/2/3).
        // The strictly-future groups relative to each record are the ones with a higher index
        // than the record's own active group.
        let future_indices_by_record = [vec![2, 3], vec![3], vec![]];
        for (sensitivity, future) in sensitivities.iter().zip(future_indices_by_record) {
            for &index in &future {
                assert_eq!(
                    sensitivity.eta_gradient[index], 0.0,
                    "never-yet-active index {index} must have zero gradient"
                );
                for other in 0..4 {
                    assert_eq!(
                        sensitivity.eta_hessian[index][other], 0.0,
                        "never-yet-active index {index} must have zero Hessian row (col {other})"
                    );
                    assert_eq!(
                        sensitivity.eta_hessian[other][index], 0.0,
                        "never-yet-active index {index} must have zero Hessian column (row {other})"
                    );
                }
            }
        }
    }

    /// Issue #183 round 2, Phase 1, correctness check 3: closed-form oracle for the *first*
    /// occasion's prediction (t=5), hand-differentiated from the same independent superposition
    /// formula `simulate_subject_with_iov_lumped_matches_a_closed_form_multi_occasion_superposition_oracle`
    /// uses. `pred1 = 2*exp(u)` with `u = -5*k0 - eta_v` and `k0 = 0.1*exp(eta_1 - eta_v)`
    /// (`eta_v = eta[0]`, `eta_1 = eta[1]`) is tractable to differentiate fully by hand — the real
    /// bar this project's testing philosophy asks for, not just a finite-difference sweep.
    /// Occasion 1's prediction has zero dependence on `eta_2`/`eta_3` by construction (causal
    /// invariance), so this also pins the masked-zero property analytically, not just structurally.
    #[test]
    fn iov_lumped_second_order_sensitivities_first_occasion_matches_hand_derived_closed_form() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.05, 0.3, -0.4, 0.1];
        let sensitivities =
            simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &subject, &eta)
                .unwrap();
        let first = &sensitivities[0];

        let eta_v = eta[0];
        let eta_1 = eta[1];
        let k0 = 0.1 * math::exp(eta_1 - eta_v);
        let pred1 = 2.0 * math::exp(-5.0 * k0 - eta_v);
        assert!((first.prediction.prediction - pred1).abs() < 1e-9);

        let d_pred_d_eta1 = pred1 * (-5.0 * k0);
        let d_pred_d_etav = pred1 * (5.0 * k0 - 1.0);
        let d2_pred_d_eta1_eta1 = pred1 * k0 * (25.0 * k0 - 5.0);
        let d2_pred_d_etav_etav = pred1 * ((5.0 * k0 - 1.0).powi(2) - 5.0 * k0);
        let d2_pred_d_eta1_etav = pred1 * k0 * (10.0 - 25.0 * k0);

        let tol = 1e-9;
        assert!((first.eta_gradient[0] - d_pred_d_etav).abs() < tol);
        assert!((first.eta_gradient[1] - d_pred_d_eta1).abs() < tol);
        assert_eq!(first.eta_gradient[2], 0.0);
        assert_eq!(first.eta_gradient[3], 0.0);

        assert!((first.eta_hessian[0][0] - d2_pred_d_etav_etav).abs() < tol);
        assert!((first.eta_hessian[1][1] - d2_pred_d_eta1_eta1).abs() < tol);
        assert!((first.eta_hessian[0][1] - d2_pred_d_eta1_etav).abs() < tol);
        assert!((first.eta_hessian[1][0] - d2_pred_d_eta1_etav).abs() < tol);
    }

    /// Issue #183 round 2, Phase 1, correctness check 4: an independent central-finite-difference
    /// cross-check of every prediction's full gradient and Hessian against
    /// `simulate_subject_with_iov_lumped`'s plain value output (not the sensitivity code itself,
    /// keeping the reference independent). Necessary but not sufficient on its own — the
    /// hand-derived closed form above is the real bar — but this covers occasions 2 and 3, which
    /// are too algebraically tedious to differentiate fully by hand.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn iov_lumped_second_order_sensitivities_match_independent_finite_differences() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.05, 0.3, -0.4, 0.1];
        let h = 1e-5;

        let value_at = |eta: &[f64], record: usize| -> f64 {
            simulate_subject_with_iov_lumped(&plan, &subject, eta).unwrap()[record].prediction
        };

        let sensitivities =
            simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &subject, &eta)
                .unwrap();

        for record in 0..sensitivities.len() {
            let mut fd_gradient = [0.0; 4];
            for i in 0..4 {
                let mut up = eta;
                up[i] += h;
                let mut down = eta;
                down[i] -= h;
                fd_gradient[i] = (value_at(&up, record) - value_at(&down, record)) / (2.0 * h);
            }
            for i in 0..4 {
                assert!(
                    (sensitivities[record].eta_gradient[i] - fd_gradient[i]).abs() < 1e-4,
                    "record {record} gradient[{i}]: analytic {} vs fd {}",
                    sensitivities[record].eta_gradient[i],
                    fd_gradient[i]
                );
            }

            let mut fd_hessian = [[0.0; 4]; 4];
            for i in 0..4 {
                for j in 0..4 {
                    if i == j {
                        let mut up = eta;
                        up[i] += h;
                        let mut down = eta;
                        down[i] -= h;
                        let base = value_at(&eta, record);
                        fd_hessian[i][j] = (value_at(&up, record) - 2.0 * base
                            + value_at(&down, record))
                            / (h * h);
                    } else {
                        let mut pp = eta;
                        pp[i] += h;
                        pp[j] += h;
                        let mut pm = eta;
                        pm[i] += h;
                        pm[j] -= h;
                        let mut mp = eta;
                        mp[i] -= h;
                        mp[j] += h;
                        let mut mm = eta;
                        mm[i] -= h;
                        mm[j] -= h;
                        fd_hessian[i][j] =
                            (value_at(&pp, record) - value_at(&pm, record) - value_at(&mp, record)
                                + value_at(&mm, record))
                                / (4.0 * h * h);
                    }
                }
            }
            for i in 0..4 {
                for j in 0..4 {
                    assert!(
                        (sensitivities[record].eta_hessian[i][j] - fd_hessian[i][j]).abs() < 1e-2,
                        "record {record} hessian[{i}][{j}]: analytic {} vs fd {}",
                        sensitivities[record].eta_hessian[i][j],
                        fd_hessian[i][j]
                    );
                }
            }
        }
    }

    /// Issue #183 round 2, Phase 1, correctness check 5: causal invariance carried to the
    /// derivative level (round 1's own value-level causal-invariance test, extended). Perturbing
    /// occasion 2's eta must leave occasion 1's gradient/Hessian row untouched for the
    /// pre-occasion-2 record, not just its value.
    #[test]
    fn iov_lumped_second_order_sensitivities_causal_invariance() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let baseline = [0.0, 0.0, 0.0, 0.0];
        let mut perturbed = baseline;
        perturbed[2] = 0.8; // ETA_CL_OCC2 only

        let baseline_sensitivities =
            simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &subject, &baseline)
                .unwrap();
        let perturbed_sensitivities = simulate_subject_with_iov_lumped_second_order_sensitivities(
            &plan, &subject, &perturbed,
        )
        .unwrap();

        assert_eq!(
            baseline_sensitivities[0].eta_gradient, perturbed_sensitivities[0].eta_gradient,
            "occasion 1's gradient must be invariant to occasion 2's eta"
        );
        assert_eq!(
            baseline_sensitivities[0].eta_hessian, perturbed_sensitivities[0].eta_hessian,
            "occasion 1's Hessian must be invariant to occasion 2's eta"
        );
        assert_ne!(
            baseline_sensitivities[1].eta_gradient, perturbed_sensitivities[1].eta_gradient,
            "occasion 2's gradient must reflect occasion 2's own eta"
        );
    }

    /// Issue #183 round 2, Phase 2, correctness check 1: the joint sensitivity function's own
    /// values must exactly match `simulate_subject_with_iov_lumped`'s plain output — the joint
    /// analogue of Phase 1's own value-consistency check.
    #[test]
    fn iov_lumped_joint_second_order_sensitivities_value_matches_plain_forward_simulation() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.0, 0.3, -0.4, 0.1];
        let plain = simulate_subject_with_iov_lumped(&plan, &subject, &eta).unwrap();
        let joint = simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
            &plan, &subject, &eta,
        )
        .unwrap();
        assert_eq!(plain.len(), joint.len());
        for (p, j) in plain.iter().zip(&joint) {
            assert_eq!(p.prediction, j.prediction.prediction);
        }
    }

    /// Issue #183 round 2, Phase 2, correctness check 2 (the key cross-order identity): the
    /// eta-eta block of the joint `[fixed_log; eta]` Hessian (and the eta slice of the joint
    /// gradient) must be algebraically identical to
    /// `simulate_subject_with_iov_lumped_second_order_sensitivities`'s own eta-only result — the
    /// masked-eta analogue of the plain path's own
    /// `joint_hessian_eta_eta_block_matches_conditional_nll_gradient_hessian` invariant.
    #[test]
    fn iov_lumped_joint_second_order_sensitivities_eta_block_matches_plain_second_order_sensitivities(
    ) {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.05, 0.3, -0.4, 0.1];
        let p = plan.fixed_parameter_ids.len();
        let q = plan.eta_dimension();

        let plain_sensitivities =
            simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &subject, &eta)
                .unwrap();
        let joint_sensitivities =
            simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
                &plan, &subject, &eta,
            )
            .unwrap();

        for (plain, joint) in plain_sensitivities.iter().zip(&joint_sensitivities) {
            for i in 0..q {
                assert!((plain.eta_gradient[i] - joint.gradient[p + i]).abs() < 1e-9);
                for j in 0..q {
                    assert!(
                        (plain.eta_hessian[i][j] - joint.hessian[p + i][p + j]).abs() < 1e-9,
                        "eta-eta block [{i}][{j}]: plain {} vs joint {}",
                        plain.eta_hessian[i][j],
                        joint.hessian[p + i][p + j]
                    );
                }
            }
        }
    }

    /// Issue #183 round 3 (the `rtr` gap): `simulate_subject_with_iov_lumped_sensitivities` is a
    /// pure repack of the already-oracle-tested joint second-order gradient (split at `p`,
    /// Hessian discarded) — no new masking logic — so its own correctness reduces exactly to this
    /// identity holding.
    #[test]
    fn iov_lumped_sensitivities_matches_joint_second_order_gradient_split_at_p() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.05, 0.3, -0.4, 0.1];
        let p = plan.fixed_parameter_ids.len();

        let sensitivities =
            simulate_subject_with_iov_lumped_sensitivities(&plan, &subject, &eta).unwrap();
        let joint_sensitivities =
            simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
                &plan, &subject, &eta,
            )
            .unwrap();

        assert_eq!(sensitivities.len(), joint_sensitivities.len());
        for (sensitivity, joint) in sensitivities.iter().zip(&joint_sensitivities) {
            assert_eq!(sensitivity.prediction, joint.prediction);
            assert_eq!(sensitivity.fixed_log_derivatives, joint.gradient[..p]);
            assert_eq!(sensitivity.eta_derivatives, joint.gradient[p..]);
        }
    }

    /// Issue #183 round 2, Phase 2, correctness check 3: the joint analogue of Phase 1's
    /// never-yet-active-group zero check, now over the eta slice of the joint gradient/Hessian.
    #[test]
    fn iov_lumped_joint_second_order_sensitivities_zero_future_group_gradient_and_hessian() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.05, 0.3, -0.4, 0.1];
        let p = plan.fixed_parameter_ids.len();
        let n = p + plan.eta_dimension();
        let sensitivities = simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
            &plan, &subject, &eta,
        )
        .unwrap();
        let future_indices_by_record = [vec![2, 3], vec![3], vec![]];
        for (sensitivity, future) in sensitivities.iter().zip(future_indices_by_record) {
            for local_index in future {
                let index = p + local_index;
                assert_eq!(sensitivity.gradient[index], 0.0);
                for other in 0..n {
                    assert_eq!(sensitivity.hessian[index][other], 0.0);
                    assert_eq!(sensitivity.hessian[other][index], 0.0);
                }
            }
        }
    }

    /// Issue #183 round 2, Phase 2, correctness check 4: causal invariance carried to the joint
    /// sensitivity function, mirroring Phase 1's own check.
    #[test]
    fn iov_lumped_joint_second_order_sensitivities_causal_invariance() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let baseline = [0.0, 0.0, 0.0, 0.0];
        let mut perturbed = baseline;
        perturbed[2] = 0.8; // ETA_CL_OCC2 only

        let baseline_sensitivities =
            simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
                &plan, &subject, &baseline,
            )
            .unwrap();
        let perturbed_sensitivities =
            simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
                &plan, &subject, &perturbed,
            )
            .unwrap();

        assert_eq!(
            baseline_sensitivities[0].gradient, perturbed_sensitivities[0].gradient,
            "occasion 1's joint gradient must be invariant to occasion 2's eta"
        );
        assert_eq!(
            baseline_sensitivities[0].hessian, perturbed_sensitivities[0].hessian,
            "occasion 1's joint Hessian must be invariant to occasion 2's eta"
        );
        assert_ne!(
            baseline_sensitivities[1].gradient, perturbed_sensitivities[1].gradient,
            "occasion 2's joint gradient must reflect occasion 2's own eta"
        );
    }

    /// Issue #183 round 2, Phase 3, correctness check 1: value consistency, the joint
    /// higher-order analogue of Phase 1/2's own checks.
    #[test]
    fn iov_lumped_joint_higher_order_sensitivities_value_matches_plain_forward_simulation() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.0, 0.3, -0.4, 0.1];
        let plain = simulate_subject_with_iov_lumped(&plan, &subject, &eta).unwrap();
        let higher = simulate_subject_with_iov_lumped_joint_derivatives_through_order(
            &plan,
            &subject,
            &eta,
            4,
            GradingPolicy::Dense,
            None,
        )
        .unwrap();
        assert_eq!(plain.len(), higher.len());
        for (p, h) in plain.iter().zip(&higher) {
            assert_eq!(p.prediction, h.prediction.prediction);
        }
    }

    /// Issue #183 round 2, Phase 3, correctness check 2 (cross-order identity): the eta-eta block
    /// of the joint higher-order dual's `d1`/`d2` (offset by `p` fixed effects) must be
    /// algebraically identical to
    /// `simulate_subject_with_iov_lumped_joint_second_order_sensitivities`'s own gradient/Hessian
    /// — the masked-eta analogue of the plain path's own
    /// `conditional_nll_joint_higher_order_derivatives_data_term_matches_joint_gradient_hessian_after_removing_eta_prior`
    /// precedent (here compared at the raw per-prediction dual level, before any eta-prior is
    /// ever added, so no prior-removal step is needed).
    #[test]
    fn iov_lumped_joint_higher_order_sensitivities_d1_d2_match_joint_second_order_sensitivities() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.05, 0.3, -0.4, 0.1];
        let p = plan.fixed_parameter_ids.len();
        let q = plan.eta_dimension();

        let joint_second_order = simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
            &plan, &subject, &eta,
        )
        .unwrap();
        let higher = simulate_subject_with_iov_lumped_joint_derivatives_through_order(
            &plan,
            &subject,
            &eta,
            4,
            GradingPolicy::Dense,
            None,
        )
        .unwrap();

        for (second_order, higher) in joint_second_order.iter().zip(&higher) {
            assert!((higher.dual.value - second_order.prediction.prediction).abs() < 1e-9);
            for i in 0..q {
                assert!((higher.dual.d1[p + i] - second_order.gradient[p + i]).abs() < 1e-9);
                for j in 0..q {
                    assert!(
                        (higher.dual.d2[p + i][p + j] - second_order.hessian[p + i][p + j]).abs()
                            < 1e-9
                    );
                }
            }
        }
    }

    /// Issue #183 round 2, Phase 3, correctness check 3 (cross-order identity): `max_order = 3`'s
    /// output must equal `max_order = 4`'s own `.truncate_to_third_order()` — the masked-eta
    /// analogue of the plain path's own invariant (`simulate_subject_with_joint_third_order_sensitivities`
    /// vs. `..._joint_higher_order_sensitivities` truncated).
    #[test]
    fn iov_lumped_joint_higher_order_sensitivities_third_order_matches_fourth_order_truncated() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.05, 0.3, -0.4, 0.1];

        let third = simulate_subject_with_iov_lumped_joint_derivatives_through_order(
            &plan,
            &subject,
            &eta,
            3,
            GradingPolicy::Dense,
            None,
        )
        .unwrap();
        let fourth = simulate_subject_with_iov_lumped_joint_derivatives_through_order(
            &plan,
            &subject,
            &eta,
            4,
            GradingPolicy::Dense,
            None,
        )
        .unwrap();

        assert_eq!(third.len(), fourth.len());
        for (t, f) in third.iter().zip(&fourth) {
            assert_eq!(t.dual, f.dual.clone().truncate_to_third_order());
        }
    }

    /// Issue #183 round 2, Phase 3, correctness check 4: the joint higher-order analogue of
    /// Phase 1/2's never-yet-active-group zero check.
    #[test]
    fn iov_lumped_joint_higher_order_sensitivities_zero_future_group() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.05, 0.3, -0.4, 0.1];
        let p = plan.fixed_parameter_ids.len();
        let n = p + plan.eta_dimension();

        let higher = simulate_subject_with_iov_lumped_joint_derivatives_through_order(
            &plan,
            &subject,
            &eta,
            4,
            GradingPolicy::Dense,
            None,
        )
        .unwrap();
        let future_indices_by_record = [vec![2, 3], vec![3], vec![]];
        for (sensitivity, future) in higher.iter().zip(future_indices_by_record) {
            for local_index in future {
                let index = p + local_index;
                assert_eq!(sensitivity.dual.d1[index], 0.0);
                for other in 0..n {
                    assert_eq!(sensitivity.dual.d2[index][other], 0.0);
                    assert_eq!(sensitivity.dual.d2[other][index], 0.0);
                }
            }
        }
    }

    /// Issue #183 round 2, Phase 3, correctness check 5: the Hessian-vector-product direction
    /// column. Every mixed partial along the trailing direction column must equal the contraction
    /// of the same mixed partial of the ordinary (undirected, dense) joint jet against the
    /// fixed-effect direction — mirroring
    /// `conditional_nll_joint_hessian_vector_jet_direction_column_matches_dense_jet_contraction`'s
    /// precedent, at the raw `iov_lumped` primitive's own `[fixed_log; eta(; direction)]` width
    /// (no residual slot, since that's a post-hoc concern of `conditional_nll_joint_hessian_vector_jet`
    /// itself, which already reaches an `iov_lumped` model transitively through this dispatch).
    #[test]
    fn iov_lumped_joint_higher_order_sensitivities_hvp_direction_column_matches_dense_jet_contraction(
    ) {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.05, 0.3, -0.4, 0.1];
        let p = plan.fixed_parameter_ids.len();
        let q = plan.eta_dimension();
        let n = p + q;
        let direction: Vec<f64> = (0..p).map(|i| 0.4 - 0.35 * i as f64).collect();

        let dense = simulate_subject_with_iov_lumped_joint_derivatives_through_order(
            &plan,
            &subject,
            &eta,
            4,
            GradingPolicy::Dense,
            None,
        )
        .unwrap();
        let hvp = simulate_subject_with_iov_lumped_joint_derivatives_through_order(
            &plan,
            &subject,
            &eta,
            4,
            GradingPolicy::HessianVector,
            Some(&direction),
        )
        .unwrap();

        for (dense, hvp) in dense.iter().zip(&hvp) {
            assert_eq!(hvp.dual.dimension(), n + 1);
            let t = n;
            let d1_dt: f64 = (0..p).map(|j| direction[j] * dense.dual.d1[j]).sum();
            assert!(
                (hvp.dual.d1[t] - d1_dt).abs() < 1e-9 * d1_dt.abs().max(1.0),
                "d1[t]={} vs contraction {d1_dt}",
                hvp.dual.d1[t]
            );
            for i in 0..n {
                let d2_dt: f64 = (0..p).map(|j| direction[j] * dense.dual.d2[i][j]).sum();
                assert!(
                    (hvp.dual.d2[i][t] - d2_dt).abs() < 1e-9 * d2_dt.abs().max(1.0),
                    "d2[{i}][t]={} vs contraction {d2_dt}",
                    hvp.dual.d2[i][t]
                );
            }
        }
    }

    /// `test_model` (or its SHASH variant) plus a fixed `A0` and an amount baseline
    /// `A0 * exp(ETA_CL_OCC1 + ETA_CL_OCC2 + ETA_CL_OCC3)` on the central compartment (issue #105):
    /// under masking only the active occasion's eta reaches it.
    fn with_baseline(mut model: ScientificModel) -> ExecutableModelPlan {
        model.parameters.push(PopulationParameter {
            id: SemanticId("A0".into()),
            value: 60.0,
            unit: Unit::new("mg").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        });
        model.individual_parameters.push(IndividualParameter {
            id: SemanticId("A0_i".into()),
            unit: Unit::new("mg").unwrap(),
            expression: Expression::Multiply {
                args: vec![
                    fixed("A0"),
                    Expression::Exp {
                        arg: Box::new(Expression::Add {
                            args: vec![
                                random("ETA_CL_OCC1"),
                                random("ETA_CL_OCC2"),
                                random("ETA_CL_OCC3"),
                            ],
                        }),
                    },
                ],
            },
        });
        let StructuralComponent::OneCompartmentLinear { initial_state, .. } =
            &mut model.components[0]
        else {
            unreachable!("test_model is one_compartment_linear")
        };
        initial_state.insert(
            SemanticId("central".into()),
            mantra_model::InitialValueSource::Individual {
                id: SemanticId("A0_i".into()),
            },
        );
        model.compile().unwrap()
    }

    fn reset_record(time: f64, source_row: usize) -> mantra_data::EventRecord {
        mantra_data::EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row,
            event: mantra_data::EventKind::Reset {
                compartments: Vec::new(),
                assignment: None,
                steady_state: None,
            },
        }
    }

    /// Doses at 0, 10, 20 open occasions 0, 1, 2; resets at 17 (occasion 1) and 22 (occasion 2).
    fn subject_three_occasions_with_resets() -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events: vec![
                dose(0.0, 0),
                observation(5.0, 1),
                dose(10.0, 2),
                observation(15.0, 3),
                reset_record(17.0, 4),
                observation(18.0, 5),
                dose(20.0, 6),
                reset_record(22.0, 7),
                observation(25.0, 8),
            ],
        }
    }

    /// Closed form, concentrations at `[5, 15, 18, 25]`: only the active occasion's eta is live,
    /// so `k_g = CL * exp(eta_g) / V_i`, `A0_g = A0 * exp(eta_g)`, and each reset restores the
    /// *active* occasion's baseline.
    fn baseline_oracle(eta: &[f64; 4]) -> [f64; 4] {
        let (cl, v, a0, dose) = (5.0, 50.0 * math::exp(eta[0]), 60.0, 100.0);
        let occasion_eta = |g: usize| eta[1 + g];
        let k = |g: usize| cl * math::exp(occasion_eta(g)) / v;
        let baseline = |g: usize| a0 * math::exp(occasion_eta(g));
        let at_5 = (baseline(0) + dose) * math::exp(-k(0) * 5.0);
        let at_18 = baseline(1) * math::exp(-k(1) * 1.0);
        let at_25 = baseline(2) * math::exp(-k(2) * 3.0);
        // t = 15 sits in occasion 1 before its reset: occasion 0's decayed state, the second dose,
        // then five hours of occasion 1's clearance.
        let at_10 = (baseline(0) + dose) * math::exp(-k(0) * 10.0) + dose;
        let at_15 = at_10 * math::exp(-k(1) * 5.0);
        [at_5 / v, at_15 / v, at_18 / v, at_25 / v]
    }

    fn observed_at(predictions: &[Prediction], times: &[f64]) -> Vec<f64> {
        times
            .iter()
            .map(|time| {
                predictions
                    .iter()
                    .find(|prediction| prediction.time == *time)
                    .unwrap()
                    .prediction
            })
            .collect()
    }

    #[test]
    fn a_reset_restores_the_active_occasions_masked_baseline() {
        let plan = with_baseline(test_model().model.clone());
        let subject = subject_three_occasions_with_resets();
        let eta = [0.10, 0.30, -0.40, 0.15];
        let predictions = simulate_subject_with_iov_lumped(&plan, &subject, &eta).unwrap();
        let got = observed_at(&predictions, &[5.0, 15.0, 18.0, 25.0]);
        let want = baseline_oracle(&eta);
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-12 * w.abs(), "got {g}, want {w}");
        }
        // Using occasion 0's baseline at the resets (the plausible wrong implementation) gives a
        // different answer at both post-reset records.
        let (v, k1, k2) = (
            50.0 * math::exp(eta[0]),
            5.0 * math::exp(eta[2]),
            5.0 * math::exp(eta[3]),
        );
        let stale_18 = 60.0 * math::exp(eta[1]) * math::exp(-(k1 / v)) / v;
        let stale_25 = 60.0 * math::exp(eta[1]) * math::exp(-(k2 / v) * 3.0) / v;
        assert!((got[2] - stale_18).abs() > 1e-3 * got[2]);
        assert!((got[3] - stale_25).abs() > 1e-3 * got[3]);
    }

    #[test]
    fn a_nonzero_at_origin_transform_is_hard_zeroed_in_the_baseline_too() {
        // After the reset at t = 17 the state is the occasion-1 baseline alone, so the t = 18 and
        // t = 25 predictions cannot depend on OCC1's transform. They must match the untransformed
        // model bit for bit; a baseline that let sinh(epsilon / delta) leak through would not.
        let plain = with_baseline(test_model().model.clone());
        let transformed = with_baseline(test_model_with_shash_on_occ1().model.clone());
        let subject = subject_three_occasions_with_resets();
        let eta = [0.10, 0.30, -0.40, 0.15];
        let a = observed_at(
            &simulate_subject_with_iov_lumped(&plain, &subject, &eta).unwrap(),
            &[18.0, 25.0],
        );
        let b = observed_at(
            &simulate_subject_with_iov_lumped(&transformed, &subject, &eta).unwrap(),
            &[18.0, 25.0],
        );
        assert_eq!(a, b);
        let unmasked_a0 = 60.0
            * math::exp(eta[1] + eta[2] + eta[3])
            * math::exp(-(5.0 * math::exp(eta[2]) / (50.0 * math::exp(eta[0]))))
            / (50.0 * math::exp(eta[0]));
        assert!((a[0] - unmasked_a0).abs() > 1e-3 * a[0]);
    }

    #[test]
    fn baseline_sensitivities_match_finite_differences_at_every_derivative_order() {
        let plan = with_baseline(test_model().model.clone());
        let subject = subject_three_occasions_with_resets();
        let eta = [0.10, 0.30, -0.40, 0.15];
        let value = |x: &[f64]| -> Vec<f64> {
            simulate_subject_with_iov_lumped(&plan, &subject, x)
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect()
        };
        let second =
            simulate_subject_with_iov_lumped_second_order_sensitivities(&plan, &subject, &eta)
                .unwrap();
        let joint = simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
            &plan, &subject, &eta,
        )
        .unwrap();
        let higher = simulate_subject_with_iov_lumped_joint_derivatives_through_order(
            &plan,
            &subject,
            &eta,
            3,
            GradingPolicy::Dense,
            None,
        )
        .unwrap();
        let p = plan.fixed_parameter_ids.len();
        let h = 1e-6;
        for i in 0..eta.len() {
            let (mut up, mut down) = (eta, eta);
            up[i] += h;
            down[i] -= h;
            let fd: Vec<f64> = value(&up)
                .into_iter()
                .zip(value(&down))
                .map(|(u, d)| (u - d) / (2.0 * h))
                .collect();
            for (record, fd) in fd.iter().enumerate() {
                for (label, analytic) in [
                    ("second", second[record].eta_gradient[i]),
                    ("joint", joint[record].gradient[p + i]),
                    ("higher", higher[record].dual.d1[p + i]),
                ] {
                    assert!(
                        (analytic - fd).abs() <= 1e-6 * (analytic.abs() + fd.abs() + 1e-6),
                        "{label} d value[{record}] / d eta[{i}]: analytic {analytic}, fd {fd}"
                    );
                }
            }
        }
        // The fixed-effect sensitivity flows through the baseline: check d/d log(A0) too.
        let a0_slot = plan
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "A0")
            .unwrap();
        let shifted = |sign: f64| -> Vec<f64> {
            let mut model = plan.model.clone();
            for parameter in &mut model.parameters {
                if parameter.id.0 == "A0" {
                    parameter.value *= math::exp(sign * h);
                }
            }
            let plan = model.compile().unwrap();
            simulate_subject_with_iov_lumped(&plan, &subject, &eta)
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect()
        };
        for (record, (u, d)) in shifted(1.0).iter().zip(shifted(-1.0)).enumerate() {
            let fd = (u - d) / (2.0 * h);
            let analytic = joint[record].gradient[a0_slot];
            assert!(
                (analytic - fd).abs() <= 1e-6 * (analytic.abs() + fd.abs() + 1e-6),
                "d value[{record}] / d log A0: analytic {analytic}, fd {fd}"
            );
        }
        // Second order: the joint Hessian's eta block against a finite difference of the joint
        // gradient, so a baseline missing its second derivative fails here.
        for i in 0..eta.len() {
            let (mut up, mut down) = (eta, eta);
            up[i] += h;
            down[i] -= h;
            let g_up = simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
                &plan, &subject, &up,
            )
            .unwrap();
            let g_down = simulate_subject_with_iov_lumped_joint_second_order_sensitivities(
                &plan, &subject, &down,
            )
            .unwrap();
            for record in 0..g_up.len() {
                for j in 0..p + eta.len() {
                    let fd = (g_up[record].gradient[j] - g_down[record].gradient[j]) / (2.0 * h);
                    let analytic = joint[record].hessian[p + i][j];
                    assert!(
                        (analytic - fd).abs() <= 1e-5 * (analytic.abs() + fd.abs() + 1e-5),
                        "hessian[{record}][{}][{j}]: analytic {analytic}, fd {fd}",
                        p + i
                    );
                }
            }
        }
    }

    /// Issue #99 (with #110): a dose is resolved under its occasion group's *masked* parameters,
    /// including the transform-masked definitions. `ETA_CL_OCC3` carries a SHASH transform with a
    /// nonzero `epsilon`, so `sinh(epsilon/delta) != 0` at eta = 0. In occasions 1 and 2 that
    /// group is inactive: its transform must contribute exactly zero to `F_i` as well as to
    /// `CL_i`, so every prediction before occasion 3 begins is bit-identical to the model without
    /// the transform. A dose context evaluated against the unmasked plan leaks the constant into
    /// `F_i` and fails here.
    #[test]
    fn a_dose_resolves_under_the_masked_transform_definitions_of_its_group() {
        let build = |transformed: bool| {
            let mut model = test_model().model.clone();
            for (id, value, unit, domain) in [
                ("F0", 0.9, "1", ParameterDomain::Positive),
                ("D50", 30.0, "mg", ParameterDomain::Positive),
            ] {
                model.parameters.push(PopulationParameter {
                    id: SemanticId(id.into()),
                    value,
                    unit: Unit::new(unit).unwrap(),
                    domain,
                    role: ParameterRole::Structural,
                });
            }
            model.individual_parameters.push(IndividualParameter {
                id: SemanticId("F_i".into()),
                unit: Unit::new("1").unwrap(),
                expression: Expression::Divide {
                    numerator: Box::new(Expression::Multiply {
                        args: vec![
                            fixed("F0"),
                            Expression::Exp {
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        random("ETA_CL_OCC1"),
                                        random("ETA_CL_OCC2"),
                                        random("ETA_CL_OCC3"),
                                    ],
                                }),
                            },
                        ],
                    }),
                    denominator: Box::new(Expression::Add {
                        args: vec![
                            Expression::Constant { value: 1.0 },
                            Expression::Divide {
                                numerator: Box::new(Expression::State {
                                    id: SemanticId("central".into()),
                                }),
                                denominator: Box::new(fixed("D50")),
                            },
                        ],
                    }),
                },
            });
            model.dose_values = Some(mantra_model::DoseValueSources {
                bioavailability: Some(mantra_model::DoseValueSource::Individual {
                    id: SemanticId("F_i".into()),
                }),
                ..Default::default()
            });
            if transformed {
                model.parameters.push(PopulationParameter {
                    id: SemanticId("ETA_CL_OCC3_EPSILON".into()),
                    value: 0.3,
                    unit: Unit::new("1").unwrap(),
                    domain: ParameterDomain::Real,
                    role: ParameterRole::Structural,
                });
                model.parameters.push(PopulationParameter {
                    id: SemanticId("ETA_CL_OCC3_DELTA".into()),
                    value: 1.2,
                    unit: Unit::new("1").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                });
                model.random_effect_transforms = vec![RandomEffectTransformDeclaration {
                    id: SemanticId("ETA_CL_OCC3_SHASH".into()),
                    effect: SemanticId("ETA_CL_OCC3".into()),
                    transform: RandomEffectTransform::Shash {
                        epsilon: SemanticId("ETA_CL_OCC3_EPSILON".into()),
                        delta: SemanticId("ETA_CL_OCC3_DELTA".into()),
                        mu: None,
                        sigma: None,
                    },
                }];
            }
            model.compile().unwrap()
        };
        let (plain, transformed) = (build(false), build(true));
        let subject = subject_three_occasions();
        let eta = [0.1, 0.3, -0.4, 0.2];
        let plain_values = simulate_subject_with_iov_lumped(&plain, &subject, &eta).unwrap();
        let transformed_values =
            simulate_subject_with_iov_lumped(&transformed, &subject, &eta).unwrap();
        // Observations at 5 (occasion 1), 15 (occasion 2) and 25 (occasion 3).
        for index in 0..2 {
            assert_eq!(
                plain_values[index].prediction.to_bits(),
                transformed_values[index].prediction.to_bits(),
                "observation {index} precedes occasion 3, where the transformed eta is masked"
            );
        }
        assert!(
            (plain_values[2].prediction - transformed_values[2].prediction).abs() > 1e-6,
            "the transform must be live in its own occasion"
        );
        // The same at second order (the dose context is built per derivative style).
        let plain_second =
            simulate_subject_with_iov_lumped_second_order_sensitivities(&plain, &subject, &eta)
                .unwrap();
        let transformed_second = simulate_subject_with_iov_lumped_second_order_sensitivities(
            &transformed,
            &subject,
            &eta,
        )
        .unwrap();
        for index in 0..2 {
            assert_eq!(
                plain_second[index].prediction.prediction.to_bits(),
                transformed_second[index].prediction.prediction.to_bits(),
                "second order, observation {index}"
            );
        }
    }

    /// The lumped twin of an occasion fixture of `validation/output_traces`: the occasion block is
    /// replaced by three group etas on the individual parameter that carried the kappa.
    fn lumped_twin(model: &[u8], individual: &str, base: &str) -> ExecutableModelPlan {
        use serde_json::json;
        let mut model: serde_json::Value = serde_json::from_slice(model).unwrap();
        let science = &mut model["scientific_model"];
        let blocks = science["random_effects"].as_array_mut().unwrap();
        blocks.retain(|block| block["id"] != "IOV");
        let eta = blocks[0]["effects"][0].as_str().unwrap().to_string();
        let omega = blocks[0]["covariance"][0][0].as_f64().unwrap();
        blocks[0]["effects"] = json!([eta, "ETA_OCC1", "ETA_OCC2", "ETA_OCC3"]);
        let mut covariance = vec![vec![0.0; 4]; 4];
        covariance[0][0] = omega;
        for (group, row) in covariance.iter_mut().enumerate().skip(1) {
            row[group] = 0.04;
        }
        blocks[0]["covariance"] = json!(covariance);
        blocks[0]["structure"] = json!({"kind": "block_diagonal",
            "blocks": [[eta], ["ETA_OCC1"], ["ETA_OCC2"], ["ETA_OCC3"]]});
        let parameter = science["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|parameter| parameter["id"] == individual)
            .unwrap();
        parameter["expression"] = json!({"op": "multiply", "args": [{"op": "fixed", "id": base},
            {"op": "exp", "arg": {"op": "add", "args": [
                {"op": "random_effect", "id": eta},
                {"op": "random_effect", "id": "ETA_OCC1"},
                {"op": "random_effect", "id": "ETA_OCC2"},
                {"op": "random_effect", "id": "ETA_OCC3"}]}}]});
        science["iov_lumped"] = json!([{
            "id": "IOV_LUMPED", "parameter": individual,
            "rule": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                "before_first_boundary": "own_occasion"},
            "max_groups": 3, "group_etas": ["ETA_OCC1", "ETA_OCC2", "ETA_OCC3"]}]);
        mantra_model::load_model_package(&serde_json::to_vec(&model).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// Issue #17: the lumped second-order passes run over the fixed-width carrier where their
    /// width has one, and give the dynamic carrier's bits, for the one-compartment lumped loop
    /// and for the five other closed-form kernels' loops under the lumped schedule, in the eta
    /// coordinate and in the joint one. A masked seed lowered into another slot, or a carried
    /// state whose sensitivity was not kept across a group switch in the carrier, differs in
    /// some gradient or Hessian entry.
    #[test]
    fn lumped_second_order_passes_agree_across_carriers() {
        use crate::carrier::SECOND_ORDER_FIXED_MAX;
        use crate::derived_metrics::probe::{lower_probes_for_execution, AnalysisProbeSide};

        fn events(document: &[u8]) -> SubjectEvents {
            mantra_data::compile_event_document(
                &mantra_data::load_event_document(document).unwrap().document,
            )
            .unwrap()
            .subjects[0]
                .clone()
        }
        let kernels_events =
            include_bytes!("../../../validation/output_traces/fixtures/kernels.events.json");
        let mut cases = vec![
            (
                "one-compartment, bolus",
                test_model(),
                subject_three_occasions(),
            ),
            (
                "one-compartment, oral",
                mantra_model::load_model_package(include_bytes!(
                    "../../../fixtures/one_compartment_oral_iov_lumped.model.json"
                ))
                .unwrap()
                .package
                .compile()
                .unwrap(),
                events(include_bytes!(
                    "../../../fixtures/one_compartment_oral_iov_lumped.events.json"
                )),
            ),
        ];
        for (name, model, document, individual, base) in [
            (
                "mammillary_linear",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/mammillary_occasion.model.json"
                )
                .as_slice(),
                kernels_events.as_slice(),
                "CL_i",
                "CL",
            ),
            (
                "matrix_exponential",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/matrix_exponential_occasion.model.json"
                ),
                kernels_events,
                "CL_i",
                "CL",
            ),
            (
                "Michaelis-Menten",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/michaelis_menten_occasion.model.json"
                ),
                kernels_events,
                "Vmax_i",
                "VMAX",
            ),
            (
                "zero-order elimination",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/zero_order_occasion.model.json"
                ),
                kernels_events,
                "K0_i",
                "K0",
            ),
            (
                "transit absorption",
                include_bytes!(
                    "../../../validation/output_traces/fixtures/transit_occasion.model.json"
                ),
                include_bytes!("../../../validation/output_traces/fixtures/transit.events.json"),
                "KTR_i",
                "KTR",
            ),
        ] {
            cases.push((name, lumped_twin(model, individual, base), events(document)));
        }

        let mut kernels = std::collections::HashSet::new();
        let mut fixed_widths = std::collections::BTreeSet::new();
        let mut too_wide = Vec::new();
        let mut probes_answered = 0usize;
        for (name, plan, subject) in &cases {
            assert!(!plan.iov_lumped.is_empty(), "{name}");
            kernels.insert(std::mem::discriminant(&plan.kernel));
            let probe_time = subject
                .events
                .iter()
                .filter(|record| matches!(record.event, mantra_data::EventKind::Dose { .. }))
                .nth(1)
                .map(|record| record.time + 0.5)
                .unwrap();
            let probed = lower_probes_for_execution(
                subject,
                &plan.endpoints[0].id,
                &[(probe_time, AnalysisProbeSide::After)],
            );
            let eta: Vec<f64> = (0..plan.eta_dimension())
                .map(|i| 0.11 * (i as f64 + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            for joint in [false, true] {
                let run = |carrier| {
                    let mut probes = Vec::new();
                    let pass = second_order(plan, &probed, &eta, joint, Some(&mut probes), carrier)
                        .unwrap_or_else(|error| panic!("{name}, joint {joint}: {error}"));
                    (pass, probes)
                };
                let (fixed, fixed_probes) = run(CarrierChoice::ByWidth);
                let (dynamic, dynamic_probes) = run(CarrierChoice::Dynamic);
                let width = dynamic[0].gradient.len();
                if width > SECOND_ORDER_FIXED_MAX {
                    // Both runs were the dynamic carrier: nothing was compared.
                    too_wide.push((*name, joint, width));
                    continue;
                }
                assert!(
                    dynamic
                        .iter()
                        .any(|pass| pass.hessian.iter().flatten().any(|h| *h != 0.0)),
                    "{name}, joint {joint}: a pass with no curvature holds no carrier to anything"
                );
                let bits = |pass: &[SecondOrderPrediction]| -> Vec<Vec<u64>> {
                    pass.iter()
                        .map(|pass| {
                            std::iter::once(&pass.prediction.prediction)
                                .chain(&pass.gradient)
                                .chain(pass.hessian.iter().flatten())
                                .map(|value| value.to_bits())
                                .collect()
                        })
                        .collect()
                };
                assert_eq!(bits(&fixed), bits(&dynamic), "{name}, joint {joint}");
                assert_eq!(fixed_probes, dynamic_probes, "{name}, joint {joint}");
                probes_answered += dynamic_probes.len();
                fixed_widths.insert(width);
            }
        }
        assert_eq!(kernels.len(), 6);
        assert!(probes_answered >= cases.len(), "{probes_answered} probes");
        // Every pass here has a fixed-width carrier, so every one was compared.
        assert_eq!(
            fixed_widths.into_iter().collect::<Vec<_>>(),
            [4, 5, 6, 7, 8]
        );
        assert_eq!(too_wide, Vec::<(&str, bool, usize)>::new());
    }

    /// Issue #17: the one-compartment lumped loop takes the same step as the plain loop and is
    /// held to the same reference (`crate::reference_step`), at every derivative order it runs,
    /// from the states it reaches under masked seeds. That a rate set is rebuilt at every group
    /// switch is not what this compares (both steps read the rates the loop holds); the oracle
    /// tests of these passes and the gate against the earlier build hold that.
    #[test]
    fn lumped_passes_give_the_bits_of_the_step_that_computed_every_term() {
        let of = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let oral_events = mantra_data::compile_event_document(
            &mantra_data::load_event_document(include_bytes!(
                "../../../fixtures/one_compartment_oral_iov_lumped.events.json"
            ))
            .unwrap()
            .document,
        )
        .unwrap();
        let cases = [
            ("bolus", test_model(), subject_three_occasions()),
            (
                "oral",
                mantra_model::load_model_package(include_bytes!(
                    "../../../fixtures/one_compartment_oral_iov_lumped.model.json"
                ))
                .unwrap()
                .package
                .compile()
                .unwrap(),
                oral_events.subjects[0].clone(),
            ),
        ];
        let mut compared = 0usize;
        for (name, plan, subject) in &cases {
            let eta: Vec<f64> = (0..plan.eta_dimension())
                .map(|i| 0.11 * (i as f64 + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            let direction: Vec<f64> = (0..plan.fixed_parameter_ids.len())
                .map(|i| 0.3 - 0.2 * i as f64)
                .collect();
            let passes = || -> Vec<Vec<u64>> {
                let mut out = Vec::new();
                let values: Vec<f64> = simulate_subject_with_iov_lumped(plan, subject, &eta)
                    .unwrap()
                    .iter()
                    .map(|prediction| prediction.prediction)
                    .collect();
                out.push(of(&values));
                for sensitivity in simulate_subject_with_iov_lumped_joint_first_order_sensitivities(
                    plan, subject, &eta,
                )
                .unwrap()
                {
                    out.push(of(&sensitivity.fixed_log_derivatives));
                    out.push(of(&sensitivity.eta_derivatives));
                }
                for joint in [false, true] {
                    for pass in
                        second_order(plan, subject, &eta, joint, None, CarrierChoice::ByWidth)
                            .unwrap()
                    {
                        out.push(of(&pass.gradient));
                        out.push(of(&pass.hessian.concat()));
                    }
                }
                for (policy, direction) in [
                    (GradingPolicy::Dense, None),
                    (GradingPolicy::HessianVector, Some(direction.as_slice())),
                ] {
                    for sensitivity in
                        simulate_subject_with_iov_lumped_joint_derivatives_through_order(
                            plan, subject, &eta, 4, policy, direction,
                        )
                        .unwrap()
                    {
                        let dual = sensitivity.dual;
                        out.push(of(&[dual.value]));
                        out.push(of(&dual.d1));
                        out.push(of(dual.d2.as_flat_slice()));
                        out.push(of(dual.d3.as_packed_slice()));
                        out.push(of(dual.d4.as_packed_slice()));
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
        assert!(compared > 100, "only {compared} rows compared");
    }
}
