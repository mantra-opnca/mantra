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

use mantra_data::{DoseAdministration, EventKind, SubjectEvents};
use mantra_model::{
    AdministrationRoute, CompiledComponent, DualNumber, ExecutableModelPlan, ForwardValue,
    SecondOrderDual,
};
use mantra_types::{MantraError, Result};

use crate::latent_prior::LatentPrior;
use crate::occasions::{kappa_slot_map, lower_for_execution, SubjectOccasionSchedule};
use crate::{
    propagate, record_nll_derivatives, Prediction, PredictionRecordState,
    PredictionSecondOrderSensitivity, State, SubjectModeCarrier,
};

fn require_supported_kernel(model: &ExecutableModelPlan) -> Result<()> {
    match &model.kernel {
        CompiledComponent::OneCompartmentLinear(_) | CompiledComponent::GenericOde(_) => Ok(()),
        _ => Err(MantraError::Unsupported(
            "occasion-aware execution is only implemented for the one-compartment analytical \
and generic_ode kernels (issue #52 Stage 2)"
                .into(),
        )),
    }
}

/// Checks the latent vector's shape against `model`/`schedule` and splits it into `(eta,
/// kappa_by_group)`, where `kappa_by_group[g]` is group `g`'s own kappa slice.
fn split_latent<'a>(
    model: &ExecutableModelPlan,
    schedule: &SubjectOccasionSchedule,
    latent: &'a [f64],
) -> Result<(&'a [f64], Vec<&'a [f64]>)> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let k = schedule.group_count();
    if latent.len() != q + r * k {
        return Err(MantraError::Validation(format!(
            "latent dimension {} does not match [eta; kappa] dimension {} (q={q}, r={r}, K={k})",
            latent.len(),
            q + r * k
        )));
    }
    let eta = &latent[..q];
    let kappa_by_group = (0..k)
        .map(|g| &latent[q + g * r..q + (g + 1) * r])
        .collect();
    Ok((eta, kappa_by_group))
}

/// Occasion-aware value-only simulation (issue #52 Stage 2 phase 3b). Currently implements the
/// one-compartment analytical kernel; `generic_ode` lands in a following commit.
pub fn simulate_subject_occasion_aware(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
) -> Result<Vec<Prediction>> {
    require_supported_kernel(model)?;
    let (eta, kappa_by_group) = split_latent(model, schedule, latent)?;
    match &model.kernel {
        CompiledComponent::OneCompartmentLinear(kernel) => {
            let administration = kernel.administration;
            let lowered = lower_for_execution(subject, schedule)?;
            let empty_kappa: [f64; 0] = [];
            let group_kappa = |group: usize| -> &[f64] {
                kappa_by_group.get(group).copied().unwrap_or(&empty_kappa)
            };
            let mut active_group = lowered.record_group.first().copied().unwrap_or(0);
            let seed =
                |group: usize| -> Result<(ForwardValue, ForwardValue, Option<ForwardValue>)> {
                    let individual = model.individual_values_with_kappa(eta, group_kappa(group))?;
                    Ok((
                        ForwardValue::constant(individual.clearance, 0),
                        ForwardValue::constant(individual.volume, 0),
                        individual
                            .absorption_rate
                            .map(|value| ForwardValue::constant(value, 0)),
                    ))
                };
            let (mut cl, mut v, mut ka) = seed(active_group)?;
            let mut state = State {
                gut: ForwardValue::constant(0.0, 0),
                central: ForwardValue::constant(0.0, 0),
                infusion_rate: ForwardValue::constant(0.0, 0),
                time: 0.0,
            };
            let mut predictions = Vec::new();
            for (record, &group) in lowered.events.events.iter().zip(&lowered.record_group) {
                if group != active_group {
                    active_group = group;
                    (cl, v, ka) = seed(active_group)?;
                }
                propagate(&mut state, record.time, &cl, &v, ka.as_ref())?;
                match &record.event {
                    EventKind::OccasionSwitch { .. } => {}
                    EventKind::Dose { .. } | EventKind::SeriesEvent { .. } => {
                        unreachable!("lowered before this point")
                    }
                    EventKind::BolusDose { amount } => {
                        if administration == AdministrationRoute::ExtravascularFirstOrder {
                            return Err(MantraError::Validation(
                                "bolus event used with extravascular model".into(),
                            ));
                        }
                        state.central = state.central.add(&ForwardValue::constant(*amount, 0));
                    }
                    EventKind::ExtravascularDose { amount } => {
                        if administration != AdministrationRoute::ExtravascularFirstOrder {
                            return Err(MantraError::Validation(
                                "extravascular event used with non-extravascular model".into(),
                            ));
                        }
                        state.gut = state.gut.add(&ForwardValue::constant(*amount, 0));
                    }
                    EventKind::InfusionStart {
                        rate,
                        administration: event_administration,
                    } => {
                        match event_administration {
                            DoseAdministration::Iv => {
                                if administration != AdministrationRoute::Infusion {
                                    return Err(MantraError::Validation(
                                        "infusion event used with non-infusion model".into(),
                                    ));
                                }
                            }
                            DoseAdministration::Extravascular => {
                                return Err(MantraError::Validation(
                                    "finite-duration extravascular dose is not supported for \
one_compartment_linear (no zero-order absorption kernel); use an iv infusion or an instantaneous \
extravascular dose"
                                        .into(),
                                ))
                            }
                        }
                        state.infusion_rate =
                            state.infusion_rate.add(&ForwardValue::constant(*rate, 0));
                    }
                    EventKind::InfusionStop { rate, .. } => {
                        if state.infusion_rate.value() + 1e-12 < *rate {
                            return Err(MantraError::Validation(
                                "infusion stop exceeds active rate".into(),
                            ));
                        }
                        state.infusion_rate = ForwardValue::constant(
                            (state.infusion_rate.value() - rate).max(0.0),
                            0,
                        );
                    }
                    EventKind::Observation { value } => {
                        predictions.push(Prediction {
                            subject: subject.subject.clone(),
                            time: record.time,
                            source_row: record.source_row,
                            prediction: state.central.divide(&v).value(),
                            record_state: PredictionRecordState::Observed,
                            observation: Some(*value),
                            lloq: None,
                            exclusion_reason: None,
                        });
                    }
                    EventKind::CensoredObservation { lloq } => {
                        predictions.push(Prediction {
                            subject: subject.subject.clone(),
                            time: record.time,
                            source_row: record.source_row,
                            prediction: state.central.divide(&v).value(),
                            record_state: PredictionRecordState::Censored,
                            observation: None,
                            lloq: Some(*lloq),
                            exclusion_reason: None,
                        });
                    }
                    EventKind::MissingObservation => {
                        predictions.push(Prediction {
                            subject: subject.subject.clone(),
                            time: record.time,
                            source_row: record.source_row,
                            prediction: state.central.divide(&v).value(),
                            record_state: PredictionRecordState::Missing,
                            observation: None,
                            lloq: None,
                            exclusion_reason: None,
                        });
                    }
                    EventKind::ExcludedObservation { value, reason } => {
                        predictions.push(Prediction {
                            subject: subject.subject.clone(),
                            time: record.time,
                            source_row: record.source_row,
                            prediction: state.central.divide(&v).value(),
                            record_state: PredictionRecordState::Excluded,
                            observation: *value,
                            lloq: None,
                            exclusion_reason: Some(reason.clone()),
                        });
                    }
                }
            }
            Ok(predictions)
        }
        CompiledComponent::GenericOde(_) => Err(MantraError::Unsupported(
            "occasion-aware generic_ode simulation lands in a following Stage 2 commit".into(),
        )),
        _ => unreachable!("require_supported_kernel already rejected every other kernel"),
    }
}

/// Occasion-aware exact second-order sensitivity (issue #52 Stage 2 phase 3b, second order):
/// each prediction's gradient/Hessian is with respect to the subject's *global* latent vector
/// `[eta; kappa_group_0; ...]`, dimension `latent.len()`. Currently implements the
/// one-compartment analytical kernel; `generic_ode` lands in a following commit.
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
) -> Result<Vec<PredictionSecondOrderSensitivity>> {
    require_supported_kernel(model)?;
    let (eta, kappa_by_group) = split_latent(model, schedule, latent)?;
    let n = latent.len();
    match &model.kernel {
        CompiledComponent::OneCompartmentLinear(kernel) => {
            let administration = kernel.administration;
            let lowered = lower_for_execution(subject, schedule)?;
            let q = model.eta_dimension();
            let r = model.kappa_dimension();
            let empty_kappa: [f64; 0] = [];
            let group_kappa = |group: usize| -> &[f64] {
                kappa_by_group.get(group).copied().unwrap_or(&empty_kappa)
            };
            let embed_value = |value: mantra_model::SecondOrderIndividualValue,
                               slot_map: &[usize]| {
                SecondOrderDual {
                    value: value.value,
                    gradient: value.eta_gradient,
                    hessian: value.eta_hessian,
                }
                .embed(slot_map, n)
            };
            let seed = |group: usize| -> Result<(SecondOrderDual, SecondOrderDual, Option<SecondOrderDual>)> {
                let local = model.second_order_individual_values_with_kappa(eta, group_kappa(group))?;
                let slot_map = kappa_slot_map(group, 0, q, r);
                Ok((
                    embed_value(local.clearance, &slot_map),
                    embed_value(local.volume, &slot_map),
                    local.absorption_rate.map(|value| embed_value(value, &slot_map)),
                ))
            };
            let mut active_group = lowered.record_group.first().copied().unwrap_or(0);
            let (mut cl, mut v, mut ka) = seed(active_group)?;
            let mut state = State {
                gut: SecondOrderDual::constant(0.0, n),
                central: SecondOrderDual::constant(0.0, n),
                infusion_rate: SecondOrderDual::constant(0.0, n),
                time: 0.0,
            };
            let mut sensitivities = Vec::new();
            let push = |sensitivities: &mut Vec<PredictionSecondOrderSensitivity>,
                        subject: &SubjectEvents,
                        record: &mantra_data::EventRecord,
                        record_state: PredictionRecordState,
                        observation: Option<f64>,
                        lloq: Option<f64>,
                        exclusion_reason: Option<String>,
                        ratio: &SecondOrderDual| {
                sensitivities.push(PredictionSecondOrderSensitivity {
                    prediction: Prediction {
                        subject: subject.subject.clone(),
                        time: record.time,
                        source_row: record.source_row,
                        prediction: ratio.value,
                        record_state,
                        observation,
                        lloq,
                        exclusion_reason,
                    },
                    eta_gradient: ratio.gradient.clone(),
                    eta_hessian: ratio.hessian.clone(),
                });
            };
            for (record, &group) in lowered.events.events.iter().zip(&lowered.record_group) {
                if group != active_group {
                    active_group = group;
                    (cl, v, ka) = seed(active_group)?;
                }
                propagate(&mut state, record.time, &cl, &v, ka.as_ref())?;
                match &record.event {
                    EventKind::OccasionSwitch { .. } => {}
                    EventKind::Dose { .. } | EventKind::SeriesEvent { .. } => {
                        unreachable!("lowered before this point")
                    }
                    EventKind::BolusDose { amount } => {
                        if administration == AdministrationRoute::ExtravascularFirstOrder {
                            return Err(MantraError::Validation(
                                "bolus event used with extravascular model".into(),
                            ));
                        }
                        state.central = state.central.add(&SecondOrderDual::constant(*amount, n));
                    }
                    EventKind::ExtravascularDose { amount } => {
                        if administration != AdministrationRoute::ExtravascularFirstOrder {
                            return Err(MantraError::Validation(
                                "extravascular event used with non-extravascular model".into(),
                            ));
                        }
                        state.gut = state.gut.add(&SecondOrderDual::constant(*amount, n));
                    }
                    EventKind::InfusionStart {
                        rate,
                        administration: event_administration,
                    } => {
                        match event_administration {
                            DoseAdministration::Iv => {
                                if administration != AdministrationRoute::Infusion {
                                    return Err(MantraError::Validation(
                                        "infusion event used with non-infusion model".into(),
                                    ));
                                }
                            }
                            DoseAdministration::Extravascular => {
                                return Err(MantraError::Validation(
                                    "finite-duration extravascular dose is not supported for \
one_compartment_linear (no zero-order absorption kernel); use an iv infusion or an instantaneous \
extravascular dose"
                                        .into(),
                                ))
                            }
                        }
                        state.infusion_rate = state
                            .infusion_rate
                            .add(&SecondOrderDual::constant(*rate, n));
                    }
                    EventKind::InfusionStop { rate, .. } => {
                        if state.infusion_rate.value() + 1e-12 < *rate {
                            return Err(MantraError::Validation(
                                "infusion stop exceeds active rate".into(),
                            ));
                        }
                        state.infusion_rate = SecondOrderDual::constant(
                            (state.infusion_rate.value() - rate).max(0.0),
                            n,
                        );
                    }
                    EventKind::Observation { value } => {
                        let ratio = state.central.divide(&v);
                        push(
                            &mut sensitivities,
                            subject,
                            record,
                            PredictionRecordState::Observed,
                            Some(*value),
                            None,
                            None,
                            &ratio,
                        );
                    }
                    EventKind::CensoredObservation { lloq } => {
                        let ratio = state.central.divide(&v);
                        push(
                            &mut sensitivities,
                            subject,
                            record,
                            PredictionRecordState::Censored,
                            None,
                            Some(*lloq),
                            None,
                            &ratio,
                        );
                    }
                    EventKind::MissingObservation => {
                        let ratio = state.central.divide(&v);
                        push(
                            &mut sensitivities,
                            subject,
                            record,
                            PredictionRecordState::Missing,
                            None,
                            None,
                            None,
                            &ratio,
                        );
                    }
                    EventKind::ExcludedObservation { value, reason } => {
                        let ratio = state.central.divide(&v);
                        push(
                            &mut sensitivities,
                            subject,
                            record,
                            PredictionRecordState::Excluded,
                            *value,
                            None,
                            Some(reason.clone()),
                            &ratio,
                        );
                    }
                }
            }
            Ok(sensitivities)
        }
        CompiledComponent::GenericOde(_) => Err(MantraError::Unsupported(
            "occasion-aware generic_ode sensitivities land in a following Stage 2 commit".into(),
        )),
        _ => unreachable!("require_supported_kernel already rejected every other kernel"),
    }
}

/// Occasion-aware exact gradient and Hessian of the per-subject conditional-mode objective with
/// respect to the subject's global latent vector `[eta; kappa_group_0; ...]` (issue #52 Stage 2
/// phase 4, `joint_laplace`'s core): the same chain-rule assembly as
/// `conditional_nll_gradient_hessian_internal`, but built from
/// `simulate_subject_occasion_aware_with_second_order_sensitivities` and `LatentPrior` (phase 2)
/// in place of the eta-only sensitivity pass and the plain `Omega`-only prior.
#[allow(clippy::needless_range_loop)]
pub(crate) fn conditional_nll_occasion_aware_gradient_hessian(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
) -> Result<SubjectModeCarrier> {
    let n = latent.len();
    let sensitivities = simulate_subject_occasion_aware_with_second_order_sensitivities(
        model, subject, schedule, latent,
    )?;
    let mut observation_nll_val = 0.0;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    let mut predictions = Vec::with_capacity(sensitivities.len());
    for sensitivity in &sensitivities {
        predictions.push(sensitivity.prediction.clone());
        let Some((record_nll, d1, d2)) =
            record_nll_derivatives(&sensitivity.prediction, &model.residual)?
        else {
            continue;
        };
        observation_nll_val += record_nll;
        for i in 0..n {
            gradient[i] += d1 * sensitivity.eta_gradient[i];
            for j in 0..n {
                hessian[i][j] += d2 * sensitivity.eta_gradient[i] * sensitivity.eta_gradient[j]
                    + d1 * sensitivity.eta_hessian[i][j];
            }
        }
    }
    let prior = LatentPrior::new(model, schedule.group_count())?;
    let prior_nll = prior.nll(latent)?;
    let prior_gradient = prior.gradient(latent)?;
    for (g, p) in gradient.iter_mut().zip(&prior_gradient) {
        *g += p;
    }
    prior.hessian_add_into(&mut hessian)?;
    Ok(SubjectModeCarrier {
        conditional_nll: observation_nll_val + prior_nll,
        gradient,
        hessian,
        predictions,
    })
}

/// The `joint_laplace` strategy's outcome for one subject (issue #52 Stage 2 phase 4's thin
/// vertical slice): the joint conditional mode over `[eta; kappa]`, its conditional NLL, and the
/// resulting Laplace approximation of the marginal NLL.
#[derive(Debug, Clone)]
pub struct OccasionAwareLaplaceResult {
    pub mode: Vec<f64>,
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    pub iterations: usize,
    pub converged: bool,
    pub gradient_norm: f64,
}

/// Finds the joint conditional mode over the subject's full latent vector `[eta;
/// kappa_group_0; ...]` by plain Newton iteration with a backtracking line search and a Cholesky-
/// damping-floor fallback for a non-positive-definite Hessian (`mantra_model::
/// cholesky_with_damping_floor`, the same tool the #77 identifiability/subspace-projection code
/// already relies on) — deliberately *not* the full production damped-Newton/trust-region search
/// (`damped_newton_eta_search`), which stays scoped to the eta-only pipeline until `joint_laplace`
/// graduates past Stage 2's research decision gate. Then evaluates the Laplace approximation of
/// the marginal NLL exactly as the eta-only pipeline does: `laplace_nll = conditional_nll(mode) +
/// 0.5*logdet(H) - 0.5*n*ln(2*pi)`.
///
/// `joint_laplace` **is** this function: it makes no reduction of the latent vector at all (every
/// other Stage 2 strategy is a later, alternate path over a subset of these same coordinates or a
/// different objective entirely — see the plan's "cross-cutting note on the five strategies").
pub fn evaluate_subject_occasion_aware_laplace(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    tolerance: f64,
    max_iterations: usize,
) -> Result<OccasionAwareLaplaceResult> {
    let n = model.eta_dimension() + model.kappa_dimension() * schedule.group_count();
    let mut point = vec![0.0; n];
    let mut carrier =
        conditional_nll_occasion_aware_gradient_hessian(model, subject, schedule, &point)?;
    let mut iterations = 0;
    let mut converged = false;
    let mut gradient_norm = 0.0;
    for iteration in 0..max_iterations {
        iterations = iteration + 1;
        gradient_norm = carrier.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        if gradient_norm <= tolerance {
            converged = true;
            break;
        }
        let mut damping = 0.0;
        let lower = mantra_model::cholesky_with_damping_floor(&carrier.hessian, &mut damping)?;
        let step = crate::solve_cholesky(&lower, &carrier.gradient)?;
        let starting_nll = carrier.conditional_nll;
        let mut alpha = 1.0_f64;
        loop {
            let candidate: Vec<f64> = point
                .iter()
                .zip(&step)
                .map(|(p, s)| p - alpha * s)
                .collect();
            let candidate_carrier = conditional_nll_occasion_aware_gradient_hessian(
                model, subject, schedule, &candidate,
            )?;
            if candidate_carrier.conditional_nll <= starting_nll || alpha < 1e-8 {
                point = candidate;
                carrier = candidate_carrier;
                break;
            }
            alpha *= 0.5;
        }
    }
    let mut final_damping = 0.0;
    let final_lower =
        mantra_model::cholesky_with_damping_floor(&carrier.hessian, &mut final_damping)?;
    let logdet = crate::logdet_from_cholesky(&final_lower);
    let laplace_nll =
        carrier.conditional_nll + 0.5 * logdet - 0.5 * n as f64 * (2.0 * std::f64::consts::PI).ln();
    Ok(OccasionAwareLaplaceResult {
        mode: point,
        conditional_nll: carrier.conditional_nll,
        laplace_nll,
        iterations,
        converged,
        gradient_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::occasions::build_subject_schedule;
    use crate::simulate_subject;
    use mantra_data::{compile_event_document, load_event_document, DoseTagValue};
    use mantra_model::{
        load_model_package, OccasionKey, OccasionRule, OccasionSharing, OccasionTrigger,
        PreBoundaryPolicy,
    };
    use mantra_types::SubjectId;
    use std::collections::BTreeMap;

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
            simulate_subject_occasion_aware(&plan, &subject, &schedule, &eta).unwrap();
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
        let predictions =
            simulate_subject_occasion_aware(&plan, &subject, &schedule, &latent).unwrap();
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
        let cl0 = 4.0 * 0.3_f64.exp();
        let v = 20.0;
        let ka = 1.2;
        let k0 = cl0 / v;
        let oral = |amount: f64, k: f64, ka: f64, v: f64, t: f64| -> f64 {
            amount * ka / (v * (ka - k)) * ((-k * t).exp() - (-ka * t).exp())
        };
        let expected0 = oral(100.0, k0, ka, v, 1.0);
        assert!(
            (predictions[0].prediction - expected0).abs() < 1e-9,
            "{} vs {expected0}",
            predictions[0].prediction
        );
        let cl1 = 4.0 * (-0.3_f64).exp();
        let k1 = cl1 / v;
        let expected1 = oral(100.0, k1, ka, v, 1.0);
        assert!(
            (predictions[1].prediction - expected1).abs() < 1e-9,
            "{} vs {expected1}",
            predictions[1].prediction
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
        assert!(
            simulate_subject_occasion_aware(&plan, &subject, &schedule, &[0.0, 0.0, 0.0])
                .unwrap_err()
                .to_string()
                .contains("latent dimension")
        );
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
            &plan, &subject, &schedule, &latent,
        )
        .unwrap();
        let value_at = |latent: &[f64]| -> Vec<f64> {
            simulate_subject_occasion_aware(&plan, &subject, &schedule, latent)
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
                    &plan, &subject, &schedule, &plus,
                )
                .unwrap();
            let minus_sensitivities =
                simulate_subject_occasion_aware_with_second_order_sensitivities(
                    &plan, &subject, &schedule, &minus,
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
            conditional_nll_occasion_aware_gradient_hessian(&plan, &subject, &schedule, latent)
                .unwrap()
                .conditional_nll
        };
        let carrier =
            conditional_nll_occasion_aware_gradient_hessian(&plan, &subject, &schedule, &latent)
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

    /// Single dose (one occasion, K=1) followed by `observations` evenly spaced samples on the
    /// single-eta/single-kappa IV model — the RQ1 "sampling density" axis (issue #52 Stage 2).
    fn single_occasion_iv_subject(observations: usize) -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("s1".into()),
            events: std::iter::once(mantra_data::EventRecord {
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
                    subject: SubjectId("s1".into()),
                    time,
                    order: None,
                    source_row: i,
                    // Deterministic, plausible-looking concentrations; the exact values do not
                    // matter for an accuracy comparison between two methods evaluating the *same*
                    // likelihood, only that the design spans a fixed 9h window regardless of how
                    // many samples fall in it (density varies, span does not).
                    event: EventKind::Observation {
                        value: 5.0 * (-0.2 * time).exp(),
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
        let laplace =
            evaluate_subject_occasion_aware_laplace(plan, subject, schedule, 1e-8, 50).unwrap();
        assert!(laplace.converged, "{:?}", laplace);
        // reference_marginal_loglik_2d nests two 1D Simpson quadratures over standard-normal
        // (z1, z2), treating (eta, kappa) as the two coordinates of a diagonal (block-
        // independent) 2x2 covariance — omega and pi are separate blocks, so their joint
        // Cholesky is exactly diag(omega, pi).
        let data_nll = |eta: f64, kappa: f64| -> f64 {
            let latent = [eta, kappa];
            let predictions =
                simulate_subject_occasion_aware(plan, subject, schedule, &latent).unwrap();
            predictions
                .iter()
                .filter_map(|prediction| {
                    record_nll_derivatives(prediction, &plan.residual)
                        .unwrap()
                        .map(|(nll, _, _)| nll)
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
            let cl = 4.0 * (true_eta + kappa).exp();
            let (v, dose) = (20.0, 100.0);
            let k = cl / v;
            for i in 1..8 {
                let t = i as f64 * 0.5;
                events.push(mantra_data::EventRecord {
                    subject: SubjectId("s1".into()),
                    time: base_time + t,
                    order: None,
                    source_row: row,
                    event: EventKind::Observation {
                        value: dose / v * (-k * t).exp(),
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
        let laplace =
            evaluate_subject_occasion_aware_laplace(&plan, &subject, &schedule, 1e-8, 100).unwrap();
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
}
