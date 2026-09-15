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
};
use mantra_types::{MantraError, Result};

use crate::occasions::lower_for_execution;
use crate::occasions::SubjectOccasionSchedule;
use crate::{propagate, Prediction, PredictionRecordState, State};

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
}
