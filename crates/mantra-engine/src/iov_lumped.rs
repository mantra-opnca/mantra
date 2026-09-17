//! Lumped-eta IOV execution (issue #183): reuses the occasion-boundary detection machinery in
//! [`crate::occasions`] purely to determine which of a `CompiledIovLumped` declaration's
//! `max_groups` etas is active for a given record, masking every other declared group's eta to
//! zero and re-evaluating the individual-parameter expression once per occasion segment. This is
//! deliberately independent of the occasion-level (kappa/Pi) execution path in
//! [`crate::occasion_execution`] — a model with `iov_lumped` declarations compiles with
//! `occasion_block: None`, so it never reaches that path, and this module never reaches
//! `occasion_execution`'s heavier machinery (Pi, marginalization, the composed latent-treatment
//! policy) either.
//!
//! Scope (research spike, issue #183): plain forward simulation only, for the one-compartment
//! analytical kernel only. Sensitivity/second-order/higher-order variants, and `generic_ode`
//! support, are deferred pending the decision-gate evidence this spike gathers (see
//! `validation/iov_lumped_eta/README.md`). Not part of the production optimizer/simulation
//! surface — unreachable from `mantra simulate`/`mantra fit`/`OptimizerKind` until that gate is
//! decided, same experimental status as `mantra-fit::occasion_fit`.

use mantra_data::SubjectEvents;
use mantra_model::{
    AdministrationRoute, CompiledComponent, CompiledIovLumped, DualNumber, ExecutableModelPlan,
    ForwardValue,
};
use mantra_types::{MantraError, Result};

use crate::occasions::{build_subject_schedule, lower_for_execution, SubjectOccasionSchedule};
use crate::{propagate, Prediction, PredictionRecordState, State};

/// Resolves `decl`'s occasion schedule for `subject`, purely for boundary detection (reusing
/// `crate::occasions::build_subject_schedule`, issue #52's own boundary-detection machinery).
/// Hard errors, rather than silently truncating or pooling, when the subject's realized occasion
/// count exceeds the model's declared `max_groups` (issue #183's fixed-max-K design assumption).
pub fn resolve_iov_lumped_schedule(
    decl: &CompiledIovLumped,
    subject: &SubjectEvents,
) -> Result<SubjectOccasionSchedule> {
    let schedule = build_subject_schedule(&decl.rule, subject)?;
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
    Ok(schedule)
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

/// Plain forward simulation for a model with one or more `iov_lumped` declarations (issue #183).
/// Requires the one-compartment analytical kernel (the only kernel this spike targets). Every
/// declaration must share one identical `rule` (`mantra_model`'s own `compile()`-time
/// restriction), so they resolve to the same occasion schedule and this needs only one
/// `lower_for_execution` pass; `model.iov_lumped[0]`'s schedule is used for boundary detection
/// and every other declaration's masking is applied at each segment using that same schedule's
/// active group.
pub fn simulate_subject_with_iov_lumped(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Result<Vec<Prediction>> {
    if model.iov_lumped.is_empty() {
        return Err(MantraError::Validation(
            "simulate_subject_with_iov_lumped requires at least one iov_lumped declaration; use \
crate::simulate_subject for a model without one"
                .into(),
        ));
    }
    let administration = match &model.kernel {
        CompiledComponent::OneCompartmentLinear(kernel) => kernel.administration,
        _ => {
            return Err(MantraError::Unsupported(
                "simulate_subject_with_iov_lumped is only implemented for the \
one_compartment_linear kernel (issue #183 research spike)"
                    .into(),
            ))
        }
    };
    if eta.len() != model.eta_dimension() {
        return Err(MantraError::Validation(format!(
            "eta dimension {} does not match model dimension {}",
            eta.len(),
            model.eta_dimension()
        )));
    }
    let schedule = resolve_iov_lumped_schedule(&model.iov_lumped[0], subject)?;
    let lowered = lower_for_execution(subject, &schedule)?;
    if lowered.events.events.is_empty() {
        return Ok(Vec::new());
    }
    let seed = |group: usize| -> Result<(ForwardValue, ForwardValue, Option<ForwardValue>)> {
        let mut masked = eta.to_vec();
        for decl in &model.iov_lumped {
            masked = masked_eta_for_segment(&masked, decl, group);
        }
        let individual = model.individual_values(&masked)?;
        Ok((
            ForwardValue::constant(individual.clearance, 0),
            ForwardValue::constant(individual.volume, 0),
            individual
                .absorption_rate
                .map(|value| ForwardValue::constant(value, 0)),
        ))
    };
    let mut active_group = lowered.record_group.first().copied().unwrap_or(0);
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
            // The interval ending at the switch belongs to the *outgoing* group: integrate it
            // under that group's parameters before reseeding, so a group's masked eta acts on
            // the whole of its own occasion (including the stretch after its last record) and
            // reaches later records only through carried-over state — mirroring
            // `occasion_execution::simulate_subject_occasion_aware`'s own group-switch handling.
            propagate(&mut state, record.time, &cl, &v, ka.as_ref())?;
            active_group = group;
            (cl, v, ka) = seed(active_group)?;
        }
        propagate(&mut state, record.time, &cl, &v, ka.as_ref())?;
        match &record.event {
            mantra_data::EventKind::OccasionSwitch { .. } => {}
            mantra_data::EventKind::Dose { .. } | mantra_data::EventKind::SeriesEvent { .. } => {
                unreachable!("unified doses and series events are lowered before this point")
            }
            mantra_data::EventKind::BolusDose { amount } => {
                if administration == AdministrationRoute::ExtravascularFirstOrder {
                    return Err(MantraError::Validation(
                        "bolus event used with extravascular model".into(),
                    ));
                }
                state.central = state.central.add(&ForwardValue::constant(*amount, 0));
            }
            mantra_data::EventKind::ExtravascularDose { amount } => {
                if administration != AdministrationRoute::ExtravascularFirstOrder {
                    return Err(MantraError::Validation(
                        "extravascular event used with non-extravascular model".into(),
                    ));
                }
                state.gut = state.gut.add(&ForwardValue::constant(*amount, 0));
            }
            mantra_data::EventKind::InfusionStart {
                rate,
                administration: event_administration,
            } => {
                match event_administration {
                    mantra_data::DoseAdministration::Iv => {
                        if administration != AdministrationRoute::Infusion {
                            return Err(MantraError::Validation(
                                "infusion event used with non-infusion model".into(),
                            ));
                        }
                    }
                    mantra_data::DoseAdministration::Extravascular => {
                        return Err(MantraError::Validation(
                            "finite-duration extravascular dose is not supported for \
one_compartment_linear (no zero-order absorption kernel); use an iv infusion or an instantaneous \
extravascular dose"
                                .into(),
                        ))
                    }
                }
                state.infusion_rate = state.infusion_rate.add(&ForwardValue::constant(*rate, 0));
            }
            mantra_data::EventKind::InfusionStop { rate, .. } => {
                if state.infusion_rate.value() + 1e-12 < *rate {
                    return Err(MantraError::Validation(
                        "infusion stop exceeds active rate".into(),
                    ));
                }
                state.infusion_rate =
                    ForwardValue::constant((state.infusion_rate.value() - rate).max(0.0), 0);
            }
            mantra_data::EventKind::Observation { value } => {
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
            mantra_data::EventKind::CensoredObservation { lloq } => {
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
            mantra_data::EventKind::MissingObservation => {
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
            mantra_data::EventKind::ExcludedObservation { value, reason } => {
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

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::DoseAdministration;
    use mantra_model::{
        AdministrationRoute, Endpoint, Expression, IndividualParameter, IovLumpedDeclaration,
        ObservationLikelihood, OccasionSharing, OccasionTrigger, ParameterDomain, ParameterRole,
        PopulationParameter, PreBoundaryPolicy, PredictionSource, RandomEffectBlock,
        ScientificModel, SemanticId, StructuralComponent,
    };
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
                id: SemanticId("PK".into()),
                administration: AdministrationRoute::IvBolus,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
            }],
            endpoints: vec![Endpoint {
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("sigma_add".into()),
                },
            }],
        };
        model.compile().unwrap()
    }

    fn dose(time: f64, source_row: usize) -> mantra_data::EventRecord {
        mantra_data::EventRecord {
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

    #[test]
    fn plain_simulate_subject_rejects_an_iov_lumped_model_rather_than_silently_summing() {
        let plan = test_model();
        let subject = subject_three_occasions();
        let eta = [0.0, 0.3, -0.4, 0.1];
        let error = crate::simulate_subject(
            &plan,
            &subject,
            &eta,
            mantra_model::GenericOdeSolverPolicy::default(),
        )
        .unwrap_err();
        assert!(matches!(error, mantra_types::MantraError::Unsupported(_)));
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
        let v = 50.0_f64 * eta[0].exp();
        let k = [
            5.0 * eta[1].exp() / v,
            5.0 * eta[2].exp() / v,
            5.0 * eta[3].exp() / v,
        ];
        let mut central = 100.0_f64; // t=0 dose, occasion 0 active
        let expected_t5 = central * (-k[0] * 5.0).exp() / v;
        central *= (-k[0] * 10.0).exp(); // decay 0 -> 10 (t=5 is a read, not a state mutation)
        central += 100.0; // t=10 dose, occasion 1 now active
        let expected_t15 = central * (-k[1] * 5.0).exp() / v;
        central *= (-k[1] * 10.0).exp(); // decay 10 -> 20
        central += 100.0; // t=20 dose, occasion 2 now active
        let expected_t25 = central * (-k[2] * 5.0).exp() / v;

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
}
