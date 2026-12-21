//! Issue #81 axis 1 item D1: the multi-tier group-hub population closure
//! (`mantra_information::group_chain_population_closure`), mirroring
//! `group_population_closure.rs`'s own test file's finite-difference-of-the-objective check one
//! mechanism deeper (subject `eta` -> site `kappa_site` -> study `kappa_study`).

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::prior_whitened_curvature::BlockCurvature;
use mantra_information::{
    group_block_curvatures, group_chain_block_curvatures, group_chain_model_at_theta,
    group_chain_theta_coordinates, group_chain_theta_parameter_names, group_model_at_theta,
    group_theta_coordinates, population_group_chain_laplace_nll_closure,
    population_group_laplace_nll_closure,
};
use mantra_model::{
    AdministrationRoute, Endpoint, ExecutableModelPlan, Expression, IndividualParameter,
    ObservationLikelihood, ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
    RandomEffectBlock, RandomEffectLevel, RuntimePolicy, ScientificModel, SemanticId,
    StructuralComponent, Unit,
};
use mantra_types::SubjectId;

fn two_tier_model() -> ExecutableModelPlan {
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("group-chain-population-closure-test".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: 4.0,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("V".into()),
                value: 20.0,
                unit: Unit::new("L").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA".into()),
                value: 0.2,
                unit: Unit::new("mg/L").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![
            RandomEffectBlock {
                id: SemanticId("IIV_CL".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                level: RandomEffectLevel::Subject,
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
            RandomEffectBlock {
                id: SemanticId("IOG_SITE".into()),
                effects: vec![SemanticId("KAPPA_SITE".into())],
                covariance: vec![vec![0.04]],
                level: RandomEffectLevel::Group {
                    covariate: SemanticId("SITE".into()),
                    parent: Some(SemanticId("STUDY".into())),
                },
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
            RandomEffectBlock {
                id: SemanticId("IOG_STUDY".into()),
                effects: vec![SemanticId("KAPPA_STUDY".into())],
                covariance: vec![vec![0.02]],
                level: RandomEffectLevel::Group {
                    covariate: SemanticId("STUDY".into()),
                    parent: None,
                },
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
        ],
        individual_parameters: vec![
            IndividualParameter {
                id: SemanticId("CL_i".into()),
                unit: Unit::new("L/h").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        Expression::Fixed {
                            id: SemanticId("CL".into()),
                        },
                        Expression::Exp {
                            arg: Box::new(Expression::Add {
                                args: vec![
                                    Expression::RandomEffect {
                                        id: SemanticId("ETA_CL".into()),
                                    },
                                    Expression::RandomEffect {
                                        id: SemanticId("KAPPA_SITE".into()),
                                    },
                                    Expression::RandomEffect {
                                        id: SemanticId("KAPPA_STUDY".into()),
                                    },
                                ],
                            }),
                        },
                    ],
                },
            },
            IndividualParameter {
                id: SemanticId("V_i".into()),
                unit: Unit::new("L").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("V".into()),
                },
            },
        ],
        components: vec![StructuralComponent::OneCompartmentLinear {
            id: SemanticId("PK".into()),
            administration: Some(AdministrationRoute::IvBolus),
            routes: None,
            clearance: SemanticId("CL_i".into()),
            volume: SemanticId("V_i".into()),
            absorption_rate: None,
            initial_state: std::collections::BTreeMap::new(),
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::CentralConcentration,
            likelihood: ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA".into()),
            },
        }],
        covariates: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        interface: None,
    };
    model
        .compile()
        .expect("a group-chain-bearing model compiles")
}

fn subject(id: &str, site: &str, study: &str, dv: [f64; 2]) -> SubjectEvents {
    let site_covariate = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: Some(-2),
        source_row: 0,
        event: EventKind::CovariateValue {
            covariate: "SITE".into(),
            value: Some(mantra_data::SeriesValue::Level(site.into())),
            missing: None,
        },
    };
    let study_covariate = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: Some(-1),
        source_row: 1,
        event: EventKind::CovariateValue {
            covariate: "STUDY".into(),
            value: Some(mantra_data::SeriesValue::Level(study.into())),
            missing: None,
        },
    };
    let dose = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: None,
        source_row: 2,
        event: EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    };
    let observation_at = |time: f64, row: usize, value: f64| EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time,
        order: None,
        source_row: row,
        event: EventKind::Observation { value },
    };
    SubjectEvents {
        subject: SubjectId(id.into()),
        events: vec![
            site_covariate,
            study_covariate,
            dose,
            observation_at(1.0, 3, dv[0]),
            observation_at(4.0, 4, dv[1]),
        ],
    }
}

/// One study (T1), two sites (S1, S2), two subjects each -- hub_dimension == 3 (2 site instances +
/// 1 study instance).
fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let model = two_tier_model();
    let subjects = vec![
        subject("a1", "S1", "T1", [2.4, 0.9]),
        subject("a2", "S1", "T1", [2.0, 0.7]),
        subject("b1", "S2", "T1", [3.3, 1.6]),
        subject("b2", "S2", "T1", [3.1, 1.5]),
    ];
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    let population = SegmentedPopulation {
        subjects,
        total_records,
        declarations: EventDeclarations {
            covariates: vec![
                CovariateDeclaration {
                    id: "SITE".into(),
                    value: DeclaredValueType::Categorical {
                        levels: vec!["S1".into(), "S2".into()],
                    },
                    missingness: MissingnessDeclaration::Forbidden,
                },
                CovariateDeclaration {
                    id: "STUDY".into(),
                    value: DeclaredValueType::Categorical {
                        levels: vec!["T1".into()],
                    },
                    missingness: MissingnessDeclaration::Forbidden,
                },
            ],
            ..EventDeclarations::default()
        },
    };
    (model, population)
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-10,
        eta_max_iterations: 200,
        ..RuntimePolicy::default()
    }
}

/// A single, unparented SITE tier only -- no STUDY block -- for the depth-1 regression check
/// against `group_population_closure.rs`'s own (single-tier-only) functions.
fn single_tier_model() -> ExecutableModelPlan {
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("group-chain-population-closure-single-tier-test".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: 4.0,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("V".into()),
                value: 20.0,
                unit: Unit::new("L").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA".into()),
                value: 0.2,
                unit: Unit::new("mg/L").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![
            RandomEffectBlock {
                id: SemanticId("IIV_CL".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                level: RandomEffectLevel::Subject,
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
            RandomEffectBlock {
                id: SemanticId("IOG_SITE".into()),
                effects: vec![SemanticId("KAPPA_SITE".into())],
                covariance: vec![vec![0.04]],
                level: RandomEffectLevel::Group {
                    covariate: SemanticId("SITE".into()),
                    parent: None,
                },
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
        ],
        individual_parameters: vec![
            IndividualParameter {
                id: SemanticId("CL_i".into()),
                unit: Unit::new("L/h").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        Expression::Fixed {
                            id: SemanticId("CL".into()),
                        },
                        Expression::Exp {
                            arg: Box::new(Expression::Add {
                                args: vec![
                                    Expression::RandomEffect {
                                        id: SemanticId("ETA_CL".into()),
                                    },
                                    Expression::RandomEffect {
                                        id: SemanticId("KAPPA_SITE".into()),
                                    },
                                ],
                            }),
                        },
                    ],
                },
            },
            IndividualParameter {
                id: SemanticId("V_i".into()),
                unit: Unit::new("L").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("V".into()),
                },
            },
        ],
        components: vec![StructuralComponent::OneCompartmentLinear {
            id: SemanticId("PK".into()),
            administration: Some(AdministrationRoute::IvBolus),
            routes: None,
            clearance: SemanticId("CL_i".into()),
            volume: SemanticId("V_i".into()),
            absorption_rate: None,
            initial_state: std::collections::BTreeMap::new(),
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::CentralConcentration,
            likelihood: ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA".into()),
            },
        }],
        covariates: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        interface: None,
    };
    model
        .compile()
        .expect("a single-tier group-bearing model compiles")
}

fn single_tier_subject(id: &str, site: &str, dv: [f64; 2]) -> SubjectEvents {
    let site_covariate = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: Some(-1),
        source_row: 0,
        event: EventKind::CovariateValue {
            covariate: "SITE".into(),
            value: Some(mantra_data::SeriesValue::Level(site.into())),
            missing: None,
        },
    };
    let dose = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: None,
        source_row: 1,
        event: EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    };
    let observation_at = |time: f64, row: usize, value: f64| EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time,
        order: None,
        source_row: row,
        event: EventKind::Observation { value },
    };
    SubjectEvents {
        subject: SubjectId(id.into()),
        events: vec![
            site_covariate,
            dose,
            observation_at(1.0, 2, dv[0]),
            observation_at(4.0, 3, dv[1]),
        ],
    }
}

fn single_tier_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let model = single_tier_model();
    let subjects = vec![
        single_tier_subject("a1", "A", [2.4, 0.9]),
        single_tier_subject("a2", "A", [2.0, 0.7]),
        single_tier_subject("b1", "B", [3.3, 1.6]),
        single_tier_subject("b2", "B", [3.1, 1.5]),
    ];
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    let population = SegmentedPopulation {
        subjects,
        total_records,
        declarations: EventDeclarations {
            covariates: vec![CovariateDeclaration {
                id: "SITE".into(),
                value: DeclaredValueType::Categorical {
                    levels: vec!["A".into(), "B".into()],
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..EventDeclarations::default()
        },
    };
    (model, population)
}

#[test]
fn single_unparented_tier_matches_group_population_closure_within_tolerance() {
    let (model, population) = single_tier_fixture();
    let policy = policy();
    let logdet_step = 1e-4;

    let old = population_group_laplace_nll_closure(&model, &population, &policy, logdet_step, None)
        .unwrap();
    let new =
        population_group_chain_laplace_nll_closure(&model, &population, &policy, logdet_step, None)
            .unwrap();

    assert_eq!(old.group_closures.len(), new.unit_closures.len());
    assert!(
        (old.objective - new.objective).abs() < 1e-9,
        "{} vs {}",
        old.objective,
        new.objective
    );
    assert_eq!(
        group_theta_coordinates(&model).unwrap(),
        group_chain_theta_coordinates(&model).unwrap(),
        "at depth 1 the two theta layouts must coincide exactly"
    );
    for c in 0..old.gradient.len() {
        assert!(
            (old.gradient[c] - new.gradient[c]).abs() < 1e-6,
            "gradient[{c}]: {} vs {}",
            old.gradient[c],
            new.gradient[c]
        );
    }
    // Sanity that the model_at_theta round trip also agrees at depth 1.
    let theta = group_theta_coordinates(&model).unwrap();
    let via_old = group_model_at_theta(&model, &theta).unwrap();
    let via_new = group_chain_model_at_theta(&model, &theta).unwrap();
    assert_eq!(
        via_old.group_chain[0].sigma_group,
        via_new.group_chain[0].sigma_group
    );
}

#[test]
fn theta_names_append_one_sigma_block_per_tier() {
    let (model, _) = fixture();
    let names = group_chain_theta_parameter_names(&model);
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_count();
    // p + s + omega(1) + sigma_site(1) + sigma_study(1)
    assert_eq!(names.len(), p + s + 1 + 1 + 1);
    assert_eq!(names[p + s], "omega_log_cholesky_0_0");
    assert_eq!(names[p + s + 1], "sigma_tier0_log_cholesky_0_0");
    assert_eq!(names[p + s + 2], "sigma_tier1_log_cholesky_0_0");
    assert_eq!(
        group_chain_theta_coordinates(&model).unwrap().len(),
        names.len()
    );
}

#[test]
fn gradient_matches_finite_differences_of_the_closures_own_objective() {
    let (model, population) = fixture();
    let policy = policy();
    let logdet_step = 1e-4;
    let closure =
        population_group_chain_laplace_nll_closure(&model, &population, &policy, logdet_step, None)
            .unwrap();
    assert_eq!(closure.unit_closures.len(), 1, "one study, one unit");
    assert!(closure.unit_closures.iter().all(|u| u.converged));
    assert_eq!(closure.unit_closures[0].mode.len(), 3 + 4);

    let objective_at = |point: &[f64]| -> f64 {
        let perturbed = group_chain_model_at_theta(&model, point).unwrap();
        population_group_chain_laplace_nll_closure(
            &perturbed,
            &population,
            &policy,
            logdet_step,
            None,
        )
        .unwrap()
        .objective
    };
    let theta = group_chain_theta_coordinates(&model).unwrap();
    assert!((closure.objective - objective_at(&theta)).abs() < 1e-9);

    let step = 1e-4;
    for c in 0..theta.len() {
        let mut plus = theta.clone();
        plus[c] += step;
        let mut minus = theta.clone();
        minus[c] -= step;
        let fd = (objective_at(&plus) - objective_at(&minus)) / (2.0 * step);
        assert!(
            (closure.gradient[c] - fd).abs() < 5e-3 * (1.0 + fd.abs()),
            "gradient[{c}] = {} vs finite difference {fd}",
            closure.gradient[c]
        );
    }
}

// ---- issue #271: the prior-whitened curvature of the group and group-chain blocks --------------

/// The same plan with a residual standard deviation so large the data say nothing.
fn uninformative(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
    let mut model = plan.model.clone();
    model
        .parameters
        .iter_mut()
        .find(|parameter| parameter.id.0 == "SIGMA")
        .unwrap()
        .value = 1e6;
    model.compile().unwrap()
}

fn assert_block(block: &BlockCurvature, labels: &[&str], identity: bool) {
    let curvature = block.outcome.as_ref().unwrap();
    assert_eq!(block.coordinate_labels, labels);
    assert_eq!(curvature.curvature.eigenvalues.len(), labels.len());
    let reported = block.reported_log_determinant.unwrap();
    let recomputed = curvature.hessian_log_determinant.unwrap();
    assert!(
        (recomputed - reported).abs() < 1e-9 * reported.abs().max(1.0),
        "{}: {recomputed} vs {reported}",
        block.block
    );
    if identity {
        for value in &curvature.curvature.eigenvalues {
            assert!(
                (value - 1.0).abs() < 1e-8,
                "{}: {:?}",
                block.block,
                curvature.curvature.eigenvalues
            );
        }
    } else {
        assert!(curvature.curvature.smallest() > 1.0 - 1e-12);
    }
}

/// One unit, `[site S1; study T1; site S2; eta x 4]` (the hub is laid out in the order its
/// instances are first reached, not tier by tier), with the three variances 0.04, 0.02 and 0.09
/// all different: with data that say nothing the Hessian is the prior precision and the spectrum
/// is the identity only if every tier's covariance sits at its own hub offset.
#[test]
fn group_chain_blocks_whiten_each_tier_by_its_own_covariance() {
    let (plan, population) = fixture();
    for identity in [false, true] {
        let plan = if identity {
            uninformative(&plan)
        } else {
            plan.clone()
        };
        let closure =
            population_group_chain_laplace_nll_closure(&plan, &population, &policy(), 1e-4, None)
                .unwrap();
        let blocks =
            group_chain_block_curvatures(&plan, &population, &policy(), &closure.unit_closures);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].block, "T1");
        assert_block(
            &blocks[0],
            &[
                "KAPPA_SITE[SITE = S1]",
                "KAPPA_STUDY[STUDY = T1]",
                "KAPPA_SITE[SITE = S2]",
                "ETA_CL of a1",
                "ETA_CL of a2",
                "ETA_CL of b1",
                "ETA_CL of b2",
            ],
            identity,
        );
    }
}

/// One unparented tier: a block per site, `[kappa_site; eta_1; eta_2]`.
#[test]
fn group_blocks_whiten_each_tier_by_its_own_covariance() {
    let (plan, population) = single_tier_fixture();
    for identity in [false, true] {
        let plan = if identity {
            uninformative(&plan)
        } else {
            plan.clone()
        };
        let closure =
            population_group_laplace_nll_closure(&plan, &population, &policy(), 1e-4, None)
                .unwrap();
        let blocks = group_block_curvatures(&plan, &population, &policy(), &closure.group_closures);
        assert_eq!(blocks.len(), closure.group_closures.len());
        for (block, group) in blocks.iter().zip(&closure.group_closures) {
            let mut labels = vec!["KAPPA_SITE".to_string()];
            labels.extend(
                group
                    .member_subjects
                    .iter()
                    .map(|subject| format!("ETA_CL of {}", subject.0)),
            );
            let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
            assert_block(block, &labels, identity);
        }
    }
}
