//! Models and populations the unit tests share.
use mantra_types::math;

use crate::*;
use mantra_data::{compile_events, EventKind, EventRecord};
use mantra_engine::PopulationEvaluation;
use mantra_model::MarginalApproximation;
use mantra_model::{
    load_model_package, AdministrationRoute, GenericOdeDosing, ObservationLikelihood,
    StructuralComponent,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{SemanticId, SubjectId};
use std::collections::BTreeSet;

/// Builds `perturbed_initial_model()` with ETA_CL's own variance held at its declared
/// (already-correct, `0.02`) value — a genuine held-nonzero declaration, since
/// `perturbed_initial_model`'s Omega already has zero CL/V cross-covariance.
pub(super) fn perturbed_initial_model_with_held_eta_cl() -> ExecutableModelPlan {
    let initial = perturbed_initial_model();
    let block_id = initial.model.random_effects[0].id.clone();
    let eta_cl_id = initial.model.random_effects[0].effects[0].clone();
    let request = mantra_model::held::HeldParameterRequest::new(vec![
        mantra_model::held::HeldTarget::RandomEffectGroup {
            block: block_id,
            effects: vec![eta_cl_id],
        },
    ]);
    let held = mantra_model::held::resolve_held_parameters(&initial.model, &request).unwrap();
    initial.with_held_parameters(&held).unwrap()
}

/// A two-eta (ETA_CL, ETA_V) IV-bolus one-compartment model, built the same way
/// `mantra-information`'s tests build one: drop the oral/absorption pieces off the shared
/// v1alpha1 fixture, then overwrite CL/V/Omega/residual to the requested values.
pub(super) fn iv_model(
    cl: f64,
    v: f64,
    omega: [[f64; 2]; 2],
    sigma_add: f64,
) -> ExecutableModelPlan {
    let bytes = include_bytes!("../../../../fixtures/one_compartment_oral.model.v1alpha1.json");
    let mut package = load_model_package(bytes).unwrap().package;
    package
        .scientific_model
        .parameters
        .retain(|parameter| parameter.id.0 != "Ka");
    package
        .scientific_model
        .individual_parameters
        .retain(|parameter| parameter.id.0 != "Ka_i");
    package.scientific_model.random_effects[0].effects.pop();
    package.scientific_model.random_effects[0].covariance =
        omega.iter().map(|row| row.to_vec()).collect();
    let StructuralComponent::OneCompartmentLinear {
        administration,
        absorption_rate,
        ..
    } = &mut package.scientific_model.components[0]
    else {
        unreachable!()
    };
    *administration = Some(AdministrationRoute::IvBolus);
    *absorption_rate = None;
    package
        .scientific_model
        .parameters
        .iter_mut()
        .find(|parameter| parameter.id.0 == "CL")
        .unwrap()
        .value = cl;
    package
        .scientific_model
        .parameters
        .iter_mut()
        .find(|parameter| parameter.id.0 == "V")
        .unwrap()
        .value = v;
    package
        .scientific_model
        .parameters
        .retain(|parameter| parameter.id.0 != "SIGMA_PROP");
    package
        .scientific_model
        .parameters
        .iter_mut()
        .find(|parameter| parameter.id.0 == "SIGMA_ADD")
        .unwrap()
        .value = sigma_add;
    package.scientific_model.endpoints[0].likelihood = ObservationLikelihood::AdditiveNormal {
        sigma_add: SemanticId("SIGMA_ADD".into()),
    };
    package.compile().unwrap()
}

/// Deterministic multi-subject IV-bolus data generated directly from the closed-form
/// one-compartment solution at known per-subject etas plus a fixed (non-random) additive
/// perturbation, so the residual scale is genuinely identifiable from the data rather than
/// driven to a degenerate near-zero optimum by noiseless observations.
pub(super) fn synthetic_population(
    cl: f64,
    v: f64,
    etas: &[(f64, f64)],
    sigma_add: f64,
    noise_units: &[f64],
) -> mantra_data::SegmentedPopulation {
    let dose = 100.0;
    let times = [0.5, 1.0, 2.0, 4.0, 8.0];
    let mut records = Vec::new();
    let mut source_row = 0;
    for (subject_index, (eta_cl, eta_v)) in etas.iter().enumerate() {
        let subject = SubjectId(format!("subject-{subject_index:02}"));
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time: 0.0,
            order: Some(0),
            source_row,
            event: EventKind::BolusDose { amount: dose },
        });
        source_row += 1;
        let cl_i = cl * math::exp(*eta_cl);
        let v_i = v * math::exp(*eta_v);
        let k = cl_i / v_i;
        for (time_index, time) in times.iter().enumerate() {
            let prediction = dose / v_i * math::exp(-k * time);
            let noise = noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: *time,
                order: None,
                source_row,
                event: EventKind::Observation {
                    value: prediction + sigma_add * noise,
                },
            });
            source_row += 1;
        }
    }
    compile_events(&records).unwrap()
}

pub(super) const ETAS: [(f64, f64); 6] = [
    (-0.20, 0.10),
    (-0.10, -0.10),
    (0.00, 0.15),
    (0.05, -0.05),
    (0.15, 0.05),
    (0.20, -0.15),
];
pub(super) const NOISE_UNITS: [f64; 5] = [-0.6, 0.3, 0.5, -0.3, 0.2];
pub(super) const TRUTH_CL: f64 = 4.0;
pub(super) const TRUTH_V: f64 = 20.0;
pub(super) const TRUTH_OMEGA: [[f64; 2]; 2] = [[0.05, 0.01], [0.01, 0.04]];
pub(super) const TRUTH_SIGMA_ADD: f64 = 0.1;

pub(super) fn truth_population() -> mantra_data::SegmentedPopulation {
    synthetic_population(TRUTH_CL, TRUTH_V, &ETAS, TRUTH_SIGMA_ADD, &NOISE_UNITS)
}

pub(super) fn perturbed_initial_model() -> ExecutableModelPlan {
    iv_model(3.2, 24.0, [[0.02, 0.0], [0.0, 0.02]], 0.4)
}

/// Rebuilds an `iv_model` at a `FitResult`'s fitted CL/V/Omega/SIGMA_ADD and computes the
/// exact population gradient there from scratch, independent of whatever gradient value the
/// optimizer itself last recorded internally.
pub(super) fn independently_recomputed_gradient_norm(
    result: &FitResult,
    population: &mantra_data::SegmentedPopulation,
    policy: &RuntimePolicy,
) -> f64 {
    let fitted_cl = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "CL")
        .unwrap()
        .value;
    let fitted_v = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "V")
        .unwrap()
        .value;
    let fitted_sigma_add = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "SIGMA_ADD")
        .unwrap()
        .value;
    let cov = &result.model.random_effects[0].covariance;
    let reconstructed = iv_model(
        fitted_cl,
        fitted_v,
        [[cov[0][0], cov[0][1]], [cov[1][0], cov[1][1]]],
        fitted_sigma_add,
    );
    let coordinates = read_coordinates(&reconstructed).unwrap();
    let true_gradient = full_gradient(
        &reconstructed,
        population,
        policy,
        MarginalApproximation::LaplaceContinuous,
        &coordinates,
        None,
        None,
    )
    .unwrap();
    joint_norm(&true_gradient)
}

pub(super) fn generic_ode_fixture() -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    let model = mantra_model::load_model_package(include_bytes!(
        "../../../../fixtures/two_compartment_iv_bolus.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let document = mantra_data::load_event_document(include_bytes!(
        "../../../../fixtures/two_compartment_iv_bolus.events.json"
    ))
    .unwrap()
    .document;
    (
        model,
        mantra_data::compile_event_document(&document).unwrap(),
    )
}

pub(super) fn converged_population_evaluation() -> PopulationEvaluation {
    PopulationEvaluation {
        frem: None,
        marginal_approximation: None,
        objective_name: "test".into(),
        status: mantra_engine::PopulationStatus::Converged,
        objective: Some(0.0),
        total_subjects: 0,
        evaluated_subjects: 0,
        failed_subjects: 0,
        subjects: Vec::new(),
        failures: Vec::new(),
        population_failure: None,
        source: None,
        objective_decomposition: None,
        latent_effects: Vec::new(),
    }
}

/// A one-compartment `GenericOde` model (small joint dimension: `p=2` fixed effects, `q=1`
/// eta), physically identical in structure to `mantra-engine::ode`'s own test fixture — built
/// independently here since that crate's test helpers are private. Deliberately small (not
/// the checked-in two-compartment fixture `mantra-information`'s `GenericOde` tests use): a
/// full fit loop's line search can call the population Laplace closure dozens of times per
/// outer iteration, and the two-compartment fixture's joint dimension (5) makes each such
/// call too slow for a fast test suite even with `mantra-engine::ode`'s symmetric-index
/// packing (issue #30 milestone 3) — this smaller fixture keeps the smoke test's wall-clock
/// reasonable while still exercising the same `GenericOde` dispatch path end to end.
pub(super) fn generic_ode_iv_model(
    cl: f64,
    v: f64,
    omega: f64,
    sigma_add: f64,
) -> ExecutableModelPlan {
    use mantra_model::{
        Endpoint, Expression, IndividualParameter, ObservationLikelihood, ParameterDomain,
        ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
        StructuralComponent,
    };
    use mantra_types::Unit;

    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        covariates: Vec::new(),
        id: SemanticId("M".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: cl,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("V".into()),
                value: v,
                unit: Unit::new("L").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_ADD".into()),
                value: sigma_add,
                unit: Unit::new("ng/mL").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![RandomEffectBlock {
            level: Default::default(),
            id: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
            covariance: vec![vec![omega]],
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        }],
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
                            arg: Box::new(Expression::RandomEffect {
                                id: SemanticId("ETA_CL".into()),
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
        components: vec![StructuralComponent::GenericOde {
            state_units: Default::default(),
            reactions: Vec::new(),
            history: Default::default(),
            initial_state: Default::default(),
            id: SemanticId("PK".into()),
            compartments: vec![SemanticId("Central".into())],
            derivatives: vec![Expression::Negate {
                arg: Box::new(Expression::Multiply {
                    args: vec![
                        Expression::Divide {
                            numerator: Box::new(Expression::Individual {
                                id: SemanticId("CL_i".into()),
                            }),
                            denominator: Box::new(Expression::Individual {
                                id: SemanticId("V_i".into()),
                            }),
                        },
                        Expression::State {
                            id: SemanticId("Central".into()),
                        },
                    ],
                }),
            }],
            dosing: GenericOdeDosing::Direct {
                dose_compartment: SemanticId("Central".into()),
            },
            assignments: Vec::new(),
            algebraic: Vec::new(),
            process_noise: None,
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::Compartment {
                id: SemanticId("Central".into()),
            },
            likelihood: ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
            },
        }],
        interface: None,
    };
    model.compile().unwrap()
}

/// `generic_ode_iv_model` with `CL` declared `domain: ParameterDomain::Real` instead of
/// `Positive` — regression coverage for issue #111 (`fit_natural_gradient`'s Fisher-
/// information metric for `GenericOde` models used a diffsol-native sensitivity path that
/// hardcoded the log-chart's `dp/dtheta = p` factor for every fixed effect, mis-scaling the
/// metric for any non-`Positive`/`Nonnegative` domain and, in `Real`'s case, freezing the
/// optimizer's step for that coordinate).
pub(super) fn generic_ode_iv_model_real_cl(
    cl: f64,
    v: f64,
    omega: f64,
    sigma_add: f64,
) -> ExecutableModelPlan {
    use mantra_model::{
        Endpoint, Expression, IndividualParameter, ObservationLikelihood, ParameterDomain,
        ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
        StructuralComponent,
    };
    use mantra_types::Unit;

    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        covariates: Vec::new(),
        id: SemanticId("M".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: cl,
                unit: Unit::new("L/h").unwrap(),
                domain: ParameterDomain::Real,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("V".into()),
                value: v,
                unit: Unit::new("L").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_ADD".into()),
                value: sigma_add,
                unit: Unit::new("ng/mL").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![RandomEffectBlock {
            level: Default::default(),
            id: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
            covariance: vec![vec![omega]],
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        }],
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
                            arg: Box::new(Expression::RandomEffect {
                                id: SemanticId("ETA_CL".into()),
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
        components: vec![StructuralComponent::GenericOde {
            state_units: Default::default(),
            reactions: Vec::new(),
            history: Default::default(),
            initial_state: Default::default(),
            id: SemanticId("PK".into()),
            compartments: vec![SemanticId("Central".into())],
            derivatives: vec![Expression::Negate {
                arg: Box::new(Expression::Multiply {
                    args: vec![
                        Expression::Divide {
                            numerator: Box::new(Expression::Individual {
                                id: SemanticId("CL_i".into()),
                            }),
                            denominator: Box::new(Expression::Individual {
                                id: SemanticId("V_i".into()),
                            }),
                        },
                        Expression::State {
                            id: SemanticId("Central".into()),
                        },
                    ],
                }),
            }],
            dosing: GenericOdeDosing::Direct {
                dose_compartment: SemanticId("Central".into()),
            },
            assignments: Vec::new(),
            algebraic: Vec::new(),
            process_noise: None,
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::Compartment {
                id: SemanticId("Central".into()),
            },
            likelihood: ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
            },
        }],
        interface: None,
    };
    model.compile().unwrap()
}

/// Deterministic multi-subject population generated directly from the closed-form
/// one-compartment solution at known per-subject etas plus a fixed additive perturbation —
/// same rationale as `synthetic_population` above (identifiable residual scale, no RNG).
pub(super) fn generic_ode_synthetic_population(
    cl: f64,
    v: f64,
    etas: &[f64],
    sigma_add: f64,
    noise_units: &[f64],
) -> mantra_data::SegmentedPopulation {
    let dose = 100.0;
    let times = [0.5, 1.0, 2.0, 4.0];
    let mut records = Vec::new();
    let mut source_row = 0;
    for (subject_index, eta_cl) in etas.iter().enumerate() {
        let subject = SubjectId(format!("subject-{subject_index:02}"));
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time: 0.0,
            order: Some(0),
            source_row,
            event: EventKind::BolusDose { amount: dose },
        });
        source_row += 1;
        let cl_i = cl * math::exp(*eta_cl);
        let k = cl_i / v;
        for (time_index, time) in times.iter().enumerate() {
            let prediction = dose * math::exp(-k * time);
            let noise = noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: *time,
                order: None,
                source_row,
                event: EventKind::Observation {
                    value: prediction + sigma_add * noise,
                },
            });
            source_row += 1;
        }
    }
    compile_events(&records).unwrap()
}

/// Same low-Fisher-info-subject recipe as [`test_dynamic_subject_retry_and_recovery`]'s
/// `no_retry_policy` case, but built to exercise a different code path: that test asserts on
/// `PopulationEvaluation`/`finalize_result`'s `permanently_excluded` accounting, while this one
/// asserts that the same hard per-subject failure, encountered inside an *intermediate*
/// `full_gradient`/closure evaluation (`FullImplicitClosure` is the default backend), is also
/// surfaced into `FitResult.boundary_diagnostics` via `InformationDecomposition.failed_subjects`
/// (issue #157) — not just silently dropped once at least one subject still succeeds.
pub(super) fn low_fisher_info_population() -> mantra_data::SegmentedPopulation {
    use mantra_data::{compile_events, EventKind, EventRecord};

    let mut records = Vec::new();
    let mut source_row = 0;
    let times = [0.5, 1.0, 2.0, 4.0, 8.0];
    let noise_units = NOISE_UNITS;

    for (subject_index, (eta_cl, eta_v)) in ETAS.iter().enumerate() {
        let subject = SubjectId(format!("subject-{subject_index:02}"));
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: subject.clone(),
            time: 0.0,
            order: Some(0),
            source_row,
            event: EventKind::BolusDose { amount: 100.0 },
        });
        source_row += 1;
        let cl_i = TRUTH_CL * math::exp(*eta_cl);
        let v_i = TRUTH_V * math::exp(*eta_v);
        let k = cl_i / v_i;
        for (time_index, time) in times.iter().enumerate() {
            let prediction = 100.0 / v_i * math::exp(-k * time);
            let noise = noise_units[(subject_index * times.len() + time_index) % noise_units.len()];
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: *time,
                order: None,
                source_row,
                event: EventKind::Observation {
                    value: prediction + TRUTH_SIGMA_ADD * noise,
                },
            });
            source_row += 1;
        }
    }

    let s6 = SubjectId("subject-06".into());
    records.push(EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: s6.clone(),
        time: 0.0,
        order: Some(0),
        source_row,
        event: EventKind::BolusDose { amount: 60.0 },
    });
    source_row += 1;
    let cl_6 = TRUTH_CL;
    let v_6 = TRUTH_V;
    let k_6 = cl_6 / v_6;
    for (time_index, time) in times.iter().enumerate() {
        let prediction = 60.0 / v_6 * math::exp(-k_6 * time);
        let noise = noise_units[time_index % noise_units.len()];
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: s6.clone(),
            time: *time,
            order: None,
            source_row,
            event: EventKind::Observation {
                value: prediction + TRUTH_SIGMA_ADD * noise,
            },
        });
        source_row += 1;
    }

    compile_events(&records).unwrap()
}

/// The first `n` subjects of issue #110's `box_cox`-declared truth-recovery fixture, started
/// from that study's perturbed start (`lambda = 0.2`).
pub(super) fn box_cox_declared_fixture(
    n: usize,
) -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    let plan = load_model_package(include_bytes!(
        "../../../../validation/random_effect_transforms/reports/shash_skew_only.declared_box_cox.perturbed_start.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let document = mantra_data::load_event_document(include_bytes!(
        "../../../../validation/random_effect_transforms/fixtures/shash_skew_only.events.json"
    ))
    .unwrap()
    .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let keep: BTreeSet<SubjectId> = population
        .subjects
        .iter()
        .take(n)
        .map(|subject| subject.subject.clone())
        .collect();
    let population = population.filter_subjects(|subject| keep.contains(&subject.subject));
    (plan, population)
}
