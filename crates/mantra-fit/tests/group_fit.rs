//! Issue #81 axis 1, phase 4b-ii-E: the group-hub production fit entry point
//! (`mantra_fit::group_fit::fit_trust_region_group`).
//!
//! Generates a synthetic multi-group cohort under the model's own kernel (no model
//! misspecification confound) with a plain, MANTRA-independent xorshift RNG (the same convention
//! `crates/mantra-fit/tests/support/nested_group_hub.rs` and
//! `crates/mantra-engine/tests/mbma_order_statistic_summary.rs` use), fits from a deliberately
//! perturbed start, and checks the fit converges and recovers every parameter closer to the truth
//! than the perturbed start -- not merely that it runs without panicking.

use mantra_types::math;
use std::collections::BTreeMap;

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation, SeriesValue, SubjectEvents,
};
use mantra_fit::group_fit::{fit_trust_region_group, GroupFitConfig};
use mantra_fit::FitConfig;
use mantra_model::{
    AdministrationRoute, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
    ParameterDomain, ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
    RandomEffectLevel, RuntimePolicy, ScientificModel, SemanticId, StructuralComponent, Unit,
};
use mantra_types::SubjectId;

const TRUE_CL: f64 = 5.0;
const TRUE_V: f64 = 20.0;
const TRUE_SIGMA_ADD: f64 = 0.3;
const TRUE_OMEGA_VAR: f64 = 0.04;
const TRUE_SIGMA_GROUP_VAR: f64 = 0.09;
const N_GROUPS: usize = 4;
const SUBJECTS_PER_GROUP: usize = 3;
const SAMPLE_TIMES: [f64; 3] = [0.5, 1.0, 4.0];

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn uniform(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        (x >> 11) as f64 / (1_u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

fn one_compartment_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
    (dose / v) * math::exp(-(cl / v) * t)
}

fn group_model(
    cl: f64,
    v: f64,
    sigma_add: f64,
    omega_var: f64,
    sigma_group_var: f64,
) -> ScientificModel {
    ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("group-fit-test".into()),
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
                id: SemanticId("SIGMA".into()),
                value: sigma_add,
                unit: Unit::new("mg/L").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![
            RandomEffectBlock {
                id: SemanticId("IIV_CL".into()),
                effects: vec![SemanticId("ETA_CL".into())],
                covariance: vec![vec![omega_var]],
                level: RandomEffectLevel::Subject,
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            },
            RandomEffectBlock {
                id: SemanticId("IOG_SITE".into()),
                effects: vec![SemanticId("KAPPA_SITE".into())],
                covariance: vec![vec![sigma_group_var]],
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
            initial_state: BTreeMap::new(),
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
    }
}

fn subject_events(id: &str, site: &str, observations: &[f64]) -> SubjectEvents {
    let covariate = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: Some(-1),
        source_row: 0,
        event: EventKind::CovariateValue {
            covariate: "SITE".into(),
            value: Some(SeriesValue::Level(site.into())),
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
    let mut events = vec![covariate, dose];
    for (index, (&time, &value)) in SAMPLE_TIMES.iter().zip(observations).enumerate() {
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: 2 + index,
            event: EventKind::Observation { value },
        });
    }
    SubjectEvents {
        subject: SubjectId(id.into()),
        events,
    }
}

fn generate_population(seed: u64) -> SegmentedPopulation {
    let mut rng = Rng::new(seed);
    let mut subjects = Vec::with_capacity(N_GROUPS * SUBJECTS_PER_GROUP);
    for group in 0..N_GROUPS {
        let site = format!("S{group}");
        let kappa_g = TRUE_SIGMA_GROUP_VAR.sqrt() * rng.normal();
        for member in 0..SUBJECTS_PER_GROUP {
            let eta_i = TRUE_OMEGA_VAR.sqrt() * rng.normal();
            let cl_i = TRUE_CL * math::exp(eta_i + kappa_g);
            let observations: Vec<f64> = SAMPLE_TIMES
                .iter()
                .map(|&t| {
                    let pred = one_compartment_bolus(cl_i, TRUE_V, 100.0, t);
                    (pred + TRUE_SIGMA_ADD * rng.normal()).max(0.01)
                })
                .collect();
            let id = format!("g{group}s{member}");
            subjects.push(subject_events(&id, &site, &observations));
        }
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: EventDeclarations {
            covariates: vec![CovariateDeclaration {
                id: "SITE".into(),
                value: DeclaredValueType::Categorical {
                    levels: (0..N_GROUPS).map(|g| format!("S{g}")).collect(),
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..EventDeclarations::default()
        },
    }
}

#[test]
fn fit_converges_and_recovers_every_parameter_closer_to_truth_than_the_perturbed_start() {
    let population = generate_population(0x9E37_79B9_7F4A_7C15);
    // Deliberately off in every block: fixed effect, omega, and sigma_group all start far from
    // the generating truth.
    let start = group_model(3.0, TRUE_V, 0.6, 0.16, 0.25)
        .compile()
        .expect("perturbed-start model compiles");
    let config = GroupFitConfig {
        fit: FitConfig {
            max_iterations: 60,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    };
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 100,
        ..RuntimePolicy::default()
    };
    let result = fit_trust_region_group(&start, &population, &policy, &config)
        .expect("the group-hub fit runs to completion");

    assert!(
        result.converged,
        "expected convergence within the iteration budget: {:?}",
        result.iterations.last()
    );
    // Fails under: a trust-region model without the log-determinant curvature, which crept along
    // the variance directions and was stopped by a relative plateau rule two orders of magnitude
    // above the gradient tolerance (issue #231).
    let final_gradient_norm = result.iterations.last().unwrap().gradient_norm;
    assert!(
        final_gradient_norm < config.fit.gradient_tolerance,
        "the fit should stop on its gradient tolerance, not on a plateau: {final_gradient_norm}"
    );
    assert_eq!(result.group_count, N_GROUPS);
    assert!(result.group_closures.iter().all(|g| g.converged));

    let cl_fit = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "CL")
        .unwrap()
        .value;
    let sigma_fit = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "SIGMA")
        .unwrap()
        .value;
    let omega_fit = result
        .model
        .random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Subject))
        .unwrap()
        .covariance[0][0];
    let sigma_group_fit = result
        .model
        .random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Group { .. }))
        .unwrap()
        .covariance[0][0];

    assert!(
        (cl_fit - TRUE_CL).abs() < (3.0_f64 - TRUE_CL).abs(),
        "CL should move closer to {TRUE_CL} than the start (3.0): fitted {cl_fit}"
    );
    assert!(
        (cl_fit - TRUE_CL).abs() / TRUE_CL < 0.3,
        "CL should recover within 30% of {TRUE_CL}: fitted {cl_fit}"
    );
    assert!(
        (sigma_fit - TRUE_SIGMA_ADD).abs() < (0.6_f64 - TRUE_SIGMA_ADD).abs(),
        "SIGMA should move closer to {TRUE_SIGMA_ADD} than the start (0.6): fitted {sigma_fit}"
    );
    assert!(
        (omega_fit - TRUE_OMEGA_VAR).abs() < (0.16_f64 - TRUE_OMEGA_VAR).abs(),
        "omega variance should move closer to {TRUE_OMEGA_VAR} than the start (0.16): fitted \
{omega_fit}"
    );
    assert!(
        (sigma_group_fit - TRUE_SIGMA_GROUP_VAR).abs() < (0.25_f64 - TRUE_SIGMA_GROUP_VAR).abs(),
        "sigma_group variance should move closer to {TRUE_SIGMA_GROUP_VAR} than the start (0.25): \
fitted {sigma_group_fit}"
    );

    // The objective must have genuinely decreased across the fit, not just terminated.
    let first_objective = result.iterations.first().unwrap().objective;
    assert!(
        result.objective < first_objective,
        "objective should decrease: {first_objective} -> {}",
        result.objective
    );
}

#[test]
fn a_chained_group_model_is_rejected_by_name() {
    use mantra_model::{CompiledGroupTier, ExecutableModelPlan};

    let population = generate_population(1);
    let mut plan: ExecutableModelPlan = group_model(
        TRUE_CL,
        TRUE_V,
        TRUE_SIGMA_ADD,
        TRUE_OMEGA_VAR,
        TRUE_SIGMA_GROUP_VAR,
    )
    .compile()
    .unwrap();
    // Synthesize a (structurally invalid but sufficient for this guard check) second tier so
    // `group_chain.len() != 1` without needing a second real covariate/model.
    let second_tier = CompiledGroupTier {
        group_effect_ids: plan.group_chain[0].group_effect_ids.clone(),
        sigma_group: plan.group_chain[0].sigma_group.clone(),
        covariate: plan.group_chain[0].covariate.clone(),
        parent: None,
    };
    plan.group_chain.push(second_tier);
    let config = GroupFitConfig {
        fit: FitConfig::default(),
        logdet_step: 1e-4,
    };
    let policy = RuntimePolicy::default();
    let error = fit_trust_region_group(&plan, &population, &policy, &config)
        .expect_err("a chained/multi-tier group plan must be rejected, not silently fit");
    assert!(error.to_string().contains("unparented"), "{error}");
}

/// Issue #81 axis 3 phase 9d: a Subject-level residual-effect binding now fits end to end through
/// this experimental fitter (phase 5 only proved it was rejected rather than silently unapplied;
/// phase 9a/9c built the real support).
#[test]
fn fits_a_subject_level_residual_effect_binding() {
    use mantra_model::{ExecutableModelPlan, ResidualEffectBinding};

    let population = generate_population(1);
    let mut model = group_model(
        TRUE_CL,
        TRUE_V,
        TRUE_SIGMA_ADD,
        TRUE_OMEGA_VAR,
        TRUE_SIGMA_GROUP_VAR,
    );
    model.residual_effects.push(ResidualEffectBinding {
        id: SemanticId("ROG_SIGMA".into()),
        scale: SemanticId("SIGMA".into()),
        effect: SemanticId("ETA_CL".into()),
    });
    let plan: ExecutableModelPlan = model.compile().unwrap();
    let config = GroupFitConfig {
        fit: FitConfig::default(),
        logdet_step: 1e-4,
    };
    let policy = RuntimePolicy::default();
    let result = fit_trust_region_group(&plan, &population, &policy, &config)
        .expect("a Subject-level residual-effect binding should fit end to end");
    assert!(
        result.converged,
        "fit did not converge: {:?}",
        result.iterations.last()
    );
}

/// The `Group`-level sibling of the test above (`SIGMA` bound to the group-level `KAPPA_SITE`) —
/// the genuinely new capability this phase adds, verified end to end through the real fitter.
#[test]
fn fits_a_group_level_residual_effect_binding() {
    use mantra_model::{ExecutableModelPlan, ResidualEffectBinding};

    let population = generate_population(1);
    let mut model = group_model(
        TRUE_CL,
        TRUE_V,
        TRUE_SIGMA_ADD,
        TRUE_OMEGA_VAR,
        TRUE_SIGMA_GROUP_VAR,
    );
    model.residual_effects.push(ResidualEffectBinding {
        id: SemanticId("ROG_SIGMA".into()),
        scale: SemanticId("SIGMA".into()),
        effect: SemanticId("KAPPA_SITE".into()),
    });
    let plan: ExecutableModelPlan = model.compile().unwrap();
    assert_eq!(
        plan.residual_effect_bindings[0].level,
        mantra_model::ResidualEffectLevel::Group(0)
    );
    let config = GroupFitConfig {
        fit: FitConfig::default(),
        logdet_step: 1e-4,
    };
    let policy = RuntimePolicy::default();
    let result = fit_trust_region_group(&plan, &population, &policy, &config)
        .expect("a Group-level residual-effect binding should fit end to end");
    assert!(
        result.converged,
        "fit did not converge: {:?}",
        result.iterations.last()
    );
}

/// A population prior (issue #202) in the group fitter: an inverse-Wishart on the site variance
/// and a tight normal on CL move the fit off the likelihood's optimum toward the prior, and the
/// result records the objective's parts.
#[test]
fn a_population_prior_moves_the_group_fit_and_is_recorded() {
    let population = generate_population(0x9E37_79B9_7F4A_7C15);
    let start = group_model(3.0, TRUE_V, 0.6, 0.16, 0.25).compile().unwrap();
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 100,
        ..RuntimePolicy::default()
    };
    let config =
        |prior: Option<mantra_fit::population_prior::PopulationPriorDocument>| GroupFitConfig {
            fit: FitConfig {
                max_iterations: 80,
                gradient_tolerance: 1e-4,
                population_prior: prior.map(Box::new),
                ..FitConfig::default()
            },
            logdet_step: 1e-4,
        };
    let mle = fit_trust_region_group(&start, &population, &policy, &config(None)).unwrap();
    assert!(mle.population_prior.is_none());
    let prior_cl = 4.0_f64;
    let document = serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": [
            {"kind": "inverse_wishart", "block": "IOG_SITE", "effects": ["KAPPA_SITE"],
             "input": {"convention": "mode", "matrix": [[0.01]], "df": 60.0}},
            {"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
             "family": {"kind": "normal", "mean": math::ln(prior_cl), "dispersion": {"sd": 0.02}}}
        ]
    }))
    .unwrap();
    let map =
        fit_trust_region_group(&start, &population, &policy, &config(Some(document))).unwrap();
    assert!(map.converged, "{:?}", map.iterations.last());
    let record = map.population_prior.as_ref().unwrap();
    assert_eq!(record.components.total, map.objective);
    let value = |result: &[mantra_model::PopulationParameter], id: &str| {
        result.iter().find(|p| p.id.0 == id).unwrap().value
    };
    let site = |model: &ScientificModel| {
        model
            .random_effects
            .iter()
            .find(|b| b.id.0 == "IOG_SITE")
            .unwrap()
            .covariance[0][0]
    };
    let (cl_mle, cl_map) = (
        value(&mle.model.parameters, "CL"),
        value(&map.model.parameters, "CL"),
    );
    assert!(
        (cl_map - prior_cl).abs() < (cl_mle - prior_cl).abs(),
        "CL {cl_mle} -> {cl_map}, prior {prior_cl}"
    );
    assert!(
        (site(&map.model) - 0.01).abs() < (site(&mle.model) - 0.01).abs(),
        "site variance {} -> {}",
        site(&mle.model),
        site(&map.model)
    );
}
