//! Model and population builders for the multi-tier group-chain fitter (issue #81 axis 1 item
//! D1), shared by `group_chain_fit.rs`, `group_chain_uncertainty.rs` and the issue #231
//! characterization harness (`examples/fit_characterization.rs`).

#![allow(dead_code)]

use mantra_types::math;
use std::collections::BTreeMap;

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation, SeriesValue, SubjectEvents,
};
use mantra_fit::group_chain_fit::GroupChainFitConfig;
use mantra_fit::FitConfig;
use mantra_model::{
    AdministrationRoute, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
    ParameterDomain, ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
    RandomEffectLevel, RuntimePolicy, ScientificModel, SemanticId, StructuralComponent, Unit,
};
use mantra_types::SubjectId;

pub const TRUE_CL: f64 = 5.0;
pub const TRUE_V: f64 = 20.0;
pub const TRUE_SIGMA_ADD: f64 = 0.3;
pub const TRUE_OMEGA_VAR: f64 = 0.04;
pub const TRUE_SIGMA_SITE_VAR: f64 = 0.03;
pub const TRUE_SIGMA_STUDY_VAR: f64 = 0.09;
pub const N_STUDIES: usize = 4;
pub const N_SITES_PER_STUDY: usize = 3;
pub const N_SUBJECTS_PER_SITE: usize = 4;
pub const SAMPLE_TIMES: [f64; 3] = [0.5, 1.0, 4.0];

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

/// `with_study = true` declares both SITE (parent STUDY) and STUDY tiers (the real model);
/// `with_study = false` declares SITE only (the naive control) -- same individual-parameter
/// expression otherwise, so the two models differ only in whether STUDY's own variance has
/// anywhere to go but SITE's.
pub fn group_chain_model(
    cl: f64,
    v: f64,
    sigma_add: f64,
    omega_var: f64,
    sigma_site_var: f64,
    sigma_study_var: Option<f64>,
) -> ScientificModel {
    let mut random_effects = vec![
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
            covariance: vec![vec![sigma_site_var]],
            level: RandomEffectLevel::Group {
                covariate: SemanticId("SITE".into()),
                parent: sigma_study_var.map(|_| SemanticId("STUDY".into())),
            },
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        },
    ];
    let mut cl_args = vec![
        Expression::RandomEffect {
            id: SemanticId("ETA_CL".into()),
        },
        Expression::RandomEffect {
            id: SemanticId("KAPPA_SITE".into()),
        },
    ];
    if let Some(sigma_study_var) = sigma_study_var {
        random_effects.push(RandomEffectBlock {
            id: SemanticId("IOG_STUDY".into()),
            effects: vec![SemanticId("KAPPA_STUDY".into())],
            covariance: vec![vec![sigma_study_var]],
            level: RandomEffectLevel::Group {
                covariate: SemanticId("STUDY".into()),
                parent: None,
            },
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        });
        cl_args.push(Expression::RandomEffect {
            id: SemanticId("KAPPA_STUDY".into()),
        });
    }
    ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("group-chain-fit-test".into()),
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
        random_effects,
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
                            arg: Box::new(Expression::Add { args: cl_args }),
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

fn subject_events(id: &str, site: &str, study: &str, observations: &[f64]) -> SubjectEvents {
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
            value: Some(SeriesValue::Level(site.into())),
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
            value: Some(SeriesValue::Level(study.into())),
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
    let mut events = vec![site_covariate, study_covariate, dose];
    for (index, (&time, &value)) in SAMPLE_TIMES.iter().zip(observations).enumerate() {
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: 3 + index,
            event: EventKind::Observation { value },
        });
    }
    SubjectEvents {
        subject: SubjectId(id.into()),
        events,
    }
}

pub fn generate_population(seed: u64) -> SegmentedPopulation {
    let mut rng = Rng::new(seed);
    let mut subjects = Vec::with_capacity(N_STUDIES * N_SITES_PER_STUDY * N_SUBJECTS_PER_SITE);
    let mut site_labels = Vec::new();
    for study in 0..N_STUDIES {
        let study_label = format!("T{study}");
        let kappa_study = TRUE_SIGMA_STUDY_VAR.sqrt() * rng.normal();
        for site_in_study in 0..N_SITES_PER_STUDY {
            let site_label = format!("T{study}S{site_in_study}");
            site_labels.push(site_label.clone());
            let kappa_site = TRUE_SIGMA_SITE_VAR.sqrt() * rng.normal();
            for member in 0..N_SUBJECTS_PER_SITE {
                let eta_i = TRUE_OMEGA_VAR.sqrt() * rng.normal();
                let cl_i = TRUE_CL * math::exp(eta_i + kappa_site + kappa_study);
                let observations: Vec<f64> = SAMPLE_TIMES
                    .iter()
                    .map(|&t| {
                        let pred = one_compartment_bolus(cl_i, TRUE_V, 100.0, t);
                        (pred + TRUE_SIGMA_ADD * rng.normal()).max(0.01)
                    })
                    .collect();
                let id = format!("t{study}s{site_in_study}m{member}");
                subjects.push(subject_events(
                    &id,
                    &site_label,
                    &study_label,
                    &observations,
                ));
            }
        }
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: EventDeclarations {
            covariates: vec![
                CovariateDeclaration {
                    id: "SITE".into(),
                    value: DeclaredValueType::Categorical {
                        levels: site_labels,
                    },
                    missingness: MissingnessDeclaration::Forbidden,
                },
                CovariateDeclaration {
                    id: "STUDY".into(),
                    value: DeclaredValueType::Categorical {
                        levels: (0..N_STUDIES).map(|s| format!("T{s}")).collect(),
                    },
                    missingness: MissingnessDeclaration::Forbidden,
                },
            ],
            ..EventDeclarations::default()
        },
    }
}

pub fn fit_config() -> GroupChainFitConfig {
    GroupChainFitConfig {
        fit: FitConfig {
            max_iterations: 200,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    }
}

pub fn eta_policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 100,
        ..RuntimePolicy::default()
    }
}
