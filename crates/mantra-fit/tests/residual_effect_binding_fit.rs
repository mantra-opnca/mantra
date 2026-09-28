//! Issue #81 axis 3 phases 4a/4b: `mantra_fit::fit_with_optimizer(OptimizerKind::Rtr, ...)` reaches
//! a Subject-level residual-effect-binding-bearing model end to end (relaxed guard in
//! `fit_with_optimizer`/`fit_rtr`), while every other optimizer still rejects it by name.
//!
//! Not a full parameter-recovery study (that evidence lives in
//! `crates/mantra-fit/examples/residual_effect_binding_recovery.rs` and
//! `validation/nested_random_effects/README.md`) — this is the smallest test that would fail if
//! the guard were relaxed but the underlying objective were still silently wrong: a wrong
//! objective would either fail to converge or converge to a detectably non-stationary point, not
//! merely error out. Data are a small (40-subject) synthetic cohort simulated with a plain
//! xorshift RNG, mirroring the recovery example's own generator at a fraction of its scale.

use std::collections::BTreeMap;

use mantra_data::{DoseAdministration, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{
    AdministrationRoute, Endpoint, ExecutableModelPlan, Expression, IndividualParameter,
    ObservationLikelihood, ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
    RandomEffectBlock, RandomEffectLevel, ResidualEffectBinding, RuntimePolicy, ScientificModel,
    SemanticId, StructuralComponent, Unit,
};
use mantra_types::{MantraError, SubjectId};

const TRUE_CL: f64 = 4.0;
const TRUE_V: f64 = 20.0;
const TRUE_SIGMA_PROP: f64 = 0.15;
const TRUE_OMEGA_CL: f64 = 0.25;
const DOSE: f64 = 100.0;
const TIMES: [f64; 4] = [0.5, 2.0, 4.0, 8.0];
const N_SUBJECTS: usize = 40;

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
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
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn one_compartment_iv_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
    (dose / v) * (-(cl / v) * t).exp()
}

fn binding_model(cl: f64, v: f64, sigma_prop: f64, omega_cl: f64) -> ScientificModel {
    ScientificModel {
        id: SemanticId("residual-effect-binding-fit-smoke".into()),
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
                id: SemanticId("SIGMA_PROP".into()),
                value: sigma_prop,
                unit: Unit::new("1").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![RandomEffectBlock {
            id: SemanticId("IIV_CL".into()),
            effects: vec![SemanticId("ETA_CL".into())],
            covariance: vec![vec![omega_cl]],
            level: RandomEffectLevel::Subject,
            same: Vec::new(),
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
        components: vec![StructuralComponent::OneCompartmentLinear {
            id: SemanticId("PK".into()),
            administration: AdministrationRoute::IvBolus,
            clearance: SemanticId("CL_i".into()),
            volume: SemanticId("V_i".into()),
            absorption_rate: None,
            initial_state: BTreeMap::new(),
        }],
        endpoints: vec![Endpoint {
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::CentralConcentration,
            likelihood: ObservationLikelihood::ProportionalNormal {
                sigma_prop: SemanticId("SIGMA_PROP".into()),
            },
        }],
        covariates: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: vec![ResidualEffectBinding {
            id: SemanticId("ROG_SIGMA_PROP".into()),
            scale: SemanticId("SIGMA_PROP".into()),
            effect: SemanticId("ETA_CL".into()),
        }],
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
    }
}

fn simulate_population(seed: u64) -> SegmentedPopulation {
    let mut rng = Rng::new(seed);
    let mut subjects = Vec::with_capacity(N_SUBJECTS);
    let mut total_records = 0;
    for i in 0..N_SUBJECTS {
        let eta_cl = rng.normal() * TRUE_OMEGA_CL.sqrt();
        let cl_i = TRUE_CL * eta_cl.exp();
        let sigma_eff = TRUE_SIGMA_PROP * eta_cl.exp();
        let subject_id = SubjectId(format!("s{i}"));
        let mut events = vec![EventRecord {
            endpoint: None,
            subject: subject_id.clone(),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(DOSE),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        }];
        for (row, &t) in TIMES.iter().enumerate() {
            let pred = one_compartment_iv_bolus(cl_i, TRUE_V, DOSE, t);
            let noise = rng.normal() * sigma_eff * pred;
            let observed = (pred + noise).max(1e-6);
            events.push(EventRecord {
                endpoint: None,
                subject: subject_id.clone(),
                time: t,
                order: None,
                source_row: row + 1,
                event: EventKind::Observation { value: observed },
            });
        }
        total_records += events.len();
        subjects.push(SubjectEvents {
            subject: subject_id,
            events,
        });
    }
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: Default::default(),
    }
}

fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let population = simulate_population(0x5e51_1da1);
    // Fit starts from a perturbed point, not the truth used to simulate.
    let model = binding_model(
        TRUE_CL * 1.3,
        TRUE_V * 0.8,
        TRUE_SIGMA_PROP * 1.5,
        TRUE_OMEGA_CL * 1.5,
    )
    .compile()
    .unwrap();
    (model, population)
}

#[test]
fn fit_rtr_converges_to_a_stationary_point_on_a_subject_level_residual_effect_binding() {
    let (model, population) = fixture();
    let policy = RuntimePolicy::default();
    let config = FitConfig::default();

    let result = fit_with_optimizer(OptimizerKind::Rtr, &model, &population, &policy, &config)
        .expect("default Rtr optimizer now supports a Subject-level residual-effect binding");

    assert!(
        result.converged,
        "fit did not converge: {:?}",
        result.iterations.last()
    );
    let last = result.iterations.last().expect("at least one iteration");
    assert!(
        last.gradient_norm < 10.0 * config.gradient_tolerance,
        "gradient norm at the reported optimum is not near zero: {}",
        last.gradient_norm
    );
}

#[test]
fn non_rtr_optimizers_still_reject_a_subject_level_residual_effect_binding_by_name() {
    let (model, population) = fixture();
    let policy = RuntimePolicy::default();
    let config = FitConfig::default();

    for optimizer in [
        OptimizerKind::Lbfgs,
        OptimizerKind::Euclidean,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
        OptimizerKind::Rbfgs,
    ] {
        let result = fit_with_optimizer(optimizer, &model, &population, &policy, &config);
        match result {
            Err(MantraError::Unsupported(message)) => {
                assert!(message.contains("issue #81"), "{optimizer:?}: {message}");
            }
            other => panic!("{optimizer:?} must reject a residual-effect binding, got {other:?}"),
        }
    }
}
