//! Issue #81 axis 3: the shared model/population fixtures for a residual-effect binding, in two
//! variants. **Variant A** ("dual-purpose"): `ETA_CL` drives both `CL_i` and `SIGMA_PROP` — the
//! between-study residual-heterogeneity scenario the binding grammar was built for, and the case
//! that most stress-tests the implementation (`pred` and the residual scale share the same latent
//! coordinate). **Variant B** ("independent-effect", phase 11): `ETA_CL` stays purely structural; a
//! separate, uncorrelated `ETA_SIGMA` block is referenced *only* by the residual binding, so
//! `d(pred)/d(ETA_SIGMA) == 0` everywhere — this stresses whether any part of the implementation
//! implicitly assumed the bound effect also drives the mean (e.g. an IFT Jacobian solve dividing by
//! a mean-sensitivity quantity that happens to be zero here). Both variants share one naive control
//! (`naive_model`): a plain `proportional_normal` model with only `ETA_CL`, no `ETA_SIGMA`, no
//! `residual_effects` — what an analyst unaware of the heterogeneity would fit either way. Shared by
//! `residual_effect_binding_fit.rs` (guard/convergence smoke tests, per optimizer),
//! `residual_effect_binding_recovery.rs` (the per-commit recovery test), and
//! `examples/residual_effect_binding_recovery_evidence.rs` (the committed recovery evidence), so
//! committed evidence and per-commit assertions run identical code — mirroring `support/mbma.rs`'s
//! exact role.

#![allow(dead_code)]
use mantra_types::math;

use std::collections::BTreeMap;

use mantra_data::{DoseAdministration, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_model::{
    AdministrationRoute, Endpoint, ExecutableModelPlan, Expression, IndividualParameter,
    ObservationLikelihood, ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
    RandomEffectBlock, RandomEffectLevel, ResidualEffectBinding, ScientificModel, SemanticId,
    StructuralComponent, Unit,
};
use mantra_types::SubjectId;

pub const TRUE_CL: f64 = 4.0;
pub const TRUE_V: f64 = 20.0;
pub const TRUE_SIGMA_PROP: f64 = 0.15;
pub const TRUE_OMEGA_CL: f64 = 0.25;
/// Variant B's independent residual-only random effect's variance.
pub const TRUE_OMEGA_SIGMA: f64 = 0.2;
pub const DOSE: f64 = 100.0;
pub const TIMES: [f64; 4] = [0.5, 2.0, 4.0, 8.0];
pub const N_SUBJECTS: usize = 40;
/// Variant B needs more subjects than Variant A's `N_SUBJECTS`: fitting the *full* (correlated)
/// 2x2 `ETA_CL`/`ETA_SIGMA` covariance (the executable subset has no "declared diagonal-only"
/// structural constraint) leaves the cross term weakly identified at `N_SUBJECTS`, which measurably
/// biases the marginal `OMEGA_SIGMA` recovery (found while scoping this phase: +34% at
/// `N_SUBJECTS`, ~2% at `N_SUBJECTS_VARIANT_B`) even though `CL`/`V`/`SIGMA_PROP` are unaffected.
pub const N_SUBJECTS_VARIANT_B: usize = 150;

pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }
    pub fn uniform(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        (x >> 11) as f64 / (1_u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

pub fn one_compartment_iv_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
    (dose / v) * math::exp(-(cl / v) * t)
}

/// **Variant A** ("dual-purpose"): `ETA_CL` drives both the structural `CL_i` and (via the
/// residual-effect binding) the proportional-error scale `SIGMA_PROP`.
pub fn binding_model(cl: f64, v: f64, sigma_prop: f64, omega_cl: f64) -> ScientificModel {
    ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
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
            likelihood: ObservationLikelihood::ProportionalNormal {
                sigma_prop: SemanticId("SIGMA_PROP".into()),
            },
        }],
        covariates: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        residual_effects: vec![ResidualEffectBinding {
            id: SemanticId("ROG_SIGMA_PROP".into()),
            scale: SemanticId("SIGMA_PROP".into()),
            effect: SemanticId("ETA_CL".into()),
        }],
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        interface: None,
    }
}

/// The shared naive control for both variants: a plain `proportional_normal` model with only
/// `ETA_CL`, no `ETA_SIGMA`, no `residual_effects` declared.
pub fn naive_model(cl: f64, v: f64, sigma_prop: f64, omega_cl: f64) -> ScientificModel {
    let mut model = binding_model(cl, v, sigma_prop, omega_cl);
    model.residual_effects = Vec::new();
    model
}

/// **Variant B** ("independent-effect"): `ETA_CL` stays purely structural (drives `CL_i` only); a
/// new, uncorrelated `ETA_SIGMA` effect is referenced only by the residual binding —
/// `sigma_prop_i = SIGMA_PROP * exp(ETA_SIGMA)`, with `d(pred)/d(ETA_SIGMA) == 0` everywhere. The
/// executable subset requires exactly one Subject-level `RandomEffectBlock`, so both effects live
/// in that one block with a diagonal (uncorrelated) 2x2 covariance, not as two separate blocks.
pub fn binding_model_variant_b(
    cl: f64,
    v: f64,
    sigma_prop: f64,
    omega_cl: f64,
    omega_sigma: f64,
) -> ScientificModel {
    let mut model = naive_model(cl, v, sigma_prop, omega_cl);
    model.random_effects[0]
        .effects
        .push(SemanticId("ETA_SIGMA".into()));
    model.random_effects[0].covariance = vec![vec![omega_cl, 0.0], vec![0.0, omega_sigma]];
    model.residual_effects = vec![ResidualEffectBinding {
        id: SemanticId("ROG_SIGMA_PROP".into()),
        scale: SemanticId("SIGMA_PROP".into()),
        effect: SemanticId("ETA_SIGMA".into()),
    }];
    model
}

pub fn omega_cl(model: &ScientificModel) -> f64 {
    model.random_effects[0].covariance[0][0]
}

/// Variant B's `ETA_SIGMA` is the second effect in the one Subject-level block
/// `binding_model_variant_b` builds, at diagonal index 1.
pub fn omega_sigma(model: &ScientificModel) -> f64 {
    model.random_effects[0].covariance[1][1]
}

pub fn param(model: &ScientificModel, id: &str) -> f64 {
    model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap_or_else(|| panic!("parameter {id} not found"))
        .value
}

pub fn simulate_population(seed: u64, n_subjects: usize) -> SegmentedPopulation {
    let mut rng = Rng::new(seed);
    let mut subjects = Vec::with_capacity(n_subjects);
    let mut total_records = 0;
    for i in 0..n_subjects {
        let eta_cl = rng.normal() * TRUE_OMEGA_CL.sqrt();
        let cl_i = TRUE_CL * math::exp(eta_cl);
        let sigma_eff = TRUE_SIGMA_PROP * math::exp(eta_cl);
        let subject_id = SubjectId(format!("s{i}"));
        let mut events = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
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
                record_values: Default::default(),
                nominal_time: None,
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

/// Variant B's own simulator: `ETA_CL` and `ETA_SIGMA` are drawn independently, `ETA_CL` driving
/// only `pred` and `ETA_SIGMA` driving only the noise scale.
pub fn simulate_population_variant_b(seed: u64, n_subjects: usize) -> SegmentedPopulation {
    let mut rng = Rng::new(seed);
    let mut subjects = Vec::with_capacity(n_subjects);
    let mut total_records = 0;
    for i in 0..n_subjects {
        let eta_cl = rng.normal() * TRUE_OMEGA_CL.sqrt();
        let eta_sigma = rng.normal() * TRUE_OMEGA_SIGMA.sqrt();
        let cl_i = TRUE_CL * math::exp(eta_cl);
        let sigma_eff = TRUE_SIGMA_PROP * math::exp(eta_sigma);
        let subject_id = SubjectId(format!("s{i}"));
        let mut events = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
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
                record_values: Default::default(),
                nominal_time: None,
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

/// A perturbed-start binding-aware model plus its simulated population, seeded reproducibly.
pub fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let population = simulate_population(0x5e51_1da1, N_SUBJECTS);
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

/// Variant B's own perturbed-start fixture, sibling of [`fixture`].
pub fn fixture_variant_b() -> (ExecutableModelPlan, SegmentedPopulation) {
    let population = simulate_population_variant_b(0x5e51_1da1, N_SUBJECTS_VARIANT_B);
    let model = binding_model_variant_b(
        TRUE_CL * 1.3,
        TRUE_V * 0.8,
        TRUE_SIGMA_PROP * 1.5,
        TRUE_OMEGA_CL * 1.5,
        TRUE_OMEGA_SIGMA * 1.5,
    )
    .compile()
    .unwrap();
    (model, population)
}
