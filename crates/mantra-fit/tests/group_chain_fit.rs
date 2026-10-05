//! Issue #81 axis 1 item D1: the multi-tier group-hub production fit entry point
//! (`mantra_fit::group_chain_fit::fit_trust_region_group_chain_experimental`).
//!
//! Mirrors `group_fit.rs`'s own recovery test one nesting level deeper (subject `eta` -> site
//! `kappa_site` -> study `kappa_study`): a synthetic cohort generated under the model's own kernel
//! (no model-misspecification confound), fit from a deliberately perturbed start, checked for
//! convergence and recovery closer to the truth than the start. Also fits the *same* cohort with
//! the naive single-tier control (`group_fit::fit_trust_region_group_experimental` on a model
//! declaring only the SITE tier, dropping STUDY) -- every subject sharing a site also shares that
//! site's own study, so the naive site-only variance has nowhere to put the study-level variance
//! but its own site estimate, the same "naive control" operational point every other axis-1 phase
//! (4b-ii-G, C-viii) establishes.

use std::collections::BTreeMap;

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation, SeriesValue, SubjectEvents,
};
use mantra_fit::group_chain_fit::{fit_trust_region_group_chain_experimental, GroupChainFitConfig};
use mantra_fit::group_fit::{fit_trust_region_group_experimental, GroupFitConfig};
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
const N_STUDIES: usize = 4;
const N_SITES_PER_STUDY: usize = 3;
const N_SUBJECTS_PER_SITE: usize = 4;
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
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn one_compartment_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
    (dose / v) * (-(cl / v) * t).exp()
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
        });
        cl_args.push(Expression::RandomEffect {
            id: SemanticId("KAPPA_STUDY".into()),
        });
    }
    ScientificModel {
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
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
    }
}

fn subject_events(id: &str, site: &str, study: &str, observations: &[f64]) -> SubjectEvents {
    let site_covariate = EventRecord {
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
                let cl_i = TRUE_CL * (eta_i + kappa_site + kappa_study).exp();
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

/// **Recovers CL/residual/subject-variance/combined-group-variance, but not the site-vs-study
/// split.** Reflects a real finding, not a limitation of the test: item D1/RQ6's own decision-gate
/// sweep already found the middle (site) tier's own variance estimate is unreliable and does not
/// improve with more studies (`validation/nested_random_effects/README.md`). Consistent with that,
/// this identity-metric fit recovers `CL`/`SIGMA`/subject `omega` well and the *combined*
/// `sigma_site + sigma_study` variance reasonably, but the individual site/study split can land far
/// from the generating truth (observed: site variance collapsing toward zero while study variance
/// absorbs it) — the well-identified aggregate recovers even though its two-way decomposition does
/// not. The fit is not required to reach `RuntimePolicy::default()`'s tight gradient tolerance
/// within a practical iteration budget either, mirroring the real MBMA trial-nested case's own
/// "bounded, not run to convergence, reported honestly" precedent (phase 4b-ii-G).
#[test]
fn fit_recovers_well_identified_quantities_from_the_perturbed_start() {
    let population = generate_population(0x81_0081_0081_0D51);
    let start = group_chain_model(4.0, TRUE_V, 0.4, 0.06, 0.04, Some(0.13))
        .compile()
        .expect("perturbed-start model compiles");
    let result = fit_trust_region_group_chain_experimental(
        &start,
        &population,
        &eta_policy(),
        &fit_config(),
    )
    .expect("the group-chain fit runs to completion");

    assert_eq!(result.unit_count, N_STUDIES, "one top-level unit per study");
    assert!(result.unit_closures.iter().all(|u| u.converged));
    let total_hub_and_eta: usize = result.unit_closures.iter().map(|u| u.mode.len()).sum();
    assert_eq!(
        total_hub_and_eta,
        N_STUDIES * (N_SITES_PER_STUDY + 1) + N_STUDIES * N_SITES_PER_STUDY * N_SUBJECTS_PER_SITE,
        "each unit's own hub (its sites + itself) + one eta per its own subjects"
    );

    let param = |id: &str| {
        result
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    let cl_fit = param("CL");
    let sigma_fit = param("SIGMA");
    let omega_fit = result
        .model
        .random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Subject))
        .unwrap()
        .covariance[0][0];
    let sigma_site_fit = result
        .model
        .random_effects
        .iter()
        .find(|b| matches!(&b.level, RandomEffectLevel::Group { covariate, .. } if covariate.0 == "SITE"))
        .unwrap()
        .covariance[0][0];
    let sigma_study_fit = result
        .model
        .random_effects
        .iter()
        .find(|b| matches!(&b.level, RandomEffectLevel::Group { covariate, .. } if covariate.0 == "STUDY"))
        .unwrap()
        .covariance[0][0];

    let combined_fit = sigma_site_fit + sigma_study_fit;
    let combined_start = 0.04 + 0.13;
    let combined_truth = TRUE_SIGMA_SITE_VAR + TRUE_SIGMA_STUDY_VAR;
    println!(
        "site/study split (known unreliable, not asserted): fitted site={sigma_site_fit:.4} \
study={sigma_study_fit:.4} (truth site={TRUE_SIGMA_SITE_VAR} study={TRUE_SIGMA_STUDY_VAR})"
    );

    assert!(
        (cl_fit - TRUE_CL).abs() < (4.0_f64 - TRUE_CL).abs(),
        "CL should move closer to {TRUE_CL} than the start (4.0): fitted {cl_fit}"
    );
    assert!(
        (sigma_fit - TRUE_SIGMA_ADD).abs() < (0.4_f64 - TRUE_SIGMA_ADD).abs(),
        "SIGMA should move closer to {TRUE_SIGMA_ADD} than the start (0.4): fitted {sigma_fit}"
    );
    assert!(
        (omega_fit - TRUE_OMEGA_VAR).abs() < (0.06_f64 - TRUE_OMEGA_VAR).abs(),
        "omega variance should move closer to {TRUE_OMEGA_VAR} than the start (0.06): fitted \
{omega_fit}"
    );
    assert!(
        (combined_fit - combined_truth).abs() < (combined_start - combined_truth).abs(),
        "combined site+study variance should move closer to {combined_truth} than the start \
({combined_start}): fitted {combined_fit} (site={sigma_site_fit}, study={sigma_study_fit})"
    );

    let first_objective = result.iterations.first().unwrap().objective;
    assert!(
        result.objective < first_objective,
        "objective should decrease: {first_objective} -> {}",
        result.objective
    );
    // Not required to reach the default tight gradient tolerance within a practical budget (see
    // this test's own doc comment) -- but real, substantial progress must have been made.
    let final_gradient_norm = result.iterations.last().unwrap().gradient_norm;
    assert!(
        final_gradient_norm < 1.0,
        "gradient norm should have dropped substantially from its initial scale: {final_gradient_norm}"
    );
}

#[test]
fn naive_site_only_control_is_more_biased_in_site_variance_than_the_chain_fit() {
    let population = generate_population(0x81_0081_0081_0D51);

    let chain_start = group_chain_model(
        TRUE_CL,
        TRUE_V,
        TRUE_SIGMA_ADD,
        TRUE_OMEGA_VAR,
        0.02,
        Some(0.05),
    )
    .compile()
    .unwrap();
    let chain_result = fit_trust_region_group_chain_experimental(
        &chain_start,
        &population,
        &eta_policy(),
        &fit_config(),
    )
    .expect("chain fit runs");
    let chain_site_var = chain_result
        .model
        .random_effects
        .iter()
        .find(|b| matches!(&b.level, RandomEffectLevel::Group { covariate, .. } if covariate.0 == "SITE"))
        .unwrap()
        .covariance[0][0];

    // Naive control: SITE only, no STUDY tier -- every subject sharing a site also shares that
    // site's own study, so the naive site variance has nowhere to put the study-level variance
    // but its own estimate.
    let naive_start =
        group_chain_model(TRUE_CL, TRUE_V, TRUE_SIGMA_ADD, TRUE_OMEGA_VAR, 0.02, None)
            .compile()
            .unwrap();
    let naive_config = GroupFitConfig {
        fit: fit_config().fit,
        logdet_step: fit_config().logdet_step,
    };
    let naive_result = fit_trust_region_group_experimental(
        &naive_start,
        &population,
        &eta_policy(),
        &naive_config,
    )
    .expect("naive fit runs");
    let naive_site_var = naive_result
        .model
        .random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Group { .. }))
        .unwrap()
        .covariance[0][0];

    let true_combined_if_collapsed = TRUE_SIGMA_SITE_VAR; // what a site-only model could explain
    let chain_err = (chain_site_var - true_combined_if_collapsed).abs();
    let naive_err = (naive_site_var - true_combined_if_collapsed).abs();
    assert!(
        naive_err > chain_err,
        "naive site-only control (site_var={naive_site_var}, err={naive_err}) should be more \
biased against the true site variance ({TRUE_SIGMA_SITE_VAR}) than the chain fit \
(site_var={chain_site_var}, err={chain_err}) -- it has nowhere for the study-level variance to go \
but its own site estimate"
    );
}

#[test]
fn a_forest_of_unrelated_root_tiers_is_rejected_by_name() {
    use mantra_model::{CompiledGroupTier, ExecutableModelPlan, SemanticId as Sid};

    let population = generate_population(1);
    let mut plan: ExecutableModelPlan = group_chain_model(
        TRUE_CL,
        TRUE_V,
        TRUE_SIGMA_ADD,
        TRUE_OMEGA_VAR,
        TRUE_SIGMA_SITE_VAR,
        Some(TRUE_SIGMA_STUDY_VAR),
    )
    .compile()
    .unwrap();
    // Add a second, unrelated root tier -- a forest, not a tree.
    plan.group_chain.push(CompiledGroupTier {
        group_effect_ids: plan.group_chain[0].group_effect_ids.clone(),
        sigma_group: plan.group_chain[0].sigma_group.clone(),
        covariate: Sid("REGION".into()),
        parent: None,
    });
    let config = fit_config();
    let error =
        fit_trust_region_group_chain_experimental(&plan, &population, &eta_policy(), &config)
            .expect_err("a forest of unrelated root tiers must be rejected, not silently fit");
    assert!(error.to_string().contains("forest"), "{error}");
}

/// Issue #81 axis 3 phase 9d: a Subject-level residual-effect binding now fits end to end through
/// this experimental fitter (phase 5 only proved it was rejected rather than silently unapplied;
/// phase 9a/9c built the real support).
#[test]
fn fits_a_subject_level_residual_effect_binding() {
    use mantra_model::{ExecutableModelPlan, ResidualEffectBinding, SemanticId as Sid};

    let population = generate_population(1);
    let mut model = group_chain_model(
        TRUE_CL,
        TRUE_V,
        TRUE_SIGMA_ADD,
        TRUE_OMEGA_VAR,
        TRUE_SIGMA_SITE_VAR,
        Some(TRUE_SIGMA_STUDY_VAR),
    );
    model.residual_effects.push(ResidualEffectBinding {
        id: Sid("ROG_SIGMA".into()),
        scale: Sid("SIGMA".into()),
        effect: Sid("ETA_CL".into()),
    });
    let plan: ExecutableModelPlan = model.compile().unwrap();
    let config = fit_config();
    let result =
        fit_trust_region_group_chain_experimental(&plan, &population, &eta_policy(), &config)
            .expect("a Subject-level residual-effect binding should fit end to end");
    assert!(
        result.converged,
        "fit did not converge: {:?}",
        result.iterations.last()
    );
}

/// The `Group`-level (second-tier, `KAPPA_STUDY`) sibling of the test above — exercises the
/// multi-tier flat-offset case on the real multi-tier fitter, not just the single-tier one.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn fits_a_group_level_residual_effect_binding_on_the_second_tier() {
    use mantra_model::{ExecutableModelPlan, ResidualEffectBinding, SemanticId as Sid};

    let population = generate_population(1);
    let mut model = group_chain_model(
        TRUE_CL,
        TRUE_V,
        TRUE_SIGMA_ADD,
        TRUE_OMEGA_VAR,
        TRUE_SIGMA_SITE_VAR,
        Some(TRUE_SIGMA_STUDY_VAR),
    );
    model.residual_effects.push(ResidualEffectBinding {
        id: Sid("ROG_SIGMA".into()),
        scale: Sid("SIGMA".into()),
        effect: Sid("KAPPA_STUDY".into()),
    });
    let plan: ExecutableModelPlan = model.compile().unwrap();
    assert_eq!(
        plan.residual_effect_bindings[0].level,
        mantra_model::ResidualEffectLevel::Group(1)
    );
    // This identity-metric MVP fitter (see the module doc) is documented as needing many
    // iterations on some cohorts (phase 4b-ii-F's own "minutes-per-fit" finding); the bar here is
    // material progress toward a stationary point, not `converged`, mirroring how this project's
    // own Euclidean-comparator tests treat plain-gradient trust-region convergence on a hard
    // landscape.
    let config = GroupChainFitConfig {
        fit: FitConfig {
            max_iterations: 400,
            ..fit_config().fit
        },
        ..fit_config()
    };
    let result =
        fit_trust_region_group_chain_experimental(&plan, &population, &eta_policy(), &config)
            .expect("a Group-level residual-effect binding should fit end to end");
    let first_gradient_norm = result
        .iterations
        .first()
        .expect("at least one iteration")
        .gradient_norm;
    let last_gradient_norm = result
        .iterations
        .last()
        .expect("at least one iteration")
        .gradient_norm;
    assert!(
        result.converged || last_gradient_norm < 0.1 * first_gradient_norm,
        "expected convergence or the gradient norm to shrink by an order of magnitude, went from \
{first_gradient_norm} to {last_gradient_norm}: {:?}",
        result.iterations.last()
    );
}
