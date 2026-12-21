//! Issue #81 axis 1 item D1: the multi-tier group-hub joint mode search
//! (`mantra_engine::group_chain_execution`), generalizing `group_execution.rs`'s single-tier arrow
//! to a wide hub spanning every distinct instance of every tier in a `group_chain` tree.
//!
//! Two kinds of evidence, mirroring `group_execution.rs`'s own test file: (1) a regression check
//! that a single, unparented tier degenerates to `group_execution.rs`'s own values bit-for-bit,
//! and (2) a genuine 3-tier finite-difference check (subject `eta` -> site `kappa_site` -> study
//! `kappa_study`) that a real production path, not only item D1's own test-only toy, has the right
//! exact gradient/Hessian.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_data::{DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::group_chain_execution::{
    group_chain_full_joint_gradient_hessian, group_chain_joint_mode_search,
    group_chain_joint_nll_gradient_hessian,
};
use mantra_engine::group_execution::{group_full_joint_gradient_hessian, group_joint_mode_search};
use mantra_engine::group_membership::{
    group_chain_units, require_connected_group_tree, resolve_group_membership,
};
use mantra_model::{
    AdministrationRoute, Endpoint, ExecutableModelPlan, Expression, GenericOdeSolverPolicy,
    IndividualParameter, ObservationLikelihood, ParameterDomain, ParameterRole,
    PopulationParameter, PredictionSource, RandomEffectBlock, RandomEffectLevel, ScientificModel,
    SemanticId, StructuralComponent, Unit,
};
use mantra_types::SubjectId;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn subject(id: &str, dv: [f64; 2]) -> SubjectEvents {
    let dose = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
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
            dose,
            observation_at(1.0, 1, dv[0]),
            observation_at(4.0, 2, dv[1]),
        ],
    }
}

fn covariate_record(
    subject_id: &str,
    source_row: usize,
    covariate: &str,
    level: &str,
) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject_id.into()),
        time: 0.0,
        order: None,
        source_row,
        event: EventKind::CovariateValue {
            covariate: covariate.into(),
            value: Some(mantra_data::SeriesValue::Level(level.into())),
            missing: None,
        },
    }
}

fn categorical_declaration(id: &str, levels: &[&str]) -> mantra_data::CovariateDeclaration {
    mantra_data::CovariateDeclaration {
        id: id.into(),
        value: mantra_data::DeclaredValueType::Categorical {
            levels: levels.iter().map(|l| (*l).to_string()).collect(),
        },
        missingness: mantra_data::MissingnessDeclaration::Forbidden,
    }
}

/// One subject-level `ETA_CL`, one group-level `KAPPA_SITE` -- single, unparented tier, exactly
/// `group_execution.rs`'s own `group_model()` fixture (kept independent rather than shared, so
/// this file's regression check doesn't depend on that other file's own fixture staying unchanged).
fn single_tier_model() -> ExecutableModelPlan {
    build_model(vec![RandomEffectBlock {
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
    }])
}

/// Subject `eta` -> site `kappa_site` -> study `kappa_study`, a genuine 2-tier chain (3 latent
/// levels total) -- the production-path sibling of item D1's own test-only 3-tier toy
/// (`crates/mantra-fit/tests/support/nested_group_hub.rs`).
fn two_tier_model() -> ExecutableModelPlan {
    build_model(vec![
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
    ])
}

fn build_model(group_blocks: Vec<RandomEffectBlock>) -> ExecutableModelPlan {
    let group_effect_ids: Vec<Expression> = group_blocks
        .iter()
        .flat_map(|block| block.effects.iter().cloned())
        .map(|id| Expression::RandomEffect { id })
        .collect();
    let mut args = vec![Expression::RandomEffect {
        id: SemanticId("ETA_CL".into()),
    }];
    args.extend(group_effect_ids);
    let random_effects = std::iter::once(RandomEffectBlock {
        id: SemanticId("IIV_CL".into()),
        effects: vec![SemanticId("ETA_CL".into())],
        covariance: vec![vec![0.09]],
        level: RandomEffectLevel::Subject,
        same: Vec::new(),
        covariance_cholesky: None,
        structure: None,
    })
    .chain(group_blocks)
    .collect();
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("group-chain-execution-test".into()),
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
                            arg: Box::new(Expression::Add { args }),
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
    };
    model
        .compile()
        .expect("a group-chain-bearing model compiles")
}

fn population_with_covariates(subjects: &[(&str, &[(&str, &str)])]) -> SegmentedPopulation {
    let subjects_vec = subjects
        .iter()
        .map(|(subject, covariates)| SubjectEvents {
            subject: SubjectId((*subject).into()),
            events: covariates
                .iter()
                .enumerate()
                .map(|(row, (covariate, level))| covariate_record(subject, row, covariate, level))
                .collect(),
        })
        .collect();
    let declarations = mantra_data::EventDeclarations {
        covariates: vec![
            categorical_declaration("SITE", &["S1", "S2"]),
            categorical_declaration("STUDY", &["T1"]),
        ],
        ..mantra_data::EventDeclarations::default()
    };
    SegmentedPopulation {
        subjects: subjects_vec,
        total_records: subjects.iter().map(|(_, c)| c.len()).sum(),
        declarations,
    }
}

#[test]
fn single_unparented_tier_matches_group_execution_bit_for_bit() {
    let plan = single_tier_model();
    require_connected_group_tree(&plan, "test").unwrap();
    let s1 = subject("s1", [2.4, 0.9]);
    let s2 = subject("s2", [2.0, 0.7]);
    let members: Vec<&SubjectEvents> = vec![&s1, &s2];

    let population =
        population_with_covariates(&[("s1", &[("SITE", "S1")]), ("s2", &[("SITE", "S1")])]);
    let membership = resolve_group_membership(&plan, &population).unwrap();
    let units = group_chain_units(&plan, &membership);
    assert_eq!(units.len(), 1);
    let unit = &units[0];
    assert_eq!(unit.hub_dimension, plan.group_dimension());

    // [kappa_g; eta_1; eta_2], identical layout since hub_dimension == group_dimension() at depth 1.
    let point = [0.1, 0.05, -0.08];
    let (old_nll, old_gradient, old_hessian) =
        group_full_joint_gradient_hessian(&plan, &members, &point, solver()).unwrap();
    let (new_nll, new_gradient, new_hessian) = group_chain_full_joint_gradient_hessian(
        &plan,
        unit,
        &membership.subject_group_path,
        &members,
        &point,
        solver(),
    )
    .unwrap();

    assert!((old_nll - new_nll).abs() < 1e-12, "{old_nll} vs {new_nll}");
    for i in 0..old_gradient.len() {
        assert!(
            (old_gradient[i] - new_gradient[i]).abs() < 1e-12,
            "gradient[{i}]: {} vs {}",
            old_gradient[i],
            new_gradient[i]
        );
        for j in 0..old_gradient.len() {
            assert!(
                (old_hessian[i][j] - new_hessian[i][j]).abs() < 1e-12,
                "hessian[{i}][{j}]: {} vs {}",
                old_hessian[i][j],
                new_hessian[i][j]
            );
        }
    }

    // The mode search itself must also agree bit-for-bit at this depth.
    let old_result = group_joint_mode_search(&plan, &members, 1e-9, 50, solver(), None).unwrap();
    let new_result = group_chain_joint_mode_search(
        &plan,
        unit,
        &membership.subject_group_path,
        &members,
        1e-9,
        50,
        solver(),
        None,
    )
    .unwrap();
    assert!(
        (old_result.laplace_nll - new_result.laplace_nll).abs() < 1e-9,
        "{} vs {}",
        old_result.laplace_nll,
        new_result.laplace_nll
    );
}

#[test]
#[allow(clippy::needless_range_loop)]
fn two_tier_chain_joint_gradient_and_hessian_match_finite_differences() {
    let plan = two_tier_model();
    require_connected_group_tree(&plan, "test").unwrap();
    // Two sites (S1, S2) sharing one study (T1): s1/s2 at S1, s3 at S2.
    let s1 = subject("s1", [2.4, 0.9]);
    let s2 = subject("s2", [2.0, 0.7]);
    let s3 = subject("s3", [2.8, 1.1]);
    let members: Vec<&SubjectEvents> = vec![&s1, &s2, &s3];
    let population = population_with_covariates(&[
        ("s1", &[("SITE", "S1"), ("STUDY", "T1")]),
        ("s2", &[("SITE", "S1"), ("STUDY", "T1")]),
        ("s3", &[("SITE", "S2"), ("STUDY", "T1")]),
    ]);
    let membership = resolve_group_membership(&plan, &population).unwrap();
    let units = group_chain_units(&plan, &membership);
    assert_eq!(units.len(), 1, "all three subjects share STUDY=T1");
    let unit = &units[0];
    assert_eq!(unit.hub_dimension, 3, "2 SITE instances + 1 STUDY instance");

    // [hub (3-wide: kappa_site(S1), kappa_site(S2), kappa_study(T1) in whatever order the layout
    // assigned); eta_1; eta_2; eta_3]
    let n = unit.hub_dimension + members.len();
    let point: Vec<f64> = vec![0.05, -0.03, 0.02, 0.10, -0.06, 0.04];
    assert_eq!(point.len(), n);

    let (nll, gradient, hessian) = group_chain_joint_nll_gradient_hessian(
        &plan,
        unit,
        &membership.subject_group_path,
        &members,
        &point,
        solver(),
    )
    .unwrap();
    assert_eq!(gradient.len(), n);
    assert_eq!(hessian.len(), n);

    let value_at = |p: &[f64]| -> f64 {
        group_chain_joint_nll_gradient_hessian(
            &plan,
            unit,
            &membership.subject_group_path,
            &members,
            p,
            solver(),
        )
        .unwrap()
        .0
    };
    assert!((nll - value_at(&point)).abs() < 1e-12);

    let step = 1e-5;
    for i in 0..n {
        let mut plus = point.clone();
        plus[i] += step;
        let mut minus = point.clone();
        minus[i] -= step;
        let fd = (value_at(&plus) - value_at(&minus)) / (2.0 * step);
        assert!(
            (gradient[i] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "gradient[{i}] = {} vs finite difference {fd}",
            gradient[i]
        );
    }

    let step2 = 1e-4;
    for i in 0..n {
        for j in 0..n {
            let mut values = [0.0; 4];
            for (slot, (di, dj)) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
                .into_iter()
                .enumerate()
            {
                let mut p = point.clone();
                p[i] += di * step2;
                p[j] += dj * step2;
                values[slot] = value_at(&p);
            }
            let fd = (values[0] - values[1] - values[2] + values[3]) / (4.0 * step2 * step2);
            assert!(
                (hessian[i][j] - fd).abs() < 2e-3 * (1.0 + fd.abs()),
                "hessian[{i}][{j}] = {} vs finite difference {fd}",
                hessian[i][j]
            );
        }
    }

    // Sanity: the two different sites' own kappa_site instances must not couple directly to each
    // other (no subject shares both), and subjects s1/s2's own eta must not couple to each other.
    let site_s1_offset = unit.offset(0, "S1").unwrap();
    let site_s2_offset = unit.offset(0, "S2").unwrap();
    assert_eq!(hessian[site_s1_offset][site_s2_offset], 0.0);
    let eta_1 = unit.hub_dimension;
    let eta_2 = unit.hub_dimension + 1;
    assert_eq!(hessian[eta_1][eta_2], 0.0);
}

#[test]
fn two_tier_chain_joint_mode_search_converges_to_a_genuine_local_minimum() {
    let plan = two_tier_model();
    let s1 = subject("s1", [2.4, 0.9]);
    let s2 = subject("s2", [2.0, 0.7]);
    let s3 = subject("s3", [2.8, 1.1]);
    let members: Vec<&SubjectEvents> = vec![&s1, &s2, &s3];
    let population = population_with_covariates(&[
        ("s1", &[("SITE", "S1"), ("STUDY", "T1")]),
        ("s2", &[("SITE", "S1"), ("STUDY", "T1")]),
        ("s3", &[("SITE", "S2"), ("STUDY", "T1")]),
    ]);
    let membership = resolve_group_membership(&plan, &population).unwrap();
    let units = group_chain_units(&plan, &membership);
    let unit = &units[0];

    let result = group_chain_joint_mode_search(
        &plan,
        unit,
        &membership.subject_group_path,
        &members,
        1e-9,
        50,
        solver(),
        None,
    )
    .unwrap();
    assert!(result.converged, "expected convergence: {result:?}");
    assert_eq!(result.mode.len(), unit.hub_dimension + members.len());
    assert_eq!(
        result.posterior_variance.len(),
        unit.hub_dimension + members.len()
    );
    assert!(result.posterior_variance.iter().all(|v| *v >= 0.0));

    let (_, gradient, _) = group_chain_joint_nll_gradient_hessian(
        &plan,
        unit,
        &membership.subject_group_path,
        &members,
        &result.mode,
        solver(),
    )
    .unwrap();
    let norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
    assert!(norm < 1e-6, "gradient norm at reported mode: {norm}");

    // Issue #225: each tier instance's prior once (two sites, one study), never once per member;
    // each member's eta prior once; one correction for the unit.
    use mantra_engine::objective_decomposition::{SharedTermKind, TermLevel};
    let d = result.objective_decomposition.as_ref().unwrap();
    assert_eq!(d.objective_nll.to_bits(), result.laplace_nll.to_bits());
    assert!(d.reconciliation.as_ref().unwrap().within_tolerance, "{d:?}");
    let mut instances = std::collections::BTreeMap::<usize, usize>::new();
    for (tier, _) in unit.offsets.keys() {
        *instances.entry(*tier).or_default() += 1;
    }
    let group_terms: std::collections::BTreeMap<usize, usize> = d
        .shared
        .iter()
        .filter(|t| t.term == SharedTermKind::RandomEffectPrior && t.level == TermLevel::Group)
        .map(|t| (t.tier.unwrap(), t.blocks))
        .collect();
    assert_eq!(group_terms, instances);
    assert_eq!(instances.values().sum::<usize>(), 3);
    let subject_blocks = d
        .shared
        .iter()
        .find(|t| t.term == SharedTermKind::RandomEffectPrior && t.level == TermLevel::Subject)
        .unwrap()
        .blocks;
    assert_eq!(subject_blocks, 3);
    assert_eq!(d.members.len(), 3);
}
