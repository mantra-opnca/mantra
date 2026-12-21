//! Issue #81 axis 1, phase 4b-ii-A: kernel-execution prerequisite for the group-hub production
//! fitting path.
//!
//! Phase 4b-i built only the *value-only* group-aware simulation path
//! (`simulate_subject_with_group`); nothing computed a group-bearing plan's derivatives. This
//! phase adds `conditional_nll_with_group_joint_gradient_hessian`, the group-bearing sibling of
//! `conditional_nll_joint_gradient_hessian`: exact gradient/Hessian of one subject's own
//! contribution to the joint `[fixed_log; residual_log; eta; group]` coordinate.
//!
//! This function deliberately excludes the group-level prior (`kappa_g`'s own `N(0, Sigma_group)`
//! term) — see its own doc comment. The finite-difference check below evaluates against
//! `conditional_nll_with_group`, the matching value-only sibling that excludes the same term, so
//! the comparison is apples to apples.
use mantra_types::math;

use std::collections::BTreeMap;

use mantra_data::{DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    conditional_nll_with_group, conditional_nll_with_group_joint_gradient_hessian,
    simulate_subject_with_group,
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

/// One subject-level random effect (`ETA_CL`, a real, non-degenerate variance so finite-difference
/// checks are well conditioned) plus one group-level tier (`KAPPA_SITE`) on a one-compartment IV
/// bolus model — the smallest real model exercising every coordinate block
/// `conditional_nll_with_group_joint_gradient_hessian` differentiates: `fixed_log` (`CL`, `V`),
/// `residual_log` (`SIGMA`), `eta` (`ETA_CL`), and `group` (`KAPPA_SITE`).
fn group_model() -> ExecutableModelPlan {
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("group-joint-hessian-test".into()),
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
    model.compile().expect("a group-bearing model compiles")
}

fn subject_events() -> SubjectEvents {
    let dose = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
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
    let observation_at = |time: f64, row: usize| EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event: EventKind::Observation { value: 2.3 },
    };
    SubjectEvents {
        subject: SubjectId("s1".into()),
        events: vec![dose, observation_at(1.0, 1), observation_at(4.0, 2)],
    }
}

/// Evaluates `conditional_nll_with_group` at the joint `[fixed_log; residual_log; eta; group]`
/// coordinate `theta`, mirroring the `nll_at`-style FD harness `multi_endpoint.rs` uses for the
/// eta-only joint gradient/Hessian.
fn nll_at(base: &ExecutableModelPlan, subject: &SubjectEvents, theta: &[f64]) -> f64 {
    let p = base.fixed_parameter_ids.len();
    let r = base.residual_parameter_count();
    let q = base.eta_ids.len();
    let plan = base
        .with_fixed_log_coordinates(&theta[..p])
        .unwrap()
        .with_residual_log_coordinates(&theta[p..p + r])
        .unwrap();
    conditional_nll_with_group(
        &plan,
        subject,
        &theta[p + r..p + r + q],
        &theta[p + r + q..],
        solver(),
    )
    .unwrap()
}

/// [`group_model`] with `SIGMA` bound to `effect` (issue #81 axis 3 phase 9): binding to
/// `"ETA_CL"` gives a `Subject`-level binding, `"KAPPA_SITE"` a `Group`-level one.
fn group_model_with_residual_binding(effect: &str) -> ExecutableModelPlan {
    let mut model = group_model().model.clone();
    model
        .residual_effects
        .push(mantra_model::ResidualEffectBinding {
            id: SemanticId("ROG_SIGMA".into()),
            scale: SemanticId("SIGMA".into()),
            effect: SemanticId(effect.into()),
        });
    model.compile().unwrap()
}

/// Issue #81 axis 3 phase 9: a Subject-level residual-effect binding through the joint gradient/
/// Hessian and its finite-difference oracle — same structure as
/// `joint_gradient_and_hessian_match_finite_differences`, on a plan whose `nll_at` (via
/// `conditional_nll_with_group`) also needed the phase-9 fix to resolve the binding at all.
#[test]
#[allow(clippy::needless_range_loop)]
fn joint_gradient_and_hessian_match_finite_differences_with_a_subject_level_residual_effect_binding(
) {
    let plan = group_model_with_residual_binding("ETA_CL");
    assert_eq!(
        plan.residual_effect_bindings[0].level,
        mantra_model::ResidualEffectLevel::Subject
    );
    let events = subject_events();
    let eta = [0.15];
    let group = [-0.2];
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let q = eta.len();
    let g = group.len();
    let (nll, gradient, hessian) =
        conditional_nll_with_group_joint_gradient_hessian(&plan, &events, &eta, &group, solver())
            .unwrap();
    assert_eq!(gradient.len(), p + r + q + g);

    let mut center: Vec<f64> = plan.fixed_log_coordinates();
    center.extend(plan.residual_log_coordinates());
    center.extend(eta);
    center.extend(group);
    let n = center.len();
    assert!((nll - nll_at(&plan, &events, &center)).abs() < 1e-10);

    let step = 1e-5;
    let shifted = |index: usize, delta: f64| {
        let mut theta = center.clone();
        theta[index] += delta;
        theta
    };
    for i in 0..n {
        let plus = nll_at(&plan, &events, &shifted(i, step));
        let minus = nll_at(&plan, &events, &shifted(i, -step));
        let fd = (plus - minus) / (2.0 * step);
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
                let mut theta = center.clone();
                theta[i] += di * step2;
                theta[j] += dj * step2;
                values[slot] = nll_at(&plan, &events, &theta);
            }
            let fd = (values[0] - values[1] - values[2] + values[3]) / (4.0 * step2 * step2);
            assert!(
                (hessian[i][j] - fd).abs() < 2e-3 * (1.0 + fd.abs()),
                "hessian[{i}][{j}] = {} vs finite difference {fd}",
                hessian[i][j]
            );
        }
    }
}

/// The `Group`-level sibling of the test above (`SIGMA` bound to `KAPPA_SITE`) — genuinely
/// distinct code path (the bound coordinate's own target sits after the eta block, at
/// `p + r + q + tier_offset`, not `p + r + effect_index`), so verified independently.
#[test]
#[allow(clippy::needless_range_loop)]
fn joint_gradient_and_hessian_match_finite_differences_with_a_group_level_residual_effect_binding()
{
    let plan = group_model_with_residual_binding("KAPPA_SITE");
    assert_eq!(
        plan.residual_effect_bindings[0].level,
        mantra_model::ResidualEffectLevel::Group(0)
    );
    let events = subject_events();
    let eta = [0.15];
    let group = [-0.2];
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let q = eta.len();
    let g = group.len();
    let (nll, gradient, hessian) =
        conditional_nll_with_group_joint_gradient_hessian(&plan, &events, &eta, &group, solver())
            .unwrap();
    assert_eq!(gradient.len(), p + r + q + g);

    let mut center: Vec<f64> = plan.fixed_log_coordinates();
    center.extend(plan.residual_log_coordinates());
    center.extend(eta);
    center.extend(group);
    let n = center.len();
    assert!((nll - nll_at(&plan, &events, &center)).abs() < 1e-10);

    let step = 1e-5;
    let shifted = |index: usize, delta: f64| {
        let mut theta = center.clone();
        theta[index] += delta;
        theta
    };
    for i in 0..n {
        let plus = nll_at(&plan, &events, &shifted(i, step));
        let minus = nll_at(&plan, &events, &shifted(i, -step));
        let fd = (plus - minus) / (2.0 * step);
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
                let mut theta = center.clone();
                theta[i] += di * step2;
                theta[j] += dj * step2;
                values[slot] = nll_at(&plan, &events, &theta);
            }
            let fd = (values[0] - values[1] - values[2] + values[3]) / (4.0 * step2 * step2);
            assert!(
                (hessian[i][j] - fd).abs() < 2e-3 * (1.0 + fd.abs()),
                "hessian[{i}][{j}] = {} vs finite difference {fd}",
                hessian[i][j]
            );
        }
    }
}

#[test]
#[allow(clippy::needless_range_loop)]
fn joint_gradient_and_hessian_match_finite_differences() {
    let plan = group_model();
    let events = subject_events();
    let eta = [0.15];
    let group = [-0.2];
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let q = eta.len();
    let g = group.len();
    let (nll, gradient, hessian) =
        conditional_nll_with_group_joint_gradient_hessian(&plan, &events, &eta, &group, solver())
            .unwrap();
    assert_eq!(gradient.len(), p + r + q + g);
    assert_eq!(hessian.len(), p + r + q + g);

    let mut center: Vec<f64> = plan.fixed_log_coordinates();
    center.extend(plan.residual_log_coordinates());
    center.extend(eta);
    center.extend(group);
    let n = center.len();
    assert!((nll - nll_at(&plan, &events, &center)).abs() < 1e-10);

    let step = 1e-5;
    let shifted = |index: usize, delta: f64| {
        let mut theta = center.clone();
        theta[index] += delta;
        theta
    };
    for i in 0..n {
        let plus = nll_at(&plan, &events, &shifted(i, step));
        let minus = nll_at(&plan, &events, &shifted(i, -step));
        let fd = (plus - minus) / (2.0 * step);
        assert!(
            (gradient[i] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "gradient[{i}] = {} vs finite difference {fd}",
            gradient[i]
        );
    }
    // Sanity: the group coordinate's own gradient entry is genuinely nonzero (the group draw
    // actually reaches the prediction through CL_i's own expression) -- catches a "group column
    // seeded but never wired into struct_index" bug that would leave it silently at zero.
    assert!(
        gradient[p + r + q].abs() > 1e-3,
        "group coordinate's gradient must be nonzero: {gradient:?}"
    );

    let step2 = 1e-4;
    for i in 0..n {
        for j in 0..n {
            let mut values = [0.0; 4];
            for (slot, (di, dj)) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
                .into_iter()
                .enumerate()
            {
                let mut theta = center.clone();
                theta[i] += di * step2;
                theta[j] += dj * step2;
                values[slot] = nll_at(&plan, &events, &theta);
            }
            let fd = (values[0] - values[1] - values[2] + values[3]) / (4.0 * step2 * step2);
            assert!(
                (hessian[i][j] - fd).abs() < 2e-3 * (1.0 + fd.abs()),
                "hessian[{i}][{j}] = {} vs finite difference {fd}",
                hessian[i][j]
            );
        }
    }
}

/// `conditional_nll_with_group_joint_gradient_hessian`'s returned NLL must equal the *data* NLL
/// plus eta's own prior, with **no** group prior term folded in -- the function's own documented
/// contract (the group prior belongs to whichever caller sums over a group's members exactly
/// once). Perturbing `group` alone must change the NLL only through the prediction, never through
/// an extra `0.5 * group^T * Sigma_group^-1 * group` term a copy-pasted eta-prior block would
/// wrongly add.
#[test]
fn the_returned_nll_excludes_the_group_prior_term() {
    let plan = group_model();
    let events = subject_events();
    let eta = [0.15];
    let group = [-0.2];
    let (nll, _, _) =
        conditional_nll_with_group_joint_gradient_hessian(&plan, &events, &eta, &group, solver())
            .unwrap();
    let predictions = simulate_subject_with_group(&plan, &events, &eta, &group, solver()).unwrap();
    let data_nll = mantra_engine::observation_nll_for_plan(&predictions, &plan).unwrap();
    let eta_prior = 0.5 * eta[0] * eta[0] / plan.omega[0][0]
        + 0.5 * math::ln(plan.omega[0][0])
        + 0.5 * math::ln(2.0 * std::f64::consts::PI);
    assert!(
        (nll - (data_nll + eta_prior)).abs() < 1e-8,
        "nll {nll} should equal data_nll {data_nll} + eta_prior {eta_prior} exactly, with no \
group prior term"
    );
}

/// A plan without a group-level block must reject through `require_single_group_tier`-style
/// validation (empty `group_chain`), not silently accept an empty `group` slice.
#[test]
fn a_plan_without_a_group_block_is_rejected() {
    let mut source = group_model().model.clone();
    source
        .random_effects
        .retain(|block| !matches!(block.level, RandomEffectLevel::Group { .. }));
    source.individual_parameters[0].expression = Expression::Multiply {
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
    };
    let plan = source.compile().expect("eta-only model compiles");
    let events = subject_events();
    let error =
        conditional_nll_with_group_joint_gradient_hessian(&plan, &events, &[0.1], &[], solver())
            .expect_err("a plan with no group block must be rejected, not silently accepted");
    assert!(error.to_string().contains("group_chain"), "{error}");
}
