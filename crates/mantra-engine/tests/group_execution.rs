//! Issue #81 axis 1, phase 4b-ii-B: the cross-subject group-hub joint mode search
//! (`mantra_engine::group_execution`).
//!
//! Phase 4b-ii-A gave every subject its own exact `[fixed; residual; eta; group]` joint
//! gradient/Hessian. This phase assembles several member subjects' own contributions into one
//! group's joint `[kappa_g; eta_1; ...; eta_m]` conditional-mode search, reusing
//! `block_elimination::ArrowSchur` unchanged (the group hub is a cross-subject mirror image of
//! its existing within-subject occasion/period arrow). The new code here is the *assembly*
//! (`group_joint_carrier`, summing each member's own `[eta_i; group]` block into the shared arrow
//! layout and adding the group-level prior exactly once) — checked directly against finite
//! differences below, the same validation currency this repo uses for every other exact-derivative
//! claim.
use mantra_types::math;

use mantra_data::{DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::group_execution::{
    group_full_joint_gradient_hessian, group_joint_mode_search, group_joint_nll_gradient_hessian,
};
use mantra_model::{
    AdministrationRoute, Endpoint, ExecutableModelPlan, Expression, GenericOdeSolverPolicy,
    IndividualParameter, ObservationLikelihood, ParameterDomain, ParameterRole,
    PopulationParameter, PredictionSource, RandomEffectBlock, RandomEffectLevel, ScientificModel,
    SemanticId, StructuralComponent, Unit,
};
use mantra_types::SubjectId;
use std::collections::BTreeMap;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

/// Same shape as the phase 4b-ii-A test model: one subject-level `ETA_CL`, one group-level
/// `KAPPA_SITE`, one-compartment IV bolus, additive-normal residual.
fn group_model() -> ExecutableModelPlan {
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        id: SemanticId("group-execution-test".into()),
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

#[test]
#[allow(clippy::needless_range_loop)]
fn group_carrier_gradient_and_hessian_match_finite_differences() {
    let plan = group_model();
    let s1 = subject("s1", [2.4, 0.9]);
    let s2 = subject("s2", [2.0, 0.7]);
    let members: Vec<&SubjectEvents> = vec![&s1, &s2];
    // [kappa_g; eta_1; eta_2]
    let center = [0.1, 0.05, -0.08];
    let n = center.len();

    let (nll, gradient, hessian) =
        group_joint_nll_gradient_hessian(&plan, &members, &center, solver()).unwrap();
    assert_eq!(gradient.len(), n);
    assert_eq!(hessian.len(), n);

    let value_at = |point: &[f64]| -> f64 {
        group_joint_nll_gradient_hessian(&plan, &members, point, solver())
            .unwrap()
            .0
    };
    assert!((nll - value_at(&center)).abs() < 1e-12);

    let step = 1e-5;
    for i in 0..n {
        let mut plus = center.to_vec();
        plus[i] += step;
        let mut minus = center.to_vec();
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
                let mut point = center.to_vec();
                point[i] += di * step2;
                point[j] += dj * step2;
                values[slot] = value_at(&point);
            }
            let fd = (values[0] - values[1] - values[2] + values[3]) / (4.0 * step2 * step2);
            assert!(
                (hessian[i][j] - fd).abs() < 2e-3 * (1.0 + fd.abs()),
                "hessian[{i}][{j}] = {} vs finite difference {fd}",
                hessian[i][j]
            );
        }
    }
    // Sanity: eta_1 and eta_2 must not cross-couple (two different subjects' own random effects
    // are conditionally independent given the shared kappa_g) -- a bug that accidentally summed
    // every member's Hessian into every leaf, instead of each member's own leaf, would show up
    // here as a spurious nonzero cross term.
    assert_eq!(hessian[1][2], 0.0);
    assert_eq!(hessian[2][1], 0.0);
}

/// `group_full_joint_gradient_hessian`'s own value, evaluated by perturbing
/// `[fixed_log; residual_log; kappa_g; eta_1..eta_m]` directly and re-summing every member's own
/// `conditional_nll_with_group` plus the (here, one-dimensional, so hand-computable) group prior
/// -- the population-closure prerequisite this phase adds beyond `group_joint_carrier`'s own
/// `[kappa_g; eta]`-only sub-block, and the one genuinely new block (the `[fixed; residual]` rows)
/// not already covered by the test above.
fn group_full_nll_at(base: &ExecutableModelPlan, members: &[&SubjectEvents], theta: &[f64]) -> f64 {
    let p = base.fixed_parameter_ids.len();
    let r = base.residual_parameter_count();
    let group_r = base.group_dimension();
    let q = base.eta_dimension();
    let plan = base
        .with_fixed_log_coordinates(&theta[..p])
        .unwrap()
        .with_residual_log_coordinates(&theta[p..p + r])
        .unwrap();
    let group = &theta[p + r..p + r + group_r];
    let mut nll = 0.0;
    for (member_index, subject) in members.iter().enumerate() {
        let leaf_offset = p + r + group_r + member_index * q;
        let eta = &theta[leaf_offset..leaf_offset + q];
        nll += mantra_engine::conditional_nll_with_group(&plan, subject, eta, group, solver())
            .unwrap();
    }
    assert_eq!(
        group_r, 1,
        "this test's hand-computed prior assumes a scalar group tier"
    );
    let sigma_group_var = plan.group_chain[0].sigma_group[0][0];
    nll += 0.5 * group[0] * group[0] / sigma_group_var
        + 0.5 * math::ln(sigma_group_var)
        + 0.5 * math::ln(2.0 * std::f64::consts::PI);
    nll
}

/// [`group_model`] with `SIGMA` bound to `effect` (issue #81 axis 3 phase 9): `"ETA_CL"` gives a
/// `Subject`-level binding, `"KAPPA_SITE"` a `Group`-level one.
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

/// Issue #81 axis 3 phase 9: `group_full_joint_gradient_hessian`'s cross-member reassembly is
/// pure index bookkeeping around each member's own (now binding-aware)
/// `conditional_nll_with_group_joint_gradient_hessian` — this checks that reassembly stays correct
/// with a Group-level binding live, not just that the per-member function does.
#[test]
#[allow(clippy::needless_range_loop)]
fn group_full_joint_gradient_and_hessian_match_finite_differences_with_a_group_level_residual_effect_binding(
) {
    let plan = group_model_with_residual_binding("KAPPA_SITE");
    assert_eq!(
        plan.residual_effect_bindings[0].level,
        mantra_model::ResidualEffectLevel::Group(0)
    );
    let s1 = subject("s1", [2.4, 0.9]);
    let s2 = subject("s2", [2.0, 0.7]);
    let members: Vec<&SubjectEvents> = vec![&s1, &s2];
    let mut center: Vec<f64> = plan.fixed_log_coordinates();
    center.extend(plan.residual_log_coordinates());
    center.extend([0.1, 0.05, -0.08]);
    let n = center.len();
    assert_eq!(n, 6);

    let point_x = &center[3..];
    let (nll, gradient, hessian) =
        group_full_joint_gradient_hessian(&plan, &members, point_x, solver()).unwrap();
    assert_eq!(gradient.len(), n);
    assert!((nll - group_full_nll_at(&plan, &members, &center)).abs() < 1e-9);

    let value_at = |theta: &[f64]| -> f64 { group_full_nll_at(&plan, &members, theta) };
    let step = 1e-5;
    for i in 0..n {
        let mut plus = center.clone();
        plus[i] += step;
        let mut minus = center.clone();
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
                let mut theta = center.clone();
                theta[i] += di * step2;
                theta[j] += dj * step2;
                values[slot] = value_at(&theta);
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
fn group_full_joint_gradient_and_hessian_match_finite_differences_including_fixed_and_residual() {
    let plan = group_model();
    let s1 = subject("s1", [2.4, 0.9]);
    let s2 = subject("s2", [2.0, 0.7]);
    let members: Vec<&SubjectEvents> = vec![&s1, &s2];
    // [fixed_log(CL,V); residual_log(SIGMA); kappa_g; eta_1; eta_2]
    let mut center: Vec<f64> = plan.fixed_log_coordinates();
    center.extend(plan.residual_log_coordinates());
    center.extend([0.1, 0.05, -0.08]);
    let n = center.len();
    assert_eq!(n, 6);

    let point_x = &center[3..];
    let (nll, gradient, hessian) =
        group_full_joint_gradient_hessian(&plan, &members, point_x, solver()).unwrap();
    assert_eq!(gradient.len(), n);
    assert_eq!(hessian.len(), n);
    assert!((nll - group_full_nll_at(&plan, &members, &center)).abs() < 1e-9);

    let value_at = |theta: &[f64]| -> f64 { group_full_nll_at(&plan, &members, theta) };

    let step = 1e-5;
    for i in 0..n {
        let mut plus = center.clone();
        plus[i] += step;
        let mut minus = center.clone();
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
                let mut point = center.clone();
                point[i] += di * step2;
                point[j] += dj * step2;
                values[slot] = value_at(&point);
            }
            let fd = (values[0] - values[1] - values[2] + values[3]) / (4.0 * step2 * step2);
            assert!(
                (hessian[i][j] - fd).abs() < 2e-3 * (1.0 + fd.abs()),
                "hessian[{i}][{j}] = {} vs finite difference {fd}",
                hessian[i][j]
            );
        }
    }
    // Sanity: fixed/residual coordinates' own gradient entries are genuinely nonzero, and the two
    // subjects' own eta blocks still don't cross-couple even in the wider [fixed;residual]-carrying
    // function.
    assert!(
        gradient[0].abs() > 1e-3,
        "CL's own gradient must be nonzero: {gradient:?}"
    );
    assert_eq!(hessian[4][5], 0.0);
    assert_eq!(hessian[5][4], 0.0);
}

#[test]
fn group_joint_mode_search_converges_to_a_genuine_local_minimum() {
    let plan = group_model();
    let s1 = subject("s1", [2.4, 0.9]);
    let s2 = subject("s2", [2.0, 0.7]);
    let members: Vec<&SubjectEvents> = vec![&s1, &s2];

    let result = group_joint_mode_search(&plan, &members, 1e-9, 50, solver(), None).unwrap();
    assert!(result.converged, "expected convergence: {result:?}");
    assert_eq!(result.mode.len(), 3);
    assert_eq!(result.posterior_variance.len(), 3);
    assert!(result.posterior_variance.iter().all(|v| *v >= 0.0));

    // Independently recompute the carrier at the reported mode (not merely trusting the search's
    // own internal termination bookkeeping) and confirm its gradient norm is genuinely small.
    let (_, gradient, _) =
        group_joint_nll_gradient_hessian(&plan, &members, &result.mode, solver()).unwrap();
    let norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
    assert!(norm < 1e-6, "gradient norm at reported mode: {norm}");

    // A small perturbation away from the mode in any coordinate must not lower the NLL (a genuine
    // local minimum, not merely a stationary saddle an under-constrained Hessian could produce).
    for i in 0..3 {
        for delta in [-1e-2, 1e-2] {
            let mut perturbed = result.mode.clone();
            perturbed[i] += delta;
            let perturbed_nll =
                group_joint_nll_gradient_hessian(&plan, &members, &perturbed, solver())
                    .unwrap()
                    .0;
            assert!(
                perturbed_nll >= result.conditional_nll - 1e-8,
                "perturbing coordinate {i} by {delta} lowered the NLL: {perturbed_nll} < {}",
                result.conditional_nll
            );
        }
    }
}

#[test]
fn warm_started_mode_search_converges_to_the_same_mode_as_a_cold_start() {
    // Regression guard for issue #81 axis 1 phase 4b-ii-F: a warm start must switch to
    // `LineSearchMerit::ObjectiveValueWithRoundoffSlack` (keyed off whether `seed` was actually
    // usable, not merely present) or it stalls at its floor and burns the whole iteration budget
    // without moving, converging to a *worse* point under a tight iteration cap than a cold start
    // would reach.
    let plan = group_model();
    let s1 = subject("s1", [2.4, 0.9]);
    let s2 = subject("s2", [2.0, 0.7]);
    let members: Vec<&SubjectEvents> = vec![&s1, &s2];

    let cold = group_joint_mode_search(&plan, &members, 1e-9, 50, solver(), None).unwrap();
    assert!(cold.converged, "cold start expected to converge: {cold:?}");

    // Warm-started from the cold start's own converged mode: an already-converged seed is the
    // most stringent test of the roundoff-slack merit, since the plain merit's exact-decrease
    // requirement is least representable exactly there.
    let warm =
        group_joint_mode_search(&plan, &members, 1e-9, 50, solver(), Some(&cold.mode)).unwrap();
    assert!(warm.converged, "warm start expected to converge: {warm:?}");
    assert!(
        warm.iterations <= cold.iterations,
        "a warm start seeded from the cold start's own mode should need at most as many \
iterations: warm={} cold={}",
        warm.iterations,
        cold.iterations
    );
    for (w, c) in warm.mode.iter().zip(&cold.mode) {
        assert!(
            (w - c).abs() < 1e-6,
            "warm and cold start should converge to the same mode: {w} vs {c}"
        );
    }

    // A mismatched-dimension seed silently falls back to the zero start (existing contract) and
    // must therefore keep the plain merit, not the roundoff-slack one -- confirm it still
    // converges rather than being penalized by a merit meant only for a genuine warm start.
    let bad_seed = vec![0.0; cold.mode.len() + 1];
    let fallback =
        group_joint_mode_search(&plan, &members, 1e-9, 50, solver(), Some(&bad_seed)).unwrap();
    assert!(
        fallback.converged,
        "a dimension-mismatched seed must fall back to a cold start, not fail: {fallback:?}"
    );
}

#[test]
fn two_groups_with_different_data_converge_to_different_kappa_modes() {
    let plan = group_model();
    // Group "a": both subjects' observations sit well above group "b"'s -- their fitted CL_i
    // (hence kappa_g) must therefore differ substantially. This deliberately does not assert
    // which *sign* each group's own kappa_g lands on (that depends on the joint mode's own
    // eta/kappa split, not just the raw DV level) -- only that two groups with clearly different
    // data are not silently pulled to the identical (or near-identical) shared draw, which is
    // what a "kappa_g accidentally not wired into the arrow's root" bug would produce.
    let a1 = subject("a1", [3.3, 1.6]);
    let a2 = subject("a2", [3.1, 1.5]);
    let b1 = subject("b1", [1.2, 0.25]);
    let b2 = subject("b2", [1.1, 0.22]);

    let a = group_joint_mode_search(&plan, &[&a1, &a2], 1e-9, 50, solver(), None).unwrap();
    let b = group_joint_mode_search(&plan, &[&b1, &b2], 1e-9, 50, solver(), None).unwrap();
    assert!(a.converged && b.converged);

    let kappa_a = a.mode[0];
    let kappa_b = b.mode[0];
    assert!(
        (kappa_a - kappa_b).abs() > 0.1,
        "two groups with clearly different data must not converge to (nearly) the same shared \
kappa_g: {kappa_a} vs {kappa_b}"
    );
}
