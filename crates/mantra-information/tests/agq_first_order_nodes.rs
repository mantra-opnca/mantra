//! Issue #252 follow-up: first-order node blocks.
//!
//! The adaptive gradient reads only `Q`, `Q_eta` and `Q_theta` at an off-mode node, so a
//! gradient-only call evaluates the engine's first-order joint pass (`conditional_nll_joint_gradient`)
//! there instead of the second-order one. Three gates, over every kernel and likelihood shape the
//! scope guard admits (including the shapes no earlier AGQ test exercised: hidden-Markov,
//! `mixed_likelihood`, multi-endpoint):
//!
//! 1. the engine's first-order joint gradient equals the gradient of the second-order function it
//!    replaces, at several etas (round-off for closed-form kernels, solver tolerance for `generic_ode`);
//! 2. the population gradient from the first-order node path equals the gradient the Hessian path
//!    (second-order node blocks) returns for the same objective;
//! 3. both equal central finite differences of the finite-`n` objective, so agreement is not two
//!    copies of one error; a first-order block spliced into the *Hessian* path fails gate 2.

#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::{
    conditional_nll, conditional_nll_joint_gradient, conditional_nll_joint_gradient_hessian,
    evaluate_population_with_approximation,
};
use mantra_information::{
    population_agq_nll_gradient_cached, population_agq_nll_observed_hessian_cached,
};
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::SpdPoint;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GenericOdeTolerances,
    MarginalApproximation, RuntimePolicy,
};

fn tight_policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        generic_ode_solver: GenericOdeSolverPolicy {
            tolerances: GenericOdeTolerances {
                rtol: 1e-11,
                atol: 1e-13,
                ..GenericOdeTolerances::default()
            },
            ..GenericOdeSolverPolicy::default()
        },
        ..RuntimePolicy::default()
    }
}

fn load(model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let root = format!("{}/../..", env!("CARGO_MANIFEST_DIR"));
    let model = load_model_package(&std::fs::read(format!("{root}/{model}")).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(&std::fs::read(format!("{root}/{events}")).unwrap()).unwrap();
    (model, compile_event_document(&events.document).unwrap())
}

struct Case {
    label: &'static str,
    model: &'static str,
    events: &'static str,
    /// Relative tolerance between first- and second-order results.
    tolerance: f64,
    /// The engine entry points take an already-folded plan: a free `omega` cell is promoted to a
    /// fixed coordinate by the information layer (`OmegaCellFold`), so only the population gate runs.
    engine_level: bool,
}

const CASES: &[Case] = &[
    Case {
        label: "analytical one-compartment oral",
        model: "fixtures/one_compartment_oral.model.json",
        events: "fixtures/one_compartment_oral.events.json",
        tolerance: 1e-9,
        engine_level: true,
    },
    Case {
        label: "matrix_exponential two-compartment",
        model: "fixtures/two_compartment_matrix_exponential.model.json",
        events: "fixtures/two_compartment_matrix_exponential.events.json",
        tolerance: 1e-9,
        engine_level: true,
    },
    Case {
        label: "michaelis_menten elimination",
        model: "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json",
        events: "fixtures/one_compartment_iv_bolus_michaelis_menten.events.json",
        tolerance: 1e-7,
        engine_level: true,
    },
    Case {
        label: "two endpoints (parent/metabolite)",
        model: "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json",
        events: "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json",
        tolerance: 1e-9,
        engine_level: true,
    },
    Case {
        label: "iov_lumped (masked first-order)",
        model: "fixtures/one_compartment_oral_iov_lumped.model.json",
        events: "fixtures/one_compartment_oral_iov_lumped.events.json",
        tolerance: 1e-9,
        engine_level: true,
    },
    Case {
        label: "iov_lumped, dense three-effect (validation fixture)",
        model: "validation/iov_lumped_eta/fixtures/initial_iov_lumped.model.json",
        events: "validation/iov_lumped_eta/fixtures/population.events.json",
        tolerance: 1e-9,
        engine_level: true,
    },
    Case {
        label: "free sigma leaf",
        model: "validation/omega_sigma_leaves/fixtures/sigma_mean_scale_variance_form.model.json",
        events: "validation/omega_sigma_leaves/fixtures/sigma_mean_scale.events.json",
        tolerance: 1e-9,
        engine_level: true,
    },
    Case {
        label: "free omega leaf",
        model: "validation/omega_sigma_leaves/fixtures/omega_mean_scale_variance_form.model.json",
        events: "validation/omega_sigma_leaves/fixtures/omega_mean_scale.events.json",
        tolerance: 1e-9,
        engine_level: false,
    },
    Case {
        label: "hidden-Markov chain on a generic_ode",
        model: "validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json",
        events: "validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json",
        tolerance: 1e-6,
        engine_level: true,
    },
    Case {
        label: "mixed_likelihood (CUB)",
        model: "validation/mixed_likelihoods/fixtures/cub.model.json",
        events: "validation/mixed_likelihoods/fixtures/cub.events.json",
        tolerance: 1e-9,
        engine_level: true,
    },
    Case {
        label: "mixed_likelihood (zero-inflated Poisson)",
        model: "validation/mixed_likelihoods/fixtures/zero_inflated_poisson.model.json",
        events: "validation/mixed_likelihoods/fixtures/zero_inflated_poisson.events.json",
        tolerance: 1e-9,
        engine_level: true,
    },
];

fn assert_close(first: &[f64], second: &[f64], tolerance: f64, label: &str) {
    assert_eq!(first.len(), second.len(), "{label}: length");
    for (i, (a, b)) in first.iter().zip(second).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * b.abs().max(1.0),
            "{label}[{i}]: first-order {a} vs second-order {b}"
        );
    }
}

/// Gate 1, per subject and at three etas (the mode neighbourhood and two off-mode points), so the
/// off-mode `Q_eta` terms the node path depends on are exercised, not only the stationary point.
fn assert_engine_parity(
    label: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    tolerance: f64,
) {
    let q = plan.eta_dimension();
    for subject in population.subjects.iter().take(2) {
        for scale in [0.0, 0.3, -0.7] {
            let eta: Vec<f64> = (0..q).map(|k| scale * (1.0 + 0.4 * k as f64)).collect();
            let solver = tight_policy().generic_ode_solver;
            let (nll1, g1) = conditional_nll_joint_gradient(plan, subject, &eta, solver).unwrap();
            let (nll2, g2, _) =
                conditional_nll_joint_gradient_hessian(plan, subject, &eta, solver).unwrap();
            let label = format!("{label} (eta scale {scale})");
            assert!(
                (nll1 - nll2).abs() <= tolerance * nll2.abs().max(1.0),
                "{label}: value {nll1} vs {nll2}"
            );
            assert_close(&g1, &g2, tolerance, &label);
        }
    }
}

/// The shared first-order record chain is common to both engine functions, so first-vs-second-order
/// agreement cannot see an error *in* it. This is the independent check: central finite differences
/// of the conditional objective itself over the joint `[fixed_log; residual_log; eta]` coordinate.
fn assert_engine_fd(
    label: &str,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    tolerance: f64,
) {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let q = plan.eta_dimension();
    let solver = tight_policy().generic_ode_solver;
    let subject = &population.subjects[0];
    let nll_at = |theta: &[f64]| -> f64 {
        let moved = plan
            .with_fixed_log_coordinates(&theta[..p])
            .unwrap()
            .with_residual_log_coordinates(&theta[p..p + r])
            .unwrap();
        conditional_nll(&moved, subject, &theta[p + r..], solver).unwrap()
    };
    let eta: Vec<f64> = (0..q).map(|k| 0.25 - 0.3 * k as f64).collect();
    let mut centre = plan.fixed_log_coordinates();
    centre.extend(plan.residual_log_coordinates());
    centre.extend(&eta);
    let (_, gradient) = conditional_nll_joint_gradient(plan, subject, &eta, solver).unwrap();
    assert_eq!(gradient.len(), centre.len(), "{label}");
    let h = 1e-5;
    for i in 0..centre.len() {
        let (mut plus, mut minus) = (centre.clone(), centre.clone());
        plus[i] += h;
        minus[i] -= h;
        let fd = (nll_at(&plus) - nll_at(&minus)) / (2.0 * h);
        assert!(
            (gradient[i] - fd).abs() <= tolerance * fd.abs().max(1.0),
            "{label}: d/dtheta[{i}] first-order {} vs finite difference {fd}",
            gradient[i]
        );
    }
}

#[test]
fn the_engine_first_order_joint_gradient_matches_finite_differences_of_the_objective() {
    for case in CASES.iter().filter(|case| case.engine_level) {
        let (plan, population) = load(case.model, case.events);
        assert_engine_fd(case.label, &plan, &population, 2e-5_f64.max(case.tolerance));
    }
    let (plan, population) = bound_residual_oral();
    assert_engine_fd("residual-effect binding", &plan, &population, 2e-5);
}

#[test]
fn the_engine_first_order_joint_gradient_is_the_gradient_of_the_second_order_one() {
    for case in CASES.iter().filter(|case| case.engine_level) {
        let (plan, population) = load(case.model, case.events);
        assert_engine_parity(case.label, &plan, &population, case.tolerance);
    }
}

/// A Subject-level residual-effect binding (`SIGMA_ADD` scaled by `exp(ETA_V)`): the residual
/// scale depends on an eta, so the gradient has a direct `eta` term the record chain must carry
/// (the binding term of the shared first-order record chain).
fn bound_residual_oral() -> (ExecutableModelPlan, SegmentedPopulation) {
    let root = format!("{}/../../fixtures", env!("CARGO_MANIFEST_DIR"));
    let mut package = load_model_package(
        &std::fs::read(format!("{root}/one_compartment_oral.model.json")).unwrap(),
    )
    .unwrap()
    .package;
    package
        .scientific_model
        .residual_effects
        .push(mantra_model::ResidualEffectBinding {
            id: mantra_types::SemanticId("ROG_SIGMA_ADD".into()),
            scale: mantra_types::SemanticId("SIGMA_ADD".into()),
            effect: mantra_types::SemanticId("ETA_V".into()),
        });
    let plan = package.compile().unwrap();
    assert_eq!(
        plan.residual_effect_bindings[0].level,
        mantra_model::ResidualEffectLevel::Subject
    );
    let events = load_event_document(
        &std::fs::read(format!("{root}/one_compartment_oral.events.json")).unwrap(),
    )
    .unwrap();
    (plan, compile_event_document(&events.document).unwrap())
}

#[test]
fn a_subject_level_residual_effect_binding_agrees_at_first_and_second_order() {
    let (plan, population) = bound_residual_oral();
    assert_engine_parity("residual-effect binding", &plan, &population, 1e-9);
    let first =
        population_agq_nll_gradient_cached(&plan, &population, &tight_policy(), 3, None).unwrap();
    let second =
        population_agq_nll_observed_hessian_cached(&plan, &population, &tight_policy(), 3, None)
            .unwrap();
    assert_close(
        &first.gradient.gradient.values,
        &second.gradient.gradient.values,
        1e-8,
        "residual-effect binding population gradient",
    );
}

/// Gate 2: the population gradient through first-order node blocks is the gradient the
/// second-order node blocks give.
#[test]
fn the_first_order_node_path_returns_the_second_order_paths_gradient() {
    for case in CASES {
        let (plan, population) = load(case.model, case.events);
        for nodes in [3usize, 5] {
            if plan.eta_dimension() > 2 && nodes > 3 {
                continue;
            }
            let first = population_agq_nll_gradient_cached(
                &plan,
                &population,
                &tight_policy(),
                nodes,
                None,
            )
            .unwrap();
            let second = population_agq_nll_observed_hessian_cached(
                &plan,
                &population,
                &tight_policy(),
                nodes,
                None,
            )
            .unwrap();
            assert_close(
                &first.gradient.gradient.values,
                &second.gradient.gradient.values,
                case.tolerance.max(1e-8),
                &format!("{} n={nodes}", case.label),
            );
            assert!(
                (first.objective - second.objective).abs() <= 1e-9 * first.objective.abs().max(1.0),
                "{}: objective {} vs {}",
                case.label,
                first.objective,
                second.objective
            );
        }
    }
}

/// Gate 3: the first-order-node gradient is the gradient of the objective (finite differences of
/// the finite-`n` value, re-solving the mode), not a second copy of one error. The `sigma`/`omega`
/// leaf plans change chart on the covariance coordinates, so the check runs on the cases whose theta
/// layout is `[fixed_log; residual_log; omega_log_cholesky]`.
#[test]
fn the_first_order_node_gradient_matches_finite_differences_of_the_objective() {
    for label in [
        "matrix_exponential two-compartment",
        "two endpoints (parent/metabolite)",
        "mixed_likelihood (CUB)",
        "hidden-Markov chain on a generic_ode",
    ] {
        let case = CASES.iter().find(|c| c.label == label).unwrap();
        let (plan, population) = load(case.model, case.events);
        let nodes = 3;
        let analytic =
            population_agq_nll_gradient_cached(&plan, &population, &tight_policy(), nodes, None)
                .unwrap()
                .gradient
                .gradient
                .values;
        let objective = |plan: &ExecutableModelPlan| -> f64 {
            evaluate_population_with_approximation(
                plan,
                &population,
                &tight_policy(),
                MarginalApproximation::from_nodes(nodes).unwrap(),
                None,
                None,
            )
            .unwrap()
            .objective
            .unwrap()
        };
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_ids().len();
        let q = plan.omega_free_dimension();
        let mut theta = plan.fixed_log_coordinates();
        theta.extend(plan.residual_log_coordinates());
        theta.extend(
            plan.free_omega_chart_point()
                .unwrap()
                .coordinates()
                .unwrap(),
        );
        let at = |theta: &[f64]| -> ExecutableModelPlan {
            let (fixed, rest) = theta.split_at(p);
            let (residual, omega) = rest.split_at(r);
            let moved = plan
                .with_fixed_log_coordinates(fixed)
                .unwrap()
                .with_residual_log_coordinates(residual)
                .unwrap();
            let free = SpdPoint::from_coordinates(q, omega)
                .unwrap()
                .matrix()
                .clone();
            moved.with_omega(&plan.expand_omega_like(&free)).unwrap()
        };
        // Held parameters have no gradient entry; the free ones are a subsequence of theta.
        let free = {
            let mut free = plan.free_fixed_indices();
            free.extend(plan.free_residual_indices().into_iter().map(|i| p + i));
            free.extend(p + r..theta.len());
            free
        };
        assert_eq!(free.len(), analytic.len(), "{label}: free coordinates");
        let h = 2e-5;
        for (slot, &coordinate) in free.iter().enumerate() {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[coordinate] += h;
            minus[coordinate] -= h;
            let fd = (objective(&at(&plus)) - objective(&at(&minus))) / (2.0 * h);
            assert!(
                (analytic[slot] - fd).abs() <= 5e-5 * fd.abs().max(1.0),
                "{label}: d/dtheta[{coordinate}] analytic {} vs finite difference {fd}",
                analytic[slot]
            );
        }
    }
}
