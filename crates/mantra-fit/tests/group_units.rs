//! Issue #494: a plan with group-level effects runs in a stage as a single-level plan whose subjects
//! are its groups (`mantra_engine::subject_unit`). The references are the engine's own group
//! closures, which share no evaluator with a unit above the members' passes, and the exact
//! marginal likelihood of a linear Gaussian hierarchy.

#[path = "support/group_chain.rs"]
mod chain;
#[path = "support/structured_cohorts.rs"]
mod cohorts;
#[path = "support/group_hub_recovery.rs"]
mod group_hub;
#[path = "support/group_occasion_recovery_fixture.rs"]
mod group_occasion;
#[path = "support/group_occasion_hub_recovery.rs"]
mod group_occasion_hub;

use mantra_fit::expectation_maximization::single_level_form;
use mantra_fit::{
    evaluate_importance_sampling, fit_variational, FitConfig, ImportanceSamplingPolicy,
    PopulationObjective, VariationalPolicy,
};
use mantra_information::{
    population_group_chain_laplace_nll_closure, population_group_laplace_nll_closure,
    population_group_occasion_laplace_nll_closure,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_model::{ExecutableModelPlan, GradingPolicy, RuntimePolicy};

fn group_cases() -> Vec<cohorts::Case> {
    (cohorts::cases().into_iter())
        .filter(|case| !case.plan.group_chain.is_empty())
        .collect()
}

fn form(case: &cohorts::Case) -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    single_level_form(&case.plan, &case.population, &cohorts::policy())
        .unwrap_or_else(|error| panic!("{}: {error}", case.name))
        .unwrap()
}

/// Fails under: a member's effects placed at another's, a tier instance shared by two groups, a
/// replica whose covariance is not its source's, a spare copy that is not integrated out, or a
/// covariance coordinate out of the package's order.
#[test]
fn a_unit_s_laplace_value_and_gradient_are_the_group_closure_s() {
    for case in group_cases() {
        let policy = cohorts::policy();
        let (plan, population) = form(&case);
        let (unit, _) =
            population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy)
                .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let objective = mantra_engine::evaluate_population(&plan, &population, &policy)
            .unwrap()
            .objective
            .unwrap();
        let (own, data, step) = (&case.plan, &case.population, 1e-4);
        let (value, gradient) = match case.name {
            "group" => {
                let c = population_group_laplace_nll_closure(own, data, &policy, step, None);
                c.map(|c| (c.objective, c.gradient))
            }
            "group_chain" => {
                let c = population_group_chain_laplace_nll_closure(own, data, &policy, step, None);
                c.map(|c| (c.objective, c.gradient))
            }
            _ => {
                let c =
                    population_group_occasion_laplace_nll_closure(own, data, &policy, step, None);
                c.map(|c| (c.objective, c.gradient))
            }
        }
        .unwrap();
        assert!(
            (objective - value).abs() < 1e-8 * value.abs(),
            "{}: {objective} against {value}",
            case.name,
        );
        assert_eq!(unit.gradient.values.len(), gradient.len(), "{}", case.name);
        // The group closures difference the log-determinant's gradient.
        let size = gradient.iter().fold(1.0_f64, |m, g| m.max(g.abs()));
        for (i, (a, b)) in unit.gradient.values.iter().zip(&gradient).enumerate() {
            assert!(
                (a - b).abs() < 1e-5 * size,
                "{}, {i}: {a} against {b}",
                case.name
            );
        }
    }
}

/// Fails under: a derivative placed by another map than the value's, at any order.
#[test]
fn a_unit_s_joint_derivatives_are_the_differences_of_the_order_below() {
    let solver = RuntimePolicy::default().generic_ode_solver;
    for case in group_cases() {
        let (plan, population) = form(&case);
        let unit = &population.subjects[0];
        let q = plan.eta_dimension();
        let latent: Vec<f64> = (0..q).map(|i| 0.1 - 0.03 * (i % 7) as f64).collect();
        let joint = |latent: &[f64]| {
            mantra_engine::observation_nll_joint_gradient_hessian(&plan, unit, latent, solver)
                .unwrap()
        };
        let (value, gradient, hessian) = joint(&latent);
        let at = mantra_engine::observation_nll_at_eta(&plan, unit, &latent, solver).unwrap();
        assert!((value - at).abs() < 1e-10 * at.abs().max(1.0));
        let (first, by_first) =
            mantra_engine::observation_nll_joint_gradient(&plan, unit, &latent, solver).unwrap();
        assert!((first - value).abs() < 1e-10 * value.abs().max(1.0));
        let third = mantra_engine::conditional_nll_joint_third_order_derivatives(
            &plan,
            unit,
            &latent,
            GradingPolicy::Dense,
            solver,
        )
        .unwrap();
        let shared = gradient.len() - q;
        let h = 1e-5;
        for k in 0..q {
            let moved = |by: f64| {
                let mut latent = latent.clone();
                latent[k] += by;
                joint(&latent)
            };
            let (up, down) = (moved(h), moved(-h));
            let c = shared + k;
            let close = |a: f64, b: f64, what: &str| {
                let scale = 1.0 + a.abs().max(b.abs());
                assert!(
                    (a - b).abs() < 1e-5 * scale,
                    "{} {what} {k}: {a} {b}",
                    case.name
                );
            };
            close(gradient[c], (up.0 - down.0) / (2.0 * h), "gradient");
            for i in 0..gradient.len() {
                close(by_first[i], gradient[i], "first-order pass");
                close(hessian[i][c], (up.1[i] - down.1[i]) / (2.0 * h), "hessian");
                let slope = (up.2[i][c] - down.2[i][c]) / (2.0 * h);
                close(third.d3[[i, c, c]], slope, "third order");
            }
        }
    }
}

fn importance(
    plan: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    threads: usize,
) -> mantra_fit::ImportanceEvaluationResult {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..cohorts::policy()
    };
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(ImportanceSamplingPolicy {
            draws: 400,
            ..Default::default()
        }),
        ..FitConfig::default()
    };
    evaluate_importance_sampling(plan, population, &policy, &config).unwrap()
}

/// On a linear Gaussian hierarchy each group's posterior is Gaussian, so the importance estimate
/// and the variational bound are both the exact marginal likelihood. Fails under a member counted
/// twice or left out, or an effect integrated under another block's covariance.
#[test]
fn the_linear_hierarchies_have_their_exact_marginal_likelihood() {
    let group = group_hub::exact_group_reference(0.2, 0.3, 1.5, 4, 3);
    let both = group_occasion_hub::exact_group_occasion_reference(0.2, 0.15, 0.3, 1.5, 3, 2);
    for (name, plan, population, exact) in [
        ("group", group.plan, group.population, group.reference_nll),
        ("both", both.plan, both.population, both.reference_nll),
    ] {
        let found = importance(&plan, &population, 4);
        assert!(
            (found.laplace_objective - exact).abs() < 1e-4 * exact.abs(),
            "{name}: Laplace {} against {exact}",
            found.laplace_objective
        );
        assert!(
            (found.objective - exact).abs() < 4.0 * found.standard_error + 1e-4 * exact.abs(),
            "{name}: {} (SE {}) against {exact}",
            found.objective,
            found.standard_error
        );
        assert!(found.single_level_form.is_some());
        assert_eq!(found.model, plan.model);
    }
}

#[test]
fn a_stage_on_groups_is_the_same_bits_at_every_thread_count() {
    for case in group_cases() {
        let of = |threads| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..cohorts::policy()
            };
            let config = FitConfig {
                population_objective: PopulationObjective::GaussianVariationalBound,
                allow_fewer_subjects_than_omega_coordinates: true,
                variational: Some(VariationalPolicy {
                    iterations: 2,
                    draws: 64,
                    ..VariationalPolicy::default()
                }),
                ..FitConfig::default()
            };
            let bound = fit_variational(&case.plan, &case.population, &policy, &config)
                .unwrap_or_else(|error| panic!("{}: {error}", case.name));
            let mut evaluation = importance(&case.plan, &case.population, threads);
            evaluation.rules = Default::default();
            (
                serde_json::to_string(&bound).unwrap(),
                serde_json::to_string(&evaluation).unwrap(),
            )
        };
        let one = of(1);
        for threads in [2, 8] {
            assert!(of(threads) == one, "{}: {threads} threads", case.name);
        }
    }
}
