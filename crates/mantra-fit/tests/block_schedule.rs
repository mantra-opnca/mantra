//! Issue #177: the alternating schedule descends the joint fit's own objective and stops on its
//! gradient over every coordinate.

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{lmm_data, plan, population, root, LMM_MODEL};

use mantra_fit::block_schedule::BlockSchedule;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::RuntimePolicy;

fn config(steps: Option<(usize, usize)>, iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations: iterations,
        block_schedule: steps.map(|(network_steps, population_steps)| BlockSchedule {
            network_steps,
            population_steps,
        }),
        ..FitConfig::default()
    }
}

/// A fitted model's plan.
fn compiled(model: &mantra_model::ScientificModel) -> mantra_model::ExecutableModelPlan {
    let package = root().join("fixtures/neural_covariate.model.json");
    let mut package = mantra_model::load_model_package(&std::fs::read(package).unwrap())
        .unwrap()
        .package;
    package.scientific_model = model.clone();
    package.compile().unwrap()
}

#[test]
fn turns_move_one_block_each_and_lower_the_joint_objective() {
    let plan = plan("fixtures/neural_covariate.model.json");
    let population = population("fixtures/neural_covariate.events.json");
    let policy = RuntimePolicy::default();
    let run = |steps, iterations| {
        fit_with_optimizer(
            OptimizerKind::Lbfgs,
            &plan,
            &population,
            &policy,
            &config(steps, iterations),
        )
        .unwrap()
    };
    let start = mantra_fit::geometric_uncertainty::coordinates_of(&plan).unwrap();
    let after = |iterations| {
        let fit = run(Some((2, 2)), iterations);
        let plan = compiled(&fit.model);
        (
            mantra_fit::geometric_uncertainty::coordinates_of(&plan).unwrap(),
            fit,
        )
    };
    let (network_turn, fit) = after(2);
    assert!(fit
        .optimizer
        .contains("[schedule=alternating(network 2, population 2)]"));
    let moved: Vec<bool> = start
        .iter()
        .zip(&network_turn)
        .map(|(a, b)| (a - b).abs() > 1e-12 * a.abs().max(1.0))
        .collect();
    let (both, _) = after(4);
    let moved_later: Vec<bool> = network_turn
        .iter()
        .zip(&both)
        .map(|(a, b)| (a - b).abs() > 1e-12 * a.abs().max(1.0))
        .collect();
    // The two turns move disjoint blocks that cover the coordinates.
    assert!(moved.contains(&true) && moved.contains(&false));
    assert!(moved.iter().zip(&moved_later).all(|(a, b)| !(*a && *b)));
    let objectives: Vec<f64> = run(Some((2, 2)), 12)
        .iterations
        .iter()
        .map(|i| i.objective)
        .collect();
    assert!(
        objectives.windows(2).all(|w| w[1] <= w[0] + 1e-9),
        "{objectives:?}"
    );
}

#[test]
fn a_plan_or_optimizer_with_no_blocks_is_refused_by_name() {
    let (_, data) = lmm_data(6);
    let policy = RuntimePolicy::default();
    let refused = |optimizer, plan: &_, data: &_| {
        fit_with_optimizer(optimizer, plan, data, &policy, &config(Some((1, 1)), 3))
            .unwrap_err()
            .to_string()
    };
    assert!(refused(OptimizerKind::Lbfgs, &plan(LMM_MODEL), &data).contains("network weights"));
    let neural = plan("fixtures/neural_covariate.model.json");
    let events = population("fixtures/neural_covariate.events.json");
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::NaturalGradient] {
        assert!(refused(optimizer, &neural, &events).contains("only bfgs and lbfgs"));
    }
}
