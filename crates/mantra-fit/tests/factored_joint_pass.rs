//! Issue #434: the factored joint pass (`ExecutionPolicy::joint_pass`) is a declared realization
//! of the Laplace closure's joint derivative. A fit under it ends where the direct fit ends, to
//! rounding, names the pass in its result, is the same bits at every thread count, and leaves a
//! direct fit's bytes as they were; a plan it does not cover is refused before any evaluation.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{
    load_model_package, ExecutableModelPlan, LaplaceGradientBackend, RuntimePolicy,
};
use mantra_types::{ExecutionPolicy, JointPassRealization};
use serde_json::json;

fn compile(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population =
        compile_event_document(&load_event_document(events).unwrap().document).unwrap();
    (plan, population)
}

fn policy(base: &RuntimePolicy, pass: JointPassRealization, threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        execution: ExecutionPolicy {
            joint_pass: pass,
            ..ExecutionPolicy::default()
        },
        num_threads: Some(threads),
        ..base.clone()
    }
}

#[test]
fn a_factored_fit_names_its_pass_and_ends_where_the_direct_fit_does() {
    let (plan, population) = compile(
        include_bytes!("../../../validation/basic/fixtures/simple_initial.model.json"),
        include_bytes!("../../../validation/basic/fixtures/simple_population.events.json"),
    );
    let config = FitConfig {
        max_iterations: 300,
        ..FitConfig::default()
    };
    // `rtr` reads the fourth-order pass for its metric, `lbfgs` under the full closure the
    // third-order one for its gradient, and `lbfgs` under `Auto` the adjoint gradient, which the
    // factored pass contracts in the individual values (the direct fit runs the closure there).
    let closure = RuntimePolicy {
        laplace_gradient_backend: LaplaceGradientBackend::FullImplicitClosure,
        ..RuntimePolicy::default()
    };
    for (optimizer, base) in [
        (OptimizerKind::Rtr, RuntimePolicy::default()),
        (OptimizerKind::Lbfgs, closure),
        (OptimizerKind::Lbfgs, RuntimePolicy::default()),
    ] {
        let fit = |pass: JointPassRealization, threads: usize| -> FitResult {
            let policy = policy(&base, pass, threads);
            fit_with_optimizer(optimizer, &plan, &population, &policy, &config).unwrap()
        };
        let direct = fit(JointPassRealization::Direct, 2);
        assert_eq!(direct.execution, None, "{optimizer:?}");
        assert!(!serde_json::to_string(&direct)
            .unwrap()
            .contains("joint_pass"));

        let factored = fit(JointPassRealization::Factored, 2);
        if optimizer == OptimizerKind::Lbfgs
            && base.laplace_gradient_backend == LaplaceGradientBackend::Auto
        {
            assert_eq!(
                (
                    direct.laplace_gradient_backend,
                    factored.laplace_gradient_backend
                ),
                (
                    Some(LaplaceGradientBackend::FullImplicitClosure),
                    Some(LaplaceGradientBackend::ImplicitAdjoint)
                )
            );
        }
        let written = serde_json::to_value(&factored).unwrap();
        assert_eq!(
            written["execution"],
            json!({
                "numerical_mode": "strict",
                "reduction": "ordered_left_fold",
                "joint_pass": "factored"
            }),
            "{optimizer:?}"
        );
        for threads in [1, 5] {
            assert_eq!(
                serde_json::to_value(fit(JointPassRealization::Factored, threads)).unwrap(),
                written,
                "{optimizer:?} at {threads} threads"
            );
        }

        assert!(direct.converged && factored.converged, "{optimizer:?}");
        // The factored pass ran: its fit is not the direct fit's bits.
        let bits = |fit: &FitResult| -> Vec<u64> {
            std::iter::once(fit.objective)
                .chain(fit.model.parameters.iter().map(|parameter| parameter.value))
                .map(f64::to_bits)
                .collect()
        };
        assert_ne!(bits(&direct), bits(&factored), "{optimizer:?}");
        // The passes differ in their last bits, so the fits are different runs of one problem:
        // each estimate within 1e-6 of itself, the objective within 1e-9.
        assert!(
            (direct.objective - factored.objective).abs() <= 1e-9 * direct.objective.abs().max(1.0),
            "{optimizer:?}: {} against {}",
            direct.objective,
            factored.objective
        );
        for (a, b) in direct
            .model
            .parameters
            .iter()
            .zip(&factored.model.parameters)
        {
            assert!(
                (a.value - b.value).abs() <= 1e-6 * a.value.abs().max(1e-3),
                "{optimizer:?} {:?}: {} against {}",
                a.id,
                a.value,
                b.value
            );
        }
    }
}

#[test]
fn a_plan_the_factored_pass_does_not_cover_is_refused_before_the_fit() {
    let (plan, population) = compile(
        include_bytes!("../../../fixtures/two_compartment_matrix_exponential.model.json"),
        include_bytes!("../../../fixtures/two_compartment_matrix_exponential.events.json"),
    );
    let policy = policy(
        &RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        },
        JointPassRealization::Factored,
        1,
    );
    let error = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &FitConfig::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("factored joint pass") && error.contains("reads the plan's leaves"),
        "{error}"
    );
}
