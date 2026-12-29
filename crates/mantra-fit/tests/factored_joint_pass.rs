//! Issue #434: the factored joint pass (`ExecutionPolicy::joint_pass`) is a declared realization
//! of the Laplace closure's joint derivative. A fit under it ends where the direct fit ends, to
//! rounding, names the pass in its result, is the same bits at every thread count, and leaves a
//! direct fit's bytes as they were; a plan it does not cover is refused before any evaluation.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::uncertainty::{estimate_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{
    load_model_package, ExecutableModelPlan, LaplaceGradientBackend, MarginalApproximation,
    RuntimePolicy,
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

/// Event times under a constant hazard with a subject effect: a model whose solve is proved affine,
/// so the pass covers its dynamics, and whose likelihood reads the cumulative hazard's state.
fn constant_hazard() -> (ExecutableModelPlan, SegmentedPopulation) {
    let model = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "constant-hazard",
            "parameters": [{"id": "H0", "value": 0.1, "unit": {"symbol": "1/h"},
                "domain": "positive", "role": "structural"}],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.3]]}],
            "individual_parameters": [{"id": "H_i", "unit": {"symbol": "1/h"},
                "expression": {"op": "multiply", "args": [{"op": "fixed", "id": "H0"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "state", "id": "A"}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"outputs": [
                {"id": "HAZ", "expression": {"op": "individual", "id": "H_i"}}]},
            "endpoints": [{"id": "EVENT", "component": "PK",
                "prediction": {"output": {"id": "HAZ"}},
                "likelihood": {"kind": "time_to_event", "end_of_follow_up": "FU"}}]
        }
    });
    let records: Vec<_> = (0..24)
        .flat_map(|i| {
            let subject = format!("S{i:02}");
            // The end of follow-up, which the fit's sampled score metric censors its draws at.
            let follow_up = json!({"subject": subject, "source_row": 2 * i, "time": 0.0,
                "order": null, "kind": "covariate_value", "covariate": "FU", "value": 24.0});
            let event = if i % 4 == 3 {
                json!({"subject": subject, "source_row": 2 * i + 1, "time": 24.0, "order": null,
                    "kind": "censored_observation", "direction": "right", "uloq": 24.0,
                    "endpoint": "EVENT"})
            } else {
                let time = 0.7 + 0.9 * f64::from(i);
                json!({"subject": subject, "source_row": 2 * i + 1, "time": time, "order": null,
                    "kind": "observation", "value": time, "endpoint": "EVENT"})
            };
            [follow_up, event]
        })
        .collect();
    let events = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "FU", "value": {"type": "numeric", "unit": "h"},
            "missingness": {"policy": "forbidden"}}],
        "records": records
    });
    compile(
        &serde_json::to_vec(&model).unwrap(),
        &serde_json::to_vec(&events).unwrap(),
    )
}

/// The likelihood reads the state at every record, which is the plan's own property: found before
/// the fit, so the default never meets it at a subject.
#[test]
fn a_likelihood_that_reads_the_state_is_refused_before_the_fit() {
    let (plan, population) = constant_hazard();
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
        error.contains("factored joint pass") && error.contains("a likelihood reads the state"),
        "{error}"
    );
    assert!(!error.contains("S00"), "{error}");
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

/// Issue #476: `auto` is the factored fit byte for byte where the plan is covered and the
/// optimizer reads a joint pass, at every lane count, and the direct fit byte for byte, with
/// nothing named, everywhere else.
#[test]
fn auto_is_the_factored_fit_where_it_is_covered_and_the_direct_fit_elsewhere() {
    let simple = compile(
        include_bytes!("../../../validation/basic/fixtures/simple_initial.model.json"),
        include_bytes!("../../../validation/basic/fixtures/simple_population.events.json"),
    );
    let uncovered = compile(
        include_bytes!("../../../fixtures/two_compartment_matrix_exponential.model.json"),
        include_bytes!("../../../fixtures/two_compartment_matrix_exponential.events.json"),
    );
    let process_noise = compile(
        include_bytes!(
            "../../../validation/differential_classes/slices/sde/oral_process_noise.model.json"
        ),
        include_bytes!(
            "../../../validation/differential_classes/slices/sde/oral_process_noise.events.json"
        ),
    );
    let hazard = constant_hazard();
    let short = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let expected_curvature = FitConfig {
        marginal_approximation: MarginalApproximation::LaplaceExpectedCurvatureContinuous,
        ..short.clone()
    };
    let fit = |(plan, population): &(ExecutableModelPlan, SegmentedPopulation),
               optimizer,
               config: &FitConfig,
               pass,
               lanes| {
        let base = RuntimePolicy {
            lanes,
            ..RuntimePolicy::default()
        };
        let mut value = serde_json::to_value(
            fit_with_optimizer(optimizer, plan, population, &policy(&base, pass, 2), config)
                .unwrap(),
        )
        .unwrap();
        // How many passes ran in lanes is what the lane count changes.
        value.as_object_mut().unwrap().remove("lanes");
        for iteration in value["iterations"].as_array_mut().unwrap() {
            if let Some(evaluations) = iteration
                .get_mut("evaluations")
                .and_then(|evaluations| evaluations.as_object_mut())
            {
                evaluations.remove("passes_offered_to_lanes");
            }
        }
        value
    };
    use JointPassRealization::{Auto, Direct, Factored};
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Lbfgs,
        OptimizerKind::Fisher,
    ] {
        let factored = fit(&simple, optimizer, &short, Factored, None);
        assert_eq!(factored["execution"]["joint_pass"], "factored");
        for lanes in [None, Some(4)] {
            assert_eq!(
                fit(&simple, optimizer, &short, Auto, lanes),
                factored,
                "{optimizer:?} with lanes {lanes:?}"
            );
        }
    }
    for (what, data, optimizer, config) in [
        (
            "a plan the pass does not cover",
            &uncovered,
            OptimizerKind::Rtr,
            &short,
        ),
        (
            "a plan with process noise",
            &process_noise,
            OptimizerKind::Lbfgs,
            &short,
        ),
        (
            "a likelihood that reads the state",
            &hazard,
            OptimizerKind::Rtr,
            &short,
        ),
        (
            "an optimizer that reads no joint pass",
            &simple,
            OptimizerKind::JointSimultaneous,
            &short,
        ),
        (
            "an objective whose closure reads none",
            &simple,
            OptimizerKind::Rtr,
            &expected_curvature,
        ),
    ] {
        let auto = fit(data, optimizer, config, Auto, None);
        assert_eq!(auto, fit(data, optimizer, config, Direct, None), "{what}");
        assert!(auto.get("execution").is_none(), "{what}");
    }
}

/// Issue #476: a fit's uncertainty report under `auto` takes the pass the fit named, so one
/// `execution` entry names both; a direct fit's report is the direct one.
#[test]
fn a_report_under_auto_takes_the_pass_its_fit_named() {
    let bytes = include_bytes!("../../../validation/basic/fixtures/simple_initial.model.json");
    let package = load_model_package(bytes).unwrap().package;
    let (plan, population) = compile(
        bytes,
        include_bytes!("../../../validation/basic/fixtures/simple_population.events.json"),
    );
    let base = RuntimePolicy::default();
    let report = |fit: &FitResult, pass| {
        serde_json::to_value(
            estimate_parameter_uncertainty(
                &package,
                fit,
                &population,
                &policy(&base, pass, 2),
                &ParameterUncertaintyRequest::default(),
            )
            .unwrap(),
        )
        .unwrap()
    };
    use JointPassRealization::{Auto, Direct, Factored};
    let config = FitConfig {
        max_iterations: 300,
        ..FitConfig::default()
    };
    let fit = |pass| {
        fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &population,
            &policy(&base, pass, 2),
            &config,
        )
        .unwrap()
    };
    let (direct, factored) = (fit(Direct), fit(Auto));
    assert_ne!(report(&factored, Factored), report(&factored, Direct));
    assert_eq!(report(&factored, Auto), report(&factored, Factored));
    assert_eq!(report(&direct, Auto), report(&direct, Direct));
}
