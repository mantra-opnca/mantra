//! Issue #17: a fit that asks for lanes is the fit that does not, and its result says what the
//! request amounted to.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{fit_with_optimizer, FitConfig, LaneUse, OptimizerKind};
use mantra_model::{
    load_model_package, ExecutableModelPlan, LaplaceGradientBackend, RtrCurvature, RuntimePolicy,
};
use serde_json::Value;

fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(include_bytes!(
        "../../../validation/basic/fixtures/simple_initial.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = compile_event_document(
        &load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    (plan, population)
}

/// A fit's result as it is written, without what records the use of lanes.
fn without_lane_records(mut result: Value) -> Value {
    result.as_object_mut().unwrap().remove("lanes");
    for iteration in result["iterations"].as_array_mut().unwrap() {
        if let Some(evaluations) = iteration
            .get_mut("evaluations")
            .and_then(Value::as_object_mut)
        {
            evaluations.remove("passes_offered_to_lanes");
            evaluations.remove("passes_in_lanes");
        }
    }
    result
}

#[test]
fn a_fit_with_lanes_is_the_fit_without_and_reports_its_lane_use() {
    let (plan, population) = fixture();
    let subjects = population.subjects.len() as u64;
    let config = FitConfig {
        max_iterations: 6,
        ..FitConfig::default()
    };
    let adaptive = RuntimePolicy {
        rtr_curvature: RtrCurvature::Adaptive,
        ..RuntimePolicy::default()
    };
    // The default optimizer takes its gradient and Hessian from the Laplace closure, whose pass
    // per subject is what lanes carry: fourth order, or third in the adaptive phase.
    for (name, base) in [("exact", RuntimePolicy::default()), ("adaptive", adaptive)] {
        let fit = |lanes: Option<usize>, threads: usize| {
            let policy = RuntimePolicy {
                lanes,
                num_threads: Some(threads),
                ..base.clone()
            };
            fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy, &config).unwrap()
        };
        let plain = fit(None, 1);
        assert_eq!(plain.lanes, None);
        let written = serde_json::to_string(&plain).unwrap();
        assert!(
            !written.contains("lanes"),
            "a fit that asked for none writes nothing about lanes"
        );
        let plain = serde_json::to_value(&plain).unwrap();
        assert!(plain["iterations"].as_array().unwrap().len() >= 2);
        assert_eq!(serde_json::to_value(fit(Some(1), 2)).unwrap(), plain);

        for (lanes, threads) in [(2, 1), (4, 2), (8, 1)] {
            let laned = fit(Some(lanes), threads);
            let used = laned.lanes.expect("a fit that asked for lanes says so");
            assert_eq!(used.requested, lanes, "{name}");
            // Every closure offers every subject's pass, and this kernel takes all of them.
            assert!(
                used.passes_offered >= 2 * subjects && used.passes_offered % subjects == 0,
                "{name}: {used:?}"
            );
            assert_eq!(used.passes_in_lanes, used.passes_offered, "{name}");
            assert_eq!(
                without_lane_records(serde_json::to_value(&laned).unwrap()),
                plain,
                "{name}: {lanes} lanes, {threads} threads"
            );
        }
    }

    // A fit that takes its gradient from the adjoint and no closure has no pass to offer, and
    // its result says so rather than saying nothing.
    let quasi_newton = |lanes: Option<usize>| {
        let policy = RuntimePolicy {
            lanes,
            laplace_gradient_backend: LaplaceGradientBackend::ImplicitAdjoint,
            ..RuntimePolicy::default()
        };
        fit_with_optimizer(OptimizerKind::Lbfgs, &plan, &population, &policy, &config).unwrap()
    };
    let laned = quasi_newton(Some(4));
    assert_eq!(
        laned.lanes,
        Some(LaneUse {
            requested: 4,
            passes_offered: 0,
            passes_in_lanes: 0
        })
    );
    assert_eq!(
        without_lane_records(serde_json::to_value(&laned).unwrap()),
        serde_json::to_value(quasi_newton(None)).unwrap()
    );

    // A count with no lane pass is refused by every optimizer, including one with nothing to
    // offer, so a request is never quietly dropped.
    for optimizer in [OptimizerKind::Rtr, OptimizerKind::Lbfgs] {
        let policy = RuntimePolicy {
            lanes: Some(3),
            ..RuntimePolicy::default()
        };
        let error = fit_with_optimizer(optimizer, &plan, &population, &policy, &config)
            .unwrap_err()
            .to_string();
        assert!(error.contains("lanes must be 1, 2, 4 or 8"), "{error}");
    }
}
