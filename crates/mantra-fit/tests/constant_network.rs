//! Issue #447: a network whose every slot is a constant is part of the structural model. It adds
//! no free coordinate, and predictions, the conditional objective, the Laplace value, its gradient
//! and Hessian (which read derivatives of the network to fourth order) and whole fits agree with
//! the same function written out by hand, `tanh x` as `1 - 2 / (exp(2x) + 1)`.
//!
//! A derivative of the network dropped at any order, or a route that takes a plan with a network
//! for one with weights, fails here.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::uncertainty::compile_with_held;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient_cached_shared,
    population_laplace_nll_implicit_adjoint_gradient_network_forward,
    population_laplace_nll_implicit_adjoint_gradient_network_reverse,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, LaplaceGradientBackend, ModelPackage, RuntimePolicy,
};
use serde_json::{json, Value};

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/../../fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn events(name: &str) -> SegmentedPopulation {
    let events = load_event_document(&fixture(name)).unwrap();
    compile_event_document(&events.document).unwrap()
}

fn plan_of(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn constants(values: &[f64]) -> Value {
    values.iter().map(|v| json!({"constant": v})).collect()
}

fn literal(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

fn add(args: Vec<Value>) -> Value {
    json!({"op": "add", "args": args})
}

fn times(args: Vec<Value>) -> Value {
    json!({"op": "multiply", "args": args})
}

fn tanh(x: &Value) -> Value {
    let twice = json!({"op": "exp", "arg": times(vec![literal(2.0), x.clone()])});
    json!({"op": "subtract", "left": literal(1.0), "right":
           {"op": "divide", "numerator": literal(2.0),
            "denominator": add(vec![twice, literal(1.0)])}})
}

/// `(x - center) / scale`.
fn scaled(x: Value, center: f64, scale: f64) -> Value {
    json!({"op": "divide", "numerator": {"op": "subtract", "left": x, "right": literal(center)},
           "denominator": literal(scale)})
}

/// Two tanh units and a linear output on an input pair: the declaration's layers and the same
/// function written out.
fn layers_and_form(x: [&Value; 2]) -> (Value, Value) {
    let layers = json!([
        {"kind": "dense", "width": 2, "activation": "tanh",
         "weights": constants(&[1.0, 0.4, -0.3, 0.8]), "bias": constants(&[0.1, -0.2])},
        {"kind": "dense", "width": 1, "activation": "identity", "weights": constants(&[0.5, -0.7])}
    ]);
    let unit = |a: f64, b: f64, c: f64| {
        tanh(&add(vec![
            times(vec![literal(a), x[0].clone()]),
            times(vec![literal(b), x[1].clone()]),
            literal(c),
        ]))
    };
    let form = add(vec![
        times(vec![literal(0.5), unit(1.0, 0.4, 0.1)]),
        times(vec![literal(-0.7), unit(-0.3, 0.8, -0.2)]),
    ]);
    (layers, form)
}

/// The oral model with clearance times `1 + 0.2 f(WT, ETA_V)`: as a network, and written out.
fn covariate_pair() -> (Value, Value) {
    let base: Value = serde_json::from_slice(&fixture("one_compartment_oral.model.json")).unwrap();
    let weight = json!({"op": "covariate", "id": "WT"});
    let effect = json!({"op": "random_effect", "id": "ETA_V"});
    let inputs = [
        scaled(weight.clone(), 70.0, 15.0),
        json!({"op": "divide", "numerator": effect, "denominator": literal(0.3)}),
    ];
    let (layers, form) = layers_and_form([&inputs[0], &inputs[1]]);
    let clearance = |factor: Value| {
        times(vec![
            json!({"op": "fixed", "id": "CL"}),
            factor,
            json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}),
        ])
    };
    let mut network = base.clone();
    let model = &mut network["scientific_model"];
    model["networks"] = json!([{
        "id": "EFF",
        "inputs": [{"id": "WT", "unit": {"symbol": "kg"}, "center": 70.0, "scale": 15.0},
                   {"id": "ETA", "unit": {"symbol": "1"}, "center": 0.0, "scale": 0.3}],
        "layers": layers,
        "outputs": [{"id": "EFFECT", "unit": {"symbol": "1"}, "transform": "identity",
                     "offset": 1.0, "scale": 0.2}]
    }]);
    model["individual_parameters"][0]["expression"] = clearance(
        json!({"op": "network", "network": "EFF", "inputs": [weight, effect], "output": "EFFECT"}),
    );
    let mut written = base;
    written["scientific_model"]["individual_parameters"][0]["expression"] =
        clearance(add(vec![literal(1.0), times(vec![literal(0.2), form])]));
    (network, written)
}

/// The hybrid ODE with its flux `2 f(Central, RENAL)`: as a network, and written out.
fn state_pair() -> (Value, Value) {
    let base: Value = serde_json::from_slice(&fixture("neural_hybrid_ode.model.json")).unwrap();
    let inputs = [
        scaled(json!({"op": "state", "id": "Central"}), 20.0, 40.0),
        scaled(json!({"op": "covariate", "id": "RENAL"}), 60.0, 30.0),
    ];
    let (layers, form) = layers_and_form([&inputs[0], &inputs[1]]);
    let mut network = base;
    let model = &mut network["scientific_model"];
    let weights = model["networks"][0]["layers"].to_string();
    model["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| !weights.contains(&format!("\"{}\"", p["id"].as_str().unwrap())));
    let declared = model["networks"][0].as_object_mut().unwrap();
    declared.remove("initialization");
    declared["layers"] = layers;
    let mut written = network.clone();
    let model = written["scientific_model"].as_object_mut().unwrap();
    model.remove("networks");
    model["components"][0]["derivatives"][1]["args"][1] = times(vec![literal(2.0), form]);
    (network, written)
}

fn close(label: &str, got: &[f64], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "{label}: lengths");
    let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tolerance * scale,
            "{label} [{i}]: {g} against {w} (scale {scale})"
        );
    }
}

fn hold(pair: (Value, Value), population: &SegmentedPopulation, tolerance: f64) {
    let [network, written] = [&pair.0, &pair.1].map(|model| {
        let package: ModelPackage = serde_json::from_value(model.clone()).unwrap();
        compile_with_held(&package, None, population).unwrap()
    });
    assert!(network.networks[0].parameters.is_empty());
    assert!(!network.has_network_weights());
    assert_eq!(network.fixed_parameter_ids, written.fixed_parameter_ids);
    let policy = RuntimePolicy::default();

    let [a, b] = [&network, &written].map(|plan| {
        let evaluation = mantra_engine::evaluate_population(plan, population, &policy).unwrap();
        assert_eq!(evaluation.failed_subjects, 0);
        evaluation
    });
    close(
        "objective",
        &[a.objective.unwrap()],
        &[b.objective.unwrap()],
        tolerance,
    );
    for (s, t) in a.subjects.iter().zip(&b.subjects) {
        close("mode", &s.eta, &t.eta, 1e3 * tolerance);
        close(
            "conditional",
            &[s.conditional_nll],
            &[t.conditional_nll],
            tolerance,
        );
        close("laplace", &[s.laplace_nll], &[t.laplace_nll], tolerance);
    }
    let subject = &population.subjects[0];
    let eta = vec![0.1; network.omega.len()];
    let [p, q] = [&network, &written].map(|plan| {
        mantra_engine::simulate_subject(plan, subject, &eta, policy.generic_ode_solver)
            .unwrap()
            .iter()
            .map(|point| point.prediction)
            .collect::<Vec<f64>>()
    });
    close("predictions", &p, &q, tolerance);

    let [(gradient, hessian), (want, want_hessian)] = [&network, &written].map(|plan| {
        population_laplace_nll_implicit_function_theorem_closure(plan, population, &policy).unwrap()
    });
    assert_eq!(gradient.gradient.parameters, want.gradient.parameters);
    close(
        "gradient",
        &gradient.gradient.values,
        &want.gradient.values,
        1e3 * tolerance,
    );
    let flat = |rows: &Vec<Vec<f64>>| rows.concat();
    close(
        "hessian",
        &flat(&hessian.information.values),
        &flat(&want_hessian.information.values),
        1e4 * tolerance,
    );
    // The gradient-only routes, and the one that is a weight block's alone.
    let adjoint = population_laplace_nll_implicit_adjoint_gradient_cached_shared(
        &network, population, &policy, None, None,
    )
    .unwrap();
    let forward = population_laplace_nll_implicit_adjoint_gradient_network_forward(
        &network, population, &policy, None,
    )
    .unwrap();
    for (label, route) in [("adjoint", &adjoint), ("network_forward", &forward)] {
        close(
            label,
            &route.gradient.gradient.values,
            &want.gradient.values,
            1e3 * tolerance,
        );
    }
    let Err(refused) = population_laplace_nll_implicit_adjoint_gradient_network_reverse(
        &network, population, &policy, None,
    )
    .unwrap() else {
        panic!("there is no weight to reverse to");
    };
    assert!(
        refused.0.contains("every network slot is a constant"),
        "{}",
        refused.0
    );
}

#[test]
fn a_constant_network_of_a_covariate_and_a_random_effect_is_the_function_written_out() {
    hold(
        covariate_pair(),
        &events("neural_covariate.events.json"),
        1e-9,
    );
}

#[test]
fn a_constant_network_in_the_dynamics_is_the_function_written_out() {
    let population = events("neural_hybrid_ode.events.json");
    let few: Vec<_> = population.subjects[..3]
        .iter()
        .map(|s| s.subject.clone())
        .collect();
    hold(
        state_pair(),
        &population.filter_subjects(|s| few.contains(&s.subject)),
        1e-7,
    );
}

#[test]
fn a_constant_network_is_fitted_on_the_routes_of_a_plan_without_networks() {
    let (network, written) = covariate_pair();
    let (network, written) = (plan_of(&network), plan_of(&written));
    let population = events("neural_covariate.events.json");
    let config = FitConfig {
        max_iterations: 60,
        ..FitConfig::default()
    };
    for (optimizer, backend) in [
        (OptimizerKind::Rtr, LaplaceGradientBackend::Auto),
        (OptimizerKind::Lbfgs, LaplaceGradientBackend::Auto),
        (
            OptimizerKind::Lbfgs,
            LaplaceGradientBackend::ImplicitAdjoint,
        ),
    ] {
        let policy = RuntimePolicy {
            laplace_gradient_backend: backend,
            ..RuntimePolicy::default()
        };
        let [a, b] = [&network, &written].map(|plan| {
            fit_with_optimizer(optimizer, plan, &population, &policy, &config).unwrap()
        });
        assert!(a.converged && b.converged, "{optimizer:?}");
        assert_eq!(a.gradient_realization, None, "{optimizer:?}");
        assert_eq!(a.laplace_gradient_backend, b.laplace_gradient_backend);
        close("fitted objective", &[a.objective], &[b.objective], 1e-8);
        let values = |fit: &mantra_fit::FitResult| -> Vec<f64> {
            fit.model.parameters.iter().map(|p| p.value).collect()
        };
        close("estimates", &values(&a), &values(&b), 1e-4);
        // The constants a fit carries are the ones it was given.
        assert_eq!(a.model.networks, network.model.networks);
    }
}
