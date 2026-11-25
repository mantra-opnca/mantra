//! The `network_reverse` realization of the implicit-adjoint `LaplaceContinuous` gradient (issue
//! #103) against the two realizations that carry every weight in the per-subject jet: the full
//! implicit closure and the forward-jet adjoint. All three are exact, so they agree to rounding;
//! a dropped log-determinant term, a dropped mode correction or a dropped Leibniz cross term in
//! the weight block shows as a disagreement in the weights' entries.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient_cached_shared,
    population_laplace_nll_implicit_adjoint_gradient_network_reverse,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/../../fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn plan_of(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let events = load_event_document(&fixture("neural_covariate.events.json")).unwrap();
    compile_event_document(&events.document).unwrap()
}

fn example() -> Value {
    serde_json::from_slice(&fixture("neural_covariate.model.json")).unwrap()
}

/// The example with its second input bound to `ETA_V` instead of age: the network then varies
/// with a random effect, so `dy/dw` has eta-derivatives of its own.
fn with_effect_input() -> Value {
    let mut model = example();
    let network = &mut model["scientific_model"]["networks"][0];
    network["inputs"][1] =
        json!({"id": "ETA", "unit": {"symbol": "1"}, "center": 0.0, "scale": 0.3});
    let expression = &mut model["scientific_model"]["individual_parameters"][0]["expression"];
    let call = expression["args"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|arg| arg["op"] == "network")
        .unwrap();
    call["inputs"][1] = json!({"op": "random_effect", "id": "ETA_V"});
    model
}

fn assert_close(label: &str, names: &[String], got: &[f64], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "{label}: lengths");
    let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    for ((name, g), w) in names.iter().zip(got).zip(want) {
        assert!(
            (g - w).abs() <= tolerance * scale,
            "{label} {name}: network_reverse {g} vs {w} (scale {scale})"
        );
    }
}

fn check(model: &Value) {
    let plan = plan_of(model);
    let population = population();
    let policy = RuntimePolicy::default();
    let network = population_laplace_nll_implicit_adjoint_gradient_network_reverse(
        &plan,
        &population,
        &policy,
        None,
    )
    .unwrap()
    .expect("the example is reducible");
    let adjoint = population_laplace_nll_implicit_adjoint_gradient_cached_shared(
        &plan,
        &population,
        &policy,
        None,
        None,
    )
    .unwrap();
    let (closure, _) =
        population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy)
            .unwrap();
    let names = &network.gradient.gradient.parameters;
    assert_eq!(names, &adjoint.gradient.gradient.parameters);
    assert_eq!(names, &closure.gradient.parameters);
    assert!(network.failed_subjects.is_empty());
    assert_close(
        "vs the forward-jet adjoint",
        names,
        &network.gradient.gradient.values,
        &adjoint.gradient.gradient.values,
        1e-9,
    );
    assert_close(
        "vs the full closure",
        names,
        &network.gradient.gradient.values,
        &closure.gradient.values,
        1e-8,
    );
    // The split agrees too, so neither part is right only in sum.
    assert_close(
        "stop part",
        names,
        &network.stop_values,
        &adjoint.stop_values,
        1e-9,
    );
    // The weights' mode correction is not negligible here: a block that dropped it would fail.
    let weights: Vec<usize> = names
        .iter()
        .enumerate()
        .filter(|(_, n)| n.starts_with("EFF_"))
        .map(|(i, _)| i)
        .collect();
    assert!(!weights.is_empty());
    let correction = weights
        .iter()
        .map(|&i| network.ebe_sensitivity_correction[i].abs())
        .fold(0.0, f64::max);
    let total = weights
        .iter()
        .map(|&i| network.gradient.gradient.values[i].abs())
        .fold(0.0, f64::max);
    assert!(
        correction > 1e-4 * total,
        "correction {correction} vs gradient {total}"
    );
}

#[test]
fn network_reverse_is_the_implicit_adjoint_gradient_for_a_covariate_network() {
    check(&example());
}

#[test]
fn network_reverse_is_the_implicit_adjoint_gradient_when_a_random_effect_is_an_input() {
    check(&with_effect_input());
}

#[test]
fn a_network_reading_the_state_has_no_reduction_and_says_why() {
    let model: Value = serde_json::from_slice(&fixture("neural_hybrid_ode.model.json")).unwrap();
    let plan = plan_of(&model);
    let why = plan.network_reduction().unwrap().unwrap_err();
    assert!(why.0.contains("inside the dynamics"), "{}", why.0);
}

#[test]
fn a_held_weight_leaves_the_gradient_and_the_rest_is_unchanged() {
    let plan = plan_of(&example());
    let held = mantra_model::held::HeldParameters {
        structural: ["EFF_L1_W0_0".to_string(), "EFF_L2_B0".to_string()]
            .into_iter()
            .map(mantra_types::SemanticId)
            .collect(),
        ..Default::default()
    };
    let plan = plan.with_held_parameters(&held).unwrap();
    let population = population();
    let policy = RuntimePolicy::default();
    let network = population_laplace_nll_implicit_adjoint_gradient_network_reverse(
        &plan,
        &population,
        &policy,
        None,
    )
    .unwrap()
    .unwrap();
    let adjoint = population_laplace_nll_implicit_adjoint_gradient_cached_shared(
        &plan,
        &population,
        &policy,
        None,
        None,
    )
    .unwrap();
    let names = &network.gradient.gradient.parameters;
    assert!(!names
        .iter()
        .any(|n| n.contains("EFF_L1_W0_0") || n.contains("EFF_L2_B0")));
    assert_close(
        "held",
        names,
        &network.gradient.gradient.values,
        &adjoint.gradient.gradient.values,
        1e-9,
    );
}

#[test]
fn the_network_reverse_gradient_is_bitwise_thread_invariant() {
    let plan = plan_of(&with_effect_input());
    let population = population();
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        population_laplace_nll_implicit_adjoint_gradient_network_reverse(
            &plan,
            &population,
            &policy,
            None,
        )
        .unwrap()
        .unwrap()
        .gradient
        .gradient
        .values
        .iter()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>()
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

/// Issue #103: a network read once per subject whose output feeds a nonlinear `generic_ode`
/// (saturable elimination, so the integrator runs, never the matrix exponential) is the same
/// bottleneck: `network_reverse` differentiates through the ODE's own sensitivities on the reduced
/// plan, and agrees with the forward-jet adjoint and the full closure within the solver's
/// tolerance (the three integrate different augmented systems, so not to rounding: about `3e-8`
/// of the gradient's largest entry, measured).
#[test]
fn network_reverse_is_the_implicit_adjoint_gradient_through_a_nonlinear_ode() {
    let mut model = example();
    let state = |id: &str| json!({"op": "state", "id": id});
    let individual = |id: &str| json!({"op": "individual", "id": id});
    let elimination = json!({"op": "divide",
        "numerator": {"op": "multiply", "args": [
            {"op": "divide", "numerator": individual("CL_i"), "denominator": individual("V_i")},
            state("Central")]},
        "denominator": {"op": "add", "args": [{"op": "constant", "value": 1.0},
            {"op": "divide", "numerator": state("Central"),
             "denominator": {"op": "multiply", "args": [individual("V_i"), {"op": "constant", "value": 2.0}]}}]}});
    let absorption = json!({"op": "multiply", "args": [individual("Ka_i"), state("Depot")]});
    model["scientific_model"]["components"] = json!([{
        "id": "PK", "kind": "generic_ode", "compartments": ["Depot", "Central"],
        "derivatives": [
            {"op": "negate", "arg": absorption},
            {"op": "subtract", "left": absorption, "right": elimination}
        ],
        "dosing": {"mode": "routes", "extravascular": {"compartment": "Depot", "kind": "direct"}}
    }]);
    model["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    let plan = plan_of(&model);
    let population = population();
    let policy = RuntimePolicy::default();
    let network = population_laplace_nll_implicit_adjoint_gradient_network_reverse(
        &plan,
        &population,
        &policy,
        None,
    )
    .unwrap()
    .expect("a call reading only covariates is reducible through an ODE");
    let adjoint = population_laplace_nll_implicit_adjoint_gradient_cached_shared(
        &plan,
        &population,
        &policy,
        None,
        None,
    )
    .unwrap();
    let (closure, _) =
        population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy)
            .unwrap();
    let names = &network.gradient.gradient.parameters;
    assert!(network.failed_subjects.is_empty());
    for (label, other) in [
        (
            "vs the forward-jet adjoint",
            &adjoint.gradient.gradient.values,
        ),
        ("vs the full closure", &closure.gradient.values),
    ] {
        assert_close(label, names, &network.gradient.gradient.values, other, 1e-6);
    }
}

/// The nonlinear ODE example observed through two endpoints, each with its own residual
/// parameters (issue #56: a network in a multi-endpoint model): `DV` the central concentration and
/// `RESP = E0 * EFF(WT, AGE) * C / (C + EC50)`, so the network is read in clearance and in an
/// output port, and its weights move both endpoints.
fn two_endpoint_model() -> Value {
    let mut model = example();
    let state = |id: &str| json!({"op": "state", "id": id});
    let individual = |id: &str| json!({"op": "individual", "id": id});
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let absorption = json!({"op": "multiply", "args": [individual("Ka_i"), state("Depot")]});
    let elimination = json!({"op": "multiply", "args": [
        {"op": "divide", "numerator": individual("CL_i"), "denominator": individual("V_i")},
        state("Central")]});
    let sm = &mut model["scientific_model"];
    let call = sm["individual_parameters"][0]["expression"]["args"][1].clone();
    assert_eq!(call["op"], "network");
    sm["components"] = json!([{
        "id": "PK", "kind": "generic_ode", "compartments": ["Depot", "Central"],
        "derivatives": [
            {"op": "negate", "arg": absorption},
            {"op": "subtract", "left": absorption, "right": elimination}
        ],
        "dosing": {"mode": "routes", "extravascular": {"compartment": "Depot", "kind": "direct"}}
    }]);
    let concentration =
        json!({"op": "divide", "numerator": state("Central"), "denominator": individual("V_i")});
    sm["interface"] = json!({"inputs": [], "outputs": [
        {"id": "CONC", "expression": concentration},
        {"id": "RESP", "expression": {"op": "multiply", "args": [fixed("E0"), call,
            {"op": "divide", "numerator": concentration,
             "denominator": {"op": "add", "args": [concentration, fixed("EC50")]}}]}}
    ]});
    sm["endpoints"][0]["prediction"] = json!({"output": {"id": "CONC"}});
    let mut second = sm["endpoints"][0].clone();
    second["id"] = json!("RESP");
    second["prediction"] = json!({"output": {"id": "RESP"}});
    second["likelihood"] = json!({"kind": "additive_normal", "sigma_add": "SIGMA_R"});
    sm["endpoints"].as_array_mut().unwrap().push(second);
    let parameters = sm["parameters"].as_array_mut().unwrap();
    for (id, value, domain, role) in [
        ("E0", 10.0, "positive", "structural"),
        ("EC50", 2.0, "positive", "structural"),
        ("SIGMA_R", 0.3, "nonnegative", "residual"),
    ] {
        parameters.push(json!({"id": id, "value": value, "unit": {"symbol": "1"},
                               "domain": domain, "role": role}));
    }
    model
}

/// The example's events with every observation named `DV` and a `RESP` record beside it.
fn two_endpoint_population() -> SegmentedPopulation {
    let mut document: Value =
        serde_json::from_slice(&fixture("neural_covariate.events.json")).unwrap();
    let mut records = Vec::new();
    for record in document["records"].as_array().unwrap() {
        let mut record = record.clone();
        if record["kind"] == "observation" {
            record["endpoint"] = json!("DV");
            let value = record["value"].as_f64().unwrap();
            let row = record["source_row"].as_u64().unwrap();
            let mut response = record.clone();
            response["endpoint"] = json!("RESP");
            response["source_row"] = json!(10_000 + row);
            response["value"] = json!(
                10.0 * value / (value + 2.0) * (1.0 + 0.05 * mantra_types::math::sin(row as f64))
            );
            records.push(record);
            records.push(response);
        } else {
            records.push(record);
        }
    }
    document["records"] = Value::Array(records);
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

#[test]
fn network_reverse_is_the_implicit_adjoint_gradient_with_two_endpoints() {
    let model = two_endpoint_model();
    let plan = plan_of(&model);
    assert_eq!(plan.endpoints.len(), 2);
    let population = two_endpoint_population();
    let policy = RuntimePolicy::default();
    let network = population_laplace_nll_implicit_adjoint_gradient_network_reverse(
        &plan,
        &population,
        &policy,
        None,
    )
    .unwrap()
    .expect("calls reading only covariates are reducible with two endpoints");
    let adjoint = population_laplace_nll_implicit_adjoint_gradient_cached_shared(
        &plan,
        &population,
        &policy,
        None,
        None,
    )
    .unwrap();
    let (closure, _) =
        population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy)
            .unwrap();
    let names = &network.gradient.gradient.parameters;
    assert!(network.failed_subjects.is_empty());
    for (label, other) in [
        (
            "vs the forward-jet adjoint",
            &adjoint.gradient.gradient.values,
        ),
        ("vs the full closure", &closure.gradient.values),
    ] {
        assert_close(label, names, &network.gradient.gradient.values, other, 1e-6);
    }
    // Both endpoints' residual coordinates and the second endpoint's own parameters are read.
    for id in ["log_SIGMA_ADD", "log_SIGMA_R", "log_E0", "log_EC50"] {
        let i = names
            .iter()
            .position(|n| n == id)
            .unwrap_or_else(|| panic!("{id} not in {names:?}"));
        assert!(network.gradient.gradient.values[i].abs() > 0.0, "{id}");
    }
}
