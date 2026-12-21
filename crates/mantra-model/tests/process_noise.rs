//! Issue #22, SDE slice 1: the `generic_ode.process_noise` grammar, what its compilation refuses
//! by name, and the scoring refusals it records for the Kalman innovation law.

use mantra_model::process_noise::{KalmanInformationRoute, SdeGrid, StochasticInterpretation};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use serde_json::{json, Value};

fn parameter(id: &str, value: f64, role: &str) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "positive", "role": role})
}

fn derived(id: &str, expression: Value) -> Value {
    json!({"id": id, "unit": {"symbol": "1"}, "expression": expression})
}

fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

fn times(a: Value, b: Value) -> Value {
    json!({"op": "multiply", "args": [a, b]})
}

/// `dX = -k X dt + G dW`, `y = X + e`, with `drift`, `noise` and `likelihood` replaceable.
fn package(drift: Value, noise: Value, likelihood: Value) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "process-noise",
            "parameters": [
                parameter("K", 0.5, "structural"),
                parameter("SW", 0.6, "structural"),
                parameter("SE", 0.3, "residual"),
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.1]]}],
            "individual_parameters": [
                derived("K_i", times(
                    json!({"op": "fixed", "id": "K"}),
                    json!({"op": "exp", "arg": {"op": "random_effect", "id": "ETA"}}))),
                derived("SW_i", json!({"op": "fixed", "id": "SW"})),
            ],
            "components": [{
                "kind": "generic_ode",
                "id": "SDE",
                "compartments": ["X", "Y"],
                "derivatives": [drift, {"op": "negate", "arg": state("Y")}],
                "dosing": {"mode": "routes", "iv": {"compartment": "X"}},
                "initial_state": {"X": {"source": "literal", "value": 1.5}},
                "process_noise": noise,
            }],
            "endpoints": [{
                "id": "DV",
                "component": "SDE",
                "prediction": {"compartment": {"id": "X"}},
                "likelihood": likelihood,
            }],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    })
}

fn linear_drift() -> Value {
    json!({"op": "negate", "arg": times(individual("K_i"), state("X"))})
}

fn noise(diffusion: Value) -> Value {
    json!({"drivers": ["w"], "diffusion": {"X": {"w": diffusion}}})
}

fn additive() -> Value {
    json!({"kind": "additive_normal", "sigma_add": "SE"})
}

fn load(package: &Value) -> ModelPackage {
    mantra_model::load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap()
        .package
}

/// Loading validates by compiling, so a refusal can come from either step.
fn compile(package: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    mantra_model::load_model_package(&serde_json::to_vec(package).unwrap())?
        .package
        .compile()
}

fn refused(package: &Value, expected: &str) {
    let error = compile(package).unwrap_err().to_string();
    assert!(
        error.contains(expected),
        "expected `{expected}` in: {error}"
    );
}

/// The scoring refusal of a plan that compiles, naming `code`.
fn scoring_refused(package: &Value, code: &str) {
    let plan = compile(package).unwrap();
    let error = plan
        .process_noise()
        .unwrap()
        .require_exact("the test")
        .unwrap_err()
        .to_string();
    assert!(error.contains(code), "expected `{code}` in: {error}");
    assert!(error.contains("Euler-Maruyama"), "{error}");
}

#[test]
fn the_grammar_round_trips_and_an_exact_plan_compiles() {
    let source = package(linear_drift(), noise(individual("SW_i")), additive());
    let loaded = load(&source);
    let written = serde_json::to_value(&loaded).unwrap();
    assert_eq!(
        written["scientific_model"]["components"][0]["process_noise"],
        source["scientific_model"]["components"][0]["process_noise"]
    );
    assert_eq!(load(&written), loaded);
    let plan = loaded.compile().unwrap();
    let compiled = plan.process_noise().unwrap();
    assert_eq!(compiled.drivers[0].0, "w");
    assert_eq!(compiled.interpretation, StochasticInterpretation::Ito);
    assert!(compiled.constant_in_state());
    assert!(compiled.require_exact("the test").is_ok());
    // Every endpoint is the subject-level sentinel: records are never scored one by one.
    assert_eq!(plan.endpoint_likelihood_kind(0), "additive_normal");
    let family = plan.endpoint_residual(0);
    assert!(
        format!("{family:?}").contains("KalmanInnovation"),
        "{family:?}"
    );
    // A plan without process noise has none.
    let mut plain = source.clone();
    plain["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("process_noise");
    assert!(compile(&plain).unwrap().process_noise().is_none());
}

#[test]
fn malformed_declarations_are_refused_by_name() {
    let base = |noise: Value| package(linear_drift(), noise, additive());
    refused(
        &base(
            json!({"drivers": ["w"], "diffusion": {"Z": {"w": {"op": "constant", "value": 1.0}}}}),
        ),
        "which is not one of its compartments",
    );
    refused(
        &base(
            json!({"drivers": ["w"], "diffusion": {"X": {"v": {"op": "constant", "value": 1.0}}}}),
        ),
        "which its `drivers` do not declare",
    );
    refused(
        &base(
            json!({"drivers": ["w", "v"], "diffusion": {"X": {"w": {"op": "constant", "value": 1.0}}}}),
        ),
        "which drives no state",
    );
    refused(
        &base(
            json!({"drivers": ["w", "w"], "diffusion": {"X": {"w": {"op": "constant", "value": 1.0}}}}),
        ),
        "twice",
    );
    refused(
        &base(json!({"drivers": [], "diffusion": {}})),
        "with no driver",
    );
    refused(
        &base(
            json!({"drivers": ["w"], "diffusion": {"X": {"w": {"op": "omega", "block": "IIV", "row": "ETA", "col": "ETA", "form": "variance"}}}}),
        ),
        "reads an `omega` leaf",
    );
    refused(
        &base(
            json!({"drivers": ["w"], "diffusion": {"X": {"w": {"op": "constant", "value": 1.0}}}, "interpretation": "levy"}),
        ),
        "levy",
    );
}

#[test]
fn stratonovich_is_accepted_only_at_a_diffusion_free_of_the_state() {
    let mut constant = noise(individual("SW_i"));
    constant["interpretation"] = json!("stratonovich");
    let plan = compile(&package(linear_drift(), constant, additive())).unwrap();
    assert_eq!(
        plan.process_noise().unwrap().interpretation,
        StochasticInterpretation::Stratonovich
    );
    let mut dependent = noise(times(individual("SW_i"), state("X")));
    dependent["interpretation"] = json!("stratonovich");
    refused(
        &package(linear_drift(), dependent, additive()),
        "declared `stratonovich` with a diffusion that reads the state",
    );
}

#[test]
fn each_scoring_refusal_is_recorded_by_its_code() {
    // A drift not affine in the state.
    scoring_refused(
        &package(
            json!({"op": "negate", "arg": times(state("X"), state("X"))}),
            noise(individual("SW_i")),
            additive(),
        ),
        "drift_not_affine",
    );
    // A diffusion that reads the state (Ito).
    scoring_refused(
        &package(
            linear_drift(),
            noise(times(individual("SW_i"), state("X"))),
            additive(),
        ),
        "state_dependent_diffusion",
    );
    // A diffusion that reads the time.
    scoring_refused(
        &package(
            linear_drift(),
            noise(times(
                individual("SW_i"),
                json!({"op": "time", "unit": {"symbol": "h"}}),
            )),
            additive(),
        ),
        "time_dependent_diffusion",
    );
    // A residual the filter has no Gaussian form for.
    scoring_refused(
        &package(
            linear_drift(),
            noise(individual("SW_i")),
            json!({"kind": "proportional_normal", "sigma_prop": "SE"}),
        ),
        "endpoint_likelihood",
    );
}

#[test]
fn the_runtime_policy_carries_the_grid_and_the_information_route() {
    let policy = RuntimePolicy::default();
    assert!(policy.sde_grid.is_none());
    assert_eq!(
        policy.sde_information_route,
        KalmanInformationRoute::SensitivityFilter
    );
    // A default policy serializes as before: neither field is written.
    let text = serde_json::to_string(&policy).unwrap();
    assert!(!text.contains("sde_"), "{text}");
    let declared = RuntimePolicy {
        sde_grid: Some(SdeGrid::new(0.25, 3).unwrap()),
        sde_information_route: "joint-covariance".parse().unwrap(),
        ..RuntimePolicy::default()
    };
    let back: RuntimePolicy =
        serde_json::from_str(&serde_json::to_string(&declared).unwrap()).unwrap();
    assert_eq!(back, declared);
    assert_eq!(back.sde_grid.unwrap().solver_step(), 0.25 / 8.0);
    assert!("kalman".parse::<KalmanInformationRoute>().is_err());
}
