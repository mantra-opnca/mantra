//! Issue #22, SDE slice 1: the `generic_ode.process_noise` grammar, what its compilation refuses
//! by name, and the scoring refusals it records for the Kalman innovation law.

use mantra_model::process_noise::{KalmanInformationRoute, SdeGrid, StochasticInterpretation};
use mantra_model::{
    DualNumber as _, ExecutableModelPlan, ForwardValue, ModelPackage, RuntimePolicy, SemanticId,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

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

fn values(pairs: &[(&str, f64)]) -> BTreeMap<SemanticId, ForwardValue> {
    pairs
        .iter()
        .map(|(id, value)| (SemanticId((*id).into()), ForwardValue::constant(*value, 0)))
        .collect()
}

#[test]
fn the_diffusion_and_observation_matrices_are_the_declared_entries() {
    let plan = compile(&package(
        linear_drift(),
        noise(individual("SW_i")),
        additive(),
    ))
    .unwrap();
    let compiled = plan.process_noise().unwrap();
    let fixed = values(&[("K", 0.5), ("SW", 0.6), ("SE", 0.3)]);
    let random = values(&[("ETA", 0.0)]);
    // G is states by drivers: X driven by w at SW, Y by nothing (an exact zero).
    let g = compiled
        .diffusion_forward(&fixed, &random, &BTreeMap::new(), &mut Vec::new())
        .unwrap();
    let g: Vec<Vec<f64>> = g
        .iter()
        .map(|row| row.iter().map(|v| v.value).collect())
        .collect();
    assert_eq!(g, vec![vec![0.6], vec![0.0]]);
    // The one endpoint observes X: h = (1, 0).
    let h = compiled
        .observation_forward(&fixed, &random, &mut Vec::new())
        .unwrap();
    assert_eq!(h.len(), 1);
    assert_eq!(
        h[0].iter().map(|v| v.value).collect::<Vec<_>>(),
        vec![1.0, 0.0]
    );
    assert!(compiled.scoring.form().is_some());
    assert!(compiled.scoring.refusals().is_empty());
    let summary = compiled.summary(&[SemanticId("X".into()), SemanticId("Y".into())]);
    assert_eq!(summary["drivers"], json!(["w"]));
    assert_eq!(summary["entries"], json!([{"state": "X", "driver": "w"}]));
    assert_eq!(summary["constant_in_state"], json!(true));
    assert_eq!(summary["reads_time"], json!(false));
    assert_eq!(summary["scoring"], json!({"law": "kalman_innovation"}));
    // The measurement residual is the declared additive one at the values given.
    let residual = compiled
        .measurement_residual(0, |id| (id.0 == "SE").then_some(0.3))
        .unwrap();
    assert_eq!(format!("{residual:?}"), "Additive { sigma_add: 0.3 }");
    // An endpoint the plan does not have, and a residual parameter with no value, are named.
    let error = compiled
        .measurement_residual(1, |_| Some(0.3))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("endpoint 1 has no measurement residual"),
        "{error}"
    );
    let error = compiled
        .measurement_residual(0, |_| None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("unknown residual parameter SE"), "{error}");
}

#[test]
fn a_refused_plan_keeps_each_declared_measurement_residual_and_names_its_codes() {
    // Each normal-family kind is kept as declared, with its parameters at the values given,
    // although only `additive_normal` is scored by the exact law.
    let cases = [
        (
            json!({"kind": "proportional_normal", "sigma_prop": "SE"}),
            "Proportional { sigma_prop: 0.3 }",
        ),
        (
            json!({"kind": "combined_normal", "sigma_add": "SE", "sigma_prop": "SP"}),
            "Combined { sigma_add: 0.3, sigma_prop: 0.2 }",
        ),
        (
            json!({"kind": "power_normal", "sigma_prop": "SP", "power": "PW"}),
            "Power { sigma_prop: 0.2, power: 0.7 }",
        ),
        (
            json!({"kind": "combined_sd_normal", "sigma_add": "SE", "sigma_prop": "SP"}),
            "CombinedSd { sigma_add: 0.3, sigma_prop: 0.2 }",
        ),
        (
            json!({"kind": "log_normal", "sigma_log": "SE"}),
            "LogNormal { sigma_log: 0.3 }",
        ),
    ];
    for (likelihood, expected) in cases {
        let mut source = package(linear_drift(), noise(individual("SW_i")), likelihood);
        source["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .extend([
                parameter("SP", 0.2, "residual"),
                parameter("PW", 0.7, "residual"),
            ]);
        let plan = compile(&source).unwrap();
        let compiled = plan.process_noise().unwrap();
        assert!(compiled.scoring.form().is_none());
        assert_eq!(compiled.scoring.refusals()[0].code, "endpoint_likelihood");
        let residual = compiled
            .measurement_residual(0, |id| match id.0.as_str() {
                "SE" => Some(0.3),
                "SP" => Some(0.2),
                "PW" => Some(0.7),
                _ => None,
            })
            .unwrap();
        assert_eq!(format!("{residual:?}"), expected);
        // The refused plan has no observation coefficients, and says why.
        let error = compiled
            .observation_forward(&values(&[]), &values(&[]), &mut Vec::new())
            .unwrap_err()
            .to_string();
        assert!(error.contains("endpoint_likelihood"), "{error}");
        let summary = compiled.summary(&[SemanticId("X".into()), SemanticId("Y".into())]);
        assert_eq!(
            summary["scoring"]["refused"][0]["code"],
            json!("endpoint_likelihood")
        );
    }
}

#[test]
fn an_output_not_linear_in_the_state_is_refused_for_scoring_by_its_code() {
    let mut source = package(linear_drift(), noise(individual("SW_i")), additive());
    let model = &mut source["scientific_model"];
    model["interface"] =
        json!({"outputs": [{"id": "SQ", "expression": times(state("X"), state("X"))}]});
    model["endpoints"][0]["prediction"] = json!({"output": {"id": "SQ"}});
    scoring_refused(&source, "endpoint_readout");
    // A linear output is read through its coefficients: 2 X.
    let mut source = package(linear_drift(), noise(individual("SW_i")), additive());
    let model = &mut source["scientific_model"];
    model["interface"] = json!({"outputs": [{"id": "TWICE", "expression": times(json!({"op": "constant", "value": 2.0}), state("X"))}]});
    model["endpoints"][0]["prediction"] = json!({"output": {"id": "TWICE"}});
    let plan = compile(&source).unwrap();
    let h = plan
        .process_noise()
        .unwrap()
        .observation_forward(&values(&[]), &values(&[]), &mut Vec::new())
        .unwrap();
    assert_eq!(
        h[0].iter().map(|v| v.value).collect::<Vec<_>>(),
        vec![2.0, 0.0]
    );
}

#[test]
fn a_noise_with_no_entry_is_refused_by_name() {
    refused(
        &package(
            linear_drift(),
            json!({"drivers": ["w"], "diffusion": {}}),
            additive(),
        ),
        "declares no diffusion entry",
    );
}
