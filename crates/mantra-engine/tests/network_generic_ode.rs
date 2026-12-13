//! A network inside a `generic_ode` right-hand side (issue #56, stage 3): the hybrid model
//! `dCentral/dt = ... + FLUX(Central, Peripheral)` against an independent fixed-step RK4 of the
//! reference network's plain-loop forward map, and its weight sensitivities against central
//! differences of the production solve.

use std::collections::BTreeMap;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{simulate_subject, simulate_subject_with_sensitivities};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_reference::generic_ode_transit::integrate_transit_forced_ode;
use mantra_reference::networks::network_gradient;
use mantra_types::{math, SemanticId, SubjectId};
use serde_json::{json, Value};

fn fixture() -> Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/generic_ode_multi_route.model.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn parameter(id: &str, value: f64) -> Value {
    json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "real",
           "role": "structural"})
}

/// The routed two-compartment model with `FLUX(Central, Peripheral)` (mg/h) added to the central
/// balance: a `hidden` layer of 3 then an identity output, every weight a parameter.
fn hybrid(hidden: &str) -> Value {
    let mut document = fixture();
    let model = &mut document["scientific_model"];
    let add = |model: &mut Value, id: String, value: f64| {
        model["parameters"]
            .as_array_mut()
            .unwrap()
            .push(parameter(&id, value));
        json!({"parameter": id})
    };
    let w1: Vec<Value> = (0..6)
        .map(|i| {
            add(
                model,
                format!("W1_{i}"),
                0.4 * math::sin(1.1 * i as f64 + 0.3),
            )
        })
        .collect();
    let b1: Vec<Value> = (0..3)
        .map(|i| add(model, format!("B1_{i}"), 0.1 * i as f64 - 0.1))
        .collect();
    let w2: Vec<Value> = (0..3)
        .map(|i| add(model, format!("W2_{i}"), [-0.5, 0.3, 0.2][i]))
        .collect();
    model["networks"] = json!([{
        "id": "FLUX",
        "inputs": [
            {"id": "A1", "unit": {"symbol": "mg"}, "center": 20.0, "scale": 40.0},
            {"id": "A2", "unit": {"symbol": "mg"}, "center": 10.0, "scale": 30.0}
        ],
        "layers": [
            {"kind": "dense", "width": 3, "activation": hidden, "weights": w1, "bias": b1},
            {"kind": "dense", "width": 1, "activation": "identity", "weights": w2}
        ],
        "outputs": [{"id": "RATE", "unit": {"symbol": "mg/h"}, "transform": "identity",
                     "offset": 0.0, "scale": 2.0}]
    }]);
    let call = json!({"op": "network", "network": "FLUX",
                      "inputs": [{"op": "state", "id": "Central"}, {"op": "state", "id": "Peripheral"}],
                      "output": "RATE"});
    let central = model["components"][0]["derivatives"][1].clone();
    model["components"][0]["derivatives"][1] = json!({"op": "add", "args": [central, call]});
    document
}

fn plan_of(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: matches!(event, EventKind::Dose { .. }).then_some(0),
        source_row: row,
        event,
    }
}

const TIMES: [f64; 6] = [0.5, 1.5, 3.0, 6.0, 9.0, 14.0];

/// One intravenous bolus of 100 mg at 0, then observations.
fn design() -> SubjectEvents {
    let mut records = vec![record(
        0,
        0.0,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )];
    for (i, time) in TIMES.iter().enumerate() {
        records.push(record(i + 1, *time, EventKind::Observation { value: 20.0 }));
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

fn solver() -> GenericOdeSolverPolicy {
    let mut policy = GenericOdeSolverPolicy::default();
    policy.tolerances.rtol = 1e-10;
    policy.tolerances.atol = 1e-12;
    policy
}

#[test]
fn a_network_in_the_right_hand_side_solves_the_system_an_independent_rk4_does() {
    for hidden in ["tanh", "softplus", "expit"] {
        let document = hybrid(hidden);
        let loaded = load_model_package(&serde_json::to_vec(&document).unwrap()).unwrap();
        let model = &loaded.package.scientific_model;
        let plan = model.compile().unwrap();
        let eta = [0.15, -0.2];
        let production: Vec<f64> = simulate_subject(&plan, &design(), &eta, solver())
            .unwrap()
            .iter()
            .map(|p| p.prediction)
            .collect();
        let values: BTreeMap<SemanticId, f64> = model
            .parameters
            .iter()
            .map(|p| (p.id.clone(), p.value))
            .collect();
        let get = |id: &str| values[&SemanticId(id.into())];
        let (cl, v1, q, v2, ka) = (
            get("CL") * math::exp(eta[0]),
            get("V1"),
            get("Q"),
            get("V2"),
            get("Ka") * math::exp(eta[1]),
        );
        let network = &model.networks[0];
        let rhs = |_t: f64, y: &[f64]| {
            let flux = network_gradient(network, &values, &[y[1], y[2]], 0).value;
            vec![
                -ka * y[0],
                ka * y[0] + q / v2 * y[2] - (cl / v1 + q / v1) * y[1] + flux,
                q / v1 * y[1] - q / v2 * y[2],
            ]
        };
        let mut state = vec![0.0, 100.0, 0.0];
        let mut t = 0.0;
        for (time, got) in TIMES.iter().zip(&production) {
            state = integrate_transit_forced_ode(rhs, t, &state, *time, 4000);
            t = *time;
            assert!(
                (got - state[1]).abs() <= 1e-7 * state[1].abs().max(1.0),
                "{hidden} at {time}: production {got} vs RK4 {}",
                state[1]
            );
        }
    }
}

#[test]
fn weight_sensitivities_through_the_solve_match_central_differences() {
    let document = hybrid("tanh");
    let plan = plan_of(&document);
    let eta = [0.15, -0.2];
    let sensitivities =
        simulate_subject_with_sensitivities(&plan, &design(), &eta, solver()).unwrap();
    for name in ["W1_0", "B1_2", "W2_1"] {
        let index = plan
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == name)
            .unwrap();
        // Wide enough that the solves' own error (rtol 1e-10) over `h` stays below the bound,
        // narrow enough that the central difference's O(h^2) term does too.
        let h = 1e-3;
        let shifted = |delta: f64| -> Vec<f64> {
            let mut document = document.clone();
            for p in document["scientific_model"]["parameters"]
                .as_array_mut()
                .unwrap()
            {
                if p["id"] == name {
                    p["value"] = json!(p["value"].as_f64().unwrap() + delta);
                }
            }
            simulate_subject(&plan_of(&document), &design(), &eta, solver())
                .unwrap()
                .iter()
                .map(|p| p.prediction)
                .collect()
        };
        let (up, down) = (shifted(h), shifted(-h));
        for (k, row) in sensitivities.iter().enumerate() {
            let fd = (up[k] - down[k]) / (2.0 * h);
            let exact = row.fixed_log_derivatives[index];
            assert!(
                (fd - exact).abs() <= 1e-5 * fd.abs().max(1e-3),
                "{name} record {k}: finite difference {fd} vs {exact}"
            );
        }
    }
}

fn affine_verdict(plan: &ExecutableModelPlan) -> &mantra_model::AffineStateAnalysis {
    let mantra_model::CompiledComponent::GenericOde(ode) = &plan.kernel else {
        panic!("a generic_ode component");
    };
    &ode.affine_state
}

#[test]
fn a_nonlinear_network_on_the_state_is_integrated_and_a_linear_one_is_proved_affine() {
    // A tanh network reading the state is named as the nonlinear operation it is.
    let plan = plan_of(&hybrid("tanh"));
    let mantra_model::AffineStateAnalysis::NotAffine(reasons) = affine_verdict(&plan) else {
        panic!("a tanh network on the state was proved affine");
    };
    assert!(
        reasons.iter().any(|r| matches!(&r.reason,
            mantra_model::NotAffineReason::NonlinearOperation { op } if op == "tanh")),
        "{reasons:?}"
    );
    // An identity network is a linear combination of the states: affine, and the exponential
    // backend solves what the integrator does.
    let linear = hybrid("identity");
    let plan = plan_of(&linear);
    assert!(
        affine_verdict(&plan).form().is_some(),
        "an identity network is affine"
    );
    let eta = [0.15, -0.2];
    let exponential = simulate_subject(&plan, &design(), &eta, solver()).unwrap();
    let mut integrator = solver();
    integrator.backend = mantra_model::GenericOdeBackendChoice::Integrator;
    let integrated = simulate_subject(&plan, &design(), &eta, integrator).unwrap();
    for (a, b) in exponential.iter().zip(&integrated) {
        assert!(
            (a.prediction - b.prediction).abs() <= 1e-7 * b.prediction.abs().max(1.0),
            "exponential {} vs integrator {}",
            a.prediction,
            b.prediction
        );
    }
}

/// The hybrid model observed through two endpoints with their own residual parameters (issue
/// #56): `DV` the central amount and `PERIPH` the peripheral amount, both moved by the network in
/// the central balance.
fn two_endpoints(hidden: &str) -> Value {
    let mut document = hybrid(hidden);
    let model = &mut document["scientific_model"];
    model["endpoints"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "PERIPH", "component": "PK",
                     "prediction": {"compartment": {"id": "Peripheral"}},
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_P"}}));
    model["parameters"].as_array_mut().unwrap().push(
        json!({"id": "SIGMA_P", "value": 0.2, "unit": {"symbol": "mg"},
               "domain": "nonnegative", "role": "residual"}),
    );
    document
}

/// [`design`] with every observation on `DV` and a `PERIPH` record at each time.
fn two_endpoint_design() -> SubjectEvents {
    let mut records = vec![record(
        0,
        0.0,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )];
    for (i, time) in TIMES.iter().enumerate() {
        for (k, endpoint) in ["DV", "PERIPH"].iter().enumerate() {
            let mut observation =
                record(2 * i + k + 1, *time, EventKind::Observation { value: 1.0 });
            observation.endpoint = Some(SemanticId((*endpoint).into()));
            records.push(observation);
        }
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

#[test]
fn a_network_feeding_two_endpoints_predicts_both_as_an_independent_rk4_does() {
    for hidden in ["tanh", "softplus"] {
        let document = two_endpoints(hidden);
        let loaded = load_model_package(&serde_json::to_vec(&document).unwrap()).unwrap();
        let model = &loaded.package.scientific_model;
        let plan = model.compile().unwrap();
        assert_eq!(plan.endpoints.len(), 2);
        let eta = [0.15, -0.2];
        let predictions = simulate_subject(&plan, &two_endpoint_design(), &eta, solver()).unwrap();
        let values: BTreeMap<SemanticId, f64> = model
            .parameters
            .iter()
            .map(|p| (p.id.clone(), p.value))
            .collect();
        let get = |id: &str| values[&SemanticId(id.into())];
        let (cl, v1, q, v2, ka) = (
            get("CL") * math::exp(eta[0]),
            get("V1"),
            get("Q"),
            get("V2"),
            get("Ka") * math::exp(eta[1]),
        );
        let network = &model.networks[0];
        let flux = |y: &[f64]| network_gradient(network, &values, &[y[1], y[2]], 0).value;
        let rhs = |_t: f64, y: &[f64]| {
            vec![
                -ka * y[0],
                ka * y[0] + q / v2 * y[2] - (cl / v1 + q / v1) * y[1] + flux(y),
                q / v1 * y[1] - q / v2 * y[2],
            ]
        };
        let mut state = vec![0.0, 100.0, 0.0];
        let mut t = 0.0;
        let mut checked = [0usize; 2];
        for time in TIMES {
            state = integrate_transit_forced_ode(rhs, t, &state, time, 4000);
            t = time;
            for p in predictions.iter().filter(|p| p.time == time) {
                let want = state[1 + p.endpoint];
                checked[p.endpoint] += 1;
                assert!(
                    (p.prediction - want).abs() <= 1e-7 * want.abs().max(1.0),
                    "{hidden} endpoint {} at {time}: production {} vs reference {want}",
                    p.endpoint,
                    p.prediction
                );
            }
        }
        assert_eq!(checked, [TIMES.len(), TIMES.len()]);
    }
    // The network's flux observed directly is refused by name: a call reading the state belongs
    // to the derivatives, never to an output port read at a record.
    let mut document = two_endpoints("tanh");
    let model = &mut document["scientific_model"];
    let call = model["components"][0]["derivatives"][1]["args"][1].clone();
    assert_eq!(call["op"], "network");
    model["interface"] = json!({"inputs": [], "outputs": [{"id": "FLUX_OUT", "expression": call}]});
    model["endpoints"][1]["prediction"] = json!({"output": {"id": "FLUX_OUT"}});
    let refused = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("FLUX")
            && refused.contains("only in a generic_ode component's derivatives"),
        "{refused}"
    );
}
