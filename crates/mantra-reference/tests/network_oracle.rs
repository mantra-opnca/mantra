//! Production's lowered network (issue #56), differentiated forward through its carriers, against
//! the reference's plain loops and hand-written backpropagation.

use std::collections::BTreeMap;

use mantra_model::load_model_package;
use mantra_model::networks::{initial_values, InitializationMethod};
use mantra_reference::networks::{initial_values as reference_initial_values, network_gradient};
use mantra_types::{math, SemanticId};
use serde_json::{json, Value};

const FIXTURE: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");

/// The oral fixture with `CL_i = CL * EFF(V, ETA_CL).EFFECT * exp(ETA_CL)`, where `EFF` has four
/// hidden layers of widths 4, 3, 3, 2 (tanh, softplus, expit with a skip from layer 2, tanh), an
/// identity output layer, a shared weight and a constant slot.
fn package() -> Value {
    let mut package: Value = serde_json::from_str(FIXTURE).unwrap();
    let model = &mut package["scientific_model"];
    let widths = [4usize, 3, 3, 2, 1];
    let activations = ["tanh", "softplus", "expit", "tanh", "identity"];
    let mut fan_in = 2;
    let mut layers = Vec::new();
    let mut counter = 0usize;
    let mut parameter = |model: &mut Value| {
        counter += 1;
        let id = format!("W{counter}");
        let value = 0.6 * math::sin(2.3 * counter as f64 + 0.4);
        model["parameters"].as_array_mut().unwrap().push(json!({
            "id": id, "value": value, "unit": {"symbol": "1"}, "domain": "real",
            "role": "structural"
        }));
        json!({"parameter": id})
    };
    for (l, width) in widths.iter().enumerate() {
        let mut weights: Vec<Value> = (0..width * fan_in).map(|_| parameter(model)).collect();
        if l == 1 {
            weights[2] = json!({"constant": -0.35});
            weights[4] = weights[0].clone();
        }
        let bias: Vec<Value> = (0..*width).map(|_| parameter(model)).collect();
        let mut layer = json!({"kind": "dense", "width": width, "activation": activations[l],
                               "weights": weights, "bias": bias});
        if l == 2 {
            layer["skip_from"] = json!(2);
        }
        layers.push(layer);
        fan_in = *width;
    }
    model["networks"] = json!([{
        "id": "EFF",
        "inputs": [
            {"id": "VOL", "unit": {"symbol": "L"}, "center": 18.0, "scale": 6.0},
            {"id": "ETA", "unit": {"symbol": "1"}, "center": 0.1, "scale": 0.5}
        ],
        "layers": layers,
        "outputs": [{"id": "EFFECT", "unit": {"symbol": "1"}, "transform": "positive",
                     "offset": 0.2, "scale": 1.5}]
    }]);
    model["individual_parameters"][0]["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "CL"},
        {"op": "network", "network": "EFF",
         "inputs": [{"op": "fixed", "id": "V"}, {"op": "random_effect", "id": "ETA_CL"}],
         "output": "EFFECT"},
        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}
    ]});
    package
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn production_value_gradient_and_hessian_match_the_reference_backpropagation() {
    let loaded = load_model_package(&serde_json::to_vec(&package()).unwrap()).unwrap();
    let model = &loaded.package.scientific_model;
    let network = &model.networks[0];
    let plan = model.compile().unwrap();
    let values: BTreeMap<SemanticId, f64> = model
        .parameters
        .iter()
        .map(|p| (p.id.clone(), p.value))
        .collect();
    let (cl, v) = (
        values[&SemanticId("CL".into())],
        values[&SemanticId("V".into())],
    );
    let fixed = plan.fixed_parameter_ids.clone();
    let eta_index = fixed.len();
    for eta in [-0.6, 0.05, 0.7] {
        let production = plan
            .differentiated_individual_values(&[eta, 0.0, 0.0])
            .unwrap()
            .clearance;
        let reference = network_gradient(network, &values, &[v, eta], 0);
        let factor = cl * math::exp(eta);
        assert!(close(production.value, factor * reference.value, 1e-14));
        for (id, derivative) in &reference.parameters {
            let index = fixed.iter().position(|f| f == id).unwrap();
            let got = production.derivatives[index];
            assert!(
                close(got, factor * derivative, 1e-13),
                "{}: production {got} vs reference {}",
                id.0,
                factor * derivative
            );
        }
        // ETA_CL is a network input and the exponent.
        let expected = factor * (reference.value + reference.inputs[1]);
        assert!(close(production.derivatives[eta_index], expected, 1e-13));
        // V's coordinate is log(V): d/dlog V = V d/dV.
        let v_index = fixed.iter().position(|f| f.0 == "V").unwrap();
        assert!(close(
            production.derivatives[v_index],
            factor * v * reference.inputs[0],
            1e-13
        ));
        // Second order against central differences of the reference gradient.
        let joint = plan
            .joint_second_order_individual_values(&[eta, 0.0, 0.0])
            .unwrap()
            .clearance;
        for (a, b) in [("W1", "W1"), ("W1", "W9"), ("W30", "W3")] {
            let (a, b) = (SemanticId(a.into()), SemanticId(b.into()));
            let h = 1e-5;
            let at = |delta: f64| {
                let mut shifted = values.clone();
                *shifted.get_mut(&b).unwrap() += delta;
                factor * network_gradient(network, &shifted, &[v, eta], 0).parameters[&a]
            };
            let fd = (at(h) - at(-h)) / (2.0 * h);
            let (i, j) = (
                fixed.iter().position(|f| *f == a).unwrap(),
                fixed.iter().position(|f| *f == b).unwrap(),
            );
            let exact = joint.hessian[i][j];
            assert!(
                close(exact, fd, 1e-7),
                "({}, {}): {exact} vs {fd}",
                a.0,
                b.0
            );
        }
    }
}

#[test]
fn production_and_reference_draw_the_same_initial_values() {
    let loaded = load_model_package(&serde_json::to_vec(&package()).unwrap()).unwrap();
    let network = &loaded.package.scientific_model.networks[0];
    for method in [
        InitializationMethod::GlorotUniform,
        InitializationMethod::GlorotNormal,
    ] {
        for gain in [None, Some(0.01), Some(0.0)] {
            let production: Vec<_> = initial_values(network, method, 23, gain)
                .into_iter()
                .map(|v| (v.layer, v.bias, v.slot, v.value.to_bits()))
                .collect();
            let reference: Vec<_> = reference_initial_values(network, method, 23, gain)
                .into_iter()
                .map(|(l, b, s, v)| (l, b, s, v.to_bits()))
                .collect();
            assert_eq!(production, reference, "{method:?} {gain:?}");
        }
        // The gain scales the output layer's draws and nothing else.
        let last = network.layers.len() - 1;
        let plain = initial_values(network, method, 23, None);
        let scaled = initial_values(network, method, 23, Some(0.01));
        for (a, b) in plain.iter().zip(&scaled) {
            let expected = if a.layer == last && !a.bias {
                0.01 * a.value
            } else {
                a.value
            };
            assert_eq!(b.value.to_bits(), expected.to_bits());
        }
        assert!(plain
            .iter()
            .any(|v| v.layer == last && !v.bias && v.value != 0.0));
    }
}
