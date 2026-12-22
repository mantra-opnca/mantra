//! The network of `fixtures/neural_hybrid_ode.model.json` made to exercise every part of a network
//! evaluation inside a `generic_ode`: shared by `mantra-model`'s and `mantra-kernel-jit`'s tests.

use serde_json::{json, Value};

/// The hybrid example's network made to exercise every part of the fused evaluation: a second
/// hidden layer (softplus, with an identity skip from the first), a frozen weight, and two
/// outputs, the second `positive` and read by another compartment.
pub fn varied(mut model: Value) -> Value {
    let sm = &mut model["scientific_model"];
    let network = &mut sm["networks"][0];
    network.as_object_mut().unwrap().remove("initialization");
    let mut fresh = Vec::new();
    let slot = |id: String, fresh: &mut Vec<String>| {
        fresh.push(id.clone());
        json!({"parameter": id})
    };
    let middle_weights: Vec<Value> = (0..3)
        .flat_map(|j| (0..3).map(move |k| (j, k)))
        .map(|(j, k)| slot(format!("FLUX_M_W{j}_{k}"), &mut fresh))
        .collect();
    let middle_bias: Vec<Value> = (0..3)
        .map(|j| slot(format!("FLUX_M_B{j}"), &mut fresh))
        .collect();
    let mut last_weights: Vec<Value> = (0..2)
        .flat_map(|j| (0..3).map(move |k| (j, k)))
        .map(|(j, k)| slot(format!("FLUX_O_W{j}_{k}"), &mut fresh))
        .collect();
    last_weights[4] = json!({"constant": 0.3});
    let last_bias: Vec<Value> = (0..2)
        .map(|j| slot(format!("FLUX_O_B{j}"), &mut fresh))
        .collect();
    let first = network["layers"][0].clone();
    network["layers"] = json!([
        first,
        {"kind": "dense", "width": 3, "activation": "softplus", "weights": middle_weights,
         "bias": middle_bias, "skip_from": 1},
        {"kind": "dense", "width": 2, "activation": "identity", "weights": last_weights,
         "bias": last_bias},
    ]);
    let mut second = network["outputs"][0].clone();
    second["id"] = json!("RATE2");
    second["transform"] = json!("positive");
    second["offset"] = json!(0.1);
    network["outputs"].as_array_mut().unwrap().push(second);
    for (index, id) in fresh.iter().enumerate() {
        if id == "FLUX_O_W1_1" {
            continue;
        }
        sm["parameters"].as_array_mut().unwrap().push(json!({
            "id": id, "domain": "real", "role": "structural", "unit": {"symbol": "1"},
            "value": ((index * 37 % 17) as f64 - 8.0) / 22.0,
        }));
    }
    let peripheral = sm["components"][0]["derivatives"][2].clone();
    sm["components"][0]["derivatives"][2] = json!({"op": "add", "args": [
        peripheral,
        {"op": "network", "network": "FLUX", "inputs": [
            {"op": "state", "id": "Central"}, {"op": "covariate", "id": "RENAL"}],
         "output": "RATE2"},
    ]});
    model
}

/// [`varied`] with two weights that are one parameter, in one call.
pub fn shared(model: Value) -> Value {
    let mut model = varied(model);
    let network = &mut model["scientific_model"]["networks"][0];
    network["layers"][1]["weights"][4] = network["layers"][1]["weights"][0].clone();
    model["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|parameter| parameter["id"] != json!("FLUX_M_W1_1"));
    model
}
