//! `fixtures/neural_hybrid_ode.model.json` with any number of random effects: shared by
//! `mantra-information`'s and `mantra-kernel-cuda`'s tests of the contracted adjoint's widths.

use serde_json::{json, Value};

/// The hybrid neural ODE with `effects` random effects: lognormal on CL, Ka, V1, Q and V2 in
/// turn, then each a network input of its own.
pub fn widened(mut model: Value, effects: usize) -> Value {
    let sin = mantra_types::math::sin;
    let scientific = &mut model["scientific_model"];
    let carriers = [
        ("CL", "ETA_CL"),
        ("Ka", "ETA_KA"),
        ("V1", "ETA_V1"),
        ("Q", "ETA_Q"),
        ("V2", "ETA_V2"),
    ];
    let mut ids = Vec::new();
    for (name, effect) in carriers.iter().take(effects) {
        ids.push(effect.to_string());
        for individual in scientific["individual_parameters"].as_array_mut().unwrap() {
            if individual["id"] == format!("{name}_i") {
                individual["expression"] = json!({"op": "multiply", "args": [
                    {"op": "fixed", "id": name},
                    {"op": "exp", "arg": {"op": "random_effect", "id": effect}}]});
            }
        }
    }
    // A carrier the fixture gives an effect that this width does not keep reads its typical value.
    for (name, effect) in carriers.iter().skip(effects) {
        for individual in scientific["individual_parameters"].as_array_mut().unwrap() {
            if individual["id"] == format!("{name}_i")
                && individual["expression"].to_string().contains(effect)
            {
                individual["expression"] = json!({"op": "fixed", "id": name});
            }
        }
    }
    let extra = effects.saturating_sub(carriers.len());
    let network = &mut scientific["networks"][0];
    network.as_object_mut().unwrap().remove("initialization");
    let before = network["inputs"].as_array().unwrap().len();
    let units = network["layers"][0]["width"].as_u64().unwrap() as usize;
    let mut added = Vec::new();
    for z in 0..extra {
        ids.push(format!("ETA_Z{z}"));
        network["inputs"].as_array_mut().unwrap().push(
            json!({"id": format!("Z{z}"), "center": 0.0, "scale": 1.0, "unit": {"symbol": "1"}}),
        );
    }
    let old: Vec<Value> = network["layers"][0]["weights"].as_array().unwrap().clone();
    let mut weights = Vec::new();
    for unit in 0..units {
        weights.extend(old[unit * before..(unit + 1) * before].iter().cloned());
        for z in 0..extra {
            let name = format!("FLUX_L1_W{unit}_{}", before + z);
            weights.push(json!({"parameter": name}));
            added.push(json!({"id": name, "domain": "real", "role": "structural",
                "unit": {"symbol": "1"},
                "value": 0.35 * sin(1.0 + 2.3 * unit as f64 + 0.9 * z as f64)}));
        }
    }
    network["layers"][0]["weights"] = json!(weights);
    scientific["parameters"]
        .as_array_mut()
        .unwrap()
        .extend(added);
    let deviations: Vec<f64> = (0..effects).map(|e| 0.3 + 0.02 * e as f64).collect();
    scientific["random_effects"] = json!([{"id": "IIV", "effects": ids,
        "covariance": (0..effects).map(|i| (0..effects).map(|j|
            deviations[i] * deviations[j] * if i == j { 1.0 } else { 0.2 }).collect::<Vec<_>>())
            .collect::<Vec<_>>()}]);
    // Every call of the network takes the new inputs after its own.
    fn extend(node: &mut Value, extra: usize) {
        match node {
            Value::Object(map) => {
                if map.get("op") == Some(&json!("network")) {
                    let inputs = map["inputs"].as_array_mut().unwrap();
                    for z in 0..extra {
                        inputs.push(json!({"op": "random_effect", "id": format!("ETA_Z{z}")}));
                    }
                }
                for value in map.values_mut() {
                    extend(value, extra);
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| extend(item, extra)),
            _ => {}
        }
    }
    extend(&mut scientific["components"], extra);
    model
}
