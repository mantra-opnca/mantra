//! A network wide enough that its text has to be loops. Shared by the sweep's host tests.

use std::path::Path;

/// The hybrid network's package with two hidden layers of `width` neurons, its weights small and
/// distinct.
pub fn wide_network(width: usize) -> Vec<u8> {
    use serde_json::{json, Value};
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/neural_hybrid_ode.model.json");
    let mut package: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let model = &mut package["scientific_model"];
    let mut weights = Vec::new();
    let mut parameter = |id: String| {
        let value = ((weights.len() * 37 + 11) % 101) as f64 / 101.0 - 0.5;
        weights.push(json!({"domain": "real", "id": id, "role": "structural",
            "unit": {"symbol": "1"}, "value": value}));
        json!({ "parameter": id })
    };
    let mut layers = Vec::new();
    for (layer, (inputs, outputs)) in [(2, width), (width, width), (width, 1)]
        .into_iter()
        .enumerate()
    {
        let of: Vec<Value> = (0..outputs)
            .flat_map(|to| (0..inputs).map(move |from| (to, from)))
            .map(|(to, from)| parameter(format!("FLUX_L{}_W{to}_{from}", layer + 1)))
            .collect();
        let bias: Vec<Value> = (0..outputs)
            .map(|to| parameter(format!("FLUX_L{}_B{to}", layer + 1)))
            .collect();
        layers.push(
            json!({"activation": if layer < 2 { "tanh" } else { "identity" },
            "bias": bias, "kind": "dense", "weights": of, "width": outputs}),
        );
    }
    let network = &mut model["networks"][0];
    network["layers"] = json!(layers);
    network.as_object_mut().unwrap().remove("initialization");
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters.retain(|parameter| !parameter["id"].as_str().unwrap().starts_with("FLUX_"));
    parameters.extend(weights);
    serde_json::to_vec(&package).unwrap()
}
