//! `add_network` (issue #56): a declared feed-forward network written with its weights drawn.
//!
//! The operation writes one population parameter per weight and bias slot (structural, on the
//! `real` domain, dimensionless), named `<id>_L<l>_W<j>_<k>` and `<id>_L<l>_B<j>` with layers
//! counted from 1, and the `networks` entry that reads them in the documented order: the hidden
//! layers, then an identity output layer of one unit per output. The values are the declared
//! recipe's draw (`mantra_model::networks::initial_values`), recorded by method, seed and digest,
//! so the operation is a pure function of its fields. It writes no call: a model reads an output
//! with `network(ID, [inputs...], OUTPUT)` wherever an expression goes.

use mantra_model::networks::{
    initial_values, initial_values_digest, Activation, InitializationMethod, LayerKind,
    NetworkDeclaration, NetworkInitialization, NetworkInput, NetworkLayer, NetworkOutput,
    WeightSlot,
};
use mantra_types::SemanticId;
use serde_json::{json, Value};

use crate::apply::{declared_ids, model_mut, Step};
use crate::operations::NetworkHiddenLayer;

/// What `add_network` writes, before it is written.
pub(crate) struct NetworkRequest<'a> {
    pub id: &'a str,
    pub inputs: &'a [NetworkInput],
    pub hidden: &'a [NetworkHiddenLayer],
    pub outputs: &'a [NetworkOutput],
    pub bias: bool,
    pub method: InitializationMethod,
    pub seed: u64,
    pub output_gain: Option<f64>,
}

pub(crate) fn add_network(document: &mut Value, request: &NetworkRequest<'_>) -> Step<()> {
    let id = request.id;
    let existing = declared_ids(document);
    let networks = &document["scientific_model"]["networks"];
    if networks
        .as_array()
        .is_some_and(|all| all.iter().any(|n| n["id"] == id))
    {
        return Err(format!("the model already declares a network `{id}`"));
    }
    if request.outputs.is_empty() {
        return Err(format!("network `{id}` needs at least one output"));
    }
    let widths: Vec<(usize, Activation)> = request
        .hidden
        .iter()
        .map(|layer| (layer.width, layer.activation))
        .chain(std::iter::once((
            request.outputs.len(),
            Activation::Identity,
        )))
        .collect();
    let mut fan_in = request.inputs.len();
    let mut layers = Vec::with_capacity(widths.len());
    let mut names = Vec::new();
    for (index, (width, activation)) in widths.iter().enumerate() {
        let number = index + 1;
        let mut weights = Vec::with_capacity(width * fan_in);
        for j in 0..*width {
            for k in 0..fan_in {
                let name = format!("{id}_L{number}_W{j}_{k}");
                names.push(name.clone());
                weights.push(WeightSlot::Parameter(SemanticId(name)));
            }
        }
        let bias = if request.bias {
            (0..*width)
                .map(|j| {
                    let name = format!("{id}_L{number}_B{j}");
                    names.push(name.clone());
                    WeightSlot::Parameter(SemanticId(name))
                })
                .collect()
        } else {
            Vec::new()
        };
        layers.push(NetworkLayer {
            kind: LayerKind::Dense,
            width: *width,
            activation: *activation,
            weights,
            bias,
            skip_from: None,
        });
        fan_in = *width;
    }
    if let Some(taken) = names.iter().find(|name| existing.contains(*name)) {
        return Err(format!(
            "network `{id}` would add the parameter `{taken}`, which the model already declares"
        ));
    }
    let mut declaration = NetworkDeclaration {
        id: SemanticId(id.to_string()),
        inputs: request.inputs.to_vec(),
        layers,
        outputs: request.outputs.to_vec(),
        initialization: None,
    };
    if let Some(gain) = request.output_gain {
        if !(gain.is_finite() && gain >= 0.0) {
            return Err(format!(
                "the output gain {gain} is not finite and non-negative"
            ));
        }
    }
    let draws = initial_values(
        &declaration,
        request.method,
        request.seed,
        request.output_gain,
    );
    declaration.initialization = Some(NetworkInitialization {
        method: request.method,
        seed: request.seed,
        output_gain: request.output_gain,
        digest: initial_values_digest(&draws),
    });
    // Every slot names its own parameter, so the draws are in slot order, one per parameter.
    let model = model_mut(document)?;
    let parameters = model
        .entry("parameters")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .ok_or("`parameters` is not an array")?;
    for draw in &draws {
        let layer = &declaration.layers[draw.layer];
        let slot = if draw.bias {
            &layer.bias[draw.slot]
        } else {
            &layer.weights[draw.slot]
        };
        let WeightSlot::Parameter(name) = slot else {
            unreachable!("every written slot is a parameter");
        };
        parameters.push(json!({
            "id": name.0, "value": draw.value, "unit": {"symbol": "1"},
            "domain": "real", "role": "structural"
        }));
    }
    let entry = serde_json::to_value(&declaration).map_err(|e| e.to_string())?;
    model
        .entry("networks")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .ok_or("`networks` is not an array")?
        .push(entry);
    Ok(())
}

#[cfg(test)]
mod tests {
    use mantra_model::networks::{
        initial_values, initial_values_digest, Activation, InitializationMethod, NetworkInput,
        NetworkOutput, OutputTransform,
    };
    use mantra_model::{load_model_package, Expression};
    use mantra_types::{SemanticId, Unit};
    use serde_json::{json, Value};

    use crate::test_support::fixture;
    use crate::{apply_operations, Gate, NetworkHiddenLayer, TransformOperation};

    fn add(id: &str, bias: bool) -> TransformOperation {
        TransformOperation::AddNetwork {
            id: id.into(),
            inputs: vec![NetworkInput {
                id: SemanticId("VOL".into()),
                unit: Unit { symbol: "L".into() },
                center: 20.0,
                scale: 5.0,
            }],
            hidden: vec![
                NetworkHiddenLayer {
                    width: 3,
                    activation: Activation::Tanh,
                },
                NetworkHiddenLayer {
                    width: 2,
                    activation: Activation::Softplus,
                },
            ],
            outputs: vec![NetworkOutput {
                id: SemanticId("EFFECT".into()),
                unit: Unit { symbol: "1".into() },
                transform: OutputTransform::Positive,
                offset: 0.0,
                scale: 1.0,
            }],
            bias,
            method: InitializationMethod::GlorotUniform,
            seed: 17,
            output_gain: None,
        }
    }

    fn read_it() -> TransformOperation {
        let expression: Expression = serde_json::from_value(json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"},
            {"op": "network", "network": "EFF", "inputs": [{"op": "fixed", "id": "V"}],
             "output": "EFFECT"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}))
        .unwrap();
        TransformOperation::SetExpression {
            individual: "CL_i".into(),
            expression,
        }
    }

    /// Issue #103: an output gain scales the output layer's draws, is recorded with the recipe,
    /// and a package whose recorded gain does not match its digest is refused at compilation.
    #[test]
    fn an_output_gain_scales_the_output_layer_and_is_held_to_the_digest() {
        let bytes = fixture("fixtures/one_compartment_oral.model.json");
        let mut gained = add("EFF", true);
        if let TransformOperation::AddNetwork { output_gain, .. } = &mut gained {
            *output_gain = Some(0.01);
        }
        let plain =
            apply_operations(&bytes, &[add("EFF", true), read_it()], Gate::Compile).unwrap();
        let out = apply_operations(&bytes, &[gained, read_it()], Gate::Compile).unwrap();
        assert!(out.compiles, "{:?}", out.compile_error);
        let value = |bytes: &[u8], id: &str| {
            let document: Value = serde_json::from_slice(bytes).unwrap();
            document["scientific_model"]["parameters"]
                .as_array()
                .unwrap()
                .iter()
                .find(|p| p["id"] == id)
                .unwrap()["value"]
                .as_f64()
                .unwrap()
        };
        // The output layer is layer 3; the hidden layers keep their draws.
        assert_eq!(
            value(&out.bytes, "EFF_L3_W0_1"),
            0.01 * value(&plain.bytes, "EFF_L3_W0_1")
        );
        assert_eq!(
            value(&out.bytes, "EFF_L1_W2_0"),
            value(&plain.bytes, "EFF_L1_W2_0")
        );
        let mut document: Value = serde_json::from_slice(&out.bytes).unwrap();
        let recipe = &mut document["scientific_model"]["networks"][0]["initialization"];
        assert_eq!(recipe["output_gain"], json!(0.01));
        recipe["output_gain"] = json!(0.02);
        let tampered = serde_json::to_vec(&document).unwrap();
        let error = load_model_package(&tampered)
            .and_then(|loaded| loaded.package.compile())
            .unwrap_err()
            .to_string();
        assert!(error.contains("initialization digest"), "{error}");
        // A gain that is not finite and non-negative is refused by name.
        let mut negative = add("EFF", true);
        if let TransformOperation::AddNetwork { output_gain, .. } = &mut negative {
            *output_gain = Some(-1.0);
        }
        let error = apply_operations(&bytes, &[negative], Gate::Load)
            .unwrap_err()
            .to_string();
        assert!(error.contains("output gain"), "{error}");
    }

    #[test]
    fn an_added_network_compiles_with_its_drawn_weights_and_recorded_digest() {
        let bytes = fixture("fixtures/one_compartment_oral.model.json");
        let out = apply_operations(&bytes, &[add("EFF", true), read_it()], Gate::Compile).unwrap();
        assert!(out.compiles, "{:?}", out.compile_error);
        let document: Value = serde_json::from_slice(&out.bytes).unwrap();
        let model = &document["scientific_model"];
        // 1 -> 3 -> 2 -> 1 with biases: 3 + 3 + 6 + 2 + 2 + 1 parameters.
        let weights: Vec<&Value> = model["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["id"].as_str().unwrap().starts_with("EFF_L"))
            .collect();
        assert_eq!(weights.len(), 17);
        let package = load_model_package(&out.bytes).unwrap().package;
        let network = &package.scientific_model.networks[0];
        let draws = initial_values(network, InitializationMethod::GlorotUniform, 17, None);
        assert_eq!(
            network.initialization.as_ref().unwrap().digest,
            initial_values_digest(&draws)
        );
        // Each parameter holds its own slot's draw.
        for draw in &draws {
            let layer = &network.layers[draw.layer];
            let slot = if draw.bias {
                &layer.bias[draw.slot]
            } else {
                &layer.weights[draw.slot]
            };
            let mantra_model::networks::WeightSlot::Parameter(id) = slot else {
                panic!("a constant slot");
            };
            let stored = package
                .scientific_model
                .parameters
                .iter()
                .find(|p| &p.id == id)
                .unwrap();
            assert_eq!(stored.value.to_bits(), draw.value.to_bits(), "{}", id.0);
        }
        assert_eq!(
            weights
                .iter()
                .find(|p| p["id"] == "EFF_L1_W2_0")
                .map(|p| &p["domain"]),
            Some(&json!("real"))
        );
    }

    #[test]
    fn a_network_without_bias_writes_no_bias_parameters_and_a_clash_is_refused() {
        let bytes = fixture("fixtures/one_compartment_oral.model.json");
        let out = apply_operations(&bytes, &[add("EFF", false)], Gate::Load).unwrap();
        let document: Value = serde_json::from_slice(&out.bytes).unwrap();
        assert!(!document["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["id"].as_str().unwrap().contains("_B")));
        let error = apply_operations(&bytes, &[add("EFF", true), add("EFF", true)], Gate::Load)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("already declares a network `EFF`"),
            "{error}"
        );
        // A network whose parameter names clash with a declared parameter is refused by name.
        let mut clash = add("EFF", true);
        if let TransformOperation::AddNetwork { id, .. } = &mut clash {
            *id = "EFG".into();
        }
        let renamed = apply_operations(&bytes, &[add("EFF", true)], Gate::Load).unwrap();
        let mut document: Value = serde_json::from_slice(&renamed.bytes).unwrap();
        document["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .push(
                json!({"id": "EFG_L1_W0_0", "value": 0.0, "unit": {"symbol": "1"},
                         "domain": "real", "role": "structural"}),
            );
        let error = apply_operations(
            &serde_json::to_vec(&document).unwrap(),
            &[clash],
            Gate::Load,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("would add the parameter `EFG_L1_W0_0`"),
            "{error}"
        );
        // A network needs an output.
        let mut bare = add("NONE", true);
        if let TransformOperation::AddNetwork { outputs, .. } = &mut bare {
            outputs.clear();
        }
        let error = apply_operations(&bytes, &[bare], Gate::Load)
            .unwrap_err()
            .to_string();
        assert!(error.contains("needs at least one output"), "{error}");
    }

    /// `show` lists a network's layers, its skip connections and its recipe, and counts its
    /// weights under it.
    #[test]
    fn a_rendered_network_lists_its_layers_skips_and_recipe() {
        let bytes = fixture("fixtures/one_compartment_oral.model.json");
        let mut wide = add("EFF", true);
        if let TransformOperation::AddNetwork { hidden, .. } = &mut wide {
            hidden[1].width = 3;
        }
        let out = apply_operations(&bytes, &[wide], Gate::Load).unwrap();
        let mut document: Value = serde_json::from_slice(&out.bytes).unwrap();
        document["scientific_model"]["networks"][0]["layers"][1]["skip_from"] = json!(1);
        let package = mantra_model::load_model_package(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .package;
        let text = crate::render::render(&package);
        assert!(
            text.contains("networks (1, 22 weight parameters listed here, not above)"),
            "{text}"
        );
        assert!(text.contains("  EFF: (VOL [L]) -> (EFFECT [1])"), "{text}");
        assert!(text.contains("    layer 1: 3 x tanh + bias\n"), "{text}");
        assert!(
            text.contains("    layer 2: 3 x softplus + bias, skip from 1\n"),
            "{text}"
        );
        assert!(
            text.contains("    initialization: glorot_uniform seed 17"),
            "{text}"
        );
        assert!(!text.contains("EFF_L1_W0_0"), "{text}");
    }
}
