//! An independent evaluator of a declared network (issue #56): the forward map in plain loops
//! over the declaration, and its exact gradient by reverse-mode backpropagation written out by
//! hand. Production lowers a network into the grammar's scalar operations and differentiates it
//! forward through its carriers; nothing here reads that lowering, a carrier, or the compiled plan.
//! Its own Glorot draw ([`initial_values`]) re-implements the recipe from the documented stream.

use std::collections::BTreeMap;

use mantra_model::networks::{
    Activation, InitializationMethod, NetworkDeclaration, OutputTransform, WeightSlot,
};
use mantra_types::{math, SemanticId};

/// The value of one output of `network` and its gradient with respect to every input and every
/// parameter weight (summed over the slots a shared parameter fills).
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkGradient {
    pub value: f64,
    pub inputs: Vec<f64>,
    pub parameters: BTreeMap<SemanticId, f64>,
}

fn read(slot: &WeightSlot, parameters: &BTreeMap<SemanticId, f64>) -> f64 {
    match slot {
        WeightSlot::Parameter(id) => parameters[id],
        WeightSlot::Constant(value) => *value,
    }
}

/// `phi(z)` and `phi'(z)`.
fn activation(kind: Activation, z: f64) -> (f64, f64) {
    match kind {
        Activation::Identity => (z, 1.0),
        Activation::Tanh => {
            let t = math::tanh(z);
            (t, 1.0 - t * t)
        }
        Activation::Expit => {
            let s = 1.0 / (1.0 + math::exp(-z));
            (s, s * (1.0 - s))
        }
        Activation::Softplus => (math::ln_1p(math::exp(z)), 1.0 / (1.0 + math::exp(-z))),
        Activation::Relu => panic!("relu is refused by the grammar"),
    }
}

/// One output by backpropagation: a forward sweep keeping every layer's pre-activations and
/// outputs, then the adjoint of the output swept back through each layer, skip and weight.
pub fn network_gradient(
    network: &NetworkDeclaration,
    parameters: &BTreeMap<SemanticId, f64>,
    inputs: &[f64],
    output: usize,
) -> NetworkGradient {
    assert_eq!(inputs.len(), network.inputs.len());
    // values[0] are the input coordinates; values[l] the outputs of layer l.
    let mut values: Vec<Vec<f64>> = vec![network
        .inputs
        .iter()
        .zip(inputs)
        .map(|(declared, x)| (x - declared.center) / declared.scale)
        .collect()];
    let mut slopes: Vec<Vec<f64>> = Vec::new();
    for layer in &network.layers {
        let previous = values.last().unwrap();
        let fan_in = previous.len();
        let mut z: Vec<f64> = (0..layer.width)
            .map(|j| layer.bias.get(j).map_or(0.0, |b| read(b, parameters)))
            .collect();
        // Column by column, where production sums row by row.
        for (k, x) in previous.iter().enumerate() {
            for (j, zj) in z.iter_mut().enumerate() {
                *zj += read(&layer.weights[j * fan_in + k], parameters) * x;
            }
        }
        let (mut h, slope): (Vec<f64>, Vec<f64>) =
            z.iter().map(|&zj| activation(layer.activation, zj)).unzip();
        if let Some(from) = layer.skip_from {
            for (hj, skip) in h.iter_mut().zip(&values[from]) {
                *hj += skip;
            }
        }
        slopes.push(slope);
        values.push(h);
    }
    let declared = &network.outputs[output];
    let raw = values.last().unwrap()[output];
    let (transformed, transform_slope) = match declared.transform {
        OutputTransform::Identity => (raw, 1.0),
        OutputTransform::Positive => (math::ln_1p(math::exp(raw)), 1.0 / (1.0 + math::exp(-raw))),
    };
    let value = declared.offset + declared.scale * transformed;
    // The adjoint of every layer output; the last layer's is one-hot on the output read.
    let depth = network.layers.len();
    let mut adjoint: Vec<Vec<f64>> = values.iter().map(|v| vec![0.0; v.len()]).collect();
    adjoint[depth][output] = declared.scale * transform_slope;
    let mut gradient: BTreeMap<SemanticId, f64> = BTreeMap::new();
    for (index, layer) in network.layers.iter().enumerate().rev() {
        let fan_in = values[index].len();
        let upstream = adjoint[index + 1].clone();
        if let Some(from) = layer.skip_from {
            for (a, u) in adjoint[from].iter_mut().zip(&upstream) {
                *a += u;
            }
        }
        for j in 0..layer.width {
            let dz = upstream[j] * slopes[index][j];
            if let Some(WeightSlot::Parameter(id)) = layer.bias.get(j) {
                *gradient.entry(id.clone()).or_insert(0.0) += dz;
            }
            for k in 0..fan_in {
                let slot = &layer.weights[j * fan_in + k];
                if let WeightSlot::Parameter(id) = slot {
                    *gradient.entry(id.clone()).or_insert(0.0) += dz * values[index][k];
                }
                adjoint[index][k] += dz * read(slot, parameters);
            }
        }
    }
    let inputs = network
        .inputs
        .iter()
        .zip(&adjoint[0])
        .map(|(declared, a)| a / declared.scale)
        .collect();
    NetworkGradient {
        value,
        inputs,
        parameters: gradient,
    }
}

/// The documented recipe, drawn independently: SHA-256 counter-mode uniforms keyed by
/// `(seed, network, layer)`, four per block, each `((word >> 11) + 0.5) / 2^53`. Returns
/// `(layer, is_bias, slot, value)` for every parameter slot in order.
pub fn initial_values(
    network: &NetworkDeclaration,
    method: InitializationMethod,
    seed: u64,
    output_gain: Option<f64>,
) -> Vec<(usize, bool, usize, f64)> {
    use sha2::{Digest, Sha256};
    let mut out = Vec::new();
    let mut fan_in = network.inputs.len();
    for (layer_index, layer) in network.layers.iter().enumerate() {
        let mut key = b"MANTRA_NETWORK_INIT_V1\0".to_vec();
        key.extend_from_slice(&seed.to_le_bytes());
        key.extend_from_slice(&(network.id.0.len() as u64).to_le_bytes());
        key.extend_from_slice(network.id.0.as_bytes());
        key.extend_from_slice(&(layer_index as u64).to_le_bytes());
        let mut uniforms = Vec::new();
        let mut taken = 0usize;
        let mut uniform = || {
            if taken == uniforms.len() {
                let mut message = key.clone();
                message.extend_from_slice(&((taken / 4) as u64).to_le_bytes());
                let block = Sha256::digest(&message);
                for word in block.as_chunks::<8>().0 {
                    let bits = u64::from_le_bytes(*word);
                    uniforms.push(((bits >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0);
                }
            }
            taken += 1;
            uniforms[taken - 1]
        };
        let total = (fan_in + layer.width) as f64;
        for (slot, weight) in layer.weights.iter().enumerate() {
            if matches!(weight, WeightSlot::Constant(_)) {
                continue;
            }
            let value = match method {
                InitializationMethod::GlorotUniform => {
                    (6.0 / total).sqrt() * (2.0 * uniform() - 1.0)
                }
                InitializationMethod::GlorotNormal => {
                    let (u1, u2) = (uniform(), uniform());
                    // The documented association: `s * (r * c)`.
                    let normal =
                        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2);
                    (2.0 / total).sqrt() * normal
                }
            };
            // The output layer's draws scaled by the recorded gain.
            let last = layer_index + 1 == network.layers.len();
            let value = if last {
                value * output_gain.unwrap_or(1.0)
            } else {
                value
            };
            out.push((layer_index, false, slot, value));
        }
        for (slot, bias) in layer.bias.iter().enumerate() {
            if matches!(bias, WeightSlot::Parameter(_)) {
                out.push((layer_index, true, slot, 0.0));
            }
        }
        fan_in = layer.width;
    }
    out
}
