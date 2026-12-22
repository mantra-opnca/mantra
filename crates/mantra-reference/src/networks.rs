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

/// `ln(1 + e^z)`: above zero as `z + ln(1 + e^-z)`, which has no `e^z` to overflow.
fn softplus(z: f64) -> f64 {
    if z > 0.0 {
        z + math::ln_1p(math::exp(-z))
    } else {
        math::ln_1p(math::exp(z))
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
        Activation::Softplus => (softplus(z), 1.0 / (1.0 + math::exp(-z))),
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
        OutputTransform::Positive => (softplus(raw), 1.0 / (1.0 + math::exp(-raw))),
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

/// `(phi(z), phi'(z), phi''(z))`, each written from the activation's own formula.
fn activation_second(kind: Activation, z: f64) -> (f64, f64, f64) {
    match kind {
        Activation::Identity => (z, 1.0, 0.0),
        Activation::Tanh => {
            let t = math::tanh(z);
            (t, 1.0 - t * t, -2.0 * t * (1.0 - t * t))
        }
        Activation::Expit => {
            let s = 1.0 / (1.0 + math::exp(-z));
            (s, s * (1.0 - s), s * (1.0 - s) * (1.0 - 2.0 * s))
        }
        Activation::Softplus => {
            let s = 1.0 / (1.0 + math::exp(-z));
            (softplus(z), s, s * (1.0 - s))
        }
        Activation::Relu => panic!("relu is refused by the grammar"),
    }
}

/// `d2t/du2` of output `output`'s transform value `t` (the output is `offset + scale * t`) along
/// input `along`, at the inputs `inputs` in their own units, `u` that input's coordinate `(x -
/// center) / scale`: the value and its first and second derivatives in `u` carried forward
/// through every layer by the chain rule, written out by hand.
pub fn transform_curvature(
    network: &NetworkDeclaration,
    parameters: &BTreeMap<SemanticId, f64>,
    inputs: &[f64],
    output: usize,
    along: usize,
) -> f64 {
    assert_eq!(inputs.len(), network.inputs.len());
    // (value, d/du, d2/du2) of every unit of the current layer.
    let mut layers: Vec<Vec<(f64, f64, f64)>> = vec![network
        .inputs
        .iter()
        .zip(inputs)
        .enumerate()
        .map(|(i, (declared, x))| {
            (
                (x - declared.center) / declared.scale,
                if i == along { 1.0 } else { 0.0 },
                0.0,
            )
        })
        .collect()];
    for layer in &network.layers {
        let previous = layers.last().unwrap().clone();
        let fan_in = previous.len();
        let mut next = Vec::with_capacity(layer.width);
        for j in 0..layer.width {
            let mut z = (
                layer.bias.get(j).map_or(0.0, |b| read(b, parameters)),
                0.0,
                0.0,
            );
            for (k, x) in previous.iter().enumerate() {
                let w = read(&layer.weights[j * fan_in + k], parameters);
                z = (z.0 + w * x.0, z.1 + w * x.1, z.2 + w * x.2);
            }
            let (h, d1, d2) = activation_second(layer.activation, z.0);
            next.push((h, d1 * z.1, d2 * z.1 * z.1 + d1 * z.2));
        }
        if let Some(from) = layer.skip_from {
            for (unit, skip) in next.iter_mut().zip(&layers[from]) {
                *unit = (unit.0 + skip.0, unit.1 + skip.1, unit.2 + skip.2);
            }
        }
        layers.push(next);
    }
    let raw = layers.last().unwrap()[output];
    match network.outputs[output].transform {
        OutputTransform::Identity => raw.2,
        OutputTransform::Positive => {
            let s = 1.0 / (1.0 + math::exp(-raw.0));
            s * (1.0 - s) * raw.1 * raw.1 + s * raw.2
        }
    }
}

/// One line of [`network_roughness`]: input `input` from `from` to `to` in its unit on `points`
/// nodes, every other input at `at[i]` (its unit) or, where `None`, its center.
#[derive(Debug, Clone, PartialEq)]
pub struct RoughnessLine {
    pub input: usize,
    pub from: f64,
    pub to: f64,
    pub points: usize,
    pub at: Vec<Option<f64>>,
}

/// `(1 / (2 tau^2)) sum_lines int (d2t/du2)^2 du` by composite Simpson in `u`, plus `sum_i
/// (w_i^2 / (2 sd^2) + ln(sd sqrt(2 pi)))` over the free weights when `weight_sd` is given.
pub fn network_roughness(
    network: &NetworkDeclaration,
    parameters: &BTreeMap<SemanticId, f64>,
    free: &[SemanticId],
    output: usize,
    lines: &[RoughnessLine],
    tau: f64,
    weight_sd: Option<f64>,
) -> f64 {
    let mut integral = 0.0;
    for line in lines {
        let declared = &network.inputs[line.input];
        let width = (line.to - line.from).abs() / declared.scale.abs();
        let step = width / (line.points - 1) as f64;
        let mut sum = 0.0;
        for k in 0..line.points {
            let x = line.from + (line.to - line.from) * k as f64 / (line.points - 1) as f64;
            let inputs: Vec<f64> = (0..network.inputs.len())
                .map(|i| {
                    if i == line.input {
                        x
                    } else {
                        line.at[i].unwrap_or(network.inputs[i].center)
                    }
                })
                .collect();
            let c = transform_curvature(network, parameters, &inputs, output, line.input);
            let simpson = if k == 0 || k + 1 == line.points {
                1.0
            } else if k % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += simpson * c * c;
        }
        integral += sum * step / 3.0;
    }
    let mut value = integral / (2.0 * tau * tau);
    if let Some(sd) = weight_sd {
        for id in free {
            let w = parameters[id];
            value += w * w / (2.0 * sd * sd) + math::ln(sd * (2.0 * std::f64::consts::PI).sqrt());
        }
    }
    value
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
