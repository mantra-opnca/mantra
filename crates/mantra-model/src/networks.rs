//! Declarative feed-forward networks (issue #56, `docs/neural-networks.md`).
//!
//! A network is part of the model: a `networks` entry names its ordered inputs (each with a unit
//! and an explicit affine scaling to a dimensionless coordinate), its dense layers (width,
//! activation, weights and bias in a documented order, an optional identity skip), and its
//! outputs (a transform and an affine map back to a declared unit). Every weight or bias slot is
//! either an ordinary structural, real-domain, dimensionless population parameter (so sharing is
//! one parameter named in two slots, holding is the ordinary held-parameter request, and a
//! population prior is the L2 penalty) or a declared constant (a frozen weight, a scientific claim
//! of the package). A model reads one output through `{"op": "network", "network": ..., "inputs":
//! [...], "output": ...}`; a scalar slot never consumes a vector.
//!
//! **Weight order.** Layer `l` maps the `fan_in` values before it to its `width` units:
//! `z_j = sum_k weights[j * fan_in + k] * x_k + bias[j]` (row-major, one row per unit), then
//! `h_j = activation(z_j)`, plus `h'_j` of the layer named by `skip_from` when one is declared.
//! The first layer's `x` are the input coordinates `(input - center) / scale`; the last layer's
//! `h` are the raw outputs, mapped to `offset + scale * transform(h)` in the output's unit.
//!
//! **Compilation.** Before any other pass, every distinct call (one network, one list of input
//! expressions) is lowered into synthetic individual-parameter definitions, one per input
//! coordinate, unit and output ([`lower_networks`]), and the call itself into a read of its output
//! definition. Every evaluator, derivative order, `generic_ode` tape and kernel then sees only the
//! grammar's ordinary scalar operations, memoized per definition, so a network's derivatives are
//! exact wherever the carrier's are; the units are checked through declared-unit constants
//! (`center`, `scale`, `offset`, output scale). The plan keeps what the lowering produced
//! ([`CompiledNetwork`]); the package keeps the authored, compact network.
//!
//! **Activations.** `identity`, `tanh`, `expit` and `softplus`, the last as `log1p(exp(z))`,
//! which keeps its digits and its sign for very negative `z` (where `ln(1 + e^z)` rounds to zero);
//! the `positive` output transform is the same. `relu` is refused everywhere, simulation included,
//! since no derivative path declares its kink convention; `dropout` and `batch_norm` layers are
//! stochastic or stateful and are refused in a deterministic model.

use std::collections::{BTreeMap, BTreeSet};

use mantra_types::math;
use mantra_types::units::engine;
use mantra_types::{MantraError, Result, SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::{Expression, ParameterDomain, ParameterRole, PopulationParameter, ScientificModel};

/// The grammar's wire name of a network call.
pub const NETWORK_OP: &str = "network";

/// One declared network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkDeclaration {
    pub id: SemanticId,
    /// The ordered inputs a call binds positionally.
    pub inputs: Vec<NetworkInput>,
    /// The layers in order; the last one's width is the number of outputs. One layer with an
    /// identity activation is a linear map (zero hidden layers).
    pub layers: Vec<NetworkLayer>,
    /// One entry per unit of the last layer, in order.
    pub outputs: Vec<NetworkOutput>,
    /// How the parameter weights' initial values were drawn, if they were drawn by the recipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initialization: Option<NetworkInitialization>,
}

/// One network input: the network reads `(value - center) / scale`, a dimensionless coordinate;
/// `center` and `scale` are in `unit`, which the bound expression must have.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkInput {
    pub id: SemanticId,
    pub unit: Unit,
    pub center: f64,
    pub scale: f64,
}

/// A layer's kind. Only `dense` executes; the others are named so a model that declares one is
/// refused by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    Dense,
    Dropout,
    BatchNorm,
}

/// A layer's activation. `relu` is named so a model that declares one is refused by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    Identity,
    Tanh,
    Softplus,
    Expit,
    Relu,
}

/// One dense layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkLayer {
    pub kind: LayerKind,
    pub width: usize,
    pub activation: Activation,
    /// `width * fan_in` slots, row-major: unit `j`'s weight on input `k` is `j * fan_in + k`.
    pub weights: Vec<WeightSlot>,
    /// `width` slots, or none for a layer without bias.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bias: Vec<WeightSlot>,
    /// An identity skip added after the activation: `0` is the input coordinates, `l` the output
    /// of layer `l` (1-based, an earlier layer), of the same width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_from: Option<usize>,
}

/// A weight or bias slot: a population parameter, or a declared constant (a frozen weight).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum WeightSlot {
    Parameter(SemanticId),
    Constant(f64),
}

/// How a raw output is transformed before its affine map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutputTransform {
    Identity,
    /// `ln(1 + exp(h))` in the form that does not overflow, positive for every `h` above about
    /// `-745`, where it is below `f64`'s range. With
    /// `offset >= 0` and `scale > 0` (both required) the output is positive.
    Positive,
}

/// One network output: `offset + scale * transform(h)`, in `unit` (`offset` and `scale` are in
/// it).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkOutput {
    pub id: SemanticId,
    pub unit: Unit,
    pub transform: OutputTransform,
    #[serde(default)]
    pub offset: f64,
    pub scale: f64,
}

/// A recorded initialization recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InitializationMethod {
    /// `U(-a, a)`, `a = sqrt(6 / (fan_in + fan_out))` (Glorot and Bengio 2010), each draw
    /// `a * (2 u - 1)`. A uniform `u` is `((w >> 11) + 0.5) / 2^53` for each little-endian 64-bit
    /// word `w` of `SHA-256(key || counter)`, four per block, with
    /// `key = "MANTRA_NETWORK_INIT_V1\0" || seed || len(network id) || network id || layer`
    /// (integers as little-endian `u64`, the counter from 0).
    GlorotUniform,
    /// `N(0, 2 / (fan_in + fan_out))` (Glorot and Bengio 2010), each draw
    /// `sqrt(2 / (fan_in + fan_out)) * (sqrt(-2 ln u1) * cos(2 pi u2))` from two uniforms, in
    /// that association, so the recipe is reproducible to the bit.
    GlorotNormal,
}

/// The recipe a network's parameter weights were drawn from: the method, the seed, and the
/// SHA-256 of the drawn values ([`initial_values`]), which a fit's later estimates never change.
/// Biases are drawn as zero.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkInitialization {
    pub method: InitializationMethod,
    pub seed: u64,
    /// A factor on the output layer's draws (issue #103), so a network can start as a small
    /// correction to the model around it while its hidden units keep the method's scale (the
    /// output layer drawn at the method's scale starts a network as a random function of order
    /// one). Finite and non-negative; absent is 1, and keeps a package's bytes and hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_gain: Option<f64>,
    pub digest: String,
}

/// A call: one network, its inputs in declaration order, one named output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkCall {
    pub network: SemanticId,
    pub inputs: Vec<Expression>,
    pub output: SemanticId,
}

impl NetworkCall {
    /// Every child expression, in input order.
    pub fn children(&self) -> impl Iterator<Item = &Expression> {
        self.inputs.iter()
    }

    /// A copy with `f` applied to every input.
    pub fn try_map(&self, f: impl FnMut(&Expression) -> Result<Expression>) -> Result<Self> {
        Ok(Self {
            inputs: self.inputs.iter().map(f).collect::<Result<_>>()?,
            ..self.clone()
        })
    }
}

/// What the lowering produced for one network: its weight slots in the documented order and its
/// distinct calls, each with the synthetic definitions its outputs are read through.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledNetwork {
    pub id: SemanticId,
    /// Per layer, the weight slots then the bias slots, in the documented order.
    pub layers: Vec<NetworkLayer>,
    /// The distinct free parameters the network reads, in first-slot order.
    pub parameters: Vec<SemanticId>,
    pub calls: Vec<CompiledNetworkCall>,
}

/// One distinct call of a network.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledNetworkCall {
    /// The definitions of the input coordinates, in input order.
    pub coordinates: Vec<SemanticId>,
    /// The definitions of each layer's units, layer by layer.
    pub units: Vec<Vec<SemanticId>>,
    /// The output definitions, in output order.
    pub outputs: Vec<SemanticId>,
}

fn invalid(network: &SemanticId, message: impl std::fmt::Display) -> MantraError {
    MantraError::Validation(format!("network `{}`: {message}", network.0))
}

fn is_dimensionless(unit: &Unit) -> bool {
    engine()
        .signature(&unit.symbol)
        .map(|signature| signature.is_dimensionless() && signature.scale() == 1.0)
        .unwrap_or(false)
}

impl NetworkDeclaration {
    /// Shape, activation, slot and recipe rules against the model's parameters.
    pub fn validate(&self, parameters: &[PopulationParameter]) -> Result<()> {
        let id = &self.id;
        if self.inputs.is_empty() {
            return Err(invalid(id, "declares no inputs"));
        }
        let mut seen = BTreeSet::new();
        for input in &self.inputs {
            if !seen.insert(&input.id) {
                return Err(invalid(
                    id,
                    format!("input `{}` is declared twice", input.id.0),
                ));
            }
            if !input.center.is_finite() || !input.scale.is_finite() || input.scale == 0.0 {
                return Err(invalid(
                    id,
                    format!(
                        "input `{}` needs a finite center and a finite, nonzero scale",
                        input.id.0
                    ),
                ));
            }
            engine()
                .signature(&input.unit.symbol)
                .map_err(|error| invalid(id, format!("input `{}` unit: {error}", input.id.0)))?;
        }
        if self.layers.is_empty() {
            return Err(invalid(id, "declares no layers"));
        }
        let by_id: BTreeMap<&SemanticId, &PopulationParameter> =
            parameters.iter().map(|p| (&p.id, p)).collect();
        let mut widths = vec![self.inputs.len()];
        for (index, layer) in self.layers.iter().enumerate() {
            let number = index + 1;
            match layer.kind {
                LayerKind::Dense => {}
                LayerKind::Dropout | LayerKind::BatchNorm => {
                    return Err(MantraError::Unsupported(format!(
                        "network `{}` layer {number}: a `{}` layer is stochastic or stateful and \
has no meaning in a deterministic likelihood or ODE right-hand side (issue #56)",
                        id.0,
                        if layer.kind == LayerKind::Dropout {
                            "dropout"
                        } else {
                            "batch_norm"
                        }
                    )));
                }
            }
            if layer.activation == Activation::Relu {
                return Err(MantraError::Unsupported(format!(
                    "network `{}` layer {number}: `relu` is refused, since no MANTRA derivative \
path declares a convention for its kink (issue #56)",
                    id.0
                )));
            }
            if layer.width == 0 {
                return Err(invalid(id, format!("layer {number} has width 0")));
            }
            let fan_in = *widths.last().expect("inputs are the first width");
            if layer.weights.len() != layer.width * fan_in {
                return Err(invalid(
                    id,
                    format!(
                        "layer {number} needs width * fan_in = {} * {fan_in} = {} weights, got {}",
                        layer.width,
                        layer.width * fan_in,
                        layer.weights.len()
                    ),
                ));
            }
            if !layer.bias.is_empty() && layer.bias.len() != layer.width {
                return Err(invalid(
                    id,
                    format!(
                        "layer {number} needs {} bias slots or none, got {}",
                        layer.width,
                        layer.bias.len()
                    ),
                ));
            }
            if let Some(from) = layer.skip_from {
                if from > index {
                    return Err(invalid(
                        id,
                        format!(
                            "layer {number} skips from {from}, which is not before it (0 is the \
inputs, l the output of layer l)"
                        ),
                    ));
                }
                if widths[from] != layer.width {
                    return Err(invalid(
                        id,
                        format!(
                            "layer {number} has width {} and skips from a value of width {}; an \
identity skip needs equal widths",
                            layer.width, widths[from]
                        ),
                    ));
                }
            }
            for slot in layer.weights.iter().chain(&layer.bias) {
                match slot {
                    WeightSlot::Constant(value) if !value.is_finite() => {
                        return Err(invalid(
                            id,
                            format!("layer {number} has a non-finite constant slot"),
                        ));
                    }
                    WeightSlot::Constant(_) => {}
                    WeightSlot::Parameter(name) => {
                        let parameter = by_id.get(name).ok_or_else(|| {
                            invalid(
                                id,
                                format!("layer {number} names unknown parameter `{}`", name.0),
                            )
                        })?;
                        if parameter.role != ParameterRole::Structural
                            || parameter.domain != ParameterDomain::Real
                            || !is_dimensionless(&parameter.unit)
                        {
                            return Err(invalid(
                                id,
                                format!(
                                    "weight parameter `{}` must be structural, on the real domain \
and dimensionless",
                                    name.0
                                ),
                            ));
                        }
                    }
                }
            }
            widths.push(layer.width);
        }
        let last = *widths.last().expect("at least one layer");
        if self.outputs.len() != last {
            return Err(invalid(
                id,
                format!(
                    "the last layer has width {last}, so {last} outputs are needed, got {}",
                    self.outputs.len()
                ),
            ));
        }
        let mut seen = BTreeSet::new();
        for output in &self.outputs {
            if !seen.insert(&output.id) {
                return Err(invalid(
                    id,
                    format!("output `{}` is declared twice", output.id.0),
                ));
            }
            if !output.offset.is_finite() || !output.scale.is_finite() || output.scale == 0.0 {
                return Err(invalid(
                    id,
                    format!(
                        "output `{}` needs a finite offset and a finite, nonzero scale",
                        output.id.0
                    ),
                ));
            }
            if output.transform == OutputTransform::Positive
                && (output.offset < 0.0 || output.scale <= 0.0)
            {
                return Err(invalid(
                    id,
                    format!(
                        "output `{}` is `positive`, which needs offset >= 0 and scale > 0",
                        output.id.0
                    ),
                ));
            }
            engine()
                .signature(&output.unit.symbol)
                .map_err(|error| invalid(id, format!("output `{}` unit: {error}", output.id.0)))?;
        }
        if let Some(recipe) = &self.initialization {
            if let Some(gain) = recipe.output_gain {
                if !(gain.is_finite() && gain >= 0.0) {
                    return Err(invalid(
                        id,
                        format!("the initialization's output_gain {gain} is not finite and non-negative"),
                    ));
                }
            }
            let digest = initial_values_digest(&initial_values(
                self,
                recipe.method,
                recipe.seed,
                recipe.output_gain,
            ));
            if digest != recipe.digest {
                return Err(invalid(
                    id,
                    format!(
                        "the recorded initialization digest {} is not the digest {digest} of the \
values `{:?}` with seed {} draws",
                        recipe.digest, recipe.method, recipe.seed
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The width of each value a layer can read: the inputs, then each layer's output.
    pub fn widths(&self) -> Vec<usize> {
        std::iter::once(self.inputs.len())
            .chain(self.layers.iter().map(|layer| layer.width))
            .collect()
    }

    /// The distinct parameters the slots name, in first-slot order.
    pub fn parameters(&self) -> Vec<SemanticId> {
        let mut seen = BTreeSet::new();
        let mut ordered = Vec::new();
        for layer in &self.layers {
            for slot in layer.weights.iter().chain(&layer.bias) {
                if let WeightSlot::Parameter(id) = slot {
                    if seen.insert(id.clone()) {
                        ordered.push(id.clone());
                    }
                }
            }
        }
        ordered
    }
}

/// One drawn initial value: the layer (0-based), whether it is a bias, its slot index, and the
/// value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InitialValue {
    pub layer: usize,
    pub bias: bool,
    pub slot: usize,
    pub value: f64,
}

/// A stream of uniforms on `(0, 1)` from SHA-256 in counter mode, keyed by
/// `(seed, network, layer)`: each block gives four 53-bit uniforms.
struct UniformStream {
    key: Vec<u8>,
    counter: u64,
    buffer: Vec<f64>,
}

impl UniformStream {
    fn new(seed: u64, network: &SemanticId, layer: usize) -> Self {
        let mut key = b"MANTRA_NETWORK_INIT_V1\0".to_vec();
        key.extend_from_slice(&seed.to_le_bytes());
        key.extend_from_slice(&(network.0.len() as u64).to_le_bytes());
        key.extend_from_slice(network.0.as_bytes());
        key.extend_from_slice(&(layer as u64).to_le_bytes());
        Self {
            key,
            counter: 0,
            buffer: Vec::new(),
        }
    }

    fn next(&mut self) -> f64 {
        if self.buffer.is_empty() {
            let mut hasher = Sha256::new();
            hasher.update(&self.key);
            hasher.update(self.counter.to_le_bytes());
            self.counter += 1;
            let block = hasher.finalize();
            // Reversed so `pop` yields the block's words in order.
            for word in block.as_chunks::<8>().0.iter().rev() {
                let bits = u64::from_le_bytes(*word);
                self.buffer
                    .push(((bits >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64));
            }
        }
        self.buffer.pop().expect("a refilled buffer")
    }
}

/// The recipe's draw for every parameter weight slot of `network`, in the documented order: a
/// constant slot is not drawn and a bias is zero. A shared parameter takes its first slot's draw.
/// The output layer's draws are multiplied by `output_gain` where one is given.
pub fn initial_values(
    network: &NetworkDeclaration,
    method: InitializationMethod,
    seed: u64,
    output_gain: Option<f64>,
) -> Vec<InitialValue> {
    let output_layer = network.layers.len().saturating_sub(1);
    let widths = network.widths();
    let mut values = Vec::new();
    for (index, layer) in network.layers.iter().enumerate() {
        let (fan_in, fan_out) = (widths[index] as f64, layer.width as f64);
        let mut stream = UniformStream::new(seed, &network.id, index);
        for (slot, weight) in layer.weights.iter().enumerate() {
            if matches!(weight, WeightSlot::Constant(_)) {
                continue;
            }
            let value = match method {
                InitializationMethod::GlorotUniform => {
                    let a = (6.0 / (fan_in + fan_out)).sqrt();
                    a * (2.0 * stream.next() - 1.0)
                }
                InitializationMethod::GlorotNormal => {
                    // Box-Muller, one normal per pair of uniforms, so a slot's draw does not
                    // depend on whether a later slot is drawn.
                    let (u1, u2) = (stream.next(), stream.next());
                    let normal =
                        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2);
                    (2.0 / (fan_in + fan_out)).sqrt() * normal
                }
            };
            let value = match output_gain {
                Some(gain) if index == output_layer => gain * value,
                _ => value,
            };
            values.push(InitialValue {
                layer: index,
                bias: false,
                slot,
                value,
            });
        }
        for (slot, weight) in layer.bias.iter().enumerate() {
            if matches!(weight, WeightSlot::Parameter(_)) {
                values.push(InitialValue {
                    layer: index,
                    bias: true,
                    slot,
                    value: 0.0,
                });
            }
        }
    }
    values
}

/// The SHA-256 of drawn values, over their positions and bits.
pub fn initial_values_digest(values: &[InitialValue]) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update((value.layer as u64).to_le_bytes());
        hasher.update([u8::from(value.bias)]);
        hasher.update((value.slot as u64).to_le_bytes());
        hasher.update(value.value.to_bits().to_le_bytes());
    }
    format!("sha256:{:x}", hasher.finalize())
}

/// The synthetic definition prefix of a network.
fn prefix(network: &SemanticId) -> String {
    format!("__network::{}", network.0)
}

/// Whether an id names one of the lowering's synthetic definitions.
pub fn is_synthetic(id: &SemanticId) -> bool {
    id.0.starts_with("__network::")
}

/// Whether `model` declares a network or reads one.
pub(crate) fn has_networks(model: &ScientificModel) -> Result<bool> {
    if !model.networks.is_empty() {
        return Ok(true);
    }
    let value = serde_json::to_value(model)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    Ok(contains_call(&value))
}

fn contains_call(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.get("op").and_then(Value::as_str) == Some(NETWORK_OP)
                || map.values().any(contains_call)
        }
        Value::Array(items) => items.iter().any(contains_call),
        _ => false,
    }
}

struct Lowering<'a> {
    networks: BTreeMap<&'a SemanticId, &'a NetworkDeclaration>,
    /// Per network, the canonical text of each distinct call's lowered inputs, in first-call order.
    calls: BTreeMap<SemanticId, Vec<(String, Vec<Value>)>>,
}

/// The leaves that exist only inside a likelihood expression.
const LIKELIHOOD_LEAVES: &[&str] = &[
    "prediction",
    "observation",
    "lloq",
    "uloq",
    "lag",
    "has_lag",
    "dt",
    "summary",
    "has_summary",
    "record_value",
    "has_record_value",
];

fn reads_likelihood_leaf(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.get("op")
                .and_then(Value::as_str)
                .is_some_and(|op| LIKELIHOOD_LEAVES.contains(&op))
                || map.values().any(reads_likelihood_leaf)
        }
        Value::Array(items) => items.iter().any(reads_likelihood_leaf),
        _ => false,
    }
}

fn reads_state(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.get("op").and_then(Value::as_str) == Some("state") || map.values().any(reads_state)
        }
        Value::Array(items) => items.iter().any(reads_state),
        _ => false,
    }
}

impl Lowering<'_> {
    /// `in_derivatives` is whether `value` lies inside a `generic_ode` component's `derivatives`
    /// (the only object with that field), the one place a call may read the state.
    fn lower(&mut self, value: &mut Value, in_derivatives: bool) -> Result<()> {
        match value {
            Value::Object(map) if map.get("op").and_then(Value::as_str) == Some(NETWORK_OP) => {
                let mut fields = map.clone();
                fields.remove("op");
                let call: NetworkCall =
                    serde_json::from_value(Value::Object(fields)).map_err(|error| {
                        MantraError::Validation(format!("malformed network call: {error}"))
                    })?;
                let network = *self.networks.get(&call.network).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "a network call names `{}`, which the model does not declare",
                        call.network.0
                    ))
                })?;
                if call.inputs.len() != network.inputs.len() {
                    return Err(invalid(
                        &network.id,
                        format!(
                            "a call binds {} inputs, the network declares {}",
                            call.inputs.len(),
                            network.inputs.len()
                        ),
                    ));
                }
                let output = network
                    .outputs
                    .iter()
                    .position(|o| o.id == call.output)
                    .ok_or_else(|| {
                        invalid(
                            &network.id,
                            format!(
                                "a call reads output `{}`, which it does not declare",
                                call.output.0
                            ),
                        )
                    })?;
                let mut inputs = Vec::with_capacity(call.inputs.len());
                for input in &call.inputs {
                    let mut lowered = serde_json::to_value(input)
                        .map_err(|error| MantraError::Serialization(error.to_string()))?;
                    self.lower(&mut lowered, in_derivatives)?;
                    inputs.push(lowered);
                }
                if inputs.iter().any(reads_likelihood_leaf) {
                    return Err(MantraError::Unsupported(format!(
                        "network `{}`: a call's inputs may not read a likelihood leaf (the \
prediction, the observation, its limits, its lag or a summary statistic): a network is evaluated \
once per subject or inside the dynamics, never per record (issue #56)",
                        network.id.0
                    )));
                }
                if !in_derivatives && inputs.iter().any(reads_state) {
                    return Err(MantraError::Unsupported(format!(
                        "network `{}`: a call whose inputs read the state is accepted only in a \
generic_ode component's derivatives (issue #56)",
                        network.id.0
                    )));
                }
                let key = serde_json_canonicalizer::to_string(&inputs)
                    .map_err(|error| MantraError::Serialization(error.to_string()))?;
                let calls = self.calls.entry(network.id.clone()).or_default();
                let index = match calls.iter().position(|(k, _)| *k == key) {
                    Some(index) => index,
                    None => {
                        calls.push((key, inputs));
                        calls.len() - 1
                    }
                };
                *value = json!({
                    "op": "individual",
                    "id": output_id(&network.id, index, &network.outputs[output].id).0,
                });
                Ok(())
            }
            Value::Object(map) => map.iter_mut().try_for_each(|(key, v)| {
                self.lower(
                    v,
                    in_derivatives || key == "derivatives" || key == "reactions",
                )
            }),
            Value::Array(items) => items
                .iter_mut()
                .try_for_each(|v| self.lower(v, in_derivatives)),
            _ => Ok(()),
        }
    }
}

fn output_id(network: &SemanticId, call: usize, output: &SemanticId) -> SemanticId {
    SemanticId(format!("{}::{call}::output::{}", prefix(network), output.0))
}

fn individual(id: &str) -> Value {
    json!({"op": "individual", "id": id})
}

fn definition(id: &str, unit: &Unit, expression: Value) -> Value {
    json!({"id": id, "unit": unit, "expression": expression})
}

fn slot_value(slot: &WeightSlot) -> Value {
    match slot {
        WeightSlot::Parameter(id) => json!({"op": "fixed", "id": id.0}),
        WeightSlot::Constant(value) => json!({"op": "constant", "value": value}),
    }
}

fn activate(activation: Activation, z: Value) -> Value {
    match activation {
        Activation::Identity => z,
        Activation::Tanh => json!({"op": "tanh", "arg": z}),
        Activation::Expit => json!({"op": "expit", "arg": z}),
        Activation::Softplus => json!({"op": "log1p", "arg": {"op": "exp", "arg": z}}),
        Activation::Relu => unreachable!("relu is refused by validation"),
    }
}

fn sum(mut terms: Vec<Value>) -> Value {
    if terms.len() == 1 {
        terms.pop().expect("one term")
    } else {
        json!({"op": "add", "args": terms})
    }
}

/// The synthetic definitions of one network: its declared-unit constants, then each call's input
/// coordinates, units and outputs.
#[allow(clippy::needless_range_loop)] // unit `j` indexes its weight row, bias and skip alike
fn network_definitions(
    network: &NetworkDeclaration,
    calls: &[(String, Vec<Value>)],
) -> (Vec<Value>, Vec<CompiledNetworkCall>) {
    let base = prefix(&network.id);
    let one = Unit { symbol: "1".into() };
    let mut definitions = Vec::new();
    for input in &network.inputs {
        for (name, value) in [("center", input.center), ("scale", input.scale)] {
            definitions.push(definition(
                &format!("{base}::input::{}::{name}", input.id.0),
                &input.unit,
                json!({"op": "constant", "value": value}),
            ));
        }
    }
    for output in &network.outputs {
        for (name, value) in [("offset", output.offset), ("scale", output.scale)] {
            definitions.push(definition(
                &format!("{base}::output::{}::{name}", output.id.0),
                &output.unit,
                json!({"op": "constant", "value": value}),
            ));
        }
    }
    let mut compiled = Vec::with_capacity(calls.len());
    for (call, (_, inputs)) in calls.iter().enumerate() {
        let mut coordinates = Vec::with_capacity(network.inputs.len());
        for (input, argument) in network.inputs.iter().zip(inputs) {
            let id = format!("{base}::{call}::x::{}", input.id.0);
            let center = individual(&format!("{base}::input::{}::center", input.id.0));
            let scale = individual(&format!("{base}::input::{}::scale", input.id.0));
            definitions.push(definition(
                &id,
                &one,
                json!({
                    "op": "divide",
                    "numerator": {"op": "subtract", "left": argument, "right": center},
                    "denominator": scale,
                }),
            ));
            coordinates.push(SemanticId(id));
        }
        // The values each layer can read: the coordinates, then each layer's units.
        let mut values: Vec<Vec<SemanticId>> = vec![coordinates.clone()];
        for (index, layer) in network.layers.iter().enumerate() {
            let previous = values[index].clone();
            let fan_in = previous.len();
            let mut units = Vec::with_capacity(layer.width);
            for j in 0..layer.width {
                let mut terms: Vec<Value> = (0..fan_in)
                    .map(|k| {
                        json!({
                            "op": "multiply",
                            "args": [slot_value(&layer.weights[j * fan_in + k]), individual(&previous[k].0)],
                        })
                    })
                    .collect();
                if let Some(bias) = layer.bias.get(j) {
                    terms.push(slot_value(bias));
                }
                let mut expression = activate(layer.activation, sum(terms));
                if let Some(from) = layer.skip_from {
                    expression = json!({
                        "op": "add",
                        "args": [expression, individual(&values[from][j].0)],
                    });
                }
                let id = format!("{base}::{call}::h::{}::{j}", index + 1);
                definitions.push(definition(&id, &one, expression));
                units.push(SemanticId(id));
            }
            values.push(units);
        }
        let last = values.last().expect("at least one layer").clone();
        let mut outputs = Vec::with_capacity(network.outputs.len());
        for (output, raw) in network.outputs.iter().zip(&last) {
            let transformed = match output.transform {
                OutputTransform::Identity => individual(&raw.0),
                OutputTransform::Positive => {
                    json!({"op": "log1p", "arg": {"op": "exp", "arg": individual(&raw.0)}})
                }
            };
            let id = output_id(&network.id, call, &output.id);
            definitions.push(definition(
                &id.0,
                &output.unit,
                json!({
                    "op": "add",
                    "args": [
                        individual(&format!("{base}::output::{}::offset", output.id.0)),
                        {"op": "multiply", "args": [
                            individual(&format!("{base}::output::{}::scale", output.id.0)),
                            transformed,
                        ]},
                    ],
                }),
            ));
            outputs.push(id);
        }
        compiled.push(CompiledNetworkCall {
            coordinates,
            units: values.into_iter().skip(1).collect(),
            outputs,
        });
    }
    (definitions, compiled)
}

/// `model` with every network call lowered to a read of a synthetic output definition and those
/// definitions appended to its individual parameters, the `networks` section removed; and what the
/// lowering produced, per declared network in declaration order.
pub fn lower_networks(model: &ScientificModel) -> Result<(ScientificModel, Vec<CompiledNetwork>)> {
    let mut seen = BTreeSet::new();
    for network in &model.networks {
        if !seen.insert(&network.id) {
            return Err(MantraError::Validation(format!(
                "network `{}` is declared twice",
                network.id.0
            )));
        }
        network.validate(&model.parameters)?;
    }
    let mut lowering = Lowering {
        networks: model.networks.iter().map(|n| (&n.id, n)).collect(),
        calls: BTreeMap::new(),
    };
    let mut value = serde_json::to_value(model)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    let object = value
        .as_object_mut()
        .expect("a scientific model serializes to an object");
    object.remove("networks");
    lowering.lower(&mut value, false)?;
    let mut appended = Vec::new();
    let mut compiled = Vec::with_capacity(model.networks.len());
    for network in &model.networks {
        let calls = lowering.calls.remove(&network.id).unwrap_or_default();
        let (definitions, compiled_calls) = network_definitions(network, &calls);
        if !calls.is_empty() {
            appended.extend(definitions);
        }
        compiled.push(CompiledNetwork {
            id: network.id.clone(),
            layers: network.layers.clone(),
            parameters: network.parameters(),
            calls: compiled_calls,
        });
    }
    value["individual_parameters"]
        .as_array_mut()
        .expect("a scientific model has individual parameters")
        .extend(appended);
    let lowered = serde_json::from_value(value)
        .map_err(|error| MantraError::Serialization(error.to_string()))?;
    Ok((lowered, compiled))
}

/// The outputs of `network` at the input coordinates `coordinates` (already `(x - center) /
/// scale`, on any carrier), and, per output, its derivative with respect to every slot's value in
/// the documented order (layer by layer, the weights then the bias), each on the same carrier: a
/// forward sweep keeping every layer's values, then one reverse sweep per output. On a carrier of
/// the random effects this is the forward-over-reverse jet of `d y_k / d w` the `network_reverse`
/// gradient contracts (issue #103). `slot_value` reads a slot's current value.
pub fn output_slot_derivatives<T: crate::DualNumber>(
    network: &NetworkDeclaration,
    slot_value: impl Fn(&WeightSlot) -> f64,
    coordinates: &[T],
) -> Result<(Vec<T>, Vec<Vec<T>>)> {
    let values: Vec<f64> = network
        .layers
        .iter()
        .flat_map(|layer| layer.weights.iter().chain(&layer.bias))
        .map(slot_value)
        .collect();
    let (outputs, by_slot, _) =
        output_and_input_derivatives(network, |slot| values[slot], coordinates)?;
    Ok((outputs, by_slot))
}

/// The outputs of `network` at `inputs`, each in its declared unit, by the forward sweep on plain
/// numbers. `slot_value` reads a slot's current value.
pub fn output_values(
    network: &NetworkDeclaration,
    slot_value: impl Fn(&WeightSlot) -> f64,
    inputs: &[f64],
) -> Result<Vec<f64>> {
    if inputs.len() != network.inputs.len() {
        return Err(invalid(&network.id, "values do not match the inputs"));
    }
    let coordinates: Vec<crate::ForwardValue> = network
        .inputs
        .iter()
        .zip(inputs)
        .map(|(input, x)| {
            <crate::ForwardValue as crate::DualNumber>::constant(
                (x - input.center) / input.scale,
                0,
            )
        })
        .collect();
    let values: Vec<f64> = network
        .layers
        .iter()
        .flat_map(|layer| layer.weights.iter().chain(&layer.bias))
        .map(slot_value)
        .collect();
    Ok(network_outputs(network, |slot| values[slot], &coordinates)?
        .iter()
        .map(|output| output.value)
        .collect())
}

/// A weight as the sweeps read it: a number (every likelihood path), or a value on the sweep's
/// own carrier, so a derivative along the weights rides through the same arithmetic (the
/// roughness prior's exact Hessian, issue #103). A number multiplies by `scale`, so every caller
/// that reads numbers computes what it computed before this trait existed, to the bit.
pub(crate) trait SweepWeight<T: crate::DualNumber> {
    /// `w * x`.
    fn times(&self, x: &T) -> T;
    /// `w` on the carrier of width `dimension`.
    fn lifted(&self, dimension: usize) -> T;
}

impl<T: crate::DualNumber> SweepWeight<T> for f64 {
    fn times(&self, x: &T) -> T {
        x.scale(*self)
    }

    fn lifted(&self, dimension: usize) -> T {
        T::constant(*self, dimension)
    }
}

/// A weight held on the sweep's carrier.
struct CarriedWeight<T>(T);

impl<T: crate::DualNumber> SweepWeight<T> for CarriedWeight<T> {
    fn times(&self, x: &T) -> T {
        x.multiply(&self.0)
    }

    fn lifted(&self, _dimension: usize) -> T {
        self.0.clone()
    }
}

/// A forward sweep: every layer's values (`[0]` the coordinates) and each layer's activation
/// derivative at its pre-activations. `weight(s)` reads slot `s` in the documented order.
#[allow(clippy::type_complexity)]
fn forward_sweep<T: crate::DualNumber, W: SweepWeight<T>>(
    network: &NetworkDeclaration,
    weight: &impl Fn(usize) -> W,
    coordinates: &[T],
) -> Result<(Vec<Vec<T>>, Vec<Vec<T>>)> {
    if coordinates.len() != network.inputs.len() {
        return Err(invalid(&network.id, "coordinates do not match the inputs"));
    }
    let dimension = coordinates.first().map_or(0, crate::DualNumber::dimension);
    let one = T::constant(1.0, dimension);
    let mut values: Vec<Vec<T>> = vec![coordinates.to_vec()];
    let mut slopes: Vec<Vec<T>> = Vec::with_capacity(network.layers.len());
    let mut offset = 0usize;
    for layer in &network.layers {
        let previous = values.last().expect("the coordinates");
        let fan_in = previous.len();
        let bias_offset = offset + layer.weights.len();
        let mut outputs = Vec::with_capacity(layer.width);
        let mut slope = Vec::with_capacity(layer.width);
        for j in 0..layer.width {
            let mut z = if layer.bias.is_empty() {
                T::constant(0.0, dimension)
            } else {
                weight(bias_offset + j).lifted(dimension)
            };
            for (k, x) in previous.iter().enumerate() {
                z = z.add_owned(&weight(offset + j * fan_in + k).times(x));
            }
            let (h, d) = match layer.activation {
                Activation::Identity => (z, one.clone()),
                Activation::Tanh => {
                    let t = crate::tanh_dual(z)?;
                    let d = one.subtract(&t.multiply(&t));
                    (t, d)
                }
                Activation::Expit => {
                    let e = crate::expit_dual(z)?;
                    let d = e.multiply(&one.subtract(&e));
                    (e, d)
                }
                Activation::Softplus => {
                    let d = crate::expit_dual(z.clone())?;
                    (crate::log1p_exp_dual(z)?, d)
                }
                Activation::Relu => unreachable!("relu is refused by validation"),
            };
            outputs.push(h);
            slope.push(d);
        }
        if let Some(from) = layer.skip_from {
            for (h, skip) in outputs.iter_mut().zip(&values[from]) {
                *h = h.add(skip);
            }
        }
        offset = bias_offset + layer.bias.len();
        slopes.push(slope);
        values.push(outputs);
    }
    Ok((values, slopes))
}

/// Output `k`'s declared transform of the last layer's unit: its value and its derivative.
fn transformed<T: crate::DualNumber>(declared: &NetworkOutput, raw: &T, one: &T) -> Result<(T, T)> {
    Ok(match declared.transform {
        OutputTransform::Identity => (raw.clone(), one.clone()),
        OutputTransform::Positive => (
            crate::log1p_exp_dual(raw.clone())?,
            crate::expit_dual(raw.clone())?,
        ),
    })
}

/// The outputs of `network` at `coordinates`, by the forward sweep alone. `weight(s)` reads slot
/// `s` in the documented order.
pub(crate) fn network_outputs<T: crate::DualNumber, W: SweepWeight<T>>(
    network: &NetworkDeclaration,
    weight: impl Fn(usize) -> W,
    coordinates: &[T],
) -> Result<Vec<T>> {
    let (values, _) = forward_sweep(network, &weight, coordinates)?;
    let dimension = coordinates.first().map_or(0, crate::DualNumber::dimension);
    let one = T::constant(1.0, dimension);
    let last = values.last().expect("the coordinates");
    network
        .outputs
        .iter()
        .enumerate()
        .map(|(k, declared)| {
            let (value, _) = transformed(declared, &last[k], &one)?;
            Ok(value
                .scale(declared.scale)
                .add_scalar_owned(declared.offset))
        })
        .collect()
}

/// [`output_slot_derivatives`] by slot index, with each output's derivative with respect to each
/// input coordinate as well: `(outputs, [k][slot], [k][input])`, all on the coordinates' carrier.
/// The network forward realization (issue #103, `network_fusion`) reads both on a carrier of the
/// random effects.
#[allow(clippy::type_complexity)]
pub(crate) fn output_and_input_derivatives<T: crate::DualNumber, W: SweepWeight<T>>(
    network: &NetworkDeclaration,
    weight: impl Fn(usize) -> W,
    coordinates: &[T],
) -> Result<(Vec<T>, Vec<Vec<T>>, Vec<Vec<T>>)> {
    let (values, slopes) = forward_sweep(network, &weight, coordinates)?;
    let dimension = coordinates.first().map_or(0, crate::DualNumber::dimension);
    let one = T::constant(1.0, dimension);
    let depth = network.layers.len();
    let offsets: Vec<usize> = network
        .layers
        .iter()
        .scan(0usize, |offset, layer| {
            let start = *offset;
            *offset += layer.weights.len() + layer.bias.len();
            Some(start)
        })
        .collect();
    let mut outputs = Vec::with_capacity(network.outputs.len());
    let mut derivatives = Vec::with_capacity(network.outputs.len());
    let mut by_input = Vec::with_capacity(network.outputs.len());
    for (k, declared) in network.outputs.iter().enumerate() {
        let (value, transform_slope) = transformed(declared, &values[depth][k], &one)?;
        outputs.push(
            value
                .scale(declared.scale)
                .add_scalar_owned(declared.offset),
        );
        let mut seed = vec![T::constant(0.0, dimension); network.outputs.len()];
        seed[k] = transform_slope.scale(declared.scale);
        let (flat, inputs) = reverse_sweep(network, &weight, &values, &slopes, &offsets, seed);
        derivatives.push(flat);
        by_input.push(inputs);
    }
    Ok((outputs, derivatives, by_input))
}

fn reverse_sweep<T: crate::DualNumber, W: SweepWeight<T>>(
    network: &NetworkDeclaration,
    weight: &impl Fn(usize) -> W,
    values: &[Vec<T>],
    slopes: &[Vec<T>],
    offsets: &[usize],
    seed: Vec<T>,
) -> (Vec<T>, Vec<T>) {
    let depth = network.layers.len();
    let dimension = seed[0].dimension();
    let mut adjoint: Vec<Vec<T>> = values
        .iter()
        .map(|v| vec![T::constant(0.0, dimension); v.len()])
        .collect();
    adjoint[depth] = seed;
    let mut by_layer: Vec<Vec<T>> = Vec::with_capacity(depth);
    for (index, layer) in network.layers.iter().enumerate().rev() {
        let fan_in = values[index].len();
        let upstream = adjoint[index + 1].clone();
        if let Some(from) = layer.skip_from {
            for (a, u) in adjoint[from].iter_mut().zip(&upstream) {
                *a = a.add(u);
            }
        }
        let mut slots = vec![T::constant(0.0, dimension); layer.weights.len() + layer.bias.len()];
        for j in 0..layer.width {
            let dz = upstream[j].multiply(&slopes[index][j]);
            for kk in 0..fan_in {
                slots[j * fan_in + kk] = dz.multiply(&values[index][kk]);
                adjoint[index][kk] =
                    adjoint[index][kk].add(&weight(offsets[index] + j * fan_in + kk).times(&dz));
            }
            if !layer.bias.is_empty() {
                slots[layer.weights.len() + j] = dz;
            }
        }
        by_layer.push(slots);
    }
    by_layer.reverse();
    let flat: Vec<T> = by_layer.into_iter().flatten().collect();

    (flat, adjoint.swap_remove(0))
}

/// Value or transpose product for a validated network in normalized input coordinates.
/// Slots are layer weights then biases, in declaration order. Accumulates slot gradients.
pub fn network_action(
    network: &NetworkDeclaration,
    slots: &[f64],
    inputs: &[f64],
    reverse: Option<(&[f64], &mut [f64])>,
) -> Result<Vec<f64>> {
    use crate::{DualNumber, FirstOrderFixed};
    type Scalar = FirstOrderFixed<0>;
    let scalar = |x: f64| Scalar::constant(x, 0);
    let x: Vec<_> = inputs.iter().copied().map(scalar).collect();
    let mut size = 0;
    let offsets: Vec<_> = network
        .layers
        .iter()
        .map(|l| {
            let start = size;
            size += l.weights.len() + l.bias.len();
            start
        })
        .collect();
    if slots.len() != size {
        return Err(invalid(&network.id, "wrong slot count"));
    }
    let weight = |i: usize| slots[i];
    let Some((cot, gradient)) = reverse else {
        return Ok(network_outputs(network, weight, &x)?
            .into_iter()
            .map(|x| x.value)
            .collect());
    };
    if gradient.len() != size || cot.len() != network.outputs.len() {
        return Err(invalid(&network.id, "wrong transpose dimensions"));
    }
    let (values, slopes) = forward_sweep(network, &weight, &x)?;
    let last = values.last().unwrap();
    let seed = network
        .outputs
        .iter()
        .enumerate()
        .map(|(i, out)| {
            let (_, slope) = transformed(out, &last[i], &scalar(1.0))?;
            Ok(slope.scale(out.scale * cot[i]))
        })
        .collect::<Result<Vec<_>>>()?;
    let (dw, dx) = reverse_sweep(network, &weight, &values, &slopes, &offsets, seed);
    for (g, d) in gradient.iter_mut().zip(dw) {
        *g += d.value;
    }
    Ok(dx.into_iter().map(|d| d.value).collect())
}

/// The input coordinates of one node of a curvature line: every input at `coordinates[i]`, the
/// line's input `along` seeded as the one direction of a second-order jet.
fn line_node(coordinates: &[f64], along: usize) -> Vec<crate::SecondOrderFixed<1>> {
    coordinates
        .iter()
        .enumerate()
        .map(|(i, &u)| crate::SecondOrderFixed {
            value: u,
            gradient: [if i == along { 1.0 } else { 0.0 }],
            hessian: [[0.0]],
        })
        .collect()
}

/// Checks a curvature request's indices and coordinates.
fn check_curvature(
    network: &NetworkDeclaration,
    output: usize,
    along: usize,
    coordinates: &[f64],
) -> Result<f64> {
    if output >= network.outputs.len() || along >= network.inputs.len() {
        return Err(invalid(
            &network.id,
            "a curvature names an output or input it does not have",
        ));
    }
    if coordinates.len() != network.inputs.len() {
        return Err(invalid(&network.id, "coordinates do not match the inputs"));
    }
    let scale = network.outputs[output].scale;
    if !(scale.is_finite() && scale != 0.0) {
        return Err(invalid(
            &network.id,
            "an output's scale must be finite and nonzero",
        ));
    }
    Ok(scale)
}

/// The curvature of output `output`'s transform value `t` (the output is `offset + scale * t`)
/// along input coordinate `along` at the input coordinates `coordinates` (already `(x - center) /
/// scale`): `d2t/du2`, and its derivative with respect to every slot's value in the documented
/// order. One forward sweep and one reverse sweep on a second-order jet in `u`, so both are
/// exact. The roughness prior's value and gradient read it (issue #103).
pub fn transform_curvature(
    network: &NetworkDeclaration,
    weight: impl Fn(usize) -> f64,
    output: usize,
    along: usize,
    coordinates: &[f64],
) -> Result<(f64, Vec<f64>)> {
    let scale = check_curvature(network, output, along, coordinates)?;
    let node = line_node(coordinates, along);
    let (outputs, by_slot, _) = output_and_input_derivatives(network, weight, &node)?;
    Ok((
        outputs[output].hessian[0][0] / scale,
        by_slot[output]
            .iter()
            .map(|d| d.hessian[0][0] / scale)
            .collect(),
    ))
}

/// [`transform_curvature`] and its derivative along the slot direction `direction` (one entry
/// per slot): `(d2t/du2, its slot gradient, the direction's derivative of that gradient)`, the
/// last a column of the exact Hessian of `d2t/du2` in the slots, by the same sweeps on a tangent
/// of the jet with every weight carried on it.
#[allow(clippy::type_complexity)]
pub fn transform_curvature_along(
    network: &NetworkDeclaration,
    weight: impl Fn(usize) -> f64,
    direction: &[f64],
    output: usize,
    along: usize,
    coordinates: &[f64],
) -> Result<(f64, Vec<f64>, Vec<f64>)> {
    let scale = check_curvature(network, output, along, coordinates)?;
    let node: Vec<crate::tangent::Tangent<crate::SecondOrderFixed<1>>> =
        line_node(coordinates, along)
            .into_iter()
            .map(crate::tangent::Tangent::fixed)
            .collect();
    let lift = |value: f64| <crate::SecondOrderFixed<1> as crate::DualNumber>::constant(value, 1);
    let carried = |slot: usize| {
        CarriedWeight(crate::tangent::Tangent::new(
            lift(weight(slot)),
            lift(direction.get(slot).copied().unwrap_or(0.0)),
        ))
    };
    let (outputs, by_slot, _) = output_and_input_derivatives(network, carried, &node)?;
    Ok((
        outputs[output].value.hessian[0][0] / scale,
        by_slot[output]
            .iter()
            .map(|d| d.value.hessian[0][0] / scale)
            .collect(),
        by_slot[output]
            .iter()
            .map(|d| d.tangent.hessian[0][0] / scale)
            .collect(),
    ))
}

/// Why a plan's networks cannot take the `network_reverse` gradient (issue #103), by name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotReducible(pub String);

/// A plan's networks with their weights folded to constants at their current values and a
/// zero-valued real parameter `delta` added to every call output (issue #103): the plan the
/// `network_reverse` gradient differentiates, whose carrier holds the outputs' perturbations
/// instead of the weights.
#[derive(Debug, Clone)]
pub struct NetworkReduction {
    pub plan: crate::ExecutableModelPlan,
    /// Per free fixed coordinate of the original plan, its index among the reduced plan's, or
    /// `None` for a network weight.
    pub kept: Vec<Option<usize>>,
    pub calls: Vec<ReducedCall>,
}

/// One distinct call in a [`NetworkReduction`].
#[derive(Debug, Clone)]
pub struct ReducedCall {
    /// Index into the plan's `networks` (and the model's declarations).
    pub network: usize,
    /// The input-coordinate definitions, in input order.
    pub coordinates: Vec<SemanticId>,
    /// Per output, the index of its `delta` among the reduced plan's free fixed coordinates.
    pub deltas: Vec<usize>,
    /// Per slot in the documented order, the index of its parameter among the original plan's
    /// free fixed coordinates; `None` for a constant or held slot.
    pub slots: Vec<Option<usize>>,
}

fn delta_id(network: &SemanticId, call: usize, output: &SemanticId) -> SemanticId {
    SemanticId(format!("{}::{call}::delta::{}", prefix(network), output.0))
}

fn fixed_reads(value: &Value, out: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            if map.get("op").and_then(Value::as_str) == Some("fixed") {
                if let Some(id) = map.get("id").and_then(Value::as_str) {
                    out.insert(id.to_string());
                }
            }
            map.values().for_each(|v| fixed_reads(v, out));
        }
        Value::Array(items) => items.iter().for_each(|v| fixed_reads(v, out)),
        _ => {}
    }
}

fn substitute_weights(value: &mut Value, constants: &BTreeMap<String, f64>) {
    match value {
        Value::Object(map) => {
            let weight = (map.get("op").and_then(Value::as_str) == Some("fixed"))
                .then(|| map.get("id").and_then(Value::as_str))
                .flatten()
                .and_then(|id| constants.get(id).copied());
            if let Some(constant) = weight {
                *value = json!({"op": "constant", "value": constant});
            } else {
                map.values_mut()
                    .for_each(|v| substitute_weights(v, constants));
            }
        }
        Value::Array(items) => items
            .iter_mut()
            .for_each(|v| substitute_weights(v, constants)),
        _ => {}
    }
}

impl crate::ExecutableModelPlan {
    /// Whether any network slot names a parameter. A plan whose networks are all constants
    /// (issue #447) has no weight to differentiate by: it takes the routes of a plan without
    /// networks.
    pub fn has_network_weights(&self) -> bool {
        self.networks
            .iter()
            .any(|network| !network.parameters.is_empty())
    }

    /// The [`NetworkReduction`] of this plan at its current values, or why it has none (issue
    /// #103). It exists for a single-level plan whose every network call is evaluated once per
    /// subject (its inputs read no state, no time and no series), whose weights are read by
    /// network slots only and by no parameter relation, and which reads no `omega`/`sigma` leaf
    /// and declares no mixture.
    pub fn network_reduction(&self) -> Result<std::result::Result<NetworkReduction, NotReducible>> {
        let no = |why: &str| Ok(Err(NotReducible(why.to_string())));
        if self.model.networks.is_empty() {
            return no("the model declares no network");
        }
        if !self.has_network_weights() {
            return no("every network slot is a constant");
        }
        if self.population_mixture.is_some() {
            return no("a population mixture");
        }
        if self.occasion_block.is_some()
            || self.period_block.is_some()
            || !self.group_chain.is_empty()
        {
            return no("an occasion-, period- or group-level random effect");
        }
        if !self.omega_leaf_values.is_empty() || !self.sigma_leaf_reads.is_empty() {
            return no("an `omega` or `sigma` leaf read");
        }
        let weights: BTreeSet<String> = self
            .model
            .networks
            .iter()
            .flat_map(NetworkDeclaration::parameters)
            .map(|id| id.0)
            .collect();
        if self.model.parameter_relations.iter().any(|relation| {
            serde_json::to_value(relation)
                .map(|v| {
                    let mut ids = BTreeSet::new();
                    collect_strings(&v, &mut ids);
                    ids.iter().any(|id| weights.contains(id))
                })
                .unwrap_or(true)
        }) {
            return no("a parameter relation naming a network weight");
        }
        let mut outside = serde_json::to_value(&self.model)
            .map_err(|error| MantraError::Serialization(error.to_string()))?;
        outside
            .as_object_mut()
            .expect("an object")
            .remove("networks");
        let mut reads = BTreeSet::new();
        fixed_reads(&outside, &mut reads);
        if let Some(weight) = reads.iter().find(|id| weights.contains(*id)) {
            return Ok(Err(NotReducible(format!(
                "the network weight `{weight}` is also read outside its network"
            ))));
        }
        let (lowered, compiled) = lower_networks(&self.model)?;
        let values: BTreeMap<String, f64> = self
            .model
            .parameters
            .iter()
            .map(|p| (p.id.0.clone(), p.value))
            .collect();
        let constants: BTreeMap<String, f64> =
            weights.iter().map(|id| (id.clone(), values[id])).collect();
        let mut document = serde_json::to_value(&lowered)
            .map_err(|error| MantraError::Serialization(error.to_string()))?;
        let mut delta_ids = Vec::new();
        {
            let individuals = document["individual_parameters"]
                .as_array_mut()
                .expect("individual parameters");
            for entry in individuals.iter_mut() {
                substitute_weights(&mut entry["expression"], &constants);
            }
            for (n, (network, compiled)) in self.model.networks.iter().zip(&compiled).enumerate() {
                for (c, call) in compiled.calls.iter().enumerate() {
                    for (o, (output, definition)) in
                        network.outputs.iter().zip(&call.outputs).enumerate()
                    {
                        let delta = delta_id(&network.id, c, &output.id);
                        let entry = individuals
                            .iter_mut()
                            .find(|e| e["id"] == definition.0)
                            .expect("a lowered output definition");
                        let expression = entry["expression"].take();
                        entry["expression"] = json!({"op": "add", "args": [
                            expression, {"op": "fixed", "id": delta.0}]});
                        delta_ids.push((n, c, o, delta, output.unit.clone()));
                    }
                }
            }
        }
        let parameters = document["parameters"].as_array_mut().expect("parameters");
        parameters.retain(|p| !p["id"].as_str().is_some_and(|id| weights.contains(id)));
        for (_, _, _, delta, unit) in &delta_ids {
            parameters.push(json!({"id": delta.0, "value": 0.0, "unit": unit,
                                   "domain": "real", "role": "structural"}));
        }
        let reduced: ScientificModel = serde_json::from_value(document)
            .map_err(|error| MantraError::Serialization(error.to_string()))?;
        let plan = self.carry_held_into(reduced.compile()?);
        // Every call must be evaluated once per subject.
        let dynamics = crate::dynamics_scoped_parameter_ids(&plan.individual_parameter_definitions);
        let series = plan.series_scoped_individual_parameters();
        for call in compiled.iter().flat_map(|c| &c.calls) {
            for coordinate in &call.coordinates {
                if dynamics.contains(coordinate)
                    || plan.time_scoped_parameters.contains(coordinate)
                    || plan.event_scoped_parameters.contains(coordinate)
                    || series.contains(coordinate)
                {
                    return no(
                        "a network call whose inputs read the state, the time or a series, which \
is evaluated inside the dynamics rather than once per subject",
                    );
                }
            }
        }
        let position = |ids: &[SemanticId], id: &SemanticId| ids.iter().position(|f| f == id);
        let kept = self
            .fixed_parameter_ids
            .iter()
            .map(|id| {
                if weights.contains(&id.0) {
                    None
                } else {
                    position(&plan.fixed_parameter_ids, id)
                }
            })
            .collect::<Vec<_>>();
        if kept
            .iter()
            .zip(&self.fixed_parameter_ids)
            .any(|(k, id)| k.is_none() && !weights.contains(&id.0))
        {
            return Err(MantraError::Numerical(
                "network reduction lost a free fixed coordinate".into(),
            ));
        }
        let mut calls = Vec::new();
        for (n, (network, compiled)) in self.model.networks.iter().zip(&compiled).enumerate() {
            let slots: Vec<Option<usize>> = network
                .layers
                .iter()
                .flat_map(|layer| layer.weights.iter().chain(&layer.bias))
                .map(|slot| match slot {
                    WeightSlot::Parameter(id) => position(&self.fixed_parameter_ids, id),
                    WeightSlot::Constant(_) => None,
                })
                .collect();
            for (c, call) in compiled.calls.iter().enumerate() {
                let deltas = delta_ids
                    .iter()
                    .filter(|(dn, dc, _, _, _)| *dn == n && *dc == c)
                    .map(|(_, _, _, delta, _)| {
                        position(&plan.fixed_parameter_ids, delta).ok_or_else(|| {
                            MantraError::Numerical(
                                "a network delta is not a free coordinate".into(),
                            )
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                calls.push(ReducedCall {
                    network: n,
                    coordinates: call.coordinates.clone(),
                    deltas,
                    slots: slots.clone(),
                });
            }
        }
        Ok(Ok(NetworkReduction { plan, kept, calls }))
    }

    /// The values of the named individual definitions with their exact gradient and Hessian in
    /// the subject's random effects at `eta`, every fixed effect held constant (issue #103: the
    /// jets of a network call's input coordinates). Covariates are read from this plan's binding.
    pub fn individual_eta_jets(
        &self,
        ids: &[SemanticId],
        eta: &[f64],
    ) -> Result<Vec<crate::SecondOrderDual>> {
        let (mut fixed, random) = self.seed_eta_second_order(eta, None, None, None, &[]);
        self.extend_fixed_with_covariates(&mut fixed);
        let mut cache = BTreeMap::new();
        let mut visiting = BTreeSet::new();
        let state = BTreeMap::new();
        ids.iter()
            .map(|id| {
                crate::evaluate_individual_forward(
                    id,
                    &self.individual_parameter_definitions,
                    &fixed,
                    &random,
                    &state,
                    &mut cache,
                    &mut visiting,
                )
            })
            .collect()
    }
}

fn collect_strings(value: &Value, out: &mut BTreeSet<String>) {
    match value {
        Value::String(text) => {
            out.insert(text.clone());
        }
        Value::Object(map) => map.values().for_each(|v| collect_strings(v, out)),
        Value::Array(items) => items.iter().for_each(|v| collect_strings(v, out)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{load_model_package, ModelPackage};

    const FIXTURE: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");

    fn parameter(id: &str, value: f64) -> Value {
        json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "real",
               "role": "structural"})
    }

    fn slot(id: &str) -> Value {
        json!({"parameter": id})
    }

    /// The oral fixture with `CL_i = CL * EFF(V, ETA_CL).EFFECT * exp(ETA_CL)`: two inputs, a tanh
    /// layer of 3 with bias, a softplus layer of 2 mixing parameters, a constant and a shared
    /// weight, and an identity output layer of 1.
    fn package(edit: impl FnOnce(&mut Value)) -> Value {
        let mut package: Value = serde_json::from_str(FIXTURE).unwrap();
        let model = &mut package["scientific_model"];
        let weights = [0.3, -0.5, 0.8, 0.1, -0.2, 0.6];
        let mut parameters: Vec<Value> = (0..6)
            .map(|i| parameter(&format!("W1_{i}"), weights[i]))
            .collect();
        parameters.extend((0..3).map(|i| parameter(&format!("B1_{i}"), 0.05 * (i as f64 + 1.0))));
        parameters.extend((0..5).map(|i| parameter(&format!("W2_{i}"), -0.4 + 0.2 * i as f64)));
        parameters.extend((0..2).map(|i| parameter(&format!("W3_{i}"), [0.7, -0.3][i])));
        model["parameters"]
            .as_array_mut()
            .unwrap()
            .extend(parameters);
        model["networks"] = json!([{
            "id": "EFF",
            "inputs": [
                {"id": "VOL", "unit": {"symbol": "L"}, "center": 20.0, "scale": 5.0},
                {"id": "ETA", "unit": {"symbol": "1"}, "center": 0.0, "scale": 1.0}
            ],
            "layers": [
                {"kind": "dense", "width": 3, "activation": "tanh",
                 "weights": (0..6).map(|i| slot(&format!("W1_{i}"))).collect::<Vec<_>>(),
                 "bias": (0..3).map(|i| slot(&format!("B1_{i}"))).collect::<Vec<_>>()},
                {"kind": "dense", "width": 2, "activation": "softplus",
                 "weights": [slot("W2_0"), slot("W2_1"), {"constant": 0.25},
                             slot("W2_2"), slot("W2_3"), slot("W2_0")]},
                {"kind": "dense", "width": 1, "activation": "identity",
                 "weights": [slot("W3_0"), slot("W3_1")], "bias": [{"constant": 0.1}]}
            ],
            "outputs": [{"id": "EFFECT", "unit": {"symbol": "1"}, "transform": "positive",
                         "offset": 0.0, "scale": 1.0}]
        }]);
        model["individual_parameters"][0]["expression"] = json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"},
            {"op": "network", "network": "EFF",
             "inputs": [{"op": "fixed", "id": "V"}, {"op": "random_effect", "id": "ETA_CL"}],
             "output": "EFFECT"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}
        ]});
        edit(&mut package);
        package
    }

    fn load(package: &Value) -> Result<ModelPackage> {
        load_model_package(&serde_json::to_vec(package).unwrap()).map(|loaded| loaded.package)
    }

    /// The network written out by hand from the documented order, in plain loops.
    #[allow(clippy::needless_range_loop)] // unit `j` indexes its weight row, bias and skip alike
    fn by_hand(declaration: &NetworkDeclaration, values: &BTreeMap<String, f64>, x: &[f64]) -> f64 {
        let read = |slot: &WeightSlot| match slot {
            WeightSlot::Parameter(id) => values[&id.0],
            WeightSlot::Constant(value) => *value,
        };
        let mut layer_values: Vec<Vec<f64>> = vec![declaration
            .inputs
            .iter()
            .zip(x)
            .map(|(input, x)| (x - input.center) / input.scale)
            .collect()];
        for layer in &declaration.layers {
            let previous = layer_values.last().unwrap().clone();
            let fan_in = previous.len();
            let mut out = Vec::new();
            for j in 0..layer.width {
                let mut z = layer.bias.get(j).map_or(0.0, read);
                for (k, value) in previous.iter().enumerate() {
                    z += read(&layer.weights[j * fan_in + k]) * value;
                }
                let mut h = match layer.activation {
                    Activation::Identity => z,
                    Activation::Tanh => math::tanh(z),
                    Activation::Expit => 1.0 / (1.0 + math::exp(-z)),
                    Activation::Softplus => z.max(0.0) + math::ln_1p(math::exp(-z.abs())),
                    Activation::Relu => unreachable!(),
                };
                if let Some(from) = layer.skip_from {
                    h += layer_values[from][j];
                }
                out.push(h);
            }
            layer_values.push(out);
        }
        let output = &declaration.outputs[0];
        let raw = layer_values.last().unwrap()[0];
        let transformed = match output.transform {
            OutputTransform::Identity => raw,
            OutputTransform::Positive => raw.max(0.0) + math::ln_1p(math::exp(-raw.abs())),
        };
        output.offset + output.scale * transformed
    }

    fn clearance(package: &ModelPackage, eta: &[f64]) -> (f64, Vec<f64>) {
        let plan = package.scientific_model.compile().unwrap();
        let values = plan.differentiated_individual_values(eta).unwrap();
        (values.clearance.value, values.clearance.derivatives.clone())
    }

    fn check_against_hand(package: &ModelPackage, eta_cl: f64) {
        let model = &package.scientific_model;
        let values: BTreeMap<String, f64> = model
            .parameters
            .iter()
            .map(|p| (p.id.0.clone(), p.value))
            .collect();
        let (cl, _) = clearance(package, &[eta_cl, 0.0, 0.0]);
        let effect = by_hand(&model.networks[0], &values, &[values["V"], eta_cl]);
        let expected = values["CL"] * effect * math::exp(eta_cl);
        assert!(
            (cl - expected).abs() <= 1e-14 * expected.abs(),
            "lowered {cl} vs by hand {expected}"
        );
    }

    #[test]
    fn a_lowered_network_is_the_documented_dense_map() {
        let package = load(&package(|_| {})).unwrap();
        for eta in [-0.7, 0.0, 0.4] {
            check_against_hand(&package, eta);
        }
    }

    /// Past `ln(f64::MAX)`, where `e^z` overflows, a softplus unit and a positive output are `z`
    /// with slope one, and far below zero they keep their sign and digits: by the lowered
    /// definitions and by the fused sweep alike.
    #[test]
    fn a_softplus_unit_neither_overflows_nor_rounds_to_zero() {
        for z in [720.0_f64, 5.0e4, 700.0, -40.0, -600.0] {
            let expected = z.max(0.0) + math::ln_1p(math::exp(-z.abs()));
            let slope = 1.0 / (1.0 + math::exp(-z));
            for (activation, transform) in [("softplus", "identity"), ("identity", "positive")] {
                let package = load(&package(|package| {
                    let network = &mut package["scientific_model"]["networks"][0];
                    network["layers"] = json!([{"kind": "dense", "width": 1,
                        "activation": activation,
                        "weights": [{"constant": 0.0}, {"constant": 1.0}],
                        "bias": [{"constant": z}]}]);
                    network["outputs"][0]["transform"] = json!(transform);
                }))
                .unwrap();
                let (cl, by_eta) = clearance(&package, &[0.0, 0.0, 0.0]);
                let model = &package.scientific_model;
                let cl_population = model
                    .parameters
                    .iter()
                    .find(|p| p.id.0 == "CL")
                    .unwrap()
                    .value;
                assert!(
                    (cl / cl_population - expected).abs() <= 1e-14 * expected && cl > 0.0,
                    "{activation}/{transform} at {z}: {cl}"
                );
                // `CL * f(z + eta) * exp(eta)`: its slope in `eta` is `CL * (f' + f)`.
                let plan = model.compile().unwrap();
                let eta_at = plan.fixed_parameter_ids.len();
                let want = cl_population * (slope + expected);
                assert!(
                    (by_eta[eta_at] - want).abs() <= 1e-13 * want,
                    "{activation}/{transform} at {z}: slope {} vs {want}",
                    by_eta[eta_at]
                );
                let weights = [0.0, 1.0, z];
                let mut coordinate =
                    <crate::SecondOrderDual as crate::DualNumber>::constant(0.0, 1);
                coordinate.gradient[0] = 1.0;
                let swept = network_outputs(
                    &model.networks[0],
                    |slot| weights[slot],
                    &[
                        <crate::SecondOrderDual as crate::DualNumber>::constant(0.0, 1),
                        coordinate,
                    ],
                )
                .unwrap();
                assert!((swept[0].value - expected).abs() <= 1e-14 * expected);
                assert!((swept[0].gradient[0] - slope).abs() <= 1e-14 * slope);
            }
        }
    }

    #[test]
    fn weights_are_read_row_major_and_a_column_major_reading_is_not_the_same_map() {
        let package = load(&package(|_| {})).unwrap();
        let model = &package.scientific_model;
        let values: BTreeMap<String, f64> = model
            .parameters
            .iter()
            .map(|p| (p.id.0.clone(), p.value))
            .collect();
        let mut transposed = model.networks[0].clone();
        // Layer 1 read column-major: unit j's weight on input k taken from k * width + j.
        let layer = &mut transposed.layers[0];
        let original = layer.weights.clone();
        for j in 0..3 {
            for k in 0..2 {
                layer.weights[j * 2 + k] = original[k * 3 + j].clone();
            }
        }
        let x = [values["V"] * 1.3, 0.2];
        let a = by_hand(&model.networks[0], &values, &x);
        let b = by_hand(&transposed, &values, &x);
        assert!(
            (a - b).abs() > 1e-3,
            "the fixture cannot tell the two orders apart"
        );
        check_against_hand(&package, 0.2);
    }

    #[test]
    fn a_skip_and_a_network_without_hidden_layers_lower_exactly() {
        // A skip from the inputs into a width-2 layer, then a linear map.
        let package = load(&package(|package| {
            let network = &mut package["scientific_model"]["networks"][0];
            network["layers"] = json!([
                {"kind": "dense", "width": 2, "activation": "expit",
                 "weights": [slot("W1_0"), slot("W1_1"), slot("W1_2"), slot("W1_3")],
                 "skip_from": 0},
                {"kind": "dense", "width": 1, "activation": "identity",
                 "weights": [slot("W3_0"), slot("W3_1")]}
            ]);
        }))
        .unwrap();
        check_against_hand(&package, 0.3);
        let linear = load(&package_without_hidden()).unwrap();
        check_against_hand(&linear, -0.2);
    }

    fn package_without_hidden() -> Value {
        package(|package| {
            let network = &mut package["scientific_model"]["networks"][0];
            network["layers"] = json!([
                {"kind": "dense", "width": 1, "activation": "identity",
                 "weights": [slot("W1_0"), slot("W1_1")], "bias": [slot("B1_0")]}
            ]);
            network["outputs"][0]["transform"] = json!("identity");
            network["outputs"][0]["offset"] = json!(2.0);
        })
    }

    #[test]
    fn four_hidden_layers_of_nonuniform_widths_lower_exactly() {
        let package = load(&package(|package| {
            let model = &mut package["scientific_model"];
            let widths = [4usize, 3, 5, 2, 1];
            let mut fan_in = 2;
            let mut layers = Vec::new();
            for (l, width) in widths.iter().enumerate() {
                let mut weights = Vec::new();
                for i in 0..width * fan_in {
                    let id = format!("D{l}_{i}");
                    let value = 0.3 * math::sin(1.7 * (l * 31 + i) as f64);
                    model["parameters"]
                        .as_array_mut()
                        .unwrap()
                        .push(parameter(&id, value));
                    weights.push(slot(&id));
                }
                let activation = if l + 1 == widths.len() {
                    "identity"
                } else {
                    "tanh"
                };
                layers.push(
                    json!({"kind": "dense", "width": width, "activation": activation,
                                   "weights": weights}),
                );
                fan_in = *width;
            }
            model["networks"][0]["layers"] = json!(layers);
        }))
        .unwrap();
        check_against_hand(&package, 0.5);
    }

    #[test]
    fn derivatives_through_a_network_match_finite_differences_in_weights_and_effects() {
        let base = package(|_| {});
        let loaded = load(&base).unwrap();
        let plan = loaded.scientific_model.compile().unwrap();
        let eta = [0.3, 0.0, 0.0];
        let (_, gradient) = clearance(&loaded, &eta);
        let fixed_ids = plan.fixed_parameter_ids.clone();
        // Real-domain weights sit on the identity chart, so their coordinate is their value.
        for name in ["W1_0", "B1_2", "W2_0", "W3_1"] {
            let index = fixed_ids.iter().position(|id| id.0 == name).unwrap();
            let h = 1e-6;
            let shifted = |delta: f64| {
                let mut package = base.clone();
                for p in package["scientific_model"]["parameters"]
                    .as_array_mut()
                    .unwrap()
                {
                    if p["id"] == name {
                        p["value"] = json!(p["value"].as_f64().unwrap() + delta);
                    }
                }
                clearance(&load(&package).unwrap(), &eta).0
            };
            let fd = (shifted(h) - shifted(-h)) / (2.0 * h);
            assert!(
                (fd - gradient[index]).abs() < 1e-7 * fd.abs().max(1.0),
                "{name}: finite difference {fd} vs {}",
                gradient[index]
            );
        }
        // ETA_CL enters through the network input and through exp(ETA_CL).
        let index = fixed_ids.len();
        let h = 1e-6;
        let up = clearance(&loaded, &[eta[0] + h, 0.0, 0.0]).0;
        let down = clearance(&loaded, &[eta[0] - h, 0.0, 0.0]).0;
        let fd = (up - down) / (2.0 * h);
        assert!((fd - gradient[index]).abs() < 1e-7 * fd.abs().max(1.0));
        // A shared weight is one coordinate and a constant slot none: 16 declared weights (one
        // read by no slot), 3 conventional.
        assert_eq!(fixed_ids.len(), 3 + 16);
        // Second order: the Hessian entry in (W1_0, ETA_CL) against a finite difference of the
        // exact gradient along ETA_CL.
        let w = fixed_ids.iter().position(|id| id.0 == "W1_0").unwrap();
        let joint = plan.joint_second_order_individual_values(&eta).unwrap();
        let gradient_at = |eta_cl: f64| {
            plan.differentiated_individual_values(&[eta_cl, 0.0, 0.0])
                .unwrap()
                .clearance
                .derivatives[w]
        };
        let fd = (gradient_at(eta[0] + h) - gradient_at(eta[0] - h)) / (2.0 * h);
        let exact = joint.clearance.hessian[w][index];
        assert!(
            (fd - exact).abs() < 1e-7 * fd.abs().max(1.0),
            "{fd} vs {exact}"
        );
    }

    fn refusal(edit: impl FnOnce(&mut Value)) -> String {
        let package = package(edit);
        match load(&package).and_then(|p| p.scientific_model.compile().map(|_| ())) {
            Ok(()) => panic!("the edited model compiled"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn malformed_networks_are_refused_by_name() {
        fn layer(package: &mut Value, l: usize) -> &mut Value {
            &mut package["scientific_model"]["networks"][0]["layers"][l]
        }
        type Edit = Box<dyn FnOnce(&mut Value)>;
        let cases: Vec<(Edit, &str)> = vec![
            (
                Box::new(|p| layer(p, 0)["activation"] = json!("relu")),
                "`relu` is refused",
            ),
            (
                Box::new(|p| layer(p, 1)["kind"] = json!("dropout")),
                "`dropout` layer",
            ),
            (
                Box::new(|p| layer(p, 2)["kind"] = json!("batch_norm")),
                "`batch_norm` layer",
            ),
            (
                Box::new(|p| layer(p, 0)["weights"].as_array_mut().unwrap().truncate(5)),
                "needs width * fan_in",
            ),
            (
                Box::new(|p| layer(p, 0)["bias"].as_array_mut().unwrap().truncate(2)),
                "bias slots or none",
            ),
            (
                Box::new(|p| layer(p, 2)["skip_from"] = json!(1)),
                "an identity skip needs equal",
            ),
            (
                Box::new(|p| layer(p, 1)["skip_from"] = json!(2)),
                "is not before it",
            ),
            (
                Box::new(|p| layer(p, 0)["weights"][0] = json!({"parameter": "NOPE"})),
                "unknown parameter `NOPE`",
            ),
            (
                Box::new(|p| layer(p, 0)["weights"][0] = json!({"parameter": "V"})),
                "must be structural, on the real domain and dimensionless",
            ),
            (
                Box::new(|p| {
                    p["scientific_model"]["networks"][0]["outputs"][0]["offset"] = json!(-1.0)
                }),
                "needs offset >= 0",
            ),
            (
                Box::new(|p| {
                    p["scientific_model"]["networks"][0]["inputs"][0]["scale"] = json!(0.0)
                }),
                "finite, nonzero scale",
            ),
            (
                Box::new(|p| {
                    p["scientific_model"]["individual_parameters"][0]["expression"]["args"][1]
                        ["output"] = json!("OTHER")
                }),
                "reads output `OTHER`",
            ),
            (
                Box::new(|p| {
                    p["scientific_model"]["individual_parameters"][0]["expression"]["args"][1]
                        ["inputs"]
                        .as_array_mut()
                        .unwrap()
                        .pop();
                }),
                "binds 1 inputs, the network declares 2",
            ),
            (
                Box::new(|p| {
                    p["scientific_model"]["individual_parameters"][0]["expression"]["args"][1]
                        ["network"] = json!("ELSEWHERE")
                }),
                "names `ELSEWHERE`, which the model does not declare",
            ),
            (
                Box::new(|p| {
                    let networks = p["scientific_model"]["networks"].as_array_mut().unwrap();
                    networks.push(networks[0].clone());
                }),
                "is declared twice",
            ),
            (
                // An input in a unit the bound expression does not have.
                Box::new(|p| {
                    p["scientific_model"]["networks"][0]["inputs"][0]["unit"] =
                        json!({"symbol": "kg"})
                }),
                "",
            ),
        ];
        for (edit, expected) in cases {
            let message = refusal(edit);
            assert!(
                message.contains(expected),
                "{message:?} does not name {expected:?}"
            );
        }
    }

    #[test]
    fn a_model_without_networks_keeps_its_bytes_and_one_with_them_round_trips() {
        let plain: Value = serde_json::from_str(FIXTURE).unwrap();
        let loaded = load(&plain).unwrap();
        let written = serde_json::to_value(&loaded).unwrap();
        assert!(written["scientific_model"].get("networks").is_none());
        let with = load(&package(|_| {})).unwrap();
        let again = load(&serde_json::to_value(&with).unwrap()).unwrap();
        assert_eq!(with, again);
        assert_eq!(
            with.semantic_hash().unwrap(),
            again.semantic_hash().unwrap()
        );
        assert_ne!(
            with.semantic_hash().unwrap(),
            loaded.semantic_hash().unwrap()
        );
    }

    const ODE_FIXTURE: &str = include_str!("../../../fixtures/generic_ode_multi_route.model.json");

    /// The routed two-compartment `generic_ode` with a two-output tanh network of the central and
    /// peripheral amounts, `outputs` naming the derivative (by index) each output is added to.
    fn ode_package(outputs: &[(usize, &str)]) -> Value {
        let mut package: Value = serde_json::from_str(ODE_FIXTURE).unwrap();
        let model = &mut package["scientific_model"];
        for i in 0..6 {
            model["parameters"]
                .as_array_mut()
                .unwrap()
                .push(parameter(&format!("F{i}"), 0.1 * i as f64 - 0.2));
        }
        let w = |i: usize| slot(&format!("F{i}"));
        model["networks"] = json!([{
            "id": "FLUX",
            "inputs": [
                {"id": "A1", "unit": {"symbol": "mg"}, "center": 0.0, "scale": 50.0},
                {"id": "A2", "unit": {"symbol": "mg"}, "center": 0.0, "scale": 50.0}
            ],
            "layers": [
                {"kind": "dense", "width": 2, "activation": "tanh",
                 "weights": [w(0), w(1), w(2), w(3)]},
                {"kind": "dense", "width": 2, "activation": "identity",
                 "weights": [w(4), w(5), w(5), w(4)]}
            ],
            "outputs": [
                {"id": "R1", "unit": {"symbol": "mg/h"}, "transform": "identity", "scale": 1.0},
                {"id": "R2", "unit": {"symbol": "mg/h"}, "transform": "identity", "scale": 1.0}
            ]
        }]);
        for (derivative, output) in outputs {
            let call = json!({"op": "network", "network": "FLUX", "inputs": [
                {"op": "state", "id": "Central"}, {"op": "state", "id": "Peripheral"}],
                "output": output});
            let existing = model["components"][0]["derivatives"][*derivative].clone();
            model["components"][0]["derivatives"][*derivative] =
                json!({"op": "add", "args": [existing, call]});
        }
        package
    }

    #[test]
    fn seeded_reverse_sweep_accumulates_slots_and_returns_input_derivatives() {
        let package = load(&ode_package(&[(0, "R1"), (1, "R2")])).unwrap();
        let net = &package.scientific_model.networks[0];
        let w = [0.3, -0.1, 0.2, 0.4, 0.6, -0.2, -0.2, 0.6];
        let x = [0.4, -0.7];
        let seed = [1.3, -0.8];
        let mut dw = [0.25; 8];
        let dx = network_action(net, &w, &x, Some((&seed, &mut dw))).unwrap();
        let dot = |w: &[f64], x: &[f64]| {
            let y = network_action(net, w, x, None).unwrap();
            seed[0] * y[0] + seed[1] * y[1]
        };
        for (i, derivative) in dw.iter().map(|d| d - 0.25).chain(dx).enumerate() {
            let shifted = |h| {
                let (mut weights, mut inputs) = (w, x);
                if i < w.len() {
                    weights[i] += h;
                } else {
                    inputs[i - w.len()] += h;
                }
                dot(&weights, &inputs)
            };
            let difference = (shifted(1e-6) - shifted(-1e-6)) / 2e-6;
            assert!((difference - derivative).abs() < 1e-9);
        }
    }

    fn tape_length(package: &Value) -> usize {
        let plan = load(package).unwrap().scientific_model.compile().unwrap();
        let crate::CompiledComponent::GenericOde(ode) = &plan.kernel else {
            panic!("a generic_ode component");
        };
        ode.tape.ops.len()
    }

    #[test]
    fn two_outputs_of_one_call_in_two_derivatives_lower_the_network_once() {
        let base = tape_length(&ode_package(&[]));
        let one = tape_length(&ode_package(&[(1, "R1")]));
        let both = tape_length(&ode_package(&[(1, "R1"), (2, "R2")]));
        let network = one - base;
        // The second output adds its own unit's ops and its output map, never a second copy of
        // the hidden layer.
        assert!(
            both - one < network / 2,
            "the second read added {} ops; the network costs {network}",
            both - one
        );
    }

    #[test]
    fn a_call_reading_the_state_outside_the_dynamics_is_refused_by_name() {
        let mut package = ode_package(&[]);
        package["scientific_model"]["individual_parameters"][0]["expression"] = json!({
            "op": "multiply", "args": [
                {"op": "fixed", "id": "CL"},
                {"op": "network", "network": "FLUX", "inputs": [
                    {"op": "state", "id": "Central"}, {"op": "state", "id": "Peripheral"}],
                 "output": "R1"}]});
        let message = load(&package)
            .and_then(|p| p.scientific_model.compile().map(|_| ()))
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("accepted only in a generic_ode component's derivatives"),
            "{message}"
        );
    }

    #[test]
    fn a_call_reading_a_likelihood_leaf_is_refused_by_name() {
        let message = refusal(|p| {
            p["scientific_model"]["individual_parameters"][0]["expression"]["args"][1]["inputs"]
                [1] = json!({"op": "prediction"})
        });
        assert!(
            message.contains("may not read a likelihood leaf"),
            "{message}"
        );
    }

    #[test]
    fn an_earlier_version_refuses_a_network() {
        let mut old = package(|_| {});
        old["schema_version"] = json!("mantra.model-package/v1alpha4");
        let message = load(&old).unwrap_err().to_string();
        assert!(message.contains("cannot declare networks"), "{message}");
    }

    #[test]
    fn identical_calls_share_one_lowering_and_distinct_ones_do_not() {
        let package = load(&package(|package| {
            let call = package["scientific_model"]["individual_parameters"][0]["expression"]
                ["args"][1]
                .clone();
            let mut other = call.clone();
            other["inputs"][1] = json!({"op": "random_effect", "id": "ETA_V"});
            package["scientific_model"]["individual_parameters"][1]["expression"] =
                json!({"op": "multiply", "args": [{"op": "fixed", "id": "V"}, call, other]});
        }))
        .unwrap();
        let plan = package.scientific_model.compile().unwrap();
        assert_eq!(plan.networks.len(), 1);
        assert_eq!(plan.networks[0].calls.len(), 2);
        // `W2_4` is declared and read by no slot.
        assert_eq!(plan.networks[0].parameters.len(), 15);
        assert!(plan
            .individual_parameter_definitions
            .keys()
            .any(is_synthetic));
        assert!(!plan
            .model
            .individual_parameters
            .iter()
            .any(|p| is_synthetic(&p.id)));
    }

    #[test]
    fn the_initialization_recipe_is_reproducible_bounded_and_recorded_by_digest() {
        let loaded = load(&package(|_| {})).unwrap();
        let network = &loaded.scientific_model.networks[0];
        let a = initial_values(network, InitializationMethod::GlorotUniform, 17, None);
        let b = initial_values(network, InitializationMethod::GlorotUniform, 17, None);
        let c = initial_values(network, InitializationMethod::GlorotUniform, 18, None);
        assert_eq!(initial_values_digest(&a), initial_values_digest(&b));
        assert_ne!(initial_values_digest(&a), initial_values_digest(&c));
        let widths = network.widths();
        for value in &a {
            if value.bias {
                assert_eq!(value.value, 0.0);
            } else {
                let fan = (widths[value.layer] + widths[value.layer + 1]) as f64;
                assert!(value.value.abs() < (6.0 / fan).sqrt());
            }
        }
        // The constant slot of layer 2 is not drawn: 6 + 3 + 5 parameter slots + 2.
        assert_eq!(a.len(), 6 + 3 + 6 - 1 + 2);
        // Moments of a large layer: U(-a, a) has variance a^2 / 3 and N(0, s^2) variance s^2.
        let wide = NetworkDeclaration {
            layers: vec![NetworkLayer {
                kind: LayerKind::Dense,
                width: 400,
                activation: Activation::Tanh,
                weights: vec![WeightSlot::Parameter(SemanticId("W".into())); 400 * 2],
                bias: Vec::new(),
                skip_from: None,
            }],
            ..network.clone()
        };
        for (method, variance) in [
            (InitializationMethod::GlorotUniform, 2.0 / 402.0),
            (InitializationMethod::GlorotNormal, 2.0 / 402.0),
        ] {
            let draws = initial_values(&wide, method, 5, None);
            let n = draws.len() as f64;
            let mean = draws.iter().map(|d| d.value).sum::<f64>() / n;
            let var = draws.iter().map(|d| (d.value - mean).powi(2)).sum::<f64>() / n;
            assert!(
                mean.abs() < 4.0 * (variance / n).sqrt(),
                "{method:?} mean {mean}"
            );
            assert!(
                (var / variance - 1.0).abs() < 0.1,
                "{method:?} variance {var}"
            );
        }
        // A recorded recipe must reproduce its digest.
        let digest = initial_values_digest(&a);
        let mut recorded = package(|package| {
            package["scientific_model"]["networks"][0]["initialization"] =
                json!({"method": "glorot_uniform", "seed": 17, "digest": digest});
        });
        assert!(load(&recorded).unwrap().scientific_model.compile().is_ok());
        recorded["scientific_model"]["networks"][0]["initialization"]["seed"] = json!(19);
        let message = load(&recorded)
            .and_then(|p| p.scientific_model.compile().map(|_| ()))
            .unwrap_err()
            .to_string();
        assert!(message.contains("initialization digest"), "{message}");
    }
}
