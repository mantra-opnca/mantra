//! Concise, recorded transformations of a model revision (issue #274, workflow 2; the layer
//! issue #189's model authoring calls). An operation is applied to a complete model package and
//! its output is a complete package again, loaded and compiled through `mantra-model` before
//! anything is registered: an operation whose result does not compile is refused by name and
//! nothing is written. The revision records the operations and a structural diff, so opening it
//! never replays them (`docs/project-contract.md` section 5).
//!
//! The vocabulary is closed and typed. `json_patch` takes any RFC 6902 patch, and is recorded
//! under its own name: it is an edit MANTRA applied, not a scientific operation it understood.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::fmt;

/// A parameter an operation adds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NewParameter {
    pub id: String,
    pub value: f64,
    /// The unit symbol (`L/h`, `1` for a dimensionless coefficient); the grammar requires one.
    pub unit: String,
    /// The parameter's domain (`positive`, `real`, `nonnegative`, ...).
    pub domain: String,
}

/// How a covariate scales an individual parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CovariateForm {
    /// `(covariate / reference) ^ coefficient`.
    Power,
    /// `1 + coefficient * (covariate - reference)`.
    Linear,
    /// `exp(coefficient * (covariate - reference))`.
    Exponential,
}

/// One transformation of a model package.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TransformOperation {
    /// Sets a population parameter's declared value.
    SetInitial { parameter: String, value: f64 },
    /// Sets a covariance cell, both triangles, of the block holding both effects.
    SetCovariance {
        row: String,
        column: String,
        value: f64,
    },
    /// Adds a peripheral compartment. A `one_compartment_linear` becomes the
    /// `mammillary_linear` with one peripheral that has the same central disposition and dose
    /// handling; a `mammillary_linear` gains one more peripheral. Each new parameter is read
    /// through an individual parameter `<id>_i` with no random effect.
    AddPeripheral {
        clearance: NewParameter,
        volume: NewParameter,
    },
    /// Replaces an endpoint's residual error with one of the five built-in normal kinds,
    /// adding the residual parameters it names that do not exist; a residual parameter no
    /// likelihood reads afterwards is removed.
    SetResidualError {
        endpoint: String,
        /// The likelihood declaration, `{"kind": "proportional_normal", "sigma_prop": ...}`.
        likelihood: Value,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        new_parameters: Vec<NewParameter>,
    },
    /// Multiplies an individual parameter by a covariate effect with a new coefficient.
    AddCovariateEffect {
        individual_parameter: String,
        covariate: String,
        form: CovariateForm,
        reference: f64,
        coefficient: NewParameter,
    },
    /// Any RFC 6902 patch of the package document, recorded as such.
    JsonPatch { patch: Vec<Value> },
}

impl TransformOperation {
    pub fn word(&self) -> &'static str {
        match self {
            Self::SetInitial { .. } => "set_initial",
            Self::SetCovariance { .. } => "set_covariance",
            Self::AddPeripheral { .. } => "add_peripheral",
            Self::SetResidualError { .. } => "set_residual_error",
            Self::AddCovariateEffect { .. } => "add_covariate_effect",
            Self::JsonPatch { .. } => "json_patch",
        }
    }
}

/// What a change did at one path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ChangeKind {
    Added,
    Removed,
    Changed,
}

/// One entry of a structural diff. Paths name array members by their `id` where they have one
/// (`scientific_model.parameters[id=CL].value`), by index otherwise.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiffEntry {
    pub path: String,
    pub change: ChangeKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<Value>,
}

/// A structural diff between two model packages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelDiff {
    pub changes: Vec<DiffEntry>,
}

/// Why a transformation was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransformError {
    /// The operation's index in the list, where one operation was at fault.
    pub operation: Option<usize>,
    pub message: String,
}

impl fmt::Display for TransformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.operation {
            Some(index) => write!(f, "operation {index}: {}", self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

impl std::error::Error for TransformError {}

/// The output of a transformation: the package's bytes and the diff from the source.
#[derive(Debug, Clone)]
pub struct Transformed {
    pub bytes: Vec<u8>,
    pub diff: ModelDiff,
}

type Step<T> = std::result::Result<T, String>;

/// The package document as MANTRA writes it: loaded (and migrated) through `mantra-model`, then
/// serialized. Both sides of a diff are in this form.
pub fn normalized_package(bytes: &[u8]) -> std::result::Result<Value, TransformError> {
    let package = mantra_model::load_model_package(bytes)
        .map_err(|e| whole(format!("source package: {e}")))?
        .package;
    serde_json::to_value(&package).map_err(|e| whole(e.to_string()))
}

fn whole(message: String) -> TransformError {
    TransformError {
        operation: None,
        message,
    }
}

/// Applies `operations` in order to the package `source`, then loads and compiles the result.
/// A list that changes nothing is refused: a no-op is not a revision.
pub fn apply_operations(
    source: &[u8],
    operations: &[TransformOperation],
) -> std::result::Result<Transformed, TransformError> {
    if operations.is_empty() {
        return Err(whole(
            "a transformation names at least one operation".into(),
        ));
    }
    let before = normalized_package(source)?;
    let mut document = before.clone();
    for (index, operation) in operations.iter().enumerate() {
        apply(&mut document, operation).map_err(|message| TransformError {
            operation: Some(index),
            message: format!("{}: {message}", operation.word()),
        })?;
    }
    let bytes = serde_json::to_vec(&document).map_err(|e| whole(e.to_string()))?;
    let package = mantra_model::load_model_package(&bytes)
        .map_err(|e| whole(format!("the transformed package does not load: {e}")))?
        .package;
    package
        .compile()
        .map_err(|e| whole(format!("the transformed package does not compile: {e}")))?;
    let after = serde_json::to_value(&package).map_err(|e| whole(e.to_string()))?;
    if after == before {
        return Err(whole(
            "the operations change nothing; a no-op is not a revision".into(),
        ));
    }
    let mut bytes = serde_json::to_vec_pretty(&after).map_err(|e| whole(e.to_string()))?;
    bytes.push(b'\n');
    Ok(Transformed {
        bytes,
        diff: diff(&before, &after),
    })
}

fn apply(document: &mut Value, operation: &TransformOperation) -> Step<()> {
    match operation {
        TransformOperation::SetInitial { parameter, value } => {
            let entry = parameter_mut(document, parameter)?;
            entry["value"] = json!(value);
            Ok(())
        }
        TransformOperation::SetCovariance { row, column, value } => {
            set_covariance(document, row, column, *value)
        }
        TransformOperation::AddPeripheral { clearance, volume } => {
            add_peripheral(document, clearance, volume)
        }
        TransformOperation::SetResidualError {
            endpoint,
            likelihood,
            new_parameters,
        } => set_residual_error(document, endpoint, likelihood, new_parameters),
        TransformOperation::AddCovariateEffect {
            individual_parameter,
            covariate,
            form,
            reference,
            coefficient,
        } => add_covariate_effect(
            document,
            individual_parameter,
            covariate,
            *form,
            *reference,
            coefficient,
        ),
        TransformOperation::JsonPatch { patch } => json_patch(document, patch),
    }
}

// ---- helpers over the package document --------------------------------------------------------

fn model_mut(document: &mut Value) -> Step<&mut Map<String, Value>> {
    document
        .get_mut("scientific_model")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| "the package has no scientific_model object".to_string())
}

fn array_mut<'a>(model: &'a mut Map<String, Value>, key: &str) -> &'a mut Vec<Value> {
    let entry = model.entry(key).or_insert_with(|| json!([]));
    if !entry.is_array() {
        *entry = json!([]);
    }
    entry.as_array_mut().expect("an array")
}

fn id_of(value: &Value) -> Option<&str> {
    value.get("id").and_then(Value::as_str)
}

fn parameter_mut<'a>(document: &'a mut Value, id: &str) -> Step<&'a mut Value> {
    let model = model_mut(document)?;
    array_mut(model, "parameters")
        .iter_mut()
        .find(|p| id_of(p) == Some(id))
        .ok_or_else(|| format!("the model has no population parameter `{id}`"))
}

/// Every id the model declares: parameters, individual parameters, random effects and blocks,
/// components and endpoints. A new id may be none of them.
fn declared_ids(document: &Value) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    let model = &document["scientific_model"];
    for key in [
        "parameters",
        "individual_parameters",
        "components",
        "endpoints",
        "random_effects",
    ] {
        for entry in model[key].as_array().into_iter().flatten() {
            if let Some(id) = id_of(entry) {
                ids.insert(id.to_string());
            }
            for effect in entry["effects"].as_array().into_iter().flatten() {
                if let Some(effect) = effect.as_str() {
                    ids.insert(effect.to_string());
                }
            }
        }
    }
    ids
}

fn add_parameter(document: &mut Value, parameter: &NewParameter, role: &str) -> Step<()> {
    if declared_ids(document).contains(&parameter.id) {
        return Err(format!(
            "`{}` is already declared in the model",
            parameter.id
        ));
    }
    let entry = json!({
        "id": parameter.id,
        "value": parameter.value,
        "unit": {"symbol": parameter.unit},
        "domain": parameter.domain,
        "role": role,
    });
    array_mut(model_mut(document)?, "parameters").push(entry);
    Ok(())
}

fn add_plain_individual(document: &mut Value, parameter: &NewParameter) -> Step<String> {
    let id = format!("{}_i", parameter.id);
    if declared_ids(document).contains(&id) {
        return Err(format!("`{id}` is already declared in the model"));
    }
    let entry = json!({
        "id": id,
        "unit": {"symbol": parameter.unit},
        "expression": {"op": "fixed", "id": parameter.id},
    });
    array_mut(model_mut(document)?, "individual_parameters").push(entry);
    Ok(id)
}

fn capabilities_mut(document: &mut Value) -> Step<&mut Vec<Value>> {
    let object = document
        .as_object_mut()
        .ok_or_else(|| "the package is not an object".to_string())?;
    Ok(array_mut(object, "capability_requirements"))
}

fn replace_capability(document: &mut Value, remove: &[&str], add: &[&str]) -> Step<()> {
    let capabilities = capabilities_mut(document)?;
    capabilities.retain(|c| !remove.iter().any(|r| c.as_str() == Some(r)));
    for word in add {
        if !capabilities.iter().any(|c| c.as_str() == Some(word)) {
            capabilities.push(json!(word));
        }
    }
    Ok(())
}

// ---- the operations ------------------------------------------------------------------------

fn set_covariance(document: &mut Value, row: &str, column: &str, value: f64) -> Step<()> {
    let model = model_mut(document)?;
    let blocks = array_mut(model, "random_effects");
    let block = blocks
        .iter_mut()
        .find(|b| {
            let effects: Vec<&str> = b["effects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            effects.contains(&row) && effects.contains(&column)
        })
        .ok_or_else(|| format!("no random-effect block holds both `{row}` and `{column}`"))?;
    let effects: Vec<String> = block["effects"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(String::from)
        .collect();
    let i = effects.iter().position(|e| e == row).expect("present");
    let j = effects.iter().position(|e| e == column).expect("present");
    let block_id = id_of(block).unwrap_or("?").to_string();
    let matrix = block
        .get_mut("covariance")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| {
            format!("block `{block_id}` is not declared by `covariance`; set its factor with json_patch")
        })?;
    for (a, b) in [(i, j), (j, i)] {
        let cell = matrix
            .get_mut(a)
            .and_then(Value::as_array_mut)
            .and_then(|r| r.get_mut(b))
            .ok_or_else(|| format!("covariance cell ({a}, {b}) is not in the matrix"))?;
        *cell = json!(value);
    }
    Ok(())
}

fn add_peripheral(
    document: &mut Value,
    clearance: &NewParameter,
    volume: &NewParameter,
) -> Step<()> {
    add_parameter(document, clearance, "structural")?;
    add_parameter(document, volume, "structural")?;
    let q = add_plain_individual(document, clearance)?;
    let vp = add_plain_individual(document, volume)?;
    let peripheral = json!({"clearance": q, "volume": vp});
    let model = model_mut(document)?;
    let components = array_mut(model, "components");
    if components.len() != 1 {
        return Err(format!(
            "the model has {} structural components; a peripheral is added to exactly one",
            components.len()
        ));
    }
    let component = components[0]
        .as_object_mut()
        .ok_or_else(|| "the component is not an object".to_string())?;
    let kind = component
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    match kind.as_str() {
        "mammillary_linear" => {
            component
                .entry("peripherals")
                .or_insert_with(|| json!([]))
                .as_array_mut()
                .ok_or_else(|| "peripherals is not an array".to_string())?
                .push(peripheral);
            Ok(())
        }
        "one_compartment_linear" => {
            let known: BTreeSet<&str> = [
                "kind",
                "id",
                "administration",
                "clearance",
                "volume",
                "absorption_rate",
            ]
            .into_iter()
            .collect();
            let other: Vec<&String> = component
                .keys()
                .filter(|k| !known.contains(k.as_str()) && !component[*k].is_null())
                .collect();
            if !other.is_empty() {
                return Err(format!(
                    "the one-compartment component declares {other:?}, which this operation \
                     does not carry into a mammillary component; author the two-compartment \
                     model with json_patch"
                ));
            }
            let administration = component
                .get("administration")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    "the one-compartment component declares a route set; add_peripheral \
                     carries only the single-route `administration` form"
                        .to_string()
                })?
                .to_string();
            let (dosing, remove, add): (Value, Vec<&str>, Vec<&str>) = match administration.as_str()
            {
                "extravascular_first_order" => {
                    let rate = component
                        .get("absorption_rate")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            "an extravascular_first_order component names its \
                                 absorption_rate"
                                .to_string()
                        })?;
                    (
                        json!({"mode": "depot", "depots": [
                            {"rate_constant": rate, "dosing": "bolus", "dose_fraction": null}
                        ]}),
                        vec!["pk.one_compartment", "route.extravascular_first_order"],
                        vec!["pk.mammillary_n_compartment", "pk.depot_absorption"],
                    )
                }
                "iv_bolus" | "infusion" => (
                    json!({"mode": "direct", "route": administration}),
                    vec!["pk.one_compartment"],
                    vec!["pk.mammillary_n_compartment"],
                ),
                other => return Err(format!("administration `{other}` is not known here")),
            };
            let id = component.get("id").cloned().unwrap_or(json!("PK"));
            let central_clearance = component.get("clearance").cloned().unwrap_or(Value::Null);
            let central_volume = component.get("volume").cloned().unwrap_or(Value::Null);
            *component = json!({
                "kind": "mammillary_linear",
                "id": id,
                "dosing": dosing,
                "central_clearance": central_clearance,
                "central_volume": central_volume,
                "peripherals": [peripheral],
            })
            .as_object()
            .expect("an object")
            .clone();
            replace_capability(document, &remove, &add)
        }
        other => Err(format!(
            "component kind `{other}` has no peripheral compartments to add to"
        )),
    }
}

const NORMAL_KINDS: [&str; 5] = [
    "additive_normal",
    "proportional_normal",
    "combined_normal",
    "power_normal",
    "combined_sd_normal",
];

fn set_residual_error(
    document: &mut Value,
    endpoint: &str,
    likelihood: &Value,
    new_parameters: &[NewParameter],
) -> Step<()> {
    let kind = likelihood
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| "the likelihood names its kind".to_string())?;
    if !NORMAL_KINDS.contains(&kind) {
        return Err(format!(
            "`{kind}` is not one of the built-in normal kinds {NORMAL_KINDS:?}; write any other \
             likelihood with json_patch"
        ));
    }
    for parameter in new_parameters {
        add_parameter(document, parameter, "residual")?;
    }
    let model = model_mut(document)?;
    let endpoints = array_mut(model, "endpoints");
    let entry = endpoints
        .iter_mut()
        .find(|e| id_of(e) == Some(endpoint))
        .ok_or_else(|| format!("the model has no endpoint `{endpoint}`"))?;
    entry["likelihood"] = likelihood.clone();
    // A residual parameter no likelihood reads afterwards is removed.
    let read: BTreeSet<String> = endpoints
        .iter()
        .flat_map(|e| strings(&e["likelihood"]))
        .collect();
    let parameters = array_mut(model, "parameters");
    parameters.retain(|p| {
        p["role"].as_str() != Some("residual") || id_of(p).is_some_and(|id| read.contains(id))
    });
    Ok(())
}

fn strings(value: &Value) -> Vec<String> {
    match value {
        Value::String(s) => vec![s.clone()],
        Value::Array(items) => items.iter().flat_map(strings).collect(),
        Value::Object(map) => map.values().flat_map(strings).collect(),
        _ => Vec::new(),
    }
}

fn add_covariate_effect(
    document: &mut Value,
    individual: &str,
    covariate: &str,
    form: CovariateForm,
    reference: f64,
    coefficient: &NewParameter,
) -> Step<()> {
    if form == CovariateForm::Power && reference <= 0.0 {
        return Err(format!(
            "a power effect divides by its reference, which is {reference}"
        ));
    }
    add_parameter(document, coefficient, "structural")?;
    let theta = json!({"op": "fixed", "id": coefficient.id});
    let cov = json!({"op": "covariate", "id": covariate});
    let reference = json!({"op": "constant", "value": reference});
    let factor = match form {
        CovariateForm::Power => json!({
            "op": "pow",
            "base": {"op": "divide", "numerator": cov, "denominator": reference},
            "exponent": theta,
        }),
        CovariateForm::Linear => json!({
            "op": "add",
            "args": [
                {"op": "constant", "value": 1.0},
                {"op": "multiply", "args": [theta, {"op": "subtract", "left": cov, "right": reference}]},
            ],
        }),
        CovariateForm::Exponential => json!({
            "op": "exp",
            "arg": {"op": "multiply", "args": [theta, {"op": "subtract", "left": cov, "right": reference}]},
        }),
    };
    let model = model_mut(document)?;
    let entry = array_mut(model, "individual_parameters")
        .iter_mut()
        .find(|p| id_of(p) == Some(individual))
        .ok_or_else(|| format!("the model has no individual parameter `{individual}`"))?;
    let expression = entry
        .get_mut("expression")
        .ok_or_else(|| format!("`{individual}` has no expression"))?;
    if expression["op"].as_str() == Some("multiply") && expression["args"].is_array() {
        expression["args"]
            .as_array_mut()
            .expect("an array")
            .push(factor);
    } else {
        let inner = expression.take();
        *expression = json!({"op": "multiply", "args": [inner, factor]});
    }
    replace_capability(document, &[], &["covariate.time_invariant"])
}

// ---- RFC 6902 -------------------------------------------------------------------------------

fn pointer_tokens(path: &str) -> Step<Vec<String>> {
    if path.is_empty() {
        return Ok(Vec::new());
    }
    let rest = path
        .strip_prefix('/')
        .ok_or_else(|| format!("`{path}` is not a JSON pointer"))?;
    Ok(rest
        .split('/')
        .map(|t| t.replace("~1", "/").replace("~0", "~"))
        .collect())
}

fn parent_and_key<'a>(document: &'a mut Value, path: &str) -> Step<(&'a mut Value, String)> {
    let mut tokens = pointer_tokens(path)?;
    let key = tokens
        .pop()
        .ok_or_else(|| "the document root cannot be the target".to_string())?;
    let mut node = document;
    for token in &tokens {
        node = match node {
            Value::Object(map) => map
                .get_mut(token)
                .ok_or_else(|| format!("`{path}`: no member `{token}`"))?,
            Value::Array(items) => {
                let index: usize = token
                    .parse()
                    .map_err(|_| format!("`{path}`: `{token}` is not an index"))?;
                items
                    .get_mut(index)
                    .ok_or_else(|| format!("`{path}`: index {index} is out of range"))?
            }
            _ => return Err(format!("`{path}`: `{token}` is inside a scalar")),
        };
    }
    Ok((node, key))
}

fn pointer_add(document: &mut Value, path: &str, value: Value) -> Step<()> {
    let (parent, key) = parent_and_key(document, path)?;
    match parent {
        Value::Object(map) => {
            map.insert(key, value);
            Ok(())
        }
        Value::Array(items) => {
            if key == "-" {
                items.push(value);
                return Ok(());
            }
            let index: usize = key
                .parse()
                .map_err(|_| format!("`{path}`: `{key}` is not an index"))?;
            if index > items.len() {
                return Err(format!("`{path}`: index {index} is out of range"));
            }
            items.insert(index, value);
            Ok(())
        }
        _ => Err(format!("`{path}`: the parent is a scalar")),
    }
}

fn pointer_remove(document: &mut Value, path: &str) -> Step<Value> {
    let (parent, key) = parent_and_key(document, path)?;
    match parent {
        Value::Object(map) => map
            .remove(&key)
            .ok_or_else(|| format!("`{path}`: no member `{key}`")),
        Value::Array(items) => {
            let index: usize = key
                .parse()
                .map_err(|_| format!("`{path}`: `{key}` is not an index"))?;
            if index >= items.len() {
                return Err(format!("`{path}`: index {index} is out of range"));
            }
            Ok(items.remove(index))
        }
        _ => Err(format!("`{path}`: the parent is a scalar")),
    }
}

fn json_patch(document: &mut Value, patch: &[Value]) -> Step<()> {
    if patch.is_empty() {
        return Err("the patch is empty".into());
    }
    for (index, operation) in patch.iter().enumerate() {
        let op = operation["op"].as_str().unwrap_or("");
        let path = operation["path"]
            .as_str()
            .ok_or_else(|| format!("patch operation {index} has no path"))?;
        let value = || {
            operation
                .get("value")
                .cloned()
                .ok_or_else(|| format!("patch operation {index} ({op}) has no value"))
        };
        let from = || {
            operation["from"]
                .as_str()
                .ok_or_else(|| format!("patch operation {index} ({op}) has no from"))
        };
        match op {
            "add" => pointer_add(document, path, value()?)?,
            "remove" => {
                pointer_remove(document, path)?;
            }
            "replace" => {
                pointer_remove(document, path)?;
                pointer_add(document, path, value()?)?;
            }
            "move" => {
                let moved = pointer_remove(document, from()?)?;
                pointer_add(document, path, moved)?;
            }
            "copy" => {
                let copied = document
                    .pointer(from()?)
                    .cloned()
                    .ok_or_else(|| format!("patch operation {index}: nothing at from"))?;
                pointer_add(document, path, copied)?;
            }
            "test" => {
                if document.pointer(path) != Some(&value()?) {
                    return Err(format!("patch operation {index}: test at `{path}` failed"));
                }
            }
            other => return Err(format!("patch operation {index}: unknown op `{other}`")),
        }
    }
    Ok(())
}

// ---- the structural diff ----------------------------------------------------------------------

/// The structural diff from `before` to `after`.
pub fn diff(before: &Value, after: &Value) -> ModelDiff {
    let mut changes = Vec::new();
    walk("", before, after, &mut changes);
    ModelDiff { changes }
}

fn join(path: &str, segment: &str) -> String {
    if path.is_empty() {
        segment.to_string()
    } else if segment.starts_with('[') {
        format!("{path}{segment}")
    } else {
        format!("{path}.{segment}")
    }
}

fn walk(path: &str, before: &Value, after: &Value, out: &mut Vec<DiffEntry>) {
    if before == after {
        return;
    }
    match (before, after) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for key in keys {
                let here = join(path, key);
                match (a.get(key), b.get(key)) {
                    (Some(x), Some(y)) => walk(&here, x, y, out),
                    (Some(x), None) => out.push(entry(here, ChangeKind::Removed, Some(x), None)),
                    (None, Some(y)) => out.push(entry(here, ChangeKind::Added, None, Some(y))),
                    (None, None) => {}
                }
            }
        }
        (Value::Array(a), Value::Array(b))
            if a.iter().chain(b.iter()).all(|v| id_of(v).is_some()) =>
        {
            let ids: Vec<&str> = {
                let mut seen = BTreeSet::new();
                a.iter()
                    .chain(b.iter())
                    .filter_map(id_of)
                    .filter(|id| seen.insert(*id))
                    .collect()
            };
            for id in ids {
                let here = join(path, &format!("[id={id}]"));
                let x = a.iter().find(|v| id_of(v) == Some(id));
                let y = b.iter().find(|v| id_of(v) == Some(id));
                match (x, y) {
                    (Some(x), Some(y)) => walk(&here, x, y, out),
                    (Some(x), None) => out.push(entry(here, ChangeKind::Removed, Some(x), None)),
                    (None, Some(y)) => out.push(entry(here, ChangeKind::Added, None, Some(y))),
                    (None, None) => {}
                }
            }
        }
        // A list of strings (capability requirements, effect names) is read as a set: what was
        // added and what was removed, not every index that shifted.
        (Value::Array(a), Value::Array(b)) if a.iter().chain(b.iter()).all(Value::is_string) => {
            for x in a.iter().filter(|x| !b.contains(x)) {
                out.push(entry(join(path, "[]"), ChangeKind::Removed, Some(x), None));
            }
            for y in b.iter().filter(|y| !a.contains(y)) {
                out.push(entry(join(path, "[]"), ChangeKind::Added, None, Some(y)));
            }
            if a.iter().all(|x| b.contains(x)) && b.iter().all(|y| a.contains(y)) {
                out.push(entry(
                    path.to_string(),
                    ChangeKind::Changed,
                    Some(before),
                    Some(after),
                ));
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (index, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                walk(&join(path, &format!("[{index}]")), x, y, out);
            }
        }
        _ => out.push(entry(
            path.to_string(),
            ChangeKind::Changed,
            Some(before),
            Some(after),
        )),
    }
}

fn entry(
    path: String,
    change: ChangeKind,
    before: Option<&Value>,
    after: Option<&Value>,
) -> DiffEntry {
    DiffEntry {
        path,
        change,
        before: before.cloned(),
        after: after.cloned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oral() -> Vec<u8> {
        std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
    }

    fn param(id: &str, value: f64, unit: &str) -> NewParameter {
        NewParameter {
            id: id.into(),
            value,
            unit: unit.into(),
            domain: "positive".into(),
        }
    }

    #[test]
    fn set_initial_changes_one_value_and_the_diff_says_exactly_that() {
        let out = apply_operations(
            &oral(),
            &[TransformOperation::SetInitial {
                parameter: "CL".into(),
                value: 2.5,
            }],
        )
        .unwrap();
        assert_eq!(out.diff.changes.len(), 1, "{:?}", out.diff);
        let change = &out.diff.changes[0];
        assert_eq!(change.path, "scientific_model.parameters[id=CL].value");
        assert_eq!(change.before, Some(json!(4.0)));
        assert_eq!(change.after, Some(json!(2.5)));
    }

    #[test]
    fn a_no_op_is_refused_and_so_is_an_unknown_parameter() {
        let same = apply_operations(
            &oral(),
            &[TransformOperation::SetInitial {
                parameter: "CL".into(),
                value: 4.0,
            }],
        )
        .unwrap_err();
        assert!(same.message.contains("change nothing"), "{same}");
        let unknown = apply_operations(
            &oral(),
            &[TransformOperation::SetInitial {
                parameter: "CLX".into(),
                value: 1.0,
            }],
        )
        .unwrap_err();
        assert_eq!(unknown.operation, Some(0));
        assert!(unknown.message.contains("CLX"), "{unknown}");
    }

    #[test]
    fn add_peripheral_turns_the_oral_model_into_a_compiling_two_compartment_model() {
        let out = apply_operations(
            &oral(),
            &[TransformOperation::AddPeripheral {
                clearance: param("Q", 2.0, "L/h"),
                volume: param("VP", 40.0, "L"),
            }],
        )
        .unwrap();
        let package: Value = serde_json::from_slice(&out.bytes).unwrap();
        let component = &package["scientific_model"]["components"][0];
        assert_eq!(component["kind"], "mammillary_linear");
        assert_eq!(component["central_clearance"], "CL_i");
        assert_eq!(component["dosing"]["depots"][0]["rate_constant"], "Ka_i");
        assert_eq!(component["peripherals"][0]["clearance"], "Q_i");
        let capabilities = package["capability_requirements"].as_array().unwrap();
        assert!(capabilities.contains(&json!("pk.mammillary_n_compartment")));
        assert!(!capabilities.contains(&json!("pk.one_compartment")));
        // The diff names the capabilities removed and added, not the indices that shifted.
        let listed: Vec<(&str, ChangeKind, Option<&Value>)> = out
            .diff
            .changes
            .iter()
            .filter(|c| c.path.starts_with("capability_requirements"))
            .map(|c| {
                (
                    c.path.as_str(),
                    c.change,
                    c.before.as_ref().or(c.after.as_ref()),
                )
            })
            .collect();
        assert!(listed.contains(&(
            "capability_requirements[]",
            ChangeKind::Removed,
            Some(&json!("pk.one_compartment"))
        )));
        assert!(listed.contains(&(
            "capability_requirements[]",
            ChangeKind::Added,
            Some(&json!("pk.depot_absorption"))
        )));
        // A second peripheral on the result is a three-compartment model.
        let three = apply_operations(
            &out.bytes,
            &[TransformOperation::AddPeripheral {
                clearance: param("Q2", 1.0, "L/h"),
                volume: param("VP2", 60.0, "L"),
            }],
        )
        .unwrap();
        let package: Value = serde_json::from_slice(&three.bytes).unwrap();
        assert_eq!(
            package["scientific_model"]["components"][0]["peripherals"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        // A clashing id is refused by name.
        let clash = apply_operations(
            &oral(),
            &[TransformOperation::AddPeripheral {
                clearance: param("V", 2.0, "L/h"),
                volume: param("VP", 40.0, "L"),
            }],
        )
        .unwrap_err();
        assert!(clash.message.contains("`V` is already declared"), "{clash}");
    }

    #[test]
    fn set_residual_error_drops_the_parameter_no_likelihood_reads() {
        let out = apply_operations(
            &oral(),
            &[TransformOperation::SetResidualError {
                endpoint: "DV".into(),
                likelihood: json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}),
                new_parameters: vec![],
            }],
        )
        .unwrap();
        let package: Value = serde_json::from_slice(&out.bytes).unwrap();
        let ids: Vec<&str> = package["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(id_of)
            .collect();
        assert!(!ids.contains(&"SIGMA_ADD") && ids.contains(&"SIGMA_PROP"));
        let refused = apply_operations(
            &oral(),
            &[TransformOperation::SetResidualError {
                endpoint: "DV".into(),
                likelihood: json!({"kind": "log_normal", "sigma_log": "SIGMA_PROP"}),
                new_parameters: vec![],
            }],
        )
        .unwrap_err();
        assert!(
            refused.message.contains("built-in normal kinds"),
            "{refused}"
        );
    }

    #[test]
    fn a_covariate_effect_multiplies_the_individual_parameter_and_compiles() {
        let out = apply_operations(
            &oral(),
            &[TransformOperation::AddCovariateEffect {
                individual_parameter: "CL_i".into(),
                covariate: "WT".into(),
                form: CovariateForm::Power,
                reference: 70.0,
                coefficient: NewParameter {
                    id: "THETA_WT_CL".into(),
                    value: 0.75,
                    unit: "1".into(),
                    domain: "real".into(),
                },
            }],
        )
        .unwrap();
        let package: Value = serde_json::from_slice(&out.bytes).unwrap();
        let args = package["scientific_model"]["individual_parameters"][0]["expression"]["args"]
            .as_array()
            .unwrap();
        assert_eq!(args.last().unwrap()["op"], "pow");
    }

    #[test]
    fn a_json_patch_applies_rfc_6902_and_a_patch_that_breaks_the_model_is_refused() {
        let out = apply_operations(
            &oral(),
            &[TransformOperation::JsonPatch {
                patch: vec![
                    json!({"op": "test", "path": "/scientific_model/parameters/0/id", "value": "CL"}),
                    json!({"op": "replace", "path": "/scientific_model/parameters/0/value", "value": 3.0}),
                ],
            }],
        )
        .unwrap();
        assert_eq!(out.diff.changes.len(), 1);
        let broken = apply_operations(
            &oral(),
            &[TransformOperation::JsonPatch {
                patch: vec![json!({"op": "remove", "path": "/scientific_model/parameters/0"})],
            }],
        )
        .unwrap_err();
        assert_eq!(broken.operation, None, "{broken}");
        assert!(broken.message.contains("does not"), "{broken}");
    }

    #[test]
    fn set_covariance_writes_both_triangles() {
        let out = apply_operations(
            &oral(),
            &[TransformOperation::SetCovariance {
                row: "ETA_CL".into(),
                column: "ETA_V".into(),
                value: 0.02,
            }],
        )
        .unwrap();
        let package: Value = serde_json::from_slice(&out.bytes).unwrap();
        let c = &package["scientific_model"]["random_effects"][0]["covariance"];
        assert_eq!(c[0][1], json!(0.02));
        assert_eq!(c[1][0], json!(0.02));
    }
}
