//! Running the calls and recording what each did.

use crate::module::{Module, MACRO_API_VERSION};
use crate::source::{owns, LoadedSource, ModuleCall};
use mantra_authoring::expression_text::{parse_value, Declarations};
use mantra_authoring::{apply_operations, package_document, Gate, TransformOperation};
use mantra_interop::bundle::compute_sha256;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const MODEL_EXPANSION_SCHEMA: &str = "mantra.model-expansion/v1alpha1";

/// The most operations one call may return, and the most bytes they may take as JSON.
const MAX_OPERATIONS: usize = 2_000;
const MAX_OUTPUT_BYTES: usize = 4 << 20;

/// What an expansion did, call by call (`mantra model expand --report`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra model expansion")]
pub struct ExpansionReport {
    /// Always `mantra.model-expansion/v1alpha1`.
    pub schema_version: String,
    /// The version of MANTRA that expanded the source, and its embedded Lua.
    pub mantra_version: String,
    pub lua_version: String,
    pub macro_api_version: i64,
    /// The SHA-256 of the source document's bytes.
    pub source_sha256: String,
    pub base_sha256: String,
    pub modules: Vec<ModuleUsed>,
    /// One digest of everything the expansion read: the source, the base model and the modules.
    /// It names the provenance, as the model's semantic hash names the science: the same model
    /// written by hand has the second and not the first.
    pub expansion_sha256: String,
    pub calls: Vec<CallExpansion>,
    pub model: ExpandedModel,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModuleUsed {
    pub id: String,
    pub version: String,
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CallExpansion {
    pub namespace: String,
    pub module: String,
    pub version: String,
    /// The arguments the module read, defaults included, each number in the module's unit.
    pub arguments: Map<String, Value>,
    /// The operations it returned, every expression as the typed graph.
    pub operations: Vec<TransformOperation>,
    /// The declarations the call added, changed and removed, as `parameters[ABS_D1]`.
    pub added: Vec<String>,
    pub changed: Vec<String>,
    pub removed: Vec<String>,
}

/// The package the expansion wrote.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExpandedModel {
    pub id: String,
    pub sha256: String,
    pub semantic_hash: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Expansion {
    /// The expanded model package.
    pub model: Vec<u8>,
    pub report: ExpansionReport,
}

/// Expands a source. Everything is run twice, in fresh Lua states, and an answer that moved is
/// refused.
pub fn expand(source: &LoadedSource) -> Result<Expansion, String> {
    let first = expand_once(source)?;
    if expand_once(source)? != first {
        return Err(
            "the source expands to a different model when it is run again: a module's answer depends on something other than its arguments"
                .into(),
        );
    }
    Ok(first)
}

fn expand_once(loaded: &LoadedSource) -> Result<Expansion, String> {
    let source = &loaded.source;
    let mut modules = Vec::new();
    for (named, text) in source.modules.iter().zip(&loaded.modules) {
        let module = Module::load(text, &named.path)?;
        let own = &module.declaration;
        if own.id != named.id || own.version != named.version {
            return Err(format!(
                "module `{}` {}: {} says it is `{}` {}",
                named.id, named.version, named.path, own.id, own.version
            ));
        }
        modules.push(module);
    }
    let mut document = package_document(&loaded.base, Gate::Load).map_err(|e| e.to_string())?;
    let compiles = |document: &Value| -> Result<(), String> {
        serde_json::from_value::<mantra_model::ModelPackage>(document.clone())
            .map_err(|e| e.to_string())?
            .compile()
            .map(drop)
            .map_err(|e| e.to_string())
    };
    let mut compiled = compiles(&document).is_ok();
    // The call that left a model which compiled no longer compiling.
    let mut broke: Option<String> = None;
    let mut calls = Vec::new();
    for call in &source.calls {
        let index = source
            .modules
            .iter()
            .position(|m| m.id == call.module)
            .ok_or_else(|| format!("no module `{}`", call.module))?;
        let module = &modules[index];
        let at = format!(
            "call `{}` (module `{}` {})",
            call.namespace, call.module, module.declaration.version
        );
        calls.push(run_call(module, call, &mut document).map_err(|e| format!("{at}: {e}"))?);
        let compiles_now = compiles(&document).is_ok();
        if compiled && !compiles_now {
            broke = Some(at);
        } else if compiles_now {
            broke = None;
        }
        compiled = compiles_now;
    }
    let package: mantra_model::ModelPackage =
        serde_json::from_value(document.clone()).map_err(|e| e.to_string())?;
    if let Err(error) = compiles(&document) {
        return Err(format!(
            "{}the expanded model does not compile: {error}",
            broke.map(|at| format!("{at}: ")).unwrap_or_default()
        ));
    }
    let mut model = serde_json::to_vec_pretty(&package).map_err(|e| e.to_string())?;
    model.push(b'\n');
    let source_sha256 = compute_sha256(&loaded.bytes);
    let mut read = vec![source_sha256.as_str(), source.base.sha256.as_str()];
    read.extend(source.modules.iter().map(|m| m.sha256.as_str()));
    let expansion_sha256 = compute_sha256(read.join("\n").to_ascii_lowercase().as_bytes());
    let report = ExpansionReport {
        schema_version: MODEL_EXPANSION_SCHEMA.into(),
        mantra_version: env!("CARGO_PKG_VERSION").into(),
        lua_version: mantra_lua::lua_version(),
        macro_api_version: MACRO_API_VERSION,
        base_sha256: source.base.sha256.clone(),
        modules: source
            .modules
            .iter()
            .map(|m| ModuleUsed {
                id: m.id.clone(),
                version: m.version.clone(),
                path: m.path.clone(),
                sha256: m.sha256.clone(),
            })
            .collect(),
        expansion_sha256,
        source_sha256,
        calls,
        model: ExpandedModel {
            id: package.scientific_model.id.0.clone(),
            sha256: compute_sha256(&model),
            semantic_hash: package.semantic_hash().map_err(|e| e.to_string())?,
        },
    };
    Ok(Expansion { model, report })
}

fn run_call(
    module: &Module,
    call: &ModuleCall,
    document: &mut Value,
) -> Result<CallExpansion, String> {
    let before = declared(&document["scientific_model"]);
    let ids: BTreeSet<String> = before.values().filter_map(|d| d.id.clone()).collect();
    if let Some(absent) = call.changes.iter().find(|c| !ids.contains(*c)) {
        return Err(format!(
            "`changes` names `{absent}`, which the model does not declare"
        ));
    }
    let kinds = &module.declaration.component_kinds;
    let component = document["scientific_model"]["components"][0]["kind"]
        .as_str()
        .unwrap_or("none");
    if !kinds.is_empty() && !kinds.iter().any(|k| k == component) {
        return Err(format!(
            "the module extends a component of kind {}; the model's is {component}",
            kinds.join(" or ")
        ));
    }
    let arguments = module.arguments(&call.arguments, &ids)?;
    let context = json!({
        "namespace": call.namespace,
        "model": document["scientific_model"],
    });
    let answer = module.expand(&context, &arguments)?;
    let size = serde_json::to_vec(&answer)
        .map_err(|e| e.to_string())?
        .len();
    let Value::Array(items) = answer else {
        return Err("expand answered no list of operations".into());
    };
    if items.is_empty() {
        return Err("expand returned no operation".into());
    }
    if items.len() > MAX_OPERATIONS || size > MAX_OUTPUT_BYTES {
        return Err(format!(
            "expand returned {} operations in {size} bytes; the limits are {MAX_OPERATIONS} and {MAX_OUTPUT_BYTES}",
            items.len()
        ));
    }
    let mut operations = Vec::new();
    for (index, mut item) in items.into_iter().enumerate() {
        let at = format!(
            "operation {} (`{}`)",
            index + 1,
            item["kind"].as_str().unwrap_or("no kind")
        );
        read_texts(
            &mut item,
            &Declarations::of_value(&document["scientific_model"]),
        )
        .map_err(|e| format!("{at}: {e}"))?;
        let operation: TransformOperation = serde_json::from_value(item)
            .map_err(|e| format!("{at} is not one of MANTRA's operations: {e}"))?;
        if matches!(operation, TransformOperation::JsonPatch { .. }) {
            return Err(format!(
                "{at}: a module returns typed operations; an untyped patch names nothing it declares"
            ));
        }
        let bytes = serde_json::to_vec(document).map_err(|e| e.to_string())?;
        let step = apply_operations(&bytes, std::slice::from_ref(&operation), Gate::Load)
            .map_err(|e| format!("{at}: {}", e.message))?;
        *document = serde_json::from_slice(&step.bytes).map_err(|e| e.to_string())?;
        operations.push(operation);
    }
    let after = declared(&document["scientific_model"]);
    let mut out = CallExpansion {
        namespace: call.namespace.clone(),
        module: call.module.clone(),
        version: module.declaration.version.clone(),
        arguments,
        operations,
        added: Vec::new(),
        changed: Vec::new(),
        removed: Vec::new(),
    };
    let may_change = |label: &str, id: &Option<String>| {
        let name = id.as_deref().unwrap_or(label);
        if call.changes.iter().any(|c| c == name) {
            Ok(())
        } else {
            Err(format!(
                "it changes `{name}` ({label}), which the call does not list under `changes`"
            ))
        }
    };
    for (label, declaration) in &before {
        match after.get(label) {
            None => {
                may_change(label, &declaration.id)?;
                out.removed.push(label.clone());
            }
            Some(now) if now.value != declaration.value => {
                may_change(label, &declaration.id)?;
                out.changed.push(label.clone());
            }
            Some(_) => {}
        }
    }
    for (label, declaration) in &after {
        if before.contains_key(label) {
            continue;
        }
        if let Some(id) = declaration
            .id
            .as_ref()
            .filter(|id| !owns(&call.namespace, id))
        {
            return Err(format!(
                "it adds `{id}` ({label}) outside its namespace; an id it adds starts `{}_`",
                call.namespace
            ));
        }
        out.added.push(label.clone());
    }
    Ok(out)
}

/// Replaces every `{"expression_text": "CL * exp(ETA)"}` by the typed expression it is, its bare
/// names read against what the model declares when the operation runs.
fn read_texts(value: &mut Value, declarations: &Declarations) -> Result<(), String> {
    match value {
        Value::Object(fields) => {
            if let (1, Some(text)) = (fields.len(), fields.get("expression_text")) {
                let text = text
                    .as_str()
                    .ok_or("expression_text is a string".to_string())?;
                *value = parse_value(text, declarations)
                    .map_err(|e| format!("`{text}`, column {}: {}", e.column, e.message))?;
                return Ok(());
            }
            fields
                .values_mut()
                .try_for_each(|item| read_texts(item, declarations))
        }
        Value::Array(items) => items
            .iter_mut()
            .try_for_each(|item| read_texts(item, declarations)),
        _ => Ok(()),
    }
}

struct Declared {
    id: Option<String>,
    value: Value,
}

/// Every declaration of a scientific model by a label that names it (`parameters[CL]`), and every
/// random effect beside the block that holds it.
fn declared(model: &Value) -> BTreeMap<String, Declared> {
    fn put(out: &mut BTreeMap<String, Declared>, key: &str, value: &Value) {
        let Value::Array(items) = value else {
            let entry = Declared {
                id: None,
                value: value.clone(),
            };
            out.insert(key.to_string(), entry);
            return;
        };
        for (index, item) in items.iter().enumerate() {
            let id = ["id", "covariate"]
                .iter()
                .find_map(|field| item[*field].as_str())
                .map(String::from);
            let label = match &id {
                Some(id) => format!("{key}[{id}]"),
                None => format!("{key}[{index}]"),
            };
            let entry = Declared {
                id,
                value: item.clone(),
            };
            out.insert(label, entry);
        }
    }
    let mut out = BTreeMap::new();
    for (key, value) in model.as_object().into_iter().flatten() {
        match value {
            // The model's own name is no declaration of it.
            _ if key == "id" => {}
            Value::Object(fields) => fields
                .iter()
                .for_each(|(field, value)| put(&mut out, &format!("{key}.{field}"), value)),
            other => put(&mut out, key, other),
        }
    }
    for block in model["random_effects"].as_array().into_iter().flatten() {
        for effect in block["effects"].as_array().into_iter().flatten() {
            if let Some(id) = effect.as_str() {
                let entry = Declared {
                    id: Some(id.to_string()),
                    value: Value::Null,
                };
                out.insert(format!("effects[{id}]"), entry);
            }
        }
    }
    out
}
