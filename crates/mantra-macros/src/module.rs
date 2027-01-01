//! A module: what it declares of itself, and its arguments read against that.
//!
//! ```lua
//! api_version = 1
//! module = {
//!   id = "k0ka", version = "1.0.0",
//!   component_kinds = { "mammillary_linear" },
//!   arguments = {
//!     { name = "duration", type = "number", unit = "h" },
//!     { name = "depot", type = "string", default = "depot" },
//!   },
//! }
//! function expand(context, arguments) return { ... } end
//! ```

use mantra_lua::{Determinism, Limits, Sandbox, Value as Lua};
use mantra_types::units::engine;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const MACRO_API_VERSION: i64 = 1;

/// 64 MiB and a hundred million instructions a call.
const LIMITS: Limits = Limits {
    memory_bytes: 64 << 20,
    kilo_instructions: 100_000,
};

/// What a module says of itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModuleDeclaration {
    pub id: String,
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The structural component kinds the module knows how to extend; none given, any.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub component_kinds: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments: Vec<ArgumentSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArgumentSpec {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: ArgumentKind,
    /// A `number`'s unit (`1` where it has no dimension); required for one and refused for any
    /// other type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// The value where a call gives none; without a default the argument is required. A
    /// number's is in `unit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
    /// The values a `string` may take; none given, any.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub values: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArgumentKind {
    /// A value with a unit, given as `{"value": ..., "unit": ...}` in a unit equal to the
    /// module's; the module reads the number.
    Number,
    Integer,
    Boolean,
    String,
    /// The id of something the model declares when the call runs.
    Declaration,
}

pub(crate) struct Module {
    pub declaration: ModuleDeclaration,
    sandbox: Sandbox,
}

impl Module {
    /// Runs a module's text once and reads its declaration.
    pub fn load(text: &str, file: &str) -> Result<Self, String> {
        let sandbox = Sandbox::load(text, file, LIMITS, Determinism::Ordered)?;
        match sandbox.global("api_version")? {
            Lua::Integer(MACRO_API_VERSION) => {}
            Lua::Integer(other) => {
                return Err(format!(
                    "{file} declares `api_version = {other}`; this MANTRA expands version {MACRO_API_VERSION}"
                ))
            }
            _ => {
                return Err(format!(
                    "{file} declares no `api_version = {MACRO_API_VERSION}`"
                ))
            }
        }
        let table = sandbox.global("module")?;
        if !matches!(table, Lua::Table(_)) {
            if matches!(sandbox.global("extension")?, Lua::Table(_)) {
                return Err(format!(
                    "{file} is a language extension and no package macro: list it under \
                     `extensions`, and name it in a document's `Use DSL extension` row"
                ));
            }
            return Err(format!(
                "{file} declares no `module` table (its id, version and arguments)"
            ));
        }
        let declaration: ModuleDeclaration =
            serde_json::from_value(Sandbox::json_of(&table, "module")?)
                .map_err(|e| format!("{file}: module: {e}"))?;
        if !sandbox
            .defines("expand")
            .map_err(|e| format!("{file}: {e}"))?
        {
            return Err(format!("{file} defines no `expand(context, arguments)`"));
        }
        let mut names = BTreeSet::new();
        for argument in &declaration.arguments {
            let at = format!("{file}: argument `{}`", argument.name);
            if !names.insert(argument.name.as_str()) {
                return Err(format!("{at} is declared twice"));
            }
            match (argument.kind, &argument.unit) {
                (ArgumentKind::Number, None) => {
                    return Err(format!(
                        "{at}: a number declares its unit (`1` where it has no dimension)"
                    ))
                }
                (ArgumentKind::Number, Some(unit)) => {
                    engine().signature(unit).map_err(|e| format!("{at}: {e}"))?;
                }
                (_, Some(_)) => return Err(format!("{at}: only a number has a unit")),
                (_, None) => {}
            }
            if !argument.values.is_empty() && argument.kind != ArgumentKind::String {
                return Err(format!("{at}: only a string has `values`"));
            }
            if let Some(default) = &argument.default {
                argument
                    .read_bare(default)
                    .map_err(|e| format!("{at}: default: {e}"))?;
            }
        }
        Ok(Self {
            declaration,
            sandbox,
        })
    }

    /// The arguments of a call, each of the declared type, defaults filled in, none unknown.
    pub fn arguments(
        &self,
        given: &BTreeMap<String, Value>,
        declared: &BTreeSet<String>,
    ) -> Result<Map<String, Value>, String> {
        let specs = &self.declaration.arguments;
        if let Some(unknown) = given.keys().find(|k| specs.iter().all(|s| s.name != **k)) {
            let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
            return Err(format!(
                "the module takes no argument `{unknown}`; it takes {}",
                if names.is_empty() {
                    "none".to_string()
                } else {
                    names.join(", ")
                }
            ));
        }
        let mut out = Map::new();
        for spec in specs {
            let at = |e: String| format!("argument `{}`: {e}", spec.name);
            let value = match (given.get(&spec.name), &spec.default) {
                (Some(value), _) => spec.read(value).map_err(at)?,
                (None, Some(default)) => default.clone(),
                (None, None) => return Err(at("is required".into())),
            };
            if spec.kind == ArgumentKind::Declaration
                && !value.as_str().is_some_and(|id| declared.contains(id))
            {
                return Err(at(format!("the model declares no {value}")));
            }
            out.insert(spec.name.clone(), value);
        }
        Ok(out)
    }

    /// What `expand` answered, as JSON.
    pub fn expand(&self, context: &Value, arguments: &Map<String, Value>) -> Result<Value, String> {
        let context = self.sandbox.lua_of(context)?;
        let arguments = self.sandbox.lua_of(&Value::Object(arguments.clone()))?;
        let answer = self.sandbox.call("expand", (context, arguments))?;
        Sandbox::json_of(&answer, "expand")
    }
}

/// What a module's text says of itself.
pub fn declaration(text: &str, file: &str) -> Result<ModuleDeclaration, String> {
    Module::load(text, file).map(|module| module.declaration)
}

impl ArgumentSpec {
    /// A call's value.
    fn read(&self, value: &Value) -> Result<Value, String> {
        if self.kind != ArgumentKind::Number {
            return self.read_bare(value);
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Quantity {
            value: f64,
            unit: String,
        }
        let unit = self.unit.as_deref().unwrap_or("1");
        let quantity: Quantity = serde_json::from_value(value.clone()).map_err(|_| {
            format!(
                "{value} is not a number with its unit, {{\"value\": 1.0, \"unit\": \"{unit}\"}}"
            )
        })?;
        let signature = |symbol: &str| engine().signature(symbol).map_err(|e| e.to_string());
        if !signature(&quantity.unit)?.agrees(&signature(unit)?, 1e-12) {
            return Err(format!(
                "is in `{}`; the module reads it in `{unit}`, and an argument is never converted",
                quantity.unit
            ));
        }
        Ok(json!(quantity.value))
    }

    /// A default, or a call's value of a type without a unit.
    fn read_bare(&self, value: &Value) -> Result<Value, String> {
        let (fits, word) = match self.kind {
            ArgumentKind::Number => (value.is_number(), "a number"),
            ArgumentKind::Integer => (value.is_i64(), "an integer"),
            ArgumentKind::Boolean => (value.is_boolean(), "true or false"),
            ArgumentKind::String => (value.is_string(), "a string"),
            ArgumentKind::Declaration => (value.is_string(), "the id of a declaration"),
        };
        if !fits {
            return Err(format!("{value} is not {word}"));
        }
        if !self.values.is_empty() && !self.values.iter().any(|v| value == v.as_str()) {
            return Err(format!("{value} is not one of {}", self.values.join(", ")));
        }
        Ok(value.clone())
    }
}
