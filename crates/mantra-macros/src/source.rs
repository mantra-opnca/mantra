//! The source document and the files it pins.

use mantra_interop::bundle::compute_sha256;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};

pub const MODEL_SOURCE_SCHEMA: &str = "mantra.model-source/v1alpha1";

/// A model as it is authored with macros: a base package, the modules, and their calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra model source")]
pub struct ModelSource {
    /// Always `mantra.model-source/v1alpha1`.
    pub schema_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The model package the calls start from. It need not compile; the expanded one must.
    pub base: PinnedFile,
    pub modules: Vec<ModuleRef>,
    /// Applied in this order, each to what the one before it left.
    pub calls: Vec<ModuleCall>,
}

/// A file beside the source document, by its bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PinnedFile {
    /// Relative to the source document, inside its directory.
    pub path: String,
    pub sha256: String,
}

/// A Lua module, by its own id and version and by its bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModuleRef {
    pub id: String,
    pub version: String,
    /// Relative to the source document, inside its directory.
    pub path: String,
    pub sha256: String,
}

/// One use of a module.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModuleCall {
    /// Names the call. Every id the call adds is this name, an underscore and the module's own
    /// word (`ABS_D1`).
    pub namespace: String,
    /// The id of one of `modules`.
    pub module: String,
    /// The module's arguments by name; a number is `{"value": 1.5, "unit": "h"}`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub arguments: BTreeMap<String, Value>,
    /// The existing declarations the call may change or remove, by id. A call that touches any
    /// other is refused.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changes: Vec<String>,
}

/// One file of an authored model, for a bundle to carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthoredFile {
    /// `model_source`, `base_model` or `module`.
    pub kind: &'static str,
    /// Relative to the source document's directory.
    pub path: String,
    pub bytes: Vec<u8>,
}

/// A source document with every file it names read and checked against its digest.
#[derive(Debug, Clone)]
pub struct LoadedSource {
    pub source: ModelSource,
    pub file_name: String,
    pub bytes: Vec<u8>,
    pub base: Vec<u8>,
    /// The modules' text, in the order of `source.modules`.
    pub modules: Vec<String>,
}

impl LoadedSource {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let source: ModelSource = serde_json::from_slice(&bytes)
            .map_err(|e| format!("{} is not a model source: {e}", path.display()))?;
        source.validate()?;
        let directory = path.parent().unwrap_or_else(|| Path::new("."));
        let read = |what: &str, file: &str, sha256: &str| -> Result<Vec<u8>, String> {
            let bytes = std::fs::read(directory.join(file))
                .map_err(|e| format!("{what}: read {file}: {e}"))?;
            let found = compute_sha256(&bytes);
            if !found.eq_ignore_ascii_case(sha256) {
                return Err(format!(
                    "{what}: {file} is not the file the source names (sha256 {found}, the source says {sha256})"
                ));
            }
            Ok(bytes)
        };
        let base = read("base", &source.base.path, &source.base.sha256)?;
        let modules = source
            .modules
            .iter()
            .map(|module| {
                let what = format!("module `{}` {}", module.id, module.version);
                String::from_utf8(read(&what, &module.path, &module.sha256)?)
                    .map_err(|_| format!("{what}: {} is not UTF-8", module.path))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            file_name: path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            source,
            bytes,
            base,
            modules,
        })
    }

    /// A source whose files are at hand: `base` and the modules' text, in the order of
    /// `source.modules`. The digests are those of the files given.
    pub fn of(
        mut source: ModelSource,
        base: Vec<u8>,
        modules: Vec<String>,
    ) -> Result<Self, String> {
        source.base.sha256 = compute_sha256(&base);
        for (named, text) in source.modules.iter_mut().zip(&modules) {
            named.sha256 = compute_sha256(text.as_bytes());
        }
        source.validate()?;
        let mut bytes = serde_json::to_vec_pretty(&source).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        Ok(Self {
            source,
            file_name: "model.source.json".into(),
            bytes,
            base,
            modules,
        })
    }

    /// The source document, the base model and the modules, each at the path the source names it
    /// by: written to one directory, they expand again.
    pub fn files(&self) -> Vec<AuthoredFile> {
        let mut files = vec![
            AuthoredFile {
                kind: "model_source",
                path: self.file_name.clone(),
                bytes: self.bytes.clone(),
            },
            AuthoredFile {
                kind: "base_model",
                path: self.source.base.path.clone(),
                bytes: self.base.clone(),
            },
        ];
        files.extend(
            self.source
                .modules
                .iter()
                .zip(&self.modules)
                .map(|(module, text)| AuthoredFile {
                    kind: "module",
                    path: module.path.clone(),
                    bytes: text.as_bytes().to_vec(),
                }),
        );
        files
    }
}

impl ModelSource {
    fn validate(&self) -> Result<(), String> {
        if self.schema_version != MODEL_SOURCE_SCHEMA {
            return Err(format!(
                "schema_version `{}` is not {MODEL_SOURCE_SCHEMA}",
                self.schema_version
            ));
        }
        if self.calls.is_empty() {
            return Err("calls: a model source calls at least one module".into());
        }
        let mut paths = BTreeSet::new();
        for (what, path) in std::iter::once(("base", &self.base.path))
            .chain(self.modules.iter().map(|m| ("modules", &m.path)))
        {
            let inside = !path.is_empty()
                && !path.contains('\\')
                && Path::new(path)
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)));
            if !inside {
                return Err(format!(
                    "{what}: `{path}` is not a relative path inside the source document's directory"
                ));
            }
            if !paths.insert(path) {
                return Err(format!("{what}: `{path}` is named twice"));
            }
        }
        let mut modules = BTreeSet::new();
        for module in &self.modules {
            if !modules.insert(module.id.as_str()) {
                return Err(format!(
                    "modules: `{}` is named twice; a source uses one version of a module",
                    module.id
                ));
            }
        }
        let mut namespaces: Vec<&str> = Vec::new();
        for call in &self.calls {
            let namespace = call.namespace.as_str();
            let word = namespace.starts_with(|c: char| c.is_ascii_alphabetic())
                && namespace
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
                && !namespace.ends_with('_');
            if !word {
                return Err(format!(
                    "calls: namespace `{namespace}` is not a word (a letter, then letters, digits and inner underscores)"
                ));
            }
            // `A` and `A_B` would both own `A_B_X`.
            if let Some(other) = namespaces.iter().find(|other| {
                **other == namespace || owns(other, namespace) || owns(namespace, other)
            }) {
                return Err(format!(
                    "calls: namespaces `{other}` and `{namespace}` overlap: an id could belong to either"
                ));
            }
            namespaces.push(namespace);
            if !modules.contains(call.module.as_str()) {
                return Err(format!(
                    "calls: `{namespace}` calls `{}`, which `modules` does not name",
                    call.module
                ));
            }
        }
        Ok(())
    }
}

/// Whether `id` is in `namespace`.
pub(crate) fn owns(namespace: &str, id: &str) -> bool {
    id.strip_prefix(namespace)
        .and_then(|rest| rest.strip_prefix('_'))
        .is_some_and(|word| !word.is_empty())
}
