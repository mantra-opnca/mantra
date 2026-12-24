//! The document catalog: one entry per registered contract.
//!
//! An entry is declared where its type is visible (`mantra-cli`'s `document_catalog.rs`, the
//! list `mantra schema` writes from). It states the contract's role, whether a person builds it
//! here, which owner judges it beyond shape, what context that owner can check it against, and
//! which command arguments consume it. A document is identified by an explicit key or by its
//! version field; two entries sharing a version are reported as ambiguous, never decided by order,
//! and a file name is never read.

use crate::diagnostic::{Diagnostic, Layer};
use crate::hints::Hints;
use crate::schema::{SchemaGraph, Unsupported};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::OnceLock;

/// What a contract is for.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Written by a person (or this service) and read by a command.
    Input,
    /// Written by a command; read back by commands too, never authored here.
    Output,
    /// Read and written by commands alike (a plot specification, a theme, a model package).
    Both,
    /// A record a command keeps (a project manifest, a job record); read-only here.
    Record,
    /// One line of an NDJSON stream.
    StreamRow,
    /// The first line of an NDJSON stream.
    StreamHeader,
    /// A version kept only so older documents still read.
    Legacy,
}

impl Role {
    pub fn word(self) -> &'static str {
        match self {
            Role::Input => "input",
            Role::Output => "output",
            Role::Both => "both",
            Role::Record => "record",
            Role::StreamRow => "stream_row",
            Role::StreamHeader => "stream_header",
            Role::Legacy => "legacy",
        }
    }

    pub fn is_stream(self) -> bool {
        matches!(self, Role::StreamRow | Role::StreamHeader)
    }
}

/// How an entry is built, as registered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Declared {
    /// Through the generic draft operations.
    Generic,
    /// Through its own command, whose vocabulary the generic operations do not replace.
    Specialized(&'static str),
    /// Never authored here; shown and checked only.
    ReadOnly(&'static str),
}

/// How an entry is built, as the service finds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Authoring {
    /// `mantra document new|set|...|export`.
    Generic,
    /// Built by `command`; `document show` and `check` still read it.
    Specialized { command: String },
    /// Shown and checked only, with the reason.
    ReadOnly { reason: String },
    /// Registered for building, but its schema uses what the service cannot guide: refused by
    /// name until the vocabulary is supported.
    Refused { reason: String },
}

/// An artifact an owner can check a document against, supplied as `--context NAME=PATH`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContextRole {
    pub name: String,
    pub description: String,
}

impl ContextRole {
    pub fn new(name: &str, description: &str) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
        }
    }
}

/// A command argument that reads the contract.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Consumer {
    /// The command as the spec names it (`vpc`, `plot render`).
    pub command: String,
    /// The argument id as the spec names it (`request`, `spec`).
    pub argument: String,
    /// The argument as a command line writes it (`--op`, `<SPEC>`), where that is not `--` and the
    /// id. For text only; a client reads the spec's own flag by the id.
    #[serde(skip)]
    pub written: Option<String>,
}

impl Consumer {
    /// `command` `*` stands for every command with an argument of that id (`*` `model`: every
    /// `--model`).
    pub fn new(command: &str, argument: &str) -> Self {
        Self {
            command: command.into(),
            argument: argument.into(),
            written: None,
        }
    }

    /// The argument as a command line writes it.
    pub fn flag(&self) -> String {
        self.written
            .clone()
            .unwrap_or_else(|| format!("--{}", self.argument.replace('_', "-")))
    }

    pub fn matches(&self, command: &str, argument: &str) -> bool {
        (self.command == "*" || self.command == command) && self.argument == argument
    }

    pub fn reads_command(&self, command: &str) -> bool {
        self.command == "*" || self.command == command
    }
}

/// The artifacts supplied for the context layer, by role name.
#[derive(Debug, Clone, Default)]
pub struct Context {
    pub supplied: BTreeMap<String, PathBuf>,
}

/// What the typed reader made of a document.
#[derive(Debug, Clone, Default)]
pub struct Typed {
    /// A notice the owner's reader gives (a migration it performed in memory).
    pub notices: Vec<String>,
}

pub type TypedFn = Box<dyn Fn(&Value) -> Result<Typed, String> + Send + Sync>;
pub type ProblemsFn = Box<dyn Fn(&Value) -> Vec<Diagnostic> + Send + Sync>;
pub type ContextFn = Box<dyn Fn(&Value, &Context) -> Result<Vec<Diagnostic>, String> + Send + Sync>;
pub type MigrateFn = Box<dyn Fn(&Value) -> Result<Value, String> + Send + Sync>;

/// The owner's functions an entry calls: never a copy of the owner's rules.
#[derive(Default)]
pub struct Owner {
    /// The owner's own reader, where it does more than the type's deserializer (a version
    /// dispatch, a migration in memory).
    pub typed: Option<TypedFn>,
    /// The owner's validation of the document alone.
    pub standalone: Option<ProblemsFn>,
    /// The owner's checks against supplied artifacts.
    pub context: Option<ContextFn>,
    /// The owner's migration of an older version to the current one.
    pub migrate: Option<MigrateFn>,
}

/// One registered contract.
pub struct Entry {
    /// The stable catalog key: the schema file's stem (`data-binding`).
    pub key: String,
    pub title: String,
    pub schema_id: String,
    pub role: Role,
    /// The Rust type the schema is generated from.
    pub owner_type: String,
    pub schema: Value,
    pub legacy_versions: Vec<String>,
    pub declared: Declared,
    /// The type's deserializer: the typed layer of every entry.
    pub deserialize: Option<TypedFn>,
    pub owner: Owner,
    pub context: Vec<ContextRole>,
    pub consumers: Vec<Consumer>,
    pub hints: Hints,
    graph: OnceLock<SchemaGraph>,
}

impl std::fmt::Debug for Entry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Entry").field("key", &self.key).finish()
    }
}

impl Entry {
    pub fn new(key: &str, role: Role, owner_type: &str, schema: Value) -> Self {
        let text = |name: &str| {
            schema
                .get(name)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string()
        };
        Self {
            key: key.into(),
            title: text("title"),
            schema_id: text("$id"),
            role,
            owner_type: owner_type.into(),
            declared: match role {
                Role::Input => Declared::Generic,
                Role::Both => Declared::Generic,
                Role::Output => Declared::ReadOnly("a command writes it"),
                Role::Record => Declared::ReadOnly("a command keeps it"),
                Role::StreamRow | Role::StreamHeader => {
                    Declared::ReadOnly("a line of a stream a command writes")
                }
                Role::Legacy => Declared::ReadOnly("a read-only migration input"),
            },
            schema,
            legacy_versions: Vec::new(),
            deserialize: None,
            owner: Owner::default(),
            context: Vec::new(),
            consumers: Vec::new(),
            hints: Hints::default(),
            graph: OnceLock::new(),
        }
    }

    pub fn graph(&self) -> &SchemaGraph {
        self.graph
            .get_or_init(|| SchemaGraph::new(self.schema.clone()))
    }

    /// How the entry is built, with a registered generic route refused where its schema uses
    /// what the service cannot guide.
    pub fn authoring(&self) -> Authoring {
        match &self.declared {
            Declared::Specialized(command) => Authoring::Specialized {
                command: (*command).into(),
            },
            Declared::ReadOnly(reason) => Authoring::ReadOnly {
                reason: (*reason).into(),
            },
            Declared::Generic => {
                let unsupported = self.graph().unsupported();
                if unsupported.is_empty() {
                    Authoring::Generic
                } else {
                    Authoring::Refused {
                        reason: unsupported_reason(&unsupported),
                    }
                }
            }
        }
    }

    /// The version the registered schema pins, if its root declares one.
    pub fn pinned_version(&self) -> Option<&str> {
        let version = self.schema.get("properties")?.get("schema_version")?;
        version.get("const").and_then(Value::as_str)
    }

    pub fn versions(&self) -> Vec<String> {
        let mut versions = vec![self.schema_id.clone()];
        versions.extend(self.legacy_versions.iter().cloned());
        versions
    }
}

pub fn unsupported_reason(unsupported: &[Unsupported]) -> String {
    let named: Vec<String> = unsupported
        .iter()
        .take(5)
        .map(|u| {
            format!(
                "{} at {}",
                u.keyword,
                if u.pointer.is_empty() {
                    "#"
                } else {
                    &u.pointer
                }
            )
        })
        .collect();
    let more = unsupported.len().saturating_sub(5);
    format!(
        "the schema uses what the builder cannot guide: {}{}",
        named.join(", "),
        if more > 0 {
            format!(" and {more} more")
        } else {
            String::new()
        }
    )
}

/// How a document was identified.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IdentifiedBy {
    /// `--schema KEY`.
    Requested,
    /// Its version field names exactly one entry.
    Version,
    /// Its version field names an older version exactly one entry still reads.
    LegacyVersion,
}

/// A document's entry and how it was found.
#[derive(Debug, Clone)]
pub struct Identified<'a> {
    pub entry: &'a Entry,
    pub by: IdentifiedBy,
    /// The version the document states, where it states one.
    pub version: Option<String>,
}

/// Every registered contract.
pub struct Catalog {
    entries: Vec<Entry>,
}

impl Catalog {
    /// The catalog of `entries`; a key held twice is refused.
    pub fn new(entries: Vec<Entry>) -> Result<Self, String> {
        let mut seen = BTreeMap::new();
        for entry in &entries {
            if seen.insert(entry.key.clone(), ()).is_some() {
                return Err(format!("catalog key {:?} is registered twice", entry.key));
            }
        }
        Ok(Self { entries })
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn get(&self, key: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.key == key)
    }

    /// The entry `key` names, or a refusal listing the nearest keys.
    pub fn require(&self, key: &str) -> Result<&Entry, Diagnostic> {
        self.get(key).ok_or_else(|| {
            let near: Vec<&str> = self
                .entries
                .iter()
                .filter(|e| e.key.contains(key) || key.contains(e.key.as_str()))
                .map(|e| e.key.as_str())
                .take(8)
                .collect();
            Diagnostic::error(
                "unknown_schema",
                Layer::Operation,
                "",
                format!(
                    "no registered contract has the key {key:?}{}",
                    if near.is_empty() {
                        String::new()
                    } else {
                        format!("; did you mean: {}", near.join(", "))
                    }
                ),
            )
            .with_repair("mantra document schemas")
        })
    }

    /// The entries an argument of a command reads.
    pub fn consumed_by(&self, command: &str, argument: &str) -> Vec<&Entry> {
        self.entries
            .iter()
            .filter(|e| {
                e.consumers
                    .iter()
                    .any(|c| c.command == command && c.argument == argument)
            })
            .collect()
    }

    /// The entry a document is, by `requested` key or by its version field.
    pub fn identify<'a>(
        &'a self,
        value: &Value,
        requested: Option<&str>,
    ) -> Result<Identified<'a>, Diagnostic> {
        let version = document_version(value);
        if let Some(key) = requested {
            return Ok(Identified {
                entry: self.require(key)?,
                by: IdentifiedBy::Requested,
                version,
            });
        }
        let Some(stated) = version.clone() else {
            return Err(Diagnostic::error(
                "unidentified",
                Layer::Operation,
                "",
                "the document states no version (`schema_version` or `schema`), so its contract is not known",
            )
            .with_repair("name it with --schema KEY (mantra document schemas lists the keys)"));
        };
        let current: Vec<&Entry> = self
            .entries
            .iter()
            .filter(|e| e.schema_id == stated && !e.role.is_stream())
            .collect();
        let legacy: Vec<&Entry> = self
            .entries
            .iter()
            .filter(|e| e.legacy_versions.contains(&stated))
            .collect();
        let (found, by) = if !current.is_empty() {
            (current, IdentifiedBy::Version)
        } else {
            (legacy, IdentifiedBy::LegacyVersion)
        };
        match found.as_slice() {
            [entry] => Ok(Identified { entry, by, version }),
            [] => Err(Diagnostic::error(
                "unidentified",
                Layer::Operation,
                "/schema_version",
                format!("no registered contract has the version {stated:?}"),
            )
            .with_repair("name it with --schema KEY (mantra document schemas lists the keys)")),
            several => {
                let keys: Vec<&str> = several.iter().map(|e| e.key.as_str()).collect();
                Err(Diagnostic::error(
                    "ambiguous_identification",
                    Layer::Operation,
                    "/schema_version",
                    format!(
                        "the version {stated:?} is held by {} registered contracts: {}",
                        keys.len(),
                        keys.join(", ")
                    ),
                )
                .with_repair(format!("name one with --schema ({})", keys.join(" or "))))
            }
        }
    }
}

/// The version a document states: `schema_version`, else `schema`.
pub fn document_version(value: &Value) -> Option<String> {
    value
        .get("schema_version")
        .or_else(|| value.get("schema"))
        .and_then(Value::as_str)
        .map(String::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn entry(key: &str, id: &str) -> Entry {
        Entry::new(
            key,
            Role::Input,
            "T",
            json!({"$id": id, "type": "object", "properties": {"schema_version": {"const": id}}}),
        )
    }

    #[test]
    fn a_shared_version_is_ambiguous_and_an_explicit_key_decides() {
        let mut legacy = entry("binding", "b/v2");
        legacy.legacy_versions.push("b/v1".into());
        let catalog = Catalog::new(vec![
            entry("stage", "s/v1"),
            entry("stage-record", "s/v1"),
            legacy,
        ])
        .unwrap();
        let err = catalog
            .identify(&json!({"schema_version": "s/v1"}), None)
            .unwrap_err();
        assert_eq!(err.code, "ambiguous_identification");
        assert!(err.message.contains("stage, stage-record"));
        let found = catalog
            .identify(&json!({"schema_version": "s/v1"}), Some("stage-record"))
            .unwrap();
        assert_eq!(found.entry.key, "stage-record");
        let found = catalog
            .identify(&json!({"schema_version": "b/v1"}), None)
            .unwrap();
        assert_eq!(found.by, IdentifiedBy::LegacyVersion);
        assert_eq!(
            catalog.identify(&json!({}), None).unwrap_err().code,
            "unidentified"
        );
        assert!(Catalog::new(vec![entry("a", "x"), entry("a", "y")]).is_err());
    }
}

pub const DOCUMENT_CATALOG_SCHEMA: &str = "mantra.document-catalog/v1alpha1";

/// What an entry's owner contributes beyond its schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OwnerLayers {
    /// A typed reader (the type's deserializer or the owner's own).
    pub typed: bool,
    /// The owner's own reader, beyond the type's deserializer.
    pub owner_reader: bool,
    pub standalone: bool,
    pub context: bool,
    pub migrate: bool,
}

/// One entry, listed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Listing {
    pub key: String,
    pub schema_id: String,
    pub title: String,
    pub role: Role,
    pub authoring: Authoring,
    pub owner_type: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub legacy_versions: Vec<String>,
    pub layers: OwnerLayers,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub context: Vec<ContextRole>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub consumers: Vec<Consumer>,
    /// The fields reachable from the root (each property of each object, once per schema node).
    pub fields: usize,
    /// How many of `fields` carry a description, on the property or on the schema it refers to.
    pub described_fields: usize,
}

/// One schema keyword over the entries listed: where it is used and whether the builder
/// supports it (an unsupported keyword makes its entry's authoring `refused`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KeywordUse {
    /// The keyword; a `format` value as `format:NAME`.
    pub keyword: String,
    pub supported: bool,
    /// Schema nodes that use it, over the entries listed.
    pub nodes: usize,
    /// Entries that use it.
    pub entries: usize,
}

/// `mantra.document-catalog/v1alpha1`: the registered contracts, filtered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CatalogListing {
    pub schema_version: String,
    /// Versions held by more than one entry, with the keys holding each: identified only by an
    /// explicit key.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shared_versions: BTreeMap<String, Vec<String>>,
    pub entries: Vec<Listing>,
    /// Every schema keyword the listed entries use, with its support state.
    pub vocabulary: Vec<KeywordUse>,
}

impl Entry {
    pub fn listing(&self) -> Listing {
        let described = self.graph().described_properties();
        Listing {
            key: self.key.clone(),
            schema_id: self.schema_id.clone(),
            title: self.title.clone(),
            role: self.role,
            authoring: self.authoring(),
            owner_type: self.owner_type.clone(),
            legacy_versions: self.legacy_versions.clone(),
            layers: OwnerLayers {
                typed: self.deserialize.is_some() || self.owner.typed.is_some(),
                owner_reader: self.owner.typed.is_some(),
                standalone: self.owner.standalone.is_some(),
                context: self.owner.context.is_some(),
                migrate: self.owner.migrate.is_some(),
            },
            context: self.context.clone(),
            consumers: self.consumers.clone(),
            fields: described.len(),
            described_fields: described.iter().filter(|(_, d)| *d).count(),
        }
    }
}

impl Catalog {
    /// Versions more than one entry holds.
    pub fn shared_versions(&self) -> BTreeMap<String, Vec<String>> {
        let mut by_version: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for entry in &self.entries {
            by_version
                .entry(entry.schema_id.clone())
                .or_default()
                .push(entry.key.clone());
        }
        by_version.retain(|_, keys| keys.len() > 1);
        by_version
    }

    pub fn listing(&self, keep: impl Fn(&Entry) -> bool) -> CatalogListing {
        let kept: Vec<&Entry> = self.entries.iter().filter(|e| keep(e)).collect();
        let mut vocabulary: BTreeMap<String, KeywordUse> = BTreeMap::new();
        for entry in &kept {
            let graph = entry.graph();
            let unsupported: BTreeSet<String> =
                graph.unsupported().into_iter().map(|u| u.keyword).collect();
            for (keyword, nodes) in graph.keyword_counts() {
                let used = vocabulary
                    .entry(keyword.clone())
                    .or_insert_with(|| KeywordUse {
                        keyword: keyword.clone(),
                        supported: true,
                        nodes: 0,
                        entries: 0,
                    });
                used.nodes += nodes;
                used.entries += 1;
                used.supported &= !unsupported.contains(&keyword);
            }
        }
        CatalogListing {
            schema_version: DOCUMENT_CATALOG_SCHEMA.into(),
            shared_versions: self.shared_versions(),
            entries: kept.into_iter().map(Entry::listing).collect(),
            vocabulary: vocabulary.into_values().collect(),
        }
    }
}
