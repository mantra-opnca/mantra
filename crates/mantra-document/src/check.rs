//! Layered checks: what is known about a document, layer by layer, each passed, failed or not run.
//!
//! | layer | authority |
//! | --- | --- |
//! | parse_schema | strict JSON (`lossless`) and the registered schema (`jsonschema`, Draft 2020-12) |
//! | typed_version | the owning type's reader and the versions it supports |
//! | standalone | the owner's validation of the document alone |
//! | context | the owner's checks against artifacts supplied as `--context NAME=PATH` |
//! | execution | never run here: only the consuming command executes |
//!
//! A later layer runs where the earlier one it needs passed: the owner's own rules are read only
//! from a document its reader accepts. A failure in one layer never hides another layer's.

use crate::catalog::{document_version, Catalog, Context, Entry, IdentifiedBy};
use crate::diagnostic::{Diagnostic, Layer};
use crate::lossless;
use crate::schema::SchemaGraph;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub const DOCUMENT_CHECK_SCHEMA: &str = "mantra.document-check/v1alpha1";

/// The state of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LayerState {
    Passed,
    Failed,
    /// Not run, for the report's `reason`.
    NotRun,
}

/// The name of a reported layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LayerName {
    ParseSchema,
    TypedVersion,
    Standalone,
    Context,
    Execution,
}

/// One layer's outcome and findings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LayerReport {
    pub layer: LayerName,
    pub state: LayerState,
    /// Why the layer did not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<Diagnostic>,
}

/// `mantra.document-check/v1alpha1`: every layer of one document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CheckReport {
    pub schema_version: String,
    /// The catalog key the document was checked as.
    pub key: String,
    pub schema_id: String,
    pub identified_by: IdentifiedBy,
    /// The version the document states, where it states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document_version: Option<String>,
    /// The document states an older version its owner still reads.
    pub legacy: bool,
    /// The SHA-256 of the bytes checked.
    pub sha256: String,
    pub layers: Vec<LayerReport>,
    /// No layer that ran failed, and the three layers the export gate needs ran.
    pub passed: bool,
    /// Findings that refuse nothing (a number the text states more exactly than a double holds,
    /// a migration the owner's reader performed in memory).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<Diagnostic>,
}

impl CheckReport {
    pub fn layer(&self, name: LayerName) -> &LayerReport {
        self.layers
            .iter()
            .find(|l| l.layer == name)
            .expect("every report has every layer")
    }

    /// Whether the export gate holds: parse/schema, typed/version and standalone each passed or,
    /// for standalone, the owner has no standalone rule; no supplied context failed.
    pub fn gate(&self) -> bool {
        let ok = |name| {
            matches!(
                self.layer(name).state,
                LayerState::Passed | LayerState::NotRun
            )
        };
        self.layer(LayerName::ParseSchema).state == LayerState::Passed
            && self.layer(LayerName::TypedVersion).state == LayerState::Passed
            && ok(LayerName::Standalone)
            && ok(LayerName::Context)
    }

    /// Every error diagnostic of every layer.
    pub fn errors(&self) -> Vec<&Diagnostic> {
        self.layers
            .iter()
            .flat_map(|l| l.diagnostics.iter())
            .filter(|d| d.is_error())
            .collect()
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The schema layer's diagnostics for a value against a graph.
pub fn schema_diagnostics(graph: &SchemaGraph, value: &Value) -> Vec<Diagnostic> {
    match graph.errors(value) {
        Ok(found) => found
            .into_iter()
            .map(|f| {
                Diagnostic::error(f.code, Layer::ParseSchema, &f.instance_pointer, f.message)
                    .with_schema_pointer(f.schema_pointer)
            })
            .collect(),
        Err(message) => vec![Diagnostic::error(
            "schema_unusable",
            Layer::ParseSchema,
            "",
            format!("the registered schema does not compile: {message}"),
        )],
    }
}

/// Checks `bytes` as the entry `requested` names, or as the entry its version identifies.
pub fn check_bytes(
    catalog: &Catalog,
    bytes: &[u8],
    requested: Option<&str>,
    context: &Context,
) -> Result<CheckReport, Diagnostic> {
    if let Some(key) = requested {
        let entry = catalog.require(key)?;
        if entry.role.is_stream() {
            return Ok(check_stream(entry, bytes));
        }
    }
    let sha256 = sha256_hex(bytes);
    let (value, notices) = match lossless::parse(bytes) {
        Ok(parsed) => parsed,
        Err(errors) => {
            // Nothing can be identified from what does not parse, unless a key was named.
            let Some(key) = requested else {
                return Err(errors
                    .into_iter()
                    .next()
                    .expect("a refusal names a finding"));
            };
            let entry = catalog.require(key)?;
            return Ok(unparsed_report(entry, sha256, errors));
        }
    };
    let identified = catalog.identify(&value, requested)?;
    Ok(check_value(
        identified.entry,
        &value,
        identified.by,
        sha256,
        notices,
        context,
    ))
}

fn unparsed_report(entry: &Entry, sha256: String, errors: Vec<Diagnostic>) -> CheckReport {
    let after = || "the document does not parse";
    CheckReport {
        schema_version: DOCUMENT_CHECK_SCHEMA.into(),
        key: entry.key.clone(),
        schema_id: entry.schema_id.clone(),
        identified_by: IdentifiedBy::Requested,
        document_version: None,
        legacy: false,
        sha256,
        layers: vec![
            LayerReport {
                layer: LayerName::ParseSchema,
                state: LayerState::Failed,
                reason: None,
                diagnostics: errors,
            },
            not_run(LayerName::TypedVersion, after()),
            not_run(LayerName::Standalone, after()),
            not_run(LayerName::Context, after()),
            execution(entry),
        ],
        passed: false,
        notices: Vec::new(),
    }
}

fn not_run(layer: LayerName, reason: impl Into<String>) -> LayerReport {
    LayerReport {
        layer,
        state: LayerState::NotRun,
        reason: Some(reason.into()),
        diagnostics: Vec::new(),
    }
}

fn execution(entry: &Entry) -> LayerReport {
    let consumers: Vec<String> = entry
        .consumers
        .iter()
        .map(|c| format!("mantra {} --{}", c.command, c.argument.replace('_', "-")))
        .collect();
    not_run(
        LayerName::Execution,
        if consumers.is_empty() {
            "performed only by the command that consumes the document; a passed check is not a run"
                .into()
        } else {
            format!(
                "performed only by the consuming command ({}); a passed check is not a run",
                consumers.join(", ")
            )
        },
    )
}

fn outcome(layer: LayerName, diagnostics: Vec<Diagnostic>) -> LayerReport {
    LayerReport {
        layer,
        state: if diagnostics.iter().any(Diagnostic::is_error) {
            LayerState::Failed
        } else {
            LayerState::Passed
        },
        reason: None,
        diagnostics,
    }
}

/// Checks a parsed value as `entry`.
pub fn check_value(
    entry: &Entry,
    value: &Value,
    identified_by: IdentifiedBy,
    sha256: String,
    mut notices: Vec<Diagnostic>,
    context: &Context,
) -> CheckReport {
    let version = document_version(value);
    let legacy = version
        .as_ref()
        .is_some_and(|v| entry.legacy_versions.contains(v));
    // The schema layer runs where the registered schema admits the document's version: a legacy
    // version the current schema does not describe is read by the owner's reader alone.
    let admits_version = match (&version, entry.graph().node("/properties/schema_version")) {
        (Some(v), Some(_)) => entry
            .graph()
            .valid_at("/properties/schema_version", &Value::String(v.clone())),
        _ => true,
    };
    let schema_layer = if legacy && !admits_version {
        not_run(
            LayerName::ParseSchema,
            format!(
                    "the registered schema describes {}; {} is a read-only migration input its owner's reader reads",
                    entry.schema_id,
                    version.clone().unwrap_or_default()
                ),
        )
    } else {
        outcome(
            LayerName::ParseSchema,
            schema_diagnostics(entry.graph(), value),
        )
    };
    let mut typed_diagnostics = Vec::new();
    if let (Some(stated), Some(pinned)) = (&version, entry.pinned_version()) {
        let known = stated == pinned
            || entry.legacy_versions.contains(stated)
            || (entry.graph().node("/properties/schema_version").is_some() && admits_version);
        if !known {
            typed_diagnostics.push(
                Diagnostic::error(
                    "wrong_version",
                    Layer::TypedVersion,
                    "/schema_version",
                    format!(
                        "{} reads {}; the document states {stated:?}",
                        entry.key,
                        entry.versions().join(" or ")
                    ),
                )
                .with_repair(format!(
                    "mantra document set DRAFT /schema_version --string {pinned}, or migrate it with mantra document migrate"
                )),
            );
        }
    }
    let reader = entry.owner.typed.as_ref().or(entry.deserialize.as_ref());
    let typed_layer = match reader {
        None => not_run(
            LayerName::TypedVersion,
            "no typed reader is registered for this contract",
        ),
        Some(read) => {
            match read(value) {
                Ok(typed) => notices.extend(
                    typed
                        .notices
                        .into_iter()
                        .map(|n| Diagnostic::notice("owner_notice", Layer::TypedVersion, "", n)),
                ),
                Err(message) => typed_diagnostics.push(Diagnostic::error(
                    "typed_reader",
                    Layer::TypedVersion,
                    "",
                    message,
                )),
            }
            outcome(LayerName::TypedVersion, typed_diagnostics)
        }
    };
    let typed_ok = typed_layer.state == LayerState::Passed;
    let standalone_layer = match &entry.owner.standalone {
        None => not_run(
            LayerName::Standalone,
            "the owner declares no rule beyond its type",
        ),
        Some(_) if !typed_ok => not_run(
            LayerName::Standalone,
            "the typed reader did not accept the document",
        ),
        Some(problems) => outcome(LayerName::Standalone, problems(value)),
    };
    let context_layer = match &entry.owner.context {
        None => not_run(
            LayerName::Context,
            "the owner checks this contract against no other artifact",
        ),
        Some(_) if context.supplied.is_empty() => not_run(
            LayerName::Context,
            format!(
                "no context supplied; it can be checked against: {}",
                entry
                    .context
                    .iter()
                    .map(|c| format!("--context {}=PATH ({})", c.name, c.description))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ),
        Some(_) if !typed_ok => not_run(
            LayerName::Context,
            "the typed reader did not accept the document",
        ),
        Some(check) => match check(value, context) {
            Ok(diagnostics) => outcome(LayerName::Context, diagnostics),
            Err(message) => outcome(
                LayerName::Context,
                vec![Diagnostic::error(
                    "context_unreadable",
                    Layer::Context,
                    "",
                    message,
                )],
            ),
        },
    };
    let unknown_roles: Vec<&String> = context
        .supplied
        .keys()
        .filter(|name| !entry.context.iter().any(|c| &c.name == *name))
        .collect();
    let mut context_layer = context_layer;
    if !unknown_roles.is_empty() {
        context_layer.diagnostics.push(Diagnostic::error(
            "unknown_context",
            Layer::Context,
            "",
            format!(
                "{} takes no context named {}; it takes: {}",
                entry.key,
                unknown_roles
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                if entry.context.is_empty() {
                    "none".to_string()
                } else {
                    entry
                        .context
                        .iter()
                        .map(|c| c.name.clone())
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            ),
        ));
        context_layer.state = LayerState::Failed;
        // A failed layer ran (it refused what was supplied): it carries no reason for not running.
        context_layer.reason = None;
    }
    let layers = vec![
        schema_layer,
        typed_layer,
        standalone_layer,
        context_layer,
        execution(entry),
    ];
    let mut report = CheckReport {
        schema_version: DOCUMENT_CHECK_SCHEMA.into(),
        key: entry.key.clone(),
        schema_id: entry.schema_id.clone(),
        identified_by,
        document_version: version,
        legacy,
        sha256,
        layers,
        passed: false,
        notices,
    };
    report.passed = report.gate();
    report
}

/// Checks an NDJSON stream line by line; a line's findings sit under `/<line index>`.
pub fn check_stream(entry: &Entry, bytes: &[u8]) -> CheckReport {
    let sha256 = sha256_hex(bytes);
    let mut schema = Vec::new();
    let mut typed = Vec::new();
    let mut notices = Vec::new();
    let text = String::from_utf8_lossy(bytes);
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let prefix = |d: Diagnostic| Diagnostic {
            instance_pointer: format!("/{index}{}", d.instance_pointer),
            ..d
        };
        match lossless::parse(line.as_bytes()) {
            Err(errors) => schema.extend(errors.into_iter().map(prefix)),
            Ok((value, found)) => {
                notices.extend(found.into_iter().map(prefix));
                schema.extend(
                    schema_diagnostics(entry.graph(), &value)
                        .into_iter()
                        .map(prefix),
                );
                if let Some(read) = &entry.deserialize {
                    if let Err(message) = read(&value) {
                        typed.push(prefix(Diagnostic::error(
                            "typed_reader",
                            Layer::TypedVersion,
                            "",
                            message,
                        )));
                    }
                }
            }
        }
    }
    let typed_layer = if entry.deserialize.is_some() {
        outcome(LayerName::TypedVersion, typed)
    } else {
        not_run(
            LayerName::TypedVersion,
            "no typed reader is registered for this contract",
        )
    };
    let mut report = CheckReport {
        schema_version: DOCUMENT_CHECK_SCHEMA.into(),
        key: entry.key.clone(),
        schema_id: entry.schema_id.clone(),
        identified_by: IdentifiedBy::Requested,
        document_version: None,
        legacy: false,
        sha256,
        layers: vec![
            outcome(LayerName::ParseSchema, schema),
            typed_layer,
            not_run(
                LayerName::Standalone,
                "a stream line has no rule beyond its type",
            ),
            not_run(LayerName::Context, "a stream line is checked alone"),
            execution(entry),
        ],
        passed: false,
        notices,
    };
    report.passed = report.gate();
    report
}
