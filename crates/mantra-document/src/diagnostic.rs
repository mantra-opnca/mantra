//! The one diagnostic every layer, operation and refusal of the document service reports.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The check layer a diagnostic belongs to.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    /// Strict JSON and the declared dialect's constraints over the registered schema.
    ParseSchema,
    /// The owning type's typed reader and its supported contract versions.
    TypedVersion,
    /// The owning type's own validation of the document alone.
    Standalone,
    /// The owner's checks against explicitly supplied artifacts.
    Context,
    /// A typed operation on a draft, or a request to the service itself.
    Operation,
}

/// How much a diagnostic weighs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// The document or operation is refused.
    Error,
    /// Something a reader should know that refuses nothing (a number that is not exact).
    Notice,
}

/// One finding, placed at an instance pointer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Diagnostic {
    /// A stable code (`schema_required`, `duplicate_key`, `owner_problem`, ...).
    pub code: String,
    pub layer: Layer,
    pub severity: Severity,
    /// The RFC 6901 pointer into the document, `""` for the whole document.
    pub instance_pointer: String,
    /// The pointer into the registered schema whose keyword failed, where one did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_pointer: Option<String>,
    pub message: String,
    /// What to do about it, as a command or a sentence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repair: Option<String>,
    /// The pointers a refusal names beyond its own (the values a choice would drop).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pointers: Vec<String>,
}

impl Diagnostic {
    pub fn error(code: &str, layer: Layer, pointer: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            layer,
            severity: Severity::Error,
            instance_pointer: pointer.into(),
            schema_pointer: None,
            message: message.into(),
            repair: None,
            pointers: Vec::new(),
        }
    }

    pub fn notice(code: &str, layer: Layer, pointer: &str, message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Notice,
            ..Self::error(code, layer, pointer, message)
        }
    }

    pub fn with_repair(mut self, repair: impl Into<String>) -> Self {
        self.repair = Some(repair.into());
        self
    }

    pub fn with_pointers(mut self, pointers: Vec<String>) -> Self {
        self.pointers = pointers;
        self
    }

    pub fn with_schema_pointer(mut self, pointer: impl Into<String>) -> Self {
        self.schema_pointer = Some(pointer.into());
        self
    }

    pub fn is_error(&self) -> bool {
        self.severity == Severity::Error
    }

    /// `code at pointer: message`, the one-line form refusals print.
    pub fn line(&self) -> String {
        let at = if self.instance_pointer.is_empty() {
            "(document)".to_string()
        } else {
            self.instance_pointer.clone()
        };
        match &self.repair {
            Some(repair) => format!("{} at {at}: {} ({repair})", self.code, self.message),
            None => format!("{} at {at}: {}", self.code, self.message),
        }
    }
}

/// A refusal of the whole request, carrying its diagnostics.
#[derive(Debug, Clone)]
pub struct Refusal(pub Vec<Diagnostic>);

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let lines: Vec<String> = self.0.iter().map(Diagnostic::line).collect();
        write!(f, "{}", lines.join("; "))
    }
}

impl std::error::Error for Refusal {}

impl From<Diagnostic> for Refusal {
    fn from(diagnostic: Diagnostic) -> Self {
        Refusal(vec![diagnostic])
    }
}
