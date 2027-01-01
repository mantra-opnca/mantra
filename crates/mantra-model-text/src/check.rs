//! What a check of a document says, in the one form every reader of it takes: `mantra dsl check`
//! once, under `--watch`, and as JSON.

use schemars::JsonSchema;
use serde::Serialize;
use serde_json::Value;

use crate::analysis::{Analysis, Compiled};
use crate::builds::{Host, Listed};
use crate::diagnostic::{Diagnostic, Position, Range, Severity, Suggestion};
use crate::extension::CallReport;
use crate::LANGUAGE_VERSION;

/// The form of [`CheckReport`] as JSON.
pub const CHECK_REPORT_SCHEMA: &str = "mantra.model-text-check/v1alpha1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    /// The compiler takes the model.
    Compiles,
    /// The compiler takes the model, and a build, request or recipe beside it has an error. The
    /// other builds stand.
    BuildsHaveErrors,
    /// The document says no model of its own, and nothing is wrong with its builds.
    BuildsOnly,
    /// The document is no model until its errors are repaired.
    HasErrors,
}

/// A range of the source in bytes and in lines and columns, both from 1, the end past the last
/// character.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
pub struct Place {
    pub bytes: Range,
    pub start: Position,
    pub end: Position,
}

impl Place {
    fn of(source: &str, bytes: Range) -> Self {
        Self {
            bytes,
            start: Position::of(source, bytes.start),
            end: Position::of(source, bytes.end),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct PlacedRelated {
    pub place: Place,
    pub message: String,
}

/// A [`Diagnostic`] with its lines and columns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct Finding {
    pub code: String,
    pub severity: Severity,
    pub place: Place,
    pub message: String,
    pub related: Vec<PlacedRelated>,
    pub suggestions: Vec<Suggestion>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
pub struct CheckReport {
    pub schema_version: &'static str,
    pub language_version: &'static str,
    /// The name of the source, as the caller gave it.
    pub source: String,
    /// Which text of the source this is about, [`Analysis::version`].
    pub revision: i64,
    pub status: CheckStatus,
    /// `null` where the document has no model or the model has an error.
    pub semantic_hash: Option<String>,
    pub canonical_digest: Option<String>,
    /// The compiler's notices, such as the solver a component got.
    pub notices: Vec<Value>,
    /// Every build of the document, the model as written first.
    pub builds: Vec<Listed>,
    /// Each call of an extension, with what it was given and the core rows it stands for.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<CallReport>,
    pub diagnostics: Vec<Finding>,
    /// The findings as a terminal shows them.
    #[serde(skip)]
    rendered: Vec<String>,
}

impl CheckReport {
    /// The report of `analysis`, which must be of `text`.
    pub fn of(source: &str, text: &str, analysis: &Analysis, host: &dyn Host) -> Self {
        let beside = analysis.check_builds(host);
        let builds_stand = beside.iter().all(|d| d.severity != Severity::Error);
        let mut diagnostics: Vec<&Diagnostic> =
            analysis.diagnostics.iter().chain(&beside).collect();
        diagnostics.sort_by_key(|d| (d.range.start, d.severity));
        let compiled = analysis
            .compiled
            .as_ref()
            .filter(|_| !analysis.has_errors());
        let placed = |d: &Diagnostic| Finding {
            code: d.code.clone(),
            severity: d.severity,
            place: Place::of(text, d.range),
            message: d.message.clone(),
            related: d
                .related
                .iter()
                .map(|r| PlacedRelated {
                    place: Place::of(text, r.range),
                    message: r.message.clone(),
                })
                .collect(),
            suggestions: d.suggestions.clone(),
        };
        let of = |field: fn(&Compiled) -> &String| compiled.map(|c| field(c).clone());
        Self {
            schema_version: CHECK_REPORT_SCHEMA,
            language_version: LANGUAGE_VERSION,
            source: source.into(),
            revision: analysis.version,
            status: match (compiled, &analysis.model_id) {
                (Some(_), _) if builds_stand => CheckStatus::Compiles,
                (None, None) if builds_stand => CheckStatus::BuildsOnly,
                (Some(_), _) | (None, None) => CheckStatus::BuildsHaveErrors,
                (None, Some(_)) if analysis.draft.is_some() && builds_stand => {
                    CheckStatus::BuildsOnly
                }
                (None, Some(_)) => CheckStatus::HasErrors,
            },
            semantic_hash: of(|c| &c.semantic_hash),
            canonical_digest: of(|c| &c.canonical_digest),
            notices: compiled.map(|c| c.notices.clone()).unwrap_or_default(),
            builds: analysis.builds(),
            calls: analysis.calls().to_vec(),
            rendered: diagnostics.iter().map(|d| d.render(source, text)).collect(),
            diagnostics: diagnostics.into_iter().map(placed).collect(),
        }
    }

    /// Whether nothing in the document is an error.
    pub fn is_good(&self) -> bool {
        matches!(self.status, CheckStatus::Compiles | CheckStatus::BuildsOnly)
    }

    fn count(&self, severity: Severity) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == severity)
            .count()
    }

    /// The report for a person: each finding under its line, then one line of outcome.
    pub fn text(&self) -> String {
        let mut out: String = self
            .rendered
            .iter()
            .map(|finding| format!("{finding}\n"))
            .collect();
        let of = |n: usize, word: &str| format!("{n} {word}{}", if n == 1 { "" } else { "s" });
        let errors = of(self.count(Severity::Error), "error");
        let hash = self.semantic_hash.as_deref().unwrap_or_default();
        let name = &self.source;
        out.push_str(&match self.status {
            CheckStatus::Compiles => format!("{name}: compiles, semantic hash {hash}"),
            CheckStatus::BuildsHaveErrors if self.semantic_hash.is_some() => {
                format!("{name}: the model compiles, semantic hash {hash}; {errors} beside it")
            }
            CheckStatus::BuildsOnly => {
                let why = if self.diagnostics.iter().any(|d| d.code == "draft") {
                    "the model compiles only when it is expanded"
                } else {
                    "no model of its own"
                };
                format!("{name}: {why}, {}", of(self.builds.len(), "build"))
            }
            CheckStatus::BuildsHaveErrors | CheckStatus::HasErrors => {
                format!("{name}: no model, {errors}")
            }
        });
        for (severity, word) in [(Severity::Warning, "warning"), (Severity::Note, "note")] {
            let n = self.count(severity);
            if n > 0 {
                out.push_str(&format!(", {}", of(n, word)));
            }
        }
        out
    }
}
