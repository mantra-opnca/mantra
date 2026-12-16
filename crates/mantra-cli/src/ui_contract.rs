//! The workspace's wire contracts (issue #189 Stage 6, issue #335 Stage 0): the diagnostic record
//! `mantra ui` writes (`mantra.ui-diagnostic/v1alpha1`), the request it sends a configured agent
//! (`mantra.ui-agent-request/v1alpha2`) and the answer it reads back
//! (`mantra.ui-agent-response/v1alpha1`).
//!
//! The types live here, not in `mantra-tui`, because `mantra schema` generates `schemas/` from this
//! library and the workspace depends on it, never the reverse. `mantra-tui` builds and reads them;
//! `docs/agents.md` is the guide for an agent's author.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const UI_DIAGNOSTIC_SCHEMA: &str = "mantra.ui-diagnostic/v1alpha1";
pub const UI_AGENT_REQUEST_SCHEMA: &str = "mantra.ui-agent-request/v1alpha2";
pub const UI_AGENT_RESPONSE_SCHEMA: &str = "mantra.ui-agent-response/v1alpha1";

/// The workspace's state by identity, as `report` writes it and an agent's request carries it.
/// By default it holds no directory, no subject id and no typed text (`full: false`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra ui diagnostic record")]
pub struct UiDiagnostic {
    /// Always `mantra.ui-diagnostic/v1alpha1`.
    pub schema_version: String,
    /// The `mantra-ui` version that wrote the record.
    pub workspace_version: String,
    /// `report --full`: paths, subject ids and typed text are included.
    pub full: bool,
    /// What was withheld, in words.
    pub redaction: String,
    pub terminal: UiTerminal,
    /// The focused panel.
    pub focus: String,
    /// The main panel's view.
    pub view: String,
    pub help_shown: bool,
    /// Every opened artifact, in the list's order.
    pub artifacts: Vec<UiArtifact>,
    pub selection: UiSelection,
    /// The attempts marked for a comparison.
    pub marks: Vec<String>,
    /// The comparison workspace's state, where a comparison is open.
    pub comparison: Option<UiComparison>,
    /// The model draft, in words, where one is open.
    pub draft: Option<String>,
    pub status: UiStatusLine,
    /// The latest command that was refused or failed.
    pub latest_error: Option<UiCommandRecord>,
    /// Every command run in the session, in order, with how each ended.
    pub commands: Vec<UiCommandRecord>,
    /// How many actions the session took.
    pub actions: usize,
    /// The actions as a `--script` (full form only).
    pub script: Option<String>,
    /// Why `script` is absent.
    pub script_note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiTerminal {
    pub columns: u16,
    pub rows: u16,
    /// The colour depth in use.
    pub color: String,
    /// Whether Unicode glyphs are drawn.
    pub glyphs: bool,
}

/// One opened artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiArtifact {
    /// Its 1-based position in the list.
    pub index: usize,
    /// What it is (`bundle`, `project run`, `model + events`, ...).
    pub kind: String,
    /// Its short name: a file name, a bundle id or an attempt id.
    pub name: String,
    /// The status its own record states (`completed`, `partial`, `failed`, ...), never a verdict
    /// the workspace forms.
    pub status: String,
    pub selected: bool,
    /// The digests that identify it, where it has them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<UiArtifactIdentity>,
    /// The project attempt it is, where it is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt: Option<String>,
    /// Its path (full form only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// The digests that identify an artifact; each field is present where the artifact has it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiArtifactIdentity {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    /// The command that wrote a bundle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// Present (possibly null) for a bundle and a model; null where the model has no hash.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub model_semantic_hash: Option<Option<String>>,
    /// A bundle's hash verification held.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified: Option<bool>,
    /// A data binding's source digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_hash: Option<String>,
    /// Present (possibly null) for a data binding.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub semantic_event_fingerprint: Option<Option<String>>,
    /// A model file compiles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiles: Option<bool>,
    /// Why a file could not be opened.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// A field that is present, null or not: absent stays `None`, a present null is `Some(None)`.
fn present<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Option<String>>, D::Error> {
    Option::<String>::deserialize(deserializer).map(Some)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiSelection {
    /// The selected artifact's name.
    pub artifact: Option<String>,
    /// The selected subject: `<subject>` unless the record is full.
    pub subject: Option<String>,
    /// The endpoint the workspace follows by its declared id (issue #423); absent for every
    /// endpoint. A model's declared id, never redacted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    pub replicate: Option<usize>,
    /// The plot's time window, `[from, to]`.
    pub time_window: Option<[f64; 2]>,
    /// The runs list's filter text, redacted unless the record is full.
    pub runs_filter: String,
    pub strip_row: usize,
    pub plot_cursor: usize,
    /// The residual the plots show.
    pub residual: String,
    pub log_y: bool,
    /// Display labels are on.
    pub labels: bool,
    /// The monitor's held record, where one is held.
    pub monitor_held_record: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiComparison {
    /// The comparison view is on screen.
    pub shown: bool,
    /// The reference attempt.
    pub reference: String,
    /// The candidate attempt shown against it.
    pub candidate: Option<String>,
    pub candidate_letter: String,
    pub candidate_position: usize,
    pub compared_candidates: usize,
    /// The pair in words.
    pub pair: String,
    pub candidates: Vec<UiComparisonCandidate>,
    /// The comparison's ranking verdict, in its own words.
    pub ranking: String,
    /// The comparison's uncertainty verdict, in its own words.
    pub uncertainty: String,
    pub comparison_id: String,
    /// The comparison id `compare save` recorded.
    pub recorded: Option<String>,
    /// The decision `decide` recorded over it.
    pub decided: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiComparisonCandidate {
    pub attempt: String,
    pub letter: Option<String>,
    /// Its standing in the comparison (eligible, failed, indeterminate, ...).
    pub standing: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiStatusLine {
    pub text: String,
    /// `ok`, `fail`, `info`, ...
    pub kind: String,
}

/// One command of the session's journal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiCommandRecord {
    /// Who ran it: `palette`, `key`, `agent`, ...
    pub source: String,
    pub command: String,
    /// Its argument, redacted unless the record is full.
    pub argument: String,
    pub ok: bool,
    /// How it ended, redacted unless the record is full.
    pub message: String,
}

/// What a configured agent is sent, once per question, on its standard input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra ui agent request")]
pub struct UiAgentRequest {
    /// Always `mantra.ui-agent-request/v1alpha2`.
    pub schema_version: String,
    /// The workspace session's id: the same for every question of one `mantra-ui` run, so an
    /// agent may key what it keeps between questions. It carries nothing about the user.
    pub session_id: String,
    pub question: String,
    /// The rules the agent answers by.
    pub rules: Vec<String>,
    /// Every workspace command an agent may propose, with whether it can run now.
    pub commands: Vec<UiCommandOffer>,
    /// Earlier questions of this session and what became of the answers, oldest first, at most
    /// [`HISTORY_LIMIT`] of them.
    pub history: Vec<UiExchangeSummary>,
    /// How many earlier exchanges are older than `history` and left out.
    pub history_dropped: usize,
    /// What each opened artifact's own records report about its run, read from those records and
    /// never derived: a fit's declared objective and convergence flag, its failed subjects, its
    /// conditional-Hessian audit and its uncertainty's qualification.
    pub reported: Vec<UiReportedStatus>,
    /// The screen's diagnostic record, redacted.
    pub screen: UiDiagnostic,
}

/// How many earlier exchanges a request carries.
pub const HISTORY_LIMIT: usize = 8;
/// How many characters of an earlier question or message a request carries.
pub const HISTORY_TEXT_LIMIT: usize = 1000;

/// One workspace command, offered to an agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiCommandOffer {
    pub id: String,
    /// The argument's form, where it takes one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub argument: Option<String>,
    pub description: String,
    pub available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable_because: Option<String>,
}

/// An earlier question and the agent's answer, as the workspace kept it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiExchangeSummary {
    /// The agent that answered: its program's file name.
    pub agent: String,
    /// The question, cut at [`HISTORY_TEXT_LIMIT`] characters.
    pub question: String,
    /// The answer's message, cut at [`HISTORY_TEXT_LIMIT`] characters.
    pub message: String,
    /// Either text was cut.
    pub truncated: bool,
    pub proposals: Vec<UiProposalOutcome>,
}

/// A proposal of an earlier answer and what became of it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiProposalOutcome {
    pub command: String,
    pub argument: String,
    /// `pending`, `accepted`, `rejected` or `refused`.
    pub status: String,
    /// For an accepted proposal, whether the command succeeded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ok: Option<bool>,
}

/// What one opened artifact's records report about its run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiReportedStatus {
    /// The artifact's 1-based position in `screen.artifacts`.
    pub artifact: usize,
    /// The status its own record states, as `screen.artifacts` gives it.
    pub status: String,
    /// The fit result's report, where the artifact holds one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<UiReportedFit>,
    /// The parameter uncertainty report's qualification, where the artifact holds one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<UiReportedUncertainty>,
}

/// A fit result's own statements. `converged` is the fit's flag; a `completed` run is not
/// thereby converged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiReportedFit {
    /// The declared objective, by its exact name.
    pub objective: String,
    /// The fit's own convergence flag.
    pub converged: bool,
    /// Whether it stopped at the objective's noise floor, where it says.
    pub stopped_at_noise_floor: Option<bool>,
    pub optimizer: Option<String>,
    /// Subjects in the population evaluation, and how many failed.
    pub total_subjects: Option<u64>,
    pub failed_subjects: Option<u64>,
    /// The conditional-Hessian audit's message, where it flagged or could not audit a block.
    pub conditional_hessian_audit: Option<String>,
    /// The named error the uncertainty step ended in, where it did.
    pub uncertainty_unavailable: Option<String>,
}

/// A parameter uncertainty report's own qualification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiReportedUncertainty {
    pub status: Option<String>,
    /// Whether the report qualifies its intervals: only a full-rank metric is qualified.
    pub qualified: Option<bool>,
    /// The metric's outcome, in the report's words.
    pub metric_outcome: Option<String>,
}

/// An agent's answer: one JSON object on its standard output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra ui agent response")]
pub struct UiAgentResponse {
    /// `mantra.ui-agent-response/v1alpha1` where given; any other version is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_version: Option<String>,
    /// What the agent says to the user.
    pub message: String,
    /// Workspace commands it proposes, in order. Nothing runs until the user accepts one.
    #[serde(default)]
    pub proposals: Vec<UiAgentProposal>,
}

/// One proposed workspace command.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UiAgentProposal {
    /// A command id from the request's `commands`.
    pub command: String,
    /// Its argument, as it would be typed after the id in the palette.
    #[serde(default)]
    pub argument: String,
    #[serde(default)]
    pub rationale: String,
}
