//! The typed progress event (`mantra.progress-event/v1alpha1`) both renderers consume.
//!
//! A live operational stream, not a result: it is rate limited and coalesced, so it is never an
//! audit-complete trace. A command's result and report keep every iteration and every failure.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SCHEMA_VERSION: &str = "mantra.progress-event/v1alpha1";

/// What happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    RunStarted,
    PhaseStarted,
    PhaseCompleted,
    /// A coalesced count of completed tasks.
    Progress,
    /// A coalesced snapshot of a finalized optimizer iteration.
    FitIteration,
    /// Counts of the warnings the run gave, with bounded representatives.
    WarningSummary,
    ArtifactWritten,
    RunCompleted,
    /// The run finished and wrote its result, but the result records captured failures.
    RunPartial,
    RunFailed,
    /// A coalesced snapshot of a population search's latest generation (issue #417).
    SearchGeneration,
    /// A run of a population search stopped; `message` names its stop test.
    SearchStopped,
    /// A population search's polish fit starts.
    PolishStarted,
    /// A library call starts a named stage of its work (`stage`) inside the phase.
    StageStarted,
}

/// The least verbosity at which an event is emitted.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Quiet,
    Normal,
    Verbose,
}

/// The run's state as of the event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Running,
    Completed,
    Partial,
    Failed,
}

/// The numbers of a [`EventKind::FitIteration`]: each the value the iteration trace stores. A
/// value that is not finite is omitted.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Metrics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_norm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust_region_radius: Option<f64>,
}

impl Metrics {
    pub fn finite(value: f64) -> Option<f64> {
        value.is_finite().then_some(value)
    }
}

/// The numbers of a population search's event (issue #417). A value that is not finite is
/// omitted.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchState {
    /// The run's restart, 0 for the first run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart: Option<u64>,
    /// The generation within its run, from 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<u64>,
    /// The generation's best finite value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best: Option<f64>,
    /// The search's best finite value so far.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_ever: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finite: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed: Option<u64>,
    /// The polish fit that starts, from 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polish: Option<u64>,
    /// How many polish fits the search runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polishes: Option<u64>,
}

/// One line of the progress stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra progress event")]
pub struct ProgressEvent {
    /// Always `mantra.progress-event/v1alpha1`.
    pub schema_version: String,
    /// Increases by one per emitted event; an update that was coalesced takes no number.
    pub sequence: u64,
    /// Milliseconds since the run started, on a monotonic clock.
    pub elapsed_ms: u64,
    pub level: Level,
    pub event: EventKind,
    /// The subcommand.
    pub command: String,
    pub status: Status,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    /// Wall-clock start of the run, in milliseconds since the Unix epoch: on `run_started` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_unix_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed: Option<u64>,
    /// Omitted when the total is not known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    /// What `completed` and `total` count (`outer_iteration`, `replicate`, `simulated_subject`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,
    /// The trace's name for why an iteration accepted no step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection: Option<String>,
    /// Updates replaced by this snapshot since the previous one was emitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coalesced: Option<u64>,
    /// The declared information operator a phase computes (`monte_carlo_expected_fim`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub information_kind: Option<String>,
    /// Execution choices, at `verbose`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<BTreeMap<String, String>>,
    /// Aggregate counts: warnings by class, captured failures by kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counts: Option<BTreeMap<String, u64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Bounded representative messages of a warning summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representatives: Option<Vec<String>>,
    /// The artifact an `artifact_written` names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// True when free text was cut to keep the line within its bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    /// A population search's numbers (issue #417).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<SearchState>,
    /// The stage a `stage_started` names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
}

impl ProgressEvent {
    /// An event with no optional field, numbered and timed by the controller.
    pub fn new(event: EventKind, level: Level, status: Status, command: &str) -> Self {
        Self {
            schema_version: SCHEMA_VERSION.to_string(),
            sequence: 0,
            elapsed_ms: 0,
            level,
            event,
            command: command.to_string(),
            status,
            phase: None,
            started_unix_ms: None,
            completed: None,
            total: None,
            unit: None,
            metrics: None,
            rejection: None,
            coalesced: None,
            information_kind: None,
            settings: None,
            counts: None,
            message: None,
            representatives: None,
            path: None,
            truncated: None,
            search: None,
            stage: None,
        }
    }
}
