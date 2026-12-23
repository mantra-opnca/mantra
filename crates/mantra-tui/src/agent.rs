//! An optional coding agent behind the palette (issue #189, Stage 6). `@TEXT` sends the agent a
//! request (`mantra.ui-agent-request/v1alpha2`, issue #335): the question, the screen's diagnostic
//! record in its redacted form, every workspace command with whether it can run now, the
//! session's earlier exchanges and what each opened artifact's own records report. The agent is a
//! command the user configured (`--agent CMD` or `MANTRA_UI_AGENT`; none by default), read on its
//! standard input and answering on its standard output with a message and proposed palette
//! commands (`mantra.ui-agent-response/v1alpha1`). Nothing it proposes runs until the user accepts
//! it, one at a time, and an accepted proposal runs through the same dispatch as a typed command,
//! journaled with the source `agent`. The agent never reaches a file, a job or a model except
//! through those commands, and the workspace works the same without one. The wire types are the
//! CLI library's `ui_contract` (`schemas/ui-agent-*.schema.json`; `docs/agents.md`).

use crate::command::{split_arguments, Availability, COMMANDS};
use mantra_cli::ui_contract::{
    UiAgentRequest, UiAgentResponse, UiCommandOffer, UiDiagnostic, UiExchangeSummary,
    UiProposalOutcome, UiReportedStatus, HISTORY_LIMIT, HISTORY_TEXT_LIMIT,
};
use serde::Serialize;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub use mantra_cli::ui_contract::{
    UI_AGENT_REQUEST_SCHEMA as AGENT_REQUEST_SCHEMA,
    UI_AGENT_RESPONSE_SCHEMA as AGENT_RESPONSE_SCHEMA,
};
/// How long an agent may take to answer before it is stopped.
pub const AGENT_TIME_LIMIT: Duration = Duration::from_secs(300);

/// Commands an agent may not propose: asking an agent, leaving the workspace.
const NOT_PROPOSABLE: [&str; 4] = ["ask", "accept", "reject", "quit"];

/// The rules a request states to the agent, as data it can read.
pub const RULES: [&str; 8] = [
    "Answer with one JSON object: {\"schema_version\": \"mantra.ui-agent-response/v1alpha1\", \"message\": TEXT, \"proposals\": [{\"command\": ID, \"argument\": TEXT, \"rationale\": TEXT}]}.",
    "A proposal is one workspace command from `commands`, by its id, with its argument as it would be typed after the id in the palette.",
    "Nothing runs until the user accepts a proposal; propose the smallest sequence that answers the question, in order.",
    "A command marked unavailable says why; propose what makes it available first, or say so in the message.",
    "MANTRA's objectives are named (LaplaceContinuous, ...); never call a fit NONMEM- or FOCEI-compatible, and never call an information matrix 'the FIM' without its definition.",
    "The screen record omits paths, subject ids and typed text; ask the user rather than guess them.",
    "`reported` holds what each artifact's own records state; a `completed` run is not a converged fit, and a fit is converged only where its own `converged` flag says so.",
    "`history` holds this session's earlier questions and what became of the proposals; an accepted proposal has already run.",
];

/// The request for one question: the screen, the commands and their availability, the session's
/// earlier exchanges (at most [`HISTORY_LIMIT`], each text cut at [`HISTORY_TEXT_LIMIT`]
/// characters) and what each opened artifact reports.
pub fn request(
    session_id: &str,
    question: &str,
    screen: UiDiagnostic,
    history: &[Exchange],
    reported: Vec<UiReportedStatus>,
    availability: &dyn Fn(&str) -> Availability,
) -> UiAgentRequest {
    let kept = history.len().saturating_sub(HISTORY_LIMIT);
    UiAgentRequest {
        schema_version: AGENT_REQUEST_SCHEMA.to_string(),
        session_id: session_id.to_string(),
        question: question.to_string(),
        rules: RULES.iter().map(|r| r.to_string()).collect(),
        commands: COMMANDS
            .iter()
            .filter(|c| !NOT_PROPOSABLE.contains(&c.id))
            .map(|c| {
                let availability = availability(c.id);
                UiCommandOffer {
                    id: c.id.to_string(),
                    argument: c.argument.map(str::to_string),
                    description: c.description.to_string(),
                    available: availability == Availability::Available,
                    unavailable_because: match availability {
                        Availability::Unavailable(why) => Some(why),
                        Availability::Available => None,
                    },
                }
            })
            .collect(),
        history: history[kept..].iter().map(Exchange::summary).collect(),
        history_dropped: kept,
        reported,
        screen,
    }
}

/// `text` cut at `limit` characters, and whether it was.
fn cut(text: &str, limit: usize) -> (String, bool) {
    match text.char_indices().nth(limit) {
        Some((at, _)) => (text[..at].to_string(), true),
        None => (text.to_string(), false),
    }
}

/// Where a proposal stands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ProposalStatus {
    Pending,
    /// Accepted and run; how the command ended.
    Accepted {
        ok: bool,
        message: String,
    },
    Rejected,
    /// Not a command the agent may propose; never runs.
    Refused {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Proposal {
    pub command: String,
    pub argument: String,
    pub rationale: String,
    #[serde(flatten)]
    pub status: ProposalStatus,
}

impl Proposal {
    /// What accepting it writes or starts, where it does: said on the review page beside it.
    pub fn consequence(&self) -> Option<&'static str> {
        let first = self.argument.split_whitespace().next().unwrap_or("");
        match (self.command.as_str(), first) {
            ("submit", _) => Some("submits a job"),
            ("cancel", _) => Some("requests a job's cancellation"),
            ("decide", _) => Some("records a decision in the project"),
            ("project", _) => Some("runs a `mantra project` leaf, which may write the project"),
            ("bind", "save") => Some("writes the bound events"),
            ("model", "save") => Some("writes the model file"),
            ("model", "commit") => Some("records a revision in the project"),
            ("model", "new") => Some("writes a new model file"),
            ("compare", "save") => Some("records the comparison"),
            ("export", _) => Some("writes a figure's export"),
            ("report", w) if !w.is_empty() => Some("writes the diagnostic record"),
            ("retrieve", _) => Some("copies a job's result here"),
            _ => None,
        }
    }
}

/// One question and the agent's answer.
#[derive(Debug, Clone, Serialize)]
pub struct Exchange {
    pub agent: String,
    pub question: String,
    pub message: String,
    pub proposals: Vec<Proposal>,
}

/// The configured agent: an argument vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentConfig {
    pub argv: Vec<String>,
}

impl AgentConfig {
    pub fn parse(text: &str) -> Result<Self, String> {
        let argv = split_arguments(text)?;
        if argv.is_empty() {
            return Err("the agent's command is empty".into());
        }
        Ok(Self { argv })
    }

    /// The agent's name: its program's file name.
    pub fn name(&self) -> String {
        std::path::Path::new(&self.argv[0])
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.argv[0].clone())
    }
}

/// An agent asked and not yet answered.
pub struct Waiting {
    pub question: String,
    pub agent: String,
    pub started: Instant,
    child: Child,
    /// The request, the answer and the agent's errors pass through files here: the workspace
    /// starts no thread to pump a pipe.
    directory: PathBuf,
}

/// Stops an agent and every process it started: it runs in its own process group on Unix, so a
/// wrapper script's children (a model's CLI, a `sleep`) end with it.
fn stop(child: &mut Child) {
    #[cfg(unix)]
    {
        // SAFETY: `kill` with a negative pid signals the process group the agent leads; it
        // touches no memory.
        unsafe {
            libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

static ASKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Drop for Waiting {
    /// An agent still running when the workspace lets it go (it ends, or the question is
    /// dropped) is stopped: it never outlives the workspace.
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            stop(&mut self.child);
        }
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

impl Waiting {
    pub fn start(config: &AgentConfig, request: &UiAgentRequest) -> Result<Self, String> {
        let directory = std::env::temp_dir().join(format!(
            "mantra-ui-agent-{}-{}",
            std::process::id(),
            ASKED.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        ));
        let io = |e: std::io::Error| format!("the agent's request could not be staged: {e}");
        std::fs::create_dir_all(&directory).map_err(io)?;
        let bytes = serde_json::to_vec(request).map_err(|e| e.to_string())?;
        std::fs::write(directory.join("request.json"), bytes).map_err(io)?;
        let input = std::fs::File::open(directory.join("request.json")).map_err(io)?;
        let output = std::fs::File::create(directory.join("answer")).map_err(io)?;
        let errors = std::fs::File::create(directory.join("errors")).map_err(io)?;
        let mut command = Command::new(&config.argv[0]);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let child = command
            .args(&config.argv[1..])
            .stdin(Stdio::from(input))
            .stdout(Stdio::from(output))
            .stderr(Stdio::from(errors))
            .spawn()
            .map_err(|e| format!("the agent `{}` did not start: {e}", config.argv[0]))?;
        Ok(Self {
            question: request.question.clone(),
            agent: config.name(),
            started: Instant::now(),
            child,
            directory,
        })
    }

    /// The answer, once the agent has ended; `None` while it runs. Past the time limit it is
    /// stopped.
    pub fn poll(&mut self) -> Option<Result<Exchange, String>> {
        match self.child.try_wait() {
            Ok(Some(status)) => {
                let out = std::fs::read(self.directory.join("answer")).unwrap_or_default();
                let err = String::from_utf8_lossy(
                    &std::fs::read(self.directory.join("errors")).unwrap_or_default(),
                )
                .into_owned();
                if !status.success() {
                    return Some(Err(format!(
                        "the agent ended with {status}: {}",
                        err.split_whitespace().collect::<Vec<_>>().join(" ")
                    )));
                }
                Some(parse_response(&out, &self.question, &self.agent))
            }
            Ok(None) if self.started.elapsed() > AGENT_TIME_LIMIT => {
                stop(&mut self.child);
                Some(Err(format!(
                    "the agent did not answer within {} s and was stopped",
                    AGENT_TIME_LIMIT.as_secs()
                )))
            }
            Ok(None) => None,
            Err(e) => Some(Err(e.to_string())),
        }
    }

    /// Stops the agent; nothing it would have said is read.
    pub fn abandon(mut self) {
        stop(&mut self.child);
    }
}

/// Reads an agent's answer: one JSON object (text around it, as a model may write, is ignored),
/// every proposal checked against the workspace's commands.
pub fn parse_response(bytes: &[u8], question: &str, agent: &str) -> Result<Exchange, String> {
    let text = String::from_utf8_lossy(bytes);
    let (Some(start), Some(end)) = (text.find('{'), text.rfind('}')) else {
        return Err(format!(
            "the agent's answer holds no JSON object: `{}`",
            text.chars().take(120).collect::<String>()
        ));
    };
    let response: UiAgentResponse = serde_json::from_str(&text[start..=end])
        .map_err(|e| format!("the agent's answer is not a {AGENT_RESPONSE_SCHEMA}: {e}"))?;
    if let Some(version) = &response.schema_version {
        if version != AGENT_RESPONSE_SCHEMA {
            return Err(format!(
                "the agent answered {version}; this workspace reads {AGENT_RESPONSE_SCHEMA}"
            ));
        }
    }
    let proposals = response
        .proposals
        .into_iter()
        .map(|p| {
            let status = if NOT_PROPOSABLE.contains(&p.command.as_str()) {
                ProposalStatus::Refused {
                    reason: format!("`{}` is not a command an agent may propose", p.command),
                }
            } else if crate::command::spec(&p.command).is_none() {
                ProposalStatus::Refused {
                    reason: format!("`{}` is not a workspace command", p.command),
                }
            } else {
                ProposalStatus::Pending
            };
            Proposal {
                command: p.command,
                argument: p.argument,
                rationale: p.rationale,
                status,
            }
        })
        .collect();
    Ok(Exchange {
        agent: agent.to_string(),
        question: question.to_string(),
        message: response.message,
        proposals,
    })
}

impl Exchange {
    /// The exchange as a later request's history carries it.
    pub fn summary(&self) -> UiExchangeSummary {
        let (question, cut_question) = cut(&self.question, HISTORY_TEXT_LIMIT);
        let (message, cut_message) = cut(&self.message, HISTORY_TEXT_LIMIT);
        UiExchangeSummary {
            agent: self.agent.clone(),
            question,
            message,
            truncated: cut_question || cut_message,
            proposals: self
                .proposals
                .iter()
                .map(|p| {
                    let (status, ok) = match &p.status {
                        ProposalStatus::Pending => ("pending", None),
                        ProposalStatus::Accepted { ok, .. } => ("accepted", Some(*ok)),
                        ProposalStatus::Rejected => ("rejected", None),
                        ProposalStatus::Refused { .. } => ("refused", None),
                    };
                    UiProposalOutcome {
                        command: p.command.clone(),
                        argument: p.argument.clone(),
                        status: status.to_string(),
                        ok,
                    }
                })
                .collect(),
        }
    }

    /// The review page.
    pub fn text(&self, availability: &dyn Fn(&str) -> Availability) -> String {
        let mut out = vec![
            format!("AGENT {} · asked: {}", self.agent, self.question),
            String::new(),
        ];
        out.extend(self.message.lines().map(str::to_string));
        out.push(String::new());
        if self.proposals.is_empty() {
            out.push("no proposals: nothing to run".into());
        } else {
            out.push(
                "PROPOSALS (nothing runs until accepted: `accept N` or a click fills it, `reject N|all`)"
                    .into(),
            );
        }
        for (index, p) in self.proposals.iter().enumerate() {
            let state = match &p.status {
                ProposalStatus::Pending => match availability(&p.command) {
                    Availability::Available => "pending".to_string(),
                    Availability::Unavailable(why) => format!("pending, unavailable now: {why}"),
                },
                ProposalStatus::Accepted { ok: true, message } => format!("accepted: {message}"),
                ProposalStatus::Accepted { ok: false, message } => {
                    format!("accepted, refused: {message}")
                }
                ProposalStatus::Rejected => "rejected".to_string(),
                ProposalStatus::Refused { reason } => format!("refused: {reason}"),
            };
            out.push(format!("  {}. {} {}", index + 1, p.command, p.argument));
            if !p.rationale.is_empty() {
                out.push(format!("     why: {}", p.rationale));
            }
            if let Some(consequence) = p.consequence() {
                out.push(format!("     it {consequence}"));
            }
            out.push(format!("     {state}"));
        }
        out.join("\n")
    }
}
