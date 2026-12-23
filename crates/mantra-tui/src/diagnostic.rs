//! The diagnostic record (issue #189): what a user hands over when a screen feels wrong. It
//! holds the workspace's state by identity (focus, view, selection, the comparison's pair, the
//! commands run with how each ended, the latest refusal) and, in its full form, the actions
//! that replay it headlessly. By default it carries no directory, no subject id and no typed
//! text; `report --full` includes them, and the overlay shows exactly what will be written.
//!
//! The record is the workspace's own (`mantra.ui-diagnostic/v1alpha1`). Its types are the CLI
//! library's `ui_contract`, so `mantra schema` publishes it beside every other contract (issue
//! #335); the CLI library cannot depend on this crate.

use crate::action::Action;
use crate::app::{App, JournalEntry};
use crate::open::Opened;
use mantra_cli::ui_contract::{
    UiArtifact, UiArtifactIdentity, UiCommandRecord, UiComparison, UiComparisonCandidate,
    UiDiagnostic, UiSelection, UiStatusLine, UiTerminal,
};
use serde_json::Value;
use std::collections::BTreeSet;

pub const SCHEMA_VERSION: &str = mantra_cli::ui_contract::UI_DIAGNOSTIC_SCHEMA;

/// A path reduced to its file name, and a subject id after the word `subject` withheld.
pub fn redact(text: &str, subjects: &BTreeSet<String>) -> String {
    let trim = |c: char| matches!(c, ',' | ';' | ':' | '`' | '"' | '\'' | '(' | ')');
    let mut after_subject = false;
    text.split(' ')
        .map(|token| {
            let core = token.trim_matches(trim);
            let was_after_subject =
                std::mem::replace(&mut after_subject, core.eq_ignore_ascii_case("subject"));
            if core.len() > 1 && core.contains('/') {
                let name = core
                    .trim_end_matches('/')
                    .rsplit('/')
                    .next()
                    .unwrap_or(core);
                token.replace(core, name)
            } else if was_after_subject && subjects.contains(core) {
                token.replace(core, "<subject>")
            } else {
                token.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Every subject id any opened artifact holds.
fn subject_ids(app: &App) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for entry in &app.opened {
        if let Some(events) = entry.events() {
            out.extend(events.records.iter().map(|r| r.subject.0.clone()));
        }
        if let Some(report) = entry.simulation() {
            out.extend(mantra_api::plot::simulation::subjects(report));
        }
        if let Some(report) = entry.diagnostics() {
            out.extend(mantra_api::plot::diagnostics::subjects(report));
        }
    }
    out
}

fn artifact(entry: &Opened, index: usize, selected: bool, full: bool) -> UiArtifact {
    let identity = match entry {
        Opened::Bundle(b) => Some(UiArtifactIdentity {
            bundle_id: Some(b.manifest.bundle_id.clone()),
            command: Some(b.manifest.command.clone()),
            model_semantic_hash: Some(Some(b.manifest.model.semantic_hash.clone())),
            verified: Some(b.verification.valid),
            ..UiArtifactIdentity::default()
        }),
        Opened::ModelEvents(m) => Some(UiArtifactIdentity {
            model_semantic_hash: Some(m.model_semantic_hash.clone()),
            ..UiArtifactIdentity::default()
        }),
        Opened::Binding(b) => Some(UiArtifactIdentity {
            source_hash: Some(b.report.source_hash.clone()),
            profile_hash: Some(b.report.profile_hash.clone()),
            semantic_event_fingerprint: Some(b.report.semantic_event_fingerprint.clone()),
            ..UiArtifactIdentity::default()
        }),
        Opened::Model(m) => Some(UiArtifactIdentity {
            model_semantic_hash: Some(m.model_semantic_hash.clone()),
            compiles: Some(m.compile_error.is_none()),
            ..UiArtifactIdentity::default()
        }),
        Opened::Invalid { reason, .. } => Some(UiArtifactIdentity {
            reason: Some(reason.clone()),
            ..UiArtifactIdentity::default()
        }),
        _ => None,
    };
    UiArtifact {
        index: index + 1,
        kind: entry.kind_word().to_string(),
        name: entry.name(),
        status: entry.status_word(),
        selected,
        identity,
        attempt: entry.project_run().map(|(_, attempt)| attempt.to_string()),
        path: full.then(|| entry.path().display().to_string()),
    }
}

/// Every path the workspace was given or opened, longest first, each with its file name: a
/// path holding spaces is replaced whole, which the word-by-word rule cannot do.
fn known_paths(app: &App) -> Vec<(String, String)> {
    let mut paths: BTreeSet<std::path::PathBuf> = app.paths.iter().cloned().collect();
    paths.extend(app.opened.iter().map(|e| e.path().to_path_buf()));
    paths.extend(app.marks.iter().map(|(project, _)| project.clone()));
    let mut out: Vec<(String, String)> = paths
        .into_iter()
        .filter_map(|path| {
            let name = path.file_name()?.to_string_lossy().into_owned();
            Some((path.display().to_string(), name))
        })
        .collect();
    out.sort_by_key(|(path, _)| std::cmp::Reverse(path.len()));
    out
}

fn replace_known(text: &str, known: &[(String, String)]) -> String {
    known.iter().fold(text.to_string(), |text, (path, name)| {
        text.replace(path, name)
    })
}

fn command(
    entry: &JournalEntry,
    full: bool,
    subjects: &BTreeSet<String>,
    known: &[(String, String)],
) -> UiCommandRecord {
    let text = |value: &str| {
        if full {
            value.to_string()
        } else {
            redact(&replace_known(value, known), subjects)
        }
    };
    // The argument of `subject` is an id; of the others, text that may hold a path.
    let argument = if full
        || !matches!(entry.command.as_str(), "subject")
        || matches!(
            entry.argument.as_str(),
            "" | "next" | "prev" | "previous" | "all" | "none"
        ) {
        text(&entry.argument)
    } else {
        "<subject>".to_string()
    };
    UiCommandRecord {
        source: entry.source.to_string(),
        command: entry.command.clone(),
        argument,
        ok: entry.ok,
        message: text(&entry.message),
    }
}

/// The actions as a `--script`, or why they cannot be written as one.
pub fn script(app: &App) -> Result<String, String> {
    if app.actions_dropped > 0 {
        return Err(format!(
            "the first {} actions are no longer kept",
            app.actions_dropped
        ));
    }
    app.actions
        .iter()
        .map(|action| {
            action
                .script()
                .ok_or_else(|| format!("{action:?} has no script form"))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(|tokens| tokens.join(","))
}

/// The record of the workspace as it stands, as JSON.
pub fn record(app: &App, full: bool) -> Value {
    serde_json::to_value(typed(app, full)).expect("the diagnostic record serializes")
}

/// The record of the workspace as it stands.
pub fn typed(app: &App, full: bool) -> UiDiagnostic {
    let subjects = subject_ids(app);
    let known = known_paths(app);
    let text = |value: &str| {
        if full {
            value.to_string()
        } else {
            redact(&replace_known(value, &known), &subjects)
        }
    };
    let comparison = app.comparison.as_ref().map(|state| UiComparison {
        shown: matches!(app.view, crate::app::MainView::Compare(_)),
        reference: state.comparison.reference.clone(),
        candidate: state.candidate_result().map(|c| c.attempt_id.clone()),
        candidate_letter: state.candidate_letter().to_string(),
        candidate_position: state.candidate.max(1),
        compared_candidates: state.compared_candidates(),
        pair: state.pair(),
        candidates: state
            .comparison
            .candidates
            .iter()
            .map(|c| UiComparisonCandidate {
                attempt: c.attempt_id.clone(),
                letter: state.letter_of(&c.attempt_id).map(|l| l.to_string()),
                standing: c.standing.word().to_string(),
            })
            .collect(),
        ranking: crate::views::compare::verdict_word(&state.comparison.ranking).to_string(),
        uncertainty: crate::views::compare::uncertainty_word(&state.comparison.uncertainty)
            .to_string(),
        comparison_id: state.comparison.comparison_id.clone(),
        recorded: state.recorded.clone(),
        decided: state.decided.clone(),
    });
    let commands: Vec<UiCommandRecord> = app
        .journal
        .iter()
        .map(|entry| command(entry, full, &subjects, &known))
        .collect();
    let latest_error = app
        .journal
        .iter()
        .rev()
        .find(|entry| !entry.ok)
        .map(|entry| command(entry, full, &subjects, &known));
    let (script, script_note) = if full {
        match script(app) {
            Ok(script) => (Some(script), None),
            Err(reason) => (None, Some(reason)),
        }
    } else {
        (
            None,
            Some("withheld: typed text may hold paths or subject ids; `report --full` includes the script".to_string()),
        )
    };
    UiDiagnostic {
        schema_version: SCHEMA_VERSION.to_string(),
        workspace_version: app.version.to_string(),
        full,
        redaction: if full {
            "none: paths, subject ids and typed text are included"
        } else {
            "paths are file names, subject ids and typed text are withheld; no record value is included"
        }
        .to_string(),
        terminal: UiTerminal {
            columns: app.size.0,
            rows: app.size.1,
            color: format!("{:?}", app.theme.depth).to_lowercase(),
            glyphs: app.theme.glyphs,
        },
        focus: app.focus.word().to_string(),
        view: app.view.word().to_string(),
        help_shown: app.help,
        artifacts: app
            .opened
            .iter()
            .enumerate()
            .map(|(i, entry)| artifact(entry, i, i == app.selected, full))
            .collect(),
        selection: UiSelection {
            artifact: app.selected_entry().map(|e| e.name()),
            subject: match (&app.subject, full) {
                (Some(subject), true) => Some(subject.clone()),
                (Some(_), false) => Some("<subject>".to_string()),
                (None, _) => None,
            },
            endpoint: app.endpoint.clone(),
            replicate: app.replicate,
            time_window: app.x_window.map(|(lo, hi)| [lo, hi]),
            runs_filter: text(&app.runs_filter),
            strip_row: app.events_cursor,
            plot_cursor: app.plot_cursor,
            residual: app.residual.name().to_string(),
            log_y: app.log_y,
            labels: app.labels,
            monitor_held_record: app.monitor_hold,
        },
        marks: app.marks.iter().map(|(_, attempt)| attempt.clone()).collect(),
        comparison,
        draft: app.draft_word(),
        status: UiStatusLine {
            text: text(&app.status),
            kind: format!("{:?}", app.status_kind).to_lowercase(),
        },
        latest_error,
        commands,
        actions: app.actions.len() + app.actions_dropped,
        script,
        script_note,
    }
}

/// The record as the text the overlay shows and `report PATH` writes.
pub fn text(app: &App, full: bool) -> String {
    // What a reader wants first comes first: what the screen was and what was refused, then
    // the selection and the pair, then the lists.
    const ORDER: [&str; 19] = [
        "schema_version",
        "workspace_version",
        "full",
        "redaction",
        "terminal",
        "focus",
        "view",
        "help_shown",
        "status",
        "latest_error",
        "selection",
        "marks",
        "comparison",
        "draft",
        "commands",
        "artifacts",
        "actions",
        "script",
        "script_note",
    ];
    let record = record(app, full);
    let Some(fields) = record.as_object() else {
        return String::new();
    };
    let keys = ORDER
        .iter()
        .copied()
        .filter(|key| fields.contains_key(*key))
        .chain(
            fields
                .keys()
                .map(String::as_str)
                .filter(|key| !ORDER.contains(key)),
        );
    let body: Vec<String> = keys
        .map(|key| {
            let value = serde_json::to_string_pretty(&fields[key]).unwrap_or_default();
            format!("  {}: {}", Value::from(key), value.replace('\n', "\n  "))
        })
        .collect();
    format!("{{\n{}\n}}\n", body.join(",\n"))
}

/// The actions of a `--script`.
pub fn parse_script(script: &str) -> Result<Vec<Action>, String> {
    script
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|name| Action::parse(name).ok_or_else(|| format!("`{name}` is not an action")))
        .collect()
}

/// Base64, for the OSC 52 clipboard sequence.
pub fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (chunk[0] as u32) << 16
            | (chunk.get(1).copied().unwrap_or(0) as u32) << 8
            | chunk.get(2).copied().unwrap_or(0) as u32;
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// The terminal sequence that sets the system clipboard where the terminal accepts it.
pub fn osc52(text: &str) -> String {
    format!("\x1b]52;c;{}\x07", base64(text.as_bytes()))
}

/// What each opened artifact's own records report about its run (issue #335): a fit's declared
/// objective, convergence flag, failed subjects and audit, and its uncertainty's qualification.
/// Read from the records, never derived; an artifact with neither carries its status alone.
pub fn reported(app: &App) -> Vec<mantra_cli::ui_contract::UiReportedStatus> {
    use mantra_cli::ui_contract::{UiReportedFit, UiReportedStatus, UiReportedUncertainty};
    app.opened
        .iter()
        .enumerate()
        .map(|(index, entry)| UiReportedStatus {
            artifact: index + 1,
            status: entry.status_word(),
            fit: entry.fit().map(|fit| UiReportedFit {
                objective: fit.minimized_name(),
                converged: fit.converged,
                stopped_at_noise_floor: fit.stopped_at_noise_floor,
                optimizer: fit.optimizer.clone(),
                total_subjects: fit.population_evaluation.as_ref().map(|p| p.total_subjects),
                failed_subjects: fit
                    .population_evaluation
                    .as_ref()
                    .map(|p| p.failed_subjects),
                conditional_hessian_audit: fit.audit_message(),
                uncertainty_unavailable: fit.uncertainty_unavailable.clone(),
            }),
            uncertainty: match entry {
                Opened::Bundle(b) => b.uncertainty.as_ref().map(|u| UiReportedUncertainty {
                    status: u.status.clone(),
                    qualified: u.qualified,
                    metric_outcome: u.metric_outcome.clone(),
                }),
                _ => None,
            },
        })
        .collect()
}
