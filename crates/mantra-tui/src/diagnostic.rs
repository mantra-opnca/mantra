//! The diagnostic record (issue #189): what a user hands over when a screen feels wrong. It
//! holds the workspace's state by identity (focus, view, selection, the comparison's pair, the
//! commands run with how each ended, the latest refusal) and, in its full form, the actions
//! that replay it headlessly. By default it carries no directory, no subject id and no typed
//! text; `report --full` includes them, and the overlay shows exactly what will be written.
//!
//! The record is the workspace's own (`mantra.ui-diagnostic/v1alpha1`), not one of the CLI's
//! generated schemas: the CLI library cannot depend on this crate.

use crate::action::Action;
use crate::app::{App, JournalEntry};
use crate::open::Opened;
use serde_json::{json, Value};
use std::collections::BTreeSet;

pub const SCHEMA_VERSION: &str = "mantra.ui-diagnostic/v1alpha1";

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

fn artifact(entry: &Opened, index: usize, selected: bool, full: bool) -> Value {
    let mut out = json!({
        "index": index + 1,
        "kind": entry.kind_word(),
        "name": entry.name(),
        "status": entry.status_word(),
        "selected": selected,
    });
    let digests = match entry {
        Opened::Bundle(b) => json!({
            "bundle_id": b.manifest.bundle_id,
            "command": b.manifest.command,
            "model_semantic_hash": b.manifest.model.semantic_hash,
            "verified": b.verification.valid,
        }),
        Opened::ModelEvents(m) => json!({ "model_semantic_hash": m.model_semantic_hash }),
        Opened::Binding(b) => json!({
            "source_hash": b.report.source_hash,
            "profile_hash": b.report.profile_hash,
            "semantic_event_fingerprint": b.report.semantic_event_fingerprint,
        }),
        Opened::Model(m) => json!({
            "model_semantic_hash": m.model_semantic_hash,
            "compiles": m.compile_error.is_none(),
        }),
        Opened::Invalid { reason, .. } => json!({ "reason": reason }),
        _ => Value::Null,
    };
    if !digests.is_null() {
        out["identity"] = digests;
    }
    if let Some((_, attempt)) = entry.project_run() {
        out["attempt"] = json!(attempt);
    }
    if full {
        out["path"] = json!(entry.path().display().to_string());
    }
    out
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
) -> Value {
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
    json!({
        "source": entry.source,
        "command": entry.command,
        "argument": argument,
        "ok": entry.ok,
        "message": text(&entry.message),
    })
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

/// The record of the workspace as it stands.
pub fn record(app: &App, full: bool) -> Value {
    let subjects = subject_ids(app);
    let known = known_paths(app);
    let text = |value: &str| {
        if full {
            value.to_string()
        } else {
            redact(&replace_known(value, &known), &subjects)
        }
    };
    let comparison = match &app.comparison {
        Some(state) => json!({
            "shown": matches!(app.view, crate::app::MainView::Compare(_)),
            "reference": state.comparison.reference,
            "candidate": state.candidate_result().map(|c| c.attempt_id.clone()),
            "candidate_letter": state.candidate_letter().to_string(),
            "candidate_position": state.candidate.max(1),
            "compared_candidates": state.compared_candidates(),
            "pair": state.pair(),
            "candidates": state.comparison.candidates.iter().map(|c| json!({
                "attempt": c.attempt_id,
                "letter": state.letter_of(&c.attempt_id).map(|l| l.to_string()),
                "standing": c.standing.word(),
            })).collect::<Vec<_>>(),
            "ranking": crate::views::compare::verdict_word(&state.comparison.ranking),
            "uncertainty": crate::views::compare::uncertainty_word(&state.comparison.uncertainty),
            "comparison_id": state.comparison.comparison_id,
            "recorded": state.recorded,
            "decided": state.decided,
        }),
        None => Value::Null,
    };
    let commands: Vec<Value> = app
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
            Ok(script) => (json!(script), Value::Null),
            Err(reason) => (Value::Null, json!(reason)),
        }
    } else {
        (
            Value::Null,
            json!("withheld: typed text may hold paths or subject ids; `report --full` includes the script"),
        )
    };
    json!({
        "schema_version": SCHEMA_VERSION,
        "workspace_version": app.version,
        "full": full,
        "redaction": if full {
            "none: paths, subject ids and typed text are included"
        } else {
            "paths are file names, subject ids and typed text are withheld; no record value is included"
        },
        "terminal": {
            "columns": app.size.0,
            "rows": app.size.1,
            "color": format!("{:?}", app.theme.depth).to_lowercase(),
            "glyphs": app.theme.glyphs,
        },
        "focus": app.focus.word(),
        "view": app.view.word(),
        "help_shown": app.help,
        "artifacts": app.opened.iter().enumerate()
            .map(|(i, entry)| artifact(entry, i, i == app.selected, full))
            .collect::<Vec<_>>(),
        "selection": {
            "artifact": app.selected_entry().map(|e| e.name()),
            "subject": match (&app.subject, full) {
                (Some(subject), true) => json!(subject),
                (Some(_), false) => json!("<subject>"),
                (None, _) => Value::Null,
            },
            "replicate": app.replicate,
            "time_window": app.x_window.map(|(lo, hi)| json!([lo, hi])),
            "runs_filter": text(&app.runs_filter),
            "strip_row": app.events_cursor,
            "plot_cursor": app.plot_cursor,
            "residual": app.residual.name(),
            "log_y": app.log_y,
            "labels": app.labels,
            "monitor_held_record": app.monitor_hold,
        },
        "marks": app.marks.iter().map(|(_, attempt)| attempt.clone()).collect::<Vec<_>>(),
        "comparison": comparison,
        "draft": app.draft_word(),
        "status": {
            "text": text(&app.status),
            "kind": format!("{:?}", app.status_kind).to_lowercase(),
        },
        "latest_error": latest_error,
        "commands": commands,
        "actions": app.actions.len() + app.actions_dropped,
        "script": script,
        "script_note": script_note,
    })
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
