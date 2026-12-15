//! `mantra status` (issue #417): the runs that keep a status snapshot, and one run's snapshot.
//!
//! Interactive: it reads the local runtime directory of the user's own runs, so it has no R
//! function and no parity case. Liveness is the pid's on the host the snapshot names; a snapshot of
//! a process that is gone is stale, reported once and removed.

use crate::progress::event::EventKind;
use crate::progress::render::{self, Style};
use crate::progress::snapshot::{self, StatusSnapshot};
use crate::progress::ProgressFormat;
use crate::Frontend;
use anyhow::{bail, Result};
use std::path::Path;
use std::time::Duration;

/// How often `--follow` reads the file.
const FOLLOW_POLL: Duration = Duration::from_millis(200);

/// Whether the process a snapshot names is running: `None` when it runs on another host or the
/// platform cannot tell.
fn alive(snapshot: &StatusSnapshot) -> Option<bool> {
    mantra_api::jobs::state::process_alive(snapshot.pid, &snapshot.hostname)
}

fn age(ms: u64) -> String {
    let seconds = ms / 1000;
    match seconds {
        s if s < 60 => format!("{s}s"),
        s if s < 3600 => format!("{}m{:02}s", s / 60, s % 60),
        s => format!("{}h{:02}m", s / 3600, (s % 3600) / 60),
    }
}

/// An event as the status line shows it, without color.
fn plain(event: &crate::progress::event::ProgressEvent) -> String {
    render::human(
        event,
        Style {
            color: false,
            columns: None,
        },
    )
    .text
}

/// One line of the listing.
fn summary(snapshot: &StatusSnapshot) -> String {
    let phase = snapshot
        .events
        .iter()
        .rev()
        .find_map(|e| e.phase.clone())
        .unwrap_or_else(|| "-".into());
    let latest = snapshot
        .events
        .iter()
        .rev()
        .find(|e| e.event != EventKind::RunStarted)
        .map(plain)
        .unwrap_or_default();
    format!(
        "{:>8}  {:<20}  {:>8}  {:<14}  {}",
        snapshot.pid,
        snapshot.command,
        age(snapshot.elapsed_ms),
        phase,
        latest
    )
}

fn print_snapshot(frontend: &dyn Frontend, snapshot: &StatusSnapshot, format: ProgressFormat) {
    match format {
        ProgressFormat::Jsonl => {
            frontend.stdout(&serde_json::to_string(snapshot).expect("a snapshot serializes"))
        }
        ProgressFormat::Human => {
            let mut text = format!(
                "pid {} on {}: mantra {} for {}{}\n",
                snapshot.pid,
                snapshot.hostname,
                snapshot.command,
                age(snapshot.elapsed_ms),
                if snapshot.ended { ", ended" } else { "" }
            );
            for event in &snapshot.events {
                text.push_str("  ");
                text.push_str(&plain(event));
                text.push('\n');
            }
            frontend.stdout(text.trim_end());
        }
    }
}

/// `mantra status [PID] [--follow] [--format human|jsonl]`.
pub fn status(
    frontend: &dyn Frontend,
    pid: Option<u32>,
    follow: bool,
    format: ProgressFormat,
) -> Result<()> {
    let dir = snapshot::status_dir();
    let Some(pid) = pid else {
        if follow {
            bail!("--follow reads one run: give its PID");
        }
        return list(frontend, &dir, format);
    };
    let path = snapshot::snapshot_path(&dir, pid);
    let read = || -> Result<StatusSnapshot> {
        if !path.exists() {
            bail!(
                "no status snapshot for pid {pid} in {} (a `mantra` run keeps one unless it was started with `--status-snapshot off` or `{}=off`)",
                dir.display(),
                snapshot::STATUS_SNAPSHOT_ENV
            );
        }
        snapshot::read(&path)
    };
    let mut current = read()?;
    print_snapshot(frontend, &current, format);
    if !follow {
        if !current.ended && alive(&current) == Some(false) {
            frontend.warning(&format!(
                "pid {pid} is gone and its snapshot never ended: it stopped without finishing"
            ));
        }
        return Ok(());
    }
    loop {
        if current.ended {
            return Ok(());
        }
        if alive(&current) == Some(false) {
            // The last write may have landed after the previous read.
            let last = read()?;
            if last.writes != current.writes {
                print_snapshot(frontend, &last, format);
            }
            if !last.ended {
                bail!(
                    "pid {pid} is gone and its snapshot never ended: it stopped without finishing"
                );
            }
            return Ok(());
        }
        std::thread::sleep(FOLLOW_POLL);
        let next = read()?;
        if next.writes != current.writes {
            print_snapshot(frontend, &next, format);
            current = next;
        }
    }
}

/// The runs that keep a snapshot. A run that ended, or whose process is gone, is listed once and
/// its file removed.
fn list(frontend: &dyn Frontend, dir: &Path, format: ProgressFormat) -> Result<()> {
    let mut text = String::new();
    if format == ProgressFormat::Human {
        text.push_str(&format!(
            "{:>8}  {:<20}  {:>8}  {:<14}  {}\n",
            "PID", "COMMAND", "ELAPSED", "PHASE", "LATEST"
        ));
    }
    let mut rows = 0;
    for (path, snapshot) in snapshot::read_all(dir) {
        let state = match (snapshot.ended, alive(&snapshot)) {
            (true, _) => Some("ended"),
            (false, Some(false)) => Some("stale"),
            (false, _) => None,
        };
        match format {
            ProgressFormat::Jsonl => {
                text.push_str(&serde_json::to_string(&snapshot)?);
                text.push('\n');
            }
            ProgressFormat::Human => {
                text.push_str(&summary(&snapshot));
                if let Some(state) = state {
                    text.push_str(&format!("  [{state}]"));
                }
                text.push('\n');
            }
        }
        rows += 1;
        if state.is_some() {
            let _ = std::fs::remove_file(&path);
        }
    }
    if rows == 0 && format == ProgressFormat::Human {
        text = format!("no run keeps a status snapshot in {}\n", dir.display());
    }
    frontend.stdout(text.trim_end());
    Ok(())
}
