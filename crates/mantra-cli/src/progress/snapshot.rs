//! The status snapshot a run keeps where another process can read it (issue #417;
//! `docs/cli-output.md`, "Status snapshots").
//!
//! A run whose status is captured, discarded or off can still be probed: the reporter thread keeps
//! the run's latest status, as `mantra.progress-event/v1alpha1` events at normal verbosity, in one
//! file per process under a local runtime directory, replaced atomically at most once per
//! `--progress-interval` and marked ended when the run ends. `mantra status` lists and reads the
//! files. Like every other status, a snapshot is presentation of one process: nothing a run
//! computes reads it, and it holds nothing beyond what status events carry.
//!
//! The file is written by the reporter thread only; a producer never touches it. `SIGUSR1` (and
//! `SIGINFO` where the platform has it, Ctrl-T in a terminal) sets a flag that thread reads on its
//! next wake-up, so the snapshot is rewritten within one poll.

use super::controller::{Controller, Lifecycle, Milestone, Snapshot};
use super::event::{EventKind, ProgressEvent};
use super::options::Verbosity;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub const STATUS_SNAPSHOT_SCHEMA: &str = "mantra.status-snapshot/v1alpha1";
/// Overrides the directory snapshots are kept in.
pub const STATUS_DIR_ENV: &str = "MANTRA_STATUS_DIR";
/// `off` turns snapshots off for every command that does not say otherwise (a script that starts
/// many short commands); `on` turns them on where they are off by default.
pub const STATUS_SNAPSHOT_ENV: &str = "MANTRA_STATUS_SNAPSHOT";

/// One run's latest status, as `mantra status` reads it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra status snapshot")]
pub struct StatusSnapshot {
    /// Always `mantra.status-snapshot/v1alpha1`.
    pub schema_version: String,
    pub pid: u32,
    /// The host the process runs on; liveness is checked only there.
    pub hostname: String,
    /// The subcommand.
    pub command: String,
    /// Wall-clock start, in milliseconds since the Unix epoch.
    pub started_unix_ms: u64,
    /// Milliseconds since the start at this write, on a monotonic clock.
    pub elapsed_ms: u64,
    /// How many times the file was written, this write included.
    pub writes: u64,
    /// The run's events as status shows them at normal verbosity: `run_started`, then the latest
    /// phase event, the latest count, iteration or search event, the latest stage, the warning
    /// summary and the end, each where there is one, in that order.
    pub events: Vec<ProgressEvent>,
    /// The run has ended: its last event is `run_completed`, `run_partial` or `run_failed`.
    pub ended: bool,
}

/// Where snapshots are kept: `MANTRA_STATUS_DIR`, else `$XDG_RUNTIME_DIR/mantra/runs`, else the
/// temporary directory's `mantra-runs-<user>` (the user's own, so `mantra status` sees only the
/// user's runs).
pub fn status_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os(STATUS_DIR_ENV) {
        return PathBuf::from(dir);
    }
    if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") {
        return PathBuf::from(dir).join("mantra").join("runs");
    }
    std::env::temp_dir().join(format!("mantra-runs-{}", user_tag()))
}

#[cfg(unix)]
fn user_tag() -> String {
    // SAFETY: getuid has no failure mode and reads no memory.
    unsafe { libc::getuid() }.to_string()
}

#[cfg(not(unix))]
fn user_tag() -> String {
    std::env::var("USERNAME").unwrap_or_else(|_| "user".into())
}

/// The snapshot file of process `pid`.
pub fn snapshot_path(dir: &Path, pid: u32) -> PathBuf {
    dir.join(format!("{pid}.json"))
}

static DUMP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_dump_signal(_: libc::c_int) {
    DUMP.store(true, Ordering::Relaxed);
}

/// Asks the reporter to write the snapshot at once on `SIGUSR1`, and on `SIGINFO` where the
/// platform has one. The handler only sets a flag. Installed by the `mantra` binary, once, when
/// its run keeps a snapshot.
pub fn install_dump_signals() {
    #[cfg(unix)]
    {
        let handler = on_dump_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        // SAFETY: the handler only stores to an atomic, which is async-signal-safe.
        unsafe {
            libc::signal(libc::SIGUSR1, handler);
            #[cfg(any(
                target_os = "macos",
                target_os = "ios",
                target_os = "freebsd",
                target_os = "dragonfly",
                target_os = "netbsd",
                target_os = "openbsd"
            ))]
            libc::signal(libc::SIGINFO, handler);
        }
    }
}

/// Whether a dump was asked for since the last call.
pub(crate) fn dump_requested() -> bool {
    DUMP.swap(false, Ordering::Relaxed)
}

/// The reporter thread's view of the snapshot: its own controller at normal verbosity (whatever
/// status shows), the latest event of each kind, and the file.
pub(crate) struct SnapshotWriter {
    path: PathBuf,
    staging: PathBuf,
    controller: Controller,
    taken: u64,
    header: StatusSnapshot,
    started: Option<ProgressEvent>,
    phase: Option<ProgressEvent>,
    latest: Option<ProgressEvent>,
    stage: Option<ProgressEvent>,
    warnings: Option<ProgressEvent>,
    end: Option<ProgressEvent>,
    interval: Duration,
    last_write: Option<Duration>,
    dirty: bool,
    failed: bool,
}

impl SnapshotWriter {
    /// A writer into `dir`, which is created user-only; `None` when it cannot be (a snapshot is
    /// best effort and never fails a run).
    pub fn create(
        dir: &Path,
        command: &str,
        interval: Duration,
        started_unix_ms: u64,
    ) -> Option<Self> {
        create_private_dir(dir).ok()?;
        let pid = std::process::id();
        let path = snapshot_path(dir, pid);
        Some(Self {
            staging: dir.join(format!(".{pid}.json.tmp")),
            path,
            controller: Controller::new(command, Verbosity::Normal, interval, true),
            taken: 0,
            header: StatusSnapshot {
                schema_version: STATUS_SNAPSHOT_SCHEMA.to_string(),
                pid,
                hostname: mantra_api::jobs::state::local_hostname(),
                command: command.to_string(),
                started_unix_ms,
                elapsed_ms: 0,
                writes: 0,
                events: Vec::new(),
                ended: false,
            },
            started: None,
            phase: None,
            latest: None,
            stage: None,
            warnings: None,
            end: None,
            interval,
            last_write: None,
            dirty: false,
            failed: false,
        })
    }

    fn absorb(&mut self, events: Vec<ProgressEvent>) {
        for event in events {
            self.dirty = true;
            let slot = match event.event {
                EventKind::RunStarted => &mut self.started,
                EventKind::PhaseStarted | EventKind::PhaseCompleted => &mut self.phase,
                EventKind::Progress
                | EventKind::FitIteration
                | EventKind::SearchGeneration
                | EventKind::SearchStopped
                | EventKind::PolishStarted => &mut self.latest,
                EventKind::StageStarted => &mut self.stage,
                EventKind::WarningSummary => &mut self.warnings,
                EventKind::RunCompleted | EventKind::RunPartial | EventKind::RunFailed => {
                    &mut self.end
                }
                EventKind::ArtifactWritten => continue,
            };
            *slot = Some(event);
        }
    }

    pub fn start(&mut self, started_unix_ms: u64) {
        let events = self.controller.start(started_unix_ms, Default::default());
        self.absorb(events);
    }

    pub fn lifecycle(&mut self, now: Duration, lifecycle: Lifecycle) {
        let events = self.controller.lifecycle(now, lifecycle);
        self.absorb(events);
    }

    pub fn milestone(&mut self, now: Duration, milestone: Milestone) {
        let events = self.controller.milestone(now, milestone);
        self.absorb(events);
    }

    /// The interval's work: a pending phase announced, and the latest count or iteration taken
    /// with this writer's own cursor (the status line's is its own).
    pub fn tick(&mut self, now: Duration, take: impl FnOnce(&mut u64) -> Option<(Snapshot, u64)>) {
        let events = self.controller.tick(now);
        self.absorb(events);
        if self.controller.snapshot_due(now) {
            if let Some((snapshot, coalesced)) = take(&mut self.taken) {
                let events = self.controller.snapshot(now, snapshot, coalesced);
                self.absorb(events);
            }
        }
    }

    /// The directory [`prune`] clears of other runs' snapshots, and this run's own, which it
    /// keeps: the reporter prunes outside its locks (issue #436).
    pub fn prune_target(&self) -> Option<(PathBuf, PathBuf)> {
        Some((self.path.parent()?.to_path_buf(), self.path.clone()))
    }

    /// Takes the latest coalesced update now, due or not: before a milestone, so what came
    /// before it is shown before it.
    pub fn flush(&mut self, now: Duration, take: impl FnOnce(&mut u64) -> Option<(Snapshot, u64)>) {
        if let Some((snapshot, coalesced)) = take(&mut self.taken) {
            let events = self.controller.snapshot(now, snapshot, coalesced);
            self.absorb(events);
        }
    }

    /// The snapshot as it stands.
    pub fn snapshot(&self, now: Duration) -> StatusSnapshot {
        let mut snapshot = self.header.clone();
        snapshot.elapsed_ms = now.as_millis() as u64;
        snapshot.writes = self.header.writes + 1;
        snapshot.events = [
            &self.started,
            &self.phase,
            &self.latest,
            &self.stage,
            &self.warnings,
            &self.end,
        ]
        .into_iter()
        .flatten()
        .cloned()
        .collect();
        snapshot.ended = self.end.is_some();
        snapshot
    }

    /// Writes the snapshot when something changed and the interval has passed since the last
    /// write, or at once when `now_anyway` (a dump asked for, the end of the run). The first
    /// failed write stops the snapshot for the rest of the run.
    pub fn write(&mut self, now: Duration, now_anyway: bool) {
        if self.failed {
            return;
        }
        let due = self
            .last_write
            .is_none_or(|last| now.saturating_sub(last) >= self.interval);
        if !(now_anyway || (self.dirty && due)) {
            return;
        }
        let snapshot = self.snapshot(now);
        match write_atomically(&self.staging, &self.path, &snapshot) {
            Ok(()) => {
                self.header.writes = snapshot.writes;
                self.last_write = Some(now);
                self.dirty = false;
            }
            Err(_) => self.failed = true,
        }
    }
}

/// An ended run's snapshot is kept this long after its last write, for `mantra status` to show.
pub const ENDED_KEPT: Duration = Duration::from_secs(10 * 60);
/// A snapshot whose process is gone without ending (a crash, a kill) is kept this long.
pub const STALE_KEPT: Duration = Duration::from_secs(24 * 60 * 60);

/// Removes the snapshots other runs left behind: ended ones written more than [`ENDED_KEPT`]
/// ago, and those of this host's processes that are gone, written more than [`STALE_KEPT`] ago.
/// Every run calls it once from its reporter thread, at the thread's first idle moment and never
/// before the run's own lines (issue #436), so a script or test suite that starts many commands
/// leaves at most the last few minutes of them.
pub fn prune(dir: &Path, own: &Path) {
    let now = std::time::SystemTime::now();
    for (path, snapshot) in read_all(dir) {
        if path == own {
            continue;
        }
        let Some(age) = std::fs::metadata(&path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|modified| now.duration_since(modified).ok())
        else {
            continue;
        };
        let gone = || {
            mantra_api::jobs::state::process_alive(snapshot.pid, &snapshot.hostname) == Some(false)
        };
        if (snapshot.ended && age > ENDED_KEPT) || (!snapshot.ended && age > STALE_KEPT && gone()) {
            let _ = std::fs::remove_file(&path);
        }
    }
}

fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Replaces `path` with `snapshot` by a rename, so a reader sees the old file or the new one,
/// never a part.
fn write_atomically(staging: &Path, path: &Path, snapshot: &StatusSnapshot) -> std::io::Result<()> {
    use std::io::Write;
    let mut bytes = serde_json::to_vec(snapshot).map_err(std::io::Error::other)?;
    bytes.push(b'\n');
    {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(staging)?;
        file.write_all(&bytes)?;
    }
    std::fs::rename(staging, path)
}

/// Every snapshot file in `dir`, read; a file that does not parse is skipped.
pub fn read_all(dir: &Path) -> Vec<(PathBuf, StatusSnapshot)> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<(PathBuf, StatusSnapshot)> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension().is_some_and(|e| e == "json")
                && !path
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with('.'))
        })
        .filter_map(|path| {
            let snapshot = read(&path).ok()?;
            Some((path, snapshot))
        })
        .collect();
    out.sort_by_key(|(_, s)| (s.started_unix_ms, s.pid));
    out
}

pub fn read(path: &Path) -> anyhow::Result<StatusSnapshot> {
    let bytes = std::fs::read(path)?;
    let snapshot: StatusSnapshot = serde_json::from_slice(&bytes)?;
    if snapshot.schema_version != STATUS_SNAPSHOT_SCHEMA {
        anyhow::bail!(
            "{} is `{}`, not `{STATUS_SNAPSHOT_SCHEMA}`",
            path.display(),
            snapshot.schema_version
        );
    }
    Ok(snapshot)
}
