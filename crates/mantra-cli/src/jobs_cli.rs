//! `mantra job` (issue #189, Stage 2) and the hidden `supervise-job` arm: the job contract of
//! `docs/job-contract.md` as the `mantra` binary implements it. A job is a detached subprocess
//! supervised by another `mantra` process; the submitter returns as soon as the supervisor is
//! started, any client cancels by creating one file, the supervisor writes the exit record
//! last, and a job whose supervisor is gone without one stays `unknown` until someone
//! reconciles it by name. Nothing here computes: the supervisor runs the command and records
//! what it saw.

use super::{Cli, Ctx, Exit};
use anyhow::{Context, Result};
use clap::{CommandFactory, Subcommand};
use mantra_api::jobs::{
    self, create_job_directory, injected_flags, job_state, list_jobs, reconcile_lost,
    request_cancel, reserved_flag, resolve_job, write_json_atomically, ExitOutcome, JobExit,
    JobFiles, JobId, JobRequest, JobResult, JobState, JobStatus, JobSupervisorRecord, LastProgress,
    ProgressTail, ProjectBinding, Submitter, JOB_EXIT_SCHEMA, JOB_REQUEST_SCHEMA,
    JOB_SUPERVISOR_SCHEMA,
};
use mantra_api::project;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// How often the supervisor and a waiting client look at the job.
const POLL: Duration = Duration::from_millis(250);
/// How long a cancelled command is given after `SIGTERM` before `SIGKILL`.
const TERM_GRACE: Duration = Duration::from_secs(10);
/// What the supervisor itself writes (a registrar error, a refused request).
pub const SUPERVISOR_LOG: &str = "supervisor.log";

/// The arms of `mantra job`. Every one prints one JSON document on stdout; a job's result is
/// never on stdout, so a submission names `--bundle` or `--output`.
#[derive(Debug, Subcommand)]
pub enum JobCommand {
    /// Submits a `mantra` command as a detached job: `mantra job submit [--jobs-root DIR] --
    /// fit model.json events.json --bundle DIR`. The command must write its result with
    /// `--bundle` or `--output` (stdout never carries a job's result) and may carry no status
    /// flag (the supervisor injects the live feed's). Paths that exist relative to the working
    /// directory are made absolute. Returns the job's status as soon as its supervisor is
    /// started; `--wait` returns when the command has ended. Closing the terminal or the R
    /// session that submitted it does not touch the job.
    Submit {
        /// Where the job directory is made (`docs/job-contract.md` section 4).
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        /// Use this project's `jobs/` as the root. The job is a one-off job under that root; a
        /// project attempt is `mantra project submit`.
        #[arg(long)]
        project: Option<PathBuf>,
        /// Wait for the command to end and report its final state; the exit status is then the
        /// job's (failure for a failed, cancelled or unknown job).
        #[arg(long)]
        wait: bool,
        /// The `mantra` subcommand and its arguments, without `mantra`.
        #[arg(
            trailing_var_arg = true,
            allow_hyphen_values = true,
            required = true,
            value_name = "COMMAND"
        )]
        command: Vec<String>,
    },
    /// Lists the jobs one level under the root with their states, oldest first.
    List {
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        #[arg(long)]
        project: Option<PathBuf>,
    },
    /// Reports one job: its records, the state they imply, what the feed last said, and any
    /// record that did not parse. Always succeeds; the state is in the report.
    Status {
        /// A job id under the root, or a path to a job directory.
        job: String,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        #[arg(long)]
        project: Option<PathBuf>,
    },
    /// Reattaches to a job: echoes the live feed's new lines to stderr as they arrive, returns
    /// when the command has ended (or after `--timeout`), and prints the status then. The exit
    /// status is the job's: failure for a failed, cancelled or unknown job.
    Attach {
        job: String,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        #[arg(long)]
        project: Option<PathBuf>,
        /// Give up waiting after this long (`30s`, `5m`); the status printed is the one then.
        #[arg(long, value_name = "DURATION")]
        timeout: Option<String>,
    },
    /// Requests a cancellation: creates the job's `cancel` file, which the supervisor acts on
    /// (`SIGTERM` to the command's process group, `SIGKILL` ten seconds later). A job that has
    /// already ended is reported as it is. `--wait` returns once the command has ended.
    Cancel {
        job: String,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        #[arg(long)]
        project: Option<PathBuf>,
        #[arg(long)]
        wait: bool,
    },
    /// Writes an exit record of `lost {reason}` for a job whose supervisor is gone without one
    /// (a crash, a power loss, another host). The job stays `unknown`; the reason is kept.
    /// Refused for a running job or one that has an exit record.
    Reconcile {
        job: String,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        #[arg(long)]
        project: Option<PathBuf>,
        #[arg(long)]
        reason: String,
    },
}

impl JobCommand {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Submit { .. } => "job-submit",
            Self::List { .. } => "job-list",
            Self::Status { .. } => "job-status",
            Self::Attach { .. } => "job-attach",
            Self::Cancel { .. } => "job-cancel",
            Self::Reconcile { .. } => "job-reconcile",
        }
    }
}

fn now() -> String {
    mantra_api::bundle::format_utc_rfc3339(std::time::SystemTime::now())
}

fn print<T: serde::Serialize>(ctx: &Ctx<'_>, value: &T) -> Result<()> {
    ctx.frontend.stdout(&serde_json::to_string_pretty(value)?);
    Ok(())
}

fn root_of(jobs_root: Option<&Path>, project: Option<&Path>) -> PathBuf {
    jobs::jobs_root(jobs_root, project, &jobs::root::process_env).path
}

fn job_dir(job: &str, jobs_root: Option<&Path>, project: Option<&Path>) -> Result<PathBuf> {
    resolve_job(&root_of(jobs_root, project), job).map_err(anyhow::Error::msg)
}

/// Parses a duration flag: an integer with `ms`, `s`, `m` or `h`.
fn parse_duration(text: &str) -> Result<Duration> {
    let (number, unit) = text.trim().split_at(
        text.trim()
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(text.len()),
    );
    let value: u64 = number
        .parse()
        .with_context(|| format!("`{text}` is not a duration such as 30s, 5m or 250ms"))?;
    Ok(match unit.trim() {
        "ms" => Duration::from_millis(value),
        "s" | "" => Duration::from_secs(value),
        "m" => Duration::from_secs(value * 60),
        "h" => Duration::from_secs(value * 3600),
        other => anyhow::bail!("`{text}`: `{other}` is not ms, s, m or h"),
    })
}

/// Reports a state as the command's exit: a job that completed or is still at work succeeds,
/// one that failed, was cancelled or is unknown fails.
fn exit_of(state: JobState) -> Exit {
    match state {
        JobState::Failed | JobState::Cancelled | JobState::Unknown => Exit::Failure,
        _ => Exit::Success,
    }
}

pub(crate) fn run(ctx: &Ctx<'_>, action: JobCommand) -> Result<Exit> {
    match action {
        JobCommand::Submit {
            jobs_root,
            project,
            wait,
            command,
        } => {
            let root = root_of(jobs_root.as_deref(), project.as_deref());
            let cwd = std::env::current_dir().context("the working directory")?;
            let prepared = prepare_one_off(&command, &cwd)?;
            let frontend = ctx
                .frontend
                .environment()
                .frontend
                .map(|f| f.name)
                .unwrap_or_else(|| "mantra".to_string());
            let (_, dir) = submit_detached(&root, &prepared, &cwd, None, &frontend)?;
            if wait {
                wait_for_end(&dir, None, &|_| {});
            }
            let status = JobStatus::read(&dir);
            let state = status.state;
            print(ctx, &status)?;
            Ok(if wait { exit_of(state) } else { Exit::Success })
        }
        JobCommand::List { jobs_root, project } => {
            let root = root_of(jobs_root.as_deref(), project.as_deref());
            let jobs = list_jobs(&root).with_context(|| format!("list {}", root.display()))?;
            print(
                ctx,
                &serde_json::json!({
                    "jobs_root": root.display().to_string(),
                    "jobs": jobs,
                }),
            )?;
            Ok(Exit::Success)
        }
        JobCommand::Status {
            job,
            jobs_root,
            project,
        } => {
            let dir = job_dir(&job, jobs_root.as_deref(), project.as_deref())?;
            print(ctx, &JobStatus::read(&dir))?;
            Ok(Exit::Success)
        }
        JobCommand::Attach {
            job,
            jobs_root,
            project,
            timeout,
        } => {
            let dir = job_dir(&job, jobs_root.as_deref(), project.as_deref())?;
            let timeout = timeout.as_deref().map(parse_duration).transpose()?;
            let host = ctx.frontend.progress_host();
            let echo = |line: &str| match &host {
                Some(host) => {
                    let _ = host.try_send(line.to_string());
                }
                None => eprintln!("{line}"),
            };
            let state = wait_for_end(&dir, timeout, &echo);
            print(ctx, &JobStatus::read(&dir))?;
            Ok(exit_of(state))
        }
        JobCommand::Cancel {
            job,
            jobs_root,
            project,
            wait,
        } => {
            let dir = job_dir(&job, jobs_root.as_deref(), project.as_deref())?;
            let before = request_cancel(&dir).with_context(|| {
                format!("create {}", dir.join(jobs::record::CANCEL_FILE).display())
            })?;
            if before.is_terminal() || before == JobState::Unknown {
                ctx.frontend.warning(&format!(
                    "job {} had already ended ({}); the cancel file is left as a record of the request",
                    dir.display(),
                    before.word()
                ));
            } else if wait {
                wait_for_end(&dir, None, &|_| {});
            }
            print(ctx, &JobStatus::read(&dir))?;
            Ok(Exit::Success)
        }
        JobCommand::Reconcile {
            job,
            jobs_root,
            project,
            reason,
        } => {
            let dir = job_dir(&job, jobs_root.as_deref(), project.as_deref())?;
            reconcile_lost(&dir, &reason, now()).map_err(anyhow::Error::msg)?;
            print(ctx, &JobStatus::read(&dir))?;
            Ok(Exit::Success)
        }
    }
}

/// A submission the submitter has checked: the argv to record and the result it names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedSubmission {
    /// `mantra` first, paths absolute.
    pub argv: Vec<String>,
    pub subcommand: String,
    pub result: JobResult,
}

/// Checks a one-off submission (`docs/job-contract.md` section 1): the command parses, it is an
/// analysis command rather than this binary's own machinery, it carries no status flag, and it
/// writes its result with `--bundle` or `--output`. Existing relative paths are made absolute
/// against `cwd`, and the result path always is.
pub fn prepare_one_off(command: &[String], cwd: &Path) -> Result<PreparedSubmission> {
    let mut argv: Vec<String> = Vec::with_capacity(command.len() + 1);
    argv.push("mantra".into());
    argv.extend(command.iter().cloned());
    if let Some(flag) = reserved_flag(&argv) {
        anyhow::bail!(
            "`{flag}` is not accepted in a job's command: the supervisor injects the live feed's status flags (--progress on --progress-format jsonl --progress-file <job>/progress.jsonl --progress-interval 500ms --verbosity verbose)"
        );
    }
    let matches = Cli::command()
        .try_get_matches_from(&argv)
        .map_err(|error| anyhow::anyhow!("{}", error.to_string().trim_end()))?;
    let Some((subcommand, sub)) = matches.subcommand() else {
        anyhow::bail!("a job needs a mantra subcommand to run");
    };
    if matches!(
        subcommand,
        "job" | "project" | "ui" | "schema" | "supervise-job" | "optimizers" | "units"
    ) {
        anyhow::bail!("`mantra {subcommand}` is not an analysis a job runs");
    }
    let path_of =
        |id: &str| -> Option<PathBuf> { sub.try_get_one::<PathBuf>(id).ok().flatten().cloned() };
    let result = match (path_of("bundle"), path_of("output")) {
        (Some(bundle), _) => JobResult::Bundle {
            path: absolute(&bundle, cwd).display().to_string(),
        },
        (None, Some(output)) => JobResult::Output {
            path: absolute(&output, cwd).display().to_string(),
        },
        (None, None) => anyhow::bail!(
            "a job's result is never on stdout: run `mantra {subcommand}` with --bundle DIR or --output FILE"
        ),
    };
    let argv = absolutize_argv(&argv, cwd, &result);
    Ok(PreparedSubmission {
        argv,
        subcommand: subcommand.to_string(),
        result,
    })
}

fn absolute(path: &Path, cwd: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    }
}

/// Every token (or `--flag=value` value) that names an existing path relative to `cwd` is made
/// absolute, and so is the result path whether it exists yet or not.
fn absolutize_argv(argv: &[String], cwd: &Path, result: &JobResult) -> Vec<String> {
    let result_path = PathBuf::from(result.path());
    let mut out = Vec::with_capacity(argv.len());
    let mut expect_result_value = false;
    for (index, token) in argv.iter().enumerate() {
        if index < 2 {
            out.push(token.clone());
            continue;
        }
        if expect_result_value {
            expect_result_value = false;
            out.push(result_path.display().to_string());
            continue;
        }
        if token == "--bundle" || token == "--output" {
            expect_result_value = true;
            out.push(token.clone());
            continue;
        }
        if let Some((flag, value)) = token.split_once('=').filter(|(f, _)| f.starts_with("--")) {
            if flag == "--bundle" || flag == "--output" {
                out.push(format!("{flag}={}", result_path.display()));
            } else if !value.is_empty() && cwd.join(value).exists() {
                out.push(format!(
                    "{flag}={}",
                    absolute(Path::new(value), cwd).display()
                ));
            } else {
                out.push(token.clone());
            }
            continue;
        }
        if !token.starts_with('-') && cwd.join(token).exists() {
            out.push(absolute(Path::new(token), cwd).display().to_string());
        } else {
            out.push(token.clone());
        }
    }
    out
}

/// Writes `request.json` under a new job directory and starts the detached supervisor. Returns
/// the job id and its directory as soon as the supervisor process exists.
pub fn submit_detached(
    root: &Path,
    prepared: &PreparedSubmission,
    cwd: &Path,
    binding: Option<ProjectBinding>,
    frontend: &str,
) -> Result<(JobId, PathBuf)> {
    let (job_id, dir) = create_job_directory(root, &prepared.subcommand)
        .with_context(|| format!("create a job directory under {}", root.display()))?;
    let request = JobRequest {
        schema_version: JOB_REQUEST_SCHEMA.into(),
        job_id: job_id.clone(),
        created_at: now(),
        argv: prepared.argv.clone(),
        cwd: cwd.display().to_string(),
        result: prepared.result.clone(),
        submitted_by: Submitter {
            frontend: frontend.to_string(),
            pid: std::process::id(),
            hostname: jobs::state::local_hostname(),
        },
        project: binding,
        external: None,
    };
    write_json_atomically(&dir.join(jobs::record::REQUEST_FILE), &request)?;
    spawn_supervisor(&dir)?;
    Ok((job_id, dir))
}

/// Starts `mantra supervise-job --job-dir DIR` detached from this process: a new session on
/// unix, stdin closed, its own stdout and stderr appended to `supervisor.log`. This process
/// never waits for it.
#[cfg(unix)]
pub(crate) fn spawn_supervisor(dir: &Path) -> Result<()> {
    use std::os::unix::process::CommandExt;
    let executable = super::project_cli::locate_mantra()?;
    let log = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(SUPERVISOR_LOG))?;
    let mut command = std::process::Command::new(&executable);
    command
        .arg("supervise-job")
        .arg("--job-dir")
        .arg(dir)
        .stdin(std::process::Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
    // SAFETY: setsid is async-signal-safe and touches nothing of the parent's state.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let child = command
        .spawn()
        .with_context(|| format!("start the supervisor {}", executable.display()))?;
    // The child is reaped by init once this process exits; nothing here waits on it.
    drop(child);
    Ok(())
}

#[cfg(not(unix))]
pub(crate) fn spawn_supervisor(_dir: &Path) -> Result<()> {
    anyhow::bail!("detached jobs are unsupported on this platform until their detachment is measured (docs/job-contract.md section 3)")
}

/// Polls the directory until its state is terminal or unknown, or `timeout` passes, echoing
/// each new line of the feed. Returns the state then.
pub fn wait_for_end(dir: &Path, timeout: Option<Duration>, echo: &dyn Fn(&str)) -> JobState {
    let started = Instant::now();
    let progress = dir.join(jobs::record::PROGRESS_FILE);
    let mut offset = 0u64;
    let mut pending = Vec::new();
    loop {
        echo_new_lines(&progress, &mut offset, &mut pending, echo);
        let state = job_state(&JobFiles::read(dir));
        if state.is_terminal() || state == JobState::Unknown {
            echo_new_lines(&progress, &mut offset, &mut pending, echo);
            return state;
        }
        if timeout.is_some_and(|t| started.elapsed() >= t) {
            return state;
        }
        std::thread::sleep(POLL);
    }
}

fn echo_new_lines(path: &Path, offset: &mut u64, pending: &mut Vec<u8>, echo: &dyn Fn(&str)) {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = fs::File::open(path) else {
        return;
    };
    let Ok(length) = file.metadata().map(|m| m.len()) else {
        return;
    };
    if length < *offset {
        *offset = 0;
        pending.clear();
    }
    if file.seek(SeekFrom::Start(*offset)).is_err() {
        return;
    }
    let mut bytes = Vec::new();
    if file.read_to_end(&mut bytes).is_err() {
        return;
    }
    *offset += bytes.len() as u64;
    pending.extend_from_slice(&bytes);
    while let Some(end) = pending.iter().position(|&b| b == b'\n') {
        let line: Vec<u8> = pending.drain(..=end).collect();
        let text = String::from_utf8_lossy(&line[..line.len() - 1]);
        if !text.trim().is_empty() {
            echo(&text);
        }
    }
}

/// The supervisor (`docs/job-contract.md` section 3). Runs in the detached process: starts the
/// command with the live feed injected (and, for a project job, the run-record destination),
/// writes `supervisor.json`, polls the command and the `cancel` file, ends a cancelled command
/// by `SIGTERM` to its process group then `SIGKILL`, writes `exit.json` last, and for a project
/// job runs the registrar. Its own stdout and stderr are `supervisor.log`.
pub(crate) fn supervise(ctx: &Ctx<'_>, dir: &Path) -> Result<Exit> {
    let request: JobRequest = {
        let path = dir.join(jobs::record::REQUEST_FILE);
        let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?
    };
    let stderr_path = dir.join(jobs::record::STDERR_FILE);
    let refuse = |reason: String| -> Result<Exit> {
        // A request the supervisor cannot run ends as a failed job with the reason in its
        // stderr log; no supervisor record, since no command started.
        let _ = fs::write(&stderr_path, format!("{reason}\n"));
        let exit = JobExit {
            schema_version: JOB_EXIT_SCHEMA.into(),
            ended_at: now(),
            outcome: ExitOutcome::Exited { code: 2 },
            cancelled: dir.join(jobs::record::CANCEL_FILE).exists(),
            result_present: request.result.is_present(),
            last_progress: None,
        };
        write_json_atomically(&dir.join(jobs::record::EXIT_FILE), &exit)?;
        eprintln!("{reason}");
        Ok(Exit::Failure)
    };
    if let Some(flag) = reserved_flag(&request.argv) {
        return refuse(format!(
            "request.json carries `{flag}`; a job's argv holds no status flag (docs/job-contract.md section 1)"
        ));
    }
    if request.argv.len() < 2 {
        return refuse("request.json names no subcommand".into());
    }
    let executable = match super::project_cli::locate_mantra() {
        Ok(path) => path,
        Err(error) => return refuse(error.to_string()),
    };
    let progress_file = dir.join(jobs::record::PROGRESS_FILE);
    let mut argv: Vec<String> = request.argv[1..].to_vec();
    argv.extend(injected_flags(&progress_file));
    if let JobResult::RunRecord { project, .. } = &request.result {
        argv.push("--record-run".into());
        argv.push(project.clone());
        argv.push("--attempt".into());
        argv.push(request.job_id.as_str().to_string());
    }
    let stdout = fs::File::create(dir.join(jobs::record::STDOUT_FILE))?;
    let stderr = fs::File::create(&stderr_path)?;
    let mut command = std::process::Command::new(&executable);
    command
        .args(&argv)
        .current_dir(&request.cwd)
        .stdin(std::process::Stdio::null())
        .stdout(stdout)
        .stderr(stderr);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Its own process group, so a cancellation reaches whatever it spawned.
        command.process_group(0);
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            return refuse(format!(
                "the command could not be started ({}): {error}",
                executable.display()
            ))
        }
    };
    let child_pid = child.id();
    let supervisor = JobSupervisorRecord {
        schema_version: JOB_SUPERVISOR_SCHEMA.into(),
        supervisor_pid: std::process::id(),
        child_pid,
        child_pgid: if cfg!(unix) {
            Some(i64::from(child_pid))
        } else {
            None
        },
        started_at: now(),
        hostname: jobs::state::local_hostname(),
        mantra_version: env!("CARGO_PKG_VERSION").into(),
    };
    write_json_atomically(&dir.join(jobs::record::SUPERVISOR_FILE), &supervisor)?;

    let cancel_file = dir.join(jobs::record::CANCEL_FILE);
    let mut terminated_at: Option<Instant> = None;
    let mut killed = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => {}
            Err(error) => break Err(error),
        }
        if cancel_file.exists() {
            match terminated_at {
                None => {
                    signal_group(child_pid, Signal::Term);
                    terminated_at = Some(Instant::now());
                }
                Some(at) if !killed && at.elapsed() >= TERM_GRACE => {
                    signal_group(child_pid, Signal::Kill);
                    killed = true;
                }
                _ => {}
            }
        }
        std::thread::sleep(POLL);
    };
    let outcome = match status {
        Ok(status) => match status.code() {
            Some(code) => ExitOutcome::Exited { code },
            None => {
                #[cfg(unix)]
                {
                    use std::os::unix::process::ExitStatusExt;
                    ExitOutcome::Signaled {
                        signal: status.signal().unwrap_or(0),
                    }
                }
                #[cfg(not(unix))]
                {
                    ExitOutcome::Lost {
                        reason: "no exit code".into(),
                    }
                }
            }
        },
        Err(error) => ExitOutcome::Lost {
            reason: format!("the supervisor could not wait for the command: {error}"),
        },
    };
    let mut tail = ProgressTail::new(1);
    let _ = tail.read_from(&progress_file);
    let exit = JobExit {
        schema_version: JOB_EXIT_SCHEMA.into(),
        ended_at: now(),
        outcome,
        cancelled: cancel_file.exists(),
        result_present: request.result.is_present(),
        last_progress: tail.last_event.as_ref().map(LastProgress::of_event),
    };
    write_json_atomically(&dir.join(jobs::record::EXIT_FILE), &exit)?;

    // A project job's result is registered as an attempt as soon as the command has ended
    // (`docs/project-contract.md` section 10); the registrar is idempotent, so a client that
    // waited and registers too finds the manifest already written.
    if let Some(binding) = &request.project {
        let registered = project::Store::open(Path::new(&binding.root)).and_then(|store| {
            let kind = super::project_cli::jobs_root_kind(&store, dir);
            project::record_attempt_from_job(&store, dir, kind, ctx.frontend.environment())
        });
        if let Err(error) = registered {
            eprintln!(
                "registrar: job {} ended but its attempt was not recorded in {}: {error}",
                request.job_id, binding.root
            );
        }
    }
    Ok(exit_of(job_state(&JobFiles::read(dir))))
}

#[derive(Clone, Copy)]
enum Signal {
    Term,
    Kill,
}

#[cfg(unix)]
fn signal_group(pid: u32, signal: Signal) {
    let number = match signal {
        Signal::Term => libc::SIGTERM,
        Signal::Kill => libc::SIGKILL,
    };
    // SAFETY: a plain kill(2) of the command's own process group, which this process created.
    unsafe {
        libc::kill(-(pid as libc::pid_t), number);
    }
}

#[cfg(not(unix))]
fn signal_group(_pid: u32, _signal: Signal) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_one_off_submission_is_checked_and_its_paths_made_absolute() {
        let cwd = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let prepared = prepare_one_off(
            &strings(&[
                "simulate",
                "fixtures/one_compartment_oral.model.json",
                "fixtures/one_compartment_oral.events.json",
                "--output",
                "out/sim.json",
                "--seed=7",
            ]),
            &cwd,
        )
        .unwrap();
        assert_eq!(prepared.subcommand, "simulate");
        assert_eq!(
            prepared.result,
            JobResult::Output {
                path: cwd.join("out/sim.json").display().to_string()
            }
        );
        assert_eq!(prepared.argv[0], "mantra");
        assert_eq!(
            prepared.argv[2],
            cwd.join("fixtures/one_compartment_oral.model.json")
                .display()
                .to_string()
        );
        assert_eq!(
            prepared.argv[5],
            cwd.join("out/sim.json").display().to_string()
        );
        assert_eq!(prepared.argv[6], "--seed=7");
        let bundle = prepare_one_off(
            &strings(&["fit", "m.json", "e.json", "--bundle=runs/a"]),
            &cwd,
        )
        .unwrap();
        assert_eq!(
            bundle.result,
            JobResult::Bundle {
                path: cwd.join("runs/a").display().to_string()
            }
        );
        assert_eq!(
            bundle.argv[4],
            format!("--bundle={}", cwd.join("runs/a").display())
        );
    }

    #[test]
    fn a_submission_without_a_result_with_a_status_flag_or_of_the_binarys_own_arm_is_refused() {
        let cwd = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let on_stdout = prepare_one_off(&strings(&["simulate", "m.json", "e.json"]), &cwd)
            .unwrap_err()
            .to_string();
        assert!(on_stdout.contains("never on stdout"), "{on_stdout}");
        let status = prepare_one_off(
            &strings(&["simulate", "m.json", "e.json", "--output", "o", "-v"]),
            &cwd,
        )
        .unwrap_err()
        .to_string();
        assert!(status.contains("`-v`"), "{status}");
        let own = prepare_one_off(&strings(&["project", "ls", "--project", "p"]), &cwd)
            .unwrap_err()
            .to_string();
        assert!(own.contains("not an analysis"), "{own}");
        let unknown = prepare_one_off(&strings(&["no-such-command"]), &cwd)
            .unwrap_err()
            .to_string();
        assert!(unknown.contains("no-such-command"), "{unknown}");
        let no_output = prepare_one_off(&strings(&["optimizers"]), &cwd)
            .unwrap_err()
            .to_string();
        assert!(no_output.contains("not an analysis"), "{no_output}");
    }

    #[test]
    fn a_flag_with_an_equals_value_that_names_an_existing_path_is_made_absolute() {
        let cwd = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let prepared = prepare_one_off(
            &strings(&[
                "fit",
                "m.json",
                "e.json",
                "--held-request=fixtures/one_compartment_oral.model.json",
                "--optimizer=rtr",
                "--bundle",
                "out",
            ]),
            &cwd,
        )
        .unwrap();
        assert_eq!(
            prepared.argv[4],
            format!(
                "--held-request={}",
                cwd.join("fixtures/one_compartment_oral.model.json")
                    .display()
            )
        );
        assert_eq!(prepared.argv[5], "--optimizer=rtr");
    }

    #[test]
    fn the_feed_echo_joins_split_lines_and_starts_over_on_a_truncated_file() {
        let dir = std::env::temp_dir().join(format!("mantra-jobs-echo-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let feed = dir.join("progress.jsonl");
        let seen = std::cell::RefCell::new(Vec::new());
        let echo = |line: &str| seen.borrow_mut().push(line.to_string());
        let mut offset = 0;
        let mut pending = Vec::new();
        echo_new_lines(&feed, &mut offset, &mut pending, &echo);
        assert!(seen.borrow().is_empty(), "an absent file echoes nothing");
        fs::write(&feed, b"one\ntw").unwrap();
        echo_new_lines(&feed, &mut offset, &mut pending, &echo);
        assert_eq!(*seen.borrow(), ["one"]);
        fs::write(&feed, b"one\ntwo\n\n").unwrap();
        echo_new_lines(&feed, &mut offset, &mut pending, &echo);
        assert_eq!(*seen.borrow(), ["one", "two"]);
        fs::write(&feed, b"x\n").unwrap();
        echo_new_lines(&feed, &mut offset, &mut pending, &echo);
        assert_eq!(
            *seen.borrow(),
            ["one", "two", "x"],
            "a shorter file is read from its start"
        );
        // A directory with only a request is `submitted`: waiting with a timeout returns it.
        fs::write(
            dir.join(jobs::record::REQUEST_FILE),
            serde_json::to_vec(&JobRequest {
                schema_version: JOB_REQUEST_SCHEMA.into(),
                job_id: JobId::parse("fit-20261018-120000-0001").unwrap(),
                created_at: now(),
                argv: strings(&["mantra", "fit"]),
                cwd: "/".into(),
                result: JobResult::Output {
                    path: dir.join("o.json").display().to_string(),
                },
                submitted_by: Submitter {
                    frontend: "test".into(),
                    pid: 1,
                    hostname: "h".into(),
                },
                project: None,
                external: None,
            })
            .unwrap(),
        )
        .unwrap();
        let state = wait_for_end(&dir, Some(Duration::from_millis(300)), &echo);
        assert_eq!(state, JobState::Submitted);
        assert_eq!(exit_of(state), Exit::Success);
        assert_eq!(exit_of(JobState::Unknown), Exit::Failure);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn durations_parse_in_the_four_units() {
        assert_eq!(parse_duration("250ms").unwrap(), Duration::from_millis(250));
        assert_eq!(parse_duration("30s").unwrap(), Duration::from_secs(30));
        assert_eq!(parse_duration("5m").unwrap(), Duration::from_secs(300));
        assert_eq!(parse_duration("2h").unwrap(), Duration::from_secs(7200));
        assert!(parse_duration("soon").is_err());
        assert!(parse_duration("3d").is_err());
    }
}
