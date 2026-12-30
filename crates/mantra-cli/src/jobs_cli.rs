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
        /// Print the request as it would be submitted (`mantra.request-preview/v1alpha1`) and
        /// create nothing: every option with its value and whether it is the default, the
        /// inputs by digest, the runtime policy, the destination, and what the command would
        /// refuse. A `fit` is resolved as far as it resolves before its first evaluation.
        #[arg(long, conflicts_with = "wait")]
        dry_run: bool,
        /// Run the job at the site this execution profile describes
        /// (`mantra.execution-profile/v1alpha1`, or a `.lua` file that gives one and may choose
        /// the job's queue and resources; `docs/remote-execution.md`): its inputs are staged there and its site's manager runs it under the same supervisor. Returns when
        /// the manager has answered; `job sync` brings its records back and `job retrieve` its
        /// result.
        #[arg(long, conflicts_with = "wait")]
        profile: Option<PathBuf>,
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
    /// record that did not parse. Succeeds for every job that exists, whatever its state: the
    /// state is in the report. A job that does not exist is an error (issue #430).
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
    /// Refused for a running job or one that has an exit record. A job at another site whose
    /// submission is uncertain is reconciled by asking its manager for it by name instead
    /// (no `--reason`): found, it is acknowledged; not found, nothing runs. Never resubmitted.
    Reconcile {
        job: String,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        #[arg(long)]
        project: Option<PathBuf>,
        #[arg(long)]
        reason: Option<String>,
        /// The execution profile, where it is not the one the job was submitted with.
        #[arg(long)]
        profile: Option<PathBuf>,
    },
    /// Brings a job at another site up to date: its records copied back (each checked against
    /// its digest there), a cancellation request carried to the site, and the manager asked
    /// how the job stands, its raw answer kept beside the normalized one
    /// (`remote-status.jsonl`). A site that cannot be reached is an observation, never a state.
    Sync {
        job: String,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        #[arg(long)]
        project: Option<PathBuf>,
        /// The execution profile, where it is not the one the job was submitted with.
        #[arg(long)]
        profile: Option<PathBuf>,
    },
    /// Copies an ended job's result from its site to the result path its request names, every
    /// file checked against its digest there; a bundle must verify, or it is kept beside the
    /// path as `.corrupt` and nothing is at the path. Never writes over a path.
    Retrieve {
        job: String,
        #[arg(long)]
        jobs_root: Option<PathBuf>,
        #[arg(long)]
        project: Option<PathBuf>,
        #[arg(long)]
        profile: Option<PathBuf>,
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
            Self::Sync { .. } => "job-sync",
            Self::Retrieve { .. } => "job-retrieve",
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

/// The arms of `mantra site`.
#[derive(Debug, Subcommand)]
pub enum SiteCommand {
    /// Checks a site: the transport reaches it, the staging root is writable, its `mantra` is
    /// this version and runs the supervisor, the manager's commands are there, the hooks load.
    /// Prints `mantra.site-check/v1alpha1`; the exit status is a failure unless every check
    /// passed.
    Check {
        /// The execution profile: a `mantra.execution-profile/v1alpha1` document, or a `.lua`
        /// file that gives one, whose resolved settings the report then prints.
        profile: PathBuf,
    },
}

pub(crate) fn run_site(ctx: &Ctx<'_>, action: SiteCommand) -> Result<Exit> {
    match action {
        SiteCommand::Check { profile } => {
            let site = load_site(&profile)?;
            let report = mantra_sites::check(&site, env!("CARGO_PKG_VERSION"));
            print(ctx, &report)?;
            Ok(if report.usable {
                Exit::Success
            } else {
                Exit::Failure
            })
        }
    }
}

pub(crate) fn run(ctx: &Ctx<'_>, action: JobCommand) -> Result<Exit> {
    match action {
        JobCommand::Submit {
            jobs_root,
            project,
            wait,
            dry_run,
            profile,
            command,
        } => {
            let root = root_of(jobs_root.as_deref(), project.as_deref());
            let cwd = std::env::current_dir().context("the working directory")?;
            let prepared = prepare_one_off(&command, &cwd)?;
            if dry_run {
                let preview =
                    crate::preview::request_preview(&prepared, &root, &cwd, ctx.frontend)?;
                print(ctx, &preview)?;
                return Ok(Exit::Success);
            }
            let frontend = ctx
                .frontend
                .environment()
                .frontend
                .map(|f| f.name)
                .unwrap_or_else(|| "mantra".to_string());
            if let Some(profile) = profile {
                let site = load_site(&profile)?;
                let dir = write_request(&root, &prepared, &cwd, None, &frontend)?.1;
                let record =
                    mantra_sites::submit(&site, &dir).map_err(|e| anyhow::anyhow!("{e}"))?;
                let status = JobStatus::read(&dir);
                print(ctx, &status)?;
                return match record.submission {
                    jobs::SubmissionOutcome::Refused => Err(anyhow::anyhow!(
                        "the site refused the job: {}",
                        record.detail.unwrap_or_default()
                    )),
                    jobs::SubmissionOutcome::Uncertain => {
                        ctx.frontend.warning(&format!(
                            "the submission's answer was lost ({}): the job may or may not exist at the site; `mantra job reconcile {}` asks its manager by name, and nothing is submitted again",
                            record.detail.unwrap_or_default(),
                            dir.display()
                        ));
                        Ok(Exit::Success)
                    }
                    jobs::SubmissionOutcome::Acknowledged => Ok(Exit::Success),
                    jobs::SubmissionOutcome::NotAccepted => {
                        ctx.frontend.warning(&format!(
                            "the site's manager has not accepted the job yet ({}); `mantra job sync {}` offers it again inside the profile's window, after asking the manager for it by name",
                            record.detail.unwrap_or_default(),
                            dir.display()
                        ));
                        Ok(Exit::Success)
                    }
                };
            }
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
            if dir.join(jobs::REMOTE_FILE).exists() {
                let site = site_of(&dir, None)?;
                for said in mantra_sites::cancel(&site, &dir).map_err(|e| anyhow::anyhow!("{e}"))? {
                    ctx.frontend.warning(&said);
                }
                print(ctx, &JobStatus::read(&dir))?;
                return Ok(Exit::Success);
            }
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
            profile,
        } => {
            let dir = job_dir(&job, jobs_root.as_deref(), project.as_deref())?;
            let uncertain = mantra_sites::lifecycle::read_remote(&dir)
                .is_ok_and(|r| r.submission == jobs::SubmissionOutcome::Uncertain);
            if uncertain {
                anyhow::ensure!(
                    reason.is_none(),
                    "an uncertain submission is reconciled by asking the site's manager, not with a reason"
                );
                let site = site_of(&dir, profile.as_deref())?;
                mantra_sites::reconcile(&site, &dir).map_err(|e| anyhow::anyhow!("{e}"))?;
            } else {
                let reason = reason.ok_or_else(|| {
                    anyhow::anyhow!("--reason says why the job's supervisor is taken to be lost")
                })?;
                reconcile_lost(&dir, &reason, now()).map_err(anyhow::Error::msg)?;
            }
            print(ctx, &JobStatus::read(&dir))?;
            Ok(Exit::Success)
        }
        JobCommand::Sync {
            job,
            jobs_root,
            project,
            profile,
        } => {
            let dir = job_dir(&job, jobs_root.as_deref(), project.as_deref())?;
            let site = site_of(&dir, profile.as_deref())?;
            let report = mantra_sites::sync(&site, &dir).map_err(|e| anyhow::anyhow!("{e}"))?;
            for note in &report.notes {
                ctx.frontend.warning(note);
            }
            print(ctx, &report)?;
            Ok(Exit::Success)
        }
        JobCommand::Retrieve {
            job,
            jobs_root,
            project,
            profile,
        } => {
            let dir = job_dir(&job, jobs_root.as_deref(), project.as_deref())?;
            let site = site_of(&dir, profile.as_deref())?;
            let retrieved =
                mantra_sites::retrieve(&site, &dir).map_err(|e| anyhow::anyhow!("{e}"))?;
            print(ctx, &retrieved)?;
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
        "job" | "project" | "ui" | "schema" | "supervise-job" | "optimizers" | "commands" | "units"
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

/// An execution profile, read and checked.
pub fn load_site(profile: &Path) -> Result<mantra_sites::Site> {
    mantra_sites::Site::load(profile).map_err(|e| anyhow::anyhow!("{e}"))
}

/// The site a remote job was submitted to: its profile as recorded, refused where those are no
/// longer its bytes, or the one given.
fn site_of(dir: &Path, profile: Option<&Path>) -> Result<mantra_sites::Site> {
    let record = mantra_sites::lifecycle::read_remote(dir).map_err(|e| anyhow::anyhow!("{e}"))?;
    match profile {
        Some(profile) => load_site(profile),
        None => {
            let site = load_site(Path::new(&record.profile_path))?;
            anyhow::ensure!(
                site.profile_sha256 == record.profile_sha256,
                "the profile at {} is not the one the job was submitted with (sha256 {}, then {}); `--profile PATH` names the one to use",
                record.profile_path,
                site.profile_sha256,
                record.profile_sha256
            );
            Ok(site)
        }
    }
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
    let (job_id, dir) = write_request(root, prepared, cwd, binding, frontend)?;
    spawn_supervisor(&dir)?;
    Ok((job_id, dir))
}

/// Creates the job directory and writes its `request.json`; nothing is started.
fn write_request(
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
        // What a caller declared for its own invocation is not the job's (issues #463, #464); the
        // binary has taken both out already, a library caller may not have.
        .env_remove(super::outcome::FRONTEND_VARIABLE)
        .env_remove(super::outcome::OUTCOME_VARIABLE)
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

/// Starts `mantra supervise-job --job-dir DIR` detached from this process on Windows: no
/// console, its own process group, and out of the submitter's job object where that job allows
/// it, so closing the console or the terminal that submitted it does not end it. Stdin closed,
/// stdout and stderr appended to `supervisor.log`; this process never waits for it.
#[cfg(windows)]
pub(crate) fn spawn_supervisor(dir: &Path) -> Result<()> {
    use std::io::Write;
    use std::os::windows::process::CommandExt;
    use windows_sys::Win32::System::Threading::{
        CREATE_BREAKAWAY_FROM_JOB, CREATE_NEW_PROCESS_GROUP, DETACHED_PROCESS,
    };
    let executable = super::project_cli::locate_mantra()?;
    let log_path = dir.join(SUPERVISOR_LOG);
    let open_log = || {
        fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
    };
    let spawn = |flags: u32| -> std::io::Result<std::process::Child> {
        let log = open_log()?;
        std::process::Command::new(&executable)
            .arg("supervise-job")
            .arg("--job-dir")
            .arg(dir)
            // What a caller declared for its own invocation is not the job's (issues #463, #464); the
            // binary has taken both out already, a library caller may not have.
            .env_remove(super::outcome::FRONTEND_VARIABLE)
            .env_remove(super::outcome::OUTCOME_VARIABLE)
            .stdin(std::process::Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .creation_flags(flags)
            .spawn()
    };
    let detached = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP;
    // A child inherits every inheritable handle of its parent, and this process's own standard
    // handles are inheritable when they were inherited (a pipe a caller reads to its end): the
    // supervisor would hold that pipe open for its whole life, and the caller would wait on it.
    let _withheld = StandardHandlesWithheld::new();
    let child = match spawn(detached | CREATE_BREAKAWAY_FROM_JOB) {
        Ok(child) => child,
        // The submitter's job object forbids breakaway (ERROR_ACCESS_DENIED): the supervisor
        // stays in that job and ends with it if the job is closed with kill-on-close.
        Err(error) if error.raw_os_error() == Some(5) => {
            if let Ok(mut log) = open_log() {
                let _ = writeln!(
                    log,
                    "note: the submitter's job object does not allow breakaway; the supervisor shares its lifetime with that job"
                );
            }
            spawn(detached)
                .with_context(|| format!("start the supervisor {}", executable.display()))?
        }
        Err(error) => {
            return Err(anyhow::Error::new(error)
                .context(format!("start the supervisor {}", executable.display())))
        }
    };
    // The child's handle is closed here; nothing waits on it.
    drop(child);
    Ok(())
}

/// This process's standard handles made non-inheritable for as long as it lives, then restored.
/// A spawn on another thread meanwhile does not inherit them either; std gives every child it
/// starts explicit standard handles, so only a caller relying on inheritance would notice.
#[cfg(windows)]
struct StandardHandlesWithheld(Vec<(windows_sys::Win32::Foundation::HANDLE, u32)>);

#[cfg(windows)]
impl StandardHandlesWithheld {
    fn new() -> Self {
        use windows_sys::Win32::Foundation::{
            GetHandleInformation, SetHandleInformation, HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE,
        };
        use windows_sys::Win32::System::Console::{
            GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
        };
        let mut withheld = Vec::new();
        for which in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
            // SAFETY: GetStdHandle returns this process's handle or null/invalid; the flags of a
            // valid handle are read and written, never the handle closed.
            unsafe {
                let handle = GetStdHandle(which);
                if handle.is_null() || handle == INVALID_HANDLE_VALUE {
                    continue;
                }
                let mut flags = 0u32;
                if GetHandleInformation(handle, &mut flags) == 0 {
                    continue;
                }
                if flags & HANDLE_FLAG_INHERIT != 0
                    && SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) != 0
                {
                    withheld.push((handle, flags & HANDLE_FLAG_INHERIT));
                }
            }
        }
        Self(withheld)
    }
}

#[cfg(windows)]
impl Drop for StandardHandlesWithheld {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::{SetHandleInformation, HANDLE_FLAG_INHERIT};
        for (handle, flag) in &self.0 {
            // SAFETY: the handle is this process's standard handle, still open.
            unsafe {
                SetHandleInformation(*handle, HANDLE_FLAG_INHERIT, *flag);
            }
        }
    }
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn spawn_supervisor(_dir: &Path) -> Result<()> {
    anyhow::bail!("detached jobs are unsupported on this platform (docs/job-contract.md section 3)")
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

/// Requests the cancellation of every job directory a driver job listed in its `children` file;
/// one that has ended is left as it is (its record keeps the request, as `job cancel` does).
fn cancel_children(dir: &Path) {
    let Ok(listed) = fs::read_to_string(dir.join(jobs::record::CHILDREN_FILE)) else {
        return;
    };
    for child in listed.lines().filter(|l| !l.trim().is_empty()) {
        let child = Path::new(child.trim());
        if child.join(jobs::record::REQUEST_FILE).exists() {
            let _ = jobs::request_cancel(child);
        }
    }
}

/// Appends a child job directory to a driver's `children` file before the child is started.
pub(crate) fn list_child(ledger: &Path, child: &Path) -> Result<()> {
    use std::io::Write;
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(ledger)
        .with_context(|| format!("open {}", ledger.display()))?;
    writeln!(file, "{}", child.display())?;
    file.sync_all()?;
    Ok(())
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
        // A driver job lists the jobs it starts beside its own records (issue #176).
        .env(super::project_cli::DRIVER_JOB_DIR_VARIABLE, dir)
        .stdin(std::process::Stdio::null())
        .stdout(stdout)
        .stderr(stderr);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Its own process group, so a cancellation reaches whatever it spawned.
        command.process_group(0);
    }
    #[cfg(windows)]
    let tree = match process_tree::ProcessTree::new() {
        Ok(tree) => tree,
        Err(error) => return refuse(format!("no job object for the command: {error}")),
    };
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::System::Threading::{
            CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW, CREATE_SUSPENDED,
        };
        // No console window (the supervisor has none to share), and suspended until it is in
        // the job object, so a cancellation reaches whatever it spawns from its first instruction.
        command.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED);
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
    #[cfg(windows)]
    if let Err(error) = tree.adopt_and_resume(&child) {
        let _ = child.kill();
        let _ = child.wait();
        return refuse(format!(
            "the command could not be placed in its job object: {error}"
        ));
    }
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
                    // A driver's children run in sessions of their own: each is cancelled
                    // through its own job directory (issue #176).
                    cancel_children(dir);
                    #[cfg(not(windows))]
                    signal_group(child_pid, Signal::Term);
                    #[cfg(windows)]
                    tree.terminate();
                    terminated_at = Some(Instant::now());
                }
                Some(at) if !killed && at.elapsed() >= TERM_GRACE => {
                    #[cfg(not(windows))]
                    signal_group(child_pid, Signal::Kill);
                    #[cfg(windows)]
                    tree.terminate();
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
            let kind = project::jobs_root_kind(&store, dir);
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

#[cfg(not(windows))]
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

#[cfg(not(any(unix, windows)))]
fn signal_group(_pid: u32, _signal: Signal) {}

/// The command's process tree on Windows: a job object the command is placed in before its
/// first instruction, which everything it spawns inherits. Windows has no signal a console-less
/// process can catch, so both steps of a cancellation terminate the job: forced termination,
/// as `docs/job-contract.md` section 3 states for every platform. The job is not
/// kill-on-close: as on unix, a command outlives a supervisor that died, and the job reads as
/// `unknown` until reconciled.
#[cfg(windows)]
mod process_tree {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32,
    };
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, TerminateJobObject,
    };
    use windows_sys::Win32::System::Threading::{OpenThread, ResumeThread, THREAD_SUSPEND_RESUME};

    /// The exit code a cancelled command ends with: `STATUS_CONTROL_C_EXIT`, Windows' own code
    /// for a process ended at a user's request; `exit.json` also carries `cancelled: true`.
    pub(crate) const CANCELLED_EXIT_CODE: u32 = 0xC000_013A;

    pub(super) struct ProcessTree(HANDLE);

    impl ProcessTree {
        pub(super) fn new() -> std::io::Result<Self> {
            // SAFETY: an unnamed job object with default security; the handle is owned here.
            let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if job.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Self(job))
        }

        /// Places a child started with `CREATE_SUSPENDED` in the job, then resumes its threads.
        pub(super) fn adopt_and_resume(&self, child: &std::process::Child) -> std::io::Result<()> {
            // SAFETY: both handles are valid for the duration of the call.
            if unsafe { AssignProcessToJobObject(self.0, child.as_raw_handle() as HANDLE) } == 0 {
                return Err(std::io::Error::last_os_error());
            }
            resume_threads(child.id())
        }

        pub(super) fn terminate(&self) {
            // SAFETY: the job handle is owned by self; terminating an empty job is harmless.
            unsafe {
                TerminateJobObject(self.0, CANCELLED_EXIT_CODE);
            }
        }
    }

    impl Drop for ProcessTree {
        fn drop(&mut self) {
            // SAFETY: the handle is owned by self and closed once.
            unsafe {
                CloseHandle(self.0);
            }
        }
    }

    /// Resumes every thread of a suspended process (a freshly created one has one).
    fn resume_threads(pid: u32) -> std::io::Result<()> {
        // SAFETY: the snapshot handle is closed before return; THREADENTRY32 is plain data
        // whose size field is set as the API requires.
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snapshot == INVALID_HANDLE_VALUE {
                return Err(std::io::Error::last_os_error());
            }
            let mut entry: THREADENTRY32 = std::mem::zeroed();
            entry.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
            let mut resumed = 0;
            let mut more = Thread32First(snapshot, &mut entry) != 0;
            while more {
                if entry.th32OwnerProcessID == pid {
                    let thread = OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID);
                    if !thread.is_null() {
                        if ResumeThread(thread) != u32::MAX {
                            resumed += 1;
                        }
                        CloseHandle(thread);
                    }
                }
                more = Thread32Next(snapshot, &mut entry) != 0;
            }
            CloseHandle(snapshot);
            if resumed == 0 {
                return Err(std::io::Error::other(format!(
                    "no thread of process {pid} could be resumed"
                )));
            }
        }
        Ok(())
    }
}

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
