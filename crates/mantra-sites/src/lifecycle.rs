//! The life of a job at a site: check the site, stage and submit, sync its records back, cancel,
//! retrieve and verify its result, and resolve a submission whose acknowledgement was lost.
//!
//! Retries are of observation and transfer only. A submission is never repeated on its own: an
//! uncertain one is resolved by asking the manager for the job by its name.

use crate::hooks::JobFacts;
use crate::profile::{BatchManager, Manager};
use crate::template::{fill, quote};
use crate::transport::{one_line, Site, SiteError};
use mantra_jobs::record::{
    JobRequest, JobResult, CANCEL_FILE, EXIT_FILE, PROGRESS_FILE, REQUEST_FILE, STDERR_FILE,
    STDOUT_FILE, SUPERVISOR_FILE,
};
use mantra_jobs::{
    job_state, record_observation, write_file_atomically, write_json_atomically, JobFiles,
    JobResources, JobState, RemoteObservation, RemoteRecord, RemoteState, SubmissionOutcome,
    SubmitAttempt, JOB_REMOTE_SCHEMA, REMOTE_FILE, REMOTE_SCRIPT_FILE, RESOLVED_PROFILE_FILE,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const SITE_CHECK_SCHEMA: &str = "mantra.site-check/v1alpha1";

fn now() -> String {
    mantra_interop::bundle::format_utc_rfc3339(std::time::SystemTime::now())
}

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CheckOutcome {
    Passed,
    Failed,
    /// Not checked, because an earlier check failed or the profile declares nothing to check.
    Skipped,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Check {
    pub name: String,
    pub outcome: CheckOutcome,
    pub detail: String,
}

/// `mantra site check`: whether a profile's site can run a job, check by check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra site check")]
pub struct SiteCheck {
    /// Always `mantra.site-check/v1alpha1`.
    pub schema_version: String,
    pub profile: String,
    pub profile_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hooks_sha256: Option<String>,
    /// For a profile written in Lua: the settings it resolves to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_profile: Option<crate::ExecutionProfile>,
    pub adapter: String,
    pub site: String,
    pub manager: String,
    /// What the profile lets a job do at the site; an operation not here is refused by name.
    pub capabilities: Vec<String>,
    pub checks: Vec<Check>,
    pub local_mantra_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_mantra_version: Option<String>,
    /// Every check passed.
    pub usable: bool,
}

/// What the profile lets a job do.
pub fn capabilities(site: &Site) -> Vec<String> {
    let mut out = vec!["submit", "status", "cancel_running", "logs", "retrieve"];
    match &site.profile.manager {
        Manager::Direct => out.push("find"),
        Manager::Batch(batch) => {
            if batch.cancel.is_some() {
                out.push("cancel_queued");
            }
            if batch.find.is_some() {
                out.push("find");
            }
        }
    }
    out.into_iter().map(str::to_string).collect()
}

/// Checks the transport, the staging root, the site's `mantra` and its version against this
/// one, the manager's commands and the hooks.
pub fn check(site: &Site, local_version: &str) -> SiteCheck {
    let mut checks = Vec::new();
    let mut push = |name: &str, result: Result<String, String>| {
        let passed = result.is_ok();
        checks.push(Check {
            name: name.to_string(),
            outcome: if passed {
                CheckOutcome::Passed
            } else {
                CheckOutcome::Failed
            },
            detail: result.unwrap_or_else(|e| e),
        });
        passed
    };
    let mut remote_version = None;
    let reached = push(
        "transport",
        site.run_ok("echo mantra-site-ok", None)
            .map_err(|e| e.to_string())
            .and_then(|o| {
                if o.text().trim() == "mantra-site-ok" {
                    Ok(format!("reached {}", site.profile.site_description()))
                } else {
                    Err(format!("the site answered `{}`", one_line(&o.text())))
                }
            }),
    );
    if reached {
        let root = &site.profile.site.staging_root;
        push(
            "staging root",
            site.run_ok(
                &format!(
                    "mkdir -p {q} && test -w {q} && echo writable",
                    q = quote(root)
                ),
                None,
            )
            .map(|_| format!("{root} is writable"))
            .map_err(|e| e.to_string()),
        );
        let mantra = quote(&site.profile.site.mantra);
        let version = site
            .run_ok(&format!("{mantra} --version"), None)
            .map(|o| {
                o.text()
                    .split_whitespace()
                    .last()
                    .unwrap_or_default()
                    .to_string()
            })
            .map_err(|e| e.to_string());
        if let Ok(v) = &version {
            remote_version = Some(v.clone());
        }
        push(
            "mantra",
            version.and_then(|v| {
                if v == local_version {
                    Ok(format!("{} is version {v}, this one's", site.profile.site.mantra))
                } else {
                    Err(format!(
                        "{} is version {v}; this is {local_version}: the job contract and the bundles are checked between the same versions",
                        site.profile.site.mantra
                    ))
                }
            }),
        );
        push(
            "supervisor",
            site.run_ok(&format!("{mantra} supervise-job --help > /dev/null"), None)
                .map(|_| "the site's mantra runs `supervise-job`".to_string())
                .map_err(|e| e.to_string()),
        );
        if let Manager::Batch(batch) = &site.profile.manager {
            let mut programs: Vec<&str> = Vec::new();
            for template in [
                Some(&batch.submit),
                Some(&batch.status),
                batch.cancel.as_ref(),
                batch.find.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                if let Some(first) = template.split_whitespace().next() {
                    if !programs.contains(&first) {
                        programs.push(first);
                    }
                }
            }
            for program in programs {
                push(
                    &format!("manager: {program}"),
                    site.run_ok(&format!("command -v {}", quote(program)), None)
                        .map(|o| format!("{program} is {}", one_line(&o.text())))
                        .map_err(|_| format!("`{program}` is not on the site's PATH")),
                );
            }
        }
    } else {
        for name in ["staging root", "mantra", "supervisor", "manager"] {
            checks.push(Check {
                name: name.into(),
                outcome: CheckOutcome::Skipped,
                detail: "the site was not reached".into(),
            });
        }
    }
    if let Some(hooks) = &site.hooks {
        checks.push(Check {
            name: "hooks".into(),
            outcome: CheckOutcome::Passed,
            detail: format!(
                "loaded under API {}: {}",
                hooks.api_version,
                if hooks.functions.is_empty() {
                    "a profile with no function".into()
                } else {
                    hooks.functions.join(", ")
                }
            ),
        });
    }
    SiteCheck {
        schema_version: SITE_CHECK_SCHEMA.into(),
        profile: site.profile.name.clone(),
        profile_sha256: site.profile_sha256.clone(),
        hooks_sha256: site.hooks_sha256.clone(),
        resolved_profile: site.written_in_lua.then(|| site.profile.clone()),
        adapter: crate::adapter(),
        site: site.profile.site_description(),
        manager: site.profile.manager.name().to_string(),
        capabilities: capabilities(site),
        usable: checks.iter().all(|c| c.outcome == CheckOutcome::Passed),
        checks,
        local_mantra_version: local_version.to_string(),
        remote_mantra_version: remote_version,
    }
}

fn remote_dir(site: &Site, job_id: &str) -> String {
    format!(
        "{}/{job_id}",
        site.profile.site.staging_root.trim_end_matches('/')
    )
}

fn read_request(job_dir: &Path) -> Result<JobRequest, SiteError> {
    let path = job_dir.join(REQUEST_FILE);
    std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .ok_or_else(|| SiteError::Profile(format!("{} does not read", path.display())))
}

pub fn read_remote(job_dir: &Path) -> Result<RemoteRecord, SiteError> {
    let path = job_dir.join(REMOTE_FILE);
    std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .ok_or_else(|| {
            SiteError::Unsupported(format!(
                "{} is not a job at another site (no {REMOTE_FILE})",
                job_dir.display()
            ))
        })
}

fn write_remote(job_dir: &Path, record: &RemoteRecord) -> Result<(), SiteError> {
    write_json_atomically(&job_dir.join(REMOTE_FILE), record)
        .map_err(|e| SiteError::Transfer(format!("write {REMOTE_FILE}: {e}")))
}

fn observe(job_dir: &Path, state: RemoteState, raw: &str, source: &str) -> RemoteObservation {
    let observation = RemoteObservation {
        observed_at: now(),
        state,
        raw: raw.to_string(),
        source: source.to_string(),
    };
    let _ = record_observation(job_dir, &observation);
    observation
}

/// The job's result at the site, for its result locally.
fn remote_result(remote: &str, local: &JobResult) -> Result<JobResult, SiteError> {
    let name = |path: &str| {
        Path::new(path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "result".into())
    };
    match local {
        JobResult::Bundle { path } => Ok(JobResult::Bundle {
            path: format!("{remote}/result/{}", name(path)),
        }),
        JobResult::Output { path } => Ok(JobResult::Output {
            path: format!("{remote}/result/{}", name(path)),
        }),
        JobResult::RunRecord { .. } => Err(SiteError::Unsupported(
            "a project attempt is recorded by the project's own submission, on this machine; run it here, or run the analysis at the site as a one-off job and ingest its bundle (`mantra project ingest`)".into(),
        )),
    }
}

/// Stages the job directory's request at the site and submits it to the site's manager, then
/// writes `remote.json` with how the submission ended. A refusal before anything reached the
/// manager (the site unreachable while staging, the credentials refused) is `refused`; an
/// answer that was lost after the submission was sent is `uncertain`.
pub fn submit(site: &Site, job_dir: &Path) -> Result<RemoteRecord, SiteError> {
    let request = read_request(job_dir)?;
    let job_id = request.job_id.as_str().to_string();
    let remote = remote_dir(site, &job_id);
    let mut record = RemoteRecord {
        schema_version: JOB_REMOTE_SCHEMA.into(),
        profile: site.profile.name.clone(),
        profile_path: site.profile_path.display().to_string(),
        profile_sha256: site.profile_sha256.clone(),
        hooks_sha256: site.hooks_sha256.clone(),
        resolved_profile_sha256: None,
        resources: None,
        adapter: crate::adapter(),
        site: site.profile.site_description(),
        remote_dir: remote.clone(),
        manager: site.profile.manager.name().to_string(),
        manager_job_id: None,
        submission: SubmissionOutcome::Refused,
        submitted_at: now(),
        detail: None,
        reconciled: None,
        attempts: Vec::new(),
        next_attempt_unix: None,
        retry_until_unix: None,
    };
    if site.written_in_lua {
        let bytes = serde_json::to_vec_pretty(&site.profile)
            .map_err(|e| SiteError::Profile(e.to_string()))?;
        write_file_atomically(&job_dir.join(RESOLVED_PROFILE_FILE), &bytes)
            .map_err(|e| SiteError::Transfer(format!("write {RESOLVED_PROFILE_FILE}: {e}")))?;
        record.resolved_profile_sha256 = Some(mantra_interop::bundle::compute_sha256(&bytes));
    }
    let refused = |mut record: RemoteRecord, why: String| -> Result<RemoteRecord, SiteError> {
        record.submission = SubmissionOutcome::Refused;
        record.detail = Some(why);
        write_remote(job_dir, &record)?;
        Ok(record)
    };
    // Staging: nothing reaches the manager until every input is at the site, whole.
    let mut resources = None;
    let staged = (|| -> Result<(), SiteError> {
        let result = remote_result(&remote, &request.result)?;
        let local_result = request.result.path();
        let mut argv = request.argv.clone();
        // A model source names files beside it, which staging one argument would leave behind.
        if argv
            .iter()
            .any(|token| token == "--model-source" || token.starts_with("--model-source="))
        {
            return Err(SiteError::Unsupported(
                "--model-source names a document that reads files beside it, and a job's inputs are staged one file at a time; run the job without it".into(),
            ));
        }
        let mut staged_inputs: BTreeMap<PathBuf, String> = BTreeMap::new();
        for slot in argv.iter_mut().skip(2) {
            let token = slot.clone();
            let (prefix, value) = match token.split_once('=') {
                Some((flag, value)) if flag.starts_with("--") => {
                    (format!("{flag}="), value.to_string())
                }
                _ => (String::new(), token.clone()),
            };
            if value == local_result {
                *slot = format!("{prefix}{}", result.path());
                continue;
            }
            let path = Path::new(&value);
            if path.is_absolute() && path.is_dir() {
                return Err(SiteError::Unsupported(format!(
                    "{value} is a directory; a job's inputs are staged as files"
                )));
            }
            if path.is_absolute() && path.is_file() {
                let there = match staged_inputs.get(path) {
                    Some(there) => there.clone(),
                    None => {
                        let bytes = std::fs::read(path)
                            .map_err(|e| SiteError::Transfer(format!("read {value}: {e}")))?;
                        let there = format!(
                            "{remote}/inputs/{}-{}",
                            staged_inputs.len() + 1,
                            path.file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default()
                        );
                        site.put(&there, &bytes)?;
                        staged_inputs.insert(path.to_path_buf(), there.clone());
                        there
                    }
                };
                *slot = format!("{prefix}{there}");
            }
        }
        let staged_request = JobRequest {
            argv,
            cwd: remote.clone(),
            result,
            ..request.clone()
        };
        let bytes = serde_json::to_vec_pretty(&staged_request)
            .map_err(|e| SiteError::Transfer(e.to_string()))?;
        site.put(&format!("{remote}/{REQUEST_FILE}"), &bytes)?;
        let hook = |e: crate::HookError| SiteError::Hook(e.0);
        let hooks_with = |name: &str| site.hooks.as_ref().filter(|h| h.has(name));
        let mut facts = JobFacts {
            job_id: job_id.clone(),
            command: request.argv.get(1).cloned().unwrap_or_default(),
            remote_dir: remote.clone(),
            ..JobFacts::default()
        };
        if site.written_in_lua {
            describe_job(&mut facts, &request.argv, staged_inputs.keys())?;
        }
        if let Some(hooks) = hooks_with("resources") {
            facts.resources = Some(hooks.resources(&facts).map_err(hook)?);
            resources.clone_from(&facts.resources);
        }
        let mut script = vec!["#!/bin/sh".to_string()];
        if let Manager::Batch(batch) = &site.profile.manager {
            // A template that names a resource this job was not given is refused here, before
            // anything reaches the manager.
            fill(&batch.submit, &submit_values(&remote, &job_id, &resources))
                .map_err(|e| SiteError::Hook(format!("resources: {e}")))?;
            script.extend(batch.script_header.iter().cloned());
        }
        if let Some(hooks) = hooks_with("header") {
            script.extend(hooks.header(&facts).map_err(hook)?);
        }
        script.extend(site.profile.site.environment.iter().cloned());
        if let Some(hooks) = hooks_with("environment") {
            script.extend(hooks.environment(&facts).map_err(hook)?);
        }
        script.push(format!("cd {}", quote(&remote)));
        script.push(format!(
            "exec {} supervise-job --job-dir {}",
            quote(&site.profile.site.mantra),
            quote(&remote)
        ));
        let mut text = script.join("\n");
        text.push('\n');
        if site.written_in_lua {
            write_file_atomically(&job_dir.join(REMOTE_SCRIPT_FILE), text.as_bytes())
                .map_err(|e| SiteError::Transfer(format!("write {REMOTE_SCRIPT_FILE}: {e}")))?;
        }
        site.put(&format!("{remote}/run.sh"), text.as_bytes())?;
        site.run_ok(
            &format!("chmod +x {}", quote(&format!("{remote}/run.sh"))),
            None,
        )?;
        Ok(())
    })();
    record.resources = resources;
    if let Err(error) = staged {
        return match error {
            // Nothing was submitted: the manager was never asked.
            SiteError::Unreachable(_)
            | SiteError::Authentication(_)
            | SiteError::Transfer(_)
            | SiteError::Command { .. }
            | SiteError::Hook(_) => refused(record, format!("while staging: {error}")),
            other => Err(other),
        };
    }
    match &site.profile.manager {
        Manager::Direct => {
            match site.run(
                &format!(
                    "cd {} && nohup sh run.sh > supervisor.log 2>&1 < /dev/null & echo started",
                    quote(&remote)
                ),
                None,
            ) {
                Ok(output) if output.code == 0 => {
                    record.submission = SubmissionOutcome::Acknowledged;
                }
                Ok(output) => return refused(record, one_line(&output.stderr)),
                Err(SiteError::Authentication(why)) => return refused(record, why),
                Err(error) => {
                    record.submission = SubmissionOutcome::Uncertain;
                    record.detail = Some(error.to_string());
                }
            }
        }
        Manager::Batch(batch) => offer(site, batch, &mut record, &job_id)?,
    }
    write_remote(job_dir, &record)?;
    match record.submission {
        SubmissionOutcome::Acknowledged => {
            observe(job_dir, RemoteState::Queued, "submitted", "submit");
        }
        SubmissionOutcome::NotAccepted => {
            let answer = record
                .attempts
                .last()
                .map(|a| a.answer.clone())
                .unwrap_or_default();
            observe(
                job_dir,
                RemoteState::Queued,
                &format!("not accepted yet: {answer}"),
                "submit",
            );
        }
        _ => {}
    }
    Ok(record)
}

/// What a submission template may name for this job.
fn submit_values(
    remote: &str,
    job_id: &str,
    resources: &Option<JobResources>,
) -> BTreeMap<&'static str, String> {
    let mut values = BTreeMap::from([
        ("script", format!("{remote}/run.sh")),
        ("job_id", job_id.to_string()),
        ("remote_dir", remote.to_string()),
    ]);
    values.extend(resources.iter().flat_map(JobResources::values));
    values
}

/// The facts of a job its command and inputs state: the whole command, its `--threads`, the
/// inputs' number and size, and the subjects and records of the event documents among them.
fn describe_job<'a>(
    facts: &mut JobFacts,
    argv: &[String],
    inputs: impl Iterator<Item = &'a PathBuf>,
) -> Result<(), SiteError> {
    facts.argv = argv.to_vec();
    facts.threads = argv.iter().enumerate().find_map(|(i, token)| {
        let value = match token.strip_prefix("--threads") {
            Some("") => argv.get(i + 1)?.as_str(),
            Some(rest) => rest.strip_prefix('=')?,
            None => return None,
        };
        value.parse().ok()
    });
    #[derive(Deserialize)]
    struct Events {
        schema_version: String,
        records: Vec<EventSubject>,
    }
    #[derive(Deserialize)]
    struct EventSubject {
        subject: String,
    }
    for path in inputs {
        let bytes = std::fs::read(path)
            .map_err(|e| SiteError::Transfer(format!("read {}: {e}", path.display())))?;
        facts.inputs += 1;
        facts.input_bytes += bytes.len() as u64;
        if let Some(events) = serde_json::from_slice::<Events>(&bytes)
            .ok()
            .filter(|events| events.schema_version.starts_with("mantra.events/"))
        {
            let subjects: BTreeSet<&str> =
                events.records.iter().map(|r| r.subject.as_str()).collect();
            *facts.subjects.get_or_insert(0) += subjects.len() as u64;
            *facts.records.get_or_insert(0) += events.records.len() as u64;
        }
    }
    Ok(())
}

/// The jobs the manager holds by the job's name, where the profile can ask.
fn find_by_name(
    site: &Site,
    batch: &BatchManager,
    job_id: &str,
) -> Option<Result<Vec<String>, SiteError>> {
    let template = batch.find.as_ref()?;
    Some(
        fill(template, &BTreeMap::from([("job_id", job_id.to_string())]))
            .map_err(SiteError::Profile)
            .and_then(|command| site.run_ok(&command, None))
            .map(|output| {
                output
                    .text()
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(str::to_string)
                    .collect()
            }),
    )
}

/// Offers the staged job to the manager once and sets the record's outcome. Whether the job
/// exists at the manager is never read from the submit command's words: an answer that is not
/// an acknowledgement with an id (a non-zero exit, an id that does not read) is checked by
/// asking the manager for the job by its name, which is the job's unique id. Found, the job is
/// acknowledged; not found, it was not taken, and is offered again inside the profile's
/// `resubmit` window or refused; where the manager cannot be asked, the outcome is uncertain.
fn offer(
    site: &Site,
    batch: &BatchManager,
    record: &mut RemoteRecord,
    job_id: &str,
) -> Result<(), SiteError> {
    let values = submit_values(&record.remote_dir, job_id, &record.resources);
    let command = fill(&batch.submit, &values).map_err(SiteError::Profile)?;
    let mut attempt = SubmitAttempt {
        at: now(),
        exit: None,
        answer: String::new(),
        found_by_name: None,
        outcome: SubmissionOutcome::Uncertain,
    };
    let first = record.attempts.is_empty();
    let (outcome, detail) = match site.run(&command, None) {
        Err(SiteError::Authentication(why)) => {
            attempt.answer = why.clone();
            (SubmissionOutcome::Refused, why)
        }
        Err(error) => {
            attempt.answer = error.to_string();
            (SubmissionOutcome::Uncertain, error.to_string())
        }
        Ok(output) => {
            attempt.exit = Some(output.code);
            attempt.answer = one_line(&format!("{} {}", output.text(), output.stderr));
            let id = if output.code == 0 {
                manager_id(site, batch, &output.text(), &output.stderr)?
            } else {
                None
            };
            match id {
                Some(id) => {
                    record.manager_job_id = Some(id);
                    (SubmissionOutcome::Acknowledged, String::new())
                }
                None => {
                    let said = format!(
                        "{} answered exit {}: `{}`",
                        batch.name, output.code, attempt.answer
                    );
                    match find_by_name(site, batch, job_id) {
                        None => (
                            SubmissionOutcome::Uncertain,
                            format!("{said}; the profile declares no `find` to ask whether it holds the job"),
                        ),
                        Some(Err(error)) => (
                            SubmissionOutcome::Uncertain,
                            format!("{said}; asking it by name failed: {error}"),
                        ),
                        Some(Ok(found)) => match found.as_slice() {
                            [id] => {
                                attempt.found_by_name = Some(true);
                                record.manager_job_id = Some(id.clone());
                                (
                                    SubmissionOutcome::Acknowledged,
                                    format!("{said}, but it holds the job by its name"),
                                )
                            }
                            [] => {
                                attempt.found_by_name = Some(false);
                                let started = if first {
                                    now_unix()
                                } else {
                                    record.retry_until_unix.unwrap_or(0).saturating_sub(
                                        batch.resubmit.map_or(0, |p| p.give_up_after_seconds),
                                    )
                                };
                                match batch.resubmit {
                                    Some(policy)
                                        if now_unix() < started + policy.give_up_after_seconds =>
                                    {
                                        record.retry_until_unix =
                                            Some(started + policy.give_up_after_seconds);
                                        record.next_attempt_unix =
                                            Some(now_unix() + policy.every_seconds);
                                        (
                                            SubmissionOutcome::NotAccepted,
                                            format!("{said}, and holds no job by its name: offered again every {} s for {} s", policy.every_seconds, policy.give_up_after_seconds),
                                        )
                                    }
                                    _ => (
                                        SubmissionOutcome::Refused,
                                        format!("{said}, and holds no job by its name{}", if batch.resubmit.is_some() { "; the resubmission window has closed" } else { "" }),
                                    ),
                                }
                            }
                            several => {
                                attempt.found_by_name = Some(true);
                                (
                                    SubmissionOutcome::Uncertain,
                                    format!("{said}; {} jobs carry its name ({})", several.len(), several.join(", ")),
                                )
                            }
                        },
                    }
                }
            }
        }
    };
    attempt.outcome = outcome;
    record.attempts.push(attempt);
    record.submission = outcome;
    record.detail = (!detail.is_empty()).then_some(detail);
    if outcome != SubmissionOutcome::NotAccepted {
        record.next_attempt_unix = None;
    }
    Ok(())
}

fn manager_id(
    site: &Site,
    batch: &BatchManager,
    stdout: &str,
    stderr: &str,
) -> Result<Option<String>, SiteError> {
    if let Some(pattern) = &batch.submit_id_pattern {
        let regex = regex::Regex::new(pattern).map_err(|e| SiteError::Profile(e.to_string()))?;
        return Ok(regex
            .captures(stdout)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string()));
    }
    match &site.hooks {
        Some(hooks) if hooks.has("parse_submit") => hooks
            .parse_submit(stdout, stderr)
            .map_err(|e| SiteError::Hook(e.0)),
        _ => Err(SiteError::Profile(
            "neither submit_id_pattern nor the hooks' parse_submit reads the manager's id".into(),
        )),
    }
}

/// What a sync did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SyncReport {
    pub job_dir: String,
    /// The job's records copied from the site, each verified against its digest there.
    pub mirrored: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation: Option<RemoteObservation>,
    /// The cancellation request that was carried to the site.
    pub cancel_carried: bool,
    pub state: JobState,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// The records the supervisor writes at the site, the exit record last.
const MIRRORED: [&str; 6] = [
    SUPERVISOR_FILE,
    PROGRESS_FILE,
    STDOUT_FILE,
    STDERR_FILE,
    "supervisor.log",
    EXIT_FILE,
];

/// Copies the job's records back and asks the manager how the job stands. A failure to reach
/// the site is an observation (`unreachable`), never a state of its own.
pub fn sync(site: &Site, job_dir: &Path) -> Result<SyncReport, SiteError> {
    let record = read_remote(job_dir)?;
    let mut report = SyncReport {
        job_dir: job_dir.display().to_string(),
        mirrored: Vec::new(),
        observation: None,
        cancel_carried: false,
        state: JobState::Unknown,
        notes: Vec::new(),
    };
    if record.submission == SubmissionOutcome::NotAccepted {
        let Manager::Batch(batch) = &site.profile.manager else {
            return Err(SiteError::Profile(
                "a job not accepted belongs to a batch manager".into(),
            ));
        };
        let mut record = record;
        let job_id = job_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if job_dir.join(CANCEL_FILE).exists() {
            write_cancelled(job_dir, "cancelled before the manager accepted it")?;
            report
                .notes
                .push("cancelled before the manager accepted it; nothing runs".into());
        } else if now_unix() < record.next_attempt_unix.unwrap_or(0) {
            report.notes.push(format!(
                "not accepted yet; the next offer is in {} s",
                record
                    .next_attempt_unix
                    .unwrap_or(0)
                    .saturating_sub(now_unix())
            ));
        } else {
            // Asked by name first: a job the manager took late is never offered twice.
            match find_by_name(site, batch, &job_id) {
                Some(Ok(found)) if found.len() == 1 => {
                    record.submission = SubmissionOutcome::Acknowledged;
                    record.manager_job_id = Some(found[0].clone());
                    record.next_attempt_unix = None;
                    record.detail = Some("the manager took it late: found by its name".into());
                }
                Some(Ok(found)) if found.is_empty() => {
                    if now_unix() >= record.retry_until_unix.unwrap_or(0) {
                        record.submission = SubmissionOutcome::Refused;
                        record.next_attempt_unix = None;
                        record.detail = Some(format!(
                            "not accepted within the resubmission window: {}",
                            record
                                .attempts
                                .last()
                                .map(|a| a.answer.clone())
                                .unwrap_or_default()
                        ));
                    } else {
                        offer(site, batch, &mut record, &job_id)?;
                    }
                }
                Some(Ok(found)) => report.notes.push(format!(
                    "{} jobs carry the name {job_id}; nothing was offered",
                    found.len()
                )),
                Some(Err(error)) => {
                    observe(
                        job_dir,
                        RemoteState::Unreachable,
                        &error.to_string(),
                        "transport",
                    );
                }
                None => return Err(SiteError::Profile("resubmission needs `find`".into())),
            }
            write_remote(job_dir, &record)?;
            if record.submission == SubmissionOutcome::Acknowledged {
                report.observation =
                    Some(observe(job_dir, RemoteState::Queued, "accepted", "submit"));
            } else if record.submission == SubmissionOutcome::NotAccepted {
                let answer = record
                    .attempts
                    .last()
                    .map(|a| a.answer.clone())
                    .unwrap_or_default();
                report.observation = Some(observe(
                    job_dir,
                    RemoteState::Queued,
                    &format!("not accepted yet: {answer}"),
                    "submit",
                ));
            }
        }
        if record.submission != SubmissionOutcome::Acknowledged {
            report.state = job_state(&JobFiles::read(job_dir));
            return Ok(report);
        }
        return sync(site, job_dir);
    }
    if record.submission != SubmissionOutcome::Acknowledged {
        report.notes.push(match record.submission {
            SubmissionOutcome::Uncertain => "the submission is uncertain: `job reconcile` asks the manager for the job by its name before anything else".into(),
            _ => "the submission was refused: nothing runs at the site".into(),
        });
        report.state = job_state(&JobFiles::read(job_dir));
        return Ok(report);
    }
    let remote = &record.remote_dir;
    let unreachable = |error: &SiteError| {
        matches!(
            error,
            SiteError::Unreachable(_) | SiteError::Authentication(_)
        )
    };
    let exited_here = job_dir.join(EXIT_FILE).exists();
    let attempt = (|| -> Result<(), SiteError> {
        if job_dir.join(CANCEL_FILE).exists() && !exited_here {
            site.put(&format!("{remote}/{CANCEL_FILE}"), b"")?;
            report.cancel_carried = true;
        }
        let present = site
            .run_ok(
                &format!(
                    "cd {} && for f in {}; do [ -f \"$f\" ] && echo \"$f\"; done; true",
                    quote(remote),
                    MIRRORED.join(" ")
                ),
                None,
            )?
            .text();
        let present: Vec<&str> = present.lines().map(str::trim).collect();
        for name in MIRRORED {
            if !present.contains(&name) {
                continue;
            }
            let bytes = site.get(&format!("{remote}/{name}"))?;
            write_file_atomically(&job_dir.join(name), &bytes)
                .map_err(|e| SiteError::Transfer(format!("write {name}: {e}")))?;
            report.mirrored.push(name.to_string());
        }
        Ok(())
    })();
    let observation = match attempt {
        Err(error) if unreachable(&error) => observe(
            job_dir,
            RemoteState::Unreachable,
            &error.to_string(),
            "transport",
        ),
        Err(error) => return Err(error),
        Ok(()) if job_dir.join(EXIT_FILE).exists() => observe(
            job_dir,
            RemoteState::Ended,
            "the exit record was retrieved",
            "exit",
        ),
        Ok(()) => {
            let observation = status(site, &record, job_dir);
            // The supervisor writes its exit record and then ends, and the manager forgets the
            // job when it does: a sync that copied the records just before the record appeared
            // then finds the job ended or gone. Its record is looked for once more, so that race
            // costs nothing; where it is still not there the job stays unknown.
            if matches!(observation.state, RemoteState::Ended | RemoteState::Absent) {
                let exit = format!("{remote}/{EXIT_FILE}");
                if let Ok(bytes) = site.get(&exit) {
                    write_file_atomically(&job_dir.join(EXIT_FILE), &bytes)
                        .map_err(|e| SiteError::Transfer(format!("write {EXIT_FILE}: {e}")))?;
                    report.mirrored.push(EXIT_FILE.to_string());
                }
            }
            observation
        }
    };
    report.observation = Some(observation);
    report.state = job_state(&JobFiles::read(job_dir));
    if report.state == JobState::Unknown {
        if let Some(o) = &report.observation {
            report.notes.push(match o.state {
                RemoteState::Ended => "the manager says the job ended, but its exit record is not at the site: not read as a success or a failure".into(),
                RemoteState::Absent => "the manager no longer knows the job and no exit record is at the site".into(),
                RemoteState::Unreachable => "the site was not reached; the job's state is not known".into(),
                _ => format!("the manager's answer `{}` is not mapped", o.raw),
            });
        }
    }
    Ok(report)
}

fn status(site: &Site, record: &RemoteRecord, job_dir: &Path) -> RemoteObservation {
    match &site.profile.manager {
        Manager::Direct => {
            let supervisor = JobFiles::read(job_dir).supervisor;
            match supervisor {
                None => observe(
                    job_dir,
                    RemoteState::Queued,
                    "no supervisor record yet",
                    "status",
                ),
                Some(s) => match site.run(
                    &format!(
                        "kill -0 {} 2>/dev/null && echo alive || echo gone",
                        s.supervisor_pid
                    ),
                    None,
                ) {
                    Ok(o) if o.text().trim() == "alive" => observe(
                        job_dir,
                        RemoteState::Running,
                        "the supervisor is alive",
                        "status",
                    ),
                    Ok(o) if o.text().trim() == "gone" => observe(
                        job_dir,
                        RemoteState::Ended,
                        "the supervisor has ended",
                        "status",
                    ),
                    Ok(o) => observe(
                        job_dir,
                        RemoteState::Unknown,
                        &one_line(&o.text()),
                        "status",
                    ),
                    Err(e) => observe(
                        job_dir,
                        RemoteState::Unreachable,
                        &e.to_string(),
                        "transport",
                    ),
                },
            }
        }
        Manager::Batch(batch) => {
            let values = BTreeMap::from([
                (
                    "manager_id",
                    record.manager_job_id.clone().unwrap_or_default(),
                ),
                (
                    "job_id",
                    job_dir
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                ),
            ]);
            let command = match fill(&batch.status, &values) {
                Ok(command) => command,
                Err(why) => return observe(job_dir, RemoteState::Unknown, &why, "status"),
            };
            match site.run(&command, None) {
                Err(e) => observe(
                    job_dir,
                    RemoteState::Unreachable,
                    &e.to_string(),
                    "transport",
                ),
                Ok(o) if o.code != 0 => observe(
                    job_dir,
                    RemoteState::Unknown,
                    &format!("exit {}: {}", o.code, one_line(&o.stderr)),
                    "status",
                ),
                Ok(o) => {
                    let raw = one_line(&o.text());
                    let state = if raw.is_empty() && batch.empty_status_is_absent {
                        RemoteState::Absent
                    } else if let Some(hooks) = site.hooks.as_ref().filter(|h| h.has("map_status"))
                    {
                        match hooks.map_status(&raw) {
                            Ok(state) => state,
                            Err(e) => {
                                return observe(
                                    job_dir,
                                    RemoteState::Unknown,
                                    &format!("{raw} ({})", e.0),
                                    "status",
                                )
                            }
                        }
                    } else {
                        raw.split_whitespace()
                            .next()
                            .and_then(|word| batch.status_map.get(word).copied())
                            .unwrap_or(RemoteState::Unknown)
                    };
                    observe(job_dir, state, &raw, "status")
                }
            }
        }
    }
}

/// Requests the job's cancellation here and at the site; a queued job is withdrawn from the
/// manager where the profile can. Returns what was done.
pub fn cancel(site: &Site, job_dir: &Path) -> Result<Vec<String>, SiteError> {
    let record = read_remote(job_dir)?;
    let mut said = Vec::new();
    if job_dir.join(EXIT_FILE).exists() {
        return Ok(vec![
            "the job has already ended; nothing was cancelled".into()
        ]);
    }
    mantra_jobs::request_cancel(job_dir)
        .map_err(|e| SiteError::Transfer(format!("write the cancel request: {e}")))?;
    said.push("the cancellation is requested here".into());
    if record.submission == SubmissionOutcome::NotAccepted {
        write_cancelled(job_dir, "cancelled before the manager accepted it")?;
        said.push(
            "the manager had not accepted it: nothing runs, and it is not offered again".into(),
        );
        return Ok(said);
    }
    if record.submission != SubmissionOutcome::Acknowledged {
        said.push("the submission was not acknowledged; nothing is cancelled at the site".into());
        return Ok(said);
    }
    site.put(&format!("{}/{CANCEL_FILE}", record.remote_dir), b"")?;
    said.push("and at the site, where the supervisor ends the command".into());
    let queued = JobFiles::read(job_dir).supervisor.is_none();
    if let (Manager::Batch(batch), true) = (&site.profile.manager, queued) {
        match (&batch.cancel, &record.manager_job_id) {
            (Some(template), Some(id)) => {
                let command = fill(template, &BTreeMap::from([("manager_id", id.clone())]))
                    .map_err(SiteError::Profile)?;
                site.run_ok(&command, None)?;
                said.push(format!("withdrawn from {}'s queue", batch.name));
                // The manager confirmed it: the job never started, so no supervisor will write
                // its exit record. This one says so; a sync that finds the site's own (the job
                // started before the withdrawal reached it) replaces it.
                write_cancelled(
                    job_dir,
                    &format!("withdrawn from {}'s queue before it started", batch.name),
                )?;
            }
            _ => said.push(format!(
                "the profile declares no way to withdraw a queued job from {}: it ends when its supervisor starts and reads the request",
                batch.name
            )),
        }
    }
    Ok(said)
}

/// The exit record of a job that never started at the site and was cancelled.
fn write_cancelled(job_dir: &Path, reason: &str) -> Result<(), SiteError> {
    let exit = mantra_jobs::JobExit {
        schema_version: mantra_jobs::JOB_EXIT_SCHEMA.into(),
        ended_at: now(),
        outcome: mantra_jobs::ExitOutcome::Lost {
            reason: reason.to_string(),
        },
        cancelled: true,
        result_present: false,
        last_progress: None,
    };
    write_json_atomically(&job_dir.join(EXIT_FILE), &exit)
        .map_err(|e| SiteError::Transfer(format!("write {EXIT_FILE}: {e}")))
}

/// A result copied back from the site.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Retrieved {
    pub path: String,
    pub files: usize,
}

/// Copies the ended job's result to the result path the request names, every file checked
/// against its digest at the site, into place only when whole.
pub fn retrieve(site: &Site, job_dir: &Path) -> Result<Retrieved, SiteError> {
    let record = read_remote(job_dir)?;
    let request = read_request(job_dir)?;
    if !job_dir.join(EXIT_FILE).exists() {
        return Err(SiteError::Unsupported(
            "the job has not ended at the site, or its exit record is not synced: `job sync` first"
                .into(),
        ));
    }
    let remote = remote_result(&record.remote_dir, &request.result)?;
    let local = PathBuf::from(request.result.path());
    if local.exists() {
        return Err(SiteError::Unsupported(format!(
            "{} is there; a retrieval never writes over it",
            local.display()
        )));
    }
    let part = local.with_extension("part");
    let _ = std::fs::remove_dir_all(&part);
    let _ = std::fs::remove_file(&part);
    let files = match &remote {
        JobResult::Output { path } => {
            let bytes = site.get(path)?;
            if let Some(parent) = part.parent() {
                std::fs::create_dir_all(parent).map_err(|e| SiteError::Transfer(e.to_string()))?;
            }
            std::fs::write(&part, bytes).map_err(|e| SiteError::Transfer(e.to_string()))?;
            1
        }
        JobResult::Bundle { path } => {
            let listing = site
                .run_ok(&format!("cd {} && find . -type f", quote(path)), None)?
                .text();
            let names: Vec<String> = listing
                .lines()
                .map(|l| l.trim().trim_start_matches("./").to_string())
                .filter(|l| !l.is_empty())
                .collect();
            if names.is_empty() {
                return Err(SiteError::Transfer(format!("no result at {path}")));
            }
            for name in &names {
                let bytes = site.get(&format!("{path}/{name}"))?;
                let target = part.join(name);
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| SiteError::Transfer(e.to_string()))?;
                }
                std::fs::write(&target, bytes).map_err(|e| SiteError::Transfer(e.to_string()))?;
            }
            names.len()
        }
        JobResult::RunRecord { .. } => unreachable!("refused by remote_result"),
    };
    if let JobResult::Bundle { .. } = &remote {
        let verification = mantra_interop::bundle::verify_run_bundle(&part)
            .map_err(|e| SiteError::Transfer(e.to_string()))?;
        if !verification.valid {
            let corrupt = local.with_extension("corrupt");
            let _ = std::fs::remove_dir_all(&corrupt);
            let _ = std::fs::rename(&part, &corrupt);
            return Err(SiteError::Transfer(format!(
                "the retrieved bundle does not verify ({}); it is kept at {}, and nothing is at {}",
                verification.errors.join("; "),
                corrupt.display(),
                local.display()
            )));
        }
    }
    std::fs::rename(&part, &local).map_err(|e| SiteError::Transfer(e.to_string()))?;
    Ok(Retrieved {
        path: local.display().to_string(),
        files,
    })
}

/// Resolves an uncertain submission by asking the manager for the job by its name, never by
/// submitting it again: found, it is acknowledged with the manager's id; not found, the
/// submission is recorded as refused and nothing runs.
pub fn reconcile(site: &Site, job_dir: &Path) -> Result<RemoteRecord, SiteError> {
    let mut record = read_remote(job_dir)?;
    if record.submission != SubmissionOutcome::Uncertain {
        return Err(SiteError::Unsupported(format!(
            "the submission is {}: nothing to reconcile at the site",
            serde_json::to_value(record.submission)
                .ok()
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_default()
        )));
    }
    let job_id = job_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let found: Vec<String> = match &site.profile.manager {
        Manager::Direct => {
            let output = site.run_ok(
                &format!(
                    "[ -f {} ] && echo found; true",
                    quote(&format!("{}/{SUPERVISOR_FILE}", record.remote_dir))
                ),
                None,
            )?;
            if output.text().trim() == "found" {
                vec![String::new()]
            } else {
                Vec::new()
            }
        }
        Manager::Batch(batch) => {
            let template = batch.find.as_ref().ok_or_else(|| {
                SiteError::Unsupported(
                    "the profile declares no `find`: an uncertain submission cannot be resolved without asking the manager by name, and is never submitted again on a guess".into(),
                )
            })?;
            let command = fill(template, &BTreeMap::from([("job_id", job_id.clone())]))
                .map_err(SiteError::Profile)?;
            site.run_ok(&command, None)?
                .text()
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect()
        }
    };
    match found.as_slice() {
        [] => {
            record.submission = SubmissionOutcome::Refused;
            record.reconciled = Some(format!(
                "not found by its name at {}: the submission did not reach the manager, and nothing runs",
                now()
            ));
        }
        [id] => {
            record.submission = SubmissionOutcome::Acknowledged;
            if !id.is_empty() {
                record.manager_job_id = Some(id.clone());
            }
            record.reconciled = Some(format!("found by its name at {}", now()));
            write_remote(job_dir, &record)?;
            observe(job_dir, RemoteState::Queued, "found by name", "find");
            return Ok(record);
        }
        several => {
            return Err(SiteError::Unsupported(format!(
                "{} jobs carry the name {job_id} ({}); which one is this job is not decided here",
                several.len(),
                several.join(", ")
            )))
        }
    }
    write_remote(job_dir, &record)?;
    Ok(record)
}
