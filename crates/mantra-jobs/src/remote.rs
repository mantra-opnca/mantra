//! A job run at another site (issue #189, Stage 4; `docs/remote-execution.md`). It is the same
//! job directory, with two more records: `remote.json`, what the submission to the site's own
//! job manager was and what it acknowledged, and `remote-status.jsonl`, every observation of the
//! job at the site with the manager's raw words beside their normalized reading. The command
//! runs at the site under the same supervisor, in a staged copy of this directory; its
//! `supervisor.json`, `progress.jsonl`, logs and `exit.json` are mirrored here by a sync, so the
//! state is still read from the files present. What the site says is never coerced: a job the
//! manager reports ended without its exit record is `unknown` until the record is retrieved.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const REMOTE_FILE: &str = "remote.json";
pub const REMOTE_STATUS_FILE: &str = "remote-status.jsonl";
/// The settings a profile written in Lua resolved to, for this job.
pub const RESOLVED_PROFILE_FILE: &str = "execution-profile.json";
/// The script submitted to the site's manager, kept where a profile's Lua wrote part of it.
pub const REMOTE_SCRIPT_FILE: &str = "run.sh";
pub const JOB_REMOTE_SCHEMA: &str = "mantra.job-remote/v1alpha1";

/// How the submission to the site ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SubmissionOutcome {
    /// The manager acknowledged the job and gave its id.
    Acknowledged,
    /// The submission was sent and no acknowledgement came back (a lost connection, an output
    /// that did not read): the job may or may not exist at the site. Never resubmitted on its
    /// own; `job reconcile` asks the manager for the job by its name first.
    Uncertain,
    /// Nothing runs at the site: the credentials were refused, the site was unreachable while
    /// staging, or the manager did not take the job and, asked by the job's name, holds none
    /// (with no resubmission window left).
    Refused,
    /// The manager did not take the job and, asked by its name, holds none, inside the profile's
    /// resubmission window: an elastic site whose nodes are still being started refuses a job
    /// it will take later. The job is `submitted`; each sync asks by name again and resubmits
    /// under the same name only when the manager still holds none, until the window closes.
    NotAccepted,
}

/// One submission to the manager: what it answered, and what that was taken to mean.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubmitAttempt {
    /// RFC 3339 UTC.
    pub at: String,
    /// The submit command's exit status, where it ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit: Option<i32>,
    /// What the manager or the transport said, as it was.
    pub answer: String,
    /// Whether the manager, asked by the job's name afterwards, held it; absent where it was
    /// not asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub found_by_name: Option<bool>,
    pub outcome: SubmissionOutcome,
}

/// What a job asks its site's manager for, as a Lua profile's `resources(job)` answered for this
/// job. A resource that is absent was not asked for, and a submission template that names it is
/// refused.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JobResources {
    /// The queue or partition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpus: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_mb: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_limit_minutes: Option<u64>,
}

impl JobResources {
    /// The resources a submission template may name.
    pub const NAMES: [&'static str; 4] = ["queue", "cpus", "memory_mb", "time_limit_minutes"];

    /// Refuses a resource no manager could give.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(queue) = &self.queue {
            if queue.is_empty() || queue.contains(char::is_whitespace) {
                return Err(format!("queue `{queue}` is not one word"));
            }
        }
        for (name, value) in [
            ("cpus", self.cpus),
            ("memory_mb", self.memory_mb),
            ("time_limit_minutes", self.time_limit_minutes),
        ] {
            if value == Some(0) {
                return Err(format!("{name} is at least one where it is given"));
            }
        }
        Ok(())
    }

    /// Each resource asked for, by its name.
    pub fn values(&self) -> Vec<(&'static str, String)> {
        let number = |value: Option<u64>| value.map(|v| v.to_string());
        Self::NAMES
            .into_iter()
            .zip([
                self.queue.clone(),
                number(self.cpus),
                number(self.memory_mb),
                number(self.time_limit_minutes),
            ])
            .filter_map(|(name, value)| Some((name, value?)))
            .collect()
    }
}

/// `remote.json`: written when the submission ends, rewritten only by a reconciliation of an
/// uncertain one, which keeps what it was.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra remote job record")]
pub struct RemoteRecord {
    /// Always `mantra.job-remote/v1alpha1`.
    pub schema_version: String,
    /// The execution profile's name and the SHA-256 of its bytes.
    pub profile: String,
    /// Where the profile was read from here, so a later sync finds it; never a secret.
    pub profile_path: String,
    pub profile_sha256: String,
    /// The SHA-256 of the profile's Lua hooks, where it has any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hooks_sha256: Option<String>,
    /// For a profile written in Lua: the SHA-256 of the settings it resolved to, which are kept
    /// beside this record as `execution-profile.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_profile_sha256: Option<String>,
    /// What the job asked the manager for, where the profile's Lua gave it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resources: Option<JobResources>,
    /// `mantra-sites/<version>`: the adapter that submitted it.
    pub adapter: String,
    /// The site as the profile describes it (its transport and host), never a secret.
    pub site: String,
    /// The job's staged directory at the site.
    pub remote_dir: String,
    /// The profile's manager kind (`slurm`, `direct`, ...).
    pub manager: String,
    /// The manager's id for the job, where it gave one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manager_job_id: Option<String>,
    pub submission: SubmissionOutcome,
    /// RFC 3339 UTC.
    pub submitted_at: String,
    /// What the manager or the transport said, where the submission was not acknowledged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// How an uncertain submission was resolved (`found by name`, `not found: submitted none`),
    /// where it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconciled: Option<String>,
    /// Every submission to the manager, oldest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attempts: Vec<SubmitAttempt>,
    /// For a `not_accepted` submission: when the next attempt is due and when the window
    /// closes, in seconds since the Unix epoch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_attempt_unix: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_until_unix: Option<u64>,
}

/// The site's state of the job as one observation reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RemoteState {
    /// Waiting in the manager's queue.
    Queued,
    Running,
    /// The manager says the job is over; whether the command completed is the exit record's.
    Ended,
    /// The manager no longer knows the job (expired from its accounting, never existed).
    Absent,
    /// The site could not be reached or refused the credentials: nothing is known of the job.
    Unreachable,
    /// The manager answered with a word the profile does not map.
    Unknown,
}

impl RemoteState {
    pub fn word(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Ended => "ended",
            Self::Absent => "absent",
            Self::Unreachable => "unreachable",
            Self::Unknown => "unknown",
        }
    }
}

/// One line of `remote-status.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra remote job observation")]
pub struct RemoteObservation {
    /// RFC 3339 UTC.
    pub observed_at: String,
    pub state: RemoteState,
    /// The manager's or the transport's own words, as they were.
    pub raw: String,
    /// What was asked: `status`, `find` (by the job's name), `transport`.
    pub source: String,
}

/// The last observation of `remote-status.jsonl`; a line that does not read is skipped.
pub fn last_observation(dir: &Path) -> Option<RemoteObservation> {
    let text = std::fs::read_to_string(dir.join(REMOTE_STATUS_FILE)).ok()?;
    text.lines()
        .rev()
        .find_map(|line| serde_json::from_str(line).ok())
}

/// Every observation, oldest first.
pub fn observations(dir: &Path) -> Vec<RemoteObservation> {
    std::fs::read_to_string(dir.join(REMOTE_STATUS_FILE))
        .map(|text| {
            text.lines()
                .filter_map(|line| serde_json::from_str(line).ok())
                .collect()
        })
        .unwrap_or_default()
}

/// Appends one observation.
pub fn record_observation(dir: &Path, observation: &RemoteObservation) -> std::io::Result<()> {
    use std::io::Write;
    let mut line = serde_json::to_string(observation)?;
    line.push('\n');
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(REMOTE_STATUS_FILE))?;
    file.write_all(line.as_bytes())?;
    file.sync_all()
}

#[cfg(test)]
mod tests {
    use super::RemoteState;

    #[test]
    fn every_remote_state_has_its_own_word() {
        let all = [
            RemoteState::Queued,
            RemoteState::Running,
            RemoteState::Ended,
            RemoteState::Absent,
            RemoteState::Unreachable,
            RemoteState::Unknown,
        ];
        let words: Vec<&str> = all.iter().map(|s| s.word()).collect();
        assert_eq!(
            words,
            [
                "queued",
                "running",
                "ended",
                "absent",
                "unreachable",
                "unknown"
            ]
        );
    }
}
