//! The execution profile: a site and how to drive its job manager.

use mantra_jobs::RemoteState;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const EXECUTION_PROFILE_SCHEMA: &str = "mantra.execution-profile/v1alpha1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra execution profile")]
pub struct ExecutionProfile {
    /// Always `mantra.execution-profile/v1alpha1`.
    pub schema_version: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub transport: Transport,
    pub site: SiteSetup,
    pub manager: Manager,
    /// Lua hooks for what the declarative fields cannot say (`hooks` module).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hooks: Option<HooksRef>,
}

/// How a command reaches the site.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Transport {
    /// Commands run on this machine by `sh -c`: a site that is this machine (its own batch
    /// manager, a scheduler-less run in the background).
    Local,
    /// Commands run by `argv` with the shell command appended as one argument, as `ssh` takes
    /// it: `["ssh", "-o", "BatchMode=yes", "user@cluster"]`. Its authentication (keys, an
    /// agent, a configuration file, an institutional wrapper) is its own; a profile holds no
    /// secret. An exit status of `unreachable_exit` (255, `ssh`'s) is the transport's failure,
    /// not the command's.
    Command {
        argv: Vec<String>,
        #[serde(default = "default_unreachable_exit")]
        unreachable_exit: i32,
    },
}

fn default_unreachable_exit() -> i32 {
    255
}

/// The site's side.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SiteSetup {
    /// Where job directories are staged at the site, one per job id.
    pub staging_root: String,
    /// The `mantra` executable at the site.
    pub mantra: String,
    /// Shell lines run before the job at the site (`module load ...`, an environment variable).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub environment: Vec<String>,
    /// How long one call to the site may take before it counts as unreachable.
    #[serde(default = "default_timeout")]
    pub timeout_seconds: u64,
}

fn default_timeout() -> u64 {
    60
}

/// The site's job manager.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Manager {
    /// No manager: the supervisor is started in the background at the site, and the job's own
    /// records are its status.
    Direct,
    /// A batch manager driven by command templates (`{name}` placeholders, each value quoted
    /// for the shell).
    Batch(Box<BatchManager>),
}

impl Manager {
    pub fn name(&self) -> &str {
        match self {
            Self::Direct => "direct",
            Self::Batch(batch) => &batch.name,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchManager {
    /// The manager's name as reports give it (`slurm`, `pbs`, `lsf`, an institutional wrapper).
    pub name: String,
    /// Submits `{script}`; also `{job_id}` (the job's name at the manager) and `{remote_dir}`.
    pub submit: String,
    /// A regular expression whose first group is the manager's id in the submission's output;
    /// absent where the hooks' `parse_submit` reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submit_id_pattern: Option<String>,
    /// Prints the job's state; `{manager_id}`, `{job_id}`.
    pub status: String,
    /// The manager's words to the normalized state, matched on the output's first word; a word
    /// not here is `unknown`, unless the hooks' `map_status` reads it.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub status_map: BTreeMap<String, RemoteState>,
    /// An empty answer to `status` means the manager no longer knows the job.
    #[serde(default)]
    pub empty_status_is_absent: bool,
    /// Cancels the job at the manager; `{manager_id}`. Absent: the job is cancelled through
    /// its own `cancel` file only, and a queued job cannot be withdrawn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel: Option<String>,
    /// Prints the manager ids of the jobs named `{job_id}`, one per line: how an uncertain
    /// submission is resolved without submitting again. Absent: it cannot be.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub find: Option<String>,
    /// Lines put at the top of the job's script (`#SBATCH --time=01:00:00`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub script_header: Vec<String>,
    /// How long a job the manager did not take, and holds none of by its name, is offered
    /// again: an elastic site that starts its nodes as jobs arrive refuses a job it will take
    /// later. Needs `find`, which is asked before every resubmission. Absent: such a job is
    /// refused at once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resubmit: Option<ResubmitPolicy>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResubmitPolicy {
    /// Seconds between attempts (a sync before then does not resubmit).
    pub every_seconds: u64,
    /// Seconds after the first attempt past which the job is refused.
    pub give_up_after_seconds: u64,
}

/// A Lua hooks file, beside the profile, by its digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HooksRef {
    /// The file, relative to the profile.
    pub lua: String,
    /// Its SHA-256: a hooks file that is not these bytes is refused.
    pub sha256: String,
}

impl ExecutionProfile {
    /// Whether a batch manager's id is read by no pattern.
    pub(crate) fn submit_id_pattern_missing(&self) -> bool {
        matches!(&self.manager, Manager::Batch(batch) if batch.submit_id_pattern.is_none())
    }

    /// Refuses a profile that cannot work, by the field.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_with(false)
    }

    /// `validate`, where `resources` says the profile's Lua gives each job its resources, which
    /// the submission template may then name.
    pub(crate) fn validate_with(&self, resources: bool) -> Result<(), String> {
        if self.schema_version != EXECUTION_PROFILE_SCHEMA {
            return Err(format!(
                "schema_version `{}` is not {EXECUTION_PROFILE_SCHEMA}",
                self.schema_version
            ));
        }
        if self.name.trim().is_empty() {
            return Err("name: a profile is named".into());
        }
        if let Transport::Command { argv, .. } = &self.transport {
            if argv.is_empty() {
                return Err("transport.argv: a command transport names its program".into());
            }
            for word in argv {
                let lower = word.to_ascii_lowercase();
                if ["password", "passwd", "secret", "token"]
                    .iter()
                    .any(|w| lower.contains(w))
                {
                    return Err(format!(
                        "transport.argv: `{word}` looks like a credential; authentication is the transport's own (keys, an agent, its configuration), never a profile field"
                    ));
                }
            }
        }
        if !self.site.staging_root.starts_with('/') {
            return Err(format!(
                "site.staging_root `{}` is not absolute",
                self.site.staging_root
            ));
        }
        if self.site.timeout_seconds == 0 {
            return Err("site.timeout_seconds: at least one second".into());
        }
        if let Manager::Batch(batch) = &self.manager {
            let known = ["script", "job_id", "remote_dir", "manager_id"];
            for (field, text) in [
                ("manager.submit", Some(&batch.submit)),
                ("manager.status", Some(&batch.status)),
                ("manager.cancel", batch.cancel.as_ref()),
                ("manager.find", batch.find.as_ref()),
            ] {
                if let Some(text) = text {
                    for name in crate::template::placeholders(text)? {
                        if mantra_jobs::JobResources::NAMES.contains(&name.as_str()) {
                            if field != "manager.submit" {
                                return Err(format!(
                                    "{field}: `{{{name}}}` is a resource the job asks for, named in `submit` only"
                                ));
                            }
                            if !resources {
                                return Err(format!(
                                    "{field}: `{{{name}}}` is what a profile's `resources(job)` answers; this profile has no such function"
                                ));
                            }
                        } else if !known.contains(&name.as_str()) {
                            return Err(format!(
                                "{field}: `{{{name}}}` is not one of {{{}}}",
                                known.join("}, {")
                            ));
                        }
                    }
                }
            }
            if let Some(policy) = &batch.resubmit {
                if batch.find.is_none() {
                    return Err("manager.resubmit: a job is offered again only after the manager, asked by the job's name (`find`), holds none".into());
                }
                if policy.every_seconds == 0 || policy.give_up_after_seconds < policy.every_seconds
                {
                    return Err("manager.resubmit: every_seconds is at least one, and give_up_after_seconds at least every_seconds".into());
                }
            }
            if crate::template::placeholders(&batch.submit)?
                .iter()
                .all(|n| n != "script")
            {
                return Err("manager.submit: the template names the job's `{script}`".into());
            }
            if let Some(pattern) = &batch.submit_id_pattern {
                let regex = regex::Regex::new(pattern)
                    .map_err(|e| format!("manager.submit_id_pattern: {e}"))?;
                if regex.captures_len() < 2 {
                    return Err("manager.submit_id_pattern: the id is its first group".into());
                }
            } else if self.hooks.is_none() {
                return Err(
                    "manager.submit_id_pattern: the manager's id is read by a pattern or by the hooks' `parse_submit`"
                        .into(),
                );
            }
        }
        Ok(())
    }

    /// The site as a report names it: never a secret, since a profile holds none.
    pub fn site_description(&self) -> String {
        match &self.transport {
            Transport::Local => format!("this machine ({})", self.manager.name()),
            Transport::Command { argv, .. } => format!(
                "{} via `{}` ({})",
                argv.last().cloned().unwrap_or_default(),
                argv.first().cloned().unwrap_or_default(),
                self.manager.name()
            ),
        }
    }
}
