//! Lua hooks: a site's own reading of its manager where a pattern and a table cannot say it, and
//! what a job is given that depends on the job.
//!
//! Version 1 of the host API is a file a JSON profile names (`hooks`), three optional functions:
//!
//! ```lua
//! api_version = 1
//! function parse_submit(stdout, stderr) return "123456" end      -- the manager's id, or nil
//! function map_status(raw) return "running" end                   -- queued, running, ended, absent, unknown
//! function environment(job) return { "module load mantra" } end  -- job.job_id, job.command, job.remote_dir
//! ```
//!
//! Version 2 is a whole profile written in Lua (`lua_profile`): the same three functions beside a
//! `profile` table, and two more that read the job (`JobFacts`):
//!
//! ```lua
//! function resources(job) return { queue = "long", cpus = job.threads } end
//! function header(job) return { "#SBATCH --mem=4G" } end          -- job.resources is what `resources` answered
//! ```
//!
//! A hook is a function of its arguments. It runs in `mantra-lua`'s sandbox: no `io`, `os`,
//! `package`, `require`, `debug`, `load`, `dofile` or `loadfile`, so it reads no file, starts no
//! process and reaches no network; it has 8 MiB of memory and a budget of instructions per call.
//! What it answers is checked against the API, so a hook can never become a likelihood, a
//! derivative or an optimizer callback, nor skip a check. Separate from issue #19's model macros,
//! which expand a model before it is compiled.

use mantra_jobs::{JobResources, RemoteState};
use mantra_lua::{Determinism, Limits, Sandbox, Value};
use serde::Serialize;

pub const HOOKS_API_VERSION: i64 = 1;
/// A profile written in Lua, with the per-job functions.
pub const LUA_PROFILE_API_VERSION: i64 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookError(pub String);

impl std::fmt::Display for HookError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// What a version 2 function is told of the job. A fact that is not known is absent (`nil`),
/// never a guess.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct JobFacts {
    pub job_id: String,
    /// The subcommand (`fit`, `simulate`).
    pub command: String,
    pub remote_dir: String,
    /// The whole command as submitted, `mantra` first.
    pub argv: Vec<String>,
    /// The command's `--threads`, where it has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<u64>,
    /// The subjects and records of the event documents among the inputs, where there is one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subjects: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub records: Option<u64>,
    /// The input files and their total size.
    pub inputs: u64,
    pub input_bytes: u64,
    /// What `resources` answered; the other functions read it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resources: Option<JobResources>,
}

pub struct Hooks {
    sandbox: Sandbox,
    pub api_version: i64,
    pub functions: Vec<&'static str>,
}

const VERSION_1: [&str; 3] = ["parse_submit", "map_status", "environment"];
const VERSION_2: [&str; 5] = [
    "parse_submit",
    "map_status",
    "environment",
    "resources",
    "header",
];

impl Hooks {
    /// A version 1 hooks file.
    pub fn load(source: &str) -> Result<Self, HookError> {
        Self::load_version(source, "hooks", HOOKS_API_VERSION)
    }

    /// The file under the API version its reader takes.
    pub(crate) fn load_version(source: &str, name: &str, expected: i64) -> Result<Self, HookError> {
        let (known, determinism): (&[&'static str], _) = if expected == HOOKS_API_VERSION {
            (&VERSION_1, Determinism::Unchecked)
        } else {
            (&VERSION_2, Determinism::Ordered)
        };
        let sandbox = Sandbox::load(source, name, Limits::HOOK, determinism).map_err(HookError)?;
        let version = match sandbox.global("api_version").map_err(HookError)? {
            Value::Integer(version) => Some(version),
            _ => None,
        };
        if version != Some(expected) {
            return Err(HookError(format!(
                "{name} declare `api_version = {expected}`; they declare {}",
                version.map_or("none".into(), |v| v.to_string())
            )));
        }
        let mut functions = Vec::new();
        for function in known {
            if sandbox
                .defines(function)
                .map_err(|e| HookError(format!("{name}: {e}")))?
            {
                functions.push(*function);
            }
        }
        Ok(Self {
            sandbox,
            api_version: expected,
            functions,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.functions.contains(&name)
    }

    pub(crate) fn global(&self, name: &str) -> Result<Value, HookError> {
        self.sandbox.global(name).map_err(HookError)
    }

    /// The manager's id in a submission's output, or none.
    pub fn parse_submit(&self, stdout: &str, stderr: &str) -> Result<Option<String>, HookError> {
        match self
            .sandbox
            .call("parse_submit", (stdout, stderr))
            .map_err(HookError)?
        {
            Value::Nil => Ok(None),
            Value::String(id) => {
                let id = id
                    .to_str()
                    .map_err(|e| HookError(e.to_string()))?
                    .trim()
                    .to_string();
                if id.is_empty() || id.contains(char::is_whitespace) {
                    return Err(HookError(format!(
                        "parse_submit answered `{id}`, not one word"
                    )));
                }
                Ok(Some(id))
            }
            Value::Integer(id) => Ok(Some(id.to_string())),
            other => Err(HookError(format!(
                "parse_submit answered a {}, not a string or nil",
                other.type_name()
            ))),
        }
    }

    /// The normalized state of a raw status answer.
    pub fn map_status(&self, raw: &str) -> Result<RemoteState, HookError> {
        match self.sandbox.call("map_status", raw).map_err(HookError)? {
            Value::String(word) => {
                let word = word
                    .to_str()
                    .map_err(|e| HookError(e.to_string()))?
                    .to_string();
                serde_json::from_value(serde_json::Value::String(word.clone())).map_err(|_| {
                    HookError(format!(
                        "map_status answered `{word}`; it is one of queued, running, ended, absent, unknown"
                    ))
                })
            }
            other => Err(HookError(format!(
                "map_status answered a {}, not a string",
                other.type_name()
            ))),
        }
    }

    /// Calls a function of the job with the facts its API version gives it.
    fn of_job(&self, name: &str, job: &JobFacts) -> Result<Value, HookError> {
        let facts = if self.api_version == HOOKS_API_VERSION {
            serde_json::json!({
                "job_id": job.job_id,
                "command": job.command,
                "remote_dir": job.remote_dir,
            })
        } else {
            serde_json::to_value(job).map_err(|e| HookError(e.to_string()))?
        };
        let facts = self.sandbox.lua_of(&facts).map_err(HookError)?;
        self.sandbox.call(name, facts).map_err(HookError)
    }

    fn lines(&self, name: &str, job: &JobFacts) -> Result<Vec<String>, HookError> {
        match self.of_job(name, job)? {
            Value::Nil => Ok(Vec::new()),
            Value::Table(lines) => lines
                .sequence_values::<String>()
                .map(|line| {
                    line.map_err(|e| HookError(format!("{name}: {e}")))
                        .and_then(|line| {
                            if line.contains('\n') {
                                Err(HookError(format!("{name}: one shell line per entry")))
                            } else {
                                Ok(line)
                            }
                        })
                })
                .collect(),
            other => Err(HookError(format!(
                "{name} answered a {}, not a list of lines",
                other.type_name()
            ))),
        }
    }

    /// Shell lines to run before the job.
    pub fn environment(&self, job: &JobFacts) -> Result<Vec<String>, HookError> {
        self.lines("environment", job)
    }

    /// Lines at the top of the job's script, after the profile's own `script_header`.
    pub fn header(&self, job: &JobFacts) -> Result<Vec<String>, HookError> {
        self.lines("header", job)
    }

    /// What the job asks the manager for.
    pub fn resources(&self, job: &JobFacts) -> Result<JobResources, HookError> {
        let value = self.of_job("resources", job)?;
        if matches!(value, Value::Nil) {
            return Ok(JobResources::default());
        }
        let json = match Sandbox::json_of(&value, "resources").map_err(HookError)? {
            serde_json::Value::Array(items) if items.is_empty() => serde_json::json!({}),
            other => other,
        };
        let resources: JobResources =
            serde_json::from_value(json).map_err(|e| HookError(format!("resources: {e}")))?;
        resources
            .validate()
            .map_err(|e| HookError(format!("resources: {e}")))?;
        Ok(resources)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOOKS: &str = r#"
api_version = 1
function parse_submit(stdout, stderr)
  return string.match(stdout, "Submitted batch job (%d+)")
end
function map_status(raw)
  local word = string.match(raw, "^%s*(%S+)") or ""
  if word == "PD" then return "queued" end
  if word == "R" or word == "CG" then return "running" end
  if word == "" then return "absent" end
  return "unknown"
end
function environment(job)
  return { "export MANTRA_JOB=" .. job.job_id, "module load mantra/0.1" }
end
"#;

    fn facts(id: &str) -> JobFacts {
        JobFacts {
            job_id: id.into(),
            command: "fit".into(),
            remote_dir: format!("/stage/{id}"),
            argv: vec!["mantra".into(), "fit".into()],
            threads: Some(8),
            subjects: Some(120),
            ..JobFacts::default()
        }
    }

    #[test]
    fn hooks_answer_through_the_api_and_are_checked() {
        let hooks = Hooks::load(HOOKS).unwrap();
        assert_eq!(
            hooks.functions,
            vec!["parse_submit", "map_status", "environment"]
        );
        assert_eq!(
            hooks
                .parse_submit("Submitted batch job 4242\n", "")
                .unwrap(),
            Some("4242".into())
        );
        assert_eq!(hooks.parse_submit("sbatch: error", "").unwrap(), None);
        assert_eq!(hooks.map_status(" PD\n").unwrap(), RemoteState::Queued);
        assert_eq!(hooks.map_status("R").unwrap(), RemoteState::Running);
        assert_eq!(hooks.map_status("").unwrap(), RemoteState::Absent);
        assert_eq!(hooks.map_status("ZZ").unwrap(), RemoteState::Unknown);
        assert_eq!(
            hooks.environment(&facts("fit-1")).unwrap(),
            vec!["export MANTRA_JOB=fit-1", "module load mantra/0.1"]
        );
    }

    #[test]
    fn a_hook_reaches_no_file_process_or_module_and_stops_at_its_budget() {
        for (source, said) in [
            ("api_version = 1\nlocal f = io.open('/etc/passwd')", "io"),
            ("api_version = 1\nos.execute('true')", "os"),
            ("api_version = 1\nrequire('socket')", "require"),
            ("api_version = 1\ndofile('/tmp/x.lua')", "dofile"),
            ("api_version = 1\nload('return 1')()", "load"),
            ("api_version = 1\ndebug.getinfo(1)", "debug"),
        ] {
            let error = Hooks::load(source).err().expect(said).0;
            assert!(error.contains("did not load"), "{said}: {error}");
        }
        let hooks =
            Hooks::load("api_version = 1\nfunction map_status(raw) while true do end end").unwrap();
        let error = hooks.map_status("R").unwrap_err().0;
        assert!(error.contains("instruction budget"), "{error}");
        // Each call has its own budget.
        let hooks = Hooks::load(HOOKS).unwrap();
        for _ in 0..50 {
            hooks.map_status("R").unwrap();
        }
        let hooks = Hooks::load(
            "api_version = 1\nfunction map_status(raw) local t = {} for i = 1, 1e8 do t[i] = string.rep('x', 1000) end end",
        )
        .unwrap();
        let error = hooks.map_status("R").unwrap_err().0;
        assert!(
            error.contains("memory") || error.contains("instruction budget"),
            "{error}"
        );
    }

    #[test]
    fn hooks_that_break_the_api_are_refused_by_name() {
        assert!(Hooks::load("function map_status(raw) return 'running' end")
            .err()
            .unwrap()
            .0
            .contains("api_version = 1"));
        assert!(Hooks::load("api_version = 1\nmap_status = 3")
            .err()
            .unwrap()
            .0
            .contains("not a function"));
        let hooks = Hooks::load(
            "api_version = 1\nfunction map_status(raw) return 'done' end\nfunction parse_submit(o, e) return 'a b' end\nfunction environment(job) return { 'a\\nb' } end",
        )
        .unwrap();
        assert!(hooks
            .map_status("x")
            .unwrap_err()
            .0
            .contains("one of queued"));
        let typed = Hooks::load(
            "api_version = 1\nfunction parse_submit(o, e) return 77 end\nfunction map_status(raw) return 3 end\nfunction environment(job) return 5 end",
        )
        .unwrap();
        assert_eq!(typed.parse_submit("", "").unwrap(), Some("77".into()));
        assert!(typed
            .map_status("x")
            .unwrap_err()
            .0
            .contains("not a string"));
        assert!(typed
            .environment(&facts("j"))
            .unwrap_err()
            .0
            .contains("not a list"));
        let table =
            Hooks::load("api_version = 1\nfunction parse_submit(o, e) return {} end").unwrap();
        assert!(table
            .parse_submit("", "")
            .unwrap_err()
            .0
            .contains("not a string or nil"));
        assert!(hooks
            .parse_submit("x", "")
            .unwrap_err()
            .0
            .contains("not one word"));
        assert!(hooks
            .environment(&facts("j"))
            .unwrap_err()
            .0
            .contains("one shell line"));
    }

    #[test]
    fn a_version_reads_only_its_own_functions_and_facts() {
        // Version 1 keeps the three facts it was given, and does not see the new functions.
        let source = "function environment(job) local n = 0 for _ in pairs(job) do n = n + 1 end return { tostring(n) } end\nfunction resources(job) return { cpus = job.threads, queue = job.subjects > 100 and 'long' or 'short' } end\nfunction header(job) return { '#Q ' .. job.resources.queue } end";
        let one = Hooks::load(&format!("api_version = 1\n{source}")).unwrap();
        assert_eq!(one.functions, vec!["environment"]);
        assert_eq!(one.environment(&facts("j")).unwrap(), vec!["3"]);
        let two = Hooks::load_version(
            &format!("api_version = 2\n{source}"),
            "site.lua",
            LUA_PROFILE_API_VERSION,
        )
        .unwrap();
        let mut job = facts("j");
        let resources = two.resources(&job).unwrap();
        assert_eq!(resources.cpus, Some(8));
        assert_eq!(resources.queue.as_deref(), Some("long"));
        job.resources = Some(resources);
        assert_eq!(two.header(&job).unwrap(), vec!["#Q long"]);
        for (answer, said) in [
            ("{ cpu = 4 }", "unknown field `cpu`"),
            ("{ cpus = 0 }", "at least one"),
            ("{ cpus = 1.5 }", "resources"),
            ("{ queue = 'a b' }", "one word"),
            ("7", "resources"),
        ] {
            let hooks = Hooks::load_version(
                &format!("api_version = 2\nfunction resources(job) return {answer} end"),
                "site.lua",
                LUA_PROFILE_API_VERSION,
            )
            .unwrap();
            let error = hooks.resources(&facts("j")).unwrap_err().0;
            assert!(error.contains(said), "{answer}: {error}");
        }
        for nothing in ["nil", "{}"] {
            let hooks = Hooks::load_version(
                &format!("api_version = 2\nfunction resources(job) return {nothing} end"),
                "site.lua",
                LUA_PROFILE_API_VERSION,
            )
            .unwrap();
            assert_eq!(
                hooks.resources(&facts("j")).unwrap(),
                JobResources::default()
            );
        }
    }
}
