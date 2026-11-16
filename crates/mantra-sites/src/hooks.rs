//! Lua hooks (`hooks` in a profile): a site's own reading of its manager where a pattern and a
//! table cannot say it. Version 1 of the host API is three optional functions:
//!
//! ```lua
//! api_version = 1
//! function parse_submit(stdout, stderr) return "123456" end      -- the manager's id, or nil
//! function map_status(raw) return "running" end                   -- queued, running, ended, absent, unknown
//! function environment(job) return { "module load mantra" } end  -- job.job_id, job.command, job.remote_dir
//! ```
//!
//! A hook is a function of its arguments. It runs with the `table`, `string`, `math` and `utf8`
//! libraries and nothing else: no `io`, `os`, `package`, `require`, `debug`, `load`, `dofile`
//! or `loadfile`, so it reads no file, starts no process and reaches no network; it has 8 MiB of
//! memory and a budget of instructions per call. What it answers is checked against the API, so
//! a hook can never become a likelihood, a derivative or an optimizer callback, nor skip a
//! check. Separate from issue #19's model macros, which expand a model before it is compiled.

use mantra_jobs::RemoteState;
use mlua::{HookTriggers, Lua, LuaOptions, StdLib, Value, VmState};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub const HOOKS_API_VERSION: i64 = 1;
const MEMORY_LIMIT: usize = 8 << 20;
/// Thousands of instructions a call may run.
const INSTRUCTION_BUDGET: u64 = 10_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookError(pub String);

impl std::fmt::Display for HookError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

pub struct Hooks {
    lua: Lua,
    spent: Arc<AtomicU64>,
    pub functions: Vec<&'static str>,
}

impl Hooks {
    pub fn load(source: &str) -> Result<Self, HookError> {
        let error = |e: mlua::Error| HookError(format!("hooks: {e}"));
        let lua = Lua::new_with(
            StdLib::TABLE | StdLib::STRING | StdLib::MATH | StdLib::UTF8,
            LuaOptions::default(),
        )
        .map_err(error)?;
        let globals = lua.globals();
        for name in [
            "dofile",
            "loadfile",
            "load",
            "require",
            "collectgarbage",
            "print",
        ] {
            globals.set(name, Value::Nil).map_err(error)?;
        }
        lua.set_memory_limit(MEMORY_LIMIT).map_err(error)?;
        let spent = Arc::new(AtomicU64::new(0));
        let counter = spent.clone();
        lua.set_hook(
            HookTriggers::new().every_nth_instruction(1000),
            move |_, _| {
                if counter.fetch_add(1, Ordering::Relaxed) + 1 > INSTRUCTION_BUDGET {
                    Err(mlua::Error::runtime(
                        "the hook ran past its instruction budget",
                    ))
                } else {
                    Ok(VmState::Continue)
                }
            },
        )
        .map_err(error)?;
        lua.load(source)
            .set_name("hooks")
            .exec()
            .map_err(|e| HookError(format!("hooks did not load: {e}")))?;
        spent.store(0, Ordering::Relaxed);
        let version: Option<i64> = globals.get("api_version").map_err(error)?;
        if version != Some(HOOKS_API_VERSION) {
            return Err(HookError(format!(
                "hooks declare `api_version = {HOOKS_API_VERSION}`; they declare {}",
                version.map_or("none".into(), |v| v.to_string())
            )));
        }
        let mut functions = Vec::new();
        for name in ["parse_submit", "map_status", "environment"] {
            match globals.get::<Value>(name).map_err(error)? {
                Value::Function(_) => functions.push(name),
                Value::Nil => {}
                other => {
                    return Err(HookError(format!(
                        "hooks: `{name}` is a {}, not a function",
                        other.type_name()
                    )))
                }
            }
        }
        drop(globals);
        Ok(Self {
            lua,
            spent,
            functions,
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.functions.contains(&name)
    }

    fn call<A: mlua::IntoLuaMulti>(&self, name: &str, args: A) -> Result<Value, HookError> {
        self.spent.store(0, Ordering::Relaxed);
        let function: mlua::Function = self
            .lua
            .globals()
            .get(name)
            .map_err(|e| HookError(format!("{name}: {e}")))?;
        function
            .call(args)
            .map_err(|e| HookError(format!("{name} failed: {e}")))
    }

    /// The manager's id in a submission's output, or none.
    pub fn parse_submit(&self, stdout: &str, stderr: &str) -> Result<Option<String>, HookError> {
        match self.call("parse_submit", (stdout, stderr))? {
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
        match self.call("map_status", raw)? {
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

    /// Shell lines to run before the job.
    pub fn environment(
        &self,
        job_id: &str,
        command: &str,
        remote_dir: &str,
    ) -> Result<Vec<String>, HookError> {
        let job = self
            .lua
            .create_table()
            .map_err(|e| HookError(e.to_string()))?;
        for (key, value) in [
            ("job_id", job_id),
            ("command", command),
            ("remote_dir", remote_dir),
        ] {
            job.set(key, value).map_err(|e| HookError(e.to_string()))?;
        }
        match self.call("environment", job)? {
            Value::Nil => Ok(Vec::new()),
            Value::Table(lines) => lines
                .sequence_values::<String>()
                .map(|line| {
                    line.map_err(|e| HookError(format!("environment: {e}")))
                        .and_then(|line| {
                            if line.contains('\n') {
                                Err(HookError("environment: one shell line per entry".into()))
                            } else {
                                Ok(line)
                            }
                        })
                })
                .collect(),
            other => Err(HookError(format!(
                "environment answered a {}, not a list of lines",
                other.type_name()
            ))),
        }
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
            hooks.environment("fit-1", "fit", "/stage/fit-1").unwrap(),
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
            .environment("j", "fit", "/d")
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
            .environment("j", "fit", "/d")
            .unwrap_err()
            .0
            .contains("one shell line"));
    }
}
