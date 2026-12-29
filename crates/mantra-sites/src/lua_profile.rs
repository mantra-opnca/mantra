//! An execution profile written in Lua (`--profile site.lua`): one file whose `profile` table is
//! the settings a JSON profile holds, under the same names, beside the functions of the hooks API
//! and the per-job ones. The table resolves to the same typed [`ExecutionProfile`] and passes the
//! same `validate`; there is no second reading of a profile.
//!
//! ```lua
//! api_version = 2
//! profile = {
//!   name = "cluster",
//!   transport = { kind = "command", argv = { "ssh", "-o", "BatchMode=yes", "me@cluster" } },
//!   site = { staging_root = "/scratch/me/mantra", mantra = "/opt/mantra/bin/mantra" },
//!   manager = {
//!     kind = "batch", name = "slurm",
//!     submit = "sbatch --parsable -J {job_id} -p {queue} -c {cpus} {script}",
//!     submit_id_pattern = "(\\d+)",
//!     status = "squeue -h -j {manager_id} -o %T",
//!     status_map = { PENDING = "queued", RUNNING = "running" },
//!   },
//! }
//! function resources(job)
//!   return { queue = (job.subjects or 0) > 200 and "long" or "short", cpus = job.threads or 1 }
//! end
//! ```

use crate::hooks::{Hooks, LUA_PROFILE_API_VERSION};
use crate::profile::{ExecutionProfile, HooksRef, EXECUTION_PROFILE_SCHEMA};
use mantra_lua::{Sandbox, Value};
use serde_json::Value as Json;

/// The profile a Lua file declares, with its functions. `file` is the file's name and `digest`
/// its SHA-256: the resolved profile names the file it came from.
pub fn load(source: &str, file: &str, digest: &str) -> Result<(ExecutionProfile, Hooks), String> {
    let hooks =
        Hooks::load_version(source, file, LUA_PROFILE_API_VERSION).map_err(|e| e.to_string())?;
    let table = match hooks.global("profile").map_err(|e| e.to_string())? {
        table @ Value::Table(_) => table,
        Value::Nil => {
            return Err(format!(
                "{file} declares no `profile` table (the settings a JSON profile holds)"
            ))
        }
        other => {
            return Err(format!(
                "{file}: `profile` is a {}, not a table",
                other.type_name()
            ))
        }
    };
    let mut document = Sandbox::json_of(&table, "profile")?;
    without_empty(&mut document);
    let Json::Object(fields) = &mut document else {
        return Err(format!(
            "{file}: `profile` holds named fields (name, transport, site, manager)"
        ));
    };
    if fields.contains_key("hooks") {
        return Err(format!(
            "{file}: a profile written in Lua holds its functions beside its table and names no `hooks`"
        ));
    }
    fields
        .entry("schema_version")
        .or_insert_with(|| EXECUTION_PROFILE_SCHEMA.into());
    let mut profile: ExecutionProfile =
        serde_json::from_value(document).map_err(|e| format!("{file}: profile: {e}"))?;
    if !hooks.functions.is_empty() {
        profile.hooks = Some(HooksRef {
            lua: file.to_string(),
            sha256: digest.to_string(),
        });
    }
    profile
        .validate_with(hooks.has("resources"))
        .and_then(|()| {
            if profile.submit_id_pattern_missing() && !hooks.has("parse_submit") {
                Err("manager.submit_id_pattern: the manager's id is read by a pattern or by `parse_submit`".into())
            } else {
                Ok(())
            }
        })
        .map_err(|e| format!("{file}: {e}"))?;
    Ok((profile, hooks))
}

/// Lua writes an empty list and an empty table alike, `{}`; in a profile both are what an absent
/// field is.
fn without_empty(value: &mut Json) {
    match value {
        Json::Object(fields) => {
            fields.retain(|_, item| !matches!(item, Json::Array(items) if items.is_empty()));
            fields.values_mut().for_each(without_empty);
        }
        Json::Array(items) => items.iter_mut().for_each(without_empty),
        _ => {}
    }
}
