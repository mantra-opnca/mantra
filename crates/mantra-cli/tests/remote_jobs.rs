//! Running a job at another site (issue #189, Stage 4; `docs/remote-execution.md`), held to its
//! contract against a site that is this machine: a stand-in transport that fails the way `ssh`
//! fails (credentials refused, no route, a connection dropped after the command ran, a copy cut
//! short), and a small batch manager with a queue and its own ways of misleading (completion
//! reported before the exit record, a word nobody mapped). The site's `mantra` is this build's.
//! `validation/remote_execution/` runs the same lifecycle against Slurm over ssh in a container.
//!
//! Unix only (issue #369): the site is this machine, so its staging root must be a POSIX
//! absolute path, and the stand-in transport and manager are shell scripts, which Windows cannot
//! run as programs. A Windows client reaches a POSIX site over its transport; that site is not
//! this machine.

#![cfg(unix)]

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fake(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/remote")
        .join(name)
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn json_of(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// A site under `dir`: the fake transport over `dir/faults`, the fake manager over
/// `dir/manager`, jobs staged under `dir/site`, and a profile for it.
struct FakeSite {
    dir: PathBuf,
    profile: PathBuf,
    jobs: PathBuf,
}

impl FakeSite {
    fn new(label: &str, manager: Value, hooks: Option<&str>) -> Self {
        let dir =
            std::env::temp_dir().join(format!("mantra-remote-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        for sub in ["faults", "manager/faults", "site", "jobs", "results"] {
            fs::create_dir_all(dir.join(sub)).unwrap();
        }
        let mut profile = json!({
            "schema_version": "mantra.execution-profile/v1alpha1",
            "name": format!("fake-{label}"),
            "transport": {"kind": "command", "argv": [s(&fake("fake-transport")), s(&dir.join("faults"))]},
            "site": {
                "staging_root": s(&dir.join("site")),
                "mantra": env!("CARGO_BIN_EXE_mantra"),
                "environment": ["export MANTRA_SITE=fake"],
                "timeout_seconds": 30
            },
            "manager": manager,
        });
        if let Some(source) = hooks {
            fs::write(dir.join("hooks.lua"), source).unwrap();
            profile["hooks"] = json!({
                "lua": "hooks.lua",
                "sha256": mantra_api::bundle::compute_sha256(source.as_bytes()),
            });
        }
        let path = dir.join("profile.json");
        fs::write(&path, serde_json::to_vec_pretty(&profile).unwrap()).unwrap();
        Self {
            jobs: dir.join("jobs"),
            profile: path,
            dir,
        }
    }

    fn batch(label: &str) -> Self {
        let batch = s(&fake("fakebatch"));
        let manager_root = std::env::temp_dir()
            .join(format!("mantra-remote-{label}-{}", std::process::id()))
            .join("manager");
        let m = s(&manager_root);
        Self::new(
            label,
            json!({
                "kind": "batch",
                "name": "fakebatch",
                "submit": format!("{batch} {m} submit {{job_id}} {{script}}"),
                "submit_id_pattern": "Submitted batch job (\\d+)",
                "status": format!("{batch} {m} status {{manager_id}}"),
                "status_map": {"PENDING": "queued", "RUNNING": "running", "COMPLETED": "ended", "CANCELLED": "ended"},
                "empty_status_is_absent": true,
                "cancel": format!("{batch} {m} cancel {{manager_id}}"),
                "find": format!("{batch} {m} find {{job_id}}"),
                "script_header": ["# fakebatch --time=00:10:00"]
            }),
            None,
        )
    }

    fn fault(&self, name: &str, on: bool) {
        let path = if name.starts_with("manager/") {
            self.dir
                .join(name.replacen("manager/", "manager/faults/", 1))
        } else {
            self.dir.join("faults").join(name)
        };
        if on {
            fs::write(path, b"").unwrap();
        } else {
            let _ = fs::remove_file(path);
        }
    }

    fn submit(&self, result: &Path) -> Value {
        json_of(&[
            "job",
            "submit",
            "--jobs-root",
            &s(&self.jobs),
            "--profile",
            &s(&self.profile),
            "--",
            "fit",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "--max-iterations",
            "2",
            "--bundle",
            &s(result),
        ])
    }

    fn job(&self, args: &[&str]) -> Value {
        let mut all = vec!["job"];
        all.extend_from_slice(args);
        all.push("--jobs-root");
        let jobs = s(&self.jobs);
        all.push(&jobs);
        json_of(&all)
    }

    fn sync_until(&self, id: &str, wanted: &[&str]) -> Value {
        let start = Instant::now();
        loop {
            let report = self.job(&["sync", id]);
            if wanted.contains(&report["state"].as_str().unwrap()) {
                return report;
            }
            assert!(
                start.elapsed() < Duration::from_secs(120),
                "{id} did not reach {wanted:?}: {report:#}"
            );
            std::thread::sleep(Duration::from_millis(200));
        }
    }
}

fn job_id(status: &Value) -> String {
    status["request"]["job_id"].as_str().unwrap().to_string()
}

#[test]
fn a_site_is_checked_check_by_check_and_an_unreachable_one_says_why() {
    let site = FakeSite::batch("check");
    let report = json_of(&["site", "check", &s(&site.profile)]);
    assert_eq!(report["schema_version"], "mantra.site-check/v1alpha1");
    assert_eq!(report["usable"], true, "{report:#}");
    assert_eq!(
        report["remote_mantra_version"],
        report["local_mantra_version"]
    );
    let caps: Vec<&str> = report["capabilities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    assert!(
        caps.contains(&"cancel_queued") && caps.contains(&"find"),
        "{caps:?}"
    );
    site.fault("auth", true);
    let output = mantra(&["site", "check", &s(&site.profile)]);
    assert!(!output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["checks"][0]["outcome"], "failed");
    assert!(report["checks"][0]["detail"]
        .as_str()
        .unwrap()
        .contains("refused the credentials"));
    assert_eq!(report["checks"][1]["outcome"], "skipped");
    // A profile that holds a credential is refused before anything is reached.
    let mut profile: Value = serde_json::from_slice(&fs::read(&site.profile).unwrap()).unwrap();
    profile["transport"]["argv"] = json!(["sshpass", "-p", "password123", "ssh", "host"]);
    let bad = site.dir.join("bad.json");
    fs::write(&bad, serde_json::to_vec(&profile).unwrap()).unwrap();
    let output = mantra(&["site", "check", &s(&bad)]);
    assert!(String::from_utf8_lossy(&output.stderr).contains("looks like a credential"));
}

#[test]
fn a_job_runs_at_the_site_its_records_come_back_and_its_result_is_the_local_runs() {
    let site = FakeSite::batch("lifecycle");
    let result = site.dir.join("results/fit");
    let status = site.submit(&result);
    assert_eq!(status["remote"]["submission"], "acknowledged", "{status:#}");
    assert_eq!(status["remote"]["manager"], "fakebatch");
    assert_eq!(status["remote"]["manager_job_id"], "101");
    assert_eq!(status["state"], "submitted");
    let id = job_id(&status);
    // The inputs and the request are staged; the site runs the job under the supervisor.
    let staged = site.dir.join("site").join(&id);
    assert!(staged.join("inputs").read_dir().unwrap().count() == 2);
    let run = fs::read_to_string(staged.join("run.sh")).unwrap();
    assert!(run.contains("# fakebatch --time=00:10:00") && run.contains("export MANTRA_SITE=fake"));
    assert!(run.contains("supervise-job --job-dir"));
    let report = site.sync_until(&id, &["completed"]);
    for record in ["supervisor.json", "progress.jsonl", "exit.json"] {
        assert!(
            report["mirrored"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m == record),
            "{record}: {report:#}"
        );
    }
    let local = site.jobs.join(&id);
    let observations = fs::read_to_string(local.join("remote-status.jsonl")).unwrap();
    assert!(
        observations.contains("\"raw\":\"submitted\""),
        "{observations}"
    );
    // Retrieval: verified, in place, never over a path.
    let retrieved = site.job(&["retrieve", &id]);
    assert_eq!(retrieved["path"], s(&result));
    assert!(
        mantra_api::bundle::verify_run_bundle(&result)
            .unwrap()
            .valid
    );
    let again = mantra(&["job", "retrieve", &id, "--jobs-root", &s(&site.jobs)]);
    assert!(String::from_utf8_lossy(&again.stderr).contains("never writes over it"));
    // The same command run here gives the same science.
    let here = site.dir.join("results/here");
    let output = mantra(&[
        "fit",
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json",
        "--max-iterations",
        "2",
        "--bundle",
        &s(&here),
    ]);
    assert!(output.status.success());
    for file in [
        "estimates.json",
        "configuration.json",
        "runtime-policy.json",
    ] {
        assert_eq!(
            fs::read(result.join(file)).unwrap(),
            fs::read(here.join(file)).unwrap(),
            "{file}"
        );
    }
    // A cancellation after the end is said so, and changes nothing.
    let output = mantra(&["job", "cancel", &id, "--jobs-root", &s(&site.jobs)]);
    assert!(String::from_utf8_lossy(&output.stderr).contains("already ended"));
    assert_eq!(site.job(&["status", &id])["state"], "completed");
}

#[test]
fn a_queued_job_is_withdrawn_and_an_unreachable_site_is_never_read_as_an_outcome() {
    let site = FakeSite::batch("queue");
    site.fault("manager/queue", true);
    let status = site.submit(&site.dir.join("results/fit"));
    let id = job_id(&status);
    let report = site.job(&["sync", &id]);
    assert_eq!(report["observation"]["state"], "queued");
    assert_eq!(report["observation"]["raw"], "PENDING");
    assert_eq!(report["state"], "submitted");
    // The site goes away: an observation, not a state.
    site.fault("unreachable", true);
    let report = site.job(&["sync", &id]);
    assert_eq!(report["observation"]["state"], "unreachable");
    assert!(report["observation"]["raw"]
        .as_str()
        .unwrap()
        .contains("Connection refused"));
    assert_eq!(report["state"], "unknown");
    site.fault("unreachable", false);
    // Withdrawn from the queue: cancelled, with the reason, and it never runs.
    let output = mantra(&["job", "cancel", &id, "--jobs-root", &s(&site.jobs)]);
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("withdrawn from fakebatch's queue"), "{said}");
    let status = site.job(&["status", &id]);
    assert_eq!(status["state"], "cancelled");
    site.fault("manager/queue", false);
    std::thread::sleep(Duration::from_millis(500));
    assert!(!site
        .dir
        .join("site")
        .join(&id)
        .join("supervisor.json")
        .exists());
}

#[test]
fn credentials_refused_at_submission_submit_nothing() {
    let site = FakeSite::batch("auth");
    site.fault("auth", true);
    let output = mantra(&[
        "job",
        "submit",
        "--jobs-root",
        &s(&site.jobs),
        "--profile",
        &s(&site.profile),
        "--",
        "fit",
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json",
        "--bundle",
        &s(&site.dir.join("results/fit")),
    ]);
    assert!(!output.status.success());
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("refused the credentials"), "{said}");
    let status: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(status["remote"]["submission"], "refused");
    assert_eq!(status["state"], "failed");
    assert!(fs::read_dir(site.dir.join("manager/queue"))
        .map(|d| d.count() == 0)
        .unwrap_or(true));
}

#[test]
fn a_lost_acknowledgement_is_resolved_by_name_and_never_submitted_twice() {
    let site = FakeSite::batch("lost");
    site.fault("drop-submit", true);
    let output = mantra(&[
        "job",
        "submit",
        "--jobs-root",
        &s(&site.jobs),
        "--profile",
        &s(&site.profile),
        "--",
        "fit",
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json",
        "--max-iterations",
        "2",
        "--bundle",
        &s(&site.dir.join("results/fit")),
    ]);
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("nothing is submitted again"));
    let status: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(status["remote"]["submission"], "uncertain");
    assert_eq!(status["state"], "unknown");
    site.fault("drop-submit", false);
    let id = job_id(&status);
    let output = mantra(&["job", "sync", &id, "--jobs-root", &s(&site.jobs)]);
    assert!(String::from_utf8_lossy(&output.stderr).contains("`job reconcile`"));
    let reconciled = site.job(&["reconcile", &id]);
    assert_eq!(reconciled["remote"]["submission"], "acknowledged");
    assert_eq!(reconciled["remote"]["manager_job_id"], "101");
    assert!(reconciled["remote"]["reconciled"]
        .as_str()
        .unwrap()
        .starts_with("found by its name"));
    site.sync_until(&id, &["completed"]);
    assert_eq!(
        fs::read_dir(site.dir.join("manager/queue"))
            .unwrap()
            .count(),
        1,
        "one job at the manager"
    );
    // A second reconciliation has nothing to do.
    let output = mantra(&["job", "reconcile", &id, "--jobs-root", &s(&site.jobs)]);
    assert!(!output.status.success());
}

#[test]
fn a_misleading_or_unmapped_status_is_unknown_until_the_exit_record_says() {
    let site = FakeSite::batch("misleading");
    site.fault("manager/queue", true);
    site.fault("manager/early-complete", true);
    let id = job_id(&site.submit(&site.dir.join("results/fit")));
    let output = mantra(&["job", "sync", &id, "--jobs-root", &s(&site.jobs)]);
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["observation"]["state"], "ended");
    assert_eq!(
        report["state"], "unknown",
        "COMPLETED is not a completed job"
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("its exit record is not at the site"));
    site.fault("manager/early-complete", false);
    site.fault("manager/stale", true);
    let report = site.job(&["sync", &id]);
    assert_eq!(report["observation"]["state"], "unknown");
    assert_eq!(report["observation"]["raw"], "SUSPENDED_BY_ADMIN");
    site.fault("manager/stale", false);
    site.fault("manager/queue", false);
    site.sync_until(&id, &["completed"]);
}

#[test]
fn a_copy_cut_short_or_a_corrupt_bundle_puts_nothing_at_the_result_path() {
    let site = FakeSite::batch("transfer");
    let result = site.dir.join("results/fit");
    let id = job_id(&site.submit(&result));
    site.sync_until(&id, &["completed"]);
    site.fault("truncate", true);
    let output = mantra(&["job", "retrieve", &id, "--jobs-root", &s(&site.jobs)]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("arrived short or changed"));
    assert!(!result.exists());
    site.fault("truncate", false);
    // A bundle changed at the site after it was written does not verify.
    let staged = site
        .dir
        .join("site")
        .join(&id)
        .join("result/fit/estimates.json");
    let mut bytes = fs::read(&staged).unwrap();
    bytes.extend_from_slice(b" ");
    fs::write(&staged, bytes).unwrap();
    let output = mantra(&["job", "retrieve", &id, "--jobs-root", &s(&site.jobs)]);
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("does not verify"), "{said}");
    assert!(!result.exists());
    assert!(result.with_extension("corrupt").is_dir());
}

const HOOKS: &str = r#"
api_version = 1
function parse_submit(stdout, stderr)
  return string.match(stdout, "batch job (%d+)")
end
function map_status(raw)
  if raw == "PENDING" then return "queued" end
  if raw == "RUNNING" then return "running" end
  if raw == "COMPLETED" or raw == "CANCELLED" then return "ended" end
  if raw == "" then return "absent" end
  return "unknown"
end
function environment(job)
  return { "export MANTRA_HOOKED=" .. job.command }
end
"#;

#[test]
fn a_profile_with_lua_hooks_and_a_scheduler_less_site_run_the_same_lifecycle() {
    // The same manager, read by hooks instead of a pattern and a table.
    let batch = s(&fake("fakebatch"));
    let label = "hooks";
    let m = s(&std::env::temp_dir()
        .join(format!("mantra-remote-{label}-{}", std::process::id()))
        .join("manager"));
    let site = FakeSite::new(
        label,
        json!({
            "kind": "batch",
            "name": "fakebatch",
            "submit": format!("{batch} {m} submit {{job_id}} {{script}}"),
            "status": format!("{batch} {m} status {{manager_id}}"),
            "cancel": format!("{batch} {m} cancel {{manager_id}}"),
            "find": format!("{batch} {m} find {{job_id}}")
        }),
        Some(HOOKS),
    );
    let report = json_of(&["site", "check", &s(&site.profile)]);
    let hooks = report["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "hooks")
        .unwrap();
    assert!(hooks["detail"]
        .as_str()
        .unwrap()
        .contains("parse_submit, map_status, environment"));
    let status = site.submit(&site.dir.join("results/fit"));
    assert_eq!(status["remote"]["manager_job_id"], "101");
    assert!(status["remote"]["hooks_sha256"].is_string());
    let id = job_id(&status);
    let run = fs::read_to_string(site.dir.join("site").join(&id).join("run.sh")).unwrap();
    assert!(run.contains("export MANTRA_HOOKED=fit"), "{run}");
    site.sync_until(&id, &["completed"]);
    // Hooks that are not the bytes the profile names are refused.
    fs::write(site.dir.join("hooks.lua"), format!("{HOOKS}\n-- edited")).unwrap();
    let output = mantra(&["site", "check", &s(&site.profile)]);
    assert!(String::from_utf8_lossy(&output.stderr).contains("not the bytes the profile names"));

    // No manager at all: the supervisor started in the background at the site.
    let direct = FakeSite::new("direct", json!({"kind": "direct"}), None);
    let status = direct.submit(&direct.dir.join("results/fit"));
    assert_eq!(status["remote"]["manager"], "direct");
    let id = job_id(&status);
    direct.sync_until(&id, &["completed"]);
    direct.job(&["retrieve", &id]);
    assert!(
        mantra_api::bundle::verify_run_bundle(&direct.dir.join("results/fit"))
            .unwrap()
            .valid
    );
}

/// The fake manager described by one Lua file, whose resources come from the job.
fn lua_site(label: &str, resources: &str) -> FakeSite {
    let mut site = FakeSite::batch(label);
    let batch = s(&fake("fakebatch"));
    let m = s(&site.dir.join("manager"));
    let source = format!(
        r##"
api_version = 2
profile = {{
  name = "fake-{label}",
  transport = {{ kind = "command", argv = {{ "{transport}", "{faults}" }} }},
  site = {{ staging_root = "{staging}", mantra = "{mantra}", environment = {{}}, timeout_seconds = 30 }},
  manager = {{
    kind = "batch", name = "fakebatch",
    submit = "{batch} {m} submit {{job_id}} {{script}} -q {{queue}} -c {{cpus}}",
    submit_id_pattern = "Submitted batch job (\\d+)",
    status = "{batch} {m} status {{manager_id}}",
    find = "{batch} {m} find {{job_id}}",
    script_header = {{ "# from the table" }},
  }},
}}
function map_status(raw)
  return ({{ PENDING = "queued", RUNNING = "running", COMPLETED = "ended" }})[raw] or "unknown"
end
function resources(job) {resources} end
function header(job) return {{ "# " .. job.resources.queue .. " " .. job.records }} end
function environment(job) return {{ "export MANTRA_INPUTS=" .. job.inputs }} end
"##,
        transport = s(&fake("fake-transport")),
        faults = s(&site.dir.join("faults")),
        staging = s(&site.dir.join("site")),
        mantra = env!("CARGO_BIN_EXE_mantra"),
    );
    site.profile = site.dir.join("site.lua");
    fs::write(&site.profile, source).unwrap();
    site
}

#[test]
fn a_profile_written_in_lua_runs_the_same_lifecycle_and_leaves_what_it_resolved_to() {
    let site = lua_site(
        "lua-profile",
        "return { queue = job.subjects > 1000 and 'long' or 'short', cpus = job.threads or 3 }",
    );
    let report = json_of(&["site", "check", &s(&site.profile)]);
    assert_eq!(report["usable"], true, "{report:#}");
    assert_eq!(report["resolved_profile"]["name"], "fake-lua-profile");
    assert_eq!(
        report["resolved_profile"]["schema_version"],
        "mantra.execution-profile/v1alpha1"
    );
    let result = site.dir.join("results/fit");
    let status = site.submit(&result);
    let id = job_id(&status);
    let remote = &status["remote"];
    assert_eq!(remote["submission"], "acknowledged", "{status:#}");
    assert_eq!(remote["resources"], json!({"queue": "short", "cpus": 3}));
    // The manager was asked for what the profile's function said.
    let asked = fs::read_to_string(site.dir.join("manager/queue/101/asked")).unwrap();
    assert!(asked.trim().ends_with("-q short -c 3"), "{asked}");
    // The job's own functions reached its script, after the table's header.
    let local = site.jobs.join(&id);
    let run = fs::read_to_string(site.dir.join("site").join(&id).join("run.sh")).unwrap();
    let document: Value = serde_json::from_slice(
        &fs::read(root().join("validation/basic/fixtures/simple_population.events.json")).unwrap(),
    )
    .unwrap();
    let records = document["records"].as_array().unwrap().len();
    let table = run.find("# from the table").unwrap();
    assert!(
        run.find(&format!("# short {records}")).unwrap() > table,
        "{run}"
    );
    assert!(run.contains("export MANTRA_INPUTS=2"), "{run}");
    // What the file resolved to stays with the job, by its digest.
    assert_eq!(fs::read_to_string(local.join("run.sh")).unwrap(), run);
    let resolved = fs::read(local.join("execution-profile.json")).unwrap();
    assert_eq!(
        remote["resolved_profile_sha256"],
        mantra_api::bundle::compute_sha256(&resolved)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&resolved).unwrap(),
        report["resolved_profile"]
    );
    // A file edited since the submission is not the one the job runs under.
    let written = fs::read_to_string(&site.profile).unwrap();
    fs::write(&site.profile, format!("{written}\n-- edited")).unwrap();
    let edited = mantra(&["job", "sync", &id, "--jobs-root", &s(&site.jobs)]);
    assert!(!edited.status.success());
    let said = String::from_utf8_lossy(&edited.stderr);
    assert!(
        said.contains("is not the one the job was submitted with"),
        "{said}"
    );
    fs::write(&site.profile, written).unwrap();
    site.sync_until(&id, &["completed"]);
    site.job(&["retrieve", &id]);
    assert!(
        mantra_api::bundle::verify_run_bundle(&result)
            .unwrap()
            .valid
    );
}

#[test]
fn a_lua_profile_that_asks_for_nonsense_submits_nothing() {
    for (label, resources, said) in [
        ("lua-field", "return { gpus = 1 }", "unknown field `gpus`"),
        (
            "lua-word",
            "return { queue = 'a b', cpus = 1 }",
            "is not one word",
        ),
        ("lua-missing", "return { queue = 'short' }", "cpus"),
        ("lua-error", "error('no queue fits')", "no queue fits"),
        ("lua-spin", "while true do end", "instruction budget"),
    ] {
        let site = lua_site(label, resources);
        let output = mantra(&[
            "job",
            "submit",
            "--jobs-root",
            &s(&site.jobs),
            "--profile",
            &s(&site.profile),
            "--",
            "fit",
            "validation/basic/fixtures/simple_initial.model.json",
            "validation/basic/fixtures/simple_population.events.json",
            "--bundle",
            &s(&site.dir.join("results/fit")),
        ]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{label}");
        assert!(stderr.contains(said), "{label}: {stderr}");
        assert!(!site.dir.join("manager/queue").exists(), "{label}");
    }
}

#[test]
fn a_job_with_a_model_source_is_not_staged_without_the_files_it_names() {
    let site = FakeSite::batch("model-source");
    let output = mantra(&[
        "job",
        "submit",
        "--jobs-root",
        &s(&site.jobs),
        "--profile",
        &s(&site.profile),
        "--",
        "simulate",
        "validation/model_macros/fixtures/hand_written.model.json",
        "validation/model_macros/fixtures/oral.events.json",
        "--model-source",
        "validation/model_macros/fixtures/mixed_absorption.source.json",
        "--bundle",
        &s(&site.dir.join("results/run")),
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(stderr.contains("reads files beside it"), "{stderr}");
    assert!(!site.dir.join("manager/queue").exists());
}

#[test]
fn the_example_lua_profile_describes_a_usable_site() {
    let path = root().join("validation/remote_execution/fixtures/slurm_ssh.lua");
    let site = mantra_sites::Site::load(&path).unwrap();
    assert!(site.written_in_lua);
    assert_eq!(site.profile.name, "slurm-over-ssh-lua");
}

/// The fake manager behind a profile that offers a job again for up to `window` seconds.
fn elastic(label: &str, window: Option<u64>) -> FakeSite {
    let site = FakeSite::batch(label);
    if let Some(window) = window {
        let mut profile: Value = serde_json::from_slice(&fs::read(&site.profile).unwrap()).unwrap();
        profile["manager"]["resubmit"] =
            json!({"every_seconds": 1, "give_up_after_seconds": window});
        fs::write(&site.profile, serde_json::to_vec_pretty(&profile).unwrap()).unwrap();
    }
    site
}

fn submit_quietly(site: &FakeSite) -> (Value, String, bool) {
    let output = mantra(&[
        "job",
        "submit",
        "--jobs-root",
        &s(&site.jobs),
        "--profile",
        &s(&site.profile),
        "--",
        "fit",
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json",
        "--max-iterations",
        "2",
        "--bundle",
        &s(&site.dir.join("results/fit")),
    ]);
    (
        serde_json::from_slice(&output.stdout).unwrap(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.success(),
    )
}

#[test]
fn an_elastic_site_that_refuses_a_job_until_its_nodes_are_up_takes_it_later_and_never_twice() {
    // The manager refuses and holds nothing: inside the window the job waits, is offered again
    // only after the manager is asked for it by name, and is taken once nodes are up.
    let site = elastic("elastic", Some(120));
    site.fault("manager/no-capacity", true);
    let (status, said, ok) = submit_quietly(&site);
    assert!(ok, "{said}");
    assert_eq!(status["remote"]["submission"], "not_accepted", "{status:#}");
    assert_eq!(status["state"], "submitted", "waiting, not failed");
    assert!(said.contains("has not accepted the job yet"), "{said}");
    assert_eq!(status["remote"]["attempts"][0]["found_by_name"], false);
    let id = job_id(&status);
    std::thread::sleep(Duration::from_millis(1100));
    let report = site.job(&["sync", &id]);
    assert_eq!(report["state"], "submitted");
    assert!(report["observation"]["raw"]
        .as_str()
        .unwrap()
        .starts_with("not accepted yet"));
    // Nodes up: the next offer is taken.
    site.fault("manager/no-capacity", false);
    std::thread::sleep(Duration::from_millis(1100));
    site.sync_until(&id, &["completed"]);
    let record: Value =
        serde_json::from_slice(&fs::read(site.jobs.join(&id).join("remote.json")).unwrap())
            .unwrap();
    assert_eq!(record["submission"], "acknowledged");
    let attempts = record["attempts"].as_array().unwrap();
    assert!(attempts.len() >= 3, "{record:#}");
    assert_eq!(attempts.last().unwrap()["outcome"], "acknowledged");
    assert_eq!(
        fs::read_dir(site.dir.join("manager/queue"))
            .unwrap()
            .count(),
        1,
        "one job at the manager"
    );

    // A manager that answers with an error yet queues the job: found by name, followed.
    let late = elastic("errs-but-queues", None);
    late.fault("manager/refuse-but-queue", true);
    let (status, _, ok) = submit_quietly(&late);
    assert!(ok);
    assert_eq!(status["remote"]["submission"], "acknowledged", "{status:#}");
    assert!(status["remote"]["detail"]
        .as_str()
        .unwrap()
        .contains("but it holds the job by its name"));
    late.fault("manager/refuse-but-queue", false);
    late.sync_until(&job_id(&status), &["completed"]);

    // No window: refused at once, with the manager's own words and the name lookup kept.
    let strict = elastic("no-window", None);
    strict.fault("manager/no-capacity", true);
    let (status, said, ok) = submit_quietly(&strict);
    assert!(!ok);
    assert_eq!(status["remote"]["submission"], "refused");
    assert!(
        said.contains("0 of 0 nodes up") && said.contains("holds no job by its name"),
        "{said}"
    );

    // A window that closes: refused when it does, never offered past it.
    let short = elastic("window-closes", Some(1));
    short.fault("manager/no-capacity", true);
    let (status, _, _) = submit_quietly(&short);
    let id = job_id(&status);
    std::thread::sleep(Duration::from_millis(1200));
    let report = short.job(&["sync", &id]);
    assert_eq!(report["state"], "failed", "{report:#}");
    let status = short.job(&["status", &id]);
    assert!(status["remote"]["detail"]
        .as_str()
        .unwrap()
        .contains("within the resubmission window"));

    // Cancelled while not accepted: nothing runs, and it is not offered again.
    let cancelled = elastic("cancel-waiting", Some(120));
    cancelled.fault("manager/no-capacity", true);
    let (status, _, _) = submit_quietly(&cancelled);
    let id = job_id(&status);
    let output = mantra(&["job", "cancel", &id, "--jobs-root", &s(&cancelled.jobs)]);
    assert!(String::from_utf8_lossy(&output.stderr).contains("not offered again"));
    cancelled.fault("manager/no-capacity", false);
    assert_eq!(cancelled.job(&["sync", &id])["state"], "cancelled");
    assert_eq!(
        fs::read_dir(cancelled.dir.join("manager/queue"))
            .unwrap()
            .count(),
        0
    );
}
