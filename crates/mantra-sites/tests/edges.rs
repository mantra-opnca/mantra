//! The edges of an execution site (issue #189, Stage 4) that the CLI's contract tests do not
//! reach: every refusal of a profile, hooks that are not the profile's bytes, a site past its
//! time limit, the transport's failures told apart, a submission refused or left uncertain by
//! the manager's own answer, each way a reconciliation can end, a cancellation that cannot reach
//! the manager's queue, and a retrieval asked for too early. Sites here are this machine, run
//! through `sh`, with managers written as shell lines.
//!
//! A test that runs the site is unix only (issue #369): the site is this machine, so its staging
//! root must be a POSIX absolute path, and its transport and managers are `sh` lines. The two that
//! only load a profile run everywhere, with a POSIX staging root that is never touched.

#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use mantra_jobs::{
    JobId, JobRequest, JobResult, RemoteState, SubmissionOutcome, Submitter, JOB_REQUEST_SCHEMA,
};
use mantra_sites::{lifecycle, Site, SiteError};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-sites-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn profile(dir: &Path, manager: Value) -> Value {
    json!({
        "schema_version": "mantra.execution-profile/v1alpha1",
        "name": "edges",
        "transport": {"kind": "local"},
        "site": {"staging_root": s(&dir.join("site")), "mantra": "/bin/true", "timeout_seconds": 5},
        "manager": manager,
    })
}

/// `profile` with a staging root that is a POSIX absolute path on every platform, for a test that
/// loads the profile and runs nothing at the site.
fn loaded_only(mut profile: Value) -> Value {
    profile["site"]["staging_root"] = json!("/srv/mantra-staging");
    profile
}

fn load(dir: &Path, document: &Value) -> Result<Site, SiteError> {
    let path = dir.join("profile.json");
    fs::write(&path, serde_json::to_vec_pretty(document).unwrap()).unwrap();
    Site::load(&path)
}

/// A job directory whose request reads two input files and writes `result`.
fn job(dir: &Path, result: JobResult, extra: &[String]) -> PathBuf {
    let id = "fit-20261116-120000-abcd";
    let job = dir.join("jobs").join(id);
    fs::create_dir_all(&job).unwrap();
    let input = dir.join("input.json");
    fs::write(&input, b"{}").unwrap();
    let mut argv = vec!["mantra".to_string(), "fit".into(), s(&input), s(&input)];
    argv.extend(extra.iter().cloned());
    let request = JobRequest {
        schema_version: JOB_REQUEST_SCHEMA.into(),
        job_id: JobId::parse(id).unwrap(),
        created_at: "2026-11-16T12:00:00Z".into(),
        argv,
        cwd: s(dir),
        result,
        submitted_by: Submitter {
            frontend: "test".into(),
            pid: 1,
            hostname: "here".into(),
        },
        project: None,
        external: None,
    };
    fs::write(
        job.join("request.json"),
        serde_json::to_vec(&request).unwrap(),
    )
    .unwrap();
    job
}

fn bundle(dir: &Path) -> JobResult {
    JobResult::Bundle {
        path: s(&dir.join("result")),
    }
}

fn batch(submit: &str, status: &str, extra: Value) -> Value {
    let mut manager = json!({
        "kind": "batch",
        "name": "shell",
        "submit": submit,
        "submit_id_pattern": "job (\\d+)",
        "status": status,
        "status_map": {"Q": "queued", "R": "running", "E": "ended"},
    });
    for (key, value) in extra.as_object().unwrap() {
        manager[key] = value.clone();
    }
    manager
}

/// An edit of a profile, by what its refusal must name.
type Edit = Box<dyn Fn(&mut Value)>;

#[test]
fn every_refusal_of_a_profile_names_its_field() {
    let dir = scratch("profile");
    let good = loaded_only(profile(
        &dir,
        batch("echo job 1 {script}", "echo Q {manager_id}", json!({})),
    ));
    assert!(load(&dir, &good).is_ok());
    let cases: Vec<(&str, Edit)> = vec![
        (
            "schema_version",
            Box::new(|p| p["schema_version"] = json!("x/v0")),
        ),
        ("name", Box::new(|p| p["name"] = json!(" "))),
        (
            "transport.argv",
            Box::new(|p| p["transport"] = json!({"kind": "command", "argv": []})),
        ),
        (
            "looks like a credential",
            Box::new(|p| {
                p["transport"] = json!({"kind": "command", "argv": ["ssh", "--token=abc"]})
            }),
        ),
        (
            "is not absolute",
            Box::new(|p| p["site"]["staging_root"] = json!("jobs")),
        ),
        (
            "at least one second",
            Box::new(|p| p["site"]["timeout_seconds"] = json!(0)),
        ),
        (
            "is not one of",
            Box::new(|p| p["manager"]["status"] = json!("q {nope}")),
        ),
        (
            "names the job's `{script}`",
            Box::new(|p| p["manager"]["submit"] = json!("sbatch")),
        ),
        (
            "not closed",
            Box::new(|p| p["manager"]["cancel"] = json!("scancel {manager_id")),
        ),
        (
            "submit_id_pattern",
            Box::new(|p| p["manager"]["submit_id_pattern"] = json!("(")),
        ),
        (
            "asked by the job's name",
            Box::new(|p| {
                p["manager"]["resubmit"] =
                    json!({"every_seconds": 60, "give_up_after_seconds": 600})
            }),
        ),
        (
            "every_seconds is at least one",
            Box::new(|p| {
                p["manager"]["find"] = json!("squeue -n {job_id}");
                p["manager"]["resubmit"] =
                    json!({"every_seconds": 600, "give_up_after_seconds": 60});
            }),
        ),
        (
            "its first group",
            Box::new(|p| p["manager"]["submit_id_pattern"] = json!("job \\d+")),
        ),
        (
            "read by a pattern or by the hooks",
            Box::new(|p| {
                p["manager"]
                    .as_object_mut()
                    .unwrap()
                    .remove("submit_id_pattern");
            }),
        ),
    ];
    for (said, edit) in cases {
        let mut document = good.clone();
        edit(&mut document);
        let error = load(&dir, &document).err().expect(said).to_string();
        assert!(error.contains(said), "{said}: {error}");
    }
    assert!(load(&dir, &json!({"not": "a profile"}))
        .err()
        .unwrap()
        .to_string()
        .contains("the execution profile"));
    assert!(Site::load(&dir.join("missing.json")).is_err());
    let local = load(&dir, &loaded_only(profile(&dir, json!({"kind": "direct"})))).unwrap();
    assert_eq!(local.profile.site_description(), "this machine (direct)");
    assert_eq!(lifecycle::capabilities(&local).last().unwrap(), "find");
}

/// Every refusal of a profile written in Lua names the file and what is wrong; the settings pass
/// the checks a JSON profile's do.
#[test]
fn every_refusal_of_a_lua_profile_names_what_is_wrong() {
    let dir = scratch("lua-profile");
    let load = |source: &str| {
        let path = dir.join("site.lua");
        fs::write(&path, source).unwrap();
        Site::load(&path)
    };
    let site = |manager: &str, rest: &str| {
        format!(
            "api_version = 2\nprofile = {{ name = 'edges', transport = {{ kind = 'local' }}, \
             site = {{ staging_root = '/srv/mantra-staging', mantra = '/bin/true' }}, \
             manager = {{ {manager} }} }}\n{rest}"
        )
    };
    let direct = "kind = 'direct'";
    let accepted = load(&site(direct, "")).unwrap();
    assert!(accepted.written_in_lua);
    assert!(accepted.profile.hooks.is_none());

    let batch =
        "kind = 'batch', name = 'q', submit = 'q {script} {cpus}', status = 'q {manager_id}'";
    let answers =
        "function parse_submit(o) return o end\nfunction map_status(r) return 'unknown' end\n";
    let resources = "function resources(job) return { cpus = 1 } end\n";
    assert!(load(&site(batch, &format!("{answers}{resources}"))).is_ok());

    let spinning = "api_version = 2\nwhile true do end".to_string();
    for (source, said) in [
        ("profile = {}".to_string(), "api_version = 2"),
        ("api_version = 1\nprofile = {}".into(), "api_version = 2"),
        ("api_version = 2".into(), "declares no `profile` table"),
        ("api_version = 2\nprofile = 'x'".into(), "not a table"),
        (
            "api_version = 2\nprofile = { 'a', 'b' }".into(),
            "named fields",
        ),
        (
            site(direct, "profile.hooks = { lua = 'x' }"),
            "names no `hooks`",
        ),
        (site(direct, "profile.sight = 1"), "unknown field `sight`"),
        (
            site(direct, "profile.site.staging_root = 'here'"),
            "staging_root",
        ),
        (site(direct, "resources = 3"), "resources"),
        // A template may name a resource only where a function gives it.
        (site(batch, answers), "cpus"),
        (site(batch, resources), "parse_submit"),
        (site(direct, "local f = io.open('/etc/passwd')"), "io"),
        (site(direct, "profile.name = os.getenv('HOME')"), "os"),
        (spinning, "instruction budget"),
    ] {
        let error = load(&source).err().expect(said).to_string();
        assert!(error.contains(said), "`{said}` in: {error}\n{source}");
    }
}

#[test]
fn hooks_are_the_profiles_bytes_or_nothing_loads() {
    let dir = scratch("hooks");
    let mut document = loaded_only(profile(&dir, json!({"kind": "direct"})));
    document["hooks"] = json!({"lua": "hooks.lua", "sha256": "0".repeat(64)});
    let missing = load(&dir, &document).err().unwrap().to_string();
    assert!(missing.contains("hooks.lua"), "{missing}");
    fs::write(dir.join("hooks.lua"), b"api_version = 1\n").unwrap();
    let wrong = load(&dir, &document).err().unwrap().to_string();
    assert!(wrong.contains("not the bytes the profile names"), "{wrong}");
    fs::write(dir.join("hooks.lua"), [0xff, 0xfe, 0x00]).unwrap();
    document["hooks"]["sha256"] =
        json!(mantra_interop::bundle::compute_sha256(&[0xff, 0xfe, 0x00]));
    assert!(load(&dir, &document)
        .err()
        .unwrap()
        .to_string()
        .contains("not UTF-8"));
    let source = b"api_version = 2\n";
    fs::write(dir.join("hooks.lua"), source).unwrap();
    document["hooks"]["sha256"] = json!(mantra_interop::bundle::compute_sha256(source));
    assert!(load(&dir, &document)
        .err()
        .unwrap()
        .to_string()
        .contains("api_version = 1"));
}

#[test]
#[cfg(unix)]
fn the_transport_tells_its_own_failures_from_the_commands() {
    let dir = scratch("transport");
    let mut document = profile(&dir, json!({"kind": "direct"}));
    document["site"]["timeout_seconds"] = json!(1);
    let site = load(&dir, &document).unwrap();
    match site.run("sleep 5", None) {
        Err(SiteError::Unreachable(why)) => assert!(why.contains("no answer within 1 s")),
        other => panic!("{other:?}"),
    }
    match site.run_ok("echo out; echo err >&2; exit 3", None) {
        Err(SiteError::Command { code, stderr }) => {
            assert_eq!(code, 3);
            assert_eq!(stderr, "err");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        site.run("cat", Some(b"piped")).unwrap().text(),
        "piped",
        "stdin reaches the command"
    );
    // A command transport: 255 is the transport's, with its words deciding which failure.
    for (said, expected) in [
        ("Permission denied (publickey).", "refused the credentials"),
        ("ssh: Could not resolve hostname x", "was not reached"),
    ] {
        document["transport"] = json!({
            "kind": "command",
            "argv": ["sh", "-c", format!("echo '{said}' >&2; exit 255"), "transport"],
        });
        let site = load(&dir, &document).unwrap();
        let error = site.run("true", None).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
    document["transport"] = json!({"kind": "command", "argv": ["/no/such/transport"]});
    let site = load(&dir, &document).unwrap();
    assert!(site
        .run("true", None)
        .unwrap_err()
        .to_string()
        .contains("did not start"));
    // A copy whose answer has no digest line is refused, never written.
    document["transport"] = json!({"kind": "command", "argv": ["sh", "-c", "echo short", "t"]});
    let site = load(&dir, &document).unwrap();
    assert!(site
        .get("/x")
        .unwrap_err()
        .to_string()
        .contains("without its digest"));
    assert!(site
        .sha256("/x")
        .unwrap_err()
        .to_string()
        .contains("no digest"));
    let display = [
        SiteError::Profile("p".into()),
        SiteError::Transfer("t".into()),
        SiteError::Hook("h".into()),
        SiteError::Unsupported("u".into()),
    ]
    .map(|e| e.to_string());
    assert!(display[3].contains("does not support it"));
}

#[test]
#[cfg(unix)]
fn a_check_of_a_site_whose_mantra_is_another_version_or_missing_says_so() {
    let dir = scratch("check");
    let mut document = profile(
        &dir,
        batch(
            "echo job 1 {script}",
            "no-such-status-program {manager_id}",
            json!({}),
        ),
    );
    let fake = dir.join("mantra");
    fs::write(&fake, "#!/bin/sh\necho mantra 0.0.1\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&fake, fs::Permissions::from_mode(0o755)).unwrap();
    }
    document["site"]["mantra"] = json!(s(&fake));
    let site = load(&dir, &document).unwrap();
    let report = lifecycle::check(&site, "9.9.9");
    assert!(!report.usable);
    let detail = |name: &str| {
        report
            .checks
            .iter()
            .find(|c| c.name == name)
            .map(|c| c.detail.clone())
            .unwrap_or_default()
    };
    assert!(detail("mantra").contains("this is 9.9.9"), "{report:?}");
    assert!(detail("manager: no-such-status-program").contains("not on the site's PATH"));
}

#[test]
#[cfg(unix)]
fn a_submission_the_manager_refuses_or_answers_without_an_id_is_never_taken_as_acknowledged() {
    let dir = scratch("submit");
    let refused = load(
        &dir,
        &profile(
            &dir,
            batch("echo full >&2; exit 1; {script}", "echo Q", json!({})),
        ),
    )
    .unwrap();
    let job_dir = job(&dir, bundle(&dir), &[]);
    // A non-zero exit is not taken as proof that the job does not exist: without `find` to ask
    // the manager by name, the submission is uncertain.
    let record = lifecycle::submit(&refused, &job_dir).unwrap();
    assert_eq!(record.submission, SubmissionOutcome::Uncertain);
    let detail = record.detail.unwrap();
    assert!(detail.contains("shell answered exit 1: `full`"), "{detail}");
    assert!(detail.contains("declares no `find`"), "{detail}");
    assert_eq!(record.attempts.len(), 1);
    assert_eq!(record.attempts[0].exit, Some(1));
    // An answer that names no job is uncertain.
    fs::remove_dir_all(dir.join("jobs")).unwrap();
    let silent = load(
        &dir,
        &profile(&dir, batch("echo queued {script}", "echo Q", json!({}))),
    )
    .unwrap();
    let job_dir = job(&dir, bundle(&dir), &[]);
    let record = lifecycle::submit(&silent, &job_dir).unwrap();
    assert_eq!(record.submission, SubmissionOutcome::Uncertain);
    assert!(record.detail.unwrap().contains("declares no `find`"));
    // Sync, cancel and retrieve of an uncertain one do nothing at the site.
    let report = lifecycle::sync(&silent, &job_dir).unwrap();
    assert!(report.notes[0].contains("`job reconcile`"));
    let said = lifecycle::cancel(&silent, &job_dir).unwrap();
    assert!(said.last().unwrap().contains("not acknowledged"));
    assert!(lifecycle::retrieve(&silent, &job_dir)
        .unwrap_err()
        .to_string()
        .contains("`job sync` first"));
    // A directory input and a project result are not staged.
    fs::remove_dir_all(dir.join("jobs")).unwrap();
    let job_dir = job(&dir, bundle(&dir), &[s(&dir)]);
    assert!(lifecycle::submit(&silent, &job_dir)
        .unwrap_err()
        .to_string()
        .contains("is a directory"));
    fs::remove_dir_all(dir.join("jobs")).unwrap();
    let job_dir = job(
        &dir,
        JobResult::RunRecord {
            project: s(&dir),
            run_id: "run-x".into(),
        },
        &[],
    );
    assert!(lifecycle::submit(&silent, &job_dir)
        .unwrap_err()
        .to_string()
        .contains("recorded by the project's own submission"));
    // With `find` and no job by the name, the manager's refusal is a refusal.
    fs::remove_dir_all(dir.join("jobs")).unwrap();
    let checked = load(
        &dir,
        &profile(
            &dir,
            batch(
                "echo full >&2; exit 1; {script}",
                "echo Q",
                json!({"find": "true {job_id}"}),
            ),
        ),
    )
    .unwrap();
    let job_dir = job(&dir, bundle(&dir), &[]);
    let record = lifecycle::submit(&checked, &job_dir).unwrap();
    assert_eq!(record.submission, SubmissionOutcome::Refused);
    assert!(record.detail.unwrap().contains("holds no job by its name"));
    assert_eq!(record.attempts[0].found_by_name, Some(false));
    let report = lifecycle::sync(&checked, &job_dir).unwrap();
    assert!(report.notes[0].contains("nothing runs at the site"));
    assert!(lifecycle::read_remote(&dir).is_err());
}

#[test]
#[cfg(unix)]
fn a_status_that_fails_or_a_hook_that_errs_is_unknown_and_kept_raw() {
    let dir = scratch("status");
    let site = load(
        &dir,
        &profile(
            &dir,
            batch("echo job 5 {script}", "echo gone >&2; exit 2", json!({})),
        ),
    )
    .unwrap();
    let job_dir = job(&dir, bundle(&dir), &[]);
    assert_eq!(
        lifecycle::submit(&site, &job_dir).unwrap().submission,
        SubmissionOutcome::Acknowledged
    );
    let report = lifecycle::sync(&site, &job_dir).unwrap();
    let observation = report.observation.unwrap();
    assert_eq!(observation.state, RemoteState::Unknown);
    assert_eq!(observation.raw, "exit 2: gone");
    assert!(report.notes[0].contains("is not mapped"));
    let observations = mantra_jobs::observations(&job_dir);
    assert_eq!(observations.len(), 2, "submit, then the status");
    // A queued job with no way to withdraw it is said so.
    let said = lifecycle::cancel(&site, &job_dir).unwrap();
    assert!(
        said.last().unwrap().contains("declares no way to withdraw"),
        "{said:?}"
    );
    assert!(lifecycle::reconcile(&site, &job_dir)
        .unwrap_err()
        .to_string()
        .contains("nothing to reconcile"));
}

#[test]
#[cfg(unix)]
fn a_reconciliation_finds_one_job_none_or_several_and_never_submits() {
    let dir = scratch("reconcile");
    // The manager's answer has no id, and asking it by name fails at first (no answer file):
    // uncertain. The reconciliation then reads the answer the manager gives.
    let answer = dir.join("found");
    for (find, outcome) in [
        ("41\n", Some(SubmissionOutcome::Acknowledged)),
        ("", Some(SubmissionOutcome::Refused)),
        ("1\n2\n", None),
    ] {
        let _ = fs::remove_dir_all(dir.join("jobs"));
        let _ = fs::remove_file(&answer);
        let manager = batch(
            "echo queued {script}",
            "echo Q",
            json!({"find": format!("cat {} # {{job_id}}", s(&answer))}),
        );
        let site = load(&dir, &profile(&dir, manager)).unwrap();
        let job_dir = job(&dir, bundle(&dir), &[]);
        let record = lifecycle::submit(&site, &job_dir).unwrap();
        assert_eq!(record.submission, SubmissionOutcome::Uncertain, "{find:?}");
        assert!(record.detail.unwrap().contains("asking it by name failed"));
        fs::write(&answer, find).unwrap();
        match (lifecycle::reconcile(&site, &job_dir), outcome) {
            (Ok(record), Some(expected)) => {
                assert_eq!(record.submission, expected, "{find}");
                assert!(record.reconciled.is_some());
            }
            (Err(error), None) => assert!(error.to_string().contains("2 jobs carry the name")),
            (other, _) => panic!("{find}: {other:?}"),
        }
    }
    // No `find`: an uncertain submission cannot be resolved, and is never resubmitted.
    let _ = fs::remove_dir_all(dir.join("jobs"));
    let site = load(
        &dir,
        &profile(&dir, batch("echo queued {script}", "echo Q", json!({}))),
    )
    .unwrap();
    let job_dir = job(&dir, bundle(&dir), &[]);
    lifecycle::submit(&site, &job_dir).unwrap();
    assert!(lifecycle::reconcile(&site, &job_dir)
        .unwrap_err()
        .to_string()
        .contains("declares no `find`"));
}

#[test]
#[cfg(unix)]
fn a_site_with_no_manager_is_reconciled_by_its_supervisor_record() {
    let dir = scratch("direct");
    let mut document = profile(&dir, json!({"kind": "direct"}));
    // The background start's answer is lost: a transport that runs the command, then fails.
    document["transport"] = json!({
        "kind": "command",
        "argv": ["sh", "-c", "case \"$1\" in *nohup*) sh -c \"$1\" > /dev/null; echo 'Connection closed' >&2; exit 255;; esac; exec sh -c \"$1\"", "t"],
    });
    let site = load(&dir, &document).unwrap();
    let job_dir = job(&dir, bundle(&dir), &[]);
    let record = lifecycle::submit(&site, &job_dir).unwrap();
    assert_eq!(record.submission, SubmissionOutcome::Uncertain);
    // `/bin/true` as the site's mantra writes no supervisor record: not found, nothing runs.
    let record = lifecycle::reconcile(&site, &job_dir).unwrap();
    assert_eq!(record.submission, SubmissionOutcome::Refused);
    let _ = fs::remove_dir_all(dir.join("jobs"));
    let job_dir = job(&dir, bundle(&dir), &[]);
    let record = lifecycle::submit(&site, &job_dir).unwrap();
    fs::write(Path::new(&record.remote_dir).join("supervisor.json"), b"{}").unwrap();
    let record = lifecycle::reconcile(&site, &job_dir).unwrap();
    assert_eq!(record.submission, SubmissionOutcome::Acknowledged);
    // Its status: a supervisor record that does not read is no supervisor yet.
    let report = lifecycle::sync(&site, &job_dir).unwrap();
    assert_eq!(report.observation.unwrap().state, RemoteState::Queued);
}

#[test]
#[cfg(unix)]
fn an_output_result_is_retrieved_whole_and_never_over_a_path() {
    let dir = scratch("output");
    let site = load(
        &dir,
        &profile(&dir, batch("echo job 9 {script}", "echo E", json!({}))),
    )
    .unwrap();
    let result = dir.join("out.json");
    let job_dir = job(&dir, JobResult::Output { path: s(&result) }, &[]);
    let record = lifecycle::submit(&site, &job_dir).unwrap();
    let remote = Path::new(&record.remote_dir);
    fs::create_dir_all(remote.join("result")).unwrap();
    fs::write(remote.join("result/out.json"), b"{\"done\": true}").unwrap();
    // The exit record arrives with the sync, and decides.
    let exit = json!({
        "schema_version": "mantra.job-exit/v1alpha1",
        "ended_at": "2026-11-16T12:01:00Z",
        "outcome": {"kind": "exited", "code": 0},
        "cancelled": false,
        "result_present": true,
        "last_progress": {"status": "completed", "sequence": 3, "event": "run_completed"}
    });
    fs::write(remote.join("exit.json"), serde_json::to_vec(&exit).unwrap()).unwrap();
    let report = lifecycle::sync(&site, &job_dir).unwrap();
    assert_eq!(report.mirrored, vec!["exit.json"]);
    assert_eq!(report.observation.unwrap().state, RemoteState::Ended);
    let retrieved = lifecycle::retrieve(&site, &job_dir).unwrap();
    assert_eq!(retrieved.files, 1);
    assert_eq!(fs::read(&result).unwrap(), b"{\"done\": true}");
    assert!(lifecycle::retrieve(&site, &job_dir)
        .unwrap_err()
        .to_string()
        .contains("never writes over it"));
    assert!(lifecycle::cancel(&site, &job_dir).unwrap()[0].contains("already ended"));
    // A bundle with nothing in it is not a result.
    let _ = fs::remove_dir_all(dir.join("jobs"));
    let job_dir = job(&dir, bundle(&dir), &[]);
    let record = lifecycle::submit(&site, &job_dir).unwrap();
    let remote = Path::new(&record.remote_dir);
    fs::create_dir_all(remote.join("result/result")).unwrap();
    fs::write(remote.join("exit.json"), serde_json::to_vec(&exit).unwrap()).unwrap();
    lifecycle::sync(&site, &job_dir).unwrap();
    assert!(lifecycle::retrieve(&site, &job_dir)
        .unwrap_err()
        .to_string()
        .contains("no result at"));
}

#[test]
#[cfg(unix)]
fn a_flag_value_input_is_staged_and_a_direct_sites_supervisor_is_asked_by_its_pid() {
    let dir = scratch("flags");
    let site = load(&dir, &profile(&dir, json!({"kind": "direct"}))).unwrap();
    let held = dir.join("held.json");
    fs::write(&held, b"{\"held\": []}").unwrap();
    let job_dir = job(
        &dir,
        bundle(&dir),
        &[format!("--held-request={}", s(&held))],
    );
    let record = lifecycle::submit(&site, &job_dir).unwrap();
    assert_eq!(record.submission, SubmissionOutcome::Acknowledged);
    let staged: Value = serde_json::from_slice(
        &fs::read(Path::new(&record.remote_dir).join("request.json")).unwrap(),
    )
    .unwrap();
    let flag = staged["argv"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|a| a.as_str().filter(|a| a.starts_with("--held-request=")))
        .unwrap()
        .to_string();
    assert!(
        flag.contains("/inputs/") && flag.ends_with("held.json"),
        "{flag}"
    );
    // The site's supervisor, by its pid: this process is alive, a reaped child is gone.
    let supervisor = |pid: u32| {
        json!({
            "schema_version": "mantra.job-supervisor/v1alpha1",
            "supervisor_pid": pid, "child_pid": pid, "started_at": "2026-11-16T12:00:00Z",
            "hostname": "site", "mantra_version": "0.1.0"
        })
    };
    let remote = Path::new(&record.remote_dir);
    fs::write(
        remote.join("supervisor.json"),
        serde_json::to_vec(&supervisor(std::process::id())).unwrap(),
    )
    .unwrap();
    let report = lifecycle::sync(&site, &job_dir).unwrap();
    assert_eq!(report.observation.unwrap().state, RemoteState::Running);
    let mut child = std::process::Command::new("true").spawn().unwrap();
    let gone = child.id();
    child.wait().unwrap();
    fs::write(
        remote.join("supervisor.json"),
        serde_json::to_vec(&supervisor(gone)).unwrap(),
    )
    .unwrap();
    let report = lifecycle::sync(&site, &job_dir).unwrap();
    assert_eq!(report.observation.unwrap().state, RemoteState::Ended);
    assert!(report.notes[0].contains("exit record is not at the site"));
    // A cancellation carried with the next sync.
    fs::write(job_dir.join("cancel"), b"").unwrap();
    let report = lifecycle::sync(&site, &job_dir).unwrap();
    assert!(report.cancel_carried);
    assert!(remote.join("cancel").exists());
}

#[test]
#[cfg(unix)]
fn a_status_hook_that_errs_leaves_the_raw_answer_unknown() {
    let dir = scratch("statushook");
    let source = b"api_version = 1\nfunction parse_submit(o, e) return string.match(o, 'job (%d+)') end\nfunction map_status(raw) error('cannot read ' .. raw) end\n";
    fs::write(dir.join("hooks.lua"), source).unwrap();
    let mut manager = batch("echo job 3 {script}", "echo WEIRD", json!({}));
    manager.as_object_mut().unwrap().remove("submit_id_pattern");
    let mut document = profile(&dir, manager);
    document["hooks"] =
        json!({"lua": "hooks.lua", "sha256": mantra_interop::bundle::compute_sha256(source)});
    let site = load(&dir, &document).unwrap();
    let job_dir = job(&dir, bundle(&dir), &[]);
    assert_eq!(
        lifecycle::submit(&site, &job_dir)
            .unwrap()
            .manager_job_id
            .as_deref(),
        Some("3")
    );
    let observation = lifecycle::sync(&site, &job_dir)
        .unwrap()
        .observation
        .unwrap();
    assert_eq!(observation.state, RemoteState::Unknown);
    assert!(
        observation.raw.starts_with("WEIRD (map_status failed"),
        "{}",
        observation.raw
    );
}

#[test]
#[cfg(unix)]
fn an_exit_record_written_between_the_copy_and_the_status_is_still_read() {
    // The supervisor writes its exit record and then ends, and the manager forgets the job when
    // it does. Here the record appears exactly while the manager is asked (after the records
    // were copied), and the manager answers that it holds no such job.
    let dir = scratch("race");
    let job_id = "fit-20261116-120000-abcd";
    let remote = dir.join("site").join(job_id);
    let manager = batch(
        "echo job 4 {script}",
        &format!(
            "cp {r}/exit.ready {r}/exit.json 2>/dev/null; true # {{manager_id}}",
            r = s(&remote)
        ),
        json!({"empty_status_is_absent": true}),
    );
    let site = load(&dir, &profile(&dir, manager)).unwrap();
    let job_dir = job(&dir, bundle(&dir), &[]);
    lifecycle::submit(&site, &job_dir).unwrap();
    let exit = json!({
        "schema_version": "mantra.job-exit/v1alpha1",
        "ended_at": "2026-11-16T12:01:00Z",
        "outcome": {"kind": "exited", "code": 0},
        "cancelled": true,
        "result_present": false,
        "last_progress": {"status": "completed", "sequence": 3, "event": "run_completed"}
    });
    fs::write(
        remote.join("exit.ready"),
        serde_json::to_vec(&exit).unwrap(),
    )
    .unwrap();
    let report = lifecycle::sync(&site, &job_dir).unwrap();
    assert_eq!(report.observation.unwrap().state, RemoteState::Absent);
    assert_eq!(report.mirrored, vec!["exit.json"], "looked for once more");
    assert_eq!(report.state, mantra_jobs::JobState::Cancelled);
}
