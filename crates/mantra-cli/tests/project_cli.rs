//! `mantra project` through the binary (issue #288): a project built from the command line, a
//! step submitted as a job whose result is a run record, the copy harness of
//! `docs/project-contract.md` section 9, ingestion and materialization, and the one resolution
//! of a command's runtime policy that the submitter fingerprints with.

use clap::Parser;
use mantra_cli::{runtime_policy_of, Cli};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const GOLDEN: &str = "validation/run-bundle/golden_bundle";
const STORE_FIXTURE: &str = "validation/project/fixtures/store";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The golden bundle's own id, read from its manifest: `just validation` rewrites the bundle, and its
/// id with it, whenever its study moves.
fn golden_bundle_id() -> String {
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root().join("validation/run-bundle/golden_bundle/manifest.json")).unwrap(),
    )
    .unwrap();
    manifest["bundle_id"].as_str().unwrap().to_string()
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-project-cli-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn json(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}\n{}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "mantra {} printed no JSON: {e}\n{}",
            args.join(" "),
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

/// `project show`'s manifest, from its `mantra.project-show/v1alpha1` document (issue #430).
fn manifest(args: &[&str]) -> Value {
    let shown = json(args);
    assert_eq!(shown["schema_version"], "mantra.project-show/v1alpha1");
    assert!(shown["payloads"].is_null(), "no --payloads, no payloads");
    shown["manifest"].clone()
}

fn failure(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).unwrap();
        }
    }
}

fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                out.extend(files_under(&entry.path()));
            } else {
                out.push(entry.path());
            }
        }
    }
    out
}

/// A project with a named model, a named view and a step `s1` running a one-iteration fit.
fn project_with_step(label: &str) -> PathBuf {
    let dir = scratch(label);
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", label]);
    json(&[
        "project",
        "add-model",
        "--project",
        &p,
        MODEL,
        "--name",
        "base",
    ]);
    json(&[
        "project",
        "add-data",
        "--project",
        &p,
        EVENTS,
        "--name",
        "trial",
    ]);
    json(&[
        "project",
        "new-step",
        "--project",
        &p,
        "s1",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit",
        "--",
        "--max-iterations",
        "1",
    ]);
    project
}

fn submit(project: &Path, step: &str) -> Value {
    json(&[
        "project",
        "submit",
        "--step",
        &s(&project.join("steps").join(step)),
        "--wait",
    ])
}

fn edit_model(path: &Path, clearance: f64) {
    let mut model: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    model["scientific_model"]["parameters"][0]["value"] = serde_json::json!(clearance);
    fs::write(path, serde_json::to_vec_pretty(&model).unwrap()).unwrap();
}

#[test]
fn a_project_built_through_the_cli_runs_a_step_as_a_job_and_keeps_one_copy_of_its_dataset() {
    let project = project_with_step("flow");
    let p = s(&project);
    let objects_before = files_under(&project.join("objects/sha256")).len();
    let attempt = submit(&project, "s1");
    // A one-iteration fit does not converge: the execution completed, the result is partial,
    // and the two are reported apart.
    assert_eq!(attempt["execution"]["state"], "completed");
    assert_eq!(attempt["scientific_status"], "partial");
    let attempt_id = attempt["attempt_id"].as_str().unwrap().to_string();
    assert!(attempt_id.starts_with("fit-"), "{attempt_id}");
    assert_eq!(attempt["run_id"], format!("run-{attempt_id}"));
    assert_eq!(attempt["job"]["jobs_root"], "project");

    // The job directory holds the three records and the feed, and no bundle: the result is
    // the run record, so the dataset was hashed and not copied.
    let job_dir = project.join("jobs").join(&attempt_id);
    for name in [
        "request.json",
        "supervisor.json",
        "exit.json",
        "progress.jsonl",
    ] {
        assert!(job_dir.join(name).is_file(), "{name}");
    }
    assert!(!job_dir.join("bundle").exists());
    let request: Value =
        serde_json::from_slice(&fs::read(job_dir.join("request.json")).unwrap()).unwrap();
    assert_eq!(request["result"]["kind"], "run_record");
    assert_eq!(request["result"]["run_id"], format!("run-{attempt_id}"));
    let argv: Vec<&str> = request["argv"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a.as_str().unwrap())
        .collect();
    assert!(
        argv.iter()
            .all(|a| !a.starts_with("--progress") && !a.starts_with("--verbosity")),
        "{argv:?}"
    );
    let exit: Value =
        serde_json::from_slice(&fs::read(job_dir.join("exit.json")).unwrap()).unwrap();
    assert_eq!(exit["outcome"]["code"], 0);
    assert_eq!(exit["result_present"], true);
    assert_eq!(exit["last_progress"]["status"], "completed");

    // Every object is a payload some manifest names, and the events payload is one object.
    let verification = json(&["project", "verify", "--project", &p]);
    assert_eq!(verification["valid"], true);
    let objects_after = files_under(&project.join("objects/sha256")).len();
    assert_eq!(
        objects_after,
        verification["payloads"].as_array().unwrap().len()
    );
    assert!(objects_after > objects_before);
    let events_hex = {
        let view = manifest(&["project", "show", "--project", &p, "trial"]);
        view["effective"]["digest"]["hex"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let run = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        &format!("run-{attempt_id}"),
    ]);
    assert_eq!(
        run["events"]["digest"]["hex"], events_hex,
        "the run names the view's bytes"
    );
    assert_eq!(run["bundle_id"], attempt_id);
    assert_eq!(
        files_under(&project.join("objects/sha256"))
            .iter()
            .filter(|f| f.ends_with(&events_hex))
            .count(),
        1
    );

    // The registrar is idempotent.
    let again = json(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--job",
        &s(&job_dir),
    ]);
    assert_eq!(again, attempt);

    // The listing and the receipt.
    let listing = json(&["project", "ls", "--project", &p]);
    assert_eq!(listing["attempts"].as_array().unwrap().len(), 1);
    assert_eq!(listing["runs"].as_array().unwrap().len(), 1);
    assert_eq!(listing["refs"]["refs"]["base"]["kind"], "revision");
    let receipts = files_under(&project.join("steps/s1/output"));
    assert_eq!(receipts.len(), 1);
    let receipt: Value = serde_json::from_slice(&fs::read(&receipts[0]).unwrap()).unwrap();
    assert_eq!(receipt["attempt_id"], attempt_id);
    assert_eq!(receipt["disposition"], "reused_origin");

    // The run record materializes to a bundle the standalone verifier accepts.
    let bundle = project.parent().unwrap().join("materialized");
    let manifest = json(&[
        "project",
        "materialize",
        "--project",
        &p,
        &attempt_id,
        "--bundle",
        &s(&bundle),
    ]);
    assert_eq!(manifest["bundle_id"], attempt_id);
    let verify = mantra(&["verify-bundle", &s(&bundle)]);
    assert!(
        verify.status.success(),
        "{}",
        String::from_utf8_lossy(&verify.stdout)
    );
    let _ = fs::remove_dir_all(project.parent().unwrap());
}

#[test]
fn the_ordinary_copy_harness_siblings_chains_pre_execution_and_unrecorded_edits_and_relocation() {
    let project = project_with_step("harness");
    let p = s(&project);
    let steps = project.join("steps");
    let base = manifest(&["project", "show", "--project", &p, "base"])["revision_id"]
        .as_str()
        .unwrap()
        .to_string();

    // A pre-execution copy: s2 copied before s1 ever ran. Both submit the same analysis.
    copy_dir(&steps.join("s1"), &steps.join("s2"));
    let a1 = submit(&project, "s1");
    let a2 = submit(&project, "s2");
    assert_eq!(a1["analysis_id"], a2["analysis_id"]);
    assert_ne!(a1["attempt_id"], a2["attempt_id"]);

    // A chain: s1 edited and resubmitted records a transform of unknown capture from the
    // origin and refreshes the origin; a copy made after that chains from the new revision.
    edit_model(&steps.join("s1/source/model.json"), 1.5);
    let a1b = submit(&project, "s1");
    let analysis_1b = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        a1b["analysis_id"].as_str().unwrap(),
    ]);
    let rev_1b = analysis_1b["model"].as_str().unwrap().to_string();
    let revision_1b = manifest(&["project", "show", "--project", &p, &rev_1b]);
    assert_eq!(revision_1b["derivation"]["kind"], "transformed_from");
    assert_eq!(revision_1b["derivation"]["source"], base);
    assert_eq!(revision_1b["capture"], "unknown");
    let descriptor: Value =
        serde_json::from_slice(&fs::read(steps.join("s1/source/step.json")).unwrap()).unwrap();
    assert_eq!(descriptor["origin"]["revision_id"], rev_1b);
    assert!(descriptor["origin"].get("attempt_id").is_none());
    copy_dir(&steps.join("s1"), &steps.join("s3"));
    edit_model(&steps.join("s3/source/model.json"), 1.75);
    let a3 = submit(&project, "s3");
    let analysis_3 = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        a3["analysis_id"].as_str().unwrap(),
    ]);
    let revision_3 = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        analysis_3["model"].as_str().unwrap(),
    ]);
    assert_eq!(
        revision_3["derivation"]["source"], rev_1b,
        "the chain's second link"
    );

    // An unrecorded edit: s2 edited, never submitted, copied to s4. s4's submission records the
    // edit as a transform from s2's origin, which is still the base.
    edit_model(&steps.join("s2/source/model.json"), 2.5);
    copy_dir(&steps.join("s2"), &steps.join("s4"));
    let a4 = submit(&project, "s4");
    let analysis_4 = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        a4["analysis_id"].as_str().unwrap(),
    ]);
    let revision_4 = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        analysis_4["model"].as_str().unwrap(),
    ]);
    assert_eq!(revision_4["derivation"]["source"], base);
    assert_eq!(revision_4["capture"], "unknown");
    // s2's own copy of the edit stays unrecorded until s2 submits: the receipts say so.
    assert_eq!(files_under(&steps.join("s2/output")).len(), 1);

    // Concurrent submissions of two sibling copies.
    copy_dir(&steps.join("s1"), &steps.join("s5"));
    copy_dir(&steps.join("s1"), &steps.join("s6"));
    let spawn = |step: &str| {
        Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .args([
                "project",
                "submit",
                "--step",
                &s(&steps.join(step)),
                "--wait",
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap()
    };
    let (c5, c6) = (spawn("s5"), spawn("s6"));
    let (o5, o6) = (
        c5.wait_with_output().unwrap(),
        c6.wait_with_output().unwrap(),
    );
    assert!(
        o5.status.success(),
        "{}",
        String::from_utf8_lossy(&o5.stderr)
    );
    assert!(
        o6.status.success(),
        "{}",
        String::from_utf8_lossy(&o6.stderr)
    );
    let a5: Value = serde_json::from_slice(&o5.stdout).unwrap();
    let a6: Value = serde_json::from_slice(&o6.stdout).unwrap();
    assert_ne!(a5["attempt_id"], a6["attempt_id"]);
    assert_eq!(a5["analysis_id"], a6["analysis_id"]);

    let listing = json(&["project", "ls", "--project", &p]);
    assert_eq!(listing["attempts"].as_array().unwrap().len(), 7);
    assert_eq!(listing["revisions"].as_array().unwrap().len(), 4);
    assert_eq!(json(&["project", "verify", "--project", &p])["valid"], true);

    // Relocation: the project moves, and a step inside it still resolves relative to itself.
    let moved = project.parent().unwrap().join("moved");
    fs::rename(&project, &moved).unwrap();
    let m = s(&moved);
    let a2b = json(&[
        "project",
        "submit",
        "--step",
        &s(&moved.join("steps/s2")),
        "--wait",
    ]);
    assert_eq!(a2b["execution"]["state"], "completed");
    assert_eq!(json(&["project", "verify", "--project", &m])["valid"], true);

    // A copy taken out of the project names the three ways out, and `--project` rebinds it.
    let stray = project.parent().unwrap().join("stray");
    copy_dir(&moved.join("steps/s1"), &stray);
    let text = failure(&["project", "submit", "--step", &s(&stray)]);
    for word in ["rebind", "fetch", "materialize"] {
        assert!(text.contains(word), "{text}");
    }
    let rebound = json(&[
        "project",
        "submit",
        "--step",
        &s(&stray),
        "--project",
        &m,
        "--wait",
    ]);
    assert_eq!(rebound["execution"]["state"], "completed");
    assert!(files_under(&stray.parent().unwrap().join("output")).len() <= 1);
    let _ = fs::remove_dir_all(project.parent().unwrap());
}

#[test]
fn record_attempt_ingests_a_standalone_bundle_and_the_committed_store_opens() {
    let dir = scratch("ingest");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "ingest"]);
    let attempt = json(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--bundle",
        GOLDEN,
        "--name",
        "golden",
    ]);
    assert!(attempt["attempt_id"]
        .as_str()
        .unwrap()
        .starts_with("import-"));
    assert_eq!(attempt["execution"]["state"], "completed");
    assert_eq!(attempt["run_id"], format!("run-{}", golden_bundle_id()));
    assert!(attempt.get("job").is_none());
    let analysis = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        attempt["analysis_id"].as_str().unwrap(),
    ]);
    let revision = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        analysis["model"].as_str().unwrap(),
    ]);
    assert_eq!(revision["derivation"]["kind"], "imported_from");
    assert_eq!(
        revision["derivation"]["adapter"],
        "mantra.run-bundle/v1alpha1"
    );
    assert_eq!(revision["capture"], "unknown");
    let shown = json(&["project", "show", "--project", &p, "golden", "--payloads"]);
    assert_eq!(shown["kind"], "attempt");
    // Issue #430: one shape with or without `--payloads`; only `payloads` differs.
    let bare = json(&["project", "show", "--project", &p, "golden"]);
    assert_eq!(bare["schema_version"], "mantra.project-show/v1alpha1");
    assert!(bare["payloads"].is_null());
    assert!(shown["payloads"].is_array());
    for key in ["schema_version", "kind", "id", "manifest"] {
        assert_eq!(bare[key], shown[key], "{key}");
    }
    assert_eq!(
        bare["id"], bare["manifest"]["attempt_id"],
        "a ref resolves to its id"
    );
    // A tampered bundle is refused with the verifier's words.
    let tampered = dir.join("tampered");
    copy_dir(&root().join(GOLDEN), &tampered);
    fs::write(tampered.join("estimates.json"), b"{}").unwrap();
    let text = failure(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--bundle",
        &s(&tampered),
    ]);
    assert!(text.contains("does not verify"), "{text}");
    assert_eq!(
        json(&["project", "ls", "--project", &p, "--kind", "attempts"])["attempts"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // The committed store fixture lists, shows and verifies.
    let listing = json(&["project", "ls", "--project", STORE_FIXTURE]);
    assert_eq!(
        listing["project"]["project_id"],
        "proj-20261017-120000-1a2b"
    );
    // One revision per model file (issue #477).
    assert_eq!(listing["revisions"].as_array().unwrap().len(), 5);
    assert_eq!(
        manifest(&["project", "show", "--project", STORE_FIXTURE, "base"])["derivation"]["kind"],
        "created"
    );
    assert_eq!(
        json(&["project", "verify", "--project", STORE_FIXTURE])["valid"],
        true
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #430 item 2: `project artifact` writes a run's artifact by kind, checked against its
/// digest, from a run id, an attempt id or a ref; every other case is refused by name.
#[test]
fn project_artifact_writes_a_runs_artifact_by_kind_checked_against_its_digest() {
    let dir = scratch("artifact");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "artifact"]);
    let attempt = json(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--bundle",
        GOLDEN,
        "--name",
        "golden",
    ]);
    let attempt_id = attempt["attempt_id"].as_str().unwrap().to_string();
    let run_id = attempt["run_id"].as_str().unwrap().to_string();
    let estimates = fs::read(root().join(GOLDEN).join("estimates.json")).unwrap();
    let printed = |id: &str| {
        let output = mantra(&[
            "project",
            "artifact",
            "--project",
            &p,
            id,
            "--kind",
            "fit_estimates",
        ]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    };
    // The same artifact by ref, attempt id and run id; stdout is the bytes, ended by a newline.
    for id in ["golden", attempt_id.as_str(), run_id.as_str()] {
        let mut expected = estimates.clone();
        if expected.last() != Some(&b'\n') {
            expected.push(b'\n');
        }
        assert_eq!(printed(id), expected, "{id}");
    }
    // `--output` writes the exact bytes and prints nothing.
    let written = dir.join("estimates.json");
    let output = mantra(&[
        "project",
        "artifact",
        "--project",
        &p,
        "golden",
        "--kind",
        "fit_estimates",
        "--output",
        &s(&written),
    ]);
    assert!(output.status.success());
    assert!(output.stdout.is_empty());
    assert_eq!(fs::read(&written).unwrap(), estimates);

    // A kind the run does not hold lists the kinds it does.
    let text = failure(&[
        "project",
        "artifact",
        "--project",
        &p,
        "golden",
        "--kind",
        "no_such_kind",
    ]);
    assert!(
        text.contains("holds no artifact of kind `no_such_kind`")
            && text.contains("its kinds are")
            && text.contains("fit_estimates"),
        "{text}"
    );
    // A manifest that is not a run or an attempt.
    let text = failure(&[
        "project",
        "artifact",
        "--project",
        &p,
        attempt["analysis_id"].as_str().unwrap(),
        "--kind",
        "fit_estimates",
    ]);
    assert!(text.contains("not a run or an attempt"), "{text}");

    // Two artifacts of one kind: the run record edited to name the configuration's kind twice.
    let record_path = project
        .join("manifests/runs")
        .join(format!("{run_id}.json"));
    let original = fs::read(&record_path).unwrap();
    let mut record: Value = serde_json::from_slice(&original).unwrap();
    let artifacts = record["artifacts"].as_array_mut().unwrap();
    let kind = artifacts[0]["kind"].clone();
    artifacts[1]["kind"] = kind.clone();
    let mut permissions = fs::metadata(&record_path).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    fs::set_permissions(&record_path, permissions).unwrap();
    fs::write(&record_path, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
    let text = failure(&[
        "project",
        "artifact",
        "--project",
        &p,
        "golden",
        "--kind",
        kind.as_str().unwrap(),
    ]);
    assert!(text.contains("holds 2 artifacts of kind"), "{text}");
    fs::write(&record_path, &original).unwrap();

    // An object whose bytes no longer hash to its digest, then one that is gone.
    let shown = json(&["project", "show", "--project", &p, &run_id]);
    let digest = shown["manifest"]["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["kind"] == "fit_estimates")
        .unwrap()["digest"]["hex"]
        .as_str()
        .unwrap()
        .to_string();
    let object = project
        .join("objects/sha256")
        .join(&digest[..2])
        .join(&digest);
    let mut permissions = fs::metadata(&object).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    permissions.set_readonly(false);
    fs::set_permissions(&object, permissions).unwrap();
    fs::write(&object, b"{\"tampered\": true}").unwrap();
    for extra in [None, Some(dir.join("tampered.json"))] {
        let mut args = vec![
            "project".to_string(),
            "artifact".into(),
            "--project".into(),
            p.clone(),
            "golden".into(),
            "--kind".into(),
            "fit_estimates".into(),
        ];
        if let Some(path) = &extra {
            args.extend(["--output".into(), s(path)]);
        }
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let text = failure(&args);
        assert!(text.contains("does not match its digest"), "{text}");
        if let Some(path) = extra {
            assert!(!path.exists(), "nothing written for an altered artifact");
        }
    }
    fs::remove_file(&object).unwrap();
    let text = failure(&[
        "project",
        "artifact",
        "--project",
        &p,
        "golden",
        "--kind",
        "fit_estimates",
    ]);
    assert!(text.contains("is missing"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_step_that_is_not_a_bundle_writing_command_or_names_a_result_path_is_refused() {
    let project = project_with_step("refused");
    let p = s(&project);
    let text = failure(&[
        "project",
        "new-step",
        "--project",
        &p,
        "s2",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "inspect-model",
    ]);
    assert!(text.contains("writes no run bundle"), "{text}");
    let text = failure(&[
        "project",
        "new-step",
        "--project",
        &p,
        "s3",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit",
        "--",
        "--bundle",
        "elsewhere",
    ]);
    assert!(text.contains("--bundle"), "{text}");
    let text = failure(&[
        "project",
        "new-step",
        "--project",
        &p,
        "s4",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit",
        "--",
        "--no-such-flag",
    ]);
    assert!(text.contains("does not parse"), "{text}");
    let _ = fs::remove_dir_all(project.parent().unwrap());
}

#[test]
fn the_resolved_runtime_policy_is_what_each_bundle_writing_command_records() {
    let dir = scratch("policy");
    let fit = dir.join("fit");
    let flagged = dir.join("flagged");
    let uncertainty = dir.join("uncertainty");
    let cases: Vec<(Vec<String>, PathBuf)> = vec![
        (
            ["fit", MODEL, EVENTS, "--max-iterations", "1"]
                .iter()
                .map(|a| a.to_string())
                .collect(),
            fit.clone(),
        ),
        (
            [
                "fit",
                MODEL,
                EVENTS,
                "--max-iterations",
                "1",
                "--threads",
                "2",
                "--capture-failures",
                "--numerical-mode",
                "relaxed",
                "--identifiability-threshold",
                "0.02",
                "--eta-optimizer",
                "fisher-scoring",
                "--generic-ode-rtol",
                "1e-7",
            ]
            .iter()
            .map(|a| a.to_string())
            .collect(),
            flagged.clone(),
        ),
        // Issue #176: a held-out score is an `evaluate-population` step.
        (
            ["evaluate-population", MODEL, EVENTS]
                .iter()
                .map(|a| a.to_string())
                .collect(),
            dir.join("evaluation"),
        ),
        (
            [
                "evaluate-population",
                MODEL,
                EVENTS,
                "--agq-nodes",
                "3",
                "--max-quadrature-points",
                "500",
                "--capture-failures",
                "--identifiability-threshold",
                "0.02",
            ]
            .iter()
            .map(|a| a.to_string())
            .collect(),
            dir.join("evaluation-agq"),
        ),
    ];
    for (args, bundle) in &cases {
        let mut argv: Vec<String> = vec!["mantra".into()];
        argv.extend(args.iter().cloned());
        argv.push("--bundle".into());
        argv.push(s(bundle));
        let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .args(&argv[1..])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let recorded = fs::read(bundle.join("runtime-policy.json")).unwrap();
        let cli = Cli::try_parse_from(&argv).unwrap();
        let resolved = runtime_policy_of(&cli).unwrap().expect("a policy");
        assert_eq!(
            serde_json::to_vec_pretty(&resolved).unwrap(),
            recorded,
            "{args:?}"
        );
    }
    // `uncertainty` reads the fit's estimates; its policy is the same construction.
    let argv: Vec<String> = [
        "mantra",
        "uncertainty",
        MODEL,
        EVENTS,
        "--fit-result",
        &s(&fit.join("estimates.json")),
        "--threads",
        "1",
        "--capture-failures",
        "--bundle",
        &s(&uncertainty),
    ]
    .iter()
    .map(|a| a.to_string())
    .collect();
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(&argv[1..])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let recorded = fs::read(uncertainty.join("runtime-policy.json")).unwrap();
    let resolved = runtime_policy_of(&Cli::try_parse_from(&argv).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(serde_json::to_vec_pretty(&resolved).unwrap(), recorded);
    // A command that records no policy says so.
    let cli = Cli::try_parse_from(["mantra", "inspect-model", MODEL]).unwrap();
    assert!(runtime_policy_of(&cli).unwrap().is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn data_is_registered_with_its_binding_models_derive_by_name_and_steps_carry_requests() {
    let dir = scratch("requests");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "requests"]);
    let base = json(&[
        "project",
        "add-model",
        "--project",
        &p,
        MODEL,
        "--name",
        "base",
    ]);
    let child = json(&[
        "project",
        "add-model",
        "--project",
        &p,
        MODEL,
        "--from",
        "base",
        "--note",
        "the same bytes again",
    ]);
    assert_eq!(child["derivation"]["kind"], "transformed_from");
    assert_eq!(child["derivation"]["source"], base["revision_id"]);
    assert_eq!(child["capture"], "asserted");
    let data = json(&[
        "project",
        "add-data",
        "--project",
        &p,
        "fixtures/one_compartment_oral.events.json",
        "--source",
        "fixtures/one_compartment_oral.csv",
        "--binding",
        "fixtures/one_compartment_oral.binding.json",
        "--report",
        "validation/events/oral.binding-report.json",
        "--name",
        "oral",
    ]);
    assert!(data["data"]["derived_from"]["source"]
        .as_str()
        .unwrap()
        .starts_with("data:"));
    let listing = json(&["project", "ls", "--project", &p, "--kind", "data"]);
    assert_eq!(listing["data"].as_array().unwrap().len(), 4);
    assert!(listing.get("revisions").is_none());
    let text = failure(&["project", "ls", "--project", &p, "--kind", "things"]);
    assert!(text.contains("--kind is one of"), "{text}");
    // A step whose analysis passes a held request, submitted under a user jobs root.
    json(&[
        "project",
        "add-data",
        "--project",
        &p,
        EVENTS,
        "--name",
        "trial",
    ]);
    let step = json(&[
        "project",
        "new-step",
        "--project",
        &p,
        "held",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit",
        "--request",
        "held_request=validation/basic/fixtures/simple_initial.held-request.json",
        "--",
        "--max-iterations",
        "1",
    ]);
    assert!(Path::new(step["step"].as_str().unwrap())
        .join("source/simple_initial.held-request.json")
        .is_file());
    let text = failure(&[
        "project",
        "new-step",
        "--project",
        &p,
        "bad",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit",
        "--request",
        "held_request",
    ]);
    assert!(text.contains("ROLE=PATH"), "{text}");
    let jobs = dir.join("user-jobs");
    let attempt = json(&[
        "project",
        "submit",
        "--step",
        &s(&project.join("steps/held")),
        "--jobs-root",
        &s(&jobs),
        "--wait",
    ]);
    assert_eq!(attempt["job"]["jobs_root"], "user");
    assert_eq!(attempt["execution"]["state"], "completed");
    let analysis = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        attempt["analysis_id"].as_str().unwrap(),
    ]);
    assert!(analysis["requests"]["held_request"].is_object());
    let request: Value = serde_json::from_slice(
        &fs::read(
            jobs.join(attempt["attempt_id"].as_str().unwrap())
                .join("request.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert!(request["argv"]
        .as_array()
        .unwrap()
        .iter()
        .any(|a| a == "--held-request"));
    let again = json(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--job",
        &s(&jobs.join(attempt["attempt_id"].as_str().unwrap())),
        "--name",
        "held-run",
    ]);
    assert_eq!(again["job"]["jobs_root"], "user");
    // Showing a run with its payload states, and materializing by run id.
    let run_id = attempt["run_id"].as_str().unwrap();
    let shown = json(&["project", "show", "--project", &p, run_id, "--payloads"]);
    assert_eq!(shown["kind"], "run");
    let states = shown["payloads"].as_array().unwrap();
    assert!(
        states.len() >= 4 && states.iter().all(|p| p["state"]["state"] == "present"),
        "{states:?}"
    );
    let out = dir.join("by-run-id");
    json(&[
        "project",
        "materialize",
        "--project",
        &p,
        run_id,
        "--bundle",
        &s(&out),
    ]);
    assert!(out.join("manifest.json").is_file());
    let text = failure(&[
        "project",
        "materialize",
        "--project",
        &p,
        run_id,
        "--bundle",
        &s(&out),
    ]);
    assert!(text.contains("exists"), "{text}");
    let text = failure(&["project", "show", "--project", &p, "nobody"]);
    assert!(text.contains("no ref nobody"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_runtime_policy_resolves_for_every_bundle_writing_command_from_its_flags_alone() {
    let resolve = |args: &[&str]| {
        let mut argv = vec!["mantra"];
        argv.extend_from_slice(args);
        runtime_policy_of(&Cli::try_parse_from(argv).unwrap()).unwrap()
    };
    let simulate = resolve(&[
        "simulate",
        MODEL,
        EVENTS,
        "--threads",
        "3",
        "--capture-failures",
    ])
    .unwrap();
    assert_eq!(simulate.num_threads, Some(3));
    assert!(simulate.capture_subject_failures);
    let sir = resolve(&[
        "sir",
        MODEL,
        EVENTS,
        "--fit-result",
        "x.json",
        "--threads",
        "2",
    ])
    .unwrap();
    assert_eq!(sir.num_threads, Some(2));
    let classify = resolve(&["classify", MODEL, EVENTS, "--capture-failures"]).unwrap();
    assert!(classify.capture_subject_failures && classify.num_threads.is_none());
    let design = resolve(&["design-sampling", MODEL, EVENTS, "r.json", "--threads", "4"]).unwrap();
    assert_eq!(design.num_threads, Some(4));
    let explore = resolve(&["explore", MODEL, EVENTS, "r.json"]).unwrap();
    assert!(explore.num_threads.is_none());
    let fit = resolve(&[
        "fit",
        MODEL,
        EVENTS,
        "--lanes",
        "2",
        "--no-retry-captured-subjects",
        "--rtr-curvature",
        "adaptive",
        "--unidentifiable-eta-policy",
        "strict-error",
        "--generic-ode-backend",
        "integrator",
    ])
    .unwrap();
    assert_eq!(fit.lanes, Some(2));
    assert!(!fit.retry_captured_subjects);
    let screening = resolve(&[
        "screen-models",
        MODEL,
        EVENTS,
        "--request",
        "r.json",
        "--threads",
        "2",
        "--numerical-mode",
        "relaxed",
    ])
    .unwrap();
    assert_eq!(screening.num_threads, Some(2));
    assert_eq!(
        screening.execution.numerical_mode,
        mantra_api::types::NumericalMode::Relaxed
    );
    assert!(resolve(&["units", "mg"]).is_none());
    assert!(resolve(&["verify-bundle", "x"]).is_none());
}

#[test]
fn a_submission_without_wait_prints_the_receipt_and_the_supervisor_records_the_attempt() {
    // Issue #289: the step's `source` directory itself is accepted, the receipt comes back at
    // once with the job directory, and the attempt is in the store once the job has ended,
    // written by the supervisor's registrar with no further command.
    let project = project_with_step("receipt");
    let p = s(&project);
    let receipt = json(&[
        "project",
        "submit",
        "--step",
        &s(&project.join("steps/s1/source")),
    ]);
    assert_eq!(receipt["schema_version"], "mantra.step-receipt/v1alpha1");
    let attempt_id = receipt["attempt_id"].as_str().unwrap().to_string();
    let job_dir = receipt["job_dir"].as_str().unwrap().to_string();
    assert!(attempt_id.starts_with("fit-"), "{attempt_id}");
    assert!(Path::new(&job_dir).join("request.json").is_file());
    let ended = json(&["job", "attach", &job_dir]);
    assert!(
        matches!(ended["state"].as_str(), Some("completed" | "partial")),
        "{ended}"
    );
    // The registrar ran in the supervisor: the attempt is there before anyone asked for it.
    let started = std::time::Instant::now();
    let attempt = loop {
        let shown = mantra(&["project", "show", "--project", &p, &attempt_id]);
        if shown.status.success() {
            break serde_json::from_slice::<Value>(&shown.stdout).unwrap()["manifest"].clone();
        }
        assert!(
            started.elapsed() < std::time::Duration::from_secs(20),
            "no attempt recorded: {}",
            String::from_utf8_lossy(&shown.stderr)
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    assert_eq!(attempt["attempt_id"], attempt_id);
    assert_eq!(attempt["execution"]["state"], ended["state"]);
    assert!(attempt["run_id"]
        .as_str()
        .is_some_and(|r| r == format!("run-{attempt_id}")));
    let _ = fs::remove_dir_all(project.parent().unwrap());
}

#[test]
fn a_step_passes_its_request_role_as_the_positional_request_of_explore() {
    let dir = scratch("explore-step");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "explore-step"]);
    json(&[
        "project",
        "add-model",
        "--project",
        &p,
        "fixtures/one_compartment_oral.model.json",
        "--name",
        "base",
    ]);
    json(&[
        "project",
        "add-data",
        "--project",
        &p,
        "fixtures/one_compartment_oral.events.json",
        "--name",
        "trial",
    ]);
    json(&[
        "project",
        "new-step",
        "--project",
        &p,
        "surface",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "explore",
        "--request",
        "request=validation/explore/fixtures/cl_held.request.json",
    ]);
    let attempt = submit(&project, "surface");
    assert_eq!(attempt["execution"]["state"], "completed", "{attempt}");
    let run = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        attempt["run_id"].as_str().unwrap(),
    ]);
    let artifacts: Vec<&str> = run["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["name"].as_str().unwrap())
        .collect();
    assert_eq!(artifacts, ["request", "report", "points"]);
    let analysis = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        attempt["analysis_id"].as_str().unwrap(),
    ]);
    // The request the command read is the one the step holds, recorded under the same role.
    let request = &analysis["requests"]["request"]["digest"];
    let held = run["artifacts"][0]["digest"].clone();
    assert_eq!(request["hex"], held["hex"]);
    let _ = fs::remove_dir_all(project.parent().unwrap());
}

fn mantra_with_env(args: &[&str], var: &str, value: Option<&str>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
    command.current_dir(root()).args(args);
    match value {
        Some(value) => command.env(var, value),
        None => command.env_remove(var),
    };
    command.output().unwrap()
}

#[test]
fn a_step_in_a_managers_own_tree_resolves_by_relative_path_or_by_variable_after_a_plain_copy() {
    // The issue's layout: the project and the manager's steps side by side in a study folder.
    let study = scratch("manager-tree");
    let project = study.join("shared-mantra");
    let steps = study.join("manager-steps");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "manager-tree"]);
    json(&[
        "project",
        "add-model",
        "--project",
        &p,
        MODEL,
        "--name",
        "base",
    ]);
    json(&[
        "project",
        "add-data",
        "--project",
        &p,
        EVENTS,
        "--name",
        "trial",
    ]);
    let created = json(&[
        "project",
        "new-step",
        "--project",
        &p,
        "step-001",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit",
        "--dir",
        &s(&steps),
        "--",
        "--max-iterations",
        "1",
    ]);
    assert_eq!(
        created["descriptor"]["resolver"]["path"], "../../../shared-mantra",
        "{created}"
    );
    assert!(!project.join("steps/step-001").exists());
    // An ordinary copy beside it, edited, and both submitted without naming the project.
    copy_dir(&steps.join("step-001"), &steps.join("step-002"));
    edit_model(&steps.join("step-002/source/model.json"), 1.5);
    let first = json(&[
        "project",
        "submit",
        "--step",
        &s(&steps.join("step-001")),
        "--wait",
    ]);
    let second = json(&[
        "project",
        "submit",
        "--step",
        &s(&steps.join("step-002")),
        "--wait",
        "--manager",
        "study-tracker",
        "--manager-step",
        "step-002",
        "--manager-job",
        "run-7",
    ]);
    assert_ne!(first["attempt_id"], second["attempt_id"]);
    // The manager's ids for the copy are the ones its submission was given, kept on the
    // attempt and the receipt; the first submission was given none.
    assert_eq!(
        second["external"],
        serde_json::json!({"manager": "study-tracker", "step_id": "step-002", "job_id": "run-7"})
    );
    assert!(first.get("external").is_none(), "{first}");
    let receipt: Value = serde_json::from_slice(
        &fs::read(steps.join("step-002/output").join(format!(
            "receipt-{}.json",
            second["attempt_id"].as_str().unwrap()
        )))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(receipt["external"], second["external"]);
    assert_ne!(first["analysis_id"], second["analysis_id"]);
    assert!(steps
        .join("step-002/output")
        .join(format!(
            "receipt-{}.json",
            second["attempt_id"].as_str().unwrap()
        ))
        .is_file());

    // A step bound by a variable moves anywhere: unset, it names the three ways out; set, it
    // submits to the same project.
    json(&[
        "project",
        "new-step",
        "--project",
        &p,
        "by-variable",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit",
        "--dir",
        &s(&steps),
        "--resolver",
        "env:MANTRA_TEST_STUDY_PROJECT",
        "--",
        "--max-iterations",
        "1",
    ]);
    let elsewhere = scratch("manager-tree-elsewhere").join("moved");
    copy_dir(&steps.join("by-variable"), &elsewhere);
    let submit = ["project", "submit", "--step", &s(&elsewhere), "--wait"];
    let unset = mantra_with_env(&submit, "MANTRA_TEST_STUDY_PROJECT", None);
    assert!(!unset.status.success());
    let message = String::from_utf8_lossy(&unset.stderr);
    assert!(
        message.contains("MANTRA_TEST_STUDY_PROJECT (unset)") && message.contains("rebind"),
        "{message}"
    );
    let set = mantra_with_env(&submit, "MANTRA_TEST_STUDY_PROJECT", Some(&p));
    assert!(
        set.status.success(),
        "{}",
        String::from_utf8_lossy(&set.stderr)
    );
    let attempt: Value = serde_json::from_slice(&set.stdout).unwrap();
    assert_eq!(attempt["execution"]["state"], "completed");

    assert!(failure(&[
        "project",
        "new-step",
        "--project",
        &p,
        "bad",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit",
        "--resolver",
        "configured:site",
    ])
    .contains("--resolver is `relative` or `env:VAR`"));
    let _ = fs::remove_dir_all(&study);
    let _ = fs::remove_dir_all(elsewhere.parent().unwrap());
}

/// Issue #305: a `fit-pipeline` step submitted to a project runs each stage as an attempt of its
/// own, under a detached driver job, and the stage that starts from another is fitted on a
/// revision `initialized_from` that stage's attempt.
#[test]
fn a_fit_pipeline_step_runs_each_stage_as_an_attempt_linked_by_initialized_from() {
    let dir = scratch("pipeline-step");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "pipeline"]);
    json(&[
        "project",
        "add-model",
        "--project",
        &p,
        "validation/first_order_gaussian/fixtures/oral_combined.model.json",
        "--name",
        "base",
    ]);
    json(&[
        "project",
        "add-data",
        "--project",
        &p,
        "validation/first_order_gaussian/fixtures/oral.events.json",
        "--name",
        "trial",
    ]);
    json(&[
        "project",
        "new-step",
        "--project",
        &p,
        "staged",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit-pipeline",
        "--request",
        "request=crates/mantra-cli/tests/fixtures/first_order_then_laplace.pipeline.json",
    ]);
    let run = submit(&project, "staged");
    assert_eq!(
        run["schema_version"],
        "mantra.project-pipeline-run/v1alpha1"
    );
    assert_eq!(run["authoritative_stage"], "laplace", "{run:#}");
    let stages = run["stages"].as_array().unwrap();
    assert_eq!(stages.len(), 2);
    let fo_attempt = stages[0]["attempt_id"].as_str().unwrap();
    assert!(stages[0]["initialized_from"].is_null());
    assert_eq!(stages[1]["initialized_from"], fo_attempt);
    // The Laplace stage's revision records the transfer from the first-order attempt.
    let revision = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        stages[1]["revision_id"].as_str().unwrap(),
    ]);
    let derivation = &revision["derivation"];
    assert_eq!(derivation["kind"], "initialized_from", "{revision:#}");
    assert_eq!(derivation["attempt"], fo_attempt);
    assert_eq!(
        derivation["transfer"]["source_status"]["objective"],
        "FirstOrderGaussianContinuous"
    );
}

/// Issue #315: a group-level plan's pipeline runs each structured stage as an attempt linked by
/// `initialized_from`, each attempt's estimates read by their `latent_structure` tag: the second
/// stage starts from the first, unconverged under its continuation policy, and is authoritative.
#[test]
fn a_structured_fit_pipeline_runs_each_stage_as_a_linked_attempt() {
    let dir = scratch("pipeline-structured");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "pipeline"]);
    json(&[
        "project",
        "add-model",
        "--project",
        &p,
        "fixtures/one_compartment_iv_bolus_group_only.model.json",
        "--name",
        "base",
    ]);
    json(&[
        "project",
        "add-data",
        "--project",
        &p,
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        "--name",
        "sites",
    ]);
    json(&[
        "project",
        "new-step",
        "--project",
        &p,
        "staged",
        "--revision",
        "base",
        "--view",
        "sites",
        "--command",
        "fit-pipeline",
        "--request",
        "request=crates/mantra-cli/tests/fixtures/structured_short_then_laplace.pipeline.json",
    ]);
    // Issue #430: without `--wait`, a versioned receipt naming the driver job and where its run
    // will be; the driver is followed as any job.
    let receipt = json(&[
        "project",
        "submit",
        "--step",
        &s(&project.join("steps").join("staged")),
    ]);
    assert_eq!(
        receipt["schema_version"], "mantra.pipeline-submission/v1alpha1",
        "{receipt:#}"
    );
    let job = receipt["pipeline_job"].as_str().unwrap();
    assert!(job.starts_with("project-drive-pipeline-"), "{job}");
    let attached = json(&["job", "attach", job, "--project", &p, "--timeout", "10m"]);
    assert_eq!(attached["state"], "completed", "{attached:#}");
    let run: Value =
        serde_json::from_slice(&fs::read(receipt["run_output"].as_str().unwrap()).unwrap())
            .unwrap();
    assert_eq!(run["authoritative_stage"], "laplace", "{run:#}");
    let stages = run["stages"].as_array().unwrap();
    assert_eq!(stages[0]["converged"], false, "{run:#}");
    assert_eq!(stages[1]["converged"], true, "{run:#}");
    let first = stages[0]["attempt_id"].as_str().unwrap();
    assert_eq!(stages[1]["initialized_from"], first);
    let revision = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        stages[1]["revision_id"].as_str().unwrap(),
    ]);
    let status = &revision["derivation"]["transfer"]["source_status"];
    assert_eq!(status["objective"], "LaplaceContinuous", "{revision:#}");
    assert_eq!(status["accepted_unconverged"], true, "{revision:#}");
}

/// Issue #307: an iterative two-stage stage's latent seed travels to the Laplace stage's attempt
/// as a recorded request file, and the run record says it seeded the stage.
#[test]
fn a_project_pipeline_hands_the_iterative_two_stage_modes_to_the_next_attempt() {
    let dir = scratch("pipeline-its");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "pipeline"]);
    json(&[
        "project",
        "add-model",
        "--project",
        &p,
        "validation/first_order_gaussian/fixtures/oral_combined.model.json",
        "--name",
        "base",
    ]);
    json(&[
        "project",
        "add-data",
        "--project",
        &p,
        "validation/first_order_gaussian/fixtures/oral.events.json",
        "--name",
        "trial",
    ]);
    json(&[
        "project",
        "new-step",
        "--project",
        &p,
        "staged",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit-pipeline",
        "--request",
        "request=crates/mantra-cli/tests/fixtures/iterative_two_stage_then_laplace.pipeline.json",
    ]);
    let run = submit(&project, "staged");
    assert_eq!(run["authoritative_stage"], "laplace", "{run:#}");
    let stages = run["stages"].as_array().unwrap();
    assert!(stages[0]["latent_seed"].is_null());
    assert_eq!(stages[1]["latent_seed"], "seeded from stage its", "{run:#}");
    assert_eq!(stages[1]["initialized_from"], stages[0]["attempt_id"]);
}
