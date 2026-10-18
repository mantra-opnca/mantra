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
        let view = json(&["project", "show", "--project", &p, "trial"]);
        view["effective"]["digest"]["hex"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let run = json(&[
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
    let base = json(&["project", "show", "--project", &p, "base"])["revision_id"]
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
    let analysis_1b = json(&[
        "project",
        "show",
        "--project",
        &p,
        a1b["analysis_id"].as_str().unwrap(),
    ]);
    let rev_1b = analysis_1b["model"].as_str().unwrap().to_string();
    let revision_1b = json(&["project", "show", "--project", &p, &rev_1b]);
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
    let analysis_3 = json(&[
        "project",
        "show",
        "--project",
        &p,
        a3["analysis_id"].as_str().unwrap(),
    ]);
    let revision_3 = json(&[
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
    let analysis_4 = json(&[
        "project",
        "show",
        "--project",
        &p,
        a4["analysis_id"].as_str().unwrap(),
    ]);
    let revision_4 = json(&[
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
            .args(["project", "submit", "--step", &s(&steps.join(step))])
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
    let a2b = json(&["project", "submit", "--step", &s(&moved.join("steps/s2"))]);
    assert_eq!(a2b["execution"]["state"], "completed");
    assert_eq!(json(&["project", "verify", "--project", &m])["valid"], true);

    // A copy taken out of the project names the three ways out, and `--project` rebinds it.
    let stray = project.parent().unwrap().join("stray");
    copy_dir(&moved.join("steps/s1"), &stray);
    let text = failure(&["project", "submit", "--step", &s(&stray)]);
    for word in ["rebind", "fetch", "materialize"] {
        assert!(text.contains(word), "{text}");
    }
    let rebound = json(&["project", "submit", "--step", &s(&stray), "--project", &m]);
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
    assert_eq!(attempt["run_id"], "run-run-20261016045547");
    assert!(attempt.get("job").is_none());
    let analysis = json(&[
        "project",
        "show",
        "--project",
        &p,
        attempt["analysis_id"].as_str().unwrap(),
    ]);
    let revision = json(&[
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
    assert_eq!(listing["revisions"].as_array().unwrap().len(), 2);
    assert_eq!(
        json(&["project", "show", "--project", STORE_FIXTURE, "base"])["derivation"]["kind"],
        "created"
    );
    assert_eq!(
        json(&["project", "verify", "--project", STORE_FIXTURE])["valid"],
        true
    );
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
