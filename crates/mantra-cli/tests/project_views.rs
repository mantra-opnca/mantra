//! Filtered data views through the binary (issue #274): a bootstrap view recorded with
//! `project add-view`, a fit submitted on it whose dataset is derived rather than stored, and a
//! comparison across two cuts that keeps them out of one ranking.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-views-cli-{label}-{}", std::process::id()));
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
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// `project show`'s manifest, from its `mantra.project-show/v1alpha1` document (issue #430).
fn manifest(args: &[&str]) -> Value {
    let shown = json(args);
    assert_eq!(shown["schema_version"], "mantra.project-show/v1alpha1");
    assert!(shown["payloads"].is_null(), "no --payloads, no payloads");
    shown["manifest"].clone()
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn fit_on(p: &str, project: &Path, step: &str, view: &str) -> Value {
    json(&[
        "project",
        "new-step",
        "--project",
        p,
        step,
        "--revision",
        "base",
        "--view",
        view,
        "--command",
        "fit",
        "--",
        "--max-iterations",
        "1",
    ]);
    json(&[
        "project",
        "submit",
        "--step",
        &s(&project.join("steps").join(step)),
        "--wait",
    ])
}

#[test]
fn a_fit_on_a_bootstrap_view_derives_its_data_and_a_comparison_keeps_two_cuts_apart() {
    let dir = scratch("bootstrap");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "views"]);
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
    let selection = dir.join("selection.json");
    fs::write(
        &selection,
        r#"[{"op": "drop_subjects", "subjects": ["simple-01"], "reason": "protocol deviation"}]"#,
    )
    .unwrap();
    let added = json(&[
        "project",
        "add-view",
        "--project",
        &p,
        "--from",
        "trial",
        "--selection",
        &s(&selection),
        "--bootstrap-seed",
        "11",
        "--name",
        "boot-11",
    ]);
    let view = &added["view"];
    let operations = view["selection"]["operations"].as_array().unwrap();
    assert_eq!(operations[0]["op"], "drop_subjects");
    assert_eq!(operations[1]["op"], "resample");
    let draws = operations[1]["draws"].as_array().unwrap();
    // As many draws as the subjects the drop left, none of them the dropped subject.
    assert_eq!(
        draws.len() as u64,
        view["effective"]["subject_count"].as_u64().unwrap()
    );
    assert!(draws.iter().all(|d| d["source_subject"] != "simple-01"));
    // The same seed over the same base is the same view.
    let again = json(&[
        "project",
        "add-view",
        "--project",
        &p,
        "--from",
        "trial",
        "--selection",
        &s(&selection),
        "--bootstrap-seed",
        "11",
    ]);
    assert_eq!(again["view"]["view_id"], view["view_id"]);
    let digest = view["effective"]["digest"]["hex"]
        .as_str()
        .unwrap()
        .to_string();
    let object = project
        .join("objects/sha256")
        .join(&digest[..2])
        .join(&digest);
    assert!(!object.exists(), "a view's dataset is not stored");

    let boot = fit_on(&p, &project, "boot", "boot-11");
    assert_eq!(boot["execution"]["state"], "completed", "{boot}");
    let run = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        boot["run_id"].as_str().unwrap(),
    ]);
    assert_eq!(run["events"]["digest"]["hex"], digest.as_str());
    assert!(!object.exists(), "the run added no copy of the cut");
    assert!(project.join("cache/derived").join(&digest).is_file());
    let verified = json(&["project", "verify", "--project", &p, "--rederive"]);
    assert_eq!(verified["valid"], true, "{verified}");
    assert_eq!(verified["counts"]["payloads_derivable"], 1);
    // The derived dataset is a cache: evicted, it is derived again for the next reader.
    fs::remove_dir_all(project.join("cache")).unwrap();
    let bundle = dir.join("boot.bundle");
    json(&[
        "project",
        "materialize",
        "--project",
        &p,
        run["run_id"].as_str().unwrap(),
        "--bundle",
        &s(&bundle),
    ]);
    assert_eq!(json(&["verify-bundle", &s(&bundle)])["valid"], true);

    // Two cuts of one dataset are not one ranking.
    let whole = fit_on(&p, &project, "whole", "trial");
    let comparison = json(&[
        "project",
        "compare",
        "--project",
        &p,
        whole["attempt_id"].as_str().unwrap(),
        boot["attempt_id"].as_str().unwrap(),
    ]);
    let cut = comparison["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["rule"] == "data_cut")
        .unwrap()
        .clone();
    assert_eq!(cut["holds"], false, "{cut}");
    assert_eq!(
        comparison["ranking"]["verdict"], "incompatible",
        "{comparison}"
    );
    let _ = fs::remove_dir_all(&dir);
}
