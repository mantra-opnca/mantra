//! `mantra project gc | set-ref | remove-ref` (issue #274; `docs/project-contract.md` section 18)
//! through the binary, on a copy of the committed store with one more attempt ingested unnamed:
//! the dry run writes nothing, a name keeps the run and removing it releases it, the applied
//! collection removes only that run's own output, verification reports it as collected and
//! materialization refuses by that word.

use mantra_api::project::fixtures::{rewrite_bundle, tree_files, GOLDEN_BUNDLE, STORE_FIXTURE};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-project-gc-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::write(&target, fs::read(entry.path()).unwrap()).unwrap();
        }
    }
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

fn failure(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn strings(value: &Value) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn a_named_run_is_kept_an_unnamed_one_is_collected_and_reported_as_collected() {
    let dir = scratch("cli");
    let store = dir.join("store");
    copy_dir(&root().join(STORE_FIXTURE), &store);
    let project = store.display().to_string();
    let bundle = dir.join("extra");
    let shift = |estimates: &mut Value| {
        estimates["objective"] = serde_json::json!(estimates["objective"].as_f64().unwrap() + 0.5);
    };
    rewrite_bundle(
        &root().join(GOLDEN_BUNDLE),
        &bundle,
        "run-20261019120000",
        &[("estimates.json", &shift)],
    )
    .unwrap();
    let attempt = json(&[
        "project",
        "record-attempt",
        "--project",
        &project,
        "--bundle",
        &bundle.display().to_string(),
    ]);
    let attempt_id = attempt["attempt_id"].as_str().unwrap().to_string();
    let run_id = attempt["run_id"].as_str().unwrap().to_string();

    // A dry run by default: nothing written, the unnamed run listed with its one own output.
    let before = tree_files(&store).unwrap();
    let plan = json(&["project", "gc", "--project", &project]);
    assert_eq!(tree_files(&store).unwrap(), before);
    assert_eq!(plan["schema_version"], "mantra.project-gc/v1alpha1");
    assert_eq!(plan["applied"], false);
    assert_eq!(strings(&plan["unreached_runs"]), vec![run_id.clone()]);
    let outputs = plan["run_outputs"].as_array().unwrap();
    assert_eq!(outputs.len(), 1);
    let collected_hex = outputs[0]["digest"]["hex"].as_str().unwrap().to_string();

    // A name is a pin, under the compare-and-swap; removing it releases the run.
    let generation = json(&[
        "project",
        "set-ref",
        "--project",
        &project,
        "keep",
        &attempt_id,
    ])["generation"]
        .as_u64()
        .unwrap();
    let kept = json(&["project", "gc", "--project", &project]);
    assert!(strings(&kept["unreached_runs"]).is_empty());
    let stale = failure(&[
        "project",
        "remove-ref",
        "--project",
        &project,
        "keep",
        "--expect-generation",
        &(generation - 1).to_string(),
    ]);
    assert!(stale.contains("moved from generation"), "{stale}");
    json(&[
        "project",
        "remove-ref",
        "--project",
        &project,
        "keep",
        "--expect-generation",
        &generation.to_string(),
    ]);
    assert!(
        failure(&["project", "remove-ref", "--project", &project, "keep"]).contains("no ref keep")
    );

    let applied = json(&["project", "gc", "--project", &project, "--apply"]);
    assert_eq!(applied["applied"], true);
    assert!(applied["recorded_at"].is_string());
    let verification = json(&["project", "verify", "--project", &project]);
    assert_eq!(verification["valid"], true);
    assert_eq!(verification["counts"]["payloads_collected"], 1);
    let collected = verification["payloads"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["digest"]["hex"] == collected_hex.as_str())
        .unwrap();
    assert_eq!(collected["state"], "collected");
    assert_eq!(strings(&collected["runs"]), vec![run_id.clone()]);
    let refused = failure(&[
        "project",
        "materialize",
        "--project",
        &project,
        "--bundle",
        &dir.join("bundle").display().to_string(),
        &run_id,
    ]);
    assert!(refused.contains("is collected"), "{refused}");
    // The named golden run is untouched and still materializes.
    json(&[
        "project",
        "materialize",
        "--project",
        &project,
        "--bundle",
        &dir.join("golden").display().to_string(),
        "golden",
    ]);
}
