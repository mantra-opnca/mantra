//! `mantra project compare | decide | runs | export | import` (issue #290) through the binary:
//! two fits of one step's model on one data cut, compared and decided; the run table; the
//! archive moved to a clean root, imported, verified and a run materialized into a bundle the
//! standalone verifier accepts; the restricted archive whose withheld payloads are named and
//! whose operations refuse by that name.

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
    let dir = std::env::temp_dir().join(format!(
        "mantra-project-stage2-{label}-{}",
        std::process::id()
    ));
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

fn new_step(project: &str, name: &str, max_iterations: &str) {
    json(&[
        "project",
        "new-step",
        "--project",
        project,
        name,
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit",
        "--",
        "--max-iterations",
        max_iterations,
    ]);
}

fn submit(project: &Path, step: &str) -> String {
    let attempt = json(&[
        "project",
        "submit",
        "--step",
        &s(&project.join("steps").join(step)),
        "--wait",
    ]);
    assert_eq!(attempt["execution"]["state"], "completed", "{attempt}");
    attempt["attempt_id"].as_str().unwrap().to_string()
}

#[test]
fn two_fits_are_compared_decided_tabled_exported_moved_imported_and_materialized() {
    let dir = scratch("end-to-end");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "stage2"]);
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
    new_step(&p, "one", "1");
    new_step(&p, "two", "2");
    let one = submit(&project, "one");
    let two = submit(&project, "two");

    // Compare: one data cut, one objective, one likelihood, one uncertainty definition.
    let comparison = json(&[
        "project",
        "compare",
        "--project",
        &p,
        &one,
        &two,
        "--name",
        "compared",
    ]);
    assert_eq!(comparison["schema_version"], "mantra.comparison/v1alpha1");
    assert_eq!(comparison["reference"], one.as_str());
    assert_eq!(comparison["ranking"]["verdict"], "commensurate");
    assert_eq!(comparison["uncertainty"]["verdict"], "commensurate");
    assert_eq!(comparison["counts"]["compared"], 2);
    let checks = comparison["checks"].as_array().unwrap();
    // The nine checks of issue #290 and the group LASSO's (#368).
    assert_eq!(checks.len(), 10);
    assert!(checks.iter().all(|c| c["holds"] == true), "{checks:?}");
    let differences = &comparison["subject_differences"];
    assert_eq!(differences["totals"]["subjects"], 8);
    assert_eq!(differences["totals"]["compared"], 8);
    assert_eq!(differences["objective_name"], "LaplaceContinuous");
    let results = comparison["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[1]["attempt_id"], two.as_str());
    assert!(results[1]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p["id"] == "CL" && p["standard_deviation"].is_number()));
    assert_eq!(
        results[1]["spectrum"]["operator"],
        "full observed Laplace Hessian"
    );
    let comparison_id = comparison["comparison_id"].as_str().unwrap().to_string();
    assert!(comparison_id.starts_with("cmp:"));
    // Recorded, named, listed and shown.
    let shown = manifest(&["project", "show", "--project", &p, "compared"]);
    assert_eq!(shown, comparison);
    let listing = json(&["project", "ls", "--project", &p, "--kind", "comparisons"]);
    assert_eq!(listing["comparisons"].as_array().unwrap().len(), 1);
    assert_eq!(listing["refs"]["refs"]["compared"]["kind"], "comparison");

    // Decide, with a refusal first.
    let error = failure(&[
        "project",
        "decide",
        "--project",
        &p,
        "--comparison",
        "compared",
        "--select",
        "fit-20261018-000000-0000",
        "--rationale",
        "a stranger",
    ]);
    assert!(error.contains("is not a candidate"), "{error}");
    let decision = json(&[
        "project",
        "decide",
        "--project",
        &p,
        "--comparison",
        "compared",
        "--select",
        &two,
        "--rationale",
        "the longer search on the same data cut and objective",
        "--criterion",
        "lower objective",
        "--name",
        "chosen",
    ]);
    assert_eq!(decision["schema_version"], "mantra.decision/v1alpha1");
    assert_eq!(decision["comparison"], comparison_id.as_str());
    assert_eq!(decision["outcome"]["kind"], "selected");
    assert_eq!(decision["outcome"]["attempt_id"], two.as_str());
    assert_eq!(decision["counts"]["candidates"], 2);
    assert_eq!(decision["counts"]["eligible"], 2);
    let decision_id = decision["decision_id"].as_str().unwrap().to_string();
    assert!(decision_id.starts_with("dec:"));
    let superseding = json(&[
        "project",
        "decide",
        "--project",
        &p,
        "--comparison",
        &comparison_id,
        "--indeterminate",
        "--rationale",
        "refit both under the stricter stopping rule first",
        "--supersedes",
        "chosen",
    ]);
    assert_eq!(superseding["supersedes"], decision_id.as_str());
    assert_eq!(superseding["outcome"]["kind"], "indeterminate");
    // Nothing is gone: both decisions, both attempts, both runs, and the project verifies.
    let verification = json(&["project", "verify", "--project", &p]);
    assert_eq!(verification["valid"], true, "{verification}");
    assert_eq!(verification["counts"]["decisions"], 2);
    assert_eq!(verification["counts"]["comparisons"], 1);
    assert_eq!(verification["counts"]["attempts"], 2);
    assert_eq!(verification["counts"]["runs"], 2);

    // The run table: both attempts with their objectives, the names, no time of its own.
    let table = json(&["project", "runs", "--project", &p]);
    assert_eq!(table["schema_version"], "mantra.run-table/v1alpha1");
    let rows = table["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|r| r["command"] == "fit"
        && r["result"]["objective_name"] == "LaplaceContinuous"
        && r["revision_names"] == serde_json::json!(["base"])
        && r["view_names"] == serde_json::json!(["trial"])));
    assert_eq!(table, json(&["project", "runs", "--project", &p]));

    // Export, move to a clean root, import, verify, materialize, verify the bundle.
    let archive = dir.join("archive");
    let exported = json(&[
        "project",
        "export",
        "--project",
        &p,
        "--archive",
        &s(&archive),
    ]);
    assert_eq!(
        exported["schema_version"],
        "mantra.project-archive/v1alpha1"
    );
    assert!(exported["operations_unavailable"]
        .as_array()
        .is_none_or(|ops| ops.is_empty()));
    assert!(exported["payloads"]
        .as_array()
        .unwrap()
        .iter()
        .all(|p| p["disposition"]["kind"] == "included"));
    // One copy of the dataset in the archive, as in the store.
    let events_hex = exported["payloads"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["referenced_by"].as_array().unwrap().len() >= 3)
        .count();
    assert!(events_hex >= 1);
    let clean = scratch("end-to-end-clean");
    let moved = clean.join("received");
    fs::rename(&archive, &moved).unwrap();
    let imported_dir = clean.join("project");
    let imported = json(&[
        "project",
        "import",
        "--archive",
        &s(&moved),
        "--into",
        &s(&imported_dir),
    ]);
    assert_eq!(imported["valid"], true, "{imported}");
    assert_eq!(imported["counts"]["decisions"], 2);
    let ip = s(&imported_dir);
    assert_eq!(
        manifest(&["project", "show", "--project", &ip, "chosen"]),
        decision
    );
    assert_eq!(json(&["project", "runs", "--project", &ip]), table);
    let bundle = clean.join("bundle");
    json(&[
        "project",
        "materialize",
        "--project",
        &ip,
        &two,
        "--bundle",
        &s(&bundle),
    ]);
    let verified = mantra(&["verify-bundle", &s(&bundle)]);
    assert!(
        verified.status.success(),
        "{}",
        String::from_utf8_lossy(&verified.stderr)
    );
    // The materialized bundle is the one the source project would write.
    let from_source = dir.join("bundle-from-source");
    json(&[
        "project",
        "materialize",
        "--project",
        &p,
        &two,
        "--bundle",
        &s(&from_source),
    ]);
    // Byte for byte but its recorded environment, whose absolute paths the archive withheld
    // (issue #430); the source project keeps its own.
    let read = |path: &Path| -> Value {
        serde_json::from_slice(&fs::read(path.join("manifest.json")).unwrap()).unwrap()
    };
    let (mut moved, mut source) = (read(&bundle), read(&from_source));
    let moved_arguments = moved["environment"]["cli_args"].clone();
    assert!(
        moved_arguments
            .as_array()
            .unwrap()
            .iter()
            .all(|argument| !argument.as_str().unwrap().starts_with('/')),
        "{moved_arguments}"
    );
    assert_ne!(moved_arguments, source["environment"]["cli_args"]);
    moved.as_object_mut().unwrap().remove("environment");
    source.as_object_mut().unwrap().remove("environment");
    assert_eq!(moved, source);

    // The restricted archive: data withheld, named everywhere it stops something.
    let restricted = dir.join("restricted");
    let exported = json(&[
        "project",
        "export",
        "--project",
        &p,
        "--archive",
        &s(&restricted),
        "--withhold-data",
    ]);
    let withheld: Vec<&Value> = exported["payloads"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["disposition"]["kind"] == "withheld")
        .collect();
    assert_eq!(withheld.len(), 1, "{exported}");
    let unavailable = exported["operations_unavailable"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        unavailable.contains("materialize run run-") && unavailable.contains("is withheld"),
        "{unavailable}"
    );
    assert!(unavailable.contains("compare attempt"), "{unavailable}");
    let restricted_project = clean.join("restricted");
    let output = mantra(&[
        "project",
        "import",
        "--archive",
        &s(&restricted),
        "--into",
        &s(&restricted_project),
    ]);
    assert!(
        !output.status.success(),
        "a restricted project is not whole"
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["valid"], false);
    assert_eq!(report["counts"]["payloads_withheld"], 1);
    assert!(report["counts"].get("payloads_missing").is_none());
    let rp = s(&restricted_project);
    let error = failure(&[
        "project",
        "materialize",
        "--project",
        &rp,
        &two,
        "--bundle",
        &s(&clean.join("never")),
    ]);
    assert!(error.contains("is withheld"), "{error}");
    let error = failure(&["project", "compare", "--project", &rp, &one, &two]);
    assert!(
        error.contains("cannot be compared") && error.contains("is withheld"),
        "{error}"
    );
    let rows = json(&["project", "runs", "--project", &rp]);
    assert_eq!(rows["rows"].as_array().unwrap().len(), 2);
    assert_eq!(
        manifest(&["project", "show", "--project", &rp, "compared"]),
        comparison
    );
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&clean);
}

#[test]
fn the_decide_and_export_flags_are_parsed_and_refused_by_name() {
    let dir = scratch("flags");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "flags"]);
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
    new_step(&p, "one", "1");
    let one = submit(&project, "one");
    // The golden bundle as a second attempt on the same model and data.
    let golden = json(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--bundle",
        "validation/run-bundle/golden_bundle",
        "--name",
        "golden",
    ]);
    let golden_id = golden["attempt_id"].as_str().unwrap().to_string();
    let comparison = json(&[
        "project",
        "compare",
        "--project",
        &p,
        &one,
        "golden",
        "--note",
        "flags",
    ]);
    // The golden bundle carries its own events object with the same bytes: another view of the
    // same effective data, so the cut is the same and the pair is commensurate.
    assert_eq!(
        comparison["ranking"]["verdict"], "commensurate",
        "{comparison}"
    );
    let id = comparison["comparison_id"].as_str().unwrap().to_string();
    let error = failure(&[
        "project",
        "decide",
        "--project",
        &p,
        "--comparison",
        &id,
        "--indeterminate",
        "--rationale",
        "x",
        "--exclude",
        "no-equals-sign",
    ]);
    assert!(error.contains("--exclude takes ATTEMPT=REASON"), "{error}");
    let decision = json(&[
        "project",
        "decide",
        "--project",
        &p,
        "--comparison",
        &id,
        "--indeterminate",
        "--rationale",
        "the one-iteration fit stopped short",
        "--exclude",
        "golden=an imported bundle",
        "--criterion",
        "converged",
        "--name",
        "undecided",
    ]);
    assert_eq!(decision["exclusions"][0]["attempt_id"], golden_id.as_str());
    assert_eq!(decision["counts"]["excluded"], 1);
    let listing = json(&["project", "ls", "--project", &p, "--kind", "decisions"]);
    assert_eq!(listing["decisions"].as_array().unwrap().len(), 1);
    let shown = json(&[
        "project",
        "show",
        "--project",
        &p,
        "undecided",
        "--payloads",
    ]);
    assert_eq!(shown["kind"], "decision");
    assert!(shown["payloads"].as_array().unwrap().is_empty());
    let error = failure(&["project", "ls", "--project", &p, "--kind", "nonsense"]);
    assert!(error.contains("--kind is one of"), "{error}");
    // Export with an external payload, and the malformed form.
    let error = failure(&[
        "project",
        "export",
        "--project",
        &p,
        "--archive",
        &s(&dir.join("x")),
        "--external",
        "nope",
    ]);
    assert!(error.contains("--external takes HEX=LOCATOR"), "{error}");
    let run = manifest(&[
        "project",
        "show",
        "--project",
        &p,
        golden["run_id"].as_str().unwrap(),
    ]);
    let hex = run["events"]["digest"]["hex"].as_str().unwrap().to_string();
    let exported = json(&[
        "project",
        "export",
        "--project",
        &p,
        "--archive",
        &s(&dir.join("archive")),
        "--external",
        &format!("{hex}=s3://elsewhere/events.json"),
    ]);
    let external: Vec<&Value> = exported["payloads"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|q| q["disposition"]["kind"] == "external")
        .collect();
    assert_eq!(external.len(), 1);
    assert_eq!(
        external[0]["disposition"]["locator"],
        "s3://elsewhere/events.json"
    );
    let output = mantra(&[
        "project",
        "import",
        "--archive",
        &s(&dir.join("archive")),
        "--into",
        &s(&dir.join("into")),
    ]);
    assert!(!output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["counts"]["payloads_external"], 1);
    let error = failure(&["project", "compare", "--project", &p, &one]);
    assert!(
        error.contains("required") || error.contains("candidates"),
        "{error}"
    );
    let _ = fs::remove_dir_all(&dir);
}
