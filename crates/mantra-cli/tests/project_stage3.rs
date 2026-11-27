//! The worked example's commands (issue #274, the last Stage 2 item) through the binary:
//! `mantra project transform | compose | transfer | extract | lineage | stale`, `add-model
//! --imported-from` and `add-data --corrects`, a failed fit attempt that keeps its reason, and a
//! stochastic simulation run as a project step. The whole example is
//! `validation/scripts/project_example.py`; this holds each command to its contract.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const COMPOSITION: &str = "validation/model_composition/fixtures";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-project-stage3-{label}-{}",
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

fn refusal(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn manifests(project: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            if entry.path().is_dir() {
                walk(&entry.path(), out);
            } else {
                out.push(entry.path());
            }
        }
    }
    let mut out = Vec::new();
    walk(&project.join("manifests"), &mut out);
    out.sort();
    out
}

/// Submits and waits; the attempt is printed whatever its state, and the exit status is a
/// failure unless it completed or was partial.
fn submit(project: &Path, step: &str) -> Value {
    let output = mantra(&[
        "project",
        "submit",
        "--step",
        &s(&project.join("steps").join(step)),
        "--wait",
    ]);
    let attempt: Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&output.stderr)));
    let ended_well = matches!(
        attempt["execution"]["state"].as_str(),
        Some("completed" | "partial")
    );
    assert_eq!(output.status.success(), ended_well, "{attempt}");
    attempt
}

#[test]
fn the_example_commands_record_what_they_did_through_the_binary() {
    let dir = scratch("commands");
    let project = dir.join("project");
    let p = s(&project);
    json_of(&["project", "init", &p, "--name", "stage3"]);
    json_of(&[
        "project",
        "add-model",
        "--project",
        &p,
        MODEL,
        "--name",
        "base",
    ]);
    let data = json_of(&[
        "project",
        "add-data",
        "--project",
        &p,
        EVENTS,
        "--name",
        "trial",
    ]);

    // A transform: recorded with its operation and diff; a no-op is refused and writes nothing.
    let before = manifests(&project);
    let error = refusal(&[
        "project",
        "transform",
        "--project",
        &p,
        "base",
        "--op",
        r#"{"kind": "set_initial", "parameter": "CL", "value": 4.2}"#,
    ]);
    assert!(error.contains("change nothing"), "{error}");
    assert_eq!(manifests(&project), before);
    let two = json_of(&[
        "project",
        "transform",
        "--project",
        &p,
        "base",
        "--op",
        &json!({"kind": "add_peripheral",
                "clearance": {"id": "Q", "value": 2.0, "unit": "L/h", "domain": "positive"},
                "volume": {"id": "VP", "value": 40.0, "unit": "L", "domain": "positive"}})
        .to_string(),
        "--note",
        "a peripheral compartment",
        "--name",
        "two",
    ]);
    assert_eq!(two["derivation"]["kind"], "transformed_from");
    assert_eq!(two["derivation"]["operations"][0]["kind"], "add_peripheral");
    assert_eq!(two["capture"], "recorded");
    assert!(!two["derivation"]["diff"]["changes"]
        .as_array()
        .unwrap()
        .is_empty());

    // Extract writes the revision's exact bytes.
    let out = dir.join("two.json");
    let extracted = json_of(&[
        "project",
        "extract",
        "--project",
        &p,
        "two",
        "--model-file",
        &s(&out),
    ]);
    let hex = extracted["model"]["digest"]["hex"].as_str().unwrap();
    assert_eq!(
        fs::read(&out).unwrap(),
        fs::read(project.join("objects/sha256").join(&hex[..2]).join(hex)).unwrap()
    );

    // A fit, a warm start from it, and a failed attempt that keeps its reason.
    json_of(&[
        "project",
        "new-step",
        "--project",
        &p,
        "fit-base",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit",
        "--",
        "--max-iterations",
        "3",
    ]);
    let fit = submit(&project, "fit-base");
    let fit_id = fit["attempt_id"].as_str().unwrap();
    let warm = json_of(&[
        "project",
        "transfer",
        "--project",
        &p,
        "--from-attempt",
        fit_id,
        "--to",
        "two",
        "--allow-unconverged",
        "--name",
        "two-warm",
    ]);
    assert_eq!(warm["derivation"]["kind"], "initialized_from");
    assert_eq!(warm["derivation"]["base"], two["revision_id"]);
    assert_eq!(
        warm["derivation"]["transfer"]["kept_declared"],
        json!(["Q", "VP"])
    );
    let refused = refusal(&[
        "project",
        "transfer",
        "--project",
        &p,
        "--from-attempt",
        fit_id,
        "--to",
        "two",
        "--unmatched",
        "refuse",
        "--allow-unconverged",
    ]);
    assert!(refused.contains("Q, VP"), "{refused}");
    json_of(&[
        "project",
        "transform",
        "--project",
        &p,
        "base",
        "--op",
        &json!({"kind": "add_covariate_effect", "individual_parameter": "CL_i", "covariate": "WT",
                "form": "power", "reference": 70.0,
                "coefficient": {"id": "THETA_WT", "value": 0.75, "unit": "1", "domain": "real"}})
        .to_string(),
        "--name",
        "weight",
    ]);
    json_of(&[
        "project",
        "new-step",
        "--project",
        &p,
        "fit-weight",
        "--revision",
        "weight",
        "--view",
        "trial",
        "--command",
        "fit",
    ]);
    let failed = submit(&project, "fit-weight");
    assert_eq!(failed["execution"]["state"], "failed");
    let reason = failed["failure"].as_str().unwrap();
    assert!(reason.contains("covariate 'WT'"), "{reason}");
    // A reader registering after the supervisor takes the attempt it recorded (issue #358).
    let job = project
        .join("jobs")
        .join(failed["attempt_id"].as_str().unwrap());
    let again = json_of(&[
        "project",
        "record-attempt",
        "--project",
        &p,
        "--job",
        &s(&job),
    ]);
    assert_eq!(again, failed);

    // A stochastic simulation is a project result.
    json_of(&[
        "project",
        "new-step",
        "--project",
        &p,
        "simulate",
        "--revision",
        "two-warm",
        "--view",
        "trial",
        "--command",
        "simulate",
        "--",
        "--seed",
        "3",
    ]);
    let simulated = submit(&project, "simulate");
    assert_eq!(simulated["execution"]["state"], "completed", "{simulated}");
    assert!(simulated["run_id"].is_string());

    // A correction: the fit analyses on the earlier cut need recomputation; nothing is removed.
    let mut corrected: Value =
        serde_json::from_slice(&fs::read(root().join(EVENTS)).unwrap()).unwrap();
    let record = corrected["records"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["kind"] == "observation")
        .unwrap();
    record["value"] = json!(record["value"].as_f64().unwrap() / 10.0);
    let corrected_path = dir.join("corrected.events.json");
    fs::write(
        &corrected_path,
        serde_json::to_vec_pretty(&corrected).unwrap(),
    )
    .unwrap();
    let before = manifests(&project);
    let added = json_of(&[
        "project",
        "add-data",
        "--project",
        &p,
        &s(&corrected_path),
        "--corrects",
        "trial",
        "--reason",
        "a decimal point",
        "--name",
        "trial-corrected",
    ]);
    assert_eq!(added["correction"]["supersedes"], data["view"]["view_id"]);
    let after = manifests(&project);
    assert!(before.iter().all(|m| after.contains(m)), "nothing removed");
    let stale = json_of(&["project", "stale", "--project", &p]);
    assert_eq!(stale["counts"]["requires_recomputation"], 3, "{stale}");
    let reasonless = refusal(&[
        "project",
        "add-data",
        "--project",
        &p,
        &s(&corrected_path),
        "--corrects",
        "trial",
    ]);
    assert!(reasonless.contains("--reason"), "{reasonless}");

    // An import of unknown history keeps its source; the lineage shows both ways.
    let ctl = dir.join("run5.ctl");
    fs::write(&ctl, "$PROBLEM run5\n").unwrap();
    let imported = json_of(&[
        "project",
        "add-model",
        "--project",
        &p,
        MODEL,
        "--imported-from",
        &s(&ctl),
        "--adapter",
        "hand-translation",
        "--name",
        "legacy",
    ]);
    assert_eq!(imported["derivation"]["kind"], "imported_from");
    assert_eq!(imported["capture"], "unknown");
    let lineage = json_of(&["project", "lineage", "--project", &p, "base"]);
    let relations: Vec<&str> = lineage["descendants"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["relation"].as_str().unwrap())
        .collect();
    assert!(
        relations.contains(&"transformed_from") && relations.contains(&"initialized_from_attempt")
    );
    assert!(json_of(&["project", "verify", "--project", &p])["valid"]
        .as_bool()
        .unwrap());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_composition_of_two_revisions_is_recorded_and_a_mispinned_one_refused() {
    let dir = scratch("compose");
    let project = dir.join("project");
    let p = s(&project);
    json_of(&["project", "init", &p, "--name", "compose"]);
    let pk_path = format!("{COMPOSITION}/pk_oral_concentration.model.json");
    let pd_path = format!("{COMPOSITION}/pd_effect_emax.model.json");
    let document = format!("{COMPOSITION}/pkpd_effect_emax.composition.json");
    json_of(&[
        "project",
        "add-model",
        "--project",
        &p,
        &pk_path,
        "--name",
        "pk",
    ]);
    json_of(&[
        "project",
        "add-model",
        "--project",
        &p,
        &pd_path,
        "--name",
        "pd",
    ]);
    let before = manifests(&project);
    let error = refusal(&[
        "project",
        "compose",
        "--project",
        &p,
        &document,
        "--child",
        "pk=pd",
        "--child",
        "pd=pk",
    ]);
    assert!(error.contains("does not flatten"), "{error}");
    assert_eq!(manifests(&project), before);
    let composed = json_of(&[
        "project",
        "compose",
        "--project",
        &p,
        &document,
        "--child",
        "pk=pk",
        "--child",
        "pd=pd",
        "--name",
        "pkpd",
    ]);
    assert_eq!(composed["derivation"]["kind"], "composed_from");
    assert_eq!(
        composed["derivation"]["sources"].as_array().unwrap().len(),
        2
    );
    let flattened = dir.join("monolith.json");
    let output = mantra(&[
        "compose",
        &document,
        "--child",
        &format!("pk={pk_path}"),
        "--child",
        &format!("pd={pd_path}"),
        "--output",
        &s(&flattened),
    ]);
    assert!(output.status.success());
    let extracted = dir.join("pkpd.json");
    json_of(&[
        "project",
        "extract",
        "--project",
        &p,
        "pkpd",
        "--model-file",
        &s(&extracted),
    ]);
    assert_eq!(fs::read(&extracted).unwrap(), fs::read(&flattened).unwrap());
    let _ = fs::remove_dir_all(&dir);
}
