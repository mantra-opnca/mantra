//! `mantra project tune` through the binary (issue #176): a dry run that names duplicate and
//! infeasible tuples and records nothing; a sweep run as project jobs whose selection is recorded
//! as a comparison and a decision; a rejected candidate rerun from its pinned inputs; a
//! selected-run export that verifies without the project; a second, fresh execution at another
//! concurrency that agrees on the scientific outcome; and an inventory frozen under another engine
//! refused as a resume.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "fixtures/tuning/population30.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-tuning-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .env("MANTRA_CLI", env!("CARGO_BIN_EXE_mantra"))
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

/// `project show`'s manifest, from its `mantra.project-show/v1alpha1` document (issue #430).
fn manifest(args: &[&str]) -> Value {
    let shown = json_of(args);
    assert_eq!(shown["schema_version"], "mantra.project-show/v1alpha1");
    assert!(shown["payloads"].is_null(), "no --payloads, no payloads");
    shown["manifest"].clone()
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

/// A project with the base model and the 30-subject population; the base revision and view.
fn project(dir: &Path) -> (PathBuf, String, String) {
    let project = dir.join("project");
    json_of(&["project", "init", &s(&project), "--name", "tuning"]);
    let revision = json_of(&["project", "add-model", MODEL, "--project", &s(&project)])
        ["revision_id"]
        .as_str()
        .unwrap()
        .to_string();
    let view = json_of(&["project", "add-data", EVENTS, "--project", &s(&project)])["view"]
        ["view_id"]
        .as_str()
        .unwrap()
        .to_string();
    (project, revision, view)
}

fn peripheral() -> Value {
    json!([{"kind": "add_peripheral",
        "clearance": {"id": "Q", "value": 2.0, "unit": "L/h", "domain": "positive"},
        "volume": {"id": "VP", "value": 20.0, "unit": "L", "domain": "positive"}}])
}

fn write_request(dir: &Path, name: &str, request: &Value) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, serde_json::to_vec_pretty(request).unwrap()).unwrap();
    path
}

#[test]
fn a_dry_run_names_duplicate_and_infeasible_tuples_and_records_nothing() {
    let dir = scratch("dry");
    let (project, revision, view) = project(&dir);
    let request = json!({
        "schema_version": "mantra.tuning-request/v1alpha1",
        "base": {"revision": revision, "view": view,
                 "analysis": {"command": "fit", "arguments": ["--max-iterations", "40"]}},
        "axes": [
            {"id": "compartments", "target": "model",
             "values": [{"id": "one"}, {"id": "two", "operations": peripheral()}]},
            {"id": "quadrature", "target": "fit.marginal_approximation", "values": [
                {"id": "laplace", "value": {"kind": "laplace_continuous"}},
                {"id": "agq1", "value": {"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": 1}},
                {"id": "agq3", "value": {"kind": "adaptive_gauss_hermite_continuous", "nodes_per_dimension": 3}}]},
            {"id": "coordinates", "target": "fit.latent_coordinates",
             "values": [{"id": "centered", "value": "centered"}, {"id": "noncentered", "value": "non-centered"}]}
        ],
        "constraints": [{"when": {"compartments": "two", "quadrature": "agq3"},
                         "reason": "three nodes only on one compartment"}],
        "max_candidates": 12,
        "selection": {"gates": {"converged": true, "completed": false,
                                "uncertainty_qualified": false, "conditional_hessian_audit_clear": false},
                      "order": [{"metric": "objective", "direction": "minimize"}],
                      "ties": {"rule": "canonical_order"}},
        "seed": 1
    });
    let path = write_request(&dir, "request.json", &request);
    let plan = json_of(&[
        "project",
        "tune",
        "--project",
        &s(&project),
        "--request",
        &s(&path),
        "--dry-run",
    ]);
    assert_eq!(plan["recorded"], false);
    assert_eq!(
        plan["counts"],
        json!({"tuples": 12, "candidates": 3, "duplicates": 2, "infeasible": 7})
    );
    let tuples = plan["tuples"].as_array().unwrap();
    // One node is the Laplace objective itself: a duplicate, evaluated once.
    assert_eq!(tuples[2]["values"], json!(["one", "agq1", "centered"]));
    assert_eq!(tuples[2]["disposition"]["kind"], "duplicate");
    assert_eq!(
        tuples[2]["disposition"]["candidate"],
        tuples[0]["disposition"]["candidate"]
    );
    // The fitter refuses non-centered coordinates outside the joint optimizer, in its own words.
    assert_eq!(tuples[1]["disposition"]["reason"], "refused_by_fitter");
    assert!(tuples[1]["disposition"]["detail"]
        .as_str()
        .unwrap()
        .contains("non-centered"));
    assert_eq!(tuples[10]["disposition"]["reason"], "constraint_excluded");
    assert!(plan["notes"][0]
        .as_str()
        .unwrap()
        .contains("2 objective declarations"));
    // Nothing recorded, nothing run.
    let verified = json_of(&["project", "verify", "--project", &s(&project)]);
    assert!(verified["counts"].get("tuning_inventories").is_none());
    assert!(verified["counts"].get("attempts").is_none());
    assert!(
        !project.join("jobs").exists() || fs::read_dir(project.join("jobs")).unwrap().count() == 0
    );

    // An unsupported target and execution metadata are refused by name.
    let mut bad = request.clone();
    bad["axes"][0]["target"] = json!("runtime.threads");
    let path = write_request(&dir, "bad.json", &bad);
    let output = mantra(&[
        "project",
        "tune",
        "--project",
        &s(&project),
        "--request",
        &s(&path),
        "--dry-run",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("execution metadata"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_sweep_selects_reruns_exports_and_agrees_with_a_fresh_execution() {
    let dir = scratch("sweep");
    let (project, revision, view) = project(&dir);
    let request = |concurrency: u64| {
        json!({
            "schema_version": "mantra.tuning-request/v1alpha1",
            "base": {"revision": revision, "view": view,
                     "analysis": {"command": "fit", "arguments": ["--max-iterations", "40", "--no-uncertainty"]}},
            "axes": [
                {"id": "compartments", "target": "model",
                 "values": [{"id": "one"}, {"id": "two", "operations": peripheral()}]},
                {"id": "optimizer", "target": "fit.optimizer",
                 "values": [{"id": "rtr", "value": "rtr"}, {"id": "bfgs", "value": "bfgs"}]}
            ],
            "max_candidates": 4,
            "evaluation": {"information_criterion": {"sample_size": "informative_records"}},
            "selection": {"gates": {"converged": true, "completed": false,
                                    "uncertainty_qualified": false, "conditional_hessian_audit_clear": false},
                          "order": [{"metric": "bic", "direction": "minimize"}],
                          "ties": {"tolerance": {"bic": 1e-6}, "rule": "canonical_order"}},
            "seed": 1,
            "runtime": {"concurrency": concurrency}
        })
    };
    let path = write_request(&dir, "request.json", &request(3));
    let report = json_of(&[
        "project",
        "tune",
        "--project",
        &s(&project),
        "--request",
        &s(&path),
        "--wait",
    ]);
    assert_eq!(report["schema_version"], "mantra.tuning-report/v1alpha1");
    assert_eq!(report["counts"]["candidates"], 4);
    assert_eq!(report["outcome"]["kind"], "selected");
    assert!(report["comparison"].as_str().unwrap().starts_with("cmp:"));
    assert!(report["decision"].as_str().unwrap().starts_with("dec:"));
    let candidates = report["candidates"].as_array().unwrap();
    let statuses: Vec<&str> = candidates
        .iter()
        .map(|c| c["status"].as_str().unwrap())
        .collect();
    assert_eq!(statuses.iter().filter(|s| **s == "selected").count(), 1);
    // Every scored candidate names its BIC after its objective and counts its coordinates.
    for candidate in candidates
        .iter()
        .filter(|c| c["metrics"].get("bic").is_some())
    {
        assert_eq!(
            candidate["metrics"]["bic"]["name"],
            "bic(LaplaceContinuous)"
        );
        assert!(!candidate["counted_coordinates"]
            .as_array()
            .unwrap()
            .is_empty());
    }
    let decision = manifest(&[
        "project",
        "show",
        "--project",
        &s(&project),
        report["decision"].as_str().unwrap(),
    ]);
    assert_eq!(
        decision["outcome"]["attempt_id"],
        report["outcome"]["attempt_id"]
    );
    let verified = json_of(&["project", "verify", "--project", &s(&project)]);
    assert_eq!(verified["valid"], true, "{verified}");

    // `tune-show` prints the report and its inventory as recorded, and refuses any other record.
    let shown = json_of(&[
        "project",
        "tune-show",
        "--project",
        &s(&project),
        report["report_id"].as_str().unwrap(),
    ]);
    assert_eq!(shown, report);
    let inventory = json_of(&[
        "project",
        "tune-show",
        "--project",
        &s(&project),
        report["inventory"].as_str().unwrap(),
    ]);
    assert_eq!(inventory["inventory_id"], report["inventory"]);
    let output = mantra(&["project", "tune-show", "--project", &s(&project), &revision]);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("not a tuning inventory or report"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    // A rejected candidate reruns from its pinned inputs: a new attempt, the same fingerprint.
    let rejected = candidates
        .iter()
        .find(|c| c["status"] != "selected")
        .unwrap();
    let old = rejected["attempts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["role"] == "full")
        .unwrap()["attempt_id"]
        .as_str()
        .unwrap()
        .to_string();
    let rerun = json_of(&[
        "project",
        "tune-rerun",
        "--project",
        &s(&project),
        "--report",
        report["report_id"].as_str().unwrap(),
        "--candidate",
        rejected["label"].as_str().unwrap(),
    ]);
    assert_ne!(rerun["attempt_id"].as_str().unwrap(), old);
    assert_eq!(rerun["activity"]["rerun_of"], old.as_str());
    let original = manifest(&["project", "show", "--project", &s(&project), &old]);
    assert_eq!(rerun["fingerprint"], original["fingerprint"]);
    assert_eq!(rerun["analysis_id"], original["analysis_id"]);

    // The selected run exported with the sweep's records verifies with no project.
    let bundle = dir.join("export");
    let manifest = json_of(&[
        "project",
        "tune-export",
        "--project",
        &s(&project),
        "--report",
        report["report_id"].as_str().unwrap(),
        "--bundle",
        &s(&bundle),
    ]);
    let kinds: Vec<&str> = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["kind"].as_str().unwrap())
        .collect();
    assert!(kinds.contains(&"tuning_report") && kinds.contains(&"tuning_inventory"));
    let away = dir.join("project-away");
    fs::rename(&project, &away).unwrap();
    let verified = json_of(&["verify-bundle", &s(&bundle)]);
    assert_eq!(verified["valid"], true, "{verified}");
    fs::rename(&away, &project).unwrap();

    // A fresh execution of the same request, one trial at a time, agrees on the outcome.
    let path = write_request(&dir, "request-1.json", &request(1));
    let fresh = json_of(&[
        "project",
        "tune",
        "--project",
        &s(&project),
        "--request",
        &s(&path),
        "--wait",
    ]);
    assert_ne!(fresh["inventory"], report["inventory"]);
    assert_eq!(
        fresh["scientific_outcome_digest"],
        report["scientific_outcome_digest"]
    );

    // An inventory frozen under another engine is not resumed.
    let store = mantra_api::project::Store::open(&project).unwrap();
    let mut other = store
        .tuning_inventory(report["inventory"].as_str().unwrap())
        .unwrap();
    other.engine_version = "0.0.0-another-engine".into();
    let other = other.with_id().unwrap();
    store.record_tuning_inventory(&other).unwrap();
    let output = mantra(&[
        "project",
        "tune-resume",
        "--project",
        &s(&project),
        "--inventory",
        &other.inventory_id,
        "--wait",
    ]);
    assert!(!output.status.success());
    let message = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(message.contains("0.0.0-another-engine"), "{message}");
    let _ = fs::remove_dir_all(&dir);
}
