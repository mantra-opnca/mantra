//! Issue #445: `mantra reduce trace` writes a trace whose branches end at named outcomes, and
//! `mantra reduce limit` writes the report always and the child only when it is accepted; a
//! declaration anchored to another trace is refused, and a trace's bytes do not depend on the
//! thread count (its policy digest leaves the count out).

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FIXTURES: &str = "validation/model_reduction/fixtures";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-reduce-cli-{label}-{}", std::process::id()));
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

fn fixture(name: &str) -> String {
    format!("{FIXTURES}/{name}")
}

fn trace(dir: &Path, model: &str, protocol: &str, request: &str, threads: &str) -> PathBuf {
    let out = dir.join(format!("trace-{threads}.json"));
    let output = mantra(&[
        "reduce",
        "trace",
        "--threads",
        threads,
        &fixture(model),
        &fixture(protocol),
        &fixture(request),
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    out
}

/// Writes `body` anchored to `trace`'s digest.
fn declaration(dir: &Path, trace: &Path, mut body: Value, name: &str) -> PathBuf {
    body["trace_sha256"] = json!(mantra_api::qsp::compile::sha256_hex(
        &fs::read(trace).unwrap()
    ));
    let path = dir.join(name);
    fs::write(&path, serde_json::to_vec(&body).unwrap()).unwrap();
    path
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn a_rewritten_limit_is_written_only_when_accepted() {
    let dir = scratch("rewrite");
    let model = "sum_of_exponentials.model.json";
    let protocol = "sum_of_exponentials.protocol.json";
    let request = "sum_of_exponentials.request.json";
    let traced = trace(&dir, model, protocol, request, "1");
    let doc = read(&traced);
    assert_eq!(doc["schema_version"], "mantra.reduction-trace/v1alpha1");
    let branches = doc["branches"].as_array().unwrap();
    assert_eq!(branches.len(), 2);
    assert!(branches
        .iter()
        .all(|b| b["outcome"] == "boundary_candidate"));
    // The same bytes at another thread count.
    let again = trace(&dir, model, protocol, request, "4");
    assert_eq!(fs::read(&traced).unwrap(), fs::read(again).unwrap());

    let body = json!({
        "schema_version": "mantra.reduction-limit/v1alpha1", "branch": "minus",
        "description": "K2 -> 0", "assumptions": [],
        "limit": {"kind": "rewrite", "substitutions": [{"parameter": "K2", "value": 0.0}]},
        "approach": {"parameters": [{"parameter": "K2", "direction": "vanishing"}],
                     "factors": [10.0, 100.0, 1000.0]}
    });
    let limit = declaration(&dir, &traced, body.clone(), "limit.json");
    let child = dir.join("child.json");
    let report = dir.join("report.json");
    let output = mantra(&[
        "reduce",
        "limit",
        &fixture(model),
        &fixture(protocol),
        &fixture(request),
        traced.to_str().unwrap(),
        limit.to_str().unwrap(),
        "--child",
        child.to_str().unwrap(),
        "--output",
        report.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let doc = read(&report);
    assert_eq!(doc["schema_version"], "mantra.reduction-report/v1alpha1");
    assert_eq!(doc["qualification"]["status"], "accepted");
    let package = read(&child);
    assert_eq!(package["schema_version"], "mantra.model-package/v1alpha5");
    let ids: Vec<&str> = package["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["id"].as_str().unwrap())
        .collect();
    assert!(!ids.contains(&"K2"), "{ids:?}");

    // Anchored to another trace: refused by name, nothing written.
    let other = dir.join("other.json");
    fs::write(&other, b"{}").unwrap();
    let wrong = declaration(&dir, &other, body, "wrong.json");
    let refused_child = dir.join("refused-child.json");
    let output = mantra(&[
        "reduce",
        "limit",
        &fixture(model),
        &fixture(protocol),
        &fixture(request),
        traced.to_str().unwrap(),
        wrong.to_str().unwrap(),
        "--child",
        refused_child.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("trace"));
    assert!(!refused_child.exists());
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_rejected_supplied_child_is_reported_and_not_written() {
    let dir = scratch("supplied");
    let model = "pkpd_emax.model.json";
    let protocol = "pkpd.protocol.json";
    let request = "pkpd_high_dose.request.json";
    let traced = trace(&dir, model, protocol, request, "2");
    let limit = declaration(
        &dir,
        &traced,
        json!({
            "schema_version": "mantra.reduction-limit/v1alpha1", "branch": "plus",
            "description": "EMAX, EC50 -> inf with EMAX/EC50 finite", "assumptions": [],
            "limit": {"kind": "supplied",
                "map": [{"parameter": "S", "coefficient": 1.0,
                         "powers": {"EMAX": 1.0, "EC50": -1.0}}],
                "objects": [{"kind": "endpoint", "parent": "EFFECT", "child": "EFFECT"}]},
            "approach": {"parameters": [{"parameter": "EMAX", "direction": "diverging"},
                                        {"parameter": "EC50", "direction": "diverging"}],
                         "factors": [10.0, 100.0, 1000.0]}
        }),
        "limit.json",
    );
    let child = dir.join("child.json");
    let report = dir.join("report.json");
    let output = mantra(&[
        "reduce",
        "limit",
        &fixture(model),
        &fixture(protocol),
        &fixture(request),
        traced.to_str().unwrap(),
        limit.to_str().unwrap(),
        "--reduced-package",
        &fixture("pkpd_linear.model.json"),
        "--child",
        child.to_str().unwrap(),
        "--output",
        report.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("not accepted"));
    assert_eq!(read(&report)["qualification"]["status"], "rejected");
    assert!(!child.exists(), "a rejected child is never written");
    let _ = fs::remove_dir_all(dir);
}
