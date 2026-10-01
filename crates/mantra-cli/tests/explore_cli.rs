//! Issue #65: `mantra explore` produces a report whose denominators add up, a bundle that
//! verifies with a hash-matched point table, and rejects a fit-report/anchor mismatch.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const FIXTURES: &str = "../../validation/explore/fixtures";

fn temporary_directory(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("mantra-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

fn explore(request: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args([
            "explore",
            &format!("{FIXTURES}/simple.model.json"),
            &format!("{FIXTURES}/simple.events.json"),
            &format!("{FIXTURES}/{request}"),
        ])
        .args(extra)
        .output()
        .unwrap()
}

#[test]
fn held_slice_bundle_verifies_and_denominators_add_up() {
    let dir = temporary_directory("explore-bundle");
    let bundle = dir.join("bundle");
    let output = explore(
        "cl_held.request.json",
        &["--bundle", bundle.to_str().unwrap()],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let verify = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args(["verify-bundle", bundle.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(verify.status.success());
    let report: Value =
        serde_json::from_slice(&fs::read(bundle.join("report.json")).unwrap()).unwrap();
    let d = &report["denominators"];
    assert_eq!(d["requested"], 13);
    assert_eq!(
        d["successful"].as_u64().unwrap() + d["failed"].as_u64().unwrap(),
        13
    );
    let table = fs::read(bundle.join("points.ndjson")).unwrap();
    assert_eq!(
        table
            .split(|b| *b == b'\n')
            .filter(|l| !l.is_empty())
            .count(),
        13
    );
    assert_eq!(
        report["point_table"]["sha256"].as_str().unwrap().len(),
        64,
        "point-table hash recorded"
    );
    assert_eq!(report["nuisance_treatment"], "held_at_anchor");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn fit_report_flag_without_fit_report_anchor_is_rejected() {
    let output = explore(
        "cl_held.request.json",
        &["--fit-report", "/nonexistent.json"],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("anchor.kind = fit_report"));
}
