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
        // The stream header, then one row per point.
        14
    );
    assert!(String::from_utf8_lossy(&table).starts_with("{\"stream_header\""));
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

#[test]
fn sobol_design_is_thread_invariant_and_resumes_from_a_partial_table() {
    let dir = temporary_directory("explore-sobol");
    let run = |name: &str, threads: &str, extra: &[&str]| {
        let out = dir.join(name);
        let mut args = vec!["--threads", threads, "--output", out.to_str().unwrap()];
        args.extend_from_slice(extra);
        let output = explore("sobol_held.request.json", &args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(&fs::read(out).unwrap()).unwrap()
    };
    let one = run("one.json", "1", &[]);
    let four = run("four.json", "4", &[]);
    assert_eq!(one["denominators"]["requested"], 32);
    assert_eq!(one["point_table"]["sha256"], four["point_table"]["sha256"]);
    assert_eq!(one["design"], "scrambled_sobol:2^4x2_seed20260930");

    // Build a partial checkpoint through a bundle, then resume from its first 10 rows.
    let bundle = dir.join("bundle");
    let output = explore(
        "sobol_held.request.json",
        &["--bundle", bundle.to_str().unwrap()],
    );
    assert!(output.status.success());
    let table = fs::read_to_string(bundle.join("points.ndjson")).unwrap();
    let partial: String = table.lines().take(10).map(|l| format!("{l}\n")).collect();
    let partial_path = dir.join("partial.ndjson");
    fs::write(&partial_path, partial).unwrap();
    let resumed = run(
        "resumed.json",
        "2",
        &["--resume", partial_path.to_str().unwrap()],
    );
    assert_eq!(
        one["point_table"]["sha256"],
        resumed["point_table"]["sha256"]
    );

    // A checkpoint whose points do not belong to this request is refused.
    let header = table.lines().next().unwrap();
    let mut forged: Value = serde_json::from_str(table.lines().nth(1).unwrap()).unwrap();
    forged["axis_values"][0] = Value::from(123.0);
    let bad = dir.join("bad.ndjson");
    fs::write(&bad, format!("{header}\n{forged}\n")).unwrap();
    let output = explore(
        "sobol_held.request.json",
        &["--resume", bad.to_str().unwrap()],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("does not match"));

    // Points with no header cannot be attributed to a request and objective: refused.
    let headerless = dir.join("headerless.ndjson");
    let rows: String = table.lines().skip(1).map(|l| format!("{l}\n")).collect();
    fs::write(&headerless, rows).unwrap();
    let output = explore(
        "sobol_held.request.json",
        &["--resume", headerless.to_str().unwrap()],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("has no header"));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn sobol_indices_and_gradient_activity_run_through_the_cli() {
    for (request, kind) in [
        ("sobol_indices.request.json", "sobol_indices"),
        ("gradient_activity.request.json", "gradient_activity"),
    ] {
        let dir = temporary_directory(&format!("explore-{kind}"));
        let out = dir.join("report.json");
        let bundle = dir.join("bundle");
        let output = explore(
            request,
            &[
                "--bundle",
                bundle.to_str().unwrap(),
                "--output",
                out.to_str().unwrap(),
                "--threads",
                "2",
            ],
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
        let report: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
        let summary = &report["summaries"][0];
        assert_eq!(summary["kind"], kind);
        let d = &report["denominators"];
        assert_eq!(d["requested"], d["attempted"]);
        if kind == "sobol_indices" {
            assert_eq!(summary["rows_total"], summary["rows_complete"]);
            assert_eq!(summary["indices"].as_array().unwrap().len(), 3);
        } else {
            assert_eq!(summary["points_gradient_failed"], 0);
            assert!(summary["eigenvalues"][0].as_f64().unwrap() > 0.0);
        }
        let _ = fs::remove_dir_all(dir);
    }
}

#[test]
fn fisher_radial_audit_runs_through_the_cli_and_the_observed_metric_reads_unit_q() {
    let dir = temporary_directory("explore-radial");
    let fit = dir.join("fit.json");
    let fitted = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args([
            "fit",
            &format!("{FIXTURES}/simple.model.json"),
            &format!("{FIXTURES}/simple.events.json"),
            "--output",
            fit.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        fitted.status.success(),
        "{}",
        String::from_utf8_lossy(&fitted.stderr)
    );
    let out = dir.join("report.json");
    let bundle = dir.join("bundle");
    let output = explore(
        "radial_observed_chart.request.json",
        &[
            "--fit-report",
            fit.to_str().unwrap(),
            "--bundle",
            bundle.to_str().unwrap(),
            "--output",
            out.to_str().unwrap(),
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args(["verify-bundle", bundle.to_str().unwrap()])
        .output()
        .unwrap()
        .status
        .success());
    let report: Value = serde_json::from_slice(&fs::read(&out).unwrap()).unwrap();
    let summary = &report["summaries"][0];
    assert_eq!(summary["kind"], "fisher_radial_audit");
    let d = &report["denominators"];
    assert_eq!(d["requested"], d["attempted"]);
    assert_eq!(d["failed"], 0);
    // The observed Laplace Hessian is the surface's own curvature: q_even -> 1 at small radius.
    for direction in summary["directions"].as_array().unwrap() {
        let q = direction["entries"][0]["q_even"].as_f64().unwrap();
        assert!(
            (q - 1.0).abs() < 1e-3,
            "q_even at the smallest radius is {q}"
        );
    }
    // A request that names a range for a radial design is rejected, not silently ignored.
    let mut request: Value = serde_json::from_slice(
        &fs::read(format!("{FIXTURES}/radial_observed_chart.request.json")).unwrap(),
    )
    .unwrap();
    request["axes"][0]["range"] =
        serde_json::json!({"kind": "chart_absolute", "min": -1.0, "max": 1.0});
    let bad = dir.join("bad.request.json");
    fs::write(&bad, serde_json::to_vec(&request).unwrap()).unwrap();
    let rejected = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args([
            "explore",
            &format!("{FIXTURES}/simple.model.json"),
            &format!("{FIXTURES}/simple.events.json"),
            bad.to_str().unwrap(),
            "--fit-report",
            fit.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    let _ = fs::remove_dir_all(dir);
}
