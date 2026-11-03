//! The analysis views of issue #87's close-out, end to end through the binary: a project
//! comparison drawn headlessly, a surface exploration's slice (the curve is the report's point
//! table, a design with no slice refused by name), and a local sensitivity report as a trajectory
//! and as a tornado ranked by the report's own numbers.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-plot-analysis-{label}-{}",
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

fn ok(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or(Value::Null)
}

fn refused(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn numbers(figure: &Value, table: &str, column: &str) -> Vec<f64> {
    let t = figure["tables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["id"] == table)
        .unwrap();
    let c = t["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == column)
        .unwrap();
    c["values"]["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

const STORE: &str = "validation/project/fixtures/store";
const EXPLORE: &str = "validation/explore/fixtures";

#[test]
fn a_project_comparison_is_drawn_without_the_workspace_and_a_stray_candidate_is_refused() {
    let estimates = ok(&["plot", "comparison", "--project", STORE, "compared"]);
    assert_eq!(estimates["schema_version"], "mantra.plot-spec/v1alpha2");
    assert!(estimates["provenance"]["sources"][0]["id"]
        .as_str()
        .unwrap()
        .starts_with("cmp:"));
    let subjects = ok(&[
        "plot",
        "comparison",
        "--project",
        STORE,
        "compared",
        "--view",
        "subjects",
    ]);
    assert_ne!(subjects["title"], estimates["title"]);
    let error = refused(&[
        "plot",
        "comparison",
        "--project",
        STORE,
        "compared",
        "--view",
        "subjects",
        "--candidate",
        "nowhere",
    ]);
    assert!(error.contains("is not a compared candidate"), "{error}");
}

#[test]
fn a_slice_is_the_point_table_and_a_design_without_one_is_refused() {
    let dir = scratch("slice");
    let bundle = dir.join("held");
    let b = bundle.display().to_string();
    ok(&[
        "explore",
        &format!("{EXPLORE}/simple.model.json"),
        &format!("{EXPLORE}/simple.events.json"),
        &format!("{EXPLORE}/cl_held.request.json"),
        "--bundle",
        &b,
    ]);
    let figure = ok(&["plot", "slice", &b]);
    // The curve runs through every evaluated point of the table, in axis order.
    let text = fs::read_to_string(bundle.join("points.ndjson")).unwrap();
    let mut rows: Vec<(f64, f64)> = text
        .lines()
        .filter(|l| !l.starts_with("{\"stream_header\""))
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|p| p["status"] == "evaluated")
        .map(|p| {
            (
                p["axis_values"][0].as_f64().unwrap(),
                p["value"].as_f64().unwrap(),
            )
        })
        .collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(
        numbers(&figure, "points", "x"),
        rows.iter().map(|r| r.0).collect::<Vec<_>>()
    );
    assert_eq!(
        numbers(&figure, "points", "y"),
        rows.iter().map(|r| r.1).collect::<Vec<_>>()
    );
    // The report alone needs its table, and only its own.
    let report = bundle.join("report.json").display().to_string();
    assert!(refused(&["plot", "slice", &report]).contains("--points"));
    let other = dir.join("other.ndjson");
    fs::write(&other, text.replace("\"point_id\":0", "\"point_id\":99")).unwrap();
    let error = refused(&[
        "plot",
        "slice",
        &report,
        "--points",
        &other.display().to_string(),
    ]);
    assert!(error.contains("is not the report's point table"), "{error}");
    // A Sobol' cloud has no slice.
    let sobol = dir.join("sobol").display().to_string();
    ok(&[
        "explore",
        &format!("{EXPLORE}/simple.model.json"),
        &format!("{EXPLORE}/simple.events.json"),
        &format!("{EXPLORE}/sobol_held.request.json"),
        "--bundle",
        &sobol,
    ]);
    let error = refused(&["plot", "slice", &sobol]);
    assert!(error.contains("has no slice to draw"), "{error}");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_tornado_ranks_the_reports_sensitivities_and_a_trajectory_draws_every_parameter() {
    let dir = scratch("sensitivity");
    let metrics = dir.join("metrics.json").display().to_string();
    ok(&[
        "explore-sensitivity",
        &format!("{EXPLORE}/simple.model.json"),
        &format!("{EXPLORE}/simple.events.json"),
        &format!("{EXPLORE}/sensitivity_metrics.request.json"),
        "--output",
        &metrics,
    ]);
    let report: Value = serde_json::from_slice(&fs::read(&metrics).unwrap()).unwrap();
    let figure = ok(&[
        "plot",
        "sensitivity",
        &metrics,
        "--view",
        "tornado",
        "--metric",
        "cmax",
    ]);
    let row = report["metric_rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["metric"] == "cmax" && r["quantity"] == "value")
        .unwrap();
    let parameters: Vec<&str> = report["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_str().unwrap())
        .collect();
    let mut expected: Vec<(&str, f64)> = parameters
        .iter()
        .zip(row["sensitivities"].as_array().unwrap())
        .filter_map(|(p, s)| s.as_f64().map(|v| (*p, v)))
        .collect();
    expected.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    let levels: Vec<&str> = figure["y"]["levels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap())
        .collect();
    assert_eq!(levels, expected.iter().map(|e| e.0).collect::<Vec<_>>());
    // Each bar runs from minus to plus its sensitivity.
    let values = numbers(&figure, "bars", "value");
    for (_, s) in &expected {
        assert!(
            values.iter().any(|v| (v - s).abs() < 1e-15)
                && values.iter().any(|v| (v + s).abs() < 1e-15)
        );
    }
    assert!(refused(&["plot", "sensitivity", &metrics]).contains("tornado"));
    let trajectory = dir.join("trajectory.json").display().to_string();
    ok(&[
        "explore-sensitivity",
        &format!("{EXPLORE}/simple.model.json"),
        &format!("{EXPLORE}/simple.events.json"),
        &format!("{EXPLORE}/sensitivity_trajectory.request.json"),
        "--output",
        &trajectory,
    ]);
    let lines = ok(&["plot", "sensitivity", &trajectory, "--layout", "panels"]);
    assert_eq!(
        lines["facet"]["variables"][0]["levels"]
            .as_array()
            .unwrap()
            .len(),
        parameters.len()
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn group_kappas_are_drawn_from_the_groups_detail_and_a_report_of_rollups_only_is_refused() {
    let dir = scratch("group");
    let request = dir.join("request.json");
    fs::write(
        &request,
        r#"{"schema_version":"mantra.group-diagnostics-request/v1alpha1","include_group_detail":true}"#,
    )
    .unwrap();
    let report = dir.join("diagnostics.json").display().to_string();
    ok(&[
        "diagnostics",
        "fixtures/one_compartment_iv_bolus_group_only.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        "--group-diagnostics-request",
        &request.display().to_string(),
        "--output",
        &report,
    ]);
    let diagnostics: Value = serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
    let groups = diagnostics["kappa_group_shrinkage"]["groups"]
        .as_array()
        .unwrap();
    let figure = ok(&[
        "plot",
        "random-effects",
        &report,
        "--level",
        "group",
        "--view",
        "qq",
    ]);
    let sd = diagnostics["kappa_group_shrinkage"]["kappa_group_shrinkage"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|e| e["population_variance"].as_f64())
        .unwrap()
        .sqrt();
    let mut expected: Vec<f64> = groups
        .iter()
        .map(|g| g["kappa_group"][0].as_f64().unwrap() / sd)
        .collect();
    expected.sort_by(f64::total_cmp);
    assert_eq!(numbers(&figure, "qq0", "sample"), expected);
    // A report keeping only the rollups names the request that keeps the detail.
    let error = refused(&[
        "plot",
        "random-effects",
        "validation/iov/reports/kappa_shrinkage_diagnostics_smoke.json",
        "--level",
        "occasion",
    ]);
    assert!(error.contains("include_subject_detail"), "{error}");
    let _ = fs::remove_dir_all(dir);
}
