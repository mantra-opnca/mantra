//! Issues #45 and #49: the `design-sampling` command gives the library's report content, its run bundle
//! verifies, and the report is bitwise independent of the thread count.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FIXTURES: &str = "../../validation/design_sampling/fixtures";

fn temporary_directory(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("mantra-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

/// The committed request, with a smaller comparator grid, fewer starts and 16 replicates so the
/// command runs in seconds.
fn small_request(directory: &Path) -> PathBuf {
    let mut request: Value =
        serde_json::from_slice(&fs::read(format!("{FIXTURES}/oral.design-request.json")).unwrap())
            .unwrap();
    request["search"]["comparators"]["grid_points"] = 8.into();
    request["search"]["comparators"]["euclidean"] = false.into();
    request["search"]["starts"] = 4.into();
    request["simulation_estimation"]["replicates"] = 16.into();
    let path = directory.join("request.json");
    fs::write(&path, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
    path
}

fn run(request: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args([
            "design-sampling",
            &format!("{FIXTURES}/oral.model.json"),
            &format!("{FIXTURES}/oral.events.json"),
            request.to_str().unwrap(),
        ])
        .args(extra)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap()
}

#[test]
fn the_report_is_bitwise_identical_across_thread_counts() {
    let directory = temporary_directory("design-sampling-threads");
    let request = small_request(&directory);
    let one = run(&request, &["--threads", "1"]);
    let four = run(&request, &["--threads", "4"]);
    assert!(
        one.status.success(),
        "{}",
        String::from_utf8_lossy(&one.stderr)
    );
    assert!(
        four.status.success(),
        "{}",
        String::from_utf8_lossy(&four.stderr)
    );
    // wall-clock runtime is measured, not computed: the only field allowed to differ
    let masked = |bytes: &[u8]| -> Value {
        let mut report: Value = serde_json::from_slice(bytes).unwrap();
        for key in [
            "search_wall_seconds",
            "comparator_wall_seconds",
            "simulation_estimation_wall_seconds",
            "total_wall_seconds",
        ] {
            report["runtime"][key] = 0.into();
        }
        for schedule in report["simulation_estimation"]["designs"]
            .as_array_mut()
            .unwrap()
        {
            schedule["runtime"]["wall_seconds"] = 0.into();
        }
        report
    };
    assert_eq!(
        masked(&one.stdout),
        masked(&four.stdout),
        "report differs between 1 and 4 threads"
    );
    let report: Value = serde_json::from_slice(&one.stdout).unwrap();
    assert_eq!(
        report["schema_version"],
        "mantra.experimental-design-report/v1alpha2"
    );
    assert_eq!(
        report["design_space"]["groups"][0]["samples"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
}

const CERTIFICATE: &str =
    "../../validation/design_comparison/certificates/combined_diagonal.poped.certificate.json";

#[test]
fn the_run_bundle_carries_request_report_every_exact_design_and_certificates_and_verifies() {
    let directory = temporary_directory("design-sampling-bundle");
    let request = small_request(&directory);
    let bundle = directory.join("bundle");
    let output = run(
        &request,
        &[
            "--bundle",
            bundle.to_str().unwrap(),
            "--certificate",
            CERTIFICATE,
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    for name in [
        "request.json",
        "report.json",
        "selected.events.json",
        "design.baseline.events.json",
        "design.selected.events.json",
        "certificate.combined_diagonal.poped.json",
    ] {
        assert!(
            bundle.join(name).exists() || bundle.join("artifacts").join(name).exists(),
            "{name} missing"
        );
    }
    let verify = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .args(["verify-bundle", bundle.to_str().unwrap()])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(
        verify.status.success(),
        "{}",
        String::from_utf8_lossy(&verify.stderr)
    );
}

/// A certificate that is not a design-comparison certificate is refused, never attached.
#[test]
fn a_certificate_of_another_schema_is_refused() {
    let directory = temporary_directory("design-sampling-certificate");
    let request = small_request(&directory);
    let mut certificate: Value = serde_json::from_slice(
        &fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(CERTIFICATE)).unwrap(),
    )
    .unwrap();
    certificate["schema_version"] = "mantra.design-comparison-certificate/v0".into();
    let bad = directory.join("bad.json");
    fs::write(&bad, serde_json::to_vec(&certificate).unwrap()).unwrap();
    let bundle = directory.join("bundle");
    let output = run(
        &request,
        &[
            "--bundle",
            bundle.to_str().unwrap(),
            "--certificate",
            bad.to_str().unwrap(),
        ],
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("is not mantra.design-comparison-certificate/v1alpha1"),
        "{stderr}"
    );
}

/// The CLI report is the library report: selected times and criterion value agree with the
/// independent analytical optimum recorded in the request.
#[test]
fn the_cli_report_reaches_the_reference_optimum() {
    let directory = temporary_directory("design-sampling-content");
    let request = small_request(&directory);
    let output = run(&request, &[]);
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let requested: Value = serde_json::from_slice(&fs::read(&request).unwrap()).unwrap();
    let want = &requested["references"][0]["design"]["groups"][0]["times"];
    let got = &report["selected"]["design"]["groups"][0]["times"];
    for slot in ["slot_1", "slot_2", "slot_3"] {
        assert!((got[slot].as_f64().unwrap() - want[slot].as_f64().unwrap()).abs() < 2e-3);
    }
    assert!(
        report["references"][0]["selected_minus_reference"]
            .as_f64()
            .unwrap()
            > -1e-7
    );
    assert_eq!(
        report["simulation_estimation"]["designs"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
}

/// Issue #429: a design searched with a dose axis is drawn over dose and one searched time by
/// `mantra plot surface --x dose`, the other searched times held; dose is never taken on y.
#[test]
fn a_design_kept_by_dose_is_drawn_over_dose_and_a_searched_time() {
    let directory = temporary_directory("design-sampling-dose");
    let mut request: Value =
        serde_json::from_slice(&fs::read(format!("{FIXTURES}/oral.design-request.json")).unwrap())
            .unwrap();
    request["search"]["comparators"] = serde_json::json!({
        "grid_points": 5, "grid_limit": 20000, "euclidean": false, "retain_grid": true,
        "dose_axis": {"amounts": [50.0, 100.0, 200.0], "unit": "mg"}});
    request["search"]["starts"] = 2.into();
    request
        .as_object_mut()
        .unwrap()
        .remove("simulation_estimation");
    let path = directory.join("request.json");
    fs::write(&path, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
    let out = run(&path, &[]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report_path = directory.join("report.json");
    fs::write(&report_path, &out.stdout).unwrap();
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let axes = &report["search"]["grid_comparator"]["grid"]["axes"];
    let value = |k: usize, i: usize| axes[k]["values"][i].as_f64().unwrap().to_string();
    let plot = |extra: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_mantra"))
            .args(["plot", "surface", report_path.to_str().unwrap()])
            .args(extra)
            .output()
            .unwrap()
    };
    let (first, second) = (
        format!("slot_1={}", value(0, 0)),
        format!("slot_2={}", value(1, 1)),
    );
    let drawn = plot(&[
        "--x", "dose", "--y", "slot_3", "--hold", &first, "--hold", &second,
    ]);
    assert!(
        drawn.status.success(),
        "{}",
        String::from_utf8_lossy(&drawn.stderr)
    );
    let figure: Value = serde_json::from_slice(&drawn.stdout).unwrap();
    assert_eq!(
        figure["title"],
        "Criterion d_optimality over dose and slot_3"
    );
    assert_eq!(figure["x"]["label"], "dose");
    assert_eq!(figure["x"]["unit"], "mg");
    let refused = plot(&[
        "--x", "slot_3", "--y", "dose", "--hold", &first, "--hold", &second,
    ]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("--x dose"));
    let _ = fs::remove_dir_all(directory);
}
