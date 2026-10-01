//! Issue #226: real CLI end-to-end coverage for `mantra geometry` with the Omega log-Cholesky and
//! residual log-positive information kinds — proving the chart-dimension mismatch bug can't
//! resurface through the CLI path, not merely the Rust-level unit tests in `mantra-geometry`.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mantra-omega-residual-geometry-{label}-{}.json",
        std::process::id()
    ))
}

fn request_file(kind: &str, label: &str) -> PathBuf {
    let path = temporary_path(&format!("request-{label}"));
    fs::write(
        &path,
        serde_json::json!({
            "schema_version": "mantra.geometry-request/v1alpha2",
            "information_kind": kind,
            "finite_difference_step": 1e-5,
            "rank_relative_tolerance": 1e-10,
            "ill_condition_threshold": 1e8,
            "fixed_chart_radius": 0.1,
            "information_distance": 1.0,
            "information_scaled_chart_radius_cap": 0.5,
            "weak_direction_count": 1,
            "ebe_sensitivity_diagnostic": false
        })
        .to_string(),
    )
    .unwrap();
    path
}

#[test]
fn geometry_command_supports_the_omega_and_residual_charts_on_an_eta_only_fixture() {
    // `one_compartment_oral` has p=3 fixed effects, 3 free etas (Omega chart dimension 6), and 2
    // residual parameters (residual chart dimension 2) — all mutually distinct, so a reversion to
    // the fixed-effect chart is caught by dimension alone (issue #226).
    for (kind, expected_dimension) in [
        ("omega_expected_information_log_cholesky", 6),
        ("residual_expected_information_log_positive", 2),
    ] {
        let request = request_file(kind, kind);
        let output = temporary_path(&format!("report-{kind}"));
        let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .args([
                "geometry",
                "fixtures/one_compartment_oral.model.json",
                "fixtures/one_compartment_oral.events.json",
                "--request",
            ])
            .arg(&request)
            .arg("--output")
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{kind}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let report: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        assert_eq!(report["information"]["kind"], kind);
        assert_eq!(
            report["information"]["parameters"]
                .as_array()
                .unwrap()
                .len(),
            expected_dimension,
            "{kind}"
        );
        assert_eq!(
            report["evaluation_coordinates"].as_array().unwrap().len(),
            expected_dimension,
            "{kind}"
        );
        assert!(!report["weak_direction_probes"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(report["weak_direction_probes"][0]["branches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b["status"] == "ok"));
        fs::remove_file(&request).unwrap();
        fs::remove_file(&output).unwrap();
    }
}
