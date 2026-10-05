//! Issue #258: real CLI end-to-end coverage for `mantra geometry` with the theta-dimensional
//! observed-Hessian kinds. They ran on the p-coordinate fixed-effect chart and failed the
//! dimension guard; they now run on the theta chart (fixed ++ residual ++ Omega).

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mantra-theta-geometry-{label}-{}.json",
        std::process::id()
    ))
}

fn run_geometry(model: &str, events: &str, kind: &str) -> Value {
    let request = temporary_path(&format!("request-{kind}"));
    fs::write(
        &request,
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
    let output = temporary_path(&format!("report-{kind}"));
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["geometry", model, events, "--request"])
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
    fs::remove_file(&request).unwrap();
    fs::remove_file(&output).unwrap();
    report
}

#[test]
fn geometry_command_supports_the_theta_observed_hessian_kinds() {
    // `design_sampling/oral` is the issue's reproduction (5 theta coordinates against a
    // 3-coordinate fixed-effect chart); `one_compartment_oral` has p=3, 2 residual and a 6-cell
    // Omega (11 coordinates), so a reversion to the fixed-effect chart fails on dimension alone.
    for (model, events, expected_dimension) in [
        (
            "validation/design_sampling/fixtures/oral.model.json",
            "validation/design_sampling/fixtures/oral.events.json",
            5,
        ),
        (
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json",
            11,
        ),
    ] {
        for kind in [
            "population_conditional_nll_observed_hessian",
            "population_laplace_nll_observed_hessian",
        ] {
            let report = run_geometry(model, events, kind);
            assert_eq!(report["information"]["kind"], kind);
            assert_eq!(
                report["information"]["parameters"]
                    .as_array()
                    .unwrap()
                    .len(),
                expected_dimension,
                "{model} {kind}"
            );
            assert_eq!(
                report["evaluation_coordinates"].as_array().unwrap().len(),
                expected_dimension,
                "{model} {kind}"
            );
            assert!(report["weak_direction_probes"][0]["branches"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b["status"] == "ok"));
        }
    }
}
