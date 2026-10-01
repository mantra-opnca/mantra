//! Issue #81 axis 1 item C, phase C-xiv: real CLI end-to-end coverage for `mantra geometry` with
//! the two new occasion/group-aware fixed-effect kinds, on the real occasion-only and
//! group+occasion fixtures — not merely the Rust-level unit tests, which use fixtures built
//! inline.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mantra-fixed-effect-geometry-{label}-{}.json",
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
fn geometry_command_supports_fixed_effect_kinds_on_a_real_occasion_only_fixture() {
    for kind in [
        "fixed_effect_expected_fim_at_latent_zero",
        "fixed_effect_conditional_gauss_newton_latent_modes",
    ] {
        let request = request_file(kind, &format!("occasion-{kind}"));
        let output = temporary_path(&format!("occasion-report-{kind}"));
        let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .args([
                "geometry",
                "fixtures/one_compartment_oral_iov_formulation.model.json",
                "fixtures/one_compartment_oral_iov.events.json",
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

#[test]
fn geometry_command_supports_fixed_effect_kinds_on_a_real_group_occasion_fixture() {
    for kind in [
        "fixed_effect_expected_fim_at_latent_zero",
        "fixed_effect_conditional_gauss_newton_latent_modes",
    ] {
        let request = request_file(kind, &format!("group-occasion-{kind}"));
        let output = temporary_path(&format!("group-occasion-report-{kind}"));
        let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .args([
                "geometry",
                "fixtures/one_compartment_iv_bolus_group_iov.model.json",
                "fixtures/one_compartment_iv_bolus_group_iov.events.json",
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
        assert_eq!(report["status"], "ok");
        assert_eq!(report["subject_contributions"].as_array().unwrap().len(), 4);
        fs::remove_file(&request).unwrap();
        fs::remove_file(&output).unwrap();
    }
}

/// Fails under: `VarianceComponentExpectedInformationLogCholesky` is silently accepted by
/// geometry instead of staying rejected (deliberately out of scope this phase — see the crate's
/// own module doc for why probing a variance-component direction isn't well-posed with today's
/// prediction-based branch diagnostic).
#[test]
fn geometry_command_still_rejects_the_variance_component_kind() {
    let request = request_file(
        "variance_component_expected_information_log_cholesky",
        "variance-component-rejected",
    );
    let output = temporary_path("variance-component-rejected-report");
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "geometry",
            "fixtures/one_compartment_iv_bolus_group_iov.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json",
            "--request",
        ])
        .arg(&request)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("analyze_geometry"), "{stderr}");
    fs::remove_file(&request).unwrap();
}
