//! Issue #81 axis 1 item C, phase C-xiv: real CLI end-to-end coverage for the two new
//! occasion/group-aware fixed-effect kinds and the variance-component kind, on occasion-only,
//! group+occasion, and plain eta-only real fixtures — not merely the Rust-level unit tests, which
//! use synthetic fixtures built inline.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mantra-fixed-effect-info-{label}-{}.json",
        std::process::id()
    ))
}

fn run_information(
    model: &str,
    events: &str,
    kind: &str,
    output: &PathBuf,
) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["information", model, events, "--kind", kind, "--output"])
        .arg(output)
        .output()
        .unwrap()
}

#[test]
fn cli_fixed_effect_kinds_run_on_a_real_occasion_only_fixture() {
    for kind in [
        "fixed_effect_expected_fim_at_latent_zero",
        "fixed_effect_conditional_gauss_newton_latent_modes",
    ] {
        let output = temporary_path(&format!("occasion-{kind}"));
        let result = run_information(
            "fixtures/one_compartment_oral_iov_formulation.model.json",
            "fixtures/one_compartment_oral_iov.events.json",
            kind,
            &output,
        );
        assert!(
            result.status.success(),
            "{kind}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let matrix: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        assert_eq!(matrix["kind"], kind);
        assert_eq!(matrix["parameters"].as_array().unwrap().len(), 3);
        let values = matrix["values"].as_array().unwrap();
        assert_eq!(values.len(), 3);
        for (i, row) in values.iter().enumerate() {
            for (j, cell) in row.as_array().unwrap().iter().enumerate() {
                let symmetric_cell = values[j][i].as_f64().unwrap();
                assert!(
                    (cell.as_f64().unwrap() - symmetric_cell).abs() < 1e-6,
                    "{kind}: not symmetric at ({i},{j})"
                );
            }
        }
        fs::remove_file(&output).unwrap();
    }
}

#[test]
fn cli_fixed_effect_and_variance_component_kinds_run_on_a_real_group_occasion_fixture() {
    for kind in [
        "fixed_effect_expected_fim_at_latent_zero",
        "fixed_effect_conditional_gauss_newton_latent_modes",
        "variance_component_expected_information_log_cholesky",
    ] {
        let output = temporary_path(&format!("group-occasion-{kind}"));
        let result = run_information(
            "fixtures/one_compartment_iv_bolus_group_iov.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json",
            kind,
            &output,
        );
        assert!(
            result.status.success(),
            "{kind}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let matrix: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        assert_eq!(matrix["kind"], kind);
        let values = matrix["values"].as_array().unwrap();
        assert!(!values.is_empty());
        fs::remove_file(&output).unwrap();
    }
    // The variance-component kind's dense sandwich must name every declared block
    // (omega/pi/sigma_group/residual), confirming the assembly actually reused every block
    // rather than silently dropping one.
    let output = temporary_path("group-occasion-variance-component-parameters");
    let result = run_information(
        "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        "variance_component_expected_information_log_cholesky",
        &output,
    );
    assert!(result.status.success());
    let matrix: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    let parameters: Vec<String> = matrix["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert!(parameters.iter().any(|p| p.starts_with("omega")));
    assert!(parameters.iter().any(|p| p.starts_with("pi")));
    assert!(parameters.iter().any(|p| p.starts_with("sigma_group")));
    assert!(parameters.last().unwrap().contains("SIGMA"));
    fs::remove_file(&output).unwrap();
}

/// Fails under: a plain eta-only model (no occasion or group block) is silently accepted by the
/// new fixed-effect kinds instead of being rejected with an actionable hint toward the eta-only
/// siblings.
#[test]
fn cli_fixed_effect_kinds_reject_a_plain_eta_only_fixture() {
    for kind in [
        "fixed_effect_expected_fim_at_latent_zero",
        "fixed_effect_conditional_gauss_newton_latent_modes",
    ] {
        let output = temporary_path(&format!("eta-only-{kind}"));
        let result = run_information(
            "fixtures/one_compartment_oral.model.json",
            "fixtures/one_compartment_oral.events.json",
            kind,
            &output,
        );
        assert!(!result.status.success(), "{kind} should be rejected");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            stderr.contains("individual_expected_fim_at_eta_zero"),
            "{kind}: {stderr}"
        );
    }
}
