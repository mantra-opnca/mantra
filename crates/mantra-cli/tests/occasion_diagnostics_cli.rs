//! `mantra diagnostics` surfacing occasion-level kappa shrinkage diagnostics (issue #52 Stage 4):
//! the schema/CLI/bundle wiring around `compute_population_diagnostics_for_occasion_block`. Each
//! test targets a specific plausible wrong implementation, not just a round trip.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_dir(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "mantra-occasion-diagnostics-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

const IOV_MODEL: &str = "fixtures/one_compartment_oral_iov_formulation.model.json";
const IOV_EVENTS: &str = "fixtures/one_compartment_oral_iov.events.json";
const ETA_ONLY_MODEL: &str = "fixtures/one_compartment_oral.model.json";
const ETA_ONLY_EVENTS: &str = "fixtures/one_compartment_oral.events.json";

/// Fails under: the occasion-block branch computes `kappa_shrinkage` but the bundle-writing code
/// path stays on the eta-only branch (or never captures the occasion-specific artifacts at all).
#[test]
fn diagnostics_cli_bundles_kappa_shrinkage_and_occasion_population_evaluation() {
    let bundle_dir = temporary_dir("bundle");
    let _ = fs::remove_dir_all(&bundle_dir);

    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["diagnostics", IOV_MODEL, IOV_EVENTS, "--bundle"])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(status.success());

    let diagnostics: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("diagnostics.json")).unwrap()).unwrap();
    assert!(
        !diagnostics["kappa_shrinkage"].is_null(),
        "kappa_shrinkage must be present for an occasion-block model: {diagnostics}"
    );
    // Issue #512: the subject's own effects and every record's residuals beside the occasions'.
    assert_eq!(diagnostics["eta_level_diagnostics_computed"], true);
    assert!(diagnostics["residuals"]
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["cwres"].is_number()));

    let evaluation_path = bundle_dir.join("occasion-population-evaluation.json");
    assert!(evaluation_path.exists());
    let evaluation: Value = serde_json::from_slice(&fs::read(&evaluation_path).unwrap()).unwrap();
    assert!(evaluation["objective"].is_number() || evaluation["objective"].is_null());
    assert!(evaluation["subjects"].is_array());

    let request_path = bundle_dir.join("occasion-diagnostics-request.json");
    assert!(request_path.exists());

    let verify_status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["verify-bundle"])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(verify_status.success());

    let _ = fs::remove_dir_all(&bundle_dir);
}

/// Fails under: the request defaulting silently includes the expensive `geometry_first` candidate,
/// or silently computes an empty candidate set instead of `default_candidates()`.
#[test]
fn diagnostics_cli_defaults_to_the_four_cheap_kappa_shrinkage_candidates() {
    let output = run(&["diagnostics", IOV_MODEL, IOV_EVENTS]);
    assert!(output.status.success(), "{output:?}");
    let diagnostics: Value = serde_json::from_slice(&output.stdout).unwrap();

    let candidates: Vec<String> = diagnostics["kappa_shrinkage"]["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        candidates,
        vec!["posterior_variance", "pooled", "per_index", "stratified"],
        "default candidate set must be exactly Decision Gate 2's default_candidates(), \
         geometry_first excluded"
    );
}

/// Fails under: `include_subject_detail` is parsed from the request document but never actually
/// consulted, so the (large) per-subject detail array is always present or always absent.
#[test]
fn diagnostics_cli_include_subject_detail_flag_controls_the_subjects_array() {
    let directory = temporary_dir("include-subject-detail");

    let default_output = run(&["diagnostics", IOV_MODEL, IOV_EVENTS]);
    assert!(default_output.status.success());
    let default_report: Value = serde_json::from_slice(&default_output.stdout).unwrap();
    assert_eq!(
        default_report["kappa_shrinkage"]["subjects"]
            .as_array()
            .unwrap()
            .len(),
        0,
        "per-subject detail must be opt-in, not included by default"
    );

    let request_path = directory.join("occasion-diagnostics-request.json");
    fs::write(
        &request_path,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.occasion-diagnostics-request/v1alpha1",
            "candidates": ["posterior_variance", "pooled", "per_index", "stratified"],
            "include_subject_detail": true
        }))
        .unwrap(),
    )
    .unwrap();
    let detailed_output = run(&[
        "diagnostics",
        IOV_MODEL,
        IOV_EVENTS,
        "--occasion-diagnostics-request",
        request_path.to_str().unwrap(),
    ]);
    assert!(detailed_output.status.success(), "{detailed_output:?}");
    let detailed_report: Value = serde_json::from_slice(&detailed_output.stdout).unwrap();
    assert!(
        !detailed_report["kappa_shrinkage"]["subjects"]
            .as_array()
            .unwrap()
            .is_empty(),
        "include_subject_detail: true must populate the per-subject detail array"
    );

    let _ = fs::remove_dir_all(&directory);
}

/// Fails under: an `Option<T>` field accidentally serializes as explicit JSON `null` instead of
/// being omitted, which would make "no occasion block" indistinguishable from "computed and
/// null" for a strict schema consumer.
#[test]
fn diagnostics_cli_omits_kappa_shrinkage_entirely_for_an_eta_only_model() {
    let output = run(&["diagnostics", ETA_ONLY_MODEL, ETA_ONLY_EVENTS]);
    assert!(output.status.success(), "{output:?}");
    let diagnostics: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(
        diagnostics.get("kappa_shrinkage").is_none(),
        "kappa_shrinkage must be entirely absent (not present-as-null) for an eta-only model: \
         {diagnostics}"
    );
    assert_eq!(diagnostics["eta_level_diagnostics_computed"], true);
}
