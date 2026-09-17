//! `mantra fit-occasion` (issue #52 Stage 4): the experimental occasion-aware trust-region fitter,
//! reachable from the CLI as its own subcommand (not `mantra fit`'s `--optimizer` surface, since
//! `OccasionFitResult` is not `FitResult`-shaped and its closure is fixed to `joint_laplace`).

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_dir(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "mantra-fit-occasion-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&path);
    path
}

const IOV_MODEL: &str = "fixtures/one_compartment_oral_iov_formulation.model.json";
const IOV_EVENTS: &str = "fixtures/one_compartment_oral_iov.events.json";
const ETA_ONLY_MODEL: &str = "fixtures/one_compartment_oral.model.json";
const ETA_ONLY_EVENTS: &str = "fixtures/one_compartment_oral.events.json";

/// Fails under: `--acknowledge-no-uncertainty` is added to the CLI but never actually enforced, so
/// the fit silently runs (and could silently be mistaken for a fit that supports uncertainty).
#[test]
fn fit_occasion_refuses_without_acknowledge_no_uncertainty() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["fit-occasion", IOV_MODEL, IOV_EVENTS])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("expected-information") || stderr.contains("acknowledge-no-uncertainty"),
        "refusal must name why uncertainty isn't available: {stderr}"
    );
}

/// Fails under: `fit-occasion` accepts an eta-only model (an occasion-aware fitter silently
/// running on a model with no occasion block would be indistinguishable from a real IOV fit).
#[test]
fn fit_occasion_refuses_an_eta_only_model() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit-occasion",
            ETA_ONLY_MODEL,
            ETA_ONLY_EVENTS,
            "--acknowledge-no-uncertainty",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("occasion-level random-effect block"),
        "{stderr}"
    );
}

/// Fails under: the subcommand is wired up but no-ops (never calls the fitter), or the bundle
/// capture silently drops the occasion-specific artifacts `mantra fit`'s own bundle has no
/// equivalent for. Convergence itself is not asserted here — this fixture (3 subjects) is not one
/// of the calibration fixtures `validation/iov_fitting/README.md`'s evidence was measured on, and
/// `fit-occasion` inherits that spike's open items (a scalable log-determinant backend; wiring an
/// expected-information Pi block into `fit_rtr` proper) — but the command must run, produce a
/// well-formed occasion population evaluation, and capture it in the bundle.
#[test]
fn fit_occasion_runs_end_to_end_and_bundles_the_occasion_population_evaluation() {
    let bundle_dir = temporary_dir("bundle");

    let status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit-occasion",
            IOV_MODEL,
            IOV_EVENTS,
            "--max-iterations",
            "5",
            "--acknowledge-no-uncertainty",
            "--bundle",
        ])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(status.success());

    assert!(bundle_dir.join("estimates.json").exists());
    assert!(bundle_dir.join("configuration.json").exists());
    let evaluation_path = bundle_dir.join("occasion-population-evaluation.json");
    assert!(evaluation_path.exists());
    let evaluation: Value = serde_json::from_slice(&fs::read(&evaluation_path).unwrap()).unwrap();
    assert!(evaluation["total_subjects"].as_u64().unwrap() > 0);

    let estimates: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("estimates.json")).unwrap()).unwrap();
    assert!(estimates["optimizer"]
        .as_str()
        .unwrap()
        .starts_with("trust_region_occasion_experimental"));
    // The default inner treatment is warm start plus the predictor seed, per
    // validation/iov_fitting/README.md §4's own decided recommendation ("Gate B" there) — not
    // plain warm start.
    assert!(estimates["optimizer"]
        .as_str()
        .unwrap()
        .contains("warm_start_with_predictor"));

    let verify_status = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["verify-bundle"])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(verify_status.success());

    let _ = fs::remove_dir_all(&bundle_dir);
}
