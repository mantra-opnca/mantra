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

/// Fails under: `mantra fit-occasion` no longer requires `--acknowledge-no-uncertainty` (issue #52
/// Stage 4's occasion-aware uncertainty round) but the subcommand doesn't actually estimate
/// uncertainty by default the way `mantra fit` does — an `estimate_occasion_parameter_uncertainty`
/// call that's wired up but never invoked would be indistinguishable from one that is.
#[test]
fn fit_occasion_estimates_uncertainty_by_default() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit-occasion",
            IOV_MODEL,
            IOV_EVENTS,
            "--max-iterations",
            "5",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(
        result["uncertainty"].is_object(),
        "expected an uncertainty report by default: {result}"
    );
    assert_eq!(
        result["uncertainty"]["schema_version"],
        "mantra.occasion-parameter-uncertainty-report/v1alpha1"
    );
}

/// Fails under: `--no-uncertainty` is accepted but not actually honored, silently estimating
/// uncertainty anyway (the mirror image of the default-on test above).
#[test]
fn fit_occasion_no_uncertainty_skips_the_report() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit-occasion",
            IOV_MODEL,
            IOV_EVENTS,
            "--max-iterations",
            "5",
            "--no-uncertainty",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(result["uncertainty"].is_null(), "{result}");
}

/// Fails under: `fit-occasion` accepts an eta-only model (an occasion-aware fitter silently
/// running on a model with no occasion block would be indistinguishable from a real IOV fit).
#[test]
fn fit_occasion_refuses_an_eta_only_model() {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["fit-occasion", ETA_ONLY_MODEL, ETA_ONLY_EVENTS])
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
/// equivalent for — including the uncertainty-request/parameter-uncertainty artifacts now
/// estimated by default (issue #52 Stage 4's occasion-aware uncertainty round). Convergence itself
/// is not asserted here — this fixture (3 subjects) is not one of the calibration fixtures
/// `validation/iov_fitting/README.md`'s evidence was measured on, and `fit-occasion` inherits that
/// spike's open item (a scalable log-determinant backend) — but the command must run, produce a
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
            "--bundle",
        ])
        .arg(&bundle_dir)
        .status()
        .unwrap();
    assert!(status.success());

    assert!(bundle_dir.join("estimates.json").exists());
    assert!(bundle_dir.join("configuration.json").exists());
    assert!(bundle_dir.join("uncertainty-request.json").exists());
    assert!(bundle_dir.join("parameter-uncertainty.json").exists());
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

/// Fails under: `fit-occasion` accepts an occasion rule whose trigger references a dose tag the
/// event document never declares (issue #211) — `validate_rule_against_declarations` previously
/// only ran from `inspect-occasions`'s internal call, so every other command reaching a compiled
/// occasion-block plan, including this one, never caught it.
#[test]
fn fit_occasion_rejects_a_rule_reading_an_undeclared_dose_tag() {
    let directory = temporary_dir("undeclared-tag");
    fs::create_dir_all(&directory).unwrap();
    let mut model: Value =
        serde_json::from_slice(&fs::read(root().join(IOV_MODEL)).unwrap()).unwrap();
    model["scientific_model"]["random_effects"][1]["level"]["occasion"]["trigger"]["tag_change"] =
        "route".into();
    model["scientific_model"]["random_effects"][1]["level"]["occasion"]["sharing"]["key"]["tag"] =
        "route".into();
    let model_path = directory.join("undeclared-tag.model.json");
    fs::write(&model_path, serde_json::to_vec(&model).unwrap()).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([
            "fit-occasion",
            model_path.to_str().unwrap(),
            IOV_EVENTS,
            "--max-iterations",
            "5",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("does not declare"));

    let _ = fs::remove_dir_all(&directory);
}
