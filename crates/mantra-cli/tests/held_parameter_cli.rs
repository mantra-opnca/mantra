//! `mantra fit --held-request` (issues #199/#210): a held structural parameter and a held Omega
//! group reach the CLI, stay byte-identical to their declared values in the fitted output, are
//! reported via `mantra uncertainty` with no fabricated standard error, and are bundled as their
//! own artifact whose manifest metadata/hash verification and cross-artifact agreement with
//! `estimates.json` hold up, reproducibly re-usable from the bundle itself. A fit with an Omega
//! group held at zero reaches the same readers (issue #494), and an unresolvable id is rejected
//! explicitly rather than silently ignored.

use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const HELD_REQUEST: &str = "validation/basic/fixtures/simple_initial.held-request.json";
const HELD_ZERO_MODEL: &str = "validation/parameter_holding/fixtures/truth_zero.model.json";
const HELD_ZERO_EVENTS: &str = "validation/parameter_holding/fixtures/population.events.json";
const HELD_ZERO_REQUEST: &str = "validation/parameter_holding/fixtures/held-zero-request.json";

fn temp_dir(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mantra-held-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}

fn run_fit(extra: &[&str]) -> std::process::Output {
    let mut args = vec![
        "fit",
        MODEL,
        EVENTS,
        "--max-iterations",
        "2",
        "--no-uncertainty",
    ];
    args.extend_from_slice(extra);
    run(&args)
}

/// Fails under: `--held-request` not reaching the compiled plan (the fitted Ka/ETA_KA values
/// would drift from their declared inputs, or the flag would be silently ignored).
#[test]
fn fit_holds_ka_and_eta_ka_byte_identical() {
    let output = run_fit(&["--held-request", HELD_REQUEST]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let parameters = result["model"]["parameters"].as_array().unwrap();
    let ka = parameters
        .iter()
        .find(|p| p["id"] == "Ka")
        .expect("Ka parameter present");
    assert_eq!(
        ka["value"], 1.1,
        "held Ka must stay exactly its declared value"
    );

    let random_effects = result["model"]["random_effects"].as_array().unwrap();
    let iiv = random_effects
        .iter()
        .find(|b| b["id"] == "IIV")
        .expect("IIV block present");
    let covariance = iiv["covariance"].as_array().unwrap();
    // ETA_KA is the third effect (index 2); its own variance and every cross term must stay
    // exactly the declared values.
    assert_eq!(covariance[2][2], 0.075);
    assert_eq!(covariance[0][2], 0.0);
    assert_eq!(covariance[2][0], 0.0);

    assert_eq!(result["held"]["held"].as_array().unwrap().len(), 2);
}

/// Fails under: `held-request.json` not reaching the run bundle (a caller reproducing a bundled
/// fit would have no way to know what was held); the manifest's recorded name/kind/hash/size for
/// that artifact disagreeing with the file actually on disk (`mantra verify-bundle` would then
/// wrongly report the bundle valid, or wrongly reject a genuinely intact one); `held-request.json`
/// and `estimates.json`'s own `held` field/model values silently drifting apart; or a conditional
/// artifact (`uncertainty-request.json`/`parameter-uncertainty.json`) appearing even though
/// `--no-uncertainty` was passed.
#[test]
fn fit_bundles_the_held_request_artifact() {
    let temp = temp_dir("bundle");
    let output = run_fit(&[
        "--held-request",
        HELD_REQUEST,
        "--bundle",
        temp.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(temp.join("held-request.json").exists());
    let held: Value =
        serde_json::from_slice(&std::fs::read(temp.join("held-request.json")).unwrap()).unwrap();
    assert_eq!(held["held"].as_array().unwrap().len(), 2);

    let manifest: Value =
        serde_json::from_slice(&std::fs::read(temp.join("manifest.json")).unwrap()).unwrap();
    let artifacts = manifest["artifacts"].as_array().unwrap();
    let held_entry = artifacts
        .iter()
        .find(|a| a["name"] == "held-request")
        .expect("manifest must list the held-request artifact");
    assert_eq!(held_entry["kind"], "held_parameter_request");
    assert_eq!(held_entry["path"], "held-request.json");
    assert!(held_entry["sha256"].as_str().unwrap().len() == 64);
    let on_disk_size = std::fs::metadata(temp.join("held-request.json"))
        .unwrap()
        .len();
    assert_eq!(held_entry["size_bytes"].as_u64().unwrap(), on_disk_size);
    assert!(
        artifacts
            .iter()
            .all(|a| a["name"] != "uncertainty-request" && a["name"] != "parameter-uncertainty"),
        "no uncertainty artifact should be bundled under --no-uncertainty"
    );

    // `mantra verify-bundle` proves the manifest's recorded hash/size for held-request.json (and
    // every other artifact) actually matches the bytes on disk, not just that the file exists.
    let verify = run(&["verify-bundle", temp.to_str().unwrap()]);
    assert!(
        verify.status.success(),
        "{}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let report: Value = serde_json::from_slice(&verify.stdout).unwrap();
    assert_eq!(report["valid"], true, "{report}");

    // `held-request.json`, `estimates.json`'s own `held` field, and the actual held values in
    // `estimates.json`'s model must all agree.
    let estimates: Value =
        serde_json::from_slice(&std::fs::read(temp.join("estimates.json")).unwrap()).unwrap();
    assert_eq!(
        estimates["held"], held,
        "held-request.json must agree with estimates.json's own held field"
    );
    let parameters = estimates["model"]["parameters"].as_array().unwrap();
    let ka = parameters.iter().find(|p| p["id"] == "Ka").unwrap();
    assert_eq!(ka["value"], 1.1);
    let random_effects = estimates["model"]["random_effects"].as_array().unwrap();
    let iiv = random_effects.iter().find(|b| b["id"] == "IIV").unwrap();
    assert_eq!(iiv["covariance"][2][2], 0.075);

    std::fs::remove_dir_all(&temp).ok();
}

/// Fails under: `--held-request DIR/held-request.json` (a bundle's own copy) not being usable to
/// reproduce the identical held fit — the point of persisting it in the first place.
#[test]
fn fit_held_request_bundle_artifact_reproduces_the_identical_fit() {
    let temp = temp_dir("roundtrip");
    let first = run_fit(&[
        "--held-request",
        HELD_REQUEST,
        "--bundle",
        temp.to_str().unwrap(),
    ]);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let bundled_request = temp.join("held-request.json");
    assert!(bundled_request.exists());

    let second = run_fit(&["--held-request", bundled_request.to_str().unwrap()]);
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );

    let first_result: Value =
        serde_json::from_slice(&std::fs::read(temp.join("estimates.json")).unwrap()).unwrap();
    let second_result: Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(
        first_result["model"], second_result["model"],
        "reproducing a fit from the bundle's own held-request.json must match the original fitted model exactly"
    );
    std::fs::remove_dir_all(&temp).ok();
}

/// Fails under: `joint-simultaneous` silently ignoring a held-nonzero declaration now that issue
/// #210 has extended its own closure to the free coordinate space.
#[test]
fn fit_holds_ka_and_eta_ka_byte_identical_via_joint_simultaneous() {
    let output = run_fit(&[
        "--held-request",
        HELD_REQUEST,
        "--optimizer",
        "joint-simultaneous",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    let parameters = result["model"]["parameters"].as_array().unwrap();
    let ka = parameters
        .iter()
        .find(|p| p["id"] == "Ka")
        .expect("Ka parameter present");
    assert_eq!(
        ka["value"], 1.1,
        "held Ka must stay exactly its declared value"
    );

    let random_effects = result["model"]["random_effects"].as_array().unwrap();
    let iiv = random_effects
        .iter()
        .find(|b| b["id"] == "IIV")
        .expect("IIV block present");
    let covariance = iiv["covariance"].as_array().unwrap();
    assert_eq!(covariance[2][2], 0.075);
    assert_eq!(covariance[0][2], 0.0);
    assert_eq!(covariance[2][0], 0.0);

    assert_eq!(result["held"]["held"].as_array().unwrap().len(), 2);
}

/// Issue #494: a fit of a model with an effect held at zero, by the command. Fails under: the
/// reported model losing the effect, a bundle whose own readers cannot take the fit back (its
/// verification, a simulation of it, its uncertainty), or a result that does not say what it ran on.
#[test]
fn a_fit_with_an_effect_held_at_zero_is_read_back_by_its_readers() {
    let dir = temp_dir("zero");
    let bundle = dir.to_str().unwrap().to_owned();
    let ok = |args: &[&str]| -> Value {
        let output = run(args);
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap_or(Value::Null)
    };
    ok(&[
        "fit",
        HELD_ZERO_MODEL,
        HELD_ZERO_EVENTS,
        "--max-iterations",
        "3",
        "--held-request",
        HELD_ZERO_REQUEST,
        "--bundle",
        &bundle,
    ]);
    let read = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(dir.join(name)).unwrap()).unwrap()
    };
    let fit = read("estimates.json");
    let block = &fit["model"]["random_effects"][0];
    assert_eq!(block["effects"][0], "ETA_CL");
    let row = block["covariance"][0].as_array().unwrap();
    assert!(row.iter().all(|cell| cell.as_f64() == Some(0.0)), "{row:?}");
    assert!(fit["held_zero_form"].as_str().unwrap().contains("ETA_CL"));
    let uncertainty = read("parameter-uncertainty.json");
    assert!(uncertainty["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "random_effects_held_at_zero"));
    assert_eq!(ok(&["verify-bundle", &bundle])["valid"], true);
    let simulated = ok(&[
        "simulate",
        HELD_ZERO_MODEL,
        HELD_ZERO_EVENTS,
        "--fit",
        &bundle,
        "--held-request",
        HELD_ZERO_REQUEST,
    ]);
    let rows = simulated.as_array().unwrap();
    assert!(!rows.is_empty());
    assert!(
        rows.iter().all(|row| row["prediction"].is_f64()),
        "{rows:?}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// Fails under: an unresolvable held-parameter request (unknown id) being silently dropped
/// rather than rejected before fitting begins.
#[test]
fn fit_rejects_an_unresolvable_held_request() {
    let temp = std::env::temp_dir().join(format!(
        "mantra-held-bad-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(
        &temp,
        r#"{"schema_version":"mantra.held-parameter-request/v1alpha1","held":[{"kind":"parameter","id":"NOT_A_PARAMETER"}]}"#,
    )
    .unwrap();
    let output = run_fit(&["--held-request", temp.to_str().unwrap()]);
    std::fs::remove_file(&temp).ok();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("NOT_A_PARAMETER"));
}

/// Issue #421: a held fit's uncertainty report draws one coordinate per free parameter of the held
/// plan and records its held request. `mantra design` reads those draws only under the same
/// `--held-request`; without it the decision is refused once, naming the held parameters, before
/// any world runs (it used to fail every world with a bare dimension mismatch and exit 0).
#[test]
fn design_reads_a_held_fits_uncertainty_draws_under_its_held_request() {
    let dir = temp_dir("design");
    std::fs::create_dir_all(&dir).unwrap();
    let bundle = dir.join("fit");
    let fitted = run(&[
        "fit",
        MODEL,
        EVENTS,
        "--held-request",
        HELD_REQUEST,
        "--max-iterations",
        "2",
        "--uncertainty-draws",
        "3",
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    assert!(
        fitted.status.success(),
        "{}",
        String::from_utf8_lossy(&fitted.stderr)
    );
    let report_path = bundle.join("parameter-uncertainty.json");
    let report: Value = serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
    let held: Value =
        serde_json::from_slice(&std::fs::read(PathBuf::from("../..").join(HELD_REQUEST)).unwrap())
            .unwrap();
    assert_eq!(
        report["held"], held,
        "the report records the fit's held request"
    );

    let request = dir.join("decision.json");
    std::fs::write(
        &request,
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": "mantra.decision-request/v1alpha1",
            "decisions": [{"id": "dose", "kind": "event_amount", "selector": {"kind": "all_doses"},
                           "domain": {"kind": "discrete", "values": [50.0, 100.0]}, "unit": "mg"}],
            "criteria": [{"id": "auc", "role": "objective", "direction": "maximize",
                          "statistic": {"kind": "metric_summary", "summary": "mean",
                           "metric": {"target": {"endpoint": "DV"},
                            "trajectory": {"kind": "continuous_prediction",
                                           "window": {"start": 0.0, "end": 24.0},
                                           "event_side": "after"},
                            "metric": {"kind": "integral"}}}}],
            "parameter_treatment": "expected_over_parameter_draws",
            "robustness": {},
            "strategy": {"kind": "enumerate"},
            "population": {"kind": "typical"}
        }))
        .unwrap(),
    )
    .unwrap();
    let design = |extra: &[&str]| {
        let mut args = vec![
            "design",
            MODEL,
            EVENTS,
            request.to_str().unwrap(),
            "--parameter-uncertainty-report",
            report_path.to_str().unwrap(),
            "--allow-unqualified-parameter-uncertainty",
        ];
        args.extend_from_slice(extra);
        run(&args)
    };
    let refused = design(&[]);
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(!refused.status.success(), "{stderr}");
    assert!(
        stderr.contains("held Ka, block IIV (ETA_KA)") && stderr.contains("--held-request"),
        "{stderr}"
    );

    let read = design(&["--held-request", HELD_REQUEST]);
    assert!(
        read.status.success(),
        "{}",
        String::from_utf8_lossy(&read.stderr)
    );
    let decision: Value = serde_json::from_slice(&read.stdout).unwrap();
    assert_ne!(
        decision["selection"]["status"], "no_evaluable_candidate",
        "{decision}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
