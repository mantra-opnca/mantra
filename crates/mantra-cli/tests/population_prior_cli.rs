//! Population priors on the command line (issue #202): `prior check`, `prior predictive`, and a
//! fit that reads `--population-prior`, records it and bundles the document.

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const MODEL: &str = "fixtures/one_compartment_oral.model.json";
const EVENTS: &str = "fixtures/one_compartment_oral.events.json";
const PRIOR: &str = "fixtures/population_prior/one_compartment_oral.prior.json";

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn stdout_json(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn prior_check_reports_each_factor_and_the_nwpri_reading() {
    let report = stdout_json(&mantra(&["prior", "check", MODEL, "--request", PRIOR]));
    assert_eq!(
        report["schema_version"],
        "mantra.population-prior-check/v1alpha1"
    );
    let factors = report["factors"].as_array().unwrap();
    assert_eq!(factors.len(), 4);
    assert_eq!(
        factors[0]["details"]["dispersion"],
        "historical_se_as_prior_sd"
    );
    // nwpri: Psi = df * omega_p, so E[Omega^-1]^-1 is the declared matrix and the mode is not.
    let summaries = &factors[2]["details"]["summaries"];
    let declared = 0.09;
    let inverse_mean_precision = summaries["inverse_mean_precision"][0][0].as_f64().unwrap();
    assert!((inverse_mean_precision - declared).abs() < 1e-12);
    let mode = summaries["mode"][0][0].as_f64().unwrap();
    assert!((mode - declared * 20.0 / 24.0).abs() < 1e-12, "{mode}");
}

#[test]
fn a_fit_with_a_population_prior_records_and_bundles_it() {
    let bundle = std::env::temp_dir().join(format!("mantra-prior-bundle-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&bundle);
    let output = bundle.with_extension("json");
    let run = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--population-prior",
        PRIOR,
        "--bundle",
        bundle.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let fit: Value = serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
    let _ = std::fs::remove_file(&output);
    let record = &fit["population_prior"];
    assert_eq!(record["objective"], "map(LaplaceContinuous)");
    assert_eq!(record["components"]["total"], fit["objective"]);
    assert!(fit["uncertainty"]["posterior_local"].is_object());
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    assert!(manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .any(|a| a["kind"] == "population_prior"));
    let _ = std::fs::remove_dir_all(&bundle);
    // Draws are calibrated for a likelihood and refused under a prior, before the fit runs
    // (issue #323): the refusal is the pre-fit check's.
    let refused = mantra(&[
        "fit",
        MODEL,
        EVENTS,
        "--population-prior",
        PRIOR,
        "--uncertainty-draws",
        "10",
    ]);
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains("maximum a posteriori"), "{stderr}");
    assert!(
        stderr.contains("the fit's parameter uncertainty"),
        "{stderr}"
    );
}

#[test]
fn prior_predictive_draws_and_simulates() {
    let report = stdout_json(&mantra(&[
        "prior",
        "predictive",
        MODEL,
        EVENTS,
        "--request",
        PRIOR,
        "--replicates",
        "3",
    ]));
    assert_eq!(report["draws"], 3);
    assert_eq!(report["draw_coordinates"].as_array().unwrap().len(), 3);
    assert_eq!(report["coordinate_labels"].as_array().unwrap().len(), 10);
}

#[test]
fn a_prior_from_a_bundle_is_checked_recorded_and_refused_on_its_own_data() {
    let out =
        std::env::temp_dir().join(format!("mantra-prior-from-fit-{}.json", std::process::id()));
    let made = mantra(&[
        "prior",
        "from-fit",
        "validation/run-bundle/golden_bundle",
        "--model",
        MODEL,
        "--map",
        "CL=CL",
        "--map",
        "V=V",
        "--omega",
        "ETA_CL,ETA_V,ETA_KA=ETA_CL,ETA_V,ETA_KA",
        "--omega-df",
        "30",
        "--transport",
        "chart",
        "--data-overlap",
        "none",
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
    let document: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    let provenance = &document["provenance"];
    assert_eq!(provenance["transport"], "chart");
    assert_eq!(provenance["covariance_units"][0]["df"], 30.0);
    assert_eq!(
        provenance["covariance_units"][0]["karlsson_reference_df"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    // The bundle's own events: the data would be counted twice.
    let reuse = mantra(&[
        "fit",
        MODEL,
        "validation/run-bundle/golden_bundle/events.json",
        "--population-prior",
        out.to_str().unwrap(),
    ]);
    assert!(!reuse.status.success());
    assert!(String::from_utf8_lossy(&reuse.stderr).contains("counted twice"));
    let _ = std::fs::remove_file(&out);
    // A covariance unit without its degrees of freedom is refused: an estimate is no strength.
    let missing = mantra(&[
        "prior",
        "from-fit",
        "validation/run-bundle/golden_bundle",
        "--model",
        MODEL,
        "--omega",
        "ETA_CL,ETA_V,ETA_KA=ETA_CL,ETA_V,ETA_KA",
        "--transport",
        "chart",
        "--data-overlap",
        "none",
    ]);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("degrees of freedom"));
}

/// A single-tier group fit reads `--population-prior` as the chain fit does: the result records
/// it and the bundle carries the document. The single-tier branch once dropped it silently.
#[test]
fn a_single_tier_group_fit_records_and_bundles_its_population_prior() {
    let dir = std::env::temp_dir().join(format!("mantra-group-prior-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let prior = dir.join("prior.json");
    std::fs::write(
        &prior,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.population-prior/v1alpha1",
            "factors": [
                {"kind": "scalar", "parameter": "CL", "measure": "chart", "chart": "log_positive",
                 "family": {"kind": "normal", "mean": 1.0, "dispersion": {"sd": 0.1}}}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let bundle = dir.join("bundle");
    let output = dir.join("fit.json");
    let run = mantra(&[
        "fit",
        "fixtures/one_compartment_iv_bolus_group_only.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        "--max-iterations",
        "4",
        "--no-uncertainty",
        "--population-prior",
        prior.to_str().unwrap(),
        "--bundle",
        bundle.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let fit: Value = serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
    let record = &fit["population_prior"];
    assert_eq!(record["objective"], "map(LaplaceContinuous)");
    assert_eq!(record["components"]["total"], fit["objective"]);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    assert!(manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .any(|a| a["kind"] == "population_prior"));
    let _ = std::fs::remove_dir_all(&dir);
}
