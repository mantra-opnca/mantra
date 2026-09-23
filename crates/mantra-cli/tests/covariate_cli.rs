//! `Expression::Covariate` reaches every CLI command end to end (issue #60, Stage 1): `simulate`,
//! `evaluate-population`, `diagnostics`, `information`, and `fit` all resolve and apply each
//! subject's own declared covariate value — while an event document that doesn't declare it (or
//! declares it with non-forbidden missingness) is rejected explicitly at binding time, not left to
//! fail deep inside evaluation.

use std::path::PathBuf;
use std::process::Command;

const MODEL: &str = "validation/basic/fixtures/simple_covariate.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_covariate.events.json";

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}

fn stderr(output: &std::process::Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Fails under: `simulate` not resolving the subject's covariate at all (the heavier subject's
/// higher clearance would not lower its predicted concentration relative to the lighter one at
/// the same dose/time).
#[test]
fn simulate_resolves_each_subjects_own_covariate() {
    let output = run(&["simulate", MODEL, EVENTS]);
    assert!(output.status.success(), "{}", stderr(&output));
    let predictions: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let prediction_at = |subject: &str, time: f64| {
        predictions
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["subject"] == subject && p["time"] == time)
            .expect("prediction present")["prediction"]
            .as_f64()
            .unwrap()
    };
    let light = prediction_at("light", 1.0);
    let medium = prediction_at("medium", 1.0);
    let heavy = prediction_at("heavy", 1.0);
    assert!(
        heavy < medium && medium < light,
        "expected heavier subjects (higher CL_i, WT/70 scaling) to clear faster and show a \
lower concentration at the same time: light={light}, medium={medium}, heavy={heavy}"
    );
}

/// `evaluate-population`, `diagnostics`, `information` and `fit` all reach the same binding
/// (issue #60, Stage 1) — a regression test for the multiple independent per-subject loops
/// (mantra-engine's diagnostics, mantra-information's IFT closure/adjoint/matrix-free paths) that
/// each needed their own fix.
#[test]
fn every_core_command_resolves_the_covariate() {
    for args in [
        vec!["evaluate-population", MODEL, EVENTS],
        vec!["diagnostics", MODEL, EVENTS],
        vec!["information", MODEL, EVENTS],
        vec![
            "fit",
            MODEL,
            EVENTS,
            "--max-iterations",
            "2",
            "--no-uncertainty",
        ],
    ] {
        let output = run(&args);
        assert!(
            output.status.success(),
            "{:?} failed: {}",
            args,
            stderr(&output)
        );
    }
}

/// Fails under: binding-time validation not running for every command (issue #60, Stage 1) — an
/// event document that never declares `WT` must be rejected explicitly, not left to fail deep
/// inside evaluation with a confusing "unresolved" message.
#[test]
fn undeclared_covariate_is_rejected_at_binding_time() {
    let events = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(EVENTS),
    )
    .unwrap();
    let mut document: serde_json::Value = serde_json::from_str(&events).unwrap();
    let object = document.as_object_mut().unwrap();
    object
        .remove("covariates")
        .expect("fixture declares covariates");
    // Also drop every `covariate_value` record: leaving them in place (referencing an id the
    // document no longer declares at all) would instead trip `mantra-data`'s own earlier
    // per-record validation — a real, but different, check. Stripping both leaves a document
    // that compiles cleanly on its own, isolating the binding-time check this test targets: the
    // model still reads a covariate the (now well-formed) document simply never declares.
    let records = object.get_mut("records").unwrap().as_array_mut().unwrap();
    records.retain(|record| record["kind"] != "covariate_value");
    let dir =
        std::env::temp_dir().join(format!("mantra-covariate-cli-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("undeclared.events.json");
    std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();

    let output = run(&["simulate", MODEL, path.to_str().unwrap()]);
    std::fs::remove_dir_all(&dir).ok();
    assert!(!output.status.success());
    let message = stderr(&output);
    assert!(message.contains("declares no such covariate"), "{message}");
}
