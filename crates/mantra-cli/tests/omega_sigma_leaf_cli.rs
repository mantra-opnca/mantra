//! `omega`/`sigma` expression leaves (issue #97) through the CLI: a model reading a covariance cell
//! evaluates to exactly the objective of the same model with that cell written as a literal, and a
//! fit that would differentiate through the free cell is rejected explicitly instead of silently
//! treating it as a constant.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

/// The simple model with `CL_i` multiplied by `exp(-0.5 * factor)`.
fn model_with(label: &str, factor: Value) -> String {
    let mut model: Value =
        serde_json::from_str(&std::fs::read_to_string(root().join(MODEL)).unwrap()).unwrap();
    model["scientific_model"]["individual_parameters"][0]["expression"]["args"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op": "exp", "arg": {"op": "multiply", "args": [
            {"op": "constant", "value": -0.5}, factor]}}));
    let path = std::env::temp_dir().join(format!(
        "mantra-omega-leaf-{label}-{}.model.json",
        std::process::id()
    ));
    std::fs::write(&path, serde_json::to_string(&model).unwrap()).unwrap();
    path.to_string_lossy().into_owned()
}

fn objective(model: &str) -> f64 {
    let out = run(&["evaluate-population", model, EVENTS]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    report["objective"].as_f64().unwrap()
}

#[test]
fn omega_leaf_evaluates_like_the_literal_cell_and_differs_by_form() {
    // IIV[ETA_CL, ETA_CL] = 0.055 in the fixture.
    let leaf = |form: &str| json!({"op": "omega", "block": "IIV", "row": "ETA_CL", "col": "ETA_CL", "form": form});
    let by_leaf = objective(&model_with("variance", leaf("variance")));
    let by_literal = objective(&model_with(
        "literal",
        json!({"op": "constant", "value": 0.055}),
    ));
    assert_eq!(by_leaf, by_literal);
    // The SD form is a different number (sqrt(0.055)), never conflated with the variance.
    let by_sd = objective(&model_with("sd", leaf("sd")));
    let sd_literal = objective(&model_with(
        "sdlit",
        json!({"op": "constant", "value": 0.055_f64.sqrt()}),
    ));
    assert_eq!(by_sd, sd_literal);
    assert_ne!(by_sd, by_leaf);
}

#[test]
fn fitting_through_a_free_omega_leaf_is_rejected() {
    let model = model_with(
        "fit",
        json!({"op": "omega", "block": "IIV", "row": "ETA_CL", "col": "ETA_CL", "form": "variance"}),
    );
    let out = run(&["fit", &model, EVENTS]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("omega[ETA_CL, ETA_CL]"), "{stderr}");
}
