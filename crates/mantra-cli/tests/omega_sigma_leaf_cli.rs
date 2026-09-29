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

fn fit(model: &str, extra: &[&str]) -> std::process::Output {
    let mut args = vec!["fit", model, EVENTS];
    args.extend_from_slice(extra);
    run(&args)
}

fn last_gradient_norm(out: &std::process::Output) -> f64 {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["converged"], json!(true));
    report["iterations"].as_array().unwrap().last().unwrap()["gradient_norm"]
        .as_f64()
        .unwrap()
}

/// A fit through a free omega cell converges to a stationary point of the objective that carries
/// `d(prediction)/d(omega)`. Were the cell seeded as a constant the gradient would omit that term
/// and the reported gradient norm (computed from the same gradient) could not be trusted; the
/// derivative check against finite differences lives in `mantra-information`'s tests.
#[test]
fn fitting_through_a_free_omega_leaf_reaches_a_stationary_point() {
    let model = model_with(
        "fit-omega",
        json!({"op": "omega", "block": "IIV", "row": "ETA_CL", "col": "ETA_CL", "form": "variance"}),
    );
    assert!(last_gradient_norm(&fit(&model, &[])) < 1e-6);
    // The Laplace gradient backend that never forms the Hessian differentiates the same leaf.
    let adjoint = fit(
        &model,
        &[
            "--optimizer",
            "bfgs",
            "--laplace-gradient-backend",
            "implicit-adjoint",
        ],
    );
    assert!(last_gradient_norm(&adjoint) < 1e-2);
}

#[test]
fn fitting_through_a_sigma_leaf_reaches_a_stationary_point() {
    let model = model_with(
        "fit-sigma",
        json!({"op": "sigma", "id": "SIGMA_PROP", "form": "scale"}),
    );
    assert!(last_gradient_norm(&fit(&model, &[])) < 1e-6);
}

/// An entry point that would differentiate the leaf as a constant says so instead of returning a
/// number: the simultaneous optimizer's joint blocks are not folded onto the covariance chart.
#[test]
fn an_optimizer_that_cannot_differentiate_an_omega_leaf_rejects_it_by_name() {
    let model = model_with(
        "js-omega",
        json!({"op": "omega", "block": "IIV", "row": "ETA_CL", "col": "ETA_CL", "form": "variance"}),
    );
    let out = fit(&model, &["--optimizer", "joint-simultaneous"]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("free omega cell"), "{stderr}");
}

/// Information reports state a quantity's treatment; one that assumes the mean is free of
/// `omega`/`sigma` refuses a model that reads either instead of reporting it.
#[test]
fn an_information_report_rejects_a_model_that_reads_sigma() {
    let model = model_with(
        "info-sigma",
        json!({"op": "sigma", "id": "SIGMA_PROP", "form": "scale"}),
    );
    let out = run(&[
        "information",
        &model,
        EVENTS,
        "--kind",
        "omega_expected_information_log_cholesky",
    ]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("sigma SIGMA_PROP"), "{stderr}");
}
