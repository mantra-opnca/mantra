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

/// The simultaneous optimizer and the matrix-free Hessian-vector route fold the same leaf reads by
/// their own routes and reach the same optimum as the dense exact-Hessian `Rtr`.
#[test]
fn every_derivative_route_reaches_the_same_optimum_through_an_omega_leaf() {
    let model = model_with(
        "routes-omega",
        json!({"op": "omega", "block": "IIV", "row": "ETA_CL", "col": "ETA_CL", "form": "variance"}),
    );
    let estimate = |out: &std::process::Output| -> f64 {
        last_gradient_norm(out);
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        report["model"]["parameters"][0]["value"].as_f64().unwrap()
    };
    let dense = estimate(&fit(&model, &[]));
    let simultaneous = estimate(&fit(&model, &["--optimizer", "joint-simultaneous"]));
    let matrix_free = estimate(&fit(
        &model,
        &[
            "--optimizer",
            "rtr",
            "--laplace-gradient-backend",
            "implicit-adjoint",
        ],
    ));
    assert!(
        (dense - matrix_free).abs() < 1e-6 * dense,
        "{dense} vs {matrix_free}"
    );
    assert!(
        (dense - simultaneous).abs() < 1e-3 * dense,
        "{dense} vs {simultaneous}"
    );
}

/// A structure the derivative chain does not carry says so by name instead of treating the leaf as
/// a constant: an occasion-level random effect next to a `sigma` read.
#[test]
fn a_sigma_read_next_to_occasion_effects_is_rejected_by_name() {
    let path = root().join("validation/iov_lumped_eta/fixtures/initial_occasion.model.json");
    let mut model: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let scientific = &mut model["scientific_model"];
    for parameter in scientific["parameters"].as_array_mut().unwrap() {
        if parameter["id"] == json!("SIGMA_ADD") {
            parameter["unit"] = json!({"symbol": "1"});
        }
    }
    scientific["individual_parameters"][0]["expression"]["args"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op": "exp", "arg": {"op": "sigma", "id": "SIGMA_ADD", "form": "scale"}}));
    let path = std::env::temp_dir().join(format!(
        "mantra-occ-sigma-{}.model.json",
        std::process::id()
    ));
    std::fs::write(&path, serde_json::to_string(&model).unwrap()).unwrap();
    let out = run(&[
        "fit-occasion",
        path.to_str().unwrap(),
        "validation/iov_lumped_eta/fixtures/population.events.json",
    ]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("sigma SIGMA_ADD"), "{stderr}");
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

/// A read of a held parameter is a genuine constant: a held covariance group's cell and a held
/// residual parameter stay at their declared values while the rest of the fit proceeds, and the
/// read costs nothing (it is not promoted to a coordinate the closure would then have to drop).
#[test]
fn reads_of_held_parameters_are_constants_and_the_fit_converges() {
    let factor = json!({"op": "add", "args": [
        {"op": "omega", "block": "IIV", "row": "ETA_KA", "col": "ETA_KA", "form": "variance"},
        {"op": "sigma", "id": "SIGMA_PROP", "form": "scale"}]});
    let model = model_with("held", factor);
    let request = std::env::temp_dir().join(format!("mantra-held-{}.json", std::process::id()));
    std::fs::write(
        &request,
        json!({"schema_version": "mantra.held-parameter-request/v1alpha1", "held": [
            {"kind": "random_effect_group", "block": "IIV", "effects": ["ETA_KA"]},
            {"kind": "parameter", "id": "SIGMA_PROP"}]})
        .to_string(),
    )
    .unwrap();
    let out = fit(&model, &["--held-request", request.to_str().unwrap()]);
    assert!(last_gradient_norm(&out) < 1e-6);
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let value = |id: &str| {
        report["model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == json!(id))
            .unwrap()["value"]
            .as_f64()
            .unwrap()
    };
    assert_eq!(value("SIGMA_PROP"), 0.045);
}
