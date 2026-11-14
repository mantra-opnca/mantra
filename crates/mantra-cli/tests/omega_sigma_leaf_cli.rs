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
    // The Laplace gradient backend that never forms the Hessian differentiates the same leaf. Its
    // `bfgs` fit takes 33 iterations since issue #331 scaled the quasi-Newton start (21 before, at
    // an objective 5e-10 apart), past the CLI's default budget of 30, so the budget is declared.
    let adjoint = fit(
        &model,
        &[
            "--optimizer",
            "bfgs",
            "--laplace-gradient-backend",
            "implicit-adjoint",
            "--max-iterations",
            "100",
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
    // The gradient at the default mode tolerance is resolved to about `1.4e-6` here (its largest
    // disagreement with a central difference of the objective, which falls to `1.6e-7` at a mode
    // tolerance of `1e-12`), so that is as close to zero as a converged fit reports it: `8.5e-7`
    // and `1.9e-6` on either side of issue #278, at objectives `4e-12` apart.
    assert!(last_gradient_norm(&fit(&model, &[])) < 1e-5);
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

/// `linear_algebra` (issue #68) over `omega` cells, diagonal and off-diagonal: the conditional
/// variance `Omega_CC - Omega_CV' Omega_VV^-1 Omega_VC` of ETA_CL given ETA_V and ETA_KA, a 2x2
/// solve of covariance cells. The fixture covariance is given nonzero off-diagonals so every cell
/// carries derivative signal, and the three derivative routes must agree on the optimum.
#[test]
fn a_solve_over_omega_cells_reaches_the_same_optimum_on_every_derivative_route() {
    let cell = |r: &str, c: &str| json!({"op": "omega", "block": "IIV", "row": r, "col": c, "form": "variance"});
    let slope = |index: usize| {
        json!({"op": "linear_algebra", "function": "solve", "n": 2,
        "matrix": [cell("ETA_V", "ETA_V"), cell("ETA_V", "ETA_KA"),
                   cell("ETA_KA", "ETA_V"), cell("ETA_KA", "ETA_KA")],
        "vector": [cell("ETA_V", "ETA_CL"), cell("ETA_KA", "ETA_CL")], "index": index})
    };
    let product = |r: &str, index: usize| json!({"op": "multiply", "args": [cell("ETA_CL", r), slope(index)]});
    let conditional_variance = json!({"op": "add", "args": [
        cell("ETA_CL", "ETA_CL"),
        {"op": "multiply", "args": [{"op": "constant", "value": -1.0}, product("ETA_V", 0)]},
        {"op": "multiply", "args": [{"op": "constant", "value": -1.0}, product("ETA_KA", 1)]}]});
    let path = model_with("solve-routes", conditional_variance);
    let mut model: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    model["scientific_model"]["random_effects"][0]["covariance"] = json!([
        [0.055, 0.012, 0.008],
        [0.012, 0.028, 0.006],
        [0.008, 0.006, 0.075]
    ]);
    std::fs::write(&path, serde_json::to_string(&model).unwrap()).unwrap();
    // The cells are not literals: the value is the closed-form 2x2 Schur complement.
    let (c_v, c_k) = (0.012, 0.008);
    let (vv, vk, kk) = (0.028, 0.006, 0.075);
    let det = vv * kk - vk * vk;
    let schur = 0.055 - (c_v * (kk * c_v - vk * c_k) + c_k * (vv * c_k - vk * c_v)) / det;
    let literal = model_with("solve-literal", json!({"op": "constant", "value": schur}));
    let mut literal_model: Value =
        serde_json::from_str(&std::fs::read_to_string(&literal).unwrap()).unwrap();
    literal_model["scientific_model"]["random_effects"][0]["covariance"] =
        model["scientific_model"]["random_effects"][0]["covariance"].clone();
    std::fs::write(&literal, serde_json::to_string(&literal_model).unwrap()).unwrap();
    let (by_solve, by_literal) = (objective(&path), objective(&literal));
    assert!(
        (by_solve - by_literal).abs() < 1e-9 * by_literal.abs().max(1.0),
        "{by_solve} vs {by_literal}"
    );

    let estimates = |out: &std::process::Output| -> Vec<f64> {
        assert!(last_gradient_norm(out) < 1e-3);
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        report["model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .take(2)
            .map(|p| p["value"].as_f64().unwrap())
            .collect()
    };
    let dense = estimates(&fit(&path, &[]));
    let matrix_free = estimates(&fit(
        &path,
        &[
            "--optimizer",
            "rtr",
            "--laplace-gradient-backend",
            "implicit-adjoint",
        ],
    ));
    let simultaneous = estimates(&fit(&path, &["--optimizer", "joint-simultaneous"]));
    for (name, other, tol) in [
        ("matrix-free", &matrix_free, 1e-5),
        ("simultaneous", &simultaneous, 2e-3),
    ] {
        for (a, b) in dense.iter().zip(other) {
            assert!(
                (a - b).abs() < tol * a.abs(),
                "{name}: {dense:?} vs {other:?}"
            );
        }
    }
}

/// The motivating case of issue #68, end to end, as a path model: three biomarkers (BM1-BM3), a
/// progression rate (PROG) and a severity index (SEV). Each biomarker drives progression
/// (`a`, a 3x3 solve over `omega` cells); progression drives severity (`c`) and each biomarker also
/// acts on severity directly (`d`), the direct effects and `c` coming from a 4x4 solve. The
/// independent impacts `eps_P = eta_PROG - a . eta_BM` and `eps_S = eta_SEV - d . eta_BM - c
/// eta_PROG` both act on clearance, so the expression depends on the fitted covariance (through
/// seven solve nodes) and on the etas at once.
const FIVE_MODEL: &str = "validation/linear_algebra/fixtures/solve_initial.model.json";
const FIVE_EVENTS: &str = "validation/linear_algebra/fixtures/population_seed1.events.json";
const FIVE: [&str; 5] = ["BM1", "BM2", "BM3", "PROG", "SEV"];

/// Built from the path coefficients below (the same construction as the `linear_algebra` recovery
/// scenario), so the slopes read back from the covariance have a ground truth.
fn five_covariance() -> [[f64; 5]; 5] {
    let b = [
        [0.200, 0.048, 0.032],
        [0.048, 0.160, 0.040],
        [0.032, 0.040, 0.140],
    ];
    let (a, c, d) = ([0.8, 0.6, -0.5], 0.9, [0.5, -0.4, 0.6]);
    let mut m = [[0.0; 5]; 5];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = b[i][j];
        }
        let cov_p: f64 = (0..3).map(|j| b[i][j] * a[j]).sum();
        let cov_s: f64 = (0..3).map(|j| b[i][j] * (d[j] + c * a[j])).sum();
        (m[i][3], m[3][i], m[i][4], m[4][i]) = (cov_p, cov_p, cov_s, cov_s);
    }
    let var_p = (0..3).map(|i| a[i] * m[i][3]).sum::<f64>() + 0.15;
    let d_cov_p: f64 = (0..3).map(|i| d[i] * m[i][3]).sum();
    let d_b_d: f64 = (0..3)
        .map(|i| (0..3).map(|j| d[i] * b[i][j] * d[j]).sum::<f64>())
        .sum();
    m[3][3] = var_p;
    m[3][4] = c * var_p + d_cov_p;
    m[4][3] = m[3][4];
    m[4][4] = c * c * var_p + 2.0 * c * d_cov_p + d_b_d + 0.20;
    m
}

/// Independent of the production elimination: a recursive Laplace (cofactor) expansion.
fn cofactor_determinant(m: &[Vec<f64>]) -> f64 {
    if m.len() == 1 {
        return m[0][0];
    }
    (0..m.len())
        .map(|j| {
            let minor: Vec<Vec<f64>> = m[1..]
                .iter()
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter(|(c, _)| *c != j)
                        .map(|(_, v)| *v)
                        .collect()
                })
                .collect();
            let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
            sign * m[0][j] * cofactor_determinant(&minor)
        })
        .sum()
}

fn cramer_solve(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let det = cofactor_determinant(a);
    (0..b.len())
        .map(|k| {
            let replaced: Vec<Vec<f64>> = a
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    let mut row = row.clone();
                    row[k] = b[i];
                    row
                })
                .collect();
            cofactor_determinant(&replaced) / det
        })
        .collect()
}

/// Slope of effect `target` on effects `0..n`, component `index`: a solve node over `omega` cells,
/// or (for the literal twin) the same number from an independent cofactor/Cramer solve.
fn five_slope(n: usize, target: usize, index: usize, literal: bool) -> Value {
    if literal {
        let sigma = five_covariance();
        let a: Vec<Vec<f64>> = (0..n).map(|r| sigma[r][..n].to_vec()).collect();
        let b: Vec<f64> = (0..n).map(|r| sigma[r][target]).collect();
        return json!({"op": "constant", "value": cramer_solve(&a, &b)[index]});
    }
    let cell = |r: usize, c: usize| json!({"op": "omega", "block": "IIV", "row": FIVE[r], "col": FIVE[c], "form": "variance"});
    json!({"op": "linear_algebra", "function": "solve", "n": n, "index": index,
           "matrix": (0..n * n).map(|k| cell(k / n, k % n)).collect::<Vec<_>>(),
           "vector": (0..n).map(|r| cell(r, target)).collect::<Vec<_>>()})
}

fn five_effect_model(label: &str, literal: bool) -> String {
    let eta = |i: usize| json!({"op": "random_effect", "id": FIVE[i]});
    let minus_product = |slope: Value, i: usize| json!({"op": "multiply", "args": [{"op": "constant", "value": -1.0}, slope, eta(i)]});
    let mut terms = vec![eta(3), eta(4)];
    for j in 0..3 {
        terms.push(minus_product(five_slope(3, 3, j, literal), j));
    }
    for k in 0..4 {
        terms.push(minus_product(five_slope(4, 4, k, literal), k));
    }
    let mut model: Value =
        serde_json::from_str(&std::fs::read_to_string(root().join(FIVE_MODEL)).unwrap()).unwrap();
    let scientific = &mut model["scientific_model"];
    scientific["random_effects"] =
        json!([{"id": "IIV", "effects": FIVE, "covariance": five_covariance()}]);
    let parameters = scientific["individual_parameters"].as_array_mut().unwrap();
    parameters[0]["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "CLC"},
        {"op": "exp", "arg": {"op": "add", "args": terms}}]});
    parameters[1]["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "V"}, {"op": "exp", "arg": eta(0)}]});
    let path = std::env::temp_dir().join(format!(
        "mantra-omega-leaf-{label}-{}.model.json",
        std::process::id()
    ));
    std::fs::write(&path, serde_json::to_string(&model).unwrap()).unwrap();
    path.to_str().unwrap().to_owned()
}

fn five_by_five_objective(model: &str) -> f64 {
    let out = run(&["evaluate-population", model, FIVE_EVENTS]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    report["objective"].as_f64().unwrap()
}

#[test]
fn a_five_by_five_conditional_slope_model_evaluates_like_its_closed_form_slopes() {
    let by_solve = five_effect_model("five-solve", false);
    let literal = five_effect_model("five-literal", true);
    let (objective_solve, objective_literal) = (
        five_by_five_objective(&by_solve),
        five_by_five_objective(&literal),
    );
    assert!(
        (objective_solve - objective_literal).abs() < 1e-9 * objective_literal.abs().max(1.0),
        "{objective_solve} vs {objective_literal}"
    );
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn a_five_by_five_conditional_slope_model_agrees_across_derivative_routes() {
    let by_solve = five_effect_model("five-solve-routes", false);

    // Same first-iteration objective and gradient on the dense and the matrix-free route. A
    // literal-slope model cannot supply the omega derivative, so this is the check that the
    // gradient through the solve (an omega-dependent factor on random-effect leaves) is carried.
    let first = |extra: &[&str]| -> (f64, f64) {
        let mut args = vec![
            "fit",
            by_solve.as_str(),
            FIVE_EVENTS,
            "--max-iterations",
            "1",
        ];
        args.extend_from_slice(extra);
        let out = run(&args);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        let record = &report["iterations"][0];
        (
            record["objective"].as_f64().unwrap(),
            record["gradient_norm"].as_f64().unwrap(),
        )
    };
    let dense = first(&[]);
    let matrix_free = first(&[
        "--optimizer",
        "rtr",
        "--laplace-gradient-backend",
        "implicit-adjoint",
    ]);
    assert!(
        (dense.0 - matrix_free.0).abs() < 1e-9 * dense.0.abs(),
        "{dense:?} {matrix_free:?}"
    );
    // The two backends differ by the conditional-mode stopping error (documented in
    // validation/adjoint_laplace: it contracts with the mode tolerance), observed at 6e-5 relative
    // here. A dropped or wrong omega derivative through a solve is an O(1) change, so 1e-3 still
    // separates them.
    assert!(
        (dense.1 - matrix_free.1).abs() < 1e-3 * dense.1.abs().max(1e-3),
        "{dense:?} {matrix_free:?}"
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
        "fit",
        path.to_str().unwrap(),
        "validation/iov_lumped_eta/fixtures/population.events.json",
    ]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("sigma SIGMA_ADD"), "{stderr}");
}

/// A `linear_algebra` node does not widen what the omega fold supports: next to occasion effects
/// a solve over an `omega` cell is rejected by the same named error, never differentiated as if
/// the cell were constant.
#[test]
fn a_solve_over_an_omega_cell_next_to_occasion_effects_is_rejected_by_name() {
    let path = root().join("validation/iov_lumped_eta/fixtures/initial_occasion.model.json");
    let mut model: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let block = model["scientific_model"]["random_effects"][0]["id"].clone();
    let effect = model["scientific_model"]["random_effects"][0]["effects"][0].clone();
    model["scientific_model"]["individual_parameters"][0]["expression"]["args"]
        .as_array_mut()
        .unwrap()
        .push(
            json!({"op": "linear_algebra", "function": "det", "n": 1, "matrix": [
            {"op": "omega", "block": block, "row": effect, "col": effect, "form": "variance"}]}),
        );
    let path = std::env::temp_dir().join(format!(
        "mantra-occ-solve-{}.model.json",
        std::process::id()
    ));
    std::fs::write(&path, serde_json::to_string(&model).unwrap()).unwrap();
    let out = run(&[
        "fit",
        path.to_str().unwrap(),
        "validation/iov_lumped_eta/fixtures/population.events.json",
    ]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("omega"), "{stderr}");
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
