//! `mantra evaluate-point` (issue #248): the `LaplaceContinuous` objective at a declared point,
//! each subject's exact eta score and Hessian, and the population's exact gradient and observed
//! Hessian in the chart the caller names, each held to central finite differences of the
//! command's own reported values.

#![allow(clippy::needless_range_loop)] // small matrices, indexed as written

use mantra_types::math::{exp, ln};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "fixtures/one_compartment_oral.model.json";
const EVENTS: &str = "fixtures/one_compartment_oral.events.json";
const PARAMETERS: [&str; 5] = ["CL", "V", "Ka", "SIGMA_ADD", "SIGMA_PROP"];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-evaluate-point-{label}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

/// The report at `point` in `chart`, for `MODEL` (or another model and events).
fn evaluate_with(dir: &Path, model: &str, events: &str, point: &Value, chart: &str) -> Output {
    let path = dir.join("point.json");
    std::fs::write(&path, serde_json::to_vec(point).unwrap()).unwrap();
    mantra(&[
        "evaluate-point",
        model,
        events,
        "--point",
        path.to_str().unwrap(),
        "--chart",
        chart,
    ])
}

fn evaluate(dir: &Path, point: &Value, chart: &str) -> Value {
    let output = evaluate_with(dir, MODEL, EVENTS, point, chart);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn matrix(value: &Value) -> Vec<Vec<f64>> {
    value.as_array().unwrap().iter().map(numbers).collect()
}

/// A point of the oral model away from its declared values, with correlated effects.
struct Point {
    parameters: [f64; 5],
    covariance: [[f64; 3]; 3],
}

impl Point {
    fn base() -> Self {
        Self {
            parameters: [4.4, 18.0, 1.3, 0.06, 0.12],
            covariance: [[0.1, 0.02, 0.0], [0.02, 0.08, 0.01], [0.0, 0.01, 0.15]],
        }
    }

    fn document(&self, eta: Value) -> Value {
        let parameters: serde_json::Map<String, Value> = PARAMETERS
            .iter()
            .zip(self.parameters)
            .map(|(id, value)| (id.to_string(), json!(value)))
            .collect();
        json!({
            "schema_version": "mantra.evaluation-point/v1alpha1",
            "parameters": parameters,
            "covariance": self.covariance,
            "eta": eta,
        })
    }

    /// The fitting chart's coordinates: log parameters, then the covariance's row-major
    /// log-Cholesky coordinates (a diagonal entry logged).
    fn fit_coordinates(&self) -> Vec<f64> {
        let c = &self.covariance;
        let mut l = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..=i {
                let sum: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
                l[i][j] = if i == j {
                    (c[i][i] - sum).sqrt()
                } else {
                    (c[i][j] - sum) / l[j][j]
                };
            }
        }
        let mut coordinates: Vec<f64> = self.parameters.iter().map(|p| ln(*p)).collect();
        for i in 0..3 {
            for j in 0..=i {
                coordinates.push(if i == j { ln(l[i][i]) } else { l[i][j] });
            }
        }
        coordinates
    }

    fn from_fit_coordinates(coordinates: &[f64]) -> Self {
        let mut parameters = [0.0; 5];
        for (k, value) in parameters.iter_mut().enumerate() {
            *value = exp(coordinates[k]);
        }
        let mut l = [[0.0; 3]; 3];
        let mut k = 5;
        for i in 0..3 {
            for j in 0..=i {
                l[i][j] = if i == j {
                    exp(coordinates[k])
                } else {
                    coordinates[k]
                };
                k += 1;
            }
        }
        let mut covariance = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                covariance[i][j] = (0..3).map(|m| l[i][m] * l[j][m]).sum();
            }
        }
        Self {
            parameters,
            covariance,
        }
    }

    /// The natural coordinates: the parameters, then the covariance's lower cells row-major.
    fn natural_coordinates(&self) -> Vec<f64> {
        let mut coordinates = self.parameters.to_vec();
        for i in 0..3 {
            for j in 0..=i {
                coordinates.push(self.covariance[i][j]);
            }
        }
        coordinates
    }

    fn from_natural_coordinates(coordinates: &[f64]) -> Self {
        let mut parameters = [0.0; 5];
        parameters.copy_from_slice(&coordinates[..5]);
        let mut covariance = [[0.0; 3]; 3];
        let mut k = 5;
        for i in 0..3 {
            for j in 0..=i {
                covariance[i][j] = coordinates[k];
                covariance[j][i] = coordinates[k];
                k += 1;
            }
        }
        Self {
            parameters,
            covariance,
        }
    }
}

/// Holds the reported population gradient to central differences of the reported objective, and
/// the reported Hessian to central differences of the reported gradient, coordinate by
/// coordinate in `chart`.
fn population_derivatives_match_differences(
    chart: &str,
    coordinates: Vec<f64>,
    step: impl Fn(f64) -> f64,
    point_at: impl Fn(&[f64]) -> Point,
) {
    let dir = scratch(chart);
    let report = evaluate(&dir, &point_at(&coordinates).document(json!("zero")), chart);
    assert_eq!(report["objective"], "LaplaceContinuous");
    assert_eq!(report["chart"], chart);
    let population = &report["population"];
    let gradient = numbers(&population["gradient"]);
    let hessian = matrix(&population["hessian"]);
    let n = coordinates.len();
    assert_eq!(gradient.len(), n);
    assert_eq!(population["coordinates"].as_array().unwrap().len(), n);
    assert!(population["unconverged_subjects"]
        .as_array()
        .unwrap()
        .is_empty());
    for k in 0..n {
        let h = step(coordinates[k]);
        let at = |sign: f64| {
            let mut moved = coordinates.clone();
            moved[k] += sign * h;
            evaluate(&dir, &point_at(&moved).document(json!("zero")), chart)
        };
        let (plus, minus) = (at(1.0), at(-1.0));
        let objective = |r: &Value| r["population"]["objective"].as_f64().unwrap();
        let difference = (objective(&plus) - objective(&minus)) / (2.0 * h);
        let name = &population["coordinates"][k];
        assert!(
            (difference - gradient[k]).abs() <= 1e-5 * (1.0 + gradient[k].abs()),
            "{chart} gradient at {name}: reported {} against a difference of {difference}",
            gradient[k]
        );
        let (gp, gm) = (
            numbers(&plus["population"]["gradient"]),
            numbers(&minus["population"]["gradient"]),
        );
        let scale = 1.0 + hessian[k].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for j in 0..n {
            let difference = (gp[j] - gm[j]) / (2.0 * h);
            assert!(
                (difference - hessian[j][k]).abs() <= 1e-4 * scale,
                "{chart} Hessian at ({}, {name}): reported {} against a difference of {difference}",
                population["coordinates"][j],
                hessian[j][k]
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_fit_chart_gradient_and_hessian_are_the_objectives_derivatives() {
    population_derivatives_match_differences(
        "fit",
        Point::base().fit_coordinates(),
        |_| 1e-4,
        Point::from_fit_coordinates,
    );
}

#[test]
fn the_natural_chart_gradient_and_hessian_are_the_objectives_derivatives() {
    population_derivatives_match_differences(
        "natural",
        Point::base().natural_coordinates(),
        |x| 1e-4 * x.abs().max(1e-2),
        Point::from_natural_coordinates,
    );
}

#[test]
fn the_two_charts_name_their_coordinates_and_agree_by_the_chain_rule() {
    let dir = scratch("charts");
    let point = Point::base().document(json!("mode"));
    let fit = evaluate(&dir, &point, "fit");
    let natural = evaluate(&dir, &point, "natural");
    assert_eq!(
        fit["population"]["coordinates"],
        json!([
            "log_CL",
            "log_V",
            "log_Ka",
            "log_SIGMA_ADD",
            "log_SIGMA_PROP",
            "omega_log_cholesky_0_0",
            "omega_log_cholesky_1_0",
            "omega_log_cholesky_1_1",
            "omega_log_cholesky_2_0",
            "omega_log_cholesky_2_1",
            "omega_log_cholesky_2_2"
        ])
    );
    assert_eq!(
        natural["population"]["coordinates"],
        json!([
            "CL",
            "V",
            "Ka",
            "SIGMA_ADD",
            "SIGMA_PROP",
            "omega[ETA_CL,ETA_CL]",
            "omega[ETA_V,ETA_CL]",
            "omega[ETA_V,ETA_V]",
            "omega[ETA_KA,ETA_CL]",
            "omega[ETA_KA,ETA_V]",
            "omega[ETA_KA,ETA_KA]"
        ])
    );
    // The same objective, and a log coordinate's gradient is the natural one times the value.
    assert_eq!(
        fit["population"]["objective"],
        natural["population"]["objective"]
    );
    let (g_fit, g_natural) = (
        numbers(&fit["population"]["gradient"]),
        numbers(&natural["population"]["gradient"]),
    );
    for (k, value) in Point::base().parameters.iter().enumerate() {
        assert!((g_fit[k] - g_natural[k] * value).abs() <= 1e-10 * (1.0 + g_fit[k].abs()));
    }
    // At the mode each subject's eta score vanishes, and its eta is declared on the model's own
    // random effects.
    assert_eq!(fit["eta_chart"], "declared_eta");
    assert_eq!(fit["eta_ids"], json!(["ETA_CL", "ETA_V", "ETA_KA"]));
    for subject in fit["subjects"].as_array().unwrap() {
        for score in numbers(&subject["eta_score"]) {
            assert!(score.abs() < 1e-6, "{subject}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn each_subjects_eta_score_and_hessian_are_its_terms_derivatives() {
    let dir = scratch("eta");
    let base = [0.15, -0.2, 0.1];
    let eta =
        |subject_one: [f64; 3]| json!({"subject-1": subject_one, "subject-2": [0.0, 0.05, -0.1]});
    let report = evaluate(&dir, &Point::base().document(eta(base)), "fit");
    let subject = &report["subjects"][0];
    assert_eq!(subject["subject"], "subject-1");
    assert_eq!(numbers(&subject["eta"]), base.to_vec());
    let score = numbers(&subject["eta_score"]);
    let hessian = matrix(&subject["eta_hessian"]);
    assert!(
        score.iter().any(|s| s.abs() > 1e-2),
        "not at a mode: {score:?}"
    );
    let h = 1e-5;
    for k in 0..3 {
        let at = |sign: f64| {
            let mut moved = base;
            moved[k] += sign * h;
            let r = evaluate(&dir, &Point::base().document(eta(moved)), "fit");
            r["subjects"][0].clone()
        };
        let (plus, minus) = (at(1.0), at(-1.0));
        let q = |s: &Value| s["conditional_nll"].as_f64().unwrap();
        let difference = (q(&plus) - q(&minus)) / (2.0 * h);
        assert!(
            (difference - score[k]).abs() <= 1e-6 * (1.0 + score[k].abs()),
            "eta score {k}: {} against {difference}",
            score[k]
        );
        let (sp, sm) = (numbers(&plus["eta_score"]), numbers(&minus["eta_score"]));
        for j in 0..3 {
            let difference = (sp[j] - sm[j]) / (2.0 * h);
            assert!(
                (difference - hessian[j][k]).abs() <= 1e-5 * (1.0 + hessian[j][k].abs()),
                "eta Hessian ({j}, {k}): {} against {difference}",
                hessian[j][k]
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_chart_is_never_defaulted_and_what_the_point_cannot_set_is_refused_by_name() {
    let dir = scratch("refusals");
    let path = dir.join("point.json");
    std::fs::write(
        &path,
        serde_json::to_vec(&Point::base().document(json!("zero"))).unwrap(),
    )
    .unwrap();
    let output = mantra(&[
        "evaluate-point",
        MODEL,
        EVENTS,
        "--point",
        path.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--chart"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let refused = |point: Value, model: &str, events: &str| -> String {
        let output = evaluate_with(&dir, model, events, &point, "fit");
        assert!(!output.status.success());
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let mut unknown = Point::base().document(json!("zero"));
    unknown["parameters"]["KE"] = json!(0.2);
    let error = refused(unknown, MODEL, EVENTS);
    assert!(
        error.contains("`KE`") && error.contains("does not declare"),
        "{error}"
    );
    let missing = Point::base().document(json!({"subject-1": [0.0, 0.0, 0.0]}));
    let error = refused(missing, MODEL, EVENTS);
    assert!(error.contains("subject `subject-2`"), "{error}");
    // An occasion- and group-level model is refused by name before any work.
    let error = refused(
        json!({"schema_version": "mantra.evaluation-point/v1alpha1", "eta": "zero"}),
        "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
    );
    assert!(
        error.contains("mantra evaluate-point does not support occasion-level random effects"),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// What the point document itself gets wrong is refused by name before any evaluation: another
/// schema, a covariance of another size than the block's, an eta vector of another length than
/// the model's, and an eta for a subject the events do not hold.
#[test]
fn a_malformed_point_is_refused_by_name() {
    let dir = scratch("malformed");
    let refused = |point: Value| -> String {
        let output = evaluate_with(&dir, MODEL, EVENTS, &point, "natural");
        assert!(!output.status.success());
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let mut schema = Point::base().document(json!("zero"));
    schema["schema_version"] = json!("mantra.evaluation-point/v0");
    let error = refused(schema);
    assert!(
        error.contains("`mantra.evaluation-point/v0`")
            && error.contains("not `mantra.evaluation-point/v1alpha1`"),
        "{error}"
    );

    let mut small = Point::base().document(json!("zero"));
    small["covariance"] = json!([[0.1, 0.0], [0.0, 0.1]]);
    let error = refused(small);
    assert!(error.contains("is not 3 x 3"), "{error}");

    let short = Point::base().document(json!({
        "subject-1": [0.0, 0.0],
        "subject-2": [0.0, 0.0, 0.0]
    }));
    let error = refused(short);
    assert!(
        error.contains("subject `subject-1` has 2 entries; the model declares 3"),
        "{error}"
    );

    let extra = Point::base().document(json!({
        "subject-1": [0.0, 0.0, 0.0],
        "subject-2": [0.0, 0.0, 0.0],
        "subject-9": [0.0, 0.0, 0.0]
    }));
    let error = refused(extra);
    assert!(
        error.contains("names subject `subject-9`, which the events do not hold"),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A `generic_ode` model reading a baseline covariate is evaluated with each subject's own value:
/// at the conditional mode the eta score vanishes (it was refused as unbound, issue #428).
#[test]
fn a_generic_ode_with_a_baseline_covariate_is_evaluated_bound() {
    let dir = scratch("covariate");
    let fixture = |name: &str| format!("validation/adppk_binding/fixtures/pooled.{name}.json");
    let point: Value =
        serde_json::from_slice(&std::fs::read(root().join(fixture("point"))).unwrap()).unwrap();
    let output = evaluate_with(
        &dir,
        &fixture("model"),
        &fixture("expected-events"),
        &point,
        "natural",
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let subjects = report["subjects"].as_array().unwrap();
    assert_eq!(subjects.len(), 4);
    for subject in subjects {
        let score = numbers(&subject["eta_score"]);
        assert!(score.iter().all(|s| s.abs() < 1e-4), "{subject}");
    }
}
