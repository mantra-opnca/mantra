//! `mantra frem` and the FREM support matrix (issue #212).
//!
//! The workflow end to end on the committed fixtures: `frem construct` from the base model and
//! declared covariates, `fit` on the package it writes, `frem report` of the fit and both
//! `frem simulate` experiments and a prospective `frem predict`. Then every command that is not taught a FREM model's joint
//! objective refuses one by name, and the ones that are run.

use std::path::PathBuf;
use std::process::Command;

const BASE: &str = "fixtures/one_compartment_oral.model.json";
const FREM: &str = "fixtures/frem/one_compartment_oral_frem.model.json";
const EVENTS: &str = "fixtures/frem/one_compartment_oral_frem.events.json";
const REQUEST: &str = "fixtures/frem/one_compartment_oral_frem.construction-request.json";
const REPORT_REQUEST: &str = "fixtures/frem/one_compartment_oral_frem.report-request.json";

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

fn stderr(output: &std::process::Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn json(output: &std::process::Output) -> serde_json::Value {
    assert!(output.status.success(), "{}", stderr(output));
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn construct_fit_report_and_simulate_run_end_to_end() {
    let directory = std::env::temp_dir().join(format!("mantra-frem-cli-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let package = directory.join("frem.model.json");
    let package = package.to_str().unwrap();
    let constructed = json(&run(&[
        "frem",
        "construct",
        BASE,
        EVENTS,
        "--request",
        REQUEST,
        "--package",
        package,
        "--overwrite",
    ]));
    assert_eq!(
        constructed["schema_version"],
        "mantra.frem-construction-report/v1alpha1"
    );
    assert_eq!(
        constructed["record"]["targets"],
        serde_json::json!(["ETA_CL", "ETA_V"])
    );
    let fit = run(&["fit", package, EVENTS]);
    let fit_json = json(&fit);
    assert!(fit_json["population_evaluation"]["frem"].is_object());
    let fit_path = directory.join("fit.json");
    std::fs::write(&fit_path, &fit.stdout).unwrap();
    let report = json(&run(&[
        "frem",
        "report",
        package,
        EVENTS,
        "--fit-result",
        fit_path.to_str().unwrap(),
        "--request",
        REPORT_REQUEST,
    ]));
    let kinds: Vec<&str> = report["subsets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["none", "marginal", "marginal", "all", "requested"]);
    for experiment in ["joint", "conditional"] {
        let simulated = json(&run(&[
            "frem",
            "simulate",
            package,
            EVENTS,
            "--experiment",
            experiment,
            "--fit-result",
            fit_path.to_str().unwrap(),
        ]));
        assert_eq!(
            simulated["experiment"],
            if experiment == "joint" {
                "joint"
            } else {
                "conditional_on_recorded_covariates"
            }
        );
        assert_eq!(simulated["covariates"].is_array(), experiment == "joint");
    }
    // A baseline FREM fit predicts each subject from its records up to a cutoff.
    let prediction_request = directory.join("prediction-request.json");
    std::fs::write(
        &prediction_request,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.frem-prediction-request/v1alpha1",
            "mode": "prospective",
            "cutoff": 2.0,
            "times": [24.0],
            "replicates": 20,
            "seed": 3
        }))
        .unwrap(),
    )
    .unwrap();
    let predicted = json(&run(&[
        "frem",
        "predict",
        package,
        EVENTS,
        "--fit-result",
        fit_path.to_str().unwrap(),
        "--request",
        prediction_request.to_str().unwrap(),
    ]));
    assert_eq!(predicted["method"], "laplace_posterior");
    let subjects = predicted["subjects"].as_array().unwrap();
    assert!(subjects.iter().all(|s| s["status"] == "ok"));
    assert!(subjects
        .iter()
        .any(|s| s["records_after_cutoff"].as_u64().unwrap() > 0));
    assert!(subjects.iter().all(|s| s["predictions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p["kind"] == "requested")));
    std::fs::remove_dir_all(&directory).ok();
}

#[test]
fn every_command_not_taught_the_joint_objective_refuses_a_frem_model_by_name() {
    let refused: Vec<Vec<&str>> = vec![
        vec!["geometry", FREM, EVENTS],
        vec!["laplace-adequacy", FREM, EVENTS],
        vec!["decode", FREM, EVENTS],
        vec!["inspect-occasions", FREM, EVENTS],
        vec!["design", FREM, EVENTS, REPORT_REQUEST],
        vec!["design-sampling", FREM, EVENTS, REPORT_REQUEST],
        vec!["explore-sensitivity", FREM, EVENTS, REPORT_REQUEST],
        vec!["identifiability", "--request", REPORT_REQUEST, FREM, EVENTS],
        vec!["screen-models", "--request", REPORT_REQUEST, FREM, EVENTS],
    ];
    for args in refused {
        let output = run(&args);
        assert!(!output.status.success(), "{args:?} ran on a FREM model");
        assert!(
            stderr(&output).contains("does not support a FREM model"),
            "{args:?}: {}",
            stderr(&output)
        );
    }
    // Of the information kinds, the observed Hessian and, with no Laplace approximation, the
    // Louis information (issue #213): no expected information.
    let expected = run(&["information", FREM, EVENTS]);
    assert!(stderr(&expected).contains("does not support FREM covariates"));
    let louis = json(&run(&[
        "information",
        FREM,
        EVENTS,
        "--kind",
        "complete_data_louis",
    ]));
    let parameters = louis["information"]["parameters"].as_array().unwrap();
    assert!(parameters.iter().any(|name| name == "frem_mean_WT"));
    assert!(louis["information"]["expectation"]
        .as_str()
        .unwrap()
        .contains("observed baseline covariates"));
    assert!(louis["information"]["missing_treatment"]
        .as_str()
        .unwrap()
        .contains("integrated in closed form"));
    json(&run(&[
        "information",
        FREM,
        EVENTS,
        "--kind",
        "population_observed_hessian",
    ]));
    let evaluation = json(&run(&["evaluate-population", FREM, EVENTS]));
    assert_eq!(evaluation["frem"]["objective"], "joint_observed_data");
}

/// Issue #512: `simulate` draws what `frem simulate` draws under the experiment named, and asks for
/// the name; its one curve without draws is the prediction at the effects' conditional mean.
#[test]
fn simulate_runs_the_experiment_named() {
    let refused = run(&["simulate", FREM, EVENTS]);
    assert!(
        stderr(&refused).contains("name the experiment"),
        "{}",
        stderr(&refused)
    );
    let ordinary = "fixtures/one_compartment_oral.model.json";
    let refused = run(&[
        "simulate",
        ordinary,
        "fixtures/one_compartment_oral.events.json",
        "--experiment",
        "joint",
    ]);
    assert!(
        stderr(&refused).contains("this model has none"),
        "{}",
        stderr(&refused)
    );

    for (model, events) in [(FREM, EVENTS), (CATEGORICAL, CATEGORICAL_EVENTS)] {
        for experiment in ["joint", "conditional"] {
            let named = [
                "--experiment",
                experiment,
                "--replicates",
                "5",
                "--seed",
                "4",
            ];
            let whole = json(&run(
                &[&["frem", "simulate", model, events], &named[..]].concat()
            ));
            let simulated = json(&run(&[&["simulate", model, events], &named[..]].concat()));
            assert_eq!(simulated["records"], whole["simulation"]["records"]);
            assert_eq!(simulated["frem"]["covariates"], whole["covariates"]);
            assert_eq!(simulated["frem"]["cells"], whole["cells"]);
            assert_eq!(simulated["frem"]["experiment"], whole["experiment"]);
        }
    }

    let at = |experiment: &str| {
        json(&run(&[
            "simulate",
            FREM,
            EVENTS,
            "--experiment",
            experiment,
        ]))
        .as_array()
        .unwrap()
        .clone()
    };
    let drawn = json(&run(&[
        "simulate",
        FREM,
        EVENTS,
        "--experiment",
        "conditional",
        "--replicates",
        "2",
        "--no-random-effects",
        "--no-residual-noise",
    ]));
    let conditional = at("conditional");
    assert!(!conditional.is_empty());
    for row in &conditional {
        let of = drawn["records"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["subject"] == row["subject"] && r["source_row"] == row["source_row"])
            .unwrap();
        let (one, other) = (
            row["prediction"].as_f64().unwrap(),
            of["prediction"].as_f64().unwrap(),
        );
        assert!((one - other).abs() <= 1e-12 * other.abs(), "{one} {other}");
    }
    assert_ne!(conditional, at("joint"));
}

/// Issue #512: a surface of a FREM model's objective is the joint one, and the metric it does not have
/// is refused only where it is asked for.
#[test]
fn a_surface_of_the_joint_objective_is_explored() {
    let directory =
        std::env::temp_dir().join(format!("mantra-frem-explore-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let request = directory.join("explore.json");
    let mut explore = serde_json::json!({
        "schema_version": "mantra.surface-exploration-request/v1alpha2",
        "anchor": {"kind": "model"},
        "axes": [{"target": {"kind": "parameter", "id": "CL"},
                  "range": {"chart_offset": [-0.01, 0.01]}}],
        "nuisance_treatment": {"kind": "held_at_anchor"},
        "evaluands": [{"id": "nll", "kind": "laplace_continuous_observed_nll"}],
        "design": {"kind": "tensor_grid", "points_per_axis": 3},
        "summaries": [],
    });
    let path = request.to_str().unwrap().to_string();
    std::fs::write(&request, explore.to_string()).unwrap();
    let report = json(&run(&["explore", FREM, EVENTS, &path]));
    let objective = json(&run(&["evaluate-population", FREM, EVENTS]))["objective"]
        .as_f64()
        .unwrap();
    let anchor = report["anchor"]["value"].as_f64().unwrap();
    assert!(
        (anchor - objective).abs() < 1e-9 * objective.abs(),
        "{anchor}"
    );

    explore["evaluands"] = serde_json::json!([{"id": "logdet", "kind": "metric_log_determinant",
        "metric": "expected_block_product"}]);
    std::fs::write(&request, explore.to_string()).unwrap();
    let refused = run(&["explore", FREM, EVENTS, &path]);
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains("expected block-product"), "{stderr}");
    std::fs::remove_dir_all(directory).unwrap();
}

/// Issue #512: the residuals of a FREM model are those given each subject's recorded covariates,
/// and the statistics an ordinal covariate leaves undefined are named.
#[test]
fn diagnostics_condition_on_the_recorded_covariates() {
    let report = json(&run(&["diagnostics", FREM, EVENTS]));
    assert_eq!(report["frem"]["subjects"].as_array().unwrap().len(), 6);
    let recorded = |row: &&serde_json::Value| !row["observation"].is_null();
    let rows = report["residuals"].as_array().unwrap();
    assert!(rows
        .iter()
        .filter(recorded)
        .all(|row| row["cwres"].is_f64()));

    // Two subjects have no recorded category, so they have a report in each cell and none of
    // their own; the command the report names gives their cell probabilities.
    let report = json(&run(&["diagnostics", CATEGORICAL, CATEGORICAL_EVENTS]));
    let without: std::collections::BTreeSet<&str> = report["residuals"]
        .as_array()
        .unwrap()
        .iter()
        .filter(recorded)
        .filter(|row| row["cwres"].is_null())
        .map(|row| row["subject"].as_str().unwrap())
        .collect();
    assert_eq!(without.into_iter().collect::<Vec<_>>(), ["S03", "S06"]);
    let command = &report["unavailable_sections"][0]["supported_command"];
    assert_eq!(command, "mantra classify MODEL EVENTS");
    let classified = json(&run(&["classify", CATEGORICAL, CATEGORICAL_EVENTS]));
    assert_eq!(
        classified["subjects"],
        report["mixture"]["classification"]["subjects"]
    );

    let report = json(&run(&[
        "diagnostics",
        "fixtures/frem/linear_ordinal.model.json",
        "fixtures/frem/linear_ordinal.events.json",
    ]));
    let unavailable = report["unavailable_residuals"].as_array().unwrap();
    assert!(
        unavailable.iter().any(|entry| entry["residual"] == "cwres"),
        "{unavailable:?}"
    );
}

const CATEGORICAL: &str = "fixtures/frem/one_compartment_oral_frem_categorical.model.json";
const CATEGORICAL_EVENTS: &str = "fixtures/frem/one_compartment_oral_frem_categorical.events.json";

/// Issue #302: a FREM model with a categorical covariate is supported where a FREM model is,
/// through the same refusals.
#[test]
fn a_categorical_frem_model_runs_where_a_frem_model_does() {
    let refused = run(&["geometry", CATEGORICAL, CATEGORICAL_EVENTS]);
    assert!(!refused.status.success(), "geometry ran on a FREM model");
    assert!(
        stderr(&refused).contains("does not support a FREM model"),
        "{}",
        stderr(&refused)
    );
    let evaluation = json(&run(&[
        "evaluate-population",
        CATEGORICAL,
        CATEGORICAL_EVENTS,
    ]));
    assert_eq!(evaluation["frem"]["categorical"][0]["covariate"], "RACE");
    // A subject with a missing category is the mixture over its cells; one with an observed
    // category is its cell's term alone.
    let classes = |subject: &str| {
        evaluation["subjects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["subject"] == subject)
            .unwrap()["mixture"]["classes"]
            .as_array()
            .unwrap()
            .len()
    };
    assert_eq!((classes("S01"), classes("S03")), (1, 3));
    let fixed_only = run(&[
        "information",
        CATEGORICAL,
        CATEGORICAL_EVENTS,
        "--kind",
        "population_observed_hessian",
    ]);
    assert!(stderr(&fixed_only).contains("population_mixture_laplace_nll_observed_hessian"));
    let information = json(&run(&[
        "information",
        CATEGORICAL,
        CATEGORICAL_EVENTS,
        "--kind",
        "population_mixture_laplace_nll_observed_hessian",
    ]));
    assert!(information["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .any(|name| name.as_str().unwrap().contains("D_RACE_B_CL")));
    let fit = json(&run(&[
        "fit",
        CATEGORICAL,
        CATEGORICAL_EVENTS,
        "--max-iterations",
        "5",
    ]));
    assert_eq!(
        fit["population_evaluation"]["frem"]["categorical"][0]["reference"],
        "W"
    );
}

/// Issue #302: the workflow with a categorical covariate alone, end to end.
#[test]
fn a_categorical_construction_fits_reports_simulates_and_predicts() {
    let directory = std::env::temp_dir().join(format!(
        "mantra-frem-categorical-cli-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let write = |name: &str, value: serde_json::Value| {
        let path = directory.join(name);
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        path.to_str().unwrap().to_string()
    };
    let request = write(
        "construction.json",
        serde_json::json!({
            "schema_version": "mantra.frem-construction-request/v1alpha1",
            "covariates": [],
            "categorical": [{"covariate": "RACE", "reference": "W"}],
            "minimum_cell_subjects": 1
        }),
    );
    let package = directory.join("frem.model.json");
    let package = package.to_str().unwrap();
    let constructed = json(&run(&[
        "frem",
        "construct",
        BASE,
        CATEGORICAL_EVENTS,
        "--request",
        &request,
        "--package",
        package,
        "--overwrite",
    ]));
    assert_eq!(constructed["record"]["cells"].as_array().unwrap().len(), 3);
    let fit = run(&["fit", package, CATEGORICAL_EVENTS, "--max-iterations", "5"]);
    json(&fit);
    let fit_path = directory.join("fit.json");
    std::fs::write(&fit_path, &fit.stdout).unwrap();
    let fit_path = fit_path.to_str().unwrap();
    let report = json(&run(&[
        "frem",
        "report",
        package,
        CATEGORICAL_EVENTS,
        "--fit-result",
        fit_path,
    ]));
    let race = &report["categorical"]["covariates"][0];
    assert_eq!(race["reference"], "W");
    assert_eq!(race["contrasts"].as_array().unwrap().len(), 3);
    assert_eq!(
        report["categorical"]["missing_category_subjects"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let simulated = json(&run(&[
        "frem",
        "simulate",
        package,
        CATEGORICAL_EVENTS,
        "--experiment",
        "joint",
        "--fit-result",
        fit_path,
    ]));
    assert_eq!(simulated["cells"].as_array().unwrap().len(), 6);
    let prediction = write(
        "prediction.json",
        serde_json::json!({
            "schema_version": "mantra.frem-prediction-request/v1alpha1",
            "mode": "retrospective",
            "times": [24.0],
            "replicates": 20,
            "seed": 3
        }),
    );
    let predicted = json(&run(&[
        "frem",
        "predict",
        package,
        CATEGORICAL_EVENTS,
        "--fit-result",
        fit_path,
        "--request",
        &prediction,
    ]));
    assert!(predicted["subjects"]
        .as_array()
        .unwrap()
        .iter()
        .all(|s| s["status"] == "ok" && s["cells"].is_object()));
    std::fs::remove_dir_all(&directory).ok();
}

const ORDINAL: &str = "fixtures/frem/linear_ordinal.model.json";
const ORDINAL_EVENTS: &str = "fixtures/frem/linear_ordinal.events.json";

/// Issue #302: an ordinal covariate under the latent threshold model, end to end.
#[test]
fn an_ordinal_frem_model_fits_reports_simulates_and_predicts() {
    let directory =
        std::env::temp_dir().join(format!("mantra-frem-ordinal-cli-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let evaluation = json(&run(&["evaluate-population", ORDINAL, ORDINAL_EVENTS]));
    let models: Vec<&str> = evaluation["frem"]["categorical"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["model"].as_str().unwrap())
        .collect();
    assert_eq!(models, ["threshold", "threshold"]);
    let information = json(&run(&[
        "information",
        ORDINAL,
        ORDINAL_EVENTS,
        "--kind",
        "population_observed_hessian",
    ]));
    assert!(information["values"].is_array() || information.is_object());
    let fit = run(&["fit", ORDINAL, ORDINAL_EVENTS, "--max-iterations", "3"]);
    json(&fit);
    let fit_path = directory.join("fit.json");
    std::fs::write(&fit_path, &fit.stdout).unwrap();
    let fit_path = fit_path.to_str().unwrap();
    let report = json(&run(&[
        "frem",
        "report",
        ORDINAL,
        ORDINAL_EVENTS,
        "--fit-result",
        fit_path,
    ]));
    assert_eq!(
        report["categorical"]["ordinal"].as_array().unwrap().len(),
        2
    );
    let simulated = json(&run(&[
        "frem",
        "simulate",
        ORDINAL,
        ORDINAL_EVENTS,
        "--experiment",
        "joint",
        "--fit-result",
        fit_path,
    ]));
    assert!(simulated["covariates"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["level"].is_string()));
    let request = directory.join("prediction.json");
    std::fs::write(
        &request,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.frem-prediction-request/v1alpha1",
            "mode": "retrospective",
            "times": [8.0],
            "replicates": 20,
            "seed": 3
        }))
        .unwrap(),
    )
    .unwrap();
    let predicted = json(&run(&[
        "frem",
        "predict",
        ORDINAL,
        ORDINAL_EVENTS,
        "--fit-result",
        fit_path,
        "--request",
        request.to_str().unwrap(),
    ]));
    assert!(predicted["subjects"]
        .as_array()
        .unwrap()
        .iter()
        .all(|s| s["status"] == "ok"));
    std::fs::remove_dir_all(&directory).ok();
}

/// Issue #213: the Louis information is an uncertainty metric of a FREM fit, over the FREM
/// coordinates too, and never a qualified one.
#[test]
fn the_louis_metric_reports_a_frem_fits_uncertainty_unqualified() {
    let directory = std::env::temp_dir().join(format!("mantra-frem-louis-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let request = directory.join("request.json");
    std::fs::write(
        &request,
        r#"{"schema_version": "mantra.parameter-uncertainty-request/v1alpha1",
            "metric_operator": {"complete_data_louis_information":
                {"seed": 1, "chains": 2, "burn_in_sweeps": 20, "draws": 40}}}"#,
    )
    .unwrap();
    let report = json(&run(&[
        "uncertainty",
        FREM,
        EVENTS,
        "--fit-result",
        "fixtures/frem/one_compartment_oral_frem.fit.json",
        "--request",
        request.to_str().unwrap(),
    ]));
    assert_eq!(report["qualification"]["qualified"], false);
    assert!(report["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "metric_monte_carlo"));
    assert!(report["coordinate_matrix_summary"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .any(|name| name == "frem_log_cholesky_3_3"));
    std::fs::remove_dir_all(&directory).ok();
}

/// A diagnostics report of a categorical model has effects by cell, so a subject's metric reads the
/// evaluation, which has the subject in its recorded cell; the refusal says so (issue #512).
#[test]
fn a_subjects_metrics_read_the_evaluation_of_a_categorical_frem_model() {
    let dir = std::env::temp_dir().join(format!("mantra-frem-ebe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let metrics = |command: &str| {
        let report = run(&[command, CATEGORICAL, CATEGORICAL_EVENTS]);
        assert!(report.status.success(), "{}", stderr(&report));
        std::fs::write(dir.join(command), &report.stdout).unwrap();
        let request = dir.join(format!("{command}.request.json"));
        let source = serde_json::json!({"kind": "ebe", "artifact": command, "subject": "S01"});
        let document = serde_json::json!({
            "schema_version": "mantra.derived-metric-request/v1alpha2",
            "target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                "event_side": "after", "end_event_side": "before"},
            "metrics": [{"id": "auc", "kind": "integral"}],
            "population": {"kind": "individual", "source": source},
            "numerics": {"absolute_tolerance": 1e-8, "relative_tolerance": 1e-7,
                "maximum_refinements": 30}
        });
        std::fs::write(&request, serde_json::to_vec(&document).unwrap()).unwrap();
        run(&[
            "metrics",
            CATEGORICAL,
            CATEGORICAL_EVENTS,
            request.to_str().unwrap(),
        ])
    };
    let refused = metrics("diagnostics");
    assert!(
        stderr(&refused).contains("each class or covariate cell"),
        "{}",
        stderr(&refused)
    );
    let read = json(&metrics("evaluate-population"));
    let area = read["results"][0]["metrics"][0]["value"].as_f64().unwrap();
    assert!(area.is_finite() && area > 0.0, "{read}");
    let _ = std::fs::remove_dir_all(&dir);
}
