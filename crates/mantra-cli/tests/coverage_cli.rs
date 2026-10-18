//! Command paths the other test files leave unexercised (issue #288's coverage floors): the design
//! command's scenario set, parameter-uncertainty draws and sensitivities; every occasion inner
//! treatment; the smooth-covariate approximation warning; a project path given relative to the
//! working directory.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-coverage-cli-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn succeed(args: &[&str]) -> Output {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

const UNCERTAINTY_MODEL: &str =
    "validation/geometric_uncertainty/fixtures/positive_initial.model.json";
const ORAL_MODEL: &str = "fixtures/one_compartment_oral.model.json";
const ORAL_EVENTS: &str = "fixtures/one_compartment_oral.events.json";
const DECISION_MODEL: &str = "validation/decision/fixtures/decision_oral.model.json";
const DECISION_EVENTS: &str = "validation/decision/fixtures/decision_oral.events.json";

#[test]
fn a_scenario_set_decision_reproduces_the_committed_report_and_a_bare_scenario_is_refused() {
    let dir = scratch("scenarios");
    let out = dir.join("minimax.json");
    succeed(&[
        "design",
        UNCERTAINTY_MODEL,
        ORAL_EVENTS,
        "validation/decision_uncertainty/fixtures/scenario_minimax.decision-request.json",
        "--scenario",
        &format!("alpha={ORAL_MODEL}"),
        "--scenario",
        &format!("beta={UNCERTAINTY_MODEL}"),
        "--output",
        &out.display().to_string(),
    ]);
    let report = read(&out);
    let committed =
        read(&root().join("validation/decision_uncertainty/reports/scenario_minimax.json"));
    let value = |r: &Value| r["candidates"][0]["criteria"][0]["value"].as_f64().unwrap();
    assert!(
        close(value(&report), value(&committed)),
        "{} vs {}",
        value(&report),
        value(&committed)
    );
    let output = mantra(&[
        "design",
        UNCERTAINTY_MODEL,
        ORAL_EVENTS,
        "validation/decision_uncertainty/fixtures/scenario_minimax.decision-request.json",
        "--scenario",
        "alpha",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("ID=MODEL.json"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_decision_over_parameter_draws_reads_the_uncertainty_report_and_reproduces_the_committed_report(
) {
    let dir = scratch("draws");
    let out = dir.join("draws.json");
    succeed(&[
        "design",
        UNCERTAINTY_MODEL,
        ORAL_EVENTS,
        "validation/decision_uncertainty/fixtures/aggregate_expected_over_parameter_draws_none.decision-request.json",
        "--parameter-uncertainty-report",
        "validation/simulation/reports/parameter_uncertainty_source.json",
        "--output",
        &out.display().to_string(),
    ]);
    let report = read(&out);
    let committed = read(&root().join(
        "validation/decision_uncertainty/reports/aggregate_expected_over_parameter_draws_none.json",
    ));
    let selected = |r: &Value| {
        let index = r["selection"]["selected"].as_u64().unwrap() as usize;
        r["candidates"][index]["criteria"][0]["value"]
            .as_f64()
            .unwrap()
    };
    assert!(close(selected(&report), selected(&committed)));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn decision_sensitivities_at_a_point_reproduce_the_committed_report_and_default_to_the_initial_point(
) {
    let dir = scratch("sensitivities");
    let out = dir.join("at-point.json");
    succeed(&[
        "design",
        DECISION_MODEL,
        DECISION_EVENTS,
        "validation/decision_sensitivity/fixtures/amount_60.decision-request.json",
        "--sensitivities",
        "--point",
        "validation/decision_sensitivity/fixtures/amount_60.point.json",
        "--output",
        &out.display().to_string(),
    ]);
    let report = read(&out);
    let committed = read(&root().join("validation/decision_sensitivity/reports/amount_60.json"));
    for (a, b) in report["criteria"]
        .as_array()
        .unwrap()
        .iter()
        .zip(committed["criteria"].as_array().unwrap())
    {
        assert_eq!(a["id"], b["id"]);
        assert!(close(
            a["value"].as_f64().unwrap(),
            b["value"].as_f64().unwrap()
        ));
    }
    // Without `--point`, a decision with no `initial` is refused by name rather than evaluated
    // somewhere.
    let output = mantra(&[
        "design",
        DECISION_MODEL,
        DECISION_EVENTS,
        "validation/decision_sensitivity/fixtures/amount_60.decision-request.json",
        "--sensitivities",
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("needs an explicit point"), "{stderr}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn every_occasion_inner_treatment_runs_by_name() {
    for (treatment, extra) in [
        ("cold-start", &[][..]),
        ("warm-start", &[][..]),
        (
            "inexact-inner",
            &["--inexact-inner-max-iterations", "2"][..],
        ),
    ] {
        let mut args = vec![
            "fit-occasion",
            "fixtures/one_compartment_oral_iov_formulation.model.json",
            "fixtures/one_compartment_oral_iov.events.json",
            "--max-iterations",
            "1",
            "--no-uncertainty",
            "--inner-treatment",
            treatment,
        ];
        args.extend_from_slice(extra);
        let output = succeed(&args);
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert!(
            result["objective"].is_number() || result["final_objective"].is_number(),
            "{treatment}: {result}"
        );
    }
}

#[test]
fn a_smooth_series_covariate_on_a_closed_form_kernel_is_warned_about_once() {
    let output = succeed(&[
        "simulate",
        "validation/covariates_time_varying/fixtures/oracle_smooth_one_compartment_linear.model.json",
        "validation/covariates_time_varying/fixtures/oracle_series.events.json",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(stderr.matches("smooth").count(), 1, "{stderr}");
    assert!(stderr.contains("generic_ode"), "{stderr}");
}

#[test]
fn a_project_path_relative_to_the_working_directory_is_made_absolute() {
    let dir = scratch("relative");
    let project = dir.join("project");
    let p = project.display().to_string();
    succeed(&["project", "init", &p, "--name", "relative"]);
    let output = succeed(&[
        "project",
        "add-model",
        "--project",
        &p,
        ORAL_MODEL,
        "--name",
        "oral",
    ]);
    let recorded: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(
        recorded["revision_id"]
            .as_str()
            .is_some_and(|id| id.starts_with("rev:")),
        "{recorded}"
    );
    let _ = fs::remove_dir_all(&dir);
}
