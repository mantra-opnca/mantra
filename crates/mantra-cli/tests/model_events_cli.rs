//! Issue #194: the CLI surface of model-triggered events. `mantra model-events` writes the trace,
//! the commands taught events carry the generated events' counts in their results, and every other
//! command refuses a model with rules by name.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const MODEL: &str = "validation/model_events/fixtures/rescue.model.json";
const EVENTS: &str = "validation/model_events/fixtures/rescue.events.json";
const THRESHOLD: &str = "validation/model_events/fixtures/threshold.model.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temporary_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mantra-{label}-{}.json", std::process::id()))
}

fn run(command: &str, model: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args([command, model, EVENTS])
        .args(extra)
        .output()
        .unwrap()
}

fn json_of(label: &str, command: &str, model: &str, extra: &[&str]) -> Value {
    let output = temporary_path(label);
    let mut arguments = extra.to_vec();
    let path = output.to_str().unwrap().to_string();
    arguments.extend(["--output", &path]);
    let result = run(command, model, &arguments);
    assert!(
        result.status.success(),
        "{command}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    fs::remove_file(&output).unwrap();
    value
}

#[test]
fn model_events_writes_the_trace_with_provenance_and_counts() {
    let trace = json_of("trace", "model-events", MODEL, &[]);
    assert_eq!(trace["schema"], "mantra.model-event-trace/v1alpha1");
    assert_eq!(trace["counts"]["emitted"], 1);
    assert_eq!(trace["counts"]["refused"], 0);
    let event = &trace["subjects"][0]["events"][0];
    assert_eq!(event["rule"], "rescue");
    assert_eq!(event["kind"], "dose");
    assert_eq!(event["trigger"]["kind"], "state_start");
    assert_eq!(event["status"], "applied");
    // The event time moves with TRES and ETA_T, and the trace says how.
    assert!(event["time_gradient"]
        .as_array()
        .unwrap()
        .iter()
        .any(|g| g.as_f64() != Some(0.0)));
}

#[test]
fn a_refused_subject_stays_in_the_counts_with_its_reason() {
    // The rescue event at 8 h ties with the observation at 8 h.
    let mut model: Value = serde_json::from_slice(&fs::read(root().join(MODEL)).unwrap()).unwrap();
    model["scientific_model"]["model_events"][0]["events"][0]["delay"] =
        serde_json::json!({"source": "literal", "value": 8.0});
    let path = temporary_path("tied-model");
    fs::write(&path, serde_json::to_vec(&model).unwrap()).unwrap();
    let trace = json_of("tied-trace", "model-events", path.to_str().unwrap(), &[]);
    fs::remove_file(&path).unwrap();
    assert_eq!(trace["counts"]["refused"], 1);
    assert_eq!(trace["counts"]["subjects"], 1);
    let refusal = trace["subjects"][0]["refusal"].as_str().unwrap();
    assert!(refusal.contains("is not declared"), "{refusal}");
}

#[test]
fn evaluate_population_and_simulate_carry_the_counts() {
    let evaluation = json_of("evaluation", "evaluate-population", MODEL, &[]);
    assert_eq!(evaluation["model_events"]["counts"]["applied"], 1);
    assert_eq!(
        evaluation["model_events"]["objective_name"],
        "LaplaceContinuous"
    );
    let simulation = json_of(
        "simulation",
        "simulate",
        MODEL,
        &["--seed", "1", "--replicates", "2"],
    );
    assert_eq!(simulation["model_events"]["counts"]["emitted"], 1);
}

#[test]
fn a_command_not_taught_events_refuses_by_name() {
    let result = run("diagnostics", MODEL, &[]);
    assert!(!result.status.success());
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        error.contains("does not support a model with `model_events`") && error.contains("#194"),
        "{error}"
    );
}

/// Issue #326: a fit of a threshold trigger runs, and its result says how far each crossing at
/// the estimates and modes is from the tangency band.
#[test]
fn a_fit_of_a_threshold_trigger_records_its_transversality() {
    let events = temporary_path("threshold-events");
    let mut records = Vec::new();
    for subject in 1..=4 {
        records.push(
            serde_json::json!({"subject": subject.to_string(), "time": 0.0,
            "order": 0, "source_row": records.len(), "kind": "dose", "administration": "iv",
            "amount": 100.0}),
        );
        // The fixture's own predictions at its values (a 60 mg dose each time `A` falls to 20),
        // a few percent apart by subject: data the model fits.
        let predicted = [
            74.0818, 54.8812, 30.1194, 66.1196, 26.8822, 43.718, 71.0976, 63.4561,
        ];
        for (time, prediction) in [1.0, 2.0, 4.0, 6.0, 9.0, 12.0, 15.0, 20.0]
            .into_iter()
            .zip(predicted)
        {
            let value: f64 = prediction * (1.0 + 0.03 * (f64::from(subject) - 2.5));
            records.push(
                serde_json::json!({"subject": subject.to_string(), "time": time,
                "order": 1, "source_row": records.len(), "kind": "observation",
                "value": value}),
            );
        }
    }
    fs::write(
        &events,
        serde_json::json!({"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records})
        .to_string(),
    )
    .unwrap();
    let output = temporary_path("threshold-fit");
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["fit", THRESHOLD])
        .arg(&events)
        .args(["--max-iterations", "2", "--no-uncertainty", "--output"])
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let fitted: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    let summary = &fitted["model_events"];
    assert!(
        summary["min_transversality"].as_f64().unwrap() > 1e-6,
        "{summary}"
    );
    let _ = fs::remove_file(events);
    let _ = fs::remove_file(output);
}

/// Issue #326: the single-level `mantra fit` went straight to the library's fit without reading
/// the events table, so these ran on a model with rules.
#[test]
fn a_fit_outside_the_verified_table_is_refused_by_name() {
    for optimizer in ["lbfgs", "bfgs", "natural-gradient"] {
        let result = run(
            "fit",
            MODEL,
            &["--optimizer", optimizer, "--no-uncertainty"],
        );
        assert!(!result.status.success(), "{optimizer} ran");
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(
            error.contains(&format!("the `{optimizer}` optimizer"))
                && error.contains("not verified with model-triggered events"),
            "{error}"
        );
    }
    let prior = temporary_path("events-prior");
    fs::write(
        &prior,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.population-prior/v1alpha1",
            "factors": [{"kind": "scalar", "parameter": "K", "measure": "natural",
                         "family": {"kind": "normal", "mean": 0.3, "dispersion": {"sd": 0.1}},
                         "support": "truncate_to_parameter_domain"}]
        }))
        .unwrap(),
    )
    .unwrap();
    let result = run(
        "fit",
        MODEL,
        &[
            "--population-prior",
            prior.to_str().unwrap(),
            "--no-uncertainty",
        ],
    );
    fs::remove_file(&prior).unwrap();
    assert!(!result.status.success());
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(error.contains("a population prior"), "{error}");
    let request = temporary_path("events-pipeline");
    fs::write(
        &request,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.fit-pipeline-request/v1alpha1",
            "stages": [{"id": "laplace", "optimizer": "rtr"}]
        }))
        .unwrap(),
    )
    .unwrap();
    let result = run("fit-pipeline", MODEL, &[request.to_str().unwrap()]);
    fs::remove_file(&request).unwrap();
    assert!(!result.status.success());
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(
        error.contains("does not support a model with `model_events`"),
        "{error}"
    );
}

/// Issue #326: what a simulation's guards read and the draws it is given are checked by name.
#[test]
fn simulate_checks_guard_reads_and_supplied_draws_by_name() {
    let bad = run(
        "simulate",
        MODEL,
        &["--guard-reads", "observed", "--seed", "1"],
    );
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains("`prediction` or `measured`"), "{stderr}");

    let draws = temporary_path("draws");
    fs::write(
        &draws,
        serde_json::json!({
            "schema": "mantra.simulation-draws/v1alpha1",
            "subjects": [{"subject": "1",
                          "random_effects": {"ETA_K": 0.1, "ETA_T": -0.1},
                          "residuals": [{"time": 3.0, "endpoint": "DV",
                                         "kind": "measured", "value": 4.0}]}]
        })
        .to_string(),
    )
    .unwrap();
    let path = draws.to_str().unwrap();
    let replicated = run(
        "simulate",
        MODEL,
        &["--supplied-draws", path, "--replicates", "2"],
    );
    assert!(!replicated.status.success());
    let stderr = String::from_utf8_lossy(&replicated.stderr);
    assert!(stderr.contains("one realization"), "{stderr}");

    // One replicate: the supplied random effects are used and the measured draw replaces the
    // record's at 3 h; the report records the subject's generated events.
    let report = json_of("drawn", "simulate", MODEL, &["--supplied-draws", path]);
    let records = report["records"].as_array().unwrap();
    assert!(records
        .iter()
        .all(|r| r["eta"] == serde_json::json!([0.1, -0.1])));
    let at_three = records.iter().find(|r| r["time"] == 3.0).unwrap();
    assert_eq!(at_three["simulated_observation"], 4.0);
    assert_eq!(report["model_events"][0]["subject"], "1");
    let _ = fs::remove_file(draws);
}
