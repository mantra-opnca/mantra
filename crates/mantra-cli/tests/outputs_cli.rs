//! Issue #100: `mantra outputs` reads declared model outputs at selected records and times; the
//! request is a separate artifact, so it never changes the model hash or event fingerprint, and
//! the fitted-mode context is wired to the exact `evaluate-population` JSON.

use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const MODEL: &str = "fixtures/one_compartment_oral.model.json";
const EVENTS: &str = "fixtures/one_compartment_oral.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn temp(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "mantra-outputs-{label}-{}.json",
        std::process::id()
    ))
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn outputs(label: &str, request: Value, extra: &[&str]) -> (Output, PathBuf) {
    let request_path = temp(&format!("{label}-request"));
    fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    let output = temp(label);
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["outputs", MODEL, EVENTS])
        .arg(&request_path)
        .args(extra)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    fs::remove_file(request_path).unwrap();
    (result, output)
}

fn read(path: &PathBuf) -> Value {
    let value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    fs::remove_file(path).unwrap();
    value
}

fn request(context: Value, time: f64) -> Value {
    json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": context,
        "schedule": {"kind": "times", "values": [time], "event_side": "after"},
        "row_quantities": [
            {"id": "eta_cl", "source": {"kind": "random_effect", "effect": "ETA_CL"}},
            {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}],
    })
}

#[test]
fn a_request_change_keeps_model_and_event_identity() {
    let typical = json!({"kind": "typical_for_subject"});
    let (a, pa) = outputs("a", request(typical.clone(), 2.0), &[]);
    let (b, pb) = outputs("b", request(typical, 3.0), &[]);
    assert!(a.status.success() && b.status.success());
    let (a, b) = (read(&pa), read(&pb));
    assert_eq!(a["model_hash"], b["model_hash"]);
    assert_eq!(a["event_fingerprint"], b["event_fingerprint"]);
    assert_ne!(a["request_hash"], b["request_hash"]);
    assert_eq!(a["failed_rows"], 0);
}

#[test]
fn conditional_modes_use_the_evaluate_population_json() {
    let evaluation = temp("evaluation");
    let result = mantra(&[
        "evaluate-population",
        MODEL,
        EVENTS,
        "--output",
        evaluation.to_str().unwrap(),
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let modes = json!({"kind": "conditional_modes", "source": "population_evaluation"});
    let (run, path) = outputs(
        "modes",
        request(modes.clone(), 2.0),
        &["--evaluation", evaluation.to_str().unwrap()],
    );
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report = read(&path);
    let evaluated: Value = serde_json::from_slice(&fs::read(&evaluation).unwrap()).unwrap();
    let eta_cl_first = report["rows"][0]["values"][0]["value"].as_f64().unwrap();
    assert_eq!(
        eta_cl_first,
        evaluated["subjects"][0]["eta"][0].as_f64().unwrap()
    );
    // Without the evaluation the context is an explicit error, never a recomputation.
    let (missing, missing_path) = outputs("missing", request(modes, 2.0), &[]);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("conditional_modes"));
    let _ = fs::remove_file(missing_path);
    fs::remove_file(evaluation).unwrap();
}

#[test]
fn an_evaluation_from_another_model_or_scenario_is_refused() {
    let evaluation = temp("stamped");
    let result = mantra(&[
        "evaluate-population",
        MODEL,
        EVENTS,
        "--output",
        evaluation.to_str().unwrap(),
    ]);
    assert!(result.status.success());
    let stamped: Value = serde_json::from_slice(&fs::read(&evaluation).unwrap()).unwrap();
    assert!(stamped["source"]["model_hash"].is_string());
    assert!(stamped["source"]["event_fingerprint"].is_string());
    let modes = json!({"kind": "conditional_modes", "source": "population_evaluation"});
    for (field, needle) in [
        ("model_hash", "different model hash"),
        ("event_fingerprint", "different event fingerprint"),
    ] {
        let mut tampered = stamped.clone();
        tampered["source"][field] = json!("deadbeef");
        let path = temp(&format!("tampered-{field}"));
        fs::write(&path, serde_json::to_vec(&tampered).unwrap()).unwrap();
        let (run, out) = outputs(
            field,
            request(modes.clone(), 2.0),
            &["--evaluation", path.to_str().unwrap()],
        );
        assert!(!run.status.success(), "{field} mismatch must be refused");
        assert!(String::from_utf8_lossy(&run.stderr).contains(needle));
        let _ = fs::remove_file(out);
        fs::remove_file(path).unwrap();
    }
    fs::remove_file(evaluation).unwrap();
}

fn run_outputs(
    model: &str,
    events: &str,
    request: &Value,
    evaluation: &PathBuf,
    label: &str,
) -> Value {
    let request_path = temp(&format!("{label}-request"));
    fs::write(&request_path, serde_json::to_vec(request).unwrap()).unwrap();
    let output = temp(label);
    let result = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["outputs", model, events])
        .arg(&request_path)
        .arg("--evaluation")
        .arg(evaluation)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    fs::remove_file(request_path).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    read(&output)
}

#[test]
fn conditional_modes_cover_occasion_and_lumped_models() {
    let dir = "validation/iov_lumped_eta/fixtures";
    let events = format!("{dir}/population.events.json");
    for (name, kappa_effect) in [
        ("initial_occasion", "KAPPA_CL"),
        ("initial_iov_lumped", "ETA_CL_OCC1"),
    ] {
        let model = format!("{dir}/{name}.model.json");
        let evaluation = temp(&format!("{name}-evaluation"));
        let result = mantra(&[
            "evaluate-population",
            &model,
            &events,
            "--output",
            evaluation.to_str().unwrap(),
        ]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let evaluated: Value = serde_json::from_slice(&fs::read(&evaluation).unwrap()).unwrap();
        assert!(evaluated["source"]["model_hash"].is_string());
        let request = json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": {"kind": "conditional_modes", "source": "population_evaluation"},
            "schedule": {"kind": "events", "selector": {"record_classes": ["dose"]}, "record_side": "after"},
            "row_quantities": [
                {"id": "latent", "source": {"kind": "random_effect", "effect": kappa_effect}}],
            "subject_quantities": [
                {"id": "nll", "source": {"kind": "laplace_nll"}},
                {"id": "logdet", "source": {"kind": "hessian_log_determinant"}}],
            "run_quantities": [
                {"id": "objective", "source": {"kind": "population_objective"}}],
        });
        let report = run_outputs(&model, &events, &request, &evaluation, name);
        let first = &evaluated["subjects"][0];
        let subject = first["subject"].as_str().unwrap();
        // The objective is copied, never recomputed.
        assert_eq!(
            report["run_values"][0]["value"].as_f64(),
            evaluated["objective"].as_f64()
        );
        let own = report["subject_values"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["subject"] == subject)
            .unwrap();
        let laplace = first
            .get("laplace_nll")
            .and_then(Value::as_f64)
            .expect("laplace_nll");
        assert_eq!(own["values"][0]["value"].as_f64(), Some(laplace));
        // Rows are read under the occasion group in force at each dose.
        let rows: Vec<&Value> = report["rows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["subject"] == subject)
            .collect();
        assert!(!rows.is_empty());
        for (index, row) in rows.iter().enumerate() {
            assert_eq!(row["occasion_group"].as_u64(), Some(index as u64), "{name}");
        }
        let mode: Vec<f64> = first
            .get("eta")
            .or_else(|| first.get("mode"))
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        if name == "initial_iov_lumped" {
            // eta = [ETA_V, OCC1, OCC2, OCC3]; the row in group g reads only that group's eta.
            assert_eq!(rows[0]["values"][0]["value"].as_f64(), Some(mode[1]));
            assert_eq!(rows[1]["values"][0]["value"].as_f64(), Some(0.0));
            assert!(own["values"][1]["status"] == "ok");
        } else {
            // mode = [ETA_V; KAPPA_CL of each occasion group]: the row in group g reads mode[1 + g].
            for (g, row) in rows.iter().enumerate() {
                assert_eq!(
                    row["values"][0]["value"].as_f64(),
                    Some(mode[1 + g]),
                    "group {g}"
                );
            }
            assert!(own["values"][1]["status"] == "ok");
            assert!(own["values"][1]["value"]
                .as_f64()
                .is_some_and(f64::is_finite));
        }
        fs::remove_file(evaluation).unwrap();
    }
}

#[test]
fn conditional_modes_cover_group_bearing_models() {
    let events = "fixtures/one_compartment_iv_bolus_group_iov.events.json";
    for (name, occasion) in [
        ("one_compartment_iv_bolus_group_only", false),
        ("one_compartment_iv_bolus_group_iov", true),
    ] {
        let model = format!("fixtures/{name}.model.json");
        let evaluation = temp(&format!("{name}-groups"));
        let result = mantra(&[
            "evaluate-population",
            &model,
            events,
            "--output",
            evaluation.to_str().unwrap(),
        ]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let evaluated: Value = serde_json::from_slice(&fs::read(&evaluation).unwrap()).unwrap();
        assert!(evaluated["source"]["model_hash"].is_string());
        let first_group = &evaluated["groups"][0];
        let member = &first_group["subjects"][0];
        let subject = member["subject"].as_str().unwrap();
        let request = json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": {"kind": "conditional_modes", "source": "population_evaluation"},
            "schedule": {"kind": "events", "selector": {"record_classes": ["dose"]}, "record_side": "after"},
            "row_quantities": [
                {"id": "site", "source": {"kind": "random_effect", "effect": "KAPPA_SITE"}},
                {"id": "eta", "source": {"kind": "random_effect", "effect": "ETA_CL"}}],
            "subject_quantities": [{"id": "nll", "source": {"kind": "laplace_nll"}}],
        });
        let report = run_outputs(&model, events, &request, &evaluation, name);
        let rows: Vec<&Value> = report["rows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["subject"] == subject)
            .collect();
        assert!(!rows.is_empty());
        let site = first_group["group"][0].as_f64().unwrap();
        for row in &rows {
            assert_eq!(row["values"][0]["value"].as_f64(), Some(site), "{name}");
            assert_eq!(
                row["values"][1]["value"].as_f64(),
                member["latent"][0].as_f64(),
                "{name}"
            );
        }
        assert_eq!(rows[0].get("occasion_group").is_some(), occasion, "{name}");
        // A group evaluation reports modes only: the NLL is unavailable, never recomputed.
        let own = report["subject_values"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["subject"] == subject)
            .unwrap();
        assert_eq!(own["values"][0]["status"], "unavailable");
        fs::remove_file(evaluation).unwrap();
    }
}

/// Issue #100: `fit --output-trace-request` evaluates the request on the fitted model and writes
/// request and report into the verified bundle. The fitted typical value must differ from the
/// starting one (a trace at the initial estimates would equal the plain `outputs` run), and the
/// conditional-mode rows must be this fit's own modes.
#[test]
fn fit_time_trace_is_evaluated_at_the_fitted_model_and_bundled() {
    let model = "validation/basic/fixtures/simple_initial.model.json";
    let events = "validation/basic/fixtures/simple_population.events.json";
    let request = json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "conditional_modes", "source": "population_evaluation"},
        "schedule": {"kind": "times", "values": [2.0], "event_side": "after"},
        "row_quantities": [
            {"id": "cl", "source": {"kind": "population_parameter", "parameter": "CL"}},
            {"id": "eta_cl", "source": {"kind": "random_effect", "effect": "ETA_CL"}}],
    });
    let request_path = temp("fit-request");
    fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    let bundle = std::env::temp_dir().join(format!("mantra-fit-trace-{}", std::process::id()));
    let _ = fs::remove_dir_all(&bundle);
    let run = mantra(&[
        "fit",
        model,
        events,
        "--max-iterations",
        "5",
        "--no-uncertainty",
        "--output-trace-request",
        request_path.to_str().unwrap(),
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let verified = mantra(&["verify-bundle", bundle.to_str().unwrap()]);
    assert!(
        verified.status.success(),
        "{}",
        String::from_utf8_lossy(&verified.stderr)
    );

    let report: Value =
        serde_json::from_slice(&fs::read(bundle.join("output-traces.json")).unwrap()).unwrap();
    let estimates: Value =
        serde_json::from_slice(&fs::read(bundle.join("estimates.json")).unwrap()).unwrap();
    let bundled_request: Value =
        serde_json::from_slice(&fs::read(bundle.join("output-trace-request.json")).unwrap())
            .unwrap();
    assert_eq!(bundled_request, request);
    let fitted_cl = estimates["model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "CL")
        .unwrap()["value"]
        .as_f64()
        .unwrap();
    assert_ne!(
        fitted_cl, 4.2,
        "the fit must have moved CL for this test to discriminate"
    );
    assert_eq!(
        report["rows"][0]["values"][0]["value"].as_f64().unwrap(),
        fitted_cl
    );
    let subjects = estimates["population_evaluation"]["subjects"]
        .as_array()
        .unwrap();
    let row = &report["rows"][0];
    let subject = subjects
        .iter()
        .find(|s| s["subject"] == row["subject"])
        .unwrap();
    assert_eq!(
        row["values"][1]["value"].as_f64().unwrap(),
        subject["eta"][0].as_f64().unwrap()
    );
    // Plain `outputs` on the source model reports the starting value, not the fitted one.
    let plain = json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": {"kind": "times", "values": [2.0], "event_side": "after"},
        "row_quantities": [
            {"id": "cl", "source": {"kind": "population_parameter", "parameter": "CL"}}],
    });
    let plain_path = temp("fit-plain");
    fs::write(&plain_path, serde_json::to_vec(&plain).unwrap()).unwrap();
    let out = temp("fit-plain-out");
    let ran = mantra(&[
        "outputs",
        model,
        events,
        plain_path.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(ran.status.success());
    assert_eq!(
        read(&out)["rows"][0]["values"][0]["value"]
            .as_f64()
            .unwrap(),
        4.2
    );
    assert_ne!(report["model_hash"], read_hash_of_source(model));
    let _ = fs::remove_file(request_path);
    let _ = fs::remove_file(plain_path);
    fs::remove_dir_all(bundle).unwrap();
}

fn read_hash_of_source(model: &str) -> Value {
    let plain = json!({
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": {"kind": "times", "values": [1.0], "event_side": "after"},
        "row_quantities": [
            {"id": "cl", "source": {"kind": "population_parameter", "parameter": "CL"}}],
    });
    let path = temp("hash-request");
    fs::write(&path, serde_json::to_vec(&plain).unwrap()).unwrap();
    let out = temp("hash-out");
    let ran = mantra(&[
        "outputs",
        model,
        "validation/basic/fixtures/simple_population.events.json",
        path.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(ran.status.success());
    fs::remove_file(path).unwrap();
    read(&out)["model_hash"].clone()
}
