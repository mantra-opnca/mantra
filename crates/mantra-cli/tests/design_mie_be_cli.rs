//! Issue #237: `mantra design-mie-be` reads the analysis package and the design request, and the
//! truths, templates and scenario the request names beside it; it writes the report the library
//! computes, each study it simulated, and a checkpoint a second run resumes from to the same
//! report. One small candidate, one truth and one study per arm keep it within `just check`; the
//! paper-sized runs are the on-demand calibration (`validation/mie_bioequivalence`).

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/mie_bioequivalence/fixtures")
}

fn absolute(name: &Value) -> Value {
    json!(fixtures().join(name.as_str().unwrap()).to_str().unwrap())
}

/// The smoke request cut to two small candidates, its null truth, one study, and a geometric and a
/// SIR arm of a few draws each: the 8-subject sparse candidate's uncertainty is unqualified in both
/// arms and the 12-subject rich one's is analysed. Every path it names is made absolute, since the request is
/// written outside the fixture directory.
fn small_request() -> Value {
    let mut request: Value =
        serde_json::from_slice(&fs::read(fixtures().join("design_smoke.request.json")).unwrap())
            .unwrap();
    request["candidates"] = json!([
        {"id": "n8", "subjects_per_sequence": [4, 4],
         "schedule": [0.5, 1.0, 2.0, 4.0, 8.0, 24.0]},
        {"id": "n12", "subjects_per_sequence": [6, 6],
         "schedule": [0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0, 9.0, 12.0, 24.0]}
    ]);
    let truth = request["truths"][0].clone();
    request["truths"] = json!([truth]);
    request["truths"][0]["model"] = absolute(&request["truths"][0]["model"]);
    request["design_template"] = absolute(&request["design_template"]);
    request["analysis"]["scenario"] = absolute(&request["analysis"]["scenario"]);
    request["replicates"] = json!(1);
    request["identifiability"]["virtual_subjects"] = json!(20);
    request["arms"] = json!([
        {"id": "geometric", "provider": {"kind": "geometric", "draws": 20}},
        {"id": "sir", "provider": {"kind": "sir", "request": {
            "schema_version": "mantra.sir-request/v1alpha1",
            "proposal_source": "expected_product_geometry",
            "schedule": [{"candidates": 40, "resamples": 20}]
        }}}
    ]);
    request
}

fn design(request: &Path, extra: &[&Path], flags: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
    command
        .arg("design-mie-be")
        .arg(fixtures().join("analysis.model.json"))
        .arg(request)
        .args(flags);
    for (flag, path) in ["--checkpoint", "--studies", "--output"].iter().zip(extra) {
        command.arg(flag).arg(path);
    }
    command.output().unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn a_design_run_writes_its_studies_and_resumes_from_its_checkpoint_to_the_same_report() {
    let dir = std::env::temp_dir().join(format!("mantra-design-mie-be-cli-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let studies = dir.join("studies");
    fs::create_dir_all(&studies).unwrap();
    let request = dir.join("request.json");
    fs::write(&request, serde_json::to_vec(&small_request()).unwrap()).unwrap();
    let checkpoint = dir.join("checkpoint.ndjson");
    let first = dir.join("first.json");
    let output = design(
        &request,
        &[&checkpoint, &studies, &first],
        &["--threads", "2"],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let report: Value = serde_json::from_slice(&fs::read(&first).unwrap()).unwrap();
    assert_eq!(
        report["schema_version"],
        "mantra.mie-bioequivalence-design-report/v1alpha1"
    );
    let outcomes = report["outcomes"].as_array().unwrap();
    assert_eq!(outcomes.len(), 4, "one study per candidate and arm");
    let status = |candidate: &str| -> Vec<&str> {
        outcomes
            .iter()
            .filter(|o| o["candidate"] == candidate)
            .map(|o| o["status"].as_str().unwrap())
            .collect()
    };
    assert_eq!(status("n8"), ["uncertainty_unqualified"; 2]);
    assert_eq!(status("n12"), ["analysed"; 2]);
    // The fingerprint of the inputs (issue #238), then one line per outcome.
    let lines = fs::read_to_string(&checkpoint).unwrap();
    assert!(lines.lines().next().unwrap().contains("checkpoint_of"));
    assert_eq!(lines.lines().count(), 5, "each outcome is checkpointed");
    for candidate in ["n8", "n12"] {
        assert!(studies
            .join(format!("{candidate}.low_080.0000.events.json"))
            .is_file());
    }

    // Resumed: every outcome is read back and nothing is simulated again.
    let resumed_studies = dir.join("resumed-studies");
    fs::create_dir_all(&resumed_studies).unwrap();
    let second = dir.join("second.json");
    let output = design(&request, &[&checkpoint, &resumed_studies, &second], &[]);
    assert!(output.status.success(), "{}", stderr(&output));
    let mut resumed: Value = serde_json::from_slice(&fs::read(&second).unwrap()).unwrap();
    let mut fresh = report.clone();
    for value in [&mut resumed, &mut fresh] {
        value["threads"] = Value::Null;
    }
    assert_eq!(resumed, fresh);
    assert_eq!(fs::read_dir(&resumed_studies).unwrap().count(), 0);

    // A checkpoint of other inputs is refused by name (issue #238): here, another request.
    let other = dir.join("other.request.json");
    let mut changed: Value = serde_json::from_slice(&fs::read(&request).unwrap()).unwrap();
    changed["seed"] = Value::from(changed["seed"].as_u64().unwrap_or(0) + 1);
    fs::write(&other, serde_json::to_vec(&changed).unwrap()).unwrap();
    let output = design(&other, &[&checkpoint, &resumed_studies, &second], &[]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("other inputs"),
        "{}",
        stderr(&output)
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_design_request_it_cannot_evaluate_and_a_missing_truth_are_refused_by_name() {
    let dir = std::env::temp_dir().join(format!(
        "mantra-design-mie-be-cli-refused-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let mut descending = small_request();
    descending["candidates"][0]["schedule"] = json!([2.0, 1.0]);
    let path = dir.join("descending.json");
    fs::write(&path, serde_json::to_vec(&descending).unwrap()).unwrap();
    let output = design(&path, &[], &[]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("ascending"), "{}", stderr(&output));

    let mut missing = small_request();
    missing["truths"][0]["model"] = json!("absent.model.json");
    let path = dir.join("missing.json");
    fs::write(&path, serde_json::to_vec(&missing).unwrap()).unwrap();
    let output = design(&path, &[], &[]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("truth `low_080`"),
        "{}",
        stderr(&output)
    );
    fs::remove_dir_all(&dir).unwrap();
}
