//! Issue #225: `mantra objective-decomposition` reads what `evaluate-population` and `fit` write,
//! reports the decomposition as tables and as JSON, and compares two inputs only where their data
//! and objective are the same, aligning endpoints by their records.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.model.json";
const INITIAL: &str =
    "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint_initial.model.json";
const EVENTS: &str =
    "validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "mantra-objective-decomposition-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn mantra(args: &[&std::ffi::OsStr]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn ok(output: Output) -> Output {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn evaluate(model: &str, events: &Path, out: &Path) {
    ok(mantra(&[
        "evaluate-population".as_ref(),
        model.as_ref(),
        events.as_os_str(),
        "--output".as_ref(),
        out.as_os_str(),
    ]));
}

fn report_json(input: &Path, against: Option<&Path>) -> Output {
    let mut args: Vec<&std::ffi::OsStr> = vec![
        "objective-decomposition".as_ref(),
        input.as_os_str(),
        "--format".as_ref(),
        "json".as_ref(),
        "--subjects".as_ref(),
        "all".as_ref(),
    ];
    if let Some(against) = against {
        args.push("--against".as_ref());
        args.push(against.as_os_str());
    }
    mantra(&args)
}

fn parse(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn an_evaluation_reports_its_endpoint_and_shared_terms_as_json_and_as_tables() {
    let scratch = Scratch::new("evaluation");
    let evaluation = scratch.path("evaluation.json");
    evaluate(MODEL, &root().join(EVENTS), &evaluation);
    let report = parse(&ok(report_json(&evaluation, None)));
    assert_eq!(
        report["schema_version"],
        "mantra.objective-decomposition-report/v1alpha1"
    );
    assert_eq!(report["input"]["kind"], "population_evaluation");
    assert_eq!(report["status"], "available");
    let endpoints = report["population"]["endpoints"].as_array().unwrap();
    assert_eq!(endpoints.len(), 2);
    for endpoint in endpoints {
        assert!(endpoint["fingerprint"]["records_digest"].is_string());
    }
    assert!(report["population"]["reconciliation"]["within_tolerance"]
        .as_bool()
        .unwrap());
    assert_eq!(report["units"].as_array().unwrap().len(), 12);
    assert_eq!(report["units_total"], 12);
    // The population total is the evaluation's objective, bit for bit.
    let raw: Value = serde_json::from_slice(&fs::read(&evaluation).unwrap()).unwrap();
    assert_eq!(report["population"]["total_nll"], raw["objective"]);

    let text = ok(mantra(&[
        "objective-decomposition".as_ref(),
        evaluation.as_os_str(),
    ]));
    let text = String::from_utf8(text.stdout).unwrap();
    assert!(text.contains("OFV = 2 NLL"), "{text}");
    assert!(
        text.contains("conditional data NLL at the joint mode"),
        "{text}"
    );
    assert!(text.contains("random_effect_prior (subject)"), "{text}");
    assert!(text.contains("laplace_correction (subject)"), "{text}");
}

#[test]
fn a_fit_bundle_reports_its_path_and_compares_with_an_evaluation_of_another_model() {
    let scratch = Scratch::new("fit");
    let bundle = scratch.path("bundle");
    ok(mantra(&[
        "fit".as_ref(),
        INITIAL.as_ref(),
        EVENTS.as_ref(),
        "--max-iterations".as_ref(),
        "4".as_ref(),
        "--no-uncertainty".as_ref(),
        "--bundle".as_ref(),
        bundle.as_os_str(),
    ]));
    let report = parse(&ok(report_json(&bundle, None)));
    assert_eq!(report["input"]["kind"], "fit_result");
    assert!(report["input"]["bundle_id"].is_string());
    let path = &report["path"];
    assert_eq!(path["trace_kind"], "optimizer_iterations");
    assert!(path["accepted_points"].as_u64().unwrap() > 0);
    for transition in path["transitions"].as_array().unwrap() {
        assert_eq!(transition["within_tolerance"], true, "{transition}");
    }

    // The same data under another model: compared, the model difference marked.
    let evaluation = scratch.path("evaluation.json");
    evaluate(MODEL, &root().join(EVENTS), &evaluation);
    let compared = parse(&ok(report_json(&bundle, Some(&evaluation))));
    let comparison = &compared["comparison"];
    assert_eq!(comparison["model_differs"], true);
    assert_eq!(comparison["same_units"], true);
    let delta = comparison["delta_total_nll"].as_f64().unwrap();
    let total = comparison["total_nll"].as_f64().unwrap();
    let against = comparison["against_total_nll"].as_f64().unwrap();
    assert_eq!(delta, total - against);
    for endpoint in comparison["endpoints"].as_array().unwrap() {
        assert_eq!(endpoint["endpoint"], endpoint["against_endpoint"]);
        assert_eq!(endpoint["likelihood_differs"], false);
    }
}

#[test]
fn inputs_on_different_data_are_refused() {
    let scratch = Scratch::new("refusal");
    let evaluation = scratch.path("evaluation.json");
    evaluate(MODEL, &root().join(EVENTS), &evaluation);
    // The same events with one observation changed: a different event fingerprint.
    let mut events: Value =
        serde_json::from_slice(&fs::read(root().join(EVENTS)).unwrap()).unwrap();
    let record = events["records"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["kind"] == "observation")
        .unwrap();
    let value = record["value"].as_f64().unwrap();
    record["value"] = Value::from(value * 1.01);
    let changed = scratch.path("changed.events.json");
    fs::write(&changed, serde_json::to_vec(&events).unwrap()).unwrap();
    let other = scratch.path("other.json");
    evaluate(MODEL, &changed, &other);
    let refused = report_json(&evaluation, Some(&other));
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr);
    assert!(message.contains("different data"), "{message}");
}
