//! `classify` (the posterior class of each subject under a `population_mixture`) and `decode` (the
//! hidden-state posterior of a `hidden_markov_likelihood`), checked against the identities their
//! reports must satisfy: probabilities sum to one, the reported class is the most probable one,
//! the class counts are the tally of those classes, and a state's expected occupancy is the sum of
//! its smoothed probabilities.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MIXTURE_MODEL: &str = "validation/population_mixture/fixtures/two_class_recovery.model.json";
const ORAL_EVENTS: &str = "fixtures/one_compartment_oral.events.json";
const HMM_MODEL: &str = "validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json";
const HMM_EVENTS: &str = "validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-decoding-cli-{label}-{}",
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

fn succeeded(args: &[&str]) -> Output {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn failure_of(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(!output.status.success(), "{args:?} should have failed");
    String::from_utf8(output.stderr).unwrap()
}

fn read_json(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn probabilities(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_f64().unwrap())
        .collect()
}

fn assert_distribution(p: &[f64], what: &str) {
    assert!(p.iter().all(|&x| (0.0..=1.0).contains(&x)), "{what}: {p:?}");
    let sum: f64 = p.iter().sum();
    assert!((sum - 1.0).abs() < 1e-12, "{what} sums to {sum}");
}

#[test]
fn classify_reports_a_distribution_over_classes_and_the_class_it_ranks_first() {
    let dir = scratch("classify");
    let out = dir.join("classes.json");
    succeeded(&[
        "classify",
        MIXTURE_MODEL,
        ORAL_EVENTS,
        "--output",
        out.to_str().unwrap(),
    ]);
    let report = read_json(&out);
    assert_eq!(report["mixture"], "COHORT");
    let classes: Vec<&str> = report["classes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    assert_eq!(classes, ["SLOW", "FAST"]);
    let subjects = report["subjects"].as_array().unwrap();
    assert_eq!(subjects.len(), 2);
    let mut tally = std::collections::BTreeMap::<String, u64>::new();
    for subject in subjects {
        let posterior = subject["posterior_probabilities"].as_object().unwrap();
        let values: Vec<f64> = classes
            .iter()
            .map(|c| posterior[*c].as_f64().unwrap())
            .collect();
        assert_distribution(&values, subject["subject"].as_str().unwrap());
        // The reported class is the most probable one.
        let best = classes[values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0];
        assert_eq!(subject["map_class"], best);
        *tally.entry(best.to_string()).or_default() += 1;
    }
    // The counts are the tally of those classes, and count every subject once.
    for class in &classes {
        assert_eq!(
            report["class_counts"][*class].as_u64().unwrap_or(0),
            tally.get(*class).copied().unwrap_or(0),
            "{class}"
        );
    }
    assert_eq!(
        report["class_counts"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| v.as_u64().unwrap())
            .sum::<u64>(),
        2
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn classify_bundle_carries_the_report_and_verifies() {
    let dir = scratch("classify_bundle");
    let bundle = dir.join("bundle");
    let args = [
        "classify",
        MIXTURE_MODEL,
        ORAL_EVENTS,
        "--bundle",
        bundle.to_str().unwrap(),
    ];
    // Without --output the manifest is printed and the report travels in the bundle.
    let printed: Value = serde_json::from_slice(&succeeded(&args).stdout).unwrap();
    let manifest = read_json(bundle.join("manifest.json"));
    assert_eq!(printed, manifest);
    assert_eq!(manifest["command"], "mixture-classification");
    assert_eq!(manifest["status"], "success");
    assert_eq!(manifest["warnings_count"], 0);
    assert_eq!(manifest["failures_count"], 0);
    let artifacts = manifest["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 1);
    assert_eq!(artifacts[0]["name"], "mixture-classification");
    assert_eq!(artifacts[0]["path"], "mixture-classification.json");
    assert_eq!(artifacts[0]["kind"], "mixture_classification_report");
    let in_bundle = read_json(bundle.join("mixture-classification.json"));

    // The same report the command writes without a bundle.
    let direct = dir.join("direct.json");
    succeeded(&[
        "classify",
        MIXTURE_MODEL,
        ORAL_EVENTS,
        "--output",
        direct.to_str().unwrap(),
    ]);
    assert_eq!(in_bundle, read_json(direct));

    let verified: Value =
        serde_json::from_slice(&succeeded(&["verify-bundle", bundle.to_str().unwrap()]).stdout)
            .unwrap();
    assert_eq!(verified["valid"], true);
    assert_eq!(verified["verified_files"], 4);

    // An existing bundle is not replaced unless asked.
    let stderr = failure_of(&args);
    assert!(stderr.contains("already exists"), "{stderr}");
    let mut again = args.to_vec();
    again.push("--overwrite");
    succeeded(&again);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn classify_refuses_a_model_that_declares_no_mixture() {
    let stderr = failure_of(&[
        "classify",
        "fixtures/one_compartment_oral.model.json",
        ORAL_EVENTS,
    ]);
    assert!(
        stderr.contains(
            "classify requires a model declaring population_mixture (or gauss_hermite_cohort, \
             which desugars into one)"
        ),
        "{stderr}"
    );
}

#[test]
fn decode_state_probabilities_are_distributions_and_occupancy_is_their_sum() {
    let dir = scratch("decode");
    let out = dir.join("decoded.json");
    succeeded(&[
        "decode",
        HMM_MODEL,
        HMM_EVENTS,
        "--output",
        out.to_str().unwrap(),
    ]);
    let report = read_json(&out);
    assert_eq!(
        report["schema_version"],
        "mantra.state-decoding-report/v1alpha1"
    );
    let endpoint = &report["endpoints"][0];
    assert_eq!(endpoint["endpoint"], "SEIZURES");
    assert_eq!(endpoint["states"], serde_json::json!(["calm", "cluster"]));
    let states = endpoint["states"].as_array().unwrap().len();

    let mut records_total = 0usize;
    let mut occupancy_total = vec![0.0; states];
    for subject in endpoint["subjects"].as_array().unwrap() {
        let mut smoothed_sum = vec![0.0; states];
        let records = subject["records"].as_array().unwrap();
        for record in records {
            for kind in ["predicted", "filtered", "smoothed"] {
                assert_distribution(&probabilities(&record[kind]), kind);
            }
            for (sum, p) in smoothed_sum
                .iter_mut()
                .zip(probabilities(&record["smoothed"]))
            {
                *sum += p;
            }
            assert!(
                endpoint["states"]
                    .as_array()
                    .unwrap()
                    .contains(&record["viterbi"]),
                "{record}"
            );
        }
        // Expected occupancy is the sum of the smoothed probabilities over the subject's records.
        let occupancy = probabilities(&subject["expected_occupancy"]);
        for (reported, summed) in occupancy.iter().zip(&smoothed_sum) {
            assert!((reported - summed).abs() < 1e-9, "{reported} vs {summed}");
        }
        records_total += records.len();
        for (total, p) in occupancy_total.iter_mut().zip(&occupancy) {
            *total += p;
        }
    }
    let summary = &endpoint["summary"];
    assert_eq!(
        summary["scored_records"].as_u64().unwrap() as usize,
        records_total
    );
    for (reported, summed) in probabilities(&summary["expected_occupancy"])
        .iter()
        .zip(&occupancy_total)
    {
        assert!((reported - summed).abs() < 1e-8, "{reported} vs {summed}");
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn decode_seed_moves_only_the_randomised_pseudo_residuals() {
    let dir = scratch("decode_seed");
    let decode = |seed: &str, label: &str| -> Value {
        let out = dir.join(format!("{label}.json"));
        succeeded(&[
            "decode",
            HMM_MODEL,
            HMM_EVENTS,
            "--seed",
            seed,
            "--output",
            out.to_str().unwrap(),
        ]);
        read_json(out)
    };
    let a = decode("11", "a");
    let again = decode("11", "again");
    let b = decode("12", "b");
    assert_eq!(a, again, "a seed fixes the report");

    let first = |report: &Value| report["endpoints"][0]["subjects"][0]["records"][0].clone();
    let (ra, rb) = (first(&a), first(&b));
    // Discrete emissions are randomised within a jump: the seed changes the pseudo-residual ...
    assert_ne!(ra["pseudo_residual"], rb["pseudo_residual"]);
    // ... and nothing the data determine.
    for key in ["predicted", "filtered", "smoothed", "viterbi", "prediction"] {
        assert_eq!(ra[key], rb[key], "{key}");
    }
    let _ = fs::remove_dir_all(dir);
}

/// Issue #512: a subject of a mixture has a mode and a curve in each class and none of its own, so a
/// command that runs a subject once says that, and names the commands that take the classes.
#[test]
fn a_command_that_runs_a_subject_once_refuses_a_mixture_by_name() {
    let dir = scratch("once");
    let write = |name: &str, value: Value| {
        let path = dir.join(name);
        fs::write(&path, value.to_string()).unwrap();
        path.to_str().unwrap().to_string()
    };
    let window = serde_json::json!({"start": 0.0, "end": 12.0});
    let metrics = write(
        "metrics.json",
        serde_json::json!({
            "schema_version": "mantra.derived-metric-request/v1alpha1",
            "target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": window,
                "event_side": "after", "end_event_side": "before"},
            "metrics": [{"id": "maximum", "kind": "maximum"}],
            "population": {"kind": "typical"},
        }),
    );
    let outputs = write(
        "outputs.json",
        serde_json::json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": {"kind": "typical_for_subject"},
            "schedule": {"kind": "times", "values": [4.0], "event_side": "after"},
            "row_quantities": [{"id": "prediction",
                "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}],
        }),
    );
    for (command, request) in [("metrics", &metrics), ("outputs", &outputs)] {
        let stderr = failure_of(&[command, MIXTURE_MODEL, ORAL_EVENTS, request]);
        assert!(
            stderr.contains("a curve in each class") && stderr.contains("mantra diagnostics"),
            "{stderr}"
        );
        assert!(!stderr.contains("__"), "{stderr}");
    }

    let mut mixed = read_json(root().join(HMM_MODEL));
    mixed["scientific_model"]["population_mixture"] = serde_json::json!({
        "id": "KIND", "classes": [{"id": "A"}, {"id": "B"}],
        "weights": {"kind": "fixed", "values": [0.5, 0.5]},
    });
    let mixed = write("mixed.json", mixed);
    let stderr = failure_of(&["decode", &mixed, HMM_EVENTS]);
    assert!(
        stderr.contains("mantra diagnostics MODEL EVENTS"),
        "{stderr}"
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn decode_refuses_a_model_without_a_hidden_chain_and_a_fit_result_that_is_not_one() {
    let stderr = failure_of(&[
        "decode",
        "fixtures/one_compartment_oral.model.json",
        ORAL_EVENTS,
    ]);
    assert!(
        stderr.contains("decode needs a model with a hidden_markov_likelihood endpoint"),
        "{stderr}"
    );

    let dir = scratch("decode_fit");
    let not_a_fit = dir.join("fit.json");
    fs::write(&not_a_fit, b"[1, 2, 3]").unwrap();
    let stderr = failure_of(&[
        "decode",
        HMM_MODEL,
        HMM_EVENTS,
        "--fit-result",
        not_a_fit.to_str().unwrap(),
    ]);
    assert!(stderr.contains("parse"), "{stderr}");
    assert!(stderr.contains("fit.json"), "{stderr}");
    let _ = fs::remove_dir_all(dir);
}
