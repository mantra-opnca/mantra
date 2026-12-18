//! Issue #238: `mantra discriminate` reads two packages, the events and a request, and writes what
//! `mantra-discrimination` computes; what a leaf cannot define is refused by name.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> String {
    format!("validation/model_discrimination/fixtures/{name}")
}

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mantra-discriminate-cli-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir.join(name).to_str().unwrap().to_owned()
}

/// One pair of packages with its events and request, by fixture stem.
#[derive(Clone, Copy)]
struct Case {
    a: &'static str,
    b: &'static str,
    events: &'static str,
    request: &'static str,
}

const ACCELERATORS: Case = Case {
    a: "nested_restricted",
    b: "nested_full",
    events: "pk_weight",
    request: "nested_accelerators_smoke",
};

const NESTED: Case = Case {
    request: "nested_smoke",
    ..ACCELERATORS
};

const SIMPLE: Case = Case {
    a: "linear_a",
    b: "linear_b",
    events: "linear",
    request: "simple_smoke",
};

const ERROR: Case = Case {
    a: "error_additive",
    b: "error_combined",
    events: "pk_weight",
    request: "error_smoke",
};

const ENDPOINT: Case = Case {
    a: "endpoint_a",
    b: "endpoint_b",
    events: "endpoint",
    request: "endpoint_smoke",
};

const OVERLAP: Case = Case {
    a: "nested_full",
    b: "weight_volume",
    events: "pk_weight",
    request: "overlap_smoke",
};

const BOUNDARY: Case = Case {
    a: "boundary_restricted",
    b: "nested_restricted",
    events: "pk_weight",
    request: "boundary_smoke",
};

impl Case {
    /// A request named by an absolute path is read there; any other is a committed fixture.
    fn request_path(self) -> String {
        if Path::new(self.request).is_absolute() {
            self.request.to_owned()
        } else {
            fixture(&format!("{}.request.json", self.request))
        }
    }

    fn run(self, leaf: &str, extra: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(root())
            .args([
                "discriminate",
                leaf,
                &fixture(&format!("{}.model.json", self.a)),
                &fixture(&format!("{}.model.json", self.b)),
                &fixture(&format!("{}.events.json", self.events)),
                &self.request_path(),
            ])
            .args(extra)
            .output()
            .unwrap()
    }

    fn report(self, leaf: &str, extra: &[&str]) -> Value {
        let output = self.run(leaf, extra);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }

    fn refusal(self, leaf: &str, extra: &[&str]) -> String {
        let output = self.run(leaf, extra);
        assert!(!output.status.success(), "`{leaf}` was not refused");
        String::from_utf8_lossy(&output.stderr).into_owned()
    }
}

fn cells(report: &Value) -> Vec<&Value> {
    report["designs"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|design| design["cells"].as_array().unwrap())
        .collect()
}

#[test]
fn check_resolves_the_request_without_fitting() {
    let check = ACCELERATORS.report("check", &[]);
    assert_eq!(
        check["schema_version"],
        "mantra.model-discrimination-check/v1alpha1"
    );
    assert_eq!(check["a"]["coordinates"], 6);
    assert_eq!(check["b"]["coordinates"], 7);
    assert_eq!(check["statistic"]["kind"], "likelihood_ratio");
    assert_eq!(check["statistic"]["degrees_of_freedom"], 1);
    assert_eq!(check["thresholds"][0]["value"], 3.841458820694124);
    let designs = check["designs"].as_array().unwrap();
    assert_eq!(designs[0]["design"], "n12");
    assert_eq!(designs[0]["subjects"], 12);
    // Every cell of every design is fitted by both models; a fixed threshold calibrates nothing.
    let cells = check["cells"].as_array().unwrap();
    let replicates: u64 = cells
        .iter()
        .map(|cell| {
            assert_eq!(cell["calibration_replicates"], 0);
            cell["evaluation_replicates"].as_u64().unwrap()
        })
        .sum();
    assert_eq!(
        check["datasets"].as_u64().unwrap(),
        replicates * designs.len() as u64
    );

    // An empirical threshold has no value before a study, and its scenario is calibrated.
    let check = NESTED.report("check", &[]);
    assert_eq!(check["thresholds"][0]["provider"], "empirical");
    assert!(check["thresholds"][0].get("value").is_none());
    assert!(check["cells"]
        .as_array()
        .unwrap()
        .iter()
        .any(|cell| cell["calibration_replicates"].as_u64().unwrap() > 0));
}

#[test]
fn check_refuses_a_truth_the_generator_does_not_have() {
    // The overlap request moves `BETA_WT`, which the restricted model does not declare.
    let refusal = Case {
        a: "nested_restricted",
        b: "nested_restricted",
        ..OVERLAP
    }
    .refusal("check", &[]);
    assert!(
        refusal.contains("`BETA_WT` is no population parameter of the model"),
        "{refusal}"
    );
}

#[test]
fn a_study_counts_every_replicate_and_a_resumed_one_reports_the_same() {
    let checkpoint = scratch("accelerators.ndjson");
    let _ = fs::remove_file(&checkpoint);
    let fresh = ACCELERATORS.report("study", &["--checkpoint", &checkpoint]);
    assert_eq!(
        fresh["schema_version"],
        "mantra.model-discrimination-report/v1alpha1"
    );
    for cell in cells(&fresh) {
        let counts = &cell["counts"];
        assert_eq!(counts["requested"], 12);
        assert_eq!(counts["run"], 12);
        // Decisions, indeterminate outcomes and failures are the whole denominator.
        assert_eq!(
            counts["decided"].as_u64().unwrap()
                + counts["indeterminate"].as_u64().unwrap()
                + counts["failed"].as_u64().unwrap(),
            12
        );
        assert_eq!(cell["rates"]["prefer_b"]["of"], 12);
    }
    assert!(fs::metadata(&checkpoint).unwrap().len() > 0);
    let resumed = ACCELERATORS.report("study", &["--checkpoint", &checkpoint]);
    assert_eq!(fresh["designs"], resumed["designs"]);
    let unrecorded = ACCELERATORS.report("study", &[]);
    assert_eq!(fresh["designs"], unrecorded["designs"]);

    // Another request's fits are not this checkpoint's.
    let refusal = ERROR.refusal("study", &["--checkpoint", &checkpoint]);
    assert!(refusal.contains("checkpoint"), "{refusal}");
}

#[test]
fn an_empirical_threshold_is_read_from_the_calibrating_study() {
    // The small-budget request, its fixed threshold replaced by an empirical one.
    let mut request: Value = serde_json::from_slice(
        &fs::read(root().join(fixture("nested_accelerators_smoke.request.json"))).unwrap(),
    )
    .unwrap();
    request["decision"]["reject_a_above"] =
        serde_json::json!({"provider": "empirical", "scenario": "null", "level": 0.05});
    let request_path = scratch("empirical.request.json");
    fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    let empirical = Case {
        request: Box::leak(request_path.into_boxed_str()),
        ..ACCELERATORS
    };
    let study_path = scratch("nested-study.json");
    let checkpoint = scratch("nested.ndjson");
    let _ = fs::remove_file(&checkpoint);
    // With `--output` the report is the file and stdout is empty.
    let output = empirical.run(
        "study",
        &["--output", &study_path, "--checkpoint", &checkpoint],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    let study: Value = serde_json::from_slice(&fs::read(&study_path).unwrap()).unwrap();
    let calibrated = study["designs"][0]["thresholds"][0].clone();
    assert_eq!(calibrated["provider"], "empirical");
    assert_eq!(calibrated["scenario"], "null");
    let value = calibrated["value"].as_f64().unwrap();
    assert!(calibrated["lower"].as_f64().unwrap() <= value);

    // Without the study an empirical threshold has no value, and the dataset no decision.
    let alone = empirical.report("apply", &[]);
    let threshold = &alone["observed"]["thresholds"][0];
    assert!(threshold.get("value").is_none());
    assert!(threshold["note"]
        .as_str()
        .unwrap()
        .contains("none was supplied"));
    assert!(alone["observed"]["decision"].is_null());

    let calibration = ["--calibration", study_path.as_str(), "--design", "n12"];
    let applied = empirical.report("apply", &calibration);
    assert_eq!(applied["observed"]["thresholds"][0]["value"], value);

    let refusal = empirical.refusal("mapped", &[]);
    assert!(
        refusal.contains("an empirical threshold is read from a study report (--calibration)"),
        "{refusal}"
    );
    let mapped = empirical.report("mapped", &calibration);
    assert_eq!(mapped["designs"][0]["thresholds"][0]["value"], value);

    let refusal = empirical.refusal("parametric", &[]);
    assert!(refusal.contains("(--calibration)"), "{refusal}");
    let mut with_checkpoint = calibration.to_vec();
    with_checkpoint.extend(["--checkpoint", checkpoint.as_str()]);
    let parametric = empirical.report("parametric", &with_checkpoint);
    assert_eq!(parametric["designs"][0]["threshold"]["value"], value);

    // A study of another request calibrates nothing here.
    let other_path = scratch("fixed-study.json");
    assert!(ACCELERATORS
        .run("study", &["--output", &other_path])
        .status
        .success());
    let refusal = empirical.refusal("apply", &["--calibration", &other_path, "--design", "n12"]);
    assert!(
        refusal.contains("the calibrating report was computed for another request"),
        "{refusal}"
    );

    // A report of several designs does not say which calibrates; one of a single design does.
    let refusal = empirical.refusal("apply", &["--calibration", study_path.as_str()]);
    assert!(
        refusal.contains("the calibrating report has 2 designs: name one with --design"),
        "{refusal}"
    );
    request["designs"] = serde_json::json!([{"kind": "subjects", "id": "only", "subjects": 12}]);
    let single_path = scratch("single.request.json");
    fs::write(&single_path, serde_json::to_vec(&request).unwrap()).unwrap();
    let single = Case {
        request: Box::leak(single_path.into_boxed_str()),
        ..ACCELERATORS
    };
    let single_study = scratch("single-study.json");
    assert!(single
        .run("study", &["--output", &single_study])
        .status
        .success());
    let applied = single.report("apply", &["--calibration", &single_study]);
    let threshold = &applied["observed"]["thresholds"][0];
    assert_eq!(threshold["provider"], "empirical");
    assert!(threshold["value"].is_f64());

    // A design the calibrating report does not hold is named.
    let refusal = empirical.refusal(
        "apply",
        &["--calibration", study_path.as_str(), "--design", "n999"],
    );
    assert!(refusal.contains("n999"), "{refusal}");
}

#[test]
fn apply_judges_one_dataset_by_the_declared_rule() {
    let applied = SIMPLE.report("apply", &[]);
    let observed = &applied["observed"];
    assert_eq!(observed["status"], "computed");
    assert_eq!(observed["decision"], "indeterminate");
    assert_eq!(observed["indeterminate_reason"], "neither_rejected");
    assert_eq!(
        observed["statement"],
        "the declared procedure preferred neither model on this dataset"
    );
    assert_eq!(observed["thresholds"][0]["value"], 0.9688701342270645);

    // A fit that does not converge is a named status and no decision, never a statistic.
    let applied = ACCELERATORS.report("apply", &[]);
    let observed = &applied["observed"];
    assert_eq!(observed["status"], "fit_not_converged");
    assert!(observed["decision"].is_null());
    assert_eq!(
        observed["statement"],
        "the declared procedure returned no decision on this dataset"
    );
}

#[test]
fn the_accelerators_and_the_geometry_report_beside_a_study() {
    let mapped = ACCELERATORS.report("mapped", &[]);
    assert_eq!(
        mapped["schema_version"],
        "mantra.model-discrimination-mapped-report/v1alpha1"
    );
    let mapped_cells = cells(&mapped);
    let null = mapped_cells
        .iter()
        .find(|cell| cell["scenario"] == "null")
        .unwrap();
    assert!(null["not_assessed"]
        .as_str()
        .unwrap()
        .starts_with("a null scenario"));
    let effect = mapped_cells
        .iter()
        .find(|cell| cell["scenario"] == "effect")
        .unwrap();
    assert_eq!(effect["large"]["units"], 96);

    let parametric = ACCELERATORS.report("parametric", &[]);
    assert_eq!(
        parametric["schema_version"],
        "mantra.model-discrimination-parametric-report/v1alpha1"
    );
    assert_eq!(parametric["degrees_of_freedom"], 1);
    let cell = &parametric["designs"][0]["cells"][0];
    assert_eq!(cell["estimated"]["replicates"], 12);
    assert_eq!(cell["local"]["tested"][0], "BETA_WT");
    for method in ["estimated", "local"] {
        let power = cell[method]["power"].as_f64().unwrap();
        assert!((0.05..1.0).contains(&power), "{method}: {power}");
    }

    let geometry = ACCELERATORS.report("geometry", &[]);
    assert_eq!(
        geometry["schema_version"],
        "mantra.model-discrimination-geometry-report/v1alpha1"
    );
    let cell = &geometry["designs"][0]["cells"][0];
    assert_eq!(cell["separations"][0]["candidate"], "a");
    assert_eq!(cell["tested_direction"]["tested"][0], "BETA_WT");

    // No other statistic has the noncentral chi-square law.
    let refusal = ERROR.refusal("parametric", &[]);
    assert!(
        refusal.contains("no other statistic has that law"),
        "{refusal}"
    );
}

#[test]
fn every_statistic_runs_a_study_through_the_binary() {
    // A simple pair, a standardized log-score difference with a mapped analysis, a pair with a
    // distinguishability pretest, a boundary pair and a two-endpoint pair.
    let simple = SIMPLE.report("study", &[]);
    assert_eq!(simple["statistic"]["kind"], "log_score_difference");
    let error = ERROR.report("study", &[]);
    assert_eq!(
        error["statistic"]["kind"],
        "standardized_log_score_difference"
    );
    let mapped = ERROR.report("mapped", &[]);
    assert!(!cells(&mapped).is_empty());
    let overlap = OVERLAP.report("study", &[]);
    assert!(overlap["designs"][0]["thresholds"]
        .as_array()
        .unwrap()
        .iter()
        .any(|threshold| threshold["name"] == "distinguishable_above"));
    let boundary = BOUNDARY.report("study", &[]);
    assert_eq!(boundary["statistic"]["kind"], "likelihood_ratio");
    let endpoint = ENDPOINT.report("study", &[]);
    for report in [&simple, &error, &overlap, &boundary, &endpoint] {
        for cell in cells(report) {
            let counts = &cell["counts"];
            assert_eq!(counts["run"], counts["requested"]);
        }
    }
}

#[test]
fn a_design_may_be_an_event_document_beside_the_request() {
    let mut request: Value = serde_json::from_slice(
        &fs::read(root().join(fixture("nested_accelerators_smoke.request.json"))).unwrap(),
    )
    .unwrap();
    let events = root().join(fixture("pk_weight.events.json"));
    request["designs"] = serde_json::json!([
        {"kind": "events", "id": "as_observed", "events": events.to_str().unwrap()},
        {"kind": "template", "id": "template"},
    ]);
    let path = scratch("events-design.request.json");
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let case = Case {
        request: Box::leak(path.clone().into_boxed_str()),
        ..ACCELERATORS
    };
    let check = case.report("check", &[]);
    let designs = check["designs"].as_array().unwrap();
    assert_eq!(designs[0]["design"], "as_observed");
    // The named document is the template's own, so the two designs are the same cohort.
    assert_eq!(designs[0]["subjects"], designs[1]["subjects"]);
    assert_eq!(
        designs[0]["informative_records"],
        designs[1]["informative_records"]
    );
    assert!(designs[0]["subjects"].as_u64().unwrap() > 0);

    // A document that is not there is named with its design.
    request["designs"][0]["events"] = serde_json::json!("absent.events.json");
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let refusal = case.refusal("check", &[]);
    assert!(refusal.contains("design `as_observed`"), "{refusal}");
    assert!(refusal.contains("absent.events.json"), "{refusal}");
}
