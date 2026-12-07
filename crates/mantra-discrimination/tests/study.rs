//! Issue #238: the simulate-and-refit study against a closed form, at several thread counts and
//! resumed, on the committed fixtures of `validation/model_discrimination`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use mantra_data::{compile_event_document, CanonicalEventDocument};
use mantra_discrimination::dataset::{analyse_dataset, Pair};
use mantra_discrimination::study::{CheckpointFile, NoStore, StudyInputs};
use mantra_discrimination::{run_study, DiscriminationReport, DiscriminationRequest};
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_reference::discrimination as oracle;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/model_discrimination/fixtures")
}

fn package(name: &str) -> ModelPackage {
    mantra_model::load_model_package(&std::fs::read(fixtures().join(name)).unwrap())
        .unwrap()
        .package
}

fn events(name: &str) -> CanonicalEventDocument {
    mantra_data::load_event_document(&std::fs::read(fixtures().join(name)).unwrap())
        .unwrap()
        .document
}

fn request(name: &str) -> DiscriminationRequest {
    serde_json::from_slice(&std::fs::read(fixtures().join(name)).unwrap()).unwrap()
}

struct Case {
    a: ModelPackage,
    b: ModelPackage,
    template: CanonicalEventDocument,
    request: DiscriminationRequest,
}

impl Case {
    fn simple() -> Self {
        Self {
            a: package("linear_a.model.json"),
            b: package("linear_b.model.json"),
            template: events("linear.events.json"),
            request: request("simple_smoke.request.json"),
        }
    }

    fn nested() -> Self {
        Self {
            a: package("nested_restricted.model.json"),
            b: package("nested_full.model.json"),
            template: events("pk_weight.events.json"),
            request: request("nested_smoke.request.json"),
        }
    }

    fn run(
        &self,
        threads: usize,
        store: &dyn mantra_discrimination::OutcomeStore,
    ) -> DiscriminationReport {
        let policy = RuntimePolicy {
            num_threads: (threads > 0).then_some(threads),
            ..RuntimePolicy::default()
        };
        run_study(&StudyInputs {
            a: &self.a,
            b: &self.b,
            externals: &BTreeMap::new(),
            template: &self.template,
            design_events: &BTreeMap::new(),
            request: &self.request,
            policy: &policy,
            store,
        })
        .unwrap()
    }
}

// The fixture's constants (`model_discrimination_fixtures.py`, `LINEAR`).
const TIMES: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
const SUBJECTS: usize = 10;

fn closed_form() -> oracle::NeymanPearson {
    oracle::neyman_pearson_linear_gaussian(1.0, 1.25, 0.3, 0.5, &TIMES, SUBJECTS, 0.05)
}

#[test]
fn two_simple_hypotheses_have_the_neyman_pearson_test_s_level_and_power() {
    let case = Case::simple();
    let expected = closed_form();
    let report = case.run(0, &NoStore);
    let design = &report.designs[0];
    // The request's threshold is the closed form's, written by the fixture script.
    let threshold = design.thresholds[0].value.unwrap();
    assert!((threshold - expected.threshold).abs() < 1e-9);
    for (cell, truth, mean) in [
        (&design.cells[0], 0.05, expected.mean_under_a),
        (&design.cells[1], expected.power, -expected.mean_under_a),
    ] {
        assert_eq!(cell.counts.failed, 0);
        assert_eq!(cell.counts.statistic_valid, 400);
        let rate = &cell.hypothesis.as_ref().unwrap().rate;
        let interval = rate.interval.as_ref().unwrap();
        assert!(
            interval.lower <= truth && truth <= interval.upper,
            "{truth} outside [{}, {}]",
            interval.lower,
            interval.upper
        );
        // 400 draws of N(mean, variance): the mean within four standard errors, the standard
        // deviation within 15%.
        let summary = cell.statistic.as_ref().unwrap();
        let error = (expected.variance / 400.0).sqrt();
        assert!(
            (summary.mean - mean).abs() < 4.0 * error,
            "{}",
            summary.mean
        );
        assert!((summary.sd / expected.variance.sqrt() - 1.0).abs() < 0.15);
    }
    // A wrong sign or swapped roles would give the null the alternative's rate.
    let null = design.cells[0]
        .hypothesis
        .as_ref()
        .unwrap()
        .rate
        .rate
        .unwrap();
    let power = design.cells[1]
        .hypothesis
        .as_ref()
        .unwrap()
        .rate
        .rate
        .unwrap();
    assert!(null < 0.1 && power > 0.7);
}

#[test]
fn the_statistic_of_one_dataset_is_the_exact_log_likelihood_ratio() {
    // Linear in its effect with additive error: the Laplace term is the exact marginal, so
    // `NLL_A - NLL_B` is the sum over subjects of the closed-form log densities' difference.
    let case = Case::simple();
    let policy = RuntimePolicy::default();
    let pair = Pair::new(&case.a, &case.b, &case.request, &policy).unwrap();
    let population = compile_event_document(&case.template).unwrap();
    let truth = mantra_fit::compile_with_held(&case.b, None, &population).unwrap();
    let data = mantra_information::monte_carlo::simulate_keyed_replicate(
        &truth,
        &case.b.package_hash().unwrap(),
        &population,
        "study-test",
        7,
        0,
        1,
        &policy,
    )
    .unwrap();
    let document = case.template.with_population_records(&data);
    let analysis = analyse_dataset(&pair, &document, &data);
    let statistic = analysis.status.statistic().expect("a statistic").clone();
    let written = serde_json::to_value(&document).unwrap();
    let mut by_subject: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for record in written["records"].as_array().unwrap() {
        if record["kind"] == "observation" {
            by_subject
                .entry(record["subject"].as_str().unwrap().into())
                .or_default()
                .push(record["value"].as_f64().unwrap());
        }
    }
    assert_eq!(by_subject.len(), SUBJECTS);
    let mut expected = 0.0;
    for values in by_subject.values() {
        expected += oracle::linear_gaussian_log_density(1.25, 0.3, 0.5, &TIMES, values)
            - oracle::linear_gaussian_log_density(1.0, 0.3, 0.5, &TIMES, values);
    }
    assert!(expected.abs() > 0.1, "a degenerate dataset proves nothing");
    assert!(
        (statistic.value - expected).abs() < 1e-8,
        "{} against {expected}",
        statistic.value
    );
    // The unit terms add up to it, and their standardized form is the plain loop's.
    let units = statistic.units.as_ref().unwrap();
    assert!(units.additive && units.units == SUBJECTS);
    let fits = analysis.fits.as_ref().unwrap();
    let differences: Vec<f64> =
        mantra_discrimination::statistic::unit_differences(&fits[0], &fits[1])
            .unwrap()
            .into_iter()
            .map(|(_, difference)| difference)
            .collect();
    let (_, variance_statistic) = oracle::vuong(&differences);
    assert!((units.variance_statistic.unwrap() - variance_statistic).abs() < 1e-9);
    assert!((differences.iter().sum::<f64>() - expected).abs() < 1e-8);
}

#[test]
fn a_study_is_the_same_at_any_thread_count_and_resumed() {
    let case = Case::nested();
    let serial = serde_json::to_string(&case.run(1, &NoStore)).unwrap();
    assert_eq!(
        serial,
        serde_json::to_string(&case.run(2, &NoStore)).unwrap()
    );
    assert_eq!(
        serial,
        serde_json::to_string(&case.run(8, &NoStore)).unwrap()
    );
    // A checkpoint written by one run and cut short gives the same report when resumed.
    let directory =
        std::env::temp_dir().join(format!("mantra-discrimination-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("study.ndjson");
    let _ = std::fs::remove_file(&path);
    {
        let store = CheckpointFile::open(&path, "inputs").unwrap();
        assert_eq!(serial, serde_json::to_string(&case.run(4, &store)).unwrap());
    }
    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1 + 2 * (12 + 8 + 8));
    std::fs::write(&path, lines[..lines.len() / 2].join("\n") + "\n").unwrap();
    {
        let store = CheckpointFile::open(&path, "inputs").unwrap();
        assert_eq!(serial, serde_json::to_string(&case.run(2, &store)).unwrap());
    }
    assert_eq!(
        std::fs::read_to_string(&path).unwrap().lines().count(),
        lines.len()
    );
    // Another analysis's checkpoint is refused.
    assert!(CheckpointFile::open(&path, "other inputs").is_err());
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn calibration_and_evaluation_never_share_a_dataset() {
    // The null scenario is run on both streams: replicate `r` of one must not be replicate `r`
    // of the other, or a threshold would be judged on the sample that set it.
    let case = Case::nested();
    let directory = std::env::temp_dir().join(format!(
        "mantra-discrimination-streams-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("study.ndjson");
    let _ = std::fs::remove_file(&path);
    let store = CheckpointFile::open(&path, "inputs").unwrap();
    case.run(0, &store);
    let mut seen: BTreeMap<(String, String), BTreeMap<u64, f64>> = BTreeMap::new();
    for line in std::fs::read_to_string(&path).unwrap().lines().skip(1) {
        let outcome: serde_json::Value = serde_json::from_str(line).unwrap();
        if outcome["scenario"] == "null" && outcome["design"] == "n12" {
            seen.entry((
                outcome["phase"].as_str().unwrap().into(),
                outcome["design"].as_str().unwrap().into(),
            ))
            .or_default()
            .insert(
                outcome["replicate"].as_u64().unwrap(),
                outcome["evidence"]["nll_a"].as_f64().unwrap(),
            );
        }
    }
    let calibration = &seen[&("calibration".into(), "n12".into())];
    let evaluation = &seen[&("evaluation".into(), "n12".into())];
    assert_eq!((calibration.len(), evaluation.len()), (12, 8));
    for (replicate, value) in evaluation {
        assert_ne!(calibration[replicate], *value);
    }
    std::fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn a_checkpoint_serves_another_statistic_and_rule_without_a_refit() {
    // The stored outcomes hold the fits and their evidence: a request that changes only the
    // statistic and the rule reads them and reports what a fresh run of it reports.
    let case = Case::nested();
    let directory = std::env::temp_dir().join(format!(
        "mantra-discrimination-rejudge-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("study.ndjson");
    let _ = std::fs::remove_file(&path);
    let identity = mantra_discrimination::study::fits_identity(&case.request).unwrap();
    case.run(0, &CheckpointFile::open(&path, &identity).unwrap());
    let written = std::fs::read_to_string(&path).unwrap();

    let mut other = Case::nested();
    let mut document = serde_json::to_value(&other.request).unwrap();
    document["statistic"] = serde_json::json!({"kind": "aic_difference"});
    document["decision"] = serde_json::json!({
        "reject_a_above": {"provider": "fixed", "value": 0.0},
        "reject_b_below": {"provider": "fixed", "value": 0.0},
    });
    document["gates"] = serde_json::json!({});
    document["replicates"]["calibration"] = serde_json::json!(0);
    other.request = serde_json::from_value(document).unwrap();
    assert_eq!(
        identity,
        mantra_discrimination::study::fits_identity(&other.request).unwrap()
    );
    let fresh = serde_json::to_string(&other.run(0, &NoStore)).unwrap();
    let resumed = other.run(0, &CheckpointFile::open(&path, &identity).unwrap());
    assert_eq!(fresh, serde_json::to_string(&resumed).unwrap());
    // Nothing was fitted again: the file is as the first run left it.
    assert_eq!(written, std::fs::read_to_string(&path).unwrap());
    // The policy decides every dataset, where the test left the null indeterminate.
    let null = &resumed.designs[0].cells[0];
    assert_eq!(null.counts.indeterminate, 0);
    assert_eq!(null.counts.decided, 8);
    // Another seed is another set of fits.
    let mut reseeded = serde_json::to_value(&other.request).unwrap();
    reseeded["seed"] = serde_json::json!(239);
    let reseeded: DiscriminationRequest = serde_json::from_value(reseeded).unwrap();
    assert_ne!(
        identity,
        mantra_discrimination::study::fits_identity(&reseeded).unwrap()
    );
    std::fs::remove_dir_all(&directory).unwrap();
}
