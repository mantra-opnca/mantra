//! Issue #227: `mantra propose-effect` through the binary, on the committed example documents of
//! `validation/sindy_effect_functions/fixtures`.

use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> String {
    format!("validation/sindy_effect_functions/fixtures/{name}")
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn json(path: &std::path::Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "mantra-propose-effect-{name}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    directory
}

#[test]
fn propose_reads_samples_and_a_request_alone_and_names_what_it_is() {
    let work = scratch("propose");
    let out = work.join("proposal.json");
    let output = mantra(&[
        "propose-effect",
        "propose",
        &fixture("covariate.samples.json"),
        &fixture("covariate.proposal-request.json"),
        "--threads",
        "2",
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let proposal = json(&out);
    let committed = json(&root().join(fixture("covariate.proposal.json")));
    assert_eq!(
        proposal["schema_version"],
        "mantra.effect-proposal/v1alpha1"
    );
    assert_eq!(proposal["method"], "SINDy-style sparse symbolic regression");
    assert_eq!(proposal["surrogate"], "SparseLibraryLeastSquares");
    assert_eq!(proposal["maturity"], "research");
    assert_eq!(proposal["label"], "exploratory");
    // The same samples and request give the committed document's selections.
    for (ours, theirs) in proposal["solvers"]
        .as_array()
        .unwrap()
        .iter()
        .zip(committed["solvers"].as_array().unwrap())
    {
        assert_eq!(ours["selected"], theirs["selected"]);
        assert_eq!(ours["stability"]["planned"], theirs["stability"]["planned"]);
    }
    assert_eq!(proposal["samples_digest"], committed["samples_digest"]);

    // A library is never defaulted: a request without one is refused.
    let mut request = json(&root().join(fixture("covariate.proposal-request.json")));
    request["library"]["inputs"] = serde_json::json!([]);
    let empty = work.join("empty.request.json");
    fs::write(&empty, serde_json::to_vec(&request).unwrap()).unwrap();
    let refused = mantra(&[
        "propose-effect",
        "propose",
        &fixture("covariate.samples.json"),
        empty.to_str().unwrap(),
    ]);
    assert!(!refused.status.success());
    assert!(
        stderr(&refused).contains("it has no default"),
        "{}",
        stderr(&refused)
    );
}

#[test]
fn folds_partition_the_subjects_and_write_each_folds_training_events() {
    let work = scratch("folds");
    let out = work.join("folds.json");
    let output = mantra(&[
        "propose-effect",
        "folds",
        &fixture("covariate.events.json"),
        "--folds",
        "3",
        "--seed",
        "7",
        "--output-dir",
        work.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let folds = json(&out);
    let assignment = folds["assignment"].as_object().unwrap();
    assert_eq!(assignment.len(), 24);
    for fold in 0..3u64 {
        let training = json(&work.join(format!("fold_{fold}.train.events.json")));
        let subjects: BTreeSet<&str> = training["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["subject"].as_str().unwrap())
            .collect();
        let expected: BTreeSet<&str> = assignment
            .iter()
            .filter(|(_, f)| f.as_u64() != Some(fold))
            .map(|(s, _)| s.as_str())
            .collect();
        assert_eq!(subjects, expected, "fold {fold}");
    }
    let one = mantra(&[
        "propose-effect",
        "folds",
        &fixture("covariate.events.json"),
        "--folds",
        "1",
        "--seed",
        "7",
        "--output-dir",
        work.to_str().unwrap(),
    ]);
    assert!(
        stderr(&one).contains("at least two folds"),
        "{}",
        stderr(&one)
    );
}

#[test]
fn lower_writes_a_new_package_and_asks_where_a_held_request_goes() {
    let work = scratch("lower");
    let out = work.join("lowered.model.json");
    let operations = work.join("ops.json");
    let source = fs::read(root().join(fixture("covariate.teacher.model.json"))).unwrap();
    let output = mantra(&[
        "propose-effect",
        "lower",
        &fixture("covariate.teacher.model.json"),
        &fixture("covariate.proposal.json"),
        "--proposal",
        "0",
        "--shape",
        "held",
        "--operations",
        operations.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(stderr(&output).contains("EFF_i = "), "{}", stderr(&output));
    // The spline's coefficients go with the expression that read them; the source is untouched.
    let lowered = json(&out);
    let ids: Vec<&str> = lowered["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["id"].as_str().unwrap())
        .collect();
    assert!(ids.iter().all(|id| !id.starts_with("S_")), "{ids:?}");
    assert_eq!(
        source,
        fs::read(root().join(fixture("covariate.teacher.model.json"))).unwrap()
    );
    let kinds: Vec<&str> = json(&operations)
        .as_array()
        .unwrap()
        .iter()
        .map(|op| op["kind"].as_str().unwrap().to_owned())
        .map(|k| Box::leak(k.into_boxed_str()) as &str)
        .collect();
    assert!(
        kinds.contains(&"set_expression") && kinds.contains(&"remove_parameter"),
        "{kinds:?}"
    );
    let inspected = mantra(&["inspect-model", out.to_str().unwrap()]);
    assert!(inspected.status.success(), "{}", stderr(&inspected));

    // A proposal over a driver with a unit holds its reference: the command asks where the
    // held-parameter request is written, or says the proposal has no term to lower.
    let dosing = json(&root().join(fixture("dosing.proposal.json")));
    let with_terms = dosing["proposals"]
        .as_array()
        .unwrap()
        .iter()
        .position(|p| !p["terms"].as_array().unwrap().is_empty())
        .expect("the falling bioavailability selects a term");
    let index = with_terms.to_string();
    let args = [
        "propose-effect",
        "lower",
        &fixture("dosing.teacher.model.json"),
        &fixture("dosing.proposal.json"),
        "--proposal",
        &index,
        "--shape",
        "held",
    ];
    let refused = mantra(&args);
    assert!(!refused.status.success());
    assert!(
        stderr(&refused).contains("--held-request"),
        "{}",
        stderr(&refused)
    );
    let held = work.join("held.json");
    let mut with_held = args.to_vec();
    with_held.extend([
        "--held-request",
        held.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ]);
    let accepted = mantra(&with_held);
    assert!(accepted.status.success(), "{}", stderr(&accepted));
    let ids: Vec<String> = json(&held)["held"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["id"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(ids, ["XI_REF_CPRE", "XI_SCALE_CPRE"]);
}

#[test]
fn sample_refuses_fold_fits_no_request_declares_and_a_fit_of_another_package() {
    let work = scratch("sample");
    let fit = work.join("fit.json");
    let fitted = mantra(&[
        "fit",
        &fixture("covariate.teacher.model.json"),
        &fixture("covariate.events.json"),
        "--max-iterations",
        "20",
        "--output",
        fit.to_str().unwrap(),
    ]);
    assert!(fitted.status.success(), "{}", stderr(&fitted));
    // The request declares cross-fitting and no fold fit is given: every subject's row says so.
    let out = work.join("samples.json");
    let output = mantra(&[
        "propose-effect",
        "sample",
        &fixture("covariate.teacher.model.json"),
        &fixture("covariate.events.json"),
        &fixture("covariate.sample-request.json"),
        "--fit",
        fit.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let samples = json(&out);
    let rows = samples["rows"].as_array().unwrap();
    let subjects: Vec<&Value> = rows
        .iter()
        .filter(|r| r["context"]["kind"] == "subject_baseline")
        .collect();
    assert_eq!(subjects.len(), 24);
    assert!(subjects
        .iter()
        .all(|r| r["output"]["state"] == "unavailable_context"
            && r["output"]["reason"]
                .as_str()
                .unwrap()
                .contains("no fit was supplied")));
    // Design points are no subject: they carry the teacher fitted on everyone.
    assert!(rows
        .iter()
        .filter(|r| r["context"]["kind"] == "design_point")
        .all(|r| r["output"]["kind"] == "value"));

    // The fit is of the teacher's package: another package's is refused by name.
    let other = mantra(&[
        "propose-effect",
        "sample",
        &fixture("dosing.teacher.model.json"),
        &fixture("covariate.events.json"),
        &fixture("covariate.sample-request.json"),
        "--fit",
        fit.to_str().unwrap(),
    ]);
    assert!(!other.status.success());
}

#[test]
fn refit_writes_each_entrys_model_and_fit_and_refuses_a_fold_fit_it_cannot_place() {
    let work = scratch("refit");
    let report = work.join("report.json");
    let models = work.join("models");
    fs::create_dir_all(&models).unwrap();
    let base = [
        "propose-effect".to_owned(),
        "refit".to_owned(),
        fixture("covariate.teacher.model.json"),
        fixture("covariate.events.json"),
        fixture("covariate.proposal.json"),
    ];
    let teacher = fixture("covariate.teacher.fit.json");
    let run = |request: &str, extra: &[&str]| {
        let mut args: Vec<&str> = base.iter().map(String::as_str).collect();
        args.extend([request, "--fit", &teacher]);
        args.extend(extra);
        mantra(&args)
    };
    let request = fixture("covariate.parity.refit-request.json");
    let output = run(
        &request,
        &[
            "--models",
            models.to_str().unwrap(),
            "--output",
            report.to_str().unwrap(),
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let document = json(&report);
    assert_eq!(
        document["schema_version"],
        "mantra.effect-refit-report/v1alpha1"
    );
    assert_eq!(document["objective_name"], "LaplaceContinuous");
    let names: Vec<&str> = document["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["proposal_0", "null"]);
    // Each entry's package is the one the report names by hash, and its fit is of that package.
    for (entry, name) in document["entries"].as_array().unwrap().iter().zip(&names) {
        let model = models.join(format!("{name}.model.json"));
        let fit = models.join(format!("{name}.fit.json"));
        assert_eq!(entry["status"], "converged", "{name}");
        let inspected = mantra(&["inspect-model", model.to_str().unwrap()]);
        assert!(inspected.status.success(), "{}", stderr(&inspected));
        assert!(json(&fit)["objective"].is_number(), "{name}");
    }
    // Lowering at a fit's estimates reads a fit of the package it lowers into.
    let relowered = work.join("relowered.model.json");
    let lowered = mantra(&[
        "propose-effect",
        "lower",
        &fixture("covariate.teacher.model.json"),
        &fixture("covariate.proposal.json"),
        "--shape",
        "estimated",
        "--fit",
        &teacher,
        "--output",
        relowered.to_str().unwrap(),
    ]);
    assert!(lowered.status.success(), "{}", stderr(&lowered));
    let value = |document: &Value, id: &str| {
        document["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap_or_else(|| panic!("no {id}"))["value"]
            .as_f64()
            .unwrap()
    };
    let fitted = json(&root().join(&teacher));
    let estimate = fitted["model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "CL")
        .unwrap()["value"]
        .as_f64()
        .unwrap();
    assert_eq!(value(&json(&relowered), "CL"), estimate);
    let source = json(&root().join(fixture("covariate.teacher.model.json")));
    assert_ne!(value(&source, "CL"), estimate);

    // A fold fit is placed by its fold's number among the folds the request declares.
    for (flag, words) in [
        ("fit.json", "--fold-fit takes K=PATH"),
        ("first=fit.json", "the fold is not a number"),
        (
            "0=fit.json",
            "names fold 0 and the request declares 0 folds",
        ),
    ] {
        let refused = run(&request, &["--fold-fit", flag]);
        assert!(!refused.status.success(), "{flag}");
        assert!(stderr(&refused).contains(words), "{}", stderr(&refused));
    }
    let mut with_folds = json(&root().join(&request));
    with_folds["held_out"] = serde_json::json!({"folds": 2, "seed": 1});
    let folded = work.join("folded.refit-request.json");
    fs::write(&folded, serde_json::to_vec(&with_folds).unwrap()).unwrap();
    let flag = format!("0={teacher}");
    let twice = run(
        folded.to_str().unwrap(),
        &["--fold-fit", &flag, "--fold-fit", &flag],
    );
    assert!(!twice.status.success());
    assert!(
        stderr(&twice).contains("names fold 0 twice"),
        "{}",
        stderr(&twice)
    );
}

/// Issue #447: the replay writes its report, its journal and the chosen package, and a finished
/// journal gives the same report again.
#[test]
fn replay_writes_the_report_the_journal_and_the_chosen_package() {
    let work = scratch("replay");
    let run = |name: &str| {
        let report = work.join(name);
        let output = mantra(&[
            "propose-effect",
            "replay",
            "fixtures/one_compartment_oral.model.json",
            "fixtures/neural_covariate.events.json",
            "validation/iwsp/fixtures/replay.request.json",
            "validation/iwsp/fixtures/replay.proposals.json",
            "--journal",
            work.join("journal.ndjson").to_str().unwrap(),
            "--selected",
            work.join("selected.model.json").to_str().unwrap(),
            "--output",
            report.to_str().unwrap(),
        ]);
        assert!(output.status.success(), "{}", stderr(&output));
        fs::read(report).unwrap()
    };
    let first = run("first.json");
    assert_eq!(first, run("second.json"));
    let report: Value = serde_json::from_slice(&first).unwrap();
    assert_eq!(report["attempts"].as_array().unwrap().len(), 9);
    // Header, baseline, one line per attempt and the seal written before the hidden subjects are
    // read, however often the replay runs.
    let journal = fs::read_to_string(work.join("journal.ndjson")).unwrap();
    assert_eq!(journal.lines().count(), 12);
    let last = journal.lines().last().unwrap();
    assert!(last.contains("sealed"), "{last}");
    let selected = json(&work.join("selected.model.json"));
    assert_eq!(selected["scientific_model"]["networks"][0]["id"], "SIZE");
}
