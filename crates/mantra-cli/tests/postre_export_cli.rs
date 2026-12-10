//! `mantra postre export`, `mantra postre decide` and `mantra held-out-density` through the binary
//! (issue #379, `docs/bayesian-covariate-search.md`), on the committed fixtures the R parity cases
//! read (`fixtures/postre/export.*`): every structure source the export takes, the posterior-sample
//! decision, the held-out density at a fit and at a sample, and every refusal the command arms word;
//! and (issue #368) a group-LASSO fit's refusal of uncertainty and its bundled request.
//!
//! None of the PostRe commands here needs a bank: without `--bank` the structure is built from the
//! fit and the request alone.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "fixtures/postre/simple_covariates.events.json";
const FIT: &str = "fixtures/postre/simple.fit.json";
const REQUEST: &str = "fixtures/postre/export.request.json";
const RECORD: &str = "fixtures/postre/export.record.json";
const EXPORTED: &str = "fixtures/postre/export.model.json";
const SAMPLE: &str = "fixtures/postre/export_sample/stage-result.json";
const HELD_OUT: &str = "fixtures/postre/held_out.request.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn json_of(output: &Output) -> Value {
    assert!(output.status.success(), "{}", stderr(output));
    serde_json::from_slice(&output.stdout).unwrap()
}

/// The command fails and its message carries `phrase`.
fn refused(args: &[&str], phrase: &str) {
    let output = run(args);
    assert!(!output.status.success(), "{args:?} ran");
    let message = stderr(&output);
    assert!(message.contains(phrase), "{args:?}: {message}");
}

fn directory(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "mantra-postre-export-cli-{}-{label}",
        std::process::id()
    ));
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn write(directory: &Path, name: &str, value: &Value) -> String {
    let path = directory.join(name);
    std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
    path.to_str().unwrap().to_owned()
}

fn read_file(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn read(path: &str) -> Value {
    read_file(&root().join(path))
}

/// The committed request with `edit` applied to it, written under `directory`.
fn request_with(directory: &Path, name: &str, edit: impl FnOnce(&mut Value)) -> String {
    let mut request = read(REQUEST);
    edit(&mut request);
    write(directory, name, &request)
}

/// The arguments of `mantra postre export` on the committed fixtures, its package and prior
/// written under `directory`, and `extra`.
fn export_args(directory: &Path, request: &str, extra: &[&str]) -> Vec<String> {
    let model = directory.join("model.json");
    let prior = directory.join("prior.json");
    let mut args: Vec<String> = [
        "postre",
        "export",
        MODEL,
        EVENTS,
        "--fit-result",
        FIT,
        "--request",
        request,
        "--output-model",
        model.to_str().unwrap(),
        "--output-prior",
        prior.to_str().unwrap(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    args.extend(extra.iter().map(|s| s.to_string()));
    args
}

fn export(directory: &Path, request: &str, extra: &[&str]) -> Output {
    let args = export_args(directory, request, extra);
    run(&args.iter().map(String::as_str).collect::<Vec<_>>())
}

fn refused_export(directory: &Path, request: &str, extra: &[&str], phrase: &str) {
    let args = export_args(directory, request, extra);
    refused(&args.iter().map(String::as_str).collect::<Vec<_>>(), phrase);
}

fn decide(request: &str, extra: &[&str]) -> Output {
    let mut args = vec![
        "postre",
        "decide",
        MODEL,
        EVENTS,
        "--fit-result",
        FIT,
        "--request",
        request,
    ];
    args.extend_from_slice(extra);
    run(&args)
}

fn decide_refused(request: &str, extra: &[&str], phrase: &str) {
    let output = decide(request, extra);
    assert!(!output.status.success(), "{extra:?} ran");
    let message = stderr(&output);
    assert!(message.contains(phrase), "{extra:?}: {message}");
}

#[test]
fn export_of_the_full_dictionary_reproduces_the_committed_fixtures() {
    let dir = directory("full");
    let record = json_of(&export(&dir, REQUEST, &[]));
    // The fixtures were written by this command: the package, the prior and the record are the
    // same documents.
    assert_eq!(record, read(RECORD));
    assert_eq!(read_file(&dir.join("model.json")), read(EXPORTED));
    assert_eq!(
        read_file(&dir.join("prior.json")),
        read("fixtures/postre/export.prior.json")
    );
    assert_eq!(record["source"]["kind"], "full_dictionary");
    assert_eq!(record["structure"], json!([1, 1, 1]));
    // A free export holds nothing, so no held request is written even where one is asked for.
    let held = dir.join("held.json");
    json_of(&export(
        &dir,
        REQUEST,
        &["--output-held", held.to_str().unwrap()],
    ));
    assert!(!held.exists());
}

#[test]
fn export_of_declared_groups_starts_their_coefficients_at_zero() {
    let dir = directory("groups");
    let output = dir.join("record.json");
    let status = export(
        &dir,
        REQUEST,
        &[
            "--group",
            "V_i~WT",
            "--group",
            "CL_i~WT",
            "--output",
            output.to_str().unwrap(),
        ],
    );
    assert!(status.status.success(), "{}", stderr(&status));
    let record = read_file(&output);
    assert_eq!(record["source"]["kind"], "declared_groups");
    assert_eq!(record["structure"], json!([1, 1, 0]));
    let starts: Vec<f64> = record["units"]
        .as_array()
        .unwrap()
        .iter()
        .map(|unit| unit["start"].as_f64().unwrap())
        .collect();
    assert_eq!(starts, vec![0.0, 0.0]);
    refused_export(
        &dir,
        REQUEST,
        &["--group", "WT_i~CL"],
        "`--group WT_i~CL` is not a group of the request's dictionary",
    );
}

#[test]
fn export_of_a_selected_structure_reads_its_report_and_its_coefficients() {
    let dir = directory("report");
    let digest = read(RECORD)["bank_digest"].as_str().unwrap().to_owned();
    // A stepwise report: its selected structure, and its fit's coefficients as the starts.
    let stepwise = write(
        &dir,
        "stepwise.json",
        &json!({
            "schema_version": "mantra.postre-stepwise/v1alpha1",
            "bank_digest": digest,
            "selected_structure": [1, 0, 0],
            "fit": {"coefficients": [0.75]},
        }),
    );
    let record = json_of(&export(&dir, REQUEST, &["--report", &stepwise]));
    assert_eq!(record["source"]["kind"], "mantra.postre-stepwise/v1alpha1");
    assert!(record["source"]["report_digest"].is_string());
    assert_eq!(record["structure"], json!([1, 0, 0]));
    assert_eq!(record["units"][0]["start"], 0.75);
    // A projection report: its selected structure and its projected means.
    let projpred = write(
        &dir,
        "projpred.json",
        &json!({
            "schema_version": "mantra.postre-projpred/v1alpha1",
            "bank_digest": digest,
            "selected": [0, 1, 1],
            "projected": [{"mean": 0.5}, {"mean": -0.25}],
        }),
    );
    let record = json_of(&export(&dir, REQUEST, &["--report", &projpred]));
    assert_eq!(record["structure"], json!([0, 1, 1]));
    assert_eq!(record["units"][0]["start"], 0.5);
    assert_eq!(record["units"][1]["start"], -0.25);
    // One start per coefficient: a report with another number is refused by the export.
    let short = write(
        &dir,
        "short.json",
        &json!({
            "schema_version": "mantra.postre-stepwise/v1alpha1",
            "bank_digest": digest,
            "selected_structure": [1, 1, 0],
            "fit": {"coefficients": [0.75]},
        }),
    );
    refused_export(
        &dir,
        REQUEST,
        &["--report", &short],
        "the structure has 2 coefficient(s) and 1 start(s) were given",
    );
    // A structure that names more groups than the dictionary has, or a form a group lacks.
    let long = write(
        &dir,
        "long.json",
        &json!({
            "schema_version": "mantra.postre-stepwise/v1alpha1",
            "bank_digest": digest,
            "selected_structure": [1, 0, 0, 1],
        }),
    );
    refused_export(
        &dir,
        REQUEST,
        &["--report", &long],
        "the structure names 4 group(s) and the dictionary has 3",
    );
    let form = write(
        &dir,
        "form.json",
        &json!({
            "schema_version": "mantra.postre-stepwise/v1alpha1",
            "bank_digest": digest,
            "selected_structure": [2, 0, 0],
        }),
    );
    refused_export(
        &dir,
        REQUEST,
        &["--report", &form],
        "group `CL_i~WT` has 1 form(s); the structure names form 2",
    );
    // A report of another bank, one with no structure and one of another kind are refused.
    let other_bank = write(
        &dir,
        "other_bank.json",
        &json!({
            "schema_version": "mantra.postre-stepwise/v1alpha1",
            "bank_digest": "0000",
            "selected_structure": [1, 0, 0],
        }),
    );
    refused_export(
        &dir,
        REQUEST,
        &["--report", &other_bank],
        "was made on another bank",
    );
    for (name, schema) in [
        ("empty_stepwise.json", "mantra.postre-stepwise/v1alpha1"),
        ("empty_projpred.json", "mantra.postre-projpred/v1alpha1"),
    ] {
        let empty = write(
            &dir,
            name,
            &json!({"schema_version": schema, "bank_digest": digest}),
        );
        refused_export(
            &dir,
            REQUEST,
            &["--report", &empty],
            "selected no structure",
        );
    }
    let lasso = write(
        &dir,
        "lasso.json",
        &json!({"schema_version": "mantra.postre-lasso/v1alpha1", "bank_digest": digest}),
    );
    refused_export(&dir, REQUEST, &["--report", &lasso], "mantra.postre-lasso");
    let unnamed = write(&dir, "unnamed.json", &json!({"bank_digest": digest}));
    refused_export(
        &dir,
        REQUEST,
        &["--report", &unnamed],
        "a document with no schema",
    );
}

#[test]
fn export_writes_a_held_request_only_where_it_is_told_to() {
    let dir = directory("held");
    let request = request_with(&dir, "held.request.json", |request| {
        request["export"]["nuisance"] = json!("held_with_omega");
    });
    let held = dir.join("held.json");
    let record = json_of(&export(
        &dir,
        &request,
        &["--output-held", held.to_str().unwrap()],
    ));
    assert_eq!(record["nuisance"], "held_with_omega");
    assert!(read_file(&held).is_object());
    // An export that holds something and has nowhere to write it is refused.
    refused_export(&dir, &request, &[], "--output-held");
}

#[test]
fn export_and_decide_refuse_a_request_without_their_section_and_a_bank_of_another_kind() {
    let dir = directory("sections");
    let no_export = request_with(&dir, "no_export.json", |request| {
        request.as_object_mut().unwrap().remove("export");
    });
    refused_export(
        &dir,
        &no_export,
        &[],
        "`mantra postre export` needs the request's `export` section",
    );
    let no_decision = request_with(&dir, "no_decision.json", |request| {
        request.as_object_mut().unwrap().remove("decision");
    });
    decide_refused(
        &no_decision,
        &[
            "--posterior-sample",
            SAMPLE,
            "--export",
            RECORD,
            "--exported-model",
            EXPORTED,
        ],
        "`mantra postre decide` needs the request's `decision` section",
    );
    // A marginal (subject-surface) bank is not the draw bank these commands read.
    let bank = write(
        &dir,
        "bank.json",
        &json!({"schema_version": "mantra.postre-bank/v1alpha1"}),
    );
    refused_export(
        &dir,
        REQUEST,
        &["--bank", &bank],
        "`mantra postre export` reads a draw bank (`importance_draws`)",
    );
}

#[test]
fn decide_reads_the_direct_fits_posterior_sample_against_its_export() {
    let dir = directory("decide");
    let output = dir.join("decision.json");
    let status = decide(
        REQUEST,
        &[
            "--posterior-sample",
            SAMPLE,
            "--export",
            RECORD,
            "--exported-model",
            EXPORTED,
            "--output",
            output.to_str().unwrap(),
        ],
    );
    assert!(status.status.success(), "{}", stderr(&status));
    let decision = read_file(&output);
    assert_eq!(
        decision["schema_version"],
        "mantra.postre-decision/v1alpha1"
    );
    assert!(decision["source"]["digest"].is_string());
    // An export record of another bank is refused.
    let mut record = read(RECORD);
    record["bank_digest"] = json!("0000");
    let other = write(&dir, "other.record.json", &record);
    decide_refused(
        REQUEST,
        &[
            "--posterior-sample",
            SAMPLE,
            "--export",
            &other,
            "--exported-model",
            EXPORTED,
        ],
        "the export was made from another bank",
    );
    // A record naming a coefficient the sample does not hold is refused by name.
    let mut record = read(RECORD);
    record["units"][0]["parameter"] = json!("NOT_SAMPLED");
    let missing = write(&dir, "missing.record.json", &record);
    decide_refused(
        REQUEST,
        &[
            "--posterior-sample",
            SAMPLE,
            "--export",
            &missing,
            "--exported-model",
            EXPORTED,
        ],
        "NOT_SAMPLED",
    );
}

/// A clinical relevance band reads each contrast as relevant, not relevant or inconclusive, and a
/// group with a relevant contrast is listed. Wrong implementation: the band's probabilities read
/// on the coefficient's scale instead of the contrast's ratio, or one label for every band.
#[test]
fn decide_reads_each_contrast_against_a_clinical_relevance_band() {
    let dir = directory("bands");
    for (name, lower, upper, probability, label, listed) in [
        ("narrow", 0.999, 1.001, 0.6, "relevant", 3),
        ("wide", 0.5, 2.0, 0.6, "not_relevant", 0),
        ("between", 0.98, 1.02, 0.9, "inconclusive", 0),
    ] {
        let request = request_with(&dir, &format!("{name}.json"), |request| {
            request["decision"] = json!({
                "level": 0.9,
                "contrast_quantiles": [0.05, 0.95],
                "clinical_relevance": {"lower": lower, "upper": upper},
                "relevance_probability": probability,
            });
        });
        let decision = json_of(&decide(
            &request,
            &[
                "--posterior-sample",
                SAMPLE,
                "--export",
                RECORD,
                "--exported-model",
                EXPORTED,
            ],
        ));
        for group in decision["groups"].as_array().unwrap() {
            for contrast in group["contrasts"].as_array().unwrap() {
                assert_eq!(contrast["relevance"], label, "{name}: {contrast}");
                let total: f64 = contrast["band_probabilities"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| p.as_f64().unwrap())
                    .sum();
                assert!((total - 1.0).abs() < 1e-12, "{name}: {total}");
            }
        }
        assert_eq!(
            decision["relevant_groups"].as_array().unwrap().len(),
            listed,
            "{name}"
        );
    }
}

#[test]
fn decide_refuses_a_reference_without_its_bank_and_a_call_with_no_draws() {
    let dir = directory("decide_refusals");
    let reference = write(
        &dir,
        "projpred.json",
        &json!({"schema_version": "mantra.postre-projpred/v1alpha1"}),
    );
    decide_refused(
        REQUEST,
        &["--reference", &reference],
        "reads the bank its reference was fitted on",
    );
    let output = decide(REQUEST, &[]);
    assert!(!output.status.success());
}

#[test]
fn decide_refuses_a_malformed_decision_section_by_name() {
    let dir = directory("decision_rules");
    let cases: [(&str, Value, &str); 5] = [
        (
            "level",
            json!({"level": 1.5, "contrast_quantiles": [0.5]}),
            "a level lies in (0, 1), not 1.5",
        ),
        (
            "quantile",
            json!({"level": 0.9, "contrast_quantiles": [1.5]}),
            "a contrast quantile lies in [0, 1]",
        ),
        (
            "band",
            json!({
                "level": 0.9,
                "contrast_quantiles": [0.5],
                "clinical_relevance": {"lower": 1.2, "upper": 0.8}
            }),
            "a clinical relevance band has 0 < lower < upper",
        ),
        (
            "probability_without_band",
            json!({"level": 0.9, "contrast_quantiles": [0.5], "relevance_probability": 0.8}),
            "is read with a clinical relevance band",
        ),
        (
            "probability",
            json!({
                "level": 0.9,
                "contrast_quantiles": [0.5],
                "clinical_relevance": {"lower": 0.8, "upper": 1.25},
                "relevance_probability": 0.4
            }),
            "a relevance probability lies in (0.5, 1), not 0.4",
        ),
    ];
    for (name, decision, phrase) in cases {
        let request = request_with(&dir, &format!("{name}.json"), |request| {
            request["decision"] = decision;
        });
        decide_refused(
            &request,
            &[
                "--posterior-sample",
                SAMPLE,
                "--export",
                RECORD,
                "--exported-model",
                EXPORTED,
            ],
            phrase,
        );
    }
}

#[test]
fn held_out_density_reads_a_fit_or_a_posterior_sample_and_not_neither() {
    let dir = directory("held_out");
    let at_fit = json_of(&run(&[
        "held-out-density",
        MODEL,
        EVENTS,
        "--request",
        HELD_OUT,
        "--fit-result",
        FIT,
    ]));
    let output = dir.join("sample.json");
    let status = run(&[
        "held-out-density",
        EXPORTED,
        EVENTS,
        "--request",
        HELD_OUT,
        "--posterior-sample",
        SAMPLE,
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(status.status.success(), "{}", stderr(&status));
    let at_sample = read_file(&output);
    assert_eq!(at_sample["schema_version"], at_fit["schema_version"]);
    assert_ne!(at_sample, at_fit);
    let neither = run(&["held-out-density", MODEL, EVENTS, "--request", HELD_OUT]);
    assert!(!neither.status.success());
}

#[test]
fn a_group_lasso_fit_refuses_uncertainty_and_bundles_its_request() {
    let model = "validation/covariates_bayesian/fixtures/wt_coefficients.model.json";
    let events = "validation/basic/fixtures/simple_covariate.events.json";
    let request = "validation/covariates_bayesian/fixtures/wt.group-lasso-request.json";
    refused(
        &[
            "fit",
            model,
            events,
            "--optimizer",
            "group-lasso",
            "--group-lasso-request",
            request,
            "--uncertainty-draws",
            "10",
        ],
        "the fit's parameter uncertainty",
    );
    let dir = directory("group_lasso");
    let bundle = dir.join("bundle");
    let output = run(&[
        "fit",
        model,
        events,
        "--optimizer",
        "group-lasso",
        "--group-lasso-request",
        request,
        "--max-iterations",
        "1",
        "--no-uncertainty",
        "--bundle",
        bundle.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(
        std::fs::read(bundle.join("group-lasso-request.json")).unwrap(),
        std::fs::read(root().join(request)).unwrap()
    );
}
