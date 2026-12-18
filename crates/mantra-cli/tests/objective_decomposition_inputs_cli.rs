//! Issue #225's `mantra objective-decomposition` on every document it reads (a fit bundle, a
//! pipeline and each kind of stage result, an iterative two-stage result, occasion and group
//! evaluations, a first-order evaluation) and on the ones it must refuse, through the binary on the
//! basic fixtures. The tables are held to the JSON report of the same input: every number the text
//! prints is the report's, at six decimals.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const INITIAL: &str = "validation/basic/fixtures/simple_initial.model.json";
const TRUTH: &str = "validation/basic/fixtures/simple_truth.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-decomposition-inputs-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(path: &Path) -> String {
    path.display().to_string()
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

fn text(args: &[&str]) -> String {
    String::from_utf8(succeed(args).stdout).unwrap()
}

fn refused(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// The JSON report of `input` (against `against`), every unit listed.
fn report(input: &str, against: Option<&str>) -> Value {
    let mut args = vec![
        "objective-decomposition",
        input,
        "--format",
        "json",
        "--subjects",
        "all",
    ];
    if let Some(against) = against {
        args.extend(["--against", against]);
    }
    serde_json::from_slice(&succeed(&args).stdout).unwrap()
}

fn num(v: &Value) -> String {
    format!("{:.6}", v.as_f64().unwrap())
}

fn evaluate(model: &str, events: &str, out: &Path, extra: &[&str]) -> String {
    let target = s(out);
    let mut args = vec!["evaluate-population", model, events, "--output", &target];
    args.extend(extra);
    succeed(&args);
    target
}

#[test]
fn the_tables_of_a_fit_and_its_comparison_print_the_reports_numbers() {
    let dir = scratch("tables");
    let bundle = dir.join("fit");
    succeed(&[
        "fit",
        INITIAL,
        EVENTS,
        "--max-iterations",
        "3",
        "--no-uncertainty",
        "--bundle",
        &s(&bundle),
    ]);
    let evaluation = evaluate(TRUTH, EVENTS, &dir.join("truth.json"), &[]);
    let b = s(&bundle);
    let json = report(&b, Some(&evaluation));
    let population = &json["population"];
    let tables = text(&[
        "objective-decomposition",
        &b,
        "--against",
        &evaluation,
        "--subjects",
        "2",
    ]);

    // The header names the fit's own objective and file.
    assert!(
        tables.starts_with(&format!(
            "Objective LaplaceContinuous of {} (fit_result).",
            bundle.join("estimates.json").display()
        )),
        "{tables}"
    );
    let total = &population["total_nll"];
    assert!(tables.contains(&format!(
        "Total NLL {} (OFV {})",
        num(total),
        format_args!("{:.6}", 2.0 * total.as_f64().unwrap())
    )));
    // The endpoint row: its likelihood, its record counts and its data NLL.
    let endpoint = &population["endpoints"][0];
    let row = tables
        .lines()
        .find(|l| l.starts_with("DV ") && l.contains(endpoint["likelihood"].as_str().unwrap()))
        .unwrap_or_else(|| panic!("no endpoint row: {tables}"));
    assert!(row.contains("64/0/0/0/0"), "{row}");
    assert!(row.contains(&num(&endpoint["data_nll"])), "{row}");
    for term in population["shared"].as_array().unwrap() {
        assert!(tables.contains(&num(&term["nll"])), "{term}");
    }
    let r = &population["reconciliation"];
    assert!(tables.contains(&format!(
        "Terms sum to {}; residual",
        num(&r["sum_of_terms"])
    )));
    assert!(tables.contains("(within)."));
    // Two of eight units, the rest counted.
    let units = json["units"].as_array().unwrap();
    for unit in &units[..2] {
        let name = unit["unit"].as_str().unwrap();
        let line = tables.lines().find(|l| l.starts_with(name)).unwrap();
        assert!(
            line.contains(&num(&unit["decomposition"]["objective_nll"])),
            "{line}"
        );
    }
    assert!(!tables.contains(units[2]["unit"].as_str().unwrap()));
    assert!(tables.contains(&format!(
        "(2 of {} units shown; --subjects all lists every one.)",
        units.len()
    )));
    // The path: a row per accepted step and initial to final, each change the report's.
    let path = &json["path"];
    assert!(tables.contains(&format!(
        "Path (optimizer_iterations): {} accepted point(s).",
        path["accepted_points"]
    )));
    let first = &path["transitions"][0];
    let line = tables
        .lines()
        .find(|l| l.starts_with("initial") && l.contains("step 1"))
        .unwrap();
    assert!(line.contains(&num(&first["delta_total_nll"])), "{line}");
    let whole = &path["initial_to_final"];
    let line = tables
        .lines()
        .find(|l| l.starts_with("initial") && l.contains("final"))
        .unwrap();
    assert!(line.contains(&num(&whole["delta_total_nll"])), "{line}");
    // The comparison: the delta, the model note, the endpoint and shared rows.
    let c = &json["comparison"];
    assert!(tables.contains(&format!(
        "Against {evaluation}: dNLL {} (dOFV {}), input minus against.",
        num(&c["delta_total_nll"]),
        num(&c["delta_total_ofv"])
    )));
    assert!(tables.contains(
        "Note: the two inputs were evaluated under different model packages: each endpoint term is at its own model's joint mode."
    ));
    let e = &c["endpoints"][0];
    let line = tables
        .lines()
        .find(|l| l.starts_with("DV") && l.contains("same"))
        .unwrap();
    for key in ["data_nll", "against_data_nll", "delta_nll"] {
        assert!(line.contains(&num(&e[key])), "{key}: {line}");
    }
    for term in c["shared"].as_array().unwrap() {
        assert!(tables.contains(&num(&term["delta_nll"])), "{term}");
    }

    // Written to a file instead, the same text.
    let file = dir.join("tables.txt");
    let output = succeed(&[
        "objective-decomposition",
        &b,
        "--against",
        &evaluation,
        "--subjects",
        "2",
        "--format",
        "text",
        "--output",
        &s(&file),
    ]);
    assert!(output.stdout.is_empty());
    assert_eq!(
        fs::read_to_string(&file).unwrap().trim_end(),
        tables.trim_end()
    );
    let error = refused(&["objective-decomposition", &b, "--subjects", "some"]);
    assert!(
        error.contains("--subjects takes a count or `all`, got some"),
        "{error}"
    );
}

#[test]
fn a_pipeline_reads_its_authoritative_stage_and_each_stage_its_own_law() {
    let dir = scratch("pipeline");
    let request = dir.join("pipeline.json");
    fs::write(
        &request,
        serde_json::to_vec(&json!({
            "schema_version": "mantra.fit-pipeline-request/v1alpha1",
            "stages": [
                {"id": "fo", "optimizer": "full-fisher-rao-trust-region",
                 "continuation": "allow_finite_seed",
                 "config": {"max_iterations": 20,
                            "population_objective": {"kind": "first_order_gaussian_continuous"}}},
                {"id": "its", "optimizer": "iterative-two-stage", "from": "fo",
                 "continuation": "allow_finite_seed",
                 "config": {"max_iterations": 2,
                            "population_objective": {"kind": "iterative_two_stage_gaussian"}}},
                {"id": "laplace", "optimizer": "rtr", "from": "its",
                 "config": {"max_iterations": 100}}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let result = dir.join("pipeline.result.json");
    succeed(&[
        "fit-pipeline",
        INITIAL,
        EVENTS,
        &s(&request),
        "--no-uncertainty",
        "--output",
        &s(&result),
    ]);
    let pipeline: Value = serde_json::from_slice(&fs::read(&result).unwrap()).unwrap();
    assert_eq!(pipeline["authoritative_stage"], "laplace");

    let whole = report(&s(&result), None);
    assert_eq!(whole["input"]["kind"], "pipeline_result");
    assert_eq!(whole["input"]["stage"], "laplace");
    assert_eq!(whole["input"]["objective_name"], "LaplaceContinuous");
    assert_eq!(whole["status"], "available");

    // A pipeline with no authoritative stage is written without the field; it is still a pipeline,
    // read at the last stage that ran (issue #324: it was refused as an unknown document).
    let mut without = pipeline.clone();
    without
        .as_object_mut()
        .unwrap()
        .remove("authoritative_stage");
    let stages_ran = without["stages"].as_array().unwrap().len();
    without["stages"]
        .as_array_mut()
        .unwrap()
        .truncate(stages_ran - 1);
    let unauthoritative = dir.join("pipeline.unauthoritative.json");
    fs::write(&unauthoritative, serde_json::to_vec(&without).unwrap()).unwrap();
    let last = report(&s(&unauthoritative), None);
    assert_eq!(last["input"]["kind"], "pipeline_result");
    assert_eq!(last["input"]["stage"], "its");
    assert_eq!(last["input"]["objective_name"], "IterativeTwoStageGaussian");

    let mut stages = std::collections::BTreeMap::new();
    for stage in pipeline["stages"].as_array().unwrap() {
        let id = stage["stage_id"].as_str().unwrap().to_string();
        let path = dir.join(format!("{id}.stage.json"));
        fs::write(
            &path,
            serde_json::to_vec(&stage["outcome"]["result"]).unwrap(),
        )
        .unwrap();
        stages.insert(id, (path, stage["outcome"]["result"].clone()));
    }
    // The authoritative stage alone is the same decomposition as the pipeline's.
    let laplace = report(&s(&stages["laplace"].0), None);
    assert_eq!(laplace["input"]["kind"], "stage_result");
    assert_eq!(laplace["input"]["stage"], "laplace");
    assert_eq!(laplace["population"], whole["population"]);
    // The first-order law has none, by name, and says so in the tables.
    let fo = report(&s(&stages["fo"].0), None);
    assert_eq!(
        fo["input"]["objective_name"],
        "FirstOrderGaussianContinuous"
    );
    assert_eq!(
        fo["status"]["unavailable"]["reason"], "joint_gaussian_law",
        "{}",
        fo["status"]
    );
    let tables = text(&["objective-decomposition", &s(&stages["fo"].0)]);
    // The reason by its wire name, never the Rust debug form.
    assert!(
        tables.contains("No decomposition: joint_gaussian_law ("),
        "{tables}"
    );
    assert!(!tables.contains("JointGaussianLaw"), "{tables}");
    // The iterative two-stage stage, and its result read on its own.
    let its = report(&s(&stages["its"].0), None);
    assert_eq!(its["input"]["objective_name"], "IterativeTwoStageGaussian");
    assert_eq!(its["status"], "available");
    let raw = dir.join("its.result.json");
    let inner = &stages["its"].1["payload"]["result"];
    fs::write(&raw, serde_json::to_vec(inner).unwrap()).unwrap();
    let alone = report(&s(&raw), None);
    assert_eq!(alone["input"]["kind"], "iterative_two_stage_result");
    assert_eq!(alone["input"]["objective_name"], inner["evaluator"]);
    assert_eq!(alone["population"], its["population"]);

    // Two stages of different laws are not compared.
    let error = refused(&[
        "objective-decomposition",
        &s(&stages["laplace"].0),
        "--against",
        &s(&stages["fo"].0),
    ]);
    assert!(error.contains("has no available decomposition"), "{error}");
}

#[test]
fn occasion_and_group_evaluations_are_decomposed_by_their_units() {
    let dir = scratch("structured");
    let occasion = evaluate(
        "fixtures/one_compartment_oral_bounded_iov.model.json",
        "fixtures/one_compartment_oral_iov.events.json",
        &dir.join("occasion.json"),
        &[],
    );
    let evaluation: Value = serde_json::from_slice(&fs::read(&occasion).unwrap()).unwrap();
    let json = report(&occasion, None);
    assert_eq!(json["input"]["kind"], "occasion_population_evaluation");
    assert_eq!(json["status"], "available");
    assert_eq!(json["units_total"], evaluation["total_subjects"]);
    assert_eq!(json["population"]["total_nll"], evaluation["objective"]);

    let group = evaluate(
        "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        &dir.join("group.json"),
        &[],
    );
    let evaluation: Value = serde_json::from_slice(&fs::read(&group).unwrap()).unwrap();
    let json = report(&group, None);
    assert_eq!(json["input"]["kind"], "group_modes_evaluation");
    let labels: Vec<&Value> = evaluation["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| &g["group_label"])
        .collect();
    let units: Vec<&Value> = json["units"]
        .as_array()
        .unwrap()
        .iter()
        .map(|u| &u["unit"])
        .collect();
    assert_eq!(units, labels);
    let tables = text(&["objective-decomposition", &group]);
    assert!(tables.contains("(group_modes_evaluation)"), "{tables}");
    assert!(tables.contains(&format!(
        "Total NLL {}",
        num(&json["population"]["total_nll"])
    )));
    // A group evaluation and a subject one are not on the same data here.
    let subjects = evaluate(TRUTH, EVENTS, &dir.join("truth.json"), &[]);
    let error = refused(&["objective-decomposition", &subjects, "--against", &group]);
    assert!(
        error.contains("they were evaluated on different data (event fingerprints"),
        "{error}"
    );
}

#[test]
fn documents_it_cannot_read_or_compare_are_refused_by_name() {
    let dir = scratch("refusals");
    let laplace = evaluate(TRUTH, EVENTS, &dir.join("laplace.json"), &[]);
    let agq = evaluate(TRUTH, EVENTS, &dir.join("agq.json"), &["--agq-nodes", "2"]);
    let error = refused(&["objective-decomposition", &agq, "--against", &laplace]);
    assert!(
        error.contains(
            "they are values of different objectives (AdaptiveGaussHermiteContinuous and LaplaceContinuous)"
        ),
        "{error}"
    );
    // A first-order evaluation: read, and named unavailable.
    let fo = evaluate(
        "validation/design_information/fixtures/oral_combined.model.json",
        "validation/design_information/fixtures/oral.events.json",
        &dir.join("fo.json"),
        &["--population-objective", "first-order-gaussian-continuous"],
    );
    let json = report(&fo, None);
    assert_eq!(json["input"]["kind"], "first_order_evaluation");
    assert_eq!(
        json["status"]["unavailable"]["reason"], "joint_gaussian_law",
        "{}",
        json["status"]
    );
    assert!(json["population"].is_null());
    let error = refused(&["objective-decomposition", &laplace, "--against", &fo]);
    assert!(
        error.contains(&format!("{fo} has no available decomposition")),
        "{error}"
    );

    // Not a document it reads, not JSON, not a bundle, a bundle with nothing to decompose.
    let error = refused(&["objective-decomposition", EVENTS]);
    assert!(
        error.contains("is none of the documents objective-decomposition reads"),
        "{error}"
    );
    let not_json = dir.join("notes.txt");
    fs::write(&not_json, "plain text").unwrap();
    assert!(refused(&["objective-decomposition", &s(&not_json)]).contains("is not JSON"));
    let empty = dir.join("empty");
    fs::create_dir_all(&empty).unwrap();
    let error = refused(&["objective-decomposition", &s(&empty)]);
    assert!(error.contains("empty"), "{error}");
    let simulation = dir.join("simulation");
    succeed(&[
        "simulate",
        TRUTH,
        EVENTS,
        "--replicates",
        "1",
        "--seed",
        "87",
        "--bundle",
        &s(&simulation),
    ]);
    let error = refused(&["objective-decomposition", &s(&simulation)]);
    assert!(
        error.contains("holds neither fit estimates nor a population evaluation"),
        "{error}"
    );
    assert!(refused(&["objective-decomposition", "no/such.json"]).contains("read no/such.json"));
    // An evaluation without its source cannot be identified against another.
    let mut anonymous: Value = serde_json::from_slice(&fs::read(&laplace).unwrap()).unwrap();
    anonymous.as_object_mut().unwrap().remove("source");
    let anonymous_path = dir.join("anonymous.json");
    fs::write(&anonymous_path, serde_json::to_vec(&anonymous).unwrap()).unwrap();
    let error = refused(&[
        "objective-decomposition",
        &s(&anonymous_path),
        "--against",
        &laplace,
    ]);
    assert!(
        error.contains("records no model hash or event fingerprint"),
        "{error}"
    );
    // Nor one written before a decomposition was recorded.
    let mut old = anonymous.clone();
    old.as_object_mut()
        .unwrap()
        .remove("objective_decomposition");
    let old_path = dir.join("old.json");
    fs::write(&old_path, serde_json::to_vec(&old).unwrap()).unwrap();
    let json = report(&s(&old_path), None);
    assert_eq!(
        json["status"]["unavailable"]["reason"], "not_recorded",
        "{}",
        json["status"]
    );
}
