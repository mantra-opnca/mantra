//! `mantra postre` through the binary (issue #318, `docs/postre.md`): every leaf of the command
//! group on a marginal (subject-surface) bank and on a draw bank of one small base fit, and every
//! refusal the command arm itself words.
//!
//! The base fit is the simple population's, with two declared baseline covariates the model does
//! not read (as `mantra-postre`'s own tests build it). It and each bank are made once per test
//! binary; every test writes its requests and reports under its own directory.

use mantra_api::types::math::exp;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const IOV_MODEL: &str = "fixtures/one_compartment_oral_iov_formulation.model.json";
const IOV_EVENTS: &str = "fixtures/one_compartment_oral_iov.events.json";
const GROUP_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_iov.model.json";
const GROUP_EVENTS: &str = "fixtures/one_compartment_iv_bolus_group_iov.events.json";

const REQUEST_SCHEMA: &str = "mantra.postre-request/v1alpha1";
const BANK_SCHEMA: &str = "mantra.postre-bank/v1alpha1";
const DRAW_BANK_SCHEMA: &str = "mantra.postre-draw-bank/v1alpha1";
const DRAW_OBJECTIVE: &str = "ImportanceRecycledMarginalContinuous";
const SURFACE_OBJECTIVE: &str = "SurfaceRecycledLaplaceContinuous";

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
    let path =
        std::env::temp_dir().join(format!("mantra-postre-cli-{}-{label}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn write(directory: &Path, name: &str, value: &Value) -> String {
    let path = directory.join(name);
    std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
    path.to_str().unwrap().to_owned()
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// A request: the bank section and whatever sections `rest` (an object) adds.
fn request(directory: &Path, name: &str, bank: Value, rest: Value) -> String {
    let mut document = json!({"schema_version": REQUEST_SCHEMA, "bank": bank});
    for (key, value) in rest.as_object().unwrap() {
        document[key] = value.clone();
    }
    write(directory, name, &document)
}

struct Base {
    events: String,
    fit: String,
}

/// The simple population with each subject's weight and age declared, and its fit.
fn base() -> &'static Base {
    static BASE: OnceLock<Base> = OnceLock::new();
    BASE.get_or_init(|| {
        let directory = directory("base");
        let mut document: Value =
            serde_json::from_slice(&std::fs::read(root().join(EVENTS)).unwrap()).unwrap();
        let mut subjects: Vec<String> = document["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["subject"].as_str().unwrap().to_owned())
            .collect();
        subjects.sort();
        subjects.dedup();
        let weights = [52.0, 61.0, 70.0, 78.0, 85.0, 93.0, 104.0, 118.0];
        let ages = [44.0, 23.0, 67.0, 35.0, 51.0, 29.0, 60.0, 38.0];
        let records = document["records"].as_array_mut().unwrap();
        for (i, subject) in subjects.iter().enumerate() {
            let values = [("WT", weights[i % 8]), ("AGE", ages[i % 8])];
            for (k, (id, value)) in values.into_iter().enumerate() {
                records.push(json!({
                    "subject": subject, "time": 0.0, "order": null,
                    "source_row": 10_000 + 2 * i + k, "kind": "covariate_value",
                    "covariate": id, "value": value
                }));
            }
        }
        document["covariates"] = json!([
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 30.0, "upper": 150.0},
             "missingness": {"policy": "forbidden"}},
            {"id": "AGE", "value": {"type": "numeric", "unit": "a", "lower": 18.0, "upper": 90.0},
             "missingness": {"policy": "forbidden"}}
        ]);
        let events = write(&directory, "events.json", &document);
        let fit = run(&["fit", MODEL, &events]);
        let result = json_of(&fit);
        assert_eq!(result["converged"], true);
        let path = directory.join("fit.json");
        std::fs::write(&path, &fit.stdout).unwrap();
        Base {
            events,
            fit: path.to_str().unwrap().to_owned(),
        }
    })
}

fn group(parameter: &str, covariate: &str, reference: f64) -> Value {
    json!({"individual_parameter": parameter, "covariate": covariate, "entry": "multiplicative",
           "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": reference}]})
}

fn groups() -> Value {
    json!([group("CL_i", "WT", 70.0), group("V_i", "AGE", 40.0)])
}

/// A two-axis covariance design: wide (the methods' bank) or narrow (one the reference leaves).
fn surface_design(wide: bool) -> Value {
    let (points, scrambles, inflation) = if wide { (32, 3, 4.0) } else { (16, 2, 0.5) };
    json!({"axes": ["CL", "V"], "seed": 318,
           "design": {"kind": "sobol_covariance", "points_per_scramble": points,
                      "scrambles": scrambles, "diagnostic_scrambles": 1, "inflation": inflation}})
}

fn draw_design(follow_rounds: Option<usize>) -> Value {
    let mut design = json!({"kind": "importance_draws", "draws": 40});
    if let Some(rounds) = follow_rounds {
        design["follow_rounds"] = json!(rounds);
    }
    json!({"axes": ["CL", "V", "Ka"], "seed": 318, "design": design})
}

fn build_bank(directory: &Path, name: &str, bank: Value, extra: &[&str]) -> String {
    let base = base();
    let request = request(directory, &format!("{name}.request.json"), bank, json!({}));
    let output = directory.join(format!("{name}.json"));
    let output = output.to_str().unwrap().to_owned();
    let mut args = vec![
        "postre",
        "bank",
        MODEL,
        &base.events,
        "--fit-result",
        &base.fit,
        "--request",
        &request,
        "--output",
        &output,
    ];
    args.extend_from_slice(extra);
    let built = run(&args);
    assert!(built.status.success(), "{}", stderr(&built));
    output
}

/// The wide marginal bank the methods read.
fn surface_bank() -> &'static str {
    static BANK: OnceLock<String> = OnceLock::new();
    BANK.get_or_init(|| build_bank(&directory("banks"), "wide", surface_design(true), &[]))
}

/// The narrow marginal bank: the selection's reference leaves it, and an augmentation extends it.
fn narrow_bank() -> &'static str {
    static BANK: OnceLock<String> = OnceLock::new();
    BANK.get_or_init(|| build_bank(&directory("banks"), "narrow", surface_design(false), &[]))
}

fn draw_bank() -> &'static str {
    static BANK: OnceLock<String> = OnceLock::new();
    BANK.get_or_init(|| build_bank(&directory("banks"), "draws", draw_design(None), &[]))
}

/// `mantra postre LEAF MODEL EVENTS --fit-result FIT --bank BANK --request REQUEST [extra]`.
fn on_bank(leaf: &str, bank: &str, request: &str, extra: &[&str]) -> Output {
    let base = base();
    let mut args = vec![
        "postre",
        leaf,
        MODEL,
        &base.events,
        "--fit-result",
        &base.fit,
        "--bank",
        bank,
        "--request",
        request,
    ];
    args.extend_from_slice(extra);
    run(&args)
}

fn refused_on_bank(leaf: &str, bank: &str, request: &str, extra: &[&str], phrase: &str) {
    let output = on_bank(leaf, bank, request, extra);
    assert!(!output.status.success(), "postre {leaf} {extra:?} ran");
    let message = stderr(&output);
    assert!(
        message.contains(phrase),
        "postre {leaf} {extra:?}: {message}"
    );
}

#[test]
fn bank_builds_a_marginal_bank_that_checks_out_in_the_order_it_was_summed() {
    let directory = directory("marginal");
    let bank = read(surface_bank());
    assert_eq!(bank["schema_version"], BANK_SCHEMA);
    assert_eq!(bank["subjects"].as_array().unwrap().len(), 8);
    // The anchor and three training and one diagnostic scrambles of 32 points.
    assert_eq!(bank["points"].as_array().unwrap().len(), 1 + 4 * 32);
    assert_eq!(bank["points"][0]["role"], "anchor");
    assert_eq!(bank["checks"]["passed"], true);
    let report = json_of(&run(&["postre", "check", surface_bank()]));
    assert_eq!(
        report["schema_version"],
        "mantra.postre-bank-check/v1alpha1"
    );
    assert_eq!(report["passed"], true);
    assert_eq!(report["digest_matches"], true);
    assert_eq!(report["totals"]["points"], 129);
    assert_eq!(
        report["checks"]["fit_objective"],
        bank["checks"]["fit_objective"]
    );
    // A bank summed as a pairwise tree is checked in that order, to a file.
    let relaxed = build_bank(
        &directory,
        "relaxed",
        surface_design(false),
        &["--numerical-mode", "relaxed"],
    );
    let output = directory.join("relaxed.check.json");
    let checked = run(&[
        "postre",
        "check",
        &relaxed,
        "--numerical-mode",
        "relaxed",
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(checked.status.success(), "{}", stderr(&checked));
    let report = read(output.to_str().unwrap());
    assert_eq!(report["passed"], true);
    assert_eq!(report["totals"]["points"], 49);
}

#[test]
fn bank_appends_an_augmentation_to_its_parent() {
    let directory = directory("augment");
    let mut design = surface_design(false);
    design["augmentation"] = json!({"scrambles": 1, "points": [[1.4, 2.9]]});
    let child = build_bank(&directory, "child", design, &["--parent", narrow_bank()]);
    let (parent, bank) = (read(narrow_bank()), read(&child));
    assert_eq!(bank["parent"], parent["digest"]);
    let (before, after) = (
        parent["points"].as_array().unwrap(),
        bank["points"].as_array().unwrap(),
    );
    // One further scramble of 16 points and the one declared point, after the parent's own.
    assert_eq!(after.len(), before.len() + 16 + 1);
    assert_eq!(&after[..before.len()], &before[..]);
    let report = json_of(&run(&[
        "postre",
        "check",
        &child,
        "--parent",
        narrow_bank(),
    ]));
    assert_eq!(report["passed"], true);
    assert_eq!(report["totals"]["points"], 66);
    // The other way round the parent is not one: the check fails and says why.
    let reversed = run(&["postre", "check", narrow_bank(), "--parent", &child]);
    assert_eq!(reversed.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&reversed.stdout).unwrap();
    assert_eq!(report["passed"], false);
    let problems = report["structure_problems"].to_string();
    assert!(
        problems.contains("the bank does not name this parent"),
        "{problems}"
    );
}

#[test]
fn check_fails_a_bank_with_an_edited_value() {
    let directory = directory("edited");
    let mut bank = read(narrow_bank());
    let value = bank["points"][1]["nll"][0].as_f64().unwrap();
    bank["points"][1]["nll"][0] = json!(value + 1.0);
    let edited = write(&directory, "edited.json", &bank);
    let output = run(&["postre", "check", &edited]);
    assert_eq!(output.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        report["schema_version"],
        "mantra.postre-bank-check/v1alpha1"
    );
    assert_eq!(report["passed"], false);
    assert_eq!(report["digest_matches"], false);
    assert_eq!(report["checks"]["passed"], false);
    assert!(
        report["checks"]["reconciliation_max_relative"]
            .as_f64()
            .unwrap()
            > 1e-3
    );
    assert!(report["structure_problems"]
        .to_string()
        .contains("the digest does not match the content"));
}

#[test]
fn bank_builds_a_draw_bank_from_an_importance_design() {
    let bank = read(draw_bank());
    assert_eq!(bank["schema_version"], DRAW_BANK_SCHEMA);
    assert_eq!(
        bank["estimand"],
        "the exact marginal likelihood, by importance sampling"
    );
    assert_eq!(bank["effects"], json!(["ETA_CL", "ETA_V", "ETA_KA"]));
    assert_eq!(bank["proposal"]["draws"], 40);
    assert_eq!(bank["subjects"].as_array().unwrap().len(), 8);
    // The importance estimate of the marginal likelihood sits beside the fit's Laplace value.
    let fit = read(&base().fit);
    assert_eq!(
        bank["checks"]["base_laplace"],
        fit["population_evaluation"]["objective"]
    );
    let estimate = bank["checks"]["base_estimate"].as_f64().unwrap();
    let laplace = bank["checks"]["base_laplace"].as_f64().unwrap();
    assert!((estimate - laplace).abs() < 1.0, "{estimate} vs {laplace}");
}

#[test]
fn each_leaf_refuses_a_fit_of_a_structure_it_does_not_read() {
    let directory = directory("structured");
    let fitted = |name: &str, model: &str, events: &str| {
        let fit = run(&["fit", model, events, "--max-iterations", "5"]);
        assert!(fit.status.success(), "{}", stderr(&fit));
        let path = directory.join(name);
        std::fs::write(&path, &fit.stdout).unwrap();
        path.to_str().unwrap().to_owned()
    };
    let occasion = fitted("iov.fit.json", IOV_MODEL, IOV_EVENTS);
    let group = fitted("group.fit.json", GROUP_MODEL, GROUP_EVENTS);
    let request = request(
        &directory,
        "request.json",
        surface_design(false),
        json!({
            "candidates": {"groups": groups()}, "stepwise": {}, "full_model": {},
            "frem": {"covariates": []},
            "projpred": {"reference": {"kind": "gaussian", "scale": 1.0}, "seed": 7,
                         "fold_seed": 3}
        }),
    );
    // The fit is read before the bank, so no bank need exist.
    let args = |leaf: &'static str, group_fit: bool| {
        let (model, events, fit) = if group_fit {
            (GROUP_MODEL, GROUP_EVENTS, &group)
        } else {
            (IOV_MODEL, IOV_EVENTS, &occasion)
        };
        let mut args = vec!["postre", leaf, model, events, "--fit-result", fit];
        args.extend_from_slice(&["--request", &request]);
        if leaf != "bank" {
            args.extend_from_slice(&["--bank", "absent.json"]);
        }
        if leaf == "refit" {
            args.extend_from_slice(&["--selection", "absent.json"]);
        }
        args
    };
    // A subject-surface bank reads a fit with occasion effects; this one did not converge, and
    // the others get as far as the bank they are given.
    refused(&args("bank", false), "a bank needs a qualified base fit");
    for leaf in ["select", "stepwise", "lasso", "refit"] {
        refused(&args(leaf, false), "absent.json");
    }
    for leaf in ["bank", "select", "stepwise", "lasso", "refit"] {
        refused(
            &args(leaf, true),
            &format!("mantra postre {leaf} reads a single-level or occasion-level fit"),
        );
    }
    // One conditional distribution of a subject's own effects: no draw bank and no `--exact`.
    refused(
        &args("search", false),
        "`mantra postre search` reads a single-level fit",
    );
    let mut exact = args("stepwise", false);
    exact.truncate(exact.len() - 2);
    exact.push("--exact");
    refused(&exact, "`--exact` reads a single-level fit");
    for leaf in ["projpred", "frem", "full-model"] {
        refused(
            &args(leaf, false),
            &format!("mantra postre {leaf} reads a single-level fit"),
        );
    }
}

#[test]
fn surface_fits_the_declared_surfaces_and_the_defaults_without_a_section() {
    let directory = directory("surface");
    let declared = request(
        &directory,
        "declared.json",
        surface_design(true),
        json!({"surface": {"support": {"local_error_max": 1.0, "nearest_distance_multiple": 4.0}}}),
    );
    let bare = request(&directory, "bare.json", surface_design(true), json!({}));
    let bank = read(surface_bank());
    let with = json_of(&run(&[
        "postre",
        "surface",
        surface_bank(),
        "--request",
        &declared,
    ]));
    let without = json_of(&run(&[
        "postre",
        "surface",
        surface_bank(),
        "--request",
        &bare,
        "--threads",
        "1",
    ]));
    for report in [&with, &without] {
        assert_eq!(
            report["schema_version"],
            "mantra.postre-surface-report/v1alpha1"
        );
        assert_eq!(report["bank_digest"], bank["digest"]);
        assert_eq!(report["primary"]["kind"], "shared_radial");
        assert_eq!(report["primary"]["subjects_with_surface"], 8);
        assert_eq!(report["comparators"][0]["kind"], "local_quadratic");
        // 32 diagnostic points of 8 subjects, none read by the tuning.
        assert_eq!(report["primary"]["diagnostic_absolute"]["count"], 256);
    }
    assert_eq!(with["request"]["support"]["local_error_max"], 1.0);
    assert_eq!(without["request"]["support"]["local_error_max"], 0.25);
}

#[test]
fn select_extends_the_bank_and_refit_reads_its_selection() {
    let directory = directory("select");
    let request = request(
        &directory,
        "request.json",
        surface_design(false),
        json!({
            "candidates": {"groups": groups()},
            "reference": {"arm": {"kind": "gaussian_map", "scale": 1.0, "starts": 1}, "seed": 5,
                          "draws": 100},
            "selection": {"loss_tolerance": 2.0, "probability": 0.8, "folds": 4, "fold_seed": 9,
                          "cv_tolerance": 1.0, "fold_prior_scale": 0.5},
            "augmentation_loop": {"max_rounds": 4, "points_per_round": 24, "margin": 0.25},
            "refit": {"max_near_equivalent": 0}
        }),
    );
    refused_on_bank(
        "select",
        narrow_bank(),
        &request,
        &[],
        "name where with --bank-output",
    );
    let extended = directory.join("extended.json");
    let extended = extended.to_str().unwrap();
    let selection_path = directory.join("selection.json");
    let selection_path = selection_path.to_str().unwrap();
    let selected = on_bank(
        "select",
        narrow_bank(),
        &request,
        &["--bank-output", extended, "--output", selection_path],
    );
    assert!(selected.status.success(), "{}", stderr(&selected));
    let selection = read(selection_path);
    assert_eq!(
        selection["schema_version"],
        "mantra.postre-selection/v1alpha1"
    );
    assert_eq!(selection["objective"], SURFACE_OBJECTIVE);
    assert_eq!(
        selection["reference"]["objective"],
        "recycled_map(gaussian_group)"
    );
    // The narrow bank is left by the reference, so rounds of 24 points were appended, and the
    // selection ran on the bank written at --bank-output.
    let rounds = selection["augmentation"].as_array().unwrap();
    assert!(!rounds.is_empty());
    assert!(rounds[0]["support_exits"].as_u64().unwrap() > 0);
    let (start, bank) = (read(narrow_bank()), read(extended));
    assert_eq!(
        bank["points"].as_array().unwrap().len(),
        start["points"].as_array().unwrap().len() + 24 * rounds.len()
    );
    assert_eq!(selection["bank_digest"], bank["digest"]);
    assert_eq!(
        json_of(&run(&["postre", "check", extended]))["passed"],
        true
    );
    // Four structures of two one-form groups, the selected one among them.
    let structures = selection["selection"]["structures"].as_array().unwrap();
    assert_eq!(structures.len(), 4);
    let chosen = selection["selection"]["selected"].as_u64().unwrap() as usize;
    let chosen_label = structures[chosen]["label"].clone();

    let refit = json_of(&on_bank(
        "refit",
        extended,
        &request,
        &["--selection", selection_path],
    ));
    assert_eq!(refit["schema_version"], "mantra.postre-refit/v1alpha1");
    assert_eq!(refit["bank_digest"], bank["digest"]);
    let refits = refit["structures"].as_array().unwrap();
    let of_selected = refits
        .iter()
        .find(|s| s["roles"].to_string().contains("selected"))
        .expect("the selected structure is refitted");
    assert_eq!(of_selected["label"], chosen_label);
    for structure in refits {
        assert_eq!(structure["refit"]["objective_name"], "LaplaceContinuous");
        assert_eq!(
            structure["frozen_fit"]["objective_name"],
            "FrozenNuisanceLaplaceContinuous"
        );
        // Freeing Omega and Sigma can only lower the frozen-nuisance optimum.
        let free = structure["refit"]["objective"].as_f64().unwrap();
        let frozen = structure["frozen_fit"]["objective"].as_f64().unwrap();
        assert!(free <= frozen + 1e-6, "{free} above {frozen}");
    }
    assert_eq!(refit["near_equivalent"]["max_near_equivalent"], 0);
    // The selection names the bank it ran on; the bank it started from is another.
    refused_on_bank(
        "refit",
        narrow_bank(),
        &request,
        &["--selection", selection_path],
        "the selection was made on another bank",
    );
}

#[test]
fn stepwise_lasso_and_search_run_on_a_draw_bank() {
    let directory = directory("draw-methods");
    let request = request(
        &directory,
        "request.json",
        draw_design(None),
        json!({
            "candidates": {"groups": groups()}, "stepwise": {},
            "lasso": {"fold_seed": 3, "lambdas": 4, "folds": 2},
            "search": {"method": "cossac_like", "seed": 11}
        }),
    );
    let stepwise = json_of(&on_bank("stepwise", draw_bank(), &request, &[]));
    assert_eq!(
        stepwise["schema_version"],
        "mantra.postre-stepwise/v1alpha1"
    );
    assert_eq!(stepwise["objective"], DRAW_OBJECTIVE);
    assert_eq!(stepwise["steps"][0]["phase"], "forward");
    assert_eq!(stepwise["steps"][0]["from"], "base");
    assert_eq!(stepwise["failed_fits"], 0);
    // A draw bank re-estimates every location: the fit reports its shared coordinates and tails.
    assert_eq!(stepwise["fit"]["shared"][0]["coordinate"], "log_CL");
    assert!(stepwise["fit"]["pareto"]["largest"].is_number());
    assert_eq!(stepwise["redraws"][0]["round"], 1);
    assert!(stepwise["redraws"][0]["bank_digest"].is_string());

    let lasso = json_of(&on_bank("lasso", draw_bank(), &request, &[]));
    assert_eq!(lasso["schema_version"], "mantra.postre-lasso/v1alpha1");
    assert_eq!(lasso["objective"], DRAW_OBJECTIVE);
    assert_eq!(lasso["path"].as_array().unwrap().len(), 4);
    assert_eq!(lasso["folds"].as_array().unwrap().len(), 2);
    // At the largest penalty no group is active.
    assert_eq!(lasso["path"][0]["point"]["active_groups"], json!([]));
    assert_eq!(lasso["path"][0]["lambda"], lasso["lambda_max"]);
    assert!(lasso["redraws"].is_array());
    assert!(lasso.get("aalasso").is_none());

    let search = json_of(&on_bank("search", draw_bank(), &request, &[]));
    assert_eq!(search["schema_version"], "mantra.covariate-search/v1alpha1");
    assert_eq!(search["objective"], DRAW_OBJECTIVE);
    assert_eq!(search["method"], "cossac_like");
    assert_eq!(search["request"]["seed"], 11);
    assert!(search["stop"].is_string());
    assert!(search["redraws"].is_array());
}

/// `--bundle` (issue #380): each report leaf writes its report under the kind its schema
/// names, beside its request and the fit, and the report is the one `--output` gets.
#[test]
fn a_report_leaf_writes_a_bundle_holding_its_report_under_its_own_kind() {
    let directory = directory("bundles");
    let request = request(
        &directory,
        "request.json",
        surface_design(true),
        json!({
            "candidates": {"groups": groups()}, "stepwise": {},
            "lasso": {"fold_seed": 3, "lambdas": 4, "folds": 4, "rule": "min"}
        }),
    );
    for (leaf, kind, file) in [
        ("stepwise", "postre_stepwise_report", "postre-stepwise.json"),
        ("lasso", "postre_lasso_report", "postre-lasso.json"),
    ] {
        let plain = json_of(&on_bank(leaf, surface_bank(), &request, &[]));
        let bundle = directory.join(format!("{leaf}-bundle"));
        let bundle = bundle.to_str().unwrap();
        let manifest = json_of(&on_bank(
            leaf,
            surface_bank(),
            &request,
            &["--bundle", bundle],
        ));
        assert_eq!(manifest["command"], format!("postre-{leaf}"));
        let kinds: Vec<&str> = manifest["artifacts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["kind"].as_str().unwrap())
            .collect();
        for expected in [kind, "postre_request", "fit_estimates"] {
            assert!(kinds.contains(&expected), "{expected} among {kinds:?}");
        }
        assert_eq!(read(&format!("{bundle}/{file}")), plain);
        assert_eq!(json_of(&run(&["verify-bundle", bundle]))["valid"], true);
        // An existing bundle is not replaced without --overwrite.
        let again = on_bank(leaf, surface_bank(), &request, &["--bundle", bundle]);
        assert!(!again.status.success());
        // With --output too, the report goes there and the bundle is still written.
        let output = directory.join(format!("{leaf}.json"));
        let output = output.to_str().unwrap();
        let both = on_bank(
            leaf,
            surface_bank(),
            &request,
            &["--bundle", bundle, "--overwrite", "--output", output],
        );
        assert!(both.status.success(), "{}", stderr(&both));
        assert_eq!(read(output), plain);
    }
}

#[test]
fn stepwise_and_lasso_run_on_a_marginal_bank() {
    let directory = directory("marginal-methods");
    let request = request(
        &directory,
        "request.json",
        surface_design(true),
        json!({
            "candidates": {"groups": groups()}, "stepwise": {},
            "lasso": {"fold_seed": 3, "lambdas": 4, "folds": 4, "rule": "min"}
        }),
    );
    let bank = read(surface_bank());
    let stepwise = json_of(&on_bank("stepwise", surface_bank(), &request, &[]));
    assert_eq!(
        stepwise["schema_version"],
        "mantra.postre-stepwise/v1alpha1"
    );
    assert_eq!(stepwise["objective"], SURFACE_OBJECTIVE);
    assert_eq!(stepwise["bank_digest"], bank["digest"]);
    assert_eq!(stepwise["failed_fits"], 0);
    // The base structure and one forward fit per group.
    assert_eq!(stepwise["fits"], 3);
    assert_eq!(
        stepwise["steps"][0]["candidates"].as_array().unwrap().len(),
        2
    );
    // The base structure's recycled value is the fit's objective, to the surface's error.
    let base_objective = bank["checks"]["fit_objective"].as_f64().unwrap();
    let forward_from = &stepwise["steps"][0]["candidates"][0];
    assert_eq!(forward_from["df"], 1);
    if stepwise["selected"] == "base" {
        let value = stepwise["fit"]["value"].as_f64().unwrap();
        assert!((value - base_objective).abs() < 1e-3, "{value}");
    }

    let lasso = json_of(&on_bank("lasso", surface_bank(), &request, &[]));
    assert_eq!(lasso["schema_version"], "mantra.postre-lasso/v1alpha1");
    assert_eq!(lasso["objective"], SURFACE_OBJECTIVE);
    assert_eq!(lasso["rule"], "min");
    assert_eq!(lasso["path"].as_array().unwrap().len(), 4);
    assert_eq!(lasso["folds"].as_array().unwrap().len(), 4);
    assert_eq!(lasso["path"][0]["point"]["active_groups"], json!([]));
    assert!(lasso["lambda_chosen"].is_number(), "{}", lasso["failure"]);
    assert!(lasso.get("redraws").is_none());
}

#[test]
fn exact_stepwise_and_lasso_run_on_the_production_objective() {
    let directory = directory("exact");
    let sections = json!({
        "candidates": {"groups": groups()}, "stepwise": {},
        "lasso": {"fold_seed": 3, "lambdas": 3, "folds": 2}
    });
    let on_surface = request(
        &directory,
        "surface.json",
        surface_design(true),
        sections.clone(),
    );
    let on_draws = request(&directory, "draws.json", draw_design(None), sections);
    let base_objective = read(&base().fit)["population_evaluation"]["objective"]
        .as_f64()
        .unwrap();
    for (bank, request) in [(surface_bank(), &on_surface), (draw_bank(), &on_draws)] {
        let digest = read(bank)["digest"].clone();
        let stepwise = json_of(&on_bank("stepwise", bank, request, &["--exact"]));
        assert_eq!(
            stepwise["schema_version"],
            "mantra.postre-stepwise/v1alpha1"
        );
        assert_eq!(stepwise["objective"], "LaplaceContinuous");
        assert_eq!(stepwise["bank_digest"], digest);
        assert_eq!(stepwise["failed_fits"], 0);
        // Every forward candidate is a model refit, which can only lower the base fit's
        // objective.
        for candidate in stepwise["steps"][0]["candidates"].as_array().unwrap() {
            let delta = candidate["delta_ofv"].as_f64().unwrap();
            assert!(delta > -1e-4, "{candidate}");
        }
        if stepwise["selected"] == "base" {
            let value = stepwise["fit"]["value"].as_f64().unwrap();
            assert!((value - base_objective).abs() < 1e-4, "{value}");
        }
        assert!(stepwise.get("redraws").is_none());

        let lasso = json_of(&on_bank("lasso", bank, request, &["--exact"]));
        assert_eq!(lasso["schema_version"], "mantra.postre-lasso/v1alpha1");
        assert_eq!(lasso["objective"], "LaplaceContinuous");
        assert_eq!(lasso["path"].as_array().unwrap().len(), 3);
        // The largest penalty holds every coefficient at zero: the base fit's own objective.
        let first = &lasso["path"][0]["point"];
        assert_eq!(first["active_groups"], json!([]));
        let value = first["value"].as_f64().unwrap();
        assert!((value - base_objective).abs() < 1e-4, "{value}");
    }
}

/// The simple model with its absorption rate called `id` on `domain`.
fn with_absorption_rate(id: &str, domain: &Value) -> Value {
    let mut model = read(root().join(MODEL).to_str().unwrap());
    let science = &mut model["scientific_model"];
    science["parameters"][2]["id"] = json!(id);
    science["parameters"][2]["domain"] = domain.clone();
    science["individual_parameters"][2]["expression"]["args"][0]["id"] = json!(id);
    model
}

/// Issue #511: a shared value is read through its parameter's declared domain, whatever the
/// parameter is called: the base value is the input fit's, the final one the inverse of the
/// declared chart, in stepwise and at every point of the LASSO path. A variance is a variance, and
/// no value is made up for a coordinate that gives none alone.
#[test]
fn exact_shared_values_are_natural_under_every_domain_and_name() {
    type Inverse = fn(f64) -> f64;
    let cases: [(&str, Value, Inverse); 8] = [
        ("Ka", json!("real"), |c| c),
        ("log_Ka", json!("real"), |c| c),
        ("omega_log_cholesky_0_0", json!("real"), |c| c),
        ("Ka", json!("positive"), exp),
        (
            "Ka",
            json!({"bounded": {"lower": 0.0, "upper": 3.0}}),
            |c| 3.0 / (1.0 + exp(-c)),
        ),
        ("Ka", json!({"greater_than": {"lower": 0.2}}), |c| {
            0.2 + exp(c)
        }),
        ("Ka", json!({"less_than": {"upper": 3.0}}), |c| 3.0 - exp(c)),
        ("Ka", json!("nonnegative"), |c| c * c),
    ];
    let one = |k: usize| {
        let (id, domain, inverse) = &cases[k];
        let directory = directory(&format!("domain-{k}"));
        let model = write(&directory, "model.json", &with_absorption_rate(id, domain));
        let request = request(
            &directory,
            "request.json",
            surface_design(true),
            json!({"candidates": {"groups": groups()}, "stepwise": {},
                   "lasso": {"fold_seed": 3, "lambdas": 2, "folds": 2}}),
        );
        let output = |name: &str| directory.join(name).to_str().unwrap().to_owned();
        let (fit, bank) = (output("fit.json"), output("bank.json"));
        let events = &base().events;
        let ran = |args: &[&str]| {
            let output = run(args);
            assert!(output.status.success(), "{domain}: {}", stderr(&output));
        };
        ran(&["fit", &model, events, "--output", &fit]);
        let on_fit = [
            &model[..],
            events,
            "--fit-result",
            &fit,
            "--request",
            &request,
        ];
        ran(&[&["postre", "bank"], &on_fit[..], &["--output", &bank]].concat());
        let estimate = read(&fit)["model"]["parameters"][2]["value"]
            .as_f64()
            .unwrap();
        let check = |shared: &Value| {
            let shared = shared.as_array().unwrap();
            let close = |a: &Value, b: f64| {
                let a = a.as_f64().unwrap();
                assert!((a - b).abs() < 1e-9, "{id} on {domain}: {a} against {b}");
            };
            let of = |target: Value| {
                let mut found = shared.iter().filter(|s| s["target"] == target);
                let one = found.next().unwrap_or_else(|| panic!("no {target}"));
                assert!(found.next().is_none(), "two of {target}");
                one
            };
            let rate = of(json!({"kind": "parameter", "id": id}));
            close(&rate["natural_base"], estimate);
            close(&rate["natural"], inverse(rate["value"].as_f64().unwrap()));
            let variance = of(json!({"kind": "variance", "effect": "ETA_CL"}));
            for (natural, chart) in [("natural", "value"), ("natural_base", "base")] {
                close(
                    &variance[natural],
                    exp(2.0 * variance[chart].as_f64().unwrap()),
                );
            }
            for value in shared {
                let has = |field: &str| value.get(field).is_some();
                assert_eq!(has("natural"), has("natural_base"), "{value}");
                assert_ne!(has("natural"), has("natural_unavailable"), "{value}");
            }
        };
        let exact = ["--bank", &bank, "--exact"];
        let report =
            |leaf: &str| json_of(&run(&[&["postre", leaf], &on_fit[..], &exact[..]].concat()));
        check(&report("stepwise")["fit"]["shared"]);
        for point in report("lasso")["path"].as_array().unwrap() {
            check(&point["point"]["shared"]);
        }
    };
    // Each case is its own fit, bank and searches.
    base();
    std::thread::scope(|scope| {
        for k in 0..cases.len() {
            let one = &one;
            scope.spawn(move || one(k));
        }
    });
}

#[test]
fn the_methods_refuse_what_they_do_not_run_and_name_a_missing_section() {
    let directory = directory("method-refusals");
    let bare = json!({"candidates": {"groups": groups()}});
    let on_surface = request(
        &directory,
        "surface.json",
        surface_design(true),
        bare.clone(),
    );
    let on_draws = request(&directory, "draws.json", draw_design(None), bare);
    // No exact sample-based search, whatever the bank; no search on a marginal bank.
    for (bank, request) in [(surface_bank(), &on_surface), (draw_bank(), &on_draws)] {
        refused_on_bank(
            "search",
            bank,
            request,
            &["--exact"],
            "`mantra postre search --exact` does not exist",
        );
    }
    refused_on_bank(
        "search",
        surface_bank(),
        &on_surface,
        &[],
        "`mantra postre search` reads a draw bank (`importance_draws`)",
    );
    // Each method's own section, on the exact, the draw and the marginal path.
    refused_on_bank(
        "search",
        draw_bank(),
        &on_draws,
        &[],
        "`mantra postre search` needs the request's `search` section",
    );
    for leaf in ["stepwise", "lasso"] {
        let phrase = format!("`mantra postre {leaf}` needs the request's `{leaf}` section");
        for (bank, request) in [(surface_bank(), &on_surface), (draw_bank(), &on_draws)] {
            refused_on_bank(leaf, bank, request, &[], &phrase);
            refused_on_bank(leaf, bank, request, &["--exact"], &phrase);
        }
    }
    // `--exact` reads one form per group.
    let two_forms = json!({
        "candidates": {"groups": [{
            "individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
            "chart": {"kind": "log"},
            "forms": [{"kind": "linear", "reference": 70.0},
                      {"kind": "fractional_polynomial", "powers": [0.5], "reference": 70.0}]
        }]},
        "stepwise": {}
    });
    let surface_two = request(
        &directory,
        "surface-two.json",
        surface_design(true),
        two_forms.clone(),
    );
    let draws_two = request(&directory, "draws-two.json", draw_design(None), two_forms);
    for (bank, request) in [(surface_bank(), &surface_two), (draw_bank(), &draws_two)] {
        refused_on_bank(
            "stepwise",
            bank,
            request,
            &["--exact"],
            "`--exact` reads each group at one form",
        );
    }
    // A file that is neither bank is refused as the bank its schema says it is.
    let complete = request(
        &directory,
        "complete.json",
        draw_design(None),
        json!({
            "candidates": {"groups": groups()}, "stepwise": {}, "full_model": {},
            "frem": {"covariates": []},
            "projpred": {"reference": {"kind": "gaussian", "scale": 1.0}, "seed": 7,
                         "fold_seed": 3}
        }),
    );
    let no_bank = write(&directory, "empty.json", &json!({}));
    let no_draws = write(
        &directory,
        "no-draws.json",
        &json!({"schema_version": DRAW_BANK_SCHEMA}),
    );
    for extra in [&[][..], &["--exact"][..]] {
        refused_on_bank("stepwise", &no_bank, &complete, extra, "read the bank:");
        refused_on_bank(
            "stepwise",
            &no_draws,
            &complete,
            extra,
            "read the individual bank:",
        );
    }
    refused_on_bank("full-model", &no_bank, &complete, &[], "read the bank:");
    for leaf in ["full-model", "projpred", "frem"] {
        refused_on_bank(leaf, &no_draws, &complete, &[], "read the individual bank:");
    }
}

#[test]
fn adjusted_adaptive_lasso_follows_the_full_model_on_a_draw_bank() {
    let directory = directory("aalasso");
    let request = request(
        &directory,
        "request.json",
        draw_design(Some(1)),
        json!({
            "candidates": {"groups": [group("CL_i", "WT", 70.0)]},
            "lasso": {"fold_seed": 3, "lambdas": 4, "folds": 2, "rule": "min",
                      "weights": "adaptive_adjusted"}
        }),
    );
    let report = json_of(&on_bank("lasso", draw_bank(), &request, &[]));
    assert_eq!(report["schema_version"], "mantra.postre-lasso/v1alpha1");
    assert_eq!(report["objective"], DRAW_OBJECTIVE);
    assert_eq!(report["request"]["weights"], "adaptive_adjusted");
    // The weights are from the full model's unpenalized fit, recorded with its standard errors.
    let record = &report["aalasso"];
    assert_eq!(record["groups"].as_array().unwrap().len(), 1);
    assert_eq!(
        record["full_fit"]["coefficients"].as_array().unwrap().len(),
        1
    );
    assert!(record["standard_errors"][0].as_f64().unwrap() > 0.0);
    assert_eq!(report["redraws"][0]["round"], 1);
    assert!(!report["redraws"][0]["subjects"]
        .as_array()
        .unwrap()
        .is_empty());
}

#[test]
fn projpred_projects_a_gaussian_reference_on_a_draw_bank() {
    let directory = directory("projpred");
    let projpred = json!({"reference": {"kind": "gaussian", "scale": 1.0}, "seed": 7,
                          "fold_seed": 3, "folds": 2, "draws": 20, "search_draws": 6,
                          "prediction_draws": 10});
    let request_on_draws = request(
        &directory,
        "request.json",
        draw_design(None),
        json!({"candidates": {"groups": groups()}, "projpred": projpred}),
    );
    let report = json_of(&on_bank("projpred", draw_bank(), &request_on_draws, &[]));
    assert_eq!(report["schema_version"], "mantra.postre-projpred/v1alpha1");
    assert_eq!(report["objective"], DRAW_OBJECTIVE);
    assert_eq!(report["method"], "drawwise_projection(latent_gaussian_kl)");
    assert_eq!(report["reference"]["objective"], "draw_map(gaussian_group)");
    assert_eq!(
        report["reference"]["labels"],
        json!(["CL_i~WT:SCR1_1", "V_i~AGE:SCR2_1"])
    );
    // One forward path from the base to the full structure, the divergence from the reference
    // falling along it.
    let path = report["path"].as_array().unwrap();
    assert_eq!(path.len(), 3);
    assert_eq!(path[0]["label"], "base");
    assert_eq!(path[2]["structure"], json!([1, 1]));
    let divergence = |k: usize| path[k]["mean_divergence"].as_f64().unwrap();
    assert!(divergence(0) > divergence(1) && divergence(1) > divergence(2));
    assert_eq!(report["folds"].as_array().unwrap().len(), 2);
    assert!(report["redraws"].is_array());

    let without = request(
        &directory,
        "without.json",
        draw_design(None),
        json!({"candidates": {"groups": groups()}}),
    );
    refused_on_bank(
        "projpred",
        draw_bank(),
        &without,
        &[],
        "`mantra postre projpred` needs the request's `projpred` section",
    );
    refused_on_bank(
        "projpred",
        surface_bank(),
        &request_on_draws,
        &[],
        "`mantra postre projpred` reads a draw bank (`importance_draws`)",
    );
}

#[test]
fn frem_fits_the_joint_gaussian_on_a_draw_bank() {
    let directory = directory("frem");
    let request_on_draws = request(
        &directory,
        "request.json",
        draw_design(None),
        json!({
            "candidates": {"groups": groups()},
            "frem": {"covariates": [
                {"covariate": "WT", "transform": {"kind": "log", "reference": 70.0}}
            ]}
        }),
    );
    let report = json_of(&on_bank("frem", draw_bank(), &request_on_draws, &[]));
    assert_eq!(report["schema_version"], "mantra.postre-frem-bank/v1alpha1");
    assert_eq!(report["objective"], "ImportanceRecycledFremJointContinuous");
    assert_eq!(
        report["joint_labels"],
        json!(["ETA_CL", "ETA_V", "ETA_KA", "WT"])
    );
    assert_eq!(report["covariates"][0]["covariate"], "WT");
    assert_eq!(report["covariates"][0]["observed"], 8);
    // The mean of ln(WT / 70) over the eight declared weights.
    let weights = [52.0_f64, 61.0, 70.0, 78.0, 85.0, 93.0, 104.0, 118.0];
    let mean = weights
        .iter()
        .map(|w| mantra_types::math::ln(w / 70.0))
        .sum::<f64>()
        / 8.0;
    let estimate = report["covariates"][0]["mean"]["estimate"]
        .as_f64()
        .unwrap();
    assert!((estimate - mean).abs() < 1e-3, "{estimate} vs {mean}");
    let kinds: Vec<&str> = report["subsets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["none", "marginal"]);

    let without = request(
        &directory,
        "without.json",
        draw_design(None),
        json!({"candidates": {"groups": groups()}}),
    );
    refused_on_bank(
        "frem",
        draw_bank(),
        &without,
        &[],
        "`mantra postre frem` needs the request's `frem` section",
    );
    refused_on_bank(
        "frem",
        surface_bank(),
        &request_on_draws,
        &[],
        "`mantra postre frem` reads a draw bank (`importance_draws`)",
    );
}

#[test]
fn full_model_estimates_every_group_on_either_bank() {
    let directory = directory("full-model");
    let sections = json!({"candidates": {"groups": groups()}, "full_model": {"level": 0.9}});
    let on_surface = request(
        &directory,
        "surface.json",
        surface_design(true),
        sections.clone(),
    );
    let on_draws = request(&directory, "draws.json", draw_design(None), sections);
    for (bank, request, objective) in [
        (surface_bank(), &on_surface, SURFACE_OBJECTIVE),
        (draw_bank(), &on_draws, DRAW_OBJECTIVE),
    ] {
        let report = json_of(&on_bank("full-model", bank, request, &[]));
        assert_eq!(
            report["schema_version"],
            "mantra.postre-full-model/v1alpha1"
        );
        assert_eq!(report["objective"], objective);
        assert_eq!(report["request"]["level"], 0.9);
        let estimated = report["groups"].as_array().unwrap();
        let names: Vec<&str> = estimated
            .iter()
            .map(|g| g["group"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["CL_i~WT", "V_i~AGE"]);
        assert_eq!(report["fit"]["coefficients"].as_array().unwrap().len(), 2);
        for group in estimated {
            // One coefficient each: the Wald statistic is its squared z-score, and the interval
            // holds the estimate.
            let coefficient = &group["coefficients"][0];
            let estimate = coefficient["estimate"].as_f64().unwrap();
            let se = coefficient["standard_error"].as_f64().unwrap();
            let wald = group["wald"].as_f64().unwrap();
            assert!(
                (wald - (estimate / se).powi(2)).abs() < 1e-6 * wald.max(1.0),
                "{group}"
            );
            assert!(coefficient["lower"].as_f64().unwrap() < estimate);
            assert!(coefficient["upper"].as_f64().unwrap() > estimate);
        }
        // Only a draw bank's fit is followed through redraws.
        assert_eq!(report.get("redraws").is_some(), objective == DRAW_OBJECTIVE);
    }

    let without = request(
        &directory,
        "without.json",
        draw_design(None),
        json!({"candidates": {"groups": groups()}}),
    );
    refused_on_bank(
        "full-model",
        draw_bank(),
        &without,
        &[],
        "`mantra postre full-model` needs the request's `full_model` section",
    );
    // A fit that does not reach a stationary point is no estimate, on either bank: the narrow
    // bank's surfaces do not hold the full model's optimum, and one iteration is not a fit.
    let narrow = request(
        &directory,
        "narrow.json",
        surface_design(false),
        json!({"candidates": {"groups": [group("CL_i", "WT", 70.0)]}, "full_model": {}}),
    );
    refused_on_bank(
        "full-model",
        narrow_bank(),
        &narrow,
        &[],
        "the full model has no fit on the bank: not stationary",
    );
    let one_iteration = request(
        &directory,
        "one-iteration.json",
        draw_design(None),
        json!({"candidates": {"groups": groups()}, "full_model": {"max_iterations": 1}}),
    );
    refused_on_bank(
        "full-model",
        draw_bank(),
        &one_iteration,
        &[],
        "the full model has no fit on the bank: not stationary",
    );
}

/// The simple model with a slot `EFF_i` multiplying clearance, its fit on the base events and a
/// draw bank of that fit.
fn slotted(directory: &Path) -> (String, String, String) {
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root().join(MODEL)).unwrap()).unwrap();
    let individuals = document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    for individual in individuals.iter_mut() {
        if individual["id"] == "CL_i" {
            individual["expression"]["args"]
                .as_array_mut()
                .unwrap()
                .insert(1, json!({"op": "individual", "id": "EFF_i"}));
        }
    }
    individuals.push(json!({"id": "EFF_i", "unit": {"symbol": "1"},
                            "expression": {"op": "constant", "value": 1.0}}));
    let model = write(directory, "slotted.model.json", &document);
    let events = &base().events;
    let fit = run(&["fit", &model, events]);
    assert!(fit.status.success(), "{}", stderr(&fit));
    let fit_path = directory.join("slotted.fit.json");
    std::fs::write(&fit_path, &fit.stdout).unwrap();
    let fit_path = fit_path.to_str().unwrap().to_owned();
    let design = json!({"axes": ["CL", "V", "Ka"], "seed": 377,
                        "design": {"kind": "importance_draws", "draws": 300}});
    let bank_request = request(directory, "bank.request.json", design, json!({}));
    let bank = directory.join("slotted.bank.json");
    let bank = bank.to_str().unwrap().to_owned();
    let built = run(&[
        "postre",
        "bank",
        &model,
        events,
        "--fit-result",
        &fit_path,
        "--request",
        &bank_request,
        "--output",
        &bank,
    ]);
    assert!(built.status.success(), "{}", stderr(&built));
    (model, fit_path, bank)
}

fn library_section() -> Value {
    let input = |id: &str, unit: &str| {
        json!({"id": id, "unit": unit, "domain": {"kind": "numeric", "lower": 0.0},
               "provenance": {"kind": "baseline_covariate", "covariate": id}})
    };
    json!({
        "target": {"individual_parameter": "EFF_i", "scope": "continuous",
                   "chart": {"kind": "log"}, "unit": "1", "constant": "absorbed"},
        "axis": "CL",
        "inputs": [input("WT", "kg"), input("AGE", "a")],
        "library": {
            "inputs": [
                {"input": "WT", "reference": 70.0,
                 "terms": [{"kind": "log"}, {"kind": "saturating", "kappa": 1.0}]},
                {"input": "AGE", "reference": 40.0, "terms": [{"kind": "log"}]}
            ],
            "interactions": [],
            "collinearity": 0.9
        },
        "column_scale": "per_column_sd",
        "lambdas": 3,
        "min_ratio": 0.05,
        "max_iterations": 200,
        "complexity": {"kind": "bic"},
        "resampling": {"resamples": 2, "seed": 11, "retain_min_frequency": 0.2,
                       "max_proposals": 3, "scope": "chosen_penalty"},
        "coefficient_prefix": "XI"
    })
}

#[test]
fn library_searches_a_draw_bank_and_propose_effect_lowers_its_report() {
    let directory = directory("library");
    let (model, fit, bank) = slotted(&directory);
    let design = json!({"axes": ["CL", "V", "Ka"], "seed": 377,
                        "design": {"kind": "importance_draws", "draws": 300}});
    let with_library = request(
        &directory,
        "library.request.json",
        design.clone(),
        json!({"library": library_section()}),
    );
    let events = &base().events;
    let on = |bank: &str, request: &str, extra: &[&str]| {
        let mut args = vec![
            "postre",
            "library",
            model.as_str(),
            events.as_str(),
            "--fit-result",
            fit.as_str(),
            "--bank",
            bank,
            "--request",
            request,
        ];
        args.extend_from_slice(extra);
        run(&args)
    };
    let output = directory.join("search.json");
    let output = output.to_str().unwrap();
    let searched = on(&bank, &with_library, &["--output", output]);
    assert!(searched.status.success(), "{}", stderr(&searched));
    let report = read(output);
    assert_eq!(
        report["schema_version"],
        "mantra.postre-library-search/v1alpha1"
    );
    assert_eq!(report["objective"], DRAW_OBJECTIVE);
    // The digest is the bank's searched: the one given, or the last redraw round's.
    let searched_bank = match report["redraws"].as_array().and_then(|r| r.last()) {
        Some(round) => round["bank_digest"].clone(),
        None => read(&bank)["digest"].clone(),
    };
    assert_eq!(report["bank_digest"], searched_bank);
    // Three terms declared, each with its class; the constant-only support is on the path.
    assert_eq!(report["library"].as_array().unwrap().len(), 3);
    let path = report["path"].as_array().unwrap();
    assert!(path.iter().any(|entry| entry["terms"] == json!([])));
    let proposals = report["proposals"].as_array().unwrap();
    assert!(!proposals.is_empty());

    // `propose-effect lower` reads the report as it reads an effect proposal.
    let lowered = directory.join("lowered.model.json");
    let lowered = lowered.to_str().unwrap();
    let lower = run(&[
        "propose-effect",
        "lower",
        &model,
        output,
        "--proposal",
        "0",
        "--shape",
        "held",
        "--output",
        lowered,
    ]);
    assert!(lower.status.success(), "{}", stderr(&lower));
    let inspected = run(&["inspect-model", lowered]);
    assert!(inspected.status.success(), "{}", stderr(&inspected));

    // What the arm itself refuses.
    let bare = request(&directory, "bare.request.json", design, json!({}));
    let no_section = on(&bank, &bare, &[]);
    assert!(!no_section.status.success());
    assert!(stderr(&no_section).contains("needs the request's `library` section"));
    let marginal = on(surface_bank(), &with_library, &[]);
    assert!(!marginal.status.success());
    assert!(stderr(&marginal).contains("reads a draw bank"));
}
