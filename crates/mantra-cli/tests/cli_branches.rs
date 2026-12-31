//! Branches of the `mantra` binary no other test reaches: the refusals of `explore`,
//! `explore-sensitivity`, `identifiability`, `laplace-adequacy` and `diagnostics` that stop before
//! any work, `compose-rebind-events` on a package that is not a `generic_ode`, a `model patch`
//! given as a list, `mantra ui` whose executable cannot be run, and the `project` commands'
//! less-travelled arms (views from a dataset, bootstrap over a filtered view, a view that corrects
//! another, an import with a certificate, a relative step path, a step whose command writes no
//! bundle, a malformed `--map`).

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const EXPLORE_MODEL: &str = "validation/explore/fixtures/simple.model.json";
const EXPLORE_EVENTS: &str = "validation/explore/fixtures/simple.events.json";
const IOV_MODEL: &str = "fixtures/one_compartment_oral_iov_formulation.model.json";
const IOV_EVENTS: &str = "fixtures/one_compartment_oral_iov.events.json";
const GROUP_OCCASION_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_iov.model.json";
const GROUP_OCCASION_EVENTS: &str = "fixtures/one_compartment_iv_bolus_group_iov.events.json";
const GROUP_ONLY_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_only.model.json";
const STORE_FIXTURE: &str = "validation/project/fixtures/store";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-cli-branches-{label}-{}",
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

fn json(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}\n{}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "mantra {} printed no JSON: {e}\n{}",
            args.join(" "),
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn refusal_of(output: Output, args: &[&str]) -> String {
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn refusal(args: &[&str]) -> String {
    refusal_of(mantra(args), args)
}

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).unwrap();
        }
    }
}

/// A request document from `fixture` with its `anchor.kind` replaced.
fn anchored(dir: &Path, fixture: &str, anchor: &str) -> PathBuf {
    let mut request: Value =
        serde_json::from_slice(&fs::read(root().join(fixture)).unwrap()).unwrap();
    request["anchor"] = serde_json::json!({ "kind": anchor });
    let path = dir.join(format!(
        "{}-{anchor}.json",
        Path::new(fixture).file_stem().unwrap().to_string_lossy()
    ));
    fs::write(&path, serde_json::to_vec_pretty(&request).unwrap()).unwrap();
    path
}

#[test]
fn an_exploration_anchored_at_a_fit_report_refuses_to_run_without_one() {
    let dir = scratch("explore-anchor");
    let request = anchored(
        &dir,
        "validation/explore/fixtures/cl_profile.request.json",
        "fit_report",
    );
    let message = refusal(&["explore", EXPLORE_MODEL, EXPLORE_EVENTS, &s(&request)]);
    assert!(
        message.contains("request anchor.kind = fit_report requires --fit-report"),
        "{message}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_sensitivity_request_refuses_a_fit_report_its_anchor_does_not_name_and_runs_at_the_model() {
    let dir = scratch("sensitivity-anchor");
    let fixture = "validation/explore/fixtures/sensitivity_metrics.request.json";
    let at_fit = anchored(&dir, fixture, "fit_report");
    let message = refusal(&[
        "explore-sensitivity",
        EXPLORE_MODEL,
        EXPLORE_EVENTS,
        &s(&at_fit),
    ]);
    assert!(
        message.contains("request anchor.kind = fit_report requires --fit-report"),
        "{message}"
    );
    let at_model = anchored(&dir, fixture, "model");
    // The report is never read: the anchor already says it is not wanted.
    let message = refusal(&[
        "explore-sensitivity",
        EXPLORE_MODEL,
        EXPLORE_EVENTS,
        &s(&at_model),
        "--fit-report",
        "/nonexistent/fit.json",
    ]);
    assert!(
        message
            .contains("--fit-report was given but the request anchors at the model's own values"),
        "{message}"
    );
    let report = json(&[
        "explore-sensitivity",
        EXPLORE_MODEL,
        EXPLORE_EVENTS,
        &s(&at_model),
    ]);
    assert_eq!(report["anchor_kind"], "model", "{report}");
    assert_eq!(report["denominators"]["failed"], 0, "{report}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_post_fit_identifiability_request_refuses_to_run_without_a_fit_report() {
    let message = refusal(&[
        "identifiability",
        "validation/identifiability_design/fixtures/oral_proportional.model.json",
        "validation/identifiability_design/fixtures/oral_rich.events.json",
        "--request",
        "validation/identifiability_design/fixtures/parent_metabolite.post_fit.request.json",
    ]);
    assert!(
        message.contains("request mode = post_fit requires --fit-report"),
        "{message}"
    );
}

#[test]
fn laplace_adequacy_refuses_a_grid_factor_with_no_grid_to_orient() {
    // One node is the Laplace objective: the factor, converted, has nothing to scale.
    let message = refusal(&[
        "laplace-adequacy",
        MODEL,
        EVENTS,
        "--agq-nodes",
        "1",
        "--agq-grid-factor",
        "lower-cholesky-of-inverse",
    ]);
    assert!(
        message.contains("--agq-grid-factor needs --agq-nodes of at least 2: the one-node grid"),
        "{message}"
    );
    // No nodes at all is its own refusal.
    let message = refusal(&[
        "laplace-adequacy",
        MODEL,
        EVENTS,
        "--agq-grid-factor",
        "inverse-transpose-cholesky",
    ]);
    assert!(
        message.contains("--agq-grid-factor needs --agq-nodes of at least 2"),
        "{message}"
    );
}

#[test]
fn single_level_diagnostics_take_the_shash_flags_as_the_toggle_they_name() {
    for flag in ["--enable-shash", "--disable-shash"] {
        let report = json(&["diagnostics", MODEL, EVENTS, flag]);
        let shash = report.to_string().contains("shash");
        // An enabled diagnostic reports its SHASH fit; a disabled one does not.
        assert_eq!(shash, flag == "--enable-shash", "{flag}: {report}");
    }
}

#[test]
fn capturing_failures_on_occasion_and_group_models_changes_no_healthy_report() {
    for (model, events) in [
        (IOV_MODEL, IOV_EVENTS),
        (GROUP_ONLY_MODEL, GROUP_OCCASION_EVENTS),
        (GROUP_OCCASION_MODEL, GROUP_OCCASION_EVENTS),
    ] {
        let plain = json(&["diagnostics", model, events]);
        let captured = json(&["diagnostics", model, events, "--capture-failures"]);
        assert!(
            !captured["residuals"].as_array().unwrap().is_empty(),
            "{model}"
        );
        for section in [
            "residuals",
            "subjects",
            "eta_shrinkage",
            "epsilon_shrinkage",
        ] {
            assert_eq!(captured[section], plain[section], "{model}: {section}");
        }
    }
}

#[test]
fn rebinding_events_to_a_package_that_is_not_a_generic_ode_knows_no_compartment() {
    let dir = scratch("rebind");
    // Observations without an endpoint pass through a one-endpoint package unchanged.
    let original: Value = serde_json::from_slice(&fs::read(root().join(EVENTS)).unwrap()).unwrap();
    let rebound = json(&["compose-rebind-events", EVENTS, "--model", MODEL]);
    assert_eq!(rebound["records"], original["records"]);
    // A reset naming a compartment finds none in an analytical component.
    let mut document = original.clone();
    document["records"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "subject": "simple-01", "time": 30.0, "order": null, "source_row": 99,
            "kind": "reset", "compartments": ["central"]
        }));
    let events = dir.join("reset.events.json");
    fs::write(&events, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
    let message = refusal(&["compose-rebind-events", &s(&events), "--model", MODEL]);
    assert!(
        message.contains("compartment central is declared by no child of the composition"),
        "{message}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_model_patch_given_as_a_list_applies_every_operation() {
    let report = json(&[
        "model",
        "patch",
        MODEL,
        "--dry-run",
        "--patch",
        r#"[{"op": "replace", "path": "/scientific_model/parameters/0/value", "value": 7.0},
            {"op": "replace", "path": "/scientific_model/parameters/1/value", "value": 30.0}]"#,
    ]);
    let paths: Vec<&str> = report["diff"]["changes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["path"].as_str().unwrap())
        .collect();
    assert_eq!(
        paths,
        [
            "scientific_model.parameters[id=CL].value",
            "scientific_model.parameters[id=V].value"
        ],
        "{report}"
    );
}

#[test]
fn mantra_ui_names_the_executable_it_could_not_run() {
    let dir = scratch("ui");
    // A file that is there but cannot be executed: located, then refused by exec.
    let fake = dir.join("mantra-ui");
    fs::write(&fake, "not a program\n").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .env("MANTRA_UI", &fake)
        .args(["ui"])
        .output()
        .unwrap();
    let message = refusal_of(output, &["ui"]);
    // Unix replaces this process; Windows runs a child (issue #294).
    let verb = if cfg!(windows) { "run" } else { "exec" };
    assert!(
        message.contains(&format!("{verb} {}", fake.display())),
        "{message}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn views_are_made_from_a_dataset_a_filtered_view_and_as_a_correction_of_another() {
    let dir = scratch("views");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "branches"]);
    // Unnamed: no reference is written.
    let revision = json(&["project", "add-model", "--project", &p, MODEL]);
    assert!(revision["revision_id"]
        .as_str()
        .unwrap()
        .starts_with("rev:"));
    let added = json(&["project", "add-data", "--project", &p, EVENTS]);
    let data_id = added["data"]["data_id"].as_str().unwrap().to_string();
    let whole = added["view"]["view_id"].as_str().unwrap().to_string();
    let refs: Value =
        serde_json::from_slice(&fs::read(project.join("refs.json")).unwrap()).unwrap();
    assert_eq!(refs["refs"].as_object().unwrap().len(), 0, "{refs}");

    // A bootstrap straight from the dataset, nothing filtered first.
    let boot = json(&[
        "project",
        "add-view",
        "--project",
        &p,
        "--from",
        &data_id,
        "--bootstrap-seed",
        "3",
        "--bootstrap-draws",
        "2",
    ]);
    let operations = boot["view"]["selection"]["operations"].as_array().unwrap();
    assert_eq!(operations.len(), 1, "{boot}");
    assert_eq!(operations[0]["op"], "resample");
    assert_eq!(operations[0]["draws"].as_array().unwrap().len(), 2);

    // A filtered view with no bootstrap, then a bootstrap over it.
    let selection = dir.join("drop.json");
    fs::write(
        &selection,
        r#"[{"op": "drop_subjects", "subjects": ["simple-01"], "reason": "protocol deviation"}]"#,
    )
    .unwrap();
    let dropped = json(&[
        "project",
        "add-view",
        "--project",
        &p,
        "--from",
        &data_id,
        "--selection",
        &s(&selection),
        "--name",
        "dropped",
    ]);
    assert_eq!(dropped["correction"], Value::Null);
    let over = json(&[
        "project",
        "add-view",
        "--project",
        &p,
        "--from",
        "dropped",
        "--bootstrap-seed",
        "5",
    ]);
    let operations = over["view"]["selection"]["operations"].as_array().unwrap();
    // A view of a view is flat over the dataset: the drop, then the resample of what it left.
    assert_eq!(operations.len(), 2, "{over}");
    assert_eq!(operations[0]["op"], "drop_subjects");
    assert_eq!(operations[1]["op"], "resample");
    let draws = operations[1]["draws"].as_array().unwrap();
    assert_eq!(
        draws.len() as u64,
        dropped["view"]["effective"]["subject_count"]
            .as_u64()
            .unwrap()
    );
    assert!(
        draws.iter().all(|d| d["source_subject"] != "simple-01"),
        "{over}"
    );

    // A selection file that is not a list of operations is refused by name.
    let bad = dir.join("bad.json");
    fs::write(&bad, r#"{"op": "drop_subjects"}"#).unwrap();
    let message = refusal(&[
        "project",
        "add-view",
        "--project",
        &p,
        "--from",
        &data_id,
        "--selection",
        &s(&bad),
    ]);
    assert!(
        message.contains("is not a list of selection operations"),
        "{message}"
    );

    // A view recorded as the correction of the whole one.
    let late = dir.join("drop-late.json");
    fs::write(
        &late,
        r#"[{"op": "drop_subjects", "subjects": ["simple-02"], "reason": "found late"}]"#,
    )
    .unwrap();
    let corrected = json(&[
        "project",
        "add-view",
        "--project",
        &p,
        "--from",
        &data_id,
        "--selection",
        &s(&late),
        "--corrects",
        &whole,
        "--reason",
        "the deviation was found late",
    ]);
    assert_eq!(corrected["correction"]["supersedes"], whole.as_str());
    assert_eq!(
        corrected["correction"]["reason"],
        "the deviation was found late"
    );

    // An import that keeps its certificate.
    let ctl = dir.join("run5.ctl");
    fs::write(&ctl, "$PROBLEM run5\n").unwrap();
    let certificate = dir.join("certificate.json");
    fs::write(&certificate, r#"{"translated": true}"#).unwrap();
    let imported = json(&[
        "project",
        "add-model",
        "--project",
        &p,
        MODEL,
        "--imported-from",
        &s(&ctl),
        "--certificate",
        &s(&certificate),
    ]);
    let derivation = &imported["derivation"];
    assert_eq!(derivation["kind"], "imported_from");
    assert_eq!(derivation["adapter"], "unrecorded");
    let retained = derivation["retained"].as_array().unwrap();
    assert_eq!(retained.len(), 2, "{imported}");
    assert_eq!(derivation["certificate_digest"], retained[1]["hex"]);
    let message = refusal(&[
        "project",
        "add-model",
        "--project",
        &p,
        MODEL,
        "--imported-from",
        &s(&ctl),
        "--certificate",
        "/nonexistent/certificate.json",
    ]);
    assert!(
        message.contains("read /nonexistent/certificate.json"),
        "{message}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_step_named_by_a_relative_path_is_resolved_against_the_working_directory() {
    let dir = scratch("relative-step");
    // The working directory as the process reports it: macOS resolves its temp symlink, while
    // Windows would gain a verbatim prefix from `canonicalize` that `current_dir` never has.
    let canonical = if cfg!(windows) {
        dir.clone()
    } else {
        dir.canonicalize().unwrap()
    };
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(&dir)
        .args(["project", "submit", "--step", "no-such-step"])
        .output()
        .unwrap();
    let message = refusal_of(output, &["project", "submit"]);
    assert!(
        message.contains(&s(&canonical.join("no-such-step"))),
        "{message}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_step_whose_analysis_names_a_command_without_a_bundle_is_not_submitted() {
    let dir = scratch("no-bundle-step");
    let project = dir.join("project");
    let p = s(&project);
    json(&["project", "init", &p, "--name", "steps"]);
    json(&[
        "project",
        "add-model",
        "--project",
        &p,
        MODEL,
        "--name",
        "base",
    ]);
    json(&[
        "project",
        "add-data",
        "--project",
        &p,
        EVENTS,
        "--name",
        "trial",
    ]);
    let step = json(&[
        "project",
        "new-step",
        "--project",
        &p,
        "s1",
        "--revision",
        "base",
        "--view",
        "trial",
        "--command",
        "fit",
    ]);
    let step_dir = PathBuf::from(step["step"].as_str().unwrap());
    let analysis_file = step_dir
        .join("source")
        .join(step["descriptor"]["inputs"]["analysis"].as_str().unwrap());
    let mut analysis: Value = serde_json::from_slice(&fs::read(&analysis_file).unwrap()).unwrap();
    analysis["command"] = serde_json::json!("inspect-model");
    fs::write(
        &analysis_file,
        serde_json::to_vec_pretty(&analysis).unwrap(),
    )
    .unwrap();
    let message = refusal(&["project", "submit", "--step", &s(&step_dir), "--wait"]);
    assert!(
        message.contains("`inspect-model` writes no run bundle; a step runs one of")
            && message.contains("fit"),
        "{message}"
    );
    assert!(!project.join("jobs").join("s1").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_transfer_refuses_a_mapping_that_is_not_source_equals_target() {
    let dir = scratch("transfer-map");
    let project = dir.join("store");
    copy_dir(&root().join(STORE_FIXTURE), &project);
    let message = refusal(&[
        "project",
        "transfer",
        "--project",
        &s(&project),
        "--from-attempt",
        "golden",
        "--to",
        "two-compartment",
        "--map",
        "CL=CL",
        "--map",
        "V",
    ]);
    assert!(
        message.contains("--map takes SOURCE=TARGET, got `V`"),
        "{message}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// A diagnostics request of one structure is refused for a model of another, naming both
/// (issue #512): the flag was once ignored, and the report looked as if it had been read.
#[test]
fn a_diagnostics_request_of_another_structure_names_both_structures() {
    let dir = scratch("structure-requests");
    let write = |name: &str, text: &str| {
        let path = dir.join(name);
        fs::write(&path, text).unwrap();
        path.display().to_string()
    };
    let occasion = write(
        "occasion.json",
        r#"{"schema_version": "mantra.occasion-diagnostics-request/v1alpha1", "candidates": ["pooled"]}"#,
    );
    let group = write(
        "group.json",
        r#"{"schema_version": "mantra.group-diagnostics-request/v1alpha1", "candidates": ["pooled"]}"#,
    );
    let both = write(
        "both.json",
        r#"{"schema_version": "mantra.group-occasion-diagnostics-request/v1alpha1", "occasion_candidates": ["pooled"], "group_candidates": ["pooled"]}"#,
    );
    for (model, events, flag, request, reads, has) in [
        (
            MODEL,
            EVENTS,
            "--group-diagnostics-request",
            &group,
            "group effects and no occasion effect",
            "neither occasion nor group effects",
        ),
        (
            IOV_MODEL,
            IOV_EVENTS,
            "--group-occasion-diagnostics-request",
            &both,
            "occasion and group effects",
            "occasion effects and no group effect",
        ),
        (
            GROUP_OCCASION_MODEL,
            GROUP_OCCASION_EVENTS,
            "--occasion-diagnostics-request",
            &occasion,
            "occasion effects and no group effect",
            "occasion and group effects",
        ),
    ] {
        let args = ["diagnostics", model, events, flag, request];
        let said = refusal_of(mantra(&args), &args);
        assert!(
            said.contains(&format!(
                "{flag} is read for a model with {reads}, and this one has {has}"
            )),
            "{said}"
        );
    }
    fs::remove_dir_all(&dir).unwrap();
}

/// `inspect-model` lists a spatial field's mesh and what each sensor reads: weights that sum to one
/// over the cells of its own part of the domain, and the end whose value the parameters imply.
#[test]
fn a_spatial_field_is_listed_with_its_mesh_and_sensors() {
    let report = json(&[
        "inspect-model",
        "validation/differential_classes/slices/pde/tissue.model.json",
    ]);
    let field = &report["spatial_fields"][0];
    assert_eq!(field["id"], "TISSUE");
    assert_eq!(field["cells"], 32);
    assert_eq!(field["cell_width"], 1.0 / 32.0);
    assert_eq!(field["endpoints"], serde_json::json!(["C"]));
    let sensors = field["sensors"].as_array().unwrap();
    let codes: Vec<_> = sensors.iter().map(|s| (&s["id"], &s["code"])).collect();
    assert_eq!(
        serde_json::json!(codes),
        serde_json::json!([["SURFACE", 1], ["MIDDLE", 2], ["CORE", 3]])
    );
    assert_eq!(sensors[0]["reads_robin_boundary"], true);
    assert_eq!(sensors[0]["cell_weights"], serde_json::json!([]));
    for (sensor, from, to) in [(&sensors[1], 12, 13), (&sensors[2], 16, 31)] {
        assert_eq!(sensor["reads_robin_boundary"], false);
        let weights = sensor["cell_weights"].as_array().unwrap();
        assert_eq!(weights.first().unwrap()[0], from);
        assert_eq!(weights.last().unwrap()[0], to);
        let sum: f64 = weights.iter().map(|w| w[1].as_f64().unwrap()).sum();
        assert!((sum - 1.0).abs() < 1e-12, "{sum}");
    }
}

/// An information over a model with event rules says at which random effects its events were found.
#[test]
fn an_information_counts_the_events_at_the_effects_it_is_taken_at() {
    let events_at = |kind: &str| {
        let report = json(&[
            "information",
            "validation/model_events/fixtures/rescue.model.json",
            "validation/model_events/fixtures/rescue.events.json",
            "--kind",
            kind,
        ]);
        let events = &report["model_events"];
        assert_eq!(events["counts"]["applied"], 1, "{events}");
        events["random_effects"].as_str().unwrap().to_owned()
    };
    assert!(events_at("population_observed_hessian").contains("conditional mode"));
    assert!(events_at("individual_expected_fim_at_eta_zero").starts_with("zero"));
}

#[test]
fn a_matrix_free_check_of_a_kind_without_that_form_names_those_that_have_one() {
    let args = [
        "information",
        MODEL,
        EVENTS,
        "--matrix-free-check",
        "--kind",
        "subject_score_outer_product",
    ];
    let said = refusal_of(mantra(&args), &args);
    assert!(said.contains("has no matrix-free form"), "{said}");
    assert!(said.contains("population_observed_hessian"), "{said}");
}

/// `model coordinates` shows the limits a search request resolves to, and no limit without one.
#[test]
fn the_coordinates_listing_reads_a_search_requests_limits() {
    let dir = scratch("coordinates");
    let request = dir.join("search.json");
    let mut document: Value = serde_json::from_slice(
        &fs::read(
            root().join("validation/execution/fixtures/multistart.global-search-request.json"),
        )
        .unwrap(),
    )
    .unwrap();
    document["coordinates"] = serde_json::json!([
        {"target": {"kind": "parameter", "id": "CL"}, "range": {"natural": [2.1, 8.4]}}]);
    fs::write(&request, document.to_string()).unwrap();
    let listed = json(&[
        "model",
        "coordinates",
        MODEL,
        "--search-request",
        request.to_str().unwrap(),
    ]);
    assert_eq!(listed["limits_of"], "global_search");
    let first = &listed["coordinates"][0];
    assert_eq!(
        first["target"],
        serde_json::json!({"kind": "parameter", "id": "CL"})
    );
    assert_eq!(first["limits"]["natural"], serde_json::json!([2.1, 8.4]));
    assert_eq!(first["limits"]["start_inside"], true);
    assert!(listed["coordinates"][1].get("limits").is_none());

    let text = mantra(&["model", "coordinates", MODEL, "--format", "text"]);
    assert!(text.status.success());
    let text = String::from_utf8(text.stdout).unwrap();
    assert!(text.contains("  CL: log scale, starts at 4.2 "), "{text}");
    assert!(text.contains("the variance of ETA_CL"), "{text}");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_state_assignment_is_added_as_text_and_a_broken_one_writes_nothing() {
    let dir = scratch("assignment");
    let model = dir.join("model.json");
    fs::copy(root().join("fixtures/reactions/binding.model.json"), &model).unwrap();
    let before = fs::read(&model).unwrap();
    let path = model.to_str().unwrap();
    let args = [
        "model",
        "add-assignment",
        path,
        "--assignment",
        "{id = wash, values = ",
    ];
    let said = refusal_of(mantra(&args), &args);
    assert!(said.contains("--assignment: column 1"), "{said}");
    assert_eq!(fs::read(&model).unwrap(), before);
    json(&[
        "model",
        "add-assignment",
        path,
        "--assignment",
        "{id = wash, values = {L = literal(value = 0)}}",
    ]);
    let edited: Value = serde_json::from_slice(&fs::read(&model).unwrap()).unwrap();
    assert_eq!(
        edited["scientific_model"]["components"][0]["assignments"],
        serde_json::json!([{"id": "wash",
            "values": {"L": {"source": "literal", "value": 0.0}}}])
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_block_schedule_and_a_hyperparameter_that_name_nothing_are_refused() {
    let args = [
        "fit",
        MODEL,
        EVENTS,
        "--optimizer",
        "lbfgs",
        "--block-schedule",
        "5",
    ];
    let said = refusal_of(mantra(&args), &args);
    assert!(said.contains("takes two step counts"), "{said}");
    let args = [
        "plot",
        "posterior-trace",
        "validation/plotting/fixtures/posterior_nuts.json",
        "--hyperparameter",
        "tau",
    ];
    let said = refusal_of(mantra(&args), &args);
    assert!(said.contains("no hyperparameter `tau`"), "{said}");
}
