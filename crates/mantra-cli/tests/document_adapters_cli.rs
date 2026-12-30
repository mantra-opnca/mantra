//! `mantra document check` through each contract's owner adapter (issue #384, coverage under
//! #376): the VPC families' design checks, a figure's and a plotset's own problems, an events
//! document its compiler refuses, a data binding read with its unit definitions and its data, a
//! MIE-BE request and a population prior against a model. Each case names the layer that ran and
//! the owner's code, and a context the owner cannot read is named as such.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const DEFINITIONS: &str = "fixtures/opioids.unit-definitions.json";
const MOLAR: &str = "validation/units/fixtures/definitions/mass_molar";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-document-adapters-{label}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The check report of `--file FILE` with each `role=PATH` as a context, and whether it passed.
fn check(file: &str, context: &[(&str, &str)]) -> (bool, Value) {
    let mut args = vec![
        "document".to_string(),
        "check".into(),
        "--file".into(),
        file.into(),
    ];
    for (role, path) in context {
        args.push("--context".into());
        args.push(format!("{role}={path}"));
    }
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(&args)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let report = serde_json::from_slice(&output.stdout).unwrap_or_else(|_| {
        panic!(
            "mantra {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        )
    });
    (output.status.success(), report)
}

fn state(report: &Value, layer: &str) -> String {
    report["layers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["layer"] == layer)
        .map(|l| l["state"].as_str().unwrap().to_string())
        .unwrap()
}

/// Every diagnostic of the report as `(code, instance pointer, message)`.
fn diagnostics(report: &Value) -> Vec<(String, String, String)> {
    report["layers"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|l| l["diagnostics"].as_array().cloned().unwrap_or_default())
        .map(|d| {
            (
                d["code"].as_str().unwrap().to_string(),
                d["instance_pointer"].as_str().unwrap_or("").to_string(),
                d["message"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

fn has(report: &Value, code: &str) -> bool {
    diagnostics(report).iter().any(|(c, _, _)| c == code)
}

fn write(path: &Path, value: &Value) -> String {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
    path.to_str().unwrap().to_string()
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&fs::read(root().join(path)).unwrap()).unwrap()
}

#[test]
fn each_vpc_family_is_checked_against_its_model_and_events() {
    for (request, model, events) in [
        (
            "validation/vpc/fixtures/requests/categorical_zero_inflated.json",
            "validation/mixed_likelihoods/fixtures/zero_inflated_poisson.model.json",
            "validation/mixed_likelihoods/fixtures/zero_inflated_poisson.events.json",
        ),
        (
            "validation/vpc/fixtures/requests/survival.json",
            "validation/tte/fixtures/weibull_ph_right_censored.model.json",
            "validation/tte/fixtures/right_censored.events.json",
        ),
        (
            "validation/tte_processes/fixtures/recurrent_gap.vpc-request.json",
            "validation/tte_processes/fixtures/recurrent_gap.model.json",
            "validation/tte_processes/fixtures/recurrent_gap.events.json",
        ),
        (
            "validation/vpc/fixtures/requests/derived_control.json",
            "validation/vpc/fixtures/derived_endpoints.model.json",
            "validation/vpc/fixtures/derived_endpoints.events.json",
        ),
    ] {
        let (passed, report) = check(request, &[("model", model), ("events", events)]);
        assert!(passed, "{request}: {:?}", diagnostics(&report));
        assert_eq!(state(&report, "standalone"), "passed", "{request}");
        assert_eq!(state(&report, "context"), "passed", "{request}");
        assert_eq!(state(&report, "execution"), "not_run", "{request}");
    }

    // A family checked against half its context, or a model that is not one, is named.
    let survival = "validation/vpc/fixtures/requests/survival.json";
    let model = "validation/tte/fixtures/weibull_ph_right_censored.model.json";
    let (passed, report) = check(survival, &[("model", model)]);
    assert!(!passed);
    assert!(
        has(&report, "context_incomplete"),
        "{:?}",
        diagnostics(&report)
    );
    let (passed, report) = check(
        survival,
        &[
            ("model", "validation/plotsets/fixtures/plotset.json"),
            (
                "events",
                "validation/tte/fixtures/right_censored.events.json",
            ),
        ],
    );
    assert!(!passed);
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, _, m)| c == "context_unreadable" && m.starts_with("--context model:")),
        "{found:?}"
    );
}

#[test]
fn a_figure_and_a_plotset_report_their_owners_problems_at_the_field() {
    let dir = scratch("figure");
    // A layer reading a table the figure does not hold: placed at the layer, `layers[0]`.
    let mut figure = read("validation/observation_profiles/figures/failure.figure.json");
    figure["layers"][0]["table"] = "t_missing".into();
    let (passed, report) = check(&write(&dir.join("figure.json"), &figure), &[]);
    assert!(!passed);
    assert_eq!(state(&report, "standalone"), "failed");
    assert_eq!(
        diagnostics(&report),
        [(
            "figure_invalid".to_string(),
            "/layers/0".to_string(),
            "no table `t_missing`".to_string()
        )]
    );

    // A plot argument naming no declared source, placed at the argument.
    let plotset_path = "validation/plotsets/fixtures/plotset.json";
    let mut plotset = read(plotset_path);
    plotset["plots"][0]["arguments"][0] = serde_json::json!({"source": "nowhere"});
    let (passed, report) = check(&write(&dir.join("plotset.json"), &plotset), &[]);
    assert!(!passed);
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, p, _)| c == "plotset_invalid" && p == "/plots/0/arguments/0"),
        "{found:?}"
    );

    // The committed plotset resolves its theme in a project: the committed store has no `house`
    // theme record, and a directory that is no project is named.
    let (passed, report) = check(plotset_path, &[]);
    assert!(passed, "{:?}", diagnostics(&report));
    assert_eq!(state(&report, "context"), "not_run");
    let (passed, report) = check(
        plotset_path,
        &[("project", "validation/project/fixtures/store")],
    );
    assert!(!passed);
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, _, m)| c == "plotset_unresolved" && m.contains("house")),
        "{found:?}"
    );
    let (passed, report) = check(plotset_path, &[("project", dir.to_str().unwrap())]);
    assert!(!passed);
    assert!(
        has(&report, "context_unreadable"),
        "{:?}",
        diagnostics(&report)
    );
}

#[test]
fn events_a_mie_request_and_a_prior_are_judged_by_their_owners() {
    let dir = scratch("owners");
    // A record repeated with its explicit order: the compiler refuses the document.
    let mut events = read("fixtures/one_compartment_oral.events.json");
    let first = events["records"][0].clone();
    events["records"].as_array_mut().unwrap().push(first);
    let (passed, report) = check(&write(&dir.join("events.json"), &events), &[]);
    assert!(!passed);
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, _, m)| c == "events_invalid" && m.contains("duplicate explicit event order")),
        "{found:?}"
    );

    // Equal formulation levels.
    let mut request = read("validation/mie_bioequivalence/fixtures/design_smoke.request.json")
        ["analysis"]["mie"]
        .clone();
    request["design"]["formulation"]["test"] = 0.0.into();
    let (passed, report) = check(&write(&dir.join("mie.json"), &request), &[]);
    assert!(!passed);
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, _, m)| c == "request_invalid" && m.contains("formulation levels are equal")),
        "{found:?}"
    );

    // A prior is checked against the model it is supplied with: the one it was written for, one
    // without its parameters, and a file that is no model.
    let prior = "validation/posterior_predictive/fixtures/prior_conflict.json";
    let (passed, report) = check(
        prior,
        &[(
            "model",
            "validation/basic/fixtures/simple_initial.model.json",
        )],
    );
    assert!(passed, "{:?}", diagnostics(&report));
    assert_eq!(state(&report, "context"), "passed");
    let (passed, report) = check(
        prior,
        &[(
            "model",
            "validation/tte/fixtures/weibull_ph_right_censored.model.json",
        )],
    );
    assert!(!passed);
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, _, m)| c == "prior_incompatible" && m.contains("`Ka`")),
        "{found:?}"
    );
    let (passed, report) = check(
        prior,
        &[("model", "validation/plotsets/fixtures/plotset.json")],
    );
    assert!(!passed);
    assert!(
        has(&report, "context_unreadable"),
        "{:?}",
        diagnostics(&report)
    );
}

#[test]
fn a_binding_is_checked_with_the_definitions_it_names_and_its_data() {
    let dir = scratch("binding");
    let binding = format!("{MOLAR}/molar.binding.json");
    let data = format!("{MOLAR}/population.csv");

    // Alone, it says its rules need the definitions it names.
    let (passed, report) = check(&binding, &[]);
    assert!(passed, "{:?}", diagnostics(&report));
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, p, _)| c == "needs_context" && p == "/unit_definitions"),
        "{found:?}"
    );

    // With them and its data, it binds.
    let (passed, report) = check(
        &binding,
        &[("unit_definitions", DEFINITIONS), ("data", &data)],
    );
    assert!(passed, "{:?}", diagnostics(&report));
    assert_eq!(state(&report, "context"), "passed");

    // Another definitions document: the digest it names is not the one supplied.
    let other = "validation/units/fixtures/definitions/cases/morphine_moved.unit-definitions.json";
    let (passed, report) = check(&binding, &[("unit_definitions", other), ("data", &data)]);
    assert!(!passed);
    assert!(
        has(&report, "binding_invalid"),
        "{:?}",
        diagnostics(&report)
    );

    // A definitions file that is not JSON is unreadable, and data missing a configured column
    // does not bind.
    let (passed, report) = check(&binding, &[("unit_definitions", &data)]);
    assert!(!passed);
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, _, m)| c == "context_unreadable"
                && m.starts_with("--context unit_definitions:")),
        "{found:?}"
    );
    let renamed = dir.join("renamed.csv");
    let text = fs::read_to_string(root().join(&data)).unwrap();
    fs::write(&renamed, text.replacen("ID,TIME,", "ID,TIMEX,", 1)).unwrap();
    let (passed, report) = check(
        &binding,
        &[
            ("unit_definitions", DEFINITIONS),
            ("data", renamed.to_str().unwrap()),
        ],
    );
    assert!(!passed);
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, _, m)| c == "binding_failed" && m.contains("'TIME'")),
        "{found:?}"
    );
}

#[test]
fn a_continuous_request_names_the_check_an_endpoint_needs() {
    let request = "validation/vpc/fixtures/requests/binless_kernel.json";
    let zip_events = "validation/mixed_likelihoods/fixtures/zero_inflated_poisson.events.json";
    for (model, events, needed) in [
        (
            "validation/tte/fixtures/weibull_ph_right_censored.model.json",
            "validation/tte/fixtures/right_censored.events.json",
            "a Kaplan-Meier check, `mantra.survival-vpc-request/v1alpha1`",
        ),
        (
            "validation/tte_processes/fixtures/causes.model.json",
            "validation/tte_processes/fixtures/causes.events.json",
            "a check of its event process, `mantra.event-process-vpc-request/v1alpha1`",
        ),
        (
            "validation/mixed_likelihoods/fixtures/zero_inflated_poisson.model.json",
            zip_events,
            "a categorical check, `mantra.categorical-vpc-request/v1alpha1`",
        ),
        (
            "validation/custom_likelihood/fixtures/one_compartment_poisson.model.json",
            zip_events,
            "a categorical check, `mantra.categorical-vpc-request/v1alpha1`",
        ),
    ] {
        let (passed, report) = check(request, &[("model", model), ("events", events)]);
        assert!(!passed, "{model}");
        let found = diagnostics(&report);
        assert!(
            found
                .iter()
                .any(|(c, _, m)| c == "design_incompatible" && m.contains(needed)),
            "{model}: {found:?}"
        );
    }
}

/// A request's stratifier and selection are read against the observed events before any
/// simulation: a declared stratifier with no baseline value, and a selection that leaves no
/// record, are refused by name.
#[test]
fn a_stratifier_and_a_selection_are_read_against_the_events() {
    let model = "validation/basic/fixtures/simple_initial.model.json";
    let observed = "validation/vpc/fixtures/observed.events.json";
    let repeated = "validation/vpc/fixtures/repeated.events.json";
    let stratified = "validation/vpc/fixtures/requests/stratified.json";
    let selected = "validation/vpc/fixtures/requests/selected_binless.json";
    let context = |events| [("model", model), ("events", events)];
    assert!(check(stratified, &context(observed)).0);
    assert!(check(selected, &context(repeated)).0);

    // The selection names a later dose; the single-dose design has none.
    let (passed, report) = check(selected, &context(observed));
    assert!(!passed);
    assert!(
        diagnostics(&report)
            .iter()
            .any(|(c, _, m)| c == "design_incompatible"
                && m.contains("the declared selection leaves no record of the 495")),
        "{report}"
    );

    let dir = scratch("stratify");
    let mut request: Value =
        serde_json::from_slice(&fs::read(root().join(stratified)).unwrap()).unwrap();
    request["stratify"]["covariate"] = "HEIGHT".into();
    let unknown = dir.join("height.json");
    fs::write(&unknown, serde_json::to_vec(&request).unwrap()).unwrap();
    let (passed, report) = check(unknown.to_str().unwrap(), &context(observed));
    assert!(!passed);
    assert!(
        diagnostics(&report)
            .iter()
            .any(|(c, _, m)| c == "design_incompatible"
                && m.contains("subject s01 has no baseline value of `HEIGHT`")),
        "{report}"
    );
}

/// A state-occupancy request is read by its own family: checked against a model with a chain and
/// its events it passes, its own problem is placed at its field, and a model with no chain is
/// refused as the design the check needs.
#[test]
fn a_state_occupancy_request_is_checked_by_its_own_family() {
    let request = "examples/models/hmm-fev1/occupancy-request.json";
    let (passed, report) = check(
        request,
        &[
            ("model", "examples/models/hmm-fev1/model.json"),
            ("events", "examples/models/hmm-fev1/events.json"),
        ],
    );
    assert!(passed, "{:?}", diagnostics(&report));
    assert_eq!(state(&report, "standalone"), "passed");
    assert_eq!(state(&report, "context"), "passed");
    assert_eq!(state(&report, "execution"), "not_run");

    let dir = scratch("occupancy");
    let mut wide = read(request);
    wide["interval"] = 1.5.into();
    let (passed, report) = check(&write(&dir.join("wide.json"), &wide), &[]);
    assert!(!passed);
    assert_eq!(state(&report, "standalone"), "failed");
    assert_eq!(
        diagnostics(&report),
        [(
            "request_invalid".to_string(),
            "/interval".to_string(),
            "1.5 is not in (0, 1)".to_string()
        )]
    );

    let (passed, report) = check(
        request,
        &[
            (
                "model",
                "validation/basic/fixtures/simple_initial.model.json",
            ),
            ("events", "validation/vpc/fixtures/observed.events.json"),
        ],
    );
    assert!(!passed);
    assert_eq!(state(&report, "context"), "failed");
    assert_eq!(
        diagnostics(&report),
        [(
            "design_incompatible".to_string(),
            String::new(),
            "the model has no hidden-Markov chain: a state-occupancy check decodes one".to_string()
        )]
    );
}

/// An ADPPK import request is read by the importer itself: alone, its own first fault; with its
/// data, every refusal of the import under the rule's name and its data row, nothing written; and
/// unit definitions it names are asked for, never assumed.
#[test]
fn an_adppk_import_request_is_checked_by_the_importer_alone_and_with_its_data() {
    let request = "validation/adppk_binding/fixtures/single.request.json";
    let source = "validation/adppk_binding/fixtures/single.adppk.csv";
    let (passed, report) = check(request, &[]);
    assert!(passed, "{:?}", diagnostics(&report));
    assert_eq!(state(&report, "standalone"), "passed");
    assert_eq!(state(&report, "context"), "not_run");
    let (passed, report) = check(request, &[("data", source)]);
    assert!(passed, "{:?}", diagnostics(&report));
    assert_eq!(state(&report, "context"), "passed");

    let dir = scratch("adppk");
    // A planned dose is not the amount received: the request's own fault, read without data.
    let mut planned = read(request);
    planned["dosing"]["amount"] = "DOSETDD".into();
    let planned = write(&dir.join("planned.json"), &planned);
    let (passed, report) = check(&planned, &[]);
    assert!(!passed);
    assert_eq!(state(&report, "standalone"), "failed");
    let found = diagnostics(&report);
    let [(code, pointer, message)] = found.as_slice() else {
        panic!("one diagnostic: {found:?}");
    };
    assert_eq!(
        (code.as_str(), pointer.as_str()),
        ("adppk_request_invalid", "")
    );
    assert!(
        message
            .starts_with("dosing.amount is 'DOSETDD', a planned, daily or weight-normalized dose"),
        "{message}"
    );

    // Two rows of the data the request cannot read: each refusal under its rule, with its row.
    let table = fs::read_to_string(root().join(source)).unwrap();
    let mut lines: Vec<String> = table.lines().map(str::to_owned).collect();
    lines[2] = lines[2].replacen(",HOURS,1,", ",HOURS,4,", 1);
    lines[5] = lines[5].replacen(",HOURS,", ",DAYS,", 1);
    let edited = dir.join("edited.csv");
    fs::write(&edited, lines.join("\n")).unwrap();
    let (passed, report) = check(request, &[("data", edited.to_str().unwrap())]);
    assert!(!passed);
    assert_eq!(state(&report, "standalone"), "passed");
    assert_eq!(state(&report, "context"), "failed");
    let found = diagnostics(&report);
    let unmapped: Vec<_> = found
        .iter()
        .filter(|(c, _, _)| c == "event_code_unmapped")
        .collect();
    assert_eq!(unmapped.len(), 1, "{found:?}");
    assert_eq!(
        unmapped[0].2,
        "data row 1: EVID is '4', which the request does not map"
    );
    let unit: Vec<_> = found
        .iter()
        .filter(|(c, _, _)| c == "unit_unmapped")
        .collect();
    assert_eq!(unit.len(), 1, "{found:?}");
    assert_eq!(
        unit[0].2,
        "data row 4: the event time is in 'DAYS' by RLTU; the request declares HOURS"
    );
    assert!(!dir.join("events.json").exists());

    // Named unit definitions are a context: without them the standalone layer says so, a file
    // that is not one is unreadable, and the request's own fault is then the context layer's.
    let mut named = read(request);
    named["unit_definitions"] = serde_json::json!({"digest": "0".repeat(64)});
    let named_path = write(&dir.join("named.json"), &named);
    let (_, report) = check(&named_path, &[]);
    let found = diagnostics(&report);
    assert!(
        found.iter().any(|(c, p, m)| c == "needs_context"
            && p == "/unit_definitions"
            && m.contains("--context unit_definitions=PATH")),
        "{found:?}"
    );
    let (passed, report) = check(&named_path, &[("unit_definitions", source)]);
    assert!(!passed);
    assert_eq!(state(&report, "context"), "failed");
    assert!(
        has(&report, "context_unreadable"),
        "{:?}",
        diagnostics(&report)
    );

    named["missing_tokens"] = serde_json::json!([]);
    let faulty = write(&dir.join("faulty.json"), &named);
    let (passed, report) = check(&faulty, &[("unit_definitions", DEFINITIONS)]);
    assert!(!passed);
    assert_eq!(state(&report, "context"), "failed");
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, _, m)| c == "adppk_request_invalid" && m.contains("missing_tokens is empty")),
        "{found:?}"
    );
}

/// A model-averaging request is judged by the averaging crate's own rules, alone.
#[test]
fn a_model_averaging_request_is_judged_by_its_owner() {
    let dir = scratch("averaging");
    let file = |id: &str| serde_json::json!({"path": format!("{id}.model.json")});
    let mut request = serde_json::json!({
        "schema_version": "mantra.model-averaging-request/v1alpha1",
        "candidates": [{"id": "full", "model": file("full")},
                       {"id": "fixed", "model": file("fixed")}],
        "weights": {"method": "bootstrap_selection", "replicates": 3, "criterion": "aic"},
        "target": {
            "kind": "derived_metric", "endpoint": "DV", "unit": "mg/L",
            "trajectory": {"kind": "continuous_prediction",
                           "window": {"start": 0.0, "end": 24.0}, "event_side": "after"},
            "metric": {"id": "cmax", "kind": "maximum"},
            "template": {"path": "events.json"},
            "scenarios": [{"id": "100 mg", "value": 100.0, "dose": 100.0}],
            "population": {"kind": "typical"},
            "statistic": {"kind": "mean"}
        },
        "failures": {"max_failed_draw_fraction": 0.7},
        "seed": 3,
        "prespecification": {"declared": false}
    });
    let (passed, report) = check(&write(&dir.join("good.json"), &request), &[]);
    assert!(passed, "{:?}", diagnostics(&report));
    assert_eq!(state(&report, "standalone"), "passed");
    request["candidates"][1]["id"] = "full".into();
    let (passed, report) = check(&write(&dir.join("twice.json"), &request), &[]);
    assert!(!passed);
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, _, m)| c == "request_invalid" && m.contains("`full` is empty or given twice")),
        "{found:?}"
    );
}

/// A geometric-residual request is judged by its own crate's rules, alone.
#[test]
fn a_geometric_residual_request_is_judged_by_its_owner() {
    let dir = scratch("geometric");
    let hours = |v: f64| serde_json::json!({"value": v, "unit": {"symbol": "h"}});
    let mut request = serde_json::json!({
        "schema_version": "mantra.geometric-residual-request/v1alpha1",
        "endpoint": "DV",
        "geometry": {
            "kind": "declared",
            "time_scale": hours(0.25),
            "response_scale": {"value": 0.5, "unit": {"symbol": "mg/L"}},
            "interval": {"start": 0.0, "end": 24.0, "unit": {"symbol": "h"}}
        },
        "random_effects": "zero"
    });
    let (passed, report) = check(&write(&dir.join("good.json"), &request), &[]);
    assert!(passed, "{:?}", diagnostics(&report));
    assert_eq!(state(&report, "standalone"), "passed");
    request["geometry"]["time_scale"] = hours(-1.0);
    let (passed, report) = check(&write(&dir.join("negative.json"), &request), &[]);
    assert!(!passed);
    let found = diagnostics(&report);
    assert!(
        found
            .iter()
            .any(|(c, _, m)| c == "request_invalid" && m.contains("time scale")),
        "{found:?}"
    );
}
