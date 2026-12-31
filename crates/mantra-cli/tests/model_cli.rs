//! `mantra model` through the binary (issue #59): a model built from nothing equals the committed
//! fixture it reproduces, edits land in place or at `--output` or nowhere under `--dry-run`, the
//! compile status is reported and never a refusal, `show` round-trips its own expressions, and
//! `apply` takes what `project transform` takes.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-model-cli-{label}-{}", std::process::id()));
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

fn failure(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn text(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn hash_of(model: &str) -> String {
    json(&["inspect-model", model])["semantic_hash"]
        .as_str()
        .unwrap()
        .to_string()
}

fn edit(args: &[&str]) -> Value {
    let report = json(args);
    assert_eq!(report["schema_version"], "mantra.model-package/v1alpha5");
    report
}

#[test]
fn a_model_built_from_nothing_is_the_committed_fixture() {
    let dir = scratch("from-nothing");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    let new = json(&["model", "new", m, "--id", "oral-one-compartment"]);
    assert_eq!(new["compiles"], false);
    assert_eq!(new["operations"], serde_json::json!([]));
    assert_eq!(new["output"], m);
    for (id, value, unit) in [
        ("CL", "4.0", "L/h"),
        ("V", "20.0", "L"),
        ("Ka", "1.2", "1/h"),
    ] {
        let report = edit(&["model", "add-parameter", m, id, value, "--unit", unit]);
        assert_eq!(report["compiles"], false, "{id}");
        assert_eq!(report["output"], m);
        assert_eq!(report["operations"][0]["kind"], "add_parameter");
    }
    edit(&[
        "model",
        "add-parameter",
        m,
        "SIGMA_ADD",
        "0.05",
        "--unit",
        "mg/L",
        "--domain",
        "nonnegative",
        "--role",
        "residual",
    ]);
    edit(&[
        "model",
        "add-parameter",
        m,
        "SIGMA_PROP",
        "0.1",
        "--unit",
        "1",
        "--domain",
        "nonnegative",
        "--role",
        "residual",
    ]);
    for (effect, variance) in [("ETA_CL", "0.09"), ("ETA_V", "0.09"), ("ETA_KA", "0.16")] {
        edit(&[
            "model",
            "add-effect",
            m,
            effect,
            "--block",
            "IIV",
            "--variance",
            variance,
        ]);
    }
    edit(&["model", "set-covariance", m, "ETA_CL", "ETA_V", "0.01"]);
    for (id, unit, expression) in [
        ("CL_i", "L/h", "CL * exp(ETA_CL)"),
        ("V_i", "L", "V * exp(ETA_V)"),
        ("Ka_i", "1/h", "Ka * exp(ETA_KA)"),
    ] {
        edit(&[
            "model",
            "add-individual",
            m,
            id,
            "--unit",
            unit,
            "--expression",
            expression,
        ]);
    }
    let component = edit(&[
        "model",
        "add-component",
        m,
        "one_compartment_linear",
        "PK",
        "--set",
        "clearance=CL_i",
        "--set",
        "volume=V_i",
        "--set",
        "absorption_rate=Ka_i",
        "--set",
        "administration=extravascular_first_order",
    ]);
    assert_eq!(component["compiles"], false);
    let endpoint = edit(&[
        "model",
        "add-endpoint",
        m,
        "DV",
        "--component",
        "PK",
        "--prediction",
        "central_concentration",
        "--likelihood",
        "combined_normal",
        "--residual",
        "sigma_add=SIGMA_ADD",
        "--residual",
        "sigma_prop=SIGMA_PROP",
    ]);
    assert_eq!(endpoint["compiles"], true, "{endpoint}");
    let check = json(&["model", "check", m]);
    assert_eq!(check["compiles"], true);
    assert_eq!(
        check["semantic_hash"],
        hash_of("fixtures/one_compartment_oral.model.json").as_str()
    );
    assert_eq!(endpoint["semantic_hash"], check["semantic_hash"]);

    // `show` is deterministic and prints the expressions as text.
    let shown = text(&["model", "show", m]);
    assert_eq!(shown, text(&["model", "show", m]));
    assert!(shown.contains("CL_i = CL * exp(ETA_CL)  [L/h]"), "{shown}");
    assert!(shown.contains("compiles: yes"), "{shown}");
    let described = json(&["model", "show", m, "--format", "json"]);
    assert_eq!(
        described["text"]["/individual_parameters/0/expression"],
        "CL * exp(ETA_CL)"
    );
    assert_eq!(described["compiles"], true);
    // Setting an expression to its own printed text changes nothing: the round trip is exact.
    let noop = failure(&[
        "model",
        "set-expression",
        m,
        "CL_i",
        "--expression",
        "CL * exp(ETA_CL)",
    ]);
    assert!(noop.contains("change nothing"), "{noop}");

    // A rename reaches the declaration and every reader.
    let renamed = edit(&["model", "rename", m, "--class", "parameter", "CL", "CLR"]);
    assert_eq!(renamed["compiles"], true);
    let shown = text(&["model", "show", m]);
    assert!(shown.contains("CL_i = CLR * exp(ETA_CL)"), "{shown}");
    assert!(!shown.contains("  CL  "), "{shown}");
}

#[test]
fn edits_land_in_place_or_at_output_or_nowhere_under_dry_run() {
    let dir = scratch("targets");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    let new = json(&["model", "new", m, "--template", "one_compartment_oral"]);
    assert_eq!(new["compiles"], true);
    assert_eq!(new["scientific_model"], "m");
    let before = fs::read(m).unwrap();
    // A dry run writes nothing and still reports the diff.
    let dry = edit(&[
        "model",
        "set-parameter",
        m,
        "CL",
        "--value",
        "5",
        "--dry-run",
    ]);
    assert_eq!(dry["output"], Value::Null);
    assert_eq!(
        dry["diff"]["changes"][0]["path"],
        "scientific_model.parameters[id=CL].value"
    );
    assert_eq!(fs::read(m).unwrap(), before);
    // `--output` leaves the input as it was.
    let other = dir.join("other.json");
    let other = other.to_str().unwrap();
    let out = edit(&[
        "model",
        "set-parameter",
        m,
        "CL",
        "--value",
        "5",
        "--output",
        other,
    ]);
    assert_eq!(out["output"], other);
    assert_eq!(fs::read(m).unwrap(), before);
    let written: Value = serde_json::from_slice(&fs::read(other).unwrap()).unwrap();
    assert_eq!(written["scientific_model"]["parameters"][0]["value"], 5.0);
    // In place rewrites the file.
    let in_place = edit(&["model", "set-parameter", m, "CL", "--value", "5"]);
    assert_eq!(in_place["output"], m);
    assert_eq!(fs::read(m).unwrap(), fs::read(other).unwrap());
    // An existing file is not overwritten without `--force`.
    let refused = failure(&["model", "new", m, "--template", "one_compartment_oral"]);
    assert!(refused.contains("--force"), "{refused}");
    json(&[
        "model",
        "new",
        m,
        "--template",
        "one_compartment_oral",
        "--force",
    ]);
    assert_eq!(fs::read(m).unwrap(), before);
}

#[test]
fn a_non_compiling_result_is_reported_and_check_fails_on_it() {
    let dir = scratch("reported");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    json(&["model", "new", m, "--template", "one_compartment_oral"]);
    let report = edit(&["model", "remove-parameter", m, "CL"]);
    assert_eq!(report["compiles"], false);
    assert!(report["compile_error"].as_str().unwrap().contains("CL"));
    assert_eq!(report["semantic_hash"], Value::Null);
    let output = mantra(&["model", "check", m]);
    assert!(!output.status.success());
    let check: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(check["compiles"], false);
    // A result the grammar refuses is refused, whatever the gate.
    let refused = failure(&[
        "model",
        "patch",
        m,
        "--patch",
        r#"{"op": "add", "path": "/scientific_model/nonsense", "value": 1}"#,
    ]);
    assert!(refused.contains("does not load"), "{refused}");
    // An undeclared name in an expression is refused naming it.
    let undeclared = failure(&[
        "model",
        "add-individual",
        m,
        "F_i",
        "--unit",
        "1",
        "--expression",
        "F * 2",
    ]);
    assert!(undeclared.contains("`F` is not declared"), "{undeclared}");
}

#[test]
fn apply_takes_what_project_transform_takes_and_the_ops_file_replays() {
    let dir = scratch("apply");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    json(&["model", "new", m, "--template", "one_compartment_oral"]);
    let ops = dir.join("ops.json");
    fs::write(
        &ops,
        r#"[{"kind": "set_initial", "parameter": "CL", "value": 6.0},
            {"kind": "add_covariate_effect", "individual_parameter": "CL_i", "covariate": "WT", "form": "power", "reference": 70.0,
             "coefficient": {"id": "CL_WT", "value": 0.75, "unit": "1", "domain": "real"}}]"#,
    )
    .unwrap();
    let at = format!("@{}", ops.display());
    let report = edit(&["model", "apply", m, "--op", &at]);
    assert_eq!(report["compiles"], true, "{report}");
    assert_eq!(report["operations"].as_array().unwrap().len(), 2);
    let shown = text(&["model", "show", m]);
    assert!(
        shown.contains("CL_i = CL * exp(ETA_CL) * (WT / 70.0) ^ CL_WT"),
        "{shown}"
    );
    let bad = failure(&["model", "apply", m, "--op", r#"{"kind": "teleport"}"#]);
    assert!(bad.contains("not a transform operation"), "{bad}");
}

#[test]
fn a_generic_ode_is_written_as_derivative_text_with_scaffolded_slots() {
    let dir = scratch("ode");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    json(&["model", "new", m, "--id", "mm"]);
    let report = edit(&[
        "model",
        "add-component",
        m,
        "generic_ode",
        "PK",
        "--state",
        "Central",
        "--derivative",
        "Central=-(VMAX_i * Central) / (half_saturation + Central)",
        "--dosing",
        "direct:Central",
        "--scaffold",
        "VMAX=10:mg/h",
        "--scaffold",
        "KM,half_saturation=5:mg",
    ]);
    let kinds: Vec<&str> = report["operations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["kind"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        [
            "add_parameter",
            "add_individual",
            "add_parameter",
            "add_individual",
            "set_component"
        ]
    );
    let shown = text(&["model", "show", m]);
    assert!(
        shown.contains("d(Central)/dt = -(VMAX_i * Central) / (half_saturation + Central)"),
        "{shown}"
    );
    assert!(shown.contains("VMAX_i = VMAX  [mg/h]"), "{shown}");
    // The individual parameter takes the name given for it.
    assert!(shown.contains("half_saturation = KM  [mg]"), "{shown}");
    // A missing slot is refused naming every field of the kind.
    let refused = failure(&[
        "model",
        "add-component",
        m,
        "one_compartment_linear",
        "PK",
        "--set",
        "clearance=CL_i",
    ]);
    assert!(
        refused.contains("requires `clearance`, `volume`")
            && refused.contains("may take `absorption_rate`"),
        "{refused}"
    );
    let unknown = failure(&["model", "add-component", m, "teleport", "PK"]);
    assert!(unknown.contains("not a component kind"), "{unknown}");
    let malformed = failure(&[
        "model",
        "add-component",
        m,
        "generic_ode",
        "PK",
        "--scaffold",
        "CL",
    ]);
    assert!(malformed.contains("ID=VALUE:UNIT[:DOMAIN]"), "{malformed}");
    let dangling = failure(&[
        "model",
        "add-component",
        m,
        "generic_ode",
        "PK",
        "--state",
        "Central",
        "--derivative",
        "Gut=1",
    ]);
    assert!(
        dangling.contains("`Gut` is not a declared state"),
        "{dangling}"
    );
}

#[test]
fn kinds_and_templates_are_listed_and_every_template_compiles() {
    let kinds = json(&["model", "kinds"]);
    let names: Vec<&str> = kinds["kinds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k["kind"].as_str().unwrap())
        .collect();
    assert!(
        names.contains(&"generic_ode") && names.contains(&"mammillary_linear"),
        "{names:?}"
    );
    let one = kinds["kinds"]
        .as_array()
        .unwrap()
        .iter()
        .find(|k| k["kind"] == "one_compartment_linear")
        .unwrap();
    assert_eq!(one["required"], serde_json::json!(["clearance", "volume"]));
    let templates = json(&["model", "templates"]);
    let dir = scratch("templates");
    for template in templates["templates"].as_array().unwrap() {
        let name = template["name"].as_str().unwrap();
        let m = dir.join(format!("{name}.json"));
        let report = json(&["model", "new", m.to_str().unwrap(), "--template", name]);
        assert_eq!(report["compiles"], true, "{name}");
    }
}

#[test]
fn every_flag_form_is_parsed_or_refused_by_name() {
    let dir = scratch("forms");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    json(&["model", "new", m, "--template", "one_compartment_oral"]);
    // Domains.
    for (domain, expected) in [
        ("real", serde_json::json!("real")),
        ("nonnegative", serde_json::json!("nonnegative")),
        (
            "bounded:0,1",
            serde_json::json!({"bounded": {"lower": 0.0, "upper": 1.0}}),
        ),
        (
            "greater-than:0.5",
            serde_json::json!({"greater_than": {"lower": 0.5}}),
        ),
        (
            "less-than:2",
            serde_json::json!({"less_than": {"upper": 2.0}}),
        ),
    ] {
        let report = edit(&[
            "model",
            "add-parameter",
            m,
            "X",
            "0.75",
            "--unit",
            "1",
            "--domain",
            domain,
            "--dry-run",
        ]);
        assert_eq!(report["operations"][0]["domain"], expected, "{domain}");
    }
    for (domain, message) in [
        ("weird", "not a domain"),
        ("weird:1", "not a domain"),
        ("bounded:1", "takes 2 bound(s)"),
        ("bounded:a,b", "is not a number"),
    ] {
        let refused = failure(&[
            "model",
            "add-parameter",
            m,
            "X",
            "1",
            "--unit",
            "1",
            "--domain",
            domain,
        ]);
        assert!(refused.contains(message), "{domain}: {refused}");
    }
    let report = edit(&[
        "model",
        "set-parameter",
        m,
        "CL",
        "--domain",
        "greater-than:0",
        "--unit",
        "mL/h",
        "--dry-run",
    ]);
    assert_eq!(
        report["operations"][0]["domain"],
        serde_json::json!({"greater_than": {"lower": 0.0}})
    );
    assert_eq!(report["operations"][0]["unit"], "mL/h");
    // Dose values.
    let report = edit(&[
        "model",
        "set-dose-value",
        m,
        "lag",
        "--source",
        "literal:0.5",
        "--dry-run",
    ]);
    assert_eq!(
        report["operations"][0]["source"],
        serde_json::json!({"source": "literal", "value": 0.5})
    );
    edit(&[
        "model",
        "set-dose-value",
        m,
        "amount",
        "--source",
        "individual:V_i",
    ]);
    let report = edit(&["model", "set-dose-value", m, "amount", "--source", "event"]);
    assert_eq!(
        report["operations"][0]["source"],
        serde_json::json!({"source": "event"})
    );
    assert!(
        failure(&["model", "set-dose-value", m, "amount", "--source", "event"])
            .contains("change nothing")
    );
    assert!(failure(&[
        "model",
        "set-dose-value",
        m,
        "amount",
        "--source",
        "literal:x"
    ])
    .contains("is not a number"));
    assert!(
        failure(&["model", "set-dose-value", m, "amount", "--source", "weird"])
            .contains("not a source")
    );
    assert!(
        failure(&["model", "set-dose-value", m, "weird", "--source", "event"])
            .contains("invalid value")
    );
    assert!(
        failure(&["model", "rename", m, "--class", "weird", "CL", "CLR"]).contains("invalid value")
    );
    // Effects and covariance.
    edit(&["model", "remove-effect", m, "ETA_KA"]);
    let report = edit(&["model", "set-covariance", m, "ETA_CL", "ETA_V", "0.02"]);
    assert_eq!(report["operations"][0]["kind"], "set_covariance");
    edit(&["model", "remove-individual", m, "Ka_i"]);
    // Endpoints: prediction forms, a unit, a likelihood from JSON, and the refusals.
    edit(&["model", "remove-endpoint", m, "DV"]);
    let report = edit(&[
        "model",
        "add-endpoint",
        m,
        "DV",
        "--component",
        "PK",
        "--prediction",
        "central_concentration",
        "--likelihood-json",
        r#"{"kind": "proportional_normal", "sigma_prop": "SIGMA_P"}"#,
        "--unit",
        "mg/L",
    ]);
    assert_eq!(
        report["operations"][0]["endpoint"]["unit"],
        serde_json::json!({"symbol": "mg/L"})
    );
    assert_eq!(report["compiles"], false);
    assert!(failure(&[
        "model",
        "add-endpoint",
        m,
        "DV2",
        "--component",
        "PK",
        "--prediction",
        "central_concentration"
    ])
    .contains("names its likelihood"));
    assert!(failure(&[
        "model",
        "add-endpoint",
        m,
        "DV2",
        "--component",
        "PK",
        "--prediction",
        "weird",
        "--likelihood",
        "additive_normal"
    ])
    .contains("not a prediction"));
    assert!(failure(&[
        "model",
        "add-endpoint",
        m,
        "DV2",
        "--component",
        "PK",
        "--prediction",
        "compartment=C",
        "--likelihood",
        "additive_normal",
        "--residual",
        "nope"
    ])
    .contains("not KEY=ID"));
    assert!(failure(&[
        "model",
        "add-endpoint",
        m,
        "DV2",
        "--component",
        "PK",
        "--prediction",
        "output=O",
        "--likelihood",
        "teleport"
    ])
    .contains("grammar accepts"));
    let report = edit(&[
        "model",
        "add-endpoint",
        m,
        "DV3",
        "--component",
        "PK",
        "--prediction",
        "compartment=Central",
        "--likelihood",
        "additive_normal",
        "--residual",
        "sigma_add=SIGMA_ADD",
        "--dry-run",
    ]);
    assert_eq!(
        report["operations"][0]["endpoint"]["prediction"],
        serde_json::json!({"compartment": {"id": "Central"}})
    );
    let report = edit(&[
        "model",
        "add-endpoint",
        m,
        "DV3",
        "--component",
        "PK",
        "--prediction",
        "output=Cp",
        "--likelihood",
        "additive_normal",
        "--residual",
        "sigma_add=SIGMA_ADD",
        "--dry-run",
    ]);
    assert_eq!(
        report["operations"][0]["endpoint"]["prediction"],
        serde_json::json!({"output": {"id": "Cp"}})
    );
    // Components: `--set` value forms, `--dosing` forms and `--json`.
    let report = edit(&[
        "model",
        "add-component",
        m,
        "mammillary_linear",
        "PK",
        "--set",
        "central_clearance=CL_i",
        "--set",
        "central_volume=V_i",
        "--set",
        r#"peripherals=[{"clearance":"CL_i","volume":"V_i"}]"#,
        "--dosing",
        "direct:route=iv_bolus",
        "--dry-run",
    ]);
    assert_eq!(
        report["operations"][0]["component"]["dosing"],
        serde_json::json!({"mode": "direct", "route": "iv_bolus"})
    );
    let report = edit(&[
        "model",
        "add-component",
        m,
        "generic_ode",
        "PK",
        "--state",
        "Central",
        "--derivative",
        "Central=-CL_i / V_i * Central",
        "--dosing",
        "transit:target_compartment=Central,rate=CL_i,n=V_i",
        "--dry-run",
    ]);
    assert_eq!(
        report["operations"][0]["component"]["dosing"]["mode"],
        "transit"
    );
    // A `--set` value is typed by its form, and the grammar judges it: a boolean where a map
    // is wanted is refused with the kind's fields.
    let refused = failure(&[
        "model",
        "add-component",
        m,
        "generic_ode",
        "PK",
        "--state",
        "Central",
        "--derivative",
        "Central=-CL_i / V_i * Central",
        "--dosing",
        "direct:Central",
        "--set",
        "state_units=null",
        "--set",
        "initial_state=true",
    ]);
    assert!(
        refused.contains("invalid type: boolean") && refused.contains("`initial_state`"),
        "{refused}"
    );
    let json_component = dir.join("component.json");
    fs::write(&json_component, r#"{"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i", "volume": "V_i", "administration": "iv_bolus"}"#).unwrap();
    let at = format!("@{}", json_component.display());
    let report = edit(&[
        "model",
        "add-component",
        m,
        "one_compartment_linear",
        "PK",
        "--json",
        &at,
        "--set",
        "administration=infusion",
    ]);
    assert_eq!(
        report["operations"][0]["component"]["administration"],
        "infusion"
    );
    assert!(failure(&[
        "model",
        "add-component",
        m,
        "one_compartment_linear",
        "PK",
        "--json",
        "[1]"
    ])
    .contains("not a JSON object"));
    assert!(failure(&[
        "model",
        "add-component",
        m,
        "one_compartment_linear",
        "PK",
        "--set",
        "nonsense"
    ])
    .contains("not KEY=VALUE"));
    assert!(failure(&[
        "model",
        "add-component",
        m,
        "one_compartment_linear",
        "PK",
        "--set",
        "routes={bad"
    ])
    .contains("not JSON"));
    assert!(failure(&[
        "model",
        "add-component",
        m,
        "generic_ode",
        "PK",
        "--state",
        "Central",
        "--derivative",
        "nonsense"
    ])
    .contains("not STATE=TEXT"));
    assert!(failure(&[
        "model",
        "add-component",
        m,
        "generic_ode",
        "PK",
        "--state",
        "Central",
        "--state",
        "Gut",
        "--derivative",
        "Central=1.0"
    ])
    .contains("has no --derivative"));
    // `apply` and `patch` from files and their refusals; `new` refusals; a missing file.
    let patch = dir.join("patch.json");
    fs::write(
        &patch,
        r#"{"op": "replace", "path": "/scientific_model/parameters/0/value", "value": 7.0}"#,
    )
    .unwrap();
    let at = format!("@{}", patch.display());
    let report = edit(&["model", "patch", m, "--patch", &at, "--dry-run"]);
    assert_eq!(
        report["diff"]["changes"][0]["path"],
        "scientific_model.parameters[id=CL].value"
    );
    assert!(failure(&["model", "patch", m, "--patch", "{bad"]).contains("not JSON"));
    assert!(failure(&["model", "apply", m, "--op", "{bad"]).contains("not JSON"));
    assert!(failure(&["model", "apply", m, "--op", "@/nonexistent/ops.json"]).contains("read"));
    assert!(failure(&[
        "model",
        "new",
        dir.join("t.json").to_str().unwrap(),
        "--template",
        "nonsense"
    ])
    .contains("no template"));
    assert!(failure(&["model", "show", "/nonexistent/model.json"]).contains("read"));
    assert!(
        failure(&["model", "set-expression", m, "CL_i", "--expression", "CL +"]).contains("column")
    );
    // `new` without `--id` names the model after the file.
    let n = dir.join("named.model.json");
    let report = json(&["model", "new", n.to_str().unwrap()]);
    assert_eq!(report["scientific_model"], "named");
}

/// Issue #216: `add-trajectory` writes a curve trajectory that compiles, and its operation is
/// what `apply` replays.
#[test]
fn add_trajectory_writes_a_compiling_curve_trajectory_from_flags() {
    let dir = scratch("trajectory");
    let m = dir.join("m.json");
    fs::copy(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../validation/frem/longitudinal/fixtures/weight_pk/pk_interpolated.model.json"
        ),
        &m,
    )
    .unwrap();
    let m = m.to_str().unwrap();
    let report = edit(&[
        "model",
        "add-trajectory",
        m,
        "BW",
        "BW_i",
        "--unit",
        "kg",
        "--form",
        "rcs",
        "--knots",
        "0,168,336,672",
        "--clock",
        "time(h)",
        "--parameter",
        "BW0=3.2:kg",
        "--parameter",
        "BWSLOPE=0.001:kg/h:real",
        "--parameter",
        "BWS1=0:kg/h3:real",
        "--parameter",
        "BWS2=0:kg/h3:real",
        "--random-effect",
        "BW0=ETA_BW0:0.01",
        "--random-effect",
        "BWSLOPE=ETA_BWS:0.0001:additive",
        "--error",
        "SIGMA_BW=0.1:kg",
        "--window",
        "0,672",
        "--structural",
        "BWCL,BWV",
        "--replace-covariate-reads",
    ]);
    assert_eq!(report["compiles"], true, "{report}");
    let operation = &report["operations"][0];
    assert_eq!(operation["kind"], "add_trajectory");
    assert_eq!(operation["endpoint"], "BW_OBS");
    assert_eq!(operation["random_effects"][1]["entry"], "additive");
    let written: Value = serde_json::from_slice(&fs::read(m).unwrap()).unwrap();
    let trajectory = &written["scientific_model"]["frem"]["trajectories"][0];
    assert_eq!(trajectory["curve"], "BW_i");
    assert_eq!(
        trajectory["effects"],
        serde_json::json!(["ETA_BW0", "ETA_BWS"])
    );
    let refused = failure(&[
        "model",
        "add-trajectory",
        m,
        "BW",
        "BW2_i",
        "--unit",
        "kg",
        "--form",
        "rcs",
        "--clock",
        "time(h)",
        "--parameter",
        "B0=3.2:kg",
        "--error",
        "SIGMA_B2=0.1:kg",
        "--window",
        "0,672",
    ]);
    assert!(
        refused.contains("`--form rcs` needs `--knots`"),
        "{refused}"
    );
}

#[test]
fn show_prints_the_model_map_in_ascii_unicode_json_and_as_a_list_when_narrow() {
    let m = "fixtures/parent_metabolite_enterohepatic.model.json";
    // The default view is the listing, and no map flag changes it.
    assert_eq!(
        text(&["model", "show", m]),
        text(&[
            "model",
            "show",
            m,
            "--view",
            "listing",
            "--charset",
            "unicode",
            "--width",
            "10"
        ])
    );
    let map = json(&["model", "show", m, "--view", "map", "--format", "json"]);
    assert_eq!(map["schema_version"], "mantra.model-map/v1alpha2");
    assert_eq!(map["direction"], "row_source_to_column_target");
    let relations = map["relations"].as_array().unwrap();
    let one_way = relations
        .iter()
        .find(|r| r["id"] == "transfer:Gallbladder->Gut")
        .unwrap();
    assert_eq!(one_way["source"], "state:Gallbladder");
    assert_eq!(one_way["target"], "state:Gut");
    assert!(!relations
        .iter()
        .any(|r| r["id"] == "transfer:Gut->Gallbladder"));

    let ascii = text(&["model", "show", m, "--view", "map"]);
    assert_eq!(ascii, text(&["model", "show", m, "--view", "map"]));
    assert!(ascii.is_ascii());
    assert!(ascii.contains("row -> column"), "{ascii}");
    let unicode = text(&["model", "show", m, "--view", "map", "--charset", "unicode"]);
    assert!(unicode.contains("row \u{2192} column"), "{unicode}");
    let narrow = text(&["model", "show", m, "--view", "map", "--width", "30"]);
    assert!(
        narrow.contains("the matrix is wider than 30 columns"),
        "{narrow}"
    );
    // Every relation of the JSON is in every text rendering, whatever its width or glyphs.
    for relation in relations {
        let id = format!("  {}  ", relation["display_id"].as_str().unwrap());
        for rendering in [&ascii, &unicode, &narrow] {
            assert!(rendering.contains(&id), "{id} missing");
        }
    }

    // The flat tables and the dependency profile come from the same map (issue #334).
    let tables = json(&[
        "model",
        "show",
        m,
        "--view",
        "map",
        "--format",
        "tables",
        "--profile",
        "dependency",
    ]);
    assert_eq!(tables["schema_version"], "mantra.model-map-tables/v1alpha2");
    assert_eq!(tables["profile"], "dependency");
    assert_eq!(
        tables["relations"].as_array().unwrap().len(),
        relations.len()
    );
    assert!(!tables["dependency_reads"].as_array().unwrap().is_empty());
    let dependency = text(&[
        "model",
        "show",
        m,
        "--view",
        "map",
        "--profile",
        "dependency",
    ]);
    assert!(
        dependency.contains("\ndependencies (row -> column"),
        "{dependency}"
    );
    let refused = failure(&["model", "show", m, "--format", "tables"]);
    assert!(refused.contains("are read with `--view map`"), "{refused}");

    // A model that does not compile has a listing and no map.
    let dir = scratch("map");
    let broken = dir.join("broken.model.json");
    let mut package: Value =
        serde_json::from_slice(&std::fs::read(root().join(m)).unwrap()).unwrap();
    package["scientific_model"]["endpoints"] = serde_json::json!([]);
    std::fs::write(&broken, serde_json::to_vec(&package).unwrap()).unwrap();
    let broken = broken.to_str().unwrap();
    assert!(text(&["model", "show", broken]).contains("compiles: no"));
    let refusal = failure(&["model", "show", broken, "--view", "map"]);
    assert!(
        refusal.contains("a model map is read from the compiled plan"),
        "{refusal}"
    );
}

/// Issue #56: `add-network` writes the committed example's network from its flags (the same
/// recipe, the same draw), `show` lists the network and not its weights, `inspect-model` summarizes
/// it, and every malformed flag is refused by name.
#[test]
fn add_network_writes_the_committed_example_network_and_refuses_malformed_flags() {
    let dir = scratch("network");
    let m = dir.join("m.json");
    fs::copy(root().join("fixtures/one_compartment_oral.model.json"), &m).unwrap();
    let m = m.to_str().unwrap();
    let report = edit(&[
        "model",
        "add-network",
        m,
        "EFF",
        "--input",
        "WT:kg:70:15",
        "--input",
        "AGE:a:45:15",
        "--hidden",
        "4:tanh",
        "--network-output",
        "EFFECT:1:positive",
        "--seed",
        "17",
    ]);
    assert_eq!(report["operations"][0]["kind"], "add_network", "{report}");
    let written: Value = serde_json::from_slice(&fs::read(m).unwrap()).unwrap();
    let fixture: Value = serde_json::from_slice(
        &fs::read(root().join("fixtures/neural_covariate.model.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        written["scientific_model"]["networks"],
        fixture["scientific_model"]["networks"]
    );
    let weights = |document: &Value| -> Vec<Value> {
        document["scientific_model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["id"].as_str().unwrap().starts_with("EFF_"))
            .cloned()
            .collect()
    };
    assert_eq!(weights(&written), weights(&fixture));
    assert_eq!(weights(&written).len(), 17);

    // A second network: no bias, the normal draw, an output gain, an output's offset and scale.
    let second = edit(&[
        "model",
        "add-network",
        m,
        "TWO",
        "--input",
        "WT:kg:70:15",
        "--hidden",
        "2:softplus",
        "--hidden",
        "2:expit",
        "--network-output",
        "R:L/h:identity:1:0.5",
        "--no-bias",
        "--init",
        "glorot_normal",
        "--init-output-gain",
        "0.01",
        "--seed",
        "3",
    ]);
    let operation = &second["operations"][0];
    assert_eq!(operation["bias"], false);
    assert_eq!(operation["method"], "glorot_normal");
    assert_eq!(operation["output_gain"], 0.01);
    assert_eq!(operation["outputs"][0]["offset"], 1.0);
    assert_eq!(operation["outputs"][0]["scale"], 0.5);
    let written: Value = serde_json::from_slice(&fs::read(m).unwrap()).unwrap();
    let two = &written["scientific_model"]["networks"][1];
    assert!(two["layers"].as_array().unwrap().iter().all(|layer| layer
        .get("bias")
        .is_none_or(|b| b.as_array().unwrap().is_empty())));

    // `show` counts the weights under their networks and never lists them as parameters.
    let shown = text(&["model", "show", m]);
    assert!(
        shown.contains("networks (2, 25 weight parameters listed here, not above)"),
        "{shown}"
    );
    assert!(
        shown.contains("EFF: (WT [kg], AGE [a]) -> (EFFECT [1])"),
        "{shown}"
    );
    assert!(shown.contains("layer 1: 4 x tanh + bias"), "{shown}");
    assert!(shown.contains("layer 2: 2 x expit\n"), "{shown}");
    assert!(
        shown.contains("initialization: glorot_normal seed 3"),
        "{shown}"
    );
    assert!(!shown.contains("EFF_L1_W0_0"), "{shown}");

    // `inspect-model` summarizes each network of the committed example.
    let inspected = json(&["inspect-model", "fixtures/neural_covariate.model.json"]);
    let network = &inspected["networks"][0];
    assert_eq!(network["id"], "EFF");
    assert_eq!(network["inputs"], serde_json::json!(["WT", "AGE"]));
    assert_eq!(network["free_parameters"], 17);
    assert_eq!(network["constant_slots"], 0);
    assert_eq!(network["distinct_calls"], 1);
    assert_eq!(network["layers"][0]["bias"], true);

    let base = ["model", "add-network", m, "BAD", "--seed", "1"];
    for (flags, message) in [
        (
            vec!["--input", "WT:kg:70", "--network-output", "Y:1:identity"],
            "`WT:kg:70` is not NAME:UNIT:CENTER:SCALE",
        ),
        (
            vec!["--input", "WT:kg:x:15", "--network-output", "Y:1:identity"],
            "`CENTER` is not a number: `x`",
        ),
        (
            vec![
                "--input",
                "WT:kg:70:15",
                "--hidden",
                "4",
                "--network-output",
                "Y:1:identity",
            ],
            "`4` is not WIDTH:ACTIVATION",
        ),
        (
            vec![
                "--input",
                "WT:kg:70:15",
                "--hidden",
                "w:tanh",
                "--network-output",
                "Y:1:identity",
            ],
            "`w:tanh`: WIDTH is a count",
        ),
        (
            vec![
                "--input",
                "WT:kg:70:15",
                "--hidden",
                "4:sigmoid",
                "--network-output",
                "Y:1:identity",
            ],
            "`4:sigmoid`: unknown activation `sigmoid`",
        ),
        (
            vec!["--input", "WT:kg:70:15", "--network-output", "Y:1"],
            "`Y:1` is not NAME:UNIT:TRANSFORM[:OFFSET:SCALE]",
        ),
        (
            vec!["--input", "WT:kg:70:15", "--network-output", "Y:1:exp"],
            "`Y:1:exp`: unknown transform `exp`",
        ),
        (
            vec![
                "--input",
                "WT:kg:70:15",
                "--network-output",
                "Y:1:identity:0:s",
            ],
            "`SCALE` is not a number: `s`",
        ),
    ] {
        let args: Vec<&str> = base.iter().copied().chain(flags).collect();
        let refused = failure(&args);
        assert!(refused.contains(message), "{message}: {refused}");
    }
    // `relu` is a declared activation the compiler refuses: the edit lands and reports it.
    let relu = edit(&[
        "model",
        "add-network",
        m,
        "RELU",
        "--input",
        "WT:kg:70:15",
        "--hidden",
        "2:relu",
        "--network-output",
        "Y:1:identity",
        "--seed",
        "1",
    ]);
    assert_eq!(relu["compiles"], false, "{relu}");
    assert!(relu.to_string().contains("relu"), "{relu}");
}

/// Issue #334, decision 8: `plot model-map` reads a model map document as well as a model, and a
/// v1alpha1 map or tables document is migrated on reading: its figure is the model's own, cell
/// for cell and note for note; the source it names is the document.
#[test]
fn plot_model_map_draws_a_map_document_of_either_version_as_the_model_s_map() {
    let model = "fixtures/mammillary_complex_transit_late_depot.model.json";
    let v1 = "validation/model_map/fixtures/v1alpha1";
    let from_model = json(&["plot", "model-map", model]);
    let dir = scratch("plot-map");
    let current = dir.join("map.json");
    let current_tables = dir.join("tables.json");
    fs::write(
        &current,
        text(&["model", "show", model, "--view", "map", "--format", "json"]),
    )
    .unwrap();
    fs::write(
        &current_tables,
        text(&[
            "model", "show", model, "--view", "map", "--format", "tables",
        ]),
    )
    .unwrap();
    for document in [
        format!("{v1}/mammillary_complex.map.json"),
        format!("{v1}/mammillary_complex.dependency.map.json"),
        format!("{v1}/mammillary_complex.tables.json"),
        current.to_str().unwrap().to_string(),
        current_tables.to_str().unwrap().to_string(),
    ] {
        let figure = json(&["plot", "model-map", &document]);
        for key in ["title", "x", "y", "tables", "fill"] {
            assert_eq!(figure[key], from_model[key], "{document}: {key}");
        }
        // The layers' statistic records the map's profile, and the ledger the profile's omission:
        // the differences a dependency map has from the structural one.
        let layers = |f: &Value| -> Value {
            let mut layers = f["layers"].clone();
            for layer in layers.as_array_mut().unwrap() {
                layer["stat"]["parameters"]["profile"] = Value::Null;
            }
            layers
        };
        assert_eq!(layers(&figure), layers(&from_model), "{document}");
        assert_eq!(
            figure["layers"][0]["stat"]["parameters"]["map_schema"],
            "mantra.model-map/v1alpha2"
        );
        let notes = |f: &Value| -> Vec<String> {
            f["notes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_str().unwrap().to_string())
                .filter(|n| {
                    !n.starts_with("not drawn: structural_profile")
                        && !n.starts_with("not drawn: dependency_profile")
                })
                .collect()
        };
        assert_eq!(notes(&figure), notes(&from_model), "{document}");
        let source = &figure["provenance"]["sources"][0];
        assert_eq!(source["kind"], "model_map", "{document}");
        assert_eq!(
            figure["provenance"]["model_semantic_hash"],
            from_model["provenance"]["model_semantic_hash"]
        );
    }
    assert_eq!(
        from_model["provenance"]["sources"][0]["kind"],
        "model_package"
    );
    let unknown = dir.join("unknown.json");
    fs::write(&unknown, r#"{"schema_version": "mantra.model-map/v9"}"#).unwrap();
    let refused = failure(&["plot", "model-map", unknown.to_str().unwrap()]);
    assert!(
        refused.contains("is no model map this reader knows"),
        "{refused}"
    );
}

fn document(path: &str) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// Issue #396: the leaves for output and input ports, a block's structure and level, a
/// covariate's imputation and an occasion effect write the grammar's declarations, `show` prints
/// each in the form its leaf takes, each is undone by its counterpart, and a malformed flag is
/// refused by name.
#[test]
fn port_structure_level_and_imputation_leaves_write_declarations_show_reads_as_leaves() {
    let dir = scratch("declarations");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    json(&["model", "new", m, "--template", "one_compartment_oral"]);
    let start = fs::read(m).unwrap();
    let report = edit(&[
        "model",
        "add-output",
        m,
        "CONC",
        "--expression",
        "central / V_i",
        "--unit",
        "mg/L",
    ]);
    assert_eq!(report["operations"][0]["kind"], "add_output");
    for args in [
        &["add-input", m, "WT_IN", "--covariate", "WT", "--unit", "kg"][..],
        &[
            "set-block-structure",
            m,
            "IIV",
            "--group",
            "ETA_CL,ETA_V",
            "--group",
            "ETA_KA",
        ],
        &["set-imputation", m, "WT", "step_backward"],
        &[
            "add-effect",
            m,
            "KAPPA_CL",
            "--block",
            "IOV",
            "--variance",
            "0.04",
        ],
        &[
            "set-level",
            m,
            "IOV",
            "occasion",
            "--trigger",
            "dose",
            "--sharing",
            "independent",
            "--before-first-boundary",
            "reject",
        ],
    ] {
        let mut argv = vec!["model"];
        argv.extend_from_slice(args);
        edit(&argv);
    }
    let model = &document(m)["scientific_model"];
    assert_eq!(
        model["interface"]["outputs"][0]["expression"],
        serde_json::json!({"op": "divide", "numerator": {"op": "state", "id": "central"},
                           "denominator": {"op": "individual", "id": "V_i"}})
    );
    assert_eq!(
        model["interface"]["inputs"][0],
        serde_json::json!({"id": "WT_IN", "covariate": "WT", "unit": {"symbol": "kg"}})
    );
    assert_eq!(
        model["covariates"],
        serde_json::json!([{"id": "WT", "imputation": "step_backward"}])
    );
    assert_eq!(
        model["random_effects"][1]["level"]["occasion"]["before_first_boundary"],
        "reject"
    );
    let shown = text(&["model", "show", m]);
    for line in [
        "  output CONC = central / V_i  [mg/L]",
        "  input WT_IN <- WT  [kg]",
        "    structure: --group ETA_CL,ETA_V --group ETA_KA",
        "    level: occasion --trigger dose --sharing independent --before-first-boundary reject",
        "  WT: step_backward",
    ] {
        assert!(shown.contains(line), "`{line}` not in:\n{shown}");
    }
    // A port and the model are renamed by their own classes.
    edit(&["model", "rename", m, "--class", "output", "CONC", "CP"]);
    edit(&["model", "rename", m, "--class", "model", "m", "oral"]);
    let model = &document(m)["scientific_model"];
    assert_eq!(model["id"], "oral");
    assert_eq!(model["interface"]["outputs"][0]["id"], "CP");

    // Refusals, each naming what is wrong.
    for (args, message) in [
        (
            vec!["set-level", m, "IOV", "occasion"],
            "an occasion rule needs `--trigger`",
        ),
        (
            vec!["set-level", m, "IIV", "subject", "--trigger", "dose"],
            "takes no occasion rule",
        ),
        (
            vec![
                "set-level",
                m,
                "IOV",
                "occasion",
                "--trigger",
                "hourly",
                "--sharing",
                "independent",
                "--before-first-boundary",
                "reject",
            ],
            "`hourly` is no occasion trigger",
        ),
        (
            vec!["set-level", m, "IOV", "inferred_occasion"],
            "needs `--process`",
        ),
        (
            vec!["set-imputation", m, "WT", "cubic"],
            "`cubic` is no imputation",
        ),
        (vec!["set-block-structure", m, "IIV"], "--group"),
        (
            vec![
                "set-block-structure",
                m,
                "IIV",
                "--group",
                "ETA_CL",
                "--dense",
            ],
            "cannot be used with",
        ),
        (
            vec![
                "set-block-structure",
                m,
                "IIV",
                "--group",
                "ETA_CL",
                "--group",
                "ETA_V,ETA_KA",
            ],
            "between ETA_V and ETA_CL in different block-diagonal groups",
        ),
        (
            vec!["add-input", m, "WT2", "--covariate", "WT", "--unit", "kg"],
            "already names the covariate `WT`",
        ),
        (
            vec!["remove-output", m, "CONC"],
            "declares no output `CONC`",
        ),
        (
            vec!["rename", m, "--class", "port", "CP", "C"],
            "invalid value 'port'",
        ),
    ] {
        let mut argv = vec!["model"];
        argv.extend(args.iter().copied());
        let refused = failure(&argv);
        assert!(refused.contains(message), "{args:?}: {refused}");
    }

    // Each is undone by its counterpart: the package is the template again.
    for args in [
        &["rename", m, "--class", "model", "oral", "m"][..],
        &["remove-output", m, "CP"],
        &["remove-input", m, "WT_IN"],
        &["set-block-structure", m, "IIV", "--dense"],
        &["set-level", m, "IOV", "subject"],
        &["remove-effect", m, "KAPPA_CL"],
    ] {
        let mut argv = vec!["model"];
        argv.extend_from_slice(args);
        edit(&argv);
    }
    let mut back = document(m);
    back["scientific_model"]
        .as_object_mut()
        .unwrap()
        .remove("covariates");
    assert_eq!(back, serde_json::from_slice::<Value>(&start).unwrap());

    // An occasion effect in one leaf: the block, its rule and the factor on the parameter.
    let o = dir.join("o.json");
    let o = o.to_str().unwrap();
    json(&["model", "new", o, "--template", "one_compartment_oral"]);
    let report = edit(&[
        "model",
        "add-occasion-effect",
        o,
        "KAPPA_CL",
        "CL_i",
        "--block",
        "IOV",
        "--variance",
        "0.04",
        "--trigger",
        "dose",
        "--sharing",
        "independent",
        "--before-first-boundary",
        "own_occasion",
    ]);
    assert_eq!(report["operations"][0]["kind"], "add_occasion_effect");
    assert_eq!(report["compiles"], true, "{report}");
    let model = &document(o)["scientific_model"];
    assert_eq!(model["random_effects"][1]["effects"][0], "KAPPA_CL");
    assert!(model["individual_parameters"][0]["expression"]
        .to_string()
        .contains("KAPPA_CL"));
    assert!(failure(&[
        "model",
        "add-occasion-effect",
        o,
        "KAPPA_V",
        "V_i",
        "--block",
        "IOV",
        "--variance",
        "0.04",
    ])
    .contains("an occasion rule needs `--trigger`"));
}

/// Issue #388, through the leaf that writes an output port: the one-compartment oral example
/// observed through `CONC = central / V_i` executes as the `generic_ode` it solves, and its fit
/// keeps the authored closed-form component and the port, reports its uncertainty, and reaches
/// the closed-form fit's objective. Before the fix the result carried the lowered component and
/// its uncertainty was refused.
#[test]
fn a_fit_through_an_output_port_keeps_the_closed_form_model_and_its_uncertainty() {
    let dir = scratch("output-fit");
    let example = root().join("examples/models/one-compartment-oral");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    fs::copy(example.join("model.json"), m).unwrap();
    let events = example.join("events.json");
    let events = events.to_str().unwrap();
    edit(&[
        "model",
        "add-output",
        m,
        "CONC",
        "--expression",
        "central / V_i",
        "--unit",
        "mg/L",
    ]);
    edit(&["model", "remove-endpoint", m, "DV"]);
    let report = edit(&[
        "model",
        "add-endpoint",
        m,
        "DV",
        "--component",
        "PK",
        "--prediction",
        "output=CONC",
        "--likelihood",
        "combined_normal",
        "--new-residual",
        "sigma_add=SIGMA_ADD=0.05:mg/L",
        "--new-residual",
        "sigma_prop=SIGMA_PROP=0.1:1",
        "--unit",
        "mg/L",
        "--require",
        "compiles",
    ]);
    assert_eq!(report["status"]["ready"], true);
    let fitted = json(&["fit", m, events]);
    assert_eq!(fitted["converged"], true);
    assert_eq!(
        fitted["model"]["components"][0]["kind"],
        "one_compartment_linear"
    );
    assert_eq!(fitted["model"]["interface"]["outputs"][0]["id"], "CONC");
    assert!(
        !fitted.to_string().contains("uncertainty_unavailable"),
        "{}",
        fitted["uncertainty"]
    );
    assert!(
        fitted["uncertainty"]["parameters"].is_array()
            || fitted["uncertainty"]["parameters"].is_object()
    );
    let closed = json(&["fit", example.join("model.json").to_str().unwrap(), events]);
    let (a, b) = (
        fitted["objective"].as_f64().unwrap(),
        closed["objective"].as_f64().unwrap(),
    );
    assert!((a - b).abs() <= 1e-6 * b.abs(), "{a} against {b}");
}

/// Issue #396: a shared hidden chain, a model-event rule and a rule register are written as text,
/// `show` prints each in the form the command reads, and each removal gives back the model the
/// addition started from.
#[test]
fn a_chain_a_rule_and_a_register_round_trip_through_their_text_forms() {
    let dir = scratch("chain-rule-register");
    let oral = "fixtures/one_compartment_oral.model.json";
    let original: Value = serde_json::from_slice(&fs::read(root().join(oral)).unwrap()).unwrap();
    let chain = "{id = DISEASE, states = [calm, flare], initial = [{state = calm}, {state = flare, \
                 logit = -2.0}], transitions = [{from = calm, to = [{state = calm}, {state = flare, \
                 logit = -3.0}]}, {from = flare, to = [{state = calm, logit = -1.0}, {state = flare}]}]}";
    let rule =
        "{id = EXTRA, trigger = state_start(), events = [{delay = 2.0, unit = {symbol = h}, \
                action = dose(administration = extravascular, amount = 5.0)}]}";
    let with = dir.join("with.model.json");
    let with = with.to_str().unwrap();
    let back = dir.join("back.model.json");
    let back = back.to_str().unwrap();
    let scientific = |path: &str| -> Value {
        serde_json::from_slice::<Value>(&fs::read(path).unwrap()).unwrap()["scientific_model"]
            .clone()
    };

    edit(&[
        "model",
        "add-hidden-chain",
        oral,
        "--chain",
        chain,
        "--output",
        with,
    ]);
    let shown = text(&["model", "show", with]);
    assert!(shown.contains("hidden chains (1)"), "{shown}");
    assert!(shown.contains("states = [calm, flare]"), "{shown}");
    edit(&[
        "model",
        "remove-hidden-chain",
        with,
        "DISEASE",
        "--output",
        back,
    ]);
    assert_eq!(scientific(back), original["scientific_model"]);

    edit(&[
        "model",
        "add-model-event",
        oral,
        "--rule",
        rule,
        "--output",
        with,
    ]);
    let shown = text(&["model", "show", with]);
    assert!(shown.contains("model-event rules (1)"), "{shown}");
    assert!(shown.contains("trigger = state_start()"), "{shown}");
    edit(&[
        "model",
        "remove-model-event",
        with,
        "EXTRA",
        "--output",
        back,
    ]);
    assert_eq!(scientific(back), original["scientific_model"]);

    edit(&[
        "model",
        "add-model-event-register",
        oral,
        "DOSES",
        "--initial",
        "0",
        "--output",
        with,
    ]);
    assert_eq!(
        scientific(with)["model_event_registers"],
        serde_json::json!([{"id": "DOSES", "initial": 0.0}])
    );
    edit(&[
        "model",
        "remove-model-event-register",
        with,
        "DOSES",
        "--output",
        back,
    ]);
    assert_eq!(scientific(back), original["scientific_model"]);

    // A rule reading a name the model does not declare is refused at the flag, with its column.
    let refused = failure(&[
        "model", "add-model-event", oral, "--rule",
        "{id = R, trigger = threshold(expression = NOPE, direction = falling, threshold = 1), events = []}",
    ]);
    assert!(
        refused.contains("--rule: column 43: `NOPE` is not declared"),
        "{refused}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// `add-reaction`, `remove-reaction` and `derive-derivatives` (issue #329) through the binary on
/// the reversible fixture: a declaration alone round-trips to the fixture, removing the one
/// reaction leaves zero derivatives, adding it back writes the same `N v` derivatives
/// `derive-derivatives` writes, and an unknown state, name, reaction or component kind is
/// refused by name with nothing written.
#[test]
fn reactions_are_declared_removed_and_derived_through_their_leaves() {
    let dir = scratch("reactions");
    let reversible = "fixtures/reactions/reversible.model.json";
    let reaction = "{id = conversion, stoichiometry = {A = -1, B = 1}, rate = \
                    mass_action(forward = KF, reverse = KR)}";
    let original: Value =
        serde_json::from_slice(&fs::read(root().join(reversible)).unwrap()).unwrap();
    let component = |path: &str| -> Value {
        serde_json::from_slice::<Value>(&fs::read(path).unwrap()).unwrap()["scientific_model"]
            ["components"][0]
            .clone()
    };
    let out = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (declared, back) = (out("declared.json"), out("back.json"));
    let (derived, removed, readded) = (
        out("derived.json"),
        out("removed.json"),
        out("readded.json"),
    );

    // A declaration alone: the derivatives are not touched, and adding it back is the fixture.
    let report = edit(&[
        "model",
        "remove-reaction",
        reversible,
        "conversion",
        "--declare-only",
        "--output",
        &declared,
    ]);
    assert_eq!(
        report["operations"][0],
        serde_json::json!({"kind": "remove_reaction", "id": "conversion", "declare_only": true})
    );
    let without = component(&declared);
    assert!(without.get("reactions").is_none(), "{without}");
    assert_eq!(
        without["derivatives"],
        original["scientific_model"]["components"][0]["derivatives"]
    );
    edit(&[
        "model",
        "add-reaction",
        &declared,
        "--reaction",
        reaction,
        "--declare-only",
        "--output",
        &back,
    ]);
    // The same model as the fixture (whose stoichiometry is written as integers).
    assert_eq!(hash_of(&back), hash_of(reversible));
    let restored = component(&back);
    assert_eq!(
        restored["derivatives"],
        original["scientific_model"]["components"][0]["derivatives"]
    );
    assert_eq!(restored["reactions"][0]["stoichiometry"]["A"], -1.0);
    assert_eq!(restored["reactions"][0]["stoichiometry"]["B"], 1.0);

    // The derivatives as `N v`: A' is the negated net rate, B' the net rate.
    edit(&[
        "model",
        "derive-derivatives",
        reversible,
        "--output",
        &derived,
    ]);
    let shown = text(&["model", "show", &derived]);
    assert!(shown.contains("d(A)/dt = -(KF * A - KR * B)"), "{shown}");
    assert!(shown.contains("d(B)/dt = KF * A - KR * B"), "{shown}");
    // Removing the one reaction leaves no term; adding it back writes `derive-derivatives`'s.
    edit(&[
        "model",
        "remove-reaction",
        reversible,
        "conversion",
        "--output",
        &removed,
    ]);
    let none = component(&removed);
    assert!(none.get("reactions").is_none(), "{none}");
    assert_eq!(
        none["derivatives"],
        serde_json::json!([
            {"op": "constant", "value": 0.0},
            {"op": "constant", "value": 0.0}
        ])
    );
    edit(&[
        "model",
        "add-reaction",
        &removed,
        "--reaction",
        reaction,
        "--output",
        &readded,
    ]);
    assert_eq!(component(&readded), component(&derived));

    // Refusals by name, nothing written.
    let refused = failure(&[
        "model",
        "add-reaction",
        reversible,
        "--reaction",
        "{id = decay, stoichiometry = {Q = -1}, rate = mass_action(forward = KF)}",
        "--dry-run",
    ]);
    assert!(
        refused.contains(
            "add_reaction: reaction `decay` names `Q`, which is not a state of the component"
        ),
        "{refused}"
    );
    let refused = failure(&[
        "model",
        "add-reaction",
        reversible,
        "--reaction",
        "{id = decay, stoichiometry = {B = -1}, rate = mass_action(forward = NOPE)}",
        "--dry-run",
    ]);
    assert!(
        refused.contains("--reaction: column 69: `NOPE` is not declared"),
        "{refused}"
    );
    let refused = failure(&[
        "model",
        "remove-reaction",
        reversible,
        "nothing",
        "--dry-run",
    ]);
    assert!(
        refused.contains("remove_reaction: the component declares no reaction `nothing`"),
        "{refused}"
    );
    let refused = failure(&[
        "model",
        "derive-derivatives",
        "fixtures/one_compartment_oral.model.json",
        "--dry-run",
    ]);
    assert!(
        refused.contains("derive_derivatives: reactions are declared on a model whose one component is a generic_ode"),
        "{refused}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// Issue #447: `apply-network` previews and writes one checked edit, `--out` names the candidate,
/// a refusal leaves no file, and the written network adds nothing to estimate.
#[test]
fn apply_network_writes_a_candidate_or_nothing() {
    let dir = scratch("apply-network");
    let base = root().join("fixtures/one_compartment_oral.model.json");
    let base = base.to_str().unwrap();
    let script: Value = serde_json::from_slice(
        &fs::read(root().join("validation/iwsp/fixtures/replay.proposals.json")).unwrap(),
    )
    .unwrap();
    let mut request = script["proposals"][0]["edit"].clone();
    assert_eq!(
        json(&["model", "check", base])["package_hash"],
        request["base_digest"]
    );
    let edit = dir.join("edit.json");
    fs::write(&edit, request.to_string()).unwrap();
    let edit = edit.to_str().unwrap();
    let candidate = dir.join("candidate.model.json");
    let out = candidate.to_str().unwrap();
    let before = fs::read(base).unwrap();

    let apply = [
        "model",
        "apply-network",
        base,
        "--request",
        edit,
        "--out",
        out,
    ];
    let preview = json(&[&apply[..], &["--preview"]].concat());
    assert!(!candidate.exists());
    let digest = preview["result_digest"].as_str().unwrap();
    let refusal = failure(&[&apply[..], &["--expect-digest", "0"]].concat());
    assert!(refusal.contains("digest"), "{refusal}");
    assert!(!candidate.exists());
    let report = json(&[&apply[..], &["--expect-digest", digest]].concat());
    assert_eq!(report["operations"][0]["kind"], "apply_network");
    assert_eq!(fs::read(base).unwrap(), before);
    let network = &json(&["inspect-model", out])["networks"][0];
    assert_eq!(network["free_parameters"], 0);
    assert_eq!(network["constant_slots"], 1);

    // The candidate is no longer the edit's base.
    let again = failure(&["model", "apply-network", out, "--request", edit]);
    assert!(again.contains("the base is stale"), "{again}");
    request["reads"] = serde_json::json!([]);
    fs::write(edit, request.to_string()).unwrap();
    fs::remove_file(&candidate).unwrap();
    let unstated = failure(&apply);
    assert!(unstated.contains("a call site reads `WT`"), "{unstated}");
    assert!(!candidate.exists());
}
