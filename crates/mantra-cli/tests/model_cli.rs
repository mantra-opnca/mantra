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
        "Central=-(VMAX_i * Central) / (KM_i + Central)",
        "--dosing",
        "direct:Central",
        "--scaffold",
        "VMAX=10:mg/h",
        "--scaffold",
        "KM=5:mg",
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
        shown.contains("d(Central)/dt = -(VMAX_i * Central) / (KM_i + Central)"),
        "{shown}"
    );
    assert!(shown.contains("VMAX_i = VMAX  [mg/h]"), "{shown}");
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
