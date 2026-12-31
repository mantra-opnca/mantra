//! Smaller command surfaces through the binary: `mantra units` under declared unit definitions
//! (issue #240: a molar conversion is the molar mass's arithmetic, and two substances never add),
//! `inspect-model` on a model with a processed value (issue #317), and the parameter-relation
//! (issue #98) and population-mixture (issue #176) edits of `mantra model`.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const DEFINITIONS: &str = "fixtures/opioids.unit-definitions.json";
const TRUTH: &str = "validation/basic/fixtures/simple_truth.model.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-units-model-edits-{label}-{}",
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

fn ok(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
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

fn package(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn parameters(package: &Value) -> Vec<(String, f64)> {
    package["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            (
                p["id"].as_str().unwrap().to_string(),
                p["value"].as_f64().unwrap(),
            )
        })
        .collect()
}

fn molar_mass(substance: &str) -> f64 {
    let definitions: Value =
        serde_json::from_slice(&fs::read(root().join(DEFINITIONS)).unwrap()).unwrap();
    definitions["substances"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == substance)
        .unwrap()["molar_mass"]["value"]
        .as_f64()
        .unwrap()
}

#[test]
fn units_under_declared_definitions_convert_by_molar_mass_and_keep_substances_apart() {
    // A milligram of morphine in micromoles: 1000 / M, a declared conversion, not a UCUM factor.
    let report = ok(&[
        "units",
        "mg{morphine}",
        "--to",
        "umol{morphine}",
        "--unit-definitions",
        DEFINITIONS,
    ]);
    assert_eq!(report["commensurable"], false);
    assert!(report["factor"].is_null());
    let conversion = &report["conversion"];
    assert_eq!(conversion["basis"], "molar_mass");
    let expected = 1000.0 / molar_mass("morphine");
    let factor = conversion["factor"].as_f64().unwrap();
    assert!((factor - expected).abs() <= 1e-12 * expected, "{factor}");
    assert_eq!(conversion["steps"][0]["substance"], "morphine");
    assert_eq!(report["from"]["substances"]["morphine:mass"], 1);
    assert_eq!(report["to"]["substances"]["morphine:amount"], 1);
    assert_eq!(report["from"]["ignored_annotations"], Value::Array(vec![]));
    assert_eq!(report["from"]["dimension"], "M");
    assert_eq!(report["to"]["dimension"], "N");
    assert!(report["unit_definitions"].is_string());

    // Two substances of one dimension are not commensurable.
    let report = ok(&[
        "units",
        "mg{morphine}",
        "--to",
        "mg{hydromorphone}",
        "--unit-definitions",
        DEFINITIONS,
    ]);
    assert_eq!(report["commensurable"], false);
    assert_eq!(report["to"]["substances"]["hydromorphone:mass"], 1);
    // Only through the declared equivalence (one hydromorphone milligram is four of morphine),
    // inverted: a milligram of morphine is a quarter of one of hydromorphone.
    let conversion = &report["conversion"];
    assert_eq!(conversion["basis"], "equivalence");
    assert_eq!(conversion["steps"][0]["inverse"], true);
    let definitions: Value =
        serde_json::from_slice(&fs::read(root().join(DEFINITIONS)).unwrap()).unwrap();
    let declared = definitions["equivalences"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["substance"] == "hydromorphone")
        .unwrap()["factor"]
        .as_f64()
        .unwrap();
    assert_eq!(conversion["factor"].as_f64().unwrap(), 1.0 / declared);
    // The same substance in two mass units: commensurable, the ratio of their scales.
    let report = ok(&[
        "units",
        "g{oxycodone}",
        "--to",
        "mg{oxycodone}",
        "--unit-definitions",
        DEFINITIONS,
    ]);
    assert_eq!(report["commensurable"], true);
    assert!((report["factor"].as_f64().unwrap() - 1000.0).abs() < 1e-9);
    // An undeclared annotation is ignored as UCUM ignores it, and the conversion refused.
    let report = ok(&[
        "units",
        "mg{morphine}",
        "--to",
        "mg{caffeine}",
        "--unit-definitions",
        DEFINITIONS,
    ]);
    assert_eq!(
        report["to"]["ignored_annotations"],
        serde_json::json!(["caffeine"])
    );
    let error = report["conversion_error"].as_str().unwrap();
    assert!(
        error.contains("a conversion neither adds nor removes a substance"),
        "{error}"
    );
    // A unit that does not parse is reported, not refused.
    let report = ok(&["units", "mg)", "--unit-definitions", DEFINITIONS]);
    assert_eq!(report["from"]["valid"], false);
    assert!(report["from"]["error"].as_str().unwrap().contains("mg)"));
    let error = refused(&[
        "units",
        "mg",
        "--unit-definitions",
        "validation/basic/fixtures/simple_truth.model.json",
    ]);
    assert!(error.contains("simple_truth.model.json"), "{error}");
}

#[test]
fn inspect_model_lists_a_processed_value_as_compiled() {
    let report = ok(&[
        "inspect-model",
        "validation/model_composition/fixtures/cavg_ss_driven_monolith.model.json",
    ]);
    let processed = report["reads"]["processed"].as_array().unwrap();
    assert_eq!(processed.len(), 1);
    let value = &processed[0];
    let model: Value = serde_json::from_slice(
        &fs::read(
            root().join("validation/model_composition/fixtures/cavg_ss_driven_monolith.model.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let declared = &model["scientific_model"]["processed_values"][0];
    assert_eq!(value["id"], declared["id"]);
    assert_eq!(value["metric"], declared["metric"]);
    assert_eq!(value["window"], declared["window"]["kind"]);
    assert_eq!(value["availability"], declared["availability"]["kind"]);
    assert_eq!(value["differentiable"], true);
    assert_eq!(value["reference_cycles"], 40);
    // A model without one reports none.
    let plain = ok(&["inspect-model", TRUTH]);
    assert!(plain["reads"].get("processed").is_none());
}

#[test]
fn inspect_model_reports_the_unit_definitions_a_package_embeds() {
    let path = "validation/units/fixtures/definitions/mass_molar/molar.model.json";
    let report = ok(&["inspect-model", path]);
    let model: Value = serde_json::from_slice(&fs::read(root().join(path)).unwrap()).unwrap();
    let declared = &model["scientific_model"]["unit_definitions"];
    let units = &report["units"];
    assert!(units["unit_definitions"]
        .as_str()
        .is_some_and(|d| !d.is_empty()));
    let equivalences = |value: &Value| -> Vec<(String, f64)> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                (
                    e["substance"].as_str().unwrap().to_string(),
                    e["factor"].as_f64().unwrap(),
                )
            })
            .collect()
    };
    assert_eq!(
        equivalences(&units["equivalences"]),
        equivalences(&declared["equivalences"])
    );
    let substances: Vec<&Value> = units["substances"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| &s["id"])
        .collect();
    let expected: Vec<&Value> = declared["substances"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| &s["id"])
        .collect();
    assert_eq!(substances, expected);
    // A package with neither definitions nor an annotation reports no units section.
    assert!(ok(&["inspect-model", TRUTH]).get("units").is_none());
}

#[test]
fn a_relation_is_declared_with_its_auxiliary_and_removed_with_it() {
    let dir = scratch("relation");
    let model = dir.join("model.json");
    let m = s(&model);
    ok(&[
        "model",
        "add-parameter",
        TRUTH,
        "V2",
        "50",
        "--unit",
        "L",
        "--output",
        &m,
    ]);
    let report = ok(&[
        "model",
        "relate",
        &m,
        "VREL",
        "factor",
        "--dependent",
        "V2",
        "--source",
        "V",
        "--auxiliary",
        "V_RATIO",
    ]);
    assert_eq!(report["operations"][0]["kind"], "relate_parameters");
    assert_eq!(report["compiles"], true);
    let related = package(&model);
    let relation = &related["scientific_model"]["parameter_relations"][0];
    assert_eq!(relation["kind"], "factor");
    assert_eq!(relation["dependent"][0], "V2");
    // The auxiliary is the factor the stored values give: 50 / 20.
    let values = parameters(&related);
    let v = values.iter().find(|(id, _)| id == "V").unwrap().1;
    let ratio = values.iter().find(|(id, _)| id == "V_RATIO").unwrap().1;
    assert!((ratio - 50.0 / v).abs() < 1e-12, "{ratio}");

    // A difference ordering inside a lower-bounded domain is refused, and nothing is written.
    let error = refused(&[
        "model",
        "relate",
        &m,
        "VLT",
        "lt",
        "--dependent",
        "V",
        "--source",
        "V2",
        "--auxiliary",
        "GAP",
        "--form",
        "difference",
    ]);
    assert!(error.contains("use the ratio form"), "{error}");
    // Members of different units are refused by name.
    let error = refused(&[
        "model",
        "relate",
        &m,
        "VCL",
        "same",
        "--dependent",
        "V2",
        "--source",
        "CL",
        "--dry-run",
    ]);
    assert!(
        error.contains("a relation's members share their unit"),
        "{error}"
    );
    assert_eq!(package(&model), related);

    ok(&["model", "remove-relation", &m, "VREL"]);
    let removed = package(&model);
    assert!(removed["scientific_model"]
        .get("parameter_relations")
        .is_none_or(|r| r.as_array().is_some_and(Vec::is_empty)));
    let ids: Vec<String> = parameters(&removed).into_iter().map(|(id, _)| id).collect();
    assert!(ids.contains(&"V2".to_string()));
    assert!(!ids.contains(&"V_RATIO".to_string()), "{ids:?}");
}

#[test]
fn a_mixture_splits_a_parameter_by_class_and_removing_it_keeps_one_branch() {
    let dir = scratch("mixture");
    let mixed = dir.join("mixed.json");
    let report = ok(&[
        "model",
        "add-mixture",
        TRUTH,
        "MIX",
        "--class",
        "fast",
        "--class",
        "slow",
        "--weights",
        "0.3,0.7",
        "--split",
        "CL=3,5",
        "--output",
        &s(&mixed),
    ]);
    assert_eq!(report["compiles"], true);
    let package_mixed = package(&mixed);
    let mixture = &package_mixed["scientific_model"]["population_mixture"];
    assert_eq!(mixture["id"], "MIX");
    assert_eq!(mixture["weights"]["kind"], "fit");
    assert_eq!(mixture["weights"]["initial"], serde_json::json!([0.3, 0.7]));
    let values = parameters(&package_mixed);
    assert!(values.contains(&("CL_fast".to_string(), 3.0)));
    assert!(values.contains(&("CL_slow".to_string(), 5.0)));
    assert!(!values.iter().any(|(id, _)| id == "CL"));

    let dry = ok(&[
        "model",
        "add-mixture",
        TRUTH,
        "MIX",
        "--class",
        "fast",
        "--class",
        "slow",
        "--weights",
        "0.3,0.7",
        "--split",
        "CL=3,5",
        "--fixed-weights",
        "--dry-run",
    ]);
    assert_eq!(
        dry["operations"][0]["weights"],
        serde_json::json!({"kind": "fixed", "values": [0.3, 0.7]})
    );
    // Each class's parameter takes the name given before its value.
    let named = ok(&[
        "model",
        "add-mixture",
        TRUTH,
        "MIX",
        "--class",
        "fast",
        "--class",
        "slow",
        "--weights",
        "0.3,0.7",
        "--split",
        "CL=quick:3,poor:5",
        "--dry-run",
    ]);
    assert_eq!(
        named["operations"][0]["split"][0],
        serde_json::json!({"parameter": "CL", "values": [3.0, 5.0], "ids": ["quick", "poor"]})
    );
    for (split, phrase) in [
        ("CL=quick:3,5", "--split CL=quick:3,5"),
        ("CL", "--split CL: write PARAM=V1,V2,..."),
        ("CL=1,x", "--split CL=1,x: invalid float literal"),
    ] {
        let error = refused(&[
            "model",
            "add-mixture",
            TRUTH,
            "MIX",
            "--class",
            "a",
            "--class",
            "b",
            "--weights",
            "0.5,0.5",
            "--split",
            split,
            "--dry-run",
        ]);
        assert!(error.contains(phrase), "{split}: {error}");
    }

    let kept = dir.join("kept.json");
    ok(&[
        "model",
        "remove-mixture",
        &s(&mixed),
        "--keep",
        "slow",
        "--output",
        &s(&kept),
    ]);
    let package_kept = package(&kept);
    assert!(package_kept["scientific_model"]
        .get("population_mixture")
        .is_none_or(Value::is_null));
    let values = parameters(&package_kept);
    assert!(values.contains(&("CL_slow".to_string(), 5.0)), "{values:?}");
    assert!(!values.iter().any(|(id, _)| id == "CL_fast"), "{values:?}");
}
