//! `mantra fit --trust-region-step conventional --trust-region-bounds FILE` (issue #413) through
//! the binary: the box reaches the fit, the result's optimizer names the step, a side that cuts
//! the optimum off is named `estimate_at_declared_bound`, and a box without the step, a step
//! under an optimizer that takes none, and a malformed box are refused by name.

use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

const MODEL: &str = "validation/basic/fixtures/simple_initial.model.json";
const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mantra-conventional-trust-region-{}",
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

fn fit(extra: &[&str]) -> Output {
    let mut args = vec!["fit", MODEL, EVENTS, "--no-uncertainty"];
    args.extend_from_slice(extra);
    mantra(&args)
}

fn json_of(output: Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn refusal(output: Output) -> String {
    assert!(!output.status.success());
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn the_box_can_be_read_before_the_fit() {
    let dir = scratch().join("preview");
    fs::create_dir_all(&dir).unwrap();
    let bounds = dir.join("box.json");
    let write = |id: &str| {
        let box_ = json!({"bounds": [
            {"target": {"kind": "parameter", "id": id}, "range": {"natural": [1.0, 40.0]}},
        ]});
        fs::write(&bounds, box_.to_string()).unwrap();
    };
    write("CL");
    let path = bounds.display().to_string();
    let preview = [
        "model",
        "coordinates",
        MODEL,
        "--trust-region-bounds",
        &path,
    ];
    let listed = json_of(mantra(&preview));
    let limits = listed["coordinates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["target"] == json!({"kind": "parameter", "id": "CL"}))
        .map(|row| row["limits"].clone())
        .unwrap();
    assert_eq!(limits["start_inside"], true, "{limits}");
    let text = mantra(&[&preview[..], &["--format", "text"]].concat());
    let text = String::from_utf8(text.stdout).unwrap();
    assert!(text.contains("CL: log scale, starts at"), "{text}");
    assert!(text.contains("limits [1, "), "{text}");
    // What the preview refuses the fit refuses, in the same words.
    write("CLEARANCE");
    let said = refusal(mantra(&preview));
    let fitted = refusal(fit(&[
        "--trust-region-step",
        "conventional",
        "--trust-region-bounds",
        &path,
    ]));
    let sentence = said
        .split("conventional trust region: ")
        .nth(1)
        .unwrap_or_else(|| panic!("{said}"));
    assert!(fitted.contains(sentence.trim()), "{said}\n{fitted}");
}

#[test]
fn the_box_reaches_the_fit_and_a_binding_side_is_named() {
    let dir = scratch();
    let reference = json_of(fit(&[]));

    let wide = dir.join("wide.json");
    fs::write(
        &wide,
        serde_json::to_vec(&json!({
            "bounds": [
                {"target": {"kind": "parameter", "id": "CL"}, "range": {"chart_offset": [-5.0, 5.0]}},
                {"target": {"kind": "parameter", "id": "V"}, "range": {"chart_offset": [-5.0, 5.0]}}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let wide = wide.to_str().unwrap();
    let result = json_of(fit(&[
        "--trust-region-step",
        "conventional",
        "--trust-region-bounds",
        wide,
    ]));
    assert_eq!(
        result["optimizer"],
        format!(
            "{}[trust_region=conventional]",
            reference["optimizer"].as_str().unwrap()
        )
    );
    assert_eq!(result["converged"], true);
    let gap =
        (result["objective"].as_f64().unwrap() - reference["objective"].as_f64().unwrap()).abs();
    assert!(gap < 1e-4, "{gap}");

    // A side at the start of `log_CL`, on the side its optimum lies.
    let start: Value = serde_json::from_slice(&fs::read(root().join(MODEL)).unwrap()).unwrap();
    let declared = |fit: &Value| -> f64 {
        fit["model"]["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == "CL")
            .unwrap()["value"]
            .as_f64()
            .unwrap()
    };
    let start_cl = start["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "CL")
        .unwrap()["value"]
        .as_f64()
        .unwrap();
    let optimum_cl = declared(&reference);
    let range = if optimum_cl > start_cl {
        json!({"chart_offset": [-5.0, 0.01]})
    } else {
        json!({"chart_offset": [-0.01, 5.0]})
    };
    let tight = dir.join("tight.json");
    fs::write(
        &tight,
        serde_json::to_vec(
            &json!({"bounds": [{"target": {"kind": "parameter", "id": "CL"}, "range": range}]}),
        )
        .unwrap(),
    )
    .unwrap();
    let held = json_of(fit(&[
        "--trust-region-step",
        "conventional",
        "--trust-region-bounds",
        tight.to_str().unwrap(),
    ]));
    let lines: Vec<&str> = held["boundary_diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .filter(|line| line.starts_with("estimate_at_declared_bound"))
        .collect();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].starts_with("estimate_at_declared_bound: CL (log scale) = "));

    // Refusals, each by name.
    let error = refusal(fit(&["--trust-region-bounds", wide]));
    assert!(error.contains("--trust-region-bounds"), "{error}");
    let error = refusal(fit(&[
        "--optimizer",
        "lbfgs",
        "--trust-region-step",
        "conventional",
    ]));
    assert!(error.contains("trust_region_step"), "{error}");
    let malformed = dir.join("malformed.json");
    fs::write(&malformed, br#"{"box": []}"#).unwrap();
    let error = refusal(fit(&[
        "--trust-region-step",
        "conventional",
        "--trust-region-bounds",
        malformed.to_str().unwrap(),
    ]));
    assert!(error.contains("box"), "{error}");
    let _ = fs::remove_dir_all(&dir);
}
