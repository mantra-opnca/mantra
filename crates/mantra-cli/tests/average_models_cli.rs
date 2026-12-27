//! Issue #322: `mantra average-models` reads the candidates its request names, holds them to
//! their digests, and writes one report. The bioequivalence target is held to `mantra mie-be`'s
//! own draws of the same fit.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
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

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-average-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

const EVENTS: &str = "validation/basic/fixtures/simple_population.events.json";
const MIE: &str = "validation/mie_bioequivalence/fixtures";

/// Two models of the simple population, the first with its fit, and a request over them.
fn setup(name: &str) -> (PathBuf, Value) {
    let dir = scratch(name);
    let full = read(&root().join("validation/basic/fixtures/simple_initial.model.json"));
    let mut fixed = full.clone();
    let model = &mut fixed["scientific_model"];
    model["id"] = json!("fixed-absorption");
    model["random_effects"][0]["effects"] = json!(["ETA_CL", "ETA_V"]);
    model["random_effects"][0]["covariance"] = json!([[0.055, 0.0], [0.0, 0.028]]);
    model["individual_parameters"][2]["expression"] = json!({"op": "fixed", "id": "Ka"});
    write(&dir.join("full.model.json"), &full);
    write(&dir.join("fixed.model.json"), &fixed);
    fs::copy(root().join(EVENTS), dir.join("events.json")).unwrap();
    let request = json!({
        "schema_version": "mantra.model-averaging-request/v1alpha1",
        "candidates": [
            {"id": "full", "model": {"path": "full.model.json"}},
            {"id": "fixed", "model": {"path": "fixed.model.json"}}
        ],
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
    (dir, request)
}

#[test]
fn a_bootstrap_resumes_from_its_checkpoint_to_the_same_report() {
    let (dir, request) = setup("bootstrap");
    let path = dir.join("request.json");
    write(&path, &request);
    let path = path.to_str().unwrap();
    let store = dir.join("replicates.ndjson");
    let store = store.to_str().unwrap();
    let whole = mantra(&["average-models", EVENTS, path]);
    assert!(whole.status.success(), "{}", stderr(&whole));
    let kept = mantra(&["average-models", EVENTS, path, "--checkpoint", store]);
    assert_eq!(kept.stdout, whole.stdout, "{}", stderr(&kept));
    // Drop the last finished replicate, as an interrupted run leaves it.
    let lines = fs::read_to_string(store).unwrap();
    let mut lines: Vec<&str> = lines.lines().collect();
    lines.pop();
    fs::write(store, lines.join("\n") + "\n").unwrap();
    let resumed = mantra(&["average-models", EVENTS, path, "--checkpoint", store]);
    assert_eq!(resumed.stdout, whole.stdout, "{}", stderr(&resumed));

    // Another request does not read this one's replicates.
    let mut other = request.clone();
    other["seed"] = json!(4);
    let other_path = dir.join("other.json");
    write(&other_path, &other);
    let refused = mantra(&[
        "average-models",
        EVENTS,
        other_path.to_str().unwrap(),
        "--checkpoint",
        store,
    ]);
    assert!(!refused.status.success());
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_file_with_another_digest_and_a_checkpoint_without_replicates_are_refused() {
    let (dir, mut request) = setup("digest");
    request["candidates"][1]["model"]["sha256"] = json!("0".repeat(64));
    let path = dir.join("request.json");
    write(&path, &request);
    let output = mantra(&["average-models", EVENTS, path.to_str().unwrap()]);
    assert!(!output.status.success());
    let message = stderr(&output);
    assert!(
        message.contains("candidate `fixed`") && message.contains("the request declares"),
        "{message}"
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_bioequivalence_average_mixes_the_draws_mie_be_makes() {
    let dir = scratch("mie");
    let base = root().join(MIE);
    let file = |name: &str| json!({"path": base.join(name).to_str().unwrap()});
    let candidate = |id: &str| json!({"id": id, "model": file("analysis.model.json"), "fit": file("study_n24_rich.fit.json")});
    let mut request = json!({
        "schema_version": "mantra.model-averaging-request/v1alpha1",
        "candidates": [candidate("one"), candidate("two")],
        "duplicates": "separate_units",
        "weights": {"method": "fixed", "source": "test", "rationale": "one model twice",
                    "weights": {"one": 0.25, "two": 0.75}},
        "target": {"kind": "mie_bioequivalence", "request": file("typical.mie-request.json"),
                   "template": file("scenario.events.json")},
        "parameter_uncertainty": {"kind": "recorded"},
        "seed": 1,
        "prespecification": {"declared": false}
    });
    let path = dir.join("request.json");
    write(&path, &request);
    let events = format!("{MIE}/study_n24_rich.events.json");
    let output = mantra(&["average-models", &events, path.to_str().unwrap()]);
    assert!(output.status.success(), "{}", stderr(&output));
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let committed = read(&base.join("typical.mie-report.json"));
    // A model averaged with itself is itself: every draw's ratio, whatever the weights.
    let draws = committed["draws"].as_array().unwrap();
    assert_eq!(report["candidates"][0]["draws_requested"], draws.len());
    for (s, output) in report["combined"]["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let mut ratios: Vec<f64> = draws
            .iter()
            .map(|draw| draw["metrics"][s]["gmr"].as_f64().unwrap())
            .collect();
        ratios.sort_by(f64::total_cmp);
        // The inverse distribution function of equal masses.
        let at = |p: f64| ratios[(p * ratios.len() as f64 - 1e-9).ceil() as usize - 1];
        assert_eq!(output["median"].as_f64().unwrap(), at(0.5));
        assert_eq!(output["lower"].as_f64().unwrap(), at(0.05));
        assert_eq!(output["between_model_variance"].as_f64().unwrap(), 0.0);
    }
    assert!(report["decision"]["verdict"].is_string());
    // The same model twice is named even where it is allowed.
    assert!(report["unqualified_because"][0]
        .as_str()
        .unwrap()
        .contains("same model"));

    // A checkpoint holds bootstrap replicates, and declared weights have none.
    let store = dir.join("replicates.ndjson");
    let output = mantra(&[
        "average-models",
        &events,
        path.to_str().unwrap(),
        "--checkpoint",
        store.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let message = stderr(&output);
    assert!(
        message.contains("keeps finished bootstrap replicates")
            && message.contains("weights are fixed"),
        "{message}"
    );
    assert!(!store.exists());

    request["duplicates"] = json!("refuse");
    write(&path, &request);
    let output = mantra(&["average-models", &events, path.to_str().unwrap()]);
    assert!(
        stderr(&output).contains("double its weight"),
        "{}",
        stderr(&output)
    );
    fs::remove_dir_all(&dir).unwrap();
}
